// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <xxhash.h>
#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "bbport_toggles.h"
#include "bbport_tex_layer.h"
#include "video_core/renderer_vulkan/vk_resource_backend.h"
#include "bbport_button_prompts.h"
#include "bbport_free_check.h"
#include "common/assert.h"
#include "common/debug.h"
#include "common/div_ceil.h"
#include "common/hash.h"
#include "common/scope_exit.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/page_manager.h"
#include "video_core/renderer_vulkan/vk_state.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/texture_cache/host_compatibility.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/texture_cache/tile_manager.h"

namespace VideoCore {

static constexpr u64 PageShift = 12;
static constexpr u64 NumFramesBeforeRemoval = 32;
static constexpr u64 kInvalidLruId = ~u64{0};

namespace {
void ClearEngineImmutable(Image& image) {
    if (True(image.flags & ImageFlagBits::EngineImmutable)) {
        image.flags &= ~ImageFlagBits::EngineImmutable;
        BbTexLayer::NoteImmutableCleared(image.info.guest_size);
    }
}

bool UploadBaselinesEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("BB_IMAGE_UPLOAD_BASELINE");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool UploadHashStatsEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("BB_IMAGE_UPLOAD_HASH_STATS");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

struct UploadHashCounters {
    struct Bucket {
        std::atomic<u64> calls{}, bytes{}, ns{};
    };
    // Existing GPU-image checks, extra small-mip baselines, extra large writable baselines.
    std::array<Bucket, 3> buckets{};
    std::atomic<u64> skips{}, first_baselines{};
} upload_hash_counters;

void ReportUploadHashStats() {
    if (!UploadHashStatsEnabled()) {
        return;
    }
    using Clock = std::chrono::steady_clock;
    static auto last = Clock::now();
    const auto now = Clock::now();
    const double seconds = std::chrono::duration<double>(now - last).count();
    if (seconds < 5.0) {
        return;
    }
    last = now;
    std::string report = fmt::format("Image upload hashes: {:.2f} s", seconds);
    constexpr std::array<const char*, 3> names{"shared", "extra-small", "extra-writable"};
    for (std::size_t i = 0; i < names.size(); ++i) {
        auto& b = upload_hash_counters.buckets[i];
        const auto calls = b.calls.exchange(0, std::memory_order_relaxed);
        const auto bytes = b.bytes.exchange(0, std::memory_order_relaxed);
        const auto ns = b.ns.exchange(0, std::memory_order_relaxed);
        report += fmt::format("; {} {} calls, {:.3f} MiB, {:.3f} ms", names[i], calls,
                              bytes / 1048576.0, ns / 1e6);
    }
    report += fmt::format("; {} skips, {} first baselines",
                          upload_hash_counters.skips.exchange(0, std::memory_order_relaxed),
                          upload_hash_counters.first_baselines.exchange(0, std::memory_order_relaxed));
    std::printf("%s\n", report.c_str());
}

u64 HashUploadGuestMemory(VAddr address, u64 size, bool shared) {
    const bool stats = UploadHashStatsEnabled();
    const auto start = stats ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
    static const bool precise =
        EmulatorSettings.GetReadbacksMode() == GpuReadbacksMode::Precise;
    const void* source = reinterpret_cast<const void*>(address);
    // Precise readbacks protect GPU-written guest pages against reads. The GPU thread must
    // inspect the CPU baseline through the backing view, without requesting its own readback.
    if (precise) {
        thread_local std::vector<u8> scratch;
        scratch.resize(size);
        Core::Memory::Instance()->ReadBacking(address, scratch.data(), size);
        source = scratch.data();
    }
    const u64 hash = XXH3_64bits(source, size);
    if (stats) {
        auto& bucket = upload_hash_counters.buckets[shared ? 0 : size <= 64 * 1024 ? 1 : 2];
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - start).count();
        bucket.calls.fetch_add(1, std::memory_order_relaxed);
        bucket.bytes.fetch_add(size, std::memory_order_relaxed);
        bucket.ns.fetch_add(ns, std::memory_order_relaxed);
    }
    return hash;
}
} // namespace

TextureCache::TextureCache(Backend::Device& device_, VideoCore::Backend::Transfers& runtime_,
                           AmdGpu::Liverpool* liverpool_, BufferCache& buffer_cache_,
                           PageManager& tracker_)
    : device{device_}, runtime{runtime_}, liverpool{liverpool_},
      buffer_cache{buffer_cache_}, tracker{tracker_},
      tile_manager{device, runtime, buffer_cache.GetStreamBuffer()},
      readback_linear_images{EmulatorSettings.IsReadbackLinearImagesEnabled()},
      sampler_cache_id{next_sampler_cache_id.fetch_add(1, std::memory_order_relaxed)} {
    std::printf("Texture upload baselines: %s\n", UploadBaselinesEnabled() ? "on" : "off");
    u32 max_samplers = device.GetCapabilities().max_sampler_allocations;
    trigger_gc_samplers = max_samplers * 3 / 4;
    pressure_gc_samplers = max_samplers * 7 / 8;
    critical_gc_samplers = max_samplers * 15 / 16;

    // Set up garbage collection parameters.
    if (!device.GetCapabilities().memory_report) {
        trigger_gc_memory = 0;
        pressure_gc_memory = DEFAULT_PRESSURE_GC_MEMORY;
        critical_gc_memory = DEFAULT_CRITICAL_GC_MEMORY;
        return;
    }

    const s64 device_local_memory = static_cast<s64>(device.ReportMemory().total);
    const s64 min_spacing_expected = device_local_memory - 1_GB;
    const s64 min_spacing_critical = device_local_memory - 512_MB;
    const s64 mem_threshold = std::min<s64>(device_local_memory, TARGET_GC_THRESHOLD);
    const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
    const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
    pressure_gc_memory = static_cast<u64>(
        std::max<u64>(std::min(device_local_memory - min_vacancy_expected, min_spacing_expected),
                      DEFAULT_PRESSURE_GC_MEMORY));
    critical_gc_memory = static_cast<u64>(
        std::max<u64>(std::min(device_local_memory - min_vacancy_critical, min_spacing_critical),
                      DEFAULT_CRITICAL_GC_MEMORY));
    trigger_gc_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
}

TextureCache::~TextureCache() = default;

bool TextureCache::CanView(const ImageInfo& base, const ImageInfo& view) const {
    // Without block-texel views (Metal), a compressed image and an uncompressed one are
    // separate images, as for any other incompatible formats.
    return IsVulkanFormatCompatible(base.pixel_format, view.pixel_format) &&
           (base.props.is_block == view.props.is_block ||
            device.GetCapabilities().block_texel_views);
}

std::string TextureCache::DescribeImagesIn(VAddr addr, u64 size) {
    std::unique_lock lock{mutex, std::try_to_lock}; // the caller may hold it already
    if (!lock.owns_lock()) {
        return " [images: not looked up]";
    }
    std::string out;
    int shown = 0;
    ForEachImageInRegion(addr, size, [&](ImageId, Image& image) {
        if (shown++ < 3) {
            out += fmt::format(" [image {:#x}+{:#x} {}x{} fmt {} tile {}{}{}]", image.info.guest_address,
                               image.info.guest_size, image.info.size.width,
                               image.info.size.height, u32(image.info.pixel_format),
                               u32(image.info.tile_mode), image.usage.render_target ? " RT" : "",
                               True(image.flags & ImageFlagBits::GpuModified) ? " gpu" : "");
        }
    });
    if (shown > 3) {
        out += fmt::format(" +{} more", shown - 3);
    }
    return out;
}

void TextureCache::ProcessDownloadImages() {
    // bbport: called for every fence (~450 a frame): the lock only when something is queued.
    if (!downloads_queued.load(std::memory_order_acquire)) {
        return;
    }
    std::unique_lock lk{download_images_mutex};
    downloads_queued.store(false, std::memory_order_relaxed);
    for (const ImageId image_id : download_images) {
        DownloadImageMemory(image_id, true);
    }
    download_images.clear();
}

void TextureCache::DownloadImageMemory(ImageId image_id, bool sync) {
    Image& image = slot_images[image_id];
    if (image.engine_native || False(image.flags & ImageFlagBits::GpuModified)) {
        return;
    }
    const u32 download_size = image.info.pitch * image.info.size.height * image.info.size.depth *
                              image.info.resources.layers * (image.info.num_bits / 8);
    ASSERT(download_size <= image.info.guest_size);
    Backend::BufferImageCopy image_copy = {
        .buffer_offset = 0,
        .buffer_row_length = image.info.pitch,
        .buffer_image_height = image.info.size.height,
        .aspect = image.info.props.is_depth ? Backend::ImageAspect::Depth
                                            : Backend::ImageAspect::Color,
        .level = 0,
        .base_layer = 0,
        .layers = image.info.resources.layers,
        .width = image.info.size.width,
        .height = image.info.size.height,
        .depth = image.info.size.depth,
    };
    // bbport BB_GUEST_IN_PLACE: the GPU copies the image into the game's memory itself, in stream
    // order: before the fences that follow, no wait here and no CPU copy afterwards.
    // Where the memory has a VRAM copy the GPU copies into that copy as well: buffers bound over
    // it read the image's data in stream order (issue #122: motion blur read a render target as a
    // buffer, 0x104ff00000, from a VRAM copy refreshed only once the CPU copy below landed, frames
    // later: the frame smeared while the camera turned). The game's memory still gets it below.
    const bool in_place =
        (GuestInPlace() && buffer_cache.IsInPlace(image.info.guest_address, download_size)) ||
        (UnifiedGuestMemory() &&
         buffer_cache.IsUnifiedInPlace(image.info.guest_address, download_size));
    if (in_place && image.info.guest_address != 0) {
        const auto [arena, offset] =
            buffer_cache.ObtainBuffer(image.info.guest_address, download_size, true);
        image_copy.buffer_offset = offset;
        runtime.DownloadImage(&image, arena, std::span{&image_copy, 1});
        BumpImageStateEpoch();
        if (sync) {
            device.Recorder().Finish();
        }
        return;
    }
    const auto download =
        runtime.GetStagingPool().Request(download_size, MemoryType::HostCached, 16, !sync);
    const Backend::BufferImageCopy image_download = {
        .buffer_offset = download.offset,
        .buffer_row_length = image.info.pitch,
        .buffer_image_height = image.info.size.height,
        .aspect = image.info.props.is_depth ? Backend::ImageAspect::Depth
                                            : Backend::ImageAspect::Color,
        .level = 0,
        .base_layer = 0,
        .layers = image.info.resources.layers,
        .width = image.info.size.width,
        .height = image.info.size.height,
        .depth = image.info.size.depth,
    };
    runtime.DownloadImage(&image, download.buffer, std::span{&image_download, 1});
    BumpImageStateEpoch();
    if (sync) {
        device.Recorder().Finish();
        download.Invalidate();
        BbFreeCheck::Check(image.info.guest_address, download_size, download.mapped,
                           BbFreeCheck::ImageDownload);
        Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(image.info.guest_address),
                                                  download.mapped, download_size);
        if (!WriteTracking()) {
            buffer_cache.InvalidateMemory(image.info.guest_address, download_size);
        }
    } else {
        device.AfterCompletion(
            [this, device_addr = image.info.guest_address, download, download_size] {
                download.Invalidate();
                BbFreeCheck::Check(device_addr, download_size, download.mapped,
                                   BbFreeCheck::ImageDownload);
                Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(device_addr),
                                                          download.mapped, download_size);
                if (!WriteTracking()) {
                    buffer_cache.InvalidateMemory(device_addr, download_size);
                }
                runtime.GetStagingPool().FreeDeferred(download);
            });
    }
}

void TextureCache::MarkAsMaybeDirty(ImageId image_id, Image& image) {
    if (image.hash == 0) {
        // Initialize hash
        // A fault handler can hold the texture-cache lock here. Precise readbacks must
        // inspect the backing view, rather than fault recursively on protected guest pages.
        image.hash = HashUploadGuestMemory(image.info.guest_address, image.info.guest_size, true);
    }
    image.flags |= ImageFlagBits::MaybeCpuDirty;
    UntrackImage(image_id);
    BumpImageStateEpoch();
}

void TextureCache::InvalidateMemory(VAddr addr, size_t size) {
    std::scoped_lock lock{mutex};
    const auto pages_start = PageManager::GetPageAddr(addr);
    const auto pages_end = PageManager::GetNextPageAddr(addr + size - 1);
    ForEachImageInRegion(pages_start, pages_end - pages_start, [&](ImageId image_id, Image& image) {
        const auto image_begin = image.info.guest_address;
        const auto image_end = image.info.guest_address + image.info.guest_size;
        if (image.Overlaps(addr, size)) {
            if (BbTexLayer::Enabled() && True(image.flags & ImageFlagBits::EngineImmutable)) {
                const auto cur =
                    BbTexLayer::LookupCovering(image.info.guest_address, image.info.guest_size);
                const bool still_live =
                    cur.found && image.engine_tex_gen != 0 && cur.gen == image.engine_tex_gen;
                BbTexLayer::NoteCpuWriteOnImmutable(
                    still_live, addr, size, image.info.guest_address, image.info.guest_size,
                    image.engine_bind_flags, image.engine_dim, image.engine_f39, image.engine_f3a,
                    image.info.size.width, image.info.size.height, u32(image.info.pixel_format),
                    u32(image.info.tile_mode));
                if (BbTexLayer::Active()) {
                    ClearEngineImmutable(image);
                }
            }
            // Modified region overlaps image, so the image was definitely accessed by this fault.
            // Untrack the image, so that the range is unprotected and the guest can write freely.
            image.flags |= ImageFlagBits::CpuDirty;
            PageManager::NoteImageFault(image.info.guest_address, image.info.guest_size,
                                        image.info.size.width, image.info.size.height,
                                        u32(image.info.pixel_format), u32(image.info.tile_mode));
            UntrackImage(image_id);
            BumpImageStateEpoch();
        } else if (pages_end < image_end) {
            // This page access may or may not modify the image.
            // We should not mark it as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            // Remove tracking from this page only.
            UntrackImageHead(image_id);
        } else if (image_begin < pages_start) {
            // This page access does not modify the image but the page should be untracked.
            // We should not mark this image as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            UntrackImageTail(image_id);
        } else {
            // Image begins and ends on this page so it can not receive any more invalidations.
            // We will check it's hash later to see if it really was modified.
            MarkAsMaybeDirty(image_id, image);
        }
    });
}

// bbport BB_IMAGE_WATCH=addr (diagnostics): how the image at that address is used (first 300).
void TextureCache::WatchImage(const Image& image, const char* what) {
    static const u64 watched = [] {
        const char* env = std::getenv("BB_IMAGE_WATCH");
        return env ? std::strtoull(env, nullptr, 0) : 0ull;
    }();
    if (!watched || image.info.guest_address != watched) {
        return;
    }
    static std::atomic<u32> printed{0};
    if (printed.fetch_add(1) < 300) {
        std::printf("Image watch %#llx: %s, flags %#x\n", (unsigned long long)watched, what,
                    u32(image.flags));
    }
}

void TextureCache::InvalidateMemoryFromGPU(VAddr address, size_t max_size) {
    std::scoped_lock lock{mutex};
    // bbport: only an image starting at `address` is affected, so the images over its first byte
    // are all there is to look at (the whole range was walked for every GPU write binding).
    ForEachImageInRegion(address, 1, [&](ImageId image_id, Image& image) {
        static const bool log = std::getenv("BB_IMAGE_SYNC_LOG") != nullptr;
        if (log) {
            static std::atomic<u32> printed{0};
            if (printed.fetch_add(1) < 200) {
                std::printf("Image sync: GPU write %#llx+%#llx over image %#llx %ux%u fmt %u flags %#x%s\n",
                            (unsigned long long)address, (unsigned long long)max_size,
                            (unsigned long long)image.info.guest_address, image.info.size.width,
                            image.info.size.height, u32(image.info.pixel_format), u32(image.flags),
                            image.info.guest_address == address ? "" : " (not at its start: kept)");
            }
        }
        // Only consider images that match base address.
        // TODO: Maybe also consider subresources
        if (image.info.guest_address != address) {
            return;
        }
        // Ensure image is reuploaded when accessed again.
        ClearEngineImmutableOnGpuWrite(image_id, image, "gpu_dirty", true);
        WatchImage(image, "GPU write (marked for refresh)");
        image.flags |= ImageFlagBits::GpuDirty;
        BumpImageStateEpoch();
    });
}

void TextureCache::UnmapMemory(VAddr cpu_addr, size_t size) {
    std::scoped_lock lk{mutex};

    ImageIds deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        // TODO: Download image data back to host.
        FreeImage(id);
    }
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested_info, BindingType binding,
                                          ImageId cache_image_id) {
    auto& cache_image = slot_images[cache_image_id];

    if (!cache_image.info.props.is_depth && !requested_info.props.is_depth) {
        return {};
    }

    const bool stencil_match =
        requested_info.props.has_stencil == cache_image.info.props.has_stencil;
    const bool bpp_match = requested_info.num_bits == cache_image.info.num_bits;

    // If an image in the cache has less slices we need to expand it
    bool recreate = cache_image.info.resources < requested_info.resources;

    switch (binding) {
    case BindingType::Texture:
        // The guest requires a depth sampled texture, but cache can offer only Rxf. Need to
        // recreate the image.
        recreate |= requested_info.props.is_depth && !cache_image.info.props.is_depth;
        break;
    case BindingType::Storage:
        // If the guest is going to use previously created depth as storage, the image needs to be
        // recreated. (TODO: Probably a case with linear rgba8 aliasing is legit)
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::RenderTarget:
        // Render target can have only Rxf format. If the cache contains only Dx[S8] we need to
        // re-create the image.
        ASSERT(!requested_info.props.is_depth);
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::DepthTarget:
        // The guest has requested previously allocated texture to be bound as a depth target.
        // In this case we need to convert Rx float to a Dx[S8] as requested
        recreate |= !cache_image.info.props.is_depth;

        // The guest is trying to bind a depth target and cache has it. Need to be sure that aspects
        // and bpp match
        recreate |= cache_image.info.props.is_depth && !(stencil_match && bpp_match);
        break;
    default:
        break;
    }

    if (recreate) {
        auto new_info = requested_info;
        new_info.resources = std::max(requested_info.resources, cache_image.info.resources);
        new_info.UpdateSize();
        const auto new_image_id = slot_images.insert(device, runtime, slot_image_views, new_info);
        RegisterImage(new_image_id);

        // Inherit image usage
        auto& new_image = slot_images[new_image_id];
        // Supermedo/bloodborne_pc 3a7cde8: reacquire after inserting an image.
        auto& source_image = slot_images[cache_image_id];
        new_image.usage = source_image.usage;
        new_image.flags &= ~ImageFlagBits::Dirty;
        // When creating a depth buffer through overlap resolution don't clear it on first use.
        new_image.info.meta_info.htile_clear_mask = 0;
        runtime.CopyColorAndDepth(&source_image, &new_image);

        // Free the cache image.
        FreeImage(cache_image_id);
        return new_image_id;
    }

    // Will be handled by view
    return cache_image_id;
}

std::tuple<ImageId, int, int> TextureCache::ResolveOverlap(const ImageInfo& image_info,
                                                           BindingType binding,
                                                           ImageId cache_image_id,
                                                           ImageId merged_image_id) {
    auto& cache_image = slot_images[cache_image_id];
    if (cache_image.engine_native || BbTexLayer::IsSentinelAddr(image_info.guest_address)) {
        return {{}, -1, -1};
    }
    const bool safe_to_delete =
        device.CurrentTick() - cache_image.tick_accessed_last > NumFramesBeforeRemoval;

    // Equal address
    if (image_info.guest_address == cache_image.info.guest_address) {
        const u32 lhs_block_size = image_info.num_bits * image_info.num_samples;
        const u32 rhs_block_size = cache_image.info.num_bits * cache_image.info.num_samples;
        if (image_info.BlockDim() != cache_image.info.BlockDim() ||
            lhs_block_size != rhs_block_size) {
            // Very likely this kind of overlap is caused by allocation from a pool.
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        if (const auto depth_image_id = ResolveDepthOverlap(image_info, binding, cache_image_id)) {
            return {depth_image_id, -1, -1};
        }

        // Compressed view of uncompressed image with same block size.
        if (image_info.props.is_block && !cache_image.info.props.is_block) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        if (image_info.guest_size == cache_image.info.guest_size &&
            (image_info.type == AmdGpu::ImageType::Color3D ||
             cache_image.info.type == AmdGpu::ImageType::Color3D)) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        const bool pow2_padding_only =
            image_info.props.is_pow2 != cache_image.info.props.is_pow2 &&
            image_info.tile_mode == cache_image.info.tile_mode &&
            image_info.size == cache_image.info.size &&
            image_info.pitch == cache_image.info.pitch && image_info.resources.levels == 1 &&
            cache_image.info.resources.levels == 1 && image_info.resources.layers == 1 &&
            cache_image.info.resources.layers == 1;

        // Size and resources are less than or equal, use image view.
        if (image_info.pixel_format != cache_image.info.pixel_format ||
            image_info.guest_size <= cache_image.info.guest_size || pow2_padding_only) {
            auto result_id = merged_image_id ? merged_image_id : cache_image_id;
            const auto& result_image = slot_images[result_id];
            return {CanView(result_image.info, image_info) ? result_id : ImageId{}, -1, -1};
        }

        // Size and resources are greater, expand the image.
        if (image_info.type == cache_image.info.type &&
            image_info.resources > cache_image.info.resources) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        // Size is greater but resources are not, because the tiling mode is different.
        // Likely the address is reused for a image with a different tiling mode.
        if (image_info.tile_mode != cache_image.info.tile_mode) {
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        // Enhanced debug logging for unreachable case
        // Calculate expected size based on format and dimensions
        u64 expected_size =
            (static_cast<u64>(image_info.size.width) * static_cast<u64>(image_info.size.height) *
             static_cast<u64>(image_info.size.depth) * static_cast<u64>(image_info.num_bits) / 8);
        LOG_ERROR(Render_Vulkan,
                  "Unresolvable image overlap with equal memory address:\n"
                  "=== OLD IMAGE (cached) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  Last accessed:  tick {}\n"
                  "  Safe to delete: {}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== NEW IMAGE (requested) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== COMPARISON ===\n"
                  "  Same format:           {}\n"
                  "  Same type:             {}\n"
                  "  Same tile mode:        {}\n"
                  "  Same block size:       {}\n"
                  "  Same BlockDim:         {}\n"
                  "  Same pitch:            {}\n"
                  "  Same pow2:             {}\n"
                  "  Same alt tile:         {}\n"
                  "  Old resources <= new:  {} (old: {}, new: {})\n"
                  "  Old size <= new size:  {}\n"
                  "  Expected size (calc):  {} bytes\n"
                  "  Size ratio (new/expected): {:.2f}x\n"
                  "  Size ratio (new/old):  {:.2f}x\n"
                  "  Old vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  New vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  Merged image ID:       {}\n"
                  "  Binding type:          {}\n"
                  "  Current tick:          {}\n"
                  "  Age (ticks since last access): {}",

                  // Old image details
                  cache_image.info.guest_address, cache_image.info.guest_size,
                  Backend::FormatName(cache_image.info.pixel_format),
                  static_cast<int>(cache_image.info.type), cache_image.info.size.width,
                  cache_image.info.size.height, cache_image.info.size.depth, cache_image.info.pitch,
                  cache_image.info.resources.levels, cache_image.info.resources.layers,
                  cache_image.info.num_samples, static_cast<u32>(cache_image.info.tile_mode),
                  cache_image.info.num_bits, +cache_image.info.props.is_block,
                  cache_image.info.guest_size, cache_image.tick_accessed_last, safe_to_delete,
                  bool(cache_image.info.props.is_pow2), cache_image.info.alt_tile,

                  // New image details
                  image_info.guest_address, image_info.guest_size,
                  Backend::FormatName(image_info.pixel_format), static_cast<int>(image_info.type),
                  image_info.size.width, image_info.size.height, image_info.size.depth,
                  image_info.pitch, image_info.resources.levels, image_info.resources.layers,
                  image_info.num_samples, static_cast<u32>(image_info.tile_mode),
                  image_info.num_bits, image_info.props.is_block, image_info.guest_size,
                  bool(image_info.props.is_pow2), image_info.alt_tile,

                  // Comparison
                  (image_info.pixel_format == cache_image.info.pixel_format),
                  (image_info.type == cache_image.info.type),
                  (image_info.tile_mode == cache_image.info.tile_mode),
                  (image_info.num_bits == cache_image.info.num_bits),
                  (image_info.BlockDim() == cache_image.info.BlockDim()),
                  (image_info.pitch == cache_image.info.pitch),
                  (image_info.props.is_pow2 == cache_image.info.props.is_pow2),
                  (image_info.alt_tile == cache_image.info.alt_tile),
                  (cache_image.info.resources <= image_info.resources),
                  cache_image.info.resources.levels, image_info.resources.levels,
                  (cache_image.info.guest_size <= image_info.guest_size), expected_size,

                  // Size ratios
                  static_cast<double>(image_info.guest_size) / expected_size,
                  static_cast<double>(image_info.guest_size) / cache_image.info.guest_size,

                  // Difference between actual and expected sizes with percentages
                  static_cast<s64>(cache_image.info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(cache_image.info.guest_size) / expected_size - 1.0) * 100.0,

                  static_cast<s64>(image_info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(image_info.guest_size) / expected_size - 1.0) * 100.0,

                  merged_image_id.index, static_cast<int>(binding), device.CurrentTick(),
                  device.CurrentTick() - cache_image.tick_accessed_last);

        UNREACHABLE_MSG("Encountered unresolvable image overlap with equal memory address.");
    }

    // Right overlap, the image requested is a possible subresource of the image from cache.
    if (image_info.guest_address > cache_image.info.guest_address) {
        if (auto mip = image_info.MipOf(cache_image.info); mip >= 0) {
            if (auto slice = image_info.SliceOf(cache_image.info, mip); slice >= 0) {
                if (!CanView(cache_image.info, image_info)) {
                    return {{}, -1, -1}; // a separate image (see CanView)
                }
                return {cache_image_id, mip, slice};
            }
        }

        // Image isn't a subresource but a chance overlap.
        if (safe_to_delete) {
            FreeImage(cache_image_id);
        }

        return {{}, -1, -1};
    } else {
        // Left overlap, the image from cache is a possible subresource of the image requested
        if (auto mip = cache_image.info.MipOf(image_info); mip >= 0) {
            if (auto slice = cache_image.info.SliceOf(image_info, mip); slice >= 0) {
                // We have a larger image created and a separate one, representing a subres of it
                // bound as render target. In this case we need to rebind render target.
                if (cache_image.binding.is_target) {
                    cache_image.binding.needs_rebind = 1u;
                    if (merged_image_id) {
                        GetImage(merged_image_id).binding.is_target = 1u;
                    }
                    BumpImageStateEpoch();

                    FreeImage(cache_image_id);
                    return {merged_image_id, -1, -1};
                }

                // We need to have a larger, already allocated image to copy this one into
                if (merged_image_id) {
                    auto& merged_image = slot_images[merged_image_id];
                    runtime.CopyMip(&cache_image, &merged_image, mip, slice);
                    FreeImage(cache_image_id);
                }
            }
        }
    }

    return {merged_image_id, -1, -1};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId image_id) {
    const auto new_image_id = slot_images.insert(device, runtime, slot_image_views, info);
    // bbport: the larger image keeps the usages the old one was given (lazy texture usages; the
    // game grows mip chains a level at a time).
    if (slot_images[image_id].HasAllowedUsage()) {
        slot_images[new_image_id].ApplyNewUsage();
    }
    RegisterImage(new_image_id);

    auto& src_image = slot_images[image_id];
    auto& new_image = slot_images[new_image_id];

    RefreshImage(new_image);
    runtime.CopyImage(&src_image, &new_image);

    if (src_image.binding.is_bound || src_image.binding.is_target) {
        src_image.binding.needs_rebind = 1u;
    }
    BumpImageStateEpoch();

    FreeImage(image_id);
    TrackImage(new_image_id);
    return new_image_id;
}

TextureCache::SentinelHit TextureCache::TryFindSentinelTexture(const ImageDesc& desc) {
    const auto& info = desc.info;
    if (desc.type != BindingType::Texture || !BbTexLayer::NativeEnabled() ||
        !BbTexLayer::IsSentinelAddr(info.guest_address)) {
        return {};
    }
    std::scoped_lock lock{mutex};
    const auto it = sentinel_fast_map.find(info.guest_address);
    if (it == sentinel_fast_map.end() || !it->second.has_view) {
        return {};
    }
    const auto& entry = it->second;
    if (!slot_images.is_allocated(entry.image_id)) {
        return {};
    }
    Image& image = slot_images[entry.image_id];
    if (image.image_uid != entry.image_uid || !image.engine_native ||
        False(image.flags & ImageFlagBits::Registered) ||
        image.info.guest_address != info.guest_address || image.binding.needs_rebind ||
        image.depth_id || True(image.flags & ImageFlagBits::Dirty)) {
        return {};
    }
    // Exact SRV descriptor match; subset mips/layers or reinterpreted formats fall through.
    if (entry.guest_size != info.guest_size || entry.extent != info.size ||
        entry.format != info.pixel_format || entry.type != info.type ||
        entry.resources != info.resources || entry.view_info != desc.view_info ||
        entry.view_backing != image.backing || !slot_image_views.is_allocated(entry.view_id)) {
        return {};
    }
    image.tick_accessed_last = device.CurrentTick();
    TouchImage(image);
    return {entry.image_id, entry.view_id, entry.view_backing};
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_fmt) {
    const auto& info = desc.info;
    ASSERT(info.guest_address != 0);

    std::scoped_lock lock{mutex};

    const bool is_sentinel =
        BbTexLayer::NativeEnabled() && BbTexLayer::IsSentinelAddr(info.guest_address);
    if (is_sentinel && desc.type == BindingType::Texture) {
        if (const auto it = sentinel_fast_map.find(info.guest_address);
            it != sentinel_fast_map.end()) {
            const auto& entry = it->second;
            if (slot_images.is_allocated(entry.image_id)) {
                Image& image = slot_images[entry.image_id];
                if (image.image_uid == entry.image_uid && image.engine_native &&
                    True(image.flags & ImageFlagBits::Registered) &&
                    image.info.guest_address == info.guest_address &&
                    entry.guest_size == info.guest_size && entry.extent == info.size &&
                    entry.format == info.pixel_format && entry.type == info.type &&
                    entry.resources == info.resources && entry.view_info == desc.view_info &&
                    (!exact_fmt || info.pixel_format == image.info.pixel_format)) {
                    image.tick_accessed_last = device.CurrentTick();
                    TouchImage(image);
                    return entry.image_id;
                }
            }
        }
    }

    u64 key_hash = info.guest_address ^ info.guest_size << 17 ^ u64(info.pixel_format) << 40 ^
                   u64(info.size.width) << 24 ^ info.size.height ^ u64(desc.type) << 58 ^
                   u64(exact_fmt) << 63;
    key_hash = (key_hash ^ key_hash >> 33) * 0xFF51AFD7ED558CCDull;
    key_hash = (key_hash ^ key_hash >> 33) * 0xC4CEB9FE1A85EC53ull;
    key_hash ^= key_hash >> 33;
    auto& cached = find_image_cache[key_hash % find_image_cache.size()];
    // An exact match stays valid while that image is registered with the same description;
    // resolved overlaps (views into other images) only until any image registration changes.
    const auto still_exact = [&] {
        if (cached.view_mip >= 0 || cached.view_slice >= 0 || !cached.image_id) {
            return false;
        }
        const Image& image = slot_images[cached.image_id];
        return True(image.flags & ImageFlagBits::Registered) &&
               image.info.guest_address == info.guest_address &&
               image.info.guest_size == info.guest_size && image.info.size == info.size &&
               image.info.pixel_format == info.pixel_format;
    };
    if ((cached.generation == registry_generation.load(std::memory_order_relaxed) || still_exact()) &&
        cached.address == info.guest_address &&
        cached.size == info.guest_size && cached.extent == info.size &&
        cached.format == info.pixel_format && cached.type == info.type &&
        cached.exact_fmt == exact_fmt && cached.binding == desc.type &&
        cached.levels == info.resources.levels && cached.layers == info.resources.layers &&
        !BbToggle::Disabled(BbToggle::FindImageCache)) {
        Image& image = slot_images[cached.image_id];
        CheckEngineImmutableStale(cached.image_id, image);
        image.tick_accessed_last = device.CurrentTick();
        TouchImage(image);
        if (cached.view_mip > 0) {
            desc.view_info.range.base.level = cached.view_mip;
        }
        if (cached.view_slice > 0) {
            desc.view_info.range.base.layer = cached.view_slice;
        }
        return cached.image_id;
    }

    ImageIds image_ids;
    ForEachImageInRegion(info.guest_address, info.guest_size,
                         [&](ImageId image_id, Image& image) { image_ids.push_back(image_id); });

    ImageId image_id{};

    // Check for a perfect match first
    for (const auto& cache_id : image_ids) {
        auto& cache_image = slot_images[cache_id];
        if (cache_image.info.guest_address != info.guest_address) {
            continue;
        }
        if (cache_image.info.guest_size != info.guest_size) {
            continue;
        }
        if (cache_image.info.size != info.size) {
            continue;
        }
        if (!CanView(cache_image.info, info) ||
            (cache_image.info.type != info.type && info.size != Extent3D{1, 1, 1})) {
            continue;
        }
        if (exact_fmt && info.pixel_format != cache_image.info.pixel_format) {
            continue;
        }
        image_id = cache_id;
    }

    // Try to resolve overlaps (if any)
    int view_mip{-1};
    int view_slice{-1};
    if (!image_id && is_sentinel) {
        // Resolve subset mip/layer views directly onto the single adopted native image.
        for (const auto& cache_id : image_ids) {
            const auto& cache_image = slot_images[cache_id];
            if (!cache_image.engine_native || cache_image.info.guest_address != info.guest_address) {
                continue;
            }
            if (cache_image.info.size != info.size ||
                cache_image.info.resources.levels < info.resources.levels ||
                cache_image.info.resources.layers < info.resources.layers ||
                !CanView(cache_image.info, info)) {
                continue;
            }
            image_id = cache_id;
            break;
        }
    } else if (!image_id) {
        for (const auto& cache_id : image_ids) {
            view_mip = -1;
            view_slice = -1;

            const auto& merged_info = image_id ? slot_images[image_id].info : info;
            auto [overlap_image_id, overlap_view_mip, overlap_view_slice] =
                ResolveOverlap(merged_info, desc.type, cache_id, image_id);
            if (overlap_image_id) {
                image_id = overlap_image_id;
                view_mip = overlap_view_mip;
                view_slice = overlap_view_slice;
            }
        }
    }

    if (image_id) {
        Image& image_resolved = slot_images[image_id];
        if (exact_fmt && info.pixel_format != image_resolved.info.pixel_format) {
            // Cannot reuse this image as we need the exact requested format.
            image_id = {};
        } else if (image_resolved.info.resources < info.resources) {
            // The image was clearly picked up wrong.
            FreeImage(image_id);
            image_id = {};
            LOG_WARNING(Render_Vulkan, "Image overlap resolve failed");
        }
    }
    // Create and register a new image
    if (!image_id) {
        if (is_sentinel) {
            const auto native = BbTexLayer::TakeNativeTexture(
                info.guest_address, info.size.width, info.size.height,
                static_cast<u32>(info.resources.levels), static_cast<u32>(info.resources.layers),
                static_cast<u32>(info.pixel_format), info.num_bits / 8u, info.props.is_block);
            if (native.mtl_texture) {
                ImageInfo create_info = info;
                create_info.pixel_format = static_cast<Backend::Format>(native.vk_format);
                create_info.resources.levels = static_cast<s32>(native.levels);
                create_info.resources.layers = static_cast<s32>(native.layers);
                create_info.guest_size =
                    static_cast<u32>(std::max<u64>(info.guest_size, native.guest_saved_bytes));
                Vulkan::UniqueImage::ScopedNativeTextureAdoption adopt(native.mtl_texture,
                                                                       native.size_bytes);
                image_id = slot_images.insert(device, runtime, slot_image_views, create_info);
                auto& created = slot_images[image_id];
                created.engine_native = true;
                created.flags &= ~ImageFlagBits::Dirty;
                created.flags |= ImageFlagBits::EngineImmutable;
                created.engine_unwatched = true;
                created.allowed_storage = false;
                created.allowed_format_views = true;
                created.prompt_icon = native.prompt_icon;
                created.prompt_atlas = native.prompt_atlas;
                if (created.prompt_atlas) {
                    ++created.prompt_upload;
                }
            } else {
                static std::atomic<u32> miss_logs{0};
                if (miss_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_WARNING(Render_Vulkan,
                                "Tex layer: missing native texture for sentinel {:#x} {}x{} L:{} M:{}",
                                info.guest_address, info.size.width, info.size.height,
                                info.resources.layers, info.resources.levels);
                }
                ImageInfo fallback_info = info;
                fallback_info.resources.layers =
                    std::clamp<u32>(fallback_info.resources.layers, 1u, 2048u);
                fallback_info.size.width = std::clamp<u32>(fallback_info.size.width, 1u, 16384u);
                fallback_info.size.height = std::clamp<u32>(fallback_info.size.height, 1u, 16384u);
                fallback_info.size.depth = std::clamp<u32>(fallback_info.size.depth, 1u, 2048u);
                const u32 max_dim = std::max(
                    {fallback_info.size.width, fallback_info.size.height, fallback_info.size.depth});
                const u32 max_levels = static_cast<u32>(std::bit_width(max_dim));
                fallback_info.resources.levels =
                    std::clamp<u32>(fallback_info.resources.levels, 1u, max_levels);
                image_id = slot_images.insert(device, runtime, slot_image_views, fallback_info);
                auto& created = slot_images[image_id];
                created.engine_native = true;
                created.flags &= ~ImageFlagBits::Dirty;
                created.engine_unwatched = true;
                created.allowed_storage = false;
                created.allowed_format_views = true;
            }
        } else {
            image_id = slot_images.insert(device, runtime, slot_image_views, info);
            // bbport: a texture first bound as storage or in another pixel format gets those usages
            // now rather than an upgrade copy at its first view (lazy texture usages).
            if (auto& created = slot_images[image_id]; created.NeededUsage(desc.view_info)) {
                created.ApplyNewUsage();
            }
        }
        RegisterImage(image_id);
    }

    Image& image = slot_images[image_id];
    if (is_sentinel && desc.type == BindingType::Texture && image.engine_native) {
        const auto it = sentinel_fast_map.find(info.guest_address);
        const bool preserve_primary =
            it != sentinel_fast_map.end() && it->second.has_view &&
            it->second.image_id == image_id && it->second.image_uid == image.image_uid;
        if (!preserve_primary) {
            const bool had_pending = it != sentinel_fast_map.end() && !it->second.has_view;
            sentinel_fast_map[info.guest_address] = SentinelFastEntry{
                .image_id = image_id,
                .image_uid = image.image_uid,
                .guest_size = info.guest_size,
                .extent = info.size,
                .format = info.pixel_format,
                .type = info.type,
                .resources = info.resources,
                .view_info = desc.view_info,
                .has_view = false,
            };
            if (!had_pending) {
                sentinel_pending_views.fetch_add(1, std::memory_order_release);
            }
        }
    }
    CheckEngineImmutableStale(image_id, image);
    image.tick_accessed_last = device.CurrentTick();
    TouchImage(image);

    // If the image requested is a subresource of the image from cache record its location.
    if (view_mip > 0) {
        desc.view_info.range.base.level = view_mip;
    }
    if (view_slice > 0) {
        desc.view_info.range.base.layer = view_slice;
    }

    cached = FindImageCacheEntry{
        .address = info.guest_address,
        .size = info.guest_size,
        .extent = info.size,
        .format = info.pixel_format,
        .type = info.type,
        .exact_fmt = exact_fmt,
        .binding = desc.type,
        .levels = info.resources.levels,
        .layers = info.resources.layers,
        .generation = registry_generation.load(std::memory_order_relaxed),
        .image_id = image_id,
        .view_mip = view_mip,
        .view_slice = view_slice,
    };
    return image_id;
}

ImageId TextureCache::FindImageFromRange(VAddr address, size_t size, bool ensure_valid) {
    ImageIds image_ids;
    ForEachImageInRegion(address, size, [&](ImageId image_id, Image& image) {
        if (image.info.guest_address != address) {
            return;
        }
        if (ensure_valid && !image.SafeToDownload()) {
            return;
        }
        image_ids.push_back(image_id);
    });
    if (image_ids.size() == 1) {
        // Sometimes image size might not exactly match with requested buffer size
        // If we only found 1 candidate image use it without too many questions.
        return image_ids.back();
    }
    if (!image_ids.empty()) {
        for (s32 i = 0; i < image_ids.size(); ++i) {
            Image& image = slot_images[image_ids[i]];
            if (image.info.guest_size == size) {
                return image_ids[i];
            }
        }
        LOG_WARNING(Render_Vulkan,
                    "Failed to find exact image match for copy addr={:#x}, size={:#x}", address,
                    size);
    }
    return {};
}

ImageView& TextureCache::FindTexture(ImageId image_id, const ImageDesc& desc, ViewMemo* memo,
                                     bool refresh) {
    Image& image = slot_images[image_id];
    const void* const old_backing = image.backing;
    WatchImage(image, refresh ? "texture (refresh)" : "texture (no refresh)");
    if (desc.type == BindingType::Storage) {
        ClearEngineImmutableOnGpuWrite(image_id, image, "storage", false);
        image.flags |= ImageFlagBits::GpuModified;
        image.gpu_write_tick = device.CurrentTick();
        BumpImageStateEpoch();
        if (readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8) &&
            image.info.guest_address != 0) {
            std::unique_lock lk{download_images_mutex};
            download_images.emplace(image_id);
            downloads_queued.store(true, std::memory_order_release);
        }
    }
    if (refresh) {
        UpdateImage(image_id);
    }
    if (image.backing != old_backing) {
        BumpImageStateEpoch();
    }
    if (memo && !BbToggle::Disabled(BbToggle::TextureViewMemo)) {
        if (memo->image_id == image_id && memo->backing == image.backing && memo->view_id) {
            return slot_image_views[memo->view_id];
        }
        ImageView& view = image.FindView(desc.view_info);
        const auto& ids = image.backing->image_view_ids;
        const u32 last = image.backing->last_view;
        const ImageViewId view_id =
            last < ids.size() && &slot_image_views[ids[last]] == &view ? ids[last] : ids.back();
        memo->image_id = image_id;
        memo->backing = image.backing;
        memo->view_id = view_id;
        if (sentinel_pending_views.load(std::memory_order_acquire) != 0 &&
            desc.type == BindingType::Texture && image.engine_native &&
            BbTexLayer::NativeEnabled() && image.IsTracked() && !image.binding.needs_rebind &&
            !image.depth_id && False(image.flags & ImageFlagBits::Dirty)) {
            std::scoped_lock lock{mutex};
            if (const auto it = sentinel_fast_map.find(image.info.guest_address);
                it != sentinel_fast_map.end() && !it->second.has_view &&
                it->second.image_id == image_id && it->second.image_uid == image.image_uid &&
                it->second.view_info == desc.view_info) {
                it.value().view_id = view_id;
                it.value().view_backing = image.backing;
                it.value().has_view = true;
                sentinel_pending_views.fetch_sub(1, std::memory_order_release);
            }
        }
        return view;
    }
    ImageView& view = image.FindView(desc.view_info);
    if (sentinel_pending_views.load(std::memory_order_acquire) != 0 &&
        desc.type == BindingType::Texture && image.engine_native &&
        BbTexLayer::NativeEnabled() && image.IsTracked() && !image.binding.needs_rebind &&
        !image.depth_id && False(image.flags & ImageFlagBits::Dirty)) {
        const auto& ids = image.backing->image_view_ids;
        const u32 last = image.backing->last_view;
        const ImageViewId view_id =
            last < ids.size() && &slot_image_views[ids[last]] == &view ? ids[last] : ids.back();
        std::scoped_lock lock{mutex};
        if (const auto it = sentinel_fast_map.find(image.info.guest_address);
            it != sentinel_fast_map.end() && !it->second.has_view &&
            it->second.image_id == image_id && it->second.image_uid == image.image_uid &&
            it->second.view_info == desc.view_info) {
            it.value().view_id = view_id;
            it.value().view_backing = image.backing;
            it.value().has_view = true;
            sentinel_pending_views.fetch_sub(1, std::memory_order_release);
        }
    }
    return view;
}

ImageView& TextureCache::FindRenderTarget(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    WatchImage(image, "render target");
    ClearEngineImmutableOnGpuWrite(image_id, image, "rt", false);
    image.flags |= ImageFlagBits::GpuModified;
    image.gpu_write_tick = device.CurrentTick();
    BumpImageStateEpoch();
    if (readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8)) {
        std::unique_lock lk{download_images_mutex};
        download_images.emplace(image_id);
        downloads_queued.store(true, std::memory_order_release);
    }
    image.usage.render_target = 1u;
    UpdateImage(image_id);

    // Register meta data for this color buffer
    if (desc.info.meta_info.cmask_addr) {
        surface_metas.emplace(desc.info.meta_info.cmask_addr,
                              MetaDataInfo{.type = MetaType::CMask});
        image.info.meta_info.cmask_addr = desc.info.meta_info.cmask_addr;
    }

    if (desc.info.meta_info.fmask_addr) {
        surface_metas.emplace(desc.info.meta_info.fmask_addr,
                              MetaDataInfo{.type = MetaType::FMask});
        image.info.meta_info.fmask_addr = desc.info.meta_info.fmask_addr;
    }

    return image.FindView(desc.view_info, false);
}

ImageView& TextureCache::FindDepthTarget(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    WatchImage(image, "depth target");
    ClearEngineImmutableOnGpuWrite(image_id, image, "dt", false);
    image.flags |= ImageFlagBits::GpuModified;
    image.gpu_write_tick = device.CurrentTick();
    BumpImageStateEpoch();
    image.usage.depth_target = 1u;
    UpdateImage(image_id);

    // Register meta data for this depth buffer
    if (desc.info.meta_info.htile_addr) {
        surface_metas.emplace(desc.info.meta_info.htile_addr,
                              MetaDataInfo{.type = MetaType::HTile,
                                           .clear_mask = image.info.meta_info.htile_clear_mask});
        image.info.meta_info.htile_addr = desc.info.meta_info.htile_addr;
    }

    // If there is a stencil attachment, link depth and stencil.
    if (desc.info.stencil_addr != 0) {
        ImageId stencil_id{};
        ForEachImageInRegion(desc.info.stencil_addr, desc.info.stencil_size,
                             [&](ImageId image_id, Image& image) {
                                 if (image.info.guest_address == desc.info.stencil_addr) {
                                     stencil_id = image_id;
                                 }
                             });
        if (!stencil_id) {
            ImageInfo info{};
            info.guest_address = desc.info.stencil_addr;
            info.guest_size = desc.info.stencil_size;
            info.size = desc.info.size;
            stencil_id = slot_images.insert(device, runtime, slot_image_views, info);
            RegisterImage(stencil_id);
        }
        Image& stencil_image = slot_images[stencil_id];
        TouchImage(stencil_image);
        // Supermedo/bloodborne_pc 3a7cde8: look up the depth image after insertion.
        stencil_image.AssociateDepth(image_id, slot_images[image_id].image_uid);
    }

    return slot_images[image_id].FindView(desc.view_info, false);
}

void TextureCache::RefreshImage(Image& image) {
    if (image.engine_native) {
        if (True(image.flags & ImageFlagBits::Dirty)) {
            image.flags &= ~ImageFlagBits::Dirty;
            BumpImageStateEpoch();
        }
        return;
    }
    WatchImage(image, "refresh entered");
    if (False(image.flags & ImageFlagBits::Dirty) || image.info.num_samples > 1) {
        return;
    }
    BumpImageStateEpoch();
    BbStats::Timer timer{BbStats::t_refresh};

    RENDERER_TRACE;
    TRACE_HINT(fmt::format("{:x}:{:x}", image.info.guest_address, image.info.guest_size));

    // An unchanged CPU copy cannot suppress an upload from a newer GPU buffer source.
    if (True(image.flags & ImageFlagBits::MaybeCpuDirty) &&
        False(image.flags & (ImageFlagBits::CpuDirty | ImageFlagBits::GpuDirty))) {
        // The image size should be less than page size to be considered MaybeCpuDirty
        // So this calculation should be very uncommon and reasonably fast
        // bbport (from bmy/bbport-mac): the whole image, as MarkAsMaybeDirty hashes it. Its first
        // 64 pixels alone missed writes elsewhere in it: the item picture on the loading screen
        // (its corner stays transparent) stayed empty until loading ended.
        const u64 hash = HashUploadGuestMemory(image.info.guest_address, image.info.guest_size, true);
        if (image.hash == hash) {
            image.flags &= ~ImageFlagBits::MaybeCpuDirty;
            return;
        }
        image.hash = hash;
    }

    const u32 num_layers = image.info.resources.layers;
    const u32 num_mips = image.info.resources.levels;
    // bbport 0.6 (8185b88): recognise the game's key-guide images by their bytes. Hash only
    // candidate sizes; generated prompt pixels stay in the renderer, never in guest memory.
    if (num_layers == 1 && num_mips == 1 && image.info.props.is_block) {
        const auto* bytes = reinterpret_cast<const u8*>(image.info.guest_address);
        image.prompt_icon = image.info.size.width == 32 && image.info.size.height == 32 &&
                                    image.info.guest_size >= BbPrompts::GameIconSize *
                                                                    BbPrompts::GameIconSize
                                ? u8(BbPrompts::IconOf(bytes, 1024)) : 0;
        image.prompt_atlas = u8(BbPrompts::AtlasOf(bytes, image.info.guest_size,
                                                   image.info.size.width, image.info.size.height));
        if (image.prompt_atlas) ++image.prompt_upload;
    }
    const bool is_gpu_modified = True(image.flags & ImageFlagBits::GpuModified);
    const bool is_gpu_dirty = True(image.flags & ImageFlagBits::GpuDirty);
    static const bool sync_log = std::getenv("BB_IMAGE_SYNC_LOG") != nullptr;
    if (sync_log && is_gpu_dirty) {
        static std::atomic<u32> printed{0};
        if (printed.fetch_add(1) < 100) {
            std::printf("Image sync: refresh of %#llx (%ux%u) from memory the GPU wrote, flags %#x\n",
                        (unsigned long long)image.info.guest_address, image.info.size.width,
                        image.info.size.height, u32(image.flags));
        }
    }

    if (sync_log) {
        // BB_IMAGE_SYNC_LOG: the images refreshed most per 5 s (any reason), with their flags.
        struct Refreshes {
            u64 count = 0, bytes = 0;
            u32 width = 0, height = 0, format = 0, tiling = 0, flags = 0;
        };
        static std::mutex refresh_mutex;
        static std::unordered_map<VAddr, Refreshes> refreshes;
        static auto window_start = std::chrono::steady_clock::now();
        std::scoped_lock lk{refresh_mutex};
        auto& r = refreshes[image.info.guest_address];
        r = {r.count + 1,
             r.bytes + image.info.guest_size,
             image.info.size.width,
             image.info.size.height,
             u32(image.info.pixel_format),
             u32(image.info.tile_mode),
             r.flags | u32(image.flags)};
        if (const auto now = std::chrono::steady_clock::now();
            now - window_start >= std::chrono::seconds(5)) {
            std::vector<std::pair<VAddr, Refreshes>> top(refreshes.begin(), refreshes.end());
            std::ranges::sort(top, std::greater{}, [](const auto& e) { return e.second.bytes; });
            std::string text;
            for (size_t i = 0; i < std::min<size_t>(top.size(), 5); ++i) {
                const auto& [address, e] = top[i];
                text += fmt::format(" {:#x} {}x{} fmt {} tile {}: {}x {:.0f} MB flags {:#x};",
                                    address, e.width, e.height, e.format, e.tiling, e.count,
                                    e.bytes / 1e6, e.flags);
            }
            std::printf("Image refreshes (5 s, %zu images):%s\n", refreshes.size(), text.c_str());
            refreshes.clear();
            window_start = now;
        }
    }
    BbStats::image_upload_bytes.fetch_add(image.info.guest_size, std::memory_order_relaxed);
    boost::container::small_vector<Backend::BufferImageCopy, 14> image_copies;
    const bool baseline = UploadBaselinesEnabled();
    const bool protect = is_gpu_modified && !is_gpu_dirty;
    const bool writable = image.usage.storage || image.usage.render_target ||
                          image.usage.depth_target;
    for (u32 m = 0; m < num_mips; m++) {
        const u32 width = std::max(image.info.size.width >> m, 1u);
        const u32 height = std::max(image.info.size.height >> m, 1u);
        const u32 depth =
            image.info.props.is_volume ? std::max(image.info.size.depth >> m, 1u) : 1u;
        const auto [mip_size, mip_pitch, mip_height, mip_offset] = image.info.mips_layout[m];

        // Supermedo/bloodborne_pc 7e8bd6c1 (devilismyfriend), with 136a72d0's
        // upload-cost limit (Supermedo): establish the CPU baseline before a GPU write.
        // Unchanged guest bytes must not replace newer image contents. Large streamed
        // textures are not hashed unless writable or already modified by the GPU.
        // Without baselines: every upload of a GPU-modified image keeps its mip hashes, the first
        // one too (it is GpuDirty), else the first refresh after the GPU wrote it found no hash
        // and uploaded unchanged guest memory over the GPU's data: the character creator's
        // exposure (1x1, written by a compute shader) went to 0, no character. From bbport 0.6
        // (8185b88, deadinside28/bloodborne_pc, issue #178).
        if (baseline ? NeedsImageUploadHash(mip_size, is_gpu_modified, is_gpu_dirty, writable)
                     : is_gpu_modified) {
            const u64 hash = HashUploadGuestMemory(image.info.guest_address + mip_offset, mip_size,
                                                 protect);
            auto& state = image.mip_hashes[m];
            if (baseline) {
                if (UploadHashStatsEnabled() && !state.valid) {
                    upload_hash_counters.first_baselines.fetch_add(1, std::memory_order_relaxed);
                }
                if (!state.ShouldUpload(hash, is_gpu_modified, is_gpu_dirty)) {
                    if (UploadHashStatsEnabled()) {
                        upload_hash_counters.skips.fetch_add(1, std::memory_order_relaxed);
                    }
                    continue;
                }
            } else {
                // Diagnostic comparison with the previous baseline timing.
                if (protect && state.value == hash) {
                    continue;
                }
                state.value = hash;
            }
        }

        const u32 extent_width = mip_pitch ? std::min(mip_pitch, width) : width;
        const u32 extent_height = mip_height ? std::min(mip_height, height) : height;
        image_copies.push_back({
            .buffer_offset = mip_offset,
        .buffer_row_length = mip_pitch,
        .buffer_image_height = mip_height,
        .aspect = Vulkan::FromVk(image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil),
        .level = m,
        .base_layer = 0,
        .layers = num_layers,
        .width = extent_width,
        .height = extent_height,
        .depth = depth,
        });
    }

    WatchImage(image, image_copies.empty() ? "refresh: nothing to copy" : "refresh: uploading");
    if (image_copies.empty()) {
        image.flags &= ~ImageFlagBits::Dirty;
        return;
    }

    device.Recorder().EndPass();

    const auto [in_buffer, in_offset] =
        buffer_cache.ObtainBufferForImage(image.info.guest_address, image.info.guest_size);
    const auto [buffer, offset] = tile_manager.DetileImage(in_buffer, in_offset, image.info);
    for (auto& copy : image_copies) {
        copy.buffer_offset += offset;
    }

    runtime.UploadImage(&image, buffer, image_copies);
}

u64 TextureCache::GetSampler(const AmdGpu::Sampler& sampler,
                             AmdGpu::BorderColorBuffer border_color_base,
                             const bool is_depth, float extra_lod_bias) {
    static_assert(sizeof(AmdGpu::Sampler) == 16);
    // Per-thread direct-mapped cache keyed by instance ID, full S#, and LOD/depth bits.
    // Invalidated by samplers_gc_generation whenever GC erases a sampler; sampler_cache_id
    // prevents slots from matching a recreated TextureCache at the same address.
    struct SamplerCacheSlot {
        u64 cache_id = 0;
        u64 raw0 = 0;
        u64 raw1 = 0;
        u64 extra_key = 0;
        u64 hash = 0;
        u64 native = 0;
        u64 gen = 0;
        u64 touched_tick = ~0ULL;
    };
    static constexpr size_t kCacheBits = 6;
    static constexpr size_t kCacheSize = size_t{1} << kCacheBits;
    thread_local std::array<SamplerCacheSlot, kCacheSize> cache{};

    const u64 extra_key = (u64(std::bit_cast<u32>(extra_lod_bias)) << 1) | u64(is_depth);
    const u64 mix = sampler.raw0 ^ (sampler.raw1 * 0x9e3779b97f4a7c15ull) ^ extra_key;
    auto& slot = cache[((mix ^ (mix >> 32)) * 0x9e3779b97f4a7c15ull) >> (64 - kCacheBits)];

    const u64 gen_now = samplers_gc_generation.load(std::memory_order_acquire);
    const bool hit = slot.cache_id == sampler_cache_id && slot.raw0 == sampler.raw0 &&
                     slot.raw1 == sampler.raw1 && slot.extra_key == extra_key &&
                     slot.gen == gen_now;
    if (hit) {
        const u64 tick = gc_tick_atomic.load(std::memory_order_relaxed);
        if (slot.touched_tick == tick) {
            return slot.native;
        }
        std::scoped_lock lock{samplers_mutex};
        const u64 gen_locked = samplers_gc_generation.load(std::memory_order_relaxed);
        if (gen_locked == slot.gen) {
            if (const auto it = samplers.find(slot.hash); it != samplers.end()) {
                const u64 tick_locked = gc_tick_atomic.load(std::memory_order_relaxed);
                sampler_lru_cache.Touch(it->second.lru_id, tick_locked);
                slot.touched_tick = tick_locked;
                slot.native = it->second.Native();
                return slot.native;
            }
        }
    }

    // Compare and plain uses of one S# need separate samplers; so do extra LOD biases.
    const u64 hash = HashCombine(HashCombine(XXH3_64bits(&sampler, sizeof(sampler)), is_depth),
                                 u64(std::bit_cast<u32>(extra_lod_bias)));

    std::scoped_lock lock{samplers_mutex};
    const u64 tick_locked = gc_tick_atomic.load(std::memory_order_relaxed);
    const auto [it, new_sampler] = samplers.try_emplace(hash, device, sampler, border_color_base,
                                                        is_depth, extra_lod_bias);
    if (new_sampler) {
        it.value().lru_id = sampler_lru_cache.Insert(hash, tick_locked);
    } else {
        sampler_lru_cache.Touch(it->second.lru_id, tick_locked);
    }
    const u64 native = it->second.Native();
    slot = {
        .cache_id = sampler_cache_id,
        .raw0 = sampler.raw0,
        .raw1 = sampler.raw1,
        .extra_key = extra_key,
        .hash = hash,
        .native = native,
        .gen = samplers_gc_generation.load(std::memory_order_relaxed),
        .touched_tick = tick_locked,
    };
    return native;
}

void TextureCache::RegisterImage(ImageId image_id) {
    BbStats::images_registered.fetch_add(1, std::memory_order_relaxed);
    Image& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    if (BbTexLayer::Enabled()) {
        // Sample epoch before LookupCovering so a concurrent release forces a re-check.
        const u64 epoch = BbTexLayer::ReleaseEpoch();
        const auto res =
            BbTexLayer::LookupCovering(image.info.guest_address, image.info.guest_size);
        image.engine_matched = res.found;
        image.engine_bind_flags = res.bind_flags;
        image.engine_dim = res.dim;
        image.engine_f39 = res.flags39;
        image.engine_f3a = res.flags3a;
        image.engine_tex_gen = res.gen;
        image.engine_check_epoch = epoch;
        const bool mark_imm = res.immutable && False(image.flags & ImageFlagBits::GpuModified) &&
                              image.info.num_samples == 1;
        if (mark_imm) {
            image.flags |= ImageFlagBits::EngineImmutable;
        }
        BbTexLayer::NoteImageRegistered(res.found, mark_imm, image.info.guest_size);
    }
    ++registry_generation;
    BumpImageStateEpoch();
    const u64 aligned_size = Common::AlignUp(image.info.guest_size, 1024);
    total_used_memory += aligned_size;
    if (!image.engine_native) {
        non_native_image_bytes += aligned_size;
    }
    BbStats::live_image_bytes.fetch_add(aligned_size, std::memory_order_relaxed);
    BbStats::live_images.fetch_add(1, std::memory_order_relaxed);
    image.lru_id = image.engine_native ? kInvalidLruId : lru_cache.Insert(image_id, gc_tick);
    image.lru_touched_tick = gc_tick;
    ForEachPage(image.info.guest_address, image.info.guest_size,
                [this, image_id](u64 page) { page_table[page].push_back(image_id); });
}

void TextureCache::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already unregistered image");
    image.flags &= ~ImageFlagBits::Registered;
    if (BbTexLayer::Enabled()) {
        BbTexLayer::NoteImageUnregistered(image.engine_matched,
                                          True(image.flags & ImageFlagBits::EngineImmutable),
                                          image.info.guest_size);
        image.flags &= ~ImageFlagBits::EngineImmutable;
        image.engine_matched = false;
        image.engine_tex_gen = 0;
    }
    ++registry_generation;
    BumpImageStateEpoch();
    if (!image.engine_native && image.lru_id != kInvalidLruId) {
        lru_cache.Free(image.lru_id);
        image.lru_id = kInvalidLruId;
    }
    const u64 aligned_size = Common::AlignUp(image.info.guest_size, 1024);
    total_used_memory = total_used_memory > aligned_size ? total_used_memory - aligned_size : 0;
    if (!image.engine_native) {
        non_native_image_bytes =
            non_native_image_bytes > aligned_size ? non_native_image_bytes - aligned_size : 0;
    }
    BbStats::live_image_bytes.fetch_sub(aligned_size, std::memory_order_relaxed);
    BbStats::live_images.fetch_sub(1, std::memory_order_relaxed);
    ForEachPage(image.info.guest_address, image.info.guest_size, [this, image_id](u64 page) {
        const auto page_it = page_table.find(page);
        if (page_it == nullptr) {
            UNREACHABLE_MSG("Unregistering unregistered page=0x{:x}", page << PageShift);
            return;
        }
        auto& image_ids = *page_it;
        const auto vector_it = std::ranges::find(image_ids, image_id);
        if (vector_it == image_ids.end()) {
            ASSERT_MSG(false, "Unregistering unregistered image in page=0x{:x}", page << PageShift);
            return;
        }
        image_ids.erase(vector_it);
    });
}

void TextureCache::TrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (!(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_begin = image.info.guest_address;
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image_begin == image.track_addr && image_end == image.track_addr_end) {
        return;
    }

    if (!image.IsTracked()) {
        // Re-track the whole image
        image.track_addr = image_begin;
        image.track_addr_end = image_end;
        if (image.engine_native) {
            image.engine_unwatched = true;
        } else if (BbTexLayer::Active() && True(image.flags & ImageFlagBits::EngineImmutable) &&
                   False(image.flags & ImageFlagBits::GpuModified)) {
            image.engine_unwatched = true;
            BbTexLayer::NoteWatcherSkipped();
        } else {
            image.engine_unwatched = false;
            tracker.UpdatePageWatchers<1>(image_begin, image.info.guest_size);
        }
    } else {
        if (image_begin < image.track_addr) {
            TrackImageHead(image_id);
        }
        if (image.track_addr_end < image_end) {
            TrackImageTail(image_id);
        }
    }
}

void TextureCache::TrackImageHead(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (!(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_begin = image.info.guest_address;
    if (image_begin == image.track_addr) {
        return;
    }
    ASSERT(image.track_addr != 0 && image_begin < image.track_addr);
    const auto size = image.track_addr - image_begin;
    image.track_addr = image_begin;
    if (!image.engine_unwatched) {
        tracker.UpdatePageWatchers<1>(image_begin, size);
    }
}

void TextureCache::TrackImageTail(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (!(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image_end == image.track_addr_end) {
        return;
    }
    ASSERT(image.track_addr_end != 0 && image.track_addr_end < image_end);
    const auto addr = image.track_addr_end;
    const auto size = image_end - image.track_addr_end;
    image.track_addr_end = image_end;
    if (!image.engine_unwatched) {
        tracker.UpdatePageWatchers<1>(addr, size);
    }
}

void TextureCache::UntrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (!image.IsTracked()) {
        return;
    }
    const auto addr = image.track_addr;
    const auto size = image.track_addr_end - image.track_addr;
    const bool unwatched = image.engine_unwatched;
    image.track_addr = 0;
    image.track_addr_end = 0;
    image.engine_unwatched = false;
    if (size != 0 && !unwatched) {
        tracker.UpdatePageWatchers<false>(addr, size);
    }
}

void TextureCache::UntrackImageHead(ImageId image_id) {
    auto& image = slot_images[image_id];
    const auto image_begin = image.info.guest_address;
    if (!image.IsTracked() || image.engine_unwatched || image_begin < image.track_addr) {
        return;
    }
    const auto addr = tracker.GetNextPageAddr(image_begin);
    const auto size = addr - image_begin;
    image.track_addr = addr;
    BumpImageStateEpoch();
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
    tracker.UpdatePageWatchers<false>(image_begin, size);
}

void TextureCache::UntrackImageTail(ImageId image_id) {
    auto& image = slot_images[image_id];
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (!image.IsTracked() || image.engine_unwatched || image.track_addr_end < image_end) {
        return;
    }
    ASSERT(image.track_addr_end != 0);
    const auto addr = tracker.GetPageAddr(image_end);
    const auto size = image_end - addr;
    image.track_addr_end = addr;
    BumpImageStateEpoch();
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
    tracker.UpdatePageWatchers<false>(addr, size);
}

void TextureCache::GarbageCollectImages() {
    if (device.GetCapabilities().memory_report) {
        const auto memory = device.ReportMemory();
        total_used_memory = memory.used;
        // bbport: on integrated GPUs (Steam Deck) the usage covers system-memory heaps holding
        // much more than images (buffers backing guest memory), and the startup budget left
        // ~1 GB after its 8 GB system reserve: usage stayed above the critical mark, so the
        // collector evicted images used two or three frames ago on every submission and wrote
        // GPU-written ones back. Compare with the driver's current budget instead.
        // BB_GC_BUDGET_MB=N: this rule with a fixed budget on any GPU (tests on a desktop).
        // BB_GC_BUDGET_CAP_MB=N (run.sh sets 5120 in the low-memory mode): the driver's budget,
        // but never more than N. Metal's budget is the working set (13.3 GiB on an 18 GB M3 Pro),
        // whose 70% trigger let the cache grow for hours (issue #22: textures 1,059 -> 2,365 MiB
        // and Metal 4.0 -> 6.1 GB in 2 h); capped at 5120 a 30-minute walk kept Metal at
        // 3.5-3.6 GB and textures at 720-840 MiB, at 30 FPS with no frame over 150 ms.
        static const u64 forced_budget = [] {
            const char* env = std::getenv("BB_GC_BUDGET_MB");
            return env ? std::strtoull(env, nullptr, 10) << 20 : 0;
        }();
        static const u64 budget_cap = [] {
            const char* env = std::getenv("BB_GC_BUDGET_CAP_MB");
            return env ? std::strtoull(env, nullptr, 10) << 20 : 0;
        }();
        if (device.GetCapabilities().integrated || forced_budget) {
            u64 budget = forced_budget ? forced_budget : memory.budget;
            if (!forced_budget && budget_cap && (budget == 0 || budget > budget_cap)) {
                budget = budget_cap;
            }
            if (budget != 0) {
                trigger_gc_memory = budget / 10 * 7;
                pressure_gc_memory = budget / 100 * 85;
                critical_gc_memory = budget / 100 * 95;
            }
        }
    }
    BbStats::gc_used_bytes.store(total_used_memory, std::memory_order_relaxed);
    BbStats::gc_trigger_bytes.store(trigger_gc_memory, std::memory_order_relaxed);
    BbStats::gc_critical_bytes.store(critical_gc_memory, std::memory_order_relaxed);
    // bbport: gc_tick (one per guest submission, hundreds a second) at each of the last 64
    // seconds, for ages in seconds. The usage compared is all of our VRAM, not only images: on a
    // discrete GPU it stays over the trigger, where an age of 16 ticks (~3 frames) evicted every
    // texture briefly off screen and uploaded it again. Below the pressure mark an image goes
    // once unused for BB_GC_IDLE_SECONDS (20): the textures of an area left behind.
    const u64 second = u64(std::chrono::duration_cast<std::chrono::seconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count());
    if (second != gc_second) {
        gc_second = second;
        // bbport: the driver's budget for our process, once a second: near it the collector evicts
        // by submissions (as before 0.5) rather than keeping textures for seconds (NoteVramShort).
        if (device.GetCapabilities().memory_report && !device.GetCapabilities().integrated) {
            const u64 budget = device.ReportMemory().budget;
            if (budget != 0 && total_used_memory >= budget / 100 * 92 &&
                vram_short_until.load(std::memory_order_relaxed) < second + 2) {
                vram_short_until.store(second + 2, std::memory_order_relaxed);
            }
        }
        BbStats::coarse_second.store(u32(second), std::memory_order_relaxed);
        gc_tick_at_second[second % gc_tick_at_second.size()] = gc_tick;
#if defined(__APPLE__) && TARGET_OS_IPHONE
        ios_avail_bytes = os_proc_available_memory();
#endif
    }
    if (BbToggle::Disabled(BbToggle::TextureCollector)) {
        return;
    }
#if defined(__APPLE__) && TARGET_OS_IPHONE
    const bool os_pressure_eligible = non_native_image_bytes > (256ULL << 20);
    const bool os_trigger = os_pressure_eligible && ios_avail_bytes < (2560ULL << 20);
    const bool os_pressure = os_pressure_eligible && ios_avail_bytes < (1536ULL << 20);
    const bool os_critical = os_pressure_eligible && ios_avail_bytes < (768ULL << 20);
#else
    constexpr bool os_trigger = false;
    constexpr bool os_pressure = false;
    constexpr bool os_critical = false;
#endif
    if (total_used_memory < trigger_gc_memory && !os_trigger) {
        return;
    }
    static const u64 idle_seconds = [] {
        const char* env = std::getenv("BB_GC_IDLE_SECONDS");
        return std::clamp<u64>(env ? std::strtoull(env, nullptr, 10) : 20, 1, 63);
    }();
    // Under pressure an image goes once unused for BB_GC_PRESSURE_IDLE_SECONDS (5), over the
    // critical mark for 1 s first, and only then by submissions as before (80/160 ticks, a
    // fraction of a second). On cards up to 8 GB the pressure mark is 40 % of the budget: the
    // usage stayed over it, so textures off screen for a moment were evicted and uploaded again
    // when the camera turned back (9000 a minute with a 4.5 GB budget), read over the bus each
    // time: NVIDIA testers saw the frame rate fall the longer they played.
    static const u64 pressure_idle_seconds = [] {
        const char* env = std::getenv("BB_GC_PRESSURE_IDLE_SECONDS");
        return std::clamp<u64>(env ? std::strtoull(env, nullptr, 10) : 5, 0, 63);
    }();
    // The tick at the start of that second (an older one where no submission came then).
    const auto tick_seconds_ago = [&](u64 seconds) {
        return gc_tick_at_second[(second - seconds) % gc_tick_at_second.size()];
    };
    const u64 idle_tick = tick_seconds_ago(idle_seconds);
    std::scoped_lock lock{mutex};
    bool pressured = false;
    bool aggresive = false;
    u64 below_tick = 0;
    size_t num_deletions = 0;
    u32 visited = 0;

    // emergency: over the critical mark after evicting what was unused for a second.
    const auto configure = [&](bool allow_aggressive, bool emergency = false) {
        pressured = total_used_memory >= pressure_gc_memory || os_pressure;
        aggresive = allow_aggressive && (total_used_memory >= critical_gc_memory || os_critical);
        const u64 ticks_to_destroy = std::min<u64>(aggresive ? 160 : pressured ? 80 : 16, gc_tick);
        below_tick = gc_tick - ticks_to_destroy;
        if (!pressured && !aggresive) {
            below_tick = std::min(below_tick, idle_tick);
        } else if (!emergency && second >= vram_short_until.load(std::memory_order_relaxed)) {
            const u64 seconds = aggresive ? 1 : pressure_idle_seconds;
            below_tick = std::min(below_tick, tick_seconds_ago(seconds));
        }
        num_deletions = aggresive ? 40 : pressured ? 20 : 10;
        visited = 0;
    };
    const auto clean_up = [&](ImageId image_id) {
        if (num_deletions == 0) {
            return true;
        }
        auto& image = slot_images[image_id];
        if (image.engine_native) {
            return false;
        }
        if (++visited > 256) {
            return true;
        }
        const bool download = image.SafeToDownload();
        const bool tiled = image.info.IsTiled();
        // bbport: images that cannot go now (GPU-written: their contents exist only here, and
        // tiled ones cannot be written back at all) neither use up the deletions nor stay first
        // in line. The oldest ten being such render targets stopped the collector for good, and
        // VRAM grew with every area visited up to the pressure mark (~10 GB on 16 GB).
        // MaybeCpuDirty can mean a write to a neighboring byte on the same tracked page.
        // A GPU-modified image with that flag still has its only valid contents on the GPU:
        // SafeToDownload() rejects it, but freeing it would discard those contents. This is
        // visible as lost exposure/material lighting after the 1440p scene crosses the GC mark.
        // Kept at every memory level, the critical mark too: accuracy comes before memory (a
        // lower frame rate rather than dark lighting). GpuDirty ones are not kept: a later GPU
        // write put their valid data in the buffer cache, so freeing them loses nothing. From
        // maze1377's port of this fix to SpartanPort (FelipePrado0/SpartanPort PR #1124, 8f463a1).
        const bool gpu_contents_unresolved =
            True(image.flags & ImageFlagBits::GpuModified) && !download &&
            False(image.flags & ImageFlagBits::GpuDirty) &&
            False(image.flags & ImageFlagBits::CpuDirty);
        if ((tiled && download) || (download && !pressured) || gpu_contents_unresolved) {
            lru_cache.Touch(image.lru_id, gc_tick);
            BbStats::gc_kept_images.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        --num_deletions;
        if (download) {
            // bbport: synchronously, while the image still protects its pages. A deferred
            // write-back landed after FreeImage had unprotected them, over whatever the game
            // had meanwhile stored there (e.g. its heap after unloading an area).
            DownloadImageMemory(image_id, true);
            ++gc_downloads;
        }
        ++gc_evictions;
        BbStats::gc_freed_images.fetch_add(1, std::memory_order_relaxed);
        FreeImage(image_id);
        if (total_used_memory < critical_gc_memory) {
            if (aggresive) {
                num_deletions >>= 2;
                aggresive = false;
                return false;
            }
            if (pressured && total_used_memory < pressure_gc_memory) {
                num_deletions >>= 1;
                pressured = false;
            }
        }
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    lru_cache.ForEachItemBelow(below_tick, clean_up);

    if (total_used_memory >= critical_gc_memory || os_critical) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        lru_cache.ForEachItemBelow(below_tick, clean_up);
    }
    if (total_used_memory >= critical_gc_memory || os_critical) {
        // Still over it: what was used a moment ago goes too (out of memory otherwise).
        configure(true, true);
        lru_cache.ForEachItemBelow(below_tick, clean_up);
    }
    // bbport: evictions under memory pressure, at most every 5 s (BB_FRAME_STATS or not).
    if (pressured || gc_downloads != 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - gc_report_time >= std::chrono::seconds(5)) {
            std::printf("Texture cache: memory pressure, %llu of %llu MiB (critical %llu): "
                        "%llu images evicted, %llu written back since the last report\n",
                        (unsigned long long)(total_used_memory >> 20),
                        (unsigned long long)(pressure_gc_memory >> 20),
                        (unsigned long long)(critical_gc_memory >> 20),
                        (unsigned long long)gc_evictions, (unsigned long long)gc_downloads);
            gc_report_time = now;
            gc_evictions = gc_downloads = 0;
        }
    }
}

void TextureCache::GarbageCollectSamplers() {
    total_used_samplers = samplers.size();
    if (total_used_samplers < trigger_gc_samplers) {
        return;
    }
    std::scoped_lock lock{samplers_mutex};
    bool pressured = false;
    bool aggresive = false;
    u64 ticks_to_destroy = 0;
    size_t num_deletions = 0;

    const auto configure = [&](bool allow_aggressive) {
        pressured = total_used_samplers >= pressure_gc_samplers;
        aggresive = allow_aggressive && total_used_samplers >= critical_gc_samplers;
        ticks_to_destroy = aggresive ? 160 : pressured ? 80 : 16;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        num_deletions = aggresive ? 40 : pressured ? 20 : 10;
    };
    bool erased = false;
    const auto clean_up = [&](u64 hash) {
        if (num_deletions == 0) {
            return true;
        }
        --num_deletions;
        const size_t lru_id = samplers.at(hash).lru_id;
        // bbport: the device destroys it once the GPU is past the work recorded so far. The GC
        // runs per submission (~9 a frame), so 16 ticks are ~2 frames, and recorded commands may
        // still use the sampler: MoltenVK lost the device (Invalid Resource) after upscaler
        // switches, each of which brings a new sampler set (another LOD bias).
        samplers.erase(hash);
        sampler_lru_cache.Free(lru_id);
        erased = true;
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);

    if (total_used_samplers >= critical_gc_samplers) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);
    }
    if (erased) {
        samplers_gc_generation.fetch_add(1, std::memory_order_release);
    }
}

void TextureCache::NoteVramShort() {
    const u64 now = u64(std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
    vram_short_until.store(now + 30, std::memory_order_relaxed);
}

void TextureCache::CheckEngineImmutableStale(ImageId image_id, Image& image) {
    if (image.engine_native) {
        return;
    }
    if (!BbTexLayer::Active() || image.engine_tex_gen == 0) {
        return;
    }
    const u64 epoch = BbTexLayer::ReleaseEpoch();
    if (image.engine_check_epoch == epoch) {
        return;
    }
    image.engine_check_epoch = epoch;
    const auto cur = BbTexLayer::LookupCovering(image.info.guest_address, image.info.guest_size);
    const bool same = cur.found && cur.gen == image.engine_tex_gen;
    if (True(image.flags & ImageFlagBits::EngineImmutable) && (!same || !cur.immutable)) {
        BbTexLayer::NoteStaleGenDetected();
        UntrackImage(image_id);
        ClearEngineImmutable(image);
        image.flags |= ImageFlagBits::CpuDirty;
        BumpImageStateEpoch();
    }
    if (!same) {
        image.engine_tex_gen = cur.found ? cur.gen : 0;
    }
}

void TextureCache::ClearEngineImmutableOnGpuWrite(ImageId image_id, Image& image, const char* kind,
                                                  bool locked) {
    if (!BbTexLayer::Enabled() || False(image.flags & ImageFlagBits::EngineImmutable)) {
        return;
    }
    if (image.engine_native) {
        BbTexLayer::NoteNativeGpuWrite(kind, image.info.guest_address, image.info.guest_size);
        return;
    }
    BbTexLayer::NoteGpuWriteOnImmutable(kind, image.info.guest_address, image.info.guest_size,
                                        image.engine_bind_flags, image.engine_dim);
    if (!BbTexLayer::Active()) {
        return;
    }
    if (locked) {
        UntrackImage(image_id);
        ClearEngineImmutable(image);
        BumpImageStateEpoch();
    } else {
        std::scoped_lock lock{mutex};
        UntrackImage(image_id);
        ClearEngineImmutable(image);
        BumpImageStateEpoch();
    }
}

void TextureCache::DrainEngineReleasedImages() {
    if (!BbTexLayer::Active()) {
        return;
    }
    if (!BbTexLayer::HasPendingReleases() && deferred_engine_releases.empty() &&
        deferred_non_sentinel_releases.empty()) {
        return;
    }
    static constexpr std::size_t kNormalPopBatch = 64;
    static constexpr std::size_t kBurstPopBatch = 512;
    static constexpr std::size_t kNormalFreeBudget = 32;
    static constexpr std::size_t kBurstFreeBudget = 256;
    static constexpr std::size_t kMaxNonSentinelDeferred = 4096;

    std::scoped_lock lock{mutex};
    const bool backlog = BbTexLayer::PendingReleaseCount() > kNormalPopBatch ||
                         deferred_engine_releases.size() > kNormalPopBatch ||
                         deferred_non_sentinel_releases.size() > kNormalPopBatch;
    const std::size_t pop_limit = backlog ? kBurstPopBatch : kNormalPopBatch;
    const std::size_t free_budget = backlog ? kBurstFreeBudget : kNormalFreeBudget;

    std::vector<BbTexLayerCore::PendingRelease> batch;
    batch.reserve(pop_limit);
    BbTexLayer::DrainPendingReleases(batch, pop_limit);
    const u64 seen_tick = device.CurrentTick();
    BbTexLayer::SetCurrentGpuTick(seen_tick);
    for (const auto& rel : batch) {
        if (rel.gpu_addr == 0 || rel.size == 0) {
            continue;
        }
        const DeferredEngineRelease entry{
            .gpu_addr = rel.gpu_addr,
            .gen = rel.gen,
            .seen_tick = seen_tick,
            .enqueue_tick = rel.enqueue_tick,
            .size = rel.size,
            .immutable = rel.immutable,
        };
        if (BbTexLayer::IsSentinelAddr(rel.gpu_addr)) {
            deferred_engine_releases.push_back(entry);
        } else {
            if (deferred_non_sentinel_releases.size() >= kMaxNonSentinelDeferred) {
                deferred_non_sentinel_releases.pop_front();
            }
            deferred_non_sentinel_releases.push_back(entry);
        }
    }

    const u64 completed = device.CompletedTick();
    auto drain_queue = [&](std::deque<DeferredEngineRelease>& queue, bool is_sentinel,
                           std::size_t budget) -> std::size_t {
        const std::size_t count = queue.size();
        std::size_t freed = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto rel = queue.front();
            queue.pop_front();
            if (freed >= budget) {
                queue.push_back(rel);
                continue;
            }
            bool still_in_flight = false;
            ImageIds to_free;
            ForEachImageInRegion(rel.gpu_addr, rel.size, [&](ImageId id, Image& image) {
                if (is_sentinel) {
                    // Sentinel VAs are unique until freed below: remove every cached image in the
                    // range regardless of EngineImmutable/gen/GpuModified once GPU work finishes.
                    if (!image.engine_native) {
                        return;
                    }
                    const bool in_flight = image.tick_accessed_last > completed ||
                                           image.binding.is_target != 0 ||
                                           image.binding.is_bound != 0;
                    if (in_flight) {
                        still_in_flight = true;
                        return;
                    }
                    to_free.push_back(id);
                    return;
                }
                if (image.engine_native) {
                    return;
                }
                if (rel.gen == 0) {
                    // Pure RTV/DSV release (no SRV was created): never FreeImage here (avoids ABA
                    // free of a reused RTV at the same address). Only untrack when the image is
                    // strictly older than enqueue_tick and no longer in flight; GC handles freeing.
                    if (rel.enqueue_tick == 0 || image.engine_tex_gen != 0 ||
                        image.info.guest_address != rel.gpu_addr ||
                        image.info.guest_size != rel.size) {
                        return;
                    }
                    const auto cur =
                        BbTexLayer::LookupCovering(image.info.guest_address, image.info.guest_size);
                    if (cur.found || image.tick_accessed_last >= rel.enqueue_tick ||
                        image.gpu_write_tick >= rel.enqueue_tick) {
                        return;
                    }
                    const bool in_flight = image.tick_accessed_last > completed ||
                                           image.gpu_write_tick > completed ||
                                           image.binding.is_target != 0 ||
                                           image.binding.is_bound != 0;
                    if (in_flight) {
                        still_in_flight = true;
                        return;
                    }
                    UntrackImage(id);
                    return;
                }
                if (image.engine_tex_gen != rel.gen) {
                    return;
                }
                const auto cur =
                    BbTexLayer::LookupCovering(image.info.guest_address, image.info.guest_size);
                if (cur.found && cur.gen == image.engine_tex_gen) {
                    return;
                }
                if (cur.found || image.tick_accessed_last > rel.seen_tick) {
                    // Address was reused by a newer texture or accessed after the release was
                    // queued: detach instead of freeing/dirtying a live replacement target.
                    if (True(image.flags & ImageFlagBits::EngineImmutable)) {
                        UntrackImage(id);
                        ClearEngineImmutable(image);
                        image.flags |= ImageFlagBits::CpuDirty;
                        BumpImageStateEpoch();
                    }
                    image.engine_tex_gen = cur.found ? cur.gen : 0;
                    return;
                }
                const bool in_flight = image.tick_accessed_last > completed ||
                                       image.gpu_write_tick > completed ||
                                       image.binding.is_target != 0 ||
                                       image.binding.is_bound != 0;
                if (in_flight) {
                    still_in_flight = true;
                    // Untrack immediately so TLSF writes to freed/reused guest pages do not fault
                    // on the dying target; keep engine_tex_gen intact so it frees once completed.
                    UntrackImage(id);
                    ClearEngineImmutable(image);
                    image.flags |= ImageFlagBits::CpuDirty;
                    BumpImageStateEpoch();
                    return;
                }
                to_free.push_back(id);
            });
            for (const ImageId id : to_free) {
                BbTexLayer::NotePromptRelease(slot_images[id].info.guest_size, rel.immutable);
                FreeImage(id);
                ++freed;
            }
            if (still_in_flight) {
                queue.push_back(rel);
            } else if (BbTexLayer::NativeEnabled() && is_sentinel) {
                BbTexLayer::ReleaseNativeTexture(rel.gpu_addr);
            }
        }
        return freed;
    };

    const std::size_t sentinel_budget =
        deferred_non_sentinel_releases.empty() ? free_budget : (backlog ? 192 : 24);
    const std::size_t sentinel_freed =
        drain_queue(deferred_engine_releases, true, sentinel_budget);
    const std::size_t non_sentinel_budget =
        free_budget > sentinel_freed ? (free_budget - sentinel_freed) : 0;
    drain_queue(deferred_non_sentinel_releases, false, non_sentinel_budget);
}

void TextureCache::RunGarbageCollector() {
    ReportUploadHashStats();
    DrainEngineReleasedImages();
    BbTexLayer::MaybeReport();
    SCOPE_EXIT {
        ++gc_tick;
        gc_tick_atomic.store(gc_tick, std::memory_order_release);
        BumpImageStateEpoch();
    };

    GarbageCollectImages();
    GarbageCollectSamplers();
}

void TextureCache::TouchImage(const Image& image) {
    if (image.lru_touched_tick == gc_tick) {
        return;
    }
    image.lru_touched_tick = gc_tick;
    if (!image.engine_native && image.lru_id != kInvalidLruId) {
        lru_cache.Touch(image.lru_id, gc_tick);
    }
}

void TextureCache::DeleteImage(ImageId image_id) {
    BumpImageStateEpoch();
    Image& image = slot_images[image_id];
    ASSERT_MSG(!image.IsTracked(), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    if (image.engine_native) {
        if (const auto it = sentinel_fast_map.find(image.info.guest_address);
            it != sentinel_fast_map.end() && it->second.image_id == image_id) {
            if (!it->second.has_view) {
                sentinel_pending_views.fetch_sub(1, std::memory_order_release);
            }
            sentinel_fast_map.erase(it);
        }
    }

    // Remove any registered meta areas.
    const auto& meta_info = image.info.meta_info;
    if (meta_info.cmask_addr) {
        surface_metas.erase(meta_info.cmask_addr);
    }
    if (meta_info.fmask_addr) {
        surface_metas.erase(meta_info.fmask_addr);
    }
    if (meta_info.htile_addr) {
        surface_metas.erase(meta_info.htile_addr);
    }

    {
        std::unique_lock lk{download_images_mutex};
        if (download_images.contains(image_id)) {
            download_images.erase(image_id);
        }
    }

    // Reclaim image and any image views it references (bbport: past the next submission, which
    // can still hold draws the draw pipeline prepared before this deletion).
    device.DeferRelease([this, image_id] {
        Image& image = slot_images[image_id];
        for (auto& backing : image.backing_images) {
            for (const ImageViewId image_view_id : backing.image_view_ids) {
                slot_image_views.erase(image_view_id);
            }
        }
        slot_images.erase(image_id);
    });
}

} // namespace VideoCore
