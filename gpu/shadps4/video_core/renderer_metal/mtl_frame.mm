// SPDX-License-Identifier: GPL-2.0-or-later
// From Wooloomooloo2/bloodborne_mac_port (78b59f5, GPL-2.0-or-later), adapted to bloodborne-runtime.

#include <dlfcn.h>
#include <TargetConditionals.h>
#include <xxhash.h>
#include <mach-o/dyld.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <set>
#include "platform.h"
#include "video_core/renderer_backend/binding.h"
#include "video_core/renderer_metal/mtl_frame.h"
#include "video_core/renderer_metal/mtl_recorder.h"
#include <vulkan/vulkan_metal.h>
#include "video_core/renderer_metal/mtl_depth_stencil.h"
#include "video_core/renderer_metal/mtl_pso_cache.h"
#include "video_core/renderer_metal/mtl_raster_util.h"
#include "video_core/renderer_metal/mtl_shader.h"
#include "video_core/renderer_metal/mtl_shadow.h"
#include "video_core/renderer_metal/mtl_tessellation.h"
#include "video_core/renderer_metal/mtl_geometry.h"
#include "video_core/renderer_metal/vk_to_mtl.h"

namespace BbMetalResidency {
void Flush();
}

namespace MetalFrame {
namespace {

VkDevice vk_device;
id<MTLCommandQueue> queue;
id<MTLDevice> device;
PFN_vkExportMetalObjectsEXT export_objects;
PFN_vkGetBufferDeviceAddress get_address;
using GetMTLBuffer = void (*)(VkBuffer, id<MTLBuffer>*);
GetMTLBuffer get_mtl_buffer;
Stats stats;

id<MTLBuffer> null_buffer;
u64 null_buffer_length = 0;
id<MTLTexture> null_texture;
id<MTLSamplerState> null_sampler;

std::mutex scratch_pool_mutex;
std::vector<id<MTLBuffer>> scratch_pool; ///< 8 MiB scratch buffers the GPU is done with
constexpr u64 kUpdateStagingChunk = 256ull << 10; ///< 256 KiB pooled staging buffers for UpdateBuffer
std::mutex update_staging_pool_mutex;
std::vector<id<MTLBuffer>> update_staging_pool;

std::mutex maps_mutex;
std::shared_mutex samplers_mutex;
std::unordered_map<VkSampler, id<MTLSamplerState>> samplers;
std::atomic<u64> samplers_generation{0};
std::shared_mutex views_mutex;
std::unordered_map<VkImageView, id<MTLTexture>> views;
std::atomic<u64> views_generation{0};
/// What each image view shows (for attachments: Metal renders into the image's own texture, the
/// exported view texture may lack render-target usage).
struct ViewInfo {
    VkImage image;
    VkFormat format;
    VkImageSubresourceRange range;
};
std::unordered_map<VkImageView, ViewInfo> view_infos;
std::atomic<u64> view_infos_generation{0};
/// Buffers the shaders reach by device address (the guest arena, the BDA page table, ...):
/// kept resident via the residency set. When fenced ordering is off (or BB_METAL_RENDER_WRITES=1),
/// encoders also declare buffers >= 16 MiB via useResources for hazard tracking.
std::vector<id<MTLBuffer>> address_buffers;
/// Device-address buffers >= kDeclaredMinBytes (declared on encoders when fenced ordering is off;
/// all buffers stay resident in the queue's residency set).
std::vector<id<MTLBuffer>> declared_buffers;
/// Per-MTLBuffer refcounts for suballocated MoltenVK buffers (multiple VkBuffers may share one
/// backing MTLBuffer; guarded by maps_mutex, updated in lock order registered_mutex -> maps_mutex).
std::unordered_map<const void*, u32> address_refcounts;
std::unordered_map<const void*, u32> declared_refcounts;
std::shared_ptr<const std::vector<id<MTLResource>>> declared_snapshot;
id<MTLResidencySet> residency;
std::mutex residency_mutex;        ///< leaf lock (NEVER acquire registered_mutex/maps_mutex inside)
std::mutex residency_commit_mutex; ///< serializes FlushResidency commits (outer to residency_mutex)
std::atomic<bool> residency_dirty{false};
std::vector<std::pair<id<MTLBuffer>, bool>> pending_residency_ops; ///< (buffer, is_add)
std::vector<id<MTLBuffer>> retired_residency_buffers;              ///< retained until commit
std::vector<id<MTLBuffer>> pending_gpu_retired;                    ///< retained until main-queue CB done
std::atomic<u32> address_generation{0};
constexpr NSUInteger kDeclaredMinBytes = 16ull << 20;

void EnqueueResidencyOp(id<MTLBuffer> buffer, bool is_add) {
    if (!buffer) {
        return;
    }
    std::scoped_lock rlock{residency_mutex};
    if (!residency) {
        return;
    }
    pending_residency_ops.emplace_back(buffer, is_add);
    if (!is_add) {
        retired_residency_buffers.push_back(buffer);
    }
    residency_dirty.store(true, std::memory_order_release);
}

void PublishDeclaredSnapshotLocked() {
    declared_snapshot = std::make_shared<const std::vector<id<MTLResource>>>(
        declared_buffers.begin(), declared_buffers.end());
}

void Log(const char* what) {
    static std::mutex mutex;
    static std::vector<std::string> seen;
    std::scoped_lock lock{mutex};
    if (std::find(seen.begin(), seen.end(), what) == seen.end()) {
        seen.emplace_back(what);
        std::printf("Metal frame: %s\n", what);
    }
}

/// MoltenVK's vkGetMTLBufferMVK (its private API, not reachable through the Vulkan loader).
GetMTLBuffer FindGetMTLBuffer() {
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const char* name = _dyld_get_image_name(i);
        if (name && std::strstr(name, "libMoltenVK")) {
            if (void* handle = dlopen(name, RTLD_NOLOAD | RTLD_LAZY)) {
                return reinterpret_cast<GetMTLBuffer>(dlsym(handle, "vkGetMTLBufferMVK"));
            }
        }
    }
    return nullptr;
}

/// Strong reference held in `registered` (cleared only inside DeferOperationPastNext).
struct RegisteredBuffer {
    id<MTLBuffer> buffer;
    u64 offset{};
    u64 length{};
    bool has_address{};      ///< DeviceAddressTaken recorded for this VkBuffer
    bool address_declared{}; ///< counted in declared_refcounts while not retiring/gone
    bool retiring{};         ///< BufferRetiring called; skip future DeviceAddressTaken/declares
};

/// Lookup result: unretained on the registered fast path (the owning VkBuffer stays alive past
/// active GPU ticks); `fallback` holds a strong owner only when resolved directly from MoltenVK.
struct BufferRef {
    __unsafe_unretained id<MTLBuffer> buffer{};
    u64 offset{};
    u64 length{};
    id<MTLBuffer> fallback{};
};

/// The MTLBuffer behind a VkBuffer and where the VkBuffer starts in it (MoltenVK suballocates
/// buffers from device memory; the device address gives the offset), asked of MoltenVK.
RegisteredBuffer ResolveFromDriver(VkBuffer buffer) {
    RegisteredBuffer ref;
    if (!buffer || !get_mtl_buffer) {
        return ref;
    }
    id<MTLBuffer> mtl = nil;
    get_mtl_buffer(buffer, &mtl);
    if (!mtl) {
        return ref;
    }
    ref.buffer = mtl;
    ref.length = mtl.length;
    if (get_address && mtl.gpuAddress) {
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = buffer;
        const u64 address = get_address(vk_device, &info);
        if (address >= mtl.gpuAddress && address < mtl.gpuAddress + mtl.length) {
            ref.offset = address - mtl.gpuAddress;
        }
    }
    return ref;
}

/// The device's buffers, resolved once when they are made (BufferMade) and dropped right before
/// they are destroyed (BufferGone): VMA destroys buffers without the dispatcher, so only the
/// device can say when an entry is stale. Anything else is asked of MoltenVK on every use.
std::shared_mutex registered_mutex;
std::unordered_map<VkBuffer, RegisteredBuffer> registered;
std::atomic<u64> registered_generation{0};

inline size_t HandleHashSlot(uintptr_t handle, size_t shift) noexcept {
    return ((handle ^ (handle >> 16)) * 0x9e3779b97f4a7c15ull) >> shift;
}

BufferRef ResolveBuffer(VkBuffer buffer) {
    // The guest pool, stream buffers, and constant rings alternate on every draw.
    struct Entry {
        VkBuffer key{};
        __unsafe_unretained id<MTLBuffer> mtl{};
        u64 offset{};
        u64 length{};
        u64 gen{~0ull};
    };
    thread_local std::array<Entry, 16> cache{};
    const u64 generation = registered_generation.load(std::memory_order_acquire);
    Entry& slot = cache[HandleHashSlot(reinterpret_cast<uintptr_t>(buffer), 60)];
    if (slot.key == buffer && slot.gen == generation) {
        return {slot.mtl, slot.offset, slot.length};
    }
    {
        std::shared_lock lock{registered_mutex};
        if (auto it = registered.find(buffer); it != registered.end()) {
            slot = {buffer, it->second.buffer, it->second.offset, it->second.length, generation};
            return {it->second.buffer, it->second.offset, it->second.length};
        }
    }
    RegisteredBuffer ref = ResolveFromDriver(buffer);
    __unsafe_unretained id<MTLBuffer> raw = ref.buffer;
    return {raw, ref.offset, ref.length, std::move(ref.buffer)};
}

id<MTLTexture> ExportTexture(VkImage image, VkImageView view) {
    VkExportMetalTextureInfoEXT texture{VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT};
    texture.image = image;
    texture.imageView = view;
    texture.plane = VK_IMAGE_ASPECT_PLANE_0_BIT;
    VkExportMetalObjectsInfoEXT info{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, &texture};
    export_objects(vk_device, &info);
    return texture.mtlTexture;
}

// Return void* rather than __unsafe_unretained id<...>: ARC ignores lifetime qualifiers on
// return types and would otherwise retain/autorelease on every lookup. The owning Vk* objects
// stay alive past active GPU ticks (DeferOperationPastNext).
void* SamplerOf(VkSampler sampler) {
    if (!sampler) {
        return nullptr;
    }
    struct Entry {
        VkSampler key{};
        __unsafe_unretained id<MTLSamplerState> val{};
        u64 gen{~0ull};
    };
    thread_local std::array<Entry, 64> cache{};
    const u64 gen = samplers_generation.load(std::memory_order_acquire);
    Entry& slot = cache[HandleHashSlot(reinterpret_cast<uintptr_t>(sampler), 58)];
    if (slot.key == sampler && slot.gen == gen) {
        return (__bridge void*)slot.val;
    }
    std::shared_lock lock{samplers_mutex};
    const auto it = samplers.find(sampler);
    __unsafe_unretained id<MTLSamplerState> state = it == samplers.end() ? nil : it->second;
    if (state) {
        slot = {sampler, state, gen};
    }
    return (__bridge void*)state;
}

void* TextureOfView(VkImageView view) {
    if (!view) {
        return nullptr;
    }
    const u64 gen = views_generation.load(std::memory_order_acquire);
    thread_local VkImageView last_view_handle = VK_NULL_HANDLE;
    thread_local u64 last_view_gen = ~0ull;
    thread_local __unsafe_unretained id<MTLTexture> last_view_tex = nil;
    if (view == last_view_handle && gen == last_view_gen) {
        return (__bridge void*)last_view_tex;
    }
    struct Entry {
        VkImageView key{};
        __unsafe_unretained id<MTLTexture> val{};
        u64 gen{~0ull};
    };
    // 2-way set-associative (256 sets x 2 ways = 512 entries): avoids direct-mapped thrashing
    // into views_mutex when two views alias the same slot.
    struct Set {
        Entry ways[2]{};
        u8 next_victim{};
    };
    thread_local std::array<Set, 256> cache{};
    Set& set = cache[HandleHashSlot(reinterpret_cast<uintptr_t>(view), 56)];
    if (set.ways[0].key == view && set.ways[0].gen == gen) {
        set.next_victim = 1;
        last_view_handle = view;
        last_view_gen = gen;
        last_view_tex = set.ways[0].val;
        return (__bridge void*)set.ways[0].val;
    }
    if (set.ways[1].key == view && set.ways[1].gen == gen) {
        set.next_victim = 0;
        last_view_handle = view;
        last_view_gen = gen;
        last_view_tex = set.ways[1].val;
        return (__bridge void*)set.ways[1].val;
    }
    Entry& victim = set.ways[set.next_victim & 1];
    {
        std::shared_lock lock{views_mutex};
        if (auto it = views.find(view); it != views.end()) {
            victim = {view, it->second, gen};
            set.next_victim ^= 1;
            last_view_handle = view;
            last_view_gen = gen;
            last_view_tex = it->second;
            return (__bridge void*)it->second;
        }
    }
    id<MTLTexture> texture = ExportTexture(VK_NULL_HANDLE, view);
    if (texture) {
        std::unique_lock lock{views_mutex};
        const auto [it, inserted] = views.try_emplace(view, texture);
        if (!inserted) {
            last_view_handle = view;
            last_view_gen = gen;
            last_view_tex = it->second;
            return (__bridge void*)it->second;
        }
        victim = {view, texture, gen};
        set.next_victim ^= 1;
        last_view_handle = view;
        last_view_gen = gen;
        last_view_tex = it->second;
        return (__bridge void*)it->second;
    }
    return nullptr;
}

/// Images' textures (M4): those only Metal has, and the device's MoltenVK images exported once.
/// Anything else is exported on every use.
std::shared_mutex images_mutex;
std::unordered_map<VkImage, id<MTLTexture>> image_textures;
std::atomic<u64> images_generation{0};

void* TextureOfImage(VkImage image) {
    if (!image) {
        return nullptr;
    }
    // Copies, clears and blits name the same images over and over.
    struct Entry {
        VkImage key{};
        __unsafe_unretained id<MTLTexture> val{};
        u64 gen{~0ull};
    };
    thread_local std::array<Entry, 64> cache{};
    const u64 generation = images_generation.load(std::memory_order_acquire);
    Entry& slot = cache[HandleHashSlot(reinterpret_cast<uintptr_t>(image), 58)];
    if (slot.key == image && slot.gen == generation) {
        return (__bridge void*)slot.val;
    }
    {
        std::shared_lock lock{images_mutex};
        const u64 locked_gen = images_generation.load(std::memory_order_relaxed);
        if (auto it = image_textures.find(image); it != image_textures.end()) {
            slot = {image, it->second, locked_gen};
            return (__bridge void*)it->second;
        }
    }
    return (__bridge void*)ExportTexture(image, VK_NULL_HANDLE);
}

// ---- Encoders ----

void UseAddressBuffers(id<MTLCommandEncoder> encoder, bool render) {
    // Hold only a weak_ptr per thread so an idle recording thread cannot keep replaced
    // pool buffers alive after BufferGone swaps declared_snapshot.
    thread_local u32 tl_gen = ~0u;
    thread_local std::weak_ptr<const std::vector<id<MTLResource>>> tl_snapshot;
    const u32 gen = address_generation.load(std::memory_order_acquire);
    std::shared_ptr<const std::vector<id<MTLResource>>> snapshot =
        gen == tl_gen ? tl_snapshot.lock() : nullptr;
    if (!snapshot) {
        std::scoped_lock lock{maps_mutex};
        snapshot = declared_snapshot;
        tl_snapshot = snapshot;
        tl_gen = address_generation.load(std::memory_order_acquire);
    }
    if (!snapshot || snapshot->empty()) {
        return;
    }
    if (render) {
        // Render passes read guest memory through pointers; writes come from compute. Declaring
        // them writers too made every pass wait for the one before (no vertex/fragment overlap).
        // BB_METAL_RENDER_WRITES=1: declare writes as well.
        static const bool writes = [] {
            const char* env = std::getenv("BB_METAL_RENDER_WRITES");
            return env && env[0] == '1';
        }();
        [(id<MTLRenderCommandEncoder>)encoder
            useResources:snapshot->data()
                   count:snapshot->size()
                   usage:writes ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead
                  stages:MTLRenderStageVertex | MTLRenderStageFragment];
    } else {
        [(id<MTLComputeCommandEncoder>)encoder useResources:snapshot->data()
                                                      count:snapshot->size()
                                                      usage:MTLResourceUsageRead |
                                                            MTLResourceUsageWrite];
    }
}

// ---- Fenced ordering (BB_METAL_FENCED_ORDERING, default on on macOS, off on iOS) ----
// With fenced ordering enabled, neither render nor compute encoders call useResources: on guest
// memory pools (the pools stay resident via the residency set). Ordering uses two layers:
// - Cross-CB ordering uses two global MTLFences (RenderOrderFence / NonrenderOrderFence) updated
//   solely by up to two end-of-CB seal encoders (nonrender, render) right before commit, in commit
//   order. Each seal waits on its own prior global fence and its class's per-CB fences (the render
//   seal waits on nonrender_fences if a barrier consumed render_fences). Because MTLFences resolve
//   in commit order, parallel-recorded segments and async submits stay strictly ordered, and render
//   encoders wait only on NonrenderOrderFence so consecutive render passes overlap freely across
//   CBs; compute/blit encoders wait on both global fences.
// - Intra-CB ordering uses fresh per-update MTLFences from a pooled recycling vector (each fence
//   is updated at most once and returned to the pool only after the command buffer completes):
//   - read after write: every render encoder waits, before vertex and fragment stages, on the
//     active nonrender fence(s); each compute/blit encoder waits on prior unconsumed nonrender
//     fence(s) so the chain stays O(1) and strictly ordered even for untracked BDA buffers;
//   - write after read: a compute/blit encoder waits on the render encoders since the last wait
//     when a barrier was recorded.
// Render encoders that write guest memory (BB_METAL_RENDER_WRITES=1) keep their declarations.
bool Fenced() {
    static const bool on = [] {
        const char* env = std::getenv("BB_METAL_FENCED_ORDERING");
        const char* writes = std::getenv("BB_METAL_RENDER_WRITES");
#if defined(TARGET_OS_IOS) && TARGET_OS_IOS
        // On iOS A20 Pro, fenced ordering (skipping render-encoder useResources:) draws a giant
        // flat grey trapezoid across the screen; default off unless explicitly enabled (=1).
        return (env && env[0] == '1') && !(writes && writes[0] == '1');
#else
        return !(env && env[0] == '0') && !(writes && writes[0] == '1');
#endif
    }();
    return on && residency;
}
std::mutex fence_pool_mutex;
std::vector<id<MTLFence>> global_fence_pool;
id<MTLFence> AcquireFence(Owned& o) {
    id<MTLFence> fence = nil;
    {
        std::scoped_lock lock{fence_pool_mutex};
        if (!global_fence_pool.empty()) {
            fence = global_fence_pool.back();
            global_fence_pool.pop_back();
        }
    }
    if (!fence) {
        fence = [device newFence];
    }
    o.fence_pool.push_back(fence);
    return fence;
}
id<MTLFence> RenderOrderFence() {
    static id<MTLFence> fence = [device newFence];
    return fence;
}
id<MTLFence> NonrenderOrderFence() {
    static id<MTLFence> fence = [device newFence];
    return fence;
}
/// Seeds both global fences once before any command buffer is committed so no wait can refer to
/// an un-updated fence.
void SeedOrderFences() {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    cmd.label = @"bbport fence seed";
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc updateFence:RenderOrderFence()];
    [enc updateFence:NonrenderOrderFence()];
    [enc endEncoding];
    [cmd commit];
}
/// Seals per-CB render and nonrender fences into separate global commit-ordered fences via empty
/// compute encoders right before commit. Keeping the two seals separate preserves cross-CB
/// render-to-render overlap (the next CB's render encoder waits only on NonrenderOrderFence,
/// never on the previous CB's fragment work).
void SealOrderFences(Owned& o) {
    if (!Fenced() || (!o.had_render && !o.had_nonrender)) {
        return;
    }
    if (o.had_nonrender) {
        id<MTLComputeCommandEncoder> seal = [o.cmd computeCommandEncoder];
        seal.label = @"bbport nonrender order seal";
        [seal waitForFence:NonrenderOrderFence()];
        for (id<MTLFence> fence : o.nonrender_fences) {
            [seal waitForFence:fence];
        }
        [seal updateFence:NonrenderOrderFence()];
        [seal endEncoding];
    }
    if (o.had_render) {
        id<MTLComputeCommandEncoder> seal = [o.cmd computeCommandEncoder];
        seal.label = @"bbport render order seal";
        [seal waitForFence:RenderOrderFence()];
        // If Barrier() consumed render_fences into an open compute encoder, nonrender_fences
        // transitively dominates those earlier renders.
        const auto& deps = o.render_fences.empty() ? o.nonrender_fences : o.render_fences;
        for (id<MTLFence> fence : deps) {
            [seal waitForFence:fence];
        }
        [seal updateFence:RenderOrderFence()];
        [seal endEncoding];
    }
}
void ResetOrderState(Owned& o) {
    o.nonrender_seen = false;
    o.had_render = false;
    o.had_nonrender = false;
    o.war_pending = false;
    o.render_fences.clear();
    o.nonrender_fences.clear();
}
constexpr MTLRenderStages kRenderStages = MTLRenderStageVertex | MTLRenderStageFragment;
void FenceRenderStart(Owned& o) {
    [o.render waitForFence:NonrenderOrderFence() beforeStages:kRenderStages];
    for (id<MTLFence> fence : o.nonrender_fences) {
        [o.render waitForFence:fence beforeStages:kRenderStages];
    }
}
void FenceRenderEnd(Owned& o) {
    id<MTLFence> fence = AcquireFence(o);
    [o.render updateFence:fence afterStages:kRenderStages];
    o.render_fences.push_back(fence);
    o.had_render = true;
}
template <typename Encoder>
void FenceNonrenderStart(Owned& o, Encoder encoder) {
    if (!o.nonrender_seen) {
        [encoder waitForFence:RenderOrderFence()];
        [encoder waitForFence:NonrenderOrderFence()];
        o.nonrender_seen = true;
    }
    // Collapse prior nonrender fences so each encoder's single fresh fence transitively
    // dominates earlier compute/blit encoders (O(1) waits on subsequent render encoders and
    // strict ordering even for untracked device-address buffers).
    if (!o.nonrender_fences.empty()) {
        for (id<MTLFence> fence : o.nonrender_fences) {
            [encoder waitForFence:fence];
        }
        o.nonrender_fences.clear();
    }
    if (o.war_pending) {
        for (id<MTLFence> fence : o.render_fences) {
            [encoder waitForFence:fence];
        }
        o.render_fences.clear();
    }
    o.war_pending = false;
}
template <typename Encoder>
void FenceNonrenderEnd(Owned& o, Encoder encoder) {
    id<MTLFence> fence = AcquireFence(o);
    [encoder updateFence:fence];
    o.nonrender_fences.push_back(fence);
    o.had_nonrender = true;
}

void EndBlit(Owned& o) {
    if (o.blit) {
        if (Fenced()) {
            FenceNonrenderEnd(o, o.blit);
        }
        [o.blit endEncoding];
        o.blit = nil;
    }
}

void FlushPendingUpdates(Owned& o);

/// The render encoder of the current pass, opened on first use: a pass without draws costs
/// nothing unless it clears (EndRendering), and work before its first draw (tessellation
/// kernels) goes before it instead of splitting it.
id<MTLRenderCommandEncoder> RenderEncoder(Owned& o) {
    FlushPendingUpdates(o);
    if (o.render) {
        if (!Fenced()) {
            const u32 gen = address_generation.load(std::memory_order_acquire);
            if (gen != o.render_address_gen) {
                o.render_address_gen = gen;
                UseAddressBuffers(o.render, true);
            }
        }
        return o.render;
    }
    if (!o.pass) {
        return nil;
    }
    if (o.compute) {
        if (Fenced()) {
            FenceNonrenderEnd(o, o.compute);
        }
        [o.compute endEncoding];
        o.compute = nil;
        o.compute_cache = {};
        o.stage_bindings_dirty |= 0x4u;
    }
    EndBlit(o);
    // Lazily build the reopen Load-action descriptor only when a pass is actually reopened
    // (o.pass == o.pass_first until then so PassShapeKey and !o.pass checks remain valid).
    MTLRenderPassDescriptor* desc = o.pass_first;
    if (o.pass_opened) {
        if (!o.pass_reopen_ready) {
            if (!o.pass_storage) {
                o.pass_storage = [[MTLRenderPassDescriptor alloc] init];
            }
            MTLRenderPassDescriptor* first = o.pass_first;
            MTLRenderPassDescriptor* again = o.pass_storage;
            for (u32 i = 0; i < o.pass_color_count; ++i) {
                auto* src = first.colorAttachments[i];
                auto* dst = again.colorAttachments[i];
                if (src.texture) {
                    dst.texture = src.texture;
                    dst.level = src.level;
                    dst.slice = src.slice;
                    dst.loadAction = MTLLoadActionLoad;
                    dst.storeAction = MTLStoreActionStore;
                } else {
                    dst.texture = nil;
                    dst.level = 0;
                    dst.slice = 0;
                    dst.loadAction = MTLLoadActionDontCare;
                    dst.storeAction = MTLStoreActionDontCare;
                }
            }
            auto* dsrc = first.depthAttachment;
            auto* ddst = again.depthAttachment;
            if (dsrc.texture) {
                ddst.texture = dsrc.texture;
                ddst.level = dsrc.level;
                ddst.slice = dsrc.slice;
                ddst.loadAction = MTLLoadActionLoad;
                ddst.storeAction = MTLStoreActionStore;
            } else {
                ddst.texture = nil;
                ddst.level = 0;
                ddst.slice = 0;
                ddst.loadAction = MTLLoadActionDontCare;
                ddst.storeAction = MTLStoreActionDontCare;
            }
            auto* ssrc = first.stencilAttachment;
            auto* sdst = again.stencilAttachment;
            if (ssrc.texture) {
                sdst.texture = ssrc.texture;
                sdst.level = ssrc.level;
                sdst.slice = ssrc.slice;
                sdst.loadAction = MTLLoadActionLoad;
                sdst.storeAction = MTLStoreActionStore;
            } else {
                sdst.texture = nil;
                sdst.level = 0;
                sdst.slice = 0;
                sdst.loadAction = MTLLoadActionDontCare;
                sdst.storeAction = MTLStoreActionDontCare;
            }
            if (o.pass_custom_dims) {
                again.renderTargetWidth = first.renderTargetWidth;
                again.renderTargetHeight = first.renderTargetHeight;
                again.defaultRasterSampleCount = first.defaultRasterSampleCount;
            } else {
                again.renderTargetWidth = 0;
                again.renderTargetHeight = 0;
                again.defaultRasterSampleCount = 0;
            }
            again.renderTargetArrayLength =
                o.pass_custom_layers ? first.renderTargetArrayLength : 0;
            o.pass = again;
            o.pass_reopen_ready = true;
        }
        desc = o.pass;
    }
    o.render = [o.cmd renderCommandEncoderWithDescriptor:desc];
    o.pass_opened = true;
    o.cache = {};
    o.stage_bindings_dirty |= 0x3u;
    o.ds_dirty = true;
    o.vb_dirty = true;
    o.viewports_dirty = true;
    o.scissors_dirty = true;
    o.last_scissor_empty = false;
    if (o.render) {
        if (Fenced()) {
            FenceRenderStart(o);
        } else {
            o.render_address_gen = address_generation.load(std::memory_order_acquire);
            UseAddressBuffers(o.render, true);
        }
        if (!o.pass_label.empty()) {
            o.render.label = [NSString stringWithUTF8String:o.pass_label.c_str()];
        }
    }
    return o.render;
}

id<MTLComputeCommandEncoder> ComputeEncoder(Owned& o) {
    FlushPendingUpdates(o);
    if (o.compute) {
        if (!Fenced()) {
            const u32 gen = address_generation.load(std::memory_order_acquire);
            if (gen != o.compute_address_gen) {
                o.compute_address_gen = gen;
                UseAddressBuffers(o.compute, false);
            }
        }
        return o.compute;
    }
    EndEncoders(o);
    o.compute = [o.cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    o.compute_cache = {};
    o.stage_bindings_dirty |= 0x4u;
    if (Fenced()) {
        FenceNonrenderStart(o, o.compute);
    } else {
        o.compute_address_gen = address_generation.load(std::memory_order_acquire);
        UseAddressBuffers(o.compute, false);
    }
    return o.compute;
}

id<MTLBlitCommandEncoder> BlitEncoder(Owned& o) {
    if (o.blit) {
        return o.blit;
    }
    EndEncoders(o);
    o.blit = [o.cmd blitCommandEncoder];
    if (Fenced()) {
        FenceNonrenderStart(o, o.blit);
    }
    return o.blit;
}

void FlushPendingUpdates(Owned& o) {
    if (o.pending_updates.empty()) {
        return;
    }
    // BlitEncoder may call EndEncoders. Detach the batch first and reuse its storage.
    std::vector<Owned::PendingUpdate> updates;
    updates.swap(o.pending_updates);
    id<MTLBlitCommandEncoder> blit = BlitEncoder(o);
    for (const auto& update : updates) {
        [blit copyFromBuffer:update.staging
                sourceOffset:update.src_offset
                    toBuffer:update.dst
           destinationOffset:update.dst_offset
                        size:update.size];
    }
    updates.clear();
    updates.swap(o.pending_updates);
    // Honor intervening barriers before consumers (including blit reads) and WAWs.
    EndBlit(o);
}

// ---- Resource binding ----

enum class Stage { Vertex, Fragment, Compute };

void SetBuffer(Owned& o, Stage stage, __unsafe_unretained id<MTLBuffer> buffer, u64 offset,
               u32 index) {
    const void* object = (__bridge void*)buffer;
    if (stage != Stage::Compute && index < o.cache.buffers[0].size()) {
        auto& slot = o.cache.buffers[stage == Stage::Fragment][index];
        if (slot.object == object) {
            if (slot.offset == offset) {
                return;
            }
            slot.offset = offset;
            if (stage == Stage::Vertex) {
                o.cache.vertex_buffers[index].valid = false;
                o.vb_dirty = true;
                if (index == o.cache.vs_push_slot) o.cache.vs_push_dirty = true;
                [o.render setVertexBufferOffset:offset atIndex:index];
            } else {
                if (index == o.cache.fs_push_slot) o.cache.fs_push_dirty = true;
                [o.render setFragmentBufferOffset:offset atIndex:index];
            }
            return;
        }
        slot = {const_cast<void*>(object), offset};
        if (stage == Stage::Vertex) {
            o.cache.vertex_buffers[index].valid = false;
            o.vb_dirty = true;
            if (index == o.cache.vs_push_slot) o.cache.vs_push_dirty = true;
        } else {
            if (index == o.cache.fs_push_slot) o.cache.fs_push_dirty = true;
        }
    } else if (stage == Stage::Compute && index < o.compute_cache.buffers.size()) {
        auto& slot = o.compute_cache.buffers[index];
        if (slot.object == object) {
            if (slot.offset == offset) {
                return;
            }
            slot.offset = offset;
            [o.compute setBufferOffset:offset atIndex:index];
            return;
        }
        slot = {const_cast<void*>(object), offset};
    }
    switch (stage) {
    case Stage::Vertex:
        [o.render setVertexBuffer:buffer offset:offset atIndex:index];
        break;
    case Stage::Fragment:
        [o.render setFragmentBuffer:buffer offset:offset atIndex:index];
        break;
    case Stage::Compute:
        [o.compute setBuffer:buffer offset:offset atIndex:index];
        break;
    }
}

void SetBytes(Owned& o, Stage stage, const void* bytes, u64 length, u32 index) {
    if (stage != Stage::Compute && index < o.cache.buffers[0].size()) {
        o.cache.buffers[stage == Stage::Fragment][index] = {}; // bytes replace the buffer
        if (stage == Stage::Vertex) {
            o.cache.vertex_buffers[index].valid = false;
            o.vb_dirty = true;
            if (index == o.cache.vs_push_slot) o.cache.vs_push_dirty = true;
        } else {
            if (index == o.cache.fs_push_slot) o.cache.fs_push_dirty = true;
        }
    } else if (stage == Stage::Compute && index < o.compute_cache.buffers.size()) {
        o.compute_cache.buffers[index] = {};
    }
    switch (stage) {
    case Stage::Vertex:
        [o.render setVertexBytes:bytes length:length atIndex:index];
        break;
    case Stage::Fragment:
        [o.render setFragmentBytes:bytes length:length atIndex:index];
        break;
    case Stage::Compute:
        [o.compute setBytes:bytes length:length atIndex:index];
        break;
    }
}

void SetTexture(Owned& o, Stage stage, __unsafe_unretained id<MTLTexture> texture, u32 index) {
    const void* object = (__bridge void*)texture;
    if (stage != Stage::Compute && index < o.cache.textures[0].size()) {
        void*& slot = o.cache.textures[stage == Stage::Fragment][index];
        if (slot == object) {
            return;
        }
        slot = const_cast<void*>(object);
    } else if (stage == Stage::Compute && index < o.compute_cache.textures.size()) {
        void*& slot = o.compute_cache.textures[index];
        if (slot == object) {
            return;
        }
        slot = const_cast<void*>(object);
    }
    switch (stage) {
    case Stage::Vertex:
        [o.render setVertexTexture:texture atIndex:index];
        break;
    case Stage::Fragment:
        [o.render setFragmentTexture:texture atIndex:index];
        break;
    case Stage::Compute:
        [o.compute setTexture:texture atIndex:index];
        break;
    }
}

void SetSampler(Owned& o, Stage stage, __unsafe_unretained id<MTLSamplerState> sampler, u32 index) {
    const void* object = (__bridge void*)sampler;
    if (stage != Stage::Compute && index < o.cache.samplers[0].size()) {
        void*& slot = o.cache.samplers[stage == Stage::Fragment][index];
        if (slot == object) {
            return;
        }
        slot = const_cast<void*>(object);
    } else if (stage == Stage::Compute && index < o.compute_cache.samplers.size()) {
        void*& slot = o.compute_cache.samplers[index];
        if (slot == object) {
            return;
        }
        slot = const_cast<void*>(object);
    }
    switch (stage) {
    case Stage::Vertex:
        [o.render setVertexSamplerState:sampler atIndex:index];
        break;
    case Stage::Fragment:
        [o.render setFragmentSamplerState:sampler atIndex:index];
        break;
    case Stage::Compute:
        [o.compute setSamplerState:sampler atIndex:index];
        break;
    }
}

/// Binds a stage's resources from the push descriptors (by the shader's binding map) and its
/// push constants.
void BindStage(Owned& o, Stage stage, const Metal::CompiledShader* shader,
               const BindingMap& bindings) {
    if (!shader) {
        return;
    }
    using Kind = Metal::ShaderBinding::Kind;
    const bool need_sizes = shader->buffer_size_buffer != ~0u;
    std::array<u32, Metal::kMaxBuffers> sizes;
    if (__builtin_expect(need_sizes, 0)) {
        sizes.fill(0);
    }
    const bool batch_tex = (stage == Stage::Fragment || stage == Stage::Vertex);
    // Only slots marked in tex_dirty are read below; __unsafe_unretained has no ARC zeroing need.
    std::array<__unsafe_unretained id<MTLTexture>, 32> tex_vals;
    u32 tex_dirty = 0;
    for (const auto& b : shader->bindings) {
        if (b.kind == Kind::PushConstants) {
            continue;
        }
        const Binding* binding = bindings.find_ptr((b.set << 16) | b.binding);
        for (u32 e = 0; e < b.count; ++e) {
            const Bound* bound =
                binding && e < binding->elements.size() ? &binding->elements[e] : nullptr;
            const u32 slot = b.msl_index + e;
            switch (b.kind) {
            case Kind::Buffer: {
                __unsafe_unretained id<MTLBuffer> buf =
                    bound && bound->buffer ? bound->buffer : null_buffer;
                const u64 off = bound && bound->buffer ? bound->offset : 0;
                SetBuffer(o, stage, buf, off, slot);
                if (__builtin_expect(need_sizes && slot < sizes.size(), 0)) {
                    sizes[slot] = bound && bound->buffer
                                      ? u32(std::min<u64>(bound->size, 0xffffffffu))
                                      : u32(null_buffer_length);
                }
                break;
            }
            case Kind::Texture:
            case Kind::StorageTexture:
            case Kind::TexelBuffer: {
                __unsafe_unretained id<MTLTexture> tex =
                    bound && bound->texture ? bound->texture : null_texture;
                if (batch_tex && slot < tex_vals.size()) {
                    const void* object = (__bridge void*)tex;
                    void*& cached = o.cache.textures[stage == Stage::Fragment][slot];
                    if (cached != object) {
                        cached = const_cast<void*>(object);
                        tex_vals[slot] = tex;
                        tex_dirty |= (1u << slot);
                    }
                } else {
                    SetTexture(o, stage, tex, slot);
                }
                break;
            }
            case Kind::Sampler: {
                __unsafe_unretained id<MTLSamplerState> samp =
                    bound && bound->sampler ? bound->sampler : null_sampler;
                SetSampler(o, stage, samp, slot);
                break;
            }
            default:
                break;
            }
        }
    }
    if (tex_dirty) {
        while (tex_dirty) {
            const u32 start = u32(std::countr_zero(tex_dirty));
            u32 end = start + 1;
            while (end < 32 && (tex_dirty & (1u << end))) {
                ++end;
            }
            const u32 len = end - start;
            const u32 mask = len == 32 ? ~0u : (((1u << len) - 1u) << start);
            tex_dirty &= ~mask;
            if (len == 1) {
                if (stage == Stage::Fragment) {
                    [o.render setFragmentTexture:tex_vals[start] atIndex:start];
                } else {
                    [o.render setVertexTexture:tex_vals[start] atIndex:start];
                }
            } else {
                const NSRange range = NSMakeRange(start, len);
                if (stage == Stage::Fragment) {
                    [o.render setFragmentTextures:&tex_vals[start] withRange:range];
                } else {
                    [o.render setVertexTextures:&tex_vals[start] withRange:range];
                }
            }
        }
    }
    if (shader->uses_push_constants) {
        const u32 slot = shader->push_constant_buffer;
        if (stage == Stage::Vertex) {
            if (o.cache.vs_push_dirty || o.cache.vs_push_slot != slot) {
                SetBytes(o, stage, o.push.data(), o.push.size(), slot);
                o.cache.vs_push_dirty = false;
                o.cache.vs_push_slot = slot;
            }
        } else if (stage == Stage::Fragment) {
            if (o.cache.fs_push_dirty || o.cache.fs_push_slot != slot) {
                SetBytes(o, stage, o.push.data(), o.push.size(), slot);
                o.cache.fs_push_dirty = false;
                o.cache.fs_push_slot = slot;
            }
        } else {
            SetBytes(o, stage, o.push.data(), o.push.size(), slot);
        }
    }
    if (shader->buffer_size_buffer != ~0u) {
        SetBytes(o, stage, sizes.data(), sizeof(u32) * shader->num_buffers,
                 shader->buffer_size_buffer);
    }
}

u32 IndexSize(VkIndexType type) {
    return type == VK_INDEX_TYPE_UINT32 ? 4 : 2;
}

/// Draw state from the pipeline and the dynamic state; false: skip the draw.
bool PrepareDraw(Owned& o) {
    if (!RenderEncoder(o)) {
        Log("a draw outside a render pass (skipped)");
        return false;
    }
    const auto* entry = o.graphics.get();
    if (!entry || !entry->render) {
        ++stats.skipped_no_pipeline;
        return false;
    }
    const Metal::RenderPipeline& p = *entry->render;
    if (p.primitive_emulated && !entry->rect_list && !entry->tess && !entry->geometry) {
        ++stats.skipped_emulated;
        Log("a topology Metal lacks (fan, quad list, adjacency) is not expanded yet (skipped)");
        return false;
    }
    if (o.rasterizer_discard) {
        ++stats.skipped_discard;
        return false;
    }
    // Generic (host pass) pipelines fix part of the state at creation.
    const auto& fixed = entry->fixed;
    const bool generic = entry->generic;
    const VkCullModeFlags cull_mode = generic && fixed.cull ? fixed.cull_mode : o.cull_mode;
    const VkFrontFace front_face = generic && fixed.front_face ? fixed.front : o.front_face;
    const bool depth_test = generic && fixed.depth ? fixed.depth_test : o.depth_test;
    const bool depth_write = generic && fixed.depth ? fixed.depth_write : o.depth_write;
    const VkCompareOp depth_compare = generic && fixed.depth ? fixed.depth_compare : o.depth_compare;
    const bool stencil_test = generic && fixed.stencil ? fixed.stencil_test : o.stencil_test;
    const bool depth_bias_enable =
        generic && fixed.depth_bias ? fixed.depth_bias_enable : o.depth_bias_enable;
    const auto cull = Metal::VkToMtl::CullMode(vk::CullModeFlags(cull_mode));
    if (cull.cull_all) {
        ++stats.skipped_discard;
        return false;
    }
    __unsafe_unretained id<MTLRenderCommandEncoder> enc = o.render;
    auto& c = o.cache;
    if (c.pipeline != p.state) {
        c.pipeline = p.state;
        [enc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)p.state];
    }
    if (c.fill != p.fill_mode) {
        c.fill = p.fill_mode;
        [enc setTriangleFillMode:MTLTriangleFillMode(p.fill_mode)];
    }
    if (c.clip != u32(p.depth_clip)) {
        c.clip = u32(p.depth_clip);
        [enc setDepthClipMode:p.depth_clip ? MTLDepthClipModeClip : MTLDepthClipModeClamp];
    }
    if (c.cull != cull.mode) {
        c.cull = cull.mode;
        [enc setCullMode:MTLCullMode(cull.mode)];
    }
    const u32 winding = Metal::RasterUtil::FrontWinding(vk::FrontFace(front_face));
    if (c.winding != winding) {
        c.winding = winding;
        [enc setFrontFacingWinding:MTLWinding(winding)];
    }

    // Viewports and scissors (Metal: negative-height viewports keep Vulkan's y; scissors clamped).
    if (o.viewports_dirty) {
        o.viewports_dirty = false;
        std::array<MTLViewport, 16> viewports;
        const u32 nv = u32(std::min<size_t>(o.viewports.size(), viewports.size()));
        for (u32 i = 0; i < nv; ++i) {
            const VkViewport& v = o.viewports[i];
            const auto m = Metal::RasterUtil::ToMetalViewport(v.x, v.y, v.width, v.height,
                                                              v.minDepth, v.maxDepth);
            viewports[i] = {m.origin_x, m.origin_y, m.width, m.height, m.znear, m.zfar};
        }
        if (nv) {
            const u64 hash = XXH3_64bits(viewports.data(), sizeof(MTLViewport) * nv) ^ nv;
            if (!c.viewport_set || c.viewport_hash != hash) {
                c.viewport_hash = hash;
                c.viewport_set = true;
                [enc setViewports:viewports.data() count:nv];
            }
        }
    }
    if (o.scissors_dirty) {
        o.scissors_dirty = false;
        o.last_scissor_empty = false;
        std::array<MTLScissorRect, 16> scissors;
        const u32 ns = u32(std::min<size_t>(o.scissors.size(), scissors.size()));
        for (u32 i = 0; i < ns; ++i) {
            const VkRect2D& s = o.scissors[i];
            Metal::RasterUtil::ScissorRect r;
            if (!Metal::RasterUtil::ClampScissor(s.offset.x, s.offset.y, s.extent.width,
                                                 s.extent.height, o.target_width, o.target_height,
                                                 r)) {
                o.last_scissor_empty = true;
                ++stats.skipped_discard;
                return false;
            }
            scissors[i] = {r.x, r.y, r.width, r.height};
        }
        if (ns) {
            const u64 hash = XXH3_64bits(scissors.data(), sizeof(MTLScissorRect) * ns) ^ ns;
            if (!c.scissor_set || c.scissor_hash != hash) {
                c.scissor_hash = hash;
                c.scissor_set = true;
                [enc setScissorRects:scissors.data() count:ns];
            }
        }
    } else if (o.last_scissor_empty) {
        ++stats.skipped_discard;
        return false;
    }

    // Depth and stencil.
    if (o.ds_dirty || !c.last_ds_valid) {
        Metal::DepthStencilKey ds;
        ds.depth_test = depth_test && p.depth_pixel_format;
        ds.depth_write = depth_write && p.depth_pixel_format;
        ds.depth_compare = u8(depth_compare);
        ds.stencil_test = stencil_test && p.stencil_pixel_format;
        // bloodborne-runtime: the current DepthStencilKey (mtl_depth_stencil.h) holds the Vulkan
        // values as bytes.
        const auto face = [](const Owned::Face& f) {
            Metal::StencilFace out;
            out.fail = u8(f.fail);
            out.pass = u8(f.pass);
            out.depth_fail = u8(f.depth_fail);
            out.compare = u8(f.compare);
            out.read_mask = u8(f.compare_mask);
            out.write_mask = u8(f.write_mask);
            return out;
        };
        ds.front = face(o.front);
        ds.back = face(o.back);
        bool ds_state_ok = c.last_ds_valid && (c.last_ds_key == ds);
        if (!ds_state_ok) {
            if (void* state = MetalShadow::DepthStencil(ds)) {
                c.last_ds_key = ds;
                c.last_ds_valid = true;
                ds_state_ok = true;
                if (c.depth_stencil != state) {
                    c.depth_stencil = state;
                    [enc setDepthStencilState:(__bridge id<MTLDepthStencilState>)state];
                }
            }
        }
        if (ds.stencil_test && (c.ref_front != o.front.reference || c.ref_back != o.back.reference)) {
            c.ref_front = o.front.reference;
            c.ref_back = o.back.reference;
            [enc setStencilFrontReferenceValue:o.front.reference backReferenceValue:o.back.reference];
        }
        const float bias[3] = {depth_bias_enable ? o.depth_bias[0] : 0.0f,
                               depth_bias_enable ? o.depth_bias[1] : 0.0f,
                               depth_bias_enable ? o.depth_bias[2] : 0.0f};
        if (std::memcmp(c.bias, bias, sizeof bias) != 0) {
            std::memcpy(c.bias, bias, sizeof bias);
            [enc setDepthBias:bias[0] slopeScale:bias[2] clamp:bias[1]];
        }
        if (std::memcmp(c.blend, o.blend_constants, sizeof c.blend) != 0) {
            std::memcpy(c.blend, o.blend_constants, sizeof c.blend);
            [enc setBlendColorRed:o.blend_constants[0]
                            green:o.blend_constants[1]
                             blue:o.blend_constants[2]
                            alpha:o.blend_constants[3]];
        }
        if (ds_state_ok) {
            o.ds_dirty = false;
        }
    }

    // Resources and vertex buffers.
    if (o.stage_bindings_dirty & 0x1u) {
        BindStage(o, Stage::Vertex, p.vs, o.graphics_bindings);
        o.stage_bindings_dirty &= ~0x1u;
    }
    if (o.stage_bindings_dirty & 0x2u) {
        BindStage(o, Stage::Fragment, p.fs, o.graphics_bindings);
        o.stage_bindings_dirty &= ~0x2u;
    }
    if (o.vb_dirty) {
        for (u32 i = 0; i < p.num_vertex_slots; ++i) {
            const auto& slot = p.vertex_slots[i];
            const auto& vb = slot.location < o.vertex_buffers.size() ? o.vertex_buffers[slot.location]
                                                                     : Owned::VertexBuffer{};
            u64 stride = vb.stride;
            if (!stride && generic && slot.location < entry->strides.size()) {
                stride = entry->strides[slot.location];
            }
            if (slot.constant || !stride) {
                stride = 16;
            }
            __unsafe_unretained id<MTLBuffer> buf = vb.buffer ? vb.buffer : null_buffer;
            const u64 off = vb.buffer ? vb.offset : 0;
            const void* obj = (__bridge void*)buf;
            if (slot.slot < c.vertex_buffers.size()) {
                auto& cached = c.vertex_buffers[slot.slot];
                if (cached.valid && cached.object == obj && cached.offset == off &&
                    cached.stride == stride) {
                    continue;
                }
                cached = {const_cast<void*>(obj), off, stride, true};
                c.buffers[0][slot.slot] = {}; // set with a stride: not a plain cached binding
                if (slot.slot == c.vs_push_slot) {
                    c.vs_push_dirty = true;
                }
            }
            [enc setVertexBuffer:buf
                          offset:off
                 attributeStride:stride
                         atIndex:slot.slot];
        }
        o.vb_dirty = false;
    }
    return true;
}

MTLPrimitiveType PrimitiveOf(const Owned& o) {
    return o.graphics->rect_list ? MTLPrimitiveTypeTriangle
                                 : MTLPrimitiveType(o.graphics->render->primitive_type);
}

/// Bytes and block size of a pixel format, for buffer <-> texture copies.
struct Block {
    u32 bytes{}, width{1}, height{1};
};
Block BlockOf(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatA8Unorm: case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Snorm:
    case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint: case MTLPixelFormatStencil8:
        return {1};
    case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Uint:
    case MTLPixelFormatR16Sint: case MTLPixelFormatR16Float: case MTLPixelFormatRG8Unorm:
    case MTLPixelFormatRG8Snorm: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
    case MTLPixelFormatB5G6R5Unorm: case MTLPixelFormatA1BGR5Unorm: case MTLPixelFormatABGR4Unorm:
    case MTLPixelFormatBGR5A1Unorm: case MTLPixelFormatDepth16Unorm:
        return {2};
    case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatR32Float:
    case MTLPixelFormatRG16Unorm: case MTLPixelFormatRG16Snorm: case MTLPixelFormatRG16Uint:
    case MTLPixelFormatRG16Sint: case MTLPixelFormatRG16Float: case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatRGBA8Snorm: case MTLPixelFormatRGBA8Uint:
    case MTLPixelFormatRGBA8Sint: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatRGB10A2Uint: case MTLPixelFormatRG11B10Float:
    case MTLPixelFormatRGB9E5Float: case MTLPixelFormatBGR10A2Unorm: case MTLPixelFormatDepth32Float:
        return {4};
    case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRG32Float:
    case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGBA16Snorm: case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatRGBA16Sint: case MTLPixelFormatRGBA16Float:
        return {8};
    case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint: case MTLPixelFormatRGBA32Float:
        return {16};
    case MTLPixelFormatBC1_RGBA: case MTLPixelFormatBC1_RGBA_sRGB: case MTLPixelFormatBC4_RUnorm:
    case MTLPixelFormatBC4_RSnorm:
        return {8, 4, 4};
    case MTLPixelFormatBC2_RGBA: case MTLPixelFormatBC2_RGBA_sRGB: case MTLPixelFormatBC3_RGBA:
    case MTLPixelFormatBC3_RGBA_sRGB: case MTLPixelFormatBC5_RGUnorm: case MTLPixelFormatBC5_RGSnorm:
    case MTLPixelFormatBC6H_RGBFloat: case MTLPixelFormatBC6H_RGBUfloat: case MTLPixelFormatBC7_RGBAUnorm:
    case MTLPixelFormatBC7_RGBAUnorm_sRGB:
        return {16, 4, 4};
    default:
        return {};
    }
}

void BufferImageCopy(Owned& o, BufferRef buffer, __unsafe_unretained id<MTLTexture> texture,
                     const VkBufferImageCopy& r, bool to_image) {
    MTLPixelFormat format = texture.pixelFormat;
    MTLBlitOption option = MTLBlitOptionNone;
    if (r.imageSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) {
        option = MTLBlitOptionStencilFromDepthStencil;
        format = MTLPixelFormatStencil8;
    } else if ((r.imageSubresource.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) &&
               format == MTLPixelFormatDepth32Float_Stencil8) {
        option = MTLBlitOptionDepthFromDepthStencil;
        format = MTLPixelFormatDepth32Float;
    }
    const Block block = BlockOf(format);
    if (!block.bytes) {
        Log("a buffer/image copy with a pixel format without a size table entry (skipped)");
        return;
    }
    const u32 row_texels = r.bufferRowLength ? r.bufferRowLength : r.imageExtent.width;
    const u32 image_rows = r.bufferImageHeight ? r.bufferImageHeight : r.imageExtent.height;
    const u64 bytes_per_row = u64((row_texels + block.width - 1) / block.width) * block.bytes;
    const u64 bytes_per_image = bytes_per_row * ((image_rows + block.height - 1) / block.height);
    const MTLSize size = MTLSizeMake(r.imageExtent.width, r.imageExtent.height, r.imageExtent.depth);
    const MTLOrigin origin = MTLOriginMake(r.imageOffset.x, r.imageOffset.y, r.imageOffset.z);
    id<MTLBlitCommandEncoder> blit = BlitEncoder(o);
    for (u32 layer = 0; layer < r.imageSubresource.layerCount; ++layer) {
        const u64 offset = buffer.offset + r.bufferOffset + layer * bytes_per_image;
        if (to_image) {
            [blit copyFromBuffer:buffer.buffer
                       sourceOffset:offset
                  sourceBytesPerRow:bytes_per_row
                sourceBytesPerImage:bytes_per_image
                         sourceSize:size
                          toTexture:texture
                   destinationSlice:r.imageSubresource.baseArrayLayer + layer
                   destinationLevel:r.imageSubresource.mipLevel
                  destinationOrigin:origin
                            options:option];
        } else {
            [blit copyFromTexture:texture
                             sourceSlice:r.imageSubresource.baseArrayLayer + layer
                             sourceLevel:r.imageSubresource.mipLevel
                            sourceOrigin:origin
                              sourceSize:size
                                toBuffer:buffer.buffer
                       destinationOffset:offset
                  destinationBytesPerRow:bytes_per_row
                destinationBytesPerImage:bytes_per_image
                                 options:option];
        }
    }
}

} // namespace

id<MTLTexture> ImageTexture(VkImage image) {
    return (__bridge id<MTLTexture>)TextureOfImage(image);
}

Stats& GetStats() {
    return stats;
}

VkImage ImageOfView(VkImageView view) {
    std::scoped_lock lock{maps_mutex};
    const auto it = view_infos.find(view);
    return it != view_infos.end() ? it->second.image : VK_NULL_HANDLE;
}

size_t AddressBufferCount() {
    if (Fenced()) {
        return 0;
    }
    std::scoped_lock lock{maps_mutex};
    return declared_buffers.size();
}

void Init(VkDevice dev, id<MTLCommandQueue> q, PFN_vkExportMetalObjectsEXT export_fn,
          PFN_vkGetBufferDeviceAddress address_fn) {
    vk_device = dev;
    queue = q;
    device = q.device;
    export_objects = export_fn;
    get_address = address_fn;
    get_mtl_buffer = export_fn ? FindGetMTLBuffer() : nullptr;
    if (export_fn && !get_mtl_buffer) {
        std::printf("Metal frame: vkGetMTLBufferMVK not found in MoltenVK: buffers cannot be "
                    "bound\n");
    }
    null_buffer = [device newBufferWithLength:65536 options:MTLResourceStorageModePrivate];
    null_buffer_length = 65536;
    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:1
                                                          height:1
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    td.storageMode = MTLStorageModePrivate;
    null_texture = [device newTextureWithDescriptor:td];
    null_sampler = [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
    MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
    rd.label = @"bbport device-address buffers";
    NSError* error = nil;
    residency = [device newResidencySetWithDescriptor:rd error:&error];
    if (residency) {
        [residency commit];
        [queue addResidencySet:residency];
        if (Fenced()) {
            SeedOrderFences();
        }
    } else {
        std::printf("Metal frame: no residency set (%s): every device-address buffer is declared "
                    "on each encoder instead\n",
                    error ? error.localizedDescription.UTF8String : "unknown");
    }
}

void EndEncoders(Owned& o) {
    FlushPendingUpdates(o);
    FlushPending(o);
    if (o.render) {
        if (Fenced()) {
            FenceRenderEnd(o);
        }
        [o.render endEncoding];
        o.render = nil;
    }
    if (o.compute) {
        if (Fenced()) {
            FenceNonrenderEnd(o, o.compute);
        }
        [o.compute endEncoding];
        o.compute = nil;
        o.compute_cache = {};
        o.stage_bindings_dirty |= 0x4u;
    }
    EndBlit(o);
}

void RetainFencesUntilDone(Owned& o) {
    SealOrderFences(o);
    if (o.fence_pool.empty()) {
        return;
    }
    // The command buffer does not retain what it uses (unretained references). Return fences to
    // the global pool once the GPU completes so no fence is ever updated twice while in flight.
    __block std::vector<id<MTLFence>> fences = std::move(o.fence_pool);
    o.fence_pool.clear();
    [o.cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
      {
          std::scoped_lock lock{fence_pool_mutex};
          for (id<MTLFence> f : fences) {
              if (global_fence_pool.size() < 256) {
                  global_fence_pool.push_back(f);
              }
          }
      }
      MetalFrame::TimedRelease("fences", fences);
    }];
}

void ReturnScratchWhenDone(Owned& o) {
    if (!o.scratch_used_buffers.empty()) {
        __block std::vector<id<MTLBuffer>> buffers = std::move(o.scratch_used_buffers);
        o.scratch_used_buffers.clear();
        [o.cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
          std::scoped_lock lock{scratch_pool_mutex};
          for (id<MTLBuffer> b : buffers) {
              if (b.length == (8ull << 20) && scratch_pool.size() < 16) {
                  scratch_pool.push_back(b);
              }
          }
          MetalFrame::TimedRelease("scratch buffers", buffers);
        }];
    }
    if (!o.update_staging_used_buffers.empty()) {
        __block std::vector<id<MTLBuffer>> buffers = std::move(o.update_staging_used_buffers);
        o.update_staging_used_buffers.clear();
        [o.cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
          std::scoped_lock lock{update_staging_pool_mutex};
          for (id<MTLBuffer> b : buffers) {
              if (b.length == kUpdateStagingChunk && update_staging_pool.size() < 16) {
                  update_staging_pool.push_back(b);
              }
          }
          MetalFrame::TimedRelease("update staging buffers", buffers);
        }];
    }
}

void CommitChunk(Owned& o) {
    assert(!o.defer_active);
    EndEncoders(o); // drains pending updates before staging buffers are handed off
    RetainFencesUntilDone(o);
    ReturnScratchWhenDone(o);
    if (!o.keep.empty()) {
        __block std::vector<id<MTLBuffer>> keep = std::move(o.keep);
        o.keep.clear();
        // Re-retain any still-bound fallback vertex/index buffer for the next chunk before the
        // committed chunk's completion handler can release `keep`.
        const auto keep_if_temporary = [](Owned& dst, const std::vector<id<MTLBuffer>>& keep_vec,
                                          __unsafe_unretained id<MTLBuffer> buf) {
            if (!buf) {
                return;
            }
            for (id<MTLBuffer> k : keep_vec) {
                if (k == buf) {
                    if (std::find(dst.keep.begin(), dst.keep.end(), k) == dst.keep.end()) {
                        dst.keep.push_back(k);
                    }
                    break;
                }
            }
        };
        for (const auto& vb : o.vertex_buffers) {
            keep_if_temporary(o, keep, vb.buffer);
        }
        keep_if_temporary(o, keep, o.index_buffer);
        [o.cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
          MetalFrame::TimedRelease("temporary buffers", keep);
        }];
    }
    if (bb_app_is_backgrounded()) {
        bb_app_wait_foreground();
    }
    BbMetalResidency::Flush();
    FlushResidency(o.cmd);
    [o.cmd commit];
    ResetOrderState(o);
    o.cmd = [queue commandBufferWithUnretainedReferences];
    o.cmd.label = @"bbport Metal path";
    o.scratch = nil; // its chunk now belongs to the committed command buffer
    o.scratch_used = 0;
    o.update_staging = nil; // its chunk now belongs to the committed command buffer
    o.update_staging_used = 0;
    o.chunk_draws = 0;
}

void SamplerCreated(VkSampler sampler, const VkSamplerCreateInfo* info) {
    using namespace Metal::VkToMtl;
    MTLSamplerDescriptor* d = [MTLSamplerDescriptor new];
    d.minFilter = MTLSamplerMinMagFilter(SamplerFilter(vk::Filter(info->minFilter)));
    d.magFilter = MTLSamplerMinMagFilter(SamplerFilter(vk::Filter(info->magFilter)));
    d.mipFilter = info->maxLod <= info->minLod && info->minLod == 0.0f
                      ? MTLSamplerMipFilterNotMipmapped
                      : MTLSamplerMipFilter(MipFilter(vk::SamplerMipmapMode(info->mipmapMode)));
    d.sAddressMode = MTLSamplerAddressMode(AddressMode(vk::SamplerAddressMode(info->addressModeU)));
    d.tAddressMode = MTLSamplerAddressMode(AddressMode(vk::SamplerAddressMode(info->addressModeV)));
    d.rAddressMode = MTLSamplerAddressMode(AddressMode(vk::SamplerAddressMode(info->addressModeW)));
    d.lodMinClamp = info->minLod;
    d.lodMaxClamp = info->maxLod;
    d.maxAnisotropy = info->anisotropyEnable ? NSUInteger(std::clamp(info->maxAnisotropy, 1.0f, 16.0f)) : 1;
    if (info->compareEnable) {
        d.compareFunction = MTLCompareFunction(SamplerCompare(vk::CompareOp(info->compareOp)));
    }
    d.borderColor = MTLSamplerBorderColor(BorderColor(vk::BorderColor(info->borderColor)).color);
    d.normalizedCoordinates = !info->unnormalizedCoordinates;
    if (info->mipLodBias != 0.0f) {
        Log("sampler LOD bias is not applied (Metal samplers have none)");
    }
    id<MTLSamplerState> state = [device newSamplerStateWithDescriptor:d];
    std::unique_lock lock{samplers_mutex};
    samplers_generation.fetch_add(1, std::memory_order_release);
    samplers[sampler] = state;
}

void SamplerDestroyed(VkSampler sampler) {
    std::unique_lock lock{samplers_mutex};
    samplers_generation.fetch_add(1, std::memory_order_release);
    samplers.erase(sampler);
}

/// 2D views of 3D images (M4): Metal has no such views, so these images stay MoltenVK's. How the
/// game uses them (drawn into, sampled, written) is logged once per use and format, to choose
/// their Metal replacement (a render pass's depth plane, or a copy of the slice).
std::unordered_set<VkImageView> slice_views;
std::atomic<size_t> slice_views_count{0};
void NoteSliceView(VkImageView view, const char* use) {
    if (slice_views_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    VkFormat format{};
    u32 layer = 0;
    {
        std::scoped_lock lock{maps_mutex};
        if (!slice_views.contains(view)) {
            return;
        }
        if (auto it = view_infos.find(view); it != view_infos.end()) {
            format = it->second.format;
            layer = it->second.range.baseArrayLayer;
        }
    }
    static std::mutex logged_mutex;
    static std::set<std::pair<std::string, int>> logged;
    std::scoped_lock lock{logged_mutex};
    if (logged.emplace(use, int(format)).second) {
        std::printf("Metal frame: a 2D view of a 3D image (format %d, slice %u) is %s\n",
                    int(format), layer, use);
    }
}

void ImageViewCreated(VkImageView view, const VkImageViewCreateInfo* info) {
    const bool flat_view = info->viewType == VK_IMAGE_VIEW_TYPE_2D ||
                           info->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    __unsafe_unretained id<MTLTexture> image =
        flat_view ? (__bridge id<MTLTexture>)TextureOfImage(info->image) : nil;
    {
        std::unique_lock vlock{views_mutex};
        if (views.erase(view)) {
            views_generation.fetch_add(1, std::memory_order_release);
        }
    }
    std::scoped_lock lock{maps_mutex};
    view_infos[view] = {info->image, info->format, info->subresourceRange};
    view_infos_generation.fetch_add(1, std::memory_order_release);
    {
        // Which views MoltenVK still makes (images Metal does not make), once per kind.
        static std::set<std::pair<int, int>> kinds;
        __unsafe_unretained id<MTLTexture> base =
            flat_view ? image : (__bridge id<MTLTexture>)TextureOfImage(info->image);
        if (base && kinds.emplace(int(info->viewType), int(base.textureType)).second) {
            std::printf("Metal frame: a MoltenVK image (texture type %d, format %d) gets a view of "
                        "type %d\n",
                        int(base.textureType), int(base.pixelFormat), int(info->viewType));
        }
    }
    if (image && image.textureType == MTLTextureType3D) {
        slice_views.insert(view);
    } else {
        slice_views.erase(view);
    }
    slice_views_count.store(slice_views.size(), std::memory_order_release);
}

void ImageViewDestroyed(VkImageView view) {
    {
        std::unique_lock vlock{views_mutex};
        if (views.erase(view)) {
            views_generation.fetch_add(1, std::memory_order_release);
        }
    }
    std::scoped_lock lock{maps_mutex};
    view_infos.erase(view);
    view_infos_generation.fetch_add(1, std::memory_order_release);
    slice_views.erase(view);
    slice_views_count.store(slice_views.size(), std::memory_order_release);
}

void ImageMade(VkImage image, id<MTLTexture> texture) {
    if (!texture) {
        texture = ExportTexture(image, VK_NULL_HANDLE);
    }
    if (!texture) {
        return;
    }
    std::unique_lock lock{images_mutex};
    image_textures[image] = texture;
    images_generation.fetch_add(1, std::memory_order_release); // a reused handle value
}

void ImageGone(VkImage image) {
    std::unique_lock lock{images_mutex};
    if (image_textures.erase(image)) {
        images_generation.fetch_add(1, std::memory_order_release);
    }
}

bool MakeView(VkImageView view, const VkImageViewCreateInfo* info) {
    namespace VkToMtl = Metal::VkToMtl;
    id<MTLTexture> base = nil;
    {
        std::shared_lock lock{images_mutex};
        if (auto it = image_textures.find(info->image); it != image_textures.end()) {
            base = it->second;
        }
    }
    if (!base) {
        return false;
    }
    const auto format = vk::Format(info->format);
    auto pixel_format = MTLPixelFormat(VkToMtl::PixelFormat(format));
    if (pixel_format == MTLPixelFormatInvalid) {
        return false;
    }
    const VkImageSubresourceRange& range = info->subresourceRange;
    const bool depth_stencil = VkToMtl::IsDepthPixelFormat(u32(base.pixelFormat)) ||
                               VkToMtl::HasStencilPixelFormat(u32(base.pixelFormat));
    if (depth_stencil) {
        // A stencil-only view reads the stencil plane; a depth view the texture itself.
        pixel_format = base.pixelFormat;
        if (range.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT &&
            VkToMtl::IsDepthPixelFormat(u32(base.pixelFormat))) {
#if TARGET_OS_IPHONE
            pixel_format = MTLPixelFormatX32_Stencil8; // iOS: 32-bit depth only
#else
            pixel_format = base.pixelFormat == MTLPixelFormatDepth32Float_Stencil8
                               ? MTLPixelFormatX32_Stencil8
                               : MTLPixelFormatX24_Stencil8;
#endif
        }
    }
    const NSUInteger levels = range.levelCount == VK_REMAINING_MIP_LEVELS
                                  ? base.mipmapLevelCount - range.baseMipLevel
                                  : range.levelCount;
    const bool volume = base.textureType == MTLTextureType3D;
    const NSUInteger base_slices =
        base.textureType == MTLTextureTypeCube ? 6 : base.arrayLength;
    const NSUInteger layers = range.layerCount == VK_REMAINING_ARRAY_LAYERS
                                  ? base_slices - range.baseArrayLayer
                                  : range.layerCount;
    const bool multisample = base.sampleCount > 1;
    MTLTextureType type = MTLTextureType2D;
    switch (info->viewType) {
    case VK_IMAGE_VIEW_TYPE_3D:
        type = MTLTextureType3D;
        break;
    case VK_IMAGE_VIEW_TYPE_CUBE:
        type = MTLTextureTypeCube;
        break;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
        type = MTLTextureTypeCubeArray;
        break;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        type = multisample ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray;
        break;
    default: // 1D images are 2D textures (NewTexture)
        type = multisample ? MTLTextureType2DMultisample : MTLTextureType2D;
        break;
    }
    const NSRange level_range = NSMakeRange(range.baseMipLevel, levels);
    const NSRange slice_range = volume ? NSMakeRange(0, 1) : NSMakeRange(range.baseArrayLayer, layers);
    const auto swizzle = depth_stencil ? VkToMtl::IdentitySwizzle
                                       : VkToMtl::ComposeSwizzle(vk::ComponentMapping{
                                                                     vk::ComponentSwizzle(info->components.r),
                                                                     vk::ComponentSwizzle(info->components.g),
                                                                     vk::ComponentSwizzle(info->components.b),
                                                                     vk::ComponentSwizzle(info->components.a)},
                                                                 format);
    id<MTLTexture> texture = nil;
    if (pixel_format == base.pixelFormat && type == base.textureType && range.baseMipLevel == 0 &&
        levels == base.mipmapLevelCount && (volume || (range.baseArrayLayer == 0 && layers == base_slices)) &&
        swizzle == VkToMtl::IdentitySwizzle) {
        texture = base; // the whole texture as it is
    } else if (swizzle == VkToMtl::IdentitySwizzle) {
        texture = [base newTextureViewWithPixelFormat:pixel_format
                                          textureType:type
                                               levels:level_range
                                               slices:slice_range];
    } else {
        texture = [base newTextureViewWithPixelFormat:pixel_format
                                          textureType:type
                                               levels:level_range
                                               slices:slice_range
                                              swizzle:MTLTextureSwizzleChannelsMake(
                                                          MTLTextureSwizzle(swizzle.r),
                                                          MTLTextureSwizzle(swizzle.g),
                                                          MTLTextureSwizzle(swizzle.b),
                                                          MTLTextureSwizzle(swizzle.a))];
    }
    if (!texture) {
        return false;
    }
    {
        std::unique_lock vlock{views_mutex};
        views_generation.fetch_add(1, std::memory_order_release);
        views[view] = texture;
    }
    std::scoped_lock lock{maps_mutex};
    view_infos[view] = {info->image, info->format, range};
    view_infos_generation.fetch_add(1, std::memory_order_release);
    return true;
}

void BufferMade(VkBuffer buffer) {
    const RegisteredBuffer ref = ResolveFromDriver(buffer);
    if (!ref.buffer) {
        return;
    }
    std::unique_lock lock{registered_mutex};
    registered[buffer] = ref;
    registered_generation.fetch_add(1, std::memory_order_release); // a reused handle value
}

void MetalBufferMade(VkBuffer buffer, id<MTLBuffer> mtl) {
    std::unique_lock lock{registered_mutex};
    registered[buffer] = {mtl, 0, mtl ? mtl.length : 0};
    registered_generation.fetch_add(1, std::memory_order_release);
}

u64 BufferAddress(VkBuffer buffer) {
    const BufferRef ref = ResolveBuffer(buffer);
    return ref.buffer ? ref.buffer.gpuAddress + ref.offset : 0;
}

void BufferRetiring(VkBuffer buffer) {
    // Lock order: registered_mutex -> maps_mutex (maps_mutex never acquires registered_mutex).
    std::unique_lock reg_lock{registered_mutex};
    const auto it = registered.find(buffer);
    if (it == registered.end() || it->second.retiring) {
        return;
    }
    it->second.retiring = true;
    const bool drop_declared = it->second.address_declared;
    it->second.address_declared = false;
    id<MTLBuffer> retiring = it->second.buffer;
    if (!drop_declared || !retiring) {
        return;
    }
    const void* key = (__bridge const void*)retiring;
    std::scoped_lock lock{maps_mutex};
    if (const auto rc = declared_refcounts.find(key); rc != declared_refcounts.end()) {
        if (--rc->second == 0) {
            declared_refcounts.erase(rc);
            if (std::erase(declared_buffers, retiring)) {
                PublishDeclaredSnapshotLocked();
                address_generation.fetch_add(1, std::memory_order_release);
            }
        }
    }
}

void BufferGone(VkBuffer buffer) {
    // Lock order: registered_mutex -> maps_mutex.
    std::unique_lock reg_lock{registered_mutex};
    const auto it = registered.find(buffer);
    if (it == registered.end()) {
        return;
    }
    id<MTLBuffer> gone = it->second.buffer;
    const bool drop_address = it->second.has_address;
    const bool drop_declared = it->second.address_declared;
    registered.erase(it);
    registered_generation.fetch_add(1, std::memory_order_release);
    // A buffer reached by GPU address stays in these lists and in the residency set, which hold
    // it: without this a destroyed buffer was kept alive, resident and counted by Metal for the
    // rest of the process (the pool's regions, replaced as they merge, added 1.5-2 GB to
    // currentAllocatedSize). Refcounts protect MoltenVK suballocated backing buffers shared with
    // other live VkBuffers.
    if (!gone || (!drop_address && !drop_declared)) {
        return;
    }
    const void* key = (__bridge const void*)gone;
    std::scoped_lock lock{maps_mutex};
    bool snapshot_dirty = false;
    if (drop_declared) {
        if (const auto rc = declared_refcounts.find(key); rc != declared_refcounts.end()) {
            if (--rc->second == 0) {
                declared_refcounts.erase(rc);
                if (std::erase(declared_buffers, gone)) {
                    snapshot_dirty = true;
                }
            }
        }
    }
    if (drop_address) {
        if (const auto rc = address_refcounts.find(key); rc != address_refcounts.end()) {
            if (--rc->second == 0) {
                address_refcounts.erase(rc);
                if (std::erase(address_buffers, gone)) {
                    EnqueueResidencyOp(gone, false);
                    snapshot_dirty = true;
                }
            }
        }
    }
    if (snapshot_dirty) {
        PublishDeclaredSnapshotLocked();
        address_generation.fetch_add(1, std::memory_order_release);
    }
}

void DeviceAddressTaken(VkBuffer buffer) {
    // Lock order: registered_mutex -> maps_mutex (prevents races with BufferRetiring/BufferGone).
    std::unique_lock reg_lock{registered_mutex};
    id<MTLBuffer> mtl = nil;
    bool is_registered = false;
    if (const auto it = registered.find(buffer); it != registered.end()) {
        if (it->second.retiring || it->second.has_address) {
            return;
        }
        mtl = it->second.buffer;
        if (!mtl) {
            return;
        }
        it->second.has_address = true;
        is_registered = true;
        if (mtl.length >= kDeclaredMinBytes || !residency) {
            it->second.address_declared = true;
        }
    }
    if (is_registered) {
        const bool want_declared = mtl.length >= kDeclaredMinBytes || !residency;
        const void* key = (__bridge const void*)mtl;
        std::scoped_lock lock{maps_mutex};
        bool snapshot_dirty = false;
        if (++address_refcounts[key] == 1 &&
            std::find(address_buffers.begin(), address_buffers.end(), mtl) ==
                address_buffers.end()) {
            address_buffers.push_back(mtl);
            EnqueueResidencyOp(mtl, true);
            snapshot_dirty = true;
        }
        if (want_declared && ++declared_refcounts[key] == 1 &&
            std::find(declared_buffers.begin(), declared_buffers.end(), mtl) ==
                declared_buffers.end()) {
            declared_buffers.push_back(mtl);
            snapshot_dirty = true;
        }
        if (snapshot_dirty) {
            static const bool log_stats = std::getenv("BB_FRAME_STATS") != nullptr;
            if (log_stats && (address_buffers.size() == 1 || address_buffers.size() % 8 == 0 ||
                              declared_buffers.size() == 32)) {
                size_t lt16 = 0, b16_64 = 0, ge64 = 0;
                for (id<MTLBuffer> b : address_buffers) {
                    const NSUInteger len = b.length;
                    if (len < (16ull << 20)) {
                        ++lt16;
                    } else if (len < (64ull << 20)) {
                        ++b16_64;
                    } else {
                        ++ge64;
                    }
                }
                std::printf("Metal frame: device-address buffers total=%zu declared=%zu "
                            "(<16M=%zu, 16-64M=%zu, >=64M=%zu, fenced=%d)\n",
                            address_buffers.size(), declared_buffers.size(), lt16, b16_64, ge64,
                            Fenced() ? 1 : 0);
            }
            PublishDeclaredSnapshotLocked();
            address_generation.fetch_add(1, std::memory_order_release);
        }
        return;
    }
    reg_lock.unlock();

    BufferRef fallback_ref = ResolveBuffer(buffer);
    mtl = fallback_ref.buffer;
    if (!mtl) {
        return;
    }
    const bool want_declared = mtl.length >= kDeclaredMinBytes || !residency;
    const void* key = (__bridge const void*)mtl;
    std::scoped_lock lock{maps_mutex};
    if (std::find(address_buffers.begin(), address_buffers.end(), mtl) ==
        address_buffers.end()) {
        address_buffers.push_back(mtl);
        // Unregistered buffer: never decremented by BufferGone; pin refcount > 0 so a sibling
        // registered VkBuffer sharing this backing MTLBuffer cannot evict it prematurely.
        ++address_refcounts[key];
        if (want_declared) {
            if (std::find(declared_buffers.begin(), declared_buffers.end(), mtl) ==
                declared_buffers.end()) {
                declared_buffers.push_back(mtl);
            }
            ++declared_refcounts[key];
        }
        EnqueueResidencyOp(mtl, true);
        PublishDeclaredSnapshotLocked();
        address_generation.fetch_add(1, std::memory_order_release);
    }
}

void FlushResidency(id<MTLCommandBuffer> cmd) {
    if (residency_dirty.load(std::memory_order_acquire)) {
        std::scoped_lock commit_lock{residency_commit_mutex};
        std::vector<std::pair<id<MTLBuffer>, bool>> ops;
        std::vector<id<MTLBuffer>> retired;
        id<MTLResidencySet> set = nil;
        {
            std::scoped_lock rlock{residency_mutex};
            set = residency;
            if (!set || pending_residency_ops.empty()) {
                residency_dirty.store(false, std::memory_order_release);
            } else {
                ops.swap(pending_residency_ops);
                retired.swap(retired_residency_buffers);
                residency_dirty.store(false, std::memory_order_release);
            }
        }
        if (set && !ops.empty()) {
            @autoreleasepool {
                for (const auto& [buf, is_add] : ops) {
                    if (is_add) {
                        [set addAllocation:buf];
                    } else {
                        [set removeAllocation:buf];
                    }
                }
                [set commit];
            }
        }
        if (!retired.empty()) {
            std::scoped_lock rlock{residency_mutex};
            pending_gpu_retired.insert(pending_gpu_retired.end(), retired.begin(), retired.end());
        }
    }
    if (cmd && queue && cmd.commandQueue == queue) {
        std::vector<id<MTLBuffer>> gpu_retired;
        {
            std::scoped_lock rlock{residency_mutex};
            if (!pending_gpu_retired.empty()) {
                gpu_retired.swap(pending_gpu_retired);
            }
        }
        if (!gpu_retired.empty()) {
            __block std::vector<id<MTLBuffer>> keep_retired = std::move(gpu_retired);
            [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
              MetalFrame::TimedRelease("retired residency buffers", keep_retired);
            }];
        }
    }
}

void Barrier(Owned& o) {
    o.war_pending = true; // fenced ordering: the next compute/blit encoder waits for renders
    if (Fenced() && o.compute) {
        for (id<MTLFence> fence : o.render_fences) {
            [o.compute waitForFence:fence];
        }
        o.render_fences.clear();
        o.war_pending = false;
    }
    // Tracked resources order the encoders; inside a compute encoder dispatches are serial.
    // Only close encoded work. Queued updates can share a later blit until a consumer
    // or an overlapping write forces FlushPendingUpdates to encode and close it.
    EndBlit(o);
}

namespace {
/// The texture, level and slice to render into for an attachment view: the image's own texture
/// when it has the view's pixel format (MoltenVK's exported view textures can lack render-target
/// usage), else the view's.
struct Attachment {
    __unsafe_unretained id<MTLTexture> texture{};
    u32 level{}, slice{};
};
Attachment AttachmentOf(VkImageView view) {
    NoteSliceView(view, "drawn into (a render target)");
    struct Entry {
        VkImageView key{};
        __unsafe_unretained id<MTLTexture> texture{};
        u32 level{};
        u32 slice{};
        u64 vi_gen{~0ull};
        u64 v_gen{~0ull};
        u64 img_gen{~0ull};
    };
    thread_local std::array<Entry, 64> cache{};
    const u64 vi_gen = view_infos_generation.load(std::memory_order_acquire);
    const u64 v_gen = views_generation.load(std::memory_order_acquire);
    const u64 img_gen = images_generation.load(std::memory_order_acquire);
    Entry& slot = cache[HandleHashSlot(reinterpret_cast<uintptr_t>(view), 58)];
    if (slot.key == view && slot.vi_gen == vi_gen && slot.v_gen == v_gen &&
        slot.img_gen == img_gen) {
        return {slot.texture, slot.level, slot.slice};
    }
    ViewInfo vi{};
    bool known = false;
    u64 locked_vi_gen = 0;
    {
        std::scoped_lock lock{maps_mutex};
        locked_vi_gen = view_infos_generation.load(std::memory_order_relaxed);
        if (auto it = view_infos.find(view); it != view_infos.end()) {
            vi = it->second;
            known = true;
        }
    }
    const u64 cur_v_gen = views_generation.load(std::memory_order_acquire);
    __unsafe_unretained id<MTLTexture> view_texture =
        (__bridge id<MTLTexture>)TextureOfView(view);
    const u64 cur_img_gen = images_generation.load(std::memory_order_acquire);
    Attachment result{view_texture, 0, 0};
    if (known) {
        __unsafe_unretained id<MTLTexture> image =
            (__bridge id<MTLTexture>)TextureOfImage(vi.image);
        if (image && (!view_texture || image.pixelFormat == view_texture.pixelFormat)) {
            result = {image, vi.range.baseMipLevel, vi.range.baseArrayLayer};
        }
    }
    if (result.texture) {
        slot = {view, result.texture, result.level, result.slice, locked_vi_gen, cur_v_gen,
                cur_img_gen};
    }
    return result;
}
} // namespace

void BeginRendering(Owned& o, const VkRenderingInfo* info) {
    EndEncoders(o);
    const auto reset_descriptor = [&](MTLRenderPassDescriptor* d) {
        for (u32 i = 0; i < o.pass_color_count; ++i) {
            auto* ca = d.colorAttachments[i];
            ca.texture = nil;
            ca.level = 0;
            ca.slice = 0;
            ca.loadAction = MTLLoadActionDontCare;
            ca.storeAction = MTLStoreActionDontCare;
            ca.clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        }
        auto* da = d.depthAttachment;
        da.texture = nil;
        da.level = 0;
        da.slice = 0;
        da.loadAction = MTLLoadActionDontCare;
        da.storeAction = MTLStoreActionDontCare;
        da.clearDepth = 1.0;
        auto* sa = d.stencilAttachment;
        sa.texture = nil;
        sa.level = 0;
        sa.slice = 0;
        sa.loadAction = MTLLoadActionDontCare;
        sa.storeAction = MTLStoreActionDontCare;
        sa.clearStencil = 0;
        if (o.pass_custom_dims) {
            d.renderTargetWidth = 0;
            d.renderTargetHeight = 0;
            d.defaultRasterSampleCount = 0;
        }
        if (o.pass_custom_layers) {
            d.renderTargetArrayLength = 0;
        }
    };
    if (!o.pass_first_storage) {
        o.pass_first_storage = [[MTLRenderPassDescriptor alloc] init];
    } else {
        reset_descriptor(o.pass_first_storage);
    }
    MTLRenderPassDescriptor* rp = o.pass_first_storage;
    const auto load = [](VkAttachmentLoadOp op) {
        return op == VK_ATTACHMENT_LOAD_OP_CLEAR       ? MTLLoadActionClear
               : op == VK_ATTACHMENT_LOAD_OP_DONT_CARE ? MTLLoadActionDontCare
                                                       : MTLLoadActionLoad;
    };
    const auto store = [](VkAttachmentStoreOp op) {
        return op == VK_ATTACHMENT_STORE_OP_DONT_CARE ? MTLStoreActionDontCare
                                                      : MTLStoreActionStore;
    };
    u32 width = info->renderArea.offset.x + info->renderArea.extent.width;
    u32 height = info->renderArea.offset.y + info->renderArea.extent.height;
    bool any = false;
    bool clears = false;
    bool all_load_store = true;
    u64 shape_fmts = 0;
    u64 shape_depth_fmt = 0;
    for (u32 i = 0; i < info->colorAttachmentCount; ++i) {
        const VkRenderingAttachmentInfo& a = info->pColorAttachments[i];
        const Attachment at = a.imageView ? AttachmentOf(a.imageView) : Attachment{};
        id<MTLTexture> texture = at.texture;
        if (!texture) {
            continue;
        }
        any = true;
        if (i < 8) {
            shape_fmts = shape_fmts * 1315423911ull + u64(texture.pixelFormat) + (u64(i + 1) << 16);
        }
        auto* ca = rp.colorAttachments[i];
        ca.texture = texture;
        ca.level = at.level;
        ca.slice = at.slice;
        const MTLLoadAction la = load(a.loadOp);
        const MTLStoreAction sa = store(a.storeOp);
        ca.loadAction = la;
        ca.storeAction = sa;
        const auto& c = a.clearValue.color.float32;
        ca.clearColor = MTLClearColorMake(c[0], c[1], c[2], c[3]);
        clears |= (la == MTLLoadActionClear);
        all_load_store &= (la == MTLLoadActionLoad && sa == MTLStoreActionStore);

        width = u32(std::max<NSUInteger>(1, texture.width >> at.level));
        height = u32(std::max<NSUInteger>(1, texture.height >> at.level));
    }
    const VkRenderingAttachmentInfo* depth = info->pDepthAttachment;
    const VkRenderingAttachmentInfo* stencil = info->pStencilAttachment;
    if (depth && depth->imageView) {
        const Attachment at = AttachmentOf(depth->imageView);
        if (id<MTLTexture> texture = at.texture) {
            any = true;
            shape_depth_fmt = u64(texture.pixelFormat);
            auto* da = rp.depthAttachment;
            da.texture = texture;
            da.level = at.level;
            da.slice = at.slice;
            const MTLLoadAction la = load(depth->loadOp);
            const MTLStoreAction sa = store(depth->storeOp);
            da.loadAction = la;
            da.storeAction = sa;
            da.clearDepth = depth->clearValue.depthStencil.depth;
            clears |= (la == MTLLoadActionClear);
            all_load_store &= (la == MTLLoadActionLoad && sa == MTLStoreActionStore);

            width = u32(std::max<NSUInteger>(1, texture.width >> at.level));
            height = u32(std::max<NSUInteger>(1, texture.height >> at.level));
        }
    }
    if (stencil && stencil->imageView) {
        const Attachment at = AttachmentOf(stencil->imageView);
        if (id<MTLTexture> texture = at.texture) {
            any = true;
            auto* sa_att = rp.stencilAttachment;
            sa_att.texture = texture;
            sa_att.level = at.level;
            sa_att.slice = at.slice;
            const MTLLoadAction la = load(stencil->loadOp);
            const MTLStoreAction sa = store(stencil->storeOp);
            sa_att.loadAction = la;
            sa_att.storeAction = sa;
            sa_att.clearStencil = stencil->clearValue.depthStencil.stencil;
            clears |= (la == MTLLoadActionClear);
            all_load_store &= (la == MTLLoadActionLoad && sa == MTLStoreActionStore);
        }
    }
    o.pass_color_count = std::max(o.pass_color_count, info->colorAttachmentCount);
    o.pass_custom_dims = !any;
    if (!any) {
        const u32 w = std::max(1u, width);
        const u32 h = std::max(1u, height);
        rp.renderTargetWidth = w;
        rp.renderTargetHeight = h;
        rp.defaultRasterSampleCount = 1;
    }
    o.pass_custom_layers = info->layerCount > 1;
    if (info->layerCount > 1) {
        rp.renderTargetArrayLength = info->layerCount;
    }
    o.target_width = width;
    o.target_height = height;
    {
        u64 h = (u64(width) << 32) | u64(height);
        h ^= 0x9e3779b97f4a7c15ull;
        u64 fmts = shape_fmts;
        if (shape_depth_fmt) {
            fmts ^= (shape_depth_fmt * 0xbf58476d1ce4e5b9ull);
        }
        h ^= fmts;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        o.pass_shape_key = h ? h : 1;
    }
    o.viewports_dirty = true;
    o.scissors_dirty = true;
    o.last_scissor_empty = false;
    o.rendering = true;
    o.last_draw_tess = false;
    o.pass_first = rp;
    o.pass_opened = false;
    o.pass_reopen_ready = any && all_load_store;
    o.pass_clears = clears;
    // Point o.pass at rp until a reopen actually occurs (RenderEncoder populates o.pass_storage
    // lazily when o.pass_opened && !o.pass_reopen_ready).
    o.pass = rp;
}

void EndRendering(Owned& o) {
    FlushPending(o);
    if (!o.render && !o.pass_opened && o.pass_clears) {
        RenderEncoder(o); // a pass without draws still performs its clears
    }
    if (o.render) {
        if (Fenced()) {
            FenceRenderEnd(o);
        }
        [o.render endEncoding];
        o.render = nil;
    }
    if (o.pass == o.pass_storage && o.pass_storage) {
        for (u32 i = 0; i < o.pass_color_count; ++i) {
            o.pass_storage.colorAttachments[i].texture = nil;
        }
        o.pass_storage.depthAttachment.texture = nil;
        o.pass_storage.stencilAttachment.texture = nil;
    }
    o.rendering = false;
    o.pass = nil;
    o.pass_first = nil;
    o.pass_reopen_ready = false;
    o.pass_shape_key = 0;
    // BB_METAL_CHUNK=<draws> (default 0: off): commit partway through the frame. Off because the
    // renderer writes guest data into GPU memory from the CPU while it records (host copies),
    // assuming nothing of the frame runs before the submit: an early chunk read data meant for
    // later draws (broken geometry while walking). Needs those writes ordered first.
    static const u32 chunk = [] {
        const char* env = std::getenv("BB_METAL_CHUNK");
        return env ? u32(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    if (chunk && o.chunk_draws >= chunk) {
        CommitChunk(o);
    }
}

void BindPipeline(Owned& o, VkPipelineBindPoint point, VkPipeline pipeline) {
    const u64 gen = MetalShadow::PipelinesGeneration();
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        if (pipeline == o.last_compute_handle && gen == o.last_compute_gen) {
            return;
        }
        o.compute_pipeline = MetalShadow::FindCompute(pipeline);
        o.last_compute_handle = pipeline;
        o.last_compute_gen = gen;
        o.stage_bindings_dirty |= 0x4u;
    } else {
        if (pipeline == o.last_graphics_handle && gen == o.last_graphics_gen) {
            o.graphics_bound = true;
            return;
        }
        o.graphics = MetalShadow::FindGraphics(pipeline);
        o.graphics_bound = true;
        o.last_graphics_handle = pipeline;
        o.last_graphics_gen = gen;
        o.stage_bindings_dirty |= 0x3u;
        o.ds_dirty = true;
        o.vb_dirty = true;
    }
}

namespace {
/// The Metal objects of one descriptor write, into `elements` (grown as needed).
void DecodeWrite(const VkWriteDescriptorSet& write, BindingElements& elements,
                 std::vector<id<MTLBuffer>>* keep);
std::mutex sets_mutex;
std::unordered_map<VkDescriptorSet, BindingMap> descriptor_sets;
/// Retains rare unregistered ResolveFromDriver fallback buffers referenced by descriptor_sets.
std::vector<id<MTLBuffer>> descriptor_set_fallback_keep;
} // namespace

void DescriptorSetsUpdated(u32 count, const VkWriteDescriptorSet* writes) {
    std::scoped_lock lock{sets_mutex};
    for (u32 w = 0; w < count; ++w) {
        DecodeWrite(writes[w], descriptor_sets[writes[w].dstSet][writes[w].dstBinding].elements,
                    &descriptor_set_fallback_keep);
    }
}

void BindDescriptorSets(Owned& o, VkPipelineBindPoint point, u32 first_set, u32 count,
                        const VkDescriptorSet* sets) {
    auto& bindings = point == VK_PIPELINE_BIND_POINT_COMPUTE ? o.compute_bindings
                                                             : o.graphics_bindings;
    o.stage_bindings_dirty |= (point == VK_PIPELINE_BIND_POINT_COMPUTE ? 0x4u : 0x3u);
    std::scoped_lock lock{sets_mutex};
    for (u32 i = 0; i < count; ++i) {
        auto it = descriptor_sets.find(sets[i]);
        if (it == descriptor_sets.end()) {
            continue;
        }
        it->second.for_each([&](u32 binding, const Binding& contents) {
            bindings[((first_set + i) << 16) | binding] = contents;
        });
    }
}

void PushDescriptorSet(Owned& o, VkPipelineBindPoint point, u32 set, u32 count,
                       const VkWriteDescriptorSet* writes) {
    auto& bindings = point == VK_PIPELINE_BIND_POINT_COMPUTE ? o.compute_bindings
                                                             : o.graphics_bindings;
    o.stage_bindings_dirty |= (point == VK_PIPELINE_BIND_POINT_COMPUTE ? 0x4u : 0x3u);
    for (u32 w = 0; w < count; ++w) {
        DecodeWrite(writes[w], bindings[(set << 16) | writes[w].dstBinding].elements, &o.keep);
    }
}

void PushDirectBindings(Owned& o, VkPipelineBindPoint point,
                        std::span<const DirectBinding> writes) {
    using VideoCore::Backend::BindingKind;
    const bool is_compute = point == VK_PIPELINE_BIND_POINT_COMPUTE;
    auto& bindings = is_compute ? o.compute_bindings : o.graphics_bindings;
    u8 dirty_mask = is_compute ? 0x4u : 0x0u;
    for (const DirectBinding& db : writes) {
        if (!is_compute && dirty_mask != 0x3u) {
            if (db.key < BindingMap::kFastCount) {
                dirty_mask |= 0x2u;
            } else if (db.key >= BindingMap::kVertexBase &&
                       db.key < BindingMap::kVertexBase + BindingMap::kFastCount) {
                dirty_mask |= 0x1u;
            } else {
                dirty_mask = 0x3u;
            }
        }
        auto& elements = bindings[db.key].elements;
        if (elements.empty()) {
            elements.resize(1);
        }
        Bound& b = elements[0];
        const auto kind = static_cast<BindingKind>(db.kind);
        switch (kind) {
        case BindingKind::StorageBuffer:
        case BindingKind::UniformBuffer: {
            const BufferRef ref = ResolveBuffer(reinterpret_cast<VkBuffer>(db.handle));
            if (__builtin_expect(ref.fallback != nil, 0)) {
                o.keep.push_back(ref.fallback);
            }
            if ((__bridge void*)b.buffer != (__bridge void*)ref.buffer) {
                b.buffer = ref.buffer;
            }
            b.offset = ref.offset + db.offset;
            b.size = db.range == VideoCore::Backend::WholeRange && ref.buffer
                         ? (b.offset < ref.length ? ref.length - b.offset : 0)
                         : db.range;
            if (b.texture) {
                b.texture = nil;
            }
            if (b.sampler) {
                b.sampler = nil;
            }
            break;
        }
        case BindingKind::SampledImage:
        case BindingKind::StorageImage: {
            const VkImageView view = reinterpret_cast<VkImageView>(db.handle);
            NoteSliceView(view, kind == BindingKind::StorageImage
                                    ? "written or read as a storage image"
                                    : "sampled");
            __unsafe_unretained id<MTLTexture> tex = (__bridge id<MTLTexture>)TextureOfView(view);
            if ((__bridge void*)b.texture != (__bridge void*)tex) {
                b.texture = tex;
            }
            if (b.buffer) {
                b.buffer = nil;
            }
            if (b.sampler) {
                b.sampler = nil;
            }
            break;
        }
        case BindingKind::Sampler: {
            __unsafe_unretained id<MTLSamplerState> samp =
                (__bridge id<MTLSamplerState>)SamplerOf(reinterpret_cast<VkSampler>(db.handle));
            if ((__bridge void*)b.sampler != (__bridge void*)samp) {
                b.sampler = samp;
            }
            if (b.buffer) {
                b.buffer = nil;
            }
            if (b.texture) {
                b.texture = nil;
            }
            break;
        }
        case BindingKind::CombinedImageSampler: {
            const VkImageView view = reinterpret_cast<VkImageView>(db.handle);
            NoteSliceView(view, "sampled");
            __unsafe_unretained id<MTLTexture> tex = (__bridge id<MTLTexture>)TextureOfView(view);
            __unsafe_unretained id<MTLSamplerState> samp =
                (__bridge id<MTLSamplerState>)SamplerOf(reinterpret_cast<VkSampler>(db.offset));
            if ((__bridge void*)b.texture != (__bridge void*)tex) {
                b.texture = tex;
            }
            if ((__bridge void*)b.sampler != (__bridge void*)samp) {
                b.sampler = samp;
            }
            if (b.buffer) {
                b.buffer = nil;
            }
            break;
        }
        default:
            b = {};
            Log("a descriptor type the Metal path does not bind yet");
            break;
        }
    }
    o.stage_bindings_dirty |= dirty_mask;
}

namespace {
void DecodeWrite(const VkWriteDescriptorSet& write, BindingElements& elements,
                 std::vector<id<MTLBuffer>>* keep) {
    if (elements.size() < write.dstArrayElement + write.descriptorCount) {
        elements.resize(write.dstArrayElement + write.descriptorCount);
    }
    for (u32 i = 0; i < write.descriptorCount; ++i) {
        Bound& b = elements[write.dstArrayElement + i];
        switch (write.descriptorType) {
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: {
            const VkDescriptorBufferInfo& info = write.pBufferInfo[i];
            const BufferRef ref = ResolveBuffer(info.buffer);
            if (__builtin_expect(ref.fallback != nil && keep != nullptr, 0)) {
                keep->push_back(ref.fallback);
            }
            if ((__bridge void*)b.buffer != (__bridge void*)ref.buffer) {
                b.buffer = ref.buffer;
            }
            b.offset = ref.offset + info.offset;
            b.size = info.range == VK_WHOLE_SIZE && ref.buffer
                         ? (b.offset < ref.length ? ref.length - b.offset : 0)
                         : info.range;
            if (b.texture) {
                b.texture = nil;
            }
            if (b.sampler) {
                b.sampler = nil;
            }
            break;
        }
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
            NoteSliceView(write.pImageInfo[i].imageView,
                          write.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                              ? "written or read as a storage image"
                              : "sampled");
            __unsafe_unretained id<MTLTexture> tex =
                (__bridge id<MTLTexture>)TextureOfView(write.pImageInfo[i].imageView);
            if ((__bridge void*)b.texture != (__bridge void*)tex) {
                b.texture = tex;
            }
            if (b.buffer) {
                b.buffer = nil;
            }
            if (b.sampler) {
                b.sampler = nil;
            }
            break;
        }
        case VK_DESCRIPTOR_TYPE_SAMPLER: {
            __unsafe_unretained id<MTLSamplerState> samp =
                (__bridge id<MTLSamplerState>)SamplerOf(write.pImageInfo[i].sampler);
            if ((__bridge void*)b.sampler != (__bridge void*)samp) {
                b.sampler = samp;
            }
            if (b.buffer) {
                b.buffer = nil;
            }
            if (b.texture) {
                b.texture = nil;
            }
            break;
        }
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
            NoteSliceView(write.pImageInfo[i].imageView, "sampled");
            __unsafe_unretained id<MTLTexture> tex =
                (__bridge id<MTLTexture>)TextureOfView(write.pImageInfo[i].imageView);
            __unsafe_unretained id<MTLSamplerState> samp =
                (__bridge id<MTLSamplerState>)SamplerOf(write.pImageInfo[i].sampler);
            if ((__bridge void*)b.texture != (__bridge void*)tex) {
                b.texture = tex;
            }
            if ((__bridge void*)b.sampler != (__bridge void*)samp) {
                b.sampler = samp;
            }
            if (b.buffer) {
                b.buffer = nil;
            }
            break;
        }
        default:
            b = {};
            Log("a descriptor type the Metal path does not bind yet");
            break;
        }
    }
}
} // namespace

void PushConstants(Owned& o, u32 offset, u32 size, const void* values) {
    if (offset + size <= o.push.size()) {
        if (std::memcmp(o.push.data() + offset, values, size) == 0) {
            return;
        }
        std::memcpy(o.push.data() + offset, values, size);
        o.cache.vs_push_dirty = true;
        o.cache.fs_push_dirty = true;
        o.stage_bindings_dirty |= 0x7u;
    }
}

void BindVertexBuffers(Owned& o, u32 first, u32 count, const VkBuffer* buffers,
                       const VkDeviceSize* offsets, const VkDeviceSize* strides) {
    for (u32 i = 0; i < count && first + i < o.vertex_buffers.size(); ++i) {
        const BufferRef ref = ResolveBuffer(buffers[i]);
        if (__builtin_expect(ref.fallback != nil, 0)) {
            o.keep.push_back(ref.fallback);
        }
        auto& vb = o.vertex_buffers[first + i];
        vb.buffer = ref.buffer;
        vb.offset = ref.offset + offsets[i];
        if (strides) {
            vb.stride = strides[i];
        }
    }
    o.vb_dirty = true;
}

void BindIndexBuffer(Owned& o, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    const BufferRef ref = ResolveBuffer(buffer);
    if (__builtin_expect(ref.fallback != nil, 0)) {
        o.keep.push_back(ref.fallback);
    }
    o.index_buffer = ref.buffer;
    o.index_offset = ref.offset + offset;
    o.index_type = type;
    if (type == VK_INDEX_TYPE_UINT8_EXT) {
        Log("8-bit indices are not widened yet (drawn as 16-bit)");
    }
}

void SetViewports(Owned& o, u32 count, const VkViewport* viewports) {
    if (o.viewports.size() == count &&
        (count == 0 || std::memcmp(o.viewports.data(), viewports, sizeof(VkViewport) * count) == 0)) {
        return;
    }
    o.viewports.assign(viewports, viewports + count);
    o.viewports_dirty = true;
}

void SetScissors(Owned& o, u32 count, const VkRect2D* scissors) {
    if (o.scissors.size() == count &&
        (count == 0 || std::memcmp(o.scissors.data(), scissors, sizeof(VkRect2D) * count) == 0)) {
        return;
    }
    o.scissors.assign(scissors, scissors + count);
    o.scissors_dirty = true;
}

namespace {
DrawSnap Snap(const Owned& o) {
    DrawSnap s;
    s.graphics = o.graphics;
    s.push = o.push;
    s.bindings = o.graphics_bindings;
    s.viewports = o.viewports;
    s.scissors = o.scissors;
    s.cull_mode = o.cull_mode;
    s.front_face = o.front_face;
    s.depth_test = o.depth_test;
    s.depth_write = o.depth_write;
    s.stencil_test = o.stencil_test;
    s.depth_bias_enable = o.depth_bias_enable;
    s.rasterizer_discard = o.rasterizer_discard;
    s.depth_compare = o.depth_compare;
    s.front = o.front;
    s.back = o.back;
    std::copy_n(o.depth_bias, 3, s.depth_bias);
    std::copy_n(o.blend_constants, 4, s.blend_constants);
    return s;
}

void Apply(Owned& o, DrawSnap&& s) {
    o.graphics = s.graphics;
    o.last_graphics_handle = VK_NULL_HANDLE;
    o.push = s.push;
    o.cache.vs_push_dirty = true;
    o.cache.fs_push_dirty = true;
    o.stage_bindings_dirty |= 0x3u;
    o.ds_dirty = true;
    o.vb_dirty = true;
    o.graphics_bindings = std::move(s.bindings);
    o.viewports = std::move(s.viewports);
    o.scissors = std::move(s.scissors);
    o.viewports_dirty = true;
    o.scissors_dirty = true;
    o.last_scissor_empty = false;
    o.cull_mode = s.cull_mode;
    o.front_face = s.front_face;
    o.depth_test = s.depth_test;
    o.depth_write = s.depth_write;
    o.stencil_test = s.stencil_test;
    o.depth_bias_enable = s.depth_bias_enable;
    o.rasterizer_discard = s.rasterizer_discard;
    o.depth_compare = s.depth_compare;
    o.front = s.front;
    o.back = s.back;
    std::copy_n(s.depth_bias, 3, o.depth_bias);
    std::copy_n(s.blend_constants, 4, o.blend_constants);
}

/// Bump allocation from the command buffer's scratch buffer (16-byte aligned).
std::pair<id<MTLBuffer>, u64> Scratch(Owned& o, u64 size) {
    constexpr u64 kChunk = 8ull << 20;
    size = (size + 15) & ~u64(15);
    if (!o.scratch || o.scratch_used + size > o.scratch.length) {
        // Reused across frames: fresh GPU memory is mapped on first use (a stall).
        o.scratch = nil;
        if (size <= kChunk) {
            std::scoped_lock lock{scratch_pool_mutex};
            if (!scratch_pool.empty()) {
                o.scratch = scratch_pool.back();
                scratch_pool.pop_back();
            }
        }
        if (!o.scratch) {
            o.scratch = [device newBufferWithLength:std::max(kChunk, size)
                                            options:MTLResourceStorageModePrivate];
        }
        o.scratch_used_buffers.push_back(o.scratch);
        o.scratch_used = 0;
    }
    const u64 at = o.scratch_used;
    o.scratch_used += size;
    return {o.scratch, at};
}

/// Diagnostic counters for tessellation runs & instanced draws (BB_TESS_DIAG=1).
struct TessDiag {
    std::atomic<u64> logical{}, expanded{}, instanced{}, max_inst{};
    std::atomic<u64> splits{}, compute_opens{}, runs{}, flushes{}, flushed_patches{};
    std::atomic<u64> after_tess{}, non_tess_draws{}, hoisted_draws{}, hoisted_instances{};
    std::atomic<u64> inst_2_4{}, inst_5_16{}, inst_17_plus{};
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    std::mutex mu;
};
TessDiag tess_diag;

bool SkipTessInstances() {
    static const bool skip = [] {
        const char* env = std::getenv("BB_TESS_INSTANCES");
        return env && env[0] == '0';
    }();
    return skip;
}

/// Side metadata for batched instanced entries in o.pending (parallel to o.pending; keeps
/// PendingPatch unchanged).
struct PendingBatchMeta {
    u64 plan_stride{};
    u32 instance_count{1};
};
std::mutex pending_batch_mu;
std::unordered_map<Owned*, std::vector<PendingBatchMeta>> pending_batch_meta;

constexpr u64 kMaxTessBatchBytes = 8ull << 20;

void MaybeReportTessDiag() {
    static const bool on = [] {
        const char* env = std::getenv("BB_TESS_DIAG");
        return env && env[0] == '1';
    }();
    if (!on) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - tess_diag.since < std::chrono::seconds(5)) {
        return;
    }
    std::unique_lock lk{tess_diag.mu, std::try_to_lock};
    if (!lk || now - tess_diag.since < std::chrono::seconds(5)) {
        return;
    }
    const double s = std::chrono::duration<double>(now - tess_diag.since).count();
    tess_diag.since = now;
    std::printf("[TessDiag] /s: logical %.1f, expanded %.1f, instanced %.1f (2-4:%.1f 5-16:%.1f "
                "17+:%.1f max %llu), hoisted %.1f (inst %.1f), after_tess %.1f, runs %.1f, "
                "splits %.1f, comp_opens %.1f, flushes %.1f (patches %.1f), non_tess %.1f\n",
                tess_diag.logical.exchange(0) / s, tess_diag.expanded.exchange(0) / s,
                tess_diag.instanced.exchange(0) / s, tess_diag.inst_2_4.exchange(0) / s,
                tess_diag.inst_5_16.exchange(0) / s, tess_diag.inst_17_plus.exchange(0) / s,
                (unsigned long long)tess_diag.max_inst.exchange(0),
                tess_diag.hoisted_draws.exchange(0) / s,
                tess_diag.hoisted_instances.exchange(0) / s,
                tess_diag.after_tess.exchange(0) / s, tess_diag.runs.exchange(0) / s,
                tess_diag.splits.exchange(0) / s, tess_diag.compute_opens.exchange(0) / s,
                tess_diag.flushes.exchange(0) / s, tess_diag.flushed_patches.exchange(0) / s,
                tess_diag.non_tess_draws.exchange(0) / s);
}

void RecordTessMaxInst(u64 v) {
    u64 cur = tess_diag.max_inst.load(std::memory_order_relaxed);
    while (v > cur && !tess_diag.max_inst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

void RecordTessLogicalStats(u32 instance_count) {
    ++tess_diag.logical;
    tess_diag.expanded += instance_count;
    RecordTessMaxInst(instance_count);
    if (instance_count > 1) {
        ++tess_diag.instanced;
        if (instance_count <= 4) ++tess_diag.inst_2_4;
        else if (instance_count <= 16) ++tess_diag.inst_5_16;
        else ++tess_diag.inst_17_plus;
    }
}

thread_local bool g_suppress_hoist_flush = false;

/// Shared setup and batched compute encoding for tessellated draws (both hoisted and fallback).
/// Returns 0=ok, 1=skipped, 2=fallback/invalid.
template <typename EmitSlice>
int EncodeTessBatches(Owned& o, u32 count, u32 instance_count, u32 first, s32 vertex_offset,
                      u32 first_instance, bool indexed, u32 first_index, bool hoisting,
                      EmitSlice&& emit_slice) {
    const auto* entry = o.graphics.get();
    if (!entry || !entry->tess) {
        return 2;
    }
    const Metal::TessellationPipeline& tess = *entry->tess;
    const u32 patches = tess.input_control_points ? count / tess.input_control_points : 0;
    if (!patches || !instance_count) {
        return 1;
    }
    if (instance_count > 1 && SkipTessInstances()) {
        ++stats.skipped_tess;
        Log("instanced tessellated draws are not encoded (skipped)");
        return 1;
    }
    if (!o.pass) {
        Log("a tessellated draw outside a render pass (skipped)");
        return 1;
    }
    Metal::Tessellation::DrawParams params;
    params.num_vertices = patches * tess.input_control_points;
    params.first_vertex = indexed ? u32(vertex_offset) : first;
    params.first_instance = first_instance;
    if (indexed) {
        if (!o.index_buffer || o.index_type == VK_INDEX_TYPE_UINT8_EXT) {
            Log("a tessellated indexed draw without usable indices (skipped)");
            return 1;
        }
        const u32 size = IndexSize(o.index_type);
        params.index_type = size == 4 ? 2 : 1;
        params.index_buffer = (__bridge void*)o.index_buffer;
        params.index_offset = o.index_offset + u64(first_index) * size;
    }
    std::array<Metal::Tessellation::VertexBinding, 32> bindings;
    const u32 num_bindings = std::min<u32>(tess.num_vertex_slots, bindings.size());
    for (u32 j = 0; j < num_bindings; ++j) {
        const auto& slot = tess.vertex_slots[j];
        const auto& vb = slot.location < o.vertex_buffers.size() ? o.vertex_buffers[slot.location]
                                                                 : Owned::VertexBuffer{};
        bindings[j] = {(__bridge void*)(vb.buffer ? vb.buffer : null_buffer),
                       vb.buffer ? vb.offset : 0, slot.constant || !vb.stride ? 16 : vb.stride,
                       slot.slot};
    }
    if (o.render) {
        ++tess_diag.splits;
    }
    if (!o.compute) {
        ++tess_diag.compute_opens;
    }
    id<MTLComputeCommandEncoder> enc = nil;
    {
        struct SuppressGuard {
            bool prev;
            ~SuppressGuard() { g_suppress_hoist_flush = prev; }
        } guard{g_suppress_hoist_flush};
        if (hoisting) {
            g_suppress_hoist_flush = true;
        }
        enc = ComputeEncoder(o);
    }
    const auto plan = Metal::Tessellation::PlanScratch(tess, patches);
    const auto bind = [&](const Metal::CompiledShader& shader) {
        o.compute_cache = {};
        o.stage_bindings_dirty |= 0x4u;
        BindStage(o, Stage::Compute, &shader, o.graphics_bindings);
    };
    const u32 max_per_batch =
        std::max<u32>(1, u32(kMaxTessBatchBytes / std::max<u64>(1, plan.total)));
    for (u32 done = 0; done < instance_count;) {
        const u32 batch_inst = std::min(instance_count - done, max_per_batch);
        const auto [scratch, scratch_offset] = Scratch(o, u64(batch_inst) * plan.total);
        Metal::Tessellation::DrawParams batch_params = params;
        batch_params.first_instance = first_instance + done;
        Metal::Tessellation::EncodeKernelsBatched(
            (__bridge void*)enc, tess, batch_params, batch_inst,
            std::span{bindings.data(), num_bindings}, (__bridge void*)scratch, scratch_offset, plan,
            bind, bind);
        emit_slice(scratch, scratch_offset + plan.control_offset,
                   scratch_offset + plan.patch_offset, scratch_offset + plan.factor_offset,
                   plan.total, plan.patches, tess.output_control_points, first_instance + done,
                   batch_inst);
        done += batch_inst;
    }
    o.compute_cache = {};
    o.stage_bindings_dirty |= 0x4u;
    return 0;
}

} // namespace
namespace {

/// A tessellated draw (as Huax-1839's RecordTessellationDraw): the vertex and control shaders as
/// compute kernels writing scratch memory, then the patch draw in the reopened render pass.
/// Instanced draws (instance_count > 1, adapted from Wooloomooloo2/bloodborne_mac_port 4565225,
/// GPL-2.0) batch into one compute encoder/PSO/bind sequence per scratch chunk and one
/// Snap/Apply/PrepareDraw in FlushPending; BB_TESS_INSTANCES=0 skips them.
void TessellatedDraw(Owned& o, u32 count, u32 instance_count, u32 first, s32 vertex_offset,
                     u32 first_instance, bool indexed, u32 first_index) {
    if (o.last_draw_tess) {
        ++stats.tess_after_tess;
        ++tess_diag.after_tess;
    } else {
        ++tess_diag.runs;
    }
    NoteTessPassShape(o);
    std::vector<PendingBatchMeta>* metas = nullptr;
    const int rc = EncodeTessBatches(
        o, count, instance_count, first, vertex_offset, first_instance, indexed, first_index, false,
        [&](id<MTLBuffer> scratch, u64 control_off, u64 patch_off, u64 factor_off, u64 stride,
            u32 patches, u32 out_cp, u32 batch_first_inst, u32 batch_inst) {
            if (!metas) {
                std::scoped_lock lk{pending_batch_mu};
                metas = &pending_batch_meta[&o];
                metas->resize(o.pending.size());
            }
            PendingPatch pending;
            pending.snap = Snap(o);
            pending.scratch = scratch;
            pending.control_offset = control_off;
            pending.patch_offset = patch_off;
            pending.factor_offset = factor_off;
            pending.patches = patches;
            pending.output_control_points = out_cp;
            pending.instance = batch_first_inst;
            o.pending.push_back(std::move(pending));
            metas->push_back({stride, batch_inst});
            stats.tess_draws += batch_inst;
            stats.draws += batch_inst;
        });
    if (rc == 0) {
        o.last_draw_tess = true;
    }
    MaybeReportTessDiag();
}
/// A geometry-shader draw (as Huax-1839's RecordGeometryDraw): per chunk of primitives the
/// export shader and the geometry shader as compute kernels writing vertex records and strip
/// indices, then the strip draws (pass-through vertex function) in the reopened render pass.
void GeometryDraw(Owned& o, u32 count, u32 instance_count, u32 first, s32 vertex_offset,
                  u32 first_instance, bool indexed, u32 first_index) {
    const Metal::GeometryPipeline& geo = *o.graphics->geometry;
    const u32 prims = geo.info.input_vertices ? count / geo.info.input_vertices : 0;
    if (!prims || !instance_count) {
        return;
    }
    if (instance_count > 1) {
        Log("instanced geometry-shader draws draw instance 0 only");
    }
    if (!o.pass) {
        Log("a geometry-shader draw outside a render pass (skipped)");
        return;
    }
    Metal::Tessellation::DrawParams params;
    params.num_vertices = prims * geo.info.input_vertices;
    params.first_vertex = indexed ? u32(vertex_offset) : first;
    params.first_instance = first_instance;
    u64 index_size = 0;
    if (indexed) {
        if (!o.index_buffer || o.index_type == VK_INDEX_TYPE_UINT8_EXT) {
            Log("a geometry-shader indexed draw without usable indices (skipped)");
            return;
        }
        index_size = IndexSize(o.index_type);
        params.index_type = index_size == 4 ? 2 : 1;
        params.index_buffer = (__bridge void*)o.index_buffer;
        params.index_offset = o.index_offset + u64(first_index) * index_size;
    }
    std::array<Metal::Tessellation::VertexBinding, 32> bindings;
    const u32 num_bindings = std::min<u32>(geo.num_vertex_slots, bindings.size());
    for (u32 j = 0; j < num_bindings; ++j) {
        const auto& slot = geo.vertex_slots[j];
        const auto& vb = slot.location < o.vertex_buffers.size() ? o.vertex_buffers[slot.location]
                                                                 : Owned::VertexBuffer{};
        bindings[j] = {(__bridge void*)(vb.buffer ? vb.buffer : null_buffer),
                       vb.buffer ? vb.offset : 0, slot.constant || !vb.stride ? 16 : vb.stride,
                       slot.slot};
    }
    id<MTLComputeCommandEncoder> enc = ComputeEncoder(o);
    const auto bind = [&](const Metal::CompiledShader& shader) {
        o.compute_cache = {};
        o.stage_bindings_dirty |= 0x4u;
        BindStage(o, Stage::Compute, &shader, o.graphics_bindings);
    };
    struct Chunk {
        Metal::Geometry::Plan plan;
        id<MTLBuffer> buffer;
        u64 offset;
    };
    std::vector<Chunk> chunks;
    const u32 chunk_prims = Metal::Geometry::MaxPrimitivesPerChunk(geo);
    for (u32 at = 0; at < prims; at += chunk_prims) {
        const u32 n = std::min(chunk_prims, prims - at);
        Chunk chunk;
        chunk.plan = Metal::Geometry::PlanScratch(geo, n);
        std::tie(chunk.buffer, chunk.offset) = Scratch(o, chunk.plan.total);
        Metal::Tessellation::DrawParams draw = params;
        draw.num_vertices = n * geo.info.input_vertices;
        const u64 first_vertex = u64(at) * geo.info.input_vertices;
        if (indexed) {
            draw.index_offset = params.index_offset + first_vertex * index_size;
        } else {
            draw.first_vertex = params.first_vertex + u32(first_vertex);
        }
        Metal::Geometry::EncodeKernels((__bridge void*)enc, geo, draw, at,
                                       std::span{bindings.data(), num_bindings},
                                       (__bridge void*)chunk.buffer, chunk.offset, chunk.plan,
                                       bind, bind);
        o.compute_cache = {};
        o.stage_bindings_dirty |= 0x4u;
        chunks.push_back(chunk);
    }
    if (!PrepareDraw(o)) {
        return;
    }
    for (const Chunk& chunk : chunks) {
        // The pass-through function reads the records at its buffer 0.
        SetBuffer(o, Stage::Vertex, chunk.buffer, chunk.offset + chunk.plan.record_offset, 0);
        [o.render drawIndexedPrimitives:MTLPrimitiveType(geo.render->primitive_type)
                             indexCount:u64(chunk.plan.prims) * geo.info.IndexSlots()
                              indexType:MTLIndexTypeUInt32
                            indexBuffer:chunk.buffer
                      indexBufferOffset:chunk.offset + chunk.plan.index_offset
                          instanceCount:1
                             baseVertex:0
                           baseInstance:0];
    }
    ++stats.draws;
    ++o.chunk_draws;
}
} // namespace

void ReleaseOwnedState(Owned& o) {
    {
        std::scoped_lock lk{pending_batch_mu};
        pending_batch_meta.erase(&o);
    }
    ReleaseOwnedDefer(o);
}

HoistResult EncodeTessForHoist(Owned& o, u32 count, u32 instance_count, u32 first,
                               s32 vertex_offset, u32 first_instance, bool indexed, u32 first_index,
                               std::vector<HoistedTessSlice>& out_slices) {
    if (!o.pass || o.render || o.blit) {
        return HoistResult::Fallback;
    }
    if (o.last_draw_tess) {
        ++stats.tess_after_tess;
        ++tess_diag.after_tess;
    } else {
        ++tess_diag.runs;
    }
    RecordTessLogicalStats(instance_count);
    const size_t before = out_slices.size();
    const int rc = EncodeTessBatches(
        o, count, instance_count, first, vertex_offset, first_instance, indexed, first_index, true,
        [&](id<MTLBuffer> scratch, u64 control_off, u64 patch_off, u64 factor_off, u64 stride,
            u32 patches, u32 out_cp, u32 batch_first_inst, u32 batch_inst) {
            out_slices.push_back({scratch, control_off, patch_off, factor_off, stride, patches,
                                  out_cp, batch_first_inst, batch_inst});
            stats.tess_draws += batch_inst;
            stats.draws += batch_inst;
            tess_diag.hoisted_instances += batch_inst;
        });
    if (rc == 0) {
        ++tess_diag.hoisted_draws;
        o.last_draw_tess = true;
        MaybeReportTessDiag();
        return HoistResult::Hoisted;
    }
    out_slices.resize(before);
    MaybeReportTessDiag();
    return rc == 1 ? HoistResult::Skipped : HoistResult::Fallback;
}

void EmitHoistedTessSlices(Owned& o, const std::vector<HoistedTessSlice>& slices) {
    if (!PrepareDraw(o)) {
        return;
    }
    for (const HoistedTessSlice& s : slices) {
        for (u32 i = 0; i < s.instance_count; ++i) {
            const u64 delta = u64(i) * s.plan_stride;
            [o.render setTessellationFactorBuffer:s.scratch
                                           offset:s.factor_offset + delta
                                   instanceStride:0];
            SetBuffer(o, Stage::Vertex, s.scratch, s.control_offset + delta,
                      Metal::kTessInputBuffer);
            SetBuffer(o, Stage::Vertex, s.scratch, s.patch_offset + delta,
                      Metal::kTessPatchBuffer);
            SetBuffer(o, Stage::Vertex, s.scratch, s.factor_offset + delta,
                      Metal::kTessFactorBuffer);
            [o.render drawPatches:s.output_control_points
                       patchStart:0
                       patchCount:s.patches
                 patchIndexBuffer:nil
           patchIndexBufferOffset:0
                    instanceCount:1
                     baseInstance:s.first_instance + i];
        }
    }
    ++o.chunk_draws;
    o.last_draw_tess = true;
}

void FlushPending(Owned& o) {
    if (!g_suppress_hoist_flush) {
        FlushHoistedPass(o);
    }
    if (o.pending.empty()) {
        return;
    }
    std::vector<PendingBatchMeta> metas;
    {
        std::scoped_lock lk{pending_batch_mu};
        if (auto it = pending_batch_meta.find(&o); it != pending_batch_meta.end()) {
            metas = std::move(it->second);
            pending_batch_meta.erase(it);
        }
    }
    ++tess_diag.flushes;
    std::vector<PendingPatch> pending = std::move(o.pending);
    o.pending.clear();
    DrawSnap current = Snap(o);
    for (size_t idx = 0; idx < pending.size(); ++idx) {
        PendingPatch& p = pending[idx];
        const PendingBatchMeta meta =
            idx < metas.size() ? metas[idx] : PendingBatchMeta{0, 1};
        Apply(o, std::move(p.snap));
        if (!PrepareDraw(o)) {
            continue;
        }
        for (u32 i = 0; i < meta.instance_count; ++i) {
            const u64 delta = u64(i) * meta.plan_stride;
            [o.render setTessellationFactorBuffer:p.scratch
                                           offset:p.factor_offset + delta
                                   instanceStride:0];
            SetBuffer(o, Stage::Vertex, p.scratch, p.control_offset + delta,
                      Metal::kTessInputBuffer);
            SetBuffer(o, Stage::Vertex, p.scratch, p.patch_offset + delta,
                      Metal::kTessPatchBuffer);
            SetBuffer(o, Stage::Vertex, p.scratch, p.factor_offset + delta,
                      Metal::kTessFactorBuffer);
            [o.render drawPatches:p.output_control_points
                       patchStart:0
                       patchCount:p.patches
                 patchIndexBuffer:nil
           patchIndexBufferOffset:0
                    instanceCount:1
                     baseInstance:p.instance + i];
        }
        tess_diag.flushed_patches += meta.instance_count;
    }
    Apply(o, std::move(current));
}

void Draw(Owned& o, u32 vertex_count, u32 instance_count, u32 first_vertex, u32 first_instance) {
    if (!(o.graphics && o.graphics->tess)) {
        o.last_draw_tess = false;
        FlushPending(o);
    }
    if (o.graphics && o.graphics->geometry) {
        GeometryDraw(o, vertex_count, instance_count, first_vertex, 0, first_instance, false, 0);
        return;
    }
    if (o.graphics && o.graphics->tess) {
        RecordTessLogicalStats(instance_count);
        TessellatedDraw(o, vertex_count, instance_count, first_vertex, 0, first_instance, false, 0);
        return;
    }
    if (!PrepareDraw(o)) {
        return;
    }
    u32 start = first_vertex, count = vertex_count;
    if (o.graphics->rect_list) {
        // Two triangles (6 vertices) per rectangle of 3 (mtl_spirv_rectlist.h).
        start = first_vertex / 3 * 6;
        count = vertex_count / 3 * 6;
    }
    [o.render drawPrimitives:PrimitiveOf(o)
                 vertexStart:start
                 vertexCount:count
               instanceCount:instance_count
                baseInstance:first_instance];
    ++stats.draws;
    ++o.chunk_draws;
    ++tess_diag.non_tess_draws;
}

void DrawIndexed(Owned& o, u32 index_count, u32 instance_count, u32 first_index,
                 s32 vertex_offset, u32 first_instance) {
    if (!(o.graphics && o.graphics->tess)) {
        o.last_draw_tess = false;
        FlushPending(o);
    }
    if (o.graphics && o.graphics->geometry) {
        GeometryDraw(o, index_count, instance_count, 0, vertex_offset, first_instance, true,
                     first_index);
        return;
    }
    if (o.graphics && o.graphics->tess) {
        RecordTessLogicalStats(instance_count);
        TessellatedDraw(o, index_count, instance_count, 0, vertex_offset, first_instance, true,
                        first_index);
        return;
    }
    if (!PrepareDraw(o)) {
        return;
    }
    if (o.graphics->rect_list) {
        Log("indexed rect list draws are not encoded (skipped)");
        return;
    }
    if (!o.index_buffer) {
        Log("an indexed draw without an index buffer (skipped)");
        return;
    }
    const u32 size = IndexSize(o.index_type);
    [o.render drawIndexedPrimitives:PrimitiveOf(o)
                         indexCount:index_count
                          indexType:size == 4 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                        indexBuffer:o.index_buffer
                  indexBufferOffset:o.index_offset + u64(first_index) * size
                      instanceCount:instance_count
                         baseVertex:vertex_offset
                       baseInstance:first_instance];
    ++stats.draws;
    ++o.chunk_draws;
    ++tess_diag.non_tess_draws;
}

void DrawIndirect(Owned& o, VkBuffer buffer, VkDeviceSize offset, u32 count, u32 stride,
                  bool indexed) {
    if (!PrepareDraw(o)) {
        return;
    }
    if (o.graphics->rect_list) {
        Log("indirect rect list draws are not encoded (skipped)");
        return;
    }
    const BufferRef ref = ResolveBuffer(buffer);
    if (!ref.buffer) {
        return;
    }
    for (u32 i = 0; i < count; ++i) {
        const u64 at = ref.offset + offset + u64(i) * stride;
        if (indexed) {
            const u32 size = IndexSize(o.index_type);
            [o.render drawIndexedPrimitives:PrimitiveOf(o)
                                  indexType:size == 4 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                indexBuffer:o.index_buffer
                          indexBufferOffset:o.index_offset
                             indirectBuffer:ref.buffer
                       indirectBufferOffset:at];
        } else {
            [o.render drawPrimitives:PrimitiveOf(o) indirectBuffer:ref.buffer indirectBufferOffset:at];
        }
        ++stats.draws;
    }
}

void Dispatch(Owned& o, u32 x, u32 y, u32 z) {
    const Metal::ComputePipeline* p = o.compute_pipeline;
    if (!p) {
        ++stats.skipped_no_pipeline;
        return;
    }
    id<MTLComputeCommandEncoder> enc = ComputeEncoder(o);
    if (o.compute_cache.pipeline != p->state) {
        o.compute_cache.pipeline = p->state;
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)p->state];
    }
    if (o.stage_bindings_dirty & 0x4u) {
        BindStage(o, Stage::Compute, p->shader, o.compute_bindings);
        o.stage_bindings_dirty &= ~0x4u;
    }
    [enc dispatchThreadgroups:MTLSizeMake(x, y, z)
        threadsPerThreadgroup:MTLSizeMake(p->threads_per_group[0], p->threads_per_group[1],
                                          p->threads_per_group[2])];
    ++stats.dispatches;
}

void DispatchIndirect(Owned& o, VkBuffer buffer, VkDeviceSize offset) {
    const Metal::ComputePipeline* p = o.compute_pipeline;
    const BufferRef ref = ResolveBuffer(buffer);
    if (!p || !ref.buffer) {
        ++stats.skipped_no_pipeline;
        return;
    }
    id<MTLComputeCommandEncoder> enc = ComputeEncoder(o);
    if (o.compute_cache.pipeline != p->state) {
        o.compute_cache.pipeline = p->state;
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)p->state];
    }
    if (o.stage_bindings_dirty & 0x4u) {
        BindStage(o, Stage::Compute, p->shader, o.compute_bindings);
        o.stage_bindings_dirty &= ~0x4u;
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:ref.buffer
                           indirectBufferOffset:ref.offset + offset
                          threadsPerThreadgroup:MTLSizeMake(p->threads_per_group[0],
                                                            p->threads_per_group[1],
                                                            p->threads_per_group[2])];
    ++stats.dispatches;
}

// With BB_COPIES_AS_COMPUTE enabled, a small buffer copy, fill or label write
// (all regions <= BB_COPY_COMPUTE_MAX bytes, default 64 KiB) recorded while a compute encoder is
// open runs as one vectorised compute dispatch in it (serial, so ordered with the dispatches
// around it) instead of ending it for a blit encoder: each compute -> blit -> compute switch
// left the GPU idle between encoders. 16 or 4 bytes per thread when aligned, else bytes;
// overlapping regions and pending tessellation draws keep the blit. Resets o.compute_cache before
// binding so subsequent dispatches do not reuse stale cached state.
static bool BufferAsCompute(Owned& o, __unsafe_unretained id<MTLBuffer> src, u64 src_base,
                            __unsafe_unretained id<MTLBuffer> dst, u64 dst_base, u32 count,
                            const VkBufferCopy* regions, u8 fill) {
    static const bool on = [] {
        const char* env = std::getenv("BB_COPIES_AS_COMPUTE");
        return !(env && env[0] == '0');
    }();
    if (!on || !o.compute || o.render || !o.pending.empty() || !count) return false;
    static const u64 env_limit = []() -> u64 {
        const char* e = std::getenv("BB_COPY_COMPUTE_MAX");
        return e ? std::min<u64>(std::strtoull(e, nullptr, 0), 1ull << 30) : 65536;
    }();
    const u64 limit = env_limit;
    u64 total = 0;
    for (u32 i = 0; i < count; ++i) {
        if (regions[i].size > limit - total) return false;
        total += regions[i].size;
    }
    if (!total) return false;
    // A single dispatch cannot preserve cross-region read/write or write/write dependencies.
    // Checked by sorting, not pairwise: a copy-shader call can carry thousands of small regions,
    // and comparing every pair of them on the recording thread stalled frames (costly). Very long lists stay blits.
    if (count > 1024) return false;
    using Span = std::pair<u64, u64>; // [start, end)
    std::vector<Span> writes, reads;
    writes.reserve(count);
    for (u32 i = 0; i < count; ++i) {
        const u64 d = dst_base + regions[i].dstOffset;
        writes.push_back({d, d + regions[i].size});
        if (src == dst) {
            const u64 r = src_base + regions[i].srcOffset;
            reads.push_back({r, r + regions[i].size});
        }
    }
    std::sort(writes.begin(), writes.end());
    for (size_t i = 1; i < writes.size(); ++i) {
        if (writes[i].first < writes[i - 1].second) return false; // two writes overlap
    }
    if (src == dst) {
        // Any read overlapping any write (the writes are sorted and disjoint now).
        for (const Span& r : reads) {
            auto it = std::upper_bound(writes.begin(), writes.end(), Span{r.first, ~0ull});
            if (it != writes.begin() && std::prev(it)->second > r.first) return false;
            if (it != writes.end() && it->first < r.second) return false;
        }
    }
    struct Region { u64 src, dst; u32 end, width; };
    static_assert(sizeof(Region) == 24);
    std::vector<Region> rows;
    u32 threads = 0;
    for (u32 i = 0; i < count; ++i) {
        const auto& r = regions[i];
        const u64 a = src_base + r.srcOffset, b = dst_base + r.dstOffset;
        const u64 alignment = (src ? a : 0) | b | r.size;
        const u32 width = !(alignment & 15) ? 16 : !(alignment & 3) ? 4 : 1;
        threads += r.size / width;
        rows.push_back({a, b, threads, width});
    }
    static id<MTLComputePipelineState> pipeline;
    static std::once_flag once;
    std::call_once(once, [] {
        NSString* source = @R"msl(
#include <metal_stdlib>
using namespace metal;
struct Region { ulong src, dst; uint end, width; };
struct Args { uint count, fill, copying; };
kernel void buffer_vectors(device const uchar* src [[buffer(0)]],
                           device uchar* dst [[buffer(1)]],
                           constant Region* rows [[buffer(2)]],
                           constant Args& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint lo = 0, hi = a.count;
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2;
        if (i < rows[mid].end) hi = mid; else lo = mid + 1;
    }
    if (lo == a.count) return;
    Region row = rows[lo];
    uint start = lo ? rows[lo - 1].end : 0;
    ulong off = ulong(i - start) * row.width;
    uint pattern = a.fill * 0x01010101u;
    if (row.width == 16)
        *((device uint4*)(dst + row.dst + off)) = a.copying ?
            *((device const uint4*)(src + row.src + off)) : uint4(pattern);
    else if (row.width == 4)
        *((device uint*)(dst + row.dst + off)) = a.copying ?
            *((device const uint*)(src + row.src + off)) : pattern;
    else dst[row.dst + off] = a.copying ? src[row.src + off] : uchar(a.fill);
}
)msl";
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"buffer_vectors"];
        if (function) pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) std::printf("Metal buffer kernel: %s\n", error.localizedDescription.UTF8String);
    });
    if (!pipeline) return false;
    o.compute_cache = {};
    o.stage_bindings_dirty |= 0x4u;
    if (src) [o.compute useResource:src usage:MTLResourceUsageRead];
    [o.compute useResource:dst usage:src == dst ? MTLResourceUsageRead | MTLResourceUsageWrite
                                               : MTLResourceUsageWrite];
    [o.compute setComputePipelineState:pipeline];
    [o.compute setBuffer:src ? src : dst offset:0 atIndex:0];
    [o.compute setBuffer:dst offset:0 atIndex:1];
    const size_t bytes = rows.size() * sizeof(Region);
    if (bytes <= 4096) {
        [o.compute setBytes:rows.data() length:bytes atIndex:2];
    } else {
        id<MTLBuffer> table = [device newBufferWithBytes:rows.data() length:bytes
                                               options:MTLResourceStorageModeShared];
        if (!table) return false;
        o.keep.push_back(table);
        [o.compute useResource:table usage:MTLResourceUsageRead];
        [o.compute setBuffer:table offset:0 atIndex:2];
    }
    struct { u32 count, fill, copying; } args{count, fill, src != nil};
    [o.compute setBytes:&args length:sizeof(args) atIndex:3];
    [o.compute dispatchThreads:MTLSizeMake(threads, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup), 1, 1)];
    return true;
}

void CopyBuffer(Owned& o, VkBuffer src, VkBuffer dst, u32 count, const VkBufferCopy* regions) {
    FlushPendingUpdates(o);
    const BufferRef s = ResolveBuffer(src), d = ResolveBuffer(dst);
    if (!s.buffer || !d.buffer) {
        return;
    }
    if (__builtin_expect(s.fallback != nil, 0)) {
        o.keep.push_back(s.fallback);
    }
    if (__builtin_expect(d.fallback != nil, 0)) {
        o.keep.push_back(d.fallback);
    }
    if (BufferAsCompute(o, s.buffer, s.offset, d.buffer, d.offset, count, regions, 0)) return;
    id<MTLBlitCommandEncoder> blit = BlitEncoder(o);
    for (u32 i = 0; i < count; ++i) {
        [blit copyFromBuffer:s.buffer
                 sourceOffset:s.offset + regions[i].srcOffset
                     toBuffer:d.buffer
            destinationOffset:d.offset + regions[i].dstOffset
                         size:regions[i].size];
    }
}

// Always runs (independent of BB_COPIES_AS_COMPUTE) for non-byte-repeating 32-bit fills such as
// HTILE fast clears, where MTLBlitCommandEncoder fillBuffer:value: would truncate to one byte.
static bool FillBufferU32(Owned& o, __unsafe_unretained id<MTLBuffer> dst, u64 base, u64 length,
                          u32 value) {
    if ((base & 3u) != 0 || (length & 3u) != 0) {
        return false;
    }
    if (length == 0) {
        return true;
    }
    struct FillU32Args {
        u64 byte_offset;
        u32 count;
        u32 value;
        u32 vec4;
        u32 pad;
    };
    static_assert(sizeof(FillU32Args) == 24);
    static id<MTLComputePipelineState> pipeline;
    static std::once_flag once;
    std::call_once(once, [] {
        NSString* source = @R"msl(
#include <metal_stdlib>
using namespace metal;
struct Args { ulong byte_offset; uint count; uint value; uint vec4; uint pad; };
kernel void fill_u32(device uchar* dst [[buffer(0)]],
                     constant Args& a [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    if (a.vec4) {
        *((device uint4*)(dst + a.byte_offset + ulong(i) * 16ul)) = uint4(a.value);
    } else {
        *((device uint*)(dst + a.byte_offset + ulong(i) * 4ul)) = a.value;
    }
}
)msl";
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"fill_u32"];
        if (function) {
            pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        }
        if (!pipeline) {
            std::printf("Metal fill_u32 kernel: %s\n", error.localizedDescription.UTF8String);
        }
    });
    if (!pipeline) {
        return false;
    }
    if (!o.pending.empty()) {
        EndEncoders(o);
    }
    id<MTLComputeCommandEncoder> enc = ComputeEncoder(o);
    if (!enc) {
        return false;
    }
    o.compute_cache = {};
    o.stage_bindings_dirty |= 0x4u;
    [enc useResource:dst usage:MTLResourceUsageWrite];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:dst offset:0 atIndex:0];
    const bool vec4 = ((base | length) & 15u) == 0;
    const u64 elem_size = vec4 ? 16u : 4u;
    const NSUInteger tg = std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup);
    u64 remaining = length / elem_size;
    u64 cur_offset = base;
    while (remaining > 0) {
        const u32 chunk = static_cast<u32>(std::min<u64>(remaining, u64{1} << 30));
        const FillU32Args args{cur_offset, chunk, value, vec4 ? 1u : 0u, 0u};
        [enc setBytes:&args length:sizeof(args) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        cur_offset += u64{chunk} * elem_size;
        remaining -= chunk;
    }
    return true;
}

void FillBuffer(Owned& o, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, u32 data) {
    FlushPendingUpdates(o);
    const BufferRef d = ResolveBuffer(dst);
    if (!d.buffer) {
        return;
    }
    if (__builtin_expect(d.fallback != nil, 0)) {
        o.keep.push_back(d.fallback);
    }
    const u64 base = d.offset + offset;
    if (base >= d.buffer.length) {
        return;
    }
    const u64 length = size == VK_WHOLE_SIZE ? d.buffer.length - base : size;
    if (length == 0) {
        return;
    }
    const u8 b = u8(data);
    if (data != u32(b) * 0x01010101u) {
        if (FillBufferU32(o, d.buffer, base, length, data)) {
            return;
        }
        Log("vkCmdFillBuffer with a pattern of different bytes (filled with its low byte)");
    }
    const VkBufferCopy region{0, 0, length};
    if (BufferAsCompute(o, nil, 0, d.buffer, base, 1, &region, b)) return;
    [BlitEncoder(o) fillBuffer:d.buffer range:NSMakeRange(base, length) value:b];
}

namespace {
/// Allocates a 16-byte-aligned slice from the command buffer's pooled 256 KiB staging ring
/// (returned to update_staging_pool strictly inside the CB's addCompletedHandler:). Falls back
/// to a one-off shared buffer only when size > kUpdateStagingChunk.
std::pair<__unsafe_unretained id<MTLBuffer>, u64> AllocateUpdateStaging(Owned& o, u64 size,
                                                                        const void* data) {
    if (size == 0) {
        return {nil, 0};
    }
    if (__builtin_expect(size > kUpdateStagingChunk, 0)) {
        id<MTLBuffer> one_off = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];
        if (!one_off) {
            return {nil, 0};
        }
        o.keep.push_back(one_off); // the command buffer does not retain it
        return {one_off, 0};
    }
    const u64 aligned = (o.update_staging_used + 15ull) & ~15ull;
    if (!o.update_staging || aligned + size > o.update_staging.length) {
        id<MTLBuffer> next = nil;
        {
            std::scoped_lock lock{update_staging_pool_mutex};
            if (!update_staging_pool.empty()) {
                next = update_staging_pool.back();
                update_staging_pool.pop_back();
            }
        }
        if (!next) {
            next = [device newBufferWithLength:kUpdateStagingChunk
                                       options:MTLResourceStorageModeShared];
            if (!next) {
                return {nil, 0};
            }
        }
        o.update_staging = next;
        o.update_staging_used_buffers.push_back(next);
        o.update_staging_used = 0;
    }
    const u64 off = (o.update_staging_used + 15ull) & ~15ull;
    std::memcpy(static_cast<u8*>(o.update_staging.contents) + off, data, size);
    o.update_staging_used = off + size;
    return {o.update_staging, off};
}
} // namespace

void UpdateBuffer(Owned& o, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size,
                  const void* data) {
    const BufferRef d = ResolveBuffer(dst);
    if (!d.buffer || size == 0) {
        return;
    }
    if (__builtin_expect(d.fallback != nil, 0)) {
        o.keep.push_back(d.fallback);
    }
    const auto [staging, src_offset] = AllocateUpdateStaging(o, size, data);
    if (!staging) {
        static std::atomic<u32> fail_logs{0};
        const u32 n = fail_logs.fetch_add(1, std::memory_order_relaxed);
        if (n < 16 || (n & 63u) == 0) {
            std::fprintf(stderr,
                         "Metal frame: AllocateUpdateStaging failed for %llu bytes (attempt #%u); "
                         "flushing pending updates and retrying\n",
                         static_cast<unsigned long long>(size), n + 1);
        }
        FlushPendingUpdates(o);
        id<MTLBuffer> retry_staging = nil;
        u64 retry_offset = 0;
        std::tie(retry_staging, retry_offset) = AllocateUpdateStaging(o, size, data);
        if (!retry_staging && !o.defer_active) {
            CommitChunk(o);
            std::tie(retry_staging, retry_offset) = AllocateUpdateStaging(o, size, data);
        }
        if (retry_staging) {
            const u64 dst_offset = d.offset + offset;
            o.pending_updates.push_back({retry_staging, d.buffer, retry_offset, dst_offset, size});
            return;
        }
        if (d.buffer.storageMode != MTLStorageModePrivate && d.buffer.contents != nullptr) {
            if (!o.defer_active) {
                CommitChunk(o);
                id<MTLCommandBuffer> wait_cmd = [queue commandBuffer];
                if (wait_cmd) {
                    BbMetalResidency::Flush();
                    FlushResidency(wait_cmd);
                    [wait_cmd commit];
                    [wait_cmd waitUntilCompleted];
                    std::memcpy(static_cast<u8*>(d.buffer.contents) + d.offset + offset, data,
                                size);
                    std::fprintf(
                        stderr,
                        "Metal frame: UpdateBuffer fell back to direct CPU copy (%llu bytes)\n",
                        static_cast<unsigned long long>(size));
                    return;
                }
            }
        }
        std::fprintf(stderr,
                     "Metal frame: CRITICAL: dropped UpdateBuffer of %llu bytes under memory "
                     "pressure (defer_active=%d, storageMode=%u)\n",
                     static_cast<unsigned long long>(size), int(o.defer_active),
                     static_cast<unsigned>(d.buffer.storageMode));
        return;
    }
    const u64 dst_offset = d.offset + offset;
    for (const auto& pending : o.pending_updates) {
        if (pending.dst != d.buffer) continue;
        // Half-open ranges, using differences to avoid overflowing an exclusive end.
        if (dst_offset < pending.dst_offset ? pending.dst_offset - dst_offset < size
                                            : dst_offset - pending.dst_offset < pending.size) {
            FlushPendingUpdates(o);
            break;
        }
    }
    o.pending_updates.push_back({staging, d.buffer, src_offset, dst_offset, size});
}

void WriteLabel(Owned& o, VkBuffer dst, VkDeviceSize offset, u64 value, u32 num_bytes) {
    FlushPendingUpdates(o);
    const BufferRef d = ResolveBuffer(dst);
    if (!d.buffer || (num_bytes != 4 && num_bytes != 8)) {
        return;
    }
    if (__builtin_expect(d.fallback != nil, 0)) {
        o.keep.push_back(d.fallback);
    }
    const u64 dst_off = d.offset + offset;
    if (num_bytes == 8) {
        auto [staging, src_off] = AllocateUpdateStaging(o, sizeof(value), &value);
        if (!staging) {
            std::fprintf(stderr,
                         "Metal frame: AllocateUpdateStaging failed for 8-byte WriteLabel; retrying\n");
            if (!o.defer_active) {
                CommitChunk(o);
            }
            std::tie(staging, src_off) = AllocateUpdateStaging(o, sizeof(value), &value);
            if (!staging) {
                if (d.buffer.storageMode != MTLStorageModePrivate && d.buffer.contents != nullptr &&
                    !o.defer_active) {
                    CommitChunk(o);
                    id<MTLCommandBuffer> wait_cmd = [queue commandBuffer];
                    if (wait_cmd) {
                        BbMetalResidency::Flush();
                        FlushResidency(wait_cmd);
                        [wait_cmd commit];
                        [wait_cmd waitUntilCompleted];
                        std::memcpy(static_cast<u8*>(d.buffer.contents) + dst_off, &value,
                                    sizeof(value));
                        std::fprintf(
                            stderr,
                            "Metal frame: 8-byte WriteLabel fell back to direct CPU copy\n");
                        return;
                    }
                }
                std::fprintf(stderr,
                             "Metal frame: CRITICAL: dropped 8-byte WriteLabel at +%llu\n",
                             static_cast<unsigned long long>(dst_off));
                return;
            }
        }
        if ((dst_off & 7ull) == 0) {
            // Single aligned 8-byte GPU write (1 staging slice, 1 encoder).
            const VkBufferCopy region{src_off, 0, sizeof(value)};
            if (!BufferAsCompute(o, staging, 0, d.buffer, dst_off, 1, &region, 0)) {
                [BlitEncoder(o) copyFromBuffer:staging
                                  sourceOffset:src_off
                                      toBuffer:d.buffer
                             destinationOffset:dst_off
                                          size:sizeof(value)];
            }
        } else {
            // Unaligned 8-byte label: keep strict hi-before-lo order on one staging slice.
            [BlitEncoder(o) copyFromBuffer:staging
                              sourceOffset:src_off + 4
                                  toBuffer:d.buffer
                         destinationOffset:dst_off + 4
                                      size:4];
            Barrier(o);
            [BlitEncoder(o) copyFromBuffer:staging
                              sourceOffset:src_off
                                  toBuffer:d.buffer
                         destinationOffset:dst_off
                                      size:4];
        }
        return;
    }
    const u32 low = u32(value);
    auto [staging, src_off] = AllocateUpdateStaging(o, sizeof(low), &low);
    if (!staging) {
        std::fprintf(stderr,
                     "Metal frame: AllocateUpdateStaging failed for 4-byte WriteLabel; retrying\n");
        if (!o.defer_active) {
            CommitChunk(o);
        }
        std::tie(staging, src_off) = AllocateUpdateStaging(o, sizeof(low), &low);
        if (!staging) {
            if (d.buffer.storageMode != MTLStorageModePrivate && d.buffer.contents != nullptr &&
                !o.defer_active) {
                CommitChunk(o);
                id<MTLCommandBuffer> wait_cmd = [queue commandBuffer];
                if (wait_cmd) {
                    BbMetalResidency::Flush();
                    FlushResidency(wait_cmd);
                    [wait_cmd commit];
                    [wait_cmd waitUntilCompleted];
                    std::memcpy(static_cast<u8*>(d.buffer.contents) + dst_off, &low, sizeof(low));
                    std::fprintf(stderr,
                                 "Metal frame: 4-byte WriteLabel fell back to direct CPU copy\n");
                    return;
                }
            }
            std::fprintf(stderr,
                         "Metal frame: CRITICAL: dropped 4-byte WriteLabel at +%llu\n",
                         static_cast<unsigned long long>(dst_off));
            return;
        }
    }
    const VkBufferCopy region{src_off, 0, sizeof(low)};
    if (!BufferAsCompute(o, staging, 0, d.buffer, dst_off, 1, &region, 0)) {
        [BlitEncoder(o) copyFromBuffer:staging
                          sourceOffset:src_off
                              toBuffer:d.buffer
                     destinationOffset:dst_off
                                  size:sizeof(low)];
    }
}

void CopyImage(Owned& o, VkImage src, VkImage dst, u32 count, const VkImageCopy* regions) {
    FlushPendingUpdates(o);
    __unsafe_unretained id<MTLTexture> s = (__bridge id<MTLTexture>)TextureOfImage(src);
    __unsafe_unretained id<MTLTexture> d = (__bridge id<MTLTexture>)TextureOfImage(dst);
    if (!s || !d) {
        return;
    }
    id<MTLBlitCommandEncoder> blit = BlitEncoder(o);
    for (u32 i = 0; i < count; ++i) {
        const VkImageCopy& r = regions[i];
        for (u32 layer = 0; layer < r.srcSubresource.layerCount; ++layer) {
            [blit copyFromTexture:s
                      sourceSlice:r.srcSubresource.baseArrayLayer + layer
                      sourceLevel:r.srcSubresource.mipLevel
                     sourceOrigin:MTLOriginMake(r.srcOffset.x, r.srcOffset.y, r.srcOffset.z)
                       sourceSize:MTLSizeMake(r.extent.width, r.extent.height, r.extent.depth)
                        toTexture:d
                 destinationSlice:r.dstSubresource.baseArrayLayer + layer
                 destinationLevel:r.dstSubresource.mipLevel
                destinationOrigin:MTLOriginMake(r.dstOffset.x, r.dstOffset.y, r.dstOffset.z)];
        }
    }
}

void CopyBufferToImage(Owned& o, VkBuffer src, VkImage dst, u32 count,
                       const VkBufferImageCopy* regions) {
    FlushPendingUpdates(o);
    const BufferRef s = ResolveBuffer(src);
    __unsafe_unretained id<MTLTexture> d = (__bridge id<MTLTexture>)TextureOfImage(dst);
    if (!s.buffer || !d) {
        return;
    }
    if (__builtin_expect(s.fallback != nil, 0)) {
        o.keep.push_back(s.fallback);
    }
    for (u32 i = 0; i < count; ++i) {
        BufferImageCopy(o, s, d, regions[i], true);
    }
}

void CopyImageToBuffer(Owned& o, VkImage src, VkBuffer dst, u32 count,
                       const VkBufferImageCopy* regions) {
    FlushPendingUpdates(o);
    __unsafe_unretained id<MTLTexture> s = (__bridge id<MTLTexture>)TextureOfImage(src);
    const BufferRef d = ResolveBuffer(dst);
    if (!s || !d.buffer) {
        return;
    }
    if (__builtin_expect(d.fallback != nil, 0)) {
        o.keep.push_back(d.fallback);
    }
    for (u32 i = 0; i < count; ++i) {
        BufferImageCopy(o, d, s, regions[i], false);
    }
}

namespace {
template <typename Each>
void ForEachSubresource(id<MTLTexture> texture, u32 count, const VkImageSubresourceRange* ranges,
                        Each&& each) {
    for (u32 r = 0; r < count; ++r) {
        const auto& range = ranges[r];
        const u32 levels = range.levelCount == VK_REMAINING_MIP_LEVELS
                               ? u32(texture.mipmapLevelCount) - range.baseMipLevel
                               : range.levelCount;
        const u32 layers = range.layerCount == VK_REMAINING_ARRAY_LAYERS
                               ? u32(texture.arrayLength) - range.baseArrayLayer
                               : range.layerCount;
        for (u32 level = 0; level < levels; ++level) {
            for (u32 layer = 0; layer < layers; ++layer) {
                each(range.aspectMask, range.baseMipLevel + level, range.baseArrayLayer + layer);
            }
        }
    }
}
} // namespace

void ClearColorImage(Owned& o, VkImage image, const VkClearColorValue* color, u32 count,
                     const VkImageSubresourceRange* ranges) {
    __unsafe_unretained id<MTLTexture> texture = (__bridge id<MTLTexture>)TextureOfImage(image);
    if (!texture) {
        return;
    }
    EndEncoders(o);
    ForEachSubresource(texture, count, ranges, [&](u32, u32 level, u32 layer) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = texture;
        rp.colorAttachments[0].level = level;
        rp.colorAttachments[0].slice = layer;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(
            color->float32[0], color->float32[1], color->float32[2], color->float32[3]);
        [[o.cmd renderCommandEncoderWithDescriptor:rp] endEncoding];
    });
}

void ClearDepthStencilImage(Owned& o, VkImage image, const VkClearDepthStencilValue* value,
                            u32 count, const VkImageSubresourceRange* ranges) {
    __unsafe_unretained id<MTLTexture> texture = (__bridge id<MTLTexture>)TextureOfImage(image);
    if (!texture) {
        return;
    }
    EndEncoders(o);
    const bool has_stencil = Metal::VkToMtl::HasStencilPixelFormat(u32(texture.pixelFormat));
    ForEachSubresource(texture, count, ranges, [&](u32 aspects, u32 level, u32 layer) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
            rp.depthAttachment.texture = texture;
            rp.depthAttachment.level = level;
            rp.depthAttachment.slice = layer;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            rp.depthAttachment.clearDepth = value->depth;
        }
        if ((aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && has_stencil) {
            rp.stencilAttachment.texture = texture;
            rp.stencilAttachment.level = level;
            rp.stencilAttachment.slice = layer;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.storeAction = MTLStoreActionStore;
            rp.stencilAttachment.clearStencil = value->stencil;
        }
        [[o.cmd renderCommandEncoderWithDescriptor:rp] endEncoding];
    });
}

namespace {
id<MTLLibrary> blit_library;
id<MTLSamplerState> blit_linear, blit_nearest;
std::vector<std::pair<MTLPixelFormat, id<MTLRenderPipelineState>>> blit_pipelines;
std::mutex blit_mutex;

/// Fullscreen-triangle copy of a source rectangle (normalized) into the viewport, for
/// vkCmdBlitImage: Metal's blit encoder neither scales nor filters.
id<MTLRenderPipelineState> BlitPipeline(MTLPixelFormat format) {
    std::scoped_lock lock{blit_mutex};
    for (const auto& [known, state] : blit_pipelines) {
        if (known == format) {
            return state;
        }
    }
    NSError* error = nil;
    if (!blit_library) {
        NSString* source =
            @"#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "struct V { float4 pos [[position]]; float2 uv; };\n"
             "vertex V blit_vs(uint id [[vertex_id]], constant float4& src [[buffer(0)]]) {\n"
             "    float2 p = float2((id << 1) & 2, id & 2);\n"
             "    V v; v.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);\n"
             "    float2 t = float2(p.x, 1.0 - p.y);\n" // Metal NDC y up, texture y down
             "    v.uv = mix(src.xy, src.zw, t); return v; }\n"
             "fragment float4 blit_fs(V in [[stage_in]], texture2d<float> tex [[texture(0)]],\n"
             "                        sampler s [[sampler(0)]]) { return tex.sample(s, in.uv); }\n"
             "struct D { float depth [[depth(any)]]; };\n"
             "fragment D blit_depth_fs(V in [[stage_in]], depth2d<float> tex [[texture(0)]],\n"
             "                         sampler s [[sampler(0)]]) { D d; d.depth = tex.sample(s, in.uv);\n"
             "                         return d; }\n";
        blit_library = [device newLibraryWithSource:source options:nil error:&error];
        if (!blit_library) {
            std::printf("Metal frame: blit shader: %s\n", error.localizedDescription.UTF8String);
            return nil;
        }
        MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
        sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        blit_linear = [device newSamplerStateWithDescriptor:sd];
        sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterNearest;
        blit_nearest = [device newSamplerStateWithDescriptor:sd];
    }
    MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [blit_library newFunctionWithName:@"blit_vs"];
    // Depth images (the upscaler scales depth with vkCmdBlitImage) write depth, not color.
    const bool is_depth = Metal::VkToMtl::IsDepthPixelFormat(u32(format));
    d.fragmentFunction = [blit_library newFunctionWithName:is_depth ? @"blit_depth_fs" : @"blit_fs"];
    if (is_depth) {
        d.depthAttachmentPixelFormat = format;
        if (Metal::VkToMtl::HasStencilPixelFormat(u32(format))) {
            d.stencilAttachmentPixelFormat = format;
        }
    } else {
        d.colorAttachments[0].pixelFormat = format;
    }
    id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&error];
    if (!state) {
        std::printf("Metal frame: blit pipeline for format %lu: %s\n", (unsigned long)format,
                    error.localizedDescription.UTF8String);
    }
    blit_pipelines.emplace_back(format, state);
    return state;
}
} // namespace

void BlitImage(Owned& o, VkImage src_image, VkImage dst_image, u32 count,
               const VkImageBlit* regions, VkFilter filter) {
    __unsafe_unretained id<MTLTexture> src = (__bridge id<MTLTexture>)TextureOfImage(src_image);
    __unsafe_unretained id<MTLTexture> dst = (__bridge id<MTLTexture>)TextureOfImage(dst_image);
    id<MTLRenderPipelineState> pipeline = dst ? BlitPipeline(dst.pixelFormat) : nil;
    if (!src || !dst || !pipeline) {
        return;
    }
    EndEncoders(o);
    for (u32 r = 0; r < count; ++r) {
        const VkImageBlit& b = regions[r];
        const float sw = float(std::max<NSUInteger>(1, src.width >> b.srcSubresource.mipLevel));
        const float sh = float(std::max<NSUInteger>(1, src.height >> b.srcSubresource.mipLevel));
        float uv[4] = {b.srcOffsets[0].x / sw, b.srcOffsets[0].y / sh, b.srcOffsets[1].x / sw,
                       b.srcOffsets[1].y / sh};
        // Destination rectangle; a mirrored destination swaps the source edges instead.
        int x0 = b.dstOffsets[0].x, x1 = b.dstOffsets[1].x, y0 = b.dstOffsets[0].y,
            y1 = b.dstOffsets[1].y;
        if (x1 < x0) {
            std::swap(x0, x1);
            std::swap(uv[0], uv[2]);
        }
        if (y1 < y0) {
            std::swap(y0, y1);
            std::swap(uv[1], uv[3]);
        }
        if (x1 == x0 || y1 == y0) {
            continue;
        }
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        const bool is_depth = Metal::VkToMtl::IsDepthPixelFormat(u32(dst.pixelFormat));
        auto* att = is_depth ? (MTLRenderPassAttachmentDescriptor*)rp.depthAttachment
                             : (MTLRenderPassAttachmentDescriptor*)rp.colorAttachments[0];
        att.texture = dst;
        att.level = b.dstSubresource.mipLevel;
        att.slice = b.dstSubresource.baseArrayLayer;
        att.loadAction = MTLLoadActionLoad;
        att.storeAction = MTLStoreActionStore;
        if (is_depth && Metal::VkToMtl::HasStencilPixelFormat(u32(dst.pixelFormat))) {
            rp.stencilAttachment.texture = dst;
            rp.stencilAttachment.level = b.dstSubresource.mipLevel;
            rp.stencilAttachment.slice = b.dstSubresource.baseArrayLayer;
            rp.stencilAttachment.loadAction = MTLLoadActionLoad;
            rp.stencilAttachment.storeAction = MTLStoreActionStore;
        }
        id<MTLRenderCommandEncoder> enc = [o.cmd renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pipeline];
        if (is_depth) {
            static id<MTLDepthStencilState> write_always = [] {
                MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
                dd.depthCompareFunction = MTLCompareFunctionAlways;
                dd.depthWriteEnabled = YES;
                return [device newDepthStencilStateWithDescriptor:dd];
            }();
            [enc setDepthStencilState:write_always];
            filter = VK_FILTER_NEAREST; // depth is not filtered
        }
        [enc setViewport:(MTLViewport){double(x0), double(y0), double(x1 - x0), double(y1 - y0),
                                       0.0, 1.0}];
        [enc setVertexBytes:uv length:sizeof uv atIndex:0];
        [enc setFragmentTexture:src atIndex:0];
        [enc setFragmentSamplerState:filter == VK_FILTER_NEAREST ? blit_nearest : blit_linear
                             atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }
}

} // namespace MetalFrame
