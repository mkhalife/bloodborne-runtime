// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_tex_layer.h"
#include "bbport_button_prompts.h"
#include "bbport_guest_call.h"
#include "bbport_guest_code_hooks.h"

#include "platform.h"
#include "shader_recompiler/resource.h"
#include "video_core/amdgpu/resource.h"
#include "video_core/renderer_metal/mtl_resources.h"
#include "video_core/renderer_metal/mtl_vk_layer.h"
#include "video_core/texture_cache/host_compatibility.h"
#include "video_core/texture_cache/image_info.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#if defined(__APPLE__)
#include <TargetConditionals.h>
// Provided by runtime/src/platform.{h,c} (Track A4); always returns 0 on macOS.
extern "C" int bb_app_is_backgrounded(void);
#endif

namespace BbTexLayer {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Verified against Bloodborne 1.09 (eboot.bin):
// - 0x2166b0a in CG::Device::createShaderResourceView:
//     mov %rax, (%r15); xor %eax, %eax  (49 89 07 31 c0)
//   At this point: rax = CG::ShaderResourceView*, r12 = CG::DeviceTexture*,
//   srv+0x10..0x30 = 32-byte Gnm::Texture T#, dev_tex+0x20 = gpu_addr, dev_tex+0x2c = byte_size,
//   dev_tex+0x38 = dim, dev_tex+0x3b = bind_flags (0x08 SRV, 0x20 RTV, 0x40 DSV, 0x80 UAV).
constexpr u64 SrvWriteOffset = 0x2166b0a;
constexpr u8 SrvWriteBytes[] = {0x49, 0x89, 0x07, 0x31, 0xc0};

// - 0x216d1e0: CG::DeviceTexture::~DeviceTexture (vtable[0])
// - 0x216d1a0: CG::DeviceTexture::~DeviceTexture deleting (vtable[1])
//   Both begin with: push %rbp; mov %rsp, %rbp; push %rbx; push %rax; mov %rdi, %rbx
constexpr u64 DevTexDtorOffset = 0x216d1e0;
constexpr u64 DevTexDelDtorOffset = 0x216d1a0;
constexpr u8 DevTexDtorBytes[] = {0x55, 0x48, 0x89, 0xe5, 0x53, 0x50, 0x48, 0x89, 0xfb};

// - 0x2171d60: CG::Device::allocateTexture2DStorage (1325 B)
//   Prologue: push %rbp; mov %rsp, %rbp; push %r15..%r12; push %rbx
constexpr u64 Alloc2DStorageOffset = 0x2171d60;
constexpr u8 Alloc2DStorageBytes[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41,
                                      0x56, 0x41, 0x55, 0x41, 0x54, 0x53};
// - 0x2ba6af0: CG::computeTexture2DStorage({size,align}*, T#*, desc*, opt_c*) -> 0 on ok
constexpr u64 ComputeTex2DStorageOffset = 0x2ba6af0;
// - 0x26baef0: CG::nextResourceId() -> u32
constexpr u64 NextResourceIdOffset = 0x26baef0;

#if defined(__APPLE__) && TARGET_OS_IPHONE
constexpr Mode DefaultMode = Mode::Off;
#else
constexpr Mode DefaultMode = Mode::Active;
#endif
Mode g_mode = DefaultMode;
bool g_report_stats = false;
std::atomic<bool> g_hooks_installed{false};
std::atomic<bool> g_native_hook_installed{false};
u64 g_image_base = 0;
BbTexLayerCore::Registry g_registry;
BbTexLayerCore::SentinelArena g_arena;

struct NativeEntry {
    void* mtl_texture = nullptr;
    u64 mtl_size_bytes = 0;
    u64 slot_size = 0;
    u64 guest_saved_bytes = 0;
    u32 vk_format = 0;
    u32 bpe = 0;
    u32 width = 0;
    u32 height = 0;
    u32 levels = 0;
    u32 layers = 0;
    u8 prompt_icon = 0;
    u8 prompt_atlas = 0;
    bool is_block = false;
    bool adopted = false;
};
std::mutex g_native_mutex;
std::unordered_map<u64, NativeEntry> g_native_map;
thread_local bool g_skip_alloc2d = false;

bool TakeSkipAlloc2D() {
    const bool v = g_skip_alloc2d;
    g_skip_alloc2d = false;
    return v;
}

struct Telemetry {
    std::atomic<u64> matched_images{0};
    std::atomic<u64> unmatched_images{0};
    std::atomic<u64> immutable_images{0};
    std::atomic<u64> matched_bytes{0};
    std::atomic<u64> unmatched_bytes{0};
    std::atomic<u64> immutable_bytes{0};
    std::atomic<u64> cpu_writes_live{0};
    std::atomic<u64> cpu_writes_after_release{0};
    std::atomic<u64> gpu_writes_immutable{0};
    std::atomic<u64> prompt_releases{0};
    std::atomic<u64> prompt_release_bytes{0};
    std::atomic<u64> non_imm_prompt_releases{0};
    std::atomic<u64> non_imm_prompt_release_bytes{0};
    std::atomic<u64> watchers_skipped{0};
    std::atomic<u64> stale_gen_detected{0};
    std::atomic<u64> srv_null_or_non_tex{0};
    std::atomic<u64> srv_addr_diff{0};
    std::atomic<u64> native_live_images{0};
    std::atomic<u64> native_live_bytes{0};
    std::atomic<u64> native_saved_guest_bytes{0};
    std::atomic<u64> native_uploads{0};
    std::atomic<u64> native_pretiled{0};
    std::atomic<u64> native_linear_sub{0};
    std::atomic<u64> native_fallbacks{0};
    std::atomic<u64> native_gpu_writes{0};
    // Guarded by g_report_stats: EngineImmutable registrations bucketed by
    // tile_mode (0=Linear, 1=Thin1D, 2=Thin2D, 3=other) * 2 + (NumLevels() > 1).
    std::array<std::atomic<u64>, 8> imm_tile_mip_count{};
    std::array<std::atomic<u64>, 8> imm_tile_mip_bytes{};
};
Telemetry g_tel;
std::atomic<u32> g_write_samples{0};
std::atomic<u32> g_gpu_write_samples{0};
std::atomic<u32> g_diff_samples{0};
std::mutex g_report_mutex;
std::chrono::steady_clock::time_point g_last_report{};

Mode ParseModeEnv() {
    const char* env = std::getenv("BB_TEX_LAYER");
    if (!env || !*env) {
        return DefaultMode;
    }
    if (std::strcmp(env, "native") == 0) {
        return Mode::Native;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0) {
        return Mode::Active;
    }
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) {
        return Mode::Off;
    }
    if (std::strcmp(env, "observe") == 0) {
        return Mode::Observe;
    }
    std::printf(
        "Tex layer: unknown BB_TEX_LAYER='%s' (expected 0, observe, 1, or native); using default\n",
        env);
    return DefaultMode;
}

void __attribute__((sysv_abi)) OnAlloc2DStorage(u64 /*tag*/,
                                                 const Core::GuestRegisterSnapshot* r) {
    g_skip_alloc2d = false;
#if defined(__APPLE__)
    if (!r || r->rdi == 0 || r->rdx == 0 || r->rcx == 0 || g_image_base == 0) {
        return;
    }
    if (!MetalResources::Enabled() || !MetalLayer::FrameEnabled() || !MetalLayer::MtlQueue()) {
        return;
    }
    if (bb_app_is_backgrounded()) {
        return;
    }
    const auto* desc = reinterpret_cast<const u8*>(r->rdx);
    u32 width = 0, height = 0, desc_array = 0, fmt = 0;
    u32 sample_count = 0, sample_quality = 0, usage = 0, bind_flags = 0, cpu_access = 0,
        misc_flags = 0;
    std::memcpy(&width, desc + 0x00, 4);
    std::memcpy(&height, desc + 0x04, 4);
    std::memcpy(&desc_array, desc + 0x0c, 4);
    std::memcpy(&fmt, desc + 0x10, 4);
    std::memcpy(&sample_count, desc + 0x14, 4);
    std::memcpy(&sample_quality, desc + 0x18, 4);
    std::memcpy(&usage, desc + 0x1c, 4);
    std::memcpy(&bind_flags, desc + 0x20, 4);
    std::memcpy(&cpu_access, desc + 0x24, 4);
    std::memcpy(&misc_flags, desc + 0x28, 4);

    const u32 array_size = desc_array ? desc_array : 1u;
    if (width == 0 || height == 0 || width > 16384 || height > 16384 || array_size > 256 ||
        sample_count > 1 || usage > 1 || cpu_access != 0 || misc_flags != 0 ||
        (bind_flags & 0x08u) == 0 || (bind_flags & 0xe0u) != 0) {
        return;
    }

    const u8* opts = nullptr;
    std::memcpy(&opts, reinterpret_cast<const u8*>(r->rsp + 8), sizeof(opts));
    if (opts && (opts[0] != 0 || opts[3] != 0)) {
        return;
    }
    const bool pre_tiled = (opts && opts[1] != 0);
    const u64 opt_c = (opts && opts[2] != 0) ? reinterpret_cast<u64>(opts + 0x0c) : 0;
    const u64 alloc_b = r->r9;
    if (alloc_b == 0) {
        return;
    }

    alignas(8) u32 size_align[2] = {0, 0};
    alignas(16) AmdGpu::Image tsharp{};
    const uint64_t comp_args[4] = {
        reinterpret_cast<uint64_t>(size_align),
        reinterpret_cast<uint64_t>(&tsharp),
        r->rdx,
        opt_c,
    };
    const uint64_t comp_rc = runtime_guest_call(
        reinterpret_cast<const void*>(g_image_base + ComputeTex2DStorageOffset), 4, comp_args);
    if (static_cast<u32>(comp_rc) != 0 || !tsharp.Valid()) {
        g_tel.native_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const u32 surface_size = size_align[0];
    const u32 alignment = size_align[1];
    const auto tile_mode = tsharp.GetTileMode();
    const bool is_linear = (tile_mode == AmdGpu::TileMode::DisplayLinearAligned);
    const bool is_thin1d = (tile_mode == AmdGpu::TileMode::Thin1DThin);
    if ((!is_linear && !is_thin1d) || surface_size == 0 || surface_size > (64u << 20)) {
        g_tel.native_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const u32 mip_count = tsharp.NumLevels();
    if (mip_count == 0 || mip_count > 16 || tsharp.NumSamples() > 1) {
        g_tel.native_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    Shader::ImageResource img_res{};
    VideoCore::ImageInfo info(tsharp, img_res);
    if (info.props.is_volume || info.props.is_depth || info.guest_size == 0 ||
        info.guest_size > surface_size || info.resources.levels != s32(mip_count) ||
        info.resources.layers != s32(array_size) || info.num_bits < 8 ||
        (info.num_bits % 8u) != 0) {
        g_tel.native_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    NativeUploadSpec spec{};
    spec.vk_format = static_cast<u32>(info.pixel_format);
    spec.width = width;
    spec.height = height;
    spec.mip_count = mip_count;
    spec.layer_count = array_size;
    spec.bpe = info.num_bits / 8u;
    spec.is_block = info.props.is_block;
    spec.pre_tiled = pre_tiled;
    spec.is_thin1d = is_thin1d;
    for (u32 m = 0; m < mip_count; ++m) {
        spec.mips[m] = NativeMipLayout{
            .size = static_cast<u32>(info.mips_layout[m].size),
            .pitch = info.mips_layout[m].pitch,
            .height = info.mips_layout[m].height,
            .offset = info.mips_layout[m].offset,
        };
    }

    std::array<NativeSubresource, 16> stack_subs{};
    std::vector<NativeSubresource> heap_subs;
    if (!pre_tiled) {
        const std::size_t sub_count = std::size_t(mip_count) * array_size;
        NativeSubresource* subs = stack_subs.data();
        if (sub_count > stack_subs.size()) {
            heap_subs.resize(sub_count);
            subs = heap_subs.data();
        }
        const auto* guest_subs = reinterpret_cast<const u8*>(r->rcx);
        for (std::size_t i = 0; i < sub_count; ++i) {
            u64 ptr = 0;
            u32 rp = 0, sp = 0;
            std::memcpy(&ptr, guest_subs + i * 16 + 0, 8);
            std::memcpy(&rp, guest_subs + i * 16 + 8, 4);
            std::memcpy(&sp, guest_subs + i * 16 + 12, 4);
            subs[i] = NativeSubresource{reinterpret_cast<const void*>(ptr), rp, sp};
        }
        spec.subresources = subs;
    } else {
        u64 raw_ptr = 0;
        std::memcpy(&raw_ptr, reinterpret_cast<const u8*>(r->rcx), 8);
        if (raw_ptr == 0) {
            g_tel.native_fallbacks.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        spec.pre_tiled_base = reinterpret_cast<const u8*>(raw_ptr);
        spec.pre_tiled_size = surface_size;
    }

    if (bb_app_is_backgrounded()) {
        return;
    }
    const NativeUploadResult up = UploadNativeMetalTexture(spec);
    if (!up.mtl_texture) {
        g_tel.native_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    u64 slot_size = 0;
    const u64 sentinel_va = g_arena.Allocate(std::max<u64>(surface_size, info.guest_size), &slot_size);
    if (sentinel_va == 0) {
        MetalResources::Release(up.mtl_texture);
        g_tel.native_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    u8 prompt_icon = 0;
    u8 prompt_atlas = 0;
    if (spec.pre_tiled && spec.layer_count == 1 && spec.mip_count == 1 && spec.is_block) {
        prompt_icon = width == 32 && height == 32 &&
                              info.guest_size >= BbPrompts::GameIconSize * BbPrompts::GameIconSize
                          ? u8(BbPrompts::IconOf(spec.pre_tiled_base, 1024))
                          : 0;
        prompt_atlas = u8(BbPrompts::AtlasOf(spec.pre_tiled_base, info.guest_size, width, height));
    }

    const u32 res_id = static_cast<u32>(
        runtime_guest_call(reinterpret_cast<const void*>(g_image_base + NextResourceIdOffset), 0,
                           nullptr));

    {
        std::scoped_lock lock{g_native_mutex};
        g_native_map.emplace(sentinel_va, NativeEntry{
                                              .mtl_texture = up.mtl_texture,
                                              .mtl_size_bytes = up.size_bytes,
                                              .slot_size = slot_size,
                                              .guest_saved_bytes = surface_size,
                                              .vk_format = spec.vk_format,
                                              .bpe = spec.bpe,
                                              .width = width,
                                              .height = height,
                                              .levels = mip_count,
                                              .layers = array_size,
                                              .prompt_icon = prompt_icon,
                                              .prompt_atlas = prompt_atlas,
                                              .is_block = spec.is_block,
                                              .adopted = false,
                                          });
    }

    auto* out = reinterpret_cast<u8*>(r->rdi);
    const u8 dim = 3u;
    const u8 usage_u8 = static_cast<u8>(usage);
    const u8 cpu_u8 = static_cast<u8>(cpu_access);
    const u8 bind_u8 = static_cast<u8>(bind_flags);
    const u32 tile_u32 = static_cast<u32>(tile_mode);
    const u16 w16 = static_cast<u16>(width);
    const u16 h16 = static_cast<u16>(height);
    const u16 a16 = static_cast<u16>(array_size);
    const u8 m8 = static_cast<u8>(mip_count);
    const u8 f8 = static_cast<u8>(fmt);
    const u16 s16 = static_cast<u16>(sample_count);
    const u16 sq16 = static_cast<u16>(sample_quality);
    std::memcpy(out + 0x00, &alloc_b, 8);
    std::memcpy(out + 0x08, &sentinel_va, 8);
    std::memcpy(out + 0x10, &res_id, 4);
    std::memcpy(out + 0x14, &surface_size, 4);
    std::memcpy(out + 0x18, &surface_size, 4);
    std::memcpy(out + 0x1c, &alignment, 4);
    out[0x20] = dim;
    out[0x21] = usage_u8;
    out[0x22] = cpu_u8;
    out[0x23] = bind_u8;
    std::memcpy(out + 0x24, &misc_flags, 4);
    std::memcpy(out + 0x28, &tile_u32, 4);
    std::memcpy(out + 0x2c, &w16, 2);
    std::memcpy(out + 0x2e, &h16, 2);
    std::memcpy(out + 0x30, &a16, 2);
    out[0x32] = m8;
    out[0x33] = f8;
    std::memcpy(out + 0x34, &s16, 2);
    std::memcpy(out + 0x36, &sq16, 2);

    g_tel.native_live_images.fetch_add(1, std::memory_order_relaxed);
    g_tel.native_live_bytes.fetch_add(up.size_bytes, std::memory_order_relaxed);
    g_tel.native_saved_guest_bytes.fetch_add(surface_size, std::memory_order_relaxed);
    g_tel.native_uploads.fetch_add(1, std::memory_order_relaxed);
    if (pre_tiled) {
        g_tel.native_pretiled.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_tel.native_linear_sub.fetch_add(1, std::memory_order_relaxed);
    }

    const_cast<Core::GuestRegisterSnapshot*>(r)->rax = 0;
    g_skip_alloc2d = true;
#else
    (void)r;
#endif
}

void __attribute__((sysv_abi)) OnSrvWrite(u64 /*tag*/, const Core::GuestRegisterSnapshot* r) {
    if (!r || r->rax == 0 || r->r12 == 0) {
        return;
    }
    const auto* srv = reinterpret_cast<const u8*>(r->rax);
    const auto* dev_tex = reinterpret_cast<const u8*>(r->r12);

    u64 gpu_addr = 0;
    u32 byte_size = 0;
    std::memcpy(&gpu_addr, dev_tex + 0x20, sizeof(gpu_addr));
    std::memcpy(&byte_size, dev_tex + 0x2c, sizeof(byte_size));
    const u8 dim = dev_tex[0x38];
    const u8 flags39 = dev_tex[0x39];
    const u8 flags3a = dev_tex[0x3a];
    const u8 bind_flags = dev_tex[0x3b];

    // dim == 1 denotes a buffer resource (V# at srv+0x10); track textures only.
    if (dim < 2 || dim > 5 || gpu_addr == 0 || byte_size == 0) {
        g_tel.srv_null_or_non_tex.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Cross-check the T# base address stored at srv+0x10 against dev_tex+0x20.
    AmdGpu::Image tsharp{};
    std::memcpy(&tsharp, srv + 0x10, sizeof(tsharp));
    const u64 tsharp_addr = tsharp.Address();
    if (tsharp_addr != 0 && (tsharp_addr < gpu_addr || tsharp_addr >= gpu_addr + byte_size)) {
        g_tel.srv_addr_diff.fetch_add(1, std::memory_order_relaxed);
        const u32 idx = g_diff_samples.fetch_add(1, std::memory_order_relaxed);
        if (idx < 8) {
            std::printf("Tex layer: SRV addr diff dev_tex=%#llx+%#x tsharp=%#llx dim=%u f39=%#x "
                        "f3a=%#x bind=%#x type=%u\n",
                        (unsigned long long)gpu_addr, byte_size, (unsigned long long)tsharp_addr,
                        unsigned(dim), unsigned(flags39), unsigned(flags3a), unsigned(bind_flags),
                        unsigned(tsharp.type));
        }
    }

    if (g_registry.Register(r->r12, gpu_addr, byte_size, dim, flags39, flags3a, bind_flags) &&
        g_report_stats && BbTexLayerCore::Registry::ClassifyImmutable(bind_flags)) {
        size_t tile_bucket = 3; // other
        size_t mip_bucket = 0;  // 1 mip
        if (tsharp.Valid()) {
            const auto tile = tsharp.GetTileMode();
            if (tile == AmdGpu::TileMode::DisplayLinearAligned ||
                tile == AmdGpu::TileMode::DisplayLinearGeneral) {
                tile_bucket = 0; // Linear
            } else if (tile == AmdGpu::TileMode::Thin1DThin) {
                tile_bucket = 1; // Thin1D
            } else if (tile == AmdGpu::TileMode::Thin2DThin) {
                tile_bucket = 2; // Thin2D
            }
            mip_bucket = tsharp.NumLevels() > 1 ? 1 : 0;
        }
        const size_t idx = tile_bucket * 2 + mip_bucket;
        g_tel.imm_tile_mip_count[idx].fetch_add(1, std::memory_order_relaxed);
        g_tel.imm_tile_mip_bytes[idx].fetch_add(byte_size, std::memory_order_relaxed);
    }
}

void __attribute__((sysv_abi)) OnDevTexDestroy(u64 /*tag*/, const Core::GuestRegisterSnapshot* r) {
    if (!r || r->rdi == 0) {
        return;
    }
    auto* dev_tex = reinterpret_cast<u8*>(r->rdi);
    u64 gpu_addr = 0;
    u32 byte_size = 0;
    std::memcpy(&gpu_addr, dev_tex + 0x20, sizeof(gpu_addr));
    std::memcpy(&byte_size, dev_tex + 0x2c, sizeof(byte_size));
    const bool is_sentinel = (g_mode == Mode::Native && BbTexLayerCore::IsSentinelAddr(gpu_addr));
    if (is_sentinel) {
        // Zero dev_tex+0x20 so both ~DeviceTexture destructors skip alloc_b->vtable[0x70].
        const u64 zero = 0;
        std::memcpy(dev_tex + 0x20, &zero, sizeof(zero));
    }
    const bool record_release = (g_mode == Mode::Active || g_mode == Mode::Native);
    const bool removed = g_registry.Unregister(r->rdi, record_release);
    if (is_sentinel && !removed) {
        // No SRV was ever created for this sentinel texture, so no GPU draw could sample it.
        ReleaseNativeTexture(gpu_addr);
    } else if (record_release && !removed && !is_sentinel && gpu_addr != 0 && byte_size != 0) {
        // Pure RTV/DSV texture with no SRV: enqueue gen == 0 raw address release so
        // DrainEngineReleasedImages can safely untrack/free it once GPU work completes.
        g_registry.EnqueueRawRelease(gpu_addr, byte_size);
    }
}

} // namespace

void PatchImage(unsigned char* image, u64 size) {
    g_mode = ParseModeEnv();
    if (g_mode == Mode::Off || !image) {
        return;
    }
    g_image_base = reinterpret_cast<u64>(image);
    const u64 needed = DevTexDtorOffset + sizeof(DevTexDtorBytes);
    if (size < needed) {
        std::printf("Tex layer: image too small (%#llx), leaving off\n", (unsigned long long)size);
        g_mode = Mode::Off;
        return;
    }
    const bool ok_srv = Core::InstallGuestCodeHook(image + SrvWriteOffset, SrvWriteBytes, 0,
                                                   OnSrvWrite);
    const bool ok_dtor = Core::InstallGuestCodeHook(image + DevTexDtorOffset, DevTexDtorBytes, 1,
                                                    OnDevTexDestroy);
    const bool ok_ddtor = Core::InstallGuestCodeHook(image + DevTexDelDtorOffset, DevTexDtorBytes,
                                                     2, OnDevTexDestroy);
    if (!ok_srv || !ok_dtor || !ok_ddtor) {
        std::printf("Tex layer: hook install failed (srv=%d dtor=%d del_dtor=%d); disabling\n",
                    int(ok_srv), int(ok_dtor), int(ok_ddtor));
        g_mode = Mode::Off;
        return;
    }
    if (g_mode == Mode::Native) {
        if (size >= Alloc2DStorageOffset + sizeof(Alloc2DStorageBytes) &&
            size >= ComputeTex2DStorageOffset + 1 && size >= NextResourceIdOffset + 1 &&
            Core::InstallGuestCodeHookWithSkip(image + Alloc2DStorageOffset, Alloc2DStorageBytes, 3,
                                               OnAlloc2DStorage, TakeSkipAlloc2D)) {
            g_native_hook_installed.store(true, std::memory_order_release);
        } else {
            std::printf("Tex layer: allocateTexture2DStorage hook failed; falling back to active\n");
            g_mode = Mode::Active;
        }
    }
    g_hooks_installed.store(true, std::memory_order_release);
    const char* ts = std::getenv("BB_TEX_LAYER_STATS");
    const char* fs = std::getenv("BB_FRAME_STATS");
    g_report_stats = (g_mode == Mode::Observe) || (ts && ts[0] && ts[0] != '0') ||
                     (fs && fs[0] && fs[0] != '0');
    const char* mode_name = g_mode == Mode::Observe ? "observe"
                            : g_mode == Mode::Native ? "native"
                                                     : "active";
    std::printf("Tex layer: %s (hooks installed at %#llx, %#llx, %#llx", mode_name,
                (unsigned long long)SrvWriteOffset, (unsigned long long)DevTexDtorOffset,
                (unsigned long long)DevTexDelDtorOffset);
    if (g_native_hook_installed.load(std::memory_order_relaxed)) {
        std::printf(", %#llx", (unsigned long long)Alloc2DStorageOffset);
    }
    std::printf(")\n");
}

bool Enabled() noexcept {
    return g_mode != Mode::Off && g_hooks_installed.load(std::memory_order_acquire);
}

bool Active() noexcept {
    return (g_mode == Mode::Active || g_mode == Mode::Native) &&
           g_hooks_installed.load(std::memory_order_acquire);
}

bool NativeEnabled() noexcept {
    return g_mode == Mode::Native && g_native_hook_installed.load(std::memory_order_acquire);
}

bool IsSentinelAddr(u64 addr) noexcept {
    return BbTexLayerCore::IsSentinelAddr(addr);
}

NativeUploadResult TakeNativeTexture(u64 sentinel_va, u32 width, u32 height, u32 levels,
                                     u32 layers, u32 vk_format, u32 bpe, bool is_block) {
    std::scoped_lock lock{g_native_mutex};
    auto it = g_native_map.find(sentinel_va);
    if (it == g_native_map.end()) {
        return {};
    }
    NativeEntry& e = it->second;
    // Match TextureCache::CanView: allow subset mip/layer views and compatible formats only.
    const bool fmt_ok =
        (e.vk_format == vk_format) ||
        (e.bpe == bpe && e.is_block == is_block &&
         VideoCore::IsVulkanFormatCompatible(static_cast<VideoCore::Backend::Format>(e.vk_format),
                                             static_cast<VideoCore::Backend::Format>(vk_format)));
    if (e.adopted || !e.mtl_texture || e.width != width || e.height != height ||
        levels > e.levels || layers > e.layers || !fmt_ok) {
        return {};
    }
    void* tex = e.mtl_texture;
    const NativeUploadResult out{
        .mtl_texture = tex,
        .size_bytes = e.mtl_size_bytes,
        .guest_saved_bytes = e.guest_saved_bytes,
        .vk_format = e.vk_format,
        .levels = e.levels,
        .layers = e.layers,
        .prompt_icon = e.prompt_icon,
        .prompt_atlas = e.prompt_atlas,
    };
    e.mtl_texture = nullptr;
    e.adopted = true;
    return out;
}

void ReleaseNativeTexture(u64 sentinel_va) {
    if (!IsSentinelAddr(sentinel_va)) {
        return;
    }
    void* unadopted_tex = nullptr;
    u64 slot_size = 0;
    u64 mtl_bytes = 0;
    u64 saved_bytes = 0;
    {
        std::scoped_lock lock{g_native_mutex};
        auto it = g_native_map.find(sentinel_va);
        if (it == g_native_map.end()) {
            return;
        }
        unadopted_tex = it->second.mtl_texture;
        slot_size = it->second.slot_size;
        mtl_bytes = it->second.mtl_size_bytes;
        saved_bytes = it->second.guest_saved_bytes;
        g_native_map.erase(it);
    }
    if (unadopted_tex) {
        MetalResources::Release(unadopted_tex);
    }
    if (slot_size) {
        g_arena.Free(sentinel_va, slot_size);
    }
    g_tel.native_live_images.fetch_sub(1, std::memory_order_relaxed);
    g_tel.native_live_bytes.fetch_sub(mtl_bytes, std::memory_order_relaxed);
    g_tel.native_saved_guest_bytes.fetch_sub(saved_bytes, std::memory_order_relaxed);
}

void NoteNativeGpuWrite(const char* kind, u64 addr, u64 size) {
    const u64 n = g_tel.native_gpu_writes.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16) {
        std::printf("Tex layer: WARNING GPU %s on native sentinel texture %#llx+%#llx\n", kind,
                    (unsigned long long)addr, (unsigned long long)size);
    }
}

BbTexLayerCore::LookupResult LookupCovering(u64 addr, u64 size) {
    if (!Enabled()) {
        return {};
    }
    return g_registry.LookupCovering(addr, size);
}

u64 ReleaseEpoch() noexcept {
    return g_registry.ReleaseEpoch();
}

bool HasPendingReleases() noexcept {
    return Active() && g_registry.HasPendingReleases();
}

std::size_t PendingReleaseCount() noexcept {
    return Active() ? g_registry.PendingCount() : 0;
}

std::size_t DrainPendingReleases(std::vector<BbTexLayerCore::PendingRelease>& out,
                                 std::size_t max_count) {
    if (!Active()) {
        return 0;
    }
    return g_registry.DrainPendingReleases(out, max_count);
}

void SetCurrentGpuTick(std::uint64_t tick) {
    g_registry.SetCurrentGpuTick(tick);
}

void NoteImageRegistered(bool matched, bool immutable, u64 guest_bytes) {
    if (matched) {
        g_tel.matched_images.fetch_add(1, std::memory_order_relaxed);
        g_tel.matched_bytes.fetch_add(guest_bytes, std::memory_order_relaxed);
        if (immutable) {
            g_tel.immutable_images.fetch_add(1, std::memory_order_relaxed);
            g_tel.immutable_bytes.fetch_add(guest_bytes, std::memory_order_relaxed);
        }
    } else {
        g_tel.unmatched_images.fetch_add(1, std::memory_order_relaxed);
        g_tel.unmatched_bytes.fetch_add(guest_bytes, std::memory_order_relaxed);
    }
}

void NoteImageUnregistered(bool matched, bool immutable, u64 guest_bytes) {
    if (matched) {
        g_tel.matched_images.fetch_sub(1, std::memory_order_relaxed);
        g_tel.matched_bytes.fetch_sub(guest_bytes, std::memory_order_relaxed);
        if (immutable) {
            g_tel.immutable_images.fetch_sub(1, std::memory_order_relaxed);
            g_tel.immutable_bytes.fetch_sub(guest_bytes, std::memory_order_relaxed);
        }
    } else {
        g_tel.unmatched_images.fetch_sub(1, std::memory_order_relaxed);
        g_tel.unmatched_bytes.fetch_sub(guest_bytes, std::memory_order_relaxed);
    }
}

void NoteImmutableCleared(u64 guest_bytes) {
    g_tel.immutable_images.fetch_sub(1, std::memory_order_relaxed);
    g_tel.immutable_bytes.fetch_sub(guest_bytes, std::memory_order_relaxed);
}

void NoteCpuWriteOnImmutable(bool still_live, u64 addr, u64 size, u64 img_addr, u64 img_size,
                             u8 bind_flags, u8 dim, u8 flags39, u8 flags3a, u32 width, u32 height,
                             u32 fmt, u32 tile) {
    if (still_live) {
        g_tel.cpu_writes_live.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_tel.cpu_writes_after_release.fetch_add(1, std::memory_order_relaxed);
    }
    const u32 idx = g_write_samples.fetch_add(1, std::memory_order_relaxed);
    if (idx < 24) {
        std::printf(
            "Tex layer: CPU write %s on immutable img %#llx+%#llx (write %#llx+%#llx) "
            "%ux%u fmt=%u tile=%u dim=%u f39=%#x f3a=%#x bind=%#x\n",
            still_live ? "WHILE_LIVE" : "AFTER_RELEASE", (unsigned long long)img_addr,
            (unsigned long long)img_size, (unsigned long long)addr, (unsigned long long)size,
            width, height, fmt, tile, unsigned(dim), unsigned(flags39), unsigned(flags3a),
            unsigned(bind_flags));
    }
}

void NoteGpuWriteOnImmutable(const char* kind, u64 addr, u64 size, u8 bind_flags, u8 dim) {
    g_tel.gpu_writes_immutable.fetch_add(1, std::memory_order_relaxed);
    const u32 idx = g_gpu_write_samples.fetch_add(1, std::memory_order_relaxed);
    if (idx < 24) {
        std::printf("Tex layer: GPU %s on immutable img %#llx+%#llx dim=%u bind=%#x\n", kind,
                    (unsigned long long)addr, (unsigned long long)size, unsigned(dim),
                    unsigned(bind_flags));
    }
}

void NotePromptRelease(u64 guest_bytes, bool immutable) {
    g_tel.prompt_releases.fetch_add(1, std::memory_order_relaxed);
    g_tel.prompt_release_bytes.fetch_add(guest_bytes, std::memory_order_relaxed);
    if (!immutable) {
        g_tel.non_imm_prompt_releases.fetch_add(1, std::memory_order_relaxed);
        g_tel.non_imm_prompt_release_bytes.fetch_add(guest_bytes, std::memory_order_relaxed);
    }
}

void NoteWatcherSkipped() {
    g_tel.watchers_skipped.fetch_add(1, std::memory_order_relaxed);
}

void NoteStaleGenDetected() {
    g_tel.stale_gen_detected.fetch_add(1, std::memory_order_relaxed);
}

void MaybeReport() {
    if (!Enabled() || !g_report_stats) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    std::unique_lock lock{g_report_mutex, std::try_to_lock};
    if (!lock.owns_lock()) {
        return;
    }
    if (g_last_report.time_since_epoch().count() != 0 &&
        now - g_last_report < std::chrono::seconds(5)) {
        return;
    }
    g_last_report = now;

    const auto st = g_registry.Stats();
    const u64 matched = g_tel.matched_images.load(std::memory_order_relaxed);
    const u64 unmatched = g_tel.unmatched_images.load(std::memory_order_relaxed);
    const u64 total_img = matched + unmatched;
    const u64 imm_img = g_tel.immutable_images.load(std::memory_order_relaxed);
    const u64 matched_b = g_tel.matched_bytes.load(std::memory_order_relaxed);
    const u64 unmatched_b = g_tel.unmatched_bytes.load(std::memory_order_relaxed);
    const u64 total_b = matched_b + unmatched_b;
    const u64 imm_b = g_tel.immutable_bytes.load(std::memory_order_relaxed);

    const double match_pct = total_img ? (100.0 * double(matched) / double(total_img)) : 0.0;
    const double imm_pct = total_img ? (100.0 * double(imm_img) / double(total_img)) : 0.0;
    const double imm_b_pct = total_b ? (100.0 * double(imm_b) / double(total_b)) : 0.0;
    const double match_b_pct = total_b ? (100.0 * double(matched_b) / double(total_b)) : 0.0;

    std::array<u64, 8> tm_c{};
    std::array<double, 8> tm_mb{};
    for (size_t i = 0; i < 8; ++i) {
        tm_c[i] = g_tel.imm_tile_mip_count[i].load(std::memory_order_relaxed);
        tm_mb[i] = double(g_tel.imm_tile_mip_bytes[i].load(std::memory_order_relaxed)) /
                   (1024.0 * 1024.0);
    }

    std::printf(
        "Tex layer: dev_tex live=%llu (imm=%llu, %.1f MiB / %.1f MiB), "
        "reg=%llu unreg=%llu srv=%llu unmatch_rel=%llu mismatch=%llu diff=%llu | "
        "images=%llu matched=%llu (%.1f%%) imm=%llu (%.1f%%) | "
        "bytes=%.1f MiB matched=%.1f MiB (%.1f%%) imm=%.1f MiB (%.1f%%) | "
        "cpu_w_live=%llu cpu_w_after=%llu gpu_w_imm=%llu | "
        "skip_watch=%llu prompt_rel=%llu (%.1f MiB) stale=%llu pend_drop=%llu | "
        "imm_tile[1m/>1m] lin=%llu(%.1fM)/%llu(%.1fM) t1d=%llu(%.1fM)/%llu(%.1fM) "
        "t2d=%llu(%.1fM)/%llu(%.1fM) oth=%llu(%.1fM)/%llu(%.1fM)%s "
        "| non_imm_rel=%llu (%.1f MiB) pend=%llu\n",
        (unsigned long long)st.live_dev_tex, (unsigned long long)st.live_immutable,
        double(st.live_immutable_bytes) / (1024.0 * 1024.0),
        double(st.live_bytes) / (1024.0 * 1024.0),
        (unsigned long long)st.registered_total, (unsigned long long)st.unregistered_total,
        (unsigned long long)st.srv_calls, (unsigned long long)st.unmatched_releases,
        (unsigned long long)st.addr_mismatch_ignored,
        (unsigned long long)g_tel.srv_addr_diff.load(std::memory_order_relaxed),
        (unsigned long long)total_img, (unsigned long long)matched, match_pct,
        (unsigned long long)imm_img, imm_pct, double(total_b) / (1024.0 * 1024.0),
        double(matched_b) / (1024.0 * 1024.0), match_b_pct, double(imm_b) / (1024.0 * 1024.0),
        imm_b_pct, (unsigned long long)g_tel.cpu_writes_live.load(std::memory_order_relaxed),
        (unsigned long long)g_tel.cpu_writes_after_release.load(std::memory_order_relaxed),
        (unsigned long long)g_tel.gpu_writes_immutable.load(std::memory_order_relaxed),
        (unsigned long long)g_tel.watchers_skipped.load(std::memory_order_relaxed),
        (unsigned long long)g_tel.prompt_releases.load(std::memory_order_relaxed),
        double(g_tel.prompt_release_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
        (unsigned long long)g_tel.stale_gen_detected.load(std::memory_order_relaxed),
        (unsigned long long)st.pending_dropped,
        (unsigned long long)tm_c[0], tm_mb[0], (unsigned long long)tm_c[1], tm_mb[1],
        (unsigned long long)tm_c[2], tm_mb[2], (unsigned long long)tm_c[3], tm_mb[3],
        (unsigned long long)tm_c[4], tm_mb[4], (unsigned long long)tm_c[5], tm_mb[5],
        (unsigned long long)tm_c[6], tm_mb[6], (unsigned long long)tm_c[7], tm_mb[7],
        [&]() -> const char* {
            if (!NativeEnabled()) {
                return "";
            }
            static char nbuf[256];
            std::snprintf(
                nbuf, sizeof(nbuf),
                " | native_img=%llu native_bytes=%.1fM saved_guest=%.1fM up=%llu(pre=%llu,lin=%llu) "
                "fb=%llu gpu_w=%llu sent_live=%llu",
                (unsigned long long)g_tel.native_live_images.load(std::memory_order_relaxed),
                double(g_tel.native_live_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                double(g_tel.native_saved_guest_bytes.load(std::memory_order_relaxed)) /
                    (1024.0 * 1024.0),
                (unsigned long long)g_tel.native_uploads.load(std::memory_order_relaxed),
                (unsigned long long)g_tel.native_pretiled.load(std::memory_order_relaxed),
                (unsigned long long)g_tel.native_linear_sub.load(std::memory_order_relaxed),
                (unsigned long long)g_tel.native_fallbacks.load(std::memory_order_relaxed),
                (unsigned long long)g_tel.native_gpu_writes.load(std::memory_order_relaxed),
                (unsigned long long)g_arena.LiveCount());
            return nbuf;
        }(),
        (unsigned long long)g_tel.non_imm_prompt_releases.load(std::memory_order_relaxed),
        double(g_tel.non_imm_prompt_release_bytes.load(std::memory_order_relaxed)) /
            (1024.0 * 1024.0),
        (unsigned long long)st.pending_count);
}

} // namespace BbTexLayer
