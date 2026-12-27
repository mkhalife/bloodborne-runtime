// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_tex_layer.h"
#include "bbport_guest_code_hooks.h"

#include "video_core/amdgpu/resource.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#if defined(__APPLE__)
#include <TargetConditionals.h>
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

#if defined(__APPLE__) && TARGET_OS_IPHONE
constexpr Mode DefaultMode = Mode::Off;
#else
constexpr Mode DefaultMode = Mode::Active;
#endif
Mode g_mode = DefaultMode;
bool g_report_stats = false;
std::atomic<bool> g_hooks_installed{false};
BbTexLayerCore::Registry g_registry;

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
    std::atomic<u64> watchers_skipped{0};
    std::atomic<u64> stale_gen_detected{0};
    std::atomic<u64> srv_null_or_non_tex{0};
    std::atomic<u64> srv_addr_diff{0};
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
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0) {
        return Mode::Active;
    }
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) {
        return Mode::Off;
    }
    if (std::strcmp(env, "observe") == 0) {
        return Mode::Observe;
    }
    std::printf("Tex layer: unknown BB_TEX_LAYER='%s' (expected 0, observe, or 1); using default\n",
                env);
    return DefaultMode;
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
    const bool record_release = (g_mode == Mode::Active);
    g_registry.Unregister(r->rdi, record_release);
}

} // namespace

void PatchImage(unsigned char* image, u64 size) {
    g_mode = ParseModeEnv();
    if (g_mode == Mode::Off || !image) {
        return;
    }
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
    g_hooks_installed.store(true, std::memory_order_release);
    const char* ts = std::getenv("BB_TEX_LAYER_STATS");
    const char* fs = std::getenv("BB_FRAME_STATS");
    g_report_stats = (g_mode == Mode::Observe) || (ts && ts[0] && ts[0] != '0') ||
                     (fs && fs[0] && fs[0] != '0');
    std::printf("Tex layer: %s (hooks installed at %#llx, %#llx, %#llx)\n",
                g_mode == Mode::Observe ? "observe" : "active",
                (unsigned long long)SrvWriteOffset, (unsigned long long)DevTexDtorOffset,
                (unsigned long long)DevTexDelDtorOffset);
}

bool Enabled() noexcept {
    return g_mode != Mode::Off && g_hooks_installed.load(std::memory_order_acquire);
}

bool Active() noexcept {
    return g_mode == Mode::Active && g_hooks_installed.load(std::memory_order_acquire);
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

std::size_t DrainPendingReleases(std::vector<BbTexLayerCore::PendingRelease>& out,
                                 std::size_t max_count) {
    if (!Active()) {
        return 0;
    }
    return g_registry.DrainPendingReleases(out, max_count);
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

void NotePromptRelease(u64 guest_bytes) {
    g_tel.prompt_releases.fetch_add(1, std::memory_order_relaxed);
    g_tel.prompt_release_bytes.fetch_add(guest_bytes, std::memory_order_relaxed);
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
        "t2d=%llu(%.1fM)/%llu(%.1fM) oth=%llu(%.1fM)/%llu(%.1fM)\n",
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
        (unsigned long long)tm_c[6], tm_mb[6], (unsigned long long)tm_c[7], tm_mb[7]);
}

} // namespace BbTexLayer
