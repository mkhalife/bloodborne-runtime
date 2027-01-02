// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: PS4 engine texture lifetime layer (Layer C, docs/layers/textures-memory.md).
// Modes via BB_TEX_LAYER:
//   1 / on    (default on macOS/desktop): hooks SRV creation and DeviceTexture destruction, skips
//             page write watchers for verified EngineImmutable textures, and drains engine-released
//             textures promptly on the GPU thread.
//   native:   opt-in; also uploads verified immutable 2D textures directly to MTLStorageModePrivate
//             via a pure-virtual sentinel VA arena so they no longer occupy guest RAM.
//   0 / off   (default on iOS pending device A/B): disabled.
//   observe:  keeps write watchers active and logs live match % and post-upload CPU/GPU writes.
#pragma once

#include "bbport_tex_layer_core.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace BbTexLayer {

enum class Mode : std::uint8_t {
    Off = 0,
    Observe = 1,
    Active = 2,
    Native = 3,
};

struct NativeSubresource {
    const void* data = nullptr;
    std::uint32_t row_pitch = 0;
    std::uint32_t slice_pitch = 0;
};

struct NativeMipLayout {
    std::uint32_t size = 0;
    std::uint32_t pitch = 0;
    std::uint32_t height = 0;
    std::uint64_t offset = 0;
};

struct NativeUploadSpec {
    std::uint32_t vk_format = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t mip_count = 0;
    std::uint32_t layer_count = 0;
    std::uint32_t bpe = 0;
    bool is_block = false;
    bool pre_tiled = false;
    bool is_thin1d = false;
    const NativeSubresource* subresources = nullptr;
    const std::uint8_t* pre_tiled_base = nullptr;
    std::size_t pre_tiled_size = 0;
    NativeMipLayout mips[16]{};
};

struct NativeUploadResult {
    void* mtl_texture = nullptr;
    std::uint64_t size_bytes = 0;
    std::uint64_t guest_saved_bytes = 0;
    std::uint32_t vk_format = 0;
    std::uint32_t levels = 0;
    std::uint32_t layers = 0;
    std::uint8_t prompt_icon = 0;
    std::uint8_t prompt_atlas = 0;
};

/// Uploads a verified immutable 2D texture directly to MTLStorageModePrivate (ObjC++ helper).
NativeUploadResult UploadNativeMetalTexture(const NativeUploadSpec& spec);

/// Retries native uploads that were deferred with MTLCommandBufferErrorNotPermitted when the
/// app transitioned into the background. Safe to call on foreground transitions.
void RetryPendingUploads();

/// Installs the guest hooks when BB_TEX_LAYER is observe, 1, or native (from bbgpu_patch_image).
void PatchImage(unsigned char* image, std::uint64_t size);

bool Enabled() noexcept;
bool Active() noexcept;
bool NativeEnabled() noexcept;

/// True when `addr` falls inside the synthetic VA arena for engine-owned native Metal textures.
bool IsSentinelAddr(std::uint64_t addr) noexcept;

/// Transfers ownership of an unadopted pre-populated MTLTexture (retained) for a sentinel VA.
/// Accepts subset mip/layer requests and compatible same-element-size cross-format views.
NativeUploadResult TakeNativeTexture(std::uint64_t sentinel_va, std::uint32_t width,
                                     std::uint32_t height, std::uint32_t levels,
                                     std::uint32_t layers, std::uint32_t vk_format,
                                     std::uint32_t bpe, bool is_block);

/// Releases any still-unadopted MTLTexture and returns the sentinel VA range to the arena.
void ReleaseNativeTexture(std::uint64_t sentinel_va);

/// Records an unexpected GPU write targeting a native sentinel texture.
void NoteNativeGpuWrite(const char* kind, std::uint64_t addr, std::uint64_t size);

/// Looks up active engine texture(s) covering [addr, addr + size).
BbTexLayerCore::LookupResult LookupCovering(std::uint64_t addr, std::uint64_t size);

/// Lock-free release epoch incremented whenever a DeviceTexture is destroyed.
std::uint64_t ReleaseEpoch() noexcept;

/// Lock-free check for queued engine releases.
bool HasPendingReleases() noexcept;

/// Lock-free count of queued engine releases.
std::size_t PendingReleaseCount() noexcept;

/// Moves up to `max_count` pending releases into `out`.
std::size_t DrainPendingReleases(std::vector<BbTexLayerCore::PendingRelease>& out,
                                 std::size_t max_count);

/// Telemetry counters.
void NoteImageRegistered(bool matched, bool immutable, std::uint64_t guest_bytes);
void NoteImageUnregistered(bool matched, bool immutable, std::uint64_t guest_bytes);
void NoteImmutableCleared(std::uint64_t guest_bytes);
void NoteCpuWriteOnImmutable(bool still_live, std::uint64_t addr, std::uint64_t size,
                             std::uint64_t img_addr, std::uint64_t img_size,
                             std::uint8_t bind_flags, std::uint8_t dim, std::uint8_t flags39,
                             std::uint8_t flags3a, std::uint32_t width, std::uint32_t height,
                             std::uint32_t fmt, std::uint32_t tile);
void NoteGpuWriteOnImmutable(const char* kind, std::uint64_t addr, std::uint64_t size,
                             std::uint8_t bind_flags, std::uint8_t dim);
void NotePromptRelease(std::uint64_t guest_bytes, bool immutable = true);
void NoteWatcherSkipped();
void NoteStaleGenDetected();
void SetCurrentGpuTick(std::uint64_t tick);

/// Periodically prints summary stats (at most every 5 s when BB_TEX_LAYER != off).
void MaybeReport();

} // namespace BbTexLayer

#ifdef __cplusplus
extern "C" {
#endif
/// C entry point invoked by the iOS lifecycle observer on UISceneWillEnterForegroundNotification.
void bb_tex_layer_retry_pending_uploads(void);
#ifdef __cplusplus
}
#endif
