// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: PS4 engine texture lifetime layer (Layer C, docs/layers/textures-memory.md).
// Modes via BB_TEX_LAYER:
//   1 / on    (default on macOS/desktop): hooks SRV creation and DeviceTexture destruction, skips
//             page write watchers for verified EngineImmutable textures, and drains engine-released
//             textures promptly on the GPU thread.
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
};

/// Installs the guest hooks when BB_TEX_LAYER is observe or 1 (from bbgpu_patch_image).
void PatchImage(unsigned char* image, std::uint64_t size);

bool Enabled() noexcept;
bool Active() noexcept;

/// Looks up active engine texture(s) covering [addr, addr + size).
BbTexLayerCore::LookupResult LookupCovering(std::uint64_t addr, std::uint64_t size);

/// Lock-free release epoch incremented whenever a DeviceTexture is destroyed.
std::uint64_t ReleaseEpoch() noexcept;

/// Lock-free check for queued engine releases.
bool HasPendingReleases() noexcept;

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
void NotePromptRelease(std::uint64_t guest_bytes);
void NoteWatcherSkipped();
void NoteStaleGenDetected();

/// Periodically prints summary stats (at most every 5 s when BB_TEX_LAYER != off).
void MaybeReport();

} // namespace BbTexLayer
