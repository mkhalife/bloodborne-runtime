// bbport: the pipelines the ahead-of-time compile builds. The game chooses a pipeline's state at
// draw time; the planner knows the engine's rules for it (a model pass's targets, the formats and
// blends of the other passes, the vertex layouts) and adds what this player's sessions have drawn,
// kept in their cache. The pairs of shaders come from the game's files. No backend's objects here:
// the same plan serves any backend. Nothing here is shipped.
#pragma once

#include <array>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <span>
#include <vector>

#include "video_core/renderer_vulkan/vk_pipeline_key.h"
#include "video_core/renderer_vulkan/vk_shader_scan.h"

namespace Vulkan {

/// Compact per-binding format/type spec stored inside a compute sentinel's `key` bytes.
struct ComputeBinding {
    u16 stride{};
    u8 data_format{};
    u8 num_format{};
    u16 swizzle{};
    u8 image_type{};
    u8 pad{};
};

/// Exact compute binding spec recorded in pipelines-seen.bin so `seen` mode translates only the
/// compute forms that actually ran instead of sweeping speculative format/image combinations.
struct ComputeSeenSpec {
    static constexpr size_t MaxBindings = 16;
    u8 magic{}; ///< 1 when populated from live binding state; 0 for legacy hash-only entries
    u8 num_buffers{};
    u8 num_images{};
    u8 pad[5]{};
    u64 cubes_mask{};
    std::array<ComputeBinding, MaxBindings> buffers{};
    std::array<ComputeBinding, MaxBindings> images{};
};
static_assert(sizeof(ComputeBinding) == 8);
static_assert(sizeof(ComputeSeenSpec) == 272);
static_assert(sizeof(ComputeSeenSpec) <=
              sizeof(GraphicsPipelineKey) - offsetof(GraphicsPipelineKey, vertex_buffer_formats));

/// One pipeline by its programs (0: no pixel shader). `key`'s stage hashes are not used, except
/// a tessellated draw's: its hull and domain programs (`vertex` is then its local program). A
/// compute sentinel has `vertex == 0` and `pixel` set to the compute program's hash, with an
/// optional ComputeSeenSpec packed at `offsetof(GraphicsPipelineKey, vertex_buffer_formats)`.
struct AheadPipeline {
    u64 vertex{};
    u64 pixel{};
    GraphicsPipelineKey key{};
};

/// True when `p` records a seen compute program rather than a graphics pipeline.
constexpr bool IsCompute(const AheadPipeline& p) noexcept {
    return p.vertex == 0 && p.pixel != 0;
}

inline void WriteComputeSpec(AheadPipeline& p, u64 pgm_hash, const ComputeSeenSpec& spec) noexcept {
    p = {};
    p.vertex = 0;
    p.pixel = pgm_hash;
    std::memcpy(reinterpret_cast<char*>(&p.key) +
                    offsetof(GraphicsPipelineKey, vertex_buffer_formats),
                &spec, sizeof(spec));
}

inline ComputeSeenSpec ReadComputeSpec(const AheadPipeline& p) noexcept {
    ComputeSeenSpec spec{};
    std::memcpy(&spec,
                reinterpret_cast<const char*>(&p.key) +
                    offsetof(GraphicsPipelineKey, vertex_buffer_formats),
                sizeof(spec));
    return spec;
}

/// A tessellated draw's programs, as the file names pair them.
struct TessStages {
    u64 local{}, hull{}, domain{};
    auto operator<=>(const TessStages&) const = default;
};
/// Every local, hull and domain program set the game's files give.
std::vector<TessStages> TessellationSets(const ShaderScan& scan);

/// Adds a pipeline a session built or loaded to the player's list, once.
void NotePipeline(const std::filesystem::path& path, const AheadPipeline& pipeline);
/// Merges entries from `src` into `dst` (skipping duplicates); returns how many were added.
size_t MergeNotedPipelines(const std::filesystem::path& dst, const std::filesystem::path& src);
/// The player's list; empty when it is missing or from another version.
std::vector<AheadPipeline> ReadNotedPipelines(const std::filesystem::path& path);
/// How many different states `seen` holds.
u32 CountStates(std::span<const AheadPipeline> seen);
/// Every pair the files give, with the rules' states and formats and those `seen` shows.
std::vector<AheadPipeline> PlanPipelines(const ShaderScan& scan, std::span<const AheadPipeline> seen);
/// Prints how many of `seen` the rules alone plan (BB_PIPELINE_PLAN_CHECK).
void CheckPlan(const ShaderScan& scan, std::span<const AheadPipeline> seen);

} // namespace Vulkan
