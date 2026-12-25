// SPDX-License-Identifier: GPL-2.0-or-later
// From Wooloomooloo2/bloodborne_mac_port (78b59f5, GPL-2.0-or-later), adapted to bloodborne-runtime.
// bbport: Metal back end "shadow" builder (BB_METAL_SHADOW=1, and always with BB_METAL_FRAME=1) (docs/DESIGN_METAL_BACKEND.md, M1). With BB_METAL_SHADOW=1
// in the arm64 GPU host, every pipeline the Vulkan path creates is also built as a Metal pipeline
// state (renderer_metal/mtl_shadow.mm) and the results are counted; nothing draws with them.
// Everywhere else these are no-ops.

#pragma once

#include <array>
#include <span>
#include <string>
#include <tuple>
#include <vector>
#include "common/types.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace Vulkan {
struct GraphicsPipelineKey;
struct ComputePipelineKey;
} // namespace Vulkan

namespace MetalShadow {

/// One vertex attribute as the Vulkan pipeline declares it (GraphicsPipeline::GetVertexInputs).
struct VertexInput {
    u32 location{};
    bool per_instance{};
    u32 divisor{1};
};

#ifdef BB_METAL_BACKEND
bool Enabled();
/// The SPIR-V a Vulkan shader module was made from (CompileSPV).
void RegisterModule(vk::ShaderModule module, std::span<const u32> spirv);
/// The module is gone: its SPIR-V by handle goes (the compiled forms stay with the content
/// cache, which the Metal pipelines point into).
void ForgetModule(vk::ShaderModule module);
/// A graphics pipeline the Vulkan path built; `modules`/`has_stage` are indexed by SwStage.
/// `pipeline`: the Vulkan pipeline, so the Metal frame path finds the Metal one for it.
void Graphics(const Vulkan::GraphicsPipelineKey& key, std::span<const vk::ShaderModule> modules,
              std::span<const bool> has_stage, std::span<const VertexInput> inputs,
              bool aux_fragment, vk::Pipeline pipeline);
void Compute(const Vulkan::ComputePipelineKey& key, vk::ShaderModule module, vk::Pipeline pipeline);
/// Builds a pipeline into Metal's own cache and keeps nothing unless `to_archive` is set (the
/// ahead-of-time compile).
/// `to_archive`: also record its descriptor for FinishWarmArchive().
/// `why`, when given, receives the reason a pipeline could not be built.
bool Warm(const Vulkan::GraphicsPipelineKey& key, std::span<const vk::ShaderModule> modules,
          std::span<const bool> has_stage, std::span<const VertexInput> inputs,
          std::string* why = nullptr, bool to_archive = false);
bool WarmCompute(vk::ShaderModule module, bool to_archive = false);
void BeginWarmArchive();
bool FinishWarmArchive(bool complete = true);
/// Protects a loaded warm archive from being overwritten by play flushes during a skipped-warm-up
/// session (newly noted pipelines are merged on the next warm-up launch; unnoted geometry and
/// fixed-quad pipelines wait for a later warm-up).
void SetWarmArchiveProtected(bool protected_);
bool ArchiveEnabled();
u64 ArchiveDescriptorCount();
/// Drains shader prefetch threads and removes Metal shader modules no longer referenced by any
/// live Vulkan shader handle or live PsoCache pipeline entry. Returns how many modules were pruned
/// (0 without pruning if DrainPrefetch() times out after 10 s without progress).
size_t PruneWarmModules();
/// Around the game pipelines' vkCreate*Pipelines: the layer's generic translation skips them.
struct GameBuildScope {
    GameBuildScope();
    ~GameBuildScope();
};
#else
struct GameBuildScope {};
inline bool Enabled() {
    return false;
}
inline void RegisterModule(vk::ShaderModule, std::span<const u32>) {}
inline void ForgetModule(vk::ShaderModule) {}
inline void Graphics(const Vulkan::GraphicsPipelineKey&, std::span<const vk::ShaderModule>,
                     std::span<const bool>, std::span<const VertexInput>, bool, vk::Pipeline) {}
inline void Compute(const Vulkan::ComputePipelineKey&, vk::ShaderModule, vk::Pipeline) {}
inline bool Warm(const Vulkan::GraphicsPipelineKey&, std::span<const vk::ShaderModule>,
                 std::span<const bool>, std::span<const VertexInput>, std::string* = nullptr,
                 bool = false) {
    return false;
}
inline bool WarmCompute(vk::ShaderModule, bool = false) {
    return false;
}
inline void BeginWarmArchive() {}
inline bool FinishWarmArchive(bool = true) {
    return false;
}
inline void SetWarmArchiveProtected(bool) {}
inline bool ArchiveEnabled() {
    return false;
}
inline u64 ArchiveDescriptorCount() {
    return 0;
}
inline size_t PruneWarmModules() {
    return 0;
}
#endif

} // namespace MetalShadow
