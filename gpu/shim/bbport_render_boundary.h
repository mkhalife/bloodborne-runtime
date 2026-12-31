// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: the engine's render boundary (N6, docs/NATIVE_RENDERER.md). For now it only
// observes (BB_RENDER_BOUNDARY=observe): CoreGraphics2's draw methods record the draw state they
// are given and tag the draw's packet with a NOP naming the record; the packet reader compares the
// record with the registers it decoded. Nothing is drawn differently.
#pragma once

#include <cstdint>

namespace AmdGpu {
union Regs;
struct RegDirty;
struct ComputeProgram;
}
namespace Vulkan {
struct PreparedDraw;
}
namespace Shader {
struct Info;
enum class HwStage : std::uint32_t;
}

namespace BbRenderBoundary {

/// Installs the hooks when BB_RENDER_BOUNDARY=observe (from bbgpu_patch_image). Not with the draw
/// census, which hooks the same functions.
void PatchImage(unsigned char* image, std::uint64_t size);

/// Whether draws are observed (the packet reader's test before ObserveDraw).
bool Observing();

/// Stage 5B (BB_RENDER_BOUNDARY=direct-check): whether direct-draw equivalence checking is active.
bool DirectCheck();

/// Stage 5C (BB_RENDER_BOUNDARY=direct): whether direct draw/dispatch submission is active.
bool DirectMode();

/// Result of applying a TagDirectDraw record directly into AmdGpu::Regs.
struct DirectDrawApplyInfo {
    bool valid = false;
    bool indexed = false;
    bool indirect = false;
    std::uint32_t dirty = 0xffffffffu;
    std::uint32_t index_offset = 0;
    std::uint64_t indirect_args_addr = 0;
    std::uint32_t indirect_data_offset = 0;
    std::uint32_t indirect_base_vtx_loc = 0;
};

/// Result of applying a TagDirectDispatch record directly into ComputeProgram dims.
struct DirectDispatchApplyInfo {
    bool valid = false;
    bool indirect = false;
    std::uint64_t indirect_args_addr = 0;
    std::uint32_t indirect_data_offset = 0;
};

/// Stage 5C (GPU thread): read DirectDrawRecord for `nop`, apply its dirty blocks directly to
/// `regs` and `pipe_dirty` (and extents), and bind its embedded CompactFlatSnapshot for GpuStageFlat.
/// Applies register updates even when the draw is later skipped by predication (matching GCN).
DirectDrawApplyInfo ApplyDirectDraw(const void* nop, AmdGpu::Regs& regs,
                                    AmdGpu::RegDirty& pipe_dirty, std::uint32_t* cb_extents,
                                    std::uint32_t& db_extent_raw);

/// Stage 5C (GPU thread): read DirectDispatchRecord for `nop`, apply direct dimensions (if not
/// indirect), and return dispatch invocation info.
DirectDispatchApplyInfo ApplyDirectDispatch(const void* nop, std::uint32_t& dim_x,
                                            std::uint32_t& dim_y, std::uint32_t& dim_z);

/// Stage 5C (draw-prep worker): clear any pending tag when encountering TagDirectDraw/Dispatch.
void WorkerClearTag();

/// The first payload dword of the NOP that tags a draw (a value libGnm's own NOPs do not use).
constexpr std::uint32_t TagPayload = 0x424e3600;
/// Stage 5B/5C: NOP tags for DirectDrawRecord and DirectDispatchRecord.
constexpr std::uint32_t TagDirectDraw = 0x424e3601;
constexpr std::uint32_t TagDirectDispatch = 0x424e3602;

/// The packet reader, at a NOP whose payload starts with TagPayload/TagDirectDraw/TagDirectDispatch:
/// the draw or dispatch after it is tagged.
void NoteTag(const void* nop);

/// The packet reader, at a draw packet in the game's own command buffer, with the registers it
/// draws with. `indexed`: DrawIndex2 or DrawIndexOffset2; `index_offset`: DrawIndexOffset2's first
/// index (0 otherwise); `indirect`: the counts are in memory. `prepared`: the draw-preparation
/// worker's resources for the draw (null if none), valid when ready and its register checksum is
/// `reg_checksum`. `cb_extents` / `db_extent_raw`: optional Liverpool last_cb_extent[8].raw /
/// last_db_extent.raw (used by Stage 5B direct-check).
void ObserveDraw(const void* packet, const AmdGpu::Regs& regs, bool indexed, std::uint32_t index_offset,
                 bool indirect, const Vulkan::PreparedDraw* prepared, std::uint64_t reg_checksum,
                 const std::uint32_t* cb_extents = nullptr, std::uint32_t db_extent_raw = 0);
/// Clears the GPU thread's current draw record (for draw packets not tagged by ObserveDraw).
void ClearGpuDraw();

/// N2.3 (BB_RENDER_BOUNDARY=flat or flat-check): whether the draw-preparation workers read the
/// boundary's records.
bool FlatModeOn();
/// A draw-preparation worker, at a NOP tag and then at each draw packet it prepares.
void WorkerNoteTag(const void* nop);
void WorkerDraw(const void* packet);
/// flat: the stage's flattened user data written from the draw state, without the walker; false
/// when the draw has no record, its program no complete slot map, or a resource no sharp there.
bool WorkerFlat(const void* program, Shader::Info& info, Shader::HwStage stage);
/// flat-check, after the walker: fills a second buffer from the draw state and compares the
/// sharps each gives.
void WorkerCheckFlat(const void* program, Shader::Info& info, Shader::HwStage stage);
/// flat, on the GPU thread checking a prepared stage the worker filled: the same fill from the
/// draw's record (kept by ObserveDraw), into `info`'s flattened user data; false without one.
bool GpuFlat(const void* program, Shader::Info& info, Shader::HwStage stage);

/// N2.4, compute passes. The packet reader, at a dispatch packet in the game's own command buffer:
/// a tag before it names the record of its compute state (CG::ResourceBinder::commitCompute).
void ObserveDispatch(const void* packet);
/// Clears the GPU thread's current compute record (for untagged async-compute dispatches).
void ClearGpuCompute();
/// flat, on the GPU thread selecting a graphics or compute stage's program: its flattened user
/// data written from the engine's draw/compute state without the walker; false without a record,
/// walker, or complete plan.
bool GpuStageFlat(const void* program, Shader::Info& info, Shader::HwStage stage);
/// After the walker: the program's slot map learnt from the draw/dispatch (until it has a plan),
/// and with flat-check the fill compared.
void LearnGpuStage(const void* program, Shader::Info& info, Shader::HwStage stage);

struct GpuDirectPipeKeys {
    std::uint64_t prog_key = 0;
    std::uint64_t rast_key = 0;
    std::uint64_t blend_key = 0;
    std::uint64_t ds_key = 0;
    std::uint64_t rt_dt_key = 0;
    std::uint64_t vs_sig = 0;
    std::uint64_t ps_sig = 0;
};
bool GetGpuDirectPipeKeys(GpuDirectPipeKeys& out);
bool GetGpuCompactTexPtrs(int stage_idx, std::uint64_t& out_plan_id, const std::uint64_t*& out_ptrs,
                          std::uint32_t& out_count);
DirectDispatchApplyInfo ApplyDirectDispatchProgram(const void* nop,
                                                   AmdGpu::ComputeProgram* cs_program,
                                                   std::uint32_t& dim_x, std::uint32_t& dim_y,
                                                   std::uint32_t& dim_z);
void ObserveDispatchProgram(const void* packet, const AmdGpu::ComputeProgram* cs_program);

} // namespace BbRenderBoundary
