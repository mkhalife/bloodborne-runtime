// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: the engine's render boundary, observing (bbport_render_boundary.h).
//
// A draw method's entry hook reads the draw state it is given (layouts: bloodborne-recomp's
// annotations/structs.h) into a pending record for its thread. libGnm's draw functions are hooked
// too: at their entry the pending record is filed under a number, and a PM4 NOP carrying that
// number is written at the command buffer's write pointer, just before the draw's packet. The
// engine copies its recorded commands into the buffers it submits, so the tag travels with the
// draw; the GPU ignores it. The packet reader runs later on the GPU thread: a tagged NOP followed
// at once by a draw packet names that draw's record.
#include "bbport_render_boundary.h"
#include "bbport_render_boundary_core.h"
#include "bbport_guest_call.h"
#include "bbport_guest_code_hooks.h"
#include "cpu/bbcpu.h"

#include "video_core/amdgpu/regs.h"
#include "video_core/amdgpu/resource.h"
#include "video_core/renderer_vulkan/vk_draw_prep.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bit>
#include <bitset>
#include <span>
#include <unordered_map>
#include <vector>

extern "C" {
typedef void (*RuntimeGnmDrawHook)(void* cmdbuf, std::uint64_t ret_addr);
void runtime_gnm_native_set_draw_hook(RuntimeGnmDrawHook hook);
int runtime_gnm_native_has_draw(std::uint64_t offset);
void runtime_engine_native_set_commit_vb_pre_hook(void (*fn)(std::uint64_t, std::uint64_t,
                                                             std::uint64_t, std::uint32_t,
                                                             std::uint32_t));
}

namespace BbRenderBoundary {
namespace {
using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;
using s32 = std::int32_t;
using s64 = std::int64_t;

enum Method : u32 { Draw, DrawIndexed, DrawInstanced, DrawIndexedInstanced, DrawIndirect, DrawIndexedIndirect, Methods };
constexpr const char* method_names[Methods] = {"draw", "drawIndexed", "drawInstanced", "drawIndexedInstanced",
                                               "drawIndirect", "drawIndexedIndirect"};
// CG::GraphicsContext's draw methods and libGnm's draw functions (annotations/functions.tsv, 1.09).
constexpr u64 method_offsets[Methods] = {0x21696c0, 0x2169780, 0x2169840, 0x2169900, 0x21699d0, 0x2169ab0};
constexpr u64 method_sizes[Methods] = {180, 189, 181, 194, 223, 226};
constexpr u64 gnm_offsets[] = {
    0x1074360, // Gnm::DrawCommandBuffer::drawIndex
    0x10741b0, // drawIndexAuto
    0x1074420, // drawIndexOffset
    0x10744d0, // drawIndirect
    0x10746f0, // drawIndexIndirect
};
constexpr u64 GnmTag = 0x100;
// N2.4: compute passes. CG::ResourceBinder::commitCompute(binder, context, CG::ComputeState*) binds a
// dispatch's resources (CG::GraphicsContext::dispatch and the surface operations reach it through
// beforeDispatch, which ends in it); a ComputeState holds one CgShaderStage at +0x1e70. libGnm's
// dispatch follows on the same thread.
constexpr u64 CommitCompute = 0x26cbe90, ComputeStage = 0x1e70;
// After its stage, a ComputeState's writable resources: 8 objects, each with its 32-byte T# (or a
// 16-byte V#) at +0x10, like a texture's (commitCompute binds them).
constexpr u64 ComputeWritable = 0x2368, WritableSharp = 0x10;
constexpr u32 WritableSlots = 8;
constexpr u64 gnm_dispatch_offsets[] = {
    0x1074c50, // Gnm::DrawCommandBuffer::dispatch
    0x1074de0, // dispatchIndirect
};
constexpr u64 ComputeTag = 0x101, GnmDispatchTag = 0x102, CommitVbTag = 0x103;
// CG::ResourceBinder::commitVertexBuffers (0x26cfcf0) is called by
// CG::ResourceBinder::commitGraphics (0x26bc320) immediately before its inlined VS+PS resource
// binding loops (Branch 2: 0x26c03fd..0x26c2069). Both functions are FNV-1a hash-verified before
// enabling bypass mode; hooking commitVertexBuffers at entry keeps commitGraphics 100% recompiled.
constexpr u64 CommitVertexBuffers = 0x26cfcf0, CommitVertexBuffersSize = 0x5d1;
constexpr u64 CommitVertexBuffersFnv1a = 0xf3c6cfd45adcfa85ull;
constexpr u64 CommitGraphicsVsPsOffset = 0x26c03f8, CommitGraphicsVsPsSize = 0x1c76;
constexpr u64 CommitGraphicsVsPsFnv1a = 0x8b5ed39a8c80e0e6ull;
// Verified against eboot.elf (.eh_frame FDE bounds) for Stage 5C direct submission:
//   CG::InputAssemblyState::apply:   0x26bba30..0x26bbb0b (size 0xdb)
//   CG::RasterizerState::apply:      0x26d3370..0x26d3966 (size 0x5f6, code ends 0x26d3965 after __stack_chk_fail)
//   CG::OutputMergerState::apply:    0x26d2230..0x26d2788 (size 0x558, includes 8-entry jump table at 0x26d2768..0x26d2787)
//   CG::GraphicsContext::dispatch:         0x21695c0..0x2169631 (size 0x71)
//   CG::GraphicsContext::dispatchIndirect: 0x2169640..0x21696b3 (size 0x73)
//   CG::GraphicsContext::draw*:            0x21696c0..0x2169b92 (sizes 180/189/181/194/223/226)
constexpr u64 InputAssemblyApply = 0x26bba30, InputAssemblyApplySize = 0xdb;
constexpr u64 InputAssemblyApplyFnv1a = 0x5b85d0ba1ca97ccfull;
constexpr u64 RasterizerApply = 0x26d3370, RasterizerApplySize = 0x5f6;
constexpr u64 RasterizerApplyFnv1a = 0x4edef2040abe43b4ull;
constexpr u64 OutputMergerApply = 0x26d2230, OutputMergerApplySize = 0x558;
constexpr u64 OutputMergerApplyFnv1a = 0x41199d0afb32455eull;
constexpr u64 DispatchOffset = 0x21695c0, DispatchSize = 0x71;
constexpr u64 DispatchFnv1a = 0xbe8671e6681c89ecull;
constexpr u64 DispatchIndirectOffset = 0x2169640, DispatchIndirectSize = 0x73;
constexpr u64 DispatchIndirectFnv1a = 0x8de8d0b99608e774ull;
// Inline compute dispatch wrappers (verified from eboot.elf):
//   0x21a2270 (size 0xa1): zeros self+0x1670 (0xb8 B), sets +0x1680=0xe, +0x1688=0x8,
//                          ctx=*(self+0x8), state=ctx+0xb730, dispatches direct.
//   0x21a2320 (size 0xa4): same wrapper preamble, dispatches indirect via args_buf+0x20.
constexpr u64 DispatchInlineOffset = 0x21a2270, DispatchInlineSize = 0xa1;
constexpr u64 DispatchInlineFnv1a = 0x18bcffccde346396ull;
constexpr u64 DispatchIndirectInlineOffset = 0x21a2320, DispatchIndirectInlineSize = 0xa4;
constexpr u64 DispatchIndirectInlineFnv1a = 0x78b370e996ce9c7cull;
constexpr u64 SelfCtxPtr = 0x8, SelfScratchOff = 0x1670, SelfScratchSize = 0xb8,
              SelfField1680 = 0x1680, SelfField1688 = 0x1688,
              CtxInlineComputeState = 0xb730;
constexpr u64 method_fnv1a[Methods] = {
    0xcb0cda7499e9f599ull, // draw
    0x1c1cd72b088f0498ull, // drawIndexed
    0x7b106189b05c9714ull, // drawInstanced
    0x655d96c5af2f72afull, // drawIndexedInstanced
    0x20ce781e307bdbc6ull, // drawIndirect
    0xf9ce362da73b26d1ull, // drawIndexedIndirect
};
// Guest helper offsets verified from draw*/dispatch* disassembly in eboot.elf:
constexpr u64 GnmCtxFlush = 0x26af700, BarrierFlush = 0x26b9850;
constexpr u64 BinderBeforeDraw = 0x26bc2e0, BinderAfterDraw = 0x26cbd50;
constexpr u64 BinderBeforeDispatch = 0x26cbe50, BinderAfterDispatch = 0x26ccf20;
constexpr u64 GnmSetIndexOffset = 0x1074040, GnmSetNumInstances = 0x1075370,
              GnmSetBaseIndirectArgs = 0x10742f0;
constexpr u64 GnmDrawIndexAuto = 0x10741b0, GnmDrawIndexOffset = 0x1074420;
constexpr u64 GnmDrawIndirect = 0x10744d0, GnmDrawIndexIndirect = 0x10746f0;
constexpr u64 GnmDispatch = 0x1074c50, GnmDispatchIndirect = 0x1074de0;
// Guest context/state sub-object offsets verified from draw*/dispatch*/GnmCtxFlush/OM::apply/Rast::apply/IA::apply:
// Note: CtxFlushPtr (0xb4b8) and CtxRollover (0xb4d8) are relative to cmdbuf (ctx + CtxCmdbuf = ctx + 0x10),
// verified in GnmCtxFlush (0x26af700: 0x10(%r13)=CommandPointer, 0xb4b8(%r13)=flush_ptr, 0xb4d8(%r13)=rollover).
constexpr u64 CtxCmdbuf = 0x10, CtxBinder = 0x50, CtxBarrier = 0xb478, CtxFlushPtr = 0xb4b8,
              CtxRollover = 0xb4d8, CtxIaState = 0xb518, CtxRastState = 0xb528, CtxOmState = 0xb558;
constexpr u64 StateMultiVpPtr = 0x1970;
// ResourceBinder offsets verified against commitGraphics Branch 2 disassembly:
//   VS dirty masks: +0x18 (tex lo), +0x20 (tex hi), +0x28 (samp/cb), +0x30 (ud), +0x38 (vs shader),
//                   +0x70 (used samp/cb; bit 31 = embedded CB), +0x648 (EUD ud bit), +0x25a8 (layout)
//   PS dirty masks: +0x1918 (tex lo), +0x1920 (tex hi), +0x1928 (samp/cb), +0x1930 (ud), +0x1970 (used samp/cb)
constexpr u64 BinderVsDirtyBase = 0x18, BinderVsShader = 0x38, BinderVsUsedSampCb = 0x70,
              BinderVsEudMask = 0x648, BinderInputLayout = 0x25a8;
constexpr u64 BinderPsDirtyBase = 0x1918, BinderPsUsedSampCb = 0x1970;
constexpr u64 ShaderHasEmbeddedCb = 0xd2;
constexpr u64 MeshDraw = 0x21d0640, MeshDrawSize = 2621; // CG::MeshRenderer::drawMesh

// CgDrawState (annotations/structs.h).
constexpr u64 Topology = 0x8, IndexBuffer = 0x10, IndexFormat = 0x18, IndexOffset = 0x1c, Stages = 0x598,
              StageSize = 0x4f8, StageShader = 0x4f0, ShaderCode = 0x108, BufferAddress = 0x20, BufferSize = 0x2c,
              BufferManaged = 0x40,
              Rasterizer = 0x240, Viewports = 0x248, Scissors = 0x3c8, Blend = 0x4d0, DepthStencil = 0x4d8,
              RenderTargets = 0x4e0, DepthTarget = 0x520, BlendColor = 0x568, DepthBounds = 0x578,
              StencilReference = 0x584, ScissorEnable = 0x15, VertexBuffers = 0x20, VertexStrides = 0x120,
              VertexOffsets = 0x1a0, StageSamplers = 0x0, StageTextures = 0x80, StageTextureSlots = 128,
              StageConstantBuffers = 0x480, TextureSharp = 0x10, ConstantBufferSize = 0x2c,
              ConstantBufferHandle = 0x18;
// The context's buffer manager, and its lookup of a buffer's GPU address from the buffer's handle
// (what CG::ResourceBinder::commitGraphics calls before initAsConstantBuffer).
constexpr u64 ContextBufferManager = 0xb3c0, BufferManagerAddressOf = 0x26ae840;
// Index and vertex buffers marked managed: another table of the context's, the same handle offset
// (CG::InputAssemblyState::apply).
constexpr u64 ContextGeometryManager = 0xb6f8, GeometryManagerAddressOf = 0x26d0ff0,
              GeometryManagerAddressOfSize = 0x93u,
              GeometryManagerAddressOfFnv1a = 0x8077ac8779eedf63ull,
              GeometryManagerKeyOffset = 0x216e1b0u,
              GeometryManagerKeySize = 0xcu,
              GeometryManagerKeyFnv1a = 0x10c27793f06c0e71ull,
              BufferHandle = 0x18;
// A render or depth target object holds libGnm's RenderTarget or DepthRenderTarget at +0x10
// (CG::OutputMergerState::apply passes that to setRenderTarget and setDepthRenderTarget); their
// CB_COLOR_BASE is the first register, DB_Z_READ_BASE the third (the address shifted by 8).
// Extent hints (CbDbExtent raw u32) verified from dcb.setRenderTarget (0x1073966) and
// dcb.setDepthRenderTarget (0x1073ac2): RenderTarget+0x18, DepthRenderTarget+0x30.
constexpr u64 GnmTarget = 0x10, ColorBase = 0x0, DepthReadBase = 0x8,
              RenderTargetExtent = 0x18, DepthTargetExtent = 0x30;
enum Stage { Vertex, Hull, Domain, Geometry, Pixel, StageCount };
// Candidate slots of a stage's images (the textures, then the writable resources) and of its
// buffers (the constant buffers, then the writable resources).
constexpr u32 ConstantBufferSlots = 14, ImageSlots = StageTextureSlots + WritableSlots,
              SrvBufferBase = ConstantBufferSlots + WritableSlots,
              BufferSlots = SrvBufferBase + StageTextureSlots;
constexpr const char* stage_names[StageCount] = {"vertex", "hull", "domain", "geometry", "pixel"};
// libGnm's command buffer: base pointer, end of space, write pointer, and flags (bit 0 = predicate).
constexpr u64 CommandBegin = 0x0, CommandEnd = 0x8, CommandPointer = 0x10, CmdbufFlags = 0x28;
// The tag: a type-3 NOP with two payload dwords, the magic and the record's number.
constexpr u32 NopTwoDwords = 0xc0011000;

struct Record {
    u64 key; // the record's number
    u32 method, topology, index_format, count, instances, base_vertex;
    bool mesh;    // made by CG::MeshRenderer::drawMesh
    bool compute; // a dispatch (N2.4): its compute stage's resources in stage[0]
    u64 index_start; // the first index's address; 0 when unknown (a managed buffer)
    u64 shader[StageCount];
    // The output state; a block the draw state leaves NULL (the engine's defaults) is not compared.
    bool has_blend, has_depth_stencil, has_rasterizer, scissor_enabled;
    u32 target_mask, blend[8], depth_stencil_control, stencil_op_control, clip_control, primitive_setup;
    u8 stencil_reference;
    float viewport[6], blend_color[4], depth_bounds[2];
    s32 scissor[4];
    u64 color_target[8], depth_target; // the targets' addresses; 0 for none
    // The resources by slot: per stage the texture and sampler objects (0: an empty slot; their
    // T#s and S#s are read on the GPU thread, as the GPU reads the binder's tables) and each
    // constant buffer's size and address; the vertex buffers' strides and addresses with their
    // offsets. Buffer addresses the engine's managers place are asked for at libGnm's draw.
    // Only the first `textures` texture slots are written (the rest are empty and left out of
    // copies: a record is 7 KB with all 128 slots of every stage, and copying it whole on each
    // filing and lookup was a tenth of the GPU thread's time).
    struct Resources {
        u64 sampler[16];
        u32 constant_buffer_size[14];
        u64 constant_buffer_address[14];
        u64 writable[WritableSlots]; // a dispatch's writable resources (objects); 0 for draws
        u32 textures;
        u64 texture[StageTextureSlots]; // last: a stage's used part is a prefix
    } stage[StageCount];
    u32 vertex_stride[32];
    u64 vertex_address[32]; // 0: an empty slot
    u64 input_layout;       // the draw state's (+0x0): it decides which slot each attribute reads
};

using BbRenderBoundaryCore::BypassRejectReason;
using BbRenderBoundaryCore::CaptureTable;
using BbRenderBoundaryCore::CompactFlagBypassedPs;
using BbRenderBoundaryCore::CompactFlagBypassedVs;
using BbRenderBoundaryCore::CompactFlagCompute;
using BbRenderBoundaryCore::CompactFlagOverflow;
using BbRenderBoundaryCore::CompactFlatSlot;
using BbRenderBoundaryCore::CompactFlatSnapshot;
using BbRenderBoundaryCore::CompactReadResult;
using BbRenderBoundaryCore::CompiledPlan;
using BbRenderBoundaryCore::DirectBlendSnapshot;
using BbRenderBoundaryCore::DirectCbWords;
using BbRenderBoundaryCore::DirectDbWords;
using BbRenderBoundaryCore::DirectDirty::All;
using BbRenderBoundaryCore::DirectCsProgSnapshot;
using BbRenderBoundaryCore::DirectCsShadowState;
using BbRenderBoundaryCore::DirectDispatchFlagHasCompact;
using BbRenderBoundaryCore::DirectDispatchFlagIndirect;
using BbRenderBoundaryCore::DirectDispatchMinFree;
using BbRenderBoundaryCore::DirectDispatchRecord;
using BbRenderBoundaryCore::DirectDispatchRing;
using BbRenderBoundaryCore::DirectDispatchSlots;
using BbRenderBoundaryCore::DirectDispatchState;
using BbRenderBoundaryCore::DirectDrawCompareResult;
using BbRenderBoundaryCore::DirectDrawFlagHasBaseVertex;
using BbRenderBoundaryCore::DirectDrawFlagHasBlend;
using BbRenderBoundaryCore::DirectDrawFlagHasClear;
using BbRenderBoundaryCore::DirectDrawFlagHasCompact;
using BbRenderBoundaryCore::DirectDrawFlagHasDepthStencil;
using BbRenderBoundaryCore::DirectDrawFlagHasRast;
using BbRenderBoundaryCore::DirectDrawFlagHasVbDirect;
using BbRenderBoundaryCore::DirectDrawFlagHasVbTable;
using BbRenderBoundaryCore::DirectDrawFlagIndexed;
using BbRenderBoundaryCore::DirectDrawFlagIndirect;
using BbRenderBoundaryCore::DirectDrawFlagInstanced;
using BbRenderBoundaryCore::DirectDrawFlagScissorEnable;
using BbRenderBoundaryCore::DirectDrawMinFree;
using BbRenderBoundaryCore::DirectDrawRecord;
using BbRenderBoundaryCore::DirectDrawRing;
using BbRenderBoundaryCore::DirectDrawSlots;
using BbRenderBoundaryCore::DirectDrawState;
using BbRenderBoundaryCore::DirectDsSnapshot;
using BbRenderBoundaryCore::DirectField;
using BbRenderBoundaryCore::DirectFieldName;
using BbRenderBoundaryCore::DirectIndirectBaseVtxLoc;
using BbRenderBoundaryCore::DirectLearnMeta;
using BbRenderBoundaryCore::DirectLearnSlot;
using BbRenderBoundaryCore::DirectPlanRejectSub;
using BbRenderBoundaryCore::DirectProgSnapshot;
using BbRenderBoundaryCore::DirectProgVbMap;
using BbRenderBoundaryCore::DirectProgWords;
using BbRenderBoundaryCore::DirectRastSnapshot;
using BbRenderBoundaryCore::DirectRegView;
using BbRenderBoundaryCore::DirectRejectReason;
using BbRenderBoundaryCore::DirectRejectReasonName;
using BbRenderBoundaryCore::DirectRtDtRejectSub;
using BbRenderBoundaryCore::DirectRtDtSnapshot;
using BbRenderBoundaryCore::DirectShadowState;
using BbRenderBoundaryCore::DirectStateCache;
using BbRenderBoundaryCore::DirectVbDescEntry;
using BbRenderBoundaryCore::DirectVbSlotRange;
using BbRenderBoundaryCore::HasDirectRingHeadroom;
using BbRenderBoundaryCore::HashStateBytes;
using BbRenderBoundaryCore::MaxDirectVbDescs;
using BbRenderBoundaryCore::MaxDirectVbDirect;
using BbRenderBoundaryCore::MaxGpuVbTableSlots;
using BbRenderBoundaryCore::FlatOverflowSlot;
using BbRenderBoundaryCore::FlatOverflowStage;
using BbRenderBoundaryCore::FlatOverflowStageView;
using BbRenderBoundaryCore::MaxCompactCbSizes;
using BbRenderBoundaryCore::MaxCompactValues;
using BbRenderBoundaryCore::PlanOp;
using BbRenderBoundaryCore::PlanOpKind;
using BbRenderBoundaryCore::StageNotReadyReason;
using BbRenderBoundaryCore::TlKeyRange;

struct Pending {
    bool valid;
    bool compact;
    bool direct;
    bool direct_is_compute;
    bool compact_cbs_resolved;
    bool saved_vs_valid;
    bool saved_ps_valid;
    TlKeyRange key_range;
    Record record;
    DirectDrawState direct_state;
    DirectDispatchState direct_dispatch;
    DirectRtDtSnapshot direct_rt_dt;
    u64 context;
    u64 constant_buffer[StageCount][14]; // the CgConstantBuffer objects, by slot
    u64 managed_index;                   // the managed index buffer's CgBuffer, and its offset
    u64 managed_index_offset;
    u64 managed_vertex[32];              // the managed vertex buffers' CgBuffers, by slot
    CompactFlatSnapshot compact_snap;
    const CompiledPlan* compact_plan[2];
    u64 compact_state;
    u64 compact_vs_shader;
    u64 compact_ps_shader;
    u64 compact_cb_ptrs[MaxCompactCbSizes];
    u8 compact_cb_pos[MaxCompactCbSizes];
    u8 compact_cb_total;
    u64 saved_binder;
    u64 saved_vs_dirty[4];
    u64 saved_ps_dirty[4];
    DirectLearnMeta learn_meta;
};
thread_local TlKeyRange tl_direct_disp_key_range;
thread_local u64 tl_direct_disp_ctx = 0;
thread_local u64 tl_direct_disp_cs_code = 0;
thread_local u64 tl_last_binder = 0;
thread_local u64 tl_last_binder_vs = 0;
thread_local u64 tl_last_binder_layout = 0;

// Records by number, in a ring; a sequence word per slot (odd while written).
constexpr std::size_t Slots = 1 << 13;
struct Slot {
    std::atomic<u32> sequence;
    Record record;
};
Slot* slots = nullptr;
FlatOverflowSlot* flat_overflow_slots = nullptr; // FlatFill/FlatBypass overflow ring (21.5 MiB)
CompactFlatSlot* compact_slots = nullptr; // FlatFill/FlatBypass L2-resident ring (4 MiB)
DirectDrawRecord* direct_draw_slots = nullptr;
DirectDispatchRecord* direct_dispatch_slots = nullptr;
DirectLearnSlot* direct_learn_slots = nullptr;
DirectDrawRing direct_draw_ring{};
DirectDispatchRing direct_dispatch_ring{};
DirectStateCache<DirectRastSnapshot, 256> direct_rast_cache;
DirectStateCache<DirectBlendSnapshot, 256> direct_blend_cache;
DirectStateCache<DirectDsSnapshot, 256> direct_ds_cache;
DirectStateCache<DirectProgSnapshot, 4096> direct_prog_cache;
DirectStateCache<DirectCsProgSnapshot, 1024> direct_cs_prog_cache;
DirectStateCache<DirectProgVbMap, 4096> direct_vb_map_cache;
DirectStateCache<DirectRtDtSnapshot, 1024> direct_rt_dt_cache;
std::mutex direct_vb_map_mutex;
std::mutex direct_cs_prog_mutex;
bool direct_cs_enabled = false; // BB_DIRECT_COMPUTE=1
GpuDirectPipeKeys gpu_direct_pipe_keys{};
bool gpu_direct_pipe_keys_valid = false;
struct DirectCheckRtDtSlot {
    std::atomic<u32> sequence{0};
    u64 key = 0;
    DirectRtDtSnapshot snap{};
};
DirectCheckRtDtSlot* direct_check_rt_dt_slots = nullptr;
alignas(16) u32 gpu_direct_vb_table[MaxGpuVbTableSlots * 4] = {};
constexpr std::size_t DirectRejectCount = static_cast<std::size_t>(DirectRejectReason::Count);
constexpr std::size_t DirectPlanRejectCount = static_cast<std::size_t>(DirectPlanRejectSub::Count);
constexpr std::size_t DirectRtDtRejectCount = static_cast<std::size_t>(DirectRtDtRejectSub::Count);
bool observing = false;
bool direct_check = false; // BB_RENDER_BOUNDARY=direct-check (Stage 5B equivalence mode)
bool direct_mode = false;  // BB_RENDER_BOUNDARY=direct (Stage 5C zero-PM4 direct submission)
bool direct_rtdt_enabled = true; // BB_DIRECT_RTDT=0 to disable DirectRtDtCache + CmdbufReset rollover
bool geom_inline_ok = false; // FNV-1a verified inline LookupGeometryBufferAddress mirror
alignas(64) std::atomic<u64> direct_next_number{1};
std::atomic<bool> direct_force_full_sync{false};
alignas(64) std::atomic<u64> direct_gpu_consumed_key{0};
alignas(64) std::atomic<u64> direct_disp_next_number{1};
alignas(64) std::atomic<u64> direct_disp_gpu_consumed_key{0};
u64 direct_gpu_last_published = 0;
u64 direct_disp_gpu_last_published = 0;
enum class DirectCsReject : std::size_t {
    NoCode = 0,
    NoPlan,
    UnsafePlan,
    NoProgCache,
    IndirectNoArgs,
    PackFail,
    NotReady,
    UnseenSig,
    RingFull,
    NoCmdRoom,
    PublishFail,
    Count,
};
constexpr std::size_t DirectCsRejectCount = static_cast<std::size_t>(DirectCsReject::Count);

struct DirectModeTally {
    std::atomic<u64> guest_draws{0};
    std::atomic<u64> guest_dispatches{0};
    std::atomic<u64> fallback_draws{0};
    std::atomic<u64> fallback_dispatches{0};
    std::atomic<u64> gpu_draws{0};
    std::atomic<u64> gpu_dispatches{0};
    std::atomic<u64> ring_miss{0};
    std::atomic<u64> disp_ring_miss{0};
    std::atomic<u64> reject[DirectRejectCount]{};
    std::atomic<u64> cs_reject[DirectCsRejectCount]{};
    std::atomic<u64> plan_reject[DirectPlanRejectCount]{};
    std::atomic<u64> rt_dt_reject[DirectRtDtRejectCount]{};
    std::atomic<u64> vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::Count)]{};
    std::atomic<u64> ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::Count)]{};
    std::atomic<u64> rtdt_cache_hit{0};
    std::atomic<u64> rtdt_cache_miss{0};
    std::atomic<u64> rtdt_reject_fc{0};
    std::atomic<u64> rtdt_rollover_hit{0};
} direct_mode_tally;
struct TlDirectStats {
    u32 tick = 0;
    u32 guest_draws = 0;
    u32 fallback_draws = 0;
    u32 reject[DirectRejectCount]{};
    u32 plan_reject[DirectPlanRejectCount]{};
    u32 rt_dt_reject[DirectRtDtRejectCount]{};
    u32 vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::Count)]{};
    u32 ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::Count)]{};
    u32 rtdt_cache_hit = 0;
    u32 rtdt_cache_miss = 0;
    u32 rtdt_reject_fc = 0;
    u32 rtdt_rollover_hit = 0;
};
struct DirectTls {
    Pending pending{};
    DirectShadowState shadow{};
    DirectCsShadowState cs_shadow{};
    TlKeyRange key_range{};
    TlKeyRange disp_key_range{};
    TlDirectStats stats{};
    std::shared_ptr<const CaptureTable> capture_table{};
    u64 capture_gen = 0;
    bool in_fallback = false;
};
thread_local DirectTls tl_direct;
inline void FlushTlDirectStats(DirectTls& tls) {
    TlDirectStats& st = tls.stats;
    if (st.guest_draws) {
        direct_mode_tally.guest_draws.fetch_add(st.guest_draws, std::memory_order_relaxed);
        st.guest_draws = 0;
    }
    if (st.fallback_draws) {
        direct_mode_tally.fallback_draws.fetch_add(st.fallback_draws, std::memory_order_relaxed);
        st.fallback_draws = 0;
    }
    for (std::size_t i = 0; i < DirectRejectCount; ++i) {
        if (st.reject[i]) {
            direct_mode_tally.reject[i].fetch_add(st.reject[i], std::memory_order_relaxed);
            st.reject[i] = 0;
        }
    }
    for (std::size_t i = 0; i < DirectPlanRejectCount; ++i) {
        if (st.plan_reject[i]) {
            direct_mode_tally.plan_reject[i].fetch_add(st.plan_reject[i], std::memory_order_relaxed);
            st.plan_reject[i] = 0;
        }
    }
    for (std::size_t i = 0; i < DirectRtDtRejectCount; ++i) {
        if (st.rt_dt_reject[i]) {
            direct_mode_tally.rt_dt_reject[i].fetch_add(st.rt_dt_reject[i], std::memory_order_relaxed);
            st.rt_dt_reject[i] = 0;
        }
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(StageNotReadyReason::Count); ++i) {
        if (st.vs_not_ready[i]) {
            direct_mode_tally.vs_not_ready[i].fetch_add(st.vs_not_ready[i], std::memory_order_relaxed);
            st.vs_not_ready[i] = 0;
        }
        if (st.ps_not_ready[i]) {
            direct_mode_tally.ps_not_ready[i].fetch_add(st.ps_not_ready[i], std::memory_order_relaxed);
            st.ps_not_ready[i] = 0;
        }
    }
    if (st.rtdt_cache_hit) {
        direct_mode_tally.rtdt_cache_hit.fetch_add(st.rtdt_cache_hit, std::memory_order_relaxed);
        st.rtdt_cache_hit = 0;
    }
    if (st.rtdt_cache_miss) {
        direct_mode_tally.rtdt_cache_miss.fetch_add(st.rtdt_cache_miss, std::memory_order_relaxed);
        st.rtdt_cache_miss = 0;
    }
    if (st.rtdt_reject_fc) {
        direct_mode_tally.rtdt_reject_fc.fetch_add(st.rtdt_reject_fc, std::memory_order_relaxed);
        st.rtdt_reject_fc = 0;
    }
    if (st.rtdt_rollover_hit) {
        direct_mode_tally.rtdt_rollover_hit.fetch_add(st.rtdt_rollover_hit, std::memory_order_relaxed);
        st.rtdt_rollover_hit = 0;
    }
}
bool report_stats = false;
bool track_stats = false; // report_stats || !IsFlatFill() (keeps flat-check/observe identical)
inline void CountDirectReject(DirectTls& tls, DirectRejectReason r) {
    if (track_stats) {
        ++tls.stats.reject[static_cast<std::size_t>(r)];
    }
}
inline void CountDirectPlanReject(DirectTls& tls, DirectPlanRejectSub s) {
    if (track_stats) {
        ++tls.stats.reject[static_cast<std::size_t>(DirectRejectReason::NoPlan)];
        ++tls.stats.plan_reject[static_cast<std::size_t>(s)];
    }
}
inline void CountDirectRtDtReject(DirectTls& tls, DirectRtDtRejectSub s) {
    if (track_stats) {
        ++tls.stats.reject[static_cast<std::size_t>(DirectRejectReason::RtDtChanged)];
        ++tls.stats.rt_dt_reject[static_cast<std::size_t>(s)];
    }
}
bool take_mesh_draws = false; // BB_RENDER_BOUNDARY=mesh
/// BB_RENDER_BOUNDARY=flat-check (compare against walker), flat (replace walker),
/// or bypass (replace walker + suppress commitGraphics VS/PS PM4 user-data emission for verified
/// planned stages).
enum FlatMode { FlatOff, FlatCheck, FlatFill, FlatBypass };
FlatMode flat_mode = FlatOff;
inline bool IsFlatFill() { return flat_mode == FlatFill || flat_mode == FlatBypass; }
inline bool IsBypassMode() { return flat_mode == FlatBypass; }
const CompiledPlan* WorkerPlan(const void* program); // a program's published plan (N2.3, below)
void SyncCaptureTable(DirectTls& tls);
void SyncCaptureTable();
u64 image_base = 0;
std::atomic<u64> method_calls[Methods], filed{0}, gnm_without_method{0}, gnm_nested{0}, no_room{0};
alignas(64) std::atomic<u64> next_number{1};
std::atomic<u64> gpu_consumed_key{0};
std::atomic<u64> cb_lookup_checked{0}, cb_lookup_differ{0};
std::atomic<bool> plans_dirty{false};
struct BypassTally {
    std::atomic<u64> vs_total{0}, vs_bypassed{0}, ps_total{0}, ps_bypassed{0};
    std::atomic<u64> vs_reject[7]{}, ps_reject[7]{};
    std::atomic<u64> vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::Count)]{};
    std::atomic<u64> ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::Count)]{};
    std::atomic<u64> vs_embedded_cb{0}, ps_embedded_cb{0}, vs_eud_kept{0};
    std::atomic<u64> unsafe_ud_mask{0}, unsafe_readconst{0}, unsafe_fmask{0}, unsafe_flatbuf{0};
    std::atomic<u64> sig_table_full{0};
} bypass_tally;
bool compute_hooks_installed = false;
u64 gpu_last_published_consumed = 0;
u32 gpu_report_tick = 0;
u64 gpu_batch_stages = 0, gpu_batch_filled = 0;
const CompiledPlan* prev_learn_plan[2] = {};
u64 prev_learn_sig[2] = {};

// Thread-local batched stats on game threads (flushed every 512 draws to avoid shared cache-line bouncing).
struct TlGameStats {
    u32 tick = 0;
    u32 method_calls[Methods] = {};
    u32 filed = 0;
    u32 vs_total = 0, vs_bypassed = 0, vs_eud_kept = 0;
    u32 ps_total = 0, ps_bypassed = 0;
};
thread_local TlGameStats tl_stats;

inline void FlushTlGameStats() {
    for (u32 m = 0; m < Methods; ++m) {
        if (tl_stats.method_calls[m]) {
            method_calls[m].fetch_add(tl_stats.method_calls[m], std::memory_order_relaxed);
            tl_stats.method_calls[m] = 0;
        }
    }
    if (tl_stats.filed) {
        filed.fetch_add(tl_stats.filed, std::memory_order_relaxed);
        tl_stats.filed = 0;
    }
    if (tl_stats.vs_total) {
        bypass_tally.vs_total.fetch_add(tl_stats.vs_total, std::memory_order_relaxed);
        tl_stats.vs_total = 0;
    }
    if (tl_stats.vs_bypassed) {
        bypass_tally.vs_bypassed.fetch_add(tl_stats.vs_bypassed, std::memory_order_relaxed);
        tl_stats.vs_bypassed = 0;
    }
    if (tl_stats.vs_eud_kept) {
        bypass_tally.vs_eud_kept.fetch_add(tl_stats.vs_eud_kept, std::memory_order_relaxed);
        tl_stats.vs_eud_kept = 0;
    }
    if (tl_stats.ps_total) {
        bypass_tally.ps_total.fetch_add(tl_stats.ps_total, std::memory_order_relaxed);
        tl_stats.ps_total = 0;
    }
    if (tl_stats.ps_bypassed) {
        bypass_tally.ps_bypassed.fetch_add(tl_stats.ps_bypassed, std::memory_order_relaxed);
        tl_stats.ps_bypassed = 0;
    }
}
// N2.4's compute passes: commitCompute's calls, dispatches filed, libGnm dispatches without a
// compute state pending.
std::atomic<u64> compute_calls{0}, dispatches_filed{0}, gnm_dispatch_without_state{0};
// Where libGnm's dispatches without a compute state come from (return addresses, image offsets).
constexpr u32 DispatchSites = 32;
std::atomic<u64> dispatch_site[DispatchSites], dispatch_site_calls[DispatchSites];
void CountDispatchSite(u64 back) {
    for (u32 i = 0; i < DispatchSites; ++i) {
        u64 seen = dispatch_site[i].load(std::memory_order_relaxed);
        if (!seen && dispatch_site[i].compare_exchange_strong(seen, back)) {
            seen = back;
        }
        if (seen == back) {
            dispatch_site_calls[i].fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
}
// The GPU thread's side (ObserveDispatch, GpuStageFlat, LearnGpuStage): the dispatch's record.
Record gpu_compute_record;
bool gpu_compute_has_record = false;
CompactFlatSnapshot gpu_compute_compact;
bool gpu_compute_has_compact = false;
struct ComputeTally {
    u64 packets = 0, found = 0, stages = 0, filled = 0, no_plan = 0, failed = 0, sharps = 0, differed = 0;
    // Dispatch stages without a record (the surface operations'): whose program walks resource
    // tables, and whose takes every sharp from the user-data registers.
    u64 unrecorded_tables = 0, unrecorded_registers = 0;
} compute_tally;


// The parts of a record that hold data: everything but each stage's unused texture slots.
template <typename F>
void ForEachPart(const Record& r, F part) {
    part(0, offsetof(Record, stage));
    for (int s = 0; s < StageCount; ++s) {
        const u32 used = std::min<u32>(r.stage[s].textures, StageTextureSlots); // torn reads: clamped
        part(offsetof(Record, stage) + s * sizeof(Record::Resources),
             offsetof(Record::Resources, texture) + used * sizeof(u64));
    }
    part(offsetof(Record, vertex_stride), sizeof(Record) - offsetof(Record, vertex_stride));
}

void CopyFlatStage(Record::Resources& to, const Record::Resources& from, bool with_writable) {
    const u32 used = std::min<u32>(from.textures, StageTextureSlots); // torn reads: clamped
    std::memcpy(to.sampler, from.sampler, sizeof(from.sampler));
    std::memcpy(to.constant_buffer_size, from.constant_buffer_size, sizeof(from.constant_buffer_size));
    std::memcpy(to.constant_buffer_address, from.constant_buffer_address, sizeof(from.constant_buffer_address));
    if (with_writable) {
        std::memcpy(to.writable, from.writable, sizeof(from.writable));
    } else {
        std::memset(to.writable, 0, sizeof(to.writable));
    }
    to.textures = used;
    if (used) {
        std::memcpy(to.texture, from.texture, used * sizeof(u64));
    }
}

void CopyRecord(Record& to, const Record& from) {
    if (IsFlatFill()) {
        to.key = from.key;
        to.compute = from.compute;
        if (from.compute) {
            to.shader[0] = from.shader[0];
            CopyFlatStage(to.stage[0], from.stage[0], true);
        } else {
            to.shader[Vertex] = from.shader[Vertex];
            to.shader[Pixel] = from.shader[Pixel];
            CopyFlatStage(to.stage[Vertex], from.stage[Vertex], false);
            CopyFlatStage(to.stage[Pixel], from.stage[Pixel], false);
        }
        return;
    }
    ForEachPart(from, [&](std::size_t at, std::size_t size) {
        std::memcpy(reinterpret_cast<char*>(&to) + at, reinterpret_cast<const char*>(&from) + at, size);
    });
}

std::size_t SlotOf(u64 key) {
    return std::size_t(key) & (Slots - 1);
}

bool File(const Record& record) {
    Slot& slot = slots[SlotOf(record.key)];
    u32 s = slot.sequence.load(std::memory_order_relaxed);
    if (s & 1 || !slot.sequence.compare_exchange_strong(s, s + 1, std::memory_order_acq_rel,
                                                        std::memory_order_relaxed)) {
        return false; // another thread is writing it: drop this one
    }
    std::atomic_thread_fence(std::memory_order_release);
    CopyRecord(slot.record, record);
    slot.sequence.store(s + 2, std::memory_order_release);
    return true;
}

bool FindFlatOverflow(u64 key, Record& out) {
    u64 shaders[2] = {};
    auto apply_stage = [&](int idx, const FlatOverflowStage* src) {
        const int dst_idx = idx == 0 ? Vertex : Pixel;
        Record::Resources& dst = out.stage[dst_idx];
        if (!src) {
            dst.textures = 0;
            std::memset(dst.sampler, 0, sizeof(dst.sampler));
            std::memset(dst.constant_buffer_size, 0, sizeof(dst.constant_buffer_size));
            std::memset(dst.constant_buffer_address, 0, sizeof(dst.constant_buffer_address));
            return;
        }
        const u32 used = std::min<u32>(src->textures, StageTextureSlots);
        std::memcpy(dst.sampler, src->sampler, sizeof(dst.sampler));
        std::memcpy(dst.constant_buffer_size, src->cb_size, sizeof(dst.constant_buffer_size));
        std::memcpy(dst.constant_buffer_address, src->cb_addr, sizeof(dst.constant_buffer_address));
        dst.textures = used;
        if (used) {
            std::memcpy(dst.texture, src->texture, used * sizeof(u64));
        }
    };
    std::uint64_t writable[BbRenderBoundaryCore::MaxFlatWritable] = {};
    if (!BbRenderBoundaryCore::ReadFlatOverflow(flat_overflow_slots, key, out.compute, shaders,
                                                apply_stage, writable)) {
        return false;
    }
    out.key = key;
    if (out.compute) {
        out.shader[0] = shaders[0];
        std::memcpy(out.stage[0].writable, writable, sizeof(out.stage[0].writable));
    } else {
        out.shader[Vertex] = shaders[0];
        out.shader[Pixel] = shaders[1];
        std::memset(out.stage[Vertex].writable, 0, sizeof(out.stage[Vertex].writable));
        std::memset(out.stage[Pixel].writable, 0, sizeof(out.stage[Pixel].writable));
    }
    return true;
}

bool Find(u64 key, Record& out) {
    const Slot& slot = slots[SlotOf(key)];
    for (int attempt = 0; attempt < 4; ++attempt) {
        const u32 s = slot.sequence.load(std::memory_order_acquire);
        if (s & 1) {
            continue;
        }
        CopyRecord(out, slot.record);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.sequence.load(std::memory_order_relaxed) == s) {
            return out.key == key;
        }
    }
    return false;
}

template <typename T>
T Read(u64 address) {
    T value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
    return value;
}

inline void ReadOmClearValues(u64 ctx, float& out_depth_clear, u8& out_stencil_clear) {
    const u64 om = ctx + CtxOmState;
    out_depth_clear = Read<float>(om + 0xf8u);
    out_stencil_clear = Read<u8>(om + 0xfcu);
}

u64 Hash(const void* data, std::size_t size) {
    u64 hash = 0xcbf29ce484222325ull, word;
    for (std::size_t i = 0; i < size; i += 8) {
        std::memcpy(&word, static_cast<const u8*>(data) + i, 8);
        hash = (hash ^ word) * 0x100000001b3ull;
        hash ^= hash >> 29;
    }
    return hash;
}

// A slot's value: a 32-bit hash, never 0 (0 marks an empty slot).
u32 SlotHash(const void* data, std::size_t size) {
    const u64 hash = Hash(data, size);
    return u32(hash ^ hash >> 32) | 1;
}

// One CgShaderStage's resources into the record's stage s (nothing when the stage has no shader).
void ReadStage(u64 stage, int s, Record& d) {
    auto& r = d.stage[s];
    if (!Read<u64>(stage + StageShader)) {
        r.textures = 0;
        if (IsFlatFill()) {
            std::memset(tl_direct.pending.constant_buffer[s], 0, sizeof(tl_direct.pending.constant_buffer[s]));
        }
        return;
    }
    const u32 active = BbRenderBoundaryCore::ActivePointerPrefix(
        reinterpret_cast<const u64*>(stage + StageTextures), StageTextureSlots);
    r.textures = active;
    if (active) {
        std::memcpy(r.texture, reinterpret_cast<const void*>(stage + StageTextures), active * sizeof(u64));
    }
    std::memcpy(r.sampler, reinterpret_cast<const void*>(stage + StageSamplers), sizeof(r.sampler));
    for (u32 i = 0; i < 14; ++i) {
        const u64 buffer = Read<u64>(stage + StageConstantBuffers + 8 * i);
        tl_direct.pending.constant_buffer[s][i] = buffer;
        r.constant_buffer_size[i] = buffer ? Read<u32>(buffer + ConstantBufferSize) : 0;
    }
}

void ReadResources(u64 state, Record& d) {
    for (int s = 0; s < StageCount; ++s) {
        ReadStage(state + Stages + s * StageSize, s, d);
    }
    d.input_layout = Read<u64>(state);
    for (u32 i = 0; i < 32; ++i) {
        tl_direct.pending.managed_vertex[i] = 0;
        if (const u64 buffer = Read<u64>(state + VertexBuffers + 8 * i)) {
            d.vertex_stride[i] = Read<u32>(state + VertexStrides + 4 * i);
            d.vertex_address[i] = Read<u32>(state + VertexOffsets + 4 * i);
            if (!Read<u8>(buffer + BufferManaged)) {
                d.vertex_address[i] += Read<u64>(buffer + BufferAddress);
            } else {
                tl_direct.pending.managed_vertex[i] = buffer; // the offset now, the address at libGnm's draw
            }
        }
    }
}

// A new pending record: empty, and nothing left of the last one's buffers (a stage without a
// shader keeps no constant buffers, whose addresses libGnm's draw would otherwise look up).
void StartRecord() {
    Record& d = tl_direct.pending.record;
    for (int s = 0; s < StageCount; ++s) {
        d.stage[s].textures = 0;
    }
    ForEachPart(d, [&](std::size_t at, std::size_t size) { std::memset(reinterpret_cast<char*>(&d) + at, 0, size); });
    std::memset(tl_direct.pending.constant_buffer, 0, sizeof(tl_direct.pending.constant_buffer));
    std::memset(tl_direct.pending.managed_vertex, 0, sizeof(tl_direct.pending.managed_vertex));
    tl_direct.pending.managed_index = 0;
}

bool FindCompactOrFull(u64 key, CompactFlatSnapshot& compact_out, Record& full_out, bool& is_compact) {
    if (compact_slots) {
        const CompactReadResult res = BbRenderBoundaryCore::ReadCompactSlot(compact_slots, key, compact_out);
        if (res == CompactReadResult::Hit) {
            is_compact = true;
            return true;
        }
        if (res == CompactReadResult::Overflow) {
            is_compact = false;
            return flat_overflow_slots ? FindFlatOverflow(key, full_out) : Find(key, full_out);
        }
        return false;
    }
    is_compact = false;
    return flat_overflow_slots ? FindFlatOverflow(key, full_out) : Find(key, full_out);
}

void CaptureCompactStage(u64 stage, int stage_idx, const CompiledPlan& plan,
                         CompactFlatSnapshot& snap, u8& val_cursor, u8& cb_cursor,
                         Pending& p) {
    snap.plan_id[stage_idx] = plan.capture_id;
    snap.tex_base[stage_idx] = val_cursor;
    snap.tex_count[stage_idx] = plan.cap_tex_count;
    for (u32 i = 0; i < plan.cap_tex_count; ++i) {
        snap.values[val_cursor++] = Read<u64>(stage + StageTextures + 8u * plan.cap_tex_slots[i]);
    }
    snap.samp_base[stage_idx] = val_cursor;
    snap.samp_count[stage_idx] = plan.cap_samp_count;
    for (u32 i = 0; i < plan.cap_samp_count; ++i) {
        snap.values[val_cursor++] = Read<u64>(stage + StageSamplers + 8u * plan.cap_samp_slots[i]);
    }
    snap.cb_base[stage_idx] = val_cursor;
    snap.cb_size_base[stage_idx] = cb_cursor;
    snap.cb_count[stage_idx] = plan.cap_cb_count;
    for (u32 i = 0; i < plan.cap_cb_count; ++i) {
        const u64 buffer = Read<u64>(stage + StageConstantBuffers + 8u * plan.cap_cb_slots[i]);
        const u8 vpos = val_cursor++;
        p.compact_cb_ptrs[cb_cursor] = buffer;
        p.compact_cb_pos[cb_cursor] = vpos;
        snap.cb_sizes[cb_cursor] = buffer ? Read<u32>(buffer + ConstantBufferSize) : 0u;
        snap.values[vpos] = 0;
        ++cb_cursor;
    }
}

inline void CaptureCompactStage(u64 stage, int stage_idx, const CompiledPlan& plan,
                                CompactFlatSnapshot& snap, u8& val_cursor, u8& cb_cursor) {
    CaptureCompactStage(stage, stage_idx, plan, snap, val_cursor, cb_cursor, tl_direct.pending);
}

inline void RestoreBypassDirty(Pending& p) {
    if (p.saved_vs_valid) {
        const u64 b = p.saved_binder;
        for (int i = 0; i < 4; ++i) {
            const u64 off = BinderVsDirtyBase + 8u * u64(i);
            const u64 v = Read<u64>(b + off) | p.saved_vs_dirty[i];
            std::memcpy(reinterpret_cast<void*>(b + off), &v, sizeof(v));
        }
        p.saved_vs_valid = false;
    }
    if (p.saved_ps_valid) {
        const u64 b = p.saved_binder;
        for (int i = 0; i < 4; ++i) {
            const u64 off = BinderPsDirtyBase + 8u * u64(i);
            const u64 v = Read<u64>(b + off) | p.saved_ps_dirty[i];
            std::memcpy(reinterpret_cast<void*>(b + off), &v, sizeof(v));
        }
        p.saved_ps_valid = false;
    }
}

inline void RestoreBypassDirty() {
    RestoreBypassDirty(tl_direct.pending);
}

inline u64 MixSig(u64 h, u64 v) {
    h ^= v;
    h *= 0x100000001b3ull;
    return h ^ (h >> 29);
}

// Read descriptor specialization bits directly from guest objects (no pointer-keyed cache, so
// freed/reallocated CgTexture, CgSampler, or RenderTarget objects can never produce stale hits).
inline u64 ReadTexSpecBits(u64 obj) {
    const u32 dw1 = Read<u32>(obj + TextureSharp + 4u) & 0x3ff00000u; // data_format + num_format
    const u32 dw3 = Read<u32>(obj + TextureSharp + 12u) & 0xf0000fffu; // type + dst_sel
    return u64(dw1) | (u64(dw3) << 32);
}

inline u64 ReadSampSpecBits(u64 obj) {
    return Read<u32>(obj) & 0x00108000u; // force_unnormalized (bit 15) + force_degamma (bit 20)
}

inline u64 ComputePsRtSig(u64 state, u64 paired_vs_code) {
    u64 h = 0xcbf29ce484222325ull;
    const u64 rast = Read<u64>(state + Rasterizer);
    const u32 prim = rast ? Read<u32>(rast + 4u) : 0u;
    const u64 depth = Read<u64>(state + DepthTarget);
    h = MixSig(h, prim);
    h = MixSig(h, depth != 0 ? 1u : 0u);
    h = MixSig(h, paired_vs_code); // paired VS determines ps_inputs
    if (const u64 blend = Read<u64>(state + Blend)) {
        h = MixSig(h, Read<u32>(blend)); // colour target write mask
        u32 bc[8];
        std::memcpy(bc, reinterpret_cast<const void*>(blend + 4u), sizeof(bc));
        for (const u32 w : bc) {
            h = MixSig(h, w); // covers dual-source blend and blend_self_scale
        }
    } else {
        h = MixSig(h, 0);
    }
    for (int i = 0; i < 8; ++i) {
        const u64 rt = Read<u64>(state + RenderTargets + 8u * u64(i));
        const u32 info = rt ? (Read<u32>(rt + GnmTarget + 0x10u) & 0x00001f7cu) : 0u;
        h = MixSig(h, u64(rt != 0) | (u64(info) << 1));
    }
    return h;
}

inline u64 ComputeStageSpecSig(u64 state, const CompiledPlan& plan,
                               const CompactFlatSnapshot& snap, int stage_idx,
                               const CompiledPlan* peer_ps_plan, u64 paired_vs_code) {
    u64 h;
    if (stage_idx == 0) {
        h = 0xcbf29ce484222325ull;
        const u64 layout = Read<u64>(state);
        const u32 topo = Read<u32>(state + Topology);
        const u64 rast = Read<u64>(state + Rasterizer);
        const u32 clip = rast ? Read<u32>(rast) : 0u;
        h = MixSig(h, layout);
        h = MixSig(h, u64(topo == 17u ? 1u : 0u) | (u64(clip) << 1));
        if (peer_ps_plan) {
            h = MixSig(h, u64(peer_ps_plan->expected_images) |
                              (u64(peer_ps_plan->expected_samplers) << 8) |
                              (u64(peer_ps_plan->expected_buffers) << 16));
        }
    } else {
        h = ComputePsRtSig(state, paired_vs_code);
    }
    const u32 tex_base = snap.tex_base[stage_idx];
    for (u32 i = 0; i < plan.cap_tex_count; ++i) {
        const u64 obj = snap.values[tex_base + i];
        if (!obj) {
            return 0;
        }
        h = MixSig(h, ReadTexSpecBits(obj));
    }
    const u32 samp_base = snap.samp_base[stage_idx];
    for (u32 i = 0; i < plan.cap_samp_count; ++i) {
        const u64 obj = snap.values[samp_base + i];
        if (!obj) {
            return 0;
        }
        h = MixSig(h, ReadSampSpecBits(obj));
    }
    const u32 cb_size_base = snap.cb_size_base[stage_idx];
    for (u32 i = 0; i < plan.cap_cb_count; ++i) {
        if (snap.cb_sizes[cb_size_base + i] >= (64u << 20)) {
            return 0; // paged buffer threshold
        }
    }
    return h | 1ull;
}

void __attribute__((sysv_abi)) OnCommitVertexBuffers(u64, const Core::GuestRegisterSnapshot* r);

void OnCommitVertexBuffersNative(std::uint64_t binder, std::uint64_t context,
                                 std::uint64_t state, std::uint32_t stage_idx,
                                 std::uint32_t hw_stage) {
    Core::GuestRegisterSnapshot snap{};
    snap.rdi = binder;
    snap.rsi = context;
    snap.rdx = state;
    snap.rcx = stage_idx;
    snap.r8 = hw_stage;
    OnCommitVertexBuffers(CommitVbTag, &snap);
}

void __attribute__((sysv_abi)) OnCommitVertexBuffers(u64, const Core::GuestRegisterSnapshot* r) {
    RestoreBypassDirty();
    if (!IsBypassMode()) {
        return;
    }
    const u64 binder = r->rdi;
    const u64 context = r->rsi;
    const u64 state = r->rdx;
    const u64 stage_idx = r->rcx & 0xffffffffu;
    const u64 hw_stage = r->r8 & 0xffffffffu;
    if (stage_idx != 0 || hw_stage != 2) {
        tl_last_binder = 0;
        return;
    }
    const u64 binder_vs = Read<u64>(binder + BinderVsShader);
    const u64 binder_layout = Read<u64>(binder + BinderInputLayout);
    const bool vs_or_layout_changed =
        (tl_last_binder != binder || tl_last_binder_vs != binder_vs || tl_last_binder_layout != binder_layout);
    tl_last_binder = binder;
    tl_last_binder_vs = binder_vs;
    tl_last_binder_layout = binder_layout;

    if (!tl_direct.pending.valid || !tl_direct.pending.compact || tl_direct.pending.context != context || tl_direct.pending.compact_state != state) {
        return;
    }
    const CompiledPlan* vs_plan = tl_direct.pending.compact_plan[0];
    const CompiledPlan* ps_plan = tl_direct.pending.compact_plan[1];
    const bool vs_candidate = vs_plan && tl_direct.pending.compact_vs_shader && vs_plan->safe_to_bypass;
    const bool ps_candidate = ps_plan && tl_direct.pending.compact_ps_shader && ps_plan->safe_to_bypass;

    // Resolve CB addresses now only when at least one stage can actually be bypassed.
    if (vs_candidate || ps_candidate) {
        const u64 manager = context + ContextBufferManager;
        for (u32 i = 0; i < tl_direct.pending.compact_cb_total; ++i) {
            const u64 cb = tl_direct.pending.compact_cb_ptrs[i];
            tl_direct.pending.compact_snap.values[tl_direct.pending.compact_cb_pos[i]] =
                cb ? BbRenderBoundaryCore::LookupConstantBufferAddress(manager, cb + ConstantBufferHandle) : 0;
        }
    }

    const u64 cmdbuf = context + 0x10u;
    const u64 cmd_end = Read<u64>(cmdbuf + CommandEnd);
    const u64 cmd_ptr = Read<u64>(cmdbuf + CommandPointer);
    const u64 cmd_room = cmd_end >= cmd_ptr ? (cmd_end - cmd_ptr) : 0u;
    const u64 cur_next = next_number.load(std::memory_order_relaxed);
    const u64 cur_consumed = gpu_consumed_key.load(std::memory_order_acquire);

    // Key PS RT signature by the paired VS CompiledPlan capture_id (one per VS binary hash) rather
    // than raw per-material CgShader code_address so identical VS binaries share one PS signature.
    const u64 paired_vs_sig =
        vs_plan ? (vs_plan->capture_id ^ 0x5653494400000000ull)
                : (tl_direct.pending.compact_vs_shader ? Read<u64>(tl_direct.pending.compact_vs_shader + ShaderCode) : 0);

    if (vs_plan && tl_direct.pending.compact_vs_shader) {
        if (track_stats) {
            ++tl_stats.vs_total;
        }
        if (!vs_plan->safe_to_bypass) {
            if (direct_mode && vs_plan->safe_for_direct) {
                tl_direct.pending.compact_snap.spec_sig[0] =
                    ComputeStageSpecSig(state, *vs_plan, tl_direct.pending.compact_snap, 0, ps_plan, 0);
            }
            if (track_stats) {
                bypass_tally.vs_reject[static_cast<std::size_t>(BypassRejectReason::UnsafePlan)].fetch_add(
                    1, std::memory_order_relaxed);
            }
        } else {
            const u64 sig = ComputeStageSpecSig(state, *vs_plan, tl_direct.pending.compact_snap, 0, ps_plan, 0);
            const bool embedded_cb = Read<u8>(tl_direct.pending.compact_vs_shader + ShaderHasEmbeddedCb) != 0 &&
                                     (Read<u64>(binder + BinderVsUsedSampCb) & 0x80000000ull) != 0;
            if (embedded_cb) {
                tl_direct.pending.compact_snap.spec_sig[0] = sig;
                if (track_stats) {
                    bypass_tally.vs_embedded_cb.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                StageNotReadyReason ready_reason = StageNotReadyReason::Ready;
                const BypassRejectReason why = BbRenderBoundaryCore::CheckStageBypass(
                    vs_plan, tl_direct.pending.compact_snap, 0, sig, cur_next, cur_consumed, cmd_room,
                    track_stats ? &ready_reason : nullptr);
                if (why == BypassRejectReason::Eligible) {
                    u64 d0 = Read<u64>(binder + BinderVsDirtyBase);
                    u64 d1 = Read<u64>(binder + BinderVsDirtyBase + 8u);
                    u64 d2 = Read<u64>(binder + BinderVsDirtyBase + 16u);
                    u64 d3 = Read<u64>(binder + BinderVsDirtyBase + 24u);
                    if (d0 | d1 | d2 | d3) {
                        tl_direct.pending.saved_vs_dirty[0] = d0;
                        tl_direct.pending.saved_vs_dirty[1] = d1;
                        tl_direct.pending.saved_vs_dirty[2] = d2;
                        tl_direct.pending.saved_vs_dirty[3] = d3;
                        const u64 zero = 0;
                        std::memcpy(reinterpret_cast<void*>(binder + BinderVsDirtyBase), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderVsDirtyBase + 8u), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderVsDirtyBase + 16u), &zero, sizeof(zero));
                        const u64 kept_ud =
                            vs_or_layout_changed ? (d3 & Read<u64>(binder + BinderVsEudMask)) : 0ull;
                        std::memcpy(reinterpret_cast<void*>(binder + BinderVsDirtyBase + 24u), &kept_ud, sizeof(kept_ud));
                        tl_direct.pending.saved_binder = binder;
                        tl_direct.pending.saved_vs_valid = true;
                        if (track_stats && kept_ud) {
                            ++tl_stats.vs_eud_kept;
                        }
                    }
                    // Bypassed stages are never learned on the GPU thread; keep spec_sig[0] == 0
                    // so WriteCompactSlot/ReadCompactSlot can skip cache line 7.
                    tl_direct.pending.compact_snap.flags |= CompactFlagBypassedVs;
                    if (track_stats) {
                        ++tl_stats.vs_bypassed;
                    }
                } else {
                    tl_direct.pending.compact_snap.spec_sig[0] = sig;
                    if (track_stats) {
                        bypass_tally.vs_reject[static_cast<std::size_t>(why)].fetch_add(1, std::memory_order_relaxed);
                        if (why == BypassRejectReason::StageNotReady) {
                            bypass_tally.vs_not_ready[static_cast<std::size_t>(ready_reason)].fetch_add(
                                1, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }

    if (ps_plan && tl_direct.pending.compact_ps_shader) {
        if (track_stats) {
            ++tl_stats.ps_total;
        }
        if (!ps_plan->safe_to_bypass) {
            if (direct_mode && ps_plan->safe_for_direct) {
                tl_direct.pending.compact_snap.spec_sig[1] =
                    ComputeStageSpecSig(state, *ps_plan, tl_direct.pending.compact_snap, 1, nullptr, paired_vs_sig);
            }
            if (track_stats) {
                bypass_tally.ps_reject[static_cast<std::size_t>(BypassRejectReason::UnsafePlan)].fetch_add(
                    1, std::memory_order_relaxed);
            }
        } else {
            const u64 sig = ComputeStageSpecSig(state, *ps_plan, tl_direct.pending.compact_snap, 1, nullptr, paired_vs_sig);
            const bool embedded_cb = Read<u8>(tl_direct.pending.compact_ps_shader + ShaderHasEmbeddedCb) != 0 &&
                                     (Read<u64>(binder + BinderPsUsedSampCb) & 0x80000000ull) != 0;
            if (embedded_cb) {
                tl_direct.pending.compact_snap.spec_sig[1] = sig;
                if (track_stats) {
                    bypass_tally.ps_embedded_cb.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                StageNotReadyReason ready_reason = StageNotReadyReason::Ready;
                const BypassRejectReason why = BbRenderBoundaryCore::CheckStageBypass(
                    ps_plan, tl_direct.pending.compact_snap, 1, sig, cur_next, cur_consumed, cmd_room,
                    track_stats ? &ready_reason : nullptr);
                if (why == BypassRejectReason::Eligible) {
                    u64 d0 = Read<u64>(binder + BinderPsDirtyBase);
                    u64 d1 = Read<u64>(binder + BinderPsDirtyBase + 8u);
                    u64 d2 = Read<u64>(binder + BinderPsDirtyBase + 16u);
                    u64 d3 = Read<u64>(binder + BinderPsDirtyBase + 24u);
                    if (d0 | d1 | d2 | d3) {
                        tl_direct.pending.saved_ps_dirty[0] = d0;
                        tl_direct.pending.saved_ps_dirty[1] = d1;
                        tl_direct.pending.saved_ps_dirty[2] = d2;
                        tl_direct.pending.saved_ps_dirty[3] = d3;
                        const u64 zero = 0;
                        std::memcpy(reinterpret_cast<void*>(binder + BinderPsDirtyBase), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderPsDirtyBase + 8u), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderPsDirtyBase + 16u), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderPsDirtyBase + 24u), &zero, sizeof(zero));
                        tl_direct.pending.saved_binder = binder;
                        tl_direct.pending.saved_ps_valid = true;
                    }
                    // Bypassed stages are never learned on the GPU thread; keep spec_sig[1] == 0
                    // so WriteCompactSlot/ReadCompactSlot can skip cache line 7.
                    tl_direct.pending.compact_snap.flags |= CompactFlagBypassedPs;
                    if (track_stats) {
                        ++tl_stats.ps_bypassed;
                    }
                } else {
                    tl_direct.pending.compact_snap.spec_sig[1] = sig;
                    if (track_stats) {
                        bypass_tally.ps_reject[static_cast<std::size_t>(why)].fetch_add(1, std::memory_order_relaxed);
                        if (why == BypassRejectReason::StageNotReady) {
                            bypass_tally.ps_not_ready[static_cast<std::size_t>(ready_reason)].fetch_add(
                                1, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }

    // Re-resolve CB addresses in FileAndTagCmdbuf after commitGraphics whenever any present stage
    // ran its normal binding loop (e.g. a CB address was not yet registered in BufferManager).
    const bool all_bypassed =
        (vs_candidate || ps_candidate) &&
        (!vs_plan || (tl_direct.pending.compact_snap.flags & CompactFlagBypassedVs) != 0) &&
        (!ps_plan || (tl_direct.pending.compact_snap.flags & CompactFlagBypassedPs) != 0);
    tl_direct.pending.compact_cbs_resolved = all_bypassed;
}

void __attribute__((sysv_abi)) OnMethod(u64 tag, const Core::GuestRegisterSnapshot* r) {
    RestoreBypassDirty();
    if (track_stats) {
        ++tl_stats.method_calls[tag];
        if ((++tl_stats.tick & 511u) == 0) {
            FlushTlGameStats();
        }
    }
    const u64 state = r->rsi;
    if (direct_check) {
        DirectDrawState& ds = tl_direct.pending.direct_state;
        ds = DirectDrawState{};
        ds.method = u8(tag);
        tl_direct.pending.context = r->rdi;
        tl_direct.pending.direct = true;
        tl_direct.pending.direct_is_compute = false;
        tl_direct.pending.compact = false;
        tl_direct.pending.managed_index = 0;
        tl_direct.pending.managed_index_offset = 0;
        const u32 a = u32(r->rdx), b = u32(r->rcx), c = u32(r->r8);
        u32 first_index = 0;
        switch (tag) {
        case Draw:
            ds.flags |= DirectDrawFlagHasBaseVertex;
            ds.index_count = a;
            ds.instance_count = 1;
            ds.base_vertex = b;
            break;
        case DrawIndexed:
            ds.flags |= DirectDrawFlagIndexed | DirectDrawFlagHasBaseVertex;
            ds.index_count = a;
            first_index = b;
            ds.instance_count = 1;
            ds.base_vertex = c;
            break;
        case DrawInstanced:
            ds.flags |= DirectDrawFlagInstanced | DirectDrawFlagHasBaseVertex;
            ds.index_count = a;
            ds.instance_count = b;
            ds.base_vertex = c;
            break;
        case DrawIndexedInstanced:
            ds.flags |= DirectDrawFlagIndexed | DirectDrawFlagInstanced | DirectDrawFlagHasBaseVertex;
            ds.index_count = a;
            ds.instance_count = b;
            first_index = c;
            ds.base_vertex = u32(r->r9);
            break;
        case DrawIndirect:
            ds.flags |= DirectDrawFlagIndirect;
            break;
        case DrawIndexedIndirect:
            ds.flags |= DirectDrawFlagIndexed | DirectDrawFlagIndirect;
            break;
        default:
            break;
        }
        ds.input_layout = Read<u64>(state);
        ds.topology = Read<u32>(state + Topology);
        ds.index_format = Read<u32>(state + IndexFormat);
        ds.index_offset = Read<u32>(state + IndexOffset);
        if ((ds.flags & DirectDrawFlagIndexed) && !(ds.flags & DirectDrawFlagIndirect)) {
            const u64 buffer = Read<u64>(state + IndexBuffer);
            const u64 elem_size = ds.index_format == 0x2au ? 4u : 2u;
            if (buffer && !Read<u8>(buffer + BufferManaged)) {
                ds.index_base =
                    Read<u64>(buffer + BufferAddress) + ds.index_offset + u64(first_index) * elem_size;
            } else if (buffer) {
                tl_direct.pending.managed_index = buffer;
                tl_direct.pending.managed_index_offset = ds.index_offset + u64(first_index) * elem_size;
            }
        }
        const u64 vs_stage = state + Stages + Vertex * StageSize;
        const u64 ps_stage = state + Stages + Pixel * StageSize;
        const u64 vs_shader = Read<u64>(vs_stage + StageShader);
        const u64 ps_shader = Read<u64>(ps_stage + StageShader);
        ds.vs_code = vs_shader ? Read<u64>(vs_shader + ShaderCode) : 0;
        ds.ps_code = ps_shader ? Read<u64>(ps_shader + ShaderCode) : 0;
        if (const u64 rast = Read<u64>(state + Rasterizer)) {
            ds.flags |= DirectDrawFlagHasRast;
            ds.rast_ptr = rast;
            ds.clip_control = Read<u32>(rast);
            ds.polygon_control = Read<u32>(rast + 4u);
            if (Read<u8>(rast + ScissorEnable) != 0) {
                ds.flags |= DirectDrawFlagScissorEnable;
            }
        }
        std::memcpy(ds.viewport, reinterpret_cast<const void*>(state + Viewports), sizeof(ds.viewport));
        std::memcpy(ds.scissor, reinterpret_cast<const void*>(state + Scissors), sizeof(ds.scissor));
        if (const u64 blend = Read<u64>(state + Blend)) {
            ds.flags |= DirectDrawFlagHasBlend;
            ds.blend_ptr = blend;
            ds.target_mask = Read<u32>(blend);
            std::memcpy(ds.blend_control, reinterpret_cast<const void*>(blend + 4u),
                        sizeof(ds.blend_control));
        }
        if (const u64 depth_stencil = Read<u64>(state + DepthStencil)) {
            ds.flags |= DirectDrawFlagHasDepthStencil;
            ds.ds_ptr = depth_stencil;
            ds.depth_control = Read<u32>(depth_stencil);
            ds.stencil_control = Read<u32>(depth_stencil + 4u);
        }
        ds.stencil_ref = Read<u8>(state + StencilReference);
        std::memcpy(ds.blend_constants, reinterpret_cast<const void*>(state + BlendColor),
                    sizeof(ds.blend_constants));
        std::memcpy(ds.depth_bounds, reinterpret_cast<const void*>(state + DepthBounds),
                    sizeof(ds.depth_bounds));
        for (int i = 0; i < 8; ++i) {
            if (const u64 rt = Read<u64>(state + RenderTargets + 8u * u64(i))) {
                ds.rt_valid_mask |= u8(1u << i);
                ds.color_base[i] = u64(Read<u32>(rt + GnmTarget + ColorBase)) << 8;
                ds.cb_extent[i] = Read<u32>(rt + GnmTarget + RenderTargetExtent);
            }
        }
        if (const u64 dt = Read<u64>(state + DepthTarget)) {
            ds.dt_valid = 1u;
            ds.depth_base = u64(Read<u32>(dt + GnmTarget + DepthReadBase)) << 8;
            ds.db_extent = Read<u32>(dt + GnmTarget + DepthTargetExtent);
        }
        ReadOmClearValues(r->rdi, ds.depth_clear, ds.stencil_clear);
        ds.flags |= DirectDrawFlagHasClear;
        // Snapshot full CB/DB register blocks for direct-check equivalence verification.
        tl_direct.pending.direct_rt_dt = DirectRtDtSnapshot{};
        tl_direct.pending.direct_rt_dt.rt_valid_mask = ds.rt_valid_mask;
        tl_direct.pending.direct_rt_dt.dt_valid = ds.dt_valid;
        for (int i = 0; i < 8; ++i) {
            if (const u64 rt = Read<u64>(state + RenderTargets + 8u * u64(i))) {
                std::memcpy(tl_direct.pending.direct_rt_dt.cb_regs[i],
                            reinterpret_cast<const void*>(rt + GnmTarget),
                            DirectCbWords * sizeof(u32));
                tl_direct.pending.direct_rt_dt.cb_extent[i] = ds.cb_extent[i];
            }
        }
        if (const u64 dt = Read<u64>(state + DepthTarget)) {
            std::memcpy(tl_direct.pending.direct_rt_dt.db_regs,
                        reinterpret_cast<const void*>(dt + GnmTarget),
                        DirectDbWords * sizeof(u32));
            tl_direct.pending.direct_rt_dt.db_view = Read<u32>(dt + GnmTarget + 0x20u);
            tl_direct.pending.direct_rt_dt.db_htile_base = Read<u32>(dt + GnmTarget + 0x24u);
            tl_direct.pending.direct_rt_dt.db_htile_surface = Read<u32>(dt + GnmTarget + 0x28u);
            tl_direct.pending.direct_rt_dt.db_depth_info = Read<u32>(dt + GnmTarget + 0x2cu);
            tl_direct.pending.direct_rt_dt.db_extent = ds.db_extent;
        }
        tl_direct.pending.direct_rt_dt.aa_samples =
            BbRenderBoundaryCore::ComputeDirectRtDtSamples(tl_direct.pending.direct_rt_dt);
        SyncCaptureTable();
        if (tl_direct.capture_table && ds.vs_code) {
            const CompiledPlan* vs_cp = tl_direct.capture_table->Find(ds.vs_code);
            const CompiledPlan* ps_cp = ds.ps_code ? tl_direct.capture_table->Find(ds.ps_code) : nullptr;
            if (vs_cp && ((ds.ps_code == 0 && vs_cp->fits_compact) ||
                          (ps_cp && BbRenderBoundaryCore::CanPackTwoStages(*vs_cp, *ps_cp)))) {
                u8 val_cursor = 0;
                u8 cb_cursor = 0;
                ds.flat.flags = 0;
                ds.flat.spec_sig[0] = 0;
                ds.flat.spec_sig[1] = 0;
                CaptureCompactStage(vs_stage, 0, *vs_cp, ds.flat, val_cursor, cb_cursor);
                if (ps_cp) {
                    CaptureCompactStage(ps_stage, 1, *ps_cp, ds.flat, val_cursor, cb_cursor);
                }
                ds.flat.values_total = val_cursor;
                ds.flat.cb_size_total = cb_cursor;
                tl_direct.pending.compact_cb_total = cb_cursor;
                ds.flags |= DirectDrawFlagHasCompact;
            }
        }
        tl_direct.pending.valid = true;
        return;
    }
    if (IsFlatFill()) {
        if (Read<u64>(state + Stages + Hull * StageSize + StageShader) ||
            Read<u64>(state + Stages + Domain * StageSize + StageShader) ||
            Read<u64>(state + Stages + Geometry * StageSize + StageShader)) {
            tl_direct.pending.valid = false;
            return;
        }
        const u64 vs_stage = state + Stages + Vertex * StageSize;
        const u64 ps_stage = state + Stages + Pixel * StageSize;
        const u64 vs_shader = Read<u64>(vs_stage + StageShader);
        const u64 ps_shader = Read<u64>(ps_stage + StageShader);
        const u64 vs_code = vs_shader ? Read<u64>(vs_shader + ShaderCode) : 0;
        const u64 ps_code = ps_shader ? Read<u64>(ps_shader + ShaderCode) : 0;
        SyncCaptureTable();
        if (tl_direct.capture_table && vs_code) {
            const CompiledPlan* vs_cp = tl_direct.capture_table->Find(vs_code);
            const CompiledPlan* ps_cp = ps_code ? tl_direct.capture_table->Find(ps_code) : nullptr;
            if (vs_cp && ((ps_code == 0 && vs_cp->fits_compact) ||
                          (ps_cp && BbRenderBoundaryCore::CanPackTwoStages(*vs_cp, *ps_cp)))) {
                u8 val_cursor = 0;
                u8 cb_cursor = 0;
                tl_direct.pending.compact_snap.flags = 0;
                tl_direct.pending.compact_snap.spec_sig[0] = 0;
                tl_direct.pending.compact_snap.spec_sig[1] = 0;
                CaptureCompactStage(vs_stage, 0, *vs_cp, tl_direct.pending.compact_snap, val_cursor, cb_cursor);
                if (ps_cp) {
                    CaptureCompactStage(ps_stage, 1, *ps_cp, tl_direct.pending.compact_snap, val_cursor, cb_cursor);
                } else {
                    tl_direct.pending.compact_snap.plan_id[1] = 0;
                    tl_direct.pending.compact_snap.tex_count[1] = 0;
                    tl_direct.pending.compact_snap.samp_count[1] = 0;
                    tl_direct.pending.compact_snap.cb_count[1] = 0;
                    tl_direct.pending.compact_snap.tex_base[1] = val_cursor;
                    tl_direct.pending.compact_snap.samp_base[1] = val_cursor;
                    tl_direct.pending.compact_snap.cb_base[1] = val_cursor;
                    tl_direct.pending.compact_snap.cb_size_base[1] = cb_cursor;
                }
                tl_direct.pending.compact_snap.values_total = val_cursor;
                tl_direct.pending.compact_snap.cb_size_total = cb_cursor;
                tl_direct.pending.compact_cb_total = cb_cursor;
                tl_direct.pending.compact_plan[0] = vs_cp;
                tl_direct.pending.compact_plan[1] = ps_cp;
                tl_direct.pending.compact_state = state;
                tl_direct.pending.compact_vs_shader = vs_shader;
                tl_direct.pending.compact_ps_shader = ps_shader;
                tl_direct.pending.compact_cbs_resolved = false;
                tl_direct.pending.context = r->rdi;
                tl_direct.pending.compact = true;
                tl_direct.pending.valid = true;
                return;
            }
        }
        tl_direct.pending.compact = false;
        Record& d = tl_direct.pending.record;
        d.method = u32(tag);
        d.compute = false;
        d.shader[Vertex] = vs_code;
        d.shader[Pixel] = ps_code;
        tl_direct.pending.context = r->rdi;
        ReadStage(vs_stage, Vertex, d);
        ReadStage(ps_stage, Pixel, d);
        tl_direct.pending.valid = true;
        return;
    }
    tl_direct.pending.compact = false;
    StartRecord();
    Record& d = tl_direct.pending.record;
    d.method = u32(tag);
    tl_direct.pending.context = r->rdi;
    // Called from the mesh draw: its return address is in CG::MeshRenderer::drawMesh. From the
    // recompiled library the hooked method runs in the translator, whose frame address stands in
    // that slot instead: bbcpu_guest_return gives the caller's back.
    d.mesh = bbcpu_guest_return(Read<u64>(r->rsp)) - image_base - MeshDraw < MeshDrawSize;
    const u32 a = u32(r->rdx), b = u32(r->rcx), c = u32(r->r8);
    u32 first_index = 0;
    switch (tag) {
    case Draw: d.count = a, d.instances = 1, d.base_vertex = b; break;
    case DrawIndexed: d.count = a, first_index = b, d.instances = 1, d.base_vertex = c; break;
    case DrawInstanced: d.count = a, d.instances = b, d.base_vertex = c; break;
    case DrawIndexedInstanced: d.count = a, d.instances = b, first_index = c, d.base_vertex = u32(r->r9); break;
    default: break; // indirect: the counts are in memory
    }
    d.topology = Read<u32>(state + Topology);
    d.index_format = Read<u32>(state + IndexFormat);
    if (tag == DrawIndexed || tag == DrawIndexedInstanced) {
        const u64 buffer = Read<u64>(state + IndexBuffer);
        const u64 size = d.index_format == 0x2a ? 4 : 2;
        tl_direct.pending.managed_index = 0;
        if (buffer && !Read<u8>(buffer + BufferManaged)) {
            d.index_start = Read<u64>(buffer + BufferAddress) + Read<u32>(state + IndexOffset) + first_index * size;
        } else if (buffer) {
            tl_direct.pending.managed_index = buffer; // its address is asked for at libGnm's draw
            tl_direct.pending.managed_index_offset = Read<u32>(state + IndexOffset) + first_index * size;
        }
    }
    for (int s = 0; s < StageCount; ++s) {
        const u64 shader = Read<u64>(state + Stages + s * StageSize + StageShader);
        d.shader[s] = shader ? Read<u64>(shader + ShaderCode) : 0;
    }
    if (const u64 blend = Read<u64>(state + Blend)) {
        d.has_blend = true;
        d.target_mask = Read<u32>(blend);
        std::memcpy(d.blend, reinterpret_cast<const void*>(blend + 4), sizeof(d.blend));
    }
    if (const u64 depth_stencil = Read<u64>(state + DepthStencil)) {
        d.has_depth_stencil = true;
        d.depth_stencil_control = Read<u32>(depth_stencil);
        d.stencil_op_control = Read<u32>(depth_stencil + 4);
    }
    if (const u64 rasterizer = Read<u64>(state + Rasterizer)) {
        d.has_rasterizer = true;
        d.clip_control = Read<u32>(rasterizer);
        d.primitive_setup = Read<u32>(rasterizer + 4);
        // setScanModeControl's second argument: the viewport scissor applies only when it is set.
        d.scissor_enabled = Read<u8>(rasterizer + ScissorEnable) != 0;
    }
    d.stencil_reference = Read<u8>(state + StencilReference);
    std::memcpy(d.viewport, reinterpret_cast<const void*>(state + Viewports), sizeof(d.viewport));
    std::memcpy(d.scissor, reinterpret_cast<const void*>(state + Scissors), sizeof(d.scissor));
    std::memcpy(d.blend_color, reinterpret_cast<const void*>(state + BlendColor), sizeof(d.blend_color));
    std::memcpy(d.depth_bounds, reinterpret_cast<const void*>(state + DepthBounds), sizeof(d.depth_bounds));
    for (int i = 0; i < 8; ++i) {
        const u64 target = Read<u64>(state + RenderTargets + 8 * i);
        d.color_target[i] = target ? u64(Read<u32>(target + GnmTarget + ColorBase)) << 8 : 0;
    }
    const u64 depth = Read<u64>(state + DepthTarget);
    d.depth_target = depth ? u64(Read<u32>(depth + GnmTarget + DepthReadBase)) << 8 : 0;
    ReadResources(state, d);
    tl_direct.pending.valid = true;
}

bool FileAndTagCmdbuf(Pending& p, u64 buffer);

bool FileDirectAndTagCmdbuf(Pending& p, u64 buffer) {
    p.valid = false;
    u32* at = reinterpret_cast<u32*>(Read<u64>(buffer + CommandPointer));
    const u64 end = Read<u64>(buffer + CommandEnd);
    if (end < reinterpret_cast<u64>(at + 3)) {
        if (track_stats) {
            no_room.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    DirectDrawState& ds = p.direct_state;
    if (p.managed_index) {
        const u64 geometry = p.context + ContextGeometryManager;
        ds.index_base =
            BbGuest::Call<u64>(image_base + GeometryManagerAddressOf, geometry,
                               p.managed_index + BufferHandle) +
            p.managed_index_offset;
        p.managed_index = 0;
    }
    if (ds.flags & DirectDrawFlagHasCompact) {
        const u64 manager = p.context + ContextBufferManager;
        for (u32 i = 0; i < p.compact_cb_total; ++i) {
            const u64 cb = p.compact_cb_ptrs[i];
            ds.flat.values[p.compact_cb_pos[i]] =
                cb ? BbRenderBoundaryCore::LookupConstantBufferAddress(manager, cb + ConstantBufferHandle)
                   : 0;
        }
    }
    const u64 number = BbRenderBoundaryCore::AllocateKey(next_number, p.key_range);
    ds.key = number;
    ds.flat.key = number;
    ds.dirty = tl_direct.shadow.ComputeDirty(ds);
    if (!direct_draw_ring.Publish(ds)) {
        if (track_stats) {
            no_room.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    if (direct_check && direct_check_rt_dt_slots) {
        DirectCheckRtDtSlot& rs =
            direct_check_rt_dt_slots[std::size_t(number) & (DirectDrawSlots - 1u)];
        u32 s = rs.sequence.load(std::memory_order_relaxed);
        if ((s & 1u) == 0u &&
            rs.sequence.compare_exchange_strong(s, s + 1u, std::memory_order_acq_rel,
                                                std::memory_order_relaxed)) {
            std::atomic_thread_fence(std::memory_order_release);
            rs.key = number;
            rs.snap = p.direct_rt_dt;
            rs.sequence.store(s + 2u, std::memory_order_release);
        }
    }
    tl_direct.shadow.Commit(ds, ds.dirty);
    at[0] = NopTwoDwords;
    at[1] = TagDirectDraw;
    at[2] = u32(number);
    const u64 next = reinterpret_cast<u64>(at + 3);
    std::memcpy(reinterpret_cast<void*>(buffer + CommandPointer), &next, sizeof(next));
    return true;
}

void HandleGnmDraw(u64 buffer, u64 ret_addr) {
    Pending& p = tl_direct.pending;
    if (!p.valid || (p.direct ? p.direct_is_compute : (!p.compact && p.record.compute))) {
        if (direct_mode && !tl_direct.in_fallback) {
            // An unhooked Gnm::draw* (e.g. SurfaceOps clear/resolve) can overwrite GPU registers
            // between two direct draws; force the next direct draw to re-sync via fallback.
            tl_direct.shadow.OnModeSwitch();
        }
        if (track_stats) {
            gnm_without_method.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    const u64 back = ret_addr - image_base;
    if (p.direct) {
        const u64 method = p.direct_state.method;
        if (back - method_offsets[method] >= method_sizes[method]) {
            tl_direct.shadow.MarkDirty(All);
            if (track_stats) {
                gnm_nested.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        if (FileDirectAndTagCmdbuf(p, buffer) && track_stats) {
            ++tl_stats.filed;
        }
        return;
    }
    if (direct_mode && tl_direct.in_fallback) {
        // Native C fallback invokes libGnm from host code (no guest method return address).
    } else if (!p.compact) {
        // Only the method's own draw takes the record: a draw the method makes through something else
        // first (a fast-clear resolve when a render target changes) returns elsewhere.
        const u64 method = p.record.method;
        if (back - method_offsets[method] >= method_sizes[method]) {
            if (track_stats) {
                gnm_nested.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
    } else {
        // Fast range check across all 6 CG::GraphicsContext draw methods (0x21696c0..0x2169b92).
        if (back - method_offsets[0] >= (method_offsets[Methods - 1] + method_sizes[Methods - 1] - method_offsets[0])) {
            if (track_stats) {
                gnm_nested.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
    }
    // Always restore bypassed dirty bits into ResourceBinder before returning so any subsequent
    // non-bypassed draw flushes all accumulated changes cleanly.
    RestoreBypassDirty(p);
    if (FileAndTagCmdbuf(p, buffer) && track_stats) {
        ++tl_stats.filed;
    }
}

void __attribute__((sysv_abi)) OnGnmDraw(u64, const Core::GuestRegisterSnapshot* r) {
    HandleGnmDraw(r->rdi, Read<u64>(r->rsp));
}

void OnNativeGnmDraw(void* cmdbuf, u64 ret_addr) {
    HandleGnmDraw(reinterpret_cast<u64>(cmdbuf), ret_addr);
}

// The pending record filed under a new number, and a NOP naming it written into the command
// buffer (rdi: libGnm's DrawCommandBuffer) just before the packet libGnm is about to write.
bool FileAndTagCmdbuf(Pending& p, u64 buffer) {
    p.valid = false;
    u32* at = reinterpret_cast<u32*>(Read<u64>(buffer + CommandPointer));
    const u64 end = Read<u64>(buffer + CommandEnd);
    if (end < reinterpret_cast<u64>(at + 3)) {
        if (track_stats) {
            no_room.fetch_add(1, std::memory_order_relaxed); // the draw refills the buffer itself
        }
        return false;
    }
    // The binder has run: the buffer manager knows this draw's constant buffers.
    const u64 manager = p.context + ContextBufferManager;
    if (p.compact) {
        if (!p.compact_cbs_resolved) {
            for (u32 i = 0; i < p.compact_cb_total; ++i) {
                const u64 cb = p.compact_cb_ptrs[i];
                p.compact_snap.values[p.compact_cb_pos[i]] =
                    cb ? BbRenderBoundaryCore::LookupConstantBufferAddress(manager, cb + ConstantBufferHandle) : 0;
            }
        }
        const u64 number = BbRenderBoundaryCore::AllocateKey(next_number, p.key_range);
        p.compact_snap.key = number;
        if (!BbRenderBoundaryCore::WriteCompactSlot(compact_slots, p.compact_snap)) {
            p.learn_meta.valid = 0;
            if (track_stats) {
                no_room.fetch_add(1, std::memory_order_relaxed);
            }
            return false;
        }
        if (direct_mode && p.learn_meta.valid && direct_learn_slots) {
            BbRenderBoundaryCore::WriteDirectLearnSlot(direct_learn_slots, number, p.learn_meta);
            p.learn_meta.valid = 0;
        }
        at[0] = NopTwoDwords;
        at[1] = TagPayload;
        at[2] = u32(number);
        const u64 next = reinterpret_cast<u64>(at + 3);
        std::memcpy(reinterpret_cast<void*>(buffer + CommandPointer), &next, sizeof(next));
        return true;
    }
    const auto resolve_stage = [&](int s) {
        for (u32 i = 0; i < 14; ++i) {
            if (const u64 cb = p.constant_buffer[s][i]) {
                const u64 key = cb + ConstantBufferHandle;
                if (IsFlatFill()) {
                    p.record.stage[s].constant_buffer_address[i] =
                        BbRenderBoundaryCore::LookupConstantBufferAddress(manager, key);
                } else {
                    const u64 guest_addr =
                        BbGuest::Call<u64>(image_base + BufferManagerAddressOf, manager, key);
                    if (flat_mode == FlatCheck) {
                        const u64 fast_addr =
                            BbRenderBoundaryCore::LookupConstantBufferAddress(manager, key);
                        cb_lookup_checked.fetch_add(1, std::memory_order_relaxed);
                        if (fast_addr != guest_addr) {
                            const u64 n = cb_lookup_differ.fetch_add(1, std::memory_order_relaxed);
                            if (n < 3) {
                                std::printf("Render boundary: CB lookup differs: inline %#llx, guest %#llx\n",
                                            static_cast<unsigned long long>(fast_addr),
                                            static_cast<unsigned long long>(guest_addr));
                            }
                        }
                    }
                    p.record.stage[s].constant_buffer_address[i] = guest_addr;
                }
            } else if (IsFlatFill()) {
                p.record.stage[s].constant_buffer_address[i] = 0;
            }
        }
    };
    if (IsFlatFill()) {
        if (p.record.compute) {
            if (p.record.shader[0]) {
                resolve_stage(0);
            }
        } else {
            if (p.record.shader[Vertex]) {
                resolve_stage(Vertex);
            }
            if (p.record.shader[Pixel]) {
                resolve_stage(Pixel);
            }
        }
        const u64 number = BbRenderBoundaryCore::AllocateKey(next_number, p.key_range);
        const auto make_view = [](const Record::Resources& r) {
            return FlatOverflowStageView{
                r.sampler, r.constant_buffer_size, r.constant_buffer_address, r.textures, r.texture};
        };
        const FlatOverflowStageView v0 = make_view(p.record.stage[p.record.compute ? 0 : Vertex]);
        const FlatOverflowStageView v1 = make_view(p.record.stage[Pixel]);
        const bool is_compute = p.record.compute;
        const bool filed_ok = BbRenderBoundaryCore::WriteFlatOverflow(
            flat_overflow_slots, number, is_compute,
            p.record.shader[is_compute ? 0 : Vertex], &v0,
            is_compute ? 0u : p.record.shader[Pixel], is_compute ? nullptr : &v1,
            is_compute ? p.record.stage[0].writable : nullptr);
        if (!filed_ok ||
            !BbRenderBoundaryCore::WriteCompactOverflow(
                compact_slots, number, is_compute ? CompactFlagCompute : 0u)) {
            p.learn_meta.valid = 0;
            if (track_stats) {
                no_room.fetch_add(1, std::memory_order_relaxed);
            }
            return false;
        }
        if (direct_mode && p.learn_meta.valid && !is_compute && direct_learn_slots) {
            BbRenderBoundaryCore::WriteDirectLearnSlot(direct_learn_slots, number, p.learn_meta);
            p.learn_meta.valid = 0;
        }
        at[0] = NopTwoDwords;
        at[1] = TagPayload;
        at[2] = u32(number);
        const u64 next = reinterpret_cast<u64>(at + 3);
        std::memcpy(reinterpret_cast<void*>(buffer + CommandPointer), &next, sizeof(next));
        return true;
    }
    for (int s = 0; s < StageCount; ++s) {
        resolve_stage(s);
    }
    const u64 geometry = p.context + ContextGeometryManager;
    if (p.managed_index) {
        p.record.index_start =
            BbGuest::Call<u64>(image_base + GeometryManagerAddressOf, geometry, p.managed_index + BufferHandle) +
            p.managed_index_offset;
    }
    for (u32 n = 0; n < 32; ++n) {
        if (p.managed_vertex[n]) {
            p.record.vertex_address[n] +=
                BbGuest::Call<u64>(image_base + GeometryManagerAddressOf, geometry, p.managed_vertex[n] + BufferHandle);
        }
    }
    const u64 number = BbRenderBoundaryCore::AllocateKey(next_number, p.key_range);
    p.record.key = number;
    if (!File(p.record)) {
        if (track_stats) {
            no_room.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    if (compact_slots && !BbRenderBoundaryCore::WriteCompactOverflow(
                             compact_slots, number, p.record.compute ? CompactFlagCompute : 0u)) {
        if (track_stats) {
            no_room.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    at[0] = NopTwoDwords;
    at[1] = TagPayload;
    at[2] = u32(number);
    const u64 next = reinterpret_cast<u64>(at + 3);
    std::memcpy(reinterpret_cast<void*>(buffer + CommandPointer), &next, sizeof(next));
    return true;
}

// N2.4: commitCompute (rsi: the context, rdx: the ComputeState): the dispatch's record.
void __attribute__((sysv_abi)) OnCompute(u64, const Core::GuestRegisterSnapshot* r) {
    RestoreBypassDirty();
    tl_last_binder = 0;
    if (track_stats) {
        compute_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (direct_check) {
        tl_direct.shadow.OnModeSwitch();
        DirectDispatchState& dd = tl_direct.pending.direct_dispatch;
        dd = DirectDispatchState{};
        tl_direct.pending.direct = true;
        tl_direct.pending.direct_is_compute = true;
        tl_direct.pending.compact = false;
        tl_direct.pending.context = r->rsi;
        const u64 stage = r->rdx + ComputeStage;
        const u64 shader = Read<u64>(stage + StageShader);
        dd.cs_code = shader ? Read<u64>(shader + ShaderCode) : 0;
        for (u32 i = 0; i < WritableSlots; ++i) {
            dd.writable[i] = Read<u64>(r->rdx + ComputeWritable + 8u * u64(i));
        }
        tl_direct.pending.valid = true;
        return;
    }
    if (!IsFlatFill()) {
        StartRecord();
    }
    tl_direct.pending.direct = false;
    tl_direct.pending.compact = false;
    Record& d = tl_direct.pending.record;
    d.compute = true;
    tl_direct.pending.context = r->rsi;
    const u64 stage = r->rdx + ComputeStage;
    const u64 shader = Read<u64>(stage + StageShader);
    d.shader[0] = shader ? Read<u64>(shader + ShaderCode) : 0;
    ReadStage(stage, 0, d);
    for (u32 i = 0; i < WritableSlots; ++i) {
        d.stage[0].writable[i] = Read<u64>(r->rdx + ComputeWritable + 8 * i);
    }
    tl_direct.pending.valid = true;
}

// libGnm's dispatch after commitCompute: the dispatch takes the compute record (a draw method's
// record is left for its own draw).
void __attribute__((sysv_abi)) OnGnmDispatch(u64, const Core::GuestRegisterSnapshot* r) {
    Pending& p = tl_direct.pending;
    if (direct_check) {
        if (!p.valid || !p.direct || !p.direct_is_compute) {
            if (track_stats) {
                gnm_dispatch_without_state.fetch_add(1, std::memory_order_relaxed);
                CountDispatchSite(bbcpu_guest_return(Read<u64>(r->rsp)) - image_base);
            }
            return;
        }
        p.valid = false;
        const u64 buffer = r->rdi;
        u32* at = reinterpret_cast<u32*>(Read<u64>(buffer + CommandPointer));
        const u64 end = Read<u64>(buffer + CommandEnd);
        if (end < reinterpret_cast<u64>(at + 3)) {
            if (track_stats) {
                no_room.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        const u64 number = BbRenderBoundaryCore::AllocateKey(next_number, p.key_range);
        p.direct_dispatch.key = number;
        if (!direct_dispatch_ring.Publish(p.direct_dispatch)) {
            if (track_stats) {
                no_room.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        at[0] = NopTwoDwords;
        at[1] = TagDirectDispatch;
        at[2] = u32(number);
        const u64 next = reinterpret_cast<u64>(at + 3);
        std::memcpy(reinterpret_cast<void*>(buffer + CommandPointer), &next, sizeof(next));
        if (track_stats) {
            dispatches_filed.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    if (!p.valid || p.compact || !p.record.compute) {
        if (track_stats) {
            gnm_dispatch_without_state.fetch_add(1, std::memory_order_relaxed);
            CountDispatchSite(bbcpu_guest_return(Read<u64>(r->rsp)) - image_base);
        }
        return;
    }
    if (FileAndTagCmdbuf(p, r->rdi) && track_stats) {
        dispatches_filed.fetch_add(1, std::memory_order_relaxed);
    }
}

// The packet reader's side: GPU thread only.
enum Field {
    Found, Missing, TopologyField, IndexTypeField, CountField, InstancesField, IndexStartField,
    TargetMaskField, BlendField, DepthStencilField, StencilOpField, ClipField, PrimitiveSetupField,
    StencilReferenceField, ViewportField, ScissorField, BlendColorField, DepthBoundsField, ColorTargetField,
    DepthTargetField, Fields
};
constexpr const char* field_names[Fields] = {
    "found", "missing", "topology", "index type", "count", "instances", "index start", "target mask", "blend",
    "depth-stencil", "stencil ops", "clip", "primitive setup", "stencil reference", "viewport", "scissor",
    "blend colour", "depth bounds", "colour target", "depth target"};
struct Tally {
    u64 compared[Fields], differ[Fields];
    u64 shader_compared[StageCount], shader_differ[StageCount];
} tally;
u64 last_report = 0;
// The first differences printed: three per field, three for the shaders.
int examples_printed[Fields] = {}, shader_examples_left = 3;
// The last tag read: its payload magic, its number, and where the packet after it starts.
u32 tag_payload = 0;
u64 tag_number = 0;
const void* tag_next = nullptr;
// Stage 5B direct-check counters (GPU thread only).
constexpr std::size_t DirectFieldCount = static_cast<std::size_t>(DirectField::FieldCount);
struct DirectTally {
    u64 draws = 0;
    u64 matched = 0;
    u64 mismatch = 0;
    u64 missing = 0;
    u64 dispatches = 0;
    u64 dispatch_matched = 0;
    u64 dispatch_missing = 0;
    u64 field_compared[DirectFieldCount] = {};
    u64 field_differ[DirectFieldCount] = {};
    u32 mismatch_examples_printed = 0;
} direct_tally;

u64 NowMs() {
    return u64(std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count());
}

template <typename T>
u32 Raw(const T& value) {
    static_assert(sizeof(T) == 4);
    u32 raw;
    std::memcpy(&raw, &value, 4);
    return raw;
}

bool Near(float a, float b) {
    return a - b < 1e-3f && b - a < 1e-3f;
}

// Direct3D 11's topology order without gaps (annotations: CgDrawState.topology) to GCN's.
u32 ExpectedPrimitive(u32 topology) {
    constexpr u32 map[] = {0, 1, 2, 3, 4, 6, 10, 11, 12, 13};
    return topology < 10 ? map[topology] : u32(AmdGpu::PrimitiveType::PatchPrimitive);
}

void Compare(Field field, bool equal, const char* what, u64 expected, u64 actual) {
    ++tally.compared[field];
    if (!equal) {
        ++tally.differ[field];
        if (examples_printed[field] < 3) {
            ++examples_printed[field];
            std::printf("Render boundary: %s differs: the draw state says %#llx, the packets %#llx\n", what,
                        static_cast<unsigned long long>(expected), static_cast<unsigned long long>(actual));
        }
    }
}

void CompareOutputs(const Record& d, const AmdGpu::Regs& regs) {
    if (d.has_blend) {
        Compare(TargetMaskField, d.target_mask == Raw(regs.color_target_mask), "target mask", d.target_mask,
                Raw(regs.color_target_mask));
        for (int i = 0; i < 8; ++i) {
            if (d.color_target[i]) {
                Compare(BlendField, d.blend[i] == Raw(regs.blend_control[i]), "blend", d.blend[i],
                        Raw(regs.blend_control[i]));
            }
        }
    }
    if (d.has_depth_stencil) {
        Compare(DepthStencilField, d.depth_stencil_control == Raw(regs.depth_control), "depth-stencil",
                d.depth_stencil_control, Raw(regs.depth_control));
        Compare(StencilOpField, d.stencil_op_control == Raw(regs.stencil_control), "stencil ops",
                d.stencil_op_control, Raw(regs.stencil_control));
    }
    if (d.has_rasterizer) {
        Compare(ClipField, d.clip_control == Raw(regs.clipper_control), "clip", d.clip_control,
                Raw(regs.clipper_control));
        Compare(PrimitiveSetupField, d.primitive_setup == Raw(regs.polygon_control), "primitive setup",
                d.primitive_setup, Raw(regs.polygon_control));
    }
    Compare(StencilReferenceField, d.stencil_reference == regs.stencil_ref_front.stencil_test_val,
            "stencil reference", d.stencil_reference, regs.stencil_ref_front.stencil_test_val);
    // Viewport 0 (x, y, width, height, min and max depth) against the scale the hardware gets.
    const auto& v = regs.viewports[0];
    const bool viewport = Near(v.xscale, d.viewport[2] / 2) && Near(v.yscale < 0 ? -v.yscale : v.yscale, d.viewport[3] / 2) &&
                          Near(v.xoffset, d.viewport[0] + d.viewport[2] / 2) &&
                          Near(v.yoffset, d.viewport[1] + d.viewport[3] / 2);
    Compare(ViewportField, viewport, "viewport width (x100)", u64(d.viewport[2] * 100), u64(v.xscale * 200));
    if (d.scissor_enabled) {
        const auto& s = regs.viewport_scissors[0];
        const bool scissor = s.top_left_x == u32(d.scissor[0] < 0 ? 0 : d.scissor[0]) &&
                             s.top_left_y == u32(d.scissor[1] < 0 ? 0 : d.scissor[1]) &&
                             s.bottom_right_x == u32(d.scissor[2] < 0 ? 0 : d.scissor[2]) &&
                             s.bottom_right_y == u32(d.scissor[3] < 0 ? 0 : d.scissor[3]);
        Compare(ScissorField, scissor, "scissor right", u64(d.scissor[2]), s.bottom_right_x);
    }
    bool blend_color = true;
    for (int i = 0; i < 4; ++i) {
        blend_color = blend_color && d.blend_color[i] == regs.blend_constants[i];
    }
    Compare(BlendColorField, blend_color, "blend colour red (x1000)", u64(d.blend_color[0] * 1000),
            u64(regs.blend_constants[0] * 1000));
    Compare(DepthBoundsField, d.depth_bounds[0] == regs.depth_bounds_min && d.depth_bounds[1] == regs.depth_bounds_max,
            "depth bounds max (x1000)", u64(d.depth_bounds[1] * 1000), u64(regs.depth_bounds_max * 1000));
    for (int i = 0; i < 8; ++i) {
        if (d.color_target[i]) {
            const u64 actual = regs.color_buffers[i].Address();
            Compare(ColorTargetField, d.color_target[i] == actual, "colour target", d.color_target[i], actual);
        }
    }
    if (d.depth_target) {
        const u64 actual = regs.depth_buffer.DepthAddress();
        Compare(DepthTargetField, d.depth_target == actual, "depth target", d.depth_target, actual);
    }
}

// What the shaders read (the draw-preparation worker's sharps) against the draw state's resources.
// What the shaders read (the draw-preparation worker's sharps) against the draw state's slots. For
// each shader the slots a resource could come from are intersected over its draws: one slot left
// is the resource's slot; none means it does not come from a fixed slot.
enum Resource { Texture, Sampler, ConstantBuffer, VertexBuffer, Resources };
constexpr const char* resource_names[Resources] = {"textures", "samplers", "constant buffers", "vertex attributes"};
struct ResourceTally {
    u64 read[Resources], found[Resources], unprepared, prepared;
} resources;

struct SlotMap {
    std::vector<std::bitset<ImageSlots>> images;
    std::vector<std::bitset<16>> samplers;
    std::vector<std::bitset<BufferSlots>> buffers; // the null buffer keeps every bit
    std::vector<std::bitset<32>> attributes;
    std::vector<s64> attribute_offsets; // the V#'s address less its slot's; INT64_MIN: not fixed
    bool started = false;
    // N2.3: per constant buffer its V#'s dwords as the walker left them in the flattened user data
    // (the draw state gives only the address and size), and the draws the map was learnt from.
    std::vector<std::array<u32, 4>> buffer_raw;
    std::vector<bool> buffer_raw_known;
    u64 draws = 0;
    std::vector<u64> code_addresses; // many CgShader copies may share one binary hash / Program
    bool has_plan = false;
    bool plan_dirty = true;
    bool needs_republish = false;
    bool has_sampler_diag = false;
    u64 diag_pgm_hash = 0;
    u32 diag_samp_k = 0;
    u8 diag_samp_post_op = 0;
    u8 diag_samp_load_mask = 0;
    u32 diag_samp_raw[4] = {};
    u64 diag_r_samplers[16] = {};
    std::vector<std::array<u32, 4>> sampler_const;
    std::vector<bool> sampler_const_seen;
    std::vector<bool> sampler_const_valid;
};

inline const Shader::Info* StageShaderInfo(const Vulkan::Program* prog) {
    return prog ? (prog->info_template ? prog->info_template.get() : &prog->info) : nullptr;
}

bool NoteCodeAddress(SlotMap& map, u64 code_address) {
    if (!code_address || map.code_addresses.size() >= 256u) {
        return false;
    }
    if (std::find(map.code_addresses.begin(), map.code_addresses.end(), code_address) !=
        map.code_addresses.end()) {
        return false;
    }
    map.code_addresses.push_back(code_address);
    map.plan_dirty = true;
    return true;
}
struct PairHash {
    std::size_t operator()(const std::pair<const void*, u64>& key) const {
        return std::hash<const void*>()(key.first) ^ std::hash<u64>()(key.second) * 0x9e3779b97f4a7c15ull;
    }
};
// By the shader program; vertex attributes by the vertex program and the draw state's input layout.
std::unordered_map<std::pair<const void*, u64>, SlotMap, PairHash> slot_maps;

template <std::size_t N>
bool Narrow(std::vector<std::bitset<N>>& list, std::size_t k, const std::bitset<N>& candidates, bool started) {
    bool changed = false;
    if (list.size() <= k) {
        list.resize(k + 1);
        list[k].set();
        changed = true;
    }
    const std::bitset<N> before = list[k];
    if (!started) {
        list[k] = candidates;
    } else {
        list[k] &= candidates;
    }
    return changed || list[k] != before;
}

template <std::size_t N>
u32 FirstSlot(const std::bitset<N>& bits) {
    for (u32 i = 0; i < N; ++i) {
        if (bits[i]) {
            return i;
        }
    }
    return N;
}

// BB_RENDER_BOUNDARY=mesh: a mesh draw's resources from the draw state, through the slot maps, in
// place of the ones the draw-preparation worker read from the user data. The arrays are the
// submission's; the GPU thread binds from them after this.
struct Taken {
    u64 draws, resources, differed;
} taken;

static_assert(sizeof(AmdGpu::Sampler) == 16 && sizeof(AmdGpu::Image) == 32, "the S# and T# copied from the engine");

template <typename T>
void Take(const T& from, const T& into_const) {
    T& into = const_cast<T&>(into_const);
    ++taken.resources;
    if (std::memcmp(&from, &into, sizeof(T)) != 0) {
        ++taken.differed;
        std::memcpy(&into, &from, sizeof(T));
    }
}

void TakeResources(const Vulkan::PreparedStage& p, const Record::Resources& r, const SlotMap& map) {
    for (u32 k = 0; k < p.num_images && k < map.images.size(); ++k) {
        const u32 slot = FirstSlot(map.images[k]);
        if (slot < r.textures && r.texture[slot]) {
            AmdGpu::Image sharp;
            std::memcpy(&sharp, reinterpret_cast<const void*>(r.texture[slot] + TextureSharp), sizeof(sharp));
            Take(sharp, p.image_sharps[k]);
        }
    }
    const Shader::Info* sinfo = StageShaderInfo(p.program);
    for (u32 k = 0; k < p.num_samplers && k < map.samplers.size(); ++k) {
        if (map.samplers[k].all()) {
            continue; // immediate sampler
        }
        if (sinfo && k < sinfo->samplers.size() &&
            sinfo->samplers[k].post_op != Shader::SharpFetchPostOp::None) {
            continue; // keep post-op'd sampler sharp
        }
        const u32 slot = FirstSlot(map.samplers[k]);
        if (slot < 16 && r.sampler[slot]) {
            AmdGpu::Sampler sharp;
            std::memcpy(&sharp, reinterpret_cast<const void*>(r.sampler[slot]), sizeof(sharp));
            Take(sharp, p.sampler_sharps[k]);
        }
    }
    for (u32 k = 0; k < p.num_buffers && k < map.buffers.size(); ++k) {
        const AmdGpu::Buffer& worker = p.buffer_sharps[k];
        const u32 slot = FirstSlot(map.buffers[k]);
        if (map.buffers[k].all() || slot >= 14 || !r.constant_buffer_address[slot]) {
            continue; // the null buffer, or no slot
        }
        AmdGpu::Buffer sharp = worker; // initAsConstantBuffer's other fields
        sharp.base_address = r.constant_buffer_address[slot];
        sharp.num_records = (r.constant_buffer_size[slot] + 15) / 16;
        Take(sharp, worker);
    }
}

void TakeVertexBuffers(const Vulkan::PreparedDraw& prepared, const Record& d, const SlotMap& map) {
    for (u32 k = 0; k < prepared.vertex.count && k < map.attributes.size(); ++k) {
        const u32 slot = FirstSlot(map.attributes[k]);
        const s64 offset = k < map.attribute_offsets.size() ? map.attribute_offsets[k] : INT64_MIN;
        if (slot >= 32 || offset == INT64_MIN || !d.vertex_address[slot]) {
            continue;
        }
        const AmdGpu::Buffer& worker = prepared.vertex.buffers[k];
        AmdGpu::Buffer sharp = worker; // the format and record count are the attribute's
        sharp.base_address = d.vertex_address[slot] + offset;
        sharp.stride = d.vertex_stride[slot];
        Take(sharp, worker);
    }
}

// N2's inventory: per shader program, how its resources reach it. A sharp dword comes from a
// user-data register (flat offset below 16), from a table the walker flattened (16 and above) or
// is a constant of the shader's.
struct ProgramInventory {
    Shader::HwStage stage;
    u64 hash, draws = 0, mesh_draws = 0;
    u32 images = 0, samplers = 0, buffers = 0, special_buffers = 0;
    u32 from_registers = 0, from_tables = 0, constant = 0; // sharps, by where most of their dwords come from
    u32 registers = 0, registers_for_sharps = 0, flattened_dwords = 0;
    bool dynamic_constants = false, immediate_constants = false;
};
std::unordered_map<const void*, ProgramInventory> inventory;

template <typename Fetch>
void Classify(const Fetch& fetch, ProgramInventory& e, u32& sharp_registers) {
    u32 registers = 0, tables = 0, constants = 0;
    for (std::size_t i = 0; i < fetch.offsets.size(); ++i) {
        if (!(fetch.load_mask >> i & 1)) {
            ++constants;
        } else if (fetch.offsets[i] < 16) {
            ++registers;
            sharp_registers |= 1u << fetch.offsets[i];
        } else {
            ++tables;
        }
    }
    (registers >= tables && registers >= constants ? e.from_registers : tables >= constants ? e.from_tables : e.constant) += 1;
}

ProgramInventory& Inventory(const Vulkan::PreparedStage& p) {
    auto [it, fresh] = inventory.try_emplace(p.program);
    ProgramInventory& e = it->second;
    if (fresh) {
        const Shader::Info& info = p.program->info;
        e.stage = p.hw_stage;
        e.hash = info.pgm_hash;
        u32 sharp_registers = 0;
        for (const auto& image : info.images) {
            ++e.images;
            Classify(image.sharp_fetch, e, sharp_registers);
        }
        for (const auto& sampler : info.samplers) {
            ++e.samplers;
            Classify(sampler.sharp_fetch, e, sharp_registers);
        }
        for (const auto& buffer : info.buffers) {
            if (buffer.IsSpecial()) {
                ++e.special_buffers;
                continue;
            }
            ++e.buffers;
            Classify(buffer.sharp_fetch, e, sharp_registers);
        }
        e.registers = info.ud_mask.NumRegs();
        e.registers_for_sharps = std::popcount(sharp_registers);
        e.flattened_dwords = info.srt_info.flattened_bufsize_dw;
        const u32 readconst = u32(info.readconst_types);
        e.immediate_constants = readconst & u32(Shader::Info::ReadConstType::Immediate);
        e.dynamic_constants = readconst & u32(Shader::Info::ReadConstType::Dynamic);
    }
    return e;
}

void ReportInventory() {
    u64 programs = 0, draws = 0, mesh = 0, sharps[3] = {}, special = 0, extra_registers = 0, dynamic = 0, immediate = 0;
    for (const auto& [program, e] : inventory) {
        ++programs;
        draws += e.draws;
        mesh += e.mesh_draws;
        sharps[0] += e.from_registers, sharps[1] += e.from_tables, sharps[2] += e.constant;
        special += e.special_buffers != 0;
        extra_registers += e.registers > e.registers_for_sharps;
        dynamic += e.dynamic_constants;
        immediate += e.immediate_constants;
    }
    std::printf("Render boundary: inventory: %llu programs in %llu stage draws (%llu of mesh draws); sharps from "
                "user-data registers %llu, from tables %llu, constant %llu; programs reading user-data registers "
                "beyond their sharps %llu, with special buffers %llu, constant reads immediate %llu, dynamic %llu\n",
                static_cast<unsigned long long>(programs), static_cast<unsigned long long>(draws),
                static_cast<unsigned long long>(mesh), static_cast<unsigned long long>(sharps[0]),
                static_cast<unsigned long long>(sharps[1]), static_cast<unsigned long long>(sharps[2]),
                static_cast<unsigned long long>(extra_registers), static_cast<unsigned long long>(special),
                static_cast<unsigned long long>(immediate), static_cast<unsigned long long>(dynamic));
    // Per program, for the plan (BB_RENDER_BOUNDARY_INVENTORY=path): counts only.
    static const char* path = std::getenv("BB_RENDER_BOUNDARY_INVENTORY");
    if (path) {
        if (FILE* f = std::fopen(path, "w")) {
            std::fprintf(f, "hash,stage,draws,mesh_draws,images,samplers,buffers,special_buffers,sharps_from_registers,"
                            "sharps_from_tables,sharps_constant,registers,registers_for_sharps,flattened_dwords,"
                            "immediate_constants,dynamic_constants\n");
            for (const auto& [program, e] : inventory) {
                std::fprintf(f, "%016llx,%u,%llu,%llu,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%d,%d\n",
                             static_cast<unsigned long long>(e.hash), u32(e.stage),
                             static_cast<unsigned long long>(e.draws), static_cast<unsigned long long>(e.mesh_draws),
                             e.images, e.samplers, e.buffers, e.special_buffers, e.from_registers, e.from_tables,
                             e.constant, e.registers, e.registers_for_sharps, e.flattened_dwords,
                             e.immediate_constants, e.dynamic_constants);
            }
            std::fclose(f);
        }
    }
}

// A stage's slot map learnt from one draw or dispatch: for each resource the shader read (the
// walker's sharps in `p`), the record's slots that held it.
void LearnStage(const Vulkan::PreparedStage& p, const Record& d, int s,
                const AmdGpu::Sampler* learn_samplers = nullptr) {
    ProgramInventory& entry = Inventory(p);
    ++entry.draws;
    entry.mesh_draws += d.mesh;
    const auto& r = d.stage[s];
    u32 texture_hash[ImageSlots], sampler_hash[16];
    for (u32 w = 0; w < WritableSlots; ++w) {
        texture_hash[StageTextureSlots + w] =
            r.writable[w] ? SlotHash(reinterpret_cast<const void*>(r.writable[w] + WritableSharp), sizeof(AmdGpu::Image))
                          : 0;
    }
    for (u32 slot = 0; slot < StageTextureSlots; ++slot) {
        texture_hash[slot] = slot < r.textures && r.texture[slot]
                                 ? SlotHash(reinterpret_cast<const void*>(r.texture[slot] + TextureSharp),
                                            sizeof(AmdGpu::Image))
                                 : 0;
    }
    for (u32 slot = 0; slot < 16; ++slot) {
        sampler_hash[slot] = r.sampler[slot] ? SlotHash(reinterpret_cast<const void*>(r.sampler[slot]), 16) : 0;
    }
    SlotMap& map = slot_maps[{p.program, 0}];
    if (s >= 0 && s < StageCount) {
        NoteCodeAddress(map, d.shader[s]);
    }
    for (u32 k = 0; k < p.num_images; ++k) {
        const u32 hash = SlotHash(&p.image_sharps[k], sizeof(AmdGpu::Image));
        std::bitset<ImageSlots> candidates;
        for (u32 slot = 0; slot < ImageSlots; ++slot) {
            candidates[slot] = texture_hash[slot] == hash;
        }
        ++resources.read[Texture];
        resources.found[Texture] += candidates.any();
        if (Narrow(map.images, k, candidates, map.started)) {
            map.plan_dirty = true;
        }
    }
    const AmdGpu::Sampler* const sampler_src = learn_samplers ? learn_samplers : p.sampler_sharps;
    const Shader::Info* sinfo = StageShaderInfo(p.program);
    for (u32 k = 0; k < p.num_samplers; ++k) {
        const bool is_imm = sinfo && k < sinfo->samplers.size() &&
                            sinfo->samplers[k].sharp_fetch.load_mask == 0;
        if (is_imm) {
            std::bitset<16> all;
            all.set();
            Narrow(map.samplers, k, all, map.started);
            continue;
        }
        const u32 hash = SlotHash(&sampler_src[k], 16);
        std::bitset<16> candidates;
        for (u32 slot = 0; slot < 16; ++slot) {
            candidates[slot] = sampler_hash[slot] == hash;
        }
        ++resources.read[Sampler];
        resources.found[Sampler] += candidates.any();
        if (Narrow(map.samplers, k, candidates, map.started)) {
            map.plan_dirty = true;
        }
        if (map.sampler_const.size() <= k) {
            map.sampler_const.resize(k + 1);
            map.sampler_const_seen.resize(k + 1, false);
            map.sampler_const_valid.resize(k + 1, false);
        }
        std::array<u32, 4> cur_s{};
        std::memcpy(cur_s.data(), &sampler_src[k], sizeof(cur_s));
        if (!map.sampler_const_seen[k]) {
            map.sampler_const[k] = cur_s;
            map.sampler_const_seen[k] = true;
            map.sampler_const_valid[k] = true;
        } else if (map.sampler_const_valid[k] && map.sampler_const[k] != cur_s) {
            map.sampler_const_valid[k] = false;
            map.plan_dirty = true;
        }
        if ((candidates.none() || map.samplers[k].none()) && !map.has_sampler_diag && sinfo &&
            k < sinfo->samplers.size()) {
            map.has_sampler_diag = true;
            map.diag_pgm_hash = sinfo->pgm_hash;
            map.diag_samp_k = k;
            map.diag_samp_post_op = u8(sinfo->samplers[k].post_op);
            map.diag_samp_load_mask = sinfo->samplers[k].sharp_fetch.load_mask;
            std::memcpy(map.diag_samp_raw, &sampler_src[k], sizeof(map.diag_samp_raw));
            std::memcpy(map.diag_r_samplers, r.sampler, sizeof(map.diag_r_samplers));
        }
    }
    ++map.draws;
    if (flat_mode != FlatOff && p.program && p.flat) {
        const auto& buffers = p.program->info.buffers;
        map.buffer_raw.resize(buffers.size());
        map.buffer_raw_known.resize(buffers.size());
        for (u32 k = 0; k < buffers.size() && k < p.num_buffers; ++k) {
            if (map.buffer_raw_known[k]) {
                continue;
            }
            const auto& fetch = buffers[k].sharp_fetch;
            bool ok = true;
            for (u32 i = 0; i < 4; ++i) {
                const bool loaded = (fetch.load_mask >> i) & 1;
                ok = ok && (!loaded || fetch.offsets[i] < p.flat_size);
                map.buffer_raw[k][i] = loaded && ok ? p.flat[fetch.offsets[i]] : fetch.immediates[i];
            }
            map.buffer_raw_known[k] = ok;
            if (ok) {
                map.plan_dirty = true;
            }
        }
    }
    for (u32 k = 0; k < p.num_buffers; ++k) {
        const AmdGpu::Buffer& sharp = p.buffer_sharps[k];
        std::bitset<BufferSlots> candidates;
        if (sharp.base_address == 1 && sharp.num_records == 0) {
            candidates.set(); // shadPS4's null buffer, not a resource of the game's
        } else {
            for (u32 slot = 0; slot < ConstantBufferSlots; ++slot) {
                candidates[slot] = r.constant_buffer_address[slot] == sharp.base_address &&
                                   (r.constant_buffer_size[slot] + 15) / 16 == sharp.num_records;
            }
            for (u32 w = 0; w < WritableSlots; ++w) { // a writable buffer: its V# as the object holds it
                candidates[ConstantBufferSlots + w] =
                    r.writable[w] &&
                    std::memcmp(reinterpret_cast<const void*>(r.writable[w] + WritableSharp), &sharp, 16) == 0;
            }
            if (d.compute) { // read-only compute SRV buffer: 16B V# at r.texture[slot] + 0x10
                for (u32 slot = 0; slot < r.textures && slot < StageTextureSlots; ++slot) {
                    candidates[SrvBufferBase + slot] =
                        r.texture[slot] &&
                        std::memcmp(reinterpret_cast<const void*>(r.texture[slot] + TextureSharp),
                                    &sharp, 16) == 0;
                }
            }
            ++resources.read[ConstantBuffer];
            resources.found[ConstantBuffer] += candidates.any();
        }
        if (Narrow(map.buffers, k, candidates, map.started)) {
            map.plan_dirty = true;
        }
    }
    map.started = true;
    if (take_mesh_draws && d.mesh) {
        TakeResources(p, r, map);
    }
}

void CompareResources(const Record& d, const AmdGpu::Regs& regs, const Vulkan::PreparedDraw* prepared,
                      u64 reg_checksum) {
    if (!prepared || prepared->state.load(std::memory_order_acquire) != Vulkan::PreparedDraw::Ready ||
        prepared->reg_checksum != reg_checksum) {
        ++resources.unprepared;
        return;
    }
    ++resources.prepared;
    taken.draws += take_mesh_draws && d.mesh;
    const bool tessellated = regs.stage_enable.hs_en, geometry = regs.stage_enable.gs_en;
    const Vulkan::PreparedStage* vertex_stage = nullptr;
    for (u32 i = 0; i < prepared->num_stages; ++i) {
        const Vulkan::PreparedStage& p = prepared->stages[i];
        int s = -1;
        switch (p.hw_stage) {
        case Shader::HwStage::Fragment: s = Pixel; break;
        case Shader::HwStage::Local: s = Vertex; break;
        case Shader::HwStage::Hull: s = Hull; break;
        case Shader::HwStage::Geometry: s = Geometry; break;
        case Shader::HwStage::Export: s = tessellated ? Domain : Vertex; break;
        case Shader::HwStage::Vertex: s = geometry ? -1 : tessellated ? Domain : Vertex; break; // -1: GS copy shader
        default: break;
        }
        if (s < 0) {
            continue;
        }
        if (s == Vertex) {
            vertex_stage = &p;
        }
        // N2.3: a program with a plan has its slot map learnt: hashing every slot of every draw
        // again (128 textures and 16 samplers a stage) was the observer's main cost on this thread.
        if (flat_mode != FlatOff && WorkerPlan(p.program)) {
            continue;
        }
        thread_local std::vector<AmdGpu::Sampler> raw_samplers;
        const AmdGpu::Sampler* learn_samplers = nullptr;
        bool sampler_fetch_ok = true;
        if (const Shader::Info* sinfo = StageShaderInfo(p.program);
            sinfo && p.flat && p.num_samplers > 0) {
            bool any_post_op = false;
            for (u32 k = 0; k < p.num_samplers && k < sinfo->samplers.size(); ++k) {
                if (sinfo->samplers[k].post_op != Shader::SharpFetchPostOp::None) {
                    any_post_op = true;
                    break;
                }
            }
            if (any_post_op) {
                raw_samplers.assign(p.sampler_sharps, p.sampler_sharps + p.num_samplers);
                for (u32 k = 0; k < p.num_samplers && k < sinfo->samplers.size(); ++k) {
                    const auto& res = sinfo->samplers[k];
                    if (res.post_op == Shader::SharpFetchPostOp::None) {
                        continue;
                    }
                    bool in_bounds = true;
                    for (u32 j = 0; j < 4u; ++j) {
                        if (((res.sharp_fetch.load_mask >> j) & 1u) &&
                            res.sharp_fetch.offsets[j] >= p.flat_size) {
                            in_bounds = false;
                            break;
                        }
                    }
                    AmdGpu::Sampler raw{};
                    if (in_bounds && res.sharp_fetch.Fetch(p.flat, &raw)) {
                        raw_samplers[k] = raw;
                    } else {
                        sampler_fetch_ok = false;
                        break;
                    }
                }
                if (sampler_fetch_ok) {
                    learn_samplers = raw_samplers.data();
                }
            }
        }
        if (!sampler_fetch_ok) {
            continue;
        }
        LearnStage(p, d, s, learn_samplers);
    }
    if (prepared->vertex.valid && vertex_stage) {
        // One V# per attribute: a slot's address plus the attribute's offset, with the slot's stride.
        SlotMap& map = slot_maps[{vertex_stage->program, d.input_layout}];
        for (u32 k = 0; k < prepared->vertex.count; ++k) {
            const AmdGpu::Buffer& sharp = prepared->vertex.buffers[k];
            std::bitset<32> candidates;
            for (u32 slot = 0; slot < 32; ++slot) {
                candidates[slot] = d.vertex_address[slot] && d.vertex_stride[slot] == sharp.stride &&
                                   sharp.base_address - d.vertex_address[slot] < d.vertex_stride[slot];
            }
            ++resources.read[VertexBuffer];
            resources.found[VertexBuffer] += candidates.any();
            Narrow(map.attributes, k, candidates, map.started);
            if (map.attribute_offsets.size() <= k) {
                map.attribute_offsets.resize(k + 1, INT64_MIN);
            }
            if (candidates.any()) {
                const u32 slot = FirstSlot(candidates);
                const s64 offset = s64(sharp.base_address) - s64(d.vertex_address[slot]);
                s64& known = map.attribute_offsets[k];
                known = !map.started ? offset : known == offset ? known : INT64_MIN;
            }
        }
        map.started = true;
        if (take_mesh_draws && d.mesh) {
            TakeVertexBuffers(*prepared, d, map);
        }
    }
}

// How the learnt slot maps stand: per kind, resources with one slot, several, or none.
void ReportSlotMaps() {
    u64 one[Resources] = {}, several[Resources] = {}, none[Resources] = {};
    auto count = [&](Resource kind, const auto& list) {
        for (const auto& bits : list) {
            const std::size_t n = bits.count();
            (n == 1 ? one : n == 0 ? none : several)[kind] += 1;
        }
    };
    for (const auto& [key, map] : slot_maps) {
        count(Texture, map.images);
        count(Sampler, map.samplers);
        count(ConstantBuffer, map.buffers);
        count(VertexBuffer, map.attributes);
    }
    std::printf("Render boundary: slot maps of %zu programs and vertex layouts; one slot/several/none:",
                slot_maps.size());
    for (int k = 0; k < Resources; ++k) {
        std::printf(" %s %llu/%llu/%llu", resource_names[k], static_cast<unsigned long long>(one[k]),
                    static_cast<unsigned long long>(several[k]), static_cast<unsigned long long>(none[k]));
    }
    std::printf("\n");
}

// ---- N2.3, N2.4: the flattened user data of the methods' draws from the draw state ----
// A plan per shader program whose slot map is complete (each texture, sampler and constant buffer
// with at least one candidate slot, the buffers' V# dwords known, or the null buffer), learnt over
// at least PlanDraws draws; the GPU thread publishes them and the workers read a copy. A resource
// with several candidates (slots that held the same sharp in every draw so far, the engine's
// default samplers) is filled only while its candidates still agree: the right slot is always
// among them, so then any gives its sharp.
constexpr u64 PlanDraws = 16;
constexpr u64 ConstSamplerMinDraws = 256;
using Plans = std::unordered_map<const void*, const CompiledPlan*>;
std::mutex plans_mutex;
// Immutable CompiledPlan objects owned for the lifetime of the process so Program::flat_plan_ptr
// and CaptureTable pointers remain valid without locking or refcounting on hot paths.
std::vector<std::unique_ptr<CompiledPlan>> plans_archive;
std::vector<u64> invalidated_capture_ids;
std::shared_ptr<const Plans> published_plans;
std::shared_ptr<const std::vector<u8>> published_samp_cov;
std::shared_ptr<const CaptureTable> published_capture_table;
std::atomic<u64> plans_generation{0};
u64 next_capture_id = 1;

bool IsCaptureInvalidatedLocked(u64 capture_id) {
    return std::find(invalidated_capture_ids.begin(), invalidated_capture_ids.end(), capture_id) !=
           invalidated_capture_ids.end();
}

void InvalidateCaptureIds(u64 bad_a, u64 bad_b) {
    if (!bad_a && !bad_b) {
        return;
    }
    std::scoped_lock lock{plans_mutex};
    bool added = false;
    for (const u64 id : {bad_a, bad_b}) {
        if (id && !IsCaptureInvalidatedLocked(id)) {
            invalidated_capture_ids.push_back(id);
            added = true;
        }
    }
    if (!added || !published_capture_table) {
        return;
    }
    auto next_table = std::make_shared<CaptureTable>(*published_capture_table);
    bool changed = false;
    for (auto& entry : next_table->entries) {
        if (entry.plan && (entry.plan->capture_id == bad_a || entry.plan->capture_id == bad_b)) {
            entry.plan = nullptr; // mark ambiguous so reused shader address stops compact capture
            changed = true;
        }
    }
    if (changed) {
        published_capture_table = std::move(next_table);
        plans_generation.fetch_add(1, std::memory_order_release);
    }
}

void InvalidateCaptureMismatch(const CompiledPlan& plan, const CompactFlatSnapshot& snap, int stage_idx) {
    if (stage_idx < 0 || stage_idx > 1) {
        return;
    }
    const u64 bad_a = plan.capture_id;
    const u64 bad_b = snap.plan_id[stage_idx];
    if (bad_a == bad_b) {
        return;
    }
    InvalidateCaptureIds(bad_a, bad_b);
}
struct FlatTally {
    std::atomic<u64> stages, filled, no_record, no_plan, failed, sharps, differed, gpu_filled, gpu_failed;
    // Of the stages without a record (or not a vertex or pixel stage of an untessellated draw): those
    // whose program takes every sharp from the user-data registers (no walker runs for them).
    std::atomic<u64> no_record_registers;
    std::atomic<u64> narrowed_ops, narrowed_plans;
} flat_tally;
struct FailedPgmEntry {
    u64 pgm_hash = 0;
    u64 count = 0;
};
constexpr std::size_t MaxFailedPgms = 8u;
FailedPgmEntry gpu_failed_pgms[MaxFailedPgms] = {};
void TrackFailedPgmHash(u64 pgm_hash) {
    if (!pgm_hash) {
        return;
    }
    std::size_t min_idx = 0;
    for (std::size_t i = 0; i < MaxFailedPgms; ++i) {
        if (gpu_failed_pgms[i].pgm_hash == pgm_hash) {
            ++gpu_failed_pgms[i].count;
            return;
        }
        if (gpu_failed_pgms[i].pgm_hash == 0) {
            gpu_failed_pgms[i].pgm_hash = pgm_hash;
            gpu_failed_pgms[i].count = 1;
            return;
        }
        if (gpu_failed_pgms[i].count < gpu_failed_pgms[min_idx].count) {
            min_idx = i;
        }
    }
    gpu_failed_pgms[min_idx].pgm_hash = pgm_hash;
    gpu_failed_pgms[min_idx].count = 1;
}
// The GPU thread's record of the draw it is drawing (ObserveDraw, flat mode).
Record gpu_record;
CompactFlatSnapshot gpu_compact;
bool gpu_has_record = false;
bool gpu_has_compact = false;
bool gpu_pending_narrow = false;
const void* gpu_pending_narrow_prog = nullptr;
const CompiledPlan* gpu_pending_narrow_plan = nullptr;
int gpu_pending_narrow_stage = -1;

// Buffer candidates that are all writable resources: the object holds the whole V#.
bool WritableOnly(const std::bitset<BufferSlots>& bits) {
    bool any = false;
    for (u32 c = 0; c < ConstantBufferSlots; ++c) {
        if (bits[c]) {
            return false;
        }
    }
    for (u32 w = 0; w < WritableSlots; ++w) {
        if (bits[ConstantBufferSlots + w]) {
            any = true;
        }
    }
    for (u32 s = SrvBufferBase; s < BufferSlots; ++s) {
        if (bits[s]) {
            return false;
        }
    }
    return any;
}

// Buffer candidates that are all read-only compute SRV buffers in r.texture[0..127] (+0x10).
bool SrvBufferOnly(const std::bitset<BufferSlots>& bits) {
    bool any = false;
    for (u32 i = 0; i < SrvBufferBase; ++i) {
        if (bits[i]) {
            return false;
        }
    }
    for (u32 s = SrvBufferBase; s < BufferSlots; ++s) {
        if (bits[s]) {
            any = true;
        }
    }
    return any;
}

template <typename T>
bool FillOpOffsets(const Shader::SharpFetch<T>& fetch, u32 max_dwords, u32 flat_size, PlanOp& op) {
    op.load_mask = 0;
    op.dword_count = u8(max_dwords);
    op.contiguous = false;
    for (u32 i = 0; i < max_dwords && i < Shader::SharpFetch<T>::N; ++i) {
        if (!((fetch.load_mask >> i) & 1u)) {
            continue;
        }
        if (fetch.offsets[i] >= flat_size || fetch.offsets[i] > UINT16_MAX) {
            return false;
        }
        op.load_mask |= u8(1u << i);
        op.offsets[i] = u16(fetch.offsets[i]);
    }
    op.contiguous = BbRenderBoundaryCore::ComputePlanOpContiguous(op, flat_size);
    return true;
}

std::unique_ptr<CompiledPlan> CompilePlan(const Vulkan::Program* prog, const SlotMap& map) {
    const Shader::Info& info = prog->info_template ? *prog->info_template : prog->info;
    const u32 flat_size = info.srt_info.flattened_bufsize_dw;
    if (map.images.size() != info.images.size() || map.samplers.size() != info.samplers.size() ||
        map.buffers.size() != info.buffers.size()) {
        return nullptr;
    }
    auto plan = std::make_unique<CompiledPlan>();
    plan->capture_id = next_capture_id++;
    plan->flat_bufsize_dw = flat_size;
    plan->expected_images = u32(info.images.size());
    plan->expected_samplers = u32(info.samplers.size());
    plan->expected_buffers = u32(info.buffers.size());
    const bool is_compute_plan = info.sw_stage == Shader::SwStage::Compute;
    bool fits_compact = !map.code_addresses.empty();
    std::bitset<ImageSlots> cap_img_slot_used{};

    for (u32 k = 0; k < info.images.size(); ++k) {
        const auto& bits = map.images[k];
        PlanOp op{};
        op.kind = PlanOpKind::Image;
        op.res_idx = u16(k);
        if (!FillOpOffsets(info.images[k].sharp_fetch, 8u, flat_size, op)) {
            return nullptr;
        }
        op.cand_offset = u16(plan->candidates.size());
        const u32 max_img_slot = is_compute_plan ? ImageSlots : StageTextureSlots;
        for (u32 slot = 0; slot < ImageSlots; ++slot) {
            if (!bits[slot]) {
                continue;
            }
            plan->candidates.push_back(u8(slot));
            u8 cidx = 0;
            if (fits_compact && slot < max_img_slot &&
                BbRenderBoundaryCore::AddUniqueCapSlot(plan->cap_tex_slots, u8(slot), max_img_slot, cidx)) {
                plan->compact_cands.push_back(cidx);
                cap_img_slot_used.set(slot);
            } else {
                fits_compact = false;
                plan->compact_cands.push_back(0);
            }
        }
        const std::size_t added = plan->candidates.size() - op.cand_offset;
        if (added == 0 || added > 255u || plan->candidates.size() > UINT16_MAX) {
            return nullptr;
        }
        op.cand_count = u8(added);
        plan->ops.push_back(op);
    }

    for (u32 k = 0; k < info.samplers.size(); ++k) {
        if (info.samplers[k].sharp_fetch.load_mask == 0) {
            continue; // immediate sampler: no guest S# slot needed
        }
        const auto& bits = map.samplers[k];
        if (bits.none()) {
            if (map.draws < ConstSamplerMinDraws ||
                k >= map.sampler_const_valid.size() || !map.sampler_const_valid[k]) {
                return nullptr;
            }
            PlanOp op{};
            op.kind = PlanOpKind::ConstSampler;
            op.res_idx = u16(k);
            if (!FillOpOffsets(info.samplers[k].sharp_fetch, 4u, flat_size, op)) {
                return nullptr;
            }
            std::memcpy(op.raw, map.sampler_const[k].data(), sizeof(op.raw));
            op.cand_offset = 0;
            op.cand_count = 0;
            plan->ops.push_back(op);
            continue;
        }
        PlanOp op{};
        op.kind = PlanOpKind::Sampler;
        op.res_idx = u16(k);
        if (!FillOpOffsets(info.samplers[k].sharp_fetch, 4u, flat_size, op)) {
            return nullptr;
        }
        op.cand_offset = u16(plan->candidates.size());
        for (u32 slot = 0; slot < 16u; ++slot) {
            if (!bits[slot]) {
                continue;
            }
            plan->candidates.push_back(u8(slot));
            u8 cidx = 0;
            if (fits_compact &&
                BbRenderBoundaryCore::AddUniqueCapSlot(plan->cap_samp_slots, u8(slot), 16u, cidx)) {
                plan->compact_cands.push_back(cidx);
            } else {
                fits_compact = false;
                plan->compact_cands.push_back(0);
            }
        }
        const std::size_t added = plan->candidates.size() - op.cand_offset;
        if (added == 0 || added > 255u || plan->candidates.size() > UINT16_MAX) {
            return nullptr;
        }
        op.cand_count = u8(added);
        plan->ops.push_back(op);
    }

    bool has_unplanned_ud_buffer = false;
    for (u32 k = 0; k < info.buffers.size(); ++k) {
        const auto& bits = map.buffers[k];
        if (info.buffers[k].IsSpecial()) {
            continue;
        }
        if (bits.all()) {
            const auto& fetch = info.buffers[k].sharp_fetch;
            for (u32 i = 0; i < 4u && i < Shader::SharpFetch<AmdGpu::Buffer>::N; ++i) {
                if (((fetch.load_mask >> i) & 1u) != 0 && fetch.offsets[i] < 16u) {
                    has_unplanned_ud_buffer = true;
                    break;
                }
            }
            continue;
        }
        if (WritableOnly(bits)) {
            if (!is_compute_plan) {
                fits_compact = false;
            }
            PlanOp op{};
            op.kind = PlanOpKind::WritableBuf;
            op.res_idx = u16(k);
            if (!FillOpOffsets(info.buffers[k].sharp_fetch, 4u, flat_size, op)) {
                return nullptr;
            }
            op.cand_offset = u16(plan->candidates.size());
            for (u32 w = 0; w < WritableSlots; ++w) {
                if (!bits[ConstantBufferSlots + w]) {
                    continue;
                }
                plan->candidates.push_back(u8(w));
                u8 cidx = 0;
                if (is_compute_plan && fits_compact &&
                    BbRenderBoundaryCore::AddUniqueCapSlot(plan->cap_wb_slots, u8(w), WritableSlots, cidx)) {
                    plan->compact_cands.push_back(cidx);
                } else {
                    if (is_compute_plan) {
                        fits_compact = false;
                    }
                    plan->compact_cands.push_back(0);
                }
            }
            const std::size_t added = plan->candidates.size() - op.cand_offset;
            if (added == 0 || added > 255u || plan->candidates.size() > UINT16_MAX) {
                return nullptr;
            }
            op.cand_count = u8(added);
            plan->ops.push_back(op);
            continue;
        }
        if (is_compute_plan && SrvBufferOnly(bits)) {
            PlanOp op{};
            op.kind = PlanOpKind::SrvBuffer;
            op.res_idx = u16(k);
            if (!FillOpOffsets(info.buffers[k].sharp_fetch, 4u, flat_size, op)) {
                return nullptr;
            }
            op.cand_offset = u16(plan->candidates.size());
            for (u32 slot = 0; slot < StageTextureSlots; ++slot) {
                if (!bits[SrvBufferBase + slot]) {
                    continue;
                }
                plan->candidates.push_back(u8(slot));
                u8 cidx = 0;
                if (fits_compact &&
                    BbRenderBoundaryCore::AddUniqueCapSlot(plan->cap_tex_slots, u8(slot),
                                                           StageTextureSlots, cidx)) {
                    plan->compact_cands.push_back(cidx);
                    if (cidx < 64u && !cap_img_slot_used.test(slot)) {
                        plan->cap_tex_srv_buf_mask |= (1ull << cidx);
                    } else {
                        fits_compact = false;
                    }
                } else {
                    fits_compact = false;
                    plan->compact_cands.push_back(0);
                }
            }
            const std::size_t added = plan->candidates.size() - op.cand_offset;
            if (added == 0 || added > 255u || plan->candidates.size() > UINT16_MAX) {
                return nullptr;
            }
            op.cand_count = u8(added);
            plan->ops.push_back(op);
            continue;
        }
        for (u32 w = 0; w < WritableSlots; ++w) {
            if (bits[ConstantBufferSlots + w]) {
                return nullptr; // mixed CB and writable: walker decides
            }
        }
        for (u32 slot = 0; slot < StageTextureSlots; ++slot) {
            if (bits[SrvBufferBase + slot]) {
                return nullptr; // mixed CB/SRV buffer: walker decides
            }
        }
        PlanOp op{};
        op.kind = PlanOpKind::ConstBuffer;
        op.res_idx = u16(k);
        if (!FillOpOffsets(info.buffers[k].sharp_fetch, 4u, flat_size, op)) {
            return nullptr;
        }
        if (k >= map.buffer_raw.size()) {
            return nullptr;
        }
        std::memcpy(op.raw, map.buffer_raw[k].data(), sizeof(op.raw));
        op.cand_offset = u16(plan->candidates.size());
        for (u32 c = 0; c < ConstantBufferSlots; ++c) {
            if (!bits[c]) {
                continue;
            }
            plan->candidates.push_back(u8(c));
            u8 cidx = 0;
            if (fits_compact &&
                BbRenderBoundaryCore::AddUniqueCapSlot(plan->cap_cb_slots, u8(c), ConstantBufferSlots, cidx)) {
                plan->compact_cands.push_back(cidx);
            } else {
                fits_compact = false;
                plan->compact_cands.push_back(0);
            }
        }
        const std::size_t added = plan->candidates.size() - op.cand_offset;
        if (added == 0 || added > 255u || plan->candidates.size() > UINT16_MAX) {
            return nullptr;
        }
        op.cand_count = u8(added);
        plan->ops.push_back(op);
    }

    const u32 cap_total = u32(plan->cap_tex_slots.size() + plan->cap_samp_slots.size() +
                              plan->cap_cb_slots.size() + plan->cap_wb_slots.size());
    if (fits_compact && cap_total <= MaxCompactValues && plan->cap_cb_slots.size() <= MaxCompactCbSizes) {
        plan->fits_compact = true;
        plan->cap_tex_count = u8(plan->cap_tex_slots.size());
        plan->cap_samp_count = u8(plan->cap_samp_slots.size());
        plan->cap_cb_count = u8(plan->cap_cb_slots.size());
        plan->cap_wb_count = u8(plan->cap_wb_slots.size());
    }
    bool all_single = true;
    for (const PlanOp& op : plan->ops) {
        if (op.kind != PlanOpKind::ConstSampler && op.cand_count != 1) {
            all_single = false;
            break;
        }
    }
    plan->all_single_cand = all_single;
    plan->ops_cover_tail = BbRenderBoundaryCore::ComputeOpsCoverTail(*plan, 16u, is_compute_plan);
    bool has_flatbuf_special = false;
    for (const auto& b : info.buffers) {
        if (b.IsSpecial() && b.buffer_type == Shader::BufferType::Flatbuf) {
            has_flatbuf_special = true;
            break;
        }
    }
    const bool has_walker = static_cast<bool>(info.srt_info.walker_func);
    const bool ud_clean = info.ud_mask.mask == 0;
    const bool readconst_clean = info.readconst_types == Shader::Info::ReadConstType::None;
    const bool fmask_clean = info.fmasks.empty();
    // Unplanned guest buffers loaded from user_data[0..15] are excluded from both bypass and
    // direct modes because skipping the binder or copying regs.*.user_data[0..15] can leave stale
    // register bytes in those slots. Direct draw submission also covers register-only shaders
    // (!has_walker) when all other safety checks pass; bypass mode continues to require has_walker.
    plan->safe_to_bypass = plan->fits_compact && has_walker && ud_clean && readconst_clean &&
                           fmask_clean && !has_flatbuf_special && !has_unplanned_ud_buffer;
    plan->safe_for_direct = plan->fits_compact && ud_clean && readconst_clean && fmask_clean &&
                            !has_flatbuf_special && !has_unplanned_ud_buffer;
    if (plan->fits_compact && has_walker && !plan->safe_to_bypass) {
        if (!ud_clean) bypass_tally.unsafe_ud_mask.fetch_add(1, std::memory_order_relaxed);
        if (!readconst_clean) bypass_tally.unsafe_readconst.fetch_add(1, std::memory_order_relaxed);
        if (!fmask_clean) bypass_tally.unsafe_fmask.fetch_add(1, std::memory_order_relaxed);
        if (has_flatbuf_special) bypass_tally.unsafe_flatbuf.fetch_add(1, std::memory_order_relaxed);
    }
    return plan;
}

// Why learnt programs have no plan (the last PublishPlans): a resource of each kind with no
// candidate slot, or a buffer whose V# dwords the walker never gave.
struct Incomplete {
    u64 image = 0, sampler = 0, buffer = 0, buffer_raw = 0;
} incomplete;

void PublishPlans() {
    auto plans = std::make_shared<Plans>();
    auto capture = std::make_shared<CaptureTable>();
    auto samp_cov = std::make_shared<std::vector<u8>>();
    Incomplete why;
    std::scoped_lock lock{plans_mutex};
    const std::shared_ptr<const Plans> prev = published_plans;
    std::size_t total_addrs = 0;
    for (const auto& [key, map] : slot_maps) {
        if (key.second == 0) {
            total_addrs += map.code_addresses.size();
        }
    }
    capture->Init(std::max<std::size_t>(slot_maps.size(), total_addrs));
    for (auto& [key, map] : slot_maps) {
        if (key.second != 0 || map.draws < PlanDraws) {
            continue; // vertex attribute maps, or not learnt long enough
        }
        bool images = true, samplers = true, buffers = true, raw = true;
        const auto* prog = static_cast<const Vulkan::Program*>(key.first);
        const Shader::Info* sinfo = StageShaderInfo(prog);
        for (const auto& bits : map.images) {
            images = images && bits.any();
        }
        for (u32 k = 0; k < map.samplers.size(); ++k) {
            const bool is_imm = sinfo && k < sinfo->samplers.size() &&
                                sinfo->samplers[k].sharp_fetch.load_mask == 0;
            const bool is_const = map.draws >= ConstSamplerMinDraws &&
                                  k < map.sampler_const_valid.size() &&
                                  map.sampler_const_valid[k];
            if (is_imm || (map.samplers[k].none() && is_const)) {
                continue;
            }
            samplers = samplers && map.samplers[k].any();
        }
        for (u32 k = 0; k < map.buffers.size(); ++k) {
            const auto& bits = map.buffers[k];
            const bool known = k < map.buffer_raw_known.size() && map.buffer_raw_known[k];
            buffers = buffers && (bits.all() || bits.any());
            raw = raw && (bits.all() || !bits.any() || known || WritableOnly(bits) ||
                          SrvBufferOnly(bits));
        }
        const bool complete = images && samplers && buffers && raw;
        why.image += !images;
        why.sampler += !samplers;
        why.buffer += !buffers;
        why.buffer_raw += !raw;
        if (track_stats && !samplers && map.has_sampler_diag) {
            static bool printed_incomplete_sampler = false;
            if (!printed_incomplete_sampler) {
                printed_incomplete_sampler = true;
                std::printf("Render boundary: incomplete sampler diag: pgm=%016llx k=%u post_op=%u "
                            "load_mask=%#x raw_s=[%08x %08x %08x %08x] r.sampler=[",
                            static_cast<unsigned long long>(map.diag_pgm_hash), map.diag_samp_k,
                            u32(map.diag_samp_post_op), u32(map.diag_samp_load_mask),
                            map.diag_samp_raw[0], map.diag_samp_raw[1],
                            map.diag_samp_raw[2], map.diag_samp_raw[3]);
                for (u32 i = 0; i < 16; ++i) {
                    std::printf("%s%#llx", i ? " " : "",
                                static_cast<unsigned long long>(map.diag_r_samplers[i]));
                }
                std::printf("]\n");
            }
        }
        if (!complete) {
            continue;
        }
        const CompiledPlan* prev_plan = nullptr;
        if (prev) {
            const auto existing = prev->find(key.first);
            if (existing != prev->end()) {
                prev_plan = existing->second;
            }
        }
        const CompiledPlan* compiled = nullptr;
        bool freshly_compiled = false;
        if (prev_plan && !map.needs_republish && (IsFlatFill() || !map.plan_dirty)) {
            compiled = prev_plan;
        }
        if (!compiled) {
            if (!prog) {
                continue;
            }
            auto owned = CompilePlan(prog, map);
            if (!owned) {
                if (IsFlatFill()) {
                    prog->flat_plan_ptr.store(nullptr, std::memory_order_release);
                }
                continue;
            }
            owned->prev_capture_id = prev_plan ? prev_plan->capture_id : 0u;
            owned->prev_plan = prev_plan;
            compiled = owned.get();
            freshly_compiled = true;
            plans_archive.push_back(std::move(owned));
        }
        map.plan_dirty = false;
        map.needs_republish = false;
        if (freshly_compiled && prog && IsFlatFill()) {
            // Update the cached per-Program pointer so workers and GPU thread pick up the new
            // CompiledPlan (new capture_id) immediately. Old CompiledPlans stay alive in archive.
            prog->flat_plan_ptr.store(compiled, std::memory_order_release);
        }
        plans->emplace(key.first, compiled);
        if (compiled->fits_compact && compiled->capture_id > 0 && compiled->cap_samp_count > 0) {
            bool all_slot_backed = true;
            u32 sampler_ops = 0;
            for (const PlanOp& op : compiled->ops) {
                if (op.kind == PlanOpKind::ConstSampler) {
                    all_slot_backed = false;
                    break;
                }
                if (op.kind == PlanOpKind::Sampler) {
                    ++sampler_ops;
                }
            }
            if (all_slot_backed && sampler_ops > 0) {
                const std::size_t idx = std::size_t(compiled->capture_id);
                if (idx >= samp_cov->size()) {
                    samp_cov->resize(idx + 1u, 0u);
                }
                (*samp_cov)[idx] = 1u;
            }
        }
        if (compiled->fits_compact && !IsCaptureInvalidatedLocked(compiled->capture_id)) {
            for (const u64 addr : map.code_addresses) {
                capture->Insert(addr, compiled);
            }
        }
    }
    incomplete = why;
    published_plans = std::move(plans);
    published_capture_table = std::move(capture);
    published_samp_cov = std::move(samp_cov);
    plans_generation.fetch_add(1, std::memory_order_release);
    plans_dirty.store(false, std::memory_order_release);
}

void PublishIfDirty() {
    if (plans_dirty.load(std::memory_order_acquire)) {
        PublishPlans();
    }
}

// The worker's view: the tag before the draw it prepares, that draw's record, its copy of the plans.
thread_local u32 worker_tag_number = 0;
thread_local const void* worker_tag_next = nullptr;
thread_local bool worker_has_record = false;
thread_local bool worker_has_compact = false;
thread_local Record worker_record;
thread_local CompactFlatSnapshot worker_compact;
thread_local std::shared_ptr<const Plans> worker_plans;
thread_local u64 worker_plans_generation = 0;

void SyncWorkerPlans(u64 generation) {
    if (generation != worker_plans_generation) {
        std::scoped_lock lock{plans_mutex};
        worker_plans = published_plans;
        worker_plans_generation = generation;
    }
}

void SyncCaptureTable(DirectTls& tls) {
    const u64 generation = plans_generation.load(std::memory_order_acquire);
    if (generation != tls.capture_gen) {
        std::scoped_lock lock{plans_mutex};
        tls.capture_table = published_capture_table;
        tls.capture_gen = generation;
    }
}

void SyncCaptureTable() {
    SyncCaptureTable(tl_direct);
}

const CompiledPlan* WorkerPlan(const void* program) {
    if (!program) {
        return nullptr;
    }
    const auto* prog = static_cast<const Vulkan::Program*>(program);
    if (IsFlatFill()) {
        if (const void* cached = prog->flat_plan_ptr.load(std::memory_order_acquire)) {
            return static_cast<const CompiledPlan*>(cached);
        }
        const u64 generation = plans_generation.load(std::memory_order_acquire);
        if (prog->flat_plan_gen.load(std::memory_order_acquire) == generation) {
            return nullptr;
        }
        SyncWorkerPlans(generation);
        if (!worker_plans) {
            return nullptr;
        }
        const auto it = worker_plans->find(program);
        if (it == worker_plans->end()) {
            prog->flat_plan_gen.store(generation, std::memory_order_release);
            return nullptr;
        }
        const CompiledPlan* plan = it->second;
        prog->flat_plan_ptr.store(plan, std::memory_order_release);
        return plan;
    }
    const u64 generation = plans_generation.load(std::memory_order_acquire);
    SyncWorkerPlans(generation);
    if (!worker_plans) {
        return nullptr;
    }
    const auto it = worker_plans->find(program);
    return it == worker_plans->end() ? nullptr : it->second;
}

bool FillFromCompiled(const CompiledPlan& plan, const Record::Resources& r,
                      const Shader::Info& info, std::vector<u32>& flat) {
    if (plan.expected_images != info.images.size() ||
        plan.expected_samplers != info.samplers.size() ||
        plan.expected_buffers != info.buffers.size()) {
        return false;
    }
    if (!BbRenderBoundaryCore::PrepareFlatBuffer(
            flat, plan.flat_bufsize_dw,
            std::span<const u32>(info.user_data.data(), info.user_data.size()),
            plan.ops_cover_tail && info.user_data.size() >= 16u)) {
        return false;
    }
    for (const PlanOp& op : plan.ops) {
        switch (op.kind) {
        case PlanOpKind::Image: {
            u32 dwords[8];
            bool found = false;
            for (u32 c = 0; c < op.cand_count; ++c) {
                const u8 slot = plan.candidates[op.cand_offset + c];
                const u64 address = slot >= StageTextureSlots
                                        ? (r.writable[slot - StageTextureSlots]
                                               ? r.writable[slot - StageTextureSlots] + WritableSharp
                                               : 0)
                                        : (slot < r.textures && r.texture[slot] ? r.texture[slot] + TextureSharp : 0);
                if (!address) {
                    return false;
                }
                if (!found) {
                    std::memcpy(dwords, reinterpret_cast<const void*>(address), sizeof(dwords));
                    found = true;
                } else {
                    u32 other[8];
                    std::memcpy(other, reinterpret_cast<const void*>(address), sizeof(other));
                    if (std::memcmp(dwords, other, sizeof(dwords)) != 0) {
                        return false;
                    }
                }
            }
            if (!found) {
                return false;
            }
            BbRenderBoundaryCore::ScatterPlanDwords(op, dwords, flat);
            break;
        }
        case PlanOpKind::Sampler: {
            u32 dwords[4];
            bool found = false;
            for (u32 c = 0; c < op.cand_count; ++c) {
                const u8 slot = plan.candidates[op.cand_offset + c];
                const u64 address = r.sampler[slot];
                if (!address) {
                    return false;
                }
                if (!found) {
                    std::memcpy(dwords, reinterpret_cast<const void*>(address), sizeof(dwords));
                    found = true;
                } else {
                    u32 other[4];
                    std::memcpy(other, reinterpret_cast<const void*>(address), sizeof(other));
                    if (std::memcmp(dwords, other, sizeof(dwords)) != 0) {
                        return false;
                    }
                }
            }
            if (!found) {
                return false;
            }
            BbRenderBoundaryCore::ScatterPlanDwords(op, dwords, flat);
            break;
        }
        case PlanOpKind::ConstBuffer: {
            s32 first_slot = -1;
            for (u32 c = 0; c < op.cand_count; ++c) {
                const u8 slot = plan.candidates[op.cand_offset + c];
                if (!r.constant_buffer_address[slot]) {
                    return false;
                }
                if (first_slot < 0) {
                    first_slot = s32(slot);
                } else if (r.constant_buffer_address[slot] != r.constant_buffer_address[first_slot] ||
                           r.constant_buffer_size[slot] != r.constant_buffer_size[first_slot]) {
                    return false;
                }
            }
            if (first_slot < 0) {
                return false;
            }
            u32 dwords[4];
            BbRenderBoundaryCore::PackConstBufferDwords(
                op.raw, r.constant_buffer_address[first_slot], r.constant_buffer_size[first_slot], dwords);
            BbRenderBoundaryCore::ScatterPlanDwords(op, dwords, flat);
            break;
        }
        case PlanOpKind::WritableBuf: {
            u32 dwords[4];
            bool found = false;
            for (u32 c = 0; c < op.cand_count; ++c) {
                const u8 w = plan.candidates[op.cand_offset + c];
                if (!r.writable[w]) {
                    return false;
                }
                if (!found) {
                    std::memcpy(dwords, reinterpret_cast<const void*>(r.writable[w] + WritableSharp), sizeof(dwords));
                    found = true;
                } else {
                    u32 other[4];
                    std::memcpy(other, reinterpret_cast<const void*>(r.writable[w] + WritableSharp), sizeof(other));
                    if (std::memcmp(dwords, other, sizeof(dwords)) != 0) {
                        return false;
                    }
                }
            }
            if (!found) {
                return false;
            }
            BbRenderBoundaryCore::ScatterPlanDwords(op, dwords, flat);
            break;
        }
        case PlanOpKind::ConstSampler: {
            BbRenderBoundaryCore::ScatterPlanDwords(op, op.raw, flat);
            break;
        }
        case PlanOpKind::SrvBuffer: {
            u32 dwords[4];
            bool found = false;
            for (u32 c = 0; c < op.cand_count; ++c) {
                const u8 slot = plan.candidates[op.cand_offset + c];
                if (slot >= r.textures || !r.texture[slot]) {
                    return false;
                }
                if (!found) {
                    std::memcpy(dwords, reinterpret_cast<const void*>(r.texture[slot] + TextureSharp),
                                sizeof(dwords));
                    found = true;
                } else {
                    u32 other[4];
                    std::memcpy(other, reinterpret_cast<const void*>(r.texture[slot] + TextureSharp),
                                sizeof(other));
                    if (std::memcmp(dwords, other, sizeof(dwords)) != 0) {
                        return false;
                    }
                }
            }
            if (!found) {
                return false;
            }
            BbRenderBoundaryCore::ScatterPlanDwords(op, dwords, flat);
            break;
        }
        }
    }
    return true;
}

static_assert(offsetof(AmdGpu::Buffer, num_records) == 8, "PackConstBufferDwords layout");

// The record's stage of a draw's shader stage: the vertex and pixel shaders of a draw that is
// neither tessellated nor geometry-shaded (there the hardware's vertex stage runs the domain shader
// or the copy shader); -1 for any other, which the walker fills.
int FillStage(const Record& r, Shader::HwStage stage) {
    // In FlatFill/FlatBypass mode, OnMethod already skips draws with hull, domain, or geometry shaders.
    if (!IsFlatFill() && (r.shader[Hull] || r.shader[Domain] || r.shader[Geometry])) {
        return -1;
    }
    return stage == Shader::HwStage::Vertex ? int(Vertex) : stage == Shader::HwStage::Fragment ? int(Pixel) : -1;
}

void Report(u64 now) {
    if (direct_check) {
        std::printf("Render boundary: direct-check: direct_draws=%llu direct_matched=%llu "
                    "direct_mismatch=%llu direct_missing=%llu; direct_dispatches=%llu "
                    "direct_dispatch_matched=%llu direct_dispatch_missing=%llu; "
                    "method_filed=%llu no_room=%llu nested=%llu; field_mismatch:",
                    static_cast<unsigned long long>(direct_tally.draws),
                    static_cast<unsigned long long>(direct_tally.matched),
                    static_cast<unsigned long long>(direct_tally.mismatch),
                    static_cast<unsigned long long>(direct_tally.missing),
                    static_cast<unsigned long long>(direct_tally.dispatches),
                    static_cast<unsigned long long>(direct_tally.dispatch_matched),
                    static_cast<unsigned long long>(direct_tally.dispatch_missing),
                    static_cast<unsigned long long>(filed.load()),
                    static_cast<unsigned long long>(no_room.load()),
                    static_cast<unsigned long long>(gnm_nested.load()));
        bool any_diff = false;
        for (std::size_t i = 0; i < DirectFieldCount; ++i) {
            if (direct_tally.field_differ[i]) {
                any_diff = true;
                std::printf(" %s=%llu/%llu", DirectFieldName(static_cast<DirectField>(i)),
                            static_cast<unsigned long long>(direct_tally.field_differ[i]),
                            static_cast<unsigned long long>(direct_tally.field_compared[i]));
            }
        }
        if (!any_diff) {
            std::printf(" none");
        }
        std::printf("\n");
        std::fflush(stdout);
        last_report = now;
        return;
    }
    if (direct_mode) {
        const u64 gd = direct_mode_tally.gpu_draws.load();
        const u64 fd = direct_mode_tally.fallback_draws.load();
        const u64 td = gd + fd;
        const u64 gdisp = direct_mode_tally.gpu_dispatches.load();
        const u64 fdisp = direct_mode_tally.fallback_dispatches.load();
        const u64 tdisp = gdisp + fdisp;
        std::printf("Render boundary: direct: direct_gpu_draws=%llu direct_fallback_draws=%llu "
                    "(%.1f%% direct); direct_gpu_dispatches=%llu direct_fallback_dispatches=%llu "
                    "(%.1f%% direct); direct_ring_miss=%llu direct_disp_ring_miss=%llu "
                    "guest_draws=%llu guest_dispatches=%llu\n",
                    static_cast<unsigned long long>(gd),
                    static_cast<unsigned long long>(fd),
                    td ? (100.0 * double(gd) / double(td)) : 0.0,
                    static_cast<unsigned long long>(gdisp),
                    static_cast<unsigned long long>(fdisp),
                    tdisp ? (100.0 * double(gdisp) / double(tdisp)) : 0.0,
                    static_cast<unsigned long long>(direct_mode_tally.ring_miss.load()),
                    static_cast<unsigned long long>(direct_mode_tally.disp_ring_miss.load()),
                    static_cast<unsigned long long>(direct_mode_tally.guest_draws.load()),
                    static_cast<unsigned long long>(direct_mode_tally.guest_dispatches.load()));
        std::printf("Render boundary: direct reject:");
        for (std::size_t i = 0; i < DirectRejectCount; ++i) {
            std::printf(" %s=%llu", DirectRejectReasonName(static_cast<DirectRejectReason>(i)),
                        static_cast<unsigned long long>(direct_mode_tally.reject[i].load()));
        }
        std::printf("; caches[prog=%zu rast=%zu blend=%zu ds=%zu vbmap=%zu]\n",
                    direct_prog_cache.count.load(std::memory_order_relaxed),
                    direct_rast_cache.count.load(std::memory_order_relaxed),
                    direct_blend_cache.count.load(std::memory_order_relaxed),
                    direct_ds_cache.count.load(std::memory_order_relaxed),
                    direct_vb_map_cache.count.load(std::memory_order_relaxed));
        std::printf("Render boundary: direct detail: plan[miss=%llu unsafe=%llu pack=%llu ready=%llu] "
                    "rt_dt[sync=%llu cmd=%llu ptr=%llu base=%llu] "
                    "rtdt_cache[on=%d hit=%llu miss=%llu fc=%llu roll=%llu entries=%zu] "
                    "narrow[ops=%llu plans=%llu] sig_full=%llu\n",
                    static_cast<unsigned long long>(direct_mode_tally.plan_reject[static_cast<std::size_t>(DirectPlanRejectSub::MissingPlan)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.plan_reject[static_cast<std::size_t>(DirectPlanRejectSub::UnsafeDirect)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.plan_reject[static_cast<std::size_t>(DirectPlanRejectSub::PackOverflow)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.plan_reject[static_cast<std::size_t>(DirectPlanRejectSub::NotReady)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.rt_dt_reject[static_cast<std::size_t>(DirectRtDtRejectSub::NotSynced)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.rt_dt_reject[static_cast<std::size_t>(DirectRtDtRejectSub::CmdbufReset)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.rt_dt_reject[static_cast<std::size_t>(DirectRtDtRejectSub::PtrOnly)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.rt_dt_reject[static_cast<std::size_t>(DirectRtDtRejectSub::BaseExtent)].load()),
                    direct_rtdt_enabled ? 1 : 0,
                    static_cast<unsigned long long>(direct_mode_tally.rtdt_cache_hit.load()),
                    static_cast<unsigned long long>(direct_mode_tally.rtdt_cache_miss.load()),
                    static_cast<unsigned long long>(direct_mode_tally.rtdt_reject_fc.load()),
                    static_cast<unsigned long long>(direct_mode_tally.rtdt_rollover_hit.load()),
                    direct_rt_dt_cache.count.load(std::memory_order_relaxed),
                    static_cast<unsigned long long>(flat_tally.narrowed_ops.load()),
                    static_cast<unsigned long long>(flat_tally.narrowed_plans.load()),
                    static_cast<unsigned long long>(bypass_tally.sig_table_full.load()));
        std::printf("Render boundary: direct not_ready VS[plan=%llu tex0=%llu samp0=%llu cb0=%llu "
                    "tdiff=%llu sdiff=%llu cbdiff=%llu rw=%llu] "
                    "PS[plan=%llu tex0=%llu samp0=%llu cb0=%llu "
                    "tdiff=%llu sdiff=%llu cbdiff=%llu rw=%llu]\n",
                    static_cast<unsigned long long>(direct_mode_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::PlanMismatch)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::TexNull)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::SampNull)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::CbZero)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::TexDisagree)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::SampDisagree)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::CbDisagree)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::WritableBuf)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::PlanMismatch)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::TexNull)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::SampNull)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::CbZero)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::TexDisagree)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::SampDisagree)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::CbDisagree)].load()),
                    static_cast<unsigned long long>(direct_mode_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::WritableBuf)].load()));
        if (direct_cs_enabled) {
            auto csr = [&](DirectCsReject r) {
                return static_cast<unsigned long long>(
                    direct_mode_tally.cs_reject[static_cast<std::size_t>(r)].load());
            };
            std::printf("Render boundary: direct cs_reject: code=%llu plan=%llu unsafe=%llu "
                        "prog=%llu ind=%llu pack=%llu ready=%llu sig=%llu ring=%llu cmd=%llu "
                        "pub=%llu\n",
                        csr(DirectCsReject::NoCode), csr(DirectCsReject::NoPlan),
                        csr(DirectCsReject::UnsafePlan), csr(DirectCsReject::NoProgCache),
                        csr(DirectCsReject::IndirectNoArgs), csr(DirectCsReject::PackFail),
                        csr(DirectCsReject::NotReady), csr(DirectCsReject::UnseenSig),
                        csr(DirectCsReject::RingFull), csr(DirectCsReject::NoCmdRoom),
                        csr(DirectCsReject::PublishFail));
        }
        bool any_failed_pgm = false;
        for (const auto& entry : gpu_failed_pgms) {
            if (entry.pgm_hash) {
                if (!any_failed_pgm) {
                    std::printf("Render boundary: top flat-failed pgms:");
                    any_failed_pgm = true;
                }
                std::printf(" %016llx=%llu", static_cast<unsigned long long>(entry.pgm_hash),
                            static_cast<unsigned long long>(entry.count));
            }
        }
        if (any_failed_pgm) {
            std::printf("\n");
        }
    }
    if (gpu_batch_stages) {
        flat_tally.stages.fetch_add(gpu_batch_stages, std::memory_order_relaxed);
        gpu_batch_stages = 0;
    }
    if (gpu_batch_filled) {
        flat_tally.filled.fetch_add(gpu_batch_filled, std::memory_order_relaxed);
        gpu_batch_filled = 0;
    }
    if (flat_mode != FlatOff) {
        if (flat_mode == FlatCheck || plans_dirty.load(std::memory_order_relaxed)) {
            PublishPlans();
        }
        std::printf("Render boundary: flat (%s): stages %llu, from the draw state %llu, without a record %llu "
                    "(registers only %llu), without a plan %llu, a resource without a sharp %llu; sharps compared %llu, differing %llu; "
                    "plans %zu (learnt programs without one: an image without a slot %llu, a sampler %llu, a "
                    "buffer %llu, a buffer's V# unknown %llu); on the GPU thread from the draw state %llu, not %llu; "
                    "CB inline checked %llu, differing %llu\n",
                    flat_mode == FlatBypass ? "bypass" : flat_mode == FlatFill ? "fill" : "check",
                    static_cast<unsigned long long>(flat_tally.stages.load()),
                    static_cast<unsigned long long>(flat_tally.filled.load()),
                    static_cast<unsigned long long>(flat_tally.no_record.load()),
                    static_cast<unsigned long long>(flat_tally.no_record_registers.load()),
                    static_cast<unsigned long long>(flat_tally.no_plan.load()),
                    static_cast<unsigned long long>(flat_tally.failed.load()),
                    static_cast<unsigned long long>(flat_tally.sharps.load()),
                    static_cast<unsigned long long>(flat_tally.differed.load()),
                    published_plans ? published_plans->size() : std::size_t(0),
                    static_cast<unsigned long long>(incomplete.image),
                    static_cast<unsigned long long>(incomplete.sampler),
                    static_cast<unsigned long long>(incomplete.buffer),
                    static_cast<unsigned long long>(incomplete.buffer_raw),
                    static_cast<unsigned long long>(flat_tally.gpu_filled.load()),
                    static_cast<unsigned long long>(flat_tally.gpu_failed.load()),
                    static_cast<unsigned long long>(cb_lookup_checked.load()),
                    static_cast<unsigned long long>(cb_lookup_differ.load()));
        if (IsBypassMode()) {
            const u64 vt = bypass_tally.vs_total.load();
            const u64 vb = bypass_tally.vs_bypassed.load();
            const u64 pt = bypass_tally.ps_total.load();
            const u64 pb = bypass_tally.ps_bypassed.load();
            const u64 tt = vt + pt;
            const u64 tb = vb + pb;
            std::printf("Render boundary: bypass: VS %llu/%llu (%.1f%%, eud_kept %llu), PS %llu/%llu (%.1f%%), "
                        "total %llu/%llu (%.1f%%); reject VS[unsafe=%llu sig=%llu ring=%llu cmd=%llu ready=%llu emb=%llu] "
                        "PS[unsafe=%llu sig=%llu ring=%llu cmd=%llu ready=%llu emb=%llu]; "
                        "unsafe_plans[ud=%llu rc=%llu fmask=%llu flatbuf=%llu] sig_full=%llu\n",
                        static_cast<unsigned long long>(vb), static_cast<unsigned long long>(vt),
                        vt ? (100.0 * double(vb) / double(vt)) : 0.0,
                        static_cast<unsigned long long>(bypass_tally.vs_eud_kept.load()),
                        static_cast<unsigned long long>(pb), static_cast<unsigned long long>(pt),
                        pt ? (100.0 * double(pb) / double(pt)) : 0.0,
                        static_cast<unsigned long long>(tb), static_cast<unsigned long long>(tt),
                        tt ? (100.0 * double(tb) / double(tt)) : 0.0,
                        static_cast<unsigned long long>(bypass_tally.vs_reject[static_cast<std::size_t>(BypassRejectReason::UnsafePlan)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_reject[static_cast<std::size_t>(BypassRejectReason::UnseenSig)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_reject[static_cast<std::size_t>(BypassRejectReason::RingFull)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_reject[static_cast<std::size_t>(BypassRejectReason::NoCmdRoom)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_reject[static_cast<std::size_t>(BypassRejectReason::StageNotReady)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_embedded_cb.load()),
                        static_cast<unsigned long long>(bypass_tally.ps_reject[static_cast<std::size_t>(BypassRejectReason::UnsafePlan)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_reject[static_cast<std::size_t>(BypassRejectReason::UnseenSig)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_reject[static_cast<std::size_t>(BypassRejectReason::RingFull)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_reject[static_cast<std::size_t>(BypassRejectReason::NoCmdRoom)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_reject[static_cast<std::size_t>(BypassRejectReason::StageNotReady)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_embedded_cb.load()),
                        static_cast<unsigned long long>(bypass_tally.unsafe_ud_mask.load()),
                        static_cast<unsigned long long>(bypass_tally.unsafe_readconst.load()),
                        static_cast<unsigned long long>(bypass_tally.unsafe_fmask.load()),
                        static_cast<unsigned long long>(bypass_tally.unsafe_flatbuf.load()),
                        static_cast<unsigned long long>(bypass_tally.sig_table_full.load()));
            std::printf("Render boundary: bypass not_ready VS[plan=%llu tex0=%llu samp0=%llu cb0=%llu "
                        "tdiff=%llu sdiff=%llu cbdiff=%llu rw=%llu] "
                        "PS[plan=%llu tex0=%llu samp0=%llu cb0=%llu "
                        "tdiff=%llu sdiff=%llu cbdiff=%llu rw=%llu]\n",
                        static_cast<unsigned long long>(bypass_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::PlanMismatch)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::TexNull)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::SampNull)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::CbZero)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::TexDisagree)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::SampDisagree)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::CbDisagree)].load()),
                        static_cast<unsigned long long>(bypass_tally.vs_not_ready[static_cast<std::size_t>(StageNotReadyReason::WritableBuf)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::PlanMismatch)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::TexNull)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::SampNull)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::CbZero)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::TexDisagree)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::SampDisagree)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::CbDisagree)].load()),
                        static_cast<unsigned long long>(bypass_tally.ps_not_ready[static_cast<std::size_t>(StageNotReadyReason::WritableBuf)].load()));
        }
    }
    std::printf("Render boundary: compute: commitCompute %llu, dispatches tagged %llu, libGnm dispatches without "
                "a compute state %llu; dispatch packets %llu, with a record %llu; stages %llu, from the compute "
                "state %llu, without a plan %llu, a resource without a sharp %llu; sharps compared %llu, "
                "differing %llu; without a record: walking tables %llu, registers only %llu\n",
                static_cast<unsigned long long>(compute_calls.load()),
                static_cast<unsigned long long>(dispatches_filed.load()),
                static_cast<unsigned long long>(gnm_dispatch_without_state.load()),
                static_cast<unsigned long long>(compute_tally.packets),
                static_cast<unsigned long long>(compute_tally.found),
                static_cast<unsigned long long>(compute_tally.stages),
                static_cast<unsigned long long>(compute_tally.filled),
                static_cast<unsigned long long>(compute_tally.no_plan),
                static_cast<unsigned long long>(compute_tally.failed),
                static_cast<unsigned long long>(compute_tally.sharps),
                static_cast<unsigned long long>(compute_tally.differed),
                static_cast<unsigned long long>(compute_tally.unrecorded_tables),
                static_cast<unsigned long long>(compute_tally.unrecorded_registers));
    std::printf("Render boundary: dispatches without a compute state from");
    for (u32 i = 0; i < DispatchSites && dispatch_site[i].load(); ++i) {
        std::printf(" %#llx %llu", static_cast<unsigned long long>(dispatch_site[i].load()),
                    static_cast<unsigned long long>(dispatch_site_calls[i].load()));
    }
    std::printf("\n");
    std::printf("Render boundary: method calls");
    for (u32 m = 0; m < Methods; ++m) {
        std::printf(" %s %llu", method_names[m], static_cast<unsigned long long>(method_calls[m].load()));
    }
    std::printf("; tagged %llu, no room to tag %llu, libGnm draws outside %llu, inside a method but not its "
                "own %llu\n",
                static_cast<unsigned long long>(filed.load()), static_cast<unsigned long long>(no_room.load()),
                static_cast<unsigned long long>(gnm_without_method.load()),
                static_cast<unsigned long long>(gnm_nested.load()));
    std::printf("Render boundary: draw packets with a record %llu, without %llu; agree/compared:",
                static_cast<unsigned long long>(tally.compared[Found]),
                static_cast<unsigned long long>(tally.compared[Missing]));
    for (int f = TopologyField; f < Fields; ++f) {
        std::printf(" %s %llu/%llu", field_names[f], static_cast<unsigned long long>(tally.compared[f] - tally.differ[f]),
                    static_cast<unsigned long long>(tally.compared[f]));
    }
    for (int s = 0; s < StageCount; ++s) {
        std::printf(" %s shader %llu/%llu", stage_names[s],
                    static_cast<unsigned long long>(tally.shader_compared[s] - tally.shader_differ[s]),
                    static_cast<unsigned long long>(tally.shader_compared[s]));
    }
    std::printf("\nRender boundary: resources: draws prepared %llu, not %llu; found/read:",
                static_cast<unsigned long long>(resources.prepared), static_cast<unsigned long long>(resources.unprepared));
    for (int k = 0; k < Resources; ++k) {
        std::printf(" %s %llu/%llu", resource_names[k], static_cast<unsigned long long>(resources.found[k]),
                    static_cast<unsigned long long>(resources.read[k]));
    }
    std::printf("\n");
    ReportSlotMaps();
    ReportInventory();
    if (take_mesh_draws) {
        std::printf("Render boundary: mesh draws from the draw state %llu, resources taken %llu, differing from the "
                    "user data's %llu\n",
                    static_cast<unsigned long long>(taken.draws), static_cast<unsigned long long>(taken.resources),
                    static_cast<unsigned long long>(taken.differed));
    }
    std::fflush(stdout);
    last_report = now;
}
} // namespace

bool Observing() {
    return observing;
}

bool DirectCheck() {
    return direct_check;
}

bool DirectMode() {
    return direct_mode;
}

void WorkerClearTag() {
    worker_tag_number = 0;
    worker_tag_next = nullptr;
    worker_has_record = false;
    worker_has_compact = false;
}

namespace {

inline u64 PopRetRc(BbGuestRegs* r) {
    const u64 ret = Read<u64>(r->r[4]);
    r->r[4] += 8u;
    return ret;
}

inline bool HasTessOrGs(u64 state) {
    return Read<u64>(state + Stages + Hull * StageSize + StageShader) != 0 ||
           Read<u64>(state + Stages + Domain * StageSize + StageShader) != 0 ||
           Read<u64>(state + Stages + Geometry * StageSize + StageShader) != 0;
}

inline void ReadDirectDrawStateFromGuest(u64 state, Method method, u32 count, u32 instances,
                                         u32 first_index, u32 base_vertex, u64 indirect_args_addr,
                                         u32 indirect_data_offset, u32 indirect_base_vtx_loc,
                                         DirectDrawState& ds, u64& out_managed_index,
                                         u64& out_managed_index_offset) {
    ds = DirectDrawState{};
    ds.method = u8(method);
    out_managed_index = 0;
    out_managed_index_offset = 0;
    const bool is_indexed = (method == DrawIndexed || method == DrawIndexedInstanced ||
                             method == DrawIndexedIndirect);
    const bool is_indirect = (method == DrawIndirect || method == DrawIndexedIndirect);
    const bool is_instanced = (method == DrawInstanced || method == DrawIndexedInstanced);
    if (is_indexed) {
        ds.flags |= DirectDrawFlagIndexed;
    }
    if (is_indirect) {
        ds.flags |= DirectDrawFlagIndirect;
        ds.indirect_args_addr = indirect_args_addr;
        ds.indirect_data_offset = indirect_data_offset;
        ds.indirect_base_vtx_loc = indirect_base_vtx_loc;
    } else {
        ds.flags |= DirectDrawFlagHasBaseVertex;
        ds.index_count = count;
        ds.instance_count = is_instanced ? instances : 1u;
        ds.base_vertex = base_vertex;
        if (is_instanced) {
            ds.flags |= DirectDrawFlagInstanced;
        }
    }
    ds.input_layout = Read<u64>(state);
    ds.topology = Read<u32>(state + Topology);
    ds.index_format = Read<u32>(state + IndexFormat);
    ds.index_offset = Read<u32>(state + IndexOffset);
    if (is_indexed && !is_indirect) {
        const u64 buffer = Read<u64>(state + IndexBuffer);
        const u64 elem_size = ds.index_format == 0x2au ? 4u : 2u;
        if (buffer && !Read<u8>(buffer + BufferManaged)) {
            ds.index_base =
                Read<u64>(buffer + BufferAddress) + ds.index_offset + u64(first_index) * elem_size;
        } else if (buffer) {
            out_managed_index = buffer;
            out_managed_index_offset = ds.index_offset + u64(first_index) * elem_size;
        }
    }
    const u64 vs_stage = state + Stages + Vertex * StageSize;
    const u64 ps_stage = state + Stages + Pixel * StageSize;
    const u64 vs_shader = Read<u64>(vs_stage + StageShader);
    const u64 ps_shader = Read<u64>(ps_stage + StageShader);
    ds.vs_code = vs_shader ? Read<u64>(vs_shader + ShaderCode) : 0;
    ds.ps_code = ps_shader ? Read<u64>(ps_shader + ShaderCode) : 0;
    if (const u64 rast = Read<u64>(state + Rasterizer)) {
        ds.flags |= DirectDrawFlagHasRast;
        ds.rast_ptr = rast;
        ds.clip_control = Read<u32>(rast);
        ds.polygon_control = Read<u32>(rast + 4u);
        if (Read<u8>(rast + ScissorEnable) != 0) {
            ds.flags |= DirectDrawFlagScissorEnable;
        }
    }
    std::memcpy(ds.viewport, reinterpret_cast<const void*>(state + Viewports), sizeof(ds.viewport));
    std::memcpy(ds.scissor, reinterpret_cast<const void*>(state + Scissors), sizeof(ds.scissor));
    if (const u64 blend = Read<u64>(state + Blend)) {
        ds.flags |= DirectDrawFlagHasBlend;
        ds.blend_ptr = blend;
        ds.target_mask = Read<u32>(blend);
        std::memcpy(ds.blend_control, reinterpret_cast<const void*>(blend + 4u),
                    sizeof(ds.blend_control));
    }
    if (const u64 depth_stencil = Read<u64>(state + DepthStencil)) {
        ds.flags |= DirectDrawFlagHasDepthStencil;
        ds.ds_ptr = depth_stencil;
        ds.depth_control = Read<u32>(depth_stencil);
        ds.stencil_control = Read<u32>(depth_stencil + 4u);
    }
    ds.stencil_ref = Read<u8>(state + StencilReference);
    std::memcpy(ds.blend_constants, reinterpret_cast<const void*>(state + BlendColor),
                sizeof(ds.blend_constants));
    std::memcpy(ds.depth_bounds, reinterpret_cast<const void*>(state + DepthBounds),
                sizeof(ds.depth_bounds));
    for (int i = 0; i < 8; ++i) {
        if (const u64 rt = Read<u64>(state + RenderTargets + 8u * u64(i))) {
            ds.rt_valid_mask |= u8(1u << i);
            ds.color_base[i] = u64(Read<u32>(rt + GnmTarget + ColorBase)) << 8;
            ds.cb_extent[i] = Read<u32>(rt + GnmTarget + RenderTargetExtent);
        }
    }
    if (const u64 dt = Read<u64>(state + DepthTarget)) {
        ds.dt_valid = 1u;
        ds.depth_base = u64(Read<u32>(dt + GnmTarget + DepthReadBase)) << 8;
        ds.db_extent = Read<u32>(dt + GnmTarget + DepthTargetExtent);
    }
}

inline void ReadVertexBuffersFromStateMasked(u64 ctx, u64 state, u32 mask, u64 ptrs[32],
                                             u64 addrs[32], u32 sizes[32], u32 strides[32],
                                             u32 offsets[32]) {
    const u64 geom_mgr = ctx + ContextGeometryManager;
    while (mask) {
        const u32 i = static_cast<u32>(__builtin_ctz(mask));
        mask &= mask - 1u;
        const u64 p = Read<u64>(state + VertexBuffers + 8u * u64(i));
        ptrs[i] = p;
        strides[i] = Read<u32>(state + VertexStrides + 4u * u64(i));
        offsets[i] = Read<u32>(state + VertexOffsets + 4u * u64(i));
        if (!p) {
            addrs[i] = 0ull;
            sizes[i] = 0u;
            continue;
        }
        sizes[i] = Read<u32>(p + BufferSize);
        if (Read<u8>(p + BufferManaged) != 0) {
            if (geom_inline_ok) {
                const u64 resolved =
                    BbRenderBoundaryCore::LookupGeometryBufferAddress(geom_mgr, p + BufferHandle);
                addrs[i] = resolved ? resolved : UINT64_MAX;
            } else {
                addrs[i] = UINT64_MAX;
            }
        } else {
            addrs[i] = Read<u64>(p + BufferAddress);
        }
    }
}

inline void ReadVertexBuffersFromState(u64 ctx, u64 state, u64 ptrs[32], u64 addrs[32],
                                       u32 sizes[32], u32 strides[32], u32 offsets[32]) {
    std::memcpy(ptrs, reinterpret_cast<const void*>(state + VertexBuffers), 32 * sizeof(u64));
    std::memcpy(strides, reinterpret_cast<const void*>(state + VertexStrides), 32 * sizeof(u32));
    std::memcpy(offsets, reinterpret_cast<const void*>(state + VertexOffsets), 32 * sizeof(u32));
    const u64 geom_mgr = ctx + ContextGeometryManager;
    for (u32 i = 0; i < 32u; ++i) {
        if (!ptrs[i]) {
            addrs[i] = 0ull;
            sizes[i] = 0u;
            continue;
        }
        sizes[i] = Read<u32>(ptrs[i] + BufferSize);
        if (Read<u8>(ptrs[i] + BufferManaged) != 0) {
            if (geom_inline_ok) {
                const u64 resolved = BbRenderBoundaryCore::LookupGeometryBufferAddress(
                    geom_mgr, ptrs[i] + BufferHandle);
                addrs[i] = resolved ? resolved : UINT64_MAX;
            } else {
                addrs[i] = UINT64_MAX;
            }
        } else {
            addrs[i] = Read<u64>(ptrs[i] + BufferAddress);
        }
    }
}

inline void WriteU32(u64 addr, u32 val) {
    std::memcpy(reinterpret_cast<void*>(addr), &val, sizeof(val));
}
inline void WriteU64(u64 addr, u64 val) {
    std::memcpy(reinterpret_cast<void*>(addr), &val, sizeof(val));
}

// Compile-time checks verifying exact sizes of AmdGpu::Regs fields snapshotted by Stage 5C-Max.
static_assert(sizeof(AmdGpu::ShaderProgram) == DirectProgWords * sizeof(u32));
static_assert(sizeof(AmdGpu::PolygonOffset) == 5 * sizeof(u32));
static_assert(sizeof(AmdGpu::ClipperControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::PolygonControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::ModeControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::LineControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::AaConfig) == sizeof(u32));
static_assert(sizeof(AmdGpu::BlendControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::ColorControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::ColorBufferMask) == sizeof(u32));
static_assert(sizeof(AmdGpu::DepthControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::DepthRenderControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::DepthRenderOverride) == sizeof(u32));
static_assert(sizeof(AmdGpu::StencilControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::StencilRefMask) == sizeof(u32));
static_assert(sizeof(AmdGpu::ShaderStageEnable) == sizeof(u32));
static_assert(sizeof(AmdGpu::PsInput) == sizeof(u32));
static_assert(sizeof(AmdGpu::PsInputControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::VsOutputConfig) == sizeof(u32));
static_assert(sizeof(AmdGpu::VsOutputControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::BarycentricControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::ShaderPosFormat) == sizeof(u32));
static_assert(sizeof(AmdGpu::ShaderExportFormat) == sizeof(u32));
static_assert(sizeof(AmdGpu::ColorExportFormat) == sizeof(u32));
static_assert(sizeof(AmdGpu::DepthShaderControl) == sizeof(u32));
static_assert(sizeof(AmdGpu::ColorBuffer) == 15 * sizeof(u32));
static_assert(sizeof(AmdGpu::DepthBuffer) == 8 * sizeof(u32));
static_assert(offsetof(AmdGpu::Regs, depth_view) == (0xa000u + 0x02u) * sizeof(u32));
static_assert(offsetof(AmdGpu::Regs, depth_htile_data_base) == (0xa000u + 0x05u) * sizeof(u32));
static_assert(offsetof(AmdGpu::Regs, depth_buffer) == (0xa000u + 0x10u) * sizeof(u32));
static_assert(offsetof(AmdGpu::Regs, color_buffers) == (0xa000u + 0x318u) * sizeof(u32));

inline void ReadDirectRtDtSnapshotFromGuest(u64 state, DirectRtDtSnapshot& snap) {
    snap = DirectRtDtSnapshot{};
    for (int i = 0; i < 8; ++i) {
        if (const u64 rt = Read<u64>(state + RenderTargets + 8u * u64(i))) {
            snap.rt_valid_mask |= u8(1u << i);
            std::memcpy(snap.cb_regs[i], reinterpret_cast<const void*>(rt + GnmTarget),
                        DirectCbWords * sizeof(u32));
            snap.cb_extent[i] = Read<u32>(rt + GnmTarget + RenderTargetExtent);
        }
    }
    if (const u64 dt = Read<u64>(state + DepthTarget)) {
        snap.dt_valid = 1u;
        std::memcpy(snap.db_regs, reinterpret_cast<const void*>(dt + GnmTarget),
                    DirectDbWords * sizeof(u32));
        snap.db_view = Read<u32>(dt + GnmTarget + 0x20u);
        snap.db_htile_base = Read<u32>(dt + GnmTarget + 0x24u);
        snap.db_htile_surface = Read<u32>(dt + GnmTarget + 0x28u);
        snap.db_depth_info = Read<u32>(dt + GnmTarget + 0x2cu);
        snap.db_extent = Read<u32>(dt + GnmTarget + DepthTargetExtent);
    }
    snap.aa_samples = BbRenderBoundaryCore::ComputeDirectRtDtSamples(snap);
}

inline bool IsCanonicalGuestPtr(u64 p) {
    return p >= 0x10000ull && p < 0x0000800000000000ull && (p & 7ull) == 0u;
}

inline bool HasPendingOmResolve(u64 ctx, const u64 old_rt_ptrs[8], u64 old_dt_ptr,
                                const u64 new_rt_ptrs[8], u64 new_dt_ptr) {
    const u64 om = ctx + CtxOmState;
    u8 active_rt_mask = 0u;
    bool any_rt_fc_elim = false;
    for (int i = 0; i < 8; ++i) {
        const u64 old_rt = old_rt_ptrs[i];
        const u64 new_rt = new_rt_ptrs[i];
        const bool old_valid = old_rt != 0u && old_rt != UINT64_MAX;
        const bool new_valid = new_rt != 0u && new_rt != UINT64_MAX;
        if (old_valid || new_valid) {
            active_rt_mask |= u8(1u << i);
        }
        if (old_valid && old_rt != new_rt) {
            if (!IsCanonicalGuestPtr(old_rt)) {
                return true;
            }
            if (const u64 meta = Read<u64>(old_rt + 0x08u)) {
                if (!IsCanonicalGuestPtr(meta)) {
                    return true;
                }
                if (BbRenderBoundaryCore::ColorTargetNeedsFastClearElim(
                        Read<u8>(meta + 0x3bu), Read<u8>(meta + 0x3du),
                        Read<u32>(old_rt + 0x40u), Read<u8>(old_rt + 0x21u))) {
                    any_rt_fc_elim = true;
                }
            }
        }
    }
    bool dt_htile_decomp = false;
    if (old_dt_ptr != new_dt_ptr && old_dt_ptr != 0u && old_dt_ptr != UINT64_MAX) {
        if (!IsCanonicalGuestPtr(old_dt_ptr)) {
            return true;
        }
        if (const u64 meta = Read<u64>(old_dt_ptr + 0x08u)) {
            if (!IsCanonicalGuestPtr(meta)) {
                return true;
            }
            dt_htile_decomp = BbRenderBoundaryCore::DepthTargetNeedsHtileDecompress(
                Read<u8>(meta + 0x3bu), Read<u8>(meta + 0x3du),
                Read<u32>(old_dt_ptr + 0x48u), Read<u32>(old_dt_ptr + 0x5cu),
                Read<u8>(old_dt_ptr + 0x13u));
        }
    }
    return BbRenderBoundaryCore::DirectRtDtHasPendingResolve(
        any_rt_fc_elim, dt_htile_decomp, active_rt_mask,
        Read<u32>(om + 0x188u), Read<u8>(om + 0xffu), Read<u8>(om + 0x147u));
}

// Exact content-hashed state keys derived from eboot.elf disassembly of:
// - CG::RasterizerState::apply (0x26d3370): 24 bytes of CgRasterizerState + dt+0x44 == 0x37
// - CG::OutputMergerState::apply (0x26d2230): 36 bytes of CgBlendState, 12 bytes of CgDepthStencilState
// - CG::ResourceBinder::commitGraphics (0x26bc320): (vs_code, ps_code, input_layout, rt_dt_fmt_key)
constexpr std::size_t CgRastStateBytes = 0x18u;
constexpr std::size_t CgBlendStateBytes = 0x24u;
constexpr std::size_t CgDsStateBytes = 0x0cu;
constexpr u64 BinderVbDirtyMask = 0x25a0u;
constexpr u64 BinderVbDirectMask = 0x25b0u;
constexpr u64 BinderVbTableMask = 0x25b4u;
constexpr u64 BinderVbSlotRanges = 0x25b8u;
constexpr u64 BinderVbDescInfo = 0x2638u;
constexpr u64 BinderVbTemplates = 0x26c0u;
constexpr u64 BinderVbTableRegPtr = 0x28c0u;
constexpr u64 BinderVbTableStart = 0x28ccu;
constexpr u64 BinderVbTableCount = 0x28cdu;
constexpr u64 BinderVbShadowDescs = 0xa260u;

inline void ComputeDirectStateKeys(u64 state, u64 vs_code, u64 ps_code,
                                   u64& out_prog_key, u64& out_rast_key,
                                   u64& out_blend_key, u64& out_ds_key) {
    const u64 dt = Read<u64>(state + DepthTarget);
    const u32 dt_z_is_16 = (dt && Read<u32>(dt + 0x44u) == 0x37u) ? 1u : 0u;
    u64 rt_fmt = 0x5254445400000000ull ^ u64((dt ? 1u : 0u) | (dt_z_is_16 << 1));
    for (int i = 0; i < 8; ++i) {
        const u64 rt = Read<u64>(state + RenderTargets + 8u * u64(i));
        const u64 v = rt ? ((u64(Read<u32>(rt + GnmTarget + 0x10u) & 0x00001f7cu) << 1) | 1ull) : 0ull;
        rt_fmt = MixSig(rt_fmt, v);
    }
    if (const u64 rast = Read<u64>(state + Rasterizer)) {
        out_rast_key = HashStateBytes(reinterpret_cast<const void*>(rast), CgRastStateBytes,
                                      0x5241535400000000ull ^ dt_z_is_16);
    } else {
        out_rast_key = 0x5241535400000001ull | (u64(dt_z_is_16) << 1);
    }
    if (const u64 blend = Read<u64>(state + Blend)) {
        out_blend_key = HashStateBytes(reinterpret_cast<const void*>(blend), CgBlendStateBytes,
                                       0x424c4e4400000000ull);
    } else {
        out_blend_key = 0x424c4e4400000001ull;
    }
    if (const u64 ds_ptr = Read<u64>(state + DepthStencil)) {
        out_ds_key = HashStateBytes(reinterpret_cast<const void*>(ds_ptr), CgDsStateBytes,
                                    0x4453544e00000000ull ^ dt_z_is_16);
    } else {
        out_ds_key = 0x4453544e00000001ull | (u64(dt_z_is_16) << 1);
    }
    const u64 input_layout = Read<u64>(state);
    u64 vs_sig_words[4] = {};
    u64 ps_sig_words[4] = {};
    if (vs_code) {
        std::memcpy(vs_sig_words, reinterpret_cast<const void*>(vs_code), sizeof(vs_sig_words));
    }
    if (ps_code) {
        std::memcpy(ps_sig_words, reinterpret_cast<const void*>(ps_code), sizeof(ps_sig_words));
    }
    const u64 prog_words[12] = {
        vs_code, ps_code, input_layout, rt_fmt,
        vs_sig_words[0], vs_sig_words[1], vs_sig_words[2], vs_sig_words[3],
        ps_sig_words[0], ps_sig_words[1], ps_sig_words[2], ps_sig_words[3],
    };
    out_prog_key = HashStateBytes(prog_words, sizeof(prog_words), 0x50524f4700000000ull);
}

inline void CaptureDirectProgVbMap(u64 binder, u64 vs_shader, u64 ps_shader, u64 input_layout,
                                   DirectProgVbMap& map) {
    map = DirectProgVbMap{};
    if (!vs_shader ||
        Read<u64>(binder + BinderInputLayout) != input_layout ||
        Read<u64>(binder + BinderVsShader) != vs_shader) {
        return;
    }
    map.vs_has_emb_cb = (Read<u8>(vs_shader + ShaderHasEmbeddedCb) != 0 &&
                         (Read<u64>(binder + BinderVsUsedSampCb) & 0x80000000ull) != 0)
                            ? 1u
                            : 0u;
    map.ps_has_emb_cb = (ps_shader && Read<u8>(ps_shader + ShaderHasEmbeddedCb) != 0 &&
                         (Read<u64>(binder + BinderPsUsedSampCb) & 0x80000000ull) != 0)
                            ? 1u
                            : 0u;
    const u32 direct_mask = Read<u32>(binder + BinderVbDirectMask);
    const u32 table_mask = Read<u32>(binder + BinderVbTableMask);
    const u8 vb_start = Read<u8>(binder + BinderVbTableStart);
    const u8 vb_count = Read<u8>(binder + BinderVbTableCount);
    map.direct_mask = direct_mask;
    map.table_mask = table_mask;
    map.vb_table_start = vb_start;
    map.vb_table_count = vb_count;
    if (vb_count > MaxDirectVbDescs || u32(vb_start) + u32(vb_count) > MaxGpuVbTableSlots) {
        return;
    }
    if (table_mask != 0u || vb_count != 0u) {
        const u64 reg_ptr = Read<u64>(binder + BinderVbTableRegPtr);
        if (!reg_ptr) {
            return;
        }
        const u32 reg_raw = Read<u32>(reg_ptr);
        if ((reg_raw & 0xf0u) > 0xfu || (reg_raw & 0xffu) > 14u) {
            return; // EUD table pointer: fall back cleanly
        }
        map.vb_table_reg = u8(reg_raw & 0xffu);
        if (vb_count > 0u) {
            std::memcpy(map.init_table,
                        reinterpret_cast<const void*>(binder + BinderVbShadowDescs + u64(vb_start) * 16u),
                        std::size_t(vb_count) * 16u);
        }
    }
    const auto collect_mask = [&](u32 mask, u8 is_direct) -> bool {
        while (mask) {
            const u32 slot = u32(std::countr_zero(mask));
            mask &= mask - 1u;
            const u32 range = Read<u32>(binder + BinderVbSlotRanges + 4u * u64(slot));
            const u32 start = range & 0xffu;
            const u32 cnt = (range >> 8) & 0xffu;
            if (cnt == 0u) {
                continue;
            }
            if (map.slot_count >= MaxDirectVbDescs || u32(map.entry_count) + cnt > MaxDirectVbDescs) {
                return false;
            }
            DirectVbSlotRange& sr = map.slots[map.slot_count++];
            sr.slot = u8(slot);
            sr.first_entry = map.entry_count;
            sr.entry_count = u8(cnt);
            for (u32 i = start; i < start + cnt; ++i) {
                const u32 val = Read<u32>(binder + BinderVbDescInfo + 4u * u64(i));
                const u8 desc_idx = u8(val & 0xffu);
                const u32 reg_info = val >> 8;
                DirectVbDescEntry& e = map.entries[map.entry_count++];
                e.desc_idx = desc_idx;
                e.is_direct = is_direct;
                if (is_direct) {
                    if ((reg_info & 0xf0u) > 0xfu || (reg_info & 0xffu) > 12u) {
                        return false; // EUD direct V#: fall back cleanly
                    }
                    e.reg_info = u8(reg_info & 0xffu);
                } else {
                    if (desc_idx < vb_start || u32(desc_idx) >= u32(vb_start) + u32(vb_count)) {
                        return false;
                    }
                }
                std::memcpy(e.tmpl,
                            reinterpret_cast<const void*>(binder + BinderVbTemplates + 16u * u64(i)),
                            sizeof(e.tmpl));
                e.tmpl_base = u64(e.tmpl[0]) | (u64(e.tmpl[1] & 0xfffu) << 32);
            }
        }
        return true;
    };
    if (!collect_mask(direct_mask, 1u) || !collect_mask(table_mask, 0u)) {
        return;
    }
    map.supported = 1u;
}

inline bool BuildDirectVbData(u64 state, const DirectProgVbMap& map,
                              const u64 vb_addr[32], const u32 vb_size[32],
                              DirectDrawState& ds, bool& out_managed_vb) {
    out_managed_vb = false;
    if (!map.supported) {
        return false;
    }
    if (map.vb_table_count > 0u) {
        std::memcpy(ds.vb_table, map.init_table, std::size_t(map.vb_table_count) * 16u);
    }
    ds.vb_table_start = map.vb_table_start;
    ds.vb_table_count = map.vb_table_count;
    ds.vb_table_reg = map.vb_table_reg;
    ds.vb_direct_count = 0u;
    for (u32 s = 0; s < map.slot_count; ++s) {
        const DirectVbSlotRange& sr = map.slots[s];
        const u64 buf = Read<u64>(state + VertexBuffers + 8u * u64(sr.slot));
        if (!buf) {
            continue;
        }
        const bool is_managed = Read<u8>(buf + BufferManaged) != 0;
        const u64 buf_base = vb_addr[sr.slot];
        if (!buf_base || buf_base == UINT64_MAX) {
            if (is_managed) {
                out_managed_vb = true;
            }
            return false;
        }
        const u32 stride = Read<u32>(state + VertexStrides + 4u * u64(sr.slot));
        if (!stride) {
            return false;
        }
        const u32 buf_size = vb_size[sr.slot];
        const u32 offset = Read<u32>(state + VertexOffsets + 4u * u64(sr.slot));
        for (u32 k = 0; k < sr.entry_count; ++k) {
            const DirectVbDescEntry& e = map.entries[sr.first_entry + k];
            u32 vsharp[4];
            BbRenderBoundaryCore::BuildDirectVbSharp(e.tmpl, e.tmpl_base, buf_base, buf_size,
                                                     stride, offset, is_managed, vsharp);
            if (e.is_direct) {
                if (ds.vb_direct_count >= MaxDirectVbDirect) {
                    return false;
                }
                ds.vb_direct_reg[ds.vb_direct_count] = e.reg_info;
                std::memcpy(ds.vb_direct[ds.vb_direct_count], vsharp, sizeof(vsharp));
                ++ds.vb_direct_count;
            } else {
                std::memcpy(ds.vb_table[e.desc_idx - map.vb_table_start], vsharp, sizeof(vsharp));
            }
        }
    }
    if (ds.vb_direct_count > 0u) {
        ds.flags |= DirectDrawFlagHasVbDirect;
    }
    if (ds.vb_table_count > 0u) {
        ds.flags |= DirectDrawFlagHasVbTable;
    }
    return true;
}

inline void LearnDirectSnapshotsFromRegs(u64 key, const AmdGpu::Regs& regs) {
    DirectLearnMeta meta{};
    if (!BbRenderBoundaryCore::ReadDirectLearnSlot(direct_learn_slots, key, meta)) {
        return;
    }
    if (meta.rast_key && !direct_rast_cache.Has(meta.rast_key)) {
        DirectRastSnapshot rs{};
        rs.clipper_control = Raw(regs.clipper_control);
        rs.polygon_control = Raw(regs.polygon_control);
        std::memcpy(rs.poly_offset, &regs.poly_offset, sizeof(rs.poly_offset));
        rs.mode_control = Raw(regs.mode_control);
        rs.line_control = Raw(regs.line_control);
        rs.aa_config = Raw(regs.aa_config);
        direct_rast_cache.Store(meta.rast_key, rs);
    }
    if (meta.blend_key && !direct_blend_cache.Has(meta.blend_key)) {
        DirectBlendSnapshot bs{};
        for (int i = 0; i < 8; ++i) {
            bs.blend_control[i] = Raw(regs.blend_control[i]);
        }
        bs.color_control = Raw(regs.color_control);
        bs.color_target_mask = Raw(regs.color_target_mask);
        direct_blend_cache.Store(meta.blend_key, bs);
    }
    if (meta.ds_key && !direct_ds_cache.Has(meta.ds_key)) {
        DirectDsSnapshot dss{};
        dss.depth_control = Raw(regs.depth_control);
        dss.depth_render_control = Raw(regs.depth_render_control);
        dss.depth_render_override = Raw(regs.depth_render_override);
        dss.stencil_control = Raw(regs.stencil_control);
        dss.stencil_ref_front_mask = Raw(regs.stencil_ref_front) & 0x00ffff00u;
        dss.stencil_ref_back_mask = Raw(regs.stencil_ref_back) & 0x00ffff00u;
        direct_ds_cache.Store(meta.ds_key, dss);
    }
    if (meta.prog_key && !direct_prog_cache.Has(meta.prog_key)) {
        DirectProgSnapshot ps{};
        std::memcpy(ps.vs_program, &regs.vs_program, sizeof(ps.vs_program));
        std::memcpy(ps.ps_program, &regs.ps_program, sizeof(ps.ps_program));
        ps.stage_enable = Raw(regs.stage_enable);
        ps.ps_input_addr = Raw(regs.ps_input_addr);
        ps.ps_input_ena = Raw(regs.ps_input_ena);
        std::memcpy(ps.ps_inputs, regs.ps_inputs.data(), sizeof(ps.ps_inputs));
        ps.vs_output_config = Raw(regs.vs_output_config);
        ps.vs_output_control = Raw(regs.vs_output_control);
        ps.barycentric_control = Raw(regs.barycentric_control);
        ps.num_interp = regs.num_interp;
        ps.shader_pos_format = Raw(regs.shader_pos_format);
        ps.z_export_format = Raw(regs.z_export_format);
        ps.color_export_format = Raw(regs.color_export_format);
        ps.color_shader_mask = Raw(regs.color_shader_mask);
        ps.depth_shader_control = Raw(regs.depth_shader_control);
        ps.vgt_instance_step_rate_0 = regs.vgt_instance_step_rate_0;
        ps.vgt_instance_step_rate_1 = regs.vgt_instance_step_rate_1;
        ps.enable_primitive_restart = regs.enable_primitive_restart;
        ps.primitive_restart_index = regs.primitive_restart_index;
        direct_prog_cache.Store(meta.prog_key, ps);
    }
}

/// Invalidates only the guest context cache fields mutated by prior Stage 5C direct draws so the
/// fallback call sequence (OM::apply, IA::apply, Rast::apply, commitGraphics) re-emits them.
inline void InvalidateGuestCachesIfNeeded(u64 ctx, u64 state, DirectShadowState& shadow) {
    const u32 d = shadow.TakeContextDirty(ctx);
    if (!d) {
        return;
    }
    const u64 ia = ctx + CtxIaState;
    const u64 rast = ctx + CtxRastState;
    const u64 om = ctx + CtxOmState;
    if (d & (BbRenderBoundaryCore::DirectDirty::Ia | BbRenderBoundaryCore::DirectDirty::Index)) {
        WriteU64(ia + 0x00, 0ull);
        WriteU32(ia + 0x08, 0xffffffffu);
        WriteU32(ia + 0x0c, 0xffffffffu);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::Rast) {
        std::memset(reinterpret_cast<void*>(rast + 0x00), 0xff, 0x1cu);
        WriteU64(rast + 0x20, 0xffffffffffffffffull);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::Viewport) {
        WriteU32(rast + 0x28, Read<u32>(rast + 0x28) | 1u);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::Scissor) {
        WriteU32(rast + 0x2c, Read<u32>(rast + 0x2c) | 1u);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::Blend) {
        WriteU32(om + 0x08, 0xffffffffu);
        std::memset(reinterpret_cast<void*>(om + 0x10), 0xff, 0x20u);
        WriteU64(om + 0x190, 0xffffffffffffffffull);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::BlendColor) {
        static constexpr u32 kNan = 0x7fc00000u;
        WriteU32(om + 0x30, kNan);
        WriteU32(om + 0x34, kNan);
        WriteU32(om + 0x38, kNan);
        WriteU32(om + 0x3c, kNan);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::DepthStencil) {
        std::memset(reinterpret_cast<void*>(om + 0x48), 0xff, 0x0cu);
        WriteU64(om + 0x198, 0xffffffffffffffffull);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::StencilRef) {
        WriteU32(om + 0x50, 0xffffffffu);
        WriteU64(om + 0x198, 0xffffffffffffffffull);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::DepthBounds) {
        WriteU64(om + 0x58, 0x7fc000007fc00000ull);
    }
    if (d & BbRenderBoundaryCore::DirectDirty::RtDt) {
        // Preserve real previous target pointers only within the same command buffer so OM::apply
        // still emits any pending fast-clear eliminate / HTILE decompress without resurrecting
        // freed target pointers across a command-buffer reset.
        const u64 cmdbuf_chk = ctx + CtxCmdbuf;
        const bool same_cmdbuf =
            shadow.initialized && shadow.context == ctx && shadow.cmdbuf_begin != 0u &&
            Read<u64>(cmdbuf_chk + CommandBegin) == shadow.cmdbuf_begin &&
            Read<u64>(cmdbuf_chk + CommandPointer) >= shadow.last_cmdbuf_ptr;
        for (int i = 0; i < 8; ++i) {
            const u64 new_rt = Read<u64>(state + RenderTargets + 8u * u64(i));
            const u64 old_rt = shadow.rt_ptr[i];
            const u64 val = (same_cmdbuf && old_rt != new_rt && IsCanonicalGuestPtr(old_rt))
                                ? old_rt
                                : UINT64_MAX;
            WriteU64(om + 0x60u + 8u * u64(i), val);
            WriteU64(om + 0xa8u + 8u * u64(i), val);
        }
        const u64 new_dt = Read<u64>(state + DepthTarget);
        const u64 old_dt = shadow.dt_ptr;
        const u64 dt_val = (same_cmdbuf && old_dt != new_dt && IsCanonicalGuestPtr(old_dt))
                               ? old_dt
                               : UINT64_MAX;
        WriteU64(om + 0xa0u, dt_val);
        WriteU64(om + 0xe8u, dt_val);
        WriteU32(om + 0xf0u, 0xffffffffu);
        WriteU32(om + 0xf4u, 0xffffffffu);
        *reinterpret_cast<u8*>(om + 0x146u) = 8u;
        *reinterpret_cast<u8*>(om + 0xfeu) = 8u;
    }
    if (d & (BbRenderBoundaryCore::DirectDirty::Prog | BbRenderBoundaryCore::DirectDirty::Vs |
             BbRenderBoundaryCore::DirectDirty::Ps | BbRenderBoundaryCore::DirectDirty::Vb)) {
        const u64 binder = ctx + CtxBinder;
        for (int i = 0; i < 5; ++i) {
            WriteU64(binder + BinderVsDirtyBase + 8u * u64(i), 0xffffffffffffffffull);
            WriteU64(binder + BinderPsDirtyBase + 8u * u64(i), 0xffffffffffffffffull);
        }
        WriteU32(binder + BinderVbDirtyMask, 0xffffffffu);
        WriteU64(binder + BinderInputLayout, 0xffffffffffffffffull);
        tl_last_binder = 0;
    }
}

inline void PrepareFallbackPendingCompact(u64 ctx, u64 state, Method method) {
    RestoreBypassDirty();
    if (track_stats) {
        ++tl_stats.method_calls[method];
        if ((++tl_stats.tick & 511u) == 0) {
            FlushTlGameStats();
        }
    }
    tl_direct.pending.learn_meta.valid = 0;
    if (HasTessOrGs(state)) {
        tl_direct.pending.valid = false;
        tl_direct.pending.compact = false;
        return;
    }
    const u64 vs_stage = state + Stages + Vertex * StageSize;
    const u64 ps_stage = state + Stages + Pixel * StageSize;
    const u64 vs_shader = Read<u64>(vs_stage + StageShader);
    const u64 ps_shader = Read<u64>(ps_stage + StageShader);
    const u64 vs_code = vs_shader ? Read<u64>(vs_shader + ShaderCode) : 0;
    const u64 ps_code = ps_shader ? Read<u64>(ps_shader + ShaderCode) : 0;
    if (direct_mode && vs_code && Read<u64>(state + StateMultiVpPtr) == 0) {
        ComputeDirectStateKeys(state, vs_code, ps_code,
                               tl_direct.pending.learn_meta.prog_key, tl_direct.pending.learn_meta.rast_key,
                               tl_direct.pending.learn_meta.blend_key, tl_direct.pending.learn_meta.ds_key);
        tl_direct.pending.learn_meta.valid = 1u;
    }
    SyncCaptureTable();
    if (tl_direct.capture_table && vs_code) {
        const CompiledPlan* vs_cp = tl_direct.capture_table->Find(vs_code);
        const CompiledPlan* ps_cp = ps_code ? tl_direct.capture_table->Find(ps_code) : nullptr;
        if (vs_cp && ((ps_code == 0 && vs_cp->fits_compact) ||
                      (ps_cp && BbRenderBoundaryCore::CanPackTwoStages(*vs_cp, *ps_cp)))) {
            u8 val_cursor = 0;
            u8 cb_cursor = 0;
            tl_direct.pending.compact_snap.flags = 0;
            tl_direct.pending.compact_snap.spec_sig[0] = 0;
            tl_direct.pending.compact_snap.spec_sig[1] = 0;
            CaptureCompactStage(vs_stage, 0, *vs_cp, tl_direct.pending.compact_snap, val_cursor, cb_cursor);
            if (ps_cp) {
                CaptureCompactStage(ps_stage, 1, *ps_cp, tl_direct.pending.compact_snap, val_cursor, cb_cursor);
            } else {
                tl_direct.pending.compact_snap.plan_id[1] = 0;
                tl_direct.pending.compact_snap.tex_count[1] = 0;
                tl_direct.pending.compact_snap.samp_count[1] = 0;
                tl_direct.pending.compact_snap.cb_count[1] = 0;
                tl_direct.pending.compact_snap.tex_base[1] = val_cursor;
                tl_direct.pending.compact_snap.samp_base[1] = val_cursor;
                tl_direct.pending.compact_snap.cb_base[1] = val_cursor;
                tl_direct.pending.compact_snap.cb_size_base[1] = cb_cursor;
            }
            tl_direct.pending.compact_snap.values_total = val_cursor;
            tl_direct.pending.compact_snap.cb_size_total = cb_cursor;
            tl_direct.pending.compact_cb_total = cb_cursor;
            tl_direct.pending.compact_plan[0] = vs_cp;
            tl_direct.pending.compact_plan[1] = ps_cp;
            tl_direct.pending.compact_state = state;
            tl_direct.pending.compact_vs_shader = vs_shader;
            tl_direct.pending.compact_ps_shader = ps_shader;
            tl_direct.pending.compact_cbs_resolved = false;
            tl_direct.pending.context = ctx;
            tl_direct.pending.compact = true;
            tl_direct.pending.direct = false;
            tl_direct.pending.valid = true;
            return;
        }
    }
    tl_direct.pending.compact = false;
    tl_direct.pending.direct = false;
    Record& d = tl_direct.pending.record;
    d.method = u32(method);
    d.compute = false;
    d.shader[Vertex] = vs_code;
    d.shader[Pixel] = ps_code;
    tl_direct.pending.context = ctx;
    ReadStage(vs_stage, Vertex, d);
    ReadStage(ps_stage, Pixel, d);
    tl_direct.pending.valid = true;
}

inline bool TryEmitDirectDraw(DirectTls& tls, u64 ctx, u64 state, Method method, u32 count,
                              u32 instances, u32 first_index, u32 base_vertex, u64 args_buf,
                              u32 data_offset) {
    // Reject DrawIndexedIndirect (index buffer is not updated on the direct fast path).
    if (method == DrawIndexedIndirect) {
        return false;
    }
    if (HasTessOrGs(state) || Read<u64>(state + StateMultiVpPtr) != 0) {
        CountDirectReject(tls, DirectRejectReason::TessOrGs);
        return false;
    }
    if (!tls.shadow.CanTrackContext(ctx)) {
        return false;
    }
    const u64 vs_stage = state + Stages + Vertex * StageSize;
    const u64 ps_stage = state + Stages + Pixel * StageSize;
    const u64 vs_shader = Read<u64>(vs_stage + StageShader);
    const u64 ps_shader = Read<u64>(ps_stage + StageShader);
    if (!vs_shader) {
        CountDirectPlanReject(tls, DirectPlanRejectSub::MissingPlan);
        return false;
    }
    const u64 vs_code = Read<u64>(vs_shader + ShaderCode);
    const u64 ps_code = ps_shader ? Read<u64>(ps_shader + ShaderCode) : 0;
    if (!vs_code) {
        CountDirectPlanReject(tls, DirectPlanRejectSub::MissingPlan);
        return false;
    }
    const u64 binder = ctx + CtxBinder;
    const bool is_indirect = (method == DrawIndirect || method == DrawIndexedIndirect);
    const u64 ind_addr = is_indirect ? Read<u64>(args_buf + 0x20u) : 0;
    const u32 ind_loc = is_indirect ? DirectIndirectBaseVtxLoc(Read<u32>(binder)) : 0;

    DirectDrawState ds{};
    u64 managed_index = 0;
    u64 managed_index_offset = 0;
    ReadDirectDrawStateFromGuest(state, method, count, instances, first_index, base_vertex,
                                 ind_addr, data_offset, ind_loc, ds, managed_index,
                                 managed_index_offset);
    // Reject RectList so ExpandRects cannot read the shared overwritten gpu_direct_vb_table.
    if (BbRenderBoundaryCore::DirectExpectedPrimitive(ds.topology) ==
        static_cast<u32>(AmdGpu::PrimitiveType::RectList)) {
        return false;
    }
    // Reject RT/DT changes (including target view pointers/slices) and command-buffer resets so
    // OM::apply always runs.
    u64 rt_ptrs[8];
    std::memcpy(rt_ptrs, reinterpret_cast<const void*>(state + RenderTargets), sizeof(rt_ptrs));
    const u64 dt_ptr = Read<u64>(state + DepthTarget);
    const u64 cmdbuf_chk = ctx + CtxCmdbuf;
    const u64 cur_cmd_begin = Read<u64>(cmdbuf_chk + CommandBegin);
    const u64 cur_cmd_ptr = Read<u64>(cmdbuf_chk + CommandPointer);
    const DirectRtDtRejectSub rt_dt_why =
        tls.shadow.ClassifyDirectRtDt(ctx, ds, cur_cmd_begin, cur_cmd_ptr, rt_ptrs, dt_ptr);
    u32 force_rtdt_dirty = 0u;
    bool rtdt_cache_hit = false;
    if (rt_dt_why == DirectRtDtRejectSub::Match) {
        ds.rt_dt_key = tls.shadow.rt_dt_key;
    } else if (!direct_rtdt_enabled || rt_dt_why == DirectRtDtRejectSub::NotSynced ||
               rt_dt_why == DirectRtDtRejectSub::CmdbufReset) {
        CountDirectRtDtReject(tls, rt_dt_why);
        return false;
    } else {
        DirectRtDtSnapshot rts{};
        ReadDirectRtDtSnapshotFromGuest(state, rts);
        const bool pending_resolve = HasPendingOmResolve(
            ctx, tls.shadow.rt_ptr, tls.shadow.dt_ptr, rt_ptrs, dt_ptr);
        const u64 rtdt_key = BbRenderBoundaryCore::HashDirectRtDt(rts);
        const bool cache_hit = !pending_resolve && direct_rt_dt_cache.Has(rtdt_key);
        if (!tls.shadow.CanUseDirectRtDtCache(rt_dt_why, direct_rtdt_enabled, cache_hit,
                                              pending_resolve, rts.aa_samples)) {
            if (track_stats) {
                if (pending_resolve) {
                    ++tls.stats.rtdt_reject_fc;
                } else if (!cache_hit) {
                    ++tls.stats.rtdt_cache_miss;
                }
            }
            CountDirectRtDtReject(tls, rt_dt_why);
            return false;
        }
        ds.rt_dt_key = rtdt_key;
        rtdt_cache_hit = true;
        force_rtdt_dirty = (rt_dt_why == DirectRtDtRejectSub::CmdbufReset)
                               ? All
                               : BbRenderBoundaryCore::DirectDirty::RtDt;
        if (track_stats) {
            ++tls.stats.rtdt_cache_hit;
            if (rt_dt_why == DirectRtDtRejectSub::CmdbufReset) {
                ++tls.stats.rtdt_rollover_hit;
            }
        }
    }

    ComputeDirectStateKeys(state, vs_code, ps_code,
                           ds.prog_key, ds.rast_key, ds.blend_key, ds.ds_key);
    const DirectProgVbMap* vb_map = direct_vb_map_cache.FindPtr(ds.prog_key);
    if (!direct_prog_cache.Has(ds.prog_key) || !vb_map) {
        CountDirectReject(tls, DirectRejectReason::VsPsCache);
        return false;
    }
    if (vb_map->vs_has_emb_cb || vb_map->ps_has_emb_cb) {
        CountDirectReject(tls, DirectRejectReason::EmbeddedCb);
        return false;
    }
    if (!direct_rast_cache.Has(ds.rast_key)) {
        CountDirectReject(tls, DirectRejectReason::RastCache);
        return false;
    }
    if (!direct_blend_cache.Has(ds.blend_key)) {
        CountDirectReject(tls, DirectRejectReason::BlendCache);
        return false;
    }
    if (!direct_ds_cache.Has(ds.ds_key)) {
        CountDirectReject(tls, DirectRejectReason::DsCache);
        return false;
    }

    SyncCaptureTable(tls);
    if (!tls.capture_table) {
        CountDirectPlanReject(tls, DirectPlanRejectSub::MissingPlan);
        return false;
    }
    const CompiledPlan* vs_cp = tls.capture_table->Find(vs_code);
    const CompiledPlan* ps_cp = ps_code ? tls.capture_table->Find(ps_code) : nullptr;
    if (!vs_cp || (ps_code && !ps_cp)) {
        CountDirectPlanReject(tls, DirectPlanRejectSub::MissingPlan);
        return false;
    }
    if (!vs_cp->safe_for_direct || (ps_cp && !ps_cp->safe_for_direct)) {
        CountDirectPlanReject(tls, DirectPlanRejectSub::UnsafeDirect);
        return false;
    }
    if (ps_code ? !BbRenderBoundaryCore::CanPackTwoStages(*vs_cp, *ps_cp) : !vs_cp->fits_compact) {
        CountDirectPlanReject(tls, DirectPlanRejectSub::PackOverflow);
        return false;
    }

    const u32 active_vb_mask = vb_map->direct_mask | vb_map->table_mask;
    u64 vb_ptr[32];
    u64 vb_addr[32];
    u32 vb_size[32];
    u32 vb_stride[32];
    u32 vb_offset[32];
    ReadVertexBuffersFromStateMasked(ctx, state, active_vb_mask, vb_ptr, vb_addr, vb_size,
                                     vb_stride, vb_offset);
    // Reject unresolved managed vertex buffers BEFORE checking dirty state so a relocated buffer
    // at the same CgBuffer pointer can never reuse a stale V#.
    u32 check_vb_mask = active_vb_mask;
    while (check_vb_mask) {
        const u32 slot = u32(__builtin_ctz(check_vb_mask));
        check_vb_mask &= check_vb_mask - 1u;
        if (vb_addr[slot] == UINT64_MAX) {
            CountDirectReject(tls, DirectRejectReason::ManagedVb);
            return false;
        }
    }
    u32 dirty = tls.shadow.ComputeDirty(ds) | force_rtdt_dirty;
    if (direct_force_full_sync.exchange(false, std::memory_order_acq_rel)) {
        dirty = All;
    }
    ReadOmClearValues(ctx, ds.depth_clear, ds.stencil_clear);
    std::uint32_t new_dc_bits = 0, old_dc_bits = 0;
    std::memcpy(&new_dc_bits, &ds.depth_clear, sizeof(new_dc_bits));
    std::memcpy(&old_dc_bits, &tls.shadow.depth_clear, sizeof(old_dc_bits));
    if (rtdt_cache_hit || (dirty & BbRenderBoundaryCore::DirectDirty::RtDt) != 0u ||
        new_dc_bits != old_dc_bits || ds.stencil_clear != tls.shadow.stencil_clear) {
        ds.flags |= DirectDrawFlagHasClear;
    }
    const bool vb_changed = !tls.shadow.MatchesVertexBuffersMasked(
        active_vb_mask, vb_ptr, vb_addr, vb_size, vb_stride, vb_offset);
    if (vb_changed) {
        dirty |= BbRenderBoundaryCore::DirectDirty::Vb;
    }
    if (dirty & (BbRenderBoundaryCore::DirectDirty::Prog | BbRenderBoundaryCore::DirectDirty::Vb)) {
        bool managed_vb = false;
        if (!BuildDirectVbData(state, *vb_map, vb_addr, vb_size, ds, managed_vb)) {
            CountDirectReject(tls, managed_vb ? DirectRejectReason::ManagedVb
                                              : DirectRejectReason::Vb);
            return false;
        }
    }

    const u64 cur_next = direct_next_number.load(std::memory_order_relaxed);
    const u64 cur_consumed = direct_gpu_consumed_key.load(std::memory_order_acquire);
    if (!HasDirectRingHeadroom(cur_next, cur_consumed, DirectDrawSlots, DirectDrawMinFree)) {
        CountDirectReject(tls, DirectRejectReason::RingFull);
        return false;
    }

    // Capture compact flat resource snapshot into ds.flat
    u8 val_cursor = 0;
    u8 cb_cursor = 0;
    ds.flat.flags = ps_cp ? (CompactFlagBypassedVs | CompactFlagBypassedPs) : CompactFlagBypassedVs;
    ds.flat.spec_sig[0] = 0;
    ds.flat.spec_sig[1] = 0;
    CaptureCompactStage(vs_stage, 0, *vs_cp, ds.flat, val_cursor, cb_cursor, tls.pending);
    if (ps_cp) {
        CaptureCompactStage(ps_stage, 1, *ps_cp, ds.flat, val_cursor, cb_cursor, tls.pending);
    } else {
        ds.flat.plan_id[1] = 0;
        ds.flat.tex_count[1] = 0;
        ds.flat.samp_count[1] = 0;
        ds.flat.cb_count[1] = 0;
        ds.flat.tex_base[1] = val_cursor;
        ds.flat.samp_base[1] = val_cursor;
        ds.flat.cb_base[1] = val_cursor;
        ds.flat.cb_size_base[1] = cb_cursor;
    }
    ds.flat.values_total = val_cursor;
    ds.flat.cb_size_total = cb_cursor;
    const u64 manager = ctx + ContextBufferManager;
    for (u32 i = 0; i < cb_cursor; ++i) {
        const u64 cb = tls.pending.compact_cb_ptrs[i];
        ds.flat.values[tls.pending.compact_cb_pos[i]] =
            cb ? BbRenderBoundaryCore::LookupConstantBufferAddress(manager, cb + ConstantBufferHandle)
               : 0;
    }
    StageNotReadyReason vs_ready_why = StageNotReadyReason::Ready;
    if (!BbRenderBoundaryCore::CompactStageReady(*vs_cp, ds.flat, 0,
                                                 track_stats ? &vs_ready_why : nullptr)) {
        if (track_stats) {
            ++tls.stats.vs_not_ready[static_cast<std::size_t>(vs_ready_why)];
        }
        CountDirectPlanReject(tls, DirectPlanRejectSub::NotReady);
        return false;
    }
    if (ps_cp) {
        StageNotReadyReason ps_ready_why = StageNotReadyReason::Ready;
        if (!BbRenderBoundaryCore::CompactStageReady(*ps_cp, ds.flat, 1,
                                                     track_stats ? &ps_ready_why : nullptr)) {
            if (track_stats) {
                ++tls.stats.ps_not_ready[static_cast<std::size_t>(ps_ready_why)];
            }
            CountDirectPlanReject(tls, DirectPlanRejectSub::NotReady);
            return false;
        }
    }
    const u64 vs_sig = ComputeStageSpecSig(state, *vs_cp, ds.flat, 0, ps_cp, 0);
    if (!vs_sig || !vs_cp->HasKnownSig(vs_sig)) {
        CountDirectReject(tls, DirectRejectReason::UnseenSig);
        return false;
    }
    u64 ps_sig = 0;
    if (ps_cp) {
        const u64 paired_vs_sig = vs_cp->capture_id ^ 0x5653494400000000ull;
        ps_sig = ComputeStageSpecSig(state, *ps_cp, ds.flat, 1, nullptr, paired_vs_sig);
        if (!ps_sig || !ps_cp->HasKnownSig(ps_sig)) {
            CountDirectReject(tls, DirectRejectReason::UnseenSig);
            return false;
        }
    }
    ds.flat.spec_sig[0] = vs_sig;
    ds.flat.spec_sig[1] = ps_sig;
    if (managed_index) {
        const u64 resolved = geom_inline_ok
                                 ? BbRenderBoundaryCore::LookupGeometryBufferAddress(
                                       ctx + ContextGeometryManager, managed_index + BufferHandle)
                                 : BbGuest::CallAbi<u64>(image_base + GeometryManagerAddressOf,
                                                         ctx + ContextGeometryManager,
                                                         managed_index + BufferHandle);
        if (!resolved) {
            CountDirectReject(tls, DirectRejectReason::ManagedIdx);
            return false;
        }
        ds.index_base = resolved + managed_index_offset;
        // ReadDirectDrawStateFromGuest left ds.index_base == 0 before ComputeDirty ran, so after a
        // non-indexed direct draw (which stores shadow.index_base = 0 without writing the GPU
        // register) ComputeDirty compared 0 == 0 and kept Index clean.
        if (ds.index_base != tls.shadow.index_base || tls.shadow.index_base == 0) {
            dirty |= BbRenderBoundaryCore::DirectDirty::Index;
        }
    }
    // Check cmdbuf space before running barrier check; re-check after barrier.
    const u64 cmdbuf = ctx + CtxCmdbuf;
    if (Read<u64>(cmdbuf + CommandEnd) < Read<u64>(cmdbuf + CommandPointer) + 12u) {
        CountDirectReject(tls, DirectRejectReason::NoCmdRoom);
        return false;
    }
    if (Read<u8>(ctx + CtxBarrier + 0x24u) == 0) {
        BbGuest::CallAbi<void>(image_base + BarrierFlush, ctx + CtxBarrier, cmdbuf);
    }
    u32* at = reinterpret_cast<u32*>(Read<u64>(cmdbuf + CommandPointer));
    const u64 end = Read<u64>(cmdbuf + CommandEnd);
    if (end < reinterpret_cast<u64>(at + 3)) {
        CountDirectReject(tls, DirectRejectReason::NoCmdRoom);
        return false;
    }
    const u64 key = BbRenderBoundaryCore::AllocateKey(direct_next_number, tls.key_range);
    ds.key = key;
    ds.flat.key = key;
    ds.flags |= DirectDrawFlagHasCompact;
    ds.dirty = dirty;
    if (!direct_draw_ring.Publish(ds)) {
        CountDirectReject(tls, DirectRejectReason::RingFull);
        return false;
    }
    const u32 pred = Read<u32>(cmdbuf + CmdbufFlags) & 1u;
    at[0] = NopTwoDwords | pred;
    at[1] = TagDirectDraw;
    at[2] = u32(key);
    WriteU64(cmdbuf + CommandPointer, reinterpret_cast<u64>(at + 3));
    tls.shadow.Commit(ds, ds.dirty);
    if (rtdt_cache_hit) {
        tls.shadow.NoteTargets(rt_ptrs, dt_ptr);
        tls.shadow.rt_dt_key = ds.rt_dt_key;
    }
    if (vb_changed) {
        tls.shadow.SaveVertexBuffersMasked(active_vb_mask, vb_ptr, vb_addr, vb_size, vb_stride,
                                           vb_offset);
    }
    tls.shadow.MarkContextDirty(ctx, ds.dirty);

    if (Read<u32>(binder + 0xb368u) != 0 || Read<u32>(binder + 0x08u) != 0xffu ||
        Read<u64>(binder + 0x10u) != 0) {
        BbGuest::CallAbi<void>(image_base + BinderAfterDraw, binder, ctx);
    }
    WriteU64(cmdbuf + CtxFlushPtr, Read<u64>(cmdbuf + CommandPointer));
    if (Read<u64>(cmdbuf + CtxRollover) != 0) {
        BbGuest::CallAbi<void>(image_base + GnmCtxFlush, cmdbuf);
    }
    tls.shadow.NoteCmdbuf(Read<u64>(cmdbuf + CommandBegin), Read<u64>(cmdbuf + CommandPointer));
    ++tls.stats.guest_draws;
    if ((++tls.stats.tick & 511u) == 0) {
        FlushTlDirectStats(tls);
    }
    return true;
}

inline void RunDirectDrawFallback(DirectTls& tls, u64 ctx, u64 state, Method method, u32 count,
                                  u32 instances, u32 first_index, u32 base_vertex, u64 args_buf,
                                  u32 data_offset) {
    const u64 cmdbuf = ctx + CtxCmdbuf;
    const u64 binder = ctx + CtxBinder;
    const bool is_indexed = (method == DrawIndexed || method == DrawIndexedInstanced ||
                             method == DrawIndexedIndirect);
    const bool is_indirect = (method == DrawIndirect || method == DrawIndexedIndirect);
    const bool is_instanced = (method == DrawInstanced || method == DrawIndexedInstanced);

    InvalidateGuestCachesIfNeeded(ctx, state, tls.shadow);
    PrepareFallbackPendingCompact(ctx, state, method);

    BbGuest::CallAbi<void>(image_base + OutputMergerApply, ctx + CtxOmState, ctx, state);
    BbGuest::CallAbi<void>(image_base + InputAssemblyApply, ctx + CtxIaState, ctx, state,
                           is_indexed ? 1u : 0u);
    BbGuest::CallAbi<void>(image_base + RasterizerApply, ctx + CtxRastState, ctx, state);
    BbGuest::CallAbi<void>(image_base + GnmCtxFlush, cmdbuf);
    BbGuest::CallAbi<void>(image_base + BinderBeforeDraw, binder, ctx, state);

    tls.in_fallback = true;
    if (is_indirect) {
        BbGuest::CallAbi<void>(image_base + GnmSetBaseIndirectArgs, cmdbuf,
                               Read<u64>(args_buf + 0x20u));
        const u32 base_vtx_loc = DirectIndirectBaseVtxLoc(Read<u32>(binder));
        const u64 draw_fn = image_base + (is_indexed ? GnmDrawIndexIndirect : GnmDrawIndirect);
        BbGuest::CallAbi<void>(draw_fn, cmdbuf, data_offset, base_vtx_loc, 0u, 0u);
    } else {
        BbGuest::CallAbi<void>(image_base + GnmSetIndexOffset, cmdbuf, base_vertex);
        BbGuest::CallAbi<void>(image_base + GnmSetNumInstances, cmdbuf,
                               is_instanced ? instances : 1u);
        if (is_indexed) {
            BbGuest::CallAbi<void>(image_base + GnmDrawIndexOffset, cmdbuf, first_index, count);
        } else {
            BbGuest::CallAbi<void>(image_base + GnmDrawIndexAuto, cmdbuf, count);
        }
    }
    tls.in_fallback = false;
    RestoreBypassDirty(tls.pending);

    BbGuest::CallAbi<void>(image_base + BinderAfterDraw, binder, ctx);
    BbGuest::CallAbi<void>(image_base + GnmCtxFlush, cmdbuf);

    if (HasTessOrGs(state) || Read<u64>(state + StateMultiVpPtr) != 0) {
        tls.shadow.OnModeSwitch();
    } else {
        DirectDrawState ds{};
        u64 managed_index = 0, managed_index_offset = 0;
        const u64 ind_addr = is_indirect ? Read<u64>(args_buf + 0x20u) : 0;
        const u32 ind_loc = is_indirect ? DirectIndirectBaseVtxLoc(Read<u32>(binder)) : 0;
        ReadDirectDrawStateFromGuest(state, method, count, instances, first_index, base_vertex,
                                     ind_addr, data_offset, ind_loc, ds, managed_index,
                                     managed_index_offset);
        if (ds.vs_code) {
            ComputeDirectStateKeys(state, ds.vs_code, ds.ps_code,
                                   ds.prog_key, ds.rast_key, ds.blend_key, ds.ds_key);
            if (!direct_vb_map_cache.Has(ds.prog_key)) {
                const u64 vs_shader = Read<u64>(state + Stages + Vertex * StageSize + StageShader);
                const u64 ps_shader = Read<u64>(state + Stages + Pixel * StageSize + StageShader);
                DirectProgVbMap vb_map{};
                CaptureDirectProgVbMap(binder, vs_shader, ps_shader, ds.input_layout, vb_map);
                if (Read<u64>(binder + BinderInputLayout) == ds.input_layout &&
                    Read<u64>(binder + BinderVsShader) == vs_shader) {
                    std::scoped_lock lock{direct_vb_map_mutex};
                    direct_vb_map_cache.Store(ds.prog_key, vb_map);
                }
            }
        }
        // Always mark Index dirty after a fallback draw: the shadow stores index_base with
        // first_index * elem_size added while the fallback GPU register holds only the buffer base.
        ReadOmClearValues(ctx, ds.depth_clear, ds.stencil_clear);
        ds.flags |= DirectDrawFlagHasClear;
        tls.shadow.Commit(ds, All & ~BbRenderBoundaryCore::DirectDirty::Index);
        tls.shadow.MarkDirty(BbRenderBoundaryCore::DirectDirty::Index);
        tls.shadow.context = ctx;
        tls.shadow.ClearContextDirty(ctx);
        tls.shadow.NoteCmdbuf(Read<u64>(cmdbuf + CommandBegin),
                              Read<u64>(cmdbuf + CommandPointer));
        u64 fb_rt_ptrs[8];
        std::memcpy(fb_rt_ptrs, reinterpret_cast<const void*>(state + RenderTargets),
                    sizeof(fb_rt_ptrs));
        const u64 fb_dt_ptr = Read<u64>(state + DepthTarget);
        tls.shadow.NoteTargets(fb_rt_ptrs, fb_dt_ptr);
        if (direct_rtdt_enabled) {
            DirectRtDtSnapshot rts{};
            ReadDirectRtDtSnapshotFromGuest(state, rts);
            const u64 rtdt_key = BbRenderBoundaryCore::HashDirectRtDt(rts);
            tls.shadow.rt_dt_key = rtdt_key;
            tls.shadow.aa_samples = rts.aa_samples;
            if (!direct_rt_dt_cache.Has(rtdt_key)) {
                std::scoped_lock lock{direct_vb_map_mutex};
                direct_rt_dt_cache.Store(rtdt_key, rts);
            }
        }
        u64 vb_ptr[32];
        u64 vb_addr[32];
        u32 vb_size[32];
        u32 vb_stride[32];
        u32 vb_offset[32];
        ReadVertexBuffersFromState(ctx, state, vb_ptr, vb_addr, vb_size, vb_stride, vb_offset);
        tls.shadow.SaveVertexBuffers(vb_ptr, vb_addr, vb_size, vb_stride, vb_offset);
        tls.shadow.synced_from_fallback = true;
    }
    ++tls.stats.fallback_draws;
    if ((++tls.stats.tick & 511u) == 0) {
        FlushTlDirectStats(tls);
    }
}

inline void HandleDirectDrawMethod(u64 ctx, u64 state, Method method, u32 count, u32 instances,
                                   u32 first_index, u32 base_vertex, u64 args_buf,
                                   u32 data_offset) {
    DirectTls& tls = tl_direct;
    if (direct_mode && TryEmitDirectDraw(tls, ctx, state, method, count, instances, first_index,
                                         base_vertex, args_buf, data_offset)) {
        return;
    }
    RunDirectDrawFallback(tls, ctx, state, method, count, instances, first_index, base_vertex,
                          args_buf, data_offset);
}

void __attribute__((sysv_abi)) NativeDraw(u64 ctx, u64 state, u32 count, u32 base_vertex) {
    HandleDirectDrawMethod(ctx, state, Draw, count, 1u, 0u, base_vertex, 0u, 0u);
}
void NativeDrawRc(BbCpu* cpu) {
    BbGuestRegs* r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    const u64 ret = PopRetRc(r);
    NativeDraw(r->r[7], r->r[6], u32(r->r[2]), u32(r->r[1]));
    r->rip = ret;
}

void __attribute__((sysv_abi)) NativeDrawIndexed(u64 ctx, u64 state, u32 count, u32 first_index,
                                                  u32 base_vertex) {
    HandleDirectDrawMethod(ctx, state, DrawIndexed, count, 1u, first_index, base_vertex, 0u, 0u);
}
void NativeDrawIndexedRc(BbCpu* cpu) {
    BbGuestRegs* r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    const u64 ret = PopRetRc(r);
    NativeDrawIndexed(r->r[7], r->r[6], u32(r->r[2]), u32(r->r[1]), u32(r->r[8]));
    r->rip = ret;
}

void __attribute__((sysv_abi)) NativeDrawInstanced(u64 ctx, u64 state, u32 count, u32 instances,
                                                    u32 base_vertex) {
    HandleDirectDrawMethod(ctx, state, DrawInstanced, count, instances, 0u, base_vertex, 0u, 0u);
}
void NativeDrawInstancedRc(BbCpu* cpu) {
    BbGuestRegs* r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    const u64 ret = PopRetRc(r);
    NativeDrawInstanced(r->r[7], r->r[6], u32(r->r[2]), u32(r->r[1]), u32(r->r[8]));
    r->rip = ret;
}

void __attribute__((sysv_abi)) NativeDrawIndexedInstanced(u64 ctx, u64 state, u32 count,
                                                         u32 instances, u32 first_index,
                                                         u32 base_vertex) {
    HandleDirectDrawMethod(ctx, state, DrawIndexedInstanced, count, instances, first_index,
                           base_vertex, 0u, 0u);
}
void NativeDrawIndexedInstancedRc(BbCpu* cpu) {
    BbGuestRegs* r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    const u64 ret = PopRetRc(r);
    NativeDrawIndexedInstanced(r->r[7], r->r[6], u32(r->r[2]), u32(r->r[1]), u32(r->r[8]),
                               u32(r->r[9]));
    r->rip = ret;
}

void __attribute__((sysv_abi)) NativeDrawIndirect(u64 ctx, u64 state, u64 args_buf,
                                                   u32 data_offset) {
    HandleDirectDrawMethod(ctx, state, DrawIndirect, 0u, 1u, 0u, 0u, args_buf, data_offset);
}
void NativeDrawIndirectRc(BbCpu* cpu) {
    BbGuestRegs* r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    const u64 ret = PopRetRc(r);
    NativeDrawIndirect(r->r[7], r->r[6], r->r[2], u32(r->r[1]));
    r->rip = ret;
}

void __attribute__((sysv_abi)) NativeDrawIndexedIndirect(u64 ctx, u64 state, u64 args_buf,
                                                          u32 data_offset) {
    HandleDirectDrawMethod(ctx, state, DrawIndexedIndirect, 0u, 1u, 0u, 0u, args_buf, data_offset);
}
void NativeDrawIndexedIndirectRc(BbCpu* cpu) {
    BbGuestRegs* r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    const u64 ret = PopRetRc(r);
    NativeDrawIndexedIndirect(r->r[7], r->r[6], r->r[2], u32(r->r[1]));
    r->rip = ret;
}

    // ---- Direct Compute Dispatches (Phase A, gated by BB_DIRECT_COMPUTE=1) ----
    inline u64 ComputeCsSpecSigFromGuest(const CompiledPlan& plan, const CompactFlatSnapshot& snap) {
        u64 tex_bits[MaxCompactValues] = {};
        u64 samp_bits[MaxCompactValues] = {};
        u64 wb_bits[BbRenderBoundaryCore::MaxFlatWritable] = {};
        const u32 tex_base = snap.tex_base[0];
        for (u32 i = 0; i < plan.cap_tex_count; ++i) {
            const u64 obj = snap.values[tex_base + i];
            if (!obj) {
                return 0;
            }
            if (i < 64u && (plan.cap_tex_srv_buf_mask & (1ull << i))) {
                u32 vsharp[4] = {};
                std::memcpy(vsharp, reinterpret_cast<const void*>(obj + TextureSharp),
                            sizeof(vsharp));
                const u64 size = u64(vsharp[2]) * u64((vsharp[1] >> 16) & 0x3fffu);
                if (size >= (64ull << 20)) {
                    return 0;
                }
                tex_bits[i] = u64(vsharp[1] & 0x3fff0000u) | (u64(vsharp[3]) << 32);
            } else {
                tex_bits[i] = ReadTexSpecBits(obj);
            }
        }
        const u32 samp_base = snap.samp_base[0];
        for (u32 i = 0; i < plan.cap_samp_count; ++i) {
            const u64 obj = snap.values[samp_base + i];
            if (!obj) {
                return 0;
            }
            samp_bits[i] = ReadSampSpecBits(obj);
        }
        const u32 wb_base = snap.tex_base[1];
        for (u32 i = 0; i < plan.cap_wb_count; ++i) {
            const u64 obj = snap.values[wb_base + i];
            if (!obj) {
                return 0;
            }
            u32 vsharp[4] = {};
            std::memcpy(vsharp, reinterpret_cast<const void*>(obj + WritableSharp), sizeof(vsharp));
            const u64 size = u64(vsharp[2]) * u64((vsharp[1] >> 16) & 0x3fffu);
            if (size >= (64ull << 20)) {
                return 0;
            }
            wb_bits[i] = u64(vsharp[1] & 0x3fff0000u) | (u64(vsharp[3]) << 32);
        }
        return BbRenderBoundaryCore::ComputeDirectCsSpecSig(plan, snap, tex_bits, samp_bits,
                                                            wb_bits);
    }

    u64 ComputeCsSpecSigFromRecord(const CompiledPlan& plan, const Record& rec) {
        if (!plan.capture_id) {
            return 0;
        }
        CompactFlatSnapshot fake{};
        fake.flags = CompactFlagCompute;
        u64 tex_bits[MaxCompactValues] = {};
        u64 samp_bits[MaxCompactValues] = {};
        u64 wb_bits[BbRenderBoundaryCore::MaxFlatWritable] = {};
        u8 cur = 0;
        fake.tex_base[0] = cur;
        for (u32 i = 0; i < plan.cap_tex_count; ++i) {
            const u8 slot = plan.cap_tex_slots[i];
            const u64 obj = slot < StageTextureSlots ? rec.stage[0].texture[slot]
                                                     : rec.stage[0].writable[slot - StageTextureSlots];
            if (!obj) {
                return 0;
            }
            fake.values[cur++] = obj;
            if (i < 64u && (plan.cap_tex_srv_buf_mask & (1ull << i))) {
                u32 vsharp[4] = {};
                std::memcpy(vsharp, reinterpret_cast<const void*>(obj + TextureSharp),
                            sizeof(vsharp));
                const u64 size = u64(vsharp[2]) * u64((vsharp[1] >> 16) & 0x3fffu);
                if (size >= (64ull << 20)) {
                    return 0;
                }
                tex_bits[i] = u64(vsharp[1] & 0x3fff0000u) | (u64(vsharp[3]) << 32);
            } else {
                tex_bits[i] = ReadTexSpecBits(obj);
            }
        }
        fake.samp_base[0] = cur;
        for (u32 i = 0; i < plan.cap_samp_count; ++i) {
            const u8 slot = plan.cap_samp_slots[i];
            const u64 obj = rec.stage[0].sampler[slot];
            if (!obj) {
                return 0;
            }
            fake.values[cur++] = obj;
            samp_bits[i] = ReadSampSpecBits(obj);
        }
        fake.cb_size_base[0] = 0;
        for (u32 i = 0; i < plan.cap_cb_count; ++i) {
            const u8 slot = plan.cap_cb_slots[i];
            fake.cb_sizes[i] = rec.stage[0].constant_buffer_size[slot];
            if (fake.cb_sizes[i] >= (64u << 20)) {
                return 0;
            }
        }
        fake.tex_base[1] = cur;
        for (u32 i = 0; i < plan.cap_wb_count; ++i) {
            const u8 slot = plan.cap_wb_slots[i];
            const u64 obj = rec.stage[0].writable[slot];
            if (!obj) {
                return 0;
            }
            fake.values[cur++] = obj;
            u32 vsharp[4] = {};
            std::memcpy(vsharp, reinterpret_cast<const void*>(obj + WritableSharp), sizeof(vsharp));
            const u64 size = u64(vsharp[2]) * u64((vsharp[1] >> 16) & 0x3fffu);
            if (size >= (64ull << 20)) {
                return 0;
            }
            wb_bits[i] = u64(vsharp[1] & 0x3fff0000u) | (u64(vsharp[3]) << 32);
        }
        return BbRenderBoundaryCore::ComputeDirectCsSpecSig(plan, fake, tex_bits, samp_bits,
                                                            wb_bits);
    }

    inline u64 ComputeCsProgKey(u64 cs_code) {
        if (!cs_code) {
            return 0;
        }
        u64 sig_words[4] = {};
        std::memcpy(sig_words, reinterpret_cast<const void*>(cs_code), sizeof(sig_words));
        const u64 words[5] = {cs_code, sig_words[0], sig_words[1], sig_words[2], sig_words[3]};
        return HashStateBytes(words, sizeof(words), 0x4353505200000000ull);
    }

    inline bool CaptureCompactComputeStage(u64 state, u64 ctx, const CompiledPlan& plan,
                                           CompactFlatSnapshot& snap) {
        if (!plan.fits_compact) {
            return false;
        }
        const u64 stage = state + ComputeStage;
        u8 val_cursor = 0;
        u8 cb_cursor = 0;
        snap.flags = CompactFlagCompute;
        snap.plan_id[0] = plan.capture_id;
        snap.plan_id[1] = 0;
        snap.tex_base[0] = val_cursor;
        snap.tex_count[0] = plan.cap_tex_count;
        for (u32 i = 0; i < plan.cap_tex_count; ++i) {
            const u8 slot = plan.cap_tex_slots[i];
            const u64 obj = slot < StageTextureSlots
                                ? Read<u64>(stage + StageTextures + 8u * u64(slot))
                                : Read<u64>(state + ComputeWritable +
                                            8u * u64(slot - StageTextureSlots));
            snap.values[val_cursor++] = obj;
        }
        snap.samp_base[0] = val_cursor;
        snap.samp_count[0] = plan.cap_samp_count;
        for (u32 i = 0; i < plan.cap_samp_count; ++i) {
            snap.values[val_cursor++] =
                Read<u64>(stage + StageSamplers + 8u * u64(plan.cap_samp_slots[i]));
        }
        snap.cb_base[0] = val_cursor;
        snap.cb_size_base[0] = cb_cursor;
        snap.cb_count[0] = plan.cap_cb_count;
        const u64 manager = ctx + ContextBufferManager;
        for (u32 i = 0; i < plan.cap_cb_count; ++i) {
            const u64 cb =
                Read<u64>(stage + StageConstantBuffers + 8u * u64(plan.cap_cb_slots[i]));
            snap.cb_sizes[cb_cursor++] = cb ? Read<u32>(cb + ConstantBufferSize) : 0u;
            snap.values[val_cursor++] =
                cb ? BbRenderBoundaryCore::LookupConstantBufferAddress(manager,
                                                                       cb + ConstantBufferHandle)
                   : 0u;
        }
        snap.tex_base[1] = val_cursor;
        snap.tex_count[1] = plan.cap_wb_count;
        snap.samp_base[1] = 0;
        snap.samp_count[1] = 0;
        snap.cb_base[1] = 0;
        snap.cb_size_base[1] = 0;
        for (u32 i = 0; i < plan.cap_wb_count; ++i) {
            snap.values[val_cursor++] =
                Read<u64>(state + ComputeWritable + 8u * u64(plan.cap_wb_slots[i]));
        }
        snap.values_total = val_cursor;
        snap.cb_size_total = cb_cursor;
        return val_cursor <= MaxCompactValues && cb_cursor <= MaxCompactCbSizes;
    }

    inline bool TryDirectDispatch(DirectTls& tls, u64 ctx, u64 state, bool is_indirect, u32 dim_x,
                                  u32 dim_y, u32 dim_z, u64 args_buf, u32 data_offset) {
        if (!direct_cs_enabled || !direct_dispatch_slots ||
            direct_force_full_sync.load(std::memory_order_acquire)) {
            return false;
        }
        auto reject_cs = [](DirectCsReject r) {
            direct_mode_tally.cs_reject[static_cast<std::size_t>(r)].fetch_add(
                1, std::memory_order_relaxed);
            return false;
        };
        const u64 cmdbuf = ctx + CtxCmdbuf;
        const u64 stage = state + ComputeStage;
        const u64 shader = Read<u64>(stage + StageShader);
        const u64 cs_code = shader ? Read<u64>(shader + ShaderCode) : 0;
        if (!cs_code) {
            return reject_cs(DirectCsReject::NoCode);
        }
        SyncCaptureTable();
        const CompiledPlan* cs_cp =
            tls.capture_table ? tls.capture_table->Find(cs_code) : nullptr;
        if (!cs_cp) {
            return reject_cs(DirectCsReject::NoPlan);
        }
        // Require safe_to_bypass (implies has_walker) so register-only compute shaders never
        // risk reading stale cs_program->user_data[0..15] on direct dispatch.
        if (!cs_cp->safe_to_bypass || !cs_cp->safe_for_direct) {
            return reject_cs(DirectCsReject::UnsafePlan);
        }
        const u64 cs_prog_key = ComputeCsProgKey(cs_code);
        if (!cs_prog_key || !direct_cs_prog_cache.Has(cs_prog_key)) {
            return reject_cs(DirectCsReject::NoProgCache);
        }
        DirectDispatchState dd{};
        dd.cs_code = cs_code;
        dd.cs_prog_key = cs_prog_key;
        if (is_indirect) {
            if (!args_buf) {
                return reject_cs(DirectCsReject::IndirectNoArgs);
            }
            dd.flags |= DirectDispatchFlagIndirect;
            dd.indirect_args_addr = Read<u64>(args_buf + 0x20u);
            dd.indirect_offset = data_offset;
        } else {
            dd.dim_x = dim_x;
            dd.dim_y = dim_y;
            dd.dim_z = dim_z;
        }
        if (!CaptureCompactComputeStage(state, ctx, *cs_cp, dd.flat)) {
            return reject_cs(DirectCsReject::PackFail);
        }
        if (!BbRenderBoundaryCore::CompactStageReady(*cs_cp, dd.flat, 0, nullptr)) {
            return reject_cs(DirectCsReject::NotReady);
        }
        const u64 cs_sig = ComputeCsSpecSigFromGuest(*cs_cp, dd.flat);
        if (!cs_sig || !cs_cp->HasKnownSig(cs_sig)) {
            return reject_cs(DirectCsReject::UnseenSig);
        }
        dd.flat.spec_sig[0] = cs_sig;
        dd.flags |= DirectDispatchFlagHasCompact;

        // Check headroom, cmdbuf room, and barrier room strictly BEFORE allocating a ring key.
        const u64 cur_next = direct_disp_next_number.load(std::memory_order_relaxed);
        const u64 consumed = direct_disp_gpu_consumed_key.load(std::memory_order_acquire);
        const u64 room_before =
            Read<u64>(cmdbuf + CommandEnd) >= Read<u64>(cmdbuf + CommandPointer)
                ? Read<u64>(cmdbuf + CommandEnd) - Read<u64>(cmdbuf + CommandPointer)
                : 0u;
        if (!BbRenderBoundaryCore::CanAllocateDirectDispatchKey(cur_next, consumed, room_before,
                                                                room_before)) {
            return reject_cs(
                !BbRenderBoundaryCore::HasRingHeadroom(cur_next, consumed)
                    ? DirectCsReject::RingFull
                    : DirectCsReject::NoCmdRoom);
        }
        if (Read<u8>(ctx + CtxBarrier + 0x24u) == 0) {
            BbGuest::CallAbi<void>(image_base + BarrierFlush, ctx + CtxBarrier, cmdbuf);
        }
        u32* at = reinterpret_cast<u32*>(Read<u64>(cmdbuf + CommandPointer));
        const u64 end = Read<u64>(cmdbuf + CommandEnd);
        const u64 room_after = end >= reinterpret_cast<u64>(at) ? end - reinterpret_cast<u64>(at) : 0u;
        if (!BbRenderBoundaryCore::CanAllocateDirectDispatchKey(
                direct_disp_next_number.load(std::memory_order_relaxed),
                direct_disp_gpu_consumed_key.load(std::memory_order_acquire), room_before,
                room_after)) {
            return reject_cs(DirectCsReject::NoCmdRoom);
        }

        const u64 key = BbRenderBoundaryCore::AllocateKey(direct_disp_next_number, tls.disp_key_range);
        dd.key = key;
        dd.flat.key = key;
        if (!direct_dispatch_ring.Publish(dd)) {
            return reject_cs(DirectCsReject::PublishFail);
        }
        const u32 pred = Read<u32>(cmdbuf + CmdbufFlags) & 1u;
        at[0] = NopTwoDwords | pred;
        at[1] = TagDirectDispatch;
        at[2] = u32(key);
        WriteU64(cmdbuf + CommandPointer, reinterpret_cast<u64>(at + 3));
        tls.cs_shadow.Commit(Read<u64>(cmdbuf + CommandPointer), cs_code, cs_prog_key);

        const u64 binder = ctx + CtxBinder;
        BbGuest::CallAbi<void>(image_base + BinderAfterDispatch, binder, ctx, state);
        WriteU64(cmdbuf + CtxFlushPtr, Read<u64>(cmdbuf + CommandPointer));
        if (Read<u64>(cmdbuf + CtxRollover) != 0) {
            BbGuest::CallAbi<void>(image_base + GnmCtxFlush, cmdbuf);
        }
        direct_mode_tally.guest_dispatches.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    inline void HandleDirectDispatchMethod(u64 ctx, u64 state, bool is_indirect, u32 dim_x,
                                           u32 dim_y, u32 dim_z, u64 args_buf, u32 data_offset) {
        DirectTls& tls = tl_direct;
        if (TryDirectDispatch(tls, ctx, state, is_indirect, dim_x, dim_y, dim_z, args_buf,
                              data_offset)) {
            return;
        }
        const u64 cmdbuf = ctx + CtxCmdbuf;
        const u64 binder = ctx + CtxBinder;
        const u64 stage = state + ComputeStage;
        const u64 shader = Read<u64>(stage + StageShader);
        const u64 cs_code = shader ? Read<u64>(shader + ShaderCode) : 0;
        const u64 cs_prog_key = ComputeCsProgKey(cs_code);

        if (Read<u64>(cmdbuf + CtxRollover) != 0) {
            BbGuest::CallAbi<void>(image_base + GnmCtxFlush, cmdbuf);
        }
        BbGuest::CallAbi<void>(image_base + BinderBeforeDispatch, binder, ctx, state);
        if (is_indirect) {
            BbGuest::CallAbi<void>(image_base + GnmSetBaseIndirectArgs, cmdbuf,
                                   Read<u64>(args_buf + 0x20u));
            BbGuest::CallAbi<void>(image_base + GnmDispatchIndirect, cmdbuf, data_offset, 0u, 0u);
        } else {
            BbGuest::CallAbi<void>(image_base + GnmDispatch, cmdbuf, dim_x, dim_y, dim_z);
        }
        BbGuest::CallAbi<void>(image_base + BinderAfterDispatch, binder, ctx, state);
        BbGuest::CallAbi<void>(image_base + GnmCtxFlush, cmdbuf);

        if (cs_code && cs_prog_key) {
            tls.cs_shadow.SyncFromFallback(ctx, Read<u64>(cmdbuf + CommandBegin),
                                           Read<u64>(cmdbuf + CommandPointer), cs_code,
                                           cs_prog_key);
        } else {
            tls.cs_shadow.MarkDirty();
        }
        direct_mode_tally.fallback_dispatches.fetch_add(1, std::memory_order_relaxed);
    }

    void __attribute__((sysv_abi)) NativeDispatch(u64 ctx, u64 state, u32 dim_x, u32 dim_y,
                                                   u32 dim_z) {
        HandleDirectDispatchMethod(ctx, state, false, dim_x, dim_y, dim_z, 0u, 0u);
    }
    void NativeDispatchRc(BbCpu* cpu) {
        BbGuestRegs* r = bbcpu_rc_regs(cpu);
        bbcpu_note_native_call();
        const u64 ret = PopRetRc(r);
        NativeDispatch(r->r[7], r->r[6], u32(r->r[2]), u32(r->r[1]), u32(r->r[8]));
        r->rip = ret;
    }

    void __attribute__((sysv_abi)) NativeDispatchIndirect(u64 ctx, u64 state, u64 args_buf,
                                                           u32 data_offset) {
        HandleDirectDispatchMethod(ctx, state, true, 0u, 0u, 0u, args_buf, data_offset);
    }
    void NativeDispatchIndirectRc(BbCpu* cpu) {
        BbGuestRegs* r = bbcpu_rc_regs(cpu);
        bbcpu_note_native_call();
        const u64 ret = PopRetRc(r);
        NativeDispatchIndirect(r->r[7], r->r[6], r->r[2], u32(r->r[1]));
        r->rip = ret;
    }

    void __attribute__((sysv_abi)) NativeDispatchInline(u64 self, u32 dim_x, u32 dim_y,
                                                         u32 dim_z) {
        std::memset(reinterpret_cast<void*>(self + SelfScratchOff), 0, SelfScratchSize);
        WriteU64(self + SelfField1680, 0xeull);
        WriteU64(self + SelfField1688, 0x8ull);
        const u64 ctx = Read<u64>(self + SelfCtxPtr);
        const u64 state = ctx + CtxInlineComputeState;
        HandleDirectDispatchMethod(ctx, state, false, dim_x, dim_y, dim_z, 0u, 0u);
    }
    void NativeDispatchInlineRc(BbCpu* cpu) {
        BbGuestRegs* r = bbcpu_rc_regs(cpu);
        bbcpu_note_native_call();
        const u64 ret = PopRetRc(r);
        NativeDispatchInline(r->r[7], u32(r->r[6]), u32(r->r[2]), u32(r->r[1]));
        r->rip = ret;
    }

    void __attribute__((sysv_abi)) NativeDispatchIndirectInline(u64 self, u64 args_buf,
                                                                 u32 data_offset) {
        std::memset(reinterpret_cast<void*>(self + SelfScratchOff), 0, SelfScratchSize);
        WriteU64(self + SelfField1680, 0xeull);
        WriteU64(self + SelfField1688, 0x8ull);
        const u64 ctx = Read<u64>(self + SelfCtxPtr);
        const u64 state = ctx + CtxInlineComputeState;
        HandleDirectDispatchMethod(ctx, state, true, 0u, 0u, 0u, args_buf, data_offset);
    }
    void NativeDispatchIndirectInlineRc(BbCpu* cpu) {
        BbGuestRegs* r = bbcpu_rc_regs(cpu);
        bbcpu_note_native_call();
        const u64 ret = PopRetRc(r);
        NativeDispatchIndirectInline(r->r[7], r->r[6], u32(r->r[2]));
        r->rip = ret;
    }
} // namespace

DirectDrawApplyInfo ApplyDirectDraw(const void* nop, AmdGpu::Regs& regs,
                                    AmdGpu::RegDirty& pipe_dirty, u32* cb_extents,
                                    u32& db_extent_raw) {
    DirectDrawApplyInfo info{};
    const u64 key = static_cast<const u32*>(nop)[2];
    if (key >= direct_gpu_last_published + 64u) {
        direct_gpu_last_published = key;
        direct_gpu_consumed_key.store(key, std::memory_order_release);
    }
    // Header bytes up to vb_table are unconditionally filled by CopyDirectDrawStateSelective on
    // Read() == true; vb_table is bounded by MaxDirectVbDescs below; flat is unused here.
    DirectDrawState rec;
    if (!direct_draw_ring.Read(key, rec, &gpu_compact)) {
        gpu_has_record = false;
        gpu_has_compact = false;
        direct_force_full_sync.store(true, std::memory_order_release);
        const u64 misses = direct_mode_tally.ring_miss.fetch_add(1, std::memory_order_relaxed);
        if (misses < 5u) {
            std::printf("Render boundary: direct ring miss key=%llu\n",
                        static_cast<unsigned long long>(key));
        }
        return info;
    }
    const u32 dirty = rec.dirty;
    if (dirty & BbRenderBoundaryCore::DirectDirty::Prog) {
        DirectProgSnapshot ps;
        if (!direct_prog_cache.Load(rec.prog_key, ps)) {
            direct_force_full_sync.store(true, std::memory_order_release);
            direct_mode_tally.ring_miss.fetch_add(1, std::memory_order_relaxed);
            return info;
        }
        std::memcpy(&regs.vs_program, ps.vs_program, sizeof(ps.vs_program));
        std::memcpy(&regs.ps_program, ps.ps_program, sizeof(ps.ps_program));
        std::memcpy(&regs.stage_enable, &ps.stage_enable, sizeof(ps.stage_enable));
        std::memcpy(&regs.ps_input_addr, &ps.ps_input_addr, sizeof(ps.ps_input_addr));
        std::memcpy(&regs.ps_input_ena, &ps.ps_input_ena, sizeof(ps.ps_input_ena));
        std::memcpy(regs.ps_inputs.data(), ps.ps_inputs, sizeof(ps.ps_inputs));
        std::memcpy(&regs.vs_output_config, &ps.vs_output_config, sizeof(ps.vs_output_config));
        std::memcpy(&regs.vs_output_control, &ps.vs_output_control, sizeof(ps.vs_output_control));
        std::memcpy(&regs.barycentric_control, &ps.barycentric_control, sizeof(ps.barycentric_control));
        regs.num_interp = ps.num_interp;
        std::memcpy(&regs.shader_pos_format, &ps.shader_pos_format, sizeof(ps.shader_pos_format));
        std::memcpy(&regs.z_export_format, &ps.z_export_format, sizeof(ps.z_export_format));
        std::memcpy(&regs.color_export_format, &ps.color_export_format, sizeof(ps.color_export_format));
        std::memcpy(&regs.color_shader_mask, &ps.color_shader_mask, sizeof(ps.color_shader_mask));
        std::memcpy(&regs.depth_shader_control, &ps.depth_shader_control, sizeof(ps.depth_shader_control));
        regs.vgt_instance_step_rate_0 = ps.vgt_instance_step_rate_0;
        regs.vgt_instance_step_rate_1 = ps.vgt_instance_step_rate_1;
        regs.enable_primitive_restart = ps.enable_primitive_restart;
        regs.primitive_restart_index = ps.primitive_restart_index;
        pipe_dirty.MarkField(regs, regs.vs_program);
        pipe_dirty.MarkField(regs, regs.ps_program);
        pipe_dirty.MarkField(regs, regs.stage_enable);
        pipe_dirty.MarkField(regs, regs.ps_input_addr);
        pipe_dirty.MarkField(regs, regs.ps_input_ena);
        pipe_dirty.MarkField(regs, regs.ps_inputs);
        pipe_dirty.MarkField(regs, regs.vs_output_config);
        pipe_dirty.MarkField(regs, regs.vs_output_control);
        pipe_dirty.MarkField(regs, regs.barycentric_control);
        pipe_dirty.MarkField(regs, regs.shader_pos_format);
        pipe_dirty.MarkField(regs, regs.z_export_format);
        pipe_dirty.MarkField(regs, regs.color_export_format);
        pipe_dirty.MarkField(regs, regs.color_shader_mask);
        pipe_dirty.MarkField(regs, regs.depth_shader_control);
        pipe_dirty.MarkField(regs, regs.vgt_instance_step_rate_0);
        pipe_dirty.MarkField(regs, regs.vgt_instance_step_rate_1);
        pipe_dirty.MarkField(regs, regs.enable_primitive_restart);
        pipe_dirty.MarkField(regs, regs.primitive_restart_index);
    }
    if (dirty & (BbRenderBoundaryCore::DirectDirty::Vb | BbRenderBoundaryCore::DirectDirty::Prog)) {
        bool touched_ud = false;
        if (rec.flags & DirectDrawFlagHasVbDirect) {
            for (u32 i = 0; i < rec.vb_direct_count && i < MaxDirectVbDirect; ++i) {
                const u32 r = rec.vb_direct_reg[i];
                if (r <= 12u) {
                    std::memcpy(&regs.vs_program.user_data[r], rec.vb_direct[i], 16u);
                    touched_ud = true;
                }
            }
        }
        if ((rec.flags & DirectDrawFlagHasVbTable) && rec.vb_table_reg <= 14u &&
            rec.vb_table_count <= MaxDirectVbDescs &&
            u32(rec.vb_table_start) + u32(rec.vb_table_count) <= MaxGpuVbTableSlots) {
            if (rec.vb_table_count > 0u) {
                std::memcpy(&gpu_direct_vb_table[u32(rec.vb_table_start) * 4u],
                            rec.vb_table, std::size_t(rec.vb_table_count) * 16u);
            }
            const u64 ptr = reinterpret_cast<uintptr_t>(gpu_direct_vb_table);
            std::memcpy(&regs.vs_program.user_data[rec.vb_table_reg], &ptr, sizeof(ptr));
            touched_ud = true;
        }
        if (touched_ud) {
            pipe_dirty.MarkField(regs, regs.vs_program.user_data);
        }
    }
    if (dirty & BbRenderBoundaryCore::DirectDirty::Ia) {
        regs.primitive_type =
            static_cast<AmdGpu::PrimitiveType>(BbRenderBoundaryCore::DirectExpectedPrimitive(rec.topology));
        pipe_dirty.MarkField(regs, regs.primitive_type);
        regs.index_buffer_type.index_type =
            rec.index_format == 0x2au ? AmdGpu::IndexType::Index32 : AmdGpu::IndexType::Index16;
        pipe_dirty.MarkField(regs, regs.index_buffer_type);
        if (rec.flags & BbRenderBoundaryCore::DirectDrawFlagHasPrimRestart) {
            regs.enable_primitive_restart = rec.prim_restart_enable;
            regs.primitive_restart_index = rec.prim_restart_index;
            pipe_dirty.MarkField(regs, regs.enable_primitive_restart);
            pipe_dirty.MarkField(regs, regs.primitive_restart_index);
        }
    }
    const bool is_indexed = (rec.flags & DirectDrawFlagIndexed) != 0;
    const bool is_indirect = (rec.flags & DirectDrawFlagIndirect) != 0;
    if ((dirty & BbRenderBoundaryCore::DirectDirty::Index) && is_indexed && !is_indirect) {
        regs.index_base_address.base_addr_lo = u32(rec.index_base);
        regs.index_base_address.base_addr_hi = u32(rec.index_base >> 32);
        regs.index_buffer_type.index_type =
            rec.index_format == 0x2au ? AmdGpu::IndexType::Index32 : AmdGpu::IndexType::Index16;
        pipe_dirty.MarkField(regs, regs.index_base_address);
        pipe_dirty.MarkField(regs, regs.index_buffer_type);
    }
    if (!is_indirect) {
        regs.num_indices = rec.index_count;
        regs.num_instances.num_instances =
            (rec.flags & DirectDrawFlagInstanced) ? rec.instance_count : 1u;
        regs.index_offset = rec.base_vertex;
        pipe_dirty.MarkField(regs, regs.num_indices);
        pipe_dirty.MarkField(regs, regs.num_instances);
        pipe_dirty.MarkField(regs, regs.index_offset);
    }
    if (dirty & BbRenderBoundaryCore::DirectDirty::Rast) {
        DirectRastSnapshot rs;
        if (!direct_rast_cache.Load(rec.rast_key, rs)) {
            direct_force_full_sync.store(true, std::memory_order_release);
            direct_mode_tally.ring_miss.fetch_add(1, std::memory_order_relaxed);
            return info;
        }
        std::memcpy(&regs.clipper_control, &rs.clipper_control, sizeof(rs.clipper_control));
        std::memcpy(&regs.polygon_control, &rs.polygon_control, sizeof(rs.polygon_control));
        std::memcpy(&regs.poly_offset, rs.poly_offset, sizeof(rs.poly_offset));
        std::memcpy(&regs.mode_control, &rs.mode_control, sizeof(rs.mode_control));
        std::memcpy(&regs.line_control, &rs.line_control, sizeof(rs.line_control));
        std::memcpy(&regs.aa_config, &rs.aa_config, sizeof(rs.aa_config));
        pipe_dirty.MarkField(regs, regs.clipper_control);
        pipe_dirty.MarkField(regs, regs.polygon_control);
        pipe_dirty.MarkField(regs, regs.poly_offset);
        pipe_dirty.MarkField(regs, regs.mode_control);
        pipe_dirty.MarkField(regs, regs.line_control);
        pipe_dirty.MarkField(regs, regs.aa_config);
    }
    if (dirty & BbRenderBoundaryCore::DirectDirty::Viewport) {
        auto& vp = regs.viewports[0];
        s16 sl = 0, st = 0, sr = 0, sb = 0;
        BbRenderBoundaryCore::ComputeDirectViewport(rec.viewport, vp.xscale, vp.xoffset, vp.yscale,
                                                    vp.yoffset, vp.zscale, vp.zoffset, sl, st, sr, sb);
        regs.viewport_depths[0].zmin = 0.0f;
        regs.viewport_depths[0].zmax = 1.0f;
        regs.screen_scissor.top_left_x = sl;
        regs.screen_scissor.top_left_y = st;
        regs.screen_scissor.bottom_right_x = sr;
        regs.screen_scissor.bottom_right_y = sb;
        pipe_dirty.MarkField(regs, regs.viewports[0]);
        pipe_dirty.MarkField(regs, regs.viewport_depths[0]);
        pipe_dirty.MarkField(regs, regs.screen_scissor);
    }
    if ((dirty & BbRenderBoundaryCore::DirectDirty::Scissor) &&
        (rec.flags & DirectDrawFlagScissorEnable)) {
        auto& sc = regs.viewport_scissors[0];
        const auto clamp_u16 = [](s32 v) -> u16 { return v < 0 ? 0u : u16(v); };
        sc.top_left_x = clamp_u16(rec.scissor[0]);
        sc.top_left_y = clamp_u16(rec.scissor[1]);
        sc.bottom_right_x = clamp_u16(rec.scissor[2]);
        sc.bottom_right_y = clamp_u16(rec.scissor[3]);
        pipe_dirty.MarkField(regs, regs.viewport_scissors[0]);
    }
    if (dirty & BbRenderBoundaryCore::DirectDirty::Blend) {
        DirectBlendSnapshot bs{};
        if (!direct_blend_cache.Load(rec.blend_key, bs)) {
            direct_force_full_sync.store(true, std::memory_order_release);
            direct_mode_tally.ring_miss.fetch_add(1, std::memory_order_relaxed);
            return info;
        }
        std::memcpy(&regs.color_target_mask, &bs.color_target_mask, sizeof(bs.color_target_mask));
        std::memcpy(&regs.color_control, &bs.color_control, sizeof(bs.color_control));
        std::memcpy(regs.blend_control.data(), bs.blend_control, sizeof(bs.blend_control));
        pipe_dirty.MarkField(regs, regs.color_target_mask);
        pipe_dirty.MarkField(regs, regs.color_control);
        pipe_dirty.MarkField(regs, regs.blend_control);
    }
    if (dirty & BbRenderBoundaryCore::DirectDirty::DepthStencil) {
        DirectDsSnapshot dss{};
        if (!direct_ds_cache.Load(rec.ds_key, dss)) {
            direct_force_full_sync.store(true, std::memory_order_release);
            direct_mode_tally.ring_miss.fetch_add(1, std::memory_order_relaxed);
            return info;
        }
        std::memcpy(&regs.depth_control, &dss.depth_control, sizeof(dss.depth_control));
        std::memcpy(&regs.depth_render_control, &dss.depth_render_control, sizeof(dss.depth_render_control));
        std::memcpy(&regs.depth_render_override, &dss.depth_render_override, sizeof(dss.depth_render_override));
        std::memcpy(&regs.stencil_control, &dss.stencil_control, sizeof(dss.stencil_control));
        const u32 ref_bits = u32(rec.stencil_ref) | (u32(rec.stencil_ref) << 24);
        const u32 srf = dss.stencil_ref_front_mask | ref_bits;
        const u32 srb = dss.stencil_ref_back_mask | ref_bits;
        std::memcpy(&regs.stencil_ref_front, &srf, sizeof(srf));
        std::memcpy(&regs.stencil_ref_back, &srb, sizeof(srb));
        pipe_dirty.MarkField(regs, regs.depth_control);
        pipe_dirty.MarkField(regs, regs.depth_render_control);
        pipe_dirty.MarkField(regs, regs.depth_render_override);
        pipe_dirty.MarkField(regs, regs.stencil_control);
        pipe_dirty.MarkField(regs, regs.stencil_ref_front);
        pipe_dirty.MarkField(regs, regs.stencil_ref_back);
    } else if (dirty & BbRenderBoundaryCore::DirectDirty::StencilRef) {
        regs.stencil_ref_front.stencil_test_val = rec.stencil_ref;
        regs.stencil_ref_front.stencil_op_val = rec.stencil_ref;
        regs.stencil_ref_back.stencil_test_val = rec.stencil_ref;
        regs.stencil_ref_back.stencil_op_val = rec.stencil_ref;
        pipe_dirty.MarkField(regs, regs.stencil_ref_front);
        pipe_dirty.MarkField(regs, regs.stencil_ref_back);
    }
    if (dirty & BbRenderBoundaryCore::DirectDirty::BlendColor) {
        std::memcpy(regs.blend_constants.data(), rec.blend_constants, sizeof(rec.blend_constants));
        pipe_dirty.MarkField(regs, regs.blend_constants);
    }
    if (dirty & BbRenderBoundaryCore::DirectDirty::DepthBounds) {
        regs.depth_bounds_min = rec.depth_bounds[0];
        regs.depth_bounds_max = rec.depth_bounds[1];
        pipe_dirty.MarkField(regs, regs.depth_bounds_min);
        pipe_dirty.MarkField(regs, regs.depth_bounds_max);
    }
    if (dirty & BbRenderBoundaryCore::DirectDirty::RtDt) {
        DirectRtDtSnapshot rts{};
        if (rec.rt_dt_key && direct_rt_dt_cache.Load(rec.rt_dt_key, rts)) {
            for (int i = 0; i < 8; ++i) {
                if (rts.rt_valid_mask & (1u << i)) {
                    std::memcpy(&regs.color_buffers[i], rts.cb_regs[i],
                                DirectCbWords * sizeof(u32));
                    if (cb_extents) {
                        cb_extents[i] = rts.cb_extent[i];
                    }
                } else {
                    regs.color_buffers[i].info.raw = 0u;
                    if (cb_extents) {
                        cb_extents[i] = 0u;
                    }
                }
                pipe_dirty.MarkField(regs, regs.color_buffers[i]);
            }
            if (rts.dt_valid) {
                std::memcpy(&regs.depth_buffer, rts.db_regs, DirectDbWords * sizeof(u32));
                std::memcpy(&regs.depth_view, &rts.db_view, sizeof(u32));
                std::memcpy(&regs.depth_htile_data_base, &rts.db_htile_base, sizeof(u32));
                regs.reg_array[0xa00fu] = rts.db_depth_info;
                regs.reg_array[0xa2afu] = rts.db_htile_surface;
                db_extent_raw = rts.db_extent;
            } else {
                regs.depth_buffer.z_info.format = AmdGpu::DepthBuffer::ZFormat::Invalid;
                regs.depth_buffer.stencil_info.format = AmdGpu::DepthBuffer::StencilFormat::Invalid;
                db_extent_raw = 0u;
            }
            pipe_dirty.MarkField(regs, regs.depth_buffer);
            pipe_dirty.MarkField(regs, regs.depth_view);
            pipe_dirty.MarkField(regs, regs.depth_htile_data_base);
            pipe_dirty.Mark(0xa00fu, 1u);
            pipe_dirty.Mark(0xa2afu, 1u);
        } else {
            for (int i = 0; i < 8; ++i) {
                if (cb_extents) {
                    cb_extents[i] = (rec.rt_valid_mask & (1u << i)) ? rec.cb_extent[i] : 0u;
                }
            }
            db_extent_raw = rec.dt_valid ? rec.db_extent : 0u;
        }
    }
    if (rec.flags & DirectDrawFlagHasClear) {
        regs.depth_clear = rec.depth_clear;
        regs.stencil_clear = u32(rec.stencil_clear);
        pipe_dirty.MarkField(regs, regs.depth_clear);
        pipe_dirty.MarkField(regs, regs.stencil_clear);
    }

    gpu_has_record = true;
    gpu_has_compact = (rec.flags & DirectDrawFlagHasCompact) != 0;
    gpu_pending_narrow = false;
    if (gpu_has_compact && rec.prog_key && rec.rast_key && rec.blend_key && rec.ds_key &&
        rec.rt_dt_key && gpu_compact.spec_sig[0] &&
        (rec.ps_code == 0 || gpu_compact.spec_sig[1])) {
        gpu_direct_pipe_keys = {rec.prog_key, rec.rast_key, rec.blend_key, rec.ds_key,
                                rec.rt_dt_key, gpu_compact.spec_sig[0], gpu_compact.spec_sig[1]};
        gpu_direct_pipe_keys_valid = true;
    } else {
        gpu_direct_pipe_keys_valid = false;
    }
    direct_mode_tally.gpu_draws.fetch_add(1, std::memory_order_relaxed);
    if (report_stats && ((++gpu_report_tick & 4095u) == 0)) {
        const u64 now = NowMs();
        if (now - last_report >= 5000) {
            Report(now);
        }
    }

    info.valid = true;
    info.indexed = is_indexed;
    info.indirect = is_indirect;
    info.dirty = dirty;
    info.index_offset = 0u; // rec.index_base already includes first_index * elem_size
    info.indirect_args_addr = rec.indirect_args_addr;
    info.indirect_data_offset = rec.indirect_data_offset;
    info.indirect_base_vtx_loc = rec.indirect_base_vtx_loc;
    return info;
}

DirectDispatchApplyInfo ApplyDirectDispatchProgram(const void* nop,
                                                    AmdGpu::ComputeProgram* cs_program,
                                                    u32& dim_x, u32& dim_y, u32& dim_z) {
    DirectDispatchApplyInfo info{};
    const u64 key = static_cast<const u32*>(nop)[2];
    if (key >= direct_disp_gpu_last_published + 16u) {
        direct_disp_gpu_last_published = key;
        direct_disp_gpu_consumed_key.store(key, std::memory_order_release);
    }
    DirectDispatchState rec{};
    if (!direct_dispatch_ring.Read(key, rec)) {
        gpu_compute_has_compact = false;
        gpu_compute_has_record = false;
        direct_mode_tally.disp_ring_miss.fetch_add(1, std::memory_order_relaxed);
        return info;
    }
    if (cs_program) {
        if (!rec.cs_prog_key) {
            gpu_compute_has_compact = false;
            gpu_compute_has_record = false;
            direct_mode_tally.disp_ring_miss.fetch_add(1, std::memory_order_relaxed);
            return info;
        }
        DirectCsProgSnapshot snap{};
        if (!direct_cs_prog_cache.Load(rec.cs_prog_key, snap)) {
            gpu_compute_has_compact = false;
            gpu_compute_has_record = false;
            direct_mode_tally.disp_ring_miss.fetch_add(1, std::memory_order_relaxed);
            return info;
        }
        // Restore full ComputeProgram registers so intervening SurfaceOps cannot leave stale fields.
        cs_program->address = snap.code_addr >> 8;
        cs_program->start_x = snap.start[0];
        cs_program->start_y = snap.start[1];
        cs_program->start_z = snap.start[2];
        std::memcpy(&cs_program->num_thread_x, &snap.num_threads[0], sizeof(u32));
        std::memcpy(&cs_program->num_thread_y, &snap.num_threads[1], sizeof(u32));
        std::memcpy(&cs_program->num_thread_z, &snap.num_threads[2], sizeof(u32));
        cs_program->max_wave_id = snap.max_wave_id;
        std::memcpy(&cs_program->settings, snap.settings, sizeof(snap.settings));
        cs_program->resource_limits = snap.resource_limits;
        cs_program->dispatch_initiator = snap.dispatch_initiator | 1u;
    }
    const bool is_indirect = (rec.flags & DirectDispatchFlagIndirect) != 0;
    if (!is_indirect) {
        dim_x = rec.dim_x;
        dim_y = rec.dim_y;
        dim_z = rec.dim_z;
    }
    if (rec.flags & DirectDispatchFlagHasCompact) {
        gpu_compute_compact = rec.flat;
        gpu_compute_has_compact = true;
        gpu_compute_has_record = true;
    } else {
        gpu_compute_has_compact = false;
        gpu_compute_has_record = false;
    }
    direct_mode_tally.gpu_dispatches.fetch_add(1, std::memory_order_relaxed);
    info.valid = true;
    info.indirect = is_indirect;
    info.indirect_args_addr = rec.indirect_args_addr;
    info.indirect_data_offset = rec.indirect_offset;
    return info;
}

DirectDispatchApplyInfo ApplyDirectDispatch(const void* nop, u32& dim_x, u32& dim_y, u32& dim_z) {
    return ApplyDirectDispatchProgram(nop, nullptr, dim_x, dim_y, dim_z);
}

bool GetGpuDirectPipeKeys(GpuDirectPipeKeys& out) {
    if (!gpu_direct_pipe_keys_valid) {
        return false;
    }
    out = gpu_direct_pipe_keys;
    return true;
}

bool GetGpuCompactTexPtrs(int stage_idx, u64& out_plan_id, const u64*& out_ptrs, u32& out_count) {
    if (!gpu_has_compact || (stage_idx != 0 && stage_idx != 1)) {
        return false;
    }
    const u64 pid = gpu_compact.plan_id[stage_idx];
    const u32 count = gpu_compact.tex_count[stage_idx];
    const u32 base = gpu_compact.tex_base[stage_idx];
    if (!pid || count == 0 || base + count > gpu_compact.values_total) {
        return false;
    }
    out_plan_id = pid;
    out_ptrs = &gpu_compact.values[base];
    out_count = count;
    return true;
}

bool GetGpuCompactSampPtrs(int stage_idx, u64& out_plan_id, const u64*& out_ptrs, u32& out_count,
                           bool& out_all_covered) {
    out_all_covered = false;
    if (!gpu_has_compact || (stage_idx != 0 && stage_idx != 1)) {
        return false;
    }
    const u64 pid = gpu_compact.plan_id[stage_idx];
    const u32 count = gpu_compact.samp_count[stage_idx];
    const u32 base = gpu_compact.samp_base[stage_idx];
    if (!pid || count == 0 || base + count > gpu_compact.values_total) {
        return false;
    }
    thread_local std::shared_ptr<const std::vector<u8>> tl_samp_cov;
    thread_local u64 tl_samp_cov_gen = 0;
    const u64 gen = plans_generation.load(std::memory_order_acquire);
    if (gen != tl_samp_cov_gen) {
        std::scoped_lock lock{plans_mutex};
        tl_samp_cov = published_samp_cov;
        tl_samp_cov_gen = gen;
    }
    out_plan_id = pid;
    out_ptrs = &gpu_compact.values[base];
    out_count = count;
    out_all_covered = tl_samp_cov && pid < tl_samp_cov->size() && (*tl_samp_cov)[pid] != 0u;
    return true;
}

bool FlatModeOn() {
    return flat_mode != FlatOff;
}

void WorkerNoteTag(const void* nop) {
    worker_tag_number = static_cast<const u32*>(nop)[2];
    worker_tag_next = static_cast<const u32*>(nop) + 3;
}

void WorkerDraw(const void* packet) {
    // N2.4: every method draw with a record, not only mesh draws (the plans are learnt from all of
    // them, and the GPU thread's check holds for all).
    if (packet != worker_tag_next) {
        worker_has_record = false;
        worker_has_compact = false;
        return;
    }
    const bool ok = FindCompactOrFull(worker_tag_number, worker_compact, worker_record, worker_has_compact);
    worker_has_record = ok && (worker_has_compact ? (worker_compact.flags & CompactFlagCompute) == 0
                                                  : !worker_record.compute);
    if (!worker_has_record) {
        worker_has_compact = false;
    }
}

inline void CommitPrevLearnSigs() {
    for (int s = 0; s < 2; ++s) {
        if (prev_learn_plan[s] && prev_learn_sig[s]) {
            if (!prev_learn_plan[s]->AddKnownSig(prev_learn_sig[s])) {
                bypass_tally.sig_table_full.fetch_add(1, std::memory_order_relaxed);
            }
            prev_learn_plan[s] = nullptr;
            prev_learn_sig[s] = 0;
        }
    }
}

bool WorkerFlat(const void* program, Shader::Info& info, Shader::HwStage stage) {
    if (!IsFlatFill()) {
        return false;
    }
    if (track_stats) {
        flat_tally.stages.fetch_add(1, std::memory_order_relaxed);
    }
    if (!worker_has_record) {
        if (track_stats) {
            flat_tally.no_record.fetch_add(1, std::memory_order_relaxed);
            flat_tally.no_record_registers.fetch_add(!info.srt_info.walker_func, std::memory_order_relaxed);
        }
        return false;
    }
    const int s = worker_has_compact
                      ? (stage == Shader::HwStage::Vertex ? 0 : stage == Shader::HwStage::Fragment ? 1 : -1)
                      : FillStage(worker_record, stage);
    if (s < 0) {
        if (track_stats) {
            flat_tally.no_record.fetch_add(1, std::memory_order_relaxed);
            flat_tally.no_record_registers.fetch_add(!info.srt_info.walker_func, std::memory_order_relaxed);
        }
        return false;
    }
    const CompiledPlan* plan = WorkerPlan(program);
    if (!plan) {
        if (worker_has_compact && worker_compact.plan_id[s]) {
            InvalidateCaptureIds(0, worker_compact.plan_id[s]);
        }
        if (track_stats) {
            flat_tally.no_plan.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    const CompiledPlan* fill_plan =
        worker_has_compact ? BbRenderBoundaryCore::MatchPlanForSnapshot(plan, worker_compact, s)
                           : plan;
    const bool stage_bypassed =
        worker_has_compact &&
        (worker_compact.flags & (s == 0 ? CompactFlagBypassedVs : CompactFlagBypassedPs)) != 0u;
    const bool ok = worker_has_compact
                        ? BbRenderBoundaryCore::FillFromCompact(
                              *fill_plan, worker_compact, s,
                              std::span<const u32>(info.user_data.data(), info.user_data.size()),
                              info.flattened_ud_buf, stage_bypassed)
                        : FillFromCompiled(*plan, worker_record.stage[s], info, info.flattened_ud_buf);
    if (!ok) {
        if (worker_has_compact && fill_plan == plan &&
            worker_compact.plan_id[s] != plan->capture_id) {
            InvalidateCaptureMismatch(*plan, worker_compact, s);
        }
        if (track_stats) {
            flat_tally.failed.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    if (track_stats) {
        flat_tally.filled.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool GpuFlat(const void* program, Shader::Info& info, Shader::HwStage stage) {
    if (!gpu_has_record) {
        if (track_stats) {
            flat_tally.gpu_failed.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    const int s = gpu_has_compact
                      ? (stage == Shader::HwStage::Vertex ? 0 : stage == Shader::HwStage::Fragment ? 1 : -1)
                      : FillStage(gpu_record, stage);
    const CompiledPlan* plan = s >= 0 ? WorkerPlan(program) : nullptr;
    const CompiledPlan* fill_plan =
        (plan && gpu_has_compact) ? BbRenderBoundaryCore::MatchPlanForSnapshot(plan, gpu_compact, s)
                                  : plan;
    const bool stage_bypassed =
        gpu_has_compact &&
        (gpu_compact.flags & (s == 0 ? CompactFlagBypassedVs : CompactFlagBypassedPs)) != 0u;
    const bool ok =
        plan && (gpu_has_compact
                     ? BbRenderBoundaryCore::FillFromCompact(
                           *fill_plan, gpu_compact, s,
                           std::span<const u32>(info.user_data.data(), info.user_data.size()),
                           info.flattened_ud_buf, stage_bypassed)
                     : FillFromCompiled(*plan, gpu_record.stage[s], info, info.flattened_ud_buf));
    if (!ok) {
        if (plan && gpu_has_compact && fill_plan == plan &&
            gpu_compact.plan_id[s] != plan->capture_id) {
            InvalidateCaptureMismatch(*plan, gpu_compact, s);
        }
        if (track_stats) {
            flat_tally.gpu_failed.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    if (track_stats) {
        flat_tally.gpu_filled.fetch_add(1, std::memory_order_relaxed);
    }
    if (!gpu_has_compact && plan->fits_compact && s >= 0 && s < StageCount && gpu_record.shader[s]) {
        // Newly encountered material copy of an already-planned shader binary: add its code_address
        // to CaptureTable so subsequent draws enter the compact + bypass fast path.
        auto it = slot_maps.find({program, 0});
        if (it != slot_maps.end() && NoteCodeAddress(it->second, gpu_record.shader[s])) {
            plans_dirty.store(true, std::memory_order_release);
        }
    }
    if (IsBypassMode() && gpu_has_compact && fill_plan == plan && (s == 0 || s == 1) &&
        gpu_compact.spec_sig[s] &&
        !(gpu_compact.flags & (s == 0 ? CompactFlagBypassedVs : CompactFlagBypassedPs))) {
        prev_learn_plan[s] = plan;
        prev_learn_sig[s] = gpu_compact.spec_sig[s];
    }
    return true;
}

std::pair<u64, u64> CompareSharps(Shader::Info& info, std::vector<u32>& filled);

void WorkerCheckFlat(const void* program, Shader::Info& info, Shader::HwStage stage) {
    if (flat_mode != FlatCheck) {
        return;
    }
    flat_tally.stages.fetch_add(1, std::memory_order_relaxed);
    const int s = FillStage(worker_record, stage);
    if (!worker_has_record || s < 0) {
        flat_tally.no_record.fetch_add(1, std::memory_order_relaxed);
        flat_tally.no_record_registers.fetch_add(!info.srt_info.walker_func, std::memory_order_relaxed);
        return;
    }
    const CompiledPlan* plan = WorkerPlan(program);
    if (!plan) {
        flat_tally.no_plan.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    thread_local std::vector<u32> filled;
    if (!FillFromCompiled(*plan, worker_record.stage[s], info, filled)) {
        flat_tally.failed.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    flat_tally.filled.fetch_add(1, std::memory_order_relaxed);
    // The sharps each buffer gives, as the shader and PrepareResources read them.
    const auto [compared, differed] = CompareSharps(info, filled);
    flat_tally.sharps.fetch_add(compared, std::memory_order_relaxed);
    flat_tally.differed.fetch_add(differed, std::memory_order_relaxed);
}

// ---- N2.4: compute passes, on the GPU thread (dispatches are prepared there) ----

void ObserveDispatch(const void* packet) {
    if (direct_check) {
        ++direct_tally.dispatches;
        DirectDispatchState dd{};
        if (packet == tag_next && tag_payload == TagDirectDispatch &&
            direct_dispatch_ring.Read(tag_number, dd)) {
            ++direct_tally.dispatch_matched;
        } else {
            ++direct_tally.dispatch_missing;
        }
        return;
    }
    CommitPrevLearnSigs();
    PublishIfDirty();
    if (track_stats) {
        ++compute_tally.packets;
    }
    if (!compute_hooks_installed) {
        gpu_compute_has_record = false;
        return;
    }
    gpu_compute_has_compact = false;
    gpu_compute_has_record = packet == tag_next &&
                             (flat_overflow_slots ? FindFlatOverflow(tag_number, gpu_compute_record)
                                                  : Find(tag_number, gpu_compute_record)) &&
                             gpu_compute_record.compute;
    if (track_stats) {
        compute_tally.found += gpu_compute_has_record;
    }
}

void ObserveDispatchProgram(const void* packet, const AmdGpu::ComputeProgram* cs_program) {
    ObserveDispatch(packet);
    if (!direct_cs_enabled || !gpu_compute_has_record || !cs_program ||
        !gpu_compute_record.shader[0]) {
        return;
    }
    const u64 cs_prog_key = ComputeCsProgKey(gpu_compute_record.shader[0]);
    if (!cs_prog_key) {
        return;
    }
    if (direct_cs_prog_cache.Has(cs_prog_key)) {
        if (direct_check) {
            DirectCsProgSnapshot cached{};
            if (direct_cs_prog_cache.Load(cs_prog_key, cached)) {
                const bool mismatch =
                    cached.code_addr != cs_program->Address<u64>() ||
                    cached.start[0] != cs_program->start_x ||
                    cached.start[1] != cs_program->start_y ||
                    cached.start[2] != cs_program->start_z ||
                    cached.max_wave_id != cs_program->max_wave_id ||
                    cached.resource_limits != cs_program->resource_limits ||
                    std::memcmp(cached.settings, &cs_program->settings, sizeof(cached.settings)) != 0;
                if (mismatch) {
                    static std::atomic<u64> cs_mismatches{0};
                    const u64 n = cs_mismatches.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n <= 8) {
                        std::printf("DirectCompute: cs_prog mismatch #%llu for %#llx\n",
                                    static_cast<unsigned long long>(n),
                                    static_cast<unsigned long long>(gpu_compute_record.shader[0]));
                    }
                }
            }
        }
        return;
    }
    DirectCsProgSnapshot snap{};
    snap.code_addr = cs_program->Address<u64>();
    snap.dispatch_initiator = cs_program->dispatch_initiator | 1u;
    snap.start[0] = cs_program->start_x;
    snap.start[1] = cs_program->start_y;
    snap.start[2] = cs_program->start_z;
    std::memcpy(&snap.num_threads[0], &cs_program->num_thread_x, sizeof(u32));
    std::memcpy(&snap.num_threads[1], &cs_program->num_thread_y, sizeof(u32));
    std::memcpy(&snap.num_threads[2], &cs_program->num_thread_z, sizeof(u32));
    snap.max_wave_id = cs_program->max_wave_id;
    std::memcpy(snap.settings, &cs_program->settings, sizeof(snap.settings));
    snap.resource_limits = cs_program->resource_limits;
    std::memcpy(snap.user_data, cs_program->user_data.data(), sizeof(snap.user_data));
    std::scoped_lock lock{direct_cs_prog_mutex};
    direct_cs_prog_cache.Store(cs_prog_key, snap);
}

// The sharps `info`'s resources give from its flattened user data and from `filled`: how many
// were compared and how many differ.
std::pair<u64, u64> CompareSharps(Shader::Info& info, std::vector<u32>& filled) {
    u64 compared = 0, differed = 0;
    auto check = [&](const auto& list) {
        for (const auto& res : list) {
            const auto walked = res.GetSharp(info);
            std::swap(info.flattened_ud_buf, filled);
            const auto from_state = res.GetSharp(info);
            std::swap(info.flattened_ud_buf, filled);
            ++compared;
            differed += std::memcmp(&walked, &from_state, sizeof(walked)) != 0;
        }
    };
    check(info.images);
    check(info.samplers);
    check(info.buffers);
    return {compared, differed};
}

bool GpuStageFlat(const void* program, Shader::Info& info, Shader::HwStage stage) {
    if (!IsFlatFill()) {
        return false;
    }
    if (!info.srt_info.walker_func && !direct_mode) {
        // If a shader address was reused for a program that has no SRT walker, drop the stale
        // CaptureTable mapping so future draws do not stay bypassed under the old plan.
        if (gpu_has_compact && stage != Shader::HwStage::Compute) {
            const int s = stage == Shader::HwStage::Vertex     ? 0
                          : stage == Shader::HwStage::Fragment ? 1
                                                               : -1;
            if (s >= 0 && gpu_compact.plan_id[s]) {
                InvalidateCaptureIds(0, gpu_compact.plan_id[s]);
            }
        }
        return false;
    }
    if (stage == Shader::HwStage::Compute) {
        if (!gpu_compute_has_record) {
            return false;
        }
        if (track_stats) {
            ++compute_tally.stages;
        }
        const CompiledPlan* plan = WorkerPlan(program);
        if (!plan) {
            if (track_stats) {
                ++compute_tally.no_plan;
            }
            return false;
        }
        const bool ok = gpu_compute_has_compact
                            ? BbRenderBoundaryCore::FillFromCompact(
                                  *plan, gpu_compute_compact, 0,
                                  std::span<const u32>(info.user_data.data(), info.user_data.size()),
                                  info.flattened_ud_buf)
                            : FillFromCompiled(*plan, gpu_compute_record.stage[0], info,
                                               info.flattened_ud_buf);
        if (!ok) {
            if (track_stats) {
                ++compute_tally.failed;
            }
            return false;
        }
        if (track_stats) {
            ++compute_tally.filled;
        }
        if (direct_cs_enabled && !gpu_compute_has_compact && plan->safe_to_bypass &&
            plan->safe_for_direct) {
            if (const u64 sig = ComputeCsSpecSigFromRecord(*plan, gpu_compute_record)) {
                plan->AddKnownSig(sig);
            }
        }
        return true;
    }
    const int s = gpu_has_compact
                      ? (stage == Shader::HwStage::Vertex ? 0 : stage == Shader::HwStage::Fragment ? 1 : -1)
                      : FillStage(gpu_record, stage);
    if (s < 0) {
        return false;
    }
    if (track_stats) {
        ++gpu_batch_stages;
    }
    if (!gpu_has_record) {
        if (track_stats) {
            flat_tally.no_record.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    const CompiledPlan* plan = WorkerPlan(program);
    if (!plan) {
        if (gpu_has_compact && gpu_compact.plan_id[s]) {
            InvalidateCaptureIds(0, gpu_compact.plan_id[s]);
        }
        if (track_stats) {
            flat_tally.no_plan.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    const CompiledPlan* fill_plan =
        gpu_has_compact ? BbRenderBoundaryCore::MatchPlanForSnapshot(plan, gpu_compact, s)
                        : plan;
    const bool stage_bypassed =
        gpu_has_compact &&
        (gpu_compact.flags & (s == 0 ? CompactFlagBypassedVs : CompactFlagBypassedPs)) != 0u;
    const bool ok = gpu_has_compact
                        ? BbRenderBoundaryCore::FillFromCompact(
                              *fill_plan, gpu_compact, s,
                              std::span<const u32>(info.user_data.data(), info.user_data.size()),
                              info.flattened_ud_buf, stage_bypassed)
                        : FillFromCompiled(*plan, gpu_record.stage[s], info, info.flattened_ud_buf);
    if (!ok) {
        if (gpu_has_compact && fill_plan == plan && gpu_compact.plan_id[s] != plan->capture_id) {
            InvalidateCaptureMismatch(*plan, gpu_compact, s);
        } else if (gpu_has_compact && fill_plan == plan && !stage_bypassed &&
                   !plan->all_single_cand) {
            gpu_pending_narrow = true;
            gpu_pending_narrow_prog = program;
            gpu_pending_narrow_plan = plan;
            gpu_pending_narrow_stage = s;
        }
        if (track_stats) {
            TrackFailedPgmHash(info.pgm_hash);
            flat_tally.failed.fetch_add(1, std::memory_order_relaxed);
        }
        if (stage_bypassed) {
            static std::atomic<u32> bypassed_fail_logs{0};
            if (bypassed_fail_logs.fetch_add(1, std::memory_order_relaxed) < 5u) {
                std::printf(
                    "Render boundary: bypassed stage FillFromCompact failed "
                    "(pgm=%#llx s=%d snap_id=%llu plan_id=%llu)\n",
                    static_cast<unsigned long long>(info.pgm_hash), s,
                    static_cast<unsigned long long>(gpu_compact.plan_id[s]),
                    static_cast<unsigned long long>(plan->capture_id));
            }
            const std::span<const u32> ud(info.user_data.data(), info.user_data.size());
            if (!BbRenderBoundaryCore::PrepareFlatBuffer(info.flattened_ud_buf,
                                                         fill_plan->flat_bufsize_dw, ud)) {
                info.flattened_ud_buf.assign(ud.begin(), ud.end());
            }
            return true;
        }
        return false;
    }
    if (track_stats) {
        ++gpu_batch_filled;
    }
    if (!gpu_has_compact && plan->fits_compact && s >= 0 && s < StageCount && gpu_record.shader[s]) {
        // Newly encountered material copy of an already-planned shader binary: add its code_address
        // to CaptureTable so subsequent draws enter the compact + bypass fast path.
        auto it = slot_maps.find({program, 0});
        if (it != slot_maps.end() && NoteCodeAddress(it->second, gpu_record.shader[s])) {
            plans_dirty.store(true, std::memory_order_release);
        }
    }
    if (IsBypassMode() && gpu_has_compact && fill_plan == plan && (s == 0 || s == 1) &&
        gpu_compact.spec_sig[s] &&
        !(gpu_compact.flags & (s == 0 ? CompactFlagBypassedVs : CompactFlagBypassedPs))) {
        prev_learn_plan[s] = plan;
        prev_learn_sig[s] = gpu_compact.spec_sig[s];
    }
    return true;
}

void LearnPrepared(const Record& d, const AmdGpu::Regs& regs, const Vulkan::PreparedDraw* prepared) {
    const bool tessellated = regs.stage_enable.hs_en, geometry = regs.stage_enable.gs_en;
    for (u32 i = 0; i < prepared->num_stages; ++i) {
        const Vulkan::PreparedStage& p = prepared->stages[i];
        if (!p.program || !p.program->info.srt_info.walker_func || WorkerPlan(p.program)) {
            continue;
        }
        int s = -1;
        switch (p.hw_stage) {
        case Shader::HwStage::Fragment: s = Pixel; break;
        case Shader::HwStage::Local: s = Vertex; break;
        case Shader::HwStage::Hull: s = Hull; break;
        case Shader::HwStage::Geometry: s = Geometry; break;
        case Shader::HwStage::Export: s = tessellated ? Domain : Vertex; break;
        case Shader::HwStage::Vertex: s = geometry ? -1 : tessellated ? Domain : Vertex; break;
        default: break;
        }
        if (s != Vertex && s != Pixel) {
            continue;
        }
        thread_local std::vector<AmdGpu::Sampler> raw_samplers;
        const AmdGpu::Sampler* learn_samplers = nullptr;
        bool sampler_fetch_ok = true;
        if (const Shader::Info* sinfo = StageShaderInfo(p.program);
            sinfo && p.flat && p.num_samplers > 0) {
            bool any_post_op = false;
            for (u32 k = 0; k < p.num_samplers && k < sinfo->samplers.size(); ++k) {
                if (sinfo->samplers[k].post_op != Shader::SharpFetchPostOp::None) {
                    any_post_op = true;
                    break;
                }
            }
            if (any_post_op) {
                raw_samplers.assign(p.sampler_sharps, p.sampler_sharps + p.num_samplers);
                for (u32 k = 0; k < p.num_samplers && k < sinfo->samplers.size(); ++k) {
                    const auto& res = sinfo->samplers[k];
                    if (res.post_op == Shader::SharpFetchPostOp::None) {
                        continue;
                    }
                    bool in_bounds = true;
                    for (u32 j = 0; j < 4u; ++j) {
                        if (((res.sharp_fetch.load_mask >> j) & 1u) &&
                            res.sharp_fetch.offsets[j] >= p.flat_size) {
                            in_bounds = false;
                            break;
                        }
                    }
                    AmdGpu::Sampler raw{};
                    if (in_bounds && res.sharp_fetch.Fetch(p.flat, &raw)) {
                        raw_samplers[k] = raw;
                    } else {
                        sampler_fetch_ok = false;
                        break;
                    }
                }
                if (sampler_fetch_ok) {
                    learn_samplers = raw_samplers.data();
                }
            }
        }
        if (!sampler_fetch_ok) {
            continue;
        }
        LearnStage(p, d, s, learn_samplers);
        auto it = slot_maps.find({p.program, 0});
        if (it != slot_maps.end() &&
            ((it->second.draws >= PlanDraws && !it->second.has_plan) ||
             it->second.draws == ConstSamplerMinDraws)) {
            it->second.has_plan = true;
            plans_dirty.store(true, std::memory_order_release);
        }
    }
}

void LearnGpuStage(const void* program, Shader::Info& info, Shader::HwStage stage) {
    const bool is_compute = stage == Shader::HwStage::Compute;
    const bool allow_reg_only = direct_mode || flat_mode == FlatCheck;
    if (!is_compute && (flat_mode == FlatOff || (!info.srt_info.walker_func && !allow_reg_only))) {
        return;
    }
    const Record* rec = nullptr;
    int s = -1;
    if (is_compute) {
        if (!gpu_compute_has_record) {
            if (track_stats) {
                ++(info.srt_info.walker_func ? compute_tally.unrecorded_tables
                                             : compute_tally.unrecorded_registers);
            }
            return;
        }
        rec = &gpu_compute_record;
        s = 0;
    } else {
        if (gpu_has_compact) {
            // Failure-triggered candidate narrowing: when FillFromCompact failed for a
            // multi-candidate compact stage and RefreshFlatBuf() has just populated
            // info.flattened_ud_buf, intersect failing multi-candidate slots against the
            // walker's resolved sharp. Never narrow without a fresh walker buffer, and never
            // fabricate a sharp for a single-candidate NULL/zero slot.
            if (!gpu_pending_narrow || gpu_pending_narrow_prog != program ||
                !gpu_pending_narrow_plan || gpu_pending_narrow_stage < 0) {
                return;
            }
            const CompiledPlan* nplan = gpu_pending_narrow_plan;
            const int ns = gpu_pending_narrow_stage;
            gpu_pending_narrow = false;
            gpu_pending_narrow_prog = nullptr;
            gpu_pending_narrow_plan = nullptr;
            gpu_pending_narrow_stage = -1;
            const bool stage_bypassed =
                (gpu_compact.flags & (ns == 0 ? CompactFlagBypassedVs : CompactFlagBypassedPs)) !=
                0u;
            if (stage_bypassed || !info.srt_info.walker_func || nplan->all_single_cand ||
                gpu_compact.plan_id[ns] != nplan->capture_id ||
                info.flattened_ud_buf.size() < nplan->flat_bufsize_dw ||
                nplan->expected_images != info.images.size() ||
                nplan->expected_samplers != info.samplers.size() ||
                nplan->expected_buffers != info.buffers.size()) {
                return;
            }
            auto it = slot_maps.find({program, 0});
            if (it == slot_maps.end()) {
                return;
            }
            SlotMap& map = it->second;
            const u32 tex_base = gpu_compact.tex_base[ns];
            const u32 samp_base = gpu_compact.samp_base[ns];
            const u32 cb_base = gpu_compact.cb_base[ns];
            const u32 cb_size_base = gpu_compact.cb_size_base[ns];
            if (tex_base + nplan->cap_tex_count > gpu_compact.values_total ||
                samp_base + nplan->cap_samp_count > gpu_compact.values_total ||
                cb_base + nplan->cap_cb_count > gpu_compact.values_total ||
                cb_size_base + nplan->cap_cb_count > gpu_compact.cb_size_total) {
                return;
            }
            bool narrowed_any = false;
            for (const PlanOp& op : nplan->ops) {
                if (op.cand_count <= 1u) {
                    continue; // never touch single-candidate slots
                }
                const u32 k = op.res_idx;
                switch (op.kind) {
                case PlanOpKind::Image: {
                    if (k >= info.images.size() || k >= map.images.size()) {
                        break;
                    }
                    const AmdGpu::Image sharp = info.images[k].GetSharp(info);
                    std::bitset<ImageSlots> match_bits;
                    const u32 matched = BbRenderBoundaryCore::MatchCompactOpCandidates(
                        *nplan, op, gpu_compact, ns, &sharp, 0, 0,
                        [&](u8 slot) { match_bits.set(slot); });
                    if (matched) {
                        const std::bitset<ImageSlots> next = map.images[k] & match_bits;
                        if (next.any() && next.count() < map.images[k].count()) {
                            map.images[k] = next;
                            narrowed_any = true;
                            flat_tally.narrowed_ops.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    break;
                }
                case PlanOpKind::Sampler: {
                    if (k >= info.samplers.size() || k >= map.samplers.size()) {
                        break;
                    }
                    AmdGpu::Sampler raw_sampler{};
                    if (!info.samplers[k].sharp_fetch.Fetch(info.FlatUserData().data(),
                                                            &raw_sampler)) {
                        break;
                    }
                    std::bitset<16> match_bits;
                    const u32 matched = BbRenderBoundaryCore::MatchCompactOpCandidates(
                        *nplan, op, gpu_compact, ns, &raw_sampler, 0, 0,
                        [&](u8 slot) { match_bits.set(slot); });
                    if (matched) {
                        const std::bitset<16> next = map.samplers[k] & match_bits;
                        if (next.any() && next.count() < map.samplers[k].count()) {
                            map.samplers[k] = next;
                            narrowed_any = true;
                            flat_tally.narrowed_ops.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    break;
                }
                case PlanOpKind::ConstBuffer: {
                    if (k >= info.buffers.size() || k >= map.buffers.size() ||
                        info.buffers[k].IsSpecial()) {
                        break;
                    }
                    const AmdGpu::Buffer sharp = info.buffers[k].GetSharp(info);
                    std::bitset<BufferSlots> match_bits;
                    const u32 matched = BbRenderBoundaryCore::MatchCompactOpCandidates(
                        *nplan, op, gpu_compact, ns, nullptr, sharp.base_address,
                        sharp.num_records, [&](u8 slot) { match_bits.set(slot); });
                    if (matched) {
                        const std::bitset<BufferSlots> next = map.buffers[k] & match_bits;
                        if (next.any() && next.count() < map.buffers[k].count()) {
                            map.buffers[k] = next;
                            narrowed_any = true;
                            flat_tally.narrowed_ops.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    break;
                }
                case PlanOpKind::WritableBuf:
                case PlanOpKind::ConstSampler:
                case PlanOpKind::SrvBuffer:
                    break;
                }
            }
            if (narrowed_any) {
                map.plan_dirty = true;
                map.needs_republish = true;
                flat_tally.narrowed_plans.fetch_add(1, std::memory_order_relaxed);
                plans_dirty.store(true, std::memory_order_release);
                PublishPlans();
            }
            return;
        }
        if (!gpu_has_record) {
            return;
        }
        s = FillStage(gpu_record, stage);
        if (s < 0) {
            return;
        }
        rec = &gpu_record;
    }
    const CompiledPlan* plan = flat_mode != FlatOff ? WorkerPlan(program) : nullptr;
    if (flat_mode == FlatCheck) {
        if (is_compute) {
            ++compute_tally.stages;
            if (!plan) {
                ++compute_tally.no_plan;
            } else {
                thread_local std::vector<u32> filled;
                if (!FillFromCompiled(*plan, rec->stage[s], info, filled)) {
                    ++compute_tally.failed;
                } else {
                    ++compute_tally.filled;
                    const auto [compared, differed] = CompareSharps(info, filled);
                    compute_tally.sharps += compared;
                    compute_tally.differed += differed;
                }
            }
        } else {
            flat_tally.stages.fetch_add(1, std::memory_order_relaxed);
            if (!plan) {
                flat_tally.no_plan.fetch_add(1, std::memory_order_relaxed);
            } else {
                thread_local std::vector<u32> filled;
                if (!FillFromCompiled(*plan, rec->stage[s], info, filled)) {
                    flat_tally.failed.fetch_add(1, std::memory_order_relaxed);
                } else {
                    flat_tally.filled.fetch_add(1, std::memory_order_relaxed);
                    const auto [compared, differed] = CompareSharps(info, filled);
                    flat_tally.sharps.fetch_add(compared, std::memory_order_relaxed);
                    flat_tally.differed.fetch_add(differed, std::memory_order_relaxed);
                }
            }
        }
    }
    if (plan) {
        return; // learnt
    }
    // The walker's sharps, as PrepareResources reads them for a draw.
    thread_local std::vector<AmdGpu::Image> images;
    thread_local std::vector<AmdGpu::Sampler> samplers;
    thread_local std::vector<AmdGpu::Buffer> buffers;
    images.clear();
    samplers.clear();
    buffers.clear();
    for (const auto& res : info.images) {
        images.push_back(res.GetSharp(info));
    }
    for (const auto& res : info.samplers) {
        AmdGpu::Sampler raw_sampler{};
        if (!res.sharp_fetch.Fetch(info.FlatUserData().data(), &raw_sampler)) {
            return;
        }
        samplers.push_back(raw_sampler);
    }
    for (const auto& res : info.buffers) {
        buffers.push_back(res.IsSpecial() ? AmdGpu::Buffer::Null() : res.GetSharp(info));
    }
    Vulkan::PreparedStage p{};
    p.program = static_cast<const Vulkan::Program*>(program);
    p.hw_stage = stage;
    p.flat = info.flattened_ud_buf.data();
    p.flat_size = u32(info.flattened_ud_buf.size());
    p.image_sharps = images.data();
    p.sampler_sharps = samplers.data();
    p.buffer_sharps = buffers.data();
    p.num_images = u32(images.size());
    p.num_samplers = u32(samplers.size());
    p.num_buffers = u32(buffers.size());
    LearnStage(p, *rec, s);
    auto it = slot_maps.find({p.program, 0});
    if (it != slot_maps.end() &&
        ((it->second.draws >= PlanDraws && !it->second.has_plan) ||
         it->second.draws == ConstSamplerMinDraws)) {
        it->second.has_plan = true;
        plans_dirty.store(true, std::memory_order_release);
    }
}

void ClearGpuDraw() {
    CommitPrevLearnSigs();
    gpu_has_record = false;
    gpu_has_compact = false;
    gpu_direct_pipe_keys_valid = false;
    gpu_pending_narrow = false;
    gpu_pending_narrow_prog = nullptr;
    gpu_pending_narrow_plan = nullptr;
    gpu_pending_narrow_stage = -1;
}

void ClearGpuCompute() {
    gpu_compute_has_record = false;
    gpu_compute_has_compact = false;
}

void NoteTag(const void* nop) {
    const u32* w = static_cast<const u32*>(nop);
    tag_payload = w[1];
    tag_number = w[2];
    tag_next = w + 3;
}

void ObserveDraw(const void* packet, const AmdGpu::Regs& regs, bool indexed, u32 index_offset, bool indirect,
                 const Vulkan::PreparedDraw* prepared, u64 reg_checksum, const u32* cb_extents,
                 u32 db_extent_raw) {
    if (direct_check) {
        ++direct_tally.draws;
        DirectDrawState rec{};
        const bool found = packet == tag_next && tag_payload == TagDirectDraw &&
                           direct_draw_ring.Read(tag_number, rec);
        if (!found) {
            ++direct_tally.missing;
        } else {
            DirectRegView actual{};
            const auto& stages = regs.stage_enable;
            const bool tessellated = stages.hs_en, geometry = stages.gs_en;
            actual.vs_code =
                (tessellated ? regs.ls_program : geometry ? regs.es_program : regs.vs_program)
                    .Address<u64>();
            actual.ps_code = regs.ps_program.Address<u64>();
            actual.primitive_type = u32(regs.primitive_type);
            actual.enable_primitive_restart = regs.enable_primitive_restart;
            actual.primitive_restart_index = regs.primitive_restart_index;
            actual.index_type = u32(regs.index_buffer_type.index_type);
            actual.index_base_addr = regs.index_base_address.Address<u64>();
            actual.num_indices = regs.num_indices;
            actual.num_instances = regs.num_instances.num_instances;
            actual.index_offset = regs.index_offset;
            const auto& vp = regs.viewports[0];
            actual.vp_xscale = vp.xscale;
            actual.vp_yscale = vp.yscale;
            actual.vp_xoffset = vp.xoffset;
            actual.vp_yoffset = vp.yoffset;
            const auto& sc = regs.viewport_scissors[0];
            actual.sc_left = sc.top_left_x;
            actual.sc_top = sc.top_left_y;
            actual.sc_right = sc.bottom_right_x;
            actual.sc_bottom = sc.bottom_right_y;
            actual.clipper_control = Raw(regs.clipper_control);
            actual.polygon_control = Raw(regs.polygon_control);
            actual.color_control = Raw(regs.color_control);
            actual.color_target_mask = Raw(regs.color_target_mask);
            for (int i = 0; i < 8; ++i) {
                actual.blend_control[i] = Raw(regs.blend_control[i]);
                actual.color_base[i] = regs.color_buffers[i].Address();
                actual.cb_extent[i] = cb_extents ? cb_extents[i] : 0u;
            }
            std::memcpy(actual.blend_constants, regs.blend_constants.data(),
                        sizeof(actual.blend_constants));
            actual.depth_control = Raw(regs.depth_control);
            actual.depth_bounds_min = regs.depth_bounds_min;
            actual.depth_bounds_max = regs.depth_bounds_max;
            actual.stencil_control = Raw(regs.stencil_control);
            actual.stencil_ref_front = u8(regs.stencil_ref_front.stencil_test_val);
            actual.depth_base = regs.depth_buffer.DepthAddress();
            actual.db_extent = db_extent_raw;
            actual.depth_clear = regs.depth_clear;
            actual.stencil_clear = u8(regs.stencil_clear);

            DirectDrawCompareResult cmp =
                BbRenderBoundaryCore::CompareDirectDrawRegs(rec, actual, indexed, index_offset,
                                                            indirect);
            if (direct_check_rt_dt_slots) {
                DirectRtDtSnapshot exp_rts{};
                bool got_rts = false;
                const DirectCheckRtDtSlot& rs =
                    direct_check_rt_dt_slots[std::size_t(tag_number) & (DirectDrawSlots - 1u)];
                for (int attempt = 0; attempt < 4; ++attempt) {
                    const u32 s = rs.sequence.load(std::memory_order_acquire);
                    if (s & 1u) {
                        continue;
                    }
                    const u64 k = rs.key;
                    if (k == tag_number) {
                        exp_rts = rs.snap;
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (rs.sequence.load(std::memory_order_relaxed) == s) {
                        got_rts = (k == tag_number);
                        break;
                    }
                }
                if (got_rts) {
                    DirectRtDtSnapshot act_rts{};
                    for (int i = 0; i < 8; ++i) {
                        if (regs.color_buffers[i]) {
                            act_rts.rt_valid_mask |= u8(1u << i);
                        }
                        std::memcpy(act_rts.cb_regs[i], &regs.color_buffers[i],
                                    DirectCbWords * sizeof(u32));
                        act_rts.cb_extent[i] = cb_extents ? cb_extents[i] : 0u;
                    }
                    act_rts.dt_valid =
                        (regs.depth_buffer.z_info.format != AmdGpu::DepthBuffer::ZFormat::Invalid ||
                         regs.depth_buffer.stencil_info.format !=
                             AmdGpu::DepthBuffer::StencilFormat::Invalid)
                            ? 1u
                            : 0u;
                    std::memcpy(act_rts.db_regs, &regs.depth_buffer,
                                DirectDbWords * sizeof(u32));
                    std::memcpy(&act_rts.db_view, &regs.depth_view, sizeof(u32));
                    std::memcpy(&act_rts.db_htile_base, &regs.depth_htile_data_base, sizeof(u32));
                    act_rts.db_depth_info = regs.reg_array[0xa00fu];
                    act_rts.db_htile_surface = regs.reg_array[0xa2afu];
                    act_rts.db_extent = db_extent_raw;
                    BbRenderBoundaryCore::CompareDirectRtDtRegs(exp_rts, act_rts, cmp);
                } else {
                    ++direct_tally.missing;
                }
            }
            for (std::size_t i = 0; i < DirectFieldCount; ++i) {
                const u64 bit = 1ull << u32(i);
                if (cmp.checked_mask & bit) {
                    ++direct_tally.field_compared[i];
                }
                if (cmp.mismatch_mask & bit) {
                    ++direct_tally.field_differ[i];
                }
            }
            if (cmp.Matched()) {
                ++direct_tally.matched;
            } else {
                ++direct_tally.mismatch;
                if (direct_tally.mismatch_examples_printed < 5u) {
                    ++direct_tally.mismatch_examples_printed;
                    std::printf("Render boundary: direct-check mismatch #%u (key=%llu method=%u):",
                                direct_tally.mismatch_examples_printed,
                                static_cast<unsigned long long>(rec.key), u32(rec.method));
                    for (u32 d = 0; d < cmp.detail_count; ++d) {
                        const auto& det = cmp.details[d];
                        std::printf(" %s(exp=%#llx,act=%#llx)", DirectFieldName(det.field),
                                    static_cast<unsigned long long>(det.expected),
                                    static_cast<unsigned long long>(det.actual));
                    }
                    std::printf("\n");
                }
            }
        }
        const u64 now = NowMs();
        if (now - last_report >= 5000) {
            Report(now);
        }
        return;
    }
    CommitPrevLearnSigs();
    if (IsFlatFill()) {
        if (packet != tag_next) {
            gpu_has_record = false;
            gpu_has_compact = false;
        } else {
            if (IsBypassMode() && tag_number >= gpu_last_published_consumed + 64u) {
                gpu_last_published_consumed = tag_number;
                gpu_consumed_key.store(tag_number, std::memory_order_release);
            }
            const bool ok = FindCompactOrFull(tag_number, gpu_compact, gpu_record, gpu_has_compact);
            gpu_has_record = ok && (gpu_has_compact ? (gpu_compact.flags & CompactFlagCompute) == 0
                                                    : !gpu_record.compute);
            if (!gpu_has_record) {
                gpu_has_compact = false;
            } else if (direct_mode && direct_learn_slots) {
                LearnDirectSnapshotsFromRegs(tag_number, regs);
            }
        }
        if (gpu_has_record && !gpu_has_compact && prepared &&
            prepared->state.load(std::memory_order_acquire) == Vulkan::PreparedDraw::Ready &&
            prepared->reg_checksum == reg_checksum) {
            LearnPrepared(gpu_record, regs, prepared);
        }
        PublishIfDirty();
        if (report_stats && ((++gpu_report_tick & 4095u) == 0)) {
            const u64 now = NowMs();
            if (now - last_report >= 5000) {
                Report(now);
            }
        }
        return;
    }
    Record d;
    const bool found = packet == tag_next && Find(tag_number, d) && !d.compute;
    if (flat_mode == FlatCheck) {
        gpu_has_record = found;
        if (gpu_has_record) {
            gpu_record = d;
        }
    }
    if (!found) {
        ++tally.compared[Missing];
    } else {
        ++tally.compared[Found];
        const u32 primitive = u32(regs.primitive_type);
        Compare(TopologyField, ExpectedPrimitive(d.topology) == primitive, "topology", d.topology, primitive);
        if (indexed) {
            const u32 type = u32(regs.index_buffer_type.index_type);
            Compare(IndexTypeField, (d.index_format == 0x2a) == (type == 1), "index type", d.index_format, type);
        }
        if (!indirect) {
            Compare(CountField, d.count == regs.num_indices, "count", d.count, regs.num_indices);
            if (d.method == DrawInstanced || d.method == DrawIndexedInstanced) {
                Compare(InstancesField, d.instances == regs.num_instances.num_instances, "instances", d.instances,
                        regs.num_instances.num_instances);
            }
        }
        if (indexed && !indirect && d.index_start) {
            const u64 size = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index32 ? 4 : 2;
            const u64 start = regs.index_base_address.Address<u64>() + u64(index_offset) * size;
            Compare(IndexStartField, d.index_start == start, "index start", d.index_start, start);
        }
        CompareOutputs(d, regs);
        CompareResources(d, regs, prepared, reg_checksum);
        // Where each of the draw state's stages runs on GCN (annotations: CgStage).
        const auto& stages = regs.stage_enable;
        const bool tessellated = stages.hs_en, geometry = stages.gs_en;
        const AmdGpu::ShaderProgram* runs_on[StageCount] = {
            tessellated ? &regs.ls_program : geometry ? &regs.es_program : &regs.vs_program,
            &regs.hs_program,
            geometry ? &regs.es_program : &regs.vs_program,
            &regs.gs_program,
            &regs.ps_program,
        };
        for (int s = 0; s < StageCount; ++s) {
            if (!d.shader[s] || ((s == Hull || s == Domain) && !tessellated) || (s == Geometry && !geometry)) {
                continue;
            }
            const u64 actual = runs_on[s]->Address<u64>();
            ++tally.shader_compared[s];
            if (actual != d.shader[s]) {
                ++tally.shader_differ[s];
                if (shader_examples_left > 0) {
                    --shader_examples_left;
                    std::printf("Render boundary: %s shader differs: the draw state says %#llx, the packets %#llx\n",
                                stage_names[s], static_cast<unsigned long long>(d.shader[s] - image_base),
                                static_cast<unsigned long long>(actual - image_base));
                }
            }
        }
    }
    const u64 now = NowMs();
    if (now - last_report >= 5000) {
        Report(now);
    }
}

void PatchImage(unsigned char* image, std::uint64_t size) {
    const char* env = std::getenv("BB_RENDER_BOUNDARY");
    if (!env || (std::strcmp(env, "observe") != 0 && std::strcmp(env, "mesh") != 0 &&
                 std::strcmp(env, "flat-check") != 0 && std::strcmp(env, "flat") != 0 &&
                 std::strcmp(env, "bypass") != 0 && std::strcmp(env, "direct-check") != 0 &&
                 std::strcmp(env, "direct") != 0)) {
        return;
    }
    const char* census = std::getenv("BB_DRAW_CENSUS");
    if (census && census[0] == '1') {
        std::printf("Render boundary: not with BB_DRAW_CENSUS=1 (the same hooks)\n");
        return;
    }
    const char* rtdt_env = std::getenv("BB_DIRECT_RTDT");
    direct_rtdt_enabled = !(rtdt_env && rtdt_env[0] == '0');
    const bool want_direct_check = std::strcmp(env, "direct-check") == 0;
    const bool want_direct = std::strcmp(env, "direct") == 0;
    bool want_bypass = want_direct || std::strcmp(env, "bypass") == 0;
    const bool want_flat_fill = want_bypass || std::strcmp(env, "flat") == 0;
    const char* rs = std::getenv("BB_RENDER_BOUNDARY_STATS");
    const char* fs = std::getenv("BB_FRAME_STATS");
    if (want_direct_check) {
        report_stats = true;
    } else if (rs && rs[0]) {
        report_stats = rs[0] != '0';
    } else {
        report_stats = (fs && fs[0] && fs[0] != '0');
    }
    track_stats = report_stats || !want_flat_fill;
    // Keep compute hooks identical whether BB_RENDER_BOUNDARY_STATS is on or off (print-only flag).
    // In flat/bypass/direct modes, skip the 3 compute hooks by default to avoid trampoline overhead on
    // direct SurfaceOps dispatches (they keep the walker path); BB_RENDER_BOUNDARY_COMPUTE=1 or
    // BB_DIRECT_COMPUTE=1 enables them.
    const char* compute_env = std::getenv("BB_RENDER_BOUNDARY_COMPUTE");
    const char* direct_cs_env = std::getenv("BB_DIRECT_COMPUTE");
    const bool want_direct_cs = want_direct && direct_cs_env && direct_cs_env[0] == '1';
    const bool hook_compute =
        !want_flat_fill || want_direct_cs || (compute_env && compute_env[0] == '1');

    image_base = reinterpret_cast<u64>(image);
    if (!want_flat_fill && !want_direct_check) {
        slots = new Slot[Slots]();
    }
    // The prologues the draw census checks (bbport_draw_census.cpp).
    static constexpr u8 r15[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57};
    static constexpr u8 r14[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56};
    static constexpr u8 rbx[] = {0x55, 0x48, 0x89, 0xe5, 0x53};
    static constexpr u8 cmp_esi[] = {0x55, 0x48, 0x89, 0xe5, 0x83, 0xfe, 0xff};
    static constexpr u8 xor_eax[] = {0x55, 0x48, 0x89, 0xe5, 0x31, 0xc0};
    auto install = [&](u64 offset, u64 tag, Core::GuestCodeHook hook) {
        void* at = image + offset;
        for (const auto& bytes : {std::span<const u8>(r15), std::span<const u8>(r14), std::span<const u8>(rbx),
                                  std::span<const u8>(cmp_esi), std::span<const u8>(xor_eax)}) {
            if (Core::InstallGuestCodeHookGprOnly(at, bytes, tag, hook)) {
                return true;
            }
        }
        std::printf("Render boundary: no hook at %#llx\n", static_cast<unsigned long long>(offset));
        return false;
    };
    auto fnv1a_range = [&](u64 offset, u64 len) -> u64 {
        if (offset > size || len > size - offset) {
            return 0;
        }
        u64 h = 0xcbf29ce484222325ull;
        const u8* p = image + offset;
        for (u64 i = 0; i < len; ++i) {
            h = (h ^ p[i]) * 0x100000001b3ull;
        }
        return h;
    };

    // Stage 5C: verify every target FNV-1a hash and install commitVertexBuffers hook BEFORE
    // installing any NativeDraw* replacements; on any failure, cleanly fall back to bypass/flat.
    bool direct_active = false;
    bool bypass_active = false;
    if (want_direct) {
        bool hashes_ok = bbcpu_enabled() != 0;
        const u64 ia_hash = fnv1a_range(InputAssemblyApply, InputAssemblyApplySize);
        const u64 rast_hash = fnv1a_range(RasterizerApply, RasterizerApplySize);
        const u64 om_hash = fnv1a_range(OutputMergerApply, OutputMergerApplySize);
        const u64 vb_hash = fnv1a_range(CommitVertexBuffers, CommitVertexBuffersSize);
        const u64 cg_hash = fnv1a_range(CommitGraphicsVsPsOffset, CommitGraphicsVsPsSize);
        hashes_ok = hashes_ok &&
                    ia_hash == InputAssemblyApplyFnv1a &&
                    rast_hash == RasterizerApplyFnv1a &&
                    om_hash == OutputMergerApplyFnv1a &&
                    vb_hash == CommitVertexBuffersFnv1a &&
                    cg_hash == CommitGraphicsVsPsFnv1a;
        for (u32 m = 0; m < Methods && hashes_ok; ++m) {
            hashes_ok = fnv1a_range(method_offsets[m], method_sizes[m]) == method_fnv1a[m];
        }
        if (hashes_ok) {
            if (Core::InstallGuestCodeHookGprOnly(image + CommitVertexBuffers,
                                                  std::span<const u8>(r15), CommitVbTag,
                                                  OnCommitVertexBuffers)) {
                runtime_engine_native_set_commit_vb_pre_hook(&OnCommitVertexBuffersNative);
                bypass_active = true;
                direct_active = true;
                geom_inline_ok =
                    fnv1a_range(GeometryManagerAddressOf, GeometryManagerAddressOfSize) ==
                        GeometryManagerAddressOfFnv1a &&
                    fnv1a_range(GeometryManagerKeyOffset, GeometryManagerKeySize) ==
                        GeometryManagerKeyFnv1a;
                if (!geom_inline_ok) {
                    std::printf("Render boundary: GeometryManager hash mismatch; managed VBs "
                                "stay on fallback\n");
                }
            } else {
                std::printf("Render boundary: direct commitVertexBuffers hook failed, "
                            "falling back to flat\n");
            }
        } else {
            std::printf("Render boundary: direct hash/bbcpu check failed (bbcpu=%d ia=%#llx "
                        "rast=%#llx om=%#llx vb=%#llx cg=%#llx), falling back to bypass\n",
                        bbcpu_enabled(),
                        static_cast<unsigned long long>(ia_hash),
                        static_cast<unsigned long long>(rast_hash),
                        static_cast<unsigned long long>(om_hash),
                        static_cast<unsigned long long>(vb_hash),
                        static_cast<unsigned long long>(cg_hash));
        }
    }

    int installed = 0, wanted = 0, native_draws = 0;
    if (direct_active) {
#if defined(BB_HAVE_BBCPU)
        const void* const draw_fns[Methods] = {
            reinterpret_cast<const void*>(NativeDraw),
            reinterpret_cast<const void*>(NativeDrawIndexed),
            reinterpret_cast<const void*>(NativeDrawInstanced),
            reinterpret_cast<const void*>(NativeDrawIndexedInstanced),
            reinterpret_cast<const void*>(NativeDrawIndirect),
            reinterpret_cast<const void*>(NativeDrawIndexedIndirect),
        };
        const BbNativeRc draw_rc_fns[Methods] = {
            NativeDrawRc,
            NativeDrawIndexedRc,
            NativeDrawInstancedRc,
            NativeDrawIndexedInstancedRc,
            NativeDrawIndirectRc,
            NativeDrawIndexedIndirectRc,
        };
        for (u32 m = 0; m < Methods; ++m, ++wanted) {
            bbcpu_set_native(image_base + method_offsets[m], draw_fns[m]);
            bbcpu_set_native_rc(image_base + method_offsets[m], draw_rc_fns[m]);
            bbcpu_recomp_exclude(image_base + method_offsets[m], method_sizes[m]);
            ++installed;
        }
        if (want_direct_cs) {
            const bool dispatch_ok =
                fnv1a_range(DispatchOffset, DispatchSize) == DispatchFnv1a &&
                fnv1a_range(DispatchIndirectOffset, DispatchIndirectSize) == DispatchIndirectFnv1a;
            const bool inline_ok =
                fnv1a_range(DispatchInlineOffset, DispatchInlineSize) == DispatchInlineFnv1a &&
                fnv1a_range(DispatchIndirectInlineOffset, DispatchIndirectInlineSize) ==
                    DispatchIndirectInlineFnv1a;
            if (dispatch_ok) {
                bbcpu_set_native(image_base + DispatchOffset,
                                 reinterpret_cast<const void*>(NativeDispatch));
                bbcpu_set_native_rc(image_base + DispatchOffset, NativeDispatchRc);
                bbcpu_recomp_exclude(image_base + DispatchOffset, DispatchSize);
                bbcpu_set_native(image_base + DispatchIndirectOffset,
                                 reinterpret_cast<const void*>(NativeDispatchIndirect));
                bbcpu_set_native_rc(image_base + DispatchIndirectOffset, NativeDispatchIndirectRc);
                bbcpu_recomp_exclude(image_base + DispatchIndirectOffset, DispatchIndirectSize);
            }
            if (inline_ok) {
                bbcpu_set_native(image_base + DispatchInlineOffset,
                                 reinterpret_cast<const void*>(NativeDispatchInline));
                bbcpu_set_native_rc(image_base + DispatchInlineOffset, NativeDispatchInlineRc);
                bbcpu_recomp_exclude(image_base + DispatchInlineOffset, DispatchInlineSize);
                bbcpu_set_native(image_base + DispatchIndirectInlineOffset,
                                 reinterpret_cast<const void*>(NativeDispatchIndirectInline));
                bbcpu_set_native_rc(image_base + DispatchIndirectInlineOffset,
                                    NativeDispatchIndirectInlineRc);
                bbcpu_recomp_exclude(image_base + DispatchIndirectInlineOffset,
                                     DispatchIndirectInlineSize);
            }
            if (dispatch_ok || inline_ok) {
                direct_cs_enabled = true;
                std::printf("Render boundary: direct compute dispatches enabled "
                            "(BB_DIRECT_COMPUTE=1, direct=%d inline=%d)\n",
                            dispatch_ok ? 1 : 0, inline_ok ? 1 : 0);
            } else {
                std::printf("Render boundary: direct compute hash mismatch; dispatches stay on fallback\n");
            }
        }
#endif
    } else {
        for (u32 m = 0; m < Methods; ++m, ++wanted) {
            installed += install(method_offsets[m], m, OnMethod);
        }
    }
    for (const u64 offset : gnm_offsets) {
        if (runtime_gnm_native_has_draw(offset)) {
            ++installed;
            ++native_draws;
        } else {
            installed += install(offset, GnmTag, OnGnmDraw);
        }
        ++wanted;
    }
    if (hook_compute) {
        const int before = installed;
        installed += install(CommitCompute, ComputeTag, OnCompute);
        ++wanted;
        for (const u64 offset : gnm_dispatch_offsets) {
            installed += install(offset, GnmDispatchTag, OnGnmDispatch);
            ++wanted;
        }
        compute_hooks_installed = (installed - before) == (1 + int(std::size(gnm_dispatch_offsets)));
    } else {
        compute_hooks_installed = false;
    }
    if (want_bypass && !bypass_active && installed == wanted) {
        const u64 vb_hash = fnv1a_range(CommitVertexBuffers, CommitVertexBuffersSize);
        const u64 cg_hash = fnv1a_range(CommitGraphicsVsPsOffset, CommitGraphicsVsPsSize);
        if (vb_hash == CommitVertexBuffersFnv1a && cg_hash == CommitGraphicsVsPsFnv1a) {
            if (Core::InstallGuestCodeHookGprOnly(image + CommitVertexBuffers, std::span<const u8>(r15),
                                                  CommitVbTag, OnCommitVertexBuffers)) {
                runtime_engine_native_set_commit_vb_pre_hook(&OnCommitVertexBuffersNative);
                bypass_active = true;
            } else {
                std::printf("Render boundary: bypass hook at commitVertexBuffers failed, falling back to flat\n");
            }
        } else {
            std::printf("Render boundary: bypass hash mismatch (commitVertexBuffers=%#llx, commitGraphics=%#llx), "
                        "falling back to flat\n",
                        static_cast<unsigned long long>(vb_hash), static_cast<unsigned long long>(cg_hash));
        }
    }
    observing = installed == wanted;
    direct_check = observing && want_direct_check;
    direct_mode = observing && direct_active && bypass_active;
    if (observing && native_draws > 0) {
        runtime_gnm_native_set_draw_hook(OnNativeGnmDraw);
    }
    take_mesh_draws = observing && std::strcmp(env, "mesh") == 0;
    flat_mode = (!observing || direct_check) ? FlatOff : bypass_active ? FlatBypass : want_flat_fill ? FlatFill
              : std::strcmp(env, "flat-check") == 0 ? FlatCheck : FlatOff;
    if (direct_check) {
        direct_draw_slots = new DirectDrawRecord[DirectDrawSlots]();
        direct_dispatch_slots = new DirectDispatchRecord[DirectDispatchSlots]();
        direct_check_rt_dt_slots = new DirectCheckRtDtSlot[DirectDrawSlots]();
        direct_draw_ring = DirectDrawRing(direct_draw_slots);
        direct_dispatch_ring = DirectDispatchRing(direct_dispatch_slots);
        const u64 rast_hash = fnv1a_range(RasterizerApply, RasterizerApplySize);
        const u64 om_hash = fnv1a_range(OutputMergerApply, OutputMergerApplySize);
        std::printf("Render boundary: direct-check enabled (Stage 5B, no PM4 skipped; "
                    "RasterizerState::apply=%s %#llx, OutputMergerState::apply=%s %#llx; "
                    "%d of %d hooks, %d native GNM draws)\n",
                    rast_hash == RasterizerApplyFnv1a ? "ok" : "MISMATCH",
                    static_cast<unsigned long long>(rast_hash),
                    om_hash == OutputMergerApplyFnv1a ? "ok" : "MISMATCH",
                    static_cast<unsigned long long>(om_hash), installed, wanted, native_draws);
        last_report = NowMs();
        return;
    }
    if (direct_mode) {
        direct_draw_slots = new DirectDrawRecord[DirectDrawSlots]();
        direct_dispatch_slots = new DirectDispatchRecord[DirectDispatchSlots]();
        direct_learn_slots = new DirectLearnSlot[BbRenderBoundaryCore::CompactSlots]();
        direct_draw_ring = DirectDrawRing(direct_draw_slots);
        direct_dispatch_ring = DirectDispatchRing(direct_dispatch_slots);
    }
    if (IsFlatFill()) {
        compact_slots = new CompactFlatSlot[BbRenderBoundaryCore::CompactSlots]();
        flat_overflow_slots = new FlatOverflowSlot[BbRenderBoundaryCore::CompactSlots]();
    } else if (!slots) {
        slots = new Slot[Slots]();
    }
    std::printf("Render boundary: observing draws%s (%d of %d hooks, %d native GNM draws%s)\n",
                take_mesh_draws ? ", mesh draws' resources from the draw state"
                                : direct_mode ? ", Stage 5C direct submission enabled"
                                : bypass_active ? ", commitGraphics VS+PS bypass enabled" : "",
                installed, wanted, native_draws, bypass_active ? ", +1 commitVertexBuffers" : "");
    last_report = NowMs();
}

} // namespace BbRenderBoundary
