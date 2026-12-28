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
              StageSize = 0x4f8, StageShader = 0x4f0, ShaderCode = 0x108, BufferAddress = 0x20, BufferManaged = 0x40,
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
constexpr u64 ContextGeometryManager = 0xb6f8, GeometryManagerAddressOf = 0x26d0ff0, BufferHandle = 0x18;
// A render or depth target object holds libGnm's RenderTarget or DepthRenderTarget at +0x10
// (CG::OutputMergerState::apply passes that to setRenderTarget and setDepthRenderTarget); their
// CB_COLOR_BASE is the first register, DB_Z_READ_BASE the third (the address shifted by 8).
constexpr u64 GnmTarget = 0x10, ColorBase = 0x0, DepthReadBase = 0x8;
enum Stage { Vertex, Hull, Domain, Geometry, Pixel, StageCount };
// Candidate slots of a stage's images (the textures, then the writable resources) and of its
// buffers (the constant buffers, then the writable resources).
constexpr u32 ConstantBufferSlots = 14, ImageSlots = StageTextureSlots + WritableSlots,
              BufferSlots = ConstantBufferSlots + WritableSlots;
constexpr const char* stage_names[StageCount] = {"vertex", "hull", "domain", "geometry", "pixel"};
// libGnm's command buffer: the end of its space and the write pointer.
constexpr u64 CommandEnd = 0x8, CommandPointer = 0x10;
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
    bool compact_cbs_resolved;
    bool saved_vs_valid;
    bool saved_ps_valid;
    TlKeyRange key_range;
    Record record;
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
};
thread_local Pending pending;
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
bool observing = false;
bool take_mesh_draws = false; // BB_RENDER_BOUNDARY=mesh
/// BB_RENDER_BOUNDARY=flat-check (compare against walker), flat (replace walker),
/// or bypass (replace walker + suppress commitGraphics VS/PS PM4 user-data emission for verified
/// planned stages).
enum FlatMode { FlatOff, FlatCheck, FlatFill, FlatBypass };
FlatMode flat_mode = FlatOff;
inline bool IsFlatFill() { return flat_mode == FlatFill || flat_mode == FlatBypass; }
inline bool IsBypassMode() { return flat_mode == FlatBypass; }
const CompiledPlan* WorkerPlan(const void* program); // a program's published plan (N2.3, below)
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
} bypass_tally;
bool compute_hooks_installed = false;
u64 gpu_last_published_consumed = 0;
u32 gpu_report_tick = 0;
u64 gpu_batch_stages = 0, gpu_batch_filled = 0;
const CompiledPlan* prev_learn_plan[2] = {};
u64 prev_learn_sig[2] = {};
bool report_stats = false;
bool track_stats = false; // report_stats || !IsFlatFill() (keeps flat-check/observe identical)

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
thread_local std::shared_ptr<const CaptureTable> tl_capture_table;
thread_local u64 tl_capture_gen = 0;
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
            std::memset(pending.constant_buffer[s], 0, sizeof(pending.constant_buffer[s]));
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
        pending.constant_buffer[s][i] = buffer;
        r.constant_buffer_size[i] = buffer ? Read<u32>(buffer + ConstantBufferSize) : 0;
    }
}

void ReadResources(u64 state, Record& d) {
    for (int s = 0; s < StageCount; ++s) {
        ReadStage(state + Stages + s * StageSize, s, d);
    }
    d.input_layout = Read<u64>(state);
    for (u32 i = 0; i < 32; ++i) {
        pending.managed_vertex[i] = 0;
        if (const u64 buffer = Read<u64>(state + VertexBuffers + 8 * i)) {
            d.vertex_stride[i] = Read<u32>(state + VertexStrides + 4 * i);
            d.vertex_address[i] = Read<u32>(state + VertexOffsets + 4 * i);
            if (!Read<u8>(buffer + BufferManaged)) {
                d.vertex_address[i] += Read<u64>(buffer + BufferAddress);
            } else {
                pending.managed_vertex[i] = buffer; // the offset now, the address at libGnm's draw
            }
        }
    }
}

// A new pending record: empty, and nothing left of the last one's buffers (a stage without a
// shader keeps no constant buffers, whose addresses libGnm's draw would otherwise look up).
void StartRecord() {
    Record& d = pending.record;
    for (int s = 0; s < StageCount; ++s) {
        d.stage[s].textures = 0;
    }
    ForEachPart(d, [&](std::size_t at, std::size_t size) { std::memset(reinterpret_cast<char*>(&d) + at, 0, size); });
    std::memset(pending.constant_buffer, 0, sizeof(pending.constant_buffer));
    std::memset(pending.managed_vertex, 0, sizeof(pending.managed_vertex));
    pending.managed_index = 0;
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
                         CompactFlatSnapshot& snap, u8& val_cursor, u8& cb_cursor) {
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
        pending.compact_cb_ptrs[cb_cursor] = buffer;
        pending.compact_cb_pos[cb_cursor] = vpos;
        snap.cb_sizes[cb_cursor] = buffer ? Read<u32>(buffer + ConstantBufferSize) : 0u;
        snap.values[vpos] = 0;
        ++cb_cursor;
    }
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
    RestoreBypassDirty(pending);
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

    if (!pending.valid || !pending.compact || pending.context != context || pending.compact_state != state) {
        return;
    }
    const CompiledPlan* vs_plan = pending.compact_plan[0];
    const CompiledPlan* ps_plan = pending.compact_plan[1];
    const bool vs_candidate = vs_plan && pending.compact_vs_shader && vs_plan->safe_to_bypass;
    const bool ps_candidate = ps_plan && pending.compact_ps_shader && ps_plan->safe_to_bypass;

    // Resolve CB addresses now only when at least one stage can actually be bypassed.
    if (vs_candidate || ps_candidate) {
        const u64 manager = context + ContextBufferManager;
        for (u32 i = 0; i < pending.compact_cb_total; ++i) {
            const u64 cb = pending.compact_cb_ptrs[i];
            pending.compact_snap.values[pending.compact_cb_pos[i]] =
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
                : (pending.compact_vs_shader ? Read<u64>(pending.compact_vs_shader + ShaderCode) : 0);

    if (vs_plan && pending.compact_vs_shader) {
        if (track_stats) {
            ++tl_stats.vs_total;
        }
        if (!vs_plan->safe_to_bypass) {
            if (track_stats) {
                bypass_tally.vs_reject[static_cast<std::size_t>(BypassRejectReason::UnsafePlan)].fetch_add(
                    1, std::memory_order_relaxed);
            }
        } else {
            const u64 sig = ComputeStageSpecSig(state, *vs_plan, pending.compact_snap, 0, ps_plan, 0);
            const bool embedded_cb = Read<u8>(pending.compact_vs_shader + ShaderHasEmbeddedCb) != 0 &&
                                     (Read<u64>(binder + BinderVsUsedSampCb) & 0x80000000ull) != 0;
            if (embedded_cb) {
                pending.compact_snap.spec_sig[0] = sig;
                if (track_stats) {
                    bypass_tally.vs_embedded_cb.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                StageNotReadyReason ready_reason = StageNotReadyReason::Ready;
                const BypassRejectReason why = BbRenderBoundaryCore::CheckStageBypass(
                    vs_plan, pending.compact_snap, 0, sig, cur_next, cur_consumed, cmd_room,
                    track_stats ? &ready_reason : nullptr);
                if (why == BypassRejectReason::Eligible) {
                    u64 d0 = Read<u64>(binder + BinderVsDirtyBase);
                    u64 d1 = Read<u64>(binder + BinderVsDirtyBase + 8u);
                    u64 d2 = Read<u64>(binder + BinderVsDirtyBase + 16u);
                    u64 d3 = Read<u64>(binder + BinderVsDirtyBase + 24u);
                    if (d0 | d1 | d2 | d3) {
                        pending.saved_vs_dirty[0] = d0;
                        pending.saved_vs_dirty[1] = d1;
                        pending.saved_vs_dirty[2] = d2;
                        pending.saved_vs_dirty[3] = d3;
                        const u64 zero = 0;
                        std::memcpy(reinterpret_cast<void*>(binder + BinderVsDirtyBase), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderVsDirtyBase + 8u), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderVsDirtyBase + 16u), &zero, sizeof(zero));
                        const u64 kept_ud =
                            vs_or_layout_changed ? (d3 & Read<u64>(binder + BinderVsEudMask)) : 0ull;
                        std::memcpy(reinterpret_cast<void*>(binder + BinderVsDirtyBase + 24u), &kept_ud, sizeof(kept_ud));
                        pending.saved_binder = binder;
                        pending.saved_vs_valid = true;
                        if (track_stats && kept_ud) {
                            ++tl_stats.vs_eud_kept;
                        }
                    }
                    // Bypassed stages are never learned on the GPU thread; keep spec_sig[0] == 0
                    // so WriteCompactSlot/ReadCompactSlot can skip cache line 7.
                    pending.compact_snap.flags |= CompactFlagBypassedVs;
                    if (track_stats) {
                        ++tl_stats.vs_bypassed;
                    }
                } else {
                    pending.compact_snap.spec_sig[0] = sig;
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

    if (ps_plan && pending.compact_ps_shader) {
        if (track_stats) {
            ++tl_stats.ps_total;
        }
        if (!ps_plan->safe_to_bypass) {
            if (track_stats) {
                bypass_tally.ps_reject[static_cast<std::size_t>(BypassRejectReason::UnsafePlan)].fetch_add(
                    1, std::memory_order_relaxed);
            }
        } else {
            const u64 sig = ComputeStageSpecSig(state, *ps_plan, pending.compact_snap, 1, nullptr, paired_vs_sig);
            const bool embedded_cb = Read<u8>(pending.compact_ps_shader + ShaderHasEmbeddedCb) != 0 &&
                                     (Read<u64>(binder + BinderPsUsedSampCb) & 0x80000000ull) != 0;
            if (embedded_cb) {
                pending.compact_snap.spec_sig[1] = sig;
                if (track_stats) {
                    bypass_tally.ps_embedded_cb.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                StageNotReadyReason ready_reason = StageNotReadyReason::Ready;
                const BypassRejectReason why = BbRenderBoundaryCore::CheckStageBypass(
                    ps_plan, pending.compact_snap, 1, sig, cur_next, cur_consumed, cmd_room,
                    track_stats ? &ready_reason : nullptr);
                if (why == BypassRejectReason::Eligible) {
                    u64 d0 = Read<u64>(binder + BinderPsDirtyBase);
                    u64 d1 = Read<u64>(binder + BinderPsDirtyBase + 8u);
                    u64 d2 = Read<u64>(binder + BinderPsDirtyBase + 16u);
                    u64 d3 = Read<u64>(binder + BinderPsDirtyBase + 24u);
                    if (d0 | d1 | d2 | d3) {
                        pending.saved_ps_dirty[0] = d0;
                        pending.saved_ps_dirty[1] = d1;
                        pending.saved_ps_dirty[2] = d2;
                        pending.saved_ps_dirty[3] = d3;
                        const u64 zero = 0;
                        std::memcpy(reinterpret_cast<void*>(binder + BinderPsDirtyBase), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderPsDirtyBase + 8u), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderPsDirtyBase + 16u), &zero, sizeof(zero));
                        std::memcpy(reinterpret_cast<void*>(binder + BinderPsDirtyBase + 24u), &zero, sizeof(zero));
                        pending.saved_binder = binder;
                        pending.saved_ps_valid = true;
                    }
                    // Bypassed stages are never learned on the GPU thread; keep spec_sig[1] == 0
                    // so WriteCompactSlot/ReadCompactSlot can skip cache line 7.
                    pending.compact_snap.flags |= CompactFlagBypassedPs;
                    if (track_stats) {
                        ++tl_stats.ps_bypassed;
                    }
                } else {
                    pending.compact_snap.spec_sig[1] = sig;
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
        (!vs_plan || (pending.compact_snap.flags & CompactFlagBypassedVs) != 0) &&
        (!ps_plan || (pending.compact_snap.flags & CompactFlagBypassedPs) != 0);
    pending.compact_cbs_resolved = all_bypassed;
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
    if (IsFlatFill()) {
        if (Read<u64>(state + Stages + Hull * StageSize + StageShader) ||
            Read<u64>(state + Stages + Domain * StageSize + StageShader) ||
            Read<u64>(state + Stages + Geometry * StageSize + StageShader)) {
            pending.valid = false;
            return;
        }
        const u64 vs_stage = state + Stages + Vertex * StageSize;
        const u64 ps_stage = state + Stages + Pixel * StageSize;
        const u64 vs_shader = Read<u64>(vs_stage + StageShader);
        const u64 ps_shader = Read<u64>(ps_stage + StageShader);
        const u64 vs_code = vs_shader ? Read<u64>(vs_shader + ShaderCode) : 0;
        const u64 ps_code = ps_shader ? Read<u64>(ps_shader + ShaderCode) : 0;
        SyncCaptureTable();
        if (tl_capture_table && vs_code) {
            const CompiledPlan* vs_cp = tl_capture_table->Find(vs_code);
            const CompiledPlan* ps_cp = ps_code ? tl_capture_table->Find(ps_code) : nullptr;
            if (vs_cp && ((ps_code == 0 && vs_cp->fits_compact) ||
                          (ps_cp && BbRenderBoundaryCore::CanPackTwoStages(*vs_cp, *ps_cp)))) {
                u8 val_cursor = 0;
                u8 cb_cursor = 0;
                pending.compact_snap.flags = 0;
                pending.compact_snap.spec_sig[0] = 0;
                pending.compact_snap.spec_sig[1] = 0;
                CaptureCompactStage(vs_stage, 0, *vs_cp, pending.compact_snap, val_cursor, cb_cursor);
                if (ps_cp) {
                    CaptureCompactStage(ps_stage, 1, *ps_cp, pending.compact_snap, val_cursor, cb_cursor);
                } else {
                    pending.compact_snap.plan_id[1] = 0;
                    pending.compact_snap.tex_count[1] = 0;
                    pending.compact_snap.samp_count[1] = 0;
                    pending.compact_snap.cb_count[1] = 0;
                    pending.compact_snap.tex_base[1] = val_cursor;
                    pending.compact_snap.samp_base[1] = val_cursor;
                    pending.compact_snap.cb_base[1] = val_cursor;
                    pending.compact_snap.cb_size_base[1] = cb_cursor;
                }
                pending.compact_snap.values_total = val_cursor;
                pending.compact_snap.cb_size_total = cb_cursor;
                pending.compact_cb_total = cb_cursor;
                pending.compact_plan[0] = vs_cp;
                pending.compact_plan[1] = ps_cp;
                pending.compact_state = state;
                pending.compact_vs_shader = vs_shader;
                pending.compact_ps_shader = ps_shader;
                pending.compact_cbs_resolved = false;
                pending.context = r->rdi;
                pending.compact = true;
                pending.valid = true;
                return;
            }
        }
        pending.compact = false;
        Record& d = pending.record;
        d.method = u32(tag);
        d.compute = false;
        d.shader[Vertex] = vs_code;
        d.shader[Pixel] = ps_code;
        pending.context = r->rdi;
        ReadStage(vs_stage, Vertex, d);
        ReadStage(ps_stage, Pixel, d);
        pending.valid = true;
        return;
    }
    pending.compact = false;
    StartRecord();
    Record& d = pending.record;
    d.method = u32(tag);
    pending.context = r->rdi;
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
        pending.managed_index = 0;
        if (buffer && !Read<u8>(buffer + BufferManaged)) {
            d.index_start = Read<u64>(buffer + BufferAddress) + Read<u32>(state + IndexOffset) + first_index * size;
        } else if (buffer) {
            pending.managed_index = buffer; // its address is asked for at libGnm's draw
            pending.managed_index_offset = Read<u32>(state + IndexOffset) + first_index * size;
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
    pending.valid = true;
}

bool FileAndTagCmdbuf(Pending& p, u64 buffer);

void HandleGnmDraw(u64 buffer, u64 ret_addr) {
    Pending& p = pending;
    if (!p.valid || (!p.compact && p.record.compute)) {
        if (track_stats) {
            gnm_without_method.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    const u64 back = ret_addr - image_base;
    if (!p.compact) {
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
    if (!IsFlatFill()) {
        StartRecord();
    }
    pending.compact = false;
    Record& d = pending.record;
    d.compute = true;
    pending.context = r->rsi;
    const u64 stage = r->rdx + ComputeStage;
    const u64 shader = Read<u64>(stage + StageShader);
    d.shader[0] = shader ? Read<u64>(shader + ShaderCode) : 0;
    ReadStage(stage, 0, d);
    for (u32 i = 0; i < WritableSlots; ++i) {
        d.stage[0].writable[i] = Read<u64>(r->rdx + ComputeWritable + 8 * i);
    }
    pending.valid = true;
}

// libGnm's dispatch after commitCompute: the dispatch takes the compute record (a draw method's
// record is left for its own draw).
void __attribute__((sysv_abi)) OnGnmDispatch(u64, const Core::GuestRegisterSnapshot* r) {
    Pending& p = pending;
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
// The last tag read: its number and where the packet after it starts.
u64 tag_number = 0;
const void* tag_next = nullptr;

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
};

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
    for (u32 k = 0; k < p.num_samplers && k < map.samplers.size(); ++k) {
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
void LearnStage(const Vulkan::PreparedStage& p, const Record& d, int s) {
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
    for (u32 k = 0; k < p.num_samplers; ++k) {
        const u32 hash = SlotHash(&p.sampler_sharps[k], 16);
        std::bitset<16> candidates;
        for (u32 slot = 0; slot < 16; ++slot) {
            candidates[slot] = sampler_hash[slot] == hash;
        }
        ++resources.read[Sampler];
        resources.found[Sampler] += candidates.any();
        if (Narrow(map.samplers, k, candidates, map.started)) {
            map.plan_dirty = true;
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
        LearnStage(p, d, s);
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
constexpr u64 PlanDraws = 256;
using Plans = std::unordered_map<const void*, const CompiledPlan*>;
std::mutex plans_mutex;
// Immutable CompiledPlan objects owned for the lifetime of the process so Program::flat_plan_ptr
// and CaptureTable pointers remain valid without locking or refcounting on hot paths.
std::vector<std::unique_ptr<CompiledPlan>> plans_archive;
std::vector<u64> invalidated_capture_ids;
std::shared_ptr<const Plans> published_plans;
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
} flat_tally;
// The GPU thread's record of the draw it is drawing (ObserveDraw, flat mode).
Record gpu_record;
CompactFlatSnapshot gpu_compact;
bool gpu_has_record = false;
bool gpu_has_compact = false;

// Buffer candidates that are all writable resources: the object holds the whole V#.
bool WritableOnly(const std::bitset<BufferSlots>& bits) {
    for (u32 c = 0; c < ConstantBufferSlots; ++c) {
        if (bits[c]) {
            return false;
        }
    }
    return bits.any();
}

template <typename T>
bool FillOpOffsets(const Shader::SharpFetch<T>& fetch, u32 max_dwords, u32 flat_size, PlanOp& op) {
    op.load_mask = 0;
    op.dword_count = u8(max_dwords);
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
    bool fits_compact = !map.code_addresses.empty();

    for (u32 k = 0; k < info.images.size(); ++k) {
        const auto& bits = map.images[k];
        PlanOp op{};
        op.kind = PlanOpKind::Image;
        if (!FillOpOffsets(info.images[k].sharp_fetch, 8u, flat_size, op)) {
            return nullptr;
        }
        op.cand_offset = u16(plan->candidates.size());
        for (u32 slot = 0; slot < ImageSlots; ++slot) {
            if (!bits[slot]) {
                continue;
            }
            plan->candidates.push_back(u8(slot));
            u8 cidx = 0;
            if (fits_compact && slot < StageTextureSlots &&
                BbRenderBoundaryCore::AddUniqueCapSlot(plan->cap_tex_slots, u8(slot), StageTextureSlots, cidx)) {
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

    for (u32 k = 0; k < info.samplers.size(); ++k) {
        const auto& bits = map.samplers[k];
        PlanOp op{};
        op.kind = PlanOpKind::Sampler;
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

    for (u32 k = 0; k < info.buffers.size(); ++k) {
        const auto& bits = map.buffers[k];
        if (info.buffers[k].IsSpecial() || bits.all()) {
            continue;
        }
        if (WritableOnly(bits)) {
            fits_compact = false;
            PlanOp op{};
            op.kind = PlanOpKind::WritableBuf;
            if (!FillOpOffsets(info.buffers[k].sharp_fetch, 4u, flat_size, op)) {
                return nullptr;
            }
            op.cand_offset = u16(plan->candidates.size());
            for (u32 w = 0; w < WritableSlots; ++w) {
                if (!bits[ConstantBufferSlots + w]) {
                    continue;
                }
                plan->candidates.push_back(u8(w));
                plan->compact_cands.push_back(0);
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
        PlanOp op{};
        op.kind = PlanOpKind::ConstBuffer;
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

    const u32 cap_total = u32(plan->cap_tex_slots.size() + plan->cap_samp_slots.size() + plan->cap_cb_slots.size());
    if (fits_compact && cap_total <= MaxCompactValues && plan->cap_cb_slots.size() <= MaxCompactCbSizes) {
        plan->fits_compact = true;
        plan->cap_tex_count = u8(plan->cap_tex_slots.size());
        plan->cap_samp_count = u8(plan->cap_samp_slots.size());
        plan->cap_cb_count = u8(plan->cap_cb_slots.size());
    }
    bool all_single = true;
    for (const PlanOp& op : plan->ops) {
        if (op.cand_count != 1) {
            all_single = false;
            break;
        }
    }
    plan->all_single_cand = all_single;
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
    plan->safe_to_bypass =
        plan->fits_compact && has_walker && ud_clean && readconst_clean && fmask_clean && !has_flatbuf_special;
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
        for (const auto& bits : map.images) {
            images = images && bits.any();
        }
        for (const auto& bits : map.samplers) {
            samplers = samplers && bits.any();
        }
        for (u32 k = 0; k < map.buffers.size(); ++k) {
            const auto& bits = map.buffers[k];
            const bool known = k < map.buffer_raw_known.size() && map.buffer_raw_known[k];
            buffers = buffers && (bits.all() || bits.any());
            raw = raw && (bits.all() || !bits.any() || known || WritableOnly(bits));
        }
        const bool complete = images && samplers && buffers && raw;
        why.image += !images;
        why.sampler += !samplers;
        why.buffer += !buffers;
        why.buffer_raw += !raw;
        if (!complete) {
            continue;
        }
        const CompiledPlan* compiled = nullptr;
        if (prev && (IsFlatFill() || !map.plan_dirty)) {
            const auto existing = prev->find(key.first);
            if (existing != prev->end()) {
                compiled = existing->second;
            }
        }
        if (!compiled) {
            const auto* prog = static_cast<const Vulkan::Program*>(key.first);
            if (!prog) {
                continue;
            }
            auto owned = CompilePlan(prog, map);
            if (!owned) {
                continue;
            }
            compiled = owned.get();
            plans_archive.push_back(std::move(owned));
        }
        map.plan_dirty = false;
        plans->emplace(key.first, compiled);
        if (compiled->fits_compact && !IsCaptureInvalidatedLocked(compiled->capture_id)) {
            for (const u64 addr : map.code_addresses) {
                capture->Insert(addr, compiled);
            }
        }
    }
    incomplete = why;
    published_plans = std::move(plans);
    published_capture_table = std::move(capture);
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

void SyncCaptureTable() {
    const u64 generation = plans_generation.load(std::memory_order_acquire);
    if (generation != tl_capture_gen) {
        std::scoped_lock lock{plans_mutex};
        tl_capture_table = published_capture_table;
        tl_capture_gen = generation;
    }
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
            std::span<const u32>(info.user_data.data(), info.user_data.size()))) {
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
                        "unsafe_plans[ud=%llu rc=%llu fmask=%llu flatbuf=%llu]\n",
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
                        static_cast<unsigned long long>(bypass_tally.unsafe_flatbuf.load()));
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
            prev_learn_plan[s]->AddKnownSig(prev_learn_sig[s]);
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
    const bool ok = worker_has_compact
                        ? BbRenderBoundaryCore::FillFromCompact(
                              *plan, worker_compact, s,
                              std::span<const u32>(info.user_data.data(), info.user_data.size()),
                              info.flattened_ud_buf)
                        : FillFromCompiled(*plan, worker_record.stage[s], info, info.flattened_ud_buf);
    if (!ok) {
        if (worker_has_compact && worker_compact.plan_id[s] != plan->capture_id) {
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
    const bool ok =
        plan && (gpu_has_compact
                     ? BbRenderBoundaryCore::FillFromCompact(
                           *plan, gpu_compact, s,
                           std::span<const u32>(info.user_data.data(), info.user_data.size()),
                           info.flattened_ud_buf)
                     : FillFromCompiled(*plan, gpu_record.stage[s], info, info.flattened_ud_buf));
    if (!ok) {
        if (plan && gpu_has_compact && gpu_compact.plan_id[s] != plan->capture_id) {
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
    if (IsBypassMode() && gpu_has_compact && (s == 0 || s == 1) && gpu_compact.spec_sig[s] &&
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
    CommitPrevLearnSigs();
    if (track_stats) {
        ++compute_tally.packets;
    }
    if (!compute_hooks_installed) {
        gpu_compute_has_record = false;
        return;
    }
    gpu_compute_has_record = packet == tag_next &&
                             (flat_overflow_slots ? FindFlatOverflow(tag_number, gpu_compute_record)
                                                  : Find(tag_number, gpu_compute_record)) &&
                             gpu_compute_record.compute;
    if (track_stats) {
        compute_tally.found += gpu_compute_has_record;
    }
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
    if (!info.srt_info.walker_func) {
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
        if (!FillFromCompiled(*plan, gpu_compute_record.stage[0], info, info.flattened_ud_buf)) {
            if (track_stats) {
                ++compute_tally.failed;
            }
            return false;
        }
        if (track_stats) {
            ++compute_tally.filled;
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
    const bool ok = gpu_has_compact
                        ? BbRenderBoundaryCore::FillFromCompact(
                              *plan, gpu_compact, s,
                              std::span<const u32>(info.user_data.data(), info.user_data.size()),
                              info.flattened_ud_buf)
                        : FillFromCompiled(*plan, gpu_record.stage[s], info, info.flattened_ud_buf);
    if (!ok) {
        if (gpu_has_compact && gpu_compact.plan_id[s] != plan->capture_id) {
            InvalidateCaptureMismatch(*plan, gpu_compact, s);
        }
        if (track_stats) {
            flat_tally.failed.fetch_add(1, std::memory_order_relaxed);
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
    if (IsBypassMode() && gpu_has_compact && (s == 0 || s == 1) && gpu_compact.spec_sig[s] &&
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
        LearnStage(p, d, s);
        auto it = slot_maps.find({p.program, 0});
        if (it != slot_maps.end() && it->second.draws >= PlanDraws && !it->second.has_plan) {
            it->second.has_plan = true;
            plans_dirty.store(true, std::memory_order_release);
        }
    }
}

void LearnGpuStage(const void* program, Shader::Info& info, Shader::HwStage stage) {
    const bool is_compute = stage == Shader::HwStage::Compute;
    if (!is_compute && (flat_mode == FlatOff || !info.srt_info.walker_func)) {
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
        if (!gpu_has_record || gpu_has_compact) {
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
        samplers.push_back(res.GetSharp(info));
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
    if (it != slot_maps.end() && it->second.draws >= PlanDraws && !it->second.has_plan) {
        it->second.has_plan = true;
        plans_dirty.store(true, std::memory_order_release);
    }
}

void ClearGpuDraw() {
    CommitPrevLearnSigs();
    gpu_has_record = false;
    gpu_has_compact = false;
}

void ClearGpuCompute() {
    gpu_compute_has_record = false;
}

void NoteTag(const void* nop) {
    tag_number = static_cast<const u32*>(nop)[2];
    tag_next = static_cast<const u32*>(nop) + 3;
}

void ObserveDraw(const void* packet, const AmdGpu::Regs& regs, bool indexed, u32 index_offset, bool indirect,
                 const Vulkan::PreparedDraw* prepared, u64 reg_checksum) {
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
                 std::strcmp(env, "bypass") != 0)) {
        return;
    }
    const char* census = std::getenv("BB_DRAW_CENSUS");
    if (census && census[0] == '1') {
        std::printf("Render boundary: not with BB_DRAW_CENSUS=1 (the same hooks)\n");
        return;
    }
    const bool want_bypass = std::strcmp(env, "bypass") == 0;
    const bool want_flat_fill = want_bypass || std::strcmp(env, "flat") == 0;
    const char* rs = std::getenv("BB_RENDER_BOUNDARY_STATS");
    const char* fs = std::getenv("BB_FRAME_STATS");
    if (rs && rs[0]) {
        report_stats = rs[0] != '0';
    } else {
        report_stats = (fs && fs[0] && fs[0] != '0');
    }
    track_stats = report_stats || !want_flat_fill;
    // Keep compute hooks identical whether BB_RENDER_BOUNDARY_STATS is on or off (print-only flag).
    // In flat/bypass modes, skip the 3 compute hooks by default to avoid trampoline overhead on
    // direct SurfaceOps dispatches (they keep the walker path); BB_RENDER_BOUNDARY_COMPUTE=1 enables them.
    const char* compute_env = std::getenv("BB_RENDER_BOUNDARY_COMPUTE");
    const bool hook_compute = !want_flat_fill || (compute_env && compute_env[0] == '1');

    image_base = reinterpret_cast<u64>(image);
    if (!want_flat_fill) {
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
    int installed = 0, wanted = 0, native_draws = 0;
    for (u32 m = 0; m < Methods; ++m, ++wanted) {
        installed += install(method_offsets[m], m, OnMethod);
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
    bool bypass_active = false;
    if (want_bypass && installed == wanted) {
        const u64 vb_hash = fnv1a_range(CommitVertexBuffers, CommitVertexBuffersSize);
        const u64 cg_hash = fnv1a_range(CommitGraphicsVsPsOffset, CommitGraphicsVsPsSize);
        if (vb_hash == CommitVertexBuffersFnv1a && cg_hash == CommitGraphicsVsPsFnv1a) {
            if (Core::InstallGuestCodeHookGprOnly(image + CommitVertexBuffers, std::span<const u8>(r15),
                                                  CommitVbTag, OnCommitVertexBuffers)) {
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
    if (observing && native_draws > 0) {
        runtime_gnm_native_set_draw_hook(OnNativeGnmDraw);
    }
    take_mesh_draws = observing && std::strcmp(env, "mesh") == 0;
    flat_mode = !observing ? FlatOff : bypass_active ? FlatBypass : want_flat_fill ? FlatFill
              : std::strcmp(env, "flat-check") == 0 ? FlatCheck : FlatOff;
    if (IsFlatFill()) {
        compact_slots = new CompactFlatSlot[BbRenderBoundaryCore::CompactSlots]();
        flat_overflow_slots = new FlatOverflowSlot[BbRenderBoundaryCore::CompactSlots]();
    } else if (!slots) {
        slots = new Slot[Slots]();
    }
    std::printf("Render boundary: observing draws%s (%d of %d hooks, %d native GNM draws%s)\n",
                take_mesh_draws ? ", mesh draws' resources from the draw state"
                                : bypass_active ? ", commitGraphics VS+PS bypass enabled" : "",
                installed, wanted, native_draws, bypass_active ? ", +1 commitVertexBuffers" : "");
    last_report = NowMs();
}

} // namespace BbRenderBoundary
