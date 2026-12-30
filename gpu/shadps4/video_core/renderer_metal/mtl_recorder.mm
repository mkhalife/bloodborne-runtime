// SPDX-License-Identifier: GPL-2.0-or-later
// The render adapter's Metal command stream (mtl_recorder.h).

#include <cstdio>
#include <cstring>

#include <boost/container/static_vector.hpp>

#include "video_core/renderer_backend/pipeline.h"
#include "video_core/renderer_metal/mtl_frame.h"
#include "video_core/renderer_metal/mtl_recorder.h"
#include "video_core/renderer_metal/mtl_shadow.h"
#include "video_core/renderer_metal/mtl_vk_layer.h"
#include "video_core/renderer_vulkan/vk_backend_device.h"
#include "video_core/renderer_vulkan/vk_breadcrumbs.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_resource_backend.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Metal {
namespace {

namespace Backend = VideoCore::Backend;

/// What CommitDrawState hands the encoder: the changed fields of the draw state.
/// Viewports and scissors live out-of-line in the enclosing RecordChunk arena.
struct DrawStateDelta {
    enum Bit : u32 {
        Viewports = 1u << 0,
        Scissors = 1u << 1,
        DepthTest = 1u << 2,
        DepthWrite = 1u << 3,
        DepthCompare = 1u << 4,
        DepthBiasEnable = 1u << 5,
        DepthBias = 1u << 6,
        StencilTest = 1u << 7,
        FrontOps = 1u << 8,
        BackOps = 1u << 9,
        FrontReference = 1u << 10,
        BackReference = 1u << 11,
        FrontWriteMask = 1u << 12,
        BackWriteMask = 1u << 13,
        FrontCompareMask = 1u << 14,
        BackCompareMask = 1u << 15,
        RasterizerDiscard = 1u << 16,
        CullMode = 1u << 17,
        FrontFace = 1u << 18,
        BlendConstants = 1u << 19,
    };
    u32 bits{};
    u16 viewport_count{};
    u16 scissor_count{};
    const Backend::Viewport* viewports{};
    const Backend::Rect2D* scissors{};
    Backend::CompareOp depth_compare{};
    Backend::CullMode cull_mode{};
    Backend::FrontFace front_face{};
    float depth_bias[3]{};
    Backend::StencilOps front_ops{}, back_ops{};
    u32 front_reference{}, back_reference{}, front_write_mask{}, back_write_mask{};
    u32 front_compare_mask{}, back_compare_mask{};
    std::array<float, 4> blend_constants{};
    u8 depth_test : 1{};
    u8 depth_write : 1{};
    u8 depth_bias_enable : 1{};
    u8 stencil_test : 1{};
    u8 rasterizer_discard : 1{};
};
static_assert(sizeof(DrawStateDelta) <= 128, "DrawStateDelta should stay compact");

void SetFace(MetalFrame::Owned::Face& face, const Backend::StencilOps& ops) {
    face.fail = static_cast<VkStencilOp>(ops.fail_op);
    face.pass = static_cast<VkStencilOp>(ops.pass_op);
    face.depth_fail = static_cast<VkStencilOp>(ops.depth_fail_op);
    face.compare = static_cast<VkCompareOp>(ops.compare_op);
}

/// The encoder's side of the draw state (as the layer's vkCmdSet* encodings set it).
void Apply(MetalFrame::Owned& o, const DrawStateDelta& d) {
    using B = DrawStateDelta;
    if (d.bits & B::Viewports) {
        static_assert(sizeof(Backend::Viewport) == sizeof(VkViewport));
        MetalFrame::SetViewports(o, d.viewport_count,
                                 reinterpret_cast<const VkViewport*>(d.viewports));
    }
    if (d.bits & B::Scissors) {
        static_assert(sizeof(Backend::Rect2D) == sizeof(VkRect2D));
        MetalFrame::SetScissors(o, d.scissor_count,
                                reinterpret_cast<const VkRect2D*>(d.scissors));
    }
    if (d.bits & B::DepthTest) {
        o.depth_test = d.depth_test != 0;
        o.ds_dirty = true;
    }
    if (d.bits & B::DepthWrite) {
        o.depth_write = d.depth_write != 0;
        o.ds_dirty = true;
    }
    if (d.bits & B::DepthCompare) {
        o.depth_compare = static_cast<VkCompareOp>(d.depth_compare);
        o.ds_dirty = true;
    }
    if (d.bits & B::DepthBiasEnable) {
        o.depth_bias_enable = d.depth_bias_enable != 0;
        o.ds_dirty = true;
    }
    if (d.bits & B::DepthBias) {
        std::copy_n(d.depth_bias, 3, o.depth_bias);
        o.ds_dirty = true;
    }
    if (d.bits & B::StencilTest) {
        o.stencil_test = d.stencil_test != 0;
        o.ds_dirty = true;
    }
    if (d.bits & B::FrontOps) {
        SetFace(o.front, d.front_ops);
        o.ds_dirty = true;
    }
    if (d.bits & B::BackOps) {
        SetFace(o.back, d.back_ops);
        o.ds_dirty = true;
    }
    if (d.bits & B::FrontReference) {
        o.front.reference = d.front_reference;
        o.ds_dirty = true;
    }
    if (d.bits & B::BackReference) {
        o.back.reference = d.back_reference;
        o.ds_dirty = true;
    }
    if (d.bits & B::FrontWriteMask) {
        o.front.write_mask = d.front_write_mask;
        o.ds_dirty = true;
    }
    if (d.bits & B::BackWriteMask) {
        o.back.write_mask = d.back_write_mask;
        o.ds_dirty = true;
    }
    if (d.bits & B::FrontCompareMask) {
        o.front.compare_mask = d.front_compare_mask;
        o.ds_dirty = true;
    }
    if (d.bits & B::BackCompareMask) {
        o.back.compare_mask = d.back_compare_mask;
        o.ds_dirty = true;
    }
    if (d.bits & B::RasterizerDiscard) o.rasterizer_discard = d.rasterizer_discard != 0;
    if (d.bits & B::CullMode) o.cull_mode = static_cast<VkCullModeFlags>(d.cull_mode);
    if (d.bits & B::FrontFace) o.front_face = static_cast<VkFrontFace>(d.front_face);
    if (d.bits & B::BlendConstants) {
        std::copy_n(d.blend_constants.data(), 4, o.blend_constants);
        o.ds_dirty = true;
    }
}

struct OwnedCache {
    VkCommandBuffer cb{VK_NULL_HANDLE};
    MetalFrame::Owned* owned{nullptr};
    u64 release_gen{~0ull};
    u32 pool_depth{0};

    void Invalidate() noexcept {
        cb = VK_NULL_HANDLE;
        owned = nullptr;
        release_gen = ~0ull;
    }
};
thread_local OwnedCache g_owned_cache{};

MetalFrame::Owned* EncoderWithCache(vk::CommandBuffer cmdbuf, OwnedCache& cache) {
    const VkCommandBuffer cb = static_cast<VkCommandBuffer>(cmdbuf);
    const u64 gen = MetalLayer::OwnedGeneration();
    if (cache.owned && cache.cb == cb && cache.release_gen == gen) {
        return cache.owned;
    }
    auto* o = MetalLayer::OwnedFor(cb);
    if (!o) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            std::printf("Metal recorder: a command buffer the Metal frame does not own (skipped)\n");
        }
        return nullptr;
    }
    cache.cb = cb;
    cache.owned = o;
    cache.release_gen = gen;
    return o;
}

MetalFrame::Owned* Encoder(vk::CommandBuffer cmdbuf) {
    return EncoderWithCache(cmdbuf, g_owned_cache);
}

/// Runs `encode(owned)` as the layer runs its encodings: counted, relying on the recorder
/// thread's per-chunk autorelease pool when active (or pushing a local one for direct callers).
template <typename F>
void Encode(vk::CommandBuffer cmdbuf, F&& encode) {
    OwnedCache& cache = g_owned_cache;
    if (auto* o = EncoderWithCache(cmdbuf, cache)) {
        ++o->commands;
        if (cache.pool_depth > 0) {
            encode(*o);
        } else {
            @autoreleasepool {
                encode(*o);
            }
        }
    }
}

VkBuffer AsBuffer(u64 native) {
    return reinterpret_cast<VkBuffer>(native);
}
VkPipeline AsPipeline(u64 native) {
    return reinterpret_cast<VkPipeline>(native);
}

namespace {
struct PassDiag {
    bool in_pass = false;
    bool saw_normal = false;
    bool saw_barrier = false;
    bool saw_dispatch = false;
    bool saw_transfer = false;
    bool saw_indirect = false;
    bool saw_geom = false;
    bool saw_tess = false;
    u64 passes = 0, passes_with_tess = 0;
    u64 tess_draws = 0, tess_clean = 0, tess_after_normal = 0;
    u64 tess_after_barrier = 0, tess_after_dispatch = 0, tess_after_transfer = 0;
    u64 tess_after_indirect = 0, tess_after_geom = 0;
    u64 barriers_in_pass = 0, dispatches_in_pass = 0, transfers_in_pass = 0;
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
};
PassDiag g_pass_diag;

inline bool TessDiagOn() {
    static const bool on = [] {
        const char* env = std::getenv("BB_TESS_DIAG");
        return env && env[0] == '1';
    }();
    return on;
}

void PassDiagReport() {
    if (!TessDiagOn()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - g_pass_diag.since < std::chrono::seconds(5)) return;
    const double s = std::chrono::duration<double>(now - g_pass_diag.since).count();
    g_pass_diag.since = now;
    std::printf("[PassDiag] /s: passes %.1f (with_tess %.1f), tess %.1f (clean %.1f "
                "after_norm %.1f after_bar %.1f after_disp %.1f after_xfer %.1f after_ind %.1f "
                "after_geo %.1f), in_pass: bar %.1f disp %.1f xfer %.1f\n",
                g_pass_diag.passes / s, g_pass_diag.passes_with_tess / s,
                g_pass_diag.tess_draws / s, g_pass_diag.tess_clean / s,
                g_pass_diag.tess_after_normal / s, g_pass_diag.tess_after_barrier / s,
                g_pass_diag.tess_after_dispatch / s, g_pass_diag.tess_after_transfer / s,
                g_pass_diag.tess_after_indirect / s, g_pass_diag.tess_after_geom / s,
                g_pass_diag.barriers_in_pass / s, g_pass_diag.dispatches_in_pass / s,
                g_pass_diag.transfers_in_pass / s);
    g_pass_diag.passes = g_pass_diag.passes_with_tess = 0;
    g_pass_diag.tess_draws = g_pass_diag.tess_clean = g_pass_diag.tess_after_normal = 0;
    g_pass_diag.tess_after_barrier = g_pass_diag.tess_after_dispatch = 0;
    g_pass_diag.tess_after_transfer = g_pass_diag.tess_after_indirect = g_pass_diag.tess_after_geom = 0;
    g_pass_diag.barriers_in_pass = g_pass_diag.dispatches_in_pass = g_pass_diag.transfers_in_pass = 0;
}

bool HoistTessEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("BB_HOIST_TESS");
        return !(env && env[0] == '0');
    }();
    return on;
}

bool HoistTessAllPasses() {
    static const bool all = [] {
        const char* env = std::getenv("BB_HOIST_TESS_ALL");
        return env && env[0] == '1';
    }();
    return all;
}

/// Compact pass-shape signature (resolution + attachment formats + count). Only pass shapes
/// previously observed to contain a tessellated draw enter the defer/hoist path.
u64 PassShapeKey(const MetalFrame::Owned& o) {
    u64 h = (u64(o.target_width) << 32) | u64(o.target_height);
    h ^= 0x9e3779b97f4a7c15ull;
    MTLRenderPassDescriptor* rp = o.pass;
    if (rp) {
        u64 fmts = 0;
        for (u32 i = 0; i < 8; ++i) {
            id<MTLTexture> tex = rp.colorAttachments[i].texture;
            if (tex) {
                fmts = fmts * 1315423911ull + u64(tex.pixelFormat) + (u64(i + 1) << 16);
            }
        }
        if (id<MTLTexture> dtex = rp.depthAttachment.texture) {
            fmts ^= (u64(dtex.pixelFormat) * 0xbf58476d1ce4e5b9ull);
        }
        h ^= fmts;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h ? h : 1;
}

constexpr size_t kTessShapeSlots = 64;
std::array<std::atomic<u64>, kTessShapeSlots> g_tess_shapes{};

bool IsKnownTessPassShape(const MetalFrame::Owned& o) {
    if (HoistTessAllPasses()) {
        return true;
    }
    const u64 key = PassShapeKey(o);
    const size_t start = size_t(key) & (kTessShapeSlots - 1);
    for (size_t i = 0; i < kTessShapeSlots; ++i) {
        const u64 slot = g_tess_shapes[(start + i) & (kTessShapeSlots - 1)].load(
            std::memory_order_relaxed);
        if (slot == key) {
            return true;
        }
        if (slot == 0) {
            return false;
        }
    }
    return false;
}

void RecordTessPassShape(const MetalFrame::Owned& o) {
    if (!HoistTessEnabled() || !o.pass) {
        return;
    }
    const u64 key = PassShapeKey(o);
    const size_t start = size_t(key) & (kTessShapeSlots - 1);
    for (size_t i = 0; i < kTessShapeSlots; ++i) {
        auto& slot = g_tess_shapes[(start + i) & (kTessShapeSlots - 1)];
        const u64 cur = slot.load(std::memory_order_relaxed);
        if (cur == key) {
            return;
        }
        if (cur == 0) {
            u64 expected = 0;
            slot.compare_exchange_strong(expected, key, std::memory_order_relaxed);
            return;
        }
    }
}

struct HoistStats {
    std::atomic<u64> passes_deferred{}, passes_with_hoist{}, flushes{};
    std::atomic<u64> replay_draws{}, replay_tess{}, fallback_tess{};
    std::atomic<u64> block_barrier{}, block_dispatch{}, block_xfer{}, block_indirect{},
        block_geom{}, block_other{};
    std::atomic<u64> skip_no_tess_passes{};
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    std::mutex mu;
};
HoistStats g_hoist_stats;

void MaybeReportHoistStats() {
    if (!TessDiagOn()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - g_hoist_stats.since < std::chrono::seconds(5)) return;
    std::unique_lock lk{g_hoist_stats.mu, std::try_to_lock};
    if (!lk || now - g_hoist_stats.since < std::chrono::seconds(5)) return;
    const double s = std::chrono::duration<double>(now - g_hoist_stats.since).count();
    g_hoist_stats.since = now;
    std::printf("[TessHoist] /s: enabled=%d deferred_passes %.1f (with_hoist %.1f), flushes %.1f, "
                "replay_draws %.1f, replay_tess %.1f, fallback_tess %.1f, "
                "blocks(bar:%.1f disp:%.1f xfer:%.1f ind:%.1f geo:%.1f oth:%.1f)\n",
                HoistTessEnabled() ? 1 : 0,
                g_hoist_stats.passes_deferred.exchange(0) / s,
                g_hoist_stats.passes_with_hoist.exchange(0) / s,
                g_hoist_stats.flushes.exchange(0) / s,
                g_hoist_stats.replay_draws.exchange(0) / s,
                g_hoist_stats.replay_tess.exchange(0) / s,
                g_hoist_stats.fallback_tess.exchange(0) / s,
                g_hoist_stats.block_barrier.exchange(0) / s,
                g_hoist_stats.block_dispatch.exchange(0) / s,
                g_hoist_stats.block_xfer.exchange(0) / s,
                g_hoist_stats.block_indirect.exchange(0) / s,
                g_hoist_stats.block_geom.exchange(0) / s,
                g_hoist_stats.block_other.exchange(0) / s);
}

struct DeferPass {
    enum class OpKind : u8 {
        BindPipeline,
        PushConstants,
        PushDescriptors,
        BindVertexBuffers,
        BindIndexBuffer,
        DrawState,
        Draw,
        DrawIndexed,
        HoistedTessDraw,
    };
    struct Op {
        OpKind kind;
        u32 a{}, b{}, c{}, d{};
        s32 e{};
    };
    struct SavedPipeline {
        std::shared_ptr<const MetalShadow::GraphicsEntry> graphics;
        VkPipeline handle{VK_NULL_HANDLE};
        u64 gen{~0ull};
    };
    struct SavedIndex {
        id<MTLBuffer> buffer;
        u64 offset{};
        VkIndexType type{VK_INDEX_TYPE_UINT16};
    };
    struct SavedDrawState {
        DrawStateDelta delta;
        u32 vp_start{}, vp_count{};
        u32 sc_start{}, sc_count{};
    };
    struct StartSnap {
        std::shared_ptr<const MetalShadow::GraphicsEntry> graphics;
        VkPipeline last_graphics_handle{VK_NULL_HANDLE};
        u64 last_graphics_gen{~0ull};
        bool graphics_bound{};
        std::array<u8, 256> push{};
        MetalFrame::BindingMap bindings;
        std::array<MetalFrame::Owned::VertexBuffer, 32> vertex_buffers{};
        id<MTLBuffer> index_buffer;
        u64 index_offset{};
        VkIndexType index_type{VK_INDEX_TYPE_UINT16};
        std::vector<VkViewport> viewports;
        std::vector<VkRect2D> scissors;
        VkCullModeFlags cull_mode{};
        VkFrontFace front_face{};
        bool depth_test{}, depth_write{}, stencil_test{}, depth_bias_enable{}, rasterizer_discard{};
        VkCompareOp depth_compare{};
        MetalFrame::Owned::Face front, back;
        float depth_bias[3]{};
        float blend_constants[4]{};
        bool last_draw_tess{};
    };

    bool active = false;
    bool blocked = false;
    bool has_tess = false;
    StartSnap start;
    std::vector<Op> ops;
    std::vector<SavedPipeline> pipelines;
    std::vector<u8> push_bytes;
    std::vector<std::pair<u32, MetalFrame::BindingElements>> desc_writes;
    std::vector<MetalFrame::Owned::VertexBuffer> vbs;
    std::vector<SavedIndex> ibs;
    std::vector<SavedDrawState> states;
    std::vector<Backend::Viewport> viewports;
    std::vector<Backend::Rect2D> scissors;
    std::vector<MetalFrame::HoistedTessSlice> tess_slices;

    void Clear() {
        has_tess = false;
        ops.clear();
        pipelines.clear();
        push_bytes.clear();
        desc_writes.clear();
        vbs.clear();
        ibs.clear();
        states.clear();
        viewports.clear();
        scissors.clear();
        tess_slices.clear();
        start = {};
    }

    void CaptureStart(const MetalFrame::Owned& o) {
        start.graphics = o.graphics;
        start.last_graphics_handle = o.last_graphics_handle;
        start.last_graphics_gen = o.last_graphics_gen;
        start.graphics_bound = o.graphics_bound;
        start.push = o.push;
        start.bindings = o.graphics_bindings;
        start.vertex_buffers = o.vertex_buffers;
        start.index_buffer = o.index_buffer;
        start.index_offset = o.index_offset;
        start.index_type = o.index_type;
        start.viewports = o.viewports;
        start.scissors = o.scissors;
        start.cull_mode = o.cull_mode;
        start.front_face = o.front_face;
        start.depth_test = o.depth_test;
        start.depth_write = o.depth_write;
        start.stencil_test = o.stencil_test;
        start.depth_bias_enable = o.depth_bias_enable;
        start.rasterizer_discard = o.rasterizer_discard;
        start.depth_compare = o.depth_compare;
        start.front = o.front;
        start.back = o.back;
        std::copy_n(o.depth_bias, 3, start.depth_bias);
        std::copy_n(o.blend_constants, 4, start.blend_constants);
        start.last_draw_tess = o.last_draw_tess;
    }

    void RestoreStart(MetalFrame::Owned& o) {
        o.graphics = std::move(start.graphics);
        o.last_graphics_handle = start.last_graphics_handle;
        o.last_graphics_gen = start.last_graphics_gen;
        o.graphics_bound = start.graphics_bound;
        o.push = start.push;
        o.graphics_bindings = std::move(start.bindings);
        o.vertex_buffers = std::move(start.vertex_buffers);
        o.index_buffer = start.index_buffer;
        o.index_offset = start.index_offset;
        o.index_type = start.index_type;
        o.viewports = std::move(start.viewports);
        o.scissors = std::move(start.scissors);
        o.cull_mode = start.cull_mode;
        o.front_face = start.front_face;
        o.depth_test = start.depth_test;
        o.depth_write = start.depth_write;
        o.stencil_test = start.stencil_test;
        o.depth_bias_enable = start.depth_bias_enable;
        o.rasterizer_discard = start.rasterizer_discard;
        o.depth_compare = start.depth_compare;
        o.front = start.front;
        o.back = start.back;
        std::copy_n(start.depth_bias, 3, o.depth_bias);
        std::copy_n(start.blend_constants, 4, o.blend_constants);
        o.last_draw_tess = start.last_draw_tess;
        o.viewports_dirty = true;
        o.scissors_dirty = true;
        o.last_scissor_empty = false;
        o.cache.vs_push_dirty = true;
        o.cache.fs_push_dirty = true;
        o.stage_bindings_dirty |= 0x3u;
        o.ds_dirty = true;
        o.vb_dirty = true;
    }
};

constexpr size_t kDeferFreeListCap = 4;
std::mutex g_defer_mu;
std::unordered_map<MetalFrame::Owned*, DeferPass> g_defer_map;
std::vector<DeferPass> g_defer_free_list;

DeferPass* FindDefer(MetalFrame::Owned& o) {
    if (!o.defer_active) {
        return nullptr;
    }
    std::scoped_lock lk{g_defer_mu};
    auto it = g_defer_map.find(&o);
    return it == g_defer_map.end() ? nullptr : &it->second;
}

void BeginDefer(MetalFrame::Owned& o) {
    if (!HoistTessEnabled() || !o.pass || o.render || !IsKnownTessPassShape(o)) {
        return;
    }
    std::scoped_lock lk{g_defer_mu};
    auto it = g_defer_map.find(&o);
    if (it == g_defer_map.end()) {
        if (!g_defer_free_list.empty()) {
            DeferPass pooled = std::move(g_defer_free_list.back());
            g_defer_free_list.pop_back();
            it = g_defer_map.emplace(&o, std::move(pooled)).first;
        } else {
            it = g_defer_map.emplace(&o, DeferPass{}).first;
        }
        o.defer_entry_present = true;
    }
    DeferPass& d = it->second;
    d.Clear();
    d.active = true;
    d.blocked = false;
    o.defer_active = true;
    d.CaptureStart(o);
    ++g_hoist_stats.passes_deferred;
}

enum class FlushReason : u8 { EndPass, Barrier, Dispatch, Transfer, Indirect, Geometry, Other };

void FlushDeferImpl(MetalFrame::Owned& o, FlushReason reason, bool block_rest_of_pass) {
    if (!o.defer_active) {
        return;
    }
    DeferPass local;
    {
        std::scoped_lock lk{g_defer_mu};
        auto it = g_defer_map.find(&o);
        if (it == g_defer_map.end()) {
            o.defer_active = false;
            return;
        }
        DeferPass& d = it->second;
        if (block_rest_of_pass) {
            d.blocked = true;
        }
        if (!d.active) {
            o.defer_active = false;
            return;
        }
        d.active = false;
        o.defer_active = false;
        // Swap out vectors so replay never holds g_defer_mu and keeps capacity.
        local = std::move(d);
        d.Clear();
    }
    ++g_hoist_stats.flushes;
    if (local.has_tess) {
        ++g_hoist_stats.passes_with_hoist;
    } else if (block_rest_of_pass) {
        switch (reason) {
        case FlushReason::Barrier: ++g_hoist_stats.block_barrier; break;
        case FlushReason::Dispatch: ++g_hoist_stats.block_dispatch; break;
        case FlushReason::Transfer: ++g_hoist_stats.block_xfer; break;
        case FlushReason::Indirect: ++g_hoist_stats.block_indirect; break;
        case FlushReason::Geometry: ++g_hoist_stats.block_geom; break;
        case FlushReason::Other: ++g_hoist_stats.block_other; break;
        case FlushReason::EndPass: break;
        }
    }
    if (!local.ops.empty()) {
        local.RestoreStart(o);
        std::vector<MetalFrame::HoistedTessSlice> tmp_slices;
        for (const DeferPass::Op& op : local.ops) {
            switch (op.kind) {
            case DeferPass::OpKind::BindPipeline: {
                auto& sp = local.pipelines[op.a];
                o.graphics = std::move(sp.graphics);
                o.last_graphics_handle = sp.handle;
                o.last_graphics_gen = sp.gen;
                o.graphics_bound = true;
                o.stage_bindings_dirty |= 0x3u;
                o.ds_dirty = true;
                o.vb_dirty = true;
                break;
            }
            case DeferPass::OpKind::PushConstants: {
                MetalFrame::PushConstants(o, op.a, op.b, local.push_bytes.data() + op.c);
                break;
            }
            case DeferPass::OpKind::PushDescriptors: {
                for (u32 i = 0; i < op.b; ++i) {
                    auto& dw = local.desc_writes[op.a + i];
                    o.graphics_bindings[dw.first].elements = std::move(dw.second);
                }
                o.stage_bindings_dirty |= 0x3u;
                break;
            }
            case DeferPass::OpKind::BindVertexBuffers: {
                for (u32 i = 0; i < op.b && op.a + i < o.vertex_buffers.size(); ++i) {
                    o.vertex_buffers[op.a + i] = std::move(local.vbs[op.c + i]);
                }
                o.vb_dirty = true;
                break;
            }
            case DeferPass::OpKind::BindIndexBuffer: {
                auto& ib = local.ibs[op.a];
                o.index_buffer = ib.buffer;
                o.index_offset = ib.offset;
                o.index_type = ib.type;
                break;
            }
            case DeferPass::OpKind::DrawState: {
                auto& st = local.states[op.a];
                DrawStateDelta delta = st.delta;
                if (st.vp_count) {
                    delta.viewports = local.viewports.data() + st.vp_start;
                }
                if (st.sc_count) {
                    delta.scissors = local.scissors.data() + st.sc_start;
                }
                Apply(o, delta);
                break;
            }
            case DeferPass::OpKind::Draw: {
                MetalFrame::Draw(o, op.a, op.b, op.c, op.d);
                ++g_hoist_stats.replay_draws;
                break;
            }
            case DeferPass::OpKind::DrawIndexed: {
                MetalFrame::DrawIndexed(o, op.a, op.b, op.c, op.e, op.d);
                ++g_hoist_stats.replay_draws;
                break;
            }
            case DeferPass::OpKind::HoistedTessDraw: {
                tmp_slices.clear();
                for (u32 i = 0; i < op.b; ++i) {
                    tmp_slices.push_back(std::move(local.tess_slices[op.a + i]));
                }
                MetalFrame::EmitHoistedTessSlices(o, tmp_slices);
                ++g_hoist_stats.replay_tess;
                break;
            }
            }
        }
    }
    // Hand vector capacities back for reuse (zero heap churn across passes).
    {
        std::scoped_lock lk{g_defer_mu};
        auto it = g_defer_map.find(&o);
        if (it != g_defer_map.end() && !it->second.active) {
            const bool keep_blocked = it->second.blocked;
            local.Clear();
            it->second = std::move(local);
            it->second.active = false;
            it->second.blocked = keep_blocked;
        }
    }
    MaybeReportHoistStats();
}

void RecordDeferPipelineIfChanged(DeferPass& d, MetalFrame::Owned& o,
                                  VkPipeline prev_handle, u64 prev_gen) {
    if (o.last_graphics_handle != prev_handle || o.last_graphics_gen != prev_gen) {
        const u32 idx = u32(d.pipelines.size());
        d.pipelines.push_back({o.graphics, o.last_graphics_handle, o.last_graphics_gen});
        d.ops.push_back({DeferPass::OpKind::BindPipeline, idx});
    }
}

void PassDiagOnDraw(const MetalFrame::Owned& o, bool indirect) {
    if (!TessDiagOn() || !g_pass_diag.in_pass) return;
    if (indirect) {
        g_pass_diag.saw_indirect = true;
        return;
    }
    if (o.graphics && o.graphics->geometry) {
        g_pass_diag.saw_geom = true;
        return;
    }
    if (o.graphics && o.graphics->tess) {
        ++g_pass_diag.tess_draws;
        g_pass_diag.saw_tess = true;
        if (g_pass_diag.saw_barrier) ++g_pass_diag.tess_after_barrier;
        else if (g_pass_diag.saw_dispatch) ++g_pass_diag.tess_after_dispatch;
        else if (g_pass_diag.saw_transfer) ++g_pass_diag.tess_after_transfer;
        else if (g_pass_diag.saw_indirect) ++g_pass_diag.tess_after_indirect;
        else if (g_pass_diag.saw_geom) ++g_pass_diag.tess_after_geom;
        else {
            ++g_pass_diag.tess_clean;
            if (g_pass_diag.saw_normal) ++g_pass_diag.tess_after_normal;
        }
        return;
    }
    g_pass_diag.saw_normal = true;
}
} // namespace

class FrameRecorder final : public Vulkan::CommandRecorder {
public:
    using Vulkan::CommandRecorder::CommandRecorder;

    // Each command captures only what it encodes, as the Vulkan recorder's (larger captures fill
    // the recording chunks sooner).
    void Draw(const Backend::DrawCommand& d, const Backend::Crumb& crumb) override {
        if (d.args_buffer && d.count_buffer) {
            // Not encoded by the Metal frame either (counted as unsupported there).
            Vulkan::CommandRecorder::Draw(d, crumb);
            return;
        }
        const VkPipeline pipeline = AsPipeline(d.pipeline);
        if (!d.args_buffer) {
            scheduler.RecordCrumb(crumb, [pipeline, indexed = d.indexed, count = d.count,
                                          instances = d.instances, first = d.first,
                                          first_instance = d.first_instance](vk::CommandBuffer cmd) {
                Encode(cmd, [&](MetalFrame::Owned& o) {
                    if (auto* def = FindDefer(o); def && def->active) {
                        if (o.render) {
                            FlushDeferImpl(o, FlushReason::Other, true);
                        } else {
                            const VkPipeline prev_h = o.last_graphics_handle;
                            const u64 prev_g = o.last_graphics_gen;
                            MetalFrame::BindPipeline(o, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                            PassDiagOnDraw(o, false);
                            if (o.graphics && o.graphics->geometry) {
                                FlushDeferImpl(o, FlushReason::Geometry, true);
                                MetalFrame::BindPipeline(o, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         pipeline);
                                if (indexed) {
                                    MetalFrame::DrawIndexed(o, count, instances, 0, s32(first),
                                                            first_instance);
                                } else {
                                    MetalFrame::Draw(o, count, instances, first, first_instance);
                                }
                                return;
                            }
                            RecordDeferPipelineIfChanged(*def, o, prev_h, prev_g);
                            if (o.graphics && o.graphics->tess) {
                                const u32 s_start = u32(def->tess_slices.size());
                                const auto res = MetalFrame::EncodeTessForHoist(
                                    o, count, instances, indexed ? 0 : first,
                                    indexed ? s32(first) : 0, first_instance, indexed, 0,
                                    def->tess_slices);
                                if (res == MetalFrame::HoistResult::Hoisted) {
                                    const u32 s_count = u32(def->tess_slices.size()) - s_start;
                                    def->has_tess = true;
                                    def->ops.push_back({DeferPass::OpKind::HoistedTessDraw,
                                                        s_start, s_count});
                                    return;
                                }
                                if (res == MetalFrame::HoistResult::Skipped) {
                                    return;
                                }
                                ++g_hoist_stats.fallback_tess;
                                FlushDeferImpl(o, FlushReason::Other, true);
                                if (indexed) {
                                    MetalFrame::DrawIndexed(o, count, instances, 0, s32(first),
                                                            first_instance);
                                } else {
                                    MetalFrame::Draw(o, count, instances, first, first_instance);
                                }
                                return;
                            }
                            o.last_draw_tess = false;
                            if (indexed) {
                                def->ops.push_back({DeferPass::OpKind::DrawIndexed, count,
                                                    instances, 0, first_instance, s32(first)});
                            } else {
                                def->ops.push_back({DeferPass::OpKind::Draw, count, instances,
                                                    first, first_instance, 0});
                            }
                            return;
                        }
                    }
                    MetalFrame::BindPipeline(o, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                    PassDiagOnDraw(o, false);
                    if (o.graphics && o.graphics->tess) {
                        ++g_hoist_stats.fallback_tess;
                    }
                    if (indexed) {
                        MetalFrame::DrawIndexed(o, count, instances, 0, s32(first), first_instance);
                    } else {
                        MetalFrame::Draw(o, count, instances, first, first_instance);
                    }
                });
            });
            return;
        }
        scheduler.RecordCrumb(crumb, [pipeline, indexed = d.indexed, args = AsBuffer(d.args_buffer),
                                      args_offset = d.args_offset, max_draws = d.max_draws,
                                      stride = d.stride](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                FlushDeferImpl(o, FlushReason::Indirect, true);
                MetalFrame::BindPipeline(o, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                PassDiagOnDraw(o, true);
                MetalFrame::DrawIndirect(o, args, args_offset, max_draws, stride, indexed);
            });
        });
    }

    void Dispatch(const Backend::DispatchCommand& d, const Backend::Crumb& crumb) override {
        const VkPipeline pipeline = AsPipeline(d.pipeline);
        if (!d.args_buffer) {
            scheduler.RecordCrumb(crumb, [pipeline, x = d.groups[0], y = d.groups[1],
                                          z = d.groups[2]](vk::CommandBuffer cmd) {
                Encode(cmd, [&](MetalFrame::Owned& o) {
                    FlushDeferImpl(o, FlushReason::Dispatch, true);
                    MetalFrame::BindPipeline(o, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                    MetalFrame::Dispatch(o, x, y, z);
                });
            });
            return;
        }
        scheduler.RecordCrumb(crumb, [pipeline, args = AsBuffer(d.args_buffer),
                                      args_offset = d.args_offset,
                                      raw = vk::Buffer{AsBuffer(d.crumb_args_buffer)},
                                      raw_offset = d.crumb_args_offset,
                                      slot = crumb.args_slot](vk::CommandBuffer cmd) {
            Vulkan::Breadcrumbs::CopyArgs(cmd, raw, raw_offset, slot); // what the game wrote
            Encode(cmd, [&](MetalFrame::Owned& o) {
                FlushDeferImpl(o, FlushReason::Dispatch, true);
                MetalFrame::BindPipeline(o, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                MetalFrame::DispatchIndirect(o, args, args_offset);
            });
        });
    }

    void BindIndexBuffer(u64 buffer, u64 offset, Backend::IndexType type) override {
        scheduler.Record([handle = AsBuffer(buffer), offset, type](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                MetalFrame::BindIndexBuffer(o, handle, offset, static_cast<VkIndexType>(type));
                if (auto* def = FindDefer(o); def && def->active) {
                    const u32 idx = u32(def->ibs.size());
                    def->ibs.push_back({o.index_buffer, o.index_offset, o.index_type});
                    def->ops.push_back({DeferPass::OpKind::BindIndexBuffer, idx});
                }
            });
        });
    }

    void BindVertexBuffers(std::span<const u64> buffers, std::span<const u64> offsets,
                           std::span<const u64> sizes, std::span<const u64> strides) override {
        const u32 count = static_cast<u32>(buffers.size());
        // Handles and offsets are 64-bit like u64: read in place. The Metal frame takes no sizes.
        const auto handles = scheduler.RecordData(std::span<const VkBuffer>{
            reinterpret_cast<const VkBuffer*>(buffers.data()), count});
        const auto vk_offsets = scheduler.RecordData(std::span<const VkDeviceSize>{offsets});
        const auto vk_strides = strides.empty()
                                    ? std::span<const VkDeviceSize>{}
                                    : scheduler.RecordData(std::span<const VkDeviceSize>{strides});
        scheduler.Record([count, handles, vk_offsets, vk_strides](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                MetalFrame::BindVertexBuffers(o, 0, count, handles.data(), vk_offsets.data(),
                                              vk_strides.empty() ? nullptr : vk_strides.data());
                if (auto* def = FindDefer(o); def && def->active) {
                    const u32 start = u32(def->vbs.size());
                    const u32 n = std::min<u32>(count, u32(o.vertex_buffers.size()));
                    for (u32 i = 0; i < n; ++i) {
                        def->vbs.push_back(o.vertex_buffers[i]);
                    }
                    def->ops.push_back({DeferPass::OpKind::BindVertexBuffers, 0, n, start});
                }
            });
        });
    }

    // Barriers: Metal tracks hazards within the encoders; the Metal frame ends the open encoders
    // at each one, as for the layer's vkCmdPipelineBarrier.
    void Barrier(Backend::MemoryUse, Backend::MemoryUse) override {
        RecordBarrier();
    }
    void BufferBarrier(u64, u64, u64, Backend::MemoryUse, Backend::MemoryUse) override {
        RecordBarrier();
    }
    void TransitImage(const Backend::ImageAllocation& image, Backend::ImageAspect aspect,
                      Backend::ImageAccess access, bool discard) override {
        // The image's tracked use, as the Vulkan recorder keeps it (later uses read it).
        auto& state = static_cast<Vulkan::ImageState*>(image.backend_state)->state;
        state = Vulkan::ImageAccessState(access, Backend::Has(aspect, Backend::ImageAspect::Depth),
                                         Backend::Has(aspect, Backend::ImageAspect::Stencil), false);
        (void)discard;
        RecordBarrier();
    }

    void ClearImage(const Backend::ImageAllocation& image,
                    const Backend::ClearColor& value) override {
        VkClearColorValue clear{};
        std::memcpy(clear.uint32, value.data(), sizeof(value));
        scheduler.Record([image = reinterpret_cast<VkImage>(image.native), clear](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                FlushDeferImpl(o, FlushReason::Transfer, true);
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                MetalFrame::ClearColorImage(o, image, &clear, 1, &range);
            });
        });
    }

    void BlitImage(u64 src, u64 dst, const Backend::ImageBlit& blit) override {
        const auto aspect = static_cast<VkImageAspectFlags>(blit.aspect);
        const VkImageBlit region{
            .srcSubresource = {aspect, blit.src_level, 0, 1},
            .srcOffsets = {{0, 0, 0}, {s32(blit.src_width), s32(blit.src_height), 1}},
            .dstSubresource = {aspect, blit.dst_level, 0, 1},
            .dstOffsets = {{0, 0, 0}, {s32(blit.dst_width), s32(blit.dst_height), 1}},
        };
        scheduler.Record([src = reinterpret_cast<VkImage>(src), dst = reinterpret_cast<VkImage>(dst),
                          region](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                FlushDeferImpl(o, FlushReason::Transfer, true);
                MetalFrame::BlitImage(o, src, dst, 1, &region, VK_FILTER_NEAREST);
            });
        });
    }

    void FillBuffer(u64 buffer, u64 offset, u64 size, u32 value) override {
        scheduler.Record([buffer = AsBuffer(buffer), offset, size, value](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                FlushDeferImpl(o, FlushReason::Transfer, true);
                MetalFrame::FillBuffer(o, buffer, offset, size, value);
            });
        });
    }

    /// A label the guest waits on, as the portable label (vk_gpu_labels.cpp) the layer encoded:
    /// after all earlier work, the high word before the low word the guest polls.
    void WriteLabel(u64 buffer, u64 offset, u64 value, u32 num_bytes) override {
        scheduler.Record([buffer = AsBuffer(buffer), offset, value, num_bytes](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                FlushDeferImpl(o, FlushReason::Barrier, true);
                MetalFrame::Barrier(o);
                if (num_bytes == 8) {
                    const u32 high = u32(value >> 32);
                    MetalFrame::UpdateBuffer(o, buffer, offset + 4, sizeof(high), &high);
                    MetalFrame::Barrier(o);
                }
                const u32 low = u32(value);
                MetalFrame::UpdateBuffer(o, buffer, offset, sizeof(low), &low);
                MetalFrame::Barrier(o);
            });
        });
    }

protected:
    void RecordBarrier() {
        scheduler.Record([](vk::CommandBuffer cmd) {
            Encode(cmd, [](MetalFrame::Owned& o) {
                FlushDeferImpl(o, FlushReason::Barrier, true);
                if (TessDiagOn() && g_pass_diag.in_pass) {
                    g_pass_diag.saw_barrier = true;
                    ++g_pass_diag.barriers_in_pass;
                }
                MetalFrame::Barrier(o);
            });
        });
    }

    static void EncodePushConstants(MetalFrame::Owned& o, DeferPass* def,
                                    std::span<const u8> data) {
        if (def && def->active) {
            const u32 size = u32(data.size());
            if (size <= o.push.size() &&
                std::memcmp(o.push.data(), data.data(), size) != 0) {
                const u32 off = u32(def->push_bytes.size());
                def->push_bytes.insert(def->push_bytes.end(), data.begin(), data.end());
                def->ops.push_back({DeferPass::OpKind::PushConstants, 0, size, off});
            }
        }
        MetalFrame::PushConstants(o, 0, u32(data.size()), data.data());
    }

    static void EncodePushDescriptors(MetalFrame::Owned& o, DeferPass* def,
                                      VkPipelineBindPoint point,
                                      std::span<const vk::WriteDescriptorSet> writes) {
        static_assert(sizeof(vk::WriteDescriptorSet) == sizeof(VkWriteDescriptorSet));
        MetalFrame::PushDescriptorSet(
            o, point, 0, u32(writes.size()),
            reinterpret_cast<const VkWriteDescriptorSet*>(writes.data()));
        if (point == VK_PIPELINE_BIND_POINT_GRAPHICS && def && def->active) {
            const u32 start = u32(def->desc_writes.size());
            boost::container::static_vector<u32, 32> seen;
            for (const auto& w : writes) {
                const u32 key = w.dstBinding;
                bool dup = false;
                for (u32 sk : seen) {
                    if (sk == key) { dup = true; break; }
                }
                if (dup) continue;
                if (seen.size() < seen.capacity()) seen.push_back(key);
                if (const auto* b = o.graphics_bindings.find_ptr(key)) {
                    def->desc_writes.emplace_back(key, b->elements);
                }
            }
            const u32 n = u32(def->desc_writes.size()) - start;
            if (n) {
                def->ops.push_back({DeferPass::OpKind::PushDescriptors, start, n});
            }
        }
    }

    static void EncodeDirectBindings(MetalFrame::Owned& o, DeferPass* def,
                                     VkPipelineBindPoint point,
                                     std::span<const MetalFrame::DirectBinding> bindings) {
        MetalFrame::PushDirectBindings(o, point, bindings);
        if (point == VK_PIPELINE_BIND_POINT_GRAPHICS && def && def->active) {
            const u32 start = u32(def->desc_writes.size());
            boost::container::static_vector<u32, 32> seen;
            for (const auto& db : bindings) {
                const u32 key = db.key;
                bool dup = false;
                for (u32 sk : seen) {
                    if (sk == key) { dup = true; break; }
                }
                if (dup) continue;
                if (seen.size() < seen.capacity()) seen.push_back(key);
                if (const auto* b = o.graphics_bindings.find_ptr(key)) {
                    def->desc_writes.emplace_back(key, b->elements);
                }
            }
            const u32 n = u32(def->desc_writes.size()) - start;
            if (n) {
                def->ops.push_back({DeferPass::OpKind::PushDescriptors, start, n});
            }
        }
    }

    void RecordPushConstants(vk::PipelineLayout, vk::ShaderStageFlags,
                             std::span<const u8> data) override {
        scheduler.Record([data](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                EncodePushConstants(o, FindDefer(o), data);
            });
        });
    }

    void RecordPushDescriptors(vk::PipelineBindPoint bind_point, vk::PipelineLayout,
                               std::span<const vk::WriteDescriptorSet> writes) override {
        scheduler.Record([point = static_cast<VkPipelineBindPoint>(bind_point),
                          writes](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                DeferPass* def = point == VK_PIPELINE_BIND_POINT_GRAPHICS ? FindDefer(o) : nullptr;
                EncodePushDescriptors(o, def, point, writes);
            });
        });
    }

    void RecordPushConstantsAndDescriptors(
        vk::PipelineBindPoint bind_point, vk::PipelineLayout, vk::ShaderStageFlags,
        std::span<const u8> data, std::span<const vk::WriteDescriptorSet> writes) override {
        scheduler.Record([point = static_cast<VkPipelineBindPoint>(bind_point), data,
                          writes](vk::CommandBuffer cmd) {
            Encode(cmd, [&](MetalFrame::Owned& o) {
                DeferPass* def = FindDefer(o);
                EncodePushConstants(o, def, data);
                EncodePushDescriptors(o, def, point, writes);
            });
        });
    }

public:

    void BindResources(const Backend::PipelineAllocation& pipeline,
                       std::span<const Backend::SlotWrite> set_writes,
                       std::span<const u8> push_constants,
                       std::span<const Backend::ImageBinding> image_infos,
                       std::span<const Backend::BufferBinding> buffer_infos) override {
        const auto& record =
            *static_cast<const Vulkan::BackendDevice::PipelineRecord*>(pipeline.binding);
        bool can_direct = record.push_descriptors && scheduler.IsRecordingDeferred() &&
                          !set_writes.empty();
        for (const auto& write : set_writes) {
            if (!can_direct) {
                break;
            }
            if (write.count != 1u) {
                can_direct = false;
                break;
            }
            switch (write.kind) {
            case Backend::BindingKind::Sampler:
            case Backend::BindingKind::CombinedImageSampler:
            case Backend::BindingKind::SampledImage:
            case Backend::BindingKind::StorageImage:
                can_direct = write.images != nullptr;
                break;
            case Backend::BindingKind::UniformBuffer:
            case Backend::BindingKind::StorageBuffer:
                can_direct = write.buffers != nullptr;
                break;
            default:
                can_direct = false;
                break;
            }
        }
        if (!can_direct) {
            Vulkan::CommandRecorder::BindResources(pipeline, set_writes, push_constants,
                                                   image_infos, buffer_infos);
            return;
        }

        const size_t count = set_writes.size();
        const size_t push_bytes = push_constants.empty() ? 0 : push_constants.size() + alignof(u8);
        scheduler.ReserveRecordData(push_bytes + count * sizeof(MetalFrame::DirectBinding) +
                                    alignof(MetalFrame::DirectBinding) + 128);
        const auto pushed =
            push_constants.empty() ? std::span<const u8>{} : scheduler.RecordData(push_constants);
        auto* dst = scheduler.AllocateRecordData<MetalFrame::DirectBinding>(count);
        for (size_t i = 0; i < count; ++i) {
            const auto& w = set_writes[i];
            MetalFrame::DirectBinding db{};
            db.key = w.slot;
            db.kind = static_cast<u8>(w.kind);
            switch (w.kind) {
            case Backend::BindingKind::UniformBuffer:
            case Backend::BindingKind::StorageBuffer: {
                const auto& b = w.buffers[0];
                db.handle = b.buffer;
                db.offset = b.offset;
                db.range = b.range;
                break;
            }
            case Backend::BindingKind::Sampler:
                db.handle = w.images[0].sampler;
                break;
            case Backend::BindingKind::SampledImage:
            case Backend::BindingKind::StorageImage:
                db.handle = w.images[0].view;
                break;
            case Backend::BindingKind::CombinedImageSampler:
                db.handle = w.images[0].view;
                db.offset = w.images[0].sampler;
                break;
            }
            dst[i] = db;
        }
        const auto direct_span = std::span<const MetalFrame::DirectBinding>{dst, count};
        const auto point = static_cast<VkPipelineBindPoint>(record.bind_point);
        if (pushed.empty()) {
            scheduler.Record([point, direct_span](vk::CommandBuffer cmd) {
                Encode(cmd, [&](MetalFrame::Owned& o) {
                    DeferPass* def =
                        point == VK_PIPELINE_BIND_POINT_GRAPHICS ? FindDefer(o) : nullptr;
                    EncodeDirectBindings(o, def, point, direct_span);
                });
            });
        } else {
            scheduler.Record([point, pushed, direct_span](vk::CommandBuffer cmd) {
                Encode(cmd, [&](MetalFrame::Owned& o) {
                    DeferPass* def = FindDefer(o);
                    EncodePushConstants(o, def, pushed);
                    EncodeDirectBindings(o, def, point, direct_span);
                });
            });
        }
    }

    /// The changed draw state as one command (the Vulkan recorder records one per field, and
    /// the layer translated each back).
    void CommitDrawState() const override {
        auto& s = scheduler.GetDynamicState();
        auto& dirty = s.dirty_state;
        using B = DrawStateDelta;
        DrawStateDelta d;
        // Reserve space for both arrays + the trailing command once so RecordData pointers
        // cannot be split across two RecordChunks.
        size_t extra_bytes = 0;
        if (dirty.viewports) {
            extra_bytes += s.viewports.size() * sizeof(Backend::Viewport) + alignof(Backend::Viewport);
        }
        if (dirty.scissors) {
            extra_bytes += s.scissors.size() * sizeof(Backend::Rect2D) + alignof(Backend::Rect2D);
        }
        if (extra_bytes && scheduler.IsRecordingDeferred()) {
            scheduler.ReserveRecordData(extra_bytes);
        }
        if (dirty.viewports) {
            dirty.viewports = false;
            d.bits |= B::Viewports;
            const auto span = scheduler.RecordData(std::span<const Backend::Viewport>{s.viewports});
            d.viewports = span.data();
            d.viewport_count = u16(span.size());
        }
        if (dirty.scissors) {
            dirty.scissors = false;
            d.bits |= B::Scissors;
            const auto span = scheduler.RecordData(std::span<const Backend::Rect2D>{s.scissors});
            d.scissors = span.data();
            d.scissor_count = u16(span.size());
        }
        if (dirty.depth_test_enabled) {
            dirty.depth_test_enabled = false;
            d.bits |= B::DepthTest;
            d.depth_test = s.depth_test_enabled;
        }
        if (dirty.depth_write_enabled) {
            dirty.depth_write_enabled = false;
            d.bits |= B::DepthWrite;
            d.depth_write = s.depth_write_enabled;
        }
        if (s.depth_test_enabled && dirty.depth_compare_op) {
            dirty.depth_compare_op = false;
            d.bits |= B::DepthCompare;
            d.depth_compare = s.depth_compare_op;
        }
        // No depth bounds test in Metal.
        dirty.depth_bounds_test_enabled = false;
        if (s.depth_bounds_test_enabled) {
            dirty.depth_bounds = false;
        }
        if (dirty.depth_bias_enabled) {
            dirty.depth_bias_enabled = false;
            d.bits |= B::DepthBiasEnable;
            d.depth_bias_enable = s.depth_bias_enabled;
        }
        if (s.depth_bias_enabled && dirty.depth_bias) {
            dirty.depth_bias = false;
            d.bits |= B::DepthBias;
            d.depth_bias[0] = s.depth_bias_constant;
            d.depth_bias[1] = s.depth_bias_clamp;
            d.depth_bias[2] = s.depth_bias_slope;
        }
        if (dirty.stencil_test_enabled) {
            dirty.stencil_test_enabled = false;
            d.bits |= B::StencilTest;
            d.stencil_test = s.stencil_test_enabled;
        }
        if (s.stencil_test_enabled) {
            // (Bit-fields: no references to them.)
#define BB_TAKE_VAL(flag, bit, dst, src)                                                           \
    if (dirty.flag) {                                                                              \
        dirty.flag = false;                                                                        \
        d.bits |= bit;                                                                             \
        d.dst = s.src;                                                                             \
    }
            BB_TAKE_VAL(stencil_front_ops, B::FrontOps, front_ops, stencil_front_ops)
            BB_TAKE_VAL(stencil_back_ops, B::BackOps, back_ops, stencil_back_ops)
            BB_TAKE_VAL(stencil_front_reference, B::FrontReference, front_reference,
                        stencil_front_reference)
            BB_TAKE_VAL(stencil_back_reference, B::BackReference, back_reference,
                        stencil_back_reference)
            BB_TAKE_VAL(stencil_front_write_mask, B::FrontWriteMask, front_write_mask,
                        stencil_front_write_mask)
            BB_TAKE_VAL(stencil_back_write_mask, B::BackWriteMask, back_write_mask,
                        stencil_back_write_mask)
            BB_TAKE_VAL(stencil_front_compare_mask, B::FrontCompareMask, front_compare_mask,
                        stencil_front_compare_mask)
            BB_TAKE_VAL(stencil_back_compare_mask, B::BackCompareMask, back_compare_mask,
                        stencil_back_compare_mask)
#undef BB_TAKE_VAL
        }
        // Primitive restart is always on for strips in Metal; no line width.
        dirty.primitive_restart_enable = false;
        dirty.line_width = false;
        if (dirty.rasterizer_discard_enable) {
            dirty.rasterizer_discard_enable = false;
            d.bits |= B::RasterizerDiscard;
            d.rasterizer_discard = s.rasterizer_discard_enable;
        }
        if (dirty.cull_mode) {
            dirty.cull_mode = false;
            d.bits |= B::CullMode;
            d.cull_mode = s.cull_mode;
        }
        if (dirty.front_face) {
            dirty.front_face = false;
            d.bits |= B::FrontFace;
            d.front_face = s.front_face;
        }
        if (dirty.blend_constants) {
            dirty.blend_constants = false;
            d.bits |= B::BlendConstants;
            d.blend_constants = s.blend_constants;
        }
        // No dynamic write masks or feedback-loop layouts in the Metal frame; the flags clear as
        // the Vulkan recorder clears them.
        dirty.color_write_masks = false;
        if (dirty.feedback_loop_enabled &&
            scheduler.GetInstance().IsAttachmentFeedbackLoopLayoutSupported()) {
            dirty.feedback_loop_enabled = false;
        }
        if (!d.bits) {
            return;
        }
        scheduler.Record([d = std::move(d)](vk::CommandBuffer cmdbuf) {
            if (auto* o = Encoder(cmdbuf)) {
                if (auto* def = FindDefer(*o); def && def->active) {
                    DeferPass::SavedDrawState st;
                    st.delta = d;
                    st.delta.viewports = nullptr;
                    st.delta.scissors = nullptr;
                    if ((d.bits & DrawStateDelta::Viewports) && d.viewport_count) {
                        st.vp_start = u32(def->viewports.size());
                        st.vp_count = d.viewport_count;
                        def->viewports.insert(def->viewports.end(), d.viewports,
                                              d.viewports + d.viewport_count);
                    }
                    if ((d.bits & DrawStateDelta::Scissors) && d.scissor_count) {
                        st.sc_start = u32(def->scissors.size());
                        st.sc_count = d.scissor_count;
                        def->scissors.insert(def->scissors.end(), d.scissors,
                                             d.scissors + d.scissor_count);
                    }
                    const u32 idx = u32(def->states.size());
                    def->states.push_back(st);
                    def->ops.push_back({DeferPass::OpKind::DrawState, idx});
                }
                Apply(*o, d);
            }
        });
    }
};

/// The scheduler's passes and the runtime's transfers, encoded as the layer encodes the Vulkan
/// commands they replace.
class FrameStream final : public Vulkan::StreamEncoder {
public:
    void CopyBuffer(vk::CommandBuffer cmd, vk::Buffer src, vk::Buffer dst,
                    std::span<const vk::BufferCopy> regions) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::CopyBuffer(o, src, dst, u32(regions.size()),
                                   reinterpret_cast<const VkBufferCopy*>(regions.data()));
        });
    }
    void FillBuffer(vk::CommandBuffer cmd, vk::Buffer dst, u64 offset, u64 size,
                    u32 value) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::FillBuffer(o, dst, offset, size, value);
        });
    }
    void UpdateBuffer(vk::CommandBuffer cmd, vk::Buffer dst, u64 offset,
                      std::span<const u8> data) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::UpdateBuffer(o, dst, offset, data.size_bytes(), data.data());
        });
    }
    void CopyBufferToImage(vk::CommandBuffer cmd, vk::Buffer src, vk::Image dst,
                           std::span<const vk::BufferImageCopy> regions) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::CopyBufferToImage(o, src, dst, u32(regions.size()),
                                          reinterpret_cast<const VkBufferImageCopy*>(regions.data()));
        });
    }
    void CopyImageToBuffer(vk::CommandBuffer cmd, vk::Image src, vk::Buffer dst,
                           std::span<const vk::BufferImageCopy> regions,
                           vk::ImageLayout) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::CopyImageToBuffer(o, src, dst, u32(regions.size()),
                                          reinterpret_cast<const VkBufferImageCopy*>(regions.data()));
        });
    }
    void CopyImage(vk::CommandBuffer cmd, vk::Image src, vk::Image dst,
                   std::span<const vk::ImageCopy> regions, vk::ImageLayout,
                   vk::ImageLayout) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::CopyImage(o, src, dst, u32(regions.size()),
                                  reinterpret_cast<const VkImageCopy*>(regions.data()));
        });
    }
    void BlitImage(vk::CommandBuffer cmd, vk::Image src, vk::ImageLayout, vk::Image dst,
                   vk::ImageLayout, std::span<const vk::ImageBlit> regions,
                   vk::Filter filter) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::BlitImage(o, src, dst, u32(regions.size()),
                                  reinterpret_cast<const VkImageBlit*>(regions.data()),
                                  static_cast<VkFilter>(filter));
        });
    }
    void ClearDepthStencilImage(vk::CommandBuffer cmd, vk::Image image, vk::ImageLayout,
                                const vk::ClearDepthStencilValue& value,
                                const vk::ImageSubresourceRange& range) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::ClearDepthStencilImage(
                o, image, reinterpret_cast<const VkClearDepthStencilValue*>(&value), 1,
                reinterpret_cast<const VkImageSubresourceRange*>(&range));
        });
    }
    void ResolveImage(vk::CommandBuffer cmd, vk::Image src, vk::Image dst,
                      const vk::ImageResolve& region) const override {
        Encode(cmd, [](MetalFrame::Owned& o) { FlushDeferImpl(o, FlushReason::Transfer, true); });
        // Not encoded by the Metal frame (counted as unsupported there): the layer's way.
        Vulkan::VulkanStreamEncoder().ResolveImage(cmd, src, dst, region);
    }
    void ClearColorImage(vk::CommandBuffer cmd, vk::Image image, const vk::ClearColorValue& color,
                         const vk::ImageSubresourceRange& range) const override {
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Transfer, true);
            MetalFrame::ClearColorImage(o, image, reinterpret_cast<const VkClearColorValue*>(&color),
                                        1, reinterpret_cast<const VkImageSubresourceRange*>(&range));
        });
    }
    void Barrier(vk::CommandBuffer cmd, const vk::DependencyInfo&) const override {
        Encode(cmd, [](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::Barrier, true);
            MetalFrame::Barrier(o);
        });
    }
    void BeginRendering(vk::CommandBuffer cmd, const vk::RenderingInfo& info) const override {
        static_assert(sizeof(vk::RenderingInfo) == sizeof(VkRenderingInfo));
        Encode(cmd, [&](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::EndPass, false);
            if (TessDiagOn()) {
                g_pass_diag.in_pass = true;
                g_pass_diag.saw_normal = g_pass_diag.saw_barrier = g_pass_diag.saw_dispatch =
                    g_pass_diag.saw_transfer = g_pass_diag.saw_indirect = g_pass_diag.saw_geom =
                        g_pass_diag.saw_tess = false;
            }
            MetalFrame::BeginRendering(o, reinterpret_cast<const VkRenderingInfo*>(&info));
            BeginDefer(o);
        });
    }
    void EndRendering(vk::CommandBuffer cmd) const override {
        Encode(cmd, [](MetalFrame::Owned& o) {
            FlushDeferImpl(o, FlushReason::EndPass, false);
            if (TessDiagOn() && g_pass_diag.in_pass) {
                ++g_pass_diag.passes;
                if (g_pass_diag.saw_tess) ++g_pass_diag.passes_with_tess;
                g_pass_diag.in_pass = false;
                PassDiagReport();
            }
            MetalFrame::EndRendering(o);
        });
    }
};

} // namespace

} // namespace Metal

namespace MetalFrame {
void FlushHoistedPass(Owned& o) {
    Metal::FlushDeferImpl(o, Metal::FlushReason::Other, true);
}
void ReleaseOwnedDefer(Owned& o) {
    if (Metal::g_owned_cache.owned == &o) {
        Metal::g_owned_cache.Invalidate();
    }
    o.defer_active = false;
    if (!o.defer_entry_present) {
        return;
    }
    o.defer_entry_present = false;
    std::scoped_lock lk{Metal::g_defer_mu};
    if (auto it = Metal::g_defer_map.find(&o); it != Metal::g_defer_map.end()) {
        if (Metal::g_defer_free_list.size() < Metal::kDeferFreeListCap) {
            it->second.active = false;
            it->second.blocked = false;
            it->second.Clear();
            Metal::g_defer_free_list.push_back(std::move(it->second));
        }
        Metal::g_defer_map.erase(it);
    }
}
void NoteTessPassShape(const Owned& o) {
    Metal::RecordTessPassShape(o);
}
} // namespace MetalFrame

namespace Metal {

const Vulkan::StreamEncoder& FrameStreamEncoder() {
    static const FrameStream encoder;
    return encoder;
}

void WithAutoreleasePool(void (*fn)(void*), void* ctx) {
    @autoreleasepool {
        OwnedCache& cache = g_owned_cache;
        ++cache.pool_depth;
        struct Guard {
            OwnedCache& cache;
            ~Guard() {
                if (--cache.pool_depth == 0) {
                    cache.Invalidate();
                }
            }
        } guard{cache};
        fn(ctx);
    }
}

std::unique_ptr<Vulkan::CommandRecorder> MakeFrameRecorder(Vulkan::Scheduler& scheduler,
                                                           Vulkan::DescriptorHeap& descriptor_heap,
                                                           vk::Device device) {
    std::printf("Metal recorder: draws, dispatches, bindings, the draw state, barriers, clears, "
                "blits, fills, labels, passes and the runtime's transfers are encoded in Metal directly\n");
    return std::make_unique<FrameRecorder>(scheduler, descriptor_heap, device);
}

} // namespace Metal
