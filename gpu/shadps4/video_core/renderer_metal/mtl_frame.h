// SPDX-License-Identifier: GPL-2.0-or-later
// From Wooloomooloo2/bloodborne_mac_port (78b59f5, GPL-2.0-or-later), adapted to bloodborne-runtime.
// bbport: the Metal frame encoder (docs/DESIGN_METAL_BACKEND.md, M2 step C). The Vulkan layer
// (mtl_vk_layer.mm) passes every command of a command buffer the Metal path owns to these
// functions, which encode it into one MTLCommandBuffer on MoltenVK's queue. Objective-C++ only.

#pragma once
#include <cstdlib>
#include <cstdio>
#include <chrono>

#ifndef __OBJC__
#error "mtl_frame.h is for Objective-C++ (.mm) files only"
#endif

#import <Metal/Metal.h>

#include <array>
#include <atomic>
#include <bit>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include <boost/container/small_vector.hpp>
#include "video_core/renderer_vulkan/vk_common.h"
// Metal export types (this directory builds without VK_USE_PLATFORM_METAL_EXT).
#include <vulkan/vulkan_metal.h>
#include "common/types.h"
#include "video_core/renderer_metal/mtl_depth_stencil.h"

namespace MetalShadow {
struct GraphicsEntry;
}
namespace Metal {
struct ComputePipeline;
}

namespace MetalFrame {

/// One descriptor of a push descriptor set (by binding, then array element).
/// Unretained references: owning Vk* objects stay alive past active GPU ticks, and any
/// unregistered ResolveFromDriver fallback buffer is strongly retained in Owned::keep.
struct Bound {
    __unsafe_unretained id<MTLBuffer> buffer{};
    u64 offset{};
    u64 size{};
    __unsafe_unretained id<MTLTexture> texture{};
    __unsafe_unretained id<MTLSamplerState> sampler{};
};
static_assert(std::is_trivially_copyable_v<Bound>,
              "Bound must remain trivially copyable with zero ARC overhead");

/// Single-element inline storage with rare heap overflow for descriptor arrays (count > 1).
struct BindingElements {
    Bound first{};
    u32 count{};
    std::vector<Bound> overflow; ///< array elements [1..count-1] when count > 1

    bool empty() const noexcept { return count == 0; }
    size_t size() const noexcept { return count; }
    void clear() noexcept {
        count = 0;
        first = {};
        if (!overflow.empty()) {
            overflow.clear();
        }
    }
    void resize(size_t n) {
        if (n <= 1) {
            if (n == 1 && count == 0) {
                first = {};
            }
            count = u32(n);
            if (!overflow.empty()) {
                overflow.clear();
            }
            return;
        }
        if (count == 0) {
            first = {};
        }
        overflow.resize(n - 1);
        count = u32(n);
    }
    Bound& operator[](size_t i) noexcept { return i == 0 ? first : overflow[i - 1]; }
    const Bound& operator[](size_t i) const noexcept { return i == 0 ? first : overflow[i - 1]; }
};

struct Binding {
    BindingElements elements; ///< array elements
};

/// Descriptor bindings keyed by (set << 16 | binding). O(1) slots cover set-0 bindings 0..31
/// (fragment, and compute which skips EnterStage) and 768..799 (vertex: SwStage::Vertex=3 in
/// runtime_info.h with stride 256 in bindings.h); higher bindings, other stages, and sets > 0
/// fall back to `extra`.
struct BindingMap {
    static constexpr u32 kFastCount = 32;
    static constexpr u32 kVertexBase = 3 * 256;
    static constexpr u32 kFastSlots = kFastCount * 2;
    using Entry = std::pair<u32, Binding>;
    using ExtraStorage = boost::container::small_vector<Entry, 32>;

    std::array<Binding, kFastSlots> fast{};
    u64 fast_mask{0};
    ExtraStorage extra;

    static constexpr int FastIndex(u32 key) noexcept {
        if (key < kFastCount) {
            return int(key);
        }
        if (key >= kVertexBase && key < kVertexBase + kFastCount) {
            return int(kFastCount + (key - kVertexBase));
        }
        return -1;
    }
    static constexpr u32 KeyOfIndex(u32 i) noexcept {
        return i < kFastCount ? i : kVertexBase + (i - kFastCount);
    }

    BindingMap() = default;
    BindingMap(const BindingMap& other) : fast_mask(other.fast_mask), extra(other.extra) {
        CopyActive(other.fast, fast_mask);
    }
    BindingMap(BindingMap&& other) noexcept
        : fast_mask(other.fast_mask), extra(std::move(other.extra)) {
        MoveActive(other.fast, fast_mask);
        other.fast_mask = 0;
    }
    BindingMap& operator=(const BindingMap& other) {
        if (this == &other) {
            return *this;
        }
        ClearBits(fast_mask & ~other.fast_mask);
        CopyActive(other.fast, other.fast_mask);
        fast_mask = other.fast_mask;
        extra = other.extra;
        return *this;
    }
    BindingMap& operator=(BindingMap&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        ClearBits(fast_mask & ~other.fast_mask);
        MoveActive(other.fast, other.fast_mask);
        fast_mask = other.fast_mask;
        other.fast_mask = 0;
        extra = std::move(other.extra);
        return *this;
    }

    Binding& operator[](u32 key) {
        const int idx = FastIndex(key);
        if (idx >= 0) {
            fast_mask |= (1ull << idx);
            return fast[u32(idx)];
        }
        for (auto& [k, v] : extra) {
            if (k == key) {
                return v;
            }
        }
        extra.emplace_back(key, Binding{});
        return extra.back().second;
    }
    const Binding* find_ptr(u32 key) const {
        const int idx = FastIndex(key);
        if (idx >= 0) {
            return (fast_mask & (1ull << idx)) ? &fast[u32(idx)] : nullptr;
        }
        for (const auto& [k, v] : extra) {
            if (k == key) {
                return &v;
            }
        }
        return nullptr;
    }
    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (u64 m = fast_mask; m; m &= m - 1) {
            const u32 i = u32(std::countr_zero(m));
            fn(KeyOfIndex(i), fast[i]);
        }
        for (const auto& [k, v] : extra) {
            fn(k, v);
        }
    }
    void clear() {
        ClearBits(fast_mask);
        fast_mask = 0;
        extra.clear();
    }
    bool empty() const { return fast_mask == 0 && extra.empty(); }
    size_t size() const { return size_t(std::popcount(fast_mask)) + extra.size(); }

private:
    void CopyActive(const std::array<Binding, kFastSlots>& src, u64 mask) {
        for (u64 m = mask; m; m &= m - 1) {
            const u32 i = u32(std::countr_zero(m));
            fast[i] = src[i];
        }
    }
    void MoveActive(std::array<Binding, kFastSlots>& src, u64 mask) {
        for (u64 m = mask; m; m &= m - 1) {
            const u32 i = u32(std::countr_zero(m));
            fast[i] = std::move(src[i]);
        }
    }
    void ClearBits(u64 mask) {
        for (u64 m = mask; m; m &= m - 1) {
            fast[u32(std::countr_zero(m))].elements.clear();
        }
    }
};

struct PendingPatch;

/// What the open render encoder already has (set only on change; reset per encoder).
struct EncoderCache {
    void* pipeline{};
    void* depth_stencil{};
    Metal::DepthStencilKey last_ds_key{};
    bool last_ds_valid{};
    u32 fill{~0u}, clip{~0u}, cull{~0u}, winding{~0u};
    u64 viewport_hash{}, scissor_hash{};
    bool viewport_set{}, scissor_set{};
    u32 ref_front{~0u}, ref_back{~0u};
    float bias[3]{-1.0f, -1.0f, -1.0f};
    float blend[4]{-1.0f, -1.0f, -1.0f, -1.0f};
    bool vs_push_dirty{true}, fs_push_dirty{true};
    u32 vs_push_slot{~0u}, fs_push_slot{~0u};
    struct Slot {
        void* object{};
        u64 offset{};
    };
    struct VbSlot {
        void* object{};
        u64 offset{};
        u64 stride{};
        bool valid{};
    };
    std::array<Slot, 31> buffers[2]{};   ///< vertex, fragment
    std::array<VbSlot, 31> vertex_buffers{};
    std::array<void*, 32> textures[2]{};
    std::array<void*, 16> samplers[2]{};
};

/// What the open compute encoder already has (set only on change; reset per encoder or direct encode).
struct ComputeCache {
    void* pipeline{};
    std::array<EncoderCache::Slot, 31> buffers{};
    std::array<void*, 32> textures{};
    std::array<void*, 16> samplers{};
};

/// What the frame encoder keeps for one owned command buffer.
struct Owned {
    id<MTLCommandBuffer> cmd; ///< unretained references: the Vulkan objects keep resources alive
    std::vector<id<MTLBuffer>> keep; ///< our temporary buffers, released when the GPU is done
    u32 chunk_draws{}; ///< draws since the last partial commit (CommitChunk)
    bool last_draw_tess{}; ///< the previous draw of this pass was tessellated (statistics)
    std::vector<PendingPatch> pending; ///< patch draws of the current tessellation run
    id<MTLRenderCommandEncoder> render;
    EncoderCache cache; ///< of `render`
    id<MTLComputeCommandEncoder> compute;
    ComputeCache compute_cache; ///< of `compute`
    id<MTLBlitCommandEncoder> blit;
    u32 render_address_gen{0};  ///< address_generation last declared on `render`
    u32 compute_address_gen{0}; ///< address_generation last declared on `compute`
    unsigned commands{};

    // Render pass (vkCmdBeginRendering .. vkCmdEndRendering). `pass` reopens it (loading, not
    // clearing) after work that had to interrupt it (tessellation kernels).
    bool rendering{};
    MTLRenderPassDescriptor* pass;               ///< the pass with Load actions (reopening)
    MTLRenderPassDescriptor* pass_first;         ///< as begun (its clears); opened at the first draw
    MTLRenderPassDescriptor* pass_storage{};     ///< reusable Load-action descriptor
    MTLRenderPassDescriptor* pass_first_storage{}; ///< reusable first-open descriptor
    u32 pass_color_count{};                      ///< high-water color attachments populated
    bool pass_custom_dims{};                     ///< renderTargetWidth/Height/SampleCount set
    bool pass_custom_layers{};                   ///< renderTargetArrayLength set
    bool pass_opened{};                          ///< an encoder of this pass was created
    bool pass_reopen_ready{};                    ///< o.pass can be reused directly on reopen
    bool pass_clears{};                          ///< pass_first clears something
    u64 pass_shape_key{};                        ///< cached shape key from BeginRendering
    bool defer_active{};                         ///< fast flag: active DeferPass in mtl_recorder
    bool defer_entry_present{};                  ///< fast flag: entry exists in g_defer_map
    u8 stage_bindings_dirty{0x7u};               ///< bit 0=VS, 1=FS, 2=CS
    bool ds_dirty{true};                         ///< depth/stencil/bias/blend state dirty
    bool vb_dirty{true};                         ///< vertex buffer bindings dirty
    /// BB_PASS_LABELS=1: the open debug label (vkCmdBeginDebugUtilsLabelEXT), the name of every
    /// render encoder created under it, so a Metal System Trace names passes and shaders.
    std::string pass_label;
    // Fenced ordering (BB_METAL_FENCED_ORDERING): neither render nor compute encoders declare the
    // guest memory; per-update MTLFences order encoders within a command buffer and two global
    // commit-ordered MTLFences (updated only by end-of-CB seal encoders) order across command
    // buffers on the queue.
    bool nonrender_seen{};                      ///< a compute or blit encoder was opened here
    bool had_render{};                          ///< at least one render encoder was encoded here
    bool had_nonrender{};                       ///< at least one compute/blit encoder was encoded
    bool war_pending{};                         ///< a barrier since the last compute/blit wait
    std::vector<id<MTLFence>> render_fences;    ///< fresh fences updated by renders since WAR wait
    std::vector<id<MTLFence>> nonrender_fences; ///< fresh fences updated by compute/blit since wait
    std::vector<id<MTLFence>> fence_pool;       ///< all fences used by this CB (returned on done)
    // Scratch memory for tessellation (bump-allocated, kept until the GPU is done).
    id<MTLBuffer> scratch;
    u64 scratch_used{};
    std::vector<id<MTLBuffer>> scratch_used_buffers; ///< back to the pool when the GPU is done
    // Pooled 256 KiB linear staging ring for UpdateBuffer (returned to pool in completion handler).
    id<MTLBuffer> update_staging;
    u64 update_staging_used{};
    std::vector<id<MTLBuffer>> update_staging_used_buffers;
    struct PendingUpdate {
        id<MTLBuffer> staging;
        id<MTLBuffer> dst;
        u64 src_offset, dst_offset, size;
    };
    std::vector<PendingUpdate> pending_updates;
    u32 target_width{}, target_height{};

    // Bound state.
    std::shared_ptr<const MetalShadow::GraphicsEntry> graphics;
    VkPipeline last_graphics_handle{VK_NULL_HANDLE};
    u64 last_graphics_gen{~0ull};
    const Metal::ComputePipeline* compute_pipeline{};
    VkPipeline last_compute_handle{VK_NULL_HANDLE};
    u64 last_compute_gen{~0ull};
    bool graphics_bound{}; ///< a graphics pipeline was bound (even one without a Metal pipeline)
    std::array<u8, 256> push{};
    /// Push descriptors by (set << 16 | binding), per bind point.
    BindingMap graphics_bindings, compute_bindings;

    struct VertexBuffer {
        __unsafe_unretained id<MTLBuffer> buffer{};
        u64 offset{};
        u64 stride{};
    };
    std::array<VertexBuffer, 32> vertex_buffers{};
    __unsafe_unretained id<MTLBuffer> index_buffer{};
    u64 index_offset{};
    VkIndexType index_type{VK_INDEX_TYPE_UINT16};

    // Dynamic state (as the Vulkan side set it).
    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    bool viewports_dirty{true};
    bool scissors_dirty{true};
    bool last_scissor_empty{false};
    VkCullModeFlags cull_mode{};
    VkFrontFace front_face{VK_FRONT_FACE_COUNTER_CLOCKWISE};
    bool depth_test{}, depth_write{};
    VkCompareOp depth_compare{VK_COMPARE_OP_ALWAYS};
    bool stencil_test{};
    struct Face {
        VkStencilOp fail{}, pass{}, depth_fail{};
        VkCompareOp compare{VK_COMPARE_OP_ALWAYS};
        u32 compare_mask{0xff}, write_mask{0xff}, reference{};
    } front, back;
    bool depth_bias_enable{};
    float depth_bias[3]{}; ///< constant, clamp, slope
    float blend_constants[4]{};
    bool rasterizer_discard{};
};

/// The draw state a deferred patch draw needs (tessellation runs, FlushPending).
struct DrawSnap {
    std::shared_ptr<const MetalShadow::GraphicsEntry> graphics;
    std::array<u8, 256> push{};
    BindingMap bindings;
    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    VkCullModeFlags cull_mode{};
    VkFrontFace front_face{};
    bool depth_test{}, depth_write{}, stencil_test{}, depth_bias_enable{}, rasterizer_discard{};
    VkCompareOp depth_compare{};
    Owned::Face front, back;
    float depth_bias[3]{};
    float blend_constants[4]{};
};

/// A tessellated draw whose kernels ran and whose patch draw waits for the end of the run.
struct PendingPatch {
    DrawSnap snap;
    id<MTLBuffer> scratch;
    u64 control_offset{}, patch_offset{}, factor_offset{};
    u32 patches{}, output_control_points{};
    u32 instance{}; ///< the draw's instance (base instance of the patch draw)
};

/// Encodes the waiting patch draws (in the reopened pass). Every command except state setup and
/// another tessellated draw calls it first.
void FlushPending(Owned& o);

/// The device, queue and export entry point (from the layer's SetDevice).
void Init(VkDevice device, id<MTLCommandQueue> queue, PFN_vkExportMetalObjectsEXT export_objects,
          PFN_vkGetBufferDeviceAddress get_address);

/// Ends whatever encoder is open (before the command buffer is committed, at barriers, ...).
void EndEncoders(Owned& o);

/// Commits what is encoded so far and continues in a new command buffer (same queue, so in
/// order): the GPU starts on the frame while the rest is recorded. Also hands `keep` to the
/// committed one.
void CommitChunk(Owned& o);
/// Fenced ordering: keeps this command buffer's fences until the GPU is done with it.
void RetainFencesUntilDone(Owned& o);
/// Clears `objects` (freed in a command buffer's completion handler) and, with
/// BB_LONG_FRAMES, logs it when it takes 2 ms or more: completion handlers run in order on one
/// queue, so a slow one delays the completion of every command buffer after it.
template <typename Container>
inline void TimedRelease(const char* what, Container& objects) {
    static const bool log = std::getenv("BB_LONG_FRAMES") != nullptr;
    if (!log) {
        objects.clear();
        return;
    }
    const std::size_t count = objects.size();
    const auto start = std::chrono::steady_clock::now();
    objects.clear();
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (ms >= 2.0) {
        std::printf("Metal: completion handler released %zu %s in %.1f ms\n", count, what, ms);
    }
}

/// Drops any recorder/frame side state keyed by `Owned*` before `o` is deleted.
void ReleaseOwnedState(Owned& o);
/// Hands the command buffer's scratch buffers back to the pool once the GPU is done with it
/// (before commit).
void ReturnScratchWhenDone(Owned& o);

// Resource bookkeeping from the device functions the layer sees.
void SamplerCreated(VkSampler sampler, const VkSamplerCreateInfo* info);
void SamplerDestroyed(VkSampler sampler);
void ImageViewCreated(VkImageView view, const VkImageViewCreateInfo* info);
void ImageViewDestroyed(VkImageView view);
void DeviceAddressTaken(VkBuffer buffer);
/// The device's buffers (MetalLayer::BufferMade): their MTLBuffer and offset, looked up once.
void BufferMade(VkBuffer buffer);
/// Removes `buffer` from declared_buffers/declared_snapshot synchronously before deferred
/// destruction so future command buffers never encode useResources: on a retiring buffer,
/// while keeping it strongly retained in registered/address_buffers/residency until BufferGone.
void BufferRetiring(VkBuffer buffer);
void BufferGone(VkBuffer buffer);
/// A buffer only Metal has (placeholder `buffer`, `mtl` at offset 0).
void MetalBufferMade(VkBuffer buffer, id<MTLBuffer> mtl);
/// A registered buffer's device address (gpuAddress plus its offset), 0 when unknown.
u64 BufferAddress(VkBuffer buffer);
/// Images' textures (M4): `texture` for an image only Metal has, nil to export a MoltenVK image's
/// once. ImageGone drops the record.
void ImageMade(VkImage image, id<MTLTexture> texture);
void ImageGone(VkImage image);
/// A view of an image only Metal has, made in Metal and recorded under `view` (a placeholder);
/// false when Metal cannot make it.
bool MakeView(VkImageView view, const VkImageViewCreateInfo* info);

// Commands.
void Barrier(Owned& o);
void BeginRendering(Owned& o, const VkRenderingInfo* info);
void EndRendering(Owned& o);
void BindPipeline(Owned& o, VkPipelineBindPoint point, VkPipeline pipeline);
/// Compact descriptor binding packed straight into the scheduler recording chunk by
/// Metal::FrameRecorder::BindResources (avoids Vulkan WriteDescriptorSet indirection).
struct DirectBinding {
    u32 key{};
    u8 kind{};
    u64 handle{};
    u64 offset{};
    u64 range{};
};

void PushDescriptorSet(Owned& o, VkPipelineBindPoint point, u32 set, u32 count,
                       const VkWriteDescriptorSet* writes);
void PushDirectBindings(Owned& o, VkPipelineBindPoint point,
                        std::span<const DirectBinding> bindings);
void PushConstants(Owned& o, u32 offset, u32 size, const void* values);
/// Descriptor sets (the overlay, FSR): vkUpdateDescriptorSets contents, applied at bind.
void DescriptorSetsUpdated(u32 count, const VkWriteDescriptorSet* writes);
void BindDescriptorSets(Owned& o, VkPipelineBindPoint point, u32 first_set, u32 count,
                        const VkDescriptorSet* sets);
void BindVertexBuffers(Owned& o, u32 first, u32 count, const VkBuffer* buffers,
                       const VkDeviceSize* offsets, const VkDeviceSize* strides);
void BindIndexBuffer(Owned& o, VkBuffer buffer, VkDeviceSize offset, VkIndexType type);
void SetViewports(Owned& o, u32 count, const VkViewport* viewports);
void SetScissors(Owned& o, u32 count, const VkRect2D* scissors);
void Draw(Owned& o, u32 vertex_count, u32 instance_count, u32 first_vertex, u32 first_instance);
void DrawIndexed(Owned& o, u32 index_count, u32 instance_count, u32 first_index,
                 s32 vertex_offset, u32 first_instance);
void DrawIndirect(Owned& o, VkBuffer buffer, VkDeviceSize offset, u32 count, u32 stride,
                  bool indexed);
void Dispatch(Owned& o, u32 x, u32 y, u32 z);
void DispatchIndirect(Owned& o, VkBuffer buffer, VkDeviceSize offset);
void CopyBuffer(Owned& o, VkBuffer src, VkBuffer dst, u32 count, const VkBufferCopy* regions);
void FillBuffer(Owned& o, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, u32 data);
void UpdateBuffer(Owned& o, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size,
                  const void* data);
/// Writes a 4-byte or 8-byte label to GPU memory with a single staging allocation and encoder
/// (preserving strict hi-before-lo or single aligned 64-bit write ordering for guest polling).
void WriteLabel(Owned& o, VkBuffer dst, VkDeviceSize offset, u64 value, u32 num_bytes);
void CopyImage(Owned& o, VkImage src, VkImage dst, u32 count, const VkImageCopy* regions);
void CopyBufferToImage(Owned& o, VkBuffer src, VkImage dst, u32 count,
                       const VkBufferImageCopy* regions);
void CopyImageToBuffer(Owned& o, VkImage src, VkBuffer dst, u32 count,
                       const VkBufferImageCopy* regions);
void ClearColorImage(Owned& o, VkImage image, const VkClearColorValue* color, u32 count,
                     const VkImageSubresourceRange* ranges);
void ClearDepthStencilImage(Owned& o, VkImage image, const VkClearDepthStencilValue* value,
                            u32 count, const VkImageSubresourceRange* ranges);
void BlitImage(Owned& o, VkImage src, VkImage dst, u32 count, const VkImageBlit* regions,
               VkFilter filter);

/// The Metal texture of a Vulkan image (exported from MoltenVK, or the one it was made from).
id<MTLTexture> ImageTexture(VkImage image);

/// Buffers declared on every encoder (device-address use), for the reports.
size_t AddressBufferCount();

/// Commits any queued add/remove operations on the device-address MTLResidencySet outside
/// registered_mutex and maps_mutex. When `cmd` is on the main queue, retired buffers are
/// released in its completion handler.
void FlushResidency(id<MTLCommandBuffer> cmd = nil);

/// Counters for BB_FRAME_STATS-style reports (skipped work by reason).
struct Stats {
    std::atomic<u64> draws{}, dispatches{}, skipped_no_pipeline{}, skipped_tess{},
        skipped_emulated{}, skipped_discard{}, unsupported{}, tess_draws{}, tess_after_tess{};
};
Stats& GetStats();
/// The image of a view (VK_NULL_HANDLE: not known).
VkImage ImageOfView(VkImageView view);

} // namespace MetalFrame
