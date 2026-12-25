// SPDX-License-Identifier: GPL-2.0-or-later
// From Wooloomooloo2/bloodborne_mac_port (0b50589, GPL-2.0-or-later), adapted to bloodborne-runtime.
// bbport: from Huax-1839/bloodborne-macos (0f0cf54, GPL-2.0-or-later), renderer_metal/.

#pragma once

#include <array>
#include <atomic>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <unordered_set>

#include "common/types.h"
#include "video_core/renderer_metal/mtl_shader.h"
#include "video_core/renderer_vulkan/vk_pipeline_key.h"

namespace Metal {

class Device;

/// One vertex attribute of a draw, in the order of the fetch shader's attributes (the order of
/// GraphicsPipelineKey::vertex_buffer_formats, which holds the attribute's format). The Vulkan
/// key does not carry the locations or the step rates: GraphicsPipeline::GetVertexInputs derives
/// them from the fetch shader (`location = attrib.semantic`, instance rate and divisor from
/// GetStepRate and the VS's step_rate_0/1), the Metal draw path passes the same values here.
struct VertexAttribute {
    u32 location{};          ///< the VS input location (the fetch shader's semantic)
    bool per_instance{};     ///< vk::VertexInputRate::eInstance
    u32 divisor{1};          ///< per_instance: instances per step; 0 = the value is constant
    bool operator==(const VertexAttribute&) const = default;
};

/// What a render pipeline needs besides the Vulkan key and the shaders.
struct RenderPipelineInput {
    std::span<const VertexAttribute> vertex_attributes;
    /// A RectList pipeline whose vertex shader is the rewritten one (mtl_spirv_rectlist): it
    /// draws two plain triangles per rectangle, so the pipeline is a triangle list that needs no
    /// emulation (`primitive_type` Triangle, `primitive_emulated` false, `rect_list` true).
    bool rect_list_triangles{};
    /// The vertex shader given to GetRenderPipeline is a tessellation evaluation shader, compiled
    /// as a post-tessellation vertex function (CompileVariant::Kind::TessEval): the pipeline
    /// carries the tessellator's state (partition mode, factor format, winding, patch size from
    /// the shader's execution modes) and takes no vertex attributes (P4.4).
    bool tessellation_eval{};
    /// The vertex shader given to GetRenderPipeline is the geometry draw's pass-through function
    /// (mtl_geometry.h): the pipeline draws the strips the geometry kernel wrote, primitive type
    /// and topology class come from `geometry_output`, not from the key's (point list etc.).
    bool geometry{};
    GsOutputPrimitive geometry_output{GsOutputPrimitive::TriangleStrip};
    // Rasterizer discard (Vulkan: dynamic rasterizerDiscardEnable, regs.clipper_control.
    // dx_rasterization_kill) is not a pipeline option here: Metal accepts rasterizationEnabled =
    // NO only for a vertex function returning void, and the recompiler's vertex shaders return
    // their outputs. The draw recorder skips such draws instead.
};

// VertexBufferSlot (where an attribute's vertex buffer goes) is in mtl_shader.h.

struct RenderPipeline {
    RenderPipeline() = default;
    ~RenderPipeline(); // releases the retained Metal objects
    RenderPipeline(const RenderPipeline&) = delete;
    RenderPipeline& operator=(const RenderPipeline&) = delete;

    /// id<MTLRenderPipelineState> (+1); the function pointers keep the vertex and fragment
    /// functions alive so that the cache's identity check stays valid. For .mm files:
    /// (__bridge id<...>).
    void* state{};
    void* vertex_function{};
    void* fragment_function{};

    // ---- What the draw has to do with it (everything the key says that is not in the state) ----
    /// MTLPrimitiveType of the encoded draw; `primitive_emulated`: the guest topology has no
    /// Metal equivalent (fan, adjacency, patch lists incl. RectList/QuadList) and the backend
    /// rewrites the indices/vertices first (VkToMtl::PrimitiveType).
    u32 primitive_type{};
    bool primitive_emulated{};
    bool rect_list{};
    bool quad_list{};
    /// Encoder state taken from the key: setTriangleFillMode, setDepthClipMode.
    u32 fill_mode{};         ///< MTLTriangleFillMode
    bool fill_point{};       ///< polygon mode point: Metal has none (draws filled)
    bool depth_clip{};       ///< key.depth_clip_enable: MTLDepthClipModeClip, else Clamp
    bool provoking_vertex_last{};
    bool tessellation{};         ///< `vs` is the evaluation shader (RenderPipelineInput)
    bool geometry{};             ///< `vs` is a geometry draw's pass-through function
    u32 patch_control_points{};  ///< tessellation: the patch size of the draw (drawPatches)
    u32 sample_count{1};
    u32 num_color_attachments{}; ///< the key's (holes have pixel format Invalid)
    u32 depth_pixel_format{};    ///< MTLPixelFormat of the depth / stencil attachment, 0 = none
    u32 stencil_pixel_format{};
    std::array<u32, AmdGpu::NUM_COLOR_BUFFERS> color_pixel_formats{};

    /// One entry per attribute (RenderPipelineInput order). Slots are 30, 29, ...
    std::array<VertexBufferSlot, Vulkan::MaxVertexBufferCount> vertex_slots{};
    u32 num_vertex_slots{};

    /// Owned by the caller's shader cache, which keeps them as long as the pipeline cache lives;
    /// they hold the binding maps (push constants, buffer/texture/sampler slots).
    const CompiledShader* vs{};
    const CompiledShader* fs{}; ///< null for a depth-only pipeline

    /// Not mapped to Metal (see mtl_pso_cache.mm): logic op, depth bounds test, provoking
    /// vertex last, per-attachment sample counts that differ.
    Vulkan::GraphicsPipelineKey key;
};

/// One compute pipeline of the tessellation path (the vertex kernel, the control kernel).
struct TessKernel {
    TessKernel() = default;
    ~TessKernel();
    TessKernel(const TessKernel&) = delete;
    TessKernel& operator=(const TessKernel&) = delete;

    void* state{};    ///< id<MTLComputePipelineState> (+1)
    void* function{}; ///< id<MTLFunction> (+1)
    u32 max_total_threads{};
    u32 thread_execution_width{};
    const CompiledShader* shader{};
};

/// What PsoCache::GetTessellationPipeline builds from (P4.4).
struct TessellationInput {
    std::span<const VertexAttribute> vertex_attributes;
    /// The vertex shader compiled as a kernel, by index type (CompileVariant::index_type).
    std::array<const CompiledShader*, 3> vertex{};
    const CompiledShader* control{}; ///< the control shader's kernel
    const CompiledShader* eval{};    ///< the evaluation shader's post-tessellation function
};

/// A tessellated draw's pipelines (mtl_tessellation.h says what runs when): the vertex shader and
/// the control shader as compute kernels, the evaluation shader and the fragment shader as the
/// render pipeline.
struct TessellationPipeline {
    /// The render pipeline of the evaluation shader (`vs`) and the fragment shader.
    const RenderPipeline* render{};
    std::array<TessKernel, 3> vertex; ///< by index type: none, uint16, uint32
    TessKernel control;
    /// The vertex kernel's attributes (RenderPipelineInput order), the buffer slots of its stage
    /// input descriptor (kVertexBufferBase - index, as the render pipelines').
    std::array<VertexBufferSlot, Vulkan::MaxVertexBufferCount> vertex_slots{};
    u32 num_vertex_slots{};
    u32 input_control_points{};  ///< the key's patch size: vertices per patch
    u32 output_control_points{}; ///< the control shader's OutputVertices
    bool triangles{};            ///< the triangle domain (factors: 8 bytes), else quads (12)
    /// Bytes per element of the buffers between the stages (at least 16 each).
    u32 vertex_stride{};
    u32 control_point_stride{};
    u32 patch_stride{};
    u32 factor_stride{};
};

/// What PsoCache::GetGeometryPipeline builds from (P7.1).
struct GeometryPipelineInput {
    std::span<const VertexAttribute> vertex_attributes;
    /// The export shader (the pipeline's vertex stage) as a kernel, by index type.
    std::array<const CompiledShader*, 3> es{};
    const CompiledShader* gs{};           ///< the geometry kernel
    const CompiledShader* pass_through{}; ///< the render pipeline's vertex function
};

/// A geometry draw's pipelines (mtl_geometry.h says what runs when): the export shader and the
/// geometry shader as compute kernels, the pass-through function and the fragment shader as the
/// render pipeline (an indexed strip draw over the indices the geometry kernel wrote).
struct GeometryPipeline {
    const RenderPipeline* render{};
    std::array<TessKernel, 3> es; ///< by index type: none, uint16, uint32
    TessKernel gs;
    /// The export kernel's attributes (RenderPipelineInput order) and their stage-input slots.
    std::array<VertexBufferSlot, Vulkan::MaxVertexBufferCount> vertex_slots{};
    u32 num_vertex_slots{};
    GeometryInfo info;  ///< the geometry kernel's shape (CompiledShader::geometry)
    u32 es_stride{};    ///< bytes of one export output element
};

struct ComputePipeline {
    ComputePipeline() = default;
    ~ComputePipeline();
    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;

    void* state{};    ///< id<MTLComputePipelineState> (+1)
    void* function{}; ///< id<MTLFunction> (+1)
    /// The shader's LocalSize: threadsPerThreadgroup of a dispatch (the grid is a number of
    /// groups, as in Vulkan: dispatchThreadgroups).
    std::array<u32, 3> threads_per_group{1, 1, 1};
    u32 max_total_threads{}; ///< the state's limit; threads_per_group never exceeds it
    u32 thread_execution_width{};
    const CompiledShader* shader{};
};

/// The PSO builder (P3.2): Metal render/compute pipeline states from the pipeline cache core's
/// keys (D2, D5, D7). Metal::PipelineCache (mtl_pipeline_cache.h) is the core's cache and owns one.
/// Thread-safe: lookups take a shared lock; a miss builds the pipeline outside the lock (two
/// threads missing on the same key both build, the second result is dropped). Pointers returned
/// stay valid until the cache is destroyed. A failed build is remembered (the error is logged
/// once, with the shader hashes and the Metal error) and returns nullptr every time.
/// BB_GS_DEBUG=1 (read once): geometry draws use a constant magenta fragment function, no
/// blending, no depth write, and the draws log their first vertex records (P7.1c).
bool GeometryDebugEnabled();

class PsoCache {
public:
    /// `cache_dir` is the folder of the MSL cache (default: ShaderCompiler::DefaultCacheDir());
    /// the binary archive lives in it. Without a writable folder only the archive is lost.
    explicit PsoCache(Device& device, std::filesystem::path cache_dir = {});
    ~PsoCache(); // flushes the archive unless deferred

    /// `vs` is required, `fs` may be null (depth-only pass). The key must be the one the Vulkan
    /// cache computed for the same stages (stage_hashes name the shaders in the logs).
    const RenderPipeline* GetRenderPipeline(const Vulkan::GraphicsPipelineKey& key,
                                            const CompiledShader* vs, const CompiledShader* fs,
                                            const RenderPipelineInput& input);

    const ComputePipeline* GetComputePipeline(const Vulkan::ComputePipelineKey& key,
                                              const CompiledShader* cs);

    /// The pipelines of a tessellated draw (P4.4), or nullptr (logged once per key): the shader
    /// variants must agree on the structs between the stages (their TessLayout), the render
    /// pipeline is GetRenderPipeline's with `RenderPipelineInput::tessellation_eval`.
    const TessellationPipeline* GetTessellationPipeline(const Vulkan::GraphicsPipelineKey& key,
                                                        const TessellationInput& input,
                                                        const CompiledShader* fs);

    /// The pipelines of a geometry draw (P7.1), or nullptr (logged once per key). The render
    /// pipeline is GetRenderPipeline's with `RenderPipelineInput::geometry`.
    const GeometryPipeline* GetGeometryPipeline(const Vulkan::GraphicsPipelineKey& key,
                                                const GeometryPipelineInput& input,
                                                const CompiledShader* fs);

    /// The binary archive is written by the cache's own writer thread (never a pipeline build or
    /// the recording thread): once pipelines were compiled since the last write, it waits until
    /// kWriteInterval (10 s off iOS; 60 s on iOS for 16+ unwritten pipelines, 300 s on iOS for
    /// 1-15 unwritten pipelines) after the last write or cache creation, plus kQuietDebounce on iOS
    /// (10 s after the last compile unless 64+ pipelines are pending), then writes everything
    /// pending (unless deferred by the shrink guard below). A write is a fresh archive of every
    /// pipeline this session created or took from the archive (Metal cannot serialize one archive
    /// again after additions that reuse its functions), atomically (temp file + rename); pipelines
    /// of the old file this session never used are left out. The descriptor count is saved beside
    /// the file (`.count`). A crash, or a clean exit while deferred, loses unwritten pipelines
    /// since the last write.
    ///
    /// Flush: waits for a write in flight, then writes now if pipelines are pending and the write
    /// is not deferred. On a skipped-warm-up seen session (SetWarmArchiveProtected(true)), writes
    /// are deferred regardless of descriptor count. Otherwise, for a normal archive, writes are
    /// deferred without clearing pending
    /// pipelines until the replacement threshold (half the `.count` sidecar, or 64 descriptors if
    /// no sidecar exists and the file is at least 1 MiB) is met, unless 64 descriptors accumulate
    /// with fewer than 10% served from the archive (a stale archive). For a warm archive
    /// (`.count` tagged `warm`), the threshold is the full `.count` value and the stale-archive
    /// override is disabled. Returns true when nothing was
    /// pending, when the write was deferred, or when the write succeeded; false when the write
    /// failed. The destructor and bbgpu_flush_caches (bbgpu.h; called before _Exit in
    /// bbgpu_window_loop and on iOS background entry) run Flush. A write cut short by process exit
    /// leaves the old file intact (temp file + rename).
    bool Flush();
    /// Pauses the background archive writer and Flush() while warming pipelines into the archive so
    /// all warmed descriptors are written once at FinishWarmArchive(). Call before play starts.
    void BeginWarmArchive();
    /// Resumes the background writer, writes the archive once if pending (bypassing ShouldDefer so
    /// a completed warm-up is not discarded), reloads the freshly written file into `archive` for
    /// immediate lookup, and persists the full replacement floor with a `warm` tag in `.count`.
    /// When every warmed pipeline already hit the loaded archive, updates `.count` with the
    /// `warm` tag without rewriting or reloading. On success, retains the deduplicated descriptors
    /// so later play writes in the same session keep all warmed pipelines alongside new ones; on
    /// failure, clears them. Call before concurrent pipeline builds begin (updates
    /// `archive_loaded`). Returns true only when an archive is active on disk covering the warmed
    /// pipelines (false when disabled, empty, incomplete, any descriptor failed to add, or
    /// writing/reloading failed).
    bool FinishWarmArchive(bool complete = true);
    /// When true, defers play-time archive writes during a session that skipped warm-up so a
    /// partial zone visit cannot replace a warmed archive.
    void SetWarmArchiveProtected(bool protected_);
    /// True when the Metal binary archive is active on this PsoCache.
    bool ArchiveEnabled() const;
    /// Descriptor count stored in the `.count` sidecar beside `archive_path` (0 if missing).
    u64 ArchiveDescriptorCount() const;
    /// Raw CompiledShader pointers currently referenced by live cached pipelines.
    std::unordered_set<const CompiledShader*> ReferencedShaders() const;

    /// Set on a thread of the ahead-of-time compile: a render pipeline is built into Metal's own
    /// cache and released, not kept in this map. Unless `warming_to_archive` is also set, it is
    /// not added to the binary archive either (one holding every pipeline stops the game for over
    /// a minute when it loads).
    static inline thread_local bool warming = false;
    /// While `warming`: also record descriptors so FinishWarmArchive() saves them to the binary
    /// archive (used for the bounded seen-pipeline warm-up).
    static inline thread_local bool warming_to_archive = false;
    /// While warming: why the last render pipeline failed (Metal's error), for the step's summary.
    static inline thread_local std::string warm_error;

    struct Counters {
        std::atomic<u64> render_pipelines{};   ///< distinct render pipelines built (incl. failed)
        std::atomic<u64> compute_pipelines{};
        std::atomic<u64> tessellation_pipelines{}; ///< distinct tessellation pipelines built (incl. failed)
        std::atomic<u64> geometry_pipelines{};     ///< distinct geometry pipelines built (incl. failed)
        std::atomic<u64> failures{};           ///< render + compute builds that failed
        std::atomic<u64> archive_hits{};       ///< pipelines taken from the binary archive
        std::atomic<u64> archive_adds{};       ///< render pipelines compiled into a loaded archive
        /// Pipelines of every kind (render, tessellation, geometry, compute) built by the
        /// compiler rather than taken from the archive, with or without an archive.
        std::atomic<u64> compiled{};
        std::atomic<u64> archive_writes{};          ///< archive files written
        std::atomic<u64> archive_write_failures{};  ///< writes that failed
        std::atomic<u64> archive_add_failures{};    ///< descriptors a write could not add (left out)
        /// Microseconds spent in the Metal pipeline-state calls.
        std::atomic<u64> render_us{};
        std::atomic<u64> compute_us{};
    };
    const Counters& GetCounters() const {
        return counters;
    }
    const std::filesystem::path& ArchivePath() const {
        return archive_path;
    }
    bool ArchiveLoaded() const {
        return archive_loaded;
    }

    struct Impl; ///< Objective-C state (mtl_pso_cache.mm)

private:
    Device& device;
    std::filesystem::path archive_path;
    bool archive_loaded{}; ///< an existing archive file was opened
    Counters counters;
    std::unique_ptr<Impl> impl;

    bool WriteArchive(bool warm_flush = false); ///< caller holds flush_mutex
    void WriterLoop();
};

} // namespace Metal
