// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <pthread.h>
#ifdef __APPLE__
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#endif
#include <ranges>
#include <regex>
#include <string>
#include <thread>
#include <unordered_set>

#include "common/hash.h"
#include "common/io_file.h"
#include "common/path_util.h"
#include "common/thread.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/cache_storage.h"
#include "video_core/renderer_vulkan/vk_pipeline_ahead.h"
#include "video_core/renderer_vulkan/vk_shader_scan.h"
#include "video_core/renderer_vulkan/vk_backend_device.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/motion_history.h"
#include "video_core/renderer_vulkan/vk_draw_prep.h"
#include "video_core/renderer_vulkan/vk_frame_capture.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_serialization.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "bbport_guest_memory.h"
#include "bbport_render_boundary.h"
#include "bbport_settings.h"
#include "game_profile.h"
#include "bbport_toggles.h"
#include "video_core/renderer_vulkan/vk_metal_shadow.h"

extern thread_local sigjmp_buf* bb_assert_recover;

#include "video_core/renderer_vulkan/vk_presenter.h"
extern std::atomic<unsigned> bb_list_shaders_done, bb_list_shaders_total, bb_list_pipelines_done,
    bb_list_pipelines_total;
extern std::unique_ptr<Vulkan::Presenter> presenter;

namespace Vulkan {

namespace {
// bbport BB_FIXED_QUAD_PROBE (diagnostics). Read once: getenv takes the process's environment lock,
// and the draw-preparation workers asked for it on every draw (4% of their time, partly waiting
// for each other on that lock).
bool FixedQuadProbe() {
    static const bool enabled = std::getenv("BB_FIXED_QUAD_PROBE") != nullptr;
    return enabled;
}
bool FixedQuadTrianglesEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("BB_FIXED_QUAD_TRIANGLES");
        return env && env[0] == '1';
    }();
    return enabled;
}
// bbport: draws with a geometry shader stage are skipped where the GPU has none (Metal/MoltenVK).
// Logged once and then every 10000: a warning per draw (hundreds a frame) went through the log
// pipe into the launcher and cost frames by itself.
void NoteSkippedGeometryDraw() {
    static std::atomic<u64> skipped{0};
    const u64 n = skipped.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1 || n % 10000 == 0) {
        LOG_WARNING(Render_Vulkan, "Geometry shader stage unsupported: draw skipped ({} so far)", n);
    }
}
} // namespace

using Shader::HwStage;
using Shader::Output;
using Shader::SwStage;


static u32 MapOutputs(std::span<Shader::OutputMap, 3> outputs, const AmdGpu::VsOutputControl& ctl) {
    u32 num_outputs = 0;

    if (ctl.vs_out_misc_enable) {
        auto& misc_vec = outputs[num_outputs++];
        misc_vec[0] = ctl.use_vtx_point_size ? Output::PointSize : Output::None;
        misc_vec[1] = ctl.use_vtx_edge_flag
                          ? Output::EdgeFlag
                          : (ctl.use_vtx_gs_cut_flag ? Output::GsCutFlag : Output::None);
        misc_vec[2] =
            ctl.use_vtx_kill_flag
                ? Output::KillFlag
                : (ctl.use_vtx_render_target_idx ? Output::RenderTargetIndex : Output::None);
        misc_vec[3] = ctl.use_vtx_viewport_idx ? Output::ViewportIndex : Output::None;
    }

    if (ctl.vs_out_ccdist0_enable) {
        auto& ccdist0 = outputs[num_outputs++];
        ccdist0[0] = ctl.IsClipDistEnabled(0)
                         ? Output::ClipDist0
                         : (ctl.IsCullDistEnabled(0) ? Output::CullDist0 : Output::None);
        ccdist0[1] = ctl.IsClipDistEnabled(1)
                         ? Output::ClipDist1
                         : (ctl.IsCullDistEnabled(1) ? Output::CullDist1 : Output::None);
        ccdist0[2] = ctl.IsClipDistEnabled(2)
                         ? Output::ClipDist2
                         : (ctl.IsCullDistEnabled(2) ? Output::CullDist2 : Output::None);
        ccdist0[3] = ctl.IsClipDistEnabled(3)
                         ? Output::ClipDist3
                         : (ctl.IsCullDistEnabled(3) ? Output::CullDist3 : Output::None);
    }

    if (ctl.vs_out_ccdist1_enable) {
        auto& ccdist1 = outputs[num_outputs++];
        ccdist1[0] = ctl.IsClipDistEnabled(4)
                         ? Output::ClipDist4
                         : (ctl.IsCullDistEnabled(4) ? Output::CullDist4 : Output::None);
        ccdist1[1] = ctl.IsClipDistEnabled(5)
                         ? Output::ClipDist5
                         : (ctl.IsCullDistEnabled(5) ? Output::CullDist5 : Output::None);
        ccdist1[2] = ctl.IsClipDistEnabled(6)
                         ? Output::ClipDist6
                         : (ctl.IsCullDistEnabled(6) ? Output::CullDist6 : Output::None);
        ccdist1[3] = ctl.IsClipDistEnabled(7)
                         ? Output::ClipDist7
                         : (ctl.IsCullDistEnabled(7) ? Output::CullDist7 : Output::None);
    }

    return num_outputs;
}

const Shader::RuntimeInfo& PipelineCache::BuildRuntimeInfo(PipelineSelection& sel, HwStage stage,
                                                             SwStage l_stage) {
    auto& info = sel.runtime_infos[u32(l_stage)];
    const auto& regs = (*sel.regs);
    const auto BuildCommon = [&](const auto& program) {
        info.props.num_user_data = program.settings.num_user_regs;
        info.props.num_input_vgprs = program.settings.vgpr_comp_cnt;
        info.props.num_allocated_vgprs = program.NumVgprs();
        info.props.fp_denorm_mode32 = program.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = program.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = program.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = program.settings.fp_round_mode64;
    };
    info.Initialize(stage, l_stage);
    switch (stage) {
    case HwStage::Local: {
        BuildCommon(regs.ls_program);
        Shader::TessellationDataConstantBuffer tess_constants{};
        const auto* hull_info = sel.infos[u32(SwStage::TessellationControl)];
        hull_info->ReadTessConstantBuffer(tess_constants);
        info.hw.ls.ls_stride = tess_constants.ls_stride;
        break;
    }
    case HwStage::Hull:
        BuildCommon(regs.hs_program);
        break;
    case HwStage::Export:
        BuildCommon(regs.es_program);
        info.hw.es.vertex_data_size = regs.vgt_esgs_ring_itemsize;
        break;
    case HwStage::Geometry: {
        BuildCommon(regs.gs_program);
        info.hw.gs.num_outputs = MapOutputs(info.hw.gs.outputs, regs.vs_output_control);
        info.hw.gs.output_vertices = regs.vgt_gs_max_vert_out;
        info.hw.gs.num_invocations =
            regs.vgt_gs_instance_cnt.IsEnabled() ? regs.vgt_gs_instance_cnt.count : 1;
        if (regs.stage_enable.raw == AmdGpu::ShaderStageEnable::LsHsEsGs) {
            info.hw.gs.in_primitive = [&]() {
                switch (regs.tess_config.topology) {
                case AmdGpu::TessellationTopology::Point:
                    return AmdGpu::PrimitiveType::PointList;
                case AmdGpu::TessellationTopology::Line:
                    return AmdGpu::PrimitiveType::LineList;
                case AmdGpu::TessellationTopology::TriangleCw:
                case AmdGpu::TessellationTopology::TriangleCcw:
                    return AmdGpu::PrimitiveType::TriangleList;
                default:
                    UNREACHABLE();
                }
            }();
        } else {
            info.hw.gs.in_primitive = regs.primitive_type;
        }
        for (u32 stream_id = 0; stream_id < Shader::GsMaxOutputStreams; ++stream_id) {
            info.hw.gs.out_primitive[stream_id] =
                regs.vgt_gs_out_prim_type.GetPrimitiveType(stream_id);
        }
        info.hw.gs.in_vertex_data_size = regs.vgt_esgs_ring_itemsize;
        info.hw.gs.out_vertex_data_size = regs.vgt_gs_vert_itemsize[0];
        info.hw.gs.mode = regs.vgt_gs_mode.mode;
        const auto params_vc = AmdGpu::GetParams(regs.vs_program);
        info.hw.gs.vs_copy = params_vc.code;
        info.hw.gs.vs_copy_hash = params_vc.hash;
        DumpShader(info.hw.gs.vs_copy, info.hw.gs.vs_copy_hash, Shader::HwStage::Vertex, 0,
                   "copy.bin");
        break;
    }
    case HwStage::Vertex: {
        BuildCommon(regs.vs_program);
        info.hw.vs.user_clip_plane_mask = regs.clipper_control.user_clip_plane_enable;
        info.hw.vs.num_outputs = MapOutputs(info.hw.vs.outputs, regs.vs_output_control);
        info.hw.vs.emulate_depth_negative_one_to_one =
            !device.GetCapabilities().depth_clip_control &&
            regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW;
        info.hw.vs.clip_disable = regs.IsClipDisabled();
        info.hw.vs.motion_vectors = sel.motion;
        break;
    }
    case HwStage::Fragment: {
        BuildCommon(regs.ps_program);
        info.hw.fs.en_flags = regs.ps_input_ena;
        info.hw.fs.addr_flags = regs.ps_input_addr;
        info.hw.fs.num_inputs = regs.num_interp;
        info.hw.fs.front_face_all_bits = regs.barycentric_control.front_face_all_bits;
        info.hw.fs.num_samples =
            regs.ps_input_addr.sample_coverage_ena && regs.ps_input_ena.sample_coverage_ena
                ? regs.aa_config.NumSamples()
                : 1;
        info.hw.fs.z_export_format = regs.z_export_format;
        info.hw.fs.motion_vectors = sel.motion;
        u8 stencil_ref_export_enable = regs.depth_shader_control.stencil_op_val_export_enable |
                                       regs.depth_shader_control.stencil_test_val_export_enable;
        info.hw.fs.mrtz_mask = regs.depth_shader_control.z_export_enable |
                               (stencil_ref_export_enable << 1) |
                               (regs.depth_shader_control.mask_export_enable << 2) |
                               (regs.depth_shader_control.coverage_to_mask_enable << 3);
        const auto& cb0_blend = regs.blend_control[0];
        if (cb0_blend.enable) {
            info.hw.fs.dual_source_blending =
                LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.color_dst_factor) ||
                LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.color_src_factor);
            if (cb0_blend.separate_alpha_blend) {
                info.hw.fs.dual_source_blending |=
                    LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.alpha_dst_factor) ||
                    LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.alpha_src_factor);
            }
        } else {
            info.hw.fs.dual_source_blending = false;
        }
        const auto& ps_inputs = regs.ps_inputs;
        for (u32 i = 0; i < regs.num_interp; i++) {
            info.hw.fs.inputs[i] = {
                .param_index = u8(ps_inputs[i].input_offset),
                .is_default = bool(ps_inputs[i].use_default),
                .is_flat = bool(ps_inputs[i].flat_shade),
                .default_value = u8(ps_inputs[i].default_value),
            };
        }
        for (u32 i = 0; i < Shader::MaxColorBuffers; i++) {
            info.hw.fs.color_buffers[i] = sel.graphics_key.color_buffers[i];
            if (profile.free_colour && !info.hw.fs.dual_source_blending) {
                // One shader for every target: the export format is the shader's own (its
                // header gives the same value), only the number type shapes the output, and the
                // channel order comes with the draw (PushData::mrt_order).
                auto& color_buffer = info.hw.fs.color_buffers[i];
                const auto number_class = AmdGpu::GetNumberClass(color_buffer.num_format);
                color_buffer.export_format = regs.color_export_format.GetFormat(i);
                color_buffer.data_format = AmdGpu::DataFormat::FormatInvalid;
                color_buffer.num_format = number_class == AmdGpu::NumberClass::Uint
                                              ? AmdGpu::NumberFormat::Uint
                                          : number_class == AmdGpu::NumberClass::Sint
                                              ? AmdGpu::NumberFormat::Sint
                                              : AmdGpu::NumberFormat::Float;
                color_buffer.swizzle = AmdGpu::IdentityMapping;
            }
        }
        // Lowered user clip planes ride the same emulation path as guest-exported distances, so
        // the fragment side arms whenever the hardware vertex stage lowers them, keeping its input
        // locations in sync with the shifted vertex outputs.
        const bool lowers_user_clip_planes =
            regs.clipper_control.user_clip_plane_enable &&
            !regs.stage_enable.IsStageEnabled(static_cast<u32>(HwStage::Geometry));
        info.hw.fs.clip_distance_emulation =
            ((regs.vs_output_control.clip_distance_enable &&
              !regs.stage_enable.IsStageEnabled(static_cast<u32>(HwStage::Local))) ||
             lowers_user_clip_planes) &&
            profile.needs_clip_distance_emulation;
        break;
    }
    case HwStage::Compute: {
        const auto& cs_pgm = liverpool->GetCsRegs();
        info.props.num_user_data = cs_pgm.settings.num_user_regs;
        info.props.num_allocated_vgprs = cs_pgm.settings.num_vgprs * 4;
        info.props.fp_denorm_mode32 = cs_pgm.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = cs_pgm.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = cs_pgm.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = cs_pgm.settings.fp_round_mode64;
        info.hw.cs.workgroup_size = {cs_pgm.num_thread_x.full, cs_pgm.num_thread_y.full,
                                     cs_pgm.num_thread_z.full};
        info.hw.cs.tgid_enable = {cs_pgm.IsTgidEnabled(0), cs_pgm.IsTgidEnabled(1),
                                  cs_pgm.IsTgidEnabled(2)};
        info.hw.cs.shared_memory_size = cs_pgm.SharedMemSize();
        break;
    }
    default:
        break;
    }
    switch (l_stage) {
    case SwStage::Vertex:
        // Only a shader that reads the instance index sees these: the rest stay one shader.
        info.sw.vs.step_rate_0 = info.props.num_input_vgprs > 0 ? regs.vgt_instance_step_rate_0 : 0;
        info.sw.vs.step_rate_1 = info.props.num_input_vgprs > 1 ? regs.vgt_instance_step_rate_1 : 0;
        info.sw.vs.vertex_sgpr_offset = sel.draw_indirect_params.vertex_sgpr_offset;
        info.sw.vs.instance_sgpr_offset = sel.draw_indirect_params.instance_sgpr_offset;
        // The key's type: a quad list drawn as triangles has an ordinary vertex stage.
        // It changes only exports through the output map.
        info.sw.vs.tess_emulated_primitive =
            (stage != HwStage::Vertex || info.hw.vs.num_outputs != 0) &&
            (sel.graphics_key.prim_type == AmdGpu::PrimitiveType::RectList ||
             sel.graphics_key.prim_type == AmdGpu::PrimitiveType::QuadList);
        break;
    case SwStage::TessellationControl: {
        info.sw.tcs.num_input_control_points = regs.ls_hs_config.hs_input_control_points;
        info.sw.tcs.num_threads = regs.ls_hs_config.hs_output_control_points;
        info.sw.tcs.tess_type = regs.tess_config.type;
        info.sw.tcs.offchip_lds_enable = regs.hs_program.settings.oc_lds_en;
        break;
    }
    case SwStage::TessellationEval: {
        info.sw.tes.tess_type = regs.tess_config.type;
        info.sw.tes.tess_topology = regs.tess_config.topology;
        info.sw.tes.tess_partitioning = regs.tess_config.partitioning;
        break;
    }
    default:
        break;
    }
    return info;
}

/// bbport BB_ASYNC_PIPELINES: worker threads creating graphics pipelines (the driver's compile,
/// vkCreateGraphicsPipelines, with its own VkPipelineCache synchronization). Jobs run in order.
class PipelineCompiler {
public:
    explicit PipelineCompiler(u32 threads) {
        for (u32 i = 0; i < threads; ++i) {
            workers.emplace_back([this] { Run(); });
        }
    }
    ~PipelineCompiler() {
        {
            std::scoped_lock lk{mutex};
            stop = true;
        }
        cv.notify_all();
        for (auto& worker : workers) {
            worker.join();
        }
    }
    void Submit(std::function<void()> job) {
        {
            std::scoped_lock lk{mutex};
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
    }

private:
    void Run() {
        Common::SetCurrentThreadName("bb:PsoWorker");
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock lk{mutex};
                cv.wait(lk, [&] { return stop || !jobs.empty(); });
                if (jobs.empty()) {
                    return; // stopping, every job done
                }
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            job();
        }
    }
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    std::vector<std::thread> workers;
    bool stop = false;
};

PipelineCache::PipelineCache(VideoCore::Backend::Device& device_, AmdGpu::Liverpool* liverpool_,
                             u32 sparse_page_shift)
    : device{device_}, liverpool{liverpool_} {
    sel.regs = &liverpool->regs;
    // What the device's shaders can do; the rest comes from the game and the memory model.
    profile = device.ShaderProfile();
    profile.sparse_page_shift = sparse_page_shift;
    // bbport BB_LAYER_MEMORY: buffers over nearly all memory go through the page table.
    profile.paged_buffers = VideoCore::BufferCache::LayerPagedActive();
    // The game's buffer copy shader, from its profile (games/).
    profile.buffer_copy_shader_hash = Game::BufferCopyShader();
    WarmUp();
}


struct PipelineCache::PendingPipeline {
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;
    std::unique_ptr<GraphicsPipeline> pipeline;
    GraphicsPipeline::SerializationSupport sdata{};
    std::array<VideoCore::Backend::ShaderHandle, MaxShaderStages> modules{};
};

PipelineCache::~PipelineCache() = default;

// bbport: shader/pipeline compile time on the GPU thread, reported by BB_FRAME_STATS.
std::atomic<u64> g_bb_compile_ns;
std::atomic<u32> g_bb_compiles;
namespace {
struct CompileTimer {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~CompileTimer() {
        g_bb_compile_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - start)
                                   .count());
        ++g_bb_compiles;
    }
};
} // namespace

bool PipelineCache::PrepareGraphicsPipeline(PipelineSelection& worker_sel) {
    // Tessellation stages read constant buffers from memory at selection time: not prepared.
    if (worker_sel.regs->stage_enable.hs_en) {
        return false;
    }
    return RefreshGraphicsKey(worker_sel) && !worker_sel.worker->failed;
}

const GraphicsPipeline* PipelineCache::TryPreparedPipeline(const PreparedDraw& prepared) {
    if (prepared.state.load(std::memory_order_acquire) != PreparedDraw::Ready ||
        prepared.reg_checksum != liverpool->gfx_reg_checksum) {
        return nullptr;
    }
    // Same registers; the stage programs and their flattened user data (which also covers
    // everything read from guest memory for the specialization) must match as well. This is
    // the per-stage work GetProgram does on the regular path.
    const auto& regs = liverpool->regs;
    for (u32 i = 0; i < prepared.num_stages; ++i) {
        const auto& stage = prepared.stages[i];
        const auto* pgm = regs.ProgramForStage(static_cast<u32>(stage.hw_stage));
        if (!pgm || !pgm->Address<u32*>()) {
            return nullptr;
        }
        const auto params = AmdGpu::GetParams(*pgm);
        if (params.hash != stage.hash) {
            return nullptr;
        }
        auto& info = const_cast<Program*>(stage.program)->info;
        info.pgm_base = params.Base();
        info.user_data = params.user_data;
        // N2.3: a stage the worker filled from the draw state is filled again from this draw's
        // record and compared, without the walker; if it cannot be, the draw is prepared here.
        if (stage.from_state) {
            if (!BbRenderBoundary::GpuFlat(stage.program, info, stage.hw_stage)) {
                return nullptr;
            }
        } else {
            info.RefreshFlatBuf();
        }
        if (info.pgm_base != stage.pgm_base || info.flattened_ud_buf.size() != stage.flat_size ||
            std::memcmp(info.flattened_ud_buf.data(), stage.flat,
                        stage.flat_size * sizeof(u32)) != 0) {
            return nullptr;
        }
    }
    const auto it = graphics_pipelines.find(prepared.key);
    // A pipeline the driver could not create is empty: no pipeline, the draw is skipped.
    return it != graphics_pipelines.end() && it->second && it->second->Handle() ? it->second.get()
                                                                                : nullptr;
}

namespace {
/// bbport BB_ASYNC_PIPELINES: per render target (its address), how many frames in a row draws
/// went to it. Only the GPU thread (pipeline selection) touches it.
struct TargetStreak {
    u32 last_frame = ~0u;
    u32 frames = 0;
};
std::unordered_map<u64, TargetStreak> target_streaks;

/// The draw's render target: its first color buffer written, else its depth buffer, else 0.
u64 DrawTarget(const AmdGpu::Regs& regs) {
    if (regs.color_control.mode != AmdGpu::ColorControl::OperationMode::Disable) {
        for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
            if (regs.color_buffers[cb] && regs.color_target_mask.GetMask(cb)) {
                return regs.color_buffers[cb].Address();
            }
        }
    }
    return regs.depth_buffer.DepthValid() ? regs.depth_buffer.DepthAddress() : 0;
}

/// Counts the frames in a row a target is drawn to (once per frame and target).
void NoteDrawTarget(const AmdGpu::Regs& regs) {
    static u64 last_target = 0;
    static u32 last_frame = ~0u;
    const u32 frame = BbStats::frame_number.load(std::memory_order_relaxed);
    const u64 target = DrawTarget(regs);
    if (target == 0 || (target == last_target && frame == last_frame)) {
        return;
    }
    last_target = target;
    last_frame = frame;
    auto& streak = target_streaks[target];
    if (streak.last_frame != frame) {
        streak.frames = streak.last_frame + 1 == frame ? streak.frames + 1 : 1;
        streak.last_frame = frame;
    }
}
} // namespace

const GraphicsPipeline* PipelineCache::GetGraphicsPipeline(const DrawIndirectParams params,
                                                           const PreparedDraw* prepared,
                                                           bool indirect, bool allow_fixed_quad) {
    used_prepared = nullptr;
    ResetStageSharpCaches();
    sel.indirect = indirect;
    sel.allow_fixed_quad = allow_fixed_quad;
    NoteDrawTarget(liverpool->regs);
    // Prepared workers currently decline hull shaders. Keep this guard if they gain that support:
    // their original tessellation pipeline must not hide an opted-in fixed-quad selection.
    const bool try_prepared = !allow_fixed_quad || !FixedQuadTrianglesEnabled() || indirect ||
        liverpool->regs.stage_enable.raw != AmdGpu::ShaderStageEnable::VgtStages::LsHs;
    if (prepared && try_prepared) {
        if (const auto* pipeline = TryPreparedPipeline(*prepared)) {
            used_prepared = prepared;
            return pipeline;
        }
    }

    // 1,024-entry (512 sets x 2-way) direct-draw pipeline cache. Bypassed whenever
    // motion_possible, RectList/QuadList, fixed_quad/!allow_fixed_quad, FrameCapture, or
    // non-direct draw.
    bool use_direct_pipe_cache = false;
    DirectPipelineKey dkey{};
    size_t dset_idx = 0;
    const GraphicsPipeline* memo_pipeline = nullptr;
    static const bool direct_pipe_check = [] {
        const char* env = std::getenv("BB_DIRECT_PIPE_CHECK");
        return env && env[0] == '1';
    }();
    static std::atomic<u64> direct_pipe_checks{0};
    static std::atomic<u64> direct_pipe_mismatches{0};
    if (!prepared && !indirect && allow_fixed_quad && !FrameCapture::Active()) {
        const auto& regs = liverpool->regs;
        const auto prim = regs.primitive_type;
        if (regs.stage_enable.raw == AmdGpu::ShaderStageEnable::VgtStages::Vs &&
            prim != AmdGpu::PrimitiveType::RectList && prim != AmdGpu::PrimitiveType::QuadList) {
            const bool skip_cb_binding =
                regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
            bool motion_possible = false;
            if (Shader::MotionVectors::positions_address != 0 &&
                !regs.color_buffers[Shader::MotionVectors::Output] &&
                regs.depth_buffer.DepthValid() && regs.depth_buffer.NumSamples() == 1 &&
                !regs.IsClipDisabled() && !skip_cb_binding) {
                u32 bound = 0;
                for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
                    bound += (regs.color_buffers[cb] && regs.color_target_mask.GetMask(cb)) ? 1 : 0;
                }
                motion_possible = bound >= 5;
            }
            BbRenderBoundary::GpuDirectPipeKeys dpk{};
            if (!motion_possible && BbRenderBoundary::GetGpuDirectPipeKeys(dpk)) {
                u32 export_fmt = 0;
                std::memcpy(&export_fmt, &regs.color_export_format, sizeof(export_fmt));
                const bool db_z_valid = regs.depth_buffer.DepthValid();
                const bool db_s_valid = regs.depth_buffer.StencilValid();
                const bool db_enabled = db_z_valid || db_s_valid;
                const u32 db_z_fmt =
                    db_z_valid ? static_cast<u32>(regs.depth_buffer.z_info.format) : 0u;
                const u32 db_s_fmt =
                    db_s_valid ? static_cast<u32>(regs.depth_buffer.stencil_info.format) : 0u;
                const u32 db_samples = db_enabled ? regs.depth_buffer.NumSamples() : 1u;
                const u64 misc_bits =
                    (u64(regs.clipper_control.ZclipEnable() ? 1u : 0u) << 0) |
                    (u64(static_cast<u32>(regs.clipper_control.clip_space)) << 1) |
                    (u64(regs.depth_render_override.disable_viewport_clamp ? 1u : 0u) << 2) |
                    (u64(static_cast<u32>(regs.polygon_control.provoking_vtx_last)) << 3) |
                    (u64(static_cast<u32>(regs.polygon_control.PolyMode())) << 4) |
                    (u64(static_cast<u32>(regs.color_control.rop3)) << 8) |
                    (u64(static_cast<u32>(regs.color_control.mode)) << 16) |
                    (u64(db_z_fmt & 0x3u) << 24) |
                    (u64(db_s_fmt & 0x1u) << 26) |
                    (u64(db_samples & 0x1fu) << 27);
                // Mix active color buffer metadata and target mask so stale unbound CB registers
                // left behind by PM4 fallbacks cannot collide with zeroed DirectRtDtCache entries.
                u64 cb_info_hash = 0xcbf29ce484222325ull ^ u64(regs.color_target_mask.raw);
                cb_info_hash *= 0x100000001b3ull;
                if (!skip_cb_binding) {
                    for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
                        const auto& col_buf = regs.color_buffers[cb];
                        if (col_buf && regs.color_target_mask.GetMask(cb)) {
                            const u64 v = (u64(col_buf.info.raw) << 32) |
                                          (u64(col_buf.NumSamples()) << 4) | u64(cb);
                            cb_info_hash ^= v;
                            cb_info_hash *= 0x100000001b3ull;
                        }
                    }
                }
                dkey.prog_key = dpk.prog_key;
                dkey.rast_key = dpk.rast_key;
                dkey.blend_key = dpk.blend_key;
                dkey.ds_key = dpk.ds_key;
                dkey.rt_dt_key = dpk.rt_dt_key;
                dkey.vs_sig = dpk.vs_sig;
                dkey.ps_sig = dpk.ps_sig;
                dkey.misc_bits = misc_bits;
                dkey.cb_info_hash = cb_info_hash;
                dkey.color_shader_mask = regs.color_shader_mask.raw;
                dkey.color_export_format = export_fmt;
                dkey.prim_type = static_cast<u8>(prim);
                dkey.prim_restart_enable = static_cast<u8>(regs.enable_primitive_restart & 1u);
                const u64 h = XXH3_64bits(&dkey, sizeof(dkey));
                dset_idx = size_t(h) & (direct_pipeline_cache.size() - 1u);
                use_direct_pipe_cache = true;
                auto& set = direct_pipeline_cache[dset_idx];
                for (int w = 0; w < 2; ++w) {
                    if (set.ways[w].valid && set.ways[w].key == dkey) {
                        set.next_victim = u8(w ^ 1);
                        memo_pipeline = set.ways[w].pipeline;
                        if (!direct_pipe_check) {
                            auto refresh_stage = [&](Program* prog, Shader::HwStage hw_stage) {
                                const auto* pgm = regs.ProgramForStage(static_cast<u32>(hw_stage));
                                if (!pgm || !pgm->Address<u32*>()) {
                                    return false;
                                }
                                auto& info = prog->info;
                                info.pgm_base = pgm->Address<VAddr>();
                                info.user_data = pgm->user_data;
                                if (!BbRenderBoundary::GpuStageFlat(prog, info, hw_stage)) {
                                    if (info.srt_info.walker_func) {
                                        return false;
                                    }
                                    info.RefreshFlatBuf();
                                }
                                return true;
                            };
                            Program* vs_p = set.ways[w].vs_prog;
                            Program* ps_p = set.ways[w].ps_prog;
                            const bool ps_enabled = regs.stage_enable.IsStageEnabled(
                                static_cast<u32>(Shader::HwStage::Fragment));
                            const auto* ps_pgm =
                                ps_enabled
                                    ? regs.ProgramForStage(static_cast<u32>(Shader::HwStage::Fragment))
                                    : nullptr;
                            const bool ps_active = ps_pgm && ps_pgm->Address<u32*>();
                            if (vs_p && (ps_p != nullptr) == ps_active &&
                                refresh_stage(vs_p, Shader::HwStage::Vertex) &&
                                (!ps_p || refresh_stage(ps_p, Shader::HwStage::Fragment))) {
                                return memo_pipeline;
                            }
                            memo_pipeline = nullptr;
                        }
                        break;
                    }
                }
            }
        }
    }

    sel.draw_indirect_params = params;
    if (!RefreshGraphicsKey(sel)) {
        if (direct_pipe_check && memo_pipeline) {
            const u64 mm = direct_pipe_mismatches.fetch_add(1, std::memory_order_relaxed) + 1;
            std::printf("DirectPipelineCache MISMATCH #%llu: memo=%p full=nullptr\n",
                        static_cast<unsigned long long>(mm), static_cast<const void*>(memo_pipeline));
        }
        return nullptr;
    }
    const auto store_direct_pipe = [&](const GraphicsPipeline* pipe) {
        if (use_direct_pipe_cache && pipe && pipe->Handle() &&
            !pipe->GetGraphicsKey().fixed_quad_outer && !sel.motion) {
            auto& set = direct_pipeline_cache[dset_idx];
            if (memo_pipeline && direct_pipe_check) {
                const u64 checks = direct_pipe_checks.fetch_add(1, std::memory_order_relaxed) + 1;
                if (memo_pipeline != pipe) {
                    const u64 mm = direct_pipe_mismatches.fetch_add(1, std::memory_order_relaxed) + 1;
                    std::printf("DirectPipelineCache MISMATCH #%llu/%llu: memo=%p full=%p "
                                "(prog=%#llx rast=%#llx blend=%#llx ds=%#llx rtdt=%#llx prim=%u)\n",
                                static_cast<unsigned long long>(mm),
                                static_cast<unsigned long long>(checks),
                                static_cast<const void*>(memo_pipeline),
                                static_cast<const void*>(pipe),
                                static_cast<unsigned long long>(dkey.prog_key),
                                static_cast<unsigned long long>(dkey.rast_key),
                                static_cast<unsigned long long>(dkey.blend_key),
                                static_cast<unsigned long long>(dkey.ds_key),
                                static_cast<unsigned long long>(dkey.rt_dt_key),
                                u32(dkey.prim_type));
                } else if ((checks % 100000ull) == 0ull) {
                    std::printf("DirectPipelineCache CHECK: %llu checks, %llu mismatches\n",
                                static_cast<unsigned long long>(checks),
                                static_cast<unsigned long long>(
                                    direct_pipe_mismatches.load(std::memory_order_relaxed)));
                }
            }
            if (!memo_pipeline || memo_pipeline != pipe) {
                Program* vs_p = sel.programs[static_cast<u32>(Shader::SwStage::Vertex)];
                Program* ps_p = sel.programs[static_cast<u32>(Shader::SwStage::Fragment)];
                if (vs_p) {
                    const u8 victim = set.next_victim & 1u;
                    set.ways[victim] = {dkey, pipe, vs_p, ps_p, true};
                    set.next_victim = u8(victim ^ 1u);
                }
            }
        }
    };
    if (const auto found = graphics_pipelines.find(sel.graphics_key); found != graphics_pipelines.end()) {
        // One the driver could not create stays empty: its draws are skipped every time, not
        // only the first (binding it crashed MoltenVK).
        const GraphicsPipeline* pipe = found->second && found->second->Handle() ? found->second.get() : nullptr;
        store_direct_pipe(pipe);
        return pipe;
    }
    // bbport BB_ASYNC_PIPELINES: being compiled on a worker, or to be.
    const bool skippable = AsyncSkippable(sel, indirect);
    if (const auto pending = pending_graphics.find(sel.graphics_key); pending != pending_graphics.end()) {
        const std::shared_ptr<PendingPipeline> job = pending->second;
        {
            std::unique_lock lk{job->mutex};
            if (!job->done) {
                if (skippable) {
                    ++async_skipped;
                    return nullptr; // drawn from the frame its pipeline is ready
                }
                // A pass that is not drawn every frame needs it now: the wait is compile time.
                const auto start = std::chrono::steady_clock::now();
                job->cv.wait(lk, [&] { return job->done; });
                g_bb_compile_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - start)
                                           .count());
                ++async_waited;
            }
        }
        pending_graphics.erase(sel.graphics_key);
        return FinishPipeline(sel.graphics_key, *job);
    }
    if (skippable) {
        if (!compiler) {
            const char* env = std::getenv("BB_ASYNC_PIPELINE_THREADS");
            const u32 threads = env && *env ? u32(std::strtoul(env, nullptr, 10))
                                            : std::clamp(std::thread::hardware_concurrency() / 4, 1u, 4u);
            compiler = std::make_unique<PipelineCompiler>(std::max(threads, 1u));
            std::printf("GPU: new pipelines of passes drawn every frame compile on %u threads "
                        "(BB_ASYNC_PIPELINES=0: on the GPU thread, the game waits)\n",
                        std::max(threads, 1u));
        }
        auto job = std::make_shared<PendingPipeline>();
        job->modules = sel.modules;
        pending_graphics.emplace(sel.graphics_key, job);
        ++async_started;
        ++g_bb_compiles;
        compiler->Submit([this, job, key = sel.graphics_key, infos = sel.infos,
                          runtime_infos = sel.runtime_infos, fetch = sel.fetch_shader,
                          modules = sel.modules]() mutable {
            GraphicsPipeline::SerializationSupport sdata{};
            auto pipeline = std::make_unique<GraphicsPipeline>(
                device, profile, key, infos, runtime_infos, fetch,
                modules, sdata, false);
            std::scoped_lock lk{job->mutex};
            job->pipeline = std::move(pipeline);
            job->sdata = std::move(sdata);
            job->done = true;
            job->cv.notify_all();
        });
        sel.fetch_shader.reset();
        return nullptr;
    }
    const auto [it, is_new] = graphics_pipelines.try_emplace(sel.graphics_key);
    if (is_new) {
        const auto pipeline_hash = std::hash<GraphicsPipelineKey>{}(sel.graphics_key);
        LOG_INFO(Render_Vulkan, "Compiling graphics pipeline {:#x}", pipeline_hash);
        CompileTimer timer;

        GraphicsPipeline::SerializationSupport sdata{};
        it.value() = std::make_unique<GraphicsPipeline>(
            device, profile, sel.graphics_key, sel.infos,
            sel.runtime_infos, sel.fetch_shader, sel.modules, sdata, false);

        NoteForCompile(sel);
        // MoltenVK can reject a pipeline even when its shaders compiled. Never persist its key:
        // preloading that key would reject it again and discard the entire shader cache.
        if (!sel.graphics_key.fixed_quad_outer && it.value() && it.value()->Handle()) {
            RegisterPipelineData(sel.graphics_key, pipeline_hash, sdata);
        }
        ++num_new_pipelines;

        if (EmulatorSettings.IsShaderCollect()) {
            for (auto stage = 0; stage < MaxShaderStages; ++stage) {
                if (sel.infos[stage]) {
                    auto& m = sel.modules[stage];
                    module_related_pipelines[m].emplace_back(sel.graphics_key);
                }
            }
        }
        sel.fetch_shader.reset();
    }
    // A pipeline the driver could not create is empty: no pipeline, the draw is skipped.
    const GraphicsPipeline* pipe = it->second && it->second->Handle() ? it->second.get() : nullptr;
    store_direct_pipe(pipe);
    return pipe;
}

enum class ShaderCompileMode { Off, Seen, All };

static ShaderCompileMode ParseShaderCompileMode() {
    const char* env = std::getenv("BB_SHADER_COMPILE");
    if (!env || !*env || (env[0] == '0' && env[1] == '\0')) {
        return ShaderCompileMode::Off;
    }
    const std::string_view mode{env};
    if (mode == "seen") {
        return ShaderCompileMode::Seen;
    }
    return ShaderCompileMode::All;
}

static bool ArchiveExplicitlyOff() {
    const char* val = std::getenv("MTL_SHADER_VALIDATION");
    if (val && val[0] == '1') {
        return false;
    }
    const char* env = std::getenv("BB_METAL_ARCHIVE");
    return env && env[0] == '0';
}

void PipelineCache::NoteForCompile(const PipelineSelection& selection) {
    constexpr u32 vertex = u32(SwStage::Vertex), fragment = u32(SwStage::Fragment);
    static const bool wanted = [] {
        if (ParseShaderCompileMode() != ShaderCompileMode::Off) {
            return true;
        }
        const char* note = std::getenv("BB_PIPELINE_NOTE");
        return note && *note && note[0] != '0';
    }();
    if (!wanted || !device.GetCapabilities().free_colour || !selection.infos[vertex] ||
        selection.graphics_key.fixed_quad_outer) {
        return;
    }
    constexpr u32 control = u32(SwStage::TessellationControl), eval = u32(SwStage::TessellationEval),
                  geom = u32(SwStage::Geometry);
    const bool tessellated = selection.infos[control] && selection.infos[eval];
    const bool geometry = selection.infos[geom] && !tessellated;
    if (geometry &&
        (selection.infos[geom]->stores.GetAny(Shader::IR::Attribute::RenderTargetIndex) ||
         selection.infos[geom]->stores.GetAny(Shader::IR::Attribute::ViewportIndex))) {
        return; // Metal's geometry shader emulator does not support layered/viewport outputs yet
    }
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if (selection.infos[stage] && stage != vertex && stage != fragment &&
            !(tessellated && (stage == control || stage == eval)) &&
            !(geometry && stage == geom)) {
            return; // the step builds vertex/pixel, tessellated, and ES+GS draws (skipping LsHsEsGs)
        }
    }
    // A tessellated draw: its vertex program is the local one, and the key keeps the hull and
    // domain programs where it keeps their stage hashes. A geometry draw: its vertex program is
    // the export one, and the key keeps the geometry program in stage_hashes[Geometry].
    auto key = selection.graphics_key;
    if (tessellated) {
        key.stage_hashes[control] = selection.infos[control]->pgm_hash;
        key.stage_hashes[eval] = selection.infos[eval]->pgm_hash;
    }
    if (geometry) {
        key.stage_hashes[geom] = selection.infos[geom]->pgm_hash;
    }
    NotePipeline(Common::FS::GetUserPath(Common::FS::PathType::CacheDir) / "pipelines-seen.bin",
                 {.vertex = selection.infos[vertex]->pgm_hash,
                  .pixel = selection.infos[fragment] ? selection.infos[fragment]->pgm_hash : 0,
                  .key = key});
}

void PipelineCache::NoteComputeForCompile(const Shader::Info& info) {
    static const bool wanted = [] {
        if (ParseShaderCompileMode() != ShaderCompileMode::Off) {
            return true;
        }
        const char* note = std::getenv("BB_PIPELINE_NOTE");
        return note && *note && note[0] != '0';
    }();
    if (!wanted || !device.GetCapabilities().free_colour || info.pgm_hash == 0) {
        return;
    }
    if (info.buffers.size() > ComputeSeenSpec::MaxBindings ||
        info.images.size() > ComputeSeenSpec::MaxBindings) {
        return; // partial binding specs would translate the wrong compute shader
    }
    const bool has_formatted_buffer = std::ranges::any_of(
        info.buffers, [](const auto& buffer) { return buffer.is_formatted; });
    if (info.FlatUserData().empty() && (has_formatted_buffer || !info.images.empty())) {
        return;
    }
    ComputeSeenSpec spec{};
    spec.magic = 1;
    const size_t nbuf = info.buffers.size();
    const size_t nimg = info.images.size();
    spec.num_buffers = u8(nbuf);
    spec.num_images = u8(nimg);
    for (size_t i = 0; i < nbuf; ++i) {
        if (!info.buffers[i].is_formatted) {
            continue;
        }
        const AmdGpu::Buffer b = info.buffers[i].GetSharp(info);
        if (!b.Valid()) {
            continue;
        }
        // Store raw GCN format bitfields so replay applies RemapSwizzle/MapNumberConversion once.
        spec.buffers[i] = {
            .stride = u16(std::min<u32>(b.GetStride(), 0xffffu)),
            .data_format = u8(b.data_format),
            .num_format = u8(b.num_format),
            .swizzle = u16((u32(b.dst_sel_x) << 12) | (u32(b.dst_sel_y) << 8) |
                           (u32(b.dst_sel_z) << 4) | u32(b.dst_sel_w)),
        };
    }
    for (size_t i = 0; i < nimg; ++i) {
        const AmdGpu::Image img = info.images[i].GetSharp(info);
        if (!img.Valid()) {
            continue;
        }
        // Store raw GCN format/type bitfields and IsCube() (GetType() collapses Cube to 2DArray).
        spec.images[i] = {
            .stride = 1,
            .data_format = u8(img.data_format),
            .num_format = u8(img.num_format),
            .swizzle = u16((u32(img.dst_sel_x) << 12) | (u32(img.dst_sel_y) << 8) |
                           (u32(img.dst_sel_z) << 4) | u32(img.dst_sel_w)),
            .image_type = u8(img.type),
        };
        if (img.IsCube()) {
            spec.cubes_mask |= (1ull << i);
        }
    }
    AheadPipeline entry{};
    WriteComputeSpec(entry, info.pgm_hash, spec);
    NotePipeline(Common::FS::GetUserPath(Common::FS::PathType::CacheDir) / "pipelines-seen.bin",
                 entry);
}

const GraphicsPipeline* PipelineCache::FinishPipeline(const GraphicsPipelineKey& key,
                                                      PendingPipeline& job) {
    const auto pipeline_hash = std::hash<GraphicsPipelineKey>{}(key);
    if (!key.fixed_quad_outer && job.pipeline && job.pipeline->Handle()) {
        RegisterPipelineData(key, pipeline_hash, job.sdata);
    }
    ++num_new_pipelines;
    if (EmulatorSettings.IsShaderCollect()) {
        for (const auto module : job.modules) {
            if (module) {
                module_related_pipelines[module].emplace_back(key);
            }
        }
    }
    auto& slot = graphics_pipelines[key];
    slot = std::move(job.pipeline);
    return slot && slot->Handle() ? slot.get() : nullptr;
}

bool PipelineCache::AsyncSkippable(const PipelineSelection& selection, bool indirect) {
    // Only a pass drawn every frame may go without a draw for a frame or two (its render target
    // drawn to in each of the last frames, below). A one-time render compiles at once, as during
    // loading screens (a frame of fewer than 300 draws before this one). The pipeline must not
    // depend on the draw's vertex buffers (VK_EXT_vertex_input_dynamic_state). A size rule (the
    // scene's, the output's) missed most passes: many set a 16384 scissor.
    static const bool enabled = [] {
        const char* env = std::getenv("BB_ASYNC_PIPELINES");
        return !(env && env[0] == '0');
    }();
    if (!enabled || !device.GetCapabilities().dynamic_vertex_input || !selection.regs) {
        return false;
    }
    static u32 frame_seen = ~0u;
    static u64 draws_at_start = 0, last_frame_draws = 0;
    const u32 frame = BbStats::frame_number.load(std::memory_order_relaxed);
    const u64 draws = BbStats::draws.load(std::memory_order_relaxed);
    if (frame != frame_seen) {
        last_frame_draws = draws - draws_at_start;
        draws_at_start = draws;
        frame_seen = frame;
        static u32 printed = 0;
        const u32 second = BbStats::coarse_second.load(std::memory_order_relaxed);
        if (async_started != 0 && second - printed >= 5) {
            printed = second;
            std::printf("GPU: %llu pipelines compiled in the background, %llu draws went without "
                        "theirs meanwhile, %llu waited for one\n",
                        (unsigned long long)async_started, (unsigned long long)async_skipped,
                        (unsigned long long)async_waited);
            async_started = async_skipped = async_waited = 0;
        }
    }
    if (last_frame_draws < 300) {
        return false;
    }
    // A full-screen pass (one triangle or quad: lighting, fog, post-processing) waits for its
    // pipeline: going without one for a frame left whole frames grey. So does an indirect draw
    // (its size unknown here). What may go without is geometry, which shows a frame later.
    constexpr u32 FullScreenIndices = 12;
    if (indirect || selection.regs->num_indices <= FullScreenIndices) {
        return false;
    }
    // A pass drawn every frame: its render target drawn to in each of the last 8 frames (the
    // scene, the output, shadow maps, half-size and depth-only passes alike). A one-time render
    // (a face baked for a character, a texture made once) goes to a target new or used now and
    // then: compiled at once, as before.
    constexpr u32 PerFrameStreak = 8;
    const u64 target = DrawTarget(*selection.regs);
    const auto streak = target_streaks.find(target);
    return target != 0 && streak != target_streaks.end() && streak->second.frames >= PerFrameStreak;
}

const ComputePipeline* PipelineCache::GetComputePipeline() {
    ResetStageSharpCaches();
    if (!RefreshComputeKey()) {
        return nullptr;
    }
    const auto [it, is_new] = compute_pipelines.try_emplace(compute_key);
    if (is_new) {
        const auto pipeline_hash = std::hash<ComputePipelineKey>{}(compute_key);
        LOG_INFO(Render_Vulkan, "Compiling compute pipeline {:#x}", pipeline_hash);
        CompileTimer timer;

        ComputePipeline::SerializationSupport sdata{};
        it.value() = std::make_unique<ComputePipeline>(
            device, profile, compute_key, *sel.infos[0],
            sel.modules[0], sdata, false);
        RegisterPipelineData(compute_key, sdata);
        if (it.value() && it.value()->Handle()) {
            NoteComputeForCompile(*sel.infos[0]);
        }
        ++num_new_pipelines;

        if (EmulatorSettings.IsShaderCollect()) {
            auto& m = sel.modules[0];
            module_related_pipelines[m].emplace_back(compute_key);
        }
    }
    return it->second.get();
}

bool QuadsAsTriangles() {
    static const bool enabled = [] {
        // Off by default: the game draws no quad lists where measured (its tessellated draws
        // are rect lists, ~44 per frame in the clinic), so this path has not run there yet.
        const char* env = std::getenv("BB_QUADS_AS_TRIANGLES");
        return env && env[0] == '1';
    }();
    return enabled;
}

bool RectsAsTriangles() {
    static const bool enabled = [] {
        const char* env = std::getenv("BB_RECTS_AS_TRIANGLES");
        return !env || env[0] != '0';
    }();
    return enabled;
}

/// bbport: the vertex stage of a rect list can be drawn as triangles with corners the CPU adds:
/// a passthrough (Info::rect_position_attr) of 32-bit float attributes, position per vertex.
static bool RectPassthrough(const PipelineSelection& sel) {
    using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
    if (sel.regs->stage_enable.raw != AmdGpu::ShaderStageEnable::VgtStages::Vs) {
        return false;
    }
    const auto* vs = sel.infos[static_cast<u32>(Shader::SwStage::Vertex)];
    if (!vs || vs->rect_position_attr < 0 || !sel.fetch_shader) {
        return false;
    }
    bool position = false;
    for (const auto& attrib : sel.fetch_shader->attributes) {
        const bool is_position = attrib.semantic == u32(vs->rect_position_attr);
        if (attrib.GetStepRate() != InstanceIdType::None) {
            if (is_position) {
                return false;
            }
            continue;
        }
        const auto buffer = attrib.GetSharp(*vs);
        const u32 components = RectAttributeComponents(
            LiverpoolToVK::SurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt()));
        if (components == 0) {
            return false;
        }
        if (is_position) {
            position = vs->rect_position_comp[0] < components &&
                       vs->rect_position_comp[1] < components;
        }
    }
    return position;
}

u32 RectAttributeComponents(VideoCore::Backend::Format format) {
    using VideoCore::Backend::Format;
    switch (format) {
    case Format::R32Sfloat:
        return 1;
    case Format::R32G32Sfloat:
        return 2;
    case Format::R32G32B32Sfloat:
        return 3;
    case Format::R32G32B32A32Sfloat:
        return 4;
    default:
        return 0;
    }
}

u32 FixedQuadCpuComponents(AmdGpu::DataFormat data, AmdGpu::NumberFormat number) {
    if (data == AmdGpu::DataFormat::Format8_8_8_8 && number == AmdGpu::NumberFormat::Unorm)
        return 4;
    if (number != AmdGpu::NumberFormat::Float) return 0;
    switch (data) {
    case AmdGpu::DataFormat::Format32: return 1;
    case AmdGpu::DataFormat::Format32_32: return 2;
    case AmdGpu::DataFormat::Format32_32_32: return 3;
    case AmdGpu::DataFormat::Format32_32_32_32: return 4;
    default: return 0;
    }
}

bool PipelineCache::RefreshGraphicsKey(PipelineSelection& sel) {
    std::memset(&sel.graphics_key, 0, sizeof(GraphicsPipelineKey));
    const auto& regs = (*sel.regs);
    auto& key = sel.graphics_key;

    const bool db_enabled = regs.depth_buffer.DepthValid() || regs.depth_buffer.StencilValid();

    key.z_format = regs.depth_buffer.DepthValid() ? regs.depth_buffer.z_info.format
                                                  : AmdGpu::DepthBuffer::ZFormat::Invalid;
    key.stencil_format = regs.depth_buffer.StencilValid()
                             ? regs.depth_buffer.stencil_info.format
                             : AmdGpu::DepthBuffer::StencilFormat::Invalid;
    key.depth_clamp_enable = !regs.depth_render_override.disable_viewport_clamp;
    key.depth_clip_enable = regs.clipper_control.ZclipEnable();
    key.clip_space = regs.clipper_control.clip_space;
    key.provoking_vtx_last = regs.polygon_control.provoking_vtx_last;
    key.prim_type = regs.primitive_type;
    // bbport: a quad list becomes a triangle list the draw indexes (QuadsAsTriangles): not for
    // indirect draws or with primitive restart.
    if (key.prim_type == AmdGpu::PrimitiveType::QuadList && QuadsAsTriangles() && !sel.indirect &&
        !(regs.enable_primitive_restart & 1)) {
        key.prim_type = AmdGpu::PrimitiveType::TriangleList;
    }
    key.polygon_mode = regs.polygon_control.PolyMode();
    key.patch_control_points =
        regs.stage_enable.hs_en ? regs.ls_hs_config.hs_input_control_points : 0;
    key.logic_op = regs.color_control.rop3;
    key.depth_samples = db_enabled ? regs.depth_buffer.NumSamples() : 1;
    key.num_samples = key.depth_samples;
    key.cb_shader_mask = regs.color_shader_mask;

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;

    // Only potentially animated G-buffer draws may use the extra motion attachment. The
    // ordinary stage variant is needed first to inspect the vertex shader's resources.
    bool motion_possible = false;
    {
        u32 bound = 0;
        for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS && !skip_cb_binding; ++cb) {
            bound += (regs.color_buffers[cb] && regs.color_target_mask.GetMask(cb)) ? 1 : 0;
        }
        motion_possible = Shader::MotionVectors::positions_address != 0 && bound >= 5 &&
                          !regs.color_buffers[Shader::MotionVectors::Output] &&
                          regs.depth_buffer.DepthValid() &&
                          regs.depth_buffer.NumSamples() == 1 && !regs.IsClipDisabled() &&
                          regs.stage_enable.raw == AmdGpu::ShaderStageEnable::VgtStages::Vs;
    }
    sel.motion = false;

    // First pass to fill render target information needed by shader recompiler
    for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS && !skip_cb_binding; ++cb) {
        const auto& col_buf = regs.color_buffers[cb];
        if (!col_buf || !regs.color_target_mask.GetMask(cb)) {
            // No attachment bound or writing to it is disabled.
            continue;
        }

        // Fill color target information
        auto& color_buffer = key.color_buffers[cb];
        color_buffer.data_format = col_buf.GetDataFmt();
        color_buffer.num_format = col_buf.GetNumberFmt();
        color_buffer.num_conversion = col_buf.GetNumberConversion();
        color_buffer.export_format = regs.color_export_format.GetFormat(cb);
        color_buffer.swizzle = col_buf.Swizzle();

        const auto& bc = regs.blend_control[cb];
        color_buffer.blend_self_scale =
            bc.enable && !col_buf.info.blend_bypass &&
            (bc.color_func == AmdGpu::BlendControl::BlendFunc::Min ||
             bc.color_func == AmdGpu::BlendControl::BlendFunc::Max) &&
            bc.color_src_factor == AmdGpu::BlendControl::BlendFactor::SrcColor &&
            bc.color_dst_factor == AmdGpu::BlendControl::BlendFactor::DstColor;
    }

    // Compile and bind shader stages
    if (!RefreshGraphicsStages(sel)) {
        return false;
    }
    // bbport (RectsAsTriangles): a rect list whose vertex shader passes float attributes through
    // is drawn as a triangle list, its 4th corners written by the rasterizer (ExpandRects).
    if (key.prim_type == AmdGpu::PrimitiveType::RectList && RectsAsTriangles() && !sel.indirect &&
        RectPassthrough(sel)) {
        key.prim_type = AmdGpu::PrimitiveType::TriangleList;
        if (!RefreshGraphicsStages(sel) || !RectPassthrough(sel)) {
            key.prim_type = AmdGpu::PrimitiveType::RectList;
            if (!RefreshGraphicsStages(sel)) {
                return false;
            }
        }
    }
    if (motion_possible) {
        const auto* vs = sel.infos[static_cast<u32>(Shader::SwStage::Vertex)];
        if (vs) {
            // Shaders with a bone palette (motion_history.h). Small skeletons (weapons,
            // props) also include static world pieces: the rasterizer gives those
            // history only while their constants change.
            for (const auto& resource : vs->buffers) {
                if (resource.IsSpecial()) continue;
                const auto buffer = resource.GetSharp(*vs);
                if (buffer.Valid() && buffer.GetStride() == 16 &&
                    Motion::ClassifyBuffer(buffer.GetSize()) != Motion::BufferRole::Other) {
                    sel.motion = true;
                    break;
                }
            }
        }
        // BB_MOTION_SELECT_LOG=1: each G-buffer vertex shader once, with its buffer sizes
        // and the selection, to find animated models that the size rule leaves out.
        static const bool select_log = [] {
            const char* value = std::getenv("BB_MOTION_SELECT_LOG");
            return value && value[0] == '1';
        }();
        if (select_log && vs) {
            std::string sizes;
            for (const auto& resource : vs->buffers) {
                if (resource.IsSpecial()) continue;
                const auto buffer = resource.GetSharp(*vs);
                sizes += fmt::format(" {}/{}", buffer.GetSize(), buffer.GetStride());
            }
            static std::mutex log_mutex;
            static std::unordered_set<u64> logged;
            std::scoped_lock lock{log_mutex};
            if (logged.insert(vs->pgm_hash ^ std::hash<std::string>{}(sizes)).second) {
                std::printf("Motion select: vs %016llx %s, buffers (size/stride):%s\n",
                            static_cast<unsigned long long>(vs->pgm_hash),
                            sel.motion ? "ON " : "off", sizes.c_str());
            }
        }
        // Keep the old broad path available for visual A/B tests.
        static const bool all_motion = [] {
            const char* value = std::getenv("BB_OBJECT_MOTION_ALL");
            return value && value[0] == '1';
        }();
        if (all_motion) {
            sel.motion = true;
        }
        if (sel.motion && !RefreshGraphicsStages(sel)) {
            return false;
        }
    }

    // Second pass to mask out render targets not written by shader and fill remaining info
    u8 color_samples = 0;
    bool all_color_samples_same = true;
    for (s32 cb = 0; cb < key.num_color_attachments && !skip_cb_binding; ++cb) {
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask = regs.color_target_mask.GetMask(cb);
        if (!col_buf || !target_mask) {
            continue;
        }
        if ((key.mrt_mask & (1u << cb)) == 0) {
            std::memset(&key.color_buffers[cb], 0, sizeof(Shader::PsColorBuffer));
            continue;
        }

        // Fill color blending information
        if (regs.blend_control[cb].enable && !col_buf.info.blend_bypass) {
            key.blend_controls[cb] = regs.blend_control[cb];
        }

        // Apply swizzle to target mask
        key.write_masks[cb] =
            Backend::ColorWriteMask{key.color_buffers[cb].swizzle.ApplyMask(target_mask)};

        // Fill color samples
        const u8 prev_color_samples = std::exchange(color_samples, col_buf.NumSamples());
        all_color_samples_same &= color_samples == prev_color_samples || prev_color_samples == 0;
        key.color_samples[cb] = color_samples;
        key.num_samples = std::max(key.num_samples, color_samples);
    }

    if (sel.motion) {
        constexpr u32 mv = Shader::MotionVectors::Output;
        key.motion_vectors = 1;
        key.mrt_mask |= 1u << mv;
        key.num_color_attachments = mv + 1;
        auto& color_buffer = key.color_buffers[mv];
        color_buffer.data_format = AmdGpu::DataFormat::Format32_32_32_32;
        color_buffer.num_format = AmdGpu::NumberFormat::Float;
        color_buffer.swizzle = AmdGpu::IdentityMapping;
        key.write_masks[mv] = Backend::ColorWriteMask::All;
        key.color_samples[mv] = 1;
    }

    // Force all color samples to match depth samples to avoid unsupported MSAA configuration
    if (color_samples != 0) {
        const bool depth_mismatch = db_enabled && color_samples != key.depth_samples;
        if (!all_color_samples_same && !device.GetCapabilities().mixed_any_samples ||
            all_color_samples_same && depth_mismatch && !device.GetCapabilities().mixed_depth_samples) {
            key.color_samples.fill(key.depth_samples);
            key.num_samples = key.depth_samples;
        }
    }

    return true;
}

bool PipelineCache::RefreshGraphicsStages(PipelineSelection& sel) {
    const auto& regs = (*sel.regs);
    auto& key = sel.graphics_key;
    sel.fetch_shader = std::nullopt;
    if (!sel.worker) {
        ResetStageSharpCaches();
    }

    Shader::Backend::Bindings binding{};
    Shader::Backend::Bindings domain_binding{};
    const auto bind_stage = [&](HwStage stage_in, SwStage stage_out) -> bool {
        const auto stage_in_idx = static_cast<u32>(stage_in);
        const auto stage_out_idx = static_cast<u32>(stage_out);
        if (!regs.stage_enable.IsStageEnabled(stage_in_idx)) {
            key.stage_hashes[stage_out_idx] = 0;
            sel.infos[stage_out_idx] = nullptr;
            return false;
        }

        const auto* pgm = regs.ProgramForStage(stage_in_idx);
        if (!pgm || !pgm->Address<u32*>()) {
            key.stage_hashes[stage_out_idx] = 0;
            sel.infos[stage_out_idx] = nullptr;
            return false;
        }

        const auto params = AmdGpu::GetParams(*pgm);
        std::optional<Shader::Gcn::FetchShaderData> fetch_shader_;
        Shader::StageSharpCache* out_sharps =
            sel.worker ? nullptr : &stage_sharp_caches[stage_out_idx];
        std::tie(sel.infos[stage_out_idx], sel.modules[stage_out_idx], fetch_shader_,
                 key.stage_hashes[stage_out_idx]) =
            GetProgram(sel, stage_in, stage_out, params, binding, out_sharps);
        if (fetch_shader_) {
            sel.fetch_shader = fetch_shader_;
        }
        return true;
    };

    sel.infos.fill(nullptr);
    sel.programs.fill(nullptr);
    sel.modules.fill({});

    if (!bind_stage(HwStage::Fragment, SwStage::Fragment)) {
        // No pixel shader: the clip-distance discard shader may still be needed, decided from
        // this draw's registers, not a previous draw's fragment stage (bbport 0.6, 8185b88).
        sel.runtime_infos[u32(SwStage::Fragment)] =
            BuildRuntimeInfo(sel, HwStage::Fragment, SwStage::Fragment);
    }

    const auto* fs_info = sel.infos[static_cast<u32>(SwStage::Fragment)];
    key.mrt_mask = fs_info ? fs_info->mrt_mask : 0u;
    key.num_color_attachments = std::bit_width(key.mrt_mask);

    switch (regs.stage_enable.raw) {
    case AmdGpu::ShaderStageEnable::VgtStages::EsGs:
        if (!device.GetCapabilities().geometry_shaders) {
            NoteSkippedGeometryDraw();
            return false;
        }
        if (regs.vgt_gs_mode.onchip || regs.vgt_strmout_config.raw) {
            LOG_WARNING(Render_Vulkan, "Geometry shader features unsupported, skipping");
            return false;
        }
        if (!bind_stage(HwStage::Export, SwStage::Vertex)) {
            return false;
        }
        if (!bind_stage(HwStage::Geometry, SwStage::Geometry)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::LsHs:
        if (!device.GetCapabilities().tessellation) {
            return false;
        }
        if (!bind_stage(HwStage::Hull, SwStage::TessellationControl)) {
            return false;
        }
        domain_binding = binding;
        if (!bind_stage(HwStage::Vertex, SwStage::TessellationEval)) {
            return false;
        }
        if (!bind_stage(HwStage::Local, SwStage::Vertex)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::LsHsEsGs:
        if (!device.GetCapabilities().tessellation) {
            return false;
        }
        if (!device.GetCapabilities().geometry_shaders) {
            NoteSkippedGeometryDraw();
            return false;
        }
        if (regs.vgt_gs_mode.onchip || regs.vgt_strmout_config.raw) {
            LOG_WARNING(Render_Vulkan, "Geometry shader features unsupported, skipping");
            return false;
        }
        if (!bind_stage(HwStage::Hull, SwStage::TessellationControl)) {
            return false;
        }
        if (!bind_stage(HwStage::Export, SwStage::TessellationEval)) {
            return false;
        }
        if (!bind_stage(HwStage::Local, SwStage::Vertex)) {
            return false;
        }
        if (!bind_stage(HwStage::Geometry, SwStage::Geometry)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::Vs:
        bind_stage(HwStage::Vertex, SwStage::Vertex);
        break;
    default:
        LOG_WARNING(Render_Vulkan, "unimplemented shader stage {}", (u32)regs.stage_enable.raw);
        return false;
    }

    if (FixedQuadProbe() &&
        regs.stage_enable.raw == AmdGpu::ShaderStageEnable::VgtStages::LsHs) {
        static std::atomic<u32> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 16) {
            const auto* hs = sel.infos[u32(SwStage::TessellationControl)];
            const auto* ls = sel.infos[u32(SwStage::Vertex)];
            const auto* ds = sel.infos[u32(SwStage::TessellationEval)];
            std::printf("Fixed quad selection: primitive %u, restart %u, hull outer %u, "
                        "local outputs %u, domain stride %u, patches %u, fetch %u\n",
                        u32(key.prim_type), regs.enable_primitive_restart & 1,
                        hs ? hs->fixed_quad_outer : 0, ls ? ls->fixed_quad_output_count : 0,
                        sel.runtime_infos[u32(SwStage::TessellationEval)].sw.tes.hs_output_cp_stride,
                        ds ? ds->uses_patches : 0, bool(sel.fetch_shader));
        }
    }

    if (FixedQuadTrianglesEnabled() && sel.allow_fixed_quad && !sel.worker && !sel.indirect &&
        regs.stage_enable.raw == AmdGpu::ShaderStageEnable::VgtStages::LsHs &&
        key.prim_type == AmdGpu::PrimitiveType::PatchPrimitive &&
        !(regs.enable_primitive_restart & 1)) {
        const auto hs_index = u32(SwStage::TessellationControl);
        const auto ds_index = u32(SwStage::TessellationEval);
        const auto ls_index = u32(SwStage::Vertex);
        const auto* hs = sel.infos[hs_index];
        const auto* ds = sel.infos[ds_index];
        const auto* ls = sel.infos[ls_index];
        Shader::TessellationDataConstantBuffer tess_constants{};
        if (hs) hs->ReadTessConstantBuffer(tess_constants);
        const u32 count = Common::AlignUp(tess_constants.hs_cp_stride, 16) >> 4;
        bool eligible = hs && ds && ls && hs->fixed_quad_outer && !ds->uses_patches &&
                        !ds->loads.GetAny(Shader::IR::Attribute::InstanceId) &&
                        ls->fixed_quad_output_count == count && count < MaxVertexBufferCount &&
                        sel.fetch_shader;
        const char* reject = eligible ? "none" : "base";
        if (eligible) {
            using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
            std::array<bool, Shader::IR::NumParams> needed{};
            for (u32 i = 0; i < count * 4; ++i) {
                const auto source = ls->fixed_quad_outputs[i].source_attr;
                if (source != 0xFF) needed[source] = true;
            }
            for (const auto& attr : sel.fetch_shader->attributes) {
                if (attr.semantic >= needed.size() || !needed[attr.semantic]) continue;
                const auto buffer = attr.GetSharp(*ls);
                if (attr.GetStepRate() != InstanceIdType::None ||
                    FixedQuadCpuComponents(buffer.GetDataFmt(), buffer.GetNumberFmt()) == 0) {
                    eligible = false;
                    reject = "fetch format or step rate";
                    if (FixedQuadProbe()) {
                        static std::atomic<u32> printed_format{0};
                        if (printed_format.fetch_add(1, std::memory_order_relaxed) < 4)
                            std::printf("Fixed quad fetch rejection: semantic %u, format %u/%u, "
                                        "step %u\n", attr.semantic, u32(buffer.GetDataFmt()),
                                        u32(buffer.GetNumberFmt()), u32(attr.GetStepRate()));
                    }
                    break;
                }
            }
            for (u32 i = 0; eligible && i < count * 4; ++i) {
                const auto& source = ls->fixed_quad_outputs[i];
                if (source.source_attr == 0xFF) continue;
                const auto it = std::ranges::find_if(sel.fetch_shader->attributes,
                    [&](const auto& attr) { return attr.semantic == source.source_attr; });
                eligible = it != sel.fetch_shader->attributes.end() &&
                           source.source_comp < FixedQuadCpuComponents(
                               it->GetSharp(*ls).GetDataFmt(),
                               it->GetSharp(*ls).GetNumberFmt());
                if (!eligible) reject = "source component";
            }
        }
        if (FixedQuadProbe()) {
            static std::atomic<u32> reported_eligibility{0};
            if (reported_eligibility.fetch_add(1, std::memory_order_relaxed) < 16) {
                std::printf("Fixed quad eligibility: %u, domain attributes %u, reject %s\n",
                            eligible, count, reject);
            }
        }
        if (eligible) {
            const u32 outer = hs->fixed_quad_outer;
            sel.runtime_infos[ds_index].InitFromTessConstants(tess_constants);
            const size_t module_key = HashCombine(static_cast<u64>(key.stage_hashes[ds_index]),
                                                  static_cast<u64>(outer));
            auto module = fixed_quad_modules.find(module_key);
            if (module == fixed_quad_modules.end()) {
                const auto params = AmdGpu::GetParams(regs.vs_program);
                Shader::Info vertex_info{HwStage::Vertex, SwStage::TessellationEval, params};
                auto vertex_runtime = sel.runtime_infos[ds_index];
                vertex_runtime.fixed_quad_vertex = true;
                vertex_runtime.fixed_quad_vertex_count = 0;
                auto vertex_binding = domain_binding;
                if (profile.stage_bindings) {
                    vertex_binding.EnterStage(u32(SwStage::TessellationEval));
                }
                const auto ir = Shader::TranslateProgram(params.code, pools, vertex_info,
                                                         vertex_runtime, profile);
                auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, vertex_runtime, ir,
                                                              vertex_binding);
                module = fixed_quad_modules
                             .emplace(module_key, MakeShader(spv, "fixed quad vertex shader"))
                             .first;
            }
            key.fixed_quad_outer = outer;
            key.prim_type = AmdGpu::PrimitiveType::TriangleList;
            sel.runtime_infos[ds_index].fixed_quad_vertex = true;
            sel.runtime_infos[ds_index].fixed_quad_vertex_count = 0;
            sel.modules[ds_index] = module->second;
            sel.modules[hs_index] = {};
            sel.modules[ls_index] = {};
        }
    }

    const auto* vs_info = sel.infos[static_cast<u32>(SwStage::Vertex)];
    // bbport: a draw whose vertex buffer table pointer is null has no vertex input to build:
    // skipped (Supermedo/bloodborne_pc 2c4ddeb).
    if (vs_info && sel.fetch_shader) {
        for (const auto& attrib : sel.fetch_shader->attributes) {
            if (vs_info->UdPointerNull(attrib.sgpr_base)) {
                static std::atomic<u32> reported{0};
                if (reported.fetch_add(1, std::memory_order_relaxed) < 5) {
                    std::printf("GPU: draw skipped: its vertex buffer table pointer is null\n");
                }
                return false;
            }
        }
    }
    if (vs_info && sel.fetch_shader && !device.GetCapabilities().dynamic_vertex_input) {
        // Without vertex input dynamic state, the pipeline needs to specialize on format.
        // Stride will still be handled outside the pipeline using dynamic state.
        u32 vertex_binding = 0;
        for (const auto& attrib : sel.fetch_shader->attributes) {
            const auto& buffer = attrib.GetSharp(*vs_info);
            ASSERT_MSG(vertex_binding < MaxVertexBufferCount,
                       "Vertex attribute binding count exceeded limit: {} >= {}", vertex_binding,
                       MaxVertexBufferCount);
            key.vertex_buffer_formats[vertex_binding++] =
                Vulkan::LiverpoolToVK::SurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt());
        }
    }

    return true;
}

bool PipelineCache::RefreshComputeKey() {
    Shader::Backend::Bindings binding{};
    const auto& cs_pgm = liverpool->GetCsRegs();
    const auto cs_params = AmdGpu::GetParams(cs_pgm);
    std::tie(sel.infos[0], sel.modules[0], sel.fetch_shader, compute_key.value) =
        GetProgram(sel, HwStage::Compute, SwStage::Compute, cs_params, binding,
                   &stage_sharp_caches[0]);
    return true;
}

// bbport: BB_SHADER_LOG=1 (N2.5): one line per new shader variant, with its conversion time; for a
// program's first variant a summary of what it is specialized for, for a later one which parts
// differ from the first (what an ahead-of-time conversion would have to predict).
/// bbport: the system the compile step built its pipelines for (the macOS build and the Mac
/// model). Metal's pipeline archive is unusable after a macOS update or on another Mac and is
/// started over (mtl_pso_cache.mm), so the step runs again when this changes.
static std::string PipelineSystem() {
    std::string stamp;
#ifdef __APPLE__
    for (const char* name : {"kern.osversion", "hw.model"}) {
        char value[128]{};
        size_t size = sizeof(value) - 1;
        if (sysctlbyname(name, value, &size, nullptr, 0) == 0) {
            stamp += stamp.empty() ? "" : "/";
            stamp += value;
        }
    }
#endif
    return stamp;
}

static bool ShaderLogOn() {
    static const bool on = [] {
        const char* env = std::getenv("BB_SHADER_LOG");
        return env && env[0] == '1';
    }();
    return on;
}

static void LogVariant(u64 pgm_hash, Shader::HwStage stage, size_t perm_idx, double ms,
                       const Shader::StageSpecialization& spec, const Shader::StageSpecialization* first) {
    std::string what;
    if (!first) {
        u32 attrib_int = 0, image_other = 0, image_int = 0, image_storage = 0, image_srgb = 0, formatted = 0;
        for (const auto& a : spec.vs_attribs) {
            attrib_int += a.num_class != AmdGpu::NumberClass::Float;
        }
        for (const auto& i : spec.images) {
            image_other += i.type != AmdGpu::ImageType::Color2D;
            image_int += i.is_integer;
            image_storage += i.is_storage;
            image_srgb += i.is_srgb;
        }
        for (const auto& b : spec.buffers) {
            formatted += b.is_formatted;
        }
        what = fmt::format("attribs {} ({} integer), images {} ({} not 2D, {} integer, {} storage, {} sRGB), buffers "
                           "{} ({} formatted), samplers {}, fmasks {}",
                           spec.vs_attribs.size(), attrib_int, spec.images.size(), image_other, image_int,
                           image_storage, image_srgb, spec.buffers.size(), formatted, spec.samplers.size(),
                           spec.fmasks.size());
    } else {
        what = "differs in";
        auto part = [&](bool differs, const char* name) {
            if (differs) {
                what += ' ';
                what += name;
            }
        };
        part(spec.vs_attribs != first->vs_attribs, "attribs");
        part(spec.runtime_info != first->runtime_info, "runtime-info");
        part(spec.fetch_shader_data != first->fetch_shader_data, "fetch");
        part(spec.fmasks != first->fmasks, "fmasks");
        part(spec.start != first->start, "bindings");
        part(spec.buffers != first->buffers, "buffers");
        part(spec.images != first->images, "images");
        part(spec.samplers != first->samplers, "samplers");
    }
    std::printf("Shader variant: %016llx stage %u variant %zu, %.1f ms; %s\n",
                static_cast<unsigned long long>(pgm_hash), static_cast<unsigned>(stage), perm_idx, ms,
                what.c_str());
}

// BB_SHADER_COMPILE=1: the game's programs translated from the game's files before
// play; every real variant is then looked up by its SPIR-V.
static std::unordered_set<u64> list_spirv; ///< every SPIR-V the step made


/// BB_SPIRV_LOG=1: each translation's program and SPIR-V hash (as the Metal backend and the
/// compile step hash modules), in play and in the step, to match what play makes to the step's.
void LogSpirvProgram(const char* where, u64 program, std::span<const u32> spirv) {
    static const bool wanted = [] {
        const char* env = std::getenv("BB_SPIRV_LOG");
        return env && env[0] == '1';
    }();
    if (wanted) {
        std::printf("SPIR-V program: %s %llx %llx\n", where, static_cast<unsigned long long>(program),
                    static_cast<unsigned long long>(XXH3_64bits(spirv.data(), spirv.size_bytes())));
    }
}

/// A shader the step has translated and not yet compiled.
struct AheadShader {
    u64 spirv_hash;
    u64 program;
    HwStage stage;
    std::vector<u32> spirv;
};
static std::vector<AheadShader> ahead_queue;
/// Each tessellated set's hull and domain SPIR-V (0: not translated).
static std::map<TessStages, std::pair<u64, u64>> tess_spirv;
/// Each geometry set's GS SPIR-V (0: not translated), keyed by {export_vs, geometry}.
static std::map<GeomStages, u64> geom_spirv;
// Bindings can each hold something else (a copy between two formats, a volume written from a
// plane): the last translation's shape, and the guess for each binding of the next one.
static struct {
    std::vector<u32> buffers; // resource indices of the formatted buffers
    std::vector<bool> images; // written?
    std::vector<bool> image_depths; // depth?
} list_shape;
static const Shader::Info::ListBinding* list_buffers{};
static const Shader::Info::ListBinding* list_images{};
static const u64* list_cubes_override{};
/// A program's SPIR-V for each number class of its vertex attributes (0 float, 1 signed, 2
/// unsigned) it was translated with; pixel programs have one, with no attributes.
static std::unordered_map<u64, std::vector<std::pair<std::vector<u8>, u64>>> program_spirv;
static std::vector<u8> translating_classes; ///< the classes the next translation is made with

/// The number classes of a pipeline's vertex attributes, as program_spirv keys them.
static std::vector<u8> AttributeClasses(const GraphicsPipelineKey& key) {
    std::vector<u8> classes;
    for (const auto format : key.vertex_buffer_formats) {
        if (u32(format) == 0) {
            break;
        }
        const std::string_view name = VideoCore::Backend::FormatName(format);
        classes.push_back(name.find("Uint") != name.npos ? 2 : name.find("Sint") != name.npos ? 1 : 0);
    }
    return classes;
}

/// The SPIR-V of `program` for a pipeline whose attributes have `classes`, or 0: the translation
/// made for exactly those classes, else one Metal accepts with them (an attribute the shader reads
/// as an integer needs an integer format of the same sign; one read as float takes any format).
static u64 SpirvFor(u64 program, const std::vector<u8>& classes) {
    const auto it = program_spirv.find(program);
    if (it == program_spirv.end()) {
        return 0;
    }
    for (const auto& [made_for, spirv] : it->second) {
        if (made_for == classes) {
            return spirv;
        }
    }
    for (const auto& [made_for, spirv] : it->second) {
        bool accepted = made_for.size() == classes.size();
        for (size_t i = 0; accepted && i < classes.size(); ++i) {
            accepted = made_for[i] == 0 || made_for[i] == classes[i];
        }
        if (accepted) {
            return spirv;
        }
    }
    return 0;
}
static std::array<u32, 4> list_format{};
static u32 list_image = 0;
/// Tessellation stages: the constants the next translation reads, and the SPIR-V it made.
static const Shader::TessellationDataConstantBuffer* list_tess{};
static u64 list_last_spirv = 0;

/// Builds the planned pipelines on half the cores. In archive mode every planned pipeline is
/// visited so FinishWarmArchive writes the complete set; otherwise previously recorded entries are
/// skipped and a stopped run resumes. Returns true when at least one planned pipeline built and
/// failed, missing-shader, or missing-form entries do not exceed max(2, 5%).
static bool BuildPlanned(std::span<const AheadPipeline> planned, u32 states,
                         const std::unordered_map<u64, vk::ShaderModule>& modules,
                         bool to_archive) {
    const auto cache = Common::FS::GetUserPath(Common::FS::PathType::CacheDir);
    std::vector<AheadPipeline> unique_planned;
    unique_planned.reserve(planned.size());
    std::vector<u64> unique_ids;
    unique_ids.reserve(planned.size());
    {
        std::unordered_set<u64> ids;
        ids.reserve(planned.size());
        for (const auto& pipeline : planned) {
            if (IsCompute(pipeline)) {
                continue;
            }
            const u64 hull = pipeline.key.stage_hashes[u32(SwStage::TessellationControl)];
            const u64 domain = pipeline.key.stage_hashes[u32(SwStage::TessellationEval)];
            const u64 geom = pipeline.key.stage_hashes[u32(SwStage::Geometry)];
            const u64 id = XXH3_64bits_withSeed(&pipeline.key, sizeof(pipeline.key),
                                                pipeline.vertex ^ pipeline.pixel << 1 ^
                                                    hull << 2 ^ domain << 3 ^ geom << 4);
            if (ids.insert(id).second) {
                unique_planned.push_back(pipeline);
                unique_ids.push_back(id);
            }
        }
    }
    const auto record_path = cache / "pipelines-ahead.txt";
    std::unordered_set<u64> built;
    if (!to_archive) {
        std::ifstream record(record_path);
        std::string line;
        if (std::getline(record, line) &&
            line == fmt::format("version {}", Serialization::ShaderBinaryVersion)) {
            while (std::getline(record, line)) {
                built.insert(std::strtoull(line.c_str(), nullptr, 16));
            }
        }
    }
    std::ofstream record;
    if (!to_archive) {
        record.open(record_path, built.empty() ? std::ios::trunc : std::ios::app);
        if (built.empty()) {
            record << fmt::format("version {}\n", Serialization::ShaderBinaryVersion);
        }
    }
    bb_list_pipelines_done.store(0);
    bb_list_pipelines_total.store(u32(unique_planned.size()));
    const auto start = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0};
    std::atomic<u32> made{0}, failed{0}, skipped{0}, no_shader{0}, no_form{0};
    std::mutex record_mutex;
    std::mutex reasons_mutex;
    std::map<std::string, u32> reasons;
    const auto work = [&] {
        for (size_t i = next++; i < unique_planned.size(); i = next++) {
            const auto& pipeline = unique_planned[i];
            const u64 id = unique_ids[i];
            ++bb_list_pipelines_done;
            if (!to_archive && built.contains(id)) {
                ++skipped;
                continue;
            }
            // The vertex shader translated for the number classes of this pipeline's attributes: a
            // float attribute and an integer one are different shaders (Metal checks they match).
            const u64 vertex_spirv = SpirvFor(pipeline.vertex, AttributeClasses(pipeline.key));
            const u64 pixel_spirv = pipeline.pixel ? SpirvFor(pipeline.pixel, {}) : 0;
            if (vertex_spirv == 0 && program_spirv.contains(pipeline.vertex)) {
                ++no_form; // translated, but none Metal accepts with these attribute types
                continue;
            }
            if (vertex_spirv == 0 || (pipeline.pixel && pixel_spirv == 0)) {
                ++no_shader;
                continue;
            }
            // A tessellated draw: its hull and domain translations for this local program.
            // A geometry draw: its geometry translation for this export program (skipping LsHsEsGs).
            constexpr u32 control_stage = u32(SwStage::TessellationControl),
                          eval_stage = u32(SwStage::TessellationEval),
                          geom_stage = u32(SwStage::Geometry);
            const u64 hull = pipeline.key.stage_hashes[control_stage];
            const u64 geom = pipeline.key.stage_hashes[geom_stage];
            if (hull != 0 && geom != 0) {
                ++skipped; // LsHsEsGs has no Metal path
                continue;
            }
            std::pair<u64, u64> tess{};
            if (hull != 0) {
                const auto it = tess_spirv.find(
                    {pipeline.vertex, hull, u64(pipeline.key.stage_hashes[eval_stage])});
                if (it == tess_spirv.end() || it->second.first == 0 || it->second.second == 0) {
                    ++no_shader;
                    continue;
                }
                tess = it->second;
            }
            u64 geom_spv = 0;
            if (geom != 0) {
                const auto it = geom_spirv.find({pipeline.vertex, geom});
                if (it == geom_spirv.end() || it->second == 0) {
                    ++no_shader;
                    continue;
                }
                geom_spv = it->second;
            }
            constexpr u32 vertex_stage = u32(SwStage::Vertex), pixel_stage = u32(SwStage::Fragment);
            std::array<vk::ShaderModule, MaxShaderStages> stages{};
            std::array<bool, MaxShaderStages> has{};
            const auto vertex_module = modules.find(vertex_spirv);
            if (vertex_module == modules.end()) {
                ++no_shader;
                continue;
            }
            stages[vertex_stage] = vertex_module->second;
            has[vertex_stage] = true;
            if (pipeline.pixel) {
                const auto pixel_module = modules.find(pixel_spirv);
                if (pixel_module == modules.end()) {
                    ++no_shader;
                    continue;
                }
                stages[pixel_stage] = pixel_module->second;
                has[pixel_stage] = true;
            }
            if (hull != 0) {
                const auto control = modules.find(tess.first), eval = modules.find(tess.second);
                if (control == modules.end() || eval == modules.end()) {
                    ++no_shader;
                    continue;
                }
                stages[control_stage] = control->second;
                stages[eval_stage] = eval->second;
                has[control_stage] = has[eval_stage] = true;
            }
            if (geom != 0) {
                const auto geom_module = modules.find(geom_spv);
                if (geom_module == modules.end()) {
                    ++no_shader;
                    continue;
                }
                stages[geom_stage] = geom_module->second;
                has[geom_stage] = true;
            }
            std::vector<MetalShadow::VertexInput> inputs;
            for (u32 attribute = 0; attribute < MaxVertexBufferCount &&
                                    u32(pipeline.key.vertex_buffer_formats[attribute]) != 0;
                 ++attribute) {
                inputs.push_back({.location = attribute});
            }
            auto key = pipeline.key;
            key.stage_hashes[vertex_stage] = pipeline.vertex;
            key.stage_hashes[pixel_stage] = pipeline.pixel;
            std::string why;
            if (MetalShadow::Warm(key, stages, has, inputs, &why, to_archive)) {
                ++made;
            } else {
                ++failed;
                // Counted by reason, with numbers and names of shaders taken out, so the summary
                // shows which kinds of planned pipelines cannot be built.
                why = std::regex_replace(why.substr(0, 240), std::regex("0x[0-9a-fA-F]+|[0-9]+"), "#");
                std::scoped_lock lock{reasons_mutex};
                ++reasons[why];
            }
            if (!to_archive) {
                std::scoped_lock lock{record_mutex};
                record << fmt::format("{:x}\n", id);
            }
        }
    };
    std::vector<std::thread> threads;
    for (u32 i = 0; i < std::clamp(std::thread::hardware_concurrency() / 2, 2u, 6u); ++i) {
        threads.emplace_back(work);
    }
    for (auto& thread : threads) {
        thread.join();
    }
    if (!to_archive) {
        record.close();
        std::ofstream(cache / "pipelines-ahead.complete") << states << ' ' << PipelineSystem();
    }
    std::printf("Pipeline compile: %u built, %u skipped, %u failed, %u without a shader, %u without a "
                "vertex shader for their attribute types, %.1f s\n",
                made.load(), skipped.load(), failed.load(), no_shader.load(), no_form.load(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    std::vector<std::pair<u32, std::string>> by_count;
    for (const auto& [why, count] : reasons) {
        by_count.emplace_back(count, why);
    }
    std::sort(by_count.begin(), by_count.end(), std::greater<>{});
    for (u32 i = 0; i < by_count.size() && i < 12; ++i) {
        std::printf("Pipeline compile: %u failed: %s\n", by_count[i].first, by_count[i].second.c_str());
    }
    std::fflush(stdout);
    const u32 built_count = made.load();
    const u32 bad = failed.load() + no_shader.load() + no_form.load();
    // Tolerate a small number of permanently unbuildable, missing-shader, or missing-form entries
    // (up to 5%, minimum 2) while rejecting widespread failures so a mostly failed warm-up neither
    // overwrites a good archive nor writes the completion marker.
    return built_count > 0 && bad <= std::max<u32>(2, (built_count + bad) / 20);
}

static std::vector<u32> ImageTypesFromMask(u8 mask) {
    std::vector<u32> out;
    for (u32 bit = 0; bit < 8; ++bit) {
        if (mask & (u8(1) << bit)) {
            out.push_back(8 + bit); // AmdGpu::ImageType: Color1D=8 .. Color2DMsaaArray=15
        }
    }
    return out;
}

// Every mix of what a program's bindings can hold, while the mixes are few enough; past that, the
// shortest lists of what programs of that size use. The sources that come out the same are one.
template <typename Translate>
static void TranslateBindingForms(const decltype(list_shape)& shape,
                                  const std::vector<u32>& ro_types,
                                  const std::vector<u32>& rw_types, Translate&& translate) {
    using Binding = Shader::Info::ListBinding;
    static constexpr std::array<Binding, 8> buffer_forms{{{4, 4, 4, 0x4000, 0}, {4, 4, 7, 0x4001, 0},
        {16, 14, 7, 0x4567, 0}, {12, 13, 4, 0x4560, 0}, {4, 0, 1, 0x6547, 0}, {4, 10, 0, 0x6547, 0},
        {4, 10, 0, 0x4567, 0}, {8, 11, 7, 0x4501, 0}}};
    static constexpr std::array<std::array<u32, 3>, 3> read_formats{{{10, 0, 0x4567}, {4, 4, 0x4000}, {4, 5, 0x4000}}};
    static constexpr std::array<std::array<u32, 3>, 10> written_formats{{{10, 0, 0x4567}, {10, 0, 0x6547},
        {10, 9, 0x6547}, {10, 4, 0x4567}, {4, 7, 0x4001}, {5, 7, 0x4501}, {5, 0, 0x4501}, {6, 7, 0x4561},
        {11, 7, 0x4501}, {14, 7, 0x4567}}};
    static constexpr std::array<u32, 3> default_types{9, 13, 10};
    constexpr u64 limit = 2000;
    const size_t bufs = std::min(shape.buffers.size(), Shader::Info::ListBindings);
    const size_t imgs = std::min(shape.images.size(), Shader::Info::ListBindings);
    const auto preferred_type = [](std::span<const u32> types) -> u32 {
        static constexpr std::array<u32, 7> preference{9, 13, 10, 11, 12, 8, 14};
        for (const u32 p : preference) {
            if (std::ranges::find(types, p) != types.end()) {
                return p;
            }
        }
        return types[0];
    };
    const auto forms = [&](bool narrow) {
        std::vector<std::vector<Binding>> all;
        for (size_t i = 0; i < bufs; ++i) {
            all.emplace_back(buffer_forms.begin(), buffer_forms.begin() + (narrow ? 3 : buffer_forms.size()));
        }
        for (size_t i = 0; i < imgs; ++i) {
            auto& list = all.emplace_back();
            const bool written = shape.images[i];
            const auto& declared = written ? rw_types : ro_types;
            const std::span<const u32> types =
                declared.empty() ? std::span<const u32>{default_types}
                                 : std::span<const u32>{declared};
            const u32 narrow_type = preferred_type(types);
            for (const u32 type : types) {
                if (narrow && types.size() > 1 && type != narrow_type) {
                    continue;
                }
                if (written) {
                    for (const auto& f : written_formats) {
                        list.push_back({1, f[0], f[1], f[2], type});
                    }
                } else {
                    for (size_t r = 0; r < (narrow ? 1 : read_formats.size()); ++r) {
                        list.push_back({1, read_formats[r][0], read_formats[r][1], read_formats[r][2], type});
                    }
                }
            }
        }
        return all;
    };
    const auto count = [&](const auto& all) {
        u64 total = 1;
        for (const auto& list : all) {
            total = std::min<u64>(total * list.size(), limit * limit);
        }
        return total;
    };
    auto all = forms(false);
    if (count(all) > limit) {
        all = forms(true);
    }
    if (count(all) > limit) {
        return;
    }
    std::array<Binding, Shader::Info::ListBindings> by_buffer{}, by_image{};
    list_buffers = by_buffer.data();
    list_images = by_image.data();
    std::vector<size_t> at(all.size());
    for (;;) {
        for (size_t i = 0; i < all.size(); ++i) {
            if (i < bufs) {
                by_buffer[shape.buffers[i]] = all[i][at[i]];
            } else {
                by_image[i - bufs] = all[i][at[i]];
            }
        }
        translate();
        size_t i = 0;
        for (; i < all.size(); ++i) {
            if (++at[i] < all[i].size()) {
                break;
            }
            at[i] = 0;
        }
        if (i == all.size()) {
            break;
        }
    }
    list_buffers = nullptr;
    list_images = nullptr;
}

// Varies only image types (not buffer formats) for graphics shaders whose OrbShdr footer declares
// multiple read-only types, UAV types, or depth images alongside non-default types.
template <typename Translate>
static void TranslateImageTypes(u64 shader_hash, const decltype(list_shape)& shape,
                                const std::vector<u32>& ro_types,
                                const std::vector<u32>& rw_types, Translate&& translate) {
    using Binding = Shader::Info::ListBinding;
    constexpr u64 limit = 256;
    const size_t imgs = std::min(shape.images.size(), Shader::Info::ListBindings);
    if (imgs == 0) {
        return;
    }
    std::vector<std::vector<Binding>> all;
    all.reserve(imgs);
    u64 total = 1;
    for (size_t i = 0; i < imgs; ++i) {
        const bool written = shape.images[i];
        const bool is_depth = i < shape.image_depths.size() && shape.image_depths[i];
        const u32 data_fmt = is_depth ? 4 : 10;
        const u32 num_fmt = is_depth ? 7 : 0;
        const auto& declared = written ? rw_types : ro_types;
        auto& list = all.emplace_back();
        if (declared.empty()) {
            list.push_back({1, data_fmt, num_fmt, 0x4567, 9});
        } else {
            for (const u32 type : declared) {
                list.push_back({1, data_fmt, num_fmt, 0x4567, type});
            }
        }
        total = std::min<u64>(total * list.size(), limit * limit);
    }
    if (total > limit) {
        std::printf("Shader compile: image type sweep skipped for %llx (%zu images exceed %llu forms)\n",
                    static_cast<unsigned long long>(shader_hash), imgs,
                    static_cast<unsigned long long>(limit));
        return;
    }
    std::array<Binding, Shader::Info::ListBindings> by_image{};
    list_images = by_image.data();
    std::vector<size_t> at(imgs);
    for (;;) {
        for (size_t i = 0; i < imgs; ++i) {
            by_image[i] = all[i][at[i]];
        }
        translate();
        size_t i = 0;
        for (; i < imgs; ++i) {
            if (++at[i] < all[i].size()) {
                break;
            }
            at[i] = 0;
        }
        if (i == imgs) {
            break;
        }
    }
    list_images = nullptr;
}

__attribute__((noinline)) int PipelineCache::TranslateForCompile(HwStage hw, SwStage sw,
                                                           const Shader::ShaderParams& params,
                                                           Shader::RuntimeInfo& rt,
                                                           std::span<const u32> code,
                                                           const Shader::Gcn::FetchShaderData* fetch,
                                                           const AmdGpu::Buffer* attribs) {
    static std::vector<u32> flat(256);
    static sigjmp_buf recover;
    if (const int why = sigsetjmp(recover, 1); why != 0) {
        runtime_fault_recover = nullptr;
        bb_assert_recover = nullptr;
        return why == 2 ? 2 : 1;
    }
    runtime_fault_recover = &recover;
    bb_assert_recover = &recover;
    Shader::Info guess{hw, sw, params};
    guess.list_mode = true;
    guess.flat_override = &flat;
    guess.fetch_override = fetch;
    guess.attrib_override = attribs;
    guess.list_stride = list_format[0];
    guess.list_data_format = list_format[1];
    guess.list_num_format = list_format[2];
    guess.list_image_type = list_image;
    guess.list_swizzle = list_format[3];
    guess.list_buffers = list_buffers;
    guess.list_images = list_images;
    guess.list_cubes = list_cubes_override;
    guess.tess_override = list_tess;
    Shader::Backend::Bindings next{};
    if (sw != SwStage::Compute) {
        next.EnterStage(u32(sw));
    }
    try {
        const auto ir = Shader::TranslateProgram(code, ahead_pools, guess, rt, profile);
        list_shape.buffers.clear();
        for (const auto& buffer : guess.buffers) {
            if (buffer.is_formatted && list_shape.buffers.size() < Shader::Info::ListBindings) {
                list_shape.buffers.push_back(u32(&buffer - guess.buffers.data()));
            }
        }
        list_shape.images.clear();
        list_shape.image_depths.clear();
        for (const auto& image : guess.images) {
            list_shape.images.push_back(image.is_written);
            list_shape.image_depths.push_back(image.is_depth);
        }
        const auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, rt, ir, next);
        const u64 spirv_hash = XXH3_64bits(spv.data(), spv.size() * 4);
        list_last_spirv = spirv_hash;
        LogSpirvProgram("step", params.hash, spv);
        auto& made = program_spirv[params.hash];
        if (std::none_of(made.begin(), made.end(), [](const auto& entry) { return entry.first == translating_classes; })) {
            made.emplace_back(translating_classes, spirv_hash);
        }
        if (list_spirv.insert(spirv_hash).second) {
            ahead_queue.push_back({spirv_hash, params.hash, hw, spv});
        }
    } catch (const std::exception& e) {
        runtime_fault_recover = nullptr;
        bb_assert_recover = nullptr;
        static int shown = 0;
        if (shown++ < 5) {
            std::printf("Shader compile: skipped %llx: %s\n", static_cast<unsigned long long>(params.hash), e.what());
        }
        return 3;
    }
    runtime_fault_recover = nullptr;
    bb_assert_recover = nullptr;
    return 0;
}

// The build runs on a thread of its own; this thread presents blank frames, so the overlay's bar
// keeps moving.
void PipelineCache::CompileAhead() {
    static bool started = false;
    static const bool any_enabled = ParseShaderCompileMode() != ShaderCompileMode::Off;
    // Metal only: the step depends on shaders independent of their draw.
    if (started || !any_enabled || !device.GetCapabilities().free_colour) {
        return;
    }
    started = true;
    const auto cache = Common::FS::GetUserPath(Common::FS::PathType::CacheDir);
    if (const char* seed = std::getenv("BB_PIPELINE_SEED"); seed && *seed) {
        const size_t merged = MergeNotedPipelines(cache / "pipelines-seen.bin", seed);
        std::printf("Pipeline seed: merged %zu new pipelines from %s\n", merged, seed);
        std::fflush(stdout);
    }
    const auto seen = ReadNotedPipelines(cache / "pipelines-seen.bin");
    const ShaderCompileMode mode = ParseShaderCompileMode();
    {
        const std::string current = PipelineSystem();
        if (mode == ShaderCompileMode::Seen) {
            if (seen.empty()) {
                std::printf("Pipeline compile (seen): no pipelines in pipelines-seen.bin, skipping\n");
                std::fflush(stdout);
                return;
            }
            u32 version = 0;
            size_t built_count = 0;
            std::string system;
            u64 expected_archive_count = 0;
            int marker_archive_flag = -1;
            std::ifstream(cache / "pipelines-ahead-seen.complete") >> version >> built_count >>
                system >> expected_archive_count >> marker_archive_flag;
            const bool archive_on = MetalShadow::ArchiveEnabled();
            const int cur_archive_flag = archive_on ? 1 : (ArchiveExplicitlyOff() ? 0 : -1);
            std::error_code ec;
            const bool archive_ok =
                !archive_on ||
                (std::filesystem::exists(cache / "metal-shadow" / "pipelines.binaryarchive", ec) &&
                 MetalShadow::ArchiveDescriptorCount() >= expected_archive_count);
            if (cur_archive_flag >= 0 && version == Serialization::ShaderBinaryVersion &&
                system == current && seen.size() <= built_count &&
                marker_archive_flag == cur_archive_flag && archive_ok) {
                MetalShadow::SetWarmArchiveProtected(true);
                return;
            }
            if (built_count && system != current) {
                std::printf("Pipeline compile (seen): built for %s, this is %s: building again\n",
                            system.c_str(), current.c_str());
            }
        } else {
            // Compiled by an earlier launch of this version. A later session's pipelines bring the
            // step back only with several new states: a run takes minutes, and most new pipelines
            // reuse states the step has already built.
            constexpr u32 new_states_for_a_run = 4;
            u32 version = 0, built = 0;
            std::string system;
            std::ifstream(cache / "pipelines-ahead.complete") >> built >> system;
            if (built && system.empty()) {
                // Written before the system was recorded (0.9.5): taken as this system.
                std::ofstream(cache / "pipelines-ahead.complete") << built << ' ' << current;
                system = current;
            }
            const u32 states = CountStates(seen);
            if (std::ifstream(cache / "shaders-ahead.txt.complete") >> version;
                version == Serialization::ShaderBinaryVersion && system == current &&
                states < built + new_states_for_a_run) {
                return;
            }
            if (built && system != current) {
                std::printf("Pipeline compile: built for %s, this is %s (a macOS update or another "
                            "Mac): building again\n", system.c_str(), current.c_str());
            }
        }
    }
    static std::atomic<bool> finished{false};
    static PipelineCache* self;
    self = this;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 * 1024 * 1024);
    pthread_t thread;
    pthread_create(&thread, &attr, [](void*) -> void* {
        self->CompileAheadWork();
        finished.store(true);
        return nullptr;
    }, nullptr);
    while (!finished.load()) {
        presenter->Present(presenter->PrepareBlankFrame(false), false, false);
        std::this_thread::sleep_for(std::chrono::milliseconds(33));
    }
    pthread_join(thread, nullptr);
    bb_list_shaders_total.store(0);
}

void PipelineCache::CompileAheadWork() {
    const auto cache_dir = Common::FS::GetUserPath(Common::FS::PathType::CacheDir);
    const auto seen = ReadNotedPipelines(cache_dir / "pipelines-seen.bin");
    const ShaderCompileMode mode = ParseShaderCompileMode();
    const bool seen_mode = mode == ShaderCompileMode::Seen;
    if (seen_mode && seen.empty()) {
        std::printf("Pipeline compile (seen): no pipelines in pipelines-seen.bin, skipping\n");
        std::fflush(stdout);
        return;
    }
    std::unordered_set<u64> needed_programs;
    std::unordered_map<u64, std::vector<ComputeSeenSpec>> needed_compute;
    if (seen_mode) {
        needed_programs.reserve(seen.size() * 2);
        for (const auto& p : seen) {
            if (IsCompute(p)) {
                const auto spec = ReadComputeSpec(p);
                if (spec.magic == 1) {
                    needed_compute[p.pixel].push_back(spec);
                }
                continue;
            }
            if (p.vertex) needed_programs.insert(p.vertex);
            if (p.pixel) needed_programs.insert(p.pixel);
            if (const u64 hull = p.key.stage_hashes[u32(SwStage::TessellationControl)]) {
                needed_programs.insert(hull);
            }
            if (const u64 domain = p.key.stage_hashes[u32(SwStage::TessellationEval)]) {
                needed_programs.insert(domain);
            }
            if (const u64 geom = p.key.stage_hashes[u32(SwStage::Geometry)]) {
                needed_programs.insert(geom);
            }
        }
    }
    const char* game_dir = std::getenv("BB_GAME_DIR");
    const ShaderScan scan = ScanGameShaders(game_dir ? game_dir : ".");
    const auto geom_sets = GeometrySets(scan);
    std::unordered_set<u64> paired_exports;
    for (const auto& set : geom_sets) {
        paired_exports.insert(set.export_vs);
    }
    const auto& blob = scan.code;
    static std::array<u32, Shader::ShaderParams::NumShaderUserData> zero_ud{};
    const auto start_time = std::chrono::steady_clock::now();
    u32 programs = 0, faults = 0, asserts = 0, exceptions = 0;
    // The translator can spin on code it was not meant to see: a stuck program is interrupted and
    // skipped through the fault path.
    static std::atomic<u64> watch_ticket{0};
    static std::atomic<bool> watch_stop{false};
    static std::atomic<u32> timeouts{0};
    const pthread_t target = pthread_self();
    std::thread watchdog([target] {
        u64 seen = 0;
        int ticks = 0;
        while (!watch_stop.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const u64 now = watch_ticket.load();
            ticks = now == seen ? ticks + 1 : 0;
            seen = now;
            if (ticks >= 20) {
                ticks = 0;
                timeouts.fetch_add(1);
                pthread_kill(target, SIGSEGV);
            }
        }
    });
    for (const auto& shader : scan.shaders) {
        const u64 hash = shader.hash;
        const u32 kind = shader.kind, rsrc1 = shader.rsrc1, rsrc2 = shader.rsrc2;
        const u32 z_format = shader.z_format, col = shader.colour, en = shader.enable;
        const u32 addr = shader.address, inputs = shader.inputs, exe = shader.executable;
        const size_t offset = shader.offset, length = shader.length;
        if (hash == 0xf9c8eb4aULL) {
            continue; // the translator stops silently on this one
        }
        if (kind == 4) {
            if (seen_mode) {
                const auto it = needed_compute.find(hash);
                if (it == needed_compute.end()) {
                    continue;
                }
                const std::span<const u32> code{blob.data() + offset / 4, length / 4};
                ++programs;
                for (const auto& spec : it->second) {
                    Shader::RuntimeInfo rt{};
                    rt.Initialize(HwStage::Compute, SwStage::Compute);
                    rt.props.num_user_data = (rsrc2 >> 1) & 0x1f;
                    rt.props.num_allocated_vgprs = (rsrc1 & 0x3f) * 4;
                    rt.props.fp_round_mode32 = AmdGpu::FpRoundMode((rsrc1 >> 12) & 3);
                    rt.props.fp_round_mode16_64 = AmdGpu::FpRoundMode((rsrc1 >> 14) & 3);
                    rt.props.fp_denorm_mode32 = AmdGpu::FpDenormMode((rsrc1 >> 16) & 3);
                    rt.props.fp_denorm_mode16_64 = AmdGpu::FpDenormMode((rsrc1 >> 18) & 3);
                    rt.hw.cs.workgroup_size = {z_format, col, en};
                    rt.hw.cs.tgid_enable = {bool(rsrc2 >> 7 & 1), bool(rsrc2 >> 8 & 1),
                                            bool(rsrc2 >> 9 & 1)};
                    const Shader::ShaderParams params{
                        .user_data = std::span<const u32, Shader::ShaderParams::NumShaderUserData>{
                            zero_ud.data(), Shader::ShaderParams::NumShaderUserData},
                        .code = code,
                        .hash = hash,
                    };
                    std::array<Shader::Info::ListBinding, Shader::Info::ListBindings> by_buf{};
                    std::array<Shader::Info::ListBinding, Shader::Info::ListBindings> by_img{};
                    if (spec.magic == 1) {
                        for (size_t i = 0; i < ComputeSeenSpec::MaxBindings; ++i) {
                            const auto& b = spec.buffers[i];
                            by_buf[i] = {b.stride, b.data_format, b.num_format, b.swizzle,
                                         b.image_type};
                            const auto& im = spec.images[i];
                            by_img[i] = {im.stride, im.data_format, im.num_format, im.swizzle,
                                         im.image_type};
                        }
                        list_buffers = by_buf.data();
                        list_images = by_img.data();
                        // Always pass the recorded cube mask (even 0) so replay does not fall back
                        // to list_found_cubes heuristics.
                        list_cubes_override = &spec.cubes_mask;
                        list_format = {};
                        list_image = 0;
                    } else {
                        continue; // skip legacy hash-only compute entries (no binding spec)
                    }
                    watch_ticket.fetch_add(1);
                    const int why = TranslateForCompile(HwStage::Compute, SwStage::Compute, params,
                                                        rt, code, nullptr, nullptr);
                    list_buffers = nullptr;
                    list_images = nullptr;
                    list_cubes_override = nullptr;
                    list_format = {};
                    list_image = 0;
                    if (why != 0) {
                        ++(why == 2 ? asserts : why == 3 ? exceptions : faults);
                    }
                }
                continue;
            }
            // Compute: every register is in the header; the formats are tried.
            static const std::array<std::array<u32, 4>, 16> formats{{{4, 10, 0, 0x4567}, {4, 10, 0, 0x6547},
                {4, 10, 4, 0x4567}, {4, 10, 9, 0x6547}, {4, 4, 7, 0x4001}, {4, 4, 4, 0x4000}, {4, 5, 7, 0x4501},
                {4, 5, 0, 0x4501}, {4, 6, 7, 0x4561}, {8, 11, 7, 0x4501}, {8, 12, 7, 0x4567}, {16, 14, 7, 0x4567},
                {16, 14, 4, 0x4567}, {12, 13, 4, 0x4560}, {1, 1, 0, 0x4001}, {1, 1, 0, 0x0004}}};
            static const std::array<u32, 5> images{9, 13, 10, 8, 12};
            const std::span<const u32> code{blob.data() + offset / 4, length / 4};
            ++programs;
            std::optional<decltype(list_shape)> shape;
            for (const auto& format : formats) {
                for (const u32 image : images) {
                    Shader::RuntimeInfo rt{};
                    rt.Initialize(HwStage::Compute, SwStage::Compute);
                    rt.props.num_user_data = (rsrc2 >> 1) & 0x1f;
                    rt.props.num_allocated_vgprs = (rsrc1 & 0x3f) * 4;
                    rt.props.fp_round_mode32 = AmdGpu::FpRoundMode((rsrc1 >> 12) & 3);
                    rt.props.fp_round_mode16_64 = AmdGpu::FpRoundMode((rsrc1 >> 14) & 3);
                    rt.props.fp_denorm_mode32 = AmdGpu::FpDenormMode((rsrc1 >> 16) & 3);
                    rt.props.fp_denorm_mode16_64 = AmdGpu::FpDenormMode((rsrc1 >> 18) & 3);
                    rt.hw.cs.workgroup_size = {z_format, col, en};
                    rt.hw.cs.tgid_enable = {bool(rsrc2 >> 7 & 1), bool(rsrc2 >> 8 & 1), bool(rsrc2 >> 9 & 1)};
                    const Shader::ShaderParams params{
                        .user_data = std::span<const u32, Shader::ShaderParams::NumShaderUserData>{
                            zero_ud.data(), Shader::ShaderParams::NumShaderUserData},
                        .code = code,
                        .hash = hash,
                    };
                    list_format = format;
                    list_image = image;
                    watch_ticket.fetch_add(1);
                    const int why = TranslateForCompile(HwStage::Compute, SwStage::Compute, params, rt, code, nullptr, nullptr);
                    list_format = {};
                    list_image = 0;
                    if (why != 0) {
                        ++(why == 2 ? asserts : why == 3 ? exceptions : faults);
                    } else if (!shape) {
                        shape = list_shape;
                    }
                }
            }
            if (shape && shape->buffers.size() + shape->images.size() >= 2) {
                const auto cs_ro = ImageTypesFromMask(shader.ro_image_types);
                const auto cs_rw = ImageTypesFromMask(shader.rw_image_types);
                const auto translate = [&] {
                    Shader::RuntimeInfo rt{};
                    rt.Initialize(HwStage::Compute, SwStage::Compute);
                    rt.props.num_user_data = (rsrc2 >> 1) & 0x1f;
                    rt.props.num_allocated_vgprs = (rsrc1 & 0x3f) * 4;
                    rt.props.fp_round_mode32 = AmdGpu::FpRoundMode((rsrc1 >> 12) & 3);
                    rt.props.fp_round_mode16_64 = AmdGpu::FpRoundMode((rsrc1 >> 14) & 3);
                    rt.props.fp_denorm_mode32 = AmdGpu::FpDenormMode((rsrc1 >> 16) & 3);
                    rt.props.fp_denorm_mode16_64 = AmdGpu::FpDenormMode((rsrc1 >> 18) & 3);
                    rt.hw.cs.workgroup_size = {z_format, col, en};
                    rt.hw.cs.tgid_enable = {bool(rsrc2 >> 7 & 1), bool(rsrc2 >> 8 & 1), bool(rsrc2 >> 9 & 1)};
                    const Shader::ShaderParams params{
                        .user_data = std::span<const u32, Shader::ShaderParams::NumShaderUserData>{
                            zero_ud.data(), Shader::ShaderParams::NumShaderUserData},
                        .code = code,
                        .hash = hash,
                    };
                    list_format = formats[0];
                    list_image = images[0];
                    watch_ticket.fetch_add(1);
                    const int why = TranslateForCompile(HwStage::Compute, SwStage::Compute, params, rt, code, nullptr, nullptr);
                    if (why != 0) {
                        ++(why == 2 ? asserts : why == 3 ? exceptions : faults);
                    }
                };
                TranslateBindingForms(*shape, cs_ro, cs_rw, translate);
                list_format = {};
                list_image = 0;
            }
            continue;
        }
        if (kind == 3 || kind == 7 || shader.domain) {
            continue; // translated below, with the programs they run with
        }
        if (seen_mode && !needed_programs.contains(hash)) {
            continue;
        }
        if (kind == 5 && !seen_mode && !paired_exports.contains(hash)) {
            continue; // unpaired export shader (e.g. stream-out or unused eboot stubs)
        }
        const bool fragment = kind == 2;
        const bool local = kind == 6; // the vertex stage of a tessellated draw
        const bool export_vs = kind == 5; // the vertex stage of a geometry-shader draw
        const auto hw = fragment    ? HwStage::Fragment
                        : local     ? HwStage::Local
                        : export_vs ? HwStage::Export
                                    : HwStage::Vertex;
        const auto sw = fragment ? SwStage::Fragment : SwStage::Vertex;
        const std::span<const u32> code{blob.data() + offset / 4, length / 4};
        const auto& input_order = shader.input_order;
        std::vector<std::vector<u8>> classes_list;
        if (!fragment) {
            classes_list = shader.attribute_classes;
            for (auto& c : PlannedAttributeClasses(shader)) {
                if (std::find(classes_list.begin(), classes_list.end(), c) == classes_list.end()) {
                    classes_list.push_back(std::move(c));
                }
            }
        }
        std::vector<u32> gfx_ro = ImageTypesFromMask(shader.ro_image_types);
        if (gfx_ro.size() > 1) {
            // Cube bindings are detected per-instruction by list_found_cubes; stripping Cube
            // when mixed with 2D avoids 2^N blowup across model/decal shaders.
            std::erase(gfx_ro, u32(AmdGpu::ImageType::Cube));
        }
        const auto gfx_rw = ImageTypesFromMask(shader.rw_image_types);
        const bool single_non_2d_ro =
            gfx_ro.size() == 1 && gfx_ro[0] != u32(AmdGpu::ImageType::Color2D) && gfx_rw.empty();
        const u32 candidates = fragment ? 1 : std::max<u32>(u32(classes_list.size()), 1);
        ++programs;
        for (u32 candidate = 0; candidate < candidates; ++candidate) {
            const bool front_face = fragment && (z_format >> 8 & 1) != 0;
            Shader::RuntimeInfo rt{};
            rt.Initialize(hw, sw);
            rt.props.num_user_data = (rsrc2 >> 1) & 0x1f;
            rt.props.num_allocated_vgprs = ((rsrc1 & 0x3f) + 1) * 4;
            rt.props.fp_round_mode32 = AmdGpu::FpRoundMode((rsrc1 >> 12) & 3);
            rt.props.fp_round_mode16_64 = AmdGpu::FpRoundMode((rsrc1 >> 14) & 3);
            rt.props.fp_denorm_mode32 = AmdGpu::FpDenormMode((rsrc1 >> 16) & 3);
            rt.props.fp_denorm_mode16_64 = AmdGpu::FpDenormMode((rsrc1 >> 18) & 3);
            std::optional<Shader::Gcn::FetchShaderData> fetch;
            std::vector<AmdGpu::Buffer> attribs(256);
            if (fragment) {
                std::memcpy(&rt.hw.fs.en_flags, &en, sizeof(en));
                std::memcpy(&rt.hw.fs.addr_flags, &addr, sizeof(addr));
                rt.hw.fs.num_inputs = inputs;
                rt.hw.fs.z_export_format = static_cast<AmdGpu::ShaderExportFormat>(z_format & 0xff);
                // What the shader exports besides colour, as PipelineCache::BuildRuntimeInfo
                // reads DB_SHADER_CONTROL; the header holds the register.
                const auto control = std::bit_cast<AmdGpu::DepthShaderControl>(shader.depth_control);
                rt.hw.fs.mrtz_mask = control.z_export_enable |
                                     (control.stencil_op_val_export_enable |
                                      control.stencil_test_val_export_enable) << 1 |
                                     control.mask_export_enable << 2 |
                                     control.coverage_to_mask_enable << 3;
                for (size_t i = 0; i < input_order.size(); ++i) {
                    rt.hw.fs.inputs[i].param_index = input_order[i];
                }
                rt.hw.fs.front_face_all_bits = front_face;
                // The same values PipelineCache::BuildRuntimeInfo gives (Profile::free_colour).
                for (u32 i = 0; i < Shader::MaxColorBuffers; ++i) {
                    const auto format = static_cast<AmdGpu::ShaderExportFormat>((col >> (4 * i)) & 0xf);
                    auto& colour = rt.hw.fs.color_buffers[i];
                    colour.data_format = AmdGpu::DataFormat::FormatInvalid;
                    colour.num_format = format == AmdGpu::ShaderExportFormat::ABGR_UINT16  ? AmdGpu::NumberFormat::Uint
                                        : format == AmdGpu::ShaderExportFormat::ABGR_SINT16 ? AmdGpu::NumberFormat::Sint
                                                                                       : AmdGpu::NumberFormat::Float;
                    colour.export_format = format;
                    colour.swizzle = AmdGpu::IdentityMapping;
                }
            } else {
                if (local) {
                    rt.props.num_input_vgprs = (rsrc1 >> 24) & 3;
                    rt.hw.ls.ls_stride = shader.ls_stride;
                } else if (export_vs) {
                    rt.props.num_input_vgprs = (rsrc1 >> 24) & 3;
                    rt.hw.es.vertex_data_size = shader.es_vertex_data_size;
                } else {
                    rt.props.num_input_vgprs = exe ? 0 : 3;
                    // The only output map the game sets; a shader with no such export is unchanged.
                    rt.hw.vs.num_outputs = 1;
                    rt.hw.vs.outputs[0][0] = Shader::Output::ClipDist0;
                    rt.hw.vs.outputs[0][1] = Shader::Output::ClipDist1;
                }
                fetch.emplace();
                u32 index = 0;
                const auto no_attributes = std::vector<u8>{};
                for (const u8 number : classes_list.empty() ? no_attributes : classes_list[candidate]) {
                    Shader::Gcn::VertexAttribute attrib{};
                    attrib.semantic = u8(index);
                    attrib.dest_vgpr = u8(4 + 4 * index);
                    attrib.num_elements = 4;
                    attrib.dword_offset = u8(index * 4);
                    fetch->attributes.push_back(attrib);
                    auto& v = attribs[attrib.dword_offset];
                    v.base_address = 1;
                    v.num_records = 1;
                    v.data_format = u32(AmdGpu::DataFormat::Format32_32_32_32);
                    v.num_format = u32(number == 2   ? AmdGpu::NumberFormat::Uint
                                       : number == 1 ? AmdGpu::NumberFormat::Sint
                                                     : AmdGpu::NumberFormat::Float);
                    using S = AmdGpu::CompSwizzle;
                    // Any format the host fills gives the same shader (Gcn::HostFillsAttribute).
                    v.dst_sel_x = u32(S::Red);
                    v.dst_sel_y = u32(S::Green);
                    v.dst_sel_z = u32(S::Blue);
                    v.dst_sel_w = u32(S::Alpha);
                    ++index;
                }
            }
            const Shader::ShaderParams params{
                .user_data = std::span<const u32, Shader::ShaderParams::NumShaderUserData>{
                    zero_ud.data(), Shader::ShaderParams::NumShaderUserData},
                .code = code,
                .hash = hash,
            };
            watch_ticket.fetch_add(1);
            translating_classes = fragment || classes_list.empty()
                                      ? std::vector<u8>{}
                                      : classes_list[candidate];
            if (single_non_2d_ro) {
                list_format = {0, 10, 0, 0x4567};
                list_image = gfx_ro[0];
            }
            const int why = TranslateForCompile(hw, sw, params, rt, code, fetch ? &*fetch : nullptr, attribs.data());
            list_format = {};
            list_image = 0;
            if (why != 0) {
                ++(why == 2 ? asserts : why == 3 ? exceptions : faults);
                if (candidate == 0) {
                    std::printf("Shader compile: not translated (%s): %s %s kind %u, %zu attributes\n",
                                why == 2 ? "assertion" : why == 3 ? "exception" : "fault",
                                shader.executable ? "exe" : shader.bundle.c_str(),
                                shader.executable ? fmt::format("@{:x}", shader.position).c_str()
                                                  : shader.name.c_str(),
                                kind, shader.attribute_sizes.size());
                }
            } else {
                const bool has_depth_img =
                    std::ranges::any_of(list_shape.image_depths, [](bool d) { return d; });
                const bool need_image_sweep =
                    !list_shape.images.empty() &&
                    (gfx_ro.size() > 1 || !gfx_rw.empty() || (single_non_2d_ro && has_depth_img));
                if (need_image_sweep) {
                    const auto gfx_shape = list_shape;
                    TranslateImageTypes(hash, gfx_shape, gfx_ro, gfx_rw, [&] {
                        Shader::RuntimeInfo variant_rt = rt;
                        watch_ticket.fetch_add(1);
                        const int vwhy = TranslateForCompile(
                            hw, sw, params, variant_rt, code, fetch ? &*fetch : nullptr, attribs.data());
                        if (vwhy != 0) {
                            ++(vwhy == 2 ? asserts : vwhy == 3 ? exceptions : faults);
                        }
                    });
                }
            }
        }
    }
    // Tessellation: each hull program with the local programs that feed it and the domain
    // programs that follow it, paired by file name in their bundle. What the game sets for the
    // draw comes from their headers: the strides, the control points, the tessellation type.
    {
        std::unordered_map<u64, const ScannedShader*> by_hash;
        for (const auto& p : scan.shaders) {
            by_hash.emplace(p.hash, &p);
        }
        const auto translate = [&](const ScannedShader& p, HwStage hw, SwStage sw,
                                   const Shader::TessellationDataConstantBuffer& constants,
                                   auto&& fill) -> u64 {
            Shader::RuntimeInfo rt{};
            rt.Initialize(hw, sw);
            rt.props.num_user_data = (p.rsrc2 >> 1) & 0x1f;
            rt.props.num_input_vgprs = (p.rsrc1 >> 24) & 3;
            rt.props.num_allocated_vgprs = ((p.rsrc1 & 0x3f) + 1) * 4;
            rt.props.fp_round_mode32 = AmdGpu::FpRoundMode((p.rsrc1 >> 12) & 3);
            rt.props.fp_round_mode16_64 = AmdGpu::FpRoundMode((p.rsrc1 >> 14) & 3);
            rt.props.fp_denorm_mode32 = AmdGpu::FpDenormMode((p.rsrc1 >> 16) & 3);
            rt.props.fp_denorm_mode16_64 = AmdGpu::FpDenormMode((p.rsrc1 >> 18) & 3);
            fill(rt);
            const std::span<const u32> code{blob.data() + p.offset / 4, p.length / 4};
            const Shader::ShaderParams params{
                .user_data = std::span<const u32, Shader::ShaderParams::NumShaderUserData>{
                    zero_ud.data(), Shader::ShaderParams::NumShaderUserData},
                .code = code,
                .hash = p.hash,
            };
            watch_ticket.fetch_add(1);
            translating_classes = {};
            list_tess = &constants;
            list_last_spirv = 0;
            const int why = TranslateForCompile(hw, sw, params, rt, code, nullptr, nullptr);
            list_tess = nullptr;
            if (why != 0) {
                ++(why == 2 ? asserts : why == 3 ? exceptions : faults);
                std::printf("Shader compile: not translated (%s): %s %s\n",
                            why == 2 ? "assertion" : why == 3 ? "exception" : "fault",
                            p.bundle.c_str(), p.name.c_str());
                return 0;
            }
            return list_last_spirv;
        };
        std::map<std::pair<u64, u32>, u64> hull_spirv;   // by program and local stride
        std::map<std::tuple<u64, u32, u32>, u64> domain_spirv; // by program, stride, registers
        u32 triples = 0, missing = 0;
        for (const TessStages& set : TessellationSets(scan)) {
            if (seen_mode && (!needed_programs.contains(set.local) ||
                              !needed_programs.contains(set.hull) ||
                              !needed_programs.contains(set.domain))) {
                continue;
            }
            const ScannedShader* l = by_hash.at(set.local);
            const ScannedShader* h = by_hash.at(set.hull);
            const ScannedShader* d = by_hash.at(set.domain);
            Shader::TessellationDataConstantBuffer tc{};
            tc.ls_stride = l->ls_stride;
            tc.hs_cp_stride = h->output_stride ? h->output_stride : l->ls_stride;
            tc.num_patches = 15; // the patch terms are 0 in translation: any count is one shader
            tc.hs_output_base = h->output_stride ? h->input_points * l->ls_stride * tc.num_patches : 0;
            tc.patch_output_size = tc.hs_cp_stride * h->output_points;
            tc.patch_const_size = 16 * h->patch_constants;
            tc.patch_const_base = tc.hs_output_base + tc.patch_output_size * tc.num_patches;
            tc.off_chip_tessellation_factor_threshold = 512.0f;
            tc.first_edge_tess_factor_index = h->first_edge;
            const auto config = std::bit_cast<AmdGpu::TessellationConfig>(h->tess_param & 0xff);
            auto hs = hull_spirv.find({h->hash, tc.ls_stride});
            if (hs == hull_spirv.end()) {
                ++programs;
                const u64 made = translate(*h, HwStage::Hull, SwStage::TessellationControl, tc,
                                           [&](Shader::RuntimeInfo& rt) {
                    rt.sw.tcs.num_input_control_points = h->input_points;
                    rt.sw.tcs.num_threads = h->threads;
                    rt.sw.tcs.tess_type = config.type;
                    rt.sw.tcs.offchip_lds_enable = (h->rsrc2 >> 7) & 1;
                });
                hs = hull_spirv.emplace(std::pair{h->hash, tc.ls_stride}, made).first;
            }
            const std::tuple key{d->hash, tc.hs_cp_stride, h->tess_param & 0xff};
            auto ds = domain_spirv.find(key);
            if (ds == domain_spirv.end()) {
                ++programs;
                const u64 made = translate(*d, HwStage::Vertex, SwStage::TessellationEval, tc,
                                           [&](Shader::RuntimeInfo& rt) {
                    rt.hw.vs.num_outputs = 1;
                    rt.hw.vs.outputs[0][0] = Shader::Output::ClipDist0;
                    rt.hw.vs.outputs[0][1] = Shader::Output::ClipDist1;
                    rt.sw.tes.tess_type = config.type;
                    rt.sw.tes.tess_topology = config.topology;
                    rt.sw.tes.tess_partitioning = config.partitioning;
                });
                ds = domain_spirv.emplace(key, made).first;
            }
            ++triples;
            missing += hs->second == 0 || ds->second == 0;
            tess_spirv[set] = {hs->second, ds->second};
        }
        std::printf("Shader compile: tessellation: %zu hull, %zu domain translations, %u stage sets, "
                    "%u with a stage not translated\n",
                    hull_spirv.size(), domain_spirv.size(), triples, missing);
        std::fflush(stdout);

        // Geometry: each geometry program paired with the export vertex program that feeds it.
        // The ES->GS ring item size comes from the export shader's header; the output primitive,
        // max vertices, output item size, copy shader and output control come from the GS header.
        std::set<GeomStages> to_translate(geom_sets.begin(), geom_sets.end());
        if (seen_mode) {
            for (const auto& p : seen) {
                if (IsCompute(p)) {
                    continue;
                }
                const u64 geom = p.key.stage_hashes[u32(SwStage::Geometry)];
                const u64 hull = p.key.stage_hashes[u32(SwStage::TessellationControl)];
                if (geom && !hull && p.vertex && by_hash.contains(p.vertex) && by_hash.contains(geom)) {
                    to_translate.insert({p.vertex, geom});
                }
            }
        }
        std::map<std::pair<u64, u32>, u64> gs_spirv; // by GS hash and ES ring item size
        u32 geom_pairs = 0, geom_missing = 0;
        for (const GeomStages& set : to_translate) {
            if (seen_mode && (!needed_programs.contains(set.export_vs) ||
                              !needed_programs.contains(set.geometry))) {
                continue;
            }
            const auto es_it = by_hash.find(set.export_vs);
            const auto gs_it = by_hash.find(set.geometry);
            if (es_it == by_hash.end() || gs_it == by_hash.end()) {
                continue;
            }
            const ScannedShader* es = es_it->second;
            const ScannedShader* gs = gs_it->second;
            if (gs->gs_streamout || gs->copy_length == 0) {
                continue;
            }
            auto it = gs_spirv.find({gs->hash, es->es_vertex_data_size});
            if (it == gs_spirv.end()) {
                ++programs;
                Shader::RuntimeInfo rt{};
                rt.Initialize(HwStage::Geometry, SwStage::Geometry);
                rt.props.num_user_data = (gs->rsrc2 >> 1) & 0x1f;
                rt.props.num_input_vgprs = (gs->rsrc1 >> 24) & 3;
                rt.props.num_allocated_vgprs = ((gs->rsrc1 & 0x3f) + 1) * 4;
                rt.props.fp_round_mode32 = AmdGpu::FpRoundMode((gs->rsrc1 >> 12) & 3);
                rt.props.fp_round_mode16_64 = AmdGpu::FpRoundMode((gs->rsrc1 >> 14) & 3);
                rt.props.fp_denorm_mode32 = AmdGpu::FpDenormMode((gs->rsrc1 >> 16) & 3);
                rt.props.fp_denorm_mode16_64 = AmdGpu::FpDenormMode((gs->rsrc1 >> 18) & 3);
                const auto out_ctl = std::bit_cast<AmdGpu::VsOutputControl>(gs->gs_vs_output_control);
                rt.hw.gs.num_outputs = MapOutputs(rt.hw.gs.outputs, out_ctl);
                rt.hw.gs.output_vertices = gs->gs_max_vert_out;
                const auto inst_cnt = std::bit_cast<AmdGpu::GsInstances>(gs->gs_instance_cnt);
                rt.hw.gs.num_invocations = inst_cnt.IsEnabled() ? inst_cnt.count : 1;
                rt.hw.gs.in_primitive = static_cast<AmdGpu::PrimitiveType>(gs->gs_in_primitive);
                const auto out_prim = std::bit_cast<AmdGpu::GsOutPrimitiveType>(gs->gs_out_prim);
                for (u32 stream_id = 0; stream_id < Shader::GsMaxOutputStreams; ++stream_id) {
                    rt.hw.gs.out_primitive[stream_id] = out_prim.GetPrimitiveType(stream_id);
                }
                rt.hw.gs.in_vertex_data_size = es->es_vertex_data_size;
                rt.hw.gs.out_vertex_data_size = gs->gs_vert_itemsize;
                rt.hw.gs.mode = AmdGpu::GsScenario::ScenarioG;
                rt.hw.gs.vs_copy =
                    std::span<const u32>{blob.data() + gs->copy_offset / 4, gs->copy_length / 4};
                rt.hw.gs.vs_copy_hash = gs->copy_hash;
                const std::span<const u32> code{blob.data() + gs->offset / 4, gs->length / 4};
                const Shader::ShaderParams params{
                    .user_data = std::span<const u32, Shader::ShaderParams::NumShaderUserData>{
                        zero_ud.data(), Shader::ShaderParams::NumShaderUserData},
                    .code = code,
                    .hash = gs->hash,
                };
                watch_ticket.fetch_add(1);
                translating_classes = {};
                list_last_spirv = 0;
                const int why =
                    TranslateForCompile(HwStage::Geometry, SwStage::Geometry, params, rt, code,
                                        nullptr, nullptr);
                u64 made = 0;
                if (why != 0) {
                    ++(why == 2 ? asserts : why == 3 ? exceptions : faults);
                    std::printf("Shader compile: not translated (%s): %s %s\n",
                                why == 2 ? "assertion" : why == 3 ? "exception" : "fault",
                                gs->bundle.c_str(), gs->name.c_str());
                } else {
                    made = list_last_spirv;
                }
                it = gs_spirv.emplace(std::pair{gs->hash, es->es_vertex_data_size}, made).first;
            }
            ++geom_pairs;
            geom_missing += it->second == 0;
            geom_spirv[set] = it->second;
        }
        std::printf("Shader compile: geometry: %zu gs translations, %u stage sets, %u with a stage "
                    "not translated\n",
                    gs_spirv.size(), geom_pairs, geom_missing);
        std::fflush(stdout);
    }
    watch_stop.store(true);
    watchdog.join();
    // What an earlier run compiled is skipped; the .complete file stops later launches here.
    const auto record_path = cache_dir / "shaders-ahead.txt";
    std::unordered_set<u64> compiled;
    if (!seen_mode) {
        std::ifstream record(record_path);
        std::string line;
        if (std::getline(record, line) &&
            line == fmt::format("version {}", Serialization::ShaderBinaryVersion)) {
            while (std::getline(record, line)) {
                compiled.insert(std::strtoull(line.c_str(), nullptr, 16));
            }
        }
    }
    const bool fresh = compiled.empty();
    std::ofstream record;
    if (!seen_mode) {
        record.open(record_path, fresh ? std::ios::trunc : std::ios::app);
        if (fresh) {
            record << fmt::format("version {}\n", Serialization::ShaderBinaryVersion);
        }
    }
    if (const char* check = std::getenv("BB_PIPELINE_PLAN_CHECK")) {
        CheckPlan(scan, ReadNotedPipelines(check));
        std::_Exit(0);
    }
#if defined(__APPLE__) && TARGET_OS_IPHONE
    constexpr bool is_ios = true;
#else
    constexpr bool is_ios = false;
#endif
    const bool warm_seen_only = seen_mode || is_ios;
    const bool to_archive = seen_mode;
    std::vector<AheadPipeline> planned;
    if (warm_seen_only) {
        planned.reserve(seen.size());
        for (const auto& p : seen) {
            if (!IsCompute(p)) {
                planned.push_back(p);
            }
        }
    } else {
        planned = PlanPipelines(scan, seen);
    }
    std::printf("Pipeline compile: %zu seen (%zu graphics, %zu compute), %zu planned (%s%s)\n",
                seen.size(),
                std::ranges::count_if(seen, [](const AheadPipeline& p) { return !IsCompute(p); }),
                std::ranges::count_if(seen, [](const AheadPipeline& p) { return IsCompute(p); }),
                planned.size(), warm_seen_only ? "seen only" : "full plan",
                to_archive ? ", writing binary archive" : "");
    std::fflush(stdout);
    // Pipelines need every shader's module; Metal's cache makes the compiled ones quick.
    const bool need_modules = !planned.empty() || !needed_compute.empty();
    bb_list_shaders_done.store(u32(std::ranges::count_if(
        list_spirv, [&](u64 hash) { return compiled.contains(hash); })));
    bb_list_shaders_total.store(u32(list_spirv.size()));
    std::vector<VideoCore::Backend::ShaderHandle> modules;
    std::unordered_map<u64, vk::ShaderModule> native_modules;
    std::vector<std::pair<u64, vk::ShaderModule>> compute_modules;
    constexpr u32 most_waiting = 64;
    const u32 already = bb_list_shaders_done.load();
    u32 submitted = already;
    for (const auto& shader : ahead_queue) {
        const bool known = compiled.contains(shader.spirv_hash);
        if (known && !need_modules) {
            continue;
        }
        // Only a new shader is counted when it finishes: a compiled one needs no waiting for. A
        // count that stops moving for 10 s (a shader that never reports) no longer holds the step.
        for (u32 waited = 0, last = bb_list_shaders_done.load();
             !known && submitted > bb_list_shaders_done.load() + most_waiting;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            const u32 now = bb_list_shaders_done.load();
            waited = now == last ? waited + 1 : 0;
            last = now;
            if (waited == 5000) {
                std::printf("Shader compile: %u of %u submitted shaders reported after 10 s; going on\n",
                            now, submitted);
                std::fflush(stdout);
                submitted = now;
            }
        }
        modules.push_back(MakeShader(shader.spirv, GetShaderName(shader.stage, shader.program, 0)));
        if (shader.stage == HwStage::Compute) {
            if (to_archive) {
                compute_modules.emplace_back(shader.spirv_hash, NativeModule(modules.back()));
            } else {
                MetalShadow::WarmCompute(NativeModule(modules.back()), false);
            }
        }
        submitted += !known;
        native_modules[shader.spirv_hash] = NativeModule(modules.back());
        if (!seen_mode && !known) {
            record << fmt::format("{:x}\n", shader.spirv_hash);
        }
    }
    int still = 0;
    u32 last = 0;
    while (bb_list_shaders_done.load() < bb_list_shaders_total.load() && still < 100) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const u32 now = bb_list_shaders_done.load();
        still = now == last ? still + 1 : 0;
        last = now;
    }
    if (!seen_mode) {
        record.close();
        std::ofstream(record_path.string() + ".complete") << Serialization::ShaderBinaryVersion;
    }
    if (to_archive) {
        MetalShadow::BeginWarmArchive();
    }
    u32 compute_made = 0, compute_failed = 0;
    std::unordered_set<u64> compute_spirv_built;
    if (to_archive && !compute_modules.empty()) {
        const auto cs_start = std::chrono::steady_clock::now();
        for (const auto& [spv_hash, mod] : compute_modules) {
            if (MetalShadow::WarmCompute(mod, /*to_archive=*/true)) {
                ++compute_made;
                compute_spirv_built.insert(spv_hash);
            } else {
                ++compute_failed;
            }
        }
        std::printf("Pipeline compile (compute): %u built, %u failed, %.1f s\n", compute_made,
                    compute_failed,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - cs_start)
                        .count());
        std::fflush(stdout);
    }
    size_t cs_built = 0;
    for (const auto& [prog, _] : needed_compute) {
        if (const auto it = program_spirv.find(prog); it != program_spirv.end()) {
            if (std::ranges::any_of(it->second, [&](const auto& entry) {
                    return compute_spirv_built.contains(entry.second);
                })) {
                ++cs_built;
            }
        }
    }
    // Outside seen mode, always call BuildPlanned even on an empty plan so it still writes
    // pipelines-ahead.complete.
    const bool gfx_ok =
        (!to_archive || !planned.empty())
            ? BuildPlanned(planned, CountStates(seen), native_modules, to_archive)
            : true;
    // Judge seen compute per program and treat missing seen compute programs as failures.
    const size_t cs_total = needed_compute.size();
    const size_t cs_bad = cs_total >= cs_built ? cs_total - cs_built : 0;
    const bool cs_ok = cs_total == 0 || cs_bad <= std::max<size_t>(2, cs_total / 20);
    const bool any_built = (!planned.empty() && gfx_ok) || cs_built > 0;
    const bool build_ok = any_built && gfx_ok && cs_ok;
    if (to_archive) {
        const bool archive_on = MetalShadow::ArchiveEnabled();
        const bool saved = MetalShadow::FinishWarmArchive(build_ok);
        if (archive_on && saved) {
            std::ofstream(cache_dir / "pipelines-ahead-seen.complete")
                << Serialization::ShaderBinaryVersion << ' ' << seen.size() << ' '
                << PipelineSystem() << ' ' << MetalShadow::ArchiveDescriptorCount() << " 1";
        } else if (!archive_on && ArchiveExplicitlyOff() && build_ok) {
            std::ofstream(cache_dir / "pipelines-ahead-seen.complete")
                << Serialization::ShaderBinaryVersion << ' ' << seen.size() << ' '
                << PipelineSystem() << " 0 0";
        } else {
            std::printf("Pipeline compile (seen): archive not saved or warm-up incomplete; marker "
                        "left unwritten\n");
            std::fflush(stdout);
        }
    }
    for (auto module : modules) {
        MetalShadow::ForgetModule(NativeModule(module));
        ReleaseShader(module);
    }
    modules.clear();
    modules.shrink_to_fit();
    const size_t shader_count = list_spirv.size();
    native_modules.clear();
    ahead_queue.clear();
    ahead_queue.shrink_to_fit();
    list_spirv.clear();
    program_spirv.clear();
    tess_spirv.clear();
    geom_spirv.clear();
    const size_t pruned = MetalShadow::PruneWarmModules();
    std::printf("Shader compile: %u programs, %zu shaders, %u already compiled, %zu warm modules "
                "pruned, %u faults, %u asserts, %u exceptions, %u timeouts, %.1f s\n",
                programs, shader_count, already, pruned, faults, asserts, exceptions,
                timeouts.load(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count());
    std::fflush(stdout);
    if (std::getenv("BB_SHADER_COMPILE_EXIT")) {
        std::_Exit(0);
    }
}


VideoCore::Backend::ShaderHandle PipelineCache::CompileModule(Shader::Info& info, Shader::RuntimeInfo& runtime_info,
                                              const std::span<const u32>& code, size_t perm_idx,
                                              Shader::Backend::Bindings& binding, bool cached) {
    LOG_INFO(Render_Vulkan, "Compiling {} shader {:#x} {}", info.hw_stage, info.pgm_hash,
             perm_idx != 0 ? "(permutation)" : "");
    DumpShader(code, info.pgm_hash, info.hw_stage, perm_idx, "bin");
    CompileTimer timer;

    const auto ir_program = Shader::TranslateProgram(code, pools, info, runtime_info, profile);
    const auto binding_before_emit = binding;
    auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, ir_program, binding);
    LogSpirvProgram("play", info.pgm_hash, spv);
    const bool fixed_quad_probe = FixedQuadProbe();
    if (fixed_quad_probe && info.sw_stage == SwStage::TessellationControl) {
        std::printf("Fixed quad hull eligibility: outer %u\n", info.fixed_quad_outer);
    }
    if (fixed_quad_probe && info.hw_stage == HwStage::Local) {
        std::printf("Fixed quad local output map: %u attributes\n",
                    info.fixed_quad_output_count);
    }
    if (fixed_quad_probe && info.sw_stage == SwStage::TessellationEval &&
        runtime_info.sw.tes.tess_type == AmdGpu::TessellationType::Quad &&
        info.uses_patches == 0) {
        auto vertex_info = runtime_info;
        vertex_info.fixed_quad_vertex = true;
        vertex_info.fixed_quad_vertex_count = 36;
        auto probe_binding = binding_before_emit;
        auto vertex_spv =
            Shader::Backend::SPIRV::EmitSPIRV(profile, vertex_info, ir_program, probe_binding);
        DumpShader(vertex_spv, info.pgm_hash, info.hw_stage, perm_idx, "fixed-vertex.spv");
        ReleaseShader(MakeShader(vertex_spv, {}));
        std::printf("Fixed quad vertex module: %zu words, %u patch inputs\n", vertex_spv.size(),
                    std::popcount(info.uses_patches));
    }
    DumpShader(spv, info.pgm_hash, info.hw_stage, perm_idx, "spv");

    auto patch = GetShaderPatch(info.pgm_hash, info.hw_stage, perm_idx, "spv");
    const bool is_patched = patch && EmulatorSettings.IsPatchShaders();
    if (is_patched) {
        LOG_INFO(Loader, "Loaded patch for {} shader {:#x}", info.hw_stage, info.pgm_hash);
    }
    const auto name = GetShaderName(info.hw_stage, info.pgm_hash, perm_idx);
    const VideoCore::Backend::ShaderHandle module =
        MakeShader(is_patched ? std::span<const u32>{*patch} : std::span<const u32>{spv}, name);

    if (EmulatorSettings.IsShaderCollect()) {
        DebugState.CollectShader(name, info.sw_stage, NativeModule(module), spv, code,
                                 patch ? *patch : std::span<const u32>{}, is_patched);
    }
    if (cached) {
        RegisterShaderBinary(std::move(spv), info.pgm_hash, perm_idx);
    }
    return module;
}

size_t PipelineCache::NewPermutationIndex(u64 program_hash, size_t in_memory, bool cached) {
    const auto it = cached_permutations.find(program_hash);
    const size_t index = it == cached_permutations.end() ? in_memory : std::max(in_memory, it->second);
    if (cached) {
        cached_permutations[program_hash] = index + 1;
    }
    return index;
}

namespace {
/// BB_SHADER_AHEAD: one thread for the workers' translations, with a stack for the translator
/// (workers have the system's small default), running one at a time for the caller.
class AheadThread {
public:
    AheadThread() {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 16 * 1024 * 1024);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_t thread;
        pthread_create(&thread, &attr, [](void* self) -> void* {
            static_cast<AheadThread*>(self)->Loop();
            return nullptr;
        }, this);
        pthread_attr_destroy(&attr);
    }
    void Run(const std::function<void()>& job) {
        std::scoped_lock one_caller{caller};
        std::unique_lock lk{mutex};
        current = &job;
        cv.notify_all();
        cv.wait(lk, [this] { return current == nullptr; });
    }

private:
    void Loop() {
        std::unique_lock lk{mutex};
        for (;;) {
            cv.wait(lk, [this] { return current != nullptr; });
            lk.unlock();
            (*current)();
            lk.lock();
            current = nullptr;
            cv.notify_all();
        }
    }
    std::mutex caller, mutex;
    std::condition_variable cv;
    const std::function<void()>* current = nullptr;
};
} // namespace

void PipelineCache::TranslateAhead(HwStage hw_stage, SwStage sw_stage,
                                   const Shader::ShaderParams& params,
                                   Shader::RuntimeInfo runtime_info,
                                   Shader::Backend::Bindings& binding) {
    static const bool on = [] {
        const char* env = std::getenv("BB_SHADER_AHEAD");
        return env && env[0] == '1' && Shader::UsePortableSrtWalker();
    }();
    if (!on) {
        return;
    }
    static AheadThread thread;
    thread.Run([&] {
        const u64 seen_key = HashCombine(
            HashCombine(params.hash, XXH3_64bits(&runtime_info, sizeof(runtime_info))),
            XXH3_64bits(&binding, sizeof(binding)));
        if (const auto it = ahead_seen.find(seen_key); it != ahead_seen.end()) {
            binding = it->second;
            return;
        }
        // The code is the pending draw's, valid until it has run; what the translation reads
        // through pointers may not be, as for the worker's own walk (GetProgram).
        sigjmp_buf recover;
        if (sigsetjmp(recover, 0)) {
            return;
        }
        runtime_fault_recover = &recover;
        Shader::Info info{hw_stage, sw_stage, params};
        auto next = binding;
        const auto ir = Shader::TranslateProgram(params.code, ahead_pools, info, runtime_info, profile);
        auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, ir, next);
        runtime_fault_recover = nullptr;
        ahead_seen.emplace(seen_key, next);
        binding = next;
        ReleaseShader(MakeShader(spv, GetShaderName(hw_stage, params.hash, 0)));
        if (ShaderLogOn()) {
            std::printf("Shader ahead: %zu translated\n", ahead_seen.size());
        }
    });
}

PipelineCache::Result PipelineCache::GetProgram(PipelineSelection& sel, HwStage hw_stage,
                                                SwStage sw_stage,
                                                const Shader::ShaderParams& params,
                                                Shader::Backend::Bindings& binding,
                                                Shader::StageSharpCache* out_sharps) {
    if (!sel.worker) {
        CompileAhead();
    }
    auto runtime_info = BuildRuntimeInfo(sel, hw_stage, sw_stage);
    if (profile.stage_bindings && sw_stage != SwStage::Compute) {
        binding.EnterStage(u32(sw_stage));
    }
    if (sel.worker) {
        // bbport: draw-preparation worker: look up only, with the worker's own Info copy.
        auto& worker = *sel.worker;
        std::shared_lock lk{programs_mutex};
        const auto found_program = program_cache.find(params.hash);
        if (found_program == program_cache.end() || !found_program->second->info_template) {
            worker.failed = true;
            lk.unlock();
            TranslateAhead(hw_stage, sw_stage, params, runtime_info, binding);
            return {};
        }
        const Program* program = found_program->second.get();
        auto [it_info, new_info] = worker.infos.try_emplace(program, *program->info_template);
        auto& info = it_info->second;
        info.pgm_base = params.Base();
        info.user_data = params.user_data;
        // The walk of resource tables and the fetch shader parse read guest memory through
        // pointers in the registers; ahead of the GPU thread that memory may already be
        // reused. A fault returns here (runtime_fault_recover) and the draw is left to the GPU
        // thread. A jump out of the specialization leaks its partial allocations (rare).
        sigjmp_buf recover;
        if (sigsetjmp(recover, 0)) {
            worker.failed = true;
            return {};
        }
        runtime_fault_recover = &recover;
        // N2.3: a mesh draw's flattened user data from the engine's draw state, without the walker
        // (BB_RENDER_BOUNDARY=flat); flat-check also fills it and compares (bbport_render_boundary).
        const bool from_state = BbRenderBoundary::WorkerFlat(program, info, hw_stage);
        if (!from_state) {
            info.RefreshFlatBuf();
            BbRenderBoundary::WorkerCheckFlat(program, info, hw_stage);
        }
        const auto fetch = Shader::Gcn::ParseFetchShader(info);
        const auto it = std::ranges::find_if(program->modules, [&](const Program::Module& m) {
            return m.spec.Matches(info, runtime_info, profile, binding, fetch);
        });
        runtime_fault_recover = nullptr;
        if (it == program->modules.end()) {
            worker.failed = true;
            lk.unlock();
            TranslateAhead(hw_stage, sw_stage, params, runtime_info, binding);
            return {};
        }
        info.AddBindings(binding);
        const size_t perm_idx = std::distance(program->modules.begin(), it);
        worker.stages.push_back(
            {program, params.hash, hw_stage, info.pgm_base, &info.flattened_ud_buf, from_state});
        return std::make_tuple(&info, it->module, it->spec.fetch_shader_data,
                               HashCombine(params.hash, perm_idx));
    }

    // Motion vertex shaders are never loaded from the cache (LoadShaderMeta): not written either.
    const bool cached = !(hw_stage == HwStage::Vertex && runtime_info.hw.vs.motion_vectors);
    auto it_pgm = program_cache.find(params.hash); // this thread is the only writer
    if (it_pgm == program_cache.end()) {
        auto new_program = std::make_unique<Program>(hw_stage, sw_stage, params);
        auto start = binding;
        const size_t perm_idx = NewPermutationIndex(params.hash, 0, cached);
        const auto compile_start = std::chrono::steady_clock::now();
        const auto module =
            CompileModule(new_program->info, runtime_info, params.code, perm_idx, binding, cached);
        new_program->info.UpdateSharpContiguous();
        auto spec = Shader::StageSpecialization(new_program->info, runtime_info, profile, start);
        if (ShaderLogOn()) {
            LogVariant(params.hash, hw_stage, perm_idx,
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_start)
                           .count(),
                       spec, nullptr);
        }
        const auto perm_hash = HashCombine(params.hash, perm_idx);

        if (cached) {
            RegisterShaderMeta(new_program->info, spec.fetch_shader_data, spec, perm_hash, perm_idx);
        }
        new_program->InsertPermut(module, std::move(spec), perm_idx);
        new_program->info_template = std::make_unique<Shader::Info>(new_program->info);
        Program* program = new_program.get();
        {
            std::unique_lock lk{programs_mutex};
            program_cache.emplace(params.hash, std::move(new_program));
        }
        sel.programs[static_cast<u32>(sw_stage)] = program;
        return std::make_tuple(&program->info, module,
                               program->modules[perm_idx].spec.fetch_shader_data, perm_hash);
    }

    auto& program = it_pgm.value();
    if (!program->info_template) {
        // Programs loaded by the pipeline cache warm-up get their template on first use.
        std::unique_lock lk{programs_mutex};
        program->info.UpdateSharpContiguous();
        program->info_template = std::make_unique<Shader::Info>(program->info);
    }
    auto& info = program->info;
    info.pgm_base = params.Base(); // Needs to be actualized for inline cbuffer address fixup
    info.user_data = params.user_data;
    // N2.3/N2.4: a draw or compute pass's flattened user data from the engine's state
    // (BB_RENDER_BOUNDARY=flat), or the walker, which teaches the boundary the program's slots.
    if (!BbRenderBoundary::GpuStageFlat(program.get(), info, hw_stage)) {
        info.RefreshFlatBuf();
        BbRenderBoundary::LearnGpuStage(program.get(), info, hw_stage);
    }
    auto fetch = Shader::Gcn::ParseFetchShader(info);

    size_t perm_idx = program->modules.size();
    u64 perm_hash{};

    VideoCore::Backend::ShaderHandle module{};

    // bbport: consecutive draws of a program almost always use the same permutation.
    // Skip re-testing last_used inside the fallback scan when it already failed.
    const size_t prev_used = program->last_used;
    auto it = program->modules.end();
    if (prev_used < program->modules.size() &&
        program->modules[prev_used].spec.Matches(info, runtime_info, profile, binding, fetch,
                                                 out_sharps)) {
        it = program->modules.begin() + prev_used;
    } else {
        for (size_t i = 0; i < program->modules.size(); ++i) {
            if (i == prev_used) {
                continue;
            }
            if (program->modules[i].spec.Matches(info, runtime_info, profile, binding, fetch,
                                                 out_sharps)) {
                it = program->modules.begin() + i;
                program->last_used = i;
                break;
            }
        }
    }
    if (it == program->modules.end()) {
        auto spec = Shader::StageSpecialization(info, runtime_info, profile, binding,
                                                std::move(fetch));
        perm_idx = NewPermutationIndex(params.hash, perm_idx, cached);
        perm_hash = HashCombine(params.hash, perm_idx);
        auto new_info = Shader::Info(hw_stage, sw_stage, params);
        const auto compile_start = std::chrono::steady_clock::now();
        module = CompileModule(new_info, runtime_info, params.code, perm_idx, binding, cached);
        if (ShaderLogOn()) {
            LogVariant(params.hash, hw_stage, perm_idx,
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_start)
                           .count(),
                       spec, program->modules.empty() ? nullptr : &program->modules.front().spec);
        }

        if (cached) {
            RegisterShaderMeta(info, spec.fetch_shader_data, spec, perm_hash, perm_idx);
        }
        std::unique_lock lk{programs_mutex};
        program->InsertPermut(module, std::move(spec), perm_idx);
    } else {
        info.AddBindings(binding);
        module = it->module;
        perm_idx = std::distance(program->modules.begin(), it);
        perm_hash = HashCombine(params.hash, perm_idx);
    }
    sel.programs[static_cast<u32>(sw_stage)] = program.get();
    return std::make_tuple(&program->info, module,
                           program->modules[perm_idx].spec.fetch_shader_data, perm_hash);
}

VideoCore::Backend::ShaderHandle PipelineCache::MakeShader(std::span<const u32> spirv,
                                                           std::string_view name) {
    const auto shader = device.CreateShader(spirv, name);
    ASSERT_MSG(shader.handle, "Failed to compile SPIR-V shader {}", name);
    return shader.handle;
}

void PipelineCache::ReleaseShader(VideoCore::Backend::ShaderHandle module) {
    device.DestroyShader(module);
}

vk::ShaderModule PipelineCache::NativeModule(VideoCore::Backend::ShaderHandle module) {
    return module ? vk::ShaderModule{reinterpret_cast<VkShaderModule>(
                        device.NativeHandle(module))}
                  : vk::ShaderModule{};
}

std::optional<VideoCore::Backend::ShaderHandle> PipelineCache::ReplaceShader(
    VideoCore::Backend::ShaderHandle module,
                                                             std::span<const u32> spv_code) {
    std::optional<VideoCore::Backend::ShaderHandle> new_module{};
    for (const auto& [_, program] : program_cache) {
        for (auto& m : program->modules) {
            if (m.module == module) {
                ReleaseShader(m.module);
                m.module = MakeShader(spv_code, {});
                new_module = m.module;
            }
        }
    }
    if (module_related_pipelines.contains(module)) {
        auto& pipeline_keys = module_related_pipelines[module];
        for (auto& key : pipeline_keys) {
            if (std::holds_alternative<GraphicsPipelineKey>(key)) {
                auto& graphics_key = std::get<GraphicsPipelineKey>(key);
                graphics_pipelines.erase(graphics_key);
                direct_pipeline_cache = {};
            } else if (std::holds_alternative<ComputePipelineKey>(key)) {
                auto& compute_key = std::get<ComputePipelineKey>(key);
                compute_pipelines.erase(compute_key);
            }
        }
    }
    return new_module;
}

std::string PipelineCache::GetShaderName(Shader::HwStage stage, u64 hash,
                                         std::optional<size_t> perm) {
    if (perm) {
        return fmt::format("{}_{:#018x}_{}", stage, hash, *perm);
    }
    return fmt::format("{}_{:#018x}", stage, hash);
}

void PipelineCache::DumpShader(std::span<const u32> code, u64 hash, Shader::HwStage stage,
                               size_t perm_idx, std::string_view ext) {
    if (!EmulatorSettings.IsDumpShaders()) {
        return;
    }

    using namespace Common::FS;
    const auto dump_dir = GetUserPath(PathType::ShaderDir) / "dumps";
    if (!std::filesystem::exists(dump_dir)) {
        std::filesystem::create_directories(dump_dir);
    }
    const auto filename = fmt::format("{}.{}", GetShaderName(stage, hash, perm_idx), ext);
    const auto file = IOFile{dump_dir / filename, FileAccessMode::Create};
    file.WriteSpan(code);
}

std::optional<std::vector<u32>> PipelineCache::GetShaderPatch(u64 hash, Shader::HwStage stage,
                                                              size_t perm_idx,
                                                              std::string_view ext) {

    using namespace Common::FS;
    const auto patch_dir = GetUserPath(PathType::ShaderDir) / "patch";
    if (!std::filesystem::exists(patch_dir)) {
        std::filesystem::create_directories(patch_dir);
    }
    const auto filename = fmt::format("{}.{}", GetShaderName(stage, hash, perm_idx), ext);
    const auto filepath = patch_dir / filename;
    if (!std::filesystem::exists(filepath)) {
        return {};
    }
    const auto file = IOFile{patch_dir / filename, FileAccessMode::Read};
    std::vector<u32> code(file.GetSize() / sizeof(u32));
    file.Read(code);
    return code;
}
} // namespace Vulkan
