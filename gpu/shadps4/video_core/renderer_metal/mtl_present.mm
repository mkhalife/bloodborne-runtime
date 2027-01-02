// SPDX-License-Identifier: GPL-2.0-or-later
// The render adapter's Metal presents (mtl_present.h). ARC.

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "platform.h"
#include "video_core/renderer_metal/mtl_frame.h"
#include "video_core/renderer_metal/mtl_present.h"
#include "video_core/renderer_metal/mtl_vk_layer.h"

namespace BbMetalResidency {
void Flush();
}

namespace MetalPresent {

void Configure(void* layer_ptr, const LayerConfig& config) {
    CAMetalLayer* layer = (__bridge CAMetalLayer*)layer_ptr;
    layer.device = (__bridge id<MTLDevice>)MetalLayer::MtlDevice();
    // Presents copy into the drawable (a blit), so its texture is not framebuffer-only.
    layer.framebufferOnly = NO;
    layer.maximumDrawableCount = std::clamp<NSUInteger>(config.max_drawables, 2, 3);
#if !TARGET_OS_IPHONE // iOS always syncs to the display
    layer.displaySyncEnabled = config.display_sync;
#endif
    layer.opaque = YES;
    CGColorSpaceRef space = CGColorSpaceCreateWithName(
        config.hdr ? kCGColorSpaceITUR_2100_PQ : kCGColorSpaceSRGB);
    layer.colorspace = space;
    CGColorSpaceRelease(space);
    layer.pixelFormat = config.hdr ? MTLPixelFormatRGB10A2Unorm : MTLPixelFormatBGRA8Unorm;
    layer.wantsExtendedDynamicRangeContent = config.hdr;
}

std::pair<u32, u32> FitDrawableSize(void* layer_ptr) {
    CAMetalLayer* layer = (__bridge CAMetalLayer*)layer_ptr;
    const CGSize bounds = layer.bounds.size;
    const CGFloat scale = layer.contentsScale;
    const u32 width = u32(std::max<CGFloat>(0, bounds.width * scale));
    const u32 height = u32(std::max<CGFloat>(0, bounds.height * scale));
    if (width && height) {
        layer.drawableSize = CGSizeMake(width, height);
    }
    return {width, height};
}

bool DisplaySupportsHdr(void* layer_ptr) {
    (void)layer_ptr;
    // Every display macOS drives can take extended-range content; whether it shows more than SDR
    // is the display's (as MoltenVK reports the HDR10 surface format on any Mac).
    return true;
}

namespace {

/// The present pass: a full-screen triangle sampling the frame (linear, as the Vulkan
/// presenter's blit filtered), drawn into the letterbox rectangle (the viewport).
constexpr const char* PresentSource = R"(
#include <metal_stdlib>
using namespace metal;
struct Out {
    float4 position [[position]];
    float2 uv;
};
vertex Out present_vertex(uint id [[vertex_id]]) {
    const float2 uv = float2((id << 1) & 2, id & 2);
    Out out;
    out.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    out.uv = uv;
    return out;
}
fragment float4 present_fragment(Out in [[stage_in]], texture2d<float> frame [[texture(0)]],
                                 sampler linear [[sampler(0)]]) {
    return frame.sample(linear, in.uv);
}
)";

constexpr const char* StrobeSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void strobe_grid(texture2d<float> frame [[texture(0)]],
                        device float4* out [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint w = frame.get_width();
    const uint h = frame.get_height();
    if (gid.x >= 8u || gid.y >= 8u || w == 0u || h == 0u) {
        return;
    }
    const uint x0 = (gid.x * w) / 8u;
    const uint x1 = ((gid.x + 1u) * w) / 8u;
    const uint y0 = (gid.y * h) / 8u;
    const uint y1 = ((gid.y + 1u) * h) / 8u;
    const uint tw = max(1u, x1 - x0);
    const uint th = max(1u, y1 - y0);
    float sum_luma = 0.0f;
    float max_luma = 0.0f;
    uint good = 0u;
    float bad = 0.0f;
    for (uint sy = 0u; sy < 4u; ++sy) {
        const uint py = min(h - 1u, y0 + ((sy * 2u + 1u) * th) / 8u);
        for (uint sx = 0u; sx < 4u; ++sx) {
            const uint px = min(w - 1u, x0 + ((sx * 2u + 1u) * tw) / 8u);
            const float4 c = frame.read(uint2(px, py));
            const float luma = dot(c.rgb, float3(0.2126f, 0.7152f, 0.0722f));
            const uint bits = as_type<uint>(luma);
            const bool non_finite = (bits & 0x7f800000u) == 0x7f800000u;
            if (non_finite || luma < -0.1f || luma > 10.0f) {
                bad += 1.0f;
            } else {
                sum_luma += luma;
                max_luma = max(max_luma, luma);
                ++good;
            }
        }
    }
    const float mean_luma = good > 0u ? (sum_luma / float(good)) : 0.0f;
    out[gid.y * 8u + gid.x] = float4(mean_luma, max_luma, bad, 0.0f);
}
)";

bool StrobeDetectEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("BB_STROBE_DETECT");
        const bool on = env && env[0] == '1' && env[1] == '\0';
        if (on) {
            std::printf("Strobe detect: enabled (8x8 tile luma + NaN/Inf compute pass)\n");
        }
        return on;
    }();
    return enabled;
}

const char* StrobeDumpDir() {
    static const std::string dir = []() -> std::string {
        if (!StrobeDetectEnabled()) {
            return {};
        }
        const char* env = std::getenv("BB_STROBE_DUMP_DIR");
        if (env && env[0] != '\0') {
            std::printf("Strobe detect: dump dir=%s\n", env);
            return env;
        }
        return {};
    }();
    return dir.empty() ? nullptr : dir.c_str();
}

struct StrobeTracker {
    std::mutex mutex;
    bool has1 = false;
    bool has2 = false;
    float prev1_mean = 0.0f;
    float prev2_mean = 0.0f;
    std::array<float, 64> prev1_tile{};
    std::array<float, 64> prev2_tile{};
    u64 frames = 0;
    u64 whole_hits = 0;
    u64 tile_hits = 0;
    u64 bad_hits = 0;
    u64 logs = 0;
    float max_frame_d = 0.0f;
    float max_tile_d = 0.0f;
    std::atomic<int> strobe_dump_remaining{0};
    std::atomic<int> strobe_dump_events{0};
    std::atomic<u64> strobe_dump_seq{0};
};

struct Passes {
    id<MTLLibrary> library;
    id<MTLSamplerState> sampler;
    id<MTLComputePipelineState> strobe_pipeline;
    StrobeTracker strobe;
    std::mutex mutex;
    std::unordered_map<NSUInteger, id<MTLRenderPipelineState>> pipelines; ///< by pixel format
};

Passes& GetPasses(id<MTLDevice> device) {
    static Passes* passes = [&] {
        auto* p = new Passes; // lives with the process, as the device
        NSError* error = nil;
        p->library = [device newLibraryWithSource:@(PresentSource) options:nil error:&error];
        if (!p->library) {
            std::printf("Metal present: the present shader did not compile: %s\n",
                        error.localizedDescription.UTF8String);
        }
        if (StrobeDetectEnabled()) {
            MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__IPHONE_18_0) || defined(__MAC_15_0)
            if (@available(iOS 18.0, macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
#else
            opts.fastMathEnabled = NO;
#endif
            NSError* s_err = nil;
            id<MTLLibrary> s_lib = [device newLibraryWithSource:@(StrobeSource)
                                                        options:opts
                                                          error:&s_err];
            id<MTLFunction> fn = s_lib ? [s_lib newFunctionWithName:@"strobe_grid"] : nil;
            if (fn) {
                NSError* c_err = nil;
                p->strobe_pipeline = [device newComputePipelineStateWithFunction:fn error:&c_err];
                if (!p->strobe_pipeline) {
                    std::printf("Strobe detect: compute pipeline failed: %s\n",
                                c_err.localizedDescription.UTF8String);
                }
            } else {
                std::printf("Strobe detect: shader compile failed: %s\n",
                            s_err ? s_err.localizedDescription.UTF8String : "missing function");
            }
        }
        MTLSamplerDescriptor* sampler = [MTLSamplerDescriptor new];
        sampler.minFilter = MTLSamplerMinMagFilterLinear;
        sampler.magFilter = MTLSamplerMinMagFilterLinear;
        sampler.sAddressMode = MTLSamplerAddressModeClampToEdge;
        sampler.tAddressMode = MTLSamplerAddressModeClampToEdge;
        p->sampler = [device newSamplerStateWithDescriptor:sampler];
        return p;
    }();
    return *passes;
}

id<MTLRenderPipelineState> Pipeline(Passes& passes, id<MTLDevice> device, MTLPixelFormat format) {
    std::scoped_lock lock{passes.mutex};
    if (auto it = passes.pipelines.find(format); it != passes.pipelines.end()) {
        return it->second;
    }
    MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [passes.library newFunctionWithName:@"present_vertex"];
    desc.fragmentFunction = [passes.library newFunctionWithName:@"present_fragment"];
    desc.colorAttachments[0].pixelFormat = format;
    NSError* error = nil;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:desc
                                                                                 error:&error];
    if (!pipeline) {
        std::printf("Metal present: no present pipeline: %s\n",
                    error.localizedDescription.UTF8String);
    }
    passes.pipelines.emplace(format, pipeline);
    return pipeline;
}

#if TARGET_OS_IPHONE
double IosPresentMinDuration() {
    static const double min_duration = [] {
        const char* enabled = std::getenv("BB_PROMOTION_PACING");
        if (enabled && enabled[0] == '0') {
            std::printf("Metal present: ProMotion pacing disabled\n");
            return 0.0;
        }
        if (const char* override_ms = std::getenv("BB_PRESENT_MIN_MS"); override_ms && *override_ms) {
            char* end = nullptr;
            const double raw_ms = std::strtod(override_ms, &end);
            if (end == override_ms || *end != '\0' || !std::isfinite(raw_ms) || raw_ms < 0.0) {
                std::printf("Metal present: ignoring invalid BB_PRESENT_MIN_MS='%s'\n",
                            override_ms);
            } else if (raw_ms == 0.0) {
                std::printf("Metal present: ProMotion pacing disabled (override)\n");
                return 0.0;
            } else {
                const double ms = std::min(raw_ms, 100.0);
                if (raw_ms > 100.0) {
                    std::printf("Metal present: clamping BB_PRESENT_MIN_MS=%.1f ms to 100.0 ms\n",
                                raw_ms);
                } else if (ms > 15.0) {
                    std::printf(
                        "Metal present: warning: BB_PRESENT_MIN_MS=%.1f ms exceeds 15.0 ms "
                        "(may stall nextDrawable)\n",
                        ms);
                }
                std::printf("Metal present: ProMotion pacing min_duration=%.1f ms (override)\n", ms);
                return ms / 1000.0;
            }
        }
        const char* fps_env = std::getenv("BB_FPS");
        const char* fps_lim = std::getenv("BB_FPS_LIMIT");
        const int mode_fps = (!fps_env || !*fps_env || !std::strcmp(fps_env, "uncap"))
                                 ? 480
                                 : std::atoi(fps_env);
        const int lim_fps = (fps_lim && *fps_lim) ? std::atoi(fps_lim) : 0;
        const int target_fps = (lim_fps > 0 && lim_fps < mode_fps) ? lim_fps : mode_fps;
        if (target_fps > 0 && target_fps <= 60) {
            // Cap afterMinimumDuration at <= 15.0 ms (60 Hz ProMotion ceiling): 30.0 ms stalled
            // nextDrawable for 29.7 ms every frame on iOS and starved the swapchain.
            // Expected values: 30 FPS -> 15.0 ms (clamped), 40 FPS -> 12.5 ms, 60 FPS -> 8.3 ms.
            const double dur = std::min((1.0 / double(target_fps)) * 0.50, 0.015);
            std::printf("Metal present: ProMotion pacing min_duration=%.1f ms (target_fps=%d)\n",
                        dur * 1000.0, target_fps);
            return dur;
        }
        std::printf("Metal present: ProMotion pacing off (target_fps=%d)\n", target_fps);
        return 0.0;
    }();
    return min_duration;
}
#endif

} // namespace

bool Present(void* layer_ptr, PresentInfo info) {
    @autoreleasepool {
        CAMetalLayer* layer = (__bridge CAMetalLayer*)layer_ptr;
        id<MTLDevice> device = layer.device;
        const auto next_t0 = std::chrono::steady_clock::now();
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        const double next_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - next_t0)
                .count();
        if (!drawable || next_ms >= 20.0) {
            std::printf("Metal present: nextDrawable took %.1f ms (nil=%d)\n", next_ms,
                        drawable ? 0 : 1);
        }
        id<MTLTexture> frame = MetalFrame::ImageTexture(static_cast<VkImage>(info.frame));
        auto& passes = GetPasses(device);
        id<MTLRenderPipelineState> pipeline =
            drawable ? Pipeline(passes, device, drawable.texture.pixelFormat) : nil;
        if (!drawable || !frame || !pipeline) {
            if (info.done) {
                info.done();
            }
            return false;
        }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)MetalLayer::MtlQueue();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        cmd.label = @"bbport Metal present";
        id<MTLTexture> target = drawable.texture;

        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear; // the letterbox in black
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder = [cmd renderCommandEncoderWithDescriptor:pass];
        encoder.label = @"bbport present";
        if (info.fit.width && info.fit.height) {
            [encoder setRenderPipelineState:pipeline];
            [encoder setViewport:(MTLViewport){double(info.fit.x), double(info.fit.y),
                                               double(info.fit.width), double(info.fit.height),
                                               0.0, 1.0}];
            [encoder setFragmentTexture:frame atIndex:0];
            [encoder setFragmentSamplerState:passes.sampler atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [encoder endEncoding];
        id<MTLBuffer> strobe_buf = nil;
        if (StrobeDetectEnabled() && passes.strobe_pipeline) {
            strobe_buf = [device newBufferWithLength:64 * sizeof(float) * 4
                                             options:MTLResourceStorageModeShared];
            if (strobe_buf) {
                id<MTLComputeCommandEncoder> comp = [cmd computeCommandEncoder];
                comp.label = @"bbport strobe detect";
                [comp setComputePipelineState:passes.strobe_pipeline];
                [comp setTexture:frame atIndex:0];
                [comp setBuffer:strobe_buf offset:0 atIndex:0];
                [comp dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [comp endEncoding];
            }
        }
        if (info.overlay) {
            info.overlay((__bridge void*)cmd, (__bridge void*)target, u32(target.width),
                         u32(target.height));
        }

        id<MTLBuffer> dump;
        if (info.dump_path.empty() && StrobeDumpDir() != nullptr &&
            (target.pixelFormat == MTLPixelFormatBGRA8Unorm ||
             target.pixelFormat == MTLPixelFormatRGBA8Unorm)) {
            int rem = passes.strobe.strobe_dump_remaining.load(std::memory_order_relaxed);
            while (rem > 0) {
                if (passes.strobe.strobe_dump_remaining.compare_exchange_weak(
                        rem, rem - 1, std::memory_order_relaxed)) {
                    const u64 seq =
                        passes.strobe.strobe_dump_seq.fetch_add(1, std::memory_order_relaxed);
                    char buf[1024];
                    const int n =
                        std::snprintf(buf, sizeof(buf), "%s/strobe_f%04llu_%lux%lu_bgra.raw",
                                      StrobeDumpDir(), static_cast<unsigned long long>(seq),
                                      static_cast<unsigned long>(target.width),
                                      static_cast<unsigned long>(target.height));
                    if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                        info.dump_path = buf;
                    }
                    break;
                }
            }
        }
        if (!info.dump_path.empty()) {
            const NSUInteger w = target.width, h = target.height;
            dump = [device newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromTexture:target
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(w, h, 1)
                            toBuffer:dump
                   destinationOffset:0
              destinationBytesPerRow:w * 4
            destinationBytesPerImage:w * h * 4];
            [blit endEncoding];
        }
#if TARGET_OS_IPHONE
        if (const double min_duration = IosPresentMinDuration(); min_duration > 0.0) {
            [cmd presentDrawable:drawable afterMinimumDuration:min_duration];
        } else {
            [cmd presentDrawable:drawable];
        }
#else
        [cmd presentDrawable:drawable];
#endif
        __block std::function<void()> on_done = std::move(info.done);
        __block std::string path = std::move(info.dump_path);
        Passes* passes_ptr = &passes;
        [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
          if (strobe_buf) {
              const float* data = static_cast<const float*>(strobe_buf.contents);
              std::array<float, 64> cur_tile{};
              float cur_sum = 0.0f;
              float bad_total = 0.0f;
              for (u32 i = 0; i < 64u; ++i) {
                  cur_tile[i] = data[i * 4u + 0u];
                  cur_sum += cur_tile[i];
                  bad_total += data[i * 4u + 2u];
              }
              const float cur_mean = cur_sum / 64.0f;
              std::scoped_lock lock{passes_ptr->strobe.mutex};
              auto& st = passes_ptr->strobe;
              const u64 fnum = ++st.frames;
              bool hit_whole = false;
              bool hit_tile = false;
              const bool hit_bad = bad_total > 0.0f;
              u32 tiles_hit = 0;
              u32 tiles_hit_hi = 0;
              u32 max_tile_idx = 0;
              float max_td = 0.0f;
              float frame_d = 0.0f;
              if (st.has1 && st.has2) {
                  const float d1 = st.prev1_mean - st.prev2_mean;
                  const float d2 = cur_mean - st.prev1_mean;
                  frame_d = std::min(std::fabs(d1), std::fabs(d2));
                  if (d1 * d2 < 0.0f && std::fabs(d1) >= 0.08f && std::fabs(d2) >= 0.06f) {
                      hit_whole = true;
                  }
                  for (u32 i = 0; i < 64u; ++i) {
                      const float td1 = st.prev1_tile[i] - st.prev2_tile[i];
                      const float td2 = cur_tile[i] - st.prev1_tile[i];
                      if (td1 * td2 < 0.0f) {
                          const float mag = std::min(std::fabs(td1), std::fabs(td2));
                          if (mag > max_td) {
                              max_td = mag;
                              max_tile_idx = i;
                          }
                          if (std::fabs(td1) >= 0.25f && std::fabs(td2) >= 0.20f) {
                              ++tiles_hit_hi;
                          }
                          if (std::fabs(td1) >= 0.18f && std::fabs(td2) >= 0.14f) {
                              ++tiles_hit;
                          }
                      }
                  }
                  if (tiles_hit_hi >= 1u || tiles_hit >= 3u) {
                      hit_tile = true;
                  }
                  if (frame_d > st.max_frame_d) st.max_frame_d = frame_d;
                  if (max_td > st.max_tile_d) st.max_tile_d = max_td;
              }
              if (hit_whole) ++st.whole_hits;
              if (hit_tile) ++st.tile_hits;
              if (hit_bad) ++st.bad_hits;
              if ((hit_whole || hit_tile || hit_bad) && StrobeDumpDir() != nullptr &&
                  st.strobe_dump_events.load(std::memory_order_relaxed) < 2 &&
                  st.strobe_dump_events.fetch_add(1, std::memory_order_relaxed) < 2) {
                  st.strobe_dump_remaining.fetch_add(4, std::memory_order_relaxed);
              }
              if ((hit_whole || hit_tile || hit_bad) && st.logs < 40u) {
                  ++st.logs;
                  const char* kind = hit_bad ? (hit_whole || hit_tile ? "bad+strobe" : "bad")
                                             : (hit_whole && hit_tile ? "whole+tile"
                                                                      : (hit_whole ? "whole" : "tile"));
                  std::printf(
                      "Strobe detect: frame=%llu kind=%s mean=%.3f->%.3f->%.3f "
                      "max_tile=%u(%.3f->%.3f->%.3f) tiles_hit=%u bad=%.0f\n",
                      static_cast<unsigned long long>(fnum), kind, st.prev2_mean, st.prev1_mean,
                      cur_mean, max_tile_idx, st.prev2_tile[max_tile_idx],
                      st.prev1_tile[max_tile_idx], cur_tile[max_tile_idx], tiles_hit, bad_total);
              }
              if (fnum % 120u == 0u) {
                  std::printf(
                      "Strobe summary: frames=%llu whole=%llu tile=%llu bad=%llu "
                      "max_frame_d=%.3f max_tile_d=%.3f\n",
                      static_cast<unsigned long long>(fnum),
                      static_cast<unsigned long long>(st.whole_hits),
                      static_cast<unsigned long long>(st.tile_hits),
                      static_cast<unsigned long long>(st.bad_hits),
                      st.max_frame_d, st.max_tile_d);
              }
              st.prev2_mean = st.prev1_mean;
              st.prev1_mean = cur_mean;
              st.prev2_tile = st.prev1_tile;
              st.prev1_tile = cur_tile;
              st.has2 = st.has1;
              st.has1 = true;
          }
          if (dump) {
              if (FILE* f = std::fopen(path.c_str(), "wb")) {
                  std::fwrite(dump.contents, 1, dump.length, f);
                  std::fclose(f);
              }
          }
          if (on_done) {
              on_done();
          }
        }];
        if (bb_app_is_backgrounded()) {
            bb_app_wait_foreground();
        }
        BbMetalResidency::Flush();
        MetalFrame::FlushResidency(cmd);
        [cmd commit];
        return true;
    }
}

} // namespace MetalPresent
