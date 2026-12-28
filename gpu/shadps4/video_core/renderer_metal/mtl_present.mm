// SPDX-License-Identifier: GPL-2.0-or-later
// The render adapter's Metal presents (mtl_present.h). ARC.

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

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

struct Passes {
    id<MTLLibrary> library;
    id<MTLSamplerState> sampler;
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
        if (info.overlay) {
            info.overlay((__bridge void*)cmd, (__bridge void*)target, u32(target.width),
                         u32(target.height));
        }

        id<MTLBuffer> dump;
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
        [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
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
        BbMetalResidency::Flush();
        [cmd commit];
        return true;
    }
}

} // namespace MetalPresent
