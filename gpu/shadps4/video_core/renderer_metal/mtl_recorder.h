// SPDX-License-Identifier: GPL-2.0-or-later
// The render adapter's Metal command stream (docs/RENDER_ADAPTER.md, M2 step 2), while the Vulkan
// scheduler still carries the stream: with the Metal frame (BB_METAL_FRAME=1) every command
// buffer is encoded in Metal (mtl_vk_layer.mm), and this recorder encodes its commands there
// directly instead of as Vulkan calls the layer translates. Commands it does not cover yet go
// the Vulkan recorder's way.

#pragma once

#include <memory>
#ifdef __OBJC__
#include <vector>
#import <Metal/Metal.h>
#endif

#include "video_core/renderer_vulkan/vk_command_recorder.h"
#include "video_core/renderer_vulkan/vk_stream_encoder.h"

#ifdef __OBJC__
namespace MetalFrame {
struct Owned;

/// A contiguous batch of precomputed tessellation scratch slices (one per chunk of instances).
struct HoistedTessSlice {
    id<MTLBuffer> scratch;
    u64 control_offset{}, patch_offset{}, factor_offset{};
    u64 plan_stride{};
    u32 patches{}, output_control_points{};
    u32 first_instance{}, instance_count{};
};

enum class HoistResult : u8 {
    Hoisted,
    Skipped,
    Fallback,
};

/// Encodes VS+TCS compute kernels for a tessellated draw before the render pass encoder opens.
HoistResult EncodeTessForHoist(Owned& o, u32 count, u32 instance_count, u32 first,
                               s32 vertex_offset, u32 first_instance, bool indexed, u32 first_index,
                               std::vector<HoistedTessSlice>& out_slices);

/// Emits `drawPatches:` in the open render encoder for hoisted tessellation slice(s).
void EmitHoistedTessSlices(Owned& o, const std::vector<HoistedTessSlice>& slices);

/// Flushes any deferred render pass holding hoisted tessellation draws (defined in mtl_recorder.mm).
void FlushHoistedPass(Owned& o);

/// Drops any deferred-pass state keyed by `Owned*` before `o` is deleted (defined in mtl_recorder.mm).
void ReleaseOwnedDefer(Owned& o);

/// Records that the current render pass shape contains tessellated draws so future passes
/// with this shape defer and hoist their tessellation kernels automatically.
void NoteTessPassShape(const Owned& o);
} // namespace MetalFrame
#endif

namespace Metal {

/// The recorder the device uses with the Metal frame.
[[nodiscard]] std::unique_ptr<Vulkan::CommandRecorder> MakeFrameRecorder(
    Vulkan::Scheduler& scheduler, Vulkan::DescriptorHeap& descriptor_heap, vk::Device device);

/// The Vulkan runtime's transfers encoded by the Metal frame.
[[nodiscard]] const Vulkan::StreamEncoder& FrameStreamEncoder();

/// Runs `fn(ctx)` inside an `@autoreleasepool` so the recording thread drains autoreleased
/// Objective-C objects once per chunk instead of per command.
void WithAutoreleasePool(void (*fn)(void*), void* ctx);

} // namespace Metal
