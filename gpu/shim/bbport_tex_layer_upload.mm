// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: direct Metal upload helper for Layer 1 Phase 2 (BB_TEX_LAYER=native).
#ifdef __APPLE__
#import <Metal/Metal.h>

#include "bbport_tex_layer.h"
#include "bbport_tex_layer_core.h"
#include "video_core/renderer_metal/mtl_resources.h"
#include "video_core/renderer_metal/mtl_vk_layer.h"
#include "video_core/renderer_metal/vk_to_mtl.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

// Provided by runtime/src/platform.{h,c}; always returns 0 on macOS.
extern "C" int bb_app_is_backgrounded(void);

namespace BbMetalResidency {
void Flush();
}
namespace MetalFrame {
void FlushResidency(id<MTLCommandBuffer> cmd = nil);
}

namespace BbTexLayer {

namespace {

struct CopyOp {
    std::size_t staging_offset = 0;
    std::size_t bytes_per_row = 0;
    std::size_t bytes_per_image = 0;
    NSUInteger mip = 0;
    NSUInteger layer = 0;
    NSUInteger width = 0;
    NSUInteger height = 0;
};

struct PendingUpload {
    id<MTLBuffer> staging = nil;
    id<MTLTexture> mtl_tex = nil;
    std::vector<CopyOp> ops;
    std::size_t staging_bytes = 0;
};

BbTexLayerCore::PendingRetryQueue<std::shared_ptr<PendingUpload>> g_pending_retries;
std::atomic<u32> g_err_logs{0};
std::atomic<u32> g_retry_ok_logs{0};

constexpr u32 MaxErrorLogs = 16;
constexpr u32 MaxRetryOkLogs = 8;

bool IsNotPermittedError(NSError* error) {
    return error && [error.domain isEqualToString:MTLCommandBufferErrorDomain] &&
           error.code == MTLCommandBufferErrorNotPermitted;
}

bool SubmitUpload(id<MTLCommandQueue> queue, std::shared_ptr<PendingUpload> payload, u32 attempt,
                  bool is_retry) {
    if (!queue || !payload || !payload->staging || !payload->mtl_tex) {
        if (is_retry) {
            g_pending_retries.NoteRetryPermanentFailure();
        }
        return false;
    }
    if (bb_app_is_backgrounded()) {
        if (is_retry) {
            const u32 prev_attempt = attempt > 0 ? (attempt - 1u) : 0u;
            const std::size_t staging_bytes = payload->staging_bytes;
            g_pending_retries.Enqueue(std::move(payload), staging_bytes, prev_attempt, true);
        }
        return false;
    }
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    if (!cmd) {
        if (is_retry) {
            g_pending_retries.NoteRetryPermanentFailure();
        }
        return false;
    }
    cmd.label = is_retry ? @"bbport tex layer upload (retry)" : @"bbport tex layer upload";
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) {
        if (is_retry) {
            g_pending_retries.NoteRetryPermanentFailure();
        }
        return false;
    }
    for (const CopyOp& op : payload->ops) {
        [blit copyFromBuffer:payload->staging
                   sourceOffset:op.staging_offset
              sourceBytesPerRow:op.bytes_per_row
            sourceBytesPerImage:op.bytes_per_image
                     sourceSize:MTLSizeMake(op.width, op.height, 1)
                      toTexture:payload->mtl_tex
               destinationSlice:op.layer
               destinationLevel:op.mip
              destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    [blit endEncoding];
    const std::size_t staging_bytes = payload->staging_bytes;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        if (cb.status == MTLCommandBufferStatusCompleted) {
            if (is_retry) {
                g_pending_retries.NoteRetrySucceeded();
                if (g_retry_ok_logs.fetch_add(1, std::memory_order_relaxed) < MaxRetryOkLogs) {
                    std::fprintf(stderr,
                                 "Tex layer: native upload retry succeeded (attempt=%u, bytes=%zu)\n",
                                 attempt, staging_bytes);
                }
            }
            return;
        }
        const bool is_error = (cb.status == MTLCommandBufferStatusError);
        const bool not_permitted = is_error && IsNotPermittedError(cb.error);
        const auto decision =
            BbTexLayerCore::ClassifyUploadOutcome(false, not_permitted, attempt);
        if (decision == BbTexLayerCore::RetryDecision::Retry) {
            const auto res =
                g_pending_retries.Enqueue(payload, staging_bytes, attempt, is_retry);
            if (g_err_logs.fetch_add(1, std::memory_order_relaxed) < MaxErrorLogs) {
                std::fprintf(stderr,
                             "Tex layer: native upload deferred (NotPermitted, accepted=%d "
                             "evicted=%zu attempt=%u bytes=%zu)\n",
                             int(res.accepted), res.evicted, attempt, staging_bytes);
            }
            if (res.accepted && !bb_app_is_backgrounded()) {
                // Late NotPermitted completion after foreground resume: schedule a retry drain.
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 200 * NSEC_PER_MSEC),
                               dispatch_get_main_queue(), ^{
                                   RetryPendingUploads();
                               });
            }
            return;
        }
        if (is_retry) {
            g_pending_retries.NoteRetryPermanentFailure();
        }
        if (g_err_logs.fetch_add(1, std::memory_order_relaxed) < MaxErrorLogs) {
            const char* msg =
                cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            const char* dom = cb.error && cb.error.domain ? cb.error.domain.UTF8String : "none";
            const long code = cb.error ? long(cb.error.code) : -1L;
            std::fprintf(stderr,
                         "Tex layer: native upload command buffer failed permanently "
                         "(status=%lu retry=%d attempt=%u domain=%s code=%ld): %s\n",
                         (unsigned long)cb.status, int(is_retry), attempt, dom ? dom : "none", code,
                         msg ? msg : "unknown");
        }
    }];
    if (bb_app_is_backgrounded()) {
        if (is_retry) {
            const u32 prev_attempt = attempt > 0 ? (attempt - 1u) : 0u;
            const std::size_t staging_bytes = payload->staging_bytes;
            g_pending_retries.Enqueue(std::move(payload), staging_bytes, prev_attempt, true);
        }
        return false;
    }
    BbMetalResidency::Flush();
    MetalFrame::FlushResidency(cmd);
    [cmd commit];
    return true;
}

constexpr std::size_t AlignUp16(std::size_t v) noexcept {
    return (v + 15u) & ~std::size_t(15u);
}

void CopyLinearRows(std::uint8_t* dst, std::size_t dst_row_bytes, const std::uint8_t* src,
                    std::size_t src_row_pitch, std::size_t copy_row_bytes, u32 h_elems) {
    if (src_row_pitch == copy_row_bytes && dst_row_bytes == copy_row_bytes) {
        std::memcpy(dst, src, copy_row_bytes * h_elems);
        return;
    }
    for (u32 y = 0; y < h_elems; ++y) {
        std::memcpy(dst + std::size_t(y) * dst_row_bytes, src + std::size_t(y) * src_row_pitch,
                    copy_row_bytes);
    }
}

} // namespace

NativeUploadResult UploadNativeMetalTexture(const NativeUploadSpec& spec) {
    @autoreleasepool {
        if (!MetalResources::Enabled() || !MetalLayer::FrameEnabled()) {
            return {};
        }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)MetalLayer::MtlQueue();
        if (!queue) {
            return {};
        }
        id<MTLDevice> device = queue.device;
        if (!device) {
            return {};
        }
        if (spec.width == 0 || spec.height == 0 || spec.mip_count == 0 || spec.layer_count == 0 ||
            spec.bpe == 0 || spec.mip_count > 16) {
            return {};
        }

        const auto vk_format = static_cast<vk::Format>(spec.vk_format);
        const u32 mtl_fmt = Metal::VkToMtl::PixelFormat(vk_format);
        if (mtl_fmt == 0 || !Metal::VkToMtl::IsExactPixelFormat(vk_format) ||
            !(Metal::VkToMtl::FormatSwizzle(vk_format) == Metal::VkToMtl::IdentitySwizzle) ||
            Metal::VkToMtl::IsDepthPixelFormat(mtl_fmt)) {
            return {};
        }

        std::vector<CopyOp> ops;
        ops.reserve(std::size_t(spec.mip_count) * spec.layer_count);
        std::size_t total_staging = 0;
        const std::size_t bw = spec.is_block ? 4u : 1u;
        const std::size_t bh = spec.is_block ? 4u : 1u;
        for (u32 mip = 0; mip < spec.mip_count; ++mip) {
            const u32 mw = std::max(spec.width >> mip, 1u);
            const u32 mh = std::max(spec.height >> mip, 1u);
            const std::size_t w_elems = (mw + bw - 1u) / bw;
            const std::size_t h_elems = (mh + bh - 1u) / bh;
            const std::size_t bpr = w_elems * spec.bpe;
            const std::size_t bpi = bpr * h_elems;
            if (bpr == 0 || bpi == 0) {
                return {};
            }
            for (u32 layer = 0; layer < spec.layer_count; ++layer) {
                const std::size_t off = AlignUp16(total_staging);
                if (bpi > SIZE_MAX - off) {
                    return {};
                }
                ops.push_back(CopyOp{
                    .staging_offset = off,
                    .bytes_per_row = bpr,
                    .bytes_per_image = bpi,
                    .mip = mip,
                    .layer = layer,
                    .width = mw,
                    .height = mh,
                });
                total_staging = off + bpi;
            }
        }
        if (total_staging == 0 || total_staging > (128u << 20)) {
            return {};
        }

        id<MTLBuffer> staging = [device newBufferWithLength:total_staging
                                                    options:MTLResourceStorageModeShared];
        if (!staging || !staging.contents) {
            return {};
        }
        auto* dst_base = static_cast<std::uint8_t*>(staging.contents);

        std::size_t op_idx = 0;
        for (u32 mip = 0; mip < spec.mip_count; ++mip) {
            const u32 mw = std::max(spec.width >> mip, 1u);
            const u32 mh = std::max(spec.height >> mip, 1u);
            const u32 w_elems = u32((mw + bw - 1u) / bw);
            const u32 h_elems = u32((mh + bh - 1u) / bh);
            const std::size_t copy_row_bytes = std::size_t(w_elems) * spec.bpe;
            const auto& ml = spec.mips[mip];
            const std::size_t src_slice_bytes =
                spec.layer_count ? (ml.size / spec.layer_count) : 0;
            const u32 pitch_elems = spec.is_block ? (ml.pitch / 4u) : ml.pitch;

            for (u32 layer = 0; layer < spec.layer_count; ++layer) {
                const CopyOp& op = ops[op_idx++];
                std::uint8_t* dst = dst_base + op.staging_offset;

                if (!spec.pre_tiled) {
                    const auto& sub = spec.subresources[std::size_t(layer) * spec.mip_count + mip];
                    if (!sub.data) {
                        return {};
                    }
                    const std::size_t src_row_pitch =
                        sub.row_pitch ? std::size_t(sub.row_pitch) : copy_row_bytes;
                    if (src_row_pitch < copy_row_bytes) {
                        return {};
                    }
                    const auto* src = static_cast<const std::uint8_t*>(sub.data);
                    CopyLinearRows(dst, op.bytes_per_row, src, src_row_pitch, copy_row_bytes,
                                   h_elems);
                } else {
                    if (!spec.pre_tiled_base) {
                        return {};
                    }
                    const std::size_t rel_off = ml.offset + std::size_t(layer) * src_slice_bytes;
                    if (rel_off > spec.pre_tiled_size ||
                        src_slice_bytes > spec.pre_tiled_size - rel_off) {
                        return {};
                    }
                    const auto* src = spec.pre_tiled_base + rel_off;
                    if (spec.is_thin1d) {
                        if (!BbTexLayerCore::DetileThin1DMip(src, src_slice_bytes, dst,
                                                             op.bytes_per_row, w_elems, h_elems,
                                                             pitch_elems, spec.bpe)) {
                            return {};
                        }
                    } else {
                        const std::size_t src_row_pitch = std::size_t(pitch_elems) * spec.bpe;
                        if (src_row_pitch < copy_row_bytes ||
                            src_slice_bytes < src_row_pitch * h_elems) {
                            return {};
                        }
                        CopyLinearRows(dst, op.bytes_per_row, src, src_row_pitch, copy_row_bytes,
                                       h_elems);
                    }
                }
            }
        }

        const MetalResources::TextureDesc tdesc{
            .vk_format = spec.vk_format,
            .type = 2u,
            .width = spec.width,
            .height = spec.height,
            .depth = 1u,
            .levels = spec.mip_count,
            .layers = spec.layer_count,
            .samples = 1u,
            .shader_read = true,
            .shader_write = false,
            .render_target = false,
            .format_views =
                BbTexLayerCore::NeedsFormatViewsForNative(spec.vk_format) || spec.layer_count > 1,
        };
        const auto texture = MetalResources::NewTexture(tdesc);
        if (!texture.object) {
            return {};
        }

        if (bb_app_is_backgrounded()) {
            MetalResources::Release(texture.object);
            return {};
        }
        id<MTLTexture> mtl_tex = (__bridge id<MTLTexture>)texture.object;
        auto payload = std::make_shared<PendingUpload>();
        payload->staging = staging;
        payload->mtl_tex = mtl_tex;
        payload->ops = std::move(ops);
        payload->staging_bytes = total_staging;
        if (!SubmitUpload(queue, std::move(payload), /*attempt=*/0, /*is_retry=*/false)) {
            MetalResources::Release(texture.object);
            return {};
        }
        return NativeUploadResult{
            .mtl_texture = texture.object,
            .size_bytes = texture.size_bytes,
        };
    }
}

void RetryPendingUploads() {
    @autoreleasepool {
        if (!g_pending_retries.HasPending() || bb_app_is_backgrounded()) {
            return;
        }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)MetalLayer::MtlQueue();
        if (!queue) {
            return;
        }
        auto batch = g_pending_retries.Drain();
        bool backgrounded = false;
        for (auto& entry : batch) {
            if (!entry.payload) {
                continue;
            }
            if (backgrounded || bb_app_is_backgrounded()) {
                backgrounded = true;
                g_pending_retries.Enqueue(std::move(entry.payload), entry.bytes, entry.attempts,
                                          true);
                continue;
            }
            const u32 next_attempt = entry.attempts + 1u;
            SubmitUpload(queue, std::move(entry.payload), next_attempt, /*is_retry=*/true);
        }
    }
}

} // namespace BbTexLayer

extern "C" void bb_tex_layer_retry_pending_uploads(void) {
    BbTexLayer::RetryPendingUploads();
}
#endif
