/* Native GNM command-buffer emitters (runtime_gnm_native.c):
 *
 * 1. Gnm::DrawCommandBuffer::prefetchIntoL2 (0x1073f50, 137 bytes):
 *    Emits only a PM4 DMA_DATA L2 prefetch hint ignored by Metal/Vulkan; replaced with a native
 *    no-op by default (BB_NATIVE_PREFETCH_NOP=0 leaves it to guest code).
 *
 * 2. Gnm::DrawCommandBuffer::{drawIndexAuto, drawIndex, drawIndexOffset}
 *    (0x10741b0 / 0x1074360 / 0x1074420):
 *    Hash-verified opt-in native PM4 emitters (enabled when BB_NATIVE_GNM_DRAW=1, or automatically
 *    under BB_RENDER_BOUNDARY=bypass or direct unless BB_NATIVE_GNM_DRAW=0). Avoids guest execution, the
 *    per-draw sceGnmIsUserPaEnabled() call + 2-dword PA NOP, and (when BbRenderBoundary registers
 *    a draw hook) eliminates the int3 guest trap on every draw.
 *
 * 3. CG::SurfaceOps::{copyBuffer, copyBuffers, copyBufferByCompute, fillBuffer}
 *    (0x26b2670 / 0x26b2810 / 0x26b2d30 / 0x26b5380):
 *    Hash-verified opt-in native PM4 DMA_DATA emitters (enabled only when BB_NATIVE_SURFACE_OPS=1,
 *    default 0 until A/B verified; fillBuffer can be toggled separately with
 *    BB_NATIVE_SURFACE_OPS_FILL). Replaces the dword-copy/fill compute shader dispatches with
 *    direct Memory->Memory and Data->Memory PM4 DMA_DATA packets, eliminating ResourceBinder
 *    churn, staging-table alloc/free, and compute shader dispatches while preserving stream order
 *    via RunDmaData -> Rasterizer::{CopyBuffer, FillBuffer}.
 *
 * 4. Yebis/GnmShim GPU flush wait (0x11d7030, 150 bytes):
 *    Hash-verified default-enabled replacement (BB_NATIVE_FLUSH_WAIT=0 opts out) that preserves
 *    the stall log (logged once after >= 5s elapsed) while replacing the hot spin loop with
 *    yield/sched_yield/usleep backoff so GPU and worker threads are not starved.
 *
 * 5. Gnm::generatePsInputUsage (0x10873a0, 163 bytes) &
 *    Gnm::Buffer::setResourceMemoryType (0x10710c0, 69 bytes):
 *    Hash-verified pure leaf helpers for PS input usage table construction and buffer V# memory
 *    type bitfield updates (default enabled; BB_NATIVE_GNM_HELPERS=0 opts out). */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU
enum {
    PREFETCH_OFFSET = 0x1073f50,
    PREFETCH_SIZE = 0x89, /* 137 bytes through retq */

    DRAW_INDEX_AUTO_OFFSET = 0x10741b0,
    DRAW_INDEX_AUTO_SIZE = 0x9c, /* 156 bytes through retq */

    DRAW_INDEX_OFFSET = 0x1074360,
    DRAW_INDEX_SIZE = 0xbd, /* 189 bytes through retq */

    DRAW_INDEX_OFFSET_OFFSET = 0x1074420,
    DRAW_INDEX_OFFSET_SIZE = 0xb0, /* 176 bytes through retq */

    SURFACE_COPY_BUFFER_OFFSET = 0x26b2670,
    SURFACE_COPY_BUFFER_SIZE = 0x195, /* 405 bytes through __stack_chk_fail call */

    SURFACE_COPY_BUFFERS_OFFSET = 0x26b2810,
    SURFACE_COPY_BUFFERS_SIZE = 0x51b, /* 1307 bytes through __stack_chk_fail call */

    SURFACE_COPY_BUFFER_BY_COMPUTE_OFFSET = 0x26b2d30,
    SURFACE_COPY_BUFFER_BY_COMPUTE_SIZE = 0x20b, /* 523 bytes */

    SURFACE_FILL_BUFFER_OFFSET = 0x26b5380,
    SURFACE_FILL_BUFFER_SIZE = 0x21b, /* 539 bytes */

    GPU_FLUSH_WAIT_OFFSET = 0x11d7030,
    GPU_FLUSH_WAIT_SIZE = 0x96, /* 150 bytes */

    GEN_PS_INPUT_USAGE_OFFSET = 0x10873a0,
    GEN_PS_INPUT_USAGE_SIZE = 0xa3, /* 163 bytes */

    SET_RES_MEM_TYPE_OFFSET = 0x10710c0,
    SET_RES_MEM_TYPE_SIZE = 0x45, /* 69 bytes */
};

static const uint64_t PREFETCH_FNV1A = 0x3e576291e92e57a1ull;
static const uint64_t DRAW_INDEX_AUTO_FNV1A = 0xe7e7dd635688104bull;
static const uint64_t DRAW_INDEX_FNV1A = 0x4aa8b818e48cc960ull;
static const uint64_t DRAW_INDEX_OFFSET_FNV1A = 0x80f048e25d7b79a8ull;
static const uint64_t SURFACE_COPY_BUFFER_FNV1A = 0x3bedf9b7c87e9f13ull;
static const uint64_t SURFACE_COPY_BUFFERS_FNV1A = 0xd454e44f1673c98aull;
static const uint64_t SURFACE_COPY_BUFFER_BY_COMPUTE_FNV1A = 0x74fa3ef9e83483faull;
static const uint64_t SURFACE_FILL_BUFFER_FNV1A = 0x2baf6f607be87207ull;
static const uint64_t GPU_FLUSH_WAIT_FNV1A = 0x23ebff7442a57beaull;
static const uint64_t GEN_PS_INPUT_USAGE_FNV1A = 0x1fe799727d854685ull;
static const uint64_t SET_RES_MEM_TYPE_FNV1A = 0x1a7fa6c71b77c97bull;

typedef struct {
    uint64_t dst;
    uint64_t src;
    uint32_t size;
    uint32_t pad;
} BbSurfaceCopyRegion;

static RuntimeGnmDrawHook g_draw_hook = NULL;
static int g_has_draw_index_auto = 0;
static int g_has_draw_index = 0;
static int g_has_draw_index_offset = 0;

static uint64_t fnv1a_bytes(const uint8_t *code, size_t size) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < size; ++i) {
        hash = (hash ^ code[i]) * 0x100000001b3ull;
    }
    return hash;
}

static inline uint64_t native_caller_return(void) {
    const uint64_t rip = bbcpu_guest_rip();
    if (bbcpu_is_guest(rip)) {
        const uint64_t off = rip - BB_IMAGE_BASE;
        if (off == DRAW_INDEX_AUTO_OFFSET || off == DRAW_INDEX_OFFSET ||
            off == DRAW_INDEX_OFFSET_OFFSET) {
            return bbcpu_import_return();
        }
        return rip;
    }
    return bbcpu_import_return();
}

/* Reserve `need_dwords` dwords in Gnm::DrawCommandBuffer (refilling via callback at +0x18 if
 * needed). Returns pointer to write position or NULL if the callback refused to grow the buffer. */
static inline uint32_t *cmdbuf_reserve(void *cmdbuf, uint32_t need_dwords) {
    uint8_t *cb = (uint8_t *)cmdbuf;
    uint64_t end = 0, ptr = 0;
    memcpy(&end, cb + 0x08, sizeof(end));
    memcpy(&ptr, cb + 0x10, sizeof(ptr));
    if (((end - ptr) >> 2) < (uint64_t)need_dwords) {
        uint64_t callback = 0, userdata = 0;
        memcpy(&callback, cb + 0x18, sizeof(callback));
        memcpy(&userdata, cb + 0x20, sizeof(userdata));
        if (!callback) return NULL;
        const uint64_t ok = bb_guest_call_abi3((const void *)(uintptr_t)callback,
                                               (uint64_t)(uintptr_t)cmdbuf,
                                               (uint64_t)need_dwords, userdata);
        if ((ok & 0xffu) == 0) return NULL;
        memcpy(&ptr, cb + 0x10, sizeof(ptr));
        memcpy(&end, cb + 0x08, sizeof(end));
        if (((end - ptr) >> 2) < (uint64_t)need_dwords) return NULL;
    }
    return (uint32_t *)(uintptr_t)ptr;
}

static inline void cmdbuf_advance(void *cmdbuf, uint32_t *ptr, uint32_t dwords) {
    const uint64_t next = (uint64_t)(uintptr_t)(ptr + dwords);
    memcpy((uint8_t *)cmdbuf + 0x10, &next, sizeof(next));
}

static inline uint32_t cmdbuf_predicate(const void *cmdbuf) {
    uint32_t flags = 0;
    memcpy(&flags, (const uint8_t *)cmdbuf + 0x28, sizeof(flags));
    return flags & 1u;
}

static inline uint64_t pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static ABI void native_prefetch_into_l2_nop(void *cmdbuf, uint64_t gpu_addr, uint32_t size_bytes) {
    (void)cmdbuf;
    (void)gpu_addr;
    (void)size_bytes;
}

static void native_prefetch_into_l2_nop_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->rip = pop_ret_rc(regs);
}

static inline void gpu_flush_wait_impl(void *ctx) {
    uint64_t flush = 0;
    memcpy(&flush, (const uint8_t *)ctx + 0x3400, sizeof(flush));
    if (flush == 0) return;
    const uint64_t target = flush - 1u;
    uint32_t iters = 0;
    int stall_started = 0;
    int stall_logged = 0;
    struct timespec t0;
    for (;;) {
        const uint64_t label_addr =
            __atomic_load_n((const uint64_t *)((const uint8_t *)ctx + 0xc30), __ATOMIC_ACQUIRE);
        uint64_t cur = 0;
        if ((label_addr & 7u) == 0u) {
            cur = __atomic_load_n((const uint64_t *)(uintptr_t)label_addr, __ATOMIC_ACQUIRE);
        } else {
            memcpy(&cur, (const void *)(uintptr_t)label_addr, sizeof(cur));
        }
        if (cur >= target) return;
        ++iters;
        if (iters <= 128u) {
#if defined(__aarch64__)
            __builtin_arm_yield();
#endif
        } else if (iters <= 512u) {
            sched_yield();
        } else {
            if (!stall_logged) {
                struct timespec now;
                if (clock_gettime(CLOCK_MONOTONIC, &now) == 0) {
                    if (!stall_started) {
                        t0 = now;
                        stall_started = 1;
                    } else if ((now.tv_sec - t0.tv_sec) * 1000000000LL +
                                   (now.tv_nsec - t0.tv_nsec) >= 5000000000LL) {
                        printf("== Stall during rendering at flush %lu\n", (unsigned long)target);
                        stall_logged = 1;
                    }
                }
            }
            usleep(50);
        }
    }
}

static ABI void native_gpu_flush_wait(void *ctx) {
    gpu_flush_wait_impl(ctx);
}

static void native_gpu_flush_wait_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    gpu_flush_wait_impl((void *)(uintptr_t)regs->r[7]);
    regs->rip = ret;
}

/* Exact match to Gnm::generatePsInputUsage (0x10873a0). Preserves the & 0x3fu mask verbatim. */
static inline void gen_ps_input_usage_impl(uint32_t *out, const uint16_t *vs_out,
                                           uint32_t vs_count, const uint16_t *ps_in,
                                           uint32_t ps_count) {
    const uint8_t *vs_bytes = (const uint8_t *)vs_out;
    const uint8_t *ps_bytes = (const uint8_t *)ps_in;
    for (uint32_t i = 0; i < ps_count; ++i) {
        const uint8_t ps_sem = ps_bytes[i * 2u];
        uint32_t slot = 0x20u;
        for (uint32_t j = 0; j < vs_count; ++j) {
            if (vs_bytes[j * 2u] == ps_sem) {
                slot = (uint32_t)vs_bytes[j * 2u + 1u];
                break;
            }
        }
        uint16_t w = 0;
        memcpy(&w, ps_bytes + i * 2u, sizeof(w));
        uint32_t val = (((uint32_t)w >> 7) & 0x1e0u) | slot;
        val &= 0x3fu;
        val |= ((uint32_t)ps_bytes[i * 2u + 1u] & 0x3u) << 8;
        val |= ((((uint32_t)w >> 10) | ((uint32_t)w >> 12)) & 0x1u) << 10;
        out[i] = val;
    }
}

static ABI void native_gen_ps_input_usage(uint32_t *out, const uint16_t *vs_out,
                                          uint32_t vs_count, const uint16_t *ps_in,
                                          uint32_t ps_count) {
    gen_ps_input_usage_impl(out, vs_out, vs_count, ps_in, ps_count);
}

static void native_gen_ps_input_usage_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    gen_ps_input_usage_impl((uint32_t *)(uintptr_t)regs->r[7],
                            (const uint16_t *)(uintptr_t)regs->r[6],
                            (uint32_t)regs->r[2],
                            (const uint16_t *)(uintptr_t)regs->r[1],
                            (uint32_t)regs->r[8]);
    regs->rip = ret;
}

/* Exact match to Gnm::Buffer::setResourceMemoryType (0x10710c0). */
static inline void set_res_mem_type_impl(uint32_t *buf, uint32_t type,
                                         uint32_t is_write, uint32_t is_read) {
    uint32_t d1 = 0, d3 = 0;
    memcpy(&d1, (const uint8_t *)buf + 0x04, sizeof(d1));
    memcpy(&d3, (const uint8_t *)buf + 0x0c, sizeof(d3));
    const uint32_t field = ((is_write != 0u) ? 3u : 0u) | ((type >> 2) & 4u);
    d3 = (d3 & 0xc7ffffffu) | (field << 27);
    d1 = (d1 & 0xffff0fffu) | ((type & 3u) << 14) | ((is_read != 0u) ? 0x3000u : 0u);
    memcpy((uint8_t *)buf + 0x0c, &d3, sizeof(d3));
    memcpy((uint8_t *)buf + 0x04, &d1, sizeof(d1));
}

static ABI void native_set_res_mem_type(uint32_t *buf, uint32_t type,
                                        uint32_t is_write, uint32_t is_read) {
    set_res_mem_type_impl(buf, type, is_write, is_read);
}

static void native_set_res_mem_type_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    set_res_mem_type_impl((uint32_t *)(uintptr_t)regs->r[7],
                          (uint32_t)regs->r[6],
                          (uint32_t)regs->r[2],
                          (uint32_t)regs->r[1]);
    regs->rip = ret;
}

static inline void draw_index_auto_impl(void *cmdbuf, uint32_t index_count,
                                        RuntimeGnmDrawHook hook, uint64_t ret_addr) {
    /* Reserve space for optional 3-dword boundary tag + 3-dword DRAW_INDEX_AUTO contiguously so
     * a buffer refill never splits the tag NOP from its draw packet. If there is no room for the
     * tag, fall back to emitting the draw packet alone rather than dropping it. */
    if (hook) {
        if (cmdbuf_reserve(cmdbuf, 6u)) {
            hook(cmdbuf, ret_addr);
        } else if (!cmdbuf_reserve(cmdbuf, 3u)) {
            return;
        }
    } else if (!cmdbuf_reserve(cmdbuf, 3u)) {
        return;
    }
    uint32_t *at = cmdbuf_reserve(cmdbuf, 3u);
    if (!at) return;
    at[0] = 0xc0012d00u | cmdbuf_predicate(cmdbuf);
    at[1] = index_count;
    at[2] = 2u;
    cmdbuf_advance(cmdbuf, at, 3u);
}

static ABI void native_draw_index_auto(void *cmdbuf, uint32_t index_count) {
    RuntimeGnmDrawHook hook = __atomic_load_n(&g_draw_hook, __ATOMIC_ACQUIRE);
    draw_index_auto_impl(cmdbuf, index_count, hook, hook ? native_caller_return() : 0);
}

static void native_draw_index_auto_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    RuntimeGnmDrawHook hook = __atomic_load_n(&g_draw_hook, __ATOMIC_ACQUIRE);
    draw_index_auto_impl((void *)(uintptr_t)regs->r[7], (uint32_t)regs->r[6], hook,
                         hook ? bbcpu_guest_return(ret) : 0);
    regs->rip = ret;
}

static inline void draw_index_impl(void *cmdbuf, uint32_t index_count, uint64_t index_addr,
                                   RuntimeGnmDrawHook hook, uint64_t ret_addr) {
    if (hook) {
        if (cmdbuf_reserve(cmdbuf, 9u)) {
            hook(cmdbuf, ret_addr);
        } else if (!cmdbuf_reserve(cmdbuf, 6u)) {
            return;
        }
    } else if (!cmdbuf_reserve(cmdbuf, 6u)) {
        return;
    }
    uint32_t *at = cmdbuf_reserve(cmdbuf, 6u);
    if (!at) return;
    at[0] = 0xc0042700u | cmdbuf_predicate(cmdbuf);
    at[1] = index_count;
    at[2] = (uint32_t)index_addr & ~1u;
    at[3] = (uint32_t)(index_addr >> 32);
    at[4] = index_count;
    at[5] = 0u;
    cmdbuf_advance(cmdbuf, at, 6u);
}

static ABI void native_draw_index(void *cmdbuf, uint32_t index_count, uint64_t index_addr) {
    RuntimeGnmDrawHook hook = __atomic_load_n(&g_draw_hook, __ATOMIC_ACQUIRE);
    draw_index_impl(cmdbuf, index_count, index_addr, hook, hook ? native_caller_return() : 0);
}

static void native_draw_index_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    RuntimeGnmDrawHook hook = __atomic_load_n(&g_draw_hook, __ATOMIC_ACQUIRE);
    draw_index_impl((void *)(uintptr_t)regs->r[7], (uint32_t)regs->r[6], regs->r[2], hook,
                    hook ? bbcpu_guest_return(ret) : 0);
    regs->rip = ret;
}

static inline void draw_index_offset_impl(void *cmdbuf, uint32_t index_offset, uint32_t index_count,
                                          RuntimeGnmDrawHook hook, uint64_t ret_addr) {
    if (hook) {
        if (cmdbuf_reserve(cmdbuf, 8u)) {
            hook(cmdbuf, ret_addr);
        } else if (!cmdbuf_reserve(cmdbuf, 5u)) {
            return;
        }
    } else if (!cmdbuf_reserve(cmdbuf, 5u)) {
        return;
    }
    uint32_t *at = cmdbuf_reserve(cmdbuf, 5u);
    if (!at) return;
    at[0] = 0xc0033500u | cmdbuf_predicate(cmdbuf);
    at[1] = index_count;
    at[2] = index_offset;
    at[3] = index_count;
    at[4] = 0u;
    cmdbuf_advance(cmdbuf, at, 5u);
}

static ABI void native_draw_index_offset(void *cmdbuf, uint32_t index_offset, uint32_t index_count) {
    RuntimeGnmDrawHook hook = __atomic_load_n(&g_draw_hook, __ATOMIC_ACQUIRE);
    draw_index_offset_impl(cmdbuf, index_offset, index_count, hook,
                           hook ? native_caller_return() : 0);
}

static void native_draw_index_offset_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    RuntimeGnmDrawHook hook = __atomic_load_n(&g_draw_hook, __ATOMIC_ACQUIRE);
    draw_index_offset_impl((void *)(uintptr_t)regs->r[7], (uint32_t)regs->r[6],
                           (uint32_t)regs->r[2], hook, hook ? bbcpu_guest_return(ret) : 0);
    regs->rip = ret;
}

/* Emit PM4 IT_DMA_DATA (Memory->Memory) matching Gnm::DrawCommandBuffer::dmaData (0x1073e60):
 * count=5 (7 dwords), engine=0, src/dst_cache_policy=2, dst_sel=0, src_sel=0, cp_sync=0.
 * Truncates to 4-byte multiples to match the replaced dword-copy compute shaders. */
static inline void emit_dma_copy(void *cmdbuf, uint64_t dst, uint64_t src, uint64_t size_bytes) {
    uint64_t remaining = size_bytes & ~(uint64_t)3u;
    if (!remaining || dst == src) return;
    const uint32_t pred = cmdbuf_predicate(cmdbuf);
    const int backward = (dst > src && dst < src + remaining);
    const int overlaps = backward || (src > dst && src < dst + remaining);
    const uint64_t dist = backward ? (dst - src) : (src - dst);
    const uint64_t max_chunk = (overlaps && dist < 0x1ffffcu)
                                   ? (dist & ~(uint64_t)3u)
                                   : 0x1ffffcu;
    if (!max_chunk) return;
    while (remaining > 0) {
        const uint32_t chunk = remaining > max_chunk ? (uint32_t)max_chunk : (uint32_t)remaining;
        const uint64_t c_src = backward ? src + (remaining - chunk) : src;
        const uint64_t c_dst = backward ? dst + (remaining - chunk) : dst;
        uint32_t *at = cmdbuf_reserve(cmdbuf, 7u);
        if (!at) return;
        at[0] = 0xc0055000u | pred;
        at[1] = 0x04004000u;
        at[2] = (uint32_t)c_src;
        at[3] = (uint32_t)(c_src >> 32);
        at[4] = (uint32_t)c_dst;
        at[5] = (uint32_t)(c_dst >> 32);
        at[6] = chunk;
        cmdbuf_advance(cmdbuf, at, 7u);
        if (!backward) {
            src += chunk;
            dst += chunk;
        }
        remaining -= chunk;
    }
}

static ABI void native_surface_copy_buffer(void *cmdbuf, uint64_t dst, uint32_t dst_mem_type,
                                           uint64_t src, uint32_t src_mem_type,
                                           uint64_t size_bytes) {
    (void)dst_mem_type;
    (void)src_mem_type;
    if (!cmdbuf) return;
    emit_dma_copy(cmdbuf, dst, src, size_bytes);
}

static void native_surface_copy_buffer_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    native_surface_copy_buffer((void *)(uintptr_t)regs->r[7], regs->r[6], (uint32_t)regs->r[2],
                               regs->r[1], (uint32_t)regs->r[8], regs->r[9]);
    regs->rip = ret;
}

static ABI void native_surface_copy_buffers(void *cmdbuf, uint32_t dst_mem_type,
                                            uint32_t src_mem_type,
                                            const BbSurfaceCopyRegion *regions, uint32_t count) {
    (void)dst_mem_type;
    (void)src_mem_type;
    if (!cmdbuf || !regions || !count) return;
    for (uint32_t i = 0; i < count; ++i) {
        emit_dma_copy(cmdbuf, regions[i].dst, regions[i].src, regions[i].size);
    }
}

static void native_surface_copy_buffers_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    native_surface_copy_buffers((void *)(uintptr_t)regs->r[7], (uint32_t)regs->r[6],
                                (uint32_t)regs->r[2],
                                (const BbSurfaceCopyRegion *)(uintptr_t)regs->r[1],
                                (uint32_t)regs->r[8]);
    regs->rip = ret;
}

static ABI void native_surface_copy_buffer_by_compute(void *ctx, const void *dst_buf,
                                                      const void *src_buf, uint64_t dst_offset,
                                                      uint64_t src_offset, uint64_t size_bytes) {
    if (!ctx || !dst_buf || !src_buf || !size_bytes) return;
    uint64_t dst_base = 0, src_base = 0;
    memcpy(&dst_base, (const uint8_t *)dst_buf + 0x08, sizeof(dst_base));
    memcpy(&src_base, (const uint8_t *)src_buf + 0x08, sizeof(src_base));
    if (dst_offset > UINT64_MAX - dst_base || src_offset > UINT64_MAX - src_base) return;
    emit_dma_copy((uint8_t *)ctx + 0x10, dst_base + dst_offset, src_base + src_offset, size_bytes);
}

static void native_surface_copy_buffer_by_compute_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    native_surface_copy_buffer_by_compute((void *)(uintptr_t)regs->r[7],
                                          (const void *)(uintptr_t)regs->r[6],
                                          (const void *)(uintptr_t)regs->r[2], regs->r[1],
                                          regs->r[8], regs->r[9]);
    regs->rip = ret;
}

/* Emit PM4 IT_DMA_DATA (Data->Memory): count=5 (7 dwords), engine=0, src_cache_policy=2,
 * dst_sel=0 (Memory), dst_cache_policy=2, src_sel=2 (Data), cp_sync=0.
 * Chunk size is capped at 0x1ffff0u (largest 16-byte-aligned multiple <= 0x1ffffcu). */
static inline void emit_dma_fill(void *cmdbuf, uint64_t dst, uint64_t num_bytes,
                                 uint32_t value_u32) {
    uint64_t remaining = num_bytes;
    if (!remaining) return;
    const uint32_t pred = cmdbuf_predicate(cmdbuf);
    const uint64_t max_chunk = 0x1ffff0u;
    while (remaining > 0) {
        const uint32_t chunk = remaining > max_chunk ? (uint32_t)max_chunk : (uint32_t)remaining;
        uint32_t *at = cmdbuf_reserve(cmdbuf, 7u);
        if (!at) return;
        at[0] = 0xc0055000u | pred;
        at[1] = 0x44004000u;
        at[2] = value_u32;
        at[3] = 0u;
        at[4] = (uint32_t)dst;
        at[5] = (uint32_t)(dst >> 32);
        at[6] = chunk;
        cmdbuf_advance(cmdbuf, at, 7u);
        dst += chunk;
        remaining -= chunk;
    }
}

static ABI void native_surface_fill_buffer(void *ctx, const void *dst_buf, uint64_t dst_offset,
                                           uint64_t num_bytes, const uint32_t *value) {
    if (!ctx || !dst_buf || !value || !num_bytes) return;
    if (num_bytes > UINT64_MAX - 15ull) return;
    uint64_t dst_base = 0;
    memcpy(&dst_base, (const uint8_t *)dst_buf + 0x08, sizeof(dst_base));
    if (dst_offset > UINT64_MAX - dst_base) return;
    const uint64_t dst = dst_base + dst_offset;
    uint32_t pat[4];
    memcpy(pat, value, sizeof(pat));
    if ((dst & 3u) != 0) {
        static int warned = 0;
        if (!__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED)) {
            printf("GNM native: SurfaceOps::fillBuffer skipped unaligned dst=0x%llx bytes=%llu\n",
                   (unsigned long long)dst, (unsigned long long)num_bytes);
        }
        return;
    }
    const uint64_t rounded = (num_bytes + 15ull) & ~(uint64_t)15ull;
    void *cmdbuf = (uint8_t *)ctx + 0x10;
    if (pat[0] == pat[1] && pat[0] == pat[2] && pat[0] == pat[3]) {
        emit_dma_fill(cmdbuf, dst, rounded, pat[0]);
        return;
    }
    /* Non-uniform 4-dword pattern (e.g. float4 clear): seed the first 16 bytes with four
     * predicated 4-byte fills, then replicate via non-overlapping doubling DMA copies. */
    emit_dma_fill(cmdbuf, dst + 0u, 4u, pat[0]);
    emit_dma_fill(cmdbuf, dst + 4u, 4u, pat[1]);
    emit_dma_fill(cmdbuf, dst + 8u, 4u, pat[2]);
    emit_dma_fill(cmdbuf, dst + 12u, 4u, pat[3]);
    for (uint64_t off = 16u; off < rounded; ) {
        const uint64_t rem = rounded - off;
        const uint64_t chunk = off < rem ? off : rem;
        emit_dma_copy(cmdbuf, dst + off, dst, chunk);
        off += chunk;
    }
}

static void native_surface_fill_buffer_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t ret = pop_ret_rc(regs);
    native_surface_fill_buffer((void *)(uintptr_t)regs->r[7],
                               (const void *)(uintptr_t)regs->r[6], regs->r[2], regs->r[1],
                               (const uint32_t *)(uintptr_t)regs->r[8]);
    regs->rip = ret;
}

static int want_native_surface_ops(void) {
    const char *env = getenv("BB_NATIVE_SURFACE_OPS");
    return env && *env == '1';
}

static int want_native_surface_ops_fill(void) {
    const char *env = getenv("BB_NATIVE_SURFACE_OPS_FILL");
    if (env && *env) return *env != '0';
    return want_native_surface_ops();
}

void runtime_gnm_native_set_draw_hook(RuntimeGnmDrawHook hook) {
    __atomic_store_n(&g_draw_hook, hook, __ATOMIC_RELEASE);
}

int runtime_gnm_native_has_draw(uint64_t offset) {
    if (offset == DRAW_INDEX_AUTO_OFFSET) return g_has_draw_index_auto;
    if (offset == DRAW_INDEX_OFFSET) return g_has_draw_index;
    if (offset == DRAW_INDEX_OFFSET_OFFSET) return g_has_draw_index_offset;
    return 0;
}

static int want_native_gnm_draw(void) {
    const char *env = getenv("BB_NATIVE_GNM_DRAW");
    if (env && *env) return *env != '0';
    const char *rb = getenv("BB_RENDER_BOUNDARY");
    if (rb && (strcmp(rb, "bypass") == 0 || strcmp(rb, "direct") == 0)) return 1;
    return 0;
}

void runtime_gnm_native_load(uint64_t image_base) {
    if (!bbcpu_enabled()) return;
    const char *env = getenv("BB_NATIVE_PREFETCH_NOP");
    if (!env || *env != '0') {
        const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + PREFETCH_OFFSET);
        if (fnv1a_bytes(code, PREFETCH_SIZE) != PREFETCH_FNV1A) {
            printf("GNM native: unexpected prefetchIntoL2 code, left to the game\n");
        } else {
            bbcpu_set_native(image_base + PREFETCH_OFFSET, (const void *)native_prefetch_into_l2_nop);
            bbcpu_set_native_rc(image_base + PREFETCH_OFFSET, native_prefetch_into_l2_nop_rc);
            bbcpu_recomp_exclude(image_base + PREFETCH_OFFSET, PREFETCH_SIZE);
            printf("GNM native: prefetchIntoL2 no-op enabled\n");
        }
    }

    const char *fw_env = getenv("BB_NATIVE_FLUSH_WAIT");
    if (!fw_env || *fw_env != '0') {
        const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + GPU_FLUSH_WAIT_OFFSET);
        if (fnv1a_bytes(code, GPU_FLUSH_WAIT_SIZE) != GPU_FLUSH_WAIT_FNV1A) {
            printf("GNM native: unexpected gpuFlushWait (0x11d7030) code, left to the game\n");
        } else {
            bbcpu_set_native(image_base + GPU_FLUSH_WAIT_OFFSET, (const void *)native_gpu_flush_wait);
            bbcpu_set_native_rc(image_base + GPU_FLUSH_WAIT_OFFSET, native_gpu_flush_wait_rc);
            bbcpu_recomp_exclude(image_base + GPU_FLUSH_WAIT_OFFSET, GPU_FLUSH_WAIT_SIZE);
            printf("GNM native: gpuFlushWait (0x11d7030) backoff enabled\n");
        }
    }

    int gnm_helpers = 0;
    const char *gh_env = getenv("BB_NATIVE_GNM_HELPERS");
    if (!gh_env || *gh_env != '0') {
        if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base + GEN_PS_INPUT_USAGE_OFFSET),
                        GEN_PS_INPUT_USAGE_SIZE) == GEN_PS_INPUT_USAGE_FNV1A) {
            bbcpu_set_native(image_base + GEN_PS_INPUT_USAGE_OFFSET,
                             (const void *)native_gen_ps_input_usage);
            bbcpu_set_native_rc(image_base + GEN_PS_INPUT_USAGE_OFFSET,
                                native_gen_ps_input_usage_rc);
            bbcpu_recomp_exclude(image_base + GEN_PS_INPUT_USAGE_OFFSET, GEN_PS_INPUT_USAGE_SIZE);
            ++gnm_helpers;
        } else {
            printf("GNM native: unexpected generatePsInputUsage (0x10873a0) code, left to the game\n");
        }
        if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base + SET_RES_MEM_TYPE_OFFSET),
                        SET_RES_MEM_TYPE_SIZE) == SET_RES_MEM_TYPE_FNV1A) {
            bbcpu_set_native(image_base + SET_RES_MEM_TYPE_OFFSET,
                             (const void *)native_set_res_mem_type);
            bbcpu_set_native_rc(image_base + SET_RES_MEM_TYPE_OFFSET,
                                native_set_res_mem_type_rc);
            bbcpu_recomp_exclude(image_base + SET_RES_MEM_TYPE_OFFSET, SET_RES_MEM_TYPE_SIZE);
            ++gnm_helpers;
        } else {
            printf("GNM native: unexpected setResourceMemoryType (0x10710c0) code, left to the game\n");
        }
        if (gnm_helpers) {
            printf("GNM native: %d of 2 shader/buffer helpers enabled\n", gnm_helpers);
        }
    }

    const int sops_copy = want_native_surface_ops();
    const int sops_fill = want_native_surface_ops_fill();
    if (sops_copy || sops_fill) {
        int sops = 0;
        if (sops_copy) {
            if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base + SURFACE_COPY_BUFFER_OFFSET),
                            SURFACE_COPY_BUFFER_SIZE) == SURFACE_COPY_BUFFER_FNV1A) {
                bbcpu_set_native(image_base + SURFACE_COPY_BUFFER_OFFSET,
                                 (const void *)native_surface_copy_buffer);
                bbcpu_set_native_rc(image_base + SURFACE_COPY_BUFFER_OFFSET,
                                    native_surface_copy_buffer_rc);
                bbcpu_recomp_exclude(image_base + SURFACE_COPY_BUFFER_OFFSET,
                                     SURFACE_COPY_BUFFER_SIZE);
                ++sops;
            } else {
                printf("GNM native: unexpected SurfaceOps::copyBuffer code, left to the game\n");
            }
            if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base + SURFACE_COPY_BUFFERS_OFFSET),
                            SURFACE_COPY_BUFFERS_SIZE) == SURFACE_COPY_BUFFERS_FNV1A) {
                bbcpu_set_native(image_base + SURFACE_COPY_BUFFERS_OFFSET,
                                 (const void *)native_surface_copy_buffers);
                bbcpu_set_native_rc(image_base + SURFACE_COPY_BUFFERS_OFFSET,
                                    native_surface_copy_buffers_rc);
                bbcpu_recomp_exclude(image_base + SURFACE_COPY_BUFFERS_OFFSET,
                                     SURFACE_COPY_BUFFERS_SIZE);
                ++sops;
            } else {
                printf("GNM native: unexpected SurfaceOps::copyBuffers code, left to the game\n");
            }
            if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base +
                                                         SURFACE_COPY_BUFFER_BY_COMPUTE_OFFSET),
                            SURFACE_COPY_BUFFER_BY_COMPUTE_SIZE) ==
                SURFACE_COPY_BUFFER_BY_COMPUTE_FNV1A) {
                bbcpu_set_native(image_base + SURFACE_COPY_BUFFER_BY_COMPUTE_OFFSET,
                                 (const void *)native_surface_copy_buffer_by_compute);
                bbcpu_set_native_rc(image_base + SURFACE_COPY_BUFFER_BY_COMPUTE_OFFSET,
                                    native_surface_copy_buffer_by_compute_rc);
                bbcpu_recomp_exclude(image_base + SURFACE_COPY_BUFFER_BY_COMPUTE_OFFSET,
                                     SURFACE_COPY_BUFFER_BY_COMPUTE_SIZE);
                ++sops;
            } else {
                printf("GNM native: unexpected SurfaceOps::copyBufferByCompute code, "
                       "left to the game\n");
            }
        }
        if (sops_fill) {
            if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base + SURFACE_FILL_BUFFER_OFFSET),
                            SURFACE_FILL_BUFFER_SIZE) == SURFACE_FILL_BUFFER_FNV1A) {
                bbcpu_set_native(image_base + SURFACE_FILL_BUFFER_OFFSET,
                                 (const void *)native_surface_fill_buffer);
                bbcpu_set_native_rc(image_base + SURFACE_FILL_BUFFER_OFFSET,
                                    native_surface_fill_buffer_rc);
                bbcpu_recomp_exclude(image_base + SURFACE_FILL_BUFFER_OFFSET,
                                     SURFACE_FILL_BUFFER_SIZE);
                ++sops;
            } else {
                printf("GNM native: unexpected SurfaceOps::fillBuffer code, left to the game\n");
            }
        }
        if (sops || gnm_helpers) {
            printf("GNM native: %d of 6 kernels enabled (SurfaceOps=%d/4, helpers=%d/2)\n",
                   sops + gnm_helpers, sops, gnm_helpers);
        }
    }

    if (!want_native_gnm_draw()) return;

    int installed = 0;
    if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base + DRAW_INDEX_AUTO_OFFSET),
                    DRAW_INDEX_AUTO_SIZE) == DRAW_INDEX_AUTO_FNV1A) {
        bbcpu_set_native(image_base + DRAW_INDEX_AUTO_OFFSET, (const void *)native_draw_index_auto);
        bbcpu_set_native_rc(image_base + DRAW_INDEX_AUTO_OFFSET, native_draw_index_auto_rc);
        bbcpu_recomp_exclude(image_base + DRAW_INDEX_AUTO_OFFSET, DRAW_INDEX_AUTO_SIZE);
        g_has_draw_index_auto = 1;
        ++installed;
    } else {
        printf("GNM native: unexpected drawIndexAuto code, left to the game\n");
    }

    if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base + DRAW_INDEX_OFFSET),
                    DRAW_INDEX_SIZE) == DRAW_INDEX_FNV1A) {
        bbcpu_set_native(image_base + DRAW_INDEX_OFFSET, (const void *)native_draw_index);
        bbcpu_set_native_rc(image_base + DRAW_INDEX_OFFSET, native_draw_index_rc);
        bbcpu_recomp_exclude(image_base + DRAW_INDEX_OFFSET, DRAW_INDEX_SIZE);
        g_has_draw_index = 1;
        ++installed;
    } else {
        printf("GNM native: unexpected drawIndex code, left to the game\n");
    }

    if (fnv1a_bytes((const uint8_t *)(uintptr_t)(image_base + DRAW_INDEX_OFFSET_OFFSET),
                    DRAW_INDEX_OFFSET_SIZE) == DRAW_INDEX_OFFSET_FNV1A) {
        bbcpu_set_native(image_base + DRAW_INDEX_OFFSET_OFFSET, (const void *)native_draw_index_offset);
        bbcpu_set_native_rc(image_base + DRAW_INDEX_OFFSET_OFFSET, native_draw_index_offset_rc);
        bbcpu_recomp_exclude(image_base + DRAW_INDEX_OFFSET_OFFSET, DRAW_INDEX_OFFSET_SIZE);
        g_has_draw_index_offset = 1;
        ++installed;
    } else {
        printf("GNM native: unexpected drawIndexOffset code, left to the game\n");
    }

    if (installed) {
        printf("GNM native: %d of 3 drawIndex* emitters enabled\n", installed);
    }
}

#ifdef BB_GNM_NATIVE_TEST_EXPORTS
void runtime_gnm_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                       uint64_t *out_offsets, size_t *out_sizes,
                                       int max_count, int *out_count) {
    struct Entry {
        uint64_t offset;
        size_t size;
        const void *native_fn;
        BbNativeRc rc_fn;
    };
    const struct Entry entries[2] = {
        {GEN_PS_INPUT_USAGE_OFFSET, GEN_PS_INPUT_USAGE_SIZE,
         (const void *)native_gen_ps_input_usage, native_gen_ps_input_usage_rc},
        {SET_RES_MEM_TYPE_OFFSET, SET_RES_MEM_TYPE_SIZE,
         (const void *)native_set_res_mem_type, native_set_res_mem_type_rc},
    };
    const int n = max_count < 2 ? max_count : 2;
    for (int i = 0; i < n; ++i) {
        out_offsets[i] = entries[i].offset;
        out_sizes[i] = entries[i].size;
        out_native[i] = entries[i].native_fn;
        out_rc[i] = entries[i].rc_fn;
    }
    if (out_count) *out_count = n;
}
#endif
#else
void runtime_gnm_native_load(uint64_t image_base) { (void)image_base; }
void runtime_gnm_native_set_draw_hook(RuntimeGnmDrawHook hook) { (void)hook; }
int runtime_gnm_native_has_draw(uint64_t offset) { (void)offset; return 0; }
#endif
