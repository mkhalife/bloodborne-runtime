/* Native GNM command-buffer emitters (runtime_gnm_native.c):
 *
 * 1. Gnm::DrawCommandBuffer::prefetchIntoL2 (0x1073f50, 137 bytes):
 *    Emits only a PM4 DMA_DATA L2 prefetch hint ignored by Metal/Vulkan; replaced with a native
 *    no-op by default (BB_NATIVE_PREFETCH_NOP=0 leaves it to guest code).
 *
 * 2. Gnm::DrawCommandBuffer::{drawIndexAuto, drawIndex, drawIndexOffset}
 *    (0x10741b0 / 0x1074360 / 0x1074420):
 *    Hash-verified opt-in native PM4 emitters (enabled when BB_NATIVE_GNM_DRAW=1, or automatically
 *    under BB_RENDER_BOUNDARY=bypass unless BB_NATIVE_GNM_DRAW=0). Avoids guest execution, the
 *    per-draw sceGnmIsUserPaEnabled() call + 2-dword PA NOP, and (when BbRenderBoundary registers
 *    a draw hook) eliminates the int3 guest trap on every draw.
 *
 * 3. CG::SurfaceOps::{copyBuffer, copyBuffers} (0x26b2670 / 0x26b2810):
 *    Hash-verified opt-in native PM4 DMA_DATA emitters (enabled only when BB_NATIVE_SURFACE_OPS=1,
 *    default 0 until A/B verified). Replaces the dword-copy compute shader dispatches (58.1% of
 *    untagged libGnm dispatches on real hardware logs) with direct Memory->Memory PM4 DMA_DATA
 *    packets, eliminating ResourceBinder churn, staging-table alloc/free, and compute shader
 *    dispatches while preserving stream order via RunDmaData -> Rasterizer::CopyBuffer. */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
};

static const uint64_t PREFETCH_FNV1A = 0x3e576291e92e57a1ull;
static const uint64_t DRAW_INDEX_AUTO_FNV1A = 0xe7e7dd635688104bull;
static const uint64_t DRAW_INDEX_FNV1A = 0x4aa8b818e48cc960ull;
static const uint64_t DRAW_INDEX_OFFSET_FNV1A = 0x80f048e25d7b79a8ull;
static const uint64_t SURFACE_COPY_BUFFER_FNV1A = 0x3bedf9b7c87e9f13ull;
static const uint64_t SURFACE_COPY_BUFFERS_FNV1A = 0xd454e44f1673c98aull;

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
        const uint64_t ok = bb_guest_call3((const void *)(uintptr_t)callback,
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
    bbcpu_note_native_call();
    regs->rip = pop_ret_rc(regs);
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
    bbcpu_note_native_call();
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
    bbcpu_note_native_call();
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
    bbcpu_note_native_call();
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
    bbcpu_note_native_call();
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
    bbcpu_note_native_call();
    const uint64_t ret = pop_ret_rc(regs);
    native_surface_copy_buffers((void *)(uintptr_t)regs->r[7], (uint32_t)regs->r[6],
                                (uint32_t)regs->r[2],
                                (const BbSurfaceCopyRegion *)(uintptr_t)regs->r[1],
                                (uint32_t)regs->r[8]);
    regs->rip = ret;
}

static int want_native_surface_ops(void) {
    const char *env = getenv("BB_NATIVE_SURFACE_OPS");
    return env && *env == '1';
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
    if (rb && strcmp(rb, "bypass") == 0) return 1;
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

    if (want_native_surface_ops()) {
        int sops = 0;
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
        if (sops) {
            printf("GNM native: %d of 2 SurfaceOps DMA copy bypasses enabled\n", sops);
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
#else
void runtime_gnm_native_load(uint64_t image_base) { (void)image_base; }
void runtime_gnm_native_set_draw_hook(RuntimeGnmDrawHook hook) { (void)hook; }
int runtime_gnm_native_has_draw(uint64_t offset) { (void)offset; return 0; }
#endif
