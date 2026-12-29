/* Native ARM64 replacements for verified hot engine functions:
 *
 *   0x26adb90 (0x22d B,  557 B): CG::ResourceBinder::uploadConstants
 *     Bridges guest callees 0x26addc0 (alloc_bucket), 0x2bbe578 (memcpy PLT stub),
 *     0x26adf50 (grow/rehash), and 0x26ae700 (alloc_slot) via bb_guest_call*.
 *
 *   0x0bb2dc0 (0x1ff B,  511 B): Yebis GPUPostEffect depth conversion wrapper
 *     Calls 0xbdbe90 directly in C when hash-verified (else via bbcpu_call_full), and
 *     bridges assertion logger 0x2bbf178 via bb_guest_call2.
 *
 *   0x0bdbe90 (0x413 B, 1043 B): Yebis GPUPostEffect::GetDepthConversionFactor
 *     Bridges dirty-cache recompute 0xbdb120 via bb_guest_call1 and assertion logger
 *     0x2bbf178 via bb_guest_call2.
 *
 * Intentionally NOT replaced (per soundness rule):
 *   0x1d6f9d0 (0x70c B, 1804 B): FD4::ModelInstance::submit
 *     - Calls 0x224df10 with 9 arguments (6 GPR + 3 stack args + xmm0), which cannot be
 *       forwarded through bb_guest_call* or bbcpu_call_full without manual guest stack frame
 *       manipulation into bbcpu internals.
 *     - Contains two indirect virtual calls whose full side-effect contracts are not fixed in
 *       the disassembly (`call [rax]` at 0x1d6fdfe and `call [rax+0x18]` in an RB-tree walk at
 *       0x1d6fe5a).
 *
 * All three installed functions have zero fs-relative TLS loads and zero lock instructions, so
 * raw eboot.elf and post-patch_fs_loads FNV-1a 64-bit hashes are identical.
 * FP contraction is disabled (STDC FP_CONTRACT OFF) so mul+add/sub never fuse (0 ULP vs guest).
 *
 * Opt-out env var: BB_NATIVE_ENGINE=0 leaves all functions to the game's code (default enabled). */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU
enum {
    ENG_UPLOAD_CONST_OFFSET = 0x26adb90u,
    ENG_UPLOAD_CONST_SIZE = 0x22du, /* 557 bytes (ends at 0x26addbc call __stack_chk_fail) */

    ENG_UPLOAD_ALLOC_BUCKET_OFFSET = 0x26addc0u,
    ENG_UPLOAD_MEMCPY_PLT_OFFSET = 0x2bbe578u,
    ENG_UPLOAD_GROW_OFFSET = 0x26adf50u,
    ENG_UPLOAD_ALLOC_SLOT_OFFSET = 0x26ae700u,

    ENG_YEBIS_WRAP_OFFSET = 0x0bb2dc0u,
    ENG_YEBIS_WRAP_SIZE = 0x1ffu, /* 511 bytes (ends at 0xbb2fbe jmp) */

    ENG_YEBIS_FACTOR_OFFSET = 0x0bdbe90u,
    ENG_YEBIS_FACTOR_SIZE = 0x413u, /* 1043 bytes (ends at 0xbdc2a2 ret) */

    ENG_YEBIS_GLOBAL_PTR_OFFSET = 0x5465ed0u,
    ENG_YEBIS_UPDATE_DIRTY_OFFSET = 0x0bdb120u,
    ENG_YEBIS_ASSERT_PLT_OFFSET = 0x2bbf178u,

    ENG_STR_IS_DEPTH_SRC_OFFSET = 0x47fe9d8u,
    ENG_STR_IS_DEPTH_FUNC_OFFSET = 0x47fea3fu,
    ENG_STR_GET_FACTOR_FUNC_OFFSET = 0x480b8e9u,
    ENG_STR_ASSERT_OUT_NULL_OFFSET = 0x480b875u,
    ENG_STR_ASSERT_SRC_VIEW_OFFSET = 0x480b902u,
    ENG_STR_ASSERT_DST_VIEW_OFFSET = 0x480b98fu,
    ENG_STR_ASSERT_SRC_RANGE_OFFSET = 0x480ba1cu,
    ENG_STR_ASSERT_DST_RANGE_OFFSET = 0x480bac6u,
    ENG_STR_ASSERT_INV_SRC_OFFSET = 0x480bb70u,
    ENG_STR_ASSERT_INV_DST_OFFSET = 0x480bbedu,
    ENG_STR_ASSERT_SCALE_ZERO_OFFSET = 0x480bc6au,
    ENG_STR_ASSERT_BASE_DIST_OFFSET = 0x480bce2u,
    ENG_STR_ASSERT_SCALE_OFF_OFFSET = 0x480bd6au,

    /* Byte offsets inside BbCpu (bbcpu/src/cpu/cpu_internal.h). */
    BBCPU_OFF_V0_F0 = 0x90u,
    BBCPU_OFF_V1_F0 = 0xb0u,
};

static const uint64_t ENG_UPLOAD_CONST_FNV1A = 0x566503f1b3d864e9ull;
static const uint64_t ENG_YEBIS_WRAP_FNV1A = 0x4fd0e0884c224f3bull;
static const uint64_t ENG_YEBIS_FACTOR_FNV1A = 0xf8e1132638c32ff9ull;

static uint64_t g_engine_image_base = 0;
static int g_has_yebis_factor = 0;
static int g_engine_enabled = 0;

static _Atomic uint64_t g_upload_const_calls = 0;
static _Atomic uint64_t g_yebis_wrap_calls = 0;
static _Atomic uint64_t g_yebis_factor_calls = 0;

static uint64_t engine_fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

static inline uint64_t engine_pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static inline uint16_t engine_load_u16(const uint8_t *p) {
    uint16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t engine_load_u32(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int32_t engine_load_i32(const uint8_t *p) {
    int32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t engine_load_u64(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float engine_load_f32(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void engine_store_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static inline void engine_store_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }

static inline float engine_rc_get_xmm_f32(const BbCpu *cpu, size_t off) {
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)cpu + off, sizeof(v));
    return v;
}

static inline void engine_rc_set_xmm0_f32(BbCpu *cpu, float v) {
    uint8_t *p = (uint8_t *)cpu + BBCPU_OFF_V0_F0;
    memset(p, 0, 16);
    memcpy(p, &v, sizeof(v));
}

/* IEEE-754 sign-bit flip matching x86 `vxorps reg, [0x80000000]`. */
static inline float engine_neg_f32(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    bits ^= 0x80000000u;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline void engine_yebis_assert(uint32_t msg_off, uint32_t func_off) {
    const uint64_t base = g_engine_image_base;
    bb_guest_call2((const void *)(uintptr_t)(base + ENG_YEBIS_ASSERT_PLT_OFFSET),
                   base + msg_off, base + func_off);
}

/* Exact equivalent of 0x26adb90 (CG::ResourceBinder::uploadConstants):
 *   rdi = entry, rsi = ctx, rdx = stage_tbl, rcx = bind, r8 = src
 *
 * Callees bridged through bb_guest_call*:
 *   0x26addc0 (alloc_bucket): (ctx + 0xb3e0, &handle, size) -> dst
 *   0x2bbe578 (memcpy PLT):   (dst, src, size)
 *   0x26adf50 (grow):         (entry, ctx)
 *   0x26ae700 (alloc_slot):   (entry) -> slot
 */
static void upload_constants_core(uint8_t *entry, uint8_t *ctx, const uint8_t *stage_tbl,
                                  uint8_t *bind, const void *src) {
    const uint64_t base = g_engine_image_base;
    uint64_t handle = (uint64_t)(uintptr_t)(ctx + 0x10);
    const uint64_t size = (uint64_t)engine_load_u32(bind + 0x2c);

    const uint64_t dst = bb_guest_call3(
        (const void *)(uintptr_t)(base + ENG_UPLOAD_ALLOC_BUCKET_OFFSET),
        (uint64_t)(uintptr_t)(ctx + 0xb3e0),
        (uint64_t)(uintptr_t)&handle,
        size);
    if (!dst) return;

    const uint64_t key = (uint64_t)(uintptr_t)(bind + 0x18);
    bb_guest_call3(
        (const void *)(uintptr_t)(base + ENG_UPLOAD_MEMCPY_PLT_OFFSET),
        dst,
        (uint64_t)(uintptr_t)src,
        size);

    uint8_t *slot = NULL;
    const uint16_t eidx = engine_load_u16(entry + 0x18);
    const uint64_t buckets_addr = engine_load_u64(entry + 0x08);
    const uint8_t *buckets = (const uint8_t *)(uintptr_t)buckets_addr;

    if (buckets != NULL) {
        if (eidx > 0xfu) {
            const uint32_t count = engine_load_u32(entry + 0x10);
            const uint32_t tail_limit = count ? (((count + 0x7fu) & 0x7fu) + 1u) : 0u;
            for (const uint8_t *bp = buckets;; bp += 8) {
                const uint64_t baddr = engine_load_u64(bp);
                if (!baddr) break;
                const uint32_t limit = engine_load_u64(bp + 8) ? 128u : tail_limit;
                uint8_t *cand = (uint8_t *)(uintptr_t)baddr;
                for (uint32_t i = 0; i < limit; ++i, cand += 16) {
                    if (engine_load_u64(cand) == key) {
                        slot = cand;
                        goto found_slot;
                    }
                }
            }
        } else {
            const uint8_t *cache = (const uint8_t *)(uintptr_t)engine_load_u64(bind + 0x50);
            const uint32_t cached = engine_load_u16(cache + (size_t)eidx * 2u);
            if (cached != 0u) {
                const uint32_t pos = cached - 1u;
                if (pos < engine_load_u32(entry + 0x10)) {
                    const uint64_t baddr = engine_load_u64(buckets + (size_t)(pos >> 7) * 8u);
                    const uint64_t caddr = baddr + ((size_t)(pos & 0x7fu) << 4);
                    if (caddr != 0u) {
                        slot = (uint8_t *)(uintptr_t)caddr;
                        if (engine_load_u64(slot) == key) {
                            goto found_slot;
                        }
                        slot = NULL;
                    }
                }
            }
        }
    }

    if (engine_load_u32(entry + 0x10) == 0xffffu) {
        bb_guest_call2((const void *)(uintptr_t)(base + ENG_UPLOAD_GROW_OFFSET),
                       (uint64_t)(uintptr_t)entry,
                       (uint64_t)(uintptr_t)ctx);
    }

    const uint64_t new_slot = bb_guest_call1(
        (const void *)(uintptr_t)(base + ENG_UPLOAD_ALLOC_SLOT_OFFSET),
        (uint64_t)(uintptr_t)entry);
    if (!new_slot) return;

    slot = (uint8_t *)(uintptr_t)new_slot;
    engine_store_u64(slot, key);
    const uint16_t eidx_post = engine_load_u16(entry + 0x18);
    if (eidx_post <= 0xfu) {
        uint8_t *cache = (uint8_t *)(uintptr_t)engine_load_u64(bind + 0x50);
        engine_store_u16(cache + (size_t)eidx_post * 2u, engine_load_u16(entry + 0x10));
    }

found_slot:
    engine_store_u64(slot + 0x08, dst);

    const uint32_t mask = engine_load_u32(bind + 0x44);
    uint32_t hi = mask >> 16;
    const uint32_t lo = mask & 0xffffu;
    while (hi) {
        const uint32_t s = (uint32_t)__builtin_ctz(hi);
        hi &= ~(1u << s);
        uint8_t *dirty = ctx + (size_t)s * 0x640u + 0x78u;
        const uint8_t *stage = stage_tbl + (size_t)s * 0x4f8u + 0xa18u;
        uint64_t bits = lo;
        do {
            const uint32_t b = bits ? (uint32_t)__builtin_ctzll(bits) : 64u;
            if (engine_load_u64(stage + (size_t)b * 8u) == (uint64_t)(uintptr_t)bind) {
                const uint64_t prev = engine_load_u64(dirty);
                engine_store_u64(dirty, prev | (1ull << ((b + 16u) & 63u)));
            }
            bits -= 1ull << (b & 63u);
        } while (bits);
    }
}

/* Exact equivalent of 0xbdbe90 (Yebis GPUPostEffect::GetDepthConversionFactor). */
static int32_t yebis_factor_core(uint8_t *self, float *out_factor,
                                 int32_t src_fmt, int32_t dst_fmt,
                                 float store_scale, float store_offset) {
    const uint64_t dirty_fn = g_engine_image_base + ENG_YEBIS_UPDATE_DIRTY_OFFSET;

    if (src_fmt == 6) src_fmt = engine_load_i32(self + 0x454);
    if (dst_fmt == 6) dst_fmt = engine_load_i32(self + 0x454);

    if (out_factor == NULL) {
        engine_yebis_assert(ENG_STR_ASSERT_OUT_NULL_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }
    if (src_fmt == 7) {
        engine_yebis_assert(ENG_STR_ASSERT_SRC_VIEW_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }
    if (dst_fmt == 7) {
        engine_yebis_assert(ENG_STR_ASSERT_DST_VIEW_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }
    if ((uint32_t)src_fmt >= 4u) {
        engine_yebis_assert(ENG_STR_ASSERT_SRC_RANGE_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }
    if ((uint32_t)dst_fmt >= 4u) {
        engine_yebis_assert(ENG_STR_ASSERT_DST_RANGE_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }

    if (self[0x6d5] != 0u) {
        bb_guest_call1((const void *)(uintptr_t)dirty_fn, (uint64_t)(uintptr_t)self);
    }

    float scale = 1.0f;
    float offset = 0.0f;

    if (src_fmt != dst_fmt) {
        const int32_t lo = (src_fmt <= dst_fmt) ? src_fmt : dst_fmt;
        const int32_t hi = (src_fmt >= dst_fmt) ? src_fmt : dst_fmt;
        int inv = 0;
        if (lo == dst_fmt) {
            if (hi != src_fmt) {
                engine_yebis_assert(ENG_STR_ASSERT_INV_SRC_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
            }
            inv = 1;
            if (hi == dst_fmt) {
                engine_yebis_assert(ENG_STR_ASSERT_INV_DST_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
            }
        }

        const float znear = engine_load_f32(self + 0x57c);
        const float zfar = engine_load_f32(self + 0x580);
        if (self[0x6d5] != 0u) {
            bb_guest_call1((const void *)(uintptr_t)dirty_fn, (uint64_t)(uintptr_t)self);
        }

        if (lo <= 0 && hi > 0) {
            const float c60 = engine_load_f32(self + 0xc60);
            scale = ((zfar - znear) * c60) / (znear * zfar);
            const float base_off = 1.0f - (c60 / znear);
            offset = (scale * 0.0f) + base_off;
        }
        if (lo <= 1 && hi >= 2) {
            const float c50 = engine_load_f32(self + 0xc50);
            scale = scale * c50;
            offset = (offset * c50) + engine_load_f32(self + 0xc54);
        }
        if (lo <= 2 && hi >= 3) {
            const float c58 = engine_load_f32(self + 0xc58);
            const float tmp = (offset * c58) + engine_load_f32(self + 0xc5c);
            if (self[0x6d5] != 0u) {
                bb_guest_call1((const void *)(uintptr_t)dirty_fn, (uint64_t)(uintptr_t)self);
            }
            const float s_mul = scale * c58;
            float dscale = 0.0f;
            if (self[0xc4c] != 0u) {
                const uint8_t *dof = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x128);
                dscale = engine_load_f32(dof + 0x1b0);
            }
            scale = s_mul * dscale;
            offset = (tmp * dscale) + 0.0f;
        }
        if (inv) {
            offset = engine_neg_f32(offset) / scale;
            scale = 1.0f / scale;
        }
    }

    if (store_scale == 0.0f) {
        engine_yebis_assert(ENG_STR_ASSERT_SCALE_ZERO_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }

    if (!(store_scale == 1.0f && store_offset == 0.0f)) {
        const float s_inv = 1.0f / store_scale;
        const float o_div = store_offset / store_scale;
        offset = offset - (scale * o_div);
        scale = scale * s_inv;
    }

    out_factor[0] = scale;
    out_factor[1] = offset;
    out_factor[2] = 1.0f / scale;
    out_factor[3] = engine_neg_f32(offset) / scale;

    if (self[0xc4b] != 0u && self[0xc4c] != 0u) {
        if (!(engine_load_f32(self + 0xc60) == engine_load_f32(self + 0x6d8))) {
            engine_yebis_assert(ENG_STR_ASSERT_BASE_DIST_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
        }
        const uint8_t *dof = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x128);
        if (!(engine_load_f32(self + 0xc50) == engine_load_f32(dof + 0x1b4) &&
              engine_load_f32(self + 0xc54) == engine_load_f32(dof + 0x1b8) &&
              engine_load_f32(self + 0xc58) == engine_load_f32(dof + 0x1bc) &&
              engine_load_f32(self + 0xc5c) == engine_load_f32(dof + 0x1c0))) {
            engine_yebis_assert(ENG_STR_ASSERT_SCALE_OFF_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
        }
    }

    return 0;
}

/* Exact equivalent of 0xbb2dc0 (Yebis depth value conversion wrapper). */
static float yebis_wrap_core(int32_t src_fmt, int32_t dst_fmt, float val) {
    const uint64_t global_slot = g_engine_image_base + ENG_YEBIS_GLOBAL_PTR_OFFSET;
    uint8_t *self = (uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)global_slot);

    if (src_fmt == 7) {
        const float znear = engine_load_f32(self + 0x57c);
        const float zfar = engine_load_f32(self + 0x580);
        const float num = zfar * (val - znear);
        const float den = zfar - znear;
        val = (num / den) / val;
        src_fmt = 0;
    }

    const int32_t dst_adj = (dst_fmt == 7) ? 0 : dst_fmt;
    float d_factor[2] = {1.0f, 0.0f};
    float s_factor[2] = {1.0f, 0.0f};

    if (engine_load_u64(self + 0x448) != 0u || engine_load_u64(self + 0x50) != 0u) {
        uint8_t *next = self;
        if (engine_load_i32(self + 0x450) == 8) {
            engine_yebis_assert(ENG_STR_IS_DEPTH_SRC_OFFSET, ENG_STR_IS_DEPTH_FUNC_OFFSET);
            next = (uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)global_slot);
        }
        d_factor[0] = engine_load_f32(self + 0x458);
        d_factor[1] = engine_load_f32(self + 0x45c);
        s_factor[0] = engine_load_f32(self + 0x460);
        s_factor[1] = engine_load_f32(self + 0x464);
        self = next;
    }

    float conv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t rc = 0;
    if (g_has_yebis_factor) {
        rc = yebis_factor_core(self, conv, src_fmt, dst_adj, 1.0f, 0.0f);
    } else {
        const uint64_t gpr[6] = {
            (uint64_t)(uintptr_t)self,
            (uint64_t)(uintptr_t)conv,
            (uint64_t)(uint32_t)src_fmt,
            (uint64_t)(uint32_t)dst_adj,
            0u, 0u
        };
        uint8_t xmm[8][16];
        memset(xmm, 0, sizeof(xmm));
        const float one = 1.0f;
        memcpy(xmm[0], &one, sizeof(one));
        uint64_t out_gpr[2] = {0u, 0u};
        uint8_t out_xmm[2][16];
        memset(out_xmm, 0, sizeof(out_xmm));
        bbcpu_call_full(g_engine_image_base + ENG_YEBIS_FACTOR_OFFSET, gpr, xmm, out_gpr, out_xmm);
        rc = (int32_t)out_gpr[0];
    }

    if (rc >= 0) {
        if (src_fmt == 6 && !(s_factor[0] == 1.0f && s_factor[1] == 0.0f)) {
            conv[1] = (s_factor[1] * conv[0]) + conv[1];
            conv[0] = s_factor[0] * conv[0];
        }
        if (dst_adj == 6 && !(d_factor[0] == 1.0f && d_factor[1] == 0.0f)) {
            const float c0 = d_factor[0] * conv[0];
            const float c1 = d_factor[1] + (d_factor[0] * conv[1]);
            conv[0] = c0;
            conv[1] = c1;
        }
    }

    float res = conv[1] + (val * conv[0]);
    if (dst_fmt == 7) {
        const uint8_t *cur = (const uint8_t *)(uintptr_t)engine_load_u64(
            (const uint8_t *)(uintptr_t)global_slot);
        const float znear = engine_load_f32(cur + 0x57c);
        const float zfar = engine_load_f32(cur + 0x580);
        res = engine_neg_f32(znear * zfar) / ((res * (zfar - znear)) - zfar);
    }
    return res;
}

static ABI void native_upload_constants(void *entry, void *ctx, const void *stage_tbl,
                                        void *bind, const void *src) {
    atomic_fetch_add_explicit(&g_upload_const_calls, 1u, memory_order_relaxed);
    upload_constants_core((uint8_t *)entry, (uint8_t *)ctx, (const uint8_t *)stage_tbl,
                          (uint8_t *)bind, src);
}

static void native_upload_constants_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    atomic_fetch_add_explicit(&g_upload_const_calls, 1u, memory_order_relaxed);
    upload_constants_core((uint8_t *)(uintptr_t)regs->r[7],
                          (uint8_t *)(uintptr_t)regs->r[6],
                          (const uint8_t *)(uintptr_t)regs->r[2],
                          (uint8_t *)(uintptr_t)regs->r[1],
                          (const void *)(uintptr_t)regs->r[8]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI float native_yebis_wrap(void *unused, int32_t src_fmt, int32_t dst_fmt, float val) {
    (void)unused;
    atomic_fetch_add_explicit(&g_yebis_wrap_calls, 1u, memory_order_relaxed);
    return yebis_wrap_core(src_fmt, dst_fmt, val);
}

static void native_yebis_wrap_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    atomic_fetch_add_explicit(&g_yebis_wrap_calls, 1u, memory_order_relaxed);
    const float val = engine_rc_get_xmm_f32(cpu, BBCPU_OFF_V0_F0);
    const float res = yebis_wrap_core((int32_t)regs->r[6], (int32_t)regs->r[2], val);
    engine_rc_set_xmm0_f32(cpu, res);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI int32_t native_yebis_factor(void *self, float *out_factor,
                                       int32_t src_fmt, int32_t dst_fmt,
                                       float store_scale, float store_offset) {
    atomic_fetch_add_explicit(&g_yebis_factor_calls, 1u, memory_order_relaxed);
    return yebis_factor_core((uint8_t *)self, out_factor, src_fmt, dst_fmt,
                             store_scale, store_offset);
}

static void native_yebis_factor_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    atomic_fetch_add_explicit(&g_yebis_factor_calls, 1u, memory_order_relaxed);
    const float store_scale = engine_rc_get_xmm_f32(cpu, BBCPU_OFF_V0_F0);
    const float store_offset = engine_rc_get_xmm_f32(cpu, BBCPU_OFF_V1_F0);
    regs->r[0] = (uint64_t)(int64_t)yebis_factor_core(
        (uint8_t *)(uintptr_t)regs->r[7],
        (float *)(uintptr_t)regs->r[6],
        (int32_t)regs->r[2],
        (int32_t)regs->r[1],
        store_scale,
        store_offset);
    regs->rip = engine_pop_ret_rc(regs);
}

static int engine_install_one(uint64_t image_base, uint32_t offset, uint32_t size,
                              uint64_t expected_hash, const void *native_fn, BbNativeRc rc_fn) {
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + offset);
    if (engine_fnv1a_64(code, size) != expected_hash) return 0;
    bbcpu_set_native(image_base + offset, native_fn);
    bbcpu_set_native_rc(image_base + offset, rc_fn);
    bbcpu_recomp_exclude(image_base + offset, size);
    return 1;
}

static int engine_native_enabled(void) {
    if (!bbcpu_enabled()) return 0;
    const char *env = getenv("BB_NATIVE_ENGINE");
    return !(env && *env == '0');
}

void runtime_engine_native_load(uint64_t image_base) {
    if (!engine_native_enabled()) return;
    g_engine_image_base = image_base;

    const int uc = engine_install_one(image_base, ENG_UPLOAD_CONST_OFFSET, ENG_UPLOAD_CONST_SIZE,
                                      ENG_UPLOAD_CONST_FNV1A,
                                      (const void *)native_upload_constants,
                                      native_upload_constants_rc);
    const int yf = engine_install_one(image_base, ENG_YEBIS_FACTOR_OFFSET, ENG_YEBIS_FACTOR_SIZE,
                                      ENG_YEBIS_FACTOR_FNV1A,
                                      (const void *)native_yebis_factor,
                                      native_yebis_factor_rc);
    g_has_yebis_factor = yf;
    const int yw = engine_install_one(image_base, ENG_YEBIS_WRAP_OFFSET, ENG_YEBIS_WRAP_SIZE,
                                      ENG_YEBIS_WRAP_FNV1A,
                                      (const void *)native_yebis_wrap,
                                      native_yebis_wrap_rc);

    if (!uc) printf("Engine native: unexpected uploadConstants (0x26adb90), left to the game\n");
    if (!yw) printf("Engine native: unexpected yebisWrap (0xbb2dc0), left to the game\n");
    if (!yf) printf("Engine native: unexpected yebisFactor (0xbdbe90), left to the game\n");
    if (uc || yw || yf) {
        g_engine_enabled = 1;
        printf("Engine native: %d of 3 kernels enabled "
               "(uploadConstants=%d, yebisWrap=%d, yebisFactor=%d; 0x1d6f9d0 left to recomp)\n",
               uc + yw + yf, uc, yw, yf);
    }
}

void runtime_engine_native_report(void) {
    if (!g_engine_enabled) return;
    const uint64_t uc = atomic_load_explicit(&g_upload_const_calls, memory_order_relaxed);
    const uint64_t yw = atomic_load_explicit(&g_yebis_wrap_calls, memory_order_relaxed);
    const uint64_t yf = atomic_load_explicit(&g_yebis_factor_calls, memory_order_relaxed);
    printf("Engine native: uploadConstants=%llu, yebisWrap=%llu, yebisFactor=%llu\n",
           (unsigned long long)uc, (unsigned long long)yw, (unsigned long long)yf);
}

#ifdef BB_ENGINE_NATIVE_TEST_EXPORTS
void runtime_engine_native_set_test_base(uint64_t image_base, int has_yebis_factor) {
    g_engine_image_base = image_base;
    g_has_yebis_factor = has_yebis_factor;
}

void runtime_engine_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                          uint64_t *out_offsets, size_t *out_sizes,
                                          int max_count, int *out_count) {
    struct Entry {
        uint64_t offset;
        size_t size;
        const void *native_fn;
        BbNativeRc rc_fn;
    };
    const struct Entry entries[3] = {
        {ENG_UPLOAD_CONST_OFFSET, ENG_UPLOAD_CONST_SIZE,
         (const void *)native_upload_constants, native_upload_constants_rc},
        {ENG_YEBIS_WRAP_OFFSET, ENG_YEBIS_WRAP_SIZE,
         (const void *)native_yebis_wrap, native_yebis_wrap_rc},
        {ENG_YEBIS_FACTOR_OFFSET, ENG_YEBIS_FACTOR_SIZE,
         (const void *)native_yebis_factor, native_yebis_factor_rc},
    };
    const int n = max_count < 3 ? max_count : 3;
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
void runtime_engine_native_load(uint64_t image_base) { (void)image_base; }
void runtime_engine_native_report(void) {}
#endif
