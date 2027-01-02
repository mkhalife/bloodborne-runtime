/* Native ARM64/NEON port for Havok contact constraint solver:
 *
 *   0x11a7100 (0x27f4 B, 10228 B): hknp ContactConstraintSolver::solveJacobians
 *
 * Inlines the three chunked-stream iterator helpers:
 *   0x10c0070 (0x33 B, 51 B): stream iterator init
 *   0x10c00b0 (0x54 B, 84 B): stream iterator advance (with prefetch)
 *   0x10c0460 (0x46 B, 70 B): stream iterator advance (no prefetch)
 *
 * Bridges the one-time license gate (0x11ae440) when *(uint8_t*)(image_base + 0x54b9d50) == 0
 * and the three cold listener callbacks ([vt+0x48], [vt+0x28], and [vt+0x40] with xmm0 via
 * bbcpu_call_full).
 *
 * Floating-point semantics match bbcpu and the recompiled runtime:
 *   - STDC FP_CONTRACT OFF so multiply+add/sub never fuse.
 *   - vrcpps: exact 1.0f / x.
 *   - vrsqrtps: exact 1.0f / sqrtf(x).
 *   - vhaddps horizontal reduction: (x + y) + z.
 *   - vmaxps/vminps: (a > b) ? a : b and (a < b) ? a : b (matching SSE NaN and signed-zero rules).
 *
 * BB_NATIVE_HAVOK=1 enables the hash-verified replacement (default 0). */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BB_HK_CONTACT_NEON 1
#else
#define BB_HK_CONTACT_NEON 0
#endif

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU

enum {
    HK_CONTACT_SOLVE_OFFSET = 0x11a7100u,
    HK_CONTACT_SOLVE_SIZE = 10228u,

    HK_STREAM_INIT_OFFSET = 0x10c0070u,
    HK_STREAM_INIT_SIZE = 51u,

    HK_STREAM_NEXT_PREF_OFFSET = 0x10c00b0u,
    HK_STREAM_NEXT_PREF_SIZE = 84u,

    HK_STREAM_NEXT_OFFSET = 0x10c0460u,
    HK_STREAM_NEXT_SIZE = 70u,

    HK_CONTACT_LICENSE_FLAG_OFFSET = 0x54b9d50u,
    HK_CONTACT_LICENSE_INIT_OFFSET = 0x11ae440u,
};

static const uint64_t HK_CONTACT_SOLVE_FNV1A = 0x96cfcf43a4171264ull;
static const uint64_t HK_STREAM_INIT_FNV1A = 0x182c700859d9f84cull;
static const uint64_t HK_STREAM_NEXT_PREF_FNV1A = 0x0dfa9671277e244dull;
static const uint64_t HK_STREAM_NEXT_FNV1A = 0x0e8704ecd2bc5d03ull;

/* Offset table at 0x48d97b0 indexed by schema[0x03] (friction mode 0..4). */
static const uint32_t HK_FRICTION_SCHEMA_OFF[5] = {0u, 0u, 0u, 0x90u, 0x90u};

/* Constants matching 0x2bd5250 + {0x1c0, 0x030, 0x0b0, 0x120, 0x190}. */
static const float HK_ONE_OVER_255 = 0.003921568859368563f; /* 0x3b808081 */
static const float HK_ONE = 1.0f;                           /* 0x3f800000 */
static const float HK_FIFTEEN = 15.0f;                      /* 0x41700000 */
static const float HK_HALF = 0.5f;                          /* 0x3f000000 */
static const float HK_ONE_OVER_15 = 0.06666667014360428f;   /* 0x3d888889 */
static const uint32_t HK_MAX_SAFE_BITS = 0x5f7ffff0u;       /* 0x48d96b0 */

static uint64_t g_contact_image_base = 0;
static int g_contact_installed = 0;

#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
static uint8_t *g_test_license_flag_ptr = NULL;
#endif

typedef float HkContactVec4 __attribute__((vector_size(16)));

typedef struct {
    const uint8_t *chunk;
    uint8_t *ptr;
    int32_t remaining;
    int32_t left_in_chunk;
} HkChunkStreamIter;

static uint64_t hk_contact_fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

static inline uint64_t hk_contact_pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static inline uint16_t hk_load_u16(const uint8_t *p) {
    uint16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t hk_load_u32(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int32_t hk_load_i32(const uint8_t *p) {
    int32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t hk_load_u64(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float hk_load_f32(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void hk_store_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hk_store_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hk_store_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hk_store_f32(uint8_t *p, float v) { memcpy(p, &v, sizeof(v)); }

static inline float hk_bits_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t hk_f32_to_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline HkContactVec4 hk_v4_bcast(float s) {
    return (HkContactVec4){s, s, s, s};
}

static inline HkContactVec4 hk_v4_load(const uint8_t *p) {
    HkContactVec4 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline HkContactVec4 hk_v4_load_xyz0(const uint8_t *p) {
    float xyz[3];
    memcpy(xyz, p, sizeof(xyz));
    return (HkContactVec4){xyz[0], xyz[1], xyz[2], 0.0f};
}

static inline void hk_v4_store_lin_ang(uint8_t *body, HkContactVec4 lin, HkContactVec4 ang) {
    float out[6] = {lin[0], lin[1], lin[2], ang[0], ang[1], ang[2]};
    memcpy(body, out, sizeof(out));
}

/* Matches vpunpckhwd/vpunpcklwd with zero vector: each 16-bit lane becomes the upper half
 * of a 32-bit float (lower 16 bits zeroed). */
static inline HkContactVec4 hk_v4_unpack_bf16(const uint8_t *p) {
    return (HkContactVec4){
        hk_bits_to_f32((uint32_t)hk_load_u16(p + 0u) << 16),
        hk_bits_to_f32((uint32_t)hk_load_u16(p + 2u) << 16),
        hk_bits_to_f32((uint32_t)hk_load_u16(p + 4u) << 16),
        hk_bits_to_f32((uint32_t)hk_load_u16(p + 6u) << 16),
    };
}

static inline float hk_sse_maxss(float a, float b) {
    return (a > b) ? a : b;
}

static inline float hk_sse_minss(float a, float b) {
    return (a < b) ? a : b;
}

static inline float hk_v4_hadd3(HkContactVec4 v) {
    return (v[0] + v[1]) + v[2];
}

static inline float hk_sign_xor_max(float x) {
    const uint32_t sign = hk_f32_to_bits(x) & 0x80000000u;
    return hk_bits_to_f32(sign ^ HK_MAX_SAFE_BITS);
}

static inline uint32_t hk_extra_bytes_from_b4(uint8_t b4) {
    if (b4 == 0u) return 0u;
    uint32_t size = ((uint32_t)(b4 & 1u) << 4) + ((uint32_t)(b4 & 2u) << 3);
    if ((b4 & 0x1cu) != 0u) size += 16u;
    return size + 16u;
}

static inline void hk_stream_init(HkChunkStreamIter *it, const uint8_t *stream) {
    const uint32_t total = hk_load_u32(stream + 0x0cu);
    if (total == 0u) {
        it->ptr = NULL;
        return;
    }
    const uint8_t *head = (const uint8_t *)(uintptr_t)hk_load_u64(stream + 0x00u);
    it->chunk = head;
    const uint16_t start_off = hk_load_u16(stream + 0x08u);
    it->ptr = (uint8_t *)(uintptr_t)(head + start_off + 0x20u);
    const uint16_t first_count = hk_load_u16(stream + 0x0au);
    it->remaining = (int32_t)(total - first_count);
    it->left_in_chunk = (int32_t)first_count;
    if (first_count == 0u) {
        it->ptr = NULL;
    }
}

static inline uint8_t *hk_stream_next(HkChunkStreamIter *it) {
    if (!it->chunk) {
        it->ptr = NULL;
        return NULL;
    }
    const uint8_t *next = (const uint8_t *)(uintptr_t)hk_load_u64(it->chunk + 0x08u);
    it->chunk = next;
    if (!next) {
        it->ptr = NULL;
        return NULL;
    }
    const int32_t avail = (int32_t)hk_load_u16(next + 0x00u);
    const int32_t rem = it->remaining;
    const int32_t take = (avail < rem) ? avail : rem;
    if (take <= 0) {
        it->ptr = NULL;
        return NULL;
    }
    it->left_in_chunk = take;
    it->remaining = rem - take;
    it->ptr = (uint8_t *)(uintptr_t)(next + 0x20u);
    return it->ptr;
}

static inline void hk_stream_advance(HkChunkStreamIter *it, uint32_t byte_stride) {
    const int32_t left = it->left_in_chunk - 1;
    it->left_in_chunk = left;
    if (left > 0) {
        it->ptr += byte_stride;
    } else {
        (void)hk_stream_next(it);
    }
}

static inline uint64_t hk_call_abi(BbCpu *cpu, uintptr_t fn, int count, const uint64_t *args) {
    if (cpu != NULL) {
        return bbcpu_call_abi_cpu(cpu, fn, count, args);
    }
    return bbcpu_call_abi(fn, count, args);
}

static void solve_contact_manifold(
    int is_two_body,
    int has_clamp,
    const uint8_t *schema,
    uint8_t *imp_ptr,
    uint8_t *vels[2],
    const uint8_t *step_info,
    int32_t *out_max_imp_exceeded,
    float *out_raw_imp_sum,
    float *out_clamped_imp_sum
) {
    const uint8_t b1 = schema[0x01u];
    const uint8_t num_points = schema[0x02u];
    const uint8_t fric_mode = schema[0x03u];
    const uint8_t b4 = schema[0x04u];
    const uint8_t allow_neg_imp = (uint8_t)((b1 >> 2) & 1u);
    const uint8_t resolve_loop = (uint8_t)(b1 & 2u);
    const uint32_t fric_off = (fric_mode < 5u) ? HK_FRICTION_SCHEMA_OFF[fric_mode] : 0u;
    const uint32_t pts_bytes = (uint32_t)num_points << 5;

    int32_t max_imp_exceeded = 0;
    float raw_imp_sum = 0.0f;
    float clamped_imp_sum = 0.0f;
    float max_imp = 0.0f;
    float clamp_floor = 0.0f;

    if (has_clamp) {
        max_imp = hk_load_f32(schema + 0x18u);
        clamp_floor = max_imp * (HK_ONE_OVER_255 * (float)schema[0x06u]);
    }

    const uint32_t idx_a = (uint32_t)(b1 & 1u);
    uint8_t *body_a = vels[idx_a] + ((uint64_t)hk_load_u32(schema + 0x10u) << 5);
    HkContactVec4 lin_a = hk_v4_load(body_a);
    HkContactVec4 ang_a = hk_v4_load_xyz0(body_a + 0x0cu);
    HkContactVec4 inv_a = hk_v4_unpack_bf16(body_a + 0x18u);

    uint8_t *body_b = NULL;
    HkContactVec4 lin_b = hk_v4_bcast(0.0f);
    HkContactVec4 ang_b = hk_v4_bcast(0.0f);
    HkContactVec4 inv_b = hk_v4_bcast(0.0f);

    if (is_two_body) {
        const uint32_t idx_b = idx_a ^ 1u;
        body_b = vels[idx_b] + ((uint64_t)hk_load_u32(schema + 0x14u) << 5);
        lin_b = hk_v4_load(body_b);
        ang_b = hk_v4_load_xyz0(body_b + 0x0cu);
        inv_b = hk_v4_unpack_bf16(body_b + 0x18u);
    }

    if ((b4 & 1u) != 0u) {
        const uint32_t base_off = pts_bytes + fric_off + 0x40u;
        const uint8_t b4_ext = schema[base_off + 0x04u];
        const uint32_t scale_off = base_off + (b4_ext != 0u ? 16u : 0u) +
                                   ((uint32_t)(b4_ext & 2u) << 3);
        inv_a *= hk_v4_unpack_bf16(schema + scale_off);
        if (is_two_body) {
            inv_b *= hk_v4_unpack_bf16(schema + scale_off + 8u);
        }
    }

    const HkContactVec4 normal_vec = hk_v4_load(schema + 0x20u);
    const uint8_t *pt_base = schema + 0x40u;
    float total_normal_imp = 0.0f;

    /* Initial normal contact-point pass. */
    for (uint32_t k = 0; k < num_points; ++k) {
        const uint8_t *pt = pt_base + ((size_t)k << 5);
        const HkContactVec4 j_a = hk_v4_load(pt + 0x00u);
        const HkContactVec4 j_b = hk_v4_load(pt + 0x10u);

        HkContactVec4 sum;
        if (is_two_body) {
            const HkContactVec4 rel_lin = lin_a - lin_b;
            sum = (normal_vec * rel_lin) + ((ang_a * j_a) + (ang_b * j_b));
        } else {
            sum = (normal_vec * lin_a) + (ang_a * j_a);
        }
        const float rhs = j_b[3] - hk_v4_hadd3(sum);
        const float old_imp = hk_load_f32(imp_ptr + 4u * (k + 1u));
        if (hk_sse_maxss(old_imp, rhs) > 0.0f) {
            float d_imp = j_a[3] * rhs;
            const float min_bound = allow_neg_imp ? (0.0f - old_imp) : 0.0f;
            d_imp = hk_sse_maxss(min_bound, d_imp);
            if (has_clamp) {
                if (d_imp > max_imp) max_imp_exceeded |= 1;
                const float clamped = (max_imp < d_imp) ? clamp_floor : d_imp;
                raw_imp_sum += d_imp;
                clamped_imp_sum += clamped;
                d_imp = clamped;
            }
            hk_store_f32(imp_ptr + 4u * (k + 1u), old_imp + d_imp);
            const HkContactVec4 imp_a = inv_a * hk_v4_bcast(d_imp);
            lin_a += normal_vec * hk_v4_bcast(imp_a[3]);
            ang_a += imp_a * j_a;
            if (is_two_body) {
                const HkContactVec4 imp_b = inv_b * hk_v4_bcast(d_imp);
                lin_b -= normal_vec * hk_v4_bcast(imp_b[3]);
                ang_b += imp_b * j_b;
            }
            total_normal_imp += d_imp;
        }
    }

    /* Friction solver (modes 1..4; mode 0 skips). */
    if (fric_mode != 0u) {
        const uint8_t *fp = pt_base + pts_bytes;
        const float max_fric = (fric_mode == 4u)
            ? (total_normal_imp * hk_load_f32(fp + 0x8cu))
            : hk_load_f32(fp + 0x84u);

        const HkContactVec4 j0_a = hk_v4_load(fp + 0x00u);
        const HkContactVec4 j0_b = hk_v4_load(fp + 0x10u);
        const HkContactVec4 j0_c = is_two_body ? hk_v4_load(fp + 0x20u) : hk_v4_bcast(0.0f);
        const HkContactVec4 j1_a = hk_v4_load(fp + 0x30u);
        const HkContactVec4 j1_b = hk_v4_load(fp + 0x40u);
        const HkContactVec4 j1_c = is_two_body ? hk_v4_load(fp + 0x50u) : hk_v4_bcast(0.0f);
        const HkContactVec4 jt_a = hk_v4_load(fp + 0x60u);
        const HkContactVec4 jt_b = is_two_body ? hk_v4_load(fp + 0x70u) : hk_v4_bcast(0.0f);
        const float inv_eff0 = hk_load_f32(fp + 0x2cu);
        const float inv_eff1 = hk_load_f32(fp + 0x5cu);
        const float jt_b_w = hk_load_f32(fp + 0x7cu);
        const float cross_coeff = hk_load_f32(fp + 0x80u);
        const float twist_scale = hk_load_f32(fp + 0x88u);

        float ext_bias_x = 0.0f;
        float ext_bias_y = 0.0f;
        float ext_bias_z = 0.0f;
        if ((b4 & 2u) != 0u) {
            uint32_t ext_off = pts_bytes + fric_off + 0x40u;
            if (schema[ext_off + 0x04u] != 0u) ext_off += 16u;
            const HkContactVec4 ext_v = hk_v4_load(schema + ext_off);
            const HkContactVec4 step_v = hk_v4_load(step_info + 0x10u);
            ext_bias_x = ext_v[0] * step_v[0];
            ext_bias_y = ext_v[1] * step_v[1];
            ext_bias_z = ext_v[2] * step_v[2];
        }

        float rhs0, rhs1, rhs_t;
        if (is_two_body) {
            const HkContactVec4 rel_lin = lin_a - lin_b;
            const HkContactVec4 s0 = (rel_lin * j0_a) + ((ang_a * j0_b) + (ang_b * j0_c));
            const HkContactVec4 s1 = (rel_lin * j1_a) + ((ang_a * j1_b) + (ang_b * j1_c));
            const HkContactVec4 st = (ang_a * jt_a) + (ang_b * jt_b);
            rhs0 = (j0_a[3] + ext_bias_x) - hk_v4_hadd3(s0);
            rhs1 = (j1_a[3] + ext_bias_y) - hk_v4_hadd3(s1);
            rhs_t = (jt_b_w + ext_bias_z) - hk_v4_hadd3(st);
        } else {
            const HkContactVec4 s0 = (lin_a * j0_a) + (ang_a * j0_b);
            const HkContactVec4 s1 = (lin_a * j1_a) + (ang_a * j1_b);
            const HkContactVec4 st = ang_a * jt_a;
            rhs0 = (j0_a[3] + ext_bias_x) - hk_v4_hadd3(s0);
            rhs1 = (j1_a[3] + ext_bias_y) - hk_v4_hadd3(s1);
            rhs_t = (jt_b_w + ext_bias_z) - hk_v4_hadd3(st);
        }

        float f0 = (inv_eff0 * rhs0) + (cross_coeff * rhs1);
        float f1 = (inv_eff1 * rhs1) + (cross_coeff * rhs0);
        float ft = jt_a[3] * rhs_t;

        const float max_fric_sq = max_fric * max_fric;
        const float lin_mag_sq = (f0 * f0) + (f1 * f1);
        const float f_norm_sq = (ft * ft) + lin_mag_sq;

        int apply_friction = 1;
        if (!(f_norm_sq > max_fric_sq)) {
            hk_store_f32(imp_ptr, HK_ONE);
        } else if (max_fric == 0.0f || isnan(max_fric)) {
            hk_store_f32(imp_ptr, 0.0f);
            apply_friction = 0;
        } else {
            const float lin_r_sq = HK_HALF * ((rhs0 * rhs0) + (rhs1 * rhs1));
            const float t_denom = rhs_t * twist_scale;
            const float t_denom_sq = t_denom * t_denom;
            const float ratio = (t_denom_sq == 0.0f)
                ? hk_sign_xor_max(lin_r_sq)
                : (lin_r_sq * (1.0f / t_denom_sq));
            const float lin_frac = hk_sse_maxss(hk_sse_minss(ratio, HK_ONE), HK_ONE_OVER_15);
            const float t_frac = hk_sse_maxss(HK_ONE - lin_frac, HK_ONE_OVER_15);

            /* Match bbcpu vrsqrtps: exact 1.0f / sqrtf(lin_mag_sq). */
            const float inv_lin_len = 1.0f / sqrtf(lin_mag_sq);
            const float lin_scale = hk_sse_minss(HK_ONE, (max_fric * lin_frac) * inv_lin_len);

            const float abs_ft = hk_bits_to_f32(hk_f32_to_bits(ft) & 0x7fffffffu);
            const float t_num = max_fric * t_frac;
            const float t_scale_raw = (abs_ft == 0.0f)
                ? hk_sign_xor_max(t_num)
                : (t_num * (1.0f / abs_ft));
            const float t_scale = hk_sse_minss(HK_ONE, t_scale_raw);

            f0 *= lin_scale;
            f1 *= lin_scale;
            ft *= t_scale;

            if ((step_info[0x20u] & 0x02u) != 0u) {
                const float s_min = hk_sse_minss(lin_scale, t_scale);
                const float s_max = hk_sse_maxss(lin_scale, t_scale);
                hk_store_f32(imp_ptr, hk_sse_minss(HK_FIFTEEN * s_min, s_max));
            }
        }

        if (apply_friction) {
            const HkContactVec4 vf0 = hk_v4_bcast(f0);
            const HkContactVec4 vf1 = hk_v4_bcast(f1);
            const HkContactVec4 vft = hk_v4_bcast(ft * twist_scale);

            const HkContactVec4 lin_a_m = hk_v4_bcast(inv_a[3]);
            lin_a += vf0 * (lin_a_m * j0_a);
            ang_a += vf0 * (inv_a * j0_b);
            lin_a += vf1 * (lin_a_m * j1_a);
            ang_a += vf1 * (inv_a * j1_b);
            ang_a += vft * (inv_a * jt_a);

            if (is_two_body) {
                const HkContactVec4 lin_b_m = hk_v4_bcast(inv_b[3]);
                lin_b -= vf0 * (lin_b_m * j0_a);
                ang_b += vf0 * (inv_b * j0_c);
                lin_b -= vf1 * (lin_b_m * j1_a);
                ang_b += vf1 * (inv_b * j1_c);
                ang_b += vft * (inv_b * jt_b);
            }
        }
    }

    /* Inner re-solve micro-iteration loop (up to 16 iterations while max_err >= 1.0f). */
    if (resolve_loop != 0u) {
        int iter = 0;
        for (;;) {
            float max_err = 0.0f;
            for (uint32_t k = 0; k < num_points; ++k) {
                const uint8_t *pt = pt_base + ((size_t)k << 5);
                const HkContactVec4 j_a = hk_v4_load(pt + 0x00u);
                const HkContactVec4 j_b = hk_v4_load(pt + 0x10u);

                HkContactVec4 sum;
                if (is_two_body) {
                    const HkContactVec4 rel_lin = lin_a - lin_b;
                    sum = (normal_vec * rel_lin) + ((ang_a * j_a) + (ang_b * j_b));
                } else {
                    sum = (normal_vec * lin_a) + (ang_a * j_a);
                }
                const float rhs = j_b[3] - hk_v4_hadd3(sum);
                const float old_imp = hk_load_f32(imp_ptr + 4u * (k + 1u));
                if (hk_sse_maxss(old_imp, rhs) > 0.0f) {
                    float d_imp = j_a[3] * rhs;
                    const float min_bound = allow_neg_imp ? (0.0f - old_imp) : 0.0f;
                    d_imp = hk_sse_maxss(min_bound, d_imp);
                    if (has_clamp) {
                        if (d_imp > max_imp) max_imp_exceeded |= 1;
                        const float clamped = (max_imp < d_imp) ? clamp_floor : d_imp;
                        raw_imp_sum += d_imp;
                        clamped_imp_sum += clamped;
                        d_imp = clamped;
                    }
                    hk_store_f32(imp_ptr + 4u * (k + 1u), old_imp + d_imp);
                    const HkContactVec4 imp_a = inv_a * hk_v4_bcast(d_imp);
                    lin_a += normal_vec * hk_v4_bcast(imp_a[3]);
                    ang_a += imp_a * j_a;
                    if (is_two_body) {
                        const HkContactVec4 imp_b = inv_b * hk_v4_bcast(d_imp);
                        lin_b -= normal_vec * hk_v4_bcast(imp_b[3]);
                        ang_b += imp_b * j_b;
                    }
                }
                max_err = hk_sse_maxss(max_err, rhs);
            }
            ++iter;
            if (iter > 15 || !(max_err >= HK_ONE)) break;
        }
    }

    hk_v4_store_lin_ang(body_a, lin_a, ang_a);
    if (is_two_body) {
        hk_v4_store_lin_ang(body_b, lin_b, ang_b);
    }

    *out_max_imp_exceeded = max_imp_exceeded;
    *out_raw_imp_sum = raw_imp_sum;
    *out_clamped_imp_sum = clamped_imp_sum;
}

static void copy_contact_impulse_cache(uint8_t *dst, const uint8_t *src, uint32_t count) {
    uint32_t i = 0;
    const uint32_t vec_end = count & ~15u;
    if (vec_end > 0u) {
        const uintptr_t d_addr = (uintptr_t)dst;
        const uintptr_t s_addr = (uintptr_t)src;
        const uintptr_t byte_len = (uintptr_t)count * 4u;
        const int overlaps = (d_addr < s_addr + byte_len) && (s_addr < d_addr + byte_len);
        if (!overlaps) {
#if BB_HK_CONTACT_NEON
            for (; i < vec_end; i += 16u) {
                const float32x4_t v0 = vld1q_f32((const float *)(src + (size_t)(i + 0u) * 4u));
                const float32x4_t v1 = vld1q_f32((const float *)(src + (size_t)(i + 4u) * 4u));
                const float32x4_t v2 = vld1q_f32((const float *)(src + (size_t)(i + 8u) * 4u));
                const float32x4_t v3 = vld1q_f32((const float *)(src + (size_t)(i + 12u) * 4u));
                vst1q_f32((float *)(dst + (size_t)(i + 0u) * 4u), v0);
                vst1q_f32((float *)(dst + (size_t)(i + 4u) * 4u), v1);
                vst1q_f32((float *)(dst + (size_t)(i + 8u) * 4u), v2);
                vst1q_f32((float *)(dst + (size_t)(i + 12u) * 4u), v3);
            }
#else
            memcpy(dst, src, (size_t)vec_end * 4u);
            i = vec_end;
#endif
        }
    }
    for (; i < count; ++i) {
        hk_store_f32(dst + (size_t)i * 4u, hk_load_f32(src + (size_t)i * 4u));
    }
}

static void *solve_contact_jacobians_core(
    BbCpu *cpu,
    uint8_t *thread_ctx,
    const uint8_t *step_info,
    uint8_t *batch_head,
    uint8_t *vel_array0,
    uint8_t *vel_array1
) {
    /* One-time license gate (skip no-op 0x11ae7e0). */
    uint8_t *license_flag = NULL;
#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
    if (g_test_license_flag_ptr != NULL) {
        license_flag = g_test_license_flag_ptr;
    } else
#endif
    if (g_contact_image_base != 0u) {
        license_flag = (uint8_t *)(uintptr_t)(g_contact_image_base + HK_CONTACT_LICENSE_FLAG_OFFSET);
    }

    if (license_flag != NULL && *license_flag == 0u) {
        const uint64_t args[1] = {(uintptr_t)license_flag};
        (void)hk_call_abi(cpu, (uintptr_t)(g_contact_image_base + HK_CONTACT_LICENSE_INIT_OFFSET),
                          1, args);
        if (*license_flag == 0u) {
            return NULL;
        }
    }

    if (batch_head == NULL) return NULL;

    const uint8_t expected_type = batch_head[0x18u];
    uint8_t *vels[2] = {vel_array0, vel_array1};
    uint8_t *batch = batch_head;

    while (batch != NULL) {
        if (batch[0x18u] != expected_type) {
            return batch;
        }

        HkChunkStreamIter schema_iter;
        HkChunkStreamIter imp_iter;
        memset(&schema_iter, 0, sizeof(schema_iter));
        memset(&imp_iter, 0, sizeof(imp_iter));
        hk_stream_init(&schema_iter, batch + 0x00u);
        hk_stream_init(&imp_iter, batch + 0x20u);

        uint8_t *schema = schema_iter.ptr;
        uint8_t *imp_ptr = imp_iter.ptr;

        while (schema != NULL) {
            uint8_t *contact_cache = (uint8_t *)(uintptr_t)hk_load_u64(schema + 0x38u);
            const uint8_t schema_type = schema[0x00u];
            const uint8_t num_points = schema[0x02u];
            const uint8_t fric_mode = schema[0x03u];
            const uint8_t b4 = schema[0x04u];
            const uint8_t b5 = schema[0x05u];
            const uint8_t step_flags = step_info[0x20u];

            /* Align impulse stream pointer inside its 4 KiB chunk. */
            const int32_t space = (int32_t)((uint32_t)(uintptr_t)imp_iter.chunk + 0x1000u -
                                            (uint32_t)(uintptr_t)imp_ptr);
            const int32_t needed_bytes = (int32_t)num_points * 4 + 4;
            if (space < needed_bytes) {
                const int32_t skip_floats = space / 4;
                const int32_t skip_bytes = skip_floats * 4;
                imp_ptr += skip_bytes;
                imp_iter.ptr = imp_ptr;
                imp_iter.left_in_chunk -= skip_floats;
                if (imp_iter.left_in_chunk <= 0) {
                    imp_ptr = hk_stream_next(&imp_iter);
                }
            }

            if ((step_flags & 0x01u) != 0u) {
                memset(imp_ptr, 0, (size_t)(num_points + 1u) * 4u);
            }

            int32_t max_imp_exceeded = 0;
            float raw_imp_sum = 0.0f;
            float clamped_imp_sum = 0.0f;

            const int should_solve = (b5 == 0u) || (b5 != 3u && (step_flags & 0x02u) != 0u);
            if (!should_solve) {
                const int has_flag2 = (schema_type & 0x02u) != 0u;
                uint8_t saved_schema[64];
                const uint8_t *hdr = schema;
                if (has_flag2) {
                    memcpy(saved_schema, schema, sizeof(saved_schema));
                    hk_stream_advance(&schema_iter, 0x40u);
                    hdr = saved_schema;
                }
                if (has_flag2) {
                    for (uint32_t k = 0; k < num_points; ++k) {
                        hk_stream_advance(&schema_iter, 0x20u);
                    }
                    if (hdr[0x03u] != 0u) {
                        hk_stream_advance(&schema_iter, 0x90u);
                    }
                    if (hdr[0x04u] != 0u) {
                        hk_stream_advance(&schema_iter, hk_extra_bytes_from_b4(hdr[0x04u]));
                    }
                } else {
                    const uint32_t f_off = (hdr[0x03u] < 5u) ? HK_FRICTION_SCHEMA_OFF[hdr[0x03u]] : 0u;
                    const uint32_t stride = ((uint32_t)hdr[0x02u] << 5) + f_off + 0x40u +
                                            hk_extra_bytes_from_b4(hdr[0x04u]);
                    hk_stream_advance(&schema_iter, stride);
                }
            } else {
                switch (schema_type) {
                case 0u:
                    solve_contact_manifold(1, 1, schema, imp_ptr, vels, step_info,
                                           &max_imp_exceeded, &raw_imp_sum, &clamped_imp_sum);
                    break;
                case 1u:
                    solve_contact_manifold(0, 1, schema, imp_ptr, vels, step_info,
                                           &max_imp_exceeded, &raw_imp_sum, &clamped_imp_sum);
                    break;
                case 8u:
                    solve_contact_manifold(1, 0, schema, imp_ptr, vels, step_info,
                                           &max_imp_exceeded, &raw_imp_sum, &clamped_imp_sum);
                    break;
                case 9u:
                    solve_contact_manifold(0, 0, schema, imp_ptr, vels, step_info,
                                           &max_imp_exceeded, &raw_imp_sum, &clamped_imp_sum);
                    break;
                default:
                    /* Unreachable sentinel cases (2..7, 10..13): skip safely and advance. */
                    break;
                }

                const uint32_t f_off = (fric_mode < 5u) ? HK_FRICTION_SCHEMA_OFF[fric_mode] : 0u;
                const uint32_t stride = ((uint32_t)num_points << 5) + f_off + 0x40u +
                                        hk_extra_bytes_from_b4(b4);
                hk_stream_advance(&schema_iter, stride);
            }

            if ((step_flags & 0x02u) != 0u && b5 != 3u) {
                if (b4 >= 4u) {
                    const uint32_t f_off = (fric_mode < 5u) ? HK_FRICTION_SCHEMA_OFF[fric_mode] : 0u;
                    const uint32_t meta_off = ((uint32_t)num_points << 5) + f_off + 0x40u;
                    const uint32_t mat_mask = hk_load_u32(schema + meta_off);

                    _Alignas(16) uint8_t event_info[32];
                    hk_store_u64(event_info + 0x00u, (uintptr_t)schema);
                    hk_store_u64(event_info + 0x08u, (uintptr_t)schema);
                    hk_store_u64(event_info + 0x10u, (uintptr_t)contact_cache);
                    hk_store_u32(event_info + 0x18u, 0u);
                    hk_store_u32(event_info + 0x1cu, (uint32_t)max_imp_exceeded);

                    /* Listener 1: max-impulse-exceeded ([vtable + 0x48], 5 GPR). */
                    if ((b4 & 0x08u) != 0u && max_imp_exceeded != 0) {
                        const uint8_t *world = (const uint8_t *)(uintptr_t)hk_load_u64(thread_ctx + 0x30u);
                        if ((hk_load_u32(world + 0x2a8u) & mat_mask) != 0u) {
                            const int32_t count = hk_load_i32(world + 0x2acu);
                            const uint8_t *entry = world + 0x2b8u;
                            for (int32_t i = 0; i < count; ++i) {
                                if ((hk_load_u32(entry - 0x08u) & mat_mask) != 0u) {
                                    const uint64_t listener = hk_load_u64(entry);
                                    const uint64_t vtable = hk_load_u64((const uint8_t *)(uintptr_t)listener);
                                    const uint64_t fn = hk_load_u64((const uint8_t *)(uintptr_t)(vtable + 0x48u));
                                    const uint64_t args[5] = {
                                        listener,
                                        (uintptr_t)thread_ctx,
                                        (uintptr_t)event_info,
                                        (uintptr_t)&raw_imp_sum,
                                        (uintptr_t)&clamped_imp_sum,
                                    };
                                    (void)hk_call_abi(cpu, (uintptr_t)fn, 5, args);
                                }
                                entry += 0x10u;
                            }
                        }
                    }

                    /* Listener 2: eventStream->enqueueEvent ([vtable + 0x28], 2 GPR). */
                    if ((b4 & 0x10u) != 0u && b5 == 0x02u && max_imp_exceeded != 0) {
                        _Alignas(16) uint8_t evt[32];
                        memset(evt, 0, sizeof(evt));
                        hk_store_u16(evt + 0x00u, 0x0020u);
                        evt[0x02u] = 0x00u;
                        evt[0x03u] = 0x02u;
                        hk_store_u16(evt + 0x04u, 0x0003u);
                        hk_store_u32(evt + 0x08u, hk_load_u32(schema + 0x08u));
                        hk_store_u32(evt + 0x0cu, hk_load_u32(schema + 0x0cu));
                        hk_store_u64(evt + 0x10u, hk_load_u64(event_info + 0x00u));
                        evt[0x18u] = event_info[0x18u];
                        evt[0x19u] = 0x00u;

                        const uint64_t stream = hk_load_u64(thread_ctx + 0x380u);
                        const uint64_t vtable = hk_load_u64((const uint8_t *)(uintptr_t)stream);
                        const uint64_t fn = hk_load_u64((const uint8_t *)(uintptr_t)(vtable + 0x28u));
                        const uint64_t args[2] = {stream, (uintptr_t)evt};
                        (void)hk_call_abi(cpu, (uintptr_t)fn, 2, args);
                    }

                    /* Listener 3: contact-solved ([vtable + 0x40], 4 GPR + xmm0 via bbcpu_call_full). */
                    if ((b4 & 0x04u) != 0u) {
                        const uint8_t *world = (const uint8_t *)(uintptr_t)hk_load_u64(thread_ctx + 0x30u);
                        if ((hk_load_u32(world + 0x220u) & mat_mask) != 0u) {
                            _Alignas(16) uint8_t imp_buf[16];
                            memset(imp_buf, 0, sizeof(imp_buf));
                            switch (num_points) {
                            case 0u:
                                break;
                            case 1u:
                                memcpy(imp_buf, imp_ptr + 4u, 4u);
                                break;
                            case 2u:
                                memcpy(imp_buf, imp_ptr + 4u, 8u);
                                break;
                            case 3u:
                                memcpy(imp_buf, imp_ptr + 4u, 12u);
                                break;
                            default:
                                memcpy(imp_buf, imp_ptr + 4u, 16u);
                                break;
                            }

                            const int32_t count = hk_load_i32(world + 0x224u);
                            const uint8_t *entry = world + 0x230u;
                            for (int32_t i = 0; i < count; ++i) {
                                if ((hk_load_u32(entry - 0x08u) & mat_mask) != 0u) {
                                    const uint64_t listener = hk_load_u64(entry);
                                    const uint64_t vtable = hk_load_u64((const uint8_t *)(uintptr_t)listener);
                                    const uint64_t fn = hk_load_u64((const uint8_t *)(uintptr_t)(vtable + 0x40u));
                                    const uint64_t gpr[6] = {
                                        listener,
                                        (uintptr_t)thread_ctx,
                                        (uintptr_t)event_info,
                                        (uintptr_t)imp_buf,
                                        0u,
                                        0u,
                                    };
                                    uint8_t xmm[8][16];
                                    memset(xmm, 0, sizeof(xmm));
                                    memcpy(xmm[0], imp_ptr, 4u);
                                    uint64_t out_gpr[2] = {0u, 0u};
                                    uint8_t out_xmm[2][16];
                                    memset(out_xmm, 0, sizeof(out_xmm));
                                    bbcpu_call_full((uintptr_t)fn, gpr, xmm, out_gpr, out_xmm);
                                }
                                entry += 0x10u;
                            }
                        }
                    }
                }

                /* Contact impulse cache writeback. */
                if (contact_cache != NULL) {
                    if (num_points != 0u) {
                        const uint32_t b18 = hk_load_u32(contact_cache + 0x18u) & 0x0fu;
                        const uint32_t b16 = (uint32_t)contact_cache[0x16u] << 4;
                        const uint32_t b17 = (uint32_t)(contact_cache[0x17u] & 1u);
                        const uint32_t cache_off =
                            (b17 << 6) + b16 + (((b17 | 0x7eu) + 1u) & (4u * b18 + 0x0fu) & 0x70u);
                        copy_contact_impulse_cache(contact_cache + cache_off, imp_ptr + 4u,
                                                   num_points);
                    }
                    hk_store_u16(contact_cache + 0x20u, hk_load_u16(imp_ptr + 0x02u));
                }
            }

            /* Advance impulse stream iterator. */
            const int32_t adv_bytes = (int32_t)num_points * 4 + 4;
            const int32_t adv_floats = adv_bytes >> 2;
            if (imp_ptr != NULL) {
                imp_ptr += adv_bytes;
                imp_iter.ptr = imp_ptr;
            }
            imp_iter.left_in_chunk -= adv_floats;
            if (imp_iter.left_in_chunk <= 0) {
                imp_ptr = hk_stream_next(&imp_iter);
            }

            schema = schema_iter.ptr;
        }

        batch = (uint8_t *)(uintptr_t)hk_load_u64(batch + 0x10u);
    }

    return NULL;
}

static ABI void *native_havok_solve_contact_jacobians(
    uint64_t unused_rdi,
    uint8_t *thread_ctx,
    uint64_t unused_rdx,
    const uint8_t *step_info,
    uint8_t *batch_head,
    uint8_t *vel_array0,
    uint8_t *vel_array1
) {
    (void)unused_rdi;
    (void)unused_rdx;
    return solve_contact_jacobians_core(NULL, thread_ctx, step_info, batch_head,
                                        vel_array0, vel_array1);
}

static void native_havok_solve_contact_jacobians_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    /* Read 7th stack argument BEFORE popping return address. */
    uint8_t *vel_array1 = (uint8_t *)(uintptr_t)hk_load_u64(
        (const uint8_t *)(uintptr_t)(regs->r[4] + 8u));
    regs->r[0] = (uintptr_t)solve_contact_jacobians_core(
        cpu,
        (uint8_t *)(uintptr_t)regs->r[6],
        (const uint8_t *)(uintptr_t)regs->r[1],
        (uint8_t *)(uintptr_t)regs->r[8],
        (uint8_t *)(uintptr_t)regs->r[9],
        vel_array1);
    regs->rip = hk_contact_pop_ret_rc(regs);
}

static int havok_contact_native_enabled(void) {
    if (!bbcpu_enabled()) return 0;
    const char *env = getenv("BB_NATIVE_HAVOK");
    return env && *env == '1';
}

void runtime_havok_contact_native_load(uint64_t image_base) {
    g_contact_installed = 0;
    if (!havok_contact_native_enabled()) return;
    g_contact_image_base = image_base;

    const uint64_t h_solver = hk_contact_fnv1a_64(
        (const uint8_t *)(uintptr_t)(image_base + HK_CONTACT_SOLVE_OFFSET),
        HK_CONTACT_SOLVE_SIZE);
    const uint64_t h_init = hk_contact_fnv1a_64(
        (const uint8_t *)(uintptr_t)(image_base + HK_STREAM_INIT_OFFSET),
        HK_STREAM_INIT_SIZE);
    const uint64_t h_next_pref = hk_contact_fnv1a_64(
        (const uint8_t *)(uintptr_t)(image_base + HK_STREAM_NEXT_PREF_OFFSET),
        HK_STREAM_NEXT_PREF_SIZE);
    const uint64_t h_next = hk_contact_fnv1a_64(
        (const uint8_t *)(uintptr_t)(image_base + HK_STREAM_NEXT_OFFSET),
        HK_STREAM_NEXT_SIZE);

    if (h_solver != HK_CONTACT_SOLVE_FNV1A ||
        h_init != HK_STREAM_INIT_FNV1A ||
        h_next_pref != HK_STREAM_NEXT_PREF_FNV1A ||
        h_next != HK_STREAM_NEXT_FNV1A) {
        printf("Havok contact native: unexpected code hash, left to the game\n");
        return;
    }

    bbcpu_set_native(image_base + HK_CONTACT_SOLVE_OFFSET,
                     (const void *)native_havok_solve_contact_jacobians);
    bbcpu_set_native_rc(image_base + HK_CONTACT_SOLVE_OFFSET,
                        native_havok_solve_contact_jacobians_rc);
    bbcpu_recomp_exclude(image_base + HK_CONTACT_SOLVE_OFFSET, HK_CONTACT_SOLVE_SIZE);
    g_contact_installed = 1;
}

void runtime_havok_contact_native_report(void) {
    if (g_contact_installed) {
        printf("Havok contact native: enabled (0x%x, %u B)\n",
               HK_CONTACT_SOLVE_OFFSET, HK_CONTACT_SOLVE_SIZE);
    }
}

#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
void runtime_havok_contact_native_set_test_license_flag(uint8_t *flag_ptr, uint64_t image_base) {
    g_test_license_flag_ptr = flag_ptr;
    g_contact_image_base = image_base;
}

void runtime_havok_contact_native_get_test_hook(const void **out_native, BbNativeRc *out_rc,
                                                uint64_t *out_offset, size_t *out_size) {
    if (out_native) *out_native = (const void *)native_havok_solve_contact_jacobians;
    if (out_rc) *out_rc = native_havok_solve_contact_jacobians_rc;
    if (out_offset) *out_offset = HK_CONTACT_SOLVE_OFFSET;
    if (out_size) *out_size = HK_CONTACT_SOLVE_SIZE;
}
#endif

#else
void runtime_havok_contact_native_load(uint64_t image_base) { (void)image_base; }
void runtime_havok_contact_native_report(void) {}
#endif
