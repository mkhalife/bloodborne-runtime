/* Native ARM64/NEON replacement for the Havok generic constraint Jacobian solver:
 *
 *   0x11b6e00 (0x42b0 B, 17072 B): hknp generic constraint solveJacobians
 *
 * Inlines the chunked stream iterators (0x10c0070, 0x10c00b0, 0x10c0460) and
 * hkMatrix3::mulCols (0x044bd10, 41 B), handles all 19 active schema opcodes from the
 * jump table at 0x11bb018 (3, 5..15, 17, 19, 29, 31, 33, 36, 37) plus schema end/default
 * exits, and bridges the optional tail call to 0x11bb0b0 via bbcpu_call_abi_ext when
 * stepInfo[0x20] & 2 is set.
 *
 * Floating-point semantics match bbcpu's recompiled SSE/AVX helpers exactly:
 *   - FP contraction is disabled (STDC FP_CONTRACT OFF).
 *   - vrcpps computes exact 1.0f / x; vrsqrtps computes exact 1.0f / sqrtf(x).
 *   - Newton-Raphson refinement steps preserve exact operand grouping.
 *   - vdpps masks excluded source lanes prior to multiplication to suppress masked NaN/inf.
 *   - vminps/vmaxps match x86 ordered compare-select (a < b ? a : b, a > b ? a : b).
 *   - vucomiss predicates match x86 CF/ZF behavior on NaN.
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
#define BB_HAVOK_GEN_NEON 1
#else
#define BB_HAVOK_GEN_NEON 0
#endif

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU

#if defined(__x86_64__)
#define BB_HG_ABI __attribute__((sysv_abi))
#else
#define BB_HG_ABI
#endif

enum {
    HK_GENERIC_SOLVE_OFFSET = 0x11b6e00u,
    HK_GENERIC_SOLVE_SIZE = 17072u,
    HK_GENERIC_TAIL_OFFSET = 0x11bb0b0u,

    /* Guest register indices in BbGuestRegs. */
    REG_RAX = 0,
    REG_RCX = 1,
    REG_RDX = 2,
    REG_RSP = 4,
    REG_RSI = 6,
    REG_RDI = 7,
    REG_R8 = 8,
    REG_R9 = 9,
};

static const uint64_t HK_GENERIC_SOLVE_FNV1A = 0x713391b442fb8d47ull;

static uint64_t g_image_base;
static int g_installed;
static uint64_t g_calls_native;
static uint64_t g_calls_rc;
static uint64_t g_tail_calls;

/* ---- FNV-1a-64 ---- */
static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

/* ---- Portable 128-bit float/uint SIMD matching bbcpu rc_v16_* ---- */
typedef struct {
    float f[4];
} v4f;

typedef struct {
    uint32_t u[4];
} v4u;

static inline uint32_t f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static inline v4f v_from_u(v4u a) {
    v4f r;
    memcpy(&r, &a, 16);
    return r;
}

static inline v4u v_to_u(v4f a) {
    v4u r;
    memcpy(&r, &a, 16);
    return r;
}

static inline v4f v_set(float x, float y, float z, float w) {
    v4f r = {{x, y, z, w}};
    return r;
}

static inline v4f v_dup(float x) {
    v4f r = {{x, x, x, x}};
    return r;
}

static inline v4f v_zero(void) {
    return v_dup(0.0f);
}

static inline v4f v_ld16(const void *p) {
    v4f r;
    memcpy(&r, p, 16);
    return r;
}

static inline void v_st16(void *p, v4f v) {
    memcpy(p, &v, 16);
}

static inline v4f v_ld8_lo(const void *p) {
    v4f r = v_zero();
    memcpy(&r, p, 8);
    return r;
}

static inline void v_st8_lo(void *p, v4f v) {
    memcpy(p, &v, 8);
}

static inline float ld_f32(const void *p) {
    float f;
    memcpy(&f, p, 4);
    return f;
}

static inline void st_f32(void *p, float f) {
    memcpy(p, &f, 4);
}

static inline uint32_t ld_u32(const void *p) {
    uint32_t u;
    memcpy(&u, p, 4);
    return u;
}

static inline int32_t ld_s32(const void *p) {
    int32_t s;
    memcpy(&s, p, 4);
    return s;
}

static inline uint16_t ld_u16(const void *p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return u;
}

static inline uint64_t ld_u64(const void *p) {
    uint64_t u;
    memcpy(&u, p, 8);
    return u;
}

/* Matches vpunpckhwd(zero, *(m128*)(vel + 0x10)): unpacks 4 uint16s at vel+0x18 to float32. */
static inline v4f v_unpack_bf16_hi(const uint8_t *base10) {
    uint16_t h[4];
    memcpy(h, base10 + 8, 8);
    v4u u = {{
        (uint32_t)h[0] << 16,
        (uint32_t)h[1] << 16,
        (uint32_t)h[2] << 16,
        (uint32_t)h[3] << 16,
    }};
    return v_from_u(u);
}

static inline v4f v_bcast_f32(const void *p) {
    return v_dup(ld_f32(p));
}

static inline v4f v_shuf1(v4f a, int i0, int i1, int i2, int i3) {
    return v_set(a.f[i0], a.f[i1], a.f[i2], a.f[i3]);
}

static inline v4f v_splat(v4f a, int idx) {
    return v_dup(a.f[idx]);
}

static inline v4f v_shuf2(v4f a, v4f b, int i0, int i1, int i2, int i3) {
    return v_set(a.f[i0], a.f[i1], b.f[i2], b.f[i3]);
}

static inline v4f v_unpckl(v4f a, v4f b) {
    return v_set(a.f[0], b.f[0], a.f[1], b.f[1]);
}

static inline v4f v_unpckh(v4f a, v4f b) {
    return v_set(a.f[2], b.f[2], a.f[3], b.f[3]);
}

static inline v4f v_movlh(v4f a, v4f b) {
    return v_set(a.f[0], a.f[1], b.f[0], b.f[1]);
}

static inline v4f v_movhl(v4f a, v4f b) {
    return v_set(b.f[2], b.f[3], a.f[2], a.f[3]);
}

static inline v4f v_movss_merge(v4f dst, v4f src) {
    return v_set(src.f[0], dst.f[1], dst.f[2], dst.f[3]);
}

static inline v4f v_insert_lane0(v4f dst, v4f src) {
    return v_set(src.f[0], dst.f[1], dst.f[2], dst.f[3]);
}

static inline v4f v_blend(v4f a, v4f b, int imm4) {
    return v_set((imm4 & 1) ? b.f[0] : a.f[0],
                 (imm4 & 2) ? b.f[1] : a.f[1],
                 (imm4 & 4) ? b.f[2] : a.f[2],
                 (imm4 & 8) ? b.f[3] : a.f[3]);
}

static inline v4f v_blendv(v4f a, v4f b, v4u mask) {
    v4u au = v_to_u(a), bu = v_to_u(b), r;
    for (int i = 0; i < 4; ++i)
        r.u[i] = (mask.u[i] & 0x80000000u) ? bu.u[i] : au.u[i];
    return v_from_u(r);
}

#if BB_HAVOK_GEN_NEON
static inline float32x4_t neon_ld(v4f a) { return vld1q_f32(a.f); }
static inline v4f neon_st(float32x4_t x) {
    v4f r;
    vst1q_f32(r.f, x);
    return r;
}

static inline v4f v_add(v4f a, v4f b) {
    float32x4_t r;
    __asm__("fadd %0.4s, %1.4s, %2.4s" : "=w"(r) : "w"(neon_ld(a)), "w"(neon_ld(b)));
    return neon_st(r);
}
static inline v4f v_sub(v4f a, v4f b) {
    float32x4_t r;
    __asm__("fsub %0.4s, %1.4s, %2.4s" : "=w"(r) : "w"(neon_ld(a)), "w"(neon_ld(b)));
    return neon_st(r);
}
static inline v4f v_mul(v4f a, v4f b) {
    float32x4_t r;
    __asm__("fmul %0.4s, %1.4s, %2.4s" : "=w"(r) : "w"(neon_ld(a)), "w"(neon_ld(b)));
    return neon_st(r);
}
static inline v4f v_div(v4f a, v4f b) {
    return neon_st(vdivq_f32(neon_ld(a), neon_ld(b)));
}
static inline v4f v_rcp(v4f a) {
    return neon_st(vdivq_f32(vdupq_n_f32(1.0f), neon_ld(a)));
}
static inline v4f v_rsqrt(v4f a) {
    return neon_st(vdivq_f32(vdupq_n_f32(1.0f), vsqrtq_f32(neon_ld(a))));
}
static inline v4f v_hadd(v4f a, v4f b) {
    return neon_st(vpaddq_f32(neon_ld(a), neon_ld(b)));
}
static inline v4f v_min(v4f a, v4f b) {
    const float32x4_t av = neon_ld(a), bv = neon_ld(b);
    return neon_st(vbslq_f32(vcltq_f32(av, bv), av, bv));
}
static inline v4f v_max(v4f a, v4f b) {
    const float32x4_t av = neon_ld(a), bv = neon_ld(b);
    return neon_st(vbslq_f32(vcgtq_f32(av, bv), av, bv));
}
static inline v4f v_dpps(v4f a, v4f b, int imm) {
    const uint32x4_t bits = {1u, 2u, 4u, 8u};
    const uint32x4_t src = vtstq_u32(vdupq_n_u32((uint32_t)imm >> 4), bits);
    const uint32x4_t dst = vtstq_u32(vdupq_n_u32((uint32_t)imm), bits);
    const float32x4_t am = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(neon_ld(a)), src));
    const float32x4_t bm = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(neon_ld(b)), src));
    float32x4_t p;
    __asm__("fmul %0.4s, %1.4s, %2.4s" : "=w"(p) : "w"(am), "w"(bm));
    const float32x4_t pairs = vpaddq_f32(p, p);
    const float32x4_t sum = vpaddq_f32(pairs, pairs);
    return neon_st(vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(sum), dst)));
}
#else
static inline v4f v_add(v4f a, v4f b) {
    return v_set(a.f[0] + b.f[0], a.f[1] + b.f[1], a.f[2] + b.f[2], a.f[3] + b.f[3]);
}
static inline v4f v_sub(v4f a, v4f b) {
    return v_set(a.f[0] - b.f[0], a.f[1] - b.f[1], a.f[2] - b.f[2], a.f[3] - b.f[3]);
}
static inline v4f v_mul(v4f a, v4f b) {
    return v_set(a.f[0] * b.f[0], a.f[1] * b.f[1], a.f[2] * b.f[2], a.f[3] * b.f[3]);
}
static inline v4f v_div(v4f a, v4f b) {
    return v_set(a.f[0] / b.f[0], a.f[1] / b.f[1], a.f[2] / b.f[2], a.f[3] / b.f[3]);
}
static inline v4f v_rcp(v4f a) {
    return v_set(1.0f / a.f[0], 1.0f / a.f[1], 1.0f / a.f[2], 1.0f / a.f[3]);
}
static inline v4f v_rsqrt(v4f a) {
    return v_set(1.0f / sqrtf(a.f[0]), 1.0f / sqrtf(a.f[1]),
                 1.0f / sqrtf(a.f[2]), 1.0f / sqrtf(a.f[3]));
}
static inline v4f v_hadd(v4f a, v4f b) {
    return v_set(a.f[0] + a.f[1], a.f[2] + a.f[3], b.f[0] + b.f[1], b.f[2] + b.f[3]);
}
static inline v4f v_min(v4f a, v4f b) {
    return v_set(a.f[0] < b.f[0] ? a.f[0] : b.f[0], a.f[1] < b.f[1] ? a.f[1] : b.f[1],
                 a.f[2] < b.f[2] ? a.f[2] : b.f[2], a.f[3] < b.f[3] ? a.f[3] : b.f[3]);
}
static inline v4f v_max(v4f a, v4f b) {
    return v_set(a.f[0] > b.f[0] ? a.f[0] : b.f[0], a.f[1] > b.f[1] ? a.f[1] : b.f[1],
                 a.f[2] > b.f[2] ? a.f[2] : b.f[2], a.f[3] > b.f[3] ? a.f[3] : b.f[3]);
}
static inline v4f v_dpps(v4f a, v4f b, int imm) {
    const float p0 = (imm & 0x10) ? (a.f[0] * b.f[0]) : 0.0f;
    const float p1 = (imm & 0x20) ? (a.f[1] * b.f[1]) : 0.0f;
    const float p2 = (imm & 0x40) ? (a.f[2] * b.f[2]) : 0.0f;
    const float p3 = (imm & 0x80) ? (a.f[3] * b.f[3]) : 0.0f;
    const float sum = (p0 + p1) + (p2 + p3);
    return v_set((imm & 1) ? sum : 0.0f, (imm & 2) ? sum : 0.0f,
                 (imm & 4) ? sum : 0.0f, (imm & 8) ? sum : 0.0f);
}
#endif

static inline v4f v_abs(v4f a) {
    v4u u = v_to_u(a);
    for (int i = 0; i < 4; ++i) u.u[i] = (u.u[i] + u.u[i]) >> 1;
    return v_from_u(u);
}

static inline v4f v_xor_u(v4f a, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
    v4u u = v_to_u(a);
    u.u[0] ^= m0;
    u.u[1] ^= m1;
    u.u[2] ^= m2;
    u.u[3] ^= m3;
    return v_from_u(u);
}

static inline v4u v_cmpeq(v4f a, v4f b) {
    v4u r = {{
        a.f[0] == b.f[0] ? ~0u : 0u,
        a.f[1] == b.f[1] ? ~0u : 0u,
        a.f[2] == b.f[2] ? ~0u : 0u,
        a.f[3] == b.f[3] ? ~0u : 0u,
    }};
    return r;
}

static inline v4u v_cmplt(v4f a, v4f b) {
    v4u r = {{
        a.f[0] < b.f[0] ? ~0u : 0u,
        a.f[1] < b.f[1] ? ~0u : 0u,
        a.f[2] < b.f[2] ? ~0u : 0u,
        a.f[3] < b.f[3] ? ~0u : 0u,
    }};
    return r;
}

static inline v4u v_cmple(v4f a, v4f b) {
    v4u r = {{
        a.f[0] <= b.f[0] ? ~0u : 0u,
        a.f[1] <= b.f[1] ? ~0u : 0u,
        a.f[2] <= b.f[2] ? ~0u : 0u,
        a.f[3] <= b.f[3] ? ~0u : 0u,
    }};
    return r;
}

static inline v4f v_and_m(v4u mask, v4f b) {
    v4u bu = v_to_u(b);
    v4u r = {{mask.u[0] & bu.u[0], mask.u[1] & bu.u[1],
              mask.u[2] & bu.u[2], mask.u[3] & bu.u[3]}};
    return v_from_u(r);
}

static inline v4f v_andnot_m(v4u mask, v4f b) {
    v4u bu = v_to_u(b);
    v4u r = {{~mask.u[0] & bu.u[0], ~mask.u[1] & bu.u[1],
              ~mask.u[2] & bu.u[2], ~mask.u[3] & bu.u[3]}};
    return v_from_u(r);
}

static inline v4f v_or(v4f a, v4f b) {
    v4u au = v_to_u(a), bu = v_to_u(b);
    v4u r = {{au.u[0] | bu.u[0], au.u[1] | bu.u[1],
              au.u[2] | bu.u[2], au.u[3] | bu.u[3]}};
    return v_from_u(r);
}

/* Exact ((v0 + v1) + v2) broadcast to all 4 lanes via vhaddps + shuf + add. */
static inline v4f v_hsum3(v4f v) {
    v4f t = v_hadd(v, v);
    return v_add(v_splat(t, 0), v_splat(v, 2));
}

/* vrcpps followed by one Newton-Raphson step: r * (2.0f - x * r). */
static inline v4f v_rcp_nr(v4f x) {
    v4f r = v_rcp(x);
    return v_mul(r, v_sub(v_dup(2.0f), v_mul(x, r)));
}

/* Scalar vrcpps + NR step matching 11bab74..11bab99, 11bac10..11bac27, etc. */
static inline float f_rcp_nr(float x) {
    const float r = 1.0f / x;
    return r * (2.0f - x * r);
}

/* vrsqrtps followed by one Newton-Raphson step: (0.5f * r) * (3.0f - x * (r * r)). */
static inline v4f v_rsqrt_nr(v4f x) {
    v4f r = v_rsqrt(x);
    v4f hr = v_mul(v_dup(0.5f), r);
    return v_mul(hr, v_sub(v_dup(3.0f), v_mul(x, v_mul(r, r))));
}

/* x86 vucomiss predicates with exact NaN semantics. */
static inline int fcmp_ja(float a, float b) { return a > b; }
static inline int fcmp_jb(float a, float b) { return !(a >= b); }
static inline int fcmp_je(float a, float b) { return !(a != b); }

static inline v4f v_neg_all(v4f a) {
    return v_xor_u(a, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
}

static inline v4f v_conj(v4f a) {
    return v_xor_u(a, 0x80000000u, 0x80000000u, 0x80000000u, 0u);
}

/* Matches 0x044bd10: hkMatrix3::mulCols (column-wise multiply by vector s). */
static inline void hk_mat3_mul_cols(v4f *c0, v4f *c1, v4f *c2, v4f s) {
    *c0 = v_mul(s, *c0);
    *c1 = v_mul(s, *c1);
    *c2 = v_mul(s, *c2);
}

/* Quaternion product a * conj(b), with w = dot4(a, b). */
static inline v4f quat_mul_conj_b(v4f a, v4f b) {
    v4f t = v_sub(v_mul(v_shuf1(a, 1, 2, 0, 3), b),
                  v_mul(a, v_shuf1(b, 1, 2, 0, 3)));
    t = v_shuf1(t, 1, 2, 0, 3);
    t = v_add(v_mul(v_splat(a, 3), b), t);
    t = v_sub(t, v_mul(a, v_splat(b, 3)));
    v4f w = v_dpps(a, b, 0xff);
    return v_blend(t, w, 0x8);
}

/* Quaternion product a * b, with w = a.w * b.w - dot3(a, b). */
static inline v4f quat_mul(v4f a, v4f b) {
    v4f t = v_sub(v_mul(a, v_shuf1(b, 1, 2, 0, 3)),
                  v_mul(v_shuf1(a, 1, 2, 0, 3), b));
    t = v_shuf1(t, 1, 2, 0, 3);
    t = v_add(v_mul(v_splat(a, 3), b), t);
    t = v_add(v_mul(a, v_splat(b, 3)), t);
    v4f w = v_sub(v_splat(v_mul(a, b), 3), v_dpps(a, b, 0x7f));
    return v_blend(t, w, 0x8);
}

/* Half-scaled rotation of vector v by quaternion q (caller multiplies by 2.0f if needed). */
static inline v4f quat_rot_half(v4f q, v4f v) {
    v4f q2 = v_mul(q, q);
    v4f s = v_sub(v_splat(q2, 3), v_dup(0.5f));
    v4f r = v_add(v_mul(q, v_dpps(q, v, 0x7f)), v_mul(v, s));
    v4f c = v_sub(v_mul(q, v_shuf1(v, 1, 2, 0, 3)),
                  v_mul(v, v_shuf1(q, 1, 2, 0, 3)));
    c = v_shuf1(c, 1, 2, 0, 3);
    return v_add(r, v_mul(v_splat(q, 3), c));
}

/* Half-scaled inverse rotation (by conj(q)) without pre-conjugating q. */
static inline v4f quat_inv_rot_half(v4f q, v4f v) {
    v4f q2 = v_mul(q, q);
    v4f s = v_sub(v_splat(q2, 3), v_dup(0.5f));
    v4f r = v_add(v_mul(q, v_dpps(q, v, 0x7f)), v_mul(v, s));
    v4f c = v_sub(v_mul(v_shuf1(v, 1, 2, 0, 3), q),
                  v_mul(v, v_shuf1(q, 1, 2, 0, 3)));
    c = v_shuf1(c, 1, 2, 0, 3);
    return v_add(r, v_mul(v_splat(q, 3), c));
}

/* Matches quaternion-to-3x3 matrix columns used in cases 33, 36, 37. */
static inline void quat_to_mat3_cols(v4f q, v4f *c0, v4f *c1, v4f *c2) {
    v4f q2 = v_add(q, q);
    v4f t6 = v_mul(v_shuf1(q, 1, 0, 0, 1), v_shuf1(q2, 1, 1, 2, 2));
    v4f t1 = v_mul(v_shuf1(q, 2, 3, 3, 3), v_shuf1(q2, 2, 2, 1, 0));
    float xx2 = q.f[0] * q2.f[0];
    v4f unit_x = v_set(1.0f, 0.0f, 0.0f, 0.0f);
    float r00 = (1.0f - xx2) - t6.f[0];
    v4f col0_base = v_insert_lane0(unit_x, v_dup(r00));
    v4f t6n = v_xor_u(t6, 0u, 0x80000000u, 0x80000000u, 0x80000000u);
    v4f t1n = v_xor_u(t1, 0x80000000u, 0u, 0x80000000u, 0x80000000u);
    t1n = v_set(t1n.f[0] + 1.0f, t1n.f[1], t1n.f[2], t1n.f[3]);
    v4f o0 = v_sub(t1n, t6n);
    v4f xx2_v = v_movss_merge(t6n, v_dup(xx2));
    v4f o1 = v_shuf1(v_sub(v_xor_u(t1n, 0u, 0x80000000u, 0x80000000u, 0x80000000u), xx2_v),
                     1, 0, 3, 2);
    v4f o2 = v_shuf2(v_movhl(o0, o1), col0_base, 1, 3, 0, 2);
    *c0 = o0;
    *c1 = o1;
    *c2 = o2;
}

/* Matches 3x3 column transpose into rows (w lane matches SSE movlhps/shufps). */
static inline void mat3_transpose(v4f a, v4f b, v4f c, v4f *o0, v4f *o1, v4f *o2) {
    v4f l = v_unpckl(a, b);
    v4f h = v_unpckh(a, b);
    *o0 = v_movlh(l, c);
    *o1 = v_shuf2(v_movhl(l, l), c, 0, 1, 1, 3);
    *o2 = v_shuf2(h, c, 0, 1, 2, 3);
}

/* Matches full 3x3 matrix inverse via determinant (cases 17 and 33). */
static inline void mat3_invert_det(v4f c0, v4f c1, v4f c2,
                                   v4f *o0, v4f *o1, v4f *o2) {
    v4f a0 = v_sub(v_mul(c1, v_shuf1(c2, 1, 2, 0, 3)),
                   v_mul(c2, v_shuf1(c1, 1, 2, 0, 3)));
    v4f a1 = v_sub(v_mul(v_shuf1(c0, 1, 2, 0, 3), c2),
                   v_mul(c0, v_shuf1(c2, 1, 2, 0, 3)));
    v4f a2 = v_sub(v_mul(c0, v_shuf1(c1, 1, 2, 0, 3)),
                   v_mul(c1, v_shuf1(c0, 1, 2, 0, 3)));
    v4f eps_v = v_mul(v_mul(v_dup(1.1920928955078125e-7f), v_hsum3(v_abs(c0))),
                      v_hsum3(v_abs(c1)));
    eps_v = v_mul(eps_v, v_hsum3(v_abs(c2)));
    v4f adj0 = v_shuf1(a0, 1, 2, 0, 3);
    v4f det = v_dpps(c0, adj0, 0x7f);
    v4u ok = v_cmplt(eps_v, v_abs(det));
    v4f inv_det = v_and_m(ok, v_rcp_nr(det));
    *o0 = v_mul(adj0, inv_det);
    *o1 = v_mul(v_shuf1(a1, 1, 2, 0, 3), inv_det);
    *o2 = v_mul(v_shuf1(a2, 1, 2, 0, 3), inv_det);
}

/* Matches symmetric 3x3 scaled direct solve verbatim (cases 36 and 37). */
static inline v4f mat3_sym_solve_exact(v4f diag, v4f off, v4f rhs) {
    v4f m = v_max(v_abs(diag), v_abs(off));
    v4f m10 = v_max(v_splat(m, 1), v_splat(m, 0));
    m = v_max(v_splat(m, 2), m10);
    v4f scale = v_andnot_m(v_cmpeq(m, v_zero()), v_div(v_dup(1.0f), m));

    v4f o = v_mul(off, scale);
    v4f o_120 = v_shuf1(o, 1, 2, 0, 3);
    v4f o_201 = v_shuf1(o, 2, 0, 1, 3);
    v4f o_12 = v_mul(o_120, o_201);

    v4f d = v_mul(diag, scale);
    v4f d_120 = v_shuf1(d, 1, 2, 0, 3);
    v4f d_201 = v_shuf1(d, 2, 0, 1, 3);
    v4f d_12 = v_mul(d_120, d_201);

    v4f det_a = v_mul(d, d_12);
    v4f det_b = v_mul(o, o_12);
    v4f det_acc = v_add(det_a, v_add(det_b, det_b));

    v4f adj_off = v_sub(o_12, v_mul(o, d_201));
    v4f o_sq_120 = v_shuf1(v_mul(o, o), 1, 2, 0, 3);
    v4f adj_diag = v_sub(d_12, o_sq_120);

    v4f det = v_sub(v_splat(det_acc, 0), v_dpps(d, o_sq_120, 0x7f));
    v4f inv_det = v_and_m(v_cmplt(v_dup(1.1920928955078125e-7f), v_abs(det)),
                          v_rcp_nr(det));
    v4f k = v_mul(scale, inv_det);
    adj_diag = v_mul(adj_diag, k);
    adj_off = v_mul(adj_off, k);

    v4f t0 = v_mul(rhs, adj_diag);
    v4f t1 = v_mul(v_shuf1(rhs, 1, 2, 0, 3), adj_off);
    v4f t2 = v_shuf1(v_mul(rhs, adj_off), 2, 0, 1, 3);
    return v_add(v_add(t0, t1), t2);
}

/* Matches 4-iteration projected Gauss-Seidel box solver (cases 36 and 37). */
static inline v4f pgs_box_solve_4(v4f diag, v4f off, v4f rhs, v4f x,
                                  v4f lower, v4f upper) {
    v4f inv_diag = v_andnot_m(v_cmpeq(diag, v_zero()), v_div(v_dup(1.0f), diag));
    for (int i = 0; i < 4; ++i) {
        v4f p0 = v_shuf1(v_mul(off, x), 2, 0, 1, 3);
        v4f p1 = v_mul(off, v_shuf1(x, 1, 2, 0, 3));
        x = v_mul(inv_diag, v_sub(rhs, v_add(p1, p0)));
        x = v_min(x, upper);
        x = v_max(x, lower);
    }
    return x;
}

/* ---- Chunked stream iterator helpers (0x10c0070, 0x10c00b0, 0x10c0460) ---- */
typedef struct {
    const uint8_t *chunk;
    uint8_t *cur;
    int32_t remaining;
    int32_t chunk_left;
} HkStreamIter;

static inline void hk_stream_init(HkStreamIter *it, const uint8_t *desc) {
    uint32_t total = ld_u32(desc + 0x0c);
    if (total == 0) {
        it->cur = NULL;
        return;
    }
    const uint8_t *chunk = (const uint8_t *)(uintptr_t)ld_u64(desc + 0x00);
    it->chunk = chunk;
    uint32_t off = ld_u16(desc + 0x08);
    it->cur = (uint8_t *)(chunk + off + 0x20);
    uint32_t count = ld_u16(desc + 0x0a);
    it->chunk_left = (int32_t)count;
    it->remaining = (int32_t)(total - count);
    if (count == 0) {
        it->cur = NULL;
    }
}

static inline uint8_t *hk_stream_next_chunk(HkStreamIter *it) {
    const uint8_t *chunk = (const uint8_t *)(uintptr_t)ld_u64(it->chunk + 0x08);
    it->chunk = chunk;
    if (!chunk) {
        it->cur = NULL;
        return NULL;
    }
    int32_t hdr_cnt = (int32_t)ld_u16(chunk);
    int32_t take = hdr_cnt < it->remaining ? hdr_cnt : it->remaining;
    if (take <= 0) {
        it->cur = NULL;
        return NULL;
    }
    it->chunk_left = take;
    it->remaining -= take;
    it->cur = (uint8_t *)(chunk + 0x20);
    return it->cur;
}

/* Core Jacobian solver implementation matching 0x11b6e00..0x11bb00e. */
static void havok_generic_solve_core(BbCpu *cpu,
                                     uint64_t a0, uint64_t a1, uint64_t a2,
                                     uint64_t a3, uint64_t a4, uint64_t a5,
                                     uint64_t a6, uint64_t a7, uint64_t a8) {
    const uint8_t *params = (const uint8_t *)(uintptr_t)a1;
    const uint8_t *step_info = (const uint8_t *)(uintptr_t)a2;
    const uint8_t *schema_desc = (const uint8_t *)(uintptr_t)a3;
    const uint8_t *imp_desc = (const uint8_t *)(uintptr_t)a4;

    uint8_t *vel_bases[2] = {
        (uint8_t *)(uintptr_t)a6,
        (uint8_t *)(uintptr_t)a8,
    };
    const uint8_t *ext_bases[2] = {
        (const uint8_t *)(uintptr_t)a5,
        (const uint8_t *)(uintptr_t)a7,
    };

    const v4f p_tau = v_ld16(params + 0x10);
    const v4f p_dt = v_ld16(params + 0x40);
    const v4f p_damping = v_bcast_f32(params + 0x130);
    const v4f step_info_vec = v_ld16(step_info + 0x10);
    const uint32_t clear_imp = ld_u32(step_info + 0x20) & 1u;

    HkStreamIter schema_it;
    HkStreamIter imp_it;
    memset(&schema_it, 0, sizeof(schema_it));
    memset(&imp_it, 0, sizeof(imp_it));
    hk_stream_init(&schema_it, schema_desc);
    hk_stream_init(&imp_it, imp_desc);

    const uint8_t *schema_base = schema_it.cur;
    if (schema_base) {
        const v4f zero = v_zero();
        const v4f ones = v_dup(1.0f);
        const v4f half = v_dup(0.5f);
        const v4f neg_half = v_sub(zero, half);
        const v4f unit_x = v_set(1.0f, 0.0f, 0.0f, 0.0f);
        const v4f unit_y = v_set(0.0f, 1.0f, 0.0f, 0.0f);
        const v4f unit_z = v_set(0.0f, 0.0f, 1.0f, 0.0f);
        const v4f unit_x_d2 = v_shuf1(unit_x, 2, 0, 1, 3);
        const v4f unit_y_d2 = v_shuf1(unit_y, 2, 0, 1, 3);
        const v4f unit_z_d2 = v_shuf1(unit_z, 2, 0, 1, 3);
        const v4f unit_x_c9 = v_shuf1(unit_x, 1, 2, 0, 3);
        const v4f unit_y_c9 = v_shuf1(unit_y, 1, 2, 0, 3);
        const v4f unit_z_c9 = v_shuf1(unit_z, 1, 2, 0, 3);
        const v4f max_inv_scale = v_dup(u32_to_f32(0x5f7ffff0u));
        const v4f len_sq_eps = v_dup(u32_to_f32(0x28800000u));

        const v4f damp_m1 = v_sub(p_damping, ones);
        const v4f dt_x = v_splat(p_dt, 0);
        const v4f half_dt = v_mul(dt_x, half);
        const v4f tau_x = v_splat(p_tau, 0);
        const v4f damp_x = v_splat(p_damping, 0);

        do {
            uint8_t *imp_ptr = imp_it.cur;
            int32_t num_imp = ld_s32(imp_ptr);
            imp_it.cur = imp_ptr + 4;
            if (--imp_it.chunk_left <= 0) {
                imp_ptr = hk_stream_next_chunk(&imp_it);
            } else {
                imp_ptr = imp_it.cur;
            }
            if (clear_imp && num_imp > 0) {
                memset(imp_ptr, 0, (size_t)num_imp * 4u);
            }

            const uint32_t size16 = (uint32_t)schema_base[0x0f] << 4;
            const uint8_t *schema_end = schema_base + size16;
            const uint8_t flip = schema_base[0x0e];
            const uint64_t off_a = (uint64_t)ld_u32(schema_base + 0x04) << 5;
            const uint64_t off_b = (uint64_t)ld_u32(schema_base + 0x08) << 5;
            uint8_t *vel_a = vel_bases[flip] + off_a;
            uint8_t *vel_b = vel_bases[1u - flip] + off_b;
            const uint8_t *ext_a = ext_bases[flip] + off_a;
            const uint8_t *ext_b = ext_bases[1u - flip] + off_b;

            v4f lin_a = v_ld16(vel_a);
            v4f ang_a = v_blend(v_ld16(vel_a + 0x0c), zero, 0x8);
            v4f lin_b = v_ld16(vel_b);
            v4f ang_b = v_blend(v_ld16(vel_b + 0x0c), zero, 0x8);

            const uint8_t *s = schema_base + 0x20;
            if (s < schema_end) {
                v4f ext_a_pos = v_ld16(ext_a);
                const v4f ext_a_rot = v_blend(v_ld16(ext_a + 0x0c), zero, 0x8);
                const v4f ext_b_pos = v_ld16(ext_b);
                v4f ext_b_rot = v_blend(v_ld16(ext_b + 0x0c), zero, 0x8);

                v4f inv_a = v_unpack_bf16_hi(vel_a + 0x10);
                v4f inv_b = v_unpack_bf16_hi(vel_b + 0x10);

                const v4f pred_ext_b_pos = v_mul(ext_b_pos, damp_m1);
                const v4f pred_ext_a_rot = v_mul(ext_a_rot, damp_m1);
                const v4f ext_a_rot_x = v_splat(ext_a_rot, 0);
                const v4f ext_a_rot_y = v_splat(ext_a_rot, 1);
                const v4f ext_a_rot_z = v_splat(ext_a_rot, 2);

                int done = 0;
                while (!done && s < schema_end) {
                    const uint8_t op = s[0];
                    switch (op) {
                    case 0:
                        /* End of constraint schema list (avoids spinning on 0). */
                        done = 1;
                        break;

                    case 3:
                        s += 0x10;
                        break;

                    case 5: {
                        /* 1D bilateral linear+angular, unclamped. */
                        v4f j0 = v_ld16(s + 0x00);
                        v4f j1 = v_ld16(s + 0x10);
                        v4f j2 = v_ld16(s + 0x20);
                        v4f t = v_add(v_add(v_mul(ang_a, j1), v_mul(ang_b, j2)),
                                      v_mul(v_sub(lin_a, lin_b), j0));
                        v4f rhs = v_sub(v_splat(j0, 3), v_hsum3(t));
                        v4f imp = v_mul(v_splat(j1, 3), rhs);
                        v4f ia_imp = v_mul(inv_a, imp);
                        v4f ib_imp = v_mul(inv_b, imp);
                        lin_a = v_add(lin_a, v_mul(j0, v_splat(ia_imp, 3)));
                        lin_b = v_sub(lin_b, v_mul(j0, v_splat(ib_imp, 3)));
                        ang_a = v_add(ang_a, v_mul(j1, ia_imp));
                        ang_b = v_add(ang_b, v_mul(j2, ib_imp));
                        st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        imp_ptr += 4;
                        s += 0x30;
                        break;
                    }

                    case 6: {
                        /* 1D bilateral linear+angular with symmetric impulse limit. */
                        v4f j0 = v_ld16(s + 0x00);
                        v4f j1 = v_ld16(s + 0x10);
                        v4f j2 = v_ld16(s + 0x20);
                        v4f t = v_add(v_add(v_mul(ang_a, j1), v_mul(ang_b, j2)),
                                      v_mul(v_sub(lin_a, lin_b), j0));
                        v4f rhs = v_sub(v_splat(j0, 3), v_hsum3(t));
                        v4f imp = v_mul(v_splat(j1, 3), rhs);
                        float old_imp = ld_f32(imp_ptr);
                        v4f old_v = v_dup(old_imp);
                        v4f lim = v_splat(j2, 3);
                        v4f lo = v_sub(v_sub(zero, lim), old_v);
                        v4f hi = v_sub(lim, old_v);
                        imp = v_max(lo, imp);
                        imp = v_min(hi, imp);
                        v4f ia_imp = v_mul(inv_a, imp);
                        v4f ib_imp = v_mul(inv_b, imp);
                        lin_a = v_add(lin_a, v_mul(j0, v_splat(ia_imp, 3)));
                        lin_b = v_sub(lin_b, v_mul(j0, v_splat(ib_imp, 3)));
                        ang_a = v_add(ang_a, v_mul(j1, ia_imp));
                        ang_b = v_add(ang_b, v_mul(j2, ib_imp));
                        st_f32(imp_ptr, old_imp + imp.f[0]);
                        imp_ptr += 4;
                        s += 0x30;
                        break;
                    }

                    case 7: {
                        /* 1D linear+angular with velocity/bias terms. */
                        v4f c30 = v_bcast_f32(s + 0x30);
                        v4f c34 = v_bcast_f32(s + 0x34);
                        v4f j0 = v_ld16(s + 0x00);
                        v4f j1 = v_ld16(s + 0x10);
                        v4f j2 = v_ld16(s + 0x20);
                        v4f dl = v_add(v_sub(lin_a, ext_a_pos), v_sub(ext_b_pos, lin_b));
                        v4f da = v_mul(v_sub(ang_a, ext_a_rot), j1);
                        v4f db = v_mul(v_sub(ang_b, ext_b_rot), j2);
                        v4f term_v = v_add(v_mul(dl, j0), v_add(da, db));
                        v4f term_e = v_add(v_mul(v_sub(ext_a_pos, ext_b_pos), j0),
                                           v_add(v_mul(ext_a_rot, j1), v_mul(ext_b_rot, j2)));
                        term_e = v_mul(v_mul(damp_x, c30), term_e);
                        v4f sum = v_add(term_e, v_mul(c34, term_v));
                        v4f rhs = v_sub(v_mul(v_splat(j0, 3), c30), v_hsum3(sum));
                        v4f imp = v_mul(v_splat(j1, 3), rhs);
                        v4f ia_imp = v_mul(inv_a, imp);
                        v4f ib_imp = v_mul(inv_b, imp);
                        lin_a = v_add(lin_a, v_mul(j0, v_splat(ia_imp, 3)));
                        lin_b = v_sub(lin_b, v_mul(j0, v_splat(ib_imp, 3)));
                        ang_a = v_add(ang_a, v_mul(j1, ia_imp));
                        ang_b = v_add(ang_b, v_mul(j2, ib_imp));
                        st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        imp_ptr += 4;
                        s += 0x40;
                        break;
                    }

                    case 8: {
                        /* 1D linear+angular dual-limit. */
                        v4f j0 = v_ld16(s + 0x00);
                        v4f j1 = v_ld16(s + 0x10);
                        v4f j2 = v_ld16(s + 0x20);
                        v4f t = v_add(v_add(v_mul(ang_a, j1), v_mul(ang_b, j2)),
                                      v_mul(v_sub(lin_a, lin_b), j0));
                        v4f rhs = v_sub(v_splat(j0, 3), v_hsum3(t));
                        float old_imp = ld_f32(imp_ptr);
                        v4f neg_old = v_sub(zero, v_dup(old_imp));
                        v4f inv_eff = v_splat(j1, 3);
                        v4f imp_lo = v_mul(inv_eff, v_sub(rhs, v_bcast_f32(s + 0x30)));
                        if (fcmp_ja(imp_lo.f[0], neg_old.f[0])) {
                            v4f ia_imp = v_mul(inv_a, imp_lo);
                            v4f ib_imp = v_mul(inv_b, imp_lo);
                            lin_a = v_add(lin_a, v_mul(j0, v_splat(ia_imp, 3)));
                            lin_b = v_sub(lin_b, v_mul(j0, v_splat(ib_imp, 3)));
                            ang_a = v_add(ang_a, v_mul(j1, ia_imp));
                            ang_b = v_add(ang_b, v_mul(j2, ib_imp));
                            old_imp = old_imp + imp_lo.f[0];
                            st_f32(imp_ptr, old_imp);
                        }
                        v4f imp_hi = v_mul(inv_eff, v_sub(rhs, v_bcast_f32(s + 0x34)));
                        if (fcmp_jb(imp_hi.f[0], neg_old.f[0])) {
                            v4f ia_imp = v_mul(inv_a, imp_hi);
                            v4f ib_imp = v_mul(inv_b, imp_hi);
                            lin_a = v_add(lin_a, v_mul(j0, v_splat(ia_imp, 3)));
                            lin_b = v_sub(lin_b, v_mul(j0, v_splat(ib_imp, 3)));
                            ang_a = v_add(ang_a, v_mul(j1, ia_imp));
                            ang_b = v_add(ang_b, v_mul(j2, ib_imp));
                            st_f32(imp_ptr, old_imp + imp_hi.f[0]);
                        }
                        imp_ptr += 4;
                        s += 0x40;
                        break;
                    }

                    case 9: {
                        /* 1D linear+angular with friction/stiffness ratio. */
                        v4f j0 = v_ld16(s + 0x00);
                        v4f j1 = v_ld16(s + 0x10);
                        v4f j2 = v_ld16(s + 0x20);
                        v4f t = v_add(v_add(v_mul(ang_a, j1), v_mul(ang_b, j2)),
                                      v_mul(v_sub(lin_a, lin_b), j0));
                        v4f rhs = v_sub(v_splat(j0, 3), v_hsum3(t));
                        v4f imp = v_mul(v_splat(j1, 3), rhs);
                        v4f thresh = v_bcast_f32(s + 0x30);
                        v4f imp_abs = v_abs(imp);
                        if (fcmp_ja(imp_abs.f[0], thresh.f[0])) {
                            uint32_t sgn = f32_to_u32(imp.f[0]) & 0x80000000u;
                            float clamped = u32_to_f32(f32_to_u32(thresh.f[0]) ^ sgn);
                            float ratio = thresh.f[0] * f_rcp_nr(imp_abs.f[0]);
                            st_f32(imp_ptr + 4, ratio);
                            imp = v_dup(clamped);
                        } else {
                            st_f32(imp_ptr + 4, 1.0f);
                        }
                        v4f ia_imp = v_mul(inv_a, imp);
                        v4f ib_imp = v_mul(inv_b, imp);
                        lin_a = v_add(lin_a, v_mul(j0, v_splat(ia_imp, 3)));
                        lin_b = v_sub(lin_b, v_mul(j0, v_splat(ib_imp, 3)));
                        ang_a = v_add(ang_a, v_mul(j1, ia_imp));
                        ang_b = v_add(ang_b, v_mul(j2, ib_imp));
                        st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        imp_ptr += 8;
                        s += 0x30;
                        break;
                    }

                    case 10: {
                        /* 1D linear+angular with dual-threshold & stiffness. */
                        v4f c38 = v_bcast_f32(s + 0x38);
                        v4f j0 = v_ld16(s + 0x00);
                        v4f j1 = v_ld16(s + 0x10);
                        v4f j2 = v_ld16(s + 0x20);
                        v4f bias = v_add(v_splat(j0, 3), v_mul(step_info_vec, c38));
                        v4f c3c = v_bcast_f32(s + 0x3c);
                        v4f dl = v_add(v_sub(lin_a, ext_a_pos), v_sub(ext_b_pos, lin_b));
                        v4f da = v_mul(v_sub(ang_a, ext_a_rot), j1);
                        v4f db = v_mul(v_sub(ang_b, ext_b_rot), j2);
                        v4f term_v = v_add(v_mul(dl, j0), v_add(da, db));
                        v4f term_e = v_add(v_mul(v_sub(ext_a_pos, ext_b_pos), j0),
                                           v_add(v_mul(ext_a_rot, j1), v_mul(ext_b_rot, j2)));
                        term_e = v_mul(v_mul(damp_x, c3c), term_e);
                        v4f sum = v_add(v_mul(v_bcast_f32(s + 0x40), term_v), term_e);
                        v4f rhs = v_sub(v_mul(bias, c3c), v_hsum3(sum));
                        v4f imp = v_mul(v_splat(j1, 3), rhs);
                        v4f hi = v_bcast_f32(s + 0x30);
                        v4f lo = v_bcast_f32(s + 0x34);
                        if (fcmp_ja(imp.f[0], hi.f[0])) {
                            st_f32(imp_ptr + 4, hi.f[0] * f_rcp_nr(imp.f[0]));
                            imp = hi;
                        } else if (fcmp_jb(imp.f[0], lo.f[0])) {
                            st_f32(imp_ptr + 4, lo.f[0] * f_rcp_nr(imp.f[0]));
                            imp = lo;
                        } else {
                            st_f32(imp_ptr + 4, 1.0f);
                        }
                        v4f ia_imp = v_mul(inv_a, imp);
                        v4f ib_imp = v_mul(inv_b, imp);
                        lin_a = v_add(lin_a, v_mul(j0, v_splat(ia_imp, 3)));
                        lin_b = v_sub(lin_b, v_mul(j0, v_splat(ib_imp, 3)));
                        ang_a = v_add(ang_a, v_mul(j1, ia_imp));
                        ang_b = v_add(ang_b, v_mul(j2, ib_imp));
                        st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        imp_ptr += 8;
                        s += 0x50;
                        break;
                    }

                    case 11: {
                        /* 1D linear+angular with separate A/B linear Jacobians. */
                        v4f jla = v_ld16(s + 0x00);
                        v4f jlb = v_ld16(s + 0x10);
                        v4f jaa = v_ld16(s + 0x20);
                        v4f jab = v_ld16(s + 0x30);
                        v4f t = v_add(v_sub(v_mul(lin_a, jla), v_mul(lin_b, jlb)),
                                      v_add(v_mul(ang_a, jaa), v_mul(ang_b, jab)));
                        v4f rhs = v_sub(v_splat(jla, 3), v_hsum3(t));
                        v4f imp = v_mul(v_splat(jaa, 3), rhs);
                        v4f ia_imp = v_mul(inv_a, imp);
                        v4f ib_imp = v_mul(inv_b, imp);
                        lin_a = v_add(lin_a, v_mul(jla, v_splat(ia_imp, 3)));
                        lin_b = v_sub(lin_b, v_mul(jlb, v_splat(ib_imp, 3)));
                        ang_a = v_add(ang_a, v_mul(jaa, ia_imp));
                        ang_b = v_add(ang_b, v_mul(jab, ib_imp));
                        st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        imp_ptr += 4;
                        s += 0x40;
                        break;
                    }

                    case 12: {
                        /* 1D angular-only, unclamped. */
                        v4f j1 = v_ld16(s + 0x00);
                        v4f j2 = v_ld16(s + 0x10);
                        v4f t = v_add(v_mul(ang_a, j1), v_mul(ang_b, j2));
                        v4f rhs = v_sub(v_splat(j2, 3), v_hsum3(t));
                        v4f imp = v_mul(v_splat(j1, 3), rhs);
                        ang_a = v_add(ang_a, v_mul(j1, v_mul(inv_a, imp)));
                        ang_b = v_add(ang_b, v_mul(j2, v_mul(inv_b, imp)));
                        st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        imp_ptr += 4;
                        s += 0x20;
                        break;
                    }

                    case 13: {
                        /* 1D angular-only dual-limit with tau/bias. */
                        v4f c28 = v_bcast_f32(s + 0x28);
                        v4f j1 = v_ld16(s + 0x00);
                        v4f j2 = v_ld16(s + 0x10);
                        v4f term_v = v_add(v_mul(v_sub(ang_a, ext_a_rot), j1),
                                           v_mul(v_sub(ang_b, ext_b_rot), j2));
                        v4f term_e = v_add(v_mul(ext_a_rot, j1), v_mul(ext_b_rot, j2));
                        term_e = v_mul(term_e, v_mul(damp_x, c28));
                        v4f sum = v_add(v_mul(tau_x, term_v), term_e);
                        v4f rhs = v_sub(v_mul(v_splat(j2, 3), c28), v_hsum3(sum));
                        float old_imp = ld_f32(imp_ptr);
                        v4f neg_old = v_sub(zero, v_dup(old_imp));
                        v4f inv_eff = v_splat(j1, 3);
                        v4f imp_lo = v_mul(inv_eff, v_sub(rhs, v_bcast_f32(s + 0x20)));
                        if (fcmp_ja(imp_lo.f[0], neg_old.f[0])) {
                            ang_a = v_add(ang_a, v_mul(j1, v_mul(inv_a, imp_lo)));
                            ang_b = v_add(ang_b, v_mul(j2, v_mul(inv_b, imp_lo)));
                            st_f32(imp_ptr, old_imp + imp_lo.f[0]);
                        } else {
                            v4f imp_hi = v_mul(inv_eff, v_sub(rhs, v_bcast_f32(s + 0x24)));
                            if (fcmp_jb(imp_hi.f[0], neg_old.f[0])) {
                                ang_a = v_add(ang_a, v_mul(j1, v_mul(inv_a, imp_hi)));
                                ang_b = v_add(ang_b, v_mul(j2, v_mul(inv_b, imp_hi)));
                                st_f32(imp_ptr, old_imp + imp_hi.f[0]);
                            }
                        }
                        imp_ptr += 4;
                        s += 0x30;
                        break;
                    }

                    case 14: {
                        /* 1D angular-only with friction/stiffness ratio. */
                        v4f j1 = v_ld16(s + 0x00);
                        v4f j2 = v_ld16(s + 0x10);
                        v4f t = v_add(v_mul(ang_a, j1), v_mul(ang_b, j2));
                        v4f rhs = v_sub(v_splat(j2, 3), v_hsum3(t));
                        v4f imp = v_mul(v_splat(j1, 3), rhs);
                        v4f thresh = v_bcast_f32(s + 0x20);
                        v4f imp_abs = v_abs(imp);
                        if (fcmp_ja(imp_abs.f[0], thresh.f[0])) {
                            uint32_t sgn = f32_to_u32(imp.f[0]) & 0x80000000u;
                            float clamped = u32_to_f32(f32_to_u32(thresh.f[0]) ^ sgn);
                            float ratio = thresh.f[0] * f_rcp_nr(imp_abs.f[0]);
                            st_f32(imp_ptr + 4, ratio);
                            imp = v_dup(clamped);
                        } else {
                            st_f32(imp_ptr + 4, 1.0f);
                        }
                        ang_a = v_add(ang_a, v_mul(j1, v_mul(inv_a, imp)));
                        ang_b = v_add(ang_b, v_mul(j2, v_mul(inv_b, imp)));
                        st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        imp_ptr += 8;
                        s += 0x20;
                        break;
                    }

                    case 15: {
                        /* 1D angular-only with dual-threshold & stiffness. */
                        v4f c28 = v_bcast_f32(s + 0x28);
                        v4f j1 = v_ld16(s + 0x00);
                        v4f j2 = v_ld16(s + 0x10);
                        v4f bias = v_add(v_splat(j2, 3), v_mul(step_info_vec, c28));
                        v4f c2c = v_bcast_f32(s + 0x2c);
                        v4f c30 = v_bcast_f32(s + 0x30);
                        v4f term_v = v_add(v_mul(v_sub(ang_a, ext_a_rot), j1),
                                           v_mul(v_sub(ang_b, ext_b_rot), j2));
                        v4f term_e = v_add(v_mul(ext_a_rot, j1), v_mul(ext_b_rot, j2));
                        term_e = v_mul(term_e, v_mul(damp_x, c2c));
                        v4f sum = v_add(v_mul(term_v, c30), term_e);
                        v4f rhs = v_sub(v_mul(bias, c2c), v_hsum3(sum));
                        v4f imp = v_mul(v_splat(j1, 3), rhs);
                        v4f hi = v_bcast_f32(s + 0x20);
                        v4f lo = v_bcast_f32(s + 0x24);
                        if (fcmp_ja(imp.f[0], hi.f[0])) {
                            st_f32(imp_ptr + 4, hi.f[0] * f_rcp_nr(imp.f[0]));
                            imp = hi;
                        } else if (fcmp_jb(imp.f[0], lo.f[0])) {
                            st_f32(imp_ptr + 4, lo.f[0] * f_rcp_nr(imp.f[0]));
                            imp = lo;
                        } else {
                            st_f32(imp_ptr + 4, 1.0f);
                        }
                        ang_a = v_add(ang_a, v_mul(j1, v_mul(inv_a, imp)));
                        ang_b = v_add(ang_b, v_mul(j2, v_mul(inv_b, imp)));
                        st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        imp_ptr += 8;
                        s += 0x40;
                        break;
                    }

                    case 17: {
                        /* 3D coupled linear+angular constraint (0x11b7b60..0x11b864c). */
                        v4f s00 = v_ld16(s + 0x00);
                        v4f s10 = v_ld16(s + 0x10);
                        v4f s20 = v_ld16(s + 0x20);
                        v4f s30 = v_ld16(s + 0x30);
                        v4f s40 = v_ld16(s + 0x40);
                        v4f s50 = v_ld16(s + 0x50);
                        v4f s60 = v_ld16(s + 0x60);
                        v4f s70 = v_ld16(s + 0x70);

                        v4f p_a = v_add(s40, v_mul(dt_x, v_add(lin_a, v_mul(ext_a_pos, damp_m1))));
                        v4f p_b = v_add(v_mul(dt_x, v_add(lin_b, pred_ext_b_pos)), s60);
                        v4f d_a = v_blend(v_mul(half_dt, v_add(ang_a, pred_ext_a_rot)), ones, 0x8);
                        v4f d_b = v_blend(v_mul(half_dt, v_add(ang_b, v_mul(ext_b_rot, damp_m1))), ones, 0x8);

                        v4f q_a = quat_mul_conj_b(s50, d_a);
                        v4f q_b = quat_mul_conj_b(s70, d_b);
                        q_a = v_mul(q_a, v_rsqrt_nr(v_dpps(q_a, q_a, 0xff)));
                        q_b = v_mul(q_b, v_rsqrt_nr(v_dpps(q_b, q_b, 0xff)));

                        v4f r_a = quat_rot_half(q_a, s10);
                        r_a = v_add(r_a, r_a);
                        v4f r_b = quat_inv_rot_half(q_b, s20);
                        r_b = v_add(r_b, r_b);

                        v4f w10 = v_splat(s10, 3);
                        v4f w20 = v_splat(s20, 3);
                        v4f rhs = v_mul(v_splat(s30, 0),
                                        v_add(v_sub(p_b, p_a),
                                              v_sub(v_mul(w20, r_b), v_mul(w10, r_a))));

                        v4f r_a_w = v_blend(r_a, w10, 0x8);
                        v4f r_b_w = v_blend(r_b, w20, 0x8);
                        v4f ra_c9 = v_shuf1(r_a_w, 1, 2, 0, 3);
                        v4f ra_d2 = v_shuf1(r_a_w, 2, 0, 1, 3);
                        v4f c0a = v_sub(v_mul(unit_x_d2, ra_c9), v_mul(unit_x_c9, ra_d2));
                        v4f c1a = v_sub(v_mul(unit_y_d2, ra_c9), v_mul(unit_y_c9, ra_d2));
                        v4f c2a = v_sub(v_mul(unit_z_d2, ra_c9), v_mul(unit_z_c9, ra_d2));

                        v4f rb_c9 = v_shuf1(r_b_w, 1, 2, 0, 3);
                        v4f rb_d2 = v_shuf1(r_b_w, 2, 0, 1, 3);
                        v4f c0b = v_sub(v_mul(unit_x_d2, rb_c9), v_mul(unit_x_c9, rb_d2));
                        v4f c1b = v_sub(v_mul(unit_y_d2, rb_c9), v_mul(unit_y_c9, rb_d2));
                        v4f c2b = v_sub(v_mul(unit_z_d2, rb_c9), v_mul(unit_z_c9, rb_d2));

                        v4f q_ac = v_conj(q_a);
                        v4f q_bc = v_conj(q_b);
                        v4f ja0 = quat_rot_half(q_ac, c0a);
                        v4f ja1 = quat_rot_half(q_ac, c1a);
                        v4f ja2 = quat_rot_half(q_ac, c2a);
                        ja0 = v_add(ja0, ja0);
                        ja1 = v_add(ja1, ja1);
                        ja2 = v_add(ja2, ja2);
                        v4f jb0 = quat_rot_half(q_bc, c0b);
                        v4f jb1 = quat_rot_half(q_bc, c1b);
                        v4f jb2 = quat_rot_half(q_bc, c2b);
                        jb0 = v_add(jb0, jb0);
                        jb1 = v_add(jb1, jb1);
                        jb2 = v_add(jb2, jb2);

                        v4f s30_z = v_splat(s30, 2);
                        v4f sa = v_mul(inv_a, v_mul(s30_z, w10));
                        v4f sb_w = v_splat(v_mul(s30, r_b_w), 3);
                        v4f sb = v_mul(inv_b, sb_w);

                        v4f m00 = v_add(v_mul(sa, v_mul(ja0, ja0)), v_mul(sb, v_mul(jb0, jb0)));
                        v4f m01 = v_add(v_mul(sa, v_mul(ja0, ja1)), v_mul(sb, v_mul(jb0, jb1)));
                        v4f m02 = v_add(v_mul(sa, v_mul(ja0, ja2)), v_mul(sb, v_mul(jb0, jb2)));
                        v4f m11 = v_add(v_mul(sa, v_mul(ja1, ja1)), v_mul(sb, v_mul(jb1, jb1)));
                        v4f m12 = v_add(v_mul(sa, v_mul(ja1, ja2)), v_mul(sb, v_mul(jb1, jb2)));
                        v4f m22 = v_add(v_mul(sa, v_mul(ja2, ja2)), v_mul(sb, v_mul(jb2, jb2)));

                        v4f l01 = v_unpckl(m00, m01);
                        v4f h01 = v_unpckh(m00, m01);
                        v4f r0 = v_add(v_shuf2(h01, m02, 0, 1, 2, 3),
                                       v_add(v_movlh(l01, m02),
                                             v_shuf2(v_movhl(l01, l01), m02, 0, 1, 1, 3)));

                        v4f l12 = v_unpckl(m11, m12);
                        v4f h12 = v_unpckh(m11, m12);
                        v4f rr = v_add(v_shuf2(h12, m22, 0, 1, 2, 3),
                                       v_add(v_movlh(l12, m22),
                                             v_shuf2(v_movhl(l12, l12), m22, 0, 1, 1, 3)));

                        v4f r1 = v_movss_merge(v_shuf1(rr, 0, 0, 1, 1), v_shuf1(r0, 1, 0, 0, 0));
                        v4f r2 = v_movss_merge(rr, v_movhl(r0, r0));
                        v4f inv_m_sum = v_splat(v_add(inv_b, inv_a), 3);
                        r0 = v_add(v_mul(inv_m_sum, unit_x), r0);
                        r1 = v_add(v_mul(inv_m_sum, unit_y), r1);
                        r2 = v_add(v_mul(inv_m_sum, unit_z), r2);

                        v4f diag0 = v_splat(r0, 0);
                        v4f scale = v_andnot_m(v_cmpeq(diag0, zero), v_rcp(diag0));
                        scale = v_min(v_max(scale, ones), max_inv_scale);
                        hk_mat3_mul_cols(&r0, &r1, &r2, scale);

                        v4f inv0, inv1, inv2;
                        mat3_invert_det(r0, r1, r2, &inv0, &inv1, &inv2);

                        v4f imp_raw = v_add(v_mul(v_splat(rhs, 0), inv0),
                                            v_mul(v_splat(rhs, 1), inv1));
                        imp_raw = v_add(v_mul(v_splat(rhs, 2), inv2), imp_raw);
                        imp_raw = v_mul(imp_raw, scale);
                        imp_raw = v_mul(v_splat(s40, 3), imp_raw);

                        v4f lsq = v_dpps(imp_raw, imp_raw, 0x7f);
                        v4f rsq = v_andnot_m(v_cmple(lsq, zero), v_rsqrt_nr(lsq));
                        v4f len = v_mul(lsq, rsq);

                        v4f lim_lin = v_splat(s00, 2);
                        v4f lim_ang = v_splat(s30, 1);
                        v4f imp_lin = v_blendv(imp_raw, v_mul(imp_raw, v_mul(lim_lin, rsq)),
                                               v_cmplt(lim_lin, len));
                        v4f imp_ang = v_blendv(imp_raw, v_mul(imp_raw, v_mul(lim_ang, rsq)),
                                               v_cmplt(lim_ang, len));

                        v4f d_lin = v_add(v_mul(unit_z, v_splat(imp_lin, 2)),
                                          v_add(v_mul(unit_x, v_splat(imp_lin, 0)),
                                                v_mul(unit_y, v_splat(imp_lin, 1))));
                        v4f ia_x = v_splat(imp_ang, 0);
                        v4f ia_y = v_splat(imp_ang, 1);
                        v4f ia_z = v_splat(imp_ang, 2);
                        v4f d_ang_a = v_add(v_mul(ja2, ia_z),
                                            v_add(v_mul(ja0, ia_x), v_mul(ja1, ia_y)));
                        v4f d_ang_b = v_add(v_mul(jb2, ia_z),
                                            v_add(v_mul(jb0, ia_x), v_mul(jb1, ia_y)));
                        d_ang_a = v_mul(s30_z, d_ang_a);
                        d_ang_b = v_mul(v_splat(s30, 3), d_ang_b);

                        ang_a = v_add(ang_a, v_mul(inv_a, d_ang_a));
                        ang_b = v_sub(ang_b, v_mul(inv_b, d_ang_b));
                        lin_a = v_add(lin_a, v_mul(v_splat(inv_a, 3), d_lin));
                        lin_b = v_sub(lin_b, v_mul(v_splat(inv_b, 3), d_lin));

                        v4f old_imp = v_movlh(v_ld8_lo(imp_ptr), v_bcast_f32(imp_ptr + 8));
                        v4f new_imp = v_add(imp_raw, old_imp);
                        v_st8_lo(imp_ptr, new_imp);
                        st_f32(imp_ptr + 8, new_imp.f[2]);
                        imp_ptr += 0x0c;
                        s += 0x80;
                        break;
                    }

                    case 19: {
                        /* 1D distance limit with quaternion frames (0x11b8651..0x11b8b5c). */
                        v4f s00 = v_ld16(s + 0x00);
                        v4f s10 = v_ld16(s + 0x10);
                        v4f s20 = v_ld16(s + 0x20);
                        v4f s30 = v_ld16(s + 0x30);
                        v4f s40 = v_ld16(s + 0x40);
                        v4f s50 = v_ld16(s + 0x50);
                        v4f s60 = v_ld16(s + 0x60);

                        v4f p_a = v_add(lin_a, v_mul(ext_a_pos, damp_m1));
                        v4f d_a = v_blend(v_mul(half_dt, v_add(ang_a, pred_ext_a_rot)), ones, 0x8);
                        v4f d_b = v_blend(v_mul(half_dt, v_add(ang_b, v_mul(ext_b_rot, damp_m1))), ones, 0x8);

                        v4f q_a = quat_mul_conj_b(s40, d_a);
                        v4f q_b = quat_mul_conj_b(s60, d_b);
                        q_a = v_mul(q_a, v_rsqrt_nr(v_dpps(q_a, q_a, 0xff)));
                        q_b = v_mul(q_b, v_rsqrt_nr(v_dpps(q_b, q_b, 0xff)));

                        v4f r_a = quat_rot_half(q_a, s10);
                        r_a = v_mul(v_splat(s10, 3), v_add(r_a, r_a));
                        v4f r_b = quat_inv_rot_half(q_b, s20);
                        r_b = v_mul(v_splat(s20, 3), v_add(r_b, r_b));

                        v4f w_a = v_add(v_add(s30, v_mul(dt_x, p_a)), r_a);
                        v4f w_b = v_add(v_add(v_mul(dt_x, v_add(lin_b, pred_ext_b_pos)), s50), r_b);
                        v4f delta = v_sub(w_a, w_b);
                        v4f lsq = v_dpps(delta, delta, 0x7f);
                        v4f rsq = v_rsqrt_nr(lsq);
                        v4u tiny = v_cmplt(lsq, len_sq_eps);
                        v4f dist = v_andnot_m(tiny, v_mul(lsq, rsq));

                        v4f max_d = v_splat(s00, 2);
                        v4f min_d = v_splat(s00, 1);
                        v4f clamped = v_blendv(dist, max_d, v_cmplt(max_d, dist));
                        clamped = v_blendv(clamped, min_d, v_cmplt(dist, min_d));
                        v4f err = v_sub(clamped, dist);
                        if (!fcmp_je(err.f[0], 0.0f)) {
                            v4f n = v_blendv(v_mul(rsq, delta), unit_x, tiny);
                            v4f n_c9 = v_shuf1(n, 1, 2, 0, 3);
                            v4f ca = v_sub(v_mul(r_a, n_c9), v_mul(v_shuf1(r_a, 1, 2, 0, 3), n));
                            v4f cb = v_sub(v_mul(n_c9, r_b), v_mul(n, v_shuf1(r_b, 1, 2, 0, 3)));
                            v4f ca_sq = v_shuf1(v_mul(ca, ca), 1, 2, 0, 3);
                            v4f cb_sq = v_shuf1(v_mul(cb, cb), 1, 2, 0, 3);
                            v4f inv_eff_v = v_blend(v_add(v_mul(inv_a, ca_sq), v_mul(inv_b, cb_sq)),
                                                    v_max(v_add(inv_b, inv_a), len_sq_eps), 0x8);
                            inv_eff_v = v_hadd(inv_eff_v, inv_eff_v);
                            inv_eff_v = v_hadd(inv_eff_v, inv_eff_v);
                            v4f imp = v_mul(v_splat(s30, 3),
                                            v_mul(v_mul(v_splat(s00, 3), err),
                                                  v_rcp_nr(inv_eff_v)));

                            v4f qa_c = v_conj(q_a);
                            v4f qb_c = v_conj(q_b);
                            v4f wa = quat_rot_half(qa_c, v_mul(v_shuf1(ca, 1, 2, 0, 3), imp));
                            v4f wb = quat_rot_half(qb_c, v_mul(v_shuf1(cb, 1, 2, 0, 3), imp));
                            wa = v_add(wa, wa);
                            wb = v_add(wb, wb);

                            v4f lin_imp = v_mul(n, imp);
                            ang_a = v_add(ang_a, v_mul(inv_a, wa));
                            ang_b = v_sub(ang_b, v_mul(inv_b, wb));
                            lin_a = v_add(lin_a, v_mul(v_splat(inv_a, 3), lin_imp));
                            lin_b = v_sub(lin_b, v_mul(v_splat(inv_b, 3), lin_imp));
                            st_f32(imp_ptr, imp.f[0] + ld_f32(imp_ptr));
                        }
                        imp_ptr += 4;
                        s += 0x70;
                        break;
                    }

                    case 29:
                        /* Override body inverse inertia / mass vectors. */
                        inv_a = v_ld16(s + 0x00);
                        inv_b = v_ld16(s + 0x10);
                        s += 0x20;
                        break;

                    case 31: {
                        /* Couple angular velocities into linear velocities & pseudo-states. */
                        v4f m0 = v_ld16(s + 0x00);
                        v4f m1 = v_ld16(s + 0x10);
                        v4f m2 = v_ld16(s + 0x20);
                        v4f m3 = v_ld16(s + 0x30);
                        v4f m4 = v_ld16(s + 0x40);
                        v4f m5 = v_ld16(s + 0x50);
                        v4f d_lin_a = v_add(v_mul(v_splat(ang_a, 2), m2),
                                            v_add(v_mul(v_splat(ang_a, 0), m0),
                                                  v_mul(v_splat(ang_a, 1), m1)));
                        v4f d_lin_b = v_add(v_mul(v_splat(ang_b, 2), m5),
                                            v_add(v_mul(v_splat(ang_b, 0), m3),
                                                  v_mul(v_splat(ang_b, 1), m4)));
                        v4f d_ext_a = v_add(v_mul(ext_a_rot_z, m2),
                                            v_add(v_mul(ext_a_rot_x, m0),
                                                  v_mul(ext_a_rot_y, m1)));
                        v4f d_ext_b = v_add(v_mul(v_splat(ext_b_rot, 2), m5),
                                            v_add(v_mul(v_splat(ext_b_rot, 0), m3),
                                                  v_mul(v_splat(ext_b_rot, 1), m4)));
                        lin_a = v_add(lin_a, d_lin_a);
                        ext_a_pos = v_add(ext_a_pos, d_ext_a);
                        lin_b = v_add(lin_b, d_lin_b);
                        ext_b_rot = v_add(ext_b_rot, d_ext_b);
                        s += 0x60;
                        break;
                    }

                    case 33: {
                        /* 3D angular motor/orientation constraint (0x11b8c9a..0x11b95ea). */
                        v4f s00 = v_ld16(s + 0x00);
                        v4f s10 = v_ld16(s + 0x10);
                        v4f s20 = v_ld16(s + 0x20);
                        v4f s30 = v_ld16(s + 0x30);
                        v4f s50 = v_ld16(s + 0x50);
                        v4f s60 = v_ld16(s + 0x60);

                        v4f d_a = v_blend(v_mul(half_dt, v_add(ang_a, pred_ext_a_rot)), ones, 0x8);
                        v4f d_b = v_blend(v_mul(half_dt, v_add(ang_b, v_mul(ext_b_rot, damp_m1))), ones, 0x8);
                        v4f q_a = quat_mul_conj_b(s50, d_a);
                        v4f q_b = quat_mul_conj_b(s60, d_b);
                        q_a = v_mul(q_a, v_rsqrt_nr(v_dpps(q_a, q_a, 0xff)));
                        q_b = v_mul(q_b, v_rsqrt_nr(v_dpps(q_b, q_b, 0xff)));

                        v4f qa_rel = quat_mul(q_a, s10);
                        v4f qb_rel = quat_mul(q_b, s20);
                        v4f q_err = quat_mul_conj_b(qa_rel, qb_rel);
                        v4f rhs = v_neg_all(v_mul(v_splat(s00, 1), q_err));

                        v4f e0 = v_xor_u(v_shuf1(q_err, 3, 2, 1, 0),
                                         0u, 0x80000000u, 0u, 0x80000000u);
                        v4f e1 = v_xor_u(v_shuf1(q_err, 2, 3, 0, 1),
                                         0u, 0u, 0x80000000u, 0x80000000u);
                        v4f e2 = v_xor_u(v_shuf1(q_err, 1, 0, 3, 2),
                                         0x80000000u, 0u, 0u, 0x80000000u);

                        v4f mb0, mb1, mb2;
                        quat_to_mat3_cols(v_conj(s20), &mb0, &mb1, &mb2);
                        v4f jb0 = v_mul(v_or(v_dpps(mb0, e0, 0x71),
                                             v_or(v_dpps(mb1, e0, 0x72), v_dpps(mb2, e0, 0x74))), half);
                        v4f jb1 = v_mul(v_or(v_dpps(mb0, e1, 0x71),
                                             v_or(v_dpps(mb1, e1, 0x72), v_dpps(mb2, e1, 0x74))), half);
                        v4f jb2 = v_mul(v_or(v_dpps(mb0, e2, 0x71),
                                             v_or(v_dpps(mb1, e2, 0x72), v_dpps(mb2, e2, 0x74))), half);

                        v4f t0, t1, t2;
                        mat3_transpose(e0, e1, e2, &t0, &t1, &t2);
                        v4f ma0, ma1, ma2;
                        quat_to_mat3_cols(v_conj(s10), &ma0, &ma1, &ma2);
                        v4f ja0 = v_mul(v_or(v_dpps(ma0, t0, 0x71),
                                             v_or(v_dpps(ma1, t0, 0x72), v_dpps(ma2, t0, 0x74))), neg_half);
                        v4f ja1 = v_mul(v_or(v_dpps(ma0, t1, 0x71),
                                             v_or(v_dpps(ma1, t1, 0x72), v_dpps(ma2, t1, 0x74))), neg_half);
                        v4f ja2 = v_mul(v_or(v_dpps(ma0, t2, 0x71),
                                             v_or(v_dpps(ma1, t2, 0x72), v_dpps(ma2, t2, 0x74))), neg_half);

                        v4f m00 = v_add(v_mul(inv_b, v_mul(jb0, jb0)), v_mul(inv_a, v_mul(ja0, ja0)));
                        v4f m01 = v_add(v_mul(inv_b, v_mul(jb0, jb1)), v_mul(inv_a, v_mul(ja0, ja1)));
                        v4f m02 = v_add(v_mul(inv_b, v_mul(jb0, jb2)), v_mul(inv_a, v_mul(ja0, ja2)));
                        v4f m11 = v_add(v_mul(inv_b, v_mul(jb1, jb1)), v_mul(inv_a, v_mul(ja1, ja1)));
                        v4f m12 = v_add(v_mul(inv_b, v_mul(jb1, jb2)), v_mul(inv_a, v_mul(ja1, ja2)));
                        v4f m22 = v_add(v_mul(inv_b, v_mul(jb2, jb2)), v_mul(inv_a, v_mul(ja2, ja2)));

                        v4f l01 = v_unpckl(m00, m01);
                        v4f h01 = v_unpckh(m00, m01);
                        v4f r0 = v_add(v_shuf2(h01, m02, 0, 1, 2, 3),
                                       v_add(v_movlh(l01, m02),
                                             v_shuf2(v_movhl(l01, l01), m02, 0, 1, 1, 3)));
                        v4f l12 = v_unpckl(m11, m12);
                        v4f h12 = v_unpckh(m11, m12);
                        v4f rr = v_add(v_shuf2(h12, m22, 0, 1, 2, 3),
                                       v_add(v_movlh(l12, m22),
                                             v_shuf2(v_movhl(l12, l12), m22, 0, 1, 1, 3)));
                        v4f r1 = v_movss_merge(v_shuf1(rr, 0, 0, 1, 1), v_shuf1(r0, 1, 0, 0, 0));
                        v4f r2 = v_movss_merge(rr, v_movhl(r0, r0));

                        v4f diag0 = v_splat(r0, 0);
                        v4f scale = v_andnot_m(v_cmpeq(diag0, zero), v_rcp(diag0));
                        scale = v_min(v_max(scale, ones), max_inv_scale);
                        hk_mat3_mul_cols(&r0, &r1, &r2, scale);

                        v4f inv0, inv1, inv2;
                        mat3_invert_det(r0, r1, r2, &inv0, &inv1, &inv2);

                        v4f imp_raw = v_add(v_mul(v_splat(rhs, 0), inv0),
                                            v_mul(v_splat(rhs, 1), inv1));
                        imp_raw = v_add(v_mul(v_splat(rhs, 2), inv2), imp_raw);
                        imp_raw = v_mul(imp_raw, scale);
                        imp_raw = v_mul(v_splat(s30, 3), imp_raw);

                        v4f lsq = v_dpps(imp_raw, imp_raw, 0x7f);
                        v4f rsq = v_andnot_m(v_cmple(lsq, zero), v_rsqrt_nr(lsq));
                        v4f len = v_mul(lsq, rsq);
                        v4f lim = v_splat(s00, 2);
                        v4f imp_c = v_blendv(imp_raw, v_mul(imp_raw, v_mul(lim, rsq)),
                                             v_cmplt(lim, len));

                        v4f ic_x = v_splat(imp_c, 0);
                        v4f ic_y = v_splat(imp_c, 1);
                        v4f ic_z = v_splat(imp_c, 2);
                        v4f d_ang_a = v_add(v_mul(ja2, ic_z),
                                            v_add(v_mul(ja0, ic_x), v_mul(ja1, ic_y)));
                        v4f d_ang_b = v_add(v_mul(jb2, ic_z),
                                            v_add(v_mul(jb0, ic_x), v_mul(jb1, ic_y)));
                        ang_a = v_add(ang_a, v_mul(inv_a, d_ang_a));
                        ang_b = v_add(ang_b, v_mul(inv_b, d_ang_b));

                        v4f old_imp = v_movlh(v_ld8_lo(imp_ptr), v_bcast_f32(imp_ptr + 8));
                        v4f new_imp = v_add(imp_c, old_imp);
                        v_st8_lo(imp_ptr, new_imp);
                        st_f32(imp_ptr + 8, new_imp.f[2]);
                        imp_ptr += 0x0c;
                        s += 0x70;
                        break;
                    }

                    case 36: {
                        /* 3D coupled linear+angular box-constrained PGS (0x11b95ef..0x11b9fe7). */
                        v4f s00 = v_ld16(s + 0x00);
                        v4f s10 = v_ld16(s + 0x10);
                        v4f s20 = v_ld16(s + 0x20);
                        v4f s30 = v_ld16(s + 0x30);
                        v4f s40 = v_ld16(s + 0x40);
                        v4f s50 = v_ld16(s + 0x50);
                        v4f s60 = v_ld16(s + 0x60);
                        v4f s70 = v_ld16(s + 0x70);
                        v4f s80 = v_ld16(s + 0x80);
                        v4f s90 = v_ld16(s + 0x90);
                        v4f sa0 = v_ld16(s + 0xa0);
                        v4f sb0 = v_ld16(s + 0xb0);

                        v4f d_a = v_blend(v_mul(half_dt, v_add(ang_a, pred_ext_a_rot)), ones, 0x8);
                        v4f d_b = v_blend(v_mul(half_dt, v_add(ang_b, v_mul(ext_b_rot, damp_m1))), ones, 0x8);
                        v4f q_a = quat_mul_conj_b(sa0, d_a);
                        v4f q_b = quat_mul_conj_b(sb0, d_b);
                        q_a = v_mul(q_a, v_rsqrt_nr(v_dpps(q_a, q_a, 0xff)));
                        q_b = v_mul(q_b, v_rsqrt_nr(v_dpps(q_b, q_b, 0xff)));

                        v4f r_a = quat_rot_half(q_a, s40);
                        v4f r_b = quat_rot_half(q_b, s50);

                        v4f ma0, ma1, ma2;
                        quat_to_mat3_cols(v_conj(q_a), &ma0, &ma1, &ma2);
                        v4f mb0, mb1, mb2;
                        quat_to_mat3_cols(v_conj(q_b), &mb0, &mb1, &mb2);

                        v4f r_a2 = v_add(r_a, r_a);
                        v4f rax = v_splat(r_a2, 0), ray = v_splat(r_a2, 1), raz = v_splat(r_a2, 2);
                        v4f ja0 = v_sub(v_mul(raz, ma1), v_mul(ray, ma2));
                        v4f ja1 = v_sub(v_mul(rax, ma2), v_mul(raz, ma0));
                        v4f ja2 = v_sub(v_mul(ray, ma0), v_mul(rax, ma1));

                        v4f r_b2 = v_add(r_b, r_b);
                        v4f rbx = v_splat(r_b2, 0), rby = v_splat(r_b2, 1), rbz = v_splat(r_b2, 2);
                        v4f jb0 = v_sub(v_mul(rbz, mb1), v_mul(rby, mb2));
                        v4f jb1 = v_sub(v_mul(rbx, mb2), v_mul(rbz, mb0));
                        v4f jb2 = v_sub(v_mul(rby, mb0), v_mul(rbx, mb1));

                        v4f ia_j0 = v_mul(inv_a, ja0);
                        v4f ia_j1 = v_mul(inv_a, ja1);
                        v4f ia_j2 = v_mul(inv_a, ja2);
                        v4f da_d = v_or(v_dpps(ia_j0, ja0, 0x71),
                                        v_or(v_dpps(ia_j1, ja1, 0x72), v_dpps(ia_j2, ja2, 0x74)));
                        v4f da_o = v_or(v_dpps(ia_j0, ja1, 0x71),
                                        v_or(v_dpps(ia_j1, ja2, 0x72), v_dpps(ia_j2, ja0, 0x74)));

                        v4f ib_j0 = v_mul(inv_b, jb0);
                        v4f ib_j1 = v_mul(inv_b, jb1);
                        v4f ib_j2 = v_mul(inv_b, jb2);
                        v4f db_d = v_or(v_dpps(ib_j0, jb0, 0x71),
                                        v_or(v_dpps(ib_j1, jb1, 0x72), v_dpps(ib_j2, jb2, 0x74)));
                        v4f db_o = v_or(v_dpps(ib_j0, jb1, 0x71),
                                        v_or(v_dpps(ib_j1, jb2, 0x72), v_dpps(ib_j2, jb0, 0x74)));

                        v4f diag = v_add(v_splat(v_add(inv_b, inv_a), 3), v_add(da_d, db_d));
                        v4f off = v_add(da_o, db_o);

                        v4f p_b = v_add(v_mul(dt_x, v_add(lin_b, pred_ext_b_pos)), s90);
                        v4f p_a = v_add(v_mul(dt_x, v_add(lin_a, v_mul(ext_a_pos, damp_m1))), s80);
                        v4f diff = v_sub(v_add(p_b, v_sub(r_b2, r_a2)), p_a);
                        v4f lsq = v_dpps(diff, diff, 0x7f);
                        v4f rsq = v_andnot_m(v_cmple(lsq, zero), v_rsqrt_nr(lsq));
                        v4f dir = v_blendv(unit_x, v_mul(diff, rsq), v_cmplt(len_sq_eps, lsq));
                        v4f dist = v_mul(lsq, rsq);

                        v4f dir_c9 = v_shuf1(dir, 1, 2, 0, 3);
                        v4f v0 = v_add(v_add(v_mul(dir, s00), v_mul(dir_c9, s10)),
                                       v_shuf1(v_mul(dir, s10), 2, 0, 1, 3));
                        v4f v1 = v_add(v_add(v_mul(dir, s20), v_mul(dir_c9, s30)),
                                       v_shuf1(v_mul(dir, s30), 2, 0, 1, 3));

                        v4f w70 = v_splat(s70, 3);
                        v4f diff_dist = v_sub(dist, v_splat(s60, 3));
                        v4f f = v_mul(dist, v_rcp_nr(w70));
                        f = v_andnot_m(v_cmpeq(w70, zero), f);
                        f = v_max(v_sub(f, v_splat(s20, 3)), zero);
                        f = v_and_m(v_cmplt(zero, diff_dist), f);
                        v4f a0v = v_abs(v0), a1v = v_abs(v1);
                        v4f lim = v_add(a0v, v_mul(v_sub(a1v, a0v), f));

                        v4f t_a = quat_rot_half(q_a, s60);
                        v4f t_b = quat_rot_half(q_b, s70);
                        t_a = v_add(t_a, t_a);
                        t_b = v_add(t_b, t_b);
                        v4f rhs = v_mul(v_splat(s30, 3), v_sub(v_sub(diff, t_a), t_b));

                        v4f x = mat3_sym_solve_exact(diag, off, rhs);
                        v4f lower = v_xor_u(lim, 0x80000000u, 0x80000000u, 0x80000000u, 0u);
                        x = pgs_box_solve_4(diag, off, rhs, x, lower, lim);

                        v4f xx = v_splat(x, 0), xy = v_splat(x, 1), xz = v_splat(x, 2);
                        v4f d_ang_a = v_mul(v_splat(s40, 3),
                                            v_add(v_mul(ja2, xz),
                                                  v_add(v_mul(ja0, xx), v_mul(ja1, xy))));
                        v4f d_ang_b = v_mul(v_splat(s50, 3),
                                            v_add(v_mul(jb2, xz),
                                                  v_add(v_mul(jb0, xx), v_mul(jb1, xy))));
                        /* Verify 11b9f1c/11b9f59: s40.w scales ja (d_ang_a), s50.w scales jb (d_ang_b). */
                        ang_a = v_add(ang_a, v_mul(inv_a, d_ang_a));
                        ang_b = v_sub(ang_b, v_mul(inv_b, d_ang_b));
                        lin_a = v_add(lin_a, v_mul(v_splat(inv_a, 3), x));
                        lin_b = v_sub(lin_b, v_mul(v_splat(inv_b, 3), x));

                        v4f old_imp = v_movlh(v_ld8_lo(imp_ptr), v_bcast_f32(imp_ptr + 8));
                        v4f new_imp = v_add(x, old_imp);
                        v_st8_lo(imp_ptr, new_imp);
                        st_f32(imp_ptr + 8, new_imp.f[2]);
                        imp_ptr += 0x0c;
                        s += 0xc0;
                        break;
                    }

                    case 37: {
                        /* 3D angular box-constrained PGS (0x11b9fec..0x11baa9f). */
                        v4f s00 = v_ld16(s + 0x00);
                        v4f s10 = v_ld16(s + 0x10);
                        v4f s20 = v_ld16(s + 0x20);
                        v4f s30 = v_ld16(s + 0x30);
                        v4f s40 = v_ld16(s + 0x40);
                        v4f s50 = v_ld16(s + 0x50);
                        v4f s60 = v_ld16(s + 0x60);
                        v4f s70 = v_ld16(s + 0x70);
                        v4f sa0 = v_ld16(s + 0xa0);
                        v4f sb0 = v_ld16(s + 0xb0);

                        v4f d_a = v_blend(v_mul(half_dt, v_add(ang_a, pred_ext_a_rot)), ones, 0x8);
                        v4f d_b = v_blend(v_mul(half_dt, v_add(ang_b, v_mul(ext_b_rot, damp_m1))), ones, 0x8);
                        v4f q_a = quat_mul_conj_b(sa0, d_a);
                        v4f q_b = quat_mul_conj_b(sb0, d_b);
                        q_a = v_mul(q_a, v_rsqrt_nr(v_dpps(q_a, q_a, 0xff)));
                        q_b = v_mul(q_b, v_rsqrt_nr(v_dpps(q_b, q_b, 0xff)));

                        v4f qa_rel = quat_mul(q_a, s40);
                        v4f qb_rel = quat_mul(q_b, s50);
                        v4f q_err = quat_mul_conj_b(qa_rel, qb_rel);
                        v4f lsq = v_dpps(q_err, q_err, 0x7f);
                        v4f rsq = v_andnot_m(v_cmple(lsq, zero), v_rsqrt_nr(lsq));
                        v4f dir = v_blendv(unit_x, v_mul(q_err, rsq), v_cmplt(len_sq_eps, lsq));

                        v4f dir_c9 = v_shuf1(dir, 1, 2, 0, 3);
                        v4f v0 = v_add(v_add(v_mul(dir, s00), v_mul(dir_c9, s10)),
                                       v_shuf1(v_mul(dir, s10), 2, 0, 1, 3));
                        v4f v1 = v_add(v_add(v_mul(dir, s20), v_mul(dir_c9, s30)),
                                       v_shuf1(v_mul(dir, s30), 2, 0, 1, 3));

                        v4f w30 = v_splat(s30, 3);
                        v4f one_m_w30 = v_mul(half, v_sub(ones, w30));
                        v4f a0v = v_abs(v0), a1v = v_abs(v1);
                        v4f f = v_mul(lsq, v_rcp_nr(one_m_w30));
                        f = v_andnot_m(v_cmpeq(one_m_w30, zero), f);
                        f = v_max(v_sub(f, v_splat(s00, 3)), zero);
                        v4f two_w = v_sub(ones, v_add(lsq, lsq));
                        f = v_and_m(v_cmplt(two_w, v_splat(s20, 3)), f);
                        v4f lim = v_add(a0v, v_mul(v_sub(a1v, a0v), f));

                        v4f q_e7 = quat_mul(q_err, s70);
                        v4f q_6e7 = quat_mul_conj_b(s60, q_e7);
                        v4f rhs_pos = v_mul(v_splat(s10, 3), q_6e7);
                        v4f rhs_neg = v_neg_all(rhs_pos);

                        v4f e0 = v_xor_u(v_shuf1(q_6e7, 3, 2, 1, 0),
                                         0u, 0x80000000u, 0u, 0x80000000u);
                        v4f e1 = v_xor_u(v_shuf1(q_6e7, 2, 3, 0, 1),
                                         0u, 0u, 0x80000000u, 0x80000000u);
                        v4f e2 = v_xor_u(v_shuf1(q_6e7, 1, 0, 3, 2),
                                         0x80000000u, 0u, 0u, 0x80000000u);

                        v4f mb0, mb1, mb2;
                        quat_to_mat3_cols(v_conj(quat_mul(s50, s70)), &mb0, &mb1, &mb2);
                        v4f jb0 = v_mul(v_or(v_dpps(mb0, e0, 0x71),
                                             v_or(v_dpps(mb1, e0, 0x72), v_dpps(mb2, e0, 0x74))), half);
                        v4f jb1 = v_mul(v_or(v_dpps(mb0, e1, 0x71),
                                             v_or(v_dpps(mb1, e1, 0x72), v_dpps(mb2, e1, 0x74))), half);
                        v4f jb2 = v_mul(v_or(v_dpps(mb0, e2, 0x71),
                                             v_or(v_dpps(mb1, e2, 0x72), v_dpps(mb2, e2, 0x74))), half);

                        v4f t0, t1, t2;
                        mat3_transpose(e0, e1, e2, &t0, &t1, &t2);
                        v4f ma0, ma1, ma2;
                        quat_to_mat3_cols(v_conj(quat_mul(s40, s60)), &ma0, &ma1, &ma2);
                        v4f ja0 = v_mul(v_or(v_dpps(ma0, t0, 0x71),
                                             v_or(v_dpps(ma1, t0, 0x72), v_dpps(ma2, t0, 0x74))), neg_half);
                        v4f ja1 = v_mul(v_or(v_dpps(ma0, t1, 0x71),
                                             v_or(v_dpps(ma1, t1, 0x72), v_dpps(ma2, t1, 0x74))), neg_half);
                        v4f ja2 = v_mul(v_or(v_dpps(ma0, t2, 0x71),
                                             v_or(v_dpps(ma1, t2, 0x72), v_dpps(ma2, t2, 0x74))), neg_half);

                        v4f ia_j0 = v_mul(inv_a, ja0);
                        v4f ia_j1 = v_mul(inv_a, ja1);
                        v4f ia_j2 = v_mul(inv_a, ja2);
                        v4f da_d = v_or(v_dpps(ia_j0, ja0, 0x71),
                                        v_or(v_dpps(ia_j1, ja1, 0x72), v_dpps(ia_j2, ja2, 0x74)));
                        v4f da_o = v_or(v_dpps(ia_j0, ja1, 0x71),
                                        v_or(v_dpps(ia_j1, ja2, 0x72), v_dpps(ia_j2, ja0, 0x74)));

                        v4f ib_j0 = v_mul(inv_b, jb0);
                        v4f ib_j1 = v_mul(inv_b, jb1);
                        v4f ib_j2 = v_mul(inv_b, jb2);
                        v4f db_d = v_or(v_dpps(ib_j0, jb0, 0x71),
                                        v_or(v_dpps(ib_j1, jb1, 0x72), v_dpps(ib_j2, jb2, 0x74)));
                        v4f db_o = v_or(v_dpps(ib_j0, jb1, 0x71),
                                        v_or(v_dpps(ib_j1, jb2, 0x72), v_dpps(ib_j2, jb0, 0x74)));

                        v4f diag = v_add(da_d, db_d);
                        v4f off = v_add(da_o, db_o);
                        v4f x;
                        {
                            /* 11ba826..11ba931 uses rhs_pos for adj_diag and rhs_neg for adj_off. */
                            v4f m = v_max(v_abs(diag), v_abs(off));
                            v4f m10 = v_max(v_splat(m, 1), v_splat(m, 0));
                            m = v_max(v_splat(m, 2), m10);
                            v4f sc = v_andnot_m(v_cmpeq(m, zero), v_div(ones, m));
                            v4f o = v_mul(off, sc);
                            v4f o_12 = v_mul(v_shuf1(o, 1, 2, 0, 3), v_shuf1(o, 2, 0, 1, 3));
                            v4f d = v_mul(diag, sc);
                            v4f d_12 = v_mul(v_shuf1(d, 1, 2, 0, 3), v_shuf1(d, 2, 0, 1, 3));
                            v4f det_b = v_mul(o, o_12);
                            v4f det_acc = v_add(v_mul(d, d_12), v_add(det_b, det_b));
                            v4f adj_off = v_sub(o_12, v_mul(o, v_shuf1(d, 2, 0, 1, 3)));
                            v4f o_sq = v_shuf1(v_mul(o, o), 1, 2, 0, 3);
                            v4f adj_diag = v_sub(o_sq, d_12);
                            v4f det = v_sub(v_splat(det_acc, 0), v_dpps(d, o_sq, 0x7f));
                            v4f inv_det = v_and_m(v_cmplt(v_dup(1.1920928955078125e-7f), v_abs(det)),
                                                  v_rcp_nr(det));
                            v4f k = v_mul(sc, inv_det);
                            adj_diag = v_mul(adj_diag, k);
                            adj_off = v_mul(adj_off, k);
                            v4f t0 = v_mul(rhs_pos, adj_diag);
                            v4f t1 = v_mul(v_shuf1(rhs_neg, 1, 2, 0, 3), adj_off);
                            v4f t2 = v_shuf1(v_mul(rhs_neg, adj_off), 2, 0, 1, 3);
                            x = v_add(t2, v_add(t1, t0));
                        }
                        v4f lower = v_xor_u(lim, 0x80000000u, 0x80000000u, 0x80000000u, 0u);
                        x = pgs_box_solve_4(diag, off, rhs_neg, x, lower, lim);

                        v4f xx = v_splat(x, 0), xy = v_splat(x, 1), xz = v_splat(x, 2);
                        v4f d_ang_a = v_add(v_mul(ja2, xz),
                                            v_add(v_mul(ja0, xx), v_mul(ja1, xy)));
                        v4f d_ang_b = v_add(v_mul(jb2, xz),
                                            v_add(v_mul(jb0, xx), v_mul(jb1, xy)));
                        ang_a = v_add(ang_a, v_mul(inv_a, d_ang_a));
                        ang_b = v_add(ang_b, v_mul(inv_b, d_ang_b));

                        v4f old_imp = v_movlh(v_ld8_lo(imp_ptr), v_bcast_f32(imp_ptr + 8));
                        v4f new_imp = v_add(x, old_imp);
                        v_st8_lo(imp_ptr, new_imp);
                        st_f32(imp_ptr + 8, new_imp.f[2]);
                        imp_ptr += 0x0c;
                        s += 0xc0;
                        break;
                    }

                    default:
                        /* Inactive JT1 entries (1,2,4,16,18,20..28,30,32,34,35) and >37. */
                        done = 1;
                        break;
                    }
                }
            }

            /* Store updated linear & angular velocities back, preserving vel+0x18..0x1f. */
            v4f ang_a_yz = v_shuf1(ang_a, 1, 2, 0, 0);
            v_st16(vel_a, v_blend(lin_a, ang_a_yz, 0x8));
            v_st8_lo(vel_a + 0x10, ang_a_yz);

            v4f ang_b_yz = v_shuf1(ang_b, 1, 2, 0, 0);
            v_st16(vel_b, v_blend(lin_b, ang_b_yz, 0x8));
            v_st8_lo(vel_b + 0x10, ang_b_yz);

            /* Advance impulse stream past this constraint's impulse block. */
            const int32_t imp_bytes = (int32_t)((uint32_t)num_imp << 2);
            imp_it.cur += (int64_t)imp_bytes;
            if (--imp_it.chunk_left <= 0) {
                (void)hk_stream_next_chunk(&imp_it);
            }

            /* Advance schema stream to the next constraint. */
            if (--schema_it.chunk_left > 0) {
                schema_it.cur += size16;
                schema_base = schema_it.cur;
            } else {
                schema_base = hk_stream_next_chunk(&schema_it);
            }
        } while (schema_base != NULL);
    }

    /* Optional tail call to 0x11bb0b0 (6 GPR + 2 stack args, drops a2). */
    if ((step_info[0x20] & 2u) != 0u) {
        const uint64_t gpr[6] = {a0, a1, a3, a4, a5, a6};
        const uint64_t stk[2] = {a7, a8};
        __atomic_add_fetch(&g_tail_calls, 1u, __ATOMIC_RELAXED);
        (void)bbcpu_call_abi_ext(cpu, (uintptr_t)(g_image_base + HK_GENERIC_TAIL_OFFSET),
                                 6, gpr, 2, stk, NULL);
    }
}

static BB_HG_ABI void native_havok_generic_solve(uint64_t a0, uint64_t a1, uint64_t a2,
                                                 uint64_t a3, uint64_t a4, uint64_t a5,
                                                 uint64_t a6, uint64_t a7, uint64_t a8) {
    __atomic_add_fetch(&g_calls_native, 1u, __ATOMIC_RELAXED);
    havok_generic_solve_core(NULL, a0, a1, a2, a3, a4, a5, a6, a7, a8);
}

static void native_havok_generic_solve_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    __atomic_add_fetch(&g_calls_rc, 1u, __ATOMIC_RELAXED);

    const uint64_t rsp = regs->r[REG_RSP];
    const uint64_t ret_addr = ld_u64((const void *)(uintptr_t)rsp);
    const uint64_t a6 = ld_u64((const void *)(uintptr_t)(rsp + 0x08u));
    const uint64_t a7 = ld_u64((const void *)(uintptr_t)(rsp + 0x10u));
    const uint64_t a8 = ld_u64((const void *)(uintptr_t)(rsp + 0x18u));

    havok_generic_solve_core(cpu,
                             regs->r[REG_RDI], regs->r[REG_RSI], regs->r[REG_RDX],
                             regs->r[REG_RCX], regs->r[REG_R8], regs->r[REG_R9],
                             a6, a7, a8);

    regs->r[REG_RSP] = rsp + 8u;
    regs->rip = ret_addr;
}

static int havok_generic_enabled(void) {
    if (!bbcpu_enabled()) return 0;
    const char *env = getenv("BB_NATIVE_HAVOK");
    return env && *env == '1';
}

void runtime_havok_generic_native_load(uint64_t image_base) {
    if (!havok_generic_enabled()) return;
    g_image_base = image_base;

    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + HK_GENERIC_SOLVE_OFFSET);
    const uint64_t h = fnv1a_64(code, HK_GENERIC_SOLVE_SIZE);
    if (h != HK_GENERIC_SOLVE_FNV1A) {
        printf("Havok generic native: unexpected solveJacobians (0x%x), left to the game\n",
               HK_GENERIC_SOLVE_OFFSET);
        return;
    }

    bbcpu_set_native(image_base + HK_GENERIC_SOLVE_OFFSET,
                     (const void *)native_havok_generic_solve);
    bbcpu_set_native_rc(image_base + HK_GENERIC_SOLVE_OFFSET,
                        native_havok_generic_solve_rc);
    bbcpu_recomp_exclude(image_base + HK_GENERIC_SOLVE_OFFSET,
                         HK_GENERIC_SOLVE_SIZE);
    g_installed = 1;
    printf("Havok generic native: enabled solveJacobians (0x%x)\n",
           HK_GENERIC_SOLVE_OFFSET);
}

void runtime_havok_generic_native_report(void) {
    if (!g_installed) return;
    const uint64_t n = __atomic_load_n(&g_calls_native, __ATOMIC_RELAXED);
    const uint64_t rc = __atomic_load_n(&g_calls_rc, __ATOMIC_RELAXED);
    const uint64_t tail = __atomic_load_n(&g_tail_calls, __ATOMIC_RELAXED);
    printf("Havok generic native: native=%llu rc=%llu tail=%llu\n",
           (unsigned long long)n,
           (unsigned long long)rc,
           (unsigned long long)tail);
}

#ifdef BB_HAVOK_GENERIC_NATIVE_TEST_EXPORTS
void runtime_havok_generic_native_get_test_hook(const void **out_native,
                                                BbNativeRc *out_rc,
                                                uint64_t *out_offset,
                                                size_t *out_size) {
    if (out_native) *out_native = (const void *)native_havok_generic_solve;
    if (out_rc) *out_rc = native_havok_generic_solve_rc;
    if (out_offset) *out_offset = HK_GENERIC_SOLVE_OFFSET;
    if (out_size) *out_size = HK_GENERIC_SOLVE_SIZE;
}

void runtime_havok_generic_native_set_test_image_base(uint64_t image_base) {
    g_image_base = image_base;
}
#endif

#else
void runtime_havok_generic_native_load(uint64_t image_base) { (void)image_base; }
void runtime_havok_generic_native_report(void) {}
#endif
