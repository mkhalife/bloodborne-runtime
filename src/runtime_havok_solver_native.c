/* Native ARM64/NEON replacements for Havok rigid-body integration and cloth capsule collision:
 *
 *   0x11c9610 (0x1071 B,  4209 B): hknp subIntegrateLast (velocity clamp, integration, broadphase
 *                                  AABB update, event emission, attached circular body list)
 *   0x07cc9a0 (0x680c B, 26636 B): hclCapsuleShape::collideParticles (4-lane SIMD blocks + scalar
 *                                  remainder loop with capsule surface velocity friction)
 *
 * Hash-verified inlined helpers (with bbcpu_call_abi_cpu fallback if code bytes differ):
 *   0x0b6b040 (0x0042 B,    66 B): 2D quantized grid cell hash (spaceSplitter type 2)
 *   0x119d910 (0x00ed B,   237 B): swept motion delta & max linear/angular displacement
 *   0x119d6c0 (0x0243 B,   579 B): swept-transform AABB at t+dt
 *   0x07388c0 (0x0097 B,   151 B): hclCapsuleShape constructor
 *
 * Bridged callbacks via bbcpu_call_abi_cpu (hits already-installed native _rc hooks):
 *   0x0b75740: motion deactivation/status update (4 GPR args, returns uint32_t mask)
 *   0x0b6bcb0: spaceSplitter type 1 region lookup (3 GPR args)
 *   eventStream->vtable[+0x28]: event emission (2 GPR args)
 *   shape->vtable[+0x38]: shape AABB query (3 GPR args)
 *
 * Floating-point semantics match bbcpu exactly:
 *   - vdpps(..., 0x7f): ((x*x + y*y) + (z*z + 0.0f)) broadcast to all 4 lanes.
 *   - vdpps(..., 0xff): ((x*x + y*y) + (z*z + w*w)) broadcast to all 4 lanes.
 *   - vrsqrtps: exact 1.0f / sqrtf(x) (unrefined) or followed by one Newton-Raphson step:
 *     (r0 * 0.5f) * (3.0f - (x * (r0 * r0))), matching each site in the original binary.
 *   - Unsigned float->int sequence: cmpps(2^31, x, _CMP_LE_OS) ^ cvttps2dq(x).
 *   - FP contraction is disabled (STDC FP_CONTRACT OFF) so mul+add/sub never fuse.
 *
 * BB_NATIVE_HAVOK=1 enables hash-verified replacements (default 0 for A/B verification). */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BB_HAVOK_SOLVER_NEON 1
#else
#define BB_HAVOK_SOLVER_NEON 0
#endif

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU
enum {
    SUB_INTEGRATE_LAST_OFFSET = 0x11c9610u,
    SUB_INTEGRATE_LAST_SIZE = 4209u,

    CAPSULE_COLLIDE_PARTICLES_OFFSET = 0x07cc9a0u,
    CAPSULE_COLLIDE_PARTICLES_SIZE = 26636u,

    HELPER_GRID_HASH_OFFSET = 0x0b6b040u,
    HELPER_GRID_HASH_SIZE = 66u,

    HELPER_MOTION_DISP_OFFSET = 0x119d910u,
    HELPER_MOTION_DISP_SIZE = 237u,

    HELPER_SWEPT_AABB_OFFSET = 0x119d6c0u,
    HELPER_SWEPT_AABB_SIZE = 579u,

    HELPER_CAPSULE_CTOR_OFFSET = 0x07388c0u,
    HELPER_CAPSULE_CTOR_SIZE = 151u,

    CALLEE_DEACT_UPDATE_OFFSET = 0x0b75740u,
    CALLEE_SPLITTER_TYPE1_OFFSET = 0x0b6bcb0u,

    DATA_CAPSULE_VTABLE_OFFSET = 0x5266d90u,
    DATA_CAPSULE_BIAS_OFFSET = 0x5119590u,

    /* Byte offsets inside BbCpu (bbcpu/src/cpu/cpu_internal.h). */
    BBCPU_OFF_V0_F0 = 0x90u,
};

static const uint64_t SUB_INTEGRATE_LAST_FNV1A = 0xea10d4a9cc32c7aaull;
static const uint64_t CAPSULE_COLLIDE_PARTICLES_FNV1A = 0x56a02e546606e714ull;

static const uint64_t HELPER_GRID_HASH_FNV1A = 0xd39988f299eb6d7cull;
static const uint64_t HELPER_MOTION_DISP_FNV1A = 0x33d50d929e420fecull;
static const uint64_t HELPER_SWEPT_AABB_FNV1A = 0x5a0b29ecbaba32f5ull;
static const uint64_t HELPER_CAPSULE_CTOR_FNV1A = 0x050f1623d015a86bull;

static uint64_t g_image_base = 0;
static int g_installed_integrate = 0;
static int g_installed_capsule = 0;
static int g_inline_grid_hash = 0;
static int g_inline_motion_disp = 0;
static int g_inline_swept_aabb = 0;
static int g_inline_capsule_ctor = 0;

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

static inline uint64_t pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static inline float cpu_read_xmm0_f32(const BbCpu *cpu) {
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)cpu + BBCPU_OFF_V0_F0, sizeof(v));
    return v;
}

static inline uint64_t load_u64(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t load_u32(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int32_t load_i32(const uint8_t *p) {
    int32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint16_t load_u16(const uint8_t *p) {
    uint16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float load_f32(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float bits_to_f32(uint32_t bits) {
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline uint32_t f32_to_bits(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline void store_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void store_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void store_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static inline void store_f32(uint8_t *p, float v) { memcpy(p, &v, sizeof(v)); }

typedef float HkVec4 __attribute__((vector_size(16)));
typedef uint32_t HkU32x4 __attribute__((vector_size(16)));
typedef int32_t HkI32x4 __attribute__((vector_size(16)));

static inline HkVec4 load_v4(const uint8_t *p) {
    HkVec4 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store_v4(uint8_t *p, HkVec4 v) { memcpy(p, &v, sizeof(v)); }

static inline HkVec4 v4_bcast(float x) { return (HkVec4){x, x, x, x}; }

static inline HkVec4 v4_load_f32_bcast(const uint8_t *p) { return v4_bcast(load_f32(p)); }

static inline HkVec4 v4_zero(void) { return (HkVec4){0.0f, 0.0f, 0.0f, 0.0f}; }

static inline HkVec4 v4_set_w(HkVec4 v, float w) {
    v[3] = w;
    return v;
}

static inline HkVec4 v4_dot3_bcast(HkVec4 a, HkVec4 b) {
#if BB_HAVOK_SOLVER_NEON
    const float32x4_t p = vmulq_f32((float32x4_t)a, (float32x4_t)b);
    const float sum = (vgetq_lane_f32(p, 0) + vgetq_lane_f32(p, 1)) +
                      (vgetq_lane_f32(p, 2) + 0.0f);
    return (HkVec4)vdupq_n_f32(sum);
#else
    const HkVec4 p = a * b;
    const float sum = (p[0] + p[1]) + (p[2] + 0.0f);
    return v4_bcast(sum);
#endif
}

static inline float v4_dot3_s(HkVec4 a, HkVec4 b) {
    const HkVec4 p = a * b;
    return (p[0] + p[1]) + (p[2] + 0.0f);
}

static inline HkVec4 v4_dot4_bcast(HkVec4 a, HkVec4 b) {
#if BB_HAVOK_SOLVER_NEON
    const float32x4_t p = vmulq_f32((float32x4_t)a, (float32x4_t)b);
    const float sum = (vgetq_lane_f32(p, 0) + vgetq_lane_f32(p, 1)) +
                      (vgetq_lane_f32(p, 2) + vgetq_lane_f32(p, 3));
    return (HkVec4)vdupq_n_f32(sum);
#else
    const HkVec4 p = a * b;
    const float sum = (p[0] + p[1]) + (p[2] + p[3]);
    return v4_bcast(sum);
#endif
}

static inline HkVec4 v4_min(HkVec4 a, HkVec4 b) {
    /* SSE vminps(a, b): (a < b) ? a : b (preserves b on ties and NaN). */
    return (HkVec4){(a[0] < b[0]) ? a[0] : b[0], (a[1] < b[1]) ? a[1] : b[1],
                    (a[2] < b[2]) ? a[2] : b[2], (a[3] < b[3]) ? a[3] : b[3]};
}

static inline HkVec4 v4_max(HkVec4 a, HkVec4 b) {
    /* SSE vmaxps(a, b): (a > b) ? a : b (preserves b on ties and NaN). */
    return (HkVec4){(a[0] > b[0]) ? a[0] : b[0], (a[1] > b[1]) ? a[1] : b[1],
                    (a[2] > b[2]) ? a[2] : b[2], (a[3] > b[3]) ? a[3] : b[3]};
}

static inline float f32_min_sse(float a, float b) { return (a < b) ? a : b; }
static inline float f32_max_sse(float a, float b) { return (a > b) ? a : b; }

static inline HkVec4 v4_scrub_nan(HkVec4 v) {
    return (HkVec4){(v[0] == v[0]) ? v[0] : 0.0f, (v[1] == v[1]) ? v[1] : 0.0f,
                    (v[2] == v[2]) ? v[2] : 0.0f, (v[3] == v[3]) ? v[3] : 0.0f};
}

static inline float sse_rsqrt_raw(float x) { return 1.0f / sqrtf(x); }

static inline float sse_rsqrt_nr_from_r0(float x, float r0) {
    const float h = r0 * 0.5f;
    const float r2 = r0 * r0;
    const float xr2 = x * r2;
    return h * (3.0f - xr2);
}

static inline float sse_rsqrt_nr(float x) {
    return sse_rsqrt_nr_from_r0(x, sse_rsqrt_raw(x));
}

static inline float sse_safe_rsqrt_nr(float x) {
    if (x <= 0.0f) return 0.0f;
    return sse_rsqrt_nr(x);
}

static inline HkVec4 v4_cross(HkVec4 a, HkVec4 b) {
    /* Right-handed cross product matching pshufd(a * b.yzx - a.yzx * b, 201). */
    const HkVec4 a_yzx = (HkVec4){a[1], a[2], a[0], a[3]};
    const HkVec4 b_yzx = (HkVec4){b[1], b[2], b[0], b[3]};
    const HkVec4 t = (a * b_yzx) - (a_yzx * b);
    return (HkVec4){t[1], t[2], t[0], t[3]};
}

static inline int32_t sse_cvttss2si(float x) {
    return (x >= -2147483648.0f && x < 2147483648.0f) ? (int32_t)x : INT32_MIN;
}

static inline HkI32x4 v4_cvttps2dq(HkVec4 v) {
#if BB_HAVOK_SOLVER_NEON
    const float32x4_t vf = (float32x4_t)v;
    const uint32x4_t ok = vandq_u32(vcgeq_f32(vf, vdupq_n_f32(-2147483648.0f)),
                                    vcltq_f32(vf, vdupq_n_f32(2147483648.0f)));
    return (HkI32x4)vbslq_s32(ok, vcvtq_s32_f32(vf), vdupq_n_s32(INT32_MIN));
#else
    return (HkI32x4){sse_cvttss2si(v[0]), sse_cvttss2si(v[1]),
                     sse_cvttss2si(v[2]), sse_cvttss2si(v[3])};
#endif
}

static inline HkU32x4 v4_unsigned_f2i_sse(HkVec4 v) {
    /* Exact match for: vcmpleps(2^31, v) ^ vcvttps2dq(v). */
    const HkI32x4 iv = v4_cvttps2dq(v);
    HkU32x4 r;
    for (int i = 0; i < 4; ++i) {
        const uint32_t mask = (2147483648.0f <= v[i]) ? 0xffffffffu : 0u;
        r[i] = ((uint32_t)iv[i]) ^ mask;
    }
    return r;
}

static inline int16_t sat_s16(int32_t x) {
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static inline uint64_t call_guest_abi(BbCpu *cpu, uintptr_t fn, int count,
                                      const uint64_t *args) {
    if (cpu) return bbcpu_call_abi_cpu(cpu, fn, count, args);
    return bbcpu_call_abi(fn, count, args);
}

static inline void pack_aabb16_u16(HkVec4 mn, HkVec4 mx, uint16_t out[8]) {
    const HkU32x4 imn = v4_unsigned_f2i_sse(mn);
    const HkU32x4 imx = v4_unsigned_f2i_sse(mx);
    for (int i = 0; i < 4; ++i) {
        const int32_t a = ((int32_t)(imn[i] << 16)) >> 16;
        const int32_t b = ((int32_t)(imx[i] << 16)) >> 16;
        out[i] = (uint16_t)sat_s16(a);
        out[i + 4] = (uint16_t)sat_s16(b);
    }
}

static inline HkVec4 unpack_half_u16_vec4(const uint8_t *p) {
    return (HkVec4){bits_to_f32((uint32_t)load_u16(p + 0) << 16),
                    bits_to_f32((uint32_t)load_u16(p + 2) << 16),
                    bits_to_f32((uint32_t)load_u16(p + 4) << 16),
                    bits_to_f32((uint32_t)load_u16(p + 6) << 16)};
}

static inline HkVec4 unpack_half_u16_vec3(const uint8_t *p) {
    return (HkVec4){bits_to_f32((uint32_t)load_u16(p + 0) << 16),
                    bits_to_f32((uint32_t)load_u16(p + 2) << 16),
                    bits_to_f32((uint32_t)load_u16(p + 4) << 16),
                    0.0f};
}

static inline HkVec4 unpack_quat16_rel(const uint8_t *p) {
    const float scale = bits_to_f32(0x300bcf65u); /* 5.086263077380693e-10f */
    HkVec4 r;
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = ((uint32_t)load_u16(p + i * 2) << 16) + 0x80000000u;
        r[i] = (float)(int32_t)u * scale;
    }
    return r;
}

static inline HkVec4 quat_mul(HkVec4 q, HkVec4 d) {
    /* Exact match for Hamilton product q * d used in 0x11c9610 and 0x119d6c0. */
    const HkVec4 c = v4_cross(q, d);
    const HkVec4 v = ((d * v4_bcast(q[3])) + c) + (v4_bcast(d[3]) * q);
    const float w = (d[3] * q[3]) - v4_dot3_s(q, d);
    return v4_set_w(v, w);
}

static inline HkVec4 quat_mul_conj(HkVec4 q, HkVec4 d) {
    /* Exact match for q * conj(d) sequence used in 0x11c9610 and 0x119d6c0. */
    const HkVec4 c = v4_cross(d, q);
    const HkVec4 v = (c - (v4_bcast(q[3]) * d)) + (v4_bcast(d[3]) * q);
    const float w = v4_dot4_bcast(q, d)[0];
    return v4_set_w(v, w);
}

static inline void quat_to_rot_cols(HkVec4 q, HkVec4 *out_c0, HkVec4 *out_c1, HkVec4 *out_c2) {
    /* Exact match for quaternion->column-major 3x3 sequence in 0x11c9610 and 0x119d6c0. */
    const HkVec4 q2 = q + q;
    const HkVec4 q_yxxx = (HkVec4){q[1], q[0], q[0], q[1]};
    const HkVec4 q2_yyzz = (HkVec4){q2[1], q2[1], q2[2], q2[2]};
    HkVec4 t4 = q_yxxx * q2_yyzz;

    const HkVec4 q_zwww = (HkVec4){q[2], q[3], q[3], q[3]};
    const HkVec4 q2_zzyx = (HkVec4){q2[2], q2[2], q2[1], q2[0]};
    HkVec4 t5 = q_zwww * q2_zzyx;

    const float xx2 = q[0] * q2[0];
    const float c2_z = (1.0f - xx2) - t4[0];

    t4 = (HkVec4){t4[0], -t4[1], -t4[2], -t4[3]};
    t5 = (HkVec4){-t5[0], t5[1], -t5[2], -t5[3]};
    t5[0] += 1.0f;

    const HkVec4 c0 = t5 - t4;

    HkVec4 t0 = t4;
    t0[0] = xx2;
    const HkVec4 t5_neg = (HkVec4){t5[0], -t5[1], -t5[2], -t5[3]};
    t0 = t5_neg - t0;
    const HkVec4 c1 = (HkVec4){t0[1], t0[0], t0[3], t0[2]};

    const HkVec4 c2 = (HkVec4){c1[3], c0[2], c2_z, 0.0f};
    *out_c0 = c0;
    *out_c1 = c1;
    *out_c2 = c2;
}

static inline void emit_event(BbCpu *cpu, uint8_t *thread_ctx, const void *event) {
    if (!thread_ctx) return;
    const uint64_t stream = load_u64(thread_ctx + 0x380);
    if (!stream) return;
    const uint64_t vtable = load_u64((const uint8_t *)(uintptr_t)stream);
    const uint64_t fn = load_u64((const uint8_t *)(uintptr_t)(vtable + 0x28));
    const uint64_t args[2] = {stream, (uint64_t)(uintptr_t)event};
    call_guest_abi(cpu, (uintptr_t)fn, 2, args);
}

/* --------------------------------------------------------------------------
 * Inlined helper: 0x0b6b040 (66 B) — 2D quantized grid cell hash
 * -------------------------------------------------------------------------- */
static void grid_cell_hash_inline(const uint8_t *splitter, const uint8_t *pos_ptr,
                                  uint8_t *out_region_ptr) {
    const HkVec4 pos = load_v4(pos_ptr);
    const HkVec4 axis0 = load_v4(splitter + 0x60);
    const HkVec4 off0 = load_v4(splitter + 0x40);
    const HkVec4 axis1 = load_v4(splitter + 0x70);
    const HkVec4 off1 = load_v4(splitter + 0x50);
    const int32_t c0 = sse_cvttss2si(v4_dot3_s(pos, axis0) + off0[0]);
    const int32_t c1 = sse_cvttss2si(v4_dot3_s(pos, axis1) + off1[0]);
    const uint32_t mask = load_u32(splitter + 0x84);
    const uint32_t stride = load_u32(splitter + 0x80);
    const uint32_t h0 = (uint32_t)c0 & mask;
    const uint32_t h1 = (uint32_t)c1 & mask;
    const uint32_t res = (uint32_t)((int32_t)h1 * (int32_t)stride) + h0;
    store_u32(out_region_ptr, res);
}

/* --------------------------------------------------------------------------
 * Inlined helper: 0x119d910 (237 B) — swept motion displacement bounds
 * -------------------------------------------------------------------------- */
static void motion_disp_inline(const uint8_t *b2, const uint8_t *body,
                               const uint8_t *step_info_p, const uint8_t *step_info,
                               uint8_t *out_max_ang_disp, uint8_t *out_max_lin_disp,
                               uint8_t *out_aabb_delta_min, uint8_t *out_aabb_delta_max) {
    const HkVec4 margin_b2 = v4_load_f32_bcast(b2 + 0x3c);
    const HkVec4 half_step = load_v4(step_info_p) * v4_bcast(0.5f);
    const HkVec4 base_margin = v4_max(margin_b2, half_step);

    const HkVec4 body_f16 = unpack_half_u16_vec3(body + 0x30);
    const HkVec4 lin_vel = load_v4(body + 0x40);
    const HkVec4 ang_vel = load_v4(body + 0x50);

    const float d_lin = v4_dot3_s(lin_vel, lin_vel);
    const float d_ang = v4_dot3_s(ang_vel, ang_vel);
    const float d_f16 = v4_dot3_s(body_f16, body_f16);

    /* Unrefined vrsqrtps * dot (exact match to 0x119d910). */
    const float len_lin = (d_lin <= 0.0f) ? 0.0f : (d_lin * sse_rsqrt_raw(d_lin));
    const float len_ang = (d_ang <= 0.0f) ? 0.0f : (d_ang * sse_rsqrt_raw(d_ang));
    const float len_f16 = (d_f16 <= 0.0f) ? 0.0f : (d_f16 * sse_rsqrt_raw(d_f16));

    const float scale_101 = bits_to_f32(0x3f8147aeu); /* 1.0099999904632568f */
    const float max_lin_s = f32_max_sse(len_lin * scale_101, len_f16);
    const float max_ang_s = len_ang * scale_101;

    const HkVec4 dt = load_v4(step_info + 0x20);
    const float ang_half = bits_to_f32((uint32_t)load_u16(b2 + 0x7c) << 16);
    const HkVec4 ang_term = v4_min(dt * v4_bcast(max_ang_s), v4_bcast(1.0f));
    const HkVec4 delta_min = base_margin + (ang_term * v4_bcast(ang_half));
    const HkVec4 delta_max = v4_bcast(max_lin_s) * dt;

    store_v4(out_max_ang_disp, lin_vel * dt);
    store_v4(out_max_lin_disp, body_f16 * dt);
    store_v4(out_aabb_delta_min, delta_min);
    store_v4(out_aabb_delta_max, delta_max);
}

/* --------------------------------------------------------------------------
 * Inlined helper: 0x119d6c0 (579 B) — swept-transform AABB at t+dt
 * -------------------------------------------------------------------------- */
static void swept_aabb_inline(BbCpu *cpu, const uint8_t *b2, const uint8_t *body,
                              const uint8_t *step_dt_ptr, const uint8_t *shape,
                              uint8_t *out_aabb) {
    const HkVec4 dt = load_v4(step_dt_ptr);
    const HkVec4 pos = load_v4(body + 0x00) + (dt * load_v4(body + 0x40));
    const HkVec4 q_old = load_v4(body + 0x10);
    const HkVec4 dq_vec = v4_set_w((dt * v4_bcast(0.5f)) * load_v4(body + 0x50), 1.0f);

    /* q_pred = normalize(q_old * dq_vec) using NR rsqrt (no <=0 check). */
    HkVec4 q_pred = quat_mul(q_old, dq_vec);
    const float q_dot = v4_dot4_bcast(q_pred, q_pred)[0];
    q_pred = q_pred * v4_bcast(sse_rsqrt_nr(q_dot));

    /* q_rel = normalize(unpack_quat16_rel(b2 + 0x80)) using NR rsqrt (no <=0 check). */
    HkVec4 q_rel = unpack_quat16_rel(b2 + 0x80);
    const float rel_dot = v4_dot4_bcast(q_rel, q_rel)[0];
    q_rel = q_rel * v4_bcast(sse_rsqrt_nr(rel_dot));

    const HkVec4 q_shape = quat_mul_conj(q_pred, q_rel);

    HkVec4 c0, c1, c2;
    quat_to_rot_cols(q_shape, &c0, &c1, &c2);

    const HkVec4 local_t = (HkVec4){load_f32(b2 + 0x0c), load_f32(b2 + 0x1c),
                                    load_f32(b2 + 0x2c), 0.0f};
    const HkVec4 world_t = pos - ((v4_bcast(local_t[0]) * c0) +
                                  (v4_bcast(local_t[1]) * c1) +
                                  (v4_bcast(local_t[2]) * c2));

    _Alignas(16) uint8_t xform[64];
    store_v4(xform + 0x00, c0);
    store_v4(xform + 0x10, c1);
    store_v4(xform + 0x20, c2);
    store_v4(xform + 0x30, world_t);

    const uint64_t vtable = load_u64(shape);
    const uint64_t fn = load_u64((const uint8_t *)(uintptr_t)(vtable + 0x38));
    const uint64_t args[3] = {(uint64_t)(uintptr_t)shape,
                              (uint64_t)(uintptr_t)xform,
                              (uint64_t)(uintptr_t)out_aabb};
    call_guest_abi(cpu, (uintptr_t)fn, 3, args);
}

/* --------------------------------------------------------------------------
 * Target 1: 0x11c9610 (4209 B) — hknp subIntegrateLast
 * -------------------------------------------------------------------------- */
static void sub_integrate_last_core(BbCpu *cpu, uint8_t *motion_vels, uint8_t *motions,
                                    int32_t count, uint8_t *bodies, uint8_t *deact_base,
                                    uint8_t *motion_props, uint8_t *ctx, uint8_t *thread_ctx,
                                    uint8_t *region_stats, uint8_t *deactivated_bitfield,
                                    uint32_t start_idx) {
    uint8_t *const step_info = (uint8_t *)(uintptr_t)load_u64(ctx + 0x28);

    uint32_t idx_base = start_idx;
    if (load_u32(motions + 0x18) == 0u) {
        count -= 1;
        motion_vels += 0x20;
        motions += 0x20;
        idx_base += 1u;
    }

    uint8_t *tail_id = motions + ((int64_t)count << 5) - 8;
    int32_t active_count = count;
    for (;;) {
        active_count = count;
        if (active_count <= 0) return;
        count = active_count - 1;
        const uint32_t bid = load_u32(tail_id);
        tail_id -= 0x20;
        if (bid != 0u) break;
    }
    if (active_count <= 0) return;

    const HkVec4 c_one = v4_bcast(1.0f);
    const HkVec4 c_half = v4_bcast(0.5f);
    const HkVec4 c_big = v4_bcast(bits_to_f32(0x5f7ffff0u));    /* 1.8446726481523507e+19f */
    const HkVec4 c_eps = v4_bcast(bits_to_f32(0x28800000u));    /* 1.4210854715202004e-14f */
    const HkVec4 c_32767 = v4_bcast(32767.0f);
    const HkVec4 c_65535 = v4_bcast(65535.0f);
    const HkVec4 c_1e_6 = v4_bcast((float)1.0e-6);
    const HkVec4 c_162_338 = v4_bcast(bits_to_f32(0x4322568au));
    const HkVec4 c_0_999 = v4_bcast(bits_to_f32(0x3f7fbe77u));
    const HkVec4 c_255 = v4_bcast(255.0f);
    const HkVec4 c_2p31 = v4_bcast(2147483648.0f);
    const HkVec4 c_2p32 = v4_bcast(4294967296.0f);
    const HkVec4 c_zero = v4_zero();

    for (int32_t i = 0; i < active_count; ++i) {
        const HkVec4 v_lin_prev = load_v4(motion_vels + 0x00);
        const HkVec4 v_ang_prev = v4_set_w(load_v4(motion_vels + 0x0c), 0.0f);
        const HkVec4 v_lin_cur = load_v4(motions + 0x00);
        const HkVec4 v_ang_cur = v4_set_w(load_v4(motions + 0x0c), 0.0f);

        HkVec4 d_lin = v_lin_prev - v_lin_cur;
        HkVec4 d_ang = v_ang_prev - v_ang_cur;

        const uint32_t mp_idx = load_u16(motions + 0x1c);
        const uint8_t *mp = motion_props + ((uint64_t)mp_idx << 6);

        /* Angular velocity delta clamping. */
        const HkVec4 max_d_ang = v4_load_f32_bcast(mp + 0x14);
        const HkVec4 max_ang_f = v4_bcast(bits_to_f32((uint32_t)load_u16(motions + 0x1e) << 16));
        const HkVec4 lim_ang = v4_min(max_d_ang, max_ang_f);
        const HkVec4 dot_da = v4_dot3_bcast(d_ang, d_ang);
        const HkVec4 lim_ang_sq = lim_ang * lim_ang;
        HkVec4 clamped_scale = c_one;
        if (dot_da[0] > lim_ang_sq[0]) {
            const HkVec4 clean_da = v4_scrub_nan(d_ang);
            const HkVec4 inv = v4_bcast(sse_rsqrt_nr(dot_da[0]));
            const HkVec4 scale_lim = lim_ang * inv;
            const HkVec4 scale_max = max_ang_f * inv;
            clamped_scale = v4_min(c_one, scale_max);
            d_ang = clean_da * scale_lim;
        }

        /* Linear velocity delta damping & clamping. */
        const HkVec4 dot_dl = v4_dot3_bcast(d_lin, d_lin);
        const float r0_dl = sse_rsqrt_raw(dot_dl[0]);
        const float inv_dl_safe = (dot_dl[0] <= 0.0f) ? 0.0f : r0_dl;
        const HkVec4 v_inv_dl_safe = v4_bcast(inv_dl_safe);
        const HkVec4 len_dl = dot_dl * v_inv_dl_safe;
        const HkVec4 dir_dl = d_lin * v_inv_dl_safe;
        const HkVec4 damp_amt = v4_min(v4_load_f32_bcast(mp + 0x24) * load_v4(step_info + 0x40),
                                       len_dl);
        const HkVec4 damped_lin = dir_dl * (len_dl - damp_amt);
        const HkVec4 damp_thresh = v4_load_f32_bcast(mp + 0x20);
        for (int k = 0; k < 4; ++k) {
            if (!(damp_thresh[k] < len_dl[k])) d_lin[k] = damped_lin[k];
        }

        const HkVec4 max_lin = v4_load_f32_bcast(mp + 0x10);
        const HkVec4 max_lin_sq = max_lin * max_lin;
        if (dot_dl[0] > max_lin_sq[0]) {
            const HkVec4 clean_dl = v4_scrub_nan(d_lin);
            const HkVec4 inv = v4_bcast(sse_rsqrt_nr_from_r0(dot_dl[0], r0_dl));
            d_lin = clean_dl * (max_lin * inv);
        }

        const HkVec4 f_step = load_v4(step_info + 0xf0);
        const HkVec4 v_lin_out = v_lin_cur + (d_lin * f_step);
        const HkVec4 v_ang_out = v_ang_cur + (d_ang * f_step);
        const float damp_f = load_f32(step_info + 0xb8) * load_f32(step_info + 0x100);
        const HkVec4 damp_v = v4_bcast(damp_f);
        HkVec4 v_lin_damped = v_lin_out * damp_v;
        const HkVec4 v_ang_damped = v_ang_out * damp_v;

        const HkVec4 dt_v = load_v4(step_info + 0x20);
        const HkVec4 ang_damp_k = v4_min(dt_v * v4_load_f32_bcast(mp + 0x1c), c_one);
        const HkVec4 lin_damp_k = v4_min(dt_v * v4_load_f32_bcast(mp + 0x18), c_one);
        const HkVec4 d_ang_scaled = d_ang * (c_one - ang_damp_k);
        const HkVec4 d_lin_scaled = d_lin * (c_one - lin_damp_k);

        const uint32_t body_id = load_u32(motions + 0x18);
        uint8_t *const body = bodies + ((uint64_t)body_id << 7);
        const HkVec4 max_lin_err = v4_bcast(bits_to_f32((uint32_t)load_u16(body + 0x3a) << 16));

        /* Position-correction & linear acceleration clamp branch (cc=2: < or unordered). */
        if (!(max_lin_err[0] >= c_big[0]) || !(clamped_scale[0] >= c_one[0])) {
            const HkVec4 thresh = max_lin_err * load_v4(step_info + 0x30);
            const HkVec4 prev_vel = load_v4(body + 0x40);
            const HkVec4 body_f16 = unpack_half_u16_vec4(body + 0x30);
            const HkVec4 lo_v = v4_min(v4_min(prev_vel, c_zero), body_f16) - thresh;
            const HkVec4 hi_v = thresh + v4_max(v4_max(prev_vel, c_zero), body_f16);
            const HkVec4 cand = clamped_scale * v_lin_damped;
            const HkVec4 clamped = v4_max(v4_min(cand, hi_v), lo_v);
            const HkVec4 diff = v_lin_damped - clamped;

            int all_small = 1;
            for (int k = 0; k < 3; ++k) {
                const float abs_d = bits_to_f32((f32_to_bits(diff[k]) << 1) >> 1);
                if (!(abs_d <= c_1e_6[k])) {
                    all_small = 0;
                    break;
                }
            }
            if (!all_small && thread_ctx) {
                _Alignas(16) uint8_t ev[0x20];
                memset(ev, 0, sizeof(ev));
                store_u16(ev + 0x00, 0x20u);
                ev[0x02] = 0x00u;
                ev[0x03] = 0x03u;
                store_u16(ev + 0x04, 0x0du);
                store_u32(ev + 0x08, load_u32(body + 0x28));
                store_v4(ev + 0x10, diff);
                emit_event(cpu, thread_ctx, ev);
            }
            v_lin_damped = clamped;
        }

        const HkVec4 old_body_lin_vel = load_v4(body + 0x60);
        store_v4(body + 0x50, d_ang_scaled);
        store_v4(body + 0x40, d_lin_scaled);
        const HkVec4 v_lin_damped_w0 = v4_set_w(v_lin_damped, 0.0f);
        store_v4(body + 0x60, v_lin_damped_w0);
        store_v4(body + 0x70, v_ang_damped);
        store_u16(body + 0x36, 0x3f80u);
        store_u16(body + 0x30, 0x0000u);
        store_u32(body + 0x32, 0x00000000u);

        /* Integrate body orientation quaternion (exact sqrtf/div, no NR). */
        const HkVec4 dq_vec = v4_set_w((c_half * dt_v) * v_ang_damped, 1.0f);
        const HkVec4 q_old = load_v4(body + 0x10);
        HkVec4 q_new = quat_mul(q_old, dq_vec);
        const float q_len = sqrtf(v4_dot4_bcast(q_new, q_new)[0]);
        q_new = q_new * v4_bcast(1.0f / q_len);

        const HkVec4 old_pos = load_v4(body + 0x00);
        const HkVec4 new_pos = old_pos + (v_lin_damped_w0 * dt_v);
        store_v4(body + 0x10, q_new);
        store_v4(body + 0x00, new_pos);

        /* Call 0xb75740(deact_base + (body_id << 4), body, ctx, &old_body_lin_vel). */
        _Alignas(16) uint8_t saved_vel[16];
        store_v4(saved_vel, old_body_lin_vel);
        const uint64_t deact_args[4] = {
            (uint64_t)(uintptr_t)(deact_base + ((uint64_t)body_id << 4)),
            (uint64_t)(uintptr_t)body,
            (uint64_t)(uintptr_t)ctx,
            (uint64_t)(uintptr_t)saved_vel,
        };
        const uint32_t deact_mask = (uint32_t)call_guest_abi(
            cpu, (uintptr_t)(g_image_base + CALLEE_DEACT_UPDATE_OFFSET), 4, deact_args);

        if (deactivated_bitfield) {
            const uint32_t total_idx = idx_base + (uint32_t)i;
            const int64_t word_idx = (int64_t)((int32_t)total_idx >> 5);
            uint32_t *const word_ptr = (uint32_t *)deactivated_bitfield + word_idx;
            *word_ptr |= (deact_mask & (1u << (total_idx & 31u)));
        }

        /* Space splitter region lookup (types 0, 1, 2). */
        uint8_t *const splitter = (uint8_t *)(uintptr_t)load_u64(ctx + 0x30);
        _Alignas(16) uint8_t new_pos_buf[16];
        store_v4(new_pos_buf, new_pos);
        _Alignas(4) uint8_t region_buf[4];
        store_u32(region_buf, 0u);
        const uint32_t sp_type = load_u32(splitter + 0x18);
        if (sp_type == 2u) {
            if (g_inline_grid_hash) {
                grid_cell_hash_inline(splitter, new_pos_buf, region_buf);
            } else {
                const uint64_t sargs[3] = {(uint64_t)(uintptr_t)splitter,
                                           (uint64_t)(uintptr_t)new_pos_buf,
                                           (uint64_t)(uintptr_t)region_buf};
                call_guest_abi(cpu, (uintptr_t)(g_image_base + HELPER_GRID_HASH_OFFSET),
                               3, sargs);
            }
        } else if (sp_type == 1u) {
            const uint64_t sargs[3] = {(uint64_t)(uintptr_t)splitter,
                                       (uint64_t)(uintptr_t)new_pos_buf,
                                       (uint64_t)(uintptr_t)region_buf};
            call_guest_abi(cpu, (uintptr_t)(g_image_base + CALLEE_SPLITTER_TYPE1_OFFSET),
                           3, sargs);
        } else if (sp_type == 0u) {
            store_u32(region_buf, 0u);
        }
        const int32_t region = load_i32(region_buf);

        const uint8_t old_reg = body[0x3e];
        if ((uint32_t)old_reg != (uint32_t)region && old_reg != 0xffu && thread_ctx) {
            _Alignas(16) uint8_t ev[0x10];
            memset(ev, 0, sizeof(ev));
            store_u16(ev + 0x00, 0x10u);
            ev[0x02] = 0x00u;
            ev[0x03] = 0x02u;
            store_u16(ev + 0x04, 0x00u);
            store_u32(ev + 0x08, load_u32(body + 0x28));
            ev[0x0c] = old_reg;
            ev[0x0d] = (uint8_t)region;
            emit_event(cpu, thread_ctx, ev);
        }

        if (region_stats) {
            const uint8_t *const aabb_scale = (const uint8_t *)(uintptr_t)load_u64(ctx + 0x38);
            const HkVec4 scaled = v4_set_w((load_v4(aabb_scale + 0x00) + new_pos) *
                                               load_v4(aabb_scale + 0x20),
                                           1.0f);
            const HkU32x4 vi = v4_unsigned_f2i_sse(scaled);
            const int32_t w = (int32_t)body[0x3f];
            uint64_t *const dst = (uint64_t *)(region_stats + ((int64_t)region << 5));
            for (int k = 0; k < 4; ++k) {
                const int32_t prod = (int32_t)((uint32_t)((int32_t)vi[k] * w));
                dst[k] += (uint64_t)(int64_t)prod;
            }
        }

        /* Attached circular body list update. */
        if (ctx[0x20] != 0u) {
            const uint32_t first_handle = load_u32(body + 0x28);
            uint32_t cur_handle = first_handle;
            uint8_t *const bodies2 = (uint8_t *)(uintptr_t)load_u64(ctx + 0x48);
            const uint8_t *const materials = (const uint8_t *)(uintptr_t)load_u64(ctx + 0x58);
            const uint8_t *const aabb_scale = (const uint8_t *)(uintptr_t)load_u64(ctx + 0x38);

            do {
                const int64_t h_off = ((int64_t)(int32_t)cur_handle * 9) << 4;
                uint8_t *const b2 = bodies2 + h_off;
                const uint64_t shape = load_u64(b2 + 0x48);
                const uint8_t mat_idx = b2[0x72];
                if (shape != 0u) {
                    b2[0x41] &= 0xc3u;

                    const HkVec4 b_quat = load_v4(body + 0x10);
                    const HkVec4 b_lin = load_v4(body + 0x60);
                    const HkVec4 b_ang = load_v4(body + 0x70);
                    const HkVec4 b_dt = load_v4(step_info + 0x20);
                    const HkVec4 b_ang_d = b_dt * b_ang;
                    const float half_ang_f = bits_to_f32((uint32_t)load_u16(b2 + 0x7c) << 16);

                    const float da_dot = v4_dot3_s(b_ang_d, b_ang_d) + c_eps[0];
                    const float da_len = da_dot * sse_safe_rsqrt_nr(da_dot);
                    const float ang_contrib = half_ang_f * da_len;
                    const float swept_byte_f = f32_min_sse((da_len * c_162_338[0]) + c_0_999[0],
                                                           c_255[0]);

                    const float dl_dot = v4_dot3_s(b_lin, b_lin) + c_eps[0];
                    const float dl_len = dl_dot * sse_safe_rsqrt_nr(dl_dot);
                    const float total_disp = (dl_len * b_dt[0]) + ang_contrib;
                    const float disp_q = (total_disp * load_f32(step_info + 0x60)) + c_0_999[0];

                    HkVec4 q_rel = unpack_quat16_rel(b2 + 0x80);
                    const float rel_dot = v4_dot4_bcast(q_rel, q_rel)[0];
                    const float rel_inv = (rel_dot <= 0.0f) ? 0.0f : (1.0f / sqrtf(rel_dot));
                    q_rel = q_rel * v4_bcast(rel_inv);

                    const HkVec4 q_shape = quat_mul_conj(b_quat, q_rel);
                    HkVec4 c0, c1, c2;
                    quat_to_rot_cols(q_shape, &c0, &c1, &c2);

                    const float tx = load_f32(b2 + 0x0c);
                    const float ty = load_f32(b2 + 0x1c);
                    const float tz = load_f32(b2 + 0x2c);
                    const float tw = load_f32(b2 + 0x3c);
                    const HkVec4 world_t = load_v4(body + 0x00) -
                                           ((v4_bcast(tx) * c0) + (v4_bcast(ty) * c1) +
                                            (v4_bcast(tz) * c2));

                    store_v4(b2 + 0x00, v4_set_w(c0, tx));
                    store_v4(b2 + 0x10, v4_set_w(c1, ty));
                    store_v4(b2 + 0x20, v4_set_w(c2, tz));
                    store_v4(b2 + 0x30, v4_set_w(world_t, tw));

                    const int32_t disp_i = (int32_t)v4_unsigned_f2i_sse(v4_bcast(disp_q))[0];
                    int32_t disp_clamped = (disp_i > 0) ? disp_i : 0;
                    if (disp_clamped > 65535) disp_clamped = 65535;
                    store_u16(b2 + 0x74, (uint16_t)disp_clamped);

                    const uint32_t ge_2p31 = (c_2p31[0] <= swept_byte_f) ? 0xffffffffu : 0u;
                    const float sb_adj = f32_max_sse(swept_byte_f - (ge_2p31 ? c_2p31[0] : 0.0f),
                                                     0.0f);
                    uint32_t sb_u = (uint32_t)sse_cvttss2si(sb_adj) + (ge_2p31 & 0x80000000u);
                    if (c_2p32[0] <= swept_byte_f) sb_u |= 0xffffffffu;
                    b2[0x73] = (uint8_t)(sb_u & 0xffu);

                    /* Shape AABB at updated transform. */
                    _Alignas(16) uint8_t aabb_old[32];
                    memset(aabb_old, 0, sizeof(aabb_old));
                    const uint64_t shape_vtable = load_u64((const uint8_t *)(uintptr_t)shape);
                    const uint64_t get_aabb_fn = load_u64(
                        (const uint8_t *)(uintptr_t)(shape_vtable + 0x38));
                    const uint64_t aabb_args[3] = {(uint64_t)(uintptr_t)shape,
                                                   (uint64_t)(uintptr_t)b2,
                                                   (uint64_t)(uintptr_t)aabb_old};
                    call_guest_abi(cpu, (uintptr_t)get_aabb_fn, 3, aabb_args);

                    /* Motion displacement bounds (inlined 0x119d910). */
                    _Alignas(16) uint8_t max_ang_buf[16], max_lin_buf[16];
                    _Alignas(16) uint8_t dmin_buf[16], dmax_buf[16];
                    if (g_inline_motion_disp) {
                        motion_disp_inline(b2, body, step_info + 0x80, step_info,
                                           max_ang_buf, max_lin_buf, dmin_buf, dmax_buf);
                    } else {
                        const uint64_t margs[8] = {
                            (uint64_t)(uintptr_t)b2,
                            (uint64_t)(uintptr_t)body,
                            (uint64_t)(uintptr_t)(step_info + 0x80),
                            (uint64_t)(uintptr_t)step_info,
                            (uint64_t)(uintptr_t)max_ang_buf,
                            (uint64_t)(uintptr_t)max_lin_buf,
                            (uint64_t)(uintptr_t)dmin_buf,
                            (uint64_t)(uintptr_t)dmax_buf,
                        };
                        call_guest_abi(
                            cpu, (uintptr_t)(g_image_base + HELPER_MOTION_DISP_OFFSET), 8, margs);
                    }

                    const HkVec4 aabb_dmin = load_v4(dmin_buf);
                    const HkVec4 aabb_dmax = load_v4(dmax_buf);
                    const HkVec4 sum_d = (aabb_dmax + aabb_dmin) * load_v4(step_info + 0x60);
                    const HkVec4 sum_d_clamped = v4_min(v4_max(sum_d, c_zero), c_65535);
                    store_u16(b2 + 0x76, (uint16_t)v4_cvttps2dq(sum_d_clamped)[0]);

                    const HkVec4 old_min = load_v4(aabb_old + 0x00);
                    const HkVec4 old_max = load_v4(aabb_old + 0x10);
                    HkVec4 new_min, new_max;

                    const uint32_t mat_flags = load_u32(materials + ((uint64_t)mat_idx << 4) + 8);
                    if ((mat_flags & 0x20080u) == 0x20000u && b2[0x73] >= 0x13u) {
                        const HkVec4 swept_margin = v4_max(
                            v4_load_f32_bcast(b2 + 0x3c),
                            c_half * load_v4(step_info + 0x80));
                        _Alignas(16) uint8_t aabb_swept[32];
                        memset(aabb_swept, 0, sizeof(aabb_swept));
                        if (g_inline_swept_aabb) {
                            swept_aabb_inline(cpu, b2, body, step_info + 0x20,
                                              (const uint8_t *)(uintptr_t)shape, aabb_swept);
                        } else {
                            const uint64_t sw_args[5] = {
                                (uint64_t)(uintptr_t)b2,
                                (uint64_t)(uintptr_t)body,
                                (uint64_t)(uintptr_t)(step_info + 0x20),
                                (uint64_t)shape,
                                (uint64_t)(uintptr_t)aabb_swept,
                            };
                            call_guest_abi(
                                cpu, (uintptr_t)(g_image_base + HELPER_SWEPT_AABB_OFFSET),
                                5, sw_args);
                        }
                        new_min = v4_min(old_min, load_v4(aabb_swept + 0x00)) - swept_margin;
                        new_max = v4_max(old_max, load_v4(aabb_swept + 0x10)) + swept_margin;
                    } else {
                        const HkVec4 max_ang_d = load_v4(max_ang_buf);
                        const HkVec4 max_lin_d = load_v4(max_lin_buf);
                        const HkVec4 lo_d = v4_min(v4_min(c_zero, max_ang_d), max_lin_d) -
                                            aabb_dmax;
                        const HkVec4 hi_d = aabb_dmax +
                                            v4_max(v4_max(c_zero, max_ang_d), max_lin_d);
                        new_min = lo_d + old_min;
                        new_max = hi_d + old_max;
                    }

                    const HkVec4 sc_off_min = load_v4(aabb_scale + 0x00);
                    const HkVec4 sc_off_max = load_v4(aabb_scale + 0x10);
                    const HkVec4 sc_mul = load_v4(aabb_scale + 0x20);
                    const HkVec4 qmn_f = v4_min(c_32767,
                                                v4_max(c_zero, (new_min + sc_off_min) * sc_mul));
                    const HkVec4 qmx_f = v4_min(c_32767,
                                                v4_max(c_zero, (new_max + sc_off_max) * sc_mul));
                    uint16_t q[8];
                    pack_aabb16_u16(qmn_f, qmx_f, q);

                    const int degenerate =
                        (q[4] < q[0]) || (q[5] < q[1]) || (q[6] < q[2]);
                    if (thread_ctx && degenerate) {
                        _Alignas(16) uint8_t ev[0x10];
                        memset(ev, 0, sizeof(ev));
                        store_u16(ev + 0x00, 0x10u);
                        ev[0x02] = 0x00u;
                        ev[0x03] = 0x03u;
                        store_u16(ev + 0x04, 0x0cu);
                        store_u32(ev + 0x08, load_u32(b2 + 0x60));
                        emit_event(cpu, thread_ctx, ev);
                    }

                    const uint16_t o_min0 = load_u16(b2 + 0x50);
                    const uint16_t o_min1 = load_u16(b2 + 0x52);
                    const uint16_t o_min2 = load_u16(b2 + 0x54);
                    const uint16_t o_max0 = load_u16(b2 + 0x58);
                    const uint16_t o_max1 = load_u16(b2 + 0x5a);
                    const uint16_t o_max2 = load_u16(b2 + 0x5c);
                    const uint16_t diff_bits = (uint16_t)(
                        ((uint32_t)o_max0 - q[4]) | ((uint32_t)o_max1 - q[5]) |
                        ((uint32_t)o_max2 - q[6]) | ((uint32_t)q[0] - o_min0) |
                        ((uint32_t)q[1] - o_min1) | ((uint32_t)q[2] - o_min2));
                    if (diff_bits != 0u) {
                        const HkVec4 rmn_f = v4_min(
                            c_32767, v4_max(c_zero, (sc_off_min + old_min) * sc_mul));
                        const HkVec4 rmx_f = v4_min(
                            c_32767, v4_max(c_zero, (sc_off_max + old_max) * sc_mul));
                        uint16_t rq[8];
                        pack_aabb16_u16(rmn_f, rmx_f, rq);
                        const uint16_t out_bits = (uint16_t)(
                            ((uint32_t)o_max0 - rq[4]) | ((uint32_t)o_max1 - rq[5]) |
                            ((uint32_t)o_max2 - rq[6]) | ((uint32_t)rq[0] - o_min0) |
                            ((uint32_t)rq[1] - o_min1) | ((uint32_t)rq[2] - o_min2));
                        if ((out_bits & 0x8000u) != 0u && thread_ctx) {
                            _Alignas(16) uint8_t ev[0x10];
                            memset(ev, 0, sizeof(ev));
                            store_u16(ev + 0x00, 0x10u);
                            ev[0x02] = 0x00u;
                            ev[0x03] = 0x03u;
                            store_u16(ev + 0x04, 0x0eu);
                            store_u32(ev + 0x08, load_u32(b2 + 0x60));
                            emit_event(cpu, thread_ctx, ev);
                        }
                        b2[0x41] |= 0x10u;
                        memcpy(b2 + 0x50, q, sizeof(q));
                    }
                }
                cur_handle = load_u32(b2 + 0x64);
            } while (cur_handle != first_handle);
        }

        motion_vels += 0x20;
        motions += 0x20;
    }
}

static ABI void native_sub_integrate_last(uint64_t rdi, uint64_t rsi, uint64_t rdx,
                                          uint64_t rcx, uint64_t r8, uint64_t r9,
                                          uint64_t motion_props, uint64_t ctx,
                                          uint64_t thread_ctx, uint64_t region_stats,
                                          uint64_t deactivated_bitfield, uint64_t start_idx) {
    (void)rdi;
    sub_integrate_last_core(NULL,
                            (uint8_t *)(uintptr_t)rsi,
                            (uint8_t *)(uintptr_t)rdx,
                            (int32_t)(uint32_t)rcx,
                            (uint8_t *)(uintptr_t)r8,
                            (uint8_t *)(uintptr_t)r9,
                            (uint8_t *)(uintptr_t)motion_props,
                            (uint8_t *)(uintptr_t)ctx,
                            (uint8_t *)(uintptr_t)thread_ctx,
                            (uint8_t *)(uintptr_t)region_stats,
                            (uint8_t *)(uintptr_t)deactivated_bitfield,
                            (uint32_t)start_idx);
}

static void native_sub_integrate_last_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint8_t *sp = (const uint8_t *)(uintptr_t)regs->r[4];
    const uint64_t motion_props = load_u64(sp + 0x08);
    const uint64_t ctx = load_u64(sp + 0x10);
    const uint64_t thread_ctx = load_u64(sp + 0x18);
    const uint64_t region_stats = load_u64(sp + 0x20);
    const uint64_t deactivated_bitfield = load_u64(sp + 0x28);
    const uint32_t start_idx = load_u32(sp + 0x30);

    sub_integrate_last_core(cpu,
                            (uint8_t *)(uintptr_t)regs->r[6],
                            (uint8_t *)(uintptr_t)regs->r[2],
                            (int32_t)(uint32_t)regs->r[1],
                            (uint8_t *)(uintptr_t)regs->r[8],
                            (uint8_t *)(uintptr_t)regs->r[9],
                            (uint8_t *)(uintptr_t)motion_props,
                            (uint8_t *)(uintptr_t)ctx,
                            (uint8_t *)(uintptr_t)thread_ctx,
                            (uint8_t *)(uintptr_t)region_stats,
                            (uint8_t *)(uintptr_t)deactivated_bitfield,
                            start_idx);
    regs->rip = pop_ret_rc(regs);
}

/* --------------------------------------------------------------------------
 * Inlined helper: 0x07388c0 (151 B) — hclCapsuleShape constructor
 * -------------------------------------------------------------------------- */
typedef struct HkCapsule {
    HkVec4 start;
    HkVec4 end;
    HkVec4 dir;
    float radius;
    float inv_len_sq;
} HkCapsule;

static void capsule_ctor_inline(uint8_t *dst_obj, const uint8_t *start_p,
                                const uint8_t *end_p, float radius, HkCapsule *out_cap) {
    store_u32(dst_obj + 0x08, 0xffff0001u);
    store_u64(dst_obj + 0x00, g_image_base + DATA_CAPSULE_VTABLE_OFFSET);
    store_u32(dst_obj + 0x0c, 2u);
    const HkVec4 start = load_v4(start_p);
    const HkVec4 end = load_v4(end_p);
    store_v4(dst_obj + 0x10, start);
    store_v4(dst_obj + 0x20, end);
    store_f32(dst_obj + 0x40, radius);

    const HkVec4 axis = end - start;
    const float dot = v4_dot3_s(axis, axis);
    const float inv = sse_safe_rsqrt_nr(dot);
    store_v4(dst_obj + 0x30, axis * v4_bcast(inv));
    const float len = dot * inv;
    const float inv_len_sq = 1.0f / (len * len);
    store_f32(dst_obj + 0x44, inv_len_sq);

    out_cap->start = start;
    out_cap->end = end;
    out_cap->dir = axis * v4_bcast(inv);
    out_cap->radius = radius;
    out_cap->inv_len_sq = inv_len_sq;
}

/* --------------------------------------------------------------------------
 * Target 2: 0x07cc9a0 (26636 B) — hclCapsuleShape::collideParticles
 * -------------------------------------------------------------------------- */
static void capsule_collide_particles_core(BbCpu *cpu, const uint8_t *collidable,
                                           const uint8_t *particle_set,
                                           const uint8_t *p_radius_holder,
                                           const uint8_t *p_friction_holder,
                                           const uint8_t *sim_data,
                                           float dt) {
    const uint8_t *const local_cap = (const uint8_t *)(uintptr_t)load_u64(collidable + 0x88);
    const HkVec4 c0 = load_v4(collidable + 0x20);
    const HkVec4 c1 = load_v4(collidable + 0x30);
    const HkVec4 c2 = load_v4(collidable + 0x40);
    const HkVec4 c_pos = load_v4(collidable + 0x50);
    const HkVec4 c_lin_vel = load_v4(collidable + 0x60);
    const HkVec4 c_ang_vel = load_v4(collidable + 0x70);

    const HkVec4 s_local = load_v4(local_cap + 0x10);
    const HkVec4 e_local = load_v4(local_cap + 0x20);
    const HkVec4 start_w = c_pos + ((c0 * v4_bcast(s_local[0])) +
                                    (c1 * v4_bcast(s_local[1])) +
                                    (c2 * v4_bcast(s_local[2])));
    const HkVec4 end_w = c_pos + ((c0 * v4_bcast(e_local[0])) +
                                  (c1 * v4_bcast(e_local[1])) +
                                  (c2 * v4_bcast(e_local[2])));
    const float cap_radius_in = load_f32(local_cap + 0x40);

    _Alignas(16) uint8_t start_buf[16], end_buf[16];
    store_v4(start_buf, start_w);
    store_v4(end_buf, end_w);

    HkCapsule cap;
    _Alignas(16) uint8_t cap_obj[0x200];
    memset(cap_obj, 0, sizeof(cap_obj));
    if (g_inline_capsule_ctor) {
        capsule_ctor_inline(cap_obj, start_buf, end_buf, cap_radius_in, &cap);
    } else {
        /* Bridge 0x07388c0 if its bytes do not match. */
        const uint64_t saved_xmm0 = 0;
        (void)saved_xmm0;
        if (cpu) {
            float prev_v0 = 0.0f;
            memcpy(&prev_v0, (const uint8_t *)cpu + BBCPU_OFF_V0_F0, sizeof(prev_v0));
            memcpy((uint8_t *)cpu + BBCPU_OFF_V0_F0, &cap_radius_in, sizeof(cap_radius_in));
            const uint64_t cargs[3] = {(uint64_t)(uintptr_t)cap_obj,
                                       (uint64_t)(uintptr_t)start_buf,
                                       (uint64_t)(uintptr_t)end_buf};
            bbcpu_call_abi_cpu(cpu, (uintptr_t)(g_image_base + HELPER_CAPSULE_CTOR_OFFSET),
                               3, cargs);
            memcpy((uint8_t *)cpu + BBCPU_OFF_V0_F0, &prev_v0, sizeof(prev_v0));
            cap.start = load_v4(cap_obj + 0x10);
            cap.end = load_v4(cap_obj + 0x20);
            cap.dir = load_v4(cap_obj + 0x30);
            cap.radius = load_f32(cap_obj + 0x40);
            cap.inv_len_sq = load_f32(cap_obj + 0x44);
        } else {
            capsule_ctor_inline(cap_obj, start_buf, end_buf, cap_radius_in, &cap);
        }
    }

    const uint16_t *indices = (const uint16_t *)(uintptr_t)load_u64(particle_set + 0x00);
    const int32_t count = load_i32(particle_set + 0x08);
    const uint32_t num_blocks =
        (((uint32_t)count + (((uint32_t)(count >> 31)) >> 28)) >> 4) & 0xffffu;

    uint8_t *const pos_base = (uint8_t *)(uintptr_t)load_u64(sim_data + 0x18);
    uint8_t *const prev_base = (uint8_t *)(uintptr_t)load_u64(sim_data + 0x28);
    const HkVec4 cap_start = cap.start;
    const HkVec4 cap_axis = cap.end - cap.start;
    const HkVec4 cap_rad_v = v4_bcast(cap.radius);
    const float inv_len_sq = cap.inv_len_sq;
    const HkVec4 dt_v = v4_bcast(dt);
    const float bias = load_f32((const uint8_t *)(uintptr_t)(g_image_base +
                                                             DATA_CAPSULE_BIAS_OFFSET));

    if (num_blocks != 0u) {
        const uint8_t *const rad_base = (const uint8_t *)(uintptr_t)load_u64(p_radius_holder);
        const uint8_t *const fric_base = (const uint8_t *)(uintptr_t)load_u64(p_friction_holder);

        for (uint32_t blk = 0; blk < num_blocks; ++blk) {
            const size_t vec_byte_off = ((size_t)blk << 4) * 4u;
            const HkVec4 p_rad_blk[4] = {
                load_v4(rad_base + vec_byte_off + 0x00),
                load_v4(rad_base + vec_byte_off + 0x10),
                load_v4(rad_base + vec_byte_off + 0x20),
                load_v4(rad_base + vec_byte_off + 0x30),
            };
            const HkVec4 p_fric_blk[4] = {
                load_v4(fric_base + vec_byte_off + 0x00),
                load_v4(fric_base + vec_byte_off + 0x10),
                load_v4(fric_base + vec_byte_off + 0x20),
                load_v4(fric_base + vec_byte_off + 0x30),
            };

            uint32_t lane_off[4][4];
            HkVec4 p_in[4][4];
            HkVec4 closest[4][4];
            HkVec4 diff[4][4];
            HkVec4 dist_sq[4];
            HkVec4 inv_dist[4];
            uint32_t hit_mask[4];
            uint32_t any_hit = 0u;

            for (int g = 0; g < 4; ++g) {
                for (int l = 0; l < 4; ++l) {
                    lane_off[g][l] = (uint32_t)indices[g * 4 + l] << 4;
                    p_in[g][l] = load_v4(pos_base + lane_off[g][l]);
                }

                HkVec4 t_v;
                for (int l = 0; l < 4; ++l) {
                    const float proj = v4_dot3_s(p_in[g][l] - cap_start, cap_axis) * inv_len_sq;
                    t_v[l] = f32_min_sse(f32_max_sse(0.0f, proj), 1.0f);
                }

                HkVec4 d2_v;
                HkVec4 id_v;
                for (int l = 0; l < 4; ++l) {
                    closest[g][l] = cap_start + (cap_axis * v4_bcast(t_v[l]));
                    diff[g][l] = p_in[g][l] - closest[g][l];
                    d2_v[l] = v4_dot3_s(diff[g][l], diff[g][l]);
                }
                for (int l = 0; l < 4; ++l) {
                    const float d2b = bias + d2_v[l];
                    d2_v[l] = d2b;
                    id_v[l] = sse_safe_rsqrt_nr(d2b);
                }
                dist_sq[g] = d2_v;
                inv_dist[g] = id_v;

                uint32_t mask = 0u;
                for (int l = 0; l < 4; ++l) {
                    const float signed_d = ((d2_v[l] * id_v[l]) - cap.radius) - p_rad_blk[g][l];
                    if ((f32_to_bits(signed_d) & 0x80000000u) != 0u) {
                        mask |= (1u << l);
                    }
                }
                hit_mask[g] = mask;
                any_hit |= mask;
            }

            if (any_hit != 0u) {
                for (int g = 0; g < 4; ++g) {
                    const uint32_t mask = hit_mask[g];
                    if (mask == 0u) continue;

                    /* Load all active lanes' current pos and prevPos before any stores
                     * so duplicate particle indices within a 4-lane group match the
                     * original unrolled SIMD switch semantics. */
                    HkVec4 cur_pos[4];
                    HkVec4 cur_prev[4];
                    HkVec4 out_pos[4];
                    HkVec4 out_prev[4];

                    for (int l = 0; l < 4; ++l) {
                        if ((mask & (1u << l)) == 0u) continue;
                        cur_pos[l] = load_v4(pos_base + lane_off[g][l]);
                        cur_prev[l] = load_v4(prev_base + lane_off[g][l]);
                    }
                    for (int l = 0; l < 4; ++l) {
                        if ((mask & (1u << l)) == 0u) continue;
                        const HkVec4 normal = diff[g][l] * v4_bcast(inv_dist[g][l]);
                        const HkVec4 contact_pt = closest[g][l] + (cap_rad_v * normal);
                        const HkVec4 p_rad_v = v4_bcast(p_rad_blk[g][l]);
                        const float pen = p_rad_v[0] - v4_dot3_s(cur_pos[l] - contact_pt, normal);
                        const HkVec4 np = cur_pos[l] + (normal * v4_bcast(pen));

                        const HkVec4 rel = contact_pt - c_pos;
                        const HkVec4 surf_vel = c_lin_vel + v4_cross(c_ang_vel, rel);
                        const HkVec4 delta = (np - cur_prev[l]) - (dt_v * surf_vel);
                        const HkVec4 tang = delta - (normal * v4_dot3_bcast(delta, normal));
                        const HkVec4 fric_v = v4_bcast(p_fric_blk[g][l]);

                        out_pos[l] = np;
                        out_prev[l] = cur_prev[l] + (fric_v * tang);
                    }
                    for (int l = 0; l < 4; ++l) {
                        if ((mask & (1u << l)) == 0u) continue;
                        store_v4(pos_base + lane_off[g][l], out_pos[l]);
                        store_v4(prev_base + lane_off[g][l], out_prev[l]);
                    }
                }
            }

            indices += 16;
        }
    }

    const uint32_t rem = (uint32_t)count & 0xfu;
    if (rem != 0u) {
        const uint8_t *const props_holder = (const uint8_t *)(uintptr_t)load_u64(sim_data + 0x10);
        const uint8_t *const props_base = (const uint8_t *)(uintptr_t)load_u64(props_holder + 0x38);
        for (uint32_t i = 0; i < rem; ++i) {
            const uint32_t p_off = (uint32_t)indices[i] << 4;
            const HkVec4 p_rad_v = v4_load_f32_bcast(props_base + p_off + 0x08);
            const HkVec4 p = load_v4(pos_base + p_off);

            float t = v4_dot3_s(p - cap_start, cap_axis) * inv_len_sq;
            t = f32_max_sse(t, 0.0f);
            t = f32_min_sse(t, 1.0f);
            const HkVec4 closest = cap_start + (cap_axis * v4_bcast(t));
            const HkVec4 diff = p - closest;
            const float dist_sq = v4_dot3_s(diff, diff); /* No bias in scalar tail. */
            const float inv_dist = sse_safe_rsqrt_nr(dist_sq);
            const float signed_d = ((dist_sq * inv_dist) - cap.radius) - p_rad_v[0];
            if ((f32_to_bits(signed_d) & 0x80000000u) == 0u) continue;

            const HkVec4 normal = diff * v4_bcast(inv_dist);
            const HkVec4 contact_pt = closest + (cap_rad_v * normal);
            const HkVec4 p_fric_v = v4_load_f32_bcast(props_base + p_off + 0x0c);
            const HkVec4 prev = load_v4(prev_base + p_off);

            const float pen = p_rad_v[0] - v4_dot3_s(p - contact_pt, normal);
            const HkVec4 np = p + (normal * v4_bcast(pen));
            const HkVec4 rel = contact_pt - c_pos;
            const HkVec4 surf_vel = c_lin_vel + v4_cross(c_ang_vel, rel);
            const HkVec4 delta = (np - prev) - (dt_v * surf_vel);
            const HkVec4 tang = delta - (normal * v4_dot3_bcast(delta, normal));

            store_v4(pos_base + p_off, np);
            store_v4(prev_base + p_off, prev + (p_fric_v * tang));
        }
    }
}

static ABI void native_capsule_collide_particles(uint64_t rdi, uint64_t rsi, uint64_t rdx,
                                                 uint64_t rcx, uint64_t r8, float dt) {
    capsule_collide_particles_core(NULL,
                                   (const uint8_t *)(uintptr_t)rdi,
                                   (const uint8_t *)(uintptr_t)rsi,
                                   (const uint8_t *)(uintptr_t)rdx,
                                   (const uint8_t *)(uintptr_t)rcx,
                                   (const uint8_t *)(uintptr_t)r8,
                                   dt);
}

static void native_capsule_collide_particles_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const float dt = cpu_read_xmm0_f32(cpu);
    capsule_collide_particles_core(cpu,
                                   (const uint8_t *)(uintptr_t)regs->r[7],
                                   (const uint8_t *)(uintptr_t)regs->r[6],
                                   (const uint8_t *)(uintptr_t)regs->r[2],
                                   (const uint8_t *)(uintptr_t)regs->r[1],
                                   (const uint8_t *)(uintptr_t)regs->r[8],
                                   dt);
    regs->rip = pop_ret_rc(regs);
}

/* --------------------------------------------------------------------------
 * Installation & reporting
 * -------------------------------------------------------------------------- */
static int install_one(uint64_t image_base, uint64_t offset, size_t size,
                       uint64_t expected_hash, const void *native_fn, BbNativeRc rc_fn) {
    const uint64_t h = fnv1a_64((const uint8_t *)(uintptr_t)(image_base + offset), size);
    if (h != expected_hash) return 0;
    bbcpu_set_native(image_base + offset, native_fn);
    bbcpu_set_native_rc(image_base + offset, rc_fn);
    bbcpu_recomp_exclude(image_base + offset, size);
    return 1;
}

static int havok_native_enabled(void) {
    if (!bbcpu_enabled()) return 0;
    const char *env = getenv("BB_NATIVE_HAVOK");
    return env && *env == '1';
}

void runtime_havok_solver_native_load(uint64_t image_base) {
    g_installed_integrate = 0;
    g_installed_capsule = 0;
    g_inline_grid_hash = 0;
    g_inline_motion_disp = 0;
    g_inline_swept_aabb = 0;
    g_inline_capsule_ctor = 0;

    if (!havok_native_enabled()) return;
    g_image_base = image_base;

    g_inline_grid_hash =
        (fnv1a_64((const uint8_t *)(uintptr_t)(image_base + HELPER_GRID_HASH_OFFSET),
                  HELPER_GRID_HASH_SIZE) == HELPER_GRID_HASH_FNV1A);
    g_inline_motion_disp =
        (fnv1a_64((const uint8_t *)(uintptr_t)(image_base + HELPER_MOTION_DISP_OFFSET),
                  HELPER_MOTION_DISP_SIZE) == HELPER_MOTION_DISP_FNV1A);
    g_inline_swept_aabb =
        (fnv1a_64((const uint8_t *)(uintptr_t)(image_base + HELPER_SWEPT_AABB_OFFSET),
                  HELPER_SWEPT_AABB_SIZE) == HELPER_SWEPT_AABB_FNV1A);
    g_inline_capsule_ctor =
        (fnv1a_64((const uint8_t *)(uintptr_t)(image_base + HELPER_CAPSULE_CTOR_OFFSET),
                  HELPER_CAPSULE_CTOR_SIZE) == HELPER_CAPSULE_CTOR_FNV1A);

    g_installed_integrate = install_one(image_base,
                                        SUB_INTEGRATE_LAST_OFFSET,
                                        SUB_INTEGRATE_LAST_SIZE,
                                        SUB_INTEGRATE_LAST_FNV1A,
                                        (const void *)native_sub_integrate_last,
                                        native_sub_integrate_last_rc);
    g_installed_capsule = install_one(image_base,
                                      CAPSULE_COLLIDE_PARTICLES_OFFSET,
                                      CAPSULE_COLLIDE_PARTICLES_SIZE,
                                      CAPSULE_COLLIDE_PARTICLES_FNV1A,
                                      (const void *)native_capsule_collide_particles,
                                      native_capsule_collide_particles_rc);
}

void runtime_havok_solver_native_report(void) {
    if (!havok_native_enabled()) return;
    const int total = g_installed_integrate + g_installed_capsule;
    if (total > 0) {
        printf("Havok solver native: %d/2 installed "
               "(subIntegrateLast=%d [gridHash=%d, motionDisp=%d, sweptAabb=%d], "
               "capsuleCollideParticles=%d [capsuleCtor=%d])\n",
               total, g_installed_integrate, g_inline_grid_hash, g_inline_motion_disp,
               g_inline_swept_aabb, g_installed_capsule, g_inline_capsule_ctor);
    }
}

#ifdef BB_HAVOK_SOLVER_NATIVE_TEST_EXPORTS
void runtime_havok_solver_native_set_test_context(uint64_t image_base,
                                                  int inline_grid_hash,
                                                  int inline_motion_disp,
                                                  int inline_swept_aabb,
                                                  int inline_capsule_ctor) {
    g_image_base = image_base;
    g_inline_grid_hash = inline_grid_hash;
    g_inline_motion_disp = inline_motion_disp;
    g_inline_swept_aabb = inline_swept_aabb;
    g_inline_capsule_ctor = inline_capsule_ctor;
}

void runtime_havok_solver_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                                uint64_t *out_offsets, size_t *out_sizes,
                                                int max_count, int *out_count) {
    struct Entry {
        uint64_t offset;
        size_t size;
        const void *native_fn;
        BbNativeRc rc_fn;
    };
    const struct Entry entries[] = {
        {SUB_INTEGRATE_LAST_OFFSET, SUB_INTEGRATE_LAST_SIZE,
         (const void *)native_sub_integrate_last, native_sub_integrate_last_rc},
        {CAPSULE_COLLIDE_PARTICLES_OFFSET, CAPSULE_COLLIDE_PARTICLES_SIZE,
         (const void *)native_capsule_collide_particles, native_capsule_collide_particles_rc},
    };
    const int count = (int)(sizeof(entries) / sizeof(entries[0]));
    const int n = max_count < count ? max_count : count;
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
void runtime_havok_solver_native_load(uint64_t image_base) { (void)image_base; }
void runtime_havok_solver_native_report(void) {}
#endif
