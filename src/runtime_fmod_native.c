/* Native ARM64/NEON replacements for hot FMOD mixer & DSP kernels:
 *
 *   0xdc54a0 (0x0b7 B,  183 B): mono -> stereo gain-accumulate (xmm0, xmm1)
 *   0xdc5560 (0x0a8 B,  168 B): stereo -> stereo diagonal gain-accumulate (xmm0, xmm1)
 *   0xdc5610 (0x13c B,  316 B): mono -> 6ch gain-accumulate
 *   0xdc5750 (0x11a B,  282 B): 6ch -> 6ch diagonal gain-accumulate
 *   0xdc5870 (0x11c B,  284 B): mono -> 8ch gain-accumulate
 *   0xdc5990 (0x15a B,  346 B): stereo -> 8ch mix-matrix gain-accumulate (7th arg on stack)
 *   0xdc5af0 (0x038 B,   56 B): 8ch -> 8ch diagonal gain-accumulate
 *   0xd84120 (0x2de B,  734 B): MixMatrix linear gain ramp
 *   0xd82910 (0x1802 B, 6146 B): MixMatrix processor (inlines ramp + all 7 0xdc5* loops)
 *   0xd921e0 (0xb03 B, 2819 B): 2-pole cascaded one-pole lowpass filter
 *   0xd88290 (0xce2 B, 3298 B): Echo int16 ring-buffer DSP
 *   0xe106d0 (0xd87 B, 3463 B): 8-line FDN SFXReverb core (inlines helper 0xe11460)
 *   0xdc7480 (0x29b B,  667 B): Resampler_Linear_Int16_Mono
 *   0xdc7720 (0x251 B,  593 B): Resampler_Linear_Int16_Stereo
 *   0xd9b6e0 (0x98c B, 2444 B): Resampler_NoInterp (ch 1..5, 7th arg on stack)
 *   0xd81a40 (0x640 B, 1600 B): Limiter / Envelope DSP (exact SSE op order)
 *   0xdc6700 (0xd7c B, 3452 B): Resampler_Linear (ch 1..5, 7th arg on stack)
 *   0xd22a30 (0x041 B,   65 B): free-slot scan (0xface0ff sentinel)
 *   0xd8ad50 (0x4ec B, 1260 B): FMOD::DSPFlange::process (int16 circular delay + quarter-wave LUT)
 *
 * All nineteen functions are hash-verified against eboot.elf via FNV-1a (the eighteen mixer/DSP
 * functions contain zero fs-relative TLS loads, so raw and post-patch_fs_loads hashes match).
 * FP contraction is disabled (STDC FP_CONTRACT OFF) so mul+add/sub never fuse, preserving exact
 * IEEE-754 operation order and rounding (0 ULP vs guest code).
 *
 * The thirteen mixer/DSP kernels register bbcpu_set_native, bbcpu_set_native_rc, and
 * bbcpu_recomp_exclude. SFXReverb uses bbcpu_set_native + bbcpu_recomp_exclude (no RcFn since
 * xmm1 carries drylevel and SFXReverb runs once per mix block).
 *
 * BB_NATIVE_FMOD=1 enables all hash-verified replacements (default 0 for A/B verification). */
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
#define BB_FMOD_NEON 1
#else
#define BB_FMOD_NEON 0
#endif

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU
enum {
    FMOD_DC54A0_OFFSET = 0xdc54a0u,
    FMOD_DC54A0_SIZE = 0x0b7u, /* 183 bytes */
    FMOD_DC5560_OFFSET = 0xdc5560u,
    FMOD_DC5560_SIZE = 0x0a8u, /* 168 bytes */
    FMOD_DC5610_OFFSET = 0xdc5610u,
    FMOD_DC5610_SIZE = 0x13cu, /* 316 bytes */
    FMOD_DC5750_OFFSET = 0xdc5750u,
    FMOD_DC5750_SIZE = 0x11au, /* 282 bytes */
    FMOD_DC5870_OFFSET = 0xdc5870u,
    FMOD_DC5870_SIZE = 0x11cu, /* 284 bytes */
    FMOD_DC5990_OFFSET = 0xdc5990u,
    FMOD_DC5990_SIZE = 0x15au, /* 346 bytes */
    FMOD_DC5AF0_OFFSET = 0xdc5af0u,
    FMOD_DC5AF0_SIZE = 0x038u, /* 56 bytes */

    FMOD_MIX_RAMP_OFFSET = 0xd84120u,
    FMOD_MIX_RAMP_SIZE = 0x2deu, /* 734 bytes */
    FMOD_MIX_MATRIX_OFFSET = 0xd82910u,
    FMOD_MIX_MATRIX_SIZE = 0x1802u, /* 6146 bytes */

    FMOD_LOWPASS_OFFSET = 0xd921e0u,
    FMOD_LOWPASS_SIZE = 0xb03u, /* 2819 bytes */
    FMOD_ECHO_OFFSET = 0xd88290u,
    FMOD_ECHO_SIZE = 0xce2u, /* 3298 bytes */

    FMOD_SFX_REVERB_OFFSET = 0xe106d0u,
    FMOD_SFX_REVERB_SIZE = 0xd87u, /* 3463 bytes */
    FMOD_DOWNMIX_OFFSET = 0xe11460u,
    FMOD_DOWNMIX_SIZE = 0x221u, /* 545 bytes */

    FMOD_RESAMPLE_MONO_S16_OFFSET = 0xdc7480u,
    FMOD_RESAMPLE_MONO_S16_SIZE = 0x29bu, /* 667 bytes */
    FMOD_RESAMPLE_STEREO_S16_OFFSET = 0xdc7720u,
    FMOD_RESAMPLE_STEREO_S16_SIZE = 0x251u, /* 593 bytes */

    FMOD_RESAMPLE_NOINTERP_OFFSET = 0x0d9b6e0u,
    FMOD_RESAMPLE_NOINTERP_SIZE = 0x98cu, /* 2444 bytes */
    FMOD_LIMITER_OFFSET = 0x0d81a40u,
    FMOD_LIMITER_SIZE = 0x640u, /* 1600 bytes */
    FMOD_RESAMPLE_LINEAR_OFFSET = 0x0dc6700u,
    FMOD_RESAMPLE_LINEAR_SIZE = 0xd7cu, /* 3452 bytes */
    FMOD_FREESLOT_OFFSET = 0x0d22a30u,
    FMOD_FREESLOT_SIZE = 0x041u, /* 65 bytes */
    FMOD_FLANGE_OFFSET = 0x0d8ad50u,
    FMOD_FLANGE_SIZE = 0x4ecu, /* 1260 bytes (includes 4-entry quadrant jump table at 0xd8b22c) */

    /* Mutable anti-denormal DC bias global used by 0xd921e0 (0x1e3ce508 initial value). */
    FMOD_DENORM_BIAS_OFFSET = 0x511d1a4u,

    /* Byte offsets inside BbCpu (bbcpu/src/cpu/cpu_internal.h). */
    BBCPU_OFF_V0_F0 = 0x90u,
    BBCPU_OFF_V1_F0 = 0xb0u,
};

static const uint64_t FMOD_DC54A0_FNV1A = 0xd9affe1247d2072aull;
static const uint64_t FMOD_DC5560_FNV1A = 0x1fef8b5fcd9eb4d9ull;
static const uint64_t FMOD_DC5610_FNV1A = 0x51afe7b31b11b835ull;
static const uint64_t FMOD_DC5750_FNV1A = 0xcf69984e4347138dull;
static const uint64_t FMOD_DC5870_FNV1A = 0x1623898e6787169aull;
static const uint64_t FMOD_DC5990_FNV1A = 0xea903817ddebd10eull;
static const uint64_t FMOD_DC5AF0_FNV1A = 0x28e0afda053386fdull;
static const uint64_t FMOD_MIX_RAMP_FNV1A = 0x22262f3a869d0b91ull;
static const uint64_t FMOD_MIX_MATRIX_FNV1A = 0x3462fbdcf66b48f1ull;
static const uint64_t FMOD_LOWPASS_FNV1A = 0x40721f52802ee252ull;
static const uint64_t FMOD_ECHO_FNV1A = 0xb9c546e047277b86ull;
static const uint64_t FMOD_SFX_REVERB_FNV1A = 0xf741033c10df2dfeull;
static const uint64_t FMOD_DOWNMIX_FNV1A = 0xc6a711c2bb66f710ull;
static const uint64_t FMOD_RESAMPLE_MONO_S16_FNV1A = 0x0e405bae54c24526ull;
static const uint64_t FMOD_RESAMPLE_STEREO_S16_FNV1A = 0x8b86013c5b9e183aull;
static const uint64_t FMOD_RESAMPLE_NOINTERP_FNV1A = 0x2382c03a150d8239ull;
static const uint64_t FMOD_LIMITER_FNV1A = 0x34944314799b56ccull;
static const uint64_t FMOD_RESAMPLE_LINEAR_FNV1A = 0x3230826a32364568ull;
static const uint64_t FMOD_FREESLOT_FNV1A = 0x15ca1af917cfb9c2ull;
static const uint64_t FMOD_FLANGE_FNV1A = 0x4f994d99dee8889full;

static const float FMOD_RESAMPLE_K_FRAC = 4.656612873077392578125e-10f; /* 0x30000000 = 2^-31 */
static const float FMOD_RESAMPLE_K_FRAC32 = 2.3283064365386962890625e-10f; /* 0x2f800000 = 2^-32 */
static const float FMOD_RESAMPLE_K_S8 = 0.0078125f;                        /* 0x3c000000 = 2^-7 */
static const float FMOD_RESAMPLE_K_S16 = 3.0517578125e-5f;                 /* 0x38000000 = 2^-15 */
static const float FMOD_RESAMPLE_K_S24 = 1.1920928955078125e-7f;           /* 0x34000000 = 2^-23 */
static const float FMOD_RESAMPLE_K_S32 = 4.656612873077392578125e-10f;     /* 0x30000000 = 2^-31 */
static const float FMOD_RESAMPLE_K_NEG_S32 = -4.656612873077392578125e-10f;/* 0xb0000000 = -2^-31 */

/* Anti-denormal alternating DC bias constants (0x26901d7d / 0xa6901d7d). */
static const float FMOD_DENORM_POS = 1.0000000036274937e-15f;
static const float FMOD_DENORM_NEG = -1.0000000036274937e-15f;

/* MixMatrix near-zero threshold (0x4885580 = 0x37a7c5ac). */
static const float FMOD_MIX_EPS = 1.9999999494757503e-5f;

/* Lowpass coefficient constants (0x4886608..0x4886620). */
static const float FMOD_LPF_MAX_CUTOFF = 22000.0f;         /* 0x46abe000 */
static const float FMOD_LPF_INV_PI = 0.31830987334251404f; /* 0x3ea2f983 */
static const float FMOD_LPF_INV_2PI = 0.15915493667125702f;/* 0x3e22f983 */
static const float FMOD_LPF_NEG_3PI = -0.9549295902252197f;/* 0xbf747644 */
static const float FMOD_LPF_BIAS_HZ = 66000.0f;            /* 0x4780e800 */
static const float FMOD_LPF_TWO_THIRDS = 0.6666666865348816f; /* 0x3f2aaaab */

/* Echo int16 conversion constants (0x4885a48 / 0x4885a54). */
static const float FMOD_ECHO_INV_32767 = 3.0518509447574615e-5f; /* 0x38000100 */
static const float FMOD_ECHO_SCALE_32767 = 32767.0f;             /* 0x46fffe00 */

static uint32_t g_local_denorm_bias = 0x1e3ce508u; /* 9.999999682655225e-21f */
static uint32_t *g_denorm_bias_ptr = &g_local_denorm_bias;

static inline uint16_t fmod_load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int16_t fmod_load_i16(const uint8_t *p) {
    int16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t fmod_load_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int32_t fmod_load_i32(const uint8_t *p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t fmod_load_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float fmod_load_f32(const uint8_t *p) {
    float v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float fmod_bits_f32(uint32_t u) {
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline void fmod_store_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static inline void fmod_store_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void fmod_store_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void fmod_store_f32(uint8_t *p, float v) { memcpy(p, &v, sizeof(v)); }

/* Matches x86 vucomiss a, b; jnz (true iff ordered and unequal). */
static inline int fmod_ordered_neq(float a, float b) {
    return !isnan(a) && !isnan(b) && a != b;
}

/* Matches x86 vucomiss a, b; je (true iff equal or unordered/NaN). */
static inline int fmod_vucomiss_eq(float a, float b) {
    return isnan(a) || isnan(b) || a == b;
}

/* Matches x86 vandps |x|, 0x7fffffff; vucomiss |x|, eps; jae (false for < eps or NaN). */
static inline int fmod_abs_ge_eps(float x) {
    return fabsf(x) >= FMOD_MIX_EPS;
}

static inline uint64_t fmod_pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static inline float fmod_cpu_read_xmm0_f32(const BbCpu *cpu) {
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)cpu + BBCPU_OFF_V0_F0, sizeof(v));
    return v;
}

static inline float fmod_cpu_read_xmm1_f32(const BbCpu *cpu) {
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)cpu + BBCPU_OFF_V1_F0, sizeof(v));
    return v;
}

#if BB_FMOD_NEON
static inline float32x4_t fmod_load_f32x4(const float *p) {
    float32x4_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void fmod_store_f32x4(float *p, float32x4_t v) { memcpy(p, &v, sizeof(v)); }

static inline float32x2_t fmod_load_f32x2(const float *p) {
    float32x2_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void fmod_store_f32x2(float *p, float32x2_t v) { memcpy(p, &v, sizeof(v)); }

static inline int16x4_t fmod_load_i16x4(const int16_t *p) {
    int16x4_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void fmod_store_i16x4(int16_t *p, int16x4_t v) { memcpy(p, &v, sizeof(v)); }
#endif

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

/* ============================================================================
 * 0xdc54a0..0xdc5af0: 7 pure-leaf gain-accumulate inner loops
 * ============================================================================ */

/* 0xdc54a0: mono -> stereo gain-accumulate. */
static void fmod_dc54a0_core(const float *in, float *out, uint32_t count, float g0, float g1) {
    uint32_t blocks = count >> 2;
#if BB_FMOD_NEON
    if (blocks) {
        const float32x4_t g = {g0, g1, g0, g1};
        do {
            const float32x4_t s = fmod_load_f32x4(in);
            const float32x4_t lo = __builtin_shufflevector(s, s, 0, 0, 1, 1);
            const float32x4_t hi = __builtin_shufflevector(s, s, 2, 2, 3, 3);
            const float32x4_t o0 = vaddq_f32(vmulq_f32(g, lo), fmod_load_f32x4(out));
            const float32x4_t o1 = vaddq_f32(vmulq_f32(g, hi), fmod_load_f32x4(out + 4));
            fmod_store_f32x4(out, o0);
            fmod_store_f32x4(out + 4, o1);
            in += 4;
            out += 8;
        } while (--blocks);
    }
#else
    for (uint32_t b = 0; b < blocks; ++b) {
        const float s0 = in[0], s1 = in[1], s2 = in[2], s3 = in[3];
        out[0] = (g0 * s0) + out[0];
        out[1] = (g1 * s0) + out[1];
        out[2] = (g0 * s1) + out[2];
        out[3] = (g1 * s1) + out[3];
        out[4] = (g0 * s2) + out[4];
        out[5] = (g1 * s2) + out[5];
        out[6] = (g0 * s3) + out[6];
        out[7] = (g1 * s3) + out[7];
        in += 4;
        out += 8;
    }
#endif
    uint32_t tail = count & 3u;
    while (tail--) {
        const float s = in[0];
        out[0] = (g0 * s) + out[0];
        out[1] = (g1 * s) + out[1];
        in += 1;
        out += 2;
    }
}

/* 0xdc5560: stereo -> stereo diagonal gain-accumulate. */
static void fmod_dc5560_core(const float *in, float *out, uint32_t count, float g0, float g1) {
    uint32_t blocks = count >> 2;
#if BB_FMOD_NEON
    if (blocks) {
        const float32x4_t g = {g0, g1, g0, g1};
        do {
            const float32x4_t o0 = vaddq_f32(vmulq_f32(g, fmod_load_f32x4(in)),
                                             fmod_load_f32x4(out));
            const float32x4_t o1 = vaddq_f32(vmulq_f32(g, fmod_load_f32x4(in + 4)),
                                             fmod_load_f32x4(out + 4));
            fmod_store_f32x4(out, o0);
            fmod_store_f32x4(out + 4, o1);
            in += 8;
            out += 8;
        } while (--blocks);
    }
#else
    for (uint32_t b = 0; b < blocks; ++b) {
        out[0] = (g0 * in[0]) + out[0];
        out[1] = (g1 * in[1]) + out[1];
        out[2] = (g0 * in[2]) + out[2];
        out[3] = (g1 * in[3]) + out[3];
        out[4] = (g0 * in[4]) + out[4];
        out[5] = (g1 * in[5]) + out[5];
        out[6] = (g0 * in[6]) + out[6];
        out[7] = (g1 * in[7]) + out[7];
        in += 8;
        out += 8;
    }
#endif
    uint32_t tail = count & 3u;
    while (tail--) {
        out[0] = (g0 * in[0]) + out[0];
        out[1] = (g1 * in[1]) + out[1];
        in += 2;
        out += 2;
    }
}

/* 0xdc5610: mono -> 6ch gain-accumulate. */
static void fmod_dc5610_core(const float *in, float *out, uint32_t count,
                             const float *g0, const float *g1) {
    if (count == 0u) return;
    const float a0 = g0[0], a1 = g0[1], a2 = g0[2], a3 = g0[3];
    const float b0 = g1[0], b1 = g1[1];
    uint32_t blocks = count >> 2;
#if BB_FMOD_NEON
    const float32x4_t v0 = {a0, a1, a2, a3};
    const float32x4_t v1 = {b0, b1, a0, a1};
    if (blocks) {
        const float32x4_t v2 = {a2, a3, b0, b1};
        do {
            const float32x4_t s = fmod_load_f32x4(in);
            const float32x4_t s0 = vdupq_laneq_f32(s, 0);
            const float32x4_t s01 = __builtin_shufflevector(s, s, 0, 0, 1, 1);
            const float32x4_t s1 = vdupq_laneq_f32(s, 1);
            const float32x4_t s2 = vdupq_laneq_f32(s, 2);
            const float32x4_t s23 = __builtin_shufflevector(s, s, 2, 2, 3, 3);
            const float32x4_t s3 = vdupq_laneq_f32(s, 3);

            const float32x4_t o0 = vaddq_f32(vmulq_f32(v0, s0), fmod_load_f32x4(out));
            const float32x4_t o1 = vaddq_f32(vmulq_f32(v1, s01), fmod_load_f32x4(out + 4));
            const float32x4_t o2 = vaddq_f32(vmulq_f32(v2, s1), fmod_load_f32x4(out + 8));
            const float32x4_t o3 = vaddq_f32(vmulq_f32(v0, s2), fmod_load_f32x4(out + 12));
            const float32x4_t o4 = vaddq_f32(vmulq_f32(v1, s23), fmod_load_f32x4(out + 16));
            const float32x4_t o5 = vaddq_f32(vmulq_f32(v2, s3), fmod_load_f32x4(out + 20));

            fmod_store_f32x4(out, o0);
            fmod_store_f32x4(out + 4, o1);
            fmod_store_f32x4(out + 8, o2);
            fmod_store_f32x4(out + 12, o3);
            fmod_store_f32x4(out + 16, o4);
            fmod_store_f32x4(out + 20, o5);
            in += 4;
            out += 24;
        } while (--blocks);
    }
    uint32_t tail = count & 3u;
    if (tail) {
        const float32x2_t v1_lo = {b0, b1};
        do {
            const float32x4_t s0 = vdupq_n_f32(in[0]);
            const float32x2_t s0_lo = vdup_n_f32(in[0]);
            fmod_store_f32x4(out, vaddq_f32(vmulq_f32(v0, s0), fmod_load_f32x4(out)));
            fmod_store_f32x2(out + 4, vadd_f32(vmul_f32(v1_lo, s0_lo), fmod_load_f32x2(out + 4)));
            in += 1;
            out += 6;
        } while (--tail);
    }
#else
    const uint32_t total = count;
    for (uint32_t i = 0; i < total; ++i) {
        const float s = in[i];
        out[0] = (a0 * s) + out[0];
        out[1] = (a1 * s) + out[1];
        out[2] = (a2 * s) + out[2];
        out[3] = (a3 * s) + out[3];
        out[4] = (b0 * s) + out[4];
        out[5] = (b1 * s) + out[5];
        out += 6;
    }
    (void)blocks;
#endif
}

/* 0xdc5750: 6ch -> 6ch diagonal gain-accumulate. */
static void fmod_dc5750_core(const float *in, float *out, uint32_t count,
                             const float *g0, const float *g1) {
    if (count == 0u) return;
    const float a0 = g0[0], a1 = g0[1], a2 = g0[2], a3 = g0[3];
    const float b0 = g1[0], b1 = g1[1];
    uint32_t blocks = count >> 2;
#if BB_FMOD_NEON
    const float32x4_t v0 = {a0, a1, a2, a3};
    const float32x4_t v1 = {b0, b1, a0, a1};
    if (blocks) {
        const float32x4_t v2 = {a2, a3, b0, b1};
        do {
            const float32x4_t o0 = vaddq_f32(vmulq_f32(v0, fmod_load_f32x4(in)),
                                             fmod_load_f32x4(out));
            const float32x4_t o1 = vaddq_f32(vmulq_f32(v1, fmod_load_f32x4(in + 4)),
                                             fmod_load_f32x4(out + 4));
            const float32x4_t o2 = vaddq_f32(vmulq_f32(v2, fmod_load_f32x4(in + 8)),
                                             fmod_load_f32x4(out + 8));
            const float32x4_t o3 = vaddq_f32(vmulq_f32(v0, fmod_load_f32x4(in + 12)),
                                             fmod_load_f32x4(out + 12));
            const float32x4_t o4 = vaddq_f32(vmulq_f32(v1, fmod_load_f32x4(in + 16)),
                                             fmod_load_f32x4(out + 16));
            const float32x4_t o5 = vaddq_f32(vmulq_f32(v2, fmod_load_f32x4(in + 20)),
                                             fmod_load_f32x4(out + 20));
            fmod_store_f32x4(out, o0);
            fmod_store_f32x4(out + 4, o1);
            fmod_store_f32x4(out + 8, o2);
            fmod_store_f32x4(out + 12, o3);
            fmod_store_f32x4(out + 16, o4);
            fmod_store_f32x4(out + 20, o5);
            in += 24;
            out += 24;
        } while (--blocks);
    }
    uint32_t tail = count & 3u;
    if (tail) {
        const float32x2_t v1_lo = {b0, b1};
        do {
            fmod_store_f32x4(out, vaddq_f32(vmulq_f32(v0, fmod_load_f32x4(in)),
                                            fmod_load_f32x4(out)));
            fmod_store_f32x2(out + 4, vadd_f32(vmul_f32(v1_lo, fmod_load_f32x2(in + 4)),
                                               fmod_load_f32x2(out + 4)));
            in += 6;
            out += 6;
        } while (--tail);
    }
#else
    for (uint32_t i = 0; i < count; ++i) {
        out[0] = (a0 * in[0]) + out[0];
        out[1] = (a1 * in[1]) + out[1];
        out[2] = (a2 * in[2]) + out[2];
        out[3] = (a3 * in[3]) + out[3];
        out[4] = (b0 * in[4]) + out[4];
        out[5] = (b1 * in[5]) + out[5];
        in += 6;
        out += 6;
    }
    (void)blocks;
#endif
}

/* 0xdc5870: mono -> 8ch gain-accumulate. */
static void fmod_dc5870_core(const float *in, float *out, uint32_t count,
                             const float *g0, const float *g1) {
    if (count == 0u) return;
#if BB_FMOD_NEON
    const float32x4_t v0 = fmod_load_f32x4(g0);
    const float32x4_t v1 = fmod_load_f32x4(g1);
    uint32_t blocks = count >> 2;
    if (blocks) {
        do {
            const float32x4_t s = fmod_load_f32x4(in);
            const float32x4_t s0 = vdupq_laneq_f32(s, 0);
            const float32x4_t s1 = vdupq_laneq_f32(s, 1);
            const float32x4_t s2 = vdupq_laneq_f32(s, 2);
            const float32x4_t s3 = vdupq_laneq_f32(s, 3);
            const float32x4_t o0 = vaddq_f32(vmulq_f32(v0, s0), fmod_load_f32x4(out));
            const float32x4_t o1 = vaddq_f32(vmulq_f32(v1, s0), fmod_load_f32x4(out + 4));
            const float32x4_t o2 = vaddq_f32(vmulq_f32(v0, s1), fmod_load_f32x4(out + 8));
            const float32x4_t o3 = vaddq_f32(vmulq_f32(v1, s1), fmod_load_f32x4(out + 12));
            const float32x4_t o4 = vaddq_f32(vmulq_f32(v0, s2), fmod_load_f32x4(out + 16));
            const float32x4_t o5 = vaddq_f32(vmulq_f32(v1, s2), fmod_load_f32x4(out + 20));
            const float32x4_t o6 = vaddq_f32(vmulq_f32(v0, s3), fmod_load_f32x4(out + 24));
            const float32x4_t o7 = vaddq_f32(vmulq_f32(v1, s3), fmod_load_f32x4(out + 28));
            fmod_store_f32x4(out, o0);
            fmod_store_f32x4(out + 4, o1);
            fmod_store_f32x4(out + 8, o2);
            fmod_store_f32x4(out + 12, o3);
            fmod_store_f32x4(out + 16, o4);
            fmod_store_f32x4(out + 20, o5);
            fmod_store_f32x4(out + 24, o6);
            fmod_store_f32x4(out + 28, o7);
            in += 4;
            out += 32;
        } while (--blocks);
    }
    uint32_t tail = count & 3u;
    while (tail--) {
        const float32x4_t s = vdupq_n_f32(in[0]);
        fmod_store_f32x4(out, vaddq_f32(vmulq_f32(v0, s), fmod_load_f32x4(out)));
        fmod_store_f32x4(out + 4, vaddq_f32(vmulq_f32(v1, s), fmod_load_f32x4(out + 4)));
        in += 1;
        out += 8;
    }
#else
    const float a0 = g0[0], a1 = g0[1], a2 = g0[2], a3 = g0[3];
    const float b0 = g1[0], b1 = g1[1], b2 = g1[2], b3 = g1[3];
    for (uint32_t i = 0; i < count; ++i) {
        const float s = in[i];
        out[0] = (a0 * s) + out[0];
        out[1] = (a1 * s) + out[1];
        out[2] = (a2 * s) + out[2];
        out[3] = (a3 * s) + out[3];
        out[4] = (b0 * s) + out[4];
        out[5] = (b1 * s) + out[5];
        out[6] = (b2 * s) + out[6];
        out[7] = (b3 * s) + out[7];
        out += 8;
    }
#endif
}

/* 0xdc5990: stereo -> 8ch mix-matrix gain-accumulate.
 * Matches exact vaddps order: (ch1_gain * in1) + ((ch0_gain * in0) + out). */
static void fmod_dc5990_core(const float *in, float *out, uint32_t count,
                             const float *g00, const float *g01,
                             const float *g10, const float *g11) {
    if (count == 0u) return;
#if BB_FMOD_NEON
    const float32x4_t c0_lo = fmod_load_f32x4(g00);
    const float32x4_t c0_hi = fmod_load_f32x4(g10);
    const float32x4_t c1_lo = fmod_load_f32x4(g01);
    const float32x4_t c1_hi = fmod_load_f32x4(g11);
    do {
        const float32x4_t s0 = vdupq_n_f32(in[0]);
        const float32x4_t s1 = vdupq_n_f32(in[1]);
        const float32x4_t p0_lo = vmulq_f32(c0_lo, s0);
        const float32x4_t p0_hi = vmulq_f32(c0_hi, s0);
        const float32x4_t p1_lo = vmulq_f32(c1_lo, s1);
        const float32x4_t p1_hi = vmulq_f32(c1_hi, s1);
        const float32x4_t o0 = vaddq_f32(p1_lo, vaddq_f32(p0_lo, fmod_load_f32x4(out)));
        const float32x4_t o1 = vaddq_f32(p1_hi, vaddq_f32(p0_hi, fmod_load_f32x4(out + 4)));
        fmod_store_f32x4(out, o0);
        fmod_store_f32x4(out + 4, o1);
        in += 2;
        out += 8;
    } while (--count);
#else
    const float a0[8] = {g00[0], g00[1], g00[2], g00[3], g10[0], g10[1], g10[2], g10[3]};
    const float a1[8] = {g01[0], g01[1], g01[2], g01[3], g11[0], g11[1], g11[2], g11[3]};
    for (uint32_t i = 0; i < count; ++i) {
        const float s0 = in[0], s1 = in[1];
        for (int c = 0; c < 8; ++c) {
            out[c] = (a1[c] * s1) + ((a0[c] * s0) + out[c]);
        }
        in += 2;
        out += 8;
    }
#endif
}

/* 0xdc5af0: 8ch -> 8ch diagonal gain-accumulate. */
static void fmod_dc5af0_core(const float *in, float *out, uint32_t count,
                             const float *g0, const float *g1) {
    if (count == 0u) return;
#if BB_FMOD_NEON
    const float32x4_t v0 = fmod_load_f32x4(g0);
    const float32x4_t v1 = fmod_load_f32x4(g1);
    do {
        const float32x4_t o0 = vaddq_f32(vmulq_f32(v0, fmod_load_f32x4(in)),
                                         fmod_load_f32x4(out));
        const float32x4_t o1 = vaddq_f32(vmulq_f32(v1, fmod_load_f32x4(in + 4)),
                                         fmod_load_f32x4(out + 4));
        fmod_store_f32x4(out, o0);
        fmod_store_f32x4(out + 4, o1);
        in += 8;
        out += 8;
    } while (--count);
#else
    const float a0 = g0[0], a1 = g0[1], a2 = g0[2], a3 = g0[3];
    const float b0 = g1[0], b1 = g1[1], b2 = g1[2], b3 = g1[3];
    do {
        out[0] = (a0 * in[0]) + out[0];
        out[1] = (a1 * in[1]) + out[1];
        out[2] = (a2 * in[2]) + out[2];
        out[3] = (a3 * in[3]) + out[3];
        out[4] = (b0 * in[4]) + out[4];
        out[5] = (b1 * in[5]) + out[5];
        out[6] = (b2 * in[6]) + out[6];
        out[7] = (b3 * in[7]) + out[7];
        in += 8;
        out += 8;
    } while (--count);
#endif
}

/* ============================================================================
 * 0xd84120: MixMatrix linear gain ramp
 * ============================================================================ */

static int32_t fmod_mix_ramp_core(void *self_ptr, float *out, const float *in,
                                  int32_t out_ch, int32_t in_ch, uint32_t ramp_frames) {
    uint8_t *const s = (uint8_t *)self_ptr;
    const uint32_t out_stride = (uint32_t)out_ch;
    const int64_t in_stride = (int64_t)in_ch;
    const uint32_t in_cnt = (uint32_t)in_ch;

    for (uint32_t f = 0; f < ramp_frames; ++f) {
        if (out_ch > 0) {
            const float *const in_frame = in + (int64_t)f * in_stride;
            float *out_p = out;
            for (int32_t oc = 0; oc < out_ch; ++oc) {
                const float out_val = out_p[0];
                float acc = 0.0f;
                if (in_ch > 0) {
                    float *const cur = (float *)(uintptr_t)fmod_load_u64(s + 0x90 + (size_t)oc * 8u);
                    const float *const delta =
                        (const float *)(uintptr_t)fmod_load_u64(s + 0xd0 + (size_t)oc * 8u);
                    uint32_t k = 0;
                    const uint32_t vec_end = in_cnt & ~15u;
                    if (vec_end) {
                        const uintptr_t cur_lo = (uintptr_t)cur;
                        const uintptr_t cur_hi = (uintptr_t)(cur + (in_cnt - 1u));
                        const uintptr_t d_lo = (uintptr_t)delta;
                        const uintptr_t d_hi = (uintptr_t)(delta + (in_cnt - 1u));
                        const uintptr_t i_lo = (uintptr_t)in_frame;
                        const uintptr_t i_hi = (uintptr_t)(in_frame + (in_cnt - 1u));
                        const int overlap_d = (d_lo <= cur_hi) && (cur_lo <= d_hi);
                        const int overlap_i = (i_lo <= cur_hi) && (cur_lo <= i_hi);
                        if (!overlap_d && !overlap_i) {
                            float s1[8] = {0};
                            float s2[8] = {0};
#if BB_FMOD_NEON
                            float32x4_t s1_lo = vdupq_n_f32(0.0f), s1_hi = vdupq_n_f32(0.0f);
                            float32x4_t s2_lo = vdupq_n_f32(0.0f), s2_hi = vdupq_n_f32(0.0f);
                            for (; k < vec_end; k += 16u) {
                                const float32x4_t i0 = fmod_load_f32x4(in_frame + k);
                                const float32x4_t i1 = fmod_load_f32x4(in_frame + k + 4);
                                const float32x4_t i2 = fmod_load_f32x4(in_frame + k + 8);
                                const float32x4_t i3 = fmod_load_f32x4(in_frame + k + 12);
                                const float32x4_t c0 = fmod_load_f32x4(cur + k);
                                const float32x4_t c1 = fmod_load_f32x4(cur + k + 4);
                                const float32x4_t c2 = fmod_load_f32x4(cur + k + 8);
                                const float32x4_t c3 = fmod_load_f32x4(cur + k + 12);
                                s1_lo = vaddq_f32(s1_lo, vmulq_f32(i0, c0));
                                s1_hi = vaddq_f32(s1_hi, vmulq_f32(i1, c1));
                                s2_lo = vaddq_f32(s2_lo, vmulq_f32(i2, c2));
                                s2_hi = vaddq_f32(s2_hi, vmulq_f32(i3, c3));
                                fmod_store_f32x4(cur + k, vaddq_f32(c0, fmod_load_f32x4(delta + k)));
                                fmod_store_f32x4(cur + k + 4,
                                                 vaddq_f32(c1, fmod_load_f32x4(delta + k + 4)));
                                fmod_store_f32x4(cur + k + 8,
                                                 vaddq_f32(c2, fmod_load_f32x4(delta + k + 8)));
                                fmod_store_f32x4(cur + k + 12,
                                                 vaddq_f32(c3, fmod_load_f32x4(delta + k + 12)));
                            }
                            fmod_store_f32x4(s1, s1_lo);
                            fmod_store_f32x4(s1 + 4, s1_hi);
                            fmod_store_f32x4(s2, s2_lo);
                            fmod_store_f32x4(s2 + 4, s2_hi);
#else
                            for (; k < vec_end; k += 16u) {
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    const float c = cur[k + j];
                                    s1[j] = s1[j] + (in_frame[k + j] * c);
                                    cur[k + j] = c + delta[k + j];
                                }
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    const float c = cur[k + 8u + j];
                                    s2[j] = s2[j] + (in_frame[k + 8u + j] * c);
                                    cur[k + 8u + j] = c + delta[k + 8u + j];
                                }
                            }
#endif
                            /* Exact AVX reduction: vaddps(s2,s1), fold hi->lo, shuf+add, vhaddps. */
                            float lo4[4];
                            for (int j = 0; j < 4; ++j) {
                                const float v_lo = s2[j] + s1[j];
                                const float v_hi = s2[j + 4] + s1[j + 4];
                                lo4[j] = v_lo + v_hi;
                            }
                            acc = (lo4[0] + lo4[2]) + (lo4[1] + lo4[3]);
                        }
                    }
                    for (; k < in_cnt; ++k) {
                        const float c = cur[k];
                        acc = acc + (c * in_frame[k]);
                        cur[k] = c + delta[k];
                    }
                }
                out_p[0] = out_val + acc;
                out_p += 1;
            }
            out += out_stride;
        }
    }

    const uint16_t rem = (uint16_t)(fmod_load_u16(s + 0x120) - (uint16_t)ramp_frames);
    fmod_store_u16(s + 0x120, rem);
    if (rem == 0u) {
        const int32_t nout = (int32_t)fmod_load_i16(s + 0x48);
        const int32_t nin = (int32_t)fmod_load_i16(s + 0x4a);
        const float overall = fmod_load_f32(s + 0x124);
        for (int32_t oc = 0; oc < nout; ++oc) {
            if (nin > 0) {
                const float *const tgt =
                    (const float *)(uintptr_t)fmod_load_u64(s + 0x50 + (size_t)oc * 8u);
                float *const cur = (float *)(uintptr_t)fmod_load_u64(s + 0x90 + (size_t)oc * 8u);
                for (int32_t ic = 0; ic < nin; ++ic) {
                    cur[ic] = tgt[ic] * overall;
                }
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 0xd82910: MixMatrix processor
 * ============================================================================ */

static int fmod_mix_is_identity(const uint8_t *s, float overall, int dim) {
    if (fmod_load_u16(s + 0x120) != 0u) return 0;
    if (!fmod_vucomiss_eq(overall, 1.0f)) return 0;
    for (int r = 0; r < dim; ++r) {
        const float *const row = (const float *)(uintptr_t)fmod_load_u64(s + 0x50 + (size_t)r * 8u);
        for (int c = 0; c < dim; ++c) {
            const float expected = (r == c) ? 1.0f : 0.0f;
            if (!fmod_vucomiss_eq(row[c], expected)) return 0;
        }
    }
    return 1;
}

static int32_t fmod_mix_matrix_core(void *self_ptr, float *out, const float *in,
                                    int32_t out_ch, int32_t in_ch, uint32_t length) {
    float mat[8][16];
    memset(mat, 0, sizeof(mat));
    if (!in) return 0;

    uint8_t *const s = (uint8_t *)self_ptr;
    const uint32_t rem = (uint32_t)(int32_t)fmod_load_i16(s + 0x120);
    if (rem != 0u) {
        const uint32_t n = (rem > length) ? length : rem;
        fmod_mix_ramp_core(self_ptr, out, in, out_ch, in_ch, n);
        length -= n;
        out += (uint32_t)((int32_t)n * out_ch);
        in += (uint32_t)((int32_t)n * in_ch);
    }
    if (length == 0u) return 0;

    const float overall = fmod_load_f32(s + 0x124);
    if (!fmod_abs_ge_eps(overall)) return 0;

    const int32_t nout_i = (int32_t)fmod_load_i16(s + 0x48);
    const int32_t nin = (int32_t)fmod_load_i16(s + 0x4a);
    if (nout_i < 0 || nout_i > 8 || nin > 16) return 0;
    const uint32_t nout = (uint32_t)nout_i;
    if (nout != 0u && nin > 0) {
        for (uint32_t r = 0; r < nout; ++r) {
            const float *const src =
                (const float *)(uintptr_t)fmod_load_u64(s + 0x90 + (size_t)r * 8u);
            if (!src) continue;
            memcpy(mat[r], src, (size_t)nin * sizeof(float));
        }
    }

    if (out_ch == 8 && in_ch == 8) {
        if (fmod_mix_is_identity(s, overall, 8)) {
            const float g0[4] = {mat[0][0], mat[1][1], mat[2][2], mat[3][3]};
            const float g1[4] = {mat[4][4], mat[5][5], mat[6][6], mat[7][7]};
            fmod_dc5af0_core(in, out, length, g0, g1);
            return 0;
        }
        for (uint32_t f = 0; f < length; ++f) {
            for (int r = 0; r < 8; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    acc = acc + (in[c] * mat[r][c]);
                }
                out[r] = out[r] + acc;
            }
            in += 8;
            out += 8;
        }
        return 0;
    }

    if (out_ch == 8 && in_ch == 2) {
        const int non_front =
            fmod_abs_ge_eps(mat[0][1]) || fmod_abs_ge_eps(mat[1][0]) ||
            fmod_abs_ge_eps(mat[2][0]) || fmod_abs_ge_eps(mat[2][1]) ||
            fmod_abs_ge_eps(mat[3][0]) || fmod_abs_ge_eps(mat[3][1]) ||
            fmod_abs_ge_eps(mat[4][0]) || fmod_abs_ge_eps(mat[4][1]) ||
            fmod_abs_ge_eps(mat[5][0]) || fmod_abs_ge_eps(mat[5][1]) ||
            fmod_abs_ge_eps(mat[6][0]) || fmod_abs_ge_eps(mat[6][1]) ||
            fmod_abs_ge_eps(mat[7][0]) || fmod_abs_ge_eps(mat[7][1]);
        if (non_front) {
            const float g00[4] = {mat[0][0], mat[1][0], mat[2][0], mat[3][0]};
            const float g01[4] = {mat[0][1], mat[1][1], mat[2][1], mat[3][1]};
            const float g10[4] = {mat[4][0], mat[5][0], mat[6][0], mat[7][0]};
            const float g11[4] = {mat[4][1], mat[5][1], mat[6][1], mat[7][1]};
            fmod_dc5990_core(in, out, length, g00, g01, g10, g11);
        } else {
            const float m00 = mat[0][0], m11 = mat[1][1];
            for (uint32_t f = 0; f < length; ++f) {
                out[0] = (m00 * in[0]) + out[0];
                out[1] = (m11 * in[1]) + out[1];
                in += 2;
                out += 8;
            }
        }
        return 0;
    }

    if (out_ch == 8 && in_ch == 1) {
        const float g0[4] = {mat[0][0], mat[1][0], mat[2][0], mat[3][0]};
        const float g1[4] = {mat[4][0], mat[5][0], mat[6][0], mat[7][0]};
        fmod_dc5870_core(in, out, length, g0, g1);
        return 0;
    }

    if (out_ch == 6 && in_ch == 1) {
        const float g0[4] = {mat[0][0], mat[1][0], mat[2][0], mat[3][0]};
        const float g1[4] = {mat[4][0], mat[5][0], mat[0][0], mat[1][0]};
        while (((uintptr_t)out & 15u) != 0u && length > 0u) {
            const float x = in[0];
            out[0] = (g0[0] * x) + out[0];
            out[1] = (g0[1] * x) + out[1];
            out[2] = (g0[2] * x) + out[2];
            out[3] = (g0[3] * x) + out[3];
            out[4] = (g1[0] * x) + out[4];
            out[5] = (g1[1] * x) + out[5];
            in += 1;
            out += 6;
            length -= 1u;
        }
        fmod_dc5610_core(in, out, length, g0, g1);
        return 0;
    }

    if (out_ch == 6 && in_ch == 2) {
        const int non_front =
            fmod_abs_ge_eps(mat[0][1]) || fmod_abs_ge_eps(mat[1][0]) ||
            fmod_abs_ge_eps(mat[2][0]) || fmod_abs_ge_eps(mat[2][1]) ||
            fmod_abs_ge_eps(mat[3][0]) || fmod_abs_ge_eps(mat[3][1]) ||
            fmod_abs_ge_eps(mat[4][0]) || fmod_abs_ge_eps(mat[4][1]) ||
            fmod_abs_ge_eps(mat[5][0]) || fmod_abs_ge_eps(mat[5][1]);
        if (non_front) {
            const float c0[4] = {mat[0][0], mat[1][0], mat[2][0], mat[3][0]};
            const float c1[4] = {mat[0][1], mat[1][1], mat[2][1], mat[3][1]};
            const float m40 = mat[4][0], m41 = mat[4][1];
            const float m50 = mat[5][0], m51 = mat[5][1];
#if BB_FMOD_NEON
            const float32x4_t vc0 = fmod_load_f32x4(c0);
            const float32x4_t vc1 = fmod_load_f32x4(c1);
            for (uint32_t f = 0; f < length; ++f) {
                const float x0 = in[0], x1 = in[1];
                const float32x4_t t0 = vaddq_f32(vmulq_f32(vc0, vdupq_n_f32(x0)),
                                                 fmod_load_f32x4(out));
                fmod_store_f32x4(out, vaddq_f32(t0, vmulq_f32(vc1, vdupq_n_f32(x1))));
                out[4] = ((m40 * x0) + out[4]) + (m41 * x1);
                out[5] = ((m50 * x0) + out[5]) + (m51 * x1);
                in += 2;
                out += 6;
            }
#else
            for (uint32_t f = 0; f < length; ++f) {
                const float x0 = in[0], x1 = in[1];
                out[0] = ((c0[0] * x0) + out[0]) + (c1[0] * x1);
                out[1] = ((c0[1] * x0) + out[1]) + (c1[1] * x1);
                out[2] = ((c0[2] * x0) + out[2]) + (c1[2] * x1);
                out[3] = ((c0[3] * x0) + out[3]) + (c1[3] * x1);
                out[4] = ((m40 * x0) + out[4]) + (m41 * x1);
                out[5] = ((m50 * x0) + out[5]) + (m51 * x1);
                in += 2;
                out += 6;
            }
#endif
        } else {
            const float m00 = mat[0][0], m11 = mat[1][1];
            for (uint32_t f = 0; f < length; ++f) {
                out[0] = (m00 * in[0]) + out[0];
                out[1] = (m11 * in[1]) + out[1];
                in += 2;
                out += 6;
            }
        }
        return 0;
    }

    if (out_ch == 6 && in_ch == 6) {
        if (fmod_mix_is_identity(s, overall, 6)) {
            const float g0[4] = {mat[0][0], mat[1][1], mat[2][2], mat[3][3]};
            const float g1[4] = {mat[4][4], mat[5][5], mat[0][0], mat[1][1]};
            while (((uintptr_t)out & 15u) != 0u && length > 0u) {
                out[0] = (g0[0] * in[0]) + out[0];
                out[1] = (g0[1] * in[1]) + out[1];
                out[2] = (g0[2] * in[2]) + out[2];
                out[3] = (g0[3] * in[3]) + out[3];
                out[4] = (g1[0] * in[4]) + out[4];
                out[5] = (g1[1] * in[5]) + out[5];
                in += 6;
                out += 6;
                length -= 1u;
            }
            fmod_dc5750_core(in, out, length, g0, g1);
            return 0;
        }
        for (uint32_t f = 0; f < length; ++f) {
            const float x0 = in[0], x1 = in[1], x2 = in[2];
            const float x3 = in[3], x4 = in[4], x5 = in[5];
            for (int r = 0; r < 6; ++r) {
                float acc = (x0 * mat[r][0]) + (x1 * mat[r][1]);
                acc = acc + (x2 * mat[r][2]);
                acc = acc + (x3 * mat[r][3]);
                acc = acc + (x4 * mat[r][4]);
                acc = acc + (x5 * mat[r][5]);
                out[r] = acc + out[r];
            }
            in += 6;
            out += 6;
        }
        return 0;
    }

    if (out_ch == 2 && in_ch == 2) {
        const float m00 = mat[0][0], m01 = mat[0][1];
        const float m10 = mat[1][0], m11 = mat[1][1];
        if (!fmod_abs_ge_eps(m01) && !fmod_abs_ge_eps(m10)) {
            while (((uintptr_t)out & 15u) != 0u && length > 0u) {
                out[0] = (m00 * in[0]) + out[0];
                out[1] = (m11 * in[1]) + out[1];
                in += 2;
                out += 2;
                length -= 1u;
            }
            fmod_dc5560_core(in, out, length, m00, m11);
        } else {
#if BB_FMOD_NEON
            const float32x4_t g0 = {m00, m10, m00, m10};
            const float32x4_t g1 = {m01, m11, m01, m11};
            uint32_t blocks = length >> 2;
            while (blocks--) {
                const float32x4_t a = fmod_load_f32x4(in);
                const float32x4_t b = fmod_load_f32x4(in + 4);
                const float32x4_t a0 = __builtin_shufflevector(a, a, 0, 0, 2, 2);
                const float32x4_t a1 = __builtin_shufflevector(a, a, 1, 1, 3, 3);
                const float32x4_t b0 = __builtin_shufflevector(b, b, 0, 0, 2, 2);
                const float32x4_t b1 = __builtin_shufflevector(b, b, 1, 1, 3, 3);
                const float32x4_t o0 = vaddq_f32(vaddq_f32(vmulq_f32(g0, a0), fmod_load_f32x4(out)),
                                                 vmulq_f32(g1, a1));
                const float32x4_t o1 = vaddq_f32(vaddq_f32(vmulq_f32(g0, b0),
                                                           fmod_load_f32x4(out + 4)),
                                                 vmulq_f32(g1, b1));
                fmod_store_f32x4(out, o0);
                fmod_store_f32x4(out + 4, o1);
                in += 8;
                out += 8;
            }
            uint32_t tail = length & 3u;
            while (tail--) {
                const float x0 = in[0], x1 = in[1];
                out[0] = ((m00 * x0) + out[0]) + (m01 * x1);
                out[1] = ((m10 * x0) + out[1]) + (m11 * x1);
                in += 2;
                out += 2;
            }
#else
            for (uint32_t f = 0; f < length; ++f) {
                const float x0 = in[0], x1 = in[1];
                out[0] = ((m00 * x0) + out[0]) + (m01 * x1);
                out[1] = ((m10 * x0) + out[1]) + (m11 * x1);
                in += 2;
                out += 2;
            }
#endif
        }
        return 0;
    }

    if (out_ch == 2 && in_ch == 1) {
        const float m00 = mat[0][0], m10 = mat[1][0];
        while ((((uintptr_t)out & 15u) != 0u || ((uintptr_t)in & 15u) != 0u) && length > 0u) {
            const float x = in[0];
            out[0] = (m00 * x) + out[0];
            out[1] = (m10 * x) + out[1];
            in += 1;
            out += 2;
            length -= 1u;
        }
        fmod_dc54a0_core(in, out, length, m00, m10);
        return 0;
    }

    if (out_ch == 2 && in_ch != 1 && in_ch != 2) {
        /* Matches d830bd..d830c3 falling through to generic path for non-1/2 in_ch. */
    }

    /* Generic matrix multiply (d83762..d83975). */
    const uint32_t out_stride = (uint32_t)out_ch;
    const int64_t in_stride = (int64_t)in_ch;
    const uint32_t in_cnt = (uint32_t)in_ch;
    for (uint32_t f = 0; f < length; ++f) {
        if (out_ch > 0) {
            const float *const in_frame = in + (int64_t)f * in_stride;
            for (int32_t oc = 0; oc < out_ch; ++oc) {
                const float out_val = out[oc];
                float acc = 0.0f;
                if (in_ch > 0) {
                    const uint32_t vec_end = (in_cnt / 24u) * 24u;
                    uint32_t k = 0;
                    if (vec_end) {
                        float s1[8] = {0}, s2[8] = {0}, s3[8] = {0};
                        for (; k < vec_end; k += 24u) {
                            for (uint32_t j = 0; j < 8u; ++j) {
                                s1[j] = s1[j] + (in_frame[k + j] * mat[oc][k + j]);
                                s2[j] = s2[j] + (in_frame[k + 8u + j] * mat[oc][k + 8u + j]);
                                s3[j] = s3[j] + (in_frame[k + 16u + j] * mat[oc][k + 16u + j]);
                            }
                        }
                        float lo4[4];
                        for (int j = 0; j < 4; ++j) {
                            const float v_lo = s3[j] + (s2[j] + s1[j]);
                            const float v_hi = s3[j + 4] + (s2[j + 4] + s1[j + 4]);
                            lo4[j] = v_lo + v_hi;
                        }
                        acc = (lo4[0] + lo4[2]) + (lo4[1] + lo4[3]);
                    }
                    for (; k < in_cnt; ++k) {
                        acc = acc + (in_frame[k] * mat[oc][k]);
                    }
                }
                out[oc] = out_val + acc;
            }
            out += out_stride;
        }
    }
    return 0;
}

/* ============================================================================
 * 0xd921e0: 2-pole cascaded one-pole lowpass filter
 * ============================================================================ */

static int32_t fmod_lowpass_core(void *self_ptr, const float *in, float *out,
                                 uint32_t length, int32_t channels) {
    if (!in) return 0;
    uint8_t *const s = (uint8_t *)self_ptr;

    const float last_cutoff = fmod_load_f32(s + 0x1d8);
    const float cutoff = fmod_load_f32(s + 0x1dc);
    float coeff;
    if (fmod_ordered_neq(last_cutoff, cutoff)) {
        fmod_store_f32(s + 0x1d8, cutoff);
        if (cutoff >= FMOD_LPF_MAX_CUTOFF) {
            coeff = 1.0f;
            fmod_store_f32(s + 0x260, coeff);
            const size_t bytes = (size_t)((int64_t)channels * (int64_t)length) * sizeof(float);
            memmove(out, in, bytes);
            return 0;
        }
        const uint8_t *const sys = (const uint8_t *)(uintptr_t)fmod_load_u64(s + 0x28);
        const float fsr = (float)fmod_load_i32(sys + 0x7c8);
        const float fc_thresh = fsr * FMOD_LPF_INV_2PI;
        if (fc_thresh >= cutoff) {
            const float w1 = 1.0f / fsr;
            const float w2 = FMOD_LPF_INV_PI / cutoff;
            coeff = w1 / (w1 + w2);
        } else {
            const float num = cutoff - fc_thresh;
            const float den = (fsr * FMOD_LPF_NEG_3PI) + FMOD_LPF_BIAS_HZ;
            coeff = (num / den) + FMOD_LPF_TWO_THIRDS;
        }
        fmod_store_f32(s + 0x260, coeff);
    } else {
        coeff = fmod_load_f32(s + 0x260);
    }

    const uint16_t mask = fmod_load_u16(s + 0x48);
    const uint32_t ch_mask = (1u << ((uint32_t)channels & 31u)) - 1u;
    if (fmod_vucomiss_eq(coeff, 1.0f) || (mask & ch_mask) == 0u) {
        const size_t bytes = (size_t)((int64_t)channels * (int64_t)length) * sizeof(float);
        memmove(out, in, bytes);
        return 0;
    }
    if (fmod_vucomiss_eq(coeff, 0.0f)) {
        const size_t bytes = (size_t)((int64_t)channels * (int64_t)length) * sizeof(float);
        memset(out, 0, bytes);
        for (int32_t ch = 0; ch < channels; ++ch) {
            fmod_store_u64(s + 0x1e0 + (size_t)ch * 8u, 0u);
        }
        return 0;
    }

    uint32_t *const dp = g_denorm_bias_ptr;

    if (channels == 1 && (mask & 1u) != 0u) {
        float z1 = fmod_load_f32(s + 0x1e0);
        float z2 = fmod_load_f32(s + 0x1e4);
        for (uint32_t f = 0; f < length; ++f) {
            const float dc = fmod_bits_f32(fmod_load_u32((const uint8_t *)dp));
            const float x = in[f] + dc;
            z1 = z1 + (coeff * (x - z1));
            z2 = z2 + (coeff * (z1 - z2));
            out[f] = z2;
            fmod_store_u32((uint8_t *)dp, fmod_load_u32((const uint8_t *)dp) ^ 0x80000000u);
        }
        fmod_store_f32(s + 0x1e0, z1);
        fmod_store_f32(s + 0x1e4, z2);
        return 0;
    }

    if (channels == 8 && (mask & 0xffu) == 0xffu) {
#if BB_FMOD_NEON
        float32x4_t z1_lo = {fmod_load_f32(s + 0x1e0), fmod_load_f32(s + 0x1e8),
                             fmod_load_f32(s + 0x1f0), fmod_load_f32(s + 0x1f8)};
        float32x4_t z2_lo = {fmod_load_f32(s + 0x1e4), fmod_load_f32(s + 0x1ec),
                             fmod_load_f32(s + 0x1f4), fmod_load_f32(s + 0x1fc)};
        float32x4_t z1_hi = {fmod_load_f32(s + 0x200), fmod_load_f32(s + 0x208),
                             fmod_load_f32(s + 0x210), fmod_load_f32(s + 0x218)};
        float32x4_t z2_hi = {fmod_load_f32(s + 0x204), fmod_load_f32(s + 0x20c),
                             fmod_load_f32(s + 0x214), fmod_load_f32(s + 0x21c)};
        const float32x4_t cv = vdupq_n_f32(coeff);
        for (uint32_t f = 0; f < length; ++f) {
            const uint32_t du = fmod_load_u32((const uint8_t *)dp);
            const float32x4_t dv = vdupq_n_f32(fmod_bits_f32(du));
            const float32x4_t x_lo = vaddq_f32(fmod_load_f32x4(in), dv);
            const float32x4_t x_hi = vaddq_f32(fmod_load_f32x4(in + 4), dv);
            z1_lo = vaddq_f32(z1_lo, vmulq_f32(cv, vsubq_f32(x_lo, z1_lo)));
            z1_hi = vaddq_f32(z1_hi, vmulq_f32(cv, vsubq_f32(x_hi, z1_hi)));
            z2_lo = vaddq_f32(z2_lo, vmulq_f32(cv, vsubq_f32(z1_lo, z2_lo)));
            z2_hi = vaddq_f32(z2_hi, vmulq_f32(cv, vsubq_f32(z1_hi, z2_hi)));
            fmod_store_f32x4(out, z2_lo);
            fmod_store_f32x4(out + 4, z2_hi);
            fmod_store_u32((uint8_t *)dp, du ^ 0x80000000u);
            in += 8;
            out += 8;
        }
        float tmp1_lo[4], tmp2_lo[4], tmp1_hi[4], tmp2_hi[4];
        fmod_store_f32x4(tmp1_lo, z1_lo);
        fmod_store_f32x4(tmp2_lo, z2_lo);
        fmod_store_f32x4(tmp1_hi, z1_hi);
        fmod_store_f32x4(tmp2_hi, z2_hi);
        for (int c = 0; c < 4; ++c) {
            fmod_store_f32(s + 0x1e0 + (size_t)c * 8u, tmp1_lo[c]);
            fmod_store_f32(s + 0x1e4 + (size_t)c * 8u, tmp2_lo[c]);
            fmod_store_f32(s + 0x200 + (size_t)c * 8u, tmp1_hi[c]);
            fmod_store_f32(s + 0x204 + (size_t)c * 8u, tmp2_hi[c]);
        }
#else
        float z1[8], z2[8];
        for (int c = 0; c < 8; ++c) {
            z1[c] = fmod_load_f32(s + 0x1e0 + (size_t)c * 8u);
            z2[c] = fmod_load_f32(s + 0x1e4 + (size_t)c * 8u);
        }
        for (uint32_t f = 0; f < length; ++f) {
            const uint32_t du = fmod_load_u32((const uint8_t *)dp);
            const float dc = fmod_bits_f32(du);
            for (int c = 0; c < 8; ++c) {
                const float x = in[c] + dc;
                z1[c] = z1[c] + (coeff * (x - z1[c]));
            }
            for (int c = 0; c < 8; ++c) {
                z2[c] = z2[c] + (coeff * (z1[c] - z2[c]));
                out[c] = z2[c];
            }
            fmod_store_u32((uint8_t *)dp, du ^ 0x80000000u);
            in += 8;
            out += 8;
        }
        for (int c = 0; c < 8; ++c) {
            fmod_store_f32(s + 0x1e0 + (size_t)c * 8u, z1[c]);
            fmod_store_f32(s + 0x1e4 + (size_t)c * 8u, z2[c]);
        }
#endif
        return 0;
    }

    if (channels == 6 && (mask & 0x3fu) == 0x3fu) {
#if BB_FMOD_NEON
        float32x4_t z1_lo = {fmod_load_f32(s + 0x1e0), fmod_load_f32(s + 0x1e8),
                             fmod_load_f32(s + 0x1f0), fmod_load_f32(s + 0x1f8)};
        float32x4_t z2_lo = {fmod_load_f32(s + 0x1e4), fmod_load_f32(s + 0x1ec),
                             fmod_load_f32(s + 0x1f4), fmod_load_f32(s + 0x1fc)};
        float32x2_t z1_hi = {fmod_load_f32(s + 0x200), fmod_load_f32(s + 0x208)};
        float32x2_t z2_hi = {fmod_load_f32(s + 0x204), fmod_load_f32(s + 0x20c)};
        const float32x4_t cv4 = vdupq_n_f32(coeff);
        const float32x2_t cv2 = vdup_n_f32(coeff);
        for (uint32_t f = 0; f < length; ++f) {
            const uint32_t du = fmod_load_u32((const uint8_t *)dp);
            const float dc = fmod_bits_f32(du);
            const float32x4_t dv4 = vdupq_n_f32(dc);
            const float32x2_t dv2 = vdup_n_f32(dc);
            const float32x4_t x_lo = vaddq_f32(fmod_load_f32x4(in), dv4);
            const float32x2_t x_hi = vadd_f32(fmod_load_f32x2(in + 4), dv2);
            z1_lo = vaddq_f32(z1_lo, vmulq_f32(cv4, vsubq_f32(x_lo, z1_lo)));
            z1_hi = vadd_f32(z1_hi, vmul_f32(cv2, vsub_f32(x_hi, z1_hi)));
            z2_lo = vaddq_f32(z2_lo, vmulq_f32(cv4, vsubq_f32(z1_lo, z2_lo)));
            z2_hi = vadd_f32(z2_hi, vmul_f32(cv2, vsub_f32(z1_hi, z2_hi)));
            fmod_store_f32x4(out, z2_lo);
            fmod_store_f32x2(out + 4, z2_hi);
            fmod_store_u32((uint8_t *)dp, du ^ 0x80000000u);
            in += 6;
            out += 6;
        }
        float tmp1_lo[4], tmp2_lo[4], tmp1_hi[2], tmp2_hi[2];
        fmod_store_f32x4(tmp1_lo, z1_lo);
        fmod_store_f32x4(tmp2_lo, z2_lo);
        fmod_store_f32x2(tmp1_hi, z1_hi);
        fmod_store_f32x2(tmp2_hi, z2_hi);
        for (int c = 0; c < 4; ++c) {
            fmod_store_f32(s + 0x1e0 + (size_t)c * 8u, tmp1_lo[c]);
            fmod_store_f32(s + 0x1e4 + (size_t)c * 8u, tmp2_lo[c]);
        }
        for (int c = 0; c < 2; ++c) {
            fmod_store_f32(s + 0x200 + (size_t)c * 8u, tmp1_hi[c]);
            fmod_store_f32(s + 0x204 + (size_t)c * 8u, tmp2_hi[c]);
        }
#else
        float z1[6], z2[6];
        for (int c = 0; c < 6; ++c) {
            z1[c] = fmod_load_f32(s + 0x1e0 + (size_t)c * 8u);
            z2[c] = fmod_load_f32(s + 0x1e4 + (size_t)c * 8u);
        }
        for (uint32_t f = 0; f < length; ++f) {
            const uint32_t du = fmod_load_u32((const uint8_t *)dp);
            const float dc = fmod_bits_f32(du);
            for (int c = 0; c < 6; ++c) {
                const float x = in[c] + dc;
                z1[c] = z1[c] + (coeff * (x - z1[c]));
            }
            for (int c = 0; c < 6; ++c) {
                z2[c] = z2[c] + (coeff * (z1[c] - z2[c]));
                out[c] = z2[c];
            }
            fmod_store_u32((uint8_t *)dp, du ^ 0x80000000u);
            in += 6;
            out += 6;
        }
        for (int c = 0; c < 6; ++c) {
            fmod_store_f32(s + 0x1e0 + (size_t)c * 8u, z1[c]);
            fmod_store_f32(s + 0x1e4 + (size_t)c * 8u, z2[c]);
        }
#endif
        return 0;
    }

    if (channels == 2 && (mask & 3u) == 3u) {
        float z1_0 = fmod_load_f32(s + 0x1e0), z2_0 = fmod_load_f32(s + 0x1e4);
        float z1_1 = fmod_load_f32(s + 0x1e8), z2_1 = fmod_load_f32(s + 0x1ec);
        for (uint32_t f = 0; f < length; ++f) {
            const uint32_t du = fmod_load_u32((const uint8_t *)dp);
            const float dc = fmod_bits_f32(du);
            const float x0 = in[0] + dc;
            const float x1 = in[1] + dc;
            z1_0 = z1_0 + (coeff * (x0 - z1_0));
            z1_1 = z1_1 + (coeff * (x1 - z1_1));
            z2_0 = z2_0 + (coeff * (z1_0 - z2_0));
            z2_1 = z2_1 + (coeff * (z1_1 - z2_1));
            out[0] = z2_0;
            out[1] = z2_1;
            fmod_store_u32((uint8_t *)dp, du ^ 0x80000000u);
            in += 2;
            out += 2;
        }
        fmod_store_f32(s + 0x1e0, z1_0);
        fmod_store_f32(s + 0x1e4, z2_0);
        fmod_store_f32(s + 0x1e8, z1_1);
        fmod_store_f32(s + 0x1ec, z2_1);
        return 0;
    }

    if (channels <= 0) return 0;

    /* Generic per-channel path (d92a97..d92cde). */
    const int64_t ch_stride = (int64_t)channels;
    for (int32_t ch = 0; ch < channels; ++ch) {
        if (((uint32_t)mask & (1u << (uint32_t)ch)) == 0u) {
            for (uint32_t f = 0; f < length; ++f) {
                const size_t idx = (size_t)((int64_t)f * ch_stride + ch);
                out[idx] = in[idx];
            }
        } else {
            float z1 = fmod_load_f32(s + 0x1e0 + (size_t)ch * 8u);
            float z2 = fmod_load_f32(s + 0x1e4 + (size_t)ch * 8u);
            for (uint32_t f = 0; f < length; ++f) {
                const uint32_t du = fmod_load_u32((const uint8_t *)dp);
                const float dc = fmod_bits_f32(du);
                const size_t idx = (size_t)((int64_t)f * ch_stride + ch);
                const float x = in[idx] + dc;
                z1 = z1 + (coeff * (x - z1));
                z2 = z2 + (coeff * (z1 - z2));
                out[idx] = z2;
                fmod_store_u32((uint8_t *)dp, du ^ 0x80000000u);
            }
            fmod_store_f32(s + 0x1e0 + (size_t)ch * 8u, z1);
            fmod_store_f32(s + 0x1e4 + (size_t)ch * 8u, z2);
        }
    }
    return 0;
}

/* ============================================================================
 * 0xd88290: Echo int16 ring-buffer DSP
 * ============================================================================ */

static inline int16_t fmod_echo_clamp_i16(float w) {
    /* Matches x86 vucomiss w, 1.0f; ja 32767; vucomiss w, -1.0f; jb -32768.
     * NaN fails both ordered comparisons, so ja is false and jb is true -> -32768. */
    if (w > 1.0f) return 32767;
    if (!(w >= -1.0f)) return -32768;
    return (int16_t)(int32_t)(w * FMOD_ECHO_SCALE_32767);
}

#if BB_FMOD_NEON
static inline float32x4_t fmod_echo_step4(float32x4_t in_v, int16x4_t d_i16,
                                          float32x4_t dry_v, float32x4_t wet_v,
                                          float32x4_t fb_v, int16x4_t *d_out) {
    const float32x4_t inv_s = vdupq_n_f32(FMOD_ECHO_INV_32767);
    const float32x4_t scale_s = vdupq_n_f32(FMOD_ECHO_SCALE_32767);
    const float32x4_t one_v = vdupq_n_f32(1.0f);
    const float32x4_t neg_one_v = vdupq_n_f32(-1.0f);
    const int32x4_t max_i = vdupq_n_s32(32767);
    const int32x4_t min_i = vdupq_n_s32(-32768);

    const float32x4_t d = vmulq_f32(vcvtq_f32_s32(vmovl_s16(d_i16)), inv_s);
    const float32x4_t out_v = vaddq_f32(vmulq_f32(in_v, dry_v), vmulq_f32(d, wet_v));
    const float32x4_t w = vaddq_f32(in_v, vmulq_f32(d, fb_v));

    const uint32x4_t gt_one = vcgtq_f32(w, one_v);
    const uint32x4_t ge_neg_one = vcgeq_f32(w, neg_one_v);
    const int32x4_t trunc_v = vcvtq_s32_f32(vmulq_f32(w, scale_s));
    const int32x4_t clamped_lo = vbslq_s32(ge_neg_one, trunc_v, min_i);
    const int32x4_t clamped = vbslq_s32(gt_one, max_i, clamped_lo);
    *d_out = vmovn_s32(clamped);
    return out_v;
}
#endif

static int32_t fmod_echo_core(void *self_ptr, const float *in, float *out,
                              uint32_t length, int32_t channels) {
    if (!in) return 0;
    uint8_t *const s = (uint8_t *)self_ptr;

    const uint16_t mask = fmod_load_u16(s + 0x48);
    const uint16_t prev_mask = fmod_load_u16(s + 0x22c);
    if (mask != prev_mask) {
        if (channels != 0) {
            const uint32_t diff = (uint32_t)(mask ^ prev_mask);
            const int32_t total = (int32_t)(fmod_load_u32(s + 0x218) * (uint32_t)channels);
            int16_t *const dbuf = (int16_t *)(uintptr_t)fmod_load_u64(s + 0x200);
            for (int32_t ch = 0; ch < channels; ++ch) {
                if ((diff & (1u << (uint32_t)ch)) != 0u) {
                    for (int32_t idx = ch; idx < total; idx += channels) {
                        dbuf[idx] = 0;
                    }
                }
            }
        }
        fmod_store_u16(s + 0x22c, mask);
    }

    int16_t *const delay_buf = (int16_t *)(uintptr_t)fmod_load_u64(s + 0x200);
    const uint32_t ch_mask = (1u << ((uint32_t)channels & 31u)) - 1u;
    if (fmod_load_i32(s + 0x224) < channels || !delay_buf || (mask & ch_mask) == 0u) {
        const size_t bytes = (size_t)((uint32_t)(channels * (int32_t)length)) * sizeof(float);
        memmove(out, in, bytes);
        return 0;
    }
    if (length == 0u) return 0;

    uint32_t pos = fmod_load_u32(s + 0x214);
    const uint32_t max_frames = fmod_load_u32(s + 0x218);
    if (max_frames == 0u || pos >= max_frames) return 0;
    const float feedback = fmod_load_f32(s + 0x1dc);
    const float dry = fmod_load_f32(s + 0x1e0);
    const float wet = fmod_load_f32(s + 0x1e4);
#if BB_FMOD_NEON
    const float32x4_t dry_v = vdupq_n_f32(dry);
    const float32x4_t wet_v = vdupq_n_f32(wet);
    const float32x4_t fb_v = vdupq_n_f32(feedback);
#endif

    uint32_t rem = length;
    if (channels == 8 && (mask & 0xffu) == 0xffu) {
        while (rem != 0u) {
            const uint32_t chunk = ((uint32_t)(pos + rem) <= max_frames) ? rem : (max_frames - pos);
            int16_t *db = delay_buf + (size_t)pos * 8u;
            for (uint32_t f = 0; f < chunk; ++f) {
#if BB_FMOD_NEON
                int16x4_t d0_out, d1_out;
                const float32x4_t o0 =
                    fmod_echo_step4(fmod_load_f32x4(in), fmod_load_i16x4(db), dry_v, wet_v, fb_v,
                                    &d0_out);
                const float32x4_t o1 =
                    fmod_echo_step4(fmod_load_f32x4(in + 4), fmod_load_i16x4(db + 4), dry_v, wet_v,
                                    fb_v, &d1_out);
                fmod_store_f32x4(out, o0);
                fmod_store_f32x4(out + 4, o1);
                fmod_store_i16x4(db, d0_out);
                fmod_store_i16x4(db + 4, d1_out);
#else
                for (int c = 0; c < 8; ++c) {
                    const float x = in[c];
                    const float d = (float)db[c] * FMOD_ECHO_INV_32767;
                    out[c] = (x * dry) + (d * wet);
                    db[c] = fmod_echo_clamp_i16(x + (d * feedback));
                }
#endif
                in += 8;
                out += 8;
                db += 8;
            }
            pos += chunk;
            if (pos >= max_frames) pos = 0u;
            rem -= chunk;
        }
    } else if (channels == 6 && (mask & 0x3fu) == 0x3fu) {
        while (rem != 0u) {
            const uint32_t chunk = ((uint32_t)(pos + rem) <= max_frames) ? rem : (max_frames - pos);
            int16_t *db = delay_buf + (size_t)pos * 6u;
            for (uint32_t f = 0; f < chunk; ++f) {
#if BB_FMOD_NEON
                int16x4_t d0_out;
                const float32x4_t o0 =
                    fmod_echo_step4(fmod_load_f32x4(in), fmod_load_i16x4(db), dry_v, wet_v, fb_v,
                                    &d0_out);
                const float x4 = in[4], x5 = in[5];
                const float d4 = (float)db[4] * FMOD_ECHO_INV_32767;
                const float d5 = (float)db[5] * FMOD_ECHO_INV_32767;
                fmod_store_f32x4(out, o0);
                out[4] = (x4 * dry) + (d4 * wet);
                out[5] = (x5 * dry) + (d5 * wet);
                fmod_store_i16x4(db, d0_out);
                db[4] = fmod_echo_clamp_i16(x4 + (d4 * feedback));
                db[5] = fmod_echo_clamp_i16(x5 + (d5 * feedback));
#else
                for (int c = 0; c < 6; ++c) {
                    const float x = in[c];
                    const float d = (float)db[c] * FMOD_ECHO_INV_32767;
                    out[c] = (x * dry) + (d * wet);
                    db[c] = fmod_echo_clamp_i16(x + (d * feedback));
                }
#endif
                in += 6;
                out += 6;
                db += 6;
            }
            pos += chunk;
            if (pos >= max_frames) pos = 0u;
            rem -= chunk;
        }
    } else if (channels == 2 && (mask & 3u) == 3u) {
        while (rem != 0u) {
            const uint32_t chunk = ((uint32_t)(pos + rem) <= max_frames) ? rem : (max_frames - pos);
            int16_t *db = delay_buf + (size_t)pos * 2u;
            uint32_t n = chunk;
#if BB_FMOD_NEON
            while (n >= 2u) {
                int16x4_t d_out;
                const float32x4_t o =
                    fmod_echo_step4(fmod_load_f32x4(in), fmod_load_i16x4(db), dry_v, wet_v, fb_v,
                                    &d_out);
                fmod_store_f32x4(out, o);
                fmod_store_i16x4(db, d_out);
                in += 4;
                out += 4;
                db += 4;
                n -= 2u;
            }
#endif
            while (n--) {
                const float x0 = in[0], x1 = in[1];
                const float d0 = (float)db[0] * FMOD_ECHO_INV_32767;
                const float d1 = (float)db[1] * FMOD_ECHO_INV_32767;
                out[0] = (x0 * dry) + (d0 * wet);
                out[1] = (x1 * dry) + (d1 * wet);
                db[0] = fmod_echo_clamp_i16(x0 + (d0 * feedback));
                db[1] = fmod_echo_clamp_i16(x1 + (d1 * feedback));
                in += 2;
                out += 2;
                db += 2;
            }
            pos += chunk;
            if (pos >= max_frames) pos = 0u;
            rem -= chunk;
        }
    } else if (channels == 1 && (mask & 1u) != 0u) {
        while (rem != 0u) {
            const uint32_t chunk = ((uint32_t)(pos + rem) <= max_frames) ? rem : (max_frames - pos);
            int16_t *db = delay_buf + (size_t)pos;
            uint32_t n = chunk;
#if BB_FMOD_NEON
            while (n >= 4u) {
                int16x4_t d_out;
                const float32x4_t o =
                    fmod_echo_step4(fmod_load_f32x4(in), fmod_load_i16x4(db), dry_v, wet_v, fb_v,
                                    &d_out);
                fmod_store_f32x4(out, o);
                fmod_store_i16x4(db, d_out);
                in += 4;
                out += 4;
                db += 4;
                n -= 4u;
            }
#endif
            while (n--) {
                const float x = in[0];
                const float d = (float)db[0] * FMOD_ECHO_INV_32767;
                out[0] = (x * dry) + (d * wet);
                db[0] = fmod_echo_clamp_i16(x + (d * feedback));
                in += 1;
                out += 1;
                db += 1;
            }
            pos += chunk;
            if (pos >= max_frames) pos = 0u;
            rem -= chunk;
        }
    } else {
        while (rem != 0u) {
            const uint32_t chunk = ((uint32_t)(pos + rem) <= max_frames) ? rem : (max_frames - pos);
            int16_t *db = delay_buf + (size_t)pos * (size_t)(int64_t)channels;
            for (uint32_t f = 0; f < chunk; ++f) {
                for (int32_t ch = 0; ch < channels; ++ch) {
                    const float x = in[ch];
                    if (((uint32_t)mask & (1u << (uint32_t)ch)) == 0u) {
                        out[ch] = x;
                    } else {
                        const float d = (float)db[ch] * FMOD_ECHO_INV_32767;
                        out[ch] = (x * dry) + (d * wet);
                        db[ch] = fmod_echo_clamp_i16(x + (d * feedback));
                    }
                }
                in += (int64_t)channels;
                out += (int64_t)channels;
                db += (int64_t)channels;
            }
            pos += chunk;
            if (pos >= max_frames) pos = 0u;
            rem -= chunk;
        }
    }

    fmod_store_u32(s + 0x214, pos);
    return 0;
}

/* ============================================================================
 * 0xe106d0: 8-line FDN SFXReverb core (inlines helper 0xe11460)
 * ============================================================================ */

/* Exact match for helper 0xe11460: downmixes `outbuf` into `mono` buffer at self + 0x08. */
static void fmod_sfx_reverb_downmix(float *mono, uint32_t length, int32_t in_channels,
                                    const float *outbuf) {
    if (in_channels == 1) {
        memmove(mono, outbuf, (size_t)length * sizeof(float));
        return;
    }
    if (in_channels == 6) {
        const uint32_t blocks = length >> 2;
        const float *src = outbuf;
        float *dst = mono;
        for (uint32_t b = 0; b < blocks; ++b) {
            dst[0] = ((((src[0] + src[1]) + src[2]) + src[3]) + src[4]) + src[5];
            dst[1] = ((((src[6] + src[7]) + src[8]) + src[9]) + src[10]) + src[11];
            dst[2] = ((((src[12] + src[13]) + src[14]) + src[15]) + src[16]) + src[17];
            dst[3] = ((((src[18] + src[19]) + src[20]) + src[21]) + src[22]) + src[23];
            src += 24;
            dst += 4;
        }
        return;
    }
    if (in_channels == 8) {
        const uint32_t blocks = length >> 2;
        const float *src = outbuf;
        float *dst = mono;
        for (uint32_t b = 0; b < blocks; ++b) {
            dst[0] = ((((((src[0] + src[1]) + src[2]) + src[3]) + src[4]) + src[5]) + src[6]) +
                     src[7];
            dst[1] = ((((((src[8] + src[9]) + src[10]) + src[11]) + src[12]) + src[13]) + src[14]) +
                     src[15];
            dst[2] = ((((((src[16] + src[17]) + src[18]) + src[19]) + src[20]) + src[21]) +
                      src[22]) +
                     src[23];
            dst[3] = ((((((src[24] + src[25]) + src[26]) + src[27]) + src[28]) + src[29]) +
                      src[30]) +
                     src[31];
            src += 32;
            dst += 4;
        }
        return;
    }
    for (uint32_t j = 0; j < length; ++j) {
        float sum = 0.0f;
        const float *frame = outbuf + (size_t)j * (size_t)(uint32_t)in_channels;
        for (int32_t ch = 0; ch < in_channels; ++ch) {
            sum += frame[ch];
        }
        mono[j] = sum;
    }
}

static ABI void native_fmod_sfx_reverb(void *self_ptr, const float *inbuf, float *outbuf,
                                       int32_t in_channels, uint32_t length, uint32_t speakermask,
                                       float unused_wet, float drylevel) {
    (void)unused_wet;
    uint8_t *const s = (uint8_t *)self_ptr;

    /* Step 1: anti-denormal +/-1e-15 bias on even/odd sample frames. */
    if (in_channels > 0) {
        const uint32_t stride = (uint32_t)in_channels * 2u;
        for (int32_t ch = 0; ch < in_channels; ++ch) {
            uint32_t idx = (uint32_t)ch;
            for (uint32_t j = 0; j < length; j += 2u) {
                outbuf[idx] = FMOD_DENORM_POS + inbuf[idx];
                idx += stride;
            }
            idx = (uint32_t)in_channels + (uint32_t)ch;
            for (uint32_t j = 1u; j < length; j += 2u) {
                outbuf[idx] = FMOD_DENORM_NEG + inbuf[idx];
                idx += stride;
            }
        }
    }

    const float inv_len = 1.0f / (float)length;
    float *const mono = (float *)(uintptr_t)fmod_load_u64(s + 0x08);
    fmod_sfx_reverb_downmix(mono, length, in_channels, outbuf);

    /* Step 2: early reflection delay line tap updates (9 taps: 0 = main predelay, 1..8 = per-ch). */
    const uint32_t early_mask = fmod_load_u32(s + 0x504);
    uint32_t early_wr = fmod_load_u32(s + 0x508);
    int any_ramp = 0;
    for (int k = 0; k < 9; ++k) {
        const uint32_t tgt = fmod_load_u32(s + 0x4ac + k * 4);
        const uint32_t cur = fmod_load_u32(s + 0x4d0 + k * 4);
        fmod_store_u32(s + 0x50c + k * 4, (tgt + early_wr - 1u) & early_mask);
        if (tgt != cur) {
            s[0x4f4 + k] = 1;
            any_ramp = 1;
            fmod_store_u32(s + 0x530 + k * 4, (cur + early_wr - 1u) & early_mask);
            fmod_store_u32(s + 0x4d0 + k * 4, tgt);
        } else {
            s[0x4f4 + k] = 0;
        }
    }

    /* Step 3: 8 FDN delay lines, gains, and wet/dry crossfade state updates. */
    for (int i = 0; i < 8; ++i) {
        const uint32_t d_tgt = fmod_load_u32(s + 0x350 + i * 4);
        const uint32_t d_cur = fmod_load_u32(s + 0x370 + i * 4);
        const uint32_t d2_tgt = fmod_load_u32(s + 0x390 + i * 4);
        const uint32_t f_mask = fmod_load_u32(s + 0x3d8 + i * 4);
        const uint32_t f_wr = fmod_load_u32(s + 0x3f8 + i * 4);

        fmod_store_u32(s + 0x418 + i * 4, (d_tgt + f_wr - 1u) & f_mask);
        fmod_store_u32(s + 0x458 + i * 4, (d2_tgt + f_wr - 1u) & f_mask);
        if (d_tgt != d_cur) {
            s[0x3d0 + i] = 1;
            any_ramp = 1;
            fmod_store_u32(s + 0x438 + i * 4, (d_cur + f_wr - 1u) & f_mask);
            fmod_store_u32(s + 0x370 + i * 4, d_tgt);
        } else {
            s[0x3d0 + i] = 0;
        }

        const float g_tgt = fmod_load_f32(s + 0x218 + i * 4);
        fmod_store_f32(s + 0x238 + i * 4, g_tgt);
        const float g_end = fmod_load_f32(s + 0x258 + i * 4);
        if (fmod_ordered_neq(g_tgt, g_end)) {
            if (s[0x3d0 + i] == 0) {
                s[0x3d0 + i] = 1;
                any_ramp = 1;
                fmod_store_u32(s + 0x438 + i * 4,
                               (fmod_load_u32(s + 0x370 + i * 4) + f_wr - 1u) & f_mask);
            }
            fmod_store_f32(s + 0x278 + i * 4, g_end);
            fmod_store_f32(s + 0x258 + i * 4, g_tgt);
        } else {
            fmod_store_f32(s + 0x278 + i * 4, g_tgt);
        }

        const float w_tgt = fmod_load_f32(s + 0x5c + i * 4);
        fmod_store_f32(s + 0x84 + i * 4, w_tgt);
        fmod_store_f32(s + 0xa4 + i * 4, 1.0f - w_tgt);
        const float w_end = fmod_load_f32(s + 0xe4 + i * 4);
        if (fmod_ordered_neq(w_tgt, w_end)) {
            s[0x7c + i] = 1;
            any_ramp = 1;
            fmod_store_f32(s + 0xc4 + i * 4, w_end);
            fmod_store_f32(s + 0xe4 + i * 4, w_tgt);
        } else {
            s[0x7c + i] = 0;
        }
    }

    /* Step 4: 5 scalar ramped parameters. */
    const float eg_tgt = fmod_load_f32(s + 0x2b0);
    fmod_store_f32(s + 0x2b8, eg_tgt);
    const float eg_end = fmod_load_f32(s + 0x2c0);
    if (fmod_ordered_neq(eg_tgt, eg_end)) {
        s[0x2b4] = 1;
        any_ramp = 1;
        fmod_store_f32(s + 0x2bc, eg_end);
        fmod_store_f32(s + 0x2c0, eg_tgt);
    } else {
        s[0x2b4] = 0;
    }

    const float lg_tgt = fmod_load_f32(s + 0x2ac);
    fmod_store_f32(s + 0x2c8, lg_tgt);
    const float lg_end = fmod_load_f32(s + 0x2d0);
    if (fmod_ordered_neq(lg_tgt, lg_end)) {
        s[0x2c4] = 1;
        any_ramp = 1;
        fmod_store_f32(s + 0x2cc, lg_end);
        fmod_store_f32(s + 0x2d0, lg_tgt);
    } else {
        s[0x2c4] = 0;
    }

    const float lpf_tgt = fmod_load_f32(s + 0x20);
    fmod_store_f32(s + 0x28, lpf_tgt);
    const float lpf_end = fmod_load_f32(s + 0x30);
    if (fmod_ordered_neq(lpf_tgt, lpf_end)) {
        s[0x24] = 1;
        any_ramp = 1;
        fmod_store_f32(s + 0x2c, lpf_end);
        fmod_store_f32(s + 0x30, lpf_tgt);
    } else {
        s[0x24] = 0;
    }

    const float dg_tgt = fmod_load_f32(s + 0x298);
    fmod_store_f32(s + 0x2a0, dg_tgt);
    const float dg_end = fmod_load_f32(s + 0x2a8);
    if (fmod_ordered_neq(dg_tgt, dg_end)) {
        s[0x29c] = 1;
        any_ramp = 1;
        fmod_store_f32(s + 0x2a4, dg_end);
        fmod_store_f32(s + 0x2a8, dg_tgt);
    } else {
        s[0x29c] = 0;
    }

    const float wg_tgt = fmod_load_f32(s + 0x2d4);
    fmod_store_f32(s + 0x2dc, wg_tgt);
    const float wg_end = fmod_load_f32(s + 0x2e4);
    if (fmod_ordered_neq(wg_tgt, wg_end)) {
        s[0x2d8] = 1;
        any_ramp = 1;
        fmod_store_f32(s + 0x2e0, wg_end);
        fmod_store_f32(s + 0x2e4, wg_tgt);
    } else {
        s[0x2d8] = 0;
    }

    if (length == 0u) return;

    const uint16_t spk_mask = (uint16_t)speakermask;
    const int32_t num_ch = fmod_load_i32(s + 0x2ec);
    if (num_ch < 0 || num_ch > 8 || in_channels > 8) return;
    const int biquad_on = fmod_ordered_neq(0.0f, fmod_load_f32(s + 0x50));
    const float b0 = fmod_load_f32(s + 0x3c);
    const float b1 = fmod_load_f32(s + 0x40);
    const float b2 = fmod_load_f32(s + 0x44);
    const float a1 = fmod_load_f32(s + 0x48);
    const float a2 = fmod_load_f32(s + 0x4c);
    float bq_z1 = fmod_load_f32(s + 0x54);
    float bq_z2 = fmod_load_f32(s + 0x58);
    float lpf_z1 = fmod_load_f32(s + 0x34);
    float lpf_z2 = fmod_load_f32(s + 0x38);
    const float ap_gain = fmod_load_f32(s + 0x2e8);

    float *const early_buf = (float *)(uintptr_t)fmod_load_u64(s + 0x478);
    float *const ap0_buf = (float *)(uintptr_t)fmod_load_u64(s + 0x5c0);
    float *const ap1_buf = (float *)(uintptr_t)fmod_load_u64(s + 0x5c8);
    float *const tap_buf = (float *)(uintptr_t)fmod_load_u64(s + 0x558);
    float *const fdn_state = (float *)(uintptr_t)fmod_load_u64(s + 0x208);
    float *const fdn_tmp = (float *)(uintptr_t)fmod_load_u64(s + 0x210);

    const uint32_t ap0_mask = fmod_load_u32(s + 0x5e8);
    const uint32_t ap1_mask = fmod_load_u32(s + 0x5ec);
    uint32_t ap0_wr = fmod_load_u32(s + 0x5f0);
    uint32_t ap1_wr = fmod_load_u32(s + 0x5f4);
    uint32_t ap0_rd = fmod_load_u32(s + 0x5f8);
    uint32_t ap1_rd = fmod_load_u32(s + 0x5fc);

    const uint32_t tap_mask = fmod_load_u32(s + 0x59c);
    uint32_t tap_idx[8];
    for (int i = 0; i < 8; ++i) {
        tap_idx[i] = fmod_load_u32(s + 0x5a0 + i * 4);
    }

    float *fdn_buf[8];
    uint32_t fdn_mask[8];
    uint32_t fdn_wr[8];
    uint32_t fdn_rd[8];
    uint32_t fdn_rd_old[8];
    uint32_t fdn_rd2[8];
    float fdn_g_cur[8];
    float fdn_g_end[8];
    float ch_w_cur[8];
    float ch_d_cur[8];
    float ch_d_old[8];
    uint8_t fdn_d_chg[8];
    uint8_t ch_w_chg[8];
    for (int i = 0; i < 8; ++i) {
        fdn_buf[i] = (float *)(uintptr_t)fmod_load_u64(s + 0x2f0 + i * 8);
        fdn_mask[i] = fmod_load_u32(s + 0x3d8 + i * 4);
        fdn_wr[i] = fmod_load_u32(s + 0x3f8 + i * 4);
        fdn_rd[i] = fmod_load_u32(s + 0x418 + i * 4);
        fdn_rd_old[i] = fmod_load_u32(s + 0x438 + i * 4);
        fdn_rd2[i] = fmod_load_u32(s + 0x458 + i * 4);
        fdn_g_cur[i] = fmod_load_f32(s + 0x238 + i * 4);
        fdn_g_end[i] = fmod_load_f32(s + 0x278 + i * 4);
        ch_w_cur[i] = fmod_load_f32(s + 0x84 + i * 4);
        ch_d_cur[i] = fmod_load_f32(s + 0xa4 + i * 4);
        ch_d_old[i] = fmod_load_f32(s + 0xc4 + i * 4);
        fdn_d_chg[i] = s[0x3d0 + i];
        ch_w_chg[i] = s[0x7c + i];
    }

    uint32_t early_rd[9];
    uint32_t early_rd_old[9];
    uint8_t early_chg[9];
    for (int k = 0; k < 9; ++k) {
        early_rd[k] = fmod_load_u32(s + 0x50c + k * 4);
        early_rd_old[k] = fmod_load_u32(s + 0x530 + k * 4);
        early_chg[k] = s[0x4f4 + k];
    }

    const float eg_cur = fmod_load_f32(s + 0x2b8);
    const float eg_old = fmod_load_f32(s + 0x2bc);
    const uint8_t eg_chg = s[0x2b4];
    const float lg_cur = fmod_load_f32(s + 0x2c8);
    const float lg_old = fmod_load_f32(s + 0x2cc);
    const uint8_t lg_chg = s[0x2c4];
    const float lpf_cur = fmod_load_f32(s + 0x28);
    const float lpf_old = fmod_load_f32(s + 0x2c);
    const uint8_t lpf_chg = s[0x24];
    const float dg_cur = fmod_load_f32(s + 0x2a0);
    const float dg_old = fmod_load_f32(s + 0x2a4);
    const uint8_t dg_chg = s[0x29c];
    const float wg_cur = fmod_load_f32(s + 0x2dc);
    const float wg_old = fmod_load_f32(s + 0x2e0);
    const uint8_t wg_chg = s[0x2d8];
    const int dry_nonzero = fmod_ordered_neq(drylevel, 0.0f);

    if (!any_ramp) {
        /* Steady-state fast path: all ramp flags are 0, hoisted into locals with identical
         * IEEE-754 operation order (0 ULP error). */
        const float lpf_om = 1.0f - lpf_cur;
        for (uint32_t j = 0; j < length; ++j) {
            float x = mono[j];
            lpf_z1 = x * lpf_cur + lpf_om * lpf_z1;
            lpf_z2 = lpf_om * lpf_z2 + lpf_cur * lpf_z1;
            x = lpf_z2;

            if (biquad_on) {
                const float y = x * b0 + bq_z1;
                bq_z1 = (x * b1 + bq_z2) + (y * a1);
                bq_z2 = (x * b2) + (y * a2);
                x = y;
            }

            early_wr = (early_wr - 1u) & early_mask;
            early_buf[early_wr] = x;
            early_rd[0] = (early_rd[0] - 1u) & early_mask;
            const float early_out = lg_cur * early_buf[early_rd[0]];

            ap0_wr = (ap0_wr - 1u) & ap0_mask;
            ap0_rd = (ap0_rd - 1u) & ap0_mask;
            const float d0 = ap0_buf[ap0_rd] - early_out * ap_gain;
            ap0_buf[ap0_wr] = early_out + ap_gain * d0;

            ap1_wr = (ap1_wr - 1u) & ap1_mask;
            ap1_rd = (ap1_rd - 1u) & ap1_mask;
            const float d1 = ap1_buf[ap1_rd] - d0 * ap_gain;
            ap1_buf[ap1_wr] = d0 + ap_gain * d1;

            float ap_out[8];
            ap_out[0] = d1;
            tap_idx[0] = (tap_idx[0] - 1u) & tap_mask;
            tap_buf[tap_idx[0]] = d1;
            for (int k = 1; k < 8; ++k) {
                tap_idx[k] = (tap_idx[k] - 1u) & tap_mask;
                ap_out[k] = tap_buf[tap_idx[k]];
            }

            for (int32_t i = 0; i < num_ch; ++i) {
                early_rd[i + 1] = (early_rd[i + 1] - 1u) & early_mask;
                const float e_tap = early_buf[early_rd[i + 1]] * eg_cur;
                fdn_rd[i] = (fdn_rd[i] - 1u) & fdn_mask[i];
                const float f_tap = fdn_g_cur[i] * fdn_buf[i][fdn_rd[i]];
                const float mixed = wg_cur * (e_tap + f_tap);
                fdn_state[i] = mixed * ch_w_cur[i] + fdn_state[i] * ch_d_cur[i];
                fdn_wr[i] = (fdn_wr[i] - 1u) & fdn_mask[i];
            }

            const float s0 = fdn_state[0], s1 = fdn_state[1];
            const float s2 = fdn_state[2], s3 = fdn_state[3];
            const float s4 = fdn_state[4], s5 = fdn_state[5];
            const float s6 = fdn_state[6], s7 = fdn_state[7];
            const float t0 = dg_cur * s1 + s0;
            const float t1 = s1 - dg_cur * s0;
            const float t2 = dg_cur * s3 + s2;
            const float t3 = s3 - dg_cur * s2;
            const float t4 = dg_cur * s5 + s4;
            const float t5 = s5 - dg_cur * s4;
            const float t6 = dg_cur * s7 + s6;
            const float t7 = s7 - dg_cur * s6;
            const float t8 = t0 + dg_cur * t2;
            const float t9 = t1 + dg_cur * t3;
            const float t10 = t2 - dg_cur * t0;
            const float t11 = t3 - dg_cur * t1;
            const float t12 = t4 + dg_cur * t6;
            const float t13 = t5 + dg_cur * t7;
            const float t14 = t6 - dg_cur * t4;
            const float t15 = t7 - dg_cur * t5;
            const float t16 = t8 + t12 * dg_cur;
            const float t17 = t9 + t13 * dg_cur;
            const float t18 = t10 + t14 * dg_cur;
            const float t19 = t11 + t15 * dg_cur;
            const float t20 = t12 - dg_cur * t8;
            const float t21 = t13 - dg_cur * t9;
            const float t22 = t14 - dg_cur * t10;
            const float t23 = t15 - dg_cur * t11;

            fdn_tmp[0] = t0;
            fdn_tmp[1] = t1;
            fdn_tmp[2] = t2;
            fdn_tmp[3] = t3;
            fdn_tmp[4] = t4;
            fdn_tmp[5] = t5;
            fdn_tmp[6] = t6;
            fdn_tmp[7] = t7;
            fdn_tmp[8] = t8;
            fdn_tmp[9] = t9;
            fdn_tmp[10] = t10;
            fdn_tmp[11] = t11;
            fdn_tmp[12] = t12;
            fdn_tmp[13] = t13;
            fdn_tmp[14] = t14;
            fdn_tmp[15] = t15;
            fdn_tmp[16] = t16;
            fdn_tmp[17] = t17;
            fdn_tmp[18] = t18;
            fdn_tmp[19] = t19;
            fdn_tmp[20] = t20;
            fdn_tmp[21] = t21;
            fdn_tmp[22] = t22;
            fdn_tmp[23] = t23;

            fdn_buf[0][fdn_wr[0]] = t17;
            fdn_buf[1][fdn_wr[1]] = t18;
            fdn_buf[2][fdn_wr[2]] = t19;
            fdn_buf[3][fdn_wr[3]] = t20;
            fdn_buf[4][fdn_wr[4]] = t21;
            fdn_buf[5][fdn_wr[5]] = t22;
            fdn_buf[6][fdn_wr[6]] = t23;
            fdn_buf[7][fdn_wr[7]] = t16;

            if (in_channels > 0) {
                const uint32_t base = j * (uint32_t)in_channels;
                const int32_t folds = 8 / in_channels;
                for (int32_t ch = 0; ch < in_channels; ++ch) {
                    const uint32_t out_idx = base + (uint32_t)ch;
                    float out_val;
                    if (((spk_mask >> ch) & 1u) == 0u) {
                        out_val = inbuf[out_idx];
                    } else {
                        float sum_fdn = 0.0f;
                        float sum_ap = 0.0f;
                        int32_t k = ch;
                        for (int32_t f = 0; f < folds; ++f) {
                            fdn_rd2[k] = (fdn_rd2[k] - 1u) & fdn_mask[k];
                            sum_fdn += fdn_buf[k][fdn_rd2[k]];
                            sum_ap += ap_out[k];
                            k += in_channels;
                        }
                        if (dry_nonzero) {
                            out_val = sum_fdn + (sum_ap + drylevel * inbuf[out_idx]);
                        } else {
                            out_val = sum_fdn + sum_ap;
                        }
                    }
                    outbuf[out_idx] = out_val;
                }
            }
        }
    } else {
        /* General ramping path matching every branch of 0xe106d0. */
        for (uint32_t j = 0; j < length; ++j) {
            const float tj = (float)j;
            const float trem = (float)(length - j);

            const float lpf = lpf_chg ? inv_len * (trem * lpf_old + tj * lpf_cur) : lpf_cur;
            const float dg = dg_chg ? inv_len * (trem * dg_old + tj * dg_cur) : dg_cur;
            const float wg = wg_chg ? inv_len * (trem * wg_old + tj * wg_cur) : wg_cur;

            float x = mono[j];
            const float lpf_om = 1.0f - lpf;
            lpf_z1 = x * lpf + lpf_om * lpf_z1;
            lpf_z2 = lpf_om * lpf_z2 + lpf * lpf_z1;
            x = lpf_z2;

            if (biquad_on) {
                const float y = x * b0 + bq_z1;
                bq_z1 = (x * b1 + bq_z2) + (y * a1);
                bq_z2 = (x * b2) + (y * a2);
                x = y;
            }

            early_wr = (early_wr - 1u) & early_mask;
            early_buf[early_wr] = x;
            early_rd[0] = (early_rd[0] - 1u) & early_mask;
            const float lg = lg_chg ? inv_len * (trem * lg_old + tj * lg_cur) : lg_cur;
            float early_out = lg * early_buf[early_rd[0]];
            if (early_chg[0]) {
                early_rd_old[0] = (early_rd_old[0] - 1u) & early_mask;
                const float old_e = lg * early_buf[early_rd_old[0]];
                early_out = inv_len * (tj * early_out + trem * old_e);
            }

            ap0_wr = (ap0_wr - 1u) & ap0_mask;
            ap0_rd = (ap0_rd - 1u) & ap0_mask;
            const float d0 = ap0_buf[ap0_rd] - early_out * ap_gain;
            ap0_buf[ap0_wr] = early_out + ap_gain * d0;

            ap1_wr = (ap1_wr - 1u) & ap1_mask;
            ap1_rd = (ap1_rd - 1u) & ap1_mask;
            const float d1 = ap1_buf[ap1_rd] - d0 * ap_gain;
            ap1_buf[ap1_wr] = d0 + ap_gain * d1;

            float ap_out[8];
            ap_out[0] = d1;
            tap_idx[0] = (tap_idx[0] - 1u) & tap_mask;
            tap_buf[tap_idx[0]] = d1;
            for (int k = 1; k < 8; ++k) {
                tap_idx[k] = (tap_idx[k] - 1u) & tap_mask;
                ap_out[k] = tap_buf[tap_idx[k]];
            }

            for (int32_t i = 0; i < num_ch; ++i) {
                early_rd[i + 1] = (early_rd[i + 1] - 1u) & early_mask;
                float e_tap = early_buf[early_rd[i + 1]];
                if (early_chg[i + 1]) {
                    early_rd_old[i + 1] = (early_rd_old[i + 1] - 1u) & early_mask;
                    e_tap = inv_len * (tj * e_tap + trem * early_buf[early_rd_old[i + 1]]);
                }
                const float eg = eg_chg ? inv_len * (trem * eg_old + tj * eg_cur) : eg_cur;
                e_tap *= eg;

                fdn_rd[i] = (fdn_rd[i] - 1u) & fdn_mask[i];
                float f_tap;
                if (fdn_d_chg[i]) {
                    fdn_rd_old[i] = (fdn_rd_old[i] - 1u) & fdn_mask[i];
                    const float f_old = fdn_g_end[i] * fdn_buf[i][fdn_rd_old[i]];
                    const float f_new = fdn_g_cur[i] * fdn_buf[i][fdn_rd[i]];
                    f_tap = inv_len * (trem * f_old + tj * f_new);
                } else {
                    f_tap = fdn_g_cur[i] * fdn_buf[i][fdn_rd[i]];
                }

                const float mixed = wg * (e_tap + f_tap);
                if (ch_w_chg[i]) {
                    const float w = inv_len * (trem * ch_d_old[i] + tj * ch_w_cur[i]);
                    fdn_state[i] = mixed * w + (1.0f - w) * fdn_state[i];
                } else {
                    fdn_state[i] = mixed * ch_w_cur[i] + fdn_state[i] * ch_d_cur[i];
                }
                fdn_wr[i] = (fdn_wr[i] - 1u) & fdn_mask[i];
            }

            const float s0 = fdn_state[0], s1 = fdn_state[1];
            const float s2 = fdn_state[2], s3 = fdn_state[3];
            const float s4 = fdn_state[4], s5 = fdn_state[5];
            const float s6 = fdn_state[6], s7 = fdn_state[7];
            const float t0 = dg * s1 + s0;
            const float t1 = s1 - dg * s0;
            const float t2 = dg * s3 + s2;
            const float t3 = s3 - dg * s2;
            const float t4 = dg * s5 + s4;
            const float t5 = s5 - dg * s4;
            const float t6 = dg * s7 + s6;
            const float t7 = s7 - dg * s6;
            const float t8 = t0 + dg * t2;
            const float t9 = t1 + dg * t3;
            const float t10 = t2 - dg * t0;
            const float t11 = t3 - dg * t1;
            const float t12 = t4 + dg * t6;
            const float t13 = t5 + dg * t7;
            const float t14 = t6 - dg * t4;
            const float t15 = t7 - dg * t5;
            const float t16 = t8 + t12 * dg;
            const float t17 = t9 + t13 * dg;
            const float t18 = t10 + t14 * dg;
            const float t19 = t11 + t15 * dg;
            const float t20 = t12 - dg * t8;
            const float t21 = t13 - dg * t9;
            const float t22 = t14 - dg * t10;
            const float t23 = t15 - dg * t11;

            fdn_tmp[0] = t0;
            fdn_tmp[1] = t1;
            fdn_tmp[2] = t2;
            fdn_tmp[3] = t3;
            fdn_tmp[4] = t4;
            fdn_tmp[5] = t5;
            fdn_tmp[6] = t6;
            fdn_tmp[7] = t7;
            fdn_tmp[8] = t8;
            fdn_tmp[9] = t9;
            fdn_tmp[10] = t10;
            fdn_tmp[11] = t11;
            fdn_tmp[12] = t12;
            fdn_tmp[13] = t13;
            fdn_tmp[14] = t14;
            fdn_tmp[15] = t15;
            fdn_tmp[16] = t16;
            fdn_tmp[17] = t17;
            fdn_tmp[18] = t18;
            fdn_tmp[19] = t19;
            fdn_tmp[20] = t20;
            fdn_tmp[21] = t21;
            fdn_tmp[22] = t22;
            fdn_tmp[23] = t23;

            fdn_buf[0][fdn_wr[0]] = t17;
            fdn_buf[1][fdn_wr[1]] = t18;
            fdn_buf[2][fdn_wr[2]] = t19;
            fdn_buf[3][fdn_wr[3]] = t20;
            fdn_buf[4][fdn_wr[4]] = t21;
            fdn_buf[5][fdn_wr[5]] = t22;
            fdn_buf[6][fdn_wr[6]] = t23;
            fdn_buf[7][fdn_wr[7]] = t16;

            if (in_channels > 0) {
                const uint32_t base = j * (uint32_t)in_channels;
                const int32_t folds = 8 / in_channels;
                for (int32_t ch = 0; ch < in_channels; ++ch) {
                    const uint32_t out_idx = base + (uint32_t)ch;
                    float out_val;
                    if (((spk_mask >> ch) & 1u) == 0u) {
                        out_val = inbuf[out_idx];
                    } else {
                        float sum_fdn = 0.0f;
                        float sum_ap = 0.0f;
                        int32_t k = ch;
                        for (int32_t f = 0; f < folds; ++f) {
                            fdn_rd2[k] = (fdn_rd2[k] - 1u) & fdn_mask[k];
                            sum_fdn += fdn_buf[k][fdn_rd2[k]];
                            sum_ap += ap_out[k];
                            k += in_channels;
                        }
                        if (dry_nonzero) {
                            out_val = sum_fdn + (sum_ap + drylevel * inbuf[out_idx]);
                        } else {
                            out_val = sum_fdn + sum_ap;
                        }
                    }
                    outbuf[out_idx] = out_val;
                }
            }
        }
    }

    /* Write back loop state. */
    fmod_store_f32(s + 0x34, lpf_z1);
    fmod_store_f32(s + 0x38, lpf_z2);
    if (biquad_on) {
        fmod_store_f32(s + 0x54, bq_z1);
        fmod_store_f32(s + 0x58, bq_z2);
    }
    fmod_store_u32(s + 0x508, early_wr);
    for (int k = 0; k < 9; ++k) {
        fmod_store_u32(s + 0x50c + k * 4, early_rd[k]);
        fmod_store_u32(s + 0x530 + k * 4, early_rd_old[k]);
    }
    fmod_store_u32(s + 0x5f0, ap0_wr);
    fmod_store_u32(s + 0x5f4, ap1_wr);
    fmod_store_u32(s + 0x5f8, ap0_rd);
    fmod_store_u32(s + 0x5fc, ap1_rd);
    for (int i = 0; i < 8; ++i) {
        fmod_store_u32(s + 0x5a0 + i * 4, tap_idx[i]);
        fmod_store_u32(s + 0x3f8 + i * 4, fdn_wr[i]);
        fmod_store_u32(s + 0x418 + i * 4, fdn_rd[i]);
        fmod_store_u32(s + 0x438 + i * 4, fdn_rd_old[i]);
        fmod_store_u32(s + 0x458 + i * 4, fdn_rd2[i]);
    }
}

/* ============================================================================
 * ABI and _rc wrappers
 * ============================================================================ */

static ABI void native_fmod_dc54a0(const float *in, float *out, uint32_t count,
                                   float g0, float g1) {
    fmod_dc54a0_core(in, out, count, g0, g1);
}

static void native_fmod_dc54a0_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    fmod_dc54a0_core((const float *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
                     (uint32_t)regs->r[2], fmod_cpu_read_xmm0_f32(cpu),
                     fmod_cpu_read_xmm1_f32(cpu));
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI void native_fmod_dc5560(const float *in, float *out, uint32_t count,
                                   float g0, float g1) {
    fmod_dc5560_core(in, out, count, g0, g1);
}

static void native_fmod_dc5560_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    fmod_dc5560_core((const float *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
                     (uint32_t)regs->r[2], fmod_cpu_read_xmm0_f32(cpu),
                     fmod_cpu_read_xmm1_f32(cpu));
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI void native_fmod_dc5610(const float *in, float *out, uint32_t count,
                                   const float *g0, const float *g1) {
    fmod_dc5610_core(in, out, count, g0, g1);
}

static void native_fmod_dc5610_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    fmod_dc5610_core((const float *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
                     (uint32_t)regs->r[2], (const float *)(uintptr_t)regs->r[1],
                     (const float *)(uintptr_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI void native_fmod_dc5750(const float *in, float *out, uint32_t count,
                                   const float *g0, const float *g1) {
    fmod_dc5750_core(in, out, count, g0, g1);
}

static void native_fmod_dc5750_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    fmod_dc5750_core((const float *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
                     (uint32_t)regs->r[2], (const float *)(uintptr_t)regs->r[1],
                     (const float *)(uintptr_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI void native_fmod_dc5870(const float *in, float *out, uint32_t count,
                                   const float *g0, const float *g1) {
    fmod_dc5870_core(in, out, count, g0, g1);
}

static void native_fmod_dc5870_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    fmod_dc5870_core((const float *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
                     (uint32_t)regs->r[2], (const float *)(uintptr_t)regs->r[1],
                     (const float *)(uintptr_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI void native_fmod_dc5990(const float *in, float *out, uint32_t count,
                                   const float *g00, const float *g01,
                                   const float *g10, const float *g11) {
    fmod_dc5990_core(in, out, count, g00, g01, g10, g11);
}

static void native_fmod_dc5990_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const float *const g11 =
        (const float *)(uintptr_t)fmod_load_u64((const uint8_t *)(uintptr_t)(regs->r[4] + 8u));
    fmod_dc5990_core((const float *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
                     (uint32_t)regs->r[2], (const float *)(uintptr_t)regs->r[1],
                     (const float *)(uintptr_t)regs->r[8], (const float *)(uintptr_t)regs->r[9],
                     g11);
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI void native_fmod_dc5af0(const float *in, float *out, uint32_t count,
                                   const float *g0, const float *g1) {
    fmod_dc5af0_core(in, out, count, g0, g1);
}

static void native_fmod_dc5af0_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    fmod_dc5af0_core((const float *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
                     (uint32_t)regs->r[2], (const float *)(uintptr_t)regs->r[1],
                     (const float *)(uintptr_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI int32_t native_fmod_mix_ramp(void *self_ptr, float *out, const float *in,
                                        int32_t out_ch, int32_t in_ch, uint32_t ramp_frames) {
    return fmod_mix_ramp_core(self_ptr, out, in, out_ch, in_ch, ramp_frames);
}

static void native_fmod_mix_ramp_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)(uint32_t)fmod_mix_ramp_core(
        (void *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
        (const float *)(uintptr_t)regs->r[2], (int32_t)regs->r[1], (int32_t)regs->r[8],
        (uint32_t)regs->r[9]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI int32_t native_fmod_mix_matrix(void *self_ptr, float *out, const float *in,
                                          int32_t out_ch, int32_t in_ch, uint32_t length) {
    return fmod_mix_matrix_core(self_ptr, out, in, out_ch, in_ch, length);
}

static void native_fmod_mix_matrix_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)(uint32_t)fmod_mix_matrix_core(
        (void *)(uintptr_t)regs->r[7], (float *)(uintptr_t)regs->r[6],
        (const float *)(uintptr_t)regs->r[2], (int32_t)regs->r[1], (int32_t)regs->r[8],
        (uint32_t)regs->r[9]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI int32_t native_fmod_lowpass(void *self_ptr, const float *in, float *out,
                                       uint32_t length, int32_t channels) {
    return fmod_lowpass_core(self_ptr, in, out, length, channels);
}

static void native_fmod_lowpass_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)(uint32_t)fmod_lowpass_core(
        (void *)(uintptr_t)regs->r[7], (const float *)(uintptr_t)regs->r[6],
        (float *)(uintptr_t)regs->r[2], (uint32_t)regs->r[1], (int32_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static ABI int32_t native_fmod_echo(void *self_ptr, const float *in, float *out,
                                    uint32_t length, int32_t channels) {
    return fmod_echo_core(self_ptr, in, out, length, channels);
}

static void native_fmod_echo_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)(uint32_t)fmod_echo_core(
        (void *)(uintptr_t)regs->r[7], (const float *)(uintptr_t)regs->r[6],
        (float *)(uintptr_t)regs->r[2], (uint32_t)regs->r[1], (int32_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static void fmod_resample_mono_s16_core(float *out, int32_t length, const int16_t *in,
                                        uint64_t *phase_ptr, const uint64_t *speed_ptr) {
    uint64_t phase = *phase_ptr;
    const uint64_t speed = *speed_ptr;
    int32_t i = 0;
#if BB_FMOD_NEON
    const float32x4_t v_kfrac = vdupq_n_f32(FMOD_RESAMPLE_K_FRAC);
    const float32x4_t v_ks16 = vdupq_n_f32(FMOD_RESAMPLE_K_S16);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    for (; i + 3 < length; i += 4) {
        const uint64_t p0 = phase;
        const uint64_t p1 = phase + speed;
        const uint64_t p2 = p1 + speed;
        const uint64_t p3 = p2 + speed;
        phase = p3 + speed;

        const uint32_t fbits[4] = {
            (uint32_t)p0 >> 1, (uint32_t)p1 >> 1,
            (uint32_t)p2 >> 1, (uint32_t)p3 >> 1,
        };
        const float32x4_t frac = vmulq_f32(vcvtq_f32_u32(vld1q_u32(fbits)), v_kfrac);

        const int64_t idx0 = (int64_t)(int32_t)(p0 >> 32);
        const int64_t idx1 = (int64_t)(int32_t)(p1 >> 32);
        const int64_t idx2 = (int64_t)(int32_t)(p2 >> 32);
        const int64_t idx3 = (int64_t)(int32_t)(p3 >> 32);

        const int32_t s0i[4] = {
            (int32_t)in[idx0], (int32_t)in[idx1],
            (int32_t)in[idx2], (int32_t)in[idx3],
        };
        const int32_t s1i[4] = {
            (int32_t)in[idx0 + 1], (int32_t)in[idx1 + 1],
            (int32_t)in[idx2 + 1], (int32_t)in[idx3 + 1],
        };

        const float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0i)), v_ks16);
        const float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s1i)), v_ks16);
        const float32x4_t hi = vmulq_f32(frac, s1);
        const float32x4_t lo = vmulq_f32(vsubq_f32(v_one, frac), s0);
        vst1q_f32(out + i, vaddq_f32(lo, hi));
    }
#endif
    *phase_ptr = phase;
    for (; i < length; ++i) {
        const float frac = (float)((uint32_t)phase >> 1) * FMOD_RESAMPLE_K_FRAC;
        const int64_t idx = (int64_t)(int32_t)(phase >> 32);
        const float s0 = (float)in[idx] * FMOD_RESAMPLE_K_S16;
        const float s1 = (float)in[idx + 1] * FMOD_RESAMPLE_K_S16;
        const float lo = s0 * (1.0f - frac);
        const float hi = frac * s1;
        out[i] = lo + hi;
        phase += speed;
        *phase_ptr = phase;
    }
}

static ABI void native_fmod_resample_mono_s16(float *out, int32_t length, const int16_t *in,
                                              uint64_t *phase_ptr, const uint64_t *speed_ptr) {
    fmod_resample_mono_s16_core(out, length, in, phase_ptr, speed_ptr);
}

static void native_fmod_resample_mono_s16_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    fmod_resample_mono_s16_core(
        (float *)(uintptr_t)regs->r[7], (int32_t)regs->r[6],
        (const int16_t *)(uintptr_t)regs->r[2], (uint64_t *)(uintptr_t)regs->r[1],
        (const uint64_t *)(uintptr_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static void fmod_resample_stereo_s16_core(float *out, int32_t length, const int16_t *in,
                                          uint64_t *phase_ptr, const uint64_t *speed_ptr) {
    uint64_t phase = *phase_ptr;
    const uint64_t speed = *speed_ptr;
    int32_t i = 0;
#if BB_FMOD_NEON
    const float32x4_t v_kfrac = vdupq_n_f32(FMOD_RESAMPLE_K_FRAC);
    const float32x4_t v_ks16 = vdupq_n_f32(FMOD_RESAMPLE_K_S16);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    for (; i + 1 < length; i += 2) {
        const uint64_t p0 = phase;
        const uint64_t p1 = phase + speed;
        phase = p1 + speed;

        const uint32_t f0 = (uint32_t)p0 >> 1;
        const uint32_t f1 = (uint32_t)p1 >> 1;
        const uint32_t fbits[4] = {f0, f0, f1, f1};
        const float32x4_t frac = vmulq_f32(vcvtq_f32_u32(vld1q_u32(fbits)), v_kfrac);

        const int64_t idx0 = (int64_t)(int32_t)(((uint32_t)(p0 >> 32)) << 1);
        const int64_t idx1 = (int64_t)(int32_t)(((uint32_t)(p1 >> 32)) << 1);

        const int32_t s0i[4] = {
            (int32_t)in[idx0 + 0], (int32_t)in[idx0 + 1],
            (int32_t)in[idx1 + 0], (int32_t)in[idx1 + 1],
        };
        const int32_t s1i[4] = {
            (int32_t)in[idx0 + 2], (int32_t)in[idx0 + 3],
            (int32_t)in[idx1 + 2], (int32_t)in[idx1 + 3],
        };

        const float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0i)), v_ks16);
        const float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s1i)), v_ks16);
        const float32x4_t hi = vmulq_f32(frac, s1);
        const float32x4_t lo = vmulq_f32(vsubq_f32(v_one, frac), s0);
        vst1q_f32(out + (size_t)i * 2u, vaddq_f32(lo, hi));
    }
#endif
    *phase_ptr = phase;
    for (; i < length; ++i) {
        const float frac = (float)((uint32_t)phase >> 1) * FMOD_RESAMPLE_K_FRAC;
        const float inv = 1.0f - frac;
        const int64_t idx = (int64_t)(int32_t)(((uint32_t)(phase >> 32)) << 1);
        const float s0l = (float)in[idx + 0] * FMOD_RESAMPLE_K_S16;
        const float s0r = (float)in[idx + 1] * FMOD_RESAMPLE_K_S16;
        const float s1l = (float)in[idx + 2] * FMOD_RESAMPLE_K_S16;
        const float s1r = (float)in[idx + 3] * FMOD_RESAMPLE_K_S16;
        const float lo_l = s0l * inv;
        const float hi_l = frac * s1l;
        const float lo_r = inv * s0r;
        const float hi_r = frac * s1r;
        out[(size_t)i * 2u + 0u] = lo_l + hi_l;
        out[(size_t)i * 2u + 1u] = lo_r + hi_r;
        phase += speed;
        *phase_ptr = phase;
    }
}

static ABI void native_fmod_resample_stereo_s16(float *out, int32_t length, const int16_t *in,
                                                uint64_t *phase_ptr, const uint64_t *speed_ptr) {
    fmod_resample_stereo_s16_core(out, length, in, phase_ptr, speed_ptr);
}

static void native_fmod_resample_stereo_s16_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    fmod_resample_stereo_s16_core(
        (float *)(uintptr_t)regs->r[7], (int32_t)regs->r[6],
        (const int16_t *)(uintptr_t)regs->r[2], (uint64_t *)(uintptr_t)regs->r[1],
        (const uint64_t *)(uintptr_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x0d22a30: free-slot scan (0xface0ff sentinel)
 * ============================================================================ */

static uint32_t fmod_freeslot_core(uint8_t *obj, uint32_t *counter) {
    const uint32_t max_slots = fmod_load_u32(obj + 0x80u);
    uint8_t *slots = obj + 0x88u;
    for (uint32_t i = 0; i < max_slots; ++i) {
        if (fmod_load_u64(slots + (size_t)i * 8u) == 0u) {
            fmod_store_u64(slots + (size_t)i * 8u, 0xface0ffull);
            return i;
        }
    }
    const uint32_t val = fmod_load_u32((const uint8_t *)counter);
    fmod_store_u32((uint8_t *)counter, val + 1u);
    return val;
}

static ABI uint32_t native_fmod_freeslot(void *obj, uint32_t *counter) {
    return fmod_freeslot_core((uint8_t *)obj, counter);
}

static void native_fmod_freeslot_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)fmod_freeslot_core((uint8_t *)(uintptr_t)regs->r[7],
                                              (uint32_t *)(uintptr_t)regs->r[6]);
    regs->rip = fmod_pop_ret_rc(regs);
}

/* ============================================================================
 * Shared PCM sample decode helpers for Resampler_NoInterp / Resampler_Linear
 * ============================================================================ */

static inline int32_t fmod_read_s24(const uint8_t *in, size_t idx) {
    const uint8_t *p = in + idx * 3u;
    const uint32_t u = ((uint32_t)p[0] << 8) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 24);
    return ((int32_t)u) >> 8;
}

static inline float fmod_read_pcm_sample(const uint8_t *in, int32_t format, uint32_t idx,
                                         float s32_scale) {
    switch (format) {
        case 1:
            return (float)(int8_t)in[idx] * FMOD_RESAMPLE_K_S8;
        case 2:
            return (float)fmod_load_i16(in + (size_t)idx * 2u) * FMOD_RESAMPLE_K_S16;
        case 3:
            return (float)fmod_read_s24(in, (size_t)idx) * FMOD_RESAMPLE_K_S24;
        case 4:
            return (float)fmod_load_i32(in + (size_t)idx * 4u) * s32_scale;
        case 5:
            return fmod_load_f32(in + (size_t)idx * 4u);
        default:
            return 0.0f;
    }
}

/* ============================================================================
 * 0x0d9b6e0: FMOD Resampler_NoInterp (formats 1..5, 7th arg = channels)
 * ============================================================================ */

static void fmod_resample_nointerp_core(float *out, uint32_t length, const uint8_t *in,
                                        int32_t format, uint64_t *pos_ptr,
                                        const uint64_t *inc_ptr, int32_t channels) {
    if (format < 1 || format > 5 || (int32_t)length <= 0) return;
    uint64_t pos = *pos_ptr;
    const uint64_t inc = *inc_ptr;
    uint32_t i = 0u;

    if (channels == 1) {
#if BB_FMOD_NEON
        const uint32_t n4 = (uint32_t)((int32_t)length >> 2);
        if (n4 != 0u) {
            if (format == 1) {
                const float32x4_t v_scale = vdupq_n_f32(FMOD_RESAMPLE_K_S8);
                for (uint32_t k = 0u; k < n4; ++k) {
                    const uint32_t i0 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i1 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i2 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i3 = (uint32_t)(pos >> 32); pos += inc;
                    const int32_t s[4] = {
                        (int32_t)(int8_t)in[i0], (int32_t)(int8_t)in[i1],
                        (int32_t)(int8_t)in[i2], (int32_t)(int8_t)in[i3],
                    };
                    fmod_store_f32x4(out, vmulq_f32(vcvtq_f32_s32(vld1q_s32(s)), v_scale));
                    out += 4;
                }
                i = n4 * 4u;
            } else if (format == 2) {
                const float32x4_t v_scale = vdupq_n_f32(FMOD_RESAMPLE_K_S16);
                for (uint32_t k = 0u; k < n4; ++k) {
                    const uint32_t i0 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i1 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i2 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i3 = (uint32_t)(pos >> 32); pos += inc;
                    const int32_t s[4] = {
                        (int32_t)fmod_load_i16(in + (size_t)i0 * 2u),
                        (int32_t)fmod_load_i16(in + (size_t)i1 * 2u),
                        (int32_t)fmod_load_i16(in + (size_t)i2 * 2u),
                        (int32_t)fmod_load_i16(in + (size_t)i3 * 2u),
                    };
                    fmod_store_f32x4(out, vmulq_f32(vcvtq_f32_s32(vld1q_s32(s)), v_scale));
                    out += 4;
                }
                i = n4 * 4u;
            } else if (format == 3) {
                const float32x4_t v_scale = vdupq_n_f32(FMOD_RESAMPLE_K_S24);
                for (uint32_t k = 0u; k < n4; ++k) {
                    const uint32_t i0 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i1 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i2 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i3 = (uint32_t)(pos >> 32); pos += inc;
                    const int32_t s[4] = {
                        fmod_read_s24(in, i0), fmod_read_s24(in, i1),
                        fmod_read_s24(in, i2), fmod_read_s24(in, i3),
                    };
                    fmod_store_f32x4(out, vmulq_f32(vcvtq_f32_s32(vld1q_s32(s)), v_scale));
                    out += 4;
                }
                i = n4 * 4u;
            } else if (format == 4) {
                const float32x4_t v_scale = vdupq_n_f32(FMOD_RESAMPLE_K_S32);
                for (uint32_t k = 0u; k < n4; ++k) {
                    const uint32_t i0 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i1 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i2 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i3 = (uint32_t)(pos >> 32); pos += inc;
                    const int32_t s[4] = {
                        fmod_load_i32(in + (size_t)i0 * 4u),
                        fmod_load_i32(in + (size_t)i1 * 4u),
                        fmod_load_i32(in + (size_t)i2 * 4u),
                        fmod_load_i32(in + (size_t)i3 * 4u),
                    };
                    fmod_store_f32x4(out, vmulq_f32(vcvtq_f32_s32(vld1q_s32(s)), v_scale));
                    out += 4;
                }
                i = n4 * 4u;
            } else {
                for (uint32_t k = 0u; k < n4; ++k) {
                    const uint32_t i0 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i1 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i2 = (uint32_t)(pos >> 32); pos += inc;
                    const uint32_t i3 = (uint32_t)(pos >> 32); pos += inc;
                    out[0] = fmod_load_f32(in + (size_t)i0 * 4u);
                    out[1] = fmod_load_f32(in + (size_t)i1 * 4u);
                    out[2] = fmod_load_f32(in + (size_t)i2 * 4u);
                    out[3] = fmod_load_f32(in + (size_t)i3 * 4u);
                    out += 4;
                }
                i = n4 * 4u;
            }
            *pos_ptr = pos;
        }
#endif
        for (; i < length; ++i) {
            const uint32_t idx = (uint32_t)(pos >> 32);
            *out++ = fmod_read_pcm_sample(in, format, idx, FMOD_RESAMPLE_K_S32);
            pos += inc;
            *pos_ptr = pos;
        }
        return;
    }

    if (channels == 2 && format == 2) {
#if BB_FMOD_NEON
        const uint32_t n4 = (uint32_t)((int32_t)length >> 2);
        if (n4 != 0u) {
            const float32x4_t v_scale = vdupq_n_f32(FMOD_RESAMPLE_K_S16);
            for (uint32_t k = 0u; k < n4; ++k) {
                const uint32_t b0 = ((uint32_t)(pos >> 32)) << 1; pos += inc;
                const uint32_t b1 = ((uint32_t)(pos >> 32)) << 1; pos += inc;
                const uint32_t b2 = ((uint32_t)(pos >> 32)) << 1; pos += inc;
                const uint32_t b3 = ((uint32_t)(pos >> 32)) << 1; pos += inc;
                const int32_t s0[4] = {
                    (int32_t)fmod_load_i16(in + (size_t)b0 * 2u),
                    (int32_t)fmod_load_i16(in + (size_t)(b0 + 1u) * 2u),
                    (int32_t)fmod_load_i16(in + (size_t)b1 * 2u),
                    (int32_t)fmod_load_i16(in + (size_t)(b1 + 1u) * 2u),
                };
                const int32_t s1[4] = {
                    (int32_t)fmod_load_i16(in + (size_t)b2 * 2u),
                    (int32_t)fmod_load_i16(in + (size_t)(b2 + 1u) * 2u),
                    (int32_t)fmod_load_i16(in + (size_t)b3 * 2u),
                    (int32_t)fmod_load_i16(in + (size_t)(b3 + 1u) * 2u),
                };
                fmod_store_f32x4(out + 0, vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0)), v_scale));
                fmod_store_f32x4(out + 4, vmulq_f32(vcvtq_f32_s32(vld1q_s32(s1)), v_scale));
                out += 8;
            }
            i = n4 * 4u;
            *pos_ptr = pos;
        }
#endif
        for (; i < length; ++i) {
            const uint32_t b = ((uint32_t)(pos >> 32)) << 1;
            out[0] = (float)fmod_load_i16(in + (size_t)b * 2u) * FMOD_RESAMPLE_K_S16;
            out[1] = (float)fmod_load_i16(in + (size_t)(b + 1u) * 2u) * FMOD_RESAMPLE_K_S16;
            out += 2;
            pos += inc;
            *pos_ptr = pos;
        }
        return;
    }

    for (; i < length; ++i) {
        if (channels > 0) {
            const uint32_t base = (uint32_t)((uint32_t)(pos >> 32) * (uint32_t)channels);
            for (int32_t c = 0; c < channels; ++c) {
                out[c] = fmod_read_pcm_sample(in, format, base + (uint32_t)c, FMOD_RESAMPLE_K_S32);
            }
            out += channels;
        }
        pos += inc;
        *pos_ptr = pos;
    }
}

static ABI void native_fmod_resample_nointerp(float *out, uint32_t length, const uint8_t *in,
                                              int32_t format, uint64_t *pos_ptr,
                                              const uint64_t *inc_ptr, int32_t channels) {
    fmod_resample_nointerp_core(out, length, in, format, pos_ptr, inc_ptr, channels);
}

static void native_fmod_resample_nointerp_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const int32_t channels =
        (int32_t)fmod_load_u32((const uint8_t *)(uintptr_t)(regs->r[4] + 8u));
    fmod_resample_nointerp_core(
        (float *)(uintptr_t)regs->r[7], (uint32_t)regs->r[6],
        (const uint8_t *)(uintptr_t)regs->r[2], (int32_t)regs->r[1],
        (uint64_t *)(uintptr_t)regs->r[8], (const uint64_t *)(uintptr_t)regs->r[9],
        channels);
    regs->rip = fmod_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x0dc6700: FMOD Resampler_Linear (formats 1..5, 7th arg = channels)
 * Note: format==4 uses -2^-31 (0xb0000000) matching constants 0x4888518/0x4888540.
 *       format==2 ch==1/2 reuse Resampler_Linear_Int16_{Mono,Stereo}.
 * ============================================================================ */

static void fmod_resample_linear_core(float *out, uint32_t length, const uint8_t *in,
                                      int32_t format, uint64_t *pos_ptr,
                                      const uint64_t *inc_ptr, int32_t channels) {
    if (format < 1 || format > 5 || (int32_t)length <= 0) return;
    if (format == 2 && channels == 1) {
        fmod_resample_mono_s16_core(out, (int32_t)length, (const int16_t *)in, pos_ptr, inc_ptr);
        return;
    }
    if (format == 2 && channels == 2) {
        fmod_resample_stereo_s16_core(out, (int32_t)length, (const int16_t *)in, pos_ptr, inc_ptr);
        return;
    }

    uint64_t pos = *pos_ptr;
    const uint64_t inc = *inc_ptr;
    uint32_t i = 0u;

    if (channels == 1) {
#if BB_FMOD_NEON
        const uint32_t n4 = (uint32_t)((int32_t)length >> 2);
        if (n4 != 0u && (format == 1 || format == 4 || format == 5)) {
            const float32x4_t v_one = vdupq_n_f32(1.0f);
            for (uint32_t k = 0u; k < n4; ++k) {
                const uint64_t p0 = pos; pos += inc;
                const uint64_t p1 = pos; pos += inc;
                const uint64_t p2 = pos; pos += inc;
                const uint64_t p3 = pos; pos += inc;
                const float f_arr[4] = {
                    (float)(uint32_t)p0 * FMOD_RESAMPLE_K_FRAC32,
                    (float)(uint32_t)p1 * FMOD_RESAMPLE_K_FRAC32,
                    (float)(uint32_t)p2 * FMOD_RESAMPLE_K_FRAC32,
                    (float)(uint32_t)p3 * FMOD_RESAMPLE_K_FRAC32,
                };
                const float32x4_t frac = vld1q_f32(f_arr);
                const uint32_t i0 = (uint32_t)(p0 >> 32);
                const uint32_t i1 = (uint32_t)(p1 >> 32);
                const uint32_t i2 = (uint32_t)(p2 >> 32);
                const uint32_t i3 = (uint32_t)(p3 >> 32);
                float32x4_t s0, s1;
                if (format == 1) {
                    const float32x4_t vs = vdupq_n_f32(FMOD_RESAMPLE_K_S8);
                    const int32_t a0[4] = {
                        (int32_t)(int8_t)in[i0], (int32_t)(int8_t)in[i1],
                        (int32_t)(int8_t)in[i2], (int32_t)(int8_t)in[i3],
                    };
                    const int32_t a1[4] = {
                        (int32_t)(int8_t)in[(uint32_t)(i0 + 1u)],
                        (int32_t)(int8_t)in[(uint32_t)(i1 + 1u)],
                        (int32_t)(int8_t)in[(uint32_t)(i2 + 1u)],
                        (int32_t)(int8_t)in[(uint32_t)(i3 + 1u)],
                    };
                    s0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(a0)), vs);
                    s1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(a1)), vs);
                } else if (format == 4) {
                    const float32x4_t vs = vdupq_n_f32(FMOD_RESAMPLE_K_NEG_S32);
                    const int32_t a0[4] = {
                        fmod_load_i32(in + (size_t)i0 * 4u),
                        fmod_load_i32(in + (size_t)i1 * 4u),
                        fmod_load_i32(in + (size_t)i2 * 4u),
                        fmod_load_i32(in + (size_t)i3 * 4u),
                    };
                    const int32_t a1[4] = {
                        fmod_load_i32(in + (size_t)(uint32_t)(i0 + 1u) * 4u),
                        fmod_load_i32(in + (size_t)(uint32_t)(i1 + 1u) * 4u),
                        fmod_load_i32(in + (size_t)(uint32_t)(i2 + 1u) * 4u),
                        fmod_load_i32(in + (size_t)(uint32_t)(i3 + 1u) * 4u),
                    };
                    s0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(a0)), vs);
                    s1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(a1)), vs);
                } else {
                    const float a0[4] = {
                        fmod_load_f32(in + (size_t)i0 * 4u),
                        fmod_load_f32(in + (size_t)i1 * 4u),
                        fmod_load_f32(in + (size_t)i2 * 4u),
                        fmod_load_f32(in + (size_t)i3 * 4u),
                    };
                    const float a1[4] = {
                        fmod_load_f32(in + (size_t)(uint32_t)(i0 + 1u) * 4u),
                        fmod_load_f32(in + (size_t)(uint32_t)(i1 + 1u) * 4u),
                        fmod_load_f32(in + (size_t)(uint32_t)(i2 + 1u) * 4u),
                        fmod_load_f32(in + (size_t)(uint32_t)(i3 + 1u) * 4u),
                    };
                    s0 = vld1q_f32(a0);
                    s1 = vld1q_f32(a1);
                }
                const float32x4_t inv = vsubq_f32(v_one, frac);
                const float32x4_t lo = vmulq_f32(inv, s0);
                const float32x4_t hi = vmulq_f32(frac, s1);
                fmod_store_f32x4(out, vaddq_f32(lo, hi));
                out += 4;
            }
            i = n4 * 4u;
            *pos_ptr = pos;
        }
#endif
        for (; i < length; ++i) {
            const float frac = (float)(uint32_t)pos * FMOD_RESAMPLE_K_FRAC32;
            const float inv = 1.0f - frac;
            const uint32_t idx = (uint32_t)(pos >> 32);
            const float s0 = fmod_read_pcm_sample(in, format, idx, FMOD_RESAMPLE_K_NEG_S32);
            const float s1 =
                fmod_read_pcm_sample(in, format, (uint32_t)(idx + 1u), FMOD_RESAMPLE_K_NEG_S32);
            const float lo = inv * s0;
            const float hi = frac * s1;
            *out++ = lo + hi;
            pos += inc;
            *pos_ptr = pos;
        }
        return;
    }

    if (channels == 2 && format == 1) {
#if BB_FMOD_NEON
        const uint32_t n4 = (uint32_t)((int32_t)length >> 2);
        if (n4 != 0u) {
            const float32x4_t vs = vdupq_n_f32(FMOD_RESAMPLE_K_S8);
            const float32x4_t v_one = vdupq_n_f32(1.0f);
            for (uint32_t k = 0u; k < n4; ++k) {
                for (int pair = 0; pair < 2; ++pair) {
                    const uint64_t p0 = pos; pos += inc;
                    const uint64_t p1 = pos; pos += inc;
                    const float f0 = (float)(uint32_t)p0 * FMOD_RESAMPLE_K_FRAC32;
                    const float f1 = (float)(uint32_t)p1 * FMOD_RESAMPLE_K_FRAC32;
                    const float f_arr[4] = {f0, f0, f1, f1};
                    const float32x4_t frac = vld1q_f32(f_arr);
                    const uint32_t b0 = ((uint32_t)(p0 >> 32)) << 1;
                    const uint32_t b1 = ((uint32_t)(p1 >> 32)) << 1;
                    const int32_t a0[4] = {
                        (int32_t)(int8_t)in[b0], (int32_t)(int8_t)in[(uint32_t)(b0 + 1u)],
                        (int32_t)(int8_t)in[b1], (int32_t)(int8_t)in[(uint32_t)(b1 + 1u)],
                    };
                    const int32_t a1[4] = {
                        (int32_t)(int8_t)in[(uint32_t)(b0 + 2u)],
                        (int32_t)(int8_t)in[(uint32_t)(b0 + 3u)],
                        (int32_t)(int8_t)in[(uint32_t)(b1 + 2u)],
                        (int32_t)(int8_t)in[(uint32_t)(b1 + 3u)],
                    };
                    const float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(a0)), vs);
                    const float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(a1)), vs);
                    const float32x4_t inv = vsubq_f32(v_one, frac);
                    const float32x4_t lo = vmulq_f32(inv, s0);
                    const float32x4_t hi = vmulq_f32(frac, s1);
                    fmod_store_f32x4(out, vaddq_f32(lo, hi));
                    out += 4;
                }
            }
            i = n4 * 4u;
            *pos_ptr = pos;
        }
#endif
        for (; i < length; ++i) {
            const float frac = (float)(uint32_t)pos * FMOD_RESAMPLE_K_FRAC32;
            const float inv = 1.0f - frac;
            const uint32_t b = ((uint32_t)(pos >> 32)) << 1;
            const float s0l = (float)(int8_t)in[b] * FMOD_RESAMPLE_K_S8;
            const float s0r = (float)(int8_t)in[(uint32_t)(b + 1u)] * FMOD_RESAMPLE_K_S8;
            const float s1l = (float)(int8_t)in[(uint32_t)(b + 2u)] * FMOD_RESAMPLE_K_S8;
            const float s1r = (float)(int8_t)in[(uint32_t)(b + 3u)] * FMOD_RESAMPLE_K_S8;
            const float lo_l = inv * s0l;
            const float hi_l = frac * s1l;
            const float lo_r = inv * s0r;
            const float hi_r = frac * s1r;
            out[0] = lo_l + hi_l;
            out[1] = lo_r + hi_r;
            out += 2;
            pos += inc;
            *pos_ptr = pos;
        }
        return;
    }

    for (; i < length; ++i) {
        if (channels > 0) {
            const float frac = (float)(uint32_t)pos * FMOD_RESAMPLE_K_FRAC32;
            const float inv = 1.0f - frac;
            const uint32_t frame = (uint32_t)(pos >> 32);
            const uint32_t base0 = (uint32_t)(frame * (uint32_t)channels);
            const uint32_t base1 = (uint32_t)((uint32_t)(frame + 1u) * (uint32_t)channels);
            for (int32_t c = 0; c < channels; ++c) {
                const float s0 = fmod_read_pcm_sample(in, format, base0 + (uint32_t)c,
                                                      FMOD_RESAMPLE_K_NEG_S32);
                const float s1 = fmod_read_pcm_sample(in, format, base1 + (uint32_t)c,
                                                      FMOD_RESAMPLE_K_NEG_S32);
                const float lo = inv * s0;
                const float hi = frac * s1;
                out[c] = lo + hi;
            }
            out += channels;
        }
        pos += inc;
        *pos_ptr = pos;
    }
}

static ABI void native_fmod_resample_linear(float *out, uint32_t length, const uint8_t *in,
                                            int32_t format, uint64_t *pos_ptr,
                                            const uint64_t *inc_ptr, int32_t channels) {
    fmod_resample_linear_core(out, length, in, format, pos_ptr, inc_ptr, channels);
}

static void native_fmod_resample_linear_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const int32_t channels =
        (int32_t)fmod_load_u32((const uint8_t *)(uintptr_t)(regs->r[4] + 8u));
    fmod_resample_linear_core(
        (float *)(uintptr_t)regs->r[7], (uint32_t)regs->r[6],
        (const uint8_t *)(uintptr_t)regs->r[2], (int32_t)regs->r[1],
        (uint64_t *)(uintptr_t)regs->r[8], (const uint64_t *)(uintptr_t)regs->r[9],
        channels);
    regs->rip = fmod_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x0d81a40: FMOD Limiter / Envelope DSP (exact SSE op order)
 * ============================================================================ */

static inline float fmod_lim_abs(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    u &= 0x7fffffffu;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline float fmod_lim_vmaxss(float a, float b) {
    return (a > b) ? a : b;
}

static int32_t fmod_limiter_core(uint8_t *self, const float *in, float *out,
                                 uint32_t frames, int32_t channels) {
    if (in == NULL || channels <= 0) return 0;
    const uint32_t chan_mask = (uint32_t)fmod_load_u16(self + 0x48u);
    const uint32_t full_mask =
        (channels >= 32) ? 0xffffffffu : ((1u << (uint32_t)channels) - 1u);
    const uint32_t active_mask = chan_mask & full_mask;
    if (active_mask == 0u) {
        const size_t bytes = (size_t)((int64_t)channels * (int64_t)frames) * sizeof(float);
        memcpy(out, in, bytes);
        return 0;
    }

    const float release_delta = fmod_load_f32(self + 0x1d8u);
    const float attack_coeff = fmod_load_f32(self + 0x1e0u);
    const float release_coeff = fmod_load_f32(self + 0x1e8u);
    const float inv_thresh = 1.0f / fmod_load_f32(self + 0x1f0u);
    const float makeup_gain = fmod_load_f32(self + 0x1f8u);

    if (active_mask != full_mask) {
        for (uint32_t f = 0u; f < frames; ++f) {
            const float *fin = in + (size_t)(uint32_t)(f * (uint32_t)channels);
            float *fout = out + (size_t)(uint32_t)(f * (uint32_t)channels);
            float peak = fmod_load_f32(self + 0x200u) - release_delta;
            fmod_store_f32(self + 0x200u, peak);
            float max_in = 0.0f;
            for (int32_t c = 0; c < channels; ++c) {
                if ((chan_mask & (1u << ((uint32_t)c & 31u))) != 0u) {
                    const float a = fmod_lim_abs(fin[c]);
                    if (a > peak) {
                        peak = a;
                        fmod_store_f32(self + 0x200u, peak);
                    }
                    if (peak > max_in) {
                        max_in = peak;
                    }
                }
            }
            const float scaled = inv_thresh * max_in;
            const float prev_env = fmod_load_f32(self + 0x1fcu);
            const float diff = prev_env - scaled;
            const float coeff = (1.0f < scaled) ? attack_coeff : release_coeff;
            const float env = scaled + (coeff * diff);
            fmod_store_f32(self + 0x1fcu, env);
            if (env > 1.0f) {
                for (int32_t c = 0; c < channels; ++c) {
                    float v = fin[c];
                    if ((chan_mask & (1u << ((uint32_t)c & 31u))) != 0u) {
                        v = (makeup_gain * v) / env;
                    }
                    fout[c] = v;
                }
            } else {
                for (int32_t c = 0; c < channels; ++c) {
                    float v = fin[c];
                    if ((chan_mask & (1u << ((uint32_t)c & 31u))) != 0u) {
                        v = makeup_gain * v;
                    }
                    fout[c] = v;
                }
            }
        }
        return 0;
    }

    if (channels == 1) {
        float env = fmod_load_f32(self + 0x1fcu);
        float peak = fmod_load_f32(self + 0x200u);
        for (uint32_t f = 0u; f < frames; ++f) {
            const float decayed = peak - release_delta;
            const float s0 = in[f];
            peak = fmod_lim_vmaxss(fmod_lim_abs(s0), decayed);
            const float scaled = inv_thresh * peak;
            const float coeff = (1.0f < scaled) ? attack_coeff : release_coeff;
            env = scaled + ((env - scaled) * coeff);
            const float gain = (env > 1.0f) ? (makeup_gain / env) : makeup_gain;
            out[f] = gain * s0;
        }
        fmod_store_f32(self + 0x200u, peak);
        fmod_store_f32(self + 0x1fcu, env);
        return 0;
    }

    if (channels == 2) {
        float env = fmod_load_f32(self + 0x1fcu);
        float peak = fmod_load_f32(self + 0x200u);
        for (uint32_t f = 0u; f < frames; ++f) {
            const float decayed = peak - release_delta;
            const float s0 = in[0];
            const float s1 = in[1];
            const float p0 = fmod_lim_vmaxss(fmod_lim_abs(s0), decayed);
            peak = fmod_lim_vmaxss(fmod_lim_abs(s1), p0);
            const float scaled = inv_thresh * peak;
            const float coeff = (1.0f < scaled) ? attack_coeff : release_coeff;
            env = scaled + ((env - scaled) * coeff);
            const float gain = (env > 1.0f) ? (makeup_gain / env) : makeup_gain;
            out[0] = gain * s0;
            out[1] = gain * s1;
            in += 2;
            out += 2;
        }
        fmod_store_f32(self + 0x200u, peak);
        fmod_store_f32(self + 0x1fcu, env);
        return 0;
    }

    if (channels == 6) {
        float env = fmod_load_f32(self + 0x1fcu);
        float peak = fmod_load_f32(self + 0x200u);
        for (uint32_t f = 0u; f < frames; ++f) {
            peak = peak - release_delta;
            const float s0 = in[0];
            const float s1 = in[1];
            peak = fmod_lim_vmaxss(fmod_lim_abs(s0), peak);
            peak = fmod_lim_vmaxss(fmod_lim_abs(s1), peak);
            peak = fmod_lim_vmaxss(fmod_lim_abs(in[2]), peak);
            peak = fmod_lim_vmaxss(fmod_lim_abs(in[3]), peak);
            peak = fmod_lim_vmaxss(fmod_lim_abs(in[4]), peak);
            peak = fmod_lim_vmaxss(fmod_lim_abs(in[5]), peak);
            const float scaled = inv_thresh * peak;
            const float coeff = (1.0f < scaled) ? attack_coeff : release_coeff;
            env = scaled + ((env - scaled) * coeff);
            const float gain = (env > 1.0f) ? (makeup_gain / env) : makeup_gain;
            out[0] = gain * s0;
            out[1] = gain * in[1];
            out[2] = gain * in[2];
            out[3] = gain * in[3];
            out[4] = gain * in[4];
            out[5] = gain * in[5];
            in += 6;
            out += 6;
        }
        fmod_store_f32(self + 0x200u, peak);
        fmod_store_f32(self + 0x1fcu, env);
        return 0;
    }

    for (uint32_t f = 0u; f < frames; ++f) {
        const float *fin = in + (size_t)(uint32_t)(f * (uint32_t)channels);
        float *fout = out + (size_t)(uint32_t)(f * (uint32_t)channels);
        float peak = fmod_load_f32(self + 0x200u) - release_delta;
        fmod_store_f32(self + 0x200u, peak);
        float max_in = 0.0f;
        for (int32_t c = 0; c < channels; ++c) {
            const float a = fmod_lim_abs(fin[c]);
            if (a > peak) {
                peak = a;
                fmod_store_f32(self + 0x200u, peak);
            }
            max_in = fmod_lim_vmaxss(peak, max_in);
        }
        const float scaled = inv_thresh * max_in;
        const float prev_env = fmod_load_f32(self + 0x1fcu);
        const float diff = prev_env - scaled;
        const float coeff = (1.0f < scaled) ? attack_coeff : release_coeff;
        const float env = scaled + (coeff * diff);
        fmod_store_f32(self + 0x1fcu, env);
        if (env > 1.0f) {
            for (int32_t c = 0; c < channels; ++c) {
                fout[c] = (makeup_gain * fin[c]) / env;
            }
        } else {
            for (int32_t c = 0; c < channels; ++c) {
                fout[c] = makeup_gain * fin[c];
            }
        }
    }
    return 0;
}

static ABI int32_t native_fmod_limiter(void *self_ptr, const float *in, float *out,
                                       uint32_t frames, int32_t channels) {
    return fmod_limiter_core((uint8_t *)self_ptr, in, out, frames, channels);
}

static void native_fmod_limiter_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)(uint32_t)fmod_limiter_core(
        (uint8_t *)(uintptr_t)regs->r[7], (const float *)(uintptr_t)regs->r[6],
        (float *)(uintptr_t)regs->r[2], (uint32_t)regs->r[1], (int32_t)regs->r[8]);
    regs->rip = fmod_pop_ret_rc(regs);
}

/* ============================================================================
 * 0xd8ad50: FMOD::DSPFlange::process
 * ============================================================================ */

static inline uint32_t fmod_flange_f32_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline int32_t fmod_flange_cvttss2si(float v) {
    if (!(v >= -2147483648.0f && v < 2147483648.0f)) return (int32_t)0x80000000u;
    return (int32_t)v;
}

static int32_t fmod_flange_core(uint8_t *self, const float *in, float *out,
                                uint32_t length, int32_t in_ch, int32_t out_ch) {
    const uint32_t buf_len = fmod_load_u32(self + 0x208u);
    if (!in) return 0;

    const uint16_t mask = fmod_load_u16(self + 0x48u);
    const uint32_t chm = (1u << ((uint32_t)in_ch & 31u)) - 1u;
    if ((mask & chm) == 0u) {
        const size_t bytes = (size_t)((int64_t)in_ch * (int64_t)(uint64_t)length) * 4u;
        memcpy(out, in, bytes);
        return 0;
    }

    const float last_depth = fmod_load_f32(self + 0x1d8u);
    const float depth = fmod_load_f32(self + 0x1dcu);
    const float last_dry = fmod_load_f32(self + 0x1e0u);
    const float dry = fmod_load_f32(self + 0x1e4u);
    const float last_wet = fmod_load_f32(self + 0x1e8u);
    const float wet = fmod_load_f32(self + 0x1ecu);
    const float last_rate = fmod_load_f32(self + 0x1f0u);
    const float rate = fmod_load_f32(self + 0x1f4u);

    const int depth_neq = fmod_ordered_neq(last_depth, depth);
    if (depth_neq || fmod_ordered_neq(last_dry, dry) ||
        fmod_ordered_neq(last_wet, wet) || fmod_ordered_neq(last_rate, rate)) {
        fmod_store_f32(self + 0x1d8u, depth);
        fmod_store_f32(self + 0x1e0u, dry);
        fmod_store_f32(self + 0x1e8u, wet);
        fmod_store_f32(self + 0x1f0u, rate);
        const int32_t sr = fmod_load_i32(self + 0x224u);
        if (depth_neq) {
            const float fsr = (float)sr;
            const float d_samp = (((depth * 40.0f) * fsr) * depth) * 0.0005000000237487257f;
            fmod_store_f32(self + 0x21cu, d_samp);
            if (!(d_samp >= 4.0f)) {
                fmod_store_f32(self + 0x21cu, 4.0f);
            }
        }
        fmod_store_f32(self + 0x218u, rate / (float)sr);
    }

    if (length == 0u) return 0;

    if (buf_len == 0u) {
        return 0;
    }

    const float fbuf_len = (float)buf_len;
    const float k_to_s16 = 16384.0f;
    const float k_from_s16 = 6.103515625e-5f; /* 2^-14 */
    const float k_slew = 0.015625f;           /* 2^-6 */
    const float k_lut_scale = 32768.0f;

    while (length != 0u) {
        uint32_t pos = fmod_load_u32(self + 0x210u);
        if (pos >= buf_len) {
            pos %= buf_len;
        }
        const uint32_t end_pos = pos + length;
        const uint32_t chunk = (end_pos <= buf_len) ? length : (buf_len - pos);
        const uint32_t in_samples = chunk * (uint32_t)in_ch;

        if (in_samples != 0u) {
            int16_t *const ring = (int16_t *)(uintptr_t)fmod_load_u64(self + 0x200u);
            uint32_t dst_idx = (uint32_t)in_ch * pos;
            for (uint32_t i = 0u; i < in_samples; ++i) {
                ring[dst_idx + i] = (int16_t)fmod_flange_cvttss2si(in[i] * k_to_s16);
            }
        }

        if (chunk != 0u) {
            uint32_t base_sample = 0u;
            for (uint32_t f = 0u; f < chunk; ++f) {
                const float td = fmod_load_f32(self + 0x21cu);
                float cd = fmod_load_f32(self + 0x220u);
                if ((td - k_slew) > cd) {
                    cd = cd + k_slew;
                } else if (cd > (td + k_slew)) {
                    cd = cd - k_slew;
                } else {
                    cd = td;
                }
                fmod_store_f32(self + 0x220u, cd);

                const float phase = fmod_load_f32(self + 0x214u);
                const int32_t raw_idx = fmod_flange_cvttss2si(k_lut_scale * phase);
                const uint32_t abs_idx = (raw_idx < 0)
                    ? (uint32_t)(0u - (uint32_t)raw_idx)
                    : (uint32_t)raw_idx;
                const uint32_t idx = abs_idx & 0x7fffu;
                float lfo = 0.0f;
                switch (idx >> 13) {
                case 0u:
                    lfo = fmod_load_f32(self + 0x228u + (size_t)idx * 4u);
                    break;
                case 1u:
                    lfo = fmod_bits_f32(
                        fmod_flange_f32_bits(
                            fmod_load_f32(self + 0x228u + (size_t)(0x3fffu - idx) * 4u)) ^
                        0x80000000u);
                    break;
                case 2u:
                    lfo = fmod_bits_f32(
                        fmod_flange_f32_bits(
                            fmod_load_f32(self + 0x228u + (size_t)(idx - 0x4000u) * 4u)) ^
                        0x80000000u);
                    break;
                case 3u:
                    lfo = fmod_load_f32(self + 0x228u + (size_t)(idx ^ 0x7fffu) * 4u);
                    break;
                default:
                    break;
                }

                const float mod = (((1.0f + lfo) * 0.5f) * cd) - cd;
                float d0 = ((float)pos + mod) + (float)f;
                if (!(d0 >= 0.0f)) {
                    d0 = d0 + fbuf_len;
                } else if (d0 >= fbuf_len) {
                    d0 = d0 - fbuf_len;
                }
                float d1 = 1.0f + d0;
                if (!(d1 >= 0.0f)) {
                    d1 = d1 + fbuf_len;
                } else if (d1 >= fbuf_len) {
                    d1 = d1 - fbuf_len;
                }

                if (in_ch > 0) {
                    const int32_t i0 = fmod_flange_cvttss2si(d0);
                    const float frac = d0 - (float)i0;
                    const float inv_frac = 1.0f - frac;
                    const int32_t i1 = fmod_flange_cvttss2si(d1);
                    const uint16_t m = fmod_load_u16(self + 0x48u);
                    const int16_t *const ring =
                        (const int16_t *)(uintptr_t)fmod_load_u64(self + 0x200u);
                    const int16_t *const p0 = ring + ((int64_t)(i0 * in_ch));
                    const int16_t *const p1 = ring + ((int64_t)(i1 * in_ch));
                    const float dry_g = fmod_load_f32(self + 0x1e0u);
                    const float wet_g = fmod_load_f32(self + 0x1e8u);
                    for (int32_t c = 0; c < in_ch; ++c) {
                        const uint32_t sidx = base_sample + (uint32_t)c;
                        const float x = in[sidx];
                        if (((m >> c) & 1u) == 0u) {
                            out[sidx] = x;
                        } else {
                            const float s0 = ((float)p0[c] * k_from_s16) * inv_frac;
                            const float s1 = ((float)p1[c] * k_from_s16) * frac;
                            const float delayed = s0 + s1;
                            out[sidx] = (x * dry_g) + (wet_g * delayed);
                        }
                    }
                }

                float next_phase = fmod_load_f32(self + 0x214u) + fmod_load_f32(self + 0x218u);
                if (next_phase > 1.0f) {
                    next_phase = next_phase - 1.0f;
                }
                fmod_store_f32(self + 0x214u, next_phase);
                base_sample += (uint32_t)in_ch;
            }
        }

        pos += chunk;
        if (pos >= buf_len) pos = 0u;
        fmod_store_u32(self + 0x210u, pos);
        in += in_samples;
        out += chunk * (uint32_t)out_ch;
        length -= chunk;
    }

    return 0;
}

static ABI int32_t native_fmod_flange(void *self_ptr, const float *in, float *out,
                                      uint32_t length, int32_t in_ch, int32_t out_ch) {
    return fmod_flange_core((uint8_t *)self_ptr, in, out, length, in_ch, out_ch);
}

static void native_fmod_flange_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)(uint32_t)fmod_flange_core(
        (uint8_t *)(uintptr_t)regs->r[7], (const float *)(uintptr_t)regs->r[6],
        (float *)(uintptr_t)regs->r[2], (uint32_t)regs->r[1],
        (int32_t)regs->r[8], (int32_t)regs->r[9]);
    regs->rip = fmod_pop_ret_rc(regs);
}

/* VUCOMISS uses opposite operand orders across the overlap windows.
 * Unordered selects the positive endpoint only in the leading window. */
static inline int16_t pcm_sample(float x, int leading) {
    if (x < -1.0f) return -32767;
    if (!(x < 1.0f)) return leading || x >= 1.0f ? 32767 : -32767;
    return (int16_t)(x * 32767.0f);
}

#if BB_FMOD_NEON
static inline float32x4_t pcm_reverse(const float *end) {
    float32x4_t pairs = vrev64q_f32(vld1q_f32(end - 4));
    return vextq_f32(pairs, pairs, 2);
}

static inline void pcm_store4(int16_t *dst, float32x4_t x, int leading) {
    /* Clang can fold floating-point select into FMINNM, which quiets
     * signaling NaNs instead of selecting the numeric operand. */
    const float32x4_t lo = vdupq_n_f32(-1), hi = vdupq_n_f32(1);
    const uint32x4_t mag = vreinterpretq_u32_f32(vabsq_f32(x));
    x = vbslq_f32(vcgtq_u32(mag, vdupq_n_u32(0x7f800000u)), leading ? hi : lo, x);
    x = vmaxq_f32(lo, vminq_f32(hi, x));
    vst1_s16(dst, vmovn_s32(vcvtq_s32_f32(vmulq_n_f32(x, 32767.f))));
}

static inline int pcm_separate(const int16_t *dst, const float *src, int32_t n) {
    return (uintptr_t)dst + 2ull*n <= (uintptr_t)src ||
           (uintptr_t)src + 4ull*n <= (uintptr_t)dst;
}
#endif

/* Arguments nine and ten occupy separate eight-byte guest stack slots. */
static ABI uint32_t native_overlap_pcm(int16_t *dst, const float *left, const float *right,
                                       const float *prev, const float *next, int32_t stride,
                                       int32_t lead, int32_t add, uint64_t sub, uint64_t tail) {
    int32_t subtract = (int32_t)sub, last = (int32_t)tail;
#if BB_FMOD_NEON
    if (stride == 1 && lead >= 4 && pcm_separate(dst, prev - lead, lead)) {
        for (; lead >= 4; lead -= 4, dst += 4, prev -= 4)
            pcm_store4(dst, pcm_reverse(prev), 1);
    }
#endif
    for (int i = 0; i < lead; ++i, dst += stride)
        *dst = pcm_sample(*--prev, 1);
#if BB_FMOD_NEON
    if (stride == 1 && add >= 4 && pcm_separate(dst, left - add, add) &&
        pcm_separate(dst, prev - add, add) && pcm_separate(dst, next, add) &&
        pcm_separate(dst, right, add)) {
        for (; add >= 4; add -= 4, dst += 4, left -= 4, prev -= 4, next += 4, right += 4) {
            float32x4_t a = vmulq_f32(pcm_reverse(left), pcm_reverse(prev));
            float32x4_t b = vmulq_f32(vld1q_f32(next), vld1q_f32(right));
            pcm_store4(dst, vaddq_f32(a, b), 0);
        }
    }
#endif
    for (int i = 0; i < add; ++i, dst += stride) {
        float x = *--left * *--prev + *next++ * *right++;
        *dst = pcm_sample(x, 0);
    }
#if BB_FMOD_NEON
    if (stride == 1 && subtract >= 4 && pcm_separate(dst, left - subtract, subtract) &&
        pcm_separate(dst, prev, subtract) && pcm_separate(dst, next - subtract, subtract) &&
        pcm_separate(dst, right, subtract)) {
        for (; subtract >= 4; subtract -= 4, dst += 4, left -= 4, prev += 4, next -= 4, right += 4) {
            float32x4_t a = vmulq_f32(pcm_reverse(left), vld1q_f32(prev));
            float32x4_t b = vmulq_f32(pcm_reverse(next), vld1q_f32(right));
            pcm_store4(dst, vsubq_f32(a, b), 0);
        }
    }
#endif
    for (int i = 0; i < subtract; ++i, dst += stride) {
        float x = *--left * *prev++ - *--next * *right++;
        *dst = pcm_sample(x, 0);
    }
#if BB_FMOD_NEON
    if (stride == 1 && last >= 4 && pcm_separate(dst, next - last, last)) {
        for (; last >= 4; last -= 4, dst += 4, next -= 4)
            pcm_store4(dst, vnegq_f32(pcm_reverse(next)), 0);
    }
#endif
    for (int i = 0; i < last; ++i, dst += stride)
        *dst = pcm_sample(-*--next, 0);
    return (int32_t)tail > 0 ? 0 : (uint32_t)tail;
}

static void native_overlap_pcm_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint8_t *sp = (const uint8_t *)regs->r[4];
    regs->r[0] = native_overlap_pcm((int16_t *)regs->r[7], (const float *)regs->r[6],
        (const float *)regs->r[2], (const float *)regs->r[1], (const float *)regs->r[8],
        (int32_t)regs->r[9], fmod_load_i32(sp + 8), fmod_load_i32(sp + 16),
        fmod_load_u64(sp + 24), fmod_load_u64(sp + 32));
    regs->rip = fmod_pop_ret_rc(regs);
}

static const float *floor_gain;

/* Vorbis floor curve. Flagged points are skipped. Integer division truncates
 * toward zero and the remainder accumulates over the full, unclipped span. */
static ABI uint32_t native_floor_curve(const uint8_t *state, const uint8_t *floor_data,
                                       const int32_t *values, float *samples) {
    const uint8_t *config = (const uint8_t *)fmod_load_u64(state);
    const uint8_t *sizes = (const uint8_t *)fmod_load_u64(config + 0x30);
    const int32_t n = (int32_t)((int64_t)fmod_load_u64(sizes + 8*fmod_load_u64(state + 0x30)) / 2);
    if (!values) {
        memset(samples, 0, (size_t)n * sizeof(float));
        return 0;
    }
    const int count = fmod_load_i32(floor_data + 0x34);
    const int mult = fmod_load_i32(floor_data + 0x38);
    int x = 0, y = values[0] * mult;
    if (count >= 2) {
        const int8_t *order = (const int8_t *)fmod_load_u64(floor_data + 0x18);
        const uint16_t *pos = (const uint16_t *)fmod_load_u64(floor_data + 0x10);
        for (int i = 1; i < count; ++i) {
            const int k = order[i];
            if ((uint32_t)values[k] > 0x7fff) continue;
            const int end = pos[k], target = values[k] * mult;
            const int span = end - x, delta = target - y;
            if (span > 0 && x < n) {
                const int step = delta / span, rem = abs(delta % span);
                int err = 0;
                for (; x < end && x < n; ++x) {
                    samples[x] = floor_gain[y] * samples[x];
                    y += step;
                    err += rem;
                    if (err >= span) {
                        err -= span;
                        y += delta < 0 ? -1 : 1;
                    }
                }
            }
            x = end;
            y = target;
        }
    }
    if (x < n) {
        const float gain = floor_gain[y];
#if BB_FMOD_NEON
        for (; n - x >= 4; x += 4)
            vst1q_f32(samples + x, vmulq_n_f32(vld1q_f32(samples + x), gain));
#endif
        for (; x < n; ++x) samples[x] = gain * samples[x];
    }
    return 1;
}

static void native_floor_curve_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = native_floor_curve((const uint8_t *)regs->r[7], (const uint8_t *)regs->r[6],
                                    (const int32_t *)regs->r[2], (float *)regs->r[1]);
    regs->rip = fmod_pop_ret_rc(regs);
}

static int install_one(uint64_t image_base, uint32_t offset, uint32_t size,
                       uint64_t expected_hash, const void *native_fn, BbNativeRc rc_fn) {
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + offset);
    if (fnv1a_64(code, size) != expected_hash) return 0;
    bbcpu_set_native(image_base + offset, native_fn);
    if (rc_fn) bbcpu_set_native_rc(image_base + offset, rc_fn);
    bbcpu_recomp_exclude(image_base + offset, size);
    return 1;
}

void runtime_fmod_native_load(uint64_t image_base) {
    const char *env = getenv("BB_NATIVE_FMOD");
    if (!(env && *env == '1')) return;
    if (!bbcpu_enabled()) return;

    const int pcm = install_one(image_base, 0xe11940, 0x319, 0xb6dcf491fc9d00b8ull,
                                (const void *)native_overlap_pcm, native_overlap_pcm_rc);
    const int curve = install_one(image_base, 0xe2b5c0, 0x2e4, 0x4559f20fa24dda61ull,
                                  (const void *)native_floor_curve, native_floor_curve_rc);
    if (curve) floor_gain = (const float *)(image_base + 0x472a400);
    if (!pcm) printf("FMOD: unexpected overlap PCM code, left to the game\n");
    if (!curve) printf("FMOD: unexpected floor curve code, left to the game\n");
    const int g0 = install_one(image_base, FMOD_DC54A0_OFFSET, FMOD_DC54A0_SIZE, FMOD_DC54A0_FNV1A,
                               (const void *)native_fmod_dc54a0, native_fmod_dc54a0_rc);
    const int g1 = install_one(image_base, FMOD_DC5560_OFFSET, FMOD_DC5560_SIZE, FMOD_DC5560_FNV1A,
                               (const void *)native_fmod_dc5560, native_fmod_dc5560_rc);
    const int g2 = install_one(image_base, FMOD_DC5610_OFFSET, FMOD_DC5610_SIZE, FMOD_DC5610_FNV1A,
                               (const void *)native_fmod_dc5610, native_fmod_dc5610_rc);
    const int g3 = install_one(image_base, FMOD_DC5750_OFFSET, FMOD_DC5750_SIZE, FMOD_DC5750_FNV1A,
                               (const void *)native_fmod_dc5750, native_fmod_dc5750_rc);
    const int g4 = install_one(image_base, FMOD_DC5870_OFFSET, FMOD_DC5870_SIZE, FMOD_DC5870_FNV1A,
                               (const void *)native_fmod_dc5870, native_fmod_dc5870_rc);
    const int g5 = install_one(image_base, FMOD_DC5990_OFFSET, FMOD_DC5990_SIZE, FMOD_DC5990_FNV1A,
                               (const void *)native_fmod_dc5990, native_fmod_dc5990_rc);
    const int g6 = install_one(image_base, FMOD_DC5AF0_OFFSET, FMOD_DC5AF0_SIZE, FMOD_DC5AF0_FNV1A,
                               (const void *)native_fmod_dc5af0, native_fmod_dc5af0_rc);
    const int mr = install_one(image_base, FMOD_MIX_RAMP_OFFSET, FMOD_MIX_RAMP_SIZE,
                               FMOD_MIX_RAMP_FNV1A, (const void *)native_fmod_mix_ramp,
                               native_fmod_mix_ramp_rc);
    const int mm = install_one(image_base, FMOD_MIX_MATRIX_OFFSET, FMOD_MIX_MATRIX_SIZE,
                               FMOD_MIX_MATRIX_FNV1A, (const void *)native_fmod_mix_matrix,
                               native_fmod_mix_matrix_rc);
    const int lp = install_one(image_base, FMOD_LOWPASS_OFFSET, FMOD_LOWPASS_SIZE,
                               FMOD_LOWPASS_FNV1A, (const void *)native_fmod_lowpass,
                               native_fmod_lowpass_rc);
    if (lp) {
        g_denorm_bias_ptr = (uint32_t *)(uintptr_t)(image_base + FMOD_DENORM_BIAS_OFFSET);
    }
    const int ec = install_one(image_base, FMOD_ECHO_OFFSET, FMOD_ECHO_SIZE, FMOD_ECHO_FNV1A,
                               (const void *)native_fmod_echo, native_fmod_echo_rc);
    const int rm = install_one(image_base, FMOD_RESAMPLE_MONO_S16_OFFSET,
                               FMOD_RESAMPLE_MONO_S16_SIZE, FMOD_RESAMPLE_MONO_S16_FNV1A,
                               (const void *)native_fmod_resample_mono_s16,
                               native_fmod_resample_mono_s16_rc);
    const int rs = install_one(image_base, FMOD_RESAMPLE_STEREO_S16_OFFSET,
                               FMOD_RESAMPLE_STEREO_S16_SIZE, FMOD_RESAMPLE_STEREO_S16_FNV1A,
                               (const void *)native_fmod_resample_stereo_s16,
                               native_fmod_resample_stereo_s16_rc);
    const int ni = install_one(image_base, FMOD_RESAMPLE_NOINTERP_OFFSET,
                               FMOD_RESAMPLE_NOINTERP_SIZE, FMOD_RESAMPLE_NOINTERP_FNV1A,
                               (const void *)native_fmod_resample_nointerp,
                               native_fmod_resample_nointerp_rc);
    const int lm = install_one(image_base, FMOD_LIMITER_OFFSET,
                               FMOD_LIMITER_SIZE, FMOD_LIMITER_FNV1A,
                               (const void *)native_fmod_limiter,
                               native_fmod_limiter_rc);
    const int rl = install_one(image_base, FMOD_RESAMPLE_LINEAR_OFFSET,
                               FMOD_RESAMPLE_LINEAR_SIZE, FMOD_RESAMPLE_LINEAR_FNV1A,
                               (const void *)native_fmod_resample_linear,
                               native_fmod_resample_linear_rc);
    const int fs = install_one(image_base, FMOD_FREESLOT_OFFSET,
                               FMOD_FREESLOT_SIZE, FMOD_FREESLOT_FNV1A,
                               (const void *)native_fmod_freeslot,
                               native_fmod_freeslot_rc);
    const int fl = install_one(image_base, FMOD_FLANGE_OFFSET,
                               FMOD_FLANGE_SIZE, FMOD_FLANGE_FNV1A,
                               (const void *)native_fmod_flange,
                               native_fmod_flange_rc);

    int rev = 0;
    const uint8_t *rev_code = (const uint8_t *)(uintptr_t)(image_base + FMOD_SFX_REVERB_OFFSET);
    const uint8_t *rev_helper = (const uint8_t *)(uintptr_t)(image_base + FMOD_DOWNMIX_OFFSET);
    if (fnv1a_64(rev_code, FMOD_SFX_REVERB_SIZE) == FMOD_SFX_REVERB_FNV1A &&
        fnv1a_64(rev_helper, FMOD_DOWNMIX_SIZE) == FMOD_DOWNMIX_FNV1A) {
        bbcpu_set_native(image_base + FMOD_SFX_REVERB_OFFSET, (const void *)native_fmod_sfx_reverb);
        bbcpu_recomp_exclude(image_base + FMOD_SFX_REVERB_OFFSET, FMOD_SFX_REVERB_SIZE);
        rev = 1;
    }

    if (!g0 || !g1 || !g2 || !g3 || !g4 || !g5 || !g6) {
        printf("FMOD: unexpected dc5* helper code (%d/%d/%d/%d/%d/%d/%d), left to the game\n",
               g0, g1, g2, g3, g4, g5, g6);
    }
    if (!mr) printf("FMOD: unexpected MixRamp (0xd84120) code, left to the game\n");
    if (!mm) printf("FMOD: unexpected MixMatrix (0xd82910) code, left to the game\n");
    if (!lp) printf("FMOD: unexpected Lowpass (0xd921e0) code, left to the game\n");
    if (!ec) printf("FMOD: unexpected Echo (0xd88290) code, left to the game\n");
    if (!rm) printf("FMOD: unexpected ResampleMonoS16 (0xdc7480) code, left to the game\n");
    if (!rs) printf("FMOD: unexpected ResampleStereoS16 (0xdc7720) code, left to the game\n");
    if (!ni) printf("FMOD: unexpected ResampleNoInterp (0xd9b6e0) code, left to the game\n");
    if (!lm) printf("FMOD: unexpected Limiter (0xd81a40) code, left to the game\n");
    if (!rl) printf("FMOD: unexpected ResampleLinear (0xdc6700) code, left to the game\n");
    if (!fs) printf("FMOD: unexpected FreeSlotScan (0xd22a30) code, left to the game\n");
    if (!fl) printf("FMOD: unexpected DSPFlange (0xd8ad50) code, left to the game\n");
    if (!rev) printf("FMOD: unexpected SFXReverb (0xe106d0) code, left to the game\n");

    const int total = g0 + g1 + g2 + g3 + g4 + g5 + g6 + mr + mm + lp + ec + rev + rm + rs +
                      ni + lm + rl + fs + fl + pcm + curve;
    if (total > 0) {
        printf("FMOD: %d of 21 native kernels enabled "
               "(dc5=%d/%d/%d/%d/%d/%d/%d, mixRamp=%d, mixMatrix=%d, lowpass=%d, echo=%d, "
               "reverb=%d, resampM=%d, resampS=%d, noInterp=%d, limiter=%d, linear=%d, "
               "freeSlot=%d, flange=%d, pcm=%d, floor=%d)\n",
               total, g0, g1, g2, g3, g4, g5, g6, mr, mm, lp, ec, rev, rm, rs, ni, lm, rl,
               fs, fl, pcm, curve);
    }
}

#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
void runtime_fmod_native_set_floor_gain(const float *ptr) { floor_gain = ptr; }

void runtime_fmod_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                        uint64_t *out_offsets, size_t *out_sizes,
                                        int max_count, int *out_count) {
    struct Entry {
        uint64_t offset;
        size_t size;
        const void *native_fn;
        BbNativeRc rc_fn;
    };
    const struct Entry entries[] = {
        {FMOD_DC54A0_OFFSET, FMOD_DC54A0_SIZE, (const void *)native_fmod_dc54a0,
         native_fmod_dc54a0_rc},
        {FMOD_DC5560_OFFSET, FMOD_DC5560_SIZE, (const void *)native_fmod_dc5560,
         native_fmod_dc5560_rc},
        {FMOD_DC5610_OFFSET, FMOD_DC5610_SIZE, (const void *)native_fmod_dc5610,
         native_fmod_dc5610_rc},
        {FMOD_DC5750_OFFSET, FMOD_DC5750_SIZE, (const void *)native_fmod_dc5750,
         native_fmod_dc5750_rc},
        {FMOD_DC5870_OFFSET, FMOD_DC5870_SIZE, (const void *)native_fmod_dc5870,
         native_fmod_dc5870_rc},
        {FMOD_DC5990_OFFSET, FMOD_DC5990_SIZE, (const void *)native_fmod_dc5990,
         native_fmod_dc5990_rc},
        {FMOD_DC5AF0_OFFSET, FMOD_DC5AF0_SIZE, (const void *)native_fmod_dc5af0,
         native_fmod_dc5af0_rc},
        {FMOD_MIX_RAMP_OFFSET, FMOD_MIX_RAMP_SIZE, (const void *)native_fmod_mix_ramp,
         native_fmod_mix_ramp_rc},
        {FMOD_MIX_MATRIX_OFFSET, FMOD_MIX_MATRIX_SIZE, (const void *)native_fmod_mix_matrix,
         native_fmod_mix_matrix_rc},
        {FMOD_LOWPASS_OFFSET, FMOD_LOWPASS_SIZE, (const void *)native_fmod_lowpass,
         native_fmod_lowpass_rc},
        {FMOD_ECHO_OFFSET, FMOD_ECHO_SIZE, (const void *)native_fmod_echo, native_fmod_echo_rc},
        {FMOD_RESAMPLE_MONO_S16_OFFSET, FMOD_RESAMPLE_MONO_S16_SIZE,
         (const void *)native_fmod_resample_mono_s16, native_fmod_resample_mono_s16_rc},
        {FMOD_RESAMPLE_STEREO_S16_OFFSET, FMOD_RESAMPLE_STEREO_S16_SIZE,
         (const void *)native_fmod_resample_stereo_s16, native_fmod_resample_stereo_s16_rc},
        {FMOD_RESAMPLE_NOINTERP_OFFSET, FMOD_RESAMPLE_NOINTERP_SIZE,
         (const void *)native_fmod_resample_nointerp, native_fmod_resample_nointerp_rc},
        {FMOD_LIMITER_OFFSET, FMOD_LIMITER_SIZE,
         (const void *)native_fmod_limiter, native_fmod_limiter_rc},
        {FMOD_RESAMPLE_LINEAR_OFFSET, FMOD_RESAMPLE_LINEAR_SIZE,
         (const void *)native_fmod_resample_linear, native_fmod_resample_linear_rc},
        {FMOD_FREESLOT_OFFSET, FMOD_FREESLOT_SIZE,
         (const void *)native_fmod_freeslot, native_fmod_freeslot_rc},
        {FMOD_FLANGE_OFFSET, FMOD_FLANGE_SIZE,
         (const void *)native_fmod_flange, native_fmod_flange_rc},
        {0xe11940, 0x319, (const void *)native_overlap_pcm, native_overlap_pcm_rc},
        {0xe2b5c0, 0x2e4, (const void *)native_floor_curve, native_floor_curve_rc},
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

void runtime_fmod_native_set_denorm_ptr(uint32_t *ptr) {
    g_denorm_bias_ptr = ptr ? ptr : &g_local_denorm_bias;
}
#endif
#else
void runtime_fmod_native_load(uint64_t image_base) { (void)image_base; }
#endif
