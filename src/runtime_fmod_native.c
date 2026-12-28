/* Native replacement for FMOD's 8-line FDN SFXReverb core (0xe106d0, 3463 bytes).
 *
 * Signature (SysV x86-64 / bridged ARM64 hostcall):
 *   void fmod_sfx_reverb(void *self, const float *inbuf, float *outbuf,
 *                        int32_t in_channels, uint32_t length, uint32_t speakermask,
 *                        float unused_wet, float drylevel)
 *
 * Only internal helper called by the original is 0xe11460 (channel downmix into self+0x08),
 * inlined here directly. Preserves exact IEEE-754 operation order (0 ULP vs guest code),
 * including the +/-1e-15 anti-denormal bias and parameter-smoothing state updates.
 *
 * Registered via bbcpu_set_native + bbcpu_recomp_exclude (no RcFn since xmm1 carries drylevel
 * and BbGuestRegs does not expose vector registers; FMOD calls this once per mix block).
 *
 * BB_NATIVE_FMOD=1 enables this replacement (default 0 for A/B verification). */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU
enum {
    FMOD_SFX_REVERB_OFFSET = 0xe106d0u,
    FMOD_SFX_REVERB_SIZE = 0xd87u, /* 3463 bytes */
    FMOD_DOWNMIX_OFFSET = 0xe11460u,
    FMOD_DOWNMIX_SIZE = 0x221u, /* 545 bytes */
};

static const uint64_t FMOD_SFX_REVERB_FNV1A = 0xf741033c10df2dfeull;
static const uint64_t FMOD_DOWNMIX_FNV1A = 0xc6a711c2bb66f710ull;

/* Anti-denormal alternating DC bias constants (0x26901d7d / 0xa6901d7d). */
static const float FMOD_DENORM_POS = 1.0000000036274937e-15f;
static const float FMOD_DENORM_NEG = -1.0000000036274937e-15f;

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

static inline void fmod_store_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void fmod_store_f32(uint8_t *p, float v) { memcpy(p, &v, sizeof(v)); }

/* Matches x86 vucomiss a, b; jnz (true iff ordered and unequal). */
static inline int fmod_ordered_neq(float a, float b) {
    return !isnan(a) && !isnan(b) && a != b;
}

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

/* Exact match for helper 0xe11460: downmixes `outbuf` into `mono` buffer at self + 0x08. */
static void fmod_sfx_reverb_downmix(float *mono, uint32_t length, int32_t in_channels,
                                    const float *outbuf) {
    if (in_channels == 1) {
        memcpy(mono, outbuf, (size_t)length * sizeof(float));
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

void runtime_fmod_native_load(uint64_t image_base) {
    const char *env = getenv("BB_NATIVE_FMOD");
    if (!(env && *env == '1')) return;
    if (!bbcpu_enabled()) return;
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + FMOD_SFX_REVERB_OFFSET);
    const uint8_t *helper = (const uint8_t *)(uintptr_t)(image_base + FMOD_DOWNMIX_OFFSET);
    if (fnv1a_64(code, FMOD_SFX_REVERB_SIZE) != FMOD_SFX_REVERB_FNV1A ||
        fnv1a_64(helper, FMOD_DOWNMIX_SIZE) != FMOD_DOWNMIX_FNV1A) {
        printf("FMOD: unexpected SFXReverb code, left to the game\n");
        return;
    }
    bbcpu_set_native(image_base + FMOD_SFX_REVERB_OFFSET, (const void *)native_fmod_sfx_reverb);
    bbcpu_recomp_exclude(image_base + FMOD_SFX_REVERB_OFFSET, FMOD_SFX_REVERB_SIZE);
    printf("FMOD: native SFXReverb (0xe106d0) enabled\n");
}
#else
void runtime_fmod_native_load(uint64_t image_base) { (void)image_base; }
#endif
