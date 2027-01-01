/* Native ARM64/NEON replacements for FD4::Skeleton bone-matrix kernels:
 *
 *   0x1d34880 (0x1d5 B, 469 B): FD4::Skeleton::getBoneMatrices
 *     uint32_t (const FD4::Skeleton *skel, float (*out)[12], uint32_t count, uint32_t first)
 *   0x1d3ae20 (0x1e5 B, 485 B): FD4::Skeleton::getWorldBoneMatrices
 *     int      (const FD4::Skeleton *skel, float (*out)[12], uint32_t count, uint32_t first)
 *
 * In Central Yharnam profiles (bb:GameMain), getWorldBoneMatrices calls getBoneMatrices which
 * loops over every bone calling hk::QsTransform::toMatrix (0x43d4d0) plus scalar 4x3->3x4
 * transposes. This module inlines:
 *   - hkaPose::syncModelSpace (0x6c4f20) when *(uint8_t *)(pose + 0x38) == 0
 *   - hk::QsTransform::toMatrix + direct 3x4 row-major output transpose in NEON
 *   - world-matrix multiplication over all returned 3x4 bone matrices in NEON
 * and falls back through bb_guest_call only for rare negative/out-of-range bone indices
 * (obj40->vtbl[0x30/8]) and non-default virtual overrides in getWorldBoneMatrices.
 *
 * Floating-point contraction is disabled (STDC FP_CONTRACT OFF) so mul+add/sub order matches x86.
 *
 * BB_NATIVE_SKEL=1 enables hash-verified replacements (default 0 for A/B verification). */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BB_SKEL_NEON 1
#else
#define BB_SKEL_NEON 0
#endif

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU
enum {
    GET_BONE_MATRICES_OFFSET = 0x1d34880u,
    GET_BONE_MATRICES_SIZE = 0x1d5u,

    GET_WORLD_BONE_MATRICES_OFFSET = 0x1d3ae20u,
    GET_WORLD_BONE_MATRICES_SIZE = 0x1e5u,

    SKEL_SYNC_MODEL_SPACE_OFFSET = 0x6c4f20u,
    SKEL_SYNC_MODEL_SPACE_SIZE = 0x18eu,

    SKEL_QS_TRANSFORM_TO_MATRIX_OFFSET = 0x43d4d0u,
    SKEL_QS_TRANSFORM_TO_MATRIX_SIZE = 0xeeu,
};

static const uint64_t GET_BONE_MATRICES_FNV1A = 0x27904db08153a500ull;
static const uint64_t GET_WORLD_BONE_MATRICES_FNV1A = 0x6506c27309fc84d7ull;
static const uint64_t SKEL_SYNC_MODEL_SPACE_FNV1A = 0x127a73cf84a8d497ull;
static const uint64_t SKEL_QS_TRANSFORM_TO_MATRIX_FNV1A = 0xb10a6cf23b88e197ull;

static uint64_t g_skel_image_base = 0;
static int g_has_get_bone_matrices = 0;

static uint64_t skel_fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

static inline uint64_t skel_pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static inline uint64_t skel_load_u64(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t skel_load_u32(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int32_t skel_load_i32(const uint8_t *p) {
    int32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int16_t skel_load_i16(const uint8_t *p) {
    int16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

#if !BB_SKEL_NEON
static inline float skel_load_f32(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}
#endif

static inline void skel_store_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }

#if BB_SKEL_NEON
static inline float32x4_t skel_load_f32x4(const uint8_t *p) {
    float32x4_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void skel_store_f32x4(uint8_t *p, float32x4_t v) { memcpy(p, &v, sizeof(v)); }

static inline float32x4_t skel_dot3_bcast(float32x4_t a, float32x4_t b) {
    const float32x4_t prod = vmulq_f32(a, b);
    const float sum = (vgetq_lane_f32(prod, 0) + vgetq_lane_f32(prod, 1)) +
                      (vgetq_lane_f32(prod, 2) + 0.0f);
    return vdupq_n_f32(sum);
}

static inline float32x4_t skel_cross_yzxw(float32x4_t a, float32x4_t b) {
    /* ((a * b.yzxw) - (a.yzxw * b)).yzxw = a x b */
    const float32x4_t a_yzxw = __builtin_shufflevector(a, a, 1, 2, 0, 3);
    const float32x4_t b_yzxw = __builtin_shufflevector(b, b, 1, 2, 0, 3);
    const float32x4_t d = vsubq_f32(vmulq_f32(a, b_yzxw), vmulq_f32(a_yzxw, b));
    return __builtin_shufflevector(d, d, 1, 2, 0, 3);
}
#endif

/* Mirrors hkaPose::syncModelSpace (0x6c4f20) and returns pose + 0x18 (model-space hkArray ptr). */
static const uint8_t *skel_sync_model_space(uint8_t *pose) {
    if (__atomic_load_n(&pose[0x38], __ATOMIC_ACQUIRE) == 0) {
        const uint8_t *hka_skel = (const uint8_t *)(uintptr_t)skel_load_u64(pose + 0x00);
        const int32_t num_bones = skel_load_i32(hka_skel + 0x30);
        if (num_bones > 0) {
            const uint8_t *local_pose = (const uint8_t *)(uintptr_t)skel_load_u64(pose + 0x08);
            uint8_t *model_pose = (uint8_t *)(uintptr_t)skel_load_u64(pose + 0x18);
            uint8_t *flags = (uint8_t *)(uintptr_t)skel_load_u64(pose + 0x28);
            const uint8_t *parents = (const uint8_t *)(uintptr_t)skel_load_u64(hka_skel + 0x18);
            for (int32_t i = 0; i < num_bones; ++i) {
                uint8_t *flag_p = flags + (size_t)i * 4u;
                const uint32_t f = skel_load_u32(flag_p);
                if ((f & 2u) == 0u) continue;
                const size_t cur_off = (size_t)i * 48u;
                const int16_t parent = skel_load_i16(parents + (size_t)i * 2u);
                if (parent == -1) {
                    memcpy(model_pose + cur_off, local_pose + cur_off, 48u);
                } else {
                    const size_t par_off = (size_t)(intptr_t)parent * 48u;
#if BB_SKEL_NEON
                    const float32x4_t p_pos = skel_load_f32x4(model_pose + par_off + 0x00);
                    const float32x4_t p_quat = skel_load_f32x4(model_pose + par_off + 0x10);
                    const float32x4_t p_scale = skel_load_f32x4(model_pose + par_off + 0x20);
                    const float32x4_t l_pos = skel_load_f32x4(local_pose + cur_off + 0x00);
                    const float32x4_t l_quat = skel_load_f32x4(local_pose + cur_off + 0x10);
                    const float32x4_t l_scale = skel_load_f32x4(local_pose + cur_off + 0x20);

                    /* 0x6c4fbc..0x6c5019: rotate l_pos by p_quat and add p_pos. */
                    const float32x4_t p_w = vdupq_laneq_f32(p_quat, 3);
                    const float32x4_t p_w2 = vmulq_f32(p_w, p_w);
                    const float32x4_t t0 = vmulq_f32(vsubq_f32(p_w2, vdupq_n_f32(0.5f)), l_pos);
                    const float32x4_t t1 = vmulq_f32(skel_dot3_bcast(l_pos, p_quat), p_quat);
                    const float32x4_t c_pos = skel_cross_yzxw(p_quat, l_pos);
                    const float32x4_t t = vaddq_f32(vaddq_f32(t0, t1), vmulq_f32(c_pos, p_w));
                    const float32x4_t m_pos = vaddq_f32(p_pos, vaddq_f32(t, t));

                    /* 0x6c501f..0x6c507a: m_quat = p_quat * l_quat. */
                    const float32x4_t l_w = vdupq_laneq_f32(l_quat, 3);
                    const float32x4_t c_q = skel_cross_yzxw(p_quat, l_quat);
                    const float32x4_t q_xyz = vaddq_f32(
                        vaddq_f32(c_q, vmulq_f32(l_quat, p_w)),
                        vmulq_f32(l_w, p_quat));
                    const float32x4_t q_w = vsubq_f32(vmulq_f32(l_quat, p_quat),
                                                      skel_dot3_bcast(l_quat, p_quat));
                    const float32x4_t m_quat = vsetq_lane_f32(vgetq_lane_f32(q_w, 3), q_xyz, 3);

                    const float32x4_t m_scale = vmulq_f32(p_scale, l_scale);
                    skel_store_f32x4(model_pose + cur_off + 0x00, m_pos);
                    skel_store_f32x4(model_pose + cur_off + 0x10, m_quat);
                    skel_store_f32x4(model_pose + cur_off + 0x20, m_scale);
#else
                    float pp[4], pq[4], ps[4], lp[4], lq[4], ls[4];
                    memcpy(pp, model_pose + par_off + 0x00, 16);
                    memcpy(pq, model_pose + par_off + 0x10, 16);
                    memcpy(ps, model_pose + par_off + 0x20, 16);
                    memcpy(lp, local_pose + cur_off + 0x00, 16);
                    memcpy(lq, local_pose + cur_off + 0x10, 16);
                    memcpy(ls, local_pose + cur_off + 0x20, 16);

                    const float pw = pq[3];
                    const float pw2_h = (pw * pw) - 0.5f;
                    const float dp = (lp[0] * pq[0] + lp[1] * pq[1]) + (lp[2] * pq[2] + 0.0f);
                    const float cx = pq[1] * lp[2] - pq[2] * lp[1];
                    const float cy = pq[2] * lp[0] - pq[0] * lp[2];
                    const float cz = pq[0] * lp[1] - pq[1] * lp[0];
                    const float c_pos[4] = {cx, cy, cz, 0.0f};
                    float mp[4];
                    for (int k = 0; k < 4; ++k) {
                        const float t = ((pw2_h * lp[k]) + (dp * pq[k])) + (c_pos[k] * pw);
                        mp[k] = pp[k] + (t + t);
                    }
                    const float lw = lq[3];
                    const float qx = pq[1] * lq[2] - pq[2] * lq[1];
                    const float qy = pq[2] * lq[0] - pq[0] * lq[2];
                    const float qz = pq[0] * lq[1] - pq[1] * lq[0];
                    const float qdot = (lq[0] * pq[0] + lq[1] * pq[1]) + (lq[2] * pq[2] + 0.0f);
                    const float mq[4] = {
                        (qx + lq[0] * pw) + lw * pq[0],
                        (qy + lq[1] * pw) + lw * pq[1],
                        (qz + lq[2] * pw) + lw * pq[2],
                        (lw * pw) - qdot,
                    };
                    float ms[4];
                    for (int k = 0; k < 4; ++k) ms[k] = ps[k] * ls[k];
                    memcpy(model_pose + cur_off + 0x00, mp, 16);
                    memcpy(model_pose + cur_off + 0x10, mq, 16);
                    memcpy(model_pose + cur_off + 0x20, ms, 16);
#endif
                }
                skel_store_u32(flag_p, f & ~2u);
            }
        }
        __atomic_store_n(&pose[0x38], (uint8_t)1, __ATOMIC_RELEASE);
    }
    return pose + 0x18;
}

/* Converts an hkQsTransform (pos, quat, scale) directly to transposed row-major 3x4 output. */
static inline void skel_qs_to_mat3x4(const uint8_t *qs, uint8_t *out) {
#if BB_SKEL_NEON
    const float32x4_t p = skel_load_f32x4(qs + 0x00);
    const float32x4_t q = skel_load_f32x4(qs + 0x10);
    const float32x4_t s = skel_load_f32x4(qs + 0x20);

    const float32x4_t q2 = vaddq_f32(q, q);
    const float32x4_t a = vmulq_f32(__builtin_shufflevector(q, q, 1, 0, 0, 1),
                                    __builtin_shufflevector(q2, q2, 1, 1, 2, 2));
    const float32x4_t b = vmulq_f32(__builtin_shufflevector(q, q, 2, 3, 3, 3),
                                    __builtin_shufflevector(q2, q2, 2, 2, 1, 0));
    const float xx2 = vgetq_lane_f32(q, 0) * vgetq_lane_f32(q2, 0);
    const float m22 = (1.0f - xx2) - vgetq_lane_f32(a, 0);

    const uint32x4_t mask_a = {0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u};
    const uint32x4_t mask_b = {0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u};
    const float32x4_t an = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a), mask_a));
    const float32x4_t bn = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(b), mask_b));
    const float32x4_t t1 = vsetq_lane_f32(1.0f + vgetq_lane_f32(bn, 0), bn, 0);
    const float32x4_t r0 = vsubq_f32(t1, an);
    const float32x4_t s0 = vsetq_lane_f32(xx2, an, 0);
    const float32x4_t t2 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(t1), mask_a));
    const float32x4_t r1t = vsubq_f32(t2, s0);
    const float32x4_t r1 = __builtin_shufflevector(r1t, r1t, 1, 0, 3, 2);
    const float32x4_t r2 = {vgetq_lane_f32(r1, 3), vgetq_lane_f32(r0, 3), m22, 0.0f};

    const float32x4_t c0 = vmulq_laneq_f32(r0, s, 0);
    const float32x4_t c1 = vmulq_laneq_f32(r1, s, 1);
    const float32x4_t c2 = vmulq_laneq_f32(r2, s, 2);

    const float32x4_t row0 = {vgetq_lane_f32(c0, 0), vgetq_lane_f32(c1, 0),
                              vgetq_lane_f32(c2, 0), vgetq_lane_f32(p, 0)};
    const float32x4_t row1 = {vgetq_lane_f32(c0, 1), vgetq_lane_f32(c1, 1),
                              vgetq_lane_f32(c2, 1), vgetq_lane_f32(p, 1)};
    const float32x4_t row2 = {vgetq_lane_f32(c0, 2), vgetq_lane_f32(c1, 2),
                              vgetq_lane_f32(c2, 2), vgetq_lane_f32(p, 2)};
    skel_store_f32x4(out + 0x00, row0);
    skel_store_f32x4(out + 0x10, row1);
    skel_store_f32x4(out + 0x20, row2);
#else
    const float px = skel_load_f32(qs + 0x00), py = skel_load_f32(qs + 0x04),
                pz = skel_load_f32(qs + 0x08);
    const float qx = skel_load_f32(qs + 0x10), qy = skel_load_f32(qs + 0x14),
                qz = skel_load_f32(qs + 0x18), qw = skel_load_f32(qs + 0x1c);
    const float sx = skel_load_f32(qs + 0x20), sy = skel_load_f32(qs + 0x24),
                sz = skel_load_f32(qs + 0x28);

    const float x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const float yy2 = qy * y2, xy2 = qx * y2, xz2 = qx * z2, yz2 = qy * z2;
    const float zz2 = qz * z2, wz2 = qw * z2, wy2 = qw * y2, wx2 = qw * x2;
    const float xx2 = qx * x2;

    const float m[12] = {
        ((1.0f + (-zz2)) - yy2) * sx, ((-wz2) - (-xy2)) * sy,       (wy2 - (-xz2)) * sz,    px,
        (wz2 - (-xy2)) * sx,          ((1.0f + (-zz2)) - xx2) * sy, ((-wx2) - (-yz2)) * sz, py,
        ((-wy2) - (-xz2)) * sx,       (wx2 - (-yz2)) * sy,          ((1.0f - xx2) - yy2) * sz, pz,
    };
    memcpy(out, m, sizeof(m));
#endif
}

static uint32_t get_bone_matrices_core(BbCpu *cpu, const uint8_t *skel, uint8_t *out,
                                       uint32_t count, uint32_t first) {
    const uint64_t obj40_holder = skel_load_u64(skel + 0x40);
    const uint64_t obj40 = obj40_holder ? skel_load_u64((const uint8_t *)(uintptr_t)obj40_holder) : 0;

    const uint64_t obj60_holder = skel_load_u64(skel + 0x60);
    if (!obj60_holder) return 0;
    uint8_t *obj60 = (uint8_t *)(uintptr_t)skel_load_u64((const uint8_t *)(uintptr_t)obj60_holder);
    if (!obj60) return 0;

    const uint8_t *bone_map = (const uint8_t *)(uintptr_t)skel_load_u64(skel + 0x78);
    const uint32_t map_count = skel_load_u32(bone_map + 0x00);
    if (map_count <= first || count == 0) return 0;

    const uint32_t avail = map_count - first;
    const uint32_t n = (avail > count) ? count : avail;

    const uint8_t *model_pose_arr = skel_sync_model_space(obj60 + 0x38);
    const uint8_t *model_pose = (const uint8_t *)(uintptr_t)skel_load_u64(model_pose_arr);

    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t idx = first + k;
        const uint8_t *cur_map = (const uint8_t *)(uintptr_t)skel_load_u64(skel + 0x78);
        const uint32_t cur_count = skel_load_u32(cur_map + 0x00);
        int16_t bone = -1;
        if (idx < cur_count) {
            const uint8_t *map_data = (const uint8_t *)(uintptr_t)skel_load_u64(cur_map + 0x08);
            bone = skel_load_i16(map_data + (size_t)idx * 2u);
        }
        if (bone >= 0) {
            skel_qs_to_mat3x4(model_pose + (size_t)(intptr_t)bone * 48u, out);
        } else if (obj40) {
            const uint64_t vtbl = skel_load_u64((const uint8_t *)(uintptr_t)obj40);
            const uint64_t fn = skel_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x30));
            const uint64_t args[3] = {obj40, (uint64_t)(uintptr_t)out, idx};
            bbcpu_call_abi_cpu(cpu, (uintptr_t)fn, 3, args);
        }
        out += 48u;
    }
    return n;
}

static void transform_matrices_world(uint8_t *out, uint32_t n, const uint8_t *world_mat) {
#if BB_SKEL_NEON
    const float32x4_t w0 = skel_load_f32x4(world_mat + 0x00);
    const float32x4_t w1 = skel_load_f32x4(world_mat + 0x10);
    const float32x4_t w2 = skel_load_f32x4(world_mat + 0x20);
    const float32x4_t w3 = skel_load_f32x4(world_mat + 0x30);

    const float32x4_t w0x = vdupq_laneq_f32(w0, 0), w0y = vdupq_laneq_f32(w0, 1), w0z = vdupq_laneq_f32(w0, 2);
    const float32x4_t w1x = vdupq_laneq_f32(w1, 0), w1y = vdupq_laneq_f32(w1, 1), w1z = vdupq_laneq_f32(w1, 2);
    const float32x4_t w2x = vdupq_laneq_f32(w2, 0), w2y = vdupq_laneq_f32(w2, 1), w2z = vdupq_laneq_f32(w2, 2);

    const float32x4_t t_mask = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t w3x = vmulq_f32(t_mask, vdupq_laneq_f32(w3, 0));
    const float32x4_t w3y = vmulq_f32(t_mask, vdupq_laneq_f32(w3, 1));
    const float32x4_t w3z = vmulq_f32(t_mask, vdupq_laneq_f32(w3, 2));

    for (uint32_t i = 0; i < n; ++i) {
        const float32x4_t r0 = skel_load_f32x4(out + 0x00);
        const float32x4_t r1 = skel_load_f32x4(out + 0x10);
        const float32x4_t r2 = skel_load_f32x4(out + 0x20);

        const float32x4_t o0 = vaddq_f32(
            vaddq_f32(vaddq_f32(vmulq_f32(r0, w0x), vmulq_f32(r1, w1x)), vmulq_f32(r2, w2x)),
            w3x);
        const float32x4_t o1 = vaddq_f32(
            vaddq_f32(vaddq_f32(vmulq_f32(r0, w0y), vmulq_f32(r1, w1y)), vmulq_f32(r2, w2y)),
            w3y);
        const float32x4_t o2 = vaddq_f32(
            vaddq_f32(vaddq_f32(vmulq_f32(r0, w0z), vmulq_f32(r1, w1z)), vmulq_f32(r2, w2z)),
            w3z);

        skel_store_f32x4(out + 0x00, o0);
        skel_store_f32x4(out + 0x10, o1);
        skel_store_f32x4(out + 0x20, o2);
        out += 48u;
    }
#else
    float w[16];
    memcpy(w, world_mat, sizeof(w));
    for (uint32_t i = 0; i < n; ++i) {
        float r[12];
        memcpy(r, out, sizeof(r));
        float o[12];
        for (int c = 0; c < 4; ++c) {
            const float tx = (c == 3) ? w[12] : 0.0f;
            const float ty = (c == 3) ? w[13] : 0.0f;
            const float tz = (c == 3) ? w[14] : 0.0f;
            o[0 + c] = ((r[0 + c] * w[0] + r[4 + c] * w[4]) + r[8 + c] * w[8]) + tx;
            o[4 + c] = ((r[0 + c] * w[1] + r[4 + c] * w[5]) + r[8 + c] * w[9]) + ty;
            o[8 + c] = ((r[0 + c] * w[2] + r[4 + c] * w[6]) + r[8 + c] * w[10]) + tz;
        }
        memcpy(out, o, sizeof(o));
        out += 48u;
    }
#endif
}

static int get_world_bone_matrices_core(BbCpu *cpu, const uint8_t *skel, uint8_t *out,
                                        uint32_t count, uint32_t first) {
    const uint64_t obj40_holder = skel_load_u64(skel + 0x40);
    if (!obj40_holder) return 0;
    const uint64_t obj40 = skel_load_u64((const uint8_t *)(uintptr_t)obj40_holder);
    if (!obj40) return 0;

    _Alignas(16) uint8_t world_mat[64];
    const uint64_t vtbl40 = skel_load_u64((const uint8_t *)(uintptr_t)obj40);
    const uint64_t fn_get_world = skel_load_u64((const uint8_t *)(uintptr_t)(vtbl40 + 0x28));
    const uint64_t world_args[3] = {obj40, (uint64_t)(uintptr_t)world_mat, 0};
    if ((int32_t)bbcpu_call_abi_cpu(cpu, (uintptr_t)fn_get_world, 3, world_args) == 0) {
        return 0;
    }

    const uint64_t obj60_holder = skel_load_u64(skel + 0x60);
    if (!obj60_holder) return 0;
    const uint64_t obj60 = skel_load_u64((const uint8_t *)(uintptr_t)obj60_holder);
    if (!obj60) return 0;

    const uint64_t vtbl60 = skel_load_u64((const uint8_t *)(uintptr_t)obj60);
    const uint64_t fn_get_bones = skel_load_u64((const uint8_t *)(uintptr_t)(vtbl60 + 0x40));
    uint32_t n = 0;
    if (g_has_get_bone_matrices && g_skel_image_base &&
        fn_get_bones == g_skel_image_base + GET_BONE_MATRICES_OFFSET) {
        n = get_bone_matrices_core(cpu, (const uint8_t *)(uintptr_t)obj60, out, count, first);
    } else {
        const uint64_t bone_args[4] = {obj60, (uint64_t)(uintptr_t)out, count, first};
        n = (uint32_t)bbcpu_call_abi_cpu(cpu, (uintptr_t)fn_get_bones, 4, bone_args);
    }
    if (n == 0) return 0;

    transform_matrices_world(out, n, world_mat);
    return (int)n;
}

static ABI uint32_t native_get_bone_matrices(const void *skel, void *out,
                                             uint32_t count, uint32_t first) {
    return get_bone_matrices_core(NULL, (const uint8_t *)skel, (uint8_t *)out, count, first);
}

static void native_get_bone_matrices_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint32_t n = get_bone_matrices_core(cpu, (const uint8_t *)(uintptr_t)regs->r[7],
                                              (uint8_t *)(uintptr_t)regs->r[6],
                                              (uint32_t)regs->r[2],
                                              (uint32_t)regs->r[1]);
    regs->r[0] = n;
    regs->rip = skel_pop_ret_rc(regs);
}

static ABI int native_get_world_bone_matrices(const void *skel, void *out,
                                              uint32_t count, uint32_t first) {
    return get_world_bone_matrices_core(NULL, (const uint8_t *)skel, (uint8_t *)out, count, first);
}

static void native_get_world_bone_matrices_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const int n = get_world_bone_matrices_core(cpu, (const uint8_t *)(uintptr_t)regs->r[7],
                                               (uint8_t *)(uintptr_t)regs->r[6],
                                               (uint32_t)regs->r[2],
                                               (uint32_t)regs->r[1]);
    regs->r[0] = (uint64_t)(int64_t)n;
    regs->rip = skel_pop_ret_rc(regs);
}

/* Columns of the adjugate. Keep the two alternating expansions separate:
 * negating a completed minor changes both rounding and signed zeros. */
typedef float SkelVec __attribute__((vector_size(16)));

static void skel_cofactor_pair(SkelVec a, SkelVec b, SkelVec c, SkelVec d,
                               SkelVec *even, SkelVec *odd) {
    const SkelVec lo = __builtin_shufflevector(c, c, 0, 0, 1, 1);
    const SkelVec hi = __builtin_shufflevector(d, d, 2, 3, 2, 3);
    const SkelVec m = lo * hi - __builtin_shufflevector(c, c, 2, 3, 2, 3) *
                                __builtin_shufflevector(d, d, 0, 0, 1, 1);
    const float m01 = c[0]*d[1] - c[1]*d[0], m23 = c[2]*d[3] - c[3]*d[2];
    const float m02 = m[0], m03 = m[1], m12 = m[2], m13 = m[3];
    const SkelVec e = __builtin_shufflevector(b, b, 1, 2, 0, 1) *
                      (SkelVec){m23, m03, m13, m02} -
                      __builtin_shufflevector(b, b, 2, 3, 1, 2) *
                      (SkelVec){m13, m02, m03, m01};
    const SkelVec f = __builtin_shufflevector(b, b, 3, 0, 3, 0) *
                      (SkelVec){m12, m23, m01, m12};
    const SkelVec g = __builtin_shufflevector(a, a, 2, 0, 1, 0) *
                      (SkelVec){m13, m23, m03, m12} -
                      __builtin_shufflevector(a, a, 3, 2, 3, 1) *
                      (SkelVec){m12, m03, m01, m02};
    const SkelVec h = __builtin_shufflevector(a, a, 1, 3, 0, 2) *
                      (SkelVec){m23, m02, m13, m01};
    *even = __builtin_shufflevector(f + e, e - f, 0, 5, 2, 7);
    *odd = __builtin_shufflevector(g - h, h + g, 0, 5, 2, 7);
}

static void skel_inverse_product(const float *world, void *out) {
    SkelVec a, b, c, d, inv[4], bone[3];
#if BB_SKEL_NEON
    const float32x4x4_t cols = vld4q_f32(world);
    a = cols.val[0]; b = cols.val[1]; c = cols.val[2]; d = cols.val[3];
#else
    for (int i = 0; i < 4; ++i) {
        a[i] = world[4*i]; b[i] = world[4*i+1];
        c[i] = world[4*i+2]; d[i] = world[4*i+3];
    }
#endif
    skel_cofactor_pair(a, b, c, d, &inv[0], &inv[1]);
    skel_cofactor_pair(c, d, a, b, &inv[2], &inv[3]);
    const SkelVec p = a * inv[0];
    /* 0x4912800 and 0x4912810. Singular matrices still execute DIVPS. */
    const float scale = 1.0f / ((p[0] + p[1]) + (p[2] + p[3]));
    const SkelVec last = {0, 0, 0, 1};
    for (int i = 0; i < 4; ++i) inv[i] = scale * inv[i];
    memcpy(bone, out, sizeof(bone));
    for (int i = 0; i < 3; ++i) {
        SkelVec row = inv[0][i] * bone[0] + inv[1][i] * bone[1];
        row = inv[2][i] * bone[2] + row;
        row = inv[3][i] * last + row;
        memcpy((uint8_t *)out + 16*i, &row, 16);
    }
}

static uint32_t inverse_bone_core(BbCpu *cpu, const uint8_t *skel, void *out, uint32_t index) {
    _Alignas(16) float world[16], saved[16];
    uint64_t holder = skel_load_u64(skel + 0x40);
    if (!holder) return 0;
    uint64_t obj = skel_load_u64((const uint8_t *)holder);
    if (!obj) return 0;
    uint64_t vt = skel_load_u64((const uint8_t *)obj);
    const uint64_t args[] = {obj, (uintptr_t)world, 0};
    if (!(uint32_t)bbcpu_call_abi_cpu(cpu, skel_load_u64((const uint8_t *)vt + 0x28), 3, args))
        return 0;
    holder = skel_load_u64(skel + 0x60);
    if (!holder) return 0;
    obj = skel_load_u64((const uint8_t *)holder);
    if (!obj) return 0;
    memcpy(saved, world, sizeof(saved));
    vt = skel_load_u64((const uint8_t *)obj);
    const uint64_t bone[] = {obj, (uintptr_t)out, index};
    uint32_t result = (uint32_t)bbcpu_call_abi_cpu(cpu,
        skel_load_u64((const uint8_t *)vt + 0x30), 3, bone);
    if (result) skel_inverse_product(saved, out);
    return result;
}

static ABI uint32_t native_inverse_bone(const void *skel, void *out, uint32_t index) {
    return inverse_bone_core(NULL, skel, out, index);
}

static void native_inverse_bone_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = inverse_bone_core(cpu, (const uint8_t *)regs->r[7], (void *)regs->r[6],
                                   (uint32_t)regs->r[2]);
    regs->rip = skel_pop_ret_rc(regs);
}

static int skel_install_one(uint64_t image_base, uint32_t offset, uint32_t size,
                            uint64_t expected_hash, const void *native_fn, BbNativeRc rc_fn) {
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + offset);
    if (skel_fnv1a_64(code, size) != expected_hash) return 0;
    bbcpu_set_native(image_base + offset, native_fn);
    bbcpu_set_native_rc(image_base + offset, rc_fn);
    bbcpu_recomp_exclude(image_base + offset, size);
    return 1;
}

static int skel_native_enabled(void) {
    if (!bbcpu_enabled()) return 0;
    const char *env = getenv("BB_NATIVE_SKEL");
    return env && *env == '1';
}

void runtime_skel_native_load(uint64_t image_base) {
    if (!skel_native_enabled()) return;
    g_skel_image_base = image_base;

    if (skel_fnv1a_64((const uint8_t *)(uintptr_t)(image_base + SKEL_SYNC_MODEL_SPACE_OFFSET),
                      SKEL_SYNC_MODEL_SPACE_SIZE) != SKEL_SYNC_MODEL_SPACE_FNV1A ||
        skel_fnv1a_64((const uint8_t *)(uintptr_t)(image_base + SKEL_QS_TRANSFORM_TO_MATRIX_OFFSET),
                      SKEL_QS_TRANSFORM_TO_MATRIX_SIZE) != SKEL_QS_TRANSFORM_TO_MATRIX_FNV1A) {
        printf("Skeleton native: unexpected inlined callee code (syncModelSpace/toMatrix), "
               "left to the game\n");
        return;
    }

    const int gm = skel_install_one(image_base, GET_BONE_MATRICES_OFFSET, GET_BONE_MATRICES_SIZE,
                                    GET_BONE_MATRICES_FNV1A,
                                    (const void *)native_get_bone_matrices,
                                    native_get_bone_matrices_rc);
    g_has_get_bone_matrices = gm;
    const int gw = skel_install_one(image_base, GET_WORLD_BONE_MATRICES_OFFSET,
                                    GET_WORLD_BONE_MATRICES_SIZE, GET_WORLD_BONE_MATRICES_FNV1A,
                                    (const void *)native_get_world_bone_matrices,
                                    native_get_world_bone_matrices_rc);
    if (!gm) printf("Skeleton native: unexpected getBoneMatrices (0x1d34880), left to the game\n");
    if (!gw) printf("Skeleton native: unexpected getWorldBoneMatrices (0x1d3ae20), left to the game\n");
    const int ib = skel_install_one(image_base, 0x1d333b0, 0x3a5, 0x46bcd51b314d06e7ull,
                                    (const void *)native_inverse_bone, native_inverse_bone_rc);
    if (!ib) printf("Skeleton native: unexpected inverseBone (0x1d333b0), left to the game\n");
    if (gm || gw || ib) {
        printf("Skeleton native: %d of 3 kernels enabled (getBoneMatrices=%d, getWorldBoneMatrices=%d, inverseBone=%d)\n",
               gm + gw + ib, gm, gw, ib);
    }
}
#else
void runtime_skel_native_load(uint64_t image_base) { (void)image_base; }
#endif
