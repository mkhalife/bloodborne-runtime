/* Standalone unit tests for Havok math and skeleton native kernels:
 *   - runtime_havok_native.c: hk::QsTransform::toMatrix (0x43d4d0),
 *                             TtSolve Bend Stiffness leaf (0x7384f0)
 *   - runtime_skel_native.c:  hkaPose::syncModelSpace (0x6c4f20),
 *                             FD4::Skeleton::getBoneMatrices (0x1d34880),
 *                             FD4::Skeleton::getWorldBoneMatrices (0x1d3ae20)
 *
 * Compiles cleanly standalone on arm64 (NEON path):
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -arch arm64 \
 *      -Ibloodborne-ios/runtime/src -Ibloodborne-ios/runtime/bbcpu/src \
 *      bloodborne-ios/runtime/tests/test_skel_native.c -lm -o /tmp/test_skel_native && /tmp/test_skel_native
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef __APPLE__
#error "test_skel_native.c targets macOS arm64 (BB_HAVE_BBCPU)"
#endif

#pragma STDC FP_CONTRACT OFF

/* Minimal BbCpu mock stubs so we can #include the exact production TUs without linking bbcpu. */
struct BbCpu {
    uint64_t r[16];
    uint64_t rip;
    uint8_t pad[0x2a0];
};

static uint64_t g_mock_tsc = 1;
static int g_mock_native_calls = 0;
static int g_mock_fallback_bone_calls = 0;
static int g_mock_get_world_calls = 0;
static int g_mock_get_bones_calls = 0;
static int g_mock_get_world_ret = 1;
static uint32_t g_mock_get_bones_ret = 0;
static float g_mock_world_mat[16];
static uint32_t g_mock_last_fallback_idx = 0xffffffffu;
static float g_mock_last_bones_args[2];

enum {
    MOCK_FN_FALLBACK_BONE = 0x11110000u,
    MOCK_FN_GET_WORLD = 0x22220000u,
    MOCK_FN_GET_BONES = 0x33330000u,
};

void *bb_low_malloc(size_t size) { return malloc(size); }
void bb_low_free(void *ptr) { free(ptr); }

int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uint64_t address, const void *fn) { (void)address; (void)fn; }
void bbcpu_set_native_rc(uint64_t address, void (*fn)(struct BbCpu *)) { (void)address; (void)fn; }
void bbcpu_recomp_exclude(uint64_t address, size_t size) { (void)address; (void)size; }
void bbcpu_note_native_call(void) { ++g_mock_native_calls; }
uint64_t bbcpu_tsc(void) { return g_mock_tsc++; }

uint64_t bbcpu_call(uintptr_t fn, int count, const uint64_t *args);
static float mock_bone[12];
static uint32_t mock_result;
static struct BbCpu *expected_cpu;

void bbcpu_note_native_call_cpu(struct BbCpu *cpu) { (void)cpu; ++g_mock_native_calls; }
uint64_t bbcpu_call_abi_cpu(struct BbCpu *cpu, uintptr_t fn, int count, const uint64_t *args) {
    if (fn == 0x44440000) {
        assert(cpu == expected_cpu && count == 3 && args[2] == 0xfffffffeu);
        memcpy((void *)args[1], mock_bone, sizeof(mock_bone));
        return 0x123400000000ull | mock_result;
    }
    return bbcpu_call(fn, count, args);
}
uint64_t bbcpu_call_abi(uintptr_t fn, int count, const uint64_t *args) {
    return bbcpu_call(fn, count, args);
}
uint64_t bbcpu_call(uintptr_t fn, int count, const uint64_t *args) {
    if (fn == MOCK_FN_FALLBACK_BONE) {
        assert(count == 3);
        ++g_mock_fallback_bone_calls;
        float *out = (float *)(uintptr_t)args[1];
        uint32_t idx = (uint32_t)args[2];
        g_mock_last_fallback_idx = idx;
        for (int i = 0; i < 12; ++i) out[i] = 1000.0f + (float)idx + (float)i * 0.01f;
        return 0;
    }
    if (fn == MOCK_FN_GET_WORLD) {
        assert(count == 3);
        ++g_mock_get_world_calls;
        memcpy((void *)(uintptr_t)args[1], g_mock_world_mat, sizeof(g_mock_world_mat));
        return (uint64_t)(int64_t)g_mock_get_world_ret;
    }
    if (fn == MOCK_FN_GET_BONES) {
        assert(count == 4);
        ++g_mock_get_bones_calls;
        float *out = (float *)(uintptr_t)args[1];
        g_mock_last_bones_args[0] = (float)args[2];
        g_mock_last_bones_args[1] = (float)args[3];
        uint32_t n = g_mock_get_bones_ret;
        for (uint32_t b = 0; b < n; ++b) {
            float m[12] = {
                1.0f, 0.0f, 0.0f, (float)b + 1.0f,
                0.0f, 1.0f, 0.0f, (float)b + 2.0f,
                0.0f, 0.0f, 1.0f, (float)b + 3.0f,
            };
            memcpy(out + b * 12, m, sizeof(m));
        }
        return n;
    }
    fprintf(stderr, "unexpected bbcpu_call target %#lx\n", (unsigned long)fn);
    abort();
}

#include "../src/runtime_havok_native.c"
#include "../src/runtime_skel_native.c"

static int bits_eq(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ua == ub;
}

static void assert_f32_close(float got, float exp, float tol, const char *label, int idx) {
    if (isnan(exp)) {
        if (!isnan(got)) {
            fprintf(stderr, "FAIL %s[%d]: got=%g expected NaN\n", label, idx, got);
            abort();
        }
        return;
    }
    if (!bits_eq(got, exp) && fabsf(got - exp) > tol) {
        fprintf(stderr, "FAIL %s[%d]: got=%.9g expected=%.9g diff=%.3g (tol=%.3g)\n",
                label, idx, got, exp, fabsf(got - exp), tol);
        abort();
    }
}

static void assert_f32_exact(float got, float exp, const char *label, int idx) {
    if (!bits_eq(got, exp) && !(isnan(got) && isnan(exp))) {
        uint32_t ug, ue;
        memcpy(&ug, &got, 4);
        memcpy(&ue, &exp, 4);
        fprintf(stderr, "FAIL EXACT %s[%d]: got=%.9g (%#x) expected=%.9g (%#x)\n",
                label, idx, got, ug, exp, ue);
        abort();
    }
}

/* Exact scalar reference matching 0x43d4d0 -> 0x429b00 + 0x44b9d0 + 0x43b7e0. */
static void ref_qs_to_mat4(const float qs[12], float out[16]) {
    const float px = qs[0], py = qs[1], pz = qs[2];
    const float qx = qs[4], qy = qs[5], qz = qs[6], qw = qs[7];
    const float sx = qs[8], sy = qs[9], sz = qs[10];

    const float x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const float yy2 = qy * y2, xy2 = qx * y2, xz2 = qx * z2, yz2 = qy * z2;
    const float zz2 = qz * z2, wz2 = qw * z2, wy2 = qw * y2, wx2 = qw * x2;
    const float xx2 = qx * x2;

    out[0] = ((1.0f + (-zz2)) - yy2) * sx;
    out[1] = (wz2 - (-xy2)) * sx;
    out[2] = ((-wy2) - (-xz2)) * sx;
    out[3] = 0.0f;

    out[4] = ((-wz2) - (-xy2)) * sy;
    out[5] = ((1.0f + (-zz2)) - xx2) * sy;
    out[6] = (wx2 - (-yz2)) * sy;
    out[7] = 0.0f;

    out[8] = (wy2 - (-xz2)) * sz;
    out[9] = ((-wx2) - (-yz2)) * sz;
    out[10] = ((1.0f - xx2) - yy2) * sz;
    out[11] = 0.0f;

    out[12] = px;
    out[13] = py;
    out[14] = pz;
    out[15] = 1.0f;
}

static void ref_qs_to_mat3x4(const float qs[12], float out[12]) {
    float m[16];
    ref_qs_to_mat4(qs, m);
    out[0] = m[0]; out[1] = m[4]; out[2] = m[8];  out[3] = m[12];
    out[4] = m[1]; out[5] = m[5]; out[6] = m[9];  out[7] = m[13];
    out[8] = m[2]; out[9] = m[6]; out[10] = m[10]; out[11] = m[14];
}

static void ref_quat_norm(float q[4]) {
    const float l = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (l > 0.0f) {
        q[0] /= l; q[1] /= l; q[2] /= l; q[3] /= l;
    }
}

static void test_qs_transform_to_matrix(void) {
    const float cases[][12] = {
        /* identity */
        {0, 0, 0, 99, 0, 0, 0, 1, 1, 1, 1, 77},
        /* negative identity quaternion */
        {1, -2, 3, -5, 0, 0, 0, -1, 1, 1, 1, 0},
        /* 90 deg around X, non-uniform scale */
        {4, 5, 6, 1, 0.70710678f, 0, 0, 0.70710678f, 2, 3, 0.5f, 4},
        /* 90 deg around Y, negative scale */
        {-3, 0.25f, 7, 0, 0, 0.70710678f, 0, 0.70710678f, -1, 2, -3, 0},
        /* 180 deg around Z, zero scale on Y */
        {0, 0, 0, 0, 0, 0, 1, 0, 5, 0, 2, 0},
        /* arbitrary quaternion (normalized below) */
        {12.5f, -3.75f, 9.125f, -2.0f, 0.3f, -0.5f, 0.7f, -0.4f, 1.5f, 0.25f, 4.0f, -1.0f},
        /* non-unit quaternion */
        {-1.0f, 2.0f, -3.0f, 0.0f, 1.2f, -0.8f, 0.4f, 0.9f, 0.7f, 1.3f, 2.1f, 0.0f},
    };
    const size_t ncases = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < ncases; ++i) {
        _Alignas(16) float qs[12];
        memcpy(qs, cases[i], sizeof(qs));
        if (i == 5) ref_quat_norm(qs + 4);

        _Alignas(16) float got[16], exp[16];
        memset(got, 0xaa, sizeof(got));
        qs_transform_to_matrix_core((const uint8_t *)qs, (uint8_t *)got);
        ref_qs_to_mat4(qs, exp);
        for (int k = 0; k < 16; ++k) {
            assert_f32_exact(got[k], exp[k], "qs_to_mat4", k);
        }

        /* Also test _rc fast wrapper register ABI. */
        struct BbCpu cpu;
        memset(&cpu, 0, sizeof(cpu));
        _Alignas(16) float got_rc[16];
        uint64_t fake_ret = 0xdeadbeefcafebabeull;
        uint64_t fake_stack[2] = {fake_ret, 0};
        cpu.r[4] = (uint64_t)(uintptr_t)fake_stack;
        cpu.r[7] = (uint64_t)(uintptr_t)qs;
        cpu.r[6] = (uint64_t)(uintptr_t)got_rc;
        native_qs_transform_to_matrix_rc(&cpu);
        assert(cpu.rip == fake_ret);
        assert(cpu.r[4] == (uint64_t)(uintptr_t)&fake_stack[1]);
        for (int k = 0; k < 16; ++k) {
            assert_f32_exact(got_rc[k], exp[k], "qs_to_mat4_rc", k);
        }

        /* And verify skel_qs_to_mat3x4 matches transposed 3x4 exactly. */
        _Alignas(16) float got34[12], exp34[12];
        skel_qs_to_mat3x4((const uint8_t *)qs, (uint8_t *)got34);
        ref_qs_to_mat3x4(qs, exp34);
        for (int k = 0; k < 12; ++k) {
            assert_f32_exact(got34[k], exp34[k], "skel_qs_to_mat3x4", k);
        }
    }
    printf("PASS: test_qs_transform_to_matrix (%zu cases, bit-exact)\n", ncases);
}

static void ref_solve_bend_stiffness(int32_t count, float *pos, const float *pdatas,
                                     const uint8_t *constraints, float dt) {
    if (count <= 0) return;
    for (int32_t i = 0; i < count; ++i) {
        const uint8_t *c = constraints + (size_t)i * 0x20u;
        float w0, w1, w2, w3, stiff, wq;
        uint16_t i0, i1, i2, i3;
        memcpy(&w0, c + 0x00, 4);
        memcpy(&w1, c + 0x04, 4);
        memcpy(&w2, c + 0x08, 4);
        memcpy(&w3, c + 0x0c, 4);
        memcpy(&stiff, c + 0x10, 4);
        memcpy(&wq, c + 0x14, 4);
        memcpy(&i0, c + 0x18, 2);
        memcpy(&i1, c + 0x1a, 2);
        memcpy(&i2, c + 0x1c, 2);
        memcpy(&i3, c + 0x1e, 2);

        const float *pp0 = pos + i0 * 4;
        const float *pp1 = pos + i1 * 4;
        const float *pp2 = pos + i2 * 4;
        const float *pp3 = pos + i3 * 4;
        float p0[4], e1[4], e2[4], e3[4];
        for (int j = 0; j < 4; ++j) {
            p0[j] = pp0[j];
            e1[j] = pp0[j] - pp2[j];
            e2[j] = pp1[j] - pp2[j];
            e3[j] = pp3[j] - pp2[j];
        }
        const float n1[4] = {
            e3[1] * e1[2] - e3[2] * e1[1],
            e3[2] * e1[0] - e3[0] * e1[2],
            e3[0] * e1[1] - e3[1] * e1[0],
            0.0f,
        };
        const float n2[4] = {
            e2[1] * e3[2] - e2[2] * e3[1],
            e2[2] * e3[0] - e2[0] * e3[2],
            e2[0] * e3[1] - e2[1] * e3[0],
            0.0f,
        };
        const float d1 = (n1[0] * n1[0] + n1[1] * n1[1]) + (n1[2] * n1[2] + 0.0f);
        const float inv1 = (d1 <= 0.0f) ? 0.0f : 1.0f / sqrtf(d1);
        const float l1 = d1 * inv1;
        const float d2 = (n2[0] * n2[0] + n2[1] * n2[1]) + (n2[2] * n2[2] + 0.0f);
        const float inv2 = (d2 <= 0.0f) ? 0.0f : 1.0f / sqrtf(d2);
        const float l2 = d2 * inv2;
        float sv[4];
        for (int j = 0; j < 4; ++j) sv[j] = n1[j] * inv1 + n2[j] * inv2;
        const float ds = (sv[0] * sv[0] + sv[1] * sv[1]) + (sv[2] * sv[2] + 0.0f);
        const float invs = (ds <= 0.0f) ? 0.0f : 1.0f / sqrtf(ds);
        const float de3 = (e3[0] * e3[0] + e3[1] * e3[1]) + (e3[2] * e3[2] + 0.0f);
        const float rcp0 = 1.0f / de3;
        const float rcp = (2.0f - (de3 * rcp0)) * rcp0;
        const float sc = (l1 * l2) * rcp;
        const float k = stiff * dt;
        float err[4];
        for (int j = 0; j < 4; ++j) {
            const float qd = (sv[j] * invs) * sc;
            err[j] = (((w0 * pp0[j] + w1 * pp1[j]) + w2 * pp2[j]) + w3 * pp3[j]) + wq * qd;
        }
        const float s0 = (k * w0) * pdatas[i0 * 4 + 1];
        const float s1 = (k * w1) * pdatas[i1 * 4 + 1];
        const float s2 = (k * w2) * pdatas[i2 * 4 + 1];
        const float s3 = (k * w3) * pdatas[i3 * 4 + 1];
        for (int j = 0; j < 4; ++j) pos[i0 * 4 + j] = p0[j] + s0 * err[j];
        for (int j = 0; j < 4; ++j) pos[i1 * 4 + j] = pos[i1 * 4 + j] + s1 * err[j];
        for (int j = 0; j < 4; ++j) pos[i2 * 4 + j] = pos[i2 * 4 + j] + s2 * err[j];
        for (int j = 0; j < 4; ++j) pos[i3 * 4 + j] = pos[i3 * 4 + j] + s3 * err[j];
    }
}

static void pack_bend_c(uint8_t *dst, float w0, float w1, float w2, float w3,
                        float stiff, float wq, uint16_t i0, uint16_t i1,
                        uint16_t i2, uint16_t i3) {
    memcpy(dst + 0x00, &w0, 4);
    memcpy(dst + 0x04, &w1, 4);
    memcpy(dst + 0x08, &w2, 4);
    memcpy(dst + 0x0c, &w3, 4);
    memcpy(dst + 0x10, &stiff, 4);
    memcpy(dst + 0x14, &wq, 4);
    memcpy(dst + 0x18, &i0, 2);
    memcpy(dst + 0x1a, &i1, 2);
    memcpy(dst + 0x1c, &i2, 2);
    memcpy(dst + 0x1e, &i3, 2);
}

static void test_solve_bend_stiffness(void) {
    const int np = 6;
    _Alignas(16) const float init_pos[6 * 4] = {
        0.0f, 0.2f, 0.0f, 1.0f,
        1.1f, 0.3f, 0.9f, 1.0f,
        0.2f, 0.0f, 0.1f, 1.0f,
        0.9f, 0.05f, 1.1f, 1.0f,
        /* collinear pair */
        2.0f, 0.0f, 0.0f, 1.0f,
        3.0f, 0.0f, 0.0f, 1.0f,
    };
    _Alignas(16) const float pdatas[6 * 4] = {
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.5f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, /* pinned */
        0.0f, 2.0f, 0.0f, 0.0f,
        0.0f, 1.5f, 0.0f, 0.0f,
        0.0f, 0.25f, 0.0f, 0.0f,
    };
    uint8_t constraints[3 * 32];
    pack_bend_c(constraints + 0 * 32, 0.5f, -0.5f, -0.25f, 0.25f, 0.8f, 0.15f, 0, 1, 2, 3);
    /* duplicate index test (i0 == i1) */
    pack_bend_c(constraints + 1 * 32, 0.4f, 0.3f, -0.5f, -0.2f, 0.6f, -0.1f, 0, 0, 2, 3);
    /* collinear degenerate normals (dot == 0) */
    pack_bend_c(constraints + 2 * 32, 0.2f, 0.2f, -0.2f, -0.2f, 1.0f, 0.5f, 4, 5, 2, 4);

    _Alignas(16) float got[6 * 4], exp[6 * 4];
    const float dt = 0.016f;

    /* count <= 0 no-op */
    memcpy(got, init_pos, sizeof(got));
    solve_bend_stiffness_core(0, (uint8_t *)got, (const uint8_t *)pdatas, constraints, &dt);
    solve_bend_stiffness_core(-3, (uint8_t *)got, (const uint8_t *)pdatas, constraints, &dt);
    assert(memcmp(got, init_pos, sizeof(got)) == 0);

    /* Full 3-constraint test */
    memcpy(got, init_pos, sizeof(got));
    memcpy(exp, init_pos, sizeof(exp));
    solve_bend_stiffness_core(3, (uint8_t *)got, (const uint8_t *)pdatas, constraints, &dt);
    ref_solve_bend_stiffness(3, exp, pdatas, constraints, dt);
    for (int k = 0; k < np * 4; ++k) {
        assert_f32_exact(got[k], exp[k], "bend_stiffness", k);
    }

    /* _rc wrapper test */
    memcpy(got, init_pos, sizeof(got));
    struct BbCpu cpu;
    memset(&cpu, 0, sizeof(cpu));
    uint64_t fake_ret = 0x123456789abcdef0ull;
    uint64_t fake_stack[2] = {fake_ret, 0};
    cpu.r[4] = (uint64_t)(uintptr_t)fake_stack;
    cpu.r[7] = 3;
    cpu.r[6] = (uint64_t)(uintptr_t)got;
    cpu.r[2] = (uint64_t)(uintptr_t)pdatas;
    cpu.r[1] = (uint64_t)(uintptr_t)constraints;
    cpu.r[8] = (uint64_t)(uintptr_t)&dt;
    native_solve_bend_stiffness_rc(&cpu);
    assert(cpu.rip == fake_ret);
    for (int k = 0; k < np * 4; ++k) {
        assert_f32_exact(got[k], exp[k], "bend_stiffness_rc", k);
    }
    printf("PASS: test_solve_bend_stiffness (3 constraints + degenerate + dup idx, bit-exact)\n");
}

static void ref_sync_model(int32_t nbones, const int16_t *parents, const float *local_pose,
                           float *model_pose, uint32_t *flags) {
    for (int32_t i = 0; i < nbones; ++i) {
        if ((flags[i] & 2u) == 0u) continue;
        if (parents[i] == -1) {
            memcpy(model_pose + i * 12, local_pose + i * 12, 48);
        } else {
            const float *pp = model_pose + parents[i] * 12;
            const float *pq = pp + 4;
            const float *ps = pp + 8;
            const float *lp = local_pose + i * 12;
            const float *lq = lp + 4;
            const float *ls = lp + 8;
            float *mp = model_pose + i * 12;
            float *mq = mp + 4;
            float *ms = mp + 8;

            const float pw = pq[3];
            const float pw2_h = (pw * pw) - 0.5f;
            const float dp = (lp[0] * pq[0] + lp[1] * pq[1]) + (lp[2] * pq[2] + 0.0f);
            const float c_pos[4] = {
                pq[1] * lp[2] - pq[2] * lp[1],
                pq[2] * lp[0] - pq[0] * lp[2],
                pq[0] * lp[1] - pq[1] * lp[0],
                0.0f,
            };
            for (int k = 0; k < 4; ++k) {
                const float t = ((pw2_h * lp[k]) + (dp * pq[k])) + (c_pos[k] * pw);
                mp[k] = pp[k] + (t + t);
            }
            const float lw = lq[3];
            const float cx = pq[1] * lq[2] - pq[2] * lq[1];
            const float cy = pq[2] * lq[0] - pq[0] * lq[2];
            const float cz = pq[0] * lq[1] - pq[1] * lq[0];
            const float qd = (lq[0] * pq[0] + lq[1] * pq[1]) + (lq[2] * pq[2] + 0.0f);
            mq[0] = (cx + lq[0] * pw) + lw * pq[0];
            mq[1] = (cy + lq[1] * pw) + lw * pq[1];
            mq[2] = (cz + lq[2] * pw) + lw * pq[2];
            mq[3] = (lw * pw) - qd;
            for (int k = 0; k < 4; ++k) ms[k] = ps[k] * ls[k];
        }
        flags[i] &= ~2u;
    }
}

static void test_skeleton_and_world(void) {
    /* Build synthetic 3-bone hierarchy: root (0) -> child (1) -> grandchild (2). */
    const int32_t nbones = 3;
    const int16_t parents[3] = {-1, 0, 1};
    _Alignas(16) float local_pose[3 * 12] = {
        /* bone 0: pos(1,2,3), 90deg Y, scale(1,2,1) */
        1, 2, 3, 0,   0, 0.70710678f, 0, 0.70710678f,   1, 2, 1, 1,
        /* bone 1: pos(0,5,0), 90deg X, scale(2,1,0.5) */
        0, 5, 0, 0,   0.70710678f, 0, 0, 0.70710678f,   2, 1, 0.5f, 1,
        /* bone 2: pos(-2,1,4), arbitrary quat, scale(1,1,3) */
        -2, 1, 4, 0,  0.3f, -0.5f, 0.7f, -0.4f,         1, 1, 3, 1,
    };
    ref_quat_norm(local_pose + 2 * 12 + 4);

    _Alignas(16) float model_got[3 * 12], model_exp[3 * 12];
    memset(model_got, 0, sizeof(model_got));
    memset(model_exp, 0, sizeof(model_exp));
    uint32_t flags_got[3] = {2 | 4, 2, 2 | 8};
    uint32_t flags_exp[3] = {2 | 4, 2, 2 | 8};

    uint8_t hka_skel[0x40];
    memset(hka_skel, 0, sizeof(hka_skel));
    const uint64_t parents_ptr = (uint64_t)(uintptr_t)parents;
    memcpy(hka_skel + 0x18, &parents_ptr, 8);
    memcpy(hka_skel + 0x30, &nbones, 4);

    uint8_t obj60[0x80];
    memset(obj60, 0, sizeof(obj60));
    uint64_t vtbl60[16] = {0};
    vtbl60[0x40 / 8] = MOCK_FN_GET_BONES;
    const uint64_t vtbl60_ptr = (uint64_t)(uintptr_t)vtbl60;
    memcpy(obj60 + 0x00, &vtbl60_ptr, 8);

    uint8_t *pose = obj60 + 0x38;
    const uint64_t hka_ptr = (uint64_t)(uintptr_t)hka_skel;
    const uint64_t local_ptr = (uint64_t)(uintptr_t)local_pose;
    const uint64_t model_ptr = (uint64_t)(uintptr_t)model_got;
    const uint64_t flags_ptr = (uint64_t)(uintptr_t)flags_got;
    memcpy(pose + 0x00, &hka_ptr, 8);
    memcpy(pose + 0x08, &local_ptr, 8);
    memcpy(pose + 0x18, &model_ptr, 8);
    memcpy(pose + 0x28, &flags_ptr, 8);
    pose[0x38] = 0; /* dirty */

    /* Bone map has 4 entries: [2, -1 (fallback!), 0, 1] */
    int16_t map_data[4] = {2, -1, 0, 1};
    struct { uint32_t count; uint32_t pad; const int16_t *data; } bone_map = {4, 0, map_data};

    uint8_t obj40[0x10];
    uint64_t vtbl40[16] = {0};
    vtbl40[0x28 / 8] = MOCK_FN_GET_WORLD;
    vtbl40[0x30 / 8] = MOCK_FN_FALLBACK_BONE;
    const uint64_t vtbl40_ptr = (uint64_t)(uintptr_t)vtbl40;
    memcpy(obj40, &vtbl40_ptr, 8);

    uint64_t obj40_holder = (uint64_t)(uintptr_t)obj40;
    uint64_t obj60_holder = (uint64_t)(uintptr_t)obj60;
    uint8_t skel[0x90];
    memset(skel, 0, sizeof(skel));
    const uint64_t h40 = (uint64_t)(uintptr_t)&obj40_holder;
    const uint64_t h60 = (uint64_t)(uintptr_t)&obj60_holder;
    const uint64_t bm_ptr = (uint64_t)(uintptr_t)&bone_map;
    memcpy(skel + 0x40, &h40, 8);
    memcpy(skel + 0x60, &h60, 8);
    memcpy(skel + 0x78, &bm_ptr, 8);

    /* Null/empty edge cases */
    _Alignas(16) float out[4 * 12];
    memset(out, 0, sizeof(out));
    uint8_t skel_null[0x90];
    memset(skel_null, 0, sizeof(skel_null));
    assert(get_bone_matrices_core(NULL, skel_null, (uint8_t *)out, 4, 0) == 0);
    assert(get_bone_matrices_core(NULL, skel, (uint8_t *)out, 0, 0) == 0);
    assert(get_bone_matrices_core(NULL, skel, (uint8_t *)out, 4, 4) == 0);
    assert(get_bone_matrices_core(NULL, skel, (uint8_t *)out, 4, 10) == 0);

    /* Request first=1, count=10 (clamps to 3: map indices 1(-1 fallback), 2(bone 0), 3(bone 1)). */
    g_mock_fallback_bone_calls = 0;
    uint32_t n = get_bone_matrices_core(NULL, skel, (uint8_t *)out, 10, 1);
    assert(n == 3);
    assert(pose[0x38] == 1);
    assert(g_mock_fallback_bone_calls == 1);
    assert(g_mock_last_fallback_idx == 1);

    ref_sync_model(nbones, parents, local_pose, model_exp, flags_exp);
    for (int i = 0; i < 3; ++i) assert(flags_got[i] == flags_exp[i]);
    for (int k = 0; k < 3 * 12; ++k) {
        assert_f32_exact(model_got[k], model_exp[k], "sync_model", k);
    }

    /* Slot 0 came from fallback for idx=1 */
    for (int k = 0; k < 12; ++k) assert_f32_exact(out[k], 1001.0f + (float)k * 0.01f, "fallback", k);
    /* Slot 1 = bone 0 */
    float exp0[12], exp1[12];
    ref_qs_to_mat3x4(model_exp + 0 * 12, exp0);
    ref_qs_to_mat3x4(model_exp + 1 * 12, exp1);
    for (int k = 0; k < 12; ++k) assert_f32_exact(out[12 + k], exp0[k], "bone0", k);
    for (int k = 0; k < 12; ++k) assert_f32_exact(out[24 + k], exp1[k], "bone1", k);

    /* Test getWorldBoneMatrices with non-trivial affine world transform */
    const float wmat[16] = {
        2.0f,  0.5f, -0.25f, 0.0f,
       -0.5f,  1.5f,  0.75f, 0.0f,
        0.25f,-0.5f,  3.0f,  0.0f,
       10.0f, -20.0f, 30.0f, 1.0f,
    };
    memcpy(g_mock_world_mat, wmat, sizeof(wmat));
    g_mock_get_world_calls = 0;
    g_mock_get_bones_calls = 0;
    g_mock_get_world_ret = 0;
    assert(get_world_bone_matrices_core(NULL, skel, (uint8_t *)out, 2, 0) == 0);
    assert(g_mock_get_world_calls == 1 && g_mock_get_bones_calls == 0);

    g_mock_get_world_ret = 1;
    g_mock_get_bones_ret = 0;
    assert(get_world_bone_matrices_core(NULL, skel, (uint8_t *)out, 2, 0) == 0);

    g_mock_get_bones_ret = 2;
    assert(get_world_bone_matrices_core(NULL, skel, (uint8_t *)out, 2, 1) == 2);
    assert(g_mock_last_bones_args[0] == 2.0f && g_mock_last_bones_args[1] == 1.0f);
    for (int b = 0; b < 2; ++b) {
        const float r[12] = {
            1.0f, 0.0f, 0.0f, (float)b + 1.0f,
            0.0f, 1.0f, 0.0f, (float)b + 2.0f,
            0.0f, 0.0f, 1.0f, (float)b + 3.0f,
        };
        for (int c = 0; c < 4; ++c) {
            const float tx = (c == 3) ? wmat[12] : 0.0f;
            const float ty = (c == 3) ? wmat[13] : 0.0f;
            const float tz = (c == 3) ? wmat[14] : 0.0f;
            const float e0 = ((r[0 + c] * wmat[0] + r[4 + c] * wmat[4]) + r[8 + c] * wmat[8]) + tx;
            const float e1 = ((r[0 + c] * wmat[1] + r[4 + c] * wmat[5]) + r[8 + c] * wmat[9]) + ty;
            const float e2 = ((r[0 + c] * wmat[2] + r[4 + c] * wmat[6]) + r[8 + c] * wmat[10]) + tz;
            assert_f32_close(out[b * 12 + 0 + c], e0, 0.0f, "world_r0", b * 4 + c);
            assert_f32_close(out[b * 12 + 4 + c], e1, 0.0f, "world_r1", b * 4 + c);
            assert_f32_close(out[b * 12 + 8 + c], e2, 0.0f, "world_r2", b * 4 + c);
        }
    }

    /* Also verify direct fast-path bypasses bbcpu_call when vtbl60[0x40] == image_base + 0x1d34880 */
    g_skel_image_base = 0x50000000ull;
    g_has_get_bone_matrices = 1;
    vtbl60[0x40 / 8] = g_skel_image_base + GET_BONE_MATRICES_OFFSET;
    uint8_t fake_obj60[0x90];
    memset(fake_obj60, 0, sizeof(fake_obj60));
    memcpy(fake_obj60 + 0x00, &vtbl60_ptr, 8);
    memcpy(fake_obj60 + 0x40, &h40, 8);
    memcpy(fake_obj60 + 0x60, &h60, 8);
    memcpy(fake_obj60 + 0x78, &bm_ptr, 8);
    uint64_t fake_s60_holder = (uint64_t)(uintptr_t)fake_obj60;
    uint8_t skel2[0x90];
    memcpy(skel2, skel, sizeof(skel2));
    uint64_t fake_h60 = (uint64_t)(uintptr_t)&fake_s60_holder;
    memcpy(skel2 + 0x60, &fake_h60, 8);
    g_mock_get_bones_calls = 0;
    g_mock_fallback_bone_calls = 0;
    assert(get_world_bone_matrices_core(NULL, skel2, (uint8_t *)out, 1, 2) == 1);
    assert(g_mock_get_bones_calls == 0);
    assert(g_mock_fallback_bone_calls == 0);
    for (int c = 0; c < 4; ++c) {
        const float tx = (c == 3) ? wmat[12] : 0.0f;
        const float ty = (c == 3) ? wmat[13] : 0.0f;
        const float tz = (c == 3) ? wmat[14] : 0.0f;
        const float e0 = ((exp0[0 + c] * wmat[0] + exp0[4 + c] * wmat[4]) + exp0[8 + c] * wmat[8]) + tx;
        const float e1 = ((exp0[0 + c] * wmat[1] + exp0[4 + c] * wmat[5]) + exp0[8 + c] * wmat[9]) + ty;
        const float e2 = ((exp0[0 + c] * wmat[2] + exp0[4 + c] * wmat[6]) + exp0[8 + c] * wmat[10]) + tz;
        assert_f32_exact(out[0 + c], e0, "direct_world_r0", c);
        assert_f32_exact(out[4 + c], e1, "direct_world_r1", c);
        assert_f32_exact(out[8 + c], e2, "direct_world_r2", c);
    }

    printf("PASS: test_skeleton_and_world (syncModelSpace + getBoneMatrices + getWorldBoneMatrices + direct fast-path, bit-exact)\n");
}

static void test_inverse_bone(void) {
    uint64_t skel[13] = {0}, vt[7] = {0};
    uint64_t obj = (uintptr_t)vt, holder = (uintptr_t)&obj;
    vt[5] = MOCK_FN_GET_WORLD;
    vt[6] = 0x44440000;
    float out[13] = {0};
    out[12] = 77;
    assert(!native_inverse_bone(skel, out, -2));
    skel[8] = (uintptr_t)&holder;
    g_mock_get_world_ret = 1;
    assert(!native_inverse_bone(skel, out, -2));
    skel[12] = (uintptr_t)&holder;
    g_mock_get_world_ret = 0;
    assert(!native_inverse_bone(skel, out, -2));
    g_mock_get_world_ret = 1;
    const float world[16] = {2,0,0,0, 1,1,0,0, 0,0,-1,0, 4,2,3,1};
    memcpy(g_mock_world_mat, world, sizeof(world));
    for (int i = 0; i < 12; ++i) mock_bone[i] = (float)i + 1;
    assert(!native_inverse_bone(skel, out, -2));
    assert(!memcmp(out, mock_bone, sizeof(mock_bone)));
    mock_result = 0x80000007u;
    struct BbCpu cpu = {0};
    uint64_t stack[] = {0x9988, 0};
    cpu.r[4] = (uintptr_t)stack;
    cpu.r[7] = (uintptr_t)skel;
    cpu.r[6] = (uintptr_t)out;
    cpu.r[2] = UINT64_MAX - 1;
    cpu.r[3] = 123;
    cpu.r[15] = 456;
    expected_cpu = &cpu;
    native_inverse_bone_rc(&cpu);
    expected_cpu = NULL;
    assert(cpu.r[0] == mock_result && cpu.rip == stack[0] && cpu.r[4] == (uintptr_t)(stack + 1));
    assert(cpu.r[3] == 123 && cpu.r[15] == 456 && out[12] == 77);
    for (int j = 0; j < 4; ++j) {
        assert(out[j] == -2 - (j == 3));
        assert(out[4+j] == mock_bone[4+j] - 2*(j == 3));
        assert(out[8+j] == -mock_bone[8+j] + 3*(j == 3));
    }
    /* A dense projective matrix exercises all minors, including the last row. */
    const float dense[16] = {1,2,4,1, 3,1,1,0, 1,0,2,3, 2,1,3,1};
    memcpy(g_mock_world_mat, dense, sizeof(dense));
    memset(mock_bone, 0, sizeof(mock_bone));
    mock_bone[0] = mock_bone[5] = mock_bone[10] = 1;
    assert(native_inverse_bone(skel, out, -2) == mock_result);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) {
        float dot = 0;
        for (int k = 0; k < 4; ++k) dot += out[4*i+k] * dense[4*j+k];
        assert(fabsf(dot - (i == j)) < 1e-5f);
    }
    memset(g_mock_world_mat, 0, sizeof(g_mock_world_mat));
    native_inverse_bone(skel, out, -2);
    for (int i = 0; i < 12; ++i) assert(isnan(out[i]));
    g_mock_world_mat[0] = NAN;
    native_inverse_bone(skel, out, -2);
    for (int i = 0; i < 12; ++i) assert(isnan(out[i]));
    const char *path = getenv("BB_EBOOT_ELF");
    if (path && *path) {
        FILE *f = fopen(path, "rb");
        uint8_t code[0x3a5];
        assert(f && !fseek(f, 0x4000 + 0x1d333b0, SEEK_SET));
        assert(fread(code, 1, sizeof(code), f) == sizeof(code));
        fclose(f);
        assert(skel_fnv1a_64(code, sizeof(code)) == 0x46bcd51b314d06e7ull);
        code[sizeof(code)-1] ^= 1;
        assert(skel_fnv1a_64(code, sizeof(code)) != 0x46bcd51b314d06e7ull);
    }
}

int main(void) {
    test_qs_transform_to_matrix();
    test_solve_bend_stiffness();
    test_skeleton_and_world();
    test_inverse_bone();
    printf("ALL SKEL/HAVOK UNIT TESTS PASSED!\n");
    return 0;
}
