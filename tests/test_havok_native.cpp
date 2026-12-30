/* Standalone unit tests for the Havok ARM64/NEON kernels in runtime_havok_native.c:
 *   - 0x6db9e0  (262 B):  hk::Quaternion::unpack40
 *   - 0x76b150  (2547 B): "TtMesh Mesh Deform" (all 4 store/normal paths, stack & heap frames)
 *   - 0x254d030 (1668 B): hkaSplineCompressedAnimation::sampleVector (degrees 1/2/3, static/default/spline)
 *   - 0x254f070 (1219 B): hkaSplineCompressedAnimation::sampleRotation (degrees 1/2/3, static/identity/spline)
 *   - 0x2575d60 (649 B):  "TtBuild Triangle Transforms" (mode 0: safe rsqrt)
 *   - 0x2575ff0 (640 B):  "TtBuild Triangle Transforms" (mode 2: rcp)
 *   - 0x2576270 (610 B):  "TtBuild Triangle Transforms" (mode 1/default: raw)
 *   - 0x0b6bcb0 (307 B):  hkpConvexVerticesShape::findClosestVertex
 *   - 0x0b489f0 (317 B):  hkpConvexVerticesShape::getAabb
 *
 * Links against runtime_havok_native.c compiled as strict C11 with mocked bbcpu registration
 * hooks, testing both ABI and _rc entrypoints plus real eboot.elf raw & patched FNV-1a hashes
 * when eboot.elf is available.
 *
 * Build & run (macOS arm64):
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -arch arm64 -DBB_HAVE_BBCPU \
 *      -DBB_HAVOK_NATIVE_TEST_EXPORTS \
 *      -Ibloodborne-ios/runtime/src -Ibloodborne-ios/runtime/bbcpu/src \
 *      -c bloodborne-ios/runtime/src/runtime_havok_native.c -o /tmp/runtime_havok_native.o
 *   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -arch arm64 \
 *      -DBB_HAVOK_NATIVE_TEST_EXPORTS \
 *      bloodborne-ios/runtime/tests/test_havok_native.cpp /tmp/runtime_havok_native.o \
 *      -lm -o /tmp/test_havok_native && /tmp/test_havok_native
 */
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#pragma STDC FP_CONTRACT OFF

struct BbGuestRegs {
    uint64_t r[16];
    uint64_t rip;
    uint64_t flags;
};

struct BbCpu {
    BbGuestRegs regs;
    uint8_t pad[0x298 - sizeof(BbGuestRegs)];
    uint64_t fs_base;
    uint8_t tail[0x20];
};
static_assert(offsetof(BbCpu, fs_base) == 0x298, "BbCpu::fs_base offset mismatch");

using BbNativeRc = void (*)(BbCpu *);

struct RegisteredHook {
    const void *native_fn = nullptr;
    BbNativeRc rc_fn = nullptr;
    size_t excl_size = 0;
};

static std::unordered_map<uint64_t, RegisteredHook> g_hooks;
static uint64_t g_mock_tsc = 0x100;
static int g_mock_native_calls = 0;

extern "C" {
void runtime_havok_native_load(uint64_t image_base);
#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
void runtime_havok_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                         uint64_t *out_offsets, size_t *out_sizes,
                                         int max_count, int *out_count);
#endif

void *bb_low_malloc(size_t size) { return std::malloc(size); }
void bb_low_free(void *ptr) { std::free(ptr); }

int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uint64_t address, const void *fn) { g_hooks[address].native_fn = fn; }
void bbcpu_set_native_rc(uint64_t address, BbNativeRc fn) { g_hooks[address].rc_fn = fn; }
void bbcpu_recomp_exclude(uint64_t address, size_t size) { g_hooks[address].excl_size = size; }
void bbcpu_note_native_call(void) { ++g_mock_native_calls; }
void bbcpu_note_native_call_cpu(BbCpu *cpu) { (void)cpu; ++g_mock_native_calls; }
uint64_t bbcpu_tsc(void) { return g_mock_tsc++; }
BbGuestRegs *bbcpu_rc_regs(BbCpu *cpu) { return &cpu->regs; }
}

namespace {

enum : uint64_t {
    OFF_QUAT_UNPACK40 = 0x6db9e0u,
    SIZE_QUAT_UNPACK40 = 0x106u,

    OFF_MESH_DEFORM = 0x76b150u,
    SIZE_MESH_DEFORM = 0x9f3u,

    OFF_SPLINE_VEC = 0x254d030u,
    SIZE_SPLINE_VEC = 0x684u,

    OFF_SPLINE_ROT = 0x254f070u,
    SIZE_SPLINE_ROT = 0x4c3u,

    OFF_TRI_NORM = 0x2575d60u,
    SIZE_TRI_NORM = 0x289u,

    OFF_TRI_RCP = 0x2575ff0u,
    SIZE_TRI_RCP = 0x280u,

    OFF_TRI_RAW = 0x2576270u,
    SIZE_TRI_RAW = 0x262u,

    OFF_CONVEX_CLOSEST = 0x0b6bcb0u,
    SIZE_CONVEX_CLOSEST = 0x133u,

    OFF_CONVEX_GET_AABB = 0x0b489f0u,
    SIZE_CONVEX_GET_AABB = 0x13du,

    MONITOR_TLS_OFFSET_SLOT = 0x53e4100u,
    STR_MESH_DEFORM_BEGIN = 0x47b2f61u,
    STR_MESH_DEFORM_END = 0x47b2f74u,
    STR_BUILD_TRI_XFORM_BEGIN = 0x47b2f77u,
};

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float bits_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

bool bits_eq(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return f32_bits(a) == f32_bits(b);
}

int32_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return (std::isnan(a) && std::isnan(b)) ? 0 : INT32_MAX;
    int64_t ia = static_cast<int32_t>(f32_bits(a));
    int64_t ib = static_cast<int32_t>(f32_bits(b));
    if (ia < 0) ia = -0x80000000LL - ia;
    if (ib < 0) ib = -0x80000000LL - ib;
    const int64_t d = ia >= ib ? (ia - ib) : (ib - ia);
    return d > INT32_MAX ? INT32_MAX : static_cast<int32_t>(d);
}

void assert_f32_exact(float got, float exp, const char *label, int idx) {
    if (!bits_eq(got, exp)) {
        std::fprintf(stderr, "FAIL %s[%d]: got=%.9g (0x%08x) exp=%.9g (0x%08x)\n",
                     label, idx, got, f32_bits(got), exp, f32_bits(exp));
        std::abort();
    }
}

/* Exact SSE instruction-order reference for f_6db9e0. */
void ref_quat_unpack40(uint64_t raw, float out[4]) {
    uint8_t b[8];
    std::memcpy(b, &raw, 8);
    // vpshufb with 0x47a9ea0 = {0x00000100, 0x00000201, 0x00000403, 0x00000000}
    uint32_t u0 = (static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8)) & 0xfffu;
    uint32_t u1 = ((static_cast<uint32_t>(b[1]) | (static_cast<uint32_t>(b[2]) << 8)) >> 4) & 0xfffu;
    uint32_t u2 = (static_cast<uint32_t>(b[3]) | (static_cast<uint32_t>(b[4]) << 8)) & 0xfffu;
    uint32_t u3 = 0x7ffu;

    const float bias = -2047.0f;           // 0x47a9ec0 = 0xc4ffe000
    const float scale = bits_f32(0x39b51b97u); // 0x47a9ed0
    const float f0 = (static_cast<float>(static_cast<int32_t>(u0)) + bias) * scale;
    const float f1 = (static_cast<float>(static_cast<int32_t>(u1)) + bias) * scale;
    const float f2 = (static_cast<float>(static_cast<int32_t>(u2)) + bias) * scale;
    const float f3 = (static_cast<float>(static_cast<int32_t>(u3)) + bias) * scale;

    const float dot = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3); // vdpps 0xff
    const float rem = 1.0f - dot;
    float miss = (rem <= 0.0f) ? 0.0f : (rem * (1.0f / std::sqrt(rem)));
    uint32_t dword1 = static_cast<uint32_t>(raw >> 32);
    if ((dword1 & 0x40u) == 0x40u) {
        miss = bits_f32(f32_bits(miss) ^ 0x80000000u);
    }

    switch (dword1 & 0x30u) {
    case 0x00u: out[0] = miss; out[1] = f0;   out[2] = f1;   out[3] = f2;   break;
    case 0x10u: out[0] = f0;   out[1] = miss; out[2] = f1;   out[3] = f2;   break;
    case 0x20u: out[0] = f0;   out[1] = f1;   out[2] = miss; out[3] = f2;   break;
    case 0x30u: out[0] = f0;   out[1] = f1;   out[2] = f2;   out[3] = miss; break;
    default:    out[0] = f0;   out[1] = f1;   out[2] = f2;   out[3] = f3;   break;
    }
}

/* Exact SSE reference for 0x2575d60 (mode 0), 0x2575ff0 (mode 2), 0x2576270 (other). */
void ref_build_tri_xform(const uint8_t *deform_data, const uint8_t *sim_mesh,
                         float *out_frames, int mode) {
    uint32_t num_sel = 0;
    std::memcpy(&num_sel, deform_data + 0x28, 4);
    uint64_t pos_ptr = 0, tri_ptr = 0, sel_ptr = 0;
    std::memcpy(&pos_ptr, sim_mesh + 0x10, 8);
    std::memcpy(&tri_ptr, sim_mesh + 0x28, 8);
    std::memcpy(&sel_ptr, deform_data + 0x20, 8);
    uint32_t num_tris = 0;
    std::memcpy(&num_tris, sim_mesh + 0x30, 4);

    const float *positions = reinterpret_cast<const float *>(pos_ptr);
    const uint16_t *tris = reinterpret_cast<const uint16_t *>(tri_ptr);
    const uint16_t *sel = reinterpret_cast<const uint16_t *>(sel_ptr);
    const uint32_t count = num_sel ? num_sel : num_tris;
    const float one_third = bits_f32(0x3eaaaaabu);

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t ti = num_sel ? sel[i] : i;
        const float *v0 = positions + static_cast<size_t>(tris[ti * 3 + 0]) * 4;
        const float *v1 = positions + static_cast<size_t>(tris[ti * 3 + 1]) * 4;
        const float *v2 = positions + static_cast<size_t>(tris[ti * 3 + 2]) * 4;
        float c[4], e0[4], e1[4], n[4];
        for (int k = 0; k < 4; ++k) {
            c[k] = ((v0[k] + v1[k]) + v2[k]) * one_third;
            e0[k] = v0[k] - c[k];
            e1[k] = v1[k] - c[k];
        }
        n[0] = e0[1] * e1[2] - e0[2] * e1[1];
        n[1] = e0[2] * e1[0] - e0[0] * e1[2];
        n[2] = e0[0] * e1[1] - e0[1] * e1[0];
        n[3] = e0[3] * e1[3] - e0[3] * e1[3];

        const float dot = (n[0] * n[0] + n[1] * n[1]) + (n[2] * n[2] + 0.0f);
        if (mode == 0) {
            const float inv = (dot <= 0.0f) ? 0.0f : (1.0f / std::sqrt(dot));
            for (int k = 0; k < 4; ++k) n[k] = n[k] * inv;
        } else if (mode == 2) {
            const float inv = 1.0f / dot;
            for (int k = 0; k < 4; ++k) n[k] = inv * n[k];
        }

        e0[3] = 0.0f;
        e1[3] = 0.0f;
        n[3] = 0.0f;
        c[3] = 1.0f;
        float *dst = out_frames + static_cast<size_t>(i) * 16;
        std::memcpy(dst + 0, e0, 16);
        std::memcpy(dst + 4, e1, 16);
        std::memcpy(dst + 8, n, 16);
        std::memcpy(dst + 12, c, 16);
    }
}

void ref_mesh_deform(const uint8_t *deform_data, const uint8_t *sim_mesh, const uint8_t *out_bufs) {
    uint32_t num_tris = 0;
    std::memcpy(&num_tris, sim_mesh + 0x30, 4);
    if (num_tris == 0) return;

    uint32_t num_sel = 0;
    std::memcpy(&num_sel, deform_data + 0x28, 4);
    uint32_t count = num_sel ? num_sel : num_tris;
    int mode = 0;
    std::memcpy(&mode, deform_data + 0x5c, 4);

    std::vector<float> frames(static_cast<size_t>(count) * 16);
    ref_build_tri_xform(deform_data, sim_mesh, frames.data(), mode);

    float a[4][4], b[4][4], m[4][4];
    std::memcpy(a, sim_mesh + 0x80, sizeof(a));
    std::memcpy(b, out_bufs + 0xc0, sizeof(b));
    for (int j = 0; j < 4; ++j) {
        m[0][j] = (a[0][0] * b[0][j] + a[0][1] * b[1][j]) + a[0][2] * b[2][j];
        m[1][j] = (b[2][j] * a[1][2]) + (b[0][j] * a[1][0] + b[1][j] * a[1][1]);
        m[2][j] = (b[2][j] * a[2][2]) + (b[0][j] * a[2][0] + b[1][j] * a[2][1]);
        m[3][j] = (b[2][j] * a[3][2]) + ((b[1][j] * a[3][1]) + ((b[0][j] * a[3][0]) + b[3][j]));
    }
    for (uint32_t i = 0; i < count; ++i) {
        float c[4][4], r[4][4];
        std::memcpy(c, frames.data() + static_cast<size_t>(i) * 16, sizeof(c));
        for (int j = 0; j < 4; ++j) {
            r[0][j] = (m[2][j] * c[0][2]) + (m[0][j] * c[0][0] + m[1][j] * c[0][1]);
            r[1][j] = (m[2][j] * c[1][2]) + (m[0][j] * c[1][0] + m[1][j] * c[1][1]);
            r[2][j] = (m[2][j] * c[2][2]) + (m[0][j] * c[2][0] + m[1][j] * c[2][1]);
            r[3][j] = (m[2][j] * c[3][2]) + ((m[1][j] * c[3][1]) + (m[3][j] + m[0][j] * c[3][0]));
        }
        std::memcpy(frames.data() + static_cast<size_t>(i) * 16, r, sizeof(r));
    }

    uint64_t xform_ptr = 0, start_ptr = 0, pos_ptr = 0, nrm_ptr = 0;
    std::memcpy(&xform_ptr, deform_data + 0x30, 8);
    std::memcpy(&start_ptr, deform_data + 0x40, 8);
    std::memcpy(&pos_ptr, out_bufs + 0x10, 8);
    std::memcpy(&nrm_ptr, out_bufs + 0x38, 8);

    uint16_t first_vert = 0, last_vert = 0;
    std::memcpy(&first_vert, deform_data + 0x58, 2);
    std::memcpy(&last_vert, deform_data + 0x5a, 2);
    int32_t num_verts = static_cast<int32_t>(last_vert) - static_cast<int32_t>(first_vert) + 1;
    uint32_t pos_stride = out_bufs[0x1c];
    uint32_t nrm_stride = out_bufs[0x44];
    uint32_t pos_flags = 0;
    std::memcpy(&pos_flags, out_bufs + 0x20, 4);
    uint32_t pos_aligned = pos_flags & 1u;
    uint32_t nrm_aligned = out_bufs[0x48] & 1u;
    uint8_t has_normals = deform_data[0x60];

    const uint8_t *xforms = reinterpret_cast<const uint8_t *>(xform_ptr);
    const uint16_t *starts = reinterpret_cast<const uint16_t *>(start_ptr);
    uint8_t *pos_out = reinterpret_cast<uint8_t *>(pos_ptr) + static_cast<size_t>(pos_stride) * first_vert;
    uint8_t *nrm_out = reinterpret_cast<uint8_t *>(nrm_ptr) + static_cast<size_t>(nrm_stride) * first_vert;

    for (int32_t v = 0; v < num_verts; ++v) {
        uint16_t s0 = starts[v];
        uint16_t s1 = starts[v + 1];
        if (static_cast<int32_t>(s1) - static_cast<int32_t>(s0) > 0) {
            float acc_p[4] = {}, acc_n[4] = {};
            for (uint32_t k = s0; k < s1; ++k) {
                const uint8_t *rec = xforms + static_cast<size_t>(k) * 0x30;
                uint16_t fi = 0;
                float w = 0.0f, lp[4], ln[4];
                std::memcpy(lp, rec + 0x00, 16);
                std::memcpy(ln, rec + 0x10, 16);
                std::memcpy(&fi, rec + 0x20, 2);
                std::memcpy(&w, rec + 0x24, 4);
                float tc[4][4];
                std::memcpy(tc, frames.data() + static_cast<size_t>(fi) * 16, sizeof(tc));
                for (int j = 0; j < 4; ++j) {
                    float tp = (((tc[0][j] * lp[0]) + tc[3][j]) + tc[1][j] * lp[1]) + tc[2][j] * lp[2];
                    acc_p[j] = acc_p[j] + (tp * w);
                    if (has_normals) {
                        float tn = (tc[2][j] * ln[2]) + (tc[0][j] * ln[0] + tc[1][j] * ln[1]);
                        acc_n[j] = acc_n[j] + (w * tn);
                    }
                }
            }
            if (has_normals) {
                float dot = (acc_n[0] * acc_n[0] + acc_n[1] * acc_n[1]) + (acc_n[2] * acc_n[2] + 0.0f);
                float inv = (dot <= 0.0f) ? 0.0f : (1.0f / std::sqrt(dot));
                float out_n[4];
                for (int j = 0; j < 4; ++j) out_n[j] = acc_n[j] * inv;
                std::memcpy(pos_out, acc_p, (pos_aligned && nrm_aligned) ? 16 : 12);
                std::memcpy(nrm_out, out_n, (pos_aligned && nrm_aligned) ? 16 : 12);
            } else {
                std::memcpy(pos_out, acc_p, pos_aligned ? 16 : 12);
            }
        }
        pos_out += pos_stride;
        if (has_normals) nrm_out += nrm_stride;
    }
}

void call_rc3(BbNativeRc fn, uint64_t rdi, uint64_t rsi, uint64_t rdx, uint64_t fs_base = 0) {
    BbCpu cpu{};
    uint64_t fake_stack[2] = {0xdeadbeefcafebabeull, 0};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&fake_stack[0]);
    cpu.regs.r[7] = rdi;
    cpu.regs.r[6] = rsi;
    cpu.regs.r[2] = rdx;
    cpu.fs_base = fs_base;
    fn(&cpu);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&fake_stack[1]));
    assert(cpu.regs.rip == 0xdeadbeefcafebabeull);
}

const char *find_eboot_elf() {
    if (const char *env = std::getenv("BB_EBOOT_ELF")) {
        if (*env) {
            std::ifstream ifs(env, std::ios::binary);
            if (ifs) return env;
        }
    }
    static const char *const kCandidates[] = {
        "recomp/out/eboot.elf",
        "../../recomp/out/eboot.elf",
        "bloodborne-ios/runtime/recomp/out/eboot.elf",
    };
    for (const char *cand : kCandidates) {
        std::ifstream ifs(cand, std::ios::binary);
        if (ifs) return cand;
    }
    return nullptr;
}

void set_cpu_xmm_f32(BbCpu &cpu, int idx, float val) {
    const size_t off = 0x90u + static_cast<size_t>(idx) * 0x20u;
    std::memcpy(reinterpret_cast<uint8_t *>(&cpu) + off, &val, sizeof(val));
}

float ref_rcp_nr(float x) {
    const float r0 = 1.0f / x;
    return r0 * (2.0f - (x * r0));
}

uint32_t ref_find_span(uint32_t num_ctrl, uint32_t degree, uint8_t u, const uint8_t *k) {
    if (k[num_ctrl + 1u] <= u) return num_ctrl;
    if (k[0] >= u) return degree;
    int32_t lo = static_cast<int32_t>(degree);
    int32_t hi = static_cast<int32_t>(num_ctrl + 1u);
    int32_t mid = (lo + hi) / 2;
    while (k[mid] > u || k[mid + 1] <= u) {
        if (k[mid] > u) hi = mid;
        else lo = mid;
        mid = (lo + hi) / 2;
    }
    return static_cast<uint32_t>(mid);
}

void ref_bspline_eval(uint32_t degree, const float knots[6], float t,
                      const float cp[4][4], float out[4]) {
    if (degree == 1u) {
        const float l1 = t - knots[0];
        const float r1 = knots[1] - t;
        const float w = l1 * ref_rcp_nr(r1 + l1);
        for (int k = 0; k < 4; ++k) out[k] = cp[0][k] + ((cp[1][k] - cp[0][k]) * w);
    } else if (degree == 2u) {
        const float l1 = t - knots[1], r1 = knots[2] - t;
        const float q1 = ref_rcp_nr(r1 + l1);
        const float b0 = r1 * q1, b1 = l1 * q1;
        const float l2 = t - knots[0], r2 = knots[3] - t;
        const float s2a = b0 * ref_rcp_nr(r1 + l2);
        const float w0 = r1 * s2a;
        const float s2b = b1 * ref_rcp_nr(r2 + l1);
        const float w1 = (l2 * s2a) + (r2 * s2b);
        const float w2 = l1 * s2b;
        for (int k = 0; k < 4; ++k) {
            out[k] = (w2 * cp[2][k]) + ((w0 * cp[0][k]) + (w1 * cp[1][k]));
        }
    } else if (degree == 3u) {
        const float l1 = t - knots[2], r1 = knots[3] - t;
        const float q1 = ref_rcp_nr(r1 + l1);
        const float b0 = r1 * q1, b1 = l1 * q1;
        const float l2 = t - knots[1], r2 = knots[4] - t;
        const float s2a = b0 * ref_rcp_nr(r1 + l2);
        const float c0 = r1 * s2a;
        const float s2b = b1 * ref_rcp_nr(r2 + l1);
        const float c1 = (l2 * s2a) + (r2 * s2b);
        const float c2 = l1 * s2b;
        const float l3 = t - knots[0], r3 = knots[5] - t;
        const float s3a = c0 * ref_rcp_nr(r1 + l3);
        const float w0 = r1 * s3a;
        const float s3b = c1 * ref_rcp_nr(r2 + l2);
        const float w1 = (l3 * s3a) + (r2 * s3b);
        const float s3c = c2 * ref_rcp_nr(r3 + l1);
        const float w2 = (r3 * s3c) + (l2 * s3b);
        const float w3 = l1 * s3c;
        for (int k = 0; k < 4; ++k) {
            out[k] = (w3 * cp[3][k]) + ((w2 * cp[2][k]) + ((w0 * cp[0][k]) + (w1 * cp[1][k])));
        }
    }
}

void ref_spline_sample_rot(const uint8_t **cursor, uint8_t knot_u, uint8_t flags,
                           float out[4], float inv_quant, float t) {
    if ((flags & 0xf0u) == 0u) {
        if ((flags & 0x0fu) == 0u) {
            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;
        } else {
            uint64_t raw = 0;
            std::memcpy(&raw, *cursor, 8);
            ref_quat_unpack40(raw, out);
            *cursor += 5;
        }
        return;
    }
    const uint8_t *base = *cursor;
    uint16_t num_ctrl = 0;
    std::memcpy(&num_ctrl, base, 2);
    const uint32_t degree = base[2];
    const uint8_t *knots_raw = base + 3;
    const uint32_t span = ref_find_span(num_ctrl, degree, knot_u, knots_raw);
    float knots[6] = {};
    if (degree >= 1u && degree <= 3u) {
        for (uint32_t i = 0; i < 2u * degree; ++i) {
            knots[i] = static_cast<float>(knots_raw[span + 1u - degree + i]) * inv_quant;
        }
    }
    const uint8_t *ctrl = base + num_ctrl + degree + 5u;
    float cp[4][4] = {};
    if (degree <= 3u) {
        for (uint32_t i = 0; i <= degree; ++i) {
            uint64_t raw = 0;
            std::memcpy(&raw, ctrl + static_cast<ptrdiff_t>(static_cast<int32_t>(span - degree + i)) * 5, 8);
            ref_quat_unpack40(raw, cp[i]);
        }
    }
    *cursor = ctrl + (num_ctrl * 5u + 5u);
    ref_bspline_eval(degree, knots, t, cp, out);
}

void ref_spline_sample_vec(const uint8_t **cursor, uint8_t knot_u, uint8_t flags,
                           const float def_vec[4], float out[4], float inv_quant, float t) {
    static const uint32_t kPop[8] = {0u, 1u, 1u, 2u, 1u, 2u, 2u, 3u};
    const uint8_t *p = *cursor;
    uint16_t num_ctrl = 0;
    uint32_t degree = 0, span = 0;
    float knots[6] = {};
    if ((flags & 0xf0u) != 0u) {
        const uint8_t *base = p;
        std::memcpy(&num_ctrl, base, 2);
        degree = base[2];
        const uint8_t *knots_raw = base + 3;
        span = ref_find_span(num_ctrl, degree, knot_u, knots_raw);
        if (degree >= 1u && degree <= 3u) {
            for (uint32_t i = 0; i < 2u * degree; ++i) {
                knots[i] = static_cast<float>(knots_raw[span + 1u - degree + i]) * inv_quant;
            }
        }
        p = base + num_ctrl + degree + 5u;
    }
    p = reinterpret_cast<const uint8_t *>((reinterpret_cast<uintptr_t>(p) + 3u) & ~uintptr_t(3u));
    float sval[4] = {}, mn[4] = {}, mx[4] = {};
    for (int a = 0; a < 3; ++a) {
        if (flags & (1u << a)) {
            std::memcpy(&sval[a], p, 4);
            p += 4;
        } else if (flags & (0x10u << a)) {
            std::memcpy(&mn[a], p, 4);
            std::memcpy(&mx[a], p + 4, 4);
            p += 8;
        }
    }
    const uint32_t smask = flags & 0x0fu;
    const uint32_t dmask = (~static_cast<uint32_t>(flags)) & ((~static_cast<uint32_t>(flags)) >> 4) & 0x0fu;
    if ((flags & 0xf0u) == 0u) {
        *cursor = p;
        for (int k = 0; k < 4; ++k) {
            if (smask & (1u << k)) out[k] = sval[k];
            if (dmask & (1u << k)) out[k] = def_vec[k];
        }
        return;
    }
    const uint32_t stride = kPop[(flags >> 4) & 7u];
    const uint8_t *ctrl = p + static_cast<ptrdiff_t>(static_cast<int32_t>((span - degree) * stride)) * 2;
    *cursor = p + (num_ctrl * 2u + 2u) * stride;
    const float inv_u16 = bits_f32(0x37800080u);
    uint16_t raw[4] = {};
    float cp[4][4] = {};
    if (degree <= 3u) {
        for (uint32_t i = 0; i <= degree; ++i) {
            for (int a = 0; a < 3; ++a) {
                if (flags & (0x10u << a)) {
                    std::memcpy(&raw[a], ctrl, 2);
                    ctrl += 2;
                }
            }
            for (int k = 0; k < 4; ++k) {
                float v = mn[k] + ((mx[k] - mn[k]) * (static_cast<float>(raw[k]) * inv_u16));
                if (smask & (1u << k)) v = sval[k];
                if (dmask & (1u << k)) v = def_vec[k];
                cp[i][k] = v;
            }
        }
    }
    ref_bspline_eval(degree, knots, t, cp, out);
}

void test_eboot_hashes(const char *path) {
    if (!path) {
        std::printf("  [skip] eboot.elf not found (set BB_EBOOT_ELF to verify hashes)\n");
        return;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::printf("  [skip] eboot.elf not readable at %s\n", path);
        return;
    }
    std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    uint64_t e_phoff = 0;
    uint16_t e_phentsize = 0, e_phnum = 0;
    std::memcpy(&e_phoff, elf.data() + 32, 8);
    std::memcpy(&e_phentsize, elf.data() + 54, 2);
    std::memcpy(&e_phnum, elf.data() + 56, 2);

    size_t max_va = 0;
    struct Seg { uint64_t vaddr, filesz, offset; };
    std::vector<Seg> segs;
    for (uint16_t i = 0; i < e_phnum; ++i) {
        const uint8_t *p = elf.data() + e_phoff + static_cast<size_t>(i) * e_phentsize;
        uint32_t p_type = 0;
        std::memcpy(&p_type, p, 4);
        if (p_type != 1) continue;
        Seg s{};
        std::memcpy(&s.offset, p + 8, 8);
        std::memcpy(&s.vaddr, p + 16, 8);
        std::memcpy(&s.filesz, p + 32, 8);
        segs.push_back(s);
        max_va = std::max(max_va, static_cast<size_t>(s.vaddr + s.filesz));
    }

    // Only allocate up to 0x2576600 (covers all 5 tested kernels; rest doesn't matter for hash check).
    const size_t img_size = std::min<size_t>(max_va, 0x2577000u);
    std::vector<uint8_t> img(img_size, 0);
    for (const auto &s : segs) {
        if (s.vaddr >= img_size) continue;
        size_t n = std::min<size_t>(s.filesz, img_size - s.vaddr);
        std::memcpy(img.data() + s.vaddr, elf.data() + s.offset, n);
    }

    // 0) Opt-out check (BB_NATIVE_HAVOK=0).
    setenv("BB_NATIVE_HAVOK", "0", 1);
    g_hooks.clear();
    uint64_t base = reinterpret_cast<uint64_t>(img.data());
    runtime_havok_native_load(base);
    assert(g_hooks.empty());

    // 1) Raw eboot.elf bytes must verify & register all 9 tested kernels.
    setenv("BB_NATIVE_HAVOK", "1", 1);
    g_hooks.clear();
    runtime_havok_native_load(base);
    const uint64_t kTested[] = {
        OFF_QUAT_UNPACK40, OFF_MESH_DEFORM, OFF_SPLINE_VEC, OFF_SPLINE_ROT,
        OFF_TRI_NORM, OFF_TRI_RCP, OFF_TRI_RAW, OFF_CONVEX_CLOSEST, OFF_CONVEX_GET_AABB,
    };
    for (uint64_t off : kTested) {
        auto it = g_hooks.find(base + off);
        assert(it != g_hooks.end() && it->second.native_fn && it->second.rc_fn);
    }
    assert(g_hooks[base + OFF_QUAT_UNPACK40].excl_size == SIZE_QUAT_UNPACK40);
    assert(g_hooks[base + OFF_MESH_DEFORM].excl_size == SIZE_MESH_DEFORM);
    assert(g_hooks[base + OFF_SPLINE_VEC].excl_size == SIZE_SPLINE_VEC);
    assert(g_hooks[base + OFF_SPLINE_ROT].excl_size == SIZE_SPLINE_ROT);
    assert(g_hooks[base + OFF_TRI_NORM].excl_size == SIZE_TRI_NORM);
    assert(g_hooks[base + OFF_TRI_RCP].excl_size == SIZE_TRI_RCP);
    assert(g_hooks[base + OFF_TRI_RAW].excl_size == SIZE_TRI_RAW);
    assert(g_hooks[base + OFF_CONVEX_CLOSEST].excl_size == SIZE_CONVEX_CLOSEST);
    assert(g_hooks[base + OFF_CONVEX_GET_AABB].excl_size == SIZE_CONVEX_GET_AABB);

    // 2) Simulate patch_fs_loads (0x64 -> 0x65) on the image and re-verify.
    static const uint8_t FS_PAT[9] = {0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0};
    int fs_patches = 0;
    for (size_t i = 0; i + 9 <= img.size(); ++i) {
        if (std::memcmp(img.data() + i, FS_PAT, 9) == 0) {
            img[i] = 0x65;
            ++fs_patches;
        }
    }
    assert(fs_patches >= 10);
    g_hooks.clear();
    runtime_havok_native_load(base);
    for (uint64_t off : kTested) {
        auto it = g_hooks.find(base + off);
        assert(it != g_hooks.end() && it->second.native_fn && it->second.rc_fn);
    }

    // 3) Negative test: flip 1 byte in each kernel and confirm rejection.
    for (uint64_t off : kTested) {
        img[off + 4] ^= 0xff;
    }
    g_hooks.clear();
    runtime_havok_native_load(base);
    for (uint64_t off : kTested) {
        assert(g_hooks.find(base + off) == g_hooks.end());
    }

    std::printf("  PASS eboot.elf opt-out + raw + patch_fs_loads + negative hash tests (9/9 tested kernels)\n");
}

void test_quat_unpack40() {
    auto hook = g_hooks.at(OFF_QUAT_UNPACK40);
    using Fn = void (*)(const void *, void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    // Exhaustive edge grid: 7^3 * 2 signs * 4 slots = 2744 cases.
    const uint32_t edges[] = {0u, 1u, 2046u, 2047u, 2048u, 4094u, 4095u};
    alignas(16) float got[4], ref[4];
    int cases = 0;
    for (uint32_t slot = 0; slot < 4; ++slot) {
        for (uint32_t sign = 0; sign < 2; ++sign) {
            for (uint32_t a : edges) {
                for (uint32_t b : edges) {
                    for (uint32_t c : edges) {
                        uint64_t raw = static_cast<uint64_t>(a) |
                                       (static_cast<uint64_t>(b) << 12) |
                                       (static_cast<uint64_t>(c) << 24) |
                                       (static_cast<uint64_t>(slot) << 36) |
                                       (static_cast<uint64_t>(sign) << 38);
                        ref_quat_unpack40(raw, ref);
                        fn(&raw, got);
                        for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "quat_edge_abi", k);
                        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(&raw),
                                 reinterpret_cast<uint64_t>(got), 0);
                        for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "quat_edge_rc", k);
                        ++cases;
                    }
                }
            }
        }
    }

    // 100,000 randomized inputs including arbitrary upper bits (bytes 5..7).
    std::mt19937_64 rng(0x5eed27a1u);
    int max_ulp_vs_sqrt = 0;
    int max_ulp_vs_vrsqrte = 0;
    for (int i = 0; i < 100000; ++i) {
        uint64_t raw = rng();
        ref_quat_unpack40(raw, ref);
        fn(&raw, got);
        for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "quat_rand_abi", k);
        if ((i & 7) == 0) {
            call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(&raw),
                     reinterpret_cast<uint64_t>(got), 0);
            for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "quat_rand_rc", k);
        }

        // Compare missing component against direct sqrtf(rem) and ARM64 vrsqrte_f32 estimate.
        uint32_t slot = static_cast<uint32_t>((raw >> 36) & 3u);
        uint32_t u0 = static_cast<uint32_t>(raw & 0xfffu);
        uint32_t u1 = static_cast<uint32_t>((raw >> 12) & 0xfffu);
        uint32_t u2 = static_cast<uint32_t>((raw >> 24) & 0xfffu);
        const float scale = bits_f32(0x39b51b97u);
        float f0 = (static_cast<float>(u0) - 2047.0f) * scale;
        float f1 = (static_cast<float>(u1) - 2047.0f) * scale;
        float f2 = (static_cast<float>(u2) - 2047.0f) * scale;
        float rem = 1.0f - ((f0 * f0 + f1 * f1) + f2 * f2);
        if (rem > 0.0f) {
            float direct = std::sqrt(rem);
            if ((raw >> 38) & 1u) direct = -direct;
            max_ulp_vs_sqrt = std::max(max_ulp_vs_sqrt, ulp_diff(got[slot], direct));
#if defined(__aarch64__) || defined(__ARM_NEON)
            float est = rem * vget_lane_f32(vrsqrte_f32(vdup_n_f32(rem)), 0);
            if ((raw >> 38) & 1u) est = -est;
            max_ulp_vs_vrsqrte = std::max(max_ulp_vs_vrsqrte, ulp_diff(got[slot], est));
#endif
        }
    }

    std::printf("  PASS quat_unpack40: %d edge + 100000 random bit-exact "
                "(max ULP vs sqrtf=%d, vs vrsqrte_f32=%d)\n",
                cases, max_ulp_vs_sqrt, max_ulp_vs_vrsqrte);
}

void test_build_tri_xform() {
    std::mt19937 rng(0x1234abcdU);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    constexpr uint32_t kVerts = 12;
    constexpr uint32_t kTris = 6;
    alignas(16) float positions[kVerts * 4];
    for (uint32_t i = 0; i < kVerts * 4; ++i) positions[i] = dist(rng);
    // Include one degenerate (zero-area) triangle at index 2.
    uint16_t tris[kTris * 3] = {
        0, 1, 2,
        3, 4, 5,
        6, 6, 6,
        7, 8, 9,
        10, 11, 0,
        2, 5, 8,
    };
    uint16_t sel[4] = {5, 2, 0, 3};

    struct ModeSpec { uint64_t off; int mode; const char *name; };
    const ModeSpec modes[] = {
        {OFF_TRI_NORM, 0, "tri_xform_norm"},
        {OFF_TRI_RCP,  2, "tri_xform_rcp"},
        {OFF_TRI_RAW,  1, "tri_xform_raw"},
    };

    for (const auto &ms : modes) {
        auto hook = g_hooks.at(ms.off);
        using Fn = void (*)(const void *, const void *, const void *);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

        for (int use_sel = 0; use_sel < 2; ++use_sel) {
            alignas(16) uint8_t deform[0x80] = {};
            alignas(16) uint8_t sim[0x100] = {};
            uint64_t p_ptr = reinterpret_cast<uint64_t>(positions);
            uint64_t t_ptr = reinterpret_cast<uint64_t>(tris);
            uint64_t s_ptr = reinterpret_cast<uint64_t>(sel);
            uint32_t n_tris = kTris;
            uint32_t n_sel = use_sel ? 4u : 0u;
            std::memcpy(sim + 0x10, &p_ptr, 8);
            std::memcpy(sim + 0x28, &t_ptr, 8);
            std::memcpy(sim + 0x30, &n_tris, 4);
            std::memcpy(deform + 0x20, &s_ptr, 8);
            std::memcpy(deform + 0x28, &n_sel, 4);

            uint32_t count = n_sel ? n_sel : n_tris;
            std::vector<float> got(count * 16, -999.0f), ref(count * 16, -888.0f);
            uint64_t got_ptr = reinterpret_cast<uint64_t>(got.data());

            ref_build_tri_xform(deform, sim, ref.data(), ms.mode);
            fn(deform, sim, &got_ptr);
            for (size_t i = 0; i < ref.size(); ++i) assert_f32_exact(got[i], ref[i], ms.name, (int)i);

            std::fill(got.begin(), got.end(), -777.0f);
            call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(deform),
                     reinterpret_cast<uint64_t>(sim), reinterpret_cast<uint64_t>(&got_ptr));
            for (size_t i = 0; i < ref.size(); ++i) assert_f32_exact(got[i], ref[i], ms.name, (int)i);
        }
    }
    std::printf("  PASS build_tri_xform (modes 0/2/1, sel & seq, degenerate tri, ABI & _rc)\n");
}

void test_mesh_deform() {
    auto hook = g_hooks.at(OFF_MESH_DEFORM);
    using Fn = void (*)(const void *, const void *, const void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    std::mt19937 rng(0xbeef2727U);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::uniform_real_distribution<float> wdist(0.0f, 1.0f);

    // Run both stack path (count <= 256) and heap path (count = 300 > 256).
    for (uint32_t num_tris : {8u, 300u}) {
        const uint32_t num_pos = num_tris + 2;
        std::vector<float> positions(num_pos * 4);
        for (float &v : positions) v = dist(rng);
        std::vector<uint16_t> tris(num_tris * 3);
        for (uint32_t t = 0; t < num_tris; ++t) {
            tris[t * 3 + 0] = static_cast<uint16_t>(t);
            tris[t * 3 + 1] = static_cast<uint16_t>(t + 1);
            tris[t * 3 + 2] = static_cast<uint16_t>(t + 2);
        }
        // Make triangle 1 degenerate to exercise zero-normal guard.
        tris[1 * 3 + 1] = tris[1 * 3 + 0];
        tris[1 * 3 + 2] = tris[1 * 3 + 0];

        std::vector<uint16_t> sel;
        if (num_tris == 8u) sel = {5, 1, 0, 7, 2, 4};

        constexpr uint32_t kTotalVerts = 24;
        constexpr uint16_t kFirst = 3;
        constexpr uint16_t kLast = 20;
        constexpr uint32_t kNumOut = kLast - kFirst + 1;

        std::vector<uint16_t> starts(kNumOut + 1, 0);
        std::vector<uint8_t> xforms;
        uint16_t cur = 0;
        const uint32_t frame_count = sel.empty() ? num_tris : static_cast<uint32_t>(sel.size());
        for (uint32_t v = 0; v < kNumOut; ++v) {
            starts[v] = cur;
            // Vertex 2 has 0 influences (must leave output untouched).
            uint32_t inf = (v == 2) ? 0u : ((v % 3) + 1u);
            for (uint32_t k = 0; k < inf; ++k) {
                uint8_t rec[0x30] = {};
                float lp[4] = {dist(rng), dist(rng), dist(rng), 0.0f};
                float ln[4] = {dist(rng), dist(rng), dist(rng), 0.0f};
                if (v == 5) { ln[0] = ln[1] = ln[2] = 0.0f; } // zero normal test
                uint16_t fi = static_cast<uint16_t>((v * 7 + k * 3) % frame_count);
                float w = wdist(rng);
                std::memcpy(rec + 0x00, lp, 16);
                std::memcpy(rec + 0x10, ln, 16);
                std::memcpy(rec + 0x20, &fi, 2);
                std::memcpy(rec + 0x24, &w, 4);
                xforms.insert(xforms.end(), rec, rec + sizeof(rec));
                ++cur;
            }
        }
        starts[kNumOut] = cur;

        for (int mode : {0, 2, 1}) {
            if (mode == 2 && num_tris == 300u) continue;
            for (int has_nrm = 0; has_nrm < 2; ++has_nrm) {
                for (int aligned = 0; aligned < 2; ++aligned) {
                    alignas(16) uint8_t deform[0x80] = {};
                    alignas(16) uint8_t sim[0x100] = {};
                    alignas(16) uint8_t outb[0x110] = {};

                    // Populate random 4x4 affine matrices in sim+0x80 and outb+0xc0.
                    for (int r = 0; r < 4; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            float va = (c == 3) ? (r == 3 ? 1.0f : 0.0f) : dist(rng);
                            float vb = (c == 3) ? (r == 3 ? 1.0f : 0.0f) : dist(rng);
                            std::memcpy(sim + 0x80 + (r * 4 + c) * 4, &va, 4);
                            std::memcpy(outb + 0xc0 + (r * 4 + c) * 4, &vb, 4);
                        }
                    }

                    uint64_t pos_in_ptr = reinterpret_cast<uint64_t>(positions.data());
                    uint64_t tri_ptr = reinterpret_cast<uint64_t>(tris.data());
                    std::memcpy(sim + 0x10, &pos_in_ptr, 8);
                    std::memcpy(sim + 0x28, &tri_ptr, 8);
                    std::memcpy(sim + 0x30, &num_tris, 4);

                    uint64_t sel_ptr = reinterpret_cast<uint64_t>(sel.data());
                    uint32_t n_sel = static_cast<uint32_t>(sel.size());
                    uint64_t xform_ptr = reinterpret_cast<uint64_t>(xforms.data());
                    uint64_t start_ptr = reinterpret_cast<uint64_t>(starts.data());
                    std::memcpy(deform + 0x20, &sel_ptr, 8);
                    std::memcpy(deform + 0x28, &n_sel, 4);
                    std::memcpy(deform + 0x30, &xform_ptr, 8);
                    std::memcpy(deform + 0x40, &start_ptr, 8);
                    std::memcpy(deform + 0x58, &kFirst, 2);
                    std::memcpy(deform + 0x5a, &kLast, 2);
                    std::memcpy(deform + 0x5c, &mode, 4);
                    deform[0x60] = static_cast<uint8_t>(has_nrm);

                    const uint32_t pos_stride = aligned ? 16u : 20u;
                    const uint32_t nrm_stride = aligned ? 16u : 28u;
                    std::vector<uint8_t> got_pos(kTotalVerts * pos_stride, 0xa5);
                    std::vector<uint8_t> ref_pos(kTotalVerts * pos_stride, 0xa5);
                    std::vector<uint8_t> got_nrm(kTotalVerts * nrm_stride, 0x5a);
                    std::vector<uint8_t> ref_nrm(kTotalVerts * nrm_stride, 0x5a);

                    uint64_t gp = reinterpret_cast<uint64_t>(got_pos.data());
                    uint64_t gn = reinterpret_cast<uint64_t>(got_nrm.data());
                    uint64_t rp = reinterpret_cast<uint64_t>(ref_pos.data());
                    uint64_t rn = reinterpret_cast<uint64_t>(ref_nrm.data());

                    outb[0x1c] = static_cast<uint8_t>(pos_stride);
                    outb[0x44] = static_cast<uint8_t>(nrm_stride);
                    uint32_t pf = aligned ? 1u : 0u;
                    std::memcpy(outb + 0x20, &pf, 4);
                    outb[0x48] = static_cast<uint8_t>(aligned ? 1u : 0u);

                    std::memcpy(outb + 0x10, &rp, 8);
                    std::memcpy(outb + 0x38, &rn, 8);
                    ref_mesh_deform(deform, sim, outb);

                    std::memcpy(outb + 0x10, &gp, 8);
                    std::memcpy(outb + 0x38, &gn, 8);
                    fn(deform, sim, outb);

                    assert(got_pos == ref_pos);
                    assert(got_nrm == ref_nrm);

                    std::fill(got_pos.begin(), got_pos.end(), 0xa5);
                    std::fill(got_nrm.begin(), got_nrm.end(), 0x5a);
                    call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(deform),
                             reinterpret_cast<uint64_t>(sim), reinterpret_cast<uint64_t>(outb));
                    assert(got_pos == ref_pos);
                    assert(got_nrm == ref_nrm);
                }
            }
        }
    }

    // Early-out when sim_mesh->num_tris == 0 (no writes).
    {
        alignas(16) uint8_t deform[0x80] = {};
        alignas(16) uint8_t sim[0x100] = {};
        alignas(16) uint8_t outb[0x110] = {};
        fn(deform, sim, outb);
        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(deform),
                 reinterpret_cast<uint64_t>(sim), reinterpret_cast<uint64_t>(outb));
    }

    std::printf("  PASS mesh_deform (stack & heap frames, modes 0/2/1, 4 store/normal paths, "
                "empty range, zero tri, ABI & _rc)\n");
}

void test_spline_sample_rot() {
    auto hook = g_hooks.at(OFF_SPLINE_ROT);
    using Fn = void (*)(void *, uint8_t **, uint32_t, uint32_t, void *, float, float);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    std::mt19937_64 rng(0x254f0701ull);
    alignas(16) float got[4], ref[4];

    // 1) Identity (flags == 0) and static single quat (flags == 0x0f).
    std::vector<uint8_t> static_buf(32, 0);
    uint64_t q0 = rng();
    std::memcpy(static_buf.data(), &q0, 8);
    {
        uint8_t *cur = static_buf.data();
        const uint8_t *rcur = static_buf.data();
        ref_spline_sample_rot(&rcur, 0, 0x00, ref, 1.0f / 255.0f, 0.0f);
        fn(nullptr, &cur, 0, 0x00, got, 1.0f / 255.0f, 0.0f);
        assert(cur == rcur);
        for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "spline_rot_id", k);

        rcur = static_buf.data();
        cur = static_buf.data();
        ref_spline_sample_rot(&rcur, 0, 0x0f, ref, 1.0f / 255.0f, 0.0f);
        fn(nullptr, &cur, 0, 0x0f, got, 1.0f / 255.0f, 0.0f);
        assert(cur == rcur);
        for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "spline_rot_static", k);

        // _rc check for static path.
        cur = static_buf.data();
        BbCpu cpu{};
        uint64_t fake_stack[2] = {0xfeedface12345678ull, 0};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&fake_stack[0]);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(&cur);
        cpu.regs.r[2] = 0;
        cpu.regs.r[1] = 0x0f;
        cpu.regs.r[8] = reinterpret_cast<uint64_t>(got);
        set_cpu_xmm_f32(cpu, 0, 1.0f / 255.0f);
        set_cpu_xmm_f32(cpu, 1, 0.0f);
        hook.rc_fn(&cpu);
        assert(cur == rcur && cpu.regs.rip == 0xfeedface12345678ull);
        for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "spline_rot_static_rc", k);
    }

    // 2) Spline degrees 1, 2, 3 across boundary and interior knots (ABI & _rc).
    for (uint32_t degree : {1u, 2u, 3u}) {
        const uint16_t num_ctrl = static_cast<uint16_t>(degree + 4u);
        const uint32_t num_knots = num_ctrl + degree + 2u;
        std::vector<uint8_t> buf(3u + num_knots + (num_ctrl + 1u) * 5u + 16u, 0);
        std::memcpy(buf.data(), &num_ctrl, 2);
        buf[2] = static_cast<uint8_t>(degree);
        for (uint32_t i = 0; i < num_knots; ++i) {
            if (i <= degree) buf[3 + i] = 0;
            else if (i > num_ctrl) buf[3 + i] = 255;
            else buf[3 + i] = static_cast<uint8_t>(((i - degree) * 255u) / (num_ctrl - degree + 1u));
        }
        uint8_t *ctrl = buf.data() + num_ctrl + degree + 5u;
        for (uint32_t i = 0; i <= num_ctrl; ++i) {
            uint64_t q = rng();
            std::memcpy(ctrl + i * 5u, &q, 5);
        }
        const float inv_q = 1.0f / 255.0f;
        for (uint8_t u : {uint8_t(0), uint8_t(1), uint8_t(37), uint8_t(128), uint8_t(210), uint8_t(254), uint8_t(255)}) {
            const float t = static_cast<float>(u) * inv_q;
            uint8_t *cur = buf.data();
            const uint8_t *rcur = buf.data();
            ref_spline_sample_rot(&rcur, u, 0xf0, ref, inv_q, t);
            fn(nullptr, &cur, u, 0xf0, got, inv_q, t);
            assert(cur == rcur);
            for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "spline_rot_abi", k);

            cur = buf.data();
            BbCpu cpu{};
            uint64_t fake_stack[2] = {0x1122334455667788ull, 0};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&fake_stack[0]);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(&cur);
            cpu.regs.r[2] = u;
            cpu.regs.r[1] = 0xf0;
            cpu.regs.r[8] = reinterpret_cast<uint64_t>(got);
            set_cpu_xmm_f32(cpu, 0, inv_q);
            set_cpu_xmm_f32(cpu, 1, t);
            hook.rc_fn(&cpu);
            assert(cur == rcur && cpu.regs.rip == 0x1122334455667788ull);
            for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "spline_rot_rc", k);
        }
    }
    std::printf("  PASS spline_sample_rot (0x254f070: identity/static/deg1..3, ABI & _rc bit-exact)\n");
}

void test_spline_sample_vec() {
    auto hook = g_hooks.at(OFF_SPLINE_VEC);
    using Fn = void (*)(void *, uint8_t **, uint32_t, uint32_t, const void *, void *, float, float);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    std::mt19937 rng(0x254d0301u);
    std::uniform_real_distribution<float> fdist(-10.0f, 10.0f);
    alignas(16) float def_vec[4] = {1.5f, -2.5f, 3.5f, 1.0f};
    alignas(16) float got[4], ref[4];

    // 1) Non-spline combinations (default + static channels).
    for (uint8_t flags = 0; flags <= 0x0fu; ++flags) {
        alignas(16) uint8_t buf[64] = {};
        for (int i = 0; i < 4; ++i) {
            float v = fdist(rng);
            std::memcpy(buf + i * 4, &v, 4);
        }
        for (int k = 0; k < 4; ++k) { got[k] = ref[k] = -77.0f; }
        uint8_t *cur = buf;
        const uint8_t *rcur = buf;
        ref_spline_sample_vec(&rcur, 0, flags, def_vec, ref, 1.0f / 255.0f, 0.0f);
        fn(nullptr, &cur, 0, flags, def_vec, got, 1.0f / 255.0f, 0.0f);
        assert(cur == rcur);
        for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "spline_vec_static", k);
    }

    // 2) Spline degrees 1, 2, 3 with mixed static/default/spline flags (ABI & _rc).
    static const uint8_t kFlags[] = {0x70u, 0x34u, 0x52u, 0x61u, 0x10u, 0x78u};
    for (uint32_t degree : {1u, 2u, 3u}) {
        const uint16_t num_ctrl = static_cast<uint16_t>(degree + 3u);
        const uint32_t num_knots = num_ctrl + degree + 2u;
        for (uint8_t flags : kFlags) {
            alignas(16) uint8_t buf[256] = {};
            std::memcpy(buf, &num_ctrl, 2);
            buf[2] = static_cast<uint8_t>(degree);
            for (uint32_t i = 0; i < num_knots; ++i) {
                if (i <= degree) buf[3 + i] = 0;
                else if (i > num_ctrl) buf[3 + i] = 255;
                else buf[3 + i] = static_cast<uint8_t>(((i - degree) * 255u) / (num_ctrl - degree + 1u));
            }
            size_t off = (static_cast<size_t>(num_ctrl + degree + 5u) + 3u) & ~size_t(3u);
            for (int a = 0; a < 3; ++a) {
                if (flags & (1u << a)) {
                    float v = fdist(rng);
                    std::memcpy(buf + off, &v, 4);
                    off += 4;
                } else if (flags & (0x10u << a)) {
                    float mn = fdist(rng);
                    float mx = mn + std::fabs(fdist(rng)) + 0.25f;
                    std::memcpy(buf + off, &mn, 4);
                    std::memcpy(buf + off + 4, &mx, 4);
                    off += 8;
                }
            }
            const uint32_t stride = ((flags >> 4) & 1u) + ((flags >> 5) & 1u) + ((flags >> 6) & 1u);
            for (uint32_t i = 0; i < (num_ctrl + 1u) * stride; ++i) {
                uint16_t q = static_cast<uint16_t>(rng() & 0xffffu);
                std::memcpy(buf + off + i * 2u, &q, 2);
            }
            const float inv_q = 1.0f / 255.0f;
            for (uint8_t u : {uint8_t(0), uint8_t(64), uint8_t(128), uint8_t(200), uint8_t(255)}) {
                const float t = static_cast<float>(u) * inv_q;
                uint8_t *cur = buf;
                const uint8_t *rcur = buf;
                ref_spline_sample_vec(&rcur, u, flags, def_vec, ref, inv_q, t);
                fn(nullptr, &cur, u, flags, def_vec, got, inv_q, t);
                assert(cur == rcur);
                for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "spline_vec_abi", k);

                cur = buf;
                BbCpu cpu{};
                uint64_t fake_stack[2] = {0x99aabbccddeeff00ull, 0};
                cpu.regs.r[4] = reinterpret_cast<uint64_t>(&fake_stack[0]);
                cpu.regs.r[6] = reinterpret_cast<uint64_t>(&cur);
                cpu.regs.r[2] = u;
                cpu.regs.r[1] = flags;
                cpu.regs.r[8] = reinterpret_cast<uint64_t>(def_vec);
                cpu.regs.r[9] = reinterpret_cast<uint64_t>(got);
                set_cpu_xmm_f32(cpu, 0, inv_q);
                set_cpu_xmm_f32(cpu, 1, t);
                hook.rc_fn(&cpu);
                assert(cur == rcur && cpu.regs.rip == 0x99aabbccddeeff00ull);
                for (int k = 0; k < 4; ++k) assert_f32_exact(got[k], ref[k], "spline_vec_rc", k);
            }
        }
    }
    std::printf("  PASS spline_sample_vec (0x254d030: static/default/deg1..3, ABI & _rc bit-exact)\n");
}

uint32_t ref_closest_vertex(const uint8_t *shape, const float p[4]) {
    int32_t count = 0;
    std::memcpy(&count, shape + 0x1c, 4);
    float best_d[4];
    uint32_t best_i[4] = {0, 1, 2, 3};
    uint32_t cur_i[4] = {0, 1, 2, 3};
    auto dot3 = [](float x, float y, float z) {
        return (x * x + y * y) + (z * z + 0.0f);
    };
    for (int k = 0; k < 4; ++k) {
        float v[4];
        std::memcpy(v, shape + 0x70 + k * 16, 16);
        best_d[k] = dot3(v[0] - p[0], v[1] - p[1], v[2] - p[2]);
    }
    for (int32_t i = 4; i < count; i += 4) {
        for (int k = 0; k < 4; ++k) {
            float v[4];
            std::memcpy(v, shape + 0x70 + (i + k) * 16, 16);
            float cand = dot3(v[0] - p[0], v[1] - p[1], v[2] - p[2]);
            cur_i[k] += 4;
            if (!(best_d[k] < cand)) {
                best_i[k] = cur_i[k];
                best_d[k] = cand;
            }
        }
    }
    float d0 = best_d[0], d1 = best_d[1];
    uint32_t i0 = best_i[0], i1 = best_i[1];
    if (!(best_d[0] < best_d[2])) { d0 = best_d[2]; i0 = best_i[2]; }
    if (!(best_d[1] < best_d[3])) { d1 = best_d[3]; i1 = best_i[3]; }
    return (d0 < d1) ? i0 : i1;
}

void test_convex_closest_vertex() {
    auto hook = g_hooks.at(OFF_CONVEX_CLOSEST);
    using Fn = void (*)(const void *, const void *, void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    std::mt19937 rng(0x0b6bcb01u);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    for (int32_t count : {0, 1, 4, 5, 8, 9, 12, 32}) {
        const size_t padded = static_cast<size_t>(((count > 4 ? count : 4) + 3) & ~3);
        alignas(16) std::vector<uint8_t> shape(0x70 + padded * 16, 0);
        std::memcpy(shape.data() + 0x1c, &count, 4);
        for (size_t i = 0; i < padded; ++i) {
            float v[4] = {dist(rng), dist(rng), dist(rng), dist(rng)};
            std::memcpy(shape.data() + 0x70 + i * 16, v, 16);
        }
        for (int trial = 0; trial < 8; ++trial) {
            alignas(16) float p[4] = {dist(rng), dist(rng), dist(rng), 1.0f};
            if (trial == 0) { p[0] = -0.0f; p[1] = 0.0f; p[2] = -0.0f; }
            const uint32_t ref = ref_closest_vertex(shape.data(), p);
            uint32_t got_abi = 0xdeadbeefu, got_rc = 0xcafebabeu;
            fn(shape.data(), p, &got_abi);
            call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(shape.data()),
                     reinterpret_cast<uint64_t>(p), reinterpret_cast<uint64_t>(&got_rc));
            assert(got_abi == ref && got_rc == ref);
        }
    }

    // Explicit tie & NaN test: ties/NaN must pick later index per ordered `<`.
    {
        alignas(16) std::vector<uint8_t> shape(0x70 + 8 * 16, 0);
        int32_t count = 8;
        std::memcpy(shape.data() + 0x1c, &count, 4);
        const float tie_v[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 8; ++i) std::memcpy(shape.data() + 0x70 + i * 16, tie_v, 16);
        alignas(16) float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t got = 0;
        fn(shape.data(), p, &got);
        assert(got == ref_closest_vertex(shape.data(), p));

        // Put NaN in vertex 0 and 4.
        const float nan_v[4] = {nan, 0.0f, 0.0f, 0.0f};
        std::memcpy(shape.data() + 0x70 + 0 * 16, nan_v, 16);
        std::memcpy(shape.data() + 0x70 + 4 * 16, nan_v, 16);
        fn(shape.data(), p, &got);
        assert(got == ref_closest_vertex(shape.data(), p));
        uint32_t got_rc = 0;
        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(shape.data()),
                 reinterpret_cast<uint64_t>(p), reinterpret_cast<uint64_t>(&got_rc));
        assert(got_rc == got);
    }

    std::printf("  PASS convex_closest_vertex (0x0b6bcb0: count 0/1/4/5/8/9/12/32, ties, NaN, -0.0f)\n");
}

void ref_convex_get_aabb(const uint8_t *shape, const float xform[16], float out[8]) {
    uint16_t count = 0, off = 0;
    std::memcpy(&count, shape + 0x28, 2);
    std::memcpy(&off, shape + 0x2a, 2);
    float bmin[4], bmax[4];
    for (int j = 0; j < 4; ++j) {
        bmin[j] = bits_f32(0x7f7fffeeu);
        bmax[j] = bits_f32(0xff7fffeeu);
    }
    const uint8_t *ptr = shape + 0x28 + off;
    for (int32_t i = 0; i < static_cast<int32_t>(count); i += 4, ptr += 0x40) {
        for (int k = 0; k < 4; ++k) {
            float v[4];
            std::memcpy(v, ptr + k * 0x10, 16);
            for (int j = 0; j < 4; ++j) {
                float t = ((xform[0 + j] * v[0]) + (xform[4 + j] * v[1])) + (xform[8 + j] * v[2]);
                bmin[j] = (bmin[j] < t) ? bmin[j] : t;
                bmax[j] = (bmax[j] > t) ? bmax[j] : t;
            }
        }
    }
    float rad = 0.0f;
    std::memcpy(&rad, shape + 0x14, 4);
    for (int j = 0; j < 4; ++j) {
        out[0 + j] = (bmin[j] + xform[12 + j]) - rad;
        out[4 + j] = (bmax[j] + xform[12 + j]) + rad;
    }
}

void test_convex_get_aabb() {
    auto hook = g_hooks.at(OFF_CONVEX_GET_AABB);
    using Fn = void (*)(const void *, const void *, void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    std::mt19937 rng(0x0b489f01u);
    std::uniform_real_distribution<float> dist(-15.0f, 15.0f);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    for (uint16_t count : {uint16_t(0), uint16_t(1), uint16_t(4), uint16_t(5), uint16_t(8),
                           uint16_t(9), uint16_t(12), uint16_t(32)}) {
        const size_t padded = static_cast<size_t>((count + 3u) & ~3u);
        const uint16_t rel_off = 0x18u; // aligned at 0x28 + 0x18 = 0x40
        alignas(16) std::vector<uint8_t> shape(0x40 + padded * 16, 0);
        const float rad = (count == 0) ? 0.25f : 0.0625f;
        std::memcpy(shape.data() + 0x14, &rad, 4);
        std::memcpy(shape.data() + 0x28, &count, 2);
        std::memcpy(shape.data() + 0x2a, &rel_off, 2);
        for (size_t i = 0; i < padded; ++i) {
            float v[4] = {dist(rng), dist(rng), dist(rng), dist(rng)};
            if (i == 0 && count == 5) { v[0] = -0.0f; v[1] = 0.0f; }
            if (i == 2 && count == 9) { v[0] = nan; }
            std::memcpy(shape.data() + 0x40 + i * 16, v, 16);
        }

        // Rotated / sheared / negative-scale transform.
        alignas(16) float xform[16] = {
            0.8f,  0.6f, -0.2f, 0.0f,
           -0.5f,  0.9f,  0.3f, 0.0f,
            0.1f, -0.4f, -1.2f, 0.0f,
            3.5f, -7.25f, 1.75f, 1.0f,
        };
        alignas(16) float ref[8]{}, got_abi[8]{}, got_rc[8]{};
        ref_convex_get_aabb(shape.data(), xform, ref);
        fn(shape.data(), xform, got_abi);
        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(shape.data()),
                 reinterpret_cast<uint64_t>(xform), reinterpret_cast<uint64_t>(got_rc));
        for (int k = 0; k < 8; ++k) {
            assert_f32_exact(got_abi[k], ref[k], "convex_aabb_abi", k);
            assert_f32_exact(got_rc[k], ref[k], "convex_aabb_rc", k);
        }
    }

    // Explicit -0.0f vs +0.0f SSE vminps/vmaxps ordering check.
    {
        const uint16_t count = 4, rel_off = 0x18u;
        alignas(16) std::vector<uint8_t> shape(0x40 + 4 * 16, 0);
        const float rad = 0.0f;
        std::memcpy(shape.data() + 0x14, &rad, 4);
        std::memcpy(shape.data() + 0x28, &count, 2);
        std::memcpy(shape.data() + 0x2a, &rel_off, 2);
        const float verts[4][4] = {
            {-0.0f,  0.0f, -0.0f, 0.0f},
            { 0.0f, -0.0f, -0.0f, 0.0f},
            {-0.0f, -0.0f,  0.0f, 0.0f},
            { 0.0f,  0.0f,  0.0f, 0.0f},
        };
        std::memcpy(shape.data() + 0x40, verts, sizeof(verts));
        alignas(16) float id[16] = {
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1,
        };
        alignas(16) float ref[8]{}, got[8]{};
        ref_convex_get_aabb(shape.data(), id, ref);
        fn(shape.data(), id, got);
        for (int k = 0; k < 8; ++k) assert_f32_exact(got[k], ref[k], "convex_aabb_zero", k);
    }

    std::printf("  PASS convex_get_aabb (0x0b489f0: count 0/1/4/5/8/9/12/32, shear, NaN, -0.0f)\n");
}

void test_monitor_stream() {
    // Verify that _rc cleanly skips monitor writes when fs_base is 0.
    alignas(16) uint8_t deform[0x80] = {};
    alignas(16) uint8_t sim[0x100] = {};
    alignas(16) uint8_t outb[0x110] = {};
    call_rc3(g_hooks.at(OFF_MESH_DEFORM).rc_fn,
             reinterpret_cast<uint64_t>(deform),
             reinterpret_cast<uint64_t>(sim),
             reinterpret_cast<uint64_t>(outb), 0);
    (void)STR_MESH_DEFORM_BEGIN;
    (void)STR_MESH_DEFORM_END;
    (void)STR_BUILD_TRI_XFORM_BEGIN;
    (void)MONITOR_TLS_OFFSET_SLOT;
    std::printf("  PASS monitor_stream null-fs safety check\n");
}

} // namespace

int main() {
    std::printf("Running Havok native kernel unit tests...\n");
    const char *eboot_path = find_eboot_elf();
    test_eboot_hashes(eboot_path);

    std::vector<uint8_t> img;
    if (eboot_path) {
        std::ifstream ifs(eboot_path, std::ios::binary);
        std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ifs)),
                                 std::istreambuf_iterator<char>());
        uint64_t e_phoff = 0;
        uint16_t e_phentsize = 0, e_phnum = 0;
        std::memcpy(&e_phoff, elf.data() + 32, 8);
        std::memcpy(&e_phentsize, elf.data() + 54, 2);
        std::memcpy(&e_phnum, elf.data() + 56, 2);
        const size_t img_size = 0x2577000u;
        img.assign(img_size, 0);
        for (uint16_t i = 0; i < e_phnum; ++i) {
            const uint8_t *p = elf.data() + e_phoff + static_cast<size_t>(i) * e_phentsize;
            uint32_t p_type = 0;
            std::memcpy(&p_type, p, 4);
            if (p_type != 1) continue;
            uint64_t offset = 0, vaddr = 0, filesz = 0;
            std::memcpy(&offset, p + 8, 8);
            std::memcpy(&vaddr, p + 16, 8);
            std::memcpy(&filesz, p + 32, 8);
            if (vaddr >= img_size) continue;
            std::memcpy(img.data() + vaddr, elf.data() + offset,
                        std::min<size_t>(filesz, img_size - vaddr));
        }

        setenv("BB_NATIVE_HAVOK", "1", 1);
        g_hooks.clear();
        uint64_t base = reinterpret_cast<uint64_t>(img.data());
        runtime_havok_native_load(base);
        std::unordered_map<uint64_t, RegisteredHook> by_off;
        for (const auto &kv : g_hooks) by_off[kv.first - base] = kv.second;
        g_hooks.swap(by_off);
    } else {
#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
        const void *native_fns[9] = {};
        BbNativeRc rc_fns[9] = {};
        uint64_t offsets[9] = {};
        size_t sizes[9] = {};
        int count = 0;
        runtime_havok_native_get_test_hooks(native_fns, rc_fns, offsets, sizes, 9, &count);
        assert(count == 9);
        g_hooks.clear();
        for (int i = 0; i < count; ++i) {
            g_hooks[offsets[i]] = {native_fns[i], rc_fns[i], sizes[i]};
        }
#else
        std::fprintf(stderr, "eboot.elf required when built without BB_HAVOK_NATIVE_TEST_EXPORTS\n");
        return 1;
#endif
    }

    test_quat_unpack40();
    test_build_tri_xform();
    test_mesh_deform();
    test_spline_sample_rot();
    test_spline_sample_vec();
    test_convex_closest_vertex();
    test_convex_get_aabb();
    test_monitor_stream();

    std::printf("ALL Havok native tests passed! (native_calls=%d)\n", g_mock_native_calls);
    return 0;
}
