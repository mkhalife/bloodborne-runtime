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
 *   - 0x0429b00 (138 B):  hk::Rotation::setFromQuaternion
 *   - 0x044b9d0 (148 B):  hk::Matrix3::multiply
 *   - 0x043b7e0 (75 B):   hk::Matrix4::setTransform
 *   - 0x07164b0 (1008 B): "TtOutput Conversion"
 *   - 0x0710100 (936 B):  "TtInput Conversion"
 *   - 0x0772ea0 (2595 B): hkCloth SAP particle-vs-triangle impulse solver
 *   - 0x071ac50 (270 B):  "TtSolve Stretch Links"
 *   - 0x0446a00 (47 B):   hkString::memClear16
 *   - 0x24c5c40 (216 B):  hkStringMap::getWithDefault
 *   - 0x11ff110 (98 B):   Havok 16-bit quantized AABB midpoint min/max reduction
 *   - 0x11ff0c0 (67 B):   Havok 16-bit quantized AABB min/max reduction
 *   - 0x2b84930 (280 B):  hk1AxisSweep::collide (self-list SAP)
 *   - 0x2b840e0 (547 B):  hk1AxisSweep::collide (two-list SAP)
 *   - 0x24c7fe0 (71 B):   hk::PointerMap::find
 *   - 0x0448e80 (354 B):  hk::Quaternion::setAxisAngle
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

static uintptr_t test_base;
static uint64_t grown_slots[8];
static uint8_t allocated_entry[64];
static int growth_calls, allocation_calls;
static BbCpu *bridge_cpu;
static int listener_calls;
static uint32_t last_listener_elem_id;
static uintptr_t mock_listener_fn_addr = 0xdeadf00d12340000ull;
static uintptr_t mock_hk_alloc_addr = 0xdeadf00d55000010ull;
static uintptr_t mock_hk_dealloc_addr = 0xdeadf00d55000018ull;
static uintptr_t mock_hk_batch_addr = 0xdeadf00d55000038ull;
static int hk_alloc_calls, hk_dealloc_calls, hk_batch_calls, hk_overflow_calls;
static uint64_t hk_last_size, hk_last_row;
static uint64_t hk_batch_supply[4];

extern "C" {
uint64_t bbcpu_call_abi_cpu(BbCpu *cpu, uintptr_t fn, int count, const uint64_t *args) {
    assert(cpu == bridge_cpu);
    if (fn == mock_hk_alloc_addr) {
        assert(count == 2);
        ++hk_alloc_calls;
        hk_last_size = args[1];
        return 0xbeef0000ull + args[1];
    }
    if (fn == mock_hk_dealloc_addr) {
        assert(count == 3);
        ++hk_dealloc_calls;
        hk_last_size = args[2];
        return 0;
    }
    if (fn == mock_hk_batch_addr) {
        assert(count == 4);
        ++hk_batch_calls;
        hk_last_size = args[3];
        uint64_t *out = reinterpret_cast<uint64_t *>(args[1]);
        for (int i = 0; i < static_cast<int>(args[2]); ++i) out[i] = hk_batch_supply[i];
        return 0;
    }
    if (fn == test_base + 0x443cd0u) {
        assert(count == 3);
        ++hk_overflow_calls;
        hk_last_row = args[1];
        return 0;
    }
    if (fn == mock_listener_fn_addr) {
        assert(count == 4);
        ++listener_calls;
        last_listener_elem_id = static_cast<uint32_t>(args[2]);
        float lv[4];
        std::memcpy(lv, reinterpret_cast<const void *>(args[3]), sizeof(lv));
        lv[0] += 10.0f;
        lv[1] -= 5.0f;
        lv[2] += 2.5f;
        std::memcpy(reinterpret_cast<void *>(args[3]), lv, sizeof(lv));
        return 0;
    }
    if (fn == test_base + 0xa437b0) {
        assert(count == 2);
        ++growth_calls;
        auto *table = (uint8_t *)args[0];
        uintptr_t ptr = (uintptr_t)grown_slots;
        uint32_t mask = 7;
        std::memcpy(table, &ptr, 8);
        std::memcpy(table + 12, &mask, 4);
        return 0;
    }
    assert(fn == test_base + 0x25cca00 && count == 3 && args[1] == 30 && args[2] == 28);
    ++allocation_calls;
    return (uintptr_t)allocated_entry;
}
uint64_t bbcpu_call_abi(uintptr_t fn, int count, const uint64_t *args) {
    return bbcpu_call_abi_cpu(bridge_cpu, fn, count, args);
}
void runtime_havok_native_load(uint64_t image_base);
#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
void runtime_havok_native_set_test_solver_max_dist(const float *ptr);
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

    OFF_ROT_FROM_QUAT = 0x0429b00u,
    SIZE_ROT_FROM_QUAT = 0x08au,

    OFF_MAT3_MUL = 0x044b9d0u,
    SIZE_MAT3_MUL = 0x094u,

    OFF_MAT4_SET_TRANSFORM = 0x043b7e0u,
    SIZE_MAT4_SET_TRANSFORM = 0x04bu,

    OFF_OUTPUT_CONV = 0x07164b0u,
    SIZE_OUTPUT_CONV = 0x3f0u,

    OFF_INPUT_CONV = 0x0710100u,
    SIZE_INPUT_CONV = 0x3a8u,

    OFF_SOLVE_TRI_IMPULSES = 0x0772ea0u,
    SIZE_SOLVE_TRI_IMPULSES = 0xa23u,

    OFF_SOLVE_STRETCH_LINKS = 0x071ac50u,
    SIZE_SOLVE_STRETCH_LINKS = 0x10eu,

    OFF_MEM_CLEAR16 = 0x0446a00u,
    SIZE_MEM_CLEAR16 = 0x02fu,

    OFF_STRING_MAP_GET = 0x24c5c40u,
    SIZE_STRING_MAP_GET = 0x0d8u,

    OFF_AABB_U16_MID = 0x11ff110u,
    SIZE_AABB_U16_MID = 0x062u,

    OFF_AABB_S16_MINMAX = 0x11ff0c0u,
    SIZE_AABB_S16_MINMAX = 0x043u,

    OFF_AXIS_SWEEP_SELF = 0x2b84930u,
    SIZE_AXIS_SWEEP_SELF = 0x118u,

    OFF_AXIS_SWEEP_TWO = 0x2b840e0u,
    SIZE_AXIS_SWEEP_TWO = 0x223u,

    OFF_POINTER_MAP_FIND = 0x24c7fe0u,
    SIZE_POINTER_MAP_FIND = 0x047u,

    OFF_QUAT_SET_AXIS_ANGLE = 0x0448e80u,
    SIZE_QUAT_SET_AXIS_ANGLE = 0x162u,

    OFF_POSE_RESET_TO_POSE = 0x06c49b0u,
    SIZE_POSE_RESET_TO_POSE = 0x059u,

    OFF_AXIS_SWEEP_PREFILTER = 0x2a37760u,
    SIZE_AXIS_SWEEP_PREFILTER = 0x1beu,

    OFF_VEC_ROT_INV_DIR = 0x043c300u,
    SIZE_VEC_ROT_INV_DIR = 0x063u,

    OFF_POSE_CALC_MODEL = 0x06c4aa0u,
    SIZE_POSE_CALC_MODEL = 0x1ecu,

    OFF_POSE_ACCESS_MODEL = 0x06c5570u,
    SIZE_POSE_ACCESS_MODEL = 0x3a7u,

    OFF_NARROWPHASE_LOOP = 0x11c92e0u,
    SIZE_NARROWPHASE_LOOP = 0x31bu,

    MONITOR_TLS_OFFSET_SLOT = 0x53e4100u,
    STR_SOLVE_STRETCH_BEGIN = 0x47af18cu,
    STR_SOLVE_STRETCH_END = 0x47af1a2u,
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
    const size_t img_size = std::min<size_t>(max_va, 0x2b85000u);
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

    // 1) Raw eboot.elf bytes must verify & register all 18 tested kernels.
    setenv("BB_NATIVE_HAVOK", "1", 1);
    g_hooks.clear();
    runtime_havok_native_load(base);
    const uint64_t kTested[] = {
        OFF_QUAT_UNPACK40, OFF_MESH_DEFORM, OFF_SPLINE_VEC, OFF_SPLINE_ROT,
        OFF_TRI_NORM, OFF_TRI_RCP, OFF_TRI_RAW, OFF_CONVEX_CLOSEST, OFF_CONVEX_GET_AABB,
        OFF_ROT_FROM_QUAT, OFF_MAT3_MUL, OFF_MAT4_SET_TRANSFORM,
        OFF_OUTPUT_CONV, OFF_INPUT_CONV, OFF_SOLVE_TRI_IMPULSES,
        OFF_SOLVE_STRETCH_LINKS, OFF_MEM_CLEAR16, OFF_STRING_MAP_GET,
        OFF_AABB_U16_MID, OFF_AABB_S16_MINMAX, OFF_AXIS_SWEEP_SELF,
        OFF_AXIS_SWEEP_TWO, OFF_POINTER_MAP_FIND, OFF_QUAT_SET_AXIS_ANGLE,
        OFF_POSE_RESET_TO_POSE, OFF_AXIS_SWEEP_PREFILTER, OFF_VEC_ROT_INV_DIR,
        OFF_POSE_CALC_MODEL, OFF_POSE_ACCESS_MODEL, OFF_NARROWPHASE_LOOP,
        0x746d20, 0x95d800, 0xa433a0, 0x443080, 0x442f30,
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
    assert(g_hooks[base + OFF_ROT_FROM_QUAT].excl_size == SIZE_ROT_FROM_QUAT);
    assert(g_hooks[base + OFF_MAT3_MUL].excl_size == SIZE_MAT3_MUL);
    assert(g_hooks[base + OFF_MAT4_SET_TRANSFORM].excl_size == SIZE_MAT4_SET_TRANSFORM);
    assert(g_hooks[base + OFF_OUTPUT_CONV].excl_size == SIZE_OUTPUT_CONV);
    assert(g_hooks[base + OFF_INPUT_CONV].excl_size == SIZE_INPUT_CONV);
    assert(g_hooks[base + OFF_SOLVE_TRI_IMPULSES].excl_size == SIZE_SOLVE_TRI_IMPULSES);
    assert(g_hooks[base + OFF_SOLVE_STRETCH_LINKS].excl_size == SIZE_SOLVE_STRETCH_LINKS);
    assert(g_hooks[base + OFF_MEM_CLEAR16].excl_size == SIZE_MEM_CLEAR16);
    assert(g_hooks[base + OFF_STRING_MAP_GET].excl_size == SIZE_STRING_MAP_GET);
    assert(g_hooks[base + OFF_AABB_U16_MID].excl_size == SIZE_AABB_U16_MID);
    assert(g_hooks[base + OFF_AABB_S16_MINMAX].excl_size == SIZE_AABB_S16_MINMAX);
    assert(g_hooks[base + OFF_AXIS_SWEEP_SELF].excl_size == SIZE_AXIS_SWEEP_SELF);
    assert(g_hooks[base + OFF_AXIS_SWEEP_TWO].excl_size == SIZE_AXIS_SWEEP_TWO);
    assert(g_hooks[base + OFF_POINTER_MAP_FIND].excl_size == SIZE_POINTER_MAP_FIND);
    assert(g_hooks[base + OFF_QUAT_SET_AXIS_ANGLE].excl_size == SIZE_QUAT_SET_AXIS_ANGLE);
    assert(g_hooks[base + OFF_POSE_RESET_TO_POSE].excl_size == SIZE_POSE_RESET_TO_POSE);
    assert(g_hooks[base + OFF_AXIS_SWEEP_PREFILTER].excl_size == SIZE_AXIS_SWEEP_PREFILTER);
    assert(g_hooks[base + OFF_VEC_ROT_INV_DIR].excl_size == SIZE_VEC_ROT_INV_DIR);
    assert(g_hooks[base + OFF_POSE_CALC_MODEL].excl_size == SIZE_POSE_CALC_MODEL);
    assert(g_hooks[base + OFF_POSE_ACCESS_MODEL].excl_size == SIZE_POSE_ACCESS_MODEL);
    assert(g_hooks[base + OFF_NARROWPHASE_LOOP].excl_size == SIZE_NARROWPHASE_LOOP);

    assert(g_hooks.at(base + 0x746d20).excl_size == 0x67b);
    assert(g_hooks.at(base + 0x95d800).excl_size == 0x56f);
    assert(g_hooks.at(base + 0xa433a0).excl_size == 0x193);
    assert(g_hooks.at(base + 0x443080).excl_size == 0x79);
    assert(g_hooks.at(base + 0x442f30).excl_size == 0x14b);
    img[0x969d80] ^= 1;
    g_hooks.clear();
    runtime_havok_native_load(base);
    assert(!g_hooks.count(base + 0x95d800) && g_hooks.count(base + 0x746d20));
    img[0x969d80] ^= 1;

    // 2) Simulate patch_fs_loads (0x64 -> 0x65) on the image and re-verify.
    static const uint8_t FS_PAT[9] = {0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0};
    int fs_patches = 0;
    for (size_t i = 0; i + 9 <= img.size(); ++i) {
        if (std::memcmp(img.data() + i, FS_PAT, 9) == 0) {
            img[i] = 0x65;
            ++fs_patches;
        }
    }
    assert(fs_patches >= 15);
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

    std::printf("  PASS eboot.elf opt-out + raw + patch_fs_loads + negative hash tests (35/35 tested kernels)\n");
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

void test_rot_from_quat() {
    auto hook = g_hooks.at(OFF_ROT_FROM_QUAT);
    using Fn = void (*)(void *, const void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    auto ref_rot = [](const float q[4], float out[12]) {
        const float x2 = q[0] + q[0], y2 = q[1] + q[1], z2 = q[2] + q[2];
        const float yy2 = q[1] * y2, xy2 = q[0] * y2, xz2 = q[0] * z2, yz2 = q[1] * z2;
        const float zz2 = q[2] * z2, wz2 = q[3] * z2, wy2 = q[3] * y2, wx2 = q[3] * x2;
        const float xx2 = q[0] * x2;
        auto xneg = [](float v) { return bits_f32(f32_bits(v) ^ 0x80000000u); };
        const float t10 = xneg(zz2) + 1.0f;
        const float r0[4] = {t10 - yy2, wz2 - xneg(xy2), xneg(wy2) - xneg(xz2), xneg(wx2) - xneg(yz2)};
        const float r1[4] = {xneg(wz2) - xneg(xy2), t10 - xx2, wx2 - xneg(yz2), wy2 - xneg(xz2)};
        const float r2[4] = {r1[3], r0[3], (1.0f - xx2) - yy2, 0.0f};
        std::memcpy(out + 0, r0, 16);
        std::memcpy(out + 4, r1, 16);
        std::memcpy(out + 8, r2, 16);
    };

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float inputs[][4] = {
        {0.0f, 0.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, 0.0f, -1.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.5f, -0.5f, 0.5f, 0.5f},
        {0.1f, -0.2f, 0.3f, 0.9f},
        {-0.0f, 0.0f, -0.0f, -0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {nan, 0.2f, 0.3f, 0.4f},
        {inf, 0.0f, 0.0f, 1.0f},
    };
    for (const auto &in : inputs) {
        alignas(16) float q[4] = {in[0], in[1], in[2], in[3]};
        alignas(16) float q_orig[4];
        std::memcpy(q_orig, q, sizeof(q));
        alignas(16) float ref[12]{}, got_abi[12]{}, got_rc[12]{};
        ref_rot(q, ref);
        fn(got_abi, q);
        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(got_rc), reinterpret_cast<uint64_t>(q), 0);
        assert(std::memcmp(q, q_orig, sizeof(q)) == 0);
        for (int k = 0; k < 12; ++k) {
            assert_f32_exact(got_abi[k], ref[k], "rot_from_quat_abi", k);
            assert_f32_exact(got_rc[k], ref[k], "rot_from_quat_rc", k);
        }
        // In-place aliasing check (out == q).
        alignas(16) float alias_buf[12]{};
        std::memcpy(alias_buf, q, sizeof(q));
        fn(alias_buf, alias_buf);
        for (int k = 0; k < 12; ++k) assert_f32_exact(alias_buf[k], ref[k], "rot_from_quat_alias", k);
    }

    std::mt19937 rng(0x0429b001u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int i = 0; i < 200; ++i) {
        alignas(16) float q[4] = {dist(rng), dist(rng), dist(rng), dist(rng)};
        alignas(16) float ref[12]{}, got[12]{};
        ref_rot(q, ref);
        fn(got, q);
        for (int k = 0; k < 12; ++k) assert_f32_exact(got[k], ref[k], "rot_from_quat_rand", k);
    }
    std::printf("  PASS rot_from_quat (0x0429b00: edge + NaN/Inf/-0.0f + alias + 200 random, ABI & _rc)\n");
}

void test_mat3_mul() {
    auto hook = g_hooks.at(OFF_MAT3_MUL);
    using Fn = void (*)(void *, const void *, const void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    auto ref_mul = [](const float a[12], const float b[12], float out[12]) {
        for (int col = 2; col >= 0; --col) {
            const float *bv = b + col * 4;
            for (int j = 0; j < 4; ++j) {
                out[col * 4 + j] = (a[8 + j] * bv[2]) + ((a[0 + j] * bv[0]) + (a[4 + j] * bv[1]));
            }
        }
    };

    std::mt19937 rng(0x044b9d01u);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int t = 0; t < 100; ++t) {
        alignas(16) float a[12], b[12], a_orig[12], b_orig[12], ref[12]{}, got_abi[12]{}, got_rc[12]{};
        for (int k = 0; k < 12; ++k) { a[k] = dist(rng); b[k] = dist(rng); }
        if (t == 0) { a[3] = nan; b[7] = -0.0f; }
        std::memcpy(a_orig, a, sizeof(a));
        std::memcpy(b_orig, b, sizeof(b));
        ref_mul(a, b, ref);
        fn(got_abi, a, b);
        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(got_rc),
                 reinterpret_cast<uint64_t>(a), reinterpret_cast<uint64_t>(b));
        assert(std::memcmp(a, a_orig, sizeof(a)) == 0);
        assert(std::memcmp(b, b_orig, sizeof(b)) == 0);
        for (int k = 0; k < 12; ++k) {
            assert_f32_exact(got_abi[k], ref[k], "mat3_mul_abi", k);
            assert_f32_exact(got_rc[k], ref[k], "mat3_mul_rc", k);
        }
        // Aliasing checks: out == a, out == b, out == a == b.
        if (t < 3) {
            alignas(16) float ali[12];
            std::memcpy(ali, a, sizeof(a));
            fn(ali, ali, b);
            for (int k = 0; k < 12; ++k) assert_f32_exact(ali[k], ref[k], "mat3_mul_alias_a", k);
            std::memcpy(ali, b, sizeof(b));
            fn(ali, a, ali);
            for (int k = 0; k < 12; ++k) assert_f32_exact(ali[k], ref[k], "mat3_mul_alias_b", k);
            alignas(16) float ref_aa[12];
            ref_mul(a, a, ref_aa);
            std::memcpy(ali, a, sizeof(a));
            fn(ali, ali, ali);
            for (int k = 0; k < 12; ++k) assert_f32_exact(ali[k], ref_aa[k], "mat3_mul_alias_ab", k);
        }
    }
    std::printf("  PASS mat3_mul (0x044b9d0: 100 random + NaN/-0.0f + all alias combos, ABI & _rc)\n");
}

void test_mat4_set_transform() {
    auto hook = g_hooks.at(OFF_MAT4_SET_TRANSFORM);
    using Fn = void (*)(const void *, void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    alignas(16) const float src_orig[16] = {
        1.0f, 2.0f, 3.0f, nan,
        4.0f, 5.0f, 6.0f, inf,
        7.0f, 8.0f, 9.0f, -0.0f,
       -1.5f, 2.5f, -3.5f, 99.0f,
    };
    alignas(16) float src[16], dst_abi[16], dst_rc[16];
    std::memcpy(src, src_orig, sizeof(src));
    std::memset(dst_abi, 0xaa, sizeof(dst_abi));
    std::memset(dst_rc, 0x55, sizeof(dst_rc));
    // Verify rdi=src, rsi=dst!
    fn(src, dst_abi);
    call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst_rc), 0);
    assert(std::memcmp(src, src_orig, sizeof(src)) == 0);
    for (int col = 0; col < 4; ++col) {
        const float exp_w = (col == 3) ? 1.0f : 0.0f;
        for (int j = 0; j < 3; ++j) {
            assert_f32_exact(dst_abi[col * 4 + j], src_orig[col * 4 + j], "mat4_set_x_abi", col * 4 + j);
            assert_f32_exact(dst_rc[col * 4 + j], src_orig[col * 4 + j], "mat4_set_x_rc", col * 4 + j);
        }
        assert_f32_exact(dst_abi[col * 4 + 3], exp_w, "mat4_set_x_w_abi", col);
        assert_f32_exact(dst_rc[col * 4 + 3], exp_w, "mat4_set_x_w_rc", col);
    }
    // In-place aliasing check (src == dst).
    fn(src, src);
    for (int k = 0; k < 16; ++k) assert_f32_exact(src[k], dst_abi[k], "mat4_set_x_alias", k);
    std::printf("  PASS mat4_set_transform (0x043b7e0: rdi=src/rsi=dst, NaN/Inf/-0.0f w, alias, ABI & _rc)\n");
}

void test_output_conversion() {
    auto hook = g_hooks.at(OFF_OUTPUT_CONV);
    using Fn = void (*)(const void *, const void *, const void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    auto ref_f32_to_f16 = [](uint32_t bits) -> uint16_t {
        uint32_t sign = (bits >> 16) & 0x8000u;
        uint32_t exp = (bits >> 23) & 0xffu;
        int32_t e = static_cast<int32_t>(exp) - 0x70;
        uint32_t mant = bits & 0x7fffffu;
        if (e > 0) return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (mant >> 13));
        if (e >= -10) {
            mant |= 0x800000u;
            uint32_t shift = static_cast<uint32_t>(0x71 - static_cast<int32_t>(exp)) & 31u;
            return static_cast<uint16_t>(sign | ((mant >> shift) >> 13));
        }
        return 0u;
    };

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // Test all 5 formats + count=0 + fmt=5 skip + non-zero count sourced from dst+0x8!
    for (uint8_t fmt = 0; fmt <= 5; ++fmt) {
        const uint32_t count = (fmt == 5) ? 4u : 8u;
        alignas(16) std::vector<uint8_t> src(count * 16, 0), src_orig;
        for (uint32_t i = 0; i < count; ++i) {
            float v[4] = {
                static_cast<float>(i) * 0.25f - 1.0f,
                1.0f,
                -1.5f,
                static_cast<float>(i) * 0.5f,
            };
            if (i == 4) { v[0] = nan; v[1] = inf; v[2] = -inf; v[3] = -0.0f; }
            if (i == 5) { v[0] = 1.01f; v[1] = 2e7f; v[2] = 4e7f; v[3] = 1e-6f; } // wrap/2^31/2^32/subnorm
            if (i == 6) { v[0] = -1e-20f; v[1] = 6.103515625e-5f; v[2] = 5.96046448e-8f; v[3] = 1234.5f; }
            std::memcpy(src.data() + i * 16, v, 16);
        }
        src_orig = src;

        const uint8_t dst_stride = (fmt == 0) ? 16 : (fmt == 1) ? 12 : (fmt == 2) ? 4 : 6;
        std::vector<uint8_t> dst_abi(count * dst_stride, 0xcc);
        std::vector<uint8_t> dst_rc(count * dst_stride, 0xcc);
        std::vector<uint8_t> dst_ref(count * dst_stride, 0xcc);

        alignas(16) uint8_t desc[0x60]{};
        desc[0x4d] = 1;
        desc[0x40] = 1;   // buf_idx = 1 (offset 0x38)
        desc[0x42] = fmt;

        alignas(16) uint8_t src_bufs[0x80]{}, dst_bufs_abi[0x80]{}, dst_bufs_rc[0x80]{};
        uint64_t p_src = reinterpret_cast<uint64_t>(src.data());
        uint64_t p_da = reinterpret_cast<uint64_t>(dst_abi.data());
        uint64_t p_dr = reinterpret_cast<uint64_t>(dst_rc.data());
        uint32_t bogus_src_count = 999u; // prove count comes from dst+0x8!
        std::memcpy(src_bufs + 0x38 + 0x00, &p_src, 8);
        std::memcpy(src_bufs + 0x38 + 0x08, &bogus_src_count, 4);
        src_bufs[0x38 + 0x0c] = 16;
        std::memcpy(dst_bufs_abi + 0x38 + 0x00, &p_da, 8);
        std::memcpy(dst_bufs_abi + 0x38 + 0x08, &count, 4);
        dst_bufs_abi[0x38 + 0x0c] = dst_stride;
        std::memcpy(dst_bufs_rc + 0x38 + 0x00, &p_dr, 8);
        std::memcpy(dst_bufs_rc + 0x38 + 0x08, &count, 4);
        dst_bufs_rc[0x38 + 0x0c] = dst_stride;

        for (uint32_t i = 0; i < count && fmt <= 4; ++i) {
            const uint8_t *s = src.data() + i * 16;
            uint8_t *d = dst_ref.data() + i * dst_stride;
            if (fmt == 0) std::memcpy(d, s, 16);
            else if (fmt == 1) std::memcpy(d, s, 12);
            else if (fmt == 2) {
                float v[4]; std::memcpy(v, s, 16);
                for (int k = 0; k < 4; ++k) {
                    float t = 127.5f + (127.5f * v[k]);
                    bool ge31 = (2147483648.0f <= t), ge32 = (4294967296.0f <= t);
                    float u = t - (ge31 ? 2147483648.0f : 0.0f);
                    u = (u > 0.0f) ? u : 0.0f;
                    uint32_t iv = (u >= -2147483648.0f && u < 2147483648.0f)
                        ? static_cast<uint32_t>(static_cast<int32_t>(u)) : 0x80000000u;
                    if (ge31) iv += 0x80000000u;
                    if (ge32) iv = 0xffffffffu;
                    d[k] = static_cast<uint8_t>(iv);
                }
            } else if (fmt == 3) {
                float v[3]; std::memcpy(v, s, 12);
                for (int k = 0; k < 3; ++k) {
                    float c = (1.0f < v[k]) ? 1.0f : v[k];
                    float p = c * 32767.0f;
                    int32_t iv = (p >= -2147483648.0f && p < 2147483648.0f)
                        ? static_cast<int32_t>(p) : static_cast<int32_t>(0x80000000u);
                    uint16_t u = static_cast<uint16_t>(iv);
                    std::memcpy(d + k * 2, &u, 2);
                }
            } else if (fmt == 4) {
                for (int k = 0; k < 3; ++k) {
                    uint32_t b = 0; std::memcpy(&b, s + k * 4, 4);
                    uint16_t h = ref_f32_to_f16(b);
                    std::memcpy(d + k * 2, &h, 2);
                }
            }
        }

        fn(desc, src_bufs, dst_bufs_abi);
        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(desc),
                 reinterpret_cast<uint64_t>(src_bufs), reinterpret_cast<uint64_t>(dst_bufs_rc));
        assert(src == src_orig);
        assert(dst_abi == dst_ref);
        assert(dst_rc == dst_ref);
    }

    // Zero streams + zero count safety.
    {
        alignas(16) uint8_t desc[0x60]{}, bufs[0x80]{};
        fn(desc, bufs, bufs);
        desc[0x4d] = 1;
        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(desc),
                 reinterpret_cast<uint64_t>(bufs), reinterpret_cast<uint64_t>(bufs));
    }
    std::printf("  PASS output_conversion (0x07164b0: fmts 0-5, dst count, wrap/NaN/Inf/subnorm, ABI & _rc)\n");
}

void test_input_conversion() {
    auto hook = g_hooks.at(OFF_INPUT_CONV);
    using Fn = void (*)(const void *, const void *, const void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    auto ref_f16_to_f32 = [](uint16_t h) -> uint32_t {
        uint32_t sign = static_cast<uint32_t>(h >> 15);
        int32_t exp = static_cast<int32_t>((h >> 10) & 0x1fu);
        uint32_t mant = static_cast<uint32_t>(h & 0x3ffu);
        if (exp == 0) {
            if (mant == 0u) return sign << 31;
            exp = 1;
            do { mant += mant; --exp; } while ((mant & 0x400u) == 0u);
            mant &= 0xfffffbfeu;
        }
        return (sign << 31) | ((static_cast<uint32_t>(exp) << 23) + 0x38000000u) | (mant << 13);
    };

    for (uint8_t fmt = 0; fmt <= 5; ++fmt) {
        const uint32_t count = (fmt == 5) ? 4u : 8u;
        const uint8_t src_stride = (fmt == 0) ? 16 : (fmt == 1) ? 12 : (fmt == 2) ? 4 : 6;
        std::vector<uint8_t> src(count * src_stride, 0), src_orig;
        if (fmt == 0 || fmt == 1) {
            for (uint32_t i = 0; i < count; ++i) {
                float v[4] = {1.0f + i, -2.0f + i, 3.5f, 99.0f};
                std::memcpy(src.data() + i * src_stride, v, src_stride);
            }
        } else if (fmt == 2) {
            const uint8_t vals[] = {0, 1, 127, 128, 254, 255, 64, 192};
            for (uint32_t i = 0; i < count; ++i)
                for (int k = 0; k < 4; ++k) src[i * 4 + k] = vals[(i + k) & 7];
        } else if (fmt == 3) {
            const int16_t vals[] = {-32768, -1, 0, 1, 16384, 32767, -16384, 1234};
            for (uint32_t i = 0; i < count; ++i)
                for (int k = 0; k < 3; ++k) std::memcpy(src.data() + i * 6 + k * 2, &vals[(i + k) & 7], 2);
        } else if (fmt == 4) {
            const uint16_t vals[] = {0x0000u, 0x8000u, 0x0001u, 0x03ffu, 0x3c00u, 0xbc00u, 0x7c00u, 0x7fffu};
            for (uint32_t i = 0; i < count; ++i)
                for (int k = 0; k < 3; ++k) std::memcpy(src.data() + i * 6 + k * 2, &vals[(i + k) & 7], 2);
        }
        src_orig = src;

        // Pre-fill dst with sentinel 0xde so we prove case 4 leaves lane 3 untouched!
        alignas(16) std::vector<uint8_t> dst_abi(count * 16, 0xde);
        alignas(16) std::vector<uint8_t> dst_rc(count * 16, 0xde);
        alignas(16) std::vector<uint8_t> dst_ref(count * 16, 0xde);

        alignas(16) uint8_t desc[0x60]{};
        desc[0x4d] = 1;
        desc[0x40] = 2;   // buf_idx = 2 (offset 0x50)
        desc[0x42] = fmt;

        alignas(16) uint8_t src_bufs[0x80]{}, dst_bufs_abi[0x80]{}, dst_bufs_rc[0x80]{};
        uint64_t p_src = reinterpret_cast<uint64_t>(src.data());
        uint64_t p_da = reinterpret_cast<uint64_t>(dst_abi.data());
        uint64_t p_dr = reinterpret_cast<uint64_t>(dst_rc.data());
        uint32_t bogus_dst_count = 999u; // prove count comes from src+0x8!
        std::memcpy(src_bufs + 0x50 + 0x00, &p_src, 8);
        std::memcpy(src_bufs + 0x50 + 0x08, &count, 4);
        src_bufs[0x50 + 0x0c] = src_stride;
        std::memcpy(dst_bufs_abi + 0x50 + 0x00, &p_da, 8);
        std::memcpy(dst_bufs_abi + 0x50 + 0x08, &bogus_dst_count, 4);
        dst_bufs_abi[0x50 + 0x0c] = 16;
        std::memcpy(dst_bufs_rc + 0x50 + 0x00, &p_dr, 8);
        std::memcpy(dst_bufs_rc + 0x50 + 0x08, &bogus_dst_count, 4);
        dst_bufs_rc[0x50 + 0x0c] = 16;

        for (uint32_t i = 0; i < count && fmt <= 4; ++i) {
            const uint8_t *s = src.data() + i * src_stride;
            uint8_t *d = dst_ref.data() + i * 16;
            if (fmt == 0) std::memcpy(d, s, 16);
            else if (fmt == 1) { std::memcpy(d, s, 12); uint32_t z = 0; std::memcpy(d + 12, &z, 4); }
            else if (fmt == 2) {
                float sc = bits_f32(0x3c008081u);
                float out[4];
                for (int k = 0; k < 4; ++k) out[k] = -1.0f + (static_cast<float>(s[k]) * sc);
                std::memcpy(d, out, 16);
            } else if (fmt == 3) {
                float sc = bits_f32(0x38000100u);
                int16_t a[3]; std::memcpy(a, s, 6);
                float out[4] = {a[0] * sc, a[1] * sc, a[2] * sc, 0.0f};
                std::memcpy(d, out, 16);
            } else if (fmt == 4) {
                for (int k = 0; k < 3; ++k) {
                    uint16_t h = 0; std::memcpy(&h, s + k * 2, 2);
                    uint32_t b = ref_f16_to_f32(h);
                    std::memcpy(d + k * 4, &b, 4);
                }
            }
        }

        fn(desc, src_bufs, dst_bufs_abi);
        call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(desc),
                 reinterpret_cast<uint64_t>(src_bufs), reinterpret_cast<uint64_t>(dst_bufs_rc));
        assert(src == src_orig);
        assert(dst_abi == dst_ref);
        assert(dst_rc == dst_ref);
    }
    std::printf("  PASS input_conversion (0x0710100: fmts 0-5, src count, f16 lane-3 untouched, ABI & _rc)\n");
}

void test_solve_tri_impulses() {
    auto hook = g_hooks.at(OFF_SOLVE_TRI_IMPULSES);
    using Fn = void (*)(const void *, void *, int32_t, const void *,
                        const void *, int32_t, const void *, const void *, void *);
    Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

    struct Aabb {
        uint16_t minX, minY, minZ, idx;
        uint16_t maxX, maxY, maxZ, pad;
    };
    static_assert(sizeof(Aabb) == 16, "Aabb size mismatch");

    const float max_dist = 0.5f;
    runtime_havok_native_set_test_solver_max_dist(&max_dist);

    auto ref_solve = [&](const float *pos, int32_t ca, const Aabb *la,
                         const float *tris, int32_t cb, const Aabb *lb,
                         const float *rad_p, float *imp) {
        if (ca <= 0 || cb <= 0) return;
        auto rcp_nr = [](float x) { float r0 = 1.0f / x; return r0 * (2.0f - x * r0); };
        auto rsqrt_nr = [](float x) { float r0 = 1.0f / std::sqrt(x); return (r0 * 0.5f) * (3.0f - (r0 * r0) * x); };
        auto maxss = [](float a, float b) { return (a > b) ? a : b; };
        auto minss = [](float a, float b) { return (a < b) ? a : b; };
        auto cross = [](const float a[4], const float b[4], float o[4]) {
            o[0] = (a[1] * b[2]) - (a[2] * b[1]);
            o[1] = (a[2] * b[0]) - (a[0] * b[2]);
            o[2] = (a[0] * b[1]) - (a[1] * b[0]);
            o[3] = (a[3] * b[3]) - (a[3] * b[3]);
        };
        auto dot3 = [](const float a[4], const float b[4]) {
            return (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + 0.0f);
        };

        float r = *rad_p;
        float denom = (r * r) + bits_f32(0x38d1b717u);
        float two_denom = 2.0f * denom;
        float inv_two_denom = rcp_nr(two_denom);
        float two_over_denom = 2.0f * rcp_nr(denom);

        uint32_t cached = 0xffffffffu;
        float tri_scale = 1.0f, lens[4]{}, u0[4]{}, u1[4]{}, u2[4]{}, un[4]{}, c0[4]{}, c1[4]{}, c2[4]{};
        const Aabb *pa = la, *pb = lb;
        int32_t ra = ca, rb = cb;
        while (ra > 0 && rb > 0) {
            bool sw = pa->minX > pb->minX;
            const Aabb *lead = sw ? pb : pa, *scan = sw ? pa : pb;
            uint32_t lmin_yz, lmax_yz;
            std::memcpy(&lmin_yz, &lead->minY, 4);
            std::memcpy(&lmax_yz, &lead->maxY, 4);
            for (; scan->minX < lead->maxX; ++scan) {
                uint32_t smin_yz, smax_yz;
                std::memcpy(&smin_yz, &scan->minY, 4);
                std::memcpy(&smax_yz, &scan->maxY, 4);
                if (((lmax_yz - smin_yz) | (smax_yz - lmin_yz)) & 0x80008000u) continue;
                uint32_t pi = sw ? scan->idx : pa->idx;
                uint32_t ti = sw ? pb->idx : scan->idx;
                const float *tv = tris + ti * 12;
                const float *v0 = tv, *v1 = tv + 4, *v2 = tv + 8;
                if (cached != ti) {
                    float e0[4], e1[4], e2[4], n[4];
                    for (int k = 0; k < 4; ++k) { e0[k] = v1[k] - v0[k]; e1[k] = v2[k] - v1[k]; e2[k] = v2[k] - v0[k]; }
                    cross(e0, e1, n);
                    float ds[4] = {dot3(e0, e0), dot3(e2, e2), dot3(e1, e1), dot3(n, n)};
                    float inv[4];
                    for (int k = 0; k < 4; ++k) { inv[k] = rsqrt_nr(ds[k]); lens[k] = ds[k] * inv[k]; }
                    for (int k = 0; k < 4; ++k) {
                        u0[k] = e0[k] * inv[0]; u2[k] = e2[k] * inv[1];
                        u1[k] = e1[k] * inv[2]; un[k] = n[k] * inv[3];
                    }
                    cross(u0, un, c0); cross(un, u2, c1); cross(u1, un, c2);
                    tri_scale = inv_two_denom * minss(lens[3], two_denom);
                    cached = ti;
                }
                const float *p = pos + pi * 4;
                float d0[4], d1v[4];
                for (int k = 0; k < 4; ++k) { d0[k] = p[k] - v0[k]; d1v[k] = p[k] - v1[k]; }
                float proj[4] = {dot3(d0, u0), dot3(d0, u2), dot3(d1v, u1), dot3(d0, un)};
                float lo[4] = {0.0f, 0.0f, 0.0f, -1000000.0f};
                float hi[4] = {lens[0], lens[1], lens[2], max_dist};
                float cl[4], q0[4], q1[4], q2[4], q3[4], dq0[4], dq1[4], dq2[4], dq3[4];
                for (int k = 0; k < 4; ++k) cl[k] = minss(maxss(proj[k], lo[k]), hi[k]);
                for (int k = 0; k < 4; ++k) {
                    q0[k] = v0[k] + u0[k] * cl[0]; q1[k] = v0[k] + u2[k] * cl[1];
                    q2[k] = v1[k] + u1[k] * cl[2]; q3[k] = p[k] - un[k] * cl[3];
                    dq0[k] = q0[k] - p[k]; dq1[k] = q1[k] - p[k]; dq2[k] = q2[k] - p[k]; dq3[k] = q3[k] - p[k];
                }
                float dsq0 = dot3(dq0, dq0), dsq1 = dot3(dq1, dq1), dsq2 = dot3(dq2, dq2), dsq3 = dot3(dq3, dq3);
                float b01 = (dsq0 < dsq1) ? dsq0 : dsq1;
                float s0 = dot3(c0, d0), s1 = dot3(c1, d0), s2 = dot3(c2, d1v);
                float smax = maxss(maxss(s2, s0), maxss(0.0f, s1));
                float d3e = (smax <= 0.0f) ? dsq3 : 33.0f;
                float b23 = (dsq2 < d3e) ? dsq2 : d3e;
                float md = (b01 < b23) ? b01 : b23;
                float t = bits_f32(f32_bits(two_over_denom * md) ^ 0x80000000u);
                t = maxss(-87.0f, t);
                t = (t * 12102203.0f) + 1064807296.0f;
                float w = bits_f32(static_cast<uint32_t>(static_cast<int32_t>(t)));
                float sc = tri_scale * w;
                float dir[4] = {un[0], un[1], un[2], 0.0f - proj[3]};
                for (int k = 0; k < 4; ++k) imp[pi * 4 + k] = (dir[k] * sc) + imp[pi * 4 + k];
            }
            if (sw) { ++pb; --rb; } else { ++pa; --ra; }
        }
    };

    alignas(16) const float particles[3 * 4] = {
        0.2f, 0.2f, 0.1f, 0.0f,   // interior of tri 0
        2.0f, 0.5f, 0.05f, 0.0f,  // exterior near edge of tri 0
        0.1f, 0.1f, -0.05f, 0.0f, // other side of tri 0, triggers cached_tri hit
    };
    alignas(16) const float tris[2 * 12] = {
        0.0f, 0.0f, 0.0f, 0.0f,   1.0f, 0.0f, 0.0f, 0.0f,   0.0f, 1.0f, 0.0f, 0.0f,
        5.0f, 5.0f, 5.0f, 0.0f,   6.0f, 5.0f, 5.0f, 0.0f,   5.0f, 6.0f, 5.0f, 0.0f,
    };
    // Sorted by minX with sentinel (minX=0xffff) at end of each array.
    // Includes both swapped (la.minX > lb.minX) and non-swapped pairs plus Y/Z miss!
    alignas(16) const Aabb list_a[4] = {
        {10, 10, 10, 0, 50, 50, 50, 0},
        {20, 10, 10, 1, 60, 50, 50, 0},
        {30, 80, 10, 2, 70, 90, 50, 0}, // Y miss against tri 0
        {0xffff, 0, 0, 0, 0xffff, 0, 0, 0},
    };
    alignas(16) const Aabb list_b[3] = {
        {5,  10, 10, 0, 45, 50, 50, 0}, // minX=5 < 10 -> swapped!
        {35, 10, 10, 1, 55, 50, 50, 0},
        {0xffff, 0, 0, 0, 0xffff, 0, 0, 0},
    };
    const float radius = 0.25f;

    alignas(16) float ref[12], got_abi[12], got_rc[12];
    for (int k = 0; k < 12; ++k) ref[k] = got_abi[k] = got_rc[k] = 0.125f * static_cast<float>(k);

    ref_solve(particles, 3, list_a, tris, 2, list_b, &radius, ref);
    fn(particles, nullptr, 3, list_a, tris, 2, list_b, &radius, got_abi);

    // Invoke 9-arg _rc entrypoint (6 GPR + 3 stack args).
    BbCpu cpu{};
    uint64_t stack[5] = {
        0xdeadbeefcafebabeull,
        reinterpret_cast<uint64_t>(list_b),
        reinterpret_cast<uint64_t>(&radius),
        reinterpret_cast<uint64_t>(got_rc),
        0,
    };
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(particles);
    cpu.regs.r[6] = 0;
    cpu.regs.r[2] = 3;
    cpu.regs.r[1] = reinterpret_cast<uint64_t>(list_a);
    cpu.regs.r[8] = reinterpret_cast<uint64_t>(tris);
    cpu.regs.r[9] = 2;
    hook.rc_fn(&cpu);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    assert(cpu.regs.rip == 0xdeadbeefcafebabeull);

    for (int k = 0; k < 12; ++k) {
        assert_f32_exact(got_abi[k], ref[k], "solve_tri_abi", k);
        assert_f32_exact(got_rc[k], ref[k], "solve_tri_rc", k);
    }

    // Zero-count safety.
    fn(particles, nullptr, 0, list_a, tris, 2, list_b, &radius, got_abi);
    fn(particles, nullptr, 3, list_a, tris, 0, list_b, &radius, got_abi);
    runtime_havok_native_set_test_solver_max_dist(nullptr);
    std::printf("  PASS solve_tri_impulses (0x0772ea0: swapped/non-swapped, cached tri, in/out, 9-arg ABI & _rc)\n");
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

static void check_guest(BbCpu &cpu, uint64_t *stack, uint64_t off) {
    cpu.regs.r[4] = (uintptr_t)stack;
    for (int i : {3,5,12,13,14,15}) cpu.regs.r[i] = 0x100u + i;
    g_hooks.at(off).rc_fn(&cpu);
    assert(cpu.regs.rip == stack[0] && cpu.regs.r[4] == (uintptr_t)(stack+1));
    for (int i : {3,5,12,13,14,15}) assert(cpu.regs.r[i] == 0x100u + i);
}

static void test_capsule() {
    using Vec = float __attribute__((vector_size(16)));
    using Fn = float *(*)(const uint8_t *, const Vec *, uint64_t, uint64_t, Vec *, Vec *, float *);
    auto fn = reinterpret_cast<Fn>(const_cast<void *>(g_hooks.at(0x746d20).native_fn));
    alignas(16) float shape[40]{}, distance[4];
    shape[8] = 4;
    shape[16] = 1;
    std::fill_n(shape+20, 4, 4.f);
    shape[32] = 1;
    shape[33] = 2;
    shape[36] = 1;
    Vec vertices[] = {{-2,0,0,4}, {7,0,0,3}, {2,2,0,5}, {4,0,-2,6}};
    Vec points[4], normals[4];
    auto run = [&] {
        assert(fn((uint8_t *)shape, vertices, 0, 0, points, normals, distance) == distance);
    };
    run();
    assert(points[0][0] == -1 && normals[0][0] == -1 && distance[0] == 1);
    const float estimate = 1.f / 3.f;
    const float refined = (.5f * estimate) * (3.f - 9.f * (estimate * estimate));
    assert(points[1][0] == 4 + 2*(3*refined) && normals[1][0] == 3*refined);
    assert(distance[1] == 9*refined - 2);
    assert(normals[2][1] == 1 && points[2][1] == 0 && distance[2] == 2);
    assert(normals[3][2] == -1 && points[3][2] == 0 && distance[3] == 2);
    assert(points[0][3] == 2 && points[2][3] == 5);
    shape[24] = 1;
    vertices[0] = Vec{-0.f,0,0,0};
    vertices[1] = Vec{0,0,0,0};
    vertices[2] = Vec{NAN,0,0,0};
    vertices[3] = Vec{INFINITY,0,0,0};
    run();
    assert(std::signbit(normals[0][0]) && distance[0] == -1);
    assert(normals[1][0] == 0 && distance[1] > 0 && distance[1] < .001f);
    assert(std::isnan(distance[2]) && std::isnan(distance[3]));
    shape[16] = shape[24] = 0;
    vertices[0] = Vec{3,2,1,0};
    uint64_t stack[] = {0x777, (uintptr_t)distance};
    BbCpu cpu{};
    cpu.regs.r[7] = (uintptr_t)shape;
    cpu.regs.r[6] = (uintptr_t)vertices;
    cpu.regs.r[8] = (uintptr_t)points;
    cpu.regs.r[9] = (uintptr_t)normals;
    check_guest(cpu, stack, 0x746d20);
    assert(cpu.regs.r[0] == (uintptr_t)distance);
    assert(!std::memcmp(points, vertices, 16) && normals[0][1] == 0 && distance[0] > 0);
}

static void test_partition() {
    using Fn = void (*)(const uint8_t *, int, const float *, const uint8_t *, const uint8_t *,
                        uint8_t *, int, float *, uint8_t);
    auto fn = reinterpret_cast<Fn>(const_cast<void *>(g_hooks.at(0x95d800).native_fn));
    uint8_t skel[128]{}, mask[40]{}, src[48*4], dst[48*32], ref[48*32];
    int16_t parts[4][8]{};
    uintptr_t ptr = (uintptr_t)parts;
    std::memcpy(skel+120, &ptr, 8);
    ptr = (uintptr_t)ref;
    std::memcpy(skel+56, &ptr, 8);
    for (int i = 0; i < 32; ++i) std::memset(ref + 48*i, 100+i, 48);
    for (int i = 0; i < 4; ++i) std::memset(src + 48*i, i+1, 48);
    float weights[] = {-0.f, NAN, INFINITY, .5f, 0}, out[34];
    mask[38] = 4;
    mask[32] = 13;
    parts[0][4] = 31; parts[0][5] = 2;
    parts[2][4] = 2; parts[2][5] = 2;
    parts[3][4] = 0; parts[3][5] = 4;
    out[7] = 33;
    std::memset(dst, 77, sizeof(dst));
    fn(src, 4, weights, skel, mask, dst, 6, out, 0);
    assert(dst[0] == 3 && dst[48] == 4 && dst[96] == 1 && dst[144] == 2 && dst[192] == 77);
    assert(out[0] == INFINITY && out[1] == .5f && std::signbit(out[2]) && std::isnan(out[3]));
    assert(out[4] == 0 && out[6] == 0 && out[7] == 33);
    uint64_t stack[] = {0x778,6,(uintptr_t)out,1};
    BbCpu cpu{};
    auto &a = cpu.regs.r;
    a[7] = (uintptr_t)src; a[6] = 4; a[2] = (uintptr_t)weights;
    a[1] = (uintptr_t)skel; a[8] = (uintptr_t)mask; a[9] = (uintptr_t)dst;
    check_guest(cpu, stack, 0x95d800);
    assert(dst[0] == 3 && dst[48] == 4 && !std::memcmp(dst+96, ref+96, 4*48));
    mask[38] = 0;
    weights[4] = 1;
    fn(src, 4, weights, skel, mask, dst, 32, out, 1);
    assert(!std::memcmp(dst, src, sizeof(src)) && !std::memcmp(dst+192, ref+192, 28*48));
    for (int i = 4; i < 32; ++i) assert(out[i] == 1);
    assert(out[32] == 0);
    weights[4] = NAN;
    std::memset(skel+56, 0, 8);
    fn(src, 4, weights, skel, mask, dst, 4, out, 1);
    const float identity[] = {0,0,0,0, 0,0,0,1, 1,1,1,1};
    assert(!std::memcmp(dst, identity, 48) && !std::memcmp(dst+48, identity, 48));
    assert(dst[96] == 3 && dst[144] == 4 && !growth_calls && !allocation_calls);
}

static void test_intern() {
    using Fn = uint8_t *(*)(uint8_t *, const uint8_t *, uint8_t *, const void *, uint64_t, uint32_t);
    auto fn = reinterpret_cast<Fn>(const_cast<void *>(g_hooks.at(0xa433a0).native_fn));
    uint8_t table[16]{}, ctx[24]{}, state[192]{}, first[32]{}, second[32]{};
    uint64_t slots[4]{};
    auto put = [](uint8_t *dst, uint64_t v) { std::memcpy(dst, &v, 8); };
    put(table, (uintptr_t)slots);
    table[12] = 3;
    put(ctx+16, (uintptr_t)state);
    state[184] = 2;
    first[16] = second[16] = 3;
    put(first+8, 3);
    put(second+8, (1ull<<62) | 3);
    std::memcpy(first+20, "a\0b", 3);
    const char key[] = "a\0c";
    std::memcpy(second+20, key, 3);
    assert(fn(table, ctx, first, first+20, 3, 3) == first);
    assert(fn(table, ctx, second, key, 3, 3) == second);
    assert(slots[3] == (uintptr_t)first && slots[0] == (uintptr_t)second && table[8] == 2);
    assert(fn(table, ctx, nullptr, key, 3, 3) == second && second[0] == 1);
    second[0] = 0;
    put(second+8, 1ull<<63);
    assert(fn(table, ctx, nullptr, nullptr, 0, 3) == second && second[0] == 0);
    assert(!growth_calls && !allocation_calls);
    BbCpu cpu{};
    bridge_cpu = &cpu;
    auto &a = cpu.regs.r;
    a[7] = (uintptr_t)table; a[6] = (uintptr_t)ctx;
    a[1] = (uintptr_t)key; a[8] = 3; a[9] = 6;
    uint64_t stack[] = {0x779,0};
    check_guest(cpu, stack, 0xa433a0);
    assert(a[0] == (uintptr_t)allocated_entry && grown_slots[6] == a[0] && table[8] == 3);
    assert(allocated_entry[8] == 3 && allocated_entry[16] == 6);
    assert(!std::memcmp(allocated_entry+20, key, 4));
    assert(growth_calls == 1 && allocation_calls == 1);
    bridge_cpu = nullptr;
}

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
        const size_t img_size = 0x51195a0u;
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
        test_base = base;
        runtime_havok_native_load(base);
        std::unordered_map<uint64_t, RegisteredHook> by_off;
        for (const auto &kv : g_hooks) by_off[kv.first - base] = kv.second;
        g_hooks.swap(by_off);
    } else {
#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
        const void *native_fns[35] = {};
        BbNativeRc rc_fns[35] = {};
        uint64_t offsets[35] = {};
        size_t sizes[35] = {};
        int count = 0;
        runtime_havok_native_get_test_hooks(native_fns, rc_fns, offsets, sizes, 35, &count);
        assert(count == 35);
        g_hooks.clear();
        for (int i = 0; i < count; ++i) {
            g_hooks[offsets[i]] = {native_fns[i], rc_fns[i], sizes[i]};
        }
#else
        std::fprintf(stderr, "eboot.elf required when built without BB_HAVOK_NATIVE_TEST_EXPORTS\n");
        return 1;
#endif
    }

    test_capsule();
    test_partition();
    test_intern();
    test_quat_unpack40();
    test_build_tri_xform();
    test_mesh_deform();
    test_spline_sample_rot();
    test_spline_sample_vec();
    test_convex_closest_vertex();
    test_convex_get_aabb();
    test_rot_from_quat();
    test_mat3_mul();
    test_mat4_set_transform();
    test_output_conversion();
    test_input_conversion();
    test_solve_tri_impulses();
    test_monitor_stream();

    // Test 0x71ac50: TtSolve Stretch Links
    {
        auto hook = g_hooks.at(OFF_SOLVE_STRETCH_LINKS);
        using Fn = void (*)(const void *, const void *, float);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        auto ref_solve = [](const uint8_t *cs, const uint8_t *ctx, float factor) {
            if (!(factor > 0.0f)) return;
            uint8_t *pos = nullptr;
            std::memcpy(&pos, ctx + 0x18, 8);
            int32_t n = 0;
            std::memcpy(&n, cs + 0x28, 4);
            const uint8_t *links = nullptr;
            std::memcpy(&links, cs + 0x20, 8);
            for (int32_t i = 0; i < n; ++i) {
                const uint8_t *lk = links + static_cast<size_t>(i) * 12u;
                uint16_t ib = 0, ia = 0;
                float max_d = 0.0f, stiff = 0.0f;
                std::memcpy(&ib, lk + 0, 2);
                std::memcpy(&ia, lk + 2, 2);
                std::memcpy(&max_d, lk + 4, 4);
                std::memcpy(&stiff, lk + 8, 4);
                float pa[4], pb[4];
                std::memcpy(pa, pos + static_cast<size_t>(ia) * 16u, 16);
                std::memcpy(pb, pos + static_cast<size_t>(ib) * 16u, 16);
                float d[4];
                for (int k = 0; k < 4; ++k) d[k] = pa[k] - pb[k];
                float dot = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + 0.0f);
                float inv = (dot <= 0.0f) ? 0.0f : (1.0f / std::sqrt(dot));
                float len = dot * inv;
                float err = max_d - len;
                float clamped = (err < 0.0f) ? err : 0.0f;
                float scaled = factor * (stiff * clamped);
                for (int k = 0; k < 4; ++k) pa[k] = pa[k] + scaled * (d[k] * inv);
                std::memcpy(pos + static_cast<size_t>(ia) * 16u, pa, 16);
            }
        };
        struct Link { uint16_t idxB, idxA; float maxDist, stiffness; };
        static_assert(sizeof(Link) == 12);
        std::vector<Link> links = {
            {0, 1, 1.0f, 0.5f},
            {1, 2, 2.5f, 1.0f}, // slack (len < maxDist -> clamped = 0)
            {2, 2, 0.0f, 0.8f}, // self-link (dot = 0 -> inv = 0)
            {0, 3, 0.5f, 0.25f},
            {3, 4, std::numeric_limits<float>::quiet_NaN(), 0.5f}, // NaN maxDist -> vminps picks 0
        };
        std::vector<float> init_pos = {
            0.0f, 0.0f, 0.0f, 1.0f,
            3.0f, 4.0f, 0.0f, 2.0f,
            3.5f, 4.0f, 0.5f, 3.0f,
            -1.0f, 2.0f, 2.0f, -4.0f,
            1.0f, 1.0f, 1.0f, 5.0f,
        };
        for (float factor : {0.0f, -0.5f, std::numeric_limits<float>::quiet_NaN(), 0.75f, 1.0f}) {
            std::vector<float> p_ref = init_pos, p_abi = init_pos, p_rc = init_pos;
            alignas(16) uint8_t cs[0x30]{}, ctx_ref[0x20]{}, ctx_abi[0x20]{}, ctx_rc[0x20]{};
            uint64_t lptr = reinterpret_cast<uint64_t>(links.data());
            int32_t nl = static_cast<int32_t>(links.size());
            std::memcpy(cs + 0x20, &lptr, 8);
            std::memcpy(cs + 0x28, &nl, 4);
            uint64_t pr = reinterpret_cast<uint64_t>(p_ref.data());
            uint64_t pa = reinterpret_cast<uint64_t>(p_abi.data());
            uint64_t pc = reinterpret_cast<uint64_t>(p_rc.data());
            std::memcpy(ctx_ref + 0x18, &pr, 8);
            std::memcpy(ctx_abi + 0x18, &pa, 8);
            std::memcpy(ctx_rc + 0x18, &pc, 8);
            ref_solve(cs, ctx_ref, factor);
            fn(cs, ctx_abi, factor);
            uint64_t stk[2] = {0xfeed01234567ull, 0};
            BbCpu cpu{};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(cs);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(ctx_rc);
            std::memcpy(reinterpret_cast<uint8_t *>(&cpu) + 0x90u, &factor, 4);
            hook.rc_fn(&cpu);
            assert(cpu.regs.rip == 0xfeed01234567ull);
            for (size_t i = 0; i < p_ref.size(); ++i) {
                assert(f32_bits(p_abi[i]) == f32_bits(p_ref[i]));
                assert(f32_bits(p_rc[i]) == f32_bits(p_ref[i]));
            }
        }
        std::printf("  PASS solveStretchLinks (0x71ac50: early-exit, slack, self, NaN, w-lane)\n");
    }

    // Test 0x446a00: hkString::memClear16
    {
        auto hook = g_hooks.at(OFF_MEM_CLEAR16);
        using Fn = void (*)(void *, int32_t);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        for (int32_t sz : {INT32_MIN, -32, -1, 0, 1, 15, 16, 17, 31, 32, 47, 64, 127}) {
            std::vector<uint8_t> b_ref(160, 0xa5), b_abi(160, 0xa5), b_rc(160, 0xa5);
            const int32_t n = sz >> 4;
            if (n > 0) std::memset(b_ref.data(), 0, static_cast<size_t>(n) << 4);
            fn(b_abi.data(), sz);
            uint64_t stk[2] = {0xcafe00112233ull, 0};
            BbCpu cpu{};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(b_rc.data());
            cpu.regs.r[6] = static_cast<uint64_t>(static_cast<uint32_t>(sz));
            hook.rc_fn(&cpu);
            assert(cpu.regs.rip == 0xcafe00112233ull);
            assert(b_abi == b_ref);
            assert(b_rc == b_ref);
        }
        std::printf("  PASS memClear16 (0x446a00: neg/INT32_MIN/<16/non-mult16/exact)\n");
    }

    // Test 0x24c5c40: hkStringMap::getWithDefault
    {
        auto hook = g_hooks.at(OFF_STRING_MAP_GET);
        using Fn = uint64_t (*)(const void *, const char *, uint64_t);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        struct Entry { uint64_t hash; const char *key; uint64_t val; };
        static_assert(sizeof(Entry) == 24);
        auto hk_hash = [](const char *s) -> uint64_t {
            if (!*s) return 0;
            uint64_t h = 0;
            for (const uint8_t *p = reinterpret_cast<const uint8_t *>(s); *p; ++p) {
                h = h * 31ull + static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(*p)));
            }
            return h & 0x7fffffffffffffffull;
        };
        std::vector<Entry> slots(8, {UINT64_MAX, nullptr, 0});
        auto insert = [&](const char *k, uint64_t v) {
            uint64_t h = hk_hash(k);
            size_t idx = h & 7u;
            while (slots[idx].hash != UINT64_MAX) idx = (idx + 1u) & 7u;
            slots[idx] = {h, k, v};
        };
        // Build clean map for exact checks
        slots.assign(8, {UINT64_MAX, nullptr, 0});
        insert("", 111);
        insert("alpha", 222);
        insert("\xff\x80hi", 333);
        insert("bone_root", 444);
        // Synthetic same-hash collision (forces strcmp to skip first match)
        uint64_t ha = hk_hash("coll_a");
        size_t pos = ha & 7u;
        while (slots[pos].hash != UINT64_MAX) pos = (pos + 1u) & 7u;
        slots[pos] = {ha, "coll_wrong", 777};
        pos = (pos + 1u) & 7u;
        while (slots[pos].hash != UINT64_MAX) pos = (pos + 1u) & 7u;
        slots[pos] = {ha, "coll_a", 888};

        uint8_t map_obj[0x10]{};
        uint64_t items_ptr = reinterpret_cast<uint64_t>(slots.data());
        int32_t mask = 7;
        std::memcpy(map_obj + 0x00, &items_ptr, 8);
        std::memcpy(map_obj + 0x0c, &mask, 4);

        auto check = [&](const char *k, uint64_t defv, uint64_t want) {
            assert(fn(map_obj, k, defv) == want);
            uint64_t stk[2] = {0xbeef98765432ull, 0};
            BbCpu cpu{};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(map_obj);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(k);
            cpu.regs.r[2] = defv;
            hook.rc_fn(&cpu);
            assert(cpu.regs.rip == 0xbeef98765432ull);
            assert(cpu.regs.r[0] == want);
        };
        check("", 55, 111);
        check("alpha", 55, 222);
        check("\xff\x80hi", 55, 333);
        check("bone_root", 55, 444);
        check("coll_a", 55, 888);
        check("missing", 123456789ull, 123456789ull);
        std::printf("  PASS stringMapGet (0x24c5c40: empty, signed-byte, collision, wrap, default)\n");
    }

    // Test 0x11ff110: Havok 16-bit quantized AABB midpoint min/max reduction
    {
        auto hook = g_hooks.at(OFF_AABB_U16_MID);
        using Fn = void (*)(void *, const void *, int32_t);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        auto ref_mid = [](uint16_t out[8], const uint16_t *in, int32_t count) {
            int16_t mn[4], mx[4];
            for (int k = 0; k < 4; ++k) {
                uint32_t s = static_cast<uint32_t>(in[k]) + static_cast<uint32_t>(in[k + 4]);
                int16_t m = static_cast<int16_t>(static_cast<uint16_t>(std::min<uint32_t>(s, 0xffffu) >> 1));
                mn[k] = m;
                mx[k] = m;
            }
            for (int32_t i = 1; i < count; ++i) {
                const uint16_t *p = in + static_cast<size_t>(i) * 8u;
                for (int k = 0; k < 4; ++k) {
                    uint32_t s = static_cast<uint32_t>(p[k]) + static_cast<uint32_t>(p[k + 4]);
                    int16_t m = static_cast<int16_t>(static_cast<uint16_t>(std::min<uint32_t>(s, 0xffffu) >> 1));
                    if (m < mn[k]) mn[k] = m;
                    if (m > mx[k]) mx[k] = m;
                }
            }
            std::memcpy(out, mn, 8);
            std::memcpy(out + 4, mx, 8);
        };
        // Includes saturation (0xf000 + 0xf000 -> 0xffff >> 1 = 0x7fff) and signed/unsigned boundary!
        std::vector<uint16_t> aabbs = {
            0xf000, 0x0001, 0x8000, 0x7fff, 0xf000, 0x0002, 0x8001, 0x0000,
            0x1000, 0x0000, 0x7fff, 0x8000, 0x1000, 0x0000, 0x7fff, 0x8000,
            0xffff, 0x4000, 0x0000, 0x1234, 0xffff, 0x4000, 0x0000, 0x4321,
            0x0000, 0x0000, 0xfffe, 0x0001, 0x0000, 0x0001, 0x0001, 0x0001,
        };
        for (int32_t cnt : {-3, 0, 1, 2, 3, 4}) {
            alignas(16) uint16_t out_ref[8]{}, out_abi[8]{}, out_rc[8]{};
            std::memset(out_ref, 0xcc, sizeof(out_ref));
            std::memset(out_abi, 0xcc, sizeof(out_abi));
            std::memset(out_rc, 0xcc, sizeof(out_rc));
            ref_mid(out_ref, aabbs.data(), cnt);
            fn(out_abi, aabbs.data(), cnt);
            uint64_t stk[2] = {0x11ff1100deadull, 0};
            BbCpu cpu{};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(out_rc);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(aabbs.data());
            cpu.regs.r[2] = static_cast<uint64_t>(static_cast<uint32_t>(cnt));
            hook.rc_fn(&cpu);
            assert(cpu.regs.rip == 0x11ff1100deadull);
            assert(std::memcmp(out_abi, out_ref, 16) == 0);
            assert(std::memcmp(out_rc, out_ref, 16) == 0);
        }
        std::printf("  PASS aabbU16MidMinMax (0x11ff110: count<2, saturation, signed min/max)\n");
    }

    // Test 0x11ff0c0: Havok 16-bit quantized AABB min/max reduction
    {
        auto hook = g_hooks.at(OFF_AABB_S16_MINMAX);
        using Fn = void (*)(void *, const void *, int32_t);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        auto ref_mm = [](int16_t out[8], const int16_t *in, int32_t count) {
            int16_t mn[8], mx[8];
            for (int k = 0; k < 8; ++k) mn[k] = mx[k] = in[k];
            for (int32_t i = 1; i < count; ++i) {
                const int16_t *p = in + static_cast<size_t>(i) * 8u;
                for (int k = 0; k < 8; ++k) {
                    if (p[k] < mn[k]) mn[k] = p[k];
                    if (p[k] > mx[k]) mx[k] = p[k];
                }
            }
            // Exact match: out[0..3] = mn[0..3], out[4..7] = mx[4..7]!
            std::memcpy(out, mn, 8);
            std::memcpy(out + 4, mx + 4, 8);
        };
        std::vector<int16_t> aabbs = {
            -30000, 100, -5, 32767,   10, -20, 30000, -32768,
            -32768, 50,   0, 1000,    20, -10, 32767, -100,
             10000, -1,  99, -5000,  -50,  40, -1000,  12345,
        };
        for (int32_t cnt : {-1, 0, 1, 2, 3}) {
            alignas(16) int16_t out_ref[8]{}, out_abi[8]{}, out_rc[8]{};
            ref_mm(out_ref, aabbs.data(), cnt);
            fn(out_abi, aabbs.data(), cnt);
            uint64_t stk[2] = {0x11ff0c00beefull, 0};
            BbCpu cpu{};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(out_rc);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(aabbs.data());
            cpu.regs.r[2] = static_cast<uint64_t>(static_cast<uint32_t>(cnt));
            hook.rc_fn(&cpu);
            assert(cpu.regs.rip == 0x11ff0c00beefull);
            assert(std::memcmp(out_abi, out_ref, 16) == 0);
            assert(std::memcmp(out_rc, out_ref, 16) == 0);
        }
        std::printf("  PASS aabbS16MinMax (0x11ff0c0: count<2, signed extremes, hi/lo lanes)\n");
    }

    // Test 0x2b84930 + 0x2b840e0: hk1AxisSweep::collide (self & two-list)
    {
        struct SapElem {
            uint16_t min_x, min_y, min_z, key_lo;
            uint16_t max_x, max_y, max_z, key_hi;
        };
        static_assert(sizeof(SapElem) == 16);
        auto pack_key = [](const SapElem &e) -> uint32_t {
            return static_cast<uint32_t>(e.key_lo) | (static_cast<uint32_t>(e.key_hi) << 16);
        };
        auto overlap = [](const SapElem &a, const SapElem &b) -> bool {
            return a.min_x <= b.max_x && b.min_x <= a.max_x &&
                   a.min_y <= b.max_y && b.min_y <= a.max_y &&
                   a.min_z <= b.max_z && b.min_z <= a.max_z;
        };
        std::vector<SapElem> a = {
            {10, 10, 10, 1, 50, 50, 50, 0x10},
            {20, 20, 20, 2, 40, 40, 40, 0x20},
            {25, 60, 10, 3, 60, 80, 50, 0x30}, // misses y with 1,2
            {30, 15, 15, 4, 55, 45, 45, 0x40},
            {100, 0, 0, 5, 120, 10, 10, 0x50},
            // 2 sentinels (loop unrolls 2-wide)
            {0xffff, 0, 0, 0, 0xffff, 0, 0, 0},
            {0xffff, 0, 0, 0, 0xffff, 0, 0, 0},
        };
        std::vector<SapElem> b = {
            {5, 15, 15, 11, 35, 35, 35, 0xa0},
            {22, 22, 22, 12, 45, 65, 45, 0xb0},
            {45, 62, 12, 13, 70, 75, 40, 0xc0},
            {105, 5, 5, 14, 115, 12, 12, 0xd0},
            {0xffff, 0, 0, 0, 0xffff, 0, 0, 0},
            {0xffff, 0, 0, 0, 0xffff, 0, 0, 0},
        };
        const int32_t na = 5, nb = 4;

        // Self-list
        auto hself = g_hooks.at(OFF_AXIS_SWEEP_SELF);
        using SelfFn = uint64_t (*)(const void *, int32_t, void *, int32_t, uint32_t *);
        SelfFn self_fn = reinterpret_cast<SelfFn>(const_cast<void *>(hself.native_fn));
        std::vector<std::pair<uint32_t, uint32_t>> want_self;
        for (int i = 0; i < na; ++i) {
            for (int j = i + 1; j < na; ++j) {
                if (overlap(a[i], a[j])) want_self.push_back({pack_key(a[i]), pack_key(a[j])});
            }
        }
        std::vector<uint32_t> p_abi(32, 0), p_rc(32, 0);
        uint32_t ov_abi = 99, ov_rc = 99;
        uint64_t n_abi = self_fn(a.data(), na, p_abi.data(), 16, &ov_abi);
        uint64_t stk[4] = {0x2b849300aaaaull, 0, 0, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(a.data());
        cpu.regs.r[6] = static_cast<uint64_t>(na);
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(p_rc.data());
        cpu.regs.r[1] = 16;
        cpu.regs.r[8] = reinterpret_cast<uint64_t>(&ov_rc);
        hself.rc_fn(&cpu);
        assert(cpu.regs.rip == 0x2b849300aaaaull);
        assert(n_abi == want_self.size() && cpu.regs.r[0] == want_self.size());
        assert(ov_abi == 0 && ov_rc == 0);
        for (size_t i = 0; i < want_self.size(); ++i) {
            assert(p_abi[i * 2] == want_self[i].first && p_abi[i * 2 + 1] == want_self[i].second);
            assert(p_rc[i * 2] == want_self[i].first && p_rc[i * 2 + 1] == want_self[i].second);
        }
        // Overflow count + count<=1
        uint32_t small_out[4]{};
        assert(self_fn(a.data(), na, small_out, 2, &ov_abi) == 2 && ov_abi == want_self.size() - 2);
        assert(self_fn(a.data(), 1, small_out, 2, &ov_abi) == 0 && ov_abi == 0);

        // Two-list
        auto htwo = g_hooks.at(OFF_AXIS_SWEEP_TWO);
        using TwoFn = uint64_t (*)(const void *, int32_t, const void *, int32_t, void *, int32_t, uint32_t *);
        TwoFn two_fn = reinterpret_cast<TwoFn>(const_cast<void *>(htwo.native_fn));
        std::vector<std::pair<uint32_t, uint32_t>> want_two;
        for (int i = 0; i < na; ++i) {
            for (int j = 0; j < nb; ++j) {
                if (overlap(a[i], b[j])) want_two.push_back({pack_key(a[i]), pack_key(b[j])});
            }
        }
        std::sort(want_two.begin(), want_two.end());
        p_abi.assign(64, 0);
        p_rc.assign(64, 0);
        ov_abi = 99;
        ov_rc = 99;
        uint64_t nt_abi = two_fn(a.data(), na, b.data(), nb, p_abi.data(), 32, &ov_abi);
        uint64_t stk2[2] = {0x2b840e00bbbbull, reinterpret_cast<uint64_t>(&ov_rc)};
        BbCpu cpu2{};
        cpu2.regs.r[4] = reinterpret_cast<uint64_t>(&stk2[0]);
        cpu2.regs.r[7] = reinterpret_cast<uint64_t>(a.data());
        cpu2.regs.r[6] = static_cast<uint64_t>(na);
        cpu2.regs.r[2] = reinterpret_cast<uint64_t>(b.data());
        cpu2.regs.r[1] = static_cast<uint64_t>(nb);
        cpu2.regs.r[8] = reinterpret_cast<uint64_t>(p_rc.data());
        cpu2.regs.r[9] = 32;
        htwo.rc_fn(&cpu2);
        assert(cpu2.regs.rip == 0x2b840e00bbbbull);
        assert(cpu2.regs.r[4] == reinterpret_cast<uint64_t>(&stk2[1]));
        assert(nt_abi == want_two.size() && cpu2.regs.r[0] == want_two.size());
        assert(ov_abi == 0 && ov_rc == 0);
        std::vector<std::pair<uint32_t, uint32_t>> got_abi, got_rc;
        for (size_t i = 0; i < want_two.size(); ++i) {
            got_abi.push_back({p_abi[i * 2], p_abi[i * 2 + 1]});
            got_rc.push_back({p_rc[i * 2], p_rc[i * 2 + 1]});
        }
        std::sort(got_abi.begin(), got_abi.end());
        std::sort(got_rc.begin(), got_rc.end());
        assert(got_abi == want_two && got_rc == want_two);
        // Overflow via _rc 7th stack arg
        ov_rc = 0;
        stk2[0] = 0x2b840e00ccccull;
        cpu2.regs.r[4] = reinterpret_cast<uint64_t>(&stk2[0]);
        cpu2.regs.r[9] = 2;
        htwo.rc_fn(&cpu2);
        assert(cpu2.regs.r[0] == 2 && ov_rc == want_two.size() - 2);
        std::printf("  PASS hk1AxisSweep::collide (0x2b84930 / 0x2b840e0: self, two-list, 7th arg, overflow)\n");
    }

    // Test 0x24c7fe0: hk::PointerMap::find
    {
        auto hook = g_hooks.at(OFF_POINTER_MAP_FIND);
        using Fn = uint64_t (*)(const void *, uint64_t, uint64_t);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        struct Entry { uint64_t k, v; };
        std::vector<Entry> slots(8, {UINT64_MAX, 0});
        auto insert = [&](uint64_t k, uint64_t v) {
            uint32_t idx = (static_cast<uint32_t>(k >> 4) * 0x9e3779b1u) & 7u;
            while (slots[idx].k != UINT64_MAX) idx = (idx + 1u) & 7u;
            slots[idx] = {k, v};
        };
        insert(0x10000010ull, 0xaaaa1111ull);
        insert(0x10000020ull, 0xbbbb2222ull);
        insert(0xdeadbeef000000f0ull, 0xcccc3333ull);
        // Force probe wrap across slot 7 -> 0.
        uint64_t wrap_k = 0;
        for (uint64_t c = 0x10; c < 0x10000; c += 0x10) {
            if (((static_cast<uint32_t>(c >> 4) * 0x9e3779b1u) & 7u) == 7u) {
                wrap_k = c;
                break;
            }
        }
        insert(wrap_k, 0x1111ull);
        insert(wrap_k + 0x80ull, 0x2222ull); // collides at slot 7 -> wraps to 0

        uint8_t map_obj[0x10]{};
        uint64_t ptr = reinterpret_cast<uint64_t>(slots.data());
        int32_t mask = 7;
        std::memcpy(map_obj + 0x00, &ptr, 8);
        std::memcpy(map_obj + 0x0c, &mask, 4);

        auto check = [&](const uint8_t *m, uint64_t k, uint64_t d, uint64_t want) {
            assert(fn(m, k, d) == want);
            uint64_t stk[2] = {0x24c7fe009999ull, 0};
            BbCpu cpu{};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(m);
            cpu.regs.r[6] = k;
            cpu.regs.r[2] = d;
            hook.rc_fn(&cpu);
            assert(cpu.regs.rip == 0x24c7fe009999ull);
            assert(cpu.regs.r[0] == want);
        };
        check(map_obj, 0x10000010ull, 99, 0xaaaa1111ull);
        check(map_obj, wrap_k + 0x80ull, 99, 0x2222ull);
        check(map_obj, 0x12345670ull, 0xfeedull, 0xfeedull);
        uint8_t empty_map[0x10]{};
        check(empty_map, 0x10000010ull, 0xbeefull, 0xbeefull);
        std::printf("  PASS hk::PointerMap::find (0x24c7fe0: hit, wrap collision, miss, empty)\n");
    }

    // Test 0x0448e80: hk::Quaternion::setAxisAngle
    {
        auto hook = g_hooks.at(OFF_QUAT_SET_AXIS_ANGLE);
        using Fn = void (*)(void *, const void *, float);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        auto fbits = [](uint32_t u) -> float {
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        auto ref_qaa = [&](float out[4], const float axis[4], float angle) {
            float half = angle * 0.5f;
            uint32_t hb = f32_bits(half);
            uint32_t sgn = hb & 0x80000000u;
            float ax = fbits(hb & 0x7fffffffu);
            float y = ax * fbits(0x3fa2f983u);
            int32_t emm2 = (y >= -2147483648.0f && y < 2147483648.0f)
                ? static_cast<int32_t>(y) : static_cast<int32_t>(0x80000000u);
            uint32_t j = (static_cast<uint32_t>(emm2) + 1u) & ~1u;
            float fj = static_cast<float>(static_cast<int32_t>(j));
            uint32_t cflip = ((~(j - 2u)) & 4u) << 29;
            sgn ^= (j & 4u) << 29;
            float xr = ((ax + fj * fbits(0xbf490000u)) + fj * fbits(0xb97da000u)) + fj * fbits(0xb3222169u);
            float z = xr * xr;
            float c = 1.0f + (((z * z) * (((z * fbits(0x37ccf5ceu) + fbits(0xbab6061au)) * z) + fbits(0x3d2aaaa5u))) - (z * 0.5f));
            float s = xr + (xr * (z * (((z * fbits(0xb94ca1f9u) + fbits(0x3c08839eu)) * z) + fbits(0xbe2aaaa3u))));
            uint32_t pick = ((j & 2u) == 0u) ? 0xffffffffu : 0u;
            float s_sel = pick ? s : c;
            float c_sel = (c - fbits((~pick) & f32_bits(c))) + (s - fbits(pick & f32_bits(s)));
            s_sel = (s_sel < 1.0f) ? s_sel : 1.0f;
            c_sel = (c_sel < 1.0f) ? c_sel : 1.0f;
            float sv = fbits(f32_bits(s_sel) ^ sgn);
            float cv = fbits(f32_bits(c_sel) ^ cflip);
            out[0] = sv * axis[0];
            out[1] = sv * axis[1];
            out[2] = sv * axis[2];
            out[3] = cv;
        };
        alignas(16) const float axis[4] = {0.57735026f, -0.57735026f, 0.57735026f, 99.0f};
        const float angles[] = {
            0.0f, -0.0f, 0.001f, -0.001f, 0.5f, 1.5707963f, 3.1415927f, -3.1415927f,
            6.2831855f, 12.345f, -12.345f, 100.0f, std::numeric_limits<float>::quiet_NaN(),
        };
        for (float ang : angles) {
            alignas(16) float ref[4]{}, abi[4]{}, rc[4]{};
            ref_qaa(ref, axis, ang);
            fn(abi, axis, ang);
            uint64_t stk[2] = {0x0448e8007777ull, 0};
            BbCpu cpu{};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(rc);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(axis);
            std::memcpy(reinterpret_cast<uint8_t *>(&cpu) + 0x90u, &ang, 4);
            hook.rc_fn(&cpu);
            assert(cpu.regs.rip == 0x0448e8007777ull);
            for (int k = 0; k < 4; ++k) {
                assert(f32_bits(abi[k]) == f32_bits(ref[k]));
                assert(f32_bits(rc[k]) == f32_bits(ref[k]));
            }
            if (!std::isnan(ang)) {
                assert(std::fabs(abi[3] - std::cos(ang * 0.5f)) < 1e-4f);
                assert(std::fabs(abi[0] - std::sin(ang * 0.5f) * axis[0]) < 1e-4f);
            }
        }
        std::printf("  PASS hk::Quaternion::setAxisAngle (0x0448e80: 0-ULP minimax, +/-0, pi, NaN)\n");
    }

    // Test 0x06c49b0: hkaPose::resetToPose
    {
        auto hook = g_hooks.at(OFF_POSE_RESET_TO_POSE);
        using Fn = void (*)(void *, const void *);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        for (int32_t nb : {0, 1, 7, 64}) {
            std::vector<uint8_t> skel(0x40, 0);
            std::memcpy(skel.data() + 0x30, &nb, 4);
            std::vector<uint8_t> src_data(std::max(1, nb) * 48, 0);
            std::vector<uint8_t> dst_abi(std::max(1, nb) * 48, 0xaa);
            std::vector<uint8_t> dst_rc(std::max(1, nb) * 48, 0x55);
            std::vector<uint32_t> flags_abi(std::max(1, nb), 0xdeadbeefu);
            std::vector<uint32_t> flags_rc(std::max(1, nb), 0xcafebabeu);
            for (size_t i = 0; i < src_data.size(); ++i) src_data[i] = static_cast<uint8_t>((i * 37 + nb) & 0xff);
            uint8_t src_arr[0x10]{};
            uint64_t sp = reinterpret_cast<uint64_t>(src_data.data());
            std::memcpy(src_arr, &sp, 8);

            auto make_pose = [&](uint8_t *pose, uint8_t *dst, uint32_t *fl) {
                std::memset(pose, 0x11, 0x40);
                uint64_t skp = reinterpret_cast<uint64_t>(skel.data());
                uint64_t dp = reinterpret_cast<uint64_t>(dst);
                uint64_t fp = reinterpret_cast<uint64_t>(fl);
                std::memcpy(pose + 0x00, &skp, 8);
                std::memcpy(pose + 0x08, &dp, 8);
                std::memcpy(pose + 0x28, &fp, 8);
            };
            uint8_t pose_abi[0x40]{}, pose_rc[0x40]{};
            make_pose(pose_abi, dst_abi.data(), flags_abi.data());
            make_pose(pose_rc, dst_rc.data(), flags_rc.data());

            fn(pose_abi, src_arr);
            call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(pose_rc),
                     reinterpret_cast<uint64_t>(src_arr), 0);

            uint16_t fa = 0, fr = 0;
            std::memcpy(&fa, pose_abi + 0x38, 2);
            std::memcpy(&fr, pose_rc + 0x38, 2);
            assert(fa == 0x0100u && fr == 0x0100u);
            if (nb > 0) {
                assert(std::memcmp(dst_abi.data(), src_data.data(), static_cast<size_t>(nb) * 48u) == 0);
                assert(std::memcmp(dst_rc.data(), src_data.data(), static_cast<size_t>(nb) * 48u) == 0);
                for (int32_t b = 0; b < nb; ++b) {
                    assert(flags_abi[b] == 2u && flags_rc[b] == 2u);
                }
            } else {
                assert(dst_abi[0] == 0xaa && dst_rc[0] == 0x55);
                assert(flags_abi[0] == 0xdeadbeefu && flags_rc[0] == 0xcafebabeu);
            }
        }
        std::printf("  PASS hkaPose::resetToPose (0x06c49b0: nb=0/1/7/64, boneFlags=2, state=0x0100)\n");
    }

    // Test 0x2a37760: hk1AxisSweep quantized-AABB pre-filter
    {
        auto hook = g_hooks.at(OFF_AXIS_SWEEP_PREFILTER);
        using Fn = uint64_t (*)(const void *, const void *, const void *, const void *, void *, int32_t);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
        auto make_box = [](uint16_t lx, uint16_t ly, uint16_t lz, uint16_t lk,
                           uint16_t hx, uint16_t hy, uint16_t hz, uint16_t hk) {
            std::array<uint16_t, 8> b = {lx, ly, lz, lk, hx, hy, hz, hk};
            return b;
        };
        auto pack_key = [](const std::array<uint16_t, 8> &b) -> uint32_t {
            return static_cast<uint32_t>(b[3]) | (static_cast<uint32_t>(b[7]) << 16);
        };
        auto ref_prefilter = [&](const std::vector<std::array<uint16_t, 8>> &la,
                                 const std::vector<std::array<uint16_t, 8>> &lb,
                                 const std::array<uint16_t, 8> &ba,
                                 const std::array<uint16_t, 8> &bb,
                                 bool same_ptr,
                                 std::vector<std::pair<uint32_t, uint32_t>> &out) {
            out.clear();
            if (same_ptr) {
                for (size_t i = 1; i + 2 < la.size(); ++i) {
                    for (size_t j = i + 1; j + 2 < la.size(); ++j) {
                        const auto &a = la[i], &b = la[j];
                        if (b[0] > a[4]) break;
                        if (a[4] >= b[0] && b[4] >= a[0] &&
                            a[5] >= b[1] && b[5] >= a[1] &&
                            a[6] >= b[2] && b[6] >= a[2]) {
                            out.emplace_back(pack_key(a), pack_key(b));
                        }
                    }
                }
                return;
            }
            uint16_t lo[3], hi[3];
            for (int k = 0; k < 3; ++k) {
                int16_t sa = static_cast<int16_t>(ba[k]), sb = static_cast<int16_t>(bb[k]);
                int16_t sA = static_cast<int16_t>(ba[k + 4]), sB = static_cast<int16_t>(bb[k + 4]);
                lo[k] = static_cast<uint16_t>(std::max(sa, sb));
                hi[k] = static_cast<uint16_t>(std::min(sA, sB));
            }
            std::vector<std::array<uint16_t, 8>> fa, fb;
            for (size_t i = 1; i + 2 < la.size(); ++i) {
                const auto &e = la[i];
                if (e[4] < lb[1][0]) continue;
                if (e[0] > hi[0]) break;
                if (e[5] >= lo[1] && e[6] >= lo[2] && hi[1] >= e[1] && hi[2] >= e[2]) {
                    fa.push_back(e);
                }
            }
            for (size_t i = 1; i + 2 < lb.size(); ++i) {
                const auto &e = lb[i];
                if (e[4] < lo[0]) continue;
                if (e[0] > hi[0]) break;
                if (e[5] >= lo[1] && e[6] >= lo[2] && hi[1] >= e[1] && hi[2] >= e[2]) {
                    fb.push_back(e);
                }
            }
            size_t ia = 0, ib = 0;
            while (ia < fa.size() && ib < fb.size()) {
                if (fb[ib][0] >= fa[ia][0]) {
                    for (size_t j = ib; j < fb.size() && fb[j][0] <= fa[ia][4]; ++j) {
                        const auto &a = fa[ia], &b = fb[j];
                        if (a[5] >= b[1] && b[5] >= a[1] && a[6] >= b[2] && b[6] >= a[2]) {
                            out.emplace_back(pack_key(a), pack_key(b));
                        }
                    }
                    ++ia;
                } else {
                    for (size_t j = ia; j < fa.size() && fa[j][0] <= fb[ib][4]; ++j) {
                        const auto &a = fa[j], &b = fb[ib];
                        if (a[5] >= b[1] && b[5] >= a[1] && a[6] >= b[2] && b[6] >= a[2]) {
                            out.emplace_back(pack_key(a), pack_key(b));
                        }
                    }
                    ++ib;
                }
            }
        };
        auto call_rc6 = [&](const void *la, const void *lb, const void *ba, const void *bb,
                            void *pairs, int32_t maxp) -> uint64_t {
            uint64_t stk[2] = {0x2a3776001234ull, 0};
            BbCpu cpu{};
            cpu.regs.r[0] = 0xdeadbeefdeadbeefull;
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(la);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(lb);
            cpu.regs.r[2] = reinterpret_cast<uint64_t>(ba);
            cpu.regs.r[1] = reinterpret_cast<uint64_t>(bb);
            cpu.regs.r[8] = reinterpret_cast<uint64_t>(pairs);
            cpu.regs.r[9] = static_cast<uint64_t>(static_cast<uint32_t>(maxp));
            hook.rc_fn(&cpu);
            assert(cpu.regs.rip == 0x2a3776001234ull);
            return cpu.regs.r[0];
        };

        auto make_list = [&](const std::vector<std::array<uint16_t, 8>> &items) {
            std::vector<std::array<uint16_t, 8>> lst;
            std::array<uint16_t, 8> hdr{};
            uint32_t cnt = static_cast<uint32_t>(items.size());
            std::memcpy(&hdr[0], &cnt, 4);
            lst.push_back(hdr);
            for (const auto &it : items) lst.push_back(it);
            lst.push_back(make_box(0xffffu, 0, 0, 0, 0xffffu, 0, 0, 0));
            lst.push_back(make_box(0xffffu, 0, 0, 0, 0xffffu, 0, 0, 0));
            return lst;
        };

        std::mt19937 rng(0x2a37760u);
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<std::array<uint16_t, 8>> items_a, items_b;
            const int na = (trial == 0) ? 75 : (trial == 1 ? 0 : (1 + static_cast<int>(rng() % 20)));
            const int nb = (trial == 0) ? 75 : (trial == 2 ? 0 : (1 + static_cast<int>(rng() % 20)));
            for (int i = 0; i < na; ++i) {
                uint16_t lx = static_cast<uint16_t>(rng() % 200);
                uint16_t ly = static_cast<uint16_t>(rng() % 200);
                uint16_t lz = static_cast<uint16_t>(rng() % 200);
                items_a.push_back(make_box(lx, ly, lz, static_cast<uint16_t>(i + 1),
                                           lx + static_cast<uint16_t>(rng() % 80),
                                           ly + static_cast<uint16_t>(rng() % 80),
                                           lz + static_cast<uint16_t>(rng() % 80), 0x10));
            }
            for (int i = 0; i < nb; ++i) {
                uint16_t lx = static_cast<uint16_t>(rng() % 200);
                uint16_t ly = static_cast<uint16_t>(rng() % 200);
                uint16_t lz = static_cast<uint16_t>(rng() % 200);
                items_b.push_back(make_box(lx, ly, lz, static_cast<uint16_t>(i + 100),
                                           lx + static_cast<uint16_t>(rng() % 80),
                                           ly + static_cast<uint16_t>(rng() % 80),
                                           lz + static_cast<uint16_t>(rng() % 80), 0x20));
            }
            std::sort(items_a.begin(), items_a.end(), [](const auto &x, const auto &y) { return x[0] < y[0]; });
            std::sort(items_b.begin(), items_b.end(), [](const auto &x, const auto &y) { return x[0] < y[0]; });
            auto la = make_list(items_a);
            auto lb = make_list(items_b);
            auto ba = (trial == 0) ? make_box(0, 0, 0, 0, 400, 400, 400, 0) : make_box(10, 15, 20, 0, 220, 210, 230, 0);
            auto bb = (trial == 0) ? make_box(0, 0, 0, 0, 400, 400, 400, 0) : make_box(30, 25, 10, 0, 200, 220, 210, 0);
            if (trial == 3) { ba = make_box(200, 200, 200, 0, 250, 250, 250, 0); bb = make_box(10, 10, 10, 0, 20, 20, 20, 0); }

            const bool same_ptr = (trial == 4);
            std::vector<std::pair<uint32_t, uint32_t>> ref;
            ref_prefilter(la, same_ptr ? la : lb, ba, same_ptr ? ba : bb, same_ptr, ref);
            const int32_t maxp = static_cast<int32_t>(ref.size() + 16);
            std::vector<uint32_t> pa(maxp * 2, 0xddddddddu), pr(maxp * 2, 0xddddddddu);
            const uint64_t ret_nat = fn(la.data(), same_ptr ? la.data() : lb.data(), ba.data(), same_ptr ? ba.data() : bb.data(), pa.data(), maxp);
            const uint64_t ret_rc = call_rc6(la.data(), same_ptr ? la.data() : lb.data(), ba.data(), same_ptr ? ba.data() : bb.data(), pr.data(), maxp);
            assert(ret_nat == ref.size());
            assert(ret_rc == ref.size());
            assert(std::memcmp(pa.data(), pr.data(), pa.size() * 4) == 0);
            for (size_t i = 0; i < ref.size(); ++i) {
                assert(pa[i * 2 + 0] == ref[i].first && pa[i * 2 + 1] == ref[i].second);
            }
            if (ref.size() < static_cast<size_t>(maxp)) {
                assert(pa[ref.size() * 2] == 0xddddddddu);
            }
        }
        std::printf("  PASS hk1AxisSweep pre-filter (0x2a37760: two-list, self, disjoint, empty, heap>64)\n");
    }

    // Test 0x043c300, 0x06c4aa0, 0x06c5570: hkaPose syncModelSpace cluster
    {
        auto ref_dot3 = [](const float a[4], const float b[4]) -> float {
            return (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + 0.0f);
        };
        auto ref_cross = [](const float e1[4], const float e2[4], float out[4]) {
            float ax = e1[0] * e2[1] - e1[1] * e2[0];
            float ay = e1[1] * e2[2] - e1[2] * e2[1];
            float az = e1[2] * e2[0] - e1[0] * e2[2];
            out[0] = ay; out[1] = az; out[2] = ax; out[3] = 0.0f;
        };
        auto ref_rot_inv_dir = [&](const float q[4], const float v[4], float out[4]) {
            float qw2 = q[3] * q[3] - 0.5f;
            float d = ref_dot3(q, v);
            float c[4]; ref_cross(v, q, c);
            for (int k = 0; k < 4; ++k) {
                float t = ((qw2 * v[k]) + (d * q[k])) + (c[k] * q[3]);
                out[k] = t + t;
            }
        };
        auto ref_rot_dir = [&](const float q[4], const float v[4], float out[4]) {
            float qw2 = q[3] * q[3] - 0.5f;
            float d = ref_dot3(q, v);
            float c[4]; ref_cross(q, v, c);
            for (int k = 0; k < 4; ++k) {
                float t = ((qw2 * v[k]) + (d * q[k])) + (c[k] * q[3]);
                out[k] = t + t;
            }
        };
        auto ref_qmul = [&](const float p[4], const float c[4], float out[4]) {
            float cr[4]; ref_cross(p, c, cr);
            for (int k = 0; k < 3; ++k) out[k] = ((p[3] * c[k]) + cr[k]) + (c[3] * p[k]);
            out[3] = (p[3] * c[3]) - ref_dot3(p, c);
        };
        auto ref_calc = [&](uint8_t *pose, int32_t bone) -> uint8_t * {
            uint32_t *bf = *reinterpret_cast<uint32_t **>(pose + 0x28);
            uint8_t *mp = *reinterpret_cast<uint8_t **>(pose + 0x18);
            uint8_t *lp = *reinterpret_cast<uint8_t **>(pose + 0x08);
            uint8_t *sk = *reinterpret_cast<uint8_t **>(pose + 0x00);
            int16_t *par = *reinterpret_cast<int16_t **>(sk + 0x18);
            if (!(bf[bone] & 2u)) return mp + bone * 48;
            int32_t cur = bone;
            while (true) {
                int32_t p = par[cur];
                if (p == -1) {
                    std::memcpy(mp + cur * 48, lp + cur * 48, 48);
                    bf[cur] &= ~2u;
                    break;
                }
                bf[cur] |= 8u;
                cur = p;
                if (!(bf[cur] & 2u)) break;
            }
            for (int32_t d = cur; d < bone; ++d) {
                int32_t ch = d + 1;
                if (!(bf[ch] & 8u)) continue;
                int32_t p = par[ch];
                float pm[12], cl[12], cm[12];
                std::memcpy(pm, mp + p * 48, 48);
                std::memcpy(cl, lp + ch * 48, 48);
                float rp[4]; ref_rot_dir(pm + 4, cl, rp);
                for (int k = 0; k < 4; ++k) cm[k] = pm[k] + rp[k];
                ref_qmul(pm + 4, cl + 4, cm + 4);
                for (int k = 0; k < 4; ++k) cm[8 + k] = pm[8 + k] * cl[8 + k];
                std::memcpy(mp + ch * 48, cm, 48);
                bf[ch] &= ~0xau;
            }
            return mp + bone * 48;
        };
        auto ref_access = [&](uint8_t *pose, int32_t bone, int32_t mode) -> uint8_t * {
            uint8_t *sk = *reinterpret_cast<uint8_t **>(pose + 0x00);
            int32_t nb = *reinterpret_cast<int32_t *>(sk + 0x30);
            int16_t *par = *reinterpret_cast<int16_t **>(sk + 0x18);
            uint32_t *bf = *reinterpret_cast<uint32_t **>(pose + 0x28);
            uint8_t *mp = *reinterpret_cast<uint8_t **>(pose + 0x18);
            uint8_t *lp = *reinterpret_cast<uint8_t **>(pose + 0x08);
            if (mode != 0) {
                bf[bone] |= 4u;
                if (bone + 1 < nb) {
                    for (int32_t i = bone + 1; i < nb; ++i) {
                        int32_t p = par[i];
                        if (p == -1 || !(bf[p] & 4u)) continue;
                        if (bf[i] & 1u) {
                            uint8_t *pm_ptr = (bf[p] & 2u) ? ref_calc(pose, p) : (mp + p * 48);
                            float pm[12], cm[12], cl[12], inv_p[4], inv_q[4], inv_s[4], rp[4];
                            std::memcpy(pm, pm_ptr, 48);
                            std::memcpy(cm, mp + i * 48, 48);
                            ref_rot_inv_dir(pm + 4, pm, inv_p);
                            for (int k = 0; k < 4; ++k) inv_p[k] = bits_f32(f32_bits(inv_p[k]) ^ 0x80000000u);
                            for (int k = 0; k < 3; ++k) inv_q[k] = bits_f32(f32_bits(pm[4 + k]) ^ 0x80000000u);
                            inv_q[3] = pm[7];
                            for (int k = 0; k < 3; ++k) inv_s[k] = ref_rcp_nr(pm[8 + k]);
                            inv_s[3] = 0.0f;
                            ref_rot_dir(inv_q, cm, rp);
                            for (int k = 0; k < 4; ++k) cl[k] = inv_p[k] + rp[k];
                            ref_qmul(inv_q, cm + 4, cl + 4);
                            for (int k = 0; k < 4; ++k) cl[8 + k] = cm[8 + k] * inv_s[k];
                            std::memcpy(lp + i * 48, cl, 48);
                            bf[i] &= ~1u;
                        }
                        bf[i] |= 4u;
                        pose[0x38] = 0;
                    }
                    for (int32_t i = bone + 1; i < nb; ++i) {
                        if (bf[i] & 4u) bf[i] = (bf[i] & ~6u) | 2u;
                    }
                }
            } else {
                for (int32_t i = bone + 1; i < nb; ++i) {
                    if (par[i] == bone) {
                        if (bf[i] & 2u) ref_calc(pose, i);
                        bf[i] = 1u;
                        pose[0x39] = 0;
                    }
                }
            }
            if (bf[bone] & 2u) ref_calc(pose, bone);
            bf[bone] = 1u;
            pose[0x39] = 0;
            return mp + bone * 48;
        };

        // 0x043c300
        {
            auto hook = g_hooks.at(OFF_VEC_ROT_INV_DIR);
            using Fn = void (*)(void *, const void *, const void *);
            Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));
            alignas(16) const float q[4] = {0.2f, -0.3f, 0.4f, 0.84261498f};
            alignas(16) const float v[4] = {1.5f, -2.5f, 3.25f, 0.0f};
            alignas(16) float ref[4]{}, abi[4]{}, rc[4]{};
            ref_rot_inv_dir(q, v, ref);
            fn(abi, q, v);
            call_rc3(hook.rc_fn, reinterpret_cast<uint64_t>(rc),
                     reinterpret_cast<uint64_t>(q), reinterpret_cast<uint64_t>(v));
            for (int k = 0; k < 4; ++k) {
                assert_f32_exact(abi[k], ref[k], "rot_inv_dir_abi", k);
                assert_f32_exact(rc[k], ref[k], "rot_inv_dir_rc", k);
            }
            // Alias test: out == v
            alignas(16) float av[4] = {v[0], v[1], v[2], v[3]};
            fn(av, q, av);
            for (int k = 0; k < 4; ++k) assert_f32_exact(av[k], ref[k], "rot_inv_dir_alias", k);
        }

        // 0x06c4aa0 and 0x06c5570
        auto h_calc = g_hooks.at(OFF_POSE_CALC_MODEL);
        auto h_acc = g_hooks.at(OFF_POSE_ACCESS_MODEL);
        using CalcFn = void *(*)(void *, int32_t);
        using AccFn = void *(*)(void *, int32_t, int32_t);
        CalcFn calc_fn = reinterpret_cast<CalcFn>(const_cast<void *>(h_calc.native_fn));
        AccFn acc_fn = reinterpret_cast<AccFn>(const_cast<void *>(h_acc.native_fn));

        const int32_t kBones = 6;
        const int16_t parents[kBones] = {-1, 0, 1, 1, 2, 0};
        std::mt19937 rng(0x6c5570u);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        auto init_pose = [&](std::vector<uint8_t> &sk, std::vector<float> &lp,
                             std::vector<float> &mp, std::vector<uint32_t> &bf,
                             std::vector<uint8_t> &pose, uint32_t init_flags[kBones]) {
            sk.assign(0x40, 0);
            uint64_t pp = reinterpret_cast<uint64_t>(parents);
            std::memcpy(sk.data() + 0x18, &pp, 8);
            std::memcpy(sk.data() + 0x30, &kBones, 4);
            lp.resize(kBones * 12);
            mp.resize(kBones * 12);
            std::mt19937 local_rng(0x13579u);
            for (int b = 0; b < kBones; ++b) {
                for (int k = 0; k < 3; ++k) { lp[b * 12 + k] = dist(local_rng); mp[b * 12 + k] = dist(local_rng); }
                lp[b * 12 + 3] = 0.0f; mp[b * 12 + 3] = 0.0f;
                float qx = dist(local_rng) * 0.25f, qy = dist(local_rng) * 0.25f, qz = dist(local_rng) * 0.25f;
                float qw = std::sqrt(std::max(0.01f, 1.0f - (qx * qx + qy * qy + qz * qz)));
                lp[b * 12 + 4] = qx; lp[b * 12 + 5] = qy; lp[b * 12 + 6] = qz; lp[b * 12 + 7] = qw;
                mp[b * 12 + 4] = qx * 0.5f; mp[b * 12 + 5] = qy * 0.5f; mp[b * 12 + 6] = qz * 0.5f;
                mp[b * 12 + 7] = std::sqrt(std::max(0.01f, 1.0f - (qx * qx + qy * qy + qz * qz) * 0.25f));
                for (int k = 0; k < 3; ++k) {
                    lp[b * 12 + 8 + k] = 0.5f + std::fabs(dist(local_rng));
                    mp[b * 12 + 8 + k] = 0.5f + std::fabs(dist(local_rng));
                }
                lp[b * 12 + 11] = 0.0f; mp[b * 12 + 11] = 0.0f;
            }
            bf.assign(init_flags, init_flags + kBones);
            pose.assign(0x40, 0);
            uint64_t p_sk = reinterpret_cast<uint64_t>(sk.data());
            uint64_t p_lp = reinterpret_cast<uint64_t>(lp.data());
            uint64_t p_mp = reinterpret_cast<uint64_t>(mp.data());
            uint64_t p_bf = reinterpret_cast<uint64_t>(bf.data());
            std::memcpy(pose.data() + 0x00, &p_sk, 8);
            std::memcpy(pose.data() + 0x08, &p_lp, 8);
            std::memcpy(pose.data() + 0x18, &p_mp, 8);
            std::memcpy(pose.data() + 0x28, &p_bf, 8);
            pose[0x38] = 1; pose[0x39] = 1;
        };

        // Test calcModelSpace across bones 0..5
        uint32_t calc_flags[kBones] = {2, 2, 2, 0, 2, 2};
        for (int32_t target = 0; target < kBones; ++target) {
            std::vector<uint8_t> skr, ska, skc, pr, pa, pc;
            std::vector<float> lpr, lpa, lpc, mpr, mpa, mpc;
            std::vector<uint32_t> bfr, bfa, bfc;
            init_pose(skr, lpr, mpr, bfr, pr, calc_flags);
            init_pose(ska, lpa, mpa, bfa, pa, calc_flags);
            init_pose(skc, lpc, mpc, bfc, pc, calc_flags);
            uint8_t *rr = ref_calc(pr.data(), target);
            void *ra = calc_fn(pa.data(), target);
            BbCpu cpu{}; uint64_t stk[2] = {0x06c4aa001111ull, 0};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(pc.data());
            cpu.regs.r[6] = static_cast<uint64_t>(target);
            h_calc.rc_fn(&cpu);
            assert(cpu.regs.rip == 0x06c4aa001111ull);
            assert(reinterpret_cast<uint8_t *>(ra) - pa.data() == 0 ? true : (static_cast<uint8_t *>(ra) - reinterpret_cast<uint8_t *>(mpa.data())) == (rr - reinterpret_cast<uint8_t *>(mpr.data())));
            assert(reinterpret_cast<uint8_t *>(cpu.regs.r[0]) - reinterpret_cast<uint8_t *>(mpc.data()) == rr - reinterpret_cast<uint8_t *>(mpr.data()));
            for (size_t k = 0; k < mpr.size(); ++k) {
                assert_f32_exact(mpa[k], mpr[k], "calc_mp_abi", static_cast<int>(k));
                assert_f32_exact(mpc[k], mpr[k], "calc_mp_rc", static_cast<int>(k));
            }
            assert(bfa == bfr && bfc == bfr);
        }

        // Test accessBoneModelSpace for mode=0 and mode=1 across bones 0..5
        uint32_t acc_flags[kBones] = {2, 1, 2, 1, 1, 2};
        for (int32_t mode : {0, 1}) {
            for (int32_t target = 0; target < kBones; ++target) {
                std::vector<uint8_t> skr, ska, skc, pr, pa, pc;
                std::vector<float> lpr, lpa, lpc, mpr, mpa, mpc;
                std::vector<uint32_t> bfr, bfa, bfc;
                init_pose(skr, lpr, mpr, bfr, pr, acc_flags);
                init_pose(ska, lpa, mpa, bfa, pa, acc_flags);
                init_pose(skc, lpc, mpc, bfc, pc, acc_flags);
                uint8_t *rr = ref_access(pr.data(), target, mode);
                void *ra = acc_fn(pa.data(), target, mode);
                BbCpu cpu{}; uint64_t stk[2] = {0x06c557002222ull, 0};
                cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
                cpu.regs.r[7] = reinterpret_cast<uint64_t>(pc.data());
                cpu.regs.r[6] = static_cast<uint64_t>(target);
                cpu.regs.r[2] = static_cast<uint64_t>(mode);
                h_acc.rc_fn(&cpu);
                assert(cpu.regs.rip == 0x06c557002222ull);
                assert(static_cast<uint8_t *>(ra) - reinterpret_cast<uint8_t *>(mpa.data()) == rr - reinterpret_cast<uint8_t *>(mpr.data()));
                assert(reinterpret_cast<uint8_t *>(cpu.regs.r[0]) - reinterpret_cast<uint8_t *>(mpc.data()) == rr - reinterpret_cast<uint8_t *>(mpr.data()));
                for (size_t k = 0; k < mpr.size(); ++k) {
                    assert_f32_exact(mpa[k], mpr[k], "acc_mp_abi", static_cast<int>(k));
                    assert_f32_exact(mpc[k], mpr[k], "acc_mp_rc", static_cast<int>(k));
                    assert_f32_exact(lpa[k], lpr[k], "acc_lp_abi", static_cast<int>(k));
                    assert_f32_exact(lpc[k], lpr[k], "acc_lp_rc", static_cast<int>(k));
                }
                assert(bfa == bfr && bfc == bfr);
                assert(pa[0x38] == pr[0x38] && pc[0x38] == pr[0x38]);
                assert(pa[0x39] == pr[0x39] && pc[0x39] == pr[0x39]);
            }
        }
        std::printf("  PASS hkaPose::syncModelSpace cluster (0x043c300, 0x06c4aa0, 0x06c5570: 0-ULP)\n");
    }

    // Test 0x11c92e0: Havok narrowphase contact loop
    {
        auto hook = g_hooks.at(OFF_NARROWPHASE_LOOP);
        using Fn = void (*)(void *, uint64_t, void *, void *, int32_t, const void *, const void *);
        Fn fn = reinterpret_cast<Fn>(const_cast<void *>(hook.native_fn));

        auto ref_narrow = [&](uint8_t *ctx, uint8_t *out_a, uint8_t *in_a, int32_t count,
                              const uint8_t *params, const uint8_t *mats, int &cb_hits) {
            cb_hits = 0;
            auto rf = [](const uint8_t *p) { float v; std::memcpy(&v, p, 4); return v; };
            auto ru16 = [](const uint8_t *p) { uint16_t v; std::memcpy(&v, p, 2); return v; };
            auto ru32 = [](const uint8_t *p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
            auto ru64 = [](const uint8_t *p) { uint64_t v; std::memcpy(&v, p, 8); return v; };
            auto dot3 = [](const float a[4]) { return (a[0] * a[0] + a[1] * a[1]) + (a[2] * a[2] + 0.0f); };
            auto rsqrt_nr = [](float d) {
                if (d <= 0.0f) return 0.0f;
                float r = 1.0f / std::sqrt(d);
                return (0.5f * r) * (3.0f - d * (r * r));
            };
            float p40[4], pd0[4], pf0[4];
            std::memcpy(p40, params + 0x40, 16);
            std::memcpy(pd0, params + 0xd0, 16);
            std::memcpy(pf0, params + 0xf0, 16);
            for (int32_t i = 0; i < count; ++i) {
                float d0[4], d1[4] = {}, b0[4], b1[4] = {}, diff0[4], diff1[4];
                std::memcpy(d0, out_a, 16);
                std::memcpy(d1, out_a + 0x0c, 12);
                std::memcpy(b0, in_a, 16);
                std::memcpy(b1, in_a + 0x0c, 12);
                for (int k = 0; k < 4; ++k) { diff0[k] = d0[k] - b0[k]; diff1[k] = d1[k] - b1[k]; }
                const uint8_t *m = mats + (static_cast<size_t>(ru16(in_a + 0x1c)) << 6);
                float dot0 = dot3(diff0);
                float inv0 = (dot0 <= 0.0f) ? 0.0f : (1.0f / std::sqrt(dot0));
                float len0 = inv0 * dot0;
                float thr20 = rf(m + 0x20);
                float r0[4];
                for (int k = 0; k < 4; ++k) {
                    float dir = diff0[k] * inv0;
                    float s24 = rf(m + 0x24) * p40[k];
                    float mn = (s24 < len0) ? s24 : len0;
                    float sc = (len0 - mn) * dir;
                    r0[k] = (thr20 < len0) ? diff0[k] : sc;
                }
                float lim10 = rf(m + 0x10);
                if (dot0 > lim10 * lim10) {
                    for (int k = 0; k < 4; ++k) if (std::isnan(r0[k])) r0[k] = 0.0f;
                    float dd = dot3(r0);
                    float iv = rsqrt_nr(dd);
                    float cl = iv * dd;
                    if (lim10 < cl) {
                        for (int k = 0; k < 4; ++k) r0[k] = r0[k] * (iv * lim10);
                    }
                }
                float lim14 = rf(m + 0x14);
                float blim = bits_f32(static_cast<uint32_t>(ru16(in_a + 0x1e)) << 16);
                float ml1 = (lim14 < blim) ? lim14 : blim;
                float dot1 = dot3(diff1);
                if (dot1 > ml1 * ml1) {
                    for (int k = 0; k < 4; ++k) if (std::isnan(diff1[k])) diff1[k] = 0.0f;
                    float dd = dot3(diff1);
                    float iv = rsqrt_nr(dd);
                    float cl = iv * dd;
                    if (ml1 < cl) {
                        for (int k = 0; k < 4; ++k) diff1[k] = diff1[k] * (iv * ml1);
                    }
                }
                float nb0[4], nb1[4];
                for (int k = 0; k < 4; ++k) {
                    nb0[k] = b0[k] + pf0[k] * r0[k];
                    nb1[k] = b1[k] + pf0[k] * diff1[k];
                }
                std::memcpy(in_a, nb0, 16);
                std::memcpy(in_a + 0x0c, nb1, 12);
                float lv[4];
                for (int k = 0; k < 4; ++k) lv[k] = pd0[k] * rf(m + 0x08);
                if (ctx) {
                    const uint8_t *obj = reinterpret_cast<const uint8_t *>(ru64(ctx + 0x30));
                    uint32_t mm = ru32(m + 0x04);
                    if (mm & ru32(obj + 0x440)) {
                        int32_t nl = static_cast<int32_t>(ru32(obj + 0x444));
                        for (int32_t k = 0; k < nl; ++k) {
                            const uint8_t *ent = obj + 0x450 + k * 0x10;
                            if (mm & ru32(ent - 8)) {
                                ++cb_hits;
                                lv[0] += 10.0f; lv[1] -= 5.0f; lv[2] += 2.5f;
                            }
                        }
                    }
                }
                float o0[4], o1[4];
                for (int k = 0; k < 4; ++k) { o0[k] = (r0[k] + nb0[k]) + lv[k]; o1[k] = diff1[k] + nb1[k]; }
                o0[3] = o1[0];
                std::memcpy(out_a, o0, 16);
                std::memcpy(out_a + 0x10, o1 + 1, 8);
                out_a += 0x20;
                in_a += 0x20;
            }
        };

        std::vector<uint8_t> params(0x100, 0);
        float p40[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        float pd0[4] = {1.0f, -0.5f, 0.25f, 0.0f};
        float pf0[4] = {0.5f, 0.5f, 0.5f, 0.0f};
        std::memcpy(params.data() + 0x40, p40, 16);
        std::memcpy(params.data() + 0xd0, pd0, 16);
        std::memcpy(params.data() + 0xf0, pf0, 16);

        std::vector<uint8_t> mats(4 * 0x40, 0);
        auto set_mat = [&](int idx, uint32_t mask, float f08, float f10, float f14, float f20, float f24) {
            uint8_t *m = mats.data() + idx * 0x40;
            std::memcpy(m + 0x04, &mask, 4);
            std::memcpy(m + 0x08, &f08, 4);
            std::memcpy(m + 0x10, &f10, 4);
            std::memcpy(m + 0x14, &f14, 4);
            std::memcpy(m + 0x20, &f20, 4);
            std::memcpy(m + 0x24, &f24, 4);
        };
        set_mat(0, 0x0u, 1.5f, 1.0f, 0.75f, 0.5f, 0.8f);
        set_mat(1, 0x3u, 2.0f, 0.5f, 0.5f, 5.0f, 0.4f);

        std::vector<uint8_t> vtbl(0x80, 0);
        std::memcpy(vtbl.data() + 0x60, &mock_listener_fn_addr, 8);
        std::vector<uint8_t> listener(0x10, 0);
        uint64_t vt_ptr = reinterpret_cast<uint64_t>(vtbl.data());
        std::memcpy(listener.data(), &vt_ptr, 8);
        std::vector<uint8_t> obj(0x470, 0);
        uint32_t obj_mask = 0x1u; int32_t nl = 2;
        uint32_t em0 = 0x2u, em1 = 0x1u;
        uint64_t lp = reinterpret_cast<uint64_t>(listener.data());
        std::memcpy(obj.data() + 0x440, &obj_mask, 4);
        std::memcpy(obj.data() + 0x444, &nl, 4);
        std::memcpy(obj.data() + 0x448, &em0, 4);
        std::memcpy(obj.data() + 0x450, &lp, 8);
        std::memcpy(obj.data() + 0x458, &em1, 4);
        std::memcpy(obj.data() + 0x460, &lp, 8);
        std::vector<uint8_t> ctx(0x40, 0);
        uint64_t op = reinterpret_cast<uint64_t>(obj.data());
        std::memcpy(ctx.data() + 0x30, &op, 8);

        const int32_t cnt = 3;
        std::vector<uint8_t> out_init(cnt * 0x20, 0), in_init(cnt * 0x20, 0);
        auto set_elem = [&](std::vector<uint8_t> &o, std::vector<uint8_t> &in, int idx,
                            float dx, float dy, float dz, float dw, float ex, float ey, float ez,
                            float bx, float by, float bz, float bw, float fx, float fy, float fz,
                            uint32_t id, uint16_t mat_idx, uint16_t bf16) {
            float d[6] = {dx, dy, dz, ex, ey, ez};
            float b[6] = {bx, by, bz, fx, fy, fz};
            std::memcpy(o.data() + idx * 0x20, d, 24);
            std::memcpy(o.data() + idx * 0x20 + 0x18, &dw, 4);
            std::memcpy(in.data() + idx * 0x20, b, 24);
            std::memcpy(in.data() + idx * 0x20 + 0x18, &id, 4);
            std::memcpy(in.data() + idx * 0x20 + 0x1c, &mat_idx, 2);
            std::memcpy(in.data() + idx * 0x20 + 0x1e, &bf16, 2);
            (void)bw;
        };
        set_elem(out_init, in_init, 0, 3.0f, 4.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 42u, 0, 0x3f80u);
        set_elem(out_init, in_init, 1, 0.5f, 0.25f, 0.1f, 0.0f, 2.0f, -1.0f, 0.5f, 0.1f, 0.2f, 0.3f, 0.0f, 0.0f, 0.0f, 0.0f, 99u, 1, 0x3f00u);
        set_elem(out_init, in_init, 2, std::numeric_limits<float>::quiet_NaN(), 2.0f, 1.0f, 0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 77u, 1, 0x4000u);

        auto oa = out_init, oc = out_init, orr = out_init;
        auto ia = in_init, ic = in_init, irr = in_init;
        int ref_hits = 0;
        ref_narrow(ctx.data(), orr.data(), irr.data(), cnt, params.data(), mats.data(), ref_hits);

        BbCpu cpu{};
        bridge_cpu = &cpu;
        listener_calls = 0;
        fn(ctx.data(), 0, oa.data(), ia.data(), cnt, params.data(), mats.data());
        assert(listener_calls == ref_hits && listener_calls == 4);
        assert(last_listener_elem_id == 77u);

        listener_calls = 0;
        uint64_t stk[2] = {0x11c92e003333ull, reinterpret_cast<uint64_t>(mats.data())};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(ctx.data());
        cpu.regs.r[6] = 0;
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(oc.data());
        cpu.regs.r[1] = reinterpret_cast<uint64_t>(ic.data());
        cpu.regs.r[8] = static_cast<uint64_t>(cnt);
        cpu.regs.r[9] = reinterpret_cast<uint64_t>(params.data());
        hook.rc_fn(&cpu);
        assert(cpu.regs.rip == 0x11c92e003333ull);
        assert(listener_calls == ref_hits && listener_calls == 4);
        assert(std::memcmp(oa.data(), orr.data(), oa.size()) == 0);
        assert(std::memcmp(oc.data(), orr.data(), oc.size()) == 0);
        assert(std::memcmp(ia.data(), irr.data(), ia.size()) == 0);
        assert(std::memcmp(ic.data(), irr.data(), ic.size()) == 0);
        // Zero-count no-op check
        auto oz = out_init;
        fn(ctx.data(), 0, oz.data(), ia.data(), 0, params.data(), mats.data());
        assert(oz == out_init);
        std::printf("  PASS Havok narrowphase loop (0x11c92e0: NR clamp, bf16, NaN scrub, listener vcall, 0-ULP)\n");
    }

    // hkThreadMemory::deallocate (0x443080) and hkThreadMemory::allocate (0x442f30)
    {
        using HkDeallocFn = void (*)(uint8_t *, uint8_t *, int32_t);
        using HkAllocFn = uint64_t (*)(uint8_t *, int32_t);
        const auto &hd = g_hooks.at(0x443080u);
        const auto &ha = g_hooks.at(0x442f30u);
        auto dealloc_fn = reinterpret_cast<HkDeallocFn>(const_cast<void *>(hd.native_fn));
        auto alloc_fn = reinterpret_cast<HkAllocFn>(const_cast<void *>(ha.native_fn));

        std::vector<uint8_t> vt(0x60, 0), mem(0x20, 0), tm(0x200, 0);
        std::memcpy(vt.data() + 0x10, &mock_hk_alloc_addr, 8);
        std::memcpy(vt.data() + 0x18, &mock_hk_dealloc_addr, 8);
        std::memcpy(vt.data() + 0x38, &mock_hk_batch_addr, 8);
        uint64_t vtp = reinterpret_cast<uint64_t>(vt.data());
        uint64_t memp = reinterpret_cast<uint64_t>(mem.data());
        std::memcpy(mem.data(), &vtp, 8);
        std::memcpy(tm.data() + 0x08, &memp, 8);
        int32_t max_num = 2;
        std::memcpy(tm.data() + 0x10, &max_num, 4);
        // Small row lookup: (64+31)>>5 = 2 -> row 1; row_size[1] = 64
        tm[0x158 + 2] = 1;
        uint32_t r1_sz = 64;
        std::memcpy(tm.data() + 0x118 + 1 * 4, &r1_sz, 4);
        // Large row lookup: (1024-1)>>10 = 0 -> row 3; row_size[3] = 1024
        int32_t row3 = 3;
        std::memcpy(tm.data() + 0x170 + 0, &row3, 4);
        uint32_t r3_sz = 1024;
        std::memcpy(tm.data() + 0x118 + 3 * 4, &r3_sz, 4);

        uint64_t blk1[4]{}, blk2[4]{}, blk3[4]{}, blk4[4]{};
        hk_alloc_calls = hk_dealloc_calls = hk_batch_calls = hk_overflow_calls = 0;
        bridge_cpu = nullptr;

        // NULL dealloc no-op
        dealloc_fn(tm.data(), nullptr, 64);
        assert(hk_dealloc_calls == 0 && hk_overflow_calls == 0);

        // Large (> 0x2000) forwarded to vtable[0x18] / vtable[0x10]
        dealloc_fn(tm.data(), reinterpret_cast<uint8_t *>(blk1), 0x2001);
        assert(hk_dealloc_calls == 1 && hk_last_size == 0x2001);
        assert(alloc_fn(tm.data(), 0x2004) == 0xbeef2004ull);
        assert(hk_alloc_calls == 1);

        // Free-list push + overflow (max_num=2) + pop
        dealloc_fn(tm.data(), reinterpret_cast<uint8_t *>(blk1), 64);
        dealloc_fn(tm.data(), reinterpret_cast<uint8_t *>(blk2), 64);
        dealloc_fn(tm.data(), reinterpret_cast<uint8_t *>(blk3), 64);
        assert(hk_overflow_calls == 1 && hk_last_row == 1);
        assert(alloc_fn(tm.data(), 64) == reinterpret_cast<uint64_t>(blk2));
        assert(alloc_fn(tm.data(), 64) == reinterpret_cast<uint64_t>(blk1));

        // Large row (> 0x280) batch refill via _rc (max_num=10 -> capped to 4)
        max_num = 10;
        std::memcpy(tm.data() + 0x10, &max_num, 4);
        hk_batch_supply[0] = reinterpret_cast<uint64_t>(blk1);
        hk_batch_supply[1] = reinterpret_cast<uint64_t>(blk2);
        hk_batch_supply[2] = reinterpret_cast<uint64_t>(blk3);
        hk_batch_supply[3] = reinterpret_cast<uint64_t>(blk4);
        BbCpu cpu{};
        alignas(16) uint64_t stk[16]{};
        stk[15] = 0x442f30001234ull;
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[15]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(tm.data());
        cpu.regs.r[6] = 1024;
        bridge_cpu = &cpu;
        ha.rc_fn(&cpu);
        assert(cpu.regs.rip == 0x442f30001234ull);
        assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stk[16]));
        assert(cpu.regs.r[0] == reinterpret_cast<uint64_t>(blk1));
        assert(hk_batch_calls == 1 && hk_last_size == 1024);
        // Free-list pushed blk2, blk3, blk4 in order => LIFO pops blk4, blk3, blk2
        bridge_cpu = nullptr;
        assert(alloc_fn(tm.data(), 1024) == reinterpret_cast<uint64_t>(blk4));
        assert(alloc_fn(tm.data(), 1024) == reinterpret_cast<uint64_t>(blk3));
        assert(alloc_fn(tm.data(), 1024) == reinterpret_cast<uint64_t>(blk2));

        // max_num == 0 falls back directly to vtable[0x10](row_sz)
        max_num = 0;
        std::memcpy(tm.data() + 0x10, &max_num, 4);
        assert(alloc_fn(tm.data(), 1024) == 0xbeef0400ull);
        std::printf("  PASS hkThreadMemory alloc/dealloc (0x442f30/0x443080: fast/large/overflow/batch)\n");
    }

    std::printf("ALL Havok native tests passed! (native_calls=%d)\n", g_mock_native_calls);
    return 0;
}
