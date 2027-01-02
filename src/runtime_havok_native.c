/* Native ARM64/NEON replacements for pure-leaf Havok Cloth & Math functions:
 *
 *   0x43d4d0 (0x0ee B,  238 B): hk::QsTransform::toMatrix (quaternion+scale+pos -> 4x4 col-major)
 *   0x6db9e0 (0x106 B,  262 B): hk::Quaternion::unpack40 (40-bit packed quat -> float4)
 *   0x7384f0 (0x1e2 B,  482 B): "TtSolve Bend Stiffness"  (dihedral bend constraint inner loop)
 *   0x7422b0 (0x149 B,  329 B): "TtSolve Links"           (stretch link distance constraint solver)
 *   0x7464d0 (0x19f B,  415 B): "TtSolve Bend Links"      (bend/stretch range link constraint solver)
 *   0x76b150 (0x9f3 B, 2547 B): "TtMesh Mesh Deform"      (cloth mesh deform + triangle frames)
 *   0x76f040 (0xb42 B, 2882 B): "TtUpdate Sim Normals"    (accumulate triangle normals + normalize)
 *   0x254d030 (0x684 B, 1668 B): hkaSplineCompressedAnimation::sampleVector (float4 spline)
 *   0x254f070 (0x4c3 B, 1219 B): hkaSplineCompressedAnimation::sampleRotation (quat40 spline)
 *   0x2575d60 (0x289 B,  649 B): "TtBuild Triangle Transforms" (mode 0, safe rsqrt normalize)
 *   0x2575ff0 (0x280 B,  640 B): "TtBuild Triangle Transforms" (mode 2, rcp normalize)
 *   0x2576270 (0x262 B,  610 B): "TtBuild Triangle Transforms" (default mode, unnormalized)
 *   0x0b6bcb0 (0x133 B,  307 B): hkpConvexVerticesShape::findClosestVertex (NEON leaf)
 *   0x0b489f0 (0x13d B,  317 B): hkpConvexVerticesShape::getAabb (NEON leaf)
 *   0x0429b00 (0x08a B,  138 B): hk::Rotation::setFromQuaternion (NEON leaf)
 *   0x044b9d0 (0x094 B,  148 B): hk::Matrix3::multiply (NEON leaf)
 *   0x043b7e0 (0x04b B,   75 B): hk::Matrix4::setTransform (NEON leaf; rdi=src, rsi=dst)
 *   0x07164b0 (0x3f0 B, 1008 B): "TtOutput Conversion" (stream format converter leaf)
 *   0x0710100 (0x3a8 B,  936 B): "TtInput Conversion"  (stream format converter leaf)
 *   0x0772ea0 (0xa23 B, 2595 B): hkCloth SAP particle-vs-triangle impulse solver (NEON leaf)
 *   0x071ac50 (0x10e B,  270 B): "TtSolve Stretch Links" (NEON distance constraint solver)
 *   0x0446a00 (0x02f B,   47 B): hkString::memClear16 (16-byte truncated memset zero)
 *   0x24c5c40 (0x0d8 B,  216 B): hkStringMap::getWithDefault (signed-byte *31 hash + linear probe)
 *   0x11ff110 (0x062 B,   98 B): Havok 16-bit quantized AABB midpoint min/max reduction (NEON)
 *   0x11ff0c0 (0x043 B,   67 B): Havok 16-bit quantized AABB min/max reduction (NEON)
 *   0x2b84930 (0x118 B,  280 B): hk1AxisSweep::collide (self-list SAP, pure integer)
 *   0x2b840e0 (0x223 B,  547 B): hk1AxisSweep::collide (two-list SAP, pure integer)
 *   0x24c7fe0 (0x047 B,   71 B): hk::PointerMap::find (Fibonacci linear-probe hash)
 *   0x0448e80 (0x162 B,  354 B): hk::Quaternion::setAxisAngle (exact minimax polynomial, NEON)
 *   0x06c49b0 (0x059 B,   89 B): hkaPose::resetToPose (bulk hkQsTransform copy + bone flags)
 *   0x2a37760 (0x1be B,  446 B): hk1AxisSweep quantized-AABB pre-filter (calls axis_sweep_*_core)
 *   0x043c300 (0x063 B,   99 B): hkVector4::setRotatedInverseDir (NEON leaf)
 *   0x06c4aa0 (0x1ec B,  492 B): hkaPose::calculateBoneModelSpace (NEON leaf)
 *   0x06c5570 (0x3a7 B,  935 B): hkaPose::accessBoneModelSpace (inlines 0x43c300 & 0x6c4aa0)
 *   0x11c92e0 (0x31b B,  795 B): Havok narrowphase contact loop (NEON + optional listener vcall)
 *   0x0443080 (0x079 B,  121 B): hkThreadMemory::deallocate (free-list push + fallback)
 *   0x0442f30 (0x14b B,  331 B): hkThreadMemory::allocate   (free-list pop + batch refill)
 *
 * All forty are self-contained functions (zero game callbacks except optional listeners in
 * 0x11c92e0 and allocator fallback/refill in 0x443080/0x442f30; TtMesh Mesh Deform inlines its local frame-buffer allocation and triangle-frame
 * builders, sampleRotation reuses quat_unpack40_core, axisSweepPrefilter calls axis_sweep_*_core
 * directly, and accessBoneModelSpace inlines 0x43c300 and 0x6c4aa0) dominated by tight SSE vector
 * math across bb:GameMain and HavokWorker threads. Replacing them with native NEON C removes
 * recompiled flag/dispatch overhead and registers both bbcpu_set_native and bbcpu_set_native_rc +
 * bbcpu_recomp_exclude.
 *
 * Floating-point semantics match bbcpu exactly:
 *   - vdpps(..., 0x7f): ((x*x + y*y) + (z*z + 0.0f)) broadcast to all 4 lanes.
 *   - vcmple_osps + vrsqrtps + vandnps: 0.0f when dot <= 0.0f, else 1.0f / sqrtf(dot)
 *     (matching bbcpu's interpreter and ARM64 JIT, which compute exact 1/sqrt rather than an
 *     estimate). NaN is unordered so vcmple_osps is false and propagates NaN.
 *   - vrcpps: exact 1.0f / x (matching bbcpu's interpreter and ARM64 JIT).
 *   - B-spline Cox-de Boor denominators apply vrcpps + one Newton-Raphson step:
 *     r0 = 1.0f / x; r = r0 * (2.0f - x * r0).
 *   - vmaxps(0.0f, x): (0.0f > x) ? 0.0f : x (matches SSE vmaxps on -0.0f and NaN).
 *   - TtUpdate Sim Normals flip factor reproduces the binary's exact 1.0f - (float)flip * 4.0f
 *     (constant 0x47b3120 = 4.0f).
 *   - FP contraction is disabled (STDC FP_CONTRACT OFF) so vmulps+vaddps/vsubps never fuse.
 *   - Optional Havok monitor stream begin/end timestamps are preserved on the _rc fast path when
 *     fs_base and the game's TLS offset slot (0x53e4100) are available.
 *
 * BB_NATIVE_HAVOK=1 enables all hash-verified replacements (default 0 for A/B verification). */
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
#define BB_HAVOK_NEON 1
#else
#define BB_HAVOK_NEON 0
#endif

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU
enum {
    QS_TRANSFORM_TO_MATRIX_OFFSET = 0x43d4d0u,
    QS_TRANSFORM_TO_MATRIX_SIZE = 0xeeu,

    QUAT_UNPACK40_OFFSET = 0x6db9e0u,
    QUAT_UNPACK40_SIZE = 0x106u,

    SOLVE_BEND_STIFFNESS_OFFSET = 0x7384f0u,
    SOLVE_BEND_STIFFNESS_SIZE = 0x1e2u,

    SOLVE_LINKS_OFFSET = 0x7422b0u,
    SOLVE_LINKS_SIZE = 0x149u,

    SOLVE_BEND_LINKS_OFFSET = 0x7464d0u,
    SOLVE_BEND_LINKS_SIZE = 0x19fu,

    MESH_DEFORM_OFFSET = 0x76b150u,
    MESH_DEFORM_SIZE = 0x9f3u,

    UPDATE_SIM_NORMALS_OFFSET = 0x76f040u,
    UPDATE_SIM_NORMALS_SIZE = 0xb42u,

    SPLINE_SAMPLE_VEC_OFFSET = 0x254d030u,
    SPLINE_SAMPLE_VEC_SIZE = 0x684u,

    SPLINE_SAMPLE_ROT_OFFSET = 0x254f070u,
    SPLINE_SAMPLE_ROT_SIZE = 0x4c3u,

    BUILD_TRI_XFORM_NORM_OFFSET = 0x2575d60u,
    BUILD_TRI_XFORM_NORM_SIZE = 0x289u,

    BUILD_TRI_XFORM_RCP_OFFSET = 0x2575ff0u,
    BUILD_TRI_XFORM_RCP_SIZE = 0x280u,

    BUILD_TRI_XFORM_RAW_OFFSET = 0x2576270u,
    BUILD_TRI_XFORM_RAW_SIZE = 0x262u,

    CONVEX_CLOSEST_VERT_OFFSET = 0x0b6bcb0u,
    CONVEX_CLOSEST_VERT_SIZE = 0x133u,

    CONVEX_GET_AABB_OFFSET = 0x0b489f0u,
    CONVEX_GET_AABB_SIZE = 0x13du,

    ROT_FROM_QUAT_OFFSET = 0x0429b00u,
    ROT_FROM_QUAT_SIZE = 0x08au,

    MAT3_MUL_OFFSET = 0x044b9d0u,
    MAT3_MUL_SIZE = 0x094u,

    MAT4_SET_TRANSFORM_OFFSET = 0x043b7e0u,
    MAT4_SET_TRANSFORM_SIZE = 0x04bu,

    OUTPUT_CONV_OFFSET = 0x07164b0u,
    OUTPUT_CONV_SIZE = 0x3f0u,

    INPUT_CONV_OFFSET = 0x0710100u,
    INPUT_CONV_SIZE = 0x3a8u,

    SOLVE_TRI_IMPULSES_OFFSET = 0x0772ea0u,
    SOLVE_TRI_IMPULSES_SIZE = 0xa23u,

    SOLVE_STRETCH_LINKS_OFFSET = 0x071ac50u,
    SOLVE_STRETCH_LINKS_SIZE = 0x10eu,

    MEM_CLEAR16_OFFSET = 0x0446a00u,
    MEM_CLEAR16_SIZE = 0x02fu,

    STRING_MAP_GET_OFFSET = 0x24c5c40u,
    STRING_MAP_GET_SIZE = 0x0d8u,

    AABB_U16_MID_OFFSET = 0x11ff110u,
    AABB_U16_MID_SIZE = 0x062u,

    AABB_S16_MINMAX_OFFSET = 0x11ff0c0u,
    AABB_S16_MINMAX_SIZE = 0x043u,

    AXIS_SWEEP_SELF_OFFSET = 0x2b84930u,
    AXIS_SWEEP_SELF_SIZE = 0x118u,

    AXIS_SWEEP_TWO_OFFSET = 0x2b840e0u,
    AXIS_SWEEP_TWO_SIZE = 0x223u,

    POINTER_MAP_FIND_OFFSET = 0x24c7fe0u,
    POINTER_MAP_FIND_SIZE = 0x047u,

    QUAT_SET_AXIS_ANGLE_OFFSET = 0x0448e80u,
    QUAT_SET_AXIS_ANGLE_SIZE = 0x162u,

    /* BSS clamp upper bound for normal distance in 0x0772ea0. */
    SOLVE_TRI_MAX_DIST_SLOT = 0x54435b0u,

    /* Game data/string addresses used by Havok's optional hkMonitorStream timer ring. */
    MONITOR_TLS_OFFSET_SLOT = 0x53e4100u,
    STR_INPUT_CONV_BEGIN = 0x47ae4a7u,
    STR_INPUT_CONV_END = 0x47ae4bau,
    STR_OUTPUT_CONV_BEGIN = 0x47aec38u,
    STR_OUTPUT_CONV_END = 0x47aec4cu,
    STR_SOLVE_STRETCH_BEGIN = 0x47af18cu,
    STR_SOLVE_STRETCH_END = 0x47af1a2u,
    STR_SOLVE_LINKS_BEGIN = 0x47b1ce0u,
    STR_SOLVE_LINKS_END = 0x47b1ceeu,
    STR_SOLVE_BEND_BEGIN = 0x47b1e70u,
    STR_SOLVE_BEND_END = 0x47b1e83u,
    STR_MESH_DEFORM_BEGIN = 0x47b2f61u,
    STR_MESH_DEFORM_END = 0x47b2f74u,
    STR_BUILD_TRI_XFORM_BEGIN = 0x47b2f77u,
    STR_UPDATE_NORMALS_BEGIN = 0x47b31e4u,
    STR_UPDATE_NORMALS_END = 0x47b317fu,

    POSE_RESET_TO_POSE_OFFSET = 0x06c49b0u,
    POSE_RESET_TO_POSE_SIZE = 0x059u, /* 89 bytes */

    AXIS_SWEEP_PREFILTER_OFFSET = 0x2a37760u,
    AXIS_SWEEP_PREFILTER_SIZE = 0x1beu, /* 446 bytes */

    VEC_ROT_INV_DIR_OFFSET = 0x043c300u,
    VEC_ROT_INV_DIR_SIZE = 0x063u, /* 99 bytes */

    POSE_CALC_MODEL_OFFSET = 0x06c4aa0u,
    POSE_CALC_MODEL_SIZE = 0x1ecu, /* 492 bytes */

    POSE_ACCESS_MODEL_OFFSET = 0x06c5570u,
    POSE_ACCESS_MODEL_SIZE = 0x3a7u, /* 935 bytes */

    NARROWPHASE_LOOP_OFFSET = 0x11c92e0u,
    NARROWPHASE_LOOP_SIZE = 0x31bu, /* 795 bytes */

    /* Byte offsets inside BbCpu (bbcpu/src/cpu/cpu_internal.h). Kept local so src/ does not
     * require Zydis headers. */
    BBCPU_OFF_V0_F0 = 0x90u,
    BBCPU_OFF_V1_F0 = 0xb0u,
    BBCPU_OFF_FS_BASE = 0x298u,
};

/* Raw eboot.bin hashes and post-patch_fs_loads (runtime_prepare.c rewrites `mov rax, fs:[0]`
 * 0x64 -> 0x65 before probe.c loads the image) FNV-1a hashes. */
static const uint64_t QS_TRANSFORM_TO_MATRIX_FNV1A = 0xb10a6cf23b88e197ull;
static const uint64_t QUAT_UNPACK40_FNV1A = 0xf1747ebddd3515eaull;
static const uint64_t SOLVE_BEND_STIFFNESS_FNV1A = 0x7c250b05c1c45692ull;
static const uint64_t SOLVE_LINKS_FNV1A_RAW = 0xbfc923c7b176a3ccull;
static const uint64_t SOLVE_LINKS_FNV1A_PATCHED = 0x37edb96d992b7c8dull;
static const uint64_t SOLVE_BEND_LINKS_FNV1A_RAW = 0xb19302bd9a78eac2ull;
static const uint64_t SOLVE_BEND_LINKS_FNV1A_PATCHED = 0x86b67c1b76c2513bull;
static const uint64_t MESH_DEFORM_FNV1A_RAW = 0xf06b1057ea8f1fbdull;
static const uint64_t MESH_DEFORM_FNV1A_PATCHED = 0xbea45a03af0b6a5full;
static const uint64_t UPDATE_SIM_NORMALS_FNV1A_RAW = 0x476e651362ef78c8ull;
static const uint64_t UPDATE_SIM_NORMALS_FNV1A_PATCHED = 0x0c55f1ae28be25d4ull;
static const uint64_t SPLINE_SAMPLE_VEC_FNV1A_RAW = 0x1dcbb72b616a34f9ull;
static const uint64_t SPLINE_SAMPLE_VEC_FNV1A_PATCHED = 0x1dcbb72b616a34f9ull;
static const uint64_t SPLINE_SAMPLE_ROT_FNV1A_RAW = 0xb473bb42d06beadcull;
static const uint64_t SPLINE_SAMPLE_ROT_FNV1A_PATCHED = 0xb473bb42d06beadcull;
static const uint64_t BUILD_TRI_XFORM_NORM_FNV1A_RAW = 0x4ee5f940664c4608ull;
static const uint64_t BUILD_TRI_XFORM_NORM_FNV1A_PATCHED = 0xba2e9b3f41bbada8ull;
static const uint64_t BUILD_TRI_XFORM_RCP_FNV1A_RAW = 0x862df24e19284b5aull;
static const uint64_t BUILD_TRI_XFORM_RCP_FNV1A_PATCHED = 0x36e3b36ca3a2b550ull;
static const uint64_t BUILD_TRI_XFORM_RAW_FNV1A_RAW = 0x53b70dc351696193ull;
static const uint64_t BUILD_TRI_XFORM_RAW_FNV1A_PATCHED = 0xef4d4d630b06b079ull;
static const uint64_t CONVEX_CLOSEST_VERT_FNV1A = 0x5994084f810cc367ull;
static const uint64_t CONVEX_GET_AABB_FNV1A = 0x70e2bdcb88cc499eull;
static const uint64_t ROT_FROM_QUAT_FNV1A = 0x470d4b2bba76ff79ull;
static const uint64_t MAT3_MUL_FNV1A = 0x6c873a6bb7d0e118ull;
static const uint64_t MAT4_SET_TRANSFORM_FNV1A = 0xbd52d88ff838aa27ull;
static const uint64_t OUTPUT_CONV_FNV1A_RAW = 0x55bdcd8df59a019bull;
static const uint64_t OUTPUT_CONV_FNV1A_PATCHED = 0x421b7ae3ad64dfc1ull;
static const uint64_t INPUT_CONV_FNV1A_RAW = 0xd7a9f96f0d2765d0ull;
static const uint64_t INPUT_CONV_FNV1A_PATCHED = 0x407b6ce7d39a261eull;
static const uint64_t SOLVE_TRI_IMPULSES_FNV1A = 0xa5bbfdbbd042d2d9ull;
static const uint64_t SOLVE_STRETCH_LINKS_FNV1A_RAW = 0xdb864b129bf508c9ull;
static const uint64_t SOLVE_STRETCH_LINKS_FNV1A_PATCHED = 0x7848347f81ea4ddeull;
static const uint64_t MEM_CLEAR16_FNV1A = 0x7f90502495bcf28cull;
static const uint64_t STRING_MAP_GET_FNV1A = 0x6a731c621ff2e5a2ull;
static const uint64_t AABB_U16_MID_FNV1A = 0x7f62ae83dab3a836ull;
static const uint64_t AABB_S16_MINMAX_FNV1A = 0xca3d8bf5ae4bac17ull;
static const uint64_t AXIS_SWEEP_SELF_FNV1A = 0xf334e2154b6fa58bull;
static const uint64_t AXIS_SWEEP_TWO_FNV1A = 0x88afab97af34421aull;
static const uint64_t POINTER_MAP_FIND_FNV1A = 0xc7a57151f3d08329ull;
static const uint64_t QUAT_SET_AXIS_ANGLE_FNV1A = 0x4c5e6a7cfa9a8d5dull;
static const uint64_t POSE_RESET_TO_POSE_FNV1A = 0xef21abe431a9fd3cull;
static const uint64_t AXIS_SWEEP_PREFILTER_FNV1A = 0xea46911691b79664ull;
static const uint64_t VEC_ROT_INV_DIR_FNV1A = 0x8a263c23776aee9aull;
static const uint64_t POSE_CALC_MODEL_FNV1A = 0x0641f0446c668f63ull;
static const uint64_t POSE_ACCESS_MODEL_FNV1A = 0x3a4accd54f0ae44cull;
static const uint64_t NARROWPHASE_LOOP_FNV1A = 0x08a845106c44907bull;

static uint64_t g_image_base = 0;
#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
static const float *g_test_solver_max_dist_ptr = NULL;
#endif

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

static inline float cpu_read_xmm1_f32(const BbCpu *cpu) {
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)cpu + BBCPU_OFF_V1_F0, sizeof(v));
    return v;
}

static inline uint64_t cpu_read_fs_base(const BbCpu *cpu) {
    uint64_t fs_base = 0;
    memcpy(&fs_base, (const uint8_t *)cpu + BBCPU_OFF_FS_BASE, sizeof(fs_base));
    return fs_base;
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

static inline void store_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void store_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void store_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static inline int16_t load_i16(const uint8_t *p) {
    int16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}
#if BB_HAVOK_NEON
static inline void store_f32(uint8_t *p, float v) { memcpy(p, &v, sizeof(v)); }
#endif

static inline int32_t hk_x86_cvttss2si32(float v) {
    if (!(v >= -2147483648.0f && v < 2147483648.0f)) return (int32_t)0x80000000u;
    return (int32_t)v;
}

static inline float hk_bits_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t hk_f32_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint16_t hk_f32_to_f16_trunc(uint32_t bits) {
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const int32_t e = (int32_t)exp - 0x70;
    uint32_t mant = bits & 0x7fffffu;
    if (e > 0) {
        return (uint16_t)(sign | ((uint32_t)e << 10) | (mant >> 13));
    }
    if (e >= -10) {
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(0x71 - (int32_t)exp) & 31u;
        return (uint16_t)(sign | ((mant >> shift) >> 13));
    }
    return 0u;
}

static inline uint32_t hk_f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15);
    int32_t exp = (int32_t)((h >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(h & 0x3ffu);
    if (exp == 0) {
        if (mant == 0u) return sign << 31;
        exp = 1;
        do {
            mant += mant;
            --exp;
        } while ((mant & 0x400u) == 0u);
        mant &= 0xfffffbfeu;
    }
    return (sign << 31) | (((uint32_t)exp << 23) + 0x38000000u) | (mant << 13);
}

/* Mirror Havok's hkMonitorStream begin/end entry write (no-op if disabled or full). */
static inline uint64_t havok_monitor_stream(uint64_t fs_base) {
    if (!fs_base || !g_image_base) return 0;
    const uint64_t tcb = load_u64((const uint8_t *)(uintptr_t)fs_base);
    if (!tcb) return 0;
    const uint64_t tls_off = load_u64((const uint8_t *)(uintptr_t)(g_image_base + MONITOR_TLS_OFFSET_SLOT));
    const uint64_t slot = tcb + tls_off;
    return load_u64((const uint8_t *)(uintptr_t)slot);
}

static inline void havok_monitor_push(uint64_t stream, uint32_t str_offset) {
    if (!stream || !g_image_base) return;
    uint8_t *s = (uint8_t *)(uintptr_t)stream;
    const uint64_t cur = load_u64(s + 0x08);
    const uint64_t end = load_u64(s + 0x18);
    if (cur < end) {
        uint8_t *p = (uint8_t *)(uintptr_t)cur;
        store_u64(p + 0x00, g_image_base + str_offset);
        store_u32(p + 0x08, (uint32_t)bbcpu_tsc());
        store_u64(s + 0x08, cur + 0x10u);
    }
}

#if !BB_HAVOK_NEON
/* Safe dot3 matching vdpps(..., 0x7f) addition order. */
static inline float sse_dot3(float x, float y, float z) {
    return (x * x + y * y) + (z * z + 0.0f);
}
#endif

static inline float sse_safe_rsqrt(float dot) {
    /* For dot <= 0.0f (including -0.0f), vcmple_osps masks the result to +0.0f.
     * For NaN, vcmple_osps is false (unordered) and 1.0f / sqrtf(NaN) propagates NaN. */
    if (dot <= 0.0f) return 0.0f;
    return 1.0f / sqrtf(dot);
}

static inline float sse_maxss(float a, float b) {
    return (a > b) ? a : b;
}

#if !BB_HAVOK_NEON
static inline float sse_minss(float a, float b) {
    return (a < b) ? a : b;
}
#endif

static inline float sse_rcp_nr(float x) {
    const float r0 = 1.0f / x;
    return r0 * (2.0f - (x * r0));
}

#if BB_HAVOK_NEON
static inline float32x4_t load_f32x4(const uint8_t *p) {
    float32x4_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store_f32x4(uint8_t *p, float32x4_t v) { memcpy(p, &v, sizeof(v)); }

static inline float32x4_t neon_dot3_bcast(float32x4_t v) {
    const float32x4_t sq = vmulq_f32(v, v);
    const float sum = (vgetq_lane_f32(sq, 0) + vgetq_lane_f32(sq, 1)) +
                      (vgetq_lane_f32(sq, 2) + 0.0f);
    return vdupq_n_f32(sum);
}

static inline float32x4_t neon_safe_rsqrt_scalar_bcast(float dot) {
    return vdupq_n_f32(sse_safe_rsqrt(dot));
}

static inline float32x4_t neon_cross_yzxw(float32x4_t e1, float32x4_t e2) {
    /* Matches vpshufd 0xc9 = (y, z, x, w) sequence in TtUpdate Sim Normals:
     *   a = e1 * e2.yzxw - e1.yzxw * e2
     *   out = a.yzxw */
    const float32x4_t e1_yzxw = __builtin_shufflevector(e1, e1, 1, 2, 0, 3);
    const float32x4_t e2_yzxw = __builtin_shufflevector(e2, e2, 1, 2, 0, 3);
    const float32x4_t a = vsubq_f32(vmulq_f32(e1, e2_yzxw), vmulq_f32(e1_yzxw, e2));
    return __builtin_shufflevector(a, a, 1, 2, 0, 3);
}
#endif

static void qs_transform_to_matrix_core(const uint8_t *qs, uint8_t *out) {
#if BB_HAVOK_NEON
    const float32x4_t p = load_f32x4(qs + 0x00);
    const float32x4_t q = load_f32x4(qs + 0x10);
    const float32x4_t s = load_f32x4(qs + 0x20);

    const float32x4_t q2 = vaddq_f32(q, q);
    const float32x4_t qa = __builtin_shufflevector(q, q, 1, 0, 0, 1);
    const float32x4_t q2a = __builtin_shufflevector(q2, q2, 1, 1, 2, 2);
    const float32x4_t a = vmulq_f32(qa, q2a); /* (2y^2, 2xy, 2xz, 2yz) */

    const float32x4_t qb = __builtin_shufflevector(q, q, 2, 3, 3, 3);
    const float32x4_t q2b = __builtin_shufflevector(q2, q2, 2, 2, 1, 0);
    const float32x4_t b = vmulq_f32(qb, q2b); /* (2z^2, 2wz, 2wy, 2wx) */

    const float xx2 = vgetq_lane_f32(q, 0) * vgetq_lane_f32(q2, 0);
    const float m22 = (1.0f - xx2) - vgetq_lane_f32(a, 0);

    /* Sign-flip masks match 0x475cfb0=(0,-0,-0,-0) and 0x475cfc0=(-0,0,-0,-0). */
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

    /* 0x44b9d0(rot, diag(sx, sy, sz)) followed by 0x43b7e0 (.w = 0,0,0,1). */
    const float32x4_t c0 = vsetq_lane_f32(0.0f, vmulq_laneq_f32(r0, s, 0), 3);
    const float32x4_t c1 = vsetq_lane_f32(0.0f, vmulq_laneq_f32(r1, s, 1), 3);
    const float32x4_t c2 = vsetq_lane_f32(0.0f, vmulq_laneq_f32(r2, s, 2), 3);
    const float32x4_t c3 = vsetq_lane_f32(1.0f, p, 3);

    store_f32x4(out + 0x00, c0);
    store_f32x4(out + 0x10, c1);
    store_f32x4(out + 0x20, c2);
    store_f32x4(out + 0x30, c3);
#else
    const float px = load_f32(qs + 0x00), py = load_f32(qs + 0x04), pz = load_f32(qs + 0x08);
    const float qx = load_f32(qs + 0x10), qy = load_f32(qs + 0x14), qz = load_f32(qs + 0x18),
                qw = load_f32(qs + 0x1c);
    const float sx = load_f32(qs + 0x20), sy = load_f32(qs + 0x24), sz = load_f32(qs + 0x28);

    const float x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const float yy2 = qy * y2, xy2 = qx * y2, xz2 = qx * z2, yz2 = qy * z2;
    const float zz2 = qz * z2, wz2 = qw * z2, wy2 = qw * y2, wx2 = qw * x2;
    const float xx2 = qx * x2;

    const float m00 = (1.0f + (-zz2)) - yy2;
    const float m01 = wz2 - (-xy2);
    const float m02 = (-wy2) - (-xz2);
    const float m10 = (-wz2) - (-xy2);
    const float m11 = (1.0f + (-zz2)) - xx2;
    const float m12 = wx2 - (-yz2);
    const float m20 = wy2 - (-xz2);
    const float m21 = (-wx2) - (-yz2);
    const float m22 = (1.0f - xx2) - yy2;

    const float m[16] = {
        m00 * sx, m01 * sx, m02 * sx, 0.0f,
        m10 * sy, m11 * sy, m12 * sy, 0.0f,
        m20 * sz, m21 * sz, m22 * sz, 0.0f,
        px,       py,       pz,       1.0f,
    };
    memcpy(out, m, sizeof(m));
#endif
}

static void solve_bend_stiffness_core(int32_t count, uint8_t *positions,
                                      const uint8_t *particle_datas,
                                      const uint8_t *constraints, const float *dt_ptr) {
    if (count <= 0) return;
    const float dt = *dt_ptr;
#if BB_HAVOK_NEON
    const float32x4_t v_two = vdupq_n_f32(2.0f);
    for (int32_t i = 0; i < count; ++i) {
        const uint8_t *c = constraints + (size_t)i * 0x20u;
        const size_t off0 = (size_t)load_u16(c + 0x18) << 4;
        const size_t off1 = (size_t)load_u16(c + 0x1a) << 4;
        const size_t off2 = (size_t)load_u16(c + 0x1c) << 4;
        const size_t off3 = (size_t)load_u16(c + 0x1e) << 4;

        const float32x4_t p0 = load_f32x4(positions + off0);
        const float32x4_t p1 = load_f32x4(positions + off1);
        const float32x4_t p2 = load_f32x4(positions + off2);
        const float32x4_t p3 = load_f32x4(positions + off3);

        const float32x4_t e1 = vsubq_f32(p0, p2);
        const float32x4_t e2 = vsubq_f32(p1, p2);
        const float32x4_t e3 = vsubq_f32(p3, p2);

        /* 0x738555: n1 = e3 x e1; 0x738570: n2 = e2 x e3 (exact lane order). */
        const float32x4_t n1 = neon_cross_yzxw(e3, e1);
        const float32x4_t n2 = neon_cross_yzxw(e2, e3);

        const float32x4_t d1 = neon_dot3_bcast(n1);
        const float32x4_t inv1 = neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(d1, 0));
        const float32x4_t u1 = vmulq_f32(n1, inv1);
        const float32x4_t l1 = vmulq_f32(d1, inv1);

        const float32x4_t d2 = neon_dot3_bcast(n2);
        const float32x4_t inv2 = neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(d2, 0));
        const float32x4_t u2 = vmulq_f32(n2, inv2);
        const float32x4_t l2 = vmulq_f32(d2, inv2);

        const float32x4_t s = vaddq_f32(u1, u2);
        const float32x4_t ds = neon_dot3_bcast(s);
        const float32x4_t invs = neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(ds, 0));
        const float32x4_t u = vmulq_f32(s, invs);

        const float32x4_t de3 = neon_dot3_bcast(e3);
        const float32x4_t rcp0 = vdupq_n_f32(1.0f / vgetq_lane_f32(de3, 0));
        const float32x4_t rcp = vmulq_f32(vsubq_f32(v_two, vmulq_f32(de3, rcp0)), rcp0);
        const float32x4_t q_dir = vmulq_f32(u, vmulq_f32(vmulq_f32(l1, l2), rcp));

        const float32x4_t w0 = vdupq_n_f32(load_f32(c + 0x00));
        const float32x4_t w1 = vdupq_n_f32(load_f32(c + 0x04));
        const float32x4_t w2 = vdupq_n_f32(load_f32(c + 0x08));
        const float32x4_t w3 = vdupq_n_f32(load_f32(c + 0x0c));
        const float32x4_t wq = vdupq_n_f32(load_f32(c + 0x14));
        const float32x4_t k = vdupq_n_f32(load_f32(c + 0x10) * dt);

        float32x4_t err = vaddq_f32(vmulq_f32(w0, p0), vmulq_f32(w1, p1));
        err = vaddq_f32(err, vmulq_f32(w2, p2));
        err = vaddq_f32(err, vmulq_f32(w3, p3));
        err = vaddq_f32(err, vmulq_f32(wq, q_dir));

        const float32x4_t s0 = vmulq_f32(vmulq_f32(k, w0), vdupq_n_f32(load_f32(particle_datas + off0 + 0x04)));
        const float32x4_t s1 = vmulq_f32(vmulq_f32(k, w1), vdupq_n_f32(load_f32(particle_datas + off1 + 0x04)));
        const float32x4_t s2 = vmulq_f32(vmulq_f32(k, w2), vdupq_n_f32(load_f32(particle_datas + off2 + 0x04)));
        const float32x4_t s3 = vmulq_f32(vmulq_f32(k, w3), vdupq_n_f32(load_f32(particle_datas + off3 + 0x04)));

        /* Reload p1/p2/p3 after earlier stores to match duplicate-index semantics. */
        store_f32x4(positions + off0, vaddq_f32(p0, vmulq_f32(s0, err)));
        store_f32x4(positions + off1, vaddq_f32(load_f32x4(positions + off1), vmulq_f32(s1, err)));
        store_f32x4(positions + off2, vaddq_f32(load_f32x4(positions + off2), vmulq_f32(s2, err)));
        store_f32x4(positions + off3, vaddq_f32(load_f32x4(positions + off3), vmulq_f32(s3, err)));
    }
#else
    for (int32_t i = 0; i < count; ++i) {
        const uint8_t *c = constraints + (size_t)i * 0x20u;
        const size_t off0 = (size_t)load_u16(c + 0x18) << 4;
        const size_t off1 = (size_t)load_u16(c + 0x1a) << 4;
        const size_t off2 = (size_t)load_u16(c + 0x1c) << 4;
        const size_t off3 = (size_t)load_u16(c + 0x1e) << 4;

        float p0[4], p1[4], p2[4], p3[4], e1[4], e2[4], e3[4];
        memcpy(p0, positions + off0, sizeof(p0));
        memcpy(p1, positions + off1, sizeof(p1));
        memcpy(p2, positions + off2, sizeof(p2));
        memcpy(p3, positions + off3, sizeof(p3));
        for (int j = 0; j < 4; ++j) {
            e1[j] = p0[j] - p2[j];
            e2[j] = p1[j] - p2[j];
            e3[j] = p3[j] - p2[j];
        }
        const float n1[4] = {
            e3[1] * e1[2] - e3[2] * e1[1],
            e3[2] * e1[0] - e3[0] * e1[2],
            e3[0] * e1[1] - e3[1] * e1[0],
            e3[3] * e1[3] - e3[3] * e1[3],
        };
        const float n2[4] = {
            e2[1] * e3[2] - e2[2] * e3[1],
            e2[2] * e3[0] - e2[0] * e3[2],
            e2[0] * e3[1] - e2[1] * e3[0],
            e2[3] * e3[3] - e2[3] * e3[3],
        };
        const float d1 = sse_dot3(n1[0], n1[1], n1[2]);
        const float inv1 = sse_safe_rsqrt(d1);
        const float l1 = d1 * inv1;
        const float d2 = sse_dot3(n2[0], n2[1], n2[2]);
        const float inv2 = sse_safe_rsqrt(d2);
        const float l2 = d2 * inv2;
        float svec[4];
        for (int j = 0; j < 4; ++j) svec[j] = (n1[j] * inv1) + (n2[j] * inv2);
        const float invs = sse_safe_rsqrt(sse_dot3(svec[0], svec[1], svec[2]));
        const float de3 = sse_dot3(e3[0], e3[1], e3[2]);
        const float rcp0 = 1.0f / de3;
        const float rcp = (2.0f - (de3 * rcp0)) * rcp0;
        const float scale = (l1 * l2) * rcp;

        const float w0 = load_f32(c + 0x00), w1 = load_f32(c + 0x04),
                    w2 = load_f32(c + 0x08), w3 = load_f32(c + 0x0c);
        const float k = load_f32(c + 0x10) * dt;
        const float wq = load_f32(c + 0x14);
        float err[4];
        for (int j = 0; j < 4; ++j) {
            const float q_dir = (svec[j] * invs) * scale;
            err[j] = (((w0 * p0[j] + w1 * p1[j]) + w2 * p2[j]) + w3 * p3[j]) + wq * q_dir;
        }
        const float s0 = (k * w0) * load_f32(particle_datas + off0 + 0x04);
        const float s1 = (k * w1) * load_f32(particle_datas + off1 + 0x04);
        const float s2 = (k * w2) * load_f32(particle_datas + off2 + 0x04);
        const float s3 = (k * w3) * load_f32(particle_datas + off3 + 0x04);
        for (int j = 0; j < 4; ++j) p0[j] = p0[j] + s0 * err[j];
        memcpy(positions + off0, p0, sizeof(p0));
        const size_t offs[3] = {off1, off2, off3};
        const float ws[3] = {s1, s2, s3};
        for (int v = 0; v < 3; ++v) {
            float cur[4];
            memcpy(cur, positions + offs[v], sizeof(cur));
            for (int j = 0; j < 4; ++j) cur[j] = cur[j] + ws[v] * err[j];
            memcpy(positions + offs[v], cur, sizeof(cur));
        }
    }
#endif
}

static void solve_links_core(const uint8_t *constraint_set, const uint8_t *context, float dt,
                             uint64_t fs_base) {
    /* Matches vucomiss xmm0, 0; jna ret (returns for dt <= 0.0f and NaN). */
    if (!(dt > 0.0f)) return;

    const uint64_t sim_data = load_u64(context + 0x10);
    uint8_t *positions = (uint8_t *)(uintptr_t)load_u64(context + 0x18);
    const uint8_t *particle_datas =
        (const uint8_t *)(uintptr_t)load_u64((const uint8_t *)(uintptr_t)(sim_data + 0x38));

    const uint64_t stream = havok_monitor_stream(fs_base);
    havok_monitor_push(stream, STR_SOLVE_LINKS_BEGIN);

    const int32_t num_links = load_i32(constraint_set + 0x28);
    if (num_links > 0) {
        const uint8_t *links = (const uint8_t *)(uintptr_t)load_u64(constraint_set + 0x20);
#if BB_HAVOK_NEON
        const float32x4_t v_dt = vdupq_n_f32(dt);
        for (int32_t i = 0; i < num_links; ++i) {
            const uint8_t *link = links + (size_t)i * 0x0cu;
            const size_t off_a = (size_t)load_u16(link + 0x00) << 4;
            const size_t off_b = (size_t)load_u16(link + 0x02) << 4;
            const float rest_len = load_f32(link + 0x04);
            const float stiffness = load_f32(link + 0x08);

            const float32x4_t pb = load_f32x4(positions + off_b);
            const float32x4_t pa = load_f32x4(positions + off_a);
            const float32x4_t diff = vsubq_f32(pb, pa);
            const float32x4_t v_dot = neon_dot3_bcast(diff);
            const float32x4_t v_inv_len = neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(v_dot, 0));
            const float32x4_t dir = vmulq_f32(diff, v_inv_len);
            const float32x4_t v_len = vmulq_f32(v_dot, v_inv_len);

            const float32x4_t inv_ma = vdupq_n_f32(load_f32(particle_datas + off_a + 0x04));
            const float32x4_t inv_mb = vdupq_n_f32(load_f32(particle_datas + off_b + 0x04));
            const float32x4_t v_rest = vdupq_n_f32(rest_len);
            const float32x4_t v_stiff = vdupq_n_f32(stiffness);

            const float32x4_t err = vsubq_f32(v_len, v_rest);
            const float32x4_t corr = vmulq_f32(v_dt, vmulq_f32(v_stiff, err));
            const float32x4_t delta = vmulq_f32(dir, corr);

            store_f32x4(positions + off_a, vaddq_f32(pa, vmulq_f32(inv_ma, delta)));
            /* Reload pos[b] after writing pos[a] to match self-link (a == b) semantics. */
            const float32x4_t pb2 = load_f32x4(positions + off_b);
            store_f32x4(positions + off_b, vsubq_f32(pb2, vmulq_f32(inv_mb, delta)));
        }
#else
        for (int32_t i = 0; i < num_links; ++i) {
            const uint8_t *link = links + (size_t)i * 0x0cu;
            const size_t off_a = (size_t)load_u16(link + 0x00) << 4;
            const size_t off_b = (size_t)load_u16(link + 0x02) << 4;
            const float rest_len = load_f32(link + 0x04);
            const float stiffness = load_f32(link + 0x08);
            const float inv_ma = load_f32(particle_datas + off_a + 0x04);
            const float inv_mb = load_f32(particle_datas + off_b + 0x04);

            float pa[4], pb[4];
            memcpy(pa, positions + off_a, sizeof(pa));
            memcpy(pb, positions + off_b, sizeof(pb));
            float diff[4];
            for (int k = 0; k < 4; ++k) diff[k] = pb[k] - pa[k];
            const float dot = sse_dot3(diff[0], diff[1], diff[2]);
            const float inv_len = sse_safe_rsqrt(dot);
            const float len = dot * inv_len;
            const float corr = dt * (stiffness * (len - rest_len));
            float delta[4];
            for (int k = 0; k < 4; ++k) {
                delta[k] = (diff[k] * inv_len) * corr;
                pa[k] = pa[k] + inv_ma * delta[k];
            }
            memcpy(positions + off_a, pa, sizeof(pa));
            memcpy(pb, positions + off_b, sizeof(pb));
            for (int k = 0; k < 4; ++k) pb[k] = pb[k] - inv_mb * delta[k];
            memcpy(positions + off_b, pb, sizeof(pb));
        }
#endif
    }

    havok_monitor_push(stream, STR_SOLVE_LINKS_END);
}

static void solve_bend_links_core(const uint8_t *constraint_set, const uint8_t *context, float dt,
                                  uint64_t fs_base) {
    if (!(dt > 0.0f)) return;

    const uint64_t sim_data = load_u64(context + 0x10);
    uint8_t *positions = (uint8_t *)(uintptr_t)load_u64(context + 0x18);
    const uint8_t *particle_datas =
        (const uint8_t *)(uintptr_t)load_u64((const uint8_t *)(uintptr_t)(sim_data + 0x38));

    const uint64_t stream = havok_monitor_stream(fs_base);
    havok_monitor_push(stream, STR_SOLVE_BEND_BEGIN);

    const int32_t num_links = load_i32(constraint_set + 0x28);
    if (num_links > 0) {
        const uint8_t *links = (const uint8_t *)(uintptr_t)load_u64(constraint_set + 0x20);
#if BB_HAVOK_NEON
        const float32x4_t v_dt = vdupq_n_f32(dt);
        for (int32_t i = 0; i < num_links; ++i) {
            const uint8_t *link = links + (size_t)i * 0x14u;
            const size_t off_a = (size_t)load_u16(link + 0x00) << 4;
            const size_t off_b = (size_t)load_u16(link + 0x02) << 4;
            const float bend_min = load_f32(link + 0x04);
            const float stretch_max = load_f32(link + 0x08);
            const float bend_stiff = load_f32(link + 0x0c);
            const float stretch_stiff = load_f32(link + 0x10);

            const float32x4_t pb = load_f32x4(positions + off_b);
            const float32x4_t pa = load_f32x4(positions + off_a);
            const float32x4_t diff = vsubq_f32(pb, pa);
            const float32x4_t v_dot = neon_dot3_bcast(diff);
            const float32x4_t v_inv_len = neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(v_dot, 0));
            const float32x4_t dir = vmulq_f32(diff, v_inv_len);
            const float len = vgetq_lane_f32(v_dot, 0) * vgetq_lane_f32(v_inv_len, 0);

            const float c_bend = sse_maxss(0.0f, bend_min - len);
            const float c_stretch = sse_maxss(0.0f, len - stretch_max);
            const float force = (stretch_stiff * c_stretch) - (bend_stiff * c_bend);
            const float32x4_t scaled = vmulq_f32(v_dt, vdupq_n_f32(force));
            const float32x4_t delta = vmulq_f32(dir, scaled);

            const float32x4_t inv_ma = vdupq_n_f32(load_f32(particle_datas + off_a + 0x04));
            const float32x4_t inv_mb = vdupq_n_f32(load_f32(particle_datas + off_b + 0x04));

            store_f32x4(positions + off_a, vaddq_f32(pa, vmulq_f32(inv_ma, delta)));
            const float32x4_t pb2 = load_f32x4(positions + off_b);
            store_f32x4(positions + off_b, vsubq_f32(pb2, vmulq_f32(inv_mb, delta)));
        }
#else
        for (int32_t i = 0; i < num_links; ++i) {
            const uint8_t *link = links + (size_t)i * 0x14u;
            const size_t off_a = (size_t)load_u16(link + 0x00) << 4;
            const size_t off_b = (size_t)load_u16(link + 0x02) << 4;
            const float bend_min = load_f32(link + 0x04);
            const float stretch_max = load_f32(link + 0x08);
            const float bend_stiff = load_f32(link + 0x0c);
            const float stretch_stiff = load_f32(link + 0x10);
            const float inv_ma = load_f32(particle_datas + off_a + 0x04);
            const float inv_mb = load_f32(particle_datas + off_b + 0x04);

            float pa[4], pb[4];
            memcpy(pa, positions + off_a, sizeof(pa));
            memcpy(pb, positions + off_b, sizeof(pb));
            float diff[4];
            for (int k = 0; k < 4; ++k) diff[k] = pb[k] - pa[k];
            const float dot = sse_dot3(diff[0], diff[1], diff[2]);
            const float inv_len = sse_safe_rsqrt(dot);
            const float len = dot * inv_len;
            const float c_bend = sse_maxss(0.0f, bend_min - len);
            const float c_stretch = sse_maxss(0.0f, len - stretch_max);
            const float scaled = dt * ((stretch_stiff * c_stretch) - (bend_stiff * c_bend));
            float delta[4];
            for (int k = 0; k < 4; ++k) {
                delta[k] = (diff[k] * inv_len) * scaled;
                pa[k] = pa[k] + inv_ma * delta[k];
            }
            memcpy(positions + off_a, pa, sizeof(pa));
            memcpy(pb, positions + off_b, sizeof(pb));
            for (int k = 0; k < 4; ++k) pb[k] = pb[k] - inv_mb * delta[k];
            memcpy(positions + off_b, pb, sizeof(pb));
        }
#endif
    }

    havok_monitor_push(stream, STR_SOLVE_BEND_END);
}

static void update_sim_normals_core(const uint8_t *context, uint64_t fs_base) {
    const uint64_t stream = havok_monitor_stream(fs_base);
    havok_monitor_push(stream, STR_UPDATE_NORMALS_BEGIN);

    const uint8_t *sim_data = (const uint8_t *)(uintptr_t)load_u64(context + 0x10);
    const uint8_t *positions = (const uint8_t *)(uintptr_t)load_u64(context + 0x18);
    uint8_t *normals = (uint8_t *)(uintptr_t)load_u64(context + 0x38);

    const int32_t num_particles = load_i32(sim_data + 0x40);
    const int32_t num_tri_indices = load_i32(sim_data + 0x60);
    const int32_t num_tris = num_tri_indices / 3;
    const uint8_t *tri_indices = (const uint8_t *)(uintptr_t)load_u64(sim_data + 0x58);
    const uint8_t *flip_bits = (const uint8_t *)(uintptr_t)load_u64(sim_data + 0x68);

    if (num_particles > 0) {
        memset(normals, 0, (size_t)num_particles * 16u);
    }

#if BB_HAVOK_NEON
    for (int32_t t = 0; t < num_tris; ++t) {
        const uint8_t *tri = tri_indices + (size_t)t * 6u;
        const size_t off0 = (size_t)load_u16(tri + 0) << 4;
        const size_t off1 = (size_t)load_u16(tri + 2) << 4;
        const size_t off2 = (size_t)load_u16(tri + 4) << 4;

        const float32x4_t p0 = load_f32x4(positions + off0);
        const float32x4_t p1 = load_f32x4(positions + off1);
        const float32x4_t p2 = load_f32x4(positions + off2);
        const float32x4_t e1 = vsubq_f32(p1, p0);
        const float32x4_t e2 = vsubq_f32(p2, p0);
        const float32x4_t cross = neon_cross_yzxw(e1, e2);

        const uint32_t flip = ((uint32_t)flip_bits[(size_t)t >> 3] >> (7u - ((uint32_t)t & 7u))) & 1u;
        /* Exact binary constant (0x47b3120): 1.0f - (float)flip * 4.0f (gives +1.0f or -3.0f). */
        const float sign = 1.0f - ((float)flip * 4.0f);
        const float32x4_t wn = vmulq_f32(cross, vdupq_n_f32(sign));

        store_f32x4(normals + off0, vaddq_f32(wn, load_f32x4(normals + off0)));
        store_f32x4(normals + off1, vaddq_f32(wn, load_f32x4(normals + off1)));
        store_f32x4(normals + off2, vaddq_f32(wn, load_f32x4(normals + off2)));
    }

    for (int32_t i = 0; i < num_particles; ++i) {
        uint8_t *np = normals + (size_t)i * 16u;
        const float32x4_t n = load_f32x4(np);
        const float32x4_t v_dot = neon_dot3_bcast(n);
        const float32x4_t v_inv_len = neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(v_dot, 0));
        store_f32x4(np, vmulq_f32(n, v_inv_len));
    }
#else
    for (int32_t t = 0; t < num_tris; ++t) {
        const uint8_t *tri = tri_indices + (size_t)t * 6u;
        const size_t off0 = (size_t)load_u16(tri + 0) << 4;
        const size_t off1 = (size_t)load_u16(tri + 2) << 4;
        const size_t off2 = (size_t)load_u16(tri + 4) << 4;

        float p0[4], p1[4], p2[4], e1[4], e2[4], wn[4];
        memcpy(p0, positions + off0, sizeof(p0));
        memcpy(p1, positions + off1, sizeof(p1));
        memcpy(p2, positions + off2, sizeof(p2));
        for (int k = 0; k < 4; ++k) {
            e1[k] = p1[k] - p0[k];
            e2[k] = p2[k] - p0[k];
        }
        const float a0 = e1[0] * e2[1] - e1[1] * e2[0];
        const float a1 = e1[1] * e2[2] - e1[2] * e2[1];
        const float a2 = e1[2] * e2[0] - e1[0] * e2[2];
        const float a3 = e1[3] * e2[3] - e1[3] * e2[3];
        const uint32_t flip = ((uint32_t)flip_bits[(size_t)t >> 3] >> (7u - ((uint32_t)t & 7u))) & 1u;
        const float sign = 1.0f - ((float)flip * 4.0f);
        wn[0] = a1 * sign;
        wn[1] = a2 * sign;
        wn[2] = a0 * sign;
        wn[3] = a3 * sign;

        const size_t offs[3] = {off0, off1, off2};
        for (int v = 0; v < 3; ++v) {
            float cur[4];
            memcpy(cur, normals + offs[v], sizeof(cur));
            for (int k = 0; k < 4; ++k) cur[k] = wn[k] + cur[k];
            memcpy(normals + offs[v], cur, sizeof(cur));
        }
    }

    for (int32_t i = 0; i < num_particles; ++i) {
        uint8_t *np = normals + (size_t)i * 16u;
        float n[4];
        memcpy(n, np, sizeof(n));
        const float inv_len = sse_safe_rsqrt(sse_dot3(n[0], n[1], n[2]));
        for (int k = 0; k < 4; ++k) n[k] = n[k] * inv_len;
        memcpy(np, n, sizeof(n));
    }
#endif

    havok_monitor_push(stream, STR_UPDATE_NORMALS_END);
}

static void quat_unpack40_core(const uint8_t *packed, uint8_t *out) {
    /* Exact eboot constants:
     *   0x47a9ec0 = -2047.0f (0xc4ffe000)
     *   0x47a9ed0 =  0x1.6a372ep-12f (0x39b51b97 = 0.0003454356628935784f)
     *   0x47a9ee0 =  0x40 (sign bit of missing component at bit 38)
     *   0x3000000000 (index of missing component at bits 36..37)
     * Lane 3 before scatter is (2047 + (-2047.0f)) * scale = 0.0f. */
    const uint64_t raw = (uint64_t)packed[0] | ((uint64_t)packed[1] << 8) |
                         ((uint64_t)packed[2] << 16) | ((uint64_t)packed[3] << 24) |
                         ((uint64_t)packed[4] << 32);
    const uint32_t u0 = (uint32_t)(raw & 0xfffu);
    const uint32_t u1 = (uint32_t)((raw >> 12) & 0xfffu);
    const uint32_t u2 = (uint32_t)((raw >> 24) & 0xfffu);
    const float bias = -2047.0f;
    const float scale = 0x1.6a372ep-12f;

#if BB_HAVOK_NEON
    const int32x4_t vi = {(int32_t)u0, (int32_t)u1, (int32_t)u2, 0x7ff};
    const float32x4_t v = vmulq_f32(vaddq_f32(vcvtq_f32_s32(vi), vdupq_n_f32(bias)),
                                    vdupq_n_f32(scale));
    const float32x4_t sq = vmulq_f32(v, v);
    /* Matches vdpps xmm4, xmm0, xmm0, 0xff exact addition order. */
    const float dot = (vgetq_lane_f32(sq, 0) + vgetq_lane_f32(sq, 1)) +
                      (vgetq_lane_f32(sq, 2) + vgetq_lane_f32(sq, 3));
    const float rem = 1.0f - dot;
    float miss = (rem <= 0.0f) ? 0.0f : (rem * sse_safe_rsqrt(rem));
    if ((raw & (1ull << 38)) != 0ull) {
        uint32_t mu = 0;
        memcpy(&mu, &miss, sizeof(mu));
        mu ^= 0x80000000u;
        memcpy(&miss, &mu, sizeof(mu));
    }
    const float f0 = vgetq_lane_f32(v, 0);
    const float f1 = vgetq_lane_f32(v, 1);
    const float f2 = vgetq_lane_f32(v, 2);
    float32x4_t res;
    switch ((uint32_t)((raw >> 32) & 0x30u)) {
    case 0x00u: res = (float32x4_t){miss, f0, f1, f2}; break;
    case 0x10u: res = (float32x4_t){f0, miss, f1, f2}; break;
    case 0x20u: res = (float32x4_t){f0, f1, miss, f2}; break;
    case 0x30u: res = (float32x4_t){f0, f1, f2, miss}; break;
    default:    res = v; break;
    }
    store_f32x4(out, res);
#else
    const float f0 = ((float)(int32_t)u0 + bias) * scale;
    const float f1 = ((float)(int32_t)u1 + bias) * scale;
    const float f2 = ((float)(int32_t)u2 + bias) * scale;
    const float f3 = ((float)0x7ff + bias) * scale;
    const float dot = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
    const float rem = 1.0f - dot;
    float miss = (rem <= 0.0f) ? 0.0f : (rem * sse_safe_rsqrt(rem));
    if ((raw & (1ull << 38)) != 0ull) {
        uint32_t mu = 0;
        memcpy(&mu, &miss, sizeof(mu));
        mu ^= 0x80000000u;
        memcpy(&miss, &mu, sizeof(mu));
    }
    float res[4];
    switch ((uint32_t)((raw >> 32) & 0x30u)) {
    case 0x00u: res[0] = miss; res[1] = f0;   res[2] = f1;   res[3] = f2;   break;
    case 0x10u: res[0] = f0;   res[1] = miss; res[2] = f1;   res[3] = f2;   break;
    case 0x20u: res[0] = f0;   res[1] = f1;   res[2] = miss; res[3] = f2;   break;
    case 0x30u: res[0] = f0;   res[1] = f1;   res[2] = f2;   res[3] = miss; break;
    default:    res[0] = f0;   res[1] = f1;   res[2] = f2;   res[3] = f3;   break;
    }
    memcpy(out, res, sizeof(res));
#endif
}

static uint32_t hk_spline_find_span(uint32_t num_ctrl, uint32_t degree, uint8_t knot_u,
                                    const uint8_t *knots_raw) {
    if (knots_raw[num_ctrl + 1u] <= knot_u) return num_ctrl;
    if (knots_raw[0] >= knot_u) return degree;
    int32_t lo = (int32_t)degree;
    int32_t hi = (int32_t)(num_ctrl + 1u);
    int32_t mid = (lo + hi) / 2;
    while (knots_raw[mid] > knot_u || knots_raw[mid + 1] <= knot_u) {
        if (knots_raw[mid] > knot_u) {
            hi = mid;
        } else {
            lo = mid;
        }
        mid = (lo + hi) / 2;
    }
    return (uint32_t)mid;
}

static void hk_bspline_eval(uint32_t degree, const float knots[6], float t,
                            const uint8_t cp[4][16], uint8_t *out) {
    if (degree < 1u || degree > 3u) {
        memset(out, 0, 16);
        return;
    }
#if BB_HAVOK_NEON
    if (degree == 3u) {
        const float l1 = t - knots[2];
        const float r1 = knots[3] - t;
        const float q1 = sse_rcp_nr(r1 + l1);
        const float b0 = r1 * q1;
        const float b1 = l1 * q1;

        const float l2 = t - knots[1];
        const float r2 = knots[4] - t;
        const float s2a = b0 * sse_rcp_nr(r1 + l2);
        const float c0 = r1 * s2a;
        const float s2b = b1 * sse_rcp_nr(r2 + l1);
        const float c1 = (l2 * s2a) + (r2 * s2b);
        const float c2 = l1 * s2b;

        const float l3 = t - knots[0];
        const float r3 = knots[5] - t;
        const float s3a = c0 * sse_rcp_nr(r1 + l3);
        const float w0 = r1 * s3a;
        const float s3b = c1 * sse_rcp_nr(r2 + l2);
        const float w1 = (l3 * s3a) + (r2 * s3b);
        const float s3c = c2 * sse_rcp_nr(r3 + l1);
        const float w2 = (r3 * s3c) + (l2 * s3b);
        const float w3 = l1 * s3c;

        const float32x4_t p0 = vmulq_f32(vdupq_n_f32(w0), load_f32x4(cp[0]));
        const float32x4_t p1 = vmulq_f32(vdupq_n_f32(w1), load_f32x4(cp[1]));
        const float32x4_t p2 = vmulq_f32(vdupq_n_f32(w2), load_f32x4(cp[2]));
        const float32x4_t p3 = vmulq_f32(vdupq_n_f32(w3), load_f32x4(cp[3]));
        store_f32x4(out, vaddq_f32(p3, vaddq_f32(p2, vaddq_f32(p0, p1))));
    } else if (degree == 2u) {
        const float l1 = t - knots[1];
        const float r1 = knots[2] - t;
        const float q1 = sse_rcp_nr(r1 + l1);
        const float b0 = r1 * q1;
        const float b1 = l1 * q1;

        const float l2 = t - knots[0];
        const float r2 = knots[3] - t;
        const float s2a = b0 * sse_rcp_nr(r1 + l2);
        const float w0 = r1 * s2a;
        const float s2b = b1 * sse_rcp_nr(r2 + l1);
        const float w1 = (l2 * s2a) + (r2 * s2b);
        const float w2 = l1 * s2b;

        const float32x4_t p0 = vmulq_f32(vdupq_n_f32(w0), load_f32x4(cp[0]));
        const float32x4_t p1 = vmulq_f32(vdupq_n_f32(w1), load_f32x4(cp[1]));
        const float32x4_t p2 = vmulq_f32(vdupq_n_f32(w2), load_f32x4(cp[2]));
        store_f32x4(out, vaddq_f32(p2, vaddq_f32(p0, p1)));
    } else if (degree == 1u) {
        const float l1 = t - knots[0];
        const float r1 = knots[1] - t;
        const float w = l1 * sse_rcp_nr(r1 + l1);
        const float32x4_t p0 = load_f32x4(cp[0]);
        const float32x4_t p1 = load_f32x4(cp[1]);
        store_f32x4(out, vaddq_f32(p0, vmulq_f32(vsubq_f32(p1, p0), vdupq_n_f32(w))));
    }
#else
    float p[4][4];
    memcpy(p, cp, sizeof(p));
    float res[4];
    if (degree == 3u) {
        const float l1 = t - knots[2];
        const float r1 = knots[3] - t;
        const float q1 = sse_rcp_nr(r1 + l1);
        const float b0 = r1 * q1;
        const float b1 = l1 * q1;

        const float l2 = t - knots[1];
        const float r2 = knots[4] - t;
        const float s2a = b0 * sse_rcp_nr(r1 + l2);
        const float c0 = r1 * s2a;
        const float s2b = b1 * sse_rcp_nr(r2 + l1);
        const float c1 = (l2 * s2a) + (r2 * s2b);
        const float c2 = l1 * s2b;

        const float l3 = t - knots[0];
        const float r3 = knots[5] - t;
        const float s3a = c0 * sse_rcp_nr(r1 + l3);
        const float w0 = r1 * s3a;
        const float s3b = c1 * sse_rcp_nr(r2 + l2);
        const float w1 = (l3 * s3a) + (r2 * s3b);
        const float s3c = c2 * sse_rcp_nr(r3 + l1);
        const float w2 = (r3 * s3c) + (l2 * s3b);
        const float w3 = l1 * s3c;

        for (int k = 0; k < 4; ++k) {
            res[k] = ((w3 * p[3][k]) + ((w2 * p[2][k]) + ((w0 * p[0][k]) + (w1 * p[1][k]))));
        }
        memcpy(out, res, sizeof(res));
    } else if (degree == 2u) {
        const float l1 = t - knots[1];
        const float r1 = knots[2] - t;
        const float q1 = sse_rcp_nr(r1 + l1);
        const float b0 = r1 * q1;
        const float b1 = l1 * q1;

        const float l2 = t - knots[0];
        const float r2 = knots[3] - t;
        const float s2a = b0 * sse_rcp_nr(r1 + l2);
        const float w0 = r1 * s2a;
        const float s2b = b1 * sse_rcp_nr(r2 + l1);
        const float w1 = (l2 * s2a) + (r2 * s2b);
        const float w2 = l1 * s2b;

        for (int k = 0; k < 4; ++k) {
            res[k] = (w2 * p[2][k]) + ((w0 * p[0][k]) + (w1 * p[1][k]));
        }
        memcpy(out, res, sizeof(res));
    } else if (degree == 1u) {
        const float l1 = t - knots[0];
        const float r1 = knots[1] - t;
        const float w = l1 * sse_rcp_nr(r1 + l1);
        for (int k = 0; k < 4; ++k) {
            res[k] = p[0][k] + ((p[1][k] - p[0][k]) * w);
        }
        memcpy(out, res, sizeof(res));
    }
#endif
}

static void spline_sample_vec_core(uint8_t **cursor_ptr, uint8_t knot_u, uint8_t flags,
                                   const uint8_t *default_vec, uint8_t *out_vec,
                                   float inv_quant, float t) {
    static const uint32_t POPCOUNT3[8] = {0u, 1u, 1u, 2u, 1u, 2u, 2u, 3u};
    const uint8_t *p = *cursor_ptr;
    uint32_t num_ctrl = 0u;
    uint32_t degree = 0u;
    uint32_t span = 0u;
    float knots[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((flags & 0xf0u) != 0u) {
        const uint8_t *base = p;
        num_ctrl = load_u16(base);
        degree = base[2];
        const uint8_t *knots_raw = base + 3;
        span = hk_spline_find_span(num_ctrl, degree, knot_u, knots_raw);
        if (degree >= 1u && degree <= 3u) {
            const int32_t kbase = (int32_t)span + 1 - (int32_t)degree;
            for (uint32_t i = 0; i < 2u * degree; ++i) {
                knots[i] = (float)knots_raw[kbase + (int32_t)i] * inv_quant;
            }
        }
        p = base + (int32_t)(num_ctrl + degree + 5u);
    }

    p = (const uint8_t *)(((uintptr_t)p + 3u) & ~(uintptr_t)3u);

    float static_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float min_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float max_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (flags & 0x01u) {
        static_val[0] = load_f32(p);
        p += 4;
    } else if (flags & 0x10u) {
        min_val[0] = load_f32(p);
        max_val[0] = load_f32(p + 4);
        p += 8;
    }
    if (flags & 0x02u) {
        static_val[1] = load_f32(p);
        p += 4;
    } else if (flags & 0x20u) {
        min_val[1] = load_f32(p);
        max_val[1] = load_f32(p + 4);
        p += 8;
    }
    if (flags & 0x04u) {
        static_val[2] = load_f32(p);
        p += 4;
    } else if (flags & 0x40u) {
        min_val[2] = load_f32(p);
        max_val[2] = load_f32(p + 4);
        p += 8;
    }

    const uint32_t static_mask = (uint32_t)flags & 0x0fu;
    const uint32_t default_mask = (~(uint32_t)flags) & ((~(uint32_t)flags) >> 4) & 0x0fu;
    float def_val[4];
    memcpy(def_val, default_vec, sizeof(def_val));

    if ((flags & 0xf0u) == 0u) {
        *cursor_ptr = (uint8_t *)p;
        float res[4];
        memcpy(res, out_vec, sizeof(res));
        for (int k = 0; k < 4; ++k) {
            if (static_mask & (1u << k)) res[k] = static_val[k];
            if (default_mask & (1u << k)) res[k] = def_val[k];
        }
        memcpy(out_vec, res, sizeof(res));
        return;
    }

    p = (const uint8_t *)(((uintptr_t)p + 1u) & ~(uintptr_t)1u);
    const uint32_t stride_u16 = POPCOUNT3[((uint32_t)flags >> 4) & 7u];
    const uint8_t *ctrl_ptr =
        p + (ptrdiff_t)((int32_t)(span - degree) * (int32_t)stride_u16) * 2;
    *cursor_ptr = (uint8_t *)(p + (ptrdiff_t)(int32_t)((num_ctrl * 2u + 2u) * stride_u16));

    /* Exact eboot constant (0x47a8810): 0x37800080 = 1.0f / 65535.0f. */
    const float inv_u16 = 0x1.0001p-16f;
    uint16_t raw_u16[4] = {0u, 0u, 0u, 0u};
    float range[4];
    for (int k = 0; k < 4; ++k) range[k] = max_val[k] - min_val[k];

    _Alignas(16) uint8_t cp[4][16];
    memset(cp, 0, sizeof(cp));
    if (degree <= 3u) {
        for (uint32_t i = 0; i <= degree; ++i) {
            if (flags & 0x10u) {
                raw_u16[0] = load_u16(ctrl_ptr);
                ctrl_ptr += 2;
            }
            if (flags & 0x20u) {
                raw_u16[1] = load_u16(ctrl_ptr);
                ctrl_ptr += 2;
            }
            if (flags & 0x40u) {
                raw_u16[2] = load_u16(ctrl_ptr);
                ctrl_ptr += 2;
            }
            float v[4];
            for (int k = 0; k < 4; ++k) {
                v[k] = min_val[k] + (range[k] * ((float)raw_u16[k] * inv_u16));
                if (static_mask & (1u << k)) v[k] = static_val[k];
                if (default_mask & (1u << k)) v[k] = def_val[k];
            }
            memcpy(cp[i], v, sizeof(v));
        }
    }

    hk_bspline_eval(degree, knots, t, cp, out_vec);
}

static void spline_sample_rot_core(uint8_t **cursor_ptr, uint8_t knot_u, uint8_t flags,
                                   uint8_t *out_quat, float inv_quant, float t) {
    if ((flags & 0xf0u) == 0u) {
        if ((flags & 0x0fu) == 0u) {
            static const float identity[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            memcpy(out_quat, identity, sizeof(identity));
        } else {
            quat_unpack40_core(*cursor_ptr, out_quat);
            *cursor_ptr += 5;
        }
        return;
    }

    const uint8_t *base = *cursor_ptr;
    const uint32_t num_ctrl = load_u16(base);
    const uint32_t degree = base[2];
    const uint8_t *knots_raw = base + 3;
    const uint32_t span = hk_spline_find_span(num_ctrl, degree, knot_u, knots_raw);

    float knots[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (degree >= 1u && degree <= 3u) {
        const int32_t kbase = (int32_t)span + 1 - (int32_t)degree;
        for (uint32_t i = 0; i < 2u * degree; ++i) {
            knots[i] = (float)knots_raw[kbase + (int32_t)i] * inv_quant;
        }
    }

    const uint8_t *ctrl_base = base + (int32_t)(num_ctrl + degree + 5u);
    _Alignas(16) uint8_t cp[4][16];
    memset(cp, 0, sizeof(cp));
    if (degree <= 3u) {
        const int32_t first_ctrl = (int32_t)span - (int32_t)degree;
        for (uint32_t i = 0; i <= degree; ++i) {
            quat_unpack40_core(ctrl_base + (ptrdiff_t)(first_ctrl + (int32_t)i) * 5, cp[i]);
        }
    }
    *cursor_ptr = (uint8_t *)(ctrl_base + (int32_t)(num_ctrl * 5u + 5u));

    hk_bspline_eval(degree, knots, t, cp, out_quat);
}

static void build_tri_xform_core(const uint8_t *deform_data, const uint8_t *sim_mesh,
                                 const uint8_t *out_arr, int mode, uint64_t fs_base) {
    const uint64_t stream = havok_monitor_stream(fs_base);
    havok_monitor_push(stream, STR_BUILD_TRI_XFORM_BEGIN);

    const uint32_t num_sel = load_u32(deform_data + 0x28);
    const uint8_t *positions = (const uint8_t *)(uintptr_t)load_u64(sim_mesh + 0x10);
    const uint8_t *tris = (const uint8_t *)(uintptr_t)load_u64(sim_mesh + 0x28);
    const uint8_t *sel = num_sel ? (const uint8_t *)(uintptr_t)load_u64(deform_data + 0x20) : NULL;
    const uint32_t count = num_sel ? num_sel : load_u32(sim_mesh + 0x30);
    uint8_t *out_frames = (uint8_t *)(uintptr_t)load_u64(out_arr);

    /* Exact eboot constant (0x2bd5250 + 0x130): 0x3eaaaaab = 0.3333333432674408f. */
    const float one_third = 0x1.555556p-2f;

#if BB_HAVOK_NEON
    const float32x4_t v_third = vdupq_n_f32(one_third);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t tri_idx = sel ? (uint32_t)load_u16(sel + (size_t)i * 2u) : i;
        const uint8_t *tri = tris + (size_t)tri_idx * 6u;
        const float32x4_t v0 = load_f32x4(positions + ((size_t)load_u16(tri + 0) << 4));
        const float32x4_t v1 = load_f32x4(positions + ((size_t)load_u16(tri + 2) << 4));
        const float32x4_t v2 = load_f32x4(positions + ((size_t)load_u16(tri + 4) << 4));

        const float32x4_t center = vmulq_f32(vaddq_f32(vaddq_f32(v0, v1), v2), v_third);
        const float32x4_t e0 = vsubq_f32(v0, center);
        const float32x4_t e1 = vsubq_f32(v1, center);
        float32x4_t n = neon_cross_yzxw(e0, e1);

        if (mode == 0) {
            const float32x4_t d = neon_dot3_bcast(n);
            n = vmulq_f32(n, neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(d, 0)));
        } else if (mode == 2) {
            const float32x4_t d = neon_dot3_bcast(n);
            n = vmulq_f32(vdupq_n_f32(1.0f / vgetq_lane_f32(d, 0)), n);
        }

        uint8_t *dst = out_frames + (size_t)i * 64u;
        store_f32x4(dst + 0x00, vsetq_lane_f32(0.0f, e0, 3));
        store_f32x4(dst + 0x10, vsetq_lane_f32(0.0f, e1, 3));
        store_f32x4(dst + 0x20, vsetq_lane_f32(0.0f, n, 3));
        store_f32x4(dst + 0x30, vsetq_lane_f32(1.0f, center, 3));
    }
#else
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t tri_idx = sel ? (uint32_t)load_u16(sel + (size_t)i * 2u) : i;
        const uint8_t *tri = tris + (size_t)tri_idx * 6u;
        float v0[4], v1[4], v2[4], center[4], e0[4], e1[4], n[4];
        memcpy(v0, positions + ((size_t)load_u16(tri + 0) << 4), sizeof(v0));
        memcpy(v1, positions + ((size_t)load_u16(tri + 2) << 4), sizeof(v1));
        memcpy(v2, positions + ((size_t)load_u16(tri + 4) << 4), sizeof(v2));
        for (int k = 0; k < 4; ++k) {
            center[k] = ((v0[k] + v1[k]) + v2[k]) * one_third;
            e0[k] = v0[k] - center[k];
            e1[k] = v1[k] - center[k];
        }
        n[0] = e0[1] * e1[2] - e0[2] * e1[1];
        n[1] = e0[2] * e1[0] - e0[0] * e1[2];
        n[2] = e0[0] * e1[1] - e0[1] * e1[0];
        n[3] = e0[3] * e1[3] - e0[3] * e1[3];

        if (mode == 0) {
            const float inv = sse_safe_rsqrt(sse_dot3(n[0], n[1], n[2]));
            for (int k = 0; k < 4; ++k) n[k] = n[k] * inv;
        } else if (mode == 2) {
            const float inv = 1.0f / sse_dot3(n[0], n[1], n[2]);
            for (int k = 0; k < 4; ++k) n[k] = inv * n[k];
        }

        uint8_t *dst = out_frames + (size_t)i * 64u;
        e0[3] = 0.0f;
        e1[3] = 0.0f;
        n[3] = 0.0f;
        center[3] = 1.0f;
        memcpy(dst + 0x00, e0, sizeof(e0));
        memcpy(dst + 0x10, e1, sizeof(e1));
        memcpy(dst + 0x20, n, sizeof(n));
        memcpy(dst + 0x30, center, sizeof(center));
    }
#endif

    havok_monitor_push(stream, STR_MESH_DEFORM_END);
}

static void mesh_deform_core(const uint8_t *deform_data, const uint8_t *sim_mesh,
                             const uint8_t *out_bufs, uint64_t fs_base) {
    const uint64_t stream = havok_monitor_stream(fs_base);
    havok_monitor_push(stream, STR_MESH_DEFORM_BEGIN);

    const uint32_t num_tris = load_u32(sim_mesh + 0x30);
    if (num_tris == 0u) {
        havok_monitor_push(stream, STR_MESH_DEFORM_END);
        return;
    }

    const uint32_t num_sel = load_u32(deform_data + 0x28);
    const uint32_t count = num_sel ? num_sel : num_tris;
    const uint16_t first_vert = load_u16(deform_data + 0x58);
    const uint16_t last_vert = load_u16(deform_data + 0x5a);
    const int32_t num_verts = (int32_t)last_vert - (int32_t)first_vert + 1;
    const int mode = (int)load_u32(deform_data + 0x5c);

    enum { STACK_FRAME_CAP = 256u };
    uint8_t stack_buf[STACK_FRAME_CAP * 64u + 15u];
    uint8_t *heap_raw = NULL;
    uint8_t *frames = NULL;
    if (count <= STACK_FRAME_CAP) {
        frames = (uint8_t *)(((uintptr_t)stack_buf + 15u) & ~(uintptr_t)15u);
    } else {
        if ((size_t)count > (SIZE_MAX - 15u) / 64u) {
            havok_monitor_push(stream, STR_MESH_DEFORM_END);
            return;
        }
        const size_t bytes = (size_t)count * 64u;
        heap_raw = (uint8_t *)malloc(bytes + 15u);
        if (!heap_raw) {
            havok_monitor_push(stream, STR_MESH_DEFORM_END);
            return;
        }
        frames = (uint8_t *)(((uintptr_t)heap_raw + 15u) & ~(uintptr_t)15u);
    }

    const uint64_t frames_ptr = (uint64_t)(uintptr_t)frames;
    build_tri_xform_core(deform_data, sim_mesh, (const uint8_t *)&frames_ptr, mode, fs_base);

    const uint8_t *transforms = (const uint8_t *)(uintptr_t)load_u64(deform_data + 0x30);
    const uint8_t *start_indices = (const uint8_t *)(uintptr_t)load_u64(deform_data + 0x40);
    const uint32_t pos_stride = (uint32_t)out_bufs[0x1c];
    const uint32_t nrm_stride = (uint32_t)out_bufs[0x44];
    uint8_t *pos_out = (uint8_t *)(uintptr_t)load_u64(out_bufs + 0x10) +
                       (size_t)pos_stride * (size_t)first_vert;
    uint8_t *nrm_out = (uint8_t *)(uintptr_t)load_u64(out_bufs + 0x38) +
                       (size_t)nrm_stride * (size_t)first_vert;
    const uint32_t pos_aligned = load_u32(out_bufs + 0x20) & 1u;
    const uint32_t nrm_aligned = (uint32_t)out_bufs[0x48] & 1u;
    const uint8_t has_normals = deform_data[0x60];

#if BB_HAVOK_NEON
    const float32x4_t a0 = load_f32x4(sim_mesh + 0x80);
    const float32x4_t a1 = load_f32x4(sim_mesh + 0x90);
    const float32x4_t a2 = load_f32x4(sim_mesh + 0xa0);
    const float32x4_t a3 = load_f32x4(sim_mesh + 0xb0);
    const float32x4_t b0 = load_f32x4(out_bufs + 0xc0);
    const float32x4_t b1 = load_f32x4(out_bufs + 0xd0);
    const float32x4_t b2 = load_f32x4(out_bufs + 0xe0);
    const float32x4_t b3 = load_f32x4(out_bufs + 0xf0);

    const float32x4_t m0 = vaddq_f32(
        vaddq_f32(vmulq_laneq_f32(b0, a0, 0), vmulq_laneq_f32(b1, a0, 1)),
        vmulq_laneq_f32(b2, a0, 2));
    const float32x4_t m1 = vaddq_f32(
        vmulq_laneq_f32(b2, a1, 2),
        vaddq_f32(vmulq_laneq_f32(b0, a1, 0), vmulq_laneq_f32(b1, a1, 1)));
    const float32x4_t m2 = vaddq_f32(
        vmulq_laneq_f32(b2, a2, 2),
        vaddq_f32(vmulq_laneq_f32(b0, a2, 0), vmulq_laneq_f32(b1, a2, 1)));
    const float32x4_t m3 = vaddq_f32(
        vmulq_laneq_f32(b2, a3, 2),
        vaddq_f32(vmulq_laneq_f32(b1, a3, 1), vaddq_f32(vmulq_laneq_f32(b0, a3, 0), b3)));

    for (uint32_t i = 0; i < count; ++i) {
        uint8_t *fp = frames + (size_t)i * 64u;
        const float32x4_t c0 = load_f32x4(fp + 0x00);
        const float32x4_t c1 = load_f32x4(fp + 0x10);
        const float32x4_t c2 = load_f32x4(fp + 0x20);
        const float32x4_t c3 = load_f32x4(fp + 0x30);

        const float32x4_t r0 = vaddq_f32(
            vmulq_laneq_f32(m2, c0, 2),
            vaddq_f32(vmulq_laneq_f32(m0, c0, 0), vmulq_laneq_f32(m1, c0, 1)));
        const float32x4_t r1 = vaddq_f32(
            vmulq_laneq_f32(m2, c1, 2),
            vaddq_f32(vmulq_laneq_f32(m0, c1, 0), vmulq_laneq_f32(m1, c1, 1)));
        const float32x4_t r2 = vaddq_f32(
            vmulq_laneq_f32(m2, c2, 2),
            vaddq_f32(vmulq_laneq_f32(m0, c2, 0), vmulq_laneq_f32(m1, c2, 1)));
        const float32x4_t r3 = vaddq_f32(
            vmulq_laneq_f32(m2, c3, 2),
            vaddq_f32(vmulq_laneq_f32(m1, c3, 1), vaddq_f32(m3, vmulq_laneq_f32(m0, c3, 0))));

        store_f32x4(fp + 0x00, r0);
        store_f32x4(fp + 0x10, r1);
        store_f32x4(fp + 0x20, r2);
        store_f32x4(fp + 0x30, r3);
    }

    if (num_verts > 0) {
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        if (has_normals) {
            const int aligned_both = (pos_aligned && nrm_aligned);
            for (int32_t v = 0; v < num_verts; ++v) {
                const uint16_t s0 = load_u16(start_indices + (size_t)v * 2u);
                const uint16_t s1 = load_u16(start_indices + (size_t)v * 2u + 2u);
                if ((int32_t)s1 - (int32_t)s0 > 0) {
                    float32x4_t acc_p = v_zero;
                    float32x4_t acc_n = v_zero;
                    const uint8_t *rec = transforms + (size_t)s0 * 0x30u;
                    for (uint32_t k = s0; k < s1; ++k, rec += 0x30u) {
                        const uint8_t *fp = frames + ((size_t)load_u16(rec + 0x20) << 6);
                        const float32x4_t lp = load_f32x4(rec + 0x00);
                        const float32x4_t ln = load_f32x4(rec + 0x10);
                        const float32x4_t tc0 = load_f32x4(fp + 0x00);
                        const float32x4_t tc1 = load_f32x4(fp + 0x10);
                        const float32x4_t tc2 = load_f32x4(fp + 0x20);
                        const float32x4_t tc3 = load_f32x4(fp + 0x30);
                        const float32x4_t w = vdupq_n_f32(load_f32(rec + 0x24));

                        const float32x4_t tp = vaddq_f32(
                            vaddq_f32(vaddq_f32(vmulq_laneq_f32(tc0, lp, 0), tc3),
                                      vmulq_laneq_f32(tc1, lp, 1)),
                            vmulq_laneq_f32(tc2, lp, 2));
                        const float32x4_t tn = vaddq_f32(
                            vmulq_laneq_f32(tc2, ln, 2),
                            vaddq_f32(vmulq_laneq_f32(tc0, ln, 0), vmulq_laneq_f32(tc1, ln, 1)));

                        acc_p = vaddq_f32(acc_p, vmulq_f32(tp, w));
                        acc_n = vaddq_f32(acc_n, vmulq_f32(w, tn));
                    }
                    const float32x4_t d = neon_dot3_bcast(acc_n);
                    const float32x4_t out_n =
                        vmulq_f32(acc_n, neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(d, 0)));
                    if (aligned_both) {
                        store_f32x4(pos_out, acc_p);
                        store_f32x4(nrm_out, out_n);
                    } else {
                        store_f32(pos_out + 0x0, vgetq_lane_f32(acc_p, 0));
                        store_f32(pos_out + 0x4, vgetq_lane_f32(acc_p, 1));
                        store_f32(pos_out + 0x8, vgetq_lane_f32(acc_p, 2));
                        store_f32(nrm_out + 0x0, vgetq_lane_f32(out_n, 0));
                        store_f32(nrm_out + 0x4, vgetq_lane_f32(out_n, 1));
                        store_f32(nrm_out + 0x8, vgetq_lane_f32(out_n, 2));
                    }
                }
                pos_out += pos_stride;
                nrm_out += nrm_stride;
            }
        } else {
            for (int32_t v = 0; v < num_verts; ++v) {
                const uint16_t s0 = load_u16(start_indices + (size_t)v * 2u);
                const uint16_t s1 = load_u16(start_indices + (size_t)v * 2u + 2u);
                if ((int32_t)s1 - (int32_t)s0 > 0) {
                    float32x4_t acc_p = v_zero;
                    const uint8_t *rec = transforms + (size_t)s0 * 0x30u;
                    for (uint32_t k = s0; k < s1; ++k, rec += 0x30u) {
                        const uint8_t *fp = frames + ((size_t)load_u16(rec + 0x20) << 6);
                        const float32x4_t lp = load_f32x4(rec + 0x00);
                        const float32x4_t tc0 = load_f32x4(fp + 0x00);
                        const float32x4_t tc1 = load_f32x4(fp + 0x10);
                        const float32x4_t tc2 = load_f32x4(fp + 0x20);
                        const float32x4_t tc3 = load_f32x4(fp + 0x30);
                        const float32x4_t w = vdupq_n_f32(load_f32(rec + 0x24));

                        const float32x4_t tp = vaddq_f32(
                            vaddq_f32(vaddq_f32(vmulq_laneq_f32(tc0, lp, 0), tc3),
                                      vmulq_laneq_f32(tc1, lp, 1)),
                            vmulq_laneq_f32(tc2, lp, 2));
                        acc_p = vaddq_f32(acc_p, vmulq_f32(tp, w));
                    }
                    if (pos_aligned) {
                        store_f32x4(pos_out, acc_p);
                    } else {
                        store_f32(pos_out + 0x0, vgetq_lane_f32(acc_p, 0));
                        store_f32(pos_out + 0x4, vgetq_lane_f32(acc_p, 1));
                        store_f32(pos_out + 0x8, vgetq_lane_f32(acc_p, 2));
                    }
                }
                pos_out += pos_stride;
            }
        }
    }
#else
    float a[4][4], b[4][4], m[4][4];
    memcpy(a, sim_mesh + 0x80, sizeof(a));
    memcpy(b, out_bufs + 0xc0, sizeof(b));
    for (int j = 0; j < 4; ++j) {
        m[0][j] = (a[0][0] * b[0][j] + a[0][1] * b[1][j]) + a[0][2] * b[2][j];
        m[1][j] = (b[2][j] * a[1][2]) + (b[0][j] * a[1][0] + b[1][j] * a[1][1]);
        m[2][j] = (b[2][j] * a[2][2]) + (b[0][j] * a[2][0] + b[1][j] * a[2][1]);
        m[3][j] = (b[2][j] * a[3][2]) + ((b[1][j] * a[3][1]) + ((b[0][j] * a[3][0]) + b[3][j]));
    }
    for (uint32_t i = 0; i < count; ++i) {
        uint8_t *fp = frames + (size_t)i * 64u;
        float c[4][4], r[4][4];
        memcpy(c, fp, sizeof(c));
        for (int j = 0; j < 4; ++j) {
            r[0][j] = (m[2][j] * c[0][2]) + (m[0][j] * c[0][0] + m[1][j] * c[0][1]);
            r[1][j] = (m[2][j] * c[1][2]) + (m[0][j] * c[1][0] + m[1][j] * c[1][1]);
            r[2][j] = (m[2][j] * c[2][2]) + (m[0][j] * c[2][0] + m[1][j] * c[2][1]);
            r[3][j] = (m[2][j] * c[3][2]) + ((m[1][j] * c[3][1]) + (m[3][j] + m[0][j] * c[3][0]));
        }
        memcpy(fp, r, sizeof(r));
    }

    if (num_verts > 0) {
        for (int32_t v = 0; v < num_verts; ++v) {
            const uint16_t s0 = load_u16(start_indices + (size_t)v * 2u);
            const uint16_t s1 = load_u16(start_indices + (size_t)v * 2u + 2u);
            if ((int32_t)s1 - (int32_t)s0 > 0) {
                float acc_p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc_n[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint8_t *rec = transforms + (size_t)s0 * 0x30u;
                for (uint32_t k = s0; k < s1; ++k, rec += 0x30u) {
                    const uint8_t *fp = frames + ((size_t)load_u16(rec + 0x20) << 6);
                    float tc[4][4], lp[4], ln[4];
                    memcpy(tc, fp, sizeof(tc));
                    memcpy(lp, rec + 0x00, sizeof(lp));
                    memcpy(ln, rec + 0x10, sizeof(ln));
                    const float w = load_f32(rec + 0x24);
                    for (int j = 0; j < 4; ++j) {
                        const float tp = (((tc[0][j] * lp[0]) + tc[3][j]) + tc[1][j] * lp[1]) +
                                         tc[2][j] * lp[2];
                        acc_p[j] = acc_p[j] + (tp * w);
                        if (has_normals) {
                            const float tn = (tc[2][j] * ln[2]) +
                                             (tc[0][j] * ln[0] + tc[1][j] * ln[1]);
                            acc_n[j] = acc_n[j] + (w * tn);
                        }
                    }
                }
                if (has_normals) {
                    const float inv = sse_safe_rsqrt(sse_dot3(acc_n[0], acc_n[1], acc_n[2]));
                    float out_n[4];
                    for (int j = 0; j < 4; ++j) out_n[j] = acc_n[j] * inv;
                    if (pos_aligned && nrm_aligned) {
                        memcpy(pos_out, acc_p, sizeof(acc_p));
                        memcpy(nrm_out, out_n, sizeof(out_n));
                    } else {
                        memcpy(pos_out, acc_p, 12u);
                        memcpy(nrm_out, out_n, 12u);
                    }
                } else {
                    if (pos_aligned) {
                        memcpy(pos_out, acc_p, sizeof(acc_p));
                    } else {
                        memcpy(pos_out, acc_p, 12u);
                    }
                }
            }
            pos_out += pos_stride;
            if (has_normals) nrm_out += nrm_stride;
        }
    }
#endif

    havok_monitor_push(stream, STR_MESH_DEFORM_END);
    free(heap_raw);
}

/* Exact equivalent of 0x0b6bcb0 (hkpConvexVerticesShape::findClosestVertex).
 * Preserves vdpps addition tree (sq[0]+sq[1])+(sq[2]+0.0f), ordered `<` (ties & NaN select
 * later index), and shuf 0x4e then shuf 0x39 horizontal reduction. */
static void convex_closest_vertex_core(const uint8_t *shape, const uint8_t *point_ptr,
                                       uint8_t *out_idx_ptr) {
    const int32_t count = load_i32(shape + 0x1cu);
#if BB_HAVOK_NEON
    const float32x4_t p = load_f32x4(point_ptr);
    const float32x4_t d0 = vsubq_f32(load_f32x4(shape + 0x70u), p);
    const float32x4_t d1 = vsubq_f32(load_f32x4(shape + 0x80u), p);
    const float32x4_t d2 = vsubq_f32(load_f32x4(shape + 0x90u), p);
    const float32x4_t d3 = vsubq_f32(load_f32x4(shape + 0xa0u), p);
    float32x4_t best_dist = {
        vgetq_lane_f32(neon_dot3_bcast(d0), 0),
        vgetq_lane_f32(neon_dot3_bcast(d1), 0),
        vgetq_lane_f32(neon_dot3_bcast(d2), 0),
        vgetq_lane_f32(neon_dot3_bcast(d3), 0),
    };
    uint32x4_t best_idx = {0u, 1u, 2u, 3u};
    uint32x4_t cur_idx = best_idx;
    const uint32x4_t inc4 = {4u, 4u, 4u, 4u};

    const uint8_t *ptr = shape + 0xb0u;
    for (int32_t i = 4; i < count; i += 4, ptr += 0x40u) {
        const float32x4_t e0 = vsubq_f32(load_f32x4(ptr + 0x00u), p);
        const float32x4_t e1 = vsubq_f32(load_f32x4(ptr + 0x10u), p);
        const float32x4_t e2 = vsubq_f32(load_f32x4(ptr + 0x20u), p);
        const float32x4_t e3 = vsubq_f32(load_f32x4(ptr + 0x30u), p);
        const float32x4_t cand = {
            vgetq_lane_f32(neon_dot3_bcast(e0), 0),
            vgetq_lane_f32(neon_dot3_bcast(e1), 0),
            vgetq_lane_f32(neon_dot3_bcast(e2), 0),
            vgetq_lane_f32(neon_dot3_bcast(e3), 0),
        };
        const uint32x4_t mask = vcltq_f32(best_dist, cand);
        cur_idx = vaddq_u32(cur_idx, inc4);
        best_idx = vbslq_u32(mask, best_idx, cur_idx);
        best_dist = vbslq_f32(mask, best_dist, cand);
    }

    const float32x4_t sh_d0 = __builtin_shufflevector(best_dist, best_dist, 2, 3, 0, 1);
    const uint32x4_t sh_i0 = __builtin_shufflevector(best_idx, best_idx, 2, 3, 0, 1);
    const uint32x4_t m0 = vcltq_f32(best_dist, sh_d0);
    const uint32x4_t ri0 = vbslq_u32(m0, best_idx, sh_i0);
    const float32x4_t rd0 = vbslq_f32(m0, best_dist, sh_d0);

    const float32x4_t sh_d1 = __builtin_shufflevector(rd0, rd0, 1, 2, 3, 0);
    const uint32x4_t sh_i1 = __builtin_shufflevector(ri0, ri0, 1, 2, 3, 0);
    const uint32x4_t m1 = vcltq_f32(rd0, sh_d1);
    const uint32x4_t ri1 = vbslq_u32(m1, ri0, sh_i1);

    store_u32(out_idx_ptr, vgetq_lane_u32(ri1, 0));
#else
    float p[4], best_dist[4];
    uint32_t best_idx[4] = {0u, 1u, 2u, 3u};
    uint32_t cur_idx[4] = {0u, 1u, 2u, 3u};
    memcpy(p, point_ptr, 16u);
    for (int k = 0; k < 4; ++k) {
        float v[4];
        memcpy(v, shape + 0x70u + (size_t)k * 16u, 16u);
        best_dist[k] = sse_dot3(v[0] - p[0], v[1] - p[1], v[2] - p[2]);
    }
    const uint8_t *ptr = shape + 0xb0u;
    for (int32_t i = 4; i < count; i += 4, ptr += 0x40u) {
        for (int k = 0; k < 4; ++k) {
            float v[4];
            memcpy(v, ptr + (size_t)k * 16u, 16u);
            const float cand = sse_dot3(v[0] - p[0], v[1] - p[1], v[2] - p[2]);
            cur_idx[k] += 4u;
            if (!(best_dist[k] < cand)) {
                best_idx[k] = cur_idx[k];
                best_dist[k] = cand;
            }
        }
    }
    float d0 = best_dist[0], d1 = best_dist[1];
    uint32_t i0 = best_idx[0], i1 = best_idx[1];
    if (!(best_dist[0] < best_dist[2])) { d0 = best_dist[2]; i0 = best_idx[2]; }
    if (!(best_dist[1] < best_dist[3])) { d1 = best_dist[3]; i1 = best_idx[3]; }
    const uint32_t out = (d0 < d1) ? i0 : i1;
    store_u32(out_idx_ptr, out);
#endif
}

/* Exact equivalent of 0x0b489f0 (hkpConvexVerticesShape::getAabb).
 * Matches exact 0x7f7fffee / 0xff7fffee init, 4-vertex blocks, and SSE vminps/vmaxps semantics
 * on NaN and -0.0f. */
static void convex_get_aabb_core(const uint8_t *shape, const uint8_t *xform, uint8_t *out_aabb) {
    const uint32_t count = (uint32_t)load_u16(shape + 0x28u);
#if BB_HAVOK_NEON
    float32x4_t bmin = vreinterpretq_f32_u32(vdupq_n_u32(0x7f7fffeeu));
    float32x4_t bmax = vreinterpretq_f32_u32(vdupq_n_u32(0xff7fffeeu));
    if (count != 0u) {
        const uint8_t *ptr = shape + 0x28u + (size_t)load_u16(shape + 0x2au);
        const float32x4_t c0 = load_f32x4(xform + 0x00u);
        const float32x4_t c1 = load_f32x4(xform + 0x10u);
        const float32x4_t c2 = load_f32x4(xform + 0x20u);
        for (int32_t i = 0; i < (int32_t)count; i += 4, ptr += 0x40u) {
            for (int k = 0; k < 4; ++k) {
                const float32x4_t v = load_f32x4(ptr + (size_t)k * 0x10u);
                const float32x4_t t0 = vmulq_laneq_f32(c0, v, 0);
                const float32x4_t t1 = vmulq_laneq_f32(c1, v, 1);
                const float32x4_t t2 = vmulq_laneq_f32(c2, v, 2);
                const float32x4_t t = vaddq_f32(vaddq_f32(t0, t1), t2);
                bmin = vbslq_f32(vcltq_f32(bmin, t), bmin, t);
                bmax = vbslq_f32(vcgtq_f32(bmax, t), bmax, t);
            }
        }
    }
    const float32x4_t pos = load_f32x4(xform + 0x30u);
    const float32x4_t rad = vdupq_n_f32(load_f32(shape + 0x14u));
    const float32x4_t lo = vaddq_f32(bmin, pos);
    const float32x4_t hi = vaddq_f32(bmax, pos);
    store_f32x4(out_aabb + 0x00u, vsubq_f32(lo, rad));
    store_f32x4(out_aabb + 0x10u, vaddq_f32(hi, rad));
#else
    float bmin[4], bmax[4], c0[4], c1[4], c2[4], pos[4];
    const uint32_t min_bits = 0x7f7fffeeu;
    const uint32_t max_bits = 0xff7fffeeu;
    for (int j = 0; j < 4; ++j) {
        memcpy(&bmin[j], &min_bits, 4u);
        memcpy(&bmax[j], &max_bits, 4u);
    }
    if (count != 0u) {
        const uint8_t *ptr = shape + 0x28u + (size_t)load_u16(shape + 0x2au);
        memcpy(c0, xform + 0x00u, 16u);
        memcpy(c1, xform + 0x10u, 16u);
        memcpy(c2, xform + 0x20u, 16u);
        for (int32_t i = 0; i < (int32_t)count; i += 4, ptr += 0x40u) {
            for (int k = 0; k < 4; ++k) {
                float v[4];
                memcpy(v, ptr + (size_t)k * 0x10u, 16u);
                for (int j = 0; j < 4; ++j) {
                    const float t = ((c0[j] * v[0]) + (c1[j] * v[1])) + (c2[j] * v[2]);
                    bmin[j] = (bmin[j] < t) ? bmin[j] : t;
                    bmax[j] = (bmax[j] > t) ? bmax[j] : t;
                }
            }
        }
    }
    memcpy(pos, xform + 0x30u, 16u);
    const float rad = load_f32(shape + 0x14u);
    float lo[4], hi[4];
    for (int j = 0; j < 4; ++j) {
        lo[j] = (bmin[j] + pos[j]) - rad;
        hi[j] = (bmax[j] + pos[j]) + rad;
    }
    memcpy(out_aabb + 0x00u, lo, 16u);
    memcpy(out_aabb + 0x10u, hi, 16u);
#endif
}

/* Exact equivalent of 0x0429b00 (hk::Rotation::setFromQuaternion).
 * rdi = dst (3x4 col-major), rsi = src quaternion (x,y,z,w).
 * Preserves exact lane 3 values (r0[3], r1[3], 0.0f) and aliasing safety (rdi == rsi). */
static void rot_from_quat_core(uint8_t *out, const uint8_t *q_ptr) {
#if BB_HAVOK_NEON
    const float32x4_t q = load_f32x4(q_ptr);
    const float32x4_t q2 = vaddq_f32(q, q);
    const float32x4_t qa = __builtin_shufflevector(q, q, 1, 0, 0, 1);
    const float32x4_t q2a = __builtin_shufflevector(q2, q2, 1, 1, 2, 2);
    const float32x4_t a = vmulq_f32(qa, q2a); /* (2y^2, 2xy, 2xz, 2yz) */

    const float32x4_t qb = __builtin_shufflevector(q, q, 2, 3, 3, 3);
    const float32x4_t q2b = __builtin_shufflevector(q2, q2, 2, 2, 1, 0);
    const float32x4_t b = vmulq_f32(qb, q2b); /* (2z^2, 2wz, 2wy, 2wx) */

    const float xx2 = vgetq_lane_f32(q, 0) * vgetq_lane_f32(q2, 0);
    const float m22 = (1.0f - xx2) - vgetq_lane_f32(a, 0);

    const uint32x4_t mask_a = {0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u};
    const uint32x4_t mask_b = {0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u};
    const float32x4_t an = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a), mask_a));
    const float32x4_t bn = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(b), mask_b));

    const float32x4_t t1 = vsetq_lane_f32(vgetq_lane_f32(bn, 0) + 1.0f, bn, 0);
    const float32x4_t r0 = vsubq_f32(t1, an);

    const float32x4_t s0 = vsetq_lane_f32(xx2, an, 0);
    const float32x4_t t2 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(t1), mask_a));
    const float32x4_t r1t = vsubq_f32(t2, s0);
    const float32x4_t r1 = __builtin_shufflevector(r1t, r1t, 1, 0, 3, 2);

    const float32x4_t r2 = {vgetq_lane_f32(r1, 3), vgetq_lane_f32(r0, 3), m22, 0.0f};

    store_f32x4(out + 0x00u, r0);
    store_f32x4(out + 0x10u, r1);
    store_f32x4(out + 0x20u, r2);
#else
    const float qx = load_f32(q_ptr + 0x00u);
    const float qy = load_f32(q_ptr + 0x04u);
    const float qz = load_f32(q_ptr + 0x08u);
    const float qw = load_f32(q_ptr + 0x0cu);

    const float x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const float yy2 = qy * y2, xy2 = qx * y2, xz2 = qx * z2, yz2 = qy * z2;
    const float zz2 = qz * z2, wz2 = qw * z2, wy2 = qw * y2, wx2 = qw * x2;
    const float xx2 = qx * x2;

    const float n_zz2 = hk_bits_f32(hk_f32_bits(zz2) ^ 0x80000000u);
    const float n_xy2 = hk_bits_f32(hk_f32_bits(xy2) ^ 0x80000000u);
    const float n_xz2 = hk_bits_f32(hk_f32_bits(xz2) ^ 0x80000000u);
    const float n_yz2 = hk_bits_f32(hk_f32_bits(yz2) ^ 0x80000000u);
    const float n_wy2 = hk_bits_f32(hk_f32_bits(wy2) ^ 0x80000000u);
    const float n_wz2 = hk_bits_f32(hk_f32_bits(wz2) ^ 0x80000000u);
    const float n_wx2 = hk_bits_f32(hk_f32_bits(wx2) ^ 0x80000000u);

    const float t10 = n_zz2 + 1.0f;
    const float r0[4] = {t10 - yy2, wz2 - n_xy2, n_wy2 - n_xz2, n_wx2 - n_yz2};
    const float r1[4] = {n_wz2 - n_xy2, t10 - xx2, wx2 - n_yz2, wy2 - n_xz2};
    const float r2[4] = {r1[3], r0[3], (1.0f - xx2) - yy2, 0.0f};

    memcpy(out + 0x00u, r0, 16u);
    memcpy(out + 0x10u, r1, 16u);
    memcpy(out + 0x20u, r2, 16u);
#endif
}

/* Exact equivalent of 0x044b9d0 (hk::Matrix3::multiply).
 * rdi = dst (3x4 col-major), rsi = A (3x4 col-major), rdx = B (3x4 col-major).
 * Writes column 2, column 1, column 0 in exact disassembly order (aliasing-safe for all pairs). */
static void mat3_mul_core(uint8_t *out, const uint8_t *a_ptr, const uint8_t *b_ptr) {
#if BB_HAVOK_NEON
    const float32x4_t a0 = load_f32x4(a_ptr + 0x00u);
    const float32x4_t a1 = load_f32x4(a_ptr + 0x10u);
    const float32x4_t a2 = load_f32x4(a_ptr + 0x20u);

    const float32x4_t b2 = load_f32x4(b_ptr + 0x20u);
    const float32x4_t c2 = vaddq_f32(
        vmulq_laneq_f32(a2, b2, 2),
        vaddq_f32(vmulq_laneq_f32(a0, b2, 0), vmulq_laneq_f32(a1, b2, 1)));
    store_f32x4(out + 0x20u, c2);

    const float32x4_t b1 = load_f32x4(b_ptr + 0x10u);
    const float32x4_t c1 = vaddq_f32(
        vmulq_laneq_f32(a2, b1, 2),
        vaddq_f32(vmulq_laneq_f32(a0, b1, 0), vmulq_laneq_f32(a1, b1, 1)));
    store_f32x4(out + 0x10u, c1);

    const float32x4_t b0 = load_f32x4(b_ptr + 0x00u);
    const float32x4_t c0 = vaddq_f32(
        vmulq_laneq_f32(a2, b0, 2),
        vaddq_f32(vmulq_laneq_f32(a0, b0, 0), vmulq_laneq_f32(a1, b0, 1)));
    store_f32x4(out + 0x00u, c0);
#else
    float a0[4], a1[4], a2[4];
    memcpy(a0, a_ptr + 0x00u, 16u);
    memcpy(a1, a_ptr + 0x10u, 16u);
    memcpy(a2, a_ptr + 0x20u, 16u);
    for (int col = 2; col >= 0; --col) {
        float b[4], r[4];
        memcpy(b, b_ptr + (size_t)col * 0x10u, 16u);
        for (int j = 0; j < 4; ++j) {
            r[j] = (a2[j] * b[2]) + ((a0[j] * b[0]) + (a1[j] * b[1]));
        }
        memcpy(out + (size_t)col * 0x10u, r, 16u);
    }
#endif
}

/* Exact equivalent of 0x043b7e0 (hk::Matrix4::setTransform).
 * NOTE: rdi = SRC (transform), rsi = DST (matrix4)! Verified from disassembly. */
static void mat4_set_transform_core(const uint8_t *src, uint8_t *dst) {
#if BB_HAVOK_NEON
    const float32x4_t c0 = load_f32x4(src + 0x00u);
    const float32x4_t c1 = load_f32x4(src + 0x10u);
    const float32x4_t c2 = load_f32x4(src + 0x20u);
    const float32x4_t c3 = load_f32x4(src + 0x30u);
    store_f32x4(dst + 0x00u, vsetq_lane_f32(0.0f, c0, 3));
    store_f32x4(dst + 0x10u, vsetq_lane_f32(0.0f, c1, 3));
    store_f32x4(dst + 0x20u, vsetq_lane_f32(0.0f, c2, 3));
    store_f32x4(dst + 0x30u, vsetq_lane_f32(1.0f, c3, 3));
#else
    float c0[4], c1[4], c2[4], c3[4];
    memcpy(c0, src + 0x00u, 16u);
    memcpy(c1, src + 0x10u, 16u);
    memcpy(c2, src + 0x20u, 16u);
    memcpy(c3, src + 0x30u, 16u);
    c0[3] = 0.0f;
    c1[3] = 0.0f;
    c2[3] = 0.0f;
    c3[3] = 1.0f;
    memcpy(dst + 0x00u, c0, 16u);
    memcpy(dst + 0x10u, c1, 16u);
    memcpy(dst + 0x20u, c2, 16u);
    memcpy(dst + 0x30u, c3, 16u);
#endif
}

/* Exact equivalent of 0x07164b0 ("TtOutput Conversion").
 * rdi = desc, rsi = src_bufs, rdx = dst_bufs.
 * Stream slots sit at offsets {0x10, 0x38, 0x50, 0x68}; count comes from dst_buf+0x08. */
static void output_conversion_core(const uint8_t *desc, const uint8_t *src_bufs,
                                   const uint8_t *dst_bufs, uint64_t fs_base) {
    static const uint8_t kBufOffsets[4] = {0x10u, 0x38u, 0x50u, 0x68u};
    const uint64_t stream = havok_monitor_stream(fs_base);
    havok_monitor_push(stream, STR_OUTPUT_CONV_BEGIN);

    const uint32_t num_streams = (uint32_t)desc[0x4du];
    for (uint32_t s = 0u; s < num_streams; ++s) {
        const uint8_t *entry = desc + 0x40u + (size_t)s * 3u;
        const uint32_t buf_idx = (uint32_t)entry[0];
        const uint32_t fmt = (uint32_t)entry[2];
        if (fmt > 4u || buf_idx >= 4u) continue;

        const uint8_t *dst_desc = dst_bufs + kBufOffsets[buf_idx];
        const uint8_t *src_desc = src_bufs + kBufOffsets[buf_idx];
        uint8_t *dst = (uint8_t *)(uintptr_t)load_u64(dst_desc + 0x00u);
        const uint8_t *src = (const uint8_t *)(uintptr_t)load_u64(src_desc + 0x00u);
        const uint32_t count = load_u32(dst_desc + 0x08u);
        const size_t dst_stride = (size_t)dst_desc[0x0cu];
        const size_t src_stride = (size_t)src_desc[0x0cu];
        if (count == 0u) continue;

        switch (fmt) {
        case 0u:
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                memcpy(dst, src, 16u);
            }
            break;
        case 1u:
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                memcpy(dst, src, 12u);
            }
            break;
        case 2u:
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                float v[4];
                memcpy(v, src, 16u);
                for (int k = 0; k < 4; ++k) {
                    const float t = 127.5f + (127.5f * v[k]);
                    const int ge_2p31 = (2147483648.0f <= t);
                    const int ge_2p32 = (4294967296.0f <= t);
                    float u = t - (ge_2p31 ? 2147483648.0f : 0.0f);
                    u = (u > 0.0f) ? u : 0.0f;
                    uint32_t iv = (uint32_t)hk_x86_cvttss2si32(u);
                    if (ge_2p31) iv += 0x80000000u;
                    if (ge_2p32) iv = 0xffffffffu;
                    dst[k] = (uint8_t)iv;
                }
            }
            break;
        case 3u:
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                float v[3];
                memcpy(v, src, 12u);
                for (int k = 0; k < 3; ++k) {
                    const float c = (1.0f < v[k]) ? 1.0f : v[k];
                    const int32_t iv = hk_x86_cvttss2si32(c * 32767.0f);
                    store_u16(dst + (size_t)k * 2u, (uint16_t)iv);
                }
            }
            break;
        case 4u:
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                store_u16(dst + 0u, hk_f32_to_f16_trunc(load_u32(src + 0u)));
                store_u16(dst + 2u, hk_f32_to_f16_trunc(load_u32(src + 4u)));
                store_u16(dst + 4u, hk_f32_to_f16_trunc(load_u32(src + 8u)));
            }
            break;
        default:
            break;
        }
    }

    havok_monitor_push(stream, STR_OUTPUT_CONV_END);
}

/* Exact equivalent of 0x0710100 ("TtInput Conversion").
 * rdi = desc, rsi = src_bufs, rdx = dst_bufs.
 * Stream slots sit at offsets {0x10, 0x38, 0x50, 0x68}; count comes from src_buf+0x08. */
static void input_conversion_core(const uint8_t *desc, const uint8_t *src_bufs,
                                  const uint8_t *dst_bufs, uint64_t fs_base) {
    static const uint8_t kBufOffsets[4] = {0x10u, 0x38u, 0x50u, 0x68u};
    const uint64_t stream = havok_monitor_stream(fs_base);
    havok_monitor_push(stream, STR_INPUT_CONV_BEGIN);

    const uint32_t num_streams = (uint32_t)desc[0x4du];
    for (uint32_t s = 0u; s < num_streams; ++s) {
        const uint8_t *entry = desc + 0x40u + (size_t)s * 3u;
        const uint32_t buf_idx = (uint32_t)entry[0];
        const uint32_t fmt = (uint32_t)entry[2];
        if (fmt > 4u || buf_idx >= 4u) continue;

        const uint8_t *src_desc = src_bufs + kBufOffsets[buf_idx];
        const uint8_t *dst_desc = dst_bufs + kBufOffsets[buf_idx];
        const uint8_t *src = (const uint8_t *)(uintptr_t)load_u64(src_desc + 0x00u);
        uint8_t *dst = (uint8_t *)(uintptr_t)load_u64(dst_desc + 0x00u);
        const uint32_t count = load_u32(src_desc + 0x08u);
        const size_t src_stride = (size_t)src_desc[0x0cu];
        const size_t dst_stride = (size_t)dst_desc[0x0cu];
        if (count == 0u) continue;

        switch (fmt) {
        case 0u:
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                memcpy(dst, src, 16u);
            }
            break;
        case 1u:
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                const uint32_t zero = 0u;
                memcpy(dst + 0u, src, 12u);
                memcpy(dst + 12u, &zero, 4u);
            }
            break;
        case 2u: {
            const float scale = hk_bits_f32(0x3c008081u); /* 1.0f / 127.5f */
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                float out[4];
                for (int k = 0; k < 4; ++k) {
                    out[k] = -1.0f + ((float)(int32_t)src[k] * scale);
                }
                memcpy(dst, out, 16u);
            }
            break;
        }
        case 3u: {
            const float scale = hk_bits_f32(0x38000100u); /* 1.0f / 32767.0f */
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                const float out[4] = {
                    (float)(int32_t)load_i16(src + 0u) * scale,
                    (float)(int32_t)load_i16(src + 2u) * scale,
                    (float)(int32_t)load_i16(src + 4u) * scale,
                    0.0f,
                };
                memcpy(dst, out, 16u);
            }
            break;
        }
        case 4u:
            for (uint32_t i = 0u; i < count; ++i, src += src_stride, dst += dst_stride) {
                /* Matches disassembly: lane 3 (dst+0x0c) is intentionally left untouched. */
                store_u32(dst + 0u, hk_f16_to_f32_bits(load_u16(src + 0u)));
                store_u32(dst + 4u, hk_f16_to_f32_bits(load_u16(src + 2u)));
                store_u32(dst + 8u, hk_f16_to_f32_bits(load_u16(src + 4u)));
            }
            break;
        default:
            break;
        }
    }

    havok_monitor_push(stream, STR_INPUT_CONV_END);
}

static inline float hk_solve_maxss(float a, float b) { return (a > b) ? a : b; }
static inline float hk_solve_minss(float a, float b) { return (a < b) ? a : b; }

static inline float hk_solve_rsqrt_nr_scalar(float x) {
    const float r0 = 1.0f / sqrtf(x);
    return (r0 * 0.5f) * (3.0f - ((r0 * r0) * x));
}

/* Exact equivalent of 0x0772ea0 (Havok SAP particle-vs-triangle impulse solver).
 * Matches exact vrcpps+NR, vrsqrtps+NR, vdpps, inward edge normals, vpalignr max fold,
 * Schraudolph fast expf, and BSS upper clamp at 0x54435b0. */
static void solve_tri_impulses_core(const uint8_t *particle_pos,
                                    int32_t count_a, const uint8_t *list_a,
                                    const uint8_t *tri_verts, int32_t count_b,
                                    const uint8_t *list_b, const uint8_t *radius_ptr,
                                    uint8_t *out_impulses) {
    if (count_a <= 0 || count_b <= 0) return;

    const float *max_dist_ptr = NULL;
#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
    max_dist_ptr = g_test_solver_max_dist_ptr;
#endif
    if (!max_dist_ptr) {
        max_dist_ptr = (const float *)(uintptr_t)(g_image_base + SOLVE_TRI_MAX_DIST_SLOT);
    }

    const float r0 = load_f32(radius_ptr);
    const float denom = (r0 * r0) + hk_bits_f32(0x38d1b717u); /* 1e-4f */
    const float two_denom = 2.0f * denom;
    const float inv_two_denom = sse_rcp_nr(two_denom);
    const float two_over_denom = 2.0f * sse_rcp_nr(denom);

    uint32_t cached_tri = 0xffffffffu;
    float tri_scale = 1.0f;
    float lens[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float un[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint8_t *pa = list_a;
    const uint8_t *pb = list_b;
    int32_t rem_a = count_a;
    int32_t rem_b = count_b;

    while (rem_a > 0 && rem_b > 0) {
        const uint16_t minx_a = load_u16(pa + 0x00u);
        const uint16_t minx_b = load_u16(pb + 0x00u);
        const int swapped = (minx_a > minx_b) ? 1 : 0;
        const uint8_t *lead = swapped ? pb : pa;
        const uint8_t *scan = swapped ? pa : pb;
        const uint16_t lead_max_x = load_u16(lead + 0x08u);
        const uint32_t lead_min_yz = load_u32(lead + 0x02u);
        const uint32_t lead_max_yz = load_u32(lead + 0x0au);

        for (; load_u16(scan + 0x00u) < lead_max_x; scan += 0x10u) {
            const uint32_t d1 = lead_max_yz - load_u32(scan + 0x02u);
            const uint32_t d2 = load_u32(scan + 0x0au) - lead_min_yz;
            if (((d1 | d2) & 0x80008000u) != 0u) continue;

            const uint32_t p_idx = swapped ? (uint32_t)load_u16(scan + 0x06u)
                                           : (uint32_t)load_u16(pa + 0x06u);
            const uint32_t t_idx = swapped ? (uint32_t)load_u16(pb + 0x06u)
                                           : (uint32_t)load_u16(scan + 0x06u);

            const uint8_t *tri = tri_verts + (size_t)t_idx * 0x30u;
            float v0[4], v1[4];
            memcpy(v0, tri + 0x00u, 16u);
            memcpy(v1, tri + 0x10u, 16u);

            if (cached_tri != t_idx) {
                float v2[4];
                memcpy(v2, tri + 0x20u, 16u);
                float e0[4], e1[4], e2[4];
                for (int k = 0; k < 4; ++k) {
                    e0[k] = v1[k] - v0[k];
                    e1[k] = v2[k] - v1[k];
                    e2[k] = v2[k] - v0[k];
                }
                const float n[4] = {
                    (e0[1] * e1[2]) - (e0[2] * e1[1]),
                    (e0[2] * e1[0]) - (e0[0] * e1[2]),
                    (e0[0] * e1[1]) - (e0[1] * e1[0]),
                    (e0[3] * e1[3]) - (e0[3] * e1[3]),
                };
                const float dots[4] = {
                    (e0[0] * e0[0] + e0[1] * e0[1]) + (e0[2] * e0[2] + 0.0f),
                    (e2[0] * e2[0] + e2[1] * e2[1]) + (e2[2] * e2[2] + 0.0f),
                    (e1[0] * e1[0] + e1[1] * e1[1]) + (e1[2] * e1[2] + 0.0f),
                    (n[0] * n[0] + n[1] * n[1]) + (n[2] * n[2] + 0.0f),
                };
                float inv[4];
                for (int k = 0; k < 4; ++k) {
                    inv[k] = hk_solve_rsqrt_nr_scalar(dots[k]);
                    lens[k] = dots[k] * inv[k];
                }
                for (int k = 0; k < 4; ++k) {
                    u0[k] = e0[k] * inv[0];
                    u2[k] = e2[k] * inv[1];
                    u1[k] = e1[k] * inv[2];
                    un[k] = n[k] * inv[3];
                }
                /* c0 = cross(u0, un), c1 = cross(un, u2), c2 = cross(u1, un). */
                c0[0] = (u0[1] * un[2]) - (u0[2] * un[1]);
                c0[1] = (u0[2] * un[0]) - (u0[0] * un[2]);
                c0[2] = (u0[0] * un[1]) - (u0[1] * un[0]);
                c0[3] = (u0[3] * un[3]) - (u0[3] * un[3]);

                c1[0] = (un[1] * u2[2]) - (un[2] * u2[1]);
                c1[1] = (un[2] * u2[0]) - (un[0] * u2[2]);
                c1[2] = (un[0] * u2[1]) - (un[1] * u2[0]);
                c1[3] = (un[3] * u2[3]) - (un[3] * u2[3]);

                c2[0] = (u1[1] * un[2]) - (u1[2] * un[1]);
                c2[1] = (u1[2] * un[0]) - (u1[0] * un[2]);
                c2[2] = (u1[0] * un[1]) - (u1[1] * un[0]);
                c2[3] = (u1[3] * un[3]) - (u1[3] * un[3]);

                const float area_clamped = hk_solve_minss(lens[3], two_denom);
                tri_scale = inv_two_denom * area_clamped;
                cached_tri = t_idx;
            }

            float p[4];
            memcpy(p, particle_pos + (size_t)p_idx * 0x10u, 16u);
            float d0[4], d1v[4];
            for (int k = 0; k < 4; ++k) {
                d0[k] = p[k] - v0[k];
                d1v[k] = p[k] - v1[k];
            }
            const float proj[4] = {
                (d0[0] * u0[0] + d0[1] * u0[1]) + (d0[2] * u0[2] + 0.0f),
                (d0[0] * u2[0] + d0[1] * u2[1]) + (d0[2] * u2[2] + 0.0f),
                (d1v[0] * u1[0] + d1v[1] * u1[1]) + (d1v[2] * u1[2] + 0.0f),
                (d0[0] * un[0] + d0[1] * un[1]) + (d0[2] * un[2] + 0.0f),
            };
            const float lo[4] = {0.0f, 0.0f, 0.0f, -1000000.0f};
            const float hi[4] = {lens[0], lens[1], lens[2], *max_dist_ptr};
            float cl[4];
            for (int k = 0; k < 4; ++k) {
                const float t = hk_solve_maxss(proj[k], lo[k]);
                cl[k] = hk_solve_minss(t, hi[k]);
            }

            float q0[4], q1[4], q2[4], q3[4];
            for (int k = 0; k < 4; ++k) {
                q0[k] = v0[k] + (u0[k] * cl[0]);
                q1[k] = v0[k] + (u2[k] * cl[1]);
                q2[k] = v1[k] + (u1[k] * cl[2]);
                q3[k] = p[k] - (un[k] * cl[3]);
            }
            float dq0[4], dq1[4], dq2[4], dq3[4];
            for (int k = 0; k < 4; ++k) {
                dq0[k] = q0[k] - p[k];
                dq1[k] = q1[k] - p[k];
                dq2[k] = q2[k] - p[k];
                dq3[k] = q3[k] - p[k];
            }
            const float dsq0 = (dq0[0] * dq0[0] + dq0[1] * dq0[1]) + (dq0[2] * dq0[2] + 0.0f);
            const float dsq1 = (dq1[0] * dq1[0] + dq1[1] * dq1[1]) + (dq1[2] * dq1[2] + 0.0f);
            const float dsq2 = (dq2[0] * dq2[0] + dq2[1] * dq2[1]) + (dq2[2] * dq2[2] + 0.0f);
            const float dsq3 = (dq3[0] * dq3[0] + dq3[1] * dq3[1]) + (dq3[2] * dq3[2] + 0.0f);

            const float best01_d = (dsq0 < dsq1) ? dsq0 : dsq1;

            const float s0 = (c0[0] * d0[0] + c0[1] * d0[1]) + (c0[2] * d0[2] + 0.0f);
            const float s1 = (c1[0] * d0[0] + c1[1] * d0[1]) + (c1[2] * d0[2] + 0.0f);
            const float s2 = (c2[0] * d1v[0] + c2[1] * d1v[1]) + (c2[2] * d1v[2] + 0.0f);
            /* Matches vpalignr + 2x vmaxps fold: lane0 = max(max(s2, s0), max(0.0f, s1)). */
            const float m0 = hk_solve_maxss(s2, s0);
            const float m1 = hk_solve_maxss(0.0f, s1);
            const float smax = hk_solve_maxss(m0, m1);

            const float dsq3_eff = (smax <= 0.0f) ? dsq3 : 33.0f;
            const float best23_d = (dsq2 < dsq3_eff) ? dsq2 : dsq3_eff;
            const float min_dsq = (best01_d < best23_d) ? best01_d : best23_d;

            float t = hk_bits_f32(hk_f32_bits(two_over_denom * min_dsq) ^ 0x80000000u);
            t = hk_solve_maxss(-87.0f, t);
            t = (t * 12102203.0f) + 1064807296.0f;
            const float w = hk_bits_f32((uint32_t)hk_x86_cvttss2si32(t));
            const float imp_scale = tri_scale * w;

            const float dir[4] = {un[0], un[1], un[2], 0.0f - proj[3]};
            float acc[4];
            uint8_t *dst = out_impulses + (size_t)p_idx * 0x10u;
            memcpy(acc, dst, 16u);
            for (int k = 0; k < 4; ++k) {
                acc[k] = (dir[k] * imp_scale) + acc[k];
            }
            memcpy(dst, acc, 16u);
        }

        if (swapped) {
            pb += 0x10u;
            --rem_b;
        } else {
            pa += 0x10u;
            --rem_a;
        }
    }
}

static ABI void native_qs_transform_to_matrix(const void *qs, void *out) {
    qs_transform_to_matrix_core((const uint8_t *)qs, (uint8_t *)out);
}

static void native_qs_transform_to_matrix_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    qs_transform_to_matrix_core((const uint8_t *)(uintptr_t)regs->r[7],
                                (uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_quat_unpack40(const void *packed, void *out) {
    quat_unpack40_core((const uint8_t *)packed, (uint8_t *)out);
}

static void native_quat_unpack40_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    quat_unpack40_core((const uint8_t *)(uintptr_t)regs->r[7],
                       (uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_mesh_deform(const void *deform_data, const void *sim_mesh,
                                   const void *out_bufs) {
    mesh_deform_core((const uint8_t *)deform_data, (const uint8_t *)sim_mesh,
                     (const uint8_t *)out_bufs, 0);
}

static void native_mesh_deform_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t fs_base = cpu_read_fs_base(cpu);
    mesh_deform_core((const uint8_t *)(uintptr_t)regs->r[7],
                     (const uint8_t *)(uintptr_t)regs->r[6],
                     (const uint8_t *)(uintptr_t)regs->r[2], fs_base);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_build_tri_xform_norm(const void *deform_data, const void *sim_mesh,
                                            const void *out_arr) {
    build_tri_xform_core((const uint8_t *)deform_data, (const uint8_t *)sim_mesh,
                         (const uint8_t *)out_arr, 0, 0);
}

static void native_build_tri_xform_norm_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t fs_base = cpu_read_fs_base(cpu);
    build_tri_xform_core((const uint8_t *)(uintptr_t)regs->r[7],
                         (const uint8_t *)(uintptr_t)regs->r[6],
                         (const uint8_t *)(uintptr_t)regs->r[2], 0, fs_base);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_build_tri_xform_rcp(const void *deform_data, const void *sim_mesh,
                                           const void *out_arr) {
    build_tri_xform_core((const uint8_t *)deform_data, (const uint8_t *)sim_mesh,
                         (const uint8_t *)out_arr, 2, 0);
}

static void native_build_tri_xform_rcp_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t fs_base = cpu_read_fs_base(cpu);
    build_tri_xform_core((const uint8_t *)(uintptr_t)regs->r[7],
                         (const uint8_t *)(uintptr_t)regs->r[6],
                         (const uint8_t *)(uintptr_t)regs->r[2], 2, fs_base);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_build_tri_xform_raw(const void *deform_data, const void *sim_mesh,
                                           const void *out_arr) {
    build_tri_xform_core((const uint8_t *)deform_data, (const uint8_t *)sim_mesh,
                         (const uint8_t *)out_arr, 1, 0);
}

static void native_build_tri_xform_raw_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t fs_base = cpu_read_fs_base(cpu);
    build_tri_xform_core((const uint8_t *)(uintptr_t)regs->r[7],
                         (const uint8_t *)(uintptr_t)regs->r[6],
                         (const uint8_t *)(uintptr_t)regs->r[2], 1, fs_base);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_solve_bend_stiffness(int32_t count, void *positions,
                                            const void *particle_datas,
                                            const void *constraints, const float *dt_ptr) {
    solve_bend_stiffness_core(count, (uint8_t *)positions, (const uint8_t *)particle_datas,
                              (const uint8_t *)constraints, dt_ptr);
}

static void native_solve_bend_stiffness_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    solve_bend_stiffness_core((int32_t)regs->r[7], (uint8_t *)(uintptr_t)regs->r[6],
                              (const uint8_t *)(uintptr_t)regs->r[2],
                              (const uint8_t *)(uintptr_t)regs->r[1],
                              (const float *)(uintptr_t)regs->r[8]);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_solve_links(const void *constraint_set, void *context, float dt) {
    solve_links_core((const uint8_t *)constraint_set, (const uint8_t *)context, dt, 0);
}

static void native_solve_links_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const float dt = cpu_read_xmm0_f32(cpu);
    const uint64_t fs_base = cpu_read_fs_base(cpu);
    solve_links_core((const uint8_t *)(uintptr_t)regs->r[7],
                     (const uint8_t *)(uintptr_t)regs->r[6], dt, fs_base);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_solve_bend_links(const void *constraint_set, void *context, float dt) {
    solve_bend_links_core((const uint8_t *)constraint_set, (const uint8_t *)context, dt, 0);
}

static void native_solve_bend_links_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const float dt = cpu_read_xmm0_f32(cpu);
    const uint64_t fs_base = cpu_read_fs_base(cpu);
    solve_bend_links_core((const uint8_t *)(uintptr_t)regs->r[7],
                          (const uint8_t *)(uintptr_t)regs->r[6], dt, fs_base);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_update_sim_normals(void *unused_rdi, void *context) {
    (void)unused_rdi;
    update_sim_normals_core((const uint8_t *)context, 0);
}

static void native_update_sim_normals_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t fs_base = cpu_read_fs_base(cpu);
    update_sim_normals_core((const uint8_t *)(uintptr_t)regs->r[6], fs_base);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_spline_sample_vec(void *unused_rdi, uint8_t **cursor_ptr,
                                         uint32_t knot_u, uint32_t flags,
                                         const void *default_vec, void *out_vec,
                                         float inv_quant, float t) {
    (void)unused_rdi;
    spline_sample_vec_core(cursor_ptr, (uint8_t)knot_u, (uint8_t)flags,
                           (const uint8_t *)default_vec, (uint8_t *)out_vec, inv_quant, t);
}

static void native_spline_sample_vec_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const float inv_quant = cpu_read_xmm0_f32(cpu);
    const float t = cpu_read_xmm1_f32(cpu);
    spline_sample_vec_core((uint8_t **)(uintptr_t)regs->r[6], (uint8_t)regs->r[2],
                           (uint8_t)regs->r[1], (const uint8_t *)(uintptr_t)regs->r[8],
                           (uint8_t *)(uintptr_t)regs->r[9], inv_quant, t);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_spline_sample_rot(void *unused_rdi, uint8_t **cursor_ptr,
                                         uint32_t knot_u, uint32_t flags,
                                         void *out_quat, float inv_quant, float t) {
    (void)unused_rdi;
    spline_sample_rot_core(cursor_ptr, (uint8_t)knot_u, (uint8_t)flags,
                           (uint8_t *)out_quat, inv_quant, t);
}

static void native_spline_sample_rot_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const float inv_quant = cpu_read_xmm0_f32(cpu);
    const float t = cpu_read_xmm1_f32(cpu);
    spline_sample_rot_core((uint8_t **)(uintptr_t)regs->r[6], (uint8_t)regs->r[2],
                           (uint8_t)regs->r[1], (uint8_t *)(uintptr_t)regs->r[8],
                           inv_quant, t);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_convex_closest_vertex(const void *shape, const void *point_ptr,
                                             void *out_idx_ptr) {
    convex_closest_vertex_core((const uint8_t *)shape, (const uint8_t *)point_ptr,
                               (uint8_t *)out_idx_ptr);
}

static void native_convex_closest_vertex_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    convex_closest_vertex_core((const uint8_t *)(uintptr_t)regs->r[7],
                               (const uint8_t *)(uintptr_t)regs->r[6],
                               (uint8_t *)(uintptr_t)regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_convex_get_aabb(const void *shape, const void *xform, void *out_aabb) {
    convex_get_aabb_core((const uint8_t *)shape, (const uint8_t *)xform, (uint8_t *)out_aabb);
}

static void native_convex_get_aabb_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    convex_get_aabb_core((const uint8_t *)(uintptr_t)regs->r[7],
                         (const uint8_t *)(uintptr_t)regs->r[6],
                         (uint8_t *)(uintptr_t)regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_rot_from_quat(void *out, const void *q_ptr) {
    rot_from_quat_core((uint8_t *)out, (const uint8_t *)q_ptr);
}

static void native_rot_from_quat_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    rot_from_quat_core((uint8_t *)(uintptr_t)regs->r[7],
                       (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_mat3_mul(void *out, const void *a_ptr, const void *b_ptr) {
    mat3_mul_core((uint8_t *)out, (const uint8_t *)a_ptr, (const uint8_t *)b_ptr);
}

static void native_mat3_mul_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    mat3_mul_core((uint8_t *)(uintptr_t)regs->r[7],
                  (const uint8_t *)(uintptr_t)regs->r[6],
                  (const uint8_t *)(uintptr_t)regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_mat4_set_transform(const void *src, void *dst) {
    mat4_set_transform_core((const uint8_t *)src, (uint8_t *)dst);
}

static void native_mat4_set_transform_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    mat4_set_transform_core((const uint8_t *)(uintptr_t)regs->r[7],
                            (uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_output_conversion(const void *desc, const void *src_bufs,
                                         const void *dst_bufs) {
    output_conversion_core((const uint8_t *)desc, (const uint8_t *)src_bufs,
                           (const uint8_t *)dst_bufs, 0);
}

static void native_output_conversion_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    output_conversion_core((const uint8_t *)(uintptr_t)regs->r[7],
                           (const uint8_t *)(uintptr_t)regs->r[6],
                           (const uint8_t *)(uintptr_t)regs->r[2],
                           cpu_read_fs_base(cpu));
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_input_conversion(const void *desc, const void *src_bufs,
                                        const void *dst_bufs) {
    input_conversion_core((const uint8_t *)desc, (const uint8_t *)src_bufs,
                          (const uint8_t *)dst_bufs, 0);
}

static void native_input_conversion_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    input_conversion_core((const uint8_t *)(uintptr_t)regs->r[7],
                          (const uint8_t *)(uintptr_t)regs->r[6],
                          (const uint8_t *)(uintptr_t)regs->r[2],
                          cpu_read_fs_base(cpu));
    regs->rip = pop_ret_rc(regs);
}

static ABI void native_solve_tri_impulses(const void *particle_pos, void *unused_rsi,
                                          int32_t count_a, const void *list_a,
                                          const void *tri_verts, int32_t count_b,
                                          const void *list_b, const void *radius_ptr,
                                          void *out_impulses) {
    (void)unused_rsi;
    solve_tri_impulses_core((const uint8_t *)particle_pos, count_a, (const uint8_t *)list_a,
                            (const uint8_t *)tri_verts, count_b, (const uint8_t *)list_b,
                            (const uint8_t *)radius_ptr, (uint8_t *)out_impulses);
}

static void native_solve_tri_impulses_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint64_t sp = regs->r[4];
    const uint8_t *list_b = (const uint8_t *)(uintptr_t)load_u64((const uint8_t *)(uintptr_t)(sp + 0x08u));
    const uint8_t *radius_ptr = (const uint8_t *)(uintptr_t)load_u64((const uint8_t *)(uintptr_t)(sp + 0x10u));
    uint8_t *out_impulses = (uint8_t *)(uintptr_t)load_u64((const uint8_t *)(uintptr_t)(sp + 0x18u));
    solve_tri_impulses_core((const uint8_t *)(uintptr_t)regs->r[7],
                            (int32_t)regs->r[2],
                            (const uint8_t *)(uintptr_t)regs->r[1],
                            (const uint8_t *)(uintptr_t)regs->r[8],
                            (int32_t)regs->r[9],
                            list_b, radius_ptr, out_impulses);
    regs->rip = pop_ret_rc(regs);
}

/* 0x071ac50: "TtSolve Stretch Links" (one-sided pull constraint onto pos[idxA]). */
static void solve_stretch_links_core(const uint8_t *constraint_set, const uint8_t *context,
                                     float factor, uint64_t fs_base) {
    if (!(factor > 0.0f)) return;

    uint8_t *positions = (uint8_t *)(uintptr_t)load_u64(context + 0x18);
    const uint64_t stream = havok_monitor_stream(fs_base);
    havok_monitor_push(stream, STR_SOLVE_STRETCH_BEGIN);

    const int32_t num_links = load_i32(constraint_set + 0x28);
    if (num_links > 0) {
        const uint8_t *links = (const uint8_t *)(uintptr_t)load_u64(constraint_set + 0x20);
#if BB_HAVOK_NEON
        const float32x4_t v_factor = vdupq_n_f32(factor);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        for (int32_t i = 0; i < num_links; ++i) {
            const uint8_t *link = links + (size_t)i * 0x0cu;
            const size_t off_b = (size_t)load_u16(link + 0x00) << 4;
            const size_t off_a = (size_t)load_u16(link + 0x02) << 4;
            const float32x4_t v_max_dist = vdupq_n_f32(load_f32(link + 0x04));
            const float32x4_t v_stiff = vdupq_n_f32(load_f32(link + 0x08));

            const float32x4_t pa = load_f32x4(positions + off_a);
            const float32x4_t pb = load_f32x4(positions + off_b);
            const float32x4_t diff = vsubq_f32(pa, pb);
            const float32x4_t v_dot = neon_dot3_bcast(diff);
            const float32x4_t v_inv_len = neon_safe_rsqrt_scalar_bcast(vgetq_lane_f32(v_dot, 0));
            const float32x4_t dir = vmulq_f32(diff, v_inv_len);
            const float32x4_t v_len = vmulq_f32(v_dot, v_inv_len);
            const float32x4_t err = vsubq_f32(v_max_dist, v_len);
            /* Match SSE vminps(err, 0.0f): picks second operand on equal signed zero or NaN. */
            const float32x4_t clamped = vbslq_f32(vcltq_f32(err, v_zero), err, v_zero);
            const float32x4_t scaled = vmulq_f32(v_factor, vmulq_f32(v_stiff, clamped));
            store_f32x4(positions + off_a, vaddq_f32(pa, vmulq_f32(scaled, dir)));
        }
#else
        for (int32_t i = 0; i < num_links; ++i) {
            const uint8_t *link = links + (size_t)i * 0x0cu;
            const size_t off_b = (size_t)load_u16(link + 0x00) << 4;
            const size_t off_a = (size_t)load_u16(link + 0x02) << 4;
            const float max_dist = load_f32(link + 0x04);
            const float stiff = load_f32(link + 0x08);

            float pa[4], pb[4];
            memcpy(pa, positions + off_a, sizeof(pa));
            memcpy(pb, positions + off_b, sizeof(pb));
            float diff[4];
            for (int k = 0; k < 4; ++k) diff[k] = pa[k] - pb[k];
            const float dot = sse_dot3(diff[0], diff[1], diff[2]);
            const float inv_len = sse_safe_rsqrt(dot);
            const float len = dot * inv_len;
            const float clamped = sse_minss(max_dist - len, 0.0f);
            const float scaled = factor * (stiff * clamped);
            for (int k = 0; k < 4; ++k) {
                pa[k] = pa[k] + scaled * (diff[k] * inv_len);
            }
            memcpy(positions + off_a, pa, sizeof(pa));
        }
#endif
    }

    havok_monitor_push(stream, STR_SOLVE_STRETCH_END);
}

static ABI void native_solve_stretch_links(const void *constraint_set, const void *context,
                                           float factor) {
    solve_stretch_links_core((const uint8_t *)constraint_set, (const uint8_t *)context,
                             factor, 0);
}

static void native_solve_stretch_links_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    solve_stretch_links_core((const uint8_t *)(uintptr_t)regs->r[7],
                             (const uint8_t *)(uintptr_t)regs->r[6],
                             cpu_read_xmm0_f32(cpu), cpu_read_fs_base(cpu));
    regs->rip = pop_ret_rc(regs);
}

/* 0x0446a00: hkString::memClear16 (exact arithmetic right shift; clears floor(size/16)*16 B). */
static void mem_clear16_core(void *dst, int32_t byte_size) {
    if (byte_size >= 16) {
        const uint32_t n = (uint32_t)byte_size >> 4;
        memset(dst, 0, (size_t)n << 4);
    }
}

static ABI void native_mem_clear16(void *dst, int32_t byte_size) {
    mem_clear16_core(dst, byte_size);
}

static void native_mem_clear16_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    mem_clear16_core((void *)(uintptr_t)regs->r[7], (int32_t)regs->r[6]);
    regs->rip = pop_ret_rc(regs);
}

/* 0x24c5c40: hkStringMap::getWithDefault (signed-byte *31 hash, linear probe, host strcmp). */
static uint64_t string_map_get_core(const uint8_t *self, const char *key, uint64_t default_val) {
    uint64_t hash = 0;
    const uint8_t *p = (const uint8_t *)key;
    if (*p != 0u) {
        do {
            hash = hash * 31ull + (uint64_t)(int64_t)(int8_t)(*p++);
        } while (*p != 0u);
        hash &= 0x7fffffffffffffffull;
    }

    const int32_t mask = load_i32(self + 0x0c);
    const uint64_t mask64 = (uint64_t)(int64_t)mask;
    const uint8_t *items = (const uint8_t *)(uintptr_t)load_u64(self + 0x00);
    uint64_t idx = hash & mask64;
    for (;;) {
        const uint8_t *slot = items + idx * 24u;
        const uint64_t h = load_u64(slot + 0x00);
        if (h == UINT64_MAX) {
            return default_val;
        }
        if (h == hash) {
            const char *entry_key = (const char *)(uintptr_t)load_u64(slot + 0x08);
            if (strcmp(key, entry_key) == 0) {
                return load_u64(slot + 0x10);
            }
        }
        idx = (idx + 1ull) & mask64;
    }
}

static ABI uint64_t native_string_map_get(const void *self, const char *key,
                                          uint64_t default_val) {
    return string_map_get_core((const uint8_t *)self, key, default_val);
}

static void native_string_map_get_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = string_map_get_core((const uint8_t *)(uintptr_t)regs->r[7],
                                     (const char *)(uintptr_t)regs->r[6], regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

/* 0x11ff110: Havok 16-bit quantized AABB midpoint min/max reduction.
 * Uses unsigned saturating add + logical shift right 1 for midpoints, then signed 16-bit
 * min/max (matching vpaddusw + vpsrlw + vpminsw/vpmaxsw). Preserves count < 2 path. */
static void aabb_u16_mid_minmax_core(uint8_t *out, const uint8_t *aabbs, int32_t count) {
#if BB_HAVOK_NEON
    uint16x4_t lo, hi;
    memcpy(&lo, aabbs, sizeof(lo));
    memcpy(&hi, aabbs + 8, sizeof(hi));
    const uint16x4_t mid0 = vshr_n_u16(vqadd_u16(lo, hi), 1);
    int16x4_t mn = vreinterpret_s16_u16(mid0);
    int16x4_t mx = mn;
    if (count >= 2) {
        for (int32_t i = 1; i < count; ++i) {
            const uint8_t *p = aabbs + (size_t)i * 16u;
            uint16x4_t a, b;
            memcpy(&a, p, sizeof(a));
            memcpy(&b, p + 8, sizeof(b));
            const uint16x4_t m = vshr_n_u16(vqadd_u16(a, b), 1);
            const int16x4_t ms = vreinterpret_s16_u16(m);
            mn = vmin_s16(mn, ms);
            mx = vmax_s16(mx, ms);
        }
    }
    memcpy(out, &mn, sizeof(mn));
    memcpy(out + 8, &mx, sizeof(mx));
#else
    int16_t mn[4], mx[4];
    for (int k = 0; k < 4; ++k) {
        const uint32_t s = (uint32_t)load_u16(aabbs + k * 2) + (uint32_t)load_u16(aabbs + 8 + k * 2);
        const int16_t m = (int16_t)((uint16_t)((s > 0xffffu ? 0xffffu : s) >> 1));
        mn[k] = m;
        mx[k] = m;
    }
    if (count >= 2) {
        for (int32_t i = 1; i < count; ++i) {
            const uint8_t *p = aabbs + (size_t)i * 16u;
            for (int k = 0; k < 4; ++k) {
                const uint32_t s = (uint32_t)load_u16(p + k * 2) + (uint32_t)load_u16(p + 8 + k * 2);
                const int16_t m = (int16_t)((uint16_t)((s > 0xffffu ? 0xffffu : s) >> 1));
                if (m < mn[k]) mn[k] = m;
                if (m > mx[k]) mx[k] = m;
            }
        }
    }
    memcpy(out, mn, sizeof(mn));
    memcpy(out + 8, mx, sizeof(mx));
#endif
}

static ABI void native_aabb_u16_mid_minmax(void *out, const void *aabbs, int32_t count) {
    aabb_u16_mid_minmax_core((uint8_t *)out, (const uint8_t *)aabbs, count);
}

static void native_aabb_u16_mid_minmax_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    aabb_u16_mid_minmax_core((uint8_t *)(uintptr_t)regs->r[7],
                             (const uint8_t *)(uintptr_t)regs->r[6],
                             (int32_t)regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

/* 0x11ff0c0: Havok 16-bit quantized AABB min/max reduction.
 * Stores mx[0..7] to out[0..15] then overwrites out[0..7] with mn[0..3]
 * (matching vmovdqa [rdi], xmm0; vmovq [rdi], xmm1). Preserves count < 2 path. */
static void aabb_s16_minmax_core(uint8_t *out, const uint8_t *aabbs, int32_t count) {
#if BB_HAVOK_NEON
    int16x8_t v0;
    memcpy(&v0, aabbs, sizeof(v0));
    int16x8_t mn = v0;
    int16x8_t mx = v0;
    if (count >= 2) {
        for (int32_t i = 1; i < count; ++i) {
            int16x8_t v;
            memcpy(&v, aabbs + (size_t)i * 16u, sizeof(v));
            mn = vminq_s16(mn, v);
            mx = vmaxq_s16(mx, v);
        }
    }
    memcpy(out, &mx, sizeof(mx));
    memcpy(out, &mn, 8);
#else
    int16_t mn[8], mx[8];
    for (int k = 0; k < 8; ++k) {
        mn[k] = mx[k] = load_i16(aabbs + k * 2);
    }
    if (count >= 2) {
        for (int32_t i = 1; i < count; ++i) {
            const uint8_t *p = aabbs + (size_t)i * 16u;
            for (int k = 0; k < 8; ++k) {
                const int16_t v = load_i16(p + k * 2);
                if (v < mn[k]) mn[k] = v;
                if (v > mx[k]) mx[k] = v;
            }
        }
    }
    memcpy(out, mn, 8);
    memcpy(out + 8, mx + 4, 8);
#endif
}

static ABI void native_aabb_s16_minmax(void *out, const void *aabbs, int32_t count) {
    aabb_s16_minmax_core((uint8_t *)out, (const uint8_t *)aabbs, count);
}

static void native_aabb_s16_minmax_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    aabb_s16_minmax_core((uint8_t *)(uintptr_t)regs->r[7],
                         (const uint8_t *)(uintptr_t)regs->r[6],
                         (int32_t)regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

static inline uint32_t hk_sap_pack_key(const uint8_t *elem) {
    return (uint32_t)load_u16(elem + 0x06u) | ((uint32_t)load_u16(elem + 0x0eu) << 16);
}

/* 0x2b84930: hk1AxisSweep::collide (self-list SAP, pure 32-bit integer borrow-bit test). */
static uint64_t axis_sweep_self_core(const uint8_t *elems, int32_t count,
                                     uint8_t *pairs_out, int32_t max_pairs,
                                     uint32_t *overflow_out) {
    uint8_t *out = pairs_out;
    uint8_t *const end = pairs_out + ((int64_t)max_pairs * 8);
    *overflow_out = 0u;

    const uint8_t *cur = elems;
    while (--count > 0) {
        const uint16_t max_x = load_u16(cur + 0x08u);
        const uint8_t *a0 = cur;
        cur += 0x10u;
        if (load_u16(cur + 0x00u) > max_x) continue;

        const uint32_t a_min_yz = load_u32(a0 + 0x02u);
        const uint32_t a_max_yz = load_u32(a0 + 0x0au);
        const uint8_t *j = cur;
        for (;;) {
            const uint8_t *j0 = j;
            const uint8_t *j1 = j + 0x10u;
            const uint32_t m0 = (a_max_yz - load_u32(j0 + 0x02u)) |
                                (load_u32(j0 + 0x0au) - a_min_yz);
            const uint32_t m1 = ((a_max_yz - load_u32(j1 + 0x02u)) |
                                 (load_u32(j1 + 0x0au) - a_min_yz)) & 0x80008000u;
            if ((m0 & m1) == 0u) {
                if ((m0 & 0x80008000u) == 0u) {
                    if (out < end) {
                        store_u32(out + 0x00u, hk_sap_pack_key(a0));
                        store_u32(out + 0x04u, hk_sap_pack_key(j0));
                        out += 8;
                    } else {
                        ++(*overflow_out);
                    }
                }
                if (m1 == 0u && load_u16(j1 + 0x00u) <= max_x) {
                    if (out < end) {
                        store_u32(out + 0x00u, hk_sap_pack_key(a0));
                        store_u32(out + 0x04u, hk_sap_pack_key(j1));
                        out += 8;
                    } else {
                        ++(*overflow_out);
                    }
                }
            }
            j += 0x20u;
            if (load_u16(j + 0x00u) > max_x) break;
        }
    }
    return (uint64_t)(out - pairs_out) >> 3;
}

static ABI uint64_t native_axis_sweep_self(const void *elems, int32_t count,
                                           void *pairs_out, int32_t max_pairs,
                                           uint32_t *overflow_out) {
    return axis_sweep_self_core((const uint8_t *)elems, count, (uint8_t *)pairs_out,
                                max_pairs, overflow_out);
}

static void native_axis_sweep_self_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = axis_sweep_self_core((const uint8_t *)(uintptr_t)regs->r[7],
                                      (int32_t)regs->r[6],
                                      (uint8_t *)(uintptr_t)regs->r[2],
                                      (int32_t)regs->r[1],
                                      (uint32_t *)(uintptr_t)regs->r[8]);
    regs->rip = pop_ret_rc(regs);
}

/* 0x2b840e0: hk1AxisSweep::collide (two-list SAP, pure 32-bit integer borrow-bit test). */
static uint64_t axis_sweep_two_core(const uint8_t *list_a, int32_t count_a,
                                    const uint8_t *list_b, int32_t count_b,
                                    uint8_t *pairs_out, int32_t max_pairs,
                                    uint32_t *overflow_out) {
    uint8_t *out = pairs_out;
    uint8_t *const end = pairs_out + ((int64_t)max_pairs * 8);
    *overflow_out = 0u;

    for (;;) {
        const uint16_t b_min_x = load_u16(list_b + 0x00u);
        const uint16_t a_min_x = load_u16(list_a + 0x00u);
        if (b_min_x >= a_min_x) {
            const uint16_t max_x = load_u16(list_a + 0x08u);
            if (b_min_x <= max_x) {
                const uint32_t a_min_yz = load_u32(list_a + 0x02u);
                const uint32_t a_max_yz = load_u32(list_a + 0x0au);
                const uint8_t *j = list_b;
                for (;;) {
                    const uint8_t *j0 = j;
                    const uint8_t *j1 = j + 0x10u;
                    const uint32_t m0 = (a_max_yz - load_u32(j0 + 0x02u)) |
                                        (load_u32(j0 + 0x0au) - a_min_yz);
                    const uint32_t m1 = ((a_max_yz - load_u32(j1 + 0x02u)) |
                                         (load_u32(j1 + 0x0au) - a_min_yz)) & 0x80008000u;
                    if ((m0 & m1) == 0u) {
                        if ((m0 & 0x80008000u) == 0u) {
                            if (out < end) {
                                store_u32(out + 0x00u, hk_sap_pack_key(list_a));
                                store_u32(out + 0x04u, hk_sap_pack_key(j0));
                                out += 8;
                            } else {
                                ++(*overflow_out);
                            }
                        }
                        if (m1 == 0u && load_u16(j1 + 0x00u) <= max_x) {
                            if (out < end) {
                                store_u32(out + 0x00u, hk_sap_pack_key(list_a));
                                store_u32(out + 0x04u, hk_sap_pack_key(j1));
                                out += 8;
                            } else {
                                ++(*overflow_out);
                            }
                        }
                    }
                    j += 0x20u;
                    if (load_u16(j + 0x00u) > max_x) break;
                }
            }
            list_a += 0x10u;
            if (count_a <= 1) break;
            --count_a;
        } else {
            const uint16_t max_x = load_u16(list_b + 0x08u);
            if (a_min_x <= max_x) {
                const uint32_t b_min_yz = load_u32(list_b + 0x02u);
                const uint32_t b_max_yz = load_u32(list_b + 0x0au);
                const uint8_t *j = list_a;
                for (;;) {
                    const uint8_t *j0 = j;
                    const uint8_t *j1 = j + 0x10u;
                    const uint32_t m0 = (b_max_yz - load_u32(j0 + 0x02u)) |
                                        (load_u32(j0 + 0x0au) - b_min_yz);
                    const uint32_t m1 = ((b_max_yz - load_u32(j1 + 0x02u)) |
                                         (load_u32(j1 + 0x0au) - b_min_yz)) & 0x80008000u;
                    if ((m0 & m1) == 0u) {
                        if ((m0 & 0x80008000u) == 0u) {
                            if (out < end) {
                                store_u32(out + 0x00u, hk_sap_pack_key(j0));
                                store_u32(out + 0x04u, hk_sap_pack_key(list_b));
                                out += 8;
                            } else {
                                ++(*overflow_out);
                            }
                        }
                        if (m1 == 0u && load_u16(j1 + 0x00u) <= max_x) {
                            if (out < end) {
                                store_u32(out + 0x00u, hk_sap_pack_key(j1));
                                store_u32(out + 0x04u, hk_sap_pack_key(list_b));
                                out += 8;
                            } else {
                                ++(*overflow_out);
                            }
                        }
                    }
                    j += 0x20u;
                    if (load_u16(j + 0x00u) > max_x) break;
                }
            }
            list_b += 0x10u;
            if (count_b < 2) break;
            --count_b;
        }
    }
    return (uint64_t)(out - pairs_out) >> 3;
}

static ABI uint64_t native_axis_sweep_two(const void *list_a, int32_t count_a,
                                          const void *list_b, int32_t count_b,
                                          void *pairs_out, int32_t max_pairs,
                                          uint32_t *overflow_out) {
    return axis_sweep_two_core((const uint8_t *)list_a, count_a,
                               (const uint8_t *)list_b, count_b,
                               (uint8_t *)pairs_out, max_pairs, overflow_out);
}

static void native_axis_sweep_two_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    /* Read 7th stack argument BEFORE popping return address. */
    uint32_t *overflow_out = (uint32_t *)(uintptr_t)load_u64(
        (const uint8_t *)(uintptr_t)(regs->r[4] + 8u));
    regs->r[0] = axis_sweep_two_core((const uint8_t *)(uintptr_t)regs->r[7],
                                     (int32_t)regs->r[6],
                                     (const uint8_t *)(uintptr_t)regs->r[2],
                                     (int32_t)regs->r[1],
                                     (uint8_t *)(uintptr_t)regs->r[8],
                                     (int32_t)regs->r[9],
                                     overflow_out);
    regs->rip = pop_ret_rc(regs);
}

/* 0x24c7fe0: hk::PointerMap::find (Fibonacci linear-probe hash table). */
static uint64_t pointer_map_find_core(const uint8_t *self, uint64_t key, uint64_t default_val) {
    const int32_t mask_s = load_i32(self + 0x0cu);
    if (mask_s <= 0) return default_val;
    const uint32_t mask = (uint32_t)mask_s;
    const uint8_t *table = (const uint8_t *)(uintptr_t)load_u64(self + 0x00u);
    uint32_t idx = ((uint32_t)(key >> 4) * 0x9e3779b1u) & mask;
    for (;;) {
        const uint8_t *slot = table + ((uint64_t)idx << 4);
        const uint64_t k = load_u64(slot + 0x00u);
        if (k == UINT64_MAX) return default_val;
        if (k == key) return load_u64(slot + 0x08u);
        idx = (idx + 1u) & mask;
    }
}

static ABI uint64_t native_pointer_map_find(const void *self, uint64_t key, uint64_t default_val) {
    return pointer_map_find_core((const uint8_t *)self, key, default_val);
}

static void native_pointer_map_find_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = pointer_map_find_core((const uint8_t *)(uintptr_t)regs->r[7],
                                       regs->r[6], regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

/* 0x0448e80: hk::Quaternion::setAxisAngle (exact Cody-Waite + minimax poly constants from
 * eboot .rodata 0x2bd5de0..0x2bd5f00 and 0x2bd5370 for 0-ULP determinism). */
static void quat_set_axis_angle_core(uint8_t *out, const uint8_t *axis, float angle) {
    const float half = angle * 0.5f;
    const uint32_t half_bits = hk_f32_bits(half);
    const uint32_t sign_sin0 = half_bits & 0x80000000u;
    const float ax = hk_bits_f32(half_bits & 0x7fffffffu);

    const float inv_pi4 = hk_bits_f32(0x3fa2f983u); /* 4 / pi */
    const int32_t emm2 = hk_x86_cvttss2si32(ax * inv_pi4);
    const uint32_t j_u = ((uint32_t)emm2 + 1u) & ~1u;
    const float fj = (float)(int32_t)j_u;

    const uint32_t cos_flip = ((~(j_u - 2u)) & 4u) << 29;
    const uint32_t sin_flip = (j_u & 4u) << 29;
    const uint32_t sign_sin = sign_sin0 ^ sin_flip;

    const float dp1 = hk_bits_f32(0xbf490000u);
    const float dp2 = hk_bits_f32(0xb97da000u);
    const float dp3 = hk_bits_f32(0xb3222169u);
    const float xr = ((ax + fj * dp1) + fj * dp2) + fj * dp3;
    const float z = xr * xr;

    const float c0 = hk_bits_f32(0x37ccf5ceu);
    const float c1 = hk_bits_f32(0xbab6061au);
    const float c2 = hk_bits_f32(0x3d2aaaa5u);
    const float s0 = hk_bits_f32(0xb94ca1f9u);
    const float s1 = hk_bits_f32(0x3c08839eu);
    const float s2 = hk_bits_f32(0xbe2aaaa3u);

    const float c_poly = (((z * c0) + c1) * z) + c2;
    const float cos_val = 1.0f + (((z * z) * c_poly) - (z * 0.5f));
    const float s_poly = (((z * s0) + s1) * z) + s2;
    const float sin_val = xr + (xr * (z * s_poly));

    const uint32_t pick_sin = ((j_u & 2u) == 0u) ? 0xffffffffu : 0u;
    const uint32_t s_bits = hk_f32_bits(sin_val);
    const uint32_t c_bits = hk_f32_bits(cos_val);

    /* Exact match of 0x448fa8..0x448fbe:
     *   xmm3 = sin - (pick ? sin : 0)
     *   xmm4 = cos - (pick ? 0 : cos)
     *   sin_sel = pick ? sin : cos
     *   cos_sel = xmm4 + xmm3 */
    const float t3 = sin_val - hk_bits_f32(pick_sin & s_bits);
    const float t4 = cos_val - hk_bits_f32((~pick_sin) & c_bits);
    const float sin_sel = pick_sin ? sin_val : cos_val;
    const float cos_sel = t4 + t3;

    /* SSE vminps(x, 1.0f): returns 1.0f on NaN or x >= 1.0f. */
    const float sin_clamped = (sin_sel < 1.0f) ? sin_sel : 1.0f;
    const float cos_clamped = (cos_sel < 1.0f) ? cos_sel : 1.0f;

    const float s_signed = hk_bits_f32(hk_f32_bits(sin_clamped) ^ sign_sin);
    const float c_signed = hk_bits_f32(hk_f32_bits(cos_clamped) ^ cos_flip);

#if BB_HAVOK_NEON
    const float32x4_t v_axis = load_f32x4(axis);
    const float32x4_t v_xyz = vmulq_f32(vdupq_n_f32(s_signed), v_axis);
    store_f32x4(out, vsetq_lane_f32(c_signed, v_xyz, 3));
#else
    store_f32(out + 0x00u, s_signed * load_f32(axis + 0x00u));
    store_f32(out + 0x04u, s_signed * load_f32(axis + 0x04u));
    store_f32(out + 0x08u, s_signed * load_f32(axis + 0x08u));
    store_f32(out + 0x0cu, c_signed);
#endif
}

static ABI void native_quat_set_axis_angle(void *out, const void *axis, float angle) {
    quat_set_axis_angle_core((uint8_t *)out, (const uint8_t *)axis, angle);
}

static void native_quat_set_axis_angle_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    quat_set_axis_angle_core((uint8_t *)(uintptr_t)regs->r[7],
                             (const uint8_t *)(uintptr_t)regs->r[6],
                             cpu_read_xmm0_f32(cpu));
    regs->rip = pop_ret_rc(regs);
}

/* Exact match to hkaPose::resetToPose at 0x06c49b0.
 * Layout: pose+0x00 -> skeleton (skeleton+0x30 = int32 numBones),
 *         pose+0x08 -> localPose.m_data (hkQsTransform[numBones], 48B each),
 *         pose+0x28 -> boneFlags.m_data (uint32[numBones]),
 *         pose+0x38 -> uint16 flags (set to 0x0100).
 *         src (rsi) -> const hkArray<hkQsTransform>* (src+0x00 = m_data). */
static void pose_reset_to_pose_core(uint8_t *pose, const uint8_t *src_arr) {
    const uint8_t *skeleton = (const uint8_t *)(uintptr_t)load_u64(pose + 0x00u);
    const int32_t num_bones = load_i32(skeleton + 0x30u);
    if (num_bones > 0) {
        const uint8_t *src = (const uint8_t *)(uintptr_t)load_u64(src_arr + 0x00u);
        uint8_t *dst = (uint8_t *)(uintptr_t)load_u64(pose + 0x08u);
        const size_t bytes = (size_t)num_bones * 48u;
        if (dst != src) {
            memmove(dst, src, bytes);
        }
        uint32_t *bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
        for (int32_t i = 0; i < num_bones; ++i) {
            bone_flags[i] = 2u;
        }
    }
    store_u16(pose + 0x38u, 0x0100u);
}

static ABI void native_pose_reset_to_pose(void *pose, const void *src_arr) {
    pose_reset_to_pose_core((uint8_t *)pose, (const uint8_t *)src_arr);
}

static void native_pose_reset_to_pose_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    pose_reset_to_pose_core((uint8_t *)(uintptr_t)regs->r[7],
                            (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = pop_ret_rc(regs);
}

/* 0x2a37760: hk1AxisSweep quantized-AABB pre-filter.
 * Linearly filters two 16-bit quantized AABB arrays against the intersection of box_a and box_b
 * using signed vpmaxsw/vpminsw bounds and unsigned 16-bit borrow tests, then invokes the native
 * axis_sweep_two_core / axis_sweep_self_core directly without a guest-ABI bounce.
 * Unaligned 4-byte loads at +0x02 and +0x0a go through load_u32 (memcpy) to avoid ARM64 UB. */
static uint64_t axis_sweep_prefilter_core(const uint8_t *list_a, const uint8_t *list_b,
                                          const uint8_t *box_a, const uint8_t *box_b,
                                          uint8_t *pairs_out, int32_t max_pairs) {
    uint32_t overflow = 0u;
    if (box_a == box_b) {
        const int32_t count = load_i32(list_a);
        return axis_sweep_self_core(list_a + 0x10u, count, pairs_out, max_pairs, &overflow);
    }

    int16_t a_s[8], b_s[8];
    memcpy(a_s, box_a, sizeof(a_s));
    memcpy(b_s, box_b, sizeof(b_s));

    const uint16_t lo_x = (uint16_t)(a_s[0] > b_s[0] ? a_s[0] : b_s[0]);
    const uint16_t lo_y = (uint16_t)(a_s[1] > b_s[1] ? a_s[1] : b_s[1]);
    const uint16_t lo_z = (uint16_t)(a_s[2] > b_s[2] ? a_s[2] : b_s[2]);
    const uint32_t lo_yz = (uint32_t)lo_y | ((uint32_t)lo_z << 16);

    const uint16_t hi_x = (uint16_t)(a_s[4] < b_s[4] ? a_s[4] : b_s[4]);
    const uint16_t hi_y = (uint16_t)(a_s[5] < b_s[5] ? a_s[5] : b_s[5]);
    const uint16_t hi_z = (uint16_t)(a_s[6] < b_s[6] ? a_s[6] : b_s[6]);
    const uint32_t hi_yz = (uint32_t)hi_y | ((uint32_t)hi_z << 16);

    _Alignas(16) uint8_t stack_a[64u * 16u];
    _Alignas(16) uint8_t stack_b[64u * 16u];
    uint8_t *buf_a = stack_a;
    uint8_t *buf_b = stack_b;
    size_t cap_a = 64u, cap_b = 64u;
    size_t count_a = 0u, count_b = 0u;

    const uint16_t b0_min_x = load_u16(list_b + 0x10u);
    if (b0_min_x == 0xffffu) return 0u;
    const uint8_t *pa = list_a + 0x10u;
    while (load_u16(pa + 0x08u) < b0_min_x && load_u16(pa + 0x00u) != 0xffffu) {
        pa += 0x10u;
    }
    while (load_u16(pa + 0x00u) <= hi_x) {
        const uint32_t m = (load_u32(pa + 0x0au) - lo_yz) | (hi_yz - load_u32(pa + 0x02u));
        if ((m & 0x80008000u) == 0u) {
            if (count_a + 2u >= cap_a) {
                const size_t new_cap = cap_a * 2u;
                uint8_t *nb = (uint8_t *)malloc(new_cap * 16u);
                if (!nb) break;
                memcpy(nb, buf_a, count_a * 16u);
                if (buf_a != stack_a) free(buf_a);
                buf_a = nb;
                cap_a = new_cap;
            }
            memcpy(buf_a + count_a * 16u, pa, 16u);
            ++count_a;
        }
        pa += 0x10u;
    }
    memset(buf_a + count_a * 16u, 0, 32u);
    store_u16(buf_a + count_a * 16u + 0x00u, 0xffffu);
    store_u16(buf_a + count_a * 16u + 0x08u, 0x0000u);
    store_u16(buf_a + count_a * 16u + 0x10u, 0xffffu);

    const uint8_t *pb = list_b + 0x10u;
    while (load_u16(pb + 0x08u) < lo_x && load_u16(pb + 0x00u) != 0xffffu) {
        pb += 0x10u;
    }
    while (load_u16(pb + 0x00u) <= hi_x) {
        const uint32_t m = (load_u32(pb + 0x0au) - lo_yz) | (hi_yz - load_u32(pb + 0x02u));
        if ((m & 0x80008000u) == 0u) {
            if (count_b + 2u >= cap_b) {
                const size_t new_cap = cap_b * 2u;
                uint8_t *nb = (uint8_t *)malloc(new_cap * 16u);
                if (!nb) break;
                memcpy(nb, buf_b, count_b * 16u);
                if (buf_b != stack_b) free(buf_b);
                buf_b = nb;
                cap_b = new_cap;
            }
            memcpy(buf_b + count_b * 16u, pb, 16u);
            ++count_b;
        }
        pb += 0x10u;
    }
    memset(buf_b + count_b * 16u, 0, 32u);
    store_u16(buf_b + count_b * 16u + 0x00u, 0xffffu);
    store_u16(buf_b + count_b * 16u + 0x10u, 0xffffu);

    uint64_t ret = 0u;
    if (count_a > 0u && count_b > 0u) {
        ret = axis_sweep_two_core(buf_a, (int32_t)count_a, buf_b, (int32_t)count_b,
                                  pairs_out, max_pairs, &overflow);
    }
    if (buf_a != stack_a) free(buf_a);
    if (buf_b != stack_b) free(buf_b);
    return ret;
}

static ABI uint64_t native_axis_sweep_prefilter(const void *list_a, const void *list_b,
                                                const void *box_a, const void *box_b,
                                                void *pairs_out, int32_t max_pairs) {
    return axis_sweep_prefilter_core((const uint8_t *)list_a, (const uint8_t *)list_b,
                                     (const uint8_t *)box_a, (const uint8_t *)box_b,
                                     (uint8_t *)pairs_out, max_pairs);
}

static void native_axis_sweep_prefilter_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = axis_sweep_prefilter_core((const uint8_t *)(uintptr_t)regs->r[7],
                                           (const uint8_t *)(uintptr_t)regs->r[6],
                                           (const uint8_t *)(uintptr_t)regs->r[2],
                                           (const uint8_t *)(uintptr_t)regs->r[1],
                                           (uint8_t *)(uintptr_t)regs->r[8],
                                           (int32_t)regs->r[9]);
    regs->rip = pop_ret_rc(regs);
}

typedef float HkVec4 __attribute__((vector_size(16)));

static inline HkVec4 hk_vec4_load(const uint8_t *p) {
    HkVec4 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void hk_vec4_store(uint8_t *p, HkVec4 v) {
    memcpy(p, &v, sizeof(v));
}

static inline HkVec4 hk_vec4_dot3_bcast(HkVec4 a, HkVec4 b) {
    const HkVec4 p = a * b;
    const float sum = (p[0] + p[1]) + (p[2] + 0.0f);
    return (HkVec4){sum, sum, sum, sum};
}

static inline HkVec4 hk_vec4_cross_yzxw(HkVec4 e1, HkVec4 e2) {
    const HkVec4 e1_yzxw = __builtin_shufflevector(e1, e1, 1, 2, 0, 3);
    const HkVec4 e2_yzxw = __builtin_shufflevector(e2, e2, 1, 2, 0, 3);
    const HkVec4 a = (e1 * e2_yzxw) - (e1_yzxw * e2);
    return __builtin_shufflevector(a, a, 1, 2, 0, 3);
}

/* 0x043c300: hkVector4::setRotatedInverseDir(out, q, v).
 * Computes 2 * ((q.w^2 - 0.5) * v + dot3(q, v) * q + q.w * (v x q)). */
static inline HkVec4 hk_rot_inv_dir_vec(HkVec4 q, HkVec4 v) {
    const HkVec4 qw = __builtin_shufflevector(q, q, 3, 3, 3, 3);
    const HkVec4 q2 = q * q;
    const HkVec4 qw2 = __builtin_shufflevector(q2, q2, 3, 3, 3, 3);
    const HkVec4 half = {0.5f, 0.5f, 0.5f, 0.5f};
    HkVec4 t = (qw2 - half) * v;
    const HkVec4 d = hk_vec4_dot3_bcast(q, v);
    t = t + (d * q);
    const HkVec4 c = hk_vec4_cross_yzxw(v, q);
    t = t + (c * qw);
    return t + t;
}

/* Rotate vector v by quaternion q: 2 * ((q.w^2 - 0.5) * v + dot3(q, v) * q + q.w * (q x v)). */
static inline HkVec4 hk_rot_dir_vec(HkVec4 q, HkVec4 v) {
    const HkVec4 qw = __builtin_shufflevector(q, q, 3, 3, 3, 3);
    const HkVec4 q2 = q * q;
    const HkVec4 qw2 = __builtin_shufflevector(q2, q2, 3, 3, 3, 3);
    const HkVec4 half = {0.5f, 0.5f, 0.5f, 0.5f};
    HkVec4 t = (qw2 - half) * v;
    const HkVec4 d = hk_vec4_dot3_bcast(q, v);
    t = t + (d * q);
    const HkVec4 c = hk_vec4_cross_yzxw(q, v);
    t = t + (c * qw);
    return t + t;
}

/* Quaternion multiply p * c matching exact SSE op order in 0x6c4aa0 / 0x6c5570. */
static inline HkVec4 hk_quat_mul_vec(HkVec4 p, HkVec4 c) {
    const HkVec4 pw = __builtin_shufflevector(p, p, 3, 3, 3, 3);
    const HkVec4 cw = __builtin_shufflevector(c, c, 3, 3, 3, 3);
    const HkVec4 cross = hk_vec4_cross_yzxw(p, c);
    const HkVec4 xyz = ((pw * c) + cross) + (cw * p);
    const HkVec4 pc = p * c;
    const HkVec4 pc_w = __builtin_shufflevector(pc, pc, 3, 3, 3, 3);
    const HkVec4 d = hk_vec4_dot3_bcast(p, c);
    const HkVec4 w = pc_w - d;
    return (HkVec4){xyz[0], xyz[1], xyz[2], w[3]};
}

static ABI void native_vec_rot_inv_dir(void *out, const void *q, const void *v) {
    hk_vec4_store((uint8_t *)out,
                  hk_rot_inv_dir_vec(hk_vec4_load((const uint8_t *)q),
                                     hk_vec4_load((const uint8_t *)v)));
}

static void native_vec_rot_inv_dir_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    hk_vec4_store((uint8_t *)(uintptr_t)regs->r[7],
                  hk_rot_inv_dir_vec(hk_vec4_load((const uint8_t *)(uintptr_t)regs->r[6]),
                                     hk_vec4_load((const uint8_t *)(uintptr_t)regs->r[2])));
    regs->rip = pop_ret_rc(regs);
}

/* 0x06c4aa0: hkaPose::calculateBoneModelSpace. */
static uint8_t *pose_calc_model_core(uint8_t *pose, int32_t bone_idx) {
    uint32_t *bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
    uint32_t cur_flags = bone_flags[bone_idx];
    if ((cur_flags & 2u) == 0u) {
        return (uint8_t *)(uintptr_t)load_u64(pose + 0x18u) + (size_t)(int64_t)bone_idx * 48u;
    }

    int32_t cur = bone_idx;
    for (;;) {
        const uint8_t *skel = (const uint8_t *)(uintptr_t)load_u64(pose + 0x00u);
        const int16_t *parents = (const int16_t *)(uintptr_t)load_u64(skel + 0x18u);
        const int32_t parent = parents[cur];
        if (parent == -1) {
            const uint8_t *local_pose = (const uint8_t *)(uintptr_t)load_u64(pose + 0x08u);
            uint8_t *model_pose = (uint8_t *)(uintptr_t)load_u64(pose + 0x18u);
            const size_t off = (size_t)(int64_t)cur * 48u;
            memcpy(model_pose + off, local_pose + off, 48u);
            bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
            bone_flags[cur] &= ~2u;
            break;
        }
        bone_flags[cur] = cur_flags | 8u;
        cur = parent;
        bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
        cur_flags = bone_flags[cur];
        if ((cur_flags & 2u) == 0u) {
            break;
        }
    }

    if (cur < bone_idx) {
        for (int32_t d = cur; d < bone_idx; ++d) {
            const int32_t child = d + 1;
            bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
            if ((bone_flags[child] & 8u) == 0u) continue;

            const uint8_t *skel = (const uint8_t *)(uintptr_t)load_u64(pose + 0x00u);
            const uint8_t *local_pose = (const uint8_t *)(uintptr_t)load_u64(pose + 0x08u);
            const int16_t *parents = (const int16_t *)(uintptr_t)load_u64(skel + 0x18u);
            uint8_t *model_pose = (uint8_t *)(uintptr_t)load_u64(pose + 0x18u);
            const int32_t parent = parents[child];
            const uint8_t *pm = model_pose + (size_t)(int64_t)parent * 48u;
            const uint8_t *cl = local_pose + (size_t)(int64_t)child * 48u;
            uint8_t *cm = model_pose + (size_t)(int64_t)child * 48u;

            const HkVec4 pm_p = hk_vec4_load(pm + 0x00u);
            const HkVec4 pm_q = hk_vec4_load(pm + 0x10u);
            const HkVec4 pm_s = hk_vec4_load(pm + 0x20u);
            const HkVec4 cl_p = hk_vec4_load(cl + 0x00u);
            const HkVec4 cl_q = hk_vec4_load(cl + 0x10u);
            const HkVec4 cl_s = hk_vec4_load(cl + 0x20u);

            hk_vec4_store(cm + 0x00u, pm_p + hk_rot_dir_vec(pm_q, cl_p));
            hk_vec4_store(cm + 0x10u, hk_quat_mul_vec(pm_q, cl_q));
            hk_vec4_store(cm + 0x20u, pm_s * cl_s);

            bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
            bone_flags[child] &= ~0xau;
        }
    }

    return (uint8_t *)(uintptr_t)load_u64(pose + 0x18u) + (size_t)(int64_t)bone_idx * 48u;
}

static ABI void *native_pose_calc_model(void *pose, int32_t bone_idx) {
    return pose_calc_model_core((uint8_t *)pose, bone_idx);
}

static void native_pose_calc_model_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uintptr_t)pose_calc_model_core((uint8_t *)(uintptr_t)regs->r[7],
                                                 (int32_t)regs->r[6]);
    regs->rip = pop_ret_rc(regs);
}

/* 0x06c5570: hkaPose::accessBoneModelSpace(pose, bone_idx, mode).
 * Inlines both 0x043c300 (hk_rot_inv_dir_vec) and 0x06c4aa0 (pose_calc_model_core). */
static uint8_t *pose_access_model_core(uint8_t *pose, int32_t bone_idx, int32_t mode) {
    const uint8_t *skel = (const uint8_t *)(uintptr_t)load_u64(pose + 0x00u);
    const int32_t num_bones = load_i32(skel + 0x30u);

    if (mode != 0) {
        uint32_t *bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
        bone_flags[bone_idx] |= 4u;
        if (bone_idx + 1 < num_bones) {
            for (int32_t i = bone_idx + 1; i < num_bones; ++i) {
                const uint8_t *sk = (const uint8_t *)(uintptr_t)load_u64(pose + 0x00u);
                const int16_t *parents = (const int16_t *)(uintptr_t)load_u64(sk + 0x18u);
                const int32_t parent = parents[i];
                if (parent == -1) continue;

                bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
                const uint32_t pflags = bone_flags[parent];
                if ((pflags & 4u) == 0u) continue;

                uint32_t cflags = bone_flags[i];
                if ((cflags & 1u) != 0u) {
                    const uint8_t *pm = ((pflags & 2u) != 0u)
                        ? pose_calc_model_core(pose, parent)
                        : ((const uint8_t *)(uintptr_t)load_u64(pose + 0x18u) +
                           (size_t)(int64_t)parent * 48u);
                    const uint8_t *model_pose = (const uint8_t *)(uintptr_t)load_u64(pose + 0x18u);
                    uint8_t *local_pose = (uint8_t *)(uintptr_t)load_u64(pose + 0x08u);
                    const size_t coff = (size_t)(int64_t)i * 48u;

                    const HkVec4 pm_p = hk_vec4_load(pm + 0x00u);
                    const HkVec4 pm_q = hk_vec4_load(pm + 0x10u);
                    const HkVec4 pm_s = hk_vec4_load(pm + 0x20u);

                    const HkVec4 neg_all = {-0.0f, -0.0f, -0.0f, -0.0f};
                    const HkVec4 inv_p_pos = (HkVec4)((uint32_t __attribute__((vector_size(16))))hk_rot_inv_dir_vec(pm_q, pm_p) ^
                                                      (uint32_t __attribute__((vector_size(16))))neg_all);
                    const uint32_t __attribute__((vector_size(16))) q_mask = {
                        0x80000000u, 0x80000000u, 0x80000000u, 0x00000000u};
                    const HkVec4 inv_q = (HkVec4)((uint32_t __attribute__((vector_size(16))))pm_q ^ q_mask);
                    const HkVec4 inv_s = {sse_rcp_nr(pm_s[0]), sse_rcp_nr(pm_s[1]),
                                          sse_rcp_nr(pm_s[2]), 0.0f};

                    const HkVec4 cm_p = hk_vec4_load(model_pose + coff + 0x00u);
                    const HkVec4 cm_q = hk_vec4_load(model_pose + coff + 0x10u);
                    const HkVec4 cm_s = hk_vec4_load(model_pose + coff + 0x20u);

                    hk_vec4_store(local_pose + coff + 0x00u, inv_p_pos + hk_rot_dir_vec(inv_q, cm_p));
                    hk_vec4_store(local_pose + coff + 0x10u, hk_quat_mul_vec(inv_q, cm_q));
                    hk_vec4_store(local_pose + coff + 0x20u, cm_s * inv_s);

                    bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
                    bone_flags[i] &= ~1u;
                    cflags = bone_flags[i];
                }
                bone_flags[i] = cflags | 4u;
                pose[0x38u] = 0u;
            }
            bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
            for (int32_t i = bone_idx + 1; i < num_bones; ++i) {
                const uint32_t f = bone_flags[i];
                if ((f & 4u) != 0u) {
                    bone_flags[i] = (f & ~6u) | 2u;
                }
            }
        }
    } else if (bone_idx + 1 < num_bones) {
        for (int32_t i = bone_idx + 1; i < num_bones; ++i) {
            const uint8_t *sk = (const uint8_t *)(uintptr_t)load_u64(pose + 0x00u);
            const int16_t *parents = (const int16_t *)(uintptr_t)load_u64(sk + 0x18u);
            if ((int32_t)parents[i] == bone_idx) {
                uint32_t *bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
                if ((bone_flags[i] & 2u) != 0u) {
                    pose_calc_model_core(pose, i);
                    bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
                }
                bone_flags[i] = 1u;
                pose[0x39u] = 0u;
            }
        }
    }

    uint32_t *bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
    if ((bone_flags[bone_idx] & 2u) != 0u) {
        pose_calc_model_core(pose, bone_idx);
        bone_flags = (uint32_t *)(uintptr_t)load_u64(pose + 0x28u);
    }
    bone_flags[bone_idx] = 1u;
    pose[0x39u] = 0u;
    return (uint8_t *)(uintptr_t)load_u64(pose + 0x18u) + (size_t)(int64_t)bone_idx * 48u;
}

static ABI void *native_pose_access_model(void *pose, int32_t bone_idx, int32_t mode) {
    return pose_access_model_core((uint8_t *)pose, bone_idx, mode);
}

static void native_pose_access_model_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uintptr_t)pose_access_model_core((uint8_t *)(uintptr_t)regs->r[7],
                                                    (int32_t)regs->r[6],
                                                    (int32_t)regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

/* 0x11c92e0: Havok narrowphase contact loop with optional virtual listener callback.
 * Matches exact SSE operation order (vdpps 0x7f, vrsqrtps with/without NR, NaN scrub,
 * vminps, vblendvps, and unaligned +0x0c 3-float loads/stores). */
static inline HkVec4 hk_load_xyz_zero_w(const uint8_t *p) {
    return (HkVec4){load_f32(p + 0x00u), load_f32(p + 0x04u), load_f32(p + 0x08u), 0.0f};
}

static inline void hk_store_xyz(uint8_t *p, HkVec4 v) {
    const float x = v[0], y = v[1], z = v[2];
    memcpy(p + 0x00u, &x, 4u);
    memcpy(p + 0x04u, &y, 4u);
    memcpy(p + 0x08u, &z, 4u);
}

static inline HkVec4 hk_scrub_nan(HkVec4 v) {
    return (HkVec4){isnan(v[0]) ? 0.0f : v[0], isnan(v[1]) ? 0.0f : v[1],
                    isnan(v[2]) ? 0.0f : v[2], isnan(v[3]) ? 0.0f : v[3]};
}

static inline HkVec4 hk_vec4_vmin(HkVec4 a, HkVec4 b) {
    return (HkVec4){(a[0] < b[0]) ? a[0] : b[0], (a[1] < b[1]) ? a[1] : b[1],
                    (a[2] < b[2]) ? a[2] : b[2], (a[3] < b[3]) ? a[3] : b[3]};
}

static inline HkVec4 hk_vec4_bcast(float x) {
    return (HkVec4){x, x, x, x};
}

static inline float hk_safe_rsqrt_nr(float d) {
    if (d <= 0.0f) return 0.0f;
    const float r = 1.0f / sqrtf(d);
    return (0.5f * r) * (3.0f - (d * (r * r)));
}

static inline HkVec4 hk_clamp_len_nr(HkVec4 v, float max_len) {
    const HkVec4 clean = hk_scrub_nan(v);
    const float dot = hk_vec4_dot3_bcast(clean, clean)[0];
    const float inv = hk_safe_rsqrt_nr(dot);
    const float cur_len = inv * dot;
    if (max_len < cur_len) {
        return clean * hk_vec4_bcast(inv * max_len);
    }
    return clean;
}

static void narrowphase_loop_core(BbCpu *cpu, uint8_t *ctx, uint8_t *out_arr,
                                  uint8_t *in_arr, int32_t count,
                                  const uint8_t *params, const uint8_t *materials) {
    if (count <= 0) return;

    const HkVec4 p_40 = hk_vec4_load(params + 0x40u);
    const HkVec4 p_d0 = hk_vec4_load(params + 0xd0u);
    const HkVec4 p_f0 = hk_vec4_load(params + 0xf0u);

    for (int32_t i = 0; i < count; ++i) {
        const HkVec4 d0 = hk_vec4_load(out_arr + 0x00u);
        const HkVec4 d1 = hk_load_xyz_zero_w(out_arr + 0x0cu);
        const HkVec4 b0 = hk_vec4_load(in_arr + 0x00u);
        const HkVec4 b1 = hk_load_xyz_zero_w(in_arr + 0x0cu);

        const HkVec4 diff0 = d0 - b0;
        HkVec4 diff1 = d1 - b1;
        const size_t mat_off = (size_t)load_u16(in_arr + 0x1cu) << 6;
        const uint8_t *mat = materials + mat_off;

        const float dot0 = hk_vec4_dot3_bcast(diff0, diff0)[0];
        const float inv0 = sse_safe_rsqrt(dot0);
        const float len0 = inv0 * dot0;
        const HkVec4 dir0 = diff0 * hk_vec4_bcast(inv0);

        const HkVec4 scale24 = hk_vec4_bcast(load_f32(mat + 0x24u)) * p_40;
        const HkVec4 vlen0 = hk_vec4_bcast(len0);
        const HkVec4 clamped = hk_vec4_vmin(scale24, vlen0);
        const HkVec4 scaled_dir0 = (vlen0 - clamped) * dir0;

        const float thr20 = load_f32(mat + 0x20u);
        HkVec4 r0 = (thr20 < len0) ? diff0 : scaled_dir0;

        const float lim10 = load_f32(mat + 0x10u);
        if (dot0 > (lim10 * lim10)) {
            r0 = hk_clamp_len_nr(r0, lim10);
        }

        const float lim14 = load_f32(mat + 0x14u);
        const float b_lim = hk_bits_f32((uint32_t)load_u16(in_arr + 0x1eu) << 16);
        const float max_lim1 = (lim14 < b_lim) ? lim14 : b_lim;
        const float dot1 = hk_vec4_dot3_bcast(diff1, diff1)[0];
        if (dot1 > (max_lim1 * max_lim1)) {
            diff1 = hk_clamp_len_nr(diff1, max_lim1);
        }

        const HkVec4 new_b0 = b0 + (p_f0 * r0);
        const HkVec4 new_b1 = b1 + (p_f0 * diff1);
        hk_vec4_store(in_arr + 0x00u, new_b0);
        hk_store_xyz(in_arr + 0x0cu, new_b1);

        _Alignas(16) uint8_t local_vec[16];
        hk_vec4_store(local_vec, p_d0 * hk_vec4_bcast(load_f32(mat + 0x08u)));

        if (ctx != NULL) {
            const uint8_t *obj = (const uint8_t *)(uintptr_t)load_u64(ctx + 0x30u);
            const uint32_t mat_mask = load_u32(mat + 0x04u);
            if ((mat_mask & load_u32(obj + 0x440u)) != 0u) {
                const int32_t num_listeners = load_i32(obj + 0x444u);
                const uint8_t *entry = obj + 0x450u;
                for (int32_t k = 0; k < num_listeners; ++k) {
                    if ((mat_mask & load_u32(entry - 0x08u)) != 0u) {
                        const uint64_t listener = load_u64(entry);
                        const uint64_t vtable = load_u64((const uint8_t *)(uintptr_t)listener);
                        const uint64_t fn = load_u64((const uint8_t *)(uintptr_t)(vtable + 0x60u));
                        const uint32_t elem_id = load_u32(in_arr + 0x18u);
                        const uint64_t args[4] = {
                            listener,
                            (uintptr_t)ctx,
                            (uint64_t)elem_id,
                            (uintptr_t)local_vec,
                        };
                        if (cpu != NULL) {
                            bbcpu_call_abi_cpu(cpu, fn, 4, args);
                        } else {
                            bbcpu_call_abi(fn, 4, args);
                        }
                    }
                    entry += 0x10u;
                }
            }
        }

        const HkVec4 lv = hk_vec4_load(local_vec);
        const HkVec4 out0 = (r0 + new_b0) + lv;
        const HkVec4 out1 = diff1 + new_b1;
        const HkVec4 packed0 = {out0[0], out0[1], out0[2], out1[0]};
        hk_vec4_store(out_arr + 0x00u, packed0);
        const float out1_y = out1[1], out1_z = out1[2];
        memcpy(out_arr + 0x10u, &out1_y, 4u);
        memcpy(out_arr + 0x14u, &out1_z, 4u);

        out_arr += 0x20u;
        in_arr += 0x20u;
    }
}

static ABI void native_narrowphase_loop(void *ctx, uint64_t unused_rsi, void *out_arr,
                                        void *in_arr, int32_t count, const void *params,
                                        const void *materials) {
    (void)unused_rsi;
    narrowphase_loop_core(NULL, (uint8_t *)ctx, (uint8_t *)out_arr, (uint8_t *)in_arr,
                          count, (const uint8_t *)params, (const uint8_t *)materials);
}

static void native_narrowphase_loop_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    /* Read 7th stack argument BEFORE popping return address. */
    const uint8_t *materials = (const uint8_t *)(uintptr_t)load_u64(
        (const uint8_t *)(uintptr_t)(regs->r[4] + 8u));
    narrowphase_loop_core(cpu,
                          (uint8_t *)(uintptr_t)regs->r[7],
                          (uint8_t *)(uintptr_t)regs->r[2],
                          (uint8_t *)(uintptr_t)regs->r[1],
                          (int32_t)regs->r[8],
                          (const uint8_t *)(uintptr_t)regs->r[9],
                          materials);
    regs->rip = pop_ret_rc(regs);
}

typedef float ClothVec __attribute__((vector_size(16)));

static inline ClothVec cloth_cross(ClothVec a, ClothVec b) {
    ClothVec c = a * __builtin_shufflevector(b, b, 1, 2, 0, 3) -
                 __builtin_shufflevector(a, a, 1, 2, 0, 3) * b;
    return __builtin_shufflevector(c, c, 1, 2, 0, 3);
}

static inline float cloth_dot(ClothVec a, ClothVec b) {
    const ClothVec p = a * b;
    return (p[0] + p[1]) + (p[2] + 0.0f);
}

/* Match bbcpu VRSQRTPS (division by sqrt) before the guest's explicit
 * Newton step. The side normal uses the unrefined estimate. */
static inline float cloth_inverse_length(float d) {
    if (d <= 0.0f) return 0.0f;
    const float r = 1.0f / sqrtf(d);
    return (0.5f * r) * (3.0f - d * (r * r));
}

static ABI float *native_capsule(const uint8_t *shape, const ClothVec *vertices,
                                 uint64_t unused2, uint64_t unused3, ClothVec *points,
                                 ClothVec *normals, float *distances) {
    (void)unused2;
    (void)unused3;
    ClothVec origin, axis, span, offset, slope, radial[4], along, squared, result;
    memcpy(&origin, shape + 0x30, 16);
    memcpy(&axis, shape + 0x40, 16);
    memcpy(&span, shape + 0x50, 16);
    memcpy(&offset, shape + 0x60, 16);
    memcpy(&slope, shape + 0x70, 16);
    for (int i = 0; i < 4; ++i) {
        ClothVec delta = vertices[i] - origin;
        along[i] = cloth_dot(delta, axis);
        radial[i] = cloth_cross(axis, cloth_cross(delta, axis));
        squared[i] = cloth_dot(radial[i], radial[i]);
    }
    /* The bias is in writable guest data. */
    ClothVec bias = {0x1p-23f, 0x1p-23f, 0x1p-23f, 0x1p-23f};
    if (g_image_base) memcpy(&bias, (const void *)(g_image_base + 0x5119590), 16);
    squared += bias;
#if BB_HAVOK_NEON
    const ClothVec r = vdivq_f32(vdupq_n_f32(1), vsqrtq_f32(squared));
    const ClothVec refined = (r * 0.5f) * (3.0f - (r * r) * squared);
    ClothVec inv = vbslq_f32(vclezq_f32(squared), vdupq_n_f32(0), refined);
#else
    ClothVec inv;
    for (int i = 0; i < 4; ++i) inv[i] = cloth_inverse_length(squared[i]);
#endif
    const ClothVec length = squared * inv;
    const ClothVec low = length * slope + offset, high = low + span;
    const float scale = load_f32(shape + 0x90);
    const ClothVec side = scale * (length - along * load_f32(shape + 0x98));
    for (int i = 0; i < 4; ++i) {
        const int first = along[i] < low[i];
        if (first || high[i] < along[i]) {
            ClothVec center;
            memcpy(&center, shape + (first ? 0x10 : 0x20), 16);
            const float radius = load_f32(shape + (first ? 0x80 : 0x84));
            ClothVec delta = vertices[i] - center;
            float d = cloth_dot(delta, delta), norm = cloth_inverse_length(d);
            ClothVec normal = delta * norm;
            points[i] = center + radius * normal;
            normals[i] = normal;
            result[i] = d * norm - radius;
        } else {
            ClothVec normal = (radial[i] * inv[i]) * scale - axis * load_f32(shape + 0x94);
            normal *= sse_safe_rsqrt(cloth_dot(normal, normal));
            normals[i] = normal;
            points[i] = vertices[i] - side[i] * normal;
            result[i] = side[i];
        }
    }
    memcpy(distances, &result, 16);
    return distances;
}

static void native_capsule_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uintptr_t)native_capsule((const uint8_t *)regs->r[7],
        (const ClothVec *)regs->r[6], regs->r[2], regs->r[1], (ClothVec *)regs->r[8],
        (ClothVec *)regs->r[9], (float *)load_u64((const uint8_t *)regs->r[4] + 8));
    regs->rip = pop_ret_rc(regs);
}

/* Forward 16-byte copies preserve the leaf's behavior on overlapping ranges. */
static void pose_copy(uint8_t *dst, const uint8_t *src, int count) {
    for (int64_t i = 0; i < (int64_t)count * 48; i += 16) {
        uint8_t tmp[16];
        memcpy(tmp, src + i, 16);
        memcpy(dst + i, tmp, 16);
    }
}

static void weight_copy(float *dst, const float *src, int count) {
    for (int i = 0; i < count; ++i) dst[i] = src[i];
}

/* 0x969cd0: VUCOMISS/JNE treats unordered like equal, including the
 * extra weight at index count that suppresses the entire fill. */
static void pose_fill(int count, uint8_t *dst, const float *weights, const uint8_t *ref) {
    static const float identity[12] = {0,0,0,0, 0,0,0,1, 1,1,1,1};
    if (islessgreater(weights[count], 0.0f)) return;
    for (int i = 0; i < count; ++i) {
        if (!islessgreater(weights[i], 0.0f))
            pose_copy(dst + 48LL*i, ref ? ref + 48LL*i : (const uint8_t *)identity, 1);
    }
}

static ABI void native_partition_pose(const uint8_t *src, int32_t count, const float *weights,
                                      const uint8_t *skel, const uint8_t *mask, uint8_t *dst,
                                      int32_t bones, float *out, uint8_t fill) {
    if (bones >= 0) memset(out, 0, ((size_t)bones + 1) * sizeof(float));
    const int partitions = load_i16(mask + 0x26);
    if (partitions > 0) {
        int used = 0;
        for (int i = 0; i < partitions && used < count; ++i) {
            if (!(load_u32(mask + 0x20 + 4*(i >> 5)) & (1u << (i & 31)))) continue;
            const uint8_t *part = (const uint8_t *)load_u64(skel + 0x78) + 16*i;
            const int start = load_i16(part + 8);
            if (start >= bones) continue;
            int n = load_i16(part + 10);
            if (n > (int16_t)(count - used)) n = (int16_t)(count - used);
            if (n <= 0) continue;
            pose_copy(dst + 48LL*start, src + 48LL*used, n);
            weight_copy(out + start, weights + used, n);
            used += n;
        }
        if (fill) pose_fill(bones, dst, out, (const uint8_t *)load_u64(skel + 0x38));
    } else {
        pose_copy(dst, src, count);
        weight_copy(out, weights, count);
        /* Unpartitioned input tests the source sentinel, then appends
         * reference transforms with unit weights regardless of fill. */
        if (fill) pose_fill(count, dst, weights, (const uint8_t *)load_u64(skel + 0x38));
        if (bones > count) {
            const uint8_t *ref = (const uint8_t *)load_u64(skel + 0x38);
            pose_copy(dst + 48LL*count, ref + 48LL*count, bones - count);
            for (int i = count; i < bones; ++i) out[i] = 1.0f;
        }
    }
}

static void native_partition_pose_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const uint8_t *sp = (const uint8_t *)regs->r[4];
    native_partition_pose((const uint8_t *)regs->r[7], (int32_t)regs->r[6],
        (const float *)regs->r[2], (const uint8_t *)regs->r[1], (const uint8_t *)regs->r[8],
        (uint8_t *)regs->r[9], load_i32(sp + 8), (float *)load_u64(sp + 16), sp[24]);
    regs->rip = pop_ret_rc(regs);
}

static uint8_t *intern_core(BbCpu *cpu, uint8_t *table, const uint8_t *ctx, uint8_t *entry,
                            const void *key, uint64_t len, uint32_t hash) {
    uint8_t *slots = (uint8_t *)load_u64(table);
    uint32_t mask = load_u32(table + 12);
    for (uint32_t i = hash;; ++i) {
        uint8_t *hit = (uint8_t *)load_u64(slots + 8ull*(i & mask));
        if (!hit) break;
        if (load_u32(hit + 16) != hash) continue;
        const uint64_t flags = load_u64(hit + 8);
        if ((flags & 0x3fffffffffffffffull) != len || (len && memcmp(key, hit + 20, len)))
            continue;
        const uint8_t *state = (const uint8_t *)load_u64(ctx + 16);
        if (load_u32(state + 0xb8) - 2u <= 2u && !(flags >> 63)) hit[0] |= 1;
        return hit;
    }
    if (load_u32(table + 8) + 1u > ((mask + 1u) >> 1)) {
        const uint64_t args[] = {(uintptr_t)table, (uintptr_t)ctx};
        bbcpu_call_abi_cpu(cpu, g_image_base + 0xa437b0, 2, args);
    }
    if (!entry) {
        const uint64_t args[] = {(uintptr_t)ctx, len + 0x1b, 0x1c};
        entry = (uint8_t *)bbcpu_call_abi_cpu(cpu, g_image_base + 0x25cca00, 3, args);
        store_u64(entry + 8, len);
        store_u32(entry + 16, hash);
        if (len) memcpy(entry + 20, key, len);
        entry[20 + len] = 0;
    }
    /* Growth may replace the array. Supplied entries carry their own hash. */
    store_u32(table + 8, load_u32(table + 8) + 1u);
    slots = (uint8_t *)load_u64(table);
    mask = load_u32(table + 12);
    uint32_t i = load_u32(entry + 16);
    while (load_u64(slots + 8ull*(i & mask))) ++i;
    store_u64(slots + 8ull*(i & mask), (uintptr_t)entry);
    return entry;
}

static ABI uint8_t *native_intern(uint8_t *table, const uint8_t *ctx, uint8_t *entry,
                                  const void *key, uint64_t len, uint32_t hash) {
    return intern_core(NULL, table, ctx, entry, key, len, hash);
}

static void native_intern_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uintptr_t)intern_core(cpu, (uint8_t *)regs->r[7], (const uint8_t *)regs->r[6],
        (uint8_t *)regs->r[2], (const void *)regs->r[1], regs->r[8], (uint32_t)regs->r[9]);
    regs->rip = pop_ret_rc(regs);
}

static int32_t hk_thread_mem_row(const uint8_t *self, int32_t nbytes) {
    if (nbytes <= 0x280) {
        const int32_t idx = (nbytes + 31) >> 5;
        return (int32_t)(int8_t)self[0x158 + idx];
    }
    const int32_t idx = (nbytes - 1) >> 10;
    return load_i32(self + 0x170 + (int64_t)idx * 4);
}

/* Exact equivalent of 0x0443080 (hkThreadMemory::deallocate). */
static void hk_deallocate_core(BbCpu *cpu, uint8_t *self, uint8_t *p, int32_t nbytes) {
    if (!p) return;
    if (nbytes > 0x2000) {
        const uint64_t mem = load_u64(self + 0x08);
        const uint64_t vt = load_u64((const uint8_t *)(uintptr_t)mem);
        const uint64_t fn = load_u64((const uint8_t *)(uintptr_t)(vt + 0x18));
        const uint64_t args[3] = {mem, (uint64_t)(uintptr_t)p, (uint64_t)(uint32_t)nbytes};
        bbcpu_call_abi_cpu(cpu, (uintptr_t)fn, 3, args);
        return;
    }
    const int32_t row = hk_thread_mem_row(self, nbytes);
    uint8_t *slot = self + 0x18 + (int64_t)row * 16;
    const int32_t cnt = load_i32(slot + 0x08);
    if (cnt < load_i32(self + 0x10)) {
        store_u32(slot + 0x08, (uint32_t)(cnt + 1));
        store_u64(p, load_u64(slot));
        store_u64(slot, (uint64_t)(uintptr_t)p);
        return;
    }
    const uint64_t args[3] = {(uint64_t)(uintptr_t)self, (uint64_t)(uint32_t)row,
                              (uint64_t)(uintptr_t)p};
    bbcpu_call_abi_cpu(cpu, g_image_base + 0x443cd0u, 3, args);
}

static ABI void native_hk_deallocate(uint8_t *self, uint8_t *p, int32_t nbytes) {
    hk_deallocate_core(NULL, self, p, nbytes);
}

static void native_hk_deallocate_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    hk_deallocate_core(cpu, (uint8_t *)(uintptr_t)regs->r[7],
                       (uint8_t *)(uintptr_t)regs->r[6], (int32_t)regs->r[2]);
    regs->rip = pop_ret_rc(regs);
}

/* Exact equivalent of 0x0442f30 (hkThreadMemory::allocate). */
static uint64_t hk_allocate_core(BbCpu *cpu, uint8_t *self, int32_t nbytes) {
    if (nbytes > 0x2000) {
        const uint64_t mem = load_u64(self + 0x08);
        const uint64_t vt = load_u64((const uint8_t *)(uintptr_t)mem);
        const uint64_t fn = load_u64((const uint8_t *)(uintptr_t)(vt + 0x10));
        const uint64_t args[2] = {mem, (uint64_t)(uint32_t)nbytes};
        return bbcpu_call_abi_cpu(cpu, (uintptr_t)fn, 2, args);
    }
    const int32_t row = hk_thread_mem_row(self, nbytes);
    uint8_t *slot = self + 0x18 + (int64_t)row * 16;
    const uint64_t head = load_u64(slot);
    if (head != 0u) {
        store_u32(slot + 0x08, (uint32_t)(load_i32(slot + 0x08) - 1));
        store_u64(slot, load_u64((const uint8_t *)(uintptr_t)head));
        return head;
    }
    const int32_t max_num = load_i32(self + 0x10);
    if (max_num <= 0) {
        const uint64_t mem = load_u64(self + 0x08);
        const uint64_t vt = load_u64((const uint8_t *)(uintptr_t)mem);
        const uint64_t fn = load_u64((const uint8_t *)(uintptr_t)(vt + 0x10));
        const uint32_t row_sz = load_u32(self + 0x118 + (int64_t)row * 4);
        const uint64_t args[2] = {mem, (uint64_t)row_sz};
        return bbcpu_call_abi_cpu(cpu, (uintptr_t)fn, 2, args);
    }
    const int32_t batch = (max_num < 5) ? max_num : 4;
    const uint64_t mem = load_u64(self + 0x08);
    const uint64_t vt = load_u64((const uint8_t *)(uintptr_t)mem);
    const uint64_t fn = load_u64((const uint8_t *)(uintptr_t)(vt + 0x38));
    const uint32_t row_sz = load_u32(self + 0x118 + (int64_t)row * 4);

    _Alignas(16) uint64_t local_buf[4] = {0, 0, 0, 0};
    uint64_t *buf = local_buf;
    uint64_t saved_rsp = 0;
    if (cpu != NULL) {
        BbGuestRegs *r = bbcpu_rc_regs(cpu);
        saved_rsp = r->r[4];
        r->r[4] = saved_rsp - 32u;
        buf = (uint64_t *)(uintptr_t)r->r[4];
        memset(buf, 0, 32u);
    }
    const uint64_t args[4] = {mem, (uint64_t)(uintptr_t)buf, (uint64_t)(uint32_t)batch,
                              (uint64_t)row_sz};
    bbcpu_call_abi_cpu(cpu, (uintptr_t)fn, 4, args);
    uint64_t ret = buf[0];
    uint64_t extra_ptrs[3] = {buf[1], buf[2], buf[3]};
    if (cpu != NULL) {
        bbcpu_rc_regs(cpu)->r[4] = saved_rsp;
    }
    if (batch >= 2) {
        uint64_t next = load_u64(slot);
        for (int32_t k = 1; k < batch; ++k) {
            const uint64_t p = extra_ptrs[k - 1];
            if (p == 0u) continue;
            store_u32(slot + 0x08, (uint32_t)(load_i32(slot + 0x08) + 1));
            store_u64((uint8_t *)(uintptr_t)p, next);
            store_u64(slot, p);
            next = p;
        }
    }
    return ret;
}

static ABI uint64_t native_hk_allocate(uint8_t *self, int32_t nbytes) {
    return hk_allocate_core(NULL, self, nbytes);
}

static void native_hk_allocate_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = hk_allocate_core(cpu, (uint8_t *)(uintptr_t)regs->r[7], (int32_t)regs->r[6]);
    regs->rip = pop_ret_rc(regs);
}

static int install_one(uint64_t image_base, uint32_t offset, uint32_t size,
                       uint64_t patched_hash, uint64_t raw_hash,
                       const void *native_fn, BbNativeRc rc_fn) {
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + offset);
    const uint64_t h = fnv1a_64(code, size);
    if (h != patched_hash && h != raw_hash) return 0;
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

void runtime_havok_native_load(uint64_t image_base) {
    if (!havok_native_enabled()) return;
    g_image_base = image_base;

    const uint64_t capsule_hash = 0x79a331a94437e04cull;
    const uint64_t pose_hash = 0xb2e8921775f08f91ull;
    const uint64_t intern_hash = 0x919b173268b0342dull;
    const int cap = install_one(image_base, 0x746d20, 0x67b, capsule_hash, capsule_hash,
                                 (const void *)native_capsule, native_capsule_rc);
    const int pose = fnv1a_64((const uint8_t *)(image_base + 0x969cd0), 0xb1) ==
                         0x03228eef1ec4d6fcull &&
        install_one(image_base, 0x95d800, 0x56f, pose_hash, pose_hash,
                    (const void *)native_partition_pose, native_partition_pose_rc);
    const int intern = install_one(image_base, 0xa433a0, 0x193, intern_hash, intern_hash,
                                    (const void *)native_intern, native_intern_rc);
    if (!cap) printf("Havok native: unexpected capsule code, left to the game\n");
    if (!pose) printf("Havok native: unexpected partition pose or fill code, left to the game\n");
    if (!intern) printf("Havok native: unexpected intern code, left to the game\n");
    const int qs = install_one(image_base, QS_TRANSFORM_TO_MATRIX_OFFSET,
                               QS_TRANSFORM_TO_MATRIX_SIZE,
                               QS_TRANSFORM_TO_MATRIX_FNV1A, QS_TRANSFORM_TO_MATRIX_FNV1A,
                               (const void *)native_qs_transform_to_matrix,
                               native_qs_transform_to_matrix_rc);
    const int qu = install_one(image_base, QUAT_UNPACK40_OFFSET, QUAT_UNPACK40_SIZE,
                               QUAT_UNPACK40_FNV1A, QUAT_UNPACK40_FNV1A,
                               (const void *)native_quat_unpack40,
                               native_quat_unpack40_rc);
    const int bs = install_one(image_base, SOLVE_BEND_STIFFNESS_OFFSET,
                               SOLVE_BEND_STIFFNESS_SIZE,
                               SOLVE_BEND_STIFFNESS_FNV1A, SOLVE_BEND_STIFFNESS_FNV1A,
                               (const void *)native_solve_bend_stiffness,
                               native_solve_bend_stiffness_rc);
    const int sl = install_one(image_base, SOLVE_LINKS_OFFSET, SOLVE_LINKS_SIZE,
                               SOLVE_LINKS_FNV1A_PATCHED, SOLVE_LINKS_FNV1A_RAW,
                               (const void *)native_solve_links,
                               native_solve_links_rc);
    const int sb = install_one(image_base, SOLVE_BEND_LINKS_OFFSET, SOLVE_BEND_LINKS_SIZE,
                               SOLVE_BEND_LINKS_FNV1A_PATCHED, SOLVE_BEND_LINKS_FNV1A_RAW,
                               (const void *)native_solve_bend_links,
                               native_solve_bend_links_rc);
    const int md = install_one(image_base, MESH_DEFORM_OFFSET, MESH_DEFORM_SIZE,
                               MESH_DEFORM_FNV1A_PATCHED, MESH_DEFORM_FNV1A_RAW,
                               (const void *)native_mesh_deform,
                               native_mesh_deform_rc);
    const int un = install_one(image_base, UPDATE_SIM_NORMALS_OFFSET, UPDATE_SIM_NORMALS_SIZE,
                               UPDATE_SIM_NORMALS_FNV1A_PATCHED, UPDATE_SIM_NORMALS_FNV1A_RAW,
                               (const void *)native_update_sim_normals,
                               native_update_sim_normals_rc);
    const int sv = install_one(image_base, SPLINE_SAMPLE_VEC_OFFSET, SPLINE_SAMPLE_VEC_SIZE,
                               SPLINE_SAMPLE_VEC_FNV1A_PATCHED, SPLINE_SAMPLE_VEC_FNV1A_RAW,
                               (const void *)native_spline_sample_vec,
                               native_spline_sample_vec_rc);
    const int sr = install_one(image_base, SPLINE_SAMPLE_ROT_OFFSET, SPLINE_SAMPLE_ROT_SIZE,
                               SPLINE_SAMPLE_ROT_FNV1A_PATCHED, SPLINE_SAMPLE_ROT_FNV1A_RAW,
                               (const void *)native_spline_sample_rot,
                               native_spline_sample_rot_rc);
    const int tf0 = install_one(image_base, BUILD_TRI_XFORM_NORM_OFFSET,
                                BUILD_TRI_XFORM_NORM_SIZE,
                                BUILD_TRI_XFORM_NORM_FNV1A_PATCHED,
                                BUILD_TRI_XFORM_NORM_FNV1A_RAW,
                                (const void *)native_build_tri_xform_norm,
                                native_build_tri_xform_norm_rc);
    const int tf2 = install_one(image_base, BUILD_TRI_XFORM_RCP_OFFSET,
                                BUILD_TRI_XFORM_RCP_SIZE,
                                BUILD_TRI_XFORM_RCP_FNV1A_PATCHED,
                                BUILD_TRI_XFORM_RCP_FNV1A_RAW,
                                (const void *)native_build_tri_xform_rcp,
                                native_build_tri_xform_rcp_rc);
    const int tf1 = install_one(image_base, BUILD_TRI_XFORM_RAW_OFFSET,
                                BUILD_TRI_XFORM_RAW_SIZE,
                                BUILD_TRI_XFORM_RAW_FNV1A_PATCHED,
                                BUILD_TRI_XFORM_RAW_FNV1A_RAW,
                                (const void *)native_build_tri_xform_raw,
                                native_build_tri_xform_raw_rc);
    const int cv = install_one(image_base, CONVEX_CLOSEST_VERT_OFFSET,
                               CONVEX_CLOSEST_VERT_SIZE,
                               CONVEX_CLOSEST_VERT_FNV1A, CONVEX_CLOSEST_VERT_FNV1A,
                               (const void *)native_convex_closest_vertex,
                               native_convex_closest_vertex_rc);
    const int ga = install_one(image_base, CONVEX_GET_AABB_OFFSET,
                               CONVEX_GET_AABB_SIZE,
                               CONVEX_GET_AABB_FNV1A, CONVEX_GET_AABB_FNV1A,
                               (const void *)native_convex_get_aabb,
                               native_convex_get_aabb_rc);
    const int rq = install_one(image_base, ROT_FROM_QUAT_OFFSET, ROT_FROM_QUAT_SIZE,
                               ROT_FROM_QUAT_FNV1A, ROT_FROM_QUAT_FNV1A,
                               (const void *)native_rot_from_quat,
                               native_rot_from_quat_rc);
    const int m3 = install_one(image_base, MAT3_MUL_OFFSET, MAT3_MUL_SIZE,
                               MAT3_MUL_FNV1A, MAT3_MUL_FNV1A,
                               (const void *)native_mat3_mul,
                               native_mat3_mul_rc);
    const int m4 = install_one(image_base, MAT4_SET_TRANSFORM_OFFSET, MAT4_SET_TRANSFORM_SIZE,
                               MAT4_SET_TRANSFORM_FNV1A, MAT4_SET_TRANSFORM_FNV1A,
                               (const void *)native_mat4_set_transform,
                               native_mat4_set_transform_rc);
    const int oc = install_one(image_base, OUTPUT_CONV_OFFSET, OUTPUT_CONV_SIZE,
                               OUTPUT_CONV_FNV1A_PATCHED, OUTPUT_CONV_FNV1A_RAW,
                               (const void *)native_output_conversion,
                               native_output_conversion_rc);
    const int ic = install_one(image_base, INPUT_CONV_OFFSET, INPUT_CONV_SIZE,
                               INPUT_CONV_FNV1A_PATCHED, INPUT_CONV_FNV1A_RAW,
                               (const void *)native_input_conversion,
                               native_input_conversion_rc);
    const int ti = install_one(image_base, SOLVE_TRI_IMPULSES_OFFSET, SOLVE_TRI_IMPULSES_SIZE,
                               SOLVE_TRI_IMPULSES_FNV1A, SOLVE_TRI_IMPULSES_FNV1A,
                               (const void *)native_solve_tri_impulses,
                               native_solve_tri_impulses_rc);
    const int ssl = install_one(image_base, SOLVE_STRETCH_LINKS_OFFSET, SOLVE_STRETCH_LINKS_SIZE,
                                SOLVE_STRETCH_LINKS_FNV1A_PATCHED, SOLVE_STRETCH_LINKS_FNV1A_RAW,
                                (const void *)native_solve_stretch_links,
                                native_solve_stretch_links_rc);
    const int mc = install_one(image_base, MEM_CLEAR16_OFFSET, MEM_CLEAR16_SIZE,
                               MEM_CLEAR16_FNV1A, MEM_CLEAR16_FNV1A,
                               (const void *)native_mem_clear16,
                               native_mem_clear16_rc);
    const int sm = install_one(image_base, STRING_MAP_GET_OFFSET, STRING_MAP_GET_SIZE,
                               STRING_MAP_GET_FNV1A, STRING_MAP_GET_FNV1A,
                               (const void *)native_string_map_get,
                               native_string_map_get_rc);
    const int am = install_one(image_base, AABB_U16_MID_OFFSET, AABB_U16_MID_SIZE,
                               AABB_U16_MID_FNV1A, AABB_U16_MID_FNV1A,
                               (const void *)native_aabb_u16_mid_minmax,
                               native_aabb_u16_mid_minmax_rc);
    const int amm = install_one(image_base, AABB_S16_MINMAX_OFFSET, AABB_S16_MINMAX_SIZE,
                                AABB_S16_MINMAX_FNV1A, AABB_S16_MINMAX_FNV1A,
                                (const void *)native_aabb_s16_minmax,
                                native_aabb_s16_minmax_rc);
    const int ass = install_one(image_base, AXIS_SWEEP_SELF_OFFSET, AXIS_SWEEP_SELF_SIZE,
                                AXIS_SWEEP_SELF_FNV1A, AXIS_SWEEP_SELF_FNV1A,
                                (const void *)native_axis_sweep_self,
                                native_axis_sweep_self_rc);
    const int ast = install_one(image_base, AXIS_SWEEP_TWO_OFFSET, AXIS_SWEEP_TWO_SIZE,
                                AXIS_SWEEP_TWO_FNV1A, AXIS_SWEEP_TWO_FNV1A,
                                (const void *)native_axis_sweep_two,
                                native_axis_sweep_two_rc);
    const int pmf = install_one(image_base, POINTER_MAP_FIND_OFFSET, POINTER_MAP_FIND_SIZE,
                                POINTER_MAP_FIND_FNV1A, POINTER_MAP_FIND_FNV1A,
                                (const void *)native_pointer_map_find,
                                native_pointer_map_find_rc);
    const int qaa = install_one(image_base, QUAT_SET_AXIS_ANGLE_OFFSET, QUAT_SET_AXIS_ANGLE_SIZE,
                                QUAT_SET_AXIS_ANGLE_FNV1A, QUAT_SET_AXIS_ANGLE_FNV1A,
                                (const void *)native_quat_set_axis_angle,
                                native_quat_set_axis_angle_rc);
    const int rtp = install_one(image_base, POSE_RESET_TO_POSE_OFFSET, POSE_RESET_TO_POSE_SIZE,
                                POSE_RESET_TO_POSE_FNV1A, POSE_RESET_TO_POSE_FNV1A,
                                (const void *)native_pose_reset_to_pose,
                                native_pose_reset_to_pose_rc);
    const int asp = install_one(image_base, AXIS_SWEEP_PREFILTER_OFFSET,
                                AXIS_SWEEP_PREFILTER_SIZE,
                                AXIS_SWEEP_PREFILTER_FNV1A, AXIS_SWEEP_PREFILTER_FNV1A,
                                (const void *)native_axis_sweep_prefilter,
                                native_axis_sweep_prefilter_rc);
    const int vri = install_one(image_base, VEC_ROT_INV_DIR_OFFSET, VEC_ROT_INV_DIR_SIZE,
                                VEC_ROT_INV_DIR_FNV1A, VEC_ROT_INV_DIR_FNV1A,
                                (const void *)native_vec_rot_inv_dir,
                                native_vec_rot_inv_dir_rc);
    const int pcm = install_one(image_base, POSE_CALC_MODEL_OFFSET, POSE_CALC_MODEL_SIZE,
                                POSE_CALC_MODEL_FNV1A, POSE_CALC_MODEL_FNV1A,
                                (const void *)native_pose_calc_model,
                                native_pose_calc_model_rc);
    const int pam = install_one(image_base, POSE_ACCESS_MODEL_OFFSET, POSE_ACCESS_MODEL_SIZE,
                                POSE_ACCESS_MODEL_FNV1A, POSE_ACCESS_MODEL_FNV1A,
                                (const void *)native_pose_access_model,
                                native_pose_access_model_rc);
    const int npl = install_one(image_base, NARROWPHASE_LOOP_OFFSET, NARROWPHASE_LOOP_SIZE,
                                NARROWPHASE_LOOP_FNV1A, NARROWPHASE_LOOP_FNV1A,
                                (const void *)native_narrowphase_loop,
                                native_narrowphase_loop_rc);
    const int hkd = install_one(image_base, 0x443080u, 0x79u,
                                0x52cecb79fcefa037ull, 0x52cecb79fcefa037ull,
                                (const void *)native_hk_deallocate,
                                native_hk_deallocate_rc);
    const int hka = install_one(image_base, 0x442f30u, 0x14bu,
                                0xd27a28b23fcca0b1ull, 0xd27a28b23fcca0b1ull,
                                (const void *)native_hk_allocate,
                                native_hk_allocate_rc);
    if (!qs) printf("Havok native: unexpected QsTransform::toMatrix (0x43d4d0), left to the game\n");
    if (!qu) printf("Havok native: unexpected Quat::unpack40 (0x6db9e0), left to the game\n");
    if (!bs) printf("Havok native: unexpected solveBendStiffness (0x7384f0), left to the game\n");
    if (!sl) printf("Havok native: unexpected solveLinks (0x7422b0), left to the game\n");
    if (!sb) printf("Havok native: unexpected solveBend (0x7464d0), left to the game\n");
    if (!md) printf("Havok native: unexpected meshDeform (0x76b150), left to the game\n");
    if (!un) printf("Havok native: unexpected updateNormals (0x76f040), left to the game\n");
    if (!sv) printf("Havok native: unexpected splineSampleVec (0x254d030), left to the game\n");
    if (!sr) printf("Havok native: unexpected splineSampleRot (0x254f070), left to the game\n");
    if (!tf0) printf("Havok native: unexpected buildTriXformNorm (0x2575d60), left to the game\n");
    if (!tf2) printf("Havok native: unexpected buildTriXformRcp (0x2575ff0), left to the game\n");
    if (!tf1) printf("Havok native: unexpected buildTriXformRaw (0x2576270), left to the game\n");
    if (!cv) printf("Havok native: unexpected convexClosestVert (0xb6bcb0), left to the game\n");
    if (!ga) printf("Havok native: unexpected convexGetAabb (0xb489f0), left to the game\n");
    if (!rq) printf("Havok native: unexpected rotFromQuat (0x429b00), left to the game\n");
    if (!m3) printf("Havok native: unexpected mat3Mul (0x44b9d0), left to the game\n");
    if (!m4) printf("Havok native: unexpected mat4SetTransform (0x43b7e0), left to the game\n");
    if (!oc) printf("Havok native: unexpected outputConv (0x7164b0), left to the game\n");
    if (!ic) printf("Havok native: unexpected inputConv (0x710100), left to the game\n");
    if (!ti) printf("Havok native: unexpected solveTriImpulses (0x772ea0), left to the game\n");
    if (!ssl) printf("Havok native: unexpected solveStretchLinks (0x71ac50), left to the game\n");
    if (!mc) printf("Havok native: unexpected memClear16 (0x446a00), left to the game\n");
    if (!sm) printf("Havok native: unexpected stringMapGet (0x24c5c40), left to the game\n");
    if (!am) printf("Havok native: unexpected aabbU16MidMinMax (0x11ff110), left to the game\n");
    if (!amm) printf("Havok native: unexpected aabbS16MinMax (0x11ff0c0), left to the game\n");
    if (!ass) printf("Havok native: unexpected axisSweepSelf (0x2b84930), left to the game\n");
    if (!ast) printf("Havok native: unexpected axisSweepTwo (0x2b840e0), left to the game\n");
    if (!pmf) printf("Havok native: unexpected pointerMapFind (0x24c7fe0), left to the game\n");
    if (!qaa) printf("Havok native: unexpected quatSetAxisAngle (0x448e80), left to the game\n");
    if (!rtp) printf("Havok native: unexpected poseResetToPose (0x6c49b0), left to the game\n");
    if (!asp) printf("Havok native: unexpected axisSweepPrefilter (0x2a37760), left to the game\n");
    if (!vri) printf("Havok native: unexpected vecRotInvDir (0x43c300), left to the game\n");
    if (!pcm) printf("Havok native: unexpected poseCalcModel (0x6c4aa0), left to the game\n");
    if (!pam) printf("Havok native: unexpected poseAccessModel (0x6c5570), left to the game\n");
    if (!npl) printf("Havok native: unexpected narrowphaseLoop (0x11c92e0), left to the game\n");
    if (!hkd) printf("Havok native: unexpected hkDeallocate (0x443080), left to the game\n");
    if (!hka) printf("Havok native: unexpected hkAllocate (0x442f30), left to the game\n");
    const int total = qs + qu + bs + sl + sb + md + un + sv + sr + tf0 + tf2 + tf1 + cv + ga +
                      rq + m3 + m4 + oc + ic + ti + ssl + mc + sm +
                      am + amm + ass + ast + pmf + qaa + rtp + asp + vri + pcm + pam + npl +
                      cap + pose + intern + hkd + hka;
    if (total > 0) {
        printf("Havok native: %d of 40 kernels enabled "
               "(qsToMat=%d, quatUnpack40=%d, bendStiff=%d, solveLinks=%d, solveBend=%d, "
               "meshDeform=%d, updateNormals=%d, splineVec=%d, splineRot=%d, "
               "triXform=%d/%d/%d, convexClosestVert=%d, convexGetAabb=%d, "
               "rotFromQuat=%d, mat3Mul=%d, mat4SetX=%d, outConv=%d, inConv=%d, triImp=%d, "
               "stretchLinks=%d, memClear16=%d, strMapGet=%d, aabbMid=%d, aabbMinMax=%d, "
               "sapSelf=%d, sapTwo=%d, ptrMapFind=%d, quatAxisAngle=%d, resetToPose=%d, "
               "sapFilter=%d, rotInvDir=%d, poseCalc=%d, poseAccess=%d, narrow=%d, "
               "capsule=%d, partition=%d, intern=%d, hkDealloc=%d, hkAlloc=%d)\n",
               total, qs, qu, bs, sl, sb, md, un, sv, sr, tf0, tf2, tf1, cv, ga,
               rq, m3, m4, oc, ic, ti, ssl, mc, sm, am, amm, ass, ast, pmf, qaa, rtp,
               asp, vri, pcm, pam, npl, cap, pose, intern, hkd, hka);
    }
}

#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
void runtime_havok_native_set_test_solver_max_dist(const float *ptr) {
    g_test_solver_max_dist_ptr = ptr;
}

/* Test-only accessors for the kernel entrypoints exercised without eboot.elf. */
void runtime_havok_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                         uint64_t *out_offsets, size_t *out_sizes,
                                         int max_count, int *out_count) {
    struct Entry {
        uint64_t offset;
        size_t size;
        const void *native_fn;
        BbNativeRc rc_fn;
    };
    const struct Entry entries[] = {
        {QUAT_UNPACK40_OFFSET, QUAT_UNPACK40_SIZE,
         (const void *)native_quat_unpack40, native_quat_unpack40_rc},
        {MESH_DEFORM_OFFSET, MESH_DEFORM_SIZE,
         (const void *)native_mesh_deform, native_mesh_deform_rc},
        {SPLINE_SAMPLE_VEC_OFFSET, SPLINE_SAMPLE_VEC_SIZE,
         (const void *)native_spline_sample_vec, native_spline_sample_vec_rc},
        {SPLINE_SAMPLE_ROT_OFFSET, SPLINE_SAMPLE_ROT_SIZE,
         (const void *)native_spline_sample_rot, native_spline_sample_rot_rc},
        {BUILD_TRI_XFORM_NORM_OFFSET, BUILD_TRI_XFORM_NORM_SIZE,
         (const void *)native_build_tri_xform_norm, native_build_tri_xform_norm_rc},
        {BUILD_TRI_XFORM_RCP_OFFSET, BUILD_TRI_XFORM_RCP_SIZE,
         (const void *)native_build_tri_xform_rcp, native_build_tri_xform_rcp_rc},
        {BUILD_TRI_XFORM_RAW_OFFSET, BUILD_TRI_XFORM_RAW_SIZE,
         (const void *)native_build_tri_xform_raw, native_build_tri_xform_raw_rc},
        {CONVEX_CLOSEST_VERT_OFFSET, CONVEX_CLOSEST_VERT_SIZE,
         (const void *)native_convex_closest_vertex, native_convex_closest_vertex_rc},
        {CONVEX_GET_AABB_OFFSET, CONVEX_GET_AABB_SIZE,
         (const void *)native_convex_get_aabb, native_convex_get_aabb_rc},
        {ROT_FROM_QUAT_OFFSET, ROT_FROM_QUAT_SIZE,
         (const void *)native_rot_from_quat, native_rot_from_quat_rc},
        {MAT3_MUL_OFFSET, MAT3_MUL_SIZE,
         (const void *)native_mat3_mul, native_mat3_mul_rc},
        {MAT4_SET_TRANSFORM_OFFSET, MAT4_SET_TRANSFORM_SIZE,
         (const void *)native_mat4_set_transform, native_mat4_set_transform_rc},
        {OUTPUT_CONV_OFFSET, OUTPUT_CONV_SIZE,
         (const void *)native_output_conversion, native_output_conversion_rc},
        {INPUT_CONV_OFFSET, INPUT_CONV_SIZE,
         (const void *)native_input_conversion, native_input_conversion_rc},
        {SOLVE_TRI_IMPULSES_OFFSET, SOLVE_TRI_IMPULSES_SIZE,
         (const void *)native_solve_tri_impulses, native_solve_tri_impulses_rc},
        {SOLVE_STRETCH_LINKS_OFFSET, SOLVE_STRETCH_LINKS_SIZE,
         (const void *)native_solve_stretch_links, native_solve_stretch_links_rc},
        {MEM_CLEAR16_OFFSET, MEM_CLEAR16_SIZE,
         (const void *)native_mem_clear16, native_mem_clear16_rc},
        {STRING_MAP_GET_OFFSET, STRING_MAP_GET_SIZE,
         (const void *)native_string_map_get, native_string_map_get_rc},
        {AABB_U16_MID_OFFSET, AABB_U16_MID_SIZE,
         (const void *)native_aabb_u16_mid_minmax, native_aabb_u16_mid_minmax_rc},
        {AABB_S16_MINMAX_OFFSET, AABB_S16_MINMAX_SIZE,
         (const void *)native_aabb_s16_minmax, native_aabb_s16_minmax_rc},
        {AXIS_SWEEP_SELF_OFFSET, AXIS_SWEEP_SELF_SIZE,
         (const void *)native_axis_sweep_self, native_axis_sweep_self_rc},
        {AXIS_SWEEP_TWO_OFFSET, AXIS_SWEEP_TWO_SIZE,
         (const void *)native_axis_sweep_two, native_axis_sweep_two_rc},
        {POINTER_MAP_FIND_OFFSET, POINTER_MAP_FIND_SIZE,
         (const void *)native_pointer_map_find, native_pointer_map_find_rc},
        {QUAT_SET_AXIS_ANGLE_OFFSET, QUAT_SET_AXIS_ANGLE_SIZE,
         (const void *)native_quat_set_axis_angle, native_quat_set_axis_angle_rc},
        {POSE_RESET_TO_POSE_OFFSET, POSE_RESET_TO_POSE_SIZE,
         (const void *)native_pose_reset_to_pose, native_pose_reset_to_pose_rc},
        {AXIS_SWEEP_PREFILTER_OFFSET, AXIS_SWEEP_PREFILTER_SIZE,
         (const void *)native_axis_sweep_prefilter, native_axis_sweep_prefilter_rc},
        {VEC_ROT_INV_DIR_OFFSET, VEC_ROT_INV_DIR_SIZE,
         (const void *)native_vec_rot_inv_dir, native_vec_rot_inv_dir_rc},
        {POSE_CALC_MODEL_OFFSET, POSE_CALC_MODEL_SIZE,
         (const void *)native_pose_calc_model, native_pose_calc_model_rc},
        {POSE_ACCESS_MODEL_OFFSET, POSE_ACCESS_MODEL_SIZE,
         (const void *)native_pose_access_model, native_pose_access_model_rc},
        {NARROWPHASE_LOOP_OFFSET, NARROWPHASE_LOOP_SIZE,
         (const void *)native_narrowphase_loop, native_narrowphase_loop_rc},
        {0x746d20, 0x67b, (const void *)native_capsule, native_capsule_rc},
        {0x95d800, 0x56f, (const void *)native_partition_pose, native_partition_pose_rc},
        {0xa433a0, 0x193, (const void *)native_intern, native_intern_rc},
        {0x443080u, 0x79u, (const void *)native_hk_deallocate, native_hk_deallocate_rc},
        {0x442f30u, 0x14bu, (const void *)native_hk_allocate, native_hk_allocate_rc},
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
void runtime_havok_native_load(uint64_t image_base) { (void)image_base; }
#endif
