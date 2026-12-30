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
 *
 * All fourteen are self-contained math functions (zero game callbacks; TtMesh Mesh Deform inlines
 * its local frame-buffer allocation and triangle-frame builders, and sampleRotation reuses
 * quat_unpack40_core) dominated by tight SSE vector math across bb:GameMain and HavokWorker
 * threads. Replacing them with native NEON C removes recompiled flag/dispatch overhead and
 * registers both bbcpu_set_native and bbcpu_set_native_rc + bbcpu_recomp_exclude.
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

    /* Game data/string addresses used by Havok's optional hkMonitorStream timer ring. */
    MONITOR_TLS_OFFSET_SLOT = 0x53e4100u,
    STR_SOLVE_LINKS_BEGIN = 0x47b1ce0u,
    STR_SOLVE_LINKS_END = 0x47b1ceeu,
    STR_SOLVE_BEND_BEGIN = 0x47b1e70u,
    STR_SOLVE_BEND_END = 0x47b1e83u,
    STR_MESH_DEFORM_BEGIN = 0x47b2f61u,
    STR_MESH_DEFORM_END = 0x47b2f74u,
    STR_BUILD_TRI_XFORM_BEGIN = 0x47b2f77u,
    STR_UPDATE_NORMALS_BEGIN = 0x47b31e4u,
    STR_UPDATE_NORMALS_END = 0x47b317fu,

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

static uint64_t g_image_base = 0;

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
#if BB_HAVOK_NEON
static inline void store_f32(uint8_t *p, float v) { memcpy(p, &v, sizeof(v)); }
#endif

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
    const int total = qs + qu + bs + sl + sb + md + un + sv + sr + tf0 + tf2 + tf1 + cv + ga;
    if (total > 0) {
        printf("Havok native: %d of 14 kernels enabled "
               "(qsToMat=%d, quatUnpack40=%d, bendStiff=%d, solveLinks=%d, solveBend=%d, "
               "meshDeform=%d, updateNormals=%d, splineVec=%d, splineRot=%d, "
               "triXform=%d/%d/%d, convexClosestVert=%d, convexGetAabb=%d)\n",
               total, qs, qu, bs, sl, sb, md, un, sv, sr, tf0, tf2, tf1, cv, ga);
    }
}

#ifdef BB_HAVOK_NATIVE_TEST_EXPORTS
/* Test-only accessors for the 9 kernel entrypoints exercised without eboot.elf. */
void runtime_havok_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                         uint64_t *out_offsets, size_t *out_sizes,
                                         int max_count, int *out_count) {
    struct Entry {
        uint64_t offset;
        size_t size;
        const void *native_fn;
        BbNativeRc rc_fn;
    };
    const struct Entry entries[9] = {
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
    };
    const int n = max_count < 9 ? max_count : 9;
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
