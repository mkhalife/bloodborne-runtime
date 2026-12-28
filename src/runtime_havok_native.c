/* Native ARM64/NEON replacements for three pure-leaf Havok Cloth functions:
 *
 *   0x7422b0 (0x149 B, 329 B): "TtSolve Links"        (stretch link distance constraint solver)
 *   0x7464d0 (0x19f B, 415 B): "TtSolve Bend Links"   (bend/stretch range link constraint solver)
 *   0x76f040 (0xb42 B, 2882 B): "TtUpdate Sim Normals" (accumulate triangle normals + normalize)
 *
 * All three are zero-call leaf functions dominated by tight SSE vector loops across HavokWorker
 * and bb:GameMain threads. Replacing them with native NEON C removes recompiled flag/dispatch
 * overhead and registers both bbcpu_set_native and bbcpu_set_native_rc + bbcpu_recomp_exclude.
 *
 * Floating-point semantics match bbcpu exactly:
 *   - vdpps(..., 0x7f): ((x*x + y*y) + (z*z + 0.0f)) broadcast to all 4 lanes.
 *   - vcmple_osps + vrsqrtps + vandnps: 0.0f when dot <= 0.0f, else 1.0f / sqrtf(dot)
 *     (matching bbcpu's interpreter and ARM64 JIT, which compute exact 1/sqrt rather than an
 *     estimate). NaN is unordered so vcmple_osps is false and propagates NaN.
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
    SOLVE_LINKS_OFFSET = 0x7422b0u,
    SOLVE_LINKS_SIZE = 0x149u,

    SOLVE_BEND_LINKS_OFFSET = 0x7464d0u,
    SOLVE_BEND_LINKS_SIZE = 0x19fu,

    UPDATE_SIM_NORMALS_OFFSET = 0x76f040u,
    UPDATE_SIM_NORMALS_SIZE = 0xb42u,

    /* Game data/string addresses used by Havok's optional hkMonitorStream timer ring. */
    MONITOR_TLS_OFFSET_SLOT = 0x53e4100u,
    STR_SOLVE_LINKS_BEGIN = 0x47b1ce0u,
    STR_SOLVE_LINKS_END = 0x47b1ceeu,
    STR_SOLVE_BEND_BEGIN = 0x47b1e70u,
    STR_SOLVE_BEND_END = 0x47b1e83u,
    STR_UPDATE_NORMALS_BEGIN = 0x47b31e4u,
    STR_UPDATE_NORMALS_END = 0x47b317fu,

    /* Byte offsets inside BbCpu (bbcpu/src/cpu/cpu_internal.h). Kept local so src/ does not
     * require Zydis headers. */
    BBCPU_OFF_V0_F0 = 0x90u,
    BBCPU_OFF_FS_BASE = 0x298u,
};

/* Raw eboot.bin hashes and post-patch_fs_loads (runtime_prepare.c rewrites `mov rax, fs:[0]`
 * 0x64 -> 0x65 before probe.c loads the image) FNV-1a hashes. */
static const uint64_t SOLVE_LINKS_FNV1A_RAW = 0xbfc923c7b176a3ccull;
static const uint64_t SOLVE_LINKS_FNV1A_PATCHED = 0x37edb96d992b7c8dull;
static const uint64_t SOLVE_BEND_LINKS_FNV1A_RAW = 0xb19302bd9a78eac2ull;
static const uint64_t SOLVE_BEND_LINKS_FNV1A_PATCHED = 0x86b67c1b76c2513bull;
static const uint64_t UPDATE_SIM_NORMALS_FNV1A_RAW = 0x476e651362ef78c8ull;
static const uint64_t UPDATE_SIM_NORMALS_FNV1A_PATCHED = 0x0c55f1ae28be25d4ull;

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

static ABI void native_solve_links(const void *constraint_set, void *context, float dt) {
    solve_links_core((const uint8_t *)constraint_set, (const uint8_t *)context, dt, 0);
}

static void native_solve_links_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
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
    bbcpu_note_native_call();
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
    bbcpu_note_native_call();
    const uint64_t fs_base = cpu_read_fs_base(cpu);
    update_sim_normals_core((const uint8_t *)(uintptr_t)regs->r[6], fs_base);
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

    const int sl = install_one(image_base, SOLVE_LINKS_OFFSET, SOLVE_LINKS_SIZE,
                               SOLVE_LINKS_FNV1A_PATCHED, SOLVE_LINKS_FNV1A_RAW,
                               (const void *)native_solve_links,
                               native_solve_links_rc);
    const int sb = install_one(image_base, SOLVE_BEND_LINKS_OFFSET, SOLVE_BEND_LINKS_SIZE,
                               SOLVE_BEND_LINKS_FNV1A_PATCHED, SOLVE_BEND_LINKS_FNV1A_RAW,
                               (const void *)native_solve_bend_links,
                               native_solve_bend_links_rc);
    const int un = install_one(image_base, UPDATE_SIM_NORMALS_OFFSET, UPDATE_SIM_NORMALS_SIZE,
                               UPDATE_SIM_NORMALS_FNV1A_PATCHED, UPDATE_SIM_NORMALS_FNV1A_RAW,
                               (const void *)native_update_sim_normals,
                               native_update_sim_normals_rc);
    if (!sl) printf("Havok native: unexpected solveLinks (0x7422b0), left to the game\n");
    if (!sb) printf("Havok native: unexpected solveBend (0x7464d0), left to the game\n");
    if (!un) printf("Havok native: unexpected updateNormals (0x76f040), left to the game\n");
    if (sl || sb || un) {
        printf("Havok native: %d of 3 cloth kernels enabled (solveLinks=%d, solveBend=%d, updateNormals=%d)\n",
               sl + sb + un, sl, sb, un);
    }
}
#else
void runtime_havok_native_load(uint64_t image_base) { (void)image_base; }
#endif
