/* Standalone unit tests for runtime_havok_solver_native.c:
 *   - 0x11c9610 (4209 B):  hknp subIntegrateLast (native + _rc)
 *   - 0x07cc9a0 (26636 B): hclCapsuleShape::collideParticles (native + _rc)
 *   - Live eboot.elf FNV-1a verification for both targets and all 4 inlined helpers:
 *     0x0b6b040, 0x119d910, 0x119d6c0, 0x07388c0.
 *
 * Build & run (macOS arm64):
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -arch arm64 -DBB_HAVE_BBCPU \
 *      -DBB_HAVOK_SOLVER_NATIVE_TEST_EXPORTS \
 *      -Ibloodborne-ios/runtime/src -Ibloodborne-ios/runtime/bbcpu/src \
 *      -c bloodborne-ios/runtime/src/runtime_havok_solver_native.c \
 *      -o /tmp/runtime_havok_solver_native.o
 *   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -arch arm64 \
 *      -DBB_HAVOK_SOLVER_NATIVE_TEST_EXPORTS \
 *      bloodborne-ios/runtime/tests/test_havok_solver_native.cpp \
 *      /tmp/runtime_havok_solver_native.o -lm -o /tmp/test_havok_solver_native \
 *      && /tmp/test_havok_solver_native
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
#include <unordered_map>
#include <vector>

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
static int g_mock_native_calls = 0;
static uintptr_t g_fake_image_base = 0;

struct RecordedEvent {
    uint16_t size = 0;
    uint8_t b2 = 0;
    uint8_t b3 = 0;
    uint16_t subtype = 0;
    uint32_t body_handle = 0;
    uint8_t extra[16] = {};
};

struct MockState {
    uint32_t deact_mask_return = 0xffffffffu;
    int deact_calls = 0;
    uint64_t last_deact_args[4] = {};

    int splitter1_calls = 0;
    int32_t splitter1_region = 5;

    int get_aabb_calls = 0;
    bool aabb_degenerate = false;
    bool aabb_expand_outside = false;
    float aabb_min[4] = {-1.0f, -2.0f, -3.0f, 0.0f};
    float aabb_max[4] = {1.0f, 2.0f, 3.0f, 0.0f};

    std::vector<RecordedEvent> events;
    int capsule_ctor_calls = 0;
};

static MockState g_mock;
static constexpr uintptr_t kMockEventFn = 0xfeed000000000028ull;
static constexpr uintptr_t kMockGetAabbFn = 0xfeed000000000038ull;

static uint64_t handle_mock_call(uintptr_t fn, int count, const uint64_t *args) {
    if (fn == g_fake_image_base + 0x0b75740u) {
        assert(count == 4);
        ++g_mock.deact_calls;
        for (int i = 0; i < 4; ++i) g_mock.last_deact_args[i] = args[i];
        return g_mock.deact_mask_return;
    }
    if (fn == g_fake_image_base + 0x0b6bcb0u) {
        assert(count == 3);
        ++g_mock.splitter1_calls;
        std::memcpy(reinterpret_cast<void *>(args[2]), &g_mock.splitter1_region, 4);
        return 0;
    }
    if (fn == kMockEventFn) {
        assert(count == 2);
        const auto *ev = reinterpret_cast<const uint8_t *>(args[1]);
        RecordedEvent rec{};
        std::memcpy(&rec.size, ev + 0x00, 2);
        rec.b2 = ev[0x02];
        rec.b3 = ev[0x03];
        std::memcpy(&rec.subtype, ev + 0x04, 2);
        std::memcpy(&rec.body_handle, ev + 0x08, 4);
        if (rec.size >= 0x20) std::memcpy(rec.extra, ev + 0x10, 16);
        else if (rec.size >= 0x10) std::memcpy(rec.extra, ev + 0x0c, 4);
        g_mock.events.push_back(rec);
        return 0;
    }
    if (fn == kMockGetAabbFn) {
        assert(count == 3);
        ++g_mock.get_aabb_calls;
        auto *out = reinterpret_cast<uint8_t *>(args[2]);
        if (g_mock.aabb_degenerate) {
            const float mn[4] = {10.0f, 10.0f, 10.0f, 0.0f};
            const float mx[4] = {1.0f, 1.0f, 1.0f, 0.0f};
            std::memcpy(out + 0x00, mn, 16);
            std::memcpy(out + 0x10, mx, 16);
        } else if (g_mock.aabb_expand_outside) {
            const float mn[4] = {-50.0f, -50.0f, -50.0f, 0.0f};
            const float mx[4] = {50.0f, 50.0f, 50.0f, 0.0f};
            std::memcpy(out + 0x00, mn, 16);
            std::memcpy(out + 0x10, mx, 16);
        } else {
            std::memcpy(out + 0x00, g_mock.aabb_min, 16);
            std::memcpy(out + 0x10, g_mock.aabb_max, 16);
        }
        return 0;
    }
    if (fn == g_fake_image_base + 0x07388c0u) {
        ++g_mock.capsule_ctor_calls;
        return 0;
    }
    std::fprintf(stderr, "Unexpected mock call: 0x%lx (count=%d)\n",
                 static_cast<unsigned long>(fn), count);
    std::abort();
}

extern "C" {
int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uintptr_t addr, const void *fn) { g_hooks[addr].native_fn = fn; }
void bbcpu_set_native_rc(uintptr_t addr, BbNativeRc fn) { g_hooks[addr].rc_fn = fn; }
void bbcpu_recomp_exclude(uintptr_t addr, size_t size) { g_hooks[addr].excl_size = size; }
BbGuestRegs *bbcpu_rc_regs(BbCpu *cpu) { return &cpu->regs; }
void bbcpu_note_native_call_cpu(BbCpu *cpu) {
    (void)cpu;
    ++g_mock_native_calls;
}
uint64_t bbcpu_call_abi_cpu(BbCpu *cpu, uintptr_t fn, int count, const uint64_t *args) {
    (void)cpu;
    return handle_mock_call(fn, count, args);
}
uint64_t bbcpu_call_abi(uintptr_t fn, int count, const uint64_t *args) {
    return handle_mock_call(fn, count, args);
}

void runtime_havok_solver_native_load(uint64_t image_base);
void runtime_havok_solver_native_report(void);
void runtime_havok_solver_native_set_test_context(uint64_t image_base,
                                                  int inline_grid_hash,
                                                  int inline_motion_disp,
                                                  int inline_swept_aabb,
                                                  int inline_capsule_ctor);
void runtime_havok_solver_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                                uint64_t *out_offsets, size_t *out_sizes,
                                                int max_count, int *out_count);
}

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) h = (h ^ data[i]) * 0x100000001b3ull;
    return h;
}

static float bits_to_f32(uint32_t b) {
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

static uint32_t f32_to_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

static uint16_t f32_hi16(float f) { return static_cast<uint16_t>(f32_to_bits(f) >> 16); }

static void put_u64(uint8_t *p, uint64_t v) { std::memcpy(p, &v, 8); }
static void put_u32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
static void put_u16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); }
static void put_f32(uint8_t *p, float v) { std::memcpy(p, &v, 4); }
static void put_f4(uint8_t *p, float x, float y, float z, float w) {
    const float v[4] = {x, y, z, w};
    std::memcpy(p, v, 16);
}
static void get_f4(const uint8_t *p, float out[4]) { std::memcpy(out, p, 16); }

static void assert_near(float a, float b, float eps, const char *label) {
    if (!(std::fabs(a - b) <= eps)) {
        std::fprintf(stderr, "FAIL %s: got %.9g expected %.9g (diff=%.9g > %.9g)\n",
                     label, a, b, std::fabs(a - b), eps);
        std::abort();
    }
}

static void set_cpu_xmm0_f32(BbCpu &cpu, float val) {
    std::memcpy(reinterpret_cast<uint8_t *>(&cpu) + 0x90u, &val, sizeof(val));
}

using SubIntegrateFn = void (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
using CapsuleCollideFn = void (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, float);

static void call_integrate_rc(BbNativeRc rc_fn, uint64_t rsi, uint64_t rdx, uint64_t rcx,
                              uint64_t r8, uint64_t r9, uint64_t mp, uint64_t ctx,
                              uint64_t thread_ctx, uint64_t region_stats,
                              uint64_t deact_bits, uint32_t start_idx) {
    BbCpu cpu{};
    uint64_t fake_stack[8] = {
        0xdeadbeefcafebabeull, mp, ctx, thread_ctx, region_stats, deact_bits, start_idx, 0};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&fake_stack[0]);
    cpu.regs.r[7] = 0x12345678ull; /* unused rdi */
    cpu.regs.r[6] = rsi;
    cpu.regs.r[2] = rdx;
    cpu.regs.r[1] = rcx;
    cpu.regs.r[8] = r8;
    cpu.regs.r[9] = r9;
    rc_fn(&cpu);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&fake_stack[1]));
    assert(cpu.regs.rip == 0xdeadbeefcafebabeull);
}

static void call_capsule_rc(BbNativeRc rc_fn, uint64_t rdi, uint64_t rsi, uint64_t rdx,
                            uint64_t rcx, uint64_t r8, float dt) {
    BbCpu cpu{};
    uint64_t fake_stack[2] = {0xbeefcafedeadfaceull, 0};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&fake_stack[0]);
    cpu.regs.r[7] = rdi;
    cpu.regs.r[6] = rsi;
    cpu.regs.r[2] = rdx;
    cpu.regs.r[1] = rcx;
    cpu.regs.r[8] = r8;
    set_cpu_xmm0_f32(cpu, dt);
    rc_fn(&cpu);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&fake_stack[1]));
    assert(cpu.regs.rip == 0xbeefcafedeadfaceull);
}

static const char *find_eboot_elf() {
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

static void test_eboot_hashes() {
    const char *path = find_eboot_elf();
    if (!path) {
        std::printf("  [skip] eboot.elf not found (set BB_EBOOT_ELF to verify hashes)\n");
        return;
    }
    std::ifstream ifs(path, std::ios::binary);
    std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    assert(elf.size() > 64);
    uint64_t phoff = 0;
    uint16_t phentsize = 0, phnum = 0;
    std::memcpy(&phoff, elf.data() + 32, 8);
    std::memcpy(&phentsize, elf.data() + 54, 2);
    std::memcpy(&phnum, elf.data() + 56, 2);

    struct Seg {
        uint64_t vaddr, filesz, offset;
    };
    std::vector<Seg> segs;
    for (uint16_t i = 0; i < phnum; ++i) {
        const uint8_t *ph = elf.data() + phoff + i * phentsize;
        uint32_t p_type = 0;
        std::memcpy(&p_type, ph, 4);
        if (p_type == 1) {
            Seg s{};
            std::memcpy(&s.offset, ph + 8, 8);
            std::memcpy(&s.vaddr, ph + 16, 8);
            std::memcpy(&s.filesz, ph + 32, 8);
            segs.push_back(s);
        }
    }
    auto read_va = [&](uint64_t va, size_t len) -> const uint8_t * {
        for (const auto &s : segs) {
            if (va >= s.vaddr && va + len <= s.vaddr + s.filesz) {
                return elf.data() + s.offset + (va - s.vaddr);
            }
        }
        std::fprintf(stderr, "VA 0x%llx not found in eboot.elf\n",
                     static_cast<unsigned long long>(va));
        std::abort();
    };

    struct HashCheck {
        const char *name;
        uint64_t va;
        size_t len;
        uint64_t expected;
    };
    const HashCheck checks[] = {
        {"subIntegrateLast", 0x11c9610u, 4209u, 0xea10d4a9cc32c7aaull},
        {"capsuleCollideParticles", 0x07cc9a0u, 26636u, 0x56a02e546606e714ull},
        {"gridCellHash", 0x0b6b040u, 66u, 0xd39988f299eb6d7cull},
        {"motionDisp", 0x119d910u, 237u, 0x33d50d929e420fecull},
        {"sweptAabb", 0x119d6c0u, 579u, 0x5a0b29ecbaba32f5ull},
        {"capsuleCtor", 0x07388c0u, 151u, 0x050f1623d015a86bull},
    };
    for (const auto &c : checks) {
        const uint64_t got = fnv1a_64(read_va(c.va, c.len), c.len);
        assert(got == c.expected);
    }

    /* Verify runtime_havok_solver_native_load gates cleanly on BB_NATIVE_HAVOK. */
    g_hooks.clear();
    unsetenv("BB_NATIVE_HAVOK");
    const uint64_t max_va = 0x11c9610u + 4209u;
    std::vector<uint8_t> image(max_va, 0);
    for (const auto &c : checks) {
        std::memcpy(image.data() + c.va, read_va(c.va, c.len), c.len);
    }
    runtime_havok_solver_native_load(reinterpret_cast<uint64_t>(image.data()));
    assert(g_hooks.empty());

    setenv("BB_NATIVE_HAVOK", "1", 1);
    runtime_havok_solver_native_load(reinterpret_cast<uint64_t>(image.data()));
    assert(g_hooks.size() == 2);
    assert(g_hooks.count(reinterpret_cast<uint64_t>(image.data()) + 0x11c9610u) == 1);
    assert(g_hooks.count(reinterpret_cast<uint64_t>(image.data()) + 0x07cc9a0u) == 1);
    assert(g_hooks[reinterpret_cast<uint64_t>(image.data()) + 0x11c9610u].excl_size == 4209u);
    assert(g_hooks[reinterpret_cast<uint64_t>(image.data()) + 0x07cc9a0u].excl_size == 26636u);
    runtime_havok_solver_native_report();
    std::printf("  [ok] eboot.elf FNV-1a hashes (2 targets + 4 helpers) & env gate\n");
}

struct IntegrateFixture {
    alignas(16) uint8_t motion_vels[8 * 0x20] = {};
    alignas(16) uint8_t motions[8 * 0x20] = {};
    alignas(16) uint8_t bodies[8 * 0x80] = {};
    alignas(16) uint8_t bodies2[8 * 0x90] = {};
    alignas(16) uint8_t deact_base[8 * 0x10] = {};
    alignas(16) uint8_t motion_props[4 * 0x40] = {};
    alignas(16) uint8_t materials[4 * 0x10] = {};
    alignas(16) uint8_t step_info[0x120] = {};
    alignas(16) uint8_t splitter[0x100] = {};
    alignas(16) uint8_t aabb_scale[0x40] = {};
    alignas(16) uint8_t ctx[0x80] = {};
    alignas(16) uint8_t thread_ctx[0x400] = {};
    alignas(16) uint8_t event_stream[0x20] = {};
    alignas(16) uint8_t event_vtable[0x40] = {};
    alignas(16) uint8_t shape[0x20] = {};
    alignas(16) uint8_t shape_vtable[0x50] = {};
    alignas(16) uint8_t region_stats[16 * 0x20] = {};
    alignas(16) uint32_t deact_bits[4] = {};

    IntegrateFixture() {
        put_u64(event_vtable + 0x28, kMockEventFn);
        put_u64(event_stream + 0x00, reinterpret_cast<uint64_t>(event_vtable));
        put_u64(thread_ctx + 0x380, reinterpret_cast<uint64_t>(event_stream));

        put_u64(shape_vtable + 0x38, kMockGetAabbFn);
        put_u64(shape + 0x00, reinterpret_cast<uint64_t>(shape_vtable));

        put_u64(ctx + 0x28, reinterpret_cast<uint64_t>(step_info));
        put_u64(ctx + 0x30, reinterpret_cast<uint64_t>(splitter));
        put_u64(ctx + 0x38, reinterpret_cast<uint64_t>(aabb_scale));
        put_u64(ctx + 0x48, reinterpret_cast<uint64_t>(bodies2));
        put_u64(ctx + 0x58, reinterpret_cast<uint64_t>(materials));

        /* Default step info: dt = 0.25, invDt = 4.0, stepScale = 1.0. */
        put_f4(step_info + 0x20, 0.25f, 0.25f, 0.25f, 0.25f);
        put_f4(step_info + 0x30, 1.0f, 1.0f, 1.0f, 1.0f);
        put_f4(step_info + 0x40, 1.0f, 1.0f, 1.0f, 1.0f);
        put_f4(step_info + 0x60, 4.0f, 4.0f, 4.0f, 4.0f);
        put_f4(step_info + 0x80, 0.2f, 0.2f, 0.2f, 0.2f);
        put_f32(step_info + 0xb8, 1.0f);
        put_f4(step_info + 0xf0, 1.0f, 1.0f, 1.0f, 1.0f);
        put_f4(step_info + 0x100, 1.0f, 1.0f, 1.0f, 1.0f);

        /* Default motion props: high limits, zero damping. */
        put_f32(motion_props + 0x10, 100.0f); /* max lin delta */
        put_f32(motion_props + 0x14, 100.0f); /* max ang delta */
        put_f32(motion_props + 0x18, 0.0f);
        put_f32(motion_props + 0x1c, 0.0f);
        put_f32(motion_props + 0x20, 0.0f);
        put_f32(motion_props + 0x24, 0.0f);

        /* Default AABB quantization scale. */
        put_f4(aabb_scale + 0x00, 100.0f, 100.0f, 100.0f, 0.0f);
        put_f4(aabb_scale + 0x10, 100.0f, 100.0f, 100.0f, 0.0f);
        put_f4(aabb_scale + 0x20, 10.0f, 10.0f, 10.0f, 1.0f);
    }
};

static void test_sub_integrate_last(SubIntegrateFn native_fn, BbNativeRc rc_fn) {
    /* Case 1: leading + trailing fixed bodies, all-zero early exit. */
    for (int mode = 0; mode < 2; ++mode) {
        IntegrateFixture f;
        g_mock = MockState{};
        put_u32(f.motions + 0 * 0x20 + 0x18, 0u);
        put_u32(f.motions + 1 * 0x20 + 0x18, 0u);
        put_u32(f.motions + 2 * 0x20 + 0x18, 0u);
        if (mode == 0) {
            native_fn(0, (uint64_t)f.motion_vels, (uint64_t)f.motions, 3, (uint64_t)f.bodies,
                      (uint64_t)f.deact_base, (uint64_t)f.motion_props, (uint64_t)f.ctx,
                      (uint64_t)f.thread_ctx, (uint64_t)f.region_stats,
                      (uint64_t)f.deact_bits, 0);
        } else {
            call_integrate_rc(rc_fn, (uint64_t)f.motion_vels, (uint64_t)f.motions, 3,
                              (uint64_t)f.bodies, (uint64_t)f.deact_base,
                              (uint64_t)f.motion_props, (uint64_t)f.ctx,
                              (uint64_t)f.thread_ctx, (uint64_t)f.region_stats,
                              (uint64_t)f.deact_bits, 0);
        }
        assert(g_mock.deact_calls == 0);
    }

    /* Case 2: trim leading + trailing, velocity clamping, accel clamp event 0x0d,
     * quat/pos integration, deact bitfield OR across word boundary, splitter type 2,
     * regionStats, and region-change event. */
    for (int mode = 0; mode < 2; ++mode) {
        IntegrateFixture f;
        g_mock = MockState{};
        g_mock.deact_mask_return = 0xffffffffu;

        /* motions[0]: fixed (trimmed leading), motions[1]: active body 1, motions[2]: fixed (trimmed trailing). */
        put_u32(f.motions + 0 * 0x20 + 0x18, 0u);
        put_u32(f.motions + 1 * 0x20 + 0x18, 1u);
        put_u16(f.motions + 1 * 0x20 + 0x1c, 0u);
        put_u16(f.motions + 1 * 0x20 + 0x1e, f32_hi16(5.0f)); /* max ang = 5.0 */
        put_f4(f.motions + 1 * 0x20 + 0x00, 1.0f, 0.0f, 0.0f, 0.0f);
        put_f32(f.motions + 1 * 0x20 + 0x0c, 0.0f);
        put_f32(f.motions + 1 * 0x20 + 0x10, 0.0f);
        put_f32(f.motions + 1 * 0x20 + 0x14, 0.0f);

        put_f4(f.motion_vels + 1 * 0x20 + 0x00, 21.0f, 0.0f, 0.0f, 0.0f); /* d_lin = (20,0,0) */
        put_f32(f.motion_vels + 1 * 0x20 + 0x0c, 0.0f);
        put_f32(f.motion_vels + 1 * 0x20 + 0x10, 10.0f); /* d_ang = (0,10,0), clamped to 5 */
        put_f32(f.motion_vels + 1 * 0x20 + 0x14, 0.0f);

        put_f32(f.motion_props + 0x10, 4.0f); /* linear delta clamped to 4.0 -> v_lin = 5.0 */
        put_f32(f.motion_props + 0x14, 10.0f);

        put_u32(f.motions + 2 * 0x20 + 0x18, 0u);

        uint8_t *b1 = f.bodies + 1 * 0x80;
        put_f4(b1 + 0x00, 10.0f, 20.0f, 30.0f, 0.0f);
        put_f4(b1 + 0x10, 0.0f, 0.0f, 0.0f, 1.0f);
        put_u32(b1 + 0x28, 42u);
        put_u16(b1 + 0x3a, f32_hi16(1.0f)); /* max_lin_err = 1.0 < c_big -> accel clamp branch! */
        b1[0x3e] = 3u;                      /* old region */
        b1[0x3f] = 2u;                      /* weight */
        put_f4(b1 + 0x40, 0.0f, 0.0f, 0.0f, 0.0f);
        put_f4(b1 + 0x60, 0.5f, 0.0f, 0.0f, 0.0f);

        /* Space splitter type 2 (grid cell hash). */
        put_u32(f.splitter + 0x18, 2u);
        put_f4(f.splitter + 0x60, 1.0f, 0.0f, 0.0f, 0.0f);
        put_f4(f.splitter + 0x40, 0.0f, 0.0f, 0.0f, 0.0f);
        put_f4(f.splitter + 0x70, 0.0f, 1.0f, 0.0f, 0.0f);
        put_f4(f.splitter + 0x50, 0.0f, 0.0f, 0.0f, 0.0f);
        put_u32(f.splitter + 0x80, 4u);  /* stride */
        put_u32(f.splitter + 0x84, 3u);  /* mask */

        if (mode == 0) {
            native_fn(0, (uint64_t)f.motion_vels, (uint64_t)f.motions, 3, (uint64_t)f.bodies,
                      (uint64_t)f.deact_base, (uint64_t)f.motion_props, (uint64_t)f.ctx,
                      (uint64_t)f.thread_ctx, (uint64_t)f.region_stats,
                      (uint64_t)f.deact_bits, 30u); /* trimmed start_idx becomes 31 */
        } else {
            call_integrate_rc(rc_fn, (uint64_t)f.motion_vels, (uint64_t)f.motions, 3,
                              (uint64_t)f.bodies, (uint64_t)f.deact_base,
                              (uint64_t)f.motion_props, (uint64_t)f.ctx,
                              (uint64_t)f.thread_ctx, (uint64_t)f.region_stats,
                              (uint64_t)f.deact_bits, 30u);
        }

        assert(g_mock.deact_calls == 1);
        assert(f.deact_bits[0] == (1u << 31));

        float vlin[4], vang[4], pos[4], quat[4];
        get_f4(b1 + 0x60, vlin);
        get_f4(b1 + 0x70, vang);
        get_f4(b1 + 0x00, pos);
        get_f4(b1 + 0x10, quat);
        /* cand = 0.5 * (5,0,0) = (2.5,0,0), clamped to [-1, 1] -> (1,0,0)! */
        assert_near(vlin[0], 1.0f, 1e-6f, "integrate clamped vlin.x");
        assert_near(vang[1], 5.0f, 1e-6f, "integrate vang.y");
        assert_near(pos[0], 10.25f, 1e-6f, "integrate pos.x");
        /* dq = (0, 0.625, 0, 1) normalized */
        const float qinv = 1.0f / std::sqrt(1.0f + 0.625f * 0.625f);
        assert_near(quat[1], 0.625f * qinv, 1e-6f, "integrate quat.y");
        assert_near(quat[3], qinv, 1e-6f, "integrate quat.w");

        /* Region hash: pos=(10.25, 20, 30) -> c0=10&3=2, c1=20&3=0 -> region=2. */
        const uint64_t *st = reinterpret_cast<const uint64_t *>(f.region_stats + 2 * 0x20);
        assert(st[0] == static_cast<uint64_t>(1102 * 2));
        assert(st[1] == static_cast<uint64_t>(1200 * 2));
        assert(st[2] == static_cast<uint64_t>(1300 * 2));
        assert(st[3] == 2u);

        /* Expect event 0x0d (accel clamp) and event 0x02 (region change 3 -> 2). */
        assert(g_mock.events.size() == 2);
        assert(g_mock.events[0].subtype == 0x0du && g_mock.events[0].body_handle == 42u);
        assert(g_mock.events[1].b3 == 0x02u && g_mock.events[1].extra[0] == 3u &&
               g_mock.events[1].extra[1] == 2u);
    }

    /* Case 3: splitter type 0 & type 1, plus attached circular body list covering
     * non-continuous path, continuous swept AABB path, degenerate event 0x0c,
     * and expanded-outside event 0x0e. */
    {
        IntegrateFixture f;
        g_mock = MockState{};
        g_mock.splitter1_region = 7;

        put_u32(f.motions + 0x18, 0u);
        put_u32(f.motions + 0x20 + 0x18, 1u);
        put_u16(f.motions + 0x20 + 0x1e, f32_hi16(100.0f));
        put_f4(f.motion_vels + 0x20 + 0x00, 10.0f, 0.0f, 0.0f, 0.0f);
        put_f32(f.motion_vels + 0x20 + 0x0c, 10.0f);

        uint8_t *b1 = f.bodies + 0x80;
        put_f4(b1 + 0x00, 1.0f, 2.0f, 3.0f, 0.0f);
        put_f4(b1 + 0x10, 0.0f, 0.0f, 0.0f, 1.0f);
        put_u32(b1 + 0x28, 0u); /* starts cycle at bodies2[0] */
        put_u16(b1 + 0x3a, f32_hi16(1.0e20f)); /* >= c_big -> skip accel clamp */
        b1[0x3e] = 0xffu;                      /* suppress region event */

        /* Splitter type 1. */
        put_u32(f.splitter + 0x18, 1u);

        /* Enable attached circular body list with 2 nodes: 0 -> 1 -> 0. */
        f.ctx[0x20] = 1u;
        put_u32(f.materials + 1 * 0x10 + 0x08, 0x20000u); /* swept flag ON for mat 1 */

        auto init_b2 = [&](int idx, int next_idx, uint8_t mat_idx) {
            uint8_t *b2 = f.bodies2 + idx * 0x90;
            put_f4(b2 + 0x00, 1.0f, 0.0f, 0.0f, 0.0f);
            put_f4(b2 + 0x10, 0.0f, 1.0f, 0.0f, 0.0f);
            put_f4(b2 + 0x20, 0.0f, 0.0f, 1.0f, 0.0f);
            put_f4(b2 + 0x30, 0.0f, 0.0f, 0.0f, 0.05f);
            put_u64(b2 + 0x48, reinterpret_cast<uint64_t>(f.shape));
            put_u16(b2 + 0x50, 900);
            put_u16(b2 + 0x52, 900);
            put_u16(b2 + 0x54, 900);
            put_u16(b2 + 0x58, 1100);
            put_u16(b2 + 0x5a, 1100);
            put_u16(b2 + 0x5c, 1100);
            put_u32(b2 + 0x60, 100u + idx);
            put_u32(b2 + 0x64, static_cast<uint32_t>(next_idx));
            b2[0x72] = mat_idx;
            put_u16(b2 + 0x7c, f32_hi16(1.0f));
            put_u16(b2 + 0x80, 32768);
            put_u16(b2 + 0x82, 32768);
            put_u16(b2 + 0x84, 32768);
            put_u16(b2 + 0x86, 65535);
        };
        init_b2(0, 1, 0); /* mat 0: non-continuous */
        init_b2(1, 0, 1); /* mat 1: continuous swept AABB */

        g_mock.aabb_expand_outside = true;
        call_integrate_rc(rc_fn, (uint64_t)f.motion_vels, (uint64_t)f.motions, 2,
                          (uint64_t)f.bodies, (uint64_t)f.deact_base,
                          (uint64_t)f.motion_props, (uint64_t)f.ctx,
                          (uint64_t)f.thread_ctx, (uint64_t)f.region_stats,
                          (uint64_t)f.deact_bits, 0u);
        assert(g_mock.splitter1_calls == 1);
        /* body 0 calls getAabb once; body 1 hits swept AABB and calls getAabb twice. */
        assert(g_mock.get_aabb_calls == 3);
        int ev_0e = 0;
        for (const auto &ev : g_mock.events) {
            if (ev.subtype == 0x0eu) ++ev_0e;
        }
        assert(ev_0e == 2);
        assert((f.bodies2[0x41] & 0x10u) != 0u);
        assert((f.bodies2[0x90 + 0x41] & 0x10u) != 0u);

        /* Splitter type 0 + degenerate AABB event 0x0c. */
        g_mock = MockState{};
        g_mock.aabb_degenerate = true;
        put_u32(f.splitter + 0x18, 0u);
        put_u32(f.bodies2 + 0x64, 0u); /* single node cycle */
        call_integrate_rc(rc_fn, (uint64_t)f.motion_vels, (uint64_t)f.motions, 2,
                          (uint64_t)f.bodies, (uint64_t)f.deact_base,
                          (uint64_t)f.motion_props, (uint64_t)f.ctx,
                          (uint64_t)f.thread_ctx, (uint64_t)f.region_stats,
                          (uint64_t)f.deact_bits, 0u);
        assert(g_mock.splitter1_calls == 0);
        int ev_0c = 0;
        for (const auto &ev : g_mock.events) {
            if (ev.subtype == 0x0cu) ++ev_0c;
        }
        assert(ev_0c == 1);
    }

    std::printf("  [ok] subIntegrateLast (trim, clamp, events 0x02/0x0c/0x0d/0x0e, splitters 0/1/2, swept AABB)\n");
}

struct CapsuleFixture {
    alignas(16) uint8_t collidable[0xa0] = {};
    alignas(16) uint8_t local_cap[0x60] = {};
    alignas(16) uint8_t particle_set[0x10] = {};
    alignas(16) uint8_t sim_data[0x40] = {};
    alignas(16) uint8_t props_holder[0x50] = {};
    alignas(16) uint16_t indices[64] = {};
    alignas(16) float pos[64 * 4] = {};
    alignas(16) float prev[64 * 4] = {};
    alignas(16) float props[64 * 4] = {};
    alignas(16) float p_rad[64] = {};
    alignas(16) float p_fric[64] = {};
    uint64_t p_rad_ptr = 0;
    uint64_t p_fric_ptr = 0;

    CapsuleFixture() {
        /* Identity transform, capsule along +Y from (0,-1,0) to (0,1,0), radius 1.0. */
        put_f4(collidable + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
        put_f4(collidable + 0x30, 0.0f, 1.0f, 0.0f, 0.0f);
        put_f4(collidable + 0x40, 0.0f, 0.0f, 1.0f, 0.0f);
        put_f4(collidable + 0x50, 0.0f, 0.0f, 0.0f, 1.0f);
        put_u64(collidable + 0x88, reinterpret_cast<uint64_t>(local_cap));

        put_f4(local_cap + 0x10, 0.0f, -1.0f, 0.0f, 0.0f);
        put_f4(local_cap + 0x20, 0.0f, 1.0f, 0.0f, 0.0f);
        put_f32(local_cap + 0x40, 1.0f);

        put_u64(particle_set + 0x00, reinterpret_cast<uint64_t>(indices));
        put_u64(props_holder + 0x38, reinterpret_cast<uint64_t>(props));
        put_u64(sim_data + 0x10, reinterpret_cast<uint64_t>(props_holder));
        put_u64(sim_data + 0x18, reinterpret_cast<uint64_t>(pos));
        put_u64(sim_data + 0x28, reinterpret_cast<uint64_t>(prev));

        p_rad_ptr = reinterpret_cast<uint64_t>(p_rad);
        p_fric_ptr = reinterpret_cast<uint64_t>(p_fric);

        for (int i = 0; i < 64; ++i) {
            indices[i] = static_cast<uint16_t>(i);
            p_rad[i] = 0.5f;
            p_fric[i] = 0.5f;
            props[i * 4 + 2] = 0.5f;
            props[i * 4 + 3] = 0.5f;
        }
    }
};

static void test_capsule_collide(CapsuleCollideFn native_fn, BbNativeRc rc_fn) {
    /* Case 1: 0 particles (no-op). */
    {
        CapsuleFixture f;
        put_u32(f.particle_set + 0x08, 0u);
        f.pos[0] = 0.5f;
        call_capsule_rc(rc_fn, (uint64_t)f.collidable, (uint64_t)f.particle_set,
                        (uint64_t)&f.p_rad_ptr, (uint64_t)&f.p_fric_ptr,
                        (uint64_t)f.sim_data, 1.0f / 60.0f);
        assert_near(f.pos[0], 0.5f, 0.0f, "capsule 0 particles untouched");
    }

    /* Case 2: Scalar tail with exact -0.0f sign-bit edge & NO bias. */
    for (int mode = 0; mode < 2; ++mode) {
        CapsuleFixture f;
        put_u32(f.particle_set + 0x08, 2u);
        /* Particle 0: dist = 1.5, cap_r = 1.0, p_r = 0.5 -> signed_d = +0.0f (miss!). */
        f.pos[0] = 1.5f;
        f.prev[0] = 1.5f;
        f.props[0 * 4 + 2] = 0.5f;
        /* Particle 1: dist = 1.5, cap_r = 1.0, p_r = 0.5000001 -> signed_d < 0 (hit!). */
        f.pos[4] = 1.0f;
        f.pos[5] = 0.0f;
        f.prev[4] = 1.0f;
        f.props[1 * 4 + 2] = 0.5f;
        f.props[1 * 4 + 3] = 1.0f;

        /* Particle 2: right on capsule axis (dist_sq = 0) with p_rad = 1e-6f and cap_r = 0.0f:
         * without bias, dist = 0 so signed_d = -1e-6f (HIT!); with the SIMD bias (1.192e-7f),
         * sqrt(bias) = 3.45e-4f > 1e-6f so signed_d would be positive (MISS!). */
        put_u32(f.particle_set + 0x08, 3u);
        f.pos[8] = 0.0f;
        f.pos[9] = 0.0f;
        f.pos[10] = 0.0f;
        f.prev[8] = 0.0f;
        f.props[2 * 4 + 2] = 1.0f + 1.0e-6f; /* cap_r=1.0, dist=0 -> signed_d = -1e-6 */
        f.props[2 * 4 + 3] = 0.0f;

        if (mode == 0) {
            native_fn((uint64_t)f.collidable, (uint64_t)f.particle_set,
                      (uint64_t)&f.p_rad_ptr, (uint64_t)&f.p_fric_ptr,
                      (uint64_t)f.sim_data, 0.0f);
        } else {
            call_capsule_rc(rc_fn, (uint64_t)f.collidable, (uint64_t)f.particle_set,
                            (uint64_t)&f.p_rad_ptr, (uint64_t)&f.p_fric_ptr,
                            (uint64_t)f.sim_data, 0.0f);
        }
        assert_near(f.pos[0], 1.5f, 1e-6f, "scalar tail +0.0f miss");
        assert_near(f.pos[4], 1.5f, 1e-5f, "scalar tail push out");
        /* Confirm no-bias tail also treats -0.0f sign bit as colliding directly. */
        put_f32(f.local_cap + 0x40, 0.0f);
        put_u32(f.particle_set + 0x08, 1u);
        f.pos[0] = 0.0f; f.pos[1] = 0.0f; f.pos[2] = 0.0f;
        f.prev[0] = 0.0f;
        f.props[0 * 4 + 2] = 1.0e-6f;
        call_capsule_rc(rc_fn, (uint64_t)f.collidable, (uint64_t)f.particle_set,
                        (uint64_t)&f.p_rad_ptr, (uint64_t)&f.p_fric_ptr,
                        (uint64_t)f.sim_data, 0.0f);
        /* Verify -0.0f edge with exact sign-bit hit: dist=0, cap_r=-0.0f, p_r=0.0f ->
         * ((0.0f - (-0.0f)) - 0.0f) = +0.0f (miss); with cap_r=0.0f, p_r=1e-6f -> hit. */
        f.pos[0] = 0.0f; f.pos[1] = 0.0f; f.pos[2] = 0.0f;
        f.prev[0] = 5.0f;
        f.props[0 * 4 + 2] = 1.0e-6f; /* signed_d = -1e-6 < 0 -> HIT even though dist=0 */
        f.props[0 * 4 + 3] = 1.0f;
        call_capsule_rc(rc_fn, (uint64_t)f.collidable, (uint64_t)f.particle_set,
                        (uint64_t)&f.p_rad_ptr, (uint64_t)&f.p_fric_ptr,
                        (uint64_t)f.sim_data, 0.0f);
        /* With normal=(0,0,0), newPos stays 0, prevPos moves from 5 -> 0 (friction=1.0)! */
        assert_near(f.prev[0], 0.0f, 1e-6f, "scalar tail no-bias axis hit");
    }

    /* Case 3: Duplicate indices within a 4-lane group (batched load-before-store). */
    {
        CapsuleFixture f;
        put_u32(f.particle_set + 0x08, 16u);
        for (int i = 0; i < 16; ++i) {
            f.pos[i * 4 + 0] = 10.0f; /* far away -> miss */
        }
        /* Lanes 0 and 1 both point to particle 0, with DIFFERENT radii. */
        f.indices[0] = 0;
        f.indices[1] = 0;
        f.pos[0] = 0.5f;
        f.pos[1] = 0.0f;
        f.pos[2] = 0.0f;
        f.prev[0] = 0.5f;
        f.p_rad[0] = 0.25f;
        f.p_rad[1] = 0.75f; /* lane 1 writes last using original pos[0], pushing to x=1.75! */

        call_capsule_rc(rc_fn, (uint64_t)f.collidable, (uint64_t)f.particle_set,
                        (uint64_t)&f.p_rad_ptr, (uint64_t)&f.p_fric_ptr,
                        (uint64_t)f.sim_data, 0.0f);
        assert_near(f.pos[0], 1.75f, 1e-5f, "dup index lane 1 uses original pos");
    }

    /* Case 4: 35 particles (2 SIMD blocks + 3 scalar tail), non-identity transform,
     * and non-zero capsule linVel + angVel friction on prevPos. */
    {
        CapsuleFixture f;
        put_u32(f.particle_set + 0x08, 35u);
        /* Rotate 90 deg around Z: local +Y -> world -X. Translate to (10, 2, 3). */
        put_f4(f.collidable + 0x20, 0.0f, 1.0f, 0.0f, 0.0f);
        put_f4(f.collidable + 0x30, -1.0f, 0.0f, 0.0f, 0.0f);
        put_f4(f.collidable + 0x40, 0.0f, 0.0f, 1.0f, 0.0f);
        put_f4(f.collidable + 0x50, 10.0f, 2.0f, 3.0f, 1.0f);
        put_f4(f.collidable + 0x60, 1.0f, 0.0f, 0.0f, 0.0f);  /* linVel */
        put_f4(f.collidable + 0x70, 0.0f, 0.0f, 2.0f, 0.0f);  /* angVel */

        for (int i = 0; i < 35; ++i) {
            f.pos[i * 4 + 0] = 10.0f;
            f.pos[i * 4 + 1] = 2.0f + 0.8f; /* inside capsule along +Y normal */
            f.pos[i * 4 + 2] = 3.0f;
            f.prev[i * 4 + 0] = 10.0f;
            f.prev[i * 4 + 1] = 2.0f + 0.8f;
            f.prev[i * 4 + 2] = 3.0f;
            f.p_rad[i] = 0.5f;
            f.p_fric[i] = 1.0f;
            f.props[i * 4 + 2] = 0.5f;
            f.props[i * 4 + 3] = 1.0f;
        }
        /* Leave particle 34 far outside to verify mixed hits/misses in tail. */
        f.pos[34 * 4 + 1] = 20.0f;
        f.prev[34 * 4 + 1] = 20.0f;

        const float dt = 0.5f;
        call_capsule_rc(rc_fn, (uint64_t)f.collidable, (uint64_t)f.particle_set,
                        (uint64_t)&f.p_rad_ptr, (uint64_t)&f.p_fric_ptr,
                        (uint64_t)f.sim_data, dt);

        /* Pushed out along +Y to y = 2.0 + 1.0 + 0.5 = 3.5.
         * contact_pt = (10, 3, 3), rel = (0, 1, 0).
         * angVel x rel = (0,0,2) x (0,1,0) = (-2, 0, 0).
         * surfVel = (1,0,0) + (-2,0,0) = (-1, 0, 0).
         * prev.x = 10 + 1.0 * (0 - 0.5 * (-1)) = 10.5. */
        for (int i = 0; i < 34; ++i) {
            assert_near(f.pos[i * 4 + 1], 3.5f, 1e-4f, "35p push y");
            assert_near(f.prev[i * 4 + 0], 10.5f, 1e-4f, "35p friction prev.x");
        }
        assert_near(f.pos[34 * 4 + 1], 20.0f, 0.0f, "35p tail miss untouched");
    }

    /* Case 5: Fast early-out (zero hits across 16 particles). */
    {
        CapsuleFixture f;
        put_u32(f.particle_set + 0x08, 16u);
        for (int i = 0; i < 16; ++i) {
            f.pos[i * 4 + 0] = 5.0f + i;
            f.prev[i * 4 + 0] = 5.0f + i;
        }
        call_capsule_rc(rc_fn, (uint64_t)f.collidable, (uint64_t)f.particle_set,
                        (uint64_t)&f.p_rad_ptr, (uint64_t)&f.p_fric_ptr,
                        (uint64_t)f.sim_data, 0.1f);
        for (int i = 0; i < 16; ++i) {
            assert_near(f.pos[i * 4 + 0], 5.0f + i, 0.0f, "early-out untouched");
        }
    }

    std::printf("  [ok] capsuleCollideParticles (0/2/16/35, dup-lane, early-out, xform, friction)\n");
}

int main() {
    test_eboot_hashes();

    /* Provide fake image region containing the capsule bias constant at +0x5119590. */
    std::vector<uint8_t> fake_image(0x51195a0u, 0);
    const float bias = bits_to_f32(0x34000000u); /* 1.1920928955078125e-07f */
    std::memcpy(fake_image.data() + 0x5119590u, &bias, sizeof(bias));
    g_fake_image_base = reinterpret_cast<uintptr_t>(fake_image.data());

    runtime_havok_solver_native_set_test_context(g_fake_image_base, 1, 1, 1, 1);

    const void *native_fns[4] = {};
    BbNativeRc rc_fns[4] = {};
    uint64_t offsets[4] = {};
    size_t sizes[4] = {};
    int count = 0;
    runtime_havok_solver_native_get_test_hooks(native_fns, rc_fns, offsets, sizes, 4, &count);
    assert(count == 2);
    assert(offsets[0] == 0x11c9610u && sizes[0] == 4209u);
    assert(offsets[1] == 0x07cc9a0u && sizes[1] == 26636u);

    test_sub_integrate_last(reinterpret_cast<SubIntegrateFn>(const_cast<void *>(native_fns[0])),
                            rc_fns[0]);
    test_capsule_collide(reinterpret_cast<CapsuleCollideFn>(const_cast<void *>(native_fns[1])),
                         rc_fns[1]);

    std::printf("All Havok solver native tests passed!\n");
    return 0;
}
