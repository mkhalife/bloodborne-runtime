/* Standalone unit tests for Havok contact constraint solver port in
 * runtime_havok_contact_native.c (0x11a7100, ContactConstraintSolver::solveJacobians).
 *
 * Build & run (macOS arm64):
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -arch arm64 -DBB_HAVE_BBCPU \
 *      -DBB_HAVOK_NATIVE_TEST_EXPORTS \
 *      -Ibloodborne-ios/runtime/src -Ibloodborne-ios/runtime/bbcpu/src \
 *      -c bloodborne-ios/runtime/src/runtime_havok_contact_native.c \
 *      -o /tmp/runtime_havok_contact_native.o
 *   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -arch arm64 \
 *      -DBB_HAVOK_NATIVE_TEST_EXPORTS \
 *      bloodborne-ios/runtime/tests/test_havok_contact_native.cpp \
 *      /tmp/runtime_havok_contact_native.o -lm -o /tmp/test_havok_contact_native
 *   /tmp/test_havok_contact_native
 */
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
using NativeSolveFn = void *(*)(uint64_t, uint8_t *, uint64_t, const uint8_t *,
                                uint8_t *, uint8_t *, uint8_t *);

struct RegisteredHook {
    const void *native_fn = nullptr;
    BbNativeRc rc_fn = nullptr;
    size_t excl_size = 0;
};

static std::unordered_map<uint64_t, RegisteredHook> g_hooks;
static int g_mock_native_calls = 0;
static uintptr_t g_mock_image_base = 0x100000000ull;

/* Mock call capture state */
static int g_license_init_calls = 0;
static int g_license_init_set_value = 0;
static uintptr_t g_license_init_arg = 0;

static constexpr uintptr_t MOCK_MAX_IMP_FN = 0xdead000100000048ull;
static constexpr uintptr_t MOCK_ENQUEUE_FN = 0xdead000200000028ull;
static constexpr uintptr_t MOCK_SOLVED_FN = 0xdead000300000040ull;

static int g_max_imp_calls = 0;
static uint64_t g_max_imp_args[5] = {};
static float g_max_imp_raw_val = 0.0f;
static float g_max_imp_clamped_val = 0.0f;
static uint32_t g_max_imp_event_flag = 0;
static uintptr_t g_max_imp_event_schema = 0;
static uintptr_t g_max_imp_event_cache = 0;

static int g_enqueue_calls = 0;
static uint64_t g_enqueue_args[2] = {};
static uint8_t g_enqueue_evt[32] = {};

static int g_solved_calls = 0;
static uint64_t g_solved_gpr[6] = {};
static uint8_t g_solved_xmm0[16] = {};
static float g_solved_imp_buf[4] = {};
static uintptr_t g_solved_event_schema = 0;
static uintptr_t g_solved_event_cache = 0;

static BbCpu *g_expected_cpu = nullptr;

static void reset_call_captures() {
    g_license_init_calls = 0;
    g_license_init_arg = 0;
    g_max_imp_calls = 0;
    std::memset(g_max_imp_args, 0, sizeof(g_max_imp_args));
    g_max_imp_raw_val = 0.0f;
    g_max_imp_clamped_val = 0.0f;
    g_max_imp_event_flag = 0;
    g_max_imp_event_schema = 0;
    g_max_imp_event_cache = 0;
    g_enqueue_calls = 0;
    std::memset(g_enqueue_args, 0, sizeof(g_enqueue_args));
    std::memset(g_enqueue_evt, 0, sizeof(g_enqueue_evt));
    g_solved_calls = 0;
    std::memset(g_solved_gpr, 0, sizeof(g_solved_gpr));
    std::memset(g_solved_xmm0, 0, sizeof(g_solved_xmm0));
    std::memset(g_solved_imp_buf, 0, sizeof(g_solved_imp_buf));
    g_solved_event_schema = 0;
    g_solved_event_cache = 0;
}

static uint64_t handle_abi_call(uintptr_t fn, int count, const uint64_t *args) {
    if (fn == g_mock_image_base + 0x11ae440u) {
        assert(count == 1);
        ++g_license_init_calls;
        g_license_init_arg = args[0];
        *reinterpret_cast<uint8_t *>(args[0]) = static_cast<uint8_t>(g_license_init_set_value);
        return 0;
    }
    if (fn == MOCK_MAX_IMP_FN) {
        assert(count == 5);
        ++g_max_imp_calls;
        for (int i = 0; i < 5; ++i) g_max_imp_args[i] = args[i];
        const auto *ev = reinterpret_cast<const uint8_t *>(args[2]);
        std::memcpy(&g_max_imp_event_schema, ev + 0x00, 8);
        std::memcpy(&g_max_imp_event_cache, ev + 0x10, 8);
        std::memcpy(&g_max_imp_event_flag, ev + 0x1c, 4);
        std::memcpy(&g_max_imp_raw_val, reinterpret_cast<const void *>(args[3]), 4);
        std::memcpy(&g_max_imp_clamped_val, reinterpret_cast<const void *>(args[4]), 4);
        return 0;
    }
    if (fn == MOCK_ENQUEUE_FN) {
        assert(count == 2);
        ++g_enqueue_calls;
        g_enqueue_args[0] = args[0];
        g_enqueue_args[1] = args[1];
        std::memcpy(g_enqueue_evt, reinterpret_cast<const void *>(args[1]), 26);
        return 0;
    }
    std::fprintf(stderr, "Unexpected ABI call: 0x%llx (count=%d)\n",
                 static_cast<unsigned long long>(fn), count);
    std::abort();
}

extern "C" {
int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uint64_t address, const void *fn) { g_hooks[address].native_fn = fn; }
void bbcpu_set_native_rc(uint64_t address, BbNativeRc fn) { g_hooks[address].rc_fn = fn; }
void bbcpu_recomp_exclude(uint64_t address, size_t size) { g_hooks[address].excl_size = size; }
void bbcpu_note_native_call(void) { ++g_mock_native_calls; }
void bbcpu_note_native_call_cpu(BbCpu *cpu) {
    assert(cpu != nullptr);
    ++g_mock_native_calls;
}
uint64_t bbcpu_call_abi(uintptr_t fn, int count, const uint64_t *args) {
    return handle_abi_call(fn, count, args);
}
uint64_t bbcpu_call_abi_cpu(BbCpu *cpu, uintptr_t fn, int count, const uint64_t *args) {
    assert(cpu == g_expected_cpu);
    return handle_abi_call(fn, count, args);
}
void bbcpu_call_full(uintptr_t fn, const uint64_t gpr[6], const uint8_t xmm[8][16],
                     uint64_t out_gpr[2], uint8_t out_xmm[2][16]) {
    assert(fn == MOCK_SOLVED_FN);
    ++g_solved_calls;
    std::memcpy(g_solved_gpr, gpr, sizeof(g_solved_gpr));
    std::memcpy(g_solved_xmm0, xmm[0], 16);
    for (int i = 1; i < 8; ++i) {
        for (int b = 0; b < 16; ++b) assert(xmm[i][b] == 0);
    }
    const auto *ev = reinterpret_cast<const uint8_t *>(gpr[2]);
    std::memcpy(&g_solved_event_schema, ev + 0x00, 8);
    std::memcpy(&g_solved_event_cache, ev + 0x10, 8);
    std::memcpy(g_solved_imp_buf, reinterpret_cast<const void *>(gpr[3]), 16);
    if (out_gpr) {
        out_gpr[0] = 0;
        out_gpr[1] = 0;
    }
    if (out_xmm) std::memset(out_xmm, 0, 32);
}

void runtime_havok_contact_native_load(uint64_t image_base);
void runtime_havok_contact_native_report(void);
void runtime_havok_contact_native_set_test_license_flag(uint8_t *flag_ptr, uint64_t image_base);
void runtime_havok_contact_native_get_test_hook(const void **out_native, BbNativeRc *out_rc,
                                                uint64_t *out_offset, size_t *out_size);
} /* extern "C" */

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

static void write_u16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); }
static void write_u32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
static void write_u64(uint8_t *p, uint64_t v) { std::memcpy(p, &v, 8); }
static void write_f32(uint8_t *p, float v) { std::memcpy(p, &v, 4); }
static void write_f4(uint8_t *p, float x, float y, float z, float w) {
    write_f32(p + 0, x);
    write_f32(p + 4, y);
    write_f32(p + 8, z);
    write_f32(p + 12, w);
}
static float read_f32(const uint8_t *p) {
    float v = 0.0f;
    std::memcpy(&v, p, 4);
    return v;
}
static uint16_t read_u16(const uint8_t *p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

static bool approx(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

struct BodyVel {
    float lin[3];
    float ang[3];
    uint16_t inv_i[3];
    uint16_t inv_m;
};
static_assert(sizeof(BodyVel) == 32, "BodyVel must be 32 bytes");

static void set_body(uint8_t *slot, float lx, float ly, float lz,
                     float ax, float ay, float az,
                     float iix, float iiy, float iiz, float im) {
    write_f32(slot + 0x00, lx);
    write_f32(slot + 0x04, ly);
    write_f32(slot + 0x08, lz);
    write_f32(slot + 0x0c, ax);
    write_f32(slot + 0x10, ay);
    write_f32(slot + 0x14, az);
    write_u16(slot + 0x18, f32_to_bf16(iix));
    write_u16(slot + 0x1a, f32_to_bf16(iiy));
    write_u16(slot + 0x1c, f32_to_bf16(iiz));
    write_u16(slot + 0x1e, f32_to_bf16(im));
}

struct BatchFixture {
    alignas(16) uint8_t batch[0x40];
    alignas(4096) uint8_t schema_chunk[0x1000];
    alignas(4096) uint8_t imp_chunk[0x1000];

    void reset(uint8_t batch_type = 5, uint16_t schema_count = 1, uint32_t total_imp_floats = 64) {
        std::memset(batch, 0, sizeof(batch));
        std::memset(schema_chunk, 0, sizeof(schema_chunk));
        std::memset(imp_chunk, 0, sizeof(imp_chunk));
        write_u64(batch + 0x00, reinterpret_cast<uintptr_t>(schema_chunk));
        write_u16(batch + 0x08, 0);
        write_u16(batch + 0x0a, schema_count);
        write_u32(batch + 0x0c, schema_count);
        write_u64(batch + 0x10, 0);
        batch[0x18] = batch_type;

        write_u64(batch + 0x20, reinterpret_cast<uintptr_t>(imp_chunk));
        write_u16(batch + 0x28, 0);
        write_u16(batch + 0x2a, static_cast<uint16_t>(total_imp_floats));
        write_u32(batch + 0x2c, total_imp_floats);
    }
    uint8_t *schema() { return schema_chunk + 0x20; }
    uint8_t *imp() { return imp_chunk + 0x20; }
};

struct ListenerWorld {
    alignas(16) uint8_t thread_ctx[0x400];
    alignas(16) uint8_t world[0x300];
    alignas(16) uint8_t max_imp_listener[16];
    alignas(16) uint8_t max_imp_vt[0x60];
    alignas(16) uint8_t solved_listener[16];
    alignas(16) uint8_t solved_vt[0x60];
    alignas(16) uint8_t event_stream[16];
    alignas(16) uint8_t event_stream_vt[0x40];

    void init(uint32_t mask = 0x1u) {
        std::memset(this, 0, sizeof(*this));
        write_u64(thread_ctx + 0x30, reinterpret_cast<uintptr_t>(world));
        write_u64(thread_ctx + 0x380, reinterpret_cast<uintptr_t>(event_stream));

        write_u64(max_imp_vt + 0x48, MOCK_MAX_IMP_FN);
        write_u64(max_imp_listener, reinterpret_cast<uintptr_t>(max_imp_vt));
        write_u32(world + 0x2a8, mask);
        write_u32(world + 0x2ac, 1);
        write_u32(world + 0x2b0, mask);
        write_u64(world + 0x2b8, reinterpret_cast<uintptr_t>(max_imp_listener));

        write_u64(solved_vt + 0x40, MOCK_SOLVED_FN);
        write_u64(solved_listener, reinterpret_cast<uintptr_t>(solved_vt));
        write_u32(world + 0x220, mask);
        write_u32(world + 0x224, 1);
        write_u32(world + 0x228, mask);
        write_u64(world + 0x230, reinterpret_cast<uintptr_t>(solved_listener));

        write_u64(event_stream_vt + 0x28, MOCK_ENQUEUE_FN);
        write_u64(event_stream, reinterpret_cast<uintptr_t>(event_stream_vt));
    }
};

static void *call_solver(bool use_rc, NativeSolveFn native_fn, BbNativeRc rc_fn,
                         uint8_t *thread_ctx, const uint8_t *step_info,
                         uint8_t *batch_head, uint8_t *vel0, uint8_t *vel1) {
    if (!use_rc) {
        g_expected_cpu = nullptr;
        return native_fn(0x1111, thread_ctx, 0x2222, step_info, batch_head, vel0, vel1);
    }
    alignas(16) uint8_t fake_stack[64];
    std::memset(fake_stack, 0, sizeof(fake_stack));
    constexpr uint64_t SENTINEL_RIP = 0xfeedfacecafebeefull;
    write_u64(fake_stack + 0, SENTINEL_RIP);
    write_u64(fake_stack + 8, reinterpret_cast<uintptr_t>(vel1));

    BbCpu cpu;
    std::memset(&cpu, 0, sizeof(cpu));
    cpu.regs.r[7] = 0x1111;
    cpu.regs.r[6] = reinterpret_cast<uintptr_t>(thread_ctx);
    cpu.regs.r[2] = 0x2222;
    cpu.regs.r[1] = reinterpret_cast<uintptr_t>(step_info);
    cpu.regs.r[8] = reinterpret_cast<uintptr_t>(batch_head);
    cpu.regs.r[9] = reinterpret_cast<uintptr_t>(vel0);
    cpu.regs.r[4] = reinterpret_cast<uintptr_t>(fake_stack);

    g_expected_cpu = &cpu;
    const int before = g_mock_native_calls;
    rc_fn(&cpu);
    assert(g_mock_native_calls == before + 1);
    assert(cpu.regs.rip == SENTINEL_RIP);
    assert(cpu.regs.r[4] == reinterpret_cast<uintptr_t>(fake_stack + 8));
    g_expected_cpu = nullptr;
    return reinterpret_cast<void *>(cpu.regs.r[0]);
}

static bool verify_eboot_hashes() {
    const char *chosen = std::getenv("BB_EBOOT_ELF");
    if (!chosen || !*chosen) {
        std::printf("  [skip] BB_EBOOT_ELF not set\n");
        return false;
    }
    std::ifstream probe(chosen, std::ios::binary);
    if (!probe.good()) {
        std::printf("  [skip] eboot.elf not readable at BB_EBOOT_ELF\n");
        return false;
    }
    probe.close();

    std::ifstream f(chosen, std::ios::binary | std::ios::ate);
    assert(f.good());
    const auto sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> elf(sz);
    f.read(reinterpret_cast<char *>(elf.data()), static_cast<std::streamsize>(sz));

    uint64_t e_phoff = 0;
    uint16_t e_phentsize = 0, e_phnum = 0;
    std::memcpy(&e_phoff, elf.data() + 32, 8);
    std::memcpy(&e_phentsize, elf.data() + 54, 2);
    std::memcpy(&e_phnum, elf.data() + 56, 2);

    auto read_va = [&](uint64_t va, size_t len) -> const uint8_t * {
        for (uint16_t i = 0; i < e_phnum; ++i) {
            const uint8_t *ph = elf.data() + e_phoff + i * e_phentsize;
            uint32_t p_type = 0;
            uint64_t p_offset = 0, p_vaddr = 0, p_filesz = 0;
            std::memcpy(&p_type, ph + 0, 4);
            std::memcpy(&p_offset, ph + 8, 8);
            std::memcpy(&p_vaddr, ph + 16, 8);
            std::memcpy(&p_filesz, ph + 32, 8);
            if (p_type == 1 && va >= p_vaddr && va + len <= p_vaddr + p_filesz) {
                return elf.data() + p_offset + (va - p_vaddr);
            }
        }
        return nullptr;
    };

    struct Check {
        const char *name;
        uint64_t addr;
        size_t len;
        uint64_t expected;
    };
    const Check checks[] = {
        {"solveJacobians", 0x11a7100u, 10228u, 0x96cfcf43a4171264ull},
        {"stream_init", 0x10c0070u, 51u, 0x182c700859d9f84cull},
        {"stream_next_pref", 0x10c00b0u, 84u, 0x0dfa9671277e244dull},
        {"stream_next", 0x10c0460u, 70u, 0x0e8704ecd2bc5d03ull},
    };
    for (const auto &c : checks) {
        const uint8_t *p = read_va(c.addr, c.len);
        assert(p != nullptr);
        const uint64_t h = fnv1a_64(p, c.len);
        if (h != c.expected) {
            std::fprintf(stderr, "Hash mismatch for %s: got 0x%016llx expected 0x%016llx\n",
                         c.name, static_cast<unsigned long long>(h),
                         static_cast<unsigned long long>(c.expected));
            std::abort();
        }
    }

    /* Also test runtime_havok_contact_native_load() on a synthetic base holding real bytes. */
    std::vector<uint8_t> image(0x11b0000u, 0);
    for (const auto &c : checks) {
        const uint8_t *p = read_va(c.addr, c.len);
        std::memcpy(image.data() + c.addr, p, c.len);
    }
    setenv("BB_NATIVE_HAVOK", "1", 1);
    g_hooks.clear();
    const uint64_t base = reinterpret_cast<uintptr_t>(image.data());
    runtime_havok_contact_native_load(base);
    auto it = g_hooks.find(base + 0x11a7100u);
    assert(it != g_hooks.end());
    assert(it->second.native_fn != nullptr);
    assert(it->second.rc_fn != nullptr);
    assert(it->second.excl_size == 10228u);
    runtime_havok_contact_native_report();

    std::printf("  [PASS] eboot.elf FNV-1a hashes + load/report verified (%s)\n", chosen);
    return true;
}

static void test_license_gate(bool use_rc, NativeSolveFn native_fn, BbNativeRc rc_fn) {
    uint8_t flag = 0;
    runtime_havok_contact_native_set_test_license_flag(&flag, g_mock_image_base);

    alignas(16) uint8_t step_info[0x40] = {};
    alignas(16) uint8_t vel0[64] = {};
    alignas(16) uint8_t vel1[64] = {};
    set_body(vel0, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);

    BatchFixture fx;
    fx.reset(7, 1, 16);
    uint8_t *sc = fx.schema();
    sc[0x00] = 9; /* 1-body unclamped */
    sc[0x02] = 1;
    write_f4(sc + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
    write_f4(sc + 0x40, 0.0f, 0.0f, 0.0f, 1.0f);
    write_f4(sc + 0x50, 0.0f, 0.0f, 0.0f, 5.0f);

    /* Case A: flag=0 and callback leaves it 0 -> returns NULL without touching body. */
    reset_call_captures();
    g_license_init_set_value = 0;
    void *ret = call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
    assert(ret == nullptr);
    assert(g_license_init_calls == 1);
    assert(g_license_init_arg == reinterpret_cast<uintptr_t>(&flag));
    assert(approx(read_f32(vel0), 1.0f));

    /* Case B: flag=0 and callback sets it 1 -> runs solver. */
    reset_call_captures();
    g_license_init_set_value = 1;
    ret = call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
    assert(ret == nullptr);
    assert(g_license_init_calls == 1);
    assert(flag == 1);
    assert(approx(read_f32(vel0), 5.0f));

    /* Case C: flag already 1 -> skips callback, runs solver again. */
    reset_call_captures();
    set_body(vel0, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
    write_f32(fx.imp() + 4, 0.0f);
    ret = call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
    assert(ret == nullptr);
    assert(g_license_init_calls == 0);
    assert(approx(read_f32(vel0), 5.0f));
}

static void test_four_active_cases(bool use_rc, NativeSolveFn native_fn, BbNativeRc rc_fn) {
    uint8_t flag = 1;
    runtime_havok_contact_native_set_test_license_flag(&flag, g_mock_image_base);

    for (uint8_t mode : {uint8_t(0), uint8_t(1), uint8_t(8), uint8_t(9)}) {
        const bool is_two = (mode == 0 || mode == 8);
        const bool has_clamp = (mode == 0 || mode == 1);

        alignas(16) uint8_t step_info[0x40] = {};
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.5f, 1.0f);
        set_body(vel1, 1.0f, 2.0f, 3.0f, 0.1f, 0.2f, 0.3f, 0.5f, 0.5f, 0.5f, 0.5f);

        BatchFixture fx;
        fx.reset(3, 1, 16);
        uint8_t *sc = fx.schema();
        sc[0x00] = mode;
        sc[0x01] = 0; /* idx_a=0, idx_b=1, no neg, no resolve */
        sc[0x02] = 1; /* 1 contact point */
        sc[0x03] = 0; /* no friction */
        sc[0x06] = 128; /* clamp floor scale */
        write_u32(sc + 0x10, 0);
        write_u32(sc + 0x14, 0);
        write_f32(sc + 0x18, 4.0f); /* max_imp = 4.0 */
        write_f4(sc + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
        write_f4(sc + 0x40, 0.0f, 1.0f, 0.0f, 1.0f); /* inv_eff = 1.0 */
        write_f4(sc + 0x50, 0.0f, -1.0f, 0.0f, 10.0f); /* rhs_base = 10.0 */

        void *ret = call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(ret == nullptr);

        /* Two-body: rel_lin.x = 0 - 1 = -1; ang_b.y * j_b.y = 0.2 * (-1) = -0.2;
         * rhs = 10 - (-1.2) = 11.2.
         * One-body: lin_a.x = 0; rhs = 10. */
        const float raw_d = is_two ? 11.2f : 10.0f;
        const float expected_floor = 4.0f * (0.003921568859368563f * 128.0f);
        const float applied = has_clamp ? expected_floor : raw_d;

        assert(approx(read_f32(fx.imp() + 4), applied));
        assert(approx(read_f32(vel0 + 0x00), applied * 1.0f));
        assert(approx(read_f32(vel0 + 0x10), applied * 0.5f)); /* ang_a.y */
        if (is_two) {
            assert(approx(read_f32(vel1 + 0x00), 1.0f - applied * 0.5f));
            assert(approx(read_f32(vel1 + 0x10), 0.2f - applied * 0.5f));
        } else {
            assert(approx(read_f32(vel1 + 0x00), 1.0f));
            assert(approx(read_f32(vel1 + 0x10), 0.2f));
        }
    }

    /* Test sentinel case (e.g. 2) does not crash and skips cleanly. */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        BatchFixture fx;
        fx.reset(3, 1, 16);
        fx.schema()[0x00] = 2;
        fx.schema()[0x02] = 1;
        void *ret = call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(ret == nullptr);
    }

    /* Test allow_neg_imp (b1 & 4) with existing impulse and negative rhs. */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        BatchFixture fx;
        fx.reset(3, 1, 16);
        uint8_t *sc = fx.schema();
        sc[0x00] = 9;
        sc[0x01] = 0x04; /* allow_neg_imp */
        sc[0x02] = 1;
        write_f4(sc + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
        write_f4(sc + 0x40, 0.0f, 0.0f, 0.0f, 1.0f);
        write_f4(sc + 0x50, 0.0f, 0.0f, 0.0f, 2.0f); /* rhs = 2 - 5 = -3 */
        write_f32(fx.imp() + 4, 1.5f); /* old_imp = 1.5 -> min_bound = -1.5 */
        void *ret = call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(ret == nullptr);
        assert(approx(read_f32(fx.imp() + 4), 0.0f));
        assert(approx(read_f32(vel0 + 0x00), 3.5f));
    }

    /* Test step_info[0x20] & 1 clears impulse buffer before solve. */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        step_info[0x20] = 0x01;
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        BatchFixture fx;
        fx.reset(3, 1, 16);
        uint8_t *sc = fx.schema();
        sc[0x00] = 9;
        sc[0x02] = 1;
        write_f4(sc + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
        write_f4(sc + 0x40, 0.0f, 0.0f, 0.0f, 1.0f);
        write_f4(sc + 0x50, 0.0f, 0.0f, 0.0f, 0.0f);
        write_f32(fx.imp() + 0, 99.0f);
        write_f32(fx.imp() + 4, 88.0f);
        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(read_f32(fx.imp() + 0) == 0.0f);
        assert(read_f32(fx.imp() + 4) == 0.0f);
    }

    /* Test bf16 mass scaling (b4 & 1) and external velocity bias (b4 & 2). */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        write_f4(step_info + 0x10, 2.0f, 0.0f, 0.0f, 0.0f);
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        BatchFixture fx;
        fx.reset(3, 1, 16);
        uint8_t *sc = fx.schema();
        /* Use fric_mode = 3 (fric_off = 0x90 -> ext_off = 0xf0). */
        std::memset(sc, 0, 0x200);
        sc[0x00] = 9;
        sc[0x02] = 1;
        sc[0x03] = 3;
        sc[0x04] = 0x03; /* scaling + ext vel */
        write_f4(sc + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
        uint8_t *fp = sc + 0x60;
        write_f4(fp + 0x00, 1.0f, 0.0f, 0.0f, 1.0f); /* j0_a = (1,0,0), rhs0=1 */
        write_f4(fp + 0x20, 0.0f, 0.0f, 0.0f, 1.0f); /* inv_eff0 = 1 */
        write_f32(fp + 0x84, 100.0f);
        /* base_off = 0x20 + 0x90 + 0x40 = 0xf0.
         * Metadata header at 0xf0 with b4_ext (0xf4) = 0x03 -> ext_v at 0x100, scale at 0x110. */
        sc[0xf4] = 0x03;
        write_f4(sc + 0x100, 3.0f, 0.0f, 0.0f, 0.0f); /* ext_v.x = 3 -> bias = 3*2 = 6 */
        write_u16(sc + 0x110 + 6, f32_to_bf16(0.5f)); /* inv_m scale = 0.5 */
        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        /* rhs0 = 1 + 6 = 7, f0 = 7, lin_a.x = 7 * 0.5 = 3.5 */
        assert(approx(read_f32(vel0 + 0x00), 3.5f));
        assert(approx(read_f32(fx.imp() + 0), 1.0f));
    }
}

static void test_friction_modes(bool use_rc, NativeSolveFn native_fn, BbNativeRc rc_fn) {
    uint8_t flag = 1;
    runtime_havok_contact_native_set_test_license_flag(&flag, g_mock_image_base);

    /* Mode 0: skips friction, leaves imp_ptr[0] untouched. */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        BatchFixture fx;
        fx.reset(1, 1, 16);
        fx.schema()[0x00] = 9;
        fx.schema()[0x03] = 0;
        write_f32(fx.imp() + 0, 42.0f);
        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(read_f32(fx.imp() + 0) == 42.0f);
    }

    /* Mode 1: unscaled friction (f_norm_sq <= max_fric_sq -> imp_ptr[0] = 1.0f). */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        BatchFixture fx;
        fx.reset(1, 1, 16);
        uint8_t *sc = fx.schema();
        sc[0x00] = 9;
        sc[0x02] = 0;
        sc[0x03] = 1;
        uint8_t *fp = sc + 0x40;
        write_f4(fp + 0x00, 1.0f, 0.0f, 0.0f, 2.0f); /* rhs0 = 2 */
        write_f4(fp + 0x20, 0.0f, 0.0f, 0.0f, 1.0f); /* inv_eff0 = 1 */
        write_f4(fp + 0x30, 0.0f, 1.0f, 0.0f, 3.0f); /* rhs1 = 3 */
        write_f4(fp + 0x50, 0.0f, 0.0f, 0.0f, 1.0f); /* inv_eff1 = 1 */
        write_f4(fp + 0x60, 0.0f, 0.0f, 1.0f, 0.5f); /* jt_a.w = 0.5 */
        write_f4(fp + 0x70, 0.0f, 0.0f, 0.0f, 4.0f); /* rhs_t = 4 */
        write_f32(fp + 0x84, 10.0f); /* max_fric = 10 -> sq=100 >= 4+9+4=17 */
        write_f32(fp + 0x88, 2.0f); /* twist_scale = 2 */
        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(approx(read_f32(fx.imp() + 0), 1.0f));
        assert(approx(read_f32(vel0 + 0x00), 2.0f));
        assert(approx(read_f32(vel0 + 0x04), 3.0f));
        assert(approx(read_f32(vel0 + 0x14), 4.0f)); /* ft=2, *twist_scale(2)=4 */
    }

    /* Mode 2: scaled friction (step_flags & 2 writes cache ratio to imp_ptr[0]). */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        step_info[0x20] = 0x02;
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        BatchFixture fx;
        fx.reset(1, 1, 16);
        uint8_t *sc = fx.schema();
        sc[0x00] = 8; /* 2-body unclamped */
        sc[0x02] = 0;
        sc[0x03] = 2;
        set_body(vel1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        uint8_t *fp = sc + 0x40;
        write_f4(fp + 0x00, 1.0f, 0.0f, 0.0f, 6.0f); /* rhs0 = 6 */
        write_f4(fp + 0x20, 0.0f, 0.0f, 0.0f, 1.0f);
        write_f4(fp + 0x30, 0.0f, 1.0f, 0.0f, 8.0f); /* rhs1 = 8 */
        write_f4(fp + 0x50, 0.0f, 0.0f, 0.0f, 1.0f);
        write_f4(fp + 0x60, 0.0f, 0.0f, 1.0f, 1.0f);
        write_f4(fp + 0x70, 0.0f, 0.0f, 1.0f, 5.0f); /* rhs_t = 5 */
        write_f32(fp + 0x84, 5.0f); /* max_fric = 5 */
        write_f32(fp + 0x88, 1.0f); /* twist_scale = 1 */
        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);

        /* f0=6, f1=8, ft=5, lin_r_sq = 0.5*(36+64)=50, t_denom_sq=25, ratio=2 -> lin_frac=1, t_frac=1/15 */
        const float lin_frac = 1.0f;
        const float t_frac = 0.06666667014360428f;
        const float lin_scale = (5.0f * lin_frac) * (1.0f / std::sqrt(100.0f)); /* 0.5 */
        const float t_scale = (5.0f * t_frac) * (1.0f / 5.0f); /* 1/15 */
        const float expected_s = std::min(15.0f * t_scale, lin_scale); /* 0.5 */
        assert(approx(read_f32(fx.imp() + 0), expected_s));
        assert(approx(read_f32(vel0 + 0x00), 6.0f * lin_scale));
        assert(approx(read_f32(vel1 + 0x00), -6.0f * lin_scale));
        assert(approx(read_f32(vel0 + 0x14), 5.0f * t_scale));
        assert(approx(read_f32(vel1 + 0x14), 5.0f * t_scale));
    }

    /* Mode 3: zero-denominator guards (rhs_t == 0 and ft == 0). */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        step_info[0x20] = 0x02;
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        BatchFixture fx;
        fx.reset(1, 1, 16);
        uint8_t *sc = fx.schema();
        sc[0x00] = 9;
        sc[0x02] = 0;
        sc[0x03] = 3;
        uint8_t *fp = sc + 0x40;
        write_f4(fp + 0x00, 1.0f, 0.0f, 0.0f, 10.0f); /* rhs0 = 10 */
        write_f4(fp + 0x20, 0.0f, 0.0f, 0.0f, 1.0f);
        write_f4(fp + 0x60, 0.0f, 0.0f, 1.0f, 1.0f);
        write_f4(fp + 0x70, 0.0f, 0.0f, 0.0f, 0.0f); /* rhs_t = 0 -> zero denom */
        write_f32(fp + 0x84, 4.0f); /* max_fric = 4 */
        write_f32(fp + 0x88, 1.0f);
        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(approx(read_f32(vel0 + 0x00), 4.0f));
        assert(std::isfinite(read_f32(fx.imp() + 0)));
        assert(approx(read_f32(fx.imp() + 0), 1.0f)); /* min(15*0.4, 1.0) = 1.0 */
    }

    /* Mode 4: dynamic max_fric = total_normal_imp * fp[0x8c], plus zero max_fric guard. */
    {
        alignas(16) uint8_t step_info[0x40] = {};
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        BatchFixture fx;
        fx.reset(1, 1, 16);
        uint8_t *sc = fx.schema();
        sc[0x00] = 9;
        sc[0x02] = 1;
        sc[0x03] = 4;
        write_f4(sc + 0x20, 0.0f, 0.0f, 1.0f, 0.0f);
        write_f4(sc + 0x40, 0.0f, 0.0f, 0.0f, 1.0f);
        write_f4(sc + 0x50, 0.0f, 0.0f, 0.0f, 10.0f); /* total_normal_imp = 10 */
        uint8_t *fp = sc + 0x60;
        write_f4(fp + 0x00, 1.0f, 0.0f, 0.0f, 20.0f);
        write_f4(fp + 0x20, 0.0f, 0.0f, 0.0f, 1.0f);
        write_f32(fp + 0x8c, 0.5f); /* max_fric = 10 * 0.5 = 5 */
        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(approx(read_f32(vel0 + 0x00), 5.0f));
        assert(approx(read_f32(vel0 + 0x08), 10.0f));

        /* Zero max_fric guard */
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        write_f32(fx.imp() + 4, 0.0f);
        write_f32(fp + 0x8c, 0.0f); /* max_fric = 0 */
        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
        assert(read_f32(fx.imp() + 0) == 0.0f);
        assert(approx(read_f32(vel0 + 0x00), 0.0f));
    }
}

static void test_micro_iteration_loop(bool use_rc, NativeSolveFn native_fn, BbNativeRc rc_fn) {
    uint8_t flag = 1;
    runtime_havok_contact_native_set_test_license_flag(&flag, g_mock_image_base);

    alignas(16) uint8_t step_info[0x40] = {};
    alignas(16) uint8_t vel0[64] = {};
    alignas(16) uint8_t vel1[64] = {};
    set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);

    BatchFixture fx;
    fx.reset(1, 1, 16);
    uint8_t *sc = fx.schema();
    sc[0x00] = 9;
    sc[0x01] = 0x02; /* enable inner re-solve loop */
    sc[0x02] = 1;
    sc[0x03] = 0;
    write_f4(sc + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
    write_f4(sc + 0x40, 0.0f, 0.0f, 0.0f, 0.5f); /* half step each iter -> geometric convergence */
    write_f4(sc + 0x50, 0.0f, 0.0f, 0.0f, 8.0f); /* initial rhs = 8 */

    call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);
    /* Initial: imp=4, lin=4, rhs_rem=4.
     * Iter 0: imp=6, lin=6, max_err=4>=1.
     * Iter 1: imp=7, lin=7, max_err=2>=1.
     * Iter 2: imp=7.5, lin=7.5, max_err=1>=1.
     * Iter 3: imp=7.75, lin=7.75, max_err=0.5<1 -> stop! */
    assert(approx(read_f32(fx.imp() + 4), 7.75f));
    assert(approx(read_f32(vel0 + 0x00), 7.75f));
}

static void test_cache_writeback(bool use_rc, NativeSolveFn native_fn, BbNativeRc rc_fn) {
    uint8_t flag = 1;
    runtime_havok_contact_native_set_test_license_flag(&flag, g_mock_image_base);

    for (uint8_t npts : {uint8_t(0), uint8_t(3), uint8_t(19)}) {
        alignas(16) uint8_t step_info[0x40] = {};
        step_info[0x20] = 0x02; /* last iteration */
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f);

        alignas(16) uint8_t cache[0x200];
        std::memset(cache, 0xaa, sizeof(cache));
        cache[0x16] = 2; /* b16 << 4 = 0x20 */
        cache[0x17] = (npts == 19) ? 1 : 0;
        write_u32(cache + 0x18, 4); /* (4*4 + 15) & 0x70 = 0x10 when b17==0 */

        BatchFixture fx;
        fx.reset(1, 1, 64);
        uint8_t *sc = fx.schema();
        sc[0x00] = 9;
        sc[0x02] = npts;
        sc[0x03] = 0;
        sc[0x05] = 0; /* not 3 */
        write_u64(sc + 0x38, reinterpret_cast<uintptr_t>(cache));
        write_f4(sc + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
        for (uint8_t k = 0; k < npts; ++k) {
            write_f4(sc + 0x40 + k * 0x20, 0.0f, 0.0f, 0.0f, 1.0f);
            write_f4(sc + 0x50 + k * 0x20, 0.0f, 0.0f, 0.0f, static_cast<float>(k + 1));
        }
        write_f32(fx.imp() + 0, 0.75f); /* upper 16 bits -> 0x3f40 */

        call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, fx.batch, vel0, vel1);

        assert(read_u16(cache + 0x20) == read_u16(fx.imp() + 2));
        const uint32_t b17 = cache[0x17] & 1u;
        const uint32_t off = (b17 << 6) + (uint32_t(cache[0x16]) << 4) +
                             (((b17 | 0x7eu) + 1u) & (4u * 4u + 0x0fu) & 0x70u);
        for (uint8_t k = 0; k < npts; ++k) {
            assert(approx(read_f32(cache + off + k * 4), static_cast<float>(k + 1)));
        }
    }
}

static void test_listeners(bool use_rc, NativeSolveFn native_fn, BbNativeRc rc_fn) {
    uint8_t flag = 1;
    runtime_havok_contact_native_set_test_license_flag(&flag, g_mock_image_base);

    for (uint8_t npts : {uint8_t(0), uint8_t(1), uint8_t(2), uint8_t(3), uint8_t(5)}) {
        ListenerWorld lw;
        lw.init(0x04u);

        alignas(16) uint8_t step_info[0x40] = {};
        step_info[0x20] = 0x02; /* last iteration */
        alignas(16) uint8_t vel0[64] = {};
        alignas(16) uint8_t vel1[64] = {};
        set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        alignas(16) uint8_t cache[0x80] = {};

        BatchFixture fx;
        fx.reset(1, 1, 32);
        uint8_t *sc = fx.schema();
        sc[0x00] = 1; /* 1-body clamped */
        sc[0x02] = npts;
        sc[0x03] = 0;
        sc[0x04] = 0x1c; /* 0x04 solved | 0x08 max-imp | 0x10 enqueue */
        sc[0x05] = 0x02; /* required for enqueueEvent */
        sc[0x06] = 255;
        write_u32(sc + 0x08, 0x12345678u);
        write_u32(sc + 0x0c, 0x9abcdef0u);
        write_f32(sc + 0x18, 2.0f); /* max_imp = 2.0 */
        write_u64(sc + 0x38, reinterpret_cast<uintptr_t>(cache));
        write_f4(sc + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
        for (uint8_t k = 0; k < npts; ++k) {
            write_f4(sc + 0x40 + k * 0x20, 0.0f, 0.0f, 0.0f, 1.0f);
            write_f4(sc + 0x50 + k * 0x20, 0.0f, 0.0f, 0.0f, 5.0f + k); /* > max_imp */
        }
        const uint32_t meta_off = (uint32_t(npts) << 5) + 0x40u;
        write_u32(sc + meta_off, 0x04u);
        write_f32(fx.imp() + 0, 0.375f);

        reset_call_captures();
        call_solver(use_rc, native_fn, rc_fn, lw.thread_ctx, step_info, fx.batch, vel0, vel1);

        const bool expect_max = (npts > 0);
        assert(g_max_imp_calls == (expect_max ? 1 : 0));
        assert(g_enqueue_calls == (expect_max ? 1 : 0));
        if (expect_max) {
            assert(g_max_imp_args[0] == reinterpret_cast<uintptr_t>(lw.max_imp_listener));
            assert(g_max_imp_args[1] == reinterpret_cast<uintptr_t>(lw.thread_ctx));
            assert(g_max_imp_event_schema == reinterpret_cast<uintptr_t>(sc));
            assert(g_max_imp_event_cache == reinterpret_cast<uintptr_t>(cache));
            assert(g_max_imp_event_flag == 1u);
            assert(g_max_imp_raw_val > g_max_imp_clamped_val);

            assert(g_enqueue_args[0] == reinterpret_cast<uintptr_t>(lw.event_stream));
            uint16_t ty = 0, sz = 0;
            uint32_t id0 = 0, id1 = 0;
            uint64_t ev_sc = 0;
            std::memcpy(&ty, g_enqueue_evt + 0x00, 2);
            std::memcpy(&sz, g_enqueue_evt + 0x04, 2);
            std::memcpy(&id0, g_enqueue_evt + 0x08, 4);
            std::memcpy(&id1, g_enqueue_evt + 0x0c, 4);
            std::memcpy(&ev_sc, g_enqueue_evt + 0x10, 8);
            assert(ty == 0x0020u);
            assert(g_enqueue_evt[0x03] == 0x02u);
            assert(sz == 0x0003u);
            assert(id0 == 0x12345678u);
            assert(id1 == 0x9abcdef0u);
            assert(ev_sc == reinterpret_cast<uintptr_t>(sc));
        }

        assert(g_solved_calls == 1);
        assert(g_solved_gpr[0] == reinterpret_cast<uintptr_t>(lw.solved_listener));
        assert(g_solved_gpr[1] == reinterpret_cast<uintptr_t>(lw.thread_ctx));
        assert(g_solved_event_schema == reinterpret_cast<uintptr_t>(sc));
        assert(g_solved_event_cache == reinterpret_cast<uintptr_t>(cache));
        assert(approx(read_f32(g_solved_xmm0), 0.375f));
        for (int b = 4; b < 16; ++b) assert(g_solved_xmm0[b] == 0);
        for (int k = 0; k < 4; ++k) {
            if (k < npts) {
                assert(approx(g_solved_imp_buf[k], read_f32(fx.imp() + 4 + k * 4)));
            } else {
                assert(g_solved_imp_buf[k] == 0.0f);
            }
        }
    }
}

static void test_multi_batch_and_skip(bool use_rc, NativeSolveFn native_fn, BbNativeRc rc_fn) {
    uint8_t flag = 1;
    runtime_havok_contact_native_set_test_license_flag(&flag, g_mock_image_base);

    BatchFixture b0, b1, b2;
    b0.reset(5, 1, 16);
    b1.reset(5, 1, 16);
    b2.reset(9, 1, 16); /* different type -> must stop and return &b2.batch */
    write_u64(b0.batch + 0x10, reinterpret_cast<uintptr_t>(b1.batch));
    write_u64(b1.batch + 0x10, reinterpret_cast<uintptr_t>(b2.batch));

    alignas(16) uint8_t step_info[0x40] = {};
    alignas(16) uint8_t vel0[64] = {};
    alignas(16) uint8_t vel1[64] = {};
    set_body(vel0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);

    /* b0: normal 1-body solve (adds 3.0) */
    uint8_t *s0 = b0.schema();
    s0[0x00] = 9;
    s0[0x02] = 1;
    write_f4(s0 + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
    write_f4(s0 + 0x40, 0.0f, 0.0f, 0.0f, 1.0f);
    write_f4(s0 + 0x50, 0.0f, 0.0f, 0.0f, 3.0f);

    /* b1: b5=3 -> skipped even though valid */
    uint8_t *s1 = b1.schema();
    s1[0x00] = 9;
    s1[0x02] = 1;
    s1[0x05] = 3;
    write_f4(s1 + 0x20, 1.0f, 0.0f, 0.0f, 0.0f);
    write_f4(s1 + 0x40, 0.0f, 0.0f, 0.0f, 1.0f);
    write_f4(s1 + 0x50, 0.0f, 0.0f, 0.0f, 99.0f);

    void *next = call_solver(use_rc, native_fn, rc_fn, nullptr, step_info, b0.batch, vel0, vel1);
    assert(next == b2.batch);
    assert(approx(read_f32(vel0 + 0x00), 3.0f));
}

int main() {
    std::printf("Running Havok contact solver native tests...\n");
    verify_eboot_hashes();

    const void *raw_native = nullptr;
    BbNativeRc rc_fn = nullptr;
    uint64_t offset = 0;
    size_t size = 0;
    runtime_havok_contact_native_get_test_hook(&raw_native, &rc_fn, &offset, &size);
    assert(raw_native != nullptr && rc_fn != nullptr);
    assert(offset == 0x11a7100u && size == 10228u);
    auto native_fn = reinterpret_cast<NativeSolveFn>(const_cast<void *>(raw_native));

    for (bool use_rc : {false, true}) {
        const char *tag = use_rc ? "_rc" : "native";
        test_license_gate(use_rc, native_fn, rc_fn);
        test_four_active_cases(use_rc, native_fn, rc_fn);
        test_friction_modes(use_rc, native_fn, rc_fn);
        test_micro_iteration_loop(use_rc, native_fn, rc_fn);
        test_cache_writeback(use_rc, native_fn, rc_fn);
        test_listeners(use_rc, native_fn, rc_fn);
        test_multi_batch_and_skip(use_rc, native_fn, rc_fn);
        std::printf("  [PASS] %s path: gate, JT1(0,1,8,9), friction(0..4), micro-iter, "
                    "cache, listeners(3), multi-batch\n", tag);
    }

    std::printf("ALL HAVOK CONTACT SOLVER TESTS PASSED\n");
    return 0;
}
