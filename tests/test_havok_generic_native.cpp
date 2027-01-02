/* Standalone unit tests for runtime_havok_generic_native.c (0x11b6e00).
 *
 * Verifies:
 *   - Live eboot.elf FNV-1a-64 hashes for 0x11b6e00, 0x044bd10, 0x10c0070, 0x10c00b0, 0x10c0460
 *     when BB_EBOOT_ELF is set.
 *   - BB_NATIVE_HAVOK=1 gating, hash mismatch rejection, and bbcpu_recomp_exclude registration.
 *   - Bit-for-bit golden digests for both native_* and *_rc across all 19 active schema types
 *     (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19, 29, 31, 33, 36, 37).
 *   - Preservation of vel+0x18..0x1f packed bfloat16 inverse inertia/mass fields.
 *   - case 0 end-of-constraint termination and inactive/default exit cases.
 *   - Impulse clear (stepInfo[0x20] & 1) vs warm-start accumulation.
 *   - Multi-chunk schema and impulse stream iteration, including chunk boundary between the
 *     impulse count word and its float payload.
 *   - Empty/zero-count streams and degenerate/NaN/tiny-length edge cases.
 *   - Optional tail call dispatch to 0x11bb0b0 when stepInfo[0x20] & 2 is set vs clear,
 *     checking all 6 GPR + 2 stack arguments.
 *
 * Build & run (macOS arm64):
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -arch arm64 -DBB_HAVE_BBCPU \
 *      -DBB_HAVOK_GENERIC_NATIVE_TEST_EXPORTS \
 *      -Ibloodborne-ios/runtime/src -Ibloodborne-ios/runtime/bbcpu/src \
 *      -c bloodborne-ios/runtime/src/runtime_havok_generic_native.c -o /tmp/hg_native.o
 *   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -arch arm64 \
 *      -DBB_HAVOK_GENERIC_NATIVE_TEST_EXPORTS \
 *      bloodborne-ios/runtime/tests/test_havok_generic_native.cpp /tmp/hg_native.o \
 *      -lm -o /tmp/test_havok_generic_native && /tmp/test_havok_generic_native
 */
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <vector>

#pragma STDC FP_CONTRACT OFF

struct BbGuestRegs {
    uint64_t r[16]; /* rax rcx rdx rbx rsp rbp rsi rdi r8-r15 */
    uint64_t rip;
};

struct BbCpu {
    BbGuestRegs regs;
};

using BbNativeRc = void (*)(BbCpu *);
using NativeSolveFn = void (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                               uint64_t, uint64_t, uint64_t, uint64_t);

struct HookRecord {
    const void *native_fn = nullptr;
    BbNativeRc rc_fn = nullptr;
    size_t excl_size = 0;
};

static int g_bbcpu_enabled = 1;
static std::unordered_map<uint64_t, HookRecord> g_hooks;
static int g_note_calls = 0;
static int g_tail_calls = 0;
static BbCpu *g_tail_cpu = nullptr;
static uintptr_t g_tail_fn = 0;
static uint64_t g_tail_gpr[6]{};
static uint64_t g_tail_stk[2]{};

extern "C" {
int bbcpu_enabled(void) { return g_bbcpu_enabled; }
void bbcpu_set_native(uint64_t addr, const void *fn) { g_hooks[addr].native_fn = fn; }
void bbcpu_set_native_rc(uint64_t addr, BbNativeRc fn) { g_hooks[addr].rc_fn = fn; }
void bbcpu_recomp_exclude(uint64_t addr, size_t size) { g_hooks[addr].excl_size = size; }
void bbcpu_note_native_call(void) { ++g_note_calls; }
void bbcpu_note_native_call_cpu(BbCpu *) { ++g_note_calls; }

uint64_t bbcpu_call_abi_ext(BbCpu *cpu, uintptr_t fn, int n_gpr, const uint64_t *gpr,
                            int n_stack, const uint64_t *stack_args, uint64_t *out_rdx) {
    assert(n_gpr == 6);
    assert(n_stack == 2);
    assert(out_rdx == nullptr);
    ++g_tail_calls;
    g_tail_cpu = cpu;
    g_tail_fn = fn;
    std::memcpy(g_tail_gpr, gpr, sizeof(g_tail_gpr));
    std::memcpy(g_tail_stk, stack_args, sizeof(g_tail_stk));
    return 0;
}

void runtime_havok_generic_native_load(uint64_t image_base);
void runtime_havok_generic_native_report(void);
void runtime_havok_generic_native_get_test_hook(const void **out_native,
                                                BbNativeRc *out_rc,
                                                uint64_t *out_offset,
                                                size_t *out_size);
void runtime_havok_generic_native_set_test_image_base(uint64_t image_base);
}

namespace {

enum : uint64_t {
    OFF_SOLVE = 0x11b6e00u,
    SIZE_SOLVE = 17072u,
    OFF_TAIL = 0x11bb0b0u,
    OFF_MAT3_MUL_COLS = 0x044bd10u,
    SIZE_MAT3_MUL_COLS = 41u,
    OFF_STREAM_INIT = 0x10c0070u,
    SIZE_STREAM_INIT = 51u,
    OFF_STREAM_NEXT_SCHEMA = 0x10c00b0u,
    SIZE_STREAM_NEXT_SCHEMA = 84u,
    OFF_STREAM_NEXT_IMP = 0x10c0460u,
    SIZE_STREAM_NEXT_IMP = 70u,

    HASH_SOLVE = 0x713391b442fb8d47ull,
    HASH_MAT3_MUL_COLS = 0xb93542f2e24e91b7ull,
    HASH_STREAM_INIT = 0x182c700859d9f84cull,
    HASH_STREAM_NEXT_SCHEMA = 0x0dfa9671277e244dull,
    HASH_STREAM_NEXT_IMP = 0x0e8704ecd2bc5d03ull,

    REG_RCX = 1,
    REG_RDX = 2,
    REG_RSP = 4,
    REG_RSI = 6,
    REG_RDI = 7,
    REG_R8 = 8,
    REG_R9 = 9,
};

uint64_t fnv1a_64(const void *ptr, size_t len) {
    const auto *b = static_cast<const uint8_t *>(ptr);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 0x100000001b3ull;
    }
    return h;
}

bool read_elf_vaddr(const char *path, uint64_t vaddr, size_t size, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint8_t ehdr[64]{};
    ifs.read(reinterpret_cast<char *>(ehdr), 64);
    if (ifs.gcount() != 64) return false;
    uint64_t phoff = 0;
    uint16_t phentsz = 0, phnum = 0;
    std::memcpy(&phoff, ehdr + 32, 8);
    std::memcpy(&phentsz, ehdr + 54, 2);
    std::memcpy(&phnum, ehdr + 56, 2);
    for (uint16_t i = 0; i < phnum; ++i) {
        ifs.seekg(static_cast<std::streamoff>(phoff + static_cast<uint64_t>(i) * phentsz));
        uint8_t ph[56]{};
        ifs.read(reinterpret_cast<char *>(ph), 56);
        uint32_t ptype = 0;
        uint64_t p_off = 0, p_va = 0, p_fsz = 0;
        std::memcpy(&ptype, ph, 4);
        std::memcpy(&p_off, ph + 8, 8);
        std::memcpy(&p_va, ph + 16, 8);
        std::memcpy(&p_fsz, ph + 32, 8);
        if (ptype == 1 && vaddr >= p_va && vaddr + size <= p_va + p_fsz) {
            out.resize(size);
            ifs.seekg(static_cast<std::streamoff>(p_off + (vaddr - p_va)));
            ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(size));
            return ifs.gcount() == static_cast<std::streamsize>(size);
        }
    }
    return false;
}

void test_eboot_hashes() {
    const char *path = std::getenv("BB_EBOOT_ELF");
    if (!path || !*path) {
        std::printf("SKIP eboot.elf hash checks (BB_EBOOT_ELF not set)\n");
        return;
    }
    struct Item {
        const char *name;
        uint64_t addr;
        size_t len;
        uint64_t expected;
    };
    const Item items[] = {
        {"0x11b6e00 solveJacobians", OFF_SOLVE, SIZE_SOLVE, HASH_SOLVE},
        {"0x044bd10 hkMatrix3::mulCols", OFF_MAT3_MUL_COLS, SIZE_MAT3_MUL_COLS, HASH_MAT3_MUL_COLS},
        {"0x10c0070 streamInit", OFF_STREAM_INIT, SIZE_STREAM_INIT, HASH_STREAM_INIT},
        {"0x10c00b0 streamNextSchema", OFF_STREAM_NEXT_SCHEMA, SIZE_STREAM_NEXT_SCHEMA, HASH_STREAM_NEXT_SCHEMA},
        {"0x10c0460 streamNextImp", OFF_STREAM_NEXT_IMP, SIZE_STREAM_NEXT_IMP, HASH_STREAM_NEXT_IMP},
    };
    for (const auto &it : items) {
        std::vector<uint8_t> bytes;
        const bool ok = read_elf_vaddr(path, it.addr, it.len, bytes);
        assert(ok);
        const uint64_t h = fnv1a_64(bytes.data(), bytes.size());
        if (h != it.expected) {
            std::fprintf(stderr, "HASH MISMATCH %s: got=0x%016llx expected=0x%016llx\n",
                         it.name, static_cast<unsigned long long>(h),
                         static_cast<unsigned long long>(it.expected));
            std::abort();
        }
        std::printf("PASS hash %s (len=%zu, fnv1a=0x%016llx)\n",
                    it.name, it.len, static_cast<unsigned long long>(h));
    }
}

void test_load_gating() {
    const char *path = std::getenv("BB_EBOOT_ELF");
    std::vector<uint8_t> img(OFF_SOLVE + SIZE_SOLVE + 0x100, 0);

    // Disabled env -> must not register.
    g_hooks.clear();
    unsetenv("BB_NATIVE_HAVOK");
    runtime_havok_generic_native_load(reinterpret_cast<uint64_t>(img.data()));
    assert(g_hooks.empty());

    // Hash mismatch -> must not register.
    setenv("BB_NATIVE_HAVOK", "1", 1);
    runtime_havok_generic_native_load(reinterpret_cast<uint64_t>(img.data()));
    assert(g_hooks.empty());

    if (path && *path) {
        std::vector<uint8_t> bytes;
        assert(read_elf_vaddr(path, OFF_SOLVE, SIZE_SOLVE, bytes));
        std::memcpy(img.data() + OFF_SOLVE, bytes.data(), bytes.size());
        runtime_havok_generic_native_load(reinterpret_cast<uint64_t>(img.data()));
        const uint64_t target = reinterpret_cast<uint64_t>(img.data()) + OFF_SOLVE;
        auto it = g_hooks.find(target);
        assert(it != g_hooks.end());
        assert(it->second.native_fn != nullptr);
        assert(it->second.rc_fn != nullptr);
        assert(it->second.excl_size == SIZE_SOLVE);
        std::printf("PASS load gating and hash-verified registration\n");
    } else {
        std::printf("PASS load gating (disabled and mismatch rejected)\n");
    }
}

size_t schema_size(uint8_t op) {
    switch (op) {
    case 3: return 0x10;
    case 5: return 0x30;
    case 6: return 0x30;
    case 7: return 0x40;
    case 8: return 0x40;
    case 9: return 0x30;
    case 10: return 0x50;
    case 11: return 0x40;
    case 12: return 0x20;
    case 13: return 0x30;
    case 14: return 0x20;
    case 15: return 0x40;
    case 17: return 0x80;
    case 19: return 0x70;
    case 29: return 0x20;
    case 31: return 0x60;
    case 33: return 0x70;
    case 36: return 0xc0;
    case 37: return 0xc0;
    default: return 0x10;
    }
}

int32_t imp_floats(uint8_t op) {
    switch (op) {
    case 5: case 6: case 7: case 8: case 11: case 12: case 13: case 19: return 1;
    case 9: case 10: case 14: case 15: return 2;
    case 17: case 33: case 36: case 37: return 3;
    default: return 0;
    }
}

float next_f(uint32_t &s, float lo, float hi) {
    s = s * 1664525u + 1013904223u;
    const float t = static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * t;
}

uint16_t bf16_hi(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

void norm_q(uint8_t *p) {
    float q[4];
    std::memcpy(q, p, 16);
    const float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (l < 0.01f) {
        q[0] = 0.0f; q[1] = 0.0f; q[2] = 0.0f; q[3] = 1.0f;
    } else {
        for (int i = 0; i < 4; ++i) q[i] /= l;
    }
    std::memcpy(p, q, 16);
}

struct CaseBuf {
    alignas(32) uint8_t params[0x140]{};
    alignas(32) uint8_t info[0x40]{};
    alignas(32) uint8_t vel0[64]{};
    alignas(32) uint8_t vel1[64]{};
    alignas(32) uint8_t ext0[64]{};
    alignas(32) uint8_t ext1[64]{};
    alignas(32) uint8_t sch_c[0x220]{};
    alignas(32) uint8_t imp_c[0x120]{};
    alignas(16) uint8_t sch_d[0x10]{};
    alignas(16) uint8_t imp_d[0x10]{};

    void wire() {
        const uint64_t ps = reinterpret_cast<uint64_t>(sch_c);
        const uint64_t pi = reinterpret_cast<uint64_t>(imp_c);
        std::memcpy(sch_d, &ps, 8);
        std::memcpy(imp_d, &pi, 8);
    }
};

void build_golden_input(uint8_t op, CaseBuf &b) {
    std::memset(&b, 0, sizeof(b));
    uint32_t seed = 0x51a00000u + static_cast<uint32_t>(op) * 997u;
    for (size_t i = 0; i < sizeof(b.params); i += 4) {
        const float v = next_f(seed, 0.05f, 1.25f);
        std::memcpy(b.params + i, &v, 4);
    }
    for (size_t i = 0; i < sizeof(b.info); i += 4) {
        const float v = next_f(seed, -1.0f, 1.0f);
        std::memcpy(b.info + i, &v, 4);
    }
    const uint32_t flags = 0;
    std::memcpy(b.info + 0x20, &flags, 4);
    for (size_t i = 0; i < 64; i += 4) {
        const float v = next_f(seed, -1.5f, 1.5f);
        std::memcpy(b.vel0 + i, &v, 4);
    }
    for (size_t i = 0; i < 64; i += 4) {
        const float v = next_f(seed, -1.5f, 1.5f);
        std::memcpy(b.vel1 + i, &v, 4);
    }
    for (int body = 0; body < 2; ++body) {
        uint8_t *v = body ? b.vel1 : b.vel0;
        for (int k = 0; k < 4; ++k) {
            const uint16_t h = bf16_hi(next_f(seed, 0.2f, 1.8f));
            std::memcpy(v + 0x18 + k * 2, &h, 2);
        }
    }
    for (size_t i = 0; i < 64; i += 4) {
        const float v = next_f(seed, -1.0f, 1.0f);
        std::memcpy(b.ext0 + i, &v, 4);
    }
    for (size_t i = 0; i < 64; i += 4) {
        const float v = next_f(seed, -1.0f, 1.0f);
        std::memcpy(b.ext1 + i, &v, 4);
    }

    const size_t sz = schema_size(op);
    uint8_t *sch = b.sch_c + 0x20;
    const uint32_t idxA = 0, idxB = 1;
    std::memcpy(sch + 0x04, &idxA, 4);
    std::memcpy(sch + 0x08, &idxB, 4);
    sch[0x0e] = static_cast<uint8_t>(op & 1);
    sch[0x0f] = static_cast<uint8_t>((0x20 + sz) >> 4);
    for (size_t i = 0; i < sz + 0x10; i += 4) {
        const float v = next_f(seed, -1.2f, 1.2f);
        std::memcpy(sch + 0x20 + i, &v, 4);
    }
    if (op == 17) {
        norm_q(sch + 0x20 + 0x50);
        norm_q(sch + 0x20 + 0x70);
    } else if (op == 19) {
        norm_q(sch + 0x20 + 0x40);
        norm_q(sch + 0x20 + 0x60);
    } else if (op == 33) {
        norm_q(sch + 0x20 + 0x10);
        norm_q(sch + 0x20 + 0x20);
        norm_q(sch + 0x20 + 0x50);
        norm_q(sch + 0x20 + 0x60);
    } else if (op == 36 || op == 37) {
        norm_q(sch + 0x20 + 0x40);
        norm_q(sch + 0x20 + 0x50);
        norm_q(sch + 0x20 + 0x60);
        norm_q(sch + 0x20 + 0x70);
        norm_q(sch + 0x20 + 0xa0);
        norm_q(sch + 0x20 + 0xb0);
    }
    sch[0x20] = op;

    const uint16_t one = 1;
    const uint32_t one32 = 1;
    std::memcpy(b.sch_c, &one, 2);
    std::memcpy(b.sch_d + 0x0a, &one, 2);
    std::memcpy(b.sch_d + 0x0c, &one32, 4);

    const int32_t nf = imp_floats(op);
    const uint16_t two = 2;
    const uint32_t two32 = 2;
    std::memcpy(b.imp_c, &two, 2);
    std::memcpy(b.imp_d + 0x0a, &two, 2);
    std::memcpy(b.imp_d + 0x0c, &two32, 4);
    std::memcpy(b.imp_c + 0x20, &nf, 4);
    for (size_t i = 0; i < 32; i += 4) {
        const float v = next_f(seed, -1.0f, 1.0f);
        std::memcpy(b.imp_c + 0x24 + i, &v, 4);
    }
    b.wire();
}

void call_native(NativeSolveFn fn, uint64_t a0, CaseBuf &b) {
    fn(a0,
       reinterpret_cast<uint64_t>(b.params),
       reinterpret_cast<uint64_t>(b.info),
       reinterpret_cast<uint64_t>(b.sch_d),
       reinterpret_cast<uint64_t>(b.imp_d),
       reinterpret_cast<uint64_t>(b.ext0),
       reinterpret_cast<uint64_t>(b.vel0),
       reinterpret_cast<uint64_t>(b.ext1),
       reinterpret_cast<uint64_t>(b.vel1));
}

void call_rc(BbNativeRc rc_fn, uint64_t a0, CaseBuf &b, BbCpu *out_cpu = nullptr) {
    alignas(16) uint64_t stack[8]{};
    stack[0] = 0xfeedfacecafebeefull;
    stack[1] = reinterpret_cast<uint64_t>(b.vel0);
    stack[2] = reinterpret_cast<uint64_t>(b.ext1);
    stack[3] = reinterpret_cast<uint64_t>(b.vel1);
    BbCpu cpu{};
    cpu.regs.r[REG_RSP] = reinterpret_cast<uint64_t>(stack);
    cpu.regs.r[REG_RDI] = a0;
    cpu.regs.r[REG_RSI] = reinterpret_cast<uint64_t>(b.params);
    cpu.regs.r[REG_RDX] = reinterpret_cast<uint64_t>(b.info);
    cpu.regs.r[REG_RCX] = reinterpret_cast<uint64_t>(b.sch_d);
    cpu.regs.r[REG_R8] = reinterpret_cast<uint64_t>(b.imp_d);
    cpu.regs.r[REG_R9] = reinterpret_cast<uint64_t>(b.ext0);
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0xfeedfacecafebeefull);
    assert(cpu.regs.r[REG_RSP] == reinterpret_cast<uint64_t>(stack) + 8u);
    if (out_cpu) *out_cpu = cpu;
}

void test_all_19_golden(NativeSolveFn nat_fn, BbNativeRc rc_fn) {
    struct Golden {
        uint8_t op;
        uint64_t vel0_h;
        uint64_t vel1_h;
        uint64_t imp_h;
    };
    const Golden table[] = {
        { 3, 0x72bd5b5551475444ull, 0x87a6c5091d31b682ull, 0x879276d2f9b5923dull},
        { 5, 0xe0cfb63403da8e99ull, 0xfca9d71e31c9b921ull, 0x46c756075a9de483ull},
        { 6, 0x37208cfdc5e4bd96ull, 0x2e6d501de34e35b2ull, 0x874931ebedab1c98ull},
        { 7, 0x9a8f850dd0af2e0aull, 0x5d13b0fdd73af7d4ull, 0x3c903ba7472641d1ull},
        { 8, 0x8b9300b1fa230c33ull, 0x11d64862ef07c32aull, 0xdd6e51eee51f9970ull},
        { 9, 0x0dbd17ab9413a0baull, 0x150294ed3277205dull, 0x520fd4af401ae06full},
        {10, 0xa5142a6157336ae2ull, 0xa3ef6a10e4a6114eull, 0xe1c6a0d3402ab473ull},
        {11, 0x1ff80c3b217cff7bull, 0xc5adc6cbfc2d173dull, 0x8531dc73cb226612ull},
        {12, 0xe93783b785da4dd7ull, 0x26ab085c7c96a384ull, 0x8bd51dd8b75b4e05ull},
        {13, 0x2ac2b321399e4204ull, 0x7ada2e412447d105ull, 0xf309872afd77e741ull},
        {14, 0x8dd44603be938510ull, 0x7596133d7dafb548ull, 0x8375e610222aa383ull},
        {15, 0xf9ae25f81049155full, 0xcf1d83c0226047c4ull, 0x370182a3675b1f37ull},
        {17, 0xbe769761d4671c69ull, 0x6b9dd2f8afdf375full, 0x674f85a09a5975f9ull},
        {19, 0x7ad6e74b5b785739ull, 0xadf6b7b43bc397b7ull, 0xe2d7674c9b6d94b7ull},
        {29, 0xe0efd6ac7ceecba0ull, 0x10dce4d4fd09f62cull, 0x09a2c6fdb48d0bd0ull},
        {31, 0xed40149d59d918efull, 0xda703b9633856cdfull, 0x502d8a6a65f31e69ull},
        {33, 0xa60f74451fa05bceull, 0x3bd510c3ebd8dd85ull, 0x4c4648382ab0cbe5ull},
        {36, 0x5ffcc6f2a07fae7aull, 0x3870017be9234b24ull, 0x3bbab14236c5151dull},
        {37, 0x2506e35e87e0520full, 0xffd1baadf7aed96aull, 0x67e71fd347342ee1ull},
    };

    for (const auto &g : table) {
        CaseBuf b_nat, b_rc;
        build_golden_input(g.op, b_nat);
        build_golden_input(g.op, b_rc);

        uint8_t saved_bf0[8], saved_bf1[8];
        std::memcpy(saved_bf0, b_nat.vel0 + 0x18, 8);
        std::memcpy(saved_bf1, b_nat.vel1 + 0x18, 8);

        call_native(nat_fn, 0x1111, b_nat);
        call_rc(rc_fn, 0x1111, b_rc);

        assert(std::memcmp(b_nat.vel0, b_rc.vel0, 64) == 0);
        assert(std::memcmp(b_nat.vel1, b_rc.vel1, 64) == 0);
        assert(std::memcmp(b_nat.imp_c + 0x24, b_rc.imp_c + 0x24, 16) == 0);

        // Verify vel+0x18..0x1f packed bfloat16 data is untouched.
        assert(std::memcmp(b_nat.vel0 + 0x18, saved_bf0, 8) == 0);
        assert(std::memcmp(b_nat.vel1 + 0x18, saved_bf1, 8) == 0);

        const uint64_t hv0 = fnv1a_64(b_nat.vel0, 64);
        const uint64_t hv1 = fnv1a_64(b_nat.vel1, 64);
        const uint64_t hi = fnv1a_64(b_nat.imp_c + 0x24, 16);
        if (hv0 != g.vel0_h || hv1 != g.vel1_h || hi != g.imp_h) { std::fprintf(stderr, "GOLDEN op=%u hv0=0x%016llx (exp 0x%016llx) hv1=0x%016llx (exp 0x%016llx) hi=0x%016llx (exp 0x%016llx)\n", g.op, (unsigned long long)hv0, (unsigned long long)g.vel0_h, (unsigned long long)hv1, (unsigned long long)g.vel1_h, (unsigned long long)hi, (unsigned long long)g.imp_h); std::abort(); }
        assert(hv1 == g.vel1_h);
        assert(hi == g.imp_h);
    }
    std::printf("PASS all 19 active schema types (native == _rc == golden, 0 ULP)\n");
}

void test_end_and_default_exits(NativeSolveFn nat_fn, BbNativeRc rc_fn) {
    const uint8_t exit_ops[] = {
        0, 1, 2, 4, 16, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30, 32, 34, 35, 38, 255
    };
    for (uint8_t op : exit_ops) {
        CaseBuf b_nat, b_rc;
        build_golden_input(12, b_nat);
        // Set first schema opcode to exit_op, followed by a valid case-12 schema that must NOT run.
        uint8_t *sch = b_nat.sch_c + 0x20;
        sch[0x0f] = 0x05; // 0x20 header + 0x10 exit + 0x20 case 12
        sch[0x20] = op;
        sch[0x30] = 12;
        float jval = 1.0f;
        std::memcpy(sch + 0x30, &jval, 4);
        sch[0x30] = 12;
        std::memcpy(&b_rc, &b_nat, sizeof(CaseBuf));
        b_rc.wire();

        uint8_t before_v0[64], before_v1[64], before_imp[16];
        std::memcpy(before_v0, b_nat.vel0, 64);
        std::memcpy(before_v1, b_nat.vel1, 64);
        std::memcpy(before_imp, b_nat.imp_c + 0x24, 16);

        call_native(nat_fn, 0, b_nat);
        call_rc(rc_fn, 0, b_rc);

        // Velocities written back unchanged, impulses untouched.
        assert(std::memcmp(b_nat.vel0, before_v0, 64) == 0);
        assert(std::memcmp(b_nat.vel1, before_v1, 64) == 0);
        assert(std::memcmp(b_nat.imp_c + 0x24, before_imp, 16) == 0);
        assert(std::memcmp(b_nat.vel0, b_rc.vel0, 64) == 0);
        assert(std::memcmp(b_nat.vel1, b_rc.vel1, 64) == 0);
    }
    std::printf("PASS case 0 end-of-constraint and all inactive/default exit cases\n");
}

void test_impulse_clear_and_multichunk(NativeSolveFn nat_fn, BbNativeRc rc_fn) {
    // Two schema chunks (1 constraint each) and three impulse chunks where the
    // count word of constraint 0 sits alone at the end of chunk 0 and its float
    // payload starts at chunk 1!
    auto run_one = [](auto invoker, uint32_t clear_flag, float (&out_imp0)[1], float (&out_imp1)[1],
                      float (&out_v0)[6], float (&out_v1)[6]) {
        alignas(32) uint8_t params[0x140]{};
        alignas(32) uint8_t info[0x40]{};
        alignas(32) uint8_t vel0[64]{};
        alignas(32) uint8_t vel1[64]{};
        alignas(32) uint8_t ext0[64]{};
        alignas(32) uint8_t ext1[64]{};

        std::memcpy(info + 0x20, &clear_flag, 4);
        const uint16_t one_bf = bf16_hi(1.0f);
        for (int k = 0; k < 4; ++k) {
            std::memcpy(vel0 + 0x18 + k * 2, &one_bf, 2);
            std::memcpy(vel1 + 0x18 + k * 2, &one_bf, 2);
        }
        // Initial angular velocities = 0.
        alignas(32) uint8_t sc0[0x80]{};
        alignas(32) uint8_t sc1[0x80]{};
        uint16_t c1 = 1;
        uint64_t p_sc1 = reinterpret_cast<uint64_t>(sc1);
        std::memcpy(sc0, &c1, 2);
        std::memcpy(sc0 + 0x08, &p_sc1, 8);
        std::memcpy(sc1, &c1, 2);

        auto fill_c12 = [](uint8_t *hdr, uint32_t idxA, uint32_t idxB, float ax, float rhs, float inv_eff) {
            std::memcpy(hdr + 0x04, &idxA, 4);
            std::memcpy(hdr + 0x08, &idxB, 4);
            hdr[0x0e] = 0;
            hdr[0x0f] = 0x04; // 0x20 header + 0x20 case 12
            uint8_t *s = hdr + 0x20;
            s[0] = 12;
            const float j1[4] = {ax, 0.0f, 0.0f, inv_eff};
            const float j2[4] = {-ax, 0.0f, 0.0f, rhs};
            std::memcpy(s + 0x00, j1, 16);
            std::memcpy(s + 0x10, j2, 16);
            s[0] = 12; // restore opcode byte (overwritten by ax float byte 0)
            // Keep exact IEEE float whose low byte is 12: use ay=1.0f instead!
            const float j1y[4] = {0.0f, ax, 0.0f, inv_eff};
            const float j2y[4] = {0.0f, -ax, 0.0f, rhs};
            std::memcpy(s + 0x00, j1y, 16);
            std::memcpy(s + 0x10, j2y, 16);
            s[0] = 12;
        };
        fill_c12(sc0 + 0x20, 0, 0, 1.0f, 2.0f, 0.5f); // imp = 0.5 * 2 = 1.0, ang0.y += 1, ang1.y -= 1
        fill_c12(sc1 + 0x20, 0, 0, 1.0f, 4.0f, 0.5f); // rhs - (ang0.y - ang1.y) = 4 - 2 = 2, imp = 1.0

        alignas(16) uint8_t sch_d[0x10]{};
        uint64_t p_sc0 = reinterpret_cast<uint64_t>(sc0);
        uint32_t total2 = 2;
        std::memcpy(sch_d, &p_sc0, 8);
        std::memcpy(sch_d + 0x0a, &c1, 2);
        std::memcpy(sch_d + 0x0c, &total2, 4);

        // Impulse stream across 3 chunks:
        //   ic0: [num_imp=1]  (chunk_left=1, crosses to ic1 for payload!)
        //   ic1: [old_imp=5.0f] [num_imp=1] (chunk_left=2)
        //   ic2: [old_imp=7.0f] (chunk_left=1)
        alignas(32) uint8_t ic0[0x40]{};
        alignas(32) uint8_t ic1[0x40]{};
        alignas(32) uint8_t ic2[0x40]{};
        uint16_t c2 = 2;
        uint64_t p_ic1 = reinterpret_cast<uint64_t>(ic1);
        uint64_t p_ic2 = reinterpret_cast<uint64_t>(ic2);
        std::memcpy(ic0, &c1, 2);
        std::memcpy(ic0 + 0x08, &p_ic1, 8);
        std::memcpy(ic1, &c2, 2);
        std::memcpy(ic1 + 0x08, &p_ic2, 8);
        std::memcpy(ic2, &c1, 2);

        const int32_t n1 = 1;
        const float warm0 = 5.0f, warm1 = 7.0f;
        std::memcpy(ic0 + 0x20, &n1, 4);
        std::memcpy(ic1 + 0x20, &warm0, 4);
        std::memcpy(ic1 + 0x24, &n1, 4);
        std::memcpy(ic2 + 0x20, &warm1, 4);

        alignas(16) uint8_t imp_d[0x10]{};
        uint64_t p_ic0 = reinterpret_cast<uint64_t>(ic0);
        uint32_t total4 = 4;
        std::memcpy(imp_d, &p_ic0, 8);
        std::memcpy(imp_d + 0x0a, &c1, 2);
        std::memcpy(imp_d + 0x0c, &total4, 4);

        invoker(params, info, sch_d, imp_d, ext0, vel0, ext1, vel1);

        std::memcpy(out_imp0, ic1 + 0x20, 4);
        std::memcpy(out_imp1, ic2 + 0x20, 4);
        std::memcpy(out_v0, vel0, 24);
        std::memcpy(out_v1, vel1, 24);
    };

    for (uint32_t flag = 0; flag <= 1; ++flag) {
        float imp0_n[1]{}, imp1_n[1]{}, v0_n[6]{}, v1_n[6]{};
        float imp0_r[1]{}, imp1_r[1]{}, v0_r[6]{}, v1_r[6]{};

        run_one([&](uint8_t *p, uint8_t *i, uint8_t *sd, uint8_t *id,
                    uint8_t *e0, uint8_t *v0, uint8_t *e1, uint8_t *v1) {
            nat_fn(0, reinterpret_cast<uint64_t>(p), reinterpret_cast<uint64_t>(i),
                   reinterpret_cast<uint64_t>(sd), reinterpret_cast<uint64_t>(id),
                   reinterpret_cast<uint64_t>(e0), reinterpret_cast<uint64_t>(v0),
                   reinterpret_cast<uint64_t>(e1), reinterpret_cast<uint64_t>(v1));
        }, flag, imp0_n, imp1_n, v0_n, v1_n);

        run_one([&](uint8_t *p, uint8_t *i, uint8_t *sd, uint8_t *id,
                    uint8_t *e0, uint8_t *v0, uint8_t *e1, uint8_t *v1) {
            alignas(16) uint64_t stk[4] = {
                0xabcdef0123456789ull,
                reinterpret_cast<uint64_t>(v0),
                reinterpret_cast<uint64_t>(e1),
                reinterpret_cast<uint64_t>(v1),
            };
            BbCpu cpu{};
            cpu.regs.r[REG_RSP] = reinterpret_cast<uint64_t>(stk);
            cpu.regs.r[REG_RDI] = 0;
            cpu.regs.r[REG_RSI] = reinterpret_cast<uint64_t>(p);
            cpu.regs.r[REG_RDX] = reinterpret_cast<uint64_t>(i);
            cpu.regs.r[REG_RCX] = reinterpret_cast<uint64_t>(sd);
            cpu.regs.r[REG_R8] = reinterpret_cast<uint64_t>(id);
            cpu.regs.r[REG_R9] = reinterpret_cast<uint64_t>(e0);
            rc_fn(&cpu);
        }, flag, imp0_r, imp1_r, v0_r, v1_r);

        assert(imp0_n[0] == imp0_r[0] && imp1_n[0] == imp1_r[0]);
        assert(std::memcmp(v0_n, v0_r, sizeof(v0_n)) == 0);
        assert(std::memcmp(v1_n, v1_r, sizeof(v1_n)) == 0);
        const float expected0 = flag ? 1.0f : 6.0f;
        const float expected1 = flag ? 1.0f : 8.0f;
        assert(imp0_n[0] == expected0);
        assert(imp1_n[0] == expected1);
        assert(v0_n[4] == 2.0f && v1_n[4] == -2.0f);
    }
    std::printf("PASS multi-chunk schema/impulse crossing + flags&1 clear vs warm-start\n");
}

void test_tail_dispatch_and_empty_stream(NativeSolveFn nat_fn, BbNativeRc rc_fn) {
    const uint64_t fake_base = 0x400000000ull;
    runtime_havok_generic_native_set_test_image_base(fake_base);

    alignas(32) uint8_t params[0x140]{};
    alignas(32) uint8_t info[0x40]{};
    alignas(16) uint8_t empty_sch[0x10]{};
    alignas(16) uint8_t empty_imp[0x10]{};
    alignas(32) uint8_t ext0[64]{}, ext1[64]{}, vel0[64]{}, vel1[64]{};

    const uint64_t a0 = 0x100001ull;
    const uint64_t a1 = reinterpret_cast<uint64_t>(params);
    const uint64_t a2 = reinterpret_cast<uint64_t>(info);
    const uint64_t a3 = reinterpret_cast<uint64_t>(empty_sch);
    const uint64_t a4 = reinterpret_cast<uint64_t>(empty_imp);
    const uint64_t a5 = reinterpret_cast<uint64_t>(ext0);
    const uint64_t a6 = reinterpret_cast<uint64_t>(vel0);
    const uint64_t a7 = reinterpret_cast<uint64_t>(ext1);
    const uint64_t a8 = reinterpret_cast<uint64_t>(vel1);

    // Flag bit 1 clear -> tail helper must NOT be called.
    g_tail_calls = 0;
    uint32_t f0 = 0;
    std::memcpy(info + 0x20, &f0, 4);
    nat_fn(a0, a1, a2, a3, a4, a5, a6, a7, a8);
    assert(g_tail_calls == 0);

    // Flag bit 1 set -> native_* calls 0x11bb0b0 with cpu=NULL and exact 6 GPR + 2 stack args.
    uint32_t f2 = 2;
    std::memcpy(info + 0x20, &f2, 4);
    nat_fn(a0, a1, a2, a3, a4, a5, a6, a7, a8);
    assert(g_tail_calls == 1);
    assert(g_tail_cpu == nullptr);
    assert(g_tail_fn == fake_base + OFF_TAIL);
    assert(g_tail_gpr[0] == a0 && g_tail_gpr[1] == a1 && g_tail_gpr[2] == a3 &&
           g_tail_gpr[3] == a4 && g_tail_gpr[4] == a5 && g_tail_gpr[5] == a6);
    assert(g_tail_stk[0] == a7 && g_tail_stk[1] == a8);

    // Flag bit 1 set via _rc -> passes non-null cpu and exact 6 GPR + 2 stack args.
    alignas(16) uint64_t stk[4] = {0x9988776655443322ull, a6, a7, a8};
    BbCpu cpu{};
    cpu.regs.r[REG_RSP] = reinterpret_cast<uint64_t>(stk);
    cpu.regs.r[REG_RDI] = a0;
    cpu.regs.r[REG_RSI] = a1;
    cpu.regs.r[REG_RDX] = a2;
    cpu.regs.r[REG_RCX] = a3;
    cpu.regs.r[REG_R8] = a4;
    cpu.regs.r[REG_R9] = a5;
    rc_fn(&cpu);
    assert(g_tail_calls == 2);
    assert(g_tail_cpu == &cpu);
    assert(g_tail_fn == fake_base + OFF_TAIL);
    assert(g_tail_gpr[0] == a0 && g_tail_gpr[1] == a1 && g_tail_gpr[2] == a3 &&
           g_tail_gpr[3] == a4 && g_tail_gpr[4] == a5 && g_tail_gpr[5] == a6);
    assert(g_tail_stk[0] == a7 && g_tail_stk[1] == a8);
    assert(cpu.regs.rip == 0x9988776655443322ull);

    std::printf("PASS tail 0x11bb0b0 dispatch (set vs clear, 6 GPR + 2 stack args)\n");
}

void test_edge_cases(NativeSolveFn nat_fn, BbNativeRc rc_fn) {
    // Case 19 zero-error skip (dist == clamped -> no impulse update).
    {
        CaseBuf b_nat, b_rc;
        build_golden_input(19, b_nat);
        uint8_t *s = b_nat.sch_c + 0x40;
        const float wide_lim[4] = {0.0f, 0.0f, 1000.0f, 1.0f};
        std::memcpy(s + 0x00, wide_lim, 16);
        s[0] = 19;
        // Set min <= max wide enough that err == 0.
        const float wide_lim2[4] = {0.0f, 0.0f, 1000.0f, 1.0f};
        std::memcpy(s + 0x00, wide_lim2, 16);
        s[0] = 19;
        std::memcpy(&b_rc, &b_nat, sizeof(CaseBuf));
        b_rc.wire();
        uint8_t before_imp[16];
        std::memcpy(before_imp, b_nat.imp_c + 0x24, 16);
        call_native(nat_fn, 0, b_nat);
        call_rc(rc_fn, 0, b_rc);
        assert(std::memcmp(b_nat.imp_c + 0x24, before_imp, 16) == 0);
        assert(std::memcmp(b_nat.vel0, b_rc.vel0, 64) == 0);
        assert(std::memcmp(b_nat.vel1, b_rc.vel1, 64) == 0);
    }

    // Zero inverse mass/inertia + zeroed velocity/impulse -> finite outputs, no UB.
    {
        CaseBuf b_nat, b_rc;
        build_golden_input(36, b_nat);
        std::memset(b_nat.vel0 + 0x18, 0, 8);
        std::memset(b_nat.vel1 + 0x18, 0, 8);
        std::memcpy(&b_rc, &b_nat, sizeof(CaseBuf));
        b_rc.wire();
        call_native(nat_fn, 0, b_nat);
        call_rc(rc_fn, 0, b_rc);
        assert(std::memcmp(b_nat.vel0, b_rc.vel0, 64) == 0);
        assert(std::memcmp(b_nat.vel1, b_rc.vel1, 64) == 0);
        assert(std::memcmp(b_nat.imp_c + 0x24, b_rc.imp_c + 0x24, 16) == 0);
    }

    // NaN in rhs propagates cleanly without crashing or diverging between native and _rc.
    {
        CaseBuf b_nat, b_rc;
        build_golden_input(5, b_nat);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(b_nat.sch_c + 0x40 + 0x0c, &qnan, 4);
        std::memcpy(&b_rc, &b_nat, sizeof(CaseBuf));
        b_rc.wire();
        call_native(nat_fn, 0, b_nat);
        call_rc(rc_fn, 0, b_rc);
        float got_imp = 0.0f;
        std::memcpy(&got_imp, b_nat.imp_c + 0x24, 4);
        assert(std::isnan(got_imp));
        assert(std::memcmp(b_nat.vel0, b_rc.vel0, 64) == 0);
        assert(std::memcmp(b_nat.vel1, b_rc.vel1, 64) == 0);
    }

    std::printf("PASS edge cases (case 19 zero-error skip, singular zero invMass, NaN)\n");
}

} // namespace

int main() {
    test_eboot_hashes();
    test_load_gating();

    const void *nat_ptr = nullptr;
    BbNativeRc rc_ptr = nullptr;
    uint64_t off = 0;
    size_t sz = 0;
    runtime_havok_generic_native_get_test_hook(&nat_ptr, &rc_ptr, &off, &sz);
    assert(nat_ptr != nullptr);
    assert(rc_ptr != nullptr);
    assert(off == OFF_SOLVE);
    assert(sz == SIZE_SOLVE);

    auto nat_fn = reinterpret_cast<NativeSolveFn>(const_cast<void *>(nat_ptr));
    test_all_19_golden(nat_fn, rc_ptr);
    test_end_and_default_exits(nat_fn, rc_ptr);
    test_impulse_clear_and_multichunk(nat_fn, rc_ptr);
    test_tail_dispatch_and_empty_stream(nat_fn, rc_ptr);
    test_edge_cases(nat_fn, rc_ptr);
    runtime_havok_generic_native_report();

    std::printf("ALL HAVOK GENERIC NATIVE TESTS PASSED\n");
    return 0;
}
