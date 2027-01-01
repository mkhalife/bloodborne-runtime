/* Standalone unit tests for GNM shader/buffer helper kernels in runtime_gnm_native.c:
 *   - 0x10873a0 (163 B): Gnm::generatePsInputUsage (preserves & 0x3fu mask verbatim)
 *   - 0x10710c0 ( 69 B): Gnm::Buffer::setResourceMemoryType */
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

struct BbGuestRegs {
    uint64_t r[16];
    uint64_t rip;
    uint64_t flags;
};

struct BbCpu {
    BbGuestRegs regs;
};

using BbNativeRc = void (*)(BbCpu *);
using RuntimeGnmDrawHook = void (*)(void *, uint64_t);

struct RegisteredHook {
    const void *native_fn = nullptr;
    BbNativeRc rc_fn = nullptr;
    size_t excl_size = 0;
};

static std::unordered_map<uint64_t, RegisteredHook> g_hooks;
static int g_mock_native_calls = 0;

extern "C" {
uint64_t bb_image_base = 0;
void runtime_gnm_native_load(uint64_t image_base);
void runtime_gnm_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                       uint64_t *out_offsets, size_t *out_sizes,
                                       int max_count, int *out_count);

int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uint64_t address, const void *fn) { g_hooks[address].native_fn = fn; }
void bbcpu_set_native_rc(uint64_t address, BbNativeRc fn) { g_hooks[address].rc_fn = fn; }
void bbcpu_recomp_exclude(uint64_t address, size_t size) { g_hooks[address].excl_size = size; }
void bbcpu_note_native_call_cpu(BbCpu *cpu) { (void)cpu; ++g_mock_native_calls; }
BbGuestRegs *bbcpu_rc_regs(BbCpu *cpu) { return &cpu->regs; }
uint64_t bbcpu_guest_rip(void) { return 0; }
int bbcpu_is_guest(uint64_t addr) { (void)addr; return 0; }
uint64_t bbcpu_import_return(void) { return 0; }
uint64_t bbcpu_guest_return(uint64_t ret) { return ret; }
uint64_t bbcpu_call_abi(uintptr_t target, int argc, const uint64_t *args) {
    (void)target; (void)argc; (void)args; return 0;
}
}

namespace {

constexpr uint64_t OFF_PREFETCH = 0x1073f50u;
constexpr size_t SZ_PREFETCH = 0x89u;
constexpr uint64_t OFF_FLUSH_WAIT = 0x11d7030u;
constexpr size_t SZ_FLUSH_WAIT = 0x96u;
constexpr uint64_t OFF_GEN_PS_INPUT_USAGE = 0x10873a0u;
constexpr size_t SZ_GEN_PS_INPUT_USAGE = 0xa3u;
constexpr uint64_t OFF_SET_RES_MEM_TYPE = 0x10710c0u;
constexpr size_t SZ_SET_RES_MEM_TYPE = 0x45u;

using GenPsFn = void (*)(uint32_t *, const uint16_t *, uint32_t, const uint16_t *, uint32_t);
using SetRmtFn = void (*)(uint32_t *, uint32_t, uint32_t, uint32_t);

void test_live_eboot_hashes() {
    const char *candidates[] = {
        std::getenv("BB_EBOOT_ELF"),
        "bloodborne-ios/runtime/recomp/out/eboot.elf",
        "recomp/out/eboot.elf",
        "../recomp/out/eboot.elf",
    };
    const char *found = nullptr;
    std::ifstream f;
    for (const char *p : candidates) {
        if (!p || !*p) continue;
        f.open(p, std::ios::binary);
        if (f.good()) {
            found = p;
            break;
        }
        f.clear();
    }
    if (!found) {
        std::puts("SKIP live eboot.elf FNV-1a check (eboot.elf not found)");
        return;
    }
    const size_t img_size = OFF_FLUSH_WAIT + SZ_FLUSH_WAIT + 64u;
    std::vector<uint8_t> image(img_size, 0);
    auto load_slice = [&](uint64_t va, size_t sz) {
        f.seekg(static_cast<std::streamoff>(0x4000u + va));
        f.read(reinterpret_cast<char *>(image.data() + va), static_cast<std::streamsize>(sz));
    };
    load_slice(OFF_PREFETCH, SZ_PREFETCH);
    load_slice(OFF_FLUSH_WAIT, SZ_FLUSH_WAIT);
    load_slice(OFF_GEN_PS_INPUT_USAGE, SZ_GEN_PS_INPUT_USAGE);
    load_slice(OFF_SET_RES_MEM_TYPE, SZ_SET_RES_MEM_TYPE);

    const uint64_t base = reinterpret_cast<uint64_t>(image.data());
    setenv("BB_NATIVE_GNM_HELPERS", "0", 1);
    g_hooks.clear();
    runtime_gnm_native_load(base);
    assert(g_hooks.count(base + OFF_GEN_PS_INPUT_USAGE) == 0);
    assert(g_hooks.count(base + OFF_SET_RES_MEM_TYPE) == 0);

    unsetenv("BB_NATIVE_GNM_HELPERS");
    g_hooks.clear();
    runtime_gnm_native_load(base);
    assert(g_hooks[base + OFF_GEN_PS_INPUT_USAGE].excl_size == SZ_GEN_PS_INPUT_USAGE);
    assert(g_hooks[base + OFF_SET_RES_MEM_TYPE].excl_size == SZ_SET_RES_MEM_TYPE);

    image[OFF_GEN_PS_INPUT_USAGE + 3] ^= 0xffu;
    g_hooks.clear();
    runtime_gnm_native_load(base);
    assert(g_hooks.count(base + OFF_GEN_PS_INPUT_USAGE) == 0);
    assert(g_hooks.count(base + OFF_SET_RES_MEM_TYPE) == 1);
    image[OFF_GEN_PS_INPUT_USAGE + 3] ^= 0xffu;

    image[OFF_SET_RES_MEM_TYPE + 3] ^= 0xffu;
    g_hooks.clear();
    runtime_gnm_native_load(base);
    assert(g_hooks.count(base + OFF_GEN_PS_INPUT_USAGE) == 1);
    assert(g_hooks.count(base + OFF_SET_RES_MEM_TYPE) == 0);
    image[OFF_SET_RES_MEM_TYPE + 3] ^= 0xffu;

    std::printf("PASS GNM live eboot.elf FNV-1a check (%s, 2/2 helpers)\n", found);
}

void test_gen_ps_input_usage(GenPsFn abi_fn, BbNativeRc rc_fn) {
    auto ref = [](uint32_t *out, const uint16_t *vs, uint32_t vsc,
                  const uint16_t *ps, uint32_t psc) {
        const auto *vsb = reinterpret_cast<const uint8_t *>(vs);
        const auto *psb = reinterpret_cast<const uint8_t *>(ps);
        for (uint32_t i = 0; i < psc; ++i) {
            uint32_t slot = 0x20u;
            for (uint32_t j = 0; j < vsc; ++j) {
                if (vsb[2 * j] == psb[2 * i]) {
                    slot = vsb[2 * j + 1];
                    break;
                }
            }
            uint32_t w = ps[i];
            uint32_t v = (((w >> 7) & 0x1e0u) | slot) & 0x3fu;
            v |= (static_cast<uint32_t>(psb[2 * i + 1]) & 0x3u) << 8;
            v |= (((w >> 10) | (w >> 12)) & 1u) << 10;
            out[i] = v;
        }
    };

    const uint16_t vs[4] = {
        static_cast<uint16_t>(0x05 | (0x03 << 8)),
        static_cast<uint16_t>(0x12 | (0x1f << 8)),
        static_cast<uint16_t>(0x12 | (0x07 << 8)), // duplicate semantic: first wins
        static_cast<uint16_t>(0x20 | (0xff << 8)), // high slot truncated by & 0x3fu
    };
    const uint16_t ps[5] = {
        static_cast<uint16_t>(0x05 | (0x00 << 8)),
        static_cast<uint16_t>(0x12 | (0x13 << 8)),
        static_cast<uint16_t>(0x99 | (0x05 << 8)), // miss -> 0x20
        static_cast<uint16_t>(0x20 | (0xfc << 8)), // tests bit 12 + mask 0x3f + bit 10
        static_cast<uint16_t>(0x99 | (0xff << 8)),
    };
    uint32_t exp[5]{}, got_abi[5]{}, got_rc[5]{};
    ref(exp, vs, 4, ps, 5);
    abi_fn(got_abi, vs, 4, ps, 5);

    uint64_t stk[2] = {0x10873a000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(got_rc);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(vs);
    cpu.regs.r[2] = 4;
    cpu.regs.r[1] = reinterpret_cast<uint64_t>(ps);
    cpu.regs.r[8] = 5;
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x10873a000011ull);
    for (int i = 0; i < 5; ++i) {
        assert(got_abi[i] == exp[i] && got_rc[i] == exp[i]);
    }

    // ps_count == 0 and vs_count == 0
    uint32_t sentinel = 0xdeadbeefu;
    abi_fn(&sentinel, vs, 4, ps, 0);
    assert(sentinel == 0xdeadbeefu);
    uint32_t miss = 0;
    abi_fn(&miss, vs, 0, ps, 1);
    assert(miss == 0x20u);
    std::puts("PASS Gnm::generatePsInputUsage (0x10873a0: match/miss/&0x3fu/bits 8..10/empty)");
}

void test_set_res_mem_type(SetRmtFn abi_fn, BbNativeRc rc_fn) {
    for (uint32_t type = 0; type < 32u; ++type) {
        for (uint32_t w : {0u, 1u, 5u}) {
            for (uint32_t r : {0u, 1u, 9u}) {
                uint32_t exp[4] = {0x11111111u, 0xaaaa5555u, 0x22222222u, 0xf0f0f0f0u};
                uint32_t abi[4] = {0x11111111u, 0xaaaa5555u, 0x22222222u, 0xf0f0f0f0u};
                uint32_t rc[4]  = {0x11111111u, 0xaaaa5555u, 0x22222222u, 0xf0f0f0f0u};

                const uint32_t field = ((w != 0u) ? 3u : 0u) | ((type >> 2) & 4u);
                exp[3] = (exp[3] & 0xc7ffffffu) | (field << 27);
                exp[1] = (exp[1] & 0xffff0fffu) | ((type & 3u) << 14) | ((r != 0u) ? 0x3000u : 0u);

                abi_fn(abi, type, w, r);
                uint64_t stk[2] = {0x10710c000011ull, 0};
                BbCpu cpu{};
                cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
                cpu.regs.r[7] = reinterpret_cast<uint64_t>(rc);
                cpu.regs.r[6] = type;
                cpu.regs.r[2] = w;
                cpu.regs.r[1] = r;
                rc_fn(&cpu);
                assert(cpu.regs.rip == 0x10710c000011ull);
                assert(std::memcmp(abi, exp, sizeof(exp)) == 0);
                assert(std::memcmp(rc, exp, sizeof(exp)) == 0);
            }
        }
    }
    std::puts("PASS Gnm::Buffer::setResourceMemoryType (0x10710c0: 288 type/write/read combos)");
}

} // namespace

int main() {
    test_live_eboot_hashes();
    const void *native_fns[2]{};
    BbNativeRc rc_fns[2]{};
    uint64_t offsets[2]{};
    size_t sizes[2]{};
    int count = 0;
    runtime_gnm_native_get_test_hooks(native_fns, rc_fns, offsets, sizes, 2, &count);
    assert(count == 2);
    assert(offsets[0] == OFF_GEN_PS_INPUT_USAGE && sizes[0] == SZ_GEN_PS_INPUT_USAGE);
    assert(offsets[1] == OFF_SET_RES_MEM_TYPE && sizes[1] == SZ_SET_RES_MEM_TYPE);
    test_gen_ps_input_usage(reinterpret_cast<GenPsFn>(const_cast<void *>(native_fns[0])), rc_fns[0]);
    test_set_res_mem_type(reinterpret_cast<SetRmtFn>(const_cast<void *>(native_fns[1])), rc_fns[1]);
    std::puts("ALL GNM helper native tests passed!");
    return 0;
}
