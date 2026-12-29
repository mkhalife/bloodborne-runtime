/* Standalone unit tests for the engine ARM64 kernels in runtime_engine_native.c:
 *   - 0x26adb90 (557 B):  CG::ResourceBinder::uploadConstants
 *   - 0x0bb2dc0 (511 B):  Yebis GPUPostEffect depth conversion wrapper
 *   - 0x0bdbe90 (1043 B): Yebis GPUPostEffect::GetDepthConversionFactor
 *
 * Also verifies 0x1d6f9d0 (FD4::ModelInstance::submit) is intentionally NOT registered.
 *
 * Links against runtime_engine_native.c with mocked bbcpu registration and call-bridge hooks,
 * testing exact callee arguments, call ordering, return-value propagation, register preservation,
 * BB_NATIVE_ENGINE=0 opt-out, corrupted-hash rejection, and live eboot.elf FNV-1a verification. */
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
    uint64_t r[16];
    uint64_t rip;
    uint64_t flags;
};

struct BbCpu {
    BbGuestRegs regs;
    uint8_t pad_v0[0x90 - sizeof(BbGuestRegs)];
    uint8_t v0[0x20];
    uint8_t v1[0x20];
    uint8_t pad_fs[0x298 - 0xd0];
    uint64_t fs_base;
    uint8_t tail[0x20];
};
static_assert(offsetof(BbCpu, v0) == 0x90, "BbCpu::v0 offset mismatch");
static_assert(offsetof(BbCpu, v1) == 0xb0, "BbCpu::v1 offset mismatch");

using BbNativeRc = void (*)(BbCpu *);

struct RegisteredHook {
    const void *native_fn = nullptr;
    BbNativeRc rc_fn = nullptr;
    size_t excl_size = 0;
};

struct RecordedCall {
    uint64_t fn = 0;
    int count = 0;
    uint64_t args[6]{};
    float xmm0 = 0.0f;
    float xmm1 = 0.0f;
};

static std::unordered_map<uint64_t, RegisteredHook> g_hooks;
static int g_mock_native_calls = 0;
static std::vector<RecordedCall> g_calls;

static uint64_t g_mock_base = 0x10000000ull;
static uint64_t g_mock_alloc_bucket_ret = 0;
static uint64_t g_mock_handle_write = 0;
static uint64_t g_mock_alloc_slot_ret = 0;
static uint16_t g_mock_alloc_slot_new_count = 0;
static uint8_t *g_mock_entry_for_slot = nullptr;
static bool g_mock_dirty_updates_fields = false;
static uint64_t g_mock_full_ret = 0;
static float g_mock_full_conv[4]{};

static constexpr uint64_t OFF_UPLOAD_CONST = 0x26adb90u;
static constexpr size_t SZ_UPLOAD_CONST = 557u;
static constexpr uint64_t OFF_ALLOC_BUCKET = 0x26addc0u;
static constexpr uint64_t OFF_MEMCPY_PLT = 0x2bbe578u;
static constexpr uint64_t OFF_GROW = 0x26adf50u;
static constexpr uint64_t OFF_ALLOC_SLOT = 0x26ae700u;

static constexpr uint64_t OFF_YEBIS_WRAP = 0x0bb2dc0u;
static constexpr size_t SZ_YEBIS_WRAP = 511u;
static constexpr uint64_t OFF_YEBIS_FACTOR = 0x0bdbe90u;
static constexpr size_t SZ_YEBIS_FACTOR = 1043u;
static constexpr uint64_t OFF_YEBIS_GLOBAL = 0x5465ed0u;
static constexpr uint64_t OFF_YEBIS_DIRTY = 0x0bdb120u;
static constexpr uint64_t OFF_YEBIS_ASSERT = 0x2bbf178u;
static constexpr uint64_t OFF_MODEL_SUBMIT = 0x1d6f9d0u;

extern "C" {
void runtime_engine_native_load(uint64_t image_base);
void runtime_engine_native_report(void);
void runtime_engine_native_set_test_base(uint64_t image_base, int has_yebis_factor);
void runtime_engine_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                          uint64_t *out_offsets, size_t *out_sizes,
                                          int max_count, int *out_count);

int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uint64_t address, const void *fn) { g_hooks[address].native_fn = fn; }
void bbcpu_set_native_rc(uint64_t address, BbNativeRc fn) { g_hooks[address].rc_fn = fn; }
void bbcpu_recomp_exclude(uint64_t address, size_t size) { g_hooks[address].excl_size = size; }
void bbcpu_note_native_call(void) { ++g_mock_native_calls; }
BbGuestRegs *bbcpu_rc_regs(BbCpu *cpu) { return &cpu->regs; }

uint64_t bbcpu_call(uintptr_t fn, int count, const uint64_t *args) {
    RecordedCall rc;
    rc.fn = fn;
    rc.count = count;
    for (int i = 0; i < count && i < 6; ++i) rc.args[i] = args[i];
    g_calls.push_back(rc);

    const uint64_t off = fn - g_mock_base;
    if (off == OFF_ALLOC_BUCKET) {
        assert(count == 3);
        uint64_t handle = 0;
        std::memcpy(&handle, reinterpret_cast<const void *>(args[1]), 8);
        g_mock_handle_write = handle;
        return g_mock_alloc_bucket_ret;
    }
    if (off == OFF_MEMCPY_PLT) {
        assert(count == 3);
        if (args[2] > 0) {
            std::memcpy(reinterpret_cast<void *>(args[0]),
                        reinterpret_cast<const void *>(args[1]), args[2]);
        }
        return args[0];
    }
    if (off == OFF_GROW) {
        assert(count == 2);
        return 0;
    }
    if (off == OFF_ALLOC_SLOT) {
        assert(count == 1);
        if (g_mock_alloc_slot_ret && g_mock_entry_for_slot) {
            uint32_t cnt = g_mock_alloc_slot_new_count;
            std::memcpy(g_mock_entry_for_slot + 0x10, &cnt, 4);
        }
        return g_mock_alloc_slot_ret;
    }
    if (off == OFF_YEBIS_DIRTY) {
        assert(count == 1);
        uint8_t *self = reinterpret_cast<uint8_t *>(args[0]);
        self[0x6d5] = 0;
        if (g_mock_dirty_updates_fields) {
            float znear = 0.5f, zfar = 500.0f;
            std::memcpy(self + 0x57c, &znear, 4);
            std::memcpy(self + 0x580, &zfar, 4);
        }
        return 0;
    }
    if (off == OFF_YEBIS_ASSERT) {
        assert(count == 2);
        return 0;
    }
    std::fprintf(stderr, "Unexpected mocked bbcpu_call offset 0x%llx\n",
                 static_cast<unsigned long long>(off));
    std::abort();
}

void bbcpu_call_full(uintptr_t fn, const uint64_t gpr[6], const uint8_t xmm[8][16],
                     uint64_t out_gpr[2], uint8_t out_xmm[2][16]) {
    RecordedCall rc;
    rc.fn = fn;
    rc.count = 4;
    for (int i = 0; i < 6; ++i) rc.args[i] = gpr[i];
    std::memcpy(&rc.xmm0, xmm[0], 4);
    std::memcpy(&rc.xmm1, xmm[1], 4);
    g_calls.push_back(rc);

    assert(fn - g_mock_base == OFF_YEBIS_FACTOR);
    std::memcpy(reinterpret_cast<void *>(gpr[1]), g_mock_full_conv, sizeof(g_mock_full_conv));
    out_gpr[0] = g_mock_full_ret;
    out_gpr[1] = 0;
    std::memset(out_xmm, 0, 32);
}
}

namespace {

using UploadFn = void (*)(void *, void *, const void *, void *, const void *);
using YebisWrapFn = float (*)(void *, int32_t, int32_t, float);
using YebisFactorFn = int32_t (*)(void *, float *, int32_t, int32_t, float, float);

uint32_t fbits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return b;
}

float neg_f32(float v) {
    uint32_t b = fbits(v) ^ 0x80000000u;
    std::memcpy(&v, &b, 4);
    return v;
}

void put_f32(uint8_t *p, float v) { std::memcpy(p, &v, 4); }
void put_u16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); }
void put_u32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
void put_i32(uint8_t *p, int32_t v) { std::memcpy(p, &v, 4); }
void put_u64(uint8_t *p, uint64_t v) { std::memcpy(p, &v, 8); }
uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; std::memcpy(&v, p, 8); return v; }

void call_upload_rc(BbNativeRc fn, void *entry, void *ctx, const void *stage_tbl,
                    void *bind, const void *src) {
    uint64_t stack[4] = {0x1122334455667788ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(entry);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(ctx);
    cpu.regs.r[2] = reinterpret_cast<uint64_t>(stage_tbl);
    cpu.regs.r[1] = reinterpret_cast<uint64_t>(bind);
    cpu.regs.r[8] = reinterpret_cast<uint64_t>(src);
    fn(&cpu);
    assert(cpu.regs.rip == 0x1122334455667788ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

float call_yebis_wrap_rc(BbNativeRc fn, int32_t src_fmt, int32_t dst_fmt, float val) {
    uint64_t stack[4] = {0xabcdef0123456789ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[6] = static_cast<uint32_t>(src_fmt);
    cpu.regs.r[2] = static_cast<uint32_t>(dst_fmt);
    std::memset(cpu.v0, 0xff, 16);
    std::memcpy(cpu.v0, &val, 4);
    fn(&cpu);
    assert(cpu.regs.rip == 0xabcdef0123456789ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    float res = 0.0f;
    std::memcpy(&res, cpu.v0, 4);
    for (int i = 4; i < 16; ++i) assert(cpu.v0[i] == 0);
    return res;
}

int32_t call_yebis_factor_rc(BbNativeRc fn, void *self, float *out, int32_t src_fmt,
                             int32_t dst_fmt, float store_scale, float store_offset) {
    uint64_t stack[4] = {0xfedcba9876543210ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(self);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(out);
    cpu.regs.r[2] = static_cast<uint32_t>(src_fmt);
    cpu.regs.r[1] = static_cast<uint32_t>(dst_fmt);
    std::memcpy(cpu.v0, &store_scale, 4);
    std::memcpy(cpu.v1, &store_offset, 4);
    fn(&cpu);
    assert(cpu.regs.rip == 0xfedcba9876543210ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    return static_cast<int32_t>(cpu.regs.r[0]);
}

void test_live_eboot_hashes() {
    std::vector<const char *> paths;
    if (const char *env = std::getenv("BB_EBOOT_ELF")) paths.push_back(env);
    paths.push_back("bloodborne-ios/runtime/recomp/out/eboot.elf");
    paths.push_back("../bloodborne-ios/runtime/recomp/out/eboot.elf");

    const char *found = nullptr;
    for (const char *p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) { found = p; break; }
    }
    if (!found) {
        // Still exercise opt-out and corrupted-hash rejection on a synthetic zeroed image.
        const size_t img_size = OFF_UPLOAD_CONST + SZ_UPLOAD_CONST + 64;
        std::vector<uint8_t> image(img_size, 0);
        const uint64_t base = reinterpret_cast<uint64_t>(image.data());
        g_hooks.clear();
        setenv("BB_NATIVE_ENGINE", "0", 1);
        runtime_engine_native_load(base);
        assert(g_hooks.empty());
        unsetenv("BB_NATIVE_ENGINE");
        runtime_engine_native_load(base);
        assert(g_hooks.empty()); // zeroed bytes fail FNV-1a verification
        runtime_engine_native_set_test_base(0, 0);
        std::puts("PASS synthetic opt-out/hash-reject (SKIP live eboot.elf check)");
        return;
    }

    std::ifstream f(found, std::ios::binary);
    std::vector<uint8_t> eh(64);
    f.read(reinterpret_cast<char *>(eh.data()), 64);
    uint64_t phoff = 0;
    uint16_t phentsize = 0, phnum = 0;
    std::memcpy(&phoff, &eh[32], 8);
    std::memcpy(&phentsize, &eh[54], 2);
    std::memcpy(&phnum, &eh[56], 2);

    uint64_t seg_vaddr = 0, seg_off = 0, seg_filesz = 0;
    for (uint16_t i = 0; i < phnum; ++i) {
        std::vector<uint8_t> ph(phentsize);
        f.seekg(static_cast<std::streamoff>(phoff + i * phentsize));
        f.read(reinterpret_cast<char *>(ph.data()), phentsize);
        uint32_t p_type = 0;
        std::memcpy(&p_type, &ph[0], 4);
        if (p_type == 1) {
            std::memcpy(&seg_off, &ph[8], 8);
            std::memcpy(&seg_vaddr, &ph[16], 8);
            std::memcpy(&seg_filesz, &ph[32], 8);
            break;
        }
    }
    assert(seg_filesz > OFF_UPLOAD_CONST + SZ_UPLOAD_CONST);

    // Sparse buffer mapped at offset 0 covering all 3 verified functions.
    const size_t img_size = OFF_UPLOAD_CONST + SZ_UPLOAD_CONST + 64;
    std::vector<uint8_t> image(img_size, 0);
    auto load_slice = [&](uint64_t va, size_t sz) {
        f.seekg(static_cast<std::streamoff>(seg_off + (va - seg_vaddr)));
        f.read(reinterpret_cast<char *>(image.data() + va), static_cast<std::streamsize>(sz));
    };
    load_slice(OFF_UPLOAD_CONST, SZ_UPLOAD_CONST);
    load_slice(OFF_YEBIS_WRAP, SZ_YEBIS_WRAP);
    load_slice(OFF_YEBIS_FACTOR, SZ_YEBIS_FACTOR);

    const uint64_t base = reinterpret_cast<uint64_t>(image.data());

    // Opt-out check.
    g_hooks.clear();
    setenv("BB_NATIVE_ENGINE", "0", 1);
    runtime_engine_native_load(base);
    assert(g_hooks.empty());

    // Default enabled check.
    unsetenv("BB_NATIVE_ENGINE");
    runtime_engine_native_load(base);
    assert(g_hooks.size() == 3);
    assert(g_hooks.count(base + OFF_MODEL_SUBMIT) == 0);
    assert(g_hooks[base + OFF_UPLOAD_CONST].excl_size == SZ_UPLOAD_CONST);
    assert(g_hooks[base + OFF_YEBIS_WRAP].excl_size == SZ_YEBIS_WRAP);
    assert(g_hooks[base + OFF_YEBIS_FACTOR].excl_size == SZ_YEBIS_FACTOR);

    // Hash mismatch check on yebisWrap only.
    g_hooks.clear();
    image[OFF_YEBIS_WRAP + 10] ^= 0x55u;
    runtime_engine_native_load(base);
    assert(g_hooks.size() == 2);
    assert(g_hooks.count(base + OFF_YEBIS_WRAP) == 0);
    assert(g_hooks.count(base + OFF_UPLOAD_CONST) == 1);
    assert(g_hooks.count(base + OFF_YEBIS_FACTOR) == 1);

    std::printf("PASS live eboot.elf FNV-1a check (%s)\n", found);
}

void test_upload_constants(UploadFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);

    std::vector<uint8_t> entry(0x40, 0);
    std::vector<uint8_t> ctx(0xc000, 0);
    std::vector<uint8_t> stage_tbl(0x4000, 0);
    std::vector<uint8_t> bind(0x80, 0);
    std::vector<uint16_t> cache(16, 0);
    std::vector<uint8_t> src(64, 0x7a), dst_buf(64, 0);
    std::vector<uint8_t> bucket0(128 * 16, 0), bucket1(128 * 16, 0);
    uint64_t bucket_ptrs[3] = {0, 0, 0};

    put_u32(bind.data() + 0x2c, 32); // size
    put_u64(bind.data() + 0x50, reinterpret_cast<uint64_t>(cache.data()));
    const uint32_t dirty_mask = (0x05u << 16) | 0x0au; // stages 0,2 ; slots 1,3
    put_u32(bind.data() + 0x44, dirty_mask);
    // Match bind on (stage=0, slot=1) and (stage=2, slot=3), mismatch on others.
    put_u64(stage_tbl.data() + 0 * 0x4f8 + 0xa18 + 1 * 8, reinterpret_cast<uint64_t>(bind.data()));
    put_u64(stage_tbl.data() + 2 * 0x4f8 + 0xa18 + 3 * 8, reinterpret_cast<uint64_t>(bind.data()));
    put_u64(stage_tbl.data() + 0 * 0x4f8 + 0xa18 + 3 * 8, 0xdeadull);

    const uint64_t key = reinterpret_cast<uint64_t>(bind.data() + 0x18);

    // 1. alloc_bucket returns NULL -> early return.
    g_calls.clear();
    g_mock_alloc_bucket_ret = 0;
    abi_fn(entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_ALLOC_BUCKET);
    assert(g_calls[0].args[0] == reinterpret_cast<uint64_t>(ctx.data() + 0xb3e0));
    assert(g_calls[0].args[2] == 32u);
    assert(g_mock_handle_write == reinterpret_cast<uint64_t>(ctx.data() + 0x10));

    // 2. eidx <= 15 cache HIT via _rc.
    bucket_ptrs[0] = reinterpret_cast<uint64_t>(bucket0.data());
    put_u64(entry.data() + 0x08, reinterpret_cast<uint64_t>(bucket_ptrs));
    put_u32(entry.data() + 0x10, 3);
    put_u16(entry.data() + 0x18, 2); // eidx = 2
    cache[2] = 2;                    // 1-based -> pos = 1
    put_u64(bucket0.data() + 1 * 16, key);
    g_calls.clear();
    g_mock_alloc_bucket_ret = reinterpret_cast<uint64_t>(dst_buf.data());
    std::fill(dst_buf.begin(), dst_buf.end(), 0);
    put_u64(ctx.data() + 0 * 0x640 + 0x78, 0x1ull);
    put_u64(ctx.data() + 2 * 0x640 + 0x78, 0x2ull);
    call_upload_rc(rc_fn, entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 2);
    assert(g_calls[0].fn == g_mock_base + OFF_ALLOC_BUCKET);
    assert(g_calls[1].fn == g_mock_base + OFF_MEMCPY_PLT);
    assert(std::memcmp(dst_buf.data(), src.data(), 32) == 0);
    assert(dst_buf[32] == 0);
    assert(get_u64(bucket0.data() + 1 * 16 + 8) == reinterpret_cast<uint64_t>(dst_buf.data()));
    assert(get_u64(ctx.data() + 0 * 0x640 + 0x78) == (0x1ull | (1ull << 17)));
    assert(get_u64(ctx.data() + 2 * 0x640 + 0x78) == (0x2ull | (1ull << 19)));

    // 3. eidx <= 15 cache MISS (stale key) + count == 0xffff -> grow + alloc_slot + cache update.
    uint8_t new_slot[16]{};
    put_u32(entry.data() + 0x10, 0xffffu);
    put_u64(bucket0.data() + 1 * 16, 0x1234ull); // mismatch
    g_mock_alloc_slot_ret = reinterpret_cast<uint64_t>(new_slot);
    g_mock_entry_for_slot = entry.data();
    g_mock_alloc_slot_new_count = 42u;
    g_calls.clear();
    abi_fn(entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 4);
    assert(g_calls[0].fn == g_mock_base + OFF_ALLOC_BUCKET);
    assert(g_calls[1].fn == g_mock_base + OFF_MEMCPY_PLT);
    assert(g_calls[2].fn == g_mock_base + OFF_GROW);
    assert(g_calls[2].args[0] == reinterpret_cast<uint64_t>(entry.data()));
    assert(g_calls[2].args[1] == reinterpret_cast<uint64_t>(ctx.data()));
    assert(g_calls[3].fn == g_mock_base + OFF_ALLOC_SLOT);
    assert(get_u64(new_slot) == key);
    assert(get_u64(new_slot + 8) == reinterpret_cast<uint64_t>(dst_buf.data()));
    assert(cache[2] == 42u);

    // 4. eidx > 15 multi-bucket linear scan HIT in bucket1 (count = 130, tail_limit = 2).
    bucket_ptrs[0] = reinterpret_cast<uint64_t>(bucket0.data());
    bucket_ptrs[1] = reinterpret_cast<uint64_t>(bucket1.data());
    bucket_ptrs[2] = 0;
    put_u16(entry.data() + 0x18, 20); // > 15
    put_u32(entry.data() + 0x10, 130);
    std::memset(bucket0.data(), 0, bucket0.size());
    std::memset(bucket1.data(), 0, bucket1.size());
    put_u64(bucket1.data() + 1 * 16, key); // 2nd entry in bucket1 (index 129)
    g_calls.clear();
    call_upload_rc(rc_fn, entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 2); // HIT -> no alloc_slot
    assert(get_u64(bucket1.data() + 1 * 16 + 8) == reinterpret_cast<uint64_t>(dst_buf.data()));

    // 5. eidx > 15 linear scan MISS + alloc_slot returns NULL -> early return, no dirty write.
    put_u64(bucket1.data() + 1 * 16, 0x9999ull);
    g_mock_alloc_slot_ret = 0;
    put_u64(ctx.data() + 0 * 0x640 + 0x78, 0ull);
    g_calls.clear();
    abi_fn(entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 3);
    assert(g_calls[2].fn == g_mock_base + OFF_ALLOC_SLOT);
    assert(get_u64(ctx.data() + 0 * 0x640 + 0x78) == 0ull);

    std::puts("PASS uploadConstants (5 branch/ABI/_rc/callee-order cases)");
}

void test_yebis_factor(YebisFactorFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);

    std::vector<uint8_t> self(0x1000, 0);
    std::vector<uint8_t> dof(0x200, 0);
    put_i32(self.data() + 0x454, 1); // default format
    put_u64(self.data() + 0x128, reinterpret_cast<uint64_t>(dof.data()));
    put_f32(self.data() + 0x57c, 0.1f);  // znear
    put_f32(self.data() + 0x580, 100.0f); // zfar
    put_f32(self.data() + 0xc60, 2.0f);
    put_f32(self.data() + 0xc50, 3.0f);
    put_f32(self.data() + 0xc54, -0.5f);
    put_f32(self.data() + 0xc58, 0.25f);
    put_f32(self.data() + 0xc5c, 0.75f);
    put_f32(dof.data() + 0x1b0, 4.0f);
    self[0xc4c] = 1;

    // 1. All 16 (src, dst) pairs in {0..3} x {0..3}, comparing ABI vs _rc vs manual reference.
    int pair_count = 0;
    for (int src = 0; src < 4; ++src) {
        for (int dst = 0; dst < 4; ++dst) {
            float ref[4]{}, got_abi[4]{}, got_rc[4]{};
            float scale = 1.0f, offset = 0.0f;
            if (src != dst) {
                int lo = src < dst ? src : dst;
                int hi = src > dst ? src : dst;
                float zn = 0.1f, zf = 100.0f;
                if (lo <= 0 && hi > 0) {
                    scale = ((zf - zn) * 2.0f) / (zn * zf);
                    offset = (scale * 0.0f) + (1.0f - (2.0f / zn));
                }
                if (lo <= 1 && hi >= 2) {
                    scale = scale * 3.0f;
                    offset = (offset * 3.0f) + (-0.5f);
                }
                if (lo <= 2 && hi >= 3) {
                    float tmp = (offset * 0.25f) + 0.75f;
                    scale = (scale * 0.25f) * 4.0f;
                    offset = (tmp * 4.0f) + 0.0f;
                }
                if (lo == dst) {
                    offset = neg_f32(offset) / scale;
                    scale = 1.0f / scale;
                }
            }
            ref[0] = scale;
            ref[1] = offset;
            ref[2] = 1.0f / scale;
            ref[3] = neg_f32(offset) / scale;

            g_calls.clear();
            assert(abi_fn(self.data(), got_abi, src, dst, 1.0f, 0.0f) == 0);
            assert(call_yebis_factor_rc(rc_fn, self.data(), got_rc, src, dst, 1.0f, 0.0f) == 0);
            assert(g_calls.empty());
            for (int k = 0; k < 4; ++k) {
                assert(fbits(got_abi[k]) == fbits(ref[k]));
                assert(fbits(got_rc[k]) == fbits(ref[k]));
            }
            ++pair_count;
        }
    }

    // 2. Store scale/offset rescaling + dirty flag triggering 0xbdb120 (updates znear=0.5, zfar=500).
    self[0x6d5] = 1;
    g_mock_dirty_updates_fields = true;
    g_calls.clear();
    float out[4]{};
    assert(abi_fn(self.data(), out, 0, 2, 2.5f, 0.3f) == 0);
    assert(g_calls.size() == 1); // dirty callback clears self[0x6d5] to 0
    assert(g_calls[0].fn == g_mock_base + OFF_YEBIS_DIRTY);
    {
        const float zn = 0.5f, zf = 500.0f;
        float rs = ((zf - zn) * 2.0f) / (zn * zf);
        float ro = (rs * 0.0f) + (1.0f - (2.0f / zn));
        rs = rs * 3.0f;
        ro = (ro * 3.0f) + (-0.5f);
        ro = ro - (rs * (0.3f / 2.5f));
        rs = rs * (1.0f / 2.5f);
        const float ref[4] = {rs, ro, 1.0f / rs, neg_f32(ro) / rs};
        for (int k = 0; k < 4; ++k) {
            assert(fbits(out[k]) == fbits(ref[k]));
        }
    }
    g_mock_dirty_updates_fields = false;

    // 3. Assertion triggers on invalid args / c4b+c4c mismatch.
    self[0xc4b] = 1;
    put_f32(self.data() + 0x6d8, 999.0f); // != 2.0f
    put_f32(dof.data() + 0x1b4, 999.0f);  // != 3.0f
    g_calls.clear();
    assert(abi_fn(self.data(), out, 7, 1, 0.0f, 0.0f) == 0);
    assert(g_calls.size() >= 5); // src==7, src>=4, store_scale==0, base_dist, scale_off
    for (const auto &c : g_calls) assert(c.fn == g_mock_base + OFF_YEBIS_ASSERT);

    std::printf("PASS yebisFactor (%d format pairs + dirty + store rescale + asserts)\n", pair_count);
}

void test_yebis_wrap(YebisWrapFn abi_fn, BbNativeRc rc_fn) {
    std::vector<uint8_t> image_mem(OFF_YEBIS_GLOBAL + 16, 0);
    const uint64_t saved_mock = g_mock_base;
    g_mock_base = reinterpret_cast<uint64_t>(image_mem.data());
    runtime_engine_native_set_test_base(g_mock_base, 1);

    std::vector<uint8_t> self(0x1000, 0);
    put_u64(image_mem.data() + OFF_YEBIS_GLOBAL, reinterpret_cast<uint64_t>(self.data()));
    put_f32(self.data() + 0x57c, 0.1f);
    put_f32(self.data() + 0x580, 100.0f);
    put_f32(self.data() + 0xc60, 2.0f);
    put_i32(self.data() + 0x454, 0);

    // 1. Both 0x448 and 0x50 null -> identity factors; src==7 & dst==7 roundtrip!
    const float v = 5.0f;
    const float r_abi = abi_fn(nullptr, 7, 7, v);
    const float r_rc = call_yebis_wrap_rc(rc_fn, 7, 7, v);
    assert(fbits(r_abi) == fbits(r_rc));
    assert(std::fabs(r_abi - v) < 1e-4f);

    // 2. Non-null texture + m_eDepthFactorSource == 8 triggers assert.
    put_u64(self.data() + 0x448, 0x1234ull);
    put_i32(self.data() + 0x450, 8);
    put_f32(self.data() + 0x458, 2.0f); // d_factor
    put_f32(self.data() + 0x45c, 0.5f);
    put_f32(self.data() + 0x460, 3.0f); // s_factor
    put_f32(self.data() + 0x464, 0.25f);
    g_calls.clear();
    const float r6 = abi_fn(nullptr, 6, 6, 4.0f);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_YEBIS_ASSERT);
    // conv starts {1, 0}; src==6 -> {3, 0.25}; dst==6 -> {6, 0.5 + 0.5 = 1.0}; res = 1.0 + 4.0*6.0 = 25.0
    assert(fbits(r6) == fbits(25.0f));
    assert(fbits(call_yebis_wrap_rc(rc_fn, 6, 6, 4.0f)) == fbits(25.0f));

    // 3. Fallback when has_yebis_factor == 0 bridges via bbcpu_call_full.
    runtime_engine_native_set_test_base(g_mock_base, 0);
    put_i32(self.data() + 0x450, 1);
    g_mock_full_ret = 0;
    g_mock_full_conv[0] = 2.0f;
    g_mock_full_conv[1] = 7.0f;
    g_calls.clear();
    const float rf = call_yebis_wrap_rc(rc_fn, 1, 2, 3.0f);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_YEBIS_FACTOR);
    assert(fbits(g_calls[0].xmm0) == fbits(1.0f));
    assert(fbits(g_calls[0].xmm1) == fbits(0.0f));
    assert(fbits(rf) == fbits(13.0f)); // 7.0 + 3.0 * 2.0

    g_mock_base = saved_mock;
    std::puts("PASS yebisWrap (7->7 roundtrip + src/dst=6 factor + assert + call_full fallback)");
}

} // namespace

int main() {
    test_live_eboot_hashes();

    const void *native_fns[3]{};
    BbNativeRc rc_fns[3]{};
    uint64_t offsets[3]{};
    size_t sizes[3]{};
    int count = 0;
    runtime_engine_native_get_test_hooks(native_fns, rc_fns, offsets, sizes, 3, &count);
    assert(count == 3);
    assert(offsets[0] == OFF_UPLOAD_CONST && sizes[0] == SZ_UPLOAD_CONST);
    assert(offsets[1] == OFF_YEBIS_WRAP && sizes[1] == SZ_YEBIS_WRAP);
    assert(offsets[2] == OFF_YEBIS_FACTOR && sizes[2] == SZ_YEBIS_FACTOR);

    test_upload_constants(reinterpret_cast<UploadFn>(const_cast<void *>(native_fns[0])), rc_fns[0]);
    test_yebis_factor(reinterpret_cast<YebisFactorFn>(const_cast<void *>(native_fns[2])), rc_fns[2]);
    test_yebis_wrap(reinterpret_cast<YebisWrapFn>(const_cast<void *>(native_fns[1])), rc_fns[1]);
    runtime_engine_native_report();
    return 0;
}
