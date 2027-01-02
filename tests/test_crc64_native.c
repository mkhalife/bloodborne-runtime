/* Standalone unit tests for Slice-by-8 DL::Crc64::update in runtime_crc64.c:
 *   - 0xe48060 (0x2e B): DL::Crc64::update using table at 0x5121f40
 *
 * Links against runtime_crc64.c with mocked bbcpu hooks, checking:
 *   - live eboot.elf FNV-1a, BB_NATIVE_CRC64=0 opt-out, and 46 single-byte flip rejections
 *     (when BB_EBOOT_ELF is set or present via relative path); zeroed-image rejection w/o ELF
 *   - exact Slice-by-8 equivalence vs byte-by-byte reference (lengths 0..4096, alignments 0..7,
 *     random seeds, rolling multi-chunk updates, overlapping crc_ptr/data, direct ABI & _rc ABI)
 *   - generic linearity across two distinct polynomials (ECMA-182 and ISO) */
#include "cpu/bbcpu.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef uint64_t (*Crc64Fn)(uint64_t *crc_ptr, const uint8_t *data, size_t len);

/* Exported by runtime_crc64.c under BB_CRC64_NATIVE_TEST_EXPORTS. */
void runtime_crc64_load(uint64_t image_base);
void runtime_crc64_set_test_table(const uint64_t table[256]);
void runtime_crc64_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                  uint64_t *out_offset, size_t *out_size);
const uint64_t *runtime_crc64_get_test_table(int slice);

struct BbCpu {
    BbGuestRegs regs;
};

static struct {
    int count;
    uint64_t address;
    const void *native_fn;
    BbNativeRc rc_fn;
    uint64_t excl_addr;
    size_t excl_size;
    int note_calls;
} g_mock;

static void mock_reset(void) {
    memset(&g_mock, 0, sizeof(g_mock));
}

void bbcpu_set_native(uint64_t address, const void *fn) {
    g_mock.count++;
    g_mock.address = address;
    g_mock.native_fn = fn;
}

void bbcpu_set_native_rc(uint64_t address, BbNativeRc fn) {
    assert(g_mock.address == address);
    g_mock.rc_fn = fn;
}

void bbcpu_recomp_exclude(uint64_t address, size_t size) {
    g_mock.excl_addr = address;
    g_mock.excl_size = size;
}

void bbcpu_note_native_call(void) {
    g_mock.note_calls++;
}
void bbcpu_note_native_call_cpu(BbCpu *cpu) {
    (void)cpu;
    g_mock.note_calls++;
}

enum {
    OFF_CRC64 = 0xe48060u,
    SZ_CRC64 = 0x2eu,
    OFF_TABLE = 0x5121f40u,
    SZ_TABLE = 256u * sizeof(uint64_t),
    IMG_SIZE = OFF_TABLE + SZ_TABLE + 0x1000u,
};

static const uint64_t POLY_ECMA182 = 0xc96c5795d7870f42ull;
static const uint64_t POLY_ISO = 0xd800000000000000ull;

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545f4914f6cdd1dull;
}

static void build_ref_table(uint64_t poly, uint64_t table[256]) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint64_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? ((c >> 1) ^ poly) : (c >> 1);
        }
        table[i] = c;
    }
}

static uint64_t ref_crc64_update(const uint64_t table[256], uint64_t *crc_ptr,
                                 const uint8_t *data, size_t len) {
    if (!len) return *crc_ptr;
    uint64_t crc = *crc_ptr;
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ table[(crc ^ data[i]) & 0xffu];
    }
    *crc_ptr = crc;
    return crc;
}

static uint64_t call_rc(BbNativeRc rc_fn, uint64_t *crc_ptr, const uint8_t *data, size_t len) {
    uint64_t stack[4] = {0xdeadbeef12345678ull, 0, 0, 0};
    struct BbCpu cpu;
    memset(&cpu, 0, sizeof(cpu));
    cpu.regs.r[4] = (uint64_t)(uintptr_t)&stack[0];
    cpu.regs.r[7] = (uint64_t)(uintptr_t)crc_ptr;
    cpu.regs.r[6] = (uint64_t)(uintptr_t)data;
    cpu.regs.r[2] = (uint64_t)len;
    const int before = g_mock.note_calls;
    rc_fn(&cpu);
    assert(g_mock.note_calls == before + 1);
    assert(cpu.regs.rip == 0xdeadbeef12345678ull);
    assert(cpu.regs.r[4] == (uint64_t)(uintptr_t)&stack[1]);
    return cpu.regs.r[0];
}

static int read_elf_range(FILE *f, uint64_t vaddr, uint8_t *dst, size_t size) {
    uint8_t eh[64];
    if (fseek(f, 0, SEEK_SET) != 0 || fread(eh, 1, sizeof(eh), f) != sizeof(eh)) return 0;
    uint64_t phoff = 0;
    uint16_t phentsize = 0, phnum = 0;
    memcpy(&phoff, &eh[32], 8);
    memcpy(&phentsize, &eh[54], 2);
    memcpy(&phnum, &eh[56], 2);
    if (phentsize < 56) return 0;
    for (uint16_t i = 0; i < phnum; ++i) {
        uint8_t ph[64];
        if (phentsize > sizeof(ph)) return 0;
        if (fseek(f, (long)(phoff + (uint64_t)i * phentsize), SEEK_SET) != 0 ||
            fread(ph, 1, phentsize, f) != phentsize) {
            return 0;
        }
        uint32_t p_type = 0;
        uint64_t p_offset = 0, p_vaddr = 0, p_filesz = 0;
        memcpy(&p_type, &ph[0], 4);
        memcpy(&p_offset, &ph[8], 8);
        memcpy(&p_vaddr, &ph[16], 8);
        memcpy(&p_filesz, &ph[32], 8);
        if (p_type == 1 && vaddr >= p_vaddr && (vaddr - p_vaddr) + size <= p_filesz) {
            const uint64_t file_off = p_offset + (vaddr - p_vaddr);
            return fseek(f, (long)file_off, SEEK_SET) == 0 && fread(dst, 1, size, f) == size;
        }
    }
    return 0;
}

static void verify_table_derivation(const uint64_t ref_t0[256]) {
    assert(memcmp(runtime_crc64_get_test_table(0), ref_t0, 256u * sizeof(uint64_t)) == 0);
    uint64_t expected[256];
    memcpy(expected, ref_t0, sizeof(expected));
    for (int k = 1; k < 8; ++k) {
        for (int i = 0; i < 256; ++i) {
            const uint64_t prev = expected[i];
            expected[i] = (prev >> 8) ^ ref_t0[prev & 0xffu];
        }
        assert(memcmp(runtime_crc64_get_test_table(k), expected, sizeof(expected)) == 0);
    }
}

static int run_differential_suite(const char *label, const uint64_t ref_t0[256],
                                  Crc64Fn abi_fn, BbNativeRc rc_fn) {
    int checks = 0;
    runtime_crc64_set_test_table(ref_t0);
    verify_table_derivation(ref_t0);

    /* len == 0 with NULL and non-NULL data */
    {
        uint64_t crc_a = 0x123456789abcdef0ull, crc_b = crc_a, crc_c = crc_a;
        assert(abi_fn(&crc_b, NULL, 0) == crc_a && crc_b == crc_a);
        assert(call_rc(rc_fn, &crc_c, NULL, 0) == crc_a && crc_c == crc_a);
        checks += 2;
    }

    /* Known ECMA-182/XZ check value for "123456789" */
    if (ref_t0[128] == POLY_ECMA182) {
        const uint8_t msg[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
        uint64_t crc = ~0ull;
        const uint64_t got = ~abi_fn(&crc, msg, sizeof(msg));
        assert(got == 0x995dc9bbdf1939faull);
        checks++;
    }

    /* Allocate 8-byte-aligned backing with extra room for alignments 0..7. */
    uint8_t *buf = (uint8_t *)malloc(4096 + 16);
    assert(buf != NULL);
    uint64_t rng = 0xc0ffee123456789bull ^ ref_t0[128];
    for (size_t i = 0; i < 4096 + 16; ++i) {
        buf[i] = (uint8_t)(xorshift64(&rng) & 0xffu);
    }

    const uint64_t seeds[4] = {0ull, ~0ull, 0x0123456789abcdefull, 0xdeadbeefcafebabeull};

    /* Exhaustive lengths 0..4096 at alignment 0 (direct ABI + _rc ABI on key lengths). */
    for (size_t len = 0; len <= 4096; ++len) {
        const uint64_t init = seeds[len & 3u];
        uint64_t ref_c = init, abi_c = init;
        const uint64_t ref_ret = ref_crc64_update(ref_t0, &ref_c, buf, len);
        const uint64_t abi_ret = abi_fn(&abi_c, buf, len);
        assert(abi_ret == ref_ret && abi_c == ref_c);
        checks++;
        if (len <= 64 || (len & 63u) == 0 || (len & 63u) == 1 || (len & 63u) == 7 || len == 4096) {
            uint64_t rc_c = init;
            const uint64_t rc_ret = call_rc(rc_fn, &rc_c, buf, len);
            assert(rc_ret == ref_ret && rc_c == ref_c);
            checks++;
        }
    }

    /* All alignments 0..7 for lengths 0..128 plus larger boundary lengths. */
    const size_t extra_lens[] = {129, 255, 256, 257, 511, 512, 513, 1024, 2047, 4096};
    for (size_t align = 0; align < 8; ++align) {
        const uint8_t *p = buf + align;
        for (size_t len = 0; len <= 128; ++len) {
            const uint64_t init = xorshift64(&rng);
            uint64_t ref_c = init, abi_c = init, rc_c = init;
            const uint64_t ref_ret = ref_crc64_update(ref_t0, &ref_c, p, len);
            assert(abi_fn(&abi_c, p, len) == ref_ret && abi_c == ref_c);
            assert(call_rc(rc_fn, &rc_c, p, len) == ref_ret && rc_c == ref_c);
            checks += 2;
        }
        for (size_t k = 0; k < sizeof(extra_lens) / sizeof(extra_lens[0]); ++k) {
            const size_t len = extra_lens[k];
            const uint64_t init = xorshift64(&rng);
            uint64_t ref_c = init, abi_c = init, rc_c = init;
            const uint64_t ref_ret = ref_crc64_update(ref_t0, &ref_c, p, len);
            assert(abi_fn(&abi_c, p, len) == ref_ret && abi_c == ref_c);
            assert(call_rc(rc_fn, &rc_c, p, len) == ref_ret && rc_c == ref_c);
            checks += 2;
        }
    }

    /* Rolling multi-chunk updates (200 random sequences with varied chunk sizes). */
    const size_t chunk_choices[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 63, 64, 255, 1000};
    for (int trial = 0; trial < 200; ++trial) {
        const size_t total = (size_t)(xorshift64(&rng) % 4097u);
        const size_t align = (size_t)(xorshift64(&rng) & 7u);
        const uint8_t *p = buf + align;
        const uint64_t init = xorshift64(&rng);
        uint64_t ref_c = init, abi_c = init, rc_c = init;
        const uint64_t ref_ret = ref_crc64_update(ref_t0, &ref_c, p, total);
        size_t off = 0;
        while (off < total) {
            size_t step = chunk_choices[xorshift64(&rng) % (sizeof(chunk_choices) / sizeof(chunk_choices[0]))];
            if (step > total - off) step = total - off;
            abi_fn(&abi_c, p + off, step);
            call_rc(rc_fn, &rc_c, p + off, step);
            off += step;
        }
        assert(abi_c == ref_ret && abi_c == ref_c);
        assert(rc_c == ref_ret && rc_c == ref_c);
        checks += 2;
    }

    /* Overlap test: crc_ptr pointing inside data buffer. */
    {
        uint8_t overlap_a[64], overlap_b[64];
        for (size_t i = 0; i < sizeof(overlap_a); ++i) {
            overlap_a[i] = overlap_b[i] = (uint8_t)(xorshift64(&rng) & 0xffu);
        }
        uint64_t *pa = (uint64_t *)(void *)(overlap_a + 16);
        uint64_t *pb = (uint64_t *)(void *)(overlap_b + 16);
        const uint64_t ra = ref_crc64_update(ref_t0, pa, overlap_a, sizeof(overlap_a));
        const uint64_t rb = abi_fn(pb, overlap_b, sizeof(overlap_b));
        assert(ra == rb && memcmp(overlap_a, overlap_b, sizeof(overlap_a)) == 0);
        checks++;
    }

    free(buf);
    printf("PASS %s (%d differential checks)\n", label, checks);
    return checks;
}

static void test_optout_and_hash_reject_synthetic(void) {
    uint8_t *img = (uint8_t *)mmap(NULL, IMG_SIZE, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    assert(img != MAP_FAILED);
    const uint64_t base = (uint64_t)(uintptr_t)img;

    mock_reset();
    setenv("BB_NATIVE_CRC64", "0", 1);
    runtime_crc64_load(base);
    assert(g_mock.count == 0);

    unsetenv("BB_NATIVE_CRC64");
    runtime_crc64_load(base);
    assert(g_mock.count == 0); /* zeroed code fails FNV-1a */

    munmap(img, IMG_SIZE);
    puts("PASS synthetic opt-out and zeroed-hash rejection");
}

static int test_live_eboot(Crc64Fn abi_fn, BbNativeRc rc_fn, uint64_t out_live_table[256]) {
    const char *candidates[3];
    int ncand = 0;
    const char *env = getenv("BB_EBOOT_ELF");
    if (env && *env) candidates[ncand++] = env;
    candidates[ncand++] = "bloodborne-ios/runtime/recomp/out/eboot.elf";
    candidates[ncand++] = "../bloodborne-ios/runtime/recomp/out/eboot.elf";

    FILE *f = NULL;
    const char *found = NULL;
    for (int i = 0; i < ncand; ++i) {
        f = fopen(candidates[i], "rb");
        if (f) {
            found = candidates[i];
            break;
        }
    }
    if (!f) {
        puts("SKIP live eboot.elf check (BB_EBOOT_ELF not found)");
        return 0;
    }

    uint8_t *img = (uint8_t *)mmap(NULL, IMG_SIZE, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    assert(img != MAP_FAILED);
    const int ok_code = read_elf_range(f, OFF_CRC64, img + OFF_CRC64, SZ_CRC64);
    const int ok_table = read_elf_range(f, OFF_TABLE, img + OFF_TABLE, SZ_TABLE);
    fclose(f);
    assert(ok_code && ok_table);

    const uint64_t base = (uint64_t)(uintptr_t)img;

    /* Opt-out check on valid live image */
    mock_reset();
    setenv("BB_NATIVE_CRC64", "0", 1);
    runtime_crc64_load(base);
    assert(g_mock.count == 0);

    /* Default enabled check on valid live image */
    unsetenv("BB_NATIVE_CRC64");
    runtime_crc64_load(base);
    assert(g_mock.count == 1);
    assert(g_mock.address == base + OFF_CRC64);
    assert(g_mock.native_fn != NULL);
    assert(g_mock.rc_fn != NULL);
    assert(g_mock.excl_addr == base + OFF_CRC64);
    assert(g_mock.excl_size == SZ_CRC64);

    memcpy(out_live_table, img + OFF_TABLE, SZ_TABLE);
    verify_table_derivation(out_live_table);

    /* Adjacent byte flips outside [OFF_CRC64, OFF_CRC64 + SZ_CRC64) still pass */
    mock_reset();
    img[OFF_CRC64 - 1] ^= 0xffu;
    img[OFF_CRC64 + SZ_CRC64] ^= 0xffu;
    runtime_crc64_load(base);
    assert(g_mock.count == 1);
    img[OFF_CRC64 - 1] ^= 0xffu;
    img[OFF_CRC64 + SZ_CRC64] ^= 0xffu;

    /* 1-byte mismatch inside [OFF_CRC64, OFF_CRC64 + SZ_CRC64) is rejected */
    for (size_t off = 0; off < SZ_CRC64; ++off) {
        mock_reset();
        img[OFF_CRC64 + off] ^= 0x01u;
        runtime_crc64_load(base);
        assert(g_mock.count == 0);
        img[OFF_CRC64 + off] ^= 0x01u;
    }

    /* Quick live-table sanity check through both ABIs */
    {
        const uint8_t sample[] = "bloodborne-crc64-slice-by-8-live-check";
        uint64_t r = 0x13579bdf2468ace0ull, a = r, b = r;
        const uint64_t er = ref_crc64_update(out_live_table, &r, sample, sizeof(sample) - 1);
        assert(abi_fn(&a, sample, sizeof(sample) - 1) == er && a == r);
        assert(call_rc(rc_fn, &b, sample, sizeof(sample) - 1) == er && b == r);
    }

    munmap(img, IMG_SIZE);
    printf("PASS live eboot.elf FNV-1a + 1-byte flip rejection (%s)\n", found);
    return 1;
}

int main(void) {
    const void *native_ptr = NULL;
    BbNativeRc rc_fn = NULL;
    uint64_t offset = 0;
    size_t size = 0;
    runtime_crc64_get_test_hooks(&native_ptr, &rc_fn, &offset, &size);
    assert(native_ptr != NULL && rc_fn != NULL);
    assert(offset == OFF_CRC64 && size == SZ_CRC64);
    const Crc64Fn abi_fn = (Crc64Fn)native_ptr;

    test_optout_and_hash_reject_synthetic();

    uint64_t ecma_table[256];
    uint64_t iso_table[256];
    build_ref_table(POLY_ECMA182, ecma_table);
    build_ref_table(POLY_ISO, iso_table);

    int total_checks = 0;
    total_checks += run_differential_suite("crc64-slice-by-8 ECMA-182", ecma_table, abi_fn, rc_fn);
    total_checks += run_differential_suite("crc64-slice-by-8 ISO", iso_table, abi_fn, rc_fn);

    uint64_t live_table[256];
    if (test_live_eboot(abi_fn, rc_fn, live_table)) {
        assert(memcmp(live_table, ecma_table, sizeof(live_table)) == 0);
        puts("PASS live eboot.elf table == ECMA-182 reflected table");
    }

    printf("ALL PASS (total differential checks: %d)\n", total_checks);
    return 0;
}
