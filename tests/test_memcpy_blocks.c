/* Unit tests for native block memcpy replacement (src/runtime_memcpy.c).
 * Verifies zero-length, non-overlapping, and overlapping copies, prepare/note write-hook call
 * ordering, FNV-1a hash matching vs mismatch rejection, and BB_NATIVE_MEMCPY_BLOCKS=0. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BB_HAVE_BBCPU 1
#include "../src/runtime_memcpy.c"

static int stub_bbcpu_on = 1;
static int events[8];
static int event_count;
static uintptr_t last_prepare_addr, last_note_addr;
static uint64_t last_prepare_size, last_note_size;

struct RegEntry {
    uint64_t guest;
    const void *host;
    BbNativeRc rc;
    size_t excluded;
};
static struct RegEntry registered[4];
static int reg_count;
static int excl_count;
static int note_native_calls;

static uint8_t *load_eboot_image_prefix(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t ehdr[64];
    if (fread(ehdr, 1, sizeof(ehdr), f) != sizeof(ehdr)) {
        fclose(f);
        return NULL;
    }
    uint64_t e_phoff = 0;
    uint16_t e_phentsize = 0, e_phnum = 0;
    memcpy(&e_phoff, ehdr + 32, sizeof(e_phoff));
    memcpy(&e_phentsize, ehdr + 54, sizeof(e_phentsize));
    memcpy(&e_phnum, ehdr + 56, sizeof(e_phnum));
    const size_t img_size = 0x261b400u;
    uint8_t *img = (uint8_t *)calloc(1, img_size);
    if (!img) {
        fclose(f);
        return NULL;
    }
    for (uint16_t i = 0; i < e_phnum; ++i) {
        uint8_t phdr[56];
        if (fseek(f, (long)(e_phoff + (uint64_t)i * e_phentsize), SEEK_SET) != 0 ||
            fread(phdr, 1, sizeof(phdr), f) != sizeof(phdr)) {
            free(img);
            fclose(f);
            return NULL;
        }
        uint32_t p_type = 0;
        memcpy(&p_type, phdr, sizeof(p_type));
        if (p_type != 1u) continue;
        uint64_t p_offset = 0, p_vaddr = 0, p_filesz = 0;
        memcpy(&p_offset, phdr + 8, sizeof(p_offset));
        memcpy(&p_vaddr, phdr + 16, sizeof(p_vaddr));
        memcpy(&p_filesz, phdr + 32, sizeof(p_filesz));
        if (p_vaddr >= img_size) continue;
        size_t n = (size_t)(p_filesz < (img_size - p_vaddr) ? p_filesz : (img_size - p_vaddr));
        if (fseek(f, (long)p_offset, SEEK_SET) != 0 || fread(img + p_vaddr, 1, n, f) != n) {
            free(img);
            fclose(f);
            return NULL;
        }
    }
    fclose(f);
    *out_size = img_size;
    return img;
}

int bbcpu_enabled(void) { return stub_bbcpu_on; }

void *bb_low_calloc(size_t count, size_t size) {
#undef calloc
    return calloc(count, size);
}

void bb_low_free(void *ptr) {
#undef free
    free(ptr);
}

void bbcpu_set_native(uint64_t guest, const void *host) {
    for (int i = 0; i < reg_count; ++i) {
        if (registered[i].guest == guest) {
            registered[i].host = host;
            return;
        }
    }
    assert(reg_count < 4);
    registered[reg_count].guest = guest;
    registered[reg_count].host = host;
    registered[reg_count].rc = NULL;
    registered[reg_count].excluded = 0;
    ++reg_count;
}

void bbcpu_set_native_rc(uint64_t guest, BbNativeRc fn) {
    for (int i = 0; i < reg_count; ++i) {
        if (registered[i].guest == guest) {
            registered[i].rc = fn;
            return;
        }
    }
    assert(reg_count < 4);
    registered[reg_count].guest = guest;
    registered[reg_count].host = NULL;
    registered[reg_count].rc = fn;
    registered[reg_count].excluded = 0;
    ++reg_count;
}

void bbcpu_note_native_call(void) {
    ++note_native_calls;
}
void bbcpu_note_native_call_cpu(BbCpu *cpu) {
    (void)cpu;
    ++note_native_calls;
}

void bbcpu_recomp_exclude(uint64_t guest, size_t size) {
    for (int i = 0; i < reg_count; ++i) {
        if (registered[i].guest == guest) {
            registered[i].excluded = size;
            ++excl_count;
            return;
        }
    }
    assert(!"excluded unregistered guest address");
}

void runtime_memory_prepare_cpu_write(uintptr_t address, uint64_t size) {
    assert(event_count < 8);
    events[event_count++] = 1;
    last_prepare_addr = address;
    last_prepare_size = size;
}

void runtime_memory_note_cpu_write(uintptr_t address, uint64_t size) {
    assert(event_count < 8);
    events[event_count++] = 2;
    last_note_addr = address;
    last_note_size = size;
}

static void reset_stubs(void) {
    event_count = 0;
    reg_count = 0;
    excl_count = 0;
    last_prepare_addr = last_note_addr = 0;
    last_prepare_size = last_note_size = 0;
    memset(events, 0, sizeof(events));
    memset(registered, 0, sizeof(registered));
}

int main(void) {
    /* 1. Zero-length copy skips both hooks and does not touch dst. */
    uint8_t src[64], dst[64];
    for (size_t i = 0; i < sizeof(src); ++i) src[i] = (uint8_t)(i + 1);
    memset(dst, 0xaa, sizeof(dst));
    reset_stubs();
    native_memcpy_blocks(dst, src, 0);
    assert(event_count == 0);
    assert(dst[0] == 0xaa && dst[63] == 0xaa);

    /* 2. Non-overlapping copy invokes prepare before note with exact address and size. */
    reset_stubs();
    native_memcpy_blocks(dst, src, sizeof(dst));
    assert(memcmp(dst, src, sizeof(dst)) == 0);
    assert(event_count == 2 && events[0] == 1 && events[1] == 2);
    assert(last_prepare_addr == (uintptr_t)dst && last_prepare_size == sizeof(dst));
    assert(last_note_addr == (uintptr_t)dst && last_note_size == sizeof(dst));

    /* 3. Overlapping copy (memmove semantics: dst > src and dst < src). */
    uint8_t overlap[64];
    for (size_t i = 0; i < sizeof(overlap); ++i) overlap[i] = (uint8_t)i;
    uint8_t expected[64];
    memcpy(expected, overlap, sizeof(expected));
    memmove(expected + 8, expected, 40);
    reset_stubs();
    native_memcpy_blocks(overlap + 8, overlap, 40);
    assert(memcmp(overlap, expected, sizeof(overlap)) == 0);
    assert(event_count == 2 && events[0] == 1 && events[1] == 2);
    assert(last_prepare_addr == (uintptr_t)(overlap + 8) && last_prepare_size == 40);
    assert(last_note_addr == (uintptr_t)(overlap + 8) && last_note_size == 40);

    memmove(expected, expected + 8, 40);
    reset_stubs();
    native_memcpy_blocks(overlap, overlap + 8, 40);
    assert(memcmp(overlap, expected, sizeof(overlap)) == 0);
    assert(event_count == 2 && events[0] == 1 && events[1] == 2);

    /* 4. Loader hash verification and mismatch rejection (synthetic buffer, no game code). */
    uint8_t fake_buf[640];
    for (size_t i = 0; i < sizeof(fake_buf); ++i) fake_buf[i] = (uint8_t)(i * 37u + 11u);
    const uint64_t good_hash = fnv1a_64(fake_buf, MEMCPY_NT_SIZE);
    reset_stubs();
    assert(install_one((uint64_t)(uintptr_t)fake_buf, 0, MEMCPY_NT_SIZE, good_hash,
                       (const void *)native_memcpy_blocks, native_memcpy_blocks_rc) == 1);
    assert(reg_count == 1 && excl_count == 1);
    assert(registered[0].guest == (uintptr_t)fake_buf);
    assert(registered[0].host == (const void *)native_memcpy_blocks);
    assert(registered[0].rc == native_memcpy_blocks_rc);
    assert(registered[0].excluded == MEMCPY_NT_SIZE);

    const uint64_t entry_hash = fnv1a_64(fake_buf, MEMCPY_ENTRY_SIZE);
    reset_stubs();
    assert(install_one((uint64_t)(uintptr_t)fake_buf, 0, MEMCPY_ENTRY_SIZE, entry_hash,
                       (const void *)native_memcpy_entry, native_memcpy_entry_rc) == 1);
    assert(reg_count == 1 && excl_count == 1);
    assert(registered[0].guest == (uintptr_t)fake_buf);
    assert(registered[0].host == (const void *)native_memcpy_entry);
    assert(registered[0].rc == native_memcpy_entry_rc);
    assert(registered[0].excluded == MEMCPY_ENTRY_SIZE);

    /* 4b. Direct RcFn wrapper dispatches rdi/rsi/rdx, notes call, and pops return address. */
    uint8_t rc_src[32], rc_dst[32];
    for (size_t i = 0; i < sizeof(rc_src); ++i) rc_src[i] = (uint8_t)(0xa0u + i);
    memset(rc_dst, 0x11, sizeof(rc_dst));
    uint64_t fake_stack[2] = {0xdeadbeef12345678ull, 0};
    BbGuestRegs regs;
    memset(&regs, 0, sizeof(regs));
    regs.r[7] = (uint64_t)(uintptr_t)rc_dst;
    regs.r[6] = (uint64_t)(uintptr_t)rc_src;
    regs.r[2] = sizeof(rc_src);
    regs.r[4] = (uint64_t)(uintptr_t)&fake_stack[0];
    reset_stubs();
    note_native_calls = 0;
    native_memcpy_blocks_rc((BbCpu *)&regs);
    assert(memcmp(rc_dst, rc_src, sizeof(rc_src)) == 0);
    assert(regs.rip == 0xdeadbeef12345678ull);
    assert(regs.r[4] == (uint64_t)(uintptr_t)&fake_stack[1]);
    assert(note_native_calls == 1);
    assert(event_count == 2 && events[0] == 1 && events[1] == 2);

    /* 4c. Entry point 0x261a1b0: sizes 0..2048 B, unaligned, overlapping, watch hooks, rax==dst. */
    static const uint64_t entry_sizes[] = {
        0u, 1u, 2u, 3u, 7u, 15u, 16u, 17u, 31u, 63u, 64u, 65u,
        127u, 255u, 256u, 512u, 513u, 1024u, 1025u, 2048u
    };
    uint8_t big_src[2064], big_dst[2064];
    for (size_t i = 0; i < sizeof(big_src); ++i) big_src[i] = (uint8_t)(i * 131u + 7u);
    for (size_t si = 0; si < sizeof(entry_sizes) / sizeof(entry_sizes[0]); ++si) {
        const uint64_t n = entry_sizes[si];
        const size_t align_off = si & 7u;
        memset(big_dst, 0x55, sizeof(big_dst));
        reset_stubs();
        void *ret_abi = native_memcpy_entry(big_dst + align_off, big_src + (align_off ^ 3u), n);
        assert(ret_abi == big_dst + align_off);
        assert(memcmp(big_dst + align_off, big_src + (align_off ^ 3u), (size_t)n) == 0);
        if (n == 0) {
            assert(event_count == 0);
        } else {
            assert(event_count == 2 && events[0] == 1 && events[1] == 2);
            assert(last_prepare_addr == (uintptr_t)(big_dst + align_off) && last_prepare_size == n);
            assert(last_note_addr == (uintptr_t)(big_dst + align_off) && last_note_size == n);
        }

        memset(big_dst, 0x33, sizeof(big_dst));
        memset(&regs, 0, sizeof(regs));
        fake_stack[0] = 0xcafebabe87654321ull;
        regs.r[0] = 0x1111111111111111ull;
        regs.r[7] = (uint64_t)(uintptr_t)(big_dst + align_off);
        regs.r[6] = (uint64_t)(uintptr_t)(big_src + (align_off ^ 5u));
        regs.r[2] = n;
        regs.r[4] = (uint64_t)(uintptr_t)&fake_stack[0];
        reset_stubs();
        note_native_calls = 0;
        native_memcpy_entry_rc((BbCpu *)&regs);
        assert(regs.r[0] == (uint64_t)(uintptr_t)(big_dst + align_off));
        assert(regs.rip == 0xcafebabe87654321ull);
        assert(regs.r[4] == (uint64_t)(uintptr_t)&fake_stack[1]);
        assert(note_native_calls == 1);
        assert(memcmp(big_dst + align_off, big_src + (align_off ^ 5u), (size_t)n) == 0);
        if (n == 0) {
            assert(event_count == 0);
        } else {
            assert(event_count == 2 && events[0] == 1 && events[1] == 2);
            assert(last_prepare_addr == (uintptr_t)(big_dst + align_off) && last_prepare_size == n);
            assert(last_note_addr == (uintptr_t)(big_dst + align_off) && last_note_size == n);
        }
    }

    /* 4d. Entry point 0x261a1b0 overlapping copies (forward and backward). */
    uint8_t ov_entry[2064], ov_ref[2064];
    for (size_t i = 0; i < sizeof(ov_entry); ++i) ov_entry[i] = (uint8_t)(i * 29u + 3u);
    memcpy(ov_ref, ov_entry, sizeof(ov_ref));
    memmove(ov_ref + 13, ov_ref, 1025);
    reset_stubs();
    assert(native_memcpy_entry(ov_entry + 13, ov_entry, 1025) == ov_entry + 13);
    assert(memcmp(ov_entry, ov_ref, sizeof(ov_entry)) == 0);
    assert(event_count == 2 && events[0] == 1 && events[1] == 2);

    memmove(ov_ref, ov_ref + 13, 1025);
    reset_stubs();
    assert(native_memcpy_entry(ov_entry, ov_entry + 13, 1025) == ov_entry);
    assert(memcmp(ov_entry, ov_ref, sizeof(ov_entry)) == 0);
    assert(event_count == 2 && events[0] == 1 && events[1] == 2);

    reset_stubs();
    fake_buf[0] ^= 1u;
    assert(install_one((uint64_t)(uintptr_t)fake_buf, 0, MEMCPY_NT_SIZE, good_hash,
                       (const void *)native_memcpy_blocks, native_memcpy_blocks_rc) == 0);
    assert(reg_count == 0 && excl_count == 0);
    assert(install_one((uint64_t)(uintptr_t)fake_buf, 0, MEMCPY_ENTRY_SIZE, entry_hash,
                       (const void *)native_memcpy_entry, native_memcpy_entry_rc) == 0);
    assert(reg_count == 0 && excl_count == 0);

    /* 5. Kill switch and bbcpu disabled gate installation safely (without touching image_base). */
    unsetenv("BB_NATIVE_MEMCPY_BLOCKS");
    stub_bbcpu_on = 0;
    assert(memcpy_blocks_enabled() == 0);
    stub_bbcpu_on = 1;
    assert(memcpy_blocks_enabled() == 1);
    assert(setenv("BB_NATIVE_MEMCPY_BLOCKS", "1", 1) == 0);
    assert(memcpy_blocks_enabled() == 1);
    assert(setenv("BB_NATIVE_MEMCPY_BLOCKS", "0", 1) == 0);
    assert(memcpy_blocks_enabled() == 0);
    unsetenv("BB_NATIVE_MEMCPY_BLOCKS");

    /* 6. Real eboot.elf hash verification when BB_EBOOT_ELF is set. */
    const char *eboot_path = getenv("BB_EBOOT_ELF");
    size_t img_size = 0;
    uint8_t *img = (eboot_path && *eboot_path) ? load_eboot_image_prefix(eboot_path, &img_size) : NULL;
    if (img) {
        const uint64_t base = (uint64_t)(uintptr_t)img;
        reset_stubs();
        runtime_memcpy_blocks_load(base);
        assert(reg_count == 3 && excl_count == 3);
        int saw_entry = 0, saw_nt = 0, saw_t = 0;
        for (int i = 0; i < reg_count; ++i) {
            if (registered[i].guest == base + MEMCPY_ENTRY_OFFSET) {
                assert(registered[i].host == (const void *)native_memcpy_entry);
                assert(registered[i].rc == native_memcpy_entry_rc);
                assert(registered[i].excluded == MEMCPY_ENTRY_SIZE);
                saw_entry = 1;
            } else if (registered[i].guest == base + MEMCPY_NT_OFFSET) {
                assert(registered[i].host == (const void *)native_memcpy_blocks);
                assert(registered[i].rc == native_memcpy_blocks_rc);
                assert(registered[i].excluded == MEMCPY_NT_SIZE);
                saw_nt = 1;
            } else if (registered[i].guest == base + MEMCPY_T_OFFSET) {
                assert(registered[i].host == (const void *)native_memcpy_blocks);
                assert(registered[i].rc == native_memcpy_blocks_rc);
                assert(registered[i].excluded == MEMCPY_T_SIZE);
                saw_t = 1;
            }
        }
        assert(saw_entry && saw_nt && saw_t);

        /* Negative test: corrupt 1 byte of each helper and confirm rejection. */
        img[MEMCPY_ENTRY_OFFSET] ^= 0xffu;
        img[MEMCPY_NT_OFFSET] ^= 0xffu;
        img[MEMCPY_T_OFFSET] ^= 0xffu;
        reset_stubs();
        runtime_memcpy_blocks_load(base);
        assert(reg_count == 0 && excl_count == 0);
        free(img);
        printf("memcpy-blocks-test: eboot.elf hash checks passed (3/3)\n");
    } else {
        printf("memcpy-blocks-test: [skip] BB_EBOOT_ELF not set\n");
    }

    printf("memcpy-blocks-test: OK\n");
    return 0;
}
