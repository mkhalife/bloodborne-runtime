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
    size_t excluded;
};
static struct RegEntry registered[4];
static int reg_count;
static int excl_count;

int bbcpu_enabled(void) { return stub_bbcpu_on; }

void bbcpu_set_native(uint64_t guest, const void *host) {
    assert(reg_count < 4);
    registered[reg_count].guest = guest;
    registered[reg_count].host = host;
    registered[reg_count].excluded = 0;
    ++reg_count;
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
    uint8_t fake_buf[512];
    for (size_t i = 0; i < sizeof(fake_buf); ++i) fake_buf[i] = (uint8_t)(i * 37u + 11u);
    const uint64_t good_hash = fnv1a_64(fake_buf, MEMCPY_NT_SIZE);
    reset_stubs();
    assert(install_one((uint64_t)(uintptr_t)fake_buf, 0, MEMCPY_NT_SIZE, good_hash) == 1);
    assert(reg_count == 1 && excl_count == 1);
    assert(registered[0].guest == (uintptr_t)fake_buf);
    assert(registered[0].host == (const void *)native_memcpy_blocks);
    assert(registered[0].excluded == MEMCPY_NT_SIZE);

    reset_stubs();
    fake_buf[0] ^= 1u;
    assert(install_one((uint64_t)(uintptr_t)fake_buf, 0, MEMCPY_NT_SIZE, good_hash) == 0);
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

    printf("memcpy-blocks-test: OK\n");
    return 0;
}
