/* Guard-page and correctness tests for the host libc routines in src/runtime_libc.c.
 * Places 1..8-wchar strings immediately before a PROT_NONE guard page and calls wcsncmp,
 * wmemchr, and wmemcmp with n = 64 so any over-read faults immediately; also tests strncpy,
 * memchr, and ASCII-only strcasecmp. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define BB_TEST_LIBC_WIDE 1
#include "../src/runtime_libc.c"

uintptr_t runtime_lookup(const RuntimeExport *table, size_t count, const char *name) {
    (void)table;
    (void)count;
    (void)name;
    return 0;
}

static void fill_w(wchar16 *dst, const char *ascii, size_t len) {
    for (size_t i = 0; i < len; ++i) dst[i] = (wchar16)(unsigned char)ascii[i];
    dst[len] = 0;
}

int main(void) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    uint8_t *buf = mmap(NULL, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(buf != MAP_FAILED);
    assert(mprotect(buf + page, page, PROT_NONE) == 0);
    uint8_t *guard = buf + page;

    uint8_t *other_buf = mmap(NULL, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(other_buf != MAP_FAILED);
    assert(mprotect(other_buf + page, page, PROT_NONE) == 0);
    uint8_t *other_guard = other_buf + page;

    /* 1. Strings of length 0..15 ending exactly at the guard page (with NUL at the last wchar). */
    const char *sample = "abcdefghijklmno";
    for (size_t len = 0; len <= 15; ++len) {
        wchar16 *a = (wchar16 *)(guard - (len + 1) * sizeof(wchar16));
        wchar16 *b = (wchar16 *)(other_guard - (len + 1) * sizeof(wchar16));
        fill_w(a, sample, len);
        fill_w(b, sample, len);

        assert(libc_wcsncmp(a, b, 64) == 0);
        assert(libc_wcsncmp(a, b, len) == 0);
        assert(libc_wcsncmp(a, b, len + 1) == 0);

        /* Search for NUL (must stop at the NUL inside the mapped page). */
        assert(libc_wmemchr(a, 0, 64) == a + len);
        if (len > 0) {
            assert(libc_wmemchr(a, (uint32_t)sample[0], 64) == a);
            assert(libc_wmemchr(a, (uint32_t)sample[len - 1], 64) == a + len - 1);
            /* Mismatch right before the guard page. */
            b[len - 1] = (wchar16)(a[len - 1] + 1);
            assert(libc_wcsncmp(a, b, 64) < 0);
            assert(libc_wcsncmp(b, a, 64) > 0);
            assert(libc_wmemcmp(a, b, len + 1) < 0);
            assert(libc_wmemcmp(b, a, len + 1) > 0);
            b[len - 1] = a[len - 1];
        }
        assert(libc_wmemcmp(a, b, len + 1) == 0);
        /* Also test asymmetric alignment: only `a` near the guard, `b` page-safe. */
        wchar16 safe_b[64];
        fill_w(safe_b, sample, len);
        assert(libc_wcsncmp(a, safe_b, 64) == 0);
        assert(libc_wcsncmp(safe_b, a, 64) == 0);
        assert(libc_wmemcmp(a, safe_b, len + 1) == 0);
        assert(libc_wmemcmp(safe_b, a, len + 1) == 0);
    }

    /* 2. General multi-chunk correctness and mismatch detection. */
    wchar16 long_a[64], long_b[64];
    for (int i = 0; i < 63; ++i) {
        long_a[i] = (wchar16)('A' + (i % 26));
        long_b[i] = long_a[i];
    }
    long_a[63] = 0;
    long_b[63] = 0;
    assert(libc_wcsncmp(long_a, long_b, 64) == 0);
    assert(libc_wmemcmp(long_a, long_b, 64) == 0);
    assert(libc_wmemchr(long_a, 'Z', 64) == long_a + 25);
    assert(libc_wmemchr(long_a, '#', 64) == NULL);

    long_b[37] = (wchar16)(long_a[37] - 1);
    assert(libc_wcsncmp(long_a, long_b, 64) > 0);
    assert(libc_wmemcmp(long_a, long_b, 64) > 0);

    /* 3. Narrow string/memory helpers: strncpy, memchr, ASCII-only strcasecmp. */
    char dst[16];
    memset(dst, 'X', sizeof(dst));
    assert(libc_strncpy(dst, "abc", 0) == dst && dst[0] == 'X');
    assert(libc_strncpy(dst, "abc", 6) == dst);
    assert(memcmp(dst, "abc\0\0\0X", 7) == 0);
    memset(dst, 'X', sizeof(dst));
    assert(libc_strncpy(dst, "abcdef", 3) == dst);
    assert(memcmp(dst, "abcX", 4) == 0);

    const unsigned char bytes[] = {0x00, 0x41, 0x80, 0xff, 0x41, 0x7f};
    assert(libc_memchr(bytes, 0x80, 0) == NULL);
    assert(libc_memchr(bytes, 0x41, sizeof(bytes)) == bytes + 1); /* returns first match */
    assert(libc_memchr(bytes, 0x80, sizeof(bytes)) == bytes + 2);
    assert(libc_memchr(bytes, 0xff, sizeof(bytes)) == bytes + 3);
    assert(libc_memchr(bytes, 0x1ff, sizeof(bytes)) == bytes + 3);
    assert(libc_memchr(bytes, 0x42, sizeof(bytes)) == NULL);

    assert(libc_strcasecmp("", "") == 0);
    assert(libc_strcasecmp("AbC_09Z", "aBc_09z") == 0);
    assert(libc_strcasecmp("@", "`") != 0); /* just below 'A' */
    assert(libc_strcasecmp("[", "{") != 0); /* just above 'Z' */
    assert(libc_strcasecmp("ab", "abc") < 0);
    assert(libc_strcasecmp("abc", "ab") > 0);
    assert(libc_strcasecmp("\x80", "\x7f") > 0);
    assert(libc_strcasecmp("\xc0", "\xe0") != 0); /* ASCII-only: high-bit bytes untouched */

    munmap(buf, page * 2);
    munmap(other_buf, page * 2);
    puts("PASS: host libc wide-string guard-page and narrow helper tests");
    return 0;
}
