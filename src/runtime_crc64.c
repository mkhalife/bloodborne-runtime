/* Native replacement for DL::Crc64::update (0xe48060, 0x2e bytes).
 * The recompiled version loads and stores *crc_ptr and computes x86 flags on every byte.
 * Precomputing Slice-by-8 tables from the game's own table at 0x5121f40 is bit-identical and
 * processes 8 bytes per loop iteration.
 * BB_NATIVE_CRC64=0 leaves the function to the game's code. */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef BB_HAVE_BBCPU
enum {
    CRC64_OFFSET = 0xe48060,
    CRC64_SIZE = 0x2e,
    CRC64_TABLE = 0x5121f40,
};
static const uint64_t CRC64_FNV1A = 0xf8654a53e2513894ull;

_Alignas(64) static uint64_t crc_tables[8][256];

static void crc64_init_tables(const void *src_table) {
    memcpy(crc_tables[0], src_table, sizeof(crc_tables[0]));
    for (int k = 1; k < 8; ++k) {
        for (int i = 0; i < 256; ++i) {
            const uint64_t prev = crc_tables[k - 1][i];
            crc_tables[k][i] = (prev >> 8) ^ crc_tables[0][prev & 0xffu];
        }
    }
}

static inline uint64_t crc64_load_le64(const uint8_t *p) {
    uint64_t v = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    memcpy(&v, p, sizeof(v));
#else
    for (size_t i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8);
#endif
    return v;
}

static ABI uint64_t native_crc64_update(uint64_t *crc_ptr, const uint8_t *data, size_t len) {
    if (!len) return *crc_ptr;
    uint64_t crc = *crc_ptr;
    /* Reflected little-endian Slice-by-8:
     * byte j of c = crc ^ le64(data) passes through (8 - j) remaining shifts -> crc_tables[7 - j]. */
    while (len >= 8) {
        const uint64_t c = crc ^ crc64_load_le64(data);
        crc = crc_tables[7][ c        & 0xffu]
            ^ crc_tables[6][(c >>  8) & 0xffu]
            ^ crc_tables[5][(c >> 16) & 0xffu]
            ^ crc_tables[4][(c >> 24) & 0xffu]
            ^ crc_tables[3][(c >> 32) & 0xffu]
            ^ crc_tables[2][(c >> 40) & 0xffu]
            ^ crc_tables[1][(c >> 48) & 0xffu]
            ^ crc_tables[0][(c >> 56) & 0xffu];
        data += 8;
        len -= 8;
    }
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ crc_tables[0][(crc ^ data[i]) & 0xffu];
    }
    *crc_ptr = crc;
    return crc;
}

static void native_crc64_update_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = native_crc64_update((uint64_t *)(uintptr_t)regs->r[7],
                                     (const uint8_t *)(uintptr_t)regs->r[6], (size_t)regs->r[2]);
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    regs->rip = ret;
}

void runtime_crc64_load(uint64_t image_base) {
    const char *env = getenv("BB_NATIVE_CRC64");
    if (env && *env == '0') return;
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + CRC64_OFFSET);
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < CRC64_SIZE; ++i) {
        hash = (hash ^ code[i]) * 0x100000001b3ull;
    }
    if (hash != CRC64_FNV1A) {
        return;
    }
    crc64_init_tables((const void *)(uintptr_t)(image_base + CRC64_TABLE));
    bbcpu_set_native(image_base + CRC64_OFFSET, (const void *)native_crc64_update);
    bbcpu_set_native_rc(image_base + CRC64_OFFSET, native_crc64_update_rc);
    bbcpu_recomp_exclude(image_base + CRC64_OFFSET, CRC64_SIZE);
    printf("CRC64: native DL::Crc64::update enabled (slice-by-8)\n");
}

#ifdef BB_CRC64_NATIVE_TEST_EXPORTS
void runtime_crc64_set_test_table(const uint64_t table[256]) {
    crc64_init_tables(table);
}

void runtime_crc64_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                  uint64_t *out_offset, size_t *out_size) {
    if (out_native) *out_native = (const void *)native_crc64_update;
    if (out_rc) *out_rc = native_crc64_update_rc;
    if (out_offset) *out_offset = CRC64_OFFSET;
    if (out_size) *out_size = CRC64_SIZE;
}

const uint64_t *runtime_crc64_get_test_table(int slice) {
    return (slice >= 0 && slice < 8) ? crc_tables[slice] : NULL;
}
#endif
#else
void runtime_crc64_load(uint64_t image_base) { (void)image_base; }
#endif
