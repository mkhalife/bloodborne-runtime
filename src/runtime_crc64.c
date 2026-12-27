/* Native replacement for DL::Crc64::update (0xe48060, 0x2e bytes).
 * The recompiled version loads and stores *crc_ptr and computes x86 flags on every byte.
 * Holding crc in a register against the game's own table at 0x5121f40 is bit-identical and much faster.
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

static const uint64_t *crc_table;

static ABI uint64_t native_crc64_update(uint64_t *crc_ptr, const uint8_t *data, size_t len) {
    if (!len) return *crc_ptr;
    uint64_t crc = *crc_ptr;
    const uint64_t *table = crc_table;
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ table[(crc ^ data[i]) & 0xffu];
    }
    *crc_ptr = crc;
    return crc;
}

static void native_crc64_update_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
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
    crc_table = (const uint64_t *)(uintptr_t)(image_base + CRC64_TABLE);
    bbcpu_set_native(image_base + CRC64_OFFSET, (const void *)native_crc64_update);
    bbcpu_set_native_rc(image_base + CRC64_OFFSET, native_crc64_update_rc);
    bbcpu_recomp_exclude(image_base + CRC64_OFFSET, CRC64_SIZE);
    printf("CRC64: native DL::Crc64::update enabled\n");
}
#else
void runtime_crc64_load(uint64_t image_base) { (void)image_base; }
#endif
