/* Native replacement for the game's statically linked memcpy entry and block copy helpers:
 *   0x261a1b0 (587 bytes): general memcpy entry point (returns dst in rax)
 *   0x261af30 (355 bytes): aligned non-temporal block copy (memcpy#blocks)
 *   0x261b0a0 (368 bytes): aligned temporal block copy
 *
 * All three take (void *dst, const void *src, uint64_t size); 0x261a1b0 also returns dst in rax.
 * Running them as recompiled guest code triggers per-page write faults on write-trapped texture
 * memory during streaming. Lifting traps before memmove and notifying the GPU side after matches
 * the libc wrappers' GPU-coherency ordering (without bbcpu_watch_write diagnostics) and embeds no
 * game code bytes.
 *
 * BB_NATIVE_MEMCPY_BLOCKS=0 leaves all three functions to the game's code. */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef BB_HAVE_BBCPU
enum {
    MEMCPY_ENTRY_OFFSET = 0x261a1b0u,
    MEMCPY_ENTRY_SIZE = 587u,
    MEMCPY_NT_OFFSET = 0x261af30u,
    MEMCPY_NT_SIZE = 355u,
    MEMCPY_T_OFFSET = 0x261b0a0u,
    MEMCPY_T_SIZE = 368u,
};
static const uint64_t MEMCPY_ENTRY_FNV1A = 0x23007d8430a5bd7dull;
static const uint64_t MEMCPY_NT_FNV1A = 0x7c677b292b016687ull;
static const uint64_t MEMCPY_T_FNV1A = 0xaeb8cd4b8c15b5deull;

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

static ABI void native_memcpy_blocks(void *dst, const void *src, uint64_t size) {
    if (!size) return;
    const uintptr_t addr = (uintptr_t)dst;
    const uint64_t safe_size = size <= (UINTPTR_MAX - addr) ? size : (UINTPTR_MAX - addr);
    runtime_memory_prepare_cpu_write(addr, safe_size);
    memmove(dst, src, (size_t)size);
    runtime_memory_note_cpu_write(addr, safe_size);
}

static ABI void *native_memcpy_entry(void *dst, const void *src, uint64_t size) {
    native_memcpy_blocks(dst, src, size);
    return dst;
}

static void native_memcpy_blocks_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    native_memcpy_blocks((void *)(uintptr_t)regs->r[7], (const void *)(uintptr_t)regs->r[6],
                         regs->r[2]);
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    regs->rip = ret;
}

static void native_memcpy_entry_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    void *dst = (void *)(uintptr_t)regs->r[7];
    native_memcpy_blocks(dst, (const void *)(uintptr_t)regs->r[6], regs->r[2]);
    regs->r[0] = (uint64_t)(uintptr_t)dst;
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    regs->rip = ret;
}

static int install_one(uint64_t image_base, uint32_t offset, uint32_t size,
                       uint64_t expected_hash, const void *native_fn, BbNativeRc rc_fn) {
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + offset);
    if (fnv1a_64(code, size) != expected_hash) {
        return 0;
    }
    bbcpu_set_native(image_base + offset, native_fn);
    bbcpu_set_native_rc(image_base + offset, rc_fn);
    bbcpu_recomp_exclude(image_base + offset, size);
    return 1;
}

static int memcpy_blocks_enabled(void) {
    if (!bbcpu_enabled()) return 0;
    const char *env = getenv("BB_NATIVE_MEMCPY_BLOCKS");
    return !(env && *env == '0');
}

void runtime_memcpy_blocks_load(uint64_t image_base) {
    if (!memcpy_blocks_enabled()) return;
    const int entry = install_one(image_base, MEMCPY_ENTRY_OFFSET, MEMCPY_ENTRY_SIZE,
                                  MEMCPY_ENTRY_FNV1A, (const void *)native_memcpy_entry,
                                  native_memcpy_entry_rc);
    const int nt = install_one(image_base, MEMCPY_NT_OFFSET, MEMCPY_NT_SIZE,
                               MEMCPY_NT_FNV1A, (const void *)native_memcpy_blocks,
                               native_memcpy_blocks_rc);
    const int t = install_one(image_base, MEMCPY_T_OFFSET, MEMCPY_T_SIZE,
                              MEMCPY_T_FNV1A, (const void *)native_memcpy_blocks,
                              native_memcpy_blocks_rc);
    if (entry || nt || t) {
        printf("Memcpy blocks: native %d of 3 helpers enabled "
               "(0x261a1b0=%d, 0x261af30=%d, 0x261b0a0=%d)\n",
               entry + nt + t, entry, nt, t);
    } else {
        printf("Memcpy blocks: unexpected code, left to the game\n");
    }
}
#else
void runtime_memcpy_blocks_load(uint64_t image_base) { (void)image_base; }
#endif
