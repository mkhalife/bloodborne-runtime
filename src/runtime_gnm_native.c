/* Native no-op bypass for Gnm::DrawCommandBuffer::prefetchIntoL2 (0x1073f50, 137 bytes).
 *
 * The guest function only reserves 7 dwords in the draw command buffer and emits a PM4 DMA_DATA
 * L2 prefetch hint packet (ignored by the Metal/Vulkan translation layer). Replacing it with a
 * native no-op avoids guest execution and command-buffer space overhead.
 *
 * BB_NATIVE_PREFETCH_NOP=0 leaves the function to the game's code. */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef BB_HAVE_BBCPU
enum {
    PREFETCH_OFFSET = 0x1073f50,
    PREFETCH_SIZE = 0x89, /* 137 bytes through retq */
};
static const uint64_t PREFETCH_FNV1A = 0x3e576291e92e57a1ull;

static ABI void native_prefetch_into_l2_nop(void *cmdbuf, uint64_t gpu_addr, uint32_t size_bytes) {
    (void)cmdbuf;
    (void)gpu_addr;
    (void)size_bytes;
}

void runtime_gnm_native_load(uint64_t image_base) {
    if (!bbcpu_enabled()) return;
    const char *env = getenv("BB_NATIVE_PREFETCH_NOP");
    if (env && *env == '0') return;
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + PREFETCH_OFFSET);
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < PREFETCH_SIZE; ++i) {
        hash = (hash ^ code[i]) * 0x100000001b3ull;
    }
    if (hash != PREFETCH_FNV1A) {
        printf("GNM native: unexpected prefetchIntoL2 code, left to the game\n");
        return;
    }
    bbcpu_set_native(image_base + PREFETCH_OFFSET, (const void *)native_prefetch_into_l2_nop);
    bbcpu_recomp_exclude(image_base + PREFETCH_OFFSET, PREFETCH_SIZE);
    printf("GNM native: prefetchIntoL2 no-op enabled\n");
}
#else
void runtime_gnm_native_load(uint64_t image_base) { (void)image_base; }
#endif
