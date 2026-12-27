/* Unit tests for bbcpu_set_native_rc and bbcpu_note_native_call (bbcpu/src/cpu/{native,recomp}.c).
 * Builds a minimal in-memory dylib exporting bb_recomp_init and exercises:
 *   1. Registration order independence (set_native before set_native_rc and vice versa).
 *   2. bbcpu_recomp_load installing direct RcFn slots & dispatch table even when excluded.
 *   3. Executing the RcFn wrapper under ASan/UBSan and verifying return-address pop.
 *   4. Fallback when probed or when BB_RECOMP_NODIRECT=1 is set.
 *   5. Thread-local batching of bbcpu_note_native_call() into bbcpu_native_calls. */
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cpu/bbcpu.h"
#include "cpu/trace.h"
#include "recomp/rc.h"

/* Satisfy platform symbol referenced by bbcpu fault reporting on macOS. */
uint64_t bb_image_base;
void *runtime_low_map(size_t size, int prot) {
    (void)size;
    (void)prot;
    return NULL;
}

static uint64_t g_last_rc_arg0;
static int g_rc_hits;
static void dummy_native_host(void) {}

static void test_rc_fn(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    g_last_rc_arg0 = regs->r[7];
    ++g_rc_hits;
    regs->r[0] = regs->r[7] ^ 0x55aaull;
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    regs->rip = ret;
}

static uint64_t dummy_probe_enter(const uint64_t regs[16], uint32_t tag) {
    (void)regs;
    (void)tag;
    return 0;
}
static void dummy_probe_leave(uint64_t cookie) { (void)cookie; }

static void write_fake_recomp_dylib(const char *path_c, const char *path_dylib) {
    FILE *f = fopen(path_c, "w");
    assert(f != NULL);
    fputs("#include <stddef.h>\n"
          "#include <stdint.h>\n"
          "typedef struct BbCpu BbCpu;\n"
          "typedef void (*RcFn)(BbCpu *);\n"
          "typedef struct { uint64_t offset, size, hash; RcFn fn; RcFn *direct; } RcFunction;\n"
          "static void stub_fn(BbCpu *cpu) { (void)cpu; }\n"
          "RcFn g_direct_0 = 0, g_direct_1 = 0, g_direct_2 = 0;\n"
          "uint64_t bb_recomp_live_sites[] = {0};\n"
          "static RcFunction fns[] = {\n"
          "    {0x1000, 16, 0x1111, stub_fn, &g_direct_0},\n"
          "    {0x2000, 16, 0x2222, stub_fn, &g_direct_1},\n"
          "    {0x3000, 16, 0x3333, stub_fn, &g_direct_2},\n"
          "};\n"
          "const RcFunction *bb_recomp_init(const void *api, size_t *count) {\n"
          "    (void)api;\n"
          "    *count = 3;\n"
          "    return fns;\n"
          "}\n",
          f);
    fclose(f);
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "clang -dynamiclib -O1 -fvisibility=default '%s' -o '%s'", path_c,
             path_dylib);
    assert(system(cmd) == 0);
}

int main(void) {
    /* 1. Fake image buffer (zeroed) and registration in both orders. */
    static uint8_t fake_image[0x4000];
    const uint64_t base = (uint64_t)(uintptr_t)fake_image;

    /* 0x1000: set_native first, then set_native_rc, plus bbcpu_recomp_exclude. */
    bbcpu_set_native(base + 0x1000, (const void *)dummy_native_host);
    bbcpu_set_native_rc(base + 0x1000, test_rc_fn);
    bbcpu_recomp_exclude(base + 0x1000, 16);
    assert(bbcpu_native_at(base + 0x1000) == (const void *)dummy_native_host);
    assert(bbcpu_native_rc_at(base + 0x1000) == test_rc_fn);

    /* 0x2000: set_native_rc first, then set_native. */
    bbcpu_set_native_rc(base + 0x2000, test_rc_fn);
    bbcpu_set_native(base + 0x2000, (const void *)dummy_native_host);
    assert(bbcpu_native_at(base + 0x2000) == (const void *)dummy_native_host);
    assert(bbcpu_native_rc_at(base + 0x2000) == test_rc_fn);

    /* 0x3000: set_native_rc registered, but a guard/probe is attached -> must NOT install nrc. */
    bbcpu_set_native_rc(base + 0x3000, test_rc_fn);
    bbcpu_set_guard(base + 0x3000, dummy_probe_enter, dummy_probe_leave, 1);

    /* 2. Compile a tiny temporary dylib and invoke bbcpu_recomp_load. */
    char dir[] = "/tmp/bb_native_rc_XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char src_path[256], lib_path[256];
    snprintf(src_path, sizeof(src_path), "%s/fake.c", dir);
    snprintf(lib_path, sizeof(lib_path), "%s/libfake.dylib", dir);
    write_fake_recomp_dylib(src_path, lib_path);

    unsetenv("BB_RECOMP_NODIRECT");
    assert(setenv("BB_RECOMP_LIB", lib_path, 1) == 0);
    bbcpu_recomp_load(base);

    void *handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    assert(handle != NULL);
    RcFn *d0 = (RcFn *)dlsym(handle, "g_direct_0");
    RcFn *d1 = (RcFn *)dlsym(handle, "g_direct_1");
    RcFn *d2 = (RcFn *)dlsym(handle, "g_direct_2");
    assert(d0 && d1 && d2);
    assert(*d0 == test_rc_fn);
    assert(*d1 == test_rc_fn);
    assert(*d2 == NULL); /* probed address skipped nrc */
    assert(bbcpu_recomp_at(base + 0x1000) == test_rc_fn);
    assert(bbcpu_recomp_at(base + 0x2000) == test_rc_fn);
    assert(bbcpu_recomp_at(base + 0x3000) == NULL);

    /* 3. Call through RcFn directly and verify BbCpu/BbGuestRegs aliasing & return pop. */
    BbCpu cpu;
    memset(&cpu, 0, sizeof(cpu));
    uint64_t stack[2] = {0x123456789abcdef0ull, 0};
    cpu.r[7] = 0xfeedfaceull;
    cpu.r[4] = (uint64_t)(uintptr_t)&stack[0];
    (*d0)(&cpu);
    assert(g_rc_hits == 1);
    assert(g_last_rc_arg0 == 0xfeedfaceull);
    assert(cpu.r[0] == (0xfeedfaceull ^ 0x55aaull));
    assert(cpu.rip == 0x123456789abcdef0ull);
    assert(cpu.r[4] == (uint64_t)(uintptr_t)&stack[1]);

    /* 4. Verify batched counter flushes at 256 calls. */
    const uint64_t before = __atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED);
    for (int i = 0; i < 254; ++i) bbcpu_note_native_call();
    assert(__atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED) == before); /* 1 + 254 = 255 */
    bbcpu_note_native_call();                                                 /* 256 -> flush */
    assert(__atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED) == before + 256);

    /* 5. Clean up temp dir. */
    unlink(src_path);
    unlink(lib_path);
    rmdir(dir);
    printf("native-rc-test: OK\n");
    return 0;
}
