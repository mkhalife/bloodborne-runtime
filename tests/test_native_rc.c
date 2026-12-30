/* Unit tests for bbcpu_set_native_rc, bbcpu_note_native_call[_cpu], 2-way L1 recomp cache,
 * L1-first bbcpu_recomp_try_call, and bbcpu_call_abi_cpu register preservation. */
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
static int g_only_rc_hits;
static int g_collide_a_hits;
static int g_collide_b_hits;
static void dummy_native_host(void) {}

static uint64_t pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static void test_rc_fn(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call();
    g_last_rc_arg0 = regs->r[7];
    ++g_rc_hits;
    regs->r[0] = regs->r[7] ^ 0x55aaull;
    regs->rip = pop_ret_rc(regs);
}

static void only_rc_fn(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    ++g_only_rc_hits;
    regs->r[0] = regs->r[7] + 0x1234ull;
    regs->rip = pop_ret_rc(regs);
}

static void collide_rc_a(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    ++g_collide_a_hits;
    regs->r[0] = 0xaaaa1111ull;
    regs->rip = pop_ret_rc(regs);
}

static void collide_rc_b(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    ++g_collide_b_hits;
    regs->r[0] = 0xbbbb2222ull;
    regs->rip = pop_ret_rc(regs);
}

static void clobber_abi_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    /* Return arg0 + arg1 + arg2 in RAX while clobbering callee-saved GPRs and control state. */
    regs->r[0] = regs->r[7] + regs->r[6] + regs->r[2];
    regs->r[3] = 0xbad00003ull;
    regs->r[5] = 0xbad00005ull;
    regs->r[12] = 0xbad00012ull;
    regs->r[13] = 0xbad00013ull;
    regs->r[14] = 0xbad00014ull;
    regs->r[15] = 0xbad00015ull;
    cpu->flags = 0x8d5ull;
    cpu->fcw = 0x27full;
    cpu->mxcsr = 0x9f80u;
    regs->rip = pop_ret_rc(regs);
}

static uint64_t dummy_probe_enter(const uint64_t regs[16], uint32_t tag) {
    (void)regs;
    (void)tag;
    return 0;
}
static void dummy_probe_leave(uint64_t cookie) { (void)cookie; }

static uint32_t test_set_index(uint64_t address) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    return __builtin_arm_crc32d(0u, address) & 1023u;
#else
    return (uint32_t)(((address >> 4) ^ (address >> 14)) & 1023u);
#endif
}

static void write_fake_recomp_dylib(const char *path_c, const char *path_dylib,
                                    uint64_t off_a, uint64_t off_b) {
    FILE *f = fopen(path_c, "w");
    assert(f != NULL);
    fprintf(f,
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            "typedef struct BbCpu BbCpu;\n"
            "typedef void (*RcFn)(BbCpu *);\n"
            "typedef struct { uint64_t offset, size, hash; RcFn fn; RcFn *direct; } RcFunction;\n"
            "static void stub_fn(BbCpu *cpu) { (void)cpu; }\n"
            "RcFn g_direct_0 = 0, g_direct_1 = 0, g_direct_2 = 0, g_direct_3 = 0, g_direct_4 = 0;\n"
            "uint64_t bb_recomp_live_sites[] = {0};\n"
            "static RcFunction fns[] = {\n"
            "    {0x1000, 16, 0x1111, stub_fn, &g_direct_0},\n"
            "    {0x2000, 16, 0x2222, stub_fn, &g_direct_1},\n"
            "    {0x3000, 16, 0x3333, stub_fn, &g_direct_2},\n"
            "    {%#llxull, 16, 0x4444, stub_fn, &g_direct_3},\n"
            "    {%#llxull, 16, 0x5555, stub_fn, &g_direct_4},\n"
            "};\n"
            "const RcFunction *bb_recomp_init(const void *api, size_t *count) {\n"
            "    (void)api;\n"
            "    *count = 5;\n"
            "    return fns;\n"
            "}\n",
            (unsigned long long)off_a, (unsigned long long)off_b);
    fclose(f);
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "clang -dynamiclib -O1 -fvisibility=default '%s' -o '%s'", path_c,
             path_dylib);
    assert(system(cmd) == 0);
}

int main(void) {
    static uint8_t fake_image[0x20000];
    const uint64_t base = (uint64_t)(uintptr_t)fake_image;
    bbcpu_add_guest_code(base, sizeof(fake_image));

    /* Find two distinct 16-byte-aligned guest offsets that map to the same L1 set. */
    const uint64_t off_a = 0x8000u;
    const uint32_t target_set = test_set_index(base + off_a);
    uint64_t off_b = 0;
    for (uint64_t cand = off_a + 16u; cand < sizeof(fake_image) - 16u; cand += 16u) {
        if (test_set_index(base + cand) == target_set) {
            off_b = cand;
            break;
        }
    }
    assert(off_b != 0 && off_b != off_a);

    /* 0. Exercise bbcpu_recomp_try_call BEFORE bbcpu_recomp_load (bbcpu_recomp_count == 0). */
    BbCpu cpu;
    memset(&cpu, 0, sizeof(cpu));
    _Alignas(16) uint64_t stack[256];
    memset(stack, 0, sizeof(stack));

    bbcpu_set_native_rc(base + 0x4100, only_rc_fn);
    bbcpu_set_native(base + 0x5100, (const void *)dummy_native_host);
    stack[128] = 0xabcdef0123456789ull;
    cpu.r[4] = (uint64_t)(uintptr_t)&stack[128];
    cpu.r[7] = 0x10ull;
    cpu.rip = base + 0x4100;
    assert(bbcpu_recomp_try_call(&cpu, base + 0x4100) == 1);
    assert(g_only_rc_hits == 1);
    assert(cpu.r[0] == 0x1244ull);
    assert(cpu.rip == 0xabcdef0123456789ull);

    stack[128] = 0xabcdef0123456789ull;
    cpu.r[4] = (uint64_t)(uintptr_t)&stack[128];
    cpu.rip = base + 0x5100;
    assert(bbcpu_recomp_try_call(&cpu, base + 0x5100) == 0);

    /* 1. Registration order independence. */
    bbcpu_set_native(base + 0x1000, (const void *)dummy_native_host);
    bbcpu_set_native_rc(base + 0x1000, test_rc_fn);
    bbcpu_recomp_exclude(base + 0x1000, 16);
    assert(bbcpu_native_at(base + 0x1000) == (const void *)dummy_native_host);
    assert(bbcpu_native_rc_at(base + 0x1000) == test_rc_fn);

    bbcpu_set_native_rc(base + 0x2000, test_rc_fn);
    bbcpu_set_native(base + 0x2000, (const void *)dummy_native_host);
    assert(bbcpu_native_at(base + 0x2000) == (const void *)dummy_native_host);
    assert(bbcpu_native_rc_at(base + 0x2000) == test_rc_fn);

    /* 0x3000: probed -> must NOT install nrc or dispatch via bbcpu_recomp_try_call. */
    bbcpu_set_native_rc(base + 0x3000, test_rc_fn);
    bbcpu_set_guard(base + 0x3000, dummy_probe_enter, dummy_probe_leave, 1);

    /* Colliding 2-way set addresses. */
    bbcpu_set_native_rc(base + off_a, collide_rc_a);
    bbcpu_set_native_rc(base + off_b, collide_rc_b);

    /* Non-rc native only, and native_rc outside fake recomp lib. */
    bbcpu_set_native_rc(base + 0x4000, only_rc_fn);
    bbcpu_set_native(base + 0x5000, (const void *)dummy_native_host);

    /* abi_cpu clobber target. */
    bbcpu_set_native_rc(base + 0x6000, clobber_abi_rc);

    /* 2. Compile a tiny temporary dylib and invoke bbcpu_recomp_load. */
    char dir[] = "/tmp/bb_native_rc_XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char src_path[256], lib_path[256];
    snprintf(src_path, sizeof(src_path), "%s/fake.c", dir);
    snprintf(lib_path, sizeof(lib_path), "%s/libfake.dylib", dir);
    write_fake_recomp_dylib(src_path, lib_path, off_a, off_b);

    unsetenv("BB_RECOMP_NODIRECT");
    assert(setenv("BB_RECOMP_LIB", lib_path, 1) == 0);
    bbcpu_recomp_load(base);

    void *handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    assert(handle != NULL);
    RcFn *d0 = (RcFn *)dlsym(handle, "g_direct_0");
    RcFn *d1 = (RcFn *)dlsym(handle, "g_direct_1");
    RcFn *d2 = (RcFn *)dlsym(handle, "g_direct_2");
    RcFn *d3 = (RcFn *)dlsym(handle, "g_direct_3");
    RcFn *d4 = (RcFn *)dlsym(handle, "g_direct_4");
    assert(d0 && d1 && d2 && d3 && d4);
    assert(*d0 == test_rc_fn);
    assert(*d1 == test_rc_fn);
    assert(*d2 == NULL); /* probed address skipped nrc */
    assert(*d3 == collide_rc_a);
    assert(*d4 == collide_rc_b);
    assert(bbcpu_recomp_at(base + 0x1000) == test_rc_fn);
    assert(bbcpu_recomp_at(base + 0x2000) == test_rc_fn);
    assert(bbcpu_recomp_at(base + 0x3000) == NULL);

    /* 3. Call through RcFn directly and verify BbCpu/BbGuestRegs aliasing & return pop. */
    memset(&cpu, 0, sizeof(cpu));
    stack[0] = 0x123456789abcdef0ull;
    stack[1] = 0;
    cpu.r[7] = 0xfeedfaceull;
    cpu.r[4] = (uint64_t)(uintptr_t)&stack[0];
    (*d0)(&cpu);
    assert(g_rc_hits == 1);
    assert(g_last_rc_arg0 == 0xfeedfaceull);
    assert(cpu.r[0] == (0xfeedfaceull ^ 0x55aaull));
    assert(cpu.rip == 0x123456789abcdef0ull);
    assert(cpu.r[4] == (uint64_t)(uintptr_t)&stack[1]);

    /* 4. 2-way conflict residency, 128B alignment, and bbcpu_recomp_cache_invalidate(). */
    assert(bbcpu_recomp_at_cpu(&cpu, base + off_a) == collide_rc_a);
    assert(bbcpu_recomp_at_cpu(&cpu, base + off_b) == collide_rc_b);
    assert(cpu.recomp_cache != NULL);
    assert(((uintptr_t)cpu.recomp_cache & 127u) == 0u);
    const uint64_t epoch_before = cpu.recomp_epoch;
    assert(epoch_before != 0);
    /* Both colliding entries remain valid across alternating lookups and try_call. */
    for (int i = 0; i < 4; ++i) {
        assert(bbcpu_recomp_at_cpu(&cpu, base + off_a) == collide_rc_a);
        assert(bbcpu_recomp_at_cpu(&cpu, base + off_b) == collide_rc_b);
        stack[128] = 0x1111ull;
        cpu.r[4] = (uint64_t)(uintptr_t)&stack[128];
        cpu.rip = base + off_a;
        assert(bbcpu_recomp_try_call(&cpu, base + off_a) == 1);
        assert(cpu.r[0] == 0xaaaa1111ull);
        stack[128] = 0x2222ull;
        cpu.r[4] = (uint64_t)(uintptr_t)&stack[128];
        cpu.rip = base + off_b;
        assert(bbcpu_recomp_try_call(&cpu, base + off_b) == 1);
        assert(cpu.r[0] == 0xbbbb2222ull);
    }
    assert(g_collide_a_hits == 4 && g_collide_b_hits == 4);

    bbcpu_recomp_cache_invalidate();
    assert(bbcpu_recomp_at_cpu(&cpu, base + off_a) == collide_rc_a);
    assert(cpu.recomp_epoch == epoch_before + 1u);

    /* 5. L1-first bbcpu_recomp_try_call fallbacks with librecomp loaded. */
    /* 0x4000: native_rc only (not in recomp table). */
    stack[128] = 0x3333ull;
    cpu.r[4] = (uint64_t)(uintptr_t)&stack[128];
    cpu.r[7] = 0x20ull;
    cpu.rip = base + 0x4000;
    assert(bbcpu_recomp_try_call(&cpu, base + 0x4000) == 1);
    assert(g_only_rc_hits == 2 && cpu.r[0] == 0x1254ull);
    /* 0x5000: non-rc native only -> returns 0. */
    stack[128] = 0x4444ull;
    cpu.r[4] = (uint64_t)(uintptr_t)&stack[128];
    cpu.rip = base + 0x5000;
    assert(bbcpu_recomp_try_call(&cpu, base + 0x5000) == 0);
    /* 0x3000: probed -> returns 0. */
    stack[128] = 0x5555ull;
    cpu.r[4] = (uint64_t)(uintptr_t)&stack[128];
    cpu.rip = base + 0x3000;
    assert(bbcpu_recomp_try_call(&cpu, base + 0x3000) == 0);

    /* 6. bbcpu_call_abi_cpu register and control-state preservation. */
    cpu.depth = 1;
    cpu.r[3] = 0x1010101000000003ull;
    cpu.r[4] = (uint64_t)(uintptr_t)&stack[128];
    cpu.r[5] = 0x1010101000000005ull;
    cpu.r[12] = 0x1010101000000012ull;
    cpu.r[13] = 0x1010101000000013ull;
    cpu.r[14] = 0x1010101000000014ull;
    cpu.r[15] = 0x1010101000000015ull;
    cpu.rip = 0xdeadbeefcafebabeull;
    cpu.flags = 0x246ull;
    cpu.fcw = 0x37fu;
    cpu.mxcsr = 0x1f80u;
    const uint64_t saved_rsp = cpu.r[4];
    const uint64_t abi_args[3] = {100ull, 200ull, 300ull};
    const uint64_t res = bbcpu_call_abi_cpu(&cpu, base + 0x6000, 3, abi_args);
    assert(res == 600ull);
    assert(cpu.depth == 1);
    assert(cpu.r[3] == 0x1010101000000003ull);
    assert(cpu.r[4] == saved_rsp);
    assert(cpu.r[5] == 0x1010101000000005ull);
    assert(cpu.r[12] == 0x1010101000000012ull);
    assert(cpu.r[13] == 0x1010101000000013ull);
    assert(cpu.r[14] == 0x1010101000000014ull);
    assert(cpu.r[15] == 0x1010101000000015ull);
    assert(cpu.rip == 0xdeadbeefcafebabeull);
    assert(cpu.flags == 0x246ull);
    assert(cpu.fcw == 0x37fu);
    assert(cpu.mxcsr == 0x1f80u);

    /* 7. Verify batched counter flushes at 256 calls (TLS and BbCpu variants). */
    const uint64_t before = __atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED);
    for (int i = 0; i < 254; ++i) bbcpu_note_native_call();
    assert(__atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED) == before); /* 1 + 254 = 255 */
    bbcpu_note_native_call();                                                 /* 256 -> flush */
    assert(__atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED) == before + 256);

    const uint64_t before_cpu = __atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED);
    cpu.native_pending = 0;
    for (int i = 0; i < 255; ++i) bbcpu_note_native_call_cpu(&cpu);
    assert(cpu.native_pending == 255u);
    assert(__atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED) == before_cpu);
    bbcpu_note_native_call_cpu(&cpu);
    assert(cpu.native_pending == 0u);
    assert(__atomic_load_n(&bbcpu_native_calls, __ATOMIC_RELAXED) == before_cpu + 256);

    /* 8. Clean up. */
    bbcpu_recomp_cache_free(&cpu);
    assert(cpu.recomp_cache == NULL && cpu.recomp_epoch == 0);
    dlclose(handle);
    unlink(src_path);
    unlink(lib_path);
    rmdir(dir);
    printf("native-rc-test: OK\n");
    return 0;
}
