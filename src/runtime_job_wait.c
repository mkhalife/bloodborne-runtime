/* Staged backoff probe for FD4::JobSystem::runAndWait's tight spin loop (0x21b8890).
 * The game busy-waits on a completion counter with no yield or pause; probing the miss path
 * (0x21b8899) skips backoff for already-finished batches and escalates from yield hints to
 * sched_yield to short sleeps while workers run. Because bbcpu_recomp_exclude keeps the
 * enclosing function out of the recompiled library, validate on iOS with librecomp.dylib too.
 * BB_JOB_WAIT_BACKOFF=0 leaves the loop unmodified; BB_JOB_WAIT_SPIN and BB_JOB_WAIT_US tune
 * the initial spin count and sleep duration (0 = sched_yield only). */
#define _POSIX_C_SOURCE 200809L
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef BB_HAVE_BBCPU
enum {
    WAIT_LOOP_OFFSET = 0x21b8890,
    WAIT_LOOP_SIZE = 18,
    WAIT_PROBE_OFFSET = 0x21b8899,
    WAIT_STOP_FLAG_OFFSET = 0x56a6c31,
    YIELD_ROUNDS = 4,
};
static const uint64_t WAIT_LOOP_FNV1A = 0x829b32a557e783beull;

static const uint8_t *stop_flag;
static int spin_limit = 64;
static int sleep_us = 50;

static int clamp_env(const char *name, int fallback, int lo, int hi) {
    const char *env = getenv(name);
    if (!env || !*env) return fallback;
    char *end = NULL;
    long v = strtol(env, &end, 10);
    if (end == env || *end != '\0') return fallback;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return (int)v;
}

static void job_wait_probe(const uint64_t regs[16], uint64_t address, uint32_t tag) {
    (void)address;
    (void)tag;
    const uintptr_t addr = (uintptr_t)regs[15];
    if (!addr || (addr & 3u) || !stop_flag) return;
    const int32_t *done = (const int32_t *)addr;
    const int32_t target = (int32_t)regs[12];
    const int spins = spin_limit;
    const int us = sleep_us;
    int iter = 0;
    while (target > __atomic_load_n(done, __ATOMIC_ACQUIRE) &&
           !__atomic_load_n(stop_flag, __ATOMIC_ACQUIRE)) {
        if (iter < spins) {
#if defined(__aarch64__)
            __builtin_arm_yield();
#elif defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        } else if (us == 0 || iter < spins + YIELD_ROUNDS) {
            sched_yield();
        } else {
            struct timespec ts = {0, (long)us * 1000L};
            nanosleep(&ts, NULL);
        }
        if (iter < spins + YIELD_ROUNDS) ++iter;
    }
}

void runtime_job_wait_load(uint64_t image_base) {
    if (!bbcpu_enabled()) return;
    const char *env = getenv("BB_JOB_WAIT_BACKOFF");
    if (env && *env == '0') return;
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + WAIT_LOOP_OFFSET);
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < WAIT_LOOP_SIZE; ++i) {
        hash = (hash ^ code[i]) * 0x100000001b3ull;
    }
    if (hash != WAIT_LOOP_FNV1A) {
        printf("Job wait: unexpected code, left to the game\n");
        return;
    }
    spin_limit = clamp_env("BB_JOB_WAIT_SPIN", 64, 0, 10000);
    sleep_us = clamp_env("BB_JOB_WAIT_US", 50, 0, 1000);
    stop_flag = (const uint8_t *)(uintptr_t)(image_base + WAIT_STOP_FLAG_OFFSET);
    bbcpu_set_probe(image_base + WAIT_PROBE_OFFSET, job_wait_probe, 0);
    bbcpu_recomp_exclude(image_base + WAIT_LOOP_OFFSET, WAIT_LOOP_SIZE);
    printf("Job wait: backoff enabled (spin %d, sleep %d us)\n", spin_limit, sleep_us);
}
#else
void runtime_job_wait_load(uint64_t image_base) { (void)image_base; }
#endif
