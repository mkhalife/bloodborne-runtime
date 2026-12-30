/* Native replacement for FD4::JobSystem::runAndWait (0x21b8710, 642 bytes).
 *
 * Protocol: a caller submits a batch by placing it in `next_batch`, setting `pending_new`, and
 * optionally raising `resignal_requested` if a dispatch is already running. Worker 0 runs on the
 * calling thread via WORKER_STEP_OFFSET until its queue pointer (+0x38) empties; workers 1..N-1
 * wake on `sem`, run their queues, mark their slot state 2, and increment `done_count`. This
 * replacement runs via bbcpu_set_native (avoiding the interpreter penalty of excluding the
 * function without a native implementation) and escalates from yield hints to sched_yield to
 * short sleeps in both wait loops.
 *
 * BB_JOB_WAIT_BACKOFF=0 leaves the function to the game's code; BB_JOB_WAIT_SPIN and
 * BB_JOB_WAIT_US tune the initial yield-hint count and sleep duration (0 = stay in sched_yield
 * after the yield-hint spins). */
#define _POSIX_C_SOURCE 200809L
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef BB_HAVE_BBCPU
enum {
    FUNC_OFFSET = 0x21b8710,
    FUNC_SIZE = 642,
    SEMA_SIGNAL_OFFSET = 0x263b0d0,
    WORKER_STEP_OFFSET = 0x21b9980,
    WAIT_IDLE_OFFSET = 0x56a6c30,
    RESIGNAL_OFFSET = 0x56a6c31,
    RESTART_OFFSET = 0x56a6c32,
    WORKER_STRIDE = 1328u,
    WORKER_QUEUE_OFFSET = 0x38u,
    WORKER_STATE_OFFSET = 0x528u,
    WORKER_STATE_DONE = 2u,
    DEFAULT_SPIN = 64,
    DEFAULT_SLEEP_US = 50,
    YIELD_ROUNDS = 4,
};
static const uint64_t FUNC_FNV1A = 0xb2e9c1c939057541ull;

typedef struct {
    uint64_t workers;         /* +0x00: base pointer to worker slot array */
    uint32_t worker_count;    /* +0x08: total workers including worker 0 */
    uint32_t pad_0c;
    uint64_t active_batch;    /* +0x10: batch currently executing */
    uint32_t done_count;      /* +0x18: workers completed for active_batch */
    uint32_t pad_1c;
    uint64_t sem;             /* +0x20: DL::Semaphore handle waking workers 1..N-1 */
    uint8_t pad_28[9];
    uint8_t pending_new;      /* +0x31: new batch waiting in next_batch */
    uint8_t pad_32[2];
    uint32_t pending_signals; /* +0x34: cumulative worker wakeups issued */
    uint8_t pad_38[0x30];
    uint8_t running;          /* +0x68: dispatch currently active */
    uint8_t pad_69[7];
    uint64_t next_batch;      /* +0x70: pending batch pointer */
} JobSystem;

_Static_assert(offsetof(JobSystem, workers) == 0x00, "JobSystem.workers offset");
_Static_assert(offsetof(JobSystem, worker_count) == 0x08, "JobSystem.worker_count offset");
_Static_assert(offsetof(JobSystem, active_batch) == 0x10, "JobSystem.active_batch offset");
_Static_assert(offsetof(JobSystem, done_count) == 0x18, "JobSystem.done_count offset");
_Static_assert(offsetof(JobSystem, sem) == 0x20, "JobSystem.sem offset");
_Static_assert(offsetof(JobSystem, pending_new) == 0x31, "JobSystem.pending_new offset");
_Static_assert(offsetof(JobSystem, pending_signals) == 0x34, "JobSystem.pending_signals offset");
_Static_assert(offsetof(JobSystem, running) == 0x68, "JobSystem.running offset");
_Static_assert(offsetof(JobSystem, next_batch) == 0x70, "JobSystem.next_batch offset");

static uint64_t image;
static uint8_t *wait_idle;
static uint8_t *resignal_requested;
static uint8_t *restart_requested;
static int spin_limit = DEFAULT_SPIN;
static int sleep_us = DEFAULT_SLEEP_US;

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

static void backoff_step(int *iter) {
    const int spins = spin_limit;
    const int us = sleep_us;
    if (*iter < spins) {
#if defined(__aarch64__)
        __builtin_arm_yield();
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    } else if (us == 0 || *iter < spins + YIELD_ROUNDS) {
        sched_yield();
    } else {
        struct timespec ts = {0, (long)us * 1000L};
        nanosleep(&ts, NULL);
    }
    if (*iter < spins + YIELD_ROUNDS) ++(*iter);
}

static void signal_workers(const JobSystem *js, uint32_t count) {
    if (!count || !js->sem) return;
    const uint64_t args[2] = {js->sem, (uint64_t)count};
    bbcpu_call_abi((uintptr_t)(image + SEMA_SIGNAL_OFFSET), 2, args);
}

static void dispatch_workers(JobSystem *js, int clear_resignal) {
    js->active_batch = js->next_batch;
    const uint32_t count = js->worker_count;
    uint32_t to_signal = count - 1u;
    int reset_done = (__atomic_load_n(&js->running, __ATOMIC_ACQUIRE) == 0);
    if (!reset_done) {
        const uint32_t done = __atomic_load_n(&js->done_count, __ATOMIC_ACQUIRE);
        if (to_signal > done) to_signal = done;
        if (__atomic_load_n(&js->running, __ATOMIC_ACQUIRE) == 0) reset_done = 1;
    }

    uint32_t added = 0;
    if (reset_done) {
        __atomic_exchange_n(&js->done_count, 0u, __ATOMIC_SEQ_CST);
        if (to_signal != 0u) {
            signal_workers(js, to_signal);
            added = to_signal;
        }
    } else if (to_signal != 0u) {
        __atomic_fetch_sub(&js->done_count, to_signal, __ATOMIC_SEQ_CST);
        signal_workers(js, to_signal);
        added = to_signal;
    }

    if (__atomic_load_n(&js->running, __ATOMIC_ACQUIRE) != 0) {
        added += js->pending_signals;
    }
    js->pending_signals = added;
    __atomic_store_n(&js->pending_new, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&js->running, 1, __ATOMIC_RELEASE);
    if (clear_resignal) __atomic_store_n(resignal_requested, 0, __ATOMIC_RELEASE);
}

static ABI void native_job_run_and_wait(uint64_t self_addr) {
    if (!self_addr) return;
    JobSystem *js = (JobSystem *)(uintptr_t)self_addr;
    const uint8_t has_new = __atomic_load_n(&js->pending_new, __ATOMIC_ACQUIRE);
    const uint8_t is_running = __atomic_load_n(&js->running, __ATOMIC_ACQUIRE);
    if (!has_new) {
        if (!is_running) return;
    } else if (!is_running) {
        dispatch_workers(js, 0);
    }

    __atomic_store_n(wait_idle, 0, __ATOMIC_RELEASE);

    for (;;) {
        for (;;) {
            const uint64_t worker0 = js->workers;
            bbcpu_call_abi((uintptr_t)(image + WORKER_STEP_OFFSET), 1, &worker0);
            if (__atomic_load_n(resignal_requested, __ATOMIC_ACQUIRE) != 0) {
                dispatch_workers(js, 1);
            }
            const uintptr_t w0 = (uintptr_t)js->workers;
            if (*(const uint64_t *)(w0 + WORKER_QUEUE_OFFSET) == 0) break;
        }

        __atomic_store_n(restart_requested, 0, __ATOMIC_RELEASE);
        if (__atomic_load_n(&js->running, __ATOMIC_ACQUIRE) == 0) {
            __atomic_store_n(wait_idle, 1, __ATOMIC_RELEASE);
            return;
        }

        const uint32_t count = js->worker_count;
        if (count != 0u) {
            const int32_t target = (int32_t)(count - 1u);
            int restart_worker0 = 0;
            for (;;) {
                int iter = 0;
                int need_resignal = 0;
                for (;;) {
                    if (target <= (int32_t)__atomic_load_n(&js->done_count, __ATOMIC_ACQUIRE)) break;
                    if (__atomic_load_n(resignal_requested, __ATOMIC_ACQUIRE) != 0) {
                        need_resignal = 1;
                        break;
                    }
                    backoff_step(&iter);
                }
                if (!need_resignal) break;
                dispatch_workers(js, 1);
                if (__atomic_load_n(wait_idle, __ATOMIC_ACQUIRE) == 0) {
                    __atomic_store_n(restart_requested, 1, __ATOMIC_RELEASE);
                    restart_worker0 = 1;
                    break;
                }
            }
            if (restart_worker0) continue;

            const uint32_t total = js->worker_count;
            if (total >= 2u) {
                const uintptr_t workers = (uintptr_t)js->workers;
                for (uint32_t i = 1u; i < total; ++i) {
                    const uint32_t *state = (const uint32_t *)(workers + (size_t)i * WORKER_STRIDE + WORKER_STATE_OFFSET);
                    int iter = 0;
                    while (__atomic_load_n(state, __ATOMIC_ACQUIRE) != WORKER_STATE_DONE) {
                        backoff_step(&iter);
                    }
                }
            }
        }

        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        __atomic_store_n(&js->running, 0, __ATOMIC_RELEASE);
        if (__atomic_load_n(restart_requested, __ATOMIC_ACQUIRE) == 0) {
            __atomic_store_n(wait_idle, 1, __ATOMIC_RELEASE);
            return;
        }
    }
}

void runtime_job_wait_load(uint64_t image_base) {
    if (!bbcpu_enabled()) return;
    const char *env = getenv("BB_JOB_WAIT_BACKOFF");
    if (env && *env == '0') return;
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + FUNC_OFFSET);
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < FUNC_SIZE; ++i) {
        hash = (hash ^ code[i]) * 0x100000001b3ull;
    }
    if (hash != FUNC_FNV1A) {
        printf("Job wait: unexpected code, left to the game\n");
        return;
    }
    image = image_base;
    wait_idle = (uint8_t *)(uintptr_t)(image_base + WAIT_IDLE_OFFSET);
    resignal_requested = (uint8_t *)(uintptr_t)(image_base + RESIGNAL_OFFSET);
    restart_requested = (uint8_t *)(uintptr_t)(image_base + RESTART_OFFSET);
    spin_limit = clamp_env("BB_JOB_WAIT_SPIN", DEFAULT_SPIN, 0, 10000);
    sleep_us = clamp_env("BB_JOB_WAIT_US", DEFAULT_SLEEP_US, 0, 1000);
    bbcpu_set_native(image_base + FUNC_OFFSET, (const void *)native_job_run_and_wait);
    bbcpu_recomp_exclude(image_base + FUNC_OFFSET, FUNC_SIZE);
    printf("Job wait: native runAndWait enabled (spin %d, sleep %d us)\n", spin_limit, sleep_us);
}
#else
void runtime_job_wait_load(uint64_t image_base) { (void)image_base; }
#endif
