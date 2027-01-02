/* The game's spin-then-sleep mutex as host code (iOS proof of concept, branch ios-poc).
 * Its heap and several other subsystems lock it; the waiters spin on the lock word until a TSC
 * deadline, then count themselves in and sleep on the mutex's semaphore. On the phone (6 cores, 2
 * of them fast, the game's code without a JIT) eight threads spinning took 57% of the CPU in play
 * (Time Profiler) and starved the holder. Same protocol here, but a short spin with the CPU's
 * yield before sleeping. The lock word (at +0x18): owner thread id in the low 40 bits (all ones:
 * handed to a woken waiter), waiters above; the semaphore handle at +0x10.
 * BB_GAME_LOCK=0 leaves both functions to the game's code. */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && TARGET_OS_IPHONE && defined(BB_HAVE_BBCPU)
enum {
    LOCK = 0x20368c0, LOCK_SIZE = 0xe8,     /* lock(mutex) -> 0 */
    UNLOCK = 0x2036a40, UNLOCK_SIZE = 0x94, /* unlock(mutex) -> 0 */
    THREAD_ID = 0x2bbfe78,                  /* the import stub the game's version calls */
};
#define OWNER 0xffffffffffull
#define WAITER (1ull << 40)

static pthread_once_t spins_once = PTHREAD_ONCE_INIT;
static int lock_spins = 64;
static void init_lock_spins(void) {
    const char *value = getenv("BB_GAME_LOCK_SPINS");
    if (!value || !*value) return;
    char *end;
    long spins = strtol(value, &end, 10);
    if (end != value && !*end)
        lock_spins = spins < 0 ? 0 : spins > 1024 ? 1024 : (int)spins;
}

static uint64_t image;
static uint64_t game(uint64_t offset, int count, uint64_t a, uint64_t b) {
    const uint64_t args[3] = {a, b, 0};
    return bbcpu_call_abi((uintptr_t)(image + offset), count, args);
}
static uint64_t self_id(void) {
    static __thread uint64_t id;
    if (!id) id = game(THREAD_ID, 0, 0, 0) & OWNER;
    return id;
}

static ABI int32_t game_lock(uint64_t mutex) {
    uint64_t *word = (uint64_t *)(uintptr_t)(mutex + 0x18);
    const uint64_t self = self_id();
    /* Optimistic uncontended fast path: single casal(0 -> self) on entry. */
    uint64_t w = 0;
    if (__builtin_expect(__atomic_compare_exchange_n(word, &w, self, 0,
                             __ATOMIC_SEQ_CST, __ATOMIC_RELAXED), 1)) {
        return 0;
    }
    for (int spin = 0;; ++spin) {
        const uint64_t owner = w & OWNER;
        if (!owner || owner == self) {
            if (__atomic_compare_exchange_n(word, &w, (w & ~OWNER) | self, 0,
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED))
                return 0;
            continue;
        }
        if (spin < lock_spins) {
#if defined(__APPLE__) && defined(__aarch64__)
            __asm__ volatile("isb" ::: "memory");
#else
            __builtin_arm_yield();
#endif
            w = __atomic_load_n(word, __ATOMIC_RELAXED);
            continue;
        }
        if (__atomic_compare_exchange_n(word, &w, w + WAITER, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {
            /* Woken by unlock, which hands the mutex over (owner all ones). */
            if (runtime_sema_wait_host((uint32_t)*(uint64_t *)(uintptr_t)(mutex + 0x10), 1, NULL))
                fprintf(stderr, "Game lock: semaphore wait failed\n");
            return 0;
        }
    }
}

static ABI int32_t game_unlock(uint64_t mutex) {
    uint64_t *word = (uint64_t *)(uintptr_t)(mutex + 0x18);
    uint64_t w = __atomic_load_n(word, __ATOMIC_RELAXED), next;
    do next = w >> 40 ? (w - WAITER) | OWNER : w & ~OWNER;
    while (!__atomic_compare_exchange_n(word, &w, next, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    if (next & OWNER) runtime_sema_signal_host((uint32_t)*(uint64_t *)(uintptr_t)(mutex + 0x10), 1);
    return 0;
}

static inline uint64_t pop_ret(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static void game_lock_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)(uint32_t)game_lock(regs->r[7]);
    regs->rip = pop_ret(regs);
}

static void game_unlock_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    regs->r[0] = (uint64_t)(uint32_t)game_unlock(regs->r[7]);
    regs->rip = pop_ret(regs);
}

void runtime_game_lock_load(uint64_t image_base) {
    const char *env = getenv("BB_GAME_LOCK");
    if (env && *env == '0') return;
    /* Their first instructions, checked: another build of the game keeps its own. */
    static const uint8_t lock_code[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x49, 0x89, 0xfe};
    static const uint8_t unlock_code[] = {0x55, 0x48, 0x89, 0xe5, 0x48, 0x8d, 0x57, 0x18};
    if (memcmp((const void *)(uintptr_t)(image_base + LOCK), lock_code, sizeof(lock_code)) ||
        memcmp((const void *)(uintptr_t)(image_base + UNLOCK), unlock_code, sizeof(unlock_code))) {
        printf("Game lock: unexpected code, left to the game\n");
        return;
    }
    pthread_once(&spins_once, init_lock_spins);
    image = image_base;
    bbcpu_set_native(image_base + LOCK, (const void *)game_lock);
    bbcpu_set_native_rc(image_base + LOCK, game_lock_rc);
    bbcpu_set_native(image_base + UNLOCK, (const void *)game_unlock);
    bbcpu_set_native_rc(image_base + UNLOCK, game_unlock_rc);
    bbcpu_recomp_exclude(image_base + LOCK, LOCK_SIZE);
    bbcpu_recomp_exclude(image_base + UNLOCK, UNLOCK_SIZE);
    printf("Game lock: host version (spin %d, then the game's semaphore)\n", lock_spins);
}
#else
void runtime_game_lock_load(uint64_t image_base) { (void)image_base; }
#endif
