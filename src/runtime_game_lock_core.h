/* Pure atomic lock/unlock core shared by runtime_game_lock.c and tests/test_game_lock.c.
 *
 * Lock word layout:
 *   bits  0..39: owner thread id (all ones = handed off to a woken waiter)
 *   bits 40..63: waiter count
 */
#ifndef BB_RUNTIME_GAME_LOCK_CORE_H
#define BB_RUNTIME_GAME_LOCK_CORE_H

#include <stdint.h>

#define BB_GAME_LOCK_OWNER  0xffffffffffull
#define BB_GAME_LOCK_WAITER (1ull << 40)

typedef void (*BbGameLockSemaWait)(uint32_t sema, void *ctx);
typedef void (*BbGameLockSemaSignal)(uint32_t sema, void *ctx);

static inline void bb_game_lock_spin_pause(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    __asm__ volatile("isb" ::: "memory");
#elif defined(__aarch64__)
    __builtin_arm_yield();
#else
    __asm__ volatile("" ::: "memory");
#endif
}

static inline int32_t bb_game_lock_acquire(uint64_t *word, uint32_t sema, uint64_t self,
                                           int lock_spins, BbGameLockSemaWait wait_fn,
                                           void *ctx) {
    /* Optimistic uncontended fast path: single acquire CAS (0 -> self). */
    uint64_t w = 0;
    if (__builtin_expect(__atomic_compare_exchange_n(word, &w, self, 0,
                                                     __ATOMIC_ACQUIRE, __ATOMIC_RELAXED), 1)) {
        return 0;
    }
    for (int spin = 0;; ++spin) {
        const uint64_t owner = w & BB_GAME_LOCK_OWNER;
        if (!owner || owner == self) {
            if (__atomic_compare_exchange_n(word, &w, (w & ~BB_GAME_LOCK_OWNER) | self, 0,
                                            __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
                return 0;
            continue;
        }
        if (spin < lock_spins) {
            bb_game_lock_spin_pause();
            w = __atomic_load_n(word, __ATOMIC_RELAXED);
            continue;
        }
        if (__atomic_compare_exchange_n(word, &w, w + BB_GAME_LOCK_WAITER, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            /* Woken by unlock, which hands the mutex over (owner all ones). */
            wait_fn(sema, ctx);
            /* Guarantee acquire ordering independently of callback internals. */
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            return 0;
        }
    }
}

static inline int32_t bb_game_lock_release(uint64_t *word, uint32_t sema, uint64_t self,
                                           BbGameLockSemaSignal signal_fn, void *ctx) {
    /* Optimistic uncontended fast path: single release CAS (self -> 0).
     * Avoids the extra atomic load on the common no-waiter path; on failure w is refreshed. */
    uint64_t w = self;
    if (__builtin_expect(__atomic_compare_exchange_n(word, &w, 0ull, 0,
                                                     __ATOMIC_RELEASE, __ATOMIC_RELAXED), 1)) {
        return 0;
    }
    uint64_t next;
    do {
        next = (w >> 40) ? ((w - BB_GAME_LOCK_WAITER) | BB_GAME_LOCK_OWNER)
                         : (w & ~BB_GAME_LOCK_OWNER);
    } while (!__atomic_compare_exchange_n(word, &w, next, 0,
                                          __ATOMIC_ACQ_REL, __ATOMIC_RELAXED));
    if (next & BB_GAME_LOCK_OWNER) signal_fn(sema, ctx);
    return 0;
}

#endif
