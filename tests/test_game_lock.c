/* Unit and stress tests for runtime_game_lock_core.h. */
#include "runtime_game_lock_core.h"

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
    int wait_calls;
    int signal_calls;
} MockSema;

static void mock_sema_init(MockSema *s) {
    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->cv, NULL);
    s->count = 0;
    s->wait_calls = 0;
    s->signal_calls = 0;
}

static void mock_sema_destroy(MockSema *s) {
    pthread_cond_destroy(&s->cv);
    pthread_mutex_destroy(&s->mu);
}

static void mock_wait(uint32_t sema, void *ctx) {
    (void)sema;
    MockSema *s = (MockSema *)ctx;
    pthread_mutex_lock(&s->mu);
    ++s->wait_calls;
    while (s->count == 0) pthread_cond_wait(&s->cv, &s->mu);
    --s->count;
    pthread_mutex_unlock(&s->mu);
}

static void mock_signal(uint32_t sema, void *ctx) {
    (void)sema;
    MockSema *s = (MockSema *)ctx;
    pthread_mutex_lock(&s->mu);
    ++s->signal_calls;
    ++s->count;
    pthread_cond_signal(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

static void test_uncontended_and_reentrant(void) {
    uint64_t word = 0;
    MockSema sema;
    mock_sema_init(&sema);

    const uint64_t tid = 0x12345ull;
    assert(bb_game_lock_acquire(&word, 1, tid, 64, mock_wait, &sema) == 0);
    assert(word == tid);
    /* Re-entrant acquire by same owner keeps word == tid and does not sleep. */
    assert(bb_game_lock_acquire(&word, 1, tid, 64, mock_wait, &sema) == 0);
    assert(word == tid);
    assert(bb_game_lock_release(&word, 1, tid, mock_signal, &sema) == 0);
    assert(word == 0);
    assert(sema.wait_calls == 0);
    assert(sema.signal_calls == 0);

    mock_sema_destroy(&sema);
}

static void test_waiter_handoff_sentinel(void) {
    uint64_t word = 0;
    MockSema sema;
    mock_sema_init(&sema);

    const uint64_t t1 = 1ull;
    const uint64_t t2 = 2ull;

    /* T1 holds lock, T2 is queued as a waiter (waiters=1). */
    assert(bb_game_lock_acquire(&word, 1, t1, 0, mock_wait, &sema) == 0);
    word = t1 | BB_GAME_LOCK_WAITER;

    /* T1 unlocks: slow fallback decrements waiter count to 0, sets OWNER sentinel, signals. */
    assert(bb_game_lock_release(&word, 1, t1, mock_signal, &sema) == 0);
    assert(word == BB_GAME_LOCK_OWNER);
    assert(sema.signal_calls == 1);

    /* Woken T2 does not match word==t2 on fast path; slow fallback clears OWNER -> 0. */
    assert(bb_game_lock_release(&word, 1, t2, mock_signal, &sema) == 0);
    assert(word == 0);
    assert(sema.signal_calls == 1);

    mock_sema_destroy(&sema);
}

enum { STRESS_THREADS = 8, STRESS_ITERS = 50000 };

typedef struct {
    uint64_t word;
    MockSema sema;
    int spins;
    uint64_t shared_counter;
} StressCtx;

typedef struct {
    StressCtx *ctx;
    uint64_t tid;
} StressArg;

static void *stress_worker(void *argp) {
    StressArg *a = (StressArg *)argp;
    StressCtx *c = a->ctx;
    for (int i = 0; i < STRESS_ITERS; ++i) {
        bb_game_lock_acquire(&c->word, 1, a->tid, c->spins, mock_wait, &c->sema);
        ++c->shared_counter;
        bb_game_lock_release(&c->word, 1, a->tid, mock_signal, &c->sema);
    }
    return NULL;
}

static void run_stress(int spins) {
    StressCtx ctx;
    ctx.word = 0;
    ctx.spins = spins;
    ctx.shared_counter = 0;
    mock_sema_init(&ctx.sema);

    pthread_t th[STRESS_THREADS];
    StressArg args[STRESS_THREADS];
    for (int i = 0; i < STRESS_THREADS; ++i) {
        args[i].ctx = &ctx;
        args[i].tid = (uint64_t)(i + 1);
        assert(pthread_create(&th[i], NULL, stress_worker, &args[i]) == 0);
    }
    for (int i = 0; i < STRESS_THREADS; ++i) {
        assert(pthread_join(th[i], NULL) == 0);
    }
    assert(ctx.word == 0);
    assert(ctx.shared_counter == (uint64_t)STRESS_THREADS * (uint64_t)STRESS_ITERS);
    mock_sema_destroy(&ctx.sema);
}

int main(void) {
    test_uncontended_and_reentrant();
    test_waiter_handoff_sentinel();
    run_stress(0);
    run_stress(64);
    printf("game_lock test: PASS\n");
    return 0;
}
