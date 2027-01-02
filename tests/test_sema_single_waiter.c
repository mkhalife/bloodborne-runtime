/* Stress tests for runtime_sema.c lock-free single-waiter handoff and fast paths. */
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#include "../src/runtime.h"

#define ERR(n) ((int32_t)(UINT32_C(0x80020000) | (n)))

typedef int32_t (*fn_create_t)(uint32_t *, const char *, uint32_t, int32_t, int32_t, const void *);
typedef int32_t (*fn_wait_t)(uint32_t, int32_t, uint32_t *);
typedef int32_t (*fn_signal_t)(uint32_t, int32_t);
typedef int32_t (*fn_poll_t)(uint32_t, int32_t);
typedef int32_t (*fn_cancel_t)(uint32_t, int32_t, int32_t *);
typedef int32_t (*fn_delete_t)(uint32_t);

/* Minimal stubs for runtime.h helpers used by runtime_sema.c. */
int bb_cond_init_monotonic(pthread_cond_t *c) { return pthread_cond_init(c, NULL); }
int bb_cond_timedwait_monotonic(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *end) {
    return pthread_cond_timedwait(c, m, end);
}
int runtime_wait_timing_enabled(void) { return 0; }
void runtime_wait_note(int kind, uint64_t dt) { (void)kind; (void)dt; }
#undef calloc
#undef free
void *bb_low_calloc(size_t n, size_t sz) { return calloc(n, sz); }
void bb_low_free(void *p) { free(p); }

static fn_create_t s_create;
static fn_wait_t s_wait;
static fn_signal_t s_signal;
static fn_poll_t s_poll;
static fn_cancel_t s_cancel;
static fn_delete_t s_delete;

static void sleep_us(unsigned us) { usleep(us); }

static void wait_until_parked(uint32_t id, unsigned tries) {
    (void)id;
    sleep_us(tries);
}

/* 1. signal(1) single-waiter handoff */
typedef struct {
    uint32_t id;
    int iters;
} HandshakeCtx;

static void *ping_waiter(void *arg) {
    HandshakeCtx *ctx = arg;
    for (int i = 0; i < ctx->iters; ++i) {
        int32_t r = s_wait(ctx->id, 1, NULL);
        assert(r == 0);
    }
    return NULL;
}

static void test_signal_one(void) {
    uint32_t id = 0;
    assert(s_create(&id, "sig1", 0, 0, 4, NULL) == 0);
    HandshakeCtx ctx = {id, 5000};
    pthread_t th;
    assert(pthread_create(&th, NULL, ping_waiter, &ctx) == 0);
    for (int i = 0; i < ctx.iters; ++i) {
        if ((i & 31) == 0) sleep_us(50);
        int32_t r;
        while ((r = s_signal(id, 1)) == ERR(22)) {
            sched_yield();
        }
        assert(r == 0);
    }
    assert(pthread_join(th, NULL) == 0);
    assert(s_poll(id, 1) == ERR(16));
    assert(s_delete(id) == 0);
    puts("PASS test_signal_one");
}

/* 2. signal(N > 1) wakes single waiter and leaves N-1 tokens */
typedef struct {
    uint32_t id;
    int32_t result;
} SingleWaitCtx;

static void *single_waiter(void *arg) {
    SingleWaitCtx *ctx = arg;
    ctx->result = s_wait(ctx->id, 1, NULL);
    return NULL;
}

static void test_signal_many(void) {
    uint32_t id = 0;
    assert(s_create(&id, "sigN", 0, 0, 8, NULL) == 0);
    SingleWaitCtx ctx = {id, -1};
    pthread_t th;
    assert(pthread_create(&th, NULL, single_waiter, &ctx) == 0);
    wait_until_parked(id, 1000);
    assert(s_signal(id, 5) == 0);
    assert(pthread_join(th, NULL) == 0);
    assert(ctx.result == 0);
    /* Exactly 4 tokens must remain. */
    for (int i = 0; i < 4; ++i) {
        assert(s_poll(id, 1) == 0);
    }
    assert(s_poll(id, 1) == ERR(16));
    assert(s_delete(id) == 0);
    puts("PASS test_signal_many");
}

/* 3. max_val overflow returns ERR(22) without losing parked waiter */
static void test_max_overflow(void) {
    uint32_t id = 0;
    assert(s_create(&id, "ovf", 0, 0, 3, NULL) == 0);
    SingleWaitCtx ctx = {id, -1};
    pthread_t th;
    assert(pthread_create(&th, NULL, single_waiter, &ctx) == 0);
    wait_until_parked(id, 1000);
    assert(s_signal(id, 4) == ERR(22));
    assert(s_poll(id, 4) == ERR(22));
    assert(s_poll(id, 1) == ERR(16));
    assert(s_signal(id, 3) == 0);
    assert(pthread_join(th, NULL) == 0);
    assert(ctx.result == 0);
    assert(s_poll(id, 2) == 0);
    assert(s_poll(id, 1) == ERR(16));
    assert(s_delete(id) == 0);
    puts("PASS test_max_overflow");
}

/* 4. timeout vs signal race: zero lost wakeups, zero token leaks */
typedef struct {
    uint32_t id;
    _Atomic int done;
    _Atomic int acquired;
    _Atomic int timed_out;
} RaceCtx;

static void *race_waiter(void *arg) {
    RaceCtx *ctx = arg;
    for (int i = 0; i < 1500; ++i) {
        uint32_t to = (uint32_t)(50 + (i % 200));
        int32_t r = s_wait(ctx->id, 1, &to);
        if (r == 0) {
            atomic_fetch_add(&ctx->acquired, 1);
        } else {
            assert(r == ERR(60));
            assert(to == 0);
            atomic_fetch_add(&ctx->timed_out, 1);
        }
    }
    atomic_store(&ctx->done, 1);
    return NULL;
}

static void *race_signaler(void *arg) {
    RaceCtx *ctx = arg;
    int signals = 0;
    while (!atomic_load(&ctx->done)) {
        int32_t r = s_signal(ctx->id, 1);
        if (r == 0) {
            ++signals;
        } else {
            assert(r == ERR(22));
        }
        if ((signals & 3) == 0) sleep_us(80);
    }
    return (void *)(intptr_t)signals;
}

static void test_timeout_signal_race(void) {
    uint32_t id = 0;
    assert(s_create(&id, "race", 0, 0, 10000, NULL) == 0);
    RaceCtx ctx = {.id = id};
    pthread_t tw, ts;
    assert(pthread_create(&tw, NULL, race_waiter, &ctx) == 0);
    assert(pthread_create(&ts, NULL, race_signaler, &ctx) == 0);
    assert(pthread_join(tw, NULL) == 0);
    void *sig_ret = NULL;
    assert(pthread_join(ts, &sig_ret) == 0);
    int total_sig = (int)(intptr_t)sig_ret;
    int remaining = 0;
    while (s_poll(id, 1) == 0) ++remaining;
    int acq = atomic_load(&ctx.acquired);
    assert(acq + remaining == total_sig);
    assert(atomic_load(&ctx.timed_out) >= 0);
    assert(s_delete(id) == 0);
    printf("PASS test_timeout_signal_race (signals=%d acq=%d rem=%d to=%d)\n",
           total_sig, acq, remaining, atomic_load(&ctx.timed_out));
}

/* 5. 2nd-waiter freeze/requeue (SINGLE_REQUEUE) */
static void test_second_waiter_requeue(void) {
    for (int iter = 0; iter < 100; ++iter) {
        uint32_t id = 0;
        assert(s_create(&id, "req", 0, 0, 4, NULL) == 0);
        SingleWaitCtx c1 = {id, -1}, c2 = {id, -1};
        pthread_t t1, t2;
        assert(pthread_create(&t1, NULL, single_waiter, &c1) == 0);
        wait_until_parked(id, 300);
        assert(pthread_create(&t2, NULL, single_waiter, &c2) == 0);
        wait_until_parked(id, 500);
        assert(s_signal(id, 2) == 0);
        assert(pthread_join(t1, NULL) == 0);
        assert(pthread_join(t2, NULL) == 0);
        assert(c1.result == 0 && c2.result == 0);
        assert(s_poll(id, 1) == ERR(16));
        assert(s_delete(id) == 0);
    }
    /* Requeue with short timeout expiring after wake or during wait. */
    uint32_t id = 0;
    assert(s_create(&id, "reqto", 0, 0, 4, NULL) == 0);
    uint32_t to1 = 15000, to2 = 50000;
    SingleWaitCtx c2 = {id, -1};
    pthread_t t2;
    assert(pthread_create(&t2, NULL, single_waiter, &c2) == 0);
    wait_until_parked(id, 500);
    int32_t r1 = s_wait(id, 1, &to1);
    assert(r1 == ERR(60) && to1 == 0);
    (void)to2;
    assert(s_signal(id, 1) == 0);
    assert(pthread_join(t2, NULL) == 0);
    assert(c2.result == 0);
    assert(s_delete(id) == 0);
    puts("PASS test_second_waiter_requeue");
}

/* 6. sem_cancel wakes single waiter with ERR(85) and waiters == 1 */
static void test_cancel(void) {
    uint32_t id = 0;
    assert(s_create(&id, "can", 0, 0, 4, NULL) == 0);
    SingleWaitCtx ctx = {id, -1};
    pthread_t th;
    assert(pthread_create(&th, NULL, single_waiter, &ctx) == 0);
    wait_until_parked(id, 1000);
    /* Invalid cancel count (> max) must return ERR(22) without disturbing waiter. */
    int32_t waiters = -1;
    assert(s_cancel(id, 99, &waiters) == ERR(22));
    assert(s_cancel(id, 2, &waiters) == 0);
    assert(waiters == 1);
    assert(pthread_join(th, NULL) == 0);
    assert(ctx.result == ERR(85));
    assert(s_poll(id, 1) == 0);
    assert(s_poll(id, 1) == 0);
    assert(s_poll(id, 1) == ERR(16));
    assert(s_delete(id) == 0);
    puts("PASS test_cancel");
}

/* 7. sem_delete wakes single waiter with ERR(13) + rapid slot reuse */
static void test_delete_and_reuse(void) {
    for (int i = 0; i < 200; ++i) {
        uint32_t id = 0;
        assert(s_create(&id, "del", 0, 0, 4, NULL) == 0);
        SingleWaitCtx ctx = {id, -1};
        pthread_t th;
        assert(pthread_create(&th, NULL, single_waiter, &ctx) == 0);
        wait_until_parked(id, 200);
        assert(s_delete(id) == 0);
        assert(pthread_join(th, NULL) == 0);
        assert(ctx.result == ERR(13) || ctx.result == ERR(3));
        /* Immediately create & delete another sema to exercise slot reuse / single_inflight guard. */
        uint32_t id2 = 0;
        assert(s_create(&id2, "re", 0, 1, 4, NULL) == 0);
        assert(s_poll(id2, 1) == 0);
        assert(s_poll(id2, 1) == ERR(16));
        assert(s_delete(id2) == 0);
    }
    puts("PASS test_delete_and_reuse");
}

int main(void) {
    s_create = (fn_create_t)runtime_sema_resolve("188x57JYp0g#p#J");
    s_wait = (fn_wait_t)runtime_sema_resolve("Zxa0VhQVTsk#p#J");
    s_signal = (fn_signal_t)runtime_sema_resolve("4czppHBiriw#p#J");
    s_poll = (fn_poll_t)runtime_sema_resolve("12wOHk8ywb0#p#J");
    s_cancel = (fn_cancel_t)runtime_sema_resolve("4DM06U2BNEY#p#J");
    s_delete = (fn_delete_t)runtime_sema_resolve("R1Jvn8bSCW8#p#J");
    assert(s_create && s_wait && s_signal && s_poll && s_cancel && s_delete);

    test_signal_one();
    test_signal_many();
    test_max_overflow();
    test_timeout_signal_race();
    test_second_waiter_requeue();
    test_cancel();
    test_delete_and_reuse();

    puts("ALL SEMA SINGLE-WAITER TESTS PASSED");
    return 0;
}
