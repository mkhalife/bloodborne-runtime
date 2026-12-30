#define _GNU_SOURCE
#include "runtime.h"
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* The settings menu of the GPU library restarts through probe.c, which tests do not link. */
void runtime_restart(void) { abort(); }

typedef struct Rwlock Rwlock;
typedef struct { int64_t seconds, nanoseconds; } GuestTime;

typedef int32_t (ABI *RwInit)(Rwlock **, void *const *, const char *);
typedef int32_t (ABI *RwOp)(Rwlock **);
typedef int32_t (ABI *RwTimedOp)(Rwlock **, const GuestTime *);

#define GET(t, n) ((t)runtime_resolve(n, 0))
static RwInit rw_init;
static RwOp rw_destroy, rw_read, rw_write, rw_tryread, rw_trywrite, rw_unlock;
static RwTimedOp rw_timedread, rw_timedwrite;

static const uint32_t ERR_EPERM = 0x80020001u;
static const uint32_t ERR_EDEADLK = 0x8002000bu;
static const uint32_t ERR_EBUSY = 0x80020010u;
static const uint32_t ERR_EINVAL = 0x80020016u;
static const uint32_t ERR_ETIMEDOUT = 0x8002003cu;

static void setup(void) {
    runtime_start(1);
    rw_init = GET(RwInit, "6ULAa0fq4jA#p#J");
    rw_destroy = GET(RwOp, "BB+kb08Tl9A#p#J");
    rw_read = GET(RwOp, "Ox9i0c7L5w0#p#J");
    rw_write = GET(RwOp, "mqdNorrB+gI#p#J");
    rw_tryread = GET(RwOp, "XD3mDeybCnk#p#J");
    rw_trywrite = GET(RwOp, "bIHoZCTomsI#p#J");
    rw_unlock = GET(RwOp, "+L98PIbGttk#p#J");
    rw_timedread = GET(RwTimedOp, "iPtZRWICjrM#p#J");
    rw_timedwrite = GET(RwTimedOp, "adh--6nIqTk#p#J");
    assert(rw_init && rw_destroy && rw_read && rw_write && rw_tryread &&
           rw_trywrite && rw_unlock && rw_timedread && rw_timedwrite);
    assert(!runtime_resolve("6ULAa0fq4jA#p#J", 1));
}

static GuestTime realtime_after_ms(int64_t ms) {
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    int64_t nsec = (int64_t)now.tv_nsec + (ms % 1000) * 1000000;
    int64_t sec = (int64_t)now.tv_sec + ms / 1000 + nsec / 1000000000;
    return (GuestTime){sec, nsec % 1000000000};
}

static void sleep_ms(long ms) {
    struct timespec nap = {ms / 1000, (ms % 1000) * 1000000L};
    nanosleep(&nap, NULL);
}

static void lifecycle_and_errors(void) {
    Rwlock *lock = NULL;
    assert((uint32_t)rw_init(NULL, NULL, "bad") == ERR_EINVAL);
    assert((uint32_t)rw_read(NULL) == ERR_EINVAL);
    assert((uint32_t)rw_write(NULL) == ERR_EINVAL);
    assert((uint32_t)rw_unlock(NULL) == ERR_EINVAL);
    assert((uint32_t)rw_destroy(NULL) == ERR_EINVAL);
    assert(rw_destroy(&lock) == 0);

    assert(rw_init(&lock, NULL, "life") == 0);
    assert((uint32_t)rw_unlock(&lock) == ERR_EPERM);

    /* Read hold: upgrade must fail with EDEADLK / EBUSY, destroy with EBUSY. */
    assert(rw_read(&lock) == 0);
    assert((uint32_t)rw_write(&lock) == ERR_EDEADLK);
    assert((uint32_t)rw_trywrite(&lock) == ERR_EBUSY);
    assert((uint32_t)rw_destroy(&lock) == ERR_EBUSY);
    assert(rw_unlock(&lock) == 0);
    assert((uint32_t)rw_unlock(&lock) == ERR_EPERM);

    /* Write hold: re-entry and read must fail with EDEADLK / EBUSY, destroy with EBUSY. */
    assert(rw_write(&lock) == 0);
    assert((uint32_t)rw_write(&lock) == ERR_EDEADLK);
    assert((uint32_t)rw_read(&lock) == ERR_EDEADLK);
    assert((uint32_t)rw_trywrite(&lock) == ERR_EBUSY);
    assert((uint32_t)rw_tryread(&lock) == ERR_EBUSY);
    assert((uint32_t)rw_destroy(&lock) == ERR_EBUSY);
    assert(rw_unlock(&lock) == 0);
    assert((uint32_t)rw_unlock(&lock) == ERR_EPERM);

    assert(rw_destroy(&lock) == 0);
    assert((uint32_t)rw_read(&lock) == ERR_EINVAL);
    assert((uint32_t)rw_write(&lock) == ERR_EINVAL);
    assert((uint32_t)rw_unlock(&lock) == ERR_EINVAL);
    assert((uint32_t)rw_destroy(&lock) == ERR_EINVAL);

    /* Bogus non-pool handle pointer must fail with EINVAL without dereferencing. */
    lock = (Rwlock *)(uintptr_t)0xdead;
    assert((uint32_t)rw_tryread(&lock) == ERR_EINVAL);
    assert((uint32_t)rw_unlock(&lock) == ERR_EINVAL);
}

typedef struct {
    Rwlock **lock;
    _Atomic int started;
    _Atomic int acquired;
    int32_t result;
} WaitCtx;

static void *blocked_writer(void *arg) {
    WaitCtx *ctx = arg;
    atomic_store_explicit(&ctx->started, 1, memory_order_release);
    ctx->result = rw_write(ctx->lock);
    atomic_store_explicit(&ctx->acquired, 1, memory_order_release);
    if (ctx->result == 0) assert(rw_unlock(ctx->lock) == 0);
    return NULL;
}

static void *nonholder_unlocker(void *arg) {
    WaitCtx *ctx = arg;
    ctx->result = rw_unlock(ctx->lock);
    return NULL;
}

static void *timed_reader(void *arg) {
    WaitCtx *ctx = arg;
    GuestTime bad = {0, 1000000000};
    assert((uint32_t)rw_timedread(ctx->lock, &bad) == ERR_EINVAL);
    GuestTime dl = realtime_after_ms(30);
    ctx->result = rw_timedread(ctx->lock, &dl);
    return NULL;
}

static void *timed_writer(void *arg) {
    WaitCtx *ctx = arg;
    GuestTime bad = {0, -1};
    assert((uint32_t)rw_timedwrite(ctx->lock, &bad) == ERR_EINVAL);
    GuestTime dl = realtime_after_ms(30);
    ctx->result = rw_timedwrite(ctx->lock, &dl);
    return NULL;
}

static void recursive_and_timed(void) {
    Rwlock *lock = NULL;
    assert(rw_init(&lock, NULL, "rec") == 0);
    assert(rw_read(&lock) == 0);

    /* Non-holder unlock returns EPERM. */
    WaitCtx uctx = {.lock = &lock};
    pthread_t ut;
    assert(pthread_create(&ut, NULL, nonholder_unlocker, &uctx) == 0);
    assert(pthread_join(ut, NULL) == 0);
    assert((uint32_t)uctx.result == ERR_EPERM);

    /* Writer blocks while reader holds; recursive reads MUST succeed even with writer waiting. */
    WaitCtx wctx = {.lock = &lock};
    atomic_init(&wctx.started, 0);
    atomic_init(&wctx.acquired, 0);
    pthread_t wt;
    assert(pthread_create(&wt, NULL, blocked_writer, &wctx) == 0);
    while (!atomic_load_explicit(&wctx.started, memory_order_acquire)) {}
    sleep_ms(20);
    assert(atomic_load_explicit(&wctx.acquired, memory_order_acquire) == 0);

    assert(rw_read(&lock) == 0);
    assert(rw_read(&lock) == 0);
    assert(rw_unlock(&lock) == 0);
    assert(rw_unlock(&lock) == 0);
    sleep_ms(10);
    assert(atomic_load_explicit(&wctx.acquired, memory_order_acquire) == 0);

    /* Timed write times out while reader holds. */
    WaitCtx twctx = {.lock = &lock};
    pthread_t twt;
    assert(pthread_create(&twt, NULL, timed_writer, &twctx) == 0);
    assert(pthread_join(twt, NULL) == 0);
    assert((uint32_t)twctx.result == ERR_ETIMEDOUT);

    /* Final unlock releases waiting writer. */
    assert(rw_unlock(&lock) == 0);
    assert(pthread_join(wt, NULL) == 0);
    assert(wctx.result == 0);

    /* Timed read times out while writer holds. */
    assert(rw_write(&lock) == 0);
    WaitCtx trctx = {.lock = &lock};
    pthread_t trt;
    assert(pthread_create(&trt, NULL, timed_reader, &trctx) == 0);
    assert(pthread_join(trt, NULL) == 0);
    assert((uint32_t)trctx.result == ERR_ETIMEDOUT);
    assert(rw_unlock(&lock) == 0);

    /* Clean destroy. */
    assert(rw_destroy(&lock) == 0);
}

static void overflow_tls_readers(void) {
    /* Hold 16 distinct rwlocks simultaneously to exercise heap overflow beyond 8 inline slots. */
    enum { N = 16 };
    Rwlock *locks[N] = {0};
    for (int i = 0; i < N; ++i) assert(rw_init(&locks[i], NULL, "ovf") == 0);
    for (int i = 0; i < N; ++i) assert(rw_read(&locks[i]) == 0);
    for (int i = 0; i < N; ++i) assert((uint32_t)rw_write(&locks[i]) == ERR_EDEADLK);
    for (int i = N - 1; i >= 0; --i) assert(rw_unlock(&locks[i]) == 0);
    for (int i = 0; i < N; ++i) assert(rw_destroy(&locks[i]) == 0);
}

typedef struct {
    Rwlock *static_lock;
    _Atomic int go;
    uint64_t a, b;
    _Atomic int stop;
    _Atomic uint64_t reads_done;
    _Atomic uint64_t writes_done;
} StormCtx;

static void *static_init_racer(void *arg) {
    StormCtx *ctx = arg;
    while (!atomic_load_explicit(&ctx->go, memory_order_acquire)) {}
    for (int i = 0; i < 200; ++i) {
        assert(rw_read(&ctx->static_lock) == 0);
        assert(rw_unlock(&ctx->static_lock) == 0);
    }
    return NULL;
}

static void *storm_reader(void *arg) {
    StormCtx *ctx = arg;
    uint64_t count = 0;
    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire)) {
        assert(rw_read(&ctx->static_lock) == 0);
        const uint64_t va = ctx->a;
        const uint64_t vb = ctx->b;
        assert(va == vb);
        assert(rw_unlock(&ctx->static_lock) == 0);
        ++count;
    }
    atomic_fetch_add_explicit(&ctx->reads_done, count, memory_order_relaxed);
    return NULL;
}

static void *storm_writer(void *arg) {
    StormCtx *ctx = arg;
    for (int i = 0; i < 400; ++i) {
        assert(rw_write(&ctx->static_lock) == 0);
        const uint64_t next = ctx->a + 1;
        ctx->a = next;
        ctx->b = next;
        assert(rw_unlock(&ctx->static_lock) == 0);
        atomic_fetch_add_explicit(&ctx->writes_done, 1, memory_order_relaxed);
    }
    return NULL;
}

static void static_init_and_storm(void) {
    StormCtx ctx = {0};
    atomic_init(&ctx.go, 0);
    atomic_init(&ctx.stop, 0);
    atomic_init(&ctx.reads_done, 0);
    atomic_init(&ctx.writes_done, 0);

    pthread_t racers[8];
    for (int i = 0; i < 8; ++i)
        assert(pthread_create(&racers[i], NULL, static_init_racer, &ctx) == 0);
    atomic_store_explicit(&ctx.go, 1, memory_order_release);
    for (int i = 0; i < 8; ++i) assert(pthread_join(racers[i], NULL) == 0);
    assert(ctx.static_lock != NULL);

    /* 8-thread storm: 6 concurrent readers + 2 interleaving writers. */
    pthread_t readers[6], writers[2];
    for (int i = 0; i < 6; ++i)
        assert(pthread_create(&readers[i], NULL, storm_reader, &ctx) == 0);
    for (int i = 0; i < 2; ++i)
        assert(pthread_create(&writers[i], NULL, storm_writer, &ctx) == 0);
    for (int i = 0; i < 2; ++i) assert(pthread_join(writers[i], NULL) == 0);
    atomic_store_explicit(&ctx.stop, 1, memory_order_release);
    for (int i = 0; i < 6; ++i) assert(pthread_join(readers[i], NULL) == 0);
    assert(atomic_load(&ctx.writes_done) == 800);
    assert(ctx.a == 800 && ctx.b == 800);
    assert(atomic_load(&ctx.reads_done) > 0);
    assert(rw_destroy(&ctx.static_lock) == 0);
}

typedef struct {
    Rwlock *lock;
    _Atomic int w_entered;
    _Atomic int r2_entered;
    _Atomic int w_done;
    _Atomic int r2_done;
} BehindCtx;

static void *behind_writer(void *arg) {
    BehindCtx *c = arg;
    atomic_store_explicit(&c->w_entered, 1, memory_order_release);
    assert(rw_write(&c->lock) == 0);
    struct timespec ts = {0, 10000000};
    nanosleep(&ts, NULL);
    assert(rw_unlock(&c->lock) == 0);
    atomic_store_explicit(&c->w_done, 1, memory_order_release);
    return NULL;
}

static void *behind_reader(void *arg) {
    BehindCtx *c = arg;
    atomic_store_explicit(&c->r2_entered, 1, memory_order_release);
    assert(rw_read(&c->lock) == 0);
    atomic_store_explicit(&c->r2_done, 1, memory_order_release);
    assert(rw_unlock(&c->lock) == 0);
    return NULL;
}

static void reader_behind_waiting_writer(void) {
    BehindCtx c = {0};
    atomic_init(&c.w_entered, 0);
    atomic_init(&c.r2_entered, 0);
    atomic_init(&c.w_done, 0);
    atomic_init(&c.r2_done, 0);
    assert(rw_init(&c.lock, NULL, "behind") == 0);
    /* R1 holds the lock. */
    assert(rw_read(&c.lock) == 0);
    pthread_t wt, rt;
    assert(pthread_create(&wt, NULL, behind_writer, &c) == 0);
    while (!atomic_load_explicit(&c.w_entered, memory_order_acquire)) {}
    struct timespec ts = {0, 15000000};
    nanosleep(&ts, NULL);
    /* Non-recursive R2 queues behind waiting writer W1 while R1 still holds the lock. */
    assert(pthread_create(&rt, NULL, behind_reader, &c) == 0);
    while (!atomic_load_explicit(&c.r2_entered, memory_order_acquire)) {}
    nanosleep(&ts, NULL);
    assert(atomic_load_explicit(&c.r2_done, memory_order_acquire) == 0);
    /* R1 unlocks -> W1 acquires & releases -> R2 must wake and never deadlock. */
    assert(rw_unlock(&c.lock) == 0);
    assert(pthread_join(wt, NULL) == 0);
    assert(pthread_join(rt, NULL) == 0);
    assert(atomic_load_explicit(&c.w_done, memory_order_acquire) == 1);
    assert(atomic_load_explicit(&c.r2_done, memory_order_acquire) == 1);
    assert(rw_destroy(&c.lock) == 0);
}

int main(void) {
    setup();
    lifecycle_and_errors();
    recursive_and_timed();
    overflow_tls_readers();
    reader_behind_waiting_writer();
    static_init_and_storm();
    puts("PASS: rwlock contracts");
    return 0;
}
