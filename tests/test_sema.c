#define _GNU_SOURCE
#include "runtime.h"
#include <stdlib.h>

/* The settings menu of the GPU library restarts through probe.c, which tests do not link. */
void runtime_restart(void) { abort(); }
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <limits.h>
typedef int32_t (ABI *Create)(uint32_t *,const char *,uint32_t,int32_t,int32_t,const void *);
typedef int32_t (ABI *CountOp)(uint32_t,int32_t);
typedef int32_t (ABI *Wait)(uint32_t,int32_t,uint32_t *);
typedef int32_t (ABI *Delete)(uint32_t);
typedef int32_t (ABI *Cancel)(uint32_t,int32_t,int32_t *);
#define GET(t,n) ((t)runtime_resolve(n,0))
static Create create;
static CountOp poll_sem,signal_sem;
static Wait wait_sem;
static Delete delete_sem;
static Cancel cancel_sem;
static void setup(void) {
    runtime_start(1);
    create=GET(Create,"188x57JYp0g#p#J");
    poll_sem=GET(CountOp,"12wOHk8ywb0#p#J");
    signal_sem=GET(CountOp,"4czppHBiriw#p#J");
    wait_sem=GET(Wait,"Zxa0VhQVTsk#p#J");
    delete_sem=GET(Delete,"R1Jvn8bSCW8#p#J");
    cancel_sem=GET(Cancel,"4DM06U2BNEY#p#J");
    assert(create && poll_sem && signal_sem && wait_sem && delete_sem && cancel_sem);
    assert(!runtime_resolve("188x57JYp0g#I#J",0));
    assert(!runtime_resolve("188x57JYp0g#p#J",1));
}
static void lifecycle(void) {
    struct { uint32_t handle,canary; } s={0,0xdeadbeef};
    assert((uint32_t)create(NULL,"test",1,0,1,NULL)==0x80020016);
    assert((uint32_t)create(&s.handle,"test",1,2,1,NULL)==0x80020016);
    assert(create(&s.handle,"test",2,2,3,NULL)==0 && s.canary==0xdeadbeef);
    uint32_t old=s.handle,timeout=1000000;
    assert(wait_sem(s.handle,2,&timeout)==0 && timeout==1000000);
    assert((uint32_t)poll_sem(s.handle,1)==0x80020010);
    timeout=0;
    assert((uint32_t)wait_sem(s.handle,1,&timeout)==0x8002003c);
    assert((uint32_t)signal_sem(s.handle,4)==0x80020016);
    assert((uint32_t)poll_sem(s.handle,0)==0x80020016);
    assert((uint32_t)signal_sem(s.handle,-1)==0x80020016);
    assert(signal_sem(s.handle,3)==0);
    assert((uint32_t)signal_sem(s.handle,INT_MAX)==0x80020016);
    assert(poll_sem(s.handle,3)==0);
    int32_t n=-1;
    assert(cancel_sem(s.handle,-1,&n)==0 && n==0);
    assert(poll_sem(s.handle,2)==0);
    assert(delete_sem(s.handle)==0);
    assert((uint32_t)delete_sem(s.handle)==0x80020003);
    assert((uint32_t)signal_sem(s.handle,1)==0x80020003);
    assert(create(&s.handle,"test",1,0,1,NULL)==0 && s.handle!=old);
    assert((uint32_t)poll_sem(old,1)==0x80020003);
    timeout=1000;
    assert((uint32_t)wait_sem(s.handle,1,&timeout)==0x8002003c && timeout==0);
    assert(runtime_sema_waiters(s.handle)==0);
    assert(signal_sem(s.handle,1)==0 && poll_sem(s.handle,1)==0);
    assert(delete_sem(s.handle)==0);
    /* IDs < SEMA_SLOTS (2048) have generation 0 and must always be rejected with ESRCH. */
    const uint32_t bad_ids[]={0,1,42,2047};
    for (size_t i=0;i<sizeof(bad_ids)/sizeof(bad_ids[0]);++i) {
        int32_t waiters=0;
        assert((uint32_t)poll_sem(bad_ids[i],1)==0x80020003);
        assert((uint32_t)wait_sem(bad_ids[i],1,NULL)==0x80020003);
        assert((uint32_t)signal_sem(bad_ids[i],1)==0x80020003);
        assert((uint32_t)cancel_sem(bad_ids[i],0,&waiters)==0x80020003);
        assert((uint32_t)delete_sem(bad_ids[i])==0x80020003);
    }
    /* Uncontended fast-path wait/signal/poll + overflow check. */
    uint32_t fast_id=0;
    assert(create(&fast_id,"fast",1,10,10,NULL)==0);
    for (int i=0;i<5000;++i) {
        assert(wait_sem(fast_id,1,NULL)==0);
        assert(poll_sem(fast_id,1)==0);
        assert(signal_sem(fast_id,2)==0);
    }
    assert((uint32_t)signal_sem(fast_id,1)==0x80020016);
    assert((uint32_t)signal_sem(fast_id,INT_MAX)==0x80020016);
    assert(poll_sem(fast_id,10)==0);
    assert((uint32_t)poll_sem(fast_id,1)==0x80020010);
    assert(delete_sem(fast_id)==0);
}
typedef struct { uint32_t id; int32_t need,result; uint32_t timeout; } Task;
static void *waiter(void *p) { Task *t=p; t->result=wait_sem(t->id,t->need,&t->timeout); return NULL; }
static void enrolled(uint32_t id,unsigned count) {
    const struct timespec nap={0,1000000};
    for (int i=0;i<2000;++i) {
        if (runtime_sema_waiters(id)==count) return;
        nanosleep(&nap,NULL);
    }
    assert(!"waiter enrollment timed out");
}
static void concurrency(void) {
    uint32_t id;
    assert(create(&id,"fifo",1,0,3,NULL)==0);
    Task a={id,1,99,5000000},b={id,1,99,5000000};
    pthread_t first,second;
    assert(pthread_create(&first,NULL,waiter,&a)==0); enrolled(id,1);
    assert(pthread_create(&second,NULL,waiter,&b)==0); enrolled(id,2);
    assert(signal_sem(id,1)==0);
    assert(pthread_join(first,NULL)==0 && a.result==0 && a.timeout<=5000000);
    assert(runtime_sema_waiters(id)==1 && (uint32_t)poll_sem(id,1)==0x80020010);
    assert(signal_sem(id,1)==0);
    assert(pthread_join(second,NULL)==0 && b.result==0);
    /* A request that fits can pass an earlier larger request, matching the
       researched kernel semaphore model. No tokens are partially consumed. */
    a=(Task){id,2,99,5000000}; b=(Task){id,1,99,5000000};
    assert(pthread_create(&first,NULL,waiter,&a)==0); enrolled(id,1);
    assert(pthread_create(&second,NULL,waiter,&b)==0); enrolled(id,2);
    assert(signal_sem(id,1)==0);
    assert(pthread_join(second,NULL)==0 && b.result==0);
    assert(runtime_sema_waiters(id)==1);
    assert(signal_sem(id,2)==0);
    assert(pthread_join(first,NULL)==0 && a.result==0);
    assert(delete_sem(id)==0);
}
static void cancellation(void) {
    uint32_t id;
    assert(create(&id,"cancel",1,0,2,NULL)==0);
    Task a={id,1,99,5000000},b={id,1,99,5000000};
    pthread_t first,second;
    assert(pthread_create(&first,NULL,waiter,&a)==0); enrolled(id,1);
    assert(pthread_create(&second,NULL,waiter,&b)==0); enrolled(id,2);
    int32_t n=-1;
    assert(cancel_sem(id,1,&n)==0 && n==2);
    assert(pthread_join(first,NULL)==0 && (uint32_t)a.result==0x80020055);
    assert(pthread_join(second,NULL)==0 && (uint32_t)b.result==0x80020055);
    assert(a.timeout==0 && b.timeout==0 && poll_sem(id,1)==0);
    a=(Task){id,1,99,5000000}; b=(Task){id,1,99,5000000};
    assert(pthread_create(&first,NULL,waiter,&a)==0); enrolled(id,1);
    assert(pthread_create(&second,NULL,waiter,&b)==0); enrolled(id,2);
    assert(delete_sem(id)==0);
    assert(pthread_join(first,NULL)==0 && (uint32_t)a.result==0x8002000d);
    assert(pthread_join(second,NULL)==0 && (uint32_t)b.result==0x8002000d);
    assert((uint32_t)poll_sem(id,1)==0x80020003);
}
typedef struct {
    _Atomic uint32_t id;
    _Atomic int stop;
    _Atomic int completed;
} RaceCtx;
static void *fast_slow_waiter(void *arg) {
    RaceCtx *ctx=arg;
    uint32_t id=atomic_load_explicit(&ctx->id,memory_order_acquire);
    for (int i=0;i<2000;++i) {
        uint32_t t=1000000;
        int32_t r=wait_sem(id,1,&t);
        assert(r==0);
    }
    atomic_fetch_add_explicit(&ctx->completed,1,memory_order_relaxed);
    return NULL;
}
static void *fast_slow_signaler(void *arg) {
    RaceCtx *ctx=arg;
    uint32_t id=atomic_load_explicit(&ctx->id,memory_order_acquire);
    for (int i=0;i<2000;++i) {
        while (signal_sem(id,1)!=0) { /* retry if temporarily at max */ }
    }
    return NULL;
}
static void *race_hammer(void *arg) {
    RaceCtx *ctx=arg;
    while (!atomic_load_explicit(&ctx->stop,memory_order_acquire)) {
        uint32_t id=atomic_load_explicit(&ctx->id,memory_order_acquire);
        if (!id) continue;
        uint32_t r=(uint32_t)signal_sem(id,1);
        assert(r==0 || r==0x80020003 || r==0x80020016);
        r=(uint32_t)poll_sem(id,1);
        assert(r==0 || r==0x80020003 || r==0x80020010);
        uint32_t t=2000;
        r=(uint32_t)wait_sem(id,1,&t);
        assert(r==0 || r==0x80020003 || r==0x8002000d || r==0x8002003c || r==0x80020055);
    }
    return NULL;
}
static void fast_slow_stress(void) {
    /* Concurrent fast/slow handoff: zero lost wakeups. */
    uint32_t id=0;
    assert(create(&id,"handoff",1,0,64,NULL)==0);
    RaceCtx ctx;
    atomic_init(&ctx.id,id);
    atomic_init(&ctx.stop,0);
    atomic_init(&ctx.completed,0);
    pthread_t w[2],s[2];
    for (int i=0;i<2;++i) assert(pthread_create(&w[i],NULL,fast_slow_waiter,&ctx)==0);
    for (int i=0;i<2;++i) assert(pthread_create(&s[i],NULL,fast_slow_signaler,&ctx)==0);
    for (int i=0;i<2;++i) assert(pthread_join(s[i],NULL)==0);
    for (int i=0;i<2;++i) assert(pthread_join(w[i],NULL)==0);
    assert(atomic_load(&ctx.completed)==2);
    assert((uint32_t)poll_sem(id,1)==0x80020010);
    assert(delete_sem(id)==0);

    /* sem_cancel / sem_delete racing with concurrent fast-path callers. */
    atomic_store(&ctx.id,0);
    pthread_t h[3];
    for (int i=0;i<3;++i) assert(pthread_create(&h[i],NULL,race_hammer,&ctx)==0);
    for (int round=0;round<24;++round) {
        uint32_t rid=0;
        assert(create(&rid,"race",1,0,4,NULL)==0);
        atomic_store_explicit(&ctx.id,rid,memory_order_release);
        const struct timespec nap={0,500000};
        nanosleep(&nap,NULL);
        int32_t woken=0;
        assert(cancel_sem(rid,2,&woken)==0);
        nanosleep(&nap,NULL);
        atomic_store_explicit(&ctx.id,0,memory_order_release);
        assert(delete_sem(rid)==0);
    }
    atomic_store_explicit(&ctx.stop,1,memory_order_release);
    for (int i=0;i<3;++i) assert(pthread_join(h[i],NULL)==0);

    /* 8-thread producer/consumer contention storm (4 producers + 4 consumers). */
    enum { STORM_PRODS = 4, STORM_CONS = 4 };
    uint32_t storm_id=0;
    assert(create(&storm_id,"storm",1,0,32,NULL)==0);
    RaceCtx sctx;
    atomic_init(&sctx.id,storm_id);
    atomic_init(&sctx.stop,0);
    atomic_init(&sctx.completed,0);
    pthread_t prods[STORM_PRODS], cons[STORM_CONS];
    for (int i=0;i<STORM_CONS;++i) assert(pthread_create(&cons[i],NULL,fast_slow_waiter,&sctx)==0);
    for (int i=0;i<STORM_PRODS;++i) assert(pthread_create(&prods[i],NULL,fast_slow_signaler,&sctx)==0);
    for (int i=0;i<STORM_PRODS;++i) assert(pthread_join(prods[i],NULL)==0);
    for (int i=0;i<STORM_CONS;++i) assert(pthread_join(cons[i],NULL)==0);
    assert(atomic_load(&sctx.completed)==STORM_CONS);
    assert((uint32_t)poll_sem(storm_id,1)==0x80020010);
    assert(delete_sem(storm_id)==0);

    /* 8-thread storm racing with sem_cancel and sem_delete. */
    atomic_store(&ctx.id,0);
    atomic_store(&ctx.stop,0);
    pthread_t storm_h[8];
    for (int i=0;i<8;++i) assert(pthread_create(&storm_h[i],NULL,race_hammer,&ctx)==0);
    for (int round=0;round<24;++round) {
        uint32_t rid=0;
        assert(create(&rid,"storm_race",1,0,4,NULL)==0);
        atomic_store_explicit(&ctx.id,rid,memory_order_release);
        const struct timespec nap={0,400000};
        nanosleep(&nap,NULL);
        int32_t woken=0;
        assert(cancel_sem(rid,2,&woken)==0);
        nanosleep(&nap,NULL);
        atomic_store_explicit(&ctx.id,0,memory_order_release);
        assert(delete_sem(rid)==0);
    }
    atomic_store_explicit(&ctx.stop,1,memory_order_release);
    for (int i=0;i<8;++i) assert(pthread_join(storm_h[i],NULL)==0);
}
/* Strict 2-waiter / 1-signaler exact-token handoff regression test.
 * Catches lost wakeups when a waiter slips in between unlock and signal on a shared condvar. */
typedef struct {
    uint32_t id;
    int per_waiter;
    _Atomic int done_waiters;
    _Atomic int timeouts;
} HandoffCtx;
static void *handoff_waiter(void *arg) {
    HandoffCtx *c=arg;
    for (int i=0;i<c->per_waiter;++i) {
        uint32_t t=1000000;
        int32_t r=wait_sem(c->id,1,&t);
        if (r!=0) {
            atomic_fetch_add_explicit(&c->timeouts,1,memory_order_relaxed);
            assert(r==0);
        }
    }
    atomic_fetch_add_explicit(&c->done_waiters,1,memory_order_release);
    return NULL;
}
static void lost_wakeup_regression(void) {
    enum { WAITERS = 2, PER_WAITER = 1000, TOTAL = WAITERS * PER_WAITER };
    uint32_t id=0;
    assert(create(&id,"handoff",1,0,TOTAL,NULL)==0);
    HandoffCtx c={.id=id,.per_waiter=PER_WAITER};
    atomic_init(&c.done_waiters,0);
    atomic_init(&c.timeouts,0);
    pthread_t w[WAITERS];
    for (int i=0;i<WAITERS;++i) assert(pthread_create(&w[i],NULL,handoff_waiter,&c)==0);
    for (int i=0;i<TOTAL;++i) {
        assert(signal_sem(id,1)==0);
        if ((i & 7)==0) sched_yield();
    }
    for (int i=0;i<WAITERS;++i) assert(pthread_join(w[i],NULL)==0);
    assert(atomic_load(&c.done_waiters)==WAITERS);
    assert(atomic_load(&c.timeouts)==0);
    assert((uint32_t)poll_sem(id,1)==0x80020010);
    assert(delete_sem(id)==0);
}
int main(int argc,char **argv) {
    setup();
    if (argc>1 && !strcmp(argv[1],"--priority")) {
        /* Priority semaphores block and are woken in FIFO order. */
        uint32_t id; assert(create(&id,"priority",2,0,1,NULL)==0);
        Task a={id,1,99,5000000}; pthread_t t;
        assert(pthread_create(&t,NULL,waiter,&a)==0); enrolled(id,1);
        assert(signal_sem(id,1)==0);
        assert(pthread_join(t,NULL)==0 && a.result==0);
        puts("PASS: priority semaphore wait"); return 0;
    }
    if (argc>1 && !strcmp(argv[1],"--concurrency")) concurrency();
    else if (argc>1 && !strcmp(argv[1],"--cancel-delete")) cancellation();
    else { lifecycle(); fast_slow_stress(); lost_wakeup_regression(); }
    puts("PASS: semaphore contracts");
    return 0;
}
