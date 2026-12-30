#define _GNU_SOURCE
#include "runtime.h"
#include <stdlib.h>

/* The settings menu of the GPU library restarts through probe.c, which tests do not link. */
void runtime_restart(void) { abort(); }
#include <assert.h>
#include <math.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include "gpu/bbgpu.h"

/* The game's notice queue (libbbgpu) is replaced here to record which unlocks reach it. */
static int notified[64], notified_count;
void bbgpu_trophy_notification(const char *title,int id) {
    (void)title;
    if (notified_count<64) notified[notified_count++]=id;
}

typedef int (ABI *Register)(GuestCallback);
typedef int (ABI *RegisterCxa)(void (ABI *)(void *), void *, void *);
typedef int (ABI *Acquire)(uint64_t *);
typedef void (ABI *Guard)(uint64_t *);
typedef int32_t (ABI *AttrInit)(void **);
typedef int32_t (ABI *AttrType)(void **, int);
typedef int32_t (ABI *MutexInit)(void **, void **, const char *);
typedef int32_t (ABI *HandleOp)(void **);
typedef int32_t (ABI *Allocate)(int64_t, int64_t, uint64_t, uint64_t, int, int64_t *);
typedef int32_t (ABI *Map)(void **, uint64_t, int, int, int64_t, uint64_t);
typedef int32_t (ABI *Unmap)(void *, uint64_t);
typedef int32_t (ABI *Release)(uint64_t, uint64_t);
#define GET(type, name) ((type)runtime_resolve(name, 0))
typedef void *(ABI *TlsAddress)(const uint64_t *);
typedef void *(ABI *ThreadSelf)(void);
typedef int32_t (ABI *ThreadGetAttr)(void *,void **);
typedef int32_t (ABI *ThreadAffinity)(void **,uint64_t *);
static void *main_identity;
static void *tls_worker(void *unused) {
    (void)unused;
    const uint64_t index[]={2,0};
    unsigned char *p=GET(TlsAddress,"vNe1w4diLCs#p#J")(index);
    assert(p[0]==42 && p[1]==17 && p[31]==0);
    p[0]=99;
    assert(GET(ThreadSelf,"aI+OeCz8xrQ#p#J")()!=main_identity);
    return NULL;
}
static void libc_support(void) {
    static const unsigned char initial[]={42,17};
    runtime_set_libc_tls(initial,sizeof(initial),32);
    const uint64_t index[]={2,0}, last[]={2,31};
    TlsAddress tls=GET(TlsAddress,"vNe1w4diLCs#p#J");
    unsigned char *p=tls(index);
    assert(p[0]==42 && p[1]==17 && p[2]==0 && p[31]==0);
    assert(tls(last)==p+31 && tls(index)==p);
    p[0]=23;
    main_identity=GET(ThreadSelf,"aI+OeCz8xrQ#p#J")();
    pthread_t worker;
    assert(pthread_create(&worker,NULL,tls_worker,NULL)==0);
    assert(pthread_join(worker,NULL)==0);
    assert(p[0]==23 && initial[0]==42);
    void *attr=NULL;
    AttrInit init=GET(AttrInit,"nsYoNRywwNg#p#J");
    ThreadGetAttr get=GET(ThreadGetAttr,"x1X76arYMxU#p#J");
    ThreadAffinity affinity=GET(ThreadAffinity,"8+s5BzZjxSg#p#J");
    HandleOp destroy=GET(HandleOp,"62KCwEMmzcM#p#J");
    uint64_t mask=0;
    assert((uint32_t)init(NULL)==0x80020016);
    assert(init(&attr)==0 && get(main_identity,&attr)==0);
    assert(affinity(&attr,&mask)==0 && mask==0x7f);
    assert((uint32_t)get(&mask,&attr)==0x80020003);
    assert((uint32_t)affinity(&attr,NULL)==0x80020016);
    assert(destroy(&attr)==0 && !attr);
    assert((uint32_t)affinity(&attr,&mask)==0x80020016);
    uint64_t param[8]={64};
    runtime_set_procparam(param);
    assert(GET(ThreadSelf,"959qrazPIrg#p#J")()==param);
    typedef void (ABI *SetHeap)(void **);
    void *heap[10]={0};
    GET(SetHeap,"p5EcQeEeJAE#p#J")(heap);
    assert(runtime_application_heap_api()==heap);
    GET(SetHeap,"p5EcQeEeJAE#p#J")(NULL);
    assert(runtime_application_heap_api()==NULL);
    runtime_set_procparam(NULL);
}
static int order[512], count;
static Register register_plain;
static ABI void first(void) { order[count++]=1; }
static ABI void second(void) { order[count++]=2; }
static ABI void with_arg(void *p) { order[count++]=(int)(uintptr_t)p; }
static ABI void add_handler(void) { order[count++]=4; assert(register_plain(first)==0); }

static void exit_handlers(void) {
    register_plain=GET(Register,"8G2LB+A3rzg#q#q");
    RegisterCxa cxa=GET(RegisterCxa,"tsvEmnenz48#q#q");
    assert(register_plain && cxa);
    assert(register_plain(first)==0);
    assert(cxa(with_arg,(void *)3,(void *)11)==0);
    assert(register_plain(second)==0);
    runtime_finalize((void *)11);
    assert(count==1 && order[0]==3);
    runtime_finalize((void *)11); assert(count==1);
    runtime_finalize(NULL);
    assert(count==3 && order[1]==2 && order[2]==1);
    runtime_finalize(NULL); assert(count==3);
    assert(register_plain(add_handler)==0);
    runtime_finalize(NULL);
    assert(count==5 && order[3]==4 && order[4]==1);
    /* Exercise reallocating the registry and strict LIFO ordering. */
    count=0;
    for (uintptr_t i=0; i<200; ++i) assert(cxa(with_arg,(void *)i,(void *)12)==0);
    runtime_finalize((void *)12);
    assert(count==200);
    for (int i=0; i<200; ++i) assert(order[i]==199-i);
}
static void guards(void) {
    uint64_t state=0;
    Acquire acquire=GET(Acquire,"3GPpjQdAMTw#q#q");
    Guard release=GET(Guard,"9rAeANT2tyE#q#q"), abort_guard=GET(Guard,"2emaaluWzUw#q#q");
    assert(acquire(&state)==1 && state==(UINT64_C(1)<<32));
    abort_guard(&state); assert(state==0);
    assert(acquire(&state)==1);
    release(&state); assert(state==1);
    assert(acquire(&state)==0);
}
static void mutexes(void) {
    AttrInit attr_init=GET(AttrInit,"F8bUHwAG284#p#J");
    AttrType type=GET(AttrType,"iMp8QpE+XO4#p#J");
    HandleOp attr_destroy=GET(HandleOp,"smWEktiyyG0#p#J");
    MutexInit init=GET(MutexInit,"cmo1RIYva9o#p#J");
    HandleOp lock=GET(HandleOp,"9UK1vLZQft4#p#J"), unlock=GET(HandleOp,"tn3VlD0hG60#p#J");
    HandleOp trylock=GET(HandleOp,"upoVrzMHFeE#p#J"), destroy=GET(HandleOp,"2Of0f+3mhhE#p#J");
    void *attr=NULL, *mutex=NULL;
    assert((uint32_t)attr_init(NULL)==0x80020016);
    assert(attr_init(&attr)==0);
    assert((uint32_t)type(&attr,99)==0x80020016);
    assert(type(&attr,2)==0 && init(&mutex,&attr,"recursive-test")==0);
    assert(attr_destroy(&attr)==0 && attr==NULL);
    assert(lock(&mutex)==0 && trylock(&mutex)==0);
    assert((uint32_t)destroy(&mutex)==0x80020010);
    assert(unlock(&mutex)==0 && unlock(&mutex)==0 && destroy(&mutex)==0);
    assert((uint32_t)lock(&mutex)==0x80020016);
    mutex=NULL;
    assert(lock(&mutex)==0); /* static initialization */
    assert((uint32_t)lock(&mutex)==0x8002000b);
    assert((uint32_t)trylock(&mutex)==0x80020010);
    assert(unlock(&mutex)==0 && destroy(&mutex)==0);
}
static void conditions(void) {
    typedef int32_t (ABI *CondInit)(void **, void **, const char *);
    CondInit init=GET(CondInit,"2Tb92quprl0#p#J");
    HandleOp signal=GET(HandleOp,"kDh-NfxgMtE#p#J");
    HandleOp destroy=GET(HandleOp,"g+PZd2hiacg#p#J");
    void *cond=NULL;
    assert(init(&cond,NULL,"retirement-test")==0);
    assert(signal(&cond)==0);
    assert(destroy(&cond)==0);
    assert((uint32_t)signal(&cond)==0x80020016);
    assert((uint32_t)destroy(&cond)==0x80020016);
}
static void posix_mutexes(void) {
    AttrInit init=GET(AttrInit,"dQHWEsJtoE4#I#J");
    AttrType type=GET(AttrType,"mDmgMOGVUqg#I#J");
    HandleOp destroy_attr=GET(HandleOp,"HF7lK46xzjY#I#J");
    typedef int32_t (ABI *PosixInit)(void **,void **);
    PosixInit mutex_init=GET(PosixInit,"ttHNfU+qDBU#I#J");
    HandleOp lock=GET(HandleOp,"7H0iTOciTLo#I#J");
    HandleOp unlock=GET(HandleOp,"2Z+PpY6CaJg#I#J");
    HandleOp trylock=GET(HandleOp,"K-jXhbt2gn4#I#J");
    HandleOp destroy=GET(HandleOp,"ltCfaGr2JGE#I#J");
    void *a=NULL,*m=NULL;
    assert(init(NULL)==22 && init(&a)==0);
    assert(type(&a,99)==22 && type(&a,2)==0);
    assert(mutex_init(&m,&a)==0 && destroy_attr(&a)==0);
    assert(lock(&m)==0 && trylock(&m)==0 && destroy(&m)==16);
    assert(unlock(&m)==0 && unlock(&m)==0 && destroy(&m)==0);
    m=NULL;
    assert(lock(&m)==0 && lock(&m)==11 && trylock(&m)==16);
    assert(unlock(&m)==0 && destroy(&m)==0);
    assert(!runtime_resolve("dQHWEsJtoE4#q#q",0));
}
typedef struct {
    void *mutex;
    void *cond;
    pthread_mutex_t sync_m;
    pthread_cond_t sync_c;
    int stage;
    HandleOp lock, unlock, destroy, signal;
} MutexCrossCtx;
static void *mutex_holder_worker(void *arg) {
    MutexCrossCtx *ctx = arg;
    assert(ctx->lock(&ctx->mutex) == 0);
    pthread_mutex_lock(&ctx->sync_m);
    ctx->stage = 1;
    pthread_cond_signal(&ctx->sync_c);
    while (ctx->stage < 2) pthread_cond_wait(&ctx->sync_c, &ctx->sync_m);
    pthread_mutex_unlock(&ctx->sync_m);
    assert(ctx->unlock(&ctx->mutex) == 0);
    return NULL;
}
static void *cond_rec_signaler(void *arg) {
    MutexCrossCtx *ctx = arg;
    pthread_mutex_lock(&ctx->sync_m);
    while (ctx->stage < 1) pthread_cond_wait(&ctx->sync_c, &ctx->sync_m);
    pthread_mutex_unlock(&ctx->sync_m);
    /* Waiter has released the recursive mutex; this thread must acquire, verify
     * destroy returns EBUSY, signal, and release cleanly. */
    assert(ctx->lock(&ctx->mutex) == 0);
    assert((uint32_t)ctx->destroy(&ctx->mutex) == 0x80020010);
    assert(ctx->signal(&ctx->cond) == 0);
    assert(ctx->unlock(&ctx->mutex) == 0);
    return NULL;
}
static void *tls_pool_worker(void *arg) {
    (void)arg;
    AttrInit attr_init = GET(AttrInit, "F8bUHwAG284#p#J");
    AttrType attr_type = GET(AttrType, "iMp8QpE+XO4#p#J");
    HandleOp attr_destroy = GET(HandleOp, "smWEktiyyG0#p#J");
    MutexInit init = GET(MutexInit, "cmo1RIYva9o#p#J");
    HandleOp lock = GET(HandleOp, "9UK1vLZQft4#p#J");
    HandleOp unlock = GET(HandleOp, "tn3VlD0hG60#p#J");
    HandleOp destroy = GET(HandleOp, "2Of0f+3mhhE#p#J");
    /* Exercise pool growth (>64 per kind), reuse, and thread-exit cleanup. */
    for (int t = 1; t <= 3; ++t) {
        void *attr = NULL;
        assert(attr_init(&attr) == 0 && attr_type(&attr, t) == 0);
        void *handles[72];
        for (int i = 0; i < 72; ++i) {
            handles[i] = NULL;
            assert(init(&handles[i], &attr, "pool-test") == 0);
            assert(lock(&handles[i]) == 0 && unlock(&handles[i]) == 0);
        }
        for (int i = 0; i < 72; ++i) assert(destroy(&handles[i]) == 0);
        /* Re-init to hit the pre-initialized TLS free list. */
        for (int i = 0; i < 16; ++i) {
            handles[i] = NULL;
            assert(init(&handles[i], &attr, "pool-reuse") == 0);
            assert(lock(&handles[i]) == 0 && unlock(&handles[i]) == 0);
            assert(destroy(&handles[i]) == 0);
        }
        assert(attr_destroy(&attr) == 0);
    }
    return NULL;
}
static void mutex_advanced(void) {
    AttrInit attr_init = GET(AttrInit, "F8bUHwAG284#p#J");
    AttrType attr_type = GET(AttrType, "iMp8QpE+XO4#p#J");
    HandleOp attr_destroy = GET(HandleOp, "smWEktiyyG0#p#J");
    MutexInit init = GET(MutexInit, "cmo1RIYva9o#p#J");
    HandleOp lock = GET(HandleOp, "9UK1vLZQft4#p#J");
    HandleOp unlock = GET(HandleOp, "tn3VlD0hG60#p#J");
    HandleOp destroy = GET(HandleOp, "2Of0f+3mhhE#p#J");
    typedef int32_t (ABI *CondInit)(void **, void **, const char *);
    typedef int32_t (ABI *CondWait)(void **, void **);
    typedef int32_t (ABI *CondTimedWait)(void **, void **, uint32_t);
    CondInit cond_init = GET(CondInit, "2Tb92quprl0#p#J");
    CondWait cond_wait = GET(CondWait, "WKAXJ4XBPQ4#p#J");
    CondTimedWait cond_timedwait = GET(CondTimedWait, "BmMjYxmew1w#p#J");
    HandleOp cond_signal = GET(HandleOp, "kDh-NfxgMtE#p#J");
    HandleOp cond_destroy = GET(HandleOp, "g+PZd2hiacg#p#J");

    /* Cross-thread destroy -> EBUSY for errorcheck (1), recursive (2), and normal (3). */
    for (int kind = 1; kind <= 3; ++kind) {
        void *attr = NULL;
        assert(attr_init(&attr) == 0 && attr_type(&attr, kind) == 0);
        MutexCrossCtx ctx = {
            .mutex = NULL, .cond = NULL,
            .sync_m = PTHREAD_MUTEX_INITIALIZER, .sync_c = PTHREAD_COND_INITIALIZER,
            .stage = 0, .lock = lock, .unlock = unlock, .destroy = destroy, .signal = cond_signal,
        };
        assert(init(&ctx.mutex, &attr, "cross-destroy") == 0);
        assert(attr_destroy(&attr) == 0);
        pthread_t th;
        assert(pthread_create(&th, NULL, mutex_holder_worker, &ctx) == 0);
        pthread_mutex_lock(&ctx.sync_m);
        while (ctx.stage < 1) pthread_cond_wait(&ctx.sync_c, &ctx.sync_m);
        pthread_mutex_unlock(&ctx.sync_m);
        assert((uint32_t)destroy(&ctx.mutex) == 0x80020010);
        pthread_mutex_lock(&ctx.sync_m);
        ctx.stage = 2;
        pthread_cond_signal(&ctx.sync_c);
        pthread_mutex_unlock(&ctx.sync_m);
        assert(pthread_join(th, NULL) == 0);
        assert(destroy(&ctx.mutex) == 0);
        pthread_cond_destroy(&ctx.sync_c);
        pthread_mutex_destroy(&ctx.sync_m);
    }

    /* Recursive mutex cond_wait + rec_depth save/restore + self-destroy EBUSY. */
    {
        void *attr = NULL;
        assert(attr_init(&attr) == 0 && attr_type(&attr, 2) == 0);
        MutexCrossCtx ctx = {
            .mutex = NULL, .cond = NULL,
            .sync_m = PTHREAD_MUTEX_INITIALIZER, .sync_c = PTHREAD_COND_INITIALIZER,
            .stage = 0, .lock = lock, .unlock = unlock, .destroy = destroy, .signal = cond_signal,
        };
        assert(init(&ctx.mutex, &attr, "rec-cond") == 0);
        assert(attr_destroy(&attr) == 0);
        assert(cond_init(&ctx.cond, NULL, "rec-cond") == 0);
        assert(lock(&ctx.mutex) == 0 && lock(&ctx.mutex) == 0);
        pthread_t th;
        assert(pthread_create(&th, NULL, cond_rec_signaler, &ctx) == 0);
        /* Timedwait timeout must preserve rec_depth == 2. */
        assert((uint32_t)cond_timedwait(&ctx.cond, &ctx.mutex, 1000) == 0x8002003c);
        assert((uint32_t)destroy(&ctx.mutex) == 0x80020010);
        /* Signal helper thread right before entering cond_wait. */
        pthread_mutex_lock(&ctx.sync_m);
        ctx.stage = 1;
        pthread_cond_signal(&ctx.sync_c);
        pthread_mutex_unlock(&ctx.sync_m);
        assert(cond_wait(&ctx.cond, &ctx.mutex) == 0);
        assert(pthread_join(th, NULL) == 0);
        /* Depth must still be 2 after wakeup. */
        assert((uint32_t)destroy(&ctx.mutex) == 0x80020010);
        assert(unlock(&ctx.mutex) == 0);
        assert((uint32_t)destroy(&ctx.mutex) == 0x80020010);
        assert(unlock(&ctx.mutex) == 0);
        assert(destroy(&ctx.mutex) == 0);
        assert(cond_destroy(&ctx.cond) == 0);
        pthread_cond_destroy(&ctx.sync_c);
        pthread_mutex_destroy(&ctx.sync_m);
    }

    /* TLS pool reuse and thread-exit cleanup across multiple worker threads. */
    pthread_t workers[4];
    for (int i = 0; i < 4; ++i) assert(pthread_create(&workers[i], NULL, tls_pool_worker, NULL) == 0);
    for (int i = 0; i < 4; ++i) assert(pthread_join(workers[i], NULL) == 0);
    puts("PASS: recursive mutex EBUSY, cond_wait rec_depth restore, and TLS pool cleanup");
}
static void wall_time(void) {
    typedef int (ABI *GetTime)(int64_t *,int32_t *);
    typedef int32_t (ABI *GetTz)(int32_t *);
    typedef int32_t (ABI *ClockGet)(uint32_t, int64_t *);
    GetTime get=GET(GetTime,"n88vx3C5nW8#I#J");
    GetTime kget=GET(GetTime,"n88vx3C5nW8#p#J");
    GetTz get_tz=GET(GetTz,"kOcnerypnQA#p#J");
    ClockGet kclock=GET(ClockGet,"QBi7HCK03hw#p#J");
    ClockGet pclock=GET(ClockGet,"lLMT9vJAck0#p#J");
    struct { int64_t value[2]; uint64_t canary; } t={{0,0},0xabcdef};
    struct { int32_t value[2]; uint32_t canary; } z={{0,0},0x123456};
    time_t before=time(NULL);
    assert(get(t.value,z.value)==0);
    time_t after=time(NULL);
    assert(t.value[0]>=before && t.value[0]<=after);
    assert(t.value[1]>=0 && t.value[1]<1000000);
    assert(t.canary==0xabcdef && z.canary==0x123456);
    int32_t z2[2]={-999,-999};
    assert(get(t.value,z2)==0 && z2[0]==z.value[0] && z2[1]==z.value[1]);
    assert(get(NULL,NULL)==0 && get(NULL,z.value)==0);
    assert(!runtime_resolve("n88vx3C5nW8#q#q",0));
    if (kget && get_tz) {
        int64_t tv[2]={0,0}; int32_t tz1[2]={-1,-1}, tz2[2]={-2,-2};
        assert(kget(tv,tz1)==0 && kget(tv,tz2)==0);
        assert(tz1[0]==tz2[0] && tz1[1]==tz2[1]);
        assert(get_tz(tz2)==0 && tz1[0]==tz2[0] && tz1[1]==tz2[1]);
        assert((uint32_t)get_tz(NULL)==0x80020016);
    }
    if (kclock && pclock) {
        int64_t ts1[2]={0,0}, ts2[2]={0,0};
        const uint32_t mono_ids[]={4,5,7,8,11,12,16,17,18,19};
        for (size_t i=0;i<sizeof(mono_ids)/sizeof(mono_ids[0]);++i) {
            assert(kclock(mono_ids[i],ts1)==0 && pclock(mono_ids[i],ts2)==0);
            assert(ts1[0]>=0 && ts1[1]>=0 && ts1[1]<1000000000);
            assert(ts2[0]>=ts1[0] && (ts2[0]>ts1[0] || ts2[1]>=ts1[1]));
        }
        const uint32_t rt_ids[]={0,9,10};
        for (size_t i=0;i<sizeof(rt_ids)/sizeof(rt_ids[0]);++i) {
            assert(kclock(rt_ids[i],ts1)==0);
            assert(ts1[0]>=before && ts1[1]>=0 && ts1[1]<1000000000);
        }
        assert(kclock(13,ts1)==0 && ts1[0]>=before && ts1[1]==0);
        assert(kclock(14,ts1)==0 && ts1[0]>=0 && ts1[1]>=0 && ts1[1]<1000000000);
        assert(kclock(2,ts1)==0 && kclock(15,ts2)==0);
        assert((uint32_t)kclock(99,ts1)==0x80020016);
        assert((uint32_t)kclock(4,NULL)==0x80020016);
    }
}
static void direct_memory(void) {
    Allocate alloc=GET(Allocate,"rTXw65xmLIA#p#J");
    Map map=GET(Map,"L-Q3LEjIbgA#p#J");
    Unmap unmap=GET(Unmap,"cQke9UuBQOk#p#J");
    Release release=GET(Release,"MBuItvba6z8#p#J");
    int64_t a=-1,b=-1,c=-1;
    const uint64_t pool=536870912, length=16384;
    assert((uint32_t)alloc(0,pool,1,0,0,&a)==0x80020016 && a==-1);
    assert((uint32_t)alloc(0,8192,length,0,0,&a)==0x80020023);
    assert(alloc(0,pool,length,2097152,0,&a)==0 && a==0);
    assert(alloc(0,pool,length,2097152,0,&b)==0 && b==2097152);
    assert(alloc(0,pool,length,16384,0,&c)==0 && c==16384);
    void *x=NULL,*y=NULL,*invalid=NULL;
    assert((uint32_t)map(&invalid,length*2,3,0,b,0)==0x80020016);
    assert(map(&x,length,3,0,a,2097152)==0 && !((uintptr_t)x%2097152));
    assert(map(&y,length,3,0,a,0)==0);
    assert(*(uint64_t *)x==0);
    *(uint64_t *)x=UINT64_C(0xabcdef0123456789);
    assert(*(uint64_t *)y==UINT64_C(0xabcdef0123456789)); /* real shared backing */
    assert((uint32_t)unmap((char *)x+4096,length)==0x80020016); /* unaligned */
    assert(unmap(x,length)==0 && unmap(y,length)==0);
    assert(release(a,length)==0 && release(b,length)==0 && release(c,length)==0);
    assert(alloc(0,pool,length,0,0,&a)==0 && a==0);
    x=NULL; assert(map(&x,length,3,0,a,0)==0);
    assert(*(uint64_t *)x==0); /* released allocation does not leak previous data */
    assert(release(a,length)==0); /* release also unmaps owned mapping */
}
/* Write traps (runtime_memory_trap): a page stays read-only while any reason holds it, the game's
 * own mprotect keeps them, and a new mapping starts without them. */
void runtime_memory_trap(uintptr_t address, uint64_t size, unsigned reason, int on);
unsigned runtime_memory_trap_reasons(uintptr_t address);
static sigjmp_buf trap_jump;
static void trap_fault(int sig) { (void)sig; siglongjmp(trap_jump,1); }
static int write_faults(volatile unsigned char *p) {
    struct sigaction action={0}, old_segv, old_bus;
    action.sa_handler=trap_fault;
    sigemptyset(&action.sa_mask);
    sigaction(SIGSEGV,&action,&old_segv);
    sigaction(SIGBUS,&action,&old_bus);
    int faulted=0;
    if (sigsetjmp(trap_jump,1)) faulted=1;
    else *p=0x5a;
    sigaction(SIGBUS,&old_bus,NULL);
    sigaction(SIGSEGV,&old_segv,NULL);
    return faulted;
}
static int read_faults(volatile unsigned char *p) {
    struct sigaction action={0}, old_segv, old_bus;
    action.sa_handler=trap_fault;
    sigemptyset(&action.sa_mask);
    sigaction(SIGSEGV,&action,&old_segv);
    sigaction(SIGBUS,&action,&old_bus);
    int faulted=0;
    if (sigsetjmp(trap_jump,1)) faulted=1;
    else (void)*p;
    sigaction(SIGBUS,&old_bus,NULL);
    sigaction(SIGSEGV,&old_segv,NULL);
    return faulted;
}
typedef int32_t (ABI *Protect)(const void *, uint64_t, int);
static void write_traps(void) {
    Allocate alloc=GET(Allocate,"rTXw65xmLIA#p#J");
    Map map=GET(Map,"L-Q3LEjIbgA#p#J");
    Unmap unmap=GET(Unmap,"cQke9UuBQOk#p#J");
    Release release=GET(Release,"MBuItvba6z8#p#J");
    Protect protect=GET(Protect,"vSMAm3cxYTY#p#J");
    const uint64_t pool=536870912;
    const long page_size=sysconf(_SC_PAGESIZE);
    assert(page_size>=4096 && page_size%4096==0);
    const uint64_t host_page=(uint64_t)page_size;
    /* Trap ownership is tracked per guest 4 KiB page, but mprotect acts on host pages. */
    const uint64_t length=host_page*2 < 16384 ? 16384 : host_page*2;
    int64_t a=-1;
    void *x=NULL;
    assert(alloc(0,pool,length,0,0,&a)==0 && map(&x,length,3,0,a,0)==0);
    unsigned char *p=x;
    const uintptr_t page=(uintptr_t)p;
    runtime_memory_trap(page,host_page,1,1);
    runtime_memory_trap(page,host_page,2,1);
    assert(runtime_memory_trap_reasons(page)==3 && runtime_memory_trap_reasons(page+host_page)==0);
    assert(write_faults(p) && !write_faults(p+host_page));
    runtime_memory_trap(page,host_page,1,0); /* one owner lifts its trap: the other's holds */
    assert(runtime_memory_trap_reasons(page)==2 && write_faults(p));
    assert(protect(x,length,3)==0 && write_faults(p)); /* the game's mprotect keeps it */
    runtime_memory_trap(page,host_page,2,0);
    assert(runtime_memory_trap_reasons(page)==0 && !write_faults(p) && p[0]==0x5a);
    runtime_memory_trap(page,host_page,2,1);
    runtime_memory_trap(page,host_page,16,1); /* from 16 up reads fault too */
    assert(read_faults(p) && write_faults(p) && !read_faults(p+host_page));
    assert(protect(x,length,3)==0 && read_faults(p));
    runtime_memory_trap(page,host_page,16,0); /* back to the write trap left */
    assert(!read_faults(p) && write_faults(p));
    runtime_memory_trap(page,host_page,2,0);
    assert(!write_faults(p));
    runtime_memory_trap(page,length,2,1);
    assert(unmap(x,length)==0 && runtime_memory_trap_reasons(page)==0); /* gone with the mapping */
    x=NULL;
    assert(map(&x,length,3,0,a,0)==0 && !write_faults(x));
    if (host_page>=8192) {
        /* 16 KiB Apple Silicon host pages: 4 KiB subpages share one MMU protection level. */
        const uintptr_t hp=(uintptr_t)x;
        runtime_memory_trap(hp+4096,4096,1,1);
        assert(runtime_memory_trap_reasons(hp)==0 && runtime_memory_trap_reasons(hp+4096)==1);
        assert(write_faults((unsigned char *)hp) && write_faults((unsigned char *)hp+4096));
        runtime_memory_trap(hp,4096,2,1);
        runtime_memory_trap(hp+4096,4096,16,1);
        assert(read_faults((unsigned char *)hp) && read_faults((unsigned char *)hp+4096));
        runtime_memory_trap(hp+4096,4096,16,0); /* downgrades to level 1, not writable */
        assert(!read_faults((unsigned char *)hp) && !read_faults((unsigned char *)hp+4096));
        assert(write_faults((unsigned char *)hp) && write_faults((unsigned char *)hp+4096));
        runtime_memory_trap(hp+4096,4096,1,0); /* sibling subpage 0 still holds reason 2 */
        assert(runtime_memory_trap_reasons(hp)==2 && runtime_memory_trap_reasons(hp+4096)==0);
        assert(write_faults((unsigned char *)hp) && write_faults((unsigned char *)hp+4096));
        assert(protect(x,length,3)==0 && write_faults((unsigned char *)hp) && write_faults((unsigned char *)hp+4096));
        runtime_memory_trap(hp,4096,2,0);
        assert(!write_faults((unsigned char *)hp) && !write_faults((unsigned char *)hp+4096));
    }
    assert(unmap(x,length)==0 && release(a,length)==0);
    puts("PASS: write and read traps by reason, kept across mprotect, forgotten on unmap");
}
extern void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write);
extern void runtime_memory_set_cpu_write_hook(void (*hook)(uintptr_t address, uint64_t size));
static int gpu_prep_calls;
static uintptr_t gpu_prep_addr;
static uint64_t gpu_prep_size;
static uintptr_t gpu_prep_unprotect_base;
static uint64_t gpu_prep_unprotect_len;
static uintptr_t gpu_prep_untrap_addr;
static unsigned gpu_prep_untrap_reason;
static void gpu_prep_hook(uintptr_t addr, uint64_t size) {
    ++gpu_prep_calls;
    gpu_prep_addr=addr;
    gpu_prep_size=size;
    if (gpu_prep_unprotect_len)
        runtime_memory_gpu_protect(gpu_prep_unprotect_base,gpu_prep_unprotect_len,1,1);
    if (gpu_prep_untrap_reason)
        runtime_memory_trap(gpu_prep_untrap_addr,4096,gpu_prep_untrap_reason,0);
}
static void gpu_protect_prepare_cpu_write(void) {
    typedef void *(ABI *Copy)(void *,const void *,size_t);
    Allocate alloc=GET(Allocate,"rTXw65xmLIA#p#J");
    Map map=GET(Map,"L-Q3LEjIbgA#p#J");
    Unmap unmap=GET(Unmap,"cQke9UuBQOk#p#J");
    Release release=GET(Release,"MBuItvba6z8#p#J");
    Copy gmemcpy=GET(Copy,"Q3VBxCXhUHs#q#q");
    const uint64_t pool=536870912;
    const long page_size=sysconf(_SC_PAGESIZE);
    assert(page_size>=4096 && page_size%4096==0);
    const uint64_t host_page=(uint64_t)page_size;
    const uint64_t length=host_page*2 < 16384 ? 16384 : host_page*2;
    int64_t a=-1;
    void *x=NULL;
    assert(alloc(0,pool,length,0,0,&a)==0 && map(&x,length,3,0,a,0)==0);
    unsigned char *p=x;
    const uintptr_t page0=(uintptr_t)p, page1=page0+host_page;
    gpu_prep_calls=0; gpu_prep_addr=0; gpu_prep_size=0;
    gpu_prep_unprotect_base=page0; gpu_prep_unprotect_len=length;
    runtime_memory_set_cpu_write_hook(gpu_prep_hook);
    runtime_memory_gpu_protect(page0,host_page,1,0);
    assert(write_faults(p) && !write_faults(p+host_page));
    /* Copy into unprotected page 1: hook must not fire. */
    unsigned char src[64];
    memset(src,0x3c,sizeof(src));
    gmemcpy(p+host_page+13,src,sizeof(src));
    assert(gpu_prep_calls==0 && !memcmp(p+host_page+13,src,sizeof(src)));
    /* Unaligned copy into protected page 0: hook lifts protection once before memmove. */
    memset(src,0x5a,sizeof(src));
    gmemcpy(p+37,src,sizeof(src));
    assert(gpu_prep_calls==1 && gpu_prep_addr==page0+37 && gpu_prep_size==sizeof(src));
    assert(!memcmp(p+37,src,sizeof(src)));
    /* Spanning copy across protected page 0 into unprotected page 1. */
    gpu_prep_calls=0;
    runtime_memory_gpu_protect(page0,host_page,1,0);
    memset(src,0xa5,sizeof(src));
    gmemcpy(p+host_page-32,src,sizeof(src));
    assert(gpu_prep_calls==1 && gpu_prep_addr==page1-32 && gpu_prep_size==sizeof(src));
    assert(!memcmp(p+host_page-32,src,sizeof(src)));
    /* Explicit unprotect clears watch bit. */
    gpu_prep_calls=0;
    runtime_memory_gpu_protect(page0,host_page,1,0);
    runtime_memory_gpu_protect(page0,host_page,1,1);
    runtime_memory_prepare_cpu_write(page0,64);
    assert(gpu_prep_calls==0);
    if (host_page>=8192) {
        /* 16 KiB host page: protecting or trapping subpage 0 triggers hook for sibling subpage 1. */
        gpu_prep_calls=0;
        runtime_memory_gpu_protect(page0,4096,1,0);
        memset(src,0x7e,sizeof(src));
        gmemcpy(p+4096+13,src,sizeof(src));
        assert(gpu_prep_calls==1 && gpu_prep_addr==page0+4096+13 && gpu_prep_size==sizeof(src));
        assert(!memcmp(p+4096+13,src,sizeof(src)));
        gpu_prep_calls=0;
        gpu_prep_unprotect_len=0;
        gpu_prep_untrap_addr=page0; gpu_prep_untrap_reason=2;
        runtime_memory_trap(page0,4096,2,1);
        memset(src,0x42,sizeof(src));
        gmemcpy(p+4096+13,src,sizeof(src));
        assert(gpu_prep_calls==1 && gpu_prep_addr==page0+4096+13 && gpu_prep_size==sizeof(src));
        assert(!memcmp(p+4096+13,src,sizeof(src)));
        gpu_prep_untrap_addr=0; gpu_prep_untrap_reason=0;
        gpu_prep_unprotect_len=length;
    }
    /* Unmap clears stale watch bits. */
    gpu_prep_calls=0;
    runtime_memory_gpu_protect(page0,host_page,1,0);
    assert(unmap(x,length)==0);
    runtime_memory_prepare_cpu_write(page0,64);
    assert(gpu_prep_calls==0);
    /* Zero size, out-of-range, and overflow guards. */
    runtime_memory_prepare_cpu_write(page0,0);
    runtime_memory_prepare_cpu_write(0,64);
    runtime_memory_prepare_cpu_write(UINTPTR_MAX,64);
    runtime_memory_prepare_cpu_write(page0,UINT64_MAX);
    assert(gpu_prep_calls==0);
    gpu_prep_unprotect_base=0; gpu_prep_unprotect_len=0;
    runtime_memory_set_cpu_write_hook(NULL);
    assert(release(a,length)==0);

    /* Coarse 2 MiB summary bitmap invariants: multiple subpages in the same 2 MiB chunk. */
    {
        const uint64_t unit=host_page<16384 ? 16384 : host_page;
        const uint64_t clen=unit*2;
        int64_t ca=-1;
        void *cx=NULL;
        assert(alloc(0,pool,clen,2097152,0,&ca)==0 && map(&cx,clen,3,0,ca,2097152)==0);
        const uintptr_t cp0=(uintptr_t)cx, cp1=cp0+unit;
        gpu_prep_calls=0;
        gpu_prep_unprotect_base=0; gpu_prep_unprotect_len=0;
        gpu_prep_untrap_addr=0; gpu_prep_untrap_reason=0;
        runtime_memory_set_cpu_write_hook(gpu_prep_hook);

        /* Two trapped pages in same 2 MiB chunk: clearing cp0 keeps coarse bit set for cp1. */
        runtime_memory_trap(cp0,unit,1,1);
        runtime_memory_trap(cp1,unit,1,1);
        runtime_memory_trap(cp0,unit,1,0);
        gpu_prep_calls=0;
        runtime_memory_prepare_cpu_write(cp0,64);
        assert(gpu_prep_calls==0);
        runtime_memory_prepare_cpu_write(cp1,64);
        assert(gpu_prep_calls==1);
        runtime_memory_trap(cp1,unit,1,0);
        gpu_prep_calls=0;
        runtime_memory_prepare_cpu_write(cp0,64);
        runtime_memory_prepare_cpu_write(cp1,64);
        assert(gpu_prep_calls==0);

        /* Mixed trap (cp0) + gpu_protect (cp1) in same 2 MiB chunk. */
        runtime_memory_trap(cp0,unit,2,1);
        runtime_memory_gpu_protect(cp1,unit,1,0);
        runtime_memory_trap(cp0,unit,2,0);
        gpu_prep_calls=0;
        runtime_memory_prepare_cpu_write(cp1,64);
        assert(gpu_prep_calls==1);
        runtime_memory_gpu_protect(cp1,unit,1,1);
        gpu_prep_calls=0;
        runtime_memory_prepare_cpu_write(cp0,64);
        runtime_memory_prepare_cpu_write(cp1,64);
        assert(gpu_prep_calls==0);

        /* Unmapping cp0 while cp1 stays watched must keep coarse bit set for cp1. */
        runtime_memory_gpu_protect(cp0,unit,1,0);
        runtime_memory_trap(cp1,unit,1,1);
        assert(unmap((void *)cp0,unit)==0);
        gpu_prep_calls=0;
        runtime_memory_prepare_cpu_write(cp1,64);
        assert(gpu_prep_calls==1);
        runtime_memory_trap(cp1,unit,1,0);
        gpu_prep_calls=0;
        runtime_memory_prepare_cpu_write(cp1,64);
        assert(gpu_prep_calls==0);
        assert(unmap((void *)cp1,unit)==0);

        runtime_memory_set_cpu_write_hook(NULL);
        assert(release(ca,clen)==0);
    }
    puts("PASS: gpu_protect watch bitmap triggers hook before host libc copies");
}
static void memory_primitives(void) {
    typedef void *(ABI *Set)(void *,int,size_t);
    typedef void *(ABI *Copy)(void *,const void *,size_t);
    typedef int (ABI *Compare)(const void *,const void *,size_t);
    char a[16],b[16];
    assert(GET(Set,"8zTFvBIAIN8#q#q")(a,0x5a,sizeof(a))==a);
    assert(GET(Copy,"Q3VBxCXhUHs#q#q")(b,a,sizeof(a))==b);
    assert(GET(Compare,"DfivPArhucg#q#q")(a,b,sizeof(a))==0);
    memcpy(a,"abcdef",7);
    GET(Copy,"+P6FRGH4LfA#q#q")(a+1,a,6);
    assert(memcmp(a,"aabcdef",7)==0);
    typedef size_t (ABI *Length)(const char *);
    Length length=GET(Length,"j4ViWNHEgww#q#q");
    assert(length("")==0 && length("abc\0def")==3 && length("\xff\x80")==2);
    /* 16-bit wchar_t, compared unsigned */
    typedef size_t (ABI *WideLength)(const uint16_t *);
    typedef int (ABI *WideCompare)(const uint16_t *,const uint16_t *,size_t);
    typedef uint16_t *(ABI *WideCopy)(uint16_t *,const uint16_t *,size_t);
    typedef uint16_t *(ABI *WideSet)(uint16_t *,unsigned,size_t);
    const uint16_t text[]={'a',0x8000,'c',0,'d'}, low[]={'a',0x7fff};
    uint16_t w[5]={0};
    assert(GET(WideLength,"WkkeywLJcgU#q#q")(text)==3);
    WideCompare wcompare=GET(WideCompare,"QJ5xVfKkni0#q#q");
    assert(wcompare(text,low,2)==1 && wcompare(low,text,2)==-1 && wcompare(text,low,1)==0);
    assert(GET(WideSet,"Al8MZJh-4hM#q#q")(w,0x12345,4)==w && w[0]==0x2345 && w[3]==0x2345 && w[4]==0);
    assert(GET(WideCopy,"fL3O02ypZFE#q#q")(w,text,3)==w && !memcmp(w,text,6) && w[3]==0x2345);
    typedef float (ABI *Unary)(float);
    typedef float (ABI *Binary)(float,float);
    typedef float (ABI *SinCos)(float,unsigned);
    SinCos fsin=GET(SinCos,"ZtjspkJQ+vw#q#q");
    assert(fsin(1.0f,0)==sinf(1.0f) && fsin(1.0f,1)==cosf(1.0f) && fsin(1.0f,7)==cosf(1.0f));
    assert(GET(Unary,"8zsu04XNsZ4#q#q")(1.0f)==expf(1.0f) && GET(Unary,"ZE6RNL+eLbk#q#q")(1.0f)==tanf(1.0f));
    assert(GET(Binary,"EH-x713A99c#q#q")(1.0f,-1.0f)==atan2f(1.0f,-1.0f));
}

static HandleOp rw_read, rw_write, rw_tryread, rw_trywrite, rw_unlock, rw_destroy;
typedef struct { int64_t seconds, nanoseconds; } TestTime;
typedef int32_t (ABI *TimedLock)(void **, const TestTime *);
static void rw_setup(void) {
    rw_read=GET(HandleOp,"Ox9i0c7L5w0#p#J"); rw_write=GET(HandleOp,"mqdNorrB+gI#p#J");
    rw_tryread=GET(HandleOp,"XD3mDeybCnk#p#J"); rw_trywrite=GET(HandleOp,"bIHoZCTomsI#p#J");
    rw_unlock=GET(HandleOp,"+L98PIbGttk#p#J"); rw_destroy=GET(HandleOp,"BB+kb08Tl9A#p#J");
    assert(rw_read && rw_write && rw_tryread && rw_trywrite && rw_unlock && rw_destroy);
}
static void rw_lifecycle(void) {
    rw_setup();
    MutexInit init=GET(MutexInit,"6ULAa0fq4jA#p#J");
    void *lock;
    assert((uint32_t)init(NULL,NULL,NULL)==0x80020016);
    assert(init(&lock,NULL,"rw-test")==0);
    assert(rw_read(&lock)==0 && rw_read(&lock)==0);
    assert((uint32_t)rw_trywrite(&lock)==0x80020010);
    assert((uint32_t)rw_write(&lock)==0x8002000b);
    assert((uint32_t)rw_destroy(&lock)==0x80020010);
    assert(rw_unlock(&lock)==0 && rw_unlock(&lock)==0);
    assert((uint32_t)rw_unlock(&lock)==0x80020001);
    assert(rw_write(&lock)==0);
    assert((uint32_t)rw_tryread(&lock)==0x80020010);
    assert((uint32_t)rw_read(&lock)==0x8002000b);
    assert(rw_unlock(&lock)==0 && rw_destroy(&lock)==0);
    assert((uintptr_t)lock==1);
    assert((uint32_t)rw_read(&lock)==0x80020016);
    assert((uint32_t)rw_destroy(&lock)==0x80020016);
    lock=NULL;
    assert(rw_destroy(&lock)==0);
    assert(rw_read(&lock)==0 && rw_unlock(&lock)==0 && rw_destroy(&lock)==0);
    lock=(void *)(uintptr_t)0xdead;
    assert((uint32_t)rw_tryread(&lock)==0x80020016);
}
#ifdef __APPLE__
/* macOS has no pthread barriers: a two-party barrier over a mutex and a condition variable. */
typedef struct { pthread_mutex_t mutex; pthread_cond_t cond; unsigned count, waiting, round; } pthread_barrier_t;
#define PTHREAD_BARRIER_SERIAL_THREAD (-1)
static int pthread_barrier_init(pthread_barrier_t *b, const void *attr, unsigned count) {
    (void)attr; b->count=count; b->waiting=0; b->round=0;
    return pthread_mutex_init(&b->mutex,NULL) || pthread_cond_init(&b->cond,NULL);
}
static int pthread_barrier_destroy(pthread_barrier_t *b) {
    return pthread_cond_destroy(&b->cond) || pthread_mutex_destroy(&b->mutex);
}
static int pthread_barrier_wait(pthread_barrier_t *b) {
    pthread_mutex_lock(&b->mutex);
    const unsigned round=b->round;
    int result=0;
    if (++b->waiting==b->count) { b->waiting=0; ++b->round; pthread_cond_broadcast(&b->cond); result=PTHREAD_BARRIER_SERIAL_THREAD; }
    else while (round==b->round) pthread_cond_wait(&b->cond,&b->mutex);
    pthread_mutex_unlock(&b->mutex);
    return result;
}
#endif
typedef struct {
    void *lock;
    pthread_barrier_t ready, release, writer_ready;
    _Atomic int value;
} RwFixture;
static void barrier(pthread_barrier_t *b) {
    int e=pthread_barrier_wait(b); assert(e==0 || e==PTHREAD_BARRIER_SERIAL_THREAD);
}
static void *reader_worker(void *context) {
    RwFixture *f=context;
    assert(rw_read(&f->lock)==0);
    barrier(&f->ready); barrier(&f->release);
    assert(atomic_load(&f->value)==0);
    assert(rw_unlock(&f->lock)==0); return NULL;
}
static void *writer_worker(void *context) {
    RwFixture *f=context;
    assert((uint32_t)rw_trywrite(&f->lock)==0x80020010);
    barrier(&f->writer_ready);
    assert(rw_write(&f->lock)==0);
    atomic_store(&f->value,1);
    assert(rw_unlock(&f->lock)==0); return NULL;
}
static void *holding_writer(void *context) {
    RwFixture *f=context;
    assert(rw_write(&f->lock)==0);
    barrier(&f->ready); barrier(&f->release);
    assert(rw_unlock(&f->lock)==0); return NULL;
}
static void fixture_init(RwFixture *f) {
    assert(pthread_barrier_init(&f->ready,NULL,2)==0);
    assert(pthread_barrier_init(&f->release,NULL,2)==0);
    assert(pthread_barrier_init(&f->writer_ready,NULL,2)==0);
}
static void fixture_destroy(RwFixture *f) {
    assert(rw_destroy(&f->lock)==0);
    assert(pthread_barrier_destroy(&f->ready)==0);
    assert(pthread_barrier_destroy(&f->release)==0);
    assert(pthread_barrier_destroy(&f->writer_ready)==0);
}
static void rw_concurrency(void) {
    rw_setup();
    RwFixture f={0}; fixture_init(&f);
    pthread_t reader,writer;
    assert(rw_read(&f.lock)==0);
    assert(pthread_create(&reader,NULL,reader_worker,&f)==0);
    barrier(&f.ready); /* two threads now hold read locks at once */
    assert(rw_unlock(&f.lock)==0);
    assert(pthread_create(&writer,NULL,writer_worker,&f)==0);
    barrier(&f.writer_ready);
    assert((uint32_t)rw_destroy(&f.lock)==0x80020010);
    assert(atomic_load(&f.value)==0);
    barrier(&f.release);
    assert(pthread_join(reader,NULL)==0 && pthread_join(writer,NULL)==0);
    assert(atomic_load(&f.value)==1);
    fixture_destroy(&f);
}
static void rw_timeouts(void) {
    rw_setup();
    TimedLock read_timed=GET(TimedLock,"iPtZRWICjrM#p#J"), write_timed=GET(TimedLock,"adh--6nIqTk#p#J");
    RwFixture f={0}; fixture_init(&f);
    pthread_t writer; assert(pthread_create(&writer,NULL,holding_writer,&f)==0);
    barrier(&f.ready);
    TestTime expired={0,0},invalid={0,1000000000};
    assert((uint32_t)read_timed(&f.lock,&expired)==0x8002003c);
    assert((uint32_t)write_timed(&f.lock,&expired)==0x8002003c);
    assert((uint32_t)read_timed(&f.lock,&invalid)==0x80020016);
    assert((uint32_t)rw_unlock(&f.lock)==0x80020001);
    barrier(&f.release); assert(pthread_join(writer,NULL)==0);
    assert(read_timed(&f.lock,&invalid)==0); /* available lock ignores deadline */
    assert(rw_unlock(&f.lock)==0);
    fixture_destroy(&f);
}
static void trophies(void) {
    char root[]="/tmp/bb-trophy-test-XXXXXX", previous[512], path[640], line[256];
    snprintf(previous,sizeof(previous),"%s",runtime_file_user_dir());
    assert(mkdtemp(root));
    runtime_file_configure(root,root);
    runtime_trophy_configure("SYNTH0001");
    typedef int32_t (ABI *Unlock)(int32_t,int32_t,int32_t,int32_t *);
    Unlock unlock=GET(Unlock,"28xmRUFao68#l#m");
    assert(unlock && !runtime_net_symbol("sceNpTrophyUnlockTrophy"));
    int32_t platinum=42;
    assert(unlock(1,1,-1,&platinum)!=0 && platinum==-1);
    assert(unlock(1,1,128,&platinum)!=0);
    assert(unlock(1,1,7,&platinum)==0 && platinum==-1);
    snprintf(path,sizeof(path),"%s/trophies-v1.log",root);
    FILE *f=fopen(path,"r"); assert(f && fgets(line,sizeof(line),f));
    long long timestamp=0; char title[17]; int id=-1;
    assert(sscanf(line,"v1 %lld %16s %d",&timestamp,title,&id)==3);
    assert(timestamp>0 && !strcmp(title,"SYNTH0001") && id==7 && !fgets(line,sizeof(line),f)); fclose(f);
    struct stat before,after; assert(stat(path,&before)==0);
    assert(unlock(1,1,7,&platinum)==0 && stat(path,&after)==0 && before.st_size==after.st_size);
    runtime_trophy_configure("SYNTH0001"); /* Restart/reconfigure must not replay earned events. */
    assert(unlock(1,1,7,&platinum)==0 && stat(path,&after)==0 && before.st_size==after.st_size);
    char save[640],marker[640]; snprintf(save,sizeof(save),"%s/savedata",root); assert(mkdir(save,0700)==0);
    snprintf(marker,sizeof(marker),"%s/savedata/.bb-edited",root);
    f=fopen(marker,"w"); assert(f); fclose(f);
    assert(unlock(1,1,8,&platinum)==0 && stat(path,&after)==0 && before.st_size==after.st_size);
    setenv("BB_TROPHIES_ELIGIBLE","1",1);
    assert(unlock(1,1,9,&platinum)==0 && stat(path,&after)==0 && before.st_size==after.st_size);
    assert(unlink(marker)==0); setenv("BB_TROPHIES_ELIGIBLE","0",1);
    assert(unlock(1,1,10,&platinum)==0 && stat(path,&after)==0 && before.st_size==after.st_size);
    unsetenv("BB_TROPHIES_ELIGIBLE");
    assert(unlink(path)==0 && symlink("/dev/null",path)==0);
    assert(unlock(1,1,11,&platinum)==0); /* Must not follow an event-file link. */
    assert(unlink(path)==0);
    /* Only the first, eligible unlock reaches the notices: not repeats or edited saves. */
    assert(notified_count==1 && notified[0]==7);
    runtime_trophy_configure("CUSA03173");
    for (int trophy=1;trophy<=32;++trophy) assert(unlock(1,1,trophy,&platinum)==0 && platinum==-1);
    assert(unlock(1,1,33,&platinum)==0 && platinum==0);
    assert(stat(path,&before)==0);
    assert(unlock(1,1,33,&platinum)==0 && platinum==-1 && stat(path,&after)==0 && before.st_size==after.st_size);
    assert(notified_count==35 && notified[33]==33 && notified[34]==0); /* platinum last */
    assert(unlink(path)==0);
    runtime_trophy_configure("SYNTH0001");
    f=fopen(path,"w"); assert(f); fputs("v1 123 SYNTH0001 12",f); assert(fclose(f)==0);
    assert(unlock(1,1,23,&platinum)==0);
    f=fopen(path,"r"); assert(f && fgets(line,sizeof(line),f) && strstr(line," invalid"));
    assert(fgets(line,sizeof(line),f) && strstr(line,"SYNTH0001 23\n")); fclose(f);
    assert(unlink(path)==0); assert(rmdir(save)==0);
    const char *folders[]={"temp0","download0","data"};
    for (int i=0;i<3;++i) { snprintf(path,sizeof(path),"%s/%s",root,folders[i]); assert(rmdir(path)==0); }
    assert(rmdir(root)==0); runtime_file_configure(previous,previous);
    puts("PASS: local trophy events, IDs, edited-save suppression, env fallback, symlink refusal and notices");
}

int main(int argc,char **argv) {
    runtime_start(0); assert(runtime_resolve("bzQExy189ZI#q#q",0)==0);
    runtime_start(1);
    assert(runtime_resolve("bzQExy189ZI#wrong#module",0)==0);
    assert(runtime_resolve("unknown",0)==0);
    assert(runtime_resolve("8zTFvBIAIN8#q#q",1)==0);
    assert(runtime_resolve("f7uOxY9mM1U#p#J",0)==0);
    uint64_t *canary=(uint64_t *)runtime_resolve("f7uOxY9mM1U#p#J",1);
    assert(canary && *canary && !(*canary & 255));
    if (argc>1 && !strcmp(argv[1],"--guard-recursion")) {
        uint64_t guard=0; Acquire acquire=GET(Acquire,"3GPpjQdAMTw#q#q");
        acquire(&guard); acquire(&guard); return 99;
    }
    if (argc>1 && !strcmp(argv[1],"--bad-tls")) {
        static const char data[4]={0};
        runtime_set_libc_tls(data,4,8);
        const uint64_t index[]={2,8};
        GET(TlsAddress,"vNe1w4diLCs#p#J")(index); return 99;
    }
    if (argc>1 && !strcmp(argv[1],"--stack-failure")) {
        GET(GuestCallback,"Ou3iL1abvng#p#J")(); return 99;
    }
    if (argc>1 && !strcmp(argv[1],"--rwlock-lifecycle")) { rw_lifecycle(); return 0; }
    if (argc>1 && !strcmp(argv[1],"--rwlock-concurrency")) { rw_concurrency(); return 0; }
    if (argc>1 && !strcmp(argv[1],"--rwlock-timeouts")) { rw_timeouts(); return 0; }
    libc_support(); posix_mutexes(); wall_time(); exit_handlers(); guards(); mutexes(); mutex_advanced(); conditions(); direct_memory(); write_traps(); gpu_protect_prepare_cpu_write(); memory_primitives();
    rw_lifecycle(); rw_concurrency(); rw_timeouts();
    trophies();
    puts("PASS: callback lifecycle, guard ABI, mutex and condition errors, shared direct memory, memory primitives, resolver scope");
    return 0;
}
