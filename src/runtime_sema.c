/* Kernel semaphores: 32-bit IDs, counted tokens and FIFO waiters.
 * Priority-ordered semaphores are approximated by FIFO order. */
#define _GNU_SOURCE
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <pthread.h>
#include <errno.h>
#include <stdatomic.h>
#include <time.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#define SINGLE_REQUEUE 1
#endif
#define ERR(n) ((int32_t)(UINT32_C(0x80020000)|(n)))
#define SEMA_BITS 11
#define SEMA_SLOTS (1u << SEMA_BITS)
#define SEMA_MASK (SEMA_SLOTS - 1u)
#define SEMA_GEN_MAX (1u << (32 - SEMA_BITS))
#define FAST_SINGLE_WAITER (UINT64_C(1) << 53)
#define FAST_HAS_WAITERS (UINT64_C(1) << 31)
#define FAST_COUNT_MASK ((UINT64_C(1) << 31) - 1u)
#define FAST_GEN_SHIFT 32
#define FAST_GEN_MASK ((UINT64_C(1) << (32 - SEMA_BITS)) - 1u)
#define FAST_GEN(st) ((uint32_t)(((st) >> FAST_GEN_SHIFT) & FAST_GEN_MASK))
#define FAST_COUNT(st) ((int32_t)((st) & FAST_COUNT_MASK))
#define FAST_PACK(gen, waiters, cnt) \
    (((uint64_t)(gen) << FAST_GEN_SHIFT) | ((waiters) ? FAST_HAS_WAITERS : 0u) | ((uint64_t)(uint32_t)(cnt) & FAST_COUNT_MASK))
#if defined(__APPLE__) && defined(__aarch64__)
#define SEMA_CACHE_ALIGN 128
#else
#define SEMA_CACHE_ALIGN 64
#endif
typedef struct Waiter {
    int32_t need, result;
    int done;
    pthread_cond_t *event;
    struct Waiter *next;
} Waiter;
typedef struct Sema {
    /* [53] FAST_SINGLE_WAITER | [52:32] live_gen (0 when empty/deleted/cancelled) | [31] FAST_HAS_WAITERS | [30:0] count */
    _Alignas(SEMA_CACHE_ALIGN) _Atomic uint64_t fast_state;
    _Atomic int32_t maximum;
#ifdef __APPLE__
    dispatch_semaphore_t single_dsem; /* Lazily created once per slot under lock, never freed. */
    _Atomic uint32_t single_inflight;
    _Atomic int32_t single_result;
#endif
    pthread_mutex_t lock;
    uint32_t id, gen, attr;
    int32_t count, initial;
    unsigned active;
    int deleted;
    Waiter *waiters_head;
    Waiter **waiters_tail; /* Under lock: last next slot, or &waiters_head when empty. */
} Sema;
static Sema slots[SEMA_SLOTS];
static pthread_mutex_t reg_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t init_once=PTHREAD_ONCE_INIT;
static _Atomic int sema_inited;
static int sema_stats_enabled;
static pthread_key_t waiter_cond_key;
static _Thread_local pthread_cond_t *tls_waiter_cond;
static uint32_t next_hint=1;
static _Atomic size_t created, deleted, acquired, signaled, timed_out, contended;
static void host_check(int e) {
    if (e) { fprintf(stderr,"STOP: semaphore host error %d\n",e); exit(21); }
}
static void waiter_cond_dtor(void *p) {
    pthread_cond_t *c=p;
    tls_waiter_cond=NULL;
    if (!c) return;
    pthread_cond_destroy(c);
    free(c);
}
static void init_sema_subsystem(void) {
    for (uint32_t i=0;i<SEMA_SLOTS;++i) host_check(pthread_mutex_init(&slots[i].lock,NULL));
    host_check(pthread_key_create(&waiter_cond_key,waiter_cond_dtor));
    const char *st=getenv("BB_SEMA_STATS");
    sema_stats_enabled=(st && st[0]=='1');
    atomic_store_explicit(&sema_inited,1,memory_order_release);
}
static inline void ensure_sema_init(void) {
    if (__builtin_expect(!atomic_load_explicit(&sema_inited,memory_order_acquire),0))
        pthread_once(&init_once,init_sema_subsystem);
}
static pthread_cond_t *thread_cond(void) {
    ensure_sema_init();
    pthread_cond_t *c=tls_waiter_cond;
    if (__builtin_expect(!c,0)) {
        c=calloc(1,sizeof(*c));
        if (!c) { fputs("STOP: out of memory allocating semaphore condvar\n",stderr); exit(21); }
        host_check(bb_cond_init_monotonic(c));
        host_check(pthread_setspecific(waiter_cond_key,c));
        tls_waiter_cond=c;
    }
    return c;
}
/* Under s->lock: freeze fast_state by setting FAST_HAS_WAITERS so lockless callers fall back
 * and sync the latest lockless count into s->count. */
static void freeze_count_locked(Sema *s) {
    uint64_t cur=atomic_load_explicit(&s->fast_state,memory_order_relaxed);
    for (;;) {
        if (FAST_GEN(cur)!=s->gen || (cur & FAST_HAS_WAITERS)) return;
#ifdef __APPLE__
        if (cur & FAST_SINGLE_WAITER) {
            uint64_t next=(cur & ~FAST_SINGLE_WAITER)|FAST_HAS_WAITERS;
            if (atomic_compare_exchange_weak_explicit(&s->fast_state,&cur,next,
                    memory_order_acq_rel,memory_order_relaxed)) {
                s->count=FAST_COUNT(cur);
                atomic_store_explicit(&s->single_result,SINGLE_REQUEUE,memory_order_release);
                dispatch_semaphore_signal(s->single_dsem);
                return;
            }
            continue;
        }
#endif
        if (atomic_compare_exchange_weak_explicit(&s->fast_state,&cur,cur|FAST_HAS_WAITERS,
                memory_order_acq_rel,memory_order_relaxed)) {
            s->count=FAST_COUNT(cur);
            return;
        }
    }
}
/* Under s->lock: publish authoritative s->count back to fast_state.
 * Only call from the holder that called freeze_count_locked(s), sem_cancel, or timeout unlink
 * while holding s->lock. */
static void publish_count_locked(Sema *s) {
    if (s->deleted)
        atomic_store_explicit(&s->fast_state,0,memory_order_release);
    else if (s->waiters_head)
        atomic_store_explicit(&s->fast_state,FAST_PACK(s->gen,1,s->count),memory_order_release);
    else
        atomic_store_explicit(&s->fast_state,FAST_PACK(s->gen,0,s->count),memory_order_release);
}
static Sema *lookup_and_lock(uint32_t id) {
    ensure_sema_init();
    uint32_t expected_gen=(uint32_t)(id>>SEMA_BITS);
    if (!expected_gen) return NULL;
    Sema *s=&slots[id & SEMA_MASK];
    pthread_mutex_lock(&s->lock);
    if (s->id!=id || s->deleted) { pthread_mutex_unlock(&s->lock); return NULL; }
    return s;
}
static uint64_t now_ns(void) {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_MONOTONIC);
#else
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) { perror("clock_gettime"); exit(1); }
    return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
#endif
}
static ABI int32_t sem_create(uint32_t *out,const char *name,uint32_t attr,
                              int32_t initial,int32_t maximum,const void *options) {
    if (!out || !name || attr>2 || initial<0 || maximum<=0 || initial>maximum) return ERR(22);
    if (options) { fputs("STOP: semaphore options are not implemented\n",stderr); exit(21); }
    ensure_sema_init();
    pthread_mutex_lock(&reg_lock);
    uint32_t id=0;
    for (uint32_t step=0;step<SEMA_SLOTS;++step) {
        uint32_t idx=(next_hint+step)&SEMA_MASK;
        Sema *s=&slots[idx];
        pthread_mutex_lock(&s->lock);
#ifdef __APPLE__
        if (s->id==0 || (s->deleted && s->active==0 &&
            atomic_load_explicit(&s->single_inflight,memory_order_acquire)==0)) {
#else
        if (s->id==0 || (s->deleted && s->active==0)) {
#endif
            uint32_t gen=s->gen+1;
            if (gen==0 || gen>=SEMA_GEN_MAX) gen=1;
            s->gen=gen;
            id=(gen<<SEMA_BITS)|idx;
            s->id=id; s->attr=attr; s->count=s->initial=initial;
            atomic_store_explicit(&s->maximum,maximum,memory_order_relaxed);
            s->deleted=0; s->waiters_head=NULL;
            s->waiters_tail=&s->waiters_head;
#ifdef __APPLE__
            if (!s->single_dsem) s->single_dsem=dispatch_semaphore_create(0);
            atomic_store_explicit(&s->single_result,0,memory_order_relaxed);
#endif
            atomic_store_explicit(&s->fast_state,FAST_PACK(gen,0,initial),memory_order_release);
            pthread_mutex_unlock(&s->lock);
            next_hint=(idx+1)&SEMA_MASK;
            break;
        }
        pthread_mutex_unlock(&s->lock);
    }
    pthread_mutex_unlock(&reg_lock);
    if (!id) return ERR(28);
    *out=id;
    atomic_fetch_add_explicit(&created,1,memory_order_relaxed);
    printf("Runtime: semaphore id=%u, attr=%u, initial=%d, max=%d\n",id,attr,initial,maximum);
    return 0;
}
static int trace_sema(void) {
    static int v = -1;
    int r = __atomic_load_n(&v, __ATOMIC_RELAXED);
    if (__builtin_expect(r < 0, 0)) {
        r = getenv("BB_TRACE_SEMA") != NULL;
        __atomic_store_n(&v, r, __ATOMIC_RELAXED);
    }
    return r;
}
static void unlink_waiter_locked(Sema *s,Waiter **slot) {
    *slot=(*slot)->next;
    if (!*slot) s->waiters_tail=slot;
}
static int32_t wait_count(uint32_t id,int32_t need,uint32_t *timeout,int block) {
    ensure_sema_init();
    uint32_t expected_gen=(uint32_t)(id>>SEMA_BITS);
    if (__builtin_expect(!expected_gen,0)) return ERR(3);
    if (__builtin_expect(need>0,1)) {
        Sema *fs=&slots[id & SEMA_MASK];
        uint64_t cur=atomic_load_explicit(&fs->fast_state,memory_order_acquire);
        while (FAST_GEN(cur)==expected_gen && !(cur & (FAST_HAS_WAITERS | FAST_SINGLE_WAITER))) {
            int32_t cnt=FAST_COUNT(cur);
            if (cnt<need) break;
            uint64_t next=FAST_PACK(expected_gen,0,cnt-need);
            if (atomic_compare_exchange_weak_explicit(&fs->fast_state,&cur,next,
                    memory_order_acquire,memory_order_acquire)) {
                if (__builtin_expect(sema_stats_enabled,0))
                    atomic_fetch_add_explicit(&acquired,1,memory_order_relaxed);
                return 0;
            }
        }
        if (!block && FAST_GEN(cur)==expected_gen && !(cur & FAST_HAS_WAITERS) &&
            FAST_COUNT(cur)<need) {
            int32_t max_val=atomic_load_explicit(&fs->maximum,memory_order_relaxed);
            if (need<=max_val) return ERR(16);
        }
#ifdef __APPLE__
        if (block && need==1 && (!timeout || *timeout>0) &&
            cur==FAST_PACK(expected_gen,0,0) && fs->single_dsem!=NULL) {
            uint32_t expected_inflight=0;
            if (atomic_compare_exchange_strong_explicit(&fs->single_inflight,&expected_inflight,1u,
                    memory_order_acq_rel,memory_order_relaxed)) {
                uint64_t expect_state=FAST_PACK(expected_gen,0,0);
                uint64_t parked_state=expect_state | FAST_SINGLE_WAITER;
                if (atomic_compare_exchange_strong_explicit(&fs->fast_state,&expect_state,parked_state,
                        memory_order_acq_rel,memory_order_acquire)) {
                    if (__builtin_expect(trace_sema(),0))
                        fprintf(stderr,"Runtime: single-waiter wait on semaphore %u\n",id);
                    if (__builtin_expect(sema_stats_enabled,0))
                        atomic_fetch_add_explicit(&contended,1,memory_order_relaxed);
                    const int timing=runtime_wait_timing_enabled();
                    const uint64_t wait_start=timing ? runtime_wait_clock() : 0;
                    uint64_t single_deadline=0;
                    dispatch_time_t dtime=DISPATCH_TIME_FOREVER;
                    if (timeout) {
                        uint64_t ns=(uint64_t)*timeout*1000ULL;
                        single_deadline=now_ns()+ns;
                        dtime=dispatch_time(DISPATCH_TIME_NOW,(int64_t)ns);
                    }
                    long dw=dispatch_semaphore_wait(fs->single_dsem,dtime);
                    int32_t res;
                    if (dw!=0) {
                        uint64_t tcur=atomic_load_explicit(&fs->fast_state,memory_order_acquire);
                        int cleared_by_us=0;
                        while ((tcur & FAST_SINGLE_WAITER) && FAST_GEN(tcur)==expected_gen) {
                            if (atomic_compare_exchange_weak_explicit(&fs->fast_state,&tcur,
                                    tcur & ~FAST_SINGLE_WAITER,
                                    memory_order_acq_rel,memory_order_acquire)) {
                                cleared_by_us=1;
                                break;
                            }
                        }
                        if (cleared_by_us) {
                            res=ERR(60);
                            if (__builtin_expect(sema_stats_enabled,0))
                                atomic_fetch_add_explicit(&timed_out,1,memory_order_relaxed);
                        } else {
                            dispatch_semaphore_wait(fs->single_dsem,DISPATCH_TIME_FOREVER);
                            res=atomic_load_explicit(&fs->single_result,memory_order_acquire);
                        }
                    } else {
                        res=atomic_load_explicit(&fs->single_result,memory_order_acquire);
                    }
                    if (timing) runtime_wait_note(2,runtime_wait_clock()-wait_start);
                    atomic_store_explicit(&fs->single_inflight,0u,memory_order_release);
                    if (res==SINGLE_REQUEUE) {
                        if (timeout) {
                            uint64_t now=now_ns();
                            if (now>=single_deadline) {
                                *timeout=0;
                                if (__builtin_expect(sema_stats_enabled,0))
                                    atomic_fetch_add_explicit(&timed_out,1,memory_order_relaxed);
                                return ERR(60);
                            }
                            uint32_t rem=(uint32_t)((single_deadline-now)/1000ULL);
                            *timeout=rem ? rem : 1u;
                        }
                    } else {
                        if (!res && __builtin_expect(sema_stats_enabled,0))
                            atomic_fetch_add_explicit(&acquired,1,memory_order_relaxed);
                        if (timeout) {
                            uint64_t now=now_ns();
                            *timeout=res ? 0 : (uint32_t)(now>=single_deadline ? 0 : (single_deadline-now)/1000ULL);
                        }
                        return res;
                    }
                } else {
                    atomic_store_explicit(&fs->single_inflight,0u,memory_order_release);
                    if (FAST_GEN(expect_state)==expected_gen &&
                        !(expect_state & (FAST_HAS_WAITERS | FAST_SINGLE_WAITER)) &&
                        FAST_COUNT(expect_state)>=1) {
                        uint64_t next=FAST_PACK(expected_gen,0,FAST_COUNT(expect_state)-1);
                        if (atomic_compare_exchange_strong_explicit(&fs->fast_state,&expect_state,next,
                                memory_order_acquire,memory_order_relaxed)) {
                            if (__builtin_expect(sema_stats_enabled,0))
                                atomic_fetch_add_explicit(&acquired,1,memory_order_relaxed);
                            return 0;
                        }
                    }
                }
            }
        }
#endif
    }
    Sema *s=lookup_and_lock(id);
    if (!s) return ERR(3);
    freeze_count_locked(s);
    int32_t result=0;
    int32_t max_val=atomic_load_explicit(&s->maximum,memory_order_relaxed);
    if (need<=0 || need>max_val) { result=ERR(22); publish_count_locked(s); }
    else if (s->count>=need) {
        s->count-=need;
        publish_count_locked(s);
        if (__builtin_expect(sema_stats_enabled,0))
            atomic_fetch_add_explicit(&acquired,1,memory_order_relaxed);
    }
    else if (!block) { result=ERR(16); publish_count_locked(s); }
    else if (timeout && !*timeout) {
        result=ERR(60);
        publish_count_locked(s);
        if (__builtin_expect(sema_stats_enabled,0))
            atomic_fetch_add_explicit(&timed_out,1,memory_order_relaxed);
    }
    else {
        /* Priority-ordered semaphores (attr 2) are served FIFO: there is no
           PS4 priority scheduler, host threads run at equal priority. */
        if (__builtin_expect(trace_sema(), 0)) fprintf(stderr,"Runtime: blocking wait on semaphore %u (need %d, count %d)\n",id,need,s->count); /* deadlock diagnosis */
        if (__builtin_expect(sema_stats_enabled,0))
            atomic_fetch_add_explicit(&contended,1,memory_order_relaxed);
        Waiter w={.need=need,.event=thread_cond()};
        *s->waiters_tail=&w;
        s->waiters_tail=&w.next;
        ++s->active;
        const int timing=runtime_wait_timing_enabled();
        const uint64_t wait_start=timing ? runtime_wait_clock() : 0;
        uint64_t deadline=timeout ? now_ns()+(uint64_t)*timeout*1000 : 0;
        struct timespec end={.tv_sec=(time_t)(deadline/1000000000),.tv_nsec=(long)(deadline%1000000000)};
        while (!w.done) {
            int e=timeout ? bb_cond_timedwait_monotonic(w.event,&s->lock,&end) : pthread_cond_wait(w.event,&s->lock);
            if (e==ETIMEDOUT && !w.done) {
                Waiter **p=&s->waiters_head;
                while (*p!=&w) p=&(*p)->next;
                unlink_waiter_locked(s,p); w.result=ERR(60); w.done=1;
                if (!s->waiters_head && !s->deleted) publish_count_locked(s);
                if (__builtin_expect(sema_stats_enabled,0))
                    atomic_fetch_add_explicit(&timed_out,1,memory_order_relaxed);
            } else if (e!=ETIMEDOUT) host_check(e);
        }
        if (timing) runtime_wait_note(2,runtime_wait_clock()-wait_start);
        result=w.result;
        if (!result && __builtin_expect(sema_stats_enabled,0))
            atomic_fetch_add_explicit(&acquired,1,memory_order_relaxed);
        if (timeout) {
            uint64_t now=now_ns();
            *timeout=result ? 0 : (uint32_t)(now>=deadline ? 0 : (deadline-now)/1000);
        }
        --s->active;
    }
    pthread_mutex_unlock(&s->lock);
    return result;
}
static ABI int32_t sem_wait(uint32_t id,int32_t need,uint32_t *timeout) { return wait_count(id,need,timeout,1); }
static ABI int32_t sem_poll(uint32_t id,int32_t need) { return wait_count(id,need,NULL,0); }
static ABI int32_t sem_signal(uint32_t id,int32_t count) {
    ensure_sema_init();
    uint32_t expected_gen=(uint32_t)(id>>SEMA_BITS);
    if (__builtin_expect(!expected_gen,0)) return ERR(3);
    if (__builtin_expect(count>0,1)) {
        Sema *fs=&slots[id & SEMA_MASK];
        uint64_t cur=atomic_load_explicit(&fs->fast_state,memory_order_acquire);
        int32_t max_val=atomic_load_explicit(&fs->maximum,memory_order_relaxed);
        while (FAST_GEN(cur)==expected_gen && !(cur & FAST_HAS_WAITERS)) {
#ifdef __APPLE__
            if (cur & FAST_SINGLE_WAITER) {
                if (count>max_val) break;
                uint64_t next=FAST_PACK(expected_gen,0,count-1);
                if (atomic_compare_exchange_weak_explicit(&fs->fast_state,&cur,next,
                        memory_order_acq_rel,memory_order_acquire)) {
                    atomic_store_explicit(&fs->single_result,0,memory_order_release);
                    dispatch_semaphore_signal(fs->single_dsem);
                    if (__builtin_expect(sema_stats_enabled,0))
                        atomic_fetch_add_explicit(&signaled,1,memory_order_relaxed);
                    return 0;
                }
                continue;
            }
#endif
            int32_t cnt=FAST_COUNT(cur);
            if (count>max_val-cnt) break;
            uint64_t next=FAST_PACK(expected_gen,0,cnt+count);
            if (atomic_compare_exchange_weak_explicit(&fs->fast_state,&cur,next,
                    memory_order_release,memory_order_acquire)) {
                if (__builtin_expect(sema_stats_enabled,0))
                    atomic_fetch_add_explicit(&signaled,1,memory_order_relaxed);
                return 0;
            }
        }
    }
    Sema *s=lookup_and_lock(id);
    if (!s) return ERR(3);
    freeze_count_locked(s);
    int32_t result=0;
    int32_t max_val=atomic_load_explicit(&s->maximum,memory_order_relaxed);
    if (count<=0 || count>max_val-s->count) result=ERR(22);
    else {
        s->count+=count;
        if (__builtin_expect(sema_stats_enabled,0))
            atomic_fetch_add_explicit(&signaled,1,memory_order_relaxed);
        Waiter **p=&s->waiters_head;
        while (*p) {
            Waiter *w=*p;
            if (w->need>s->count) { p=&w->next; continue; }
            s->count-=w->need; unlink_waiter_locked(s,p); w->done=1;
            host_check(pthread_cond_signal(w->event));
        }
    }
    publish_count_locked(s);
    pthread_mutex_unlock(&s->lock);
    return result;
}
static int32_t wake_all(Sema *s,int32_t result) {
    int32_t count=0;
    while (s->waiters_head) {
        Waiter *w=s->waiters_head; unlink_waiter_locked(s,&s->waiters_head);
        w->result=result; w->done=1; ++count;
        host_check(pthread_cond_signal(w->event));
    }
    return count;
}
static ABI int32_t sem_cancel(uint32_t id,int32_t count,int32_t *waiters) {
    Sema *s=lookup_and_lock(id);
    if (!s) return ERR(3);
    int32_t result=0;
    if (count>atomic_load_explicit(&s->maximum,memory_order_relaxed)) result=ERR(22);
    else {
        /* Clear live_gen before waking waiters so concurrent fast-path callers fall back to s->lock. */
        uint64_t prev=atomic_exchange_explicit(&s->fast_state,0,memory_order_acq_rel);
        int32_t n=wake_all(s,ERR(85));
#ifdef __APPLE__
        if (prev & FAST_SINGLE_WAITER) {
            atomic_store_explicit(&s->single_result,ERR(85),memory_order_release);
            dispatch_semaphore_signal(s->single_dsem);
            ++n;
        }
#else
        (void)prev;
#endif
        if (waiters) *waiters=n;
        s->count=count<0 ? s->initial : count;
        publish_count_locked(s);
    }
    pthread_mutex_unlock(&s->lock);
    return result;
}
static ABI int32_t sem_delete(uint32_t id) {
    Sema *s=lookup_and_lock(id);
    if (!s) return ERR(3);
    s->deleted=1;
    uint64_t prev=atomic_exchange_explicit(&s->fast_state,0,memory_order_acq_rel);
    atomic_fetch_add_explicit(&deleted,1,memory_order_relaxed);
    wake_all(s,ERR(13));
#ifdef __APPLE__
    if (prev & FAST_SINGLE_WAITER) {
        atomic_store_explicit(&s->single_result,ERR(13),memory_order_release);
        dispatch_semaphore_signal(s->single_dsem);
    }
#else
    (void)prev;
#endif
    pthread_mutex_unlock(&s->lock);
    return 0;
}
int32_t runtime_sema_wait_host(uint32_t id,int32_t need,uint32_t *timeout) {
    return wait_count(id,need,timeout,1);
}
int32_t runtime_sema_signal_host(uint32_t id,int32_t count) {
    return sem_signal(id,count);
}
/* Read-only test/diagnostic snapshot, not exposed to guest code. */
unsigned runtime_sema_waiters(uint32_t id) {
    Sema *s=lookup_and_lock(id);
    if (!s) return 0;
    unsigned n=0;
    for (Waiter *w=s->waiters_head;w;w=w->next) ++n;
    pthread_mutex_unlock(&s->lock);
    return n;
}
uintptr_t runtime_sema_resolve(const char *name) {
    if (!strcmp(name,"188x57JYp0g#p#J")) return (uintptr_t)sem_create;
    if (!strcmp(name,"Zxa0VhQVTsk#p#J")) return (uintptr_t)sem_wait;
    if (!strcmp(name,"4czppHBiriw#p#J")) return (uintptr_t)sem_signal;
    if (!strcmp(name,"12wOHk8ywb0#p#J")) return (uintptr_t)sem_poll;
    if (!strcmp(name,"4DM06U2BNEY#p#J")) return (uintptr_t)sem_cancel;
    if (!strcmp(name,"R1Jvn8bSCW8#p#J")) return (uintptr_t)sem_delete;
    return 0;
}
void runtime_sema_report(void) {
    printf("Runtime: semaphores created=%zu, deleted=%zu, acquired=%zu, signals=%zu, timeouts=%zu, contended=%zu\n",
           atomic_load_explicit(&created,memory_order_relaxed),
           atomic_load_explicit(&deleted,memory_order_relaxed),
           atomic_load_explicit(&acquired,memory_order_relaxed),
           atomic_load_explicit(&signaled,memory_order_relaxed),
           atomic_load_explicit(&timed_out,memory_order_relaxed),
           atomic_load_explicit(&contended,memory_order_relaxed));
}
#else
uintptr_t runtime_sema_resolve(const char *name) { (void)name; return 0; }
void runtime_sema_report(void) { puts("Runtime: Windows semaphore backend not implemented"); }
unsigned runtime_sema_waiters(uint32_t id) { (void)id; return 0; }
int32_t runtime_sema_wait_host(uint32_t id,int32_t need,uint32_t *timeout) { (void)id; (void)need; (void)timeout; return -1; }
int32_t runtime_sema_signal_host(uint32_t id,int32_t count) { (void)id; (void)count; return -1; }
#endif
