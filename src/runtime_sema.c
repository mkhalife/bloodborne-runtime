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
#define ERR(n) ((int32_t)(UINT32_C(0x80020000)|(n)))
#define SEMA_BITS 11
#define SEMA_SLOTS (1u << SEMA_BITS)
#define SEMA_MASK (SEMA_SLOTS - 1u)
#define SEMA_GEN_MAX (1u << (32 - SEMA_BITS))
typedef struct Waiter {
    int32_t need, result;
    int done;
    pthread_cond_t *event;
    struct Waiter *next;
} Waiter;
typedef struct Sema {
    pthread_mutex_t lock;
    uint32_t id, gen, attr;
    int32_t count, initial, maximum;
    unsigned active;
    int deleted;
    Waiter *first;
} Sema;
static Sema slots[SEMA_SLOTS];
static pthread_mutex_t reg_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t init_once=PTHREAD_ONCE_INIT;
static pthread_key_t waiter_cond_key;
static uint32_t next_hint=1;
static _Atomic size_t created, deleted, acquired, signaled, timed_out, contended;
static void host_check(int e) {
    if (e) { fprintf(stderr,"STOP: semaphore host error %d\n",e); exit(21); }
}
static void waiter_cond_dtor(void *p) {
    pthread_cond_t *c=p;
    if (!c) return;
    pthread_cond_destroy(c);
    free(c);
}
static void init_sema_subsystem(void) {
    for (uint32_t i=0;i<SEMA_SLOTS;++i) host_check(pthread_mutex_init(&slots[i].lock,NULL));
    host_check(pthread_key_create(&waiter_cond_key,waiter_cond_dtor));
}
static pthread_cond_t *thread_cond(void) {
    pthread_once(&init_once,init_sema_subsystem);
    pthread_cond_t *c=pthread_getspecific(waiter_cond_key);
    if (!c) {
        c=calloc(1,sizeof(*c));
        if (!c) { fputs("STOP: out of memory allocating semaphore condvar\n",stderr); exit(21); }
        host_check(bb_cond_init_monotonic(c));
        host_check(pthread_setspecific(waiter_cond_key,c));
    }
    return c;
}
static Sema *lookup_and_lock(uint32_t id) {
    pthread_once(&init_once,init_sema_subsystem);
    if (!id) return NULL;
    Sema *s=&slots[id & SEMA_MASK];
    pthread_mutex_lock(&s->lock);
    if (s->id!=id || s->deleted) { pthread_mutex_unlock(&s->lock); return NULL; }
    return s;
}
static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) { perror("clock_gettime"); exit(1); }
    return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
}
static ABI int32_t sem_create(uint32_t *out,const char *name,uint32_t attr,
                              int32_t initial,int32_t maximum,const void *options) {
    if (!out || !name || attr>2 || initial<0 || maximum<=0 || initial>maximum) return ERR(22);
    if (options) { fputs("STOP: semaphore options are not implemented\n",stderr); exit(21); }
    pthread_once(&init_once,init_sema_subsystem);
    pthread_mutex_lock(&reg_lock);
    uint32_t id=0;
    for (uint32_t step=0;step<SEMA_SLOTS;++step) {
        uint32_t idx=(next_hint+step)&SEMA_MASK;
        Sema *s=&slots[idx];
        pthread_mutex_lock(&s->lock);
        if (s->id==0 || (s->deleted && s->active==0)) {
            uint32_t gen=s->gen+1;
            if (gen==0 || gen>=SEMA_GEN_MAX) gen=1;
            s->gen=gen;
            id=(gen<<SEMA_BITS)|idx;
            s->id=id; s->attr=attr; s->count=s->initial=initial; s->maximum=maximum;
            s->deleted=0; s->first=NULL;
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
static int32_t wait_count(uint32_t id,int32_t need,uint32_t *timeout,int block) {
    Sema *s=lookup_and_lock(id);
    if (!s) return ERR(3);
    int32_t result=0;
    if (need<=0 || need>s->maximum) result=ERR(22);
    else if (s->count>=need) { s->count-=need; atomic_fetch_add_explicit(&acquired,1,memory_order_relaxed); }
    else if (!block) result=ERR(16);
    else if (timeout && !*timeout) { result=ERR(60); atomic_fetch_add_explicit(&timed_out,1,memory_order_relaxed); }
    else {
        /* Priority-ordered semaphores (attr 2) are served FIFO: there is no
           PS4 priority scheduler, host threads run at equal priority. */
        if (__builtin_expect(trace_sema(), 0)) fprintf(stderr,"Runtime: blocking wait on semaphore %u (need %d, count %d)\n",id,need,s->count); /* deadlock diagnosis */
        atomic_fetch_add_explicit(&contended,1,memory_order_relaxed);
        Waiter w={.need=need,.event=thread_cond()};
        Waiter **tail=&s->first;
        while (*tail) tail=&(*tail)->next;
        *tail=&w; ++s->active;
        const uint64_t wait_start=runtime_wait_clock();
        uint64_t deadline=timeout ? now_ns()+(uint64_t)*timeout*1000 : 0;
        struct timespec end={.tv_sec=(time_t)(deadline/1000000000),.tv_nsec=(long)(deadline%1000000000)};
        while (!w.done) {
            int e=timeout ? bb_cond_timedwait_monotonic(w.event,&s->lock,&end) : pthread_cond_wait(w.event,&s->lock);
            if (e==ETIMEDOUT && !w.done) {
                Waiter **p=&s->first;
                while (*p!=&w) p=&(*p)->next;
                *p=w.next; w.result=ERR(60); w.done=1;
                atomic_fetch_add_explicit(&timed_out,1,memory_order_relaxed);
            } else if (e!=ETIMEDOUT) host_check(e);
        }
        runtime_wait_note(2,runtime_wait_clock()-wait_start);
        result=w.result;
        if (!result) atomic_fetch_add_explicit(&acquired,1,memory_order_relaxed);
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
    Sema *s=lookup_and_lock(id);
    if (!s) return ERR(3);
    int32_t result=0;
    if (count<=0 || count>s->maximum-s->count) result=ERR(22);
    else {
        s->count+=count; atomic_fetch_add_explicit(&signaled,1,memory_order_relaxed);
        Waiter **p=&s->first;
        while (*p) {
            Waiter *w=*p;
            if (w->need>s->count) { p=&w->next; continue; }
            s->count-=w->need; *p=w->next; w->done=1;
            host_check(pthread_cond_signal(w->event));
        }
    }
    pthread_mutex_unlock(&s->lock);
    return result;
}
static int32_t wake_all(Sema *s,int32_t result) {
    int32_t count=0;
    while (s->first) {
        Waiter *w=s->first; s->first=w->next;
        w->result=result; w->done=1; ++count;
        host_check(pthread_cond_signal(w->event));
    }
    return count;
}
static ABI int32_t sem_cancel(uint32_t id,int32_t count,int32_t *waiters) {
    Sema *s=lookup_and_lock(id);
    if (!s) return ERR(3);
    int32_t result=0;
    if (count>s->maximum) result=ERR(22);
    else {
        int32_t n=wake_all(s,ERR(85));
        if (waiters) *waiters=n;
        s->count=count<0 ? s->initial : count;
    }
    pthread_mutex_unlock(&s->lock);
    return result;
}
static ABI int32_t sem_delete(uint32_t id) {
    Sema *s=lookup_and_lock(id);
    if (!s) return ERR(3);
    s->deleted=1;
    atomic_fetch_add_explicit(&deleted,1,memory_order_relaxed);
    wake_all(s,ERR(13));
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
    for (Waiter *w=s->first;w;w=w->next) ++n;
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
