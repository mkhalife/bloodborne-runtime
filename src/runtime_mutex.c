/* Linux pthread-backed opaque PS4 mutex handles. No guest threads yet. */
#define _GNU_SOURCE
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <pthread.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <time.h>
typedef struct { int unused; } GuestAttr; /* Handle stores type (1..4) tagged as pointer. */
enum {
    MUTEX_KIND_ERRORCHECK = 0,
    MUTEX_KIND_RECURSIVE = 1,
    MUTEX_KIND_NORMAL = 2,
    MUTEX_KIND_COUNT = 3,
    MUTEX_POOL_CAP = 64,
};
typedef struct GuestMutex {
    pthread_mutex_t native;
    struct GuestMutex *next_free;
    _Atomic uint64_t owner_tag;
    uint32_t rec_depth;
    uint8_t kind;
} GuestMutex;
typedef struct TlsMutexPool {
    GuestMutex *free_list[MUTEX_KIND_COUNT];
    unsigned count[MUTEX_KIND_COUNT];
} TlsMutexPool;
static _Atomic size_t created, locks, unlocks;
static _Atomic uint64_t next_thread_tag = 1;
static pthread_once_t mutex_attr_once = PTHREAD_ONCE_INIT;
static _Atomic int mutex_attrs_ready;
static pthread_mutexattr_t attr_errorcheck, attr_recursive, attr_normal;
static pthread_key_t mutex_pool_key;
static int fast_normal_mutex;
static int mutex_stats_enabled;
static int pthread_probe_enabled;
static _Thread_local uint64_t tls_thread_tag;
static _Thread_local TlsMutexPool *tls_pool;
static _Thread_local bool tls_pool_exiting;
static inline uint64_t current_thread_tag(void) {
    uint64_t t = tls_thread_tag;
    if (__builtin_expect(!t, 0)) {
        t = atomic_fetch_add_explicit(&next_thread_tag, 1, memory_order_relaxed);
        tls_thread_tag = t;
    }
    return t;
}
static void mutex_pool_dtor(void *p) {
    tls_pool_exiting = true;
    tls_pool = NULL;
    TlsMutexPool *pool = p;
    if (!pool) return;
    for (int k = 0; k < MUTEX_KIND_COUNT; ++k) {
        GuestMutex *m = pool->free_list[k];
        while (m) {
            GuestMutex *next = m->next_free;
            pthread_mutex_destroy(&m->native);
            free(m);
            m = next;
        }
    }
    free(pool);
}
static void init_mutex_attrs(void) {
    pthread_mutexattr_init(&attr_errorcheck);
    pthread_mutexattr_settype(&attr_errorcheck, PTHREAD_MUTEX_ERRORCHECK);
    pthread_mutexattr_init(&attr_recursive);
    pthread_mutexattr_settype(&attr_recursive, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutexattr_init(&attr_normal);
    pthread_mutexattr_settype(&attr_normal, PTHREAD_MUTEX_NORMAL);
    pthread_key_create(&mutex_pool_key, mutex_pool_dtor);
    const char *fn = getenv("BB_MUTEX_FAST_NORMAL");
    fast_normal_mutex = (fn && fn[0] == '1');
    const char *st = getenv("BB_MUTEX_STATS");
    mutex_stats_enabled = (st && st[0] == '1');
    const char *pr = getenv("BB_PTHREAD_PROBE");
    pthread_probe_enabled = (pr && pr[0] == '1');
    atomic_store_explicit(&mutex_attrs_ready, 1, memory_order_release);
}
static inline void ensure_mutex_attrs(void) {
    if (__builtin_expect(!atomic_load_explicit(&mutex_attrs_ready, memory_order_acquire), 0))
        pthread_once(&mutex_attr_once, init_mutex_attrs);
}
static TlsMutexPool *get_tls_pool(void) {
    if (__builtin_expect(tls_pool_exiting, 0)) return NULL;
    TlsMutexPool *pool = tls_pool;
    if (__builtin_expect(!pool, 0)) {
        pool = calloc(1, sizeof(*pool));
        if (!pool) return NULL;
        if (pthread_setspecific(mutex_pool_key, pool) != 0) {
            free(pool);
            return NULL;
        }
        tls_pool = pool;
    }
    return pool;
}
static int alloc_mutex(uint8_t kind, GuestMutex **out) {
    TlsMutexPool *pool = get_tls_pool();
    if (pool) {
        GuestMutex *m = pool->free_list[kind];
        if (m) {
            pool->free_list[kind] = m->next_free;
            --pool->count[kind];
            m->next_free = NULL;
            atomic_store_explicit(&m->owner_tag, 0, memory_order_relaxed);
            m->rec_depth = 0;
            *out = m;
            return 0;
        }
    }
    GuestMutex *m = malloc(sizeof(*m));
    if (!m) return ENOMEM;
    const pthread_mutexattr_t *native_attr =
        kind == MUTEX_KIND_RECURSIVE ? &attr_recursive
        : kind == MUTEX_KIND_NORMAL ? &attr_normal
        : &attr_errorcheck;
    int e = pthread_mutex_init(&m->native, native_attr);
    if (e) { free(m); return e; }
    m->next_free = NULL;
    atomic_init(&m->owner_tag, 0);
    m->rec_depth = 0;
    m->kind = kind;
    *out = m;
    return 0;
}
static void release_mutex(GuestMutex *m) {
    TlsMutexPool *pool = get_tls_pool();
    if (pool && pool->count[m->kind] < MUTEX_POOL_CAP) {
        m->next_free = pool->free_list[m->kind];
        pool->free_list[m->kind] = m;
        ++pool->count[m->kind];
    } else {
        pthread_mutex_destroy(&m->native);
        free(m);
    }
}
/* Error-only diagnostics: no handle values or guest memory are recorded. */
static int32_t orbis_error_at(int e, const char *operation, const char *reason) {
    if (!e) return 0;
    if (e == EINVAL) {
        ensure_mutex_attrs();
        if (__builtin_expect(pthread_probe_enabled, 0)) {
            const char *name = runtime_thread_name();
            fprintf(stderr, "Pthread probe: %s returned EINVAL (%s), thread %s\n",
                    operation, reason ? reason : "native or argument validation",
                    name && *name ? name : "unknown");
        }
    }
    unsigned code;
    switch (e) {
    case EPERM: code=1; break;
    case ENOMEM: code=12; break;
    case EBUSY: code=16; break;
    case EINVAL: code=22; break;
    case EAGAIN: code=35; break;
    case EDEADLK: code=11; break;
    default: fprintf(stderr, "STOP: unmapped host pthread error %d\n", e); exit(21);
    }
    return (int32_t)(UINT32_C(0x80020000) | code);
}
#define orbis_error(e) orbis_error_at((e), __func__, NULL)
static int valid_attr(GuestAttr **attr) {
    if (!attr) return 0;
    uintptr_t v = (uintptr_t)*attr;
    return v >= 1 && v <= 4;
}
static ABI int32_t attr_init(GuestAttr **out) {
    if (!out) return orbis_error(EINVAL);
    *out = (GuestAttr *)(uintptr_t)1;
    return 0;
}
static ABI int32_t attr_type(GuestAttr **attr, int type) {
    if (!valid_attr(attr) || type < 1 || type > 4) return orbis_error(EINVAL);
    *attr = (GuestAttr *)(uintptr_t)type;
    return 0;
}
/* Priority protocols need a PS4 scheduler; the value is validated and recorded only. */
static ABI int32_t attr_protocol(GuestAttr **attr, int protocol) {
    if (!valid_attr(attr) || protocol < 0 || protocol > 2) return orbis_error(EINVAL);
    return 0;
}
static ABI int32_t attr_destroy(GuestAttr **attr) {
    if (!valid_attr(attr)) return orbis_error(EINVAL);
    *attr = NULL;
    return 0;
}
static ABI int32_t mutex_init(GuestMutex **out, GuestAttr **attr, const char *name) {
    (void)name;
    if (!out || (attr && !valid_attr(attr))) return orbis_error(EINVAL);
    ensure_mutex_attrs();
    int type = attr ? (int)(uintptr_t)*attr : 1;
    uint8_t kind = (type == 2) ? MUTEX_KIND_RECURSIVE
                 : (type == 3 || fast_normal_mutex) ? MUTEX_KIND_NORMAL
                 : MUTEX_KIND_ERRORCHECK;
    GuestMutex *mutex = NULL;
    int e = alloc_mutex(kind, &mutex);
    if (e) return orbis_error(e);
    __atomic_store_n(out, mutex, __ATOMIC_RELEASE);
    if (__builtin_expect(mutex_stats_enabled, 0)) atomic_fetch_add_explicit(&created, 1, memory_order_relaxed);
    return 0;
}
static pthread_mutex_t static_init = PTHREAD_MUTEX_INITIALIZER;
/* Bounded diagnostic history, independent of native mutex lifetime. */
typedef struct { GuestMutex **slot; uint64_t ns; char thread[32]; } MutexDestruction;
static pthread_mutex_t destruction_lock = PTHREAD_MUTEX_INITIALIZER;
static MutexDestruction destructions[128];
static size_t destruction_next;
static void probe_destruction(GuestMutex **slot, int record) {
    if (__builtin_expect(!pthread_probe_enabled, 1)) return;
    pthread_mutex_lock(&destruction_lock);
    if (record) {
        MutexDestruction *d = &destructions[destruction_next++ % 128];
        *d = (MutexDestruction){.slot = slot, .ns = runtime_wait_clock()};
        const char *name = runtime_thread_name();
        snprintf(d->thread, sizeof(d->thread), "%s", name && *name ? name : "unknown");
    } else {
        for (size_t n = 0; n < 128 && n < destruction_next; ++n) {
            const MutexDestruction *d = &destructions[(destruction_next - 1 - n) % 128];
            if (d->slot == slot) {
                fprintf(stderr, "Pthread probe: mutex destruction by %s %.3f ms before invalid use\n",
                        d->thread, (double)(runtime_wait_clock() - d->ns) / 1000000.0);
                break;
            }
        }
    }
    pthread_mutex_unlock(&destruction_lock);
}
/* Statically initialized handles (0/1) are created once, even under contention. */
static int32_t ensure_mutex(GuestMutex **mutex, GuestMutex **out, const char *operation) {
    if (!mutex) return orbis_error_at(EINVAL, operation, "null handle slot");
    GuestMutex *m = __atomic_load_n(mutex, __ATOMIC_ACQUIRE);
    uintptr_t value = (uintptr_t)m;
    if (value == 2) {
        probe_destruction(mutex, 0);
        return orbis_error_at(EINVAL, operation, "destroyed handle");
    }
    if (value >= 2) { *out = m; return 0; }
    pthread_mutex_lock(&static_init);
    int32_t e = 0;
    m = __atomic_load_n(mutex, __ATOMIC_ACQUIRE);
    if ((uintptr_t)m == 2) {
        e = orbis_error_at(EINVAL, operation, "destroyed handle");
    } else if ((uintptr_t)m < 2) {
        e = mutex_init(&m, NULL, NULL);
        if (!e) __atomic_store_n(mutex, m, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&static_init);
    if (!e) *out = m;
    return e;
}
static ABI int32_t mutex_lock(GuestMutex **mutex) {
    GuestMutex *m = NULL;
    int32_t e = ensure_mutex(mutex, &m, __func__);
    if (e) return e;
    int r = pthread_mutex_trylock(&m->native);
    if (r == EBUSY) { /* contended: timed for the wait profile */
        const int timing = runtime_wait_timing_enabled();
        const uint64_t start = timing ? runtime_wait_clock() : 0;
        r = pthread_mutex_lock(&m->native);
        if (timing) runtime_wait_note(1, runtime_wait_clock() - start);
    }
    if (!r) {
        if (__builtin_expect(m->kind == MUTEX_KIND_RECURSIVE, 0)) {
            atomic_store_explicit(&m->owner_tag, current_thread_tag(), memory_order_release);
            ++m->rec_depth;
        }
        if (__builtin_expect(mutex_stats_enabled, 0)) atomic_fetch_add_explicit(&locks, 1, memory_order_relaxed);
    }
    return orbis_error(r);
}
static ABI int32_t mutex_trylock(GuestMutex **mutex) {
    GuestMutex *m = NULL;
    int32_t e = ensure_mutex(mutex, &m, __func__);
    if (e) return e;
    int r = pthread_mutex_trylock(&m->native);
    if (!r) {
        if (__builtin_expect(m->kind == MUTEX_KIND_RECURSIVE, 0)) {
            atomic_store_explicit(&m->owner_tag, current_thread_tag(), memory_order_release);
            ++m->rec_depth;
        }
        if (__builtin_expect(mutex_stats_enabled, 0)) atomic_fetch_add_explicit(&locks, 1, memory_order_relaxed);
    }
    return orbis_error(r);
}
static ABI int32_t mutex_unlock(GuestMutex **mutex) {
    if (!mutex) return orbis_error(EINVAL);
    GuestMutex *m = __atomic_load_n(mutex, __ATOMIC_ACQUIRE);
    uintptr_t value = (uintptr_t)m;
    if (value == 2) return orbis_error(EINVAL);
    if (value < 2) return orbis_error(EPERM);
    if (__builtin_expect(m->kind == MUTEX_KIND_RECURSIVE, 0)) {
        uint64_t me = current_thread_tag();
        if (atomic_load_explicit(&m->owner_tag, memory_order_relaxed) != me)
            return orbis_error(EPERM);
        if (--m->rec_depth == 0)
            atomic_store_explicit(&m->owner_tag, 0, memory_order_release);
    }
    int32_t e = orbis_error(pthread_mutex_unlock(&m->native));
    if (!e && __builtin_expect(mutex_stats_enabled, 0)) atomic_fetch_add_explicit(&unlocks, 1, memory_order_relaxed);
    return e;
}
static ABI int32_t mutex_destroy(GuestMutex **mutex) {
    if (!mutex) return orbis_error(EINVAL);
    GuestMutex *m = __atomic_load_n(mutex, __ATOMIC_ACQUIRE);
    uintptr_t value = (uintptr_t)m;
    if (value == 2) return orbis_error(EINVAL);
    if (value < 2) return 0;
    ensure_mutex_attrs();
    int e;
    if (__builtin_expect(m->kind == MUTEX_KIND_RECURSIVE, 0)) {
        if (atomic_load_explicit(&m->owner_tag, memory_order_acquire) != 0) {
            e = EBUSY;
        } else {
            e = pthread_mutex_trylock(&m->native);
            if (!e) {
                if (atomic_load_explicit(&m->owner_tag, memory_order_relaxed) != 0 || m->rec_depth != 0) {
                    pthread_mutex_unlock(&m->native);
                    e = EBUSY;
                } else {
                    pthread_mutex_unlock(&m->native);
                }
            }
        }
    } else {
        e = pthread_mutex_trylock(&m->native);
        if (!e) pthread_mutex_unlock(&m->native);
    }
    if (!e) {
        probe_destruction(mutex, 1);
        __atomic_store_n(mutex, (GuestMutex *)(uintptr_t)2, __ATOMIC_RELEASE);
        release_mutex(m);
    }
    return orbis_error(e);
}
static int deadline_after(struct timespec *end, uint64_t usec) {
    if (clock_gettime(CLOCK_REALTIME, end)) return errno;
    uint64_t ns = (uint64_t)end->tv_nsec + (usec % 1000000) * 1000;
    end->tv_sec += (time_t)(usec / 1000000 + ns / 1000000000);
    end->tv_nsec = (long)(ns % 1000000000);
    return 0;
}
static int32_t timed_error(int e) { return e == ETIMEDOUT ? (int32_t)UINT32_C(0x8002003c) : orbis_error(e); }
static ABI int32_t mutex_timedlock(GuestMutex **mutex, uint32_t usec) {
    GuestMutex *m = NULL;
    int32_t e = ensure_mutex(mutex, &m, __func__);
    if (e) return e;
    struct timespec end;
    if (deadline_after(&end, usec)) return orbis_error(EINVAL);
    int r = bb_mutex_timedlock(&m->native, &end);
    if (!r) {
        if (__builtin_expect(m->kind == MUTEX_KIND_RECURSIVE, 0)) {
            atomic_store_explicit(&m->owner_tag, current_thread_tag(), memory_order_release);
            ++m->rec_depth;
        }
        if (__builtin_expect(mutex_stats_enabled, 0)) atomic_fetch_add_explicit(&locks, 1, memory_order_relaxed);
    }
    return timed_error(r);
}
/* Condition variables: opaque handles over host pthread_cond (CLOCK_REALTIME,
 * like FreeBSD's default), sharing the host mutex behind GuestMutex. */
typedef struct { pthread_cond_t native; } GuestCond;
static _Atomic size_t conds, waits, wakeups;
static ABI int32_t cond_init(GuestCond **out, void **attr, const char *name) {
    (void)attr; (void)name;
    if (!out) return orbis_error(EINVAL);
    GuestCond *c = malloc(sizeof(*c));
    if (!c) return orbis_error(ENOMEM);
    int e = pthread_cond_init(&c->native, NULL);
    if (e) { free(c); return orbis_error(e); }
    *out = c;
    atomic_fetch_add_explicit(&conds, 1, memory_order_relaxed);
    return 0;
}
/* Bloodborne-Android bf1e6cf: read each cond handle once per call and retain recently
 * destroyed conds while other guest threads may still be signaling them. */
#define COND_DESTROYED ((GuestCond *)(uintptr_t)2)
static int32_t ensure_cond(GuestCond **cond, GuestCond **out) {
    if (!cond) return orbis_error(EINVAL);
    GuestCond *c = __atomic_load_n(cond, __ATOMIC_ACQUIRE);
    if (c == COND_DESTROYED) return orbis_error(EINVAL);
    if ((uintptr_t)c > 2) { *out = c; return 0; }
    pthread_mutex_lock(&static_init);
    int32_t e = 0;
    c = __atomic_load_n(cond, __ATOMIC_ACQUIRE);
    if (c == COND_DESTROYED) e = orbis_error(EINVAL);
    else if ((uintptr_t)c < 2) {
        e = cond_init(&c, NULL, NULL);
        if (!e) __atomic_store_n(cond, c, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&static_init);
    if (!e) *out = c;
    return e;
}
static GuestCond *retired_conds[1024];
static size_t retired_cond_next;
static ABI int32_t cond_destroy(GuestCond **cond) {
    if (!cond) return orbis_error(EINVAL);
    GuestCond *c = __atomic_exchange_n(cond, COND_DESTROYED, __ATOMIC_ACQ_REL);
    if (c == COND_DESTROYED) return orbis_error(EINVAL);
    if ((uintptr_t)c < 2) return 0;
    pthread_mutex_lock(&static_init);
    GuestCond *old = retired_conds[retired_cond_next];
    retired_conds[retired_cond_next] = c;
    retired_cond_next = (retired_cond_next + 1) % (sizeof(retired_conds) / sizeof(retired_conds[0]));
    pthread_mutex_unlock(&static_init);
    if (old) { pthread_cond_destroy(&old->native); free(old); }
    return 0;
}
static inline int rec_cond_unwind(GuestMutex *m, uint32_t *saved_depth, uint64_t *saved_owner) {
    if (__builtin_expect(m->kind != MUTEX_KIND_RECURSIVE, 1)) return 0;
    uint64_t me = current_thread_tag();
    if (atomic_load_explicit(&m->owner_tag, memory_order_relaxed) != me)
        return EPERM;
    const uint32_t depth = m->rec_depth;
    *saved_depth = depth;
    *saved_owner = me;
    m->rec_depth = 0;
    atomic_store_explicit(&m->owner_tag, 0, memory_order_release);
    for (uint32_t i = 1; i < depth; ++i)
        pthread_mutex_unlock(&m->native);
    return 0;
}
static inline void rec_cond_restore(GuestMutex *m, uint32_t saved_depth, uint64_t saved_owner) {
    if (__builtin_expect(saved_depth == 0, 1)) return;
    for (uint32_t i = 1; i < saved_depth; ++i)
        pthread_mutex_lock(&m->native);
    m->rec_depth = saved_depth;
    atomic_store_explicit(&m->owner_tag, saved_owner, memory_order_release);
}
static ABI int32_t cond_wait(GuestCond **cond, GuestMutex **mutex) {
    GuestCond *c;
    int32_t e = ensure_cond(cond, &c);
    if (e) return e;
    if (!mutex) return orbis_error(EINVAL);
    GuestMutex *m = __atomic_load_n(mutex, __ATOMIC_ACQUIRE);
    if ((uintptr_t)m < 3) return orbis_error(EINVAL);
    uint32_t saved_depth = 0;
    uint64_t saved_owner = 0;
    if (rec_cond_unwind(m, &saved_depth, &saved_owner)) return orbis_error(EPERM);
    atomic_fetch_add_explicit(&waits, 1, memory_order_relaxed);
    const int timing = runtime_wait_timing_enabled();
    const uint64_t start = timing ? runtime_wait_clock() : 0;
    const int e2 = pthread_cond_wait(&c->native, &m->native);
    if (timing) runtime_wait_note(0, runtime_wait_clock() - start);
    rec_cond_restore(m, saved_depth, saved_owner);
    return orbis_error(e2);
}
static int32_t cond_wait_until(GuestCond **cond, GuestMutex **mutex, const struct timespec *end) {
    GuestCond *c;
    int32_t e = ensure_cond(cond, &c);
    if (e) return e;
    if (!mutex || !end) return orbis_error(EINVAL);
    GuestMutex *m = __atomic_load_n(mutex, __ATOMIC_ACQUIRE);
    if ((uintptr_t)m < 3) return orbis_error(EINVAL);
    uint32_t saved_depth = 0;
    uint64_t saved_owner = 0;
    if (rec_cond_unwind(m, &saved_depth, &saved_owner)) return orbis_error(EPERM);
    atomic_fetch_add_explicit(&waits, 1, memory_order_relaxed);
    const int timing = runtime_wait_timing_enabled();
    const uint64_t start = timing ? runtime_wait_clock() : 0;
    const int e2 = pthread_cond_timedwait(&c->native, &m->native, end);
    if (timing) runtime_wait_note(0, runtime_wait_clock() - start);
    rec_cond_restore(m, saved_depth, saved_owner);
    return timed_error(e2);
}
static ABI int32_t cond_timedwait(GuestCond **cond, GuestMutex **mutex, uint32_t usec) {
    struct timespec end;
    if (deadline_after(&end, usec)) return orbis_error(EINVAL);
    return cond_wait_until(cond, mutex, &end);
}
static ABI int32_t cond_signal(GuestCond **cond) {
    GuestCond *c;
    int32_t e = ensure_cond(cond, &c);
    if (e) return e;
    if (__builtin_expect(mutex_stats_enabled, 0)) atomic_fetch_add_explicit(&wakeups, 1, memory_order_relaxed);
    return orbis_error(pthread_cond_signal(&c->native));
}
static ABI int32_t cond_broadcast(GuestCond **cond) {
    GuestCond *c;
    int32_t e = ensure_cond(cond, &c);
    if (e) return e;
    if (__builtin_expect(mutex_stats_enabled, 0)) atomic_fetch_add_explicit(&wakeups, 1, memory_order_relaxed);
    return orbis_error(pthread_cond_broadcast(&c->native));
}
/* PS4 struct timespec is {int64 sec, int64 nsec}, identical to Linux x86-64. */
typedef struct { int64_t sec, nsec; } GuestTimespec;
static ABI int32_t cond_abs_timedwait(GuestCond **cond, GuestMutex **mutex, const GuestTimespec *abs) {
    if (!abs || abs->nsec < 0 || abs->nsec >= 1000000000) return orbis_error(EINVAL);
    struct timespec end = {.tv_sec = (time_t)abs->sec, .tv_nsec = (long)abs->nsec};
    return cond_wait_until(cond, mutex, &end);
}
/* POSIX pthread APIs return positive guest errno values, unlike scePthread. */
static int32_t posix_result(int32_t result) { return result ? (int32_t)((uint32_t)result & 0xffff) : 0; }
static ABI int32_t posix_attr_init(GuestAttr **out) { return posix_result(attr_init(out)); }
static ABI int32_t posix_attr_type(GuestAttr **attr,int type) { return posix_result(attr_type(attr,type)); }
static ABI int32_t posix_attr_destroy(GuestAttr **attr) { return posix_result(attr_destroy(attr)); }
static ABI int32_t posix_mutex_init(GuestMutex **out,GuestAttr **attr) { return posix_result(mutex_init(out,attr,NULL)); }
static ABI int32_t posix_mutex_destroy(GuestMutex **m) { return posix_result(mutex_destroy(m)); }
static ABI int32_t posix_mutex_lock(GuestMutex **m) { return posix_result(mutex_lock(m)); }
static ABI int32_t posix_mutex_trylock(GuestMutex **m) { return posix_result(mutex_trylock(m)); }
static ABI int32_t posix_mutex_unlock(GuestMutex **m) { return posix_result(mutex_unlock(m)); }
static ABI int32_t posix_cond_init(GuestCond **c, void **a) { return posix_result(cond_init(c, a, NULL)); }
static ABI int32_t posix_cond_destroy(GuestCond **c) { return posix_result(cond_destroy(c)); }
static ABI int32_t posix_cond_wait(GuestCond **c, GuestMutex **m) { return posix_result(cond_wait(c, m)); }
static ABI int32_t posix_cond_timedwait(GuestCond **c, GuestMutex **m, const GuestTimespec *t) { return posix_result(cond_abs_timedwait(c, m, t)); }
static ABI int32_t posix_cond_signal(GuestCond **c) { return posix_result(cond_signal(c)); }
static ABI int32_t posix_cond_broadcast(GuestCond **c) { return posix_result(cond_broadcast(c)); }
uintptr_t runtime_mutex_resolve(const char *name) {
    if (!strcmp(name,"0TyVk4MSLt0#I#J")) return (uintptr_t)posix_cond_init;
    if (!strcmp(name,"RXXqi4CtF8w#I#J")) return (uintptr_t)posix_cond_destroy;
    if (!strcmp(name,"Op8TBGY5KHg#I#J")) return (uintptr_t)posix_cond_wait;
    if (!strcmp(name,"27bAgiJmOh0#I#J")) return (uintptr_t)posix_cond_timedwait;
    if (!strcmp(name,"2MOy+rUfuhQ#I#J")) return (uintptr_t)posix_cond_signal;
    if (!strcmp(name,"mkx2fVhNMsg#I#J")) return (uintptr_t)posix_cond_broadcast;
    if (!strcmp(name,"2Tb92quprl0#p#J")) return (uintptr_t)cond_init;
    if (!strcmp(name,"g+PZd2hiacg#p#J")) return (uintptr_t)cond_destroy;
    if (!strcmp(name,"WKAXJ4XBPQ4#p#J")) return (uintptr_t)cond_wait;
    if (!strcmp(name,"BmMjYxmew1w#p#J")) return (uintptr_t)cond_timedwait;
    if (!strcmp(name,"kDh-NfxgMtE#p#J")) return (uintptr_t)cond_signal;
    if (!strcmp(name,"JGgj7Uvrl+A#p#J")) return (uintptr_t)cond_broadcast;
    if (!strcmp(name,"IafI2PxcPnQ#p#J")) return (uintptr_t)mutex_timedlock;
    if (!strcmp(name,"dQHWEsJtoE4#I#J")) return (uintptr_t)posix_attr_init;
    if (!strcmp(name,"mDmgMOGVUqg#I#J")) return (uintptr_t)posix_attr_type;
    if (!strcmp(name,"HF7lK46xzjY#I#J")) return (uintptr_t)posix_attr_destroy;
    if (!strcmp(name,"ttHNfU+qDBU#I#J")) return (uintptr_t)posix_mutex_init;
    if (!strcmp(name,"ltCfaGr2JGE#I#J")) return (uintptr_t)posix_mutex_destroy;
    if (!strcmp(name,"7H0iTOciTLo#I#J")) return (uintptr_t)posix_mutex_lock;
    if (!strcmp(name,"K-jXhbt2gn4#I#J")) return (uintptr_t)posix_mutex_trylock;
    if (!strcmp(name,"2Z+PpY6CaJg#I#J")) return (uintptr_t)posix_mutex_unlock;
    if (!strcmp(name, "F8bUHwAG284#p#J")) return (uintptr_t)attr_init;
    if (!strcmp(name, "iMp8QpE+XO4#p#J")) return (uintptr_t)attr_type;
    if (!strcmp(name, "smWEktiyyG0#p#J")) return (uintptr_t)attr_destroy;
    if (!strcmp(name, "1FGvU0i9saQ#p#J")) return (uintptr_t)attr_protocol;
    if (!strcmp(name, "cmo1RIYva9o#p#J")) return (uintptr_t)mutex_init;
    if (!strcmp(name, "9UK1vLZQft4#p#J")) return (uintptr_t)mutex_lock;
    if (!strcmp(name, "upoVrzMHFeE#p#J")) return (uintptr_t)mutex_trylock;
    if (!strcmp(name, "tn3VlD0hG60#p#J")) return (uintptr_t)mutex_unlock;
    if (!strcmp(name, "2Of0f+3mhhE#p#J")) return (uintptr_t)mutex_destroy;
    return 0;
}
void runtime_mutex_report(void) {
    printf("Runtime: mutexes created=%zu, locks=%zu, unlocks=%zu\n",
           atomic_load_explicit(&created, memory_order_relaxed),
           atomic_load_explicit(&locks, memory_order_relaxed),
           atomic_load_explicit(&unlocks, memory_order_relaxed));
    printf("Runtime: condition variables created=%zu, waits=%zu, wakeups=%zu\n",
           atomic_load_explicit(&conds, memory_order_relaxed),
           atomic_load_explicit(&waits, memory_order_relaxed),
           atomic_load_explicit(&wakeups, memory_order_relaxed));
}
#else
static ABI int32_t posix_cond_init(GuestCond **c, void **a) { return posix_result(cond_init(c, a, NULL)); }
static ABI int32_t posix_cond_destroy(GuestCond **c) { return posix_result(cond_destroy(c)); }
static ABI int32_t posix_cond_wait(GuestCond **c, GuestMutex **m) { return posix_result(cond_wait(c, m)); }
static ABI int32_t posix_cond_timedwait(GuestCond **c, GuestMutex **m, const GuestTimespec *t) { return posix_result(cond_abs_timedwait(c, m, t)); }
static ABI int32_t posix_cond_signal(GuestCond **c) { return posix_result(cond_signal(c)); }
static ABI int32_t posix_cond_broadcast(GuestCond **c) { return posix_result(cond_broadcast(c)); }
uintptr_t runtime_mutex_resolve(const char *name) {
    if (!strcmp(name,"0TyVk4MSLt0#I#J")) return (uintptr_t)posix_cond_init;
    if (!strcmp(name,"RXXqi4CtF8w#I#J")) return (uintptr_t)posix_cond_destroy;
    if (!strcmp(name,"Op8TBGY5KHg#I#J")) return (uintptr_t)posix_cond_wait;
    if (!strcmp(name,"27bAgiJmOh0#I#J")) return (uintptr_t)posix_cond_timedwait;
    if (!strcmp(name,"2MOy+rUfuhQ#I#J")) return (uintptr_t)posix_cond_signal;
    if (!strcmp(name,"mkx2fVhNMsg#I#J")) return (uintptr_t)posix_cond_broadcast;
    if (!strcmp(name,"2Tb92quprl0#p#J")) return (uintptr_t)cond_init;
    if (!strcmp(name,"g+PZd2hiacg#p#J")) return (uintptr_t)cond_destroy;
    if (!strcmp(name,"WKAXJ4XBPQ4#p#J")) return (uintptr_t)cond_wait;
    if (!strcmp(name,"BmMjYxmew1w#p#J")) return (uintptr_t)cond_timedwait;
    if (!strcmp(name,"kDh-NfxgMtE#p#J")) return (uintptr_t)cond_signal;
    if (!strcmp(name,"JGgj7Uvrl+A#p#J")) return (uintptr_t)cond_broadcast;
    if (!strcmp(name,"IafI2PxcPnQ#p#J")) return (uintptr_t)mutex_timedlock; (void)name; return 0; }
void runtime_mutex_report(void) { puts("Runtime: Windows mutex backend not implemented"); }
#endif
