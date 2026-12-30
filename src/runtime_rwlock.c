/* Lockless-reader rwlocks behind PS4 pointer-to-handle ABI.
   registry_lock protects lifetime, static initialization and destruction;
   uncontended readers only touch the lock's cache-line-aligned atomic state word
   and their own thread-local held-reader cache. */
#define _GNU_SOURCE
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <pthread.h>
#include <errno.h>
#include <stdatomic.h>
#include <limits.h>
#include <time.h>

#if defined(__APPLE__) && defined(__aarch64__)
#define RW_CACHE_ALIGN 128
#else
#define RW_CACHE_ALIGN 64
#endif

/* State bits:
 *   [28:0]  active reader count (up to 536,870,911)
 *   [29]    at least one reader waiting on rd_cv
 *   [30]    writer holds the lock
 *   [31]    at least one writer waiting on wr_cv */
#define RW_READER_MASK 0x1fffffffu
#define RW_RD_WAIT     (1u << 29)
#define RW_WRITER      (1u << 30)
#define RW_WRITER_WAIT (1u << 31)
#define RW_MAX_READERS RW_READER_MASK
#define RW_DESTROYED   ((Rwlock *)(uintptr_t)1)

enum { TLS_RD_SLOTS = 8, RW_POOL_CAP = 1024 };

typedef struct Rwlock {
    _Alignas(RW_CACHE_ALIGN) _Atomic uint32_t state;
    _Atomic uint64_t writer_thread;
    _Atomic uint32_t active;
    uint32_t pool_inited;
    pthread_mutex_t wait_lock;
    pthread_cond_t rd_cv;
    pthread_cond_t wr_cv;
    uint32_t waiters_rd;
    uint32_t waiters_wr;
    struct Rwlock *next;
} Rwlock;

typedef struct {
    Rwlock *r;
    uint32_t readers;
} TlsRdSlot;

typedef struct TlsRdOverflow {
    Rwlock *r;
    uint32_t readers;
    struct TlsRdOverflow *next;
} TlsRdOverflow;

typedef struct { int64_t seconds, nanoseconds; } GuestTime;

static pthread_mutex_t registry_lock = PTHREAD_MUTEX_INITIALIZER;
static Rwlock rwlock_pool[RW_POOL_CAP];
static size_t pool_used;
static Rwlock *pool_free_list;
static Rwlock *registry;
static Rwlock *free_list;
static _Atomic size_t created, reads, writes, unlocks;
static _Atomic int rwlock_stats_enabled = -1;

static inline int is_pool_ptr(const Rwlock *r) {
    const uintptr_t p = (uintptr_t)r;
    const uintptr_t base = (uintptr_t)rwlock_pool;
    if (p < base || p >= base + sizeof(rwlock_pool)) return 0;
    return ((p - base) % sizeof(Rwlock)) == 0;
}

static _Thread_local TlsRdSlot tls_rd_slots[TLS_RD_SLOTS];
static _Thread_local TlsRdOverflow *tls_rd_overflow;

static inline uint64_t current_thread_id(void) {
    return (uint64_t)(uintptr_t)pthread_self();
}

static inline int stats_enabled(void) {
    int v = atomic_load_explicit(&rwlock_stats_enabled, memory_order_relaxed);
    if (__builtin_expect(v < 0, 0)) {
        const char *env = getenv("BB_RWLOCK_STATS");
        v = (env && env[0] == '1') ? 1 : 0;
        atomic_store_explicit(&rwlock_stats_enabled, v, memory_order_relaxed);
    }
    return v;
}

static int32_t error(int e) {
    if (!e) return 0;
    unsigned code;
    switch (e) {
    case EPERM: code = 1; break;
    case EDEADLK: code = 11; break;
    case ENOMEM: code = 12; break;
    case EBUSY: code = 16; break;
    case EINVAL: code = 22; break;
    case EAGAIN: code = 35; break;
    case ETIMEDOUT: code = 60; break;
    default: fprintf(stderr, "STOP: unmapped rwlock error %d\n", e); exit(21);
    }
    return (int32_t)(UINT32_C(0x80020000) | code);
}

static inline uint32_t tls_rd_get(Rwlock *r) {
    for (int i = 0; i < TLS_RD_SLOTS; ++i) {
        if (tls_rd_slots[i].r == r) return tls_rd_slots[i].readers;
    }
    for (TlsRdOverflow *n = tls_rd_overflow; n; n = n->next) {
        if (n->r == r) return n->readers;
    }
    return 0;
}

static inline int tls_rd_inc(Rwlock *r) {
    int free_idx = -1;
    for (int i = 0; i < TLS_RD_SLOTS; ++i) {
        if (tls_rd_slots[i].r == r) {
            ++tls_rd_slots[i].readers;
            return 0;
        }
        if (free_idx < 0 && tls_rd_slots[i].r == NULL) free_idx = i;
    }
    for (TlsRdOverflow *n = tls_rd_overflow; n; n = n->next) {
        if (n->r == r) {
            ++n->readers;
            return 0;
        }
    }
    if (free_idx >= 0) {
        tls_rd_slots[free_idx].r = r;
        tls_rd_slots[free_idx].readers = 1;
        return 0;
    }
    TlsRdOverflow *node = malloc(sizeof(*node));
    if (!node) return ENOMEM;
    node->r = r;
    node->readers = 1;
    node->next = tls_rd_overflow;
    tls_rd_overflow = node;
    return 0;
}

static inline void tls_rd_dec(Rwlock *r) {
    for (int i = 0; i < TLS_RD_SLOTS; ++i) {
        if (tls_rd_slots[i].r == r) {
            if (--tls_rd_slots[i].readers == 0) tls_rd_slots[i].r = NULL;
            return;
        }
    }
    for (TlsRdOverflow **link = &tls_rd_overflow; *link; link = &(*link)->next) {
        TlsRdOverflow *n = *link;
        if (n->r == r) {
            if (--n->readers == 0) {
                *link = n->next;
                free(n);
            }
            return;
        }
    }
}

/* All helpers ending in _locked require registry_lock. */
static Rwlock *find_locked(Rwlock *handle) {
    for (Rwlock *r = registry; r; r = r->next)
        if (r == handle) return r;
    return NULL;
}

static int create_locked(Rwlock **out) {
    Rwlock *r = pool_free_list;
    if (r) {
        pool_free_list = r->next;
        atomic_store_explicit(&r->state, 0, memory_order_relaxed);
        atomic_store_explicit(&r->writer_thread, 0, memory_order_relaxed);
        r->waiters_rd = 0;
        r->waiters_wr = 0;
    } else if (pool_used < RW_POOL_CAP) {
        r = &rwlock_pool[pool_used++];
        if (!r->pool_inited) {
            int e = pthread_mutex_init(&r->wait_lock, NULL);
            if (e) { --pool_used; return e; }
            e = pthread_cond_init(&r->rd_cv, NULL);
            if (e) { pthread_mutex_destroy(&r->wait_lock); --pool_used; return e; }
            e = pthread_cond_init(&r->wr_cv, NULL);
            if (e) {
                pthread_cond_destroy(&r->rd_cv);
                pthread_mutex_destroy(&r->wait_lock);
                --pool_used;
                return e;
            }
            r->pool_inited = 1;
        }
        atomic_store_explicit(&r->state, 0, memory_order_relaxed);
        atomic_store_explicit(&r->writer_thread, 0, memory_order_relaxed);
        r->waiters_rd = 0;
        r->waiters_wr = 0;
    } else {
        r = free_list;
        if (r) {
            free_list = r->next;
            atomic_store_explicit(&r->state, 0, memory_order_relaxed);
            atomic_store_explicit(&r->writer_thread, 0, memory_order_relaxed);
            r->waiters_rd = 0;
            r->waiters_wr = 0;
        } else {
            void *mem = NULL;
            if (posix_memalign(&mem, RW_CACHE_ALIGN, sizeof(Rwlock)) != 0 || !mem) return ENOMEM;
            r = mem;
            memset(r, 0, sizeof(*r));
            atomic_init(&r->state, 0);
            atomic_init(&r->writer_thread, 0);
            int e = pthread_mutex_init(&r->wait_lock, NULL);
            if (e) { free(r); return e; }
            e = pthread_cond_init(&r->rd_cv, NULL);
            if (e) { pthread_mutex_destroy(&r->wait_lock); free(r); return e; }
            e = pthread_cond_init(&r->wr_cv, NULL);
            if (e) {
                pthread_cond_destroy(&r->rd_cv);
                pthread_mutex_destroy(&r->wait_lock);
                free(r);
                return e;
            }
        }
    }
    r->next = registry;
    registry = r;
    atomic_store_explicit(&r->active, 1u, memory_order_release);
    __atomic_store_n(out, r, __ATOMIC_RELEASE);
    atomic_fetch_add_explicit(&created, 1, memory_order_relaxed);
    return 0;
}

static int resolve_handle(Rwlock **handle, Rwlock **out) {
    if (!handle) return EINVAL;
    Rwlock *r = __atomic_load_n(handle, __ATOMIC_ACQUIRE);
    if (__builtin_expect(is_pool_ptr(r) &&
                             atomic_load_explicit(&r->active, memory_order_acquire) != 0u,
                         1)) {
        *out = r;
        return 0;
    }
    if (r == RW_DESTROYED) return EINVAL;
    pthread_mutex_lock(&registry_lock);
    r = __atomic_load_n(handle, __ATOMIC_ACQUIRE);
    int e = 0;
    if (r == RW_DESTROYED) {
        e = EINVAL;
    } else if (!r) {
        e = create_locked(handle);
        if (!e) r = __atomic_load_n(handle, __ATOMIC_ACQUIRE);
    } else if (!find_locked(r)) {
        e = EINVAL;
    }
    pthread_mutex_unlock(&registry_lock);
    if (!e) *out = r;
    return e;
}

static void wake_after_unlock_locked(Rwlock *r) {
    if (r->waiters_wr > 0) {
        pthread_cond_signal(&r->wr_cv);
    } else if (r->waiters_rd > 0) {
        atomic_fetch_and_explicit(&r->state, ~RW_RD_WAIT, memory_order_relaxed);
        pthread_cond_broadcast(&r->rd_cv);
    } else {
        atomic_fetch_and_explicit(&r->state, ~(RW_WRITER_WAIT | RW_RD_WAIT), memory_order_relaxed);
    }
}

static void release_reader_state(Rwlock *r) {
    uint32_t prev = atomic_fetch_sub_explicit(&r->state, 1u, memory_order_release);
    if ((prev & RW_READER_MASK) == 1u && (prev & RW_WRITER_WAIT)) {
        pthread_mutex_lock(&r->wait_lock);
        wake_after_unlock_locked(r);
        pthread_mutex_unlock(&r->wait_lock);
    }
}

static int valid_time(const GuestTime *t) {
    return t && t->seconds >= 0 && t->nanoseconds >= 0 && t->nanoseconds < 1000000000;
}

static ABI int32_t rw_init(Rwlock **out, void *const *attr, const char *name) {
    (void)name;
    if (!out || (attr && !*attr)) return error(EINVAL);
    if (attr) {
        fputs("STOP: non-default PS4 rwlock attributes are not implemented\n", stderr);
        exit(21);
    }
    pthread_mutex_lock(&registry_lock);
    /* POSIX allows uninitialized storage, so never read *out during init. */
    int e = create_locked(out);
    pthread_mutex_unlock(&registry_lock);
    return error(e);
}

enum Operation { READ, WRITE, TRY_READ, TRY_WRITE, TIMED_READ, TIMED_WRITE };

static int32_t acquire_read(Rwlock *r, int attempt, int timed, const GuestTime *time) {
    const uint64_t self = current_thread_id();
    if (__builtin_expect(atomic_load_explicit(&r->writer_thread, memory_order_relaxed) == self, 0))
        return error(attempt ? EBUSY : EDEADLK);

    const uint32_t held = tls_rd_get(r);
    if (held == RW_MAX_READERS) return error(EAGAIN);

    /* Fast path: recursive readers proceed even when RW_WRITER_WAIT is set. */
    const uint32_t block_mask = held ? RW_WRITER : (RW_WRITER | RW_WRITER_WAIT);
    uint32_t st = atomic_load_explicit(&r->state, memory_order_acquire);
    while (!(st & block_mask)) {
        if ((st & RW_READER_MASK) == RW_MAX_READERS) return error(EAGAIN);
        if (atomic_compare_exchange_weak_explicit(&r->state, &st, st + 1u,
                                                  memory_order_acquire, memory_order_relaxed)) {
            int ie = tls_rd_inc(r);
            if (__builtin_expect(ie != 0, 0)) {
                release_reader_state(r);
                return error(ie);
            }
            if (__builtin_expect(stats_enabled(), 0))
                atomic_fetch_add_explicit(&reads, 1, memory_order_relaxed);
            return 0;
        }
    }

    if (attempt) return error(EBUSY);
    if (timed && !valid_time(time)) return error(EINVAL);

    struct timespec deadline = {0};
    if (timed) {
        deadline.tv_sec = (time_t)time->seconds;
        deadline.tv_nsec = (long)time->nanoseconds;
    }

    pthread_mutex_lock(&r->wait_lock);
    int e = 0;
    ++r->waiters_rd;
    for (;;) {
        st = atomic_load_explicit(&r->state, memory_order_acquire);
        const int can_read = held ? !(st & RW_WRITER) : (!(st & RW_WRITER) && r->waiters_wr == 0);
        if (can_read) {
            if ((st & RW_READER_MASK) == RW_MAX_READERS) {
                e = EAGAIN;
                break;
            }
            uint32_t next = st + 1u;
            if (r->waiters_rd == 1u) next &= ~RW_RD_WAIT;
            if (!held && r->waiters_wr == 0u) next &= ~RW_WRITER_WAIT;
            if (atomic_compare_exchange_weak_explicit(&r->state, &st, next,
                                                      memory_order_acquire, memory_order_relaxed)) {
                int ie = tls_rd_inc(r);
                if (ie) {
                    --r->waiters_rd;
                    if (r->waiters_rd == 0u)
                        atomic_fetch_and_explicit(&r->state, ~RW_RD_WAIT, memory_order_relaxed);
                    pthread_mutex_unlock(&r->wait_lock);
                    release_reader_state(r);
                    return error(ie);
                }
                if (__builtin_expect(stats_enabled(), 0))
                    atomic_fetch_add_explicit(&reads, 1, memory_order_relaxed);
                e = 0;
                break;
            }
            continue;
        }
        /* Ensure unlock (either reader handing to waiting writer or writer releasing)
         * observes RW_RD_WAIT before we sleep. */
        if (!(st & RW_RD_WAIT)) {
            atomic_compare_exchange_weak_explicit(&r->state, &st, st | RW_RD_WAIT,
                                                  memory_order_release, memory_order_relaxed);
            continue;
        }
        int we = timed ? pthread_cond_timedwait(&r->rd_cv, &r->wait_lock, &deadline)
                       : pthread_cond_wait(&r->rd_cv, &r->wait_lock);
        if (we == ETIMEDOUT) {
            e = ETIMEDOUT;
            break;
        }
        if (we != 0) {
            e = we;
            break;
        }
    }
    --r->waiters_rd;
    if (r->waiters_rd == 0u)
        atomic_fetch_and_explicit(&r->state, ~RW_RD_WAIT, memory_order_relaxed);
    pthread_mutex_unlock(&r->wait_lock);
    return error(e);
}

static int32_t acquire_write(Rwlock *r, int attempt, int timed, const GuestTime *time) {
    const uint64_t self = current_thread_id();
    if (__builtin_expect(atomic_load_explicit(&r->writer_thread, memory_order_relaxed) == self, 0) ||
        __builtin_expect(tls_rd_get(r) > 0, 0))
        return error(attempt ? EBUSY : EDEADLK);

    uint32_t expected = 0;
    if (__builtin_expect(atomic_compare_exchange_strong_explicit(
                             &r->state, &expected, RW_WRITER,
                             memory_order_acquire, memory_order_relaxed),
                         1)) {
        atomic_store_explicit(&r->writer_thread, self, memory_order_relaxed);
        if (__builtin_expect(stats_enabled(), 0))
            atomic_fetch_add_explicit(&writes, 1, memory_order_relaxed);
        return 0;
    }

    if (attempt) return error(EBUSY);
    if (timed && !valid_time(time)) return error(EINVAL);

    struct timespec deadline = {0};
    if (timed) {
        deadline.tv_sec = (time_t)time->seconds;
        deadline.tv_nsec = (long)time->nanoseconds;
    }

    pthread_mutex_lock(&r->wait_lock);
    int e = 0;
    ++r->waiters_wr;
    for (;;) {
        uint32_t st = atomic_load_explicit(&r->state, memory_order_acquire);
        if ((st & (RW_READER_MASK | RW_WRITER)) == 0u) {
            uint32_t next = RW_WRITER | (r->waiters_rd > 0u ? RW_RD_WAIT : 0u) |
                            (r->waiters_wr > 1u ? RW_WRITER_WAIT : 0u);
            if (atomic_compare_exchange_weak_explicit(&r->state, &st, next,
                                                      memory_order_acquire, memory_order_relaxed)) {
                --r->waiters_wr;
                atomic_store_explicit(&r->writer_thread, self, memory_order_relaxed);
                if (__builtin_expect(stats_enabled(), 0))
                    atomic_fetch_add_explicit(&writes, 1, memory_order_relaxed);
                pthread_mutex_unlock(&r->wait_lock);
                return 0;
            }
            continue;
        }
        if (!(st & RW_WRITER_WAIT)) {
            atomic_compare_exchange_weak_explicit(&r->state, &st, st | RW_WRITER_WAIT,
                                                  memory_order_release, memory_order_relaxed);
            continue;
        }
        int we = timed ? pthread_cond_timedwait(&r->wr_cv, &r->wait_lock, &deadline)
                       : pthread_cond_wait(&r->wr_cv, &r->wait_lock);
        if (we == ETIMEDOUT) {
            e = ETIMEDOUT;
            break;
        }
        if (we != 0) {
            e = we;
            break;
        }
    }
    --r->waiters_wr;
    if (r->waiters_wr == 0u) {
        atomic_fetch_and_explicit(&r->state, ~RW_WRITER_WAIT, memory_order_release);
        if (r->waiters_rd > 0u) {
            atomic_fetch_and_explicit(&r->state, ~RW_RD_WAIT, memory_order_relaxed);
            pthread_cond_broadcast(&r->rd_cv);
        }
    }
    pthread_mutex_unlock(&r->wait_lock);
    return error(e);
}

static int32_t acquire(Rwlock **handle, enum Operation op, const GuestTime *time) {
    Rwlock *r = NULL;
    int e = resolve_handle(handle, &r);
    if (__builtin_expect(e != 0, 0)) return error(e);
    const int writer = (op == WRITE || op == TRY_WRITE || op == TIMED_WRITE);
    const int attempt = (op == TRY_READ || op == TRY_WRITE);
    const int timed = (op == TIMED_READ || op == TIMED_WRITE);
    return writer ? acquire_write(r, attempt, timed, time) : acquire_read(r, attempt, timed, time);
}

static ABI int32_t rw_read(Rwlock **r) { return acquire(r, READ, NULL); }
static ABI int32_t rw_write(Rwlock **r) { return acquire(r, WRITE, NULL); }
static ABI int32_t rw_tryread(Rwlock **r) { return acquire(r, TRY_READ, NULL); }
static ABI int32_t rw_trywrite(Rwlock **r) { return acquire(r, TRY_WRITE, NULL); }
static ABI int32_t rw_timedread(Rwlock **r, const GuestTime *t) { return acquire(r, TIMED_READ, t); }
static ABI int32_t rw_timedwrite(Rwlock **r, const GuestTime *t) { return acquire(r, TIMED_WRITE, t); }

static ABI int32_t rw_unlock(Rwlock **handle) {
    if (!handle) return error(EINVAL);
    Rwlock *r = __atomic_load_n(handle, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!is_pool_ptr(r) ||
                             atomic_load_explicit(&r->active, memory_order_acquire) == 0u,
                         0)) {
        if ((uintptr_t)r <= 1u) return error(EINVAL);
        pthread_mutex_lock(&registry_lock);
        r = find_locked(__atomic_load_n(handle, __ATOMIC_ACQUIRE));
        pthread_mutex_unlock(&registry_lock);
        if (!r) return error(EINVAL);
    }

    const uint64_t self = current_thread_id();
    if (atomic_load_explicit(&r->writer_thread, memory_order_relaxed) == self) {
        atomic_store_explicit(&r->writer_thread, 0, memory_order_relaxed);
        uint32_t prev = atomic_fetch_and_explicit(&r->state, ~RW_WRITER, memory_order_release);
        if (prev & (RW_WRITER_WAIT | RW_RD_WAIT)) {
            pthread_mutex_lock(&r->wait_lock);
            wake_after_unlock_locked(r);
            pthread_mutex_unlock(&r->wait_lock);
        }
        if (__builtin_expect(stats_enabled(), 0))
            atomic_fetch_add_explicit(&unlocks, 1, memory_order_relaxed);
        return 0;
    }

    if (tls_rd_get(r) == 0u) return error(EPERM);
    tls_rd_dec(r);
    release_reader_state(r);
    if (__builtin_expect(stats_enabled(), 0))
        atomic_fetch_add_explicit(&unlocks, 1, memory_order_relaxed);
    return 0;
}

static ABI int32_t rw_destroy(Rwlock **handle) {
    if (!handle) return error(EINVAL);
    pthread_mutex_lock(&registry_lock);
    Rwlock *cur = __atomic_load_n(handle, __ATOMIC_ACQUIRE);
    if (!cur) {
        pthread_mutex_unlock(&registry_lock);
        return 0;
    }
    Rwlock *r = find_locked(cur);
    if (!r) {
        pthread_mutex_unlock(&registry_lock);
        return error(EINVAL);
    }
    pthread_mutex_lock(&r->wait_lock);
    const uint32_t st = atomic_load_explicit(&r->state, memory_order_acquire);
    if (st != 0u || r->waiters_rd != 0u || r->waiters_wr != 0u) {
        pthread_mutex_unlock(&r->wait_lock);
        pthread_mutex_unlock(&registry_lock);
        return error(EBUSY);
    }
    pthread_mutex_unlock(&r->wait_lock);
    atomic_store_explicit(&r->active, 0u, memory_order_release);
    Rwlock **link = &registry;
    while (*link != r) link = &(*link)->next;
    *link = r->next;
    __atomic_store_n(handle, RW_DESTROYED, __ATOMIC_RELEASE);
    /* Keep wait_lock/conds alive on a freelist so a concurrent slow-path reader
     * unlocking past fetch_sub never dereferences freed memory. */
    if (is_pool_ptr(r)) {
        r->next = pool_free_list;
        pool_free_list = r;
    } else {
        r->next = free_list;
        free_list = r;
    }
    pthread_mutex_unlock(&registry_lock);
    return 0;
}

uintptr_t runtime_rwlock_resolve(const char *name) {
    if (!strcmp(name, "6ULAa0fq4jA#p#J")) return (uintptr_t)rw_init;
    if (!strcmp(name, "BB+kb08Tl9A#p#J")) return (uintptr_t)rw_destroy;
    if (!strcmp(name, "Ox9i0c7L5w0#p#J")) return (uintptr_t)rw_read;
    if (!strcmp(name, "mqdNorrB+gI#p#J")) return (uintptr_t)rw_write;
    if (!strcmp(name, "XD3mDeybCnk#p#J")) return (uintptr_t)rw_tryread;
    if (!strcmp(name, "bIHoZCTomsI#p#J")) return (uintptr_t)rw_trywrite;
    if (!strcmp(name, "+L98PIbGttk#p#J")) return (uintptr_t)rw_unlock;
    if (!strcmp(name, "iPtZRWICjrM#p#J")) return (uintptr_t)rw_timedread;
    if (!strcmp(name, "adh--6nIqTk#p#J")) return (uintptr_t)rw_timedwrite;
    return 0;
}

void runtime_rwlock_report(void) {
    printf("Runtime: rwlocks created=%zu, reads=%zu, writes=%zu, unlocks=%zu\n",
           atomic_load_explicit(&created, memory_order_relaxed),
           atomic_load_explicit(&reads, memory_order_relaxed),
           atomic_load_explicit(&writes, memory_order_relaxed),
           atomic_load_explicit(&unlocks, memory_order_relaxed));
}
#else
uintptr_t runtime_rwlock_resolve(const char *name) { (void)name; return 0; }
void runtime_rwlock_report(void) { puts("Runtime: Windows rwlock backend not implemented"); }
#endif
