/* Explicit guest timeval layout; host pointers never escape this boundary. */
#define _DEFAULT_SOURCE
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <pthread.h>
#include <stdatomic.h>
#include <sys/time.h>
#include <time.h>
typedef struct { int64_t seconds, microseconds; } GuestTimeval;
typedef struct { int32_t minuteswest, dsttime; } GuestTimezone;
static pthread_mutex_t tz_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int64_t tz_next_refresh_sec;
static _Atomic int32_t cached_tz_west;
static _Atomic int32_t cached_tz_dst;
static void refresh_tz(int64_t now_sec) {
    pthread_mutex_lock(&tz_lock);
    const int64_t next = atomic_load_explicit(&tz_next_refresh_sec, memory_order_relaxed);
    if (now_sec >= next || now_sec < next - 60) {
        struct timeval t;
        struct timezone z = {0, 0};
        if (gettimeofday(&t, &z) == 0) {
            atomic_store_explicit(&cached_tz_west, z.tz_minuteswest, memory_order_relaxed);
            atomic_store_explicit(&cached_tz_dst, z.tz_dsttime, memory_order_relaxed);
        } else {
            time_t now = (time_t)now_sec;
            struct tm local;
            if (localtime_r(&now, &local)) {
                atomic_store_explicit(&cached_tz_west, (int32_t)(-local.tm_gmtoff / 60), memory_order_relaxed);
                atomic_store_explicit(&cached_tz_dst, 0, memory_order_relaxed);
            }
        }
        atomic_store_explicit(&tz_next_refresh_sec, now_sec + 60, memory_order_release);
    }
    pthread_mutex_unlock(&tz_lock);
}
static ABI int guest_gettimeofday(GuestTimeval *value, GuestTimezone *zone) {
    struct timeval t;
    t.tv_sec = 0;
    if (value || zone) {
        /* Always pass NULL tz so Darwin serves the call from the userspace commpage. */
        if (gettimeofday(&t, NULL)) {
            /* Guest errno/TLS failure path is not implemented yet. */
            perror("STOP: host gettimeofday failed");
            exit(21);
        }
        if (value) {
            value->seconds = t.tv_sec;
            value->microseconds = t.tv_usec;
        }
    }
    if (zone) {
        const int64_t now_sec = (int64_t)t.tv_sec;
        const int64_t next = atomic_load_explicit(&tz_next_refresh_sec, memory_order_acquire);
        if (__builtin_expect(now_sec >= next || now_sec < next - 60, 0))
            refresh_tz(now_sec);
        zone->minuteswest = atomic_load_explicit(&cached_tz_west, memory_order_relaxed);
        zone->dsttime = atomic_load_explicit(&cached_tz_dst, memory_order_relaxed);
    }
    return 0;
}
uintptr_t runtime_time_resolve(const char *name) {
    if (!strcmp(name,"n88vx3C5nW8#I#J")) return (uintptr_t)guest_gettimeofday;
    return 0;
}
#else
uintptr_t runtime_time_resolve(const char *name) { (void)name; return 0; }
#endif
