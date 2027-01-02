/* Pure adaptive real-time computation-window and stall-detection helpers.
 * Shared between src/platform.c (Mach THREAD_TIME_CONSTRAINT_POLICY) and rt-policy-test. */
#ifndef BB_RT_POLICY_H
#define BB_RT_POLICY_H

#include <stdint.h>

#define BB_RT_WIN 32u
#define BB_RT_MIN_SAMPLES 8u
#define BB_RT_MIN_COMP_NS UINT64_C(1000000)  /* 1 ms floor */
#define BB_RT_STALL_NS UINT64_C(500000000)   /* 500 ms stall floor */

typedef struct BbRtWindow {
    uint64_t samples[BB_RT_WIN];
    uint32_t count;
    uint32_t next;
    uint64_t last_period_ns;
    uint64_t last_declared_ns;
} BbRtWindow;

static inline uint64_t bb_rt_stall_threshold_ns(uint64_t period_ns) {
    const uint64_t twelve = period_ns > (UINT64_MAX / 12u) ? UINT64_MAX : period_ns * 12u;
    return twelve > BB_RT_STALL_NS ? twelve : BB_RT_STALL_NS;
}

static inline int bb_rt_is_stalled(uint64_t last_seen_ns, uint64_t now_ns, uint64_t period_ns) {
    if (last_seen_ns == 0 || now_ns <= last_seen_ns) return 0;
    return (now_ns - last_seen_ns) >= bb_rt_stall_threshold_ns(period_ns);
}

static inline void bb_rt_window_reset_declaration(BbRtWindow *w) {
    w->last_period_ns = 0;
    w->last_declared_ns = 0;
}

/* On a successful policy set, mark declared=1. On failure, leave declared unchanged so a prior
 * active RT policy remains tracked by the stall watchdog and unregister teardown. */
static inline int bb_rt_next_declared(int prev_declared, int succeeded) {
    return succeeded ? 1 : prev_declared;
}

/* Records one frame's CPU time in nanoseconds and returns the new computation window to declare,
 * or 0 if still warming up or within the 12.5% hysteresis band of the last declaration. */
static inline uint64_t bb_rt_window_update(BbRtWindow *w, uint64_t frame_cpu_ns,
                                           uint64_t period_ns) {
    w->samples[w->next] = frame_cpu_ns;
    w->next = (w->next + 1u) % BB_RT_WIN;
    if (w->count < BB_RT_WIN) ++w->count;
    if (period_ns == 0 || w->count < BB_RT_MIN_SAMPLES) return 0;

    uint64_t sorted[BB_RT_WIN];
    for (uint32_t i = 0; i < w->count; ++i) sorted[i] = w->samples[i];
    for (uint32_t i = 1; i < w->count; ++i) {
        const uint64_t key = sorted[i];
        uint32_t j = i;
        while (j > 0 && sorted[j - 1] > key) {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = key;
    }

    uint32_t p90_idx = ((w->count - 1u) * 9u) / 10u;
    if (p90_idx >= w->count) p90_idx = w->count - 1u;
    const uint64_t p90 = sorted[p90_idx];
    const uint64_t peak = sorted[w->count - 1u];

    const uint64_t by_p90 = (uint64_t)(((__uint128_t)p90 * 5u) / 4u);     /* 1.25x p90 */
    const uint64_t by_peak = (uint64_t)(((__uint128_t)peak * 11u) / 10u); /* 1.10x peak */
    uint64_t comp = by_p90 > by_peak ? by_p90 : by_peak;

    /* Cap at 0.75x period so a single RT thread cannot consume 90% of a P-core and starve
     * shadPS4:GpuCommandProcessor / audio / completion handlers on 2-P-core iPhones. */
    const uint64_t cap = (uint64_t)(((__uint128_t)period_ns * 3u) / 4u); /* 0.75x period */
    const uint64_t floor_ns = BB_RT_MIN_COMP_NS < cap ? BB_RT_MIN_COMP_NS : cap;
    if (comp < floor_ns) comp = floor_ns;
    if (comp > cap) comp = cap;
    if (comp == 0) return 0;

    if (w->last_declared_ns != 0 && w->last_period_ns != 0) {
        const uint64_t pdiff =
            period_ns > w->last_period_ns ? (period_ns - w->last_period_ns) : (w->last_period_ns - period_ns);
        const uint64_t cdiff =
            comp > w->last_declared_ns ? (comp - w->last_declared_ns) : (w->last_declared_ns - comp);
        if (pdiff <= (w->last_period_ns / 8u) && cdiff <= (w->last_declared_ns / 8u)) return 0;
    }
    w->last_period_ns = period_ns;
    w->last_declared_ns = comp;
    return comp;
}

#endif
