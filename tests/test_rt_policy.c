/* Unit tests for adaptive RT computation-window and stall detection (src/bb_rt_policy.h). */
#include "bb_rt_policy.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const uint64_t ms = UINT64_C(1000000);
    const uint64_t period_40 = 25u * ms;

    /* 1. Warmup: first BB_RT_MIN_SAMPLES - 1 calls return 0. */
    BbRtWindow w;
    memset(&w, 0, sizeof(w));
    for (uint32_t i = 0; i < BB_RT_MIN_SAMPLES - 1u; ++i) {
        assert(bb_rt_window_update(&w, 8u * ms, period_40) == 0);
    }
    /* 8th sample at 8 ms: p90=8, peak=8 -> max(10.0, 8.8) = 10.0 ms. */
    assert(bb_rt_window_update(&w, 8u * ms, period_40) == 10u * ms);

    /* 2. Hysteresis: small drift within 12.5% does not trigger re-declaration. */
    assert(bb_rt_window_update(&w, 8500000u, period_40) == 0); /* 1.25 * 8.5 = 10.625 ms (6.25% <= 12.5%) */

    /* 3. Peak dominance: single 12 ms spike -> 1.1 * 12 = 13.2 ms (> 1.25 * 8.5 = 10.625 ms). */
    assert(bb_rt_window_update(&w, 12u * ms, period_40) == 13200000u);

    /* 4. Period change triggers immediate re-declaration even when computation is unchanged,
     *    while small period jitter (within 12.5%) stays suppressed. */
    const uint64_t period_60 = 16666667u;
    const uint64_t after_period = bb_rt_window_update(&w, 8500000u, period_60);
    assert(after_period == 13200000u);
    assert(bb_rt_window_update(&w, 8500000u, period_60 + 500000u) == 0); /* 3% <= 12.5% */

    /* 5. Cap at 0.90x period and floor at 1 ms. */
    BbRtWindow hi;
    memset(&hi, 0, sizeof(hi));
    for (uint32_t i = 0; i < BB_RT_MIN_SAMPLES; ++i) {
        const uint64_t c = bb_rt_window_update(&hi, 40u * ms, period_40);
        if (i + 1u < BB_RT_MIN_SAMPLES) assert(c == 0);
        else assert(c == (period_40 * 9u) / 10u);
    }

    BbRtWindow lo;
    memset(&lo, 0, sizeof(lo));
    for (uint32_t i = 0; i < BB_RT_MIN_SAMPLES; ++i) {
        const uint64_t c = bb_rt_window_update(&lo, 100000u, period_40);
        if (i + 1u < BB_RT_MIN_SAMPLES) assert(c == 0);
        else assert(c == BB_RT_MIN_COMP_NS);
    }

    /* 6. Stall reset forces re-declaration on the next sample even with identical values. */
    bb_rt_window_reset_declaration(&lo);
    assert(bb_rt_window_update(&lo, 100000u, period_40) == BB_RT_MIN_COMP_NS);

    /* 7. Zero period returns 0 safely. */
    assert(bb_rt_window_update(&lo, 5u * ms, 0) == 0);

    /* 8. Stall threshold is max(8 * period, 250 ms) with overflow guard. */
    assert(bb_rt_stall_threshold_ns(16666667u) == BB_RT_STALL_NS);
    assert(bb_rt_stall_threshold_ns(25u * ms) == BB_RT_STALL_NS);
    assert(bb_rt_stall_threshold_ns(40u * ms) == 320u * ms);
    assert(bb_rt_stall_threshold_ns(UINT64_MAX) == UINT64_MAX);

    assert(bb_rt_is_stalled(0, 1000u * ms, period_40) == 0);
    assert(bb_rt_is_stalled(100u * ms, 349u * ms, period_40) == 0);
    assert(bb_rt_is_stalled(100u * ms, 350u * ms, period_40) == 1);
    assert(bb_rt_is_stalled(500u * ms, 400u * ms, period_40) == 0); /* clock backwards guard */

    /* 9. Failed re-declaration preserves declared=1 so the watchdog/teardown still restore
     *    standard policy; initial failure leaves declared=0. */
    assert(bb_rt_next_declared(0, 0) == 0);
    assert(bb_rt_next_declared(0, 1) == 1);
    assert(bb_rt_next_declared(1, 0) == 1);
    assert(bb_rt_next_declared(1, 1) == 1);

    printf("rt-policy-test: OK\n");
    return 0;
}
