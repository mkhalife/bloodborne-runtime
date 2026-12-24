// SPDX-License-Identifier: GPL-2.0-or-later
// Pure frame-pacer wait helpers shared between bbport_frame_rate.cpp and pacer-wait-test.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace BbFrameRate {

constexpr int64_t kMaxPacerWaitUs = 250000;    ///< cap wait against extreme deltas or clock steps
constexpr int64_t kMinPacerSleepNs = 50000;    ///< skip sub-50 us sleeps to avoid wake thrashing
constexpr int64_t kCoarseWakeLeadNs = 1500000; ///< stage 1 wakes 1.5 ms before the spin window
constexpr int64_t kCoarseWakeSlackNs = 500000; ///< minimum sleep duration for stage 1
constexpr int64_t kCoarseWakeThreshNs = kCoarseWakeLeadNs + kCoarseWakeSlackNs;

/// Converts nanoseconds to Mach ticks with 128-bit intermediate precision.
inline uint64_t NsToTicks(int64_t ns, uint32_t numer, uint32_t denom) {
    if (ns <= 0) {
        return 0;
    }
    if (numer == 0 || denom == 0) {
        numer = 1;
        denom = 1;
    }
    return uint64_t((__int128(ns) * __int128(denom)) / __int128(numer));
}

/// Computes how many microseconds the frame pacer should wait, capped at kMaxPacerWaitUs.
/// Returns 0 when remaining_sec is non-positive or non-finite; may return <= 0 if overdue.
inline int64_t ComputePacerWaitUs(int64_t wall_us, int64_t start_us, float remaining_sec,
                                  float target_sec) {
    if (!(remaining_sec > 0.0f) || !std::isfinite(remaining_sec)) {
        return 0;
    }
    int64_t wait_us =
        int64_t(std::min(remaining_sec, float(kMaxPacerWaitUs) / 1000000.0f) * 1000000.0f);
    if (target_sec > 0.0f && std::isfinite(target_sec) &&
        target_sec <= float(kMaxPacerWaitUs) / 1000000.0f && wall_us >= start_us) {
        const int64_t target_deadline = start_us + int64_t(target_sec * 1000000.0f);
        wait_us = std::min<int64_t>(target_deadline - wall_us, kMaxPacerWaitUs);
    }
    return wait_us;
}

/// Two-stage deadline wait used on Apple platforms (stage 1 coarse sleep, stage 2 to spin window,
/// then relax spin until deadline).
template <typename NowFn, typename SleepUntilFn, typename RelaxFn>
inline void RunTwoStageWait(uint64_t deadline, uint64_t spin, uint64_t min_sleep,
                            uint64_t coarse_lead, uint64_t coarse_thresh, NowFn&& now,
                            SleepUntilFn&& sleep_until, RelaxFn&& relax) {
    const uint64_t coarse_offset = spin + coarse_lead;
    const uint64_t coarse_gate = spin + coarse_thresh;
    for (;;) {
        const uint64_t t = now();
        if (t >= deadline) {
            break;
        }
        const uint64_t rem = deadline - t;
        if (rem > coarse_gate) {
            sleep_until(deadline - coarse_offset);
        } else if (rem > spin + min_sleep) {
            sleep_until(deadline - spin);
        } else {
            relax();
        }
    }
}

/// Single-stage deadline wait used on non-Apple platforms (CLOCK_MONOTONIC nanosleep).
template <typename NowFn, typename SleepNsFn, typename RelaxFn>
inline void RunSingleStageWait(int64_t deadline_ns, int64_t spin_ns, int64_t min_sleep_ns,
                               NowFn&& now, SleepNsFn&& sleep_ns, RelaxFn&& relax) {
    for (;;) {
        const int64_t rem_ns = deadline_ns - now();
        if (rem_ns <= 0) {
            break;
        }
        if (rem_ns > spin_ns + min_sleep_ns) {
            sleep_ns(rem_ns - spin_ns);
        } else {
            relax();
        }
    }
}

} // namespace BbFrameRate
