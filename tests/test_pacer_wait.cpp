// SPDX-License-Identifier: GPL-2.0-or-later
// Deterministic unit tests for frame-pacer wait helpers (gpu/shim/bbport_pacer_wait.h),
// including simulated timer wakeup overshoot and early/interrupted wakeups.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "gpu/shim/bbport_pacer_wait.h"

using namespace BbFrameRate;

static void TestNsToTicks() {
    // Apple Silicon 24 MHz timebase: 125/3 ns per tick.
    assert(NsToTicks(0, 125, 3) == 0);
    assert(NsToTicks(-50000, 125, 3) == 0);
    assert(NsToTicks(1000, 125, 3) == 24);
    assert(NsToTicks(kMaxPacerWaitUs * 1000LL, 125, 3) == 6000000ULL);
    // Intel 1/1 timebase.
    assert(NsToTicks(123456, 1, 1) == 123456ULL);
    // Zero numer or denom falls back safely to 1/1.
    assert(NsToTicks(5000, 0, 3) == 5000ULL);
    assert(NsToTicks(5000, 125, 0) == 5000ULL);
    // 7e18 * 3 exceeds UINT64_MAX, verifying the 128-bit intermediate.
    assert(NsToTicks(7000000000000000000LL, 125, 3) == 168000000000000000ULL);
}

static void TestComputePacerWaitUs() {
    const float frame30 = 1.0f / 30.0f;
    // Normal frame: 10 ms elapsed, 23.33 ms remaining.
    const int64_t wait_normal = ComputePacerWaitUs(1010000, 1000000, 0.023f, frame30);
    assert(wait_normal >= 23332 && wait_normal <= 23334);
    // Non-positive or non-finite remaining_sec returns 0.
    assert(ComputePacerWaitUs(1000, 0, 0.0f, frame30) == 0);
    assert(ComputePacerWaitUs(1000, 0, -0.01f, frame30) == 0);
    assert(ComputePacerWaitUs(1000, 0, std::numeric_limits<float>::quiet_NaN(), frame30) == 0);
    assert(ComputePacerWaitUs(1000, 0, std::numeric_limits<float>::infinity(), frame30) == 0);
    // Backward wall-clock step falls back to capped remaining_sec.
    const int64_t wait_back = ComputePacerWaitUs(900000, 1000000, 0.020f, frame30);
    assert(wait_back == 20000);
    // Overdue frame (50 ms elapsed against a 33.33 ms target).
    assert(ComputePacerWaitUs(1050000, 1000000, 0.010f, frame30) == -16667);
    // Extreme remaining_sec / target_sec capped at kMaxPacerWaitUs; valid target_sec wins.
    assert(ComputePacerWaitUs(1000000, 1000000, 10.0f, 10.0f) == kMaxPacerWaitUs);
    assert(ComputePacerWaitUs(1000000, 1000000, 10.0f, frame30) == 33333);
}

static void TestWakeupJitter() {
    constexpr int64_t frame_ns = 33333000;
    // A 500 us spin window cannot absorb a 1500 us late wake: it ends 1 ms past the deadline.
    {
        int64_t clock = 0;
        int sleeps = 0;
        RunSingleStageWait(
            frame_ns, 500000, kMinPacerSleepNs, [&] { return clock; },
            [&](int64_t sleep_ns) {
                ++sleeps;
                clock += sleep_ns + 1500000;
            },
            [&] { clock += 10000; });
        assert(sleeps == 1);
        assert(clock - frame_ns == 1000000);
    }
    // Two-stage wait with a 2000 us spin window absorbs 0, 500, 1500, and 1950 us stage-2
    // overshoots with zero deadline miss.
    const int64_t stage2_overshoots[] = {0, 500000, 1500000, 1950000};
    for (int64_t s2_jitter : stage2_overshoots) {
        uint64_t clock = 0;
        int sleeps = 0;
        RunTwoStageWait(
            uint64_t(frame_ns), 2000000, uint64_t(kMinPacerSleepNs), uint64_t(kCoarseWakeLeadNs),
            uint64_t(kCoarseWakeThreshNs), [&] { return clock; },
            [&](uint64_t target) {
                ++sleeps;
                assert(target > clock);
                const uint64_t jitter = (sleeps == 1) ? 500000ULL : uint64_t(s2_jitter);
                clock = target + jitter;
            },
            [&] { clock += 10000; });
        assert(sleeps == 2);
        assert(clock == uint64_t(frame_ns));
    }
    // A 3.4 ms stage-1 overshoot skips stage 2 and finishes cleanly via spin.
    {
        uint64_t clock = 0;
        int sleeps = 0;
        RunTwoStageWait(
            uint64_t(frame_ns), 2000000, uint64_t(kMinPacerSleepNs), uint64_t(kCoarseWakeLeadNs),
            uint64_t(kCoarseWakeThreshNs), [&] { return clock; },
            [&](uint64_t target) {
                ++sleeps;
                assert(target > clock);
                clock = target + 3400000ULL;
            },
            [&] { clock += 10000; });
        assert(sleeps == 1);
        assert(clock == uint64_t(frame_ns));
    }
}

static void TestEarlyWakeAndSpinBounds() {
    // Stage-2 early wakeup returning 500 us shy of spin target triggers another stage-2 sleep.
    {
        uint64_t clock = 0;
        int sleeps = 0;
        int relaxes = 0;
        RunTwoStageWait(
            20000000ULL, 2000000ULL, uint64_t(kMinPacerSleepNs), uint64_t(kCoarseWakeLeadNs),
            uint64_t(kCoarseWakeThreshNs), [&] { return clock; },
            [&](uint64_t target) {
                ++sleeps;
                assert(target > clock);
                clock = (sleeps == 2) ? target - 500000ULL : target;
            },
            [&] {
                ++relaxes;
                clock += 10000ULL;
            });
        assert(sleeps == 3);
        assert(relaxes == 200);
        assert(clock == 20000000ULL);
    }
    // Early wakeup returning 10 us shy of spin target finishes via relax spin without thrashing.
    {
        uint64_t clock = 0;
        int sleeps = 0;
        int relaxes = 0;
        RunTwoStageWait(
            20000000ULL, 2000000ULL, uint64_t(kMinPacerSleepNs), uint64_t(kCoarseWakeLeadNs),
            uint64_t(kCoarseWakeThreshNs), [&] { return clock; },
            [&](uint64_t target) {
                ++sleeps;
                assert(target > clock);
                clock = target - 10000ULL;
            },
            [&] {
                ++relaxes;
                clock += 10000ULL;
            });
        assert(sleeps == 2);
        assert(relaxes > 0 && relaxes <= 201);
        assert(clock == 20000000ULL);
    }
    // BB_PACER_SPIN_US=0 sleeps to deadline; only remainder <= 50 us spins.
    {
        uint64_t clock = 0;
        std::vector<uint64_t> targets;
        RunTwoStageWait(
            10000000ULL, 0ULL, uint64_t(kMinPacerSleepNs), uint64_t(kCoarseWakeLeadNs),
            uint64_t(kCoarseWakeThreshNs), [&] { return clock; },
            [&](uint64_t target) {
                targets.push_back(target);
                clock = (targets.size() == 2) ? target - 40000ULL : target;
            },
            [&] { clock += 10000ULL; });
        assert(targets.size() == 2);
        assert(targets[0] == 10000000ULL - uint64_t(kCoarseWakeLeadNs));
        assert(targets[1] == 10000000ULL);
        assert(clock == 10000000ULL);
    }
    // BB_PACER_SPIN_US=5000 sleeps to -5 ms and spins the tail.
    {
        uint64_t clock = 0;
        std::vector<uint64_t> targets;
        int relaxes = 0;
        RunTwoStageWait(
            20000000ULL, 5000000ULL, uint64_t(kMinPacerSleepNs), uint64_t(kCoarseWakeLeadNs),
            uint64_t(kCoarseWakeThreshNs), [&] { return clock; },
            [&](uint64_t target) {
                targets.push_back(target);
                clock = target;
            },
            [&] {
                ++relaxes;
                clock += 25000ULL;
            });
        assert(targets.size() == 2);
        assert(targets[0] == 15000000ULL - uint64_t(kCoarseWakeLeadNs));
        assert(targets[1] == 15000000ULL);
        assert(relaxes == 200);
        assert(clock == 20000000ULL);
    }
}

static void TestSingleStageEdgeCases() {
    // Interrupted nanosleep (EINTR) retries until the spin window is reached.
    {
        int64_t clock = 0;
        int sleeps = 0;
        int relaxes = 0;
        RunSingleStageWait(
            10000000, 500000, kMinPacerSleepNs, [&] { return clock; },
            [&](int64_t sleep_ns) {
                ++sleeps;
                clock += (sleeps == 1) ? 2000000 : sleep_ns;
            },
            [&] {
                ++relaxes;
                clock += 10000;
            });
        assert(sleeps == 2);
        assert(relaxes == 50);
        assert(clock == 10000000);
    }
    // spin=0 with 40 us remaining skips sleep and spins directly.
    {
        int64_t clock = 0;
        int sleeps = 0;
        int relaxes = 0;
        RunSingleStageWait(
            40000, 0, kMinPacerSleepNs, [&] { return clock; },
            [&](int64_t) { ++sleeps; },
            [&] {
                ++relaxes;
                clock += 10000;
            });
        assert(sleeps == 0);
        assert(relaxes == 4);
    }
    // Overdue deadline returns immediately.
    {
        int sleeps = 0, relaxes = 0;
        RunSingleStageWait(
            1000, 500000, kMinPacerSleepNs, [] { return int64_t(5000); },
            [&](int64_t) { ++sleeps; }, [&] { ++relaxes; });
        assert(sleeps == 0 && relaxes == 0);
    }
}

int main() {
    TestNsToTicks();
    TestComputePacerWaitUs();
    TestWakeupJitter();
    TestEarlyWakeAndSpinBounds();
    TestSingleStageEdgeCases();
    return 0;
}
