// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_thermal_step.h"

#include <cassert>
#include <cstdint>
#include <cstdio>

int main() {
    using BbFrameRate::ThermalStepState;
    constexpr std::uint64_t Sec = 1'000'000'000ULL;
    ThermalStepState st;

    // Steady nominal/fair stays at user target.
    assert(st.Update(40, 0, 1 * Sec) == 40 && !st.Active());
    assert(st.Update(40, 1, 5 * Sec) == 40 && !st.Active());

    // Serious (2) steps down immediately to 30 FPS.
    assert(st.Update(40, 2, 10 * Sec) == 30 && st.Active());

    // Cooling to fair (1) starts the 30 s calm window without jumping back yet.
    assert(st.Update(40, 1, 12 * Sec) == 30 && st.Active());
    assert(st.Update(40, 0, 41 * Sec) == 30 && st.Active()); // 29 s elapsed

    // Re-spike to critical (3) resets calm window.
    assert(st.Update(40, 3, 41 * Sec + 500) == 30 && st.Active());
    assert(st.Update(40, 0, 42 * Sec) == 30 && st.Active()); // calm restarts at 42 s
    assert(st.Update(40, 0, 71 * Sec) == 30 && st.Active()); // 29 s elapsed
    assert(st.Update(40, 0, 72 * Sec) == 40 && !st.Active()); // 30 s elapsed -> recovered

    // 60 FPS target steps down to 30 and recovers to 60.
    assert(st.Update(60, 2, 80 * Sec) == 30 && st.Active());
    assert(st.Update(60, 1, 85 * Sec) == 30 && st.Active());
    assert(st.Update(60, 1, 115 * Sec) == 60 && !st.Active());

    // User lowering target to 30 clears active step-down immediately.
    assert(st.Update(60, 2, 120 * Sec) == 30 && st.Active());
    assert(st.Update(30, 2, 121 * Sec) == 30 && !st.Active());

    // Unknown thermal state (< 0) resets and preserves user target.
    assert(st.Update(60, 2, 130 * Sec) == 30 && st.Active());
    assert(st.Update(60, -1, 131 * Sec) == 60 && !st.Active());

    // Pause >5 s restarts calm hysteresis window regardless of dirty flag (checked via helper
    // used in FrameStep before calling Update).
    assert(st.Update(60, 2, 140 * Sec) == 30 && st.Active());
    assert(st.Update(60, 0, 141 * Sec) == 30 && st.Active()); // calm_since_ns = 141 s
    assert(!ThermalStepState::ShouldRestartCalmAfterPause(0, 150 * Sec));
    assert(!ThermalStepState::ShouldRestartCalmAfterPause(141 * Sec, 146 * Sec)); // exactly 5 s
    assert(ThermalStepState::ShouldRestartCalmAfterPause(141 * Sec, 146 * Sec + 1)); // >5 s
    assert(!ThermalStepState::ShouldRestartCalmAfterPause(146 * Sec, 141 * Sec)); // clock backwards
    // Simulate a dirty=true wakeup after a 10 s pause while already active and calming.
    if (ThermalStepState::ShouldRestartCalmAfterPause(141 * Sec, 151 * Sec)) {
        st.calm_since_ns = 0;
    }
    assert(st.Update(60, 0, 151 * Sec) == 30 && st.Active()); // restarts calm at 151 s
    assert(st.Update(60, 0, 180 * Sec) == 30 && st.Active()); // 29 s elapsed since 151 s
    assert(st.Update(60, 0, 181 * Sec) == 60 && !st.Active()); // 30 s elapsed -> recovered

    // Unclamped measured_period_ns preserves slow frames above 33.3 ms up to the 50 ms cap.
    constexpr float kFrame30 = 1.0f / 30.0f;
    const std::uint64_t kFrame30Ns = std::uint64_t(double(kFrame30) * 1.0e9);
    const std::uint64_t p40 = ThermalStepState::MeasuredPeriodNs(0.040f, kFrame30);
    assert(p40 == std::uint64_t(double(0.040f) * 1.0e9) && p40 > 33'333'334ULL &&
           p40 < 40'000'001ULL);
    assert(ThermalStepState::MeasuredPeriodNs(0.080f, kFrame30) == 50'000'000ULL);
    const std::uint64_t p16 = ThermalStepState::MeasuredPeriodNs(0.016f, kFrame30);
    assert(p16 == std::uint64_t(double(0.016f) * 1.0e9) && p16 > 15'999'000ULL &&
           p16 < 16'001'000ULL);
    assert(ThermalStepState::MeasuredPeriodNs(-1.0f, kFrame30) == kFrame30Ns);
    assert(ThermalStepState::MeasuredPeriodNs(0.0f, kFrame30) == kFrame30Ns);
    assert(ThermalStepState::MeasuredPeriodNs(1.0f / 0.0f, kFrame30) == kFrame30Ns);

    std::puts("thermal-step-test: OK");
    return 0;
}
