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

    std::puts("thermal-step-test: OK");
    return 0;
}
