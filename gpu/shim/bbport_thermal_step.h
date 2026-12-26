// SPDX-License-Identifier: GPL-2.0-or-later
// Pure thermal-adaptive frame-rate step-down state machine shared with thermal-step-test.
#pragma once

#include <cstdint>

namespace BbFrameRate {

struct ThermalStepState {
    static constexpr int kSteppedFps = 30;
    static constexpr int kThermalSerious = 2;
    static constexpr std::uint64_t kCalmHysteresisNs = 30'000'000'000ULL;

    bool active = false;
    std::uint64_t calm_since_ns = 0;

    /// Returns the effective target FPS given the user's chosen cap, NSProcessInfo thermalState
    /// (0 nominal, 1 fair, 2 serious, 3 critical, <0 unknown), and monotonic timestamp in ns.
    int Update(int user_target_fps, int thermal_state, std::uint64_t now_ns) {
        if (user_target_fps <= kSteppedFps || thermal_state < 0) {
            Reset();
            return user_target_fps;
        }
        if (thermal_state >= kThermalSerious) {
            active = true;
            calm_since_ns = 0;
            return kSteppedFps;
        }
        if (active) {
            if (calm_since_ns == 0) {
                calm_since_ns = now_ns;
                return kSteppedFps;
            }
            if (now_ns >= calm_since_ns && (now_ns - calm_since_ns) >= kCalmHysteresisNs) {
                Reset();
                return user_target_fps;
            }
            return kSteppedFps;
        }
        return user_target_fps;
    }

    void Reset() {
        active = false;
        calm_since_ns = 0;
    }

    bool Active() const { return active; }
};

} // namespace BbFrameRate
