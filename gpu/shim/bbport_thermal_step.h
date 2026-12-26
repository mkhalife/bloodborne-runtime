// SPDX-License-Identifier: GPL-2.0-or-later
// Pure thermal-adaptive frame-rate step-down state machine shared with thermal-step-test.
#pragma once

#include <cmath>
#include <cstdint>

namespace BbFrameRate {

struct ThermalStepState {
    static constexpr int kSteppedFps = 30;
    static constexpr int kThermalSerious = 2;
    static constexpr std::uint64_t kCalmHysteresisNs = 30'000'000'000ULL;
    static constexpr std::uint64_t kPauseResetNs = 5'000'000'000ULL;
    static constexpr std::uint64_t kMaxRtPeriodNs = 50'000'000ULL;

    bool active = false;
    std::uint64_t calm_since_ns = 0;

    /// Returns true if FrameStep paused longer than kPauseResetNs since the last thermal check,
    /// so the calm recovery hysteresis window should restart (even if limit_dirty was set).
    static bool ShouldRestartCalmAfterPause(std::uint64_t last_check_ns, std::uint64_t now_ns) {
        return last_check_ns != 0 && now_ns > last_check_ns &&
               (now_ns - last_check_ns) > kPauseResetNs;
    }

    /// Converts the pacer's unclamped measured frame time (seconds) to nanoseconds for RT period
    /// tracking, capped at kMaxRtPeriodNs (50 ms) so slow frames below 30 FPS are represented.
    static std::uint64_t MeasuredPeriodNs(float measured_s, float fallback_s) {
        const float raw = (std::isfinite(measured_s) && measured_s > 0.0f) ? measured_s : fallback_s;
        if (!(std::isfinite(raw) && raw > 0.0f)) return 0;
        const double ns = double(raw) * 1.0e9;
        return ns >= double(kMaxRtPeriodNs) ? kMaxRtPeriodNs : std::uint64_t(ns);
    }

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
