// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: a second thread for the GPU command thread's per-draw work (bbport's docs/parallel_gpu.md,
// "Texture binding on a helper thread"). The GPU thread forks one task per draw and joins it
// before anything that depends on the task's results; the helper spins for the next task
// while draws flow and sleeps after a short idle period.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>
#if defined(__x86_64__)
#include <x86intrin.h> // arm64: bbport_arm64_compat.h
#endif

#include "common/thread.h"
#include "common/types.h"

namespace Vulkan {

class BindHelper {
public:
    using Task = void (*)(void*);

    explicit BindHelper(bool enabled) {
        if (enabled) {
            thread = std::jthread([this](std::stop_token stop) { Run(stop); });
        }
    }

    ~BindHelper() {
        if (thread.joinable()) {
            thread.request_stop();
            posted.fetch_add(1, std::memory_order_seq_cst);
            posted.notify_one();
        }
    }

    [[nodiscard]] bool Available() const noexcept {
        return thread.joinable();
    }

    /// True on the helper thread (its callees must not join it).
    [[nodiscard]] static bool OnHelper() noexcept {
        return on_helper;
    }

    /// True between Fork() and Join() (GPU thread only).
    [[nodiscard]] bool Active() const noexcept {
        return active;
    }

    /// Starts `task(context)` on the helper.
    void Fork(Task task_, void* context_) {
        task = task_;
        context = context_;
        active = true;
        posted.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst)) {
            posted.notify_one();
        }
    }

    /// Waits for the forked task; no-op when none is running.
    void Join() {
        if (!active) {
            return;
        }
        const u64 target = posted.load(std::memory_order_relaxed);
        if (done.load(std::memory_order_acquire) != target) {
            const u64 start = __rdtsc();
            while (done.load(std::memory_order_acquire) != target) {
                __builtin_ia32_pause();
            }
            wait_cycles += __rdtsc() - start;
        }
        active = false;
    }

    /// Cycles the GPU thread waited in Join() and the helper spent in tasks (BB_FRAME_STATS).
    u64 wait_cycles = 0;
    std::atomic<u64> task_cycles{0};

private:
    void Run(std::stop_token stop) {
        Common::SetCurrentThreadName("bb:TexBind");
        on_helper = true;
        u64 seen = 0;
        static const u64 spin_us = [] {
            if (const char* env = std::getenv("BB_BIND_SPIN_US")) {
                char* end = nullptr;
                const long v = std::strtol(env, &end, 10);
                if (end != env && *end == '\0') {
                    return static_cast<u64>(std::clamp<long>(v, 0, 1000));
                }
            }
            return u64{100};
        }();
#if defined(__aarch64__)
        static const u64 spin_ticks = [] {
            u64 freq = 0;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
            return (freq * spin_us) / 1000000ull;
        }();
        auto read_ticks = []() noexcept -> u64 {
            u64 ticks = 0;
            __asm__ volatile("mrs %0, cntvct_el0" : "=r"(ticks));
            return ticks;
        };
#endif
        while (!stop.stop_requested()) {
            // Draws arrive every few microseconds while a frame is recorded: spin, and sleep
            // only after a pause longer than that (between frames).
            u64 now = posted.load(std::memory_order_acquire);
            if (now == seen) {
                if (spin_us == 0) {
                    sleeping.store(true, std::memory_order_seq_cst);
                    posted.wait(seen, std::memory_order_seq_cst);
                    sleeping.store(false, std::memory_order_relaxed);
                    now = posted.load(std::memory_order_acquire);
                } else {
#if defined(__aarch64__)
                    const u64 spin_until = read_ticks() + spin_ticks;
                    const auto spin_expired = [&] { return read_ticks() >= spin_until; };
#else
                    const auto spin_until =
                        std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
                    const auto spin_expired = [&] {
                        return std::chrono::steady_clock::now() >= spin_until;
                    };
#endif
                    for (u32 spins = 1; now == seen; ++spins) {
                        __builtin_ia32_pause();
                        if (!(spins & 255) && spin_expired()) {
                            sleeping.store(true, std::memory_order_seq_cst);
                            posted.wait(seen, std::memory_order_seq_cst);
                            sleeping.store(false, std::memory_order_relaxed);
                        }
                        now = posted.load(std::memory_order_acquire);
                    }
                }
            }
            if (stop.stop_requested()) {
                break;
            }
            seen = now;
            const u64 start = __rdtsc();
            task(context);
            task_cycles.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
            done.store(seen, std::memory_order_release);
        }
    }

    static inline thread_local bool on_helper = false;
    Task task = nullptr;
    void* context = nullptr;
    bool active = false;
    alignas(64) std::atomic<u64> posted{0};
    alignas(64) std::atomic<u64> done{0};
    alignas(64) std::atomic<bool> sleeping{false};
    std::jthread thread;
};

} // namespace Vulkan
