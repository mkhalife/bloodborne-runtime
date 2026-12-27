// SPDX-License-Identifier: GPL-2.0-or-later
// Unit tests for BbCopy::Pool condvar waiting (gpu/shim/bbport_copy.cpp):
// Async, AfterCopies epoch ordering, WaitAsync, nested Async in callbacks, and ParallelFor.
#include "bbport_copy.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

extern "C" std::uint64_t runtime_disabled_optimizations = 0;

namespace Common {
void SetCurrentThreadName(const char*) {}
} // namespace Common

int main() {
    setenv("BB_COPY_THREADS", "4", 1);
    assert(BbCopy::Enabled());

    // 1. Async + WaitAsync completes every task.
    {
        std::atomic<int> count{0};
        constexpr int kTasks = 64;
        for (int i = 0; i < kTasks; ++i) {
            BbCopy::Async([&count, i] {
                if ((i & 7) == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                count.fetch_add(1, std::memory_order_relaxed);
            });
        }
        BbCopy::WaitAsync();
        assert(count.load(std::memory_order_acquire) == kTasks);
    }

    // 2. AfterCopies preserves strict epoch ordering across multiple waves.
    {
        std::mutex mu;
        std::vector<int> events;
        auto push = [&](int v) {
            std::lock_guard lk{mu};
            events.push_back(v);
        };
        for (int i = 0; i < 8; ++i) {
            BbCopy::Async([&push] {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                push(1);
            });
        }
        BbCopy::AfterCopies([&] {
            push(2);
            // Nested Async scheduled from inside an epoch callback.
            BbCopy::Async([&push] {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                push(3);
            });
        });
        for (int i = 0; i < 8; ++i) {
            BbCopy::Async([&push] { push(4); });
        }
        BbCopy::AfterCopies([&push] { push(5); });
        BbCopy::WaitAsync();

        bool saw2 = false, saw5 = false;
        int ones = 0, threes = 0, fours = 0;
        for (int e : events) {
            if (e == 1) {
                assert(!saw2);
                ++ones;
            } else if (e == 2) {
                assert(!saw2 && ones == 8);
                saw2 = true;
            } else if (e == 3) {
                assert(saw2);
                ++threes;
            } else if (e == 4) {
                assert(!saw5);
                ++fours;
            } else if (e == 5) {
                assert(saw2 && fours == 8);
                saw5 = true;
            }
        }
        assert(ones == 8 && threes == 1 && fours == 8 && saw2 && saw5);
    }

    // 3. ParallelFor executes every index exactly once, including when workers finish last.
    {
        for (int round = 0; round < 32; ++round) {
            constexpr std::size_t kItems = 128;
            std::vector<std::atomic<int>> hits(kItems);
            for (auto& h : hits) h.store(0, std::memory_order_relaxed);
            BbCopy::ParallelFor(kItems, [&](std::size_t idx) {
                if (idx == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                hits[idx].fetch_add(1, std::memory_order_relaxed);
            });
            for (std::size_t i = 0; i < kItems; ++i) {
                assert(hits[i].load(std::memory_order_relaxed) == 1);
            }
        }
    }

    // 4. ParallelFor handles count == 0 and count == 1.
    {
        int calls = 0;
        BbCopy::ParallelFor(0, [&](std::size_t) { ++calls; });
        assert(calls == 0);
        BbCopy::ParallelFor(1, [&](std::size_t i) {
            assert(i == 0);
            ++calls;
        });
        assert(calls == 1);
    }

    std::printf("copy-pool-test: OK\n");
    return 0;
}
