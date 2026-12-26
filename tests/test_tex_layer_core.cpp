// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_tex_layer_core.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <thread>
#include <vector>

using namespace BbTexLayerCore;

static void TestZeroAndWrapGuards() {
    Registry reg;
    assert(!reg.Register(0, 0x1000, 0x100, 2, 0, 0, BindSrv));
    assert(!reg.Register(0x10, 0, 0x100, 2, 0, 0, BindSrv));
    assert(!reg.Register(0x10, 0x1000, 0, 2, 0, 0, BindSrv));
    assert(!reg.Register(0x10, UINT64_MAX - 16, 64, 2, 0, 0, BindSrv));
    assert(!reg.Unregister(0, true));
    assert(!reg.Unregister(0x10, true));
    assert(!reg.LookupCovering(0, 0x100).found);
    assert(!reg.LookupCovering(0x1000, 0).found);
    assert(!reg.LookupCovering(UINT64_MAX - 8, 32).found);
    assert(!reg.LookupCovering(0x1000, 0x100).found);
    const auto st = reg.Stats();
    assert(st.live_dev_tex == 0);
    assert(st.unmatched_releases == 1);
}

static void TestClassifyAndLookup() {
    Registry reg;
    assert(Registry::ClassifyImmutable(BindSrv));
    assert(!Registry::ClassifyImmutable(0));
    assert(!Registry::ClassifyImmutable(BindSrv | BindRtv));
    assert(!Registry::ClassifyImmutable(BindSrv | BindDsv));
    assert(!Registry::ClassifyImmutable(BindSrv | BindUav));

    // Immutable 2D texture.
    assert(reg.Register(0x100, 0x200000, 0x4000, 2, 1, 2, BindSrv));
    // Duplicate SRV on same dev_tex increments srv_calls without duplicating live entry.
    assert(!reg.Register(0x100, 0x200000, 0x4000, 2, 1, 2, BindSrv));
    // Mismatched address for same dev_tex is ignored and counted.
    assert(!reg.Register(0x100, 0x300000, 0x4000, 2, 1, 2, BindSrv));

    auto exact = reg.LookupCovering(0x200000, 0x4000);
    assert(exact.found && exact.immutable && exact.dev_tex == 0x100 && exact.gen == 1);

    // Mip/subrange view inside the covering entry.
    auto sub = reg.LookupCovering(0x201000, 0x1000);
    assert(sub.found && sub.immutable && sub.gen == 1);

    // Range extending outside the entry is not covered.
    auto outside = reg.LookupCovering(0x202000, 0x4000);
    assert(!outside.found && !outside.immutable);
    assert(reg.LookupCovering(0x200000, 0x1000).found);

    // Overlapping writable RT disqualifies immutability for the overlapped range.
    assert(reg.Register(0x200, 0x202000, 0x2000, 2, 0, 0, BindSrv | BindRtv));
    auto mixed = reg.LookupCovering(0x200000, 0x4000);
    assert(mixed.found && !mixed.immutable);

    auto st = reg.Stats();
    assert(st.srv_calls == 4);
    assert(st.registered_total == 2);
    assert(st.live_dev_tex == 2);
    assert(st.live_immutable == 1);
    assert(st.live_bytes == 0x6000);
    assert(st.live_immutable_bytes == 0x4000);
    assert(st.addr_mismatch_ignored == 1);

    // Unregistering writable entry restores immutability on 0x200000.
    assert(reg.Unregister(0x200, true));
    auto restored = reg.LookupCovering(0x200000, 0x4000);
    assert(restored.found && restored.immutable);
    assert(reg.HasPendingReleases());
}

static void TestReuseGenerationAndDrainCap() {
    Registry reg(2);
    assert(reg.Register(0x1, 0x400000, 0x1000, 2, 0, 0, BindSrv));
    const auto g1 = reg.LookupCovering(0x400000, 0x1000).gen;
    assert(reg.Unregister(0x1, true));
    assert(!reg.LookupCovering(0x400000, 0x1000).found);

    // Immediate reuse at exact same address gets a strictly newer generation.
    assert(reg.Register(0x2, 0x400000, 0x1000, 2, 0, 0, BindSrv));
    const auto g2 = reg.LookupCovering(0x400000, 0x1000).gen;
    assert(g2 > g1);
    assert(reg.LookupCovering(0x400000, 0x1000).found);

    // Pending queue cap drops oldest cleanly.
    assert(reg.Register(0x3, 0x500000, 0x1000, 2, 0, 0, BindSrv));
    assert(reg.Register(0x4, 0x600000, 0x1000, 2, 0, 0, BindSrv));
    assert(reg.Unregister(0x3, true));
    assert(reg.Unregister(0x4, true));
    assert(reg.Stats().pending_dropped == 1);
    assert(reg.Stats().pending_count == 2);

    std::vector<PendingRelease> drained;
    assert(reg.DrainPendingReleases(drained, 1) == 1);
    assert(drained.size() == 1 && drained[0].gpu_addr == 0x500000);
    assert(reg.HasPendingReleases());
    assert(reg.DrainPendingReleases(drained, 4) == 1);
    assert(drained.size() == 2 && drained[1].gpu_addr == 0x600000);
    assert(!reg.HasPendingReleases());
}

static void TestConcurrency() {
    Registry reg;
    std::atomic<bool> done{false};
    constexpr int kWorkers = 4;
    constexpr int kPerWorker = 200;

    std::vector<std::thread> threads;
    for (int t = 0; t < kWorkers; ++t) {
        threads.emplace_back([&, t] {
            const std::uint64_t base_tex = std::uint64_t(t + 1) << 20;
            const std::uint64_t base_addr = 0x10000000ULL + (std::uint64_t(t) << 24);
            for (int i = 0; i < kPerWorker; ++i) {
                const std::uint64_t tex = base_tex + i;
                const std::uint64_t addr = base_addr + std::uint64_t(i) * 0x1000;
                reg.Register(tex, addr, 0x1000, 2, 0, 0, (i & 1) ? BindSrv : (BindSrv | BindRtv));
                if ((i & 3) == 0) {
                    (void)reg.LookupCovering(addr, 0x1000);
                }
                reg.Unregister(tex, true);
            }
        });
    }
    std::thread drainer([&] {
        std::vector<PendingRelease> batch;
        while (!done.load(std::memory_order_acquire) || reg.HasPendingReleases()) {
            batch.clear();
            reg.DrainPendingReleases(batch, 64);
            std::this_thread::yield();
        }
    });
    for (auto& th : threads) {
        th.join();
    }
    done.store(true, std::memory_order_release);
    drainer.join();

    const auto st = reg.Stats();
    assert(st.registered_total == kWorkers * kPerWorker);
    assert(st.unregistered_total == kWorkers * kPerWorker);
    assert(st.live_dev_tex == 0);
    assert(st.live_bytes == 0);
    assert(!reg.HasPendingReleases());
}

int main() {
    TestZeroAndWrapGuards();
    TestClassifyAndLookup();
    TestReuseGenerationAndDrainCap();
    TestConcurrency();
    return 0;
}
