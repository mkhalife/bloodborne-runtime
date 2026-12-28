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

void TestSentinelArena() {
    constexpr std::uint64_t Base = 0x1000000000ull;
    constexpr std::uint64_t End = Base + 0x100000ull; // 1 MiB test arena
    BbTexLayerCore::SentinelArena arena(Base, End);

    assert(!BbTexLayerCore::IsSentinelAddr(Base, Base + 0x10000, End));
    assert(BbTexLayerCore::IsSentinelAddr(Base, Base, End));
    assert(!BbTexLayerCore::IsSentinelAddr(End, Base, End));

    std::uint64_t s1 = 0, s2 = 0, s3 = 0;
    const std::uint64_t a1 = arena.Allocate(100, &s1);   // rounds up to 4096
    const std::uint64_t a2 = arena.Allocate(8192, &s2);  // 8192
    const std::uint64_t a3 = arena.Allocate(5000, &s3);  // rounds up to 8192
    assert(s1 == 4096 && s2 == 8192 && s3 == 8192);
    assert(a1 == Base && a2 == a1 + s1 && a3 == a2 + s2);
    assert(arena.LiveCount() == 3 && arena.LiveBytes() == s1 + s2 + s3);

    // Free middle and head, verify coalesce + reuse without overlap.
    assert(arena.Free(a2, s2));
    assert(arena.Free(a1, s1));
    assert(arena.LiveCount() == 1 && arena.LiveBytes() == s3);
    std::uint64_t s4 = 0;
    const std::uint64_t a4 = arena.Allocate(12288, &s4);
    assert(a4 == Base && s4 == 12288);

    // Reject out-of-range free and over-allocation.
    assert(!arena.Free(0xdeadbeefull, 4096));
    assert(arena.Allocate(0x200000ull) == 0);
    assert(arena.AllocFailures() == 1);

    // Free remaining slots and confirm cursor rewinds so full arena is reusable.
    assert(arena.Free(a3, s3));
    assert(arena.Free(a4, s4));
    assert(arena.LiveCount() == 0 && arena.LiveBytes() == 0);
    const std::uint64_t full = arena.Allocate(0x100000ull);
    assert(full == Base);
}

void TestDetileThin1DMip() {
    auto ref_encode = [](const std::vector<std::uint8_t>& lin, std::uint32_t w, std::uint32_t h,
                         std::uint32_t pitch, std::uint32_t bpe) {
        const std::size_t tiles_x = pitch / 8;
        const std::size_t tiles_y = (h + 7) / 8;
        std::vector<std::uint8_t> tiled(tiles_x * tiles_y * 64 * bpe, 0xcd);
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::uint32_t p = (x & 1u) | ((y & 1u) << 1) | ((x & 2u) << 1) |
                                        ((y & 2u) << 2) | ((x & 4u) << 2) | ((y & 4u) << 3);
                const std::size_t tile = std::size_t(y / 8) * tiles_x + (x / 8);
                const std::size_t dst_off = (tile * 64 + p) * bpe;
                const std::size_t src_off = (std::size_t(y) * w + x) * bpe;
                std::memcpy(tiled.data() + dst_off, lin.data() + src_off, bpe);
            }
        }
        return tiled;
    };

    const struct {
        std::uint32_t w, h, bpe;
    } cases[] = {
        {1, 1, 4},
        {3, 5, 4},
        {16, 16, 4},
        {17, 9, 8},
        {32, 24, 8},
        {1, 1, 16},
        {13, 19, 16},
        {64, 32, 16},
    };
    for (const auto& c : cases) {
        std::uint32_t pitch = (c.w + 7u) & ~7u;
        const std::uint32_t h_al = (c.h + 7u) & ~7u;
        while ((std::size_t(pitch) * h_al * c.bpe) % 256u != 0) {
            pitch += 8u;
        }
        std::vector<std::uint8_t> lin(std::size_t(c.w) * c.h * c.bpe);
        for (std::size_t i = 0; i < lin.size(); ++i) {
            lin[i] = static_cast<std::uint8_t>((i * 131u + c.w * 17u + c.bpe) & 0xffu);
        }
        const auto tiled = ref_encode(lin, c.w, c.h, pitch, c.bpe);
        const std::size_t dst_stride = std::size_t(c.w) * c.bpe + 13u;
        std::vector<std::uint8_t> out(dst_stride * c.h, 0xee);
        assert(BbTexLayerCore::DetileThin1DMip(tiled.data(), tiled.size(), out.data(), dst_stride,
                                               c.w, c.h, pitch, c.bpe));
        for (std::uint32_t y = 0; y < c.h; ++y) {
            assert(std::memcmp(out.data() + std::size_t(y) * dst_stride,
                               lin.data() + std::size_t(y) * c.w * c.bpe,
                               std::size_t(c.w) * c.bpe) == 0);
        }
        assert(!BbTexLayerCore::DetileThin1DMip(tiled.data(), tiled.size() - 1, out.data(),
                                                dst_stride, c.w, c.h, pitch, c.bpe));
    }
    std::uint8_t dummy[64]{};
    assert(!BbTexLayerCore::DetileThin1DMip(dummy, sizeof(dummy), dummy, 16, 4, 4, 7, 4));
}

void TestSentinelPendingNeverDrops() {
    // Small max_pending_ for regular textures must never drop sentinel VA releases.
    BbTexLayerCore::Registry reg(2);
    const std::uint64_t base = BbTexLayerCore::DefaultSentinelBase;
    constexpr int N = 600;
    for (int i = 0; i < N; ++i) {
        const std::uint64_t dev = 0x100000ull + std::uint64_t(i) * 16u;
        const std::uint64_t addr = base + std::uint64_t(i) * 4096u;
        assert(reg.Register(dev, addr, 4096u, 3, 0, 0, BbTexLayerCore::BindSrv));
        assert(reg.Unregister(dev, true));
    }
    const auto st = reg.Stats();
    assert(st.pending_dropped == 0);
    assert(st.pending_count == N);
    std::vector<BbTexLayerCore::PendingRelease> out;
    std::size_t total = 0;
    while (reg.HasPendingReleases()) {
        const std::size_t got = reg.DrainPendingReleases(out, 64);
        assert(got > 0);
        total += got;
    }
    assert(total == N);
    assert(out.size() == N);
    assert(reg.Stats().pending_count == 0);
}

static void TestNeedsFormatViewsForNative() {
    // Non-sRGB block-compressed pairs require MTLTextureUsagePixelFormatView.
    assert(NeedsFormatViewsForNative(139u)); // BC4 Unorm
    assert(NeedsFormatViewsForNative(140u)); // BC4 Snorm
    assert(NeedsFormatViewsForNative(141u)); // BC5 Unorm
    assert(NeedsFormatViewsForNative(142u)); // BC5 Snorm
    assert(NeedsFormatViewsForNative(143u)); // BC6H Ufloat
    assert(NeedsFormatViewsForNative(144u)); // BC6H Sfloat

    // sRGB<->linear BC pairs and uncompressed formats do not enable it.
    assert(!NeedsFormatViewsForNative(131u)); // BC1 RGB Unorm
    assert(!NeedsFormatViewsForNative(133u)); // BC1 RGBA Unorm
    assert(!NeedsFormatViewsForNative(134u)); // BC1 RGBA sRGB
    assert(!NeedsFormatViewsForNative(135u)); // BC2 Unorm
    assert(!NeedsFormatViewsForNative(136u)); // BC2 sRGB
    assert(!NeedsFormatViewsForNative(137u)); // BC3 Unorm
    assert(!NeedsFormatViewsForNative(138u)); // BC3 sRGB
    assert(!NeedsFormatViewsForNative(145u)); // BC7 Unorm
    assert(!NeedsFormatViewsForNative(146u)); // BC7 sRGB
    assert(!NeedsFormatViewsForNative(37u));  // R8G8B8A8 Unorm
    assert(!NeedsFormatViewsForNative(43u));  // R8G8B8A8 sRGB
    assert(!NeedsFormatViewsForNative(44u));  // B8G8R8A8 Unorm
    assert(!NeedsFormatViewsForNative(50u));  // B8G8R8A8 sRGB
    assert(!NeedsFormatViewsForNative(0u));
}

struct TrackedPayload {
    int id = 0;
    int* drops = nullptr;
    TrackedPayload() = default;
    TrackedPayload(int id_, int* drops_) : id(id_), drops(drops_) {}
    TrackedPayload(const TrackedPayload&) = delete;
    TrackedPayload& operator=(const TrackedPayload&) = delete;
    TrackedPayload(TrackedPayload&& o) noexcept : id(o.id), drops(o.drops) {
        o.drops = nullptr;
    }
    TrackedPayload& operator=(TrackedPayload&& o) noexcept {
        if (this != &o) {
            if (drops) {
                ++(*drops);
            }
            id = o.id;
            drops = o.drops;
            o.drops = nullptr;
        }
        return *this;
    }
    ~TrackedPayload() {
        if (drops) {
            ++(*drops);
        }
    }
};

static void TestPendingRetryQueue() {
    // Classification rules.
    assert(ClassifyUploadOutcome(true, false, 0) == RetryDecision::Succeeded);
    assert(ClassifyUploadOutcome(false, true, 0) == RetryDecision::Retry);
    assert(ClassifyUploadOutcome(false, true, DefaultMaxRetryAttempts - 1) == RetryDecision::Retry);
    assert(ClassifyUploadOutcome(false, true, DefaultMaxRetryAttempts) ==
           RetryDecision::DropPermanent);
    assert(ClassifyUploadOutcome(false, false, 0) == RetryDecision::DropPermanent);

    // Item cap eviction, byte cap eviction, oversize rejection.
    int drops = 0;
    PendingRetryQueue<TrackedPayload> q(2, 100);
    assert(!q.HasPending());

    auto r = q.Enqueue(TrackedPayload{1, &drops}, 40, 0);
    assert(r.accepted && r.evicted == 0 && q.HasPending());
    r = q.Enqueue(TrackedPayload{2, &drops}, 40, 0);
    assert(r.accepted && r.evicted == 0 && drops == 0);
    // Third item hits item cap (2) -> evicts id=1.
    r = q.Enqueue(TrackedPayload{3, &drops}, 40, 0);
    assert(r.accepted && r.evicted == 1 && drops == 1);
    assert(q.Stats().pending_count == 2 && q.Stats().pending_bytes == 80);
    // Byte cap: adding 70 bytes with 80 present (cap 100) evicts both id=2 and id=3.
    r = q.Enqueue(TrackedPayload{4, &drops}, 70, 0);
    assert(r.accepted && r.evicted == 2 && drops == 3);
    assert(q.Stats().pending_count == 1 && q.Stats().pending_bytes == 70);
    // Single item larger than byte cap is rejected without evicting existing entries.
    r = q.Enqueue(TrackedPayload{5, &drops}, 101, 0);
    assert(!r.accepted && r.evicted == 0 && drops == 4);
    assert(q.Stats().pending_count == 1 && q.Stats().rejected_oversize == 1);

    // Drain, re-enqueue on NotPermitted, succeed on retry, permanent drop.
    auto batch = q.Drain();
    assert(batch.size() == 1 && batch[0].payload.id == 4 && batch[0].attempts == 0);
    assert(!q.HasPending() && q.Stats().pending_bytes == 0);

    // Simulate NotPermitted re-enqueue after attempt 1.
    const std::uint32_t next_attempt = batch[0].attempts + 1u;
    assert(ClassifyUploadOutcome(false, true, next_attempt) == RetryDecision::Retry);
    r = q.Enqueue(std::move(batch[0].payload), batch[0].bytes, next_attempt, true);
    assert(r.accepted && q.HasPending());
    assert(q.Stats().re_enqueued_total == 1);

    auto retry_batch = q.Drain();
    assert(retry_batch.size() == 1 && retry_batch[0].attempts == 1);
    q.NoteRetrySucceeded();
    retry_batch.clear();
    assert(drops == 5); // id=4 released after retry completed

    // Permanent failure accounting.
    q.NoteRetryPermanentFailure();
    const auto st = q.Stats();
    assert(st.pending_count == 0 && st.evicted_cap == 3 && st.rejected_oversize == 1 &&
           st.drained_total == 2 && st.retried_succeeded == 1 && st.retried_failed_perm == 1);

    // Zero max_items rejects cleanly.
    PendingRetryQueue<TrackedPayload> disabled(0, 100);
    r = disabled.Enqueue(TrackedPayload{6, &drops}, 10, 0);
    assert(!r.accepted && drops == 6 && disabled.Stats().rejected_oversize == 1);
}

static void TestNonImmutableReleaseAndGenMismatch() {
    Registry reg(64);
    const std::uint8_t kRtv = BindSrv | BindRtv;
    const std::uint8_t kDsv = BindSrv | BindDsv;
    const std::uint8_t kUav = BindSrv | BindUav;

    assert(reg.Register(0x1001, 0x1000000, 0x10000, 3, 0, 0, kRtv));
    assert(reg.Register(0x1002, 0x1020000, 0x20000, 3, 0, 0, kDsv));
    assert(reg.Register(0x1003, 0x1050000, 0x8000, 3, 0, 0, kUav));
    const auto g_rtv1 = reg.LookupCovering(0x1000000, 0x10000).gen;
    const auto g_dsv = reg.LookupCovering(0x1020000, 0x20000).gen;
    const auto g_uav = reg.LookupCovering(0x1050000, 0x8000).gen;
    assert(g_rtv1 != 0 && g_dsv != 0 && g_uav != 0);
    assert(!reg.LookupCovering(0x1000000, 0x10000).immutable);
    assert(!reg.LookupCovering(0x1020000, 0x20000).immutable);
    assert(!reg.LookupCovering(0x1050000, 0x8000).immutable);
    assert(reg.PendingCount() == 0);

    // Unregistering non-immutable targets enqueues releases with immutable=false and exact gen.
    assert(reg.Unregister(0x1001, true));
    assert(reg.Unregister(0x1002, true));
    assert(reg.Unregister(0x1003, true));
    assert(reg.PendingCount() == 3);
    assert(reg.HasPendingReleases());

    // Immediate reuse at the exact same RTV address gets a strictly newer generation.
    assert(reg.Register(0x2001, 0x1000000, 0x10000, 3, 0, 0, kRtv));
    const auto cur_rtv = reg.LookupCovering(0x1000000, 0x10000);
    assert(cur_rtv.found && !cur_rtv.immutable && cur_rtv.gen > g_rtv1);

    std::vector<PendingRelease> drained;
    assert(reg.DrainPendingReleases(drained, 16) == 3);
    assert(drained.size() == 3);
    assert(!drained[0].immutable && drained[0].gpu_addr == 0x1000000 && drained[0].gen == g_rtv1);
    assert(!drained[1].immutable && drained[1].gpu_addr == 0x1020000 && drained[1].gen == g_dsv);
    assert(!drained[2].immutable && drained[2].gpu_addr == 0x1050000 && drained[2].gen == g_uav);
    // Drained release gen must not match the newly registered target reusing the same address.
    assert(drained[0].gen != cur_rtv.gen);
    assert(reg.PendingCount() == 0);
    assert(!reg.HasPendingReleases());
}

static void TestAreaUnloadBacklogAndPendingCount() {
    Registry reg(4096);
    const std::uint64_t sent_base = DefaultSentinelBase;
    constexpr std::size_t kSentinels = 600;
    constexpr std::size_t kNonImm = 300;
    constexpr std::size_t kImm = 200;

    for (std::size_t i = 0; i < kSentinels; ++i) {
        const std::uint64_t dev = 0x300000ull + i * 16u;
        const std::uint64_t addr = sent_base + i * 4096u;
        assert(reg.Register(dev, addr, 4096u, 3, 0, 0, BindSrv));
        assert(reg.Unregister(dev, true));
    }
    for (std::size_t i = 0; i < kNonImm; ++i) {
        const std::uint64_t dev = 0x400000ull + i * 16u;
        const std::uint64_t addr = 0x20000000ull + i * 0x10000u;
        assert(reg.Register(dev, addr, 0x10000u, 3, 0, 0, BindSrv | BindRtv));
        assert(reg.Unregister(dev, true));
    }
    for (std::size_t i = 0; i < kImm; ++i) {
        const std::uint64_t dev = 0x500000ull + i * 16u;
        const std::uint64_t addr = 0x40000000ull + i * 0x4000u;
        assert(reg.Register(dev, addr, 0x4000u, 3, 0, 0, BindSrv));
        assert(reg.Unregister(dev, true));
    }

    const std::size_t total_expected = kSentinels + kNonImm + kImm;
    assert(reg.PendingCount() == total_expected);
    assert(reg.Stats().pending_count == total_expected);
    assert(reg.Stats().pending_dropped == 0);

    // Simulate adaptive burst draining (512 when PendingCount > 64, else 64).
    std::vector<PendingRelease> all;
    std::size_t ticks = 0;
    while (reg.HasPendingReleases()) {
        const std::size_t limit = reg.PendingCount() > 64 ? 512 : 64;
        const std::size_t got = reg.DrainPendingReleases(all, limit);
        assert(got > 0 && got <= limit);
        ++ticks;
    }
    assert(ticks == 3); // 1100 -> 588 -> 76 -> 0 (512 + 512 + 76)
    assert(all.size() == total_expected);
    assert(reg.PendingCount() == 0);
    assert(reg.Stats().pending_count == 0);

    // Verify sentinels drained first and all non-immutable releases arrived intact.
    std::size_t seen_sent = 0, seen_non_imm = 0, seen_imm = 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (IsSentinelAddr(all[i].gpu_addr)) {
            assert(i < kSentinels);
            ++seen_sent;
        } else if (!all[i].immutable) {
            ++seen_non_imm;
        } else {
            ++seen_imm;
        }
    }
    assert(seen_sent == kSentinels && seen_non_imm == kNonImm && seen_imm == kImm);
}

int main() {
    TestZeroAndWrapGuards();
    TestClassifyAndLookup();
    TestReuseGenerationAndDrainCap();
    TestConcurrency();
    TestSentinelArena();
    TestDetileThin1DMip();
    TestSentinelPendingNeverDrops();
    TestNeedsFormatViewsForNative();
    TestPendingRetryQueue();
    TestNonImmutableReleaseAndGenMismatch();
    TestAreaUnloadBacklogAndPendingCount();
    return 0;
}
