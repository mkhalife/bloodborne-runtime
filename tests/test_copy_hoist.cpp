// SPDX-License-Identifier: GPL-2.0-or-later
// Tests FlatIntervalSet, PerBufferIntervalSets, and AppendCoalescedCopies in vk_copy_hoist.h.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <map>
#include <random>
#include <vector>

#include "video_core/renderer_vulkan/vk_copy_hoist.h"

namespace {

using Vulkan::AnyCopyRegionOverlaps;
using Vulkan::AppendCoalescedCopies;
using Vulkan::AppendCoalescedCopiesConverted;
using Vulkan::ComputeCopyRegionBounds;
using Vulkan::CopyRegionBounds;
using Vulkan::FlatIntervalSet;
using Vulkan::PerBufferIntervalSets;

struct BackendLikeRegion {
    u64 src_offset;
    u64 dst_offset;
    u64 size;
};

struct RefIntervalSet {
    std::map<u64, u64> map;

    [[nodiscard]] bool Overlaps(u64 start, u64 end) const {
        if (start >= end) {
            return false;
        }
        auto it = map.upper_bound(start);
        if (it != map.begin() && std::prev(it)->second > start) {
            return true;
        }
        return it != map.end() && it->first < end;
    }

    void Insert(u64 start, u64 end) {
        if (start >= end) {
            return;
        }
        auto it = map.upper_bound(start);
        if (it != map.begin() && std::prev(it)->second >= start) {
            --it;
            start = it->first;
            end = std::max(end, it->second);
            it = map.erase(it);
        }
        while (it != map.end() && it->first <= end) {
            end = std::max(end, it->second);
            it = map.erase(it);
        }
        map.emplace(start, end);
    }
};

struct TestRegion {
    u64 srcOffset;
    u64 dstOffset;
    u64 size;
};

struct TestCopyEntry {
    u64 src;
    u64 dst;
    std::vector<TestRegion> regions;
};

void TestFlatIntervalDifferential() {
    std::mt19937_64 rng(0xc0ffee42ULL);
    std::uniform_int_distribution<u64> pos_dist(0, 200);
    std::uniform_int_distribution<u64> len_dist(0, 20);

    for (int round = 0; round < 500; ++round) {
        FlatIntervalSet flat;
        RefIntervalSet ref;
        u64 cursor = 0;
        for (int op = 0; op < 60; ++op) {
            u64 s = 0, e = 0;
            if ((rng() % 5) == 0 && cursor < 200) {
                s = cursor;
                e = cursor + 1 + (rng() % 8);
                cursor = e + (rng() % 2);
            } else {
                s = pos_dist(rng);
                e = s + len_dist(rng);
            }
            assert(flat.Overlaps(s, e) == ref.Overlaps(s, e));
            flat.Insert(s, e);
            ref.Insert(s, e);
            // Verify invariants: sorted, non-empty, strictly disjoint (gap >= 1).
            for (size_t i = 0; i < flat.intervals.size(); ++i) {
                assert(flat.intervals[i].first < flat.intervals[i].second);
                if (i > 0) {
                    assert(flat.intervals[i - 1].second < flat.intervals[i].first);
                }
            }
            assert(flat.intervals.size() == ref.map.size());
            size_t idx = 0;
            for (const auto& [rs, re] : ref.map) {
                assert(flat.intervals[idx].first == rs && flat.intervals[idx].second == re);
                ++idx;
            }
            for (int q = 0; q < 5; ++q) {
                const u64 qs = pos_dist(rng);
                const u64 qe = qs + len_dist(rng);
                assert(flat.Overlaps(qs, qe) == ref.Overlaps(qs, qe));
            }
        }
    }

    // 64-bit upper boundary and empty/inverted ranges.
    FlatIntervalSet edge;
    edge.Insert(10, 10);
    edge.Insert(20, 15);
    assert(edge.intervals.empty());
    edge.Insert(UINT64_MAX - 8, UINT64_MAX - 4);
    edge.Insert(UINT64_MAX - 4, UINT64_MAX);
    assert(edge.intervals.size() == 1);
    assert(edge.intervals[0].first == UINT64_MAX - 8);
    assert(edge.intervals[0].second == UINT64_MAX);
    assert(edge.Overlaps(UINT64_MAX - 1, UINT64_MAX));
    assert(!edge.Overlaps(UINT64_MAX, UINT64_MAX));
}

void TestPerBufferDistinctHandles() {
    PerBufferIntervalSets<u64> sets;
    // Two distinct handles sharing low bits must keep separate interval sets.
    const u64 h1 = 0x100000100ULL;
    const u64 h2 = 0x200000100ULL;
    sets.Insert(h1, 0, 64);
    assert(sets.Overlaps(h1, 32, 48));
    assert(!sets.Overlaps(h2, 32, 48));
    sets.Insert(h2, 16, 32);
    assert(sets.Overlaps(h2, 24, 40));
    assert(!sets.Overlaps(h1, 64, 80));

    // Empty/inverted insert must not allocate an entry.
    PerBufferIntervalSets<u64> empty_sets;
    empty_sets.Insert(h1, 32, 32);
    empty_sets.Insert(h1, 64, 32);
    assert(empty_sets.entries.empty());
}

void TestAppendCoalescedCopies() {
    // 1. Different buffers: contiguous regions coalesce and reuse trailing entry.
    {
        std::vector<TestCopyEntry> batch;
        const TestRegion r1[] = {{0, 100, 16}, {16, 116, 32}, {64, 200, 8}};
        const TestRegion r2[] = {{72, 208, 24}, {0, 0, 0}};
        AppendCoalescedCopies(batch, u64{1}, u64{2}, std::span<const TestRegion>{r1});
        AppendCoalescedCopies(batch, u64{1}, u64{2}, std::span<const TestRegion>{r2});
        assert(batch.size() == 1);
        assert(batch[0].regions.size() == 2);
        assert(batch[0].regions[0].srcOffset == 0 && batch[0].regions[0].dstOffset == 100 &&
               batch[0].regions[0].size == 48);
        assert(batch[0].regions[1].srcOffset == 64 && batch[0].regions[1].dstOffset == 200 &&
               batch[0].regions[1].size == 32);

        // Different dst starts a new CopyEntry.
        const TestRegion r3[] = {{0, 0, 16}};
        AppendCoalescedCopies(batch, u64{1}, u64{3}, std::span<const TestRegion>{r3});
        assert(batch.size() == 2);
        // Non-trailing pair reuse: (A,B), (A,C), (A,B) stays 3 entries.
        AppendCoalescedCopies(batch, u64{1}, u64{2}, std::span<const TestRegion>{r3});
        assert(batch.size() == 3);
    }

    // 2. Same buffer: non-overlapping (both directions & touching half-open boundary) coalesces,
    //    overlapping stays separate.
    {
        std::vector<TestCopyEntry> batch;
        const TestRegion disjoint[] = {{0, 64, 16}, {16, 80, 16}};
        AppendCoalescedCopies(batch, u64{7}, u64{7}, std::span<const TestRegion>{disjoint});
        assert(batch.size() == 1 && batch[0].regions.size() == 1);
        assert(batch[0].regions[0].size == 32);

        std::vector<TestCopyEntry> batch_rev;
        const TestRegion disjoint_rev[] = {{64, 0, 16}, {80, 16, 16}};
        AppendCoalescedCopies(batch_rev, u64{7}, u64{7}, std::span<const TestRegion>{disjoint_rev});
        assert(batch_rev.size() == 1 && batch_rev[0].regions.size() == 1);
        assert(batch_rev[0].regions[0].size == 32);

        std::vector<TestCopyEntry> batch_touch;
        const TestRegion touching[] = {{0, 32, 16}, {16, 48, 16}};
        AppendCoalescedCopies(batch_touch, u64{7}, u64{7}, std::span<const TestRegion>{touching});
        assert(batch_touch.size() == 1 && batch_touch[0].regions.size() == 1);
        assert(batch_touch[0].regions[0].size == 32);

        std::vector<TestCopyEntry> batch_ov;
        const TestRegion overlap[] = {{0, 16, 16}, {16, 32, 16}};
        AppendCoalescedCopies(batch_ov, u64{7}, u64{7}, std::span<const TestRegion>{overlap});
        assert(batch_ov.size() == 1 && batch_ov[0].regions.size() == 2);

        // Distinct handles that alias (allow_coalesce = false) must never merge or share an entry.
        std::vector<TestCopyEntry> batch_alias;
        AppendCoalescedCopies(batch_alias, u64{1}, u64{2},
                              std::span<const TestRegion>{disjoint}, false);
        assert(batch_alias.size() == 1 && batch_alias[0].regions.size() == 2);
        const TestRegion next_alias[] = {{32, 96, 16}};
        AppendCoalescedCopies(batch_alias, u64{1}, u64{2},
                              std::span<const TestRegion>{next_alias}, false);
        assert(batch_alias.size() == 2 && batch_alias[1].regions.size() == 1);
    }

    // 2b. Grouping caps prevent merging past compute-copy limits.
    {
        std::vector<TestCopyEntry> batch_cap;
        const TestRegion a[] = {{0, 0, 40}};
        const TestRegion b[] = {{64, 64, 40}};
        AppendCoalescedCopies(batch_cap, u64{1}, u64{2}, std::span<const TestRegion>{a}, true, 4,
                              64);
        AppendCoalescedCopies(batch_cap, u64{1}, u64{2}, std::span<const TestRegion>{b}, true, 4,
                              64);
        assert(batch_cap.size() == 2);

        std::vector<TestCopyEntry> batch_rcap;
        const TestRegion r2[] = {{0, 0, 4}, {8, 8, 4}};
        AppendCoalescedCopies(batch_rcap, u64{1}, u64{2}, std::span<const TestRegion>{r2}, true, 3,
                              64);
        AppendCoalescedCopies(batch_rcap, u64{1}, u64{2}, std::span<const TestRegion>{r2}, true, 3,
                              64);
        assert(batch_rcap.size() == 2);
    }

    // 3. Zero-size-only input leaves batch empty.
    {
        std::vector<TestCopyEntry> batch;
        const TestRegion zeros[] = {{0, 0, 0}, {16, 32, 0}};
        AppendCoalescedCopies(batch, u64{1}, u64{2}, std::span<const TestRegion>{zeros});
        assert(batch.empty());
    }

    // 4. Overflow guard keeps regions separate instead of wrapping u64.
    {
        std::vector<TestCopyEntry> batch;
        const TestRegion near_max[] = {{0, 0, UINT64_MAX}, {UINT64_MAX, UINT64_MAX, 1}};
        AppendCoalescedCopies(batch, u64{1}, u64{2}, std::span<const TestRegion>{near_max});
        assert(batch.size() == 1 && batch[0].regions.size() == 2);
    }
}

void TestCoarseBoundingBoxFastPath() {
    // 1. Edge cases: empty, zero-size-only, UINT64_MAX overflow, exact UINT64_MAX end.
    {
        const std::vector<BackendLikeRegion> empty;
        const CopyRegionBounds eb = ComputeCopyRegionBounds(std::span<const BackendLikeRegion>{empty});
        assert(!eb.overflow && eb.nonzero_count == 0);
        size_t calls = 0;
        assert(!AnyCopyRegionOverlaps(
            std::span<const BackendLikeRegion>{empty}, eb,
            [&](u64, u64) { ++calls; return true; },
            [&](u64, u64) { ++calls; return true; }));
        assert(calls == 0);

        const BackendLikeRegion zeros[] = {{10, 20, 0}, {UINT64_MAX, UINT64_MAX, 0}};
        const CopyRegionBounds zb = ComputeCopyRegionBounds(std::span<const BackendLikeRegion>{zeros});
        assert(!zb.overflow && zb.nonzero_count == 0);

        const BackendLikeRegion ov_src[] = {{UINT64_MAX - 3, 0, 4}};
        assert(ComputeCopyRegionBounds(std::span<const BackendLikeRegion>{ov_src}).overflow);

        const BackendLikeRegion ov_dst[] = {{0, UINT64_MAX, 1}};
        assert(ComputeCopyRegionBounds(std::span<const BackendLikeRegion>{ov_dst}).overflow);

        const BackendLikeRegion exact_max[] = {{0, UINT64_MAX - 8, 8}, {UINT64_MAX - 4, 16, 4}};
        const CopyRegionBounds mb =
            ComputeCopyRegionBounds(std::span<const BackendLikeRegion>{exact_max});
        assert(!mb.overflow && mb.nonzero_count == 2);
        assert(mb.src_min == 0 && mb.src_max == UINT64_MAX);
        assert(mb.dst_min == 16 && mb.dst_max == UINT64_MAX);
    }

    // 2. Differential fuzz against per-region overlap checks + verify bbox call reduction.
    std::mt19937_64 rng(0x5eed1234ULL);
    std::uniform_int_distribution<u64> off_dist(0, 4096);
    std::uniform_int_distribution<u64> len_dist(0, 128);
    std::uniform_int_distribution<size_t> n_dist(1, 32);

    size_t total_clean_batches = 0;
    size_t total_clean_calls = 0;
    for (int round = 0; round < 500; ++round) {
        FlatIntervalSet src_accessed, dst_accessed;
        const size_t n_acc = 1 + (rng() % 6);
        for (size_t i = 0; i < n_acc; ++i) {
            const u64 s = off_dist(rng);
            const u64 l = 1 + (rng() % 64);
            src_accessed.Insert(s, s + l);
            const u64 d = off_dist(rng);
            const u64 dl = 1 + (rng() % 64);
            dst_accessed.Insert(d, d + dl);
        }

        const size_t count = n_dist(rng);
        std::vector<BackendLikeRegion> regions;
        regions.reserve(count);
        const u64 base_src = off_dist(rng);
        const u64 base_dst = off_dist(rng);
        for (size_t i = 0; i < count; ++i) {
            const u64 so = base_src + (rng() % 256);
            const u64 dso = base_dst + (rng() % 256);
            const u64 sz = (rng() % 8 == 0) ? 0 : (1 + (rng() % 32));
            regions.push_back({so, dso, sz});
        }

        const CopyRegionBounds bounds =
            ComputeCopyRegionBounds(std::span<const BackendLikeRegion>{regions});
        assert(!bounds.overflow);

        bool ref_hit = false;
        for (const auto& r : regions) {
            if (r.size == 0) continue;
            if (src_accessed.Overlaps(r.src_offset, r.src_offset + r.size) ||
                dst_accessed.Overlaps(r.dst_offset, r.dst_offset + r.size)) {
                ref_hit = true;
                break;
            }
        }

        size_t pred_calls = 0;
        const bool fast_hit = AnyCopyRegionOverlaps(
            std::span<const BackendLikeRegion>{regions}, bounds,
            [&](u64 off, u64 sz) {
                ++pred_calls;
                return src_accessed.Overlaps(off, off + sz);
            },
            [&](u64 off, u64 sz) {
                ++pred_calls;
                return dst_accessed.Overlaps(off, off + sz);
            });
        assert(fast_hit == ref_hit);

        // Single non-zero region must never invoke each predicate more than once.
        if (bounds.nonzero_count == 1) {
            assert(pred_calls == 2);
        }
        // Clean bounding box must do exactly 2 checks (src bbox + dst bbox).
        if (!src_accessed.Overlaps(bounds.src_min, bounds.src_max) &&
            !dst_accessed.Overlaps(bounds.dst_min, bounds.dst_max) &&
            bounds.nonzero_count > 0) {
            ++total_clean_batches;
            total_clean_calls += pred_calls;
            assert(pred_calls == 2);
        }
    }
    assert(total_clean_batches > 50);
    assert(total_clean_calls == total_clean_batches * 2);
}

void TestInlineConversionAndReuse() {
    const auto to_test_region = [](const BackendLikeRegion& r) {
        return TestRegion{r.src_offset, r.dst_offset, r.size};
    };

    // Match AppendCoalescedCopiesConverted + tracked trailing_bytes against reference
    // pre-converted AppendCoalescedCopies across random sequences with zero-size & caps.
    std::mt19937_64 rng(0xbeefcaf3ULL);
    std::uniform_int_distribution<u64> off_dist(0, 128);
    std::uniform_int_distribution<u64> sz_dist(0, 48);
    for (int round = 0; round < 200; ++round) {
        std::vector<TestCopyEntry> ref_batch, opt_batch;
        u64 trailing_bytes = 0;
        const size_t region_cap = (round % 3 == 0) ? 0 : 4;
        const u64 byte_cap = (round % 2 == 0) ? 0 : 96;
        for (int call = 0; call < 25; ++call) {
            const u64 src = 1 + (rng() % 2);
            const u64 dst = 1 + (rng() % 3);
            const bool allow_coalesce = (rng() % 5) != 0;
            const size_t n = 1 + (rng() % 8);
            std::vector<BackendLikeRegion> in;
            std::vector<TestRegion> pre;
            in.reserve(n);
            pre.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const u64 so = (i > 0 && rng() % 2 == 0)
                                   ? in.back().src_offset + in.back().size
                                   : off_dist(rng);
                const u64 dso = (i > 0 && rng() % 2 == 0)
                                    ? in.back().dst_offset + in.back().size
                                    : off_dist(rng);
                const u64 sz = (rng() % 6 == 0) ? 0 : sz_dist(rng);
                in.push_back({so, dso, sz});
                pre.push_back({so, dso, sz});
            }
            AppendCoalescedCopies(ref_batch, src, dst, std::span<const TestRegion>{pre},
                                  allow_coalesce, region_cap, byte_cap);
            AppendCoalescedCopiesConverted(opt_batch, src, dst,
                                           std::span<const BackendLikeRegion>{in}, to_test_region,
                                           allow_coalesce, region_cap, byte_cap, &trailing_bytes);
            assert(opt_batch.size() == ref_batch.size());
            for (size_t e = 0; e < ref_batch.size(); ++e) {
                assert(opt_batch[e].src == ref_batch[e].src);
                assert(opt_batch[e].dst == ref_batch[e].dst);
                assert(opt_batch[e].regions.size() == ref_batch[e].regions.size());
                for (size_t k = 0; k < ref_batch[e].regions.size(); ++k) {
                    assert(opt_batch[e].regions[k].srcOffset == ref_batch[e].regions[k].srcOffset);
                    assert(opt_batch[e].regions[k].dstOffset == ref_batch[e].regions[k].dstOffset);
                    assert(opt_batch[e].regions[k].size == ref_batch[e].regions[k].size);
                }
            }
        }
    }

    // Zero-size-only append on a different (src, dst) must preserve trailing_bytes of previous entry.
    {
        std::vector<TestCopyEntry> batch;
        u64 trailing_bytes = 0;
        const BackendLikeRegion a[] = {{0, 0, 40}};
        const BackendLikeRegion z[] = {{0, 0, 0}};
        const BackendLikeRegion b[] = {{64, 64, 40}};
        AppendCoalescedCopiesConverted(batch, u64{1}, u64{2},
                                       std::span<const BackendLikeRegion>{a}, to_test_region, true,
                                       8, 64, &trailing_bytes);
        assert(batch.size() == 1 && trailing_bytes == 40);
        AppendCoalescedCopiesConverted(batch, u64{3}, u64{4},
                                       std::span<const BackendLikeRegion>{z}, to_test_region, true,
                                       8, 64, &trailing_bytes);
        assert(batch.size() == 1 && trailing_bytes == 40);
        AppendCoalescedCopiesConverted(batch, u64{1}, u64{2},
                                       std::span<const BackendLikeRegion>{b}, to_test_region, true,
                                       8, 64, &trailing_bytes);
        assert(batch.size() == 2 && trailing_bytes == 40);
    }

    // PerBufferIntervalSets::Clear preserves entry slots while clearing intervals.
    {
        PerBufferIntervalSets<u64> sets;
        sets.Insert(1, 0, 64);
        sets.Insert(2, 16, 48);
        assert(sets.Overlaps(1, 32, 40));
        assert(sets.Overlaps(2, 20, 24));
        const size_t cap_before = sets.entries[0].ranges.intervals.capacity();
        sets.Clear();
        assert(!sets.Overlaps(1, 0, 64));
        assert(!sets.Overlaps(2, 0, 64));
        assert(sets.entries[0].ranges.intervals.capacity() == cap_before);
        assert(sets.FindSet(99) == nullptr);
        auto& r = sets.GetOrCreate(1);
        r.Insert(10, 20);
        assert(sets.Overlaps(1, 15, 25));
    }
}

} // namespace

int main() {
    TestFlatIntervalDifferential();
    TestPerBufferDistinctHandles();
    TestAppendCoalescedCopies();
    TestCoarseBoundingBoxFastPath();
    TestInlineConversionAndReuse();
    std::printf("PASS: copy hoist flat intervals and coalescing\n");
    return 0;
}
