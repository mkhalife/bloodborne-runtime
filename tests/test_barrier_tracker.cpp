// SPDX-License-Identifier: GPL-2.0-or-later
// Randomized test of Vulkan::BarrierTracker (InsertRange, FindRange, Clear, Empty) against a
// simple vector reference implementation, covering single-resource tail appends, hash-bucket
// collisions, multi-range merges, 64-bit boundary values, and Read/Write independence.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "video_core/renderer_vulkan/vk_barrier_tracker.h"

namespace {

using Vulkan::Access;
using Vulkan::AddressRange;
using Vulkan::BarrierTracker;

u32 BucketOf(u64 resource) {
    u64 hash = resource * 93887ULL;
    hash ^= (hash >> 16);
    return static_cast<u32>(hash % 32U);
}

struct ReferenceTracker {
    std::vector<AddressRange> reads;
    std::vector<AddressRange> writes;

    std::vector<AddressRange>& List(Access access) {
        return access == Access::Write ? writes : reads;
    }

    const std::vector<AddressRange>& List(Access access) const {
        return access == Access::Write ? writes : reads;
    }

    void InsertRange(const AddressRange& range, Access access) {
        List(access).push_back(range);
    }

    bool FindRange(const AddressRange& range, Access access) const {
        for (const auto& r : List(access)) {
            if (r.Overlaps(range)) {
                return true;
            }
        }
        return false;
    }

    void Clear() {
        reads.clear();
        writes.clear();
    }

    bool Empty() const {
        return reads.empty() && writes.empty();
    }
};

std::vector<u64> MakeCollidingResources(u32 bucket, size_t count) {
    std::vector<u64> out;
    out.reserve(count);
    for (u64 r = 1; out.size() < count; ++r) {
        if (BucketOf(r) == bucket) {
            out.push_back(r);
        }
    }
    return out;
}

int CheckOp(BarrierTracker& tracker, ReferenceTracker& ref, const AddressRange& range,
            Access access, const char* phase) {
    if (tracker.FindRange(range, access) != ref.FindRange(range, access)) {
        std::fprintf(stderr,
                     "FAIL [%s]: FindRange(res=%llu, [%#llx, %#llx], %s) got %d expected %d\n",
                     phase, static_cast<unsigned long long>(range.resource),
                     static_cast<unsigned long long>(range.range_start),
                     static_cast<unsigned long long>(range.range_end),
                     access == Access::Write ? "Write" : "Read",
                     int(tracker.FindRange(range, access)), int(ref.FindRange(range, access)));
        return 1;
    }
    return 0;
}

int failures = 0;

void RunDeterministicEdgeCases() {
    BarrierTracker tracker;
    ReferenceTracker ref;
    assert(tracker.Empty());

    const auto collide = MakeCollidingResources(7, 4);
    const u64 r0 = collide[0];
    const u64 r1 = collide[1];

    // Exact 64-bit bounds and adjacency around 0 and ~0ULL.
    const AddressRange edges[] = {
        {r0, 0, 0},
        {r0, 1, 1},
        {r0, 3, 5},
        {r0, ~u64{0} - 2, ~u64{0} - 2},
        {r0, ~u64{0}, ~u64{0}},
        {r0, ~u64{0} - 1, ~u64{0} - 1}, // bridges [max-2] and [max]
        {r1, 0, ~u64{0}},
    };
    for (const auto& e : edges) {
        tracker.InsertRange(e, Access::Read);
        ref.InsertRange(e, Access::Read);
        assert(!tracker.Empty());
    }
    const AddressRange probes[] = {
        {r0, 0, 0},
        {r0, 1, 1},
        {r0, 2, 2},
        {r0, 3, 5},
        {r0, 6, 6},
        {r0, ~u64{0} - 3, ~u64{0} - 3},
        {r0, ~u64{0} - 2, ~u64{0}},
        {r0, ~u64{0}, ~u64{0}},
        {r1, 42, 99},
        {r1, 0, ~u64{0}},
        {collide[2], 0, ~u64{0}},
    };
    for (const auto& p : probes) {
        failures += CheckOp(tracker, ref, p, Access::Read, "edge-read");
        failures += CheckOp(tracker, ref, p, Access::Write, "edge-write-empty");
    }

    // Multi-range merge across 5 disjoint ranges.
    tracker.Clear();
    ref.Clear();
    assert(tracker.Empty());
    for (u64 i = 0; i < 5; ++i) {
        const AddressRange r{r0, 100 + i * 20, 109 + i * 20};
        tracker.InsertRange(r, Access::Write);
        ref.InsertRange(r, Access::Write);
    }
    const AddressRange bridge{r0, 105, 185};
    tracker.InsertRange(bridge, Access::Write);
    ref.InsertRange(bridge, Access::Write);
    for (u64 x = 95; x <= 195; ++x) {
        failures += CheckOp(tracker, ref, {r0, x, x}, Access::Write, "merge");
        failures += CheckOp(tracker, ref, {r0, x, x}, Access::Read, "merge-read-iso");
    }

    // Adjacent tail appends exercising the O(1) tail fast path.
    tracker.Clear();
    ref.Clear();
    for (u64 i = 0; i < 64; ++i) {
        const AddressRange r{r0, i * 16, i * 16 + 15};
        tracker.InsertRange(r, Access::Read);
        ref.InsertRange(r, Access::Read);
    }
    failures += CheckOp(tracker, ref, {r0, 0, 64 * 16 - 1}, Access::Read, "tail-span");
    failures += CheckOp(tracker, ref, {r0, 64 * 16, 64 * 16}, Access::Read, "tail-after");
}

void RunRandomizedSuite(const char* name, std::mt19937_64& rng,
                        const std::vector<u64>& resources, u64 max_addr, int rounds, int ops) {
    BarrierTracker tracker;
    ReferenceTracker ref;
    std::uniform_int_distribution<size_t> res_dist(0, resources.size() - 1);
    std::uniform_int_distribution<u64> addr_dist(0, max_addr);
    std::uniform_int_distribution<int> mode_dist(0, 9);

    for (int round = 0; round < rounds; ++round) {
        tracker.Clear();
        ref.Clear();
        if (tracker.Empty() != ref.Empty()) {
            std::fprintf(stderr, "FAIL [%s]: Empty() mismatch after Clear\n", name);
            ++failures;
        }
        u64 seq_cursor = 0;
        const u64 seq_res = resources[0];
        for (int op = 0; op < ops; ++op) {
            const Access access = (rng() & 1) ? Access::Write : Access::Read;
            AddressRange range{};
            if (mode_dist(rng) < 3 && seq_cursor <= max_addr) {
                // Sequential/adjacent/overlapping tail append pattern.
                const u64 start = seq_cursor > 0 && (rng() & 1) ? seq_cursor - 1 : seq_cursor;
                const u64 len = rng() % 8;
                const u64 end = len > max_addr - start ? max_addr : start + len;
                range = {seq_res, start, end};
                seq_cursor = end < max_addr ? end + 1 : max_addr;
            } else {
                const u64 a = addr_dist(rng);
                const u64 span = rng() % 24;
                const u64 b = span > max_addr - a ? max_addr : a + span;
                range = {resources[res_dist(rng)], a, b};
            }
            tracker.InsertRange(range, access);
            ref.InsertRange(range, access);
            if (tracker.Empty() != ref.Empty()) {
                std::fprintf(stderr, "FAIL [%s]: Empty() mismatch after Insert\n", name);
                ++failures;
            }
            for (int q = 0; q < 4; ++q) {
                const u64 qa = addr_dist(rng);
                const u64 qspan = rng() % 20;
                const u64 qb = qspan > max_addr - qa ? max_addr : qa + qspan;
                const Access qa_type = (rng() & 1) ? Access::Write : Access::Read;
                failures += CheckOp(tracker, ref, {resources[res_dist(rng)], qa, qb}, qa_type, name);
            }
            // Also probe exact inserted range on both Read and Write.
            failures += CheckOp(tracker, ref, range, Access::Read, name);
            failures += CheckOp(tracker, ref, range, Access::Write, name);
            if (failures > 20) {
                return;
            }
        }
    }
}

void RunHighBoundaryRandom(std::mt19937_64& rng) {
    const auto resources = MakeCollidingResources(3, 3);
    const u64 high_base = ~u64{0} - 128;
    BarrierTracker tracker;
    ReferenceTracker ref;
    std::uniform_int_distribution<size_t> res_dist(0, resources.size() - 1);
    std::uniform_int_distribution<u64> off_dist(0, 128);
    for (int round = 0; round < 500; ++round) {
        tracker.Clear();
        ref.Clear();
        for (int op = 0; op < 40; ++op) {
            const Access access = (rng() & 1) ? Access::Write : Access::Read;
            const u64 a = high_base + off_dist(rng);
            const u64 span = rng() % 16;
            const u64 b = span > ~u64{0} - a ? ~u64{0} : a + span;
            const AddressRange range{resources[res_dist(rng)], a, b};
            tracker.InsertRange(range, access);
            ref.InsertRange(range, access);
            for (int q = 0; q < 4; ++q) {
                const u64 qa = high_base + off_dist(rng);
                const u64 qspan = rng() % 16;
                const u64 qb = qspan > ~u64{0} - qa ? ~u64{0} : qa + qspan;
                const Access qt = (rng() & 1) ? Access::Write : Access::Read;
                failures += CheckOp(tracker, ref, {resources[res_dist(rng)], qa, qb}, qt, "high-bounds");
            }
            if (failures > 20) {
                return;
            }
        }
    }
}

} // namespace

int main() {
    RunDeterministicEdgeCases();
    std::mt19937_64 rng(0x5b0a7e1dULL);
    RunRandomizedSuite("single-resource", rng, {42}, 128, 1000, 50);
    RunRandomizedSuite("colliding-bucket", rng, MakeCollidingResources(11, 5), 160, 1000, 50);
    RunRandomizedSuite("mixed-resources", rng, {1, 2, 3, 10, 33, 64, 100, 257}, 255, 800, 50);
    RunHighBoundaryRandom(rng);

    // High resource count (> InitialSlots=1024) to exercise Rehash() and heavy overflow (> InlineCap=4).
    {
        BarrierTracker tracker;
        ReferenceTracker ref;
        for (u64 r = 1; r <= 1600; ++r) {
            const AddressRange range{r * 0x1000ULL, 0x10, 0x3f};
            const Access a = (r & 1) ? Access::Write : Access::Read;
            tracker.InsertRange(range, a);
            ref.InsertRange(range, a);
        }
        // Force overflow with 20 disjoint ranges on resource 4096, then bridge half of them.
        for (u64 i = 0; i < 20; ++i) {
            const AddressRange range{4096, i * 100, i * 100 + 49};
            tracker.InsertRange(range, Access::Read);
            ref.InsertRange(range, Access::Read);
        }
        tracker.InsertRange({4096, 220, 1180}, Access::Read);
        ref.InsertRange({4096, 220, 1180}, Access::Read);
        for (u64 r = 1; r <= 1600; r += 7) {
            failures += CheckOp(tracker, ref, {r * 0x1000ULL, 0x20, 0x50}, Access::Read, "rehash");
            failures += CheckOp(tracker, ref, {r * 0x1000ULL, 0x20, 0x50}, Access::Write, "rehash");
            failures += CheckOp(tracker, ref, {r * 0x1000ULL, 0x40, 0x80}, Access::Read, "rehash-miss");
        }
        for (u64 x = 0; x <= 2050; x += 17) {
            failures += CheckOp(tracker, ref, {4096, x, x + 5}, Access::Read, "overflow");
            failures += CheckOp(tracker, ref, {4096, x, x + 5}, Access::Write, "overflow-iso");
        }
        tracker.Clear();
        ref.Clear();
        assert(tracker.Empty());
        failures += CheckOp(tracker, ref, {4096, 0, 10}, Access::Read, "after-clear");
        failures += CheckOp(tracker, ref, {4096, 0, 2000}, Access::Read, "after-clear-span");
        // Re-insert into pooled overflow vector after Clear().
        for (u64 i = 0; i < 12; ++i) {
            const AddressRange range{9999, i * 50, i * 50 + 10};
            tracker.InsertRange(range, Access::Write);
            ref.InsertRange(range, Access::Write);
        }
        for (u64 x = 0; x <= 600; x += 9) {
            failures += CheckOp(tracker, ref, {9999, x, x}, Access::Write, "overflow-reuse");
        }
    }

    // Dedicated overflow-vector binary-search edge cases (start==0, end==~0ULL, overlap, adjacency).
    {
        BarrierTracker tracker;
        ReferenceTracker ref;
        const u64 res = 77777;
        const AddressRange seed[] = {
            {res, 10, 12},
            {res, 20, 22},
            {res, 30, 32},
            {res, 40, 42},
            {res, 50, 52}, // spills inline array -> overflow vector
            {res, ~u64{0} - 10, ~u64{0} - 8},
            {res, ~u64{0} - 2, ~u64{0} - 2},
            {res, ~u64{0}, ~u64{0}},
        };
        for (const auto& r : seed) {
            tracker.InsertRange(r, Access::Read);
            ref.InsertRange(r, Access::Read);
        }
        const AddressRange merges[] = {
            {res, 0, 0},                        // start == 0 disjoint insert before first
            {res, 1, 9},                        // bridges [0,0] and [10,12] via adjacency on both ends
            {res, 13, 19},                      // exact adjacency bridge between [0,12] and [20,22]
            {res, 25, 27},                      // non-overlapping insert in the middle
            {res, 28, 45},                      // overlaps & bridges [25,27], [30,32], [40,42]
            {res, ~u64{0} - 1, ~u64{0} - 1},    // exact adjacency bridge at 64-bit max
            {res, ~u64{0} - 7, ~u64{0}},        // end == ~0ULL overlap/adjacency merge
        };
        for (const auto& m : merges) {
            tracker.InsertRange(m, Access::Read);
            ref.InsertRange(m, Access::Read);
        }
        for (u64 x = 0; x <= 60; ++x) {
            failures += CheckOp(tracker, ref, {res, x, x}, Access::Read, "overflow-edge-low");
            failures += CheckOp(tracker, ref, {res, x, x}, Access::Write, "overflow-edge-iso");
        }
        for (u64 d = 0; d <= 16; ++d) {
            const u64 pt = ~u64{0} - d;
            failures += CheckOp(tracker, ref, {res, pt, pt}, Access::Read, "overflow-edge-high");
        }
        // Also test direct insert of [0, ~0ULL] on an overflowed vector.
        tracker.InsertRange({res, 0, ~u64{0}}, Access::Read);
        ref.InsertRange({res, 0, ~u64{0}}, Access::Read);
        failures += CheckOp(tracker, ref, {res, 55, 55}, Access::Read, "overflow-full-span");
        failures += CheckOp(tracker, ref, {res, ~u64{0} - 12, ~u64{0} - 12}, Access::Read,
                            "overflow-full-span-high");
    }

    if (failures != 0) {
        std::fprintf(stderr, "FAIL: %d BarrierTracker mismatches\n", failures);
        return 1;
    }
    std::printf("PASS: BarrierTracker matches reference across edge cases and randomized suites\n");
    return 0;
}
