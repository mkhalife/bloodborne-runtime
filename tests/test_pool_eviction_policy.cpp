// Unit test for BufferCache PoolPieces merge and eviction policy (VideoCore::PoolPolicy).
#define BB_POOL_POLICY_ONLY
#include "video_core/buffer_cache/buffer_cache.h"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace VideoCore::PoolPolicy;

static constexpr uint64_t kMiB = 1ull << 20;

int main() {
    // 1. Existing-region hit always wins regardless of allow_merge or cap.
    assert(EvaluatePieceAction(true, 0, 3, false, 256 * kMiB, 256 * kMiB) ==
           PieceAction::UseExisting);
    assert(EvaluatePieceAction(true, 0, 7, true, 512 * kMiB, 256 * kMiB) ==
           PieceAction::UseExisting);

    // 2. Single-piece import never merges.
    assert(EvaluatePieceAction(false, 5, 5, false, 64 * kMiB, 256 * kMiB) ==
           PieceAction::ImportSingle);
    assert(EvaluatePieceAction(false, 5, 5, true, 64 * kMiB, 256 * kMiB) ==
           PieceAction::ImportSingle);

    // 3. Cross-boundary straddler with allow_merge=false merges up to max_merge_bytes (or when
    //    max_merge_bytes == 0) so static read-only buffers stay zero-copy, and falls back to
    //    staging only when merged_bytes exceeds max_merge_bytes.
    assert(EvaluatePieceAction(false, 2, 3, false, 128 * kMiB, 512 * kMiB) ==
           PieceAction::Merge);
    assert(EvaluatePieceAction(false, 2, 5, false, 256 * kMiB, 512 * kMiB) ==
           PieceAction::Merge);
    assert(EvaluatePieceAction(false, 2, 9, false, 512 * kMiB, 512 * kMiB) ==
           PieceAction::Merge);
    assert(EvaluatePieceAction(false, 2, 10, false, 576 * kMiB, 0) ==
           PieceAction::Merge);
    assert(EvaluatePieceAction(false, 2, 10, false, 576 * kMiB, 512 * kMiB) ==
           PieceAction::FallbackStaging);

    // 4. Cross-boundary straddler with allow_merge=true always merges so coherent GPU writes
    // and GPU-modified reads are never dropped to staging (max_merge_bytes is diagnostic only).
    assert(EvaluatePieceAction(false, 2, 3, true, 128 * kMiB, 256 * kMiB) ==
           PieceAction::Merge);
    assert(EvaluatePieceAction(false, 2, 5, true, 256 * kMiB, 256 * kMiB) ==
           PieceAction::Merge);
    assert(EvaluatePieceAction(false, 2, 6, true, 320 * kMiB, 256 * kMiB) ==
           PieceAction::Merge);

    // 5. Soft idle eviction: respects completed tick, idle_floor, age, and 1 region/sec cap.
    {
        const std::vector<RegionCandidate> regions = {
            // In-flight (last_tick > completed=100): must NEVER be evicted even if very old.
            {0 * kMiB, 64 * kMiB, 101, 10, 0},
            // Idle 50s (oldest eligible)
            {64 * kMiB, 128 * kMiB, 90, 50, 0},
            // Idle 40s (second oldest eligible)
            {128 * kMiB, 192 * kMiB, 80, 60, 0},
            // Only idle 20s (< 30s)
            {192 * kMiB, 256 * kMiB, 70, 80, 0},
        };
        const uint64_t imported = 1664 * kMiB;
        const uint64_t floor = 1536 * kMiB;
        // Over floor, rate-limited to 1 region/sec -> picks index 1 only (not 0, not 2, not 3).
        const auto picked = SelectIdleEviction(regions, 100, 100, 30, imported, floor, 1);
        assert(picked.size() == 1 && picked[0] == 1);

        // At or below floor -> evicts nothing.
        assert(SelectIdleEviction(regions, 100, 100, 30, floor, floor, 1).empty());
        assert(SelectIdleEviction(regions, 100, 100, 30, floor - 64 * kMiB, floor, 1).empty());

        // Tie-break on last_tick when last_used_sec matches.
        const std::vector<RegionCandidate> tied = {
            {0 * kMiB, 64 * kMiB, 50, 40, 0},
            {64 * kMiB, 128 * kMiB, 20, 40, 0},
        };
        const auto tie_pick = SelectIdleEviction(tied, 100, 100, 30, 1664 * kMiB, floor, 1);
        assert(tie_pick.size() == 1 && tie_pick[0] == 1);
    }

    // 6. Anti-thrash exponential backoff: 1x (30s) -> 2x (60s) -> 4x (120s) -> 8x (240s, cap),
    //    and decays back to 0 after 300s without eviction.
    {
        BackoffState backoff{};
        assert(backoff.MaxShiftForRange(4, 4) == 0);
        backoff.OnRegionEvicted(4, 4, 100);
        // Re-import within 60s -> shift 1 (60s cooldown)
        backoff.OnRegionCreated(4, 4, 120);
        assert(backoff.MaxShiftForRange(4, 4) == 1);
        // Verify SelectIdleEviction honors shift=1 (needs 60s, not 30s)
        const std::vector<RegionCandidate> r1 = {{256 * kMiB, 320 * kMiB, 10, 120, 1}};
        assert(SelectIdleEviction(r1, 100, 160, 30, 2048 * kMiB, 1536 * kMiB, 1).empty());
        assert(SelectIdleEviction(r1, 100, 180, 30, 2048 * kMiB, 1536 * kMiB, 1).size() == 1);

        // Second, third, fourth quick re-imports clamp at MaxShift (3 = 8x = 240s).
        backoff.OnRegionEvicted(4, 4, 200);
        backoff.OnRegionCreated(4, 4, 210);
        assert(backoff.MaxShiftForRange(4, 4) == 2);
        backoff.OnRegionEvicted(4, 4, 300);
        backoff.OnRegionCreated(4, 4, 310);
        assert(backoff.MaxShiftForRange(4, 4) == 3);
        backoff.OnRegionEvicted(4, 4, 400);
        backoff.OnRegionCreated(4, 4, 410);
        assert(backoff.MaxShiftForRange(4, 4) == 3);

        // Touch after >= 300s decays back to 0.
        backoff.OnRegionCreated(4, 4, 700);
        assert(backoff.MaxShiftForRange(4, 4) == 0);
    }

    // 7. Hard-budget eviction prefers >=5s idle regions before hot regions and stops at 85%.
    {
        const std::vector<RegionCandidate> regions = {
            // Hot (idle 1s), older tick
            {0 * kMiB, 100 * kMiB, 10, 99, 0},
            // Cool (idle 10s), newer tick
            {100 * kMiB, 200 * kMiB, 50, 90, 0},
            // In-flight: never evicted
            {200 * kMiB, 300 * kMiB, 101, 50, 0},
        };
        // budget=1000 MiB -> target=850 MiB; imported=940 MiB -> need 90 MiB -> 1 cool region (idx 1).
        const auto hard = SelectHardEviction(regions, 100, 100, 940 * kMiB, 1000 * kMiB);
        assert(hard.size() == 1 && hard[0] == 1);
    }

    std::printf("test_pool_eviction_policy: OK\n");
    return 0;
}
