// SPDX-License-Identifier: GPL-2.0-or-later
// Flat sorted interval sets and contiguous copy coalescing for Runtime::CopyBufferBeforePass.

#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

#include "common/types.h"

namespace Vulkan {

/// Disjoint sorted [start, end) intervals stored contiguously to avoid per-node heap allocations.
struct FlatIntervalSet {
    std::vector<std::pair<u64, u64>> intervals;

    [[nodiscard]] bool Overlaps(u64 start, u64 end) const {
        if (start >= end || intervals.empty() || start >= intervals.back().second) {
            return false;
        }
        auto it = Find(start);
        if (it != intervals.begin() && std::prev(it)->second > start) {
            return true;
        }
        return it != intervals.end() && it->first < end;
    }

    void Insert(u64 start, u64 end) {
        if (start >= end) {
            return;
        }
        if (intervals.empty() || start > intervals.back().second) {
            intervals.emplace_back(start, end);
            return;
        }
        if (start == intervals.back().second) {
            intervals.back().second = end;
            return;
        }
        if (start >= intervals.back().first && end <= intervals.back().second) {
            return;
        }
        auto it = Find(start);
        if (it != intervals.begin() && std::prev(it)->second >= start) {
            --it;
            start = it->first;
            end = std::max(end, it->second);
        }
        auto merge_end = it;
        while (merge_end != intervals.end() && merge_end->first <= end) {
            end = std::max(end, merge_end->second);
            ++merge_end;
        }
        if (merge_end == it) {
            intervals.emplace(it, start, end);
        } else {
            it->first = start;
            it->second = end;
            if (merge_end != it + 1) {
                intervals.erase(it + 1, merge_end);
            }
        }
    }

private:
    using IntervalVec = std::vector<std::pair<u64, u64>>;

    [[nodiscard]] IntervalVec::iterator Find(u64 start) {
        return std::upper_bound(intervals.begin(), intervals.end(), start,
                                [](u64 s, const std::pair<u64, u64>& iv) { return s < iv.first; });
    }

    [[nodiscard]] IntervalVec::const_iterator Find(u64 start) const {
        return std::upper_bound(intervals.begin(), intervals.end(), start,
                                [](u64 s, const std::pair<u64, u64>& iv) { return s < iv.first; });
    }
};

/// Per-buffer interval map backed by a small linear vector (a pass touches only a few buffers).
template <typename Handle>
struct PerBufferIntervalSets {
    struct Entry {
        Handle handle;
        FlatIntervalSet ranges;
    };
    std::vector<Entry> entries;

    [[nodiscard]] bool Overlaps(Handle handle, u64 start, u64 end) const {
        for (const auto& entry : entries) {
            if (entry.handle == handle) {
                return entry.ranges.Overlaps(start, end);
            }
        }
        return false;
    }

    void Insert(Handle handle, u64 start, u64 end) {
        if (start >= end) {
            return;
        }
        for (auto& entry : entries) {
            if (entry.handle == handle) {
                entry.ranges.Insert(start, end);
                return;
            }
        }
        entries.push_back({handle, {}});
        entries.back().ranges.Insert(start, end);
    }
};

/// Appends `regions` to `batch_copies`, reusing the trailing entry when (src, dst) match and
/// `allow_coalesce` is true (coalescing adjacent contiguous copies while skipping overlap-unsafe
/// merges when src == dst). When `allow_coalesce` is false (aliasing handles), a new CopyEntry is
/// always started so distinct calls keep separate command ordering. Non-zero `max_grouped_regions`
/// / `max_grouped_bytes` stop grouping with the trailing entry once either limit would be exceeded.
template <typename CopyEntry, typename Handle, typename Region>
void AppendCoalescedCopies(std::vector<CopyEntry>& batch_copies, Handle src, Handle dst,
                           std::span<const Region> regions, bool allow_coalesce = true,
                           size_t max_grouped_regions = 0, u64 max_grouped_bytes = 0) {
    if (regions.empty()) {
        return;
    }
    bool reuse = allow_coalesce && !batch_copies.empty() && batch_copies.back().src == src &&
                 batch_copies.back().dst == dst;
    if (reuse && (max_grouped_regions > 0 || max_grouped_bytes > 0)) {
        size_t incoming_count = 0;
        u64 incoming_bytes = 0;
        for (const auto& r : regions) {
            if (r.size == 0) {
                continue;
            }
            ++incoming_count;
            if (max_grouped_bytes > 0) {
                if (r.size > max_grouped_bytes - std::min(incoming_bytes, max_grouped_bytes)) {
                    reuse = false;
                    break;
                }
                incoming_bytes += r.size;
            }
        }
        if (reuse && max_grouped_regions > 0 &&
            (batch_copies.back().regions.size() > max_grouped_regions ||
             incoming_count > max_grouped_regions - batch_copies.back().regions.size())) {
            reuse = false;
        }
        if (reuse && max_grouped_bytes > 0) {
            u64 existing_bytes = 0;
            for (const auto& r : batch_copies.back().regions) {
                if (r.size > max_grouped_bytes - std::min(existing_bytes, max_grouped_bytes)) {
                    reuse = false;
                    break;
                }
                existing_bytes += r.size;
            }
            if (reuse && incoming_bytes > max_grouped_bytes - existing_bytes) {
                reuse = false;
            }
        }
    }
    if (!reuse) {
        batch_copies.push_back({src, dst, {}});
        batch_copies.back().regions.reserve(regions.size());
    }
    auto& out = batch_copies.back().regions;
    const bool same_buffer = (src == dst);
    for (const auto& r : regions) {
        if (r.size == 0) {
            continue;
        }
        if (allow_coalesce && !out.empty() && out.back().srcOffset <= UINT64_MAX - out.back().size &&
            out.back().dstOffset <= UINT64_MAX - out.back().size &&
            out.back().srcOffset + out.back().size == r.srcOffset &&
            out.back().dstOffset + out.back().size == r.dstOffset &&
            out.back().size <= UINT64_MAX - r.size) {
            const u64 merged_size = out.back().size + r.size;
            bool safe = !same_buffer;
            if (!safe) {
                const u64 s0 = out.back().srcOffset;
                const u64 d0 = out.back().dstOffset;
                safe = (s0 <= UINT64_MAX - merged_size && s0 + merged_size <= d0) ||
                       (d0 <= UINT64_MAX - merged_size && d0 + merged_size <= s0);
            }
            if (safe) {
                out.back().size = merged_size;
                continue;
            }
        }
        out.push_back(r);
    }
    if (out.empty()) {
        batch_copies.pop_back();
    }
}

} // namespace Vulkan
