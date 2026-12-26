// SPDX-License-Identifier: GPL-2.0-or-later
// Flat sorted interval sets and contiguous copy coalescing for Runtime::CopyBufferBeforePass.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

#include "common/types.h"

namespace Vulkan {

/// Extracts (src_offset, dst_offset, size) from either Backend::BufferCopy or vk::BufferCopy.
template <typename Region>
[[nodiscard]] constexpr std::array<u64, 3> ExtractCopyFields(const Region& r) noexcept {
    if constexpr (requires { r.src_offset; r.dst_offset; }) {
        return {r.src_offset, r.dst_offset, r.size};
    } else {
        return {r.srcOffset, r.dstOffset, r.size};
    }
}

/// Overflow-checked bounding boxes [src_min, src_max) and [dst_min, dst_max) over non-zero regions.
struct CopyRegionBounds {
    u64 src_min = UINT64_MAX;
    u64 src_max = 0;
    u64 dst_min = UINT64_MAX;
    u64 dst_max = 0;
    size_t nonzero_count = 0;
    bool overflow = false;
};

template <typename Region>
[[nodiscard]] constexpr CopyRegionBounds ComputeCopyRegionBounds(
    std::span<const Region> regions) noexcept {
    CopyRegionBounds b;
    for (const auto& r : regions) {
        const auto [src_off, dst_off, size] = ExtractCopyFields(r);
        if (src_off > UINT64_MAX - size || dst_off > UINT64_MAX - size) {
            b.overflow = true;
            return b;
        }
        if (size == 0) {
            continue;
        }
        ++b.nonzero_count;
        b.src_min = std::min(b.src_min, src_off);
        b.src_max = std::max(b.src_max, src_off + size);
        b.dst_min = std::min(b.dst_min, dst_off);
        b.dst_max = std::max(b.dst_max, dst_off + size);
    }
    return b;
}

/// Coarse bounding-box fast path: checks [src_min, src_max) and [dst_min, dst_max) once before
/// falling back to per-region checks only for the side(s) whose bounding box actually overlaps.
template <typename Region, typename SrcPred, typename DstPred>
[[nodiscard]] bool AnyCopyRegionOverlaps(std::span<const Region> regions,
                                         const CopyRegionBounds& bounds, SrcPred&& src_pred,
                                         DstPred&& dst_pred) {
    if (bounds.nonzero_count == 0) {
        return false;
    }
    const bool src_hit = src_pred(bounds.src_min, bounds.src_max - bounds.src_min);
    const bool dst_hit = dst_pred(bounds.dst_min, bounds.dst_max - bounds.dst_min);
    if (!src_hit && !dst_hit) {
        return false;
    }
    if (bounds.nonzero_count == 1) {
        return true;
    }
    for (const auto& r : regions) {
        const auto [src_off, dst_off, size] = ExtractCopyFields(r);
        if (size == 0) {
            continue;
        }
        if (src_hit && src_pred(src_off, size)) {
            return true;
        }
        if (dst_hit && dst_pred(dst_off, size)) {
            return true;
        }
    }
    return false;
}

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

    [[nodiscard]] const FlatIntervalSet* FindSet(Handle handle) const {
        for (const auto& entry : entries) {
            if (entry.handle == handle) {
                return &entry.ranges;
            }
        }
        return nullptr;
    }

    [[nodiscard]] FlatIntervalSet& GetOrCreate(Handle handle) {
        for (auto& entry : entries) {
            if (entry.handle == handle) {
                return entry.ranges;
            }
        }
        entries.push_back({handle, {}});
        return entries.back().ranges;
    }

    void Clear() {
        for (auto& entry : entries) {
            entry.ranges.intervals.clear();
        }
    }

    [[nodiscard]] bool Overlaps(Handle handle, u64 start, u64 end) const {
        const FlatIntervalSet* set = FindSet(handle);
        return set != nullptr && set->Overlaps(start, end);
    }

    void Insert(Handle handle, u64 start, u64 end) {
        if (start >= end) {
            return;
        }
        GetOrCreate(handle).Insert(start, end);
    }
};

/// Appends `regions` (converted inline via `convert`) to `batch_copies`, reusing the trailing
/// entry when (src, dst) match and `allow_coalesce` is true (coalescing adjacent contiguous copies
/// while skipping overlap-unsafe merges when src == dst). Converting inline avoids allocating a
/// temporary region vector per batch. Non-zero `max_grouped_regions` / `max_grouped_bytes` stop
/// grouping with the trailing entry once either limit would be exceeded. If `trailing_bytes` is
/// supplied, it tracks the total bytes in `batch_copies.back().regions` in O(1) across appends.
template <typename CopyEntry, typename Handle, typename InRegion, typename ConvertFn>
void AppendCoalescedCopiesConverted(std::vector<CopyEntry>& batch_copies, Handle src, Handle dst,
                                    std::span<const InRegion> regions, ConvertFn&& convert,
                                    bool allow_coalesce = true, size_t max_grouped_regions = 0,
                                    u64 max_grouped_bytes = 0, u64* trailing_bytes = nullptr) {
    if (regions.empty()) {
        return;
    }
    const bool use_trailing = trailing_bytes && max_grouped_bytes > 0 && max_grouped_bytes < UINT64_MAX;
    const u64 prev_trailing_bytes = use_trailing ? *trailing_bytes : 0;
    bool reuse = allow_coalesce && !batch_copies.empty() && batch_copies.back().src == src &&
                 batch_copies.back().dst == dst;
    u64 incoming_bytes = 0;
    if (max_grouped_regions > 0 || max_grouped_bytes > 0) {
        size_t incoming_count = 0;
        bool incoming_fits_bytes = true;
        for (const auto& raw : regions) {
            const auto [src_off, dst_off, size] = ExtractCopyFields(raw);
            (void)src_off;
            (void)dst_off;
            if (size == 0) {
                continue;
            }
            ++incoming_count;
            if (max_grouped_bytes > 0) {
                if (size > max_grouped_bytes - std::min(incoming_bytes, max_grouped_bytes)) {
                    incoming_fits_bytes = false;
                    reuse = false;
                    if (!use_trailing) {
                        break;
                    }
                    incoming_bytes = max_grouped_bytes + 1;
                    break;
                }
                incoming_bytes += size;
            }
        }
        if (reuse && max_grouped_regions > 0 &&
            (batch_copies.back().regions.size() > max_grouped_regions ||
             incoming_count > max_grouped_regions - batch_copies.back().regions.size())) {
            reuse = false;
        }
        if (reuse && max_grouped_bytes > 0) {
            u64 existing_bytes = 0;
            if (use_trailing) {
                existing_bytes = prev_trailing_bytes;
            } else {
                for (const auto& r : batch_copies.back().regions) {
                    if (r.size > max_grouped_bytes - std::min(existing_bytes, max_grouped_bytes)) {
                        reuse = false;
                        break;
                    }
                    existing_bytes += r.size;
                }
            }
            if (reuse && (!incoming_fits_bytes || existing_bytes > max_grouped_bytes ||
                          incoming_bytes > max_grouped_bytes - existing_bytes)) {
                reuse = false;
            }
        }
        if (use_trailing) {
            if (reuse) {
                *trailing_bytes = prev_trailing_bytes + incoming_bytes;
            } else if (incoming_fits_bytes) {
                *trailing_bytes = incoming_bytes;
            } else {
                *trailing_bytes = max_grouped_bytes + 1;
            }
        }
    }
    if (!reuse) {
        batch_copies.push_back({src, dst, {}});
        batch_copies.back().regions.reserve(regions.size());
    }
    auto& out = batch_copies.back().regions;
    const bool same_buffer = (src == dst);
    for (const auto& raw : regions) {
        const auto r = convert(raw);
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
        if (use_trailing) {
            *trailing_bytes = prev_trailing_bytes;
        }
    }
}

template <typename CopyEntry, typename Handle, typename Region>
void AppendCoalescedCopies(std::vector<CopyEntry>& batch_copies, Handle src, Handle dst,
                           std::span<const Region> regions, bool allow_coalesce = true,
                           size_t max_grouped_regions = 0, u64 max_grouped_bytes = 0) {
    AppendCoalescedCopiesConverted(
        batch_copies, src, dst, regions, [](const Region& r) { return r; }, allow_coalesce,
        max_grouped_regions, max_grouped_bytes);
}

} // namespace Vulkan
