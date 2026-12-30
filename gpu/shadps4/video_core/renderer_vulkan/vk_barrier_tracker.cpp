// SPDX-FileCopyrightText: Copyright DXVK Project
// SPDX-License-Identifier: Zlib

#include <algorithm>
#include "video_core/renderer_vulkan/vk_barrier_tracker.h"

namespace Vulkan {

BarrierTracker::BarrierTracker() : slots(InitialSlots), mask(InitialSlots - 1u) {}

bool BarrierTracker::FindRange(const AddressRange& range, Access access_type) const {
    if (live_slots == 0) {
        return false;
    }
    const u8 access = static_cast<u8>(access_type);
    const u32 start_idx = Hash(range.resource, access_type) & mask;
    for (u32 step = 0; step <= mask; ++step) {
        const Slot& slot = slots[(start_idx + step) & mask];
        if (slot.epoch != epoch) {
            return false;
        }
        if (slot.resource == range.resource && slot.access == access) {
            if (range.range_start > slot.max_end || range.range_end < slot.min_start) {
                return false;
            }
            if (!slot.overflow) {
                if (slot.count == 1) {
                    return true;
                }
                for (u32 i = 0; i < slot.count; ++i) {
                    const Interval& iv = slot.intervals[i];
                    if (Overlaps(iv.start, iv.end, range.range_start, range.range_end)) {
                        return true;
                    }
                    if (iv.start > range.range_end) {
                        return false;
                    }
                }
                return false;
            }
            const auto& vec = overflow_pool[slot.overflow_index];
            // First interval whose end >= range.range_start.
            const auto it = std::lower_bound(
                vec.begin(), vec.end(), range.range_start,
                [](const Interval& iv, u64 value) { return iv.end < value; });
            return it != vec.end() && it->start <= range.range_end;
        }
    }
    return false;
}

void BarrierTracker::InsertRange(const AddressRange& range, Access access_type) {
    if (live_slots * 4u >= slots.size() * 3u) [[unlikely]] {
        Rehash();
    }
    const u8 access = static_cast<u8>(access_type);
    const u32 start_idx = Hash(range.resource, access_type) & mask;
    for (u32 step = 0; step <= mask; ++step) {
        Slot& slot = slots[(start_idx + step) & mask];
        if (slot.epoch != epoch) {
            slot.resource = range.resource;
            slot.min_start = range.range_start;
            slot.max_end = range.range_end;
            slot.epoch = epoch;
            slot.access = access;
            slot.count = 1;
            slot.overflow = 0;
            slot.overflow_index = 0;
            slot.intervals[0] = {range.range_start, range.range_end};
            ++live_slots;
            return;
        }
        if (slot.resource != range.resource || slot.access != access) {
            continue;
        }

        const u64 s = range.range_start;
        const u64 e = range.range_end;

        if (slot.overflow) {
            auto& vec = overflow_pool[slot.overflow_index];
            InsertIntoVector(vec, s, e);
            slot.min_start = vec.front().start;
            slot.max_end = vec.back().end;
            return;
        }

        // Fast path: sequential / overlapping / adjacent tail append.
        Interval& tail = slot.intervals[slot.count - 1];
        if (s >= tail.start && (s <= tail.end || (tail.end != ~u64{0} && s == tail.end + 1)))
            [[likely]] {
            if (e > tail.end) {
                tail.end = e;
                slot.max_end = e;
            }
            return;
        }

        // Fast path: single existing interval merged or non-overlapping.
        if (slot.count == 1) {
            Interval& only = slot.intervals[0];
            if (OverlapsOrAdjacent(only.start, only.end, s, e)) {
                only.start = std::min(only.start, s);
                only.end = std::max(only.end, e);
                slot.min_start = only.start;
                slot.max_end = only.end;
                return;
            }
            if (s < only.start) {
                slot.intervals[1] = only;
                slot.intervals[0] = {s, e};
                slot.min_start = s;
            } else {
                slot.intervals[1] = {s, e};
                slot.max_end = e;
            }
            slot.count = 2;
            return;
        }

        // General sorted, non-overlapping, non-adjacent merge on inline array.
        u32 first = 0;
        while (first < slot.count &&
               !(slot.intervals[first].end >= s ||
                 (slot.intervals[first].end != ~u64{0} && slot.intervals[first].end + 1 == s))) {
            ++first;
        }

        if (first == slot.count) {
            if (slot.count == InlineCap) {
                SpillToOverflow(slot, s, e);
                return;
            }
            slot.intervals[slot.count++] = {s, e};
            slot.max_end = e;
            return;
        }

        u64 merged_start = s;
        u64 merged_end = e;
        u32 last = first;
        while (last < slot.count &&
               OverlapsOrAdjacent(slot.intervals[last].start, slot.intervals[last].end,
                                  merged_start, merged_end)) {
            merged_start = std::min(merged_start, slot.intervals[last].start);
            merged_end = std::max(merged_end, slot.intervals[last].end);
            ++last;
        }

        if (last == first) {
            if (slot.count == InlineCap) {
                SpillToOverflow(slot, s, e);
                return;
            }
            for (u32 i = slot.count; i > first; --i) {
                slot.intervals[i] = slot.intervals[i - 1];
            }
            slot.intervals[first] = {s, e};
            ++slot.count;
        } else {
            slot.intervals[first] = {merged_start, merged_end};
            const u32 removed = last - first - 1;
            if (removed > 0) {
                for (u32 i = last; i < slot.count; ++i) {
                    slot.intervals[i - removed] = slot.intervals[i];
                }
                slot.count -= static_cast<u8>(removed);
            }
        }
        slot.min_start = slot.intervals[0].start;
        slot.max_end = slot.intervals[slot.count - 1].end;
        return;
    }

    // Should be unreachable due to 75% load-factor rehash.
    Rehash();
    InsertRange(range, access_type);
}

void BarrierTracker::Clear() {
    if (live_slots == 0) {
        return;
    }
    live_slots = 0;
    overflow_used = 0;
    ++epoch;
    if (epoch == 0) [[unlikely]] {
        epoch = 1;
        for (auto& slot : slots) {
            slot.epoch = 0;
        }
    }
}

void BarrierTracker::Rehash() {
    const u32 new_size = static_cast<u32>(slots.size() * 2u);
    const u32 new_mask = new_size - 1u;
    std::vector<Slot> next(new_size);
    for (const Slot& slot : slots) {
        if (slot.epoch != epoch) {
            continue;
        }
        const u32 start_idx = Hash(slot.resource, static_cast<Access>(slot.access)) & new_mask;
        for (u32 step = 0; step <= new_mask; ++step) {
            Slot& dst = next[(start_idx + step) & new_mask];
            if (dst.epoch != epoch) {
                dst = slot;
                break;
            }
        }
    }
    slots.swap(next);
    mask = new_mask;
}

void BarrierTracker::SpillToOverflow(Slot& slot, u64 start, u64 end) {
    u32 idx = overflow_used++;
    if (idx == overflow_pool.size()) {
        overflow_pool.emplace_back();
    }
    auto& vec = overflow_pool[idx];
    vec.clear();
    vec.reserve(std::max<size_t>(vec.capacity(), InlineCap + 4));
    for (u32 i = 0; i < slot.count; ++i) {
        vec.push_back(slot.intervals[i]);
    }
    InsertIntoVector(vec, start, end);
    slot.overflow = 1;
    slot.overflow_index = idx;
    slot.min_start = vec.front().start;
    slot.max_end = vec.back().end;
}

void BarrierTracker::InsertIntoVector(std::vector<Interval>& vec, u64 start, u64 end) {
    if (vec.empty()) {
        vec.push_back({start, end});
        return;
    }
    Interval& tail = vec.back();
    if (start >= tail.start &&
        (start <= tail.end || (tail.end != ~u64{0} && start == tail.end + 1))) [[likely]] {
        if (end > tail.end) {
            tail.end = end;
        }
        return;
    }
    const u64 key = start > 0 ? start - 1 : 0;
    const auto first = std::lower_bound(
        vec.begin(), vec.end(), key,
        [](const Interval& iv, u64 value) { return iv.end < value; });
    if (first == vec.end()) {
        vec.push_back({start, end});
        return;
    }
    u64 merged_start = start;
    u64 merged_end = end;
    auto last = first;
    while (last != vec.end() &&
           OverlapsOrAdjacent(last->start, last->end, merged_start, merged_end)) {
        merged_start = std::min(merged_start, last->start);
        merged_end = std::max(merged_end, last->end);
        ++last;
    }
    if (last == first) {
        vec.insert(first, {start, end});
    } else {
        *first = {merged_start, merged_end};
        vec.erase(first + 1, last);
    }
}

} // namespace Vulkan
