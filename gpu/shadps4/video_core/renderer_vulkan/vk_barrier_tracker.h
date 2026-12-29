// SPDX-FileCopyrightText: Copyright DXVK Project
// SPDX-License-Identifier: Zlib

#pragma once

#include <array>
#include <vector>
#include "common/types.h"

namespace Vulkan {

enum class Access : u32 {
    None = 0,
    Read = 1,
    Write = 2,
};

struct AddressRange {
    u64 resource{};
    u64 range_start{};
    u64 range_end{};

    bool Contains(const AddressRange& other) const {
        return resource == other.resource && range_start <= other.range_start &&
               range_end >= other.range_end;
    }

    bool Overlaps(const AddressRange& other) const {
        return resource == other.resource && range_end >= other.range_start &&
               range_start <= other.range_end;
    }

    bool OverlapsOrAdjacent(const AddressRange& other) const {
        if (resource != other.resource) {
            return false;
        }
        const bool lhs_ok = range_end >= other.range_start ||
                            (range_end != ~u64{0} && range_end + 1 == other.range_start);
        const bool rhs_ok = other.range_end >= range_start ||
                            (other.range_end != ~u64{0} && other.range_end + 1 == range_start);
        return lhs_ok && rhs_ok;
    }

    bool operator<(const AddressRange& other) const {
        return (resource < other.resource) ||
               (resource == other.resource && range_start < other.range_start);
    }
};

/**
 * Open-addressed flat per-(resource, access) tracker with epoch-based O(1) Clear(),
 * a bounding box, small inline sorted/coalesced intervals, and a pooled overflow vector
 * fallback for rare buffers with many disjoint ranges.
 */
class BarrierTracker {
    static constexpr u32 InitialSlots = 1024u;
    static constexpr u32 InlineCap = 4u;

    struct Interval {
        u64 start{};
        u64 end{};
    };

    struct Slot {
        u64 resource{};
        u64 min_start{};
        u64 max_end{};
        u32 epoch{};
        u8 access{};
        u8 count{};
        u8 overflow{};
        u8 pad{};
        u32 overflow_index{};
        std::array<Interval, InlineCap> intervals{};
    };

public:
    explicit BarrierTracker();
    ~BarrierTracker() = default;

    /// Checks whether there is a pending access of a given type
    bool FindRange(const AddressRange& range, Access access_type) const;

    /// Inserts address range for a given access type
    void InsertRange(const AddressRange& range, Access access_type);

    /// Clears the entire structure in O(1)
    void Clear();

    /// Checks whether any resources are dirty
    bool Empty() const {
        return live_slots == 0;
    }

private:
    static constexpr u32 Hash(u64 resource, Access access) noexcept {
        // Fibonacci hashing mixed with access type.
        u64 h = resource * 11400714819323198485ULL;
        h ^= static_cast<u64>(access) * 0x9e3779b97f4a7c15ULL;
        return static_cast<u32>(h >> 32);
    }

    static constexpr bool Overlaps(u64 a0, u64 a1, u64 b0, u64 b1) noexcept {
        return a1 >= b0 && a0 <= b1;
    }

    static constexpr bool OverlapsOrAdjacent(u64 a0, u64 a1, u64 b0, u64 b1) noexcept {
        const bool lhs_ok = a1 >= b0 || (a1 != ~u64{0} && a1 + 1 == b0);
        const bool rhs_ok = b1 >= a0 || (b1 != ~u64{0} && b1 + 1 == a0);
        return lhs_ok && rhs_ok;
    }

    void Rehash();
    void SpillToOverflow(Slot& slot, u64 start, u64 end);
    void InsertIntoVector(std::vector<Interval>& vec, u64 start, u64 end);

private:
    std::vector<Slot> slots;
    std::vector<std::vector<Interval>> overflow_pool;
    u32 mask{};
    u32 epoch{1};
    u32 live_slots{};
    u32 overflow_used{};
};

} // namespace Vulkan
