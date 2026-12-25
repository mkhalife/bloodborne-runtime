// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "bbport_toggles.h"

int main() {
    using BbStats::EffectiveMetalUsedBytes;

    // Inactive PoolPieces: never subtract even if live host bytes exceed imported bytes.
    assert(EffectiveMetalUsedBytes(7262ULL << 20, 5644ULL << 20, 0, false) == (7262ULL << 20));
    assert(EffectiveMetalUsedBytes(5000ULL << 20, 3000ULL << 20, 2000ULL << 20, false) ==
           (5000ULL << 20));

    // Active PoolPieces, no retired/aliased overlap.
    assert(EffectiveMetalUsedBytes(4562ULL << 20, 2944ULL << 20, 2944ULL << 20, true) ==
           (4562ULL << 20));
    // Live host bytes below imported (e.g. concurrent read during startup): no underflow/boost.
    assert(EffectiveMetalUsedBytes(4562ULL << 20, 2000ULL << 20, 2944ULL << 20, true) ==
           (4562ULL << 20));

    // Active PoolPieces merge: 2944 MiB unique imported, 2700 MiB retired across p.retired /
    // DestroyBuffer / residency set -> raw Metal 7262 MiB reports effective 4562 MiB.
    assert(EffectiveMetalUsedBytes(7262ULL << 20, 5644ULL << 20, 2944ULL << 20, true) ==
           (4562ULL << 20));

    // Partial drain as retired buffers finish final residency release.
    assert(EffectiveMetalUsedBytes(6062ULL << 20, 4444ULL << 20, 2944ULL << 20, true) ==
           (4562ULL << 20));

    // Complete drain: effective == raw.
    assert(EffectiveMetalUsedBytes(4562ULL << 20, 2944ULL << 20, 2944ULL << 20, true) ==
           (4562ULL << 20));

    // Over-subtraction clamps cleanly to zero (no unsigned underflow).
    assert(EffectiveMetalUsedBytes(1024, 4096, 1024, true) == 0);
    assert(EffectiveMetalUsedBytes(0, std::numeric_limits<std::uint64_t>::max(), 0, true) == 0);
    assert(EffectiveMetalUsedBytes(std::numeric_limits<std::uint64_t>::max(), 10, 9, true) ==
           std::numeric_limits<std::uint64_t>::max() - 1);

    std::puts("PASS: metal memory accounting (PoolPieces live vs wrapped alias subtraction)");
    return 0;
}
