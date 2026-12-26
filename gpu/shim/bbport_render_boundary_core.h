// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: pure helpers for the render boundary (unit-testable without guest hooks).
#pragma once

#include <cstdint>
#include <cstring>

namespace BbRenderBoundaryCore {

/// Pure C++ lookup matching CG::ResourceMap::find (0x26ae840) on the context's buffer manager:
///   manager+0x08: chunk pointer array (each chunk holds 128 {key, value} u64 pairs)
///   manager+0x10: u32 entry count
///   manager+0x18: u16 hint (0..15 indexes the key's u16 slot table at key+0x38)
///   fallback:     *(u64*)(key + 0x08)
/// Does not modify guest memory and never invokes the guest trampoline.
inline std::uint64_t LookupConstantBufferAddress(std::uint64_t manager, std::uint64_t key) {
    if (!manager || !key) {
        return 0;
    }
    const auto read_u16 = [](std::uint64_t addr) {
        std::uint16_t v = 0;
        std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
        return v;
    };
    const auto read_u32 = [](std::uint64_t addr) {
        std::uint32_t v = 0;
        std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
        return v;
    };
    const auto read_u64 = [](std::uint64_t addr) {
        std::uint64_t v = 0;
        std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
        return v;
    };

    const std::uint16_t hint = read_u16(manager + 0x18);
    const std::uint64_t chunks_addr = read_u64(manager + 0x08);
    const std::uint32_t count = read_u32(manager + 0x10);

    if (hint <= 0x0fu) {
        if (chunks_addr) {
            const std::uint64_t hint_table = read_u64(key + 0x38);
            if (hint_table) {
                const std::uint32_t idx = std::uint32_t(read_u16(hint_table + 2u * hint)) - 1u;
                if (idx < count) {
                    const std::uint64_t chunk = read_u64(chunks_addr + 8u * (idx >> 7));
                    if (chunk) {
                        const std::uint64_t entry = chunk + (std::uint64_t(idx & 0x7fu) << 4);
                        if (read_u64(entry) == key) {
                            return read_u64(entry + 8u);
                        }
                    }
                }
            }
        }
        return read_u64(key + 8u);
    }

    if (chunks_addr) {
        const std::uint32_t last_chunk_len =
            count == 0u ? 0u : (((count + 0x7fu) & 0x7fu) + 1u);
        std::uint64_t cur_slot = chunks_addr;
        for (std::uint64_t chunk = read_u64(cur_slot); chunk != 0; cur_slot += 8u, chunk = read_u64(cur_slot)) {
            const bool has_next = read_u64(cur_slot + 8u) != 0;
            const std::uint32_t limit = has_next ? 128u : last_chunk_len;
            for (std::uint32_t i = 0; i < limit; ++i) {
                const std::uint64_t entry = chunk + (std::uint64_t(i) << 4);
                if (read_u64(entry) == key) {
                    return read_u64(entry + 8u);
                }
            }
        }
    }
    return read_u64(key + 8u);
}

/// Returns one past the last non-zero entry in ptrs[0..count), scanning 4 entries at a time.
inline std::uint32_t ActivePointerPrefix(const std::uint64_t* ptrs, std::uint32_t count) {
    std::uint32_t n = count;
    while (n >= 4u) {
        if (ptrs[n - 1] | ptrs[n - 2] | ptrs[n - 3] | ptrs[n - 4]) {
            break;
        }
        n -= 4u;
    }
    while (n > 0u && ptrs[n - 1] == 0) {
        --n;
    }
    return n;
}

} // namespace BbRenderBoundaryCore
