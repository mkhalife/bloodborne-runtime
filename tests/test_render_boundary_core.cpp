// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_render_boundary_core.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
struct Pair {
    std::uint64_t key;
    std::uint64_t value;
};
struct Manager {
    std::uint64_t pad0 = 0;
    Pair** chunks = nullptr;      // +0x08
    std::uint32_t count = 0;      // +0x10
    std::uint32_t pad14 = 0;
    std::uint16_t hint = 0;       // +0x18
    std::uint16_t pad1a[3] = {};
};
struct Key {
    std::uint64_t pad0 = 0;
    std::uint64_t fallback = 0;   // +0x08
    std::uint64_t pad10[5] = {};
    std::uint16_t* hints = nullptr; // +0x38
};
static_assert(offsetof(Manager, chunks) == 0x08);
static_assert(offsetof(Manager, count) == 0x10);
static_assert(offsetof(Manager, hint) == 0x18);
static_assert(offsetof(Key, fallback) == 0x08);
static_assert(offsetof(Key, hints) == 0x38);
} // namespace

int main() {
    using BbRenderBoundaryCore::ActivePointerPrefix;
    using BbRenderBoundaryCore::LookupConstantBufferAddress;

    // Null guards
    assert(LookupConstantBufferAddress(0, 0) == 0);
    assert(LookupConstantBufferAddress(1, 0) == 0);
    assert(LookupConstantBufferAddress(0, 1) == 0);

    // Prepare two 128-entry chunks plus null terminator
    std::vector<Pair> chunk0(128), chunk1(128);
    Pair* chunk_ptrs[3] = {chunk0.data(), chunk1.data(), nullptr};

    Key k_fast{}, k_miss{}, k_zero_hint{}, k_slow{};
    std::uint16_t hints_fast[16] = {};
    std::uint16_t hints_miss[16] = {};
    std::uint16_t hints_zero[16] = {};

    k_fast.fallback = 0xdead0001;
    k_fast.hints = hints_fast;
    hints_fast[3] = 6; // index 5
    chunk0[5] = {reinterpret_cast<std::uint64_t>(&k_fast), 0x80001000};

    k_miss.fallback = 0xdead0002;
    k_miss.hints = hints_miss;
    hints_miss[3] = 6; // points to k_fast, not k_miss

    k_zero_hint.fallback = 0xdead0003;
    k_zero_hint.hints = hints_zero;
    hints_zero[3] = 0; // wraps to 0xffffffff, must be rejected by unsigned idx < count

    k_slow.fallback = 0xdead0004;
    chunk1[2] = {reinterpret_cast<std::uint64_t>(&k_slow), 0x80002000};

    Manager mgr{};
    mgr.chunks = chunk_ptrs;
    mgr.count = 131; // 128 in chunk0, 3 in chunk1
    mgr.hint = 3;

    const auto mgr_addr = reinterpret_cast<std::uint64_t>(&mgr);
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_fast)) == 0x80001000);
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_miss)) == 0xdead0002);
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_zero_hint)) == 0xdead0003);

    // Null hint table -> fallback
    Key k_null_table{};
    k_null_table.fallback = 0xdead0005;
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_null_table)) == 0xdead0005);

    // Out-of-bounds hint index -> fallback
    std::uint16_t hints_oob[16] = {};
    hints_oob[3] = 132; // idx 131 == count
    Key k_oob{};
    k_oob.fallback = 0xdead0006;
    k_oob.hints = hints_oob;
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_oob)) == 0xdead0006);

    // Slow path (hint > 0xf): scans chunk0 and chunk1
    mgr.hint = 16;
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_fast)) == 0x80001000);
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_slow)) == 0x80002000);
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_miss)) == 0xdead0002);

    // Empty count on single-chunk slow path -> fallback
    Pair* single_chunk[2] = {chunk0.data(), nullptr};
    mgr.chunks = single_chunk;
    mgr.count = 0;
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_fast)) == 0xdead0001);

    // Null chunks array -> fallback
    mgr.chunks = nullptr;
    mgr.hint = 3;
    assert(LookupConstantBufferAddress(mgr_addr, reinterpret_cast<std::uint64_t>(&k_fast)) == 0xdead0001);

    // ActivePointerPrefix
    std::uint64_t ptrs[12] = {};
    assert(ActivePointerPrefix(ptrs, 12) == 0);
    ptrs[0] = 1;
    assert(ActivePointerPrefix(ptrs, 12) == 1);
    ptrs[3] = 9;
    assert(ActivePointerPrefix(ptrs, 12) == 4);
    ptrs[7] = 11;
    assert(ActivePointerPrefix(ptrs, 12) == 8);
    ptrs[11] = 42;
    assert(ActivePointerPrefix(ptrs, 12) == 12);

    std::puts("render-boundary-core test passed");
    return 0;
}
