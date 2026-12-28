// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_render_boundary_core.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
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

    // CompactFlatSlot ring: wrap, seq-lock, overflow
    using BbRenderBoundaryCore::AddUniqueCapSlot;
    using BbRenderBoundaryCore::CanPackTwoStages;
    using BbRenderBoundaryCore::CaptureTable;
    using BbRenderBoundaryCore::CompactFlagCompute;
    using BbRenderBoundaryCore::CompactFlagOverflow;
    using BbRenderBoundaryCore::CompactFlatSlot;
    using BbRenderBoundaryCore::CompactFlatSnapshot;
    using BbRenderBoundaryCore::CompactReadResult;
    using BbRenderBoundaryCore::CompactSlots;
    using BbRenderBoundaryCore::CompiledPlan;
    using BbRenderBoundaryCore::FillFromCompact;
    using BbRenderBoundaryCore::MaxCompactCbSizes;
    using BbRenderBoundaryCore::MaxCompactValues;
    using BbRenderBoundaryCore::PackConstBufferDwords;
    using BbRenderBoundaryCore::PlanOp;
    using BbRenderBoundaryCore::PlanOpKind;
    using BbRenderBoundaryCore::PrepareFlatBuffer;
    using BbRenderBoundaryCore::ReadCompactSlot;
    using BbRenderBoundaryCore::WriteCompactOverflow;
    using BbRenderBoundaryCore::WriteCompactSlot;

    static_assert(sizeof(CompactFlatSlot) == 512);
    auto ring = std::make_unique<CompactFlatSlot[]>(CompactSlots);

    CompactFlatSnapshot snap{};
    snap.key = 42;
    snap.plan_id[0] = 101;
    snap.plan_id[1] = 202;
    snap.tex_count[0] = 1;
    snap.samp_count[0] = 1;
    snap.cb_count[0] = 1;
    snap.tex_base[0] = 0;
    snap.samp_base[0] = 1;
    snap.cb_base[0] = 2;
    snap.cb_size_base[0] = 0;
    snap.values_total = 3;
    snap.cb_size_total = 1;

    // Fake engine texture object (32B T# at +0x10) and sampler object (16B S# at +0x00)
    alignas(16) std::uint32_t tex_obj_a[12] = {};
    alignas(16) std::uint32_t tex_obj_b[12] = {};
    for (int i = 0; i < 8; ++i) {
        tex_obj_a[4 + i] = 0x1000u + std::uint32_t(i);
        tex_obj_b[4 + i] = 0x2000u + std::uint32_t(i);
    }
    alignas(16) std::uint32_t samp_obj[4] = {0xaa, 0xbb, 0xcc, 0xdd};
    snap.values[0] = reinterpret_cast<std::uint64_t>(tex_obj_a);
    snap.values[1] = reinterpret_cast<std::uint64_t>(samp_obj);
    snap.values[2] = 0x0000001234567890ull;
    snap.cb_sizes[0] = 33; // (33 + 15) / 16 == 3

    assert(WriteCompactSlot(ring.get(), snap));

    CompactFlatSnapshot read_out{};
    assert(ReadCompactSlot(ring.get(), 42, read_out) == CompactReadResult::Hit);
    assert(read_out.key == 42 && read_out.plan_id[0] == 101 && read_out.values_total == 3);
    assert(read_out.cb_sizes[0] == 33 && read_out.values[2] == 0x0000001234567890ull);
    // Miss on wrong key
    assert(ReadCompactSlot(ring.get(), 99, read_out) == CompactReadResult::Miss);

    // Wraparound overwrites same bucket
    CompactFlatSnapshot snap_wrap = snap;
    snap_wrap.key = 42 + CompactSlots;
    assert(WriteCompactSlot(ring.get(), snap_wrap));
    assert(ReadCompactSlot(ring.get(), 42, read_out) == CompactReadResult::Miss);
    assert(ReadCompactSlot(ring.get(), 42 + CompactSlots, read_out) == CompactReadResult::Hit);

    // Odd sequence rejects write and causes read miss
    ring[42].sequence.fetch_or(1u, std::memory_order_relaxed);
    assert(!WriteCompactSlot(ring.get(), snap));
    assert(ReadCompactSlot(ring.get(), 42 + CompactSlots, read_out) == CompactReadResult::Miss);
    ring[42].sequence.fetch_and(~1u, std::memory_order_relaxed);

    // Overflow marker (including odd-sequence rejection returning false)
    assert(WriteCompactOverflow(ring.get(), 77, CompactFlagCompute));
    assert(ReadCompactSlot(ring.get(), 77, read_out) == CompactReadResult::Overflow);
    assert((read_out.flags & CompactFlagCompute) != 0);
    assert((read_out.flags & CompactFlagOverflow) != 0);
    ring[77].sequence.fetch_or(1u, std::memory_order_relaxed);
    assert(!WriteCompactOverflow(ring.get(), 77, CompactFlagCompute));
    ring[77].sequence.fetch_and(~1u, std::memory_order_relaxed);

    // Compiled POD plan + FillFromCompact
    CompiledPlan vs_plan{};
    vs_plan.capture_id = 101;
    vs_plan.flat_bufsize_dw = 24;
    vs_plan.fits_compact = true;
    std::uint8_t cidx = 0;
    assert(AddUniqueCapSlot(vs_plan.cap_tex_slots, 5, 128, cidx) && cidx == 0);
    assert(AddUniqueCapSlot(vs_plan.cap_tex_slots, 5, 128, cidx) && cidx == 0); // dedup
    assert(AddUniqueCapSlot(vs_plan.cap_samp_slots, 2, 16, cidx) && cidx == 0);
    assert(AddUniqueCapSlot(vs_plan.cap_cb_slots, 3, 14, cidx) && cidx == 0);
    vs_plan.cap_tex_count = 1;
    vs_plan.cap_samp_count = 1;
    vs_plan.cap_cb_count = 1;

    PlanOp img_op{};
    img_op.kind = PlanOpKind::Image;
    img_op.cand_count = 1;
    img_op.cand_offset = 0;
    img_op.load_mask = 0xff;
    img_op.dword_count = 8;
    for (std::uint16_t i = 0; i < 8; ++i) img_op.offsets[i] = std::uint16_t(4 + i);
    vs_plan.candidates.push_back(5);
    vs_plan.compact_cands.push_back(0);
    vs_plan.ops.push_back(img_op);

    PlanOp samp_op{};
    samp_op.kind = PlanOpKind::Sampler;
    samp_op.cand_count = 1;
    samp_op.cand_offset = 1;
    samp_op.load_mask = 0x0f;
    samp_op.dword_count = 4;
    for (std::uint16_t i = 0; i < 4; ++i) samp_op.offsets[i] = std::uint16_t(12 + i);
    vs_plan.candidates.push_back(2);
    vs_plan.compact_cands.push_back(0);
    vs_plan.ops.push_back(samp_op);

    PlanOp cb_op{};
    cb_op.kind = PlanOpKind::ConstBuffer;
    cb_op.cand_count = 1;
    cb_op.cand_offset = 2;
    cb_op.load_mask = 0x0f;
    cb_op.dword_count = 4;
    for (std::uint16_t i = 0; i < 4; ++i) cb_op.offsets[i] = std::uint16_t(16 + i);
    cb_op.raw[1] = 0x000400ffu; // stride bits + dirty low byte (replaced by addr>>32)
    cb_op.raw[3] = 0x55aa1234u;
    vs_plan.candidates.push_back(3);
    vs_plan.compact_cands.push_back(0);
    vs_plan.ops.push_back(cb_op);

    const std::uint32_t user_data[4] = {1, 2, 3, 4};
    std::vector<std::uint32_t> flat(20, 0x77777777u); // grow from 20 -> 24
    assert(FillFromCompact(vs_plan, snap, 0, user_data, flat));
    assert(flat.size() == 24);
    for (int i = 0; i < 4; ++i) assert(flat[i] == user_data[i]);
    for (int i = 0; i < 8; ++i) assert(flat[4 + i] == 0x1000u + std::uint32_t(i));
    for (int i = 0; i < 4; ++i) assert(flat[12 + i] == samp_obj[i]);
    std::uint32_t expected_cb[4];
    PackConstBufferDwords(cb_op.raw, 0x0000001234567890ull, 33, expected_cb);
    assert(expected_cb[0] == 0x34567890u);
    assert(expected_cb[1] == 0x00040012u);
    assert(expected_cb[2] == 3u);
    assert(expected_cb[3] == 0x55aa1234u);
    for (int i = 0; i < 4; ++i) assert(flat[16 + i] == expected_cb[i]);
    // Newly grown tail [20..24) must be zeroed
    for (int i = 20; i < 24; ++i) assert(flat[i] == 0u);

    // PrepareFlatBuffer zeroes the full buffer so null buffers and gaps never retain stale V#s
    flat[22] = 0xfeedfaceu;
    flat[23] = 0xdeadbeefu;
    assert(PrepareFlatBuffer(flat, 24, user_data));
    for (int i = 0; i < 4; ++i) assert(flat[i] == user_data[i]);
    for (int i = 4; i < 24; ++i) assert(flat[i] == 0u);

    // Mismatched plan_id falls back cleanly
    CompactFlatSnapshot wrong_plan = snap;
    wrong_plan.plan_id[0] = 999;
    assert(!FillFromCompact(vs_plan, wrong_plan, 0, user_data, flat));

    // Multi-candidate disagreement falls back cleanly
    CompiledPlan disagree_plan = vs_plan;
    disagree_plan.cap_tex_count = 2;
    disagree_plan.ops[0].cand_count = 2;
    disagree_plan.ops[0].cand_offset = 0;
    disagree_plan.compact_cands = {0, 1, 0, 0};
    disagree_plan.ops[1].cand_offset = 2;
    disagree_plan.ops[2].cand_offset = 3;
    CompactFlatSnapshot disagree_snap = snap;
    disagree_snap.tex_count[0] = 2;
    disagree_snap.samp_base[0] = 2;
    disagree_snap.cb_base[0] = 3;
    disagree_snap.values_total = 4;
    disagree_snap.values[0] = reinterpret_cast<std::uint64_t>(tex_obj_a);
    disagree_snap.values[1] = reinterpret_cast<std::uint64_t>(tex_obj_b);
    disagree_snap.values[2] = reinterpret_cast<std::uint64_t>(samp_obj);
    disagree_snap.values[3] = 0x0000001234567890ull;
    assert(!FillFromCompact(disagree_plan, disagree_snap, 0, user_data, flat));
    // When both candidates agree, fill succeeds
    disagree_snap.values[1] = reinterpret_cast<std::uint64_t>(tex_obj_a);
    assert(FillFromCompact(disagree_plan, disagree_snap, 0, user_data, flat));

    // CanPackTwoStages boundary test (slot-cap fallback)
    CompiledPlan big_a{}, big_b{};
    big_a.fits_compact = true;
    big_b.fits_compact = true;
    big_a.cap_tex_count = 24;
    big_b.cap_tex_count = 24;
    assert(CanPackTwoStages(big_a, big_b)); // 48 == MaxCompactValues
    big_b.cap_tex_count = 25;
    assert(!CanPackTwoStages(big_a, big_b)); // 49 > MaxCompactValues
    big_b.cap_tex_count = 0;
    big_a.cap_cb_count = MaxCompactCbSizes;
    big_b.cap_cb_count = 1;
    assert(!CanPackTwoStages(big_a, big_b)); // 17 > MaxCompactCbSizes

    // CaptureTable lookup + many-to-one code_address + ambiguous code_address guard
    CaptureTable table;
    table.Init(4);
    table.Insert(0x100000, &vs_plan);
    table.Insert(0x100000, &vs_plan); // same plan re-inserted: remains valid
    table.Insert(0x100800, &vs_plan); // second material copy of same binary: many-to-one valid
    assert(table.Find(0x100000) == &vs_plan);
    assert(table.Find(0x100800) == &vs_plan);
    assert(table.Find(0x200000) == nullptr);
    table.Insert(0x100000, &disagree_plan); // different plan at same address -> ambiguous sentinel
    assert(table.Find(0x100000) == nullptr);
    assert(table.Find(0x100800) == &vs_plan);

    // Oversized write rejected cleanly
    CompactFlatSnapshot too_big = snap;
    too_big.values_total = MaxCompactValues + 1;
    assert(!WriteCompactSlot(ring.get(), too_big));

    // Bypass eligibility, known_sigs cache, ring headroom, CompactStageReady, spec_sig roundtrip
    using BbRenderBoundaryCore::BypassRejectReason;
    using BbRenderBoundaryCore::CheckStageBypass;
    using BbRenderBoundaryCore::CompactFlagBypassedPs;
    using BbRenderBoundaryCore::CompactFlagBypassedVs;
    using BbRenderBoundaryCore::CompactStageReady;
    using BbRenderBoundaryCore::DefaultBypassCmdRoomBytes;
    using BbRenderBoundaryCore::DefaultBypassRingMinFree;
    using BbRenderBoundaryCore::HasRingHeadroom;

    // spec_sig + bypass flags survive CompactFlatSlot roundtrip; zero spec_sig never leaks stale
    // cache-line-7 bytes from a prior occupant and CompactFlagHasSpecSig is never exposed.
    CompactFlatSnapshot sig_snap = snap;
    sig_snap.key = 1234;
    sig_snap.flags = CompactFlagBypassedVs | CompactFlagBypassedPs;
    sig_snap.spec_sig[0] = 0x1122334455667789ull;
    sig_snap.spec_sig[1] = 0x9988776655443321ull;
    assert(WriteCompactSlot(ring.get(), sig_snap));
    assert(ReadCompactSlot(ring.get(), 1234, read_out) == CompactReadResult::Hit);
    assert(read_out.flags == (CompactFlagBypassedVs | CompactFlagBypassedPs));
    assert(read_out.spec_sig[0] == 0x1122334455667789ull);
    assert(read_out.spec_sig[1] == 0x9988776655443321ull);
    CompactFlatSnapshot no_sig_snap = sig_snap;
    no_sig_snap.key = 1234 + CompactSlots; // same bucket, zero spec_sig
    no_sig_snap.spec_sig[0] = 0;
    no_sig_snap.spec_sig[1] = 0;
    assert(WriteCompactSlot(ring.get(), no_sig_snap));
    read_out.spec_sig[0] = 0xdeadbeefull;
    read_out.spec_sig[1] = 0xcafebabeull;
    assert(ReadCompactSlot(ring.get(), no_sig_snap.key, read_out) == CompactReadResult::Hit);
    assert(read_out.flags == (CompactFlagBypassedVs | CompactFlagBypassedPs));
    assert(read_out.spec_sig[0] == 0 && read_out.spec_sig[1] == 0);
    // Verify slot's cache-line-7 spec_sig was left untouched when zero spec_sig was written
    assert(ring[1234].spec_sig[0] == 0x1122334455667789ull);
    assert(ring[1234].spec_sig[1] == 0x9988776655443321ull);

    // Ring headroom guards
    assert(HasRingHeadroom(100, 100));
    assert(HasRingHeadroom(100 + CompactSlots - DefaultBypassRingMinFree - 1, 100));
    assert(!HasRingHeadroom(100 + CompactSlots - DefaultBypassRingMinFree, 100));
    assert(!HasRingHeadroom(50, 100)); // next < consumed rejected

    // known_sigs open-addressed cache: power-of-2 capacity (128), insert, lookup, dedup,
    // hash collisions, full-table termination, clear/invalidation, and concurrent access.
    using BbRenderBoundaryCore::StageNotReadyReason;
    static_assert(CompiledPlan::MaxKnownSigs == 128);
    vs_plan.safe_to_bypass = true;
    vs_plan.all_single_cand = true;
    assert(!vs_plan.HasKnownSig(0));
    assert(!vs_plan.AddKnownSig(0));
    assert(!vs_plan.HasKnownSig(0xabc1));
    assert(vs_plan.AddKnownSig(0xabc1));
    assert(vs_plan.AddKnownSig(0xabc1)); // dedup
    assert(vs_plan.HasKnownSig(0xabc1));
    for (std::uint64_t k = 2; k <= CompiledPlan::MaxKnownSigs; ++k) {
        assert(vs_plan.AddKnownSig(0xabc0 + k));
    }
    for (std::uint64_t k = 1; k <= CompiledPlan::MaxKnownSigs; ++k) {
        assert(vs_plan.HasKnownSig(0xabc0 + k));
    }
    assert(!vs_plan.AddKnownSig(0xdeadbeef)); // table full -> terminates and falls back cleanly
    assert(!vs_plan.HasKnownSig(0xdeadbeef));
    vs_plan.ClearKnownSigs();
    assert(!vs_plan.HasKnownSig(0xabc1));
    assert(vs_plan.AddKnownSig(0xabc1));

    // Forced hash-collision cluster: find keys that map to the same KnownSigSlot.
    vs_plan.ClearKnownSigs();
    const std::size_t target_slot = CompiledPlan::KnownSigSlot(0x1001);
    std::vector<std::uint64_t> colliding;
    for (std::uint64_t k = 1; colliding.size() < 8 && k < 100000; ++k) {
        if (CompiledPlan::KnownSigSlot(k) == target_slot) {
            colliding.push_back(k);
        }
    }
    assert(colliding.size() == 8);
    for (const std::uint64_t k : colliding) {
        assert(vs_plan.AddKnownSig(k));
    }
    for (const std::uint64_t k : colliding) {
        assert(vs_plan.HasKnownSig(k));
        assert(vs_plan.AddKnownSig(k)); // dedup inside collision chain
    }
    assert(!vs_plan.HasKnownSig(colliding.back() + 0x99999999ull));
    vs_plan.ClearKnownSigs();

    // Multi-threaded concurrency sanity: concurrent writers + readers on disjoint/overlapping keys.
    {
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t] {
                for (std::uint64_t i = 0; i < 32; ++i) {
                    const std::uint64_t sig = 0x50000ull + std::uint64_t(t) * 16ull + (i % 24ull);
                    (void)vs_plan.AddKnownSig(sig);
                    (void)vs_plan.HasKnownSig(sig);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        for (std::uint64_t i = 0; i < 16; ++i) {
            assert(vs_plan.HasKnownSig(0x50000ull + i));
        }
        vs_plan.ClearKnownSigs();
        assert(vs_plan.AddKnownSig(0xabc1));
    }

    // CheckStageBypass: every reject reason + eligible pass
    assert(CheckStageBypass(nullptr, snap, 0, 0xabc1, 100, 90, DefaultBypassCmdRoomBytes) ==
           BypassRejectReason::NoPlan);
    vs_plan.safe_to_bypass = false;
    assert(CheckStageBypass(&vs_plan, snap, 0, 0xabc1, 100, 90, DefaultBypassCmdRoomBytes) ==
           BypassRejectReason::UnsafePlan);
    vs_plan.safe_to_bypass = true;
    assert(CheckStageBypass(&vs_plan, snap, 0, 0x9999, 100, 90, DefaultBypassCmdRoomBytes) ==
           BypassRejectReason::UnseenSig);
    assert(CheckStageBypass(&vs_plan, snap, 0, 0, 100, 90, DefaultBypassCmdRoomBytes) ==
           BypassRejectReason::UnseenSig);
    assert(CheckStageBypass(&vs_plan, snap, 0, 0xabc1, CompactSlots, 0, DefaultBypassCmdRoomBytes) ==
           BypassRejectReason::RingFull);
    assert(CheckStageBypass(&vs_plan, snap, 0, 0xabc1, 100, 90, DefaultBypassCmdRoomBytes - 1) ==
           BypassRejectReason::NoCmdRoom);
    assert(CheckStageBypass(&vs_plan, snap, 0, 0xabc1, 100, 90, DefaultBypassCmdRoomBytes) ==
           BypassRejectReason::Eligible);

    // Null resource pointer or zero CB address rejects bypass with exact sub-reason
    StageNotReadyReason ready_reason = StageNotReadyReason::Ready;
    CompactFlatSnapshot null_tex_snap = snap;
    null_tex_snap.values[0] = 0;
    assert(!CompactStageReady(vs_plan, null_tex_snap, 0, &ready_reason));
    assert(ready_reason == StageNotReadyReason::TexNull);
    assert(CheckStageBypass(&vs_plan, null_tex_snap, 0, 0xabc1, 100, 90, DefaultBypassCmdRoomBytes,
                            &ready_reason) == BypassRejectReason::StageNotReady);
    assert(ready_reason == StageNotReadyReason::TexNull);
    CompactFlatSnapshot null_cb_snap = snap;
    null_cb_snap.values[2] = 0;
    assert(!CompactStageReady(vs_plan, null_cb_snap, 0, &ready_reason));
    assert(ready_reason == StageNotReadyReason::CbZero);

    // Multi-candidate stage readiness matches FillFromCompact agreement
    disagree_plan.safe_to_bypass = true;
    disagree_plan.all_single_cand = false;
    assert(disagree_plan.AddKnownSig(0xdef1));
    disagree_snap.values[1] = reinterpret_cast<std::uint64_t>(tex_obj_b);
    assert(!CompactStageReady(disagree_plan, disagree_snap, 0, &ready_reason));
    assert(ready_reason == StageNotReadyReason::TexDisagree);
    assert(CheckStageBypass(&disagree_plan, disagree_snap, 0, 0xdef1, 100, 90,
                            DefaultBypassCmdRoomBytes, &ready_reason) ==
           BypassRejectReason::StageNotReady);
    assert(ready_reason == StageNotReadyReason::TexDisagree);
    disagree_snap.values[1] = reinterpret_cast<std::uint64_t>(tex_obj_a);
    assert(CompactStageReady(disagree_plan, disagree_snap, 0, &ready_reason));
    assert(ready_reason == StageNotReadyReason::Ready);
    assert(CheckStageBypass(&disagree_plan, disagree_snap, 0, 0xdef1, 100, 90,
                            DefaultBypassCmdRoomBytes, &ready_reason) ==
           BypassRejectReason::Eligible);
    assert(ready_reason == StageNotReadyReason::Ready);

    // Batched thread-local key allocator (AllocateKey): contiguous batches + multi-thread uniqueness
    using BbRenderBoundaryCore::AllocateKey;
    using BbRenderBoundaryCore::KeyBatchSize;
    using BbRenderBoundaryCore::TlKeyRange;
    {
        std::atomic<std::uint64_t> global_next{1};
        TlKeyRange local{};
        for (std::uint64_t i = 0; i < KeyBatchSize * 3 + 5; ++i) {
            assert(AllocateKey(global_next, local) == 1 + i);
        }
        assert(global_next.load() == 1 + KeyBatchSize * 4);
    }
    // Stale thread-local batch must expire once global_next advances past MaxKeyLag
    {
        std::atomic<std::uint64_t> global_next{1};
        TlKeyRange local{};
        assert(AllocateKey(global_next, local) == 1);
        global_next.fetch_add(CompactSlots, std::memory_order_relaxed);
        const std::uint64_t fresh = AllocateKey(global_next, local);
        assert(fresh >= 1 + CompactSlots);
    }
    {
        constexpr int kThreads = 6;
        constexpr int kPerThread = 200;
        std::atomic<std::uint64_t> global_next{1};
        std::vector<std::uint64_t> all_keys(kThreads * kPerThread, 0);
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                TlKeyRange local{};
                for (int i = 0; i < kPerThread; ++i) {
                    const std::uint64_t k = AllocateKey(global_next, local);
                    all_keys[std::size_t(t * kPerThread + i)] = k;
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        std::sort(all_keys.begin(), all_keys.end());
        assert(all_keys.front() == 1);
        for (std::size_t i = 1; i < all_keys.size(); ++i) {
            assert(all_keys[i] > all_keys[i - 1]); // strictly unique
        }
        assert(global_next.load() > all_keys.back()); // strictly conservative for HasRingHeadroom
    }

    // FlatOverflowSlot compact 2-stage overflow ring
    using BbRenderBoundaryCore::FlatOverflowSlot;
    using BbRenderBoundaryCore::FlatOverflowStage;
    using BbRenderBoundaryCore::FlatOverflowStageView;
    using BbRenderBoundaryCore::MaxFlatCbs;
    using BbRenderBoundaryCore::MaxFlatSamplers;
    using BbRenderBoundaryCore::MaxFlatTextures;
    using BbRenderBoundaryCore::MaxFlatWritable;
    using BbRenderBoundaryCore::ReadFlatOverflow;
    using BbRenderBoundaryCore::WriteFlatOverflow;

    static_assert(sizeof(FlatOverflowSlot) == 2752u);
    static_assert(alignof(FlatOverflowSlot) == 64u);
    auto ovf_ring = std::make_unique<FlatOverflowSlot[]>(CompactSlots);

    std::uint64_t s0_samp[MaxFlatSamplers] = {};
    std::uint32_t s0_cbsz[MaxFlatCbs] = {};
    std::uint64_t s0_cbad[MaxFlatCbs] = {};
    std::uint64_t s0_tex[MaxFlatTextures] = {};
    s0_samp[0] = 0x101; s0_samp[15] = 0x110;
    s0_cbsz[0] = 64; s0_cbsz[13] = 128;
    s0_cbad[0] = 0x2000; s0_cbad[13] = 0x2d00;
    s0_tex[0] = 0x3000; s0_tex[1] = 0x3008; s0_tex[2] = 0x3010;
    const FlatOverflowStageView v0{s0_samp, s0_cbsz, s0_cbad, 3u, s0_tex};

    std::uint64_t s1_samp[MaxFlatSamplers] = {};
    std::uint32_t s1_cbsz[MaxFlatCbs] = {};
    std::uint64_t s1_cbad[MaxFlatCbs] = {};
    std::uint64_t s1_tex[MaxFlatTextures] = {};
    s1_samp[2] = 0x402;
    s1_cbsz[1] = 256;
    s1_cbad[1] = 0x5000;
    s1_tex[0] = 0x6000;
    const FlatOverflowStageView v1{s1_samp, s1_cbsz, s1_cbad, 1u, s1_tex};

    // Draw roundtrip (VS + PS; writable zeroed on read)
    assert(WriteFlatOverflow(ovf_ring.get(), 17, false, 0xaa00, &v0, 0xbb00, &v1, nullptr));
    bool out_compute = true;
    std::uint64_t out_shader[2] = {};
    std::uint64_t out_writable[MaxFlatWritable];
    std::fill_n(out_writable, MaxFlatWritable, 0xdeadull);
    std::uint32_t seen_tex[2] = {};
    std::uint64_t seen_samp0[2] = {};
    std::uint64_t seen_cbad[2] = {};
    std::uint32_t seen_cbsz[2] = {};
    auto apply_stage = [&](int idx, const FlatOverflowStage* st) {
        if (!st) {
            seen_tex[idx] = 999u;
            return;
        }
        seen_tex[idx] = st->textures;
        seen_samp0[idx] = idx == 0 ? st->sampler[0] : st->sampler[2];
        seen_cbad[idx] = idx == 0 ? st->cb_addr[13] : st->cb_addr[1];
        seen_cbsz[idx] = idx == 0 ? st->cb_size[13] : st->cb_size[1];
    };
    assert(ReadFlatOverflow(ovf_ring.get(), 17, out_compute, out_shader, apply_stage, out_writable));
    assert(!out_compute && out_shader[0] == 0xaa00 && out_shader[1] == 0xbb00);
    assert(seen_tex[0] == 3u && seen_tex[1] == 1u);
    assert(seen_samp0[0] == 0x101 && seen_samp0[1] == 0x402);
    assert(seen_cbad[0] == 0x2d00 && seen_cbad[1] == 0x5000);
    assert(seen_cbsz[0] == 128u && seen_cbsz[1] == 256u);
    for (std::uint64_t w : out_writable) assert(w == 0u);
    // Miss on wrong key
    assert(!ReadFlatOverflow(ovf_ring.get(), 18, out_compute, out_shader, apply_stage, out_writable));

    // Empty PS draw skips stage 1
    assert(WriteFlatOverflow(ovf_ring.get(), 19, false, 0xaa01, &v0, 0, &v1, nullptr));
    assert(ReadFlatOverflow(ovf_ring.get(), 19, out_compute, out_shader, apply_stage, out_writable));
    assert(!out_compute && out_shader[0] == 0xaa01 && out_shader[1] == 0 && seen_tex[0] == 3u && seen_tex[1] == 999u);

    // Compute roundtrip preserves writable[8]
    const std::uint64_t cs_writable[MaxFlatWritable] = {1, 2, 3, 4, 5, 6, 7, 8};
    assert(WriteFlatOverflow(ovf_ring.get(), 20, true, 0xcc00, &v0, 0xbb00, &v1, cs_writable));
    assert(ReadFlatOverflow(ovf_ring.get(), 20, out_compute, out_shader, apply_stage, out_writable));
    assert(out_compute && out_shader[0] == 0xcc00 && out_shader[1] == 0);
    for (std::uint32_t i = 0; i < MaxFlatWritable; ++i) assert(out_writable[i] == i + 1);

    // Odd sequence rejects both write and read
    ovf_ring[20].sequence.fetch_or(1u, std::memory_order_relaxed);
    assert(!WriteFlatOverflow(ovf_ring.get(), 20, true, 0xcc00, &v0, 0, nullptr, cs_writable));
    assert(!ReadFlatOverflow(ovf_ring.get(), 20, out_compute, out_shader, apply_stage, out_writable));
    ovf_ring[20].sequence.fetch_and(~1u, std::memory_order_relaxed);

    // Multi-producer CAS contention on shared slots + producer->consumer handoff (TSan-clean)
    {
        constexpr int kProducers = 6;
        constexpr int kItemsPerProducer = 64;
        std::atomic<std::uint64_t> global_next{1000};
        std::atomic<std::uint64_t> published_count{0};
        std::vector<std::uint64_t> published_keys(kProducers * kItemsPerProducer, 0);
        std::vector<std::thread> producers;
        for (int p = 0; p < kProducers; ++p) {
            producers.emplace_back([&, p] {
                TlKeyRange local{};
                for (int i = 0; i < kItemsPerProducer; ++i) {
                    const std::uint64_t k = AllocateKey(global_next, local);
                    CompactFlatSnapshot s = snap;
                    s.key = k;
                    s.spec_sig[0] = (i & 1) ? (0xabc000ull + k) : 0ull;
                    s.spec_sig[1] = 0;
                    assert(WriteCompactSlot(ring.get(), s));
                    if ((i % 4) == 0) {
                        assert(WriteFlatOverflow(ovf_ring.get(), k + CompactSlots, false, 0xaa00 + k,
                                                 &v0, 0xbb00 + k, &v1, nullptr));
                    }
                    published_keys[std::size_t(p * kItemsPerProducer + i)] = k;
                }
                published_count.fetch_add(kItemsPerProducer, std::memory_order_release);
            });
        }
        // Contending writers hitting the exact same slot (no two writers may race on payload)
        std::atomic<std::size_t> contested_ok{0};
        std::vector<std::thread> contenders;
        for (int c = 0; c < 4; ++c) {
            contenders.emplace_back([&, c] {
                for (int i = 0; i < 64; ++i) {
                    CompactFlatSnapshot s = snap;
                    s.key = 4096 + std::uint64_t(c) * CompactSlots; // same bucket!
                    s.plan_id[0] = std::uint64_t(c * 1000 + i);
                    if (WriteCompactSlot(ring.get(), s)) {
                        contested_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : producers) th.join();
        for (auto& th : contenders) th.join();
        assert(published_count.load(std::memory_order_acquire) == kProducers * kItemsPerProducer);
        assert(contested_ok.load() > 0);
        for (std::size_t i = 0; i < published_keys.size(); ++i) {
            const std::uint64_t k = published_keys[i];
            CompactFlatSnapshot out{};
            assert(ReadCompactSlot(ring.get(), k, out) == CompactReadResult::Hit);
            assert(out.key == k);
            if ((i % kItemsPerProducer) % 4 == 0) {
                assert(ReadFlatOverflow(ovf_ring.get(), k + CompactSlots, out_compute, out_shader,
                                        apply_stage, out_writable));
                assert(out_shader[0] == 0xaa00 + k && out_shader[1] == 0xbb00 + k);
            }
        }
    }

    std::puts("render-boundary-core test passed");
    return 0;
}
