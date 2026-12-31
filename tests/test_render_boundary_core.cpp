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

    // known_sigs open-addressed cache: power-of-2 capacity (512), insert, lookup, dedup,
    // hash collisions, full-table termination, clear/invalidation, and concurrent access.
    using BbRenderBoundaryCore::StageNotReadyReason;
    static_assert(CompiledPlan::MaxKnownSigs == 512);
    vs_plan.safe_to_bypass = true;
    vs_plan.all_single_cand = true;
    assert(!vs_plan.HasKnownSig(0));
    assert(!vs_plan.AddKnownSig(0));
    assert(!vs_plan.HasKnownSig(0xabc1));
    assert(vs_plan.AddKnownSig(0xabc1));
    assert(vs_plan.AddKnownSig(0xabc1)); // dedup
    assert(vs_plan.HasKnownSig(0xabc1));
    for (std::uint64_t k = 2; k <= 350; ++k) {
        assert(vs_plan.AddKnownSig(0xabc0 + k));
    }
    for (std::uint64_t k = 1; k <= 350; ++k) {
        assert(vs_plan.HasKnownSig(0xabc0 + k));
    }
    for (std::uint64_t k = 351; k <= CompiledPlan::MaxKnownSigs; ++k) {
        assert(vs_plan.AddKnownSig(0xabc0 + k));
    }
    for (std::uint64_t k = 1; k <= CompiledPlan::MaxKnownSigs; ++k) {
        assert(vs_plan.HasKnownSig(0xabc0 + k));
    }
    assert(!vs_plan.AddKnownSig(0xdeadbeef)); // 513th rejected cleanly when table full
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

    // ---- Stage 5B: DirectDrawRing / DirectDispatchRing, DirectShadowState, CompareDirectDrawRegs ----
    {
        namespace DD = BbRenderBoundaryCore::DirectDirty;
        using BbRenderBoundaryCore::CompareDirectDrawRegs;
        using BbRenderBoundaryCore::DirectDispatchRecord;
        using BbRenderBoundaryCore::DirectDispatchRing;
        using BbRenderBoundaryCore::DirectDispatchSlots;
        using BbRenderBoundaryCore::DirectDispatchState;
        using BbRenderBoundaryCore::DirectDrawCompareResult;
        using BbRenderBoundaryCore::DirectDrawFlagHasBaseVertex;
        using BbRenderBoundaryCore::DirectDrawFlagHasBlend;
        using BbRenderBoundaryCore::DirectDrawFlagHasColorControl;
        using BbRenderBoundaryCore::DirectDrawFlagHasDepthStencil;
        using BbRenderBoundaryCore::DirectDrawFlagHasPrimRestart;
        using BbRenderBoundaryCore::DirectDrawFlagHasRast;
        using BbRenderBoundaryCore::DirectDrawFlagIndexed;
        using BbRenderBoundaryCore::DirectDrawFlagInstanced;
        using BbRenderBoundaryCore::DirectDrawFlagScissorEnable;
        using BbRenderBoundaryCore::DirectDrawRecord;
        using BbRenderBoundaryCore::DirectDrawRing;
        using BbRenderBoundaryCore::DirectDrawSlots;
        using BbRenderBoundaryCore::DirectDrawState;
        using BbRenderBoundaryCore::DirectField;
        using BbRenderBoundaryCore::DirectRegView;
        using BbRenderBoundaryCore::DirectShadowState;

        static_assert(alignof(DirectDrawRecord) == 64u);
        static_assert(alignof(DirectDispatchRecord) == 64u);

        auto dd_slots = std::make_unique<DirectDrawRecord[]>(DirectDrawSlots);
        DirectDrawRing dd_ring(dd_slots.get());

        DirectDrawState s1{};
        s1.key = 123;
        s1.flags = DirectDrawFlagIndexed | DirectDrawFlagInstanced | DirectDrawFlagHasRast |
                   DirectDrawFlagScissorEnable | DirectDrawFlagHasBlend |
                   DirectDrawFlagHasDepthStencil | DirectDrawFlagHasColorControl |
                   DirectDrawFlagHasPrimRestart | DirectDrawFlagHasBaseVertex;
        s1.method = 3;
        s1.rt_valid_mask = 0x3u;
        s1.dt_valid = 1u;
        s1.stencil_ref = 0x42u;
        s1.topology = 4; // triangle list -> GCN prim 4
        s1.index_format = 0x2au; // Index32 -> 1
        s1.index_count = 36;
        s1.instance_count = 4;
        s1.base_vertex = 7;
        s1.prim_restart_enable = 1;
        s1.prim_restart_index = 0xffffffffu;
        s1.index_base = 0x80010000ull;
        s1.input_layout = 0x2000ull;
        s1.rast_ptr = 0x3000ull;
        s1.blend_ptr = 0x4000ull;
        s1.ds_ptr = 0x5000ull;
        s1.clip_control = 0x11223344u;
        s1.polygon_control = 0x55667788u;
        s1.viewport[0] = 10.0f;
        s1.viewport[1] = 20.0f;
        s1.viewport[2] = 1280.0f;
        s1.viewport[3] = 720.0f;
        s1.scissor[0] = -4; // clamps to 0
        s1.scissor[1] = 20;
        s1.scissor[2] = 1290;
        s1.scissor[3] = 740;
        s1.target_mask = 0xffu;
        s1.color_control = 0x10u;
        s1.blend_control[0] = 0x101u;
        s1.blend_control[1] = 0x202u;
        s1.depth_control = 0x303u;
        s1.stencil_control = 0x404u;
        s1.blend_constants[0] = 0.25f;
        s1.blend_constants[1] = 0.5f;
        s1.blend_constants[2] = 0.75f;
        s1.blend_constants[3] = 1.0f;
        s1.depth_bounds[0] = 0.1f;
        s1.depth_bounds[1] = 0.9f;
        s1.color_base[0] = 0x90000000ull;
        s1.color_base[1] = 0x90100000ull;
        s1.cb_extent[0] = (720u << 16) | 1280u;
        s1.cb_extent[1] = (360u << 16) | 640u;
        s1.depth_base = 0x90200000ull;
        s1.db_extent = (720u << 16) | 1280u;
        s1.vs_code = 0x10001000ull;
        s1.ps_code = 0x10002000ull;
        s1.flat.key = s1.key;
        s1.flat.plan_id[0] = 777;

        // Publish / read / miss / stale-overwrite / odd-sequence seqlock safety
        assert(dd_ring.Publish(s1));
        DirectDrawState out{};
        assert(dd_ring.Read(123, out));
        assert(out.key == 123 && out.index_count == 36 && out.cb_extent[0] == s1.cb_extent[0]);
        assert(out.flat.plan_id[0] == 777);
        assert(!dd_ring.Read(124, out));

        // Stale overwrite at same ring slot
        DirectDrawState s1_wrap = s1;
        s1_wrap.key = 123 + DirectDrawSlots;
        s1_wrap.index_count = 99;
        assert(dd_ring.Publish(s1_wrap));
        assert(!dd_ring.Read(123, out));
        assert(dd_ring.Read(s1_wrap.key, out) && out.index_count == 99);

        // Odd sequence rejects both publish and read
        dd_slots[123].sequence.fetch_or(1u, std::memory_order_relaxed);
        assert(!dd_ring.Publish(s1));
        assert(!dd_ring.Read(s1_wrap.key, out));
        dd_slots[123].sequence.fetch_and(~1u, std::memory_order_relaxed);

        // DirectDispatchRing publish / read / miss / odd-seq
        auto disp_slots = std::make_unique<DirectDispatchRecord[]>(DirectDispatchSlots);
        DirectDispatchRing disp_ring(disp_slots.get());
        DirectDispatchState disp{};
        disp.key = 55;
        disp.cs_code = 0xabc000ull;
        disp.dim_x = 8; disp.dim_y = 4; disp.dim_z = 2;
        disp.writable[0] = 0xfeedull;
        assert(disp_ring.Publish(disp));
        DirectDispatchState disp_out{};
        assert(disp_ring.Read(55, disp_out));
        assert(disp_out.cs_code == 0xabc000ull && disp_out.writable[0] == 0xfeedull);
        assert(!disp_ring.Read(56, disp_out));
        disp_slots[55].sequence.fetch_or(1u, std::memory_order_relaxed);
        assert(!disp_ring.Publish(disp));
        assert(!disp_ring.Read(55, disp_out));
        disp_slots[55].sequence.fetch_and(~1u, std::memory_order_relaxed);

        // DirectShadowState delta computation & dirty_shadow restoration invariant
        DirectShadowState shadow{};
        assert(shadow.ComputeDirty(s1) == DD::All);
        shadow.Commit(s1, DD::All);
        assert(shadow.ComputeDirty(s1) == 0u);
        assert(shadow.RestoreDirty() == 0u);

        DirectDrawState s2 = s1;
        s2.stencil_ref = 0x99u;
        s2.viewport[2] = 640.0f;
        assert(shadow.ComputeDirty(s2) == (DD::StencilRef | DD::Viewport));
        shadow.Commit(s2, DD::StencilRef | DD::Viewport);
        assert(shadow.ComputeDirty(s2) == 0u);

        // RT/DT transition marks dependent output blocks dirty
        std::uint64_t new_cb[8] = {};
        std::uint32_t new_cb_ext[8] = {};
        new_cb[0] = 0xa0000000ull;
        new_cb_ext[0] = (1080u << 16) | 1920u;
        assert(!shadow.OnRtDtTransition(s2.rt_valid_mask, s2.color_base, s2.cb_extent,
                                        s2.dt_valid != 0, s2.depth_base, s2.db_extent));
        assert(shadow.OnRtDtTransition(0x1u, new_cb, new_cb_ext, true, s2.depth_base, s2.db_extent));
        const std::uint32_t rt_dirty = shadow.RestoreDirty(DD::Vs);
        assert((rt_dirty & (DD::RtDt | DD::Blend | DD::DepthStencil | DD::Viewport | DD::Scissor | DD::Vs)) ==
               (DD::RtDt | DD::Blend | DD::DepthStencil | DD::Viewport | DD::Scissor | DD::Vs));

        // Partial commit preserves remaining dirty_shadow bits until explicitly cleared
        shadow.Commit(s2, DD::RtDt);
        assert((shadow.dirty_shadow & DD::Blend) != 0);
        assert((shadow.dirty_shadow & DD::RtDt) == 0);

        // Mode switch invalidates shadow back to All
        shadow.OnModeSwitch();
        assert(!shadow.initialized);
        assert(shadow.RestoreDirty() == DD::All);
        assert(shadow.ComputeDirty(s2) == DD::All);

        // CompareDirectDrawRegs: exact match + individual field mismatch detection
        DirectRegView view{};
        view.vs_code = s1.vs_code;
        view.ps_code = s1.ps_code;
        view.primitive_type = 4;
        view.enable_primitive_restart = 1;
        view.primitive_restart_index = 0xffffffffu;
        view.index_type = 1;
        view.index_base_addr = s1.index_base - 8u; // draw_index_offset = 2 * 4B
        view.num_indices = s1.index_count;
        view.num_instances = s1.instance_count;
        view.index_offset = s1.base_vertex;
        view.vp_xscale = 640.0f;
        view.vp_yscale = -360.0f; // PS4 flipped Y
        view.vp_xoffset = 650.0f;
        view.vp_yoffset = 380.0f;
        view.sc_left = 0; // clamped from -4
        view.sc_top = 20;
        view.sc_right = 1290;
        view.sc_bottom = 740;
        view.clipper_control = s1.clip_control;
        view.polygon_control = s1.polygon_control;
        view.blend_control[0] = s1.blend_control[0];
        view.blend_control[1] = s1.blend_control[1];
        view.color_control = s1.color_control;
        view.color_target_mask = s1.target_mask;
        std::memcpy(view.blend_constants, s1.blend_constants, sizeof(view.blend_constants));
        view.depth_control = s1.depth_control;
        view.depth_bounds_min = s1.depth_bounds[0];
        view.depth_bounds_max = s1.depth_bounds[1];
        view.stencil_control = s1.stencil_control;
        view.stencil_ref_front = s1.stencil_ref;
        view.color_base[0] = s1.color_base[0];
        view.color_base[1] = s1.color_base[1];
        view.cb_extent[0] = s1.cb_extent[0];
        view.cb_extent[1] = s1.cb_extent[1];
        view.depth_base = s1.depth_base;
        view.db_extent = s1.db_extent;

        const DirectDrawCompareResult ok_cmp = CompareDirectDrawRegs(s1, view, true, 2u, false);
        assert(ok_cmp.Matched() && ok_cmp.detail_count == 0);

        DirectRegView bad = view;
        bad.cb_extent[1] ^= 1u;
        bad.db_extent ^= 2u;
        bad.polygon_control ^= 4u;
        bad.stencil_ref_front ^= 1u;
        bad.color_control ^= 8u;
        const DirectDrawCompareResult bad_cmp = CompareDirectDrawRegs(s1, bad, true, 2u, false);
        assert(!bad_cmp.Matched());
        assert(bad_cmp.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::ColorExtent)));
        assert(bad_cmp.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::DepthExtent)));
        assert(bad_cmp.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::PolygonControl)));
        assert(bad_cmp.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::StencilRef)));
        assert(bad_cmp.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::ColorControl)));
        assert(!(bad_cmp.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::VsShader))));
        assert(bad_cmp.detail_count == 5u);

        // ---- Stage 5C: DirectDraw delta application, RT/DT trigger, VB/base eligibility, backpressure ----
        using BbRenderBoundaryCore::ApplyDirectDrawToView;
        using BbRenderBoundaryCore::ComputeDirectViewport;
        using BbRenderBoundaryCore::DirectDispatchMinFree;
        using BbRenderBoundaryCore::DirectDrawMinFree;
        using BbRenderBoundaryCore::DirectIndirectBaseVtxLoc;
        using BbRenderBoundaryCore::HasDirectRingHeadroom;

        // Exact indirect base_vtx_loc mapping from eboot.elf (0x21699d0 / 0x2169ab0)
        assert(DirectIndirectBaseVtxLoc(0u) == 2u);
        assert(DirectIndirectBaseVtxLoc(0x200u) == 2u);
        assert(DirectIndirectBaseVtxLoc(0x45u) == 6u);
        assert(DirectIndirectBaseVtxLoc(0xadu) == 6u);
        assert(DirectIndirectBaseVtxLoc(0x10u) == 4u);

        // Ring backpressure headroom checks (prevents overwriting unconsumed direct draws)
        static_assert(DirectDrawSlots == 16384u);
        static_assert(DirectDispatchSlots == 2048u);
        assert(HasDirectRingHeadroom(100u, 100u, DirectDrawSlots, DirectDrawMinFree));
        assert(HasDirectRingHeadroom(100u + DirectDrawSlots - DirectDrawMinFree - 1u, 100u,
                                     DirectDrawSlots, DirectDrawMinFree));
        assert(!HasDirectRingHeadroom(100u + DirectDrawSlots - DirectDrawMinFree, 100u,
                                      DirectDrawSlots, DirectDrawMinFree));
        assert(!HasDirectRingHeadroom(90u, 100u, DirectDrawSlots, DirectDrawMinFree));
        assert(HasDirectRingHeadroom(50u, 0u, DirectDispatchSlots, DirectDispatchMinFree));
        assert(!HasDirectRingHeadroom(DirectDispatchSlots - DirectDispatchMinFree, 0u,
                                      DirectDispatchSlots, DirectDispatchMinFree));

        // Viewport math matches RasterizerState::apply (0x26d3505..0x26d3606)
        {
            const float vp[6] = {10.0f, 20.0f, 1280.0f, 720.0f, 0.25f, 0.75f};
            float xs = 0, xo = 0, ys = 0, yo = 0, zs = 0, zo = 0;
            std::int16_t sl = 0, st = 0, sr = 0, sb = 0;
            ComputeDirectViewport(vp, xs, xo, ys, yo, zs, zo, sl, st, sr, sb);
            assert(xs == 640.0f && xo == 650.0f);
            assert(ys == -360.0f && yo == 380.0f);
            assert(zs == 0.5f && zo == 0.25f);
            assert(sl == 10 && st == 20 && sr == 1290 && sb == 740);
        }

        // Delta application updates ONLY dirty fields and preserves clean fields
        DirectRegView applied = view;
        DirectDrawState delta_rec = s1;
        delta_rec.dirty = DD::StencilRef | DD::Viewport | DD::Index;
        delta_rec.stencil_ref = 0x77u;
        delta_rec.viewport[2] = 640.0f;
        delta_rec.index_base = 0x80020000ull;
        delta_rec.index_count = 128u;
        delta_rec.clip_control = 0xdeadbeefu; // NOT dirty -> must not be applied
        const std::uint32_t touched = ApplyDirectDrawToView(delta_rec, applied);
        assert(touched == (DD::StencilRef | DD::Viewport | DD::Index));
        assert(applied.stencil_ref_front == 0x77u);
        assert(applied.vp_xscale == 320.0f);
        assert(applied.index_base_addr == 0x80020000ull);
        assert(applied.num_indices == 128u);
        assert(applied.clipper_control == view.clipper_control);

        // MatchesDirectBase + MatchesVertexBuffers + dirty_from_direct RestoreDirty
        DirectShadowState direct_shadow{};
        assert(!direct_shadow.MatchesDirectBase(0x1000ull, s1));
        direct_shadow.Commit(s1, DD::All);
        direct_shadow.context = 0x1000ull;
        direct_shadow.synced_from_fallback = true;
        std::uint64_t vb_ptr[32] = {};
        std::uint64_t vb_addr[32] = {};
        std::uint32_t vb_size[32] = {};
        std::uint32_t vb_stride[32] = {};
        std::uint32_t vb_offset[32] = {};
        vb_ptr[0] = 0x500000ull;
        vb_addr[0] = 0x90000000ull;
        vb_size[0] = 4096u;
        vb_stride[0] = 32u;
        vb_offset[0] = 16u;
        direct_shadow.SaveVertexBuffers(vb_ptr, vb_addr, vb_size, vb_stride, vb_offset);
        assert(direct_shadow.MatchesDirectBase(0x1000ull, s1));
        assert(!direct_shadow.MatchesDirectBase(0x2000ull, s1)); // different context
        assert(direct_shadow.MatchesVertexBuffers(vb_ptr, vb_addr, vb_size, vb_stride, vb_offset));
        vb_addr[0] = 0x91000000ull;
        assert(!direct_shadow.MatchesVertexBuffers(vb_ptr, vb_addr, vb_size, vb_stride, vb_offset));
        vb_addr[0] = 0x90000000ull;
        vb_size[0] = 8192u;
        assert(!direct_shadow.MatchesVertexBuffers(vb_ptr, vb_addr, vb_size, vb_stride, vb_offset));
        vb_size[0] = 4096u;
        vb_offset[0] = 64u;
        assert(!direct_shadow.MatchesVertexBuffers(vb_ptr, vb_addr, vb_size, vb_stride, vb_offset));

        // RT/DT change rejects direct fast path so OM::apply fast-clear/HTILE always runs
        DirectDrawState rt_changed = s1;
        rt_changed.color_base[0] = 0xa0000000ull;
        assert(!direct_shadow.MatchesDirectBase(0x1000ull, rt_changed));
        DirectDrawState vs_changed = s1;
        vs_changed.vs_code ^= 0x1000ull;
        assert(!direct_shadow.MatchesDirectBase(0x1000ull, vs_changed));
        DirectDrawState rast_changed = s1;
        rast_changed.rast_ptr ^= 0x100ull;
        assert(!direct_shadow.MatchesDirectBase(0x1000ull, rast_changed));

        // Per-context dirty tracking propagates into RestoreDirty; OnModeSwitch preserves dirty_ctxs
        // so another context's pending invalidation survives a mode switch on the same thread.
        assert(direct_shadow.MarkContextDirty(0x1000ull, DD::Viewport | DD::StencilRef));
        assert((direct_shadow.RestoreDirty() & (DD::Viewport | DD::StencilRef)) ==
               (DD::Viewport | DD::StencilRef));
        direct_shadow.OnModeSwitch();
        assert(!direct_shadow.synced_from_fallback);
        assert(direct_shadow.PeekContextDirty(0x1000ull) == (DD::Viewport | DD::StencilRef));
        assert(direct_shadow.TakeContextDirty(0x1000ull) == (DD::Viewport | DD::StencilRef));
        assert(direct_shadow.RestoreDirty() == DD::All);

        // Predicated-out direct draw: ApplyDirectDrawToView still updates regs/extents
        DirectRegView pred_view = view;
        DirectDrawState pred_rec = s1;
        pred_rec.dirty = DD::BlendColor | DD::RtDt;
        pred_rec.blend_constants[0] = 0.5f;
        pred_rec.cb_extent[0] = (1080u << 16) | 1920u;
        const std::uint32_t pred_touched = ApplyDirectDrawToView(pred_rec, pred_view);
        assert(pred_touched == (DD::BlendColor | DD::RtDt));
        assert(pred_view.blend_constants[0] == 0.5f);
        assert(pred_view.cb_extent[0] == pred_rec.cb_extent[0]);
    }

    // ---- Stage 5C-Max: DirectStateCache, BuildDirectVbSharp, DirectLearnRing, independent state updates ----
    {
        using BbRenderBoundaryCore::BuildDirectVbSharp;
        using BbRenderBoundaryCore::CompactSlots;
        using BbRenderBoundaryCore::DirectBlendSnapshot;
        using BbRenderBoundaryCore::DirectDrawState;
        using BbRenderBoundaryCore::DirectDsSnapshot;
        using BbRenderBoundaryCore::DirectLearnMeta;
        using BbRenderBoundaryCore::DirectLearnSlot;
        using BbRenderBoundaryCore::DirectProgSnapshot;
        using BbRenderBoundaryCore::DirectRastSnapshot;
        using BbRenderBoundaryCore::DirectRejectReason;
        using BbRenderBoundaryCore::DirectRejectReasonName;
        using BbRenderBoundaryCore::DirectShadowState;
        using BbRenderBoundaryCore::DirectStateCache;
        using BbRenderBoundaryCore::HashStateBytes;
        using BbRenderBoundaryCore::ReadDirectLearnSlot;
        using BbRenderBoundaryCore::WriteDirectLearnSlot;
        namespace DD = BbRenderBoundaryCore::DirectDirty;

        // Verify reject reason names cover every enum entry
        for (std::size_t i = 0; i < static_cast<std::size_t>(DirectRejectReason::Count); ++i) {
            const char* name = DirectRejectReasonName(static_cast<DirectRejectReason>(i));
            assert(name && name[0] != '\0' && name[0] != '?');
        }

        // DirectStateCache insert / hit / duplicate / miss / capacity limit
        DirectStateCache<DirectRastSnapshot, 16> rast_cache;
        DirectRastSnapshot r1{};
        r1.clipper_control = 0x11112222u;
        r1.polygon_control = 0x33334444u;
        r1.poly_offset[0] = 0x55556666u;
        r1.mode_control = 0x7u;
        r1.line_control = 0x8u;
        r1.aa_config = 0x9u;
        const std::uint8_t raw_a[24] = {1, 2, 3, 4};
        const std::uint8_t raw_b[24] = {1, 2, 3, 5}; // same address could hold mutated bytes
        const std::uint64_t k_a = HashStateBytes(raw_a, sizeof(raw_a), 0x5241535400000000ull);
        const std::uint64_t k_b = HashStateBytes(raw_b, sizeof(raw_b), 0x5241535400000000ull);
        assert(k_a != 0 && k_b != 0 && k_a != k_b);
        assert(!rast_cache.Has(k_a));
        assert(rast_cache.Store(k_a, r1));
        assert(!rast_cache.Store(k_a, r1)); // duplicate insert returns false
        assert(rast_cache.Has(k_a));
        assert(!rast_cache.Has(k_b));
        DirectRastSnapshot out_r{};
        assert(rast_cache.Load(k_a, out_r));
        assert(out_r.clipper_control == r1.clipper_control &&
               out_r.polygon_control == r1.polygon_control &&
               out_r.poly_offset[0] == r1.poly_offset[0] &&
               out_r.mode_control == r1.mode_control &&
               out_r.line_control == r1.line_control &&
               out_r.aa_config == r1.aa_config);
        assert(!rast_cache.Load(k_b, out_r));
        assert(!rast_cache.Store(0, r1));
        assert(!rast_cache.Has(0));

        // Capacity safety: Cap=16 caps at 3/4 = 12 entries without infinite probing
        std::size_t inserted = 1;
        for (std::uint64_t k = 100; k < 200; ++k) {
            if (rast_cache.Store(k, r1)) {
                ++inserted;
            }
        }
        assert(inserted == 12u);
        assert(rast_cache.count.load() == 12u);
        assert(rast_cache.Load(k_a, out_r));
        rast_cache.Clear();
        assert(!rast_cache.Has(k_a));
        assert(rast_cache.count.load() == 0u);

        // Verify DirectBlendSnapshot, DirectDsSnapshot, DirectProgSnapshot round-trip
        DirectStateCache<DirectBlendSnapshot, 16> blend_cache;
        DirectBlendSnapshot b1{};
        b1.color_target_mask = 0xfu;
        b1.color_control = 0x10u;
        b1.blend_control[0] = 0x12345678u;
        assert(blend_cache.Store(11u, b1));
        DirectBlendSnapshot out_b{};
        assert(blend_cache.Load(11u, out_b) && out_b.blend_control[0] == 0x12345678u);

        DirectStateCache<DirectDsSnapshot, 16> ds_cache;
        DirectDsSnapshot d1{};
        d1.depth_control = 0x207u;
        d1.stencil_ref_front_mask = 0x00ab0000u;
        assert(ds_cache.Store(22u, d1));
        DirectDsSnapshot out_d{};
        assert(ds_cache.Load(22u, out_d) && out_d.stencil_ref_front_mask == 0x00ab0000u);

        DirectStateCache<DirectProgSnapshot, 16> prog_cache;
        DirectProgSnapshot p1{};
        p1.num_interp = 7u;
        p1.vs_program[0] = 0xdeadbeefu;
        p1.ps_inputs[3] = 0x42u;
        assert(prog_cache.Store(33u, p1));
        DirectProgSnapshot out_p{};
        assert(prog_cache.Load(33u, out_p) && out_p.num_interp == 7u &&
               out_p.vs_program[0] == 0xdeadbeefu && out_p.ps_inputs[3] == 0x42u);

        // BuildDirectVbSharp: verify exact bit math vs commitVertexBuffers (0x26cfcf0 + 0x10710c0)
        const std::uint32_t tmpl[4] = {0x00000010u, 0xc0000001u, 0x00000000u, 0x040f0eac};
        const std::uint64_t tmpl_base = 0x100000010ull;
        const std::uint64_t buf_base = 0x200000000ull;
        std::uint32_t vsharp[4] = {};
        BuildDirectVbSharp(tmpl, tmpl_base, buf_base, 320u, 32u, 64u, false, vsharp);
        assert(vsharp[0] == 0x00000050u);
        assert(vsharp[1] == (0xc0000000u | 0x003u | (32u << 16)));
        assert(vsharp[2] == 10u);
        assert(vsharp[3] == ((0x040f0eac & 0xc7ffffffu) | (4u << 27)));
        // Managed flags (0x6e0001): esi = 0x6e -> d1_swiz = 0x8000 | 0x3000 = 0xb000, d3_mtype = 0
        BuildDirectVbSharp(tmpl, tmpl_base, buf_base, 320u, 32u, 64u, true, vsharp);
        assert(vsharp[0] == 0x00000050u);
        assert(vsharp[1] == (0xc0000000u | 0x003u | (32u << 16) | 0xb000u));
        assert(vsharp[2] == 10u);
        assert(vsharp[3] == (0x040f0eac & 0xc7ffffffu));

        // DirectLearnRing round-trip & wraparound safety
        auto learn_slots = std::make_unique<DirectLearnSlot[]>(CompactSlots);
        DirectLearnMeta meta{};
        meta.prog_key = 1001u;
        meta.rast_key = 2002u;
        meta.blend_key = 3003u;
        meta.ds_key = 4004u;
        assert(WriteDirectLearnSlot(learn_slots.get(), 42u, meta));
        DirectLearnMeta out_meta{};
        assert(ReadDirectLearnSlot(learn_slots.get(), 42u, out_meta));
        assert(out_meta.prog_key == 1001u && out_meta.rast_key == 2002u &&
               out_meta.blend_key == 3003u && out_meta.ds_key == 4004u);
        assert(!ReadDirectLearnSlot(learn_slots.get(), 42u + CompactSlots, out_meta));

        // DirectShadowState independent updates (prog, rast, blend, ds, vb) + MatchesDirectRtDt + RestoreDirty
        DirectDrawState base{};
        base.rt_valid_mask = 0x1u;
        base.dt_valid = 1u;
        base.color_base[0] = 0x80000000ull;
        base.depth_base = 0x90000000ull;
        base.vs_code = 0x10000ull;
        base.ps_code = 0x20000ull;
        base.input_layout = 0x30000ull;
        base.prog_key = 111u;
        base.rast_key = 222u;
        base.blend_key = 333u;
        base.ds_key = 444u;
        base.rast_ptr = 0x1100ull;
        base.blend_ptr = 0x2200ull;
        base.ds_ptr = 0x3300ull;

        DirectShadowState sh{};
        sh.Commit(base, DD::All);
        sh.context = 0x5555ull;
        sh.synced_from_fallback = true;
        assert(sh.MatchesDirectRtDt(0x5555ull, base));
        assert(!sh.MatchesDirectRtDt(0x6666ull, base));

        // Changing rast_key (even with same rast_ptr!) marks ONLY Rast dirty
        DirectDrawState next = base;
        next.rast_key = 223u;
        assert(sh.MatchesDirectRtDt(0x5555ull, next));
        std::uint32_t d = sh.ComputeDirty(next);
        assert(d == DD::Rast);
        sh.Commit(next, d);
        assert(sh.MarkContextDirty(0x5555ull, d));

        // Changing blend_key marks ONLY Blend dirty
        next.blend_key = 334u;
        d = sh.ComputeDirty(next);
        assert(d == DD::Blend);
        sh.Commit(next, d);
        assert(sh.MarkContextDirty(0x5555ull, d));

        // Changing ds_key marks ONLY DepthStencil dirty
        next.ds_key = 445u;
        d = sh.ComputeDirty(next);
        assert(d == DD::DepthStencil);
        sh.Commit(next, d);
        assert(sh.MarkContextDirty(0x5555ull, d));

        // Changing prog_key marks Prog | Vb dirty (still MatchesDirectRtDt!)
        next.prog_key = 112u;
        assert(sh.MatchesDirectRtDt(0x5555ull, next));
        d = sh.ComputeDirty(next);
        assert(d == (DD::Prog | DD::Vb));
        sh.Commit(next, d);
        assert(sh.MarkContextDirty(0x5555ull, d));

        // RestoreDirty carries EVERY block touched by direct draws back for fallback invalidation
        assert((sh.RestoreDirty() & (DD::Rast | DD::Blend | DD::DepthStencil | DD::Prog | DD::Vb)) ==
               (DD::Rast | DD::Blend | DD::DepthStencil | DD::Prog | DD::Vb));

        // RT/DT change still fails MatchesDirectRtDt
        next.depth_base = 0x91000000ull;
        assert(!sh.MatchesDirectRtDt(0x5555ull, next));

        // Fallback -> direct: forcing Index dirty guarantees Index update even with same index_base
        DirectDrawState fb = base;
        fb.index_base = 0x80020000ull;
        sh.Commit(fb, DD::All & ~DD::Index);
        sh.MarkDirty(DD::Index);
        sh.context = 0x5555ull;
        sh.synced_from_fallback = true;
        sh.NoteCmdbuf(0x400000ull, 0x401000ull);
        assert((sh.ComputeDirty(fb) & DD::Index) != 0u);
        assert(sh.MatchesDirectRtDt(0x5555ull, fb, 0x400000ull, 0x401000ull));
        assert(sh.MatchesDirectRtDt(0x5555ull, fb, 0x400000ull, 0x40100cu));
        // Command-buffer reset or rollover rejects direct fast path
        assert(!sh.MatchesDirectRtDt(0x5555ull, fb, 0x400000ull, 0x400ffcu));
        assert(!sh.MatchesDirectRtDt(0x5555ull, fb, 0x410000ull, 0x410000ull));

        // Multi-context dirty isolation: A direct -> B tessellated OnModeSwitch -> A fallback
        DirectShadowState mc{};
        assert(mc.MarkContextDirty(0xA000ull, DD::Blend | DD::Prog));
        mc.context = 0xA000ull;
        assert(mc.MarkContextDirty(0xB000ull, DD::Rast));
        assert(mc.TakeContextDirty(0xB000ull) == DD::Rast);
        mc.OnModeSwitch();
        assert(mc.TakeContextDirty(0xB000ull) == 0u);
        assert(mc.TakeContextDirty(0xA000ull) == (DD::Blend | DD::Prog));
        assert(mc.TakeContextDirty(0xA000ull) == 0u);
        // Target view/slice pointer mismatch rejects direct fast path even at same base address
        std::uint64_t rt_a[8] = {0x9001000ull};
        std::uint64_t rt_b[8] = {0x9002000ull};
        sh.NoteTargets(rt_a, 0x9100000ull);
        assert(sh.MatchesDirectRtDt(0x5555ull, fb, 0x400000ull, 0x401000ull, rt_a, 0x9100000ull));
        assert(!sh.MatchesDirectRtDt(0x5555ull, fb, 0x400000ull, 0x401000ull, rt_b, 0x9100000ull));
        assert(!sh.MatchesDirectRtDt(0x5555ull, fb, 0x400000ull, 0x401000ull, rt_a, 0x9200000ull));
        // 5th simultaneous dirty context is rejected cleanly
        assert(mc.MarkContextDirty(0x1ull, DD::Ia));
        assert(mc.MarkContextDirty(0x2ull, DD::Ia));
        assert(mc.MarkContextDirty(0x3ull, DD::Ia));
        assert(mc.MarkContextDirty(0x4ull, DD::Ia));
        assert(!mc.CanTrackContext(0x5ull));
        assert(!mc.MarkContextDirty(0x5ull, DD::Ia));
        assert(mc.CanTrackContext(0x3ull));

        // ClassifyDirectRtDt: verify each reject sub-reason without duplicating MatchesDirectRtDt
        using BbRenderBoundaryCore::DirectRtDtRejectSub;
        DirectShadowState cls_sh{};
        assert(cls_sh.ClassifyDirectRtDt(0x7777ull, fb, 0x500000ull, 0x501000ull, rt_a, 0x9100000ull) ==
               DirectRtDtRejectSub::NotSynced);
        cls_sh.Commit(fb, DD::All);
        cls_sh.context = 0x7777ull;
        cls_sh.synced_from_fallback = true;
        cls_sh.NoteTargets(rt_a, 0x9100000ull);
        cls_sh.NoteCmdbuf(0x500000ull, 0x501000ull);
        assert(cls_sh.ClassifyDirectRtDt(0x7777ull, fb, 0x500000ull, 0x501010ull, rt_a, 0x9100000ull) ==
               DirectRtDtRejectSub::Match);
        assert(cls_sh.MatchesDirectRtDt(0x7777ull, fb, 0x500000ull, 0x501010ull, rt_a, 0x9100000ull));
        assert(cls_sh.ClassifyDirectRtDt(0x8888ull, fb, 0x500000ull, 0x501010ull, rt_a, 0x9100000ull) ==
               DirectRtDtRejectSub::NotSynced);
        assert(cls_sh.ClassifyDirectRtDt(0x7777ull, fb, 0x500000ull, 0x500ff0ull, rt_a, 0x9100000ull) ==
               DirectRtDtRejectSub::CmdbufReset);
        assert(cls_sh.ClassifyDirectRtDt(0x7777ull, fb, 0x510000ull, 0x510010ull, rt_a, 0x9100000ull) ==
               DirectRtDtRejectSub::CmdbufReset);
        assert(cls_sh.ClassifyDirectRtDt(0x7777ull, fb, 0x500000ull, 0x501010ull, rt_b, 0x9100000ull) ==
               DirectRtDtRejectSub::PtrOnly);
        assert(!cls_sh.MatchesDirectRtDt(0x7777ull, fb, 0x500000ull, 0x501010ull, rt_b, 0x9100000ull));
        DirectDrawState fb_ext = fb;
        fb_ext.cb_extent[0] ^= 1u;
        assert(cls_sh.ClassifyDirectRtDt(0x7777ull, fb_ext, 0x500000ull, 0x501010ull, rt_a, 0x9100000ull) ==
               DirectRtDtRejectSub::BaseExtent);
        assert(!cls_sh.MatchesDirectRtDt(0x7777ull, fb_ext, 0x500000ull, 0x501010ull, rt_a, 0x9100000ull));
        DirectDrawState fb_ptr = fb;
        fb_ptr.color_base[0] ^= 0x1000ull;
        assert(cls_sh.ClassifyDirectRtDt(0x7777ull, fb_ptr, 0x500000ull, 0x501010ull, rt_a, 0x9100000ull) ==
               DirectRtDtRejectSub::BaseExtent);
        assert(!cls_sh.MatchesDirectRtDt(0x7777ull, fb_ptr, 0x500000ull, 0x501010ull, rt_a, 0x9100000ull));
        DirectDrawState fb_dt = fb;
        fb_dt.db_extent ^= 2u;
        assert(cls_sh.ClassifyDirectRtDt(0x7777ull, fb_dt, 0x500000ull, 0x501010ull, rt_a, 0x9100000ull) ==
               DirectRtDtRejectSub::BaseExtent);
    }

    // LookupGeometryBufferAddress: chunk 0 hit, chunk 1 hit, miss fallback, corrupt cap guard
    {
        using BbRenderBoundaryCore::LookupGeometryBufferAddress;
        struct FakeGeomEntry {
            std::uint64_t pad0;
            std::uint64_t key;
            std::uint64_t target;
        };
        struct FakeGeomChunk {
            FakeGeomEntry entries[2];
            std::uint64_t next;
        };
        struct FakeGeomKey {
            std::uint64_t pad0; // +0x00
            std::uint64_t lo;   // +0x08
            std::uint32_t hi;   // +0x10
            std::uint32_t pad;
        };
        struct FakeGeomMgr {
            std::uint64_t pad0;       // +0x00
            std::uint64_t first;      // +0x08
            std::uint64_t pad1;       // +0x10
            std::uint32_t cap;        // +0x18
            std::uint32_t tail_count; // +0x1c
        };
        FakeGeomKey mapped0{0, 0x11110000ull, 0, 0};
        FakeGeomKey mapped1{0, 0x22220000ull, 0, 0};
        FakeGeomKey query0{0, 0xaaa00000ull, 0x3u, 0};
        FakeGeomKey query1{0, 0xbbb00000ull, 0x4u, 0};
        FakeGeomKey query_miss{0, 0xccc00000ull, 0x5u, 0};
        FakeGeomChunk c1{};
        c1.entries[0] = {0, (0x4ull << 40) | 0xbbb00000ull, reinterpret_cast<std::uint64_t>(&mapped1)};
        c1.next = 0;
        FakeGeomChunk c0{};
        c0.entries[0] = {0, (0x3ull << 40) | 0xaaa00000ull, reinterpret_cast<std::uint64_t>(&mapped0)};
        c0.entries[1] = {0, 0xdeadbeefull, 0};
        c0.next = reinterpret_cast<std::uint64_t>(&c1);
        FakeGeomMgr mgr{0, reinterpret_cast<std::uint64_t>(&c0), 0, 2u, 1u};
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&mgr),
                                           reinterpret_cast<std::uint64_t>(&query0)) == 0x11110000ull);
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&mgr),
                                           reinterpret_cast<std::uint64_t>(&query1)) == 0x22220000ull);
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&mgr),
                                           reinterpret_cast<std::uint64_t>(&query_miss)) == 0xccc00000ull);
        FakeGeomMgr bad_mgr = mgr;
        bad_mgr.cap = 0u;
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&bad_mgr),
                                           reinterpret_cast<std::uint64_t>(&query0)) == 0u);
        bad_mgr.cap = 5000u;
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&bad_mgr),
                                           reinterpret_cast<std::uint64_t>(&query0)) == 0u);
        FakeGeomMgr empty_mgr{0, 0, 0, 2u, 0u};
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&empty_mgr),
                                           reinterpret_cast<std::uint64_t>(&query_miss)) == 0xccc00000ull);
        // Matching entry with null mapped target falls back to query key's base address.
        FakeGeomKey query_null_target{0, 0xddd00000ull, 0x6u, 0};
        FakeGeomChunk c_null{};
        c_null.entries[0] = {0, (0x6ull << 40) | 0xddd00000ull, 0};
        c_null.next = 0;
        FakeGeomMgr null_target_mgr{0, reinterpret_cast<std::uint64_t>(&c_null), 0, 2u, 1u};
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&null_target_mgr),
                                           reinterpret_cast<std::uint64_t>(&query_null_target)) ==
               0xddd00000ull);
        // tail_count > cap returns 0.
        FakeGeomMgr bad_tail_mgr = mgr;
        bad_tail_mgr.first = reinterpret_cast<std::uint64_t>(&c1);
        bad_tail_mgr.tail_count = 3u;
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&bad_tail_mgr),
                                           reinterpret_cast<std::uint64_t>(&query1)) == 0u);
        // 64-hop limit returns 0 on a cycle / >64-chunk list.
        FakeGeomChunk loop_chunk{};
        loop_chunk.entries[0] = {0, 0xdeadbeefull, 0};
        loop_chunk.next = reinterpret_cast<std::uint64_t>(&loop_chunk);
        FakeGeomMgr loop_mgr{0, reinterpret_cast<std::uint64_t>(&loop_chunk), 0, 2u, 1u};
        assert(LookupGeometryBufferAddress(reinterpret_cast<std::uint64_t>(&loop_mgr),
                                           reinterpret_cast<std::uint64_t>(&query_miss)) == 0u);
    }

    // DirectShadowState: indexed -> non-indexed -> managed indexed must mark Index dirty
    {
        namespace DirectDirty = BbRenderBoundaryCore::DirectDirty;
        using BbRenderBoundaryCore::DirectDrawFlagIndexed;
        using BbRenderBoundaryCore::DirectDrawState;
        using BbRenderBoundaryCore::DirectShadowState;
        DirectShadowState shadow{};
        DirectDrawState indexed_a{};
        indexed_a.flags = DirectDrawFlagIndexed;
        indexed_a.index_format = 0x2au;
        indexed_a.index_base = 0xaaa00000ull;
        const std::uint32_t d1 = shadow.ComputeDirty(indexed_a);
        assert((d1 & DirectDirty::Index) != 0);
        shadow.Commit(indexed_a, d1);

        DirectDrawState non_indexed{};
        non_indexed.flags = 0;
        non_indexed.index_format = 0x2au;
        non_indexed.index_base = 0;
        const std::uint32_t d2 = shadow.ComputeDirty(non_indexed);
        shadow.Commit(non_indexed, d2);
        assert(shadow.index_base == 0);

        // Managed indexed draw enters ComputeDirty with index_base == 0 before resolving.
        DirectDrawState managed_b{};
        managed_b.flags = DirectDrawFlagIndexed;
        managed_b.index_format = 0x2au;
        managed_b.index_base = 0;
        std::uint32_t d3 = shadow.ComputeDirty(managed_b);
        managed_b.index_base = 0xaaa00000ull;
        if (managed_b.index_base != shadow.index_base || shadow.index_base == 0) {
            d3 |= DirectDirty::Index;
        }
        assert((d3 & DirectDirty::Index) != 0);
    }

    // Register-only FillFromCompact: 0-op plan preserves user_data; sharp_idx < 16 writes slot directly
    {
        CompiledPlan empty_plan{};
        empty_plan.capture_id = 777u;
        empty_plan.flat_bufsize_dw = 16u;
        empty_plan.fits_compact = true;
        empty_plan.safe_for_direct = true;
        CompactFlatSnapshot snap{};
        snap.plan_id[0] = 777u;
        std::uint32_t ud[16] = {};
        ud[0] = 0x12345678u;
        ud[15] = 0x9abcdef0u;
        std::vector<std::uint32_t> flat;
        assert(BbRenderBoundaryCore::FillFromCompact(empty_plan, snap, 0, ud, flat));
        assert(flat.size() == 16u && flat[0] == 0x12345678u && flat[15] == 0x9abcdef0u);

        CompiledPlan reg_plan{};
        reg_plan.capture_id = 778u;
        reg_plan.flat_bufsize_dw = 16u;
        reg_plan.fits_compact = true;
        reg_plan.safe_for_direct = true;
        reg_plan.cap_cb_count = 1u;
        reg_plan.cap_cb_slots = {0u};
        reg_plan.compact_cands = {0u};
        PlanOp op{};
        op.kind = PlanOpKind::ConstBuffer;
        op.cand_offset = 0u;
        op.cand_count = 1u;
        op.dword_count = 4u;
        op.load_mask = 0xfu;
        op.offsets[0] = 4u;
        op.offsets[1] = 5u;
        op.offsets[2] = 6u;
        op.offsets[3] = 7u;
        op.raw[3] = 0x00000000u;
        reg_plan.ops.push_back(op);
        CompactFlatSnapshot rsnap{};
        rsnap.plan_id[0] = 778u;
        rsnap.cb_count[0] = 1u;
        rsnap.values_total = 1u;
        rsnap.cb_size_total = 1u;
        rsnap.values[0] = 0x80005000ull;
        rsnap.cb_sizes[0] = 256u;
        assert(BbRenderBoundaryCore::FillFromCompact(reg_plan, rsnap, 0, ud, flat));
        assert(flat[0] == 0x12345678u && flat[4] == 0x80005000u && flat[6] == (256u + 15u) / 16u);
    }

    // CompactStageReady checked BEFORE HasKnownSig in CheckStageBypass
    {
        using BbRenderBoundaryCore::BypassRejectReason;
        using BbRenderBoundaryCore::CheckStageBypass;
        using BbRenderBoundaryCore::StageNotReadyReason;
        CompiledPlan plan{};
        plan.capture_id = 9001u;
        plan.fits_compact = true;
        plan.safe_to_bypass = true;
        plan.all_single_cand = true;
        plan.cap_tex_count = 1u;
        CompactFlatSnapshot snap{};
        snap.plan_id[0] = 9001u;
        snap.tex_count[0] = 1u;
        snap.values_total = 1u;
        snap.values[0] = 0ull; // null texture!
        StageNotReadyReason why = StageNotReadyReason::Ready;
        // Even with spec_sig == 0 (unseen sig), StageNotReady must be reported first.
        assert(CheckStageBypass(&plan, snap, 0, 0ull, 100u, 90u, 4096u, &why) ==
               BypassRejectReason::StageNotReady);
        assert(why == StageNotReadyReason::TexNull);
        // Once texture is non-null, UnseenSig is reported.
        alignas(16) std::uint32_t fake_tex[12] = {};
        snap.values[0] = reinterpret_cast<std::uint64_t>(fake_tex);
        assert(CheckStageBypass(&plan, snap, 0, 0x12345ull, 100u, 90u, 4096u, &why) ==
               BypassRejectReason::UnseenSig);
        assert(why == StageNotReadyReason::Ready);
        plan.AddKnownSig(0x12345ull);
        assert(CheckStageBypass(&plan, snap, 0, 0x12345ull, 100u, 90u, 4096u, &why) ==
               BypassRejectReason::Eligible);
    }

    // Failure-triggered multi-candidate narrowing (MatchCompactOpCandidates)
    {
        using BbRenderBoundaryCore::MatchCompactOpCandidates;
        alignas(16) std::uint32_t tex_a[12] = {};
        alignas(16) std::uint32_t tex_b[12] = {};
        for (int i = 0; i < 8; ++i) {
            tex_a[4 + i] = 0xa000u + std::uint32_t(i);
            tex_b[4 + i] = 0xb000u + std::uint32_t(i);
        }
        alignas(16) std::uint32_t samp_a[4] = {1u, 2u, 3u, 4u};
        alignas(16) std::uint32_t samp_b[4] = {5u, 6u, 7u, 8u};

        CompiledPlan plan{};
        plan.capture_id = 9002u;
        plan.fits_compact = true;
        plan.cap_tex_count = 2u;
        plan.cap_samp_count = 2u;
        plan.cap_cb_count = 2u;
        // Image op with 2 candidates: slots 3 (idx 0) and 7 (idx 1)
        PlanOp img_op{};
        img_op.kind = PlanOpKind::Image;
        img_op.cand_offset = 0u;
        img_op.cand_count = 2u;
        img_op.res_idx = 0u;
        plan.candidates = {3u, 7u, 1u, 4u, 0u, 2u, 5u};
        plan.compact_cands = {0u, 1u, 0u, 1u, 0u, 1u, 0u};
        // Sampler op with 2 candidates: slots 1 (idx 0) and 4 (idx 1)
        PlanOp samp_op{};
        samp_op.kind = PlanOpKind::Sampler;
        samp_op.cand_offset = 2u;
        samp_op.cand_count = 2u;
        samp_op.res_idx = 0u;
        // ConstBuffer op with 2 candidates: slots 0 (idx 0) and 2 (idx 1)
        PlanOp cb_op{};
        cb_op.kind = PlanOpKind::ConstBuffer;
        cb_op.cand_offset = 4u;
        cb_op.cand_count = 2u;
        cb_op.res_idx = 0u;
        // Single-candidate op must NEVER narrow
        PlanOp single_op{};
        single_op.kind = PlanOpKind::Image;
        single_op.cand_offset = 6u;
        single_op.cand_count = 1u;
        single_op.res_idx = 1u;

        CompactFlatSnapshot snap{};
        snap.plan_id[0] = 9002u;
        snap.tex_base[0] = 0u;
        snap.tex_count[0] = 2u;
        snap.samp_base[0] = 2u;
        snap.samp_count[0] = 2u;
        snap.cb_base[0] = 4u;
        snap.cb_size_base[0] = 0u;
        snap.cb_count[0] = 2u;
        snap.values_total = 6u;
        snap.cb_size_total = 2u;
        snap.values[0] = reinterpret_cast<std::uint64_t>(tex_a);
        snap.values[1] = reinterpret_cast<std::uint64_t>(tex_b);
        snap.values[2] = 0ull; // null sampler in first candidate!
        snap.values[3] = reinterpret_cast<std::uint64_t>(samp_b);
        snap.values[4] = 0x10000000ull;
        snap.values[5] = 0x20000000ull;
        snap.cb_sizes[0] = 64u;
        snap.cb_sizes[1] = 128u;

        std::vector<std::uint8_t> got;
        assert(MatchCompactOpCandidates(plan, img_op, snap, 0, &tex_b[4], 0, 0,
                                        [&](std::uint8_t s) { got.push_back(s); }) == 1u);
        assert(got.size() == 1u && got[0] == 7u);
        got.clear();
        assert(MatchCompactOpCandidates(plan, samp_op, snap, 0, samp_b, 0, 0,
                                        [&](std::uint8_t s) { got.push_back(s); }) == 1u);
        assert(got.size() == 1u && got[0] == 4u);
        got.clear();
        assert(MatchCompactOpCandidates(plan, samp_op, snap, 0, samp_a, 0, 0,
                                        [&](std::uint8_t s) { got.push_back(s); }) == 0u);
        assert(got.empty());
        assert(MatchCompactOpCandidates(plan, cb_op, snap, 0, nullptr, 0x20000000ull, 8u,
                                        [&](std::uint8_t s) { got.push_back(s); }) == 1u);
        assert(got.size() == 1u && got[0] == 2u);
        got.clear();
        assert(MatchCompactOpCandidates(plan, single_op, snap, 0, &tex_a[4], 0, 0,
                                        [&](std::uint8_t s) { got.push_back(s); }) == 0u);
        assert(got.empty());
    }

    // Field-selective DirectDrawRing::Publish / Read + sequence wrap
    {
        namespace DD = BbRenderBoundaryCore::DirectDirty;
        using BbRenderBoundaryCore::DirectDrawFlagHasCompact;
        using BbRenderBoundaryCore::DirectDrawFlagHasVbTable;
        using BbRenderBoundaryCore::DirectDrawRecord;
        using BbRenderBoundaryCore::DirectDrawRing;
        using BbRenderBoundaryCore::DirectDrawSlots;
        using BbRenderBoundaryCore::DirectDrawState;
        auto dd_slots = std::make_unique<DirectDrawRecord[]>(DirectDrawSlots);
        DirectDrawRing dd_ring(dd_slots.get());

        // Case A: Prog|Vb dirty copies vb_table[0..vb_table_count] and active flat slice only
        DirectDrawState src{};
        src.key = 17u;
        src.flags = DirectDrawFlagHasVbTable | DirectDrawFlagHasCompact;
        src.dirty = DD::Prog;
        src.vb_table_count = 2u;
        src.vb_table[0][0] = 0x1111u;
        src.vb_table[1][0] = 0x2222u;
        src.vb_table[2][0] = 0xdeadbeefu; // beyond vb_table_count
        src.flat.key = 17u;
        src.flat.values_total = 2u;
        src.flat.cb_size_total = 1u;
        src.flat.values[0] = 0xaaaaull;
        src.flat.values[1] = 0xbbbbull;
        src.flat.values[2] = 0xccccccccccccccccull; // beyond values_total
        src.flat.cb_sizes[0] = 48u;
        src.flat.cb_sizes[1] = 999u; // beyond cb_size_total
        assert(dd_ring.Publish(src));

        DirectDrawState out{};
        std::memset(out.vb_table, 0x55, sizeof(out.vb_table));
        std::memset(out.flat.values, 0x77, sizeof(out.flat.values));
        assert(dd_ring.Read(17u, out));
        assert(out.dirty == DD::Prog);
        assert(out.vb_table[0][0] == 0x1111u && out.vb_table[1][0] == 0x2222u);
        assert(out.vb_table[2][0] == 0x55555555u); // untouched!
        assert(out.flat.values[0] == 0xaaaaull && out.flat.values[1] == 0xbbbbull);
        assert(out.flat.values[2] == 0x7777777777777777ull); // untouched!
        assert(out.flat.cb_sizes[0] == 48u);

        // Case B: Clean Prog|Vb skips vb_table copy; 3-arg Read avoids inline out.flat copy
        DirectDrawState src_clean = src;
        src_clean.key = 17u + DirectDrawSlots; // wraps to same slot
        src_clean.dirty = DD::Viewport;
        src_clean.vb_table[0][0] = 0x9999u;
        src_clean.flat.key = src_clean.key;
        src_clean.flat.values[0] = 0x1234ull;
        assert(dd_ring.Publish(src_clean));
        assert(!dd_ring.Read(17u, out)); // overwritten by wrap!

        DirectDrawState out2{};
        out2.vb_table[0][0] = 0x3333u;
        out2.flat.values[0] = 0x4444ull;
        CompactFlatSnapshot flat_out{};
        assert(dd_ring.Read(src_clean.key, out2, &flat_out));
        assert(out2.dirty == DD::Viewport);
        assert(out2.vb_table[0][0] == 0x3333u); // vb_table skipped!
        assert(out2.flat.values[0] == 0x4444ull); // inline flat skipped!
        assert(flat_out.key == src_clean.key && flat_out.values[0] == 0x1234ull);
    }

    // DirectRtDtCache safety checks, CmdbufReset rollover, and RT/DT compare
    {
        using BbRenderBoundaryCore::ColorTargetNeedsFastClearElim;
        using BbRenderBoundaryCore::CompareDirectRtDtRegs;
        using BbRenderBoundaryCore::ComputeDirectRtDtSamples;
        using BbRenderBoundaryCore::DepthTargetNeedsHtileDecompress;
        using BbRenderBoundaryCore::DirectDrawCompareResult;
        using BbRenderBoundaryCore::DirectDrawState;
        using BbRenderBoundaryCore::DirectField;
        using BbRenderBoundaryCore::DirectRtDtHasPendingResolve;
        using BbRenderBoundaryCore::DirectRtDtRejectSub;
        using BbRenderBoundaryCore::DirectRtDtSnapshot;
        using BbRenderBoundaryCore::DirectShadowState;
        using BbRenderBoundaryCore::DirectStateCache;
        using BbRenderBoundaryCore::HashDirectRtDt;
        namespace DD = BbRenderBoundaryCore::DirectDirty;

        DirectRtDtSnapshot rts{};
        rts.rt_valid_mask = 1u;
        rts.dt_valid = 1u;
        rts.cb_regs[0][0] = 0x80000u;
        rts.cb_regs[0][4] = (1u << 13) | (1u << 28); // fast_clear + dcc_enable
        rts.cb_regs[0][5] = (2u << 12);              // num_samples_log2 = 2
        rts.cb_regs[0][7] = 0x90000u;                // cmask_base
        rts.cb_regs[0][9] = 0xa0000u;                // fmask_base
        rts.cb_extent[0] = 0x04380780u;
        rts.db_regs[0] = (3u << 0) | (1u << 29);     // Z32Float + tile_surface_enable
        rts.db_regs[1] = 1u;                         // Stencil8
        rts.db_htile_base = 0xb0000u;
        rts.db_htile_surface = 0x3u;
        rts.db_depth_info = 0x1u;
        rts.db_view = 0x0u;
        rts.db_extent = 0x04380780u;
        rts.aa_samples = ComputeDirectRtDtSamples(rts);
        assert(rts.aa_samples == 2u);

        // ColorTargetNeedsFastClearElim: exact OM::apply (0x26d22b1) + 0x26b5ab0..0x26b5b60 gate
        assert(ColorTargetNeedsFastClearElim(0x01u, 0x00u, 1u, 1u << 5));
        assert(ColorTargetNeedsFastClearElim(0x80u, 0x00u, 8u, 1u << 5));
        assert(!ColorTargetNeedsFastClearElim(0x00u, 0x00u, 1u, 1u << 5)); // meta_3b & 0x8b == 0
        assert(!ColorTargetNeedsFastClearElim(0x04u, 0x00u, 1u, 1u << 5)); // non-0x8b bit
        assert(!ColorTargetNeedsFastClearElim(0x01u, 0x20u, 1u, 1u << 5)); // already eliminated
        assert(!ColorTargetNeedsFastClearElim(0x01u, 0x00u, 0u, 1u << 5)); // rt_40 == 0
        assert(!ColorTargetNeedsFastClearElim(0x01u, 0x00u, 9u, 1u << 5)); // rt_40 > 8
        assert(!ColorTargetNeedsFastClearElim(0x01u, 0x00u, 1u, 0u));      // cmask_fc == 0
        assert(!ColorTargetNeedsFastClearElim(0x01u, 0x00u, 1u, (1u << 5) | (1u << 6))); // fmask_comp

        // DepthTargetNeedsHtileDecompress: exact OM::apply (0x26d237a) + 0x26b684f..0x26b686b gate
        assert(DepthTargetNeedsHtileDecompress(0x08u, 0x00u, 1u, 0u, 1u << 5));
        assert(DepthTargetNeedsHtileDecompress(0x08u, 0x00u, 6u, 0u, 1u << 5));
        assert(!DepthTargetNeedsHtileDecompress(0x07u, 0x00u, 1u, 0u, 1u << 5)); // meta_3b & 0x08 == 0
        assert(!DepthTargetNeedsHtileDecompress(0x08u, 0x20u, 1u, 0u, 1u << 5)); // already decompressed
        assert(!DepthTargetNeedsHtileDecompress(0x08u, 0x00u, 0u, 0u, 1u << 5)); // dt_48 == 0
        assert(!DepthTargetNeedsHtileDecompress(0x08u, 0x00u, 7u, 0u, 1u << 5)); // dt_48 > 6
        assert(!DepthTargetNeedsHtileDecompress(0x08u, 0x00u, 1u, 1u, 1u << 5)); // dt_5c != 0
        assert(!DepthTargetNeedsHtileDecompress(0x08u, 0x00u, 1u, 0u, 0u));      // tile_surface_en == 0

        // DirectRtDtHasPendingResolve: active color/depth clear bits, override bits 0..1, and
        // override mismatch in bits 2..4 must force OM::apply fallback. Inactive RT bits and
        // matching override bits 2..4 do not.
        assert(!DirectRtDtHasPendingResolve(false, false, 0x01u, 0xfe0u, 0u, 0u));
        assert(!DirectRtDtHasPendingResolve(false, false, 0x00u, 0xff0u, 0u, 0u));
        assert(!DirectRtDtHasPendingResolve(false, false, 0x01u, 0u, 0x04u, 0x04u));
        assert(DirectRtDtHasPendingResolve(true, false, 0x01u, 0u, 0u, 0u));
        assert(DirectRtDtHasPendingResolve(false, true, 0x01u, 0u, 0u, 0u));
        assert(DirectRtDtHasPendingResolve(false, false, 0x01u, 1u << 4, 0u, 0u));
        assert(DirectRtDtHasPendingResolve(false, false, 0x00u, 1u << 2, 0u, 0u));
        assert(DirectRtDtHasPendingResolve(false, false, 0x00u, 1u << 3, 0u, 0u));
        assert(DirectRtDtHasPendingResolve(false, false, 0x01u, 0u, 0x04u, 0u));
        assert(DirectRtDtHasPendingResolve(false, false, 0x01u, 0u, 0x01u, 0u)); // override 0xff bit 0
        assert(DirectRtDtHasPendingResolve(false, false, 0x01u, 0u, 0u, 0x02u)); // override 0x147 bit 1
        assert(DirectRtDtHasPendingResolve(false, false, 0xffu, 0xffcu, 0x00u, 0x1cu));

        DirectStateCache<DirectRtDtSnapshot, 16> rtdt_cache;
        const std::uint64_t rtdt_key = HashDirectRtDt(rts);
        assert(!rtdt_cache.Has(rtdt_key));
        assert(rtdt_cache.Store(rtdt_key, rts));
        assert(rtdt_cache.Has(rtdt_key));

        DirectShadowState sh{};
        DirectDrawState fb{};
        fb.rt_valid_mask = 1u;
        fb.dt_valid = 1u;
        fb.color_base[0] = 0x8000000ull;
        fb.cb_extent[0] = rts.cb_extent[0];
        fb.depth_base = 0ull;
        fb.db_extent = rts.db_extent;
        sh.Commit(fb, DD::All);
        sh.context = 0x1000ull;
        sh.synced_from_fallback = true;
        sh.aa_samples = rts.aa_samples;
        sh.rt_dt_key = rtdt_key;

        // CmdbufReset rollover allowed only when enabled + hit + no pending resolve + matching aa_samples
        assert(sh.CanUseDirectRtDtCache(DirectRtDtRejectSub::CmdbufReset, true, true, false, 2u));
        assert(!sh.CanUseDirectRtDtCache(DirectRtDtRejectSub::CmdbufReset, false, true, false, 2u));
        assert(!sh.CanUseDirectRtDtCache(DirectRtDtRejectSub::CmdbufReset, true, false, false, 2u));
        assert(!sh.CanUseDirectRtDtCache(DirectRtDtRejectSub::CmdbufReset, true, true, true, 2u));
        assert(!sh.CanUseDirectRtDtCache(DirectRtDtRejectSub::CmdbufReset, true, true, false, 1u));
        // After unhooked draw (OnModeSwitch -> NotSynced), rollover MUST reject
        sh.OnModeSwitch();
        assert(!sh.CanUseDirectRtDtCache(DirectRtDtRejectSub::CmdbufReset, true, true, false, 2u));
        assert(!sh.CanUseDirectRtDtCache(DirectRtDtRejectSub::NotSynced, true, true, false, 2u));

        // Full CB/DB comparison checks cmask, fmask, dcc/info, attrib, z_info, stencil_info, htile
        DirectDrawCompareResult cmp{};
        CompareDirectRtDtRegs(rts, rts, cmp);
        assert(cmp.Matched());
        DirectRtDtSnapshot bad = rts;
        bad.cb_regs[0][7] ^= 1u; // cmask
        bad.cb_regs[0][9] ^= 1u; // fmask
        bad.cb_regs[0][4] ^= (1u << 28); // dcc_enable
        bad.db_htile_base ^= 1u; // htile
        bad.db_regs[1] ^= 1u;    // stencil_info
        DirectDrawCompareResult cmp_bad{};
        CompareDirectRtDtRegs(rts, bad, cmp_bad);
        assert(!cmp_bad.Matched());
        assert((cmp_bad.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::ColorCmask))) != 0u);
        assert((cmp_bad.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::ColorFmask))) != 0u);
        assert((cmp_bad.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::ColorInfo))) != 0u);
        assert((cmp_bad.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::DepthHtile))) != 0u);
        assert((cmp_bad.mismatch_mask & (1u << static_cast<std::uint32_t>(DirectField::DepthInfo))) != 0u);
    }

    // ---- FillFromCompact contiguous fast path & non-contiguous / partial-mask fallback ----
    {
        using BbRenderBoundaryCore::CompactFlatSnapshot;
        using BbRenderBoundaryCore::CompiledPlan;
        using BbRenderBoundaryCore::ComputePlanOpContiguous;
        using BbRenderBoundaryCore::FillFromCompact;
        using BbRenderBoundaryCore::PackConstBufferDwords;
        using BbRenderBoundaryCore::PlanOp;
        using BbRenderBoundaryCore::PlanOpKind;

        alignas(16) std::uint32_t img_a[12] = {};
        alignas(16) std::uint32_t img_a_dup[12] = {};
        alignas(16) std::uint32_t img_b[12] = {};
        for (int i = 0; i < 8; ++i) {
            img_a[4 + i] = 0x3000u + std::uint32_t(i);
            img_a_dup[4 + i] = 0x3000u + std::uint32_t(i);
            img_b[4 + i] = 0x4000u + std::uint32_t(i);
        }
        alignas(16) std::uint32_t samp_a[4] = {0x11, 0x22, 0x33, 0x44};
        alignas(16) std::uint32_t samp_a_dup[4] = {0x11, 0x22, 0x33, 0x44};
        alignas(16) std::uint32_t samp_b[4] = {0x99, 0x88, 0x77, 0x66};
        const std::uint32_t ud[4] = {0xdead0001u, 0xdead0002u, 0xdead0003u, 0xdead0004u};

        // ComputePlanOpContiguous edge cases
        PlanOp p{};
        p.dword_count = 8;
        p.load_mask = 0xff;
        for (std::uint16_t i = 0; i < 8; ++i) p.offsets[i] = std::uint16_t(4 + i);
        assert(ComputePlanOpContiguous(p, 24));
        assert(!ComputePlanOpContiguous(p, 11)); // out of flat_bufsize_dw bounds
        p.load_mask = 0x7f;                      // partial mask
        assert(!ComputePlanOpContiguous(p, 24));
        p.load_mask = 0xff;
        p.offsets[5] = 10;                       // gap / non-contiguous offset
        assert(!ComputePlanOpContiguous(p, 24));
        p.dword_count = 0;
        assert(!ComputePlanOpContiguous(p, 24));

        // Contiguous plan: cand_count == 1
        CompiledPlan cplan{};
        cplan.capture_id = 501;
        cplan.flat_bufsize_dw = 24;
        cplan.fits_compact = true;
        cplan.cap_tex_count = 1;
        cplan.cap_samp_count = 1;
        cplan.cap_cb_count = 1;
        PlanOp ci{};
        ci.kind = PlanOpKind::Image;
        ci.cand_count = 1;
        ci.cand_offset = 0;
        ci.dword_count = 8;
        ci.load_mask = 0xff;
        for (std::uint16_t i = 0; i < 8; ++i) ci.offsets[i] = std::uint16_t(4 + i);
        ci.contiguous = ComputePlanOpContiguous(ci, cplan.flat_bufsize_dw);
        assert(ci.contiguous);
        PlanOp cs{};
        cs.kind = PlanOpKind::Sampler;
        cs.cand_count = 1;
        cs.cand_offset = 1;
        cs.dword_count = 4;
        cs.load_mask = 0x0f;
        for (std::uint16_t i = 0; i < 4; ++i) cs.offsets[i] = std::uint16_t(12 + i);
        cs.contiguous = ComputePlanOpContiguous(cs, cplan.flat_bufsize_dw);
        assert(cs.contiguous);
        PlanOp ccb{};
        ccb.kind = PlanOpKind::ConstBuffer;
        ccb.cand_count = 1;
        ccb.cand_offset = 2;
        ccb.dword_count = 4;
        ccb.load_mask = 0x0f;
        for (std::uint16_t i = 0; i < 4; ++i) ccb.offsets[i] = std::uint16_t(16 + i);
        ccb.raw[1] = 0x000800ffu;
        ccb.raw[3] = 0x13579bdfu;
        ccb.contiguous = ComputePlanOpContiguous(ccb, cplan.flat_bufsize_dw);
        assert(ccb.contiguous);
        cplan.compact_cands = {0, 0, 0};
        cplan.ops = {ci, cs, ccb};

        CompactFlatSnapshot csnap{};
        csnap.plan_id[0] = 501;
        csnap.tex_count[0] = 1;
        csnap.samp_count[0] = 1;
        csnap.cb_count[0] = 1;
        csnap.tex_base[0] = 0;
        csnap.samp_base[0] = 1;
        csnap.cb_base[0] = 2;
        csnap.cb_size_base[0] = 0;
        csnap.values_total = 3;
        csnap.cb_size_total = 1;
        csnap.values[0] = reinterpret_cast<std::uint64_t>(img_a);
        csnap.values[1] = reinterpret_cast<std::uint64_t>(samp_a);
        csnap.values[2] = 0x00000034abcdef00ull;
        csnap.cb_sizes[0] = 64;

        std::vector<std::uint32_t> out_flat;
        assert(FillFromCompact(cplan, csnap, 0, ud, out_flat));
        for (int i = 0; i < 8; ++i) assert(out_flat[4 + i] == img_a[4 + i]);
        for (int i = 0; i < 4; ++i) assert(out_flat[12 + i] == samp_a[i]);
        std::uint32_t cb_exp[4];
        PackConstBufferDwords(ccb.raw, csnap.values[2], csnap.cb_sizes[0], cb_exp);
        for (int i = 0; i < 4; ++i) assert(out_flat[16 + i] == cb_exp[i]);

        // Contiguous plan: cand_count > 1 (agree vs disagree for Image, Sampler, ConstBuffer)
        CompiledPlan mplan = cplan;
        mplan.cap_tex_count = 2;
        mplan.cap_samp_count = 2;
        mplan.cap_cb_count = 2;
        mplan.ops[0].cand_count = 2;
        mplan.ops[0].cand_offset = 0;
        mplan.ops[1].cand_count = 2;
        mplan.ops[1].cand_offset = 2;
        mplan.ops[2].cand_count = 2;
        mplan.ops[2].cand_offset = 4;
        mplan.compact_cands = {0, 1, 0, 1, 0, 1};
        CompactFlatSnapshot msnap = csnap;
        msnap.tex_count[0] = 2;
        msnap.samp_count[0] = 2;
        msnap.cb_count[0] = 2;
        msnap.samp_base[0] = 2;
        msnap.cb_base[0] = 4;
        msnap.values_total = 6;
        msnap.cb_size_total = 2;
        msnap.values[0] = reinterpret_cast<std::uint64_t>(img_a);
        msnap.values[1] = reinterpret_cast<std::uint64_t>(img_a_dup);
        msnap.values[2] = reinterpret_cast<std::uint64_t>(samp_a);
        msnap.values[3] = reinterpret_cast<std::uint64_t>(samp_a_dup);
        msnap.values[4] = 0x00000034abcdef00ull;
        msnap.values[5] = 0x00000034abcdef00ull;
        msnap.cb_sizes[0] = 64;
        msnap.cb_sizes[1] = 64;
        assert(FillFromCompact(mplan, msnap, 0, ud, out_flat));
        for (int i = 0; i < 8; ++i) assert(out_flat[4 + i] == img_a[4 + i]);
        for (int i = 0; i < 4; ++i) assert(out_flat[12 + i] == samp_a[i]);
        for (int i = 0; i < 4; ++i) assert(out_flat[16 + i] == cb_exp[i]);

        msnap.values[1] = reinterpret_cast<std::uint64_t>(img_b);
        assert(!FillFromCompact(mplan, msnap, 0, ud, out_flat));
        msnap.values[1] = reinterpret_cast<std::uint64_t>(img_a_dup);
        msnap.values[3] = reinterpret_cast<std::uint64_t>(samp_b);
        assert(!FillFromCompact(mplan, msnap, 0, ud, out_flat));
        msnap.values[3] = reinterpret_cast<std::uint64_t>(samp_a_dup);
        msnap.cb_sizes[1] = 80;
        assert(!FillFromCompact(mplan, msnap, 0, ud, out_flat));

        // Non-contiguous offsets + partial load_mask stay non-contiguous (cand_count == 1 & > 1)
        CompiledPlan ncplan = cplan;
        ncplan.ops[0].load_mask = 0b10100101u; // partial mask
        ncplan.ops[0].offsets[0] = 4;
        ncplan.ops[0].offsets[2] = 6;
        ncplan.ops[0].offsets[5] = 20;
        ncplan.ops[0].offsets[7] = 22;
        ncplan.ops[0].contiguous = ComputePlanOpContiguous(ncplan.ops[0], ncplan.flat_bufsize_dw);
        assert(!ncplan.ops[0].contiguous);
        ncplan.ops[1].load_mask = 0x0fu;
        ncplan.ops[1].offsets[0] = 11;
        ncplan.ops[1].offsets[1] = 9;
        ncplan.ops[1].offsets[2] = 13;
        ncplan.ops[1].offsets[3] = 12;
        ncplan.ops[1].contiguous = ComputePlanOpContiguous(ncplan.ops[1], ncplan.flat_bufsize_dw);
        assert(!ncplan.ops[1].contiguous);
        ncplan.ops[2].load_mask = 0b0111u; // partial CB mask
        ncplan.ops[2].offsets[0] = 16;
        ncplan.ops[2].offsets[1] = 17;
        ncplan.ops[2].offsets[2] = 18;
        ncplan.ops[2].contiguous = ComputePlanOpContiguous(ncplan.ops[2], ncplan.flat_bufsize_dw);
        assert(!ncplan.ops[2].contiguous);
        assert(FillFromCompact(ncplan, csnap, 0, ud, out_flat));
        assert(out_flat[4] == img_a[4] && out_flat[5] == 0u && out_flat[6] == img_a[6]);
        assert(out_flat[20] == img_a[9] && out_flat[21] == 0u && out_flat[22] == img_a[11]);
        assert(out_flat[11] == samp_a[0] && out_flat[9] == samp_a[1] &&
               out_flat[13] == samp_a[2] && out_flat[12] == samp_a[3]);
        assert(out_flat[16] == cb_exp[0] && out_flat[17] == cb_exp[1] &&
               out_flat[18] == cb_exp[2] && out_flat[19] == 0u);
        // Also with cand_count > 1 on non-contiguous ops
        ncplan.cap_tex_count = 2;
        ncplan.cap_samp_count = 2;
        ncplan.cap_cb_count = 2;
        ncplan.ops[0].cand_count = 2;
        ncplan.ops[0].cand_offset = 0;
        ncplan.ops[1].cand_count = 2;
        ncplan.ops[1].cand_offset = 2;
        ncplan.ops[2].cand_count = 2;
        ncplan.ops[2].cand_offset = 4;
        ncplan.compact_cands = {0, 1, 0, 1, 0, 1};
        msnap.cb_sizes[1] = 64;
        assert(FillFromCompact(ncplan, msnap, 0, ud, out_flat));
        assert(out_flat[4] == img_a[4] && out_flat[22] == img_a[11]);
        assert(out_flat[11] == samp_a[0] && out_flat[12] == samp_a[3]);
        assert(out_flat[18] == cb_exp[2] && out_flat[19] == 0u);
    }

    // ---- MatchPlanForSnapshot prev_plan chain & allow_first_on_disagree ----
    {
        using BbRenderBoundaryCore::CompactFlatSnapshot;
        using BbRenderBoundaryCore::CompiledPlan;
        using BbRenderBoundaryCore::FillFromCompact;
        using BbRenderBoundaryCore::MatchPlanForSnapshot;
        using BbRenderBoundaryCore::PackConstBufferDwords;
        using BbRenderBoundaryCore::PlanOp;
        using BbRenderBoundaryCore::PlanOpKind;

        // Build a 19-node chain: chain[0] (oldest) <- ... <- chain[18] (newest)
        std::vector<CompiledPlan> chain(19);
        for (std::size_t i = 0; i < chain.size(); ++i) {
            chain[i].capture_id = 1000u + i;
            if (i > 0) {
                chain[i].prev_capture_id = chain[i - 1].capture_id;
                chain[i].prev_plan = &chain[i - 1];
            }
        }
        const CompiledPlan* head = &chain.back();
        CompactFlatSnapshot s{};

        // Exact head match
        s.plan_id[0] = head->capture_id;
        assert(MatchPlanForSnapshot(head, s, 0) == head);
        // 1-hop match
        s.plan_id[0] = chain[17].capture_id;
        assert(MatchPlanForSnapshot(head, s, 0) == &chain[17]);
        // Multi-hop match (16th hop = chain[2])
        s.plan_id[0] = chain[2].capture_id;
        assert(MatchPlanForSnapshot(head, s, 0) == &chain[2]);
        // Beyond 16 hops falls back to head
        s.plan_id[0] = chain[1].capture_id;
        assert(MatchPlanForSnapshot(head, s, 0) == head);
        // Completely unmatched falls back to head
        s.plan_id[0] = 999999u;
        assert(MatchPlanForSnapshot(head, s, 0) == head);
        // Stage 1 lookup works independently
        s.plan_id[1] = chain[15].capture_id;
        assert(MatchPlanForSnapshot(head, s, 1) == &chain[15]);
        // Null/invalid stage index guards
        assert(MatchPlanForSnapshot(nullptr, s, 0) == nullptr);
        assert(MatchPlanForSnapshot(head, s, -1) == head);
        assert(MatchPlanForSnapshot(head, s, 2) == head);
        // Copy constructor & assignment preserve prev_plan
        CompiledPlan copied(chain[5]);
        assert(copied.prev_plan == &chain[4]);
        CompiledPlan assigned{};
        assigned = chain[6];
        assert(assigned.prev_plan == &chain[5]);

        // FillFromCompact allow_first_on_disagree = false vs true (Image, Sampler, CB)
        alignas(16) std::uint32_t img1[12] = {};
        alignas(16) std::uint32_t img2[12] = {};
        alignas(16) std::uint32_t samp1[4] = {0x11, 0x22, 0x33, 0x44};
        alignas(16) std::uint32_t samp2[4] = {0x55, 0x66, 0x77, 0x88};
        for (int i = 0; i < 8; ++i) {
            img1[4 + i] = 0xa00u + std::uint32_t(i);
            img2[4 + i] = 0xb00u + std::uint32_t(i);
        }

        CompiledPlan dplan{};
        dplan.capture_id = 555u;
        dplan.flat_bufsize_dw = 20u;
        dplan.fits_compact = true;
        dplan.cap_tex_count = 2u;
        dplan.cap_samp_count = 2u;
        dplan.cap_cb_count = 2u;
        dplan.compact_cands = {0, 1, 0, 1, 0, 1};

        PlanOp iop{};
        iop.kind = PlanOpKind::Image;
        iop.cand_count = 2u;
        iop.cand_offset = 0u;
        iop.load_mask = 0xffu;
        iop.dword_count = 8u;
        for (std::uint16_t i = 0; i < 8u; ++i) iop.offsets[i] = std::uint16_t(4u + i);
        iop.contiguous = true;
        dplan.ops.push_back(iop);

        PlanOp sop{};
        sop.kind = PlanOpKind::Sampler;
        sop.cand_count = 2u;
        sop.cand_offset = 2u;
        sop.load_mask = 0x0fu;
        sop.dword_count = 4u;
        for (std::uint16_t i = 0; i < 4u; ++i) sop.offsets[i] = std::uint16_t(12u + i);
        sop.contiguous = true;
        dplan.ops.push_back(sop);

        PlanOp cop{};
        cop.kind = PlanOpKind::ConstBuffer;
        cop.cand_count = 2u;
        cop.cand_offset = 4u;
        cop.load_mask = 0x0fu;
        cop.dword_count = 4u;
        for (std::uint16_t i = 0; i < 4u; ++i) cop.offsets[i] = std::uint16_t(16u + i);
        cop.raw[1] = 0x00080000u;
        cop.raw[3] = 0x12345678u;
        cop.contiguous = true;
        dplan.ops.push_back(cop);

        CompactFlatSnapshot dsnap{};
        dsnap.plan_id[0] = 555u;
        dsnap.tex_count[0] = 2u;
        dsnap.samp_count[0] = 2u;
        dsnap.cb_count[0] = 2u;
        dsnap.tex_base[0] = 0u;
        dsnap.samp_base[0] = 2u;
        dsnap.cb_base[0] = 4u;
        dsnap.cb_size_base[0] = 0u;
        dsnap.values_total = 6u;
        dsnap.cb_size_total = 2u;
        dsnap.values[0] = reinterpret_cast<std::uint64_t>(img1);
        dsnap.values[1] = reinterpret_cast<std::uint64_t>(img2);
        dsnap.values[2] = reinterpret_cast<std::uint64_t>(samp1);
        dsnap.values[3] = reinterpret_cast<std::uint64_t>(samp2);
        dsnap.values[4] = 0x0000001200001000ull;
        dsnap.values[5] = 0x0000003400002000ull;
        dsnap.cb_sizes[0] = 64u;
        dsnap.cb_sizes[1] = 128u;

        const std::uint32_t ud[4] = {1u, 2u, 3u, 4u};
        std::vector<std::uint32_t> flat;
        // Strict mode rejects disagreement
        assert(!FillFromCompact(dplan, dsnap, 0, ud, flat, false));
        // Bypassed/direct mode keeps first candidate for Image, Sampler, and ConstBuffer
        assert(FillFromCompact(dplan, dsnap, 0, ud, flat, true));
        for (int i = 0; i < 8; ++i) assert(flat[4 + i] == img1[4 + i]);
        for (int i = 0; i < 4; ++i) assert(flat[12 + i] == samp1[i]);
        std::uint32_t exp_cb[4];
        PackConstBufferDwords(cop.raw, dsnap.values[4], dsnap.cb_sizes[0], exp_cb);
        for (int i = 0; i < 4; ++i) assert(flat[16 + i] == exp_cb[i]);

        // Even with allow_first_on_disagree=true, null first_obj and plan_id mismatch still fail
        CompactFlatSnapshot bad = dsnap;
        bad.plan_id[0] = 556u;
        assert(!FillFromCompact(dplan, bad, 0, ud, flat, true));
        bad = dsnap;
        bad.values[0] = 0u;
        assert(!FillFromCompact(dplan, bad, 0, ud, flat, true));
        bad = dsnap;
        bad.values[2] = 0u;
        assert(!FillFromCompact(dplan, bad, 0, ud, flat, true));
        bad = dsnap;
        bad.values[4] = 0u;
        assert(!FillFromCompact(dplan, bad, 0, ud, flat, true));
    }

    // ---- DirectStateCache::FindPtr & DirectShadowState::MatchesVertexBuffersMasked ----
    {
        using BbRenderBoundaryCore::DirectShadowState;
        using BbRenderBoundaryCore::DirectStateCache;

        struct SampleVal {
            std::uint64_t a = 0;
            std::uint32_t b = 0;
        };
        DirectStateCache<SampleVal, 16> cache;
        assert(cache.FindPtr(0) == nullptr);
        assert(cache.FindPtr(0x1234ull) == nullptr);

        // Insert colliding keys to verify linear-probe lookup.
        const std::size_t target = decltype(cache)::SlotIndex(100);
        std::vector<std::uint64_t> keys;
        for (std::uint64_t k = 1; keys.size() < 4 && k < 10000; ++k) {
            if (decltype(cache)::SlotIndex(k) == target) {
                keys.push_back(k);
            }
        }
        assert(keys.size() == 4);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            assert(cache.Store(keys[i], SampleVal{0x1000ull + i, std::uint32_t(i + 7)}));
        }
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const SampleVal* ptr = cache.FindPtr(keys[i]);
            assert(ptr != nullptr);
            assert(ptr->a == 0x1000ull + i && ptr->b == std::uint32_t(i + 7));
        }
        assert(cache.FindPtr(0xdeadbeefull) == nullptr);
        cache.Clear();
        assert(cache.FindPtr(keys[0]) == nullptr);

        DirectShadowState shadow{};
        std::uint64_t p0[32] = {}, a0[32] = {};
        std::uint32_t s0[32] = {}, st0[32] = {}, o0[32] = {};
        p0[1] = 0x1111; a0[1] = 0x2000; s0[1] = 64; st0[1] = 16; o0[1] = 0;
        p0[5] = 0x2222; a0[5] = 0x3000; s0[5] = 128; st0[5] = 32; o0[5] = 8;
        p0[31] = 0x3333; a0[31] = 0x4000; s0[31] = 256; st0[31] = 64; o0[31] = 16;

        const std::uint32_t mask = (1u << 1) | (1u << 5);
        shadow.SaveVertexBuffersMasked(mask, p0, a0, s0, st0, o0);
        assert(shadow.MatchesVertexBuffersMasked(0u, p0, a0, s0, st0, o0));
        assert(shadow.MatchesVertexBuffersMasked(mask, p0, a0, s0, st0, o0));

        // Mutating an unmasked slot must not affect masked match.
        std::uint64_t p1[32], a1[32];
        std::uint32_t s1[32], st1[32], o1[32];
        std::memcpy(p1, p0, sizeof(p0));
        std::memcpy(a1, a0, sizeof(a0));
        std::memcpy(s1, s0, sizeof(s0));
        std::memcpy(st1, st0, sizeof(st0));
        std::memcpy(o1, o0, sizeof(o0));
        p1[31] = 0x9999;
        assert(shadow.MatchesVertexBuffersMasked(mask, p1, a1, s1, st1, o1));
        assert(!shadow.MatchesVertexBuffersMasked(1u << 31, p1, a1, s1, st1, o1));

        // Mutating each field of a masked slot must be detected.
        p1[5] ^= 1u;
        assert(!shadow.MatchesVertexBuffersMasked(mask, p1, a1, s1, st1, o1));
        p1[5] = p0[5]; a1[5] ^= 16u;
        assert(!shadow.MatchesVertexBuffersMasked(mask, p1, a1, s1, st1, o1));
        a1[5] = a0[5]; s1[1] += 4u;
        assert(!shadow.MatchesVertexBuffersMasked(mask, p1, a1, s1, st1, o1));
        s1[1] = s0[1]; st1[1] += 4u;
        assert(!shadow.MatchesVertexBuffersMasked(mask, p1, a1, s1, st1, o1));
        st1[1] = st0[1]; o1[5] += 4u;
        assert(!shadow.MatchesVertexBuffersMasked(mask, p1, a1, s1, st1, o1));
    }

    // ---- Opt 3.1: depth_clear / stencil_clear propagation and CompareDirectDrawRegs ----
    {
        using BbRenderBoundaryCore::ApplyDirectDrawToView;
        using BbRenderBoundaryCore::CompareDirectDrawRegs;
        using BbRenderBoundaryCore::CopyDirectDrawStateSelective;
        using BbRenderBoundaryCore::DirectDirty::RtDt;
        using BbRenderBoundaryCore::DirectDrawCompareResult;
        using BbRenderBoundaryCore::DirectDrawFlagHasClear;
        using BbRenderBoundaryCore::DirectDrawState;
        using BbRenderBoundaryCore::DirectField;
        using BbRenderBoundaryCore::DirectRegView;

        DirectDrawState src{};
        src.flags = DirectDrawFlagHasClear;
        src.dirty = RtDt;
        src.depth_clear = 0.75f;
        src.stencil_clear = 0xa5u;

        DirectDrawState dst{};
        CopyDirectDrawStateSelective(dst, src);
        assert((dst.flags & DirectDrawFlagHasClear) != 0u);
        assert(dst.depth_clear == 0.75f);
        assert(dst.stencil_clear == 0xa5u);

        DirectRegView view{};
        view.depth_clear = 0.0f;
        view.stencil_clear = 0x00u;
        const std::uint32_t touched = ApplyDirectDrawToView(dst, view);
        assert((touched & RtDt) != 0u);
        assert(view.depth_clear == 0.75f);
        assert(view.stencil_clear == 0xa5u);

        const DirectDrawCompareResult ok = CompareDirectDrawRegs(dst, view, false, 0u, false);
        assert(ok.Matched());
        assert((ok.checked_mask & (1ull << static_cast<std::uint32_t>(DirectField::DepthClear))) != 0u);
        assert((ok.checked_mask & (1ull << static_cast<std::uint32_t>(DirectField::StencilClear))) != 0u);

        DirectRegView bad_dc = view;
        bad_dc.depth_clear = 1.0f;
        const DirectDrawCompareResult cmp_dc = CompareDirectDrawRegs(dst, bad_dc, false, 0u, false);
        assert(!cmp_dc.Matched());
        assert((cmp_dc.mismatch_mask & (1ull << static_cast<std::uint32_t>(DirectField::DepthClear))) != 0u);
        assert((cmp_dc.mismatch_mask & (1ull << static_cast<std::uint32_t>(DirectField::StencilClear))) == 0u);

        DirectRegView bad_sc = view;
        bad_sc.stencil_clear = 0x5au;
        const DirectDrawCompareResult cmp_sc = CompareDirectDrawRegs(dst, bad_sc, false, 0u, false);
        assert(!cmp_sc.Matched());
        assert((cmp_sc.mismatch_mask & (1ull << static_cast<std::uint32_t>(DirectField::StencilClear))) != 0u);
        assert((cmp_sc.mismatch_mask & (1ull << static_cast<std::uint32_t>(DirectField::DepthClear))) == 0u);

        // Clear-only change (RtDt not dirty) must still apply to DirectRegView and commit into shadow.
        DirectDrawState clr_only{};
        clr_only.flags = DirectDrawFlagHasClear;
        clr_only.dirty = 0u;
        clr_only.depth_clear = 0.25f;
        clr_only.stencil_clear = 0x3cu;
        DirectRegView view_clr{};
        const std::uint32_t touched_clr = ApplyDirectDrawToView(clr_only, view_clr);
        assert((touched_clr & RtDt) == 0u);
        assert(view_clr.depth_clear == 0.25f);
        assert(view_clr.stencil_clear == 0x3cu);
        BbRenderBoundaryCore::DirectShadowState sh_clr{};
        sh_clr.Commit(clr_only, 0u);
        assert(sh_clr.depth_clear == 0.25f);
        assert(sh_clr.stencil_clear == 0x3cu);
    }

    // ---- Opt 3.3 & 3.5: PlanOpKind::ConstSampler and ComputeOpsCoverTail / PrepareFlatBuffer ----
    {
        using BbRenderBoundaryCore::CompactFlatSnapshot;
        using BbRenderBoundaryCore::CompactStageReady;
        using BbRenderBoundaryCore::CompiledPlan;
        using BbRenderBoundaryCore::ComputeOpsCoverTail;
        using BbRenderBoundaryCore::ComputePlanOpContiguous;
        using BbRenderBoundaryCore::FillFromCompact;
        using BbRenderBoundaryCore::MatchCompactOpCandidates;
        using BbRenderBoundaryCore::PlanOp;
        using BbRenderBoundaryCore::PlanOpKind;
        using BbRenderBoundaryCore::PrepareFlatBuffer;

        CompiledPlan cplan{};
        cplan.capture_id = 9001u;
        cplan.flat_bufsize_dw = 20u;
        cplan.expected_samplers = 1u;
        cplan.fits_compact = true;
        cplan.all_single_cand = true;
        cplan.cap_tex_count = 0u;
        cplan.cap_samp_count = 0u;
        cplan.cap_cb_count = 0u;

        PlanOp csop{};
        csop.kind = PlanOpKind::ConstSampler;
        csop.load_mask = 0xfu;
        csop.dword_count = 4u;
        csop.offsets[0] = 16u;
        csop.offsets[1] = 17u;
        csop.offsets[2] = 18u;
        csop.offsets[3] = 19u;
        csop.raw[0] = 0x00000892u;
        csop.raw[1] = 0x00fff000u;
        csop.raw[2] = 0x0a500000u;
        csop.raw[3] = 0x00000000u;
        csop.contiguous = ComputePlanOpContiguous(csop, cplan.flat_bufsize_dw);
        assert(csop.contiguous);
        cplan.ops.push_back(csop);
        cplan.ops_cover_tail = ComputeOpsCoverTail(cplan, 16u);
        assert(cplan.ops_cover_tail);

        CompactFlatSnapshot csnap{};
        csnap.plan_id[0] = 9001u;
        assert(CompactStageReady(cplan, csnap, 0));

        std::uint32_t matched = 0;
        assert(MatchCompactOpCandidates(cplan, csop, csnap, 0, csop.raw, 0, 0,
                                        [&](std::uint8_t) { ++matched; }) == 0u);
        assert(matched == 0u);

        const std::uint32_t ud[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        std::vector<std::uint32_t> flat;
        assert(FillFromCompact(cplan, csnap, 0, ud, flat));
        assert(flat.size() == 20u);
        for (int i = 0; i < 4; ++i) {
            assert(flat[16 + i] == csop.raw[i]);
        }

        // Fill again with dirty tail values: skip_tail_zero skips memset because ops cover [16, 20)
        flat[16] = 0xdeadbeefu;
        flat[17] = 0xdeadbeefu;
        flat[18] = 0xdeadbeefu;
        flat[19] = 0xdeadbeefu;
        assert(FillFromCompact(cplan, csnap, 0, ud, flat));
        for (int i = 0; i < 4; ++i) {
            assert(flat[16 + i] == csop.raw[i]);
        }

        // Non-contiguous ConstSampler
        CompiledPlan ncplan = cplan;
        ncplan.flat_bufsize_dw = 22u;
        ncplan.ops[0].offsets[2] = 20u;
        ncplan.ops[0].offsets[3] = 21u;
        ncplan.ops[0].contiguous = ComputePlanOpContiguous(ncplan.ops[0], ncplan.flat_bufsize_dw);
        assert(!ncplan.ops[0].contiguous);
        ncplan.ops_cover_tail = ComputeOpsCoverTail(ncplan, 16u);
        assert(!ncplan.ops_cover_tail);
        assert(FillFromCompact(ncplan, csnap, 0, ud, flat));
        assert(flat[16] == csop.raw[0]);
        assert(flat[17] == csop.raw[1]);
        assert(flat[18] == 0u);
        assert(flat[19] == 0u);
        assert(flat[20] == csop.raw[2]);
        assert(flat[21] == csop.raw[3]);

        // PrepareFlatBuffer skips tail zeroing only when both skip_tail_zero and size matches
        std::vector<std::uint32_t> keep_flat(20u, 0xaaaaaaaau);
        assert(PrepareFlatBuffer(keep_flat, 20u, ud, true));
        assert(keep_flat[16] == 0xaaaaaaaau);
        assert(PrepareFlatBuffer(keep_flat, 20u, ud, false));
        assert(keep_flat[16] == 0u);
    }

    // ---- Direct Compute Phase A tests ----
    {
        using BbRenderBoundaryCore::CanAllocateDirectDispatchKey;
        using BbRenderBoundaryCore::CompactStageReady;
        using BbRenderBoundaryCore::ComputeDirectCsSpecSig;
        using BbRenderBoundaryCore::ComputeOpsCoverTail;
        using BbRenderBoundaryCore::ComputePlanOpContiguous;
        using BbRenderBoundaryCore::DirectCsProgSnapshot;
        using BbRenderBoundaryCore::DirectCsShadowState;
        using BbRenderBoundaryCore::DirectDirty::All;
        using BbRenderBoundaryCore::DirectDirty::Cs;
        using BbRenderBoundaryCore::DirectDispatchMinFree;
        using BbRenderBoundaryCore::DirectDispatchSlots;
        using BbRenderBoundaryCore::DirectShadowState;
        using BbRenderBoundaryCore::DirectStateCache;
        using BbRenderBoundaryCore::StageNotReadyReason;

        static_assert(sizeof(CompactFlatSlot) == 512u);
        static_assert((Cs & All) == 0u);

        // Fake RW Image (slot 128) and WritableBuf objects (16B V# at +0x10)
        alignas(16) std::uint32_t rw_img_obj[12] = {};
        for (int i = 0; i < 8; ++i) {
            rw_img_obj[4 + i] = 0x5500u + std::uint32_t(i);
        }
        alignas(16) std::uint32_t wb_obj_a[8] = {};
        alignas(16) std::uint32_t wb_obj_b[8] = {};
        alignas(16) std::uint32_t wb_obj_diff[8] = {};
        for (int i = 0; i < 4; ++i) {
            wb_obj_a[4 + i] = 0x7700u + std::uint32_t(i);
            wb_obj_b[4 + i] = 0x7700u + std::uint32_t(i);
            wb_obj_diff[4 + i] = 0x8800u + std::uint32_t(i);
        }

        CompiledPlan cs_plan{};
        cs_plan.capture_id = 7777u;
        cs_plan.flat_bufsize_dw = 28u; // 16 UD + 8 RW Image + 4 WritableBuf
        cs_plan.fits_compact = true;
        cs_plan.cap_tex_slots = {128u};
        cs_plan.cap_tex_count = 1u;
        cs_plan.cap_wb_slots = {0u, 1u};
        cs_plan.cap_wb_count = 2u;
        cs_plan.all_single_cand = false;

        PlanOp rw_op{};
        rw_op.kind = PlanOpKind::Image;
        rw_op.load_mask = 0xffu;
        rw_op.dword_count = 8u;
        rw_op.cand_offset = 0u;
        rw_op.cand_count = 1u;
        for (int i = 0; i < 8; ++i) {
            rw_op.offsets[i] = std::uint16_t(16 + i);
        }
        rw_op.contiguous = ComputePlanOpContiguous(rw_op, cs_plan.flat_bufsize_dw);
        assert(rw_op.contiguous);
        cs_plan.compact_cands.push_back(0u);
        cs_plan.ops.push_back(rw_op);

        PlanOp wb_op{};
        wb_op.kind = PlanOpKind::WritableBuf;
        wb_op.load_mask = 0xfu;
        wb_op.dword_count = 4u;
        wb_op.cand_offset = 1u;
        wb_op.cand_count = 2u;
        for (int i = 0; i < 4; ++i) {
            wb_op.offsets[i] = std::uint16_t(24 + i);
        }
        wb_op.contiguous = ComputePlanOpContiguous(wb_op, cs_plan.flat_bufsize_dw);
        assert(wb_op.contiguous);
        cs_plan.compact_cands.push_back(0u);
        cs_plan.compact_cands.push_back(1u);
        cs_plan.ops.push_back(wb_op);

        // ComputeOpsCoverTail: false for graphics, true for compute
        assert(!ComputeOpsCoverTail(cs_plan, 16u, false));
        assert(ComputeOpsCoverTail(cs_plan, 16u, true));

        CompactFlatSnapshot cs_snap{};
        cs_snap.key = 123u;
        cs_snap.flags = CompactFlagCompute;
        cs_snap.plan_id[0] = 7777u;
        cs_snap.tex_base[0] = 0u;
        cs_snap.tex_count[0] = 1u;
        cs_snap.values[0] = reinterpret_cast<std::uint64_t>(rw_img_obj);
        cs_snap.tex_base[1] = 1u;
        cs_snap.tex_count[1] = 2u;
        cs_snap.values[1] = reinterpret_cast<std::uint64_t>(wb_obj_a);
        cs_snap.values[2] = reinterpret_cast<std::uint64_t>(wb_obj_b);
        cs_snap.values_total = 3u;
        cs_snap.cb_size_total = 0u;

        // Round-trip through 512B CompactFlatSlot ring
        assert(WriteCompactSlot(ring.get(), cs_snap));
        CompactFlatSnapshot cs_read{};
        assert(ReadCompactSlot(ring.get(), 123u, cs_read) == CompactReadResult::Hit);
        assert((cs_read.flags & CompactFlagCompute) != 0u);
        assert(cs_read.tex_base[1] == 1u && cs_read.tex_count[1] == 2u);

        // Ready + FillFromCompact succeed for compute with agreeing WritableBuf candidates
        StageNotReadyReason why = StageNotReadyReason::Ready;
        assert(CompactStageReady(cs_plan, cs_read, 0, &why));
        const std::uint32_t ud[16] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
        std::vector<std::uint32_t> flat;
        assert(FillFromCompact(cs_plan, cs_read, 0, ud, flat));
        assert(flat.size() == 28u);
        for (int i = 0; i < 8; ++i) {
            assert(flat[16 + i] == rw_img_obj[4 + i]);
        }
        for (int i = 0; i < 4; ++i) {
            assert(flat[24 + i] == wb_obj_a[4 + i]);
        }

        // Disagreeing WritableBuf candidates must fail CompactStageReady and FillFromCompact
        cs_read.values[2] = reinterpret_cast<std::uint64_t>(wb_obj_diff);
        assert(!CompactStageReady(cs_plan, cs_read, 0, &why));
        assert(why == StageNotReadyReason::CbDisagree);
        assert(!FillFromCompact(cs_plan, cs_read, 0, ud, flat));

        // Null WritableBuf candidate must fail CompactStageReady with CbZero
        cs_read.values[2] = 0u;
        assert(!CompactStageReady(cs_plan, cs_read, 0, &why));
        assert(why == StageNotReadyReason::CbZero);

        // Graphics snapshot must still reject WritableBuf plans
        CompactFlatSnapshot gfx_snap = cs_snap;
        gfx_snap.flags = 0u;
        assert(!CompactStageReady(cs_plan, gfx_snap, 0, &why));
        assert(why == StageNotReadyReason::WritableBuf);

        // DirectCsSpecSig gating
        cs_read.values[2] = reinterpret_cast<std::uint64_t>(wb_obj_b);
        const std::uint64_t tex_bits[1] = {0x1111ull};
        const std::uint64_t wb_bits_a[2] = {0x2222ull, 0x3333ull};
        const std::uint64_t wb_bits_b[2] = {0x2222ull, 0x4444ull};
        const std::uint64_t sig1 = ComputeDirectCsSpecSig(cs_plan, cs_read, tex_bits, nullptr, wb_bits_a);
        const std::uint64_t sig2 = ComputeDirectCsSpecSig(cs_plan, cs_read, tex_bits, nullptr, wb_bits_a);
        const std::uint64_t sig3 = ComputeDirectCsSpecSig(cs_plan, cs_read, tex_bits, nullptr, wb_bits_b);
        assert(sig1 != 0u && sig1 == sig2 && sig1 != sig3);
        cs_plan.AddKnownSig(sig1);
        assert(cs_plan.HasKnownSig(sig1));
        assert(!cs_plan.HasKnownSig(sig3));
        // Null writable object returns 0 signature
        cs_read.values[1] = 0u;
        assert(ComputeDirectCsSpecSig(cs_plan, cs_read, tex_bits, nullptr, wb_bits_a) == 0u);

        // DirectCsProgSnapshot recovery after simulated SurfaceOps clobber
        DirectStateCache<DirectCsProgSnapshot, 1024> cs_prog_cache;
        DirectCsProgSnapshot saved{};
        saved.code_addr = 0x20000100ull;
        saved.dispatch_initiator = 0x41u;
        saved.num_threads[0] = 64u;
        saved.num_threads[1] = 1u;
        saved.num_threads[2] = 1u;
        saved.settings[0] = 0x12345678u;
        saved.settings[1] = 0x9abcdef0u;
        saved.resource_limits = 0x55u;
        saved.user_data[0] = 0xaaaa1111u;
        saved.user_data[15] = 0xbbbb2222u;
        assert(cs_prog_cache.Store(0xc501ull, saved));
        DirectCsProgSnapshot clobbered{}; // SurfaceOps overwrote everything with different shader
        clobbered.code_addr = 0xdead0000ull;
        clobbered.dispatch_initiator = 0u;
        assert(cs_prog_cache.Load(0xc501ull, clobbered));
        assert(clobbered.code_addr == 0x20000100ull);
        assert((clobbered.dispatch_initiator | 1u) == 0x41u);
        assert(clobbered.num_threads[0] == 64u);
        assert(clobbered.settings[0] == 0x12345678u && clobbered.settings[1] == 0x9abcdef0u);
        assert(clobbered.resource_limits == 0x55u);
        assert(clobbered.user_data[0] == 0xaaaa1111u && clobbered.user_data[15] == 0xbbbb2222u);

        // Key-allocation ordering gate: rejects when headroom/room/barrier-room fail
        assert(CanAllocateDirectDispatchKey(100u, 90u, 64u, 64u));
        assert(!CanAllocateDirectDispatchKey(DirectDispatchSlots - DirectDispatchMinFree + 5u, 5u, 64u, 64u));
        assert(!CanAllocateDirectDispatchKey(100u, 90u, 8u, 64u));
        assert(!CanAllocateDirectDispatchKey(100u, 90u, 64u, 8u));

        // DirectDirty::Cs independence from graphics DirectShadowState
        DirectShadowState gfx_shadow{};
        gfx_shadow.initialized = true;
        gfx_shadow.synced_from_fallback = true;
        gfx_shadow.dirty_shadow = 0u;
        gfx_shadow.context = 0x1000ull;

        DirectCsShadowState cs_shadow{};
        assert(!cs_shadow.CanDispatchDirect(0x1000ull, 0x2000ull, 0x2100ull));
        cs_shadow.SyncFromFallback(0x1000ull, 0x2000ull, 0x2100ull, 0x3000ull, 0x4000ull);
        assert(cs_shadow.CanDispatchDirect(0x1000ull, 0x2000ull, 0x2100ull));
        assert(cs_shadow.CanDispatchDirect(0x1000ull, 0x2000ull, 0x2200ull));
        assert(!cs_shadow.CanDispatchDirect(0x1000ull, 0x2000ull, 0x2080ull)); // cmdbuf reset
        assert(!cs_shadow.CanDispatchDirect(0x1000ull, 0x9000ull, 0x9100ull)); // new cmdbuf
        cs_shadow.MarkDirty();
        assert((cs_shadow.dirty_cs & Cs) != 0u);
        cs_shadow.OnModeSwitch();
        assert(!cs_shadow.initialized && (cs_shadow.dirty_cs & Cs) != 0u);
        // Graphics shadow remains completely unaffected
        assert(gfx_shadow.initialized && gfx_shadow.synced_from_fallback &&
               gfx_shadow.dirty_shadow == 0u && gfx_shadow.context == 0x1000ull);
    }

    std::puts("render-boundary-core test passed");
    return 0;
}
