// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: pure helpers for the render boundary (unit-testable without guest hooks).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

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

/// Inline mirror of CG::GeometryManager::addressOf (0x26d0ff0) + key helper (0x216e1b0).
/// Walks chunked handle entries without a guest call; returns 0 on corrupt/unbounded layout so
/// the caller falls back safely.
inline std::uint64_t LookupGeometryBufferAddress(std::uint64_t manager, std::uint64_t key) {
    if (!manager || !key) {
        return 0;
    }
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

    const std::uint64_t want = (std::uint64_t(read_u32(key + 0x10u)) << 40) | read_u64(key + 0x08u);
    std::uint64_t chunk = read_u64(manager + 0x08u);
    const std::uint32_t cap = read_u32(manager + 0x18u);
    const std::uint32_t tail_count = read_u32(manager + 0x1cu);
    std::uint64_t found = key;
    if (chunk) {
        if (cap == 0u || cap > 4096u) {
            return 0;
        }
        bool hit = false;
        for (std::uint32_t hop = 0; hop < 64u && chunk; ++hop) {
            const std::uint64_t next = read_u64(chunk + std::uint64_t(cap) * 24u);
            const std::uint32_t n = next ? cap : tail_count;
            if (n > cap) {
                return 0;
            }
            for (std::uint32_t i = 0; i < n; ++i) {
                const std::uint64_t entry = chunk + std::uint64_t(i) * 24u;
                if (read_u64(entry + 0x08u) == want) {
                    const std::uint64_t mapped = read_u64(entry + 0x10u);
                    if (mapped) {
                        found = mapped;
                    }
                    hit = true;
                    break;
                }
            }
            if (hit) {
                break;
            }
            chunk = next;
        }
        if (!hit && chunk) {
            return 0;
        }
    }
    return read_u64(found + 0x08u);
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

// ---- Compact L2-resident flat capture ring (FlatFill mode: 8192 * 512 B = 4 MiB) ----

constexpr std::size_t CompactSlots = 1u << 13; // 8192
constexpr std::uint32_t MaxCompactValues = 48u;
constexpr std::uint32_t MaxCompactCbSizes = 16u;
constexpr std::uint32_t CompactFlagCompute = 1u << 0;
constexpr std::uint32_t CompactFlagOverflow = 1u << 1;
constexpr std::uint32_t CompactFlagBypassedVs = 1u << 2;
constexpr std::uint32_t CompactFlagBypassedPs = 1u << 3;
// Internal slot flag marking that spec_sig[0..1] (cache line 7 of CompactFlatSlot) holds data.
// Stripped by ReadCompactSlot so callers observe unchanged flags.
constexpr std::uint32_t CompactFlagHasSpecSig = 1u << 4;
constexpr std::uint64_t DefaultBypassRingMinFree = 512u;
constexpr std::uint64_t DefaultBypassCmdRoomBytes = 2048u;
// Per-thread key batch size for AllocateKey: cuts cross-core atomic fetch_add contention on
// next_number by 32x. Stale batches expire once global_next advances past local.next by more than
// MaxKeyLag so an idle thread can never reuse an old key and overwrite a live ring slot.
constexpr std::uint64_t KeyBatchSize = 32u;
constexpr std::uint64_t MaxKeyLag = DefaultBypassRingMinFree / 2u;

struct TlKeyRange {
    std::uint64_t next = 0;
    std::uint64_t end = 0;
};

inline std::uint64_t AllocateKey(std::atomic<std::uint64_t>& global_next, TlKeyRange& local,
                                 std::uint64_t batch_size = KeyBatchSize) {
    const std::uint64_t now = global_next.load(std::memory_order_relaxed);
    if (local.next >= local.end || now - local.next > MaxKeyLag) {
        const std::uint64_t base = global_next.fetch_add(batch_size, std::memory_order_relaxed);
        local.next = base;
        local.end = base + batch_size;
    }
    return local.next++;
}

struct CompactFlatSnapshot {
    std::uint32_t flags = 0;
    std::uint64_t key = 0;
    std::uint64_t plan_id[2] = {};
    std::uint8_t tex_count[2] = {};
    std::uint8_t samp_count[2] = {};
    std::uint8_t cb_count[2] = {};
    std::uint8_t cb_size_total = 0;
    std::uint8_t values_total = 0;
    std::uint8_t tex_base[2] = {};
    std::uint8_t samp_base[2] = {};
    std::uint8_t cb_base[2] = {};
    std::uint8_t cb_size_base[2] = {};
    std::uint32_t cb_sizes[MaxCompactCbSizes] = {};
    std::uint64_t values[MaxCompactValues] = {};
    std::uint64_t spec_sig[2] = {};
};

struct alignas(64) CompactFlatSlot {
    std::atomic<std::uint32_t> sequence{0}; // odd while writing
    std::uint32_t flags = 0;
    std::uint64_t key = 0;
    std::uint64_t plan_id[2] = {};
    std::uint8_t tex_count[2] = {};
    std::uint8_t samp_count[2] = {};
    std::uint8_t cb_count[2] = {};
    std::uint8_t cb_size_total = 0;
    std::uint8_t values_total = 0;
    std::uint8_t tex_base[2] = {};
    std::uint8_t samp_base[2] = {};
    std::uint8_t cb_base[2] = {};
    std::uint8_t cb_size_base[2] = {};
    std::uint32_t cb_sizes[MaxCompactCbSizes] = {};
    std::uint64_t values[MaxCompactValues] = {};
    std::uint64_t spec_sig[2] = {}; // occupies the 16 tail bytes to keep sizeof == 512
};
static_assert(sizeof(CompactFlatSlot) == 512, "CompactFlatSlot must remain 512 bytes (4 MiB ring)");
static_assert(offsetof(CompactFlatSnapshot, key) == offsetof(CompactFlatSlot, key));
static_assert(offsetof(CompactFlatSnapshot, cb_size_base) == offsetof(CompactFlatSlot, cb_size_base));
static_assert(offsetof(CompactFlatSnapshot, cb_sizes) == offsetof(CompactFlatSlot, cb_sizes));
static_assert(offsetof(CompactFlatSnapshot, values) == offsetof(CompactFlatSlot, values));
static_assert(offsetof(CompactFlatSnapshot, spec_sig) == offsetof(CompactFlatSlot, spec_sig));
constexpr std::size_t CompactHeaderCopyBytes =
    offsetof(CompactFlatSlot, cb_sizes) - offsetof(CompactFlatSlot, key);
static_assert(CompactHeaderCopyBytes == 40u);

enum class CompactReadResult : std::uint8_t {
    Miss = 0,
    Hit = 1,
    Overflow = 2,
};

inline bool WriteCompactSlot(CompactFlatSlot* ring, const CompactFlatSnapshot& snap) {
    if (!ring || snap.values_total > MaxCompactValues || snap.cb_size_total > MaxCompactCbSizes) {
        return false;
    }
    CompactFlatSlot& slot = ring[std::size_t(snap.key) & (CompactSlots - 1u)];
    std::uint32_t s = slot.sequence.load(std::memory_order_relaxed);
    if ((s & 1u) ||
        !slot.sequence.compare_exchange_strong(s, s + 1u, std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        return false; // concurrent writer: drop cleanly
    }
    std::atomic_thread_fence(std::memory_order_release);
    const bool has_sig = (snap.spec_sig[0] | snap.spec_sig[1]) != 0;
    slot.flags = has_sig ? (snap.flags | CompactFlagHasSpecSig)
                         : (snap.flags & ~CompactFlagHasSpecSig);
    std::memcpy(&slot.key, &snap.key, CompactHeaderCopyBytes);
    if (has_sig) {
        slot.spec_sig[0] = snap.spec_sig[0];
        slot.spec_sig[1] = snap.spec_sig[1];
    }
    for (std::uint32_t i = 0; i < snap.cb_size_total; ++i) {
        slot.cb_sizes[i] = snap.cb_sizes[i];
    }
    for (std::uint32_t i = 0; i < snap.values_total; ++i) {
        slot.values[i] = snap.values[i];
    }
    slot.sequence.store(s + 2u, std::memory_order_release);
    return true;
}

inline bool WriteCompactOverflow(CompactFlatSlot* ring, std::uint64_t key, std::uint32_t flags = 0) {
    if (!ring) {
        return false;
    }
    CompactFlatSlot& slot = ring[std::size_t(key) & (CompactSlots - 1u)];
    std::uint32_t s = slot.sequence.load(std::memory_order_relaxed);
    if ((s & 1u) ||
        !slot.sequence.compare_exchange_strong(s, s + 1u, std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    slot.flags = (flags & ~CompactFlagHasSpecSig) | CompactFlagOverflow;
    slot.key = key;
    slot.cb_size_total = 0;
    slot.values_total = 0;
    slot.sequence.store(s + 2u, std::memory_order_release);
    return true;
}

inline CompactReadResult ReadCompactSlot(const CompactFlatSlot* ring, std::uint64_t key,
                                         CompactFlatSnapshot& out) {
    if (!ring) {
        return CompactReadResult::Miss;
    }
    const CompactFlatSlot& slot = ring[std::size_t(key) & (CompactSlots - 1u)];
    for (int attempt = 0; attempt < 4; ++attempt) {
        const std::uint32_t s = slot.sequence.load(std::memory_order_acquire);
        if (s & 1u) {
            continue;
        }
        const std::uint32_t raw_flags = slot.flags;
        const bool has_sig = (raw_flags & CompactFlagHasSpecSig) != 0;
        out.flags = raw_flags & ~CompactFlagHasSpecSig;
        std::memcpy(&out.key, &slot.key, CompactHeaderCopyBytes);
        const bool is_overflow = (out.flags & CompactFlagOverflow) != 0;
        const std::uint32_t cb_n =
            out.cb_size_total <= MaxCompactCbSizes ? out.cb_size_total : MaxCompactCbSizes;
        const std::uint32_t val_n =
            out.values_total <= MaxCompactValues ? out.values_total : MaxCompactValues;
        if (!is_overflow && out.key == key) {
            if (has_sig) {
                out.spec_sig[0] = slot.spec_sig[0];
                out.spec_sig[1] = slot.spec_sig[1];
            } else {
                out.spec_sig[0] = 0;
                out.spec_sig[1] = 0;
            }
            for (std::uint32_t i = 0; i < cb_n; ++i) {
                out.cb_sizes[i] = slot.cb_sizes[i];
            }
            for (std::uint32_t i = 0; i < val_n; ++i) {
                out.values[i] = slot.values[i];
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.sequence.load(std::memory_order_relaxed) == s) {
            if (out.key != key) {
                return CompactReadResult::Miss;
            }
            if (is_overflow) {
                return CompactReadResult::Overflow;
            }
            if (cb_n != out.cb_size_total || val_n != out.values_total) {
                return CompactReadResult::Miss;
            }
            return CompactReadResult::Hit;
        }
    }
    return CompactReadResult::Miss;
}

// ---- Compact 2-stage overflow ring for FlatFill/FlatBypass (8192 * 2752 B = 21.5 MiB) ----
// Replaces the 60 MiB full Record ring (7648 B/slot) when only VS/PS (or compute stage 0) are used.

constexpr std::uint32_t MaxFlatTextures = 128u;
constexpr std::uint32_t MaxFlatSamplers = 16u;
constexpr std::uint32_t MaxFlatCbs = 14u;
constexpr std::uint32_t MaxFlatWritable = 8u;
constexpr std::uint32_t FlatOverflowFlagCompute = 1u << 0;
constexpr std::uint32_t FlatOverflowFlagHasStage0 = 1u << 1;
constexpr std::uint32_t FlatOverflowFlagHasStage1 = 1u << 2;

struct FlatOverflowStage {
    std::uint64_t sampler[MaxFlatSamplers] = {};
    std::uint32_t cb_size[MaxFlatCbs] = {};
    std::uint64_t cb_addr[MaxFlatCbs] = {};
    std::uint32_t textures = 0;
    std::uint64_t texture[MaxFlatTextures] = {};
};
constexpr std::size_t FlatOverflowStageHeaderBytes =
    offsetof(FlatOverflowStage, textures);
static_assert(FlatOverflowStageHeaderBytes == 296u);

struct FlatOverflowStageView {
    const std::uint64_t* sampler = nullptr;
    const std::uint32_t* cb_size = nullptr;
    const std::uint64_t* cb_addr = nullptr;
    std::uint32_t textures = 0;
    const std::uint64_t* texture = nullptr;
};

struct alignas(64) FlatOverflowSlot {
    std::atomic<std::uint32_t> sequence{0}; // odd while writing
    std::uint32_t flags = 0;
    std::uint64_t key = 0;
    std::uint64_t shader[2] = {};
    FlatOverflowStage stage[2];
    std::uint64_t writable[MaxFlatWritable] = {};
};
static_assert(sizeof(FlatOverflowSlot) == 2752u, "FlatOverflowSlot must be 64-byte aligned (43 cache lines)");

inline void WriteFlatOverflowStage(FlatOverflowStage& dst, const FlatOverflowStageView& src) {
    const std::uint32_t used = src.textures <= MaxFlatTextures ? src.textures : MaxFlatTextures;
    std::memcpy(dst.sampler, src.sampler, MaxFlatSamplers * sizeof(std::uint64_t));
    std::memcpy(dst.cb_size, src.cb_size, MaxFlatCbs * sizeof(std::uint32_t));
    std::memcpy(dst.cb_addr, src.cb_addr, MaxFlatCbs * sizeof(std::uint64_t));
    dst.textures = used;
    if (used) {
        std::memcpy(dst.texture, src.texture, std::size_t(used) * sizeof(std::uint64_t));
    }
}

inline bool WriteFlatOverflow(FlatOverflowSlot* ring, std::uint64_t key, bool compute,
                              std::uint64_t shader0, const FlatOverflowStageView* stage0,
                              std::uint64_t shader1, const FlatOverflowStageView* stage1,
                              const std::uint64_t* writable) {
    if (!ring) {
        return false;
    }
    FlatOverflowSlot& slot = ring[std::size_t(key) & (CompactSlots - 1u)];
    std::uint32_t s = slot.sequence.load(std::memory_order_relaxed);
    if ((s & 1u) ||
        !slot.sequence.compare_exchange_strong(s, s + 1u, std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    std::uint32_t flags = compute ? FlatOverflowFlagCompute : 0u;
    slot.key = key;
    slot.shader[0] = shader0;
    slot.shader[1] = compute ? 0u : shader1;
    if (stage0 && shader0) {
        flags |= FlatOverflowFlagHasStage0;
        WriteFlatOverflowStage(slot.stage[0], *stage0);
    }
    if (!compute && stage1 && shader1) {
        flags |= FlatOverflowFlagHasStage1;
        WriteFlatOverflowStage(slot.stage[1], *stage1);
    }
    if (compute && writable) {
        std::memcpy(slot.writable, writable, MaxFlatWritable * sizeof(std::uint64_t));
    }
    slot.flags = flags;
    slot.sequence.store(s + 2u, std::memory_order_release);
    return true;
}

template <typename StageSetter>
inline bool ReadFlatOverflow(const FlatOverflowSlot* ring, std::uint64_t key,
                             bool& out_compute, std::uint64_t out_shader[2],
                             StageSetter&& apply_stage, std::uint64_t out_writable[MaxFlatWritable]) {
    if (!ring) {
        return false;
    }
    const FlatOverflowSlot& slot = ring[std::size_t(key) & (CompactSlots - 1u)];
    for (int attempt = 0; attempt < 4; ++attempt) {
        const std::uint32_t s = slot.sequence.load(std::memory_order_acquire);
        if (s & 1u) {
            continue;
        }
        const std::uint64_t seen_key = slot.key;
        if (seen_key == key) {
            const std::uint32_t flags = slot.flags;
            out_compute = (flags & FlatOverflowFlagCompute) != 0;
            out_shader[0] = slot.shader[0];
            out_shader[1] = slot.shader[1];
            const bool has0 = (flags & FlatOverflowFlagHasStage0) != 0;
            const bool has1 = !out_compute && (flags & FlatOverflowFlagHasStage1) != 0;
            apply_stage(0, has0 ? &slot.stage[0] : nullptr);
            if (!out_compute) {
                apply_stage(1, has1 ? &slot.stage[1] : nullptr);
            }
            if (out_compute) {
                std::memcpy(out_writable, slot.writable, MaxFlatWritable * sizeof(std::uint64_t));
            } else {
                std::memset(out_writable, 0, MaxFlatWritable * sizeof(std::uint64_t));
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.sequence.load(std::memory_order_relaxed) == s) {
            return seen_key == key;
        }
    }
    return false;
}

// ---- Precompiled flat POD plan ops ----

enum class PlanOpKind : std::uint8_t {
    Image = 0,        // 8 dwords from texture[slot] + 0x10 (or writable[slot - 128] + 0x10)
    Sampler = 1,      // 4 dwords from sampler[slot]
    ConstBuffer = 2,  // 4 dwords from raw template + cb_addr[slot] + (cb_size[slot] + 15) / 16
    WritableBuf = 3,  // 4 dwords from writable[slot] + 0x10
    ConstSampler = 4, // 4 constant dwords from op.raw (no guest S# slot needed)
    SrvBuffer = 5,    // 4 dwords from texture[slot] + 0x10 (read-only compute SRV buffer)
};

struct PlanOp {
    PlanOpKind kind = PlanOpKind::Image;
    std::uint8_t cand_count = 0;
    std::uint8_t load_mask = 0;
    std::uint8_t dword_count = 0;
    bool contiguous = false;
    std::uint16_t cand_offset = 0;
    std::uint16_t res_idx = 0;
    std::uint16_t offsets[8] = {};
    std::uint32_t raw[4] = {};
};

inline bool ComputePlanOpContiguous(const PlanOp& op, std::uint32_t flat_bufsize_dw = 0) {
    if (op.dword_count == 0u || op.dword_count > 8u) {
        return false;
    }
    const std::uint32_t full_mask =
        op.dword_count >= 32u ? 0xffffffffu : ((1u << op.dword_count) - 1u);
    if (op.load_mask != full_mask) {
        return false;
    }
    const std::uint32_t base = op.offsets[0];
    if (flat_bufsize_dw > 0u && base + op.dword_count > flat_bufsize_dw) {
        return false;
    }
    for (std::uint32_t i = 1u; i < op.dword_count; ++i) {
        if (op.offsets[i] != base + i) {
            return false;
        }
    }
    return true;
}

struct CompiledPlan {
    static constexpr std::size_t MaxKnownSigs = 512;
    static constexpr std::size_t KnownSigMask = MaxKnownSigs - 1u;
    static_assert((MaxKnownSigs & KnownSigMask) == 0u, "MaxKnownSigs must be a power of 2");

    std::uint64_t capture_id = 0;
    std::uint64_t prev_capture_id = 0;
    const CompiledPlan* prev_plan = nullptr;
    std::uint32_t flat_bufsize_dw = 0;
    std::uint32_t expected_images = 0;
    std::uint32_t expected_samplers = 0;
    std::uint32_t expected_buffers = 0;
    bool fits_compact = false;
    bool safe_to_bypass = false;
    bool safe_for_direct = false;
    bool all_single_cand = false;
    bool ops_cover_tail = false;
    std::uint8_t cap_tex_count = 0;
    std::uint8_t cap_samp_count = 0;
    std::uint8_t cap_cb_count = 0;
    std::uint8_t cap_wb_count = 0;
    std::uint64_t cap_tex_srv_buf_mask = 0; // bit i: cap_tex_slots[i] is an SrvBuffer V# (16B)
    mutable std::atomic<std::uint64_t> known_sigs[MaxKnownSigs] = {};
    std::vector<PlanOp> ops;
    std::vector<std::uint8_t> candidates;    // guest slot index per candidate
    std::vector<std::uint8_t> compact_cands; // index into cap_*_slots per candidate (parallel)
    std::vector<std::uint8_t> cap_tex_slots;
    std::vector<std::uint8_t> cap_samp_slots;
    std::vector<std::uint8_t> cap_cb_slots;
    std::vector<std::uint8_t> cap_wb_slots;

    CompiledPlan() = default;
    CompiledPlan(const CompiledPlan& o)
        : capture_id(o.capture_id),
          prev_capture_id(o.prev_capture_id),
          prev_plan(o.prev_plan),
          flat_bufsize_dw(o.flat_bufsize_dw),
          expected_images(o.expected_images),
          expected_samplers(o.expected_samplers),
          expected_buffers(o.expected_buffers),
          fits_compact(o.fits_compact),
          safe_to_bypass(o.safe_to_bypass),
          safe_for_direct(o.safe_for_direct),
          all_single_cand(o.all_single_cand),
          ops_cover_tail(o.ops_cover_tail),
          cap_tex_count(o.cap_tex_count),
          cap_samp_count(o.cap_samp_count),
          cap_cb_count(o.cap_cb_count),
          cap_wb_count(o.cap_wb_count),
          cap_tex_srv_buf_mask(o.cap_tex_srv_buf_mask),
          ops(o.ops),
          candidates(o.candidates),
          compact_cands(o.compact_cands),
          cap_tex_slots(o.cap_tex_slots),
          cap_samp_slots(o.cap_samp_slots),
          cap_cb_slots(o.cap_cb_slots),
          cap_wb_slots(o.cap_wb_slots) {
        ClearKnownSigs();
    }
    CompiledPlan& operator=(const CompiledPlan& o) {
        if (this == &o) return *this;
        capture_id = o.capture_id;
        prev_capture_id = o.prev_capture_id;
        prev_plan = o.prev_plan;
        flat_bufsize_dw = o.flat_bufsize_dw;
        expected_images = o.expected_images;
        expected_samplers = o.expected_samplers;
        expected_buffers = o.expected_buffers;
        fits_compact = o.fits_compact;
        safe_to_bypass = o.safe_to_bypass;
        safe_for_direct = o.safe_for_direct;
        all_single_cand = o.all_single_cand;
        ops_cover_tail = o.ops_cover_tail;
        cap_tex_count = o.cap_tex_count;
        cap_samp_count = o.cap_samp_count;
        cap_cb_count = o.cap_cb_count;
        cap_wb_count = o.cap_wb_count;
        cap_tex_srv_buf_mask = o.cap_tex_srv_buf_mask;
        ops = o.ops;
        candidates = o.candidates;
        compact_cands = o.compact_cands;
        cap_tex_slots = o.cap_tex_slots;
        cap_samp_slots = o.cap_samp_slots;
        cap_cb_slots = o.cap_cb_slots;
        cap_wb_slots = o.cap_wb_slots;
        ClearKnownSigs();
        return *this;
    }

    static std::size_t KnownSigSlot(std::uint64_t sig) {
        std::uint64_t h = sig * 0x9e3779b97f4a7c15ull;
        h ^= h >> 32;
        return static_cast<std::size_t>(h) & KnownSigMask;
    }

    bool HasKnownSig(std::uint64_t sig) const {
        if (!sig) {
            return false;
        }
        std::size_t idx = KnownSigSlot(sig);
        for (std::size_t step = 0; step < MaxKnownSigs; ++step) {
            const std::uint64_t v = known_sigs[idx].load(std::memory_order_acquire);
            if (v == sig) {
                return true;
            }
            if (v == 0) {
                return false;
            }
            idx = (idx + 1u) & KnownSigMask;
        }
        return false;
    }

    bool AddKnownSig(std::uint64_t sig) const {
        if (!sig) {
            return false;
        }
        std::size_t idx = KnownSigSlot(sig);
        for (std::size_t step = 0; step < MaxKnownSigs; ++step) {
            std::uint64_t v = known_sigs[idx].load(std::memory_order_acquire);
            if (v == sig) {
                return true;
            }
            if (v == 0) {
                if (known_sigs[idx].compare_exchange_strong(v, sig, std::memory_order_release,
                                                            std::memory_order_acquire)) {
                    return true;
                }
                if (v == sig) {
                    return true;
                }
            }
            idx = (idx + 1u) & KnownSigMask;
        }
        return false;
    }

    void ClearKnownSigs() const {
        for (std::size_t i = 0; i < MaxKnownSigs; ++i) {
            known_sigs[i].store(0, std::memory_order_release);
        }
    }
};

inline bool HasRingHeadroom(std::uint64_t next_key, std::uint64_t consumed_key,
                            std::uint64_t min_free = DefaultBypassRingMinFree) {
    if (min_free >= CompactSlots) {
        return false;
    }
    if (next_key < consumed_key) {
        return false;
    }
    return (next_key - consumed_key) < (CompactSlots - min_free);
}

enum class StageNotReadyReason : std::uint8_t {
    Ready = 0,
    PlanMismatch = 1,
    TexNull = 2,
    SampNull = 3,
    CbZero = 4,
    TexDisagree = 5,
    SampDisagree = 6,
    CbDisagree = 7,
    WritableBuf = 8,
    Count = 9,
};

inline bool EqualU64x4(const void* a, const void* b) {
    std::uint64_t aw[4], bw[4];
    std::memcpy(aw, a, sizeof(aw));
    std::memcpy(bw, b, sizeof(bw));
    return aw[0] == bw[0] && aw[1] == bw[1] && aw[2] == bw[2] && aw[3] == bw[3];
}

inline bool EqualU64x2(const void* a, const void* b) {
    std::uint64_t aw[2], bw[2];
    std::memcpy(aw, a, sizeof(aw));
    std::memcpy(bw, b, sizeof(bw));
    return aw[0] == bw[0] && aw[1] == bw[1];
}

inline void CopyCompactFlatActive(CompactFlatSnapshot& dst, const CompactFlatSnapshot& src) {
    dst.flags = src.flags;
    std::memcpy(&dst.key, &src.key, CompactHeaderCopyBytes);
    const std::uint32_t cb_n =
        src.cb_size_total <= MaxCompactCbSizes ? src.cb_size_total : MaxCompactCbSizes;
    const std::uint32_t val_n =
        src.values_total <= MaxCompactValues ? src.values_total : MaxCompactValues;
    if (cb_n) {
        std::memcpy(dst.cb_sizes, src.cb_sizes, cb_n * sizeof(std::uint32_t));
    }
    if (val_n) {
        std::memcpy(dst.values, src.values, val_n * sizeof(std::uint64_t));
    }
    dst.spec_sig[0] = src.spec_sig[0];
    dst.spec_sig[1] = src.spec_sig[1];
}

/// Failure-triggered multi-candidate narrowing helper: given a failing compact PlanOp with
/// cand_count > 1 and the walker's resolved sharp, calls `on_match(guest_slot)` for every
/// candidate slot whose live value matches the resolved sharp. Returns the number of matching
/// candidates (0 = no match, caller must NOT narrow to empty). Never narrows single-candidate ops.
template <typename OnMatch>
inline std::uint32_t MatchCompactOpCandidates(const CompiledPlan& plan,
                                              const PlanOp& op,
                                              const CompactFlatSnapshot& snap,
                                              int stage_idx,
                                              const void* resolved_img_or_samp,
                                              std::uint64_t resolved_cb_addr,
                                              std::uint32_t resolved_cb_num_records,
                                              OnMatch&& on_match) {
    if (stage_idx < 0 || stage_idx > 1 || op.cand_count <= 1u) {
        return 0u;
    }
    const std::uint32_t tex_base = snap.tex_base[stage_idx];
    const std::uint32_t samp_base = snap.samp_base[stage_idx];
    const std::uint32_t cb_base = snap.cb_base[stage_idx];
    const std::uint32_t cb_size_base = snap.cb_size_base[stage_idx];
    if (tex_base + plan.cap_tex_count > snap.values_total ||
        samp_base + plan.cap_samp_count > snap.values_total ||
        cb_base + plan.cap_cb_count > snap.values_total ||
        cb_size_base + plan.cap_cb_count > snap.cb_size_total) {
        return 0u;
    }
    std::uint32_t matches = 0u;
    for (std::uint32_t c = 0; c < op.cand_count; ++c) {
        const std::uint8_t slot = plan.candidates[op.cand_offset + c];
        const std::uint8_t cidx = plan.compact_cands[op.cand_offset + c];
        bool ok = false;
        switch (op.kind) {
        case PlanOpKind::Image: {
            const std::uint64_t obj = snap.values[tex_base + cidx];
            ok = obj && resolved_img_or_samp &&
                 EqualU64x4(resolved_img_or_samp, reinterpret_cast<const void*>(obj + 0x10u));
            break;
        }
        case PlanOpKind::Sampler: {
            const std::uint64_t obj = snap.values[samp_base + cidx];
            ok = obj && resolved_img_or_samp &&
                 EqualU64x2(resolved_img_or_samp, reinterpret_cast<const void*>(obj));
            break;
        }
        case PlanOpKind::ConstBuffer: {
            const std::uint64_t addr = snap.values[cb_base + cidx];
            const std::uint32_t size = snap.cb_sizes[cb_size_base + cidx];
            ok = addr && addr == resolved_cb_addr && ((size + 15u) >> 4) == resolved_cb_num_records;
            break;
        }
        case PlanOpKind::WritableBuf:
        case PlanOpKind::ConstSampler:
        case PlanOpKind::SrvBuffer:
            return 0u;
        }
        if (ok) {
            ++matches;
            on_match(slot);
        }
    }
    return matches;
}

/// Verifies on the game thread (before bypassing PM4 emission) that FillFromCompact is guaranteed
/// to succeed for `stage_idx` on the GPU thread: every required slot is non-null / non-zero and
/// every multi-candidate op's candidates agree on their sharp values.
inline bool CompactStageReady(const CompiledPlan& plan, const CompactFlatSnapshot& snap,
                              int stage_idx, StageNotReadyReason* out_reason = nullptr) {
    const auto fail = [&](StageNotReadyReason why) {
        if (out_reason) {
            *out_reason = why;
        }
        return false;
    };
    if (out_reason) {
        *out_reason = StageNotReadyReason::Ready;
    }
    if (stage_idx < 0 || stage_idx > 1 || !plan.fits_compact ||
        snap.plan_id[stage_idx] != plan.capture_id ||
        snap.tex_count[stage_idx] != plan.cap_tex_count ||
        snap.samp_count[stage_idx] != plan.cap_samp_count ||
        snap.cb_count[stage_idx] != plan.cap_cb_count) {
        return fail(StageNotReadyReason::PlanMismatch);
    }
    const std::uint32_t tex_base = snap.tex_base[stage_idx];
    const std::uint32_t samp_base = snap.samp_base[stage_idx];
    const std::uint32_t cb_base = snap.cb_base[stage_idx];
    const std::uint32_t cb_size_base = snap.cb_size_base[stage_idx];
    if (tex_base + plan.cap_tex_count > snap.values_total ||
        samp_base + plan.cap_samp_count > snap.values_total ||
        cb_base + plan.cap_cb_count > snap.values_total ||
        cb_size_base + plan.cap_cb_count > snap.cb_size_total) {
        return fail(StageNotReadyReason::PlanMismatch);
    }
    const bool is_compute_snap = (snap.flags & CompactFlagCompute) != 0u;
    const std::uint32_t wb_base = is_compute_snap ? snap.tex_base[1] : 0u;
    const std::uint32_t wb_count = is_compute_snap ? snap.tex_count[1] : 0u;
    if (is_compute_snap) {
        if (stage_idx != 0 || wb_count != plan.cap_wb_count ||
            wb_base + plan.cap_wb_count > snap.values_total) {
            return fail(StageNotReadyReason::PlanMismatch);
        }
    } else if (plan.cap_wb_count != 0u) {
        return fail(StageNotReadyReason::WritableBuf);
    }
    if (plan.all_single_cand) {
        for (std::uint32_t i = 0; i < plan.cap_tex_count; ++i) {
            if (!snap.values[tex_base + i]) {
                return fail(StageNotReadyReason::TexNull);
            }
        }
        for (std::uint32_t i = 0; i < plan.cap_samp_count; ++i) {
            if (!snap.values[samp_base + i]) {
                return fail(StageNotReadyReason::SampNull);
            }
        }
        for (std::uint32_t i = 0; i < plan.cap_cb_count; ++i) {
            if (!snap.values[cb_base + i]) {
                return fail(StageNotReadyReason::CbZero);
            }
        }
        if (is_compute_snap) {
            for (std::uint32_t i = 0; i < plan.cap_wb_count; ++i) {
                if (!snap.values[wb_base + i]) {
                    return fail(StageNotReadyReason::CbZero);
                }
            }
        }
        return true;
    }
    for (const PlanOp& op : plan.ops) {
        switch (op.kind) {
        case PlanOpKind::Image: {
            if (op.cand_count == 0) {
                return fail(StageNotReadyReason::PlanMismatch);
            }
            const std::uint64_t first_obj =
                snap.values[tex_base + plan.compact_cands[op.cand_offset]];
            if (!first_obj) {
                return fail(StageNotReadyReason::TexNull);
            }
            if (op.cand_count > 1) {
                std::uint32_t dwords[8];
                std::memcpy(dwords, reinterpret_cast<const void*>(first_obj + 0x10u), sizeof(dwords));
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint64_t obj =
                        snap.values[tex_base + plan.compact_cands[op.cand_offset + c]];
                    if (!obj) {
                        return fail(StageNotReadyReason::TexNull);
                    }
                    if (obj != first_obj &&
                        !EqualU64x4(dwords, reinterpret_cast<const void*>(obj + 0x10u))) {
                        return fail(StageNotReadyReason::TexDisagree);
                    }
                }
            }
            break;
        }
        case PlanOpKind::Sampler: {
            if (op.cand_count == 0) {
                return fail(StageNotReadyReason::PlanMismatch);
            }
            const std::uint64_t first_obj =
                snap.values[samp_base + plan.compact_cands[op.cand_offset]];
            if (!first_obj) {
                return fail(StageNotReadyReason::SampNull);
            }
            if (op.cand_count > 1) {
                std::uint32_t dwords[4];
                std::memcpy(dwords, reinterpret_cast<const void*>(first_obj), sizeof(dwords));
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint64_t obj =
                        snap.values[samp_base + plan.compact_cands[op.cand_offset + c]];
                    if (!obj) {
                        return fail(StageNotReadyReason::SampNull);
                    }
                    if (obj != first_obj &&
                        !EqualU64x2(dwords, reinterpret_cast<const void*>(obj))) {
                        return fail(StageNotReadyReason::SampDisagree);
                    }
                }
            }
            break;
        }
        case PlanOpKind::ConstBuffer: {
            if (op.cand_count == 0) {
                return fail(StageNotReadyReason::PlanMismatch);
            }
            const std::uint8_t first_idx = plan.compact_cands[op.cand_offset];
            const std::uint64_t addr = snap.values[cb_base + first_idx];
            const std::uint32_t size = snap.cb_sizes[cb_size_base + first_idx];
            if (!addr) {
                return fail(StageNotReadyReason::CbZero);
            }
            for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                const std::uint8_t idx = plan.compact_cands[op.cand_offset + c];
                if (snap.values[cb_base + idx] != addr ||
                    snap.cb_sizes[cb_size_base + idx] != size) {
                    return fail(StageNotReadyReason::CbDisagree);
                }
            }
            break;
        }
        case PlanOpKind::WritableBuf: {
            if (!is_compute_snap || op.cand_count == 0) {
                return fail(StageNotReadyReason::WritableBuf);
            }
            const std::uint64_t first_obj =
                snap.values[wb_base + plan.compact_cands[op.cand_offset]];
            if (!first_obj) {
                return fail(StageNotReadyReason::CbZero);
            }
            if (op.cand_count > 1) {
                std::uint32_t dwords[4];
                std::memcpy(dwords, reinterpret_cast<const void*>(first_obj + 0x10u), sizeof(dwords));
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint64_t obj =
                        snap.values[wb_base + plan.compact_cands[op.cand_offset + c]];
                    if (!obj) {
                        return fail(StageNotReadyReason::CbZero);
                    }
                    if (obj != first_obj &&
                        !EqualU64x2(dwords, reinterpret_cast<const void*>(obj + 0x10u))) {
                        return fail(StageNotReadyReason::CbDisagree);
                    }
                }
            }
            break;
        }
        case PlanOpKind::ConstSampler:
            break;
        case PlanOpKind::SrvBuffer: {
            if (!is_compute_snap || op.cand_count == 0) {
                return fail(StageNotReadyReason::CbZero);
            }
            const std::uint64_t first_obj =
                snap.values[tex_base + plan.compact_cands[op.cand_offset]];
            if (!first_obj) {
                return fail(StageNotReadyReason::CbZero);
            }
            if (op.cand_count > 1) {
                std::uint32_t dwords[4];
                std::memcpy(dwords, reinterpret_cast<const void*>(first_obj + 0x10u), sizeof(dwords));
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint64_t obj =
                        snap.values[tex_base + plan.compact_cands[op.cand_offset + c]];
                    if (!obj) {
                        return fail(StageNotReadyReason::CbZero);
                    }
                    if (obj != first_obj &&
                        !EqualU64x2(dwords, reinterpret_cast<const void*>(obj + 0x10u))) {
                        return fail(StageNotReadyReason::CbDisagree);
                    }
                }
            }
            break;
        }
        }
    }
    return true;
}

enum class BypassRejectReason : std::uint8_t {
    Eligible = 0,
    NoPlan = 1,
    UnsafePlan = 2,
    UnseenSig = 3,
    RingFull = 4,
    NoCmdRoom = 5,
    StageNotReady = 6,
};

inline BypassRejectReason CheckStageBypass(const CompiledPlan* plan,
                                           const CompactFlatSnapshot& snap,
                                           int stage_idx,
                                           std::uint64_t spec_sig,
                                           std::uint64_t next_key,
                                           std::uint64_t consumed_key,
                                           std::uint64_t cmdbuf_room_bytes,
                                           StageNotReadyReason* out_ready_reason = nullptr) {
    if (out_ready_reason) {
        *out_ready_reason = StageNotReadyReason::Ready;
    }
    if (!plan) {
        return BypassRejectReason::NoPlan;
    }
    if (!plan->safe_to_bypass) {
        return BypassRejectReason::UnsafePlan;
    }
    if (!CompactStageReady(*plan, snap, stage_idx, out_ready_reason)) {
        return BypassRejectReason::StageNotReady;
    }
    if (!spec_sig || !plan->HasKnownSig(spec_sig)) {
        return BypassRejectReason::UnseenSig;
    }
    if (!HasRingHeadroom(next_key, consumed_key)) {
        return BypassRejectReason::RingFull;
    }
    if (cmdbuf_room_bytes < DefaultBypassCmdRoomBytes) {
        return BypassRejectReason::NoCmdRoom;
    }
    return BypassRejectReason::Eligible;
}

inline bool AddUniqueCapSlot(std::vector<std::uint8_t>& slots, std::uint8_t slot,
                             std::uint32_t max_slot, std::uint8_t& out_idx) {
    if (slot >= max_slot) {
        return false;
    }
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] == slot) {
            out_idx = static_cast<std::uint8_t>(i);
            return true;
        }
    }
    if (slots.size() >= 255u) {
        return false;
    }
    out_idx = static_cast<std::uint8_t>(slots.size());
    slots.push_back(slot);
    return true;
}

inline bool CanPackTwoStages(const CompiledPlan& s0, const CompiledPlan& s1) {
    if (!s0.fits_compact || !s1.fits_compact) {
        return false;
    }
    const std::uint32_t values =
        std::uint32_t(s0.cap_tex_count) + s0.cap_samp_count + s0.cap_cb_count +
        s1.cap_tex_count + s1.cap_samp_count + s1.cap_cb_count;
    const std::uint32_t cb_sizes = std::uint32_t(s0.cap_cb_count) + s1.cap_cb_count;
    return values <= MaxCompactValues && cb_sizes <= MaxCompactCbSizes;
}

inline bool ComputeOpsCoverTail(const CompiledPlan& plan, std::uint32_t ud_size = 16u,
                                bool allow_writable_buf = false) {
    const std::uint32_t total = plan.flat_bufsize_dw;
    if (total <= ud_size) {
        return true;
    }
    const std::uint32_t tail = total - ud_size;
    std::uint64_t mask_lo = 0;
    std::uint64_t mask_hi = 0;
    std::vector<std::uint8_t> covered;
    if (tail > 128u) {
        covered.assign(tail, 0u);
    }
    std::uint32_t remaining = tail;
    for (const PlanOp& op : plan.ops) {
        if ((op.kind == PlanOpKind::WritableBuf || op.kind == PlanOpKind::SrvBuffer) &&
            !allow_writable_buf) {
            return false;
        }
        const std::uint32_t mask = op.load_mask;
        for (std::uint32_t i = 0; i < op.dword_count; ++i) {
            if (!(mask & (1u << i))) {
                continue;
            }
            const std::uint32_t off = op.offsets[i];
            if (off < ud_size || off >= total) {
                continue;
            }
            const std::uint32_t rel = off - ud_size;
            if (tail <= 128u) {
                if (rel < 64u) {
                    const std::uint64_t bit = 1ull << rel;
                    if (!(mask_lo & bit)) {
                        mask_lo |= bit;
                        --remaining;
                    }
                } else {
                    const std::uint64_t bit = 1ull << (rel - 64u);
                    if (!(mask_hi & bit)) {
                        mask_hi |= bit;
                        --remaining;
                    }
                }
            } else if (!covered[rel]) {
                covered[rel] = 1u;
                --remaining;
            }
        }
    }
    return remaining == 0u;
}

inline bool PrepareFlatBuffer(std::vector<std::uint32_t>& flat,
                              std::uint32_t flat_bufsize_dw,
                              std::span<const std::uint32_t> user_data,
                              bool skip_tail_zero = false) {
    if (flat_bufsize_dw < user_data.size()) {
        return false;
    }
    const bool size_matches = flat.size() == flat_bufsize_dw;
    if (!size_matches) {
        flat.resize(flat_bufsize_dw);
    }
    const std::size_t ud_n = user_data.size();
    if (ud_n == 16u) {
        std::memcpy(flat.data(), user_data.data(), 64u);
    } else if (ud_n) {
        std::memcpy(flat.data(), user_data.data(), ud_n * sizeof(std::uint32_t));
    }
    if (flat_bufsize_dw > ud_n && !(skip_tail_zero && size_matches)) {
        std::memset(flat.data() + ud_n, 0, (flat_bufsize_dw - ud_n) * sizeof(std::uint32_t));
    }
    return true;
}

inline void ScatterPlanDwords(const PlanOp& op, const std::uint32_t* dwords,
                              std::vector<std::uint32_t>& flat) {
    const std::uint32_t mask = op.load_mask;
    for (std::uint32_t i = 0; i < op.dword_count; ++i) {
        if (mask & (1u << i)) {
            flat[op.offsets[i]] = dwords[i];
        }
    }
}

inline void PackConstBufferDwords(const std::uint32_t raw[4], std::uint64_t addr,
                                  std::uint32_t size, std::uint32_t out[4]) {
    out[0] = static_cast<std::uint32_t>(addr);
    out[1] = (raw[1] & 0xffffff00u) | static_cast<std::uint32_t>((addr >> 32) & 0xffu);
    out[2] = (size + 15u) >> 4;
    out[3] = raw[3];
}

/// Walks up to 16 previous CompiledPlan versions linked via `prev_plan` to find the plan whose
/// `capture_id` matches `snap.plan_id[stage_idx]`. Returns `plan` if already matching or if no
/// ancestor matches within the hop limit.
inline const CompiledPlan* MatchPlanForSnapshot(const CompiledPlan* plan,
                                                const CompactFlatSnapshot& snap,
                                                int stage_idx) {
    if (!plan || stage_idx < 0 || stage_idx > 1) {
        return plan;
    }
    const std::uint64_t target_id = snap.plan_id[stage_idx];
    if (!target_id || plan->capture_id == target_id) {
        return plan;
    }
    const CompiledPlan* cur = plan->prev_plan;
    for (int hop = 0; hop < 16 && cur; ++hop) {
        if (cur->capture_id == target_id) {
            return cur;
        }
        cur = cur->prev_plan;
    }
    return plan;
}

inline bool FillFromCompact(const CompiledPlan& plan,
                            const CompactFlatSnapshot& snap,
                            int stage_idx,
                            std::span<const std::uint32_t> user_data,
                            std::vector<std::uint32_t>& flat,
                            bool allow_first_on_disagree = false) {
    if (stage_idx < 0 || stage_idx > 1 || !plan.fits_compact ||
        snap.plan_id[stage_idx] != plan.capture_id ||
        snap.tex_count[stage_idx] != plan.cap_tex_count ||
        snap.samp_count[stage_idx] != plan.cap_samp_count ||
        snap.cb_count[stage_idx] != plan.cap_cb_count) {
        return false;
    }
    const std::uint32_t tex_base = snap.tex_base[stage_idx];
    const std::uint32_t samp_base = snap.samp_base[stage_idx];
    const std::uint32_t cb_base = snap.cb_base[stage_idx];
    const std::uint32_t cb_size_base = snap.cb_size_base[stage_idx];
    const bool is_compute_snap = (snap.flags & CompactFlagCompute) != 0u;
    const std::uint32_t wb_base = is_compute_snap ? snap.tex_base[1] : 0u;
    const std::uint32_t wb_count = is_compute_snap ? snap.tex_count[1] : 0u;
    if (tex_base + plan.cap_tex_count > snap.values_total ||
        samp_base + plan.cap_samp_count > snap.values_total ||
        cb_base + plan.cap_cb_count > snap.values_total ||
        cb_size_base + plan.cap_cb_count > snap.cb_size_total) {
        return false;
    }
    if (is_compute_snap) {
        if (stage_idx != 0 || wb_count != plan.cap_wb_count ||
            wb_base + plan.cap_wb_count > snap.values_total) {
            return false;
        }
    } else if (plan.cap_wb_count != 0u) {
        return false;
    }
    if (!PrepareFlatBuffer(flat, plan.flat_bufsize_dw, user_data,
                           plan.ops_cover_tail && user_data.size() >= 16u)) {
        return false;
    }
    for (const PlanOp& op : plan.ops) {
        switch (op.kind) {
        case PlanOpKind::Image: {
            if (op.cand_count == 0) {
                return false;
            }
            const std::uint64_t first_obj =
                snap.values[tex_base + plan.compact_cands[op.cand_offset]];
            if (!first_obj) {
                return false;
            }
            std::uint32_t dwords[8];
            const std::uint32_t* src = reinterpret_cast<const std::uint32_t*>(first_obj + 0x10u);
            if (!allow_first_on_disagree && !plan.all_single_cand && op.cand_count > 1u) {
                std::memcpy(dwords, src, sizeof(dwords));
                src = dwords;
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint64_t obj =
                        snap.values[tex_base + plan.compact_cands[op.cand_offset + c]];
                    if (!obj) {
                        return false;
                    }
                    if (obj != first_obj &&
                        !EqualU64x4(dwords, reinterpret_cast<const void*>(obj + 0x10u))) {
                        return false;
                    }
                }
            }
            if (op.contiguous && op.dword_count == 8u &&
                std::uint32_t(op.offsets[0]) + 8u <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], src, 32u);
            } else if (op.contiguous && op.dword_count <= 8u &&
                       std::uint32_t(op.offsets[0]) + op.dword_count <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], src, std::size_t(op.dword_count) * 4u);
            } else {
                ScatterPlanDwords(op, src, flat);
            }
            break;
        }
        case PlanOpKind::Sampler: {
            if (op.cand_count == 0) {
                return false;
            }
            const std::uint64_t first_obj =
                snap.values[samp_base + plan.compact_cands[op.cand_offset]];
            if (!first_obj) {
                return false;
            }
            std::uint32_t dwords[4];
            const std::uint32_t* src = reinterpret_cast<const std::uint32_t*>(first_obj);
            if (!allow_first_on_disagree && !plan.all_single_cand && op.cand_count > 1u) {
                std::memcpy(dwords, src, sizeof(dwords));
                src = dwords;
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint64_t obj =
                        snap.values[samp_base + plan.compact_cands[op.cand_offset + c]];
                    if (!obj) {
                        return false;
                    }
                    if (obj != first_obj &&
                        !EqualU64x2(dwords, reinterpret_cast<const void*>(obj))) {
                        return false;
                    }
                }
            }
            if (op.contiguous && op.dword_count == 4u &&
                std::uint32_t(op.offsets[0]) + 4u <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], src, 16u);
            } else if (op.contiguous && op.dword_count <= 4u &&
                       std::uint32_t(op.offsets[0]) + op.dword_count <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], src, std::size_t(op.dword_count) * 4u);
            } else {
                ScatterPlanDwords(op, src, flat);
            }
            break;
        }
        case PlanOpKind::ConstBuffer: {
            if (op.cand_count == 0) {
                return false;
            }
            const std::uint8_t first_idx = plan.compact_cands[op.cand_offset];
            const std::uint64_t addr = snap.values[cb_base + first_idx];
            const std::uint32_t size = snap.cb_sizes[cb_size_base + first_idx];
            if (!addr) {
                return false;
            }
            if (!allow_first_on_disagree && !plan.all_single_cand && op.cand_count > 1u) {
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint8_t idx = plan.compact_cands[op.cand_offset + c];
                    if (snap.values[cb_base + idx] != addr ||
                        snap.cb_sizes[cb_size_base + idx] != size) {
                        return false;
                    }
                }
            }
            if (op.contiguous && op.dword_count == 4u &&
                std::uint32_t(op.offsets[0]) + 4u <= plan.flat_bufsize_dw) {
                PackConstBufferDwords(op.raw, addr, size, &flat[op.offsets[0]]);
            } else {
                std::uint32_t dwords[4];
                PackConstBufferDwords(op.raw, addr, size, dwords);
                ScatterPlanDwords(op, dwords, flat);
            }
            break;
        }
        case PlanOpKind::WritableBuf: {
            if (!is_compute_snap || op.cand_count == 0) {
                return false;
            }
            const std::uint64_t first_obj =
                snap.values[wb_base + plan.compact_cands[op.cand_offset]];
            if (!first_obj) {
                return false;
            }
            std::uint32_t dwords[4];
            const std::uint32_t* src = reinterpret_cast<const std::uint32_t*>(first_obj + 0x10u);
            if (!allow_first_on_disagree && !plan.all_single_cand && op.cand_count > 1u) {
                std::memcpy(dwords, src, sizeof(dwords));
                src = dwords;
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint64_t obj =
                        snap.values[wb_base + plan.compact_cands[op.cand_offset + c]];
                    if (!obj) {
                        return false;
                    }
                    if (obj != first_obj &&
                        !EqualU64x2(dwords, reinterpret_cast<const void*>(obj + 0x10u))) {
                        return false;
                    }
                }
            }
            if (op.contiguous && op.dword_count == 4u &&
                std::uint32_t(op.offsets[0]) + 4u <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], src, 16u);
            } else if (op.contiguous && op.dword_count <= 4u &&
                       std::uint32_t(op.offsets[0]) + op.dword_count <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], src, std::size_t(op.dword_count) * 4u);
            } else {
                ScatterPlanDwords(op, src, flat);
            }
            break;
        }
        case PlanOpKind::ConstSampler: {
            if (op.contiguous && op.dword_count == 4u &&
                std::uint32_t(op.offsets[0]) + 4u <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], op.raw, 16u);
            } else if (op.contiguous && op.dword_count <= 4u &&
                       std::uint32_t(op.offsets[0]) + op.dword_count <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], op.raw, std::size_t(op.dword_count) * 4u);
            } else {
                ScatterPlanDwords(op, op.raw, flat);
            }
            break;
        }
        case PlanOpKind::SrvBuffer: {
            if (!is_compute_snap || op.cand_count == 0) {
                return false;
            }
            const std::uint64_t first_obj =
                snap.values[tex_base + plan.compact_cands[op.cand_offset]];
            if (!first_obj) {
                return false;
            }
            std::uint32_t dwords[4];
            const std::uint32_t* src = reinterpret_cast<const std::uint32_t*>(first_obj + 0x10u);
            if (!allow_first_on_disagree && !plan.all_single_cand && op.cand_count > 1u) {
                std::memcpy(dwords, src, sizeof(dwords));
                src = dwords;
                for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                    const std::uint64_t obj =
                        snap.values[tex_base + plan.compact_cands[op.cand_offset + c]];
                    if (!obj) {
                        return false;
                    }
                    if (obj != first_obj &&
                        !EqualU64x2(dwords, reinterpret_cast<const void*>(obj + 0x10u))) {
                        return false;
                    }
                }
            }
            if (op.contiguous && op.dword_count == 4u &&
                std::uint32_t(op.offsets[0]) + 4u <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], src, 16u);
            } else if (op.contiguous && op.dword_count <= 4u &&
                       std::uint32_t(op.offsets[0]) + op.dword_count <= plan.flat_bufsize_dw) {
                std::memcpy(&flat[op.offsets[0]], src, std::size_t(op.dword_count) * 4u);
            } else {
                ScatterPlanDwords(op, src, flat);
            }
            break;
        }
        }
    }
    return true;
}

/// Flat open-addressed table mapping CgShader::code_address -> const CompiledPlan*.
/// Ambiguous addresses (multiple programs sharing a code_address) map to nullptr sentinel.
struct CaptureTable {
    struct Entry {
        std::uint64_t code_address = 0; // 0 = empty
        const CompiledPlan* plan = nullptr;
    };
    std::vector<Entry> entries;
    std::size_t mask = 0;

    static std::size_t HashCode(std::uint64_t addr) {
        std::uint64_t h = addr * 0x9e3779b97f4a7c15ull;
        return std::size_t(h ^ (h >> 32));
    }

    void Init(std::size_t expected) {
        std::size_t cap = 64;
        while (cap < expected * 2u) {
            cap <<= 1u;
        }
        entries.assign(cap, Entry{});
        mask = cap - 1u;
    }

    void Insert(std::uint64_t code_address, const CompiledPlan* plan) {
        if (!code_address || entries.empty()) {
            return;
        }
        std::size_t idx = HashCode(code_address) & mask;
        for (std::size_t step = 0; step < entries.size(); ++step) {
            Entry& e = entries[idx];
            if (e.code_address == 0) {
                e.code_address = code_address;
                e.plan = plan;
                return;
            }
            if (e.code_address == code_address) {
                if (e.plan != plan) {
                    // Truly ambiguous code_address (two different programs): disable compact capture.
                    e.plan = nullptr;
                }
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }

    const CompiledPlan* Find(std::uint64_t code_address) const {
        if (!code_address || entries.empty()) {
            return nullptr;
        }
        std::size_t idx = HashCode(code_address) & mask;
        for (std::size_t step = 0; step < entries.size(); ++step) {
            const Entry& e = entries[idx];
            if (e.code_address == code_address) {
                return e.plan;
            }
            if (e.code_address == 0) {
                return nullptr;
            }
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }
};

// ---- Stage 5B/5C: DirectDrawRecord / DirectDispatchRecord & shadow state ----

constexpr std::size_t DirectDrawSlots = 1u << 14;    // 16384
constexpr std::size_t DirectDispatchSlots = 1u << 11; // 2048
constexpr std::uint64_t DirectDrawMinFree = 512u;
constexpr std::uint64_t DirectDispatchMinFree = 64u;

inline bool HasDirectRingHeadroom(std::uint64_t next_key, std::uint64_t consumed_key,
                                  std::size_t slots = DirectDrawSlots,
                                  std::uint64_t min_free = DirectDrawMinFree) {
    if (min_free >= slots) {
        return false;
    }
    if (next_key < consumed_key) {
        return false;
    }
    return (next_key - consumed_key) < (slots - min_free);
}

/// Exact table from CG::GraphicsContext::drawIndirect / drawIndexedIndirect (0x21699d0/0x2169ab0):
/// maps binder+0x00 mode dword to libGnm's base_vtx_loc SGPR offset.
inline std::uint32_t DirectIndirectBaseVtxLoc(std::uint32_t binder_mode) {
    if (binder_mode == 0u || binder_mode == 0x200u) {
        return 2u;
    }
    if (binder_mode == 0x45u || binder_mode == 0xadu) {
        return 6u;
    }
    return 4u;
}

namespace DirectDirty {
constexpr std::uint32_t Ia = 1u << 0;
constexpr std::uint32_t Rast = 1u << 1;
constexpr std::uint32_t Viewport = 1u << 2;
constexpr std::uint32_t Scissor = 1u << 3;
constexpr std::uint32_t Blend = 1u << 4;
constexpr std::uint32_t DepthStencil = 1u << 5;
constexpr std::uint32_t RtDt = 1u << 6;
constexpr std::uint32_t BlendColor = 1u << 7;
constexpr std::uint32_t DepthBounds = 1u << 8;
constexpr std::uint32_t StencilRef = 1u << 9;
constexpr std::uint32_t Vs = 1u << 10;
constexpr std::uint32_t Ps = 1u << 11;
constexpr std::uint32_t Vb = 1u << 12;
constexpr std::uint32_t Index = 1u << 13;
constexpr std::uint32_t Prog = 1u << 14;
constexpr std::uint32_t All = (1u << 15) - 1u;
/// Independent compute dirty bit (excluded from graphics `All` so graphics shadow stays isolated).
constexpr std::uint32_t Cs = 1u << 15;
} // namespace DirectDirty

// ---- Stage 5C-Max: per-reason reject counters, learned state caches, and direct VB V# update ----

enum class DirectRejectReason : std::uint8_t {
    TessOrGs = 0,
    EmbeddedCb = 1,
    NoPlan = 2,
    UnseenSig = 3,
    RingFull = 4,
    NoCmdRoom = 5,
    RtDtChanged = 6,
    VsPsCache = 7,
    RastCache = 8,
    BlendCache = 9,
    DsCache = 10,
    Vb = 11,
    ManagedIdx = 12,
    ManagedVb = 13,
    Count = 14,
};

inline const char* DirectRejectReasonName(DirectRejectReason r) {
    static constexpr const char* kNames[static_cast<std::size_t>(DirectRejectReason::Count)] = {
        "tess", "emb", "plan", "sig", "ring", "cmd", "rt_dt",
        "prog", "rast", "blend", "ds", "vb", "midx", "mvb",
    };
    const auto idx = static_cast<std::size_t>(r);
    return idx < static_cast<std::size_t>(DirectRejectReason::Count) ? kNames[idx] : "?";
}

enum class DirectPlanRejectSub : std::uint8_t {
    MissingPlan = 0,
    UnsafeDirect = 1,
    PackOverflow = 2,
    NotReady = 3,
    Count = 4,
};

enum class DirectRtDtRejectSub : std::uint8_t {
    Match = 0,
    NotSynced = 1,
    CmdbufReset = 2,
    PtrOnly = 3,
    BaseExtent = 4,
    Count = 5,
};

constexpr std::uint32_t MaxDirectVbDescs = 16u;
constexpr std::uint32_t MaxDirectVbDirect = 4u;
constexpr std::uint32_t MaxGpuVbTableSlots = 64u;
constexpr std::uint32_t DirectProgWords = 20u; // sizeof(AmdGpu::ShaderProgram) / 4

struct DirectRastSnapshot {
    std::uint32_t clipper_control = 0;
    std::uint32_t polygon_control = 0;
    std::uint32_t poly_offset[5] = {};
    std::uint32_t mode_control = 0;
    std::uint32_t line_control = 0;
    std::uint32_t aa_config = 0;
};

struct DirectBlendSnapshot {
    std::uint32_t blend_control[8] = {};
    std::uint32_t color_control = 0;
    std::uint32_t color_target_mask = 0;
};

struct DirectDsSnapshot {
    std::uint32_t depth_control = 0;
    std::uint32_t depth_render_control = 0;
    std::uint32_t depth_render_override = 0;
    std::uint32_t stencil_control = 0;
    std::uint32_t stencil_ref_front_mask = 0; // bits [23:8] only; ref merged into [7:0] & [31:24]
    std::uint32_t stencil_ref_back_mask = 0;
};

struct DirectProgSnapshot {
    std::uint32_t vs_program[DirectProgWords] = {};
    std::uint32_t ps_program[DirectProgWords] = {};
    std::uint32_t stage_enable = 0;
    std::uint32_t ps_input_addr = 0;
    std::uint32_t ps_input_ena = 0;
    std::uint32_t ps_inputs[32] = {};
    std::uint32_t vs_output_config = 0;
    std::uint32_t vs_output_control = 0;
    std::uint32_t barycentric_control = 0;
    std::uint32_t num_interp = 0;
    std::uint32_t shader_pos_format = 0;
    std::uint32_t z_export_format = 0;
    std::uint32_t color_export_format = 0;
    std::uint32_t color_shader_mask = 0;
    std::uint32_t depth_shader_control = 0;
    std::uint32_t vgt_instance_step_rate_0 = 0;
    std::uint32_t vgt_instance_step_rate_1 = 0;
    std::uint32_t enable_primitive_restart = 0;
    std::uint32_t primitive_restart_index = 0;
};

struct DirectVbDescEntry {
    std::uint8_t desc_idx = 0;  // table descriptor index (absolute, >= vb_table_start)
    std::uint8_t reg_info = 0;  // direct user_data SGPR index (0..12) when is_direct == 1
    std::uint8_t is_direct = 0; // 1 = binder+0x25b0, 0 = binder+0x25b4
    std::uint8_t pad = 0;
    std::uint32_t tmpl[4] = {};
    std::uint64_t tmpl_base = 0;
};

struct DirectVbSlotRange {
    std::uint8_t slot = 0;        // CgDrawState VB slot (0..31)
    std::uint8_t first_entry = 0; // index into DirectProgVbMap::entries
    std::uint8_t entry_count = 0;
    std::uint8_t pad = 0;
};

struct DirectProgVbMap {
    std::uint32_t direct_mask = 0;
    std::uint32_t table_mask = 0;
    std::uint8_t vb_table_start = 0;
    std::uint8_t vb_table_count = 0;
    std::uint8_t vb_table_reg = 0xffu;
    std::uint8_t slot_count = 0;
    std::uint8_t entry_count = 0;
    std::uint8_t supported = 0;
    std::uint8_t vs_has_emb_cb = 0;
    std::uint8_t ps_has_emb_cb = 0;
    std::uint32_t init_table[MaxDirectVbDescs][4] = {};
    DirectVbSlotRange slots[MaxDirectVbDescs] = {};
    DirectVbDescEntry entries[MaxDirectVbDescs] = {};
};

/// Exact V# builder matching CG::ResourceBinder::commitVertexBuffers (0x26cfeaa..0x26cff2a)
/// and libGnm's setBase (0x1070710), setStride (0x1070730), setNumRecords (0x10707b0),
/// setResourceMemoryType (0x10710c0).
inline void BuildDirectVbSharp(const std::uint32_t tmpl[4], std::uint64_t tmpl_base,
                               std::uint64_t buf_base, std::uint32_t buf_size,
                               std::uint32_t stride, std::uint32_t offset,
                               bool managed, std::uint32_t out[4]) {
    const std::uint64_t addr = buf_base + tmpl_base + offset;
    const std::uint32_t num_records = stride ? (buf_size / stride) : 0u;
    const std::uint32_t fmt_flags = managed ? 0x6e0001u : 0x100000u;
    const std::uint32_t esi = fmt_flags >> 16;
    const std::uint32_t ecx = fmt_flags & 1u;
    const std::uint32_t d3_mtype = ((esi >> 2) & 4u) << 27;
    const std::uint32_t d1_swiz = ((esi & 3u) << 14) | (ecx ? 0x3000u : 0u);
    out[0] = static_cast<std::uint32_t>(addr);
    out[1] = (tmpl[1] & 0xc0000000u) |
             static_cast<std::uint32_t>((addr >> 32) & 0xfffu) |
             ((stride << 16) & 0x3fff0000u) |
             d1_swiz;
    out[2] = num_records;
    out[3] = (tmpl[3] & 0xc7ffffffu) | d3_mtype;
}

constexpr std::uint32_t DirectCbWords = 11u; // rt+0x10 .. rt+0x3b (base..fmask_slice)
constexpr std::uint32_t DirectDbWords = 8u;  // dt+0x10 .. dt+0x2f (z_info..depth_slice)

struct DirectRtDtSnapshot {
    std::uint8_t rt_valid_mask = 0;
    std::uint8_t dt_valid = 0;
    std::uint8_t aa_samples = 0; // max num_samples_log2 across active RTs (or DB if no RT)
    std::uint8_t pad = 0;
    std::uint32_t cb_regs[8][DirectCbWords] = {};
    std::uint32_t cb_extent[8] = {};
    std::uint32_t db_regs[DirectDbWords] = {};
    std::uint32_t db_view = 0;          // dt+0x10 + 0x20 -> ctx reg 0x02
    std::uint32_t db_htile_base = 0;    // dt+0x10 + 0x24 -> ctx reg 0x05
    std::uint32_t db_htile_surface = 0; // dt+0x10 + 0x28 -> ctx reg 0x2af
    std::uint32_t db_depth_info = 0;    // dt+0x10 + 0x2c -> ctx reg 0x0f
    std::uint32_t db_extent = 0;        // dt+0x10 + 0x30 -> extent hint
};

/// Fast-clear-eliminate predicate derived from CG::OutputMergerState::apply (0x26d22b1)
/// and the RT switch-away helper (0x26b5ab0..0x26b5b60):
/// - meta[0x3b] & 0x8b, (rt[0x40] - 1) <= 7
/// - cmask_fc (rt[0x21] bit 5) == 1 && fmask_comp (rt[0x21] bit 6) == 0
/// - (meta[0x3d] & 0x20) == 0 (not already clear-eliminated; 0x26b5b5b tests (meta+0x18)+0x25)
inline bool ColorTargetNeedsFastClearElim(std::uint8_t meta_3b, std::uint8_t meta_3d,
                                          std::uint32_t rt_40, std::uint8_t rt_21) {
    return (meta_3b & 0x8bu) != 0u && (rt_40 - 1u) <= 7u &&
           ((rt_21 >> 5) & 1u) != 0u && ((rt_21 >> 6) & 1u) == 0u &&
           (meta_3d & 0x20u) == 0u;
}

/// HTILE depth-decompress predicate derived from CG::OutputMergerState::apply (0x26d237a)
/// and the DT switch-away helper (0x26b684f..0x26b686b):
/// - meta[0x3b] & 0x08, dt[0x5c] == 0, (dt[0x48] - 1) <= 5
/// - tile_surface_en (dt[0x13] bit 5, db_regs[0] bit 29) == 1
/// - (meta[0x3d] & 0x20) == 0 (not already decompressed; 0x26b6866 tests (meta+0x18)+0x25)
inline bool DepthTargetNeedsHtileDecompress(std::uint8_t meta_3b, std::uint8_t meta_3d,
                                            std::uint32_t dt_48, std::uint32_t dt_5c,
                                            std::uint8_t dt_13) {
    return (meta_3b & 0x08u) != 0u && dt_5c == 0u && (dt_48 - 1u) <= 5u &&
           ((dt_13 >> 5) & 1u) != 0u && (meta_3d & 0x20u) == 0u;
}

/// Fast-clear / resolve check derived from CG::OutputMergerState::apply (0x26d2230):
/// - any changed old ColorTarget needing fast-clear eliminate (0x26b5a70)
/// - changed old DepthTarget needing HTILE decompress (0x26b6810)
/// - OM+0x188 pending clear-word bits for active color/depth targets
/// - OM+0xff / OM+0x147 override bits 0..1 or mismatch in bits 2..4.
inline bool DirectRtDtHasPendingResolve(bool any_rt_fast_clear_elim,
                                        bool dt_htile_decompress,
                                        std::uint8_t active_rt_mask,
                                        std::uint32_t om_flags_188 = 0u,
                                        std::uint8_t om_override_ff = 0u,
                                        std::uint8_t om_override_147 = 0u) {
    const std::uint32_t clear_mask = (static_cast<std::uint32_t>(active_rt_mask) << 4) | 0x0cu;
    return any_rt_fast_clear_elim || dt_htile_decompress ||
           (om_flags_188 & clear_mask) != 0u || (om_override_ff & 0x03u) != 0u ||
           (om_override_147 & 0x03u) != 0u || ((om_override_ff ^ om_override_147) & 0x1cu) != 0u;
}

inline std::uint8_t ComputeDirectRtDtSamples(const DirectRtDtSnapshot& s) {
    std::uint8_t samples = 0u;
    bool any_rt = false;
    for (int i = 0; i < 8; ++i) {
        if (s.rt_valid_mask & (1u << i)) {
            any_rt = true;
            const std::uint8_t rt_s = static_cast<std::uint8_t>((s.cb_regs[i][5] >> 12) & 0x7u);
            if (rt_s > samples) {
                samples = rt_s;
            }
        }
    }
    if (!any_rt && s.dt_valid) {
        samples = static_cast<std::uint8_t>((s.db_regs[0] >> 2) & 0x3u);
    }
    return samples;
}

inline std::uint64_t HashStateBytes(const void* data, std::size_t size,
                                    std::uint64_t seed = 0xcbf29ce484222325ull) {
    std::uint64_t h = seed;
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        std::uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; i < size; ++i) {
        h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h | 1ull;
}

inline std::uint64_t HashDirectRtDt(const DirectRtDtSnapshot& s) {
    return HashStateBytes(&s, sizeof(s), 0x5254445443414348ull);
}

/// Fixed-capacity open-addressed snapshot cache.
/// - Cold miss Store() is single-writer (or externally serialized by caller mutex).
/// - Hot path Has() / Load() is 100% lock-free using acquire/release + per-slot seqlock.
template <typename T, std::size_t Cap>
struct DirectStateCache {
    static_assert((Cap & (Cap - 1u)) == 0u && Cap >= 16u, "Cap must be a power of 2 >= 16");
    static constexpr std::size_t Mask = Cap - 1u;

    struct Slot {
        std::atomic<std::uint64_t> key{0};
        std::atomic<std::uint32_t> seq{0}; // odd while writing
        T val{};
    };

    std::vector<Slot> slots;
    std::atomic<std::size_t> count{0};

    DirectStateCache() : slots(Cap) {}

    static std::size_t SlotIndex(std::uint64_t key) {
        std::uint64_t h = key * 0x9e3779b97f4a7c15ull;
        return static_cast<std::size_t>(h ^ (h >> 32)) & Mask;
    }

    bool Has(std::uint64_t key) const {
        if (!key) {
            return false;
        }
        std::size_t idx = SlotIndex(key);
        for (std::size_t step = 0; step < Cap; ++step) {
            const std::uint64_t k = slots[idx].key.load(std::memory_order_acquire);
            if (k == key) {
                return true;
            }
            if (k == 0) {
                return false;
            }
            idx = (idx + 1u) & Mask;
        }
        return false;
    }

    bool Load(std::uint64_t key, T& out) const {
        if (!key) {
            return false;
        }
        std::size_t idx = SlotIndex(key);
        for (std::size_t step = 0; step < Cap; ++step) {
            const Slot& slot = slots[idx];
            const std::uint64_t k = slot.key.load(std::memory_order_acquire);
            if (k == key) {
                for (int attempt = 0; attempt < 4; ++attempt) {
                    const std::uint32_t s = slot.seq.load(std::memory_order_acquire);
                    if (s & 1u) {
                        continue;
                    }
                    out = slot.val;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (slot.seq.load(std::memory_order_relaxed) == s) {
                        return true;
                    }
                }
                return false;
            }
            if (k == 0) {
                return false;
            }
            idx = (idx + 1u) & Mask;
        }
        return false;
    }

    /// Zero-copy pointer lookup for write-once caches (Clear() must never run concurrently).
    /// Pairs acquire load of slot.key with release store after slot.val is written.
    const T* FindPtr(std::uint64_t key) const {
        if (!key) {
            return nullptr;
        }
        std::size_t idx = SlotIndex(key);
        for (std::size_t step = 0; step < Cap; ++step) {
            const Slot& slot = slots[idx];
            const std::uint64_t k = slot.key.load(std::memory_order_acquire);
            if (k == key) {
                return &slot.val;
            }
            if (k == 0) {
                return nullptr;
            }
            idx = (idx + 1u) & Mask;
        }
        return nullptr;
    }

    /// Returns true if inserted, false if already present or cache at load limit.
    /// Caller must serialize concurrent Store() calls (single writer or external mutex).
    bool Store(std::uint64_t key, const T& val) {
        if (!key) {
            return false;
        }
        std::size_t idx = SlotIndex(key);
        for (std::size_t step = 0; step < Cap; ++step) {
            Slot& slot = slots[idx];
            const std::uint64_t k = slot.key.load(std::memory_order_relaxed);
            if (k == key) {
                return false;
            }
            if (k == 0) {
                if (count.load(std::memory_order_relaxed) >= (Cap * 3u) / 4u) {
                    return false;
                }
                const std::uint32_t s = slot.seq.load(std::memory_order_relaxed);
                slot.seq.store(s + 1u, std::memory_order_release);
                std::atomic_thread_fence(std::memory_order_release);
                slot.val = val;
                slot.seq.store(s + 2u, std::memory_order_release);
                slot.key.store(key, std::memory_order_release);
                count.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            idx = (idx + 1u) & Mask;
        }
        return false;
    }

    void Clear() {
        for (auto& slot : slots) {
            slot.key.store(0, std::memory_order_release);
            slot.seq.store(0, std::memory_order_release);
        }
        count.store(0, std::memory_order_release);
    }
};

struct DirectLearnMeta {
    std::uint64_t key = 0;
    std::uint64_t prog_key = 0;
    std::uint64_t rast_key = 0;
    std::uint64_t blend_key = 0;
    std::uint64_t ds_key = 0;
    std::uint32_t valid = 0;
    std::uint32_t pad = 0;
};

struct alignas(64) DirectLearnSlot {
    std::atomic<std::uint32_t> sequence{0};
    std::uint32_t pad = 0;
    DirectLearnMeta meta{};
};
static_assert(sizeof(DirectLearnSlot) == 64u, "DirectLearnSlot must be one cache line");

inline bool WriteDirectLearnSlot(DirectLearnSlot* ring, std::uint64_t key,
                                 const DirectLearnMeta& meta) {
    if (!ring || !key) {
        return false;
    }
    DirectLearnSlot& slot = ring[std::size_t(key) & (CompactSlots - 1u)];
    std::uint32_t s = slot.sequence.load(std::memory_order_relaxed);
    if ((s & 1u) ||
        !slot.sequence.compare_exchange_strong(s, s + 1u, std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
    slot.meta = meta;
    slot.meta.key = key;
    slot.meta.valid = 1u;
    slot.sequence.store(s + 2u, std::memory_order_release);
    return true;
}

inline bool ReadDirectLearnSlot(const DirectLearnSlot* ring, std::uint64_t key,
                                DirectLearnMeta& out) {
    if (!ring || !key) {
        return false;
    }
    const DirectLearnSlot& slot = ring[std::size_t(key) & (CompactSlots - 1u)];
    for (int attempt = 0; attempt < 4; ++attempt) {
        const std::uint32_t s = slot.sequence.load(std::memory_order_acquire);
        if (s & 1u) {
            continue;
        }
        const std::uint64_t seen_key = slot.meta.key;
        if (seen_key == key) {
            out = slot.meta;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.sequence.load(std::memory_order_relaxed) == s) {
            return seen_key == key && out.valid != 0u;
        }
    }
    return false;
}

constexpr std::uint32_t DirectDrawFlagIndexed = 1u << 0;
constexpr std::uint32_t DirectDrawFlagIndirect = 1u << 1;
constexpr std::uint32_t DirectDrawFlagInstanced = 1u << 2;
constexpr std::uint32_t DirectDrawFlagHasRast = 1u << 3;
constexpr std::uint32_t DirectDrawFlagScissorEnable = 1u << 4;
constexpr std::uint32_t DirectDrawFlagHasBlend = 1u << 5;
constexpr std::uint32_t DirectDrawFlagHasDepthStencil = 1u << 6;
constexpr std::uint32_t DirectDrawFlagHasCompact = 1u << 7;
constexpr std::uint32_t DirectDrawFlagHasColorControl = 1u << 8;
constexpr std::uint32_t DirectDrawFlagHasPrimRestart = 1u << 9;
constexpr std::uint32_t DirectDrawFlagHasBaseVertex = 1u << 10;
constexpr std::uint32_t DirectDrawFlagHasVbDirect = 1u << 11;
constexpr std::uint32_t DirectDrawFlagHasVbTable = 1u << 12;
constexpr std::uint32_t DirectDrawFlagHasClear = 1u << 13;

constexpr std::uint32_t DirectDispatchFlagIndirect = 1u << 0;
constexpr std::uint32_t DirectDispatchFlagHasCompact = 1u << 1;

struct DirectDrawState {
    std::uint32_t flags = 0;
    std::uint32_t dirty = 0;
    std::uint64_t key = 0;
    std::uint8_t method = 0;
    std::uint8_t rt_valid_mask = 0;
    std::uint8_t dt_valid = 0;
    std::uint8_t stencil_ref = 0;
    // IA
    std::uint32_t topology = 0;
    std::uint32_t index_format = 0;
    std::uint32_t index_count = 0;
    std::uint32_t instance_count = 0;
    std::uint32_t base_vertex = 0;
    std::uint32_t index_offset = 0;
    std::uint32_t prim_restart_enable = 0;
    std::uint32_t prim_restart_index = 0;
    std::uint64_t index_base = 0;
    std::uint64_t input_layout = 0;
    // State block pointers (used for delta-encoded shadow comparisons)
    std::uint64_t rast_ptr = 0;
    std::uint64_t blend_ptr = 0;
    std::uint64_t ds_ptr = 0;
    // Rasterizer
    std::uint32_t clip_control = 0;
    std::uint32_t polygon_control = 0;
    // Dynamic viewport/scissor 0
    float viewport[6] = {};
    std::int32_t scissor[4] = {};
    // Output merger: blend & depth-stencil
    std::uint32_t target_mask = 0;
    std::uint32_t color_control = 0;
    std::uint32_t blend_control[8] = {};
    std::uint32_t depth_control = 0;
    std::uint32_t stencil_control = 0;
    float blend_constants[4] = {};
    float depth_bounds[2] = {};
    // Render/depth targets (base addr + CbDbExtent raw hint)
    std::uint64_t color_base[8] = {};
    std::uint32_t cb_extent[8] = {};
    std::uint64_t depth_base = 0;
    std::uint32_t db_extent = 0;
    // Indirect draw args (Stage 5C)
    std::uint64_t indirect_args_addr = 0;
    std::uint32_t indirect_data_offset = 0;
    std::uint32_t indirect_base_vtx_loc = 0;
    // Shaders
    std::uint64_t vs_code = 0;
    std::uint64_t ps_code = 0;
    // Stage 5C-Max: content-hashed state-block keys & active vertex buffer descriptors
    std::uint64_t prog_key = 0;
    std::uint64_t rast_key = 0;
    std::uint64_t blend_key = 0;
    std::uint64_t ds_key = 0;
    std::uint64_t rt_dt_key = 0;
    std::uint8_t vb_table_start = 0;
    std::uint8_t vb_table_count = 0;
    std::uint8_t vb_table_reg = 0xffu;
    std::uint8_t vb_direct_count = 0;
    std::uint8_t vb_direct_reg[MaxDirectVbDirect] = {};
    float depth_clear = 0.0f;
    std::uint8_t stencil_clear = 0u;
    std::uint32_t vb_direct[MaxDirectVbDirect][4] = {};
    std::uint32_t vb_table[MaxDirectVbDescs][4] = {};
    // Embedded compact flat resource snapshot
    CompactFlatSnapshot flat{};
};

struct alignas(64) DirectDrawRecord {
    std::atomic<std::uint32_t> sequence{0}; // odd while writing
    DirectDrawState state{};
};
static_assert(alignof(DirectDrawRecord) == 64u, "DirectDrawRecord must be cache-line aligned");
static_assert((DirectDrawSlots & (DirectDrawSlots - 1u)) == 0u, "DirectDrawSlots must be power of 2");

struct DirectDispatchState {
    std::uint32_t flags = 0;
    std::uint32_t pad = 0;
    std::uint64_t key = 0;
    std::uint64_t cs_code = 0;
    std::uint64_t cs_prog_key = 0;
    std::uint64_t indirect_args_addr = 0;
    std::uint32_t dim_x = 0;
    std::uint32_t dim_y = 0;
    std::uint32_t dim_z = 0;
    std::uint32_t indirect_offset = 0;
    std::uint64_t writable[MaxFlatWritable] = {};
    CompactFlatSnapshot flat{};
};

/// Learned AmdGpu::ComputeProgram register snapshot restored on every direct dispatch so
/// intervening unhooked SurfaceOps dispatches can never leave stale cs_program fields behind.
struct DirectCsProgSnapshot {
    std::uint64_t code_addr = 0;
    std::uint32_t dispatch_initiator = 0;
    std::uint32_t start[3] = {};
    std::uint32_t num_threads[3] = {};
    std::uint32_t max_wave_id = 0;
    std::uint32_t settings[2] = {};
    std::uint32_t resource_limits = 0;
    std::uint32_t user_data[16] = {};
};

/// Independent shadow state for direct compute dispatches (isolated from DirectShadowState).
struct DirectCsShadowState {
    bool initialized = false;
    bool synced_from_fallback = false;
    std::uint32_t dirty_cs = DirectDirty::Cs;
    std::uint64_t context = 0;
    std::uint64_t cmdbuf_begin = 0;
    std::uint64_t last_cmdbuf_ptr = 0;
    std::uint64_t cs_code = 0;
    std::uint64_t cs_prog_key = 0;

    bool CanDispatchDirect(std::uint64_t next_ctx, std::uint64_t next_begin,
                           std::uint64_t next_ptr) const {
        if (!initialized || !synced_from_fallback || context != next_ctx) {
            return false;
        }
        if ((next_begin != 0 || cmdbuf_begin != 0) &&
            (next_begin != cmdbuf_begin || next_ptr < last_cmdbuf_ptr)) {
            return false;
        }
        return true;
    }

    void SyncFromFallback(std::uint64_t next_ctx, std::uint64_t next_begin,
                          std::uint64_t next_ptr, std::uint64_t next_cs_code,
                          std::uint64_t next_prog_key) {
        initialized = true;
        synced_from_fallback = true;
        dirty_cs = 0u;
        context = next_ctx;
        cmdbuf_begin = next_begin;
        last_cmdbuf_ptr = next_ptr;
        cs_code = next_cs_code;
        cs_prog_key = next_prog_key;
    }

    void Commit(std::uint64_t next_ptr, std::uint64_t next_cs_code,
                std::uint64_t next_prog_key) {
        last_cmdbuf_ptr = next_ptr;
        cs_code = next_cs_code;
        cs_prog_key = next_prog_key;
        dirty_cs = 0u;
        initialized = true;
    }

    void MarkDirty() {
        dirty_cs |= DirectDirty::Cs;
    }

    void OnModeSwitch() {
        initialized = false;
        synced_from_fallback = false;
        dirty_cs = DirectDirty::Cs;
        context = 0;
        cmdbuf_begin = 0;
        last_cmdbuf_ptr = 0;
        cs_code = 0;
        cs_prog_key = 0;
    }
};

/// Gate that must pass before allocating a direct dispatch ring key (headroom, cmdbuf room,
/// and barrier-flushed room). Prevents key exhaustion on rejected dispatches.
inline bool CanAllocateDirectDispatchKey(std::uint64_t next_key, std::uint64_t consumed_key,
                                         std::uint64_t cmdbuf_room_before_barrier,
                                         std::uint64_t cmdbuf_room_after_barrier,
                                         std::uint64_t min_free = DirectDispatchMinFree,
                                         std::uint64_t min_room = 12u) {
    if (!HasDirectRingHeadroom(next_key, consumed_key, DirectDispatchSlots, min_free)) {
        return false;
    }
    if (cmdbuf_room_before_barrier < min_room) {
        return false;
    }
    if (cmdbuf_room_after_barrier < min_room) {
        return false;
    }
    return true;
}

/// Specialization signature for direct compute dispatches (covering SRV/RW images, samplers,
/// constant buffers, and writable buffers). Returns 0 if any descriptor is null or paged >= 64 MiB.
inline std::uint64_t ComputeDirectCsSpecSig(const CompiledPlan& plan,
                                            const CompactFlatSnapshot& snap,
                                            const std::uint64_t* tex_spec_bits,
                                            const std::uint64_t* samp_spec_bits,
                                            const std::uint64_t* wb_spec_bits) {
    if ((snap.flags & CompactFlagCompute) == 0u || !plan.capture_id) {
        return 0;
    }
    auto mix = [](std::uint64_t h, std::uint64_t v) {
        h ^= v;
        h *= 0x100000001b3ull;
        return h ^ (h >> 29);
    };
    std::uint64_t h = mix(0xcbf29ce484222325ull, plan.capture_id);
    h = mix(h, std::uint64_t(plan.cap_tex_count) | (std::uint64_t(plan.cap_samp_count) << 8) |
                   (std::uint64_t(plan.cap_cb_count) << 16) |
                   (std::uint64_t(plan.cap_wb_count) << 24));
    const std::uint32_t tex_base = snap.tex_base[0];
    for (std::uint32_t i = 0; i < plan.cap_tex_count; ++i) {
        if (!snap.values[tex_base + i]) {
            return 0;
        }
        h = mix(h, tex_spec_bits ? tex_spec_bits[i] : 0ull);
    }
    const std::uint32_t samp_base = snap.samp_base[0];
    for (std::uint32_t i = 0; i < plan.cap_samp_count; ++i) {
        if (!snap.values[samp_base + i]) {
            return 0;
        }
        h = mix(h, samp_spec_bits ? samp_spec_bits[i] : 0ull);
    }
    const std::uint32_t cb_size_base = snap.cb_size_base[0];
    for (std::uint32_t i = 0; i < plan.cap_cb_count; ++i) {
        if (snap.cb_sizes[cb_size_base + i] >= (64u << 20)) {
            return 0;
        }
    }
    const std::uint32_t wb_base = snap.tex_base[1];
    for (std::uint32_t i = 0; i < plan.cap_wb_count; ++i) {
        if (!snap.values[wb_base + i]) {
            return 0;
        }
        h = mix(h, wb_spec_bits ? wb_spec_bits[i] : 0ull);
    }
    return h | 1ull;
}

struct alignas(64) DirectDispatchRecord {
    std::atomic<std::uint32_t> sequence{0}; // odd while writing
    DirectDispatchState state{};
};
static_assert(alignof(DirectDispatchRecord) == 64u, "DirectDispatchRecord must be cache-line aligned");
static_assert((DirectDispatchSlots & (DirectDispatchSlots - 1u)) == 0u,
              "DirectDispatchSlots must be power of 2");

inline void CopyDirectDrawStateSelective(DirectDrawState& dst, const DirectDrawState& src,
                                         CompactFlatSnapshot* out_flat = nullptr,
                                         bool copy_inline_flat = true) {
    static_assert(std::is_standard_layout_v<DirectDrawState>,
                  "DirectDrawState must be standard-layout for prefix copy");
    constexpr std::size_t kHeaderBytes = offsetof(DirectDrawState, vb_table);
    std::memcpy(&dst, &src, kHeaderBytes);
    if ((src.dirty & (DirectDirty::Prog | DirectDirty::Vb)) != 0u &&
        (src.flags & DirectDrawFlagHasVbTable) != 0u) {
        const std::uint32_t vb_n =
            src.vb_table_count <= MaxDirectVbDescs ? src.vb_table_count : MaxDirectVbDescs;
        if (vb_n) {
            std::memcpy(dst.vb_table, src.vb_table, std::size_t(vb_n) * 16u);
        }
    }
    if ((src.flags & DirectDrawFlagHasCompact) != 0u || src.flat.key != 0u) {
        if (out_flat) {
            CopyCompactFlatActive(*out_flat, src.flat);
        } else if (copy_inline_flat) {
            CopyCompactFlatActive(dst.flat, src.flat);
        }
    }
}

struct DirectDrawRing {
    DirectDrawRecord* slots = nullptr;

    explicit DirectDrawRing(DirectDrawRecord* s = nullptr) : slots(s) {}

    bool Publish(const DirectDrawState& src) {
        if (!slots) {
            return false;
        }
        DirectDrawRecord& slot = slots[std::size_t(src.key) & (DirectDrawSlots - 1u)];
        std::uint32_t s = slot.sequence.load(std::memory_order_relaxed);
        if ((s & 1u) ||
            !slot.sequence.compare_exchange_strong(s, s + 1u, std::memory_order_acq_rel,
                                                   std::memory_order_relaxed)) {
            return false;
        }
        std::atomic_thread_fence(std::memory_order_release);
        CopyDirectDrawStateSelective(slot.state, src, nullptr, true);
        slot.sequence.store(s + 2u, std::memory_order_release);
        return true;
    }

    bool Read(std::uint64_t key, DirectDrawState& out,
              CompactFlatSnapshot* out_flat = nullptr) const {
        if (!slots) {
            return false;
        }
        const DirectDrawRecord& slot = slots[std::size_t(key) & (DirectDrawSlots - 1u)];
        for (int attempt = 0; attempt < 4; ++attempt) {
            const std::uint32_t s = slot.sequence.load(std::memory_order_acquire);
            if (s & 1u) {
                continue;
            }
            const std::uint64_t seen_key = slot.state.key;
            if (seen_key == key) {
                CopyDirectDrawStateSelective(out, slot.state, out_flat, out_flat == nullptr);
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.sequence.load(std::memory_order_relaxed) == s) {
                return seen_key == key;
            }
        }
        return false;
    }
};

struct DirectDispatchRing {
    DirectDispatchRecord* slots = nullptr;

    explicit DirectDispatchRing(DirectDispatchRecord* s = nullptr) : slots(s) {}

    bool Publish(const DirectDispatchState& src) {
        if (!slots) {
            return false;
        }
        DirectDispatchRecord& slot = slots[std::size_t(src.key) & (DirectDispatchSlots - 1u)];
        std::uint32_t s = slot.sequence.load(std::memory_order_relaxed);
        if ((s & 1u) ||
            !slot.sequence.compare_exchange_strong(s, s + 1u, std::memory_order_acq_rel,
                                                   std::memory_order_relaxed)) {
            return false;
        }
        std::atomic_thread_fence(std::memory_order_release);
        slot.state = src;
        slot.sequence.store(s + 2u, std::memory_order_release);
        return true;
    }

    bool Read(std::uint64_t key, DirectDispatchState& out) const {
        if (!slots) {
            return false;
        }
        const DirectDispatchRecord& slot = slots[std::size_t(key) & (DirectDispatchSlots - 1u)];
        for (int attempt = 0; attempt < 4; ++attempt) {
            const std::uint32_t s = slot.sequence.load(std::memory_order_acquire);
            if (s & 1u) {
                continue;
            }
            const std::uint64_t seen_key = slot.state.key;
            if (seen_key == key) {
                out = slot.state;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.sequence.load(std::memory_order_relaxed) == s) {
                return seen_key == key;
            }
        }
        return false;
    }
};

/// Pure per-context shadow state shared between `direct-check` (Stage 5B) and `direct` (Stage 5C).
/// Tracks last committed state pointers and dynamic values plus `dirty_shadow` so any fallback,
/// RT/DT transition, or mode switch restores every mutated register block deterministically.
struct DirectShadowState {
    static constexpr std::size_t MaxDirtyCtx = 4;
    struct DirtyCtx {
        std::uint64_t ctx = 0;
        std::uint32_t dirty = 0;
    };

    bool initialized = false;
    bool synced_from_fallback = false;
    std::uint32_t dirty_shadow = DirectDirty::All;
    DirtyCtx dirty_ctxs[MaxDirtyCtx] = {};
    std::uint64_t context = 0;
    std::uint64_t cmdbuf_begin = 0;
    std::uint64_t last_cmdbuf_ptr = 0;
    std::uint64_t rt_ptr[8] = {};
    std::uint64_t dt_ptr = 0;
    std::uint64_t rt_dt_key = 0;
    std::uint8_t aa_samples = 0;

    bool CanTrackContext(std::uint64_t ctx) const {
        for (const auto& entry : dirty_ctxs) {
            if (entry.ctx == ctx || entry.ctx == 0) {
                return true;
            }
        }
        return false;
    }

    bool MarkContextDirty(std::uint64_t ctx, std::uint32_t mask) {
        if (!ctx || !mask) {
            return true;
        }
        DirtyCtx* free_slot = nullptr;
        for (auto& entry : dirty_ctxs) {
            if (entry.ctx == ctx) {
                entry.dirty |= mask;
                return true;
            }
            if (!free_slot && entry.ctx == 0) {
                free_slot = &entry;
            }
        }
        if (!free_slot) {
            return false;
        }
        free_slot->ctx = ctx;
        free_slot->dirty = mask;
        return true;
    }

    std::uint32_t PeekContextDirty(std::uint64_t ctx) const {
        for (const auto& entry : dirty_ctxs) {
            if (entry.ctx == ctx) {
                return entry.dirty;
            }
        }
        return 0u;
    }

    std::uint32_t TakeContextDirty(std::uint64_t ctx) {
        for (auto& entry : dirty_ctxs) {
            if (entry.ctx == ctx) {
                const std::uint32_t d = entry.dirty;
                entry.ctx = 0;
                entry.dirty = 0;
                return d;
            }
        }
        return 0u;
    }

    void ClearContextDirty(std::uint64_t ctx) {
        (void)TakeContextDirty(ctx);
    }

    void NoteTargets(const std::uint64_t next_rt[8], std::uint64_t next_dt) {
        std::memcpy(rt_ptr, next_rt, sizeof(rt_ptr));
        dt_ptr = next_dt;
    }

    void NoteCmdbuf(std::uint64_t begin, std::uint64_t ptr) {
        cmdbuf_begin = begin;
        last_cmdbuf_ptr = ptr;
    }

    std::uint64_t rast_ptr = 0;
    std::uint64_t blend_ptr = 0;
    std::uint64_t ds_ptr = 0;
    std::uint64_t input_layout = 0;
    std::uint64_t vs_code = 0;
    std::uint64_t ps_code = 0;
    // Stage 5C-Max: content-hashed state-block keys
    std::uint64_t prog_key = 0;
    std::uint64_t rast_key = 0;
    std::uint64_t blend_key = 0;
    std::uint64_t ds_key = 0;
    // Active vertex buffer bindings (compared directly on guest side before direct draw fast path)
    std::uint64_t vb_ptr[32] = {};
    std::uint64_t vb_addr[32] = {};
    std::uint32_t vb_size[32] = {};
    std::uint32_t vb_stride[32] = {};
    std::uint32_t vb_offset[32] = {};

    std::uint32_t topology = 0;
    std::uint32_t index_format = 0;
    std::uint32_t flags = 0;
    std::uint64_t index_base = 0;

    std::uint32_t clip_control = 0;
    std::uint32_t polygon_control = 0;
    std::uint32_t target_mask = 0;
    std::uint32_t color_control = 0;
    std::uint32_t blend_control[8] = {};
    std::uint32_t depth_control = 0;
    std::uint32_t stencil_control = 0;

    float viewport[6] = {};
    std::int32_t scissor[4] = {};
    float blend_constants[4] = {};
    float depth_bounds[2] = {};
    std::uint8_t stencil_ref = 0;

    std::uint8_t rt_valid_mask = 0;
    std::uint8_t dt_valid = 0;
    std::uint64_t color_base[8] = {};
    std::uint32_t cb_extent[8] = {};
    std::uint64_t depth_base = 0;
    std::uint32_t db_extent = 0;
    float depth_clear = 0.0f;
    std::uint8_t stencil_clear = 0u;

    std::uint32_t ComputeDirty(const DirectDrawState& next) const {
        if (!initialized) {
            return DirectDirty::All;
        }
        std::uint32_t d = dirty_shadow;
        if (next.topology != topology || next.index_format != index_format ||
            next.input_layout != input_layout ||
            (next.flags & (DirectDrawFlagIndexed | DirectDrawFlagHasPrimRestart)) !=
                (flags & (DirectDrawFlagIndexed | DirectDrawFlagHasPrimRestart))) {
            d |= DirectDirty::Ia;
        }
        if (next.input_layout != input_layout) {
            d |= DirectDirty::Vb;
        }
        if (next.index_base != index_base || next.index_format != index_format) {
            d |= DirectDirty::Index;
        }
        if (next.rast_ptr != rast_ptr || next.rast_key != rast_key ||
            next.clip_control != clip_control || next.polygon_control != polygon_control ||
            (next.flags & (DirectDrawFlagHasRast | DirectDrawFlagScissorEnable)) !=
                (flags & (DirectDrawFlagHasRast | DirectDrawFlagScissorEnable))) {
            d |= DirectDirty::Rast;
        }
        if (std::memcmp(next.viewport, viewport, sizeof(viewport)) != 0) {
            d |= DirectDirty::Viewport;
        }
        if (std::memcmp(next.scissor, scissor, sizeof(scissor)) != 0 ||
            (next.flags & DirectDrawFlagScissorEnable) != (flags & DirectDrawFlagScissorEnable)) {
            d |= DirectDirty::Scissor;
        }
        if (next.blend_ptr != blend_ptr || next.blend_key != blend_key ||
            next.target_mask != target_mask ||
            next.color_control != color_control ||
            (next.flags & DirectDrawFlagHasBlend) != (flags & DirectDrawFlagHasBlend) ||
            std::memcmp(next.blend_control, blend_control, sizeof(blend_control)) != 0) {
            d |= DirectDirty::Blend;
        }
        if (next.ds_ptr != ds_ptr || next.ds_key != ds_key ||
            next.depth_control != depth_control ||
            next.stencil_control != stencil_control ||
            (next.flags & DirectDrawFlagHasDepthStencil) != (flags & DirectDrawFlagHasDepthStencil)) {
            d |= DirectDirty::DepthStencil;
        }
        if (next.rt_valid_mask != rt_valid_mask || next.dt_valid != dt_valid ||
            next.depth_base != depth_base || next.db_extent != db_extent ||
            std::memcmp(next.color_base, color_base, sizeof(color_base)) != 0 ||
            std::memcmp(next.cb_extent, cb_extent, sizeof(cb_extent)) != 0) {
            d |= DirectDirty::RtDt;
        }
        if (std::memcmp(next.blend_constants, blend_constants, sizeof(blend_constants)) != 0) {
            d |= DirectDirty::BlendColor;
        }
        if (std::memcmp(next.depth_bounds, depth_bounds, sizeof(depth_bounds)) != 0) {
            d |= DirectDirty::DepthBounds;
        }
        if (next.stencil_ref != stencil_ref) {
            d |= DirectDirty::StencilRef;
        }
        if (next.vs_code != vs_code) {
            d |= DirectDirty::Vs | DirectDirty::Prog;
        }
        if (next.ps_code != ps_code) {
            d |= DirectDirty::Ps | DirectDirty::Prog;
        }
        if (next.input_layout != input_layout || next.prog_key != prog_key) {
            d |= DirectDirty::Prog | DirectDirty::Vb;
        }
        return d;
    }

    void Commit(const DirectDrawState& next, std::uint32_t dirty_mask) {
        if (dirty_mask & DirectDirty::Ia) {
            topology = next.topology;
            index_format = next.index_format;
            input_layout = next.input_layout;
            flags = (flags & ~(DirectDrawFlagIndexed | DirectDrawFlagHasPrimRestart)) |
                    (next.flags & (DirectDrawFlagIndexed | DirectDrawFlagHasPrimRestart));
        }
        if (dirty_mask & DirectDirty::Vb) {
            input_layout = next.input_layout;
        }
        if (dirty_mask & DirectDirty::Index) {
            index_base = next.index_base;
            index_format = next.index_format;
        }
        if (dirty_mask & DirectDirty::Rast) {
            rast_ptr = next.rast_ptr;
            rast_key = next.rast_key;
            clip_control = next.clip_control;
            polygon_control = next.polygon_control;
            flags = (flags & ~(DirectDrawFlagHasRast | DirectDrawFlagScissorEnable)) |
                    (next.flags & (DirectDrawFlagHasRast | DirectDrawFlagScissorEnable));
        }
        if (dirty_mask & DirectDirty::Viewport) {
            std::memcpy(viewport, next.viewport, sizeof(viewport));
        }
        if (dirty_mask & DirectDirty::Scissor) {
            std::memcpy(scissor, next.scissor, sizeof(scissor));
            flags = (flags & ~DirectDrawFlagScissorEnable) |
                    (next.flags & DirectDrawFlagScissorEnable);
        }
        if (dirty_mask & DirectDirty::Blend) {
            blend_ptr = next.blend_ptr;
            blend_key = next.blend_key;
            target_mask = next.target_mask;
            color_control = next.color_control;
            std::memcpy(blend_control, next.blend_control, sizeof(blend_control));
            flags = (flags & ~DirectDrawFlagHasBlend) | (next.flags & DirectDrawFlagHasBlend);
        }
        if (dirty_mask & DirectDirty::DepthStencil) {
            ds_ptr = next.ds_ptr;
            ds_key = next.ds_key;
            depth_control = next.depth_control;
            stencil_control = next.stencil_control;
            flags = (flags & ~DirectDrawFlagHasDepthStencil) |
                    (next.flags & DirectDrawFlagHasDepthStencil);
        }
        if (dirty_mask & DirectDirty::RtDt) {
            rt_valid_mask = next.rt_valid_mask;
            dt_valid = next.dt_valid;
            std::memcpy(color_base, next.color_base, sizeof(color_base));
            std::memcpy(cb_extent, next.cb_extent, sizeof(cb_extent));
            depth_base = next.depth_base;
            db_extent = next.db_extent;
        }
        if (next.flags & DirectDrawFlagHasClear) {
            depth_clear = next.depth_clear;
            stencil_clear = next.stencil_clear;
        }
        if (dirty_mask & DirectDirty::BlendColor) {
            std::memcpy(blend_constants, next.blend_constants, sizeof(blend_constants));
        }
        if (dirty_mask & DirectDirty::DepthBounds) {
            std::memcpy(depth_bounds, next.depth_bounds, sizeof(depth_bounds));
        }
        if (dirty_mask & DirectDirty::StencilRef) {
            stencil_ref = next.stencil_ref;
        }
        if (dirty_mask & DirectDirty::Vs) {
            vs_code = next.vs_code;
        }
        if (dirty_mask & DirectDirty::Ps) {
            ps_code = next.ps_code;
        }
        if (dirty_mask & DirectDirty::Prog) {
            prog_key = next.prog_key;
            vs_code = next.vs_code;
            ps_code = next.ps_code;
            input_layout = next.input_layout;
        }
        dirty_shadow &= ~dirty_mask;
        initialized = true;
    }

    void MarkDirty(std::uint32_t bits) {
        dirty_shadow |= bits;
    }

    /// Detects RT/DT transitions and forces dependent output state blocks dirty in the shadow.
    bool OnRtDtTransition(std::uint8_t new_rt_mask, const std::uint64_t new_cb[8],
                          const std::uint32_t new_cb_ext[8], bool new_dt_valid,
                          std::uint64_t new_db, std::uint32_t new_db_ext) {
        const std::uint8_t dt_u8 = new_dt_valid ? 1u : 0u;
        const bool changed = !initialized || new_rt_mask != rt_valid_mask || dt_u8 != dt_valid ||
                             new_db != depth_base || new_db_ext != db_extent ||
                             std::memcmp(new_cb, color_base, sizeof(color_base)) != 0 ||
                             std::memcmp(new_cb_ext, cb_extent, sizeof(cb_extent)) != 0;
        if (changed) {
            dirty_shadow |= DirectDirty::RtDt | DirectDirty::Blend | DirectDirty::DepthStencil |
                            DirectDirty::Viewport | DirectDirty::Scissor;
        }
        return changed;
    }

    /// Mode switch (e.g. direct -> fallback PM4 or graphics -> compute): invalidate shadow.
    void OnModeSwitch() {
        // Do not clear dirty_ctxs: fallback already took its own context's bits, and another
        // context's pending invalidation must survive a mode switch on this thread.
        initialized = false;
        synced_from_fallback = false;
        dirty_shadow = DirectDirty::All;
        context = 0;
        cmdbuf_begin = 0;
        last_cmdbuf_ptr = 0;
        std::memset(rt_ptr, 0, sizeof(rt_ptr));
        dt_ptr = 0;
        rt_dt_key = 0;
        aa_samples = 0;
    }

    /// Evaluates whether a non-Match RT/DT transition (CmdbufReset / PtrOnly / BaseExtent) can
    /// safely stay on the direct path via DirectRtDtCache.
    bool CanUseDirectRtDtCache(DirectRtDtRejectSub why,
                               bool cache_enabled,
                               bool cache_hit,
                               bool pending_resolve,
                               std::uint8_t next_aa_samples) const {
        if (!cache_enabled || !cache_hit || pending_resolve) {
            return false;
        }
        if (why == DirectRtDtRejectSub::Match) {
            return true;
        }
        if (why == DirectRtDtRejectSub::NotSynced) {
            return false;
        }
        return next_aa_samples == aa_samples;
    }

    /// Stage 5C-Max: classifies whether context, command buffer, and RT/DT (including target view
    /// pointers so different array slices never alias) match the last committed state.
    DirectRtDtRejectSub ClassifyDirectRtDt(std::uint64_t next_context, const DirectDrawState& next,
                                           std::uint64_t next_cmdbuf_begin = 0,
                                           std::uint64_t next_cmdbuf_ptr = 0,
                                           const std::uint64_t next_rt_ptr[8] = nullptr,
                                           std::uint64_t next_dt_ptr = 0) const {
        if (!initialized || !synced_from_fallback || context != next_context) {
            return DirectRtDtRejectSub::NotSynced;
        }
        if ((next_cmdbuf_begin != 0 || cmdbuf_begin != 0) &&
            (next_cmdbuf_begin != cmdbuf_begin || next_cmdbuf_ptr < last_cmdbuf_ptr)) {
            return DirectRtDtRejectSub::CmdbufReset;
        }
        const bool base_extent_diff =
            next.rt_valid_mask != rt_valid_mask || next.dt_valid != dt_valid ||
            next.depth_base != depth_base || next.db_extent != db_extent ||
            std::memcmp(next.color_base, color_base, sizeof(color_base)) != 0 ||
            std::memcmp(next.cb_extent, cb_extent, sizeof(cb_extent)) != 0;
        if (base_extent_diff) {
            return DirectRtDtRejectSub::BaseExtent;
        }
        if (next_rt_ptr &&
            (std::memcmp(next_rt_ptr, rt_ptr, sizeof(rt_ptr)) != 0 || next_dt_ptr != dt_ptr)) {
            return DirectRtDtRejectSub::PtrOnly;
        }
        return DirectRtDtRejectSub::Match;
    }

    /// Stage 5C-Max: checks whether context, command buffer, and RT/DT (including target view
    /// pointers so different array slices never alias) match the last committed state.
    bool MatchesDirectRtDt(std::uint64_t next_context, const DirectDrawState& next,
                           std::uint64_t next_cmdbuf_begin = 0,
                           std::uint64_t next_cmdbuf_ptr = 0,
                           const std::uint64_t next_rt_ptr[8] = nullptr,
                           std::uint64_t next_dt_ptr = 0) const {
        return ClassifyDirectRtDt(next_context, next, next_cmdbuf_begin, next_cmdbuf_ptr,
                                  next_rt_ptr, next_dt_ptr) == DirectRtDtRejectSub::Match;
    }

    /// Pure helper: checks whether all non-delta state blocks required for a Stage 5C direct draw
    /// match the last committed fallback/direct state (same context, RT/DT, VS/PS, input layout,
    /// rast/blend/ds pointers).
    bool MatchesDirectBase(std::uint64_t next_context, const DirectDrawState& next) const {
        if (!initialized || !synced_from_fallback || context != next_context) {
            return false;
        }
        if (next.vs_code != vs_code || next.ps_code != ps_code ||
            next.input_layout != input_layout ||
            next.rast_ptr != rast_ptr || next.blend_ptr != blend_ptr || next.ds_ptr != ds_ptr) {
            return false;
        }
        if ((next.flags & (DirectDrawFlagHasRast | DirectDrawFlagScissorEnable |
                           DirectDrawFlagHasBlend | DirectDrawFlagHasDepthStencil)) !=
            (flags & (DirectDrawFlagHasRast | DirectDrawFlagScissorEnable |
                      DirectDrawFlagHasBlend | DirectDrawFlagHasDepthStencil))) {
            return false;
        }
        if (next.rt_valid_mask != rt_valid_mask || next.dt_valid != dt_valid ||
            next.depth_base != depth_base || next.db_extent != db_extent ||
            std::memcmp(next.color_base, color_base, sizeof(color_base)) != 0 ||
            std::memcmp(next.cb_extent, cb_extent, sizeof(cb_extent)) != 0) {
            return false;
        }
        return true;
    }

    /// Exact comparison of all 32 vertex buffer slots (ptr, base addr, size, stride, offset).
    bool MatchesVertexBuffers(const std::uint64_t next_ptr[32], const std::uint64_t next_addr[32],
                              const std::uint32_t next_size[32],
                              const std::uint32_t next_stride[32],
                              const std::uint32_t next_offset[32]) const {
        return std::memcmp(next_ptr, vb_ptr, sizeof(vb_ptr)) == 0 &&
               std::memcmp(next_addr, vb_addr, sizeof(vb_addr)) == 0 &&
               std::memcmp(next_size, vb_size, sizeof(vb_size)) == 0 &&
               std::memcmp(next_stride, vb_stride, sizeof(vb_stride)) == 0 &&
               std::memcmp(next_offset, vb_offset, sizeof(vb_offset)) == 0;
    }

    /// Exact comparison of only the active vertex buffer slots indicated by `mask`.
    bool MatchesVertexBuffersMasked(std::uint32_t mask, const std::uint64_t next_ptr[32],
                                    const std::uint64_t next_addr[32],
                                    const std::uint32_t next_size[32],
                                    const std::uint32_t next_stride[32],
                                    const std::uint32_t next_offset[32]) const {
        while (mask) {
            const std::uint32_t i = static_cast<std::uint32_t>(__builtin_ctz(mask));
            mask &= mask - 1u;
            if (next_ptr[i] != vb_ptr[i] || next_addr[i] != vb_addr[i] ||
                next_size[i] != vb_size[i] || next_stride[i] != vb_stride[i] ||
                next_offset[i] != vb_offset[i]) {
                return false;
            }
        }
        return true;
    }

    void SaveVertexBuffersMasked(std::uint32_t mask, const std::uint64_t next_ptr[32],
                                 const std::uint64_t next_addr[32],
                                 const std::uint32_t next_size[32],
                                 const std::uint32_t next_stride[32],
                                 const std::uint32_t next_offset[32]) {
        while (mask) {
            const std::uint32_t i = static_cast<std::uint32_t>(__builtin_ctz(mask));
            mask &= mask - 1u;
            vb_ptr[i] = next_ptr[i];
            vb_addr[i] = next_addr[i];
            vb_size[i] = next_size[i];
            vb_stride[i] = next_stride[i];
            vb_offset[i] = next_offset[i];
        }
    }

    void SaveVertexBuffers(const std::uint64_t next_ptr[32], const std::uint64_t next_addr[32],
                           const std::uint32_t next_size[32],
                           const std::uint32_t next_stride[32],
                           const std::uint32_t next_offset[32]) {
        std::memcpy(vb_ptr, next_ptr, sizeof(vb_ptr));
        std::memcpy(vb_addr, next_addr, sizeof(vb_addr));
        std::memcpy(vb_size, next_size, sizeof(vb_size));
        std::memcpy(vb_stride, next_stride, sizeof(vb_stride));
        std::memcpy(vb_offset, next_offset, sizeof(vb_offset));
    }

    /// Pure helper: returns the combined dirty mask that must be restored before fallback PM4 runs.
    std::uint32_t RestoreDirty(std::uint32_t external_dirty = 0) const {
        std::uint32_t ctx_dirty = 0;
        for (const auto& entry : dirty_ctxs) {
            if (entry.ctx == context) {
                ctx_dirty = entry.dirty;
                break;
            }
        }
        return dirty_shadow | ctx_dirty | external_dirty;
    }
};

enum class DirectField : std::uint8_t {
    VsShader = 0,
    PsShader = 1,
    Topology = 2,
    PrimRestart = 3,
    IndexFormat = 4,
    IndexBase = 5,
    Count = 6,
    Instances = 7,
    BaseVertex = 8,
    Viewport = 9,
    Scissor = 10,
    ClipControl = 11,
    PolygonControl = 12,
    BlendControl = 13,
    ColorControl = 14,
    TargetMask = 15,
    BlendConstants = 16,
    DepthControl = 17,
    DepthBounds = 18,
    StencilControl = 19,
    StencilRef = 20,
    ColorBase = 21,
    ColorExtent = 22,
    DepthBase = 23,
    DepthExtent = 24,
    ColorInfo = 25,
    ColorAttrib = 26,
    ColorCmask = 27,
    ColorFmask = 28,
    DepthInfo = 29,
    DepthLayout = 30,
    DepthHtile = 31,
    DepthClear = 32,
    StencilClear = 33,
    FieldCount = 34,
};
static_assert(static_cast<std::size_t>(DirectField::FieldCount) <= 64u,
              "DirectField must fit in uint64_t bitmask");

inline const char* DirectFieldName(DirectField f) {
    static constexpr const char* kNames[static_cast<std::size_t>(DirectField::FieldCount)] = {
        "vs_shader",   "ps_shader",      "topology",     "prim_restart",    "index_format",
        "index_base",  "count",          "instances",    "base_vertex",     "viewport",
        "scissor",     "clip_control",   "polygon_ctrl", "blend_control",   "color_control",
        "target_mask", "blend_consts",   "depth_ctrl",   "depth_bounds",    "stencil_ctrl",
        "stencil_ref", "color_base",     "color_extent", "depth_base",      "depth_extent",
        "color_info",  "color_attrib",   "color_cmask",  "color_fmask",     "depth_info",
        "depth_layout","depth_htile",    "depth_clear",  "stencil_clear",
    };
    const auto idx = static_cast<std::size_t>(f);
    return idx < static_cast<std::size_t>(DirectField::FieldCount) ? kNames[idx] : "unknown";
}

/// Decoupled view of AmdGpu::Regs + Liverpool extents so CompareDirectDrawRegs is unit-testable
/// without pulling in shadPS4's full register headers.
struct DirectRegView {
    std::uint64_t vs_code = 0;
    std::uint64_t ps_code = 0;
    std::uint32_t primitive_type = 0;
    std::uint32_t enable_primitive_restart = 0;
    std::uint32_t primitive_restart_index = 0;
    std::uint32_t index_type = 0; // 0 = Index16, 1 = Index32
    std::uint64_t index_base_addr = 0;
    std::uint32_t num_indices = 0;
    std::uint32_t num_instances = 0;
    std::uint32_t index_offset = 0; // regs.index_offset (base_vertex)
    float vp_xscale = 0.0f;
    float vp_yscale = 0.0f;
    float vp_xoffset = 0.0f;
    float vp_yoffset = 0.0f;
    std::uint16_t sc_left = 0;
    std::uint16_t sc_top = 0;
    std::uint16_t sc_right = 0;
    std::uint16_t sc_bottom = 0;
    std::uint32_t clipper_control = 0;
    std::uint32_t polygon_control = 0;
    std::uint32_t blend_control[8] = {};
    std::uint32_t color_control = 0;
    std::uint32_t color_target_mask = 0;
    float blend_constants[4] = {};
    std::uint32_t depth_control = 0;
    float depth_bounds_min = 0.0f;
    float depth_bounds_max = 0.0f;
    std::uint32_t stencil_control = 0;
    std::uint8_t stencil_ref_front = 0;
    std::uint64_t color_base[8] = {};
    std::uint32_t cb_extent[8] = {};
    std::uint64_t depth_base = 0;
    std::uint32_t db_extent = 0;
    float depth_clear = 0.0f;
    std::uint8_t stencil_clear = 0u;
};

struct DirectFieldMismatch {
    DirectField field = DirectField::VsShader;
    std::uint64_t expected = 0;
    std::uint64_t actual = 0;
};

struct DirectDrawCompareResult {
    static constexpr std::size_t MaxDetails = 8u;
    std::uint64_t checked_mask = 0;
    std::uint64_t mismatch_mask = 0;
    std::uint32_t detail_count = 0;
    DirectFieldMismatch details[MaxDetails] = {};

    bool Matched() const { return mismatch_mask == 0u; }

    void Record(DirectField f, bool ok, std::uint64_t expected, std::uint64_t actual) {
        const std::uint64_t bit = 1ull << static_cast<std::uint32_t>(f);
        checked_mask |= bit;
        if (!ok) {
            if (!(mismatch_mask & bit) && detail_count < MaxDetails) {
                details[detail_count++] = DirectFieldMismatch{f, expected, actual};
            }
            mismatch_mask |= bit;
        }
    }
};

inline std::uint32_t DirectExpectedPrimitive(std::uint32_t d3d_topology) {
    static constexpr std::uint32_t kMap[10] = {0u, 1u, 2u, 3u, 4u, 6u, 10u, 11u, 12u, 13u};
    return d3d_topology < 10u ? kMap[d3d_topology] : 9u; // 9 == PatchPrimitive
}

inline bool DirectNear(float a, float b) {
    return (a - b) < 1e-3f && (b - a) < 1e-3f;
}

inline DirectDrawCompareResult CompareDirectDrawRegs(const DirectDrawState& rec,
                                                     const DirectRegView& regs,
                                                     bool indexed,
                                                     std::uint32_t draw_index_offset,
                                                     bool indirect) {
    DirectDrawCompareResult res{};

    if (rec.vs_code) {
        res.Record(DirectField::VsShader, rec.vs_code == regs.vs_code, rec.vs_code, regs.vs_code);
    }
    if (rec.ps_code) {
        res.Record(DirectField::PsShader, rec.ps_code == regs.ps_code, rec.ps_code, regs.ps_code);
    }

    const std::uint32_t exp_prim = DirectExpectedPrimitive(rec.topology);
    res.Record(DirectField::Topology, exp_prim == regs.primitive_type, exp_prim, regs.primitive_type);

    if (rec.flags & DirectDrawFlagHasPrimRestart) {
        const bool ok = rec.prim_restart_enable == regs.enable_primitive_restart &&
                        (!rec.prim_restart_enable ||
                         rec.prim_restart_index == regs.primitive_restart_index);
        res.Record(DirectField::PrimRestart, ok,
                   (std::uint64_t(rec.prim_restart_enable) << 32) | rec.prim_restart_index,
                   (std::uint64_t(regs.enable_primitive_restart) << 32) |
                       regs.primitive_restart_index);
    }

    if (indexed) {
        const std::uint32_t exp_type = rec.index_format == 0x2au ? 1u : 0u;
        res.Record(DirectField::IndexFormat, exp_type == regs.index_type, exp_type, regs.index_type);
        if (!indirect && rec.index_base != 0) {
            const std::uint64_t elem_size = regs.index_type == 1u ? 4u : 2u;
            const std::uint64_t actual_base =
                regs.index_base_addr + std::uint64_t(draw_index_offset) * elem_size;
            res.Record(DirectField::IndexBase, rec.index_base == actual_base, rec.index_base,
                       actual_base);
        }
    }

    if (!indirect) {
        res.Record(DirectField::Count, rec.index_count == regs.num_indices, rec.index_count,
                   regs.num_indices);
        if (rec.flags & DirectDrawFlagInstanced) {
            res.Record(DirectField::Instances, rec.instance_count == regs.num_instances,
                       rec.instance_count, regs.num_instances);
        }
        if (rec.flags & DirectDrawFlagHasBaseVertex) {
            res.Record(DirectField::BaseVertex, rec.base_vertex == regs.index_offset,
                       rec.base_vertex, regs.index_offset);
        }
    }

    const float abs_yscale = regs.vp_yscale < 0.0f ? -regs.vp_yscale : regs.vp_yscale;
    const bool vp_ok = DirectNear(regs.vp_xscale, rec.viewport[2] * 0.5f) &&
                       DirectNear(abs_yscale, rec.viewport[3] * 0.5f) &&
                       DirectNear(regs.vp_xoffset, rec.viewport[0] + rec.viewport[2] * 0.5f) &&
                       DirectNear(regs.vp_yoffset, rec.viewport[1] + rec.viewport[3] * 0.5f);
    res.Record(DirectField::Viewport, vp_ok,
               static_cast<std::uint64_t>(rec.viewport[2] * 100.0f),
               static_cast<std::uint64_t>(regs.vp_xscale * 200.0f));

    if (rec.flags & DirectDrawFlagScissorEnable) {
        const auto clamp_u16 = [](std::int32_t v) -> std::uint32_t {
            return v < 0 ? 0u : static_cast<std::uint32_t>(v);
        };
        const std::uint32_t el = clamp_u16(rec.scissor[0]);
        const std::uint32_t et = clamp_u16(rec.scissor[1]);
        const std::uint32_t er = clamp_u16(rec.scissor[2]);
        const std::uint32_t eb = clamp_u16(rec.scissor[3]);
        const bool sc_ok = regs.sc_left == el && regs.sc_top == et &&
                           regs.sc_right == er && regs.sc_bottom == eb;
        res.Record(DirectField::Scissor, sc_ok,
                   (std::uint64_t(el) << 48) | (std::uint64_t(et) << 32) |
                       (std::uint64_t(er) << 16) | eb,
                   (std::uint64_t(regs.sc_left) << 48) | (std::uint64_t(regs.sc_top) << 32) |
                       (std::uint64_t(regs.sc_right) << 16) | regs.sc_bottom);
    }

    if (rec.flags & DirectDrawFlagHasRast) {
        res.Record(DirectField::ClipControl, rec.clip_control == regs.clipper_control,
                   rec.clip_control, regs.clipper_control);
        res.Record(DirectField::PolygonControl, rec.polygon_control == regs.polygon_control,
                   rec.polygon_control, regs.polygon_control);
    }

    if (rec.flags & DirectDrawFlagHasBlend) {
        res.Record(DirectField::TargetMask, rec.target_mask == regs.color_target_mask,
                   rec.target_mask, regs.color_target_mask);
        for (int i = 0; i < 8; ++i) {
            if (rec.rt_valid_mask & (1u << i)) {
                res.Record(DirectField::BlendControl, rec.blend_control[i] == regs.blend_control[i],
                           rec.blend_control[i], regs.blend_control[i]);
            }
        }
    }

    if (rec.flags & DirectDrawFlagHasColorControl) {
        res.Record(DirectField::ColorControl, rec.color_control == regs.color_control,
                   rec.color_control, regs.color_control);
    }

    bool bc_ok = true;
    for (int i = 0; i < 4; ++i) {
        bc_ok = bc_ok && (rec.blend_constants[i] == regs.blend_constants[i]);
    }
    res.Record(DirectField::BlendConstants, bc_ok,
               static_cast<std::uint64_t>(rec.blend_constants[0] * 1000.0f),
               static_cast<std::uint64_t>(regs.blend_constants[0] * 1000.0f));

    if (rec.flags & DirectDrawFlagHasDepthStencil) {
        res.Record(DirectField::DepthControl, rec.depth_control == regs.depth_control,
                   rec.depth_control, regs.depth_control);
        res.Record(DirectField::StencilControl, rec.stencil_control == regs.stencil_control,
                   rec.stencil_control, regs.stencil_control);
    }

    const bool db_ok = rec.depth_bounds[0] == regs.depth_bounds_min &&
                       rec.depth_bounds[1] == regs.depth_bounds_max;
    res.Record(DirectField::DepthBounds, db_ok,
               static_cast<std::uint64_t>(rec.depth_bounds[1] * 1000.0f),
               static_cast<std::uint64_t>(regs.depth_bounds_max * 1000.0f));

    res.Record(DirectField::StencilRef, rec.stencil_ref == regs.stencil_ref_front,
               rec.stencil_ref, regs.stencil_ref_front);

    for (int i = 0; i < 8; ++i) {
        if (rec.rt_valid_mask & (1u << i)) {
            res.Record(DirectField::ColorBase, rec.color_base[i] == regs.color_base[i],
                       rec.color_base[i], regs.color_base[i]);
            res.Record(DirectField::ColorExtent, rec.cb_extent[i] == regs.cb_extent[i],
                       rec.cb_extent[i], regs.cb_extent[i]);
        }
    }

    if (rec.dt_valid) {
        res.Record(DirectField::DepthBase, rec.depth_base == regs.depth_base, rec.depth_base,
                   regs.depth_base);
        res.Record(DirectField::DepthExtent, rec.db_extent == regs.db_extent, rec.db_extent,
                   regs.db_extent);
    }

    if (rec.flags & DirectDrawFlagHasClear) {
        std::uint32_t exp_dc = 0, act_dc = 0;
        std::memcpy(&exp_dc, &rec.depth_clear, sizeof(exp_dc));
        std::memcpy(&act_dc, &regs.depth_clear, sizeof(act_dc));
        res.Record(DirectField::DepthClear, exp_dc == act_dc, exp_dc, act_dc);
        res.Record(DirectField::StencilClear, rec.stencil_clear == regs.stencil_clear,
                   rec.stencil_clear, regs.stencil_clear);
    }

    return res;
}

/// Compares ColorBuffer[8] (info, pitch, slice, view, attrib, cmask, fmask) and DepthBuffer
/// (z_info, stencil_info, htile, depth_info, view) register fields for direct-check.
/// Excludes cb_regs[6] (DCC control), extents, and clear words.
inline void CompareDirectRtDtRegs(const DirectRtDtSnapshot& exp,
                                  const DirectRtDtSnapshot& act,
                                  DirectDrawCompareResult& res) {
    for (int i = 0; i < 8; ++i) {
        if ((exp.rt_valid_mask & (1u << i)) == 0u) {
            continue;
        }
        const std::uint32_t* e = exp.cb_regs[i];
        const std::uint32_t* a = act.cb_regs[i];
        // e[4] = info (includes fast_clear, compression, dcc_enable)
        res.Record(DirectField::ColorInfo, e[4] == a[4], e[4], a[4]);
        // e[1] = pitch, e[2] = slice, e[3] = view, e[5] = attrib
        const bool attrib_ok = e[1] == a[1] && e[2] == a[2] && e[3] == a[3] && e[5] == a[5];
        res.Record(DirectField::ColorAttrib, attrib_ok,
                   (std::uint64_t(e[5]) << 32) | e[3],
                   (std::uint64_t(a[5]) << 32) | a[3]);
        // e[7] = cmask_base, e[8] = cmask_slice
        const bool cmask_ok = e[7] == a[7] && e[8] == a[8];
        res.Record(DirectField::ColorCmask, cmask_ok,
                   (std::uint64_t(e[7]) << 32) | e[8],
                   (std::uint64_t(a[7]) << 32) | a[8]);
        // e[9] = fmask_base, e[10] = fmask_slice
        const bool fmask_ok = e[9] == a[9] && e[10] == a[10];
        res.Record(DirectField::ColorFmask, fmask_ok,
                   (std::uint64_t(e[9]) << 32) | e[10],
                   (std::uint64_t(a[9]) << 32) | a[10]);
    }
    if (exp.dt_valid) {
        const std::uint32_t* e = exp.db_regs;
        const std::uint32_t* a = act.db_regs;
        // z_info (0), stencil_info (1), db_depth_info
        const bool info_ok = e[0] == a[0] && e[1] == a[1] && exp.db_depth_info == act.db_depth_info;
        res.Record(DirectField::DepthInfo, info_ok,
                   (std::uint64_t(e[0]) << 32) | e[1],
                   (std::uint64_t(a[0]) << 32) | a[1]);
        // z/stencil read/write bases (2..5), depth_size (6), depth_slice (7), depth_view
        const bool layout_ok = e[2] == a[2] && e[3] == a[3] && e[4] == a[4] && e[5] == a[5] &&
                               e[6] == a[6] && e[7] == a[7] && exp.db_view == act.db_view;
        res.Record(DirectField::DepthLayout, layout_ok,
                   (std::uint64_t(e[6]) << 32) | e[7],
                   (std::uint64_t(a[6]) << 32) | a[7]);
        // htile_base, htile_surface
        const bool htile_ok = exp.db_htile_base == act.db_htile_base &&
                              exp.db_htile_surface == act.db_htile_surface;
        res.Record(DirectField::DepthHtile, htile_ok,
                   (std::uint64_t(exp.db_htile_base) << 32) | exp.db_htile_surface,
                   (std::uint64_t(act.db_htile_base) << 32) | act.db_htile_surface);
    }
}

/// Pure helper matching RasterizerState::apply (0x26d3505..0x26d3606) viewport & screen scissor math.
inline void ComputeDirectViewport(const float vp[6], float& xscale, float& xoffset, float& yscale,
                                  float& yoffset, float& zscale, float& zoffset,
                                  std::int16_t& sc_left, std::int16_t& sc_top,
                                  std::int16_t& sc_right, std::int16_t& sc_bottom) {
    const float x = vp[0];
    const float y = vp[1];
    const float w = vp[2];
    const float h = vp[3];
    const float min_d = vp[4];
    const float max_d = vp[5];
    xscale = w * 0.5f;
    yscale = h * -0.5f;
    zscale = max_d - min_d;
    xoffset = x + xscale;
    yoffset = y + w * 0.0f + h * 0.5f;
    zoffset = min_d;
    sc_left = static_cast<std::int16_t>(x);
    sc_top = static_cast<std::int16_t>(y);
    sc_right = static_cast<std::int16_t>(x + w);
    sc_bottom = static_cast<std::int16_t>(y + h);
}

/// Pure delta application helper mirroring Liverpool ApplyDirectDraw (used by unit tests to verify
/// every dirty bit updates only its corresponding fields).
inline std::uint32_t ApplyDirectDrawToView(const DirectDrawState& rec, DirectRegView& view) {
    const std::uint32_t dirty = rec.dirty;
    std::uint32_t touched = 0u;
    if (dirty & DirectDirty::Ia) {
        view.primitive_type = DirectExpectedPrimitive(rec.topology);
        view.index_type = rec.index_format == 0x2au ? 1u : 0u;
        if (rec.flags & DirectDrawFlagHasPrimRestart) {
            view.enable_primitive_restart = rec.prim_restart_enable;
            view.primitive_restart_index = rec.prim_restart_index;
        }
        touched |= DirectDirty::Ia;
    }
    if ((dirty & DirectDirty::Index) && (rec.flags & DirectDrawFlagIndexed) &&
        !(rec.flags & DirectDrawFlagIndirect)) {
        view.index_base_addr = rec.index_base;
        view.index_type = rec.index_format == 0x2au ? 1u : 0u;
        touched |= DirectDirty::Index;
    }
    if (!(rec.flags & DirectDrawFlagIndirect)) {
        view.num_indices = rec.index_count;
        if (rec.flags & DirectDrawFlagInstanced) {
            view.num_instances = rec.instance_count;
        } else {
            view.num_instances = 1u;
        }
        if (rec.flags & DirectDrawFlagHasBaseVertex) {
            view.index_offset = rec.base_vertex;
        }
    }
    if ((dirty & DirectDirty::Rast) && (rec.flags & DirectDrawFlagHasRast)) {
        view.clipper_control = rec.clip_control;
        view.polygon_control = rec.polygon_control;
        touched |= DirectDirty::Rast;
    }
    if (dirty & DirectDirty::Viewport) {
        float zscale = 0.0f, zoffset = 0.0f;
        std::int16_t sl = 0, st = 0, sr = 0, sb = 0;
        ComputeDirectViewport(rec.viewport, view.vp_xscale, view.vp_xoffset, view.vp_yscale,
                              view.vp_yoffset, zscale, zoffset, sl, st, sr, sb);
        touched |= DirectDirty::Viewport;
    }
    if ((dirty & DirectDirty::Scissor) && (rec.flags & DirectDrawFlagScissorEnable)) {
        const auto clamp_u16 = [](std::int32_t v) -> std::uint16_t {
            return v < 0 ? 0u : static_cast<std::uint16_t>(v);
        };
        view.sc_left = clamp_u16(rec.scissor[0]);
        view.sc_top = clamp_u16(rec.scissor[1]);
        view.sc_right = clamp_u16(rec.scissor[2]);
        view.sc_bottom = clamp_u16(rec.scissor[3]);
        touched |= DirectDirty::Scissor;
    }
    if ((dirty & DirectDirty::Blend) && (rec.flags & DirectDrawFlagHasBlend)) {
        view.color_target_mask = rec.target_mask;
        std::memcpy(view.blend_control, rec.blend_control, sizeof(view.blend_control));
        if (rec.flags & DirectDrawFlagHasColorControl) {
            view.color_control = rec.color_control;
        }
        touched |= DirectDirty::Blend;
    }
    if ((dirty & DirectDirty::DepthStencil) && (rec.flags & DirectDrawFlagHasDepthStencil)) {
        view.depth_control = rec.depth_control;
        view.stencil_control = rec.stencil_control;
        touched |= DirectDirty::DepthStencil;
    }
    if (dirty & DirectDirty::BlendColor) {
        std::memcpy(view.blend_constants, rec.blend_constants, sizeof(view.blend_constants));
        touched |= DirectDirty::BlendColor;
    }
    if (dirty & DirectDirty::DepthBounds) {
        view.depth_bounds_min = rec.depth_bounds[0];
        view.depth_bounds_max = rec.depth_bounds[1];
        touched |= DirectDirty::DepthBounds;
    }
    if (dirty & DirectDirty::StencilRef) {
        view.stencil_ref_front = rec.stencil_ref;
        touched |= DirectDirty::StencilRef;
    }
    if (dirty & DirectDirty::RtDt) {
        for (int i = 0; i < 8; ++i) {
            view.color_base[i] = (rec.rt_valid_mask & (1u << i)) ? rec.color_base[i] : 0ull;
            view.cb_extent[i] = (rec.rt_valid_mask & (1u << i)) ? rec.cb_extent[i] : 0u;
        }
        view.depth_base = rec.dt_valid ? rec.depth_base : 0ull;
        view.db_extent = rec.dt_valid ? rec.db_extent : 0u;
        touched |= DirectDirty::RtDt;
    }
    if (rec.flags & DirectDrawFlagHasClear) {
        view.depth_clear = rec.depth_clear;
        view.stencil_clear = rec.stencil_clear;
    }
    return touched;
}

} // namespace BbRenderBoundaryCore
