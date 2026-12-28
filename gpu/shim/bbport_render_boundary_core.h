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
    Image = 0,       // 8 dwords from texture[slot] + 0x10 (or writable[slot - 128] + 0x10)
    Sampler = 1,     // 4 dwords from sampler[slot]
    ConstBuffer = 2, // 4 dwords from raw template + cb_addr[slot] + (cb_size[slot] + 15) / 16
    WritableBuf = 3, // 4 dwords from writable[slot] + 0x10
};

struct PlanOp {
    PlanOpKind kind = PlanOpKind::Image;
    std::uint8_t cand_count = 0;
    std::uint8_t load_mask = 0;
    std::uint8_t dword_count = 0;
    std::uint16_t cand_offset = 0;
    std::uint16_t pad = 0;
    std::uint16_t offsets[8] = {};
    std::uint32_t raw[4] = {};
};

struct CompiledPlan {
    static constexpr std::size_t MaxKnownSigs = 128;
    static constexpr std::size_t KnownSigMask = MaxKnownSigs - 1u;
    static_assert((MaxKnownSigs & KnownSigMask) == 0u, "MaxKnownSigs must be a power of 2");

    std::uint64_t capture_id = 0;
    std::uint32_t flat_bufsize_dw = 0;
    std::uint32_t expected_images = 0;
    std::uint32_t expected_samplers = 0;
    std::uint32_t expected_buffers = 0;
    bool fits_compact = false;
    bool safe_to_bypass = false;
    bool all_single_cand = false;
    std::uint8_t cap_tex_count = 0;
    std::uint8_t cap_samp_count = 0;
    std::uint8_t cap_cb_count = 0;
    mutable std::atomic<std::uint64_t> known_sigs[MaxKnownSigs] = {};
    std::vector<PlanOp> ops;
    std::vector<std::uint8_t> candidates;    // guest slot index per candidate
    std::vector<std::uint8_t> compact_cands; // index into cap_*_slots per candidate (parallel)
    std::vector<std::uint8_t> cap_tex_slots;
    std::vector<std::uint8_t> cap_samp_slots;
    std::vector<std::uint8_t> cap_cb_slots;

    CompiledPlan() = default;
    CompiledPlan(const CompiledPlan& o)
        : capture_id(o.capture_id),
          flat_bufsize_dw(o.flat_bufsize_dw),
          expected_images(o.expected_images),
          expected_samplers(o.expected_samplers),
          expected_buffers(o.expected_buffers),
          fits_compact(o.fits_compact),
          safe_to_bypass(o.safe_to_bypass),
          all_single_cand(o.all_single_cand),
          cap_tex_count(o.cap_tex_count),
          cap_samp_count(o.cap_samp_count),
          cap_cb_count(o.cap_cb_count),
          ops(o.ops),
          candidates(o.candidates),
          compact_cands(o.compact_cands),
          cap_tex_slots(o.cap_tex_slots),
          cap_samp_slots(o.cap_samp_slots),
          cap_cb_slots(o.cap_cb_slots) {
        ClearKnownSigs();
    }
    CompiledPlan& operator=(const CompiledPlan& o) {
        if (this == &o) return *this;
        capture_id = o.capture_id;
        flat_bufsize_dw = o.flat_bufsize_dw;
        expected_images = o.expected_images;
        expected_samplers = o.expected_samplers;
        expected_buffers = o.expected_buffers;
        fits_compact = o.fits_compact;
        safe_to_bypass = o.safe_to_bypass;
        all_single_cand = o.all_single_cand;
        cap_tex_count = o.cap_tex_count;
        cap_samp_count = o.cap_samp_count;
        cap_cb_count = o.cap_cb_count;
        ops = o.ops;
        candidates = o.candidates;
        compact_cands = o.compact_cands;
        cap_tex_slots = o.cap_tex_slots;
        cap_samp_slots = o.cap_samp_slots;
        cap_cb_slots = o.cap_cb_slots;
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
                    if (obj != first_obj) {
                        std::uint32_t other[8];
                        std::memcpy(other, reinterpret_cast<const void*>(obj + 0x10u), sizeof(other));
                        if (std::memcmp(dwords, other, sizeof(dwords)) != 0) {
                            return fail(StageNotReadyReason::TexDisagree);
                        }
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
                    if (obj != first_obj) {
                        std::uint32_t other[4];
                        std::memcpy(other, reinterpret_cast<const void*>(obj), sizeof(other));
                        if (std::memcmp(dwords, other, sizeof(dwords)) != 0) {
                            return fail(StageNotReadyReason::SampDisagree);
                        }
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
        case PlanOpKind::WritableBuf:
            return fail(StageNotReadyReason::WritableBuf);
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
    if (!spec_sig || !plan->HasKnownSig(spec_sig)) {
        return BypassRejectReason::UnseenSig;
    }
    if (!HasRingHeadroom(next_key, consumed_key)) {
        return BypassRejectReason::RingFull;
    }
    if (cmdbuf_room_bytes < DefaultBypassCmdRoomBytes) {
        return BypassRejectReason::NoCmdRoom;
    }
    if (!CompactStageReady(*plan, snap, stage_idx, out_ready_reason)) {
        return BypassRejectReason::StageNotReady;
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

inline bool PrepareFlatBuffer(std::vector<std::uint32_t>& flat,
                              std::uint32_t flat_bufsize_dw,
                              std::span<const std::uint32_t> user_data) {
    if (flat_bufsize_dw < user_data.size()) {
        return false;
    }
    flat.resize(flat_bufsize_dw);
    const std::size_t ud_n = user_data.size();
    if (ud_n) {
        std::memcpy(flat.data(), user_data.data(), ud_n * sizeof(std::uint32_t));
    }
    if (flat_bufsize_dw > ud_n) {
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

inline bool FillFromCompact(const CompiledPlan& plan,
                            const CompactFlatSnapshot& snap,
                            int stage_idx,
                            std::span<const std::uint32_t> user_data,
                            std::vector<std::uint32_t>& flat) {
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
    if (tex_base + plan.cap_tex_count > snap.values_total ||
        samp_base + plan.cap_samp_count > snap.values_total ||
        cb_base + plan.cap_cb_count > snap.values_total ||
        cb_size_base + plan.cap_cb_count > snap.cb_size_total) {
        return false;
    }
    if (!PrepareFlatBuffer(flat, plan.flat_bufsize_dw, user_data)) {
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
            std::memcpy(dwords, reinterpret_cast<const void*>(first_obj + 0x10u), sizeof(dwords));
            for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                const std::uint64_t obj =
                    snap.values[tex_base + plan.compact_cands[op.cand_offset + c]];
                if (!obj) {
                    return false;
                }
                std::uint32_t other[8];
                std::memcpy(other, reinterpret_cast<const void*>(obj + 0x10u), sizeof(other));
                if (std::memcmp(dwords, other, sizeof(dwords)) != 0) {
                    return false;
                }
            }
            ScatterPlanDwords(op, dwords, flat);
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
            std::memcpy(dwords, reinterpret_cast<const void*>(first_obj), sizeof(dwords));
            for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                const std::uint64_t obj =
                    snap.values[samp_base + plan.compact_cands[op.cand_offset + c]];
                if (!obj) {
                    return false;
                }
                std::uint32_t other[4];
                std::memcpy(other, reinterpret_cast<const void*>(obj), sizeof(other));
                if (std::memcmp(dwords, other, sizeof(dwords)) != 0) {
                    return false;
                }
            }
            ScatterPlanDwords(op, dwords, flat);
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
            for (std::uint32_t c = 1; c < op.cand_count; ++c) {
                const std::uint8_t idx = plan.compact_cands[op.cand_offset + c];
                if (snap.values[cb_base + idx] != addr ||
                    snap.cb_sizes[cb_size_base + idx] != size) {
                    return false;
                }
            }
            std::uint32_t dwords[4];
            PackConstBufferDwords(op.raw, addr, size, dwords);
            ScatterPlanDwords(op, dwords, flat);
            break;
        }
        case PlanOpKind::WritableBuf:
            return false;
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

} // namespace BbRenderBoundaryCore
