// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: core lifetime registry for PS4 engine textures (Layer C,
// docs/layers/textures-memory.md). Header-only and host-independent for unit testing.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace BbTexLayerCore {

/// Bind flag bits observed in CG::DeviceTexture + 0x3b (verified against 0x21650f0 callers).
inline constexpr std::uint8_t BindSrv = 0x08;
inline constexpr std::uint8_t BindRtv = 0x20;
inline constexpr std::uint8_t BindDsv = 0x40;
inline constexpr std::uint8_t BindUav = 0x80;
inline constexpr std::uint8_t BindWritableMask = BindRtv | BindDsv | BindUav;

struct Entry {
    std::uint64_t dev_tex = 0;
    std::uint64_t gpu_addr = 0;
    std::uint32_t size = 0;
    std::uint64_t gen = 0;
    std::uint8_t dim = 0;
    std::uint8_t flags39 = 0;
    std::uint8_t flags3a = 0;
    std::uint8_t bind_flags = 0;
    bool immutable = false;
};

struct LookupResult {
    bool found = false;
    bool immutable = false;
    std::uint64_t gen = 0;
    std::uint64_t dev_tex = 0;
    std::uint64_t gpu_addr = 0;
    std::uint32_t size = 0;
    std::uint8_t dim = 0;
    std::uint8_t flags39 = 0;
    std::uint8_t flags3a = 0;
    std::uint8_t bind_flags = 0;
};

struct PendingRelease {
    std::uint64_t gpu_addr = 0;
    std::uint32_t size = 0;
    std::uint64_t gen = 0;
    std::uint64_t enqueue_tick = 0;
    bool immutable = false;
};

struct SnapshotStats {
    std::uint64_t srv_calls = 0;
    std::uint64_t registered_total = 0;
    std::uint64_t unregistered_total = 0;
    std::uint64_t unmatched_releases = 0;
    std::uint64_t live_dev_tex = 0;
    std::uint64_t live_immutable = 0;
    std::uint64_t live_bytes = 0;
    std::uint64_t live_immutable_bytes = 0;
    std::uint64_t addr_mismatch_ignored = 0;
    std::uint64_t pending_dropped = 0;
    std::uint64_t release_epoch = 0;
    std::uint64_t pending_count = 0;
};

#if defined(__APPLE__) && TARGET_OS_IPHONE
inline constexpr std::uint64_t DefaultSentinelBase = 0x7e'0000'0000ull;
inline constexpr std::uint64_t DefaultSentinelEnd = 0x7f'ffff'f000ull;
#else
inline constexpr std::uint64_t DefaultSentinelBase = 0xfc'0000'0000ull;
inline constexpr std::uint64_t DefaultSentinelEnd = 0xff'0000'0000ull;
#endif
inline constexpr std::uint64_t SentinelAlign = 4096ull;

inline constexpr bool IsSentinelAddr(std::uint64_t addr,
                                     std::uint64_t base = DefaultSentinelBase,
                                     std::uint64_t end = DefaultSentinelEnd) noexcept {
    return addr >= base && addr < end;
}

class Registry {
public:
    static constexpr std::size_t DefaultMaxPending = 8192;

    static constexpr bool ClassifyImmutable(std::uint8_t bind_flags) noexcept {
        return (bind_flags & BindSrv) != 0 && (bind_flags & BindWritableMask) == 0;
    }

    explicit Registry(std::size_t max_pending = DefaultMaxPending) noexcept
        : max_pending_(max_pending) {}

    /// Records a CG::DeviceTexture seen when a CG::ShaderResourceView is created for it.
    /// Returns true if a new DeviceTexture entry was inserted, false if ignored or already known.
    bool Register(std::uint64_t dev_tex, std::uint64_t gpu_addr, std::uint32_t size,
                  std::uint8_t dim, std::uint8_t flags39, std::uint8_t flags3a,
                  std::uint8_t bind_flags) {
        if (dev_tex == 0 || gpu_addr == 0 || size == 0) {
            return false;
        }
        // Guard against uint64 address wraparound.
        if (gpu_addr > UINT64_MAX - size) {
            return false;
        }
        const bool immutable = ClassifyImmutable(bind_flags);
        std::scoped_lock lock{mutex_};
        ++srv_calls_;
        if (const auto it = by_dev_tex_.find(dev_tex); it != by_dev_tex_.end()) {
            Entry& existing = it->second;
            if (existing.gpu_addr != gpu_addr || existing.size != size) {
                ++addr_mismatch_ignored_;
                return false;
            }
            return false;
        }
        const std::uint64_t gen = next_gen_++;
        Entry entry{
            .dev_tex = dev_tex,
            .gpu_addr = gpu_addr,
            .size = size,
            .gen = gen,
            .dim = dim,
            .flags39 = flags39,
            .flags3a = flags3a,
            .bind_flags = bind_flags,
            .immutable = immutable,
        };
        by_dev_tex_.emplace(dev_tex, entry);
        by_addr_[gpu_addr].push_back(dev_tex);
        if (size > max_size_) {
            max_size_ = size;
        }
        ++registered_total_;
        live_bytes_ += size;
        if (immutable) {
            ++live_immutable_;
            live_immutable_bytes_ += size;
        }
        return true;
    }

    /// Removes a CG::DeviceTexture when its destructor runs. If `record_release` is true, queues
    /// the released range for deferred GPU-thread cleanup.
    bool Unregister(std::uint64_t dev_tex, bool record_release) {
        if (dev_tex == 0) {
            return false;
        }
        std::scoped_lock lock{mutex_};
        const auto it = by_dev_tex_.find(dev_tex);
        if (it == by_dev_tex_.end()) {
            ++unmatched_releases_;
            return false;
        }
        const Entry entry = it->second;
        by_dev_tex_.erase(it);
        if (const auto ait = by_addr_.find(entry.gpu_addr); ait != by_addr_.end()) {
            auto& vec = ait->second;
            if (const auto vit = std::find(vec.begin(), vec.end(), dev_tex); vit != vec.end()) {
                vec.erase(vit);
            }
            if (vec.empty()) {
                by_addr_.erase(ait);
            }
        }
        ++unregistered_total_;
        live_bytes_ -= entry.size;
        if (entry.immutable) {
            --live_immutable_;
            live_immutable_bytes_ -= entry.size;
        }
        release_epoch_.fetch_add(1, std::memory_order_release);
        if (record_release && (max_pending_ != 0 || IsSentinelAddr(entry.gpu_addr))) {
            const PendingRelease rel{
                .gpu_addr = entry.gpu_addr,
                .size = entry.size,
                .gen = entry.gen,
                .immutable = entry.immutable,
            };
            if (IsSentinelAddr(entry.gpu_addr)) {
                // Never drop sentinel releases: the sentinel VA can only be recycled once the
                // GPU thread finishes draining and freeing every cached image in the range.
                pending_sentinel_.push_back(rel);
            } else {
                if (pending_.size() >= max_pending_) {
                    pending_.pop_front();
                    pending_count_.fetch_sub(1, std::memory_order_release);
                    ++pending_dropped_;
                }
                pending_.push_back(rel);
            }
            pending_count_.fetch_add(1, std::memory_order_release);
            has_pending_.store(true, std::memory_order_release);
        }
        return true;
    }

    void SetCurrentGpuTick(std::uint64_t tick) noexcept {
        gpu_tick_.store(tick, std::memory_order_release);
    }

    /// Enqueues a non-sentinel release for a destroyed DeviceTexture that never had an SRV
    /// (pure RTV/DSV). Uses gen == 0 and stamps enqueue_tick so DrainEngineReleasedImages only
    /// untracks images strictly older than destroy time (zero ABA/UAF risk).
    void EnqueueRawRelease(std::uint64_t gpu_addr, std::uint32_t size) {
        if (gpu_addr == 0 || size == 0 || gpu_addr > UINT64_MAX - size || max_pending_ == 0) {
            return;
        }
        if (IsSentinelAddr(gpu_addr)) {
            return;
        }
        const std::uint64_t tick = gpu_tick_.load(std::memory_order_acquire);
        std::scoped_lock lock{mutex_};
        if (pending_.size() >= max_pending_) {
            pending_.pop_front();
            pending_count_.fetch_sub(1, std::memory_order_release);
            ++pending_dropped_;
        }
        pending_.push_back(PendingRelease{
            .gpu_addr = gpu_addr,
            .size = size,
            .gen = 0,
            .enqueue_tick = tick,
            .immutable = false,
        });
        pending_count_.fetch_add(1, std::memory_order_release);
        has_pending_.store(true, std::memory_order_release);
    }

    /// Looks up active DeviceTexture(s) covering [addr, addr + size).
    /// Returns found=true only when at least one active entry covers the whole range.
    /// `immutable` is true only when every active entry overlapping the range is immutable.
    /// Note: when multiple immutable entries cover the range, returns the highest-gen covering one.
    LookupResult LookupCovering(std::uint64_t addr, std::uint64_t size) const {
        LookupResult out{};
        if (addr == 0 || size == 0 || addr > UINT64_MAX - size) {
            return out;
        }
        const std::uint64_t end = addr + size;
        std::scoped_lock lock{mutex_};
        if (by_addr_.empty()) {
            return out;
        }
        // Start searching from the first entry that could possibly overlap [addr, end).
        const std::uint64_t min_start = (addr > max_size_) ? (addr - max_size_) : 0;
        auto it = by_addr_.lower_bound(min_start);
        bool any_overlap = false;
        bool all_immutable = true;
        for (; it != by_addr_.end() && it->first < end; ++it) {
            for (const std::uint64_t dev_tex : it->second) {
                const auto eit = by_dev_tex_.find(dev_tex);
                if (eit == by_dev_tex_.end()) {
                    continue;
                }
                const Entry& e = eit->second;
                const std::uint64_t e_end = e.gpu_addr + e.size;
                if (e.gpu_addr >= end || e_end <= addr) {
                    continue;
                }
                any_overlap = true;
                if (!e.immutable) {
                    all_immutable = false;
                }
                // Record a covering entry (prefer exact match, otherwise highest gen).
                if (e.gpu_addr <= addr && end <= e_end) {
                    const bool is_exact = (e.gpu_addr == addr && e.size == size);
                    const bool prev_exact = (out.found && out.gpu_addr == addr && out.size == size);
                    if (!out.found || (is_exact && !prev_exact) ||
                        (is_exact == prev_exact && e.gen > out.gen)) {
                        out.found = true;
                        out.gen = e.gen;
                        out.dev_tex = e.dev_tex;
                        out.gpu_addr = e.gpu_addr;
                        out.size = e.size;
                        out.dim = e.dim;
                        out.flags39 = e.flags39;
                        out.flags3a = e.flags3a;
                        out.bind_flags = e.bind_flags;
                    }
                }
            }
        }
        out.immutable = out.found && any_overlap && all_immutable;
        return out;
    }

    /// Lock-free check for whether pending releases may be waiting.
    bool HasPendingReleases() const noexcept {
        return has_pending_.load(std::memory_order_acquire);
    }

    /// Lock-free count of queued pending releases (sentinel + non-sentinel).
    std::size_t PendingCount() const noexcept {
        return pending_count_.load(std::memory_order_acquire);
    }

    /// Lock-free epoch incremented whenever a DeviceTexture is unregistered.
    std::uint64_t ReleaseEpoch() const noexcept {
        return release_epoch_.load(std::memory_order_acquire);
    }

    /// Moves up to `max_count` pending releases into `out`.
    std::size_t DrainPendingReleases(std::vector<PendingRelease>& out, std::size_t max_count) {
        if (max_count == 0 || !has_pending_.load(std::memory_order_acquire)) {
            return 0;
        }
        std::scoped_lock lock{mutex_};
        std::size_t drained = 0;
        while (drained < max_count && !pending_sentinel_.empty()) {
            out.push_back(pending_sentinel_.front());
            pending_sentinel_.pop_front();
            ++drained;
        }
        while (drained < max_count && !pending_.empty()) {
            out.push_back(pending_.front());
            pending_.pop_front();
            ++drained;
        }
        if (drained != 0) {
            pending_count_.fetch_sub(drained, std::memory_order_release);
        }
        if (pending_.empty() && pending_sentinel_.empty()) {
            has_pending_.store(false, std::memory_order_release);
        }
        return drained;
    }

    SnapshotStats Stats() const {
        std::scoped_lock lock{mutex_};
        return SnapshotStats{
            .srv_calls = srv_calls_,
            .registered_total = registered_total_,
            .unregistered_total = unregistered_total_,
            .unmatched_releases = unmatched_releases_,
            .live_dev_tex = by_dev_tex_.size(),
            .live_immutable = live_immutable_,
            .live_bytes = live_bytes_,
            .live_immutable_bytes = live_immutable_bytes_,
            .addr_mismatch_ignored = addr_mismatch_ignored_,
            .pending_dropped = pending_dropped_,
            .release_epoch = release_epoch_.load(std::memory_order_relaxed),
            .pending_count = pending_.size() + pending_sentinel_.size(),
        };
    }

private:
    const std::size_t max_pending_;
    mutable std::mutex mutex_;
    std::unordered_map<std::uint64_t, Entry> by_dev_tex_;
    std::map<std::uint64_t, std::vector<std::uint64_t>> by_addr_;
    std::deque<PendingRelease> pending_;
    std::deque<PendingRelease> pending_sentinel_;
    std::uint64_t max_size_ = 0;
    std::uint64_t srv_calls_ = 0;
    std::uint64_t registered_total_ = 0;
    std::uint64_t unregistered_total_ = 0;
    std::uint64_t unmatched_releases_ = 0;
    std::uint64_t live_immutable_ = 0;
    std::uint64_t live_bytes_ = 0;
    std::uint64_t live_immutable_bytes_ = 0;
    std::uint64_t addr_mismatch_ignored_ = 0;
    std::uint64_t pending_dropped_ = 0;
    std::uint64_t next_gen_ = 1;
    std::atomic<std::uint64_t> release_epoch_{0};
    std::atomic<std::uint64_t> gpu_tick_{0};
    std::atomic<std::size_t> pending_count_{0};
    std::atomic<bool> has_pending_{false};
};

// Pure-virtual, unmapped synthetic VA arena for engine-owned native Metal textures (Layer 1
// Phase 2). Addresses stay strictly below the 40-bit 1 TiB T# base-address limit and outside
// BB_USER_*, BB_LOW_*, and the iOS clean RW alias range.
class SentinelArena {
public:
    explicit SentinelArena(std::uint64_t base = DefaultSentinelBase,
                           std::uint64_t end = DefaultSentinelEnd) noexcept
        : base_(base), end_(end), cursor_(base) {}

    std::uint64_t Allocate(std::uint64_t raw_size, std::uint64_t* out_slot_size = nullptr) {
        const std::uint64_t clamped = raw_size ? raw_size : SentinelAlign;
        if (clamped > UINT64_MAX - (SentinelAlign - 1)) {
            std::scoped_lock lock{mutex_};
            ++alloc_failures_;
            return 0;
        }
        const std::uint64_t slot = (clamped + (SentinelAlign - 1)) & ~(SentinelAlign - 1);
        std::scoped_lock lock{mutex_};
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second >= slot) {
                const std::uint64_t addr = it->first;
                const std::uint64_t rem = it->second - slot;
                free_.erase(it);
                if (rem != 0) {
                    free_.emplace(addr + slot, rem);
                }
                ++live_count_;
                live_bytes_ += slot;
                if (live_bytes_ > peak_bytes_) {
                    peak_bytes_ = live_bytes_;
                }
                if (out_slot_size) {
                    *out_slot_size = slot;
                }
                return addr;
            }
        }
        if (slot > end_ - cursor_) {
            ++alloc_failures_;
            return 0;
        }
        const std::uint64_t addr = cursor_;
        cursor_ += slot;
        ++live_count_;
        live_bytes_ += slot;
        if (live_bytes_ > peak_bytes_) {
            peak_bytes_ = live_bytes_;
        }
        if (out_slot_size) {
            *out_slot_size = slot;
        }
        return addr;
    }

    bool Free(std::uint64_t addr, std::uint64_t slot_size) {
        if (slot_size == 0 || addr < base_ || addr >= end_ || slot_size > end_ - addr) {
            return false;
        }
        std::scoped_lock lock{mutex_};
        auto [it, inserted] = free_.emplace(addr, slot_size);
        if (!inserted) {
            return false;
        }
        if (it != free_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second == it->first) {
                prev->second += it->second;
                free_.erase(it);
                it = prev;
            }
        }
        auto next = std::next(it);
        if (next != free_.end() && it->first + it->second == next->first) {
            it->second += next->second;
            free_.erase(next);
        }
        if (it->first + it->second == cursor_) {
            cursor_ = it->first;
            free_.erase(it);
        }
        if (live_count_ > 0) {
            --live_count_;
        }
        live_bytes_ = live_bytes_ >= slot_size ? (live_bytes_ - slot_size) : 0;
        return true;
    }

    std::uint64_t LiveCount() const {
        std::scoped_lock lock{mutex_};
        return live_count_;
    }

    std::uint64_t LiveBytes() const {
        std::scoped_lock lock{mutex_};
        return live_bytes_;
    }

    std::uint64_t PeakBytes() const {
        std::scoped_lock lock{mutex_};
        return peak_bytes_;
    }

    std::uint64_t AllocFailures() const {
        std::scoped_lock lock{mutex_};
        return alloc_failures_;
    }

private:
    const std::uint64_t base_;
    const std::uint64_t end_;
    mutable std::mutex mutex_;
    std::uint64_t cursor_;
    std::map<std::uint64_t, std::uint64_t> free_;
    std::uint64_t live_count_ = 0;
    std::uint64_t live_bytes_ = 0;
    std::uint64_t peak_bytes_ = 0;
    std::uint64_t alloc_failures_ = 0;
};

// CPU detiler for AMD/GCN Thin1DThin micro-tiled 2D mip slices (thickness=1, num_samples=1).
// Matches video_core/host_shaders/tiling.comp (ComputeSurfaceAddrFromCoordMicroTiled).
// Dimensions and pitch are in elements (pixels for uncompressed, 4x4 blocks for BCn).
inline bool DetileThin1DMip(const std::uint8_t* src, std::size_t src_size, std::uint8_t* dst,
                            std::size_t dst_row_bytes, std::uint32_t w_elems,
                            std::uint32_t h_elems, std::uint32_t pitch_elems, std::uint32_t bpe) {
    if (!src || !dst || w_elems == 0 || h_elems == 0 || bpe == 0) {
        return false;
    }
    if (pitch_elems == 0 || (pitch_elems & 7u) != 0 || pitch_elems < w_elems) {
        return false;
    }
    if (dst_row_bytes < std::size_t(w_elems) * bpe) {
        return false;
    }
    const std::size_t tiles_x = pitch_elems >> 3;
    const std::size_t tiles_y = (std::size_t(h_elems) + 7u) >> 3;
    if (tiles_x == 0 || tiles_y == 0) {
        return false;
    }
    const std::size_t micro_tile_bytes = std::size_t(64u) * bpe;
    if (tiles_x > SIZE_MAX / tiles_y || (tiles_x * tiles_y) > SIZE_MAX / micro_tile_bytes) {
        return false;
    }
    const std::size_t required = tiles_x * tiles_y * micro_tile_bytes;
    if (src_size < required) {
        return false;
    }

    for (std::uint32_t y = 0; y < h_elems; ++y) {
        const std::size_t tile_row_off = (std::size_t(y >> 3) * tiles_x) * micro_tile_bytes;
        const std::uint32_t y_bits = ((y & 1u) << 1) | ((y & 2u) << 2) | ((y & 4u) << 3);
        std::uint8_t* dst_row = dst + std::size_t(y) * dst_row_bytes;
        for (std::uint32_t x = 0; x < w_elems; ++x) {
            const std::size_t tile_off = tile_row_off + std::size_t(x >> 3) * micro_tile_bytes;
            const std::uint32_t elem_idx =
                (x & 1u) | ((x & 2u) << 1) | ((x & 4u) << 2) | y_bits;
            const std::uint8_t* s = src + tile_off + std::size_t(elem_idx) * bpe;
            std::uint8_t* d = dst_row + std::size_t(x) * bpe;
            std::memcpy(d, s, bpe);
        }
    }
    return true;
}

/// Returns true for block-compressed formats whose Vulkan compatibility class contains a
/// non-sRGB-twin sibling that Metal refuses to view without MTLTextureUsagePixelFormatView:
///   - BC4 Unorm (139) <-> BC4 Snorm (140)
///   - BC5 Unorm (141) <-> BC5 Snorm (142)
///   - BC6H Ufloat (143) <-> BC6H Sfloat (144)
/// BC1_RGBA/BC2/BC3/BC7 only pair Unorm <-> sRGB, which Metal supports without PixelFormatView.
/// Uncompressed single-layer textures stay false to preserve Apple GPU lossless compression.
inline constexpr bool NeedsFormatViewsForNative(std::uint32_t vk_format) noexcept {
    switch (vk_format) {
    case 139u: // VK_FORMAT_BC4_UNORM_BLOCK
    case 140u: // VK_FORMAT_BC4_SNORM_BLOCK
    case 141u: // VK_FORMAT_BC5_UNORM_BLOCK
    case 142u: // VK_FORMAT_BC5_SNORM_BLOCK
    case 143u: // VK_FORMAT_BC6H_UFLOAT_BLOCK
    case 144u: // VK_FORMAT_BC6H_SFLOAT_BLOCK
        return true;
    default:
        return false;
    }
}

inline constexpr std::size_t DefaultMaxPendingRetries = 64;
inline constexpr std::size_t DefaultMaxPendingRetryBytes = 128ull << 20;
inline constexpr std::uint32_t DefaultMaxRetryAttempts = 8;

enum class RetryDecision : std::uint8_t {
    Succeeded = 0,
    Retry = 1,
    DropPermanent = 2,
};

/// Pure classification for a native upload command buffer completion.
/// `is_not_permitted` must be true iff the error is MTLCommandBufferErrorNotPermitted in
/// MTLCommandBufferErrorDomain.
inline constexpr RetryDecision
ClassifyUploadOutcome(bool succeeded, bool is_not_permitted, std::uint32_t attempts,
                      std::uint32_t max_attempts = DefaultMaxRetryAttempts) noexcept {
    if (succeeded) {
        return RetryDecision::Succeeded;
    }
    if (is_not_permitted && attempts < max_attempts) {
        return RetryDecision::Retry;
    }
    return RetryDecision::DropPermanent;
}

struct PendingRetryStats {
    std::size_t pending_count = 0;
    std::size_t pending_bytes = 0;
    std::uint64_t enqueued_total = 0;
    std::uint64_t re_enqueued_total = 0;
    std::uint64_t evicted_cap = 0;
    std::uint64_t rejected_oversize = 0;
    std::uint64_t drained_total = 0;
    std::uint64_t retried_succeeded = 0;
    std::uint64_t retried_failed_perm = 0;
};

struct EnqueueResult {
    bool accepted = false;
    std::size_t evicted = 0;
};

/// Bounded, mutex-guarded FIFO queue holding native upload payloads that failed with
/// MTLCommandBufferErrorNotPermitted on the iOS background transition edge.
/// Evicted payloads are destroyed outside the mutex so ARC releases never run under the lock.
template <typename T>
class PendingRetryQueue {
public:
    struct Entry {
        T payload;
        std::size_t bytes = 0;
        std::uint32_t attempts = 0;
    };

    explicit PendingRetryQueue(std::size_t max_items = DefaultMaxPendingRetries,
                               std::size_t max_bytes = DefaultMaxPendingRetryBytes) noexcept
        : max_items_(max_items), max_bytes_(max_bytes) {}

    EnqueueResult Enqueue(T payload, std::size_t bytes, std::uint32_t attempts,
                          bool is_retry = false) {
        if (max_items_ == 0 || bytes > max_bytes_) {
            std::scoped_lock lock{mutex_};
            ++rejected_oversize_;
            return {false, 0};
        }
        std::vector<T> evicted;
        std::size_t evicted_count = 0;
        {
            std::scoped_lock lock{mutex_};
            while (!items_.empty() &&
                   (items_.size() >= max_items_ || bytes > (max_bytes_ - pending_bytes_))) {
                pending_bytes_ -= items_.front().bytes;
                evicted.push_back(std::move(items_.front().payload));
                items_.pop_front();
                ++evicted_cap_;
                ++evicted_count;
            }
            items_.push_back(Entry{
                .payload = std::move(payload),
                .bytes = bytes,
                .attempts = attempts,
            });
            pending_bytes_ += bytes;
            ++enqueued_total_;
            if (is_retry) {
                ++re_enqueued_total_;
            }
            has_pending_.store(true, std::memory_order_release);
        }
        return {true, evicted_count};
    }

    bool HasPending() const noexcept {
        return has_pending_.load(std::memory_order_acquire);
    }

    std::vector<Entry> Drain() {
        std::vector<Entry> out;
        if (!has_pending_.load(std::memory_order_acquire)) {
            return out;
        }
        std::scoped_lock lock{mutex_};
        out.reserve(items_.size());
        while (!items_.empty()) {
            out.push_back(std::move(items_.front()));
            items_.pop_front();
        }
        drained_total_ += out.size();
        pending_bytes_ = 0;
        has_pending_.store(false, std::memory_order_release);
        return out;
    }

    void NoteRetrySucceeded() noexcept {
        std::scoped_lock lock{mutex_};
        ++retried_succeeded_;
    }

    void NoteRetryPermanentFailure() noexcept {
        std::scoped_lock lock{mutex_};
        ++retried_failed_perm_;
    }

    PendingRetryStats Stats() const {
        std::scoped_lock lock{mutex_};
        return PendingRetryStats{
            .pending_count = items_.size(),
            .pending_bytes = pending_bytes_,
            .enqueued_total = enqueued_total_,
            .re_enqueued_total = re_enqueued_total_,
            .evicted_cap = evicted_cap_,
            .rejected_oversize = rejected_oversize_,
            .drained_total = drained_total_,
            .retried_succeeded = retried_succeeded_,
            .retried_failed_perm = retried_failed_perm_,
        };
    }

private:
    const std::size_t max_items_;
    const std::size_t max_bytes_;
    mutable std::mutex mutex_;
    std::deque<Entry> items_;
    std::size_t pending_bytes_ = 0;
    std::uint64_t enqueued_total_ = 0;
    std::uint64_t re_enqueued_total_ = 0;
    std::uint64_t evicted_cap_ = 0;
    std::uint64_t rejected_oversize_ = 0;
    std::uint64_t drained_total_ = 0;
    std::uint64_t retried_succeeded_ = 0;
    std::uint64_t retried_failed_perm_ = 0;
    std::atomic<bool> has_pending_{false};
};

} // namespace BbTexLayerCore
