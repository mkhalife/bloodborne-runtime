// SPDX-License-Identifier: GPL-2.0-or-later
// bloodborne-runtime: core lifetime registry for PS4 engine textures (Layer C,
// docs/layers/textures-memory.md). Header-only and host-independent for unit testing.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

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
        if (record_release && max_pending_ != 0) {
            if (pending_.size() >= max_pending_) {
                pending_.pop_front();
                ++pending_dropped_;
            }
            pending_.push_back(PendingRelease{
                .gpu_addr = entry.gpu_addr,
                .size = entry.size,
                .gen = entry.gen,
                .immutable = entry.immutable,
            });
            has_pending_.store(true, std::memory_order_release);
        }
        return true;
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
        while (drained < max_count && !pending_.empty()) {
            out.push_back(pending_.front());
            pending_.pop_front();
            ++drained;
        }
        if (pending_.empty()) {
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
            .pending_count = pending_.size(),
        };
    }

private:
    const std::size_t max_pending_;
    mutable std::mutex mutex_;
    std::unordered_map<std::uint64_t, Entry> by_dev_tex_;
    std::map<std::uint64_t, std::vector<std::uint64_t>> by_addr_;
    std::deque<PendingRelease> pending_;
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
    std::atomic<bool> has_pending_{false};
};

} // namespace BbTexLayerCore
