// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the game's frame rate set free by hooks in its code (bbport_frame_rate.h).
// From bbport 0.6 (8185b88, deadinside28/bloodborne_pc). On macOS the stubs run in bbcpu: their
// page is added to its guest code ranges, and the stub's call of FrameStep is a host call.
//
// The game's main loop (0x2018d20) runs its frame pacer (0x2034770: it waits for the frame time
// its mode asks, 1/30 s, and measures the frame at [pacer + 0x264]) and then steps the game by a
// fixed 1/30 s (0x2018e36). The hooks keep the pacer's mode at one vblank and no frame time to
// wait for beyond the shortest frame, and step the game by the measured frame time (1/480 to
// 1/30 s: below 30 FPS the game slows down, as it always did).
//
// What the game ties to a 30 FPS frame besides (found by the frame time each function is called
// with, BB_RE_ENTRY, and by what its code does with the constant): subsystems stepped by a fixed
// 1/30 s, per-frame steps and approaches, per-frame damping. Their instructions read the constant
// from a page next to the image instead (the instruction's own address operand moved; the game's
// code is otherwise as it was), where FrameStep writes the value for this frame's time: a step of
// 1/30 s becomes the frame's time, a per-frame factor f becomes f^(frames) for the frame's length
// in 30 FPS frames. Durations the game converts from 30 FPS frames into seconds stay as they are:
// what counts them down uses the real time.
#include "common/types.h"
#include "bbport_frame_rate.h"
#include "bbport_guest_code.h"
#include "bbport_settings.h"
#include "cpu/bbcpu.h"
#include "platform.h"

#include <sys/mman.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <TargetConditionals.h>
#include <mach/mach_time.h>
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace BbFrameRate {
namespace {
using BbGuestCode::Emitter;
using u64 = std::uint64_t;
using u8 = std::uint8_t;

std::atomic<bool> unlocked{false};
u64 image_base = 0;

constexpr float Frame30 = 1.0f / 30.0f;
/// The highest frame rate the pacer allows ("uncap", and the most BB_FPS_LIMIT can ask for). The
/// game itself breaks above it: on loading screens at 880-1000 FPS its main loop outran its worker
/// threads and a pool allocator popped a freed node (guest fault at +0x263b8e7, 2 of 2 loads);
/// at 480 all loads went through (4 of 4). The cap was 240 before.
constexpr int MaxRate = 480;
constexpr float ShortestFrame = 1.0f / MaxRate;

/// What the redirected instructions read, rewritten by FrameStep for each frame.
struct alignas(64) Live {
    float dt = Frame30;               ///< the frame's time: the game steps by it
    float shortest = ShortestFrame;   ///< the pacer's frame time target
    float pad[2] = {};
    float decay95[4] = {0.95f, 0.95f, 0.95f, 0.95f}; ///< 0.95 per 30 FPS frame (read as four)
    float approach30 = Frame30;       ///< a 1/30 approach per 30 FPS frame
    float approach10 = 0.1f;          ///< a 0.1 approach per 30 FPS frame
    float step_down = -0.1f;          ///< -0.1 per 30 FPS frame
    float step_up = 0.1f;             ///< +0.1 per 30 FPS frame
    float decay08 = 0.8f;             ///< 0.8 per 30 FPS frame
    float cloth = 1.0f;               ///< cloth constraints' stiffness
};
Live* live = nullptr;
int base_rate = 0;               /// the launched mode's rate (with BB_FPS_LIMIT)
std::atomic<int> live_limit{0};

/// The pacer at the main loop's step (rdi: it): this frame's values.
void PS4_SYSV_ABI FrameStep(u64 pacer) {
    const float measured = *reinterpret_cast<const float*>(pacer + 0x264);
    float dt = std::clamp(std::isfinite(measured) ? measured : Frame30, live->shortest, Frame30);
    // BB_FRAME_DT_SMOOTH=a (diagnostics, 0 < a < 1): the step follows the measured frame time by
    // that fraction a frame, so frame-to-frame jitter of the measurement does not reach the
    // simulation (time stays right on average).
    static const float smooth = [] {
        const char* env = std::getenv("BB_FRAME_DT_SMOOTH");
        const float a = env && *env ? std::strtof(env, nullptr) : 0.0f;
        return a > 0.0f && a < 1.0f ? a : 0.0f;
    }();
    if (smooth > 0.0f) {
        static float smoothed = 0.0f;
        smoothed = smoothed > 0.0f ? smoothed + smooth * (dt - smoothed) : dt;
        dt = std::clamp(smoothed, live->shortest, Frame30);
    }
    const float frames = dt * 30.0f; // the frame's length in 30 FPS frames
    live->dt = dt;
    const float decay95 = std::pow(0.95f, frames);
    for (float& d : live->decay95) d = decay95;
    live->approach30 = 1.0f - std::pow(1.0f - Frame30, frames);
    live->approach10 = 1.0f - std::pow(0.9f, frames);
    live->step_down = -0.1f * frames;
    live->step_up = 0.1f * frames;
    live->decay08 = std::pow(0.8f, frames);
    // The cloth setups' range checks of Stiffness, Rigid Factor and Allowed Compression and a few
    // uses of 1.0 next to them: the game's 1.0. The cloth follows the frame rate by its constraints'
    // stiffness factor instead (ClothStiffnessFactor, bbport 0.7); the bound of 0.5 from 60 FPS up
    // that came before only clamped a range and the cloth still fluttered above 30 FPS.
    // BB_CLOTH_STIFFNESS=value (diagnostics): another value there.
    static const float cloth_override = [] {
        const char* env = std::getenv("BB_CLOTH_STIFFNESS");
        return env && *env ? std::strtof(env, nullptr) : -1.0f;
    }();
    live->cloth = cloth_override > 0.0f ? cloth_override : 1.0f;
}

// ---- Cloth: the constraints' stiffness factor per substep (bbport 0.7, #58) ----
// From deadinside28/bloodborne_pc 0.7 (0fc2921, gpu/shim/bbport_frame_rate.cpp), without its
// experiment switches.
/// The game's exponent of Havok's stiffness adaptation (0x48d7bbc: -1.725), read at start.
float cloth_exponent = -1.725f;
std::atomic<u64> cloth_calls{0};

/// Havok's stiffness factor of a constraint set for one substep (0x1167a80, replaced): `mode` 2
/// adapts the constraints' stiffness to how often they are solved, (substeps x a x b)^-1.725
/// (a, b the instance's scales at +0x1d0/+0x1d4), for a set of type 8 the iteration's share
/// instead and for types 5 and 10 only the last substep. The substeps are per frame: at 60 FPS
/// the cloth is solved twice as often as at 30 FPS by the same factor, and stiffer by as much (it
/// flutters). The factor here is the game's x frames (the frame's length in 30 FPS frames): the
/// cloth is pulled as far per second as at 30 FPS. At 30 FPS it is the game's.
float PS4_SYSV_ABI ClothStiffnessFactor(const u8* set, int mode, int iteration, int substeps, float a,
                                        float b) {
    const std::uint32_t type = *reinterpret_cast<const std::uint32_t*>(set + 0x18);
    if (cloth_calls.fetch_add(1, std::memory_order_relaxed) == 20000) {
        std::printf("Frame rate: cloth stiffness factor at %.0f FPS: x%.3f\n", 1.0f / live->dt, live->dt * 30.0f);
    }
    const bool adapts = mode == 2 && !(substeps == 1 && a == 1.0f && b == 1.0f);
    if (adapts && type == 8) {
        return float(iteration + 1) / float(substeps);
    }
    if (adapts && (type == 5 || type == 10)) {
        return substeps - 1 == iteration ? 1.0f : 0.0f;
    }
    const float game = adapts ? std::pow(float(substeps) * a * b, cloth_exponent) : 1.0f;
    if (type == 5 || type == 8 || type == 10) {
        return game;
    }
    // A constraint solved with stiffness k pulls its particles k of the way per solve: at 30 FPS
    // k a frame, at any frame rate ~k x frames a frame. x0.5 at 60 FPS, the community's value.
    return game * live->dt * 30.0f;
}

// ---- Redirected constants: instruction (its RIP-relative operand), the constant, the value ----
struct Redirect {
    u64 site;
    u64 constant;
    std::size_t value; ///< offsetof(Live, ..)
};
#define LIVE(field) offsetof(Live, field)
#define BB_LIVE_REDIRECT(site, constant, field) {site, constant, LIVE(field)},
constexpr Redirect Redirects[] = {
#include "bbport_live_sites.def"
};
static_assert(std::size(Redirects) == 48);
#undef LIVE

/// [address, address + size) writable (the loader sets the image's protection after
/// bbgpu_patch_image; hooks installed earlier, BbGuestHooks, may have set a page's already).
void Writable(u64 address, std::size_t size) {
    const u64 page = u64(sysconf(_SC_PAGESIZE));
    const u64 start = address & ~(page - 1);
#if defined(__APPLE__)
    // Before the loader's own protection; bbcpu reads the code, it never runs as is.
    mprotect(reinterpret_cast<void*>(start), address + size - start, PROT_READ | PROT_WRITE);
#else
    mprotect(reinterpret_cast<void*>(start), address + size - start, PROT_READ | PROT_WRITE | PROT_EXEC);
#endif
}

/// The instruction at `r.site` reads `r.constant` RIP-relative (a VEX instruction, no immediate
/// after the operand): it reads the live value instead.
bool RedirectOperand(const Redirect& r) {
    u8* code = reinterpret_cast<u8*>(image_base + r.site);
    std::size_t disp_at = 0, length = 0;
    if (code[0] == 0xc5 && (code[3] & 0xc7) == 0x05) {
        disp_at = 4, length = 8;
    } else if (code[0] == 0xc4 && (code[4] & 0xc7) == 0x05) {
        disp_at = 5, length = 9;
    } else {
        return false;
    }
    std::int32_t disp = 0;
    std::memcpy(&disp, code + disp_at, 4);
    const u64 next = image_base + r.site + length;
    if (next + std::int64_t(disp) != image_base + r.constant) return false;
    const std::int64_t to = std::int64_t(reinterpret_cast<u64>(live) + r.value) - std::int64_t(next);
    if (to != std::int32_t(to)) return false;
    const std::int32_t to32 = std::int32_t(to);
    Writable(reinterpret_cast<u64>(code + disp_at), 4);
#ifdef BB_HAVE_BBCPU
    const bool redirect_recomp = !(std::getenv("BB_REDIRECT_RECOMP") && std::getenv("BB_REDIRECT_RECOMP")[0] == '0');
    if (redirect_recomp) {
        bbcpu_recomp_allow_patch(image_base + r.site + disp_at, code + disp_at, 4);
    }
#endif
    std::memcpy(code + disp_at, &to32, 4);
    return true;
}

// ---- Detours: the instructions at a site replaced by a jump to a stub ----
u8* stub_page = nullptr;
std::size_t stub_used = 0;
constexpr std::size_t StubPageSize = 4096;

/// `e` into the stub page; a jump to it at `site` over `length` bytes (the rest int3) if the site
/// holds `expected`.
bool Detour(u64 site, const u8* expected, std::size_t length, const Emitter& e) {
    u8* code = reinterpret_cast<u8*>(image_base + site);
    if (length < 5 || std::memcmp(code, expected, length) != 0 || e.overflow ||
        stub_used + e.size > StubPageSize) {
        return false;
    }
    u8* stub = stub_page + stub_used;
    const std::int64_t rel = std::int64_t(reinterpret_cast<u64>(stub)) - std::int64_t(image_base + site + 5);
    if (rel != std::int32_t(rel)) return false;
    std::memcpy(stub, e.code.data(), e.size);
    stub_used += (e.size + 15) & ~std::size_t(15);
    const std::int32_t rel32 = std::int32_t(rel);
    Writable(reinterpret_cast<u64>(code), length);
    code[0] = 0xe9;
    std::memcpy(code + 1, &rel32, 4);
    for (std::size_t i = 5; i < length; ++i) code[i] = 0xcc;
    return true;
}

/// The pacer's mode, after the game chose it (0x203493d, `lea r15, [r12 + 0x268]`; r12 the
/// pacer): one vblank (+0x10), no flip skipping (+0x14), the shortest frame as the frame time
/// target (+0x18), no vblank counts to wait for (+0x268, +0x26c).
bool HookPacerMode() {
    constexpr u8 code[] = {0x4d, 0x8d, 0xbc, 0x24, 0x68, 0x02, 0x00, 0x00};
    Emitter e;
    e.Bytes({0x41, 0xc7, 0x44, 0x24, 0x10, 0x01, 0x00, 0x00, 0x00}); // mov dword [r12 + 0x10], 1
    e.Bytes({0x41, 0xc6, 0x44, 0x24, 0x14, 0x00});                   // mov byte [r12 + 0x14], 0
    e.Bytes({0x50, 0x48, 0xb8});                                       // push rax; movabs rax,
    e.U64(reinterpret_cast<u64>(&live->shortest));                     //   &shortest
    e.Bytes({0x8b, 0x00});                                             // mov eax, [rax]
    e.Bytes({0x41, 0x89, 0x44, 0x24, 0x18, 0x58});                     // mov [r12 + 0x18], eax; pop rax
    e.Bytes({0x49, 0xc7, 0x84, 0x24, 0x68, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}); // mov qword [r12 + 0x268], 0
    for (const u8 b : code) e.Bytes({b});
    e.JmpAbs(image_base + 0x203493d + sizeof(code));
    return Detour(0x203493d, code, sizeof(code), e);
}

namespace {
constexpr int64_t kMaxPacerWaitUs = 250000; ///< cap wait against extreme deltas or clock steps
constexpr int64_t kMinPacerSleepNs = 50000; ///< skip sub-50 us sleeps to avoid wake thrashing
#ifdef __APPLE__
constexpr int64_t kCoarseWakeLeadNs = 1500000;  ///< stage 1 wakes 1.5 ms before the spin window
constexpr int64_t kCoarseWakeSlackNs = 500000;  ///< minimum sleep duration for stage 1
constexpr int64_t kCoarseWakeThreshNs = kCoarseWakeLeadNs + kCoarseWakeSlackNs;
#endif

void CpuRelax() {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ volatile("pause" ::: "memory");
#endif
}

int64_t WallUs() {
    timeval tv{};
    gettimeofday(&tv, nullptr);
    return int64_t(tv.tv_sec) * 1000000LL + int64_t(tv.tv_usec);
}

#ifdef __APPLE__
uint64_t NsToTicks(int64_t ns) {
    if (ns <= 0) {
        return 0;
    }
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t t{1, 1};
        mach_timebase_info(&t);
        if (t.numer == 0) {
            t = {1, 1};
        }
        return t;
    }();
    return uint64_t((__int128(ns) * __int128(tb.denom)) / __int128(tb.numer));
}
#else
int64_t MonoNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return int64_t(ts.tv_sec) * 1000000000LL + int64_t(ts.tv_nsec);
}
#endif
} // namespace

/// Replaces the frame pacer's wait paths (0x2034ad7..0x2034c55: the pure gettimeofday() spin
/// when r8b != 0 and the sceKernelUsleep + 5 ms spin when r8b == 0) with a monotonic wait
/// (two-stage mach_wait_until on Apple, CLOCK_MONOTONIC nanosleep elsewhere) until the final
/// BB_PACER_SPIN_US microseconds, then stores the wall clock in [pacer + 0x28].
void PS4_SYSV_ABI PacerWait(u64 pacer, float remaining_sec, float target_sec) {
    if (!(remaining_sec > 0.0f) || !std::isfinite(remaining_sec)) {
        return;
    }
    int64_t wall_us = WallUs();
    int64_t wait_us = int64_t(std::min(remaining_sec, float(kMaxPacerWaitUs) / 1000000.0f) * 1000000.0f);
    if (target_sec > 0.0f && std::isfinite(target_sec) &&
        target_sec <= float(kMaxPacerWaitUs) / 1000000.0f) {
        // Compute remaining time from the pacer's frame start timestamp to avoid per-frame drift.
        const int64_t start_us = *reinterpret_cast<const int64_t*>(pacer + 0x20);
        if (wall_us >= start_us) {
            const int64_t target_deadline = start_us + int64_t(target_sec * 1000000.0f);
            wait_us = std::min<int64_t>(target_deadline - wall_us, kMaxPacerWaitUs);
        }
    }
    static const int64_t spin_ns = [] {
#if defined(__APPLE__) && TARGET_OS_IPHONE
        // Wider default on iOS to absorb timer wakeup jitter before the 60 Hz flip slot.
        constexpr int64_t kDefaultSpinUs = 2000;
#else
        constexpr int64_t kDefaultSpinUs = 500;
#endif
        const char* env = std::getenv("BB_PACER_SPIN_US");
        const int64_t us = (!env || !*env) ? kDefaultSpinUs
                                           : std::clamp<int64_t>(std::strtoll(env, nullptr, 10), 0, 5000);
        return us * 1000LL;
    }();
    if (wait_us > 0) {
#ifdef __APPLE__
        const uint64_t deadline_ticks = mach_absolute_time() + NsToTicks(wait_us * 1000LL);
        const uint64_t spin_ticks = NsToTicks(spin_ns);
        const uint64_t min_sleep_ticks = NsToTicks(kMinPacerSleepNs);
        const uint64_t coarse_ticks = NsToTicks(spin_ns + kCoarseWakeLeadNs);
        const uint64_t coarse_thresh_ticks = NsToTicks(spin_ns + kCoarseWakeThreshNs);
        for (;;) {
            const uint64_t now = mach_absolute_time();
            if (now >= deadline_ticks) {
                break;
            }
            const uint64_t rem = deadline_ticks - now;
            if (rem > coarse_thresh_ticks) {
                mach_wait_until(deadline_ticks - coarse_ticks);
            } else if (rem > spin_ticks + min_sleep_ticks) {
                mach_wait_until(deadline_ticks - spin_ticks);
            } else {
                CpuRelax();
            }
        }
#else
        const int64_t deadline_ns = MonoNs() + wait_us * 1000LL;
        for (;;) {
            const int64_t rem_ns = deadline_ns - MonoNs();
            if (rem_ns <= 0) {
                break;
            }
            if (rem_ns > spin_ns + kMinPacerSleepNs) {
                const int64_t sleep_ns = rem_ns - spin_ns;
                timespec req{time_t(sleep_ns / 1000000000LL), long(sleep_ns % 1000000000LL)};
                nanosleep(&req, nullptr);
            } else {
                CpuRelax();
            }
        }
#endif
        wall_us = WallUs();
    }
    *reinterpret_cast<int64_t*>(pacer + 0x28) = wall_us;
}

bool HookPacerSleep() {
    // 0x2034ad7: testb %r8b, %r8b; je 0x2034b7a
    constexpr u8 code[] = {0x45, 0x84, 0xc0, 0x0f, 0x84, 0x9a, 0x00, 0x00, 0x00};
    Emitter e;
    e.SaveVolatile();
    e.SaveXmm();
    e.Bytes({0x49, 0x8b, 0x3c, 0x24});       // mov rdi, [r12] (saved original r12 = pacer)
    e.Bytes({0x0f, 0x28, 0xcb});             // movaps xmm1, xmm3 (target_sec)
    e.CallAbs(reinterpret_cast<const void*>(&PacerWait));
    e.RestoreXmm();
    e.RestoreVolatile();
    e.Bytes({0x49, 0x8b, 0x74, 0x24, 0x28}); // mov rsi, [r12 + 0x28] (live at 0x2034c55)
    e.JmpAbs(image_base + 0x2034c55);
    return Detour(0x2034ad7, code, sizeof(code), e);
}

/// The pacer keeps its one vblank when a frame came late (0x2034d96: `test dl, dl; je; mov eax,
/// [r12 + 0x10]`, then eax is stored back: 0 when late).
bool HookPacerLate() {
    constexpr u8 code[] = {0x84, 0xd2, 0x74, 0x05, 0x41, 0x8b, 0x44, 0x24, 0x10};
    Emitter e;
    e.Bytes({0x84, 0xd2});                   // test dl, dl
    e.Bytes({0x41, 0x8b, 0x44, 0x24, 0x10}); // mov eax, [r12 + 0x10]
    e.JmpAbs(image_base + 0x2034d9f);
    return Detour(0x2034d96, code, sizeof(code), e);
}

/// The main loop's step (0x2018e36: `mov dword [rbp - 0x38], 1/30`, its time; rbx the pacer):
/// FrameStep, then the frame's time.
bool HookStep() {
    constexpr u8 code[] = {0xc7, 0x45, 0xc8, 0x89, 0x88, 0x08, 0x3d};
    Emitter e;
    e.SaveVolatile();
    e.Bytes({0x48, 0x89, 0xdf}); // mov rdi, rbx
    e.CallAbs(reinterpret_cast<const void*>(&FrameStep));
    e.RestoreVolatile();
    e.StoreToFrame(&live->dt, -0x38);
    e.JmpAbs(image_base + 0x2018e36 + sizeof(code));
    return Detour(0x2018e36, code, sizeof(code), e);
}

/// A subsystem stepped by a fixed 1/30 s (`mov dword [rbp + offset], 1/30` at `site`): by the
/// frame's time.
bool HookFixedStep(u64 site, std::int8_t offset) {
    const u8 code[] = {0xc7, 0x45, u8(offset), 0x89, 0x88, 0x08, 0x3d};
    Emitter e;
    e.StoreToFrame(&live->dt, offset);
    e.JmpAbs(image_base + site + sizeof(code));
    return Detour(site, code, sizeof(code), e);
}

/// The run's wall check (0x1514c24: the distance moved this frame x 30 = a speed at 30 FPS): the
/// distance divided by the frame's time ([rbp - 0x74], the character update's), a speed at any
/// frame rate. Above ~90 FPS the per-frame distance fell under the check's threshold and the run
/// dropped to half speed.
/// 1: done by the hook, 2: the community's Sprint Fix patch already did it, 0: other code.
int HookRunSpeed() {
    constexpr u64 site = 0x1514c24;
    const u8* code = reinterpret_cast<const u8*>(image_base + site);
    constexpr u8 patched[] = {0xc5, 0xfa, 0x5e, 0x45, 0x8c, 0x0f, 0x1f, 0x00}; // vdivss; nop
    if (std::memcmp(code, patched, sizeof(patched)) == 0) {
        return 2;
    }
    std::int32_t disp = 0;
    std::memcpy(&disp, code + 4, 4);
    if (code[0] != 0xc5 || code[1] != 0xfa || code[2] != 0x59 || code[3] != 0x05 ||
        image_base + site + 8 + std::int64_t(disp) != image_base + 0x492632c) {
        return 0;
    }
    u8 expected[8];
    std::memcpy(expected, code, 8);
    Emitter e;
    e.Bytes({0xc5, 0xfa, 0x5e, 0x45, 0x8c}); // vdivss xmm0, xmm0, [rbp - 0x74]
    e.JmpAbs(image_base + site + 8);
    return Detour(site, expected, 8, e) ? 1 : 0;
}

/// Havok's stiffness factor (0x1167a80: `push rbp; mov rbp, rsp; push r15`) by
/// ClothStiffnessFactor, its arguments as they are (a jump from the function's entry: the
/// caller's return address is on the stack, and bbcpu calls the host function from there).
bool HookClothStiffness() {
    constexpr u64 site = 0x1167a80;
    constexpr u8 code[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57};
    std::memcpy(&cloth_exponent, reinterpret_cast<const void*>(image_base + 0x48d7bbc), sizeof(float));
    if (!(cloth_exponent < 0.0f && cloth_exponent > -4.0f)) return false;
#ifdef BB_HAVE_BBCPU
    const bool use_native = !(std::getenv("BB_NATIVE_CLOTH") && std::getenv("BB_NATIVE_CLOTH")[0] == '0');
    if (use_native && bbcpu_enabled()) {
        if (std::memcmp(reinterpret_cast<const void*>(image_base + site), code, sizeof(code)) != 0) {
            return false;
        }
        bbcpu_set_native(image_base + site, reinterpret_cast<const void*>(&ClothStiffnessFactor));
        bbcpu_recomp_exclude(image_base + site, sizeof(code));
        return true;
    }
#endif
    Emitter e;
    e.JmpAbs(reinterpret_cast<u64>(&ClothStiffnessFactor));
    return Detour(site, code, sizeof(code), e);
}

/// A mapping within +-2 GiB of the image, for rel32 jumps and RIP-relative operands.
u8* MapNear(int prot) {
#if defined(__APPLE__)
    // The addresses around the image are reserved for the guest (platform.c): the runtime's low
    // memory, handed out after the image, which bbcpu reaches like any guest memory.
    // Written as data first (no PROT_EXEC: arm64 refuses writable code outside MAP_JIT); bbcpu
    // only reads the stubs.
    void* p = bb_low_map(StubPageSize, prot & ~PROT_EXEC);
    const std::int64_t distance = std::int64_t(reinterpret_cast<u64>(p)) - std::int64_t(image_base);
    if (p && distance > -(std::int64_t(1) << 31) + (std::int64_t(1) << 28) &&
        distance < (std::int64_t(1) << 31) - (std::int64_t(1) << 28)) {
        return static_cast<u8*>(p);
    }
    return nullptr;
#else
    for (u64 k = 1; k <= 64; ++k) {
        const u64 hint = image_base - k * (8ull << 20);
        void* p = mmap(reinterpret_cast<void*>(hint), StubPageSize, prot,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p != MAP_FAILED) return static_cast<u8*>(p);
    }
    return nullptr;
#endif
}
} // namespace

void PatchImage(unsigned char* image, std::uint64_t) {
    // BB_FPS (run.sh, the launcher's frame rate): uncap (default), 60 or 90 (the same, at most that
    // many frames a second), 30 (the game's own). BB_FRAME_HOOKS=0: the community's frame rate
    // patches instead (scripts/patches.py; comparisons). BB_PACER_SLEEP=0 disables the pacer
    // sleep detour (active in both native 30 FPS and frame-hooked modes).
    const char* fps = std::getenv("BB_FPS");
    const char* hooks = std::getenv("BB_FRAME_HOOKS");
    const char* pacer_sleep_env = std::getenv("BB_PACER_SLEEP");
    const bool pacer_sleep = !(pacer_sleep_env && pacer_sleep_env[0] == '0');
    const int mode = !fps || std::strcmp(fps, "uncap") == 0 ? MaxRate : std::atoi(fps);
    const bool frame_hooks = !(mode <= 30 || (hooks && hooks[0] == '0'));
    if (!frame_hooks && !pacer_sleep) {
        return;
    }
    image_base = reinterpret_cast<u64>(image);
    stub_page = MapNear(PROT_READ | PROT_WRITE | PROT_EXEC);
    if (!stub_page) {
        std::printf("Frame rate: no stub memory next to the game's code; hooks disabled\n");
        return;
    }
    if (bbcpu_enabled()) {
        bbcpu_add_guest_code(reinterpret_cast<uintptr_t>(stub_page), StubPageSize);
    }
    const bool sleep_hooked = pacer_sleep && HookPacerSleep();
    if (pacer_sleep) {
        std::printf("Frame rate: pacer sleep wait %s\n",
                    sleep_hooked ? "installed" : "skipped (unexpected code at 0x2034ad7)");
    }
    if (!frame_hooks) {
        mprotect(stub_page, StubPageSize, PROT_READ | PROT_EXEC);
        return;
    }
    u8* data = MapNear(PROT_READ | PROT_WRITE);
    if (!data) {
        mprotect(stub_page, StubPageSize, PROT_READ | PROT_EXEC);
        std::printf("Frame rate: no data memory next to the game's code: 30 FPS\n");
        return;
    }
    live = new (data) Live{};
    // The mode's rate and BB_FPS_LIMIT (the launcher's frame rate limit): the game's pacer waits for
    // it itself, before the frame's simulation (lower latency than holding finished frames back at
    // the present).
    int rate = std::clamp(mode, 30, MaxRate);
    if (const char* limit = std::getenv("BB_FPS_LIMIT"); limit && std::atoi(limit) > 0) {
        rate = std::min(rate, std::clamp(std::atoi(limit), 30, MaxRate));
    }
    live->shortest = 1.0f / float(rate);
    base_rate = rate;
    // The core first: without all three the game keeps its own frame rate.
    if (!(HookPacerMode() && HookPacerLate() && HookStep())) {
        std::printf("Frame rate: the game's frame pacer is not the expected code: 30 FPS\n");
        mprotect(stub_page, StubPageSize, PROT_READ | PROT_EXEC);
        return;
    }
    unlocked = true;
    BbSettings::SetLiveFpsLimit(SetLimit);
    int steps = HookFixedStep(0x17f9b71, -0x48) + HookFixedStep(0x1572a7d, -0x30);
    const int run = HookRunSpeed();
    const bool cloth = HookClothStiffness();
    if (!cloth) {
        std::printf("Frame rate: Havok's cloth stiffness is not the expected code: the cloth keeps the "
                    "game's stiffness per solve\n");
    }
    int redirected = 0;
    for (const Redirect& r : Redirects) {
        if (RedirectOperand(r)) {
            ++redirected;
        } else {
            std::printf("Frame rate: %#llx is not the expected code, left as it is\n", (unsigned long long)r.site);
        }
    }
    mprotect(stub_page, StubPageSize, PROT_READ | PROT_EXEC);
    std::printf("Frame rate: free (hooks, no patches): the game steps by each frame's time "
                "(1/%.0f..1/30 s); %d fixed steps, %d of %zu per-frame values follow the frame's "
                "time, the run's wall check %s\n",
                1.0f / live->shortest, steps, redirected, std::size(Redirects),
                run == 1 ? "by speed" : run == 2 ? "by speed (a Sprint Fix patch did it already)"
                                                 : "unchanged (not found)");
}

bool Unlocked() {
    return unlocked.load(std::memory_order_relaxed);
}
void SetLimit(int fps) {
    live_limit.store(fps, std::memory_order_relaxed);
    if (!unlocked.load(std::memory_order_relaxed) || !live) {
        return;
    }
    const int rate = fps > 0 ? std::clamp(fps, 30, MaxRate) : base_rate;
    live->shortest = 1.0f / float(rate);
    std::printf("Frame rate: limit %d FPS (live)\n", rate);
}
int Limit() {
    return live_limit.load(std::memory_order_relaxed);
}
} // namespace BbFrameRate
