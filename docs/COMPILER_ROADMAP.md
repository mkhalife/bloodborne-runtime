# Compiler and Recompiler Optimization Roadmap

Target repositories:
- `bloodborne-recomp` (`tools/recomp/bbrecomp.c`, `scan.c`, `build_library.py`, `recomp.sh`)
- `bbcpu` (`src/recomp/rc.h`, `src/cpu/`)
- `bloodborne-runtime` (`src/runtime_libc.c`, `src/runtime_game_lock.c`, `src/runtime_native.c`, `gpu/`)

This document tracks what is true now, what remains, and what stays intentionally out of scope. Measurements below come from `iPhone19,4` (Apple A20 Pro, 11,569 MiB RAM), Apple Silicon Mac test runs, and upstream reference figures.

## Measured Baseline

| Metric | iPhone (`iPhone19,4`, A20 Pro, current) | Upstream Reference |
|---|---|---|
| Unified memory / Jetsam headroom | 11,569 MiB / 7,956 MiB (paid entitlements) | 18 GB (M3 Pro) / 3.29 GiB (iPhone 17 Pro Max, free Apple ID) |
| Active Metal RAM (`PoolPieces`, 64 MiB) | 3.2–4.5 GiB across DLC bosses | 6.2–7.4 GiB without backing alias (`iPhone19,4`) |
| Recompiled functions active | 181,539 / 181,570 (99.98%) | 181,521 / 181,570 (M3 Pro) |
| Calls into translator | 2.0k–4.9k/s (0.04%–0.10% of calls) | 9,400/s, down from 69,600/s (M3 Pro) |
| Active CPU (% of 1 core, 30 FPS) | 158%–226% in DLC boss combat | 344% recompiled vs 402% translated (M3 Pro) |
| Steady-state FPS (`1024×720` / `1280×900` / MetalFX) | Locked 30.0 FPS (69%–82% GPU idle) | 38–42 FPS cool → 22–25 FPS throttled (iPhone 17 Pro Max) |

## Now

1. **PS4 GPU command-buffer and user-data bypass (`BB_RENDER_BOUNDARY=flat`)**
   - Test on Apple Silicon Mac first: bypasses the PS4 user-data walker on 92% of draw stages and 79% of dispatch stages (measured on M3 Pro upstream), targeting lower GPU-thread CPU cost once observer overhead is trimmed.
   - Verify visual parity across areas before enabling on iOS.
2. **PS4 textures and memory (see Priorities in `bloodborne-mac/docs/ROADMAP.md`)**
   - Moving toward engine-owned texture objects targets lower memory usage and tracking CPU, reducing VM compression spikes during zone loads and sustained play.
3. **Idle and spin CPU trimming**
   - Test lowering or removing the 20 µs recorder busy-spin in `gpu/shadps4/video_core/renderer_vulkan/vk_scheduler.cpp` (`RecorderThread`).
   - Evaluate muting/pausing FMOD processing when the app is backgrounded.

## Later

1. **Selective x86→ARM64 memory-ordering relaxation**
   - Upstream measured an unordered library at 311% CPU vs ordered 344% on M3 Pro (33 CPU points).
   - Safe progression:
     - Mark loads from `.rodata`, constant tables, and immutable descriptors as relaxed.
     - Coalesce redundant acquire/release barriers within a single basic block between synchronization calls.
     - Evaluate an opt-in synchronization-boundary mode backed by long multi-area soak tests and `BB_RECOMP_OFF` bisection.
   - Risk: high for broad relaxation (rare data races can manifest silently); strictly Mac-first.
2. **Hot host-call inlining and `rc_call` compactness**
   - Inline fast paths in `bbcpu/src/recomp/rc.h` for top integer/math host imports (`memcpy`, `memset`, `ldiv`, `thread_self`, uncontended mutex lock/unlock, `sinf`/`cosf`/`powf`) and keep leaf `rc_call` dispatch L1-resident.
   - Targets lower call overhead on both iOS and Mac.
3. **LLVM PGO and cold-block outlining**
   - Compile generated C files with `-fprofile-generate` from a representative Clinic/Yharnam walk, then `-fprofile-use`, and outline `rc_fallback` cold stubs with `__attribute__((cold, noinline))`.
   - Goal: shrink hot-loop i-cache footprint and lower `librecomp.dylib` mapping pressure.
4. **30 Hz ProMotion hint and 40/60 FPS exploration**
   - Guard the 15.0 ms (60 Hz) `afterMinimumDuration` ceiling in `mtl_present.mm` so a 40 FPS target is not clamped.
   - Replace/augment with an iOS 15+ `CADisplayLink` `preferredFrameRateRange` hint (`{30, 60, 30}`) so LTPO OLED panels drop toward 30 Hz without holding Metal drawables.
   - Re-evaluate 40/60 FPS and native `1536×1080` after thermals and `BB_RENDER_BOUNDARY=flat` are measured.

## Not taken

- **Replacing `setjmp`-calling functions:** kept in the translator intentionally for `longjmp` unwind safety.
- **Recompiling patched/hooked entry functions:** patched at runtime by frame-rate and job-slot hooks.
- **Forcing `afterMinimumDuration: 0.030` on iOS:** stalled `nextDrawable` for 29.7 ms every frame and starved the swapchain.
- **Lowering `bb:VkRecorder` or `FMOD` QoS below `interactive`:** increased host-copy waits and loosened audio gaps on A20 Pro.
- **Coalescing Metal submits by raising `BB_HONEST_IDLE_US` to 2000–4000 µs:** cut submits by 27% with flat CPU while reducing GPU idle headroom (60.6% → 43.2%).

## Done

- **AVX/no-op/non-temporal lowering and direct imports:** lowered `MASKMOVDQU`/`VMASKMOVDQU`, `VZEROUPPER`/`VZEROALL`, `MOVNT*`/`VMOVNT*`, and `CVT*2PD`; added direct imports for wide-string/math helpers and `sceGnmSetHsShader`/`sceGnmSetLsShader`; fixed LIFO bug in `jump_table()` (+56 tables, 3,919 → 3,975).
- **PLT-to-recompiled dispatch:** `call_import()` dispatches `libc.prx`/`libSceFios2.prx` PLT targets directly into recompiled functions; translator entries dropped 58%–60% at boot and 40%–50% in combat.
- **Host synchronization and native helpers:** O(1) generational semaphore table with direct `game_lock` calls, zero-malloc mutex attribute templates, fast monotonic clock, branch-clean `sigprocmask`, and NEON wide-string routines.
- **ATRAC9 decode acceleration:** Apple Accelerate `vDSP_fft_zip` (f32) and ARM64 NEON quantization/PCM paths (`253,972 → 468,458 frames/s`, 1.84× faster).
- **GPU/Metal frame pipeline:** deferred Vulkan recording with copy hoisting and async submit (714 → 77 render-pass breaks/s, `GpuCommandProcessor` active CPU halved 40.5% → 20.4%), condvar waits replacing scheduler yield spins (`swtch_pri` 6.70% → 0.00%), `BarrierTracker` O(1) tail fast path, and clean RW `PoolPieces` backing view (6.2–7.4 GiB → 3.2–4.5 GiB Metal RAM).
- **Audio core QoS:** promoting `FMOD` threads to `interactive` eliminated ring-buffer lag-4 repeats.
