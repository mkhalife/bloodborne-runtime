# Building, running and testing

[← Documentation](README.md)

## Requirements

- macOS on Apple Silicon (macOS 15 or newer), or Linux with Nix (`shell.nix`; Linux is built in
  CI but not played on).
- macOS: Xcode Command Line Tools and [Homebrew](https://brew.sh):

  ```bash
  brew install bash pkgconf glslang nasm cmake ninja spirv-tools clang-format
  ```

  FSR 4.1.1, offered only with the MoltenVK renderer (`BB_METAL_FRAME=0`; it runs in Metal
  there), also needs Xcode with its Metal Toolchain (`xcodebuild -downloadComponent
  MetalToolchain`), even when `xcode-select` points at the Command Line Tools. Without it, or
  without `spirv-tools` or `clang-format` (DXC needs it), the build skips FSR 4.1.1 with a
  warning, and the game reports it unavailable. The default Metal renderer does not use it.

- Your own dump of the game with update 1.09, prepared as in
  [Game files](https://github.com/bloodborne-native/bloodborne-mac/blob/main/docs/guide/game-files.md).

## Build and run

```bash
git clone --recursive https://github.com/bloodborne-native/bloodborne-runtime.git
cd bloodborne-runtime
bash build.sh                                  # the first run also builds deps/ (about an hour)
BB_GAME_DIR=/path/to/your/game bash run.sh
```

- `build.sh` is a wrapper around `CMakeLists.txt`: one preset per configuration in
  `CMakePresets.json` (`macos-arm64`, `macos-arm64-debug`, `macos-arm64-asan`, `macos-x86_64`,
  `linux`), Ninja underneath. It builds `out/bb-probe`, the GPU library, bbcpu (from the `bbcpu/`
  submodule) and `bb-gpu-capabilities`; `bash build.sh --test` builds the tests and runs them with
  `ctest`. Everything is built into `build/<preset>/` and then copied to `out/`, which is where
  `run.sh`, the launcher and the test scripts look (the game's own files live there too).
  `cmake --preset macos-arm64-asan` and then `--build`/`ctest --preset` is the same build with the
  address and undefined sanitizers, `BB_SANITIZE` passes them by hand.
- `deps/` (MoltenVK, SDL3, FFmpeg, the online module's libraries, ...; for FSR 4.1.1 also DXC,
  the spirv-cross command and the fsr4-native-macos tree, without AMD's initializers) is built by
  `scripts/macos/build-deps.sh`, which runs `deps/CMakeLists.txt`. `deps/packages.cmake` has every
  version and the SHA256 of its archive; a package whose stamp is there is not touched, and
  bumping one rebuilds it alone. `cmake --build build/deps-arm64 --target deps-clean` installs
  everything again (the downloaded archives are kept). The packages are installed with `@rpath`
  ids and pkg-config files that find their prefix, so moving the checkout costs no rebuild.
  `deps/macos-<arch>` keeps each package's sources and build tree in `.build/` as well (a few GB):
  deleting that one directory is what makes everything install again, and nothing outside it
  decides what is installed.
- `run.sh` only runs the game and `build.sh` builds it: after pulling a checkout, one
  `bash build.sh` before `bash run.sh`. The test runners do it themselves (`tools/mac_bench.sh`,
  and through it `tools/test_run.sh` and the opening video test).
- A `deps/` from an earlier version is not reused: each package is keyed by its version and by the
  steps that build it, so the first build after updating installs all of them again (about an hour,
  the download is the same as before).
- The port's changes to FSR-Vulkan (`gpu/patches/`) are applied to a copy under the build
  directory, not to the submodule: the checkout keeps matching the submodule's commit. On macOS
  it is `fsr-vulkan-macos/0001-use-vulkan-headers-without-loader-on-macos.patch`, which links
  that library to the Vulkan headers while the native Metal path loads no Vulkan library.
- From a checkout, saves and caches go to `user/` and settings to `bbport.ini`.
- The macOS app (launcher, DMG, releases) is
  [bloodborne-mac](https://github.com/bloodborne-native/bloodborne-mac), which builds this
  repository.

## Environment

`run.sh` reads its options from the environment; the launcher sets them from its settings.

| Variable | Effect |
|---|---|
| `BB_GAME_DIR` | The game folder |
| `BB_MRT_CONSTANTS=0` | Metal: the colour exports' channel order read per draw from the push data instead of set as function constants per pipeline (`docs/PERFORMANCE.md`) |
| `BB_HIDDEN_WINDOW=1` | The window is made hidden and never shown (test runs with `HEADLESS=1`) |
| `BB_OUTPUT_RES=WxH`, `BB_RENDER_RES=WxH` | Output size, and the game's render size (with `BB_RENDER_RES`, also set `BB_DMEM_MB`) |
| `BB_LOW_MEMORY=0/1` | The low-memory mode, over `bbport.ini`'s `low_memory` (the launcher's switch; off by default): the game's memory given to Metal in 16 MiB pieces as it is used (`BB_POOL_PIECE_MB`), about 3.6 GB counted in the clinic instead of 8.4, and the texture cache capped (`BB_GC_BUDGET_CAP_MB`) |
| `BB_POOL_PIECE_MB` | Metal: the size of the pieces the game's memory pool is imported in as the GPU first reaches them (a power of two up to 1024; default 0, the whole pool as one buffer; the low-memory mode sets 16) |
| `BB_GC_BUDGET_CAP_MB` | The texture collector's budget on integrated GPUs is the driver's (Metal: the working set), but never more than this (the low-memory mode sets 5120; the collector starts at 70% of it). `BB_GC_BUDGET_MB=N` instead forces a budget of N on any GPU |
| `BB_POOL_BUDGET_MB` | With pool pieces: the most of the pool kept imported; past it the least recently used regions the GPU is done with are freed (default 2048; 0: no budget) |
| `BB_POOL_REACH=1` | Logs how much of the game's memory pool the GPU has reached (2 MiB and 64 MiB pieces), at each new 64 MiB piece |
| `BB_FLEX_SPAN_MB` | The span flexible memory is placed in, 448–1,024 MiB (default 1,024) |
| `BB_UPSCALER=off\|fsr3\|fsr4\|fsr411\|taa\|dlss\|metalfx`, `BB_UPSCALE_PRESET` | Upscaler (off by default; an unknown value is off) and preset. The Metal renderer turns `fsr3`, `fsr4`, `fsr411` and `dlss` into `metalfx`; an FSR 4 the GPU cannot run falls back to `fsr3`, an unavailable DLSS to FSR 3.1 or MetalFX |
| `BB_FSR411_DIR` | AMD's FSR 4.1.1 files: the Vulkan path's set, or on macOS (MoltenVK) `initializers.bin` and `initializers-ultraperformance.bin` (`tools/fsr4_metal_initializers.sh <the player's amd_fidelityfx_upscaler_dx12.dll>`) |
| `BB_FSR4_METAL_SYNC=1`, `BB_FSR4_METAL_DIR` | FSR 4.1.1 on macOS with CPU waits instead of shared events; its built files (default `out/fsr4_metal`) |
| `BB_FPS=uncap\|90\|60\|30`, `BB_FPS_LIMIT` | Frame-rate mode and limit |
| `BB_METAL_FRAME=1`, `=0` | The Metal renderer (default on Apple Silicon) or the MoltenVK fallback; Rosetta and `BB_VK_DRIVER` always take MoltenVK/Vulkan |
| `BB_METAL_ARCHIVE=0` | No Metal binary archive: pipelines compiled when first used and not kept between runs (the iOS launcher app sets `BB_METAL_ARCHIVE=1` and ships with the extended-virtual-addressing entitlement) |
| `BB_SHADER_COMPILE=seen/all/1/0` (`BB_SHADER_COMPILE_EXIT=1` to stop before play) | Compiles shaders from the game's files before play. `seen` translates only graphics, tessellation, and compute programs with recorded binding specs (up to 16 buffers and 16 images) from `pipelines-seen.bin` (no speculative compute format sweep), warms them into `pipelines.binaryarchive` (deduplicating descriptors, keeping them across same-session play writes, and persisting the full replacement floor with a `warm` tag in `.count`), protects the warm archive from play writes on skipped-warm-up sessions, and writes `pipelines-ahead-seen.complete` when graphics succeed (when any graphics are noted: at least one built and failed/missing-shader/missing-form entries do not exceed `max(2, 5%)`), compute succeeds (when any compute programs are noted: missing/failed programs do not exceed `max(2, 5%)`), at least one pipeline built overall, and either the archive is saved and reloaded with no add failures, every warmed pipeline already hit the loaded archive, or `BB_METAL_ARCHIVE=0` is explicitly set (left unwritten under `MTL_SHADER_VALIDATION=1`). It re-runs when `pipelines-seen.bin` grows, the shader version or OS/hardware changes, the archive flag toggles, or the archive is missing or below the recorded descriptor count. `all` (and `1`) scans and plans every shader and state (iOS limits planning to `pipelines-seen.bin`), resumes a stopped run, skips once finished (`pipelines-ahead.complete`), and returns when four new states are seen. Warm module wrappers not referenced by live handles or cached PSOs are released afterward unless `DrainPrefetch()` times out; `SharedLibrary`'s static `MTLLibrary` map stays resident (`docs/NATIVE_RENDERER.md`). |
| `BB_PIPELINE_NOTE=1` | Records newly created graphics pipeline keys and compute programs into `cache/pipelines-seen.bin` without running ahead-of-time compilation (also active whenever `BB_SHADER_COMPILE` is enabled). |
| `BB_PIPELINE_SEED=<file>` | Merges a hardware-independent `pipelines-seen.bin` seed file into `cache/pipelines-seen.bin` before `BB_SHADER_COMPILE` checks completion or runs (does nothing when `BB_SHADER_COMPILE` is off). |
| `BB_PIPELINE_PLAN_CHECK=<file>` (with `BB_SHADER_COMPILE=1`) | Prints how many graphics pipelines noted in `<file>` the rules alone plan, then exits. |
| `BB_SPIRV_LOG=1` (Metal) | One line per new shader module (`SPIR-V module: <stage> <hash>`), hashed as the compile step records them in `cache/shaders-ahead.txt`, with who made it (`SPIR-V module name:`) and, for a translation, its program (`SPIR-V program: play\|cache\|step <program> <hash>`): the modules a session makes that the step did not, and why. |
| `BB_KEY_TRACE=1` | One line per key press SDL delivers (`Keyboard: <key> down`) and per change of the window's focus: whether keys reach the game. A background-only app (`SDL_MAC_BACKGROUND_APP=1`, a test with `BB_BENCH_BACKGROUND=1`) gains focus but never the keyboard. |
| `BB_SHADER_PREFETCH=0`, `BB_SHADER_AHEAD=1` | New shaders' Metal libraries compiled at first use instead of on the shader threads; shaders translated ahead of the GPU thread for the draw-preparation workers, opt-in (first-play stalls 12 s to 7 s; [Native renderer](NATIVE_RENDERER.md#shaders-ahead-of-time)) |
| `BB_METAL_NATIVE_BOOT=1`, `=0` | Set by `run.sh` (and the launcher) with `BB_METAL_FRAME`: with `1` the window and device start without the Vulkan loader or MoltenVK |
| `BB_LAZY_TEXTURE_USAGE=0` | Every texture made with the ShaderWrite and PixelFormatView usages, as before lossless texture compression (default on: they are added once, with a copy, when a view needs one; MojahedAbushawish's lazy usages from bloodborne_mac_port) |
| `BB_TEX_LAYER=0/observe/1/native`, `BB_TEX_LAYER_STATS=1` | Engine `CG::DeviceTexture` lifetime and immutability tracking (default `1` on macOS/desktop, `native` in `bloodborne-ios/app/app_main.c`: skips page write watchers for verified read-only textures and promptly frees textures once their `DeviceTexture` is destroyed; `native` uploads verified immutable 2D textures directly to `MTLStorageModePrivate` via a pure-virtual sentinel VA arena so they no longer occupy guest RAM; `0`/`off` disables; `observe` keeps watchers active and logs match % and post-upload writes). `BB_TEX_LAYER_STATS=1` prints the 5 s summary report even without `BB_FRAME_STATS` |
| `BB_GFX_BACKEND=metal`, `=vulkan` | The render adapter backend, set by `run.sh` with the renderer |
| `BB_METAL_CAPS=compare`, `=moltenvk` | `compare` logs every difference between the Metal backend's answers to the renderer's start-up capability queries and MoltenVK's (`Metal caps:` lines); `moltenvk` uses MoltenVK's answers |
| `BB_VULKAN_LOADER` | Path to the optional Vulkan loader on the MoltenVK path; `run.sh` sets it from `deps/` or the app bundle |
| `BB_RECOMP_LIB=PATH` | Load the recompiled library |
| `BB_ONLINE=1`, `BB_NET_BACKEND=thd` | Online play through the online module (Seamless Hunt; `thd`: The Hunter's Dream, with the launcher's sign-in). Refused for an edited save set ([Architecture](ARCHITECTURE.md#the-ps4-runtime)). The title screen then shows its PLAY ONLINE / PLAY OFFLINE choice, skipped (offline) otherwise |
| `BB_SKIP_NETWORK_CHOICE=0`, `=1` | Show or skip the title screen's PLAY ONLINE / PLAY OFFLINE choice either way (default: shown with `BB_ONLINE=1`, skipped without) |
| `BB_LANGUAGE`, `BB_UI_LANGUAGE` | The game's language (PS4 code), the menu's (`en`, `pt-BR`, ...) |
| `BB_MODS_DIR`, `BB_MODS_ENABLED=0` | Mods folder, or no mods |
| `BB_PATCHES_DIR` | Third-party patches folder |
| `BB_PATCHES_XML` | The game's patch list the runtime builds its patches from at start (default `patches/Bloodborne.xml`) |
| `BB_PROBE_PROGRAM` | The program `run.sh` asks for the scaled render and output sizes (`bb-probe --print-scaled SETTINGS`) when `BB_PROBE` wraps it in another command; default `out/bb-probe` |
| `BB_FRAME_STATS=1` | Frame statistics in the log |
| `BB_WAIT_STATS=1` | With the frame statistics, where the game's threads wait (mutexes, condition variables, semaphores, sleeps, event queues, the previous frame) by call site; off by default (it costs the waiting threads 3–10%); also on with `BB_WAIT_LOG=FILE` |
| `BB_LONG_FRAMES=MS` | With the frame statistics, a record of every frame longer than MS ms (`1`: 80): each thread's CPU time (unnamed dispatch workers listed by thread ID), its waits by kind with the call sites of its longest one, and the rest (runnable but not running, or a wait the runtime does not see); the process's faults and involuntary switches, the system's memory compressions and swaps, and residency set commits. Also logs Metal completion handlers that take 2 ms or more and completions that run 10 ms or more after the GPU finished. Off by default |
| `BB_THREAD_QOS=0` | The GPU command processor, the recorders, and the Metal event listener queue at the default QoS class, as before (default: user-interactive, so Apple platforms keep them on the performance cores) |
| `BB_SELECTIVE_QOS=0/1` | On Apple platforms, classify guest threads by role (`GXRender` always interactive, `FMOD` interactive, `GXWorker`/`HavokWorker`/`SpCloth`/`CSCloth`/`CSChrThread`/`FD4JobWorker`/`EzWorkPool`/`CSChrBackInitialize`/`FrpgSaveLoadMan`/`Core.Res.` default, other threads such as `Core.Logging`, `NexusRevolution`, `CSTrophy`, `DLUserPreference`, `SLSession`, `MOMainThread`, and `FaceGenMan` utility); default 1 on iOS, 0 on macOS. When 0, thread creation attributes use `BB_THREAD_QOS` while `bb_guest_thread_qos_self` sets `QOS_CLASS_USER_INTERACTIVE` |
| `BB_FRAME_WORKER_QOS` | Override the QoS class (`interactive`, `initiated`, `default`, `utility`, or `background`) for frame-critical workers (`GXWorker`, `SpCloth`, `CSCloth`, `CSChrThread`) and as the fallback for `HavokWorker` when `BB_SELECTIVE_QOS=1`. Falls back to `BB_WORKER_QOS` (`default`) when unset |
| `BB_FMOD_QOS`, `BB_HAVOK_QOS`, `BB_WORKER_QOS`, `BB_BG_QOS` | Override the QoS class (`interactive`, `initiated`, `default`, `utility`, or `background`) per thread role when `BB_SELECTIVE_QOS=1`. When unset, `BB_HAVOK_QOS` falls back to `BB_FRAME_WORKER_QOS` then `BB_WORKER_QOS` |
| `BB_RT_THREADS=0/1` | Opt-in adaptive Mach `THREAD_TIME_CONSTRAINT_POLICY` on `bb:GameMain` and `bb:VkRecorder` (default `0`). Samples per-frame CPU time (`max(1.25×p90, 1.10×peak)`, clamped to `[1 ms, 0.75×period]`, anchored to target `effective_period_ns`) with a utility watchdog (`bb:RtWatchdog`) that restores `THREAD_STANDARD_POLICY` after a stall past `max(8×period, 250 ms)`. Active only when `FrameStep` is hooked |
| `BB_THERMAL_STEP_DOWN=0/1` | Opt-in thermal-adaptive frame-rate step-down (default `0`). Polls `NSProcessInfo` thermal state once per second in `FrameStep()`; steps down to `30 FPS` when `thermalState >= 2` (`serious`/`critical`), restores the user target without the `30 s` wait on an unknown thermal state (`< 0`), and restores after `30 s` continuously at `0`/`1` (`nominal`/`fair`, restarting the calm window after pauses `> 5 s`). Active only when `FrameStep` is hooked |
| `BB_COALESCE_SUBMITS=0/1`, `BB_HONEST_IDLE_US=US`, `BB_HONEST_IDLE_MIN_US=US`, `BB_HONEST_FLUSH_US=US` | Coalesce `OnSubmit`, `NoteFramesRetired`, and `IdleSignal` onto one end-of-submit `Flush`/`SubmitForSignals` in Liverpool (deferring `SignalDecodedFrames` when the decode queue is empty), skip end-of-submission flushes when `submit_done` or a ready `frame_end` is already pending, skip `RequestSignalFlush()` (used under `DrawPipe::OnStageB()`) when `gpu_busy && backlog >= BB_HONEST_IDLE_BACKLOG` (default 64 KiB), and skip the empty `present_scheduler.Flush` in `PresentMetal` when no dump trigger is due (default `1`). Set `0` to restore separate flushes (including `RequestSignalFlush()`) and force the empty `PresentMetal` flush for A/B testing. `BB_HONEST_IDLE_US` sets the idle wait before `RequestSignalFlush()` (default `200` µs); `BB_HONEST_FLUSH_US` sets the minimum interval between busy flushes in `SubmitForSignalsNow()` (default `6000` µs on iOS, `2000` µs elsewhere); `BB_HONEST_IDLE_MIN_US` sets the minimum interval between idle flushes in `SubmitForSignalsNow()` (default `6000` µs on iOS, `0` elsewhere; `serious`-thermal iPhone Living Failures A/B vs `1500`/`2000` µs: `4.20` vs `8.56` submits/frame, `257.8%` vs `312.0%` CPU, `+1.35 FPS`, `8.95 ms` max audio gap; Apple M6 alternating Living Failures A/B at `40.00` FPS: `3.02` vs `5.13` submits/frame, `2.47` vs `3.68` µs/draw, `109.5%` vs `142.6%` CPU, `86.4%` vs `78.8%` GPU idle) |
| `BB_RECORDER_QOS` | Override the QoS class for `bb:VkRecorder` and `bb:VkRecorderN` threads (`interactive`, `initiated`, `default`, or `utility`; default `interactive`). Ignored when `BB_THREAD_QOS=0` |
| `BB_RECORDER_SPIN_US` | Microseconds the active `bb:VkRecorder` thread spins before sleeping (`0..1000`, `0` disables spinning; default `200` on `>=12` hardware threads, `20` below) |
| `BB_BIND_SPIN_US` | Microseconds `bb:TexBind` spins waiting for texture binding work before sleeping (`0..1000`, `0` disables spinning; default `100`) |
| `BB_PIPE_SPIN_US` | Microseconds `bb:DrawRec` spins waiting for draw packets before sleeping (`0..1000`, `0` sleeps at the first check; default `20`) |
| `BB_PACER_SLEEP=0/1`, `BB_PACER_SPIN_US` | Replace the frame pacer's wait paths (`0x2034ad7..0x2034c55`) with a two-stage `mach_wait_until` wait on Apple platforms (`CLOCK_MONOTONIC` `nanosleep` elsewhere) in both native 30 FPS and frame-hooked modes (default `1`; `0` keeps the game's original wait). `BB_PACER_SPIN_US` sets the final spin window in microseconds (`0..5000`; default `2000` on iOS, `500` on macOS/Linux; `0` sleeps to the deadline; only a remainder of 50 µs or less is spun) |
| `BB_JOB_WAIT_BACKOFF=0/1`, `BB_JOB_WAIT_SPIN`, `BB_JOB_WAIT_US` | Native `FD4::JobSystem::runAndWait` with staged backoff in both wait loops (default `1` in runtime, `0` in `bloodborne-ios/app/app_main.c`; `0` leaves the function to the game's code). Escalates from `BB_JOB_WAIT_SPIN` yield hints (default `64`, `0..10000`) to 4 `sched_yield` calls to `BB_JOB_WAIT_US` microsecond sleeps (default `50`, `0..1000`; `0` stays in `sched_yield` after the yield-hint spins) |
| `BB_NATIVE_MEMCPY_BLOCKS=0/1` | Replace 3 FNV-1a-verified memcpy helpers (`0x261a1b0` entry plus aligned block helpers `0x261af30`, `0x261b0a0`) with host `memmove` plus `runtime_memory_prepare_cpu_write` / `runtime_memory_note_cpu_write` to avoid write-trap faults during streaming (default `1`; `0` leaves them to the game's code) |
| `BB_NATIVE_PREFETCH_NOP=0/1` | Replace `Gnm::DrawCommandBuffer::prefetchIntoL2` (`0x1073f50`, hash-checked) with a native no-op because the runtime already discards its `DMA_DATA` prefetch packet (default `1`; `0` leaves it to the game's code) |
| `BB_RENDER_BOUNDARY=0/observe/mesh/flat/flat-check/bypass/direct/direct-check`, `BB_RENDER_BOUNDARY_COMPUTE=0/1`, `BB_DIRECT_RTDT=0/1` | Engine draw-state render boundary (`flat`/`bypass` skip SRT walks; `bypass` also skips `commitGraphics` VS/PS resource PM4 loops; `direct-check` verifies direct draw records against decoded PM4 registers; `direct` skips guest PM4 encoding and GPU-thread PM4 decoding for matched graphics draws, falling back cleanly to `bypass`/`flat` if any verified FDE hash or `commitVertexBuffers` hook fails; default `0` in runtime, `direct` in `bloodborne-ios/app/app_main.c`). `BB_RENDER_BOUNDARY_COMPUTE=1` re-enables the 3 compute hooks skipped by default under `flat`/`bypass`/`direct` (default `0`). `BB_DIRECT_RTDT=0/1` controls `DirectRtDtCache` (default `1` in `direct`/`direct-check`; caches render/depth target snapshots across mid-command-buffer switches when no fast-clear eliminate, HTILE decompress, or pending OM clear/override is active) |
| `BB_NATIVE_GNM_DRAW=0/1` | Replace `Gnm::DrawCommandBuffer::{drawIndexAuto, drawIndex, drawIndexOffset}` (`0x10741b0`, `0x1074360`, `0x1074420`, hash-checked) with native PM4 emitters that skip the PA NOP and invoke the render-boundary hook directly (default `0`, or auto-on under `BB_RENDER_BOUNDARY=bypass`/`direct` unless `0`) |
| `BB_NATIVE_SURFACE_OPS=0/1`, `BB_NATIVE_SURFACE_OPS_FILL=0/1` | Replace all 4 `CG::SurfaceOps` DMA helpers (`copyBuffer` `0x26b2670`, `copyBuffers` `0x26b2810`, `copyBufferByCompute` `0x26b2d30`, `fillBuffer` `0x26b5380`, FNV-1a verified) with predicated, overlap-safe `PM4 IT_DMA_DATA` copies/fills instead of compute dispatches (default `0` in runtime, `1` in `bloodborne-ios/app/app_main.c`). `BB_NATIVE_SURFACE_OPS_FILL=0/1` independently disables or enables `fillBuffer` for A/B testing |
| `BB_NATIVE_FMOD=0/1` | Replace 12 FMOD mixer/DSP kernels (`0xe106d0` `SFXReverb` with helper `0xe11460`, `0xd82910` `MixMatrix`, `0xd84120` `MixRamp`, `0xd921e0` 2-pole `Lowpass`, `0xd88290` `Echo`, and 7 `0xdc54a0`–`0xdc5af0` gain-accumulate helpers; FNV-1a verified) with bitwise-exact native ARM64/NEON implementations (`FP_CONTRACT OFF`, `0` FMA; default `0` in runtime, `1` in `bloodborne-ios/app/app_main.c`) |
| `BB_NATIVE_HAVOK=0/1` | Replace 12 Havok Cloth/animation/math kernels (`0x43d4d0` `hk::QsTransform::toMatrix`, `0x6db9e0` `hk::Quaternion::unpack40`, `0x7384f0` `"TtSolve Bend Stiffness"`, `0x7422b0` `"TtSolve Links"`, `0x7464d0` `"TtSolve Bend Links"`, `0x76b150` `"TtMesh Mesh Deform"`, `0x76f040` `"TtUpdate Sim Normals"`, `0x254d030` `hkaSplineCompressedAnimation::sampleVector`, `0x254f070` `sampleRotation`, `0x2575d60` / `0x2575ff0` / `0x2576270` `"TtBuild Triangle Transforms"` modes 0/2/1, FNV-1a verified) with bitwise-exact ARM64/NEON implementations (`bbcpu_set_native` + `bbcpu_set_native_rc`, `FP_CONTRACT OFF`; default `0` in runtime, `1` in `bloodborne-ios/app/app_main.c`) |
| `BB_NATIVE_SKEL=0/1` | Replace `FD4::Skeleton::{getBoneMatrices, getWorldBoneMatrices}` (`0x1d34880`, `0x1d3ae20`, FNV-1a verified) with bitwise-exact ARM64/NEON implementations (`bbcpu_set_native` + `bbcpu_set_native_rc`, direct `get_bone_matrices_core` fast path; default `0` in runtime, `1` in `bloodborne-ios/app/app_main.c`) |
| `BB_NATIVE_ZLIB=0/1` | Replace 2 pure-leaf zlib kernels (`0x261e1d0` `adler32` NEON loop, `0x26219d0` `inflate_fast`, FNV-1a verified, `FP_CONTRACT OFF`) with native implementations (default `1`; `0` leaves them to the game's code) |
| `BB_NATIVE_ENGINE=0/1` | Replace 3 FNV-1a-verified engine kernels (`0x26adb90` `CG::ResourceBinder::uploadConstants`, `0xbb2dc0` / `0xbdbe90` Yebis `GPUPostEffect` depth conversion pair; `bbcpu_set_native` + `bbcpu_set_native_rc`, `FP_CONTRACT OFF`; default `1`; `0` leaves them to the game's code) |
| `BB_MUTEX_FAST_NORMAL=1` | Use `PTHREAD_MUTEX_NORMAL` instead of `PTHREAD_MUTEX_ERRORCHECK` for non-recursive guest mutexes (default 0) |
| `BB_MUTEX_STATS=1` | Track guest mutex create, lock, and unlock counters (default 0) |
| `BB_SEMA_STATS=1` | Track guest semaphore acquired, signaled, timed-out, and contended counters (default 0; report prints 0 when off) |
| `BB_TRACE_SEMA` | When set to any value (including `0`), log blocking guest semaphore waits (off by default) |
| `BB_METAL_RENDER_WRITES=1` | Metal: declare guest-memory address buffers as writable in render passes as well as compute passes, and disable fenced ordering (default 0) |
| `BB_HOIST_TESS=0/1`, `BB_HOIST_TESS_ALL=1` | Metal: defer tessellation-bearing render passes so VS+TCS compute kernels run before opening the render encoder instead of splitting the pass (default `1` in runtime, `0` in `bloodborne-ios/app/app_main.c`; `0` disables hoisting). `BB_HOIST_TESS_ALL=1` defers every render pass instead of only learned tessellation pass shapes |
| `BB_TESS_INSTANCES=0/1` | Metal: encode instanced tessellated draws (`instance_count > 1`) in batched compute/scratch passes (default 1; `0` skips instanced tessellated draws) |
| `BB_TESS_DIAG=1` | Metal: log periodic `[TessDiag]`, `[PassDiag]`, and `[TessHoist]` tessellation/hoisting counters every 5 s (off by default) |
| `BB_RENDER_BOUNDARY_STATS=0/1` | In `BB_RENDER_BOUNDARY=flat`, `flat-check`, `bypass`, `direct`, or `direct-check`, force the 5 s render-boundary summary report on (`1`) or off (`0`, overriding `BB_FRAME_STATS`) |
| `BB_DIRECT_SEGMENT=0/1` | With async submit and threaded recording enabled, give host-direct command recording (such as upscaler passes) its own segment from the calling thread's command pool instead of waiting on recording threads (default 1) |
| `BB_SMALL_COPIES_ON_RECORDER=1` | Route small deferred guest buffer copies onto `bb:VkRecorder` instead of batching them on the copy threads via `BbCopy::QueueCopy` (default 0; stage B uses `RecordHostCopy` regardless of this switch, unless toggle bit `524288` is set) |
| `BB_DEFERRED_STREAM_COPIES=1` | Defer small read-only `stream_buffer` copies through `SmallGuestCopy` instead of copying inline on the calling thread (GPU command thread or `bb:DrawRec`; default 0; no effect while toggle bit `16384` is set) |
| `BB_PROMOTION_PACING=0/1`, `BB_PRESENT_MIN_MS=MS` | iOS: pace presentation with `presentDrawable:afterMinimumDuration:` when target FPS is 60 or less (default 1; duration is half a frame capped at 15.0 ms, off when no FPS limit is set). `BB_PRESENT_MIN_MS` overrides the duration in milliseconds (0 disables, clamped to 100.0 ms, values above 15.0 ms warn about `nextDrawable` stalls, invalid values ignored; `BB_PROMOTION_PACING=0` takes precedence) |
| `BB_DISPLAY_HZ=auto\|0\|30\|40\|60` | iOS launcher app: `CADisplayLink` `preferredFrameRateRange` ProMotion hint (`auto` follows the effective FPS target, `30` requests `{30, 60, 30}`, `40` requests `{40, 120, 40}`, `60` requests `{60, 120, 60}`, `0` disables) |
| `BB_SKIP_GAME_CHECK=1` | Skip the game folder check |

Switches for single features are listed where the feature is described in
[Architecture](ARCHITECTURE.md).

## Tests

- `bash build.sh --test`: the native tests through `ctest` (settings, the AV player's clock and
  queue, stable slot storage, texture upload hashing, the runtime's services, ...). They need no
  game and no GPU. `ctest --preset macos-arm64` runs them again without rebuilding, `-R` picks one,
  and `ctest --preset macos-arm64 -N` lists them with the two that are disabled on macOS and why
  (guest TLS executes x86-64 code, the loader test builds 4 KiB pages; under `BB_SANITIZE` three
  more cannot run, because they map the guest's address space). Five GPU tests stopped compiling
  when the code moved under them and are not registered (`gpu/CMakeLists.txt` names them).
  Linux CI is started by hand for now; it compiles the Linux build but does not check its rendering.
- `cd tests && python3 -m unittest discover -p 'test_*.py'`: the script tests. On macOS the
  Linux-only cases fail (`test_packaged_vulkan`, the Intel tonemap check), and
  `test_probe.LoaderTests` fails (its images use 4 KiB segments; Macs have 16 KiB pages): known,
  not regressions.

## Running the game for tests

Tests use English (`BB_LANGUAGE=1 BB_UI_LANGUAGE=en`; the test scripts set it). Run one game at
a time (`pgrep -x bb-probe` first). Test windows open on the screen.

- `tools/test_run.sh NAME [VAR=VALUE...]`: a background run with a **copy** of the player's save
  (the real one is never written). It boots, loads the save, waits for the level (two frame-stat
  windows above `LEVEL_DRAWS=200` draws a frame), holds there (`HOLD=45` seconds) and prints the frame summary and any fault. `SAVE_FROM=DIR` starts from a launcher
  backup instead; `KEEP_SAVE=1` keeps the previous test's progress. The test copy of the
  settings is `out/test-user/bbport.ini` (keep `show_fps=1` and `fps_size=big` there).
  `TEST_TITLE="..."` (default: NAME) and `TEST_DETAIL="..."` put a banner at the top of the
  game's window saying what the run tests (`BB_TEST_TITLE`, `BB_TEST_DETAIL`: the overlay's
  test banner), for whoever sees it; it is in `grab.sh --screen` pictures, not in game frames.
  Each line is centered; under them a clock counts the run's time (light), then the time left
  once the hold starts (amber, red in the last 10 seconds; `BB_TEST_CLOCK`: a file where the runner writes when it will close the game, in seconds since
  1970). Each frame-stats window also logs `Process:`: the game's CPU time (100% = one core), the
  hottest die sensor and the system's thermal state.
- `tools/test_opening_video.sh NAME`: a new save in a fresh folder, through the opening video to
  character creation. Reports whether playback completed. `VIDEO_GRAB=1` (in the environment,
  not as an argument) saves the character creator's frame. Part of release testing.
- `tools/grab.sh [--screen] NAME`: saves the game's own frame as a PNG (`--screen` includes the
  in-game menu and the counter). Pictures come from the game, never from the screen.
- Test games are normal apps: the window comes to the front and takes the keyboard, so a test can
  be played by hand. `BB_BENCH_BACKGROUND=1` makes one a background-only app instead: it takes no
  focus from the desktop, and never gets the keyboard (macOS does not make it the active app).
- `HEADLESS=1`: no window on screen and no sound (`BB_HIDDEN_WINDOW=1`, `BB_AUDIO=none`, a
  background-only app); the game renders as usual and `tools/grab.sh` still saves its frames.
  macOS slows a hidden window down (the clinic reads about 39.5 FPS against about 48 shown), so
  compare frame rates only between runs that are both headless or both shown.
- Scripted menu keys: `BB_MENU_KEYS_FILE=$PWD/out/menu.keys` with tokens like
  `r1 r1 down enter`; `touch out/menu.trigger` opens or closes the menu.
- `tools/mac_bench.sh`: what `test_run.sh` runs underneath (`SAMPLE=1` takes a CPU sample,
  `TRACE=1` a Metal System Trace).

## Measuring

The game is GPU-bound on Apple Silicon, so CPU-side changes are measured in CPU time. Compare
alternating runs at the same place with the same save and settings: FPS, frame-time p90, game
CPU (100% is one core) and the GPU thread's time per draw (`GPU thread us/draw` in the log).

A healthy run on the maintainer's M3 Pro (18 GB), with the defaults (the Metal renderer, native
1080p, no upscaler), reads 48.0–49.2 FPS standing in Iosefka's Clinic (about 1,660 draws a frame), with lossless
texture compression (`BB_LAZY_TEXTURE_USAGE`, adapted from [MojahedAbushawish](https://github.com/MojahedAbushawish)'s work for [bloodborne_mac_port](https://github.com/Wooloomooloo2/bloodborne_mac_port)).

Runs back to back are not equal: the second of a pair reads more GPU-thread time per draw as the
Mac warms up. Run the base first; when the new build reads worse, run one reversed pair (new
first) before calling it a cost.

Metal System Traces: `TRACE=1`, read with `tools/mst_summary.py`, `tools/mst_passes.py TRACE
--complete-frames` and `tools/mst_shaders.py`. With the Metal renderer `--complete-frames` counts
too few frames: 269 in a 7.1 s trace in which the game drew about 470. Read per-frame figures
from the game's frame rate, or use shares of the span. `BB_PASS_LABELS=1` names each render
pass by its targets and shaders, on both renderers; with `BB_DRAW_LABELS=1` too, each draw is a
pass of its own, so `tools/mst_shaders.py` gives GPU time per shader pair (the frame rate falls
to about a third, so read shares, not times). A labeled trace takes about 4 minutes to save;
`HOLD=5` shortens the rest of the run. `xctrace` needs
`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`; recordings take over a minute to
finalize after their time limit.

What has been measured so far: [Performance](PERFORMANCE.md).

## Diagnostics

Off by default; their output stays in the ignored `out/` (it holds game addresses).

- Metal API validation (object lifetimes, invalid views): `MTL_DEBUG_LAYER=1
  MTL_DEBUG_LAYER_ERROR_MODE=nslog`, then search the log for "being destroyed while still
  required". The window's BGRA8 sRGB drawable warning is noise; two older reports are known
  ([Stability](STABILITY.md#open)).
- `BB_SHADER_LOG=1` (`vk_pipeline_cache.cpp`): one line per new shader variant (`Shader variant:`),
  with its conversion time; for a program's first variant what it is specialized for, for a
  later one which parts differ from the first. With an emptied test cache it shows what a first
  play converts ([Native renderer](NATIVE_RENDERER.md#shaders-ahead-of-time)).
- `BB_DRAW_CENSUS=1` (`gpu/shim/bbport_draw_census.cpp`): counts the engine's draws at its render
  boundary (the functions named in bloodborne-recomp's `annotations/functions.tsv`) and every draw
  that reaches libGnm. Every 5 seconds it prints both counts and, for the draws that reach libGnm
  without passing the boundary, their most frequent return addresses; also the most frequent
  callers of the boundary's methods, the material classes the mesh draw uses, the materials'
  parameter objects, and how often the engine's and the middleware's locks are taken. It informs
  the renderer's step the render boundary ([Native renderer](NATIVE_RENDERER.md)).
- `BB_RENDER_BOUNDARY=observe` (`gpu/shim/bbport_render_boundary.cpp`; not with
  `BB_DRAW_CENSUS=1`): tags each draw made through the engine's draw methods with a NOP naming a
  record of its draw state, and the packet reader compares the record with the registers it
  decoded, and the record's resources with what the draw-preparation workers found the shaders
  read. Every 5 seconds: the methods' calls, the tagged draws, the draw packets with and without a
  record, per field how many agree, and per kind of resource how many were found; the first three
  differences of each field are printed. It costs frame rate. Nothing is
  drawn differently ([Native renderer](NATIVE_RENDERER.md#the-engines-render-boundary)).
- `BB_METAL_CAPS=compare`: the Metal backend's capability answers against MoltenVK's (above).
- `BB_DEBUG_MOTION=1`: blends the camera-motion vectors over the frame.
- `BB_FRAME_STATS=1`: frame statistics in the log; `BB_CB_PROBE=1`: two threads using one
  command buffer at once.
- Crashes, translated code, threads and locks: [How to investigate](STABILITY.md#how-to-investigate).
