# Performance on macOS

[← Documentation](README.md)

What a frame costs, what helped, what did not, and where more could be gained. Measured on an
Apple M3 Pro (18-core GPU, 18 GB) with copied saves and alternating runs
([how](BUILDING.md#measuring)), 1080p output. Every figure names its renderer, upscaler and place.
The default is the **Metal renderer with the upscaler off**. The game is limited by the
GPU; CPU time matters for heat and battery, and on weaker CPUs.

## Where it stands

The default (Metal, upscaler off, native 1080p):

| Place | FPS |
|---|---|
| Iosefka's Clinic, standing (the test save; about 1,660 draws a frame) | 48.0–49.2 (36.3–36.7 without lossless texture compression, adapted from [MojahedAbushawish](https://github.com/MojahedAbushawish)'s work for [bloodborne_mac_port](https://github.com/Wooloomooloo2/bloodborne_mac_port)) |
| A new game, 3 h 26 min of play by the maintainer | median 42.2; 37.2 or more 90% of the time |
| Hunter's Dream | not measured |

For comparison:

| Place | Renderer, upscaler | FPS |
|---|---|---|
| Iosefka's Clinic | MoltenVK, none | 30.6 |
| Iosefka's Clinic | MoltenVK, FSR 3.1 Balanced | 27.6 |
| Iosefka's Clinic | Metal, MetalFX Balanced / Quality | 33.5 / 31.7 |
| Hunter's Dream | MoltenVK, FSR 3.1 Balanced | 58–68 |
| Hunter's Dream | Metal's first version (before the render adapter), FSR 3.1 Balanced | 62–66 |
| Central Yharnam | MoltenVK, FSR 3.1 Balanced | 44–49 |
| The clinic at the start | MoltenVK, none | about 31 |
| The clinic at the start | MoltenVK, FSR 3.1 Balanced (renders 1130×636) | about 44 |

The Metal renderer is about 25–30% faster than MoltenVK at native 1080p. FSR is not offered on Metal
(MetalFX only, [decision 5](RENDER_ADAPTER.md#decisions)); FSR 3.1 and FSR 4.1.1 run only with
the MoltenVK fallback.

**Why the upscaler is off by default.** On Metal at 1080p the frame is not bound by pixel work:
in Iosefka's Clinic MetalFX Balanced renders 44% of the pixels and runs at 33.5 FPS against native
39.0, and FSR 3.1 Balanced (when the Metal renderer still offered it) ran at 36.2. The
upscalers are for outputs above 1080p, where native resolution needs too much memory.

## CPU

- **The game's code** takes about 3–5 cores through the translator, and about 14% less with the
  recompiled library at the same frame rate: 344% of one core against 402% at the 1st Floor
  Sickroom lamp, 357% against 392% in Iosefka's Clinic. The recompiler's milestone the speed work (its speed)
  is done; its CPU work continues (bloodborne-recomp's RECOMPILATION.md, "Where the CPU time
  goes"). Six more C library calls on the host (`strncmp`, `strchr`, `strstr`, `exp2f`, `wcschr`,
  `wcscmp`) and recomp's jump tables across blocks: calls into the translator 69,600 a second to
  40,300, the library's CPU time 342% to 339% in Iosefka's Clinic. Then 99 more jump tables, the C
  library's character tables (`_Getpctype` and the two case tables, read from libc.prx's own
  `lea rax, [rip + table]; ret`), `fmodf`, `wcsrchr` and `atanf` on the host: 9,400 a second,
  nearly all the game's operator new and delete (its own heap); CPU time measured with the
  host-call path change that follows.
- **The renderer's GPU thread** records a draw in about 4.0–4.4 µs on Metal.
- **The renderer's threads on Metal** (Iosefka's Clinic, translated, 39 FPS; a 5-second
  macOS sample, `SAMPLE=1`, read with `tools/sample_split.py`): recording into Metal (`DrawRec`
  and the three `VkRecorder` threads) about 1.8 cores; preparing draws ahead (six `DrawPrep`
  workers and `DrawScan`) about 0.9 core; decoding the command buffers (`GpuCommandProcessor`)
  about 0.6 core. In the preparing workers the user-data walk (`RunSrtProgram`) is about a quarter
  of their time and selecting and specializing the pipeline about a fifth.
- On MoltenVK (Hunter's Dream, about 48 FPS): the game's code about 3.8 cores, the renderer
  about 1.2, MoltenVK and Metal about 0.6.

## Where a frame's time goes

- **The clinic, the Metal renderer, native 1080p** (one 7.1 s trace on 2026-11-04, a view with
  about 940 draws a frame, 69 FPS): in steady play the GPU was idle 6.9% of the time, about
  1.0 ms of a 14.45 ms frame, against 6–8 ms on MoltenVK. Gaps between encoders are a few
  microseconds; the GPU is busy almost the whole frame, so frame rate comes from less GPU work,
  not from fewer pass breaks. Of the encoders' GPU time, render passes took 78% (fragment work
  about twice the vertex work), compute 11%, copies 8% and presenting 3%. The first 2 s of a
  trace hold gaps of up to 270 ms that the game's frame log does not have (the recorder
  attaching); leave them out. The busier views (about 1,500 draws, about 48 FPS) have no Metal
  trace yet.

  By target pass (a trace with every draw in a pass of its own, about 800 draws a frame; shares
  of the draws' GPU time):

  | Pass | Share | Draws a frame |
  |---|---|---|
  | G-buffer (six 1080p targets) | 38% (fragment 56%, vertex 44%) | about 520 |
  | One 1080p RGBA16F target | 16% (almost all fragment) | about 105 |
  | Two 1080p R11G11B10 targets | 14% | about 345 |
  | 32×32 RG16F targets | 12% (vertex 70%) | about 230 |
  | 4096×4096 depth (shadows) | 5% | about 55 |
  | The rest | 15% | |

  The two most expensive shader pairs share one G-buffer pixel shader: together 20% of the
  draws' time.

The two MoltenVK traces on record:

- **The clinic, MoltenVK, native 1080p:** about 25 ms of GPU work and 6–8 ms of GPU idle a frame
  in about 630 Metal encoders.

  | GPU work | ms per frame |
  |---|---|
  | G-buffer pass (vertex about 2.6) | about 7.2 |
  | Lighting | about 4.1 |
  | Post-processing | about 5 |
  | Compute dispatches | about 2.7 |
  | Copies | about 2 |
  | Separate clear passes | about 1.2 |
  | Idle between Metal encoders | 6–8 |

- **Hunter's Dream, MoltenVK, about 48 FPS:** 14.9 ms of GPU work and 5.9 ms of idle (28% of the
  frame) in about 420 Metal encoders.

At 720p about 10 ms did not shrink with resolution: vertex work, shadow maps, small passes,
copies and idle. Every clear, tessellated draw and copy between draws ended a Metal render pass,
and on Apple's tile-based GPUs each new pass reloads its attachments.

## Long frames

At a 30 FPS limit the average holds at 30 while single frames take 60–250 ms. `BB_LONG_FRAMES`
(Building) records what every thread did in each of them. Two kinds, measured on the M3 Pro in
Iosefka's Clinic (Metal, native 1080p, recompiled, uncapped mode with a 30 FPS limit, standing
still, 140 s after the first 20 s in the level):

- **The GPU driver accepting a submission late** (most of them in steady play): Metal's
  submission queue (`com.Metal.CommandQueueDispatch`) spends 20–70 ms of CPU in the kernel call
  that submits command buffers (`IOGPUCommandQueueSubmitCommandBuffers`, 1,457 of its 1,889
  samples in a 25 s sample); the game's render thread waits that long for the previous frame and
  its main thread for the render thread. Our completion handlers are not slow and completions are
  not late, and the residency set is not committed in those frames. How often it happens follows
  the memory Metal keeps resident:

  | Low memory mode | Metal memory | Frames of 49 ms or more | p99 |
  |---|---|---|---|
  | Off (4 runs) | about 9 GB | 29–37 | 42–45 ms |
  | On (2 runs) | 3.4 GB | 3 and 5 | 35.4–35.9 ms |

  Without the residency set (`BB_RESIDENCY_SET=0`) one run had 9 such frames and the next fell to
  4.2 FPS, Metal making memory resident at every submission: not an option.
- **The game's main thread** running 60–210 ms of its own code, mostly in the first seconds after
  a load.

## What helped

| Change | Renderer, upscaler, place | Effect |
|---|---|---|
| Expand thread-local handle caches in `mtl_frame.mm` (combined): `ResolveBuffer` 1→16 slots, `SamplerOf` 16→64 slots, `TextureOfView` 64→512 slots | Metal, Apple M6 (12 threads), upscaler none, headless, `living_failures` (~1,050 draws/frame, `BB_FRAME_STATS=1`, `BB_DRAW_PIPE=0`, `BB_PREP_WORKERS=0`, `BB_RECORDER_SPIN_US=20`, `BB_MRT_CONSTANTS=1`, `BB_JOB_WAIT_BACKOFF=1`, alternating 2× pairs) | 30 FPS (pairs `197.0/197.0% → 196.0/195.5%`): CPU `197.00% → 195.75%` (`-1.25 pts`), `p90 35.27 → 35.03 ms`, GPU thread `3.48 → 3.46 µs/d`, idle `86.30% → 86.90%` (`+0.60 pts`), host-copy wait `3.15% → 2.75%`, `30.00 FPS` flat. Uncapped (pairs `397.5/395.5% → 393.5/392.5%`): CPU `396.50% → 393.00%` (`-3.50 pts`), `91.10 → 91.95 FPS`, `p90 12.71 → 12.38 ms`, GPU thread `3.48 → 3.47 µs/d`, idle `59.10% → 60.65%` (`+1.55 pts`), host-copy wait `8.55% → 6.75%` (`-1.80 pts`, `-21.1%` relative; `bb:VkRecorder` drains faster) |
| Pass `BbCopy::Item` to `CommandRecorder::RecordHostCopy`, which captures it by value in the recorded command instead of wrapping it in heap-allocated `Common::UniqueFunction<void>` (`commands.h`, `vk_command_recorder.{h,cpp}`, `buffer_cache.cpp`) | Metal, Apple M6 (12 threads), upscaler none, headless, `living_failures` (~1,050 draws/frame, `BB_FRAME_STATS=1`, `BB_DRAW_PIPE=0`, `BB_PREP_WORKERS=0`, `BB_RECORDER_SPIN_US=20`, `BB_MRT_CONSTANTS=1`, `BB_JOB_WAIT_BACKOFF=1`, alternating 2× pairs) | 30 FPS: GPU thread `3.62 → 3.45 µs/d` (`-4.7%`), idle `85.85% → 86.70%` (`+0.85 pts`), host-copy wait `3.10% → 2.85%`, CPU `198.25% → 198.75%` (no total-CPU gain established at 30 FPS), `p90 35.29 → 35.25 ms`, `30.00 FPS` flat. Uncapped: CPU `397.25% → 394.75%` (`-2.50 pts`), `91.13 → 91.58 FPS`, GPU thread `3.60 → 3.46 µs/d` (`-3.9%`), idle `56.90% → 59.15%` (`+2.25 pts`), host-copy wait `9.85% → 8.55%`, `p90 12.58 → 12.61 ms` |
| `DrawPipe::Run` spins with ARM64 `cntvct_el0`/`cntfrq_el0` instead of `std::chrono::steady_clock::now()` (`mach_continuous_time`), lowers default `BB_PIPE_SPIN_US` to `20` (was `200` on `>=12` threads, `50` below), and gates `DrawRecord`'s `BB_FRAME_STATS` `prim_stats` clock read to 1 in 256 draws (`vk_draw_pipe.h`, `vk_rasterizer.cpp`) | Metal, Apple M6 (12 threads), upscaler none, headless, `living_failures` (~1,050 draws/frame, `BB_FRAME_STATS=1`, `BB_PREP_WORKERS=0`, `BB_MRT_CONSTANTS=1`, `BB_DRAW_PIPE=1`, `BB_JOB_WAIT_BACKOFF=1`, alternating 2× pairs vs `200 µs` + `steady_clock`) | Uncapped: CPU `414.00% → 406.25%` (`-7.75 pts`, `-1.9%` relative), `p90 11.77 → 11.70 ms`, `91.55 → 91.40 FPS`, GPU `2.39 → 2.40 µs/d`, idle `74.6% → 74.4%`. 30 FPS: `201.25% → 201.00%` CPU, `p90 33.72 → 33.79 ms`, `30.00 FPS` flat (no 30 FPS gain established vs `200 µs` with `cntvct_el0` already active or combined; an earlier `BB_PIPE_SPIN_US` `200 → 20 µs` sweep measured `205.25% → 201.00%`, `-4.25 pts`). Part of the uncapped delta may reflect `prim_stats` gating, which only runs when `BB_FRAME_STATS` is enabled; x86-64 and `<12`-thread hosts are unmeasured |
| Native C replacement for `FD4::JobSystem::runAndWait` (`0x21b8710`, 642 bytes) with staged wait backoff (yield hints → `sched_yield` → `50 µs` sleep) in both wait loops (`runtime_job_wait.c`, `BB_JOB_WAIT_BACKOFF=0` disables) | Metal, upscaler none, headless, `cleric_beast` (825–841 draws/frame, `BB_PREP_WORKERS=0`, alternating pairs) | 30 FPS: `p90 33.74 → 33.77 ms`, 3× mean CPU `192.6% → 190.7%` (`-1.9 pts`, `-1.0%` relative), `30.00 FPS` flat. Uncapped: 2× alternating CPU `475.7% → 455.2%` (`-20.5 pts`, `-4.3%` relative; `~-2.8%` CPU/frame at `118.1 → 116.3 FPS`), `p90` pair `10.15 → 9.78 ms` (`116.95 → 117.60 FPS`, GPU `3.09 → 2.99 µs/d`, idle `63.9% → 65.2%`); `16.7%` of `bb:GameMain` moves into `nanosleep` |
| The colour exports' channel order (`PushData::mrt_order`, the order of each target's swizzle) as Metal function constants per pipeline instead of read per draw: each fragment shader writes every component to a fixed channel instead of indexing its outputs at run time; targets in order keep the library's own function, swizzled ones get a specialization of it, made once per library and order (`BB_MRT_CONSTANTS=0`: read per draw) | Metal, M3 Pro, none, Iosefka's Clinic (two headless pairs, in both orders) | 46.7 FPS against 40.1, p90 24.8 against 30.0 ms; 42.1 FPS against 38.2, p90 29.7 against 39.8 ms. The first start after the change compiles the fragment shaders again (Metal caches specializations after that) |
| The copy hoist (`BB_HOIST_COPIES`) checks a copy against the open pass's earlier copies in merged interval sets instead of a scan of every earlier range (`BB_HOIST_INTERVAL_SETS=0`: the scan) | Metal, M1 Max, macOS 27.2, Central Yharnam walking (two rounds of four separate boots, the game launched as an interactive process) | The command processor waits for the draw record thread ~10 points less of its time (about 14-24% against 23-32%) and the record thread is ~8 points less busy; FPS unchanged on this Mac, where the walk is then held by the command processor's WriteData drains |
| Read ranges tracked exactly instead of rounded to 4 KiB (`CoarseReadTracking` toggle bit: the old rounding): the copy shader's copies are hoisted before the render pass again instead of splitting the G-buffer pass (~8 splits a frame in the clinic) | Metal, M1 Max, none (four on and four off phases in one game each) | Iosefka's Clinic 49.0 FPS against 45.4; Hunter's Dream 81.1 against 75.3; the GPU thread's time per draw unchanged. M3 Pro, one alternating pair in the clinic: 49.4 FPS against 45.3, median frame 19.6 against 20.8 ms (classicrob, runtime PR #11) |
| Lossless texture compression: textures made without the ShaderWrite and PixelFormatView usages until a view needs one (`BB_LAZY_TEXTURE_USAGE`, from MojahedAbushawish's work for bloodborne_mac_port) | Metal, Iosefka's Clinic, none (three pairs) | 48.0–49.2 FPS against 36.3–36.7 (+33%); 4 upgrades a run |
| Fewer waits between Metal encoders: barriers inside a render pass leave it open when they can (`BB_BARRIERS_IN_PASS`), render encoders ordered by fences instead of declaring the whole guest memory (`BB_METAL_FENCED_ORDERING`), small buffer copies run as compute in an open compute encoder (`BB_COPIES_AS_COMPUTE`); each `=0` turns it off | Metal, M1 Max, macOS 27.2, none (four separate boots each, A B B A, the game launched as an interactive process) | The three together against all three off: Iosefka's Clinic standing 55.5 and 55.9 FPS against 54.2 and 54.0 (median frame 17.8 against 18.3 ms); Central Yharnam walking 63.2 and 64.3 against 62.5 and 62.7, p90 unchanged. M3 Pro, the clinic, two alternating pairs in opposite orders: 51.7 FPS on against 51.0 off on average (52.5/50.4 and 50.8/51.5); Metal API validation reports nothing the same run on main does not (classicrob, runtime PR #12) |
| The GPU command processor and the recorders at the user-interactive QoS class (`BB_THREAD_QOS`), and the waits' call sites collected only on request (`BB_WAIT_STATS`) | iPhone 17 Pro Max, capped at 30, 2-minute runs (two pairs); Mac, Iosefka's Clinic (three pairs) | iPhone: 29.8–30.0 FPS held through the throttled second minute (lowest 29.0) against 26.9–27.8 (lowest 23.3); Mac: the same FPS (49.2–49.4 against 49.0–49.3), 5–10 CPU points less |
| The native Metal renderer | Iosefka's Clinic, none | 38.2–39.6 FPS against 30.6 on MoltenVK |
| The Metal renderer's first version (`BB_METAL_FRAME=1`) | Hunter's Dream, FSR 3.1 Balanced | 65.5 and 61.7 FPS against 58.0 and 58.1 on MoltenVK; p90 16–18 ms against 19–20 |
| MetalFX encoded on the native frame's command buffer instead of the export bridge | Metal, MetalFX, copied save (one pair) | 34.5 against 30.8 mean FPS |
| No SPIR-V `NoContraction` (SPIRV-Cross made unoptimizable helpers of it in every shader) | MoltenVK | 16.7 → 30.4 FPS |
| GPU memory kept in a Metal residency set | MoltenVK and Metal | Steady frames instead of 400–650 ms hitches |
| Upscaler presets render the whole game smaller from the start | MoltenVK, FSR 3.1, the clinic | about 31 → 37–44 FPS |
| Character motion vectors off by default | MoltenVK, FSR 3.1, the clinic | 36 → 42 FPS |
| Colour clears deferred to the next pass's load action (`BB_DEFER_CLEARS`) | MoltenVK | +1–2 FPS in three pairs |
| Copies recorded before a render pass instead of splitting it (`BB_HOIST_COPIES`) | MoltenVK | about 1–2 ms |
| Larger direct memory only for outputs above 1080p, sized from the scene | MoltenVK, the clinic | A 9 GB pool had run the clinic at 7 FPS on 18 GB |
| The recompiled library | Metal, Iosefka's Clinic | 14% less CPU time, same frame rate |
| A diagnostic switch read once instead of on every draw (`BB_FIXED_QUAD_PROBE`) | Metal, Iosefka's Clinic (one pair) | The draw-preparation workers 10% less busy (482 against 538 samples); getenv's lock no longer contended; FPS and game CPU unchanged |
| Frame rate through hooks instead of patches | Not recorded | No cost: 66.6–68.0 against 65.0–67.3 FPS |

The MetalFX upscaler came from [bmy/bbport-mac](https://github.com/bmy/bbport-mac) (commit
`0333d60`, [credits](CREDITS.md)).

## Measured without gain

- Fast transcendental math; MoltenVK fast math, prefilled command buffers, more command buffers,
  Metal heaps, two frames ahead, anisotropic filtering off.
- MoltenVK without Metal argument buffers: about 85% slower here (the Wooloomooloo2 fork measured
  a gain on its build).
- Skipping draws that render nothing; grouping hoisted copies by buffer pair (October 2026 trial,
  `vkCmdCopyBuffer` traces: 59.4/54.8 vs 54.5 encoders, 46.7/48.6 vs 46.3/47.7 FPS, no repeatable
  gain; the trailing-pair contiguous coalescing in `vk_copy_hoist.h` is a tracking cleanup with
  its performance effect not yet re-measured).
- Rect lists as triangles, and fixed-quad tessellation as triangles (`BB_FIXED_QUAD_TRIANGLES=1`,
  MoltenVK): fewer compute encoders but 30–38 points more CPU and a worse p90. The Metal renderer
  uses Metal's tessellator instead.
- Cheaper motion vectors (smaller target, no history stores): the cost is the extra vertex
  outputs.
- Holding plain draws inside tessellation runs (MojahedAbushawish's change for Wooloomooloo2's
  port: 86 runs a frame at the clinic lamp down to 11, +14% there): not taken, nothing to gain
  here. This renderer already has about 10 runs a frame in the clinic (3,079 tessellated draws a
  second, 2,618 of them right after another; the "tessellated draws" line of `BB_FRAME_STATS`).
- Texture upload baselines (`BB_IMAGE_UPLOAD_BASELINE=1`, from the Supermedo fork): slightly
  slower uncapped, equal capped; stays opt-in.
- KosmicKrisp (Mesa's Vulkan on Metal 4): correct, about 3× slower than MoltenVK.
- An upscaler at 1080p on Metal (above).

## Made things worse

- Images that allow views in other formats where none are needed (Metal may then leave them
  uncompressed): the upscaler's images made so cost MetalFX about 2.5% (30.9 against 30.1 ms
  median).
- Driver queries on every submission (`ReportMemory` per guest submission: 5% of the GPU thread's
  time per draw); copying binding writes before recording them (about 4%); recording a whole
  80-byte draw command (4.2 → 5.8 µs per draw). Details in [Render adapter](RENDER_ADAPTER.md#what-was-learnt).
- A CPU fence on swapchain acquire.
- Waiting on the CPU for each frame before presenting it: crashes while a save loaded.

## Where more could be gained

The order, by what each would gain in frame rate, CPU and memory: the app's
[priorities](https://github.com/bloodborne-native/bloodborne-mac/blob/main/docs/ROADMAP.md#priorities). What it rests on is the
figures above. On Metal the GPU is idle about 1 ms a frame (one light view), so
the gain left is in the GPU's own work: fragment work first, then vertex work. On MoltenVK the largest GPU items were idle between encoders (6–8 ms in the clinic, from pass breaks) and vertex work
(shaders read constants one value at a time from storage buffers; constant buffers might let Metal
preload them).

Measuring tips: MoltenVK's GPU timestamps do not work and `ioreg`'s utilization overstates how
busy the GPU is; use Metal System Traces.

## Opt-in scheduling and thermal knobs

All three default to unchanged behaviour so they can be A/B tested explicitly (on-device iPhone
measurements pending):

- `BB_FRAME_WORKER_QOS`: active only when `BB_SELECTIVE_QOS=1` (default `1` on iOS, `0` on
  macOS). Sets the QoS class (`interactive`, `initiated`, `default`, `utility`, `background`) for
  frame-critical workers (`GXWorker`, `SpCloth`, `CSCloth`, `CSChrThread`) and as the default for
  `HavokWorker` (still overridden by `BB_HAVOK_QOS`). When unset, falls back to `BB_WORKER_QOS`
  (`default`), leaving `FD4JobWorker`, `EzWorkPool`, `CSChrBackInitialize`, `FrpgSaveLoadMan`,
  and `Core.Res.` in the `BB_WORKER_QOS` tier.
- `BB_RT_THREADS=1`: active only when `FrameStep` is hooked (not `BB_FPS=30` or
  `BB_FRAME_HOOKS=0`). Enables adaptive Mach `THREAD_TIME_CONSTRAINT_POLICY` on `bb:GameMain` and
  `bb:VkRecorder` using a 32-frame rolling window (`max(1.25×p90, 1.10×peak)`, clamped to
  `[1 ms, 0.90×period]`, 12.5% re-declaration hysteresis) over `max(target_period, measured_dt)`
  (with `measured_dt` capped at `50 ms`).
  A utility watchdog restores `THREAD_STANDARD_POLICY` with precedence importance 15 if a
  declared thread stalls for `max(8×period, 250 ms)`; post-stall ticks drop the stall sample and
  re-baseline CPU time. Registration returns `-1` if the watchdog fails to start.
- `BB_THERMAL_STEP_DOWN=1`: active only when `FrameStep` is hooked. Polls `NSProcessInfo` thermal
  state once per second in `FrameStep()`. When `thermalState >= 2` (`serious`/`critical`), steps
  the active frame-rate target down to `30 FPS`; restores the user target without the 30 s wait
  if the thermal state is unknown (`< 0`), or after 30 s continuously
  at `nominal`/`fair` (restarting the calm window after any >5 s pause in `FrameStep()`).
  `SetLimit()` sets a dirty flag consumed on the next `FrameStep()` when active (or updates
  directly when off).

## Host sync, Metal hot paths, and recompiler bounces (provisional)

Measured on macOS (Apple Silicon, native Metal, `1280x900`, upscaler off, iPhone runtime profile).
A separate virtual machine ran heavy CPU load (~589% CPU, 14 GiB RAM) during these runs, causing
host scheduling spikes and elevated die temperatures; CPU gains below are therefore provisional
until re-measured on a quiet host and on the iPhone.

Changes applied without altering guest timing, sleep/spin loops, or QoS:

- **Host sync and clocks** (`runtime_mutex.c`, `runtime_sema.c`, `runtime_time.c`,
  `runtime_kernel.c`): per-type TLS pools that recycle initialized mutexes (up to 64/kind,
  teardown via TSD destructor with `tls_pool_exiting`), cached `BB_PTHREAD_PROBE`, atomic
  `mutex_attrs_ready` and `sema_inited` fast paths, recursive `owner_tag`/`rec_depth` tracking
  (POSIX `EBUSY` on destroy, unwound/restored across all `cond_wait`/`cond_wait_until` return
  paths), lockless 64-bit `fast_state` on `Sema` (all condvar waits and signals kept strictly
  inside `s->lock`), `BB_SEMA_STATS`-gated counters, cache-line-aligned `Sema.fast_state`, TLS
  waiter condvar, commpage `gettimeofday(&t, NULL)` with 60 s lazy timezone refresh (and
  backward-step guard), `MONO_MASK` clock lookup, `clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)`,
  and precomputed `process_start_ns`.
- **Metal hot paths and empty submits** (`mtl_shadow.{h,mm}`, `mtl_depth_stencil.mm`,
  `mtl_frame.{h,mm}`, `mtl_recorder.{h,mm}`, `vk_scheduler.cpp`, `liverpool.cpp`,
  `vk_presenter.cpp`): `std::shared_mutex` + `PipelinesGeneration()` and `Owned` pipeline
  short-circuit, 32-entry TLS + `EncoderCache` depth-stencil cache, viewport/scissor dirty flags,
  vertex-buffer and push-constant dedup, chunk-scoped `@autoreleasepool`, unretained lookups for
  deferred-destroyed buffers/textures/samplers, `DrawStateDelta` shrunk from 768 B to 128 B
  (arena-backed viewports/scissors via single upfront reservation), coalesced
  `submit_done.exchange(false)` / `NoteFramesRetired` / `IdleSignal` flushes in Liverpool, and
  skipping empty `present_scheduler.Flush` in `PresentMetal` when no dump trigger is due.
- **Recompiler bounces** (`recomp` `5ff4692`/`2a9c516`, `bbport_frame_rate.cpp`,
  `bbport_live_sites.def`): general callee-saved jump-table recovery in `bbrecomp.c` (recovers
  `0x17e8110` and `0x18e69e0`), inline 8-byte `BB_LIVE_PATCH` for `HookRunSpeed()` (`0x1514c24`,
  keeps `f_1514500` recompiled), and `modules.py` (`libc.prx`, `libSceFios2.prx`) wired into
  `recomp.sh --file`. With the rebuilt library (`181,542` of `181,570` functions replaced, `24`
  changed by patches, `4` excluded as rewritten live and left to the translator with frame hooks
  off), `BB_RECOMP_TARGETS=1` on `living_failures` reported roughly `2,000–4,100/s` translator
  calls in the level (0.02–0.05% of `8.74M` calls/s). On the title screen with
  `BB_FPS=60 BB_FRAME_HOOKS=1` (`vblank 480 Hz`), `HookRunSpeed()` installed cleanly ("the run's
  wall check by speed", `27` changed by patches).

| Stage | Baseline CPU% | Host+Metal run CPU% | Combined run CPU% | Baseline Die °C | Combined Die °C | GPU thread idle (base / combined) |
|---|---:|---:|---:|---:|---:|---:|
| `title_idle` | `40.0%` | `39.5%` | `36.5%` | `92.8` | `90.5` | `97.6% / 98.0%` |
| `cy_steady` | `182.7%` | `170.3%` | `176.0%` | `94.5` | `94.8` | `76.5% / 77.6%` |
| `replay_cleric` | `148.7%` | `117.4%` | `144.7%` | `94.1` | `95.6` | `82.0% / 84.4%` |
| `replay_failures` | `185.0%` | `155.9%` | `183.3%` | `100.7` | `97.3` | `77.7% / 78.4%` |
| `metal_validate` | `208.5%` | `173.5%` | `224.5%` | `95.6` | `93.9` | `82.8% / 79.1%` |
| `cy_contention` | `151.7%` | `150.7%` | `149.0%` | `96.4` | `98.0` | `76.2% / 78.0%` |

All three runs recorded `0` evictions, `0` GC frees, `0` steady write faults/s, and
`metal_validate unexpected=0`. However, `title_idle` and `cy_steady` failed the gate's
frame-time thresholds in both the Host+Metal and combined runs (combined `cy_steady` averaged
`29.17 FPS` vs `30.00` at baseline, so part of its lower CPU% reflects fewer frames). In the
combined run (with the corrected `Long frame` counter), stages logged `1` (`title_idle`), `41`
(`cy_steady`), `22` (`replay_cleric`), `78` (`replay_failures`), `27` (`metal_validate`), and
`136` (`cy_contention`, which also spawns four `nice -n 10` Python busy loops) frames over
50 ms under the contending host VM. Alternating A/B rounds on `cy_steady` comparing the previous
and rebuilt `librecomp.dylib` disagreed while host load varied:

| Round | Previous (`librecomp_v15`) CPU% | Rebuilt (`librecomp`) CPU% | Rebuilt Die °C / GPU thread idle |
|---|---:|---:|---:|
| 1 | `183.5%` | `185.0%` | `91.4–92.0 °C / 75.7–77.3%` |
| 2 | `164.0%` | `122.0%` | `80.4–86.6 °C / 84.4–88.2%` |
