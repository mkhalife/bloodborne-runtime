# PS4 GPU commands

[← The PS4 layers](README.md)

The game does not call a graphics API. It writes PS4 GPU command buffers, and the runtime decodes
them every frame to find out what to draw. That takes about 0.6 of a core.

## What we did

- **Found the engine's render boundary:** the engine's draw methods and the state they read.
  99.94% of the engine's draws match their packets, with state and resources agreeing.
- **Every input of a draw found in the draw state:** buffer addresses and resource slots.
- Mesh draws can bind their resources from that state.
- **Recorded command lists:** the engine's graphics layer can record its context calls into a list and
  replay them later: 33 commands, ids 0 to 32 (vertex buffers, each stage's slots and shader, the six
  draw kinds, dispatch and the pipeline state). A draw can reach the context that way as well
  (`CG::recordDraw`, `CG::replayDraw`).

- **Direct engine draw submission (`BB_RENDER_BOUNDARY=direct` / `direct-check`):**
  Stage 5B (`direct-check`) validates emitted direct draw records against the decoded PM4
  registers with a 32-field comparison across four zones (`2,928,379` draws, `0` mismatches:
  Central Yharnam `1,082,716/0`, Cleric Beast `618,675/0`, Living Failures `1,032,378/0`, Fishing
  Hamlet `194,610/0`). Scope limit: `direct-check` compares draw arguments, shaders, topology,
  viewport/scissor, rasterizer/blend/depth-stencil state, and RT/DT targets (including the 7
  `ColorBuffer`/`DepthBuffer` fast-clear/compression/HTILE fields); it does not compare user-data
  flat buffers, vertex buffer descriptors, or learned register snapshots. Stage 5C (`direct`) skips
  guest PM4 encoding and GPU-thread PM4 decoding for matched graphics draws (`drawIndexedIndirect`,
  `RectList`, tessellation/GS, and dispatches stay on the fallback path), guarded by
  FNV-1a-verified `PT_GNU_EH_FRAME` FDE hashes (`CG::InputAssemblyState::apply` `0x26bba30`,
  `CG::RasterizerState::apply` `0x26d3370`, `CG::OutputMergerState::apply` `0x26d2230`, all six
  `draw*` methods, `commitVertexBuffers`, and `commitGraphics` Branch 2). If any hash check or
  `commitVertexBuffers` hook fails, it falls back cleanly to `bypass`/`flat`. Content-hashed,
  GPU-learned caches (`direct_prog_cache`, `direct_rast_cache`, `direct_blend_cache`,
  `direct_ds_cache`, `direct_vb_map_cache`, and `DirectRtDtCache` behind `BB_DIRECT_RTDT=0/1`,
  default `1`, with `prog_key` mixing the first 32 bytes of VS/PS code against area-reload reuse),
  direct zero-guest-mutation VB `V#` updates, field-selective `DirectDrawRing` publish/read (with
  `DirectDrawApplyInfo::dirty` propagated into `Rasterizer::DrawRecord`), failure-triggered
  multi-candidate slot narrowing (`needs_republish` bypasses `PublishPlans`' `prev` guard),
  predication propagation on the tag NOP header, per-context dirty invalidation (including
  `om[0xfe]=8` and `om[0xf0/0xf4]` sentinels on `DirectDirty::RtDt`), command-buffer reset
  detection, depth-only (`ps_shader == 0`) draws, a 16,384-slot `DirectDrawRing` with
  `direct_gpu_consumed_key` backpressure, and `WorkerClearTag` support `BB_PREP_WORKERS=0` and `1`.

All of this is behind `BB_RENDER_BOUNDARY` (opt-in on macOS; promoted to `direct` by default in
the iOS app shell). Without it the hooks are not installed.

## Where it stands

In `BB_RENDER_BOUNDARY=direct` (Apple M6, `1024×720`, 40 FPS target, `BB_PREP_WORKERS=0`):

- **Direct draw coverage** (`MTL_DEBUG_LAYER=1`, `0` ring misses, `0` compiles, `0 WF/s`,
  `sig_full=0`, and `0` unexpected Metal validation errors across all six zones;
  `MaxKnownSigs=512`, raw sampler S# learning, failure-triggered multi-candidate slot narrowing,
  `DirectRtDtCache` saving `11,246`–`18,109` mid-command-buffer RT/DT switches per zone, inline
  geometry-manager lookup for managed vertex/index buffers, and register-only shaders with
  `spec_sig` learning in `OnCommitVertexBuffers`): Central Yharnam `88.5%` direct, Cleric Beast
  `86.7%`, Living Failures `93.6%`, Laurence `85.6%`, Ludwig `87.1%`, and Fishing Hamlet `80.3%`.
  Alternating Apple M6 `living_failures` A/B (`40.00` FPS, `BB_DRAW_PIPE=0`, `BB_JIT=0`, baseline
  `BB_HONEST_IDLE_MIN_US=1500` / `BB_HONEST_FLUSH_US=2000`): at `1500`/`2000`, `137.5%` vs
  `142.6%` CPU, `3.33` vs `3.68` µs/draw, `4.99` vs `5.13` submits/frame; with opt-in
  `6000`/`6000` µs, `94.0%` direct, `3.02` vs `5.13` submits/frame, `2.47` vs `3.68` µs/draw,
  `109.5%` vs `142.6%` CPU, and `86.4%` vs `78.8%` GPU idle (`6000`/`6000` µs is now the iOS
  default; `serious`-thermal iPhone Living Failures A/B vs `1500`/`2000` µs: `4.20` vs `8.56`
  submits/frame, `257.8%` vs `312.0%` CPU, `+1.35 FPS`, `8.95 ms` max audio gap).
  `flat-check` equivalence reports `0` differing sharps in Central Yharnam (`13,084,625/0`),
  Cleric Beast (`7,913,201/0`), Living Failures (`9,421,618+/0`), and Laurence (`3,847,786/0`);
  Forbidden Woods was not run under `flat-check`.
- **Alternating A/B (`bypass` vs `direct`, without managed VB / register-only direct support):**
  Central Yharnam `108–109%` vs `109–110%` CPU (`2.84–2.86` vs `2.80–2.81` µs/draw, `4.5` vs
  `4.3–4.4` submits/frame); Living Failures `108–111%` vs `108–114%` CPU (`2.71` vs `2.62–2.68`
  µs/draw, `85.3–85.4%` vs `85.5–85.9%` idle, `4.3–4.4` vs `4.0–4.2` submits/frame).
- **Remaining fallbacks (Central Yharnam, `direct_fallback_draws=168,348`):** RT/DT
  fast-clear/HTILE transitions (`rt_dt=95,270`, intentional), tessellation/GS (`tess=51,387`),
  un-planned vertex/pixel shaders (`plan=18,662`), `prog=1,876`, `sig=1,139`, `drawIndexedIndirect`,
  `RectList`, and compute dispatches (including direct `CG::SurfaceOps` dispatches bypassing
  `CG::GraphicsContext::dispatch`).

## What is left

Handling tessellation/GS directly, adding plans for the remaining small set of un-planned
shaders, routing remaining `CG::SurfaceOps` dispatches through native paths, and enabling
`direct` on macOS after extended play testing.
