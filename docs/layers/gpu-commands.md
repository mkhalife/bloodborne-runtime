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
  registers across all four zones (`3,236,124` draws, `0` mismatches: Central Yharnam
  `1,130,344/0`, Cleric Beast `706,485/0`, Living Failures `1,050,450/0`, Forbidden Woods
  `348,845/0`). Scope limit: `direct-check` compares draw arguments, shaders, topology,
  viewport/scissor, rasterizer/blend/depth-stencil state, and RT/DT targets; it does not compare
  user-data flat buffers, vertex buffer descriptors, learned register snapshots, or delta
  application. Stage 5C (`direct`) skips guest PM4 encoding and GPU-thread PM4 decoding for
  matched graphics draws (`drawIndexedIndirect`, `RectList`, tessellation/GS, and dispatches stay
  on the fallback path), guarded by FNV-1a-verified `PT_GNU_EH_FRAME` FDE hashes
  (`CG::InputAssemblyState::apply` `0x26bba30`, `CG::RasterizerState::apply` `0x26d3370`,
  `CG::OutputMergerState::apply` `0x26d2230`, all six `draw*` methods, `commitVertexBuffers`,
  and `commitGraphics` Branch 2). If any hash check or `commitVertexBuffers` hook fails, it falls
  back cleanly to `bypass`/`flat`. Content-hashed, GPU-learned caches (`direct_prog_cache`,
  `direct_rast_cache`, `direct_blend_cache`, `direct_ds_cache`, `direct_vb_map_cache`, with
  `prog_key` mixing the first 32 bytes of VS/PS code against area-reload reuse), direct
  zero-guest-mutation VB `V#` updates, predication propagation on the tag NOP header, per-context
  dirty invalidation, command-buffer reset detection, depth-only (`ps_shader == 0`) draws, a
  16,384-slot `DirectDrawRing` with `direct_gpu_consumed_key` backpressure, and `WorkerClearTag`
  support `BB_PREP_WORKERS=0` and `1`.

All of this is behind `BB_RENDER_BOUNDARY` (opt-in on macOS; promoted to `direct` by default in
the iOS app shell). Without it the hooks are not installed.

## Where it stands

In `BB_RENDER_BOUNDARY=direct` (Apple M6, `1024×720`, 40 FPS target, `BB_PREP_WORKERS=0`):

- **Direct draw coverage** (`MTL_DEBUG_LAYER=1`, `0` ring misses, and `0` unexpected Metal
  validation errors across all five zones; inline geometry-manager lookup resolves managed vertex
  and index buffers and register-only shaders pass `safe_for_direct` with `spec_sig` learning in
  `OnCommitVertexBuffers`): Central Yharnam `88.6%` direct (`sig=1,139`, `mvb=0`, `40,847` known
  Metal validation entries), Cleric Beast `84.2%` (`sig=610`, `mvb=0`, `29,709` known), Living
  Failures `92.5%` (`sig=1,303`, `mvb=0`, `35,670` known), Forbidden Woods `80.0%` (`sig=638`,
  `mvb=0`, `31,088` known), and Laurence `82.9%` (`sig=386`, `mvb=0`, `37,435` known).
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
