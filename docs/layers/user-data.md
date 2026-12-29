# PS4 user data

[← The PS4 layers](README.md)

PS4 shaders find their resources through user data, and often through pointers inside it. The
converted shaders still expect that layout, so a walker follows those pointers and flattens the
result into a buffer the shader reads.

## What we did

- **An inventory:** shaders use the user data only to locate their resources.
- **Mesh draws from the draw state:** the flat buffer filled from the engine's state, exactly.
- **Other draw kinds and compute:** most read their resources straight from registers the
  engine sets.
- **Inline buffer lookup and GPU-thread mode:** `bbport_render_boundary_core.h` resolves
  constant-buffer addresses directly from the buffer manager's chunked table (matching
  `CG::ResourceMap::find` with 0 mismatches across 49.7M lookups in 4 zones), `FlatFill` copies
  only the active Vertex/Pixel prefixes and skips observer comparisons, and
  `GpuStageFlat`/`LearnGpuStage` run graphics and compute learning/filling directly on the GPU
  thread when `BB_PREP_WORKERS=0`.

- **Bypass mode (`BB_RENDER_BOUNDARY=bypass`) and native libGnm draws:**
  `CG::ResourceBinder::commitStageResources` (`0x26ce5e0`) is only called by five
  `SurfaceOps`/viewport helpers (~2% of draws), while all six `CG::GraphicsContext::draw*`
  methods go through `CG::ResourceBinder::commitGraphics` (`0x26bc320`), which inlines the VS/PS
  resource loops immediately after `CG::ResourceBinder::commitVertexBuffers` (`0x26cfcf0`).
  In `BB_RENDER_BOUNDARY=bypass` (opt-in), after FNV-1a verification of `commitVertexBuffers`
  (`0x26cfcf0`, `0x5d1` B, `0xf3c6cfd45adcfa85`) and `commitGraphics` Branch 2's VS+PS loops
  (`0x26c03f8`, `0x1c76` B, `0x8b5ed39a8c80e0e6`), `OnMethod` captures the stage's planned
  resources into `CompactFlatSlot`, and a GPR-only entry hook on `commitVertexBuffers` (keeping
  both functions recompiled in `bbcpu_recomp`) resolves constant-buffer addresses, checks a
  GPU-thread-verified specialization signature (`known_sigs[512]` open-addressed table with `sig_full` overflow counter, reading descriptor words
  directly with no stale pointer cache and including blend/target-mask/paired-VS `capture_id` state), saves
  and clears the `ResourceBinder` VS/PS dirty masks (`0x18..0x30`, preserving EUD vertex-buffer
  bit `0x648` when `vs_shader` or `input_layout` changed; `0x1918..0x1930` for PS) so
  `commitGraphics` jumps past both resource loops, and ORs the saved dirty masks back at the
  draw call so any subsequent non-bypassed draw flushes cleanly. Many-to-one `CaptureTable`
  indexing (`SlotMap::code_addresses`) lets material copies sharing a shader binary reuse the
  same `CompiledPlan`. Hash-verified native emitters for
  `Gnm::DrawCommandBuffer::{drawIndexAuto, drawIndex, drawIndexOffset}` (`0x10741b0`, `0x1074360`,
  `0x1074420`; `BB_NATIVE_GNM_DRAW=1` or auto-on under `bypass`/`direct`) emit the tag NOP and draw packet
  directly without guest execution or the PA NOP.

With `BB_RENDER_BOUNDARY=flat` and `BB_PREP_WORKERS=0` (1024×720, 40 FPS target, Apple M6),
94.5% of untessellated vertex and pixel stages that have a walker skip it in Central Yharnam
(`2,063,417` of `2,182,513`; 91.0% Cleric Beast, 77.8% Living Failures, 76.8% Forbidden Woods in
`flat-check`). `flat-check` matches 49.0M sharps across those four zones with 0 differences.
Compute dispatches in the Central Yharnam run (with `BB_RENDER_BOUNDARY_COMPUTE=1`, since compute
hooks are off by default under `flat`/`bypass`) filled 735 of 2,641 recorded stages (another
22,072 table-walking stages had no compute-state record). The earlier M3 Pro figure across all
stages (including register-only ones) was 92% of draw and 79% of dispatch stages.

## Where it stands

0% on macOS by default: the walker runs unless `BB_RENDER_BOUNDARY` is set (`flat`, `bypass`, or
`direct`; the iOS app shell defaults to `direct`). In `bypass`, planned VS/PS stages skip both the engine's resource-binding PM4 loops and
the renderer's SRT walker, while `applyPipelineState`, `OutputMergerState`, `bindVertexPixelShaders`,
`commitVertexBuffers`, and all non-planned/unmatched stages stay intact on the fallback path.
Verification on Apple M6 (`BB_PREP_WORKERS=0`, `1024×720`, 40 FPS):

- **`flat-check` equivalence (full-record fill only; does not exercise compact capture or dirty-mask bypass):** Central Yharnam (`1,565,014 / 1,761,581` stages filled,
  16,178,808 sharps / 16,615,230 inline CBs / 800 compute sharps, **0 differing**) and Cleric
  Beast (`1,429,925 / 1,539,052` stages filled, 15,506,320 sharps / 14,239,843 inline CBs /
  1,600 compute sharps, **0 differing**), visually clean PNGs, 0 faults.
- **Alternating 2× Mac A/B (`off` vs `bypass`, Central Yharnam):**
  - `off`: CPU `137.6%` / `148.4%` (mean `143.0%`), GPU `3.252` / `3.638` µs/draw (mean `3.445`),
    GPU idle `81.82%` / `79.58%` (mean `80.70%`), worst frame `41.2` / `47.3` ms (mean `44.3` ms).
  - `bypass`: CPU `146.6%` / `139.2%` (mean `142.9%`, no measurable CPU difference across 2 runs),
    GPU `3.522` / `3.356` µs/draw (mean `3.439`), GPU idle `79.94%` / `80.94%` (mean `80.44%`),
    worst frame `32.4` / `30.5` ms (mean `31.5` ms).
  - Bypass hit rate: **99.9%** of planned compact stages (`2,171,772 / 2,174,288` in run 1;
    `2,532,048 / 2,534,764` in run 2; `94.8%–95.0%` of all walker stages filled from draw state;
    `82.9%–83.1%` of all GPU walker stages bypassed including warmup and non-method draws). In
    Cleric Beast: **98.9%** of planned compact stages (`1,224,618 / 1,238,724`; VS `99.9%`, PS
    `97.8%`), worst frame `31.5` ms vs `63.9` ms (`off`), 0 faults.

## What is left

`BB_RENDER_BOUNDARY=direct` skips both the SRT walk and PM4 draw encoding/decoding for
80.3%–93.6% of draws across six base/DLC benchmark zones (Central Yharnam `88.5%`, Living Failures
`93.6%`, Cleric Beast `86.7%`, Laurence `85.6%`, Ludwig `87.1%`, Fishing Hamlet `80.3%`;
`DirectRtDtCache` + failure-triggered multi-candidate slot narrowing + field-selective
`DirectDrawRing`; see [PS4 GPU commands](gpu-commands.md)).
Remaining work: covering tessellation/GS draws and the remaining un-planned shaders, then
enabling `direct` on macOS by default after extended play testing.
