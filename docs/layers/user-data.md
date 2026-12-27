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

With `BB_RENDER_BOUNDARY=flat` and `BB_PREP_WORKERS=0` (1024×720, 40 FPS target, Apple M6),
94.5% of untessellated vertex and pixel stages that have a walker skip it in Central Yharnam
(`2,063,417` of `2,182,513`; 91.0% Cleric Beast, 77.8% Living Failures, 76.8% Forbidden Woods in
`flat-check`). `flat-check` matches 49.0M sharps across those four zones with 0 differences.
Compute dispatches in the Central Yharnam run filled 735 of 2,641 recorded stages (another
22,072 table-walking stages had no compute-state record). The earlier M3 Pro figure across all
stages (including register-only ones) was 92% of draw and 79% of dispatch stages.

## Where it stands

0% for players: the walker runs for everyone, because that mode is a developer switch. In that
mode the shaders themselves do not change: the same flat buffer is filled another way, and programs
still learn their slots from the walker. With dead `TrackGfxRegChecksum()` removed, GPR-only
render-boundary hooks (skipping 672 B snapshots and 1 KiB YMM copies), a 1024-entry hash lookup,
and a compact 4 MiB L2-resident `CompactFlatSlot[8192]` ring with plan-guided capture and
`CompiledPlan` POD arrays (cached on `Vulkan::Program`), `BB_RENDER_BOUNDARY=flat` breaks even at
40 FPS on Apple M6 (`BB_PREP_WORKERS=0`, Central Yharnam `1024×720`, alternating 2-pair A/B:
`off` 170.7% / 161.5%, mean 166.1%; `flat` 176.0% / 157.0%, mean 166.5%, +0.4 points;
2,073,160 of 2,192,451 draw stages filled, 94.6%). `flat-check` across two runs verified 42.2M
sharps (`differing 0`) and 40.8M inline CB lookups (`differing 0`).

## What is left

Bypassing `CG::ResourceBinder::commitStageResources` for planned stages and removing PM4 command
decoding so draws come straight from the engine, then enabling the mode by default.
