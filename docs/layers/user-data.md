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
still learn their slots from the walker. Reconstructing the flat buffer alongside PS4 command
decoding remains a net CPU cost at 40 FPS on Apple M6 (alternating 2-pair Central Yharnam A/B:
`off` 155.5–170.0% CPU, mean 162.8%, GPU thread idle 75.4–79.4%; `flat` 181.5–184.0% CPU, mean
182.8%, GPU thread idle 69.2–73.5%; roughly +14 to +20 CPU points depending on window).

## What is left

Removing PM4 command decoding so draws come straight from the engine instead of paying both the
observer hooks and packet decoding, then enabling the mode by default.
