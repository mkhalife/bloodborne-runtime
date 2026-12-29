# Shaders compiled during play

[← The PS4 layers](README.md)

The game's shaders are GCN code for the PS4's GPU. They are converted for the platform, and compiling
them at first use stalls the game. Converting them stays: the maintainer's decision is to convert
them once, ahead of time, rather than replace them by hand.

## What we did

- **A compile step** in the launcher's recompiler settings: off by default, it builds shaders and
  pipelines from the player's own game files (nothing shipped). Full-plan mode writes
  `pipelines-ahead.complete`; seen-only mode (`BB_SHADER_COMPILE=seen`) warms graphics,
  tessellation, and compute binding specs (up to 16 buffers/images, raw format/type bitfields and
  cube mask) from `pipelines-seen.bin` (without speculative compute format sweeps), saves deduplicated descriptors into `pipelines.binaryarchive` with a
  `warm` floor tag in `.count` (retaining warmed descriptors for same-session play writes and
  deferring play writes on skipped-warm-up runs), and writes `pipelines-ahead-seen.complete` when
  graphics succeed (when any graphics are noted: at least one built and failed, missing-shader, or
  missing-form entries do not exceed `max(2, 5%)`), seen compute programs succeed (when any are
  noted: missing/failed programs do not exceed `max(2, 5%)`), at least one pipeline built overall,
  and either the archive is saved and reloaded with no add failures, every warmed pipeline already
  hit the loaded archive, or `BB_METAL_ARCHIVE=0` is set (left unwritten under
  `MTL_SHADER_VALIDATION=1`). Both markers record the OS build and hardware model so the step runs
  again when either changes, because Metal's pipeline archive is started over then.
- **Pipelines from the engine's rules:** which targets, blends and vertex formats each pass uses.
  Model passes take their blends from the engine's own state tables: five material modes (opaque,
  alpha, multiply, add, subtract) in the group each pass's draw flags choose, and the point-light
  renderer's two fixed blends. The engine's own programs take the vertex layouts its renderers
  create them with (GXSimple, GUI, screen quads); Scaleform's take theirs from each input's name,
  read from the program's records, and the mesh formats Scaleform holds.
- **Shaders independent of the draw** where the source never read what differed.
- **Compute strides read at run time,** so a structure's size is no longer a shader form, and mixes
  of formats across a program's bindings.
- **What the pixel header says:** besides colour, whether a pixel program writes depth, stencil or
  the sample mask (the header holds DB_SHADER_CONTROL), so those shaders match play's, and they
  are planned only with a depth target.
- **The renderer's own kernels at start:** the tiling kernels of the tile modes the game uses and
  the indirect-dispatch guard are made when the renderer starts, not at their first use.
- **Tessellated draws:** the local, hull and domain programs pair by file name; what the game sets
  for the draw (the strides, the control points, the tessellation type) comes from their headers,
  and the effects' tessellated pipelines take their vertex layouts from the effects renderer's own
  tables. A domain shader declares, and on Metal reads, every patch constant its hull program
  writes, so both sides of the patch buffer have one layout.
- **Geometry-shader draws:** export vertex programs (`Shdr` kind 5, `.vpo`) and geometry programs
  (`Shdr` kind 3, `.gpo`, with their embedded copy shader and second `OrbShdr` footer) are scanned
  from the bundles and paired by file name (`gxflvershader` exact stems and `gxffxshader` particle
  and grid pairs). Ring item sizes, output primitive, max vertices, copy-shader `PA_CL_VS_OUT_CNTL`
  and export semantics come from the headers, and the input primitive (`PointList`, `LineList`,
  `TriangleList`) is inferred from the GS wave's ES-ring `MUBUF` loads. Stream-out (`w[8] != 0`),
  instance count > 1, point-list output, zero max vertices, and `LsHsEsGs` combinations are
  excluded in planning; `onchip` GS is filtered on the live draw path (`vk_pipeline_cache.cpp`).
  **Limitation:** Metal's capability profile currently has `geometryShader = 0`, so live geometry
  draws are still skipped and `NoteForCompile` is not reached for geometry draws on Metal yet; the
  6,872 planned geometry pipelines are built only in full-plan mode (not written to the archive,
  which only `seen` mode populates). A separate synthetic seed containing 40 geometry entries was
  used to verify Metal archive warm-up and reload (`0.9 s`).
- **One text per shader on Metal:** translations that differ only in numbering are one source.
- **No planned pipeline fails to build:** rect lists are planned only for vertex shaders that fetch
  no attributes, each pipeline gets the vertex translation made for its attributes' number types,
  and vertex shaders that keep a condition as a lane mask are rewritten for a one-lane wave (Metal
  has no SIMD-group functions in vertex functions). The step prints the reasons of any failure.

## Where it stands

After the step, 292 of the 300 shaders one session in Iosefka's Clinic made from the game's
programs were already made (97%): 146 of 149 fragment, 105 of 109 vertex, 34 of 35 compute and all
7 tessellation stages. The renderer's own 30 shaders (tiling, copies, upscaling, the overlays) are
made at start, before play. The 8 left read textures of another kind than the step assumes (a 1D
array, a 3D table) or attributes in other formats.

On the 392 graphics and 36 compute pipelines (428 total across 14 zones, including DLC bosses) recorded in the multi-zone `pipelines-seen.bin` seed (including
skinned meshes, `gbuf2` snow, 5-target decals, water passes, `gxrenderershader` screen-quad pairs,
and `gxffxshader` tessellation), `BB_SHADER_COMPILE=seen` builds all 392 graphics and 36 compute
entries with 0 failures or skips. On the 332-entry graphics seed, `BB_PIPELINE_PLAN_CHECK` plans
all 332 (100%) and additionally
translates all 340 geometry stage sets (0 untranslated) and plans 6,872 Metal-buildable geometry
pipelines across the 4 non-layered particle sets (all 6,872 build on Metal with 0 failures and
reload from the binary archive in 0.9 s). The full plan has not yet been built end-to-end; the last
full-plan build result (2,407,516 pipelines, 0 failures) is from an earlier revision of the rules.

From empty caches, a first play's worst frame is 561 ms, with 10 frames over 100 ms. That is one run,
standing still. With no step at all it was 1.9 s; with recorded states it is 258 ms. From empty
caches the step takes 103 s on an M3 Pro (one run): 15,242 shaders and 2.4 million pipelines.

## What is left

- Layered geometry outputs (`RenderTargetIndex` / `BuiltInLayer`, used by models' `dptvcube` /
  `dptvacube` cube passes and `gs_vfx_gsarray*`) in Metal's geometry shader emulator
  (`mtl_spirv_geometry.cpp`), and enabling `geometryShader` in Metal caps once live layered draws
  are supported.
- The port's own compute kernels, and the vertex and fragment forms still missed.
- Movement, combat and other areas, none of which are measured.
- Vulkan's build path: planning is shared, building is per backend.
