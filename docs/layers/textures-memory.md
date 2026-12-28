# PS4 textures and memory

[← The PS4 layers](README.md)

The PS4's CPU and GPU share one memory, and the game is written around that. It writes data and the
GPU reads it from the same place. Nothing tells the runtime what is a texture, so shadPS4's texture
cache infers it from GPU memory, and each texture exists twice: in the game's memory and as a GPU
texture, about 1-1.5 GB.

## What we did

- On Macs, whose memory is also shared, the GPU uses the game's memory pool in place.
- GPU-only textures are never evicted, which drew them dark.
- The recompiled library no longer keeps the game decoded: the peak footprint went from 7.8 GB to
  5.7 GB in Iosefka's Clinic.

The engine does track its textures itself: `TexRepository` is a hash table of reference-counted entries,
keyed by a path that ignores case and slash direction, and a texture can have an `_l` low-resolution
partner. `annotations/functions.tsv` in bloodborne-recomp names what is known of it, the repository's constructor, its
lookups and the Tpf repository beside it, and a class's size comes from the executable (`TexRepositoryImp`, 216
bytes). Every resource goes through the same base, `FD4ResCapHolder`, with two counts: one at `+0x60` and a hold at
`+0x64`, which map, object and material code release. A resource leaves the holder's table, keyed by the same
hash of its name at `+0x18`, only when both are clear. A texture with both clear is destroyed; one with no
references left but still held stays, with its handle pointed at the default texture, the one `TexResCap` uses
when given none. The handle drops its reference to the old image, and the last reference to go runs the image's
destructor, so a held texture keeps its name and gives up its image. Creation comes back to that state on purpose: `TexRepository::createBatch` takes a list of
file entries, makes one image object per kind of texture on the work pool, waits for them and sets them on
their handles, and for a name it finds with no references but still held it builds the image again in the same
entry. So the engine unloads textures and restores them itself. The unload starts when a `.tpf` file resource goes: `TpfResCap`'s destructor releases
each texture it made, and an image's destructor drops a shared storage object at `+0x40`, which goes back to its
heap with the last reference. Textures take their pixels from `GFX_GraphicsPrivateMix` unless a flag in their description or the caller says otherwise. Render targets take the same default: at least 21 of the 25 calls to `CG::RenderTarget::create` pass no heap. A render target keeps one surface per mip (`getMipSurface`), reads its width, height and mip count from its description, and adds its byte size to a running total of render target memory while it lives. A 2D texture built from a loaded image keeps one representative colour: four bytes of the last mip for formats 70 to 72 and 76 to 78, otherwise a metadata entry with tag 0x3fc. When a 2D or 3D texture is given initial data at creation, the game copies the data into GPU memory and runs a compute shader that writes it into the texture, using the SDK's surface offsets (`CG::Device::uploadInitialData`). Those commands end with a release-memory event and are submitted at once (`CG::writeUploadFence`, `CG::submitUploadCommands`). Texture formats are given in Direct3D numbering (0 to 99) and turned into the console's data format by one switch (`CG::toGnmDataFormat`), which returns an error for the ones it does not support. A texture handle can be a proxy instead of the texture: it forwards to an inner texture, and one kind falls back to a second texture until the inner one reports itself valid, which is how a texture still loading can be drawn with a stand-in. `TexResCap::acquireHandleWithLowRes` builds that kind, with the low-resolution texture as the stand-in.

The game's heaps have fixed sizes, in a table of the executable with a row per build. The shipped one, `Master_ps4_GFXMIX`, adds up to 4,478 MiB, and
`Master_ps4_flexible` adds 162 MiB:

| Heap | MiB |
|---|---:|
| `GFX_GraphicsPrivate` | 2,287 |
| `GFX_GraphicsPrivateB` | 886 |
| `MAIN` | 524 |
| `HAVOK` | 296 |
| `GFX` | 276 |
| `GFX_SystemShared` | 152 |
| `MENU` (flexible) | 82 |
| `CORERES` (flexible) | 48 |
| `DEBUG` (flexible) | 32 |
| Others | 57 |

`GFX_GraphicsPrivateMix` joins the two private heaps, 3,173 MiB, so textures that take this default fit in that on a PS4. Render targets are made by the same call and share it unless their caller passes heaps; whether callers do has not been read yet.
 The graphics device also keeps live totals of what it holds, six sections of images `0x38` bytes apart, in
order 2D textures, cube textures, render targets, depth targets and two more, and one for what look like shaders: a resource joins its section when it
is created and leaves when destroyed, its size added to a running total in bytes, kept beside the count and the
total in MiB, so the game itself knows how much it holds (an image keeps its size in bytes at `+0x58`). Textures come from file resources: character, parts and model packs, loose `.tpf` files and start-up data. The game accepts a `.tpf` only with the PS4 platform byte (3) and header version 0 or 4. In version 0 an entry is 20 bytes and the size, depth, array size, mip count and format come from the DDS header of its data. In version 4 an entry is 36 bytes and holds them itself (`TpfEntryReaderV0`, `TpfEntryReaderV4`). A
map loads in tiers, each a run of steps in `MapRes`'s state machine: the model, then `LoTex`, `LoHiTex` and `HiTex`,
each with `_Init`, `_Wait`, `_Finish` and `_Release`, and the `HiTex` step takes its holds through
`TexRepository::findOrCreate`. Each tier's `_Init` step opens its textures through `MapTextureSet::load`, as
`tpfbnd:/name.tpf` for each texture entry of the model: `LoTex` fills one set from each entry's second name, and `LoHiTex` and
`HiTex` the other from its first, so an entry names a low and a high version of the texture. So the game streams map textures by tier and releases them itself. The level comes
from `MapInsUpdateHelper::update`, not from distance: it walks the map's pieces and compares each one's group masks
with the current ones, changing a limited number on each call. A piece in the current groups gets its full level,
one in a second set the low level, and the rest are released, and a queue applies the changes: pieces with work wait in a list, which runs their steps each frame and drops each one when it is done. Releases do not happen at once: the world keeps a list of up to 1,000 of them, for held textures and
file resources, and works through at most ten on a frame, starting from one and doubling while it stays busy. When the list is full the oldest runs at once, so textures
a piece gave up stay in memory for a little while after it leaves. So what is in memory
follows those masks, which the game calls backread (its debug page is `WorldBackRead`). They do not come from the camera. `WorldBackRead::update` runs a navmesh search from the player's
position, again after 5 m of movement or a change of navmesh cell, out to the larger of its two ranges. Each collision part found enters two
timed lists, and while one is active `WorldGroups::addCollisionGroups` adds its groups, and the groups it connects to in other map
blocks, to one mask per block (60 blocks). `WorldGroups::update` then writes the masks to collision parts, map pieces and
characters. Characters use them too: `WorldChrMan::updateBackread` sets each one's state from the masks, the nearest first, up to a limit. So a map's textures stay by connection between areas, not by what is on screen. `Sprj::World::update` hands it the player's position on every frame, along with the collision part the player stands on. How often that happens in play has not been measured. So the engine's own texture lifetime passes through
one place. That is the place to take textures from. Texture objects are filled from a source object through virtual calls, in the
create fragment (`CSGXTextureCreateFragment`), and carry DXGI format codes: the engine's graphics layer is shaped like Direct3D 11, with a device that
creates buffers and 2D textures from descriptions (size, mips, format, bind flags) and shader resource, render
target, depth stencil and unordered access views onto them; the GUI's textures map sRGB
formats to their linear ones the same way.

## Engine lifetime tracking (`BB_TEX_LAYER`)

`gpu/shim/bbport_tex_layer.{h,cpp}` and `bbport_tex_layer_core.h` hook `CG::Device::createShaderResourceView`
(`0x2166b0a`, skipping `dim == 1` buffer SRVs) and both `CG::DeviceTexture` destructors (`0x216d1e0`
and `0x216d1a0`) on Bloodborne 1.09. Each active `CG::DeviceTexture` is tracked with its backing GPU
address (`+0x20`), byte size (`+0x2c`), dimension (`+0x38`), bind flags (`+0x3b`: `0x08` SRV,
`0x20` RTV, `0x40` DSV, `0x80` UAV), and a monotonic generation counter. A texture is classified
`EngineImmutable` when it has SRV (`0x08`), no writable bind flags (`0xe0`), no `GpuModified` flag,
and `num_samples == 1`.

When `BB_TEX_LAYER=1` (default on macOS/desktop; default `0` on iOS pending device A/B; `observe`
keeps watchers active for telemetry):

- `TextureCache::TrackImage` skips `tracker.UpdatePageWatchers<1>` for `EngineImmutable` images
  (balancing `track_addr` / `track_addr_end` with `Image::engine_unwatched` so fast-path checks and
  page refcounts stay consistent).
- `FindTexture(Storage)`, `FindRenderTarget`, `FindDepthTarget`, and `InvalidateMemoryFromGPU`
  untrack and clear `EngineImmutable` if a texture is ever written by the GPU (handling
  compute-updated lookup textures on first write, restoring normal page watching).
- `TextureCache::DrainEngineReleasedImages` runs at the start of `RunGarbageCollector` (before
  budget early returns) and frees up to 32 released immutable images per tick once
  `device.CompletedTick() >= image.tick_accessed_last`. `RegistryGeneration()` includes
  `ReleaseEpoch()` while active, and `FindImage` checks `engine_tex_gen` against `ReleaseEpoch()`
  (sampled before `LookupCovering`) so immediate address reuse triggers a refresh instead of
  serving stale pixels.

Measured across 4 zones on Apple M6 (`1024×720`, 40 FPS, Metal backend, `mac_pre_ota_gate.sh` with
`BB_TEX_LAYER=1` and `BB_TEX_LAYER=observe` runs for `cpu_w_live`):

| Zone | Live `dev_tex` | Images matched | Immutable images | Bytes matched | Immutable bytes | Watchers skipped | Prompt releases | `gpu_w_imm` | `cpu_w_live` (`observe`) |
|---|---|---|---|---|---|---|---|---|---|
| Central Yharnam | 4,900 (4,735 imm) | 1,417 / 1,614 (87.8%) | 1,317 (81.6%) | 443.2 / 548.2 MiB (80.8%) | 297.8 MiB (54.3%) | 1,325 | 8 (3.2 MiB) | 58 | 0 |
| Cleric Beast | 4,529 (4,365 imm) | 1,151 / 1,348 (85.4%) | 1,058 (78.5%) | 439.3 / 544.4 MiB (80.7%) | 294.7 MiB (54.1%) | 1,058 | 0 | 56 | 0 |
| Living Failures | 4,340 (4,175 imm) | 976 / 1,290 (75.7%) | 880 (68.2%) | 392.4 / 539.4 MiB (72.8%) | 245.0 MiB (45.4%) | 905 | 25 (7.2 MiB) | 58 | 0 |
| Forbidden Woods | 2,941 (2,771 imm) | 764 / 963 (79.3%) | 660 (68.5%) | 339.3 / 447.9 MiB (75.8%) | 122.5 MiB (27.4%) | 660 | 0 | 57 | 0 |

Across all 7 gate stages (`BB_TEX_LAYER=1`): `diff=0`, `unmatch_rel=0`, `stale=0`, `pend_drop=0`,
and `0` new Metal validation errors (1 pre-existing `Copy From Texture Validation` during load
reproduces identically with `BB_TEX_LAYER=0`). The 56–58 `gpu_w_imm` hits across the 4 zones
(50 on `title_idle`) in active mode are compute-updated textures cleared once on their first GPU
write. In `BB_TEX_LAYER=observe` runs across all 4 zones (watchers active), `cpu_w_live=0` after matching by exact generation.
Alternating A/B in Central Yharnam (2 pairs, 40 FPS) held `40.00 FPS` on all runs (`157.8%` CPU /
`79.3%` GPU idle off vs `162.3%` CPU / `78.8%` GPU idle on, within run-to-run noise; `ab_tex_on_2`
posted `LoadMax=167.8 ms` and `MaxP99=29.40 ms`).

## Direct native Metal uploads (`BB_TEX_LAYER=native`)

Layer 1 Phase 2 (`BB_TEX_LAYER=native`, opt-in; implemented in `gpu/shim/bbport_tex_layer.{h,cpp}`,
`bbport_tex_layer_core.h`, and `bbport_tex_layer_upload.mm`) hooks
`CG::Device::allocateTexture2DStorage` (`0x2171d60`, Bloodborne 1.09) for immutable 2D SRV-only
textures with initial pixel data (`usage <= 1`, `cpu_access == 0`, `misc_flags == 0`,
`sample_count <= 1`, `bind_flags & 0x08`, `!(bind_flags & 0xe0)`, linear or `Thin1DThin`). It
computes the `Gnm::Texture` T# and surface size via `CG::computeTexture2DStorage` (`0x2ba6af0`),
detiles `Thin1DThin` pre-tiled slices on the CPU into a single shared staging buffer, blits all
mips/layers into a `MTLStorageModePrivate` (`MTLTextureUsageShaderRead`, adding
`MTLTextureUsagePixelFormatView` via `NeedsFormatViewsForNative` for BC4/BC5/BC6H and multi-layer
textures) texture on
`MetalLayer::MtlQueue()`, assigns a synthetic unmapped VA from `SentinelArena`
(`[0xfc_0000_0000, 0xff_0000_0000)` on macOS, `[0x7e_0000_0000, 0x7f_ffff_f000)` on iOS), writes
`storage_out` with a unique `CG::nextResourceId()` (`0x26baef0`), and skips guest RAM allocation.
On iOS, backgrounded allocations fall back to guest RAM via `bb_app_is_backgrounded()`, and
`MTLCommandBufferErrorNotPermitted` races enqueue into a bounded ARC-safe `PendingRetryQueue`
retried on foreground/activation and delayed foreground completion.
`TextureCache::FindImage` adopts the pre-populated `MTLTexture` through
`UniqueImage::ScopedNativeTextureAdoption`; both `~DeviceTexture` destructors zero `dev_tex+0x20`
for sentinel VAs before returning so the guest allocator is not called, and
`DrainEngineReleasedImages` returns the sentinel range once in-flight GPU work completes.

Measured across 6 gameplay/validation stages of `mac_pre_ota_gate.sh` on Apple M6 (`1024×720`,
40 FPS, Metal backend, `BB_TEX_LAYER=native BB_TEX_LAYER_STATS=1`):

| Stage | Live `native_img` | Native Metal bytes | Guest RAM saved | Uploads (`pre`/`lin`) | `fb` | `gpu_w` | `sent_live` | `diff`/`stale`/`unmatch_rel` |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `title_idle` | 1,408 | 162.0 MiB | 156.0 MiB | 1,408 (1,361/47) | 0 | 0 | 1,408 | 0/0/0 |
| `cy_steady` | 4,708 | 771.0 MiB | 756.4 MiB | 4,734 (4,685/49) | 0 | 0 | 4,708 | 0/0/0 |
| `replay_cleric` | 4,342 | 731.6 MiB | 717.7 MiB | 4,352 (4,303/49) | 0 | 0 | 4,342 | 0/0/0 |
| `replay_failures` | 4,138 | 815.1 MiB | 801.7 MiB | 4,182 (4,133/49) | 0 | 0 | 4,138 | 0/0/0 |
| `replay_woods` | 2,751 | 384.9 MiB | 375.5 MiB | 2,761 (2,712/49) | 0 | 0 | 2,751 | 0/0/0 |
| `metal_validate` | 4,712 | 772.6 MiB | 758.0 MiB | 4,738 (4,689/49) | 0 | 0 | 4,712 | 0/0/0 |

Every stage (plus `cy_contention`) held `40.00 / 40.00 FPS` with `0` evictions, `0` write faults/s,
`0` long frames, `0` missing native textures, and `metal_val unexpected=0` in both `metal_validate`
and `replay_woods`. In Central Yharnam, native mode removes
756.4 MiB of guest RAM while holding 771.0 MiB of `MTLStorageModePrivate` textures (compared with
~298.3 MiB cached before, an estimated ~283.7 MiB net reduction in duplicate storage; total process
footprint and direct `native` vs `1` A/B remain to be measured on iPhone). `gpu_w_imm` dropped from
56–58 to 7–9 while `gpu_w=0` on native sentinel textures, meaning those ~49 textures were not
GPU-written via the `ClearEngineImmutableOnGpuWrite` path during the native runs.

## Where it stands

With `BB_TEX_LAYER=native` (opt-in on macOS/iOS), **99.1–99.5% of live immutable `CG::DeviceTexture`s**
(`4,708 / 4,735` in Central Yharnam, `4,138 / 4,175` in Living Failures, `4,342 / 4,365` in Cleric
Beast, `2,751 / 2,771` in Forbidden Woods) live only in `MTLStorageModePrivate`, saving
**375.5–801.7 MiB of guest RAM** (net ~283.7 MiB estimated in Central Yharnam after accounting for
unreferenced textures now eagerly uploaded) with zero upload/math fallbacks among eligible textures
and zero GPU writes to native textures. Default `BB_TEX_LAYER=1` (macOS/desktop) keeps lifetime
tracking and watcher skipping without native upload (`297.8` of `548.2 MiB`, `54.3%` of texture-cache
bytes in Central Yharnam).

## What is left

On-device iPhone A/B (footprint, thermals, and frame pacing) before making `BB_TEX_LAYER=native`
the default, plus extending lifetime tracking to render/depth targets and the remaining unmatched
images.

This layer exists on every platform, and it costs more on PCs with a separate GPU memory, where shared
data has to be copied and kept in sync. Reading GPU results back there is slow, and the game assumes
it is cheap.

GPU memory for render data comes from a heap (`CG::GpuHeap`). Freeing is deferred: a block goes on a retired list and an end-of-pipe write marks it, and the heap reuses it only when it next runs short (`reclaimRetired`).

The SDK's texture layout code is linked into the executable and named: the `Gnm::Texture`, `RenderTarget` and `DepthRenderTarget` field readers, and `GpuAddress` with its tile-mode table, surface sizes, and tilers for linear, 1D and 2D layouts. One copy of `GpuAddress` belongs to YEBIS's Direct3D 11 layer, which tiles and detiles the surfaces it uploads; a texture written that way is already in the console's tiled layout when the GPU sees it.
