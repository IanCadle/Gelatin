# Changelog

## Unreleased

- **World Streamer Single-LOD Partition, Atomic Swaps & Error Backoff (Fixes F42, F44, F48):** Replaced overlapping multi-ring loading in `WorldStreamer` (`src/world/streamer.mjs`) with a top-down disjoint quadtree (2.5D) / octree (3D) partition with split/merge hysteresis so every covered ground/volume point has exactly one active LOD level, added atomic parent-to-children and children-to-parent swaps so transitions never produce overlapping tiles or popping holes, added once-reported error logging (`warnOnce`) with exponential-backoff retries (`maxRetries`, `retryBaseDelayMs`, `retryMaxDelayMs`, `onChunkError`, and `getErrors()`), and fixed cookbook recipe 38 (`llms-cookbook.txt`) to place streamed chunks and camera at true Float64 world positions (`bounds.origin64`) instead of `relOrigin32`.
- **Saved Scene Snapshot Round-Trip Fidelity (`.g4pack` v1, Fixes F41):** Preserved multi-material arrays (`materialIndices`), object/mesh/scatter `groups` (including inline `g.material` references and per-group pick IDs/layers), `layerMask`, `renderOrder`, JSON-safe `userData` (scene, object, mesh, scatter, group, areaLight), `sharedPickId`, `nodeIndex`, `primitiveIndex`, `mesh.depthPrepass`, `morphTargetNames`, CSR skinning/morph buffers, scatter `origin`s/`floatingAllowed`/`instanceTransforms`, `iridescenceThicknessTexture`, light `cookie` textures, and `style.faceShadowMap` inside `.g4pack` v1 without changing `G4PACK_VERSION` (`1`) or `G4PACK_MAGIC` (`'G4PK'`, keeping old v1 packs fully loadable); added explicit `warnings[]` + `opts.onWarning` reporting for unserializable values (functions, symbols, BigInt, circular references, non-plain runtime handles, live DOM/GPU video/canvas textures) instead of silently dropping them.
- **Opt-in Even Plant Spread on `poissonScatterWasm` (`evenSpread: true`, Fixes F43):** Added opt-in `evenSpread: true` in both `crates/gelatin-spatial/src/lib.rs` (`set_even_spread` / `get_scatter_truncated`, keeping `WASM_ABI_VERSION = 7` unchanged) and the bit-exact pure-JS copy in `src/wasm/index.mjs`, scaling spacing to the usable mask/density-weighted area and thinning uniformly via deterministic Fisher-Yates so low `countMax` values cover the whole area evenly instead of clustering in one corner; default `evenSpread: false` preserves exact 1.x seed points and emits a one-time `warnOnce` when `countMax` truncates early.
- **Opt-In 3- and 4-Cascade Sun Shadow Maps (`sunCascades: 2 | 3 | 4`, default `2` in 1.x):** Added opt-in `sunCascades` on `WebGpuCinemaRenderer`, `mountViewer`, and React `<GelatinCanvas>` (with runtime `getSunCascades()` / `setSunCascades()`). Automatic-bounds scenes can now split sun shadows across up to 4 `depth16unorm` layers with smooth non-overlapping cascade join bands, per-cascade `sunShadowBias()` scaling, and physical solar penumbra softness (`0.533` degrees wide, radius `0.2665` degrees, `tan(0.2665°) ≈ 0.0046513`), packed entirely into the existing `1,664 B` `FrameUniforms` reserved slots (`shadowViewProj2`, `shadowViewProj3`, `shadowExtra`, `shadowBiasExtra`, zero extra textures or buffer slots). Explicit `shadowBounds` keeps exact caller-defined maps, small scenes keep the single-map shortcut, cold-boot 2-cascade startup shaders stay `< 9,000` chars, WebGL 2 stays on its standard single sun map and warns once if `sunCascades > 2`, and four 4096 maps at 16 bits use 128 MiB.
- **Texel- and Depth-Range-Scaled Sun Shadow Bias (Fixes F15):** Replaced the fixed `0.00055` / `0.00075` WebGPU sun shadow depth offsets and unscaled normal biases in `renderer-ops.mjs` with `sunShadowBias()` (`src/gpu/sun-shadow.mjs`), scaling each cascade's normal and depth bias to its shadow-map texel width and orthographic depth span (`far - near`) together with the shared `SHADOW_DEPTH_STENCIL` (`depth16unorm`, `depthBias: 2`, `depthBiasSlopeScale: 1.5`) used identically by built-in shadow pipelines and custom `addShadowPass()` passes. Small objects (such as a 5 cm kerb near the camera in an 80 m scene) now cast grounded sun shadows without flat-ground acne, explicit `shadowNormalBias` always overrides auto scaling (including `0`), and local lamp shadows remain unchanged.

- **WebGL 2 Missing-Feature Warnings (`src/viewer/fallback.mjs`, `src/viewer/webgl2.mjs`, `src/viewer/viewer-io.mjs`):** WebGL 2 (and Software) now emit one clear, deduplicated warning per unsupported feature when opted into `lightmapTexture`, `shadowCatcher` (or `layer: 'shadow-catcher'`), `clipPlanes` (material or `setClipPlanes`), `polygonOffset`, `positionOffset` (`defineMaterial` vertex stage), `deriveRoughness`, `surfaceMicro`, `terrainClip`, `compactTextures`, `maxExternalTextureSize`, `shadowRefreshMs`, `opaqueOnly` (`renderToTexture`), `gpuCull`, `edgeSmoothing`, `contactShadows`, `taaMotionWeight`, `taaJitterScale`, `sunCascades > 2`, `froxelFog`, `ssrVndf`, or `gi: 'ddgi'` (including inline scatter/group materials and `setGI`/`setFroxelFog`/`setSunCascades`), with zero warnings on plain default scenes and disabled/default values.
- Opt-in close-up relief shading (`relief: 'pom'` on `defineMaterial()`, off/`'none'` by default in 1.x; builds on `bandLimit`): takes screen derivatives (`dpdx`/`dpdy` of `worldPos`, `uv`, `localPos`) once at the top of the fragment shader before shifting, ray-marches into a lightweight sliced `g4_eval_material_height` evaluator (adaptive 8–24 linear steps + 4× binary refinement + secant), self-shadows crevices with an 8-step march toward the primary sun light (`g4_pomSh`), evaluates `g4_eval_material` once at the hit point (passing pre-shift footprints & `textureSampleGrad` derivatives with zero in-graph derivatives), excludes POM materials from the opaque depth prepass (`zPrepass`) without writing `@builtin(frag_depth)`, and works across WebGPU (PBR mesh/skinned/scatter, forward & VisBuffer meshlets), WebGL 2 (`glFieldFs`), and Software (`renderSoftware`).
- Opt-in procedural pattern band-limiting (`bandLimit: true` on `defineMaterial()`, off by default in 1.x): measures per-component pixel footprints once at the top of the fragment shader for `pos`, `uv`, and `localPos`, propagates them through both standard DAG and Region-SSA `Var`/`If`/`Loop` graphs (with zero `fwidth`/`dpdx`/`dpdy` inside graphs or loops), band-limits `noise`, `fbm`, `ridged`, `voronoi` (`F1`, `edge`, `cell`), and `checker` while preserving average colour near vs far and exact close-up looks, keeps analytical forward-mode AD bump (`g4_eval_material_height_grad`), and folds lost `height` bump detail into `roughness` across WebGPU (PBR mesh/skinned/scatter, forward & VisBuffer meshlets), WebGL 2 (`glFieldFs`), and Software (`renderSoftware` + CPU JIT/CSP).
- **WebGPU Picture Memory (`compactTextures` & F31 Warning):** By default, when a 2K texture enlarges smaller (`<= 1024 px`) material textures in the external 2D-array atlas (including at `<= 32` layers), `WebGpuCinemaRenderer` now emits a one-time warning (`texture-atlas-enlarged`) reporting GPU MiB used and recommending `compactTextures: true`. With `compactTextures: true`, small-vs-2K page splitting now runs at any material count (removing the 12-material threshold), places small pictures into the built-in texture page when built-in textures are used (requiring no third texture binding), and keeps total GPU texture memory strictly inside the 512 MiB budget.
- Opt-in close-up relief shading (`relief: 'pom'` on `defineMaterial()`, off/`'none'` by default in 1.x; builds on `bandLimit`): takes screen derivatives (`dpdx`/`dpdy` of `worldPos`, `uv`, `localPos`) once at the top of the fragment shader before shifting, ray-marches into a lightweight sliced `g4_eval_material_height` evaluator (adaptive 8–24 linear steps + 4× binary refinement + secant), self-shadows crevices with an 8-step march toward the primary sun light (`g4_pomSh`), evaluates `g4_eval_material` once at the hit point (passing pre-shift footprints & `textureSampleGrad` derivatives with zero in-graph derivatives), excludes POM materials from the opaque depth prepass (`zPrepass`) without writing `@builtin(frag_depth)`, and works across WebGPU (PBR mesh/skinned/scatter, forward & VisBuffer meshlets), WebGL 2 (`glFieldFs`), and Software (`renderSoftware`).

- Opt-in procedural pattern band-limiting (`bandLimit: true` on `defineMaterial()`, off by default in 1.x): measures per-component pixel footprints once at the top of the fragment shader for `pos`, `uv`, and `localPos`, propagates them through both standard DAG and Region-SSA `Var`/`If`/`Loop` graphs (with zero `fwidth`/`dpdx`/`dpdy` inside graphs or loops), band-limits `noise`, `fbm`, `ridged`, `voronoi` (`F1`, `edge`, `cell`), and `checker` while preserving average colour near vs far and exact close-up looks, keeps analytical forward-mode AD bump (`g4_eval_material_height_grad`), and folds lost `height` bump detail into `roughness` across WebGPU (PBR mesh/skinned/scatter, forward & VisBuffer meshlets), WebGL 2 (`glFieldFs`), and Software (`renderSoftware` + CPU JIT/CSP).

- **Frosted glass (`src/gpu/trans-shaders.mjs`, `src/gpu/hdr-frame.mjs`, `src/gpu/pipelines.mjs`, `src/gpu/extra-shaders.mjs`, `src/gpu/material-pack.mjs`, `src/viewer/viewer-io.mjs`):** Added a 13-tap Jimenez Gaussian downsample mip pyramid (`GLASS_BLUR_WGSL`, clamped to the active DRS / RTT / mirror sub-rect and using a 1-mip `rt.ocv0` resolve target under 4× MSAA) so transmissive glass blurs the opaque scene behind proportionally to `roughness` and `thickness` while keeping `roughness: 0` sharp (zero blur passes when all glass is smooth); added `metallicRoughnessTexture` roughness modulation and `normalTexture` perturbation (affecting reflection, refraction, back-face interior reflection, and AOVs via dedicated `@group(2)` `layouts.glass`, adding zero texture slots to water or meshlets) on both static and skinned/PreSkin glass, confirmed `transmissionTexture` reads the packed R channel (`ormTex.a`), and added matching WebGL 2 parity in `GL_GLASS_FS` and `copyGlBg` (mipmap blur, roughness map, and normal map).
- **Material Shine & Sheen/Iridescence Maps (`KHR_materials_specular`, `KHR_materials_sheen`, `KHR_materials_iridescence`):** Wired `specularFactor` and `specularColor` (scaling dielectric F0 and grazing F90 without changing metals or default materials) across WebGPU (ordinary, skinned, scatter, culled, direct, cutout, blend, WBOIT, MRT, and glass), Meshlet (forward 1× and VisBuffer), WebGL 2, and Software; packed `sheenColorTexture` (sRGB `.rgb`), `sheenRoughnessTexture` (linear `.a`), `iridescenceTexture` (linear `.r`), and `iridescenceThicknessTexture` (linear `.g`) into existing material 2D-array pages (`albedoArray`/`ormArray`, 0 extra texture bindings) on WebGPU and Meshlet with one-time honest warnings on WebGL 2 and Software. Grew `matExt` stride from 56 to 64 floats (`224 -> 256` bytes per material; note for `gelatin-native` struct sync).
- **Better Mipmaps & Anti-Sparkle Roughness (Fixes F29, F33, F55):**
  - Replaced the blind `1.18` per-level cutout alpha boost in `MIP_ALBEDO_WG_WGSL` (`pbr-baker.mjs`) with whole-picture `4×4` clamped-bilinear coverage counting and 12-step per-mip binary-search alpha scaling (`MIP_COV_WGSL`), holding alpha-cutout coverage within 3% of mip 0 down to `16 × 16` across cutoffs while retaining premultiplied RGB weighting.
  - Cached per-`alphaCutoff` mip uniform buffers in a `Map` (`cutMipBufs`, cleaned up on `destroy()`) instead of reusing the first cutout material's cutoff for every later cutout material.
  - Stopped compounding Neubelt-Pettineo `vmfRough` across the 4-mip ORM downsampler batch (`MIP_ORM_VMF_WG_WGSL`), storing unfiltered roughness in `ormTile`, applying `vmfRough` once per mip on store, and fixing the `a*a` clamp floor (`2.56e-6` instead of `0.0016`) so smooth surfaces do not snap to roughness `0.20`.
  - Moved geometric specular anti-aliasing (`gAa`) to run on the bumped normal `N` (`dpdx(N)`/`dpdy(N)` after normal/height perturbation) across WebGPU core PBR, custom `defineMaterial()` fields, MRT, meshlet forward & VisBuffer shaders, and WebGL 2 PBR (`dFdx(N)`/`dFdy(N)` in `surface()`).
- Opt-in WebGPU TAA and composite controls (`taaMotionWeight`, `taaJitterScale`, and single-frame `edgeSmoothing` when TAA/TAAU are off), `contactShadows` forwarding through `mountViewer` and React `<GelatinCanvas>`, and `materialId` input binding for custom field WGSL `G4FieldInput`.
- WebGL 2 scatter parity (`0.4i`): live partial `updateScatter()` on compact/sparse/empty layers and material-group splits, camera-relative `scatterOrigin` across floating-origin thresholds, range-window pre-compaction for large distant scatter layers, independent `shadowLayerMask`, per-layer `leafLighting` with transmitted sunlight, `scatterCollapse` contraction & screen coverage dither (`scClip`), vertex colour, and RGB555 per-instance `tint` (preserving the 56-byte instance stride).
- Opt-in WebGPU bounds culling (`gpuCull: 'bounds'`) with conservative CPU OBB/index-range frustum culling (`src/gpu/batch-cull.mjs`), per-material opaque/scatter shader specialization (`useMaterial`), optional startup deferral (`deferMaterialVariants` + `renderer.resumeMaterialVariants()`, forwarded through viewer and React), direct in-place SSAO/SSGI opaque reads before transparency, per-mesh `depthPrepass: false` opt-out, and conservative uniform AABB skipping for 2–7 local point/spot lights.
- Opt-in per-vertex indirect irradiance and sky visibility (`vertexIrradiance: true`, encoding `[E.r, E.g, E.b, -1 - skyVisibility]` in `attributes`) across WebGPU (standard, field, MRT, and direct PBR) and WebGL 2 (plain and field PBR), scaling sky diffuse/specular/sheen/coat IBL and suppressing cavity/wear only on marked triangles.
- Compact WebGPU material arrays (`compactTextures`, `maxExternalTextureSize`) can split small maps into separate 1024-pixel slots alongside 2K/compressed pages (including half-size 1K ORM with matched normal-mip filtering, 32 MiB clipmap headroom, shared roughness/occlusion upload dedup, page-guarded MRT sampling, and accurate dual-page telemetry/compaction), and no longer double-count procedural base layers when selecting photograph resolution.
- Opt-in opaque WebGPU material flags `deriveRoughness` (inferring local relief into unused albedo alpha at upload, or accepting offline `packedScanRelief: true` BC7 scans), `surfaceMicro`, and `terrainClip`.
- React now forwards `compactTextures` and `maxExternalTextureSize` alongside `shadowRefreshMs` directly to the viewer without leaking them onto HTML.
- Opt-in scatter plant options (`rangeFromOrigin`, `minDistance`, `leafLighting`, and material `scatterCollapse`, including stationary world-space coverage transitions) and shared WebGPU scatter cull uniform atlases with layer-filtered culling.
- Scene snapshots retain scatter visibility masks independently of shadow masks (`layerMask` and `shadowLayerMask`).
- React now forwards `shadowRefreshMs` directly to the viewer without leaking it onto HTML.
- Animated skins now preserve cached sun and local shadow passes when their visible meshes cast no shadows. Shared palettes refresh only the layers of visible casters.
- Single-cascade WebGPU shadows accept an optional moving `shadowBounds.focus` tuple of ground X, ground Z and fade radius, plus a static `shadowBounds.landscape` outer cascade that reuses cached depth across camera motion, near caster edits and focus changes.
- WebGPU spot and point lights now retain their depth maps when only objects outside their shadow layers move. Changing a caster's layer membership also refreshes the affected depth maps.
- WebGPU reuses fixed sun and lamp shadow maps between matching opaque reflection captures (`opaqueOnly: true`, linear HDR `rgba16float`, 1x MSAA, no stencil) and the main view, caches alternating RTT depth attachments, amortizes moving casters with `shadowRefreshMs`, and skips repeated frustum tests on unchanged static lamps.
- Corrected WebGPU sun shadow receiver depth gradients for inverted texture Y and clip-to-UV scaling, and retained a minimum filter footprint on close blockers.
- WebGPU opaque depth prepass and selection-mask passes now apply the dynamic render scale viewport, and TAAU/SGSR2 copy complete `depth32float` subresources (expiring invalid depth history cleanly).
- WebGPU scatter layers now follow floating-origin changes alongside ordinary meshes. Culling, shadows, picking and partial updates use the same rebased positions.
- Added one-time honest warnings (and updated `llms.txt` and JSDoc) for experimental or non-effective options: `shadows: 'vsm'` / `setVsm()`, `rvt` / `setRvt()`, `scene.addGiVolume()` / `setGI({ volumes })`, `localShadowAtlas`, `ssrVndf` (no-op), and `cameraExposure` requests clamped by the `0.05` composite exposure floor.
- Fixed the `defineMaterial()` channel name in the `CHANGELOG.md` migration table (`specular` instead of `specularFactor`/`specularColor`).
- Fixed local lamp shadow map caching in night/indoor scenes (when sun shadows are disabled or `shadowStrength: 0`) by tracking `_localShadowInvalid` separately from `_sunShadowInvalid`, avoiding redundant per-frame local shadow redraws when lamps and shadow casters are still.
- **WebGPU `@group(2)` / `@group(3)` Pipeline Layout Binding (`bindPipelineGroups23`):** Recorded exact bind-group layouts on every compiled pipeline, cached the last live `@group(3)` bind group per layout (`lightExt`, `domVis`, `lxDomVis`), unified `@group(2)`/`@group(3)` binding across mesh, scatter, SSSS, and PreSkin draw paths, preserved `@group(2)` for pipelines that own it (fixing water + patterned-lamp draws), and skipped draws cleanly when a required `@group(3)` bind group is unavailable during slow shader transitions.
- Fixed `setMsaaCount()`, `setTAA()`, runtime `stencil`/`ssss` depth-format upgrades, and `setToneMapping('extended')` canvas-format switches dropping live post/lighting effects (froxel fog, area lights, decals, DoF, DDGI, planar mirrors, lamp patterns) or leaving stale swapchain pipelines; all state rebuilds now share one replay path awaited by `whenReady()`.
- Fixed opaque Z-prepass (`hdr-frame.mjs` and `cull-instances.mjs`) to skip objects hidden by `layerMask` / mirror `excludeIds` or using `depthWrite: false` / `depthTest: false`, clip objects using clip-aware depth shaders (`zPre*Clip` / `fs_depth_culled_clip`), and cache `r._bundles.zPre` per `layerMask` and clip-plane state.
- Fixed back-to-front sorting of glass, alpha-blended, and ordered overlay objects far from the world origin (`> 256 m` RTE floating origin) by passing the unshifted world eye position (`r._eye64`) to `sortedItems()` in `hdr-frame.mjs`.
- **Scene Switch Isolation (`setScene`):** Tracked scene-owned `areaLights`, `decals`, and `style` on `WebGpuCinemaRenderer` so `setScene()` clears only what the previous scene set and restores start-up options, leaving start-up options, imperative settings, and `reflectionProbes` intact across scene switches.
- Fixed streaming CDLOD terrain (`createCdlodTerrain`) separating 256 m from scene objects in negative quadrants or on floating-origin sector crossings: when the floating origin belongs to a renderer, `terrain.update()` no longer mutates it, reads the renderer's active RTE origin, and re-uploads patch origins inside the render pass whenever the active origin changes.
- **Large-Scene GPU Culling Shader & State Parity (Fixes F3, F49, part of F6):**
  - Built `InstanceCuller` draw and depth pipelines through shared `Pipelines._desc()` (with active depth format, swap format, MSAA count, cutout alpha-to-coverage, and registered `_plGroups` layouts) so large scenes (`>= 512` objects in `>= 16` batches or `>= 250k` triangles) keep clip planes, `@group(3)` lamp patterns/cookies/IES/strand DOM visibility, UV2 lightmaps, and late-enabled DDGI bounced light.
  - Bound `@group(2)` and `@group(3)` via shared `bindPipelineGroups23` / `tagPipeline` in both GPU culling passes (`drawMain`), cleared culled pipeline/shader caches whenever shared `Pipelines` caches invalidate, preserved stencil load/store across `hdr-opaque`/`hdr-opaque-pass2` and `direct-opaque`/`direct-opaque-pass2` when stencil or SSSS skin is active, and routed `polygonOffset`, `depthWrite: false`, `colorWrite: false`, and `stencil` materials down the ordinary non-culled path.
- **Meshlet Material & Pass Parity (`@gelatin/engine/meshlet`):** Honoured `lightmapTexture` (both scene and own meshlet materials, across forward 1× and VisBuffer), `polygonOffset`, `depthWrite`, `colorWrite`, and `stencil` on `attachMeshletRuntime()`, added `stencilLoadOp`/`stencilStoreOp` on Pass-2 Hi-Z rescue passes when the active depth attachment has a stencil aspect, and enabled automatic DDGI (`setGI('ddgi')`) pick-up when switched on after attaching.
- Fixed planar mirrors, reflection probes, and `renderToTexture` captures to draw every HDR pass (including Z-prepass, opaque, depth resolve, contact shadows, SSAO, glass/water refraction, SSR, and composite) at the capture's own target size matching `u_frame.viewport` and `u_frame.timeInfo.zw`, and enabled scattered objects (`pScO`/`pScC`/`pScD`) to render in simple direct captures (`drawToRtt`).
- **World-space patterns & triplanar coordinates past 256 m (`FrameUniforms` 1,408 → 1,664 B):** Added `rteOrigin` (plus trailing reserved slots for future shadow cascades, per-map shadow parameters, haze, and photo mode) to the WebGPU frame uniform block and a matching `RTE` vec4 to WebGL 2 `FrameBlock`, so `defineMaterial()` `pos` and `cameraPos` (fragment, world-space vertex displacement, meshlet forward/VisBuffer, and WebGL 2) and WebGPU/meshlet `triplanar` coordinates stay locked across 256 m floating-origin shifts (accurate to ~10 km within Float32 precision). Updated `PLANAR_MIRROR_FIELD_WGSL` to subtract `u_frame.rteOrigin.xyz` when projecting through the RTE reflected matrix.
- Fixed streaming CDLOD terrain (`createCdlodTerrain`) separating 256 m from scene objects in negative quadrants or on floating-origin sector crossings: when the floating origin belongs to a renderer, `terrain.update()` no longer mutates it, reads the renderer's active RTE origin, and re-uploads patch origins inside the render pass whenever the active origin changes.
- Opt-in texture sampler anisotropy (`anisotropy: 4 | 8 | 16`, default `4` in 1.x, plus runtime `setAnisotropy()` / `getAnisotropy()` on renderers and viewer and `<GelatinCanvas anisotropy={...} />` forwarding): applies to WebGPU material/ocean samplers (`maxAnisotropy`) and WebGL 2 mipmapped samplers via `EXT_texture_filter_anisotropic` (clamped to `MAX_TEXTURE_MAX_ANISOTROPY_EXT`, warning once if unavailable), warning and clamping invalid values cleanly. Recommended: `16` on desktop, `8` on medium, and `4` on mobile.
- Opt-in honest bump depth for `defineMaterial()` (`heightUnits: 'metres'`, Fixes F36): keeps the legacy `0.35` slope strength as the default (`heightUnits: 'normalized'`) in 1.x while `heightUnits: 'metres'` applies the exact physical slope (`dh/dx = 1` tilts `45°`, vs `19.3°` default) across WebGPU (`extra-shaders.mjs`), Meshlet forward 1× and VisBuffer (`meshlet/stats.mjs`), WebGL 2 (`viewer-io.mjs` / `webgl2.mjs`), and Software (`software.mjs`), and corrects the `height` wording in `types/field.d.ts` and `llms.txt`.
- **Displaced surface shadows, depth prepass, and picking (WebGPU):** `defineMaterial({ positionOffset })` vertex displacement now runs across sun shadows, local lamp shadows, opaque depth prepass (plain and clipped), and picking for ordinary meshes, skinned meshes (both vertex-skinned and `preSkin`), and scattered plants (`addScatter`), honouring `displacementSpace: 'world'` (`u_frame.rteOrigin`), live `@group(2)` uniforms/external textures, clip planes, and alpha cutout; time-varying `positionOffset`, `setUniform()`, and `setMaterialTextures()` refresh cached shadows automatically while static displacement remains cached and undisplaced meshes/scatter keep zero overhead. (Vertex `positionOffset` remains WebGPU-only; WebGL 2 renders fragment channels only.)
- Opt-in full PBR and `defineMaterial()` materials on streaming CDLOD terrain (`createCdlodTerrain({ material })`, `setMaterial()`, `updateMaterial()`, `setUniform()`, `setMaterialTextures()`): ordinary PBR materials (textures, normal maps, triplanar, clearcoat, sheen, iridescence, anisotropy, or scene material IDs) and code-made `defineMaterial()` materials (with RTE-corrected world `pos`/`cameraPos`, live `@group(2)` uniforms, and external textures) now shade with full scene lighting (sun + CSM shadows, clustered lamps + local shadows, IBL, DDGI, light cookies, clip planes, fog) across HDR and direct-to-swapchain paths while keeping `@group(1)` terrain bindings vertex-only (0 extra fragment slots, strictly within WebGPU 1.0 `16/8/12` limits), preserving the default 3-colour biome mode and WebGL 2 / Software fallback parity.

## v1.7.4 — Full Safari 26 / iOS 26 WebGPU Compatibility & Engine Hardening

- **Safari 26 / WebKit 26 WebGPU Compatibility (verified on real Apple Silicon macOS 26 Safari 26.4 — 0 pipeline errors, 0 GPU errors, 0 warnings):**
  - **Per-Entry-Point WGSL Override Constant Filtering (`filterStageConstants` / `rememberShaderCode`):** Filtered `GPUProgrammableStage.constants` to only `override` identifiers statically reachable from each stage's entry point across `trimDesc()`, `rtt()`, `pre-skin`, `ssss`, `cull-instances`, `meshlet/visbuffer`, and `meshlet/index` (`cs_clamp_clod`). Fixes WebKit 26 `Pipeline.mm` failing pipeline creation with `"Fragment library could not be created"` across `fs_sky`, `fs_pbr`, `fs_glass_*`, `fs_shadow_catcher`, `fs_water`, `fs_wboit_accum`, and `fs_pbr_mrt`.
  - **Depth-Only `GPURenderBundle` Capability Probe (`_probeDepthBundle`):** Added a one-shot `pushErrorScope`-guarded device probe for fragment-less depth-only render bundles (WebKit 26 `RenderPipeline::validateRenderBundle` bug, fixed upstream in WebKit `eefdc13c`). Automatically falls back to direct pass encoding for sun shadows and Z-prepass on Safari 26 / iOS 26 while preserving full `GPURenderBundle` encoding on Chrome, Edge, Firefox, and Safari 27+.
  - **TBDR `depthReadOnly: true` Load Safety (`hdr-transparent` & `hdr-wboit`):** Avoided `depthReadOnly: true` on devices flagged by `_probeDepthBundle` (WebKit 26 `CommandEncoder.mm` mapped `WGPULoadOp_Undefined` to `MTLLoadActionDontCare` on Apple Silicon TBDR, fixed upstream in WebKit `442e2c0e`), using explicit `depthLoadOp: 'load'` via `rt.td` so glass, transparent blend, WBOIT, and shadow-catcher meshes render reliably under 4× MSAA Reversed-Z.
- **Additional Engine & Native Foundation Improvements Included Since `v1.7.3`:**
  - Fixed lost rounding carry in `floatToHalf` in `ocean-ifft` (`#6`) and reduced `meshlet.wasm` CI footprint with zero-allocation seam checking.
  - Landed Bucket 1 engine audit fixes, Node 24 V8 `closestPoint` float64 de-boxing, and Wave 1–3 native runtime foundations (TAAU `reactiveView`, `vramLedger.trackExternal`, bundled `.agents/skills/gelatin/SKILL.md`, CIEDE2000 visual oracle, portable `wgpu_ray_query` shaders, and native RT / MetalFX / DLSS TAAU hooks).

## v1.7.3 — Manual-Only Meshlet Selection Mode (`E-05`) & MSAA Layout Stability

- **Manual-Only Meshlet Runtime (`selectionOnly: true`, `E-05`):**
  - Added opt-in `selectionOnly?: boolean` (default `false`) to `attachMeshletRuntime()` (`types/meshlet.d.ts`, `src/meshlet/index.mjs`, `llms.txt`).
  - Retains GPU cluster/BVH/instance buffers, `updateInstances()`, `updateMaterial()`, `setRteOrigin()`, and independent `createViewSelection()` handles (`encodeSelect`, `getBindings`, `encodeDraw`, `dispose`) while skipping automatic main culling, forward/VisBuffer scene draw, shadow pass/bounds, depth-resolve, pick pass, and duplicate `geomSlab`/`dynSlab`/main visible-buffer allocations (`renderPath: 'selection-only'`).
- **Per-Device Stable `geometryBindGroupLayout` Across `setMsaaCount(1 | 4)`:**
  - Cached `createViewSelection()`'s `geometryBindGroupLayout` handle per `GPUDevice` and tracked `g.bvhLayout` in compute bind-group invalidation, so existing `1×` reflection and shadow custom `GPURenderPipeline`s continue working seamlessly across `viewer.setMsaaCount(1 | 4)` without pipeline recreation or VRAM leaks (`WB-9` live RTX 3060 verified: `0` automatic canvas pixels, bit-identical `1× → 4× → 1×` manual main/mirror/light renders, `0 B` VRAM delta on dispose).

## v1.7.2 — Zero-Defect Launch Polish (All 168 Audit Items Cleared) & Custom-Pass GPU APIs (`E-03`, `E-04`)

- **Custom-Pass GPU Meshlet Per-View Selection & Standalone WGSL Lighting Helpers (`E-03`, `E-04`):**
  - **`@gelatin/engine/meshlet` (`E-03`):** Added `runtime.createViewSelection(opts?)` returning an isolated per-view GPU cluster selection handle (`indirectBuf`, `visibleBuf`, `cullUniformBuf`, `encodeSelect`, `getBindings`, `encodeDraw`, `unpackWgsl`, `dispose`) with transparent `geometryBindGroup` auto-rebuilding on slab/instance changes and independent camera/mirror/shadow frustum culling, plus standalone zero-`u_frame` `MESHLET_VIEW_UNPACK_WGSL` (`@group(1)` bindings, `g4UnpackMeshletVertex()`).
  - **`@gelatin/engine/gpu` (`E-04`):** Exported standalone `LIGHTING_HELPERS_WGSL` (`PI`, `INV_PI`, `TWO_PI`, `safeNormalize`, `fSch`, `gSqrt`, `dGgx`, `vGgx`, `envBrdfAB`, `specE`, `boxL`, `boxSp`) with zero `u_frame` dependency for custom WebGPU shaders.
- **WebGPU Renderer, Post-FX, Strands & Huge-World Hardening (`#29`, `#39`–`#58`, `#115`–`#134`):**
  - Replaced illegal partial `depth32float` `copyTextureToTexture` in VSM/SW rasterization with WebGPU 1.0 legal depth render-pass blits (`#47`); clamped DRS/viewport scales, shadow biases, cubemap mip/SH edge cases, TAAU/SGSR2/composite/SSR/bloom/DoF/froxel/XeGTAO/DDGI/RVT/atmosphere/CDLOD/ocean/decal/strand invariants, and added missing `warnOnce` diagnostics across GPU subsystems.
- **Field DSL, ComputeGraph, Meshlets, Bake & WASM Hardening (`#59`–`#73`, `#97`–`#98`, `#135`–`#144`, `#165`–`#168`):**
  - Added GLSL vertex-AD derivatives for `noise`/`fbm`/`ridged` and reversed-edge `smoothstep`, GPU-matching half-to-even `Loop` rounding on CPU, `Infinity` + `UNBOUNDED_DISPLACEMENT` diagnostics for unbounded interval fields, and ComputeGraph CPU/WGSL parity for integer div-by-0, `normalize(0)`, and 128-wide tree reductions.
  - Hardened meshlet DAG/VisBuffer/streaming lifecycle, octahedral impostor/snapshot `.g4pack` validation, and WASM/JS out-of-bounds index `RangeError` guards (including non-trapping `meshlet.wasm` bounds checks, ABI v7) plus worker pool error propagation and `types/wasm.d.ts` alignment.
- **Geometry, Constraints, glTF/KTX2, Core, Sim, Viewer, WebGL 2, Anim, FX, Agent & Docs (`#27`–`#28`, `#30`–`#31`, `#34`–`#38`, `#74`–`#89`, `#91`–`#96`, `#101`, `#106`–`#114`, `#145`–`#164`):**
  - Re-exported `triangulateContours` on root `geom`, audited and aligned all `types/*.d.ts` declarations, hardened geometry/constraint/glTF/KTX2 edge cases, BVH vertex-change hashing, spatial/Rapier physics & cloth determinism, viewer/WebGL 2/Software/React lifecycle and security (`<gelatin-viewer src>` JSON-only policy), animation/FX/audio edge cases, MCP/CLI sandboxing, and root documentation (`README.md`, `llms.txt`, `CI` least-privilege `permissions`).

## v1.7.1 — Pre-Launch Hardening, G-09 Meshlet Field Parity & npm Release

- **Meshlet Forward & VisBuffer Field PBR Parity (`G-09`):**
  - Wired `normal` (`normalSpace: 'tangent' | 'world'`), `clearcoatNormal`, `clearcoatIor`, `clearcoatRoughness` (`0.02` floor + geometric AA), `thickness`, `sss`, `specular`, `sheen`, and analytical `height` gradients into shared `compileMeshletFieldEval` across both forward 1× and VisBuffer resolve shaders, plus `clearcoatNormalTexture` on standard meshlets.
- **WebGPU Renderer, Post-FX & World Passes (`#3`–`#12`):**
  - Fixed multi-group `setVisible()` short-circuiting so all sub-records update consistently (`#3`).
  - Wired `addRenderPass` custom depth format (`_depthFormat`) and opt-in `stencil` pipeline/reference/mask support across opaque and post-process passes (`#4`).
  - Normalized CSS hex/numeric colors in `setStyle()` and `StylizedOutlinePass` (`#5`).
  - Added TAAU-owned previous-frame depth copy (`flags & 2u` frame-0 disocclusion gate) and full DRS sub-rect scaling parity across TAAU/SGSR2, composite, DoF, auto-exposure, selection outline, and motion-vector passes (`#6`, `#7`).
  - Eliminated perspective warp in `RIBBON_LINE_WGSL` / `RIBBON_PICK_WGSL` via exact `clip.w` screen-linear premultiplication (100% WebGPU 1.0 + Naga legal, `#8`).
  - Subtracted `FloatingOrigin64` RTE origin in Float64 for `DecalManager` (`#9`), fixed `setStrandBuffers` `surfaceBinding` reference error (`#10`), fixed RVT feedback DRS stepping & 1-px footprint (`#11`), and added Float64-derived RTE phase/UV offsets to GPU iFFT & Gerstner ocean shaders (`#12`).
- **WASM, Field Compiler, Bake, Meshlets, Geometry & glTF Security (`#2`, `#13`–`#18`, `#23`, `#26`, `#90`):**
  - Matched Node `ENOENT` WASM fallback behavior to browser (`warnOnce` + `null` unless `strict: true`) and decoupled JS meshlet fallback from `loadAllWasm()` (`-7 KB` Brotli on `@gelatin/engine`, `#2`).
  - Eliminated detached `WebAssembly.Memory` views across `reserve_*` growth inside the meshlet WASM worker (`#26`).
  - Fixed Region-SSA `.ElseIf()` lowering with intermediate temporaries and added strict vertex-stage backward dependency slicing + clear surface-only input diagnostics (`#13`, `#14`).
  - Hydrated `loadSceneSnapshot().clodAssets` into full zero-copy `MeshletAsset` objects (`#15`) and preserved VisBuffer `ownMatData` across `updateInstances()` slab growth/shrink (`#16`).
  - Fixed `tubeFromCurve` / `spline.toTube()` outward CCW winding (`#17`) and aligned `voronoiFracture` `minVolume` filtering + `types/geom.d.ts` return type (`MeshData[]`, `#18`).
  - Hardened KTX2 Zstd & BasisLZ/ETC1S decoders against untrusted `fcs` / slice-length allocation bombs and unified all KTX2 allocations under `maxDecodedBytes` (`#23`, `#90`).
- **Simulation, WebGL 2, React, Animation, MCP Security & IR Validation (`#19`–`#22`, `#24`–`#25`, `#33`, `#105`, `#111`):**
  - Fixed `createCharacterController` + `snapshot()`/`restore()` floating-origin precision & rebasing on both `SpatialWorld` and Rapier (`#19`, `#20`).
  - Fixed WebGL 2 `setEnvironment('studio' | 'outdoor')` string-preset crash (`#21`) and isolated `<GelatinCanvas>` fallback overlay into a sibling `div` so React `ContentReset` never clears the mounted `<canvas>` (`#22`).
  - Fixed `retargetPose` / `retargetClip` root-parent matrix (`importedParents` / `rootMatrix`) handling (`#24`) and removed the 31-trigger bitmask aliasing bug in `createAnimationStateMachine` (`#25`).
  - Enforced `maxItems` + pre-build `refuseWork` limits in MCP `gelatin_step_sim` (`#33`), hardened `isInsideSandbox` for case-sensitive Windows NTFS directories (`#105`), and rejected `__proto__`/`constructor`/`prototype` keys across IR cloning and patching (`#111`).
- **Release & License Hygiene (`#1`, `#99`, `#100`, `#102`, `#103`):**
  - Added MIT / paper attributions in `NOTICE` for AMD FidelityFX RCAS, minimal AgX polynomial approximation, Hillaire atmosphere, and SGSR2; scoped GitHub Actions `cancel-in-progress` to pull requests only; documented `npm install @gelatin/engine` and `npx gelatin <cmd>`; regenerated `package-lock.json` for `1.7.1`.

## v1.7.0 — Real-GPU Verified PBR, Field DSL, Strands & Telemetry/Meshlet Upgrades (Wave B + G-04..G-08)

- **Physical PBR, Coat Layering & Per-Pixel SSSS Thickness (`GE-111`, `GE-112`, `GE-136`, `GE-113`, `GE-028` — WebGPU, WebGL 2, Software):**
  - Wired per-pixel `thickness` field output into `defineMaterial` and `SSSS` `packAndBack` backlit thin-tissue transmission (`GE-111`).
  - Added `clearcoatIor` (`1.0–3.0`, default `1.5`) as both a material setting and `defineMaterial` field channel across WebGPU, WebGL 2, and CPU Software (`GE-112`).
  - Added `clearcoatNormal` field channel and `clearcoatNormalTexture` shading across WebGPU, WebGL 2, and CPU Software (`GE-136`), and fixed non-square UV cotangent-frame (`cotF` / GLSL `frame`) aspect squashing by normalizing `T` and `B` independently to unit length.
  - Upgraded base diffuse and layered clearcoat attenuation to Kulla-Conty directional-albedo energy conservation across WebGPU, WebGL 2, and Software (`GE-113`, white-furnace `0.989–1.015` WebGPU, `0.93–1.02` Software).
  - Lowered `clearcoatRoughness` floor to `0.02`, upgraded `dGgx` for float32 grazing/micro-roughness numerical stability, and added clearcoat `gAa` normal-variance antialiasing (`GE-028`).
- **Field DSL Texture Ops, Screen-Space Derivatives & World Normals (`GE-114`, `GE-145`, `GE-138`, `GE-137`, `GE-115`, `GE-116`, `GE-013`):**
  - Added explicit LOD (`level`) and analytical gradient (`grad: [ddx, ddy]`) support to `sampleTexture` across WGSL, GLSL 300 es, and CPU JS (`GE-114`).
  - Added zero-sampler `loadTexture(coord, { texture, layer, level })` (`textureLoad` / `texelFetch`, `0` sampler bindings consumed) (`GE-145`) and CSE deduplication across `sampleTexture` and `loadTexture` (`GE-115`).
  - Added `fwidth`, `dpdx`, and `dpdy` screen-space derivative intrinsics (`GE-138`), `normalSpace: 'tangent' | 'world'` (`GE-137`), define-time CPU texture sampling (`GE-116`, shared `src/field/cpu-tex.mjs`), and fixed WebGL 2 `glFieldFs` normal-before-height-bump ordering + `FieldEvalInputs`/`VertexEvalInputs` type declarations (`GE-013`).
- **GPU Strand Surface Binding & Per-Strand / Per-CV Pigment (`GE-131`, `GE-132`, `GE-144`):**
  - Added GPU compute `surfaceBinding` (`cs_bind_strands`) attaching strand roots to deformed `preSkin` or rigid mesh triangles with zero-CPU-upload motion tracking and automatic `setPreSkin(true)` activation on skinned targets (`GE-131`).
  - Added per-strand (`strandMelanin`, `strandRedness`, `strandSeed`) and per-CV (`cvColors`, `cvMelanin`) pigment attributes (`GE-132`) plus exported `computeStrandAbsorption` from `@gelatin/engine/gpu` and full `StrandDesc` JSDoc (`GE-144`).
- **Telemetry, VRAM Ledger & Meshlet Hardening (`G-04`, `G-05`, `G-06`, `G-07`, `G-08`):**
  - **`G-04`:** Retired 3-slot timestamp ring `entry.mapping` synchronously inside `.then()`'s own `try/finally` and rejection handler (`0` dropped samples at queue depth 3) and added a 32-sample history ring.
  - **`G-05`:** Cached grouped `byLabel` snapshots in `src/gpu/vram-ledger.mjs` (version-invalidated, mutation-isolated) and added zero-VRAM-work `getTimings({ drain? })` on `WebGpuCinemaRenderer` and `ViewerHandle`.
  - **`G-06`:** Updated `attachMeshletRuntime().readStats()` to replay Pass 2 (`cs_hiz_retest_pass2`) when 2-pass Hi-Z is active, report `statsScope: 'full' | 'pass1'`, and invalidate static-camera cull caches on replay.
  - **`G-07` & `G-08`:** Wired `MeshletBuildOptions.targetReduction` (`0.25–0.75`, default `0.5`) end-to-end through `clod.mjs`, `meshlet-js.mjs`, `wasm/index.mjs`, `wasm/worker.mjs`, and `crates/gelatin-meshlet/src/lib.rs` (additive `set_target_reduction(f32)` preserving `WASM_ABI_VERSION = 7`; rebuilt `dist/kernels/meshlet.wasm` at `27.74 / 28 KB` Brotli), and aligned `types/meshlet.d.ts` comments with runtime limits (`maxTrisPerMeshlet` `16–124` default `64`, `maxLodLevels` cap `16` auto / `6` non-auto).
- **Live Hardware Verification (`RTX 3060`):** All 8 Wave B & Astra hardware probes (`test/wave-b-gpu-rtx.mjs`, `8/8 PASS`, `0` Dawn/GL errors), `19/19` `verify:gpu`, full CPU test suite, `21/21` Brotli budgets (`@gelatin/engine/meshlet` `54.82 / 55 KB`, `@gelatin/engine/gpu` `72.91 / 75 KB`, `@gelatin/engine` `189.92 / 190 KB`), `check:compat` (`0` breaks), `check:rules` (`0` breaks), `check:types` (`tsc@5`, `tsc@7`, `48` recipes), and `105/105` `gelatin-three-bridge` tests PASS.

## v1.6.1 — Real-GPU Verified Bug-Fix Release (Wave A)

- **Color Calibration, Tone Mapping & Unlit Parity (`GE-108` — WebGPU, WebGL 2, Software):**
  - Applied exact sRGB OETF (`linToSrgb`) on SDR swapchains for `toneMapping: 'none'` and `'pbr-neutral'` while keeping `'agx'` bit-identical and `'extended'` HDR linear (`u[99]` bit 22).
  - Bypassed camera exposure and vignette for `unlit: true` across direct, HDR, TAA, blended PBR/field, point-cloud, ribbon-line, WebGL 2, and CPU Software paths (via `-1.0` alpha sentinel in `rgba16float`), matching exact calibrated sRGB targets (`0.18` linear → `~118/255` under `'none'`, `~104/255` under `'pbr-neutral'`, `~127/255` under `'agx'`, exposure-invariant).
- **Multi-Group Materials, Custom Field Blending & Texture Budget Safety (`GE-109`, `GE-153`, `GE-135`, `GE-026`, `GE-054`):**
  - Fixed `scene.add(id, mesh, [matA, matB])` multi-material registration, `checkSceneKeys`, `findSolidContainingCamera`, and `scanScene` array material handling.
  - Fixed post-mount `setMaterialTextures`, `setUniform`, and `updateMaterial` across single-material and multi-group `MeshData.groups` sub-records (patching every wearer + scatter uniform group, migrating inheriting sub-records and external texture views on copy-on-write clone, and warning + returning `false` on undrawn base materials).
  - Routed `defineMaterial` meshes using custom `blending` (`'additive'`, `'premultiplied'`, `'multiply'`, `'subtractive'`, `'custom'`) or `depthTest: false` through their compiled field pipelines and `@group(2)` uniforms instead of falling back to generic flat pipelines.
  - Raised `buildGpuDeviceDesc` `maxSampledTexturesPerShaderStage` up to `32` when `!forceBaseline` (preserving strict `{}` under `forceBaseline: true`), unified external texture slot allocation (`resolveExtTexSpecs`) between pipeline and bind-group creation, cleanly rebuilt/evicted `@group(2)` on `LightExt`/Strand DOM toggles in any order, and added clear over-budget diagnostics.
- **Shadow Calibration, SSSS Accuracy & Crease Hygiene (`GE-117`, `GE-100`, `GE-048`, `GE-110`, `GE-146`, `GE-088`):**
  - Calibrated local shadow bias defaults (`4 mm` normal offset, `0.0003` NDC depth bias, tight `near = clamp(range * 0.004, 0.02, 0.25)`) eliminating centimeter-scale peter-panning, and added per-light `shadowNormalBias`, `shadowBias`, and `shadowNear` options on `LightDesc`.
  - Fixed `ssss: true` materials so legacy thickness-blind `G4_SSS` back-scatter is disabled on both plain and `defineMaterial({ sss, ssss: true })` surfaces (`windFlags.z` bit 6); occluded `g4_thinBack` by entry-side sun shadow, slot-0 DOM, LightExt, and up to 8 local lights while gating thick default meshes off thin transmission; upgraded `SSSS_BLUR_WGSL` with 2-sided `depthCreaseDot` + bilinear neighbor gating to eliminate 90° ridge bleed streaks.
  - Dirtied sun and local shadow caches on `preShadow` compute pass add/remove/clear; normalized `{ enabled: false }` options identically to `false` in `taau`/`xegtao`/`froxelFog` and separated `taaOn` vs `taauOn` in `viewer-io.mjs`.
- **Sub-Pixel Strand Coverage, Depth & MSAA Stability (`GE-129`, `GE-141`, `GE-142`, `GE-130`, `GE-143`):**
  - Preserved `curveRadii`/`rootRadius`/`tipRadius` across `updateStrands({ curvePositions })` updates without radii.
  - Added per-strand PCG hash + golden-ratio temporal stratification, un-widened centerline `wp` clip depth across strand/DOM/motion passes, hardware 4× MSAA `alphaToCoverageEnabled`, 1× non-temporal smooth blend, partition-of-unity 2-px triangle hat coverage kernel (`minW = max(radii.z, 2.0)`), `160.0` temporal TTL sentinel with non-ringing bilinear history in TAA/TAAU/SGSR2, and retained `r._strands` across `setMsaaCount` rebuilds.
- **WebGL 2 / Software Sampling, Field DAG Memoization, Geometry, Sim & Core Parity (`GE-101`, `GE-102`, `GE-134`, `GE-014`, `GE-120`, `GE-104`, `GE-149`, `GE-084`, `GE-099`, `GE-075`):**
  - Added `sampler2DArray` / `sampler3D` / `samplerCube` upload, binding, and budget checks in WebGL 2 (`GE-101`) and 4th layer/slice/cube coordinate forwarding in CPU Software (`GE-102`).
  - Added `WeakSet`/per-eval `Map` memoization to `hasVInput`, `evalExprCpuDual`, and `evalExprInterval` (`GE-134`, 30-deep DAGs in `~22 ms` vs exponential explosion) and guarded analytical `pos` height gradients against spatially varying non-`pos` inputs (`GE-014`).
  - Preserved `tangents` (with MikkTSpace/Lengyel fallback) and `groups` in `mergeMeshes` (`GE-120`).
  - Fixed `Float64` refit signature mismatch and pre-indexed `BVH_PSEUDO_CACHE` + zero-boxing `closestOnTriangleIndexed` (`GE-104`/`GE-149`, `201 → 8 B/call`), and switched XPBD TrimeshBVH collider sign/push-out to angle-weighted `pseudoNormal` (`GE-084`).
  - Preserved v1.6 non-negative integer and v1.5 string `sampleKeyed` streams bit-identically while fixing negative integer hash collisions via distinct domain tag (`0x1d`) and exporting `SAMPLE_KEYED_STREAM = 2` and `sampleKeyedPrehashed` (`GE-099`, pass `String(id)` for v1.5 string stream compatibility); added total cold-boot rows to `scripts/build-bundle.mjs` (`GE-075`).
- **Live Hardware Verification (`RTX 3060`):** All 9 dedicated Wave A real-GPU pixel probes (`test/wave-a-gpu-rtx.mjs`, `9/9 PASS`, `0` Dawn/GL errors), `19/19` `verify:gpu`, `1,400/1,400` CPU tests, `21/21` Brotli budgets, and `105/105` `gelatin-three-bridge` tests PASS.

## v1.6.0 — Per-Light Strand DOM, Cross-Backend Portrait Parity, VRAM Ledger & SemVer Guardrails

- **Per-Light 4-Layer Strand DOM, `vertexScalar`, SSSS & Pre-Skin Hardening (`src/gpu/`, `src/field/`, `types/gpu.d.ts`):**
  - **4-Light `2d-array` Strand DOM & Generic Per-Light Visibility Receiver (`src/gpu/strands.mjs`, `src/gpu/pbr-include.mjs`):** Generalized strand Deep Opacity Maps from sun-only to a 4-light `2d-array` atlas (slot 0 = sun, slots 1–3 = top shadow-casting local lights) with `0` extra sampled texture bindings (strictly `<= 16` textures & `<= 8` storage buffers under baseline WebGPU 1.0 + `forceBaseline` Policy R1 twins), explicit missing-anchor warnings, held-strand zero-velocity sync (eliminating TAAU ghosting), `r._aside` mirror/probe uniform sync, and `0.002` thin-strand coverage floor.
  - **Per-Material SSSS, Normal-Aware Bilateral, Thin-Tissue Transmission & MSAA Stencil (`src/gpu/ssss.mjs`, `src/gpu/hdr-frame.mjs`):** Packed exact per-material `(ssssRadius, ssssStrength)` into `rt.ssssDiff.a`, added view-space geometric-normal bilateral edge stopping (`0` extra MRT target) + backlit thin-tissue transmission, and added a 4× MSAA `depthCompare: 'equal'` stencil mark pass so occluded skin cannot bleed through foreground geometry.
  - **Pre-Skin & Validation Hardening (`src/gpu/pre-skin.mjs`, `src/gpu/pre-skin-csr.mjs`, `src/gpu/live-scene.mjs`, `src/gpu/gpu-scene.mjs`, `src/gpu/index.mjs`):** Added per-frame `dispatched: boolean` to `PreSkinSlotInfo`, exposed `outCur` `norm.w` as `FieldGraph` `vertexScalar` (`f32`) across WebGPU/SSSS/WebGL 2/Software, enforced strict `RangeError` bounds/power-of-two checks in `alignedStorageSlice`/`computeAlignedSlice`, validated CSR `skinOffsets` & positive-weight 4-weight `JOINTS_0` IDs consistently with WebGL 2, skipped redundant `shadowVersion++` on unchanged held poses, queued pre-boot `resetHistory(id?)` calls, and warned once on supplied `MorphTarget.tangents`.
  - **PBR Flags & Debug Views (`src/core/material.mjs`, `src/core/environment.mjs`, `src/gpu/`, `src/viewer/`):** Added optional `geometricAA?: boolean` and `clearcoatMode?: 'layered' | 'additive'` across WebGPU/WebGL 2/Software, added `'diffuse'`, `'specular'`, and `'motion'` AOV modes, and exposed `stencilView` & `ssssDiffuseView` on `FrameGraphTargets`.
- **Cross-Backend Portrait Parity, Viewer/Core/Sim/Anim/Geom/glTF Upgrades (`src/viewer/`, `src/core/`, `src/sim/`, `src/anim/`, `src/geom/`, `src/gltf/`):**
  - **Viewer Bundle Slimming & Fixes:** Moved cold viewer helpers into lazy `viewer-io.mjs`, reclaiming `>6 KB` eager Brotli headroom (`@gelatin/engine` `183.66 / 190 KB`, `/viewer` `11.61 / 24 KB`, 1-ball WebGPU `79.00 / 95 KB`), normalized `viewer.setTAAU()` payload/state sync, and fixed `resetHistory(): boolean` typing.
  - **WebGL 2 & Software Tier-1 Parity:** Aligned `(0, 0, 1)` zero-normal fallback across WebGPU/WebGL 2/Software; wired `tangent`/`uv1`/`localPos`/`vertexScalar`, CPU texture sampling, deformed tangents, height bump, Charlie sheen, and all PR 0.4A field channels into `renderSoftware` & WebGL 2 `glFieldFs` (plus WebGL 2 external `defineMaterial` textures); exposed optional `updateMeshVertices(..., { cpuSkinned })` to prevent double-skinning on WebGL 2; bounds-checked & unified `MeshData.groups` expansion.
  - **Core, Sim, Anim, Geom & glTF:** Added zero-alloc numeric fast path in `sampleKeyed` + `hashKeyId`, `ENGINE_VERSION` / `getBuildInfo()`, `refitTrimeshBVH(rawMesh)` + stale-cache auto-refit + Bærentzen-Aanæs angle-weighted `closestPoint().pseudoNormal`, public `walkBVH`, general-axis `quatSwingTwist`, CSR `>4`-weight CPU `skinVerticesLBS`/`skinVerticesDualQuat`, public `triangulateContours`, `geom.validate(mesh, { weldPositions, weldEps })`, glTF `mesh.extras.targetNames` round-trip + glTF 2.0 `accessor.sparse` morph export (`sparseMorphs: true`), `openChrome({ requireHardware })` + `SOFTWARE_ADAPTER_RE`, `./frames` & `./stats` subpath exports (`25` total), and full bidirectional `NOTICE` hash/PRNG constant auditing.
- **WebGPU Device VRAM Ledger & Slab Compaction (`src/gpu/vram-ledger.mjs`, `src/gpu/renderer-ops.mjs`, `src/viewer/viewer-io.mjs`, `scripts/chrome.mjs`):**
  - Added opt-in device-level WebGPU allocation ledger (`trackVram: true`, `vramLedger` on `getTelemetry()`, and `installGpuVramLedger` / `getGpuVramLedger` / `estimateTextureBytes` on `@gelatin/engine/testing`).
  - Added explicit `viewer.compactMemory()` / `renderer.compactMemory()` and automatic hysteresis compaction after `viewer.remove()` when `>= 2 MB` geometry slabs drop below `25%` occupancy, verified with a live RTX 3060 VRAM ceiling & leak canary (`Test 13` in `verify:gpu`).
- **Runtime MSAA, Shared Frame Completion, 3-Slot GPU Timestamp Ring & HDR VRAM Leak Fix (`src/gpu/`, `src/viewer/viewer-io.mjs`, `src/meshlet/stream.mjs`):**
  - **Destroyed Stale Swap-Format MSAA Target on HDR Transition (`src/gpu/renderer.mjs`):** Freed `rt.sm` (`31.64 MiB` at 1080p / `126.56 MiB` at 4K) as soon as HDR `rt.h` and the composite pipeline become active, eliminating unnecessary VRAM retention until resize.
  - **Public Runtime MSAA Setter (`setMsaaCount(1 | 4)`) & Shared Completion Promise (`getLastSubmissionPromise()`):** Exposed public `setMsaaCount` on `WebGpuCinemaRenderer` and `ViewerHandle` (disabling incompatible TAA when switching to 4×, rebuilding targets/custom passes, and preserving the timestamp profiler) plus `getLastSubmissionPromise()` so pacing/benchmark loops share the renderer's per-frame `queue.onSubmittedWorkDone()` promise.
  - **3-Slot Ring Timestamp Profiler with Custom Pass Coverage (`src/gpu/renderer-ops.mjs`):** Upgraded `timestampQueries: true` to a 3-slot async readback ring covering both built-in and custom `preShadow`/`preOpaque`/`postOpaque`/`postProcess` passes (`passTimingsMs.custom`, `ctx.acquireTimestampWrites()`, `ctx.acquireTimestampSlot()`), exposing `gpuFrameSpanMs`, `gpuSampleFrameId`, and `gpuDroppedSamples` on `getTelemetry()`.
  - **Vite Bundler Cleanliness & `whenReady()` Hardening:** Added `/* @vite-ignore */` indirection to `node:zlib` in `src/meshlet/stream.mjs`, awaited lazy `ribbon-lines`/`point-cloud` loaders inside `whenReady()`, and accelerated `bytesToHex` (`stableStringify` on `Float32Array(200k)`: `150 ms -> 1.1 ms`).
- **Automated SemVer Backwards-Compatibility & Hygiene Guardrails (`scripts/check-compat.mjs`, `scripts/api-surface.json`, `scripts/check-rules.mjs`):**
  - Added `npm run check:compat` (enforced in `.githooks/pre-push` and GitHub Actions CI) locking all `24` `package.json` subpaths, runtime exports (`+ typeof`), public TypeScript declaration symbols & interface/class member contracts (including optional-to-required and new-required-input-property breaks), `WASM_ABI_VERSION`, `G4PACK_MAGIC`/`G4PACK_VERSION`, `IMPOSTOR_MAGIC`, and `CHANGELOG.md` coverage.
  - Added `workerSafe` (worker-safe packages cannot import `gpu`/`viewer`) and `docPaths` (cited repo paths in root docs must exist) checks to `scripts/check-rules.mjs`, plus `.github/dependabot.yml` and `.github/PULL_REQUEST_TEMPLATE.md`.

## v1.5.0 — Dynamic Primitives, Render States, Media/Cookies/Mirrors, Pro Tier & Pre-Skin/SSSS Character Pipeline

- **Strand Rendering, 4-Layer Deep Opacity Maps & Zero-Workaround Cross-Backend Polish (`src/gpu/strands.mjs`, `src/gpu/`, `src/field/`, `src/sim/bvh.mjs`, `src/viewer/`, `NOTICE`):**
  - **Lazy Strand Renderer & 4-Layer DOM (`addStrands`/`updateStrands`/`removeStrands`/`setStrandBuffers`):** Added lazy `src/gpu/strands.mjs` (0 B in boot bundles) with energy-conserving Marschner strand BSDF, root-joint/GPU-compute buffer tracking + motion vectors, and 4-layer Deep Opacity Maps wired into a generic `@group(3)` sun-visibility receiver across PBR and `defineMaterial` receivers (with `_sunVisActive` encoded in pipeline cache keys for zero-race `removeStrands -> addStrands` toggles).
  - **Skinned/Field WBOIT, `defineMaterial({ normal })` & Per-Pixel SSSS:** Added `WBOIT_SKINNED_WGSL` + `defineMaterial` WBOIT (`softTips`), tangent-space `defineMaterial({ normal })` perturbation matching across WebGPU, WebGL 2, and Software CPU, and per-pixel `sss` radius modulation in Jimenez SSSS.
  - **Unified Multi-Material `groups` Picking, Viewer Forwarding & Sim/GPU Hardening:** Enabled single-slab `MeshData.groups` + per-group `pickId` parity across WebGPU, WebGL 2, and Software; forwarded `viewer.setPreSkin`, `setTAAU`, `resetHistory(id?)`, and strand methods; added WebGL 2 cofactor normal matrices, tangent transform, dynamic `glFieldFs` struct parsing, and strict CSR joint validation; added `refitTrimeshBVH` + alloc-free `closestPoint(..., out)` in `@gelatin/engine/sim`, exported `PRE_SKIN_LAYOUT` & `alignedStorageSlice` on `@gelatin/engine/gpu`, fixed `samplePathFrames` types, added CRC-32 & PR 0.5 attributions to `NOTICE`, and added held-pose skinned sun-shadow caching (0 shadow passes on static poses).
  - **Cross-Device Hardware Verification:** Verified **0 engine/WGSL/GLSL errors across 15 hardware platforms** (Local RTX 3060 `40/40` checks + 10-device expanded BrowserStack Web matrix spanning Apple Metal-3, Firefox Gecko `wgpu`/Naga, Google Pixel 9 ARM Mali Valhall, Galaxy S25 Adreno 830, OnePlus 13R Adreno 750, Safari 26.4/18.4, Edge, Galaxy S22, iPhone 13/16 Pro Max, iPad Pro 2025, and Software CPU fallback).
- **Core Hashing, Extensible IR, Attribution & Cross-Backend Deformation (`NOTICE`, `src/core/`, `src/ir/`, `src/gltf/`, `src/viewer/`):**
  - **Public Deterministic Hashing & Clean `NOTICE` Attribution:** Exported `sampleKeyed(seed, feature, id, component)`, `canonicalBinaryHash(bytes)`, `canonicalJsonHash`, `hashString`, and `stableStringify` from `@gelatin/engine/core` (`src/core/public.mjs`), and updated `NOTICE` to separate algorithm/format-compatible implementations from clean-room specs/papers and attribute FNV-1a, Mulberry32, cyrb53/fmix32, and Wellons `lowbias32`.
  - **Extensible JSON IR (`@gelatin/engine/ir`):** Added `registerGenerator`, `unregisterGenerator`, and `hasGenerator` supporting single-mesh or multi-object skinned generator bundles plus skinned/CSR/group/tangent `raw` mesh properties.
  - **glTF `JOINTS_1`/`WEIGHTS_1` & Cross-Backend Skinning/Morphs:** Added 8-weight (`JOINTS_1`/`WEIGHTS_1`) glTF import/export (`src/gltf/`), WebGL 2 multi-row joint textures (`>256` bones) + `>4`-weight/sparse-morph CPU fallback (`src/viewer/webgl2.mjs`), and full dense/sparse-CSR morph + variable-weight skin evaluation in `renderSoftware` / `startFallback` (`src/viewer/software.mjs`).
- **Pre-Skinning Compute Pipeline, Portrait `defineMaterial` & Lazy Stencil-Masked MRT SSSS (`src/gpu/`, `src/field/`):**
  - **Ping-Pong `PreSkinSystem` & `PassContext` Hook:** Fixed `prevPosBuf` `GPUBufferUsage.VERTEX` + `motionActive` propagation, upgraded `PreSkinSystem` to 2×48 B stable `RangeAllocator` ping-pong buffers with deformed Gram-Schmidt `worldTan` at loc 6, deduplicated `MeshData.groups` dispatches, wired `defineMaterial` + `stencil`/custom states onto pre-skinned draws, added lazy CSR variable-weight (`4/8/12+`) & sparse (`>8` target) compute skinning (`src/gpu/pre-skin-csr.mjs`) with `128 MiB` baseline binding slicing, deferred post-submit buffer retirement, and exposed `ctx.preSkinOut` (`slotOf(id)`, `buf`, `prevBuf`, `generation`), `ctx.preSkinOutBuf`, and `ctx.invalidateShadows()` on `preShadow` compute passes.
  - **Portrait `defineMaterial` & Jimenez SSSS (`src/gpu/ssss.mjs`):** Added `tangent`, `uv1`, and `localPos` inputs plus `clearcoatRoughness`, `specular`, `sheenColor`, `sheenRoughness`, and `sss` outputs to `defineMaterial()`, and added opt-in lazy stencil-masked MRT diffuse/specular split + 2-pass bilateral Jimenez SSSS (`ssss: true`, `0` cost when off).
- **Dynamic Primitives, Render States, Stencil, MRT, Cubemaps & BPCEM Probes (`src/gpu/`, `src/field/`, `src/viewer/`):**
  - Added in-place `updateMeshVertices` partial GPU slab streaming (with `motionActive` velocity snapshots), lazy `PointCloudDrawer` + instanced `SpriteDrawer` (`src/gpu/point-cloud.mjs`), upgraded capsule-SDF `RibbonLineDrawer` (`>64` slots, `extraBuffer`, dashes, `worldUnits`, unique-edge `wireframe`), `GPURenderBundle` draw-list isolation, full `r32uint` picking for points/sprites/lines, per-material `depthTest`/`depthWrite`/`colorWrite`/`blending`/`blend`/Reversed-Z `polygonOffset`/`clipPlanes`/opt-in `depth24plus-stencil8` (with 4× MSAA `rt.td` sparse bit-plane resolve), `'2d-array'`/`'3d'` `uploadTexture` + Field DSL layer sampling, 1–8 target MRT `renderToTexture`, 6-face right-handed `renderToCubemap` + FIS PMREM + L2 SH (`src/gpu/cubemap-probes.mjs`), and live BPCEM `setReflectionProbes` / `bakeReflectionProbes`.
- **Media, Layers, Multi-Material Groups, Cookies/IES, Planar Mirrors, Splines/Trails, Text/Gizmo/Selection & Pro Tier (`src/gpu/`, `src/viewer/`, `src/geom/`, `src/fx/trail.mjs`, `src/world/terrain-cdlod.mjs`, `src/bake/impostor.mjs`, `src/anim/graph.mjs`):**
  - Added zero-copy Video/Canvas `createExternalTexture` + in-place `updateTexture` (`src/gpu/video-textures.mjs`), scene-wide `renderOrder` & 32-bit `layerMask` (objects/cameras/lights/shadows/pick/Sim BVH), shared-slab multi-material `groups` + UV2 `lightmapTexture`, unified `@group(3)` Light Cookies & IESNA LM-63 profiles (`src/gpu/light-cookies.mjs`), gimbal-lock-free Planar Mirrors (`src/gpu/planar-mirror.mjs`), 3D RMF Splines (`createSpline`, `catmullRomSpline`, `cubicBezierSpline`, `nurbsSpline`, `tubeFromCurve`), `@gelatin/engine/fx/trail` `createRibbonTrail`, MSDF Unicode `addText`, `TransformGizmo`, JFA `setSelection`, `@gelatin/engine/world/terrain` GPU CDLOD terrain, `@gelatin/engine/bake` MRT Octahedral Impostor Baker, and `@gelatin/engine/anim/graph` 1D/2D Blend Trees + Humanoid Retargeting (`23` subpath exports).
- **WebGPU Rendering, Memory, Telemetry & Worker Pool Hardening (`src/gpu/`, `src/viewer/`, `src/sim/`, `src/anim/`, `src/world/`, `src/fx/`, `src/wasm/`, `src/gltf/`):**
  - **Native Block-Compressed KTX2 Material Textures:** Standalone `.ktx2` files (BasisU/UASTC/ETC1S) upload directly into native GPU compressed 2D texture arrays (`BC7`, `BC5`, `BC3`, `BC1`, `ETC2`, `ASTC`) with zero uncompressed RGBA expansion when supported, layer-by-layer streaming staging teardown, Castano cutout mip alpha-coverage preservation, and `alphaToCoverageEnabled` on cutout direct pipelines when `msaa > 1`.
  - **Leaner Frame Graph & Zero-Realloc Viewport DRS:** Lazy `oc` / `od` render-target allocation (skipping unused opaque color copies), `r8unorm` half-res SSAO when `ssgi: false`, fused `taaComp` composite pass, and zero-reallocation viewport sub-rect DRS (`renderer.setDrsScale(scale)`, `getDrsScale()`, `drsScale`).
  - **Shadow Culling, Static Local Shadow Caching & DDGI TLAS Refit:** Per-cascade sun CSM ortho frustum culling, fixed `shadowBounds` + `shadowAutoUpdate: false` + `invalidateSunShadow()`, per-face/spot local shadow frustum culling & caching, and incremental DDGI TLAS refit (`0` BLAS rebuilds on transform/RTE updates).
  - **GPU Buffers, Crowd Skinning, PreSkin, Subgroups & Telemetry:** 64-slot dirty-page coalescing `Mirror` with `uploadBytesLastFrame`/`uploadBytesTotal`, companion `uint16` index buffers for `< 65,536`-vertex meshes, crowd-instanced skinned batches, live `PreSkinSystem` (`setPreSkin(true)`), feature-gated `enable subgroups;` GPU culling compaction, bank-conflict-free padded `wgScan` (`idx + (idx >> 5u)`), opt-in hardware `timestampQueries: true` (`gpuFrameMs` & `passTimingsMs`), and 6-category `vramBreakdownMB`.
  - **Live Lazy World & Post Subsystems (Zero-Cost When Off):** Wired `setAutoExposure`, `setFroxelFog`, `setXeGTAO`, `setTAAU` (releasing `rt.mv` cleanly on disable), `setDoF`, `setStyle`, `setDecals`, `setAreaLights`, `setVsm` (with 2-slot async readback ring and duplicate-CSM skip), and `setRvt` live into the WebGPU render graph with `resetTAA()` temporal history resets, TDR recovery replay, and honest `capabilities()`.
- **Viewer, Simulation, Animation, Streaming, Particles & Worker Pool (`src/viewer/`, `src/sim/`, `src/anim/`, `src/world/`, `src/fx/`, `src/wasm/`, `src/gltf/`):**
  - **True Idle `rAF` Halt & Fixed DRS Signal:** `continuous: false` halts `requestAnimationFrame` at `0` callbacks/sec when idle and wakes cleanly on input, edits, resize, or `visibilitychange`; DRS measures real draw/GPU duration, protects 30 Hz Low Power vsync locks, and uses `setDrsScale()` without canvas reallocation.
  - **Zero-Alloc Hot Paths & 10,000 km Physics:** Cached/scratch `OrbitCameraController.getCameraState()`, flat typed-array `syncToScene()` slabs, `PhysicsSector64` origin rebasing (`floatingOrigin: true` / `rebaseOrigin()`) across both `SpatialWorld` and Rapier worlds, and batched `raycastBatch(origins, dirs, maxDist, mask)`.
  - **Animation LOD, Predictive Streaming & Particle Culling:** Frustum visibility, distance update-rate LOD, and idle sleeping skip in `createAnimationMixer`; frustum-prioritized & velocity look-ahead preloading in `WorldStreamer`; conservative bounding-sphere frustum culling (`frustumCull`, `boundsRadius`) in `createParticleSystem`.
  - **Persistent Cancellable Transferable Worker Pool & Bench Tooling:** Persistent `createWorkerPool` (`AbortSignal`, priority, timeout, crash/CSP inline fallback) backing `buildMeshletDagWorker` and `transcodeKtx2Async`, light-ortho meshlet shadow LOD, plus `bench/visual-metrics.mjs` MS-SSIM/16×16 tile-min parity, `--prod` minified bundles, and git/CLI provenance in `scripts/bench-gpu-vs-three.mjs`.

## v1.4.0 — Huge Worlds, Bleeding-Edge WebGPU Rendering & Photographic Camera / SDF Upgrades

- **6 Huge Worlds & Bleeding-Edge Rendering Pillars (`src/world/`, `src/core/floating-origin.mjs`, `src/gpu/`, `src/meshlet/`, `src/field/`):**
  - **Hybrid Compute SW + HW VisBuffer (`swRaster: 'auto'`):** Splits micro-triangles (`< 24 px` desktop / `< 8 px` mobile TBDR) into a Dawn/Naga-legal compute software depth rasterizer while routing larger clusters to hardware raster, paired with **`OutOfCoreDagStreamer`** (`DualSlabAllocator` + crack-free DAG cut evaluation) for out-of-core Cluster-LOD streaming.
  - **6-Level Virtual Shadow Maps (`shadows: 'vsm'`, `viewer.setVsm()`):** Clipmap VSM page pool (`VsmPagePool`) with GPU depth feedback and sub-page rasterization.
  - **Procedural Runtime Virtual Texturing (`rvt: true`, `viewer.setRvt()`):** Feedback-driven procedural terrain/surface tile baking (`RuntimeVirtualTextureSystem`) on demand.
  - **64-Bit Floating Origin, World Streaming & Orbital Atmosphere (`FloatingOrigin64`, `createWorldStreamer`, `atmosphere: 'planet'`, `viewer.setPlanetAtmosphere()`):** Sector-quantized `256 m` Float64 RTE coordinates with `< 1e-4 px` TAA reprojection across sector jumps at `10,000+ km`, `PhysicsSector64`, `SpatialAudioOrigin64`, ring-based chunk streaming, and Hillaire (2020) multi-scattering planetary atmosphere seamless from `0 m` sea level to `500 km` LEO orbit.
  - **2-Cascade Toroidal DDGI & Programmable Vertex FieldGraph (`gi: 'ddgi'`, `viewer.setGI('ddgi')`, `defineMaterial()`):** Fixed-budget `24 m` indoor + `160 m` outdoor toroidal probe cascades with CWBVH ray tracing, probe relocation, and Fibonacci rotation parity, plus programmable `FieldGraph` vertex control flow (`Var`, `If`/`Else`, TDR-bounded `Loop`, `positionOffset`, and auto-AD `vertexNormal`) across `pbr`/`depth`/`vsm`/`pick`/`visbuffer` passes.
  - **Lazy `@gelatin/engine/world` (19th Subpath Export):** Zero-cost when unused (`0 KB` added to minimal renders; `47.09 KB` Brotli when imported directly).
- **Photographic Camera, IR Generator Parity & SDF Primitives (`src/core/math.mjs`, `src/viewer/`, `src/gpu/`, `src/ir/`, `src/geom/sdf-ops.mjs`, `crates/gelatin-solid/`):**
  - **Off-Axis Photographic Camera:** Added `principalOffset: [ox, oy]` and right-handed `roll` (radians) across `mat4`, `OrbitCameraController`, IR cameras, WebGPU, WebGL 2, and `renderSoftware`.
  - **IR Generator Parity:** Exposed `sweep`, `panel`, `convexHull3D`, `bevelBox` `omitFaces` & `uvMode`, and `maxSdfResolution: 192` in the JSON IR scene compiler.
  - **Extended CSG / SDF Ops & `WASM_ABI_VERSION = 7`:** Added `ellipsoid`, `cappedCone`, `roundBox`, `mirror`, and `shell` in both `sdfFromOps` (JS) and `crates/gelatin-solid` (`solid.wasm`, `10.36 KB` Brotli).
- **Verified Local & Cross-Device Release Gate:**
  - **CPU & Bundling (`6/6` `pre-push-check`, `npm run test:pack` PASS):** `1136/1136` WASM + `1129/1129` pure-JS tests, `tsc@5` + `tsc@7` + doc recipe typechecks, `21/21` Brotli budgets (`93.28 KB` WebGPU, `78.84 KB` WebGL 2, `30.09 KB` first download, `47.09 KB` `@gelatin/engine/world`, `10.36 KB` `solid.wasm`, `27.69 KB` `meshlet.wasm`), and isolated external Node ESM + Vite `build`/`dev` tarball verification.
  - **GPU Verification (`0` errors):** `18/18` `verify:gpu`, `69/69` `C-01` RTX 3060, `69/69` `C-02` SwiftShader, and `51/51` `C-03` WebGL 2.
  - **BrowserStack 4-Device Real-Hardware Gate (`4/4` PASS, `0` errors, `0` GL errors):** Verified KHR showcase, off-axis `principalOffset` + `roll` (WebGPU & WebGL 2), `FloatingOrigin64` at `10,000,000 m` + `256 m` sector jump, `FieldGraph` vertex displacement (`Var`/`If`/`Loop`/`positionOffset`), `atmosphere: 'planet'`, and `gi: 'ddgi'` across Samsung Galaxy S25 Adreno 830 (`333.3 FPS` showcase, `0.00` WebGPU luma delta vs M1), Apple M1 Firefox 162 Naga (`150.0 FPS` showcase), iPhone 15 Pro Max iOS 26 Safari, and macOS Tahoe Safari 26.4.

## v1.3.0 — 4-Pillar Hardening: Offline Naga WGSL Validation, 49/49 Khronos glTF Parity, Chaos Resilience & Cold-Start DX

- **Offline Rust `naga 31.0.1` WGSL Validation & Cross-Backend Compliance (`src/field/`, `src/gpu/`, `src/viewer/webgl2.mjs`):**
  - Validated all `1,863` WebGPU WGSL shader variants offline through Rust `naga 31.0.1` (`1,863/1,863` PASS, `0` errors), fixing Firefox Naga `defineMaterial()` analytical height-gradient compilation crashes, `ComputeGraph` `i32::MIN` and `bool` storage-buffer legality, and WebGL 2 `const` uniform/expression splitting across Safari, Firefox, and Adreno.
- **49/49 Official Khronos `glTF-Sample-Assets` Parity on WebGPU & WebGL 2 (`src/gltf/`, `src/core/material.mjs`, `src/gpu/`, `src/viewer/webgl2.mjs`, `src/anim/`):**
  - Added full runtime **`KHR_animation_pointer`** evaluation (materials, all 13 texture-slot `KHR_texture_transform` channels, lights, and `KHR_node_visibility`), world-scaled Beer-Lambert **`KHR_materials_volume`** thickness/attenuation, Charlie **`KHR_materials_sheen`**, Belcour-Barla **`KHR_materials_iridescence`**, per-slot **`KHR_texture_transform`**, **`anisotropyTexture`**, vertex `TANGENT` `.w` handedness, spec-legal HDR `specularColor`, 1-bit `G4_KHR_EXT` WGSL dead-stripping, and early `alphaCutoff` discard.
  - Verified **`49/49` WebGPU PASS (`12/12` animated, `0` errors)** and **`49/49` WebGL 2 PASS (`12/12` animated, `0` GL errors)**.
- **Chaos, Leak, Device-Loss & React 19 `StrictMode` Resilience (`src/gpu/`, `src/viewer/`, `src/react/`):**
  - Fixed split-pane scissor clamping, `4× MSAA → TAA` depth texture rebuild ordering, WebGL 2 `_copyBg()` texture-unit binding (`0x502`/`0x501`), `onDeviceLostPermanent` + `OrbitCameraController` fallback re-attach, silent `AbortSignal` teardown, and SwiftShader `two_views` synchronous pipeline fallback (`src/gpu/hdr-frame.mjs`).
- **Cold-Start DX, Particles & Documentation (`src/core/`, `src/anim/`, `src/geom/`, `src/fx/`, `src/agent/`, `scripts/chrome.mjs`, `llms-cookbook.txt`):**
  - Added `scene.addSkin()`, automatic procedural `morphWeights` upload in `createAnimationMixer()`, morph-target preservation in `geom.mergeMeshes()`, real `rain`, `snow`, `embers`, and `dust` GPU particle presets, `openChrome({ dpr })`, fixed `lintScene()`, and cookbook Recipes 36 & 37.
- **Verified Benchmarks & Cross-Device Release Gate:**
  - **Local Release & GPU Suite (`6/6` PASS, `0` errors):** `pre-push-check` `6/6` (`1060/1060` WASM + `1053/1053` pure-JS, `tsc@5`+`tsc@7`+`45` doc recipes, `20/20` bundle gates: `92.89 KB` WebGPU, `77.79 KB` WebGL 2, `29.36 KB` first, `27.69 KB` `meshlet.wasm`), `verify:gpu` `18/18`, `C-01` RTX 3060 `69/69`, `C-02` SwiftShader `69/69`, and `C-03` WebGL 2 `51/51`.
  - **BrowserStack 4-Device Real-Hardware Gate (`4/4` PASS, `0` errors, `0` GL errors):** Verified Charlie sheen, Belcour-Barla iridescence, amber glass `_copyBg()`, `defineMaterial` analytical height gradient, and 3-cascade `256²` iFFT ocean across Samsung Galaxy S25 Adreno 830 (`377.4 FPS` KHR+field showcase, `194.5 FPS` iFFT ocean), Apple M1 Firefox 162 Naga (`200 FPS` WebGPU showcase, `118.8 FPS` iFFT ocean, `0.00` mean-luma diff vs Adreno), macOS Tahoe Safari 26.4 Metal, and iPhone 15 Pro Max iOS 26 Safari Mobile Metal.

## v1.2.0 — 3-Cascade GPU iFFT Ocean, Cinema Render Graph Speedups, Watertight CLOD & DX Polish

- **3-Cascade GPU iFFT Ocean & Shoreline Suite (`src/gpu/ocean-ifft.mjs`, `src/geom/ocean-grid.mjs`, `src/geom/shapes.mjs`):**
  - Added `viewer.setOceanIfft()`, `viewer.bakeShoreBathymetry()`, `viewer.getOceanDebugViews()`, and `oceanClipmapGrid` (`geom.oceanClipmapGrid`) for horizon-spanning open ocean and coastal scenes.
  - Built 3-cascade `256²` Radix-4 LDS `pack2x16float` Stockham GPU iFFT wave synthesis, `128²` hardware projected underwater caustics, shore bathymetry breaking surf & shallow-water refraction, and underwater Snell's Window + volumetric god-rays.
- **WebGPU Cinema Render Graph & Lighting (`src/gpu/`, `src/meshlet/visbuffer.mjs`):**
  - **1-Pass 3-Level Compute Bloom:** Merged bloom extraction + mip pyramid into a single compute dispatch.
  - **VisBuffer Early-Z & Steady-Camera Cull Cache:** Hardware Early-Z sky rejection, steady-camera cluster cull reuse, and `setAOVMode()` inspection across VisBuffer paths.
  - **Clustered Lighting & PBR Energy Conservation:** `16×9×32` `wgSp[64]` `BrdfPrep` Z-prepass clustered lights (up to 256 dynamic lights), grazing-angle multi-scatter IBL energy conservation (`0.0` white-furnace diff on `hdri_white_furnace`), radiometric Karis softboxes, bilateral denoised SSR, and zero-recompile `setHDRI()`.
- **Watertight CLOD Meshlets & Auto WASM (`crates/gelatin-meshlet`, `src/meshlet/`, `src/wasm/`):**
  - Fixed coarse-LOD spikes with paired UV-seam watertight CLOD simplification, added inner-BVH Hi-Z occlusion culling and non-uniform cone culling, automatic `meshlet.wasm` loading, `autoLodLevels`, `stats.buildBackend`, `stats.lod0Tris`, and `computeSurfaceDerivativesWasm`.
- **Time-of-Day, Camera Flight, Materials, Particles & DX (`src/core/`, `src/viewer/`, `src/fx/`, `src/geom/`):**
  - Added `environmentAtTimeOfDay`, `lerpEnvironment`, and `viewer.setTimeOfDay()` with physically calibrated atmospheric fog densities (`0.0005`–`0.0010`).
  - Added `viewer.flyTo()` smooth cancellable camera flight, `viewer.setShadows()`, `viewer.setAutoRender()`, root `createProceduralStudioHDRI` export, `extrude` / `geom.extrude` alias, `anisoMode: 'straight' | 'linear' | 'tangential'`, and `environment.backgroundColor`.
  - Added `mist` and `marineSnow` GPU particle presets and smooth camera-near particle fade (`nearFadeStart` / `nearFadeEnd`).
- **WebGL 2 Root Speedups (`src/viewer/webgl2.mjs`):**
  - Precomputed CPU sky irradiance lobes (`evalAtmoCpu`) removing per-pixel `atmo()`/`sky()` in `FS_PLAIN`, 4-tap rotated-grid PCF shadows, post-opaque early-Z sky pass, persistent cross-frame GL state cache, and flat-slab `updatePositions()`.
- **Verified Benchmarks & Cross-Device Release Gate:**
  - **RTX 3060 & Cross-Backend Suite:** `69/69` RTX 3060, `69/69` SwiftShader, `51/51` WebGL 2 shared tests, and `18/18` pixel verification gates PASS.
  - **BrowserStack 4-Device Real-Hardware Gate (`4/4 PASS`, `0` errors):** Samsung Galaxy S25 Adreno 830 (`197.4 FPS` 3-cascade `256²` iFFT ocean, 10.1M CLOD), Apple M1 Firefox 162 Naga (`148.5 FPS` iFFT ocean, 10.1M CLOD), macOS Tahoe Safari 26.4 & iPhone 15 Pro Max iOS 26 Safari WebGL 2.

## v1.1.1 — Cross-Device BrowserStack Fixes (WebGL 2 Glass, Firefox Naga WebGPU Meshlets, CWBVH Rays)

- **WebGL 2 Glass Shader (`src/viewer/webgl2.mjs`):** Renamed local half-vector `H` -> `Hv` in `FS_GLASS`'s `env()` so it no longer shadows uniform `vec4 H[10]`, fixing GLSL 300 es glass compilation across Safari (macOS & iOS), Firefox, and Android Chrome.
- **Firefox / Rust `wgpu` Naga WGSL 1.0 Compliance (`src/meshlet/index.mjs`, `src/meshlet/visbuffer.mjs`, `src/gpu/gi-probes.mjs`, `src/gpu/ltc-decals.mjs`):** Replaced runtime-sized `ptr<storage, array<...>, read>` function parameters (`qPullVert`, `readQuantVert`, `readMat4x3Pos`, `readMat4x3Norm`, `readAssetQuantBounds`, `ddgi_sample_irradiance`, `evalClusteredDecals`) with direct module-scope storage buffer reads so CLOD meshlets and Direct VisBuffer validate cleanly on Firefox/wgpu Naga as well as Chrome/Dawn Tint.
- **CWBVH Exact Axis-Aligned Ray Fix (`crates/gelatin-bvh/src/lib.rs`, `src/wasm/bvh-js.mjs`):** Fixed IEEE-754 `0 * Infinity = NaN` child AABB slab misses on exact axis-aligned rays passing through child bounds (matching WASM and JS parity).

## v1.1.0 — CI, Packaging, Security, API Honesty & RTX 3060 Performance Sweep

- **Versioning:** Aligned `package.json` `"version"` to `"1.1.0"` (read dynamically by `gelatin.mjs` and `src/agent/mcp.mjs`).
- **CI & External Bundler Proof:**
  - Added `scripts/test-consumer-pack.mjs` (`npm run test:pack`) verifying `npm pack`, `prepack` (`--require-wasm`), external Node ESM + 5-kernel WASM loading, real `vite build` `.wasm` asset emission, and real `vite dev` resolution.
  - Added pure-JS missing-WASM guards for zero-Rust fresh-clone CI and `build:wasm` in Chrome `shared-tests` CI.
  - Added `crates/gelatin-meshlet` and `crates/gelatin-bvh` to root `Cargo.toml` workspace members and a `node:zlib` fallback for KTX2 deflate in Node.
- **Security & MCP `2025-11-25` Compliance (`src/agent/mcp.mjs`):**
  - Escaped inline `<script type="module">` JSON (`<` -> `\u003c`, `\u2028`, `\u2029`) in headless Chrome still rendering.
  - Fixed `gelatin_check_walkability` `outputSchema` (`remediations` is `string[]`) and added `meshlet`/`bvh` to `inspectWasmKernels()`.
- **API Honesty, React Props & `.g4pack` Guards:**
  - Forwarded all 9 v4.0 `MountViewerOptions` (`drs`, `targetFrameMs`, `grid`, `forceBaseline`, `gpuCull`, `recoveryBackoffMs`, `maxFieldPipelines`, `onDeviceLostPermanent`, `ariaLabel`) in `@gelatin/engine/react` `<GelatinCanvas>`.
  - Added explicit `warnings` / `warnOnce()` in `bakeSceneSnapshot` / `loadSceneSnapshot` when procedural `fieldGraph` is stripped, `includeGeometry: false` omits vertex buffers, or `clodAssets` index mismatches occur.
  - Made WebGPU `capabilities()` truthful, removed unread GPU work, fixed `setPreSkin(true)` vertex layout, honored `layer: 'wboit'` without extra flags, guarded multi-slab meshlets, and emitted clear `warnOnce()` notices on `v1.2+` preview hooks.
- **RTX 3060 Performance Sweep:** Optimized 10k moving instances (`P-23`), static-camera scatter culling (`P-12`), and cold first-frame pipeline startup (`P-16a`).

## v1.0.0 — First Milestone Release

- **WebGPU 3-Pass Direct VisBuffer & CLOD Meshlets:** GPU-driven quantized CLOD meshlets (2M–1B tris), 2-pass workgroup Hi-Z occlusion culling, meshlet shadows + PBR, auto GPU instance culling, Float64 RTE, Multi-Scatter GGX + Specular AA + PCSS/Vogel-8, 0-ghost TAA, indirect SSAO/SSGI, energy-conserving SSR, HDRI FIS PMREM, Ribbon Lines, and MRT WBOIT.
- **WebGL 2 & Software Parity:** WebGL 2 PBR normal/ORM/AO/emissive maps, 64 forward lights, HDRI + L2 SH IBL, auto-instancing, orthographic cameras, and `setViews` (`51/51` supported shared tests passing alongside `69/69` RTX 3060 and `69/69` SwiftShader).
- **5 `#![no_std]` SIMD128 WASM Kernels:** `terrain`, `solid`, `spatial`, `meshlet`, and `bvh` with 100% pure-JS fallbacks and Worker offload.
- **New Subpaths & Tooling:** `@gelatin/engine/bake` (`.g4pack` snapshots + CLI `bake`/`build-meshlets`), `@gelatin/engine/react`, `@gelatin/engine/testing`, built-in BasisU/Zstd KTX2 transcoding, `verifyWalkability`, XPBD `drapeCloth`/`dropToRest`, and MCP `2025-11-25`.

---

# Earlier Migration Guide (from commit `6fdca40`)

For code written against commit `6fdca40`. Change the names in the first two sections, then read "Same name, other meaning": many of those give no error.
An old setting name warns in the console and says what to write (in physics and in object transforms it throws); a removed function is simply missing.

## 1. Settings

| Old | Write |
| :--- | :--- |
| **Materials** | |
| `baseColor`, `albedo`, `baseColorFactor` | `color` |
| `metalness`, `metallicFactor` / `roughnessFactor` | `metallic` / `roughness` |
| `emissiveFactor` / `emissiveStrength` | `emissive` / `emissiveIntensity` |
| `clearcoatFactor` / `clearcoatRough`, `clearcoatRoughnessFactor` | `clearcoat` / `clearcoatRoughness` |
| `transmissionFactor` | `transmission` |
| `alpha` / `alphaCutout` / `transparent: true` | `opacity` / `alphaCutoff` / `alphaMode: 'BLEND'` |
| `kind: 'water'`, `kind: 'glass'` | `layer: 'water'`, `layer: 'glass'` |
| `depthWrite` | remove it; the layer decides |
| `textureLayer`, `pbrLayer` / `albedoTexture` | `texture` / `baseColorTexture` |
| `ormTexture` | the same image in `metallicRoughnessTexture` and `occlusionTexture` |
| `tiling` / `uvTransform` | `uvScale` / `uvOffset`, `uvScale` and `uvRotation` |
| `triplanarWeight` / `bumpStrength` / `ao` | `triplanar` / `normalStrength` / `aoStrength` |
| `edgeWearStrength`, `curvatureWear` / `edgeColor`, `wearColor` | `edgeWear` / `edgeWearColor` |
| `cavityDarkening`, `cavityStrength`, `cavityAO` | `cavityDarken` |
| `anisotropyMode`, `brushedMode` / `anisoAngleRad`, `anisotropyRotation` | `anisoMode` / `anisoAngle` |
| `beerLambert`, `tint`, `absorptionColor` | `absorption` |
| `attenuationColor`, `attenuationDistance` | `absorption: -ln(attenuationColor) / attenuationDistance`, per channel |
| `sssWrap`, `subsurface` / `windAmp` | `sss` / `wind` |
| `moss`, `mossTop`, `mossAmount`, `shorelineWetness`, `wetness` | `defineMaterial()`; cookbook recipes 4 and 9 |
| `bakePreset`, `sheen`, `iridescence`, `specular` (plain `MaterialDesc`) | use `defineMaterial()` extended channels (`sheen`, `iridescence`, `specular`) instead of plain `MaterialDesc` keys |
| **Environment** | |
| `mode`, `modeName` | `preset` |
| `sunDirection` / `sunPower` | `sunDir` / `sunIntensity` |
| `zenithColor` / `horizonColor`, `fogColor` | `skyZenith` / `skyHorizon` |
| `wind`, `windStrength` / `windDirection` | `windSpeed`, in metres per second / `windDir` |
| `bloomIntensity` | `bloomStrength` |
| `intensity`, `rotation`, `background` | `hdriIntensity`, `hdriRotation`, `hdriBackground` |
| `lights` | `scene.addLight()` |
| `cyclorama` | `preset: 'studio'` |
| **Lights** | |
| `position` / `direction` / `power` / `shadow` | `pos` / `dir` / `intensity` / `castShadow` |
| `angle`, `outerAngle` / `innerAngle` / `distance` | `outerCone` / `innerCone`, half angles in radians / `range` |
| **Viewer** | |
| `setCamera({ position, fov, fovY })` | `setCamera({ eye, fovDeg })`, in degrees |
| `setHDRI(url, { hdriIntensity, hdriRotation, hdriBackground })` | `{ intensity, rotation, background }` |
| `setTexture(id, 'baseColor', image)` and the other short slot names | the name of the setting: `'baseColorTexture'`, `'normalTexture'` |
| `mountViewer(..., { picking })` | remove it; picking always works |
| `attachMeshletRuntime(viewer, { asset })` | `assets: [asset]` |
| `vizMode: 'meshlets'`, `'nanite'` / `'heatmap'` | `'clusters'` / `'lod'` |
| **Scene** | |
| `position`, `translation` / `rotation` / `quaternion` | `pos` / `rot` / `quat`. The old names throw |
| `scene.add(..., { tags, meta })` / `{ bounds }` | `userData` / `mesh.bounds` |
| `addScatter(..., { maxDrawDist })` | `maxDistance` |
| `addScatter(..., { alphaCutoff, alphaCutout })` | `alphaCutoff` on the material |
| **Animation** | |
| `path` of a clip's track: `pos`, `position`, `rot`, `quat`, `morphWeights` | `translation`, `rotation`, `weights`. The old names throw |
| poses of joints and targets: `translation`, `rotation`, `quaternion` | `pos`, `rot`, `quat`, `scale`. The old names throw |
| `loop: 'clamp'` | `loop: 'once'` |
| mixer settings `objects` / `morphTargetCount` | `targets` / `morphWeights` |
| morph targets: `mesh.targets`, `positionDeltas`, `normalDeltas` | `mesh.morphTargets`, a list of `{ positions, normals, tangents }` |
| **Text** | |
| `text3D` with `bevelSize` / `verticalAlign: 'middle'` | `bevel` / `verticalAlign: 'center'` |
| **Placing** | |
| `margin`, `radius` of `clearance` and `avoid` | `minDistance` |
| `angle` of `tangent` | `theta` |
| pin `lock: 'world'` or a list | `'all'`, or `'position'` to let it turn |
| **Patches of a scene document** (the old names throw) | |
| `update_base` / `tombstone` / `rebind_pin` | `set_param` / `delete_base` / `set_pin` |
| `id` in an operation | `target`; for a pin `pinId` |
| `key` and `value` in `set_param` | `params: { key: value }`, or `pos`, `rot`, `scale` by themselves |
| `entry` in `add_base` / `constraint` in `update_constraint` | `node` / `changes` |
| `pin: { ... }` in `set_pin` | its fields, next to `pinId` |
| **Physics** | |
| `position` / `rotation` / `velocity` | `pos` / `rot` / `linVel` |
| `quat` with three angles | `rot`, in radians. `quat` takes four numbers |
| `size` / `height` of a body | `halfExtents` / `halfHeight`, half of it; on a capsule, half of the straight part |
| `enableCcd` / `isSensor` / `RAPIER` | `ccd` / `sensor` / `rapier` |
| `data` / `side` / `size` of terrain | `heights` / `cols` / `sizeX` and `sizeZ` |
| `syncToScene(scene, viewer)`, `syncToScene(scene, { alpha, viewer })` | `syncToScene(scene, 1, viewer)`: `alpha` comes second, then the viewer |

## 2. Functions

| Old | Write |
| :--- | :--- |
| `createAnimationMixer(createSkeleton(asset.skins[0].joints))` + `addClip` + `updateSkinMatrices` | `const mixer = createAnimationMixer(asset)`, then `mixer.update(dt, viewer)` every frame |
| `solveTwoBoneIK` | `applyTwoBoneIK` |
| `skeleton.getJointIndex(name)` | `skeleton.resolveJoint(name)` |
| `sampleTrack`, `quatNormalize`, `quatSlerp` from `/anim`; `parseColorLinear` from `/gpu`; `parseHexToLinearRgb` | `sampleTrack`, `quatNormalize`, `quatSlerp`, `parseColorLinear` from `/core` |
| `buildInvoluteGearWasm` | `involuteGear` |
| `packSdfOps`, `SDF_OP`, `SDF_PRIM` | a list of `{ prim, combine, pos, rot, params, smoothK }`, as in `sdfMesh(sdfFromOps(shapes), { bounds, resolution })` |
| `sampleHeightWasm` | `sampleHeight(x, z)` of what `erodeHeightfieldWasm` returns |
| `checkOverlapsWasm` / `capsuleSweepHeightfieldWasm` | `testObbOverlap` / `checkReachability` |
| `triangulatePolygon2D` | `extrude2D(points, { holes })`, which fills its ends |
| `extractAnchors(nodes)` | `evaluateIR(ir).anchors` |
| `validateIRDocument` / `materializeIRToScene` from `/agent` | `lintScene(ir)` from `/agent` / `materializeIRToScene` from `/ir` |
| `createDeterministicRNG`, `createSeededRng` | `createPRNG(seed)`; read and write its `state` to save it |
| `createReplayRecorder` | an array with the input of every step |
| `createRapierAdapter`, `createRapierPhysicsWorld`, `createPhysicsWorld(RAPIER, opts)` | `createPhysicsWorld({ rapier: RAPIER, ...opts })` |
| `attachRapierPhysics(RAPIER, scene, viewer)` | the same, then `world.syncToScene(scene, 1, viewer)` |
| `createBVH` | `buildTrimeshBVH` |
| `createHighPolyMeshletDemoMesh` | any dense mesh, such as `geom.torus(2.4, 0.85, 400, 160)` |
| `viewer.addObject`, `removeObject`, `updateMesh`, `updateTexture`, `updateObjectTransform`, `pick` | `viewer.add`, `remove`, `setMesh`, `setTexture`, `updateTransform`, `pickAt` |
| `field`, `compileField`, `float`, `fvec3`, `fbm`, `sdfBox` and every other field function as an import | the argument of the callback: `defineMaterial(({ pos, fbm, vec3 }) => ...)` |
| `encodePNG`, `ENVIRONMENT_PRESETS` from `/viewer`; `ENVIRONMENT_PRESETS` from `/gpu` | the same from `/core` |
| `geom.buildMeshData` | `geom.raw` |
| `FixedTimestepLoop` | `createFixedLoop` |
| `packSceneV2`, `normalizeMaterial`, `normalizeEnvironment`, `stablePickId`, `warnOnce`, `AOV_MODES`, `WebGl2FallbackRenderer`, the shader texts, the byte sizes and other parts of the inside | gone, or no longer public |
| `object.matrix` | `object.transform`, with `pos`, `quat` and `scale`; `mat4.fromTRS` from `/core` makes a matrix of it |
| `viewer.expandShadowBounds` | `viewer.registerShadowBounds` |
| `renderSoftware`, `analyzeCoverage` from `/viewer` | the same names from `@gelatin/engine` |
| `parseKTX2`, `encodeKTX2RGBA8`, the meshopt encoders and decoders, the glTF constants | `loadGLB` and `exportGLB` do this inside |
| `analyzeThreeSource`, `node gelatin.mjs port` | gone |
| `selectExecutionBackend`, `bakeShoreMapWasm`, `quantizeHeightfieldWasm`, `skinMeshCPU`, `createArticulatedRigFixture` | gone |

## 3. Same name, other meaning

| What | Before | Now |
| :--- | :--- | :--- |
| Scene without a preset | `coastal`, with sea at height 0 | `outdoor`, no sea |
| A number in `updateTransform(0, ...)`, `setVisible`, `remove` | position in the list | pick id. Pass the object's `id` |
| A number in `updateMaterial(0, ...)` | tried as several things | the index `scene.addMaterial()` returned |
| `updateMaterial('ball', ...)`, `setUniform`, `setTexture` with the id of an object | changed every object with that material | changes that object only. Pass the material's id to change all |
| `updateMaterial` on a `defineMaterial()` material | gave `true` and changed nothing | warns: the graph decides colour and roughness. Use `uniform()` and `setUniform` |
| `addMaterial` with a used id and other values | the new values were lost | kept under a free id, with a warning |
| `viewer.add` with a used id or an unknown material | added it anyway | warns and gives `false` |
| A whole number as a colour | hex | 0 to 100 is grey brightness, above that hex. Write `'#000033'`, not `0x000033` |
| `[255, 128, 0]` as a colour | bytes | brightness, very bright. Write `[1, 0.2, 0]` (linear) or text |
| A new kind of material | froze the page while its shader was built | the object shows up when the shader is ready. `whenTexturesReady()` waits |
| `layer` left out | always opaque in some places | follows from `transmission`, `alphaMode`, `alphaCutoff` and `opacity` |
| `pickAt()` | had `depth`, `normal`, `worldPos` | has `id`, `layer`, `instanceIndex`, `view`, and `reason` when there was no picture |
| `inspect()` | numbers even when nothing was measured | null, with the reason in `unknown`; `drawn` says whether there was a frame |
| Scatter from `loadGLB` | hidden beyond 220 m | always shown |
| NaN or unknown options in a physics body | ignored | throws |
| Images on shapes | upside down, except on `plane` | upright: v = 0 is the top row. Remove `uvScale: [1, -1]`, and turn v around (`1 - v`) where you use `uv` of a shape in `defineMaterial()` |
| Triplanar materials | pictures upside down or mirrored, bumps lit as dents, `uvOffset` and `uvRotation` ignored | like the UVs of a box: upright from every side |
| Bad input to shapes, `raw`, `mergeMeshes`, `transformMesh`, `terrainMesh`, erosion, scatter, animation and `exportGLB` | NaN, unknown words and wrong list lengths went through | throws and names the setting; unknown options of animation and glTF warn |
| Detail settings far too large, such as `segs: 1e9` | froze the page | throws above about 4 million vertices |
| `poissonScatterWasm` height and slope limits without a `mask` | ignored | throws |
| The matrix of a skinned object from `loadGLB` | that of its node, often 1/100 of the size | where the character really stands, in its real size |
| Order of placement rules | mattered | does not |
| `side` and `offset` of `against` | world axes | the target's own faces |
| `ground` in a scene document | height 0 | the terrain or `isGround` floor under the object; height 0 when there is none |
| `on` and `against` for a subject with a `pos` | moved it to the middle of the target | keep its place across the target. Leave `pos` out for the middle |
| Distance of `on` and `against` | between boxes | between the real shapes |
| `on` and `against` for a shape drawn from a corner, such as text | put its origin in the middle of the target | puts its middle there |
| `meta.camera` with `position`, `lookAt` or `fov` | ignored | warns. Write `eye`, `target`, `fovDeg` |
| World pin with `lock: 'position'` | held the turn too | holds the position only. `true` and `'all'` hold both |
| Planner: `cone`, `pillar`, `column`, `post`, `drum`, `lantern`, `dome`, `ring`, `floor`, `ground`, `water` as `generator` | allowed | unknown. Use `cylinder`, `sphere`, `torus`, `plane` |
| Checker: floors, and things that hang in the air | guessed from names | say `isGround: true` or `floatingAllowed: true` |
| `world.applyForce` | stayed on | lasts one step. Call it every step |
| `world.setBodyPosition` | jumped at once | arrives during the next step. `{ teleport: true }` jumps |
| Saved snapshots of a simulation / `poissonScatterWasm` with the same seed | | do not load / other points |
