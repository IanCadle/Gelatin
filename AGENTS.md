# Gelatin 4 — Agent Guide

Read [`llms.txt`](./llms.txt) first for the master compositional spec, decision router, and copy-paste recipes, and consult [`llms-cookbook.txt`](./llms-cookbook.txt) for **30 verified copy-pasteable procedural material, world, HDRI/TAA/SSR, lighting, compressed glTF, meshlet, spatial-query, and Rapier physics recipes**. Full strict TypeScript declarations live in `types/*.d.ts`.

## CLI & Offline MCP
- `node gelatin.mjs help` — 1-screen superpower index & commands
- `node gelatin.mjs schema [ir|material|constraints|scene]` — progressive-disclosure schemas
- `node gelatin.mjs check <ir.json>` — schema + physical/spatial/optical lint (`<= 20` lines JSON)
- `node gelatin.mjs plan-patch <ir.json> <patch.json>` — dry-run 4-layer IR impact & pin conflicts
- `node gelatin.mjs stills <ir.json> --out ./stills --aov beauty,pickId` — zero-GPU PNGs + coverage
- `node gelatin.mjs port --analyze <three-file.js>` — Three.js / R3F `PortContract v1` report
- `node gelatin.mjs mcp` — offline stdio MCP (`capabilities`, `lint`, `plan_patch`, `apply_patch`, `render_still`, `port_analyze`; path-restricted to cwd/`--root`, `.png`-only output)

## Verification & Benchmarks
- `npm test` — runs all test suites (`gelatin4`, `gltf-compressed`, `hdri`, `meshlet`, `procedural`, `hardening`; passes without Rust via pure-JS fallback)
- `npx tsc --noEmit` — validates strict TypeScript declarations (`types/*.d.ts`)
- `npm run verify:gpu` — live hardware WebGPU + WebGL 2 pixel assertions (`defineMaterial` on rigid/skinned/scatter, Forward+ 256 lights, external PBR textures, HDRI RGBE PMREM IBL, SSR + TAA, KTX2 + Meshopt + Quantized GLB, GPU auto-instancing, GLB skinning, `text3D`, QEM GPU meshlets + 2-cascade shadows + Hi-Z occlusion culling)
- `npm run bench:gpu` — head-to-head hardware GPU benchmark against Three.js r187

## Modules
- `src/core/` — math, PRNG (int/float/string seeds), `SourceTag`, `parseColorLinear`, `warnUnknownKeys`, `resolveUniquePickId`, `gelatin.scene.v2` SoA packer, `packCompactScatter` / `packCompactScatterFlat`
- `src/field/` — unified WGSL / GLSL 300 es / lazy CSP-safe CPU JS `defineMaterial` compiler (runs live on rigid, skinned, and scatter geometry; live `uniform()` updates via `viewer.setUniform()`)
- `src/geom/` — primitives, `lathe`, `extrude2D`, `loftSpline`, `tubeSpline`, `involuteGear`, `sdfMesh`, `terrainMesh`, `text3D`, `raw` (trees & grass are authored from building blocks; see Cookbook #12)
- `src/constraints/` — 12 spatial/kinematic constraints, 15-axis OBB SAT, rotated bounds, unsatisfied/typo conflict diagnostics, 2.5D A* reachability
- `src/ir/` — 4-layer `gelatin.ir.v1`, atomic `planPatch`/`applyPatch`/`undoPatch`, save anchors
- `src/gpu/` — baseline WebGPU cinema graph (lazy pipelines, 4× MSAA, Radiance `.hdr` HDRI PMREM+irradiance IBL, TAA, SSR, Early-Z sky, Forward+ **256** clustered lights, GPU auto-instancing, native-resolution external PBR texture arrays + `whenTexturesReady()`/`getLoadErrors()`, 2-cascade rotated-Vogel PCF CSM, half-res AO+SSGI bounce, **3-level** Dual-Kawase bloom, blended `wboit` transparency, **9** unified environment presets, GPU skinning/morphs, live field shaders on rigid/skinned/scatter, custom WGSL `addComputePass`/`addRenderPass`/`addShadowPass`/`addPickPass`)
- `src/viewer/` — `mountViewer`, `<gelatin-viewer>` (`.json` fetch vs ES module `import()` — never pass untrusted URLs to `src`), WebGL 2 & Software fallback renderers, live incremental edits (`add`, `remove`, `setVisible`, `setMesh`, `setTexture`, `setUniform`), and AI-native APIs (`inspect`, `advance`, `project`, `pickAt`)
- `src/gltf/` — optional subpath (`0 KB` in core): zero-dep glTF 2.0 / GLB importer & exporter with `EXT_meshopt_compression` (v0/v1), `KHR_mesh_quantization`, `KHR_texture_basisu` (KTX2 + `ktx2Transcoder`), `dracoDecoder(bytes, ext, prim, json)`, external `.gltf` buffers/images, and `asset.warnings`
- `src/anim/` — optional subpath (`0 KB` in core): zero-GC skeletal animation, blend trees, `solveTwoBoneIK`, `applyTwoBoneIK`, CPU skinning
- `src/fx/` — optional subpath (`0 KB` in core): WebGPU compute particle presets (`supported: false` + warning on fallbacks) & 3D HRTF spatial audio
- `src/meshlet/` — optional subpath (`0 KB` in core; WebGPU only): 64-tri Morton clusters, position-welded QEM 7-LOD hierarchy, `splitMeshIntoTiles` / `buildTiledMeshletAssets`, 2-stage GPU compute frustum + normal-cone + pixel-error + toggleable Hi-Z occlusion culling, PBR/HDRI/256 lights, 2-cascade CSM shadows, GPU picking, and 1 `drawIndirect` call
- `src/sim/` — optional subpath (`0 KB` in core): zero-dep `createSpatialWorld()` (spatial-midpoint BVH trimeshes, exact 2D-DDA heightfields, `raycast`, `sphereCast`, swept-capsule `createCharacterController`, exact triggers, replays, `snapshot()`/`restore()`, `syncToScene(scene, alpha, viewer)`) + first-class optional `@dimforge/rapier3d-compat` rigid-body dynamics via `createPhysicsWorld({ rapier: RAPIER })` / `attachRapierPhysics(RAPIER, scene, viewer)`
- `src/wasm/` — lazy loader & JS fallback for `dist/kernels/*.wasm` (`setWasmBaseUrl` + Vite `optimizeDeps.exclude: ['@gelatin/engine']`)
- `src/agent/` — scene linter, Three.js analyzer, path-restricted offline stdio MCP server
- `types/` — strict zero-dependency TypeScript `.d.ts` declarations for root and all 14 subpath exports

## Invariants
- Right-handed Y-up metres, CCW outward winding.
- Dielectric linear luminance `[0.03, 0.90]`; glass: `layer: 'glass'`, `depthWrite: false`, physical `ior`.
- Zero optional WebGPU features, zero COOP/COEP, zero external runtime deps (Rapier is strictly optional for rigid-body dynamics).
