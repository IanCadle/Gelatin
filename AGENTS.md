# Gelatin 4 — Agent Guide

Read [`llms.txt`](./llms.txt) first for the master compositional spec, decision router, and copy-paste recipes, and consult [`llms-cookbook.txt`](./llms-cookbook.txt) for **30 verified copy-pasteable procedural material, world, HDRI/TAA/SSR, lighting, compressed glTF, meshlet, and physics recipes**. Full strict TypeScript declarations live in `types/*.d.ts`.

## CLI & Offline MCP
- `node gelatin.mjs help` — 1-screen superpower index & commands
- `node gelatin.mjs schema [ir|material|constraints|scene]` — progressive-disclosure schemas
- `node gelatin.mjs check <ir.json>` — schema + physical/spatial/optical lint (`<= 20` lines JSON)
- `node gelatin.mjs plan-patch <ir.json> <patch.json>` — dry-run 4-layer IR impact & pin conflicts
- `node gelatin.mjs stills <ir.json> --out ./stills --aov beauty,pickId` — zero-GPU PNGs + coverage
- `node gelatin.mjs port --analyze <three-file.js>` — Three.js / R3F `PortContract v1` report
- `node gelatin.mjs mcp` — offline stdio MCP (`capabilities`, `lint`, `plan_patch`, `apply_patch`, `render_still`, `port_analyze`)

## Verification & Benchmarks
- `npm test` — runs all 33 unit/integration tests across 4 suites (`gelatin4`, `gltf-compressed`, `hdri`, `meshlet`; passes without Rust via pure-JS fallback)
- `npm run check` — builds Rust SIMD128 WASM + `npm test` (33/33) + 3-tier Brotli size gates (including all 5 optional subpaths)
- `npm run verify:gpu` — 12/12 live hardware WebGPU + WebGL 2 pixel assertions (`defineMaterial` on rigid/skinned/scatter, Forward+ 256 lights, external PBR textures, HDRI RGBE PMREM IBL, SSR + TAA, KTX2 + Meshopt + Quantized GLB, GPU auto-instancing, GLB skinning, `text3D`, QEM GPU meshlets + 2-cascade shadows + Hi-Z occlusion culling, and uncapped GPU FPS)
- `npm run bench:gpu` — fair head-to-head hardware GPU-vs-GPU benchmark against Three.js r187 (Nanite 2M–10B ladder, basic scene effects ON/OFF, 25M shadowed+textured PBR meshlets, 25M occluded city Hi-Z)

## Modules
- `src/core/` — math, PRNG, `SourceTag`, `gelatin.scene.v2` SoA packer, fast `packCompactScatter` / `packCompactScatterFlat`
- `src/field/` — unified WGSL / GLSL 300 es / CPU JS `defineMaterial` compiler (runs live on rigid, skinned, and scatter geometry)
- `src/geom/` — parametric, `involuteGear`, `sdfMesh`, `tree3D`, `terrainMesh`, `text3D`, `raw`
- `src/constraints/` — 12 spatial/kinematic constraints, 15-axis OBB SAT, A* reachability
- `src/ir/` — 4-layer `gelatin.ir.v1`, atomic `planPatch`/`applyPatch`/`undoPatch`, save anchors
- `src/gpu/` — baseline WebGPU cinema graph (lazy pipelines, 4× MSAA, real Radiance `.hdr` HDRI PMREM+irradiance IBL, TAA, SSR, Early-Z sky, Forward+ 256 clustered dynamic lights, automatic GPU auto-instancing, external PBR texture arrays + `whenTexturesReady()`, 2-cascade rotated-Vogel PCF CSM, half-res GTAO+SSGI bounce light, 3-level Dual-Kawase bloom, GPU skinning/morphs, live field shaders on rigid/skinned/scatter, custom WGSL `addComputePass`/`addRenderPass`/`addShadowPass`)
- `src/viewer/` — `mountViewer`, `<gelatin-viewer>`, WebGL 2 (with live `defineMaterial` & external textures), zero-GPU software rasterizer
- `src/gltf/` — optional subpath (`0 KB` in core): zero-dep glTF 2.0 / GLB importer & exporter with native `EXT_meshopt_compression`, `KHR_mesh_quantization`, `KHR_texture_basisu` (KTX2), optional Draco/BasisLZ hooks, and external PBR texture binding
- `src/anim/` — optional subpath (`0 KB` in core): zero-GC skeletal animation, blend trees, 2-bone IK, CPU skinning
- `src/fx/` — optional subpath (`0 KB` in core): GPU compute particle presets, thin WebXR bridge, 3D HRTF spatial audio
- `src/meshlet/` — optional subpath (`0 KB` in core): Nanite-style 64-tri Morton clusters, Garland-Heckbert QEM 7-LOD hierarchy, 2-stage GPU compute frustum + normal-cone + pixel-error + toggleable GPU Hi-Z occlusion culling, full PBR textures/HDRI/256 lights, 2-cascade CSM shadow casting/receiving, and 1 `drawIndirect` call
- `src/sim/` — optional subpath (`0 KB` in core): zero-dep deterministic SoA fixed-timestep physics, BVH trimeshes, heightfields, swept capsule character controller, triggers, bit-exact `snapshot()`/`restore()`, optional Rapier adapter
- `src/wasm/` — lazy loader & JS fallback for `dist/kernels/*.wasm`
- `src/agent/` — scene linter, Three.js analyzer, offline stdio MCP server
- `types/` — strict zero-dependency TypeScript `.d.ts` declarations for root and all 14 subpath exports

## Invariants
- Right-handed Y-up metres, CCW outward winding.
- Dielectric linear luminance `[0.03, 0.90]`; glass: `layer: 'glass'`, `depthWrite: false`, physical `ior`.
- Zero optional WebGPU features, zero COOP/COEP, zero external runtime deps.
