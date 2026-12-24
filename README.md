<p align="center">
  <a href="https://gelatin.dev">
    <img src="./docs/banner.jpg" alt="Gelatin — WebGPU · WebGL 2 · WASM 3D Engine" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/IanCadle/Gelatin/releases/tag/v1.9.0"><img src="https://img.shields.io/badge/release-Gelatin%201.9.0-2563eb?style=flat-square" alt="Gelatin 1.9.0" /></a>
  <a href="https://www.npmjs.com/package/@gelatin/engine"><img src="https://img.shields.io/npm/v/%40gelatin%2Fengine?style=flat-square&color=cb3837" alt="npm @gelatin/engine" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="MIT License" /></a>
  <a href="https://github.com/IanCadle/Gelatin/actions"><img src="https://img.shields.io/github/actions/workflow/status/IanCadle/Gelatin/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/runtime%20deps-0-0f172a?style=flat-square" alt="Zero Runtime Dependencies" />
  <a href="https://gelatin.dev"><img src="https://img.shields.io/badge/website-gelatin.dev-0891b2?style=flat-square" alt="gelatin.dev" /></a>
</p>

# Gelatin (`@gelatin/engine`)

**Gelatin** is an open-source, zero-dependency 3D engine built for both developers and AI agents. Describe a scene in a few lines of TypeScript or JavaScript — Gelatin renders with **WebGPU**, automatically falls back to **WebGL 2** and a headless **CPU software renderer**, and pairs procedural geometry, unified GPU/CPU field shaders, spatial constraints, and optional `#![no_std]` WASM SIMD128 kernels into a compact, tree-shakeable ESM package.

- **Website:** [gelatin.dev](https://gelatin.dev)
- **AI agents & LLMs:** read [`llms.txt`](./llms.txt) first — concise, complete, and enough to build full scenes (also bundled as an agent skill at [`.agents/skills/gelatin/SKILL.md`](./.agents/skills/gelatin/SKILL.md)).
- **Copy-paste recipes:** [`llms-cookbook.txt`](./llms-cookbook.txt)
- **Migration & release notes:** [`CHANGELOG.md`](./CHANGELOG.md)

Every code block in this README, `llms.txt`, `llms-cookbook.txt`, and `.agents/skills/gelatin/SKILL.md` is automatically executed and type-checked by the test suite.

## Try It with Your Agent

Paste this into Claude Code, Codex, Cursor, or Antigravity:

```text
Install @gelatin/engine, read node_modules/@gelatin/engine/llms.txt and llms-cookbook.txt, build a procedural 3D scene with defineMaterial and spatial constraints, verify it headlessly with Gelatin's software renderer (beauty + pickId), and open it in a browser.
```

## Install

```bash
npm install @gelatin/engine
```

Prebuilt release tarballs (including all 5 `#![no_std]` WASM SIMD128 kernels) are also attached to every [GitHub Release](https://github.com/IanCadle/Gelatin/releases).

```js
import { createScene, mountViewer, sphere } from '@gelatin/engine';
const scene = createScene({ preset: 'studio' });
scene.add('ball', sphere(0.5), { id: 'paint', color: '#c0392b', roughness: 0.3 }, { pos: [0, 0.5, 0] });
await mountViewer('#stage', scene, { autoFrame: true });
```

## Why Gelatin

- **Write Once, Compile Everywhere (`/field`):** Author procedural materials and vertex displacement as composable math graphs (`Var`, `If`/`Else`, bounded `Loop`, automatic analytical normals, tangent-space `normal`, and per-pixel `sss`). One graph compiles cleanly to **WGSL**, **GLSL 300 es**, and **CPU JavaScript** — running identically on static meshes, skinned rigs, and instanced scatter.
- **Cinema WebGPU Render Graph (`/gpu`):** Reversed-Z PBR, Khronos glTF 2.0 material extensions (sheen, iridescence, clearcoat, anisotropy, transmission, volume), HDRI + SH IBL, up to 256 clustered lights with 2D/cube cookies and IES photometric profiles, soft shadows and 6-level Virtual Shadow Maps, bilateral SSR, 1-pass compute bloom, XeGTAO, TAA/TAAU, 3-cascade GPU iFFT ocean with caustics, lazy stencil-masked Jimenez SSSS, Marschner curve strands with 4-layer Deep Opacity Maps, planar mirrors, BPCEM reflection probes, and custom WGSL compute/render passes.
- **Procedural Geometry, Constraints & JSON IR (`/geom`, `/constraints`, `/ir`, `/agent`):** Watertight parametric and SDF/CSG meshes with automatic per-vertex curvature, cavity, wind, and thickness channels; declarative spatial and kinematic constraint solving (`on`, `against`, `span`, `ground`, `facing`, `clearance`, `gearRatio`); diffable, undoable JSON scene IR; and a built-in **MCP `2025-11-25`** server with headless stills for visual verification without a GPU.
- **Massive Geometry & Huge Worlds (`/meshlet`, `/world`, `/bake`):** 3-pass Direct Visibility Buffer with hybrid compute SW+HW subpixel rasterization, GPU-driven Cluster-LOD (CLOD) + Hi-Z occlusion culling, experimental `OutOfCoreDagStreamer` slab-staging scaffolding (GPU cull currently renders from static resident slabs), 64-bit `FloatingOrigin64` (precision at 10,000+ km), predictive `WorldStreamer`, GPU CDLOD terrain, opaque depth-projected Runtime Virtual Texturing (RVT), 2-cascade toroidal DDGI, Hillaire orbital planetary sky/aerial LUTs (built-in scene geometry currently uses analytic `applyAerialFog`), and cold-boot `.g4pack` binary snapshots.
- **Zero Runtime Dependencies & Hardware-Verified Portability:** Strict `"sideEffects": false` ESM packaging across 26 subpath exports, full TypeScript definitions (verified on `tsc@5` and `tsc@7`), optional `#![no_std]` WASM SIMD128 acceleration with pure-JS parity, and real-hardware verification across 15 desktop and mobile platforms (NVIDIA Ampere, Apple Silicon Metal & Firefox Gecko `wgpu`/Naga, ARM Mali Valhall, Qualcomm Adreno 7xx/8xx, macOS & iOS Safari, Edge, and CPU software fallback).

## Ecosystem

| Repository | Role |
| :--- | :--- |
| [**`IanCadle/Gelatin`**](https://github.com/IanCadle/Gelatin) | Core WebGPU / WebGL 2 / Software / WASM 3D engine (`@gelatin/engine`) |
| [**`IanCadle/gelatin-native`**](https://github.com/IanCadle/gelatin-native) | Native Rust + `wgpu` + embedded V8 desktop & mobile runtime (Vulkan, Direct3D 12, Metal, Android ARM64, iOS ARM64) sharing Gelatin's canonical WGSL shaders |
| [**`IanCadle/gelatin-three-bridge`**](https://github.com/IanCadle/gelatin-three-bridge) | Source-to-source migration compiler and 7-gate parity verifier for converting Three.js / R3F projects into standalone native `@gelatin/engine` code |

## Modules

| Import | What it provides |
| :--- | :--- |
| `@gelatin/engine` | Core scene, field, geometry, constraints, IR, viewer, and WASM exports from a single entry point. |
| `/core` | Scenes, CSS Color 4 / linear colour math, vectors, matrices, quaternions, deterministic hashing, repeatable PRNGs, and 24-hour physical solar presets. |
| `/field` | Unified GPU/CPU material and vertex-displacement graph compiler (`defineMaterial`, Region-SSA control flow, WGSL / GLSL 300 es / JS). |
| `/compute` | Serializable typed GPU compute graphs (`map`, `reduce`, `prefixSum`, `compact`, `radixSort`), zero-stall `createReadbackRing`, and full-mip 2D / array / 3D / cube / BC `uploadTexture`. |
| `/geom` | Boxes, spheres, lathes, extrusions, RMF splines & tubes, sweeps, gears, Voronoi fracture, terrain, 3D text, SDF/CSG meshing, and zero-copy `raw()` buffers. |
| `/constraints` | Declarative placement and kinematic constraint solver with exact error diagnostics (`errorMeters`, `errorDegrees`). |
| `/ir` | Extensible JSON scene representation: plan edits before applying, inspect conflicts, undo cleanly, and register custom generators. |
| `/gpu` | WebGPU cinema render graph: HDRI/IBL, clustered lights, cookies/IES, soft shadows, bilateral SSR, compute bloom, XeGTAO, TAA/TAAU, 3-cascade iFFT ocean, pre-skinning, SSSS, curve strands + 4-layer DOM, and custom passes. |
| `/viewer` | `mountViewer()` and `<gelatin-viewer>` Web Component: orbit camera, live scene/vertex edits, picking, AOV inspection, point clouds, sprites, wide lines, MSDF text, gizmos, selection outlines, and planar mirrors. |
| `/wasm` | Optional `#![no_std]` SIMD128 kernels for erosion, Poisson scatter, SDF meshing, CLOD meshlets, and 8-wide CWBVH (each with a pure-JS twin and worker pool support). |
| `/gltf` | glTF / GLB loader and exporter supporting `KHR_materials_*`, `KHR_animation_pointer`, `KHR_node_visibility`, Meshopt, quantization, HDR, and native GPU block-compressed KTX2 BasisU (UASTC/ETC1S). |
| `/anim` & `/anim/graph` | Animation mixer, inertialization, additive layers, bone masks, root motion, DQS, 2-bone IK, FABRIK, 1D/2D blend-tree state machines, and cross-skeleton humanoid retargeting. |
| `/sim` | Spatial world, refittable trimesh BVH, ray/sphere casts, `verifyWalkability`, XPBD `drapeCloth` / `dropToRest`, character controller, and optional [Rapier](https://rapier.rs) physics integration with 64-bit sector rebasing. |
| `/fx` & `/fx/trail` | GPU particle systems (11 presets, frustum culling, depth/near fade), spatial HRTF audio with procedural room reverb, and zero-GC dynamic ribbon trails. |
| `/meshlet` | GPU-driven Cluster-LOD (CLOD) + Hi-Z culling, 3-pass Direct VisBuffer, hybrid compute SW+HW subpixel raster, and experimental `OutOfCoreDagStreamer` slab-staging scaffolding (WebGPU). |
| `/world` & `/world/terrain` | Huge Worlds suite: 64-bit `FloatingOrigin64`, `WorldStreamer`, GPU CDLOD morphing terrain, 6-level VSM, procedural RVT, Hillaire orbital atmosphere, and 2-cascade toroidal DDGI. |
| `/bake` | Cold-boot binary `.g4pack` scene snapshots and single-pass MRT octahedral impostor baking. |
| `/react` | SSR-safe React 18/19 StrictMode viewer hook (`useGelatinViewer`) and `<GelatinCanvas>` (pass your React module; zero runtime dependency). |
| `/agent` | Automated scene linter and stdio MCP `2025-11-25` server (`node gelatin.mjs mcp`). |
| `/testing` | Headless Chrome launcher and cross-process GPU mutex for automated visual and GPU verification. |

WebGL 2 supports PBR normal/ORM/AO/emissive maps, multi-row joint textures (`>4` weights and sparse morphs), up to 64 forward lights, HDRI + L2 SH IBL, auto-instancing, orthographic cameras, and `setViews`, while omitting built-in procedural `texture` patterns, `triplanar`, clouds, bloom, vignette, ambient occlusion, bounced light, SSR, and TAA. The CPU software renderer also evaluates morphs, skinning, and `defineMaterial` graphs while omitting shadows, bumps, anisotropy, dispersion, HDRI, and dynamic lights. Both fallbacks warn once per omitted feature; see [`llms.txt`](./llms.txt) for full details.

## Bundle Footprint

Single-sphere scene using named imports (`createScene`, `mountViewer`, `sphere`), minified and compressed with Brotli-11 (measured and gated automatically by `npm run build`):

| Target | Brotli-11 Size |
| :--- | ---: |
| Initial bootstrap (before dynamic backend import) | ~13.4 KB |
| Minimal WebGL 2 core render path / total cold boot (incl. lazy `viewer-io`) | ~78 KB / ~102 KB |
| Minimal WebGPU core render path / total cold boot (incl. lazy `viewer-io` + `renderer-ops`) | ~77 KB / ~147 KB |
| Optional `meshlet.wasm` CLOD kernel (fetched only when used) | ~27.7 KB |

Named geometry imports (`import { sphere } from '@gelatin/engine'`) let Vite, Rollup, and esbuild tree-shake unused generators automatically; using the `geom.*` namespace retains all generators (~46 KB Brotli). Optional subpaths (`/gltf`, `/anim`, `/sim`, `/fx`, `/meshlet`, `/world`, `/bake`, `/react`, `/agent`, `/testing`) contribute **0 KB** unless imported.

## Bundlers & Security

- **Vite (`vite build` & `vite dev`):** Production `vite build` emits all 5 `.wasm` kernels into `dist/assets/` automatically with zero config. In **`vite dev`**, exclude `@gelatin/engine` from dependency pre-bundling so Vite serves `dist/kernels/*.wasm` directly:
  ```js
  // vite.config.js
  export default { optimizeDeps: { exclude: ['@gelatin/engine'] } };
  ```
  Alternatively, copy `dist/kernels/*.wasm` to your static assets folder and call `setWasmBaseUrl('/kernels/')` before `loadAllWasm()`.
- **Content Security Policy:** Materials execute as GPU shaders; when `unsafe-eval` is disallowed, CPU field evaluation automatically uses the built-in interpreter.
- **`<gelatin-viewer src>`:** Fetches scene JSON/IR data only (size-capped and prototype-key-checked) and refuses `.js`/`.mjs` ES module URLs. For code-authored scenes, import your scene module and pass it to `mountViewer()`. Never pass untrusted user-supplied URLs to `src`.

## Development

```bash
npm install
npm test               # full CPU test suite (WASM + pure-JS parity, no GPU required)
npm run check:types    # TypeScript 5 & 7 declarations plus every code block in the docs
npm run check:rules    # public API hygiene, no silent catches, worker-safe imports, doc paths
npm run check:compat   # SemVer public API & ABI backwards-compatibility lock
npm run build          # production bundles and Brotli-11 size gates
npm run test:pack      # packs .tgz and verifies external Node ESM + Vite build/dev + WASM loading
npm run setup:hooks    # enables local .githooks/pre-push verification gate
npm run test:shared    # shared WebGPU & WebGL 2 scene suite in headless Chrome
npm run verify:gpu     # live GPU pixel verification in Chrome
npm run bench          # scene construction & geometry benchmarks
npm run bench:gpu      # GPU frame-time benchmark suite
npm run serve          # browse local examples at http://127.0.0.1:4174/
node gelatin.mjs help  # CLI commands (check, plan-patch, stills, bake, build-meshlets, mcp)
```

## Versioning & Stability

`@gelatin/engine` follows [Semantic Versioning](https://semver.org/):
- **Patch (`1.5.x`) & Minor (`1.6.0`) releases are strictly backwards-compatible** — bug fixes, performance improvements, and opt-in capabilities never break existing code.
- Every pull request and push to `main` runs `npm run check:compat`, which mechanically locks all 26 subpath exports, runtime exports, TypeScript public contracts (`ViewerHandle`, `MountViewerOptions`, `MaterialInput`, etc.), and binary/WASM ABI versions against `scripts/api-surface.json`.
- Deprecated APIs emit a one-time warning (`warnOnce`) for at least one minor cycle before removal in a deliberate major release (`2.0.0`), accompanied by a migration guide in [`CHANGELOG.md`](./CHANGELOG.md).

## License

Released under the [MIT License](./LICENSE). Third-party algorithm and specification attributions are listed in [`NOTICE`](./NOTICE).
