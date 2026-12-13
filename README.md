# Gelatin 4 (`@gelatin/engine`)

**AI-native, zero-dependency programmable WebGPU/WASM 3D engine** built from the ground up so AI coding agents and developers can invent arbitrary 3D geometry, materials, mechanisms, compute simulations, physics worlds, and million-triangle virtualized scenes—with cinema-grade visuals on frame 1, tiny wire downloads, full strict TypeScript declarations, and source-mapped AI self-verification.

> **For AI Agents:** Start with [llms.txt](./llms.txt) (`< 2,500` tokens, static prompt-cache-safe), explore 26 copy-pasteable recipes in [llms-cookbook.txt](./llms-cookbook.txt), or run `node gelatin.mjs help`.

---

## Core Superpowers (Zero Hardcoded Scenes in Core)

| Capability | Module | Why It Exists |
| :--- | :--- | :--- |
| **Unified GPU/CPU Field Compiler** | `@gelatin/engine/field` | Write one math/material/SDF graph → compiles to **live WGSL + live GLSL 300 es + bit-exact CPU JS** (`3.08e-7` parity) with automatic CSE, live `defineMaterial()` execution across **rigid meshes, GPU-skinned characters, AND scattered foliage** on both WebGPU & WebGL 2, static `Texture2DArray` hoist reports, and `SourceTag` attribution. |
| **Mathematical Geometry + Derivatives** | `@gelatin/engine/geom` | `raw()` escape hatch **+** `bevelBox`, `lathe`, `extrude2D`, `loftSpline`, `tubeSpline`, `involuteGear`, beveled 3D vector typography `text3D`, watertight `sdfMesh` (Surface Nets + 6-ray SDF AO), and multi-order `tree3D`—every mesh outputs automatic vertex `curvature` & `cavityAO`. |
| **Spatial & Kinematic Constraint Solver** | `@gelatin/engine/constraints` | General solver for both worlds (`on`, `span`, `ground`, `clearance`, `avoid`) and precision mechanisms (`coaxial`, `tangent`, `gearRatio`, `revolute`) + 15-axis SAT OBB checks & swept-capsule reachability. |
| **4-Layer Non-Destructive IR & Pins** | `@gelatin/engine/ir` | `base → layout → patches → pins` (`space: "world" | "socket"`). Dry-run `planPatch` catches pin clearance conflicts atomically, synthesizes remediations (`asymmetric_expand`, `rebind_pin`), preserves anchor-relative saves, and supports exact-hash lossless undo. |
| **WebGPU Cinema Render Graph** | `@gelatin/engine/gpu` | **Zero optional WebGPU features, zero COOP/COEP.** Reversed-Z HDR with **4× MSAA** hardware resolve, **Forward+ 256 clustered dynamic point/spot lights** (`16×9×16` frustum grid), **automatic GPU auto-instancing** (repeated meshes collapse into single instanced draws while preserving per-instance materials & `pickAt`), **external glTF PBR texture arrays** (`await viewer.whenTexturesReady()`), **2-cascade PCF CSM**, **unified half-res GTAO + SSGI diffuse bounce light**, **3-level Dual-Kawase Bloom**, GPU linear-blend skinning & morph targets, live `defineMaterial()` PBR pipelines, 2.2 ms GPU procedural PBR `Texture2DArray` baker (0 PNGs), C1-continuous atmospheric sky + volumetric clouds + studio softboxes, Cook-Torrance GGX + anisotropic brushed metal + clearcoat, Beer-Lambert dispersive glass, 6-wave Gerstner ocean, GPU frustum-culled `drawIndexedIndirect`, AgX tonemapping, 8 AOV modes, `runGpuBenchmark()`, plus raw WGSL `addComputePass` / `addRenderPass` hooks. |
| **Nanite-Style GPU Meshlets & Cluster-LOD** | `@gelatin/engine/meshlet` | **Optional subpath (`0 KB` in core).** Builds 64-triangle Morton-sorted clusters and a **watertight 7-level global LOD chain** (`125K → 258` tris) with measured RMS surface-normal error, then runs **2-stage GPU object-frustum + LOD-selection indirect compute culling** (`dispatchWorkgroupsIndirect`) + normal-cone backface culling to render **2M–10B+ triangles in 1 `drawIndirect` call** via Programmable Vertex Pulling, with Beauty / Nanite Clusters / LOD Heatmap modes and 1:1 CPU reference cut (`evaluateMeshletCutCPU`). |
| **Deterministic SoA Physics & Capsule Controller** | `@gelatin/engine/sim` | **Optional subpath (`0 KB` in core).** Zero-dependency fixed-timestep Structure-of-Arrays physics world with 15-axis OBB SAT, spheres, capsules, heightfields, binned-SAH BVH trimesh raycasts/sweeps, first-class swept-capsule character controller (stair step-up, slope limits, wall slide, coyote jump), `enter`/`stay`/`exit` triggers, bit-exact `snapshot()`/`restore()` replay, and an optional drop-in `@dimforge/rapier3d-compat` adapter. |
| **glTF 2.0, GPU Skinning & FX Subpaths** | `/gltf`, `/anim`, `/fx` | **Optional subpaths (`0 KB` in core).** Zero-dep binary **GLB 2.0 / glTF 2.0** importer & exporter with external PBR texture binding (`@gelatin/engine/gltf`), zero-GC **skeletons, slerp clip blend trees, 2-bone IK & CPU skinning** (`@gelatin/engine/anim`), and **GPU compute particles, WebXR bridge & 3D HRTF spatial audio** (`@gelatin/engine/fx`). |
| **Zero-Crate SIMD128 Rust WASM** | `@gelatin/engine/wasm` | Optional lazy-loaded `terrain.wasm` (`17.70 KB` — erosion + 2D EDT + Eikonal), `solid.wasm` (`24.09 KB`), and `spatial.wasm` (`16.51 KB` Brotli) routed by a hardware cost model (`js` vs `wasm` vs `webgpu`), with bit-matched pure-JS fallbacks. |
| **Unified Viewer + Fallbacks + TypeScript** | `@gelatin/engine/viewer`, `types/` | `mountViewer()` & `<gelatin-viewer>` with automatic `WebGPU → WebGL 2 → Software Rasterizer` fallback (both WebGPU & WebGL 2 execute live `defineMaterial()` shaders), orbit/a11y camera, `pickAt`, `updateLights`, `whenTexturesReady`, `updateSkinMatrices`, `updateMorphWeights`, `runGpuBenchmark`, context-loss recovery, and strict `.d.ts` declarations for all 15 exports. |
| **CLI, Offline MCP & Migration Tool** | `gelatin.mjs`, `@gelatin/engine/agent` | 1:1 CLI + sandboxed offline stdio MCP server, 9-category physical/optical linter, zero-GPU proof `stills`, `llms-cookbook.txt` (26 recipes), and `port --analyze` Three.js migration analyzer. |

---

## Measured Numbers (Verified Locally on Node v22.16 & RTX 3060 Hardware WebGPU)

### Wire Download Size (esbuild browser ESM minify + Brotli q11)
- **WebGPU Cinema Core (`src/gpu`):** `38.57 KB` Brotli (**3.94× smaller** than Three.js r187 at `151.90 KB`)
- **WebGPU Cinema + Meshlets (`src/gpu` + `src/meshlet`):** `49.75 KB` Brotli (**4.36× smaller** than Three.js r187 WebGPU + `MeshletDrawingPipeline` + meshopt WASM at `216.93 KB`)
- **Unified Viewer (`src/viewer` — WebGPU + WebGL 2 + Software):** `64.65 KB` Brotli (**2.35× smaller** than Three.js r187)
- **Full Runtime (`src/index` — all core JS subsystems):** `117.70 KB` Brotli (**1.29× smaller** than Three.js r187)
- **Optional Tree-Shakeable Subpaths (`0 KB` unless imported):**
  - `@gelatin/engine/gltf` `16.44 KB` · `@gelatin/engine/anim` `9.61 KB` · `@gelatin/engine/fx` `10.54 KB` · `@gelatin/engine/meshlet` `13.96 KB` · `@gelatin/engine/sim` `15.40 KB` Brotli
- **Optional Lazy WASM Kernels (all 3 combined):** `58.30 KB` Brotli (`0 KB` downloaded unless invoked)

### Nanite / Meshlet Head-to-Head vs Three.js r187 (`npm run bench:gpu`, RTX 3060, `1280×720`, `4× MSAA`, `lodThreshold=1.5`)
- **Preprocess Build (125,440 tris, identical sculpture):** Gelatin 4 **`69.4 ms`** (7 LODs) vs Three.js r187 `251.1 ms` (6 LODs) — **3.62× faster**
- **2M Triangles (`2,007,040` tris, Mid):** Gelatin 4 **`0.41 ms (2,419 FPS)`** vs Three.js r187 `0.44 ms (2,264 FPS)` (**1.07× faster** while rendering 1.75× more visible triangles!)
- **25M Triangles (`25.1M` tris):** Gelatin 4 **`0.73 ms (1,376 FPS)`** vs Three.js r187 OccON `0.79 ms (1,267 FPS)`
- **100M Triangles (`100.4M` tris):** Gelatin 4 **`0.94 ms (1,063 FPS)`** vs Three.js r187 OccON `1.06 ms (943 FPS)`
- **500M Triangles (`501.8M` tris):** Gelatin 4 **`1.20 ms (832 FPS)`** vs Three.js r187 OccON `4.65 ms (215 FPS)` (**3.88× faster**) / OccOFF `2.74 ms (365 FPS)` (**2.28× faster**)
- **1 Billion Triangles (`1.004B` tris):** Gelatin 4 **`1.54 ms (648 FPS)`** vs Three.js r187 OccON `7.97 ms (126 FPS)` (**5.18× faster**) / OccOFF `4.70 ms (213 FPS)` (**3.05× faster**)
- **10 Billion Triangles (`10.035B` tris):** Gelatin 4 **`6.42 ms (156 FPS)`** vs Three.js r187 OccOFF `25.23 ms (40 FPS)` (**3.93× faster**; Three.js default OccON crashes)

### Hardware RTX 3060 WebGPU Uncapped Showcases (`1280×720`, 4× MSAA + GTAO/SSGI + 2-Cascade CSM + Dual-Kawase Bloom, 0 Errors)
- **Beacon Cove** (`985.4K tris`, `25,122` instances, auto-instanced to `90 draws`, eroded cliffs, Gerstner ocean, sculpted 3D pines, Fresnel lighthouse, live 4-layer IR bridge widen + pin conflict resolution): **`6.35 ms/frame` (`157 uncapped FPS`)**
- **Chronograph Caliber G4** (`56.9K tris`, 5 mathematically meshed involute gears, radial sunburst titanium dial, blued hairspring, curved optical sapphire crystal): **`2.15 ms/frame` (`466 uncapped FPS`)**
- **100K GPU Compute Nebula** (`100,000` curl-field particles via author `addComputePass` + `addRenderPass`, `0` CPU per-frame particle loop): **`1.88 ms/frame` (`532 uncapped FPS`)**

### CPU Scene Build & Memory vs Three.js r187 (`npm run bench`)
- **Total scene build + pack:** `21.94 ms` vs `22.87 ms` (**1.04× faster**)
- **Terrain erosion + mesh:** `12.53 ms` vs `14.87 ms` (**1.19× faster**)
- **5 involute gears + constraint solve:** `2.80 ms` vs `5.62 ms` (**2.01× faster**)
- **Cold create 1,000 PBR materials:** `1.295 ms` vs `7.283 ms` (**5.62× faster**)
- **25,000 grass instances VRAM:** `781.25 KB` vs `1,562.5 KB` (**2× less VRAM**)

---

## Quick Start

```bash
npm install
npm test               # runs all 10 unit/integration suites (passes without Rust via JS fallback)
npm run check          # compiles Rust SIMD128 WASM + runs 10/10 tests + enforces Brotli size gates
npm run verify:gpu     # hardware WebGPU + WebGL 2 live pixel tests (defineMaterial, lights, textures, skinning, meshlets, FPS)
npm run bench          # head-to-head CPU scene build & memory benchmark
npm run bench:gpu      # head-to-head hardware GPU-vs-GPU benchmark vs Three.js r187
npm run serve          # opens live showcases at http://127.0.0.1:4174/
node gelatin.mjs help  # CLI & offline MCP tools
```
