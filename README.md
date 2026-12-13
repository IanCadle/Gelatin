# Gelatin 4 (`@gelatin/engine`)

**AI-native, zero-dependency programmable WebGPU/WASM 3D engine** built from the ground up so AI coding agents and developers can invent arbitrary 3D geometry, materials, mechanisms, compute simulations, physics worlds, and million-triangle virtualized scenes—with cinema-grade visuals on frame 1, tiny wire downloads, full strict TypeScript declarations, and source-mapped AI self-verification.

> **For AI Agents:** Start with [llms.txt](./llms.txt) (`< 2,500` tokens, static prompt-cache-safe), explore 30 copy-pasteable recipes in [llms-cookbook.txt](./llms-cookbook.txt), or run `node gelatin.mjs help`.

---

## Core Superpowers (Zero Hardcoded Scenes in Core)

| Capability | Module | Why It Exists |
| :--- | :--- | :--- |
| **Unified GPU/CPU Field Compiler** | `@gelatin/engine/field` | Write one math/material/SDF graph → compiles to **live WGSL + live GLSL 300 es + bit-exact CPU JS** (`3.08e-7` parity) with automatic CSE, live `defineMaterial()` execution across **rigid meshes, GPU-skinned characters, AND scattered foliage** on both WebGPU & WebGL 2, static `Texture2DArray` hoist reports, and `SourceTag` attribution. |
| **Mathematical Geometry + Derivatives** | `@gelatin/engine/geom` | `raw()` escape hatch **+** `bevelBox`, `lathe`, `extrude2D`, `loftSpline`, `tubeSpline`, `involuteGear`, beveled 3D vector typography `text3D`, watertight `sdfMesh` (Surface Nets + 6-ray SDF AO), and multi-order `tree3D`—every mesh outputs automatic vertex `curvature` & `cavityAO`. |
| **Spatial & Kinematic Constraint Solver** | `@gelatin/engine/constraints` | General solver for both worlds (`on`, `span`, `ground`, `clearance`, `avoid`) and precision mechanisms (`coaxial`, `tangent`, `gearRatio`, `revolute`) + 15-axis SAT OBB checks & swept-capsule reachability. |
| **4-Layer Non-Destructive IR & Pins** | `@gelatin/engine/ir` | `base → layout → patches → pins` (`space: "world" | "socket"`). Dry-run `planPatch` catches pin clearance conflicts atomically, synthesizes remediations (`asymmetric_expand`, `rebind_pin`), preserves anchor-relative saves, and supports exact-hash lossless undo. |
| **WebGPU Cinema Render Graph** | `@gelatin/engine/gpu` | **Zero optional WebGPU features, zero COOP/COEP, lazy pipeline compilation.** Reversed-Z HDR with **4× MSAA**, **real Radiance `.hdr` HDRI IBL** (`setHDRI()` GPU compute Karis-GGX PMREM + diffuse irradiance), **Temporal Anti-Aliasing (`setTAA`)** with world-reprojected motion vectors & YCoCg variance clipping, **Screen-Space Reflections (`setSSR`)**, **Early-Z sky culling**, **Forward+ 256 clustered dynamic point/spot lights** (`16×9×16` grid), **automatic GPU auto-instancing**, **external glTF PBR texture arrays** (`await viewer.whenTexturesReady()`), **2-cascade rotated-Vogel PCF CSM**, **unified half-res GTAO + SSGI diffuse bounce light**, **3-level Dual-Kawase Bloom**, GPU skinning & morphs, live `defineMaterial()` PBR pipelines, 2.2 ms GPU procedural PBR `Texture2DArray` baker (0 PNGs), Beer-Lambert dispersive glass, Gerstner ocean, AgX tonemapping, 8 AOV modes, plus raw WGSL `addComputePass` / `addRenderPass` / `addShadowPass` hooks. |
| **Nanite-Style GPU Meshlets & Cluster-LOD** | `@gelatin/engine/meshlet` | **Optional subpath (`0 KB` in core).** **Garland-Heckbert QEM edge-collapse simplifier** builds 64-triangle Morton-sorted clusters and a **7-level Cluster-LOD hierarchy** with UV preservation & border locking, then runs **2-stage GPU frustum + LOD + normal-cone + toggleable GPU Hi-Z occlusion culling** (`dispatchWorkgroupsIndirect`) to render **2M–10B+ triangles in 1 `drawIndirect` call** with **full PBR textures, normal maps, HDRI IBL, 256 clustered lights, SSR, and 2-cascade CSM shadow casting/receiving**, plus Beauty / Nanite Clusters / LOD Heatmap modes and 1:1 CPU reference cut (`evaluateMeshletCutCPU`). |
| **Deterministic SoA Physics & Capsule Controller** | `@gelatin/engine/sim` | **Optional subpath (`0 KB` in core).** Zero-dependency fixed-timestep Structure-of-Arrays physics world with 15-axis OBB SAT, spheres, capsules, heightfields, binned-SAH BVH trimesh raycasts/sweeps, first-class swept-capsule character controller (stair step-up, slope limits, wall slide, coyote jump), `enter`/`stay`/`exit` triggers, bit-exact `snapshot()`/`restore()` replay, and an optional drop-in `@dimforge/rapier3d-compat` adapter. |
| **glTF 2.0 (KTX2 + Meshopt), GPU Skinning & FX** | `/gltf`, `/anim`, `/fx` | **Optional subpaths (`0 KB` in core).** Zero-dep binary **GLB 2.0 / glTF 2.0** importer & exporter with native **`EXT_meshopt_compression`** (bit-exact v0/v1 vertex/index/filters), **`KHR_mesh_quantization`**, **`KHR_texture_basisu` (KTX2 container + Zlib + GPU BCn/ETC2/ASTC + BasisLZ/UASTC transcoder hook)**, optional Draco hook, and external PBR textures (`@gelatin/engine/gltf`); zero-GC **skeletons, slerp blend trees, 2-bone IK** (`@gelatin/engine/anim`); and **GPU compute particles, WebXR & 3D HRTF spatial audio** (`@gelatin/engine/fx`). |
| **Zero-Crate SIMD128 Rust WASM** | `@gelatin/engine/wasm` | Optional lazy-loaded `terrain.wasm` (`17.70 KB` — erosion + 2D EDT + Eikonal), `solid.wasm` (`24.09 KB`), and `spatial.wasm` (`16.51 KB` Brotli) routed by a hardware cost model (`js` vs `wasm` vs `webgpu`), with bit-matched pure-JS fallbacks. |
| **Unified Viewer + Fallbacks + TypeScript** | `@gelatin/engine/viewer`, `types/` | `mountViewer()` & `<gelatin-viewer>` with automatic `WebGPU → WebGL 2 → Software Rasterizer` fallback (both WebGPU & WebGL 2 execute live `defineMaterial()` shaders), `setHDRI`, `setTAA`, `setSSR`, `pickAt`, `updateLights`, `whenTexturesReady`, `updateSkinMatrices`, `updateMorphWeights`, context-loss recovery, and strict `.d.ts` declarations for all 15 exports. |
| **CLI, Offline MCP & Migration Tool** | `gelatin.mjs`, `@gelatin/engine/agent` | 1:1 CLI + sandboxed offline stdio MCP server, 9-category physical/optical linter, zero-GPU proof `stills`, `llms-cookbook.txt` (30 recipes), and `port --analyze` Three.js migration analyzer (including `RGBELoader`/`PMREMGenerator`/`KTX2Loader`/`MeshoptDecoder` mappings). |

---

## Measured Numbers (Verified Locally on Node v22.16 & RTX 3060 Hardware WebGPU — 0 Errors, 0 Warnings)

### Wire Download Size (esbuild browser ESM minify + Brotli q11)
- **WebGPU Cinema Core (`src/gpu` — includes HDRI PMREM, TAA, SSR, GTAO+SSGI, 256 Lights, CSM, Bloom, AgX):** `46.45 KB` Brotli (**3.27× smaller** than Three.js r187 at `151.90 KB`)
- **WebGPU Cinema + Meshlets (`src/gpu` + `src/meshlet` — QEM + Shadows + PBR + Hi-Z):** `61.83 KB` Brotli (**3.51× smaller** than Three.js r187 WebGPU + `MeshletDrawingPipeline` + meshopt WASM at `216.93 KB`)
- **Unified Viewer (`src/viewer` — WebGPU + WebGL 2 + Software):** `72.61 KB` Brotli (**2.09× smaller** than Three.js r187)
- **Full Runtime (`src/index` — all core JS subsystems):** `125.81 KB` Brotli (**1.21× smaller** than Three.js r187)
- **Optional Tree-Shakeable Subpaths (`0 KB` unless imported):**
  - `@gelatin/engine/gltf` `23.89 KB` (incl. native Meshopt + KTX2 + Quantization) · `@gelatin/engine/meshlet` `24.30 KB` (standalone; shares PBR include with `/gpu`) · `@gelatin/engine/anim` `9.61 KB` · `@gelatin/engine/fx` `10.54 KB` · `@gelatin/engine/sim` `15.40 KB` Brotli
- **Optional Lazy WASM Kernels (all 3 combined):** `58.30 KB` Brotli (`0 KB` downloaded unless invoked)

### Fair Head-to-Head GPU Benchmarks vs Three.js r187 (`npm run bench:gpu`, RTX 3060, `1280×720`)

1. **Nanite / Meshlet Ladder (`4× MSAA`, Gelatin QEM 7 LODs `lodThreshold=1.5` vs Three.js tuned `coarseScreenRadius: 0.015, minScreenRadius: 0.002`):**
   - **Preprocess Build (`125,440` tris, QEM):** Gelatin 4 **`223.6 ms`** median (`298.3 ms` cold, 7 LODs) vs Three.js `242.8 ms` (`320.0 ms` cold, 6 LODs) — **1.09× faster**
   - **2M Triangles (`2,007,040` tris):**
     - Close: Gelatin **`105,930` vis tris** (`2.03 ms` direct / **`0.90 ms`** cinema) vs Three `139,200` tris (`0.97 ms` OccON / `0.46 ms` OccOFF)
     - Mid: Gelatin **`0.41 ms (2,444 FPS)`** (`36,624` tris) vs Three `0.51 ms` OccON / `0.39 ms` OccOFF (`72,768` tris)
     - Far: Gelatin **`0.29 ms (3,438 FPS)`** vs Three `0.52 ms` OccON (**1.77× faster**) / `0.39 ms` OccOFF (**1.33× faster**)
   - **25M Triangles (`25.1M` tris):** Gelatin `0.84 ms (1,196 FPS)` (`190.9K` tris) vs Three `0.71 ms` OccON / `0.48 ms` OccOFF (`372.8K` tris)
   - **100M Triangles (`100.4M` tris):** Gelatin **`1.09 ms (919 FPS)`** vs Three `1.20 ms` OccON (**1.10× faster**) / `0.75 ms` OccOFF
   - **500M Triangles (`501.8M` tris):** Gelatin **`2.39 ms (418 FPS)`** vs Three `4.70 ms` OccON (**1.97× faster**) / `2.84 ms` OccOFF (**1.19× faster**)
   - **1 Billion Triangles (`1.004B` tris):** Gelatin **`3.15 ms (318 FPS)`** vs Three `7.99 ms` OccON (**2.54× faster**) / `4.90 ms` OccOFF (**1.56× faster**)
   - **10 Billion Triangles (`10.035B` tris):** Gelatin **`12.62 ms (79 FPS)`** vs Three `25.35 ms` OccOFF (**2.01× faster**; Three.js default OccON crashes)
   - *Honest note:* Three.js with occlusion OFF runs faster on unoccluded 2M-Close / 25M / 100M scenes because it shades simple Lambert/single-pass PBR; Gelatin leads at 2M Far, 100M vs Three OccON, and all 500M–10B tiers (where Gelatin's 2-stage indirect dispatch and 7-level QEM hierarchy cut visible clusters dramatically).

2. **Shadowed + Textured PBR Meshlets (`25.1M` tris, real shadows + PBR textures on both):**
   - **Gelatin 4** (2-cascade CSM + 4 triplanar PBR materials + `3,040` visible clusters): **`1.38 ms (724 FPS)`**
   - **Three.js r187** (1-cascade shadow + 1 material + `5,826` visible clusters): `0.91 ms (1,100 FPS)`

3. **Occluded City GPU Hi-Z Culling (`25.1M` tris behind foreground occluder wall):**
   - **Gelatin Hi-Z OFF:** `0.64 ms (1,552 FPS)` · `4,763` visible clusters (`0` occluded)
   - **Gelatin Hi-Z ON:** **`0.58 ms (1,737 FPS)`** · **`194` visible clusters** (**95.9% occluded**, `669,324` clusters culled by Hi-Z)

4. **Matched Basic Scene (`129×129` Terrain + `400` Rocks + `25,000` Grass = `235,768` tris):**
   - **With Post Effects ON** (4× MSAA + GTAO/SSGI + Shadows + Bloom + AgX): Gelatin 4 **`1.431 ms (699 FPS)`** vs Three.js Tuned `1.588 ms (630 FPS)` (**1.11× faster**) vs Three.js Untuned `1.995 ms (501 FPS)` (**1.39× faster**)
   - **No Post Effects** (1× MSAA, no shadows/AO/bloom): Gelatin 4 **`0.617 ms (1,622 FPS)`** (2-pass HDR + AgX; beats Three.js Untuned `0.657 ms / 1,521 FPS`) vs Three.js Tuned single-pass LDR `0.329 ms (3,038 FPS)`

### Hardware RTX 3060 WebGPU Uncapped Showcases (`1280×720`, 4× MSAA + GTAO/SSGI + 2-Cascade CSM + Dual-Kawase Bloom, 0 Errors)
- **Beacon Cove** (`985.4K tris`, `25,122` instances, auto-instanced, eroded cliffs, Gerstner ocean, sculpted 3D pines, Fresnel lighthouse, live 4-layer IR bridge widen + pin conflict resolution): **`4.56 ms/frame` (`219 uncapped FPS`)**
- **Chronograph Caliber G4** (`56.9K tris`, 5 mathematically meshed involute gears, radial sunburst titanium dial, blued hairspring, curved optical sapphire crystal): **`1.97 ms/frame` (`508 uncapped FPS`)**
- **100K GPU Compute Nebula** (`100,000` curl-field particles via author `addComputePass` + `addRenderPass`, `0` CPU per-frame particle loop): **`1.79 ms/frame` (`559 uncapped FPS`)**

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
npm test               # runs all 33 unit/integration tests across 4 suites (passes without Rust via JS fallback)
npm run check          # compiles Rust SIMD128 WASM + runs 33/33 tests + enforces Brotli size gates
npm run verify:gpu     # 12/12 hardware WebGPU + WebGL 2 pixel assertions (HDRI, SSR+TAA, KTX2+Meshopt, Meshlet Shadows+Hi-Z, FPS)
npm run bench          # head-to-head CPU scene build & memory benchmark
npm run bench:gpu      # head-to-head hardware GPU-vs-GPU benchmark vs Three.js r187
npm run serve          # opens live showcases at http://127.0.0.1:4174/
node gelatin.mjs help  # CLI & offline MCP tools
```
