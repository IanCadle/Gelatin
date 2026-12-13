# Gelatin 4 (`@gelatin/engine`)

**AI-native, zero-dependency programmable WebGPU/WASM 3D engine** built so AI coding agents and developers can author procedural geometry, programmable PBR materials, mechanical constraints, compute simulations, spatial gameplay, and virtualized meshlet scenes—with strict TypeScript declarations, live incremental editing, and deterministic visual verification.

> **For AI Agents:** Start with [llms.txt](./llms.txt) (`< 2,500` tokens, static prompt-cache-safe), explore 30 verified copy-pasteable recipes in [llms-cookbook.txt](./llms-cookbook.txt), or run `node gelatin.mjs help`.

---

## Core Capabilities (Zero Hardcoded Scenes in Core)

| Capability | Module | What It Provides |
| :--- | :--- | :--- |
| **Unified GPU/CPU Field Compiler** | `@gelatin/engine/field` | Write one math/material/SDF graph → compiles to **live WGSL + live GLSL 300 es + lazy CSP-safe CPU JS** (with AST interpreter fallback when `unsafe-eval` is disallowed). Runs `defineMaterial()` live on **rigid meshes, GPU-skinned characters, and scattered foliage** on WebGPU & WebGL 2, with live `uniform()` updates via `viewer.setUniform()`, CSE, static hoist analysis, and `SourceTag` attribution. |
| **Mathematical Geometry + Derivatives** | `@gelatin/engine/geom` | `raw()` escape hatch plus `bevelBox`, `sphere`, `cylinder`, `torus`, `plane`, `lathe`, `extrude2D`, `loftSpline`, `tubeSpline`, `involuteGear`, beveled 3D vector typography `text3D`, `terrainMesh`, and watertight `sdfMesh` (Surface Nets + 6-ray SDF AO)—every generator emits automatic vertex `curvature` & `cavityAO`. |
| **Spatial & Kinematic Constraint Solver** | `@gelatin/engine/constraints` | General solver for layouts (`on`, `against`, `span`, `ground`, `facing`, `align`, `clearance`, `avoid`) and mechanisms (`coaxial`, `tangent`, `gearRatio`, `revolute`) with 15-axis SAT OBB checks, rotated bounds, unsatisfied/typo conflict diagnostics, and 2.5D A* swept-capsule reachability. |
| **4-Layer Non-Destructive IR & Pins** | `@gelatin/engine/ir` | `base → layout → patches → pins` (`space: "world" \| "socket"`). Dry-run `planPatch` detects pin clearance conflicts and regressions atomically, synthesizes remediations (`asymmetric_expand`, `rebind_pin`), preserves anchor-relative saves, and supports exact-hash lossless undo. |
| **WebGPU Cinema Render Graph** | `@gelatin/engine/gpu` | **Zero optional WebGPU features, zero COOP/COEP, lazy pipeline compilation.** Reversed-Z HDR with **4× MSAA**, **Radiance `.hdr` HDRI IBL** (`setHDRI()` GPU compute PMREM + irradiance), **TAA (`setTAA`)**, **SSR (`setSSR`)**, **Early-Z sky**, **Forward+ 256 clustered dynamic point/spot/directional lights**, **GPU auto-instancing**, **native-resolution external PBR texture arrays** (`whenTexturesReady()`, `getLoadErrors()`), **2-cascade rotated-Vogel PCF CSM**, **half-res screen-space AO + SSGI diffuse bounce**, **3-level Dual-Kawase Bloom**, blended `wboit` transparency, GPU skinning & morphs, live `defineMaterial()` PBR pipelines, GPU procedural PBR `Texture2DArray` baker (10 built-in layers including `'foliage'`), Beer-Lambert dispersive glass, Gerstner ocean, AgX tonemapping, **9** unified environment presets, 8 AOV modes, plus raw WGSL `addComputePass` / `addRenderPass` / `addShadowPass` / `addPickPass`. |
| **Nanite-Style GPU Meshlets & Cluster-LOD** | `@gelatin/engine/meshlet` | **Optional subpath (`0 KB` in core; WebGPU only).** Garland-Heckbert QEM simplifier with position-welded topology builds 64-triangle Morton-sorted clusters and up to 7 LOD levels (`buildMeshletHierarchy`, plus `splitMeshIntoTiles` / `buildTiledMeshletAssets` for large terrains). Runs 2-stage GPU frustum + LOD + normal-cone + toggleable GPU Hi-Z occlusion culling (`dispatchWorkgroupsIndirect`), 2-cascade CSM shadows, GPU picking, and 1:1 CPU cut evaluation (`evaluateMeshletCutCPU`). On WebGL 2 / Software fallbacks, warns once and returns `{ supported: false }`. |
| **Zero-Dep Spatial World & Optional Rapier Physics** | `@gelatin/engine/sim` | **Optional subpath (`0 KB` in core).** Zero-dependency `createSpatialWorld()` with flat spatial-midpoint BVH trimeshes (`createBVH`), exact 2D-DDA heightfields (`createHeightfieldCollider`), `raycast`, `sphereCast`, `overlapBox`/`overlapSphere`, swept-capsule `createCharacterController` (stair step-up, slope limits, wall slide, moving-platform carry, coyote jump), exact `enter`/`stay`/`exit` triggers, `createReplayRecorder`, and bit-exact `snapshot()`/`restore()`. For full rigid-body dynamics, pass an initialized optional `@dimforge/rapier3d-compat` module to `createPhysicsWorld({ rapier: RAPIER })` or `attachRapierPhysics(RAPIER, scene, viewer)`. |
| **glTF 2.0 (KTX2 + Meshopt), Skinning & FX** | `/gltf`, `/anim`, `/fx` | **Optional subpaths (`0 KB` in core).** Zero-dep **GLB 2.0 / glTF 2.0** importer & exporter (`loadGLB`, `loadGLTF`, `exportGLB`) supporting external `.gltf` buffers/images, **`EXT_meshopt_compression`** (v0/v1 vertex/index/filters), **`KHR_mesh_quantization`**, **`KHR_texture_basisu`** (KTX2 container + uncompressed RGBA/RGB/RG/R/RGBA16F + Zlib inflation + `ktx2Transcoder` hook for BasisLZ/UASTC/block formats), `dracoDecoder(bytes, ext, prim, json)` hook, and `asset.warnings` (`@gelatin/engine/gltf`); zero-GC **skeletons, slerp blend trees, `solveTwoBoneIK`, `applyTwoBoneIK`** (`@gelatin/engine/anim`); **WebGPU compute particles** (warns with `supported: false` on fallbacks) & **3D HRTF spatial audio** (`@gelatin/engine/fx`). |
| **Zero-Crate SIMD128 Rust WASM** | `@gelatin/engine/wasm` | Optional lazy-loaded `terrain.wasm`, `solid.wasm`, and `spatial.wasm` routed by `selectExecutionBackend`, with pure-JS fallbacks. Use `setWasmBaseUrl(url)` or Vite `optimizeDeps.exclude: ['@gelatin/engine']` when bundling for dev servers. |
| **Unified Viewer, Live Edits & AI-Native APIs** | `@gelatin/engine/viewer`, `types/` | `mountViewer()` & `<gelatin-viewer>` with `WebGPU → WebGL 2 → Software` fallback (WebGL 2 & Software are explicit fallback tiers that warn once per unsupported WebGPU feature), live incremental scene edits (`add`, `remove`, `setVisible`, `setMesh`, `setTexture`, `setUniform`, `updateTransform`, `updateMaterial`), AI-native `inspect()`, deterministic `advance(seconds)`, `project(idOrPoint)`, serialized `pickAt(x, y)`, `onDeviceLost`/`onDeviceRestored` callbacks, and strict `.d.ts` declarations for all 15 exports. |
| **CLI, Offline MCP & Migration Tool** | `gelatin.mjs`, `@gelatin/engine/agent` | 1:1 CLI + path-restricted offline stdio MCP server (writes `.png` files only inside cwd/`--root`, refuses overwriting non-PNG files, enforces size/depth/part limits), physical/optical scene linter, zero-GPU proof `stills`, and `port --analyze` Three.js migration analyzer. |

---

## Bundlers, CSP & Security Notes

- **Vite dev server & esbuild (`PKG-4`):** WASM kernels resolve relative to `import.meta.url`. In Vite dev mode, exclude `@gelatin/engine` from dependency pre-bundling:
  ```js
  // vite.config.js
  export default { optimizeDeps: { exclude: ['@gelatin/engine'] } };
  ```
  Alternatively (for custom esbuild bundles or CDN-hosted kernels), copy `dist/kernels/*.wasm` to your public assets directory and call `setWasmBaseUrl('/kernels/')` before calling `loadAllWasm()`.
- **Content Security Policy (`PKG-3`):** `defineMaterial()` never invokes `new Function()` at definition time. On WebGPU and WebGL 2, materials execute purely as WGSL / GLSL shaders; on CPU evaluation, `emitJS()` compiles lazily and automatically falls back to a CSP-safe AST interpreter if `unsafe-eval` is blocked.
- **`<gelatin-viewer src>` security:** URLs ending in `.json` are fetched as static JSON data; any other `src` URL is loaded via dynamic ES module `import()`. Never pass untrusted user-supplied URLs directly to the `src` attribute.

---

## Measured Wire Sizes (esbuild browser ESM minify + Brotli q11)

Measured locally on Node v22.16 against Three.js r187 (`151.90 KB` Brotli):
- **WebGPU Cinema Core (`src/gpu`):** `66.91 KB` Brotli (**2.27× smaller** than Three.js r187)
- **Unified Viewer (`src/viewer` — WebGPU + WebGL 2 + Software):** `103.80 KB` Brotli (**1.46× smaller** than Three.js r187)
- **Full Runtime (`src/index` — all core JS subsystems):** `174.08 KB` Brotli
- **Optional Tree-Shakeable Subpaths (`0 KB` unless imported):**
  - `@gelatin/engine/gltf` `34.33 KB` · `@gelatin/engine/meshlet` `41.32 KB` · `@gelatin/engine/anim` `12.72 KB` · `@gelatin/engine/fx` `11.66 KB` · `@gelatin/engine/sim` `17.97 KB` Brotli
- **Optional Lazy WASM Kernels (`0 KB` unless invoked):**
  - `terrain.wasm` `17.70 KB` · `solid.wasm` `24.24 KB` · `spatial.wasm` `16.85 KB` (`58.79 KB` total Brotli)

---

## Quick Start

```bash
npm install
npm test               # runs unit, integration, procedural, glTF, HDRI, meshlet & anti-mutation hardening suites
npx tsc --noEmit       # validates strict TypeScript .d.ts declarations across all 15 exports
npm run verify:gpu     # hardware WebGPU + WebGL 2 pixel assertions (Chrome/Edge)
npm run bench          # head-to-head CPU scene build & memory benchmark
npm run bench:gpu      # head-to-head hardware GPU benchmark vs Three.js r187
npm run serve          # opens live showcases at http://127.0.0.1:4174/
node gelatin.mjs help  # CLI & offline MCP tools
```
