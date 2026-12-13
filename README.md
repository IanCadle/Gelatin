# Gelatin 4 (`@gelatin/engine`)

**AI-native, zero-dependency programmable WebGPU/WASM 3D engine** built from the ground up so AI coding agents and developers can invent arbitrary 3D geometry, materials, mechanisms, compute simulations, and interactive worlds—with cinema-grade visuals on frame 1, tiny wire downloads, and source-mapped AI self-verification.

> **For AI Agents:** Start with [llms.txt](./llms.txt) (`< 2,500` tokens, static prompt-cache-safe) or run `node gelatin.mjs help`.

---

## Core Superpowers (Zero Hardcoded Scenes in Core)

| Capability | Module | Why It Exists |
| :--- | :--- | :--- |
| **Unified GPU/CPU Field Compiler** | `@gelatin/engine/field` | Write one math/material/SDF graph → compiles to **WGSL + GLSL 300 es + bit-exact CPU JS** (`3.08e-7` parity) with automatic CSE, static `Texture2DArray` hoist reports, and `SourceTag` attribution. |
| **Mathematical Geometry + Derivatives** | `@gelatin/engine/geom` | `raw()` escape hatch **+** `bevelBox`, `lathe`, `extrude2D`, `loftSpline`, `tubeSpline`, `involuteGear`, watertight `sdfMesh` (Surface Nets + 6-ray SDF AO), and multi-order `tree3D`—every mesh outputs automatic vertex `curvature` & `cavityAO`. |
| **Spatial & Kinematic Constraint Solver** | `@gelatin/engine/constraints` | General solver for both worlds (`on`, `span`, `ground`, `clearance`, `avoid`) and precision mechanisms (`coaxial`, `tangent`, `gearRatio`, `revolute`) + 15-axis SAT OBB checks & swept-capsule reachability. |
| **4-Layer Non-Destructive IR & Pins** | `@gelatin/engine/ir` | `base → layout → patches → pins` (`space: "world" | "socket"`). Dry-run `planPatch` catches pin clearance conflicts atomically, synthesizes remediations (`asymmetric_expand`, `rebind_pin`), preserves anchor-relative saves, and supports exact-hash lossless undo. |
| **WebGPU Cinema Render Graph** | `@gelatin/engine/gpu` | **Zero optional WebGPU features, zero COOP/COEP.** Reversed-Z HDR, 2.2 ms GPU procedural PBR `Texture2DArray` baker (0 PNGs), Rayleigh/Mie sky + volumetric clouds + studio softboxes, `2048²` PCF shadows, Cook-Torrance GGX + anisotropic brushed metal + clearcoat, Beer-Lambert dispersive glass, 6-wave Gerstner ocean, GPU frustum-culled `drawIndexedIndirect`, Bloom + AgX, 8 AOV modes, plus raw WGSL `addComputePass` / `addRenderPass` hooks. |
| **Zero-Crate SIMD128 Rust WASM** | `@gelatin/engine/wasm` | Optional lazy-loaded `terrain.wasm` (`17.70 KB` — erosion + 2D EDT + Eikonal), `solid.wasm` (`24.09 KB`), and `spatial.wasm` (`16.51 KB` Brotli) routed by a hardware cost model (`js` vs `wasm` vs `webgpu`). |
| **Unified Viewer + Fallbacks** | `@gelatin/engine/viewer` | `mountViewer()` & `<gelatin-viewer>` with automatic `WebGPU → WebGL 2 → Software Rasterizer` fallback, orbit/a11y camera, `pickAt`, and context-loss recovery. |
| **CLI, Offline MCP & Migration Tool** | `gelatin.mjs`, `@gelatin/engine/agent` | 1:1 CLI + sandboxed offline stdio MCP server, 9-category physical/optical linter, zero-GPU proof `stills`, and `port --analyze` Three.js migration analyzer. |

---

## Measured Numbers (Verified Locally on Node v22.16 & RTX 3060 Hardware WebGPU)

### Wire Download Size (esbuild browser ESM minify + Brotli q11)
- **WebGPU Cinema Core (`src/gpu`):** `38.85 KB` Brotli (**3.68× smaller** than full Three.js r180 at `142.91 KB`)
- **Unified Viewer (`src/viewer` — WebGPU + WebGL 2 + Software):** `64.67 KB` Brotli (**2.21× smaller** than Three.js r180)
- **Full Runtime (`src/index` — all JS subsystems):** `113.21 KB` Brotli (**1.26× smaller** than Three.js r180)
- **Optional Lazy WASM Kernels (all 3 combined):** `58.30 KB` Brotli (`0 KB` downloaded unless invoked)

### Live Hardware WebGPU Showcases (`1280×720`, 0 Console/Validation Errors)
- **Beacon Cove** (`837.6K tris`, `25,122` instances, eroded cliffs, Gerstner ocean, 3D pines, Fresnel lighthouse, live 4-layer IR bridge widen + pin conflict resolution): **60 fps · 0.20–0.30 ms CPU submit**
- **Chronograph Caliber G4** (`56.9K tris`, 5 mathematically meshed involute gears, radial sunburst titanium dial, blued hairspring, curved optical sapphire crystal): **60 fps · 0.10–0.20 ms CPU submit**
- **100K GPU Compute Nebula** (`100,000` curl-field particles via author `addComputePass` + `addRenderPass`, `0` CPU per-frame particle loop): **60 fps · 0.10–0.30 ms CPU submit**

---

## Quick Start

```bash
npm install
npm run check          # compiles Rust SIMD128 WASM + runs node:test + enforces Brotli size gates
npm run bench          # runs head-to-head Gelatin 4 vs Three.js r180 benchmark
npm run serve          # opens all 3 live showcases at http://127.0.0.1:4174/
node scripts/capture-webgpu.mjs  # headless hardware WebGPU proof-still capture
node gelatin.mjs help  # CLI & offline MCP tools
```
