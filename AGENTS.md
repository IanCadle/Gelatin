# Gelatin 4 — Agent Guide

Read [`llms.txt`](./llms.txt) first for the master compositional spec, decision router, and copy-paste recipes.

## CLI & Offline MCP
- `node gelatin.mjs help` — 1-screen superpower index & commands
- `node gelatin.mjs schema [ir|material|constraints|scene]` — progressive-disclosure schemas
- `node gelatin.mjs check <ir.json>` — schema + physical/spatial/optical lint (`<= 20` lines JSON)
- `node gelatin.mjs plan-patch <ir.json> <patch.json>` — dry-run 4-layer IR impact & pin conflicts
- `node gelatin.mjs stills <ir.json> --out ./stills --aov beauty,pickId` — zero-GPU PNGs + coverage
- `node gelatin.mjs port --analyze <three-file.js>` — Three.js / R3F `PortContract v1` report
- `node gelatin.mjs mcp` — offline stdio MCP (`capabilities`, `lint`, `plan_patch`, `apply_patch`, `render_still`, `port_analyze`)

## Verification
- `npm test` | `npm run check` | `node --check <file.mjs>`

## Modules
- `src/core/` — math, PRNG, `SourceTag`, `gelatin.scene.v2` SoA packer
- `src/field/` — unified WGSL / GLSL 300 es / CPU JS `defineMaterial` compiler
- `src/geom/` — parametric, `involuteGear`, `sdfMesh`, `tree3D`, `terrainMesh`, `raw`
- `src/constraints/` — 12 spatial/kinematic constraints, 15-axis OBB SAT, A* reachability
- `src/ir/` — 4-layer `gelatin.ir.v1`, atomic `planPatch`/`applyPatch`/`undoPatch`, save anchors
- `src/gpu/` — baseline WebGPU cinema graph, `Texture2DArray` baker, custom WGSL passes
- `src/viewer/` — `mountViewer`, `<gelatin-viewer>`, WebGL 2, zero-GPU software rasterizer
- `src/wasm/` — lazy loader & JS fallback for `dist/kernels/*.wasm`
- `src/agent/` — scene linter, Three.js analyzer, offline stdio MCP server

## Invariants
- Right-handed Y-up metres, CCW outward winding.
- Dielectric linear luminance `[0.03, 0.90]`; glass: `layer: 'glass'`, `depthWrite: false`, physical `ior`.
- Zero optional WebGPU features, zero COOP/COEP, zero external runtime deps.
