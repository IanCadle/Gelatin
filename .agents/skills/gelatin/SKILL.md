---
name: gelatin
description: Build, edit, and verify procedural 3D scenes, shaders, worlds, and games with Gelatin (@gelatin/engine) across WebGPU, WebGL 2, CPU software, WASM SIMD128, and gelatin-native.
---

# Gelatin (`@gelatin/engine`) Agent Skill

Gelatin is a zero-dependency, LLM-first 3D engine for WebGPU, WebGL 2, headless CPU software rendering, optional `#![no_std]` WASM SIMD128 kernels, and the companion Rust/`wgpu` runtime (`gelatin-native`).

## Single Source of Truth (Read First)

Do not guess API names or signatures. Before authoring or modifying Gelatin code, read:

1. [`llms.txt`](../../../llms.txt) — concise, complete API reference, module map, and backend fallback matrix.
2. [`llms-cookbook.txt`](../../../llms-cookbook.txt) — verified copy-pasteable recipes (every code block is executed and type-checked by CI).

## Recommended Agent Loop

1. **Author with named imports & procedural primitives:**
   - Import only the named symbols you need (`import { createScene, mountViewer, sphere } from '@gelatin/engine'`) so bundlers tree-shake unused generators and optional subpaths (`/gltf`, `/anim`, `/sim`, `/fx`, `/meshlet`, `/world`, `/bake`, `/react`, `/agent`).
   - Author procedural materials and vertex displacement once via `defineMaterial` (`@gelatin/engine/field`) — one graph compiles cleanly to WGSL, GLSL 300 es, and CPU JavaScript.
   - Use declarative spatial and kinematic constraints (`constrain`, `solveConstraints` from `@gelatin/engine/constraints`) instead of manual magic-number offsets so placement reports exact `errorMeters` and `errorDegrees`.
   - Keep gameplay and simulation logic free of DOM globals so scenes run cleanly across browser, headless software verification, and `gelatin-native`.

2. **Check capabilities & VRAM honestly:**
   - Call `viewer.capabilities()` (a method) before enabling optional features (`vsm`, `gi: 'ddgi'`, `taau`, `rayQuery`, `nativeUpscalers`).
   - Enable `trackVram: true` during development and read `viewer.getTelemetry().vramLedger` to enforce explicit live/peak VRAM budgets and catch leaks across scene switches and `viewer.setMsaaCount(1 | 4)`.

3. **Verify headlessly before handing off:**
   - Use the built-in MCP `2025-11-25` server (`node gelatin.mjs mcp`) — run `gelatin_lint` for framing/overlap/grounding diagnostics and `gelatin_render_still` (`backend: "software"` for zero-GPU visual checks or `"webgpu"` for optical sign-off, with `includeBase64: true` and AOV modes like `beauty`, `normal`, `depth`, `pickId`).
   - Keep `llms.txt` and TypeScript declarations (`types/index.d.ts`) as the authoritative contract for every option and return type.
