# Gelatin: guide for agents

To **use** the engine, read [`llms.txt`](./llms.txt), then take what you need from [`llms-cookbook.txt`](./llms-cookbook.txt). Every option is described in `types/*.d.ts`.

This file is for **changing** the engine.

> **Standing rule — NO WORKAROUNDS:** Never work around engine bugs, shader divergences, or API limitations in scene, app, showcase, benchmark, or test code — always fix every issue properly at its root inside `@gelatin/engine`, with a regression test that failed before the fix.

## Commands
```bash
npm test                                      # all tests, without a graphics card
npm run check:types                           # the type declarations, and the code in the docs against them
npm run check:rules                           # unused public names, silent catches, worker-safe imports, doc paths, private fields
npm run check:compat                          # SemVer public API & ABI backwards-compatibility lock (scripts/api-surface.json)
npm run build                                 # bundles, and their size limits
npm run setup:hooks                           # enables local .githooks/pre-push gate for pushes to main and v* tags
npm run test:shared                           # the same small scenes and checks on WebGPU and WebGL 2, in Chrome, drawn on the processor
npm run verify:gpu                            # real pixels in Chrome, on the graphics card
npm run bench:gpu                             # GPU frame-time benchmark suite, on the graphics card
node gelatin.mjs help                         # check, plan-patch, stills, schema, bake, build-meshlets, mcp
```
- `node gelatin.mjs stills scene.ir.json --out ./stills --aov beauty,pickId` draws without a graphics card, so use it to look at a scene.
- The MCP server has `capabilities`, `lint`, `plan_patch`, `apply_patch`, `render_still`, `check_walkability`, and `step_sim`. It reads and writes only inside `--root` (default: the current folder), and writes only `.png` files.

## Where things are
Each folder in `src/` is one import, and `types/` has a file of the same name.
- `core`: scenes, names and defaults of every setting, colours, transforms, lookups by id, random numbers, continuous solar environments (`environmentAtTimeOfDay`, `lerpEnvironment`). Other modules take these from here and do not keep copies.
- `field`: the graph compiler behind `defineMaterial`. One graph becomes WGSL, GLSL and JavaScript.
- `geom`: shapes. Every mesh carries curvature, cavity, wind and thickness per vertex.
- `constraints`: the placement solver. `ir`: scenes as JSON, built on it. `agent`: the checker and the MCP server, built on both.
- `gpu`: the WebGPU renderer. `viewer`: `mountViewer`, the WebGL 2 and software renderers, live edits.
- `react`: SSR-safe React 18/19 StrictMode viewer hook and canvas adapter (zero hard `react` runtime dependency).
- `@gelatin/engine/react`: `createGelatinReact`, `useGelatinViewer`, `mountViewerWithAbort`, `isAbortError`
- `gltf`, `anim`, `sim`, `fx`, `meshlet`, `bake`: optional, and nothing in the root import may import them.
- `wasm`: loads `dist/kernels/*.wasm`, built from `crates/`. Each kernel has a JavaScript copy that gives the same result.
- `scripts/chrome.mjs` and `scripts/frames.mjs`: headless Chrome harness, cross-process GPU mutex, and frame tools.
- `@gelatin/engine/testing`: `openChrome`, `serve`, `acquireGpuLock`, `withGpuLock`, `isPidAlive`, `DEFAULT_GPU_LOCK_PATH`, `ROOT`, `sleep`, `flag`, `option`

## Rules
- Metres, right-handed, Y up, triangles counter-clockwise from outside. Angles in radians, except sun angles and `maxSlopeDeg`.
- No dependencies at run time. Rapier (`@gelatin/engine/sim`) and React (`@gelatin/engine/react`) are passed in by the user.
- **Locked Policy R1 (WebGPU baseline + feature-detected accelerators):** Baseline WebGPU 1.0 is mandatory on every code path, and the renderer may never require special page headers (COOP/COEP are permitted only on local benchmark/test pages, never in production apps). Optional WebGPU accelerators — `texture-compression-bc`, `texture-compression-etc2`, `texture-compression-astc`, `subgroups` (validated across subgroup sizes 8, 16, 32, and 64), `shader-f16`, and `primitive_index` — may be requested **only** when `adapter.features.has(...)` reports them, and every accelerated path **must** maintain a baseline WGSL 1.0 twin verified with all optional features force-disabled in CI. Never bind baseline-illegal `STORAGE_BINDING` formats (`rg8unorm`, `r8unorm`, `rg16float`, `rg16uint`) and stay within baseline WebGPU 1.0 limits (`<= 8` storage buffers and `<= 16` sampled textures per shader stage, `<= 4` bind groups).
- **Code-splitting & zero-side-effect packaging:** `package.json` declares `"sideEffects": false`; modules in `src/` must not perform work at import time, `@gelatin/engine/react` must remain SSR-safe (no top-level `window`, `document`, or `Worker` access), and heavy optional GPU passes/features must stay behind lazy dynamic `import()` boundaries so `npm run build` Brotli budgets hold.
- **Strict SemVer & Backwards-Compatibility Contract (`npm run check:compat`):** `@gelatin/engine` is public at `1.x`. Within the same major version, **never** remove or rename a `package.json` subpath export, runtime export, TypeScript symbol, interface/class member, make an optional option required, add a new required property to any input/options interface, or change `WASM_ABI_VERSION` / `G4PACK_VERSION` / binary magic headers. Prefer additive opt-in options; if an API must be replaced, keep the old name working with a `warnOnce()` deprecation notice for at least one minor release and remove it only in the next major (`2.0.0`) with a migration entry in `CHANGELOG.md`. `node scripts/check-compat.mjs --update` accepts additive changes only and refuses breaks on the same major; `--update-major` requires a bumped `package.json` major and matching `CHANGELOG.md` section. Whenever WGSL contracts or `WASM_ABI_VERSION` change, keep companion repos (`gelatin-native` and `gelatin-three-bridge`) aligned.
- **PR-only `main` guardrail (`enforce_admins: true`):** `main` blocks all direct pushes (including repo admins) and refuses to merge any PR until the branch is up to date with `main` and all 5 GitHub Actions CI checks pass (`Fresh-Clone JS + TypeScript` on Ubuntu & Windows, `Rust WASM + Full Check + TypeScript` on Ubuntu & Windows, and `Shared tests in Chrome`). Always push changes to a feature branch, open a PR (`gh pr create`), and arm auto-merge (`gh pr merge --auto --squash`) so nothing failing CI can ever reach `main`.
- **Release & npm Publish Checklist:** Whenever bumping `package.json` (and `src/core/version.mjs`, `package-lock.json`, `CHANGELOG.md`, `README.md`, `llms.txt`) to cut a release: (1) pass all 7 `.githooks/pre-push` gates, `npm run test:pack`, and 5/5 GitHub Actions CI, (2) tag & publish the GitHub Release (`v<ver>`) attaching `gelatin-engine-<ver>.tgz` — this automatically triggers `.github/workflows/publish-npm.yml` via npm OIDC Trusted Publishing (provenance-signed, zero tokens), (3) confirm `npm view @gelatin/engine version` reflects `<ver>`, and (4) sync `gelatin-native` (`node scripts/extract-shaders.mjs`) if WGSL changed and rebuild `gelatin-website` (`node build.mjs`).
- **Zero silent failures:** Never fail silently — throw on broken contracts or unrecoverable errors, or warn once with a concrete fix and surface omitted features / load errors explicitly. Every empty `catch` must explain why ignoring the error is safe (`npm run check:rules`).
- One name per setting, and one place that owns it.
- No demo content in `src/`. Scenes go in `examples/`, test models in `test/helpers/`.
- A fix comes with a test that failed before it. When you change an option, change `types/`, and the docs where they mention it; `test/docs.test.mjs` runs them. What breaks old code also gets a line in `CHANGELOG.md`.
