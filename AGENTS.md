# Gelatin 4: guide for agents

To **use** the engine, read [`llms.txt`](./llms.txt), then take what you need from [`llms-cookbook.txt`](./llms-cookbook.txt). Every option is described in `types/*.d.ts`.

This file is for **changing** the engine.

## Commands
```bash
npm test                                      # all tests, without a graphics card
npm run check:types                           # the type declarations, and the code in the docs against them
npm run check:rules                           # unused public names, silent catches, one module in another's private fields
npm run build                                 # bundles, and their size limits
npm run test:shared                           # the same small scenes and checks on WebGPU and WebGL 2, in Chrome, drawn on the processor
npm run verify:gpu                            # real pixels in Chrome, on the graphics card
npm run bench:gpu                             # speed against three.js, on the graphics card
node gelatin.mjs help                         # check, plan-patch, stills, schema, mcp
```
- `node gelatin.mjs stills scene.ir.json --out ./stills --aov beauty,pickId` draws without a graphics card, so use it to look at a scene.
- The MCP server has `capabilities`, `lint`, `plan_patch`, `apply_patch` and `render_still`. It reads and writes only inside `--root` (default: the current folder), and writes only `.png` files.

## Where things are
Each folder in `src/` is one import, and `types/` has a file of the same name.
- `core`: scenes, names and defaults of every setting, colours, transforms, lookups by id, random numbers. Other modules take these from here and do not keep copies.
- `field`: the graph compiler behind `defineMaterial`. One graph becomes WGSL, GLSL and JavaScript.
- `geom`: shapes. Every mesh carries curvature, cavity, wind and thickness per vertex.
- `constraints`: the placement solver. `ir`: scenes as JSON, built on it. `agent`: the checker and the MCP server, built on both.
- `gpu`: the WebGPU renderer. `viewer`: `mountViewer`, the WebGL 2 and software renderers, live edits.
- `gltf`, `anim`, `sim`, `fx`, `meshlet`: optional, and nothing in the root import may import them.
- `wasm`: loads `dist/kernels/*.wasm`, built from `crates/`. Each kernel has a JavaScript copy that gives the same result.

## Rules
- Metres, right-handed, Y up, triangles counter-clockwise from outside. Angles in radians, except sun angles and `maxSlopeDeg`.
- No dependencies at run time. Rapier is passed in by the user.
- The renderer may not ask for optional WebGPU features or special page headers.
- Never fail silently: throw, or warn once and say what to write instead.
- One name per setting, and one place that owns it.
- No demo content in `src/`. Scenes go in `examples/`, test models in `test/helpers/`.
- A fix comes with a test that failed before it. When you change an option, change `types/`, and the docs where they mention it; `test/docs.test.mjs` runs them. What breaks old code also gets a line in `CHANGELOG.md`.
