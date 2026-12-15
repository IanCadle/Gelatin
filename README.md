# Gelatin 4 (`@gelatin/engine`)

A 3D engine for the web that people and AI agents can both use well. You describe a scene in a few lines; it draws with WebGPU, and falls back to WebGL 2 and then to a software renderer. No dependencies, and types for everything.

- **AI agents:** read [llms.txt](./llms.txt) first. It is short, and it is enough to build a scene.
- **Recipes to copy:** [llms-cookbook.txt](./llms-cookbook.txt).
- **Old code that no longer works:** [CHANGELOG.md](./CHANGELOG.md), as tables of old and new names.

Every code block in this file, `llms.txt` and the cookbook is run by the tests.

```js
import { createScene, geom, mountViewer } from '@gelatin/engine';
const scene = createScene({ preset: 'studio' });
scene.add('ball', geom.sphere(0.5), { id: 'paint', color: '#c0392b', roughness: 0.3 }, { pos: [0, 0.5, 0] });
await mountViewer('#stage', scene, { autoFrame: true });
```

## What is in it

| Import | What it does |
| :--- | :--- |
| `@gelatin/engine` | The main names of everything below down to `/wasm`. |
| `/core` | Scenes, colours, vectors and matrices, repeatable random numbers. |
| `/field` | Write a material or a shape once, as maths. It becomes WGSL, GLSL and JavaScript, and works on plain meshes, skinned models and scattered grass. |
| `/geom` | Boxes, spheres, lathes, extrusions, tubes, gears, terrain, 3D text, and closed meshes from blended shapes. |
| `/constraints` | Place things by rule: on, against, facing, spanning, meshing gears. It says what went wrong and by how much. |
| `/ir` | A scene as JSON. Try an edit first, see what it would break, undo it exactly. |
| `/gpu` | The WebGPU renderer: HDR photos as light, soft shadows, up to 256 clustered lights, bilateral SSR, 1-pass compute bloom, glass, 3-cascade GPU iFFT ocean + caustics + shore bathymetry, and custom compute/draw passes. |
| `/viewer` | `mountViewer()`, and `<gelatin-viewer>` once you call `defineGelatinElement()`: camera, live edits, and ways to check what is on screen. |
| `/wasm` | Faster erosion, scattering, shape meshing, CLOD meshlets, and 8-wide CWBVH (`#![no_std]` SIMD128). Optional: JavaScript does the same without it. |
| `/gltf` | Load and save glTF models, including Meshopt, quantized, HDR KTX2, and built-in BasisU (UASTC/ETC1S) textures. Draco needs a decoder you pass in. |
| `/anim` | Play, blend, inertialize, and fade animations; additive layers, bone masks, root motion, DQS, 2-bone IK, and FABRIK. |
| `/sim` | Ray casts, triggers, `verifyWalkability`, XPBD `drapeCloth`/`dropToRest`, and a walking character. With [Rapier](https://rapier.rs) also falling, bouncing bodies. |
| `/fx` | Particles on the graphics card (WebGPU only) and spatial audio with HRTF budgets, occlusion, and procedural room reverb. |
| `/meshlet` | Meshes of millions to a billion triangles via 3-pass Direct VisBuffer, hybrid compute SW+HW raster (`swRaster`), out-of-core DAG streaming, & GPU-driven CLOD + Hi-Z culling (WebGPU only). |
| `/world` | Huge Worlds coordinators: 64-bit `256 m` `FloatingOrigin64`, `createWorldStreamer`, 6-level `VSM`, procedural `RVT`, Hillaire orbital `PlanetaryAtmosphereSystem` (`0 m -> 500 km`), and 2-cascade toroidal `DDGI`. |
| `/bake` | Cold-boot binary `.g4pack` scene snapshots with pre-solved transforms, textures, CLOD DAGs, and 8-wide CWBVH BLAS. |
| `/react` | SSR-safe React 18/19 StrictMode viewer hook (`useGelatinViewer`) and `<GelatinCanvas>` (pass your React module; zero runtime dependency). |
| `/agent` | A scene checker and MCP `2025-11-25` server, also as `node gelatin.mjs`. |
| `/testing` | Headless Chrome launcher and cross-process GPU mutex for automated visual/GPU verification. |

WebGL 2 supports PBR normal/ORM/AO/emissive maps, up to 64 forward lights, HDRI + L2 SH IBL, auto-instancing, orthographic cameras, and `setViews`, while skipping built-in `texture` patterns, `triplanar`, clouds, bloom, vignette, ambient occlusion, bounced light, SSR, and TAA. The software renderer also skips shadows, bumps, skinning, morphs, anisotropy, dispersion, HDRI, and added lights. Both warn once for each omitted feature; `llms.txt` has the full list.

## What's new in v1.4.0

- **Huge Worlds & Bleeding-Edge Rendering (`@gelatin/engine/world`, `src/gpu/`, `src/meshlet/`, `src/field/`):** Lazy opt-in hybrid compute SW+HW VisBuffer (`swRaster: 'auto'`, `< 24 px` desktop / `< 8 px` mobile TBDR), `OutOfCoreDagStreamer`, 6-level clipmap Virtual Shadow Maps (`shadows: 'vsm'`), procedural Runtime Virtual Texturing (`rvt: true`), 64-bit `256 m` sector-quantized `FloatingOrigin64` + `createWorldStreamer` + Hillaire (2020) `atmosphere: 'planet'` (`0 m → 500 km`), 2-cascade toroidal `gi: 'ddgi'`, and programmable `FieldGraph` vertex control flow (`Var`/`If`/`Loop`/`positionOffset`/auto-AD `vertexNormal`).
- **Photographic Camera, IR Generator Parity & SDF Primitives:** Off-axis photographic cameras (`principalOffset` + right-handed `roll`) across WebGPU, WebGL 2, `renderSoftware`, and IR; IR generator parity (`sweep`, `panel`, `convexHull3D`, `bevelBox` `omitFaces`/`uvMode`, `maxSdfResolution: 192`); and extended `sdfFromOps` + `solid.wasm` (`WASM_ABI_VERSION = 7`: `ellipsoid`, `cappedCone`, `roundBox`, `mirror`, `shell`).
- **Verified Release Gate (`0` errors):** `1136/1136` WASM + `1129/1129` pure-JS tests, `21/21` Brotli budgets, `18/18` `verify:gpu`, `69/69` `C-01`/`C-02`, `51/51` `C-03`, `24/25` wins vs Three.js `r187`, and `4/4` real-device BrowserStack PASS (Galaxy S25 Adreno 830, M1 Firefox Naga, iPhone 15 Pro Max, macOS Safari 26.4).

## Download size

One ball on screen, everything that is loaded until it shows, minified and compressed with Brotli-11:

| Engine | Size |
| :--- | ---: |
| Gelatin 4, drawing with WebGPU | ~93 KB |
| Gelatin 4, drawing with WebGL 2 | ~79 KB |
| three.js r187, WebGL 2 only | 108 KB |
| three.js r187, WebGPU and WebGL 2 | 177 KB |

These use `import { sphere }`. With `geom.sphere` the bundler may keep every shape, which adds ~22 KB.

The first download is ~30 KB of that; the renderer follows when the page knows which one it needs (`meshlet.wasm` adds ~28 KB only when CLOD meshlets are used). The bundler has to split code at `import()`, as Vite and Rollup do.

`/gltf`, `/anim`, `/sim`, `/fx`, `/meshlet`, `/world`, `/bake`, `/react`, `/agent`, and `/testing` add nothing until you import them. `npm run build` prints every size.

## Bundlers and security

- **Vite (`vite build` & `vite dev`):** Production `vite build` emits all 5 `.wasm` kernels into `dist/assets/` automatically with zero config. In **`vite dev`**, exclude `@gelatin/engine` from dependency pre-bundling so Vite serves `dist/kernels/*.wasm` directly:
  ```js
  // vite.config.js
  export default { optimizeDeps: { exclude: ['@gelatin/engine'] } };
  ```
  Or copy `dist/kernels/*.wasm` to your site and call `setWasmBaseUrl('/kernels/')` before `loadAllWasm()`.
- **Content Security Policy:** materials run as shaders. Where `unsafe-eval` is blocked, graphs that run in JavaScript use an interpreter instead.
- **`<gelatin-viewer src>`** reads a `.json` address as data and runs any other address as a module. Never give it an address from a user.

## Work on the engine

```bash
npm install
npm test               # all tests, without a graphics card
npm run check:types    # the type declarations, and the code in these docs against them
npm run check:rules    # unused public names, silent catches and the like
npm run build          # bundles, and their size limits
npm run test:pack      # packs .tgz and verifies external Node ESM + Vite build/dev + WASM loading
npm run setup:hooks    # enables local .githooks/pre-push release gate for main and v* tags
npm run test:shared    # the same small scenes and checks on WebGPU and WebGL 2, in Chrome, drawn on the processor
npm run verify:gpu     # checks real pixels in Chrome, on your graphics card
npm run bench          # building a scene, against three.js
npm run bench:gpu      # drawing it, against three.js
npm run serve          # the examples, at http://127.0.0.1:4174/
node gelatin.mjs help  # the command line
```
