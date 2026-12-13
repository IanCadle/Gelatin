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
| `/gpu` | The WebGPU renderer: HDR photos as light, soft shadows, up to 256 lights, reflections, glass, water, bloom, your own compute and draw passes. |
| `/viewer` | `mountViewer()`, and `<gelatin-viewer>` once you call `defineGelatinElement()`: camera, live edits, and ways to check what is on screen. |
| `/wasm` | Faster erosion, scattering and shape meshing. Optional: JavaScript does the same without it. |
| `/gltf` | Load and save glTF models, also Meshopt, quantized and KTX2 ones. Draco and Basis need a decoder you pass in. |
| `/anim` | Play, blend and fade animations; reach with two-bone limbs. |
| `/sim` | Ray casts, triggers and a walking character. With [Rapier](https://rapier.rs) also falling, bouncing bodies. |
| `/fx` | Particles on the graphics card (WebGPU only) and sound with a place in the world. |
| `/meshlet` | Meshes of millions of triangles, with detail picked on the graphics card (WebGPU only). |
| `/agent` | A scene checker and an MCP server, also as `node gelatin.mjs`. |

WebGL 2 and the software renderer draw less than WebGPU: no HDR photos, added lights, bloom, reflections of the scene or images other than the colour texture, and the software renderer also has no shadows, bumps or moving skins. They warn once for each thing they leave out; `llms.txt` has the full list.

## Download size

One ball on screen, everything that is loaded until it shows, minified and compressed with Brotli:

| Engine | Size |
| :--- | ---: |
| Gelatin 4, drawing with WebGPU | 84 KB |
| Gelatin 4, drawing with WebGL 2 | 58 KB |
| three.js r187, WebGL 2 only | 108 KB |
| three.js r187, WebGPU and WebGL 2 | 177 KB |

These use `import { sphere }`. With `geom.sphere` the bundler may keep every shape, which adds 22 KB.

The first download is 24 KB of that; the renderer follows when the page knows which one it needs. The bundler has to split code at `import()`, as Vite and Rollup do.

`/gltf`, `/anim`, `/sim`, `/fx`, `/meshlet` and `/agent` add nothing until you import them. `npm run build` prints every size.

## Bundlers and security

- **Vite's dev server** moves files, and then the WASM kernels are not found. Leave the engine out of that step:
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
npm run test:shared    # the same small scenes and checks on WebGPU and WebGL 2, in Chrome, drawn on the processor
npm run verify:gpu     # checks real pixels in Chrome, on your graphics card
npm run bench          # building a scene, against three.js
npm run bench:gpu      # drawing it, against three.js
npm run serve          # the examples, at http://127.0.0.1:4174/
node gelatin.mjs help  # the command line
```
