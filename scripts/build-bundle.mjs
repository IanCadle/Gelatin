// What a visitor downloads: every public entry and one small page, minified and compressed as a web server sends them (brotli 11).
//
// Code that is loaded with `import()` is a file of its own, fetched only when it is needed, so it is not part of the first
// download. It is measured here by leaving those files out, and then again with the ones that a page fetches next. This is the
// split that Rollup makes, to within a few KB. esbuild's own `splitting` is much coarser: it puts a whole file in the first
// download when both the page and a late part can reach it, so the early part of an esbuild page is nearly all of it.
import { build } from 'esbuild';
import { brotliCompressSync, constants as zlib } from 'node:zlib';
import { existsSync, readFileSync } from 'node:fs';

const brotliKB = (bytes) => brotliCompressSync(bytes, { params: { [zlib.BROTLI_PARAM_QUALITY]: 11 } }).length / 1024;

/** Size of `code` in KB, without the files behind an `import()`, except the ones that `fetched` matches. */
async function measure(code, fetched = null) {
  const { outputFiles } = await build({
    stdin: { contents: code, resolveDir: process.cwd(), loader: 'js' }, write: false,
    bundle: true, minify: true, format: 'esm', platform: 'browser', target: 'es2022', external: ['node:*'],
    plugins: [{
      name: 'late-parts',
      setup: ({ onResolve }) => onResolve({ filter: /^\./ }, ({ kind, path }) => {
        const late = kind === 'dynamic-import' && !fetched?.test(path);
        return late ? { path, external: true } : null;
      }),
    }],
  });
  return { raw: outputFiles[0].contents.length / 1024, kb: brotliKB(outputFiles[0].contents) };
}

let failed = false;
function row(name, { raw, kb }, limit) {
  const ok = !limit || kb <= limit;
  if (!ok) failed = true;
  console.log(`${!limit ? '    ' : ok ? 'PASS' : 'FAIL'}  ${name.padEnd(46)} raw=${raw.toFixed(2).padStart(7)} KB  brotli=${kb.toFixed(2).padStart(6)} KB${limit ? `  (limit ${limit} KB)` : ''}`);
}

// Hygiene guardrails (never override visual quality or runtime speed — keep Gelatin dramatically lighter than Three.js while avoiding byte-golfing).
console.log('\n=== Whole entries, every export in use, without what they load later ===');
for (const [name, entry, limit] of [
  ['@gelatin/engine', 'index', 206], // Stage 4 combined budget (4.2-4.7, measured 204.22 KB + ~1.8 KB per Section 1.6)
  ['@gelatin/engine/viewer', 'viewer/index', 24],
  ['@gelatin/engine/gpu', 'gpu/index', 89], // Stage 4 combined GPU budget (4.2-4.7, measured 87.28 KB + ~1.7 KB per Section 1.6)
  ['@gelatin/engine/gltf', 'gltf/index', 57], // raised 55 -> 57 KB (measured 55.36 KB + ~1.6 KB) for the exporter fixes of v1.9.0; v4.0: HDR KTX2, meshopt COLOR, variants, animation_pointer, node_visibility (BasisU/Zstd lazy)
  ['@gelatin/engine/anim', 'anim/index', 28], // v4.0: inertialization, additive layers, bone masks, root motion, DQS, FABRIK
  ['@gelatin/engine/fx', 'fx/index', 24], // v4.0: analytical curl + compaction + depth fade + Sabine/Eyring room reverb + HRTF budget + occlusion
  ['@gelatin/engine/meshlet', 'meshlet/public', 60], // Stage 6.6 G-buffer MRT meshlet support (measured ~58.02 KB + ~2 KB per Section 1.6)
  ['@gelatin/engine/world', 'world/index', 61], // raised 58 -> 61 KB (measured 59.59 KB + ~1.4 KB): the shared colour reader now reads DDGI lamp colours; v1.4 + ray-scene parity: raised 55 -> 58 KB (measured 56.26 KB + ~1.7 KB) for DDGI HDRI/lamps/multi-bounce + ray-scene parity (vertex colour, albedo texture & cutout sampling, scatter tints)
  ['@gelatin/engine/sim', 'sim/index', 50], // raised 48 -> 50 KB (measured 48.49 KB + ~1.5 KB) for the resting-contact, slope and teleport fixes of v1.9.0; v4.0: 16-bin SAH BVH, GJK-Ray, DynamicAABBTree, verifyWalkability, XPBD drapeCloth/dropToRest
  ['@gelatin/engine/bake', 'bake/public', 125], // v4.0 + 7.6 + 7.8 + 4.5: raised 122 -> 125 KB (measured 122.69 KB + ~2.3 KB) for Section 10 baked-lighting RGB9E5/SkyVis16 codec & sun-layer switching (heavy baker & visitor loadSceneSnapshot codec are lazy-loaded!)
  ['@gelatin/engine/react', 'react/index', 5], // v4.0: SSR-safe React 18/19 StrictMode adapter (zero runtime react dep)
]) row(name, await measure(`export * from './src/${entry}.mjs';`), limit);
row('@gelatin/engine/bake (loadSceneSnapshot only)', await measure(`export { loadSceneSnapshot } from './src/bake/public.mjs';`), 24);

// One red ball under a light, with named imports.
const gelatinBall = `import { createScene, sphere, mountViewer } from './src/index.mjs';
const s = createScene({}); s.add('a', sphere(1), { color: '#f00' }); mountViewer(document.body, s);`;
const gelatinWebgpuMeshlet = `import { createScene, sphere, mountViewer } from './src/index.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from './src/meshlet/public.mjs';
const s = createScene({}); const m = sphere(1);
mountViewer(document.body, s).then((v) => attachMeshletRuntime(v, { assets: [buildMeshletHierarchy(m)], instances: [{ pos: [0, 0, 0] }] }));`;
const threeBall = (from, renderer) => `import { Scene, Mesh, SphereGeometry, MeshStandardMaterial, ${renderer}, PerspectiveCamera, DirectionalLight } from '${from}';
const s = new Scene(); s.add(new Mesh(new SphereGeometry(1), new MeshStandardMaterial({ color: 0xff0000 })), new DirectionalLight());
const r = new ${renderer}(); document.body.append(r.domElement); r.render(s, new PerspectiveCamera());`;

console.log('\n=== A page with one ball ===');
const first = await measure(gelatinBall), drawing = {};
row('gelatin, first download', first, 32);
for (const [backend, files, limit] of [['WebGPU', /gpu/, 95], ['WebGL 2', /webgl2|software/, 87]]) { // Hygiene guardrails; Stage 5 raised WebGL 2 83 -> 85 KB, Stage 7 + 4.7 raised 85 -> 87 KB per §1.6 (Stage 7 baseline sat at 84.83/85 KB; measured 85.47 KB + ~1.5 KB for lazy WebGL 2 + bilinear Software scatterSkyMap parity)
  const all = drawing[backend] = await measure(gelatinBall, files);
  console.log(`      then, to draw with ${backend.padEnd(40)} brotli=${(all.kb - first.kb).toFixed(2).padStart(6)} KB`);
  row(`gelatin, all of it until the ${backend} picture`, all, limit);
}
row('total cold boot WebGPU (incl. viewer-io + renderer-ops)', await measure(gelatinBall, /gpu|viewer-io|renderer-ops/));
row('total cold boot WebGL 2 (incl. viewer-io)', await measure(gelatinBall, /webgl2|software|viewer-io/));
row('P-24 gelatin WebGPU + meshlets (named)', await measure(gelatinWebgpuMeshlet, /gpu/), 130);
for (const [name, from, renderer] of [['WebGL 2 only', 'three', 'WebGLRenderer'], ['WebGPU and WebGL 2', 'three/webgpu', 'WebGPURenderer']]) {
  const all = await measure(threeBall(from, renderer), /./);
  row(`three.js, ${name}`, all);
  for (const [backend, own] of Object.entries(drawing)) console.log(`        ${(all.kb / own.kb).toFixed(2)}x gelatin with ${backend}`);
}

const requireWasm = process.argv.includes('--require-wasm');
console.log('\n=== WebAssembly kernels, fetched only by the functions that use them ===');
for (const [name, limit] of [['terrain', 9], ['solid', 18], ['spatial', 10], ['meshlet', 30], ['bvh', 9]]) { // toolchain headroom: newer Rust makes spatial 9.45 & windows-latest meshlet ~28.01 KB
  const path = `dist/kernels/${name}.wasm`;
  if (!existsSync(path)) {
    if (requireWasm) {
      failed = true;
      console.error(`FAIL  ${name}.wasm is missing (--require-wasm); run npm run build:wasm`);
    } else {
      console.log(`      ${name}.wasm is not built; run npm run build:wasm`);
    }
    continue;
  }
  const bytes = readFileSync(path);
  row(`${name}.wasm`, { raw: bytes.length / 1024, kb: brotliKB(bytes) }, limit);
}

if (failed) { console.error('\nA size limit is exceeded.'); process.exitCode = 1; }
