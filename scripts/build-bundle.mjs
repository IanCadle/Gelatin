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

// Each limit sits just above what was measured when it was set. Growth needs a reason, written here next to the limit.
console.log('\n=== Whole entries, every export in use, without what they load later ===');
for (const [name, entry, limit] of [
  ['@gelatin/engine', 'index', 120],
  ['@gelatin/engine/viewer', 'viewer/index', 20],
  ['@gelatin/engine/gpu', 'gpu/index', 70], // lines, several views, drawing to a texture, starting again after a lost card
  ['@gelatin/engine/gltf', 'gltf/index', 40], // pictures beside a .gltf, real sizes of characters, checks of broken files
  ['@gelatin/engine/anim', 'anim/index', 12.5], // one mixer for skins, nodes and morphs; checks of clips
  ['@gelatin/engine/fx', 'fx/index', 13],
  ['@gelatin/engine/meshlet', 'meshlet/public', 46], // picking by name, and starting again after a lost card
  ['@gelatin/engine/sim', 'sim/index', 24], // the Rapier fixes: forces, triggers, queries, terrain; checks of descriptions
]) row(name, await measure(`export * from './src/${entry}.mjs';`), limit);

// One red ball under a light, with named imports.
const gelatinBall = `import { createScene, sphere, mountViewer } from './src/index.mjs';
const s = createScene({}); s.add('a', sphere(1), { color: '#f00' }); mountViewer(document.body, s);`;
const threeBall = (from, renderer) => `import { Scene, Mesh, SphereGeometry, MeshStandardMaterial, ${renderer}, PerspectiveCamera, DirectionalLight } from '${from}';
const s = new Scene(); s.add(new Mesh(new SphereGeometry(1), new MeshStandardMaterial({ color: 0xff0000 })), new DirectionalLight());
const r = new ${renderer}(); document.body.append(r.domElement); r.render(s, new PerspectiveCamera());`;

console.log('\n=== A page with one ball ===');
const first = await measure(gelatinBall), drawing = {};
row('gelatin, first download', first, 25);
for (const [backend, files, limit] of [['WebGPU', /gpu/, 86], ['WebGL 2', /webgl2|software/, 60]]) {
  const all = drawing[backend] = await measure(gelatinBall, files);
  console.log(`      then, to draw with ${backend.padEnd(40)} brotli=${(all.kb - first.kb).toFixed(2).padStart(6)} KB`);
  row(`gelatin, all of it until the ${backend} picture`, all, limit);
}
for (const [name, from, renderer] of [['WebGL 2 only', 'three', 'WebGLRenderer'], ['WebGPU and WebGL 2', 'three/webgpu', 'WebGPURenderer']]) {
  const all = await measure(threeBall(from, renderer), /./);
  row(`three.js, ${name}`, all);
  for (const [backend, own] of Object.entries(drawing)) console.log(`        ${(all.kb / own.kb).toFixed(2)}x gelatin with ${backend}`);
}

console.log('\n=== WebAssembly kernels, fetched only by the functions that use them ===');
for (const [name, limit] of [['terrain', 9], ['solid', 18], ['spatial', 10]]) { // a newer Rust on Linux makes spatial 9.45
  const path = `dist/kernels/${name}.wasm`;
  if (!existsSync(path)) { console.log(`      ${name}.wasm is not built; run npm run build:wasm`); continue; }
  const bytes = readFileSync(path);
  row(`${name}.wasm`, { raw: bytes.length / 1024, kb: brotliKB(bytes) }, limit);
}

if (failed) { console.error('\nA size limit is exceeded.'); process.exitCode = 1; }
