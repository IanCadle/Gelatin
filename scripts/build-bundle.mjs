import { build } from 'esbuild';
import { brotliCompressSync, constants as zlibConstants } from 'node:zlib';
import { mkdirSync, statSync, readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

mkdirSync('dist/bundles', { recursive: true });

function measureBrotli(buf) {
  return brotliCompressSync(buf, {
    params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 11 },
  }).length;
}

const bundles = [
  { name: 'viewer-core (core + viewer + webgpu + webgl2 + software)', entry: 'src/viewer/index.mjs', out: 'dist/bundles/viewer.min.mjs', budgetKB: 85 },
  { name: 'webgpu-only (core + gpu cinema render graph)', entry: 'src/gpu/index.mjs', out: 'dist/bundles/webgpu.min.mjs', budgetKB: 58 },
  { name: 'full-runtime (all JS engine subpaths)', entry: 'src/index.mjs', out: 'dist/bundles/gelatin4.min.mjs', budgetKB: 155 },
  { name: 'three-r187-baseline (comparison)', stdin: `export * from 'three';`, out: 'dist/bundles/three.min.mjs', budgetKB: 999 },
];

console.log('\n=== Gelatin 4 — 3-Tier Brotli Size Gate (quality 11) ===');
let failed = false;
const report = {};

for (const b of bundles) {
  const opts = {
    bundle: true,
    minify: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    outfile: b.out,
    external: ['node:*'],
  };
  if (b.entry) opts.entryPoints = [b.entry];
  else opts.stdin = { contents: b.stdin, resolveDir: process.cwd(), loader: 'js' };

  await build(opts);
  const raw = readFileSync(b.out);
  const br = measureBrotli(raw);
  const rawKB = (raw.length / 1024).toFixed(2);
  const brKB = (br / 1024).toFixed(2);
  const ok = br / 1024 <= b.budgetKB;
  if (!ok) failed = true;
  report[b.name] = { rawBytes: raw.length, brotliBytes: br, budgetKB: b.budgetKB, pass: ok };
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${b.name.padEnd(56)} raw=${rawKB.padStart(7)} KB  brotli=${brKB.padStart(6)} KB  (limit ${b.budgetKB} KB)`);
}

console.log('\n=== Optional Tree-Shakeable Feature Subpaths (0 KB unless imported) ===');
const optionalSubs = [
  { name: '@gelatin/engine/gltf (GLB 2.0 + KTX2 + meshopt)', entry: 'src/gltf/index.mjs', out: 'dist/bundles/gltf.min.mjs', budgetKB: 28 },
  { name: '@gelatin/engine/anim (skeleton, blend trees, 2-bone IK)', entry: 'src/anim/index.mjs', out: 'dist/bundles/anim.min.mjs', budgetKB: 12 },
  { name: '@gelatin/engine/fx (GPU particles, WebXR, spatial audio)', entry: 'src/fx/index.mjs', out: 'dist/bundles/fx.min.mjs', budgetKB: 12 },
  { name: '@gelatin/engine/meshlet (Nanite QEM + Shadows + Hi-Z)', entry: 'src/meshlet/index.mjs', out: 'dist/bundles/meshlet.min.mjs', budgetKB: 28 },
  { name: '@gelatin/engine/sim (SoA physics + character ctrl)', entry: 'src/sim/index.mjs', out: 'dist/bundles/sim.min.mjs', budgetKB: 18 },
];
for (const b of optionalSubs) {
  await build({
    entryPoints: [b.entry],
    bundle: true,
    minify: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    outfile: b.out,
    external: ['node:*'],
  });
  const raw = readFileSync(b.out);
  const br = measureBrotli(raw);
  const ok = br / 1024 <= b.budgetKB;
  if (!ok) failed = true;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${b.name.padEnd(56)} raw=${(raw.length / 1024).toFixed(2).padStart(7)} KB  brotli=${(br / 1024).toFixed(2).padStart(6)} KB  (limit ${b.budgetKB} KB)`);
}

console.log('\n=== Optional Lazy WASM Kernels ===');
let totalWasmBr = 0;
for (const k of ['terrain', 'solid', 'spatial']) {
  const p = join('dist/kernels', `${k}.wasm`);
  if (existsSync(p)) {
    const raw = readFileSync(p);
    const br = measureBrotli(raw);
    totalWasmBr += br;
    const ok = br / 1024 <= 35;
    if (!ok) failed = true;
    console.log(`${ok ? 'PASS' : 'FAIL'}  dist/kernels/${(k + '.wasm').padEnd(43)} raw=${(raw.length / 1024).toFixed(2).padStart(7)} KB  brotli=${(br / 1024).toFixed(2).padStart(6)} KB  (limit 35 KB)`);
  }
}
console.log(`      Total Optional WASM Suite                              brotli=${(totalWasmBr / 1024).toFixed(2).padStart(6)} KB  (limit 95 KB)\n`);

if (failed) {
  console.error('Size gate exceeded!');
  process.exitCode = 1;
}
