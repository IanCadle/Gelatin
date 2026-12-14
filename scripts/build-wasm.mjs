#!/usr/bin/env node
// Compiles Gelatin 4 `#![no_std]` zero-crate Rust WASM kernels with wasm32 SIMD128 and copies
// release binaries into dist/kernels/{terrain,solid,spatial,meshlet,bvh}.wasm with raw & Brotli sizes.

import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { brotliCompressSync, constants as zlibConstants } from 'node:zlib';

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, '..');

const target = 'wasm32-unknown-unknown';
const targetDir = '.gelatin-target';
const outDir = join(rootDir, 'dist', 'kernels');

const defaultCargo = join(
  homedir(),
  '.cargo',
  'bin',
  process.platform === 'win32' ? 'cargo.exe' : 'cargo',
);
const cargo = process.env.CARGO ?? (existsSync(defaultCargo) ? defaultCargo : 'cargo');

const rustFlags = [process.env.RUSTFLAGS, '-C target-feature=+simd128']
  .filter(Boolean)
  .join(' ');

const env = {
  ...process.env,
  RUSTFLAGS: rustFlags,
};

mkdirSync(outDir, { recursive: true });

execFileSync(
  cargo,
  [
    'build',
    '--workspace',
    '--offline',
    '--release',
    '--target',
    target,
    '--target-dir',
    targetDir,
  ],
  {
    cwd: rootDir,
    env,
    stdio: 'inherit',
  },
);

for (const crate of ['gelatin-meshlet', 'gelatin-bvh']) {
  const manifest = join(rootDir, 'crates', crate, 'Cargo.toml');
  if (existsSync(manifest)) {
    execFileSync(
      cargo,
      [
        'build',
        '--manifest-path',
        manifest,
        '--offline',
        '--release',
        '--target',
        target,
        '--target-dir',
        targetDir,
      ],
      {
        cwd: rootDir,
        env,
        stdio: 'inherit',
      },
    );
  }
}

const kernels = [
  ['gelatin_terrain.wasm', 'terrain.wasm'],
  ['gelatin_solid.wasm', 'solid.wasm'],
  ['gelatin_spatial.wasm', 'spatial.wasm'],
  ['gelatin_meshlet.wasm', 'meshlet.wasm'],
  ['gelatin_bvh.wasm', 'bvh.wasm'],
];

let totalRaw = 0;
let totalBrotli = 0;

console.log('\nGelatin 4 WASM Kernels (wasm32-unknown-unknown +simd128):');
for (const [srcName, dstName] of kernels) {
  const srcPath = join(rootDir, targetDir, target, 'release', srcName);
  const dstPath = join(outDir, dstName);
  copyFileSync(srcPath, dstPath);

  const raw = readFileSync(dstPath);
  const compressed = brotliCompressSync(raw, {
    params: {
      [zlibConstants.BROTLI_PARAM_QUALITY]: 11,
      [zlibConstants.BROTLI_PARAM_SIZE_HINT]: raw.byteLength,
    },
  });

  totalRaw += raw.byteLength;
  totalBrotli += compressed.byteLength;

  const rawKB = (raw.byteLength / 1024).toFixed(2);
  const brKB = (compressed.byteLength / 1024).toFixed(2);
  console.log(
    `  dist/kernels/${dstName.padEnd(12)}  raw: ${String(raw.byteLength).padStart(7)} B (${rawKB.padStart(6)} KB)  brotli: ${String(compressed.byteLength).padStart(6)} B (${brKB.padStart(5)} KB)`,
  );
}

console.log(
  `  TOTAL${' '.repeat(20)}  raw: ${String(totalRaw).padStart(7)} B (${(totalRaw / 1024).toFixed(2).padStart(6)} KB)  brotli: ${String(totalBrotli).padStart(6)} B (${(totalBrotli / 1024).toFixed(2).padStart(5)} KB)`,
);
