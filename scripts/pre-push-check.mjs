// Pre-push release gate invoked by .githooks/pre-push for refs/heads/main and refs/tags/v*.
// Runs rules, TypeScript + doc typechecks, bundle size budgets, full tests, and a zero-mutation
// fresh-clone pure-JS simulation (hiding dist/kernels/*.wasm via a temporary NODE_OPTIONS --import hook
// so dist/kernels is never moved or corrupted even on Ctrl+C).

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const NPM = process.platform === 'win32' ? 'npm.cmd' : 'npm';
export const ZERO_SHA = '0000000000000000000000000000000000000000';

export function isProtectedRemoteRef(remoteRef) {
  return remoteRef === 'refs/heads/main' || /^refs\/tags\/v/.test(remoteRef);
}

export function parsePrePushRefs(stdinText) {
  const entries = [];
  for (const rawLine of String(stdinText ?? '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const parts = line.split(/\s+/);
    if (parts.length < 4) continue;
    const [localRef, localSha, remoteRef, remoteSha] = parts;
    const isDelete = localSha === ZERO_SHA;
    const isProtected = !isDelete && isProtectedRemoteRef(remoteRef);
    entries.push({ localRef, localSha, remoteRef, remoteSha, isDelete, isProtected });
  }
  return entries;
}

export function shouldGatePush(stdinText) {
  const entries = parsePrePushRefs(stdinText);
  const protectedRefs = entries.filter((e) => e.isProtected).map((e) => e.remoteRef);
  return {
    gate: protectedRefs.length > 0,
    protectedRefs,
    entries,
  };
}

export function createPureJsWasmMaskPreload(dir) {
  const preloadPath = path.join(dir, 'mask-wasm-preload.mjs');
  const source = `import { createRequire, syncBuiltinESMExports } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const fs = require('node:fs');
const fsp = require('node:fs/promises');

function toPathString(p) {
  if (typeof p === 'string') return p;
  if (p instanceof URL) return fileURLToPath(p);
  if (Buffer.isBuffer(p)) return p.toString('utf8');
  return '';
}

function isMaskedWasmPath(p) {
  const norm = toPathString(p).replace(/\\\\/g, '/');
  return /(?:^|\\/)dist\\/kernels(?:\\/[^/]+\\.wasm)?$/i.test(norm);
}

function makeEnoent(p, syscall) {
  const target = toPathString(p);
  return Object.assign(new Error(\`ENOENT: no such file or directory, \${syscall} '\${target}'\`), {
    code: 'ENOENT',
    errno: -2,
    syscall,
    path: target,
  });
}

const origExistsSync = fs.existsSync.bind(fs);
fs.existsSync = (p) => (isMaskedWasmPath(p) ? false : origExistsSync(p));

for (const fnName of ['statSync', 'lstatSync', 'accessSync', 'readFileSync', 'readdirSync']) {
  const orig = fs[fnName].bind(fs);
  fs[fnName] = (p, ...rest) => {
    if (isMaskedWasmPath(p)) throw makeEnoent(p, fnName);
    return orig(p, ...rest);
  };
}

for (const fnName of ['stat', 'lstat', 'access', 'readFile', 'readdir']) {
  const orig = fsp[fnName].bind(fsp);
  fsp[fnName] = async (p, ...rest) => {
    if (isMaskedWasmPath(p)) throw makeEnoent(p, fnName);
    return orig(p, ...rest);
  };
}

syncBuiltinESMExports();
`;
  fs.writeFileSync(preloadPath, source, 'utf8');
  return preloadPath;
}

function hasBuiltWasmKernels(rootDir = ROOT) {
  const kernelsDir = path.join(rootDir, 'dist', 'kernels');
  if (!fs.existsSync(kernelsDir)) return false;
  return fs.readdirSync(kernelsDir).some((f) => f.endsWith('.wasm'));
}

function runStep(label, cmd, args, envExtra = {}) {
  console.log(`\n[pre-push] === ${label} ===`);
  const env = { ...process.env, ...envExtra };
  execFileSync(cmd, args, {
    cwd: ROOT,
    env,
    stdio: 'inherit',
    shell: process.platform === 'win32' && /\.(cmd|bat)$/i.test(cmd),
  });
}

export function runPrePushChecks() {
  const wasmPresent = hasBuiltWasmKernels(ROOT);
  const bundleArgs = wasmPresent
    ? ['scripts/build-bundle.mjs', '--require-wasm']
    : ['scripts/build-bundle.mjs'];

  runStep('1/7 Static hygiene rules (check-rules.mjs)', process.execPath, ['scripts/check-rules.mjs']);
  runStep('2/7 SemVer & API backwards-compatibility lock (check-compat.mjs)', process.execPath, ['scripts/check-compat.mjs']);
  runStep(
    '3/7 TypeScript & doc recipes (npm run check:types)',
    NPM,
    ['run', 'check:types'],
    { npm_config_prefer_offline: process.env.npm_config_prefer_offline ?? 'true' },
  );
  runStep(
    `4/7 Bundle & WASM size budgets (build-bundle.mjs${wasmPresent ? ' --require-wasm' : ''})`,
    process.execPath,
    bundleArgs,
  );
  runStep('5/7 Full test suite (CI=1 npm test)', NPM, ['test'], { CI: '1' });

  // 6/7 & 7/7: Zero-mutation fresh-clone pure-JS CI simulation (hides dist/kernels/*.wasm via NODE_OPTIONS --import)
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-prepush-'));
  try {
    const preloadPath = createPureJsWasmMaskPreload(tmpDir);
    const importFlag = `--import=${pathToFileURL(preloadPath).href}`;
    const mergedNodeOptions = [process.env.NODE_OPTIONS, importFlag].filter(Boolean).join(' ');
    const pureJsEnv = { CI: '1', NODE_OPTIONS: mergedNodeOptions };

    runStep('6/7 Fresh-clone pure-JS tests (CI=1, dist/kernels masked)', NPM, ['test'], pureJsEnv);
    runStep(
      '7/7 Fresh-clone pure-JS bundle check (dist/kernels masked)',
      process.execPath,
      ['scripts/build-bundle.mjs'],
      pureJsEnv,
    );
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
    } catch (err) {
      // Best-effort cleanup of temp preload dir in os.tmpdir(); dist/kernels was never touched.
      console.warn(`[pre-push] Note: temp cleanup skipped (${err.code ?? err.message}).`);
    }
  }

  console.log('\n[pre-push] PASS — all 7 release gates green.');
  printNpmSyncReminder();
}

export function printNpmSyncReminder(rootDir = ROOT) {
  try {
    const pkg = JSON.parse(fs.readFileSync(path.join(rootDir, 'package.json'), 'utf8'));
    const pkgName = pkg.name;
    const localVer = pkg.version;
    const published = execFileSync(NPM, ['view', pkgName, 'version'], {
      cwd: rootDir,
      encoding: 'utf8',
      timeout: 4000,
      stdio: ['ignore', 'pipe', 'ignore'],
      shell: process.platform === 'win32' && /\.(cmd|bat)$/i.test(NPM),
    }).trim();
    if (published === localVer) {
      console.log(`[pre-push] npm sync OK: ${pkgName}@${localVer} is live on npm.`);
    } else {
      console.log(
        `\n[pre-push] REMINDER: ${pkgName}@${localVer} is NOT live on npm yet (npm latest: ${published || 'none'}).` +
        `\n[pre-push] After CI is green for a release, publish with: npm publish --access public`,
      );
    }
  } catch {
    // Offline or npm registry unreachable during local push; reminder is best-effort and never blocks git push.
  }
}

const invokedPath = process.argv[1] ? pathToFileURL(path.resolve(process.argv[1])).href : '';
if (import.meta.url === invokedPath) {
  runPrePushChecks();
}
