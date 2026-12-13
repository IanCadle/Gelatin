// Runs every code block in the docs as it is written, so a recipe that names something missing, warns or crashes fails here.
// Browser parts run on the stand-in for WebGPU. Blocks that use a `viewer` they were given also run on the software fallback.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { after, before, test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { install, log } from './helpers/fake-gpu.mjs';
import { openPage, stage } from './helpers/page.mjs';
import { createArticulatedRigFixture } from './helpers/rig.mjs';
import { createScene, geom, mountViewer } from '../src/index.mjs';
import { normalizeEnvironment, normalizeMaterial } from '../src/core/index.mjs';
import { exportGLB } from '../src/gltf/index.mjs';
import { createProceduralStudioHDRI, encodeHDR } from '../src/gpu/index.mjs';

const ROOT = new URL('../', import.meta.url);
const PACKAGE = JSON.parse(fs.readFileSync(new URL('package.json', ROOT), 'utf8'));
const read = (file) => fs.readFileSync(new URL(file, ROOT), 'utf8').replaceAll('\r\n', '\n');
const DOCS = ['llms.txt', 'llms-cookbook.txt', 'README.md', 'AGENTS.md'];

const blocks = DOCS.flatMap((file) => [...read(file).matchAll(/^ *```(\w+)\n([\s\S]*?)^ *```/gm)].map((m) => {
  const above = m.input.slice(0, m.index), title = above.match(/^#+ .*$/gm)?.at(-1) ?? '';
  return { file, language: m[1], code: m[2], where: `${file}:${above.split('\n').length} ${title}` };
}));

const moduleUrl = (name) => {
  // Where npm has not put Rapier, GELATIN_RAPIER names an unpacked copy, as in test/sim.test.mjs.
  if (name.startsWith('@dimforge/') && process.env.GELATIN_RAPIER) return pathToFileURL(path.join(process.env.GELATIN_RAPIER, 'dist/rapier.mjs')).href;
  if (!name.startsWith('@gelatin/engine')) return name;
  const entry = PACKAGE.exports[`.${name.slice('@gelatin/engine'.length)}`];
  assert.ok(entry, `package.json has no export for "${name}"`);
  return new URL(entry.import, ROOT).href;
};

const viewers = [], scenes = [];
async function load(name) {
  const exports = await import(moduleUrl(name));
  return new Proxy({}, {
    get(_, key) {
      if (key === 'then') return undefined; // asked by await, not by the recipe
      assert.ok(key in exports, `"${name}" does not export "${String(key)}"`);
      // What a recipe mounts or builds is kept, to draw it and to check its settings.
      if (key === 'mountViewer') return async (...args) => { const viewer = await exports.mountViewer(...args); viewers.push(viewer); return viewer; };
      if (key === 'createScene') return (...args) => { const scene = exports.createScene(...args); scenes.push(scene); return scene; };
      return exports[key];
    },
  });
}

/** The block as a function body: imports become checked lookups, and the rest is left alone. */
const compile = (code) => {
  const body = code.replace(/^import (?:(\w+)|(\{[^}]+\})) from '([^']+)';?/gm, (_, whole, names, from) => (
    `const ${names ? names.replace(/ as /g, ': ') : `{ default: ${whole} }`} = await load('${from}');`
  )).replace(/^ *export default /gm, 'void ').replace(/^export /gm, '');
  const AsyncFunction = (async () => {}).constructor;
  return new AsyncFunction('load', 'viewer', 'scene', `{\n${body}\n}`);
};

// Files the recipes load, by the name after the last dot.
const files = {
  glb() {
    const { mesh, skeleton, waveClip } = createArticulatedRigFixture(), scene = createScene();
    scene.add('hero', mesh, { id: 'skin', color: '#b08060' }, { skinIndex: 0 });
    return exportGLB(Object.assign(scene, { skins: [skeleton], animations: ['Idle', 'Walk', 'Run'].map((name) => ({ ...waveClip, name })) }));
  },
  hdr() { const { width, height, data } = createProceduralStudioHDRI(32, 16); return encodeHDR(width, height, data); },
};

const GPU_NAMES = ['GPUShaderStage', 'GPUBufferUsage', 'GPUTextureUsage', 'GPUMapMode'].map((name) => [name, globalThis[name]]);
/** What a browser has with WebGPU, or without it: then even the names of the GPU constants are missing. */
function browser(hasGpu) {
  if (hasGpu) install(); else Object.defineProperty(globalThis, 'navigator', { value: {}, configurable: true });
  for (const [name, value] of GPU_NAMES) if (hasGpu) globalThis[name] = value; else delete globalThis[name];
}

const home = process.cwd(), away = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-docs-'));
const { warn, error } = console;
before(() => {
  openPage();
  globalThis.fetch = async (url) => new Response(files[String(url).split('.').at(-1)]());
  process.chdir(away);
});
after(() => { Object.assign(console, { warn, error }); process.chdir(home); fs.rmSync(away, { recursive: true, force: true }); });

async function run(block, backend) {
  const said = [];
  console.warn = console.error = (...args) => said.push(args.join(' '));
  browser(backend === 'webgpu');
  log.errors.length = 0;
  const scene = createScene('studio');
  scene.add('hero', geom.sphere(0.5, 12, 8), { id: 'paint', color: '#c04030' });
  viewers.push(await mountViewer(stage(), scene, { preferredBackend: backend, strictBackend: true, continuous: false }));
  // The glTF loader reads files in Node, so a server path becomes a real file.
  const code = block.code.replace(/'\/([\w/-]+\.glb)'/g, (_, file) => {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, files.glb());
    return `'${file}'`;
  });
  try {
    await compile(code)(load, viewers[0], scene);
    for (const viewer of viewers) { await viewer.advance(1 / 60); await viewer.advance(1 / 60); }
    for (const { environment, materials } of [scene, ...scenes]) { normalizeEnvironment(environment); materials.forEach(normalizeMaterial); }
    if (backend === 'webgpu') assert.deepEqual([...said, ...log.errors], [], 'a recipe must not warn');
  } finally {
    for (const viewer of viewers.splice(0)) viewer.dispose();
    scenes.length = 0;
  }
}

for (const block of blocks.filter((b) => b.language === 'js')) {
  test(`runs: ${block.where}`, async () => {
    await run(block, 'webgpu');
    if (/\bviewer\b/.test(block.code)) await run(block, 'software');
  });
}

test('every command in the docs exists', () => {
  const help = execFileSync(process.execPath, ['gelatin.mjs', 'help'], { cwd: ROOT, encoding: 'utf8' });
  for (const { where, code } of blocks.filter((b) => b.language === 'bash')) {
    for (const [, command] of code.matchAll(/^node gelatin\.mjs ([\w-]+)/gm)) assert.match(help, new RegExp(`gelatin\\.mjs ${command}\\b`), `${where}: ${command}`);
    for (const [, script] of code.matchAll(/^npm run ([\w:]+)/gm)) assert.ok(PACKAGE.scripts[script], `${where}: npm run ${script}`);
  }
});

test('every name in the docs exists', async () => {
  browser(true);
  const viewer = await mountViewer(stage(), createScene('studio'), { continuous: false });
  try {
    for (const file of DOCS) {
      const text = read(file);
      for (const [, name] of text.matchAll(/\bviewer\.(\w+)\(/g)) assert.equal(typeof viewer[name], 'function', `${file}: viewer.${name}()`);
      // A line that starts with a module, like "- `@gelatin/engine/geom`: `sphere`, `torus`", lists its exports.
      for (const [, module, rest] of text.matchAll(/^- `(@gelatin\/engine[\w/]*)`: (.*)$/gm)) {
        const exports = await import(moduleUrl(module));
        for (const [, name] of rest.matchAll(/`(\w+)(?:\([^`]*\))?`/g)) assert.ok(name in exports, `${file}: ${module} does not export ${name}`);
      }
    }
  } finally { viewer.dispose(); }
});
