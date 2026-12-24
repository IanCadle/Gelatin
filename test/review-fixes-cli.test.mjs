// Regression tests for the reviewed defects of the command line.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { lintScene } from '../src/agent/index.mjs';
import { handleMcpRequest } from '../src/agent/mcp.mjs';
import { bakeSceneSnapshot, loadSceneSnapshot } from '../src/bake/index.mjs';
import { decodeG4Pack, encodeG4Pack, G4PACK_SECTION } from '../src/bake/format.mjs';
import { createScene, packCompactScatter, unpackCompactScatter } from '../src/core/index.mjs';
import { bevelBox } from '../src/geom/index.mjs';

const CLI = fileURLToPath(new URL('../gelatin.mjs', import.meta.url));
const request = (method, params, id = 1) => ({ jsonrpc: '2.0', id, method, params });
const toolCall = (name, args, id = 1) => request('tools/call', { name, arguments: args }, id);
async function ok(name, args) {
  const { result, error } = await handleMcpRequest(toolCall(name, args));
  assert.ok(result && !result.isError, JSON.stringify(error ?? result));
  return result.structuredContent;
}

/** Runs the command line in a folder of its own. `run` wants exit code 0 and gives what was printed. */
function commandLine(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-review-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const spawn = (...args) => spawnSync(process.execPath, [CLI, ...args], { cwd: dir, encoding: 'utf8' });
  const run = (...args) => {
    const { status, stdout, stderr } = spawn(...args);
    assert.equal(status, 0, stderr || stdout);
    return { ...JSON.parse(stdout), stderr };
  };
  const write = (name, scene) => fs.writeFileSync(path.join(dir, name), JSON.stringify(scene));
  const load = async (name) => (await loadSceneSnapshot(fs.readFileSync(path.join(dir, name)))).scene;
  return { spawn, run, write, load };
}
const held = (scene) => scene.scatterLayers.map((l) => [l.id, l.count, unpackCompactScatter(l.records).length]);

const cube = bevelBox(1, 1, 1, 0);
const mesh = Object.fromEntries(['positions', 'normals', 'uvs', 'attributes', 'indices'].map((k) => [k, [...cube[k]]]));
const material = { id: 'grey', color: '#808080' };
/** One box and one scatter layer, as they are written in a file. */
const sceneWith = (layer) => ({
  camera: { eye: [0, 3, 9], target: [0, 0.5, 0], fovDeg: 45 },
  objects: [{ id: 'a', mesh, material, pos: [0, 0.5, 0] }],
  scatterLayers: [{ id: 'rocks', mesh, material, ...layer }],
});

test('D14: check, bake and build-meshlets of the command line draw and keep scatter records written as JSON', async (t) => {
  const { spawn, run, write, load } = commandLine(t);
  const scene = sceneWith({ records: [{ pos: [2, 0.5, 0] }, { pos: [-2, 0.5, 0], rot: [0, 0.7, 0], scale: 0.9 }] });
  write('scene.json', scene);

  const viaMcp = (await ok('gelatin_lint', { scene })).summary;
  const viaCli = run('check', 'scene.json').summary;
  assert.equal(viaCli.sceneCoveragePercent, viaMcp.sceneCoveragePercent, 'the same scene covers the same part of the image');
  assert.deepEqual(viaCli, viaMcp);
  assert.deepEqual(lintScene(scene).summary, viaMcp);

  for (const command of ['bake', 'build-meshlets']) {
    run(command, 'scene.json', '--out', `${command}.g4pack`);
    assert.deepEqual(held(await load(`${command}.g4pack`)), [['rocks', 2, 2]], command);
  }
  assert.ok(run('stills', 'scene.json', '--out', 'stills').coverage.objects.some((o) => o.id === 'rocks' && o.percent > 1));

  scene.scatterLayers[0].records.push({ pos: [1, null, 0] });
  write('broken.json', scene);
  for (const args of [['bake', '--out', 'broken.g4pack'], ['build-meshlets', '--out', 'broken.g4pack'], ['stills']]) {
    const { status, stderr } = spawn(args[0], 'broken.json', ...args.slice(1));
    assert.equal(status, 1, args[0]);
    assert.match(JSON.parse(stderr).message, /"rocks" has no usable pos in record 2/, `${args[0]} says which record it cannot use`);
  }
  assert.ok(lintScene(scene).diagnostics.some((d) => d.code === 'NON_FINITE_VALUE' && d.semanticId === 'rocks'));
});

test('D14: a scene whose scatter layers are all empty is baked into a file that can be opened', async (t) => {
  const { run, write, load } = commandLine(t);
  write('scene.json', sceneWith({ records: [] }));
  assert.equal(run('check', 'scene.json').status, 'ok');
  for (const command of ['bake', 'build-meshlets']) {
    run(command, 'scene.json', '--out', `${command}.g4pack`);
    const scene = await load(`${command}.g4pack`);
    assert.deepEqual([scene.objects.map((o) => o.id), held(scene)], [['a'], [['rocks', 0, 0]]], command);
  }
});

test('D14: a file that an older version wrote without a slab for its empty scatter layers can be opened', async () => {
  const withoutSlab = async (records) => {
    const { bytes } = await bakeSceneSnapshot(sceneWith({ records: packCompactScatter(records), count: records.length }));
    const { byKind } = await decodeG4Pack(bytes);
    byKind.delete(G4PACK_SECTION.SCATTER_SLAB);
    return (await encodeG4Pack([...byKind].map(([kind, section]) => ({ kind, bytes: section })))).bytes;
  };
  const { scene } = await loadSceneSnapshot(await withoutSlab([]));
  assert.deepEqual([scene.objects.map((o) => o.id), held(scene)], [['a'], [['rocks', 0, 0]]]);
  await assert.rejects(loadSceneSnapshot(await withoutSlab([{ pos: [2, 0.5, 0] }])), /scatterLayers\[0\]\.records .* exceeds slab size 0/);
});

test('D14: a record after the first `count` that has no usable pos is left out, and the scene is not refused because of it', async (t) => {
  const { spawn, run, write, load } = commandLine(t);
  const [first, last] = [{ pos: [2, 0.5, 0] }, { pos: [-2, 0.5, 0] }];
  write('without.json', sceneWith({ records: [first, last], count: 1 }));
  write('scene.json', sceneWith({ records: [first, { pos: [1, null, 0] }, null, last], count: 1 }));
  const checked = run('check', 'scene.json');
  assert.equal(checked.status, 'ok');
  assert.equal(checked.summary.sceneCoveragePercent, run('check', 'without.json').summary.sceneCoveragePercent);
  assert.deepEqual(run('stills', 'scene.json', '--out', 'stills').coverage, run('stills', 'without.json', '--out', 'stills').coverage);
  for (const command of ['bake', 'build-meshlets']) {
    run(command, 'scene.json', '--out', `${command}.g4pack`);
    assert.deepEqual(held(await load(`${command}.g4pack`)), [['rocks', 1, 2]], command);
  }
  write('scene.json', sceneWith({ records: [first, null, last], count: 2 }));
  assert.match(spawn('bake', 'scene.json', '--out', 'scene.g4pack').stderr, /"rocks\\" has no usable pos in record 1/, 'the first two are in use');
});

test('Extra: a scatter layer that says more records than it holds is baked with a warning and the number it holds', async (t) => {
  const bake = async (count) => {
    const scene = createScene();
    scene.add('a', cube, material);
    scene.addScatter('rocks', cube, 'grey', packCompactScatter([{ pos: [2, 0.5, 0] }, { pos: [-2, 0.5, 0] }]), count);
    const { bytes, warnings } = await bakeSceneSnapshot(scene);
    return { layers: held((await loadSceneSnapshot(bytes)).scene), warnings: warnings.join() };
  };
  for (const count of [5, -1, 1.5]) {
    const { layers, warnings } = await bake(count);
    assert.deepEqual(layers, [['rocks', 2, 2]], `count ${count}`);
    assert.ok(warnings.includes(`"rocks"] says count = ${count} but holds 2 records`), warnings);
  }
  assert.deepEqual(await bake(undefined), { layers: [['rocks', 2, 2]], warnings: '' }, 'without a count it is the number of records, as the checker reads it');
  assert.deepEqual(await bake(1), { layers: [['rocks', 1, 2]], warnings: '' }, 'packed records may have room for more');

  const { run, write, load } = commandLine(t);
  write('scene.json', sceneWith({ records: [{ pos: [2, 0.5, 0] }, { pos: [-2, 0.5, 0] }], count: 5 }));
  assert.match(run('bake', 'scene.json', '--out', 'scene.g4pack').stderr, /"rocks"\] says count = 5 but holds 2 records/);
  assert.deepEqual(held(await load('scene.g4pack')), [['rocks', 2, 2]]);
});
