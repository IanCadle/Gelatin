// Where things really end up. Gaps are measured from the final triangles, or worked out by hand, never read from the
// solver's boxes.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { lintScene } from '../src/agent/index.mjs';
import { handleMcpRequest } from '../src/agent/mcp.mjs';
import { entryTransform } from '../src/core/index.mjs';
import { solveConstraints } from '../src/constraints/index.mjs';
import { evaluateIR, materializeIRToScene, planPatch } from '../src/ir/index.mjs';
import { createOverlapTest } from '../src/ir/mesh-check.mjs';

const box = (width, height, length, more) => ({ generator: 'bevelBox', params: { width, height, length, bevel: 0 }, ...more });
const ball = (radius, more) => ({ generator: 'sphere', params: { radius }, ...more });
const rule = (kind, subject, target, more) => ({ kind, subject, target, ...more });
const doc = (base, ...constraints) => ({ base, layout: { constraints } });
const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what ?? ''} expected ${b}, got ${a}`);

const matrixOf = (o) => entryTransform(o).matrix;
/** World corners of an object. */
function corners(o) {
  const p = o.mesh.positions, m = matrixOf(o), out = [];
  for (let i = 0; i < p.length; i += 3) out.push([0, 1, 2].map((k) => m[k] * p[i] + m[k + 4] * p[i + 1] + m[k + 8] * p[i + 2] + m[k + 12]));
  return out;
}
/** Height of a surface seen from above at x, z. */
function topAt(o, x, z) {
  const c = corners(o), idx = o.mesh.indices;
  let top = -Infinity;
  for (let i = 0; i < idx.length; i += 3) {
    const [a, b, d] = [c[idx[i]], c[idx[i + 1]], c[idx[i + 2]]];
    const det = (b[2] - d[2]) * (a[0] - d[0]) + (d[0] - b[0]) * (a[2] - d[2]);
    if (Math.abs(det) < 1e-12) continue;
    const u = ((b[2] - d[2]) * (x - d[0]) + (d[0] - b[0]) * (z - d[2])) / det;
    const v = ((d[2] - a[2]) * (x - d[0]) + (a[0] - d[0]) * (z - d[2])) / det;
    if (u > -1e-9 && v > -1e-9 && u + v < 1 + 1e-9) top = Math.max(top, u * a[1] + v * b[1] + (1 - u - v) * d[1]);
  }
  return top;
}
const drawn = (d) => new Map(materializeIRToScene(d).objects.map((o) => [o.id, o]));
const bottom = (o) => Math.min(...corners(o).map((p) => p[1]));
const codes = (report) => report.diagnostics.map((d) => d.code);

test('ground() stands on the terrain or the floor of the document, not on y = 0', () => {
  const hills = { generator: 'terrainMesh', params: { size: 40, resolution: 33, amplitude: 4, seed: 3 } };
  const scene = drawn(doc({ land: hills, post: ball(0.5, { pos: [6, 0, 5] }) }, rule('ground', 'post')));
  const post = scene.get('post');
  near(bottom(post), topAt(scene.get('land'), matrixOf(post)[12], matrixOf(post)[14]), 0.2, 'post on the hill');

  const room = drawn(doc({ slab: box(6, 0.4, 6, { pos: [0, 0.2, 0], isGround: true }), chair: box(1, 1, 1, { pos: [1, 5, 1] }) }, rule('ground', 'chair')));
  near(bottom(room.get('chair')), 0.4, 1e-6, 'chair on the slab');
});

test('on() and against() keep a position that was given, and use the middle when none was', () => {
  const table = box(2, 1, 2, { pos: [0, 0.5, 0] });
  const scene = drawn(doc(
    { table, a: box(0.2, 0.2, 0.2, { pos: [0.6, 0, -0.5] }), b: box(0.2, 0.2, 0.2), chair: box(0.4, 0.4, 0.4, { pos: [9, 0.2, 0.7] }) },
    rule('on', 'a', 'table'), rule('on', 'b', 'table'), rule('against', 'chair', 'table', { side: '+x' }),
  ));
  const at = (id) => [12, 13, 14].map((k) => +matrixOf(scene.get(id))[k].toFixed(6));
  assert.deepEqual([at('a'), at('b'), at('chair')], [[0.6, 1.1, -0.5], [0, 1.1, 0], [1.2, 0.2, 0.7]]);
  const d = doc({ table, a: box(0.2, 0.2, 0.2, { pos: [0.6, 0, 0] }) }, rule('on', 'a', 'table'));
  const plan = planPatch(d, { op: 'set_param', target: 'a', pos: [-0.6, 0, 0] });
  near(plan.resolvedScene.resolvedNodes.a.pos[0], -0.6, 1e-9, 'a patched pos');
});

test('on() and against() touch the real shape, not its box', () => {
  const angle = Math.PI / 6;
  // A ball of radius r rests on a slope with its middle r / cos(angle) above the surface, measured straight down.
  const ramp = drawn(doc({ ramp: box(6, 0.5, 4, { rot: [0, 0, angle] }), ball: ball(0.5) }, rule('on', 'ball', 'ramp')));
  const m = matrixOf(ramp.get('ball'));
  near(m[13] - topAt(ramp.get('ramp'), m[12], m[14]), 0.5 / Math.cos(angle), 5e-3, 'ball above the ramp');
  // Two round posts side by side touch where their middles are two radii apart. Off centre, that is less along x.
  const round = { generator: 'cylinder', params: { radius: 1, height: 1, segs: 96 } };
  const cups = drawn(doc({ a: round, b: { ...round, pos: [5, 0, 1] } }, rule('against', 'b', 'a', { side: '+x' })));
  near(matrixOf(cups.get('b'))[12], Math.sqrt(3), 5e-3, 'post beside a post');
});

test('text sits in the middle of a board, and a deck that ends inside its supports is pointed out', () => {
  const word = { generator: 'text3D', params: { text: 'STOP', size: 0.2, depth: 0.02 } }; // drawn from its bottom edge
  const sign = drawn(doc({ board: box(2, 1, 0.1, { pos: [1, 2, 0] }), word }, rule('against', 'word', 'board', { side: '+z' })));
  const middle = (o) => [0, 1].map((k) => { const c = corners(o).map((p) => p[k]); return (Math.min(...c) + Math.max(...c)) / 2; });
  middle(sign.get('word')).forEach((v, k) => near(v, [1, 2][k], 1e-6, 'middle of the word'));

  const posts = { a: box(1, 2, 1, { pos: [-5, 1, 0] }), b: box(1, 2, 1, { pos: [5, 1, 0] }), deck: box(1, 0.2, 1) };
  const hints = (more) => codes(lintScene(doc(posts, { kind: 'span', subject: 'deck', from: 'a', to: 'b', ...more }))).filter((c) => c === 'SPAN_END_INSIDE').length;
  assert.deepEqual([hints(), hints({ elevationOffset: 1 }), hints({ from: [-5, 2, 0], to: [5, 2, 0] })], [2, 0, 0]);
});

test('a thing that would land beside its target is an error that says what to do', () => {
  const { conflicts } = evaluateIR(doc({ t: box(1, 1, 1), a: box(0.2, 0.2, 0.2, { pos: [4, 0, 0] }) }, rule('on', 'a', 't')));
  assert.equal(conflicts.length, 1);
  assert.match(conflicts[0].message, /over nothing/);
});

test('overlaps are found at every size, and in boxes whose faces share a plane', () => {
  for (const s of [1e-3, 1, 1e3]) {
    const d = { base: { a: box(s, s, s), b: box(s, s, s, { pos: [0.5 * s, 0, 0] }), c: box(s, s, s, { pos: [0, s, 0] }) } };
    const pairs = lintScene(d).diagnostics.filter((x) => x.code === 'OBB_INTERPENETRATION').map((x) => x.message.match(/"\w+" and "\w+"/)[0]);
    assert.deepEqual(pairs, ['"a" and "b"'], `size ${s}`);
  }
  // Two planks in a cross, flush at top and bottom: no edge of one goes through a face of the other.
  const cross = { base: { a: box(4, 1, 1), b: box(1, 1, 4) } };
  assert.ok(codes(lintScene(cross)).includes('OBB_INTERPENETRATION'));
});

test('hundreds of parts in one place are all compared by shape, and when there are too many the answer says so', () => {
  const placed = (entries) => materializeIRToScene({ base: Object.fromEntries(entries.map((e, i) => [`p${i}`, e])) }).objects.map((o) => ({ ...o, matrix: matrixOf(o) }));
  const answers = (objects, test) => objects.flatMap((a, i) => objects.slice(i + 1).map((b) => test(a, b)));
  const pile = placed(Array.from({ length: 300 }, (_, i) => ball(0.5, { pos: [i * 1e-4, 0, 0] })));
  assert.deepEqual([...new Set(answers(pile, createOverlapTest()))].sort(), ['coincident', 'cross']);

  const ring = (majorR) => ({ generator: 'torus', params: { majorR, minorR: 0.01 } });
  const rings = placed([ring(1), ring(1.03), ring(1.06)]);
  assert.deepEqual(answers(rings, createOverlapTest()), ['none', 'none', 'none']);
  assert.deepEqual(answers(rings, createOverlapTest(1)).at(-1), 'unknown');
  const many = { base: Object.fromEntries(Array.from({ length: 60 }, (_, i) => [`r${i}`, ring(1 + i * 0.03)])) };
  const [first] = evaluateIR(many).conflicts;
  assert.equal(first.boxesOnly, true);
  assert.match(first.message, /Too many parts are close together/);
});

test('rules that can never settle end with an answer', () => {
  const base = {}, rules = [], n = 200;
  for (let i = 0; i < n; i++) {
    base[`n${i}`] = box(1, 1, 1, { pos: [i * 0.01, 0, 0], rot: [0, i * 0.3, 0] });
    for (let j = 1; j < 20; j++) rules.push(rule('clearance', `n${i}`, `n${(i + j) % n}`, { mode: 'resolve' }));
    rules.push(rule('facing', `n${i}`, `n${(i + 1) % n}`));
  }
  const nodes = Object.entries(base).map(([id, e]) => ({ id, size: [1, 1, 1], pos: e.pos, rot: e.rot }));
  assert.ok(solveConstraints(nodes, rules).conflicts.length > 0);
});

test('a node without an id is named by its place in the list', () => {
  const { conflicts } = solveConstraints([{ id: 'a', size: [1, 1, 1] }, null, 5, {}], []);
  assert.deepEqual(conflicts.map((c) => c.code), ['INVALID_NODE', 'INVALID_NODE', 'INVALID_NODE']);
  assert.match(conflicts[0].message, /Node 1 needs an "id"/);
});

test('every mistake in a document is named at once, with the right place for a misplaced key', () => {
  const { diagnostics } = lintScene({
    base: {
      a: box(1, 1, 1, { position: [0, 0, 0], color: 'red' }),
      b: { generator: 'cylindr' },
      c: { generator: 'cylinder', params: { radius: '2' } },
    },
    layout: { constraints: [rule('on', 'a', 'zz')] },
    camera: { eye: [1, 1, 1] },
  });
  const said = diagnostics.map((d) => d.message).join('\n');
  for (const part of [/"position".*"pos"/, /"color".*"material\.color"/, /"camera".*"meta\.camera"/, /"cylindr".*"cylinder"/, /"radius" must be a number, got the text "2"/, /"zz"/]) {
    assert.match(said, part);
  }
});

test('camera and environment settings in meta are checked', () => {
  const said = (meta) => lintScene({ base: { a: box(1, 1, 1, { pos: [0, 0.5, 0] }) }, meta }).diagnostics.map((d) => `${d.severity} ${d.message}`).join('\n');
  assert.match(said({ environment: 5 }), /error meta\.environment must be/);
  assert.match(said({ camera: 'x' }), /error meta\.camera must be/);
  assert.match(said({ enviroment: 'dusk' }), /meta\.enviroment is read by nothing/);
  assert.match(said({ camera: { position: [4, 3, 5], target: [0, 0, 0] } }), /camera\.position.*"eye"/);
  assert.match(said({ camera: { eye: [0, 0, 0], target: [0, 0, 0] } }), /error .*looks nowhere/);
  assert.equal(said({ camera: { eye: [4, 3, 5], target: [0, 0, 0], fovDeg: 45 }, environment: 'dusk' }), '');
});

test('the checker measures the ground where an object stands', () => {
  // A valley: the highest point of the land is far above the ball that stands in it.
  const n = 21, positions = [], indices = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) positions.push(i - 10, Math.abs(i - 10), j - 10);
  for (let i = 0; i + 1 < n; i++) for (let j = 0; j + 1 < n; j++) { const a = i * n + j; indices.push(a, a + 1, a + n, a + n, a + 1, a + n + 1); }
  const land = { generator: 'raw', params: { positions, indices }, isGround: true };
  const inValley = (y) => codes(lintScene({ base: { land, crate: box(0.5, 0.5, 0.5, { pos: [0, y, 0] }) } }));
  assert.ok(!inValley(0.5).includes('BURIED_OBJECT'));
  assert.ok(inValley(6).includes('FLOATING_GEOMETRY'), 'floats above the valley, below its rim');
});

test('an object moved after the scene was built is checked where it is now', () => {
  const scene = materializeIRToScene({ base: { a: box(1, 1, 1, { pos: [0, 0.5, 0] }) } });
  assert.ok(!codes(lintScene(scene)).includes('FLOATING_GEOMETRY'));
  scene.objects[0].transform.pos[1] = 50;
  assert.ok(codes(lintScene(scene)).includes('FLOATING_GEOMETRY'));
});

// ---------------------------------------------------------------------------
// The MCP server
// ---------------------------------------------------------------------------
const still = (args, opts) => handleMcpRequest({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'gelatin_render_still', arguments: { width: 16, height: 16, ...args } } }, opts);

test('a picture of something that cannot be drawn is refused, quickly', async () => {
  const start = performance.now();
  const endless = await still({ scene: { objects: [{ id: 'a', mesh: { positions: { length: 3e8 }, indices: [0, 1, 2] } }] } });
  assert.match(endless.result.structuredContent.error, /"a" mesh/);
  assert.ok(performance.now() - start < 10_000);
  const nowhere = await still({ ir: { base: { a: box(1, 1, 1) }, meta: { camera: { eye: [1, 1, 1], target: [1, 1, 1] } } } });
  assert.match(JSON.stringify(nowhere), /looks nowhere/);
});

test('an answer lists a hundred problems at most, the worst first, and counts the rest', async () => {
  const ask = async (name, args) => (await handleMcpRequest({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args } })).result.structuredContent;
  const pile = { base: Object.fromEntries(Array.from({ length: 20 }, (_, i) => [`b${i}`, box(1, 1, 1, { pos: [i * 0.01, 0.5, 0] })])) };
  pile.base.broken = { generator: 'sphere', params: { radius: -1 } };
  const lint = await ask('gelatin_lint', { ir: pile });
  assert.deepEqual([lint.diagnostics.length, lint.diagnostics[0].severity, lint.diagnostics.length + lint.truncated], [100, 'error', lint.summary.total]);
  delete pile.base.broken;
  const { conflicts, truncated } = await ask('gelatin_plan_patch', { ir: pile, patch: { op: 'add_base', target: 'late', node: box(1, 1, 1, { pos: [0.1, 0.5, 0.1] }) } });
  assert.equal(conflicts.length, 100);
  assert.ok(!conflicts[0].preExisting && truncated > 0);
});

test('names that Windows changes or reserves are refused', { skip: process.platform !== 'win32' }, async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-names-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  for (const outPath of ['sub./y.png', 'sub /y.png', 'CONIN$.png', 'COM\u00b9.png', 'a?.png', 'a|b.png', 'sub*/y.png', 'a\n.png']) {
    const answer = await still({ ir: { base: { a: box(1, 1, 1) } }, outPath }, { root: dir, sandboxRoot: dir, cwd: dir });
    assert.equal(answer.result?.isError, true, outPath);
    assert.match(answer.result?.structuredContent?.error ?? 'written', /not a regular file name/, outPath);
  }
  const long = await still({ ir: { base: { a: box(1, 1, 1) } }, outPath: `${'x'.repeat(300)}.png` }, { root: dir, sandboxRoot: dir, cwd: dir });
  assert.equal(long.result?.isError, true);
  assert.match(long.result?.structuredContent?.error ?? 'written', /longer than 255 bytes/);
  assert.deepEqual(fs.readdirSync(dir), []);
});

test('each patch operation and key has one name, and the old ones point to it', () => {
  const d = { base: { a: box(1, 1, 1) } };
  for (const [patch, hint] of [
    [{ op: 'update_base', target: 'a', pos: [0, 1, 0] }, /"update_base".*Write it as "set_param"/],
    [{ op: 'tombstone', target: 'a' }, /Write it as "delete_base"/],
    [{ op: 'rebind_pin', pinId: 'p' }, /Write it as "set_pin"/],
    [{ ops: [{ op: 'delete_base', id: 'a' }] }, /"id".*Write it as "target"/],
    [{ ops: [{ op: 'remove_pin', id: 'a' }] }, /"id".*Write it as "pinId"/],
    [{ op: 'add_base', target: 'b', entry: box(1, 1, 1) }, /"entry".*Write it as "node"/],
    [{ op: 'add_base', target: 'b', node: { ...box(1, 1, 1), id: 'c' } }, /give one of them/],
    [{ op: 'set_param', id: 'a', pos: [0, 1, 0] }, /needs a "target"/],
  ]) assert.throws(() => planPatch(d, patch), hint);
});
