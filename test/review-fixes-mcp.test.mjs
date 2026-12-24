// Regression tests for the reviewed defects of the MCP server.
import assert from 'node:assert/strict';
import { PassThrough } from 'node:stream';
import { test } from 'node:test';

import { startMcpServer } from '../src/agent/index.mjs';
import { buildChromeRenderHtml, handleMcpRequest, MCP_LIMITS } from '../src/agent/mcp.mjs';
import { createScene, packCompactScatter, unpackCompactScatter } from '../src/core/index.mjs';
import { defineMaterial, fbm, vec3 } from '../src/field/index.mjs';
import { bevelBox } from '../src/geom/index.mjs';

const request = (method, params, id = 1) => ({ jsonrpc: '2.0', id, method, params });
const toolCall = (name, args, id = 1) => request('tools/call', { name, arguments: args }, id);
async function ok(name, args) {
  const { result, error } = await handleMcpRequest(toolCall(name, args));
  assert.ok(result && !result.isError, JSON.stringify(error ?? result));
  return result.structuredContent;
}
const box = (width, height, length, more) => ({ generator: 'bevelBox', params: { width, height, length }, material: { color: '#808080' }, ...more });

// ---------------------------------------------------------------------------
// D11
// ---------------------------------------------------------------------------
const FLOOR = { base: { floor: box(30, 0.4, 30, { pos: [0, -0.2, 0], isGround: true }) } };
const walk = async (more) => (await ok('gelatin_step_sim', { ir: FLOOR, steps: 10, ...more })).character;

test('D11: gelatin_step_sim jumps on the first tick when the character starts on the ground', async () => {
  const later = await walk({ character: { pos: [0, 0, 0] }, actions: [{ atTick: 1, jump: true }] });
  assert.ok(later.position[1] > 0.8, `a jump on the second tick works: ${later.position}`);
  for (const y of [0, 0.004, 0.005]) {
    const first = await walk({ character: { pos: [0, y, 0] }, jump: true });
    assert.ok(first.position[1] > later.position[1], `started at ${y}: y ${first.position[1]} after ten ticks, ${later.position[1]} when it jumps one tick later`);
    assert.equal(first.grounded, false);
    assert.deepEqual(await walk({ character: { pos: [0, y, 0] }, actions: [{ atTick: 0, jump: true }] }), first, 'the same jump as a timed action');
  }
  const low = await walk({ character: { pos: [0, 0, 0] }, jump: true, steps: 1, fixedDt: 0.01 });
  assert.ok(Math.abs(low.velocity[1] - (7.8 - 22 * 0.01)) < 1e-5, `one tick of gravity after the jump: ${low.velocity}`);
});

test('D11: a first-tick jump needs ground under the character, and nothing else changes', async () => {
  for (const pos of [[0, 1, 0], [0, 0.05, 0], [40, 0, 0]]) {
    for (const fixedDt of [1 / 60, 0.25]) {
      const more = { character: { pos }, fixedDt, wishVel: [1, 0, 0] };
      assert.deepEqual(await walk({ ...more, jump: true }), await walk(more), `airborne at ${pos}`);
    }
  }
  const { ticks, elapsedSeconds, character } = await ok('gelatin_step_sim', { ir: FLOOR, steps: 10, character: { pos: [0, 0, 0] }, jump: true });
  assert.deepEqual([ticks, elapsedSeconds, character.steppedUpCount], [10, 0.166667, 0]);
  const triggers = [{ id: 'zone', shape: 'box', pos: [0, 1, 0], halfExtents: [2, 3, 2] }];
  const events = async (jump) => (await ok('gelatin_step_sim', { ir: FLOOR, steps: 10, character: { pos: [0, 0, 0] }, jump, triggers })).triggerEvents;
  assert.deepEqual(await events(true), await events(false), 'looking for the ground fires no trigger');
});

test('D11: a first-tick jump works on slopes and at the edge of a box, like one on the second tick', async () => {
  const starts = [2, 6, 10, 20, 30, 44].map((degrees) => {
    const a = (degrees * Math.PI) / 180;
    return [`a slope of ${degrees} degrees`, { base: { ramp: box(30, 0.4, 30, { pos: [Math.sin(a) * 0.2, -Math.cos(a) * 0.2, 0], rot: [0, 0, a] }) } }, 0];
  });
  const block = { base: { block: { generator: 'bevelBox', params: { width: 2, height: 1, length: 2, bevel: 0 }, material: { color: '#808080' }, pos: [0, -0.5, 0] } } };
  for (const past of [0, 0.04, 0.05, 0.08]) starts.push([`${past} m past an edge`, block, 1 + past]);
  for (const [name, ir, x] of starts) {
    const rest = await walk({ ir, character: { pos: [x, 0.03, 0] }, steps: 60 });
    assert.equal(rest.grounded, true, name);
    for (const pos of [[x, 0, 0], rest.position]) {
      const later = await walk({ ir, character: { pos }, actions: [{ atTick: 1, jump: true }], steps: 11 });
      const first = await walk({ ir, character: { pos }, jump: true });
      assert.ok(later.position[1] > 0.9 && Math.abs(first.position[1] - later.position[1]) < 0.01, `${name}, from ${pos}: y ${first.position[1]}, ${later.position[1]} one tick later`);
    }
  }
});

test('D11: a first-tick jump that finds no ground leaves the trigger events alone', async () => {
  // In the air and 25 cm inside a wall. Only the start place touches the thin trigger; the first move leaves the wall.
  const ir = { base: { wall: box(2, 6, 6, { pos: [1.1, 0, 0] }) } };
  const triggers = [{ id: 'thin', shape: 'box', pos: [0.33, 0.9, 0], halfExtents: [0.02, 0.5, 0.5] }];
  const events = async (jump) => (await ok('gelatin_step_sim', { ir, triggers, character: { pos: [0, 0, 0] }, jump, steps: 3 })).triggerEvents.map((e) => `${e.type} ${e.tick}`);
  assert.deepEqual(await events(false), ['enter 1', 'exit 2']);
  assert.deepEqual(await events(true), ['enter 1', 'exit 2']);
});

// ---------------------------------------------------------------------------
// D12
// ---------------------------------------------------------------------------
/** Run the script of the page and return the scene it hands to mountViewer(). */
async function sceneOnPage(html) {
  const script = /<script type="module">([\s\S]*)<\/script>/.exec(html)[1].replace(/^import .*$/gm, '');
  const window = {};
  let mounted = null;
  const mountViewer = async (_canvas, scene) => { mounted = scene; return { advance: async () => {} }; };
  new Function('mountViewer', 'materializeIRToScene', 'document', 'window', script)(mountViewer, null, { getElementById: () => ({}) }, window);
  for (let i = 0; i < 100 && !window.__G4_READY && !window.__G4_ERROR; i++) await new Promise(setImmediate);
  assert.equal(window.__G4_ERROR, undefined);
  return mounted;
}
const page = (scene, more) => buildChromeRenderHtml({ ir: null, scene, camera: null, width: 64, height: 48, aov: 'beauty', environment: null, ...more });

test('D12: the page of a WebGPU still gets everything a plain scene holds', async () => {
  const mesh = bevelBox(1, 1, 1, 0);
  const lines = { ...mesh, topology: 'line-list', colors: new Uint8Array(mesh.vertexCount * 4).fill(200), joints: new Uint16Array(mesh.vertexCount * 4), weights: new Float32Array(mesh.vertexCount * 4).fill(0.25), morphTargets: [{ name: 'up', positions: new Float32Array(mesh.positions.length).fill(0.5) }] };
  const scene = createScene({ preset: 'studio' });
  scene.add('hidden', mesh, { id: 'grey', color: '#808080' }, { visible: false });
  scene.add('wire', lines, 'grey', { castShadow: false, renderOrder: 3, layerMask: 5, morphWeights: [0.5], pickId: 77, groups: [{ start: 0, count: 6, materialIndex: 0 }] });
  scene.objects[1].topology = 'line-strip';
  scene.addScatter('grass', mesh, 'grey', packCompactScatter([{ pos: [1, 2, 3], scale: 0.5 }, { pos: [4, 5, 6] }]), 2, { maxDistance: 30 });
  scene.add('waves', mesh, defineMaterial((f) => ({ color: '#336699', roughness: fbm(f.pos, { octaves: 2 }), positionOffset: vec3(0, 0.1, 0) })), { userData: { onClick() {} } });
  scene.addSkin({ id: 'bones', jointCount: 1, jointMatrices: new Float32Array(16).fill(1) });
  scene.addAreaLight({ id: 'panel', shape: 'rect', width: 2, height: 1 });
  scene.addDecal({ id: 'mark', pos: [0, 1, 0] });
  scene.style = 'toon';
  scene.scatterSkyMap = { width: 1, height: 1, bounds: [0, 0, 1, 1], data: new Uint8Array([9]), strength: 0.5 };
  scene.textures = [{ index: 0, mimeType: 'image/png', bytes: new Uint8Array([1, 2, 3]) }];

  const lost = new Set();
  const got = await sceneOnPage(page(scene, { lost }));
  assert.deepEqual(got.objects.map((o) => [o.id, o.visible]), [['hidden', false], ['wire', true], ['waves', true]]);
  const wire = got.objects[1];
  assert.deepEqual([wire.topology, wire.mesh.topology, wire.castShadow, wire.renderOrder, wire.layerMask, wire.pickId], ['line-strip', 'line-list', false, 3, 5, 77]);
  assert.deepEqual(wire.groups, scene.objects[1].groups);
  assert.deepEqual(wire.morphWeights, new Float32Array([0.5]));
  for (const key of ['positions', 'normals', 'uvs', 'attributes', 'indices', 'colors', 'joints', 'weights', 'morphTargets', 'bounds', 'vertexCount', 'indexCount']) assert.deepEqual(wire.mesh[key], lines[key], `mesh.${key} keeps its values and its type`);
  const [grass] = got.scatterLayers;
  assert.deepEqual([grass.id, grass.count, grass.maxDistance, grass.visible], ['grass', 2, 30, true]);
  assert.deepEqual(unpackCompactScatter(grass.records), unpackCompactScatter(scene.scatterLayers[0].records));
  assert.ok(grass.mesh.positions instanceof Float32Array && grass.mesh.indices instanceof Uint32Array);
  for (const key of ['skins', 'decals', 'scatterSkyMap', 'textures', 'lights', 'environment']) assert.deepEqual(got[key], scene[key], key);
  assert.deepEqual([got.areaLights[0].id, got.areaLights[0].width], ['panel', 2]);
  assert.deepEqual(got.materials.map((m) => [m.id, m.fieldGraph?.wgsl, m.fieldGraph?.wgslVertex]), scene.materials.map((m) => [m.id, m.fieldGraph?.wgsl, m.fieldGraph?.wgslVertex]));
  assert.equal(got.style.mode, 'toon');
  assert.deepEqual([...lost], []);
});

test('D12: a WebGPU still of a scene that came as JSON gets typed meshes and packed scatter', async () => {
  const plain = ({ positions, normals, uvs, attributes, indices }) => Object.fromEntries(Object.entries({ positions, normals, uvs, attributes, indices }).map(([k, v]) => [k, [...v]]));
  const mesh = plain(bevelBox(1, 1, 1, 0));
  let scene = null;
  const webgpuRenderer = (req) => { scene = req.scene; return new Uint8Array(16); };
  const args = { backend: 'webgpu', scene: { objects: [{ id: 'a', mesh, visible: false }], scatterLayers: [{ id: 's', mesh, records: [{ pos: [1, 0, 0] }] }] } };
  assert.equal((await handleMcpRequest(toolCall('gelatin_render_still', args), { webgpuRenderer })).result.isError, false);
  const got = await sceneOnPage(page(scene));
  assert.equal(got.objects[0].visible, false);
  assert.deepEqual(unpackCompactScatter(got.scatterLayers[0].records).map((r) => r.pos), [[1, 0, 0]]);
  for (const { mesh: m } of [got.objects[0], got.scatterLayers[0]]) {
    assert.ok(m.positions instanceof Float32Array && m.normals instanceof Float32Array && m.indices instanceof Uint32Array);
    assert.deepEqual([...m.positions], mesh.positions);
  }
});

test('D12: what cannot be sent to the page of a WebGPU still is named', async () => {
  const scene = createScene({ preset: 'studio' });
  scene.add('box', bevelBox(1, 1, 1, 0), { id: 'm', color: '#808080', normalTexture: { bitmap: new Map([['pixels', 1]]) } });
  scene.materials[0].roughness = Infinity;
  scene.objects[0].onDraw = () => {};
  const lost = new Set();
  const got = await sceneOnPage(page(scene, { lost }));
  assert.deepEqual([...lost].sort(), ['normalTexture', 'onDraw', 'roughness']);
  assert.equal(got.materials[0].color, '#808080');
});

// ---------------------------------------------------------------------------
// D15
// ---------------------------------------------------------------------------
test('D15: a JSON-RPC batch is answered with an array, in order', async () => {
  const note = { jsonrpc: '2.0', method: 'notifications/initialized' };
  assert.deepEqual(await handleMcpRequest(JSON.stringify([request('ping')])), [{ jsonrpc: '2.0', id: 1, result: {} }]);
  const mixed = [request('ping', undefined, 'a'), note, JSON.stringify(request('ping')), [request('ping')], request('nope', undefined, 'b'), request('initialize', {}, 'c'), toolCall('gelatin_lint', { ir: FLOOR }, 'd')];
  for (const batch of [mixed, JSON.stringify(mixed)]) {
    const answers = await handleMcpRequest(batch);
    assert.deepEqual(answers.map((a) => [a.id, a.error?.code]), [['a', undefined], [null, -32600], [null, -32600], ['b', -32601], ['c', -32600], ['d', undefined]]);
    assert.equal(answers[5].result.isError, false);
  }
  assert.equal(await handleMcpRequest([note, note]), null, 'nothing to say about notifications');
  const empty = await handleMcpRequest([]);
  assert.deepEqual([empty.id, empty.error.code], [null, -32600]);
});

test('D15: a batch stays within the limits of the server', async () => {
  const big = await handleMcpRequest([request('ping'), request('ping', { pad: 'x'.repeat(300) }, 2)], { maxPayloadBytes: 256 });
  assert.deepEqual([big.id, big.error.code, big.error.data.sandboxCode], [null, -32600, 'PAYLOAD_TOO_LARGE']);
  const halves = [1, 2].map((id) => request('ping', { pad: 'x'.repeat(150) }, id));
  for (const batch of [halves, JSON.stringify(halves)]) assert.equal((await handleMcpRequest(batch, { maxPayloadBytes: 256 })).error?.data.sandboxCode, 'PAYLOAD_TOO_LARGE', 'the limit is for the whole batch');

  const base = Object.fromEntries(Array.from({ length: MCP_LIMITS.maxParts + 1 }, (_, i) => [`p${i}`, {}]));
  const [parts, ping] = await handleMcpRequest([toolCall('gelatin_lint', { ir: { base } }), request('ping', undefined, 2)]);
  assert.equal(parts.result._meta.sandboxCode, 'PART_LIMIT_EXCEEDED');
  assert.deepEqual(ping.result, {});
  const many = await handleMcpRequest(Array.from({ length: MCP_LIMITS.maxBatch + 1 }, (_, i) => request('ping', undefined, i)));
  assert.deepEqual([many.id, many.error.code, many.error.data.sandboxCode], [null, -32600, 'BATCH_LIMIT_EXCEEDED']);
});

test('D15: one odd message in a batch does not cost the other answers', async () => {
  const text = (id, params) => `{"jsonrpc":"2.0","id":${id},"method":"ping","params":${params}}`;
  for (const depth of [20, 2000, 200000]) {
    const [ping, deep] = await handleMcpRequest(`[${text(1, '{}')},${text(2, '['.repeat(depth) + ']'.repeat(depth))}]`);
    assert.deepEqual([ping.id, ping.result], [1, {}]);
    assert.deepEqual([deep.id, deep.error.code, deep.error.data.sandboxCode], [2, -32602, 'JSON_DEPTH_EXCEEDED'], `${depth} levels`);
  }
  // 1e20 is written again as 100000000000000000000, so only the size of the text itself counts.
  const numbers = text(3, `{"a":[${Array(200000).fill('1e20').join(',')}]}`);
  assert.ok(numbers.length < MCP_LIMITS.maxPayloadBytes);
  assert.deepEqual((await handleMcpRequest(`[${numbers}]`))[0], { jsonrpc: '2.0', id: 3, result: {} });
});

test('D15: the stdio server answers a batch with one message', async () => {
  const input = new PassThrough(), output = new PassThrough();
  const server = startMcpServer({ input, output });
  input.end(`${JSON.stringify([request('ping', undefined, 1), request('ping', undefined, 2)])}\n${JSON.stringify([{ jsonrpc: '2.0', method: 'notifications/initialized' }])}\n${JSON.stringify(request('ping', undefined, 3))}\n`);
  await new Promise((done) => input.once('end', () => setImmediate(done)));
  await server.flush();
  server.stop();
  const lines = output.read().toString('utf8').trim().split('\n').map((line) => JSON.parse(line));
  assert.deepEqual(lines.map((l) => (Array.isArray(l) ? l.map((a) => a.id) : l.id)), [[1, 2], 3]);
});
