// The MCP server: every tool, the limits on untrusted requests, the folder images may be written to, and the stdio framing.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import { test } from 'node:test';

import { lintScene, startMcpServer } from '../src/agent/index.mjs';
import { handleMcpRequest, MCP_LIMITS, MCP_TOOLS } from '../src/agent/mcp.mjs';
import { CONSTRAINT_RULES } from '../src/constraints/index.mjs';
import { createIR, hashIR, undoPatch } from '../src/ir/index.mjs';

const box = (more) => ({ generator: 'bevelBox', params: { width: 1, height: 1, length: 1 }, pos: [0, 0.5, 0], material: { color: '#808080' }, ...more });
const DOC = { base: { a: box(), b: box({ pos: [3, 0.5, 0] }) } };
const CAMERA = { eye: [4, 3, 5], target: [1, 0.5, 0], fovDeg: 45 };
const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

const request = (method, params, id = 1) => ({ jsonrpc: '2.0', id, method, params });
const call = async (name, args = {}, opts) => handleMcpRequest(request('tools/call', { name, arguments: args }), opts);
/** The data of a successful call. */
async function ok(name, args, opts) {
  const { result, error } = await call(name, args, opts);
  assert.ok(result && !result.isError, JSON.stringify(error ?? result));
  assert.deepEqual(JSON.parse(result.content[0].text), JSON.parse(JSON.stringify(result.structuredContent)));
  return result.structuredContent;
}
/** The error of a refused tool call (MCP 2025-11-25 isError:true result). */
async function refused(name, args, sandboxCode, opts) {
  const answer = await call(name, args, opts);
  assert.equal(answer.error, undefined, JSON.stringify(answer).slice(0, 400));
  assert.equal(answer.result?.isError, true, JSON.stringify(answer).slice(0, 400));
  assert.equal(answer.result?._meta?.sandboxCode, sandboxCode, JSON.stringify(answer).slice(0, 400));
  assert.equal(answer.result?.structuredContent?.sandboxCode, sandboxCode, JSON.stringify(answer).slice(0, 400));
  assert.equal(answer.id, 1);
  return answer.result.structuredContent.error;
}
function tempFolder(t) {
  const dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-mcp-')));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

// ---------------------------------------------------------------------------
// Protocol and tools
// ---------------------------------------------------------------------------
test('initialize, ping, tools/list, notifications and unknown methods', async () => {
  const { result } = await handleMcpRequest(request('initialize', {}));
  assert.equal(result.protocolVersion, '2025-11-25');
  assert.deepEqual((await handleMcpRequest(request('ping'))).result, {});
  const { tools } = (await handleMcpRequest(request('tools/list'))).result;
  assert.deepEqual(tools.map((t) => t.name), [
    'gelatin_capabilities',
    'gelatin_lint',
    'gelatin_plan_patch',
    'gelatin_apply_patch',
    'gelatin_render_still',
    'gelatin_check_walkability',
    'gelatin_step_sim',
  ]);
  assert.equal(await handleMcpRequest({ jsonrpc: '2.0', method: 'notifications/initialized' }), null);
  assert.equal((await handleMcpRequest(request('nope'))).error.code, -32601);
  assert.equal((await handleMcpRequest('{"jsonrpc":')).error.code, -32700);
  assert.equal((await handleMcpRequest('[]')).error.code, -32600);
  assert.deepEqual([(await handleMcpRequest({ id: 7, method: 'ping' })).error.code, (await handleMcpRequest({ id: 7, method: 'ping' })).id], [-32600, 7]);
  assert.match((await call('gelatin_lnt')).error.message, /did you mean "gelatin_lint"/i);
  assert.ok(MCP_TOOLS.every((tool) => tool.inputSchema.additionalProperties === false));
});

test('gelatin_capabilities lists what the engine really has', async () => {
  const data = await ok('gelatin_capabilities');
  assert.deepEqual(data.constraints, Object.keys(CONSTRAINT_RULES));
  assert.equal(data.sandboxLimits.maxWork, MCP_LIMITS.maxWork);
  assert.ok(data.geometryGenerators.includes('bevelBox') && data.environmentPresets.includes('outdoor') && data.patchOps.includes('set_param'));
  await refused('gelatin_capabilities', { verbose: true }, 'INVALID_PARAMS');
});

test('gelatin_lint gives the same verdict as lintScene', async () => {
  const bad = { base: { a: box({ material: { roughness: 2 } }) } };
  for (const doc of [DOC, bad]) {
    const data = await ok('gelatin_lint', { ir: doc });
    const direct = lintScene(doc);
    assert.deepEqual([data.status, data.summary], [direct.status, direct.summary]);
    assert.deepEqual(data.diagnostics, JSON.parse(JSON.stringify(direct.diagnostics)));
  }
  const plain = { objects: [{ id: 'tri', mesh: { positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 7] } }] };
  assert.equal((await ok('gelatin_lint', { scene: plain, opts: { checkFraming: false } })).status, 'error');
  assert.match(await refused('gelatin_lint', { ir: DOC, opts: { checkFrame: true } }, 'INVALID_PARAMS'), /Did you mean "checkFraming"/);
  assert.match(await refused('gelatin_lint', {}, 'INVALID_PARAMS'), /"scene" or "ir"/);
  await refused('gelatin_lint', { ir: DOC, scene: DOC }, 'INVALID_PARAMS');
});

test('gelatin_plan_patch and gelatin_apply_patch agree, and the result can be undone', async () => {
  const good = { op: 'set_param', target: 'a', pos: [0, 0.5, 4] };
  const bad = { op: 'set_param', target: 'a', pos: [2.6, 0.5, 0] };
  const plan = await ok('gelatin_plan_patch', { ir: DOC, patch: good });
  assert.deepEqual([plan.status, plan.ok, plan.collisionRebuilt, 'candidateIR' in plan], ['ok', true, ['a'], false]);
  const full = await ok('gelatin_plan_patch', { ir: DOC, patch: good, includeFull: true });
  const applied = await ok('gelatin_apply_patch', { ir: DOC, patch: good });
  assert.deepEqual(full.candidateIR, applied.ir);
  assert.equal(hashIR(applied.ir), plan.afterHash);
  assert.equal(hashIR(undoPatch(applied.ir, applied.inversePatch).ir), hashIR(createIR(DOC)));
  assert.equal((await ok('gelatin_lint', { ir: applied.ir, opts: { checkFraming: false } })).summary.errors, 0);

  const refusedPlan = await ok('gelatin_plan_patch', { ir: DOC, patch: bad });
  const refusedPatch = await ok('gelatin_apply_patch', { ir: DOC, patch: bad });
  for (const answer of [refusedPlan, refusedPatch]) {
    assert.deepEqual([answer.status, answer.ok, answer.conflicts[0].code], ['error', false, 'OBB_OVERLAP']);
  }
  assert.equal(refusedPatch.inversePatch, null);

  for (const name of ['gelatin_plan_patch', 'gelatin_apply_patch']) {
    const { result } = await call(name, { ir: DOC, patch: { op: 'set_parm', target: 'a' } });
    assert.ok(result.isError);
    assert.match(result.structuredContent.error, /"set_parm".*"set_param"/);
    assert.match(await refused(name, { ir: DOC }, 'INVALID_PARAMS'), /patch/);
    await refused(name, { ir: DOC, patch: good, buildContext: { maxWork: 1e12 } }, 'INVALID_PARAMS'); // the limit is ours
  }
});

test('gelatin_render_still draws, saves inside the root and returns the image once', async (t) => {
  const root = tempFolder(t);
  const args = { ir: DOC, camera: CAMERA, width: 64, height: 48 };
  const answer = await call('gelatin_render_still', { ...args, outPath: 'shots/a.png', includeBase64: true }, { root });
  const { structuredContent: data, content } = answer.result;
  assert.deepEqual([data.width, data.height, data.conflicts, data.savedPath], [64, 48, [], path.join(fs.realpathSync.native(root), 'shots', 'a.png')]);
  assert.ok(data.coverage.sceneCoveragePercent > 1);
  const saved = fs.readFileSync(data.savedPath);
  assert.deepEqual(saved.subarray(0, 8), PNG);
  assert.equal(content[1].data, saved.toString('base64'));
  assert.ok(!content[0].text.includes(content[1].data.slice(0, 40)), 'the image is not repeated in the text');
  await ok('gelatin_render_still', { ...args, outPath: 'shots/a.png' }, { root }); // a PNG may be replaced

  const overlapping = { base: { a: box(), b: box({ pos: [0.5, 0.5, 0] }) } };
  assert.equal((await ok('gelatin_render_still', { ...args, ir: overlapping })).conflicts[0].code, 'OBB_OVERLAP');
  await ok('gelatin_render_still', { ...args, aov: 'normal', environment: { preset: 'dusk', exposure: 1 } });

  assert.match(await refused('gelatin_render_still', { ...args, environment: 'duks' }, 'INVALID_PARAMS'), /Did you mean "dusk"/);
  assert.match(await refused('gelatin_render_still', { ...args, environment: { sunPower: 1 } }, 'INVALID_PARAMS'), /sunIntensity/);
  assert.match(await refused('gelatin_render_still', { ...args, environment: { exposure: 'bright' } }, 'INVALID_PARAMS'), /"exposure".*finite number/);
  await refused('gelatin_render_still', { ...args, aov: 'depths' }, 'INVALID_PARAMS');
  await refused('gelatin_render_still', { ...args, width: 5000 }, 'INVALID_PARAMS');
  await refused('gelatin_render_still', { ...args, camera: { eye: [1, 1, 1], target: [1, 1, 1] } }, 'INVALID_PARAMS');
  await refused('gelatin_render_still', { ...args, camera: { near: 5, far: 1 } }, 'INVALID_PARAMS');
  const empty = await call('gelatin_render_still', { scene: { objects: [] } });
  assert.match(empty.result.structuredContent.error, /non-empty "objects"/);
});

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------
test('images can only be written as .png files inside the root folder', async (t) => {
  const outer = tempFolder(t);
  const root = path.join(outer, 'root');
  const sibling = path.join(outer, 'root-evil'); // shares its first letters with the root
  for (const dir of [root, sibling, path.join(root, 'sub')]) fs.mkdirSync(dir);
  fs.writeFileSync(path.join(sibling, 'victim.png'), PNG);
  fs.writeFileSync(path.join(root, 'notes.png'), 'not an image');
  fs.symlinkSync(sibling, path.join(root, 'link'), 'junction');
  fs.linkSync(path.join(sibling, 'victim.png'), path.join(root, 'hard.png'));

  const before = JSON.stringify(fs.readdirSync(outer, { recursive: true }).sort());
  const args = { ir: DOC, camera: CAMERA, width: 16, height: 16 };
  for (const [outPath, code] of [
    ['../escaped.png', 'PATH_OUTSIDE_SANDBOX'],
    ['sub/../../escaped.png', 'PATH_OUTSIDE_SANDBOX'],
    ['../root-evil/escaped.png', 'PATH_OUTSIDE_SANDBOX'],
    [path.join(sibling, 'escaped.png'), 'PATH_OUTSIDE_SANDBOX'],
    [path.join(outer, 'escaped.png'), 'PATH_OUTSIDE_SANDBOX'],
    ['link/escaped.png', 'PATH_OUTSIDE_SANDBOX'],
    ['link/new/escaped.png', 'PATH_OUTSIDE_SANDBOX'],
    ['hard.png', 'REFUSED_OVERWRITE'],
    ['notes.png', 'REFUSED_OVERWRITE'],
    ['still.txt', 'INVALID_PATH'],
    ['still', 'INVALID_PATH'],
    ['hard.png/new/still.png', 'INVALID_PATH'],
    ['', 'INVALID_PATH'],
    ['a\0.png', 'INVALID_PATH'],
    ...(process.platform === 'win32' ? [['notes.png:hidden.png', 'INVALID_PATH'], ['sub/NUL.png', 'INVALID_PATH'], ['..\\escaped.png', 'PATH_OUTSIDE_SANDBOX']] : []),
  ]) {
    await refused('gelatin_render_still', { ...args, outPath }, code, { root });
  }
  assert.equal(JSON.stringify(fs.readdirSync(outer, { recursive: true }).sort()), before, 'nothing was created');
  assert.deepEqual(fs.readFileSync(path.join(sibling, 'victim.png')), PNG);
  assert.equal(fs.readFileSync(path.join(root, 'notes.png'), 'utf8'), 'not an image');
  const inside = await ok('gelatin_render_still', { ...args, outPath: path.join(root, 'sub', 'absolute.png') }, { root });
  // A root can have a second name: a link, or a short name on Windows.
  const alias = path.join(outer, 'alias');
  fs.symlinkSync(root, alias, 'junction');
  await ok('gelatin_render_still', { ...args, outPath: path.join(alias, 'sub', 'alias.png') }, { root: alias });
  await refused('gelatin_render_still', { ...args, outPath: path.join(alias, '..', 'escaped.png') }, 'PATH_OUTSIDE_SANDBOX', { root: alias });
  assert.ok(fs.existsSync(path.join(root, 'sub', 'alias.png')));
  fs.rmSync(path.join(root, 'sub', 'alias.png')); fs.unlinkSync(alias);
  assert.ok(fs.existsSync(inside.savedPath));
});

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------
test('requests that would block the server are refused quickly, with advice', async () => {
  const many = (count, entry) => ({ base: Object.fromEntries(Array.from({ length: count }, (_, i) => [`part_${i}`, entry(i)])) });
  const gears = many(30, (i) => ({ generator: 'involuteGear', params: { teeth: 2000, module: 0.01 + i * 1e-4 } }));
  const fields = many(64, (i) => ({ generator: 'sdfMesh', params: { resolution: 64, primitives: [{ prim: 'sphere', params: [0.4 + i * 1e-3] }] } }));
  // 500 sheets in front of each other are cheap to build, but each covers every pixel.
  const sheets = many(500, (i) => ({ generator: 'bevelBox', params: { width: 50, height: 50, length: 0.001 }, pos: [0, 0, i * 0.01], collidable: false }));
  const patch = { op: 'set_param', target: 'part_0', pos: [0, 1, 0] };
  const mesh = { positions: new Array(9).fill(0).map((_, i) => i % 4), indices: Array.from({ length: 30000 }, (_, i) => i % 3) };
  const scattered = { objects: [{ id: 'a', mesh }], scatterLayers: [{ id: 's', mesh, count: 100000, records: [] }] };

  const start = process.cpuUsage();
  for (const ir of [gears, fields]) {
    for (const [name, args] of [['gelatin_lint', {}], ['gelatin_render_still', {}], ['gelatin_plan_patch', { patch }], ['gelatin_apply_patch', { patch }]]) {
      const message = await refused(name, { ir, ...args }, 'WORK_LIMIT_EXCEEDED');
      assert.match(message, /"part_\d+".*Lower/);
    }
  }
  const rules = { base: { part_0: box(), part_1: box({ pos: [3, 0.5, 0] }) }, pins: {} };
  for (let i = 0; i < 35000; i++) rules.pins[i] = { target: 'part_0' };
  assert.match(await refused('gelatin_plan_patch', { ir: rules, patch }, 'WORK_LIMIT_EXCEEDED'), /35000 pins/);
  for (const name of ['gelatin_lint', 'gelatin_render_still']) assert.match(await refused(name, { scene: scattered }, 'WORK_LIMIT_EXCEEDED'), /scattered copies/);
  const message = await refused('gelatin_render_still', { ir: sheets, camera: { eye: [0, 0, 20], target: [0, 0, 0] }, width: 1024, height: 1024 }, 'WORK_LIMIT_EXCEEDED');
  assert.match(message, /Lower width and height/);
  const { user, system } = process.cpuUsage(start);
  assert.ok((user + system) / 1e6 < 10, `refusing took ${(user + system) / 1e6}s`);
});

test('part count, nesting and prototype keys are limited', async () => {
  const base = Object.fromEntries(Array.from({ length: MCP_LIMITS.maxParts + 1 }, (_, i) => [`p${i}`, box()]));
  await refused('gelatin_lint', { ir: { base } }, 'PART_LIMIT_EXCEEDED');
  let deep = {};
  for (let i = 0; i < 40; i++) deep = { deep };
  const deepAnswer = await call('gelatin_lint', { ir: { base: {}, meta: deep } });
  assert.deepEqual([deepAnswer.id, deepAnswer.error?.data?.sandboxCode], [1, 'JSON_DEPTH_EXCEEDED']);
  const answer = await handleMcpRequest('{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"gelatin_lint","arguments":{"ir":{"base":{},"meta":{"__proto__":{"x":1}}}}}}');
  assert.deepEqual([answer.id, answer.error.data.sandboxCode], [4, 'DISALLOWED_KEY']);
});

const filler = (size) => 'x'.repeat(size);
const OVERSIZED = [
  ['the id first', 41, (pad) => `{"jsonrpc":"2.0","id":41,"method":"tools/call","params":{"id":1,"pad":"${pad}"}}`],
  ['the id last', 'req "42"', (pad) => `{"params":{"id":1,"list":[{"id":2}],"pad":"${pad}"},"method":"tools/call","jsonrpc":"2.0","id":"req \\"42\\""}`],
  ['an id inside a text', 43, (pad) => `{"jsonrpc":"2.0","method":"\\"id\\":9,","params":["\\"id\\": 1", "${pad}"], "id" : 43 }`],
  ['no id', null, (pad) => `{"jsonrpc":"2.0","method":"x","params":{"id":5,"pad":"${pad}"}}`],
];

test('a request that is too large is answered with its own id', async () => {
  for (const [what, id, make] of OVERSIZED) {
    const answer = await handleMcpRequest(make(filler(5000)), { maxPayloadBytes: 1000 });
    assert.deepEqual([answer.id, answer.error.data.sandboxCode], [id, 'PAYLOAD_TOO_LARGE'], what);
    assert.match(answer.error.message, /limit is 1000/);
  }
  const object = await handleMcpRequest(request('tools/call', { pad: filler(5000) }, 44), { maxPayloadBytes: 1000 });
  assert.deepEqual([object.id, object.error.data.sandboxCode], [44, 'PAYLOAD_TOO_LARGE']);
});

// ---------------------------------------------------------------------------
// stdio
// ---------------------------------------------------------------------------
const asLine = (json) => `${json}\n`;
const withHeader = (json) => `Content-Length: ${Buffer.byteLength(json)}\r\n\r\n${json}`;

/** Send text in pieces of `size` bytes and return every answer. */
async function talk(text, size, opts) {
  const input = new PassThrough();
  const output = new PassThrough();
  const server = startMcpServer({ input, output, ...opts });
  const bytes = Buffer.from(text);
  for (let i = 0; i < bytes.length; i += size) input.write(bytes.subarray(i, i + size));
  input.end();
  await new Promise((done) => input.once('end', () => setImmediate(done)));
  await server.flush();
  server.stop();
  const said = output.read()?.toString('utf8') ?? '';
  return said.split(/Content-Length: \d+\r\n\r\n|\n/).filter(Boolean).map((json) => JSON.parse(json));
}

test('messages are read as lines or with a Content-Length, in any pieces', async () => {
  const pings = [1, 'zwei', 3].map((id) => JSON.stringify({ ...request('ping', { text: 'é 日本\n' }, id) }));
  for (const frame of [asLine, withHeader]) {
    for (const size of [1, 7, 1e6]) {
      assert.deepEqual((await talk(pings.map(frame).join(''), size)).map((a) => a.id), [1, 'zwei', 3]);
    }
  }
  assert.deepEqual((await talk(pings[0], 1e6)).map((a) => a.id), [1], 'the last line may lack a line break');
  const mixed = await talk(`${asLine('{broken')}${asLine(pings[0])}`, 5);
  assert.deepEqual(mixed.map((a) => a.error?.code ?? a.id), [-32700, 1]);
});

test('an oversized message is answered once with its id, and the next one still works', async () => {
  const next = JSON.stringify(request('ping', {}, 'next'));
  for (const frame of [asLine, withHeader]) {
    for (const [what, id, make] of OVERSIZED) {
      for (const size of [13, 1e6]) {
        const answers = await talk(frame(make(filler(5000))) + frame(next), size, { maxPayloadBytes: 1000 });
        assert.deepEqual(answers.map((a) => [a.id, a.error?.data.sandboxCode]), [[id, 'PAYLOAD_TOO_LARGE'], ['next', undefined]], `${what}, ${frame.name}, ${size}`);
      }
    }
  }
});
