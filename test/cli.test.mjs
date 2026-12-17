// The command line, run as a real child process.
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { before, after, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { CONSTRAINT_RULES } from '../src/constraints/index.mjs';
import { ENVIRONMENT_PRESETS, MATERIAL_KEYS } from '../src/core/index.mjs';
import { IR_PATCH_OPS } from '../src/ir/index.mjs';

const CLI = fileURLToPath(new URL('../gelatin.mjs', import.meta.url));
let dir;
before(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-cli-')); });
after(() => fs.rmSync(dir, { recursive: true, force: true }));

const file = (name, data) => {
  fs.writeFileSync(path.join(dir, name), typeof data === 'string' ? data : JSON.stringify(data));
  return name;
};
function run(...args) {
  const { status, stdout, stderr } = spawnSync(process.execPath, [CLI, ...args], { cwd: dir, encoding: 'utf8' });
  return { status, stdout, stderr };
}
function data(result, status = 0) {
  assert.equal(result.status, status, result.stderr || result.stdout);
  return JSON.parse(status === 0 || result.stdout ? result.stdout : result.stderr);
}
const errorOf = (result) => {
  assert.equal(result.status, 1, result.stdout);
  return JSON.parse(result.stderr).message;
};

const box = (pos, more) => ({ generator: 'bevelBox', params: { width: 1, height: 1, length: 1 }, pos, material: { color: '#808080' }, ...more });
const DOC = { base: { a: box([0, 0.5, 0]), b: box([3, 0.5, 0]) }, meta: { camera: { eye: [5, 4, 6], target: [1.5, 0.5, 0], fovDeg: 45 } } };

test('help lists every command, and none of the removed ones', () => {
  for (const args of [[], ['help'], ['--help']]) {
    const { status, stdout } = run(...args);
    assert.equal(status, 0);
    for (const command of ['help', 'schema', 'check', 'plan-patch', 'stills', 'mcp']) assert.match(stdout, new RegExp(`(?:npx gelatin|gelatin\\.mjs) ${command}`));
    assert.doesNotMatch(stdout, /port/);
  }
  assert.match(errorOf(run('port')), /Unknown command "port"/);
});

test('schema prints what the engine accepts', () => {
  assert.deepEqual(data(run('schema')).topics, ['ir', 'material', 'constraints', 'scene']);
  const schema = (topic) => data(run('schema', topic)).schema;
  assert.deepEqual(schema('ir').patchOps, [...IR_PATCH_OPS]);
  assert.deepEqual(schema('material').keys, [...MATERIAL_KEYS]);
  assert.deepEqual(schema('constraints').kinds, JSON.parse(JSON.stringify(CONSTRAINT_RULES)));
  assert.deepEqual(schema('scene').environmentPresets, Object.keys(ENVIRONMENT_PRESETS));
  assert.equal(data(run('check', file('example.json', schema('ir').example), '--no-framing')).status, 'ok', 'the example is valid');
  assert.match(errorOf(run('schema', 'materials')), /Unknown schema topic/);
});

test('check reports problems and sets the exit code', () => {
  assert.equal(data(run('check', file('doc.json', DOC))).status, 'ok');
  const bad = data(run('check', file('bad.json', { base: { a: box([0, 0.5, 0], { colidable: true }) } })), 1);
  assert.deepEqual([bad.status, bad.diagnostics[0].code, bad.diagnostics[0].id], ['error', 'IR_UNKNOWN_KEY', 'a']);
  const { stdout } = run('check', file('many.json', { base: Object.fromEntries(Array.from({ length: 30 }, (_, i) => [`p${i}`, box([i * 2, 9, 0])])) }), '--no-framing', '--max-lines', '10');
  assert.ok(stdout.trim().split('\n').length <= 10);
  assert.match(errorOf(run('check')), /Usage/);
  assert.match(errorOf(run('check', 'missing.json')), /missing\.json/);
  assert.match(errorOf(run('check', file('broken.json', '{"base":'))), /"broken\.json" is not valid JSON/);
  assert.match(errorOf(run('check', file('list.json', []))), /must hold a JSON object/);
  assert.match(errorOf(run('check', 'doc.json', '--max-lines', 'ten')), /--max-lines/);
});

test('plan-patch says whether a patch fits, and how to fix it', () => {
  file('doc.json', DOC);
  const good = data(run('plan-patch', 'doc.json', file('good.json', { op: 'set_param', target: 'a', pos: [0, 0.5, 4] })));
  assert.deepEqual([good.status, good.collisionRebuilt, 'candidateIR' in good], ['ok', ['a'], false]);
  const bad = data(run('plan-patch', 'doc.json', file('into.json', { op: 'set_param', target: 'a', pos: [2.6, 0.5, 0] })), 1);
  assert.deepEqual([bad.status, bad.conflicts[0].code], ['error', 'OBB_OVERLAP']);
  assert.match(errorOf(run('plan-patch', 'doc.json', file('typo.json', { op: 'set_parm', target: 'a' }))), /"set_parm".*"set_param"/);
  assert.match(errorOf(run('plan-patch', 'doc.json')), /Usage/);
});

test('stills writes an image for each channel', () => {
  file('doc.json', DOC);
  const out = data(run('stills', 'doc.json', '--out', 'shots', '--aov', 'beauty,normal', '--width', '64', '--height', '48'));
  assert.deepEqual(out.files.map((f) => path.basename(f.path)), ['doc_beauty.png', 'doc_normal.png']);
  for (const { path: image } of out.files) {
    const png = fs.readFileSync(image);
    assert.deepEqual([png.toString('latin1', 1, 4), png.readUInt32BE(16), png.readUInt32BE(20)], ['PNG', 64, 48]);
  }
  assert.ok(out.coverage.sceneCoveragePercent > 1);
  assert.deepEqual(out.conflicts, []);
  const overlapping = data(run('stills', file('overlap.json', { base: { a: box([0, 0.5, 0]), b: box([0.5, 0.5, 0]) } }), '--width', '32', '--height', '32'));
  assert.equal(overlapping.conflicts[0].code, 'OBB_OVERLAP');
  assert.match(errorOf(run('stills', 'doc.json', '--aov', 'beuty')), /Invalid AOV "beuty"/);
  assert.match(errorOf(run('stills', 'doc.json', '--width', '99999')), /--width/);
  assert.match(errorOf(run('stills', file('empty.json', { objects: [] }))), /non-empty "objects"/);
});

test('mcp serves requests until its input ends, and writes inside --root', async () => {
  const root = path.join(dir, 'root');
  fs.mkdirSync(root);
  const child = spawn(process.execPath, [CLI, 'mcp', '--root', 'root'], { cwd: dir });
  let said = '';
  child.stdout.setEncoding('utf8').on('data', (text) => { said += text; });
  const draw = (id, outPath) => ({ jsonrpc: '2.0', id, method: 'tools/call', params: { name: 'gelatin_render_still', arguments: { ir: DOC, width: 32, height: 32, outPath } } });
  for (const message of [{ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }, draw(2, 'a.png'), draw(3, '../b.png')]) {
    child.stdin.write(`${JSON.stringify(message)}\n`);
  }
  child.stdin.end();
  const status = await new Promise((done) => child.on('close', done));
  const answers = said.trim().split('\n').map((line) => JSON.parse(line));
  assert.deepEqual([status, answers.map((a) => a.id)], [0, [1, 2, 3]]);
  assert.equal(answers[0].result.serverInfo.name, 'gelatin-mcp');
  assert.equal(answers[2].result?.isError, true);
  assert.equal(answers[2].result?._meta?.sandboxCode, 'PATH_OUTSIDE_SANDBOX');
  assert.ok(fs.existsSync(path.join(root, 'a.png')) && !fs.existsSync(path.join(dir, 'b.png')));
  assert.match(errorOf(run('mcp', '--root', 'nowhere')), /nowhere/);
});
