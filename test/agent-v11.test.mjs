// v1.1.0 MCP security, outputSchema compliance, 5-kernel inspection, dynamic package.json version & pre-push hook tests.
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import {
  buildChromeRenderHtml,
  handleMcpRequest,
  MCP_TOOLS,
  serializeInlineScriptJson,
} from '../src/agent/mcp.mjs';
import { createScene } from '../src/core/index.mjs';
import { bevelBox } from '../src/geom/index.mjs';
import {
  createPureJsWasmMaskPreload,
  parsePrePushRefs,
  shouldGatePush,
  ZERO_SHA,
} from '../scripts/pre-push-check.mjs';

const pkgVersion = JSON.parse(
  fs.readFileSync(fileURLToPath(new URL('../package.json', import.meta.url)), 'utf8'),
).version;

function validateAgainstOutputSchema(value, schema, label = 'root') {
  const types = Array.isArray(schema.type) ? schema.type : [schema.type];
  const actualType = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value;
  const typeOk = types.some((t) => (t === 'integer' ? Number.isInteger(value) : t === actualType));
  assert.ok(typeOk, `${label}: expected type ${types.join('|')}, got ${actualType} (${JSON.stringify(value)})`);
  if (schema.enum) assert.ok(schema.enum.includes(value), `${label}: ${JSON.stringify(value)} not in enum`);
  if (actualType === 'array' && schema.items) {
    for (let i = 0; i < value.length; i++) {
      validateAgainstOutputSchema(value[i], schema.items, `${label}[${i}]`);
    }
  }
  if (actualType === 'object' && schema.properties) {
    for (const req of schema.required ?? []) {
      assert.ok(Object.hasOwn(value, req), `${label}: missing required property "${req}"`);
    }
    for (const [k, propSchema] of Object.entries(schema.properties)) {
      if (value[k] !== undefined) validateAgainstOutputSchema(value[k], propSchema, `${label}.${k}`);
    }
  }
}

test('mcp v1.1.0: serializeInlineScriptJson & buildChromeRenderHtml escape </script> XSS and line separators', () => {
  const xss = '</script><script>alert(1)</script><!--\u2028\u2029';
  const escaped = serializeInlineScriptJson({ title: xss });
  assert.ok(!escaped.includes('</script>'), 'raw </script> must never appear in inline JSON');
  assert.ok(!escaped.includes('<'), 'raw < must be escaped as \\u003c');
  assert.ok(!escaped.includes('\u2028') && !escaped.includes('\u2029'), 'U+2028 and U+2029 must be escaped');
  assert.deepEqual(JSON.parse(escaped), { title: xss });

  const scene = createScene({ preset: 'studio' });
  scene.add(xss, bevelBox(1, 1, 1, 0.05), { id: 'm', color: '#aa4433' });
  const html = buildChromeRenderHtml({
    ir: null,
    scene,
    camera: { eye: [0, 2, 4], target: [0, 0, 0] },
    width: 320,
    height: 240,
    aov: 'beauty',
    environment: null,
  });

  // Exactly one opening and one closing <script> tag — the attacker string cannot break out.
  const openTags = html.match(/<script\b/gi) ?? [];
  const closeTags = html.match(/<\/script>/gi) ?? [];
  assert.equal(openTags.length, 1, 'HTML must contain exactly one <script> tag');
  assert.equal(closeTags.length, 1, 'HTML must contain exactly one </script> closing tag');
  assert.ok(!html.includes('<script>alert(1)'), 'XSS payload must stay escaped inside JSON literal');
  assert.ok(html.includes('\\u003c/script>\\u003cscript>alert(1)\\u003c/script>'));
});

test('mcp v1.1.0: gelatin_check_walkability structuredContent conforms to outputSchema (remediations: string[])', async () => {
  const toolDef = MCP_TOOLS.find((t) => t.name === 'gelatin_check_walkability');
  assert.ok(toolDef?.outputSchema);
  assert.deepEqual(toolDef.outputSchema.properties.remediations, { type: 'array', items: { type: 'string' } });

  // Build a scene with a solid wall blocking [0, 0, -4] -> [0, 0, 4] so remediations is populated with strings
  const scene = createScene({ preset: 'studio' });
  scene.add('floor', bevelBox(20, 0.5, 20, 0), { id: 'f', color: '#808080' }, { pos: [0, -0.25, 0], isGround: true });
  scene.add('blocker_wall', bevelBox(12, 3, 0.5, 0), { id: 'w', color: '#aa5544' }, { pos: [0, 1.5, 0] });

  const res = await handleMcpRequest({
    jsonrpc: '2.0',
    id: 101,
    method: 'tools/call',
    params: {
      name: 'gelatin_check_walkability',
      arguments: {
        scene,
        from: [0, 0, -4],
        to: [0, 0, 4],
        maxSeconds: 2,
      },
    },
  });

  assert.equal(res.error, undefined);
  const sc = res.result.structuredContent;
  assert.equal(sc.reached, false);
  assert.ok(Array.isArray(sc.remediations) && sc.remediations.length > 0, 'Expected remediation strings for blocked path');
  assert.ok(sc.remediations.every((r) => typeof r === 'string'), 'Every remediation must be a string');
  validateAgainstOutputSchema(sc, toolDef.outputSchema, 'gelatin_check_walkability');
});

test('mcp v1.1.0: initialize & gelatin_capabilities report dynamic package.json version and all 5 WASM kernels', async () => {
  const initRes = await handleMcpRequest({
    jsonrpc: '2.0',
    id: 1,
    method: 'initialize',
    params: { protocolVersion: '2025-11-25', clientInfo: { name: 'test', version: '1.0.0' }, capabilities: {} },
  });
  assert.equal(initRes.result.serverInfo.version, pkgVersion);

  const capRes = await handleMcpRequest({
    jsonrpc: '2.0',
    id: 2,
    method: 'tools/call',
    params: { name: 'gelatin_capabilities', arguments: {} },
  });
  assert.equal(capRes.error, undefined);
  const cap = capRes.result.structuredContent;
  assert.equal(cap.version, pkgVersion);
  assert.deepEqual(
    Object.keys(cap.wasm.kernels).sort(),
    ['bvh', 'meshlet', 'solid', 'spatial', 'terrain'],
  );
  for (const k of ['terrain', 'solid', 'spatial', 'meshlet', 'bvh']) {
    assert.equal(typeof cap.wasm.kernels[k].available, 'boolean');
    assert.equal(typeof cap.wasm.kernels[k].loaded, 'boolean');
    assert.equal(typeof cap.wasm.kernels[k].bytes, 'number');
  }
});

const REPO_ROOT = fileURLToPath(new URL('..', import.meta.url));
const FAKE_SHA = '1111111111111111111111111111111111111111';
const PREV_SHA = '2222222222222222222222222222222222222222';

function findPosixSh() {
  if (process.platform !== 'win32') return 'sh';
  const candidates = [
    'C:\\Program Files\\Git\\bin\\sh.exe',
    'C:\\Program Files\\Git\\usr\\bin\\sh.exe',
    'sh',
  ];
  for (const c of candidates) {
    if (c === 'sh' || fs.existsSync(c)) {
      const probe = spawnSync(c, ['-c', 'exit 0'], { encoding: 'utf8' });
      if (probe.status === 0) return c;
    }
  }
  return null;
}

test('pre-push hook v1.1.0: gates refs/heads/main and refs/tags/v* while skipping topic branches and deletes', () => {
  // 1. JS parser parity checks
  const mainGate = shouldGatePush(`refs/heads/main ${FAKE_SHA} refs/heads/main ${PREV_SHA}\n`);
  assert.equal(mainGate.gate, true);
  assert.deepEqual(mainGate.protectedRefs, ['refs/heads/main']);

  const tagGate = shouldGatePush(`refs/tags/v1.1.0 ${FAKE_SHA} refs/tags/v1.1.0 ${ZERO_SHA}\n`);
  assert.equal(tagGate.gate, true);
  assert.deepEqual(tagGate.protectedRefs, ['refs/tags/v1.1.0']);

  const topicSkip = shouldGatePush(`refs/heads/feat/my-work ${FAKE_SHA} refs/heads/feat/my-work ${ZERO_SHA}\n`);
  assert.equal(topicSkip.gate, false);
  assert.deepEqual(topicSkip.protectedRefs, []);

  const nonVersionTagSkip = shouldGatePush(`refs/tags/draft-rc ${FAKE_SHA} refs/tags/draft-rc ${ZERO_SHA}\n`);
  assert.equal(nonVersionTagSkip.gate, false);

  const deleteSkip = shouldGatePush(`(delete) ${ZERO_SHA} refs/heads/main ${PREV_SHA}\n`);
  assert.equal(deleteSkip.gate, false);
  assert.equal(parsePrePushRefs(`(delete) ${ZERO_SHA} refs/heads/main ${PREV_SHA}`)[0].isDelete, true);

  // 2. Verify .githooks/pre-push exists with LF line endings and is excluded from npm pack "files"
  const hookPath = path.join(REPO_ROOT, '.githooks', 'pre-push');
  const hookRaw = fs.readFileSync(hookPath, 'utf8');
  assert.ok(hookRaw.startsWith('#!/bin/sh\n'), '.githooks/pre-push must start with POSIX #!/bin/sh and LF');
  assert.ok(!hookRaw.includes('\r\n'), '.githooks/pre-push must use LF line endings for Linux/macOS/Git-sh compatibility');

  const pkg = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'package.json'), 'utf8'));
  assert.equal(pkg.scripts['setup:hooks'], 'git config core.hooksPath .githooks');
  assert.ok(!pkg.files.some((f) => f.includes('.githooks')), '.githooks must not be listed in package.json files');

  // 3. Execute the actual .githooks/pre-push script via POSIX sh in dry-run mode
  const sh = findPosixSh();
  assert.ok(sh, 'POSIX sh must be available to execute .githooks/pre-push');

  const runHook = (stdin) => spawnSync(sh, [hookPath, 'origin', 'https://example.invalid/repo.git'], {
    cwd: REPO_ROOT,
    input: stdin,
    encoding: 'utf8',
    env: { ...process.env, GELATIN_PRE_PUSH_DRY_RUN: '1' },
  });

  const rMain = runHook(`refs/heads/main ${FAKE_SHA} refs/heads/main ${PREV_SHA}`);
  assert.equal(rMain.status, 0, rMain.stderr);
  assert.equal(rMain.stdout.trim(), 'GATE:refs/heads/main');

  const rTag = runHook(`refs/tags/v1.1.0 ${FAKE_SHA} refs/tags/v1.1.0 ${ZERO_SHA}\n`);
  assert.equal(rTag.status, 0, rTag.stderr);
  assert.equal(rTag.stdout.trim(), 'GATE:refs/tags/v1.1.0');

  const rCombo = runHook(
    `refs/heads/feat/abc ${FAKE_SHA} refs/heads/feat/abc ${ZERO_SHA}\n` +
    `refs/heads/main ${FAKE_SHA} refs/heads/main ${PREV_SHA}\n` +
    `refs/tags/v1.1.0 ${FAKE_SHA} refs/tags/v1.1.0 ${ZERO_SHA}\n`,
  );
  assert.equal(rCombo.status, 0, rCombo.stderr);
  assert.equal(rCombo.stdout.trim(), 'GATE:refs/heads/main, refs/tags/v1.1.0');

  const rTopic = runHook(`refs/heads/feat/fast-branch ${FAKE_SHA} refs/heads/feat/fast-branch ${ZERO_SHA}\n`);
  assert.equal(rTopic.status, 0, rTopic.stderr);
  assert.equal(rTopic.stdout.trim(), '');

  const rDelete = runHook(`(delete) ${ZERO_SHA} refs/heads/main ${PREV_SHA}\n`);
  assert.equal(rDelete.status, 0, rDelete.stderr);
  assert.equal(rDelete.stdout.trim(), '');
});

test('pre-push hook v1.1.0: pure-JS WASM mask preload hides dist/kernels/*.wasm without mutating disk', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-mask-test-'));
  try {
    const preloadPath = createPureJsWasmMaskPreload(tmpDir);
    const importFlag = `--import=${pathToFileURL(preloadPath).href}`;
    const probeScript = path.join(tmpDir, 'probe.mjs');
    fs.writeFileSync(probeScript, `import assert from 'node:assert/strict';
import fs, { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const root = ${JSON.stringify(REPO_ROOT)};
const wasmPath = path.join(root, 'dist', 'kernels', 'terrain.wasm');
assert.equal(fs.existsSync(wasmPath), false);
assert.equal(existsSync(wasmPath), false);
assert.equal(fs.existsSync(pathToFileURL(wasmPath)), false);
assert.throws(() => fs.statSync(wasmPath), { code: 'ENOENT' });
await assert.rejects(() => readFile(wasmPath), { code: 'ENOENT' });
assert.equal(fs.existsSync(path.join(root, 'package.json')), true);
console.log('MASK_OK');
`, 'utf8');
    const out = execFileSync(process.execPath, [probeScript], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
      env: { ...process.env, NODE_OPTIONS: importFlag },
    });
    assert.match(out, /MASK_OK/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
