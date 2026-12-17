// Launch P3 (Wave 2 Lane 4) permanent regression tests covering all 20 Low defects:
// #106, #107, #108, #109, #110, #112, #113, #114, #149, #150, #151, #152, #153, #154, #156, #157, #160, #162, #163, #164.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { option, openChrome } from '../scripts/chrome.mjs';
import { formatCompactResult, lintScene } from '../src/agent/index.mjs';
import { handleMcpRequest, MCP_TOOLS } from '../src/agent/mcp.mjs';
import { applyTwoBoneIK, createAnimationClip, createAnimationMixer, createSkeleton } from '../src/anim/index.mjs';
import { findObject, parseColorLinear } from '../src/core/index.mjs';
import { createSpatialAudio } from '../src/fx/index.mjs';
import { createIR, evaluateIR, planPatch } from '../src/ir/index.mjs';
import { closestPoint, createInputManager, createSpatialWorld, verifyWalkability } from '../src/sim/index.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { handleGelatinAttr } from '../src/viewer/viewer-io.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';

const req = (method, params, id = 1) => ({ jsonrpc: '2.0', id, method, params });
const callTool = (name, args = {}, opts) => handleMcpRequest(req('tools/call', { name, arguments: args }), opts);

// ---------------------------------------------------------------------------
// #106 & #114 — scripts/chrome.mjs
// ---------------------------------------------------------------------------
test('#114 option() returns fallback when flag is the last argv entry', () => {
  const saved = process.argv.slice();
  try {
    process.argv = ['node', 'bench.mjs', '--width'];
    assert.equal(option('--width', '1280'), '1280');
    process.argv = ['node', 'bench.mjs', '--width', '640'];
    assert.equal(option('--width', '1280'), '640');
    assert.equal(option('--height', '720'), '720');
  } finally {
    process.argv = saved;
  }
});

test('#106 openChrome handles invalid/non-exe GELATIN_CHROME without crashing process or leaking temp profile', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-p3-chrome-'));
  const fakeExe = path.join(tmpDir, 'not-a-browser.txt');
  fs.writeFileSync(fakeExe, 'not executable');
  t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

  const beforeDirs = new Set(fs.readdirSync(os.tmpdir()).filter((n) => n.startsWith('gelatin-chrome-')));
  const savedChrome = process.env.GELATIN_CHROME;
  const savedPath = process.env.CHROME_PATH;
  const savedBin = process.env.CHROME_BIN;
  try {
    process.env.GELATIN_CHROME = fakeExe;
    delete process.env.CHROME_PATH;
    delete process.env.CHROME_BIN;
    await assert.rejects(() => openChrome({ cpu: true, gpuLock: false }), /Chrome|spawn|EFTYPE|EACCES|ENOEXEC|EINVAL|UNKNOWN|start/i);
  } finally {
    if (savedChrome === undefined) delete process.env.GELATIN_CHROME; else process.env.GELATIN_CHROME = savedChrome;
    if (savedPath === undefined) delete process.env.CHROME_PATH; else process.env.CHROME_PATH = savedPath;
    if (savedBin === undefined) delete process.env.CHROME_BIN; else process.env.CHROME_BIN = savedBin;
  }
  const leaked = fs.readdirSync(os.tmpdir()).filter((n) => n.startsWith('gelatin-chrome-') && !beforeDirs.has(n));
  assert.deepEqual(leaked, [], `temp profile leaked: ${leaked.join(', ')}`);
});

// ---------------------------------------------------------------------------
// #107, #108, #110, #112 — src/agent/mcp.mjs
// ---------------------------------------------------------------------------
test('#107 MCP tools/call returns isError:true tool result (not -32602) for validation/sandbox refusals', async () => {
  const box = { generator: 'bevelBox', params: { width: 1, height: 1, length: 1 }, pos: [0, 0.5, 0], material: { color: '#808080' } };
  const badWidth = await callTool('gelatin_render_still', { ir: { base: { a: box } }, width: 99999 });
  assert.equal(badWidth.error, undefined);
  assert.equal(badWidth.result.isError, true);
  assert.equal(badWidth.result._meta?.sandboxCode, 'INVALID_PARAMS');
  assert.equal(badWidth.result.structuredContent?.sandboxCode, 'INVALID_PARAMS');
  assert.match(badWidth.result.content[0].text, /INVALID_PARAMS/);

  const outside = await callTool('gelatin_render_still', { ir: { base: { a: box } }, outPath: '../escape.png' });
  assert.equal(outside.error, undefined);
  assert.equal(outside.result.isError, true);
  assert.equal(outside.result._meta?.sandboxCode, 'PATH_OUTSIDE_SANDBOX');
  assert.match(outside.result.content[0].text, /PATH_OUTSIDE_SANDBOX/);

  // Protocol-level errors still use JSON-RPC -32601 / -32602.
  const unknown = await callTool('gelatin_does_not_exist', {});
  assert.equal(unknown.error?.code, -32601);
  const badParams = await handleMcpRequest(req('tools/call', null));
  assert.equal(badParams.error?.code, -32602);
  const badArgs = await handleMcpRequest(req('tools/call', { name: 'gelatin_capabilities', arguments: 'bad' }));
  assert.equal(badArgs.error?.code, -32602);
});

test('#108 gelatin_check_walkability honors advertised schema defaults (maxSeconds=20, speed=3.5)', async () => {
  const schema = MCP_TOOLS.find((t) => t.name === 'gelatin_check_walkability').inputSchema.properties;
  assert.equal(schema.maxSeconds.default, 20);
  assert.equal(schema.speed.default, 3.5);

  const floor = {
    id: 'floor',
    mesh: {
      positions: new Float32Array([-50, 0, -50, 450, 0, -50, 450, 0, 50, -50, 0, 50]),
      indices: new Uint16Array([0, 2, 1, 0, 3, 2]),
    },
    material: { color: '#777777' },
  };
  const ans = await callTool('gelatin_check_walkability', {
    scene: { objects: [floor] },
    from: [0, 0, 0],
    to: [400, 0, 0],
  });
  const data = ans.result.structuredContent;
  assert.equal(data.reached, false);
  assert.ok(Math.abs(data.elapsedSeconds - 20) < 0.2, `expected ~20s, got ${data.elapsedSeconds}`);
  // At 3.5 m/s over 20s -> ~70m traveled, ~330m remaining (vs ~310m at 30s * 3m/s).
  assert.ok(data.distanceRemaining > 320 && data.distanceRemaining < 340, `expected ~330m remaining, got ${data.distanceRemaining}`);
});

test('#110 omittedFeatures inspects material arrays on objects and scatter layers', async () => {
  const quad = {
    positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };
  const scene = {
    objects: [
      { id: 'obj', mesh: quad, material: [{ color: '#888888', anisotropy: 0.6 }] },
    ],
    scatterLayers: [
      { id: 'scat', mesh: quad, records: [{ pos: [0, 0, 0], scale: 1 }], material: [{ color: '#888888', dispersion: 0.3 }] },
    ],
  };
  const ans = await callTool('gelatin_render_still', {
    scene,
    camera: { eye: [0, 0, 4], target: [0, 0, 0], fovDeg: 45 },
    width: 64,
    height: 64,
  });
  assert.equal(ans.result.isError, false);
  const omitted = ans.result.structuredContent.omittedFeatures;
  assert.ok(omitted.includes('anisotropy'), `missing anisotropy in ${JSON.stringify(omitted)}`);
  assert.ok(omitted.includes('dispersion'), `missing dispersion in ${JSON.stringify(omitted)}`);
});

test('#112 notifications never receive replies and non-string/non-integer ids return -32600 with id null', async () => {
  const notif = await handleMcpRequest({ jsonrpc: '2.0', method: 'notifications/initialized', params: { a: { constructor: 1 } } });
  assert.equal(notif, null);

  for (const badId of [{ a: 1 }, 1.5, null, true, [1]]) {
    const ans = await handleMcpRequest({ jsonrpc: '2.0', id: badId, method: 'ping' });
    assert.equal(ans.error?.code, -32600, `expected -32600 for id=${JSON.stringify(badId)}`);
    assert.equal(ans.id, null);
  }
  const okStr = await handleMcpRequest({ jsonrpc: '2.0', id: 'req-1', method: 'ping' });
  assert.deepEqual(okStr, { jsonrpc: '2.0', id: 'req-1', result: {} });
});

// ---------------------------------------------------------------------------
// #109 & #113 — src/agent/linter.mjs & src/agent/index.mjs
// ---------------------------------------------------------------------------
test('#109 lintScene reports INVALID_SCENE_SHAPE diagnostics instead of throwing TypeErrors on malformed scenes', () => {
  const r1 = lintScene({ objects: [{ id: 'a', size: 2 }] });
  assert.equal(typeof r1.status, 'string');

  const r2 = lintScene({ objects: [{ id: 'badObj', size: 'huge', bounds: { min: 1 } }] });
  const shapeDiags = r2.diagnostics.filter((d) => d.code === 'INVALID_SCENE_SHAPE' && d.semanticId === 'badObj');
  assert.ok(shapeDiags.length >= 2, `expected INVALID_SCENE_SHAPE for badObj size & bounds, got ${JSON.stringify(r2.diagnostics)}`);

  const r3 = lintScene({ objects: [{ id: 'a' }], scatterLayers: {} });
  assert.ok(r3.diagnostics.some((d) => d.code === 'INVALID_SCENE_SHAPE'));

  const r4 = lintScene({ objects: [{ id: 'a' }], constraints: {} });
  assert.ok(r4.diagnostics.some((d) => d.code === 'INVALID_SCENE_SHAPE'));
});

test('#113 formatCompactResult enforces strict <= maxLines for maxLines 4..7 and larger', () => {
  const makeLint = (n) => ({
    status: 'error',
    summary: { errors: n, warnings: 0, hints: 0, total: n },
    diagnostics: Array.from({ length: n }, (_, i) => ({
      severity: 'error', code: `E${i}`, semanticId: `o${i}`, message: `msg ${i}`, fixHint: `fix ${i}`,
    })),
  });
  for (const count of [1, 2, 10]) {
    const res = makeLint(count);
    for (const maxLines of [4, 5, 6, 7, 8, 12, 20]) {
      const formatted = formatCompactResult(res, { maxLines });
      const lines = formatted.split('\n');
      assert.ok(lines.length <= maxLines, `count=${count}, maxLines=${maxLines}: got ${lines.length} lines`);
      const parsed = JSON.parse(formatted);
      assert.equal(parsed.status, 'error');
    }
  }
});

// ---------------------------------------------------------------------------
// #149, #150, #151 — src/sim/bvh.mjs, input.mjs, walkability.mjs
// ---------------------------------------------------------------------------
test('#149 closestPoint(MeshData) detects in-place vertex edits on any triangle', () => {
  const triCount = 200;
  const positions = new Float32Array(triCount * 9);
  for (let t = 0; t < triCount; t++) {
    const o = t * 9;
    const x = (t % 20) * 0.2;
    const z = Math.floor(t / 20) * 0.2;
    positions[o] = x; positions[o + 1] = 0; positions[o + 2] = z;
    positions[o + 3] = x + 0.1; positions[o + 4] = 0; positions[o + 5] = z;
    positions[o + 6] = x; positions[o + 7] = 0; positions[o + 8] = z + 0.1;
  }
  const mesh = { positions };
  const q = [4.9, 4.9, 4.9];
  const before = closestPoint(mesh, q);
  assert.ok(before.distance > 1.0);

  // Move triangle 1 (indices 9..17 — never hit by a coarse 24-sample stride) onto q in place.
  positions[9] = 4.9; positions[10] = 4.9; positions[11] = 4.9;
  positions[12] = 5.0; positions[13] = 4.9; positions[14] = 4.9;
  positions[15] = 4.9; positions[16] = 4.9; positions[17] = 5.0;

  const after = closestPoint(mesh, q);
  assert.ok(after.distance < 1e-5, `expected ~0 after in-place vertex edit, got ${after.distance}`);
});

test('#150 isPointerLocked works with default window host and SecurityError returns false without retrying', async () => {
  const prevWin = globalThis.window;
  const prevDoc = globalThis.document;
  const listeners = new Map();
  const fakeWin = {
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type) { listeners.delete(type); },
  };
  const fakeDoc = { pointerLockElement: null, exitPointerLock() { this.pointerLockElement = null; } };
  globalThis.window = fakeWin;
  globalThis.document = fakeDoc;
  try {
    const input = createInputManager();
    const canvas = {
      requestPointerLock() {
        fakeDoc.pointerLockElement = canvas;
        return Promise.resolve();
      },
    };
    const ok = await input.requestPointerLock(canvas);
    assert.equal(ok, true);
    assert.equal(input.isPointerLocked, true);

    // Canvas whose lock rejects with SecurityError: must call ONCE and return false (never reject).
    let calls = 0;
    const blockedCanvas = {
      requestPointerLock() {
        calls++;
        const err = new Error('User gesture required');
        err.name = 'SecurityError';
        return Promise.reject(err);
      },
    };
    const res = await input.requestPointerLock(blockedCanvas);
    assert.equal(res, false);
    assert.equal(calls, 1);

    // Legacy browser throwing synchronous TypeError on options: retries once with 0 args.
    let legacyCalls = 0;
    const legacyCanvas = {
      requestPointerLock(opts) {
        legacyCalls++;
        if (opts !== undefined) {
          const e = new TypeError('Unexpected options');
          throw e;
        }
        fakeDoc.pointerLockElement = legacyCanvas;
      },
    };
    assert.equal(await input.requestPointerLock(legacyCanvas), true);
    assert.equal(legacyCalls, 2);
    assert.equal(input.isPointerLocked, true);

    input.dispose();
  } finally {
    if (prevWin === undefined) delete globalThis.window; else globalThis.window = prevWin;
    if (prevDoc === undefined) delete globalThis.document; else globalThis.document = prevDoc;
  }
});

test('#151 verifyWalkability(world) does not leak throwaway controllers into caller world', () => {
  const world = createSpatialWorld();
  world.addBody({ id: 'floor', type: 'static', shape: 'box', pos: [0, -0.5, 0], halfExtents: [20, 0.5, 20] });
  for (let i = 0; i < 5; i++) {
    const res = verifyWalkability(world, { from: [0, 0, 0], to: [3, 0, 0] });
    assert.equal(res.reached, true);
  }
  assert.equal(world.snapshot().controllers.length, 0);
});

// ---------------------------------------------------------------------------
// #152 & #153 — src/fx/index.mjs
// ---------------------------------------------------------------------------
function makeMockAudioContext() {
  const param = (v = 0) => ({
    value: v,
    setValueAtTime(x) { this.value = x; },
    setTargetAtTime(x) { this.value = x; },
    linearRampToValueAtTime(x) { this.value = x; },
    exponentialRampToValueAtTime(x) { this.value = x; },
    cancelScheduledValues() {},
  });
  const makeNode = (kind) => {
    const outs = new Set();
    return {
      kind,
      outs,
      gain: param(1),
      frequency: param(440),
      Q: param(1),
      positionX: param(0), positionY: param(0), positionZ: param(0),
      orientationX: param(1), orientationY: param(0), orientationZ: param(0),
      playbackRate: param(1),
      started: false,
      stopped: false,
      disconnected: false,
      connect(dest) { outs.add(dest); return dest; },
      disconnect(dest) {
        if (dest !== undefined) outs.delete(dest);
        else { outs.clear(); this.disconnected = true; }
      },
      start() { this.started = true; },
      stop() { this.stopped = true; },
    };
  };
  const gains = [];
  const convolvers = [];
  const sources = [];
  const ctx = {
    state: 'running',
    sampleRate: 48000,
    currentTime: 0,
    destination: makeNode('dest'),
    listener: {
      positionX: param(0), positionY: param(0), positionZ: param(0),
      forwardX: param(0), forwardY: param(0), forwardZ: param(-1),
      upX: param(0), upY: param(1), upZ: param(0),
    },
    createGain() { const n = makeNode('gain'); gains.push(n); return n; },
    createPanner() { return makeNode('panner'); },
    createBiquadFilter() { return makeNode('filter'); },
    createConvolver() { const n = makeNode('convolver'); convolvers.push(n); return n; },
    createBuffer(ch, len, sr) {
      const chs = Array.from({ length: ch }, () => new Float32Array(len));
      return { numberOfChannels: ch, length: len, sampleRate: sr, getChannelData: (i) => chs[i] };
    },
    createBufferSource() { const n = makeNode('bufferSource'); sources.push(n); return n; },
    createOscillator() { const n = makeNode('osc'); sources.push(n); return n; },
    resume() { return Promise.resolve(); },
    suspend() { return Promise.resolve(); },
    close() { return Promise.resolve(); },
  };
  return { ctx, gains, convolvers, sources };
}

test('#152 setRoomAcoustics disconnects old ConvolverNode from reverbInputNode without leaking connections', () => {
  const { ctx, gains, convolvers } = makeMockAudioContext();
  const audio = createSpatialAudio({ audioContext: ctx });
  for (let i = 0; i < 6; i++) {
    audio.setRoomAcoustics({ dimensions: [8 + i, 3, 10], rt60: 2.5 });
  }
  assert.equal(convolvers.length, 6);
  // Find the reverbInputNode (the gain node connected to the latest convolver).
  const latestConv = convolvers[5];
  const reverbInput = gains.find((g) => g.outs.has(latestConv));
  assert.ok(reverbInput, 'expected reverbInputNode connected to latest convolver');
  assert.equal(reverbInput.outs.size, 1, `expected 1 outgoing convolver connection, got ${reverbInput.outs.size}`);
  audio.dispose();
});

test('#153 removeEmitter stops and disconnects active looping sources and removes them from activeSources', () => {
  const { ctx, sources } = makeMockAudioContext();
  const audio = createSpatialAudio({ audioContext: ctx });
  const buf = ctx.createBuffer(1, 256, 48000);
  const p = audio.playBuffer('looping', buf, { loop: true });
  assert.equal(p.playing, true);
  assert.equal(sources.length, 1);
  assert.equal(sources[0].started, true);
  assert.equal(sources[0].stopped, false);

  assert.equal(audio.removeEmitter('looping'), true);
  assert.equal(sources[0].stopped, true);
  assert.equal(sources[0].disconnected, true);
  audio.dispose();
});

// ---------------------------------------------------------------------------
// #154, #156, #157 — src/viewer/viewer-io.mjs, software.mjs, webgl2.mjs
// ---------------------------------------------------------------------------
test('#154 <gelatin-viewer src> race: slower earlier fetch does not overwrite newer scene', async () => {
  const prevFetch = globalThis.fetch;
  let resolveA, resolveB;
  const pA = new Promise((r) => { resolveA = r; });
  const pB = new Promise((r) => { resolveB = r; });
  globalThis.fetch = (url) => (String(url).includes('/a.json') ? pA : pB);
  try {
    const applied = [];
    const st = {
      tk: 1,
      v: {
        async setScene(s) { applied.push(s); },
      },
    };
    const el = { dispatchEvent() {} };
    const tA = handleGelatinAttr(el, st, 'src', '/a.json');
    const tB = handleGelatinAttr(el, st, 'src', '/b.json');

    // Scene B finishes first; scene A finishes second (slower).
    resolveB({ ok: true, json: async () => ({ objects: [{ id: 'sceneB' }] }) });
    await tB;
    resolveA({ ok: true, json: async () => ({ objects: [{ id: 'sceneA' }] }) });
    await tA;

    assert.equal(applied.length, 1);
    assert.equal(applied[0].objects[0].id, 'sceneB');
  } finally {
    globalThis.fetch = prevFetch;
  }
});

test('#156 software skinning normalizes joint weights matching WebGPU/WebGL 2', () => {
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const makeScene = (weight) => ({
    objects: [{
      id: 'quad',
      skinIndex: 0,
      mesh: {
        positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
        normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
        indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
        joints: new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        weights: new Float32Array([weight, 0, 0, 0, weight, 0, 0, 0, weight, 0, 0, 0, weight, 0, 0, 0]),
      },
      material: { color: '#cc6633' },
    }],
    skins: [{ jointMatrices: identity }],
  });
  const cam = { eye: [0, 0, 4], target: [0, 0, 0], fovDeg: 45 };
  const full = renderSoftware(makeScene(1.0), cam, { width: 48, height: 48, aov: 'pickId' });
  const half = renderSoftware(makeScene(0.5), cam, { width: 48, height: 48, aov: 'pickId' });
  const count = (ids) => ids.reduce((n, v) => n + (v > 0 ? 1 : 0), 0);
  assert.ok(count(full.pickIds) > 100);
  assert.equal(count(half.pickIds), count(full.pickIds));
});

test('#157 WebGL 2 _extTex validates data length before allocating GL texture and emits warning', () => {
  const warnings = [];
  const prevWarn = console.warn;
  console.warn = (msg) => warnings.push(String(msg));
  try {
    let createdTextures = 0;
    const fakeRenderer = Object.create(WebGl2FallbackRenderer.prototype);
    fakeRenderer.gl = {
      TEXTURE_2D: 1, TEXTURE_CUBE_MAP: 2, TEXTURE_3D: 3, TEXTURE_2D_ARRAY: 4,
      RGBA32F: 5, SRGB8_ALPHA8: 6, RGBA8: 7, FLOAT: 8, UNSIGNED_BYTE: 9,
      TEXTURE0: 10, RGBA: 11,
      createTexture() { createdTextures++; return { id: createdTextures }; },
      activeTexture() {},
      bindTexture() {},
      texImage2D() {},
      texImage3D() {},
      texParameteri() {},
    };
    fakeRenderer._s = { st: { u: -1, t: [], tg: [] }, tex: [new Map(), new Map()], uid: 0 };
    fakeRenderer._mk = (kind, own) => {
      if (kind === 'Texture') createdTextures++;
      const obj = { kind };
      own?.push(obj);
      return obj;
    };
    fakeRenderer._tex = () => { throw new Error('_tex should not be called on short rgba'); };

    const shortU8 = fakeRenderer._extTex({}, 'mask_u8_short', { rgba: new Uint8Array(16), width: 4, height: 4 }, '2d');
    const shortF32 = fakeRenderer._extTex({}, 'mask_f32_short', { rgba: new Float32Array(16), width: 4, height: 4 }, '2d');
    const short3D = fakeRenderer._extTex({}, 'vol_short', { rgba: new Float32Array(16), width: 2, height: 2, depth: 2 }, '3d');
    const shortCube = fakeRenderer._extTex({}, 'cube_short', { rgba: new Float32Array(16), width: 2, height: 2 }, 'cube');

    assert.equal(shortU8, null);
    assert.equal(shortF32, null);
    assert.equal(short3D, null);
    assert.equal(shortCube, null);
    assert.equal(createdTextures, 0, 'must not allocate/leak GL textures when external texture data is short');
    assert.ok(warnings.some((w) => w.includes('mask_u8_short') && w.includes('64')));
    assert.ok(warnings.some((w) => w.includes('mask_f32_short') && w.includes('256')));
    assert.ok(warnings.some((w) => w.includes('vol_short')));
    assert.ok(warnings.some((w) => w.includes('cube_short')));
  } finally {
    console.warn = prevWarn;
  }
});

// ---------------------------------------------------------------------------
// #160, #162, #163, #164 — anim, ir, core
// ---------------------------------------------------------------------------
test('#160 applyTwoBoneIK and applyFABRIK preserve prevJointMatrices on stationary IK target', () => {
  const makeRig = () => {
    const skel = createSkeleton({
      joints: [
        { name: 'hip', parent: -1, pos: [0, 0, 0] },
        { name: 'knee', parent: 0, pos: [0, 1, 0] },
        { name: 'foot', parent: 1, pos: [0, 1, 0] },
      ],
    });
    const clip = createAnimationClip({
      name: 'idle',
      tracks: [{ targetJoint: 'hip', path: 'rotation', times: [0, 1], values: [0, 0, 0, 1, 0, 0, 0, 1] }],
    });
    const mixer = createAnimationMixer(skel);
    mixer.play(clip);
    return { skel, mixer };
  };

  // Two-bone IK
  {
    const { skel, mixer } = makeRig();
    const target = [0.6, 1.2, 0.3];
    const pole = [0, 1, 1];
    mixer.update(1 / 60);
    applyTwoBoneIK(skel, 'hip', 'knee', 'foot', target, pole);
    mixer.update(1 / 60);
    applyTwoBoneIK(skel, 'hip', 'knee', 'foot', target, pole);
    let maxDiff = 0;
    for (let i = 0; i < skel.jointMatrices.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(skel.jointMatrices[i] - skel.prevJointMatrices[i]));
    }
    assert.ok(maxDiff < 1e-6, `Two-bone IK stationary prevJointMatrices drift=${maxDiff}`);
  }

  // FABRIK
  {
    const { skel, mixer } = makeRig();
    const target = [0.5, 1.3, 0.2];
    mixer.update(1 / 60);
    skel.applyFABRIK(['hip', 'knee', 'foot'], target);
    mixer.update(1 / 60);
    skel.applyFABRIK(['hip', 'knee', 'foot'], target);
    let maxDiff = 0;
    for (let i = 0; i < skel.jointMatrices.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(skel.jointMatrices[i] - skel.prevJointMatrices[i]));
    }
    assert.ok(maxDiff < 1e-6, `FABRIK stationary prevJointMatrices drift=${maxDiff}`);
  }
});

test('#162 incremental planPatch conflicts match evaluateIR exactly when constraint subject is missing', () => {
  const box = (pos) => ({ generator: 'bevelBox', params: { width: 1, height: 1, length: 1 }, pos, material: { color: '#808080' } });
  const ir = createIR({
    base: { a: box([0, 0.5, 0]), d: box([4, 0.5, 0]), e: box([8, 0.5, 0]) },
    layout: {
      constraints: [
        { kind: 'align', subject: 'ghost', target: 'd', axes: ['x'] },
        { kind: 'facing', subject: 'e', target: 'd' },
      ],
    },
  });
  const patch = { ops: [{ op: 'set_param', target: 'a', params: { width: 1.5 } }] };
  const plan = planPatch(ir, patch);
  const full = evaluateIR(plan.candidateIR);
  assert.deepEqual(plan.resolvedScene.conflicts, full.conflicts);
  assert.equal(plan.resolvedScene.conflicts.length, 1);
  assert.match(plan.resolvedScene.conflicts[0].message, /ghost/);
});

test('#163 findObject detects in-place array replacements and in-place object id renames', () => {
  const a = { id: 'a' };
  const b = { id: 'b' };
  const c = { id: 'c' };
  const scene = { objects: [a, b, c] };
  assert.equal(findObject(scene, 'b'), b);

  // In-place array replacement at interior index 1 (same length, same first/last).
  const door = { id: 'door' };
  scene.objects[1] = door;
  assert.equal(findObject(scene, 'door'), door);
  assert.equal(findObject(scene, 'b'), null);

  // In-place id rename on objects[0].
  a.id = 'front_wall';
  assert.equal(findObject(scene, 'front_wall'), a);
  assert.equal(findObject(scene, 'a'), null);
});

test('#164 parseColorLinear requires # or 0x prefix for hex color strings', () => {
  const quiet = { warn() {} };
  for (const bad of ['255', '100', 'bad', 'cafe', 'deadbeef']) {
    assert.equal(parseColorLinear(bad, null, quiet), null, `expected "${bad}" to be rejected as hex`);
  }
  assert.ok(Array.isArray(parseColorLinear('#255', null, quiet)));
  assert.ok(Array.isArray(parseColorLinear('#ff8800', null, quiet)));
  assert.ok(Array.isArray(parseColorLinear('0xff8800', null, quiet)));
  assert.ok(Array.isArray(parseColorLinear('rebeccapurple', null, quiet)));
});
