import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { installGpuVramLedger } from '../src/gpu/vram-ledger.mjs';
import { buildCapabilitiesOp } from '../src/gpu/renderer-ops.mjs';
import { Phase3Extension } from '../src/gpu/phase3-ext.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

test('vramLedger.trackExternal and untrackExternal account for native BLAS/TLAS and upscaler bytes cleanly', () => {
  const mockDevice = {
    createBuffer(desc) { return { size: desc.size, destroy() {} }; },
    createTexture(desc) { return { desc, destroy() {} }; },
  };
  const ledger = installGpuVramLedger(mockDevice);
  assert.ok(ledger);

  const b = mockDevice.createBuffer({ size: 1024, label: 'scene:verts' });
  ledger.trackExternal('blas:0', 'rt:blas', 4096, 'buffer');
  ledger.trackExternal('upscaler:hist', 'upscaler:metalfx', 8192, 'texture');

  let snap = ledger.snapshot();
  assert.equal(snap.buffersBytes, 5120);
  assert.equal(snap.texturesBytes, 8192);
  assert.equal(snap.liveBytes, 13312);
  assert.equal(snap.peakBytes, 13312);
  assert.equal(snap.liveBuffers, 2);
  assert.equal(snap.liveTextures, 1);
  assert.ok(snap.byLabel.some((e) => e.label === 'rt:blas' && e.bytes === 4096));
  assert.ok(snap.byLabel.some((e) => e.label === 'upscaler:metalfx' && e.bytes === 8192));

  // In-place resize update does not double count
  ledger.trackExternal('blas:0', 'rt:blas', 2048, 'buffer');
  snap = ledger.snapshot();
  assert.equal(snap.buffersBytes, 3072);
  assert.equal(snap.liveBuffers, 2);
  assert.equal(snap.peakBytes, 13312);

  assert.equal(ledger.untrackExternal('blas:0'), true);
  assert.equal(ledger.untrackExternal('blas:0'), false);
  assert.equal(ledger.untrackExternal('upscaler:hist'), true);
  b.destroy();

  snap = ledger.snapshot();
  assert.equal(snap.liveBytes, 0);
  assert.equal(snap.liveBuffers, 0);
  assert.equal(snap.liveTextures, 0);
  ledger.uninstall();
});

test('buildCapabilitiesOp exposes additive native host capabilities safely in browser and native modes', () => {
  const fakeRenderer = {
    _settings: { shadowSize: 2048, msaa: 4, ssao: true, ssgi: false },
    _enabledFeatures: new Set(),
    _isMobileTbdr: false,
    _isTbdr: false,
    opts: { forceBaseline: false },
    adapter: { info: null },
    _hdrCanvas: false,
    _preSkinActive: false,
    _preSkin: null,
    _tsProf: null,
    _phase3: { state: { taau: null } },
  };

  const prev = globalThis.gelatinNative;
  try {
    delete globalThis.gelatinNative;
    const webCaps = buildCapabilitiesOp(fakeRenderer, ['beauty'], 256);
    assert.equal(webCaps.nativeHost, false);
    assert.equal(webCaps.rayQuery, false);
    assert.equal(webCaps.rayQueryBackend, null);
    assert.deepEqual(webCaps.nativeUpscalers, []);
    assert.equal(webCaps.activeUpscaler, null);
    assert.equal(webCaps.nativeHud, false);

    globalThis.gelatinNative = {
      rayQuery: { supported: true, backend: 'vulkan' },
      upscaler: { available: ['metalfx'], active: 'metalfx' },
      hud: { send() {} },
    };
    const nativeCaps = buildCapabilitiesOp(fakeRenderer, ['beauty'], 256);
    assert.equal(nativeCaps.nativeHost, true);
    assert.equal(nativeCaps.rayQuery, true);
    assert.equal(nativeCaps.rayQueryBackend, 'vulkan');
    assert.deepEqual(nativeCaps.nativeUpscalers, ['metalfx']);
    assert.equal(nativeCaps.activeUpscaler, 'metalfx');
    assert.equal(nativeCaps.nativeHud, true);
  } finally {
    if (prev === undefined) delete globalThis.gelatinNative;
    else globalThis.gelatinNative = prev;
  }
});

test('Phase3Extension forwards rt.rxv reactiveView into taau.execute', () => {
  let received = null;
  const rxView = { tag: 'rxv' };
  const fakeRenderer = {
    _frame: 3,
    _taaReset: false,
    _stencilActive: false,
    _fF: new Float32Array(64),
    _settings: { environment: {} },
    _rt: { h: {}, hv: { tag: 'hv' }, rxv: rxView, od: null, odv: null, d: null },
    device: {},
  };
  const ext = new Phase3Extension({ getDevice: () => fakeRenderer.device });
  ext.state.taau = {
    disposed: false,
    displayWidth: 640,
    displayHeight: 360,
    resize() {},
    getPrevDepthView() { return null; },
    execute(_enc, args) { received = args; return null; },
  };
  const fakeEnc = { copyTextureToTexture() {} };
  ext.encodePostProcess(fakeEnc, fakeRenderer, {
    ctx: { time: 0, frameIndex: 3 }, eye: [0, 0, 0],
    width: 640, height: 360, drsW: 640, drsH: 360,
    depthView: { tag: 'dv' }, depthTex: null, motionView: { tag: 'mv' },
  });
  assert.ok(received, 'expected taau.execute to be called');
  assert.strictEqual(received.reactiveView, rxView);
});

test('ships zero-drift .agents/skills/gelatin/SKILL.md registered in package.json', () => {
  const skillPath = path.join(ROOT, '.agents', 'skills', 'gelatin', 'SKILL.md');
  assert.equal(fs.existsSync(skillPath), true);
  const skill = fs.readFileSync(skillPath, 'utf8');
  assert.match(skill, /^---\r?\nname:\s*gelatin\r?\n/);
  assert.ok(skill.includes('llms.txt'));
  assert.ok(skill.includes('llms-cookbook.txt'));
  const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
  assert.ok(pkg.files.includes('.agents/skills/gelatin/SKILL.md'));
});
