import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { LiveScene } from '../src/gpu/live-scene.mjs';
import { renderLocalShadowsOp } from '../src/gpu/renderer-ops.mjs';
import { createScene, geom } from '../src/index.mjs';

install();

test('static light cache hits skip frustum tests and still detect wind, deformations and revisions', () => {
  let tested = 0;
  const item = { n: 1, layerMask: 1, r: { get center() { tested++; return [0, 0, 0]; }, radius: 1 } };
  const compute = [];
  const r = {
    _localShadows: 1, _localShadowCache: [], _localShadowSlices: [{}], _localShadowMasks: [1],
    _world: { scatter: [], lists: { shadow: [item] }, shadowVersion: 1 },
    _shadowStats: { localDraws: 0, localCulled: 0, localCacheHits: 0 },
    _lightMatrices: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    _working: () => compute, _shVisTmp: [], _drawShadow: () => 1, _pipes: { use: () => true },
  };
  const draw = () => renderLocalShadowsOp(r, {}, {});
  assert.equal(draw(), 1);
  tested = 0;
  assert.equal(draw(), 0);
  assert.equal(tested, 0, 'unchanged lamp must not project the caster again');
  item.hasWind = true;
  assert.equal(draw(), 1);
  assert.equal(draw(), 1);
  item.hasWind = false;
  assert.equal(draw(), 1, 'return to the rest pose');
  assert.equal(draw(), 0);
  compute.push({ deformsShadowCasters: true });
  assert.equal(draw(), 1);
  compute.pop();
  assert.equal(draw(), 1);
  assert.equal(draw(), 0);
  r._world.shadowVersion++;
  assert.equal(draw(), 1);
  r._localShadowMasks[0] = 2;
  assert.equal(draw(), 1);
  r._lightMatrices[12] = 1;
  assert.equal(draw(), 1);
});

const cam = { eye: [1, 1, 5], target: [0, 0, 0] };
const reflected = { eye: [1, 1, -5], target: [0, 0, 0] };
const options = { width: 160, height: 90, format: 'rgba16float', opaqueOnly: true, excludeIds: ['pane'] };

async function fixture(fn, animated = false) {
  const scene = createScene({ preset: 'outdoor', shadowBounds: { center: [0, 0, 0], radius: 5 } });
  scene.add('cube', geom.bevelBox(1, 1, 1, .02, 1), { color: '#616161' });
  if (animated) {
    const mesh = geom.bevelBox(1,1,1);
    mesh.joints = new Uint16Array(4*mesh.vertexCount);
    mesh.weights = new Float32Array(4*mesh.vertexCount);
    for(let i=0;i<mesh.vertexCount;i++) mesh.weights[4*i]=1;
    scene.addSkin({ id:'bird', jointCount:1 });
    scene.add('wing',mesh,{color:'#ffffff'},{skinIndex:0,castShadow:false});
  }
  scene.add('pane', geom.bevelBox(1, 1, .1, .02, 1), { color: '#888888' }, { castShadow: false });
  scene.addLight({ type: 'spot', pos: [0, 4, 0], dir: [0, -1, 0], range: 9, outerCone: .9, castShadow: true });
  const r = new WebGpuCinemaRenderer({ msaa: 1, taa: true, shadows: true, shadowRefreshMs: 20 });
  try {
    await r.init(canvas());
    await r.setScene(scene);
    r.render(cam, 0, { force: true });
    await r.whenReady();
    r.invalidateSunShadow();
    r.render(cam, .1, { force: true });
    r.render(cam, .14, { force: true });
    log.calls.length = 0;
    await fn(r);
    assert.deepEqual(log.errors, []);
  } finally { r.dispose(); }
}

const shadowCalls = label => log.calls.filter(c => c.pass.label === label).length;

test('an opaque reflection and its main view draw each fixed shadow once after a caster moves', () => fixture(r => {
  r.updateTransform('cube', { pos: [1, 0, 0] });
  r.renderToTexture(reflected, .14, options);
  assert.equal(shadowCalls('sun-shadow-c0'), 1);
  assert.equal(shadowCalls('local-shadow-0'), 1);
  r.render(cam, .144, { force: true });
  assert.equal(shadowCalls('sun-shadow-c0'), 1);
  assert.equal(shadowCalls('local-shadow-0'), 1);
  r.invalidateSunShadow();
  r.render(cam, .146, { force: true });
  assert.equal(shadowCalls('sun-shadow-c0'), 2);
  assert.equal(shadowCalls('local-shadow-0'), 2);
}));

test('a planar mirror at a level gaze clips its own capture and keeps every shadow map', t => fixture(async r => {
  const level = { eye: [0, 1, 5], target: [0, 1, 0] };
  const mirror = await r.addPlanarMirror('water', { pos: [0, -.6, 0], normal: [0, 1, 0], size: [8, 8], opaqueOnly: true });
  const capture = t.mock.method(r, 'renderToTexture');
  for (const clip of [[], [[1, 0, 0, 4]]]) {
    r.setClipPlanes(clip);
    r.render(level, .16, { force: true });
    await r.whenReady();
    r.render(level, .16, { force: true });
    const held = structuredClone(r._clipPlanes);
    log.calls.length = 0;
    assert.equal(mirror.update(level), true);
    assert.equal(capture.mock.calls.at(-1).arguments[2].clipPlanes?.length, clip.length + 1);
    assert.ok(log.calls.length > 0);
    assert.equal(shadowCalls('sun-shadow-c0') + shadowCalls('local-shadow-0'), 0);
    assert.deepEqual(r._clipPlanes, held);
    assert.equal(r._sunShadowInvalid, false);
    r.render(level, .164, { force: true });
    assert.equal(shadowCalls('sun-shadow-c0') + shadowCalls('local-shadow-0'), 0);
  }
}));

test('shadow bounds move immediately in a reflection, even inside the refresh window', () => fixture(r => {
  r.invalidateSunShadow();
  r.render(cam, .15, { force: true });
  const old = r._lastSunMat0.slice();
  log.calls.length = 0;
  r.setEnvironment({ shadowBounds: { center: [1, 0, 0], radius: 5 } });
  r.renderToTexture(reflected, .15, options);
  assert.equal(shadowCalls('sun-shadow-c0'), 1);
  assert.notDeepEqual(r._lastSunMat0, old);
  r.render(cam, .154, { force: true });
  assert.equal(shadowCalls('sun-shadow-c0'), 1);
  assert.deepEqual(r._sunMatrices[0], r._lastSunMat0);
}));

test('an opaque capture excluding a real caster cannot publish its altered map', () => fixture(r => {
  r.updateTransform('cube', { pos: [1, 0, 0] });
  r.renderToTexture(reflected, .14, { ...options, excludeIds: ['cube'] });
  log.calls.length = 0;
  r.render(cam, .144, { force: true });
  assert.equal(shadowCalls('sun-shadow-c0'), 1);
  assert.equal(shadowCalls('local-shadow-0'), 1);
}));

test('a skinned noncaster preserves shadow sharing between a reflection and the main view',()=>fixture(r=>{
  assert.equal(r._world.skinned.length,1);
  r.updateTransform('cube',{pos:[1,0,0]});
  r.renderToTexture(reflected,.14,options);
  r.render(cam,.144,{force:true});
  assert.equal(shadowCalls('sun-shadow-c0'),1);
  assert.equal(shadowCalls('local-shadow-0'),1);
},true));

async function layers(fn) {
  const scene = createScene({ preset: 'outdoor', shadowBounds: { center: [0,0,0], radius: 5 } });
  const mesh = geom.bevelBox(.5, .5, .5, .02, 1);
  for (const [id, layerMask] of [['outside',1], ['inside',33], ['other',65]]) {
    scene.add(id, mesh, { color: '#646464' }, { layerMask });
  }
  for (const layerMask of [32,64]) {
    scene.addLight({ type: 'spot', pos: [0,4,0], dir: [0,-1,0], range: 9, outerCone: .9, castShadow: true, layerMask });
  }
  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: true });
  let t = 0;
  function frame() {
    log.calls.length = 0;
    r.render(cam, t += .01, { force: true });
    return [shadowCalls('sun-shadow-c0') > 0, shadowCalls('local-shadow-0') > 0, shadowCalls('local-shadow-1') > 0];
  }
  try {
    await r.init(canvas());
    await r.setScene(scene);
    frame();
    await r.whenReady();
    r.invalidateSunShadow();
    assert.deepEqual(frame(), [true,true,true]);
    assert.deepEqual(frame(), [false,false,false]);
    fn(r,frame);
    assert.deepEqual(log.errors, []);
  } finally { r.dispose(); }
}

test('door transforms refresh the sun and only lights whose caster masks overlap', () => layers((r,frame) => {
  r.updateTransform('outside', { rot: [0,.4,0] });
  assert.deepEqual(frame(), [true,false,false]);
  r.updateTransformXYZ('outside', .5, 0, 0);
  assert.deepEqual(frame(), [true,false,false]);
  r.updatePositions(['inside','outside'], [.1,0,0, .6,0,0]);
  assert.deepEqual(frame(), [true,true,false]);
  r.updateTransform('other', { rot: [0,.3,0] });
  r.updateTransform('outside', { pos: [.4,0,0] });
  assert.deepEqual(frame(), [true,false,true]);
  r.updateTransformXYZ('inside', .5, 0, 0);
  r.updateTransformXYZ('other', .5, 0, 0);
  assert.deepEqual(frame(), [true,true,true]);
  r.updateTransform('outside', { rot: [0,.9,0] });
  assert.deepEqual(frame(), [true,false,false]);
}));

test('layer edits and unrelated revisions interrupt transform-only reuse', () => layers((r,frame) => {
  r.setLayerMask('outside', 33);
  assert.deepEqual(frame(), [true,true,true]);
  r.setLayerMask('outside', 1);
  r.updateTransformXYZ('outside', .5, 0, 0);
  assert.deepEqual(frame(), [true,true,true]);
  r.updateTransformXYZ('outside', .6, 0, 0);
  r.setVisible('inside', false);
  r.updateTransformXYZ('outside', .7, 0, 0);
  const before = r._shadowStats.localDraws;
  assert.deepEqual(frame(), [true,false,true]);
  assert.equal(r._shadowStats.localDraws, before + 2, 'empty layer still needs its depth cleared');
  r.setVisible('inside', true);
  r.updateTransformXYZ('outside', .8, 0, 0);
  assert.deepEqual(frame(), [true,true,true]);
  r.updateTransformXYZ('outside', .9, 0, 0);
  assert.deepEqual(frame(), [true,false,false]);
}));

test('composite layer masks include bit 31 and never skip untracked changes', () => {
  const w = new LiveScene({});
  const v = w.shadowVersion;
  w.movedCaster(0x80000003);
  assert.equal(w.unchangedCasterLayers(v, 0x80000000), false);
  assert.equal(w.unchangedCasterLayers(v, 0x00000002), false);
  assert.equal(w.unchangedCasterLayers(v, 0x00000004), true);
  w.shadowVersion++;
  assert.equal(w.unchangedCasterLayers(v, 0x00000004), false);
  w.movedCaster(0x80000000);
  assert.equal(w.unchangedCasterLayers(v, 0x00000004), false);
  assert.equal(w.unchangedCasterLayers(v + 2, 0x00000004), true);
});
