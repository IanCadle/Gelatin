// Regression tests for the review of src/core, src/react and src/viewer.
import test from 'node:test';
import assert from 'node:assert/strict';

import { bakeOctahedralImpostor } from '../src/bake/index.mjs';
import { packCompactScatter, packCompactScatterFlat, parseColorLinear, srgbToLinear, unpackCompactScatter, warnOnce } from '../src/core/index.mjs';
import { CascadedDdgiSystem } from '../src/gpu/ddgi-cascade.mjs';
import { createScene, geom, mountViewer } from '../src/index.mjs';
import { createGelatinReact } from '../src/react/index.mjs';
import { createMsdfText, layoutTextGlyphs } from '../src/viewer/msdf-text.mjs';
import { makeDevice } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage, stage } from './helpers/page.mjs';

openPage();

const settle = () => new Promise((done) => setTimeout(done, 5));
const near = (got, want, eps = 1e-6) => got.length === want.length && got.every((v, i) => Math.abs(v - want[i]) <= eps);

/** Runs `fn` and returns the console warnings it gave. */
function warningsOf(fn) {
  const warn = console.warn, said = [];
  console.warn = (...args) => said.push(args.join(' '));
  try { fn(); } finally { console.warn = warn; }
  return said;
}

// --- D38: useGelatinViewer state.error ---

/** One component in a tiny React: `update(props)` renders it again, `state()` is what the hook returns now. */
function mountHook(props) {
  const cells = [], effects = [];
  let at = 0, pending = [];
  const react = {
    useState(init) {
      const i = at++;
      if (!(i in cells)) cells[i] = init();
      return [cells[i], (next) => { cells[i] = typeof next === 'function' ? next(cells[i]) : next; }];
    },
    useRef(init) { const i = at++; return (cells[i] ??= { current: init }); },
    useEffect(fn, deps) {
      const i = at++, last = effects[i];
      if (!last || deps.some((d, k) => !Object.is(d, last.deps[k]))) pending.push(() => { last?.cleanup?.(); effects[i] = { deps, cleanup: fn() }; });
    },
    createElement: () => null,
  };
  const { useGelatinViewer } = createGelatinReact(react), container = { current: {} };
  const render = () => { at = 0; return useGelatinViewer(container, props.scene, props); };
  const update = (patch) => { props = { ...props, ...patch }; render(); const run = pending; pending = []; for (const effect of run) effect(); };
  update({});
  return { update, state: () => render(), unmount: () => effects.forEach((e) => e?.cleanup?.()) };
}

/** A viewer whose setScene and setShadows settle when the test says so: `calls.at(-1).fail('text')` or `.pass()`. */
function gatedViewer() {
  const calls = [], gate = (what) => (value) => new Promise((resolve, reject) => { calls.push({ what, value, pass: () => resolve(value), fail: (text) => reject(new Error(text)) }); });
  return { calls, mount: async () => ({ backend: 'software', setScene: gate('scene'), setShadows: gate('shadows'), setEnvironment() {}, setAOVMode() {}, dispose() {} }) };
}

test('D38: a scene or shadow update that succeeds clears the error of the one that failed before it', async () => {
  const { calls, mount } = gatedViewer(), errors = [];
  const hook = mountHook({ mount, scene: 'first', shadows: true, onError: (e) => errors.push(e.message) });
  await settle();
  assert.equal(hook.state().ready, true);

  hook.update({ scene: 'bad' });
  calls.at(-1).fail('bad scene');
  await settle();
  assert.equal(hook.state().error?.message, 'bad scene');

  hook.update({ scene: 'good' });
  await settle();
  assert.equal(hook.state().error?.message, 'bad scene', 'the error stays while the next scene is still loading');
  calls.at(-1).pass();
  await settle();
  assert.equal(hook.state().error, null, 'a scene that loads must clear the error of the scene before it');
  assert.equal(hook.state().ready, true);

  hook.update({ shadows: 'vsm' });
  calls.at(-1).fail('no vsm');
  await settle();
  assert.equal(hook.state().error?.message, 'no vsm');
  hook.update({ shadows: false });
  calls.at(-1).pass();
  await settle();
  assert.equal(hook.state().error, null, 'shadows that work must clear the error of the shadows before them');
  assert.deepEqual(errors, ['bad scene', 'no vsm'], 'onError is called once for each failure');
  hook.unmount();
});

test('D38: scene and shadow errors are kept apart, and a promise that settles late changes nothing', async () => {
  const { calls, mount } = gatedViewer(), errors = [];
  const hook = mountHook({ mount, scene: 'first', shadows: true, onError: (e) => errors.push(e.message) });
  await settle();

  // Shadows that work do not hide a scene that failed, and the scene error comes back when the shadow error goes.
  hook.update({ scene: 'bad' });
  calls.at(-1).fail('bad scene');
  await settle();
  hook.update({ shadows: 'vsm' });
  calls.at(-1).fail('no vsm');
  await settle();
  assert.equal(hook.state().error?.message, 'no vsm', 'the latest failure is the one shown');
  hook.update({ shadows: false });
  calls.at(-1).pass();
  await settle();
  assert.equal(hook.state().error?.message, 'bad scene', 'shadows that work must not clear the scene error');

  // An older load that succeeds late does not clear the error of a newer one.
  hook.update({ scene: 'slow' });
  const slow = calls.at(-1);
  hook.update({ scene: 'worse' });
  calls.at(-1).fail('worse scene');
  await settle();
  slow.pass();
  await settle();
  assert.equal(hook.state().error?.message, 'worse scene', 'a late success must not clear a newer error');

  // Older failures that arrive late do not replace the newer result, for the scene and for the shadows.
  hook.update({ scene: 'slow again', shadows: true });
  const late = calls.slice(-2);
  hook.update({ scene: 'good', shadows: false });
  calls.at(-1).pass(); calls.at(-2).pass();
  await settle();
  assert.equal(hook.state().error, null);
  for (const call of late) call.fail(`late ${call.what}`);
  await settle();
  assert.equal(hook.state().error, null, 'a late failure must not replace a newer success');
  assert.deepEqual(errors, ['bad scene', 'no vsm', 'worse scene']);

  // Nothing is reported once the viewer is gone.
  hook.update({ shadows: 'vsm' });
  hook.unmount();
  calls.at(-1).fail('after unmount');
  await settle();
  assert.equal(errors.length, 3);
});

test('D38: a scene that changed while the viewer was mounting is tracked like any later one', async () => {
  const { calls, mount } = gatedViewer(), errors = [];
  let open;
  const hook = mountHook({ mount: () => new Promise((done) => { open = () => done(mount()); }), scene: 'first', onError: (e) => errors.push(e.message) });
  await settle();
  hook.update({ scene: 'queued' });
  open();
  await settle();
  const queued = calls.at(-1);
  assert.equal(queued.value, 'queued');
  hook.update({ scene: 'good' });
  calls.at(-1).pass();
  await settle();
  queued.fail('queued scene');
  await settle();
  assert.equal(hook.state().error, null, 'the queued scene was replaced, so its failure says nothing about the scene on screen');
  assert.deepEqual(errors, []);
  hook.unmount();
});

// --- D39: hue units ---

test('D39: every CSS angle unit gives the hue it stands for, with either sign', () => {
  const same = (text, degrees) => {
    for (const [a, b] of [[`hsl(${text} 100% 50%)`, `hsl(${degrees}deg 100% 50%)`], [`oklch(0.7 0.1 ${text})`, `oklch(0.7 0.1 ${degrees}deg)`]]) {
      const got = parseColorLinear(a), want = parseColorLinear(b);
      assert.ok(near(got, want), `${a} gives ${got}, expected ${want}`);
    }
  };
  same('100grad', 90);
  same('-100grad', -90);
  same('+400grad', 0);
  same('1.5e2grad', 135);
  same('100GRAD', 90);
  same('90', 90);
  same('1.5707963267948966rad', 90);
  same('-1.5707963267948966rad', 270);
  same('0.25turn', 90);
  same('-.25turn', 270);
  same('none', 0);
  assert.ok(near(parseColorLinear('hsl(100grad 100% 50%)'), parseColorLinear('#80ff00'), 0.005));
});

// --- D40: scatter tints ---

const word7 = (tint) => new Uint32Array(packCompactScatter([{ pos: [0, 0, 0], tint, seed: 7, bend: 0.5 }]))[7];

test('D40: a tint reads every colour string the engine knows, as sRGB', () => {
  // The hex forms that always worked keep their bits.
  for (const [tint, bits] of [['#ff8000', 0xfe008007], ['ff8000', 0xfe008007], ['0xFF8000', 0xfe008007], ['#f80', 0xfe208007], ['f80', 0xfe208007], ['#000000', 0x80008007], ['#FFFFFF', 0xffff8007], ['#123456', 0x88ca8007], [0x3366ff, 0x999f8007]]) {
    assert.equal(word7(tint).toString(16), bits.toString(16), `${tint}`);
  }
  for (const [tint, hex] of [
    ['white', '#ffffff'], ['black', '#000000'], ['Tomato', '#ff6347'], ['darkslategray', '#2f4f4f'], ['rebeccapurple', '#663399'],
    ['rgb(255 0 0)', '#ff0000'], ['rgb(10, 128, 200)', '#0a80c8'], ['hsl(120 100% 50%)', '#00ff00'], ['color(srgb 1 0 1)', '#ff00ff'],
    ['#ff8000ff', '#ff8000'], ['#ff800080', '#ff8000'], ['#f80f', '#ff8800'], [' #ff8000 ', '#ff8000'],
  ]) assert.equal(word7(tint).toString(16), word7(hex).toString(16), `${tint} must pack like ${hex}`);
  for (let v = 0; v < 256; v++) {
    const hex = v.toString(16).padStart(2, '0'), want = word7(`#${hex}${hex}${hex}`);
    assert.equal(word7(`rgb(${v} ${v} ${v})`), want, `byte ${v} must not move on its way through linear light`);
    if (v % 17 === 0) assert.equal(word7(`#${hex[0].repeat(3)}`), want);
  }
});

test('D40: a tint that is not a colour warns once and leaves its records untinted, never black', () => {
  const records = Array.from({ length: 50 }, (_, i) => ({ pos: [i, 0, 0], tint: i % 2 ? '#zz8000' : 'whte', bend: 0.25, seed: 9 }));
  let out;
  const said = warningsOf(() => { out = unpackCompactScatter(packCompactScatter(records)); });
  assert.deepEqual(out.map((r) => r.tint), records.map(() => undefined));
  assert.ok(out.every((r) => r.seed === 9 && Math.abs(r.bend - 0.25) < 1e-4), 'an untinted record keeps its full bend and seed');
  assert.equal(said.length, 1, said.join('\n'));
  assert.match(said.join('\n'), /packCompactScatter: tint: "whte" is not a colour\. Did you mean "white"\?/);
  assert.equal(warningsOf(() => packCompactScatter(records)).length, 0, 'the same warning is not given twice');

  const numbers = warningsOf(() => { out = unpackCompactScatter(packCompactScatter([{ pos: [0, 0, 0], tint: NaN }])); });
  assert.equal(out[0].tint, undefined, 'NaN is not black');
  assert.match(numbers.join('\n'), /NaN is not a colour/);
});

test('D40: many different tints that are not colours give one warning, which names the first', () => {
  // 'rrggbbaa' without its '#', as a file with one colour for each plant may have it.
  const records = Array.from({ length: 3000 }, (_, i) => ({ pos: [i, 0, 0], tint: `${(i * 5003).toString(16).padStart(6, '0')}ff` }));
  let out;
  const said = warningsOf(() => { out = unpackCompactScatter(packCompactScatter(records)); });
  assert.ok(out.every((r) => r.tint === undefined));
  assert.equal(said.length, 1, `${said.length} warnings`);
  assert.match(said[0], /packCompactScatter: tint: "000000ff" is not a colour/);
  const after = warningsOf(() => { for (let i = 0; i < 5; i++) { warnOnce('D40: one more thing to say'); packCompactScatter(records); } });
  assert.equal(after.length, 1, 'the warnings that were already given are still remembered');
});

test('D40: white space around a hex tint without a # does not matter', () => {
  for (const [tint, hex] of [['ff8000\r', '#ff8000'], ['ff8000 ', '#ff8000'], [' ff8000', '#ff8000'], ['\tFF8000\n', '#ff8000'], [' f80 ', '#ff8800'], ['f80\r', '#ff8800'], [' 0xff8000 ', '#ff8000'], ['#ff8000\r', '#ff8000']]) {
    assert.equal(word7(tint).toString(16), word7(hex).toString(16), `${JSON.stringify(tint)} must pack like ${hex}`);
  }
});

test('Extra: packCompactScatterFlat warns about a tints array that is too short, and its last records are untinted, not black', () => {
  const positions = new Float32Array(9);
  let out;
  const pack = (tints) => warningsOf(() => { out = unpackCompactScatter(packCompactScatterFlat({ positions, tints, seeds: [300, 300, 300] })); });
  assert.deepEqual(pack([1, 0, 0, 0, 0, 1, 0, 1, 0]), []);
  assert.deepEqual(out.map((r) => r.tint), [[1, 0, 0], [0, 0, 1], [0, 1, 0]]);
  const said = pack(new Uint8Array([255, 0, 0, 255])); // the second colour is not whole
  assert.deepEqual(out.map((r) => r.tint), [[1, 0, 0], undefined, undefined]);
  assert.equal(out[1].seed, 300, 'an untinted record keeps its full seed');
  assert.equal(said.length, 1);
  assert.match(said[0], /packCompactScatterFlat: tints needs three numbers for each record/);
});

// --- Colours of the impostor baker and of the lamps in the light cascades ---

/** One kind of colour, written in every way the engine reads: all of them must give what the first one gives. */
const SAME_COLORS = [
  ['#ff0000', 'red', 'rgb(255 0 0)', '#ff0000ff', '#f00', '#f00f', '0xff0000', 0xff0000, 'hsl(0 100% 50%)'],
  ['#ff6347', 'tomato', 'Tomato', 'rgb(255, 99, 71)', 0xff6347, ' #FF6347 '],
  ['#ffffff', 'white', '#fff', 0xffffff],
  ['#000000', 'black', '#000', 0],
];

test('Extra: the impostor baker reads every colour the engine knows', async () => {
  const mesh = geom.bevelBox(1, 1, 1, 0.05, 1);
  const bake = async (color) => {
    const { albedoAlphaData: d } = await bakeOctahedralImpostor(null, { objects: [{ id: 'a', mesh, material: { color } }] }, { grid: 2, tileSize: 8 });
    for (let i = 0; i < d.length; i += 4) if (d[i + 3] === 255) return [d[i], d[i + 1], d[i + 2]];
  };
  assert.deepEqual(await bake('#ff6347'), [255, 99, 71], 'a colour code keeps its sRGB bytes');
  assert.deepEqual(await bake([0.2, 0.4, 0.6]), [51, 102, 153], 'an array is stored as it is');
  assert.deepEqual(await bake({ r: 0.2, g: 0.4, b: 0.6 }), [51, 102, 153]);
  assert.deepEqual(await bake(0.4), [102, 102, 102]);
  assert.deepEqual(await bake(undefined), [191, 191, 191], 'the default');
  for (const hex of ['ff6347', 'ff6347ff', ' FF6347\r']) assert.deepEqual(await bake(hex), [255, 99, 71], `${JSON.stringify(hex)}: hex without its # always worked here`);
  for (const [first, ...others] of SAME_COLORS) for (const color of others) assert.deepEqual(await bake(color), await bake(first), `${color} must bake like ${first}`);
  const warn = console.warn, said = [];
  console.warn = (...args) => said.push(args.join(' '));
  try { assert.deepEqual(await bake('tomatoe'), [191, 191, 191]); } finally { console.warn = warn; }
  assert.match(said.join('\n'), /bakeOctahedralImpostor: material color: "tomatoe" is not a colour\. Did you mean "tomato"\?/);
});

test('Extra: CascadedDdgiSystem reads every lamp colour the engine knows', () => {
  const ddgi = new CascadedDdgiSystem(null);
  const lamp = (color) => [...new Float32Array(ddgi.packLightUniforms([{ type: 'point', pos: [0, 1, 0], color, intensity: 5 }]), 16, 16).slice(4, 7)];
  const f32 = (...c) => [...Float32Array.from(c)];
  assert.deepEqual(lamp('#ff6347'), f32(srgbToLinear(1), srgbToLinear(99 / 255), srgbToLinear(71 / 255)), 'a colour code becomes linear light');
  assert.deepEqual(lamp([2, 0.5, -1]), f32(2, 0.5, 0), 'an array is linear light already');
  assert.deepEqual(lamp(undefined), f32(1, 0.85, 0.55), 'the default');
  for (const [first, ...others] of SAME_COLORS) for (const color of others) assert.deepEqual(lamp(color), lamp(first), `${color} must light like ${first}`);
  let out;
  const said = warningsOf(() => { out = lamp('bluu'); });
  assert.deepEqual(out, f32(1, 0.85, 0.55));
  assert.match(said.join('\n'), /packLightUniforms: lamp color: "bluu" is not a colour\. Did you mean "blue"\?/);
});

// --- D4, D5: world-space text ---

const label = { pos: [0, 0, 0.2], fontSize: 1, color: '#ffffff' };
const camera = { eye: [0, 0, 3], target: [0, 0, 0], fovDeg: 45 };
const backdrop = () => {
  const scene = createScene('studio');
  scene.add('backdrop', geom.bevelBox(10, 10, 0.2, 0.02, 1), { id: 'bg', color: '#22aa44', unlit: true }, { pos: [0, 0, -1] });
  return scene;
};

test('D4: a label added with visible: false is not drawn by the software renderer until it is shown', async () => {
  const viewer = await mountViewer(stage(), backdrop(), { preferredBackend: 'software', strictBackend: true, continuous: false, autoFrame: false, camera });
  const frame = async () => { await viewer.advance(0); return new Uint8ClampedArray(viewer.renderer.frame.rgba); };
  const changed = (a, b) => a.reduce((n, v, i) => n + (Math.abs(v - b[i]) > 2 ? 1 : 0), 0);
  try {
    const empty = await frame();
    const text = await viewer.addText('title', 'I', { ...label, visible: false });
    assert.equal(changed(await frame(), empty), 0, 'a hidden label must not be drawn');
    text.setText('II');
    text.setStyle({ fontSize: 1.2, color: '#ffeeee' });
    assert.equal(changed(await frame(), empty), 0, 'new text or style must not show a hidden label');
    text.setVisible(true);
    assert.ok(changed(await frame(), empty) > 20, 'setVisible(true) shows it');
    text.setStyle({ visible: false });
    assert.equal(changed(await frame(), empty), 0, 'setStyle({ visible: false }) hides it');
    text.setStyle({ visible: true, color: '#ffffff' });
    assert.ok(changed(await frame(), empty) > 20, 'setStyle({ visible: true }) shows it');
  } finally { viewer.dispose(); }
});

test('D4: a label added with visible: false is hidden in the WebGL 2 scene until it is shown', async () => {
  const viewer = await mountViewer(webgl2Canvas(), backdrop(), { preferredBackend: 'webgl2', strictBackend: true, continuous: false, autoFrame: false, camera });
  const shown = (id) => viewer.inspect().objects.find((o) => o.id === id).visible;
  try {
    const hidden = await viewer.addText('hidden', 'I', { ...label, visible: false });
    await viewer.addText('plain', 'I', label);
    assert.equal(shown('hidden'), false);
    assert.equal(shown('plain'), true);
    hidden.setText('II');
    assert.equal(shown('hidden'), false);
    hidden.setVisible(true);
    assert.equal(shown('hidden'), true);
    hidden.setStyle({ visible: false });
    assert.equal(shown('hidden'), false);
  } finally { viewer.dispose(); }
});

/** A WebGPU viewer as far as the labels use one. `uniforms()` is the last block of settings written for the label. */
function gpuTextViewer() {
  const device = makeDevice(), passes = new Map(), writes = [];
  const write = device.queue.writeBuffer.bind(device.queue);
  device.queue.writeBuffer = (buffer, offset, data, ...rest) => { if (data.length === 44) writes.push(Float32Array.from(data)); return write(buffer, offset, data, ...rest); };
  const viewer = {
    backend: 'webgpu', frames: 0,
    renderer: { device, opts: { onNeedsFrame: () => { viewer.frames++; } } },
    addRenderPass: (d) => passes.set(d.id, d), addPickPass: (d) => passes.set(d.id, d),
    removeCustomPass: (_kind, id) => passes.delete(id), removePickPass: (id) => passes.delete(id),
  };
  const draws = () => {
    let n = 0;
    const pass = { setBindGroup() {}, draw() { n++; } }, layout = device.createBindGroupLayout({ entries: [] });
    for (const p of passes.values()) p.draw(pass, { device: { ...device, createBindGroup: () => ({}) }, pipeline: { getBindGroupLayout: () => layout } });
    return n;
  };
  return { viewer, draws, uniforms: () => writes.at(-1) };
}

test('D4: visibility works the same on WebGPU, and a change of it asks for a new frame', () => {
  const { viewer, draws } = gpuTextViewer();
  const text = createMsdfText(viewer, 'title', 'I', { ...label, visible: false });
  assert.equal(draws(), 0);
  const changes = (edit, count) => { const before = viewer.frames; edit(); assert.equal(draws(), count, `${edit}`); assert.ok(viewer.frames > before, `${edit} must ask for a frame`); };
  changes(() => text.setVisible(true), 2);
  changes(() => text.setStyle({ visible: false }), 0);
  changes(() => text.setStyle({ visible: true }), 2);
  changes(() => text.setVisible(false), 0);
  text.dispose();
});

test('D5: a shadowOpacity of 0 is kept, and a missing opacity means the default', () => {
  const { viewer, uniforms } = gpuTextViewer();
  const shadow = () => +uniforms()[27].toFixed(4), opacity = () => +uniforms()[38].toFixed(4);
  const text = createMsdfText(viewer, 'title', 'I', { ...label, shadowOffset: [2, 2], shadowOpacity: 0, opacity: 0 });
  assert.equal(shadow(), 0, 'shadowOpacity: 0 is no shadow');
  assert.equal(opacity(), 0);
  text.setStyle({ shadowOpacity: 0.3, opacity: 0.4 });
  assert.deepEqual([shadow(), opacity()], [0.3, 0.4]);
  text.setStyle({ shadowOpacity: 0 });
  assert.equal(shadow(), 0);
  text.setStyle({ shadowOpacity: undefined, opacity: undefined });
  assert.deepEqual([shadow(), opacity()], [0.65, 1]);
  text.setStyle({ shadowOpacity: 7, opacity: -1 });
  assert.deepEqual([shadow(), opacity()], [1, 0]);
  text.dispose();
});

test('Extra: setStyle moves, turns and scales a label on every backend', async () => {
  const steps = [{ pos: [0.6, 0.1, 0.2] }, { scale: 0.5 }, { rot: [0, 0, 1] }, { quat: [0, 0, Math.SQRT1_2, Math.SQRT1_2] }, { rot: [0, 0, 0.5] }, { rot: null, quat: null }, { color: '#ff0000', scale: [1, 2, 1] }];
  // What setStyle() gives must be what a new label with the same settings gives.
  for (const [preferredBackend, canvas] of [['software', stage], ['webgl2', webgl2Canvas]]) {
    const viewer = await mountViewer(canvas(), backdrop(), { preferredBackend, strictBackend: true, continuous: false, autoFrame: false, camera });
    const box = (id) => Object.values(viewer.inspect().objects.find((o) => o.id === id).bboxPx);
    try {
      const text = await viewer.addText('title', 'III', label);
      let style = label;
      for (const step of steps) {
        const was = box('title');
        style = { ...style, ...(step.rot ? { quat: null } : null), ...step };
        text.setStyle(step);
        await viewer.addText('new', 'III', style);
        assert.ok(near(box('title'), box('new'), 0.11), `${preferredBackend}, ${JSON.stringify(step)}: ${box('title')} instead of ${box('new')}`);
        assert.ok(!near(box('title'), was, 0.11), `${JSON.stringify(step)} must change the picture`);
      }
    } finally { viewer.dispose(); }
  }
  const { viewer, uniforms } = gpuTextViewer(), text = createMsdfText(viewer, 'title', 'III', label);
  let style = label;
  for (const step of steps) {
    style = { ...style, ...(step.rot ? { quat: null } : null), ...step };
    text.setStyle(step);
    const got = [...uniforms().slice(0, 16)];
    createMsdfText(viewer, 'new', 'III', style);
    assert.ok(near(got, [...uniforms().slice(0, 16)]), `webgpu, ${JSON.stringify(step)}: ${got}`);
  }
});

test('Extra: on WebGPU, taking away one of several labels asks for a new frame', () => {
  const { viewer, draws } = gpuTextViewer();
  const texts = ['a', 'b'].map((id) => createMsdfText(viewer, id, 'I', label));
  assert.equal(draws(), 4);
  const before = viewer.frames;
  texts[0].dispose();
  assert.equal(draws(), 2);
  assert.ok(viewer.frames > before, 'without a new frame the label stays on the screen');
  const after = viewer.frames;
  texts[0].dispose();
  assert.equal(viewer.frames, after, 'a label that is gone asks for nothing');
});

test('Extra: spaces at the end of a line of a label do not move the text or break the line', () => {
  const glyph = (w, advance) => ({ x0: 0, y0: 0, w, h: w, u0: 0, v0: 0, u1: 1, v1: 1, advance });
  const font = { glyphs: new Map([['H', glyph(0.75, 0.75)], ['I', glyph(0.25, 0.25)], [' ', glyph(0, 0.5)], ['\t', glyph(0, 1)], ['\u00a0', glyph(0, 0.5)]]) };
  const layout = (text, opts) => layoutTextGlyphs(text, font, { fontSize: 1, ...opts });
  const same = (spaced, plain, opts) => assert.deepEqual(layout(spaced, opts), layout(plain, opts), `${JSON.stringify(spaced)} ${JSON.stringify(opts)}`);
  for (const align of ['left', 'center', 'right']) for (const anchorX of ['left', 'center', 'right']) {
    same('HI   ', 'HI', { align, anchorX });
    same('HI \t', 'HI', { align, anchorX, letterSpacing: 0.25 });
    same('HI  \nHIHI ', 'HI\nHIHI', { align, anchorX });
    same('HIHI  \r\n  ', 'HIHI\n', { align, anchorX });
    // HIHI is 2 wide, so the space after it does not fit, and it is not seen.
    same('HIHI HI', 'HIHI\nHI', { align, anchorX, maxWidth: 2 });
    same('HIHI   HI ', 'HIHI\nHI', { align, anchorX, maxWidth: 2 });
    same('I HI I', 'I HI\nI', { align, anchorX, maxWidth: 1.75 });
    same('HIHI ', 'HIHI', { align, anchorX, maxWidth: 2 });
  }
  // A tab is a place to break as well.
  same('I I\t\t\tI', 'I I\nI', { maxWidth: 2 });
  same('HI\tHI I', 'HI\nHI I', { maxWidth: 1.75 });
  assert.equal(layout('HI').width, 1);
  assert.equal(layout(' HI').width, 1.5, 'spaces before the text still move it');
  assert.equal(layout('HI\u00a0').width, 1.5, 'and so does a space that must not break');
});
