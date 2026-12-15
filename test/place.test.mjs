// An object has one place: entry.transform. Whoever writes it gets what was written, in every renderer, in an export, in the
// scene checker and with physics.
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { drawnObjects } from './helpers/drawn.mjs';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage, stage } from './helpers/page.mjs';
import { entryTransform, moveEntry, normalizeEnvironment } from '../src/core/index.mjs';
import { createScene, geom, mat4, mountViewer, renderSoftware } from '../src/index.mjs';
import { loadGLB, exportGLB } from '../src/gltf/index.mjs';
import { lintScene } from '../src/agent/index.mjs';
import { createSpatialWorld } from '../src/sim/index.mjs';

install();
openPage();
const BOX = geom.bevelBox(1, 1, 1), CANVAS = { webgpu: canvas, webgl2: webgl2Canvas, software: stage };
const near = (a, b, msg) => { assert.equal(a.length, b.length, msg); [...a].forEach((v, k) => assert.ok(Math.abs(v - b[k]) < 1e-4, `${msg} [${k}]: ${[...a]} instead of ${[...b]}`)); };
function warnings(fn) {
  const list = [], real = console.warn;
  console.warn = (...a) => list.push(a.join(' '));
  try { fn(); } finally { console.warn = real; }
  return list;
}

/** The matrix that object `o` is drawn with, read from what reached the card. Software: where its middle is on screen. */
async function shown(v, o) {
  if (v.backend === 'software') {
    await v.advance(0);
    const { x, y } = v.project(entryTransform(o).pos);
    return (await v.pickAt(x, y)).id === o.id ? entryTransform(o).matrix : 'not there';
  }
  if (v.backend === 'webgpu') {
    log.calls.length = 0;
    await v.advance(0);
    const m = drawnObjects(log.calls)[o.pickId].looks[0].matrix;
    return [0, 1, 2, 3].flatMap((c) => [m[c], m[4 + c], m[8 + c], c === 3 ? 1 : 0]);
  }
  v.canvas.gl.calls.length = 0;
  await v.advance(0);
  return v.canvas.gl.calls.filter((c) => c.uniforms?.get('pid') === o.pickId).at(-1).uniforms.get('W');
}

// What somebody writes, and the place that gives an object that stood at [1, 0, 0], turned and stretched.
const EDITS = {
  'a new transform': [(o) => { o.transform = { pos: [2, 0, 0] }; }, { pos: [2, 0, 0] }],
  'a new pos': [(o) => { o.transform.pos = [2, 0, 0]; }, { pos: [2, 0, 0], rot: [0, 1, 0], scale: [1, 2, 1] }],
  'one number of pos': [(o) => { o.transform.pos[0] = -1; }, { pos: [-1, 0, 0], rot: [0, 1, 0], scale: [1, 2, 1] }],
  'a new rot': [(o) => { o.transform.rot = [0, 0, 0.5]; }, { pos: [1, 0, 0], rot: [0, 0, 0.5], scale: [1, 2, 1] }],
  'one number for scale': [(o) => { o.transform.scale = 2; }, { pos: [1, 0, 0], rot: [0, 1, 0], scale: 2 }],
  'a matrix': [(o) => { o.transform = { matrix: mat4.fromTRS([0, 1, 0], [0.3, 0, 0]) }; }, { pos: [0, 1, 0], rot: [0.3, 0, 0] }],
};
const STARTS = {
  'given as angles': { pos: [1, 0, 0], rot: [0, 1, 0], scale: [1, 2, 1] },
  'given as a quaternion': { pos: [1, 0, 0], quat: [0, Math.sin(0.5), 0, Math.cos(0.5)], scale: [1, 2, 1] },
  'given as a matrix, as the importer does': { matrix: mat4.fromTRS([1, 0, 0], [0, 1, 0], [1, 2, 1]) },
};

for (const backend of Object.keys(CANVAS)) {
  test(`${backend}: an edit of object.transform is what setScene() draws, also after the object was moved on screen`, async () => {
    for (const [start, place] of Object.entries(STARTS)) {
      const s = createScene('studio');
      s.add('a', BOX, {}, place); s.add('b', BOX, 0, { pos: [0, -9, 0] });
      const v = await mountViewer(CANVAS[backend](), s, { preferredBackend: backend, strictBackend: true, continuous: false, autoFrame: false, camera: { eye: [0, 0, 9], target: [0, 0, 0] } });
      try {
        for (const [edit, [write, want]] of Object.entries(EDITS)) {
          const a = s.objects[0], what = `${start}, ${edit}`;
          assert.equal(v.updateTransform('a', place), true);
          write(a);
          await v.setScene(s);
          near(await shown(v, a), mat4.fromTRS(want.pos, want.rot, want.scale), what);
          assert.equal('matrix' in a, false, 'the place is written down once');
        }
      } finally {
        v.dispose();
      }
    }
  });
}

test('an edit of object.transform is what exportGLB(), the checker and a still picture use', async () => {
  for (const [start, place] of Object.entries(STARTS)) for (const [edit, [write, want]] of Object.entries(EDITS)) {
    const s = createScene('studio'), what = `${start}, ${edit}`, matrix = mat4.fromTRS(want.pos, want.rot, want.scale);
    const a = s.add('a', BOX, {}, place);
    write(a);
    near(entryTransform((await loadGLB(exportGLB(s))).scene.objects[0]).matrix, matrix, `${what}, exported`);
    const pick = renderSoftware(s, { eye: [want.pos[0], want.pos[1], 9], target: want.pos }, { width: 20, height: 20 }).pickIds[10 * 20 + 10];
    assert.equal(pick, a.pickId, `${what}, drawn`);
  }
  // The checker sees an object that was pushed into the floor.
  const s = createScene('studio');
  s.add('a', BOX, {}, { pos: [0, 0.5, 0] });
  const said = () => lintScene(s).diagnostics.filter((d) => /BURIED/.test(d.code)).length;
  assert.equal(said(), 0);
  s.objects[0].transform.pos = [0, -30, 0];
  assert.equal(said(), 1);
});

test('an imported model can be moved by its transform, and exports where it was moved to', async () => {
  const s = createScene('studio');
  s.add('a', BOX, {}, { pos: [1, 0, 0], rot: [0.4, 0.2, 0] });
  const { scene } = await loadGLB(exportGLB(s)), [a] = scene.objects;
  near(a.transform.pos, [1, 0, 0], 'a file gives position, angles and scale');
  a.transform.pos = [5, 0, 0];
  near(entryTransform((await loadGLB(exportGLB(scene))).scene.objects[0]).matrix, mat4.fromTRS([5, 0, 0], [0.4, 0.2, 0]), 'exported');
});

test('a skewed matrix is kept, and pos moves it', () => {
  const skewed = mat4.multiply(mat4.fromTRS([0, 0, 0], [0, 0, 0], [1, 3, 1]), mat4.fromTRS([1, 2, 3], [0, 0, 0.7])), s = createScene();
  const a = s.add('a', BOX, {}, { matrix: skewed }), at = (pos) => { const m = skewed.slice(); m.set(pos, 12); return m; };
  near(entryTransform(a).matrix, skewed, 'as given');
  a.transform.pos = [7, 8, 9];
  near(entryTransform(a).matrix, at([7, 8, 9]), 'moved by hand');
  near(moveEntry(a, { pos: [4, 5, 6] }), at([4, 5, 6]), 'moved');
  near(moveEntry({ id: 'list', transform: skewed }, { pos: [4, 5, 6] }), at([4, 5, 6]), '16 numbers instead of a transform');
  near(entryTransform(a).matrix, at([4, 5, 6]), 'and kept');
  assert.match(warnings(() => moveEntry(a, { rot: [0, 0, 0] })).join(), /"a".*skewed.*whole matrix/);
  assert.deepEqual(Object.keys(a.transform), ['pos', 'rot', 'scale']);
});

test('what is written in a second place is named, not dropped in silence', () => {
  const s = createScene(), a = s.add('two', BOX, {}, { pos: [1, 0, 0] });
  a.matrix = mat4.fromTRS([9, 9, 9]);
  assert.match(warnings(() => assert.deepEqual(entryTransform(a).pos, [1, 0, 0])).join(), /object "two": matrix beside "transform" is not used.*transform: \{ matrix/);
  const t = { matrix: mat4.identity(), rot: [0, 1, 0] };
  assert.match(warnings(() => entryTransform({ id: 'turned', transform: t })).join(), /"turned": rot beside a matrix is not used/);
});

test('moveEntry() leaves the numbers it was given, and the ones of the caller, alone', () => {
  const pos = Object.freeze([1, 2, 3]), shared = Object.freeze({ pos, rot: Object.freeze([0, 1, 0]), scale: Object.freeze([1, 1, 1]) }), a = { id: 'a', transform: shared }, b = { id: 'b', transform: shared };
  near(moveEntry(a, { pos: [4, 5, 6] }), mat4.fromTRS([4, 5, 6], [0, 1, 0]), 'moved');
  assert.deepEqual([b.transform.pos, a.transform.pos, a.transform.rot], [[1, 2, 3], [4, 5, 6], [0, 1, 0]]);
  assert.throws(() => moveEntry(a, { pos: [NaN, 0, 0] }), /transform of "a".*pos/);
  assert.throws(() => moveEntry(a, { quat: [0, 0, 0, 0] }), /zero quaternion/);
  assert.throws(() => moveEntry(a, { position: [0, 0, 0] }), /use "pos", not "position"/);
  assert.deepEqual(a.transform.pos, [4, 5, 6], 'a wrong change changes nothing');
});

test('physics and an edit by hand use the same place', () => {
  const s = createScene(), a = s.add('a', BOX, {}, { pos: [1, 0, 0], scale: [1, 2, 1] }), w = createSpatialWorld();
  w.addBody({ id: 'a', pos: [3, 0, 0], rot: [0, 0.5, 0] });
  w.syncToScene(s);
  near(entryTransform(a).matrix, mat4.fromTRS([3, 0, 0], [0, 0.5, 0], [1, 2, 1]), 'synced');
  a.transform.scale = [1, 1, 1];
  near(entryTransform(a).matrix, mat4.fromTRS([3, 0, 0], [0, 0.5, 0]), 'then edited');
  w.syncToScene(s);
  near(entryTransform(a).matrix, mat4.fromTRS([3, 0, 0], [0, 0.5, 0]), 'and the edit stays');
});

// --- what is loaded, and what software draws of an environment ---

test('a page that shows a scene loads a renderer only when it is mounted', async () => {
  const { metafile } = await build({
    entryPoints: [fileURLToPath(new URL('../src/viewer/index.mjs', import.meta.url))], bundle: true, write: false, metafile: true, format: 'esm', external: ['node:*'],
    // Without tree shaking: a browser that reads the files as they are fetches every one of them.
    plugins: [{ name: 'late', setup: ({ onResolve }) => onResolve({ filter: /^\./ }, ({ kind, path }) => (kind === 'dynamic-import' ? { path, external: true } : null)) }],
  });
  const first = Object.keys(metafile.inputs).map((f) => f.replace(/.*src\//, ''));
  assert.ok(first.includes('viewer/camera.mjs'));
  assert.deepEqual(first.filter((f) => /viewer\/(webgl2|software|fallback)|gpu\/(renderer|shaders|live-scene)/.test(f)), []);
});

test('software: fog that thins out with height and the boxes of light of a studio are drawn', () => {
  const still = (env) => {
    const s = createScene(env);
    s.add('ball', geom.sphere(1), { color: '#c44', roughness: 0.2 }, { pos: [0, 5, 0] });
    return renderSoftware(s, { eye: [0, 6, 14], target: [0, 4, 0] }, { width: 40, height: 30 }).rgba;
  };
  assert.notDeepEqual(still({ preset: 'outdoor', fogDensity: 0.05, fogHeightFalloff: 0 }), still({ preset: 'outdoor', fogDensity: 0.05, fogHeightFalloff: 1 }));
  assert.notDeepEqual(still({ preset: 'studio', softboxes: [] }), still({ preset: 'studio', softboxes: [{ dir: [0, 1, 1], intensity: 8 }] }));
});

test('softboxes outside the studio are named as unused, the ones every preset has are not', () => {
  const told = (env) => { const list = []; normalizeEnvironment(env, null, (p) => list.push(`${p.code} ${p.key}`)); return list; };
  assert.deepEqual(told({ preset: 'outdoor', softboxes: [{ dir: [0, 1, 0], intensity: 9 }] }), ['UNUSED softboxes']);
  assert.deepEqual([told({ preset: 'studio', softboxes: [{ dir: [0, 1, 0] }] }), told('outdoor'), told(normalizeEnvironment('dusk'))], [[], [], []]);
});

test('fog in the studio, where no backend draws it, is named as unused', () => {
  const told = (env, current) => { const list = []; normalizeEnvironment(env, current, (p) => list.push(`${p.code} ${p.key}`)); return list; };
  assert.deepEqual(told({ preset: 'studio', fogDensity: 0.05 }), ['UNUSED fogDensity']);
  assert.deepEqual([told({ preset: 'studio', fogDensity: 0 }), told({ preset: 'outdoor', fogDensity: 0.05 }), told(normalizeEnvironment('studio'))], [[], [], []]);
});
