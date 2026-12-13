import test from 'node:test';
import assert from 'node:assert/strict';
import * as geomModule from '../src/geom/index.mjs';
import { createPRNG, mat4 } from '../src/core/index.mjs';

const { geom } = geomModule;
const TAU = Math.PI * 2;
const circle = (n, r, x = 0, y = 0) => Array.from({ length: n }, (_, i) => [x + r * Math.cos((i / n) * TAU), y + r * Math.sin((i / n) * TAU)]);
const ring = (n, r, y = 0) => circle(n, r).map(([x, z]) => [x, y, z]);

/** Everything wrong with a closed mesh, as a short text; '' when it is sound. */
function faults(m) {
  const { positions: P, normals: N, indices: I } = m;
  const at = (v) => [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]];
  const ids = new Map();
  const welded = Array.from({ length: P.length / 3 }, (_, v) => {
    const key = at(v).join(); // neighbours share their points exactly, not just nearly
    if (!ids.has(key)) ids.set(key, v);
    return ids.get(key);
  });
  const edges = new Map();
  const bad = { open: 0, degenerate: 0, opposite: 0, normalLength: 0, attributeRange: 0 };
  let volume = 0;
  for (let i = 0; i < I.length; i += 3) {
    const [a, b, c] = [at(I[i]), at(I[i + 1]), at(I[i + 2])];
    const u = b.map((v, k) => v - a[k]), w = c.map((v, k) => v - a[k]);
    const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const area = Math.hypot(...n);
    volume += a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
    const t = [welded[I[i]], welded[I[i + 1]], welded[I[i + 2]]];
    if (new Set(t).size < 3 || !(area > 0)) { bad.degenerate++; continue; }
    for (let k = 0; k < 3; k++) {
      const v = I[i + k] * 3;
      if (n[0] * N[v] + n[1] * N[v + 1] + n[2] * N[v + 2] < 0) bad.opposite++;
      const key = `${t[k]}_${t[(k + 1) % 3]}`, back = `${t[(k + 1) % 3]}_${t[k]}`;
      edges.set(key, (edges.get(key) ?? 0) + 1);
      edges.set(back, (edges.get(back) ?? 0) - 1);
    }
  }
  for (const c of edges.values()) if (c !== 0) bad.open++;
  for (let v = 0; v < N.length; v += 3) if (Math.abs(Math.hypot(N[v], N[v + 1], N[v + 2]) - 1) > 1e-3) bad.normalLength++;
  for (const a of m.attributes) if (!(a >= 0 && a <= 1)) bad.attributeRange++;
  if (!(volume > 0)) bad.insideOut = 1;
  return Object.entries(bad).filter(([, c]) => c).map(([k, c]) => `${k} ${c}`).join(', ');
}
const volumeOf = (m) => {
  const { positions: P, indices: I } = m;
  let v = 0;
  for (let i = 0; i < I.length; i += 3) {
    const [a, b, c] = [I[i] * 3, I[i + 1] * 3, I[i + 2] * 3];
    v += P[a] * (P[b + 1] * P[c + 2] - P[b + 2] * P[c + 1]) + P[a + 1] * (P[b + 2] * P[c] - P[b] * P[c + 2]) + P[a + 2] * (P[b] * P[c + 1] - P[b + 1] * P[c]);
  }
  return v / 6;
};
const sound = (m, what) => assert.equal(faults(m), '', what);
/** Run fn and return its warnings. */
function warnings(fn) {
  const original = console.warn, seen = [];
  console.warn = (...a) => seen.push(a.join(' '));
  try { fn(); } finally { console.warn = original; }
  return seen;
}
const quickest = (runs, fn) => {
  let best = Infinity;
  for (let i = 0; i < runs; i++) { const t = performance.now(); fn(); best = Math.min(best, performance.now() - t); }
  return best;
};

test('geom object lists exactly the module exports', () => {
  const names = Object.keys(geomModule).filter((k) => k !== 'geom').sort();
  assert.deepEqual(Object.keys(geom).sort(), names);
  assert.equal(geom[Symbol.toStringTag], 'Module'); // a namespace lets bundlers drop unused shapes
});

test('involuteGear is a sound solid over a wide range of options', () => {
  const rng = createPRNG('gears');
  let spoked = 0;
  warnings(() => {
    for (let i = 0; i < 80; i++) {
      const teeth = rng.int(6, 60), module = 10 ** rng.range(-4, 1);
      const root = module * (teeth / 2 - 1.25);
      const opts = { teeth, module };
      const maybe = (name, value) => { if (rng.next() < 0.5) opts[name] = value; };
      maybe('pressureAngleDeg', rng.range(8, 40));
      maybe('thickness', module * rng.range(0.1, 8));
      maybe('boreRadius', rng.pick([0, root * rng.range(0.02, 0.879)]));
      maybe('spokes', rng.pick([0, 2, 3, 4, 5, 6, 8, 12]));
      maybe('bevel', module * rng.range(0, 1));
      maybe('backlash', rng.range(0, 0.5));
      maybe('rimWidth', root * rng.range(0.05, 0.6));
      maybe('hubRadius', root * rng.range(0.1, 0.9));
      const gear = geom.involuteGear(opts);
      if (gear.gearMeta.spokes) spoked++;
      sound(gear, JSON.stringify(opts));
    }
  });
  assert.ok(spoked > 15, `only ${spoked} gears had spokes`);
});

test('involuteGear keeps spokes, hub, bore, bevel and backlash', () => {
  const base = { teeth: 30, module: 1, thickness: 3, boreRadius: 2 };
  const solid = geom.involuteGear({ ...base, spokes: 0 });
  const open = geom.involuteGear({ ...base, spokes: 5 });
  assert.equal(open.gearMeta.spokes, 5);
  assert.ok(volumeOf(open) < volumeOf(solid) * 0.85);
  assert.ok(volumeOf(geom.involuteGear({ ...base, spokes: 5, hubRadius: 7 })) > volumeOf(open));
  assert.ok(volumeOf(geom.involuteGear({ ...base, spokes: 0, boreRadius: 6 })) < volumeOf(solid));
  assert.ok(volumeOf(geom.involuteGear({ ...base, spokes: 0, backlash: 0.3 })) < volumeOf(solid));
  assert.ok(volumeOf(geom.involuteGear({ ...base, spokes: 0, bevel: 0 })) > volumeOf(solid));
});

test('involuteGear pairs mesh without cutting into each other', () => {
  // Points and triangles of one end face, as a flat shape
  const face = (teeth) => {
    const g = geom.involuteGear({ teeth, module: 1, bevel: 0, spokes: 0, boreRadius: 0 });
    const top = g.gearMeta.thickness / 2, points = [], triangles = [];
    for (let v = 0; v < g.vertexCount; v++) if (g.normals[v * 3 + 1] > 0.9) points.push([g.positions[v * 3], -g.positions[v * 3 + 2]]);
    for (let i = 0; i < g.indexCount; i += 3) if (g.normals[g.indices[i] * 3 + 1] > 0.9) triangles.push([0, 1, 2].map((k) => { const v = g.indices[i + k] * 3; return [g.positions[v], -g.positions[v + 2]]; }));
    assert.ok(top > 0 && triangles.length > 0);
    return { points, triangles, pitch: g.gearMeta.pitchRadius };
  };
  const turn = ([x, y], a) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  for (const [z1, z2] of [[6, 6], [7, 40], [12, 18], [24, 60]]) {
    const A = face(z1), B = face(z2), distance = A.pitch + B.pitch;
    for (let step = 0; step < 6; step++) {
      const a = (step / 6) * (TAU / z1);
      const b = Math.PI + Math.PI / z2 - (a * z1) / z2;
      const inB = (p) => B.triangles.some((t) => t.every((q, k) => {
        const r = t[(k + 1) % 3];
        return (r[0] - q[0]) * (p[1] - q[1]) - (r[1] - q[1]) * (p[0] - q[0]) > 1e-4;
      }));
      for (const p of A.points) {
        const w = turn(p, a);
        if (Math.hypot(w[0] - distance, w[1]) > B.pitch + 1.01) continue;
        assert.ok(!inB(turn([w[0] - distance, w[1]], -b)), `${z1}/${z2} teeth clash at step ${step}`);
      }
    }
  }
});

test('involuteGear makes 200 teeth quickly', () => {
  const ms = quickest(12, () => geom.involuteGear({ teeth: 200 }));
  assert.ok(ms < 60, `took ${ms.toFixed(1)} ms`);
});

test('involuteGear rejects wrong arguments and says when spokes do not fit', () => {
  assert.throws(() => geom.involuteGear(24, 1), /one object/);
  assert.throws(() => geom.involuteGear({ teeth: 24, bore: 1 }), /boreRadius/);
  for (const [k, v] of Object.entries({ teeth: 5, module: 0, thickness: -1, boreRadius: 99, spokes: 1, backlash: 1, toothSteps: 1.5, hubRadius: NaN, bevel: '1' })) {
    assert.throws(() => geom.involuteGear({ module: 1, [k]: v }), new RegExp(k), k);
  }
  let gear;
  const seen = warnings(() => { gear = geom.involuteGear({ teeth: 9, module: 1, spokes: 7 }); });
  assert.equal(gear.gearMeta.spokes, 0);
  assert.match(seen.join(), /7 spokes do not fit/);
});

test('extrude2D is sound for random outlines, holes and bevels', () => {
  const rng = createPRNG('extrusions');
  for (let i = 0; i < 120; i++) {
    const scale = 10 ** rng.range(-3, 3), n = rng.int(3, 60);
    const wobble = rng.range(0, 0.45);
    const outline = circle(n, 1).map(([x, y]) => { const r = scale * (1 - wobble * rng.next()); return [x * r, y * r]; });
    const inner = scale * (1 - wobble) * Math.cos(Math.PI / n) * 0.9;
    const holes = [];
    const count = rng.int(0, 6);
    for (let h = 0; h < count; h++) {
      const a = (h / count) * TAU;
      holes.push(circle(rng.int(3, 20), inner * 0.2, Math.cos(a) * inner * 0.7, Math.sin(a) * inner * 0.7));
    }
    const opts = { holes, bevelSize: rng.pick([0, scale * rng.range(0.001, 0.5)]), bevelSegs: rng.int(1, 4), axis: rng.pick(['y', 'z']) };
    const depth = scale * rng.range(0.05, 2);
    const mesh = geom.extrude2D(outline, depth, opts);
    sound(mesh, `case ${i}: ${n} points, ${holes.length} holes, bevel ${opts.bevelSize / scale}`);
    if (opts.bevelSize === 0) {
      const area = (p) => Math.abs(p.reduce((s, q, k) => { const r = p[(k + 1) % p.length]; return s + q[0] * r[1] - r[0] * q[1]; }, 0) / 2);
      const want = (area(outline) - holes.reduce((s, h) => s + area(h), 0)) * depth;
      assert.ok(Math.abs(volumeOf(mesh) / want - 1) < 1e-4, `case ${i} volume`);
    }
  }
});

test('a bevel on many holes costs little more than the extrusion itself', () => {
  const holes = Array.from({ length: 100 }, (_, i) => circle(32, 0.4, ((i % 10) - 4.5) * 1.2, (Math.floor(i / 10) - 4.5) * 1.2));
  const run = (bevelSize) => quickest(5, () => geom.extrude2D(circle(2000, 10), 0.5, { holes, bevelSize, bevelSegs: 1, computeDerivatives: false }));
  const plain = run(0), bevelled = run(0.02);
  assert.ok(bevelled < plain * 3.5, `${bevelled.toFixed(0)} ms against ${plain.toFixed(0)} ms`);
  sound(geom.extrude2D(circle(2000, 10), 0.5, { holes, bevelSize: 0.02, computeDerivatives: false }));
});

test('extrude2D reports holes outside, touching or overlapping, and outlines that cross themselves', () => {
  const square = [[0, 0], [4, 0], [4, 4], [0, 4]];
  const cut = (...holes) => () => geom.extrude2D(square, 1, { holes });
  assert.throws(cut(circle(8, 0.5, 9, 9)), /hole 0 lies outside/);
  assert.throws(cut(circle(8, 0.5, 3.8, 2)), /hole 0/);
  assert.throws(cut(circle(8, 0.5, 2, 2), circle(8, 0.5, 2.4, 2)), /holes 0 and 1 overlap/);
  assert.throws(cut(circle(8, 1, 2, 2), circle(8, 0.2, 2, 2)), /holes 0 and 1 overlap/);
  assert.throws(() => geom.extrude2D(square, 1, { bevel: 0.1 }), /bevelSize/);
  assert.match(warnings(() => geom.extrude2D([[0, 0], [4, 4], [4, 0], [0, 4], [-2, 2]], 1)).join(), /crosses or touches itself/);
});

test('loftSpline closes ends that are not flat, and points', () => {
  const rng = createPRNG('lofts');
  for (let i = 0; i < 80; i++) {
    const n = rng.int(3, 24), count = rng.int(2, 6), uneven = rng.pick([0, 0.01, 0.08]), scale = 10 ** rng.range(-2, 2);
    const rings = Array.from({ length: count }, (_, k) => {
      const r = rng.range(0.4, 1.2);
      return ring(n, r, k * 1.2).map(([x, y, z]) => [x * scale, (y + uneven * rng.signed()) * scale, z * scale]);
    });
    if (rng.next() < 0.3) rings[count - 1] = rings[count - 1].map(() => [0, count * 1.2 * scale, 0]);
    if (rng.next() < 0.5) rings.reverse();
    if (rng.next() < 0.5) for (const r of rings) r.reverse();
    sound(geom.loftSpline(rings, { capStart: true, capEnd: true }), `case ${i}: ${n} x ${count}, uneven ${uneven}`);
  }
  const saddle = (y) => ring(16, 1, y).map(([x, h, z]) => [x, h + 0.6 * x * z, z]);
  sound(geom.loftSpline([saddle(0), saddle(2)], { capStart: true, capEnd: true }));
  const bend = Array.from({ length: 24 }, (_, i) => ring(4, 0.3).map(([x, , z]) => [Math.cos((i / 24) * TAU) * (1 + x), z, Math.sin((i / 24) * TAU) * (1 + x)]));
  sound(geom.loftSpline(bend, { closed: true }), 'closed loop');
  assert.match(warnings(() => geom.loftSpline(bend, { closed: true, capStart: true })).join(), /capStart/);
});

test('loftSpline decides hard edges ring by ring: a square-to-round duct is smooth where it is round', () => {
  const duct = Array.from({ length: 12 }, (_, k) => {
    const t = Math.min(1, k / 7);
    return circle(32, 1).map(([x, z]) => { const r = (1 - t) / Math.max(Math.abs(x), Math.abs(z)) + t; return [x * r, k * 0.4, z * r]; });
  });
  const m = geom.loftSpline(duct);
  const worst = new Map();
  const seen = new Map();
  for (let v = 0; v < m.vertexCount; v++) {
    const key = [0, 1, 2].map((c) => m.positions[v * 3 + c].toFixed(4)).join();
    const n = m.normals.subarray(v * 3, v * 3 + 3);
    const y = m.positions[v * 3 + 1].toFixed(1);
    for (const o of seen.get(key) ?? []) worst.set(y, Math.max(worst.get(y) ?? 0, Math.acos(Math.min(1, n[0] * o[0] + n[1] * o[1] + n[2] * o[2]))));
    seen.set(key, [...(seen.get(key) ?? []), n]);
  }
  assert.ok(worst.get('0.0') > 1, 'the square end keeps its corners');
  for (const y of ['2.8', '3.2', '3.6', '4.0', '4.4']) assert.ok((worst.get(y) ?? 0) < 0.02, `seam of ${worst.get(y)} rad at height ${y}`);
});

test('lathe faces outward and closes whatever point a pipe profile starts from', () => {
  const turned = (profile, what) => { const m = geom.lathe(profile, 24); sound(m, what); return volumeOf(m); };
  const pipes = {
    level: [[0.7, 0], [1, 0], [1, 2], [0.7, 2]],
    slanted: [[0.7, 0.3], [1, 0], [1, 2], [0.7, 1.6]],
    round: circle(12, 0.2, 1, 0),
  };
  for (const [name, pipe] of Object.entries(pipes)) {
    const want = turned([...pipe, pipe[0]], name);
    for (let start = 0; start < pipe.length; start++) {
      for (const reversed of [false, true]) {
        const profile = [...pipe.slice(start), ...pipe.slice(0, start)];
        if (reversed) profile.reverse();
        const what = `${name} from point ${start}${reversed ? ', reversed' : ''}`;
        turned(profile, what);
        assert.ok(Math.abs(turned([...profile, profile[0]], `${what}, closed`) / want - 1) < 1e-4, what);
      }
    }
  }
});

test('tubes, lathes and primitives are sound at every size', () => {
  const rng = createPRNG('tubes');
  for (const size of [1e-3, 1, 1000]) {
    for (let i = 0; i < 25; i++) {
      // A path that keeps going forward, so the tube cannot run into itself
      let p = [0, 0, 0];
      const path = Array.from({ length: rng.int(2, 8) }, () => {
        p = [p[0] + size, p[1] + rng.signed() * 0.6 * size, p[2] + rng.signed() * 0.6 * size];
        return p;
      });
      const thin = rng.range(0.02, 0.2) * size;
      const opts = { radialSegs: rng.int(3, 20), smooth: rng.next() < 0.5, radiusFn: rng.pick([null, (t) => thin * (1.2 - t)]) };
      sound(geom.tubeSpline(path, thin, opts), `tube ${i} at size ${size}`);
      const profile = Array.from({ length: rng.int(2, 8) }, (_, k) => [rng.range(0.2, 1) * size, k * 0.4 * size]);
      if (rng.next() < 0.5) profile[0][0] = 0;
      if (rng.next() < 0.5) profile.reverse();
      sound(geom.lathe(profile, rng.int(3, 40)), `lathe ${i} at size ${size}`);
    }
    sound(geom.tubeSpline([[1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]].map((q) => q.map((v) => v * size)), 0.1 * size, { closed: true }), 'closed tube');
    sound(geom.sphere(size), 'sphere');
    sound(geom.torus(size, size * 0.3), 'torus');
    sound(geom.cylinder(size, size * 0.5, size), 'cylinder');
    sound(geom.bevelBox(size, size, size * 2, size * 0.1), 'bevelBox');
  }
});

test('every text3D character is a sound bevelled solid', () => {
  const seen = warnings(() => {
    for (let c = 33; c < 127; c++) {
      const ch = String.fromCharCode(c);
      for (const bevel of [0, 0.02]) sound(geom.text3D(ch, { bevel }), `"${ch}" bevel ${bevel}`);
    }
  });
  assert.deepEqual(seen, []);
});

test('sdfMesh takes Infinity and refuses only NaN', () => {
  const culled = geom.sdfMesh((x, y, z) => {
    let d = Infinity;
    for (const cx of [-0.5, 0.5]) { const q = Math.hypot(x - cx, y, z); if (q < 0.6) d = Math.min(d, q - 0.3); }
    return d;
  });
  sound(culled);
  assert.ok(Math.abs(volumeOf(culled) / (2 * (4 / 3) * Math.PI * 0.027) - 1) < 0.05);
  sound(geom.sdfMesh((x, y, z) => Math.log(Math.hypot(x, y, z) / 0.5)), '-Infinity at the centre');
  sound(geom.sdfMesh((x, y, z) => (Math.hypot(x, y, z) < 0.5 ? -Infinity : Infinity)), 'only infinities');
  for (const bad of [NaN, undefined, '1']) assert.throws(() => geom.sdfMesh(() => bad), /must return a number/);
});

test('sdfMesh warns about walls thinner than a grid cell, and only about those', () => {
  const run = (sdf) => warnings(() => geom.sdfMesh(sdf, { resolution: 32 })).filter((w) => /wall about/.test(w)).length;
  const shell = (t) => (x, y, z) => Math.abs(Math.hypot(x, y, z) - 0.8) - t / 2;
  assert.equal(run(shell(0.0301)), 1, 'thin shell');
  assert.equal(run((x, y, z) => Math.max(Math.abs(x) - 0.8, Math.abs(y - 0.03) - 0.0062, Math.abs(z) - 0.8)), 1, 'plate between two samples');
  assert.equal(run((x, y, z) => Math.min(Math.hypot(x, y + 0.3, z) - 0.4, Math.max(Math.hypot(x - 0.013, z - 0.017) - 0.01, Math.abs(y - 0.4) - 0.4))), 1, 'lost antenna');
  const fine = {
    'thick shell': shell(0.1),
    box: (x, y, z) => Math.max(Math.abs(x) - 0.5, Math.abs(y) - 0.43, Math.abs(z) - 0.61),
    cone: (x, y, z) => Math.max((Math.hypot(x, z) - 0.5 + (y + 0.5) * 0.5) * 0.894, -y - 0.5),
    'flat field': (x, y, z) => 0.01 * (Math.hypot(x, y, z) - 0.7),
    'steep field': (x, y, z) => x * x + y * y + z * z - 0.5,
    'narrow gap': (x, y, z) => Math.min(Math.hypot(x - 0.42, y, z), Math.hypot(x + 0.42, y, z)) - 0.4,
  };
  for (const [name, sdf] of Object.entries(fine)) assert.equal(run(sdf), 0, name);
});

test('sdfFromOps places, turns and combines shapes', () => {
  const at = (ops, p) => geom.sdfFromOps(ops)(...p);
  const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-5, `${a} is not ${b}`);
  near(at([{ prim: 'sphere', pos: [1, 0, 0], params: [0.5] }], [3, 0, 0]), 1.5);
  near(at([{ prim: 'box', params: [1, 2, 3] }], [0, 5, 0]), 3);
  near(at([{ prim: 'cylinder', params: [1, 2] }], [0, 0, 4]), 3);
  near(at([{ prim: 'torus', params: [2, 0.5] }], [0, 0, 2]), -0.5);
  near(at([{ prim: 'capsule', params: [0.5, 1] }], [0, 3, 0]), 1.5);
  const ball = { prim: 'sphere', params: [1] }, box = { prim: 'box', params: [2, 0.5, 2] };
  near(at([ball, { ...box, combine: 'union' }], [0, 0, 0]), -1);
  near(at([ball, { ...box, combine: 'subtract' }], [0, 0, 0]), 0.5);
  near(at([ball, { ...box, combine: 'intersect' }], [0, 0, 0]), -0.5);
  assert.ok(at([ball, { ...ball, pos: [2, 0, 0], combine: 'smoothUnion', smoothK: 0.5 }], [1, 0, 0]) < -0.1);

  // The same turn a node with this rot gets
  const rng = createPRNG('turns');
  for (let i = 0; i < 20; i++) {
    const rot = [rng.signed() * 3, rng.signed() * 3, rng.signed() * 3], pos = [rng.signed(), rng.signed(), rng.signed()];
    const shape = { prim: 'box', params: [0.3, 0.6, 0.9] };
    const local = [rng.signed() * 2, rng.signed() * 2, rng.signed() * 2];
    const world = mat4.transformPoint(mat4.fromTRS(pos, rot), local);
    near(at([{ ...shape, rot, pos }], world), at([shape], local));
  }
  sound(geom.sdfMesh(geom.sdfFromOps([ball, { ...box, rot: [0.4, 0, 0.3], combine: 'smoothSubtract', smoothK: 0.1 }]), { bounds: [-1.2, -1.2, -1.2, 1.2, 1.2, 1.2] }));
});

test('sdfFromOps rejects what it does not understand', () => {
  const ball = { prim: 'sphere' };
  const reject = (ops, pattern) => assert.throws(() => geom.sdfFromOps(ops), pattern);
  reject([], /non-empty/);
  reject([{ prim: 'spher' }], /did you mean "sphere"/i);
  reject([{ pos: [0, 0, 0] }], /unknown prim/);
  reject([{ prim: 'sphere', radius: 1 }], /unknown option "radius"/);
  reject([ball, { prim: 'box', combine: 'substract' }], /did you mean "subtract"/i);
  reject([{ prim: 'box', combine: 'subtract' }], /first shape must be a union/);
  reject([{ prim: 'box', params: [1] }], /halfWidth, halfHeight, halfDepth/);
  reject([{ prim: 'sphere', params: [1, 2] }], /\[radius\]/);
  reject([{ prim: 'sphere', params: [-1] }], /> 0/);
  reject([{ prim: 'sphere', rot: [0, 1] }], /rot/);
  reject([ball, { ...ball, combine: 'smoothUnion' }], /needs smoothK/);
  reject([ball, { ...ball, smoothK: 0.1 }], /smoothK only works/);
});

test('terrainMesh gives its attribute channels the same meaning as every other mesh', () => {
  const side = 17, h = Float32Array.from({ length: side * side }, (_, i) => Math.sin(i * 0.7) - 0.5);
  const m = geom.terrainMesh(h, null, null, { size: 10 });
  for (let v = 0; v < m.vertexCount; v++) {
    assert.equal(m.attributes[v * 4 + 2], 0, 'wind');
    assert.equal(m.attributes[v * 4 + 3], 1, 'thickness');
  }
});

test('every generator with options rejects an unknown one by name', () => {
  const square = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const calls = {
    lathe: (o) => geom.lathe([[0, 0], [1, 0], [0, 1]], 8, o),
    extrude2D: (o) => geom.extrude2D(square, 1, o),
    loftSpline: (o) => geom.loftSpline([ring(4, 1, 0), ring(4, 1, 1)], o),
    tubeSpline: (o) => geom.tubeSpline([[0, 0, 0], [0, 1, 0]], 0.1, o),
    involuteGear: (o) => geom.involuteGear(o),
    sdfMesh: (o) => geom.sdfMesh(() => 1, o),
    terrainMesh: (o) => geom.terrainMesh(new Float32Array(9), null, null, o),
    text3D: (o) => geom.text3D('A', o),
  };
  for (const [name, call] of Object.entries(calls)) {
    assert.throws(() => call({ nonsense: 1 }), new RegExp(`${name}: unknown option "nonsense"`));
    assert.throws(() => call([1]), new RegExp(`${name}: options must be one object`));
  }
});
