// A picture has its first row at v = 0. It must stand upright and unmirrored on every shape, seen from outside.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene } from '../src/core/index.mjs';
import { geom } from '../src/geom/index.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders.mjs';
import * as software from '../src/viewer/software.mjs';

// The way each side is seen: facing, right, up
const SIDES = {
  front: [[0, 0, 1], [1, 0, 0], [0, 1, 0]], back: [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  right: [[1, 0, 0], [0, 0, -1], [0, 1, 0]], left: [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
  top: [[0, 1, 0], [1, 0, 0], [0, 0, -1]], bottom: [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
};
const AROUND = ['front', 'back', 'right', 'left'], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** UV of the nearest point of `mesh` seen from `side`, `r` to the right and `u` up from the middle of its bounds. */
function uvAt(mesh, side, r, u) {
  const [f, right, up] = SIDES[side], { positions: P, uvs, indices: I, bounds } = mesh;
  const mid = bounds.min.map((v, k) => (v + bounds.max[k]) / 2), seen = (i) => [right, up, f].map((d) => dot([0, 1, 2].map((k) => P[i * 3 + k] - mid[k]), d));
  let best = -Infinity, uv = null;
  for (let t = 0; t < I.length; t += 3) {
    const [a, b, c] = [I[t], I[t + 1], I[t + 2]].map(seen), area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (!(area > 0)) continue; // looks away
    const w1 = ((r - a[0]) * (c[1] - a[1]) - (u - a[1]) * (c[0] - a[0])) / area, w2 = ((b[0] - a[0]) * (u - a[1]) - (b[1] - a[1]) * (r - a[0])) / area;
    if (w1 < -1e-9 || w2 < -1e-9 || w1 + w2 > 1 + 1e-9) continue;
    const depth = a[2] + (b[2] - a[2]) * w1 + (c[2] - a[2]) * w2;
    if (depth > best) { best = depth; uv = [0, 1].map((k) => uvs[I[t] * 2 + k] * (1 - w1 - w2) + uvs[I[t + 1] * 2 + k] * w1 + uvs[I[t + 2] * 2 + k] * w2); }
  }
  assert.ok(uv, `nothing at ${r}, ${u} on the ${side}`);
  return uv;
}

/** The picture runs left to right and top to bottom at a point of the side. */
function upright(name, mesh, sides, [r, u] = [0.013, 0.017], step = 0.02) {
  for (const side of sides) {
    const at = uvAt(mesh, side, r, u), right = uvAt(mesh, side, r + step, u), up = uvAt(mesh, side, r, u + step);
    const du = right[0] - at[0], dv = up[1] - at[1];
    assert.ok(du > 1e-4 && dv < -1e-4, `${name}, ${side}: u changes by ${du} to the right, v by ${dv} upwards`);
    assert.ok(Math.abs(right[1] - at[1]) < du * 0.5 && Math.abs(up[0] - at[0]) < -dv * 0.5, `${name}, ${side}: the picture is turned`);
  }
}

const profile = [[0.3, -0.5], [0.5, 0], [0.3, 0.5]], square = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
const ring = (y, turn = 1) => Array.from({ length: 24 }, (_, i) => [0.5 * Math.sin(turn * i * Math.PI / 12 + 0.3), y, 0.5 * Math.cos(turn * i * Math.PI / 12 + 0.3)]);
const ringZ = (z, turn = 1) => ring(z, turn).map(([x, y, w]) => [x, w, y]);
const caps = { capStart: true, capEnd: true }, sphereSdf = (x, y, z) => Math.hypot(x, y, z) - 0.8;

test('pictures are upright and not mirrored on every shape', () => {
  for (const bevel of [0, 0.05]) {
    upright('bevelBox', geom.bevelBox(1, 1.5, 2, bevel), Object.keys(SIDES));
    upright('cylinder', geom.cylinder(0.5, 0.4, 1, 31, bevel), Object.keys(SIDES));
    upright('extrude2D', geom.extrude2D(square, 1, { bevelSize: bevel }), ['front', 'back']);
    upright('extrude2D axis y', geom.extrude2D(square, 1, { bevelSize: bevel, axis: 'y' }), Object.keys(SIDES));
  }
  upright('sphere', geom.sphere(0.5, 31, 20), AROUND);
  upright('torus', geom.torus(0.5, 0.15), AROUND);
  upright('plane', geom.plane(1, 1), ['top']);
  upright('terrainMesh', geom.terrainMesh(new Float32Array(25), null, null, { size: 1 }), ['top']);
  upright('lathe', geom.lathe(profile, 31), Object.keys(SIDES));
  upright('lathe, top to bottom', geom.lathe(profile.toReversed(), 31), Object.keys(SIDES));
  upright('involuteGear', geom.involuteGear({ module: 0.05, boreRadius: 0, spokes: 0 }), ['top', 'bottom']);
  upright('text3D', geom.text3D('I', { size: 1 }), ['front', 'back']);
  for (const turn of [1, -1]) {
    upright('loftSpline', geom.loftSpline([ring(-0.5, turn), ring(0.5, turn)], caps), Object.keys(SIDES));
    upright('loftSpline, top to bottom', geom.loftSpline([ring(0.5, turn), ring(-0.5, turn)], caps), Object.keys(SIDES));
    upright('loftSpline, level', geom.loftSpline([ringZ(-0.5, turn), ringZ(0.5, turn)], caps), ['front', 'back']);
  }
  const tube = (path) => geom.tubeSpline(path, 0.3, { radialSegs: 31 });
  upright('tubeSpline', tube([[0, -0.5, 0], [0, 0.5, 0]]), Object.keys(SIDES));
  upright('tubeSpline, top to bottom', tube([[0, 0.5, 0], [0, -0.5, 0]]), Object.keys(SIDES));
  upright('tubeSpline along z', tube([[0, 0, -0.5], [0, 0, 0.5]]), ['front', 'back']);
  upright('tubeSpline along x', tube([[0.5, 0, 0], [-0.5, 0, 0]]), ['right', 'left']);
  upright('sdfMesh', geom.sdfMesh(sphereSdf, { resolution: 20 }), Object.keys(SIDES));
  const { positions, normals, indices } = geom.bevelBox(1, 1.5, 2, 0);
  upright('raw without UVs', geom.raw({ positions, normals, indices }), Object.keys(SIDES));
});

test('a triplanar material lays its pictures the same way', () => {
  // The shader only runs on a graphics card, so its table of directions is read instead
  const [right, down] = ['rt', 'dn'].map((name) => PBR_MESH_WGSL.match(new RegExp(`var ${name}=array<vec3f,3>\\((.*?)\\);`))[1].match(/vec3f\(.*?\)/g).map((v) => v.slice(6, -1).split(',')));
  for (const [side, [facing, r, up]] of Object.entries(SIDES)) {
    const axis = facing.findIndex((v) => v !== 0);
    const value = (t) => (t.includes('sg') ? (t[0] === '-' ? -1 : 1) * facing[axis] : Number(t));
    assert.deepEqual([right[axis].map(value), down[axis].map((t) => 0 - value(t))], [r, up], side);
  }
});

test('each quarter of a labelled picture is where it belongs', () => {
  const quarter = (mesh, side, r, u) => uvAt(mesh, side, r, u).map((v) => Math.floor((v - Math.floor(v)) * 2)).join('');
  for (const [name, mesh, sides] of [
    ['bevelBox', geom.bevelBox(1, 1, 1, 0.04), Object.keys(SIDES)], ['cylinder', geom.cylinder(0.5, 0.5, 1), ['top', 'bottom']],
    ['extrude2D', geom.extrude2D(square, 1), ['front', 'back']], ['plane', geom.plane(1, 1), ['top']],
    ['loftSpline', geom.loftSpline([ring(-0.5), ring(0.5)], caps), ['top', 'bottom']], ['tubeSpline', geom.tubeSpline([[0, 0, -0.5], [0, 0, 0.5]], 0.5, { radialSegs: 24 }), ['front', 'back']],
    ['raw without UVs', geom.raw({ positions: geom.bevelBox().positions, normals: geom.bevelBox().normals, indices: geom.bevelBox().indices }), Object.keys(SIDES)],
  ]) {
    for (const side of sides) {
      assert.deepEqual([[-0.2, 0.2], [0.2, 0.2], [-0.2, -0.2], [0.2, -0.2]].map((p) => quarter(mesh, side, ...p)), ['00', '10', '01', '11'], `${name}, ${side}`);
    }
  }
});

test('a picture on a box is drawn upright', () => {
  const red = [255, 0, 0, 255], green = [0, 255, 0, 255], blue = [0, 0, 255, 255], white = [255, 255, 255, 255];
  const scene = createScene('studio');
  scene.add('box', geom.bevelBox(2, 2, 2), { baseColorTexture: { rgba: Uint8Array.from([red, green, blue, white].flat()), width: 2, height: 2, srgb: false }, color: [1, 1, 1] });
  const { rgba } = software.renderSoftware(scene, { eye: [0, 0, 5], target: [0, 0, 0] }, { width: 40, height: 40, aov: 'albedo' });
  const at = (x, y) => [0, 1, 2].map((k) => Number(rgba[(y * 40 + x) * 4 + k] > 128));
  assert.deepEqual([at(15, 15), at(25, 15), at(15, 25), at(25, 25)], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]);
});
