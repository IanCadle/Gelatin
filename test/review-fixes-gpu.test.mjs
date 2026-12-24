// Edits of a scene that is already on the graphics card: compaction, a mesh swapped in place, and wireframes.
// What lies in the buffers afterwards must be what the scene would have uploaded had it been loaded that way.
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';

install();
test.beforeEach(() => { log.errors.length = 0; });

const CAMERA = { eye: [4, 3, 20], target: [4, 0, 0] };
const frame = (r) => r.render(CAMERA, 0, { force: true });
/** Render until the pipelines a change needs are there. */
const settle = async (r) => { for (let i = 0; i < 3; i++) { frame(r); await r.whenTexturesReady(); await new Promise((f) => setTimeout(f, 1)); } };
const open = async (objects) => {
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false });
  await r.init(canvas()); await r.setScene({ objects });
  await settle(r);
  return r;
};
const meshOf = (r, id) => r._world.records.find(id).mesh;
const QUAD = [0, 1, 2, 0, 2, 3], OTHER_DIAGONAL = [0, 1, 3, 1, 2, 3];
const quad = (more = {}) => ({ positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]), indices: new Uint32Array(QUAD), ...more });

/** `n` vertices of a per-vertex buffer, starting at the mesh. */
const vertexBytes = (r, buffer, id, stride) => { const e = meshOf(r, id), at = e.baseVertex * stride; return buffer.mem.slice(at, at + e.vertices * stride); };
const masks = (r, id) => [...vertexBytes(r, r._world.surfaceMasksBuffer, id, 4)];
const extras = (r, id) => {
  const raw = vertexBytes(r, r._world.extraBuffer, id, 16), f = new Float32Array(raw.buffer), i8 = new Int8Array(raw.buffer);
  const rows = Array.from({ length: raw.length / 16 }, (_, v) => v);
  return { color: rows.map((v) => [...raw.subarray(v * 16, v * 16 + 4)]), uv1: rows.map((v) => [f[v * 4 + 1], f[v * 4 + 2]]), tangent: rows.map((v) => [...i8.subarray(v * 16 + 12, v * 16 + 16)]) };
};
const indicesOf = (r, id) => {
  const w = r._world, e = meshOf(r, id), u16 = e.indexFormat === 'uint16', size = u16 ? 2 : 4, at = e.firstIndex * size;
  return [...new (u16 ? Uint16Array : Uint32Array)((u16 ? w.indexBuffer16 : w.indexBuffer).mem.slice(at, at + e.count * size).buffer)];
};
const wireOf = (r, id, e = meshOf(r, id)) => {
  const all = new Uint32Array(r._world.indexBuffer.mem.slice(e.wireFirstIndex * 4, (e.wireFirstIndex + e.wireCount) * 4).buffer);
  return Array.from({ length: all.length / 2 }, (_, i) => `${all[i * 2]}-${all[i * 2 + 1]}`).sort();
};
/** What group `k` of an object draws of its mesh. */
const sliceOf = (r, id, k) => r._world.records.find(id).subRecords[k].sliceMesh;
/** Vertices of each wireframe or line drawn by the frames that `run` renders: six for an edge. */
const ribbons = (run) => { log.calls.length = 0; run(); return log.calls.filter((c) => c.kind === 'draw' && c.pipeline?.d.label?.startsWith('ribbon-line')).map((c) => c.args[0]); };
const edgesOf = (ix) => [...new Set(ix.flatMap((_, i) => (i % 3 ? [] : [[ix[i], ix[i + 1]], [ix[i + 1], ix[i + 2]], [ix[i + 2], ix[i]]])).map(([a, b]) => `${Math.min(a, b)}-${Math.max(a, b)}`))].sort();

const NEUTRAL_MASKS = Array.from({ length: 16 }, (_, i) => (i % 4 < 2 ? 255 : 0));
for (const [how, vertices] of [['removeObject()', 70_000], ['compactMemory()', 5_000]]) {
  test(`D6: baked surface masks move with their vertices when ${how} compacts the scene`, async () => {
    const big = { positions: new Float32Array(vertices * 3).map((_, i) => i % 7), indices: new Uint32Array([0, 1, 2]) };
    const r = await open([{ id: 'big', mesh: big }, { id: 'masked', mesh: quad({ surfaceMasks: new Uint8Array(16).fill(77) }) }, { id: 'plain', mesh: quad() }]), w = r._world;
    assert.deepEqual(masks(r, 'masked'), Array(16).fill(77));
    const at = meshOf(r, 'masked').baseVertex, old = w.surfaceMasksBuffer;
    r.removeObject('big'); // compacts by itself when the slab is large and mostly empty
    if (how === 'compactMemory()') {
      assert.equal(w.surfaceMasksBuffer, old, 'too small to be compacted without being asked');
      const bytes = w.bytes, { freedBytes } = r.compactMemory();
      assert.equal(freedBytes, bytes - w.bytes, 'every byte given back is counted');
    }
    assert.notEqual(meshOf(r, 'masked').baseVertex, at, 'the masked mesh moved');
    assert.deepEqual(masks(r, 'masked'), Array(16).fill(77), 'its masks moved with it');
    assert.deepEqual(masks(r, 'plain'), NEUTRAL_MASKS);
    assert.equal(w.surfaceMasksBuffer.size, w.verts.size * 4, 'the masks have room for as many vertices as the other buffers');
    assert.ok(old.destroyed);
    r.addObject({ id: 'later', mesh: quad() });
    assert.deepEqual(masks(r, 'later'), NEUTRAL_MASKS);
    frame(r);
    assert.deepEqual(log.errors, []);
    r.dispose();
  });
}

const PLAIN = { color: Array(4).fill([255, 255, 255, 255]), uv1: Array(4).fill([0, 0]), tangent: Array(4).fill([0, 0, 0, 0]) };
const dressed = () => quad({ colors: new Uint8Array(16).map((_, i) => (i % 4 % 3 ? 0 : 255)), uvs1: new Float32Array(8).fill(0.5), tangents: new Float32Array(16).fill(1) });

test('D7: a mesh swapped in place takes nothing from the old mesh: no colours, second UV set or tangents', async () => {
  const r = await open([{ id: 'a', mesh: dressed() }]), at = meshOf(r, 'a');
  assert.deepEqual(extras(r, 'a').color[0], [255, 0, 0, 255]);
  assert.equal(r.setMesh('a', quad()), true);
  assert.equal(meshOf(r, 'a'), at, 'swapped in place');
  assert.deepEqual(extras(r, 'a'), PLAIN);
  r.dispose();
});

test('D7: a mesh that lost its colours and is set again is drawn without them', async () => {
  const mesh = dressed(), r = await open([{ id: 'a', mesh }]);
  mesh.colors = mesh.uvs1 = mesh.tangents = undefined;
  assert.equal(r.setMesh('a', mesh), true);
  assert.deepEqual(extras(r, 'a'), PLAIN);
  r.dispose();
});

test('D7: tangents that arrive with a mesh swapped in place are used by the shaders', async () => {
  const r = await open([{ id: 'a', mesh: quad() }]), loaded = await open([{ id: 'a', mesh: dressed() }]);
  r.setMesh('a', dressed());
  assert.deepEqual(extras(r, 'a'), extras(loaded, 'a'));
  assert.equal(r._world.traits, loaded._world.traits, 'the shaders of the edited scene are those of the loaded one');
  r.dispose(); loaded.dispose();
});

const morphing = (v) => quad({ morphTargets: [{ positions: new Float32Array(12).fill(v), normals: new Float32Array(12).fill(-v) }] });
const deltas = (r, id) => { const e = meshOf(r, id); return [...new Float32Array(r._world.morphBuffer.mem.slice(e.morphAt * 16, (e.morphAt + e.morphRoom) * 16).buffer)]; };
const DELTAS_OF_5 = Array(4).fill([5, 5, 5, 0, -5, -5, -5, 0]).flat();

test('D8: a mesh swapped in place brings its own morph targets', async () => {
  const r = await open([{ id: 'a', mesh: morphing(1), morphWeights: [1] }]), at = meshOf(r, 'a');
  assert.equal(deltas(r, 'a')[0], 1);
  assert.equal(r.setMesh('a', morphing(5)), true);
  assert.equal(meshOf(r, 'a'), at, 'swapped in place');
  assert.deepEqual(deltas(r, 'a'), DELTAS_OF_5);
  r.dispose();
});

test('D8: a mesh set again with new morph targets shows the new ones', async () => {
  const mesh = morphing(1), r = await open([{ id: 'a', mesh, morphWeights: [1] }]);
  mesh.morphTargets = morphing(5).morphTargets;
  assert.equal(r.setMesh('a', mesh), true);
  assert.deepEqual(deltas(r, 'a'), DELTAS_OF_5);
  r.dispose();
});

test('D8: a mesh with sparse morph targets is swapped for another with its own', async () => {
  const sparse = (v) => quad({ morphOffsets: new Uint32Array([0, 1, 2, 3, 4]), morphTargetIds: new Uint32Array(4), morphPosDeltas: new Float32Array(12).fill(v) });
  const r = await open([{ id: 'a', mesh: sparse(1), morphWeights: [1] }]);
  const firstDelta = () => { const e = meshOf(r, 'a'), at = e._csrMorphDataWordOff * 4; return [...new Float32Array(e._csrMorphBuf.mem.slice(at, at + 16).buffer)]; };
  assert.deepEqual(firstDelta(), [0, 1, 1, 1]);
  r.setMesh('a', sparse(5)); frame(r);
  assert.deepEqual(firstDelta(), [0, 5, 5, 5]);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('D8: a mesh swapped in place brings its own default morph weights', async () => {
  const weighted = (weight) => ({ ...morphing(1), morphWeights: [weight] }), r = await open([{ id: 'a', mesh: weighted(1) }]);
  const weight = () => { const at = r._world.records.find('a').morphSlot * 256; return new Float32Array(r._world.morphMeta.buffer.mem.slice(at, at + 4).buffer)[0]; };
  assert.equal(weight(), 1);
  assert.equal(r.setMesh('a', weighted(0.25)), true);
  frame(r);
  assert.equal(weight(), 0.25);
  r.dispose();
});

const WIRE = { color: '#0f0', wireframe: true };
const RED = { color: '#f00' };
for (const again of [false, true]) {
  test(`D9: a wireframe follows the triangles of a mesh ${again ? 'changed and set again' : 'swapped in place'}`, async () => {
    const mesh = quad(), r = await open([{ id: 'a', mesh, material: WIRE }]), w = r._world, e = meshOf(r, 'a');
    assert.deepEqual(wireOf(r, 'a'), edgesOf(QUAD));
    const used = w.indices.used;
    // The last one has the same six indices but only three edges.
    for (const indices of [OTHER_DIAGONAL, [0, 1, 2, 0, 1, 2], QUAD]) {
      if (again) mesh.indices = new Uint32Array(indices);
      assert.equal(r.setMesh('a', again ? mesh : quad({ indices: new Uint32Array(indices) })), true);
      assert.equal(meshOf(r, 'a'), e, 'swapped in place');
      frame(r);
      assert.deepEqual(indicesOf(r, 'a'), indices);
      assert.deepEqual(wireOf(r, 'a'), edgesOf(indices));
    }
    assert.equal(w.indices.used, used, 'the old edge lists were given back');
    assert.deepEqual(log.errors, []);
    r.dispose();
  });
}

// A mesh of the same size is swapped in place and seen at once. Another size takes a new place, which the next frame draws.
for (const [what, next, drawn] of [['new triangles', () => quad({ indices: new Uint32Array(OTHER_DIAGONAL) }), [30, 30, 30]], ['the same triangles', () => quad(), [30, 30, 30]], ['fewer triangles', () => quad({ indices: new Uint32Array([0, 1, 2]) }), [30, 18, 18]]]) {
  test(`D9: a wireframe stays on screen when a pass sets a mesh with ${what} in updateUniforms()`, async () => {
    const r = await open([{ id: 'a', mesh: quad(), material: WIRE }]); let go = false;
    r.addComputePass({ id: 'edit', stage: 'preShadow', wgsl: '@compute @workgroup_size(1) fn main() {}', dispatch() {}, updateUniforms: () => { if (go) r.setMesh('a', next()); go = false; } });
    assert.deepEqual(ribbons(() => frame(r)), [30]);
    go = true;
    for (const [i, vertices] of drawn.entries()) {
      assert.deepEqual(ribbons(() => frame(r)), [vertices], `frame ${i}`);
      if (vertices === drawn[2]) assert.deepEqual(wireOf(r, 'a'), edgesOf([...next().indices]));
    }
    assert.deepEqual(log.errors, []);
    r.dispose();
  });
}

/** Run `edit` in the middle of the next frame, as a pass that sets a mesh in updateUniforms() does. */
const during = (r, edit) => {
  let run = edit;
  r.addComputePass({ id: `edit ${Math.random()}`, stage: 'preShadow', wgsl: '@compute @workgroup_size(1) fn main() {}', dispatch() {}, updateUniforms: () => { run?.(); run = null; } });
};
/** `n` triangles of which the first `used` are there. The others are empty, so the mesh keeps its size while it fills up. */
const filling = (n, used) => ({ positions: new Float32Array(n * 9).map((_, i) => i % 7), indices: new Uint32Array(n * 3).map((_, i) => (i < used * 3 ? i : 0)) });

test('D9: the index buffer is not replaced in the middle of a frame when a wireframe gets more edges in updateUniforms()', async () => {
  const r = await open([{ id: 'a', mesh: filling(1000, 1), material: WIRE }]), w = r._world; let buffer;
  assert.deepEqual(ribbons(() => frame(r)), [4 * 6], 'three edges and the empty one');
  assert.ok(w.indices.free.every((f) => f.n < 6000), 'there is no room for the new edges');
  during(r, () => { r.setMesh('a', filling(1000, 1000)); buffer = w.indexBuffer; });
  assert.deepEqual(ribbons(() => frame(r)), [4 * 6], 'the old edges are drawn once more');
  assert.equal(w.indexBuffer, buffer, 'the buffer that this frame uses from its start');
  assert.deepEqual(ribbons(() => frame(r)), [3000 * 6]);
  assert.deepEqual(wireOf(r, 'a'), edgesOf([...filling(1000, 1000).indices]));
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('D9: new edges found in the middle of a frame do not overwrite what that frame still draws', async () => {
  const few = () => quad({ indices: new Uint32Array([0, 1, 2, 0, 1, 2]) });
  const r = await open([{ id: 'solid', mesh: twoQuads(QUAD, QUAD), material: RED }, { id: 'a', mesh: few(), material: WIRE }]), w = r._world, { firstIndex, count } = meshOf(r, 'solid');
  // The mesh taken away here is drawn until the next frame. Its place in the index buffer is free and large enough for the edges.
  during(r, () => { r.setMesh('solid', twoQuads(QUAD, QUAD, 70_001)); r.setMesh('a', quad()); });
  frame(r);
  assert.deepEqual([...new Uint32Array(w.indexBuffer.mem.buffer, firstIndex * 4, count)], [...twoQuads(QUAD, QUAD).indices]);
  frame(r);
  assert.deepEqual(wireOf(r, 'a'), edgesOf(QUAD));
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('D9: a wireframe whose mesh object grew and is set again in updateUniforms() has its new edges in that frame', async () => {
  const mesh = quad(), r = await open([{ id: 'a', mesh, material: WIRE }]);
  during(r, () => { Object.assign(mesh, { positions: new Float32Array(18), indices: new Uint32Array([...QUAD, 3, 4, 5]) }); r.setMesh('a', mesh); });
  assert.deepEqual(ribbons(() => frame(r)), [8 * 6]);
  assert.deepEqual(wireOf(r, 'a'), edgesOf([...QUAD, 3, 4, 5]));
  assert.deepEqual(log.errors, []);
  r.dispose();
});

/** Every object has the triangles and the edges of its mesh in the buffers, and no two of them share a place. */
const sound = (r, ids) => {
  const w = r._world, ranges = [];
  for (const id of ids) {
    const rec = w.records.find(id), e = rec.mesh, ix = [...e.source.indices], parts = rec.subRecords?.map((s) => s.sliceMesh) ?? [e];
    assert.deepEqual(indicesOf(r, id), ix, `triangles of ${id}`);
    if (e.indexFormat === 'uint32') ranges.push([e.firstIndex, e.count]);
    for (const x of parts) if (x.wireCount > 0) {
      const at = x.sliceStart ?? 0;
      assert.deepEqual(wireOf(r, id, x), edgesOf(ix.slice(at, at + x.count)), `edges of ${id}`);
      ranges.push([x.wireFirstIndex, x.wireCount]);
    }
  }
  ranges.sort((a, b) => a[0] - b[0]).reduce((end, [at, n]) => { assert.ok(at >= end, 'two ranges overlap'); return at + n; }, 0);
  assert.equal(w.indices.used, ranges.reduce((sum, [, n]) => sum + n, 0), 'nothing else is in use');
};
const strip = (n) => ({ positions: new Float32Array(n * 9), indices: Uint32Array.from({ length: n * 3 }, (_, i) => i) });
for (const [what, groups] of [['a wireframe', false], ['a wireframe of a material group', true]]) for (const [when, edit] of [['between two frames', (_, run) => run()], ['in updateUniforms()', during]]) {
  test(`D9: ${what} gives its edges back once when two meshes are set ${when}, the second of another size`, async () => {
    const mesh = (triangles, vertices) => (groups ? twoQuads(triangles, triangles, vertices) : quad({ positions: new Float32Array(vertices * 3), indices: new Uint32Array([...triangles, ...triangles]) }));
    const n = groups ? 70_000 : 8, r = await open([{ id: 'keep', mesh: quad(), material: WIRE }, { id: 'a', mesh: mesh(QUAD, n), ...(groups ? { groups: groupsOf(RED, WIRE) } : { material: WIRE }) }]);
    edit(r, () => { r.setMesh('a', mesh(OTHER_DIAGONAL, n)); r.setMesh('a', mesh(QUAD, n + 1)); });
    frame(r); frame(r);
    sound(r, ['keep', 'a']);
    const later = [quad(), strip(2), strip(3), quad(), strip(1), quad(), strip(4)].map((m, i) => { r.addObject({ id: `later ${i}`, mesh: m, material: WIRE }); frame(r); return `later ${i}`; });
    await settle(r);
    sound(r, ['keep', 'a', ...later]);
    assert.deepEqual(log.errors, []);
    r.dispose();
  });
}

/** Two quads that share no vertex, in a mesh so large that its indices have 32 bits from the start. */
const twoQuads = (first, second, vertices = 70_000) => ({ positions: new Float32Array(vertices * 3).map((_, i) => i % 7), indices: new Uint32Array([...first, ...second.map((v) => v + 4)]) });
const groupsOf = (...materials) => materials.map((material, k) => ({ firstIndex: k * 6, count: 6, material }));
const SECOND_QUAD = edgesOf(QUAD.map((v) => v + 4));
for (const k of [0, 1]) {
  test(`D9: the wireframe of material group ${k} follows the triangles of a mesh swapped in place`, async () => {
    const r = await open([{ id: 'a', mesh: twoQuads(QUAD, QUAD), groups: groupsOf(k ? RED : WIRE, k ? WIRE : RED) }]), e = meshOf(r, 'a');
    for (const triangles of [OTHER_DIAGONAL, QUAD]) {
      assert.equal(r.setMesh('a', twoQuads(triangles, triangles)), true);
      assert.equal(meshOf(r, 'a'), e, 'swapped in place');
      frame(r);
      assert.deepEqual(wireOf(r, 'a', sliceOf(r, 'a', k)), edgesOf(triangles.map((v) => v + k * 4)));
    }
    assert.deepEqual(log.errors, []);
    r.dispose();
  });
}

for (const material of [RED, WIRE]) {
  test(`D9: a mesh whose positions change every frame uploads nothing but its vertices, drawn ${material.wireframe ? 'as a wireframe' : 'solid'}`, async () => {
    const mesh = quad(), r = await open([{ id: 'a', mesh, material }]), w = r._world, { queue } = r.device, write = queue.writeBuffer;
    r.setMesh('a', mesh); frame(r); // the first time finds out what the mesh is
    const names = new Map(['vertexBuffer', 'extraBuffer', 'indexBuffer', 'indexBuffer16'].map((n) => [w[n], n])), written = [];
    queue.writeBuffer = function (b, ...rest) { if (names.has(b)) written.push(names.get(b)); return write.call(this, b, ...rest); };
    for (let i = 0; i < 3; i++) { mesh.positions[0] = -i; r.setMesh('a', mesh); frame(r); }
    assert.deepEqual(written, Array(3).fill('vertexBuffer'));
    // An index array that is edited where it is must still be noticed.
    mesh.indices.set(OTHER_DIAGONAL); r.setMesh('a', mesh); frame(r);
    assert.deepEqual(indicesOf(r, 'a'), OTHER_DIAGONAL);
    if (material === WIRE) assert.deepEqual(wireOf(r, 'a'), edgesOf(OTHER_DIAGONAL));
    r.dispose();
  });
}

const SEPARATE = 1024;
/** Quads that share no vertex, in the given order. */
const quadsIn = (order) => order.flatMap((q) => QUAD.map((v) => q * 4 + v));
const IN_ORDER = Array.from({ length: SEPARATE }, (_, q) => q), HALVES_SWAPPED = IN_ORDER.map((q) => (q + SEPARATE / 2) % SEPARATE);
const shifted = (ix) => { const all = new Uint32Array(ix.length + 1); all.set(ix, 1); return all.subarray(1); };
for (const [name, make, first = 0] of [['Uint32Array', (ix) => new Uint32Array(ix)], ['Uint32Array that starts at an odd place', shifted], ['Uint16Array', (ix) => new Uint16Array(ix)], ['Uint16Array with large numbers', (ix) => new Uint16Array(ix), 32_000], ['plain array', (ix) => [...ix]]]) {
  test(`D9: every change of the triangles is seen, and only a change: ${name}`, async () => {
    const from = (order) => make(quadsIn(order).map((v) => v + first)), positions = new Float32Array((first + SEPARATE * 4) * 3).map((_, i) => i % 7);
    const r = await open([{ id: 'a', mesh: { positions, indices: from(IN_ORDER) } }]), w = r._world, { queue } = r.device, write = queue.writeBuffer;
    r.setMesh('a', { positions, indices: from(IN_ORDER) });
    let uploads = 0;
    queue.writeBuffer = function (b, ...rest) { if (b === w.indexBuffer || b === w.indexBuffer16) uploads++; return write.call(this, b, ...rest); };
    const last = from(HALVES_SWAPPED); last[last.length - 1]--;
    for (const [what, indices, changed] of [['nothing', from(IN_ORDER), 0], ['two halves change places', from(HALVES_SWAPPED), 1], ['nothing', from(HALVES_SWAPPED), 0], ['the last index', last, 1], ['back', from(IN_ORDER), 1]]) {
      uploads = 0;
      assert.equal(r.setMesh('a', { positions, indices }), true);
      assert.deepEqual(indicesOf(r, 'a'), [...indices], what);
      assert.equal(uploads, changed, what);
    }
    r.dispose();
  });
}

for (const Indices of [Uint32Array, Uint16Array]) {
  test(`D9: a mesh is set again after one whose index array was too short: ${Indices.name}`, async () => {
    const mesh = (indices) => quad({ indices: new Indices(indices), indexCount: 6 }), r = await open([{ id: 'a', mesh: mesh(QUAD) }]);
    r.setMesh('a', mesh(QUAD)); r.setMesh('a', mesh(QUAD.slice(0, 3))); frame(r);
    r.setMesh('a', mesh(QUAD)); frame(r);
    assert.deepEqual(indicesOf(r, 'a'), QUAD);
    r.dispose();
  });
}

test('D9: a mesh with an odd number of indices, and one that loses its indices, are drawn with the triangles they have', async () => {
  const r = await open([{ id: 'a', mesh: quad({ indices: new Uint32Array([0, 1, 2]) }) }]);
  for (const indices of [[0, 1, 3], [0, 1, 2], [1, 2, 3]]) { r.setMesh('a', quad({ indices: new Uint32Array(indices) })); assert.deepEqual(indicesOf(r, 'a'), indices); }
  const positions = new Float32Array(9), other = await open([{ id: 'a', mesh: { positions, indices: new Uint32Array([2, 1, 0]) }, material: WIRE }]);
  for (const indices of [new Uint32Array([2, 0, 1]), undefined, new Uint32Array([1, 2, 0]), undefined]) { other.setMesh('a', { positions, indices }); assert.deepEqual(indicesOf(other, 'a'), [...(indices ?? [0, 1, 2])]); }
  r.dispose(); other.dispose();
});

test('D9: a mesh set again has the vertices and the bounds it would have been loaded with', async () => {
  const n = 2500, floats = (k, seed) => new Float32Array(n * k).map((_, i) => Math.sin(i * seed) * 9), indices = new Uint32Array([0, 1, 2]);
  const holes = floats(3, 0.7); holes[5] = NaN; holes[4000] = Infinity;
  const meshes = [
    { positions: floats(3, 0.3), indices },
    { positions: floats(3, 0.5), normals: floats(3, 1.1), uvs: floats(2, 1.3), attributes: floats(4, 1.7), indices },
    { positions: holes, sizes: floats(1, 1.9), indices },
    { positions: new Float32Array(n * 3).fill(NaN), indices },
    { positions: [...floats(3, 0.9), 500, 0, 0], vertexCount: n, indices },
  ];
  const r = await open([{ id: 'a', mesh: { positions: floats(3, 0.2), indices } }]), e = meshOf(r, 'a');
  for (const mesh of meshes) {
    const loaded = await open([{ id: 'a', mesh }]);
    assert.equal(r.setMesh('a', { ...mesh }), true);
    assert.equal(meshOf(r, 'a'), e, 'swapped in place');
    assert.deepEqual(vertexBytes(r, r._world.vertexBuffer, 'a', 48), vertexBytes(loaded, loaded._world.vertexBuffer, 'a', 48));
    assert.deepEqual(e.bounds, meshOf(loaded, 'a').bounds);
    loaded.dispose();
  }
  r.dispose();
});

test('Extra: a material group is drawn as a wireframe, loaded that way or changed later', async () => {
  const small = () => twoQuads(QUAD, QUAD, 8);
  const loaded = await open([{ id: 'a', mesh: small(), groups: groupsOf(RED, WIRE) }]);
  const live = await open([{ id: 'a', mesh: small(), groups: groupsOf(RED, { ...RED, id: 'second' }) }]);
  assert.equal(live.updateMaterial('second', { wireframe: true }), true);
  await settle(live);
  for (const r of [loaded, live]) {
    assert.deepEqual(ribbons(() => frame(r)), [30]);
    assert.deepEqual(wireOf(r, 'a', sliceOf(r, 'a', 1)), SECOND_QUAD);
    r.dispose();
  }
  assert.deepEqual(log.errors, []);
});

test('Extra: the wireframe of a material group has the edges of that group alone, also when another object draws the whole mesh', async () => {
  const mesh = twoQuads(QUAD, QUAD);
  const r = await open([{ id: 'whole', mesh, material: WIRE }, { id: 'a', mesh, groups: groupsOf(RED, WIRE) }]);
  assert.deepEqual(ribbons(() => frame(r)).sort(), [30, 60]);
  assert.deepEqual(wireOf(r, 'whole'), edgesOf([...mesh.indices]));
  assert.deepEqual(wireOf(r, 'a', sliceOf(r, 'a', 1)), SECOND_QUAD);
  r.dispose();
});

test('Extra: the edges of a material group move when the scene is compacted and are given back with its mesh', async () => {
  const r = await open([{ id: 'big', mesh: { positions: new Float32Array(210_000), indices: new Uint32Array(60_000) } }, { id: 'keep', mesh: quad(), material: WIRE }]), w = r._world, used = w.indices.used;
  r.addObject({ id: 'a', mesh: twoQuads(QUAD, QUAD), groups: groupsOf(RED, WIRE) });
  frame(r);
  const at = sliceOf(r, 'a', 1).wireFirstIndex;
  r.removeObject('big'); r.compactMemory();
  assert.notEqual(sliceOf(r, 'a', 1).wireFirstIndex, at, 'the edges moved');
  assert.deepEqual(wireOf(r, 'a', sliceOf(r, 'a', 1)), SECOND_QUAD);
  assert.deepEqual(ribbons(() => frame(r)), [30, 30]);
  r.removeObject('a');
  assert.equal(w.indices.used, used - 60_000, 'nothing of the group is left in the index buffer');
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('Extra: the edges of a material group are given back when no object draws that group, although the mesh stays', async () => {
  const mesh = strip(100), r = await open([{ id: 'whole', mesh, material: RED }]), w = r._world, part = (id, triangles) => ({ id, mesh, groups: [{ firstIndex: 0, count: triangles * 3, material: WIRE }] });
  r.addObject(part('first', 100)); frame(r); r.removeObject('first'); // moves the triangles of the mesh to the 32-bit buffer
  const { used } = w.indices;
  for (let n = 1; n <= 100; n++) { r.addObject(part('growing', n)); frame(r); assert.equal(w.indices.used, used + n * 6); r.removeObject('growing'); }
  assert.equal(w.indices.used, used);
  assert.equal(meshOf(r, 'whole').slices.size, 0);
  // Two objects share the edges. They go with the second one.
  r.addObject(part('one', 5)); r.addObject(part('two', 5)); frame(r); await settle(r);
  assert.equal(sliceOf(r, 'one', 0), sliceOf(r, 'two', 0));
  r.removeObject('one');
  assert.deepEqual(ribbons(() => frame(r)), [15 * 6]);
  assert.deepEqual(wireOf(r, 'two', sliceOf(r, 'two', 0)), edgesOf([...mesh.indices.slice(0, 15)]));
  // The same group, drawn again before a frame has seen that it was gone.
  r.removeObject('two'); r.addObject(part('three', 5));
  assert.deepEqual(ribbons(() => frame(r)), [15 * 6]);
  r.setMesh('three', quad()); frame(r);
  assert.equal(w.indices.used, used + 6 + 5 * 2, 'only the triangles of the new mesh and its five edges');
  r.removeObject('three');
  assert.equal(w.indices.used, used);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('Extra: an object with material groups that gets a mesh of another size draws that mesh', async () => {
  const r = await open([{ id: 'a', mesh: twoQuads(QUAD, QUAD), groups: groupsOf(RED, WIRE) }]), next = twoQuads(OTHER_DIAGONAL, OTHER_DIAGONAL, 70_001);
  r.setMesh('a', next); frame(r);
  const w = r._world, e = meshOf(r, 'a');
  assert.equal(e.source, next);
  for (const [list, k] of [['main', 0], ['lines', 1]]) assert.deepEqual(w.lists[list].map((it) => [it.mesh.baseVertex, it.mesh.firstIndex]), [[e.baseVertex, e.firstIndex + k * 6]]);
  assert.deepEqual(wireOf(r, 'a', sliceOf(r, 'a', 1)), edgesOf(OTHER_DIAGONAL.map((v) => v + 4)));
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('Extra: a material group that lies past the end of the triangles has no edges', async () => {
  const mesh = twoQuads(QUAD, QUAD), r = await open([{ id: 'a', mesh, groups: groupsOf(RED, WIRE) }]), { used } = r._world.indices;
  for (const [indices, edges] of [[[...QUAD, 4, 5, 6], ['4-5', '4-6', '5-6']], [QUAD, []], [[0, 1, 2], []]]) {
    mesh.indices = new Uint32Array(indices); r.setMesh('a', mesh);
    // Without the check every index read there is undefined, no edge is like another, and the search for them takes seconds in a large mesh.
    assert.deepEqual(ribbons(() => frame(r)), edges.length ? [edges.length * 6] : []);
    assert.deepEqual(sliceOf(r, 'a', 1).wireCount ? wireOf(r, 'a', sliceOf(r, 'a', 1)) : [], edges);
    assert.equal(r._world.indices.used, indices.length + edges.length * 2);
  }
  mesh.indices = twoQuads(QUAD, QUAD).indices; r.setMesh('a', mesh); frame(r);
  assert.equal(r._world.indices.used, used);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('Extra: a wrong index in a mesh swapped in place is reported', async (t) => {
  const r = await open([{ id: 'a', mesh: quad() }]), warn = t.mock.method(console, 'warn', () => {});
  r.setMesh('a', quad({ indices: new Uint32Array([0, 1, 2, 0, 2, 97]) }));
  assert.equal(warn.mock.calls.filter((c) => /97/.test(c.arguments.join(' '))).length, 1);
  r.dispose();
});

for (const [how, grow] of [['setMesh()', (r, positions) => r.setMesh('a', quad({ positions }))], ['updateMeshVertices()', (r, positions) => r.updateMeshVertices('a', { positions })]]) {
  test(`Extra: the material groups of a mesh that grew by ${how} have its new bounds`, async () => {
    const r = await open([{ id: 'a', mesh: quad(), groups: [{ firstIndex: 0, count: 3, material: RED }, { firstIndex: 3, count: 3, material: RED }] }]), rec = r._world.records.find('a');
    grow(r, quad().positions.map((v) => v * 100));
    assert.deepEqual([...rec.center], [50, 50, 0]);
    for (const sub of rec.subRecords) { assert.deepEqual([...sub.center], [50, 50, 0]); assert.equal(sub.radius, rec.radius); }
    r.dispose();
  });
}

test('Extra: joints given to or taken from a mesh that is set again are used', async () => {
  const mesh = quad(), r = await open([{ id: 'a', mesh }]);
  Object.assign(mesh, { joints: new Uint16Array(16), weights: new Float32Array(16).fill(0.25) });
  r.setMesh('a', mesh); frame(r);
  assert.equal(meshOf(r, 'a').deforms, true);
  const at = meshOf(r, 'a').baseVertex * 24;
  assert.deepEqual([...new Float32Array(r._world.skinBuffer.mem.slice(at + 8, at + 24).buffer)], [0.25, 0.25, 0.25, 0.25]);
  delete mesh.joints; delete mesh.weights;
  r.setMesh('a', mesh); frame(r);
  assert.equal(meshOf(r, 'a').deforms, false);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('Extra: tangents that arrive with updateMeshVertices() are used by the shaders', async () => {
  const tangents = () => new Float32Array(16).fill(1), r = await open([{ id: 'a', mesh: quad() }]), loaded = await open([{ id: 'a', mesh: quad({ tangents: tangents() }) }]);
  r.updateMeshVertices('a', { tangents: tangents() });
  assert.deepEqual(extras(r, 'a'), extras(loaded, 'a'));
  assert.equal(r._world.traits, loaded._world.traits, 'the shaders of the edited scene are those of the loaded one');
  r.dispose(); loaded.dispose();
});

/** The fake device runs no compute shaders. This stands in for the one that counts which copies of a scatter layer are in view: all of them. */
const countCopies = (r) => {
  const { device } = r, make = device.createCommandEncoder;
  device.createCommandEncoder = (d) => {
    const enc = make.call(device, d), begin = enc.beginComputePass, finish = enc.finish; let counted = null;
    enc.beginComputePass = (p) => { if (p?.label === 'scatter-cull') counted = r._world.scatter; return begin.call(enc, p); };
    enc.finish = () => { const cmd = finish.call(enc); if (counted) cmd.ops.push(() => { for (const s of counted) new Uint32Array(s.draw.mem.buffer)[1] = s.count; }); return cmd; };
    return enc;
  };
};
for (const [how, edit, leftOut] of [
  ['an object with that mesh becomes a wireframe', (r) => r.updateMaterial('a', { wireframe: true })],
  ['a wireframe with that mesh is added', (r) => r.addObject({ id: 'marker', mesh: r._world.records.find('a').mesh.source, material: WIRE })],
  ['a wireframe with that mesh first appears in a picture without the layer', (r) => r.updateMaterial('a', { wireframe: true }), true],
  ['the scene is compacted', (r) => { r.addObject({ id: 'big', mesh: { positions: new Float32Array(30_000), indices: new Uint32Array(3) } }); frame(r); r.removeObject('big'); assert.equal(r.compactMemory().compacted, true); }],
]) {
  test(`Extra: a scatter layer is still drawn, with the camera standing still, after ${how}`, async () => {
    const mesh = quad(), r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false });
    await r.init(canvas()); countCopies(r);
    await r.setScene({ objects: [{ id: 'first', mesh: quad() }, { id: 'a', mesh, material: { ...RED } }], scatterLayers: [{ id: 's', mesh, records: new ArrayBuffer(96), count: 3 }] });
    await settle(r);
    const [s] = r._world.scatter, drawn = () => [...new Uint32Array(s.draw.mem.slice(0, 20).buffer)];
    assert.deepEqual(drawn(), [6, 3, 6, 4, 0], 'three copies, after the first quad in the 16-bit buffer');
    edit(r);
    if (leftOut) await r.renderToTexture(CAMERA, 0, { width: 64, height: 64, excludeIds: ['s'] });
    await settle(r);
    assert.deepEqual(drawn(), [6, 3, s.mesh.firstIndex, s.mesh.baseVertex, 0]);
    assert.deepEqual(log.errors, []);
    r.dispose();
  });
}

test('Extra: a morphing mesh finds its targets after the scene was compacted', async () => {
  const n = 70_000, r = await open([{ id: 'big', mesh: { positions: new Float32Array(n * 3), indices: new Uint32Array([0, 1, 2]), morphTargets: [{ positions: new Float32Array(n * 3) }] } }, { id: 'a', mesh: morphing(5), morphWeights: [1] }]), w = r._world, rec = w.records.find('a');
  const described = () => { const u = new Uint32Array(w.morphMeta.buffer.mem.slice(rec.morphSlot * 256, rec.morphSlot * 256 + 256).buffer); return [u[17], u[19]]; };
  assert.deepEqual(described(), [n, n * 2]);
  r.removeObject('big'); // compacts by itself
  frame(r);
  assert.deepEqual([rec.mesh.baseVertex, rec.mesh.morphAt], [0, 0], 'the mesh moved to the front');
  assert.deepEqual(described(), [0, 0]);
  assert.deepEqual(deltas(r, 'a'), DELTAS_OF_5);
  r.dispose();
});

test('D10: a wireframe that needs a larger index buffer does not break the frame it first appears in', async () => {
  const r = await open([{ id: 'small', mesh: quad(), material: WIRE }]), w = r._world;
  // Its triangles fit in the 16-bit buffer or after one growth; its edges need another.
  r.addObject({ id: 'large', mesh: geom.sphere(1, 40, 30), material: WIRE });
  log.calls.length = 0;
  frame(r);
  assert.deepEqual(log.errors, []);
  const ribbons = log.calls.filter((c) => c.kind === 'draw' && c.pipeline?.d.label?.startsWith('ribbon-line'));
  assert.equal(ribbons.length, 2, 'both wireframes are drawn');
  for (const c of ribbons) assert.equal(c.groups[1].entries.find((x) => x.binding === 2).resource.buffer, w.indexBuffer, 'from the index buffer the scene keeps');
  assert.deepEqual(wireOf(r, 'small'), edgesOf(QUAD));
  r.dispose();
});

test('D10: a line whose material asks for a wireframe is drawn as the line it is', async () => {
  const r = await open([{ id: 'a', mesh: { positions: new Float32Array(12).map((_, i) => i), indices: new Uint32Array([0, 1, 1, 2, 2, 3]), topology: 'line-list' }, material: WIRE }]);
  log.calls.length = 0;
  frame(r);
  const ribbons = log.calls.filter((c) => c.kind === 'draw' && c.pipeline?.d.label?.startsWith('ribbon-line'));
  assert.deepEqual(ribbons.map((c) => c.args[0]), [3 * 6], 'three segments of six vertices');
  r.dispose();
});
