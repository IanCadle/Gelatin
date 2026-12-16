import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createScene, stablePickId } from '../src/core/index.mjs';
import { defineMaterial } from '../src/field/public.mjs';
import { samplePathFrames, sphere } from '../src/geom/shapes.mjs';
import { buildTrimeshBVH, closestPoint, raycast, refitTrimeshBVH } from '../src/sim/index.mjs';
import { mountViewer } from '../src/viewer/index.mjs';
import { analyzeCoverage, renderSoftware, SoftwareRenderer } from '../src/viewer/software.mjs';

test('NOTICE credits CRC-32, MurmurHash3 fmix, post-shaders.mjs, and Section 8 SSSS/strands papers', () => {
  const notice = readFileSync(new URL('../NOTICE', import.meta.url), 'utf8');
  assert.ok(!notice.includes('src/gpu/shaders-post.mjs'), 'stale shaders-post.mjs path must be removed');
  assert.ok(notice.includes('src/gpu/post-shaders.mjs'), 'post-shaders.mjs must be cited');
  assert.ok(notice.includes('CRC-32') && notice.includes('src/bake/format.mjs'), 'IEEE 802.3 CRC-32 must be credited for format.mjs');
  for (const c of ['0x85ebca6b', '0xc2b2ae35', '0x27d4eb2f']) {
    assert.ok(notice.includes(c), `MurmurHash3 fmix constant ${c} must be credited`);
  }
  assert.ok(notice.includes('8.') && notice.includes('src/gpu/ssss.mjs') && notice.includes('Jimenez'), 'Section 8 must credit Jimenez SSSS');
  assert.ok(notice.includes('Marschner') && notice.includes("d'Eon") && notice.includes('Zinke'), 'Section 8 must credit Marschner/dEon/Zinke hair shading');
  assert.ok(notice.includes('Enderton') && notice.includes('Interleaved Gradient Noise'), 'Section 8 must credit Enderton stochastic transparency + IGN');
  assert.ok(notice.includes('Kim') && notice.includes('Yuksel') && notice.includes('Deep Opacity Maps') && notice.includes('src/gpu/strands.mjs'), 'Section 8 must credit Deep Opacity Maps for strands.mjs');
});

test('refitTrimeshBVH preserves topology in-place with zero array replacements and matches fresh rebuild', () => {
  const mesh = sphere(1.0, 20, 12);
  const bindPos = new Float32Array(mesh.positions);
  const bindSnapshot = new Float32Array(bindPos);
  const bvh = buildTrimeshBVH(bindPos, mesh.indices);

  const origMin = bvh.bvhMin;
  const origMax = bvh.bvhMax;
  const origLeft = bvh.bvhLeft;
  const origRight = bvh.bvhRight;
  const origOrder = bvh.triOrder;
  const leftCopy = Int32Array.from(origLeft);
  const rightCopy = Int32Array.from(origRight);
  const orderCopy = Uint32Array.from(origOrder);
  const origNodeCount = bvh.nodeCount;
  const origTriCount = bvh.triCount;

  // Non-uniform squash, twist, and translation into a new deformed buffer.
  const deformed = new Float32Array(bindPos.length);
  for (let i = 0; i < bindPos.length; i += 3) {
    const x = bindPos[i], y = bindPos[i + 1], z = bindPos[i + 2];
    const ang = y * 0.7;
    const c = Math.cos(ang), s = Math.sin(ang);
    deformed[i] = (x * c - z * s) * 1.4 + 2.5;
    deformed[i + 1] = y * 0.65 - 1.2;
    deformed[i + 2] = (x * s + z * c) * 0.85 + 0.4;
  }

  const ret = refitTrimeshBVH(bvh, deformed);
  assert.equal(ret, bvh);
  assert.equal(bvh.bvhMin, origMin, 'bvhMin TypedArray must be reused in-place');
  assert.equal(bvh.bvhMax, origMax, 'bvhMax TypedArray must be reused in-place');
  assert.equal(bvh.bvhLeft, origLeft, 'bvhLeft TypedArray must be reused in-place');
  assert.equal(bvh.bvhRight, origRight, 'bvhRight TypedArray must be reused in-place');
  assert.equal(bvh.triOrder, origOrder, 'triOrder TypedArray must be reused in-place');
  assert.equal(bvh.nodeCount, origNodeCount);
  assert.equal(bvh.triCount, origTriCount);
  assert.deepEqual(bvh.bvhLeft, leftCopy);
  assert.deepEqual(bvh.bvhRight, rightCopy);
  assert.deepEqual(bvh.triOrder, orderCopy);
  assert.deepEqual(bindPos, bindSnapshot, 'original bind-pose positions must not be mutated');

  const fresh = buildTrimeshBVH(deformed, mesh.indices);
  for (let i = 0; i < 40; i++) {
    const a = i * 0.37;
    const origin = [2.5 + Math.cos(a) * 3.5, -1.2 + Math.sin(a * 1.3) * 2.2, 0.4 + Math.sin(a) * 3.5];
    const dir = [2.5 - origin[0], -1.2 - origin[1], 0.4 - origin[2]];
    const hRefit = raycast(bvh, origin, dir, 20);
    const hFresh = raycast(fresh, origin, dir, 20);
    assert.equal(hRefit.hit, hFresh.hit, `ray ${i} hit parity`);
    if (hRefit.hit) {
      assert.ok(Math.abs(hRefit.distance - hFresh.distance) < 1e-5, `ray ${i} distance parity`);
      for (let k = 0; k < 3; k++) {
        assert.ok(Math.abs(hRefit.point[k] - hFresh.point[k]) < 1e-5, `ray ${i} point[${k}] parity`);
      }
    }

    const q = [2.5 + Math.sin(a * 1.7) * 2.1, -1.2 + Math.cos(a * 0.9) * 1.8, 0.4 + Math.cos(a * 1.1) * 2.1];
    const cpRefit = closestPoint(bvh, q);
    const cpFresh = closestPoint(fresh, q);
    assert.ok(cpRefit && cpFresh);
    assert.ok(Math.abs(cpRefit.distance - cpFresh.distance) < 1e-5, `closestPoint ${i} distance parity`);
    for (let k = 0; k < 3; k++) {
      assert.ok(Math.abs(cpRefit.point[k] - cpFresh.point[k]) < 1e-5, `closestPoint ${i} point[${k}] parity`);
    }
  }

  // In-place refit without passing a second argument after mutating bvh.positions directly.
  for (let i = 0; i < deformed.length; i += 3) deformed[i + 1] += 3.0;
  refitTrimeshBVH(bvh);
  const fresh2 = buildTrimeshBVH(deformed, mesh.indices);
  const cp1 = closestPoint(bvh, [2.5, 4.0, 0.4]);
  const cp2 = closestPoint(fresh2, [2.5, 4.0, 0.4]);
  assert.ok(Math.abs(cp1.distance - cp2.distance) < 1e-5);

  assert.throws(() => refitTrimeshBVH(null), TypeError);
  assert.throws(() => refitTrimeshBVH(bvh, new Float32Array(3)), RangeError);
});

test('closestPoint(bvh, point, out) reuses caller scratch buffers with exact parity', () => {
  const mesh = sphere(1.2, 16, 10);
  const bvh = buildTrimeshBVH(mesh.positions, mesh.indices);

  const ptBuf = new Float32Array(3);
  const nrmBuf = new Float32Array(3);
  const baryBuf = new Float32Array(3);
  const out = { point: ptBuf, normal: nrmBuf, barycentric: baryBuf };

  for (let i = 0; i < 200; i++) {
    const a = i * 0.21;
    const q = [Math.cos(a) * 2.4, Math.sin(a * 1.4) * 1.9, Math.sin(a * 0.7) * 2.3];
    const ref = closestPoint(bvh, q);
    const res = closestPoint(bvh, q, out);
    assert.equal(res, out);
    assert.equal(out.point, ptBuf, 'out.point buffer must be reused without reallocation');
    assert.equal(out.normal, nrmBuf, 'out.normal buffer must be reused without reallocation');
    assert.equal(out.barycentric, baryBuf, 'out.barycentric buffer must be reused without reallocation');
    assert.equal(out.dist, out.distance);
    assert.equal(out.triIndex, ref.triIndex);
    assert.ok(Math.abs(out.dist - ref.distance) < 1e-6);
    assert.ok(Math.abs(out.u - ref.barycentric[1]) < 1e-6);
    assert.ok(Math.abs(out.v - ref.barycentric[2]) < 1e-6);
    for (let k = 0; k < 3; k++) {
      assert.ok(Math.abs(out.point[k] - ref.point[k]) < 1e-5);
      assert.ok(Math.abs(out.normal[k] - ref.normal[k]) < 1e-5);
      assert.ok(Math.abs(out.barycentric[k] - ref.barycentric[k]) < 1e-5);
    }
  }

  // Empty scratch object auto-allocates Float32Array(3) once and reuses across calls.
  const lazy = {};
  const r1 = closestPoint(bvh, [2, 0, 0], lazy);
  assert.equal(r1, lazy);
  assert.ok(lazy.point instanceof Float32Array && lazy.point.length === 3);
  assert.ok(lazy.normal instanceof Float32Array && lazy.normal.length === 3);
  const pRef = lazy.point, nRef = lazy.normal;
  closestPoint(bvh, [0, 2, 0], lazy);
  assert.equal(lazy.point, pRef);
  assert.equal(lazy.normal, nRef);
});

test('samplePathFrames runtime shape matches types/geom.d.ts SamplePathFramesOptions & SamplePathFramesResult', () => {
  const path = [[0, 0, 0], [1, 0.5, 0], [2, 0.2, 1], [3, 0, 2]];
  const frames = samplePathFrames(path, { closed: false, smooth: true, subdivisions: 4, alpha: 0.5, up: [0, 1, 0] });
  assert.ok(Array.isArray(frames.positions) && frames.positions.length > path.length);
  assert.equal(frames.tangents.length, frames.positions.length);
  assert.equal(frames.normals.length, frames.positions.length);
  assert.equal(frames.binormals.length, frames.positions.length);
  assert.ok(frames.arcLengths instanceof Float64Array);
  assert.equal(frames.arcLengths.length, frames.positions.length);
  assert.equal(frames.arcLengths[0], 0);
  for (let i = 1; i < frames.arcLengths.length; i++) {
    assert.ok(frames.arcLengths[i] >= frames.arcLengths[i - 1], 'arcLengths must be monotonic');
  }
  const geomDts = readFileSync(new URL('../types/geom.d.ts', import.meta.url), 'utf8');
  assert.ok(geomDts.includes('export interface SamplePathFramesResult'));
  assert.ok(geomDts.includes('arcLengths: Float64Array;'));
  assert.ok(geomDts.includes('up?: Vec3Input | null;'));
  assert.ok(geomDts.includes('alpha?: number;'));
  assert.ok(geomDts.includes('samplePathFrames(pathPoints3D: readonly Vec3Input[], opts?: SamplePathFramesOptions): SamplePathFramesResult;'));
});

test('mountViewer forwards setPreSkin, setTAAU, resetHistory, and strand methods cleanly', async () => {
  const fakeCanvas = {
    width: 120,
    height: 80,
    style: {},
    setAttribute() {},
    addEventListener() {},
    removeEventListener() {},
    getContext(kind) { return kind === '2d' ? { putImageData() {}, drawImage() {} } : null; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 120, height: 80 }; },
    replaceWith() {},
    remove() {},
  };
  const fakeHost = {
    clientWidth: 120,
    clientHeight: 80,
    getBoundingClientRect() { return { left: 0, top: 0, width: 120, height: 80 }; },
    append() {},
    appendChild() {},
    querySelector() { return null; },
  };
  const prevDoc = globalThis.document;
  const prevImgData = globalThis.ImageData;
  if (typeof globalThis.ImageData === 'undefined') {
    globalThis.ImageData = class ImageData { constructor(data, width, height) { this.data = data; this.width = width; this.height = height; } };
  }
  globalThis.document = {
    hidden: false,
    createElement() { return fakeCanvas; },
    addEventListener() {},
    removeEventListener() {},
  };
  let viewer = null;
  try {
    viewer = await mountViewer(fakeHost, { objects: [{ id: 'ball', mesh: sphere(0.5, 8, 6), material: { color: '#c44' } }] }, { preferredBackend: 'software', continuous: false });
    // Graceful degradation on fallback backends.
    assert.equal(await viewer.setPreSkin(true), null);
    assert.equal(await viewer.setTAAU(true, { preset: 'quality' }), null);
    assert.doesNotThrow(() => viewer.resetHistory('ball'));
    assert.equal(await viewer.addStrands('hair', { count: 4 }), null);
    assert.equal(viewer.updateStrands('hair', { color: '#221100' }), false);
    assert.equal(viewer.removeStrands('hair'), false);
    assert.equal(viewer.setStrandBuffers('hair', new Float32Array(12)), false);

    // Verify exact forwarding when underlying WebGPU renderer implements the hooks.
    const calls = [];
    const r = viewer.renderer;
    r.setPreSkin = async (on) => { calls.push(['setPreSkin', on]); return { enabled: Boolean(on) }; };
    r.setTAAU = async (a, b) => { calls.push(['setTAAU', a, b]); return a; };
    r.resetHistory = (id) => { calls.push(['resetHistory', id]); };
    r.addStrands = async (id, desc) => { calls.push(['addStrands', id, desc]); return { id }; };
    r.updateStrands = (id, patch) => { calls.push(['updateStrands', id, patch]); return true; };
    r.removeStrands = (id) => { calls.push(['removeStrands', id]); return true; };
    r.setStrandBuffers = (id, cur, prev) => { calls.push(['setStrandBuffers', id, cur, prev]); return true; };

    const curBuf = { label: 'cur' }, prevBuf = { label: 'prev' };
    assert.deepEqual(await viewer.setPreSkin(true), { enabled: true });
    assert.deepEqual(await viewer.setTAAU(true, { preset: 'quality' }), { enabled: true, preset: 'quality' });
    assert.equal(await viewer.setTAAU(false), false);
    viewer.resetHistory('ball');
    assert.deepEqual(await viewer.addStrands('hair', { strands: 64 }), { id: 'hair' });
    assert.equal(viewer.updateStrands('hair', { roughness: 0.35 }), true);
    assert.equal(viewer.setStrandBuffers('hair', curBuf, prevBuf), true);
    assert.equal(viewer.removeStrands('hair'), true);

    assert.equal(calls.length, 8);
    assert.deepEqual(calls[0], ['setPreSkin', true]);
    assert.deepEqual(calls[1], ['setTAAU', { enabled: true, preset: 'quality' }, { preset: 'quality' }]);
    assert.deepEqual(calls[2], ['setTAAU', false, undefined]);
    assert.deepEqual(calls[3], ['resetHistory', 'ball']);
    assert.deepEqual(calls[4], ['addStrands', 'hair', { strands: 64 }]);
    assert.deepEqual(calls[5], ['updateStrands', 'hair', { roughness: 0.35 }]);
    assert.deepEqual(calls[6], ['setStrandBuffers', 'hair', curBuf, prevBuf]);
    assert.deepEqual(calls[7], ['removeStrands', 'hair']);
  } finally {
    viewer?.dispose();
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
    if (prevImgData === undefined) delete globalThis.ImageData;
    else globalThis.ImageData = prevImgData;
  }
});

test('renderSoftware and SoftwareRenderer honour MeshData.groups materials and distinct per-group pickIds', async () => {
  // Single vertex/index slab containing two side-by-side quads facing +Z.
  const positions = new Float32Array([
    // Left quad (x in [-1.4, -0.1])
    -1.4, -0.8, 0,  -0.1, -0.8, 0,  -0.1, 0.8, 0,  -1.4, 0.8, 0,
    // Right quad (x in [0.1, 1.4])
     0.1, -0.8, 0,   1.4, -0.8, 0,   1.4, 0.8, 0,   0.1, 0.8, 0,
  ]);
  const normals = new Float32Array([
    0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
    0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
  ]);
  const indices = new Uint32Array([
    0, 1, 2,  0, 2, 3,
    4, 5, 6,  4, 6, 7,
  ]);
  const mesh = {
    positions,
    normals,
    indices,
    groups: [
      { firstIndex: 0, count: 6, materialIndex: 0, id: 'slab_left' },
      { firstIndex: 6, count: 6, materialIndex: 1, id: 'slab_right', pickId: 7777 },
    ],
  };

  const redMat = { id: 'red_m', color: '#ee1818', roughness: 0.7 };
  const blueMat = { id: 'blue_m', color: '#1830ee', roughness: 0.7 };
  const scene = {
    materials: [redMat, blueMat],
    objects: [{ id: 'combined_slab', mesh, material: [redMat, blueMat] }],
  };
  const cam = { eye: [0, 0, 3.6], target: [0, 0, 0], fovY: Math.PI / 3 };

  const frame = renderSoftware(scene, cam, { width: 120, height: 80 });
  const leftX = 46, rightX = 74, midY = 40;
  const lOff = (midY * frame.width + leftX) * 4;
  const rOff = (midY * frame.width + rightX) * 4;

  // Left half must render red; right half must render blue.
  assert.ok(frame.rgba[lOff] > frame.rgba[lOff + 2] + 60, `left group should be red, got rgba=[${frame.rgba.slice(lOff, lOff + 3)}]`);
  assert.ok(frame.rgba[rOff + 2] > frame.rgba[rOff] + 60, `right group should be blue, got rgba=[${frame.rgba.slice(rOff, rOff + 3)}]`);

  // Distinct per-group pickIds and idMap entries.
  const expectedLeftPick = stablePickId('slab_left');
  const leftPid = frame.pickIds[midY * frame.width + leftX];
  const rightPid = frame.pickIds[midY * frame.width + rightX];
  assert.equal(leftPid, expectedLeftPick);
  assert.equal(rightPid, 7777);
  assert.notEqual(leftPid, rightPid);
  assert.equal(frame.idMap.get(leftPid)?.id, 'slab_left');
  assert.equal(frame.idMap.get(rightPid)?.id, 'slab_right');

  // analyzeCoverage sees both sub-groups separately.
  const cov = analyzeCoverage(frame.pickIds, frame.idMap);
  assert.ok(cov.byId.slab_left?.visible && cov.byId.slab_left.pixels > 100);
  assert.ok(cov.byId.slab_right?.visible && cov.byId.slab_right.pixels > 100);

  // pickId AOV must paint distinct false-colors for left vs right group.
  const pickAov = renderSoftware(scene, cam, { width: 120, height: 80, aov: 'pickId' });
  const lCol = [...pickAov.rgba.slice(lOff, lOff + 3)];
  const rCol = [...pickAov.rgba.slice(rOff, rOff + 3)];
  assert.notDeepEqual(lCol, rCol, 'pickId AOV must distinguish per-group pickIds');

  // SoftwareRenderer.pickAt() resolves per-group IDs via idMap fallback.
  const renderer = new SoftwareRenderer(null, { softwareMaxDim: 120 });
  await renderer.init();
  renderer.resize(120, 80);
  renderer.setScene(scene);
  renderer.render(cam, 0);
  const hitLeft = await renderer.pickAt(leftX, midY);
  const hitRight = await renderer.pickAt(rightX, midY);
  assert.equal(hitLeft.hit, true);
  assert.equal(hitLeft.id, 'slab_left');
  assert.equal(hitLeft.pickId, expectedLeftPick);
  assert.equal(hitRight.hit, true);
  assert.equal(hitRight.id, 'slab_right');
  assert.equal(hitRight.pickId, 7777);
  renderer.dispose();
});

test('renderSoftware honours defineMaterial({ normal }) tangent-space perturbation (UV TBN + UV-less fallback)', () => {
  const mkQuad = (withUvs) => ({
    positions: new Float32Array([-1.2, -1.1, 0, 1.2, -1.1, 0, 1.2, 1.1, 0, -1.2, 1.1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    ...(withUvs ? { uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]) } : null),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  });
  const env = {
    preset: 'studio',
    sunDir: [-0.88, 0.0, 0.47],
    sunIntensity: 5.5,
    ambientIntensity: 0.05,
    softboxes: [],
  };
  const cam = { eye: [0, 0, 4.0], target: [0, 0, 0], fovY: Math.PI / 4 };
  const flatMat = defineMaterial((b) => ({
    color: b.vec3(0.22, 0.24, 0.28),
    roughness: 0.14,
    metallic: 0.85,
    normal: b.vec3(0.0, 0.0, 1.0),
  }), { id: 'sw_nrm_flat' });
  const tiltMat = defineMaterial((b) => ({
    color: b.vec3(0.22, 0.24, 0.28),
    roughness: 0.14,
    metallic: 0.85,
    normal: b.vec3(-0.55, 0.0, 0.835),
  }), { id: 'sw_nrm_tilt' });

  const centerLuma = (f) => {
    const o = (Math.floor(f.height / 2) * f.width + Math.floor(f.width / 2)) * 4;
    return 0.2126 * f.rgba[o] + 0.7152 * f.rgba[o + 1] + 0.0722 * f.rgba[o + 2];
  };

  for (const withUvs of [true, false]) {
    const sFlat = createScene(env);
    sFlat.add('q', mkQuad(withUvs), flatMat);
    const sTilt = createScene(env);
    sTilt.add('q', mkQuad(withUvs), tiltMat);

    const fFlat = renderSoftware(sFlat, cam, { width: 120, height: 80 });
    const fTilt = renderSoftware(sTilt, cam, { width: 120, height: 80 });
    const lFlat = centerLuma(fFlat);
    const lTilt = centerLuma(fTilt);
    assert.ok(lTilt > lFlat + 80, `withUvs=${withUvs}: tilted normal specular must jump (flat=${lFlat.toFixed(1)}, tilt=${lTilt.toFixed(1)})`);

    const mid = Math.floor(fTilt.height / 2) * fTilt.width + Math.floor(fTilt.width / 2);
    const nx = fTilt.normals[mid * 3], ny = fTilt.normals[mid * 3 + 1], nz = fTilt.normals[mid * 3 + 2];
    const expLen = Math.hypot(-0.55, 0, 0.835);
    assert.ok(Math.abs(nx - (-0.55 / expLen)) < 1e-3, `withUvs=${withUvs}: perturbed nx=${nx}`);
    assert.ok(Math.abs(ny) < 1e-3, `withUvs=${withUvs}: perturbed ny=${ny}`);
    assert.ok(Math.abs(nz - (0.835 / expLen)) < 1e-3, `withUvs=${withUvs}: perturbed nz=${nz}`);
  }
});
