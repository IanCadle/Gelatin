// Phase 1 Core & Simulation comprehensive unit tests and quantitative benchmarks.
import test from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { inflateSync } from 'node:zlib';
import RAPIER from '@dimforge/rapier3d-compat';
import {
  createPRNG,
  createScene,
  encodePNG,
  encodePNGAsync,
  eulerToQuat,
  findMaterial,
  findObject,
  linearToSrgb,
  mat4,
  matrixToEuler,
  packQuat1010102,
  parseColorLinear,
  quatNormalize,
  resolveUniquePickId,
  srgbToLinear,
  stableStringify,
  transformBounds,
  unpackQuat1010102,
} from '../src/core/index.mjs';
import {
  buildTrimeshBVH,
  closestPoint,
  createCharacterController,
  createHeightfieldCollider,
  createInputManager,
  createPhysicsWorld,
  createSpatialWorld,
  verifyWalkability,
} from '../src/sim/index.mjs';
import { castBVH, walkBVH } from '../src/sim/bvh.mjs';
import { castHeightfield } from '../src/sim/heightfield.mjs';
import { closestOnTrianglePoints } from '../src/sim/shapes.mjs';
import { HIT, setRay, sweepCapsuleTriangle } from '../src/sim/casts.mjs';

await RAPIER.init();

function decodePngRgba(png) {
  assert.deepEqual([...png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
  const dv = new DataView(png.buffer, png.byteOffset, png.byteLength);
  let width = 0, height = 0;
  const idatParts = [];
  for (let off = 8; off < png.length;) {
    const len = dv.getUint32(off);
    const type = String.fromCharCode(png[off + 4], png[off + 5], png[off + 6], png[off + 7]);
    const payload = png.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = dv.getUint32(off + 8);
      height = dv.getUint32(off + 12);
    } else if (type === 'IDAT') {
      idatParts.push(payload);
    }
    off += 12 + len;
  }
  const total = idatParts.reduce((n, p) => n + p.length, 0);
  const comp = new Uint8Array(total);
  let p = 0;
  for (const part of idatParts) { comp.set(part, p); p += part.length; }
  const raw = inflateSync(comp);
  const row = width * 4;
  const stride = row + 1;
  const rgba = new Uint8Array(width * height * 4);
  const paeth = (a, b, c) => {
    const pr = a + b - c;
    const pa = Math.abs(pr - a), pb = Math.abs(pr - b), pc = Math.abs(pr - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };
  for (let y = 0; y < height; y++) {
    const f = raw[y * stride];
    const outOff = y * row;
    const prevOff = (y - 1) * row;
    for (let x = 0; x < row; x++) {
      const v = raw[y * stride + 1 + x];
      const a = x >= 4 ? rgba[outOff + x - 4] : 0;
      const b = y > 0 ? rgba[prevOff + x] : 0;
      const c = y > 0 && x >= 4 ? rgba[prevOff + x - 4] : 0;
      if (f === 0) rgba[outOff + x] = v;
      else if (f === 1) rgba[outOff + x] = (v + a) & 0xff;
      else if (f === 2) rgba[outOff + x] = (v + b) & 0xff;
      else if (f === 3) rgba[outOff + x] = (v + ((a + b) >> 1)) & 0xff;
      else if (f === 4) rgba[outOff + x] = (v + paeth(a, b, c)) & 0xff;
      else throw new Error(`Unexpected PNG filter ${f}`);
    }
  }
  return { width, height, rgba };
}

function makeBoxMesh(hx, hy, hz) {
  const pos = new Float32Array([
    // +X
    hx, -hy, -hz,  hx, hy, -hz,  hx, hy, hz,  hx, -hy, hz,
    // -X
    -hx, -hy, hz, -hx, hy, hz, -hx, hy, -hz, -hx, -hy, -hz,
    // +Y
    -hx, hy, -hz, -hx, hy, hz,  hx, hy, hz,  hx, hy, -hz,
    // -Y
    -hx, -hy, hz, -hx, -hy, -hz, hx, -hy, -hz, hx, -hy, hz,
    // +Z
    -hx, -hy, hz,  hx, -hy, hz,  hx, hy, hz, -hx, hy, hz,
    // -Z
    hx, -hy, -hz, -hx, -hy, -hz, -hx, hy, -hz, hx, hy, -hz,
  ]);
  const idx = new Uint32Array([
    0, 1, 2, 0, 2, 3,
    4, 5, 6, 4, 6, 7,
    8, 9, 10, 8, 10, 11,
    12, 13, 14, 12, 14, 15,
    16, 17, 18, 16, 18, 19,
    20, 21, 22, 20, 22, 23,
  ]);
  return { positions: pos, indices: idx };
}

function makeGridMesh(n, size, heightFn) {
  const positions = new Float32Array(n * n * 3);
  const step = size / (n - 1);
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const wx = -size * 0.5 + x * step;
      const wz = -size * 0.5 + z * step;
      const i = (z * n + x) * 3;
      positions[i] = wx;
      positions[i + 1] = heightFn(wx, wz);
      positions[i + 2] = wz;
    }
  }
  const indices = new Uint32Array((n - 1) * (n - 1) * 6);
  let k = 0;
  for (let z = 0; z < n - 1; z++) {
    for (let x = 0; x < n - 1; x++) {
      const a = z * n + x, b = a + 1, c = a + n, d = c + 1;
      indices[k++] = a; indices[k++] = c; indices[k++] = d;
      indices[k++] = a; indices[k++] = d; indices[k++] = b;
    }
  }
  return { positions, indices };
}

// ============================================================================
// 1. CORE TESTS
// ============================================================================

test('core: mat4.multiply aliasing safety (out === a, out === b, overlapping offsets)', () => {
  const rng = createPRNG('mat4-alias');
  for (let t = 0; t < 50; t++) {
    const a = mat4.fromTRS([rng.range(-5, 5), rng.range(-5, 5), rng.range(-5, 5)], [rng.range(-3, 3), rng.range(-3, 3), rng.range(-3, 3)], [rng.range(0.5, 2), rng.range(0.5, 2), rng.range(0.5, 2)]);
    const b = mat4.fromTRS([rng.range(-5, 5), rng.range(-5, 5), rng.range(-5, 5)], [rng.range(-3, 3), rng.range(-3, 3), rng.range(-3, 3)], [rng.range(0.5, 2), rng.range(0.5, 2), rng.range(0.5, 2)]);
    const ref = mat4.multiply(a, b);

    const aCopy = new Float32Array(a);
    mat4.multiply(aCopy, b, aCopy);
    for (let i = 0; i < 16; i++) assert.ok(Math.abs(aCopy[i] - ref[i]) < 1e-6);

    const bCopy = new Float32Array(b);
    mat4.multiply(a, bCopy, bCopy);
    for (let i = 0; i < 16; i++) assert.ok(Math.abs(bCopy[i] - ref[i]) < 1e-6);

    // Overlapping offsets inside one packed Float32Array
    const packed = new Float32Array(40);
    packed.set(a, 0);
    packed.set(b, 16);
    mat4.multiply(packed, packed, packed, 0, 16, 8);
    for (let i = 0; i < 16; i++) assert.ok(Math.abs(packed[8 + i] - ref[i]) < 1e-6);
  }
});

test('core: Float64 RTE matrices hit < 0.01 px at 1e6+ m far_from_origin', (t) => {
  const W = 1920, H = 1080;
  const proj = mat4.perspectiveReversedZ(Math.PI / 3, W / H, 0.1, Infinity, new Float64Array(16));

  // Reference at origin
  const eye0 = [0, 1.7, 5];
  const target0 = [0, 1.0, 0];
  const objPos0 = [0.42, 0.85, -0.31];
  const rot = [0.2, 0.7, -0.15];
  const scale = [1.2, 0.9, 1.1];
  const vp0 = mat4.viewProjRTE(eye0, target0, [0, 1, 0], proj);
  const m0 = mat4.fromTRSRTE(objPos0, rot, scale, null, eye0);
  const mvp0 = mat4.multiply(vp0, m0);

  // Shifted 1,000,000 m far from origin
  const shift = [1e6, 500, -1e6];
  const eye1 = [eye0[0] + shift[0], eye0[1] + shift[1], eye0[2] + shift[2]];
  const target1 = [target0[0] + shift[0], target0[1] + shift[1], target0[2] + shift[2]];
  const objPos1 = [objPos0[0] + shift[0], objPos0[1] + shift[1], objPos0[2] + shift[2]];

  const vp1 = mat4.viewProjRTE(eye1, target1, [0, 1, 0], proj);
  const m1 = mat4.fromTRSRTE(objPos1, rot, scale, null, eye1);
  const mvp1 = mat4.multiply(vp1, m1);

  // Also test Float64 model -> modelViewProjRTE path
  const worldModel64 = mat4.fromTRS(objPos1, rot, scale, null, new Float64Array(16));
  const mvp1b = mat4.modelViewProjRTE(worldModel64, eye1, vp1);

  const projectPx = (mvp, p) => {
    const x = mvp[0] * p[0] + mvp[4] * p[1] + mvp[8] * p[2] + mvp[12];
    const y = mvp[1] * p[0] + mvp[5] * p[1] + mvp[9] * p[2] + mvp[13];
    const w = mvp[3] * p[0] + mvp[7] * p[1] + mvp[11] * p[2] + mvp[15];
    return [(x / w * 0.5 + 0.5) * W, (y / w * 0.5 + 0.5) * H];
  };

  let maxPxErr = 0;
  for (const v of [[-1, -1, -1], [1, 1, 1], [0.5, -0.3, 0.8], [-0.7, 0.9, -0.4]]) {
    const p0 = projectPx(mvp0, v);
    const p1 = projectPx(mvp1, v);
    const p1b = projectPx(mvp1b, v);
    maxPxErr = Math.max(maxPxErr, Math.hypot(p1[0] - p0[0], p1[1] - p0[1]), Math.hypot(p1b[0] - p0[0], p1b[1] - p0[1]));
  }
  t.diagnostic(`RTE far_from_origin(1e6 m) max pixel error: ${maxPxErr.toExponential(3)} px`);
  assert.ok(maxPxErr < 0.01, `Expected < 0.01 px error, got ${maxPxErr}`);
});

test('core: infinite reversed-Z perspective, Arvo transformBounds, and matrixToEuler', () => {
  // Infinite reversed-Z
  const near = 0.25;
  const infP = mat4.perspectiveReversedZ(Math.PI / 3, 16 / 9, near, Infinity);
  assert.equal(infP[10], 0);
  assert.equal(infP[14], near);
  const projectZ = (m, z) => (m[10] * z + m[14]) / (m[11] * z + m[15]);
  assert.ok(Math.abs(projectZ(infP, -near) - 1.0) < 1e-6);
  assert.ok(projectZ(infP, -1e7) > 0 && projectZ(infP, -1e7) < 1e-6);
  const invInf = mat4.invert(infP);
  const id = mat4.multiply(infP, invInf);
  assert.ok(Math.abs(id[0] - 1) < 1e-5 && Math.abs(id[10] - 1) < 1e-5 && Math.abs(id[15] - 1) < 1e-5);

  // Arvo transformBounds vs 8-corner brute force
  const rng = createPRNG('arvo-bounds');
  for (let i = 0; i < 200; i++) {
    const b = {
      min: [rng.range(-5, 0), rng.range(-5, 0), rng.range(-5, 0)],
      max: [rng.range(0.1, 5), rng.range(0.1, 5), rng.range(0.1, 5)],
    };
    const m = mat4.fromTRS(
      [rng.range(-20, 20), rng.range(-20, 20), rng.range(-20, 20)],
      [rng.range(-Math.PI, Math.PI), rng.range(-Math.PI, Math.PI), rng.range(-Math.PI, Math.PI)],
      [rng.range(-3, 3) || 1, rng.range(-3, 3) || 1, rng.range(-3, 3) || 1],
    );
    const arvo = transformBounds(b, m);
    const minRef = [Infinity, Infinity, Infinity], maxRef = [-Infinity, -Infinity, -Infinity];
    for (let c = 0; c < 8; c++) {
      const p = mat4.transformPoint(m, [c & 1 ? b.max[0] : b.min[0], c & 2 ? b.max[1] : b.min[1], c & 4 ? b.max[2] : b.min[2]]);
      for (let a = 0; a < 3; a++) { minRef[a] = Math.min(minRef[a], p[a]); maxRef[a] = Math.max(maxRef[a], p[a]); }
    }
    for (let a = 0; a < 3; a++) {
      assert.ok(Math.abs(arvo.min[a] - minRef[a]) < 1e-4);
      assert.ok(Math.abs(arvo.max[a] - maxRef[a]) < 1e-4);
    }
  }

  // matrixToEuler round-trip including scale, mirroring, and gimbal lock
  const cases = [
    [[0.3, -0.8, 0.45], [1, 1, 1]],
    [[-1.1, 0.5, -2.0], [2.5, 0.4, 1.3]],
    [[0.4, Math.PI * 0.5, -0.3], [1, 1, 1]], // gimbal lock +90 deg
    [[0.2, -0.6, 0.9], [-1.5, 2.0, 0.8]],    // negative/mirrored scale
  ];
  for (const [rot, sc] of cases) {
    const m = mat4.fromTRS([1, 2, 3], rot, sc);
    const e = matrixToEuler(m);
    const q1 = eulerToQuat(e[0], e[1], e[2]);
    const dec = mat4.decompose(m);
    const dot = Math.abs(q1[0] * dec.quat[0] + q1[1] * dec.quat[1] + q1[2] * dec.quat[2] + q1[3] * dec.quat[3]);
    assert.ok(dot > 0.9999, `matrixToEuler mismatch for rot=${rot} sc=${sc}: dot=${dot}`);
  }
});

test('core: CSS Color 4 (oklch, oklab, display-p3, srgb-linear) & negative srgb/linear NaN guard', () => {
  // Negative inputs must never return NaN
  assert.equal(srgbToLinear(-0.5), 0);
  assert.equal(linearToSrgb(-0.5), 0);
  assert.ok(!Number.isNaN(srgbToLinear(-1e-3)) && !Number.isNaN(linearToSrgb(-1e-3)));

  // CSS Color 4: oklab white & neutral gray
  const wLab = parseColorLinear('oklab(1 0 0)');
  assert.ok(Math.abs(wLab[0] - 1) < 1e-3 && Math.abs(wLab[1] - 1) < 1e-3 && Math.abs(wLab[2] - 1) < 1e-3);
  const wLch = parseColorLinear('oklch(100% 0 none / 0.5)');
  assert.ok(Math.abs(wLch[0] - 1) < 1e-3 && Math.abs(wLch[1] - 1) < 1e-3 && Math.abs(wLch[2] - 1) < 1e-3);

  // oklch chromatic red (hue in deg, rad, turn agree)
  const rDeg = parseColorLinear('oklch(0.627955 0.257683 29.233885deg)');
  const rTurn = parseColorLinear('oklch(0.627955 0.257683 0.081205turn)');
  const rRad = parseColorLinear(`oklch(0.627955 0.257683 ${(29.233885 * Math.PI / 180).toFixed(6)}rad)`);
  assert.ok(rDeg[0] > 0.9 && rDeg[1] < 0.05 && rDeg[2] < 0.05, `expected sRGB red, got ${rDeg}`);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(rDeg[i] - rTurn[i]) < 1e-3);
    assert.ok(Math.abs(rDeg[i] - rRad[i]) < 1e-3);
  }

  // color(display-p3 ...) converts via linear P3 -> linear sRGB matrix and clamps safely to [0, 1] for PBR
  const p3Orange = parseColorLinear('color(display-p3 0.8 0.2 0.1)');
  const srgbOrange = parseColorLinear('color(srgb 0.8 0.2 0.1)');
  assert.ok(p3Orange[0] > srgbOrange[0] + 0.1 && Math.abs(p3Orange[0] - 0.7322) < 1e-3, `unexpected P3 orange ${p3Orange}`);
  assert.ok(p3Orange[1] < srgbOrange[1] - 0.02 && Math.abs(p3Orange[1] - 0.0091) < 1e-3);
  const p3Red = parseColorLinear('color(display-p3 1 0 0)');
  assert.deepEqual(p3Red, [1, 0, 0]);

  // color(srgb-linear 0.25 0.5 0.75) passes straight through linearly
  const lin = parseColorLinear('color(srgb-linear 0.25 0.5 0.75)');
  assert.ok(Math.abs(lin[0] - 0.25) < 1e-6 && Math.abs(lin[1] - 0.5) < 1e-6 && Math.abs(lin[2] - 0.75) < 1e-6);
});

test('core: scene.add(20000) O(1) benchmark, mutation resync, material collision guard & addGiVolume', (t) => {
  const mesh = makeBoxMesh(0.2, 0.2, 0.2);

  // Warm up JIT cleanly
  const warm = createScene('studio');
  for (let i = 0; i < 4000; i++) warm.add(`w_${i}`, mesh, { color: '#998877', roughness: 0.5 }, { pos: [i, 0, 0] });

  // Measure 20,000 addMaterial
  const sm = createScene('studio');
  const tMat0 = performance.now();
  for (let i = 0; i < 20000; i++) sm.addMaterial({ id: `m_${i}`, color: '#aa6644' });
  const matMs = performance.now() - tMat0;

  // Measure 20,000 scene.add with shared material ID + pos
  const sShared = createScene('studio');
  sShared.addMaterial({ id: 'shared', color: '#778899', roughness: 0.5 });
  const tShared0 = performance.now();
  for (let i = 0; i < 20000; i++) {
    sShared.add(`obj_${i}`, mesh, 'shared', { pos: [i * 0.1, 0, 0] });
  }
  const sharedMs = performance.now() - tShared0;

  // Measure 20,000 scene.add with 20,000 inline materials + pos
  const s = createScene('studio');
  const tAdd0 = performance.now();
  for (let i = 0; i < 20000; i++) {
    s.add(`obj_${i}`, mesh, { color: '#778899', roughness: 0.5 }, { pos: [i * 0.1, 0, 0] });
  }
  const addMs = performance.now() - tAdd0;
  t.diagnostic(`scene.addMaterial(20000): ${matMs.toFixed(2)} ms; scene.add(20000 shared): ${sharedMs.toFixed(2)} ms; scene.add(20000 inline mat): ${addMs.toFixed(2)} ms`);
  assert.equal(s.objects.length, 20000);
  assert.equal(sShared.objects.length, 20000);
  // Parallel `npm test` (and shared 2-4 vCPU CI runners) can add 2-3x scheduling jitter vs idle single-file runs;
  // both thresholds still strictly catch any O(N^2) regression (> 5,000 ms for 20,000 objects).
  const sharedLimitMs = process.env.CI ? 250 : 150;
  const inlineLimitMs = process.env.CI ? 300 : 180;
  assert.ok(sharedMs < sharedLimitMs, `Expected scene.add(20000 shared) < ${sharedLimitMs} ms, got ${sharedMs.toFixed(2)} ms`);
  assert.ok(addMs < inlineLimitMs, `Expected scene.add(20000 inline mat) < ${inlineLimitMs} ms, got ${addMs.toFixed(2)} ms`);

  // O(1) lookup & auto-resync after direct array mutation
  assert.equal(findObject(s, 'obj_19999')?.id, 'obj_19999');
  assert.equal(findMaterial(sm, 'm_19999')?.id, 'm_19999');
  s.objects.shift();
  assert.equal(findObject(s, 'obj_0'), null);
  assert.equal(findObject(s, 'obj_1')?.id, 'obj_1');

  // Material collision guard: throws unless identical or { allowRename: true }
  const sc = createScene('studio');
  const firstIdx = sc.addMaterial({ id: 'brick', color: '#aa4433', roughness: 0.8 });
  assert.equal(sc.addMaterial(sc.materials[firstIdx]), firstIdx);
  assert.throws(() => sc.addMaterial({ id: 'brick', color: '#2244aa' }), /already exists|brick/i);
  const renamedIdx = sc.addMaterial({ id: 'brick', color: '#2244aa' }, { allowRename: true });
  assert.equal(sc.materials[renamedIdx].id, 'brick_2');

  // Room-bounded GI volumes (Phase 3 DDGI plain data)
  const vol = sc.addGiVolume({ id: 'living_room', min: [-5, 0, -4], max: [5, 3.2, 4], probeCounts: [12, 6, 10], priority: 2 });
  assert.equal(sc.giVolumes.length, 1);
  assert.equal(vol.id, 'living_room');
  assert.deepEqual(vol.min, [-5, 0, -4]);
  assert.deepEqual(vol.max, [5, 3.2, 4]);
  assert.deepEqual(vol.probeCounts, [12, 6, 10]);
  assert.throws(() => sc.addGiVolume({ min: [5, 0, 0], max: [-5, 3, 4] }), /min.*max|volume/i);
});

test('core: stableStringify O(N) TypedArrays, PRNG.pick errors & resolveUniquePickId exhaustion guard', (t) => {
  const big = new Float32Array(200_000);
  for (let i = 0; i < big.length; i++) big[i] = i * 0.125;
  const t0 = performance.now();
  const s1 = stableStringify({ a: big, b: 42 });
  const ms = performance.now() - t0;
  const s2 = stableStringify({ b: 42, a: big });
  t.diagnostic(`stableStringify(Float32Array(200k)): ${ms.toFixed(2)} ms`);
  assert.equal(s1, s2);
  assert.ok(ms < 150, `Expected O(N) TypedArray stableStringify < 150 ms, got ${ms.toFixed(2)} ms`);

  const rng = createPRNG('pick-guard');
  assert.throws(() => rng.pick(undefined, 'testCaller'), /testCaller/);
  assert.throws(() => rng.pick([], 'emptyCaller'), /emptyCaller/);

  // Mock full Set to verify exhaustion guard terminates with a clear error instead of infinite loop
  const alwaysFull = { has: () => true, add() {} };
  assert.throws(() => resolveUniquePickId('foo', alwaysFull), /exhaust|pick/i);
});

test('core: packQuat1010102 precision & encodePNG/encodePNGAsync Paeth/Sub + CompressionStream', async () => {
  const rng = createPRNG('quat-pack');
  let maxErr = 0;
  for (let i = 0; i < 500; i++) {
    const q = quatNormalize([rng.signed(), rng.signed(), rng.signed(), rng.signed()]);
    const packed = packQuat1010102(q);
    const out = unpackQuat1010102(packed);
    // Quaternions q and -q represent the same rotation
    const dot = q[0] * out[0] + q[1] * out[1] + q[2] * out[2] + q[3] * out[3];
    const sign = dot < 0 ? -1 : 1;
    for (let k = 0; k < 4; k++) maxErr = Math.max(maxErr, Math.abs(q[k] - sign * out[k]));
  }
  // Theoretical worst-case 10-10-10-2 reconstructed component error is 3 * sqrt(2) / (2 * 1023) ~= 0.00207
  assert.ok(maxErr < 0.0022, `Expected 10-10-10-2 max component error < 0.0022, got ${maxErr}`);

  // Smooth gradient image: Paeth/auto filtering must compress smaller than 'none' and decode bit-exact
  const w = 64, h = 64;
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      rgba[o] = (x * 4) & 0xff;
      rgba[o + 1] = (y * 4) & 0xff;
      rgba[o + 2] = ((x + y) * 2) & 0xff;
      rgba[o + 3] = 255;
    }
  }
  const pngNone = encodePNG(rgba, w, h, { filter: 'none' });
  const pngSub = encodePNG(rgba, w, h, { filter: 'sub' });
  const pngPaeth = encodePNG(rgba, w, h, { filter: 'paeth' });
  const pngAuto = encodePNG(rgba, w, h, { filter: 'auto' });
  const pngAsync = await encodePNGAsync(rgba, w, h);

  assert.ok(pngPaeth.length < pngNone.length, `Expected Paeth (${pngPaeth.length}) < None (${pngNone.length})`);
  assert.ok(pngAuto.length <= pngNone.length);
  for (const [label, bytes] of [['none', pngNone], ['sub', pngSub], ['paeth', pngPaeth], ['auto', pngAuto], ['async', pngAsync]]) {
    const dec = decodePngRgba(bytes);
    assert.equal(dec.width, w, label);
    assert.equal(dec.height, h, label);
    assert.deepEqual(dec.rgba, rgba, `pixel mismatch for ${label}`);
  }
});

// ============================================================================
// 2. SIM TESTS & QUANTITATIVE BENCHMARKS
// ============================================================================

test('sim/bvh: 16-bin SAH tri-tests/ray, Woop-Benthin-Wald watertightness, reentrant walkBVH & closestPoint', (t) => {
  // 101x101 grid = 20,000 triangles with wavy hills
  const mesh = makeGridMesh(101, 40, (x, z) => Math.sin(x * 0.4) * Math.cos(z * 0.35) * 1.8);
  const tBuild0 = performance.now();
  const bvh = buildTrimeshBVH(mesh.positions, mesh.indices);
  const buildMs = performance.now() - tBuild0;
  assert.equal(bvh.triCount, 20000);

  // Measure average tri-tests per ray across 1,000 rays
  const rng = createPRNG('sah-rays');
  const stats = { triTests: 0, nodeTests: 0 };
  const rayCount = 1000;
  let hits = 0;
  const tRay0 = performance.now();
  for (let i = 0; i < rayCount; i++) {
    const ox = rng.range(-18, 18), oz = rng.range(-18, 18);
    const dx = rng.range(-0.4, 0.4), dy = -1, dz = rng.range(-0.4, 0.4);
    const inv = 1 / Math.hypot(dx, dy, dz);
    let hitAny = false;
    castBVH(bvh, 0, 0, 0, null, 0, ox, 10, oz, dx * inv, dy * inv, dz * inv, 0, 0, 50, () => { hitAny = true; }, stats);
    if (hitAny) hits++;
  }
  const rayMs = performance.now() - tRay0;
  const avgTriTests = stats.triTests / rayCount;
  const avgNodeTests = stats.nodeTests / rayCount;
  t.diagnostic(`SAH 20k-tri build=${buildMs.toFixed(1)} ms | ${rayCount} rays in ${rayMs.toFixed(2)} ms | avg triTests/ray=${avgTriTests.toFixed(2)}, nodeTests/ray=${avgNodeTests.toFixed(2)}, hits=${hits}`);
  assert.ok(hits > 950);
  assert.ok(avgTriTests < 12, `Expected Binned-SAH avg triTests/ray < 12, got ${avgTriTests.toFixed(2)}`);

  // Watertightness: fire 1,000 rays directly at shared interior edges & vertices of the grid (zero crack misses!)
  let edgeMisses = 0;
  const step = 40 / 100;
  for (let z = 1; z < 32; z++) {
    for (let x = 1; x < 32; x++) {
      const wx = -20 + x * step;
      const wz = -20 + z * step;
      // Aim directly at vertex (wx, wz) and mid-diagonal (wx + 0.5*step, wz + 0.5*step)
      for (const [tx, tz] of [[wx, wz], [wx + 0.5 * step, wz + 0.5 * step]]) {
        let hit = false;
        castBVH(bvh, 0, 0, 0, null, 0, tx, 10, tz, 0, -1, 0, 0, 0, 30, () => { hit = true; });
        if (!hit) edgeMisses++;
      }
    }
  }
  assert.equal(edgeMisses, 0, `Expected 0 watertight edge/vertex ray misses, got ${edgeMisses}`);

  // Reentrant nested walkBVH calls must not corrupt pooled stacks
  const boxTest = (x0, y0, z0, x1, y1, z1) => (node) => {
    const o = node * 3;
    return bvh.bvhMax[o] >= x0 && bvh.bvhMin[o] <= x1 &&
      bvh.bvhMax[o + 1] >= y0 && bvh.bvhMin[o + 1] <= y1 &&
      bvh.bvhMax[o + 2] >= z0 && bvh.bvhMin[o + 2] <= z1 ? 0 : -1;
  };
  let outerTris = 0, innerTris = 0;
  walkBVH(bvh, boxTest(-2, -5, -2, 2, 5, 2), (start, end) => {
    if (outerTris === 0) {
      walkBVH(bvh, boxTest(5, -5, 5, 7, 5, 7), (s2, e2) => { innerTris += e2 - s2; });
    }
    outerTris += end - start;
  });
  assert.ok(outerTris > 20 && innerTris > 10);

  // closestPoint(meshOrBvh, point) vs exact brute force on 200 random queries (both TrimeshBVH and raw MeshData)
  const smallMesh = makeGridMesh(13, 10, (x, z) => Math.sin(x * 0.8) * Math.cos(z * 0.7));
  const smallBvh = buildTrimeshBVH(smallMesh.positions, smallMesh.indices);
  for (let i = 0; i < 200; i++) {
    const q = [rng.range(-7, 7), rng.range(-3, 4), rng.range(-7, 7)];
    const rBvh = closestPoint(smallBvh, q);
    const rRaw = closestPoint(smallMesh, q);
    assert.ok(rBvh && rRaw);
    assert.ok(Math.abs(rBvh.distance - rRaw.distance) < 1e-6);
    const barySum = rBvh.barycentric[0] + rBvh.barycentric[1] + rBvh.barycentric[2];
    assert.ok(Math.abs(barySum - 1) < 1e-5);

    // Brute-force verify exact distance
    let bestD = Infinity;
    const pos = smallMesh.positions, idx = smallMesh.indices;
    for (let ti = 0; ti < idx.length; ti += 3) {
      const a = idx[ti] * 3, b = idx[ti + 1] * 3, c = idx[ti + 2] * 3;
      const d = Math.sqrt(closestOnTrianglePoints(q[0], q[1], q[2], pos[a], pos[a + 1], pos[a + 2], pos[b], pos[b + 1], pos[b + 2], pos[c], pos[c + 1], pos[c + 2]));
      if (d < bestD) bestD = d;
    }
    assert.ok(Math.abs(rBvh.distance - bestD) < 1e-4, `closestPoint mismatch: got ${rBvh.distance}, brute=${bestD}`);
  }
});

test('sim/casts: GJK-Ray zero-tunneling continuous capsule & sphere sweep against thin walls & primitives', () => {
  // 1 cm thin wall across X=0; sweep a 0.35 m capsule over 20 m in a single cast (would tunnel under fixed-step marching!)
  const w = createSpatialWorld();
  w.addBody({ id: 'thin_wall', type: 'static', shape: 'box', halfExtents: [0.005, 5, 5], pos: [0, 0, 0] });
  const capHit = w._sweep(-10, -0.55, 0, 1.1, 0.35, 1, 0, 0, 20, 0xffffffff, null);
  assert.ok(capHit);
  assert.equal(capHit[1], 'thin_wall');
  assert.ok(Math.abs(capHit[0] - (10 - 0.005 - 0.35)) < 1e-3, `unexpected thin-wall distance ${capHit[0]}`);

  // Fast sphere sweep against 1 cm thin cylinder & vertical triangle
  w.addBody({ id: 'thin_cyl', type: 'static', shape: 'cylinder', radius: 0.01, halfHeight: 3, pos: [0, 0, 12] });
  const cylHit = w.sphereCast([-10, 0, 12], [1, 0, 0], 0.2, 20);
  assert.equal(cylHit.hit, true);
  assert.equal(cylHit.bodyId, 'thin_cyl');
  assert.ok(Math.abs(cylHit.distance - (10 - 0.01 - 0.2)) < 1e-3);

  // Continuous capsule sweep over 25 m against a single vertical triangle at X=0
  w.addBody({
    id: 'thin_tri', type: 'static', shape: 'trimesh',
    positions: new Float32Array([0, -2, 20, 0, 3, 25, 0, -2, 30]),
    indices: new Uint32Array([0, 1, 2]),
  });
  const triHit = w._sweep(-12, -0.5, 25, 1.0, 0.3, 1, 0, 0, 25, 0xffffffff, null);
  assert.ok(triHit);
  assert.equal(triHit[1], 'thin_tri');
  assert.ok(Math.abs(triHit[0] - (12 - 0.3)) < 1e-3);
  setRay(-12, 0, 0, 1, 0, 0);
  assert.equal(typeof sweepCapsuleTriangle(-12, 0, 0, 1, 0, 0, 0.3, 1.0, 25), 'boolean');
  assert.ok(HIT.length >= 7);
});

test('sim/heightfield: horizontal capsule padding fix (flat & rotated) + 129x129 castHeightfield benchmark', (t) => {
  // 129x129 terrain heightfield
  const N = 129, SIZE = 128;
  const heights = new Float32Array(N * N);
  for (let z = 0; z < N; z++) {
    for (let x = 0; x < N; x++) {
      const wx = -SIZE * 0.5 + (x / (N - 1)) * SIZE;
      const wz = -SIZE * 0.5 + (z / (N - 1)) * SIZE;
      heights[z * N + x] = Math.sin(wx * 0.09) * Math.cos(wz * 0.09) * 3.0 + Math.sin((wx + wz) * 0.22) * 0.4;
    }
  }
  const hf = createHeightfieldCollider({ heights, cols: N, rows: N, sizeX: SIZE, sizeZ: SIZE });

  // Warmup
  for (let i = 0; i < 50; i++) {
    const inv = 1 / Math.hypot(0.2, -0.98, 0);
    castHeightfield(hf, 0, 0, 0, null, 0, -10 + i * 0.2, 8, 0, 0.2 * inv, -0.98 * inv, 0, 1.1, 0.35, 20, () => {});
  }

  // Benchmark 400 diagonal capsule sweeps across 129x129 terrain
  const rng = createPRNG('hf-bench');
  const SWEEPS = 400;
  let hits = 0;
  const t0 = performance.now();
  for (let i = 0; i < SWEEPS; i++) {
    const ox = rng.range(-50, 50), oz = rng.range(-50, 50);
    const dx = rng.range(-0.6, 0.6), dy = -1, dz = rng.range(-0.6, 0.6);
    const inv = 1 / Math.hypot(dx, dy, dz);
    let h = false;
    castHeightfield(hf, 0, 0, 0, null, 0, ox, 6, oz, dx * inv, dy * inv, dz * inv, 1.1, 0.35, 15, () => { h = true; });
    if (h) hits++;
  }
  const avgMs = (performance.now() - t0) / SWEEPS;
  t.diagnostic(`castHeightfield(129x129, 1.8m capsule): ${avgMs.toFixed(4)} ms/sweep (${hits}/${SWEEPS} hits)`);
  assert.ok(hits > 350);
  const sweepLimitMs = process.env.CI ? 1.0 : 0.2;
  assert.ok(avgMs <= sweepLimitMs, `Expected castHeightfield <= ${sweepLimitMs} ms/sweep, got ${avgMs.toFixed(4)} ms`);

  // Verify rotated heightfield capsule cast matches trimesh BVH of the exact same rotated terrain
  const sn = 17, sSize = 16;
  const sHeights = new Float32Array(sn * sn);
  for (let z = 0; z < sn; z++) for (let x = 0; x < sn; x++) sHeights[z * sn + x] = Math.sin(x * 0.6) * Math.cos(z * 0.5) * 0.8;
  const rotQ = eulerToQuat(0.35, 0.4, -0.25);

  const wHf = createSpatialWorld();
  wHf.addBody({ id: 'hf', type: 'static', shape: 'heightfield', heights: sHeights, cols: sn, rows: sn, sizeX: sSize, sizeZ: sSize, quat: rotQ });

  // Build identical alternating-diagonal mesh for reference
  const step = sSize / (sn - 1);
  const pos = new Float32Array(sn * sn * 3);
  for (let z = 0; z < sn; z++) for (let x = 0; x < sn; x++) {
    const i = (z * sn + x) * 3;
    pos[i] = -sSize * 0.5 + x * step;
    pos[i + 1] = sHeights[z * sn + x];
    pos[i + 2] = -sSize * 0.5 + z * step;
  }
  const idx = [];
  for (let z = 0; z < sn - 1; z++) for (let x = 0; x < sn - 1; x++) {
    const a = z * sn + x, b = a + 1, c = a + sn, d = c + 1;
    if ((x + z) % 2) idx.push(a, c, b, b, c, d);
    else idx.push(a, c, d, a, d, b);
  }
  const wTri = createSpatialWorld();
  wTri.addBody({ id: 'tri', type: 'static', shape: 'trimesh', positions: pos, indices: new Uint32Array(idx), quat: rotQ });

  for (let i = 0; i < 40; i++) {
    const ox = rng.range(-4, 4), oz = rng.range(-4, 4);
    const a = wHf._sweep(ox, 6, oz, 1.1, 0.35, 0, -1, 0, 15, 0xffffffff, null);
    const b = wTri._sweep(ox, 6, oz, 1.1, 0.35, 0, -1, 0, 15, 0xffffffff, null);
    assert.equal(!!a, !!b);
    if (a) assert.ok(Math.abs(a[0] - b[0]) < 2e-3, `rotated heightfield mismatch: ${a[0]} vs ${b[0]}`);
  }
});

test('sim/spatial-world & world: Dynamic AABB Tree 2,000 movers & O(active) syncToScene', (t) => {
  const w = createSpatialWorld();
  const N = 2000;
  for (let i = 0; i < N; i++) {
    const x = (i % 50) * 3;
    const z = Math.floor(i / 50) * 3;
    w.addBody({ id: `m_${i}`, type: 'kinematic', shape: 'box', halfExtents: [0.4, 0.4, 0.4], pos: [x, 0.4, z] });
  }
  const tMove0 = performance.now();
  for (let step = 0; step < 5; step++) {
    for (let i = 0; i < N; i++) {
      const x = (i % 50) * 3 + step * 0.05;
      const z = Math.floor(i / 50) * 3;
      w.setBodyPosition(`m_${i}`, [x, 0.4, z]);
    }
  }
  const moveMs = performance.now() - tMove0;
  t.diagnostic(`DynamicAABBTree 5x2000 kinematic updates: ${moveMs.toFixed(2)} ms`);
  assert.ok(moveMs < 200);

  // Raycast & overlap find moved bodies accurately
  const hit = w.raycast([-5, 0.4, 0], [1, 0, 0], 100);
  assert.equal(hit.hit, true);
  assert.equal(hit.bodyId, 'm_0');
  assert.ok(Math.abs(hit.distance - (5 + 0.2 - 0.4)) < 1e-3);
  assert.ok(w.overlapSphere([0.2, 0.4, 0], 0.5).includes('m_0'));

  // syncToScene O(active bodies) even with 10,000 static scene objects
  const scene = createScene('studio');
  const mesh = makeBoxMesh(0.2, 0.2, 0.2);
  for (let i = 0; i < 10000; i++) scene.add(`static_${i}`, mesh, { color: '#888888' }, { pos: [i, 0, 0] });
  scene.add('hero', mesh, { color: '#ff4422' }, { pos: [0, 1, 0] });
  const w2 = createSpatialWorld();
  w2.addBody({ id: 'hero', objectId: 'hero', type: 'kinematic', shape: 'box', halfExtents: [0.2, 0.2, 0.2], pos: [3, 4, 5] });
  // Prime WeakMap once, then measure 200 syncToScene calls
  w2.syncToScene(scene);
  const tSync0 = performance.now();
  for (let i = 0; i < 200; i++) {
    w2.setBodyPosition('hero', [3 + i * 0.01, 4, 5]);
    w2.syncToScene(scene);
  }
  const syncMs = performance.now() - tSync0;
  t.diagnostic(`200x syncToScene(10k static + 1 active): ${syncMs.toFixed(2)} ms`);
  const syncLimitMs = process.env.CI ? 100 : 30;
  assert.ok(syncMs < syncLimitMs, `Expected O(active) syncToScene < ${syncLimitMs} ms, got ${syncMs.toFixed(2)} ms`);
  const heroObj = findObject(scene, 'hero');
  assert.ok(Math.abs(heroObj.transform.pos[0] - (3 + 199 * 0.01)) < 1e-4);
});

test('sim/character: 600-run randomized 5-15 cm clutter stress test (0/600 stuck)', (t) => {
  const RUNS = 600;
  const DT = 1 / 60;
  let stuckCount = 0;
  const stuckSeeds = [];
  let totalStepsUp = 0;

  const t0 = performance.now();
  for (let seed = 1; seed <= RUNS; seed++) {
    const rng = createPRNG(`clutter_600_${seed}`);
    const w = createSpatialWorld({ fixedDt: DT });
    // Floor + corridor walls
    w.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [25, 0.5, 25], pos: [0, -0.5, 0] });
    w.addBody({ id: 'wall_l', type: 'static', shape: 'box', halfExtents: [0.3, 2, 16], pos: [-3.2, 2, 4] });
    w.addBody({ id: 'wall_r', type: 'static', shape: 'box', halfExtents: [0.3, 2, 16], pos: [3.2, 2, 4] });

    // Place 12 randomized 5-15 cm clutter obstacles (curbs, planks, debris, rotated blocks, overlapping lip steps)
    const count = 10 + (seed % 6);
    for (let k = 0; k < count; k++) {
      const h = rng.range(0.05, 0.15); // 5 cm to 15 cm clutter!
      const hx = rng.range(0.15, 0.85);
      const hz = rng.range(0.15, 0.75);
      const cx = rng.range(-1.8, 1.8);
      const cz = rng.range(0.9, 8.8);
      const yaw = rng.range(-Math.PI, Math.PI);
      w.addBody({
        id: `clutter_${k}`,
        type: 'static',
        shape: 'box',
        halfExtents: [hx, h * 0.5, hz],
        pos: [cx, h * 0.5, cz],
        quat: eulerToQuat(0, yaw, 0),
      });
    }

    const ch = createCharacterController(w, { pos: [0, 0.02, 0], radius: 0.35, height: 1.8, stepHeight: 0.42 });
    const goalX = rng.range(-0.6, 0.6);
    const goalZ = 10.5;
    let reached = false;
    for (let f = 0; f < 300; f++) {
      const p = ch.position;
      const dx = goalX - p[0], dz = goalZ - p[2];
      const dist = Math.hypot(dx, dz);
      if (dist <= 0.45) { reached = true; break; }
      const speed = 3.5;
      const res = ch.move([(dx / dist) * speed, 0, (dz / dist) * speed], DT);
      if (res.steppedUp) totalStepsUp++;
    }
    if (!reached) {
      stuckCount++;
      if (stuckSeeds.length < 10) stuckSeeds.push({ seed, pos: ch.position });
    }
  }
  const elapsedMs = performance.now() - t0;
  t.diagnostic(`600-run 5-15 cm clutter test: ${stuckCount}/${RUNS} stuck (${elapsedMs.toFixed(0)} ms, ${totalStepsUp} step-ups)`);
  assert.equal(stuckCount, 0, `Expected 0/600 stuck runs, got ${stuckCount}/600 (first failures: ${JSON.stringify(stuckSeeds)})`);
});

test('sim/character: crouch + ceiling clearance, moving-platform jump/walk-off velocity, mutable ignore/mask, creases & StickToFloor', () => {
  const DT = 1 / 60;

  // 1. Dynamic crouch height + ceiling clearance refusal
  const w1 = createSpatialWorld({ fixedDt: DT });
  w1.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0] });
  // Low ceiling beam at Y = 1.4 m (too low to stand at 1.8 m, clears crouch at 1.0 m)
  w1.addBody({ id: 'beam', type: 'static', shape: 'box', halfExtents: [3, 0.2, 1.5], pos: [0, 1.6, 3] });
  const c1 = createCharacterController(w1, { pos: [0, 0, 0], height: 1.8, crouchHeight: 1.0 });
  c1.move([0, 0, 0], DT);
  assert.equal(c1.setCrouch(true), true);
  assert.equal(c1.crouching, true);
  assert.equal(c1.height, 1.0);
  // Walk under beam
  for (let i = 0; i < 60; i++) c1.move([0, 0, 3], DT);
  assert.ok(c1.position[2] > 2.2 && c1.position[2] < 3.8, `expected under beam, got z=${c1.position[2]}`);
  // Attempting to uncrouch under 1.4 m beam must fail safely!
  assert.equal(c1.setCrouch(false), false);
  assert.equal(c1.crouching, true);
  assert.equal(c1.height, 1.0);
  // Walk clear of beam -> uncrouch succeeds!
  for (let i = 0; i < 60; i++) c1.move([0, 0, 3], DT);
  assert.equal(c1.setCrouch(false), true);
  assert.equal(c1.crouching, false);
  assert.equal(c1.height, 1.8);

  // 2. Moving platform velocity inheritance on jump
  const w2 = createSpatialWorld({ fixedDt: DT });
  w2.addBody({ id: 'plat', type: 'kinematic', shape: 'box', halfExtents: [3, 0.25, 3], pos: [0, -0.25, 0] });
  const c2 = createCharacterController(w2, { pos: [0, 0, 0] });
  for (let i = 0; i < 20; i++) {
    w2.setBodyPosition('plat', [(i + 1) * 4 * DT, -0.25, 0]);
    w2.step(DT);
    c2.move([0, 0, 0], DT);
  }
  const xAtJump = c2.position[0];
  // Jump vertically with zero horizontal wish -> should inherit platform +4 m/s X velocity in mid-air!
  c2.move([0, 0, 0], DT, { jump: true });
  for (let i = 0; i < 15; i++) c2.move([0, 0, 0], DT);
  assert.ok(c2.position[0] - xAtJump > 0.7, `Expected inherited horizontal momentum on jump, dx=${c2.position[0] - xAtJump}`);

  // 3. Mutable ignore & mask
  const w3 = createSpatialWorld({ fixedDt: DT });
  w3.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0], layer: 1 });
  w3.addBody({ id: 'gate', type: 'static', shape: 'box', halfExtents: [0.2, 2, 2], pos: [1.5, 2, 0], layer: 2 });
  const c3 = createCharacterController(w3, { pos: [0, 0, 0] });
  for (let i = 0; i < 40; i++) c3.move([3, 0, 0], DT);
  assert.ok(c3.position[0] < 1.1, 'blocked by gate initially');
  c3.addIgnore('gate');
  for (let i = 0; i < 40; i++) c3.move([3, 0, 0], DT);
  assert.ok(c3.position[0] > 2.2, 'passed gate after addIgnore');
  c3.removeIgnore('gate');
  c3.setMask(1); // ignore layer 2 via mask
  for (let i = 0; i < 50; i++) c3.move([-3, 0, 0], DT);
  assert.ok(c3.position[0] < 0.5, 'passed back through gate via setMask(1)');

  // 4. 2-plane acute V-crease corner locks cleanly without jitter/tunneling
  const w4 = createSpatialWorld({ fixedDt: DT });
  w4.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0] });
  w4.addBody({ id: 'wl', type: 'static', shape: 'box', halfExtents: [0.2, 2, 4], pos: [-0.8, 2, 2], quat: eulerToQuat(0, 0.45, 0) });
  w4.addBody({ id: 'wr', type: 'static', shape: 'box', halfExtents: [0.2, 2, 4], pos: [0.8, 2, 2], quat: eulerToQuat(0, -0.45, 0) });
  const c4 = createCharacterController(w4, { pos: [0, 0, -1] });
  for (let i = 0; i < 120; i++) c4.move([0, 0, 4], DT);
  assert.ok(c4.position[2] < 3.6 && Number.isFinite(c4.position[0]) && c4.grounded);

  // 5. StickToFloor: stays 100% glued down a 24-degree ramp (vs airborne bounce with snapDistance: 0)
  const wRamp = createSpatialWorld({ fixedDt: DT });
  wRamp.addBody({ id: 'ramp', type: 'static', shape: 'box', halfExtents: [3, 0.2, 8], pos: [0, 0, 0], quat: eulerToQuat(0.42, 0, 0) });
  // Surface at z = -3 for rotX = +0.42 rad is y = 3 * tan(0.42) + 0.2 / cos(0.42) ~= 1.56 m
  const cRampSnap = createCharacterController(wRamp, { pos: [0, 1.62, -3], snapDistance: 0.45 });
  const cRampNoSnap = createCharacterController(wRamp, { pos: [0, 1.62, -3], snapDistance: 0 });
  for (let i = 0; i < 10; i++) { cRampSnap.move([0, 0, 0], DT); cRampNoSnap.move([0, 0, 0], DT); }
  let snapGrounded = 0, noSnapGrounded = 0;
  for (let i = 0; i < 60; i++) {
    if (cRampSnap.move([0, 0, 4.5], DT).grounded) snapGrounded++;
    if (cRampNoSnap.move([0, 0, 4.5], DT).grounded) noSnapGrounded++;
  }
  assert.equal(snapGrounded, 60, `Expected StickToFloor 60/60 grounded down ramp, got ${snapGrounded}`);
  assert.ok(snapGrounded > noSnapGrounded, `Expected StickToFloor (${snapGrounded}) > no-snap (${noSnapGrounded})`);
});

test('sim/rapier: native interactionGroups, EXCLUDE_SENSORS, and persistent scratch queries', () => {
  const w = createPhysicsWorld({ rapier: RAPIER, gravity: [0, 0, 0] });
  w.addBody({ id: 'sensor_front', type: 'static', shape: 'box', halfExtents: [1, 1, 0.2], pos: [0, 0, 2], sensor: true, layer: 1 });
  w.addBody({ id: 'layer2_mid', type: 'static', shape: 'box', halfExtents: [1, 1, 0.2], pos: [0, 0, 4], layer: 2 });
  w.addBody({ id: 'layer1_back', type: 'static', shape: 'box', halfExtents: [1, 1, 0.2], pos: [0, 0, 6], layer: 1 });
  // Step once so Rapier BVH flushes stale bodies -> exercises native filterGroups + EXCLUDE_SENSORS path!
  w.step(1 / 60);

  // Sensor excluded automatically; mask=1 skips layer2_mid and hits layer1_back
  const r1 = w.raycast([0, 0, 0], [0, 0, 1], 20, { mask: 1 });
  assert.equal(r1.hit, true);
  assert.equal(r1.bodyId, 'layer1_back');
  assert.ok(Math.abs(r1.distance - 5.8) < 1e-3);

  // Single-ignore uses native excludeCollider without callback
  const r2 = w.raycast([0, 0, 0], [0, 0, 1], 20, { ignore: 'layer2_mid' });
  assert.equal(r2.hit, true);
  assert.equal(r2.bodyId, 'layer1_back');

  // CapsuleCast + SphereCast + Overlaps reuse scratch shapes across repeated calls
  const s1 = w.sphereCast([0, 0, 0], [0, 0, 1], 0.3, 20, { mask: 2 });
  assert.equal(s1.hit, true);
  assert.equal(s1.bodyId, 'layer2_mid');
  assert.ok(Math.abs(s1.distance - 3.5) < 1e-3);

  const c1 = w._sweep(0, -0.4, 0, 0.8, 0.3, 0, 0, 1, 20, 1, null);
  assert.ok(c1);
  assert.equal(c1[1], 'layer1_back');
  assert.ok(Math.abs(c1[0] - 5.5) < 1e-3);

  assert.deepEqual(w.overlapSphere([0, 0, 2], 0.5), []); // sensor excluded
  assert.deepEqual(w.overlapBox([0, 0, 4], [0.5, 0.5, 0.5], { mask: 2 }), ['layer2_mid']);
});

test('sim/input: unadjusted pointer lock + fallback, sensitivity, Gamepad API radial deadzone & preventDefault', async () => {
  const listeners = new Map();
  const fakeTarget = {
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type) { listeners.delete(type); },
  };

  let fakePad = { connected: true, id: 'FakePad', axes: [0.05, 0.05, 0.6, -0.5], buttons: [{ pressed: true, value: 1 }, { pressed: false, value: 0 }, { pressed: false, value: 0 }, { pressed: false, value: 0 }, { pressed: false, value: 0 }, { pressed: false, value: 0 }, { pressed: false, value: 0.7 }, { pressed: false, value: 0.9 }] };
  const input = createInputManager(fakeTarget, {
    sensitivity: 2.5,
    gamepadDeadzone: 0.15,
    getGamepads: () => [fakePad],
  });

  // preventDefault called on bound keys, skipped on <INPUT>
  let prevented1 = false, prevented2 = false;
  listeners.get('keydown')({ code: 'Space', target: { tagName: 'CANVAS' }, preventDefault() { prevented1 = true; } });
  listeners.get('keydown')({ code: 'Space', target: { tagName: 'INPUT' }, preventDefault() { prevented2 = true; } });
  assert.equal(prevented1, true);
  assert.equal(prevented2, false);
  assert.equal(input.isDown('jump'), true);

  // Sensitivity scales pointer movement
  listeners.get('pointermove')({ clientX: 10, clientY: 10, movementX: 4, movementY: -2, buttons: 1 });
  const ptr = input.getPointer();
  assert.equal(ptr.dx, 10);
  assert.equal(ptr.dy, -5);
  input.setSensitivity(0.5);
  input.endFrame();
  listeners.get('pointermove')({ clientX: 14, clientY: 12, movementX: 6, movementY: 4, buttons: 1 });
  assert.equal(input.getPointer().dx, 3);
  assert.equal(input.getPointer().dy, 2);

  // Gamepad radial deadzone: [0.05, 0.05] is inside 0.15 deadzone -> [0, 0]
  const gp0 = input.pollGamepads();
  assert.equal(gp0.connected, true);
  assert.deepEqual(gp0.leftStick, [0, 0]);
  assert.ok(gp0.rightStick[0] > 0.5);
  assert.equal(gp0.leftTrigger, 0.7);
  assert.equal(gp0.rightTrigger, 0.9);
  // Push left stick outside deadzone -> feeds getMoveVector() returning [x, z]
  fakePad = { ...fakePad, axes: [0.8, -0.6, 0, 0] };
  input.pollGamepads();
  const mv = input.getMoveVector();
  assert.ok(mv[0] > 0.7 && mv[1] < -0.5, `unexpected gamepad move vector ${mv}`);

  // Pointer lock: unadjustedMovement fallback on NotSupportedError
  const calls = [];
  const fakeEl = {
    requestPointerLock(opts) {
      calls.push(opts);
      if (opts?.unadjustedMovement) return Promise.reject(Object.assign(new Error('not supported'), { name: 'NotSupportedError' }));
      return Promise.resolve();
    },
  };
  const locked = await input.requestPointerLock(fakeEl);
  assert.equal(locked, true);
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[0], { unadjustedMovement: true });
  assert.equal(calls[1], undefined);
  input.dispose();
});

test('sim/walkability: verifyWalkability on walkable scene (stairs + clutter) and blocked doorway', () => {
  // 1. Walkable GelatinScene with floor, two 14 cm stairs, and 10 cm clutter
  const sc = createScene('studio');
  sc.add('floor', makeBoxMesh(12, 0.5, 12), { color: '#777777' }, { pos: [0, -0.5, 0] });
  sc.add('clutter_plank', makeBoxMesh(0.8, 0.05, 0.3), { color: '#886644' }, { pos: [0, 0.05, 2] });
  sc.add('step1', makeBoxMesh(2, 0.07, 0.8), { color: '#888888' }, { pos: [0, 0.07, 4.5] });
  sc.add('step2', makeBoxMesh(2, 0.14, 1.5), { color: '#888888' }, { pos: [0, 0.14, 6.2] });

  const okRes = verifyWalkability(sc, { from: [0, 0.02, 0], to: [0, 0.28, 7], maxSeconds: 10 });
  assert.equal(okRes.ok, true, `Expected walkable scene to pass: ${JSON.stringify(okRes)}`);
  assert.equal(okRes.reached, true);
  assert.equal(okRes.stuckAt, null);
  assert.ok(okRes.pathSamples.length >= 2);
  assert.ok(okRes.steppedUpCount >= 1);

  // 2. Blocked doorway (solid barrier wall across path) -> identifies blocker & generates remediation
  const blocked = createScene('studio');
  blocked.add('floor', makeBoxMesh(12, 0.5, 12), { color: '#777777' }, { pos: [0, -0.5, 0] });
  blocked.add('barrier_wall', makeBoxMesh(4, 1.5, 0.25), { color: '#aa4444' }, { pos: [0, 1.5, 3] });

  const failRes = verifyWalkability(blocked, { from: [0, 0.02, 0], to: [0, 0.02, 6], maxSeconds: 6 });
  assert.equal(failRes.ok, false);
  assert.equal(failRes.reached, false);
  assert.ok(Array.isArray(failRes.stuckAt) && failRes.stuckAt.length === 3);
  assert.ok(failRes.blockingObjectIds.includes('barrier_wall'), `expected barrier_wall in ${JSON.stringify(failRes.blockingObjectIds)}`);
  assert.ok(failRes.remediations.length >= 1);
});
