// Phase 14 regression tests: Surgical Img2Gelatin Upgrade #1 — Off-Axis Photographic Camera (`principalOffset` + `roll`).
// Covers `mat4.perspectiveGL`, `mat4.perspectiveReversedZ`, `applyCameraRoll`, `frustumFromViewProj`,
// `OrbitCameraController`, `cameraProblems` (IR), `WebGpuCinemaRenderer` (TAA additive jitter + sky/frustum),
// `WebGl2FallbackRenderer` (IVP sky unprojection + raw descriptor), and `renderSoftware` pixel-accurate centroid + sky shift.

import test from 'node:test';
import assert from 'node:assert/strict';
import { applyCameraRoll, createScene, frustumFromViewProj, mat4, vec3 } from '../src/core/index.mjs';
import { sphere } from '../src/geom/shapes.mjs';
import { createIR, materializeIRToScene } from '../src/ir/index.mjs';
import { cameraProblems } from '../src/ir/scene.mjs';
import { OrbitCameraController } from '../src/viewer/camera.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';

function projectPoint(m, p) {
  const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
  const y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
  const z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  return [x / w, y / w, z / w, w];
}

function unprojectDir(invVp, ndcX, ndcY, ndcZ, eye = [0, 0, 0]) {
  const x = invVp[0] * ndcX + invVp[4] * ndcY + invVp[8] * ndcZ + invVp[12];
  const y = invVp[1] * ndcX + invVp[5] * ndcY + invVp[9] * ndcZ + invVp[13];
  const z = invVp[2] * ndcX + invVp[6] * ndcY + invVp[10] * ndcZ + invVp[14];
  const w = invVp[3] * ndcX + invVp[7] * ndcY + invVp[11] * ndcZ + invVp[15];
  return vec3.normalize([x / w - eye[0], y / w - eye[1], z / w - eye[2]]);
}

function insidePlanes(planes, p) {
  for (let i = 0; i < 24; i += 4) {
    if (planes[i] * p[0] + planes[i + 1] * p[1] + planes[i + 2] * p[2] + planes[i + 3] < -1e-5) return false;
  }
  return true;
}

test('off-axis mat4.perspectiveGL & perspectiveReversedZ project (0,0,-d) to exact (ox, oy) -> (cx, cy)', () => {
  const W = 640, H = 480, aspect = W / H;
  const fovY = (50 * Math.PI) / 180;
  const near = 0.1, far = 200;
  const cases = [
    [0.5 * W, 0.5 * H],
    [0.72 * W, 0.35 * H],
    [0.18 * W, 0.81 * H],
    [0.88 * W, 0.14 * H],
  ];

  for (const [cx, cy] of cases) {
    const ox = (2 * cx) / W - 1;
    const oy = 1 - (2 * cy) / H;
    const offset = [ox, oy];

    const pGL = mat4.perspectiveGL(fovY, aspect, near, far, new Float32Array(16), offset);
    const pRZ = mat4.perspectiveReversedZ(fovY, aspect, near, far, new Float32Array(16), offset);
    const pRZInf = mat4.perspectiveReversedZ(fovY, aspect, near, Infinity, new Float32Array(16), offset);
    // Shorthand 5th-arg principalOffset form
    const pGLShort = mat4.perspectiveGL(fovY, aspect, near, far, offset);
    const pRZShort = mat4.perspectiveReversedZ(fovY, aspect, near, far, offset);

    for (const P of [pGL, pRZ, pRZInf, pGLShort, pRZShort]) {
      assert.ok(Math.abs(P[8] - (-ox)) < 1e-6, `P[8] expected ${-ox}, got ${P[8]}`);
      assert.ok(Math.abs(P[9] - (-oy)) < 1e-6, `P[9] expected ${-oy}, got ${P[9]}`);
      assert.equal(P[11], -1);

      for (const d of [0.5, 5, 42]) {
        const [xNdc, yNdc] = projectPoint(P, [0, 0, -d]);
        const xPx = (xNdc * 0.5 + 0.5) * W;
        const yPx = (0.5 - yNdc * 0.5) * H;
        assert.ok(Math.abs(xNdc - ox) < 1e-6, `xNdc ${xNdc} != ${ox}`);
        assert.ok(Math.abs(yNdc - oy) < 1e-6, `yNdc ${yNdc} != ${oy}`);
        assert.ok(Math.abs(xPx - cx) < 1e-3, `xPx ${xPx} != ${cx}`);
        assert.ok(Math.abs(yPx - cy) < 1e-3, `yPx ${yPx} != ${cy}`);
      }
    }
  }

  // Backward-compatible default [0, 0]
  const pDefault = mat4.perspectiveGL(fovY, aspect, near, far);
  assert.equal(pDefault[8], 0);
  assert.equal(pDefault[9], 0);
});

test('camera roll rotates up right-handedly about normalize(target - eye) without double-rolling on round-trip', () => {
  // Looking down -Z from (0, 0, 5) to (0, 0, 0): axis k = (0, 0, -1), up = (0, 1, 0).
  // Right-handed Rodrigues rotation by +pi/2 around k = (0,0,-1): k x u = (1, 0, 0)!
  const rolled90 = applyCameraRoll([0, 0, 5], [0, 0, 0], [0, 1, 0], Math.PI / 2);
  assert.ok(Math.abs(rolled90[0] - 1) < 1e-6);
  assert.ok(Math.abs(rolled90[1] - 0) < 1e-6);
  assert.ok(Math.abs(rolled90[2] - 0) < 1e-6);

  // Arbitrary oblique view axis
  const eye = [3, 4, 7], target = [-1, 1, 2], roll = 0.63;
  const k = vec3.normalize(vec3.sub(target, eye));
  const u0 = [0, 1, 0];
  const uRolled = applyCameraRoll(eye, target, u0, roll);
  const cos = Math.cos(roll), sin = Math.sin(roll);
  const expected = vec3.add(
    vec3.add(vec3.scale(u0, cos), vec3.scale(vec3.cross(k, u0), sin)),
    vec3.scale(k, vec3.dot(k, u0) * (1 - cos)),
  );
  assert.ok(vec3.dist(uRolled, expected) < 1e-6);

  // OrbitCameraController persists & round-trips principalOffset and roll with ZERO double-roll
  const cam = new OrbitCameraController({
    eye, target, up: [0, 1, 0], fovDeg: 52, aspect: 16 / 9,
    principalOffset: [0.35, -0.22], roll, reducedMotion: true,
  });
  const s1 = cam.getState();
  assert.ok(Math.abs(s1.roll - roll) < 1e-6);
  assert.ok(Math.abs(s1.principalOffset[0] - 0.35) < 1e-6);
  assert.ok(Math.abs(s1.principalOffset[1] - (-0.22)) < 1e-6);
  assert.ok(vec3.dist(s1.up, expected) < 1e-6);
  // Check camera right and orthogonal view-up frame match Rodrigues-rolled up
  const expectedRight = vec3.normalize(vec3.cross(k, expected));
  const expectedViewUp = vec3.cross(expectedRight, k);
  const viewUp = [s1.view[1], s1.view[5], s1.view[9]];
  assert.ok(vec3.dist(s1.right, expectedRight) < 1e-5);
  assert.ok(vec3.dist(viewUp, expectedViewUp) < 1e-5);

  // Round-trip setState(getState()) must NOT double-apply roll!
  cam.setState(s1, { immediate: true });
  const s2 = cam.getState();
  assert.ok(Math.abs(s2.roll - roll) < 1e-6);
  assert.ok(vec3.dist(s2.right, s1.right) < 1e-5);
  assert.ok(vec3.dist(s2.up, s1.up) < 1e-5);
  assert.ok(Math.abs(s2.projGL[8] - (-0.35)) < 1e-6);
  assert.ok(Math.abs(s2.projGL[9] - 0.22) < 1e-6);

  // Save home, mutate, and reset restores principalOffset & roll cleanly
  cam.saveHome();
  cam.setPose({ principalOffset: [-0.4, 0.5], roll: -0.9 }, { immediate: true });
  const s3 = cam.getCameraState();
  assert.ok(Math.abs(s3.principalOffset[0] - (-0.4)) < 1e-6);
  assert.ok(Math.abs(s3.roll - (-0.9)) < 1e-6);
  cam.reset({ immediate: true });
  const sReset = cam.getState();
  assert.ok(Math.abs(sReset.principalOffset[0] - 0.35) < 1e-6);
  assert.ok(Math.abs(sReset.principalOffset[1] - (-0.22)) < 1e-6);
  assert.ok(Math.abs(sReset.roll - roll) < 1e-6);
  cam.dispose();
});

test('frustumFromViewProj accurately classifies points inside and outside shifted off-axis frustums', () => {
  const fovY = (60 * Math.PI) / 180, aspect = 1.5, near = 0.5, far = 100;
  // Strong right-shift: optical axis lands at x_ndc = +0.6 (near right edge of screen).
  // Left view-space boundary at z = -10 extends far to the left; right boundary is tightly compressed!
  const ox = 0.6, oy = -0.35;
  const view = mat4.lookAt([0, 0, 0], [0, 0, -1], [0, 1, 0]);
  const tanY = Math.tan(fovY * 0.5), tanX = tanY * aspect;
  const d = 10;
  // View-space bounds at z = -d: x in [d * tanX * (-1 - ox), d * tanX * (1 - ox)], y in [d * tanY * (-1 - oy), d * tanY * (1 - oy)]
  const xMin = d * tanX * (-1 - ox), xMax = d * tanX * (1 - ox);
  const yMin = d * tanY * (-1 - oy), yMax = d * tanY * (1 - oy);

  for (const [label, reversedZ, proj] of [
    ['Reversed-Z finite', true, mat4.perspectiveReversedZ(fovY, aspect, near, far, new Float32Array(16), [ox, oy])],
    ['Reversed-Z infinite', true, mat4.perspectiveReversedZ(fovY, aspect, near, Infinity, new Float32Array(16), [ox, oy])],
    ['GL', false, mat4.perspectiveGL(fovY, aspect, near, far, new Float32Array(16), [ox, oy])],
  ]) {
    const vp = mat4.multiply(proj, view);
    const planes = frustumFromViewProj(vp, { reversedZ });

    // Point deep on the expanded left side (would be OUTSIDE a symmetric frustum where xMin_sym = -d*tanX!)
    const expandedLeft = [xMin + 0.5, (yMin + yMax) * 0.5, -d];
    assert.ok(expandedLeft[0] < -d * tanX, 'sanity: point lies outside symmetric frustum');
    assert.equal(insidePlanes(planes, expandedLeft), true, `${label}: expanded left side must be inside`);

    // Point just outside the expanded left edge
    assert.equal(insidePlanes(planes, [xMin - 0.5, 0, -d]), false, `${label}: beyond left plane must be outside`);

    // Point on the compressed right side that WOULD be inside a symmetric frustum, but is OUTSIDE the shifted frustum!
    const clippedRight = [xMax + 0.5, (yMin + yMax) * 0.5, -d];
    assert.ok(clippedRight[0] < d * tanX, 'sanity: point lies inside symmetric frustum');
    assert.equal(insidePlanes(planes, clippedRight), false, `${label}: beyond compressed right plane must be outside`);

    // Inside near/far + just inside compressed right edge
    assert.equal(insidePlanes(planes, [xMax - 0.5, yMax - 0.5, -d]), true, `${label}: inside top-right corner`);
    assert.equal(insidePlanes(planes, [0, 0, -near - 0.2]), true, `${label}: just past near`);
    assert.equal(insidePlanes(planes, [0, 0, -near + 0.2]), false, `${label}: in front of near`);
    if (label !== 'Reversed-Z infinite') {
      assert.equal(insidePlanes(planes, [0, 0, -far - 5]), false, `${label}: beyond far`);
    } else {
      assert.equal(insidePlanes(planes, [0, 0, -10000]), true, `${label}: distant point stays inside infinite far`);
    }
  }
});

test('WebGpuCinemaRenderer: off-axis principalOffset + additive TAA Halton jitter + sky ray parity', async (t) => {
  install();
  t.mock.method(console, 'warn', () => {});
  const W = 320, H = 180;
  const r = new WebGpuCinemaRenderer({ taa: true, ssao: false, ssgi: false, shadows: false, msaa: 1 });
  await r.init(canvas(W, H));
  t.after(() => r.dispose());

  const scene = createScene({ preset: 'day' });
  scene.add('ball', sphere(0.5, 16, 12), { color: '#cc3344' }, { pos: [0, 0, 0] });
  r.setScene(scene);

  const ox = 0.44, oy = -0.26;
  const cam = { eye: [0, 0, 5], target: [0, 0, 0], up: [0, 1, 0], fovY: (50 * Math.PI) / 180, near: 0.1, far: 100, principalOffset: [ox, oy], roll: 0.3 };
  log.errors.length = 0;
  // First render + whenTexturesReady ensures lazy HDR/TAA pipeline finishes compiling, then render frame with non-zero Halton jitter.
  r.render(cam, 0);
  await r.whenTexturesReady();
  r.render(cam, 1 / 60);
  assert.deepEqual(log.errors, [], 'fake-gpu reported zero validation errors');

  const f = new Float32Array(r._frameData);
  const vp = f.subarray(0, 16);
  const invVp = f.subarray(16, 32);
  const steady = r._steadyViewProj;
  const jx = f[318], jy = f[319]; // postParams.zw = [jx, jy]
  assert.ok(Math.abs(jx) > 1e-6 && Math.abs(jy) > 1e-6, `TAA Halton jitter should be non-zero, got (${jx}, ${jy})`);

  // Optical axis target (0,0,0) at view (0,0,-5) must project to steady (ox, oy) and jittered (ox + jx, oy + jy)!
  const [sx, sy] = projectPoint(steady, [0, 0, 0]);
  const [tx, ty] = projectPoint(vp, [0, 0, 0]);
  assert.ok(Math.abs(sx - ox) < 1e-5, `steady NDC x ${sx} != ${ox}`);
  assert.ok(Math.abs(sy - oy) < 1e-5, `steady NDC y ${sy} != ${oy}`);
  assert.ok(Math.abs(tx - (ox + jx)) < 1e-5, `jittered NDC x ${tx} != ox+jx (${ox + jx})`);
  assert.ok(Math.abs(ty - (oy + jy)) < 1e-5, `jittered NDC y ${ty} != oy+jy (${oy + jy})`);

  // Verify additive projection matrix column 2: P_jit = vp * inv(V) has P_jit[8] === -ox - jx, P_jit[9] === -oy - jy
  const rolledUp = applyCameraRoll(cam.eye, cam.target, cam.up, cam.roll);
  const view = mat4.lookAt(cam.eye, cam.target, rolledUp);
  const pJit = mat4.multiply(vp, mat4.invert(view));
  assert.ok(Math.abs(pJit[8] - (-ox - jx)) < 1e-5, `P_jit[8] ${pJit[8]} != ${-ox - jx}`);
  assert.ok(Math.abs(pJit[9] - (-oy - jy)) < 1e-5, `P_jit[9] ${pJit[9]} != ${-oy - jy}`);

  // Verify sky ray basis (camFwdFov + ndc.x*camRightNear + ndc.y*camUpFar) matches steady invViewProj unprojection across screen!
  const steadyInv = mat4.invert(steady);
  const rightSpan = [f[52], f[53], f[54]];
  const upSpan = [f[56], f[57], f[58]];
  const fwdBase = [f[60], f[61], f[62]];
  for (const [nx, ny] of [[ox, oy], [0, 0], [-0.8, 0.7], [0.9, -0.6]]) {
    const skyRay = vec3.normalize([
      fwdBase[0] + nx * rightSpan[0] + ny * upSpan[0],
      fwdBase[1] + nx * rightSpan[1] + ny * upSpan[1],
      fwdBase[2] + nx * rightSpan[2] + ny * upSpan[2],
    ]);
    const unprojRay = unprojectDir(steadyInv, nx, ny, 0.5, cam.eye);
    assert.ok(vec3.dist(skyRay, unprojRay) < 1e-5, `WebGPU sky ray mismatch at (${nx}, ${ny})`);
  }
  // And jittered invViewProj unprojects (ox + jx, oy + jy) straight down the optical axis (0, 0, -1)!
  const optRay = unprojectDir(invVp, ox + jx, oy + jy, 0.5, cam.eye);
  assert.ok(vec3.dist(optRay, [0, 0, -1]) < 1e-5, `invViewProj optical ray ${optRay} != [0,0,-1]`);
});

test('WebGl2FallbackRenderer: off-axis principalOffset + roll emit exact IVP sky unprojection matrix', async (t) => {
  t.mock.method(console, 'warn', () => {});
  const c = webgl2Canvas(320, 180);
  const r = new WebGl2FallbackRenderer({ shadowSize: 0 });
  await r.init(c);
  t.after(() => r.dispose());

  const scene = createScene({ preset: 'day' });
  scene.add('ball', sphere(0.5, 16, 12), { color: '#cc3344' }, { pos: [0, 0, 0] });
  r.setScene(scene);

  const ox = -0.32, oy = 0.41, roll = -0.45;
  r.render({ eye: [0, 0, 5], target: [0, 0, 0], up: [0, 1, 0], fovY: (50 * Math.PI) / 180, near: 0.1, far: 100, principalOffset: [ox, oy], roll }, 0);
  assert.deepEqual(c.gl.errors, []);

  // Locate the sky fullscreen-triangle drawArrays(3) and verify IVP unprojects (ox, oy) -> (0, 0, -1)
  const skyCall = c.gl.calls.find((call) => call.kind === 'drawArrays' && call.count === 3 && call.uniforms.has('IVP'));
  assert.ok(skyCall, 'WebGL2 sky pass must upload IVP uniform');
  const ivp = skyCall.uniforms.get('IVP');
  const optDir = unprojectDir(ivp, ox, oy, 0);
  assert.ok(vec3.dist(optDir, [0, 0, -1]) < 1e-5, `WebGL2 sky IVP optical dir ${optDir} != [0,0,-1]`);

  // Also verify off-center pixel matches full inv(projGL * view) sky ray
  const rolledUp = applyCameraRoll([0, 0, 5], [0, 0, 0], [0, 1, 0], roll);
  const view = mat4.lookAt([0, 0, 5], [0, 0, 0], rolledUp);
  const projGL = mat4.perspectiveGL((50 * Math.PI) / 180, 320 / 180, 0.1, 100, new Float32Array(16), [ox, oy]);
  const fullInv = mat4.invert(mat4.multiply(projGL, view));
  for (const [nx, ny] of [[0, 0], [0.7, -0.5], [-0.6, 0.8]]) {
    const a = unprojectDir(ivp, nx, ny, 0);
    const b = unprojectDir(fullInv, nx, ny, 0, [0, 0, 5]);
    assert.ok(vec3.dist(a, b) < 1e-5, `WebGL2 IVP sky ray mismatch at (${nx}, ${ny})`);
  }
});

test('renderSoftware: principalOffset shifts rendered sphere centroid to exact (cx, cy) (< 1 px) and shifts sky consistently', () => {
  const W = 160, H = 120;
  const cx = 0.72 * W, cy = 0.35 * H;
  const ox = (2 * cx) / W - 1;
  const oy = 1 - (2 * cy) / H;

  const scene = createScene({ preset: 'day', sunAzimuth: 180, sunElevation: 8 });
  scene.add('ball', sphere(0.55, 24, 16), { color: '#e63946' }, { pos: [0, 0, 0] });

  const offCam = {
    eye: [0, 0, 5], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 50, near: 0.1, far: 100,
    principalOffset: [ox, oy],
  };
  const out = renderSoftware(scene, offCam, { width: W, height: H });

  // Measure sphere pixel centroid from pickIds
  let sumX = 0, sumY = 0, count = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (out.pickIds[y * W + x] !== 0) {
        sumX += x + 0.5;
        sumY += y + 0.5;
        count++;
      }
    }
  }
  assert.ok(count > 50, `sphere should cover > 50 pixels, got ${count}`);
  const meanX = sumX / count, meanY = sumY / count;
  assert.ok(Math.abs(meanX - cx) < 1.0, `sphere centroid X ${meanX.toFixed(2)} != target ${cx.toFixed(2)}`);
  assert.ok(Math.abs(meanY - cy) < 1.0, `sphere centroid Y ${meanY.toFixed(2)} != target ${cy.toFixed(2)}`);

  // Verify sky unprojection shifted consistently: render empty sky with sun well above horizon along -Z (sunAzimuth=180, sunElevation=8)
  // and compare the brightest sun-disk pixel against the exact off-axis projection of the sun direction!
  const skyScene = createScene({ preset: 'day', sunAzimuth: 180, sunElevation: 8 });
  const skyOut = renderSoftware(skyScene, offCam, { width: W, height: H });
  const elev = (8 * Math.PI) / 180;
  const sunWorld = [0, Math.sin(elev) * 50, 5 - Math.cos(elev) * 50];
  const [sunNdcX, sunNdcY] = projectPoint(skyOut.camera.viewProjGL, sunWorld);
  const expectedSunX = (sunNdcX * 0.5 + 0.5) * W;
  const expectedSunY = (0.5 - sunNdcY * 0.5) * H;
  let bestLum = -1;
  for (let i = 0; i < W * H * 4; i += 4) {
    const lum = skyOut.rgba[i] + skyOut.rgba[i + 1] + skyOut.rgba[i + 2];
    if (lum > bestLum) bestLum = lum;
  }
  let sunSumX = 0, sunSumY = 0, sunCount = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const lum = skyOut.rgba[i] + skyOut.rgba[i + 1] + skyOut.rgba[i + 2];
      if (lum >= bestLum - 2) { sunSumX += x + 0.5; sunSumY += y + 0.5; sunCount++; }
    }
  }
  const bestX = sunSumX / sunCount, bestY = sunSumY / sunCount;
  assert.ok(Math.abs(bestX - expectedSunX) < 1.0, `sky sun peak X ${bestX.toFixed(2)} != ${expectedSunX.toFixed(2)}`);
  assert.ok(Math.abs(bestY - expectedSunY) < 1.0, `sky sun peak Y ${bestY.toFixed(2)} != ${expectedSunY.toFixed(2)}`);

  // Verify roll rotates an elongated box on screen by 90 deg cleanly
  const barScene = createScene({ preset: 'studio' });
  barScene.add('bar', sphere(0.5, 16, 12), { color: '#ffffff' }, { pos: [0, 0, 0], scale: [3.0, 0.4, 0.4] });
  const flat = renderSoftware(barScene, { eye: [0, 0, 5], target: [0, 0, 0], fovDeg: 50, roll: 0 }, { width: 120, height: 120 });
  const tilted = renderSoftware(barScene, { eye: [0, 0, 5], target: [0, 0, 0], fovDeg: 50, roll: Math.PI / 2 }, { width: 120, height: 120 });
  const span = (img) => {
    let x0 = 1e9, x1 = -1, y0 = 1e9, y1 = -1;
    for (let y = 0; y < 120; y++) for (let x = 0; x < 120; x++) if (img.pickIds[y * 120 + x]) {
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    return [x1 - x0, y1 - y0];
  };
  const [fw, fh] = span(flat);
  const [tw, th] = span(tilted);
  assert.ok(fw > fh * 3, `unrolled bar should be wide (${fw}x${fh})`);
  assert.ok(th > tw * 3, `90-deg rolled bar should be tall (${tw}x${th})`);
});

test('IR cameraProblems & materializeIRToScene accept and forward principalOffset and roll', () => {
  const validCam = { eye: [0, 2, 6], target: [0, 0, 0], fovDeg: 48, principalOffset: [0.25, -0.15], roll: 0.2 };
  assert.deepEqual(cameraProblems(validCam), []);

  // Invalid principalOffset and roll must produce clear CAMERA problems
  const badOffset = cameraProblems({ ...validCam, principalOffset: [0.1] });
  assert.ok(badOffset.some((p) => p.code === 'CAMERA' && /principalOffset/.test(p.message)));
  const badRoll = cameraProblems({ ...validCam, roll: Number.NaN });
  assert.ok(badRoll.some((p) => p.code === 'CAMERA' && /roll/.test(p.message)));

  const ir = createIR({
    base: { box: { generator: 'bevelBox', params: { width: 1, height: 1, depth: 1 } } },
    meta: { camera: validCam },
  });
  const scene = materializeIRToScene(ir);
  assert.deepEqual(scene.camera.principalOffset, [0.25, -0.15]);
  assert.equal(scene.camera.roll, 0.2);
});
