// The orbit camera: where it stands, how it moves there and what a reset brings back.
import test from 'node:test';
import assert from 'node:assert/strict';
import { OrbitCameraController } from '../src/viewer/camera.mjs';

const near = (a, b, eps, what = '') => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) <= eps, `${what}: ${a}, expected ${b}`));

test('the camera stands where it was put, also right above its target and very close to it', () => {
  for (const eye of [[0, 10, 0], [0, -10, 0], [3, 4, 12], [0.02, 0.01, 0], [0, 0.0004, 0.0003]]) {
    const far = Math.hypot(...eye), state = new OrbitCameraController({ eye, target: [0, 0, 0] }).getCameraState();
    if (far > 1e-3) near(state.eye, eye, far * 2e-4, 'eye');
    near(state.forward, eye.map((v) => -v / far), 2e-4, 'direction');
    assert.ok([...state.viewProjGL].every(Number.isFinite));
  }
  assert.equal(new OrbitCameraController({ distance: 0.01 }).distance, 0.01);
});

test('a reset brings back everything the first picture had', () => {
  const cam = new OrbitCameraController({ eye: [0, 3, 10], target: [0, 1, 0], fovY: 0.9 }), { up, eye, target, fovY, near: n, far } = cam.getCameraState();
  cam.setPose({ eye: [4, 0, 0], target: [1, 1, 1], up: [0, 0, 1], fovY: 0.3, near: 1, far: 7 }); cam.orbit(9, 0.2);
  cam.reset({ immediate: true });
  const now = cam.getCameraState();
  assert.deepEqual([now.up, now.target, now.fovY, now.near, now.far], [up, target, fovY, n, far]); near(now.eye, eye, 1e-9);
});

test('a smooth move takes the short way round', () => {
  const swept = (cam) => { let last = cam.yaw, sum = 0; for (let i = 0; i < 200; i++) { cam.update(1 / 60); sum += Math.abs(cam.yaw - last); last = cam.yaw; } return sum; };
  const at = (degrees) => [10 * Math.sin((degrees * Math.PI) / 180), 0, 10 * Math.cos((degrees * Math.PI) / 180)], opts = { target: [0, 0, 0], reducedMotion: false };
  const cam = new OrbitCameraController({ ...opts, eye: at(170) });
  cam.setPose({ eye: at(-170) }, { immediate: false });
  near([swept(cam)], [(20 * Math.PI) / 180], 1e-3, 'from 170 to -170 degrees'); near(cam.getCameraState().eye, at(-170), 1e-3);
  cam.orbit(6 * Math.PI, 0); swept(cam); cam.reset();
  near([swept(cam)], [(20 * Math.PI) / 180], 1e-3, 'back after three turns');
});
