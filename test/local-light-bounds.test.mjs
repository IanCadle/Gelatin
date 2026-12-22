import test from 'node:test';
import assert from 'node:assert/strict';
import { MAX_LOCAL_SHADOWS, MAX_UNIFORM_LIGHTS, packLights } from '../src/gpu/light-pack.mjs';
import { writeLightsOp } from '../src/gpu/renderer-ops.mjs';
import { PBR_SHADING_INCLUDE_WGSL } from '../src/gpu/pbr-include.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';

const slot = (MAX_UNIFORM_LIGHTS - 1) * 16;
const point = (x, y, z, range) => ({ type: 'point', pos: [x, y, z], range });
function renderer() {
  const writes = [];
  return {
    _settings: { shadows: true }, _localShadows: 0, _localShadowSlices: [],
    _lightData: new Float32Array(256 * 16), _lightMatrices: new Float32Array(MAX_LOCAL_SHADOWS * 16),
    _localShadowMasks: new Uint32Array(MAX_LOCAL_SHADOWS), _uploadBytesFrame: 0,
    device: { queue: { writeBuffer(...args) { writes.push(args); } } }, writes,
    _syncSimpleFlags() {},
    upload(lights, origin = null) {
      this._rteOrigin = origin;
      this._settings.lights = lights;
      writeLightsOp(this);
      return this._lightData;
    },
  };
}

test('uniform lamp bounds contain each RTE-relative light sphere, including the shader minimum range', () => {
  const r = renderer(), offset = 1e9;
  const lights = [point(offset + 1, 0, -4, .001), { enabled: false }, point(offset + 21, 4, 3, 3.26)];
  for (const x of [offset, offset + 8, offset - 512]) {
    const data = r.upload(lights, [x, 0, 0]);
    assert.equal(data[slot + 3], -1);
    assert.equal(data[slot + 15], 0, 'bounds are never an enabled light');
    assert.ok(data[slot] <= offset - x + .75 && data[slot] > offset - x + .74);
    assert.ok(data[slot + 4] >= offset - x + 24.26 && data[slot + 4] < offset - x + 24.27);
    for (const i of [0, 32]) {
      const range = Math.max(data[i + 3], .25);
      for (let axis = 0; axis < 3; axis++) {
        assert.ok(data[slot + axis] <= data[i + axis] - range);
        assert.ok(data[slot + 4 + axis] >= data[i + axis] + range);
      }
    }
  }
  assert.equal(r.writes.length, 0, 'no new storage-buffer traffic');
});

test('directional, empty, single, full and clustered lists cannot reuse stale uniform bounds', () => {
  const r = renderer(), lamps = Array.from({ length: 9 }, (_, i) => point(i, 1, -2, 3));
  for (const other of [[], [lamps[0]], [{ enabled: false }, { enabled: false }],
    [lamps[1], { type: 'directional', dir: [0, -1, 0] }], lamps.slice(0, 8), lamps]) {
    const data = r.upload(lamps.slice(0, 7));
    assert.equal(data[slot + 3], -1);
    r.upload(other);
    if (other.length < 8) assert.ok(data.subarray(slot, slot + 16).every(v => v === 0));
    else assert.deepEqual(Array.from(data.subarray(slot, slot + 4)), [7, 1, -2, 3]);
  }
  assert.equal(r.writes.length, 1);
  assert.equal(r.writes[0][4], 9 * 16, 'cluster upload contains exactly the nine active records');
});

test('local shadow slices, projection matrices and active lamp records are unchanged', () => {
  const r = renderer();
  const lights = [{ ...point(4, 7, 8, 3), castShadow: true },
    { type: 'spot', pos: [7, 2, 9], dir: [0, -1, 0], range: 4, castShadow: true }];
  const origin = [4, 1, 9], packed = new Float32Array(32), matrices = new Float32Array(r._lightMatrices.length);
  const count = packLights(lights, true, packed, matrices, origin);
  const data = r.upload(lights, origin);
  assert.equal(data[slot + 3], -1);
  assert.equal(count, 7);
  assert.equal(r._localShadows, count);
  assert.deepEqual(data.subarray(0, 32), packed);
  assert.deepEqual(r._lightMatrices, matrices);
});

test('the PBR shader guards only the small uniform loop, including light cookies and strand receivers', () => {
  const code = injectSunVisWgsl(injectLightExtWgsl(PBR_SHADING_INCLUDE_WGSL));
  assert.match(code, /tl<2u\|\|tl>=8u\|\|lo\.w!=-1\.0\|\|\(all\(wp>=lo\.xyz\)&&all\(wp<=u_frame\.lights\[7\]\.colorPower\.xyz\)\)/);
  assert.match(code, /evPtFastExt\(u_frame\.lights\[li\]/);
  assert.match(code, /g4_curLi=i32\(li\);dR\+=evPtFast/);
  assert.match(code, /evPtFastExt\(clusterLights\[cI\]/);
});
