import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeMaterial } from '../src/core/material.mjs';
import { packMaterialGpu } from '../src/gpu/material-pack.mjs';
import { buildLeanDirectPbrWgsl } from '../src/gpu/pbr-include.mjs';
import {
  PBR_SCATTER_WGSL, PBR_SCATTER_DIRECT_WGSL, LEAF_SCATTER_WGSL,
  SHADOW_SCATTER_WGSL, SHADOW_SCATTER_RANGE_WGSL, PICK_SCATTER_WGSL,
} from '../src/gpu/extra-shaders.mjs';

test('scatter collapse is opt-in and preserves all surface and clipping flags', () => {
  function packed(scatterCollapse) {
    const m = normalizeMaterial({
      id: 'detail', doubleSided: true, ssss: true, clipIntersection: true,
      sheenColor: [.12, .54, .21], ...(scatterCollapse === undefined ? {} : { scatterCollapse }),
    });
    return packMaterialGpu(m, new Float32Array(40), 0, { clipMask: 61 });
  }
  const off = packed();
  assert.deepEqual(off, packed(false));
  assert.equal(off[38] & 128, 0);
  off[38] |= 128;
  assert.deepEqual(off, packed(true));
});

test('all WebGPU scatter passes use the same vertex and placement for optional detail', () => {
  for (const shader of [PBR_SCATTER_WGSL, PBR_SCATTER_DIRECT_WGSL, LEAF_SCATTER_WGSL,
    buildLeanDirectPbrWgsl(0, true), SHADOW_SCATTER_WGSL, SHADOW_SCATTER_RANGE_WGSL, PICK_SCATTER_WGSL]) {
    assert.match(shader, /a\.w<0\.0&&\(u32\(m\.windFlags\.z\)&128u\)!=0u/);
    assert.match(shader, /distance\(r\.posScale\.xyz,f\.camPosTime\.xyz\)/);
    assert.match(shader, /mix\(p,a\.xyz,smoothstep\(0\.48\*endDistance,endDistance,d\)\)/);
    assert.match(shader, /scWp\(r,(?:q|uScQ\(r\)),v\.position,v\.attr,(?:m|materials\[mid\]),u_frame\)/);
    if (shader.includes('vs_pbr_scatter(')) assert.match(shader, /scSurface\(v\.attr,m\)/);
  }
});
