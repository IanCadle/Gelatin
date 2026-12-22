import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeMaterial } from '../src/core/material.mjs';
import { packMaterialGpu } from '../src/gpu/material-pack.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { packGlMat } from '../src/viewer/viewer-io.mjs';

test('HDR vertex irradiance preserves independent material flags, clips and texture flags', () => {
  const props = { doubleSided:true, clipIntersection:true, sheenColor:[1,1,1], deriveRoughness:true };
  const pack = (p) => packMaterialGpu(normalizeMaterial(p),new Float32Array(40),0,{
    clipMask:63, images:{layer:3,flags:129},
  });
  const orig = pack(props), lit = pack({...props, vertexIrradiance:true});
  assert.equal(lit[38],orig[38] | 8388608);
  lit[38] -= 8388608;
  assert.deepEqual(lit,orig);
  for (const misuse of [{wind:0.2},{scatterCollapse:true}]) {
    assert.equal(pack({...misuse,vertexIrradiance:true})[38] & 8388608,0);
  }
});

test('linear baked irradiance and sky visibility affect indirect diffuse and specular only', () => {
  assert.match(PBR_MESH_WGSL,/let baked=\(xF&8388608u\)!=0u&&i.attr.w< -0.5/);
  assert.match(PBR_MESH_WGSL,/let skyVis=clamp\(-i.attr.w-1.0,0.0,1.0\)/);
  assert.match(PBR_MESH_WGSL,/let room=max\(i.attr.xyz,vec3f\(0.0\)\)\*\(INV_PI\/aS\)/);
  assert.match(PBR_MESH_WGSL,/di=di\*skyVis\+room/);
  assert.match(PBR_MESH_WGSL,/return g4_room.xyz\+outside\*g4_room.w/);
});

test('WebGL2 uses a separate irradiance flag above all map channels',()=>{
  const all=Array(8).fill({});
  const pack=(p)=>packGlMat(normalizeMaterial(p),all)[38];
  assert.equal(pack({vertexIrradiance:true}),pack({})|256);
  assert.equal(pack({vertexIrradiance:true,wind:.32}),pack({}));
  assert.equal(pack({vertexIrradiance:true,scatterCollapse:true}),pack({}));
});
