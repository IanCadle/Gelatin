import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';

install();
const image = (w=8) => ({width:w,height:8,rgba:new Uint8Array(w*8*4).fill(127)});
const depth = (tex) => tex.depthOrArrayLayers ?? tex.d.size[2];
async function open(compactTextures,maxExternalTextureSize,useBase=false) {
  const scene = createScene('outdoor'), mesh = geom.sphere(.5,8,5);
  const add = (id, props={}) => scene.add(id,mesh,{baseColorTexture:image(),...props});
  add('colour',{baseColorTexture:image(2048)});
  add('normal',{normalTexture:image()});
  add('orm',{metallicRoughnessTexture:image()});
  add('other');
  add('thin',{thicknessTexture:image()});
  if(useBase) scene.add('wall',mesh,{texture:'plaster'});
  const r=new WebGpuCinemaRenderer({msaa:1,compactTextures,maxExternalTextureSize,shadows:false});
  await r.init(canvas());await r.setScene(scene);await r.whenTexturesReady();await r.whenReady();
  return r;
}

test('large static atlas trims spare and unused map layers while splitting small maps off 2K',async()=>{
  const r=await open(true);
  try{
    const t=r._textures, arrays=t.arrays, small=t.smallArrays;
    assert.equal(arrays.size,2048);
    assert.equal(arrays.layerCount,1);
    assert.ok(small && small.size<=1024);
    assert.equal(small.layerCount,5);
    assert.equal(depth(small.ormArray),3);
    assert.equal(depth(small.normalArray),4);
    for(const s of t.sets){
      const page = s.small ? small : arrays;
      assert.ok(s.baseLayer+s.size<=page.layerCount);
      if(s.thick||s.mr) assert.ok(s.baseLayer+s.size<=depth(page.ormArray));
      if(s.normal) assert.ok(s.baseLayer<depth(page.normalArray));
    }
    assert.equal(r.updateMaterial('other',{occlusionTexture:image()}),true);
    await r.whenTexturesReady();await r.whenReady();
    const rec=r._world.records.find('other');
    assert.ok(rec.material.images.layer<depth(t.smallArrays.ormArray));
    assert.equal(rec.material.images.flags & 128,0);
    assert.deepEqual(log.errors,[]);
  }finally{r.dispose()}
});

test('normal atlas allocation retains spare layers for live editing',async()=>{
  const r=await open(false);
  try{assert.equal(r._textures.arrays.layerCount,14)}finally{r.dispose()}
});

test('external map limit shrinks large image layers on mobile without dropping maps',async()=>{
  const r=await open(true,1200);
  try {
    const a=r._textures.arrays;
    assert.equal(a.size,1024);
    assert.equal(a.layerCount,6);
    assert.equal(depth(a.normalArray),4);
    assert.equal(depth(a.ormArray),3);
    assert.equal(r._textures.wantedSize(false),1024);
    assert.deepEqual(log.errors,[]);
  } finally {r.dispose()}
});

test('capped compact atlas separates original baked maps from imported colour and normal maps',async()=>{
  const r=await open(true,512,true);
  try {
    const textures=r._textures, a=textures.arrays;
    assert.ok(textures.separate);
    assert.equal(textures.views().main,textures.baker);
    assert.equal(textures.views().ext,a);
    assert.equal(a.size,512);
    assert.equal(a.layerCount,6);
    assert.equal(depth(a.normalArray),4);
    assert.equal(depth(a.ormArray),3);
    assert.deepEqual(log.errors,[]);
  } finally {r.dispose()}
});

test('compact photographic arrays with built-in base layers keep 2K sharp and move small pictures into the base page',async()=>{
  const scene=createScene('outdoor'),mesh=geom.sphere(.35,8,5)
  scene.add('base',mesh,{texture:'plaster'})
  for(let i=0;i<25;i++)scene.add('external'+i,mesh,{baseColorTexture:image(i?8:2048)})
  const r=new WebGpuCinemaRenderer({msaa:1,compactTextures:true,maxExternalTextureSize:2048,shadows:false})
  try{
    await r.init(canvas());await r.setScene(scene);await r.whenTexturesReady();await r.whenReady()
    const t=r._textures
    assert.equal(t.arrays.size,2048)
    assert.equal(t.arrays.layerCount,1)
    assert.ok(t.smallArrays && t.smallArrays.size<=1024)
    assert.equal(t.smallArrays.baseCount,r.pbrBaker.layerCount)
    assert.equal(t.smallArrays.layerCount,t.smallArrays.baseCount+24)
    assert.deepEqual(log.errors,[])
  }finally{r.dispose()}
})
