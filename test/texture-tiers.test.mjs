import test from 'node:test'
import assert from 'node:assert/strict'
import {install,canvas,log} from './helpers/fake-gpu.mjs'
import {createScene,geom} from '../src/index.mjs'
import {WebGpuCinemaRenderer} from '../src/gpu/renderer.mjs'
install()
test('compact mixed-size images keep their own slots and survive edits and disposal',async()=>{
 const scene=createScene('outdoor'),mesh=geom.sphere(.3,8,5)
 const image=w=>({width:w,height:8,rgba:new Uint8Array(w*8*4).fill(128)})
 for(let i=0;i<14;i++)scene.add('small'+i,mesh,{baseColorTexture:image(256),normalTexture:image(512)})
 scene.add('large',mesh,{baseColorTexture:image(2048),normalTexture:image(2048),metallicRoughnessTexture:image(1024)})
 const r=new WebGpuCinemaRenderer({msaa:1,compactTextures:true,shadows:false})
 try{
  await r.init(canvas());await r.setScene(scene);await r.whenTexturesReady();await r.whenReady()
  const t=r._textures
  assert.equal(t.views().main.size,1024)
  assert.equal(t.views().main.layerCount,14)
  assert.equal(t.views().ext.size,2048)
  assert.equal(t.views().ext.layerCount,1)
  assert.equal(t.views().ext.ormArray.width,1024)
  assert.equal(t.views().ext.normalArray.width,2048)
  assert.equal(r.updateMaterial('large',{metallicRoughnessTexture:image(2048)}),true)
  await r.whenTexturesReady();await r.whenReady()
  assert.equal(t.views().ext.ormArray.width,2048)
  const record=id=>r._world.records.find(id).material.images
  assert.equal(record('small0').flags&16,0)
  assert.equal(record('large').flags&16,16)
  assert.equal(r.updateMaterial('small1',{baseColorTexture:image(2048)}),true)
  await r.whenTexturesReady();await r.whenReady()
  assert.equal(record('small1').flags&16,16)
  assert.equal(t.views().ext.layerCount,2)
  assert.equal(t.views().main.layerCount,13)
  assert.deepEqual(log.errors,[])
 }finally{r.dispose()}
})

test('a shared occlusion and roughness source is uploaded once',async()=>{
 const scene=createScene('outdoor'),r=new WebGpuCinemaRenderer({msaa:1,compactTextures:true,shadows:false})
 const orm={width:127,height:64,rgba:new Uint8Array(127*64*4).fill(200),srgb:false}
 scene.add('mixed',geom.sphere(.3,8,5),{metallicRoughnessTexture:orm,occlusionTexture:orm})
 try{
  await r.init(canvas())
  const q=r.device.queue,write=q.writeTexture.bind(q)
  let uploads=0
  q.writeTexture=(d,a,...rest)=>{if(a.byteLength===orm.rgba.byteLength)uploads++;return write(d,a,...rest)}
  try{await r.setScene(scene);await r.whenTexturesReady();await r.whenReady()}finally{q.writeTexture=write}
  assert.equal(uploads,1)
 }finally{r.dispose()}
})

test('clipmap slice follows compact small layers and opaque detail is opt-in',async()=>{
 const scene=createScene('outdoor'),mesh=geom.sphere(.3,8,5)
 const image=w=>({width:w,height:8,rgba:new Uint8Array(w*8*4).fill(128)})
 for(let i=0;i<14;i++)scene.add('tile'+i,mesh,{baseColorTexture:image(256)})
 scene.add('land',mesh,{baseColorTexture:image(2048),normalTexture:image(1024),terrainClip:true,surfaceMicro:true})
 const r=new WebGpuCinemaRenderer({msaa:1,compactTextures:true,shadows:false})
 try{
  await r.init(canvas());await r.setScene(scene);await r.whenTexturesReady();await r.whenReady()
  const t=r._textures
  assert.equal(t.views().main.layerCount,15)
  assert.equal(t.clipLayer,14)
  assert.equal(r._world.records.find('land').material.images.flags&1536,1536)
  assert.equal(r._world.records.find('tile0').material.images.flags&1536,0)
 }finally{r.dispose()}
})

test('extra small botany maps cannot demote a split 2K page at slice 33', async()=>{
 const scene=createScene('outdoor'),mesh=geom.sphere(.3,8,5)
 const image=w=>({width:w,height:8,rgba:new Uint8Array(w*8*4).fill(128)})
 for(let i=0;i<32;i++)scene.add('blade'+i,mesh,{baseColorTexture:image(256)})
 scene.add('big',mesh,{baseColorTexture:image(2048),terrainClip:true})
 const r=new WebGpuCinemaRenderer({msaa:1,compactTextures:true,shadows:false})
 try{
  await r.init(canvas());await r.setScene(scene);await r.whenTexturesReady();await r.whenReady()
  assert.equal(r._textures.arrays.size,2048)
  assert.equal(r._textures.smallArrays.layerCount,33)
 }finally{r.dispose()}
})

test('a compact landscape crossing the soft budget by less than one colour/normal pair keeps detail',async()=>{
 const scene=createScene('outdoor'),mesh=geom.sphere(.3,8,5)
 const image=w=>({width:w,height:8,rgba:new Uint8Array(w*8*4).fill(128)})
 for(let i=0;i<55;i++)scene.add('plant'+i,mesh,{baseColorTexture:image(512)})
 for(let i=0;i<7;i++)scene.add('land'+i,mesh,{baseColorTexture:image(2048),normalTexture:image(2048),terrainClip:true})
 const r=new WebGpuCinemaRenderer({msaa:1,compactTextures:true,shadows:false})
 try{
  await r.init(canvas());await r.setScene(scene);await r.whenTexturesReady();await r.whenReady()
  assert.equal(r._textures.arrays.size,2048)
  assert.equal(r._textures.smallArrays.layerCount,56)
  assert.equal(r._textures.clipLayer,55)
 }finally{r.dispose()}
})
