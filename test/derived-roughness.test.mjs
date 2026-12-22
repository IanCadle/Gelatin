import {test} from 'node:test'
import assert from 'node:assert/strict'
import {normalizeMaterial} from '../src/core/material.mjs'
import {packMaterialGpu} from '../src/gpu/material-pack.mjs'
import {MaterialTextures} from '../src/gpu/material-textures.mjs'
import {install,canvas,log,hash} from './helpers/fake-gpu.mjs'
import {createScene,geom} from '../src/index.mjs'
import {WebGpuCinemaRenderer} from '../src/gpu/renderer.mjs'
install()
test('scan response requires opt-in and a normal, and respects explicit ORM and opacity flags',()=>{
 const on=normalizeMaterial({deriveRoughness:true,opacity:.43})
 const flags=(look,mask)=>packMaterialGpu(look,new Float32Array(40),0,{images:{flags:mask,layer:1}})[39]
 const bits=1+128+16+4194304+1048576
 assert.equal(flags(on,bits),bits+8388608+8+(Math.round(.43*4095)<<8))
 assert.equal(flags(on,1)&8388608,0)
 assert.equal(flags(on,193)&8388608,0)
 assert.equal(flags(normalizeMaterial({}),129),129)
})

const image=()=>({width:8,height:8,rgba:new Uint8Array(8*8*4).fill(127)})
test('opaque relief gets its own alpha channel and never overwrites opacity or authored maps',()=>{
 const t=new MaterialTextures({},{},{}),pair={baseColorTexture:image(),normalTexture:image(),deriveRoughness:true}
 function add(props){
   const m={look:normalizeMaterial({...pair,...props})}
   t.attach(m,null)
   return m.textures
 }
 const relief=add({})
 assert.equal(relief.scanRelief,true)
 assert.equal(add({roughness:.34}),relief)
 for(const props of [{opacity:.4},{alphaCutoff:.3},{deriveRoughness:false},{occlusionTexture:image()},
     {metallicRoughnessTexture:image()},{normalTexture:null},{baseColorTexture:null},
     {normalTexture:'field.ktx2'},{normalTexture:{...image(),dynamic:true}},
     {normalTexture:{...image(),texCoord:1}},{normalTexture:{...image(),uvRotation:.55}}]){
   const raw=add(props)
   assert.notEqual(raw,relief)
   assert.equal(raw?.scanRelief,false)
 }
})

test('two aligned maps feed the opaque colour upload without a third ORM layer',async()=>{
 const scene=createScene('outdoor'),mesh=geom.sphere(.4,8,5)
 const pair={baseColorTexture:image(),normalTexture:image(),deriveRoughness:true}
 pair.normalTexture.rgba.fill(188)
 scene.add('wall',mesh,pair)
 scene.add('screen',mesh,{...pair,alphaCutoff:.45})
 const r=new WebGpuCinemaRenderer({msaa:1,compactTextures:true,shadows:false})
 try{
   await r.init(canvas());await r.setScene(scene);await r.whenTexturesReady();await r.whenReady()
   const rec=id=>r._world.records.find(id).material
   const mask=m=>packMaterialGpu(m.look,new Float32Array(40),0,{images:m.images})[39]&264
   assert.equal(mask(rec('wall')),256)
   assert.equal(mask(rec('screen')),0)
   assert.equal(r._textures.arrays.ormArray.layers,1)
   assert.equal(r._textures.arrays.layerCount,2)
   const inputs=id=>r._textures.arrays.albedoArray.content.get(rec(id).images.layer+'/0').split('+')
   const tag=hash(8,8,pair.normalTexture.rgba)
   assert.ok(inputs('wall').includes(tag))
   assert.ok(!inputs('screen').includes(tag))
   assert.equal(r.updateMaterial('wall',{deriveRoughness:false}),true)
   await r.whenTexturesReady();await r.whenReady()
   assert.equal(mask(rec('wall')),0)
   assert.equal(rec('wall').textures,rec('screen').textures)
   assert.equal(r.updateMaterial('wall',{deriveRoughness:true}),true)
   await r.whenTexturesReady();await r.whenReady()
   assert.equal(mask(rec('wall')),256)
   assert.equal(r.updateMaterial('wall',{alphaMode:'MASK',alphaCutoff:.55}),true)
   await r.whenTexturesReady();await r.whenReady()
   assert.equal(mask(rec('wall')),0)
   assert.deepEqual(log.errors,[])
 }finally{r.dispose()}
})
