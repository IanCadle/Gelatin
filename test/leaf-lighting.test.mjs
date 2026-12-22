import test from 'node:test'
import assert from 'node:assert/strict'
import {canvas,install} from './helpers/fake-gpu.mjs'
import {WebGpuCinemaRenderer} from '../src/gpu/renderer.mjs'
import {createScene,geom,packCompactScatter} from '../src/index.mjs'
import {renderLocalShadowsOp} from '../src/gpu/renderer-ops.mjs'
install()
test('only opted-in scatter uses leaf lighting, also with a masked canopy',async()=>{
 const scene=createScene({preset:'outdoor'})
 const records=packCompactScatter([{pos:[0,0,0]}])
 for(const name of ['leaves','standard']){
  scene.addScatter(name,geom.sphere(1),{color:'#355321',alphaMode:'MASK',alphaCutoff:.45},records,1,
     {leafLighting:name==='leaves'})
 }
 const r=new WebGpuCinemaRenderer({msaa:1,taa:true})
 try{
   await r.init(canvas());await r.setScene(scene);await r.whenReady()
   const [a,b]=r._world.scatter
   assert.equal(a.pipe,'pScLeaf')
   assert.equal(b.pipe,'pScC')
   assert.equal(a.shadow,b.shadow)
 }finally{r.dispose()}
})
test('wind only invalidates local lamp depth when its caster mask intersects the light',()=>{
 const sc={layerMask:2,obj:{},castShadow:true,material:{look:{wind:1}}}
 const r={_localShadows:1,_localShadowCache:[],_localShadowSlices:[{}],_localShadowMasks:[1],
   _world:{scatter:[sc],lists:{shadow:[]},shadowVersion:1},_shadowStats:{localDraws:0,localCulled:0,localCacheHits:0},
   _lightMatrices:new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),_working:()=>[],_shVisTmp:[],
   _drawShadow:()=>1}
 const draw=()=>renderLocalShadowsOp(r,{}, {})
 assert.equal(draw(),1)
 assert.equal(draw(),0)
 assert.equal(r._shadowStats.localCacheHits,1)
 sc.obj.shadowLayerMask=1
 assert.equal(draw(),1)
 assert.equal(draw(),1)
})
