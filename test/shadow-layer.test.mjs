import test from 'node:test'
import assert from 'node:assert/strict'
import { canvas, install, log } from './helpers/fake-gpu.mjs'
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs'
import { createScene, geom, packCompactScatter } from '../src/index.mjs'
install()
test('shadow-only scatter proxy never replaces the visible instance buffer',async()=>{
 const s=createScene({preset:'outdoor',shadowBounds:{center:[0,0,0],radius:20}})
 const records=packCompactScatter([{pos:[0,0,0]}])
 const proxy=geom.sphere(2,8,6)
 const fine=geom.sphere(2,32,16)
 s.addScatter('proxy',proxy,{color:'#414219'},records,1,{layerMask:16,shadowLayerMask:1,castShadow:true})
 s.addScatter('leaves',fine,{color:'#414219'},records,1,{layerMask:1,castShadow:false})
 const r=new WebGpuCinemaRenderer({msaa:1,taa:true,shadows:true})
 await r.init(canvas());await r.setScene(s)
 const camera={eye:[0,2,5],target:[0,0,0],up:[0,1,0],near:.03,far:100}
 r.render(camera,0,{force:true});await r.whenReady()
 log.calls.length=0;r.invalidateSunShadow();r.render(camera,.1,{force:true})
 const shade=log.calls.filter(c=>c.pipeline.d.vertex.entryPoint==='vs_shadow_scatter')
 assert.ok(shade.length>0)
 assert.equal(shade[0].args[0],proxy.indexCount)
 assert.equal(log.calls.filter(c=>c.kind==='drawIndexedIndirect').length,1)
 r.dispose()
})
