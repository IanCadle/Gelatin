import test from 'node:test'
import assert from 'node:assert/strict'
import {canvas,install} from './helpers/fake-gpu.mjs'
import {WebGpuCinemaRenderer} from '../src/gpu/renderer.mjs'
import {createScene,geom} from '../src/index.mjs'
install()
test('motion response increases the current TAA contribution only while moving, and cuts discard all history',async()=>{
 const scene=createScene('outdoor')
 scene.add('wall',geom.bevelBox(2,1,.2,.01,1),{color:'#787567'})
 const r=new WebGpuCinemaRenderer({msaa:1,taa:true,taaMotionWeight:.35})
 const frame=(x=0,turn=0)=>{
   r.render({eye:[x,1,4],target:[x+turn,1,0]},0,{force:true})
   return Number(r._fF[317].toFixed(3))
 }
 try{
  await r.init(canvas());await r.setScene(scene);frame();await r.whenReady();frame()
  assert.equal(frame(),.1)
  assert.equal(frame(.03),.35)
  assert.equal(frame(.03),.1)
  assert.equal(frame(.03,.17),.35)
  r.resetTAA()
  assert.equal(frame(6),1)
  assert.equal(frame(6),.1)
 }finally{r.dispose()}
})
