import test from 'node:test'
import assert from 'node:assert/strict'
import { createScene, packCompactScatter, geom } from '../src/index.mjs'
import { runScatterAndClusterOp } from '../src/gpu/renderer-ops.mjs'
import { CULL_UNIFORM_BYTES } from '../src/gpu/shaders-core.mjs'

test('scatter layers for the same trunk keep matching near and far thresholds despite different mesh bounds',()=>{
 const scene=createScene()
 const records=packCompactScatter([{pos:[1,0,5]}])
 const a=scene.addScatter('near',geom.sphere(3),{},records,1,{maxDistance:30,rangeFromOrigin:true})
 const b=scene.addScatter('far',geom.sphere(1),{},records,1,{minDistance:30,maxDistance:130,rangeFromOrigin:true})
 const c=scene.addScatter('original',geom.sphere(5),{},records,1,{maxDistance:45})
 assert.equal(a.rangeFromOrigin,true)
 assert.equal(b.minDistance,a.maxDistance)
 const visits=[]
 const r={_steadyViewProj:new Float64Array(16),_frustum:new Float32Array(24),_scSnap:new Float64Array(15),_cullData:new ArrayBuffer(CULL_UNIFORM_BYTES),device:{queue:{writeBuffer:(b,o,m)=>visits.push(m.slice(0))}}}
 r._cullI=new Int32Array(r._cullData)
 r._cullF=new Float32Array(r._cullData)
 const world={scatter:[a,b,c],scatterVersion:1}
 const pass={setPipeline(){},setBindGroup(){},dispatchWorkgroups(){},end(){}}
 const compute=()=>runScatterAndClusterOp(r,{copyBufferToBuffer(){},beginComputePass:()=>pass},[0,0,0],world,{lights:[]},{use:()=>true},{},8,1)
 compute()
 compute()
 assert.equal(visits.length,3)
 assert.deepEqual(visits.map(m=>[new Float32Array(m)[25],new Int32Array(m)[26],new Float32Array(m)[31]]),[[0,1,30],[30,1,130],[0,0,45]])
})
