import test from 'node:test'
import assert from 'node:assert/strict'
import {canvas,install} from './helpers/fake-gpu.mjs'
import {WebGpuCinemaRenderer} from '../src/gpu/renderer.mjs'
import {createScene,geom} from '../src/index.mjs'
import {LEAF_SCATTER_WGSL} from '../src/gpu/extra-shaders.mjs'
install()
test('stationary scatter does not interpolate towards a remote anchor',()=>{
 assert.match(LEAF_SCATTER_WGSL,/if\(scStationary\(a,m\)\)\{\s*p=select\(p,vec3f\(0.0\),d>=endDistance\)/)
 assert.match(LEAF_SCATTER_WGSL,/scCoverage\(r,v.attr,m,u_frame.camPosTime.xyz/)
 assert.match(LEAF_SCATTER_WGSL,/leafCoverage\*=1\.\+i\.attr\.z/)
 assert.match(LEAF_SCATTER_WGSL,/max\(inner,outer\)/)
})
test('cached single-cascade depth carries the live focus independently of the sun projection',async()=>{
 const focus=[2,5,13]
 const s=createScene({preset:'outdoor',shadowBounds:{center:[1,1,5],radius:20,focus}})
 s.add('box',geom.bevelBox(1,1,1,.02,1),{color:'#656565'})
 const r=new WebGpuCinemaRenderer({msaa:1,shadows:true,shadowRefreshMs:20})
 const cam={eye:[1,1,5],target:[0,0,0]}
 try{
  await r.init(canvas());await r.setScene(s);r.render(cam,0,{force:true});await r.whenReady()
  const params=()=>Array.from(r._fF.slice(289,292))
  r.render(cam,.1,{force:true});assert.deepEqual(params(),[2,5,-13])
  const vp=r._fF.slice(256,272)
  focus[0]=2.25;r.render(cam,.108,{force:true})
  assert.deepEqual(params(),[2.25,5,-13]);assert.deepEqual(r._fF.slice(256,272),vp)
 }finally{r.dispose()}
})
