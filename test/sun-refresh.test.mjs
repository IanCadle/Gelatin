import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import {createScene,geom} from '../src/index.mjs';
install();
test('A bounded sun map can amortize moving casters and still respond to invalidation',async()=>{
 const scene=createScene({preset:'outdoor',shadowBounds:{center:[0,0,0],radius:5}});
 scene.add('cube',geom.bevelBox(1,1,1,.02,1),{color:'#616161'});
 const r=new WebGpuCinemaRenderer({msaa:1,shadows:true,shadowRefreshMs:17});
 const cam={eye:[1,1,5],target:[0,0,0]};
 try{
  await r.init(canvas());await r.setScene(scene);r.render(cam,0,{force:true});await r.whenReady();
  function frame(t){log.calls.length=0;r.render(cam,t,{force:true});return log.calls.some(c=>c.pass.label==='sun-shadow-c0')}
  r.invalidateSunShadow();assert.ok(frame(.1));
  r.updateTransform('cube',{pos:[1,0,0]});
  assert.equal(frame(.104),false);
  assert.equal(frame(.120),true);
  r.invalidateSunShadow();assert.equal(frame(.123),true);
  assert.deepEqual(log.errors,[]);
 }finally{r.dispose()}
});
