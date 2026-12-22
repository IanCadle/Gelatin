import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { createScene, geom, packCompactScatter } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { CULL_UNIFORM_BYTES } from '../src/gpu/shaders-core.mjs';

install();
const cam = { eye: [0, 2, 6], target: [0, 0, 0], near: .03, far: 120 };
async function open(count) {
  const scene = createScene('outdoor'), shape = geom.sphere(.4, 8, 6);
  for (let i = 0; i < count; i++) {
    const records = packCompactScatter([{pos: [i, 0, 0]}]);
    scene.addScatter('layer' + i, shape, {}, records, 1, {
      minDistance: i, maxDistance: i + 30, rangeFromOrigin: i % 2 === 0,
    });
  }
  const r = new WebGpuCinemaRenderer({msaa: 1, shadows: true});
  await r.init(canvas());
  await r.setScene(scene);
  r.render(cam, 0, {force: true});
  await r.whenReady();
  return r;
}

test('a moving camera uploads all scatter culling uniforms once with aligned shadow and draw bindings', async () => {
  const r = await open(43);
  try {
    const w = r._world, q = r.device.queue;
    const buffers = new Set(w.scatter.map(s => s.cullGroup.entries[0].resource.buffer));
    const orig = q.writeBuffer;
    let writes = 0;
    q.writeBuffer = (b, ...args) => { if (buffers.has(b)) writes++; orig.call(q, b, ...args); };
    const next = { ...cam, eye: [1, 3, 5] };
    r.render(next, .1, {force: true});
    assert.equal(writes, 1);
    assert.equal(buffers.size, 1);
    const [atlas] = buffers;
    assert.equal(w.buffers().filter(b => b === atlas).length, 1);
    const offsets = new Set();
    for (const [i, layer] of w.scatter.entries()) {
      const bind = layer.cullGroup.entries[0].resource;
      const shadow = layer.shadowGroup.entries[1].resource;
      assert.equal(bind.size, CULL_UNIFORM_BYTES);
      assert.equal(bind.offset % (r.device.limits.minUniformBufferOffsetAlignment ?? 256), 0);
      assert.equal(bind.offset, shadow.offset);
      assert.equal(bind.size, shadow.size);
      assert.equal(shadow.buffer, atlas);
      offsets.add(bind.offset);
      const f = new Float32Array(atlas.mem.buffer, bind.offset, bind.size / 4);
      const u = new Uint32Array(atlas.mem.buffer, bind.offset, bind.size / 4);
      assert.deepEqual([u[24], f[25], u[26], f[31]], [1, i, 1 - i % 2, i + 30]);
      assert.deepEqual([...f.slice(28, 31)], next.eye);
      assert.deepEqual([...f.slice(0, 24)], [...r._frustum]);
    }
    assert.equal(offsets.size, w.scatter.length);
    r.render(next, .2, {force: true});
    assert.equal(writes, 1);
    w.reloadScatter();
    assert.equal(atlas.destroyed, true);
    r.render(cam, .3, {force: true});
    assert.deepEqual(log.errors, []);
  } finally { r.dispose(); }
});

test('one layer uses the existing standalone uniform buffer', async () => {
  const r = await open(1);
  try {
    const [s] = r._world.scatter;
    const b = s.cullGroup.entries[0].resource.buffer;
    assert.equal(b.size, CULL_UNIFORM_BYTES);
    assert.equal(s.shadowGroup.entries[1].resource.buffer, b);
    r.render({...cam, eye: [2, 0, 4]}, .3, {force: true});
    assert.equal(new Float32Array(b.mem.buffer)[28], 2);
    assert.deepEqual(log.errors, []);
  } finally { r.dispose(); }
});

test('a reflection dispatches only visible layers and casters, then the unchanged main camera reculls',async()=>{
 const {runScatterAndClusterOp}=await import('../src/gpu/renderer-ops.mjs')
 const r=await open(3)
 try{
  const w=r._world, dispatched=[]
  w.scatter.forEach((sc,i)=>{sc.layerMask=1<<i;sc.castShadow=i===2})
  const pass={setPipeline(){},setBindGroup(i,bg){dispatched.push(w.scatter.findIndex(c=>c.cullGroup===bg))},dispatchWorkgroups(){},end(){}}
  const enc={beginComputePass(){return pass},copyBufferToBuffer(){}}
  const frame=mask=>{
   dispatched.length=0;r._activeLayerMask=mask
   runScatterAndClusterOp(r,enc,cam.eye,w,{lights:[]},{use:()=>true},{},8,0)
   return [...dispatched]
  }
  r._scValid=false
  assert.deepEqual(frame(2),[1,2])
  assert.deepEqual(frame(2),[])
  assert.deepEqual(frame(1),[0,2])
  assert.deepEqual(frame(3),[0,1,2])
 }finally{r.dispose()}
})
