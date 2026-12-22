import test from 'node:test';
import assert from 'node:assert/strict';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage } from './helpers/page.mjs';
import { createScene, geom, mountViewer, packCompactScatter } from '../src/index.mjs';
import { readScatter } from '../src/viewer/fallback.mjs';

openPage();

test('WebGL 2 leaf lighting follows authored normals and allows transmitted sunlight per scatter layer', async()=>{
  const scene=createScene(),canvas=webgl2Canvas();
  const mat=scene.addMaterial({id:'green',color:'#537638',doubleSided:true});
  const mesh=geom.sphere(1,8,6);
  for(const leafLighting of [false,true]){
    const records=packCompactScatter([{pos:[leafLighting?1:-1,0,0]}]);
    scene.addScatter(leafLighting?'leaves':'trunk',mesh,mat,records,1,{leafLighting});
  }
  const viewer=await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,
    continuous:false,autoFrame:false,camera:{eye:[0,0,12],target:[0,0,0]}});
  try {
    canvas.gl.calls.length=0;
    await viewer.advance(0);
    const draws=canvas.gl.calls.filter(c=>c.kind==='drawElementsInstanced'&&!c.framebuffer);
    assert.equal(draws.length,2);
    for(const d of draws){
      const x=new Float32Array(d.attribs.get(7).buffer.mem.buffer)[3];
      assert.equal(d.uniforms.get('leafLighting'),Number(x>0));
      assert(d.program.src.includes('.29*max(0.,-cosine)'));
    }
    assert.deepEqual(canvas.gl.errors,[]);
  } finally { viewer.dispose(); }
});

test('WebGL 2 keeps scatter in camera-relative space across the floating origin threshold', async()=>{
  const scene=createScene(),canvas=webgl2Canvas();
  const mat=scene.addMaterial({id:'trunk',color:'#fff'});
  scene.addScatter('trees',geom.sphere(1,8,6),mat,packCompactScatter([{pos:[300,0,0]}]),1,
    {castShadow:true,maxDistance:14,rangeFromOrigin:true});
  const viewer=await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,continuous:false,
    shadows:true,autoFrame:false,camera:{eye:[300,0,6],target:[300,0,0]}});
  try {
    canvas.gl.calls.length=0;
    await viewer.advance(0);
    const draws=canvas.gl.calls.filter(c=>c.kind==='drawElementsInstanced');
    assert(draws.length>=2);
    for(const draw of draws){
      assert.deepEqual(draw.uniforms.get('scatterOrigin'),[300,0,6]);
      assert(draw.program.src.includes('distance(o-scatterOrigin,E[0].xyz)'));
    }
    assert.deepEqual(canvas.gl.errors,[]);
  } finally { viewer.dispose(); }
});

test('WebGL 2 skips entire distant populations and compacts nearby instances without changing record indices', async()=>{
  const scene=createScene(),canvas=webgl2Canvas();
  const mat=scene.addMaterial({id:'tree',color:'#fff'});
  const items=Array.from({length:256},(_,i)=>({pos:[50*i,0,0]}));
  // A scaled crown reaches into frame even though its origin is beyond
  // the nominal cut. The shader keeps a sphere around this instance.
  items[1]={pos:[16,0,0],scale:12};
  scene.addScatter('trees',geom.sphere(1,32,16),mat,packCompactScatter(items),items.length,
    {castShadow:false,maxDistance:8});
  const viewer=await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,continuous:false,
    autoFrame:false,camera:{eye:[0,0,5],target:[0,0,0]}});
  async function visible(x){
    viewer.setCamera({eye:[x,0,5],target:[x,0,0]});
    canvas.gl.calls.length=0;
    await viewer.advance(0);
    const draw=canvas.gl.calls.find(c=>c.kind==='drawElementsInstanced'&&!c.framebuffer);
    if(!draw)return [];
    const a=new Float32Array(draw.attribs.get(7).buffer.mem.buffer);
    return Array.from({length:draw.instances},(_,k)=>a[k*14+3]);
  }
  try {
    assert.deepEqual(await visible(0),[0,16]);
    assert.deepEqual(await visible(100),[100]);
    assert.deepEqual(await visible(125),[]);
    assert.deepEqual(await visible(350),[350]);
    assert(viewer.updateScatter('trees',packCompactScatter([{pos:[351,0,0]}]),204));
    assert.deepEqual(await visible(350),[350,351]);
    assert(viewer.updateScatter('trees',new Uint8Array(32),7));
    assert.deepEqual(await visible(350),[351]);
    assert.deepEqual(await visible(0),[0,16]);
    assert.deepEqual(canvas.gl.errors,[]);
  } finally { viewer.dispose(); }
});

test('A sparse WebGL 2 range window can fill unused slots without rebuilding its buffers', async()=>{
  const scene=createScene(),canvas=webgl2Canvas();
  const mat=scene.addMaterial({id:'shoot',color:'#fff'}),slots=new Uint8Array(128*32);
  slots.set(new Uint8Array(packCompactScatter([{pos:[1,2,0]}])),63*32);
  scene.addScatter('shoots',geom.sphere(1,32,16),mat,slots.buffer,128,
    {castShadow:false,maxDistance:10,rangeFromOrigin:true});
  const viewer=await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,continuous:false,
    autoFrame:false,camera:{eye:[0,0,5],target:[0,0,0]}});
  async function buffer(){
    canvas.gl.calls.length=0;
    await viewer.advance(0);
    const draw=canvas.gl.calls.find(c=>c.kind==='drawElementsInstanced'&&!c.framebuffer);
    return draw.attribs.get(7).buffer;
  }
  try {
    const first=await buffer();
    assert(viewer.updateScatter('shoots',packCompactScatter([{pos:[2,0,0]}]),95));
    const after=await buffer();
    assert.equal(first.id,after.id);
    const values=new Float32Array(after.mem.buffer);
    assert.deepEqual([values[3],values[17]],[1,2]);
    assert.deepEqual(canvas.gl.errors,[]);
  } finally { viewer.dispose(); }
});

test('WebGL 2 scatter can cast from a separate shadow-only layer', async () => {
  const scene=createScene({preset:'coastal',shadowStrength:1}),canvas=webgl2Canvas();
  const mat=scene.addMaterial({id:'grove',color:'#fff'});
  for (const [name,x,layerMask,shadowLayerMask] of [['trunk',1,1,16],['proxy',2,16,1],['distant',3,16,16]]) {
    scene.addScatter(name,geom.sphere(1,8,6),mat,packCompactScatter([{pos:[x,0,0]}]),1,
      {layerMask,shadowLayerMask,castShadow:true});
  }
  const viewer=await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,
    continuous:false,autoFrame:false,shadows:true,shadowSize:256,camera:{eye:[0,0,12],target:[0,0,0]}});
  try {
    canvas.gl.calls.length=0;
    await viewer.advance(0);
    const calls=canvas.gl.calls.filter(c=>c.kind==='drawElementsInstanced');
    const x=d=>new Float32Array(d.attribs.get(7).buffer.mem.buffer)[3];
    assert.deepEqual(calls.filter(c=>!c.framebuffer).map(x),[1]);
    assert.deepEqual(calls.filter(c=>c.framebuffer).map(x),[2]);
    assert.deepEqual(canvas.gl.errors,[]);
  } finally { viewer.dispose(); }
});

test('WebGL 2 streams partial compact records into initially empty and sparse layers', async () => {
  const scene=createScene(),canvas=webgl2Canvas();
  const mat=scene.addMaterial({id:'hay',color:'#fff'});
  const records=new Uint8Array(4*32);
  scene.addScatter('empty',geom.sphere(1,8,6),mat,records.buffer,4);
  const viewer=await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,
    continuous:false,autoFrame:false,camera:{eye:[0,0,12],target:[0,0,0]}});
  const capture=async()=>{
    canvas.gl.calls.length=0;
    await viewer.advance(0);
    const draw=canvas.gl.calls.find(c=>c.kind==='drawElementsInstanced'&&!c.framebuffer);
    const {buffer}=draw.attribs.get(7);
    return {buffer,values:new Float32Array(buffer.mem.buffer)};
  };
  try {
    const bytes=new Uint8Array(41);
    bytes.set(new Uint8Array(packCompactScatter([{pos:[2,1,3],scale:.5,tint:[0,0,0]}])),5);
    assert.equal(viewer.updateScatter('empty',bytes.subarray(5,37),2),true);
    const first=await capture();
    assert.deepEqual([first.values[31],first.values[35],first.values[39],first.values[41]],[2,1,3,-1]);
    assert.equal(viewer.updateScatter(0,packCompactScatter([{pos:[-4,0,0]}]),0),true);
    assert.equal(viewer.updateScatter(0,new Uint8Array(32),2),true);
    const next=await capture();
    assert.equal(first.buffer,next.buffer);
    assert.equal(next.values[3],-4);
    assert(next.values.slice(14).every(x=>x===0));
    assert(records.every(x=>x===0),'edits belong to the live scene');
    assert.deepEqual(canvas.gl.errors,[]);
  } finally { viewer.dispose(); }
});

test('WebGL 2 keeps independent material groups when updating compact records', async () => {
  const scene=createScene(),canvas=webgl2Canvas();
  const mat=scene.addMaterial({id:'hay',color:'#fff'});
  scene.addMaterial({id:'clover',color:'#ddd'});
  const records=packCompactScatter([{pos:[1,0,0]},{pos:[2,0,0],materialId:1}]);
  scene.addScatter('plants',geom.sphere(1,8,6),mat,records,2);
  const viewer=await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,
    continuous:false,autoFrame:false,camera:{eye:[0,0,12],target:[0,0,0]}});
  try {
    assert.equal(viewer.updateScatter('plants',packCompactScatter([{pos:[-2,0,0],materialId:1}]),1),true);
    canvas.gl.calls.length=0;
    await viewer.advance(0);
    const draws=canvas.gl.calls.filter(c=>c.kind==='drawElementsInstanced'&&!c.framebuffer);
    assert.deepEqual(draws.map(d=>new Float32Array(d.attribs.get(7).buffer.mem.buffer)[3]).sort(),[-2,1]);
    assert.deepEqual(canvas.gl.errors,[]);
  } finally { viewer.dispose(); }
});

test('zero-filled shadow slots have no transform until a live instance occupies them', () => {
  const scene=createScene(), material=scene.addMaterial({id:'proxy', color:'#fff'});
  const slots=new Uint8Array(3*32);
  const item={id:'shadow',material,records:slots.buffer,count:3};
  assert.deepEqual(readScatter(scene,item,0),[]);
  slots.set(new Uint8Array(packCompactScatter([{pos:[2,3,4],scale:1}])),32);
  const [group]=readScatter(scene,item,0);
  assert.equal(group.instances.length,1);
  assert.deepEqual(Array.from(group.instances[0].matrix.slice(12,15)),[2,3,4]);
});

test('WebGL 2 preserves compact scatter tint, including black, with the existing instance stride', async () => {
  const scene=createScene(),canvas=webgl2Canvas();
  const records=packCompactScatter([
    {pos:[0,0,0],bend:.5},
    {pos:[1,0,0],tint:[0,0,0]},
    {pos:[2,0,0],tint:[23/31,1/31,15/31]},
    {pos:[3,0,0],tint:[1,1,1]}
  ]);
  const mat=scene.addMaterial({id:'oak',color:'#fff'});
  scene.addScatter('grove',geom.sphere(1,8,6),mat,records,4);
  const viewer=await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,
    continuous:false,autoFrame:false,camera:{eye:[0,0,12],target:[0,0,0]}});
  try {
    canvas.gl.calls.length=0;
    await viewer.advance(0);
    const draw=canvas.gl.calls.find(c=>c.kind==='drawElementsInstanced'&&!c.framebuffer);
    const attr=draw.attribs.get(7);
    assert.equal(attr.stride,56);
    const values=new Float32Array(attr.buffer.mem.buffer);
    assert(Math.abs(values[13]-.5)<.00004);
    assert.equal(values[27],-1);
    assert.equal(values[41],-1-(23*1024+32+15));
    assert.equal(values[55],-32768);
    assert(draw.program.src.includes('vc.rgb*=scTint('));
    assert.deepEqual(canvas.gl.errors,[]);
  } finally {
    viewer.dispose();
  }
});

test('WebGL 2 keeps stationary foliage and tapered limb attributes distinct', async () => {
  const scene = createScene();
  const canvas = webgl2Canvas();
  const mesh = geom.raw({positions:[0,0,0,1,0,0,0,1,0], indices:[0,1,2]});
  mesh.colors = new Float32Array([.19,.22,.09,.29,.37,.1,.31,.39,.09]);
  const record = packCompactScatter([{pos:[0,0,0]}]);
  for (const [id, x, enabled] of [['leaves',-32767,true], ['grass',-32766,true], ['limbs',0,true], ['plain',0,false]]) {
    const mat = scene.addMaterial({id, scatterCollapse:enabled, color:'#fff'});
    const attributes = new Float32Array(12);
    for(let k=0;k<12;k+=4) attributes.set([x,4,.25,-19],k);
    scene.addScatter(id,{...mesh,attributes},mat,record,1,
      {rangeFromOrigin:true,maxDistance:20,leafLighting:x<0});
  }
  const viewer = await mountViewer(canvas,scene,{preferredBackend:'webgl2',strictBackend:true,
    continuous:false,autoFrame:false,camera:{eye:[0,0,12],target:[0,0,0]}});
  try {
    canvas.gl.calls.length = 0;
    await viewer.advance(0);
    const draws = canvas.gl.calls.filter(c=>c.kind==='drawElementsInstanced'&&!c.framebuffer);
    assert.equal(draws.length,4);
    assert.equal(draws.filter(c=>c.uniforms.get('scatterCollapse')===1).length,3);
    assert.equal(draws.filter(c=>c.uniforms.get('scatterCollapse')===0).length,1);
    const markers = draws.map(c=>{
      assert.deepEqual(c.uniforms.get('far').slice(0,3),[20,-1,0]);
      assert(c.attribs.has(8),'Vertex colour buffer');
      const a = c.attribs.get(3);
      return new Float32Array(a.buffer.mem.buffer,a.offset,4)[0];
    });
    assert.deepEqual(markers.sort((a,b)=>a-b),[-32767,-32766,0,0]);
    // This stand-in captures the actual program assembled by the renderer.
    // The material flag travels independently of the three attribute modes.
    const {src} = draws[0].program;
    assert(src.includes('scatterCollapse&&aa.w<0.'));
    assert(src.includes('aa.x< -32000.')&&src.includes('aa.x> -32766.5'));
    assert(src.includes('smoothstep(.69*aa.y')&&src.includes('smoothstep(.48*endDistance'));
    assert(src.includes('mix(limit,density,.61)'));
    assert(src.includes('vc=ac;'));
    assert.deepEqual(canvas.gl.errors,[]);
  } finally {
    viewer.dispose();
  }
});
