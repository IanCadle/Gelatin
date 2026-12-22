import test from 'node:test'
import assert from 'node:assert/strict'
import {createScene,geom} from '../src/index.mjs'
import {LiveScene} from '../src/gpu/live-scene.mjs'

test('posing noncasters leaves sun and lamp caches intact, even for shared skins',()=>{
  const scene=createScene(), shape=geom.bevelBox(1,1,1)
  shape.joints=new Uint16Array(shape.vertexCount*4)
  shape.weights=new Float32Array(shape.vertexCount*4)
  for(let i=0;i<shape.vertexCount;i++)shape.weights[i*4]=1
  const skin={id:'wings',jointCount:1}
  scene.addSkin(skin)
  scene.add('body',shape,{color:'white'},{skinIndex:0,castShadow:false})
  scene.add('wing',shape,{color:'white'},{skinIndex:0,castShadow:true,layerMask:8,visible:false})
  const w=new LiveScene(scene)
  w.fill()
  let writes=0
  w.posed=()=>{writes++}
  const move=x=>w.updateSkin('wings',new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1]))
  const initial=w.shadowVersion
  move(1)
  assert.equal(writes,1)
  assert.equal(w.shadowVersion,initial)
  w.show(w.records.byId.get('wing'),true)
  const now=w.shadowVersion
  move(2)
  assert.equal(w.shadowVersion,now+1)
  assert.ok(w.unchangedCasterLayers(now,1))
  assert.equal(w.unchangedCasterLayers(now,8),false)
  w.show(w.records.byId.get('wing'),false)
  const end=w.shadowVersion
  move(3)
  assert.equal(w.shadowVersion,end)
  assert.equal(writes,3)
})
