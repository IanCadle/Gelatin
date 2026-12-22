import test from 'node:test'
import assert from 'node:assert/strict'
import {PBR_SHADING_INCLUDE_WGSL as source} from '../src/gpu/pbr-include.mjs'

test('PCSS receiver plane converts shadow UV displacement to clip displacement',()=>{
  // UV Y is inverted, and [0,1] maps to [-1,1] in clip space.
  const scale=source.match(/dot\(d\*vec2f\(([-\d.]+),([-\d.]+)\),rpB\)/)
  assert.ok(scale,'missing UV to clip-space gradient transform')
  for(const [a,b] of [[.01,-.003],[0,.009],[-.012,.012]]){
    const z=(u,v)=>a*(2*u-1)+b*(1-2*v)
    for(const [x,y] of [[.001,.001],[0,.00032],[-.001,0]]){
      assert.ok(Math.abs(z(.55+x,.7+y)-z(.55,.7)-(x*a*scale[1]+y*b*scale[2]))<1e-10)
    }
  }
})
test('mixed penumbra cannot collapse below a shadow texel at close range',()=>{
  assert.ok(source.includes('max(tx,fs*clamp('))
})
