import test from 'node:test';
import assert from 'node:assert/strict';
import { visibleBatches } from '../src/gpu/batch-cull.mjs';

test('batch culling keeps intersecting depth, colour and shadow contributors distinct',()=>{
  const planes = [1,0,0,1,-1,0,0,1,0,1,0,1,0,-1,0,1,0,0,1,1,0,0,-1,1];
  const item=(id,x,z,n=1)=>({n,id,layerMask:1,r:{visible:true,center:[x,0,z],mesh:{bounds:{half:[.1,.2,9]}},matrix:[1,0,0,0,0,1,0,0,0,0,1,0]}});
  const visible=item('part',500,8), outside=item('side',501.5,0);
  const alt={...visible,layerMask:2}, group=item('crowd',510,5,2);
  const rotated=item('turned',508,0);
  rotated.r.matrix=[0,0,1,0,0,1,0,0,1,0,0,0];
  const animated={...outside,sk:true};
  const source={main:[visible,outside,alt,group,rotated,animated],shadow:[outside],wboit:[]};
  const list=visibleBatches(source,planes,[500,0,0],1);
  assert.deepEqual(list.main,[visible,group,rotated,animated]);
  assert.equal(list.shadow,source.shadow);
  assert.equal(source.main.length,6);
  assert.deepEqual(visibleBatches(source,planes,[500,0,0],2).main,[alt]);
});
