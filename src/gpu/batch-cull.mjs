// Preserve triangle order and the original buffers. Spatially coherent meshes
// often have long invisible spans even if the overall box straddles the view.
const STRIDE = 512 * 3, MIN_COUNT = 8192 * 3, MIN_GAP = 3072 * 3;
const ranges = /* @__PURE__ */ new WeakMap();

function indexBounds(mesh) {
  const {source, bounds, count} = mesh;
  const old = ranges.get(mesh);
  // The streaming path replaces bounds when writing positions, even for
  // partial writes. Changes to just colours or normals need no recalculation.
  if (old && old.bounds === bounds && old.source === source && old.count === count) return old.boxes;
  const {indices, positions} = source;
  const boxes = new Float64Array(Math.ceil(count / STRIDE) * 6);
  const [cx,cy,cz] = bounds.center;
  for (let start=0, k=0; start<count; start+=STRIDE, k+=6) {
    const end = Math.min(count, start+STRIDE);
    let x0=Infinity, y0=Infinity, z0=Infinity, x1=-Infinity, y1=-Infinity, z1=-Infinity;
    for (let j=start; j<end; j++) {
      const i=3*indices[j], x=positions[i], y=positions[i+1], z=positions[i+2];
      x0=Math.min(x0,x); x1=Math.max(x1,x);
      y0=Math.min(y0,y); y1=Math.max(y1,y);
      z0=Math.min(z0,z); z1=Math.max(z1,z);
    }
    boxes[k]=x0-cx; boxes[k+1]=y0-cy; boxes[k+2]=z0-cz;
    boxes[k+3]=x1-cx; boxes[k+4]=y1-cy; boxes[k+5]=z1-cz;
  }
  ranges.set(mesh,{source,bounds,count,boxes});
  return boxes;
}

function slice(it, start, end) {
  if (!start && end === it.mesh.count) return it;
  return {...it, mesh:{...it.mesh, count:end-start, firstIndex:it.mesh.firstIndex+start}};
}

// The slow path runs only on large static meshes crossing a frustum plane.
// Keep short hidden gaps in one draw, and bound the extra commands across
// the entire view. Once out of budget we still trim invisible ends.
function emitRanges(it, boxes, active, n, main, budget) {
  let start = -1, end = 0;
  outer: for (let k=0, offset=0; k<boxes.length; k+=6, offset+=STRIDE) {
    for (let p=0; p<n; p+=7) {
      if (active[p]*boxes[k+active[p+4]] + active[p+1]*boxes[k+active[p+5]]
        + active[p+2]*boxes[k+active[p+6]] + active[p+3] < 0) continue outer;
    }
    if (start<0) start=offset;
    else if (budget && offset-end>=MIN_GAP) {
      main.push(slice(it,start,end));
      budget--;
      start=offset;
    }
    end=offset+STRIDE;
  }
  if (start>=0) main.push(slice(it,start,Math.min(end,it.mesh.count)));
  return budget;
}

// Only filter the main geometry. Depth and colour share the same list.
// Shadows, picking, transparent geometry and original records are untouched.
export function visibleBatches(lists, planes, origin, mask) {
  const [ox,oy,oz] = origin;
  const active=new Float64Array(42), main=[];
  let budget=10;
  batches: for (const it of lists.main) {
    if (!it.n) continue;
    const r=it.r, b=r?.mesh?.bounds, mesh=it.mesh, look=r?.material?.look;
    const layer=(it.layerMask ?? 1)&mask;
    if (it.n!==1 || it.sk || it.uniforms || !b?.half || !r.matrix || !r.center || look?.wind || look?.fieldGraph || look?.billboard) {
      if (layer) main.push(it);
      continue;
    }
    // Prepare even initially hidden geometry on the loading frame so the
    // first turn toward it does not need to walk through its index buffer.
    const boxes=mesh?.count>=MIN_COUNT && mesh===r.mesh && !mesh.deforms && !look?.wireframe
      && b.center && mesh.source?.indices?.length>=mesh.count && mesh.source.positions
      ? indexBounds(mesh) : null;
    if (!layer) continue;
    const m=r.matrix, h=b.half, c=r.center;
    const x=c[0]-ox,y=c[1]-oy,z=c[2]-oz;
    // Allow for subpixel projection jitter, including long zoom lenses.
    const padding=.08+.004*Math.max(Math.abs(x),Math.abs(y),Math.abs(z));
    let n=0;
    for(let i=0;i<24;i+=4){
      const u=planes[i],v=planes[i+1],w=planes[i+2];
      // Project the plane into mesh space once. The sign of its component
      // picks the corner furthest inside for all index ranges in this mesh.
      const a=u*m[0]+v*m[1]+w*m[2], bY=u*m[4]+v*m[5]+w*m[6], d=u*m[8]+v*m[9]+w*m[10];
      const extent=Math.abs(a)*h[0]+Math.abs(bY)*h[1]+Math.abs(d)*h[2];
      const distance=u*x+v*y+w*z+planes[i+3]+padding;
      if(distance < -extent) continue batches;
      if(boxes && distance < extent) {
        active[n]=a; active[n+1]=bY; active[n+2]=d; active[n+3]=distance;
        active[n+4]=a<0?0:3; active[n+5]=bY<0?1:4; active[n+6]=d<0?2:5;
        n+=7;
      }
    }
    if (n) budget=emitRanges(it,boxes,active,n,main,budget);
    else main.push(it);
  }
  return {...lists,main};
}
