// @gelatin/engine/bake/scatter-sky-map — Lazy top-down sky-visibility baker & WGSL injector for scattered ground layers.
// 100% worker-safe (imports only core + sim BVH; zero GPU/DOM/viewer dependencies).
import { clamp, entryTransform, unpackCompactScatter, wornMaterial } from '../core/index.mjs';
import { buildTrimeshBVH, walkBVH } from '../sim/bvh.mjs';
import { HIT, rayBox, rayTriangle, setRay } from '../sim/casts.mjs';
import { loadTriangle, TRI } from '../sim/shapes.mjs';

const GOLDEN_ANGLE = 2.399963229728653; // pi * (3 - sqrt(5))
const SKIP_LAYERS = new Set(['water', 'glass', 'wboit', 'overlay', 'shadow-catcher']);

function abortError() {
  const err = new Error('Scatter sky-visibility bake was aborted.');
  err.name = 'AbortError';
  return err;
}

function hashCell(ix, iz, seed) {
  let h = (Math.imul(ix | 0, 374761393) ^ Math.imul(iz | 0, 668265263) ^ Math.imul(seed | 0, 1442695041)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/** Validate and normalize a `ScatterSkyMap` descriptor into `{ width, height, bounds, data, strength }`, or `null`. */
export function normalizeScatterSkyMap(map) {
  if (!map || typeof map !== 'object') return null;
  const width = Math.max(1, Math.round(Number(map.width) || 0));
  const height = Math.max(1, Math.round(Number(map.height) || 0));
  const expected = width * height;
  if (!expected || !map.data || map.data.length < expected) return null;
  const rawB = map.bounds;
  if (!rawB || rawB.length < 4) return null;
  const minX = Number(rawB[0]), minZ = Number(rawB[1]), maxX = Number(rawB[2]), maxZ = Number(rawB[3]);
  if (![minX, minZ, maxX, maxZ].every(Number.isFinite) || maxX <= minX || maxZ <= minZ) return null;
  let data;
  if (map.data instanceof Uint8Array && map.data.length === expected) {
    data = map.data;
  } else {
    data = new Uint8Array(expected);
    const src = map.data;
    const isFloat = src instanceof Float32Array || src instanceof Float64Array;
    for (let i = 0; i < expected; i++) {
      const v = Number(src[i]);
      data[i] = clamp(Math.round(isFloat ? v * 255 : v), 0, 255);
    }
  }
  const strength = clamp(Number(map.strength ?? 1), 0, 1);
  return { width, height, bounds: [minX, minZ, maxX, maxZ], data, strength };
}

/** Bilinearly sample a baked `ScatterSkyMap` at world `(x, z)` matching GPU half-texel clamped filtering. */
export function sampleScatterSkyMap(map, x, z) {
  if (!map?.data?.length || !(map.width > 0) || !(map.height > 0) || !map.bounds) return 1;
  const strength = clamp(Number(map.strength ?? 1), 0, 1);
  if (strength <= 1e-4) return 1;
  const [minX, minZ, maxX, maxZ] = map.bounds;
  const spanX = maxX - minX, spanZ = maxZ - minZ;
  if (!(spanX > 1e-6) || !(spanZ > 1e-6)) return 1;
  const w = map.width | 0, h = map.height | 0;
  const loU = 0.5 / w, loV = 0.5 / h;
  const u = clamp((x - minX) / spanX, loU, 1 - loU);
  const v = clamp((z - minZ) / spanZ, loV, 1 - loV);
  const fx = u * w - 0.5, fy = v * h - 0.5;
  const x0 = clamp(Math.floor(fx), 0, w - 1), x1 = Math.min(x0 + 1, w - 1);
  const y0 = clamp(Math.floor(fy), 0, h - 1), y1 = Math.min(y0 + 1, h - 1);
  const tx = clamp(fx - x0, 0, 1), ty = clamp(fy - y0, 0, 1);
  const d = map.data;
  const v00 = d[y0 * w + x0], v10 = d[y0 * w + x1];
  const v01 = d[y1 * w + x0], v11 = d[y1 * w + x1];
  const vis = ((v00 + (v10 - v00) * tx) * (1 - ty) + (v01 + (v11 - v01) * tx) * ty) / 255;
  return 1 + (vis - 1) * strength;
}

function isOpaqueOccluder(scene, obj, excludeSet) {
  if (!obj || !obj.mesh?.positions?.length) return false;
  if (obj.visible === false || obj.castShadow === false) return false;
  if (excludeSet && obj.id != null && excludeSet.has(String(obj.id))) return false;
  const topo = obj.topology ?? obj.mesh.topology ?? 'triangle-list';
  if (!topo.startsWith('triangle')) return false;
  if (obj.layer && SKIP_LAYERS.has(obj.layer)) return false;
  const rawM = wornMaterial(scene, obj);
  const mat = Array.isArray(rawM) ? rawM[0] : rawM;
  if (mat) {
    if (mat.layer && SKIP_LAYERS.has(mat.layer)) return false;
    if (mat.shadowCatcher) return false;
    if (Number(mat.transmission) > 0.05) return false;
    if (mat.alphaMode === 'BLEND') return false;
    if (mat.opacity != null && Number(mat.opacity) < 0.5) return false;
  }
  return true;
}

function collectOccluderMesh(scene, excludeSet) {
  const objects = Array.isArray(scene?.objects) ? scene.objects : [];
  const chosen = [];
  let totalVerts = 0, totalTris = 0;

  for (let i = 0; i < objects.length; i++) {
    const obj = objects[i];
    if (!isOpaqueOccluder(scene, obj, excludeSet)) continue;
    const pos = obj.mesh.positions;
    const vc = obj.mesh.vertexCount ?? Math.floor(pos.length / 3);
    if (vc < 3) continue;
    const idx = obj.mesh.indices;
    const ic = obj.mesh.indexCount ?? (idx ? idx.length : vc);
    const tc = Math.floor(ic / 3);
    if (tc <= 0) continue;
    const tf = entryTransform(obj, `bakeScatterSkyMap("${obj.id ?? i}")`);
    chosen.push({ obj, pos, idx, vc, tc, mat: tf.matrix, isGround: Boolean(obj.isGround) });
    totalVerts += vc;
    totalTris += tc;
  }

  if (!totalTris) {
    return {
      bvh: null,
      triIsGround: null,
      minX: Infinity, minY: Infinity, minZ: Infinity,
      maxX: -Infinity, maxY: -Infinity, maxZ: -Infinity,
    };
  }

  const worldPos = new Float32Array(totalVerts * 3);
  const worldIdx = new Uint32Array(totalTris * 3);
  const triIsGround = new Uint8Array(totalTris);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let vBase = 0, tBase = 0;

  for (let c = 0; c < chosen.length; c++) {
    const { pos, idx, vc, tc, mat: m, isGround } = chosen[c];
    const m0 = m[0], m1 = m[1], m2 = m[2];
    const m4 = m[4], m5 = m[5], m6 = m[6];
    const m8 = m[8], m9 = m[9], m10 = m[10];
    const m12 = m[12], m13 = m[13], m14 = m[14];
    const det = m0 * (m5 * m10 - m6 * m9) - m4 * (m1 * m10 - m2 * m9) + m8 * (m1 * m6 - m2 * m5);
    const flip = det < 0;

    for (let v = 0; v < vc; v++) {
      const s = v * 3, d = (vBase + v) * 3;
      const x = pos[s], y = pos[s + 1], z = pos[s + 2];
      const wx = m0 * x + m4 * y + m8 * z + m12;
      const wy = m1 * x + m5 * y + m9 * z + m13;
      const wz = m2 * x + m6 * y + m10 * z + m14;
      worldPos[d] = wx; worldPos[d + 1] = wy; worldPos[d + 2] = wz;
      if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
      if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
      if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;
    }

    for (let t = 0; t < tc; t++) {
      const o = t * 3, d = (tBase + t) * 3;
      const i0 = (idx ? idx[o] : o) + vBase;
      const i1 = (idx ? idx[o + 1] : o + 1) + vBase;
      const i2 = (idx ? idx[o + 2] : o + 2) + vBase;
      worldIdx[d] = i0;
      worldIdx[d + 1] = flip ? i2 : i1;
      worldIdx[d + 2] = flip ? i1 : i2;
      if (isGround) triIsGround[tBase + t] = 1;
    }
    vBase += vc;
    tBase += tc;
  }

  return {
    bvh: buildTrimeshBVH(worldPos, worldIdx),
    triIsGround,
    minX, minY, minZ, maxX, maxY, maxZ,
  };
}

function collectScatterSamples(scene) {
  const layers = Array.isArray(scene?.scatterLayers) ? scene.scatterLayers : [];
  const xs = [], ys = [], zs = [];
  let minX = Infinity, minZ = Infinity, maxX = -Infinity, maxZ = -Infinity;

  const collectLayer = (onlyReceivers) => {
    for (let li = 0; li < layers.length; li++) {
      const ly = layers[li];
      if (!ly || ly.visible === false || !ly.records?.byteLength) continue;
      if (onlyReceivers && ly.receiveSkyMap === false) continue;
      const recs = unpackCompactScatter(ly.records);
      for (let i = 0; i < recs.length; i++) {
        const r = recs[i];
        if (!r || !(Math.abs(r.scale) > 1e-5)) continue;
        const [x, y, z] = r.pos;
        if (!Number.isFinite(x + y + z)) continue;
        xs.push(x); ys.push(y); zs.push(z);
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
    }
  };
  collectLayer(true);
  if (!xs.length) collectLayer(false);

  let medianY = null;
  if (ys.length) {
    const sorted = ys.slice().sort((a, b) => a - b);
    medianY = sorted[sorted.length >> 1];
  }
  return { xs, ys, zs, minX, minZ, maxX, maxZ, medianY };
}

function isOccludedUpward(bvh, ox, oy, oz, dx, dy, dz, maxT) {
  const { positions: points, indices: corners, bvhMin: boxMin, bvhMax: boxMax, triOrder: order } = bvh;
  setRay(ox, oy, oz, dx, dy, dz);
  let blocked = false;
  walkBVH(
    bvh,
    (node) => {
      const a = node * 3;
      const t = rayBox(boxMin[a], boxMin[a + 1], boxMin[a + 2], boxMax[a], boxMax[a + 1], boxMax[a + 2], maxT);
      return t >= 0 && t < maxT ? t : -1;
    },
    (start, end) => {
      for (let k = start; k < end; k++) {
        loadTriangle(points, corners, order[k] * 3, 0, 0, 0, null, 0);
        if (rayTriangle(maxT) && HIT[0] > 1e-4 && HIT[0] < maxT) {
          blocked = true;
          return false;
        }
      }
      return true;
    },
  );
  return blocked;
}

function findGroundElevation(bvh, triIsGround, x, z, topY, spanY, refY, fallbackY) {
  if (!bvh) return refY ?? fallbackY;
  const { positions: points, indices: corners, bvhMin: boxMin, bvhMax: boxMax, triOrder: order } = bvh;
  setRay(x, topY, z, 0, -1, 0);
  const upHits = [];
  const groundHits = [];
  const anyHits = [];

  walkBVH(
    bvh,
    (node) => {
      const a = node * 3;
      if (x < boxMin[a] - 1e-5 || x > boxMax[a] + 1e-5 || z < boxMin[a + 2] - 1e-5 || z > boxMax[a + 2] + 1e-5) return -1;
      const t = rayBox(boxMin[a], boxMin[a + 1], boxMin[a + 2], boxMax[a], boxMax[a + 1], boxMax[a + 2], spanY);
      return t >= 0 && t <= spanY ? t : -1;
    },
    (start, end) => {
      for (let k = start; k < end; k++) {
        const triIdx = order[k];
        loadTriangle(points, corners, triIdx * 3, 0, 0, 0, null, 0);
        if (!rayTriangle(spanY)) continue;
        const hy = topY - HIT[0];
        const e1x = TRI[3] - TRI[0], e1z = TRI[5] - TRI[2];
        const e2x = TRI[6] - TRI[0], e2z = TRI[8] - TRI[2];
        const ny = e1z * e2x - e1x * e2z; // geometric cross(e1, e2).y > 0 for upward-facing CCW triangle
        const e1y = TRI[4] - TRI[1], e2y = TRI[7] - TRI[1];
        const nx = e1y * e2z - e1z * e2y, nz = e1x * e2y - e1y * e2x;
        const nLen = Math.hypot(nx, ny, nz);
        const isUp = nLen > 1e-12 && (ny / nLen) > 0.25;
        anyHits.push(hy);
        if (isUp) {
          upHits.push(hy);
          if (triIsGround && triIsGround[triIdx]) groundHits.push(hy);
        }
      }
      return true;
    },
  );

  const pickFrom = (arr, allowAbove) => {
    if (!arr.length) return null;
    if (refY != null) {
      let bestBelow = -Infinity;
      for (let i = 0; i < arr.length; i++) {
        const y = arr[i];
        if (y <= refY + 0.5 && y > bestBelow) bestBelow = y;
      }
      if (bestBelow > -Infinity) return bestBelow;
      if (!allowAbove) return null;
    }
    let lo = arr[0];
    for (let i = 1; i < arr.length; i++) if (arr[i] < lo) lo = arr[i];
    return lo;
  };

  return pickFrom(groundHits, true) ?? pickFrom(upHits, false) ?? pickFrom(anyHits, false) ?? refY ?? fallbackY;
}

/**
 * Bake an opt-in top-down sky-visibility map (`r8unorm` `Uint8Array`) for ground cover and low scattered layers.
 * Casts cosine-weighted upper-hemisphere occlusion rays against opaque, shadow-casting `scene.objects`
 * (automatically excluding `scene.scatterLayers` and transparent water/glass surfaces).
 *
 * Best suited for ground cover, grass, flowers, and low scatter under roofs, overhangs, or trees;
 * opt tall crowns or canopy scatter layers out with `scene.addScatter(..., { receiveSkyMap: false })`.
 */
export async function bakeScatterSkyMap(scene, options = {}) {
  const opts = options ?? {};
  const signal = opts.signal ?? null;
  if (signal?.aborted) throw abortError();

  const res = clamp(Math.round(Number(opts.resolution ?? 128) || 128), 4, 1024);
  const width = clamp(Math.round(Number(opts.width ?? res) || res), 4, 1024);
  const height = clamp(Math.round(Number(opts.height ?? res) || res), 4, 1024);
  const samples = clamp(Math.round(Number(opts.samples ?? 32) || 32), 4, 256);
  const strength = clamp(Number(opts.strength ?? 1), 0, 1);
  const sampleHeightOffset = Math.max(0.01, Number(opts.sampleHeightOffset ?? 0.15) || 0.15);
  const seed = Number.isFinite(Number(opts.seed)) ? (Number(opts.seed) | 0) : 1337;
  const onProgress = typeof opts.progress === 'function' ? opts.progress : null;
  const excludeSet = opts.excludeIds ? new Set([...opts.excludeIds].map(String)) : null;

  const occ = collectOccluderMesh(scene, excludeSet);
  const scat = collectScatterSamples(scene);

  let minX, minZ, maxX, maxZ;
  if (Array.isArray(opts.bounds) && opts.bounds.length >= 4 && opts.bounds.every(Number.isFinite)) {
    [minX, minZ, maxX, maxZ] = opts.bounds.map(Number);
  } else {
    const hasScat = Number.isFinite(scat.minX) && Number.isFinite(scat.maxX);
    const hasOcc = Number.isFinite(occ.minX) && Number.isFinite(occ.maxX);
    if (hasScat && hasOcc) {
      minX = Math.min(scat.minX, occ.minX);
      minZ = Math.min(scat.minZ, occ.minZ);
      maxX = Math.max(scat.maxX, occ.maxX);
      maxZ = Math.max(scat.maxZ, occ.maxZ);
    } else if (hasScat) {
      ({ minX, minZ, maxX, maxZ } = scat);
    } else if (hasOcc) {
      ({ minX, minZ, maxX, maxZ } = occ);
    } else {
      minX = -10; minZ = -10; maxX = 10; maxZ = 10;
    }
    const pad = Number.isFinite(Number(opts.padding)) ? Math.max(0, Number(opts.padding)) : Math.max(2, Math.max(maxX - minX, maxZ - minZ) * 0.05);
    minX -= pad; minZ -= pad; maxX += pad; maxZ += pad;
  }
  if (maxX - minX < 1e-3) { const c = (minX + maxX) * 0.5; minX = c - 1; maxX = c + 1; }
  if (maxZ - minZ < 1e-3) { const c = (minZ + maxZ) * 0.5; minZ = c - 1; maxZ = c + 1; }

  const spanX = maxX - minX, spanZ = maxZ - minZ;
  const sceneSpanY = Number.isFinite(occ.maxY - occ.minY) ? Math.max(1, occ.maxY - occ.minY) : 20;
  const maxDist = Math.max(1, Number(opts.maxDistance) || Math.max(50, Math.hypot(spanX, spanZ, sceneSpanY) * 1.5));
  const topY = Number.isFinite(occ.maxY) ? occ.maxY + 2 : 50;
  const colSpanY = Number.isFinite(occ.minY) ? (topY - (occ.minY - 2)) : 100;
  const fallbackY = Number.isFinite(occ.minY) ? occ.minY : 0;

  // Build per-texel local scatter elevation hint (average Y in populated cells + O(W*H) 4-neighbor BFS Voronoi fill)
  let cellY = null;
  if (opts.groundHeight == null && scat.xs.length > 0) {
    const totalCells = width * height;
    const sumY = new Float64Array(totalCells);
    const cntY = new Uint32Array(totalCells);
    for (let i = 0; i < scat.xs.length; i++) {
      const ix = clamp(Math.floor(((scat.xs[i] - minX) / spanX) * width), 0, width - 1);
      const iz = clamp(Math.floor(((scat.zs[i] - minZ) / spanZ) * height), 0, height - 1);
      const c = iz * width + ix;
      sumY[c] += scat.ys[i];
      cntY[c]++;
    }
    cellY = new Float32Array(totalCells).fill(NaN);
    const queue = new Int32Array(totalCells);
    let head = 0, tail = 0;
    for (let c = 0; c < totalCells; c++) {
      if (cntY[c] > 0) {
        cellY[c] = sumY[c] / cntY[c];
        queue[tail++] = c;
      }
    }
    while (head < tail) {
      const c = queue[head++];
      const cy = cellY[c];
      const ix = c % width;
      const iz = (c - ix) / width;
      if (ix > 0 && Number.isNaN(cellY[c - 1])) { cellY[c - 1] = cy; queue[tail++] = c - 1; }
      if (ix + 1 < width && Number.isNaN(cellY[c + 1])) { cellY[c + 1] = cy; queue[tail++] = c + 1; }
      if (iz > 0 && Number.isNaN(cellY[c - width])) { cellY[c - width] = cy; queue[tail++] = c - width; }
      if (iz + 1 < height && Number.isNaN(cellY[c + width])) { cellY[c + width] = cy; queue[tail++] = c + width; }
    }
  }

  // Precompute stratified cosine-weighted upper-hemisphere radii/elevations
  const dirSin = new Float32Array(samples);
  const dirCos = new Float32Array(samples);
  for (let k = 0; k < samples; k++) {
    // Cosine-weighted hemisphere: r^2 = (k + 0.5) / samples clamped slightly off exact horizon (dy >= 0.08)
    const r2 = ((k + 0.5) / samples) * 0.9936;
    dirSin[k] = Math.sqrt(r2);
    dirCos[k] = Math.sqrt(Math.max(1e-4, 1 - r2));
  }

  const data = new Uint8Array(width * height);
  const groundFn = typeof opts.groundHeight === 'function' ? opts.groundHeight : null;
  const fixedGround = typeof opts.groundHeight === 'number' && Number.isFinite(opts.groundHeight) ? opts.groundHeight : null;
  const yieldStride = Math.max(1, Math.min(height, Math.ceil(2048 / Math.max(1, width * (samples / 16)))));

  onProgress?.(0);

  for (let iz = 0; iz < height; iz++) {
    if (signal?.aborted) throw abortError();
    const z = minZ + ((iz + 0.5) / height) * spanZ;
    const rowOff = iz * width;
    for (let ix = 0; ix < width; ix++) {
      const x = minX + ((ix + 0.5) / width) * spanX;
      if (!occ.bvh) {
        data[rowOff + ix] = 255;
        continue;
      }
      let gy;
      if (groundFn) gy = Number(groundFn(x, z)) || 0;
      else if (fixedGround != null) gy = fixedGround;
      else {
        const localY = cellY ? cellY[rowOff + ix] : NaN;
        const refY = Number.isFinite(localY) ? localY : scat.medianY;
        gy = findGroundElevation(occ.bvh, occ.triIsGround, x, z, topY, colSpanY, refY, fallbackY);
      }
      const oy = gy + sampleHeightOffset;
      const phi0 = hashCell(ix, iz, seed) * Math.PI * 2;
      let open = 0;
      for (let k = 0; k < samples; k++) {
        const phi = phi0 + k * GOLDEN_ANGLE;
        const sinT = dirSin[k];
        const dx = Math.cos(phi) * sinT;
        const dy = dirCos[k];
        const dz = Math.sin(phi) * sinT;
        if (!isOccludedUpward(occ.bvh, x, oy, z, dx, dy, dz, maxDist)) open++;
      }
      data[rowOff + ix] = clamp(Math.round((open / samples) * 255), 0, 255);
    }
    if ((iz + 1) % yieldStride === 0 && iz + 1 < height) {
      onProgress?.((iz + 1) / height);
      await Promise.resolve();
    }
  }

  if (signal?.aborted) throw abortError();
  onProgress?.(1);

  return {
    width,
    height,
    bounds: [minX, minZ, maxX, maxZ],
    data,
    strength,
  };
}

// ============================================================================
// WebGPU `@group(3) @binding(14..15)` WGSL injector for scattered shaders ONLY
// ============================================================================

const SCATTER_SKY_WGSL_DECL = `struct ScatterSkyMapUniform{bounds:vec4f,params:vec4f};
@group(3)@binding(14)var t_scatterSkyMap:texture_2d<f32>;
@group(3)@binding(15)var<uniform>u_scatterSkyMap:ScatterSkyMapUniform;
fn sampleScatterSkyVis(wp:vec3f)->f32{
if(u_scatterSkyMap.params.y<0.5||u_scatterSkyMap.params.x<=0.0001){return 1.0;}
let wAbs=wp.xz+u_frame.rteOrigin.xz;
let uv=(wAbs-u_scatterSkyMap.bounds.xy)*u_scatterSkyMap.bounds.zw;
let lo=u_scatterSkyMap.params.zw;
let vis=textureSampleLevel(t_scatterSkyMap,hdriSampler,clamp(uv,lo,vec2f(1.0)-lo),0.0).r;
return mix(1.0,vis,clamp(u_scatterSkyMap.params.x,0.0,1.0));
}
`;

const SHADE_IND_ANCHOR = 'var indRd=max(vec3f(1.0)-fE,vec3f(0.0))*(1.0-mt)*al*di*(aS*ao*g4_m.y);';
const LEAF_IND_ANCHOR = 'let viewDir=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,n);';

/**
 * Inject opt-in `@group(3) @binding(14..15)` top-down sky-visibility ambient modulation into scattered-layer WGSL
 * (`PBR_SCATTER_WGSL`, `PBR_SCATTER_DIRECT_WGSL`, `LEAF_SCATTER_WGSL`, and `defineMaterial(..., 'scatter')`).
 * Never modifies non-scatter shaders, shadow/pick shaders, or direct-sun/emissive lighting; preserves all patcher anchors.
 */
export function injectScatterSkyMapWgsl(code) {
  if (!code || !code.includes('scatterRecords') || code.includes('fn sampleScatterSkyVis(')) return code;
  const hasShade = code.includes('fn shadePbrSurfaceEx(') && code.includes(SHADE_IND_ANCHOR);
  const hasLeaf = code.includes('fn leafLight(') && code.includes(LEAF_IND_ANCHOR);
  if (!hasShade && !hasLeaf) return code;

  let out = code;
  if (out.includes('fn shadePbrSurfaceEx(')) {
    out = out.replace('fn shadePbrSurfaceEx(', `${SCATTER_SKY_WGSL_DECL}fn shadePbrSurfaceEx(`);
  } else {
    out = out.replace('fn leafLight(', `${SCATTER_SKY_WGSL_DECL}fn leafLight(`);
  }
  if (hasShade) {
    out = out.replace(
      SHADE_IND_ANCHOR,
      `let g4_scSky=sampleScatterSkyVis(wp);di=g4_room.xyz+(di-g4_room.xyz)*g4_scSky;g4_room.w*=g4_scSky;${SHADE_IND_ANCHOR}`,
    );
  }
  if (hasLeaf) {
    out = out.replace(
      LEAF_IND_ANCHOR,
      `indirect*=sampleScatterSkyVis(i.worldPos);${LEAF_IND_ANCHOR}`,
    );
  }
  return out;
}

// ============================================================================
// WebGL 2 lazy GLSL injector & R8 texture uploader (0 eager bytes in webgl2.mjs)
// ============================================================================

const GL_SKY_DECL = 'uniform sampler2D uScSkyMap;uniform vec4 uScSkyB,uScSkyP;\nfloat sampleScSky(){if(uScSkyP.y<.5||uScSkyP.x<=.0001)return 1.;vec2 u=clamp(((wp.xz+RTE.xz)-uScSkyB.xy)*uScSkyB.zw,uScSkyP.zw,vec2(1.)-uScSkyP.zw);return mix(1.,texture(uScSkyMap,u).r,clamp(uScSkyP.x,0.,1.));}\n';
const GL_SURF_ANCHOR = 'vec2 eAb=envB(rg,nv);';
const GL_LEAF_ANCHOR = 'vec3 indirect=mix(E[4].rgb*.60,E[3].rgb,clamp(.46+G0.y*.44,0.,1.))*E[2].w;';

export function injectScatterSkyGlsl(src) {
  if (!src || src.includes('sampleScSky(')) return src;
  let out = src;
  if (out.includes('float g4_fCr=-1.')) out = out.replace('float g4_fCr=-1.', `${GL_SKY_DECL}float g4_fCr=-1.`);
  if (out.includes(GL_SURF_ANCHOR)) out = out.replace(GL_SURF_ANCHOR, `float scSv=sampleScSky();di=room+(di-room)*scSv;skyVis*=scSv;\n${GL_SURF_ANCHOR}`);
  if (out.includes(GL_LEAF_ANCHOR)) out = out.replace(GL_LEAF_ANCHOR, `${GL_LEAF_ANCHOR.slice(0, -1)}*sampleScSky();`);
  return out;
}

export function syncWebGl2ScatterSky(gl, s, unit, map, mkTex) {
  if (s.scSkyTex && !map) { gl.deleteTexture?.(s.scSkyTex); s.scSkyTex = s.scSkySrc = null; return; }
  if (!map?.data?.length || !(map.width > 0) || !(map.height > 0) || s.scSkySrc === map) return;
  if (!s.scSkyTex) s.scSkyTex = mkTex();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, s.scSkyTex);
  s.st.u = unit; s.st.t[unit] = s.scSkyTex; s.st.tg[unit] = gl.TEXTURE_2D;
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const bytes = map.data instanceof Uint8Array ? map.data : Uint8Array.from(map.data);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, map.width | 0, map.height | 0, 0, gl.RED, gl.UNSIGNED_BYTE, bytes);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  s.scSkySrc = map;
}

export function bindWebGl2ScatterSky(gl, at, s, unit, sm, item, bindTex, samp) {
  if (at.uScSkyMap) gl.uniform1i(at.uScSkyMap, unit);
  if (sm && s.scSkyTex && item.entry?.receiveSkyMap !== false) {
    const b = sm.bounds;
    gl.uniform4f(at.uScSkyB, b[0], b[1], 1 / Math.max(b[2] - b[0], 1e-6), 1 / Math.max(b[3] - b[1], 1e-6));
    gl.uniform4f(at.uScSkyP, sm.strength ?? 1, 1, 0.5 / sm.width, 0.5 / sm.height);
    bindTex(gl, s.st, s.hasS, unit, s.scSkyTex, samp);
  } else {
    gl.uniform4f(at.uScSkyP, 0, 0, 0, 0);
    bindTex(gl, s.st, s.hasS, unit, s.blank, null);
  }
}

export const glSky = { norm: normalizeScatterSkyMap, bake: bakeScatterSkyMap, glsl: injectScatterSkyGlsl, sync: syncWebGl2ScatterSky, bind: bindWebGl2ScatterSky };
