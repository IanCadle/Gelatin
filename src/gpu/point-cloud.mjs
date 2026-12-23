// @gelatin/engine/gpu/point-cloud — Lazy-loaded WebGPU 1.0 vertex-pulled PointCloudDrawer & SpriteDrawer (0 B in /gpu boot bundle).
// Supports per-point RGBA colors (from world.extraBuffer), per-point sizes (from attr.w), fwidth-AA SDF shapes (disc/soft/square/ring),
// perspective/ortho sizeAttenuation, spherical & cylindrical billboards, spriteCenter/spriteRotation, blend presets, depthTest/depthWrite, and r32uint pickAt().
import { clamp, computeBounds, mat4, normalizeLight, VERTEX_STRIDE_BYTES, VERTEX_STRIDE_FLOATS } from '../core/index.mjs';
import { refuse } from './live-scene.mjs';
import { COMMON_WGSL, MAT_UV_WGSL } from './pbr-include.mjs';
import { placeRecord } from './scene-records.mjs';

/** Shared frozen unit quad mesh for camera-facing sprites (all sprites share 4 vertices = 192 B in the mega-slab). */
export const SPRITE_QUAD = /* @__PURE__ */ Object.freeze({
  positions: /* @__PURE__ */ new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]),
  normals: /* @__PURE__ */ new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
  uvs: /* @__PURE__ */ new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
  indices: /* @__PURE__ */ new Uint16Array([0, 1, 2, 0, 2, 3]),
  topology: 'triangle-list',
});

function recomputeNormalsCpu(src, vc) {
  const pos = src.positions, ix = src.indices, ic = src.indexCount ?? ix?.length ?? vc;
  const nrm = (src.normals instanceof Float32Array && src.normals.length >= vc * 3) ? src.normals.fill(0, 0, vc * 3) : (src.normals = new Float32Array(vc * 3));
  for (let i = 0; i + 2 < ic; i += 3) {
    const a = ix ? ix[i] : i, b = ix ? ix[i + 1] : i + 1, c = ix ? ix[i + 2] : i + 2;
    if (a >= vc || b >= vc || c >= vc) continue;
    const pa = a * 3, pb = b * 3, pc = c * 3;
    const ux = pos[pb] - pos[pa], uy = pos[pb + 1] - pos[pa + 1], uz = pos[pb + 2] - pos[pa + 2];
    const vx = pos[pc] - pos[pa], vy = pos[pc + 1] - pos[pa + 1], vz = pos[pc + 2] - pos[pa + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    nrm[pa] += nx; nrm[pa + 1] += ny; nrm[pa + 2] += nz; nrm[pb] += nx; nrm[pb + 1] += ny; nrm[pb + 2] += nz; nrm[pc] += nx; nrm[pc + 1] += ny; nrm[pc + 2] += nz;
  }
  for (let o = 0, end = vc * 3; o < end; o += 3) {
    const x = nrm[o], y = nrm[o + 1], z = nrm[o + 2], l = Math.hypot(x, y, z);
    if (l > 1e-12) { nrm[o] = x / l; nrm[o + 1] = y / l; nrm[o + 2] = z / l; } else { nrm[o] = 0; nrm[o + 1] = 1; nrm[o + 2] = 0; }
  }
}

let vScr = null, eScr = null, mScr = null;

/** Shared in-place dynamic vertex streamer for `GpuScene`, WebGL 2, and Software backends (`0` index writes, `0` bundle invalidation). */
export function streamVertices(w, ref, patch, opts = null, packV = null, packE = null, packM = null) {
  if (!w || !patch || typeof patch !== 'object') return refuse('updateMeshVertices needs a patch object.');
  const rec = (ref != null && typeof ref !== 'object') ? w.records.find(ref) : null;
  let e = (ref && typeof ref === 'object') ? (ref.source && ref.vertices != null ? ref : w.meshes.get(ref)) : (rec?.mesh ?? w.scatter.find((s) => s.id === ref || s.name === ref)?.mesh);
  if (!e) return refuse(`Unknown mesh "${typeof ref === 'object' ? 'mesh' : ref}" in updateMeshVertices.`);
  const pos = patch.positions ?? patch.pos, nrm = patch.normals ?? patch.norm, uv = patch.uvs ?? patch.uv, uv1 = patch.uvs1;
  const attr = patch.attributes ?? patch.attr, col = patch.colors ?? patch.col, tan = patch.tangents, sz = patch.sizes, sm = patch.surfaceMasks, rN = Boolean(opts?.recomputeNormals);
  if (!pos && !nrm && !uv && !uv1 && !attr && !col && !tan && !sz && !sm && !rN) return refuse('updateMeshVertices: empty patch.');
  if (opts?.isolate && rec && e.users > 1) {
    const s = e.source, cl = { ...s };
    for (const k of ['positions', 'normals', 'uvs', 'uvs1', 'attributes', 'colors', 'tangents', 'sizes', 'surfaceMasks']) if (s[k]?.slice) cl[k] = s[k].slice();
    w.setMesh(rec, cl); e = rec.mesh;
  }
  const src = e.source, vc = e.vertices ?? src.vertexCount ?? Math.floor(src.positions.length / 3), start = opts?.startVertex ?? 0;
  if (!Number.isInteger(start) || start < 0 || start >= vc) return refuse(`updateMeshVertices: startVertex ${start} out of bounds [0, ${vc}).`);
  const rem = vc - start, inf = pos ? pos.length / 3 : nrm ? nrm.length / 3 : uv ? uv.length / 2 : uv1 ? uv1.length / 2 : attr ? attr.length / 4 : tan ? tan.length / 4 : sz ? sz.length : sm ? sm.length / (sm.length === rem * 4 ? 4 : sm.length === rem * 3 ? 3 : sm.length % 4 === 0 ? 4 : 3) : col ? col.length / (src.colors ? (src.colors.length >= vc * 4 ? 4 : 3) : col.length === rem * 4 ? 4 : col.length === rem * 3 ? 3 : (col instanceof Uint8Array || col instanceof Uint8ClampedArray) ? 4 : (col.length % 4 === 0 ? 4 : 3)) : rem;
  const count = opts?.vertexCount ?? Math.floor(inf);
  if (!Number.isInteger(count) || count <= 0 || start + count > vc) return refuse(`updateMeshVertices: slice [${start}, ${start + count}) exceeds ${vc}.`);
  if (pos && w.device && w.makeBuffer && (opts?.motionActive || w.motionActive)) {
    const p0 = src.positions, n3 = vc * 3;
    e.prevPosBuf ??= w.makeBuffer(n3 * 4, GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, null, 'mesh-prev-pos');
    const s32 = p0 instanceof Float32Array ? p0 : Float32Array.from(p0);
    w.device.queue.writeBuffer(e.prevPosBuf, 0, s32, 0, Math.min(s32.length, n3));
    e._prevPosDirty = true;
    e._prevPosNeedsSync = true;
  } else w.beforeVerticesMutated?.(e, start, count, Boolean(pos), opts);
  const putF = (k, a, st, fill) => {
    if (!a || src[k] === a) return;
    let d = src[k];
    if (!(d instanceof Float32Array) || d.length < vc * st) {
      const prev = d; d = new Float32Array(vc * st);
      if (fill) for (let i = 0; i < d.length; i++) d[i] = fill[i % fill.length];
      if (prev?.length) d.set(prev.length > d.length ? prev.subarray(0, d.length) : prev);
      src[k] = d;
    }
    const n = count * st, off = start * st;
    if (a instanceof Float32Array && a.length >= n) d.set(a.subarray(0, n), off);
    else for (let i = 0; i < n; i++) d[off + i] = a[i];
  };
  putF('positions', pos, 3); putF('normals', nrm, 3, [0, 1, 0]); putF('uvs', uv, 2); putF('uvs1', uv1, 2);
  putF('attributes', attr, 4, [0, 1, 0, 1]); putF('tangents', tan, 4); putF('sizes', sz, 1, [1]);
  if (col && src.colors !== col) {
    const pU8 = col instanceof Uint8Array || col instanceof Uint8ClampedArray, pS = col.length >= count * 4 ? 4 : 3;
    let d = src.colors;
    const dU8 = d ? (d instanceof Uint8Array || d instanceof Uint8ClampedArray) : pU8, dS = d ? (d.length >= vc * 4 ? 4 : 3) : pS;
    if (!d || d.length < vc * dS) d = src.colors = dU8 ? new Uint8Array(vc * dS).fill(255) : new Float32Array(vc * dS).fill(1);
    for (let i = 0; i < count; i++) for (let k = 0; k < dS; k++) {
      let v = k < pS ? col[i * pS + k] : (pU8 ? 255 : 1);
      d[(start + i) * dS + k] = dU8 === pU8 ? v : dU8 ? clamp(Math.round(v * 255), 0, 255) : v / 255;
    }
  }
  if (sm && src.surfaceMasks !== sm) {
    const pU8 = sm instanceof Uint8Array || sm instanceof Uint8ClampedArray, pS = sm.length >= count * 4 ? 4 : 3;
    let d = src.surfaceMasks;
    if (!(d instanceof Uint8Array) || d.length < vc * 4) {
      d = src.surfaceMasks = new Uint8Array(vc * 4);
      for (let i = 0; i < vc; i++) { d[i * 4] = 255; d[i * 4 + 1] = 255; }
    }
    for (let i = 0; i < count; i++) {
      const o = (start + i) * 4, k = i * pS;
      d[o] = pU8 ? sm[k] : clamp(Math.round(sm[k] * 255), 0, 255);
      d[o + 1] = pU8 ? sm[k + 1] : clamp(Math.round(sm[k + 1] * 255), 0, 255);
      d[o + 2] = pU8 ? sm[k + 2] : clamp(Math.round(sm[k + 2] * 255), 0, 255);
      d[o + 3] = pS === 4 ? (pU8 ? sm[k + 3] : clamp(Math.round(sm[k + 3] * 255), 0, 255)) : 255;
    }
  }
  if (rN) recomputeNormalsCpu(src, vc);
  let moved = false;
  if (opts?.bounds) {
    const b = opts.bounds;
    if (b.min && b.max) {
      const h = [(b.max[0] - b.min[0]) * 0.5, (b.max[1] - b.min[1]) * 0.5, (b.max[2] - b.min[2]) * 0.5];
      e.bounds = { center: [(b.min[0] + b.max[0]) * 0.5, (b.min[1] + b.max[1]) * 0.5, (b.min[2] + b.max[2]) * 0.5], half: h, radius: Math.hypot(h[0], h[1], h[2]) };
    } else if (b.center) {
      const r = Number(b.radius) || 0, h = b.half ? [...b.half] : [r, r, r];
      e.bounds = { center: [...b.center], half: h, radius: r || Math.hypot(h[0], h[1], h[2]) };
    }
    moved = true;
  } else if (pos) {
    if ((start === 0 && count === vc) || opts?.tightBounds || !e.bounds) {
      const b = computeBounds(src.positions); e.bounds = { center: b.center, half: b.size.map((s) => s / 2), radius: b.radius };
    } else {
      const c = e.bounds.center, h = e.bounds.half, p = src.positions;
      let x0 = c[0] - h[0], y0 = c[1] - h[1], z0 = c[2] - h[2], x1 = c[0] + h[0], y1 = c[1] + h[1], z1 = c[2] + h[2];
      for (let o = start * 3, end = (start + count) * 3; o < end; o += 3) {
        if (p[o] < x0) x0 = p[o]; if (p[o] > x1) x1 = p[o];
        if (p[o + 1] < y0) y0 = p[o + 1]; if (p[o + 1] > y1) y1 = p[o + 1];
        if (p[o + 2] < z0) z0 = p[o + 2]; if (p[o + 2] > z1) z1 = p[o + 2];
      }
      e.bounds = { center: [(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5], half: [(x1 - x0) * 0.5, (y1 - y0) * 0.5, (z1 - z0) * 0.5], radius: Math.hypot(x1 - x0, y1 - y0, z1 - z0) * 0.5 };
    }
    moved = true;
  }
  const mask = ((pos || nrm || uv || attr || sz || rN) ? 1 : 0) | ((col || uv1 || tan || (uv && !src.uvs1)) ? 2 : 0) | (sm ? 4 : 0);
  const s0 = rN ? 0 : start, c0 = rN ? vc : count;
  if (w.put && packV && packE) {
    if (mask & 1) {
      const vn = c0 * VERTEX_STRIDE_FLOATS;
      if (!vScr || vScr.length < vn) vScr = new Float32Array(Math.max(vn, 1024));
      w.put(w.vertexBuffer, (e.baseVertex + s0) * VERTEX_STRIDE_BYTES, packV(src, c0, vScr.subarray(0, vn), s0));
    }
    if (mask & 2) {
      const en = c0 * 4;
      if (!eScr || eScr.length < en) eScr = new Float32Array(Math.max(en, 256));
      w.put(w.extraBuffer, (e.baseVertex + s0) * 16, packE(src, c0, eScr.subarray(0, en), s0));
    }
    if ((mask & 4) && packM && w.ensureSurfaceMasksBuffer) {
      const had = Boolean(w.surfaceMasksBuffer), mn = c0 * 4;
      if (!mScr || mScr.length < mn) mScr = new Uint8Array(Math.max(mn, 256));
      w.put(w.ensureSurfaceMasksBuffer(), (e.baseVertex + s0) * 4, packM(src, c0, mScr.subarray(0, mn), s0));
      if (!had) w.bundlesDirty = true;
    }
    w.cullDirty = true;
  } else w.verticesUpdated?.(e, s0, c0, mask);
  if (moved) {
    let sh = false;
    for (const x of w.records) if (x.mesh === e) { placeRecord(x); if (x.visible && x.castShadow) sh = true; }
    for (const s of w.scatter) if (s.mesh === e) { w.rescattered(s); if (!s.hidden && s.castShadow) sh = true; }
    w.boundsDirty = true; if (sh) w.shadowVersion++;
  }
  return true;
}

/** Fallback `drawPoints` helper for WebGL 2 & Software renderers (0 B in boot bundles). */
export function runFallbackDrawPoints(r, w, a, b = null, c = null) {
  if (!w) { refuse('drawPoints before init.'); return null; }
  const o = typeof a === 'string' ? (c ?? {}) : (Array.isArray(a) || ArrayBuffer.isView(a)) ? (b ?? {}) : (a ?? {});
  const raw = typeof a === 'string' ? b : (Array.isArray(a) || ArrayBuffer.isView(a)) ? a : (a?.positions ?? a?.points);
  const pos = raw instanceof Float32Array ? raw : ArrayBuffer.isView(raw) ? Float32Array.from(raw) : Array.isArray(raw) ? Float32Array.from(typeof raw[0] === 'number' ? raw : raw.flat()) : new Float32Array(0);
  if (pos.length < 3 || pos.length % 3 || !pos.every(Number.isFinite)) { refuse('drawPoints needs finite [x, y, z] points.'); return null; }
  const id = String(typeof a === 'string' ? a : (o.id ?? w.records.freeId(`points_${w.records.objects.length}`)));
  const mesh = { positions: pos, topology: 'point-list', ...(o.colors ? { colors: ArrayBuffer.isView(o.colors) ? o.colors : Float32Array.from(o.colors) } : null), ...(o.sizes ? { sizes: o.sizes instanceof Float32Array ? o.sizes : Float32Array.from(o.sizes) } : null) };
  const mat = { color: o.color ?? '#ffffff', unlit: true, pointSize: o.size ?? o.pointSize ?? 4, pointShape: o.shape ?? o.pointShape ?? 'disc', sizeAttenuation: Boolean(o.sizeAttenuation), ...(o.opacity !== undefined && { opacity: o.opacity }), ...(o.texture !== undefined && { baseColorTexture: o.texture }), ...(o.blending !== undefined && { blending: o.blending }), ...(o.blend !== undefined && { blend: o.blend }), ...(o.depthTest !== undefined && { depthTest: o.depthTest }), ...(o.depthWrite !== undefined && { depthWrite: o.depthWrite }) };
  const ok = w.records.byId.has(id) ? (r.setMesh(id, mesh) && r.updateMaterial(id, mat) && (!o.transform || r.updateTransform(id, o.transform))) : r.addObject({ id, mesh, material: mat, castShadow: false, ...(o.transform ? { transform: o.transform } : null) });
  return ok ? id : null;
}

/** Fallback `addSprite` helper for WebGL 2 & Software renderers (0 B in boot bundles). */
export function runFallbackAddSprite(r, w, idOrOpts, maybeOpts = null) {
  if (!w) { refuse('addSprite before init.'); return null; }
  const isO = idOrOpts && typeof idOrOpts === 'object', o = isO ? idOrOpts : (maybeOpts ?? {});
  const id = String(!isO && idOrOpts != null ? idOrOpts : (o.id ?? w.records.freeId(`sprite_${w.records.objects.length}`)));
  const sc = o.scale ?? 1, scale = typeof sc === 'number' ? [sc, sc, 1] : [sc[0] ?? 1, sc[1] ?? sc[0] ?? 1, sc[2] ?? 1];
  const transform = { pos: o.pos ?? [0, 0, 0], scale };
  const mat = { color: o.color ?? '#ffffff', unlit: true, doubleSided: true, billboard: o.cylindrical ? 'cylindrical' : true, sizeAttenuation: o.sizeAttenuation !== false, ...(o.rotation !== undefined && { spriteRotation: o.rotation }), ...(o.center !== undefined && { spriteCenter: o.center }), ...(o.opacity !== undefined && { opacity: o.opacity }), ...(o.texture !== undefined && { baseColorTexture: o.texture }), ...(o.uvOffset !== undefined && { uvOffset: o.uvOffset }), ...(o.uvScale !== undefined && { uvScale: o.uvScale }), ...(o.alphaCutoff !== undefined && { alphaCutoff: o.alphaCutoff }), ...(o.blending !== undefined && { blending: o.blending }), ...(o.blend !== undefined && { blend: o.blend }), ...(o.depthTest !== undefined && { depthTest: o.depthTest }), ...(o.depthWrite !== undefined && { depthWrite: o.depthWrite }) };
  const ok = w.records.byId.has(id) ? (r.updateTransform(id, transform) && r.updateMaterial(id, mat)) : r.addObject({ id, mesh: SPRITE_QUAD, transform, material: mat, castShadow: false });
  return ok ? id : null;
}

/** Shared camera-facing billboard matrix builder for WebGL 2 & Software fallbacks (0 B in boot bundles). */
export function buildBillboardMatrix(item, cam, rte, vh, out) {
  const m = item.matrix, v = cam.view, p64 = item.rec?.pos64, ox = rte ? rte[0] : 0, oy = rte ? rte[1] : 0, oz = rte ? rte[2] : 0;
  const wx = (p64 ? p64[0] : m[12]) - ox, wy = (p64 ? p64[1] : m[13]) - oy, wz = (p64 ? p64[2] : m[14]) - oz;
  let sx = Math.hypot(m[0], m[1], m[2]) || 1, sy = Math.hypot(m[4], m[5], m[6]) || 1;
  let rx = v[0], ry = v[4], rz = v[8], ux = v[1], uy = v[5], uz = v[9];
  const mat = item.material;
  if (mat.billboard === 'cylindrical') {
    ux = 0; uy = 1; uz = 0;
    const tx = (rte ? 0 : cam.eye[0]) - wx, tz = (rte ? 0 : cam.eye[2]) - wz, tl = Math.hypot(tx, tz);
    if (tl > 1e-6) { rx = tz / tl; ry = 0; rz = -tx / tl; }
  }
  if (mat.sizeAttenuation === false) {
    const dist = Math.max((wx - (rte ? 0 : cam.eye[0])) * -v[2] + (wy - (rte ? 0 : cam.eye[1])) * -v[6] + (wz - (rte ? 0 : cam.eye[2])) * -v[10], cam.near ?? 0.05);
    const k = ((cam.projGL?.[15] === 1 || cam.ortho) ? 2 : 2 * dist) / Math.max((cam.projGL?.[5] || 1) * vh, 1);
    sx *= k; sy *= k;
  }
  const rot = mat.spriteRotation || 0, cr = Math.cos(rot), sr = Math.sin(rot);
  const bx = rx * cr + ux * sr, by = ry * cr + uy * sr, bz = rz * cr + uz * sr;
  const tx = ux * cr - rx * sr, ty = uy * cr - ry * sr, tz = uz * cr - rz * sr;
  const cen = mat.spriteCenter ?? [0.5, 0.5], ax = (0.5 - cen[0]) * sx, ay = (0.5 - cen[1]) * sy;
  out[0] = bx * sx; out[1] = by * sx; out[2] = bz * sx; out[3] = 0;
  out[4] = tx * sy; out[5] = ty * sy; out[6] = tz * sy; out[7] = 0;
  out[8] = by * tz - bz * ty; out[9] = bz * tx - bx * tz; out[10] = bx * ty - by * tx; out[11] = 0;
  out[12] = wx + bx * ax + tx * ay; out[13] = wy + by * ax + ty * ay; out[14] = wz + bz * ax + tz * ay; out[15] = 1;
  return out;
}

/** Normalize Float32 / Uint8 / array vertex colors to packed Float32Array for WebGL 2 (0 B in boot bundle). */
export function normColorFloat(c, vc) {
  if (!c) return null;
  const stride = c.length >= vc * 4 ? 4 : 3;
  if (c instanceof Float32Array) return { data: c, stride };
  const out = new Float32Array(vc * stride), sc = (c instanceof Uint8Array || c instanceof Uint8ClampedArray) ? 1 / 255 : 1;
  for (let i = 0; i < out.length; i++) out[i] = (c[i] ?? (sc === 1 ? 1 : 255)) * sc;
  return { data: out, stride };
}

/** In-place `gl.bufferSubData` vertex streaming helper for WebGL 2 fallback (0 B in boot bundle). */
export function runWebGl2StreamMesh(gl, s, e, start, count, mask, fns) {
  const gm = s.mesh.get(e.source);
  if (!gm) return;
  fns.bindVao(gl, s.st, null);
  const sub = (key, data, stride, loc) => {
    if (gm[key]) { gl.bindBuffer(gl.ARRAY_BUFFER, gm[key]); gl.bufferSubData(gl.ARRAY_BUFFER, start * stride * 4, data.subarray(start * stride, (start + count) * stride)); }
    else { gm[key] = fns.buf(gm.own, gl.ARRAY_BUFFER, data); fns.bindVao(gl, s.st, gm.vao); fns.attr(loc, stride, gm[key]); fns.bindVao(gl, s.st, null); }
  };
  if (mask & 1) { fns.packVerts(e.source, gm.vertices, start, count); sub('vbo', gm.vertices, VERTEX_STRIDE_FLOATS, 0); }
  if (mask & 2) {
    if (e.source.colors) {
      const ci = normColorFloat(e.source.colors, gm.vc);
      if (gm.colors && gm.colorSize !== ci.stride) gm.colors = null;
      gm.colorSize = ci.stride;
      sub('colors', ci.data, ci.stride, 8);
    }
    if (e.source.uvs1) sub('uvs1', e.source.uvs1 instanceof Float32Array ? e.source.uvs1 : Float32Array.from(e.source.uvs1), 2, 9);
    if (e.source.tangents) sub('tangents', e.source.tangents instanceof Float32Array ? e.source.tangents : Float32Array.from(e.source.tangents), 4, 10);
  }
  if ((mask & 4) && e.source.surfaceMasks) {
    const raw = e.source.surfaceMasks, st = raw.length >= gm.vc * 4 ? 4 : 3, isU8 = raw instanceof Uint8Array || raw instanceof Uint8ClampedArray;
    const u8 = isU8 && st === 4 && raw.length >= gm.vc * 4 ? raw : (() => {
      const out = new Uint8Array(gm.vc * 4);
      for (let i = 0; i < gm.vc; i++) {
        const k = i * st;
        out[i * 4] = isU8 ? raw[k] : clamp(Math.round(raw[k] * 255), 0, 255);
        out[i * 4 + 1] = isU8 ? raw[k + 1] : clamp(Math.round(raw[k + 1] * 255), 0, 255);
        out[i * 4 + 2] = isU8 ? raw[k + 2] : clamp(Math.round(raw[k + 2] * 255), 0, 255);
        out[i * 4 + 3] = st === 4 ? (isU8 ? raw[k + 3] : clamp(Math.round(raw[k + 3] * 255), 0, 255)) : 255;
      }
      return out;
    })();
    if (gm.surfaceMasks) { gl.bindBuffer(gl.ARRAY_BUFFER, gm.surfaceMasks); gl.bufferSubData(gl.ARRAY_BUFFER, start * 4, u8.subarray(start * 4, (start + count) * 4)); }
    else {
      gm.surfaceMasks = fns.buf(gm.own, gl.ARRAY_BUFFER, u8);
      fns.bindVao(gl, s.st, gm.vao); fns.attr(11, 4, gm.surfaceMasks, gl.UNSIGNED_BYTE, true);
      if (gm.bVao) { fns.bindVao(gl, s.st, gm.bVao); fns.attr(11, 4, gm.surfaceMasks, gl.UNSIGNED_BYTE, true); }
      fns.bindVao(gl, s.st, null);
    }
  }
  for (const it of s.items) if (it.gm === gm) { it.radius = e.bounds.radius; fns.place(it); if (gm.targets.length) fns.morph(it); }
}

/** WebGL 2 point-cloud uniform, blend-preset, and local-light packing helpers (0 B in boot bundle). */
const GL_POINT_FACES = /* @__PURE__ */ Object.freeze([
  [[1, 0, 0], [0, -1, 0]], [[-1, 0, 0], [0, -1, 0]],
  [[0, 1, 0], [0, 0, 1]], [[0, -1, 0], [0, 0, -1]],
  [[0, 0, 1], [0, -1, 0]], [[0, 0, -1], [0, -1, 0]],
]);
export function packGlLights(lights, rte, out, lsh, shOn, maxLt = 64) {
  out.fill(0);
  lsh.mode = 0; lsh.idx = -1;
  const ox = rte ? rte[0] : 0, oy = rte ? rte[1] : 0, oz = rte ? rte[2] : 0;
  let n = 0;
  for (let i = 0, len = Math.min(lights.length, maxLt); i < len; i++) {
    const l = normalizeLight(lights[i], i);
    if (!l) continue;
    const idx = n++, o = 4 + idx * 16, { type, pos, intensity: pw } = l, d = type === 'point' ? [0, -1, 0] : l.dir;
    out.set(l.color, o + 4); out[o + 7] = pw; out.set(d, o + 8); out[o + 11] = out[o + 12] = -2; out[o + 13] = l.radius; out[o + 15] = 1;
    if (type === 'directional') { out[o + 3] = 1e6; out[o + 13] = 0.25; out[o + 15] = 2; }
    else {
      const px = pos[0] - ox, py = pos[1] - oy, pz = pos[2] - oz;
      const rng = l.range ?? clamp(Math.sqrt(Math.max(pw, 0.1) / 0.002), 45, 5000);
      out[o] = px; out[o + 1] = py; out[o + 2] = pz; out[o + 3] = rng;
      if (type === 'spot') { out[o + 11] = Math.cos(l.outerCone); out[o + 12] = Math.cos(l.innerCone); }
      if (shOn && l.castShadow && !lsh.mode) {
        lsh.idx = idx;
        if (type === 'spot') {
          lsh.mode = 1; out[1] = idx + 1; out[2] = 1; out[3] = 1 / 512;
          const up = Math.abs(d[1]) > 0.94 ? [0, 0, 1] : [0, 1, 0];
          mat4.perspectiveGL(clamp(l.outerCone * 2.08, 0.25, Math.PI * 0.92), 1, 0.1, Math.max(rng, 2), lsh.p);
          mat4.lookAt([px, py, pz], [px + d[0], py + d[1], pz + d[2]], up, lsh.v);
          mat4.multiply(lsh.p, lsh.v, lsh.m.subarray(0, 16));
        } else {
          lsh.mode = 2; out[1] = idx + 1; out[2] = 2; out[3] = 1 / 256;
          mat4.perspectiveGL(Math.PI / 2, 1, 0.1, Math.max(rng, 2), lsh.p);
          for (let f = 0; f < 6; f++) {
            const [fd, fu] = GL_POINT_FACES[f];
            mat4.lookAt([px, py, pz], [px + fd[0], py + fd[1], pz + fd[2]], fu, lsh.v);
            mat4.multiply(lsh.p, lsh.v, lsh.m.subarray(f * 16, f * 16 + 16));
          }
        }
      }
    }
  }
  return (out[0] = n);
}
export function setGlPointUniform(gl, loc, item, f, fallbackH) {
  const m = item.material, sy = ((f.cam?.projGL?.[15] === 1 || f.cam?.ortho) ? 1 : (f.cam?.projGL?.[5] || 1)) * (f.vh || fallbackH) * 0.5;
  gl.uniform4f(loc, m.pointSize || 4, SHAPE_CODES[m.pointShape] ?? 0, item.mode === 0 ? (m.sizeAttenuation ? 2 : 1) : 0, sy);
}
export function applyGlBlend(gl, bl) {
  const add = bl !== 'subtractive';
  if (add) gl.blendEquation?.(gl.FUNC_ADD); else gl.blendEquationSeparate?.(gl.FUNC_REVERSE_SUBTRACT, gl.FUNC_ADD);
  const f = bl === 'additive' || !add ? [gl.SRC_ALPHA, gl.ONE] : bl === 'multiply' ? [gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA] : bl === 'premultiplied' ? [gl.ONE, gl.ONE_MINUS_SRC_ALPHA] : [gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA];
  gl.blendFunc(f[0], f[1]);
}

/** Software fallback point-cloud rasterizer (0 B in boot bundle). */
export function drawSoftwarePoints(item, noDepth, ctx) {
  const { cam, isOrtho, nearZ, zSpan, width, height, mode, depth, nearest, pickIds, picture, stats, c, ingredient, blendPixel } = ctx;
  const { mesh } = item.entry, { positions: pos, colors: col, sizes: sz } = mesh, m = item.matrix, vp = cam.viewProjGL, mat = item.material;
  const count = Math.floor(pos.length / 3), cs = col ? Math.round(col.length / count) : 0, sc = (col instanceof Uint8Array || col instanceof Uint8ClampedArray) ? 1 / 255 : 1;
  const sh = mat.pointShape, py = (isOrtho ? 1 : (cam.projGL?.[5] || 1)) * height * 0.5;
  for (let i = 0; i < count; i++) {
    const px = pos[i * 3], py0 = pos[i * 3 + 1], pz = pos[i * 3 + 2];
    const wx = m[0] * px + m[4] * py0 + m[8] * pz + m[12], wy = m[1] * px + m[5] * py0 + m[9] * pz + m[13], wz = m[2] * px + m[6] * py0 + m[10] * pz + m[14];
    const cw = vp[3] * wx + vp[7] * wy + vp[11] * wz + vp[15];
    if (!isOrtho && cw <= nearZ) continue;
    const iw = 1 / Math.max(cw, 1e-6), sx = ((vp[0] * wx + vp[4] * wy + vp[8] * wz + vp[12]) * iw * 0.5 + 0.5) * width;
    const sy = (0.5 - (vp[1] * wx + vp[5] * wy + vp[9] * wz + vp[13]) * iw * 0.5) * height;
    const dist = isOrtho ? nearZ + ((vp[2] * wx + vp[6] * wy + vp[10] * wz + vp[14]) * 0.5 + 0.5) * zSpan : cw;
    const rad = Math.max(0.5, (mat.pointSize || 4) * (sz?.[i] ?? 1) * (mat.sizeAttenuation ? py * iw : 1) * 0.5);
    const x0 = Math.max(0, Math.floor(sx - rad)), x1 = Math.min(width - 1, Math.ceil(sx + rad));
    const y0 = Math.max(0, Math.floor(sy - rad)), y1 = Math.min(height - 1, Math.ceil(sy + rad));
    if (x0 > x1 || y0 > y1) continue;
    for (let k = 0; k < 3; k++) c[k] = mat.color[k] * (cs >= 3 ? col[i * cs + k] * sc : 1) + mat.emissive[k];
    const op = clamp(mat.opacity * (cs >= 4 ? col[i * cs + 3] * sc : 1), 0, 1);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const d = Math.hypot((x + 0.5 - sx) / rad, (y + 0.5 - sy) / rad);
      const cov = sh === 'square' ? 1 : sh === 'soft' ? (d >= 1 ? 0 : (1 - d) ** 2) : sh === 'ring' ? Number(d <= 1 && d >= 0.6) : Number(d <= 1);
      const k = cov * op, pixel = y * width + x;
      if (k <= 0.004 || (!noDepth && dist >= depth[pixel])) continue;
      if (noDepth || dist < nearest[pixel]) { nearest[pixel] = dist; pickIds[pixel] = item.pickId; }
      if (mode !== 0) ingredient(mode, c, 0, 1, 0, mat.roughness, 0, 1, dist, item.pickId, c);
      blendPixel(picture, pixel * 3, c, k, mat.blending);
      stats.pixelsShaded++;
    }
  }
}

const SLOT_BYTES = 256;
const SHAPE_CODES = /* @__PURE__ */ Object.freeze({ disc: 0, circle: 0, soft: 1, smooth: 1, square: 2, quad: 2, ring: 3 });

/** WebGPU 1.0 blend presets matching Wave 5 Section 3.4A (`normal`, `additive`, `multiply`, `subtractive`, `premultiplied`). */
export const BLEND_STATES = /* @__PURE__ */ Object.freeze({
  normal: {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  },
  additive: {
    color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
  },
  multiply: {
    color: { srcFactor: 'dst', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  },
  subtractive: {
    color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'reverse-subtract' },
    alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
  },
  premultiplied: {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  },
});

/** Resolve a material/option blend state + deterministic pipeline cache key. */
export function resolveBlendState(blending = 'normal', customBlend = null) {
  if (customBlend && typeof customBlend === 'object' && customBlend.color) {
    const c = customBlend.color, a = customBlend.alpha ?? c;
    const key = `c:${c.srcFactor ?? 'one'}:${c.dstFactor ?? 'zero'}:${c.operation ?? 'add'}:${a.srcFactor ?? 'one'}:${a.dstFactor ?? 'zero'}:${a.operation ?? 'add'}`;
    return { blend: customBlend, key };
  }
  const name = typeof blending === 'string' && Object.hasOwn(BLEND_STATES, blending) ? blending : 'normal';
  return { blend: BLEND_STATES[name], key: name };
}

const HAS_CLIP_PLANES = COMMON_WGSL.includes('clipPlanes');
const CLIP_FN_WGSL = HAS_CLIP_PLANES
  ? `fn ptClipDiscard(wp:vec3f,xF:u32)->bool{
  let cnt=min(u_frame.clipMeta.x,6u);
  if(cnt==0u){return false;}
  let mask=u_frame.clipMeta.y|((xF>>16u)&63u);
  if(mask==0u){return false;}
  let inter=(xF&(1u<<22u))!=0u;
  var anyIn=false;
  for(var ci=0u;ci<cnt;ci++){
    if((mask&(1u<<ci))==0u){continue;}
    let pl=u_frame.clipPlanes[ci];
    let sd=dot(pl.xyz,wp)+pl.w;
    if(inter){if(sd>=0.0){anyIn=true;}}
    else if(sd<0.0){return true;}
  }
  return inter&&!anyIn;
}`
  : `fn ptClipDiscard(_wp:vec3f,_xF:u32)->bool{return false;}`;

const G0_MAIN_TEX = `@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;
@group(0)@binding(5)var texSampler:sampler;
@group(0)@binding(14)var extAlbedoTex:texture_2d_array<f32>;
@group(0)@binding(17)var<storage,read>matExt:array<vec4f>;`;

const G0_PICK_TEX = `@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;
@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;
@group(0)@binding(3)var texSampler:sampler;
@group(0)@binding(4)var extAlbedoTex:texture_2d_array<f32>;
@group(0)@binding(5)var<storage,read>matExt:array<vec4f>;`;

const TEX_HELPER_WGSL = `fn sampPointTex(m:MaterialGpu,mid:u32,uv:vec2f,dux:vec2f,duy:vec2f)->vec4f{
  let li=i32(round(m.texMapping.x));
  if(li<0){return vec4f(1.0);}
  let lu=u32(li);
  let us=max(m.texMapping.y,0.001);
  let gx=matUvD(dux,us,mid);
  let gy=matUvD(duy,us,mid);
  let edge=max(max(abs(gx.x),abs(gx.y)),max(abs(gy.x),abs(gy.y)));
  let suv=matUv(uv,us,mid,edge);
  let mf=u32(round(max(m.windFlags.w,0.0)));
  if((mf&16u)!=0u){return textureSampleGrad(extAlbedoTex,texSampler,suv,lu,gx,gy);}
  return textureSampleGrad(albedoTex,texSampler,suv,lu,gx,gy);
}`;

function buildPointWgsl(g0, pick) {
  return `${COMMON_WGSL}
${g0}
${MAT_UV_WGSL}
${TEX_HELPER_WGSL}
${CLIP_FN_WGSL}
struct PointParams{hdr:vec4u,cfg:vec4f};
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<storage,read>verts:array<f32>;
@group(1)@binding(2)var<storage,read>extras:array<u32>;
@group(1)@binding(3)var<uniform>u_pt:PointParams;

struct PointVsOut{
  @builtin(position)clip:vec4f,
  @location(0)uv:vec2f,
  @location(1)vCol:vec4f,
  @location(2)worldPos:vec3f,
  @location(3)@interpolate(flat)materialId:u32,
  @location(4)@interpolate(flat)pickId:u32,
};

const PT_CORNERS=array<vec2f,6>(
  vec2f(-1.0,-1.0),vec2f(1.0,-1.0),vec2f(1.0,1.0),
  vec2f(-1.0,-1.0),vec2f(1.0,1.0),vec2f(-1.0,1.0)
);

@vertex fn vs_point(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PointVsOut{
  let deg=PointVsOut(vec4f(2.0,2.0,2.0,1.0),vec2f(0.0),vec4f(1.0),vec3f(0.0),0u,0u);
  let inst=instances[ii];
  if((inst.ids.z&1u)==0u){return deg;}
  let ptIdx=vi/6u;
  if(ptIdx>=u_pt.hdr.y){return deg;}
  let corner=PT_CORNERS[vi%6u];
  let qUv=vec2f(corner.x*0.5+0.5,0.5-corner.y*0.5);
  let gv=u_pt.hdr.x+ptIdx;
  let vo=gv*12u;
  let lp=vec3f(verts[vo],verts[vo+1u],verts[vo+2u]);
  let sizeMul=max(verts[vo+11u],0.0);
  let vCol=unpack4x8unorm(extras[gv*4u]);
  let wpCenter=xPos(inst,lp);
  let sz=max(u_pt.cfg.x*sizeMul,0.0);
  if(sz<=1e-5){return deg;}
  var wp=wpCenter;
  var clip:vec4f;
  if((u_pt.hdr.w&1u)!=0u){
    let camR=safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0));
    let camU=safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
    wp=wpCenter+(camR*corner.x+camU*corner.y)*(0.5*sz);
    clip=u_frame.viewProj*vec4f(wp,1.0);
  }else{
    clip=u_frame.viewProj*vec4f(wpCenter,1.0);
    if(clip.w<=1e-5){return deg;}
    let pxOff=corner*sz*u_frame.viewport.zw;
    clip.x+=pxOff.x*clip.w;
    clip.y+=pxOff.y*clip.w;
  }
  return PointVsOut(clip,qUv,vCol,wp,inst.ids.y,inst.ids.w);
}

fn evalPointShape(uv:vec2f,shape:u32,d:f32,aa:f32)->f32{
  if(shape==2u){return 1.0;}
  if(shape==1u){let s=clamp(1.0-smoothstep(0.15,1.0,d),0.0,1.0);return s*s;}
  if(shape==3u){
    let outer=1.0-smoothstep(1.0-aa,1.0+aa,d);
    let inner=smoothstep(0.62-aa,0.62+aa,d);
    return outer*inner;
  }
  return 1.0-smoothstep(1.0-aa,1.0+aa,d);
}

${pick ? `@fragment fn fs_point_pick(i:PointVsOut)->@location(0)u32{
  let dux=dpdx(i.uv);let duy=dpdy(i.uv);
  let d=length(i.uv*2.0-vec2f(1.0));let aa=max(fwidth(d),0.02);
  let m=materials[i.materialId];
  let xF=u32(round(max(m.windFlags.z,0.0)));
  let ta=sampPointTex(m,i.materialId,i.uv,dux,duy);
  if(ptClipDiscard(i.worldPos,xF)){discard;}
  let cov=evalPointShape(i.uv,u_pt.hdr.z,d,aa);
  let mf=u32(round(max(m.windFlags.w,0.0)));
  let matOp=select(1.0,f32((mf>>8u)&4095u)*(1.0/4095.0),(mf&8u)!=0u);
  let op=select(matOp,u_pt.cfg.z,u_pt.cfg.z>=0.0);
  let alpha=clamp(ta.a*op*i.vCol.a*cov,0.0,1.0);
  if(cov<=0.004||alpha<max(u_pt.cfg.y,0.01)){discard;}
  return i.pickId;
}` : `fn evalPointFrag(i:PointVsOut)->vec4f{
  let dux=dpdx(i.uv);let duy=dpdy(i.uv);
  let d=length(i.uv*2.0-vec2f(1.0));let aa=max(fwidth(d),0.02);
  let m=materials[i.materialId];
  let xF=u32(round(max(m.windFlags.z,0.0)));
  let ta=sampPointTex(m,i.materialId,i.uv,dux,duy);
  if(ptClipDiscard(i.worldPos,xF)){discard;}
  let cov=evalPointShape(i.uv,u_pt.hdr.z,d,aa);
  let mf=u32(round(max(m.windFlags.w,0.0)));
  let matOp=select(1.0,f32((mf>>8u)&4095u)*(1.0/4095.0),(mf&8u)!=0u);
  let op=select(matOp,u_pt.cfg.z,u_pt.cfg.z>=0.0);
  let alpha=clamp(ta.a*op*i.vCol.a*cov,0.0,1.0);
  if(cov<=0.004||alpha<=max(u_pt.cfg.y,0.002)){discard;}
  let al=m.baseColorRough.rgb*ta.rgb*i.vCol.rgb;
  let col=max(al+m.emissiveStrength.rgb*m.emissiveStrength.w,vec3f(0.0));
  if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,al,vec3f(0.0,1.0,0.0),m.baseColorRough.w,0.0,1.0,i.clip.z,i.pickId,u_frame);}
  if((u_pt.hdr.w&2u)!=0u){
    let ul=(mf&4u)!=0u;
    return vec4f(directTm(col,i.clip.xy,u_frame.viewport.zw,select(u_frame.renderParams.x,1.0,ul),select(u_frame.renderParams.w,0.0,ul),(u_frame.modeParams.w>>24u)&3u),alpha);
  }
  return vec4f(col,alpha);
}
struct PointGbufOut{@location(0)c:vec4f,@location(2)gb1:vec4f};
@fragment fn fs_point(i:PointVsOut)->@location(0)vec4f{return evalPointFrag(i);}
@fragment fn fs_point_gbuf(i:PointVsOut)->PointGbufOut{return PointGbufOut(evalPointFrag(i),vec4f(0.0));}`}`;
}

function buildSpriteWgsl(g0, pick) {
  return `${COMMON_WGSL}
${g0}
${MAT_UV_WGSL}
${TEX_HELPER_WGSL}
${CLIP_FN_WGSL}
struct SpriteParams{hdr:vec4u,centerRot:vec4f,cfg:vec4f};
@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
@group(1)@binding(1)var<uniform>u_sp:SpriteParams;

struct SpriteVsOut{
  @builtin(position)clip:vec4f,
  @location(0)uv:vec2f,
  @location(1)worldPos:vec3f,
  @location(2)@interpolate(flat)materialId:u32,
  @location(3)@interpolate(flat)pickId:u32,
};

const SP_UVS=array<vec2f,6>(
  vec2f(0.0,1.0),vec2f(1.0,1.0),vec2f(1.0,0.0),
  vec2f(0.0,1.0),vec2f(1.0,0.0),vec2f(0.0,0.0)
);

@vertex fn vs_sprite(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->SpriteVsOut{
  let deg=SpriteVsOut(vec4f(2.0,2.0,2.0,1.0),vec2f(0.0),vec3f(0.0),0u,0u);
  let inst=instances[ii];
  if((inst.ids.z&1u)==0u){return deg;}
  let uv=SP_UVS[vi%6u];
  let wpCenter=vec3f(inst.m0.w,inst.m1.w,inst.m2.w);
  let sx=length(vec3f(inst.m0.x,inst.m1.x,inst.m2.x));
  let sy=length(vec3f(inst.m0.y,inst.m1.y,inst.m2.y));
  let lx=(uv.x-u_sp.centerRot.x)*sx;
  let ly=((1.0-uv.y)-u_sp.centerRot.y)*sy;
  let rx=lx*u_sp.centerRot.z-ly*u_sp.centerRot.w;
  let ry=lx*u_sp.centerRot.w+ly*u_sp.centerRot.z;
  var wp=wpCenter;
  var clip:vec4f;
  if((u_sp.hdr.x&1u)!=0u){
    var camR:vec3f;
    var camU:vec3f;
    if((u_sp.hdr.x&4u)!=0u){
      camU=vec3f(0.0,1.0,0.0);
      let toCam=u_frame.camPosTime.xyz-wpCenter;
      camR=safeNormalize(cross(camU,vec3f(toCam.x,0.0,toCam.z)),safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0)));
    }else{
      camR=safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0));
      camU=safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
    }
    wp=wpCenter+camR*rx+camU*ry;
    clip=u_frame.viewProj*vec4f(wp,1.0);
  }else{
    clip=u_frame.viewProj*vec4f(wpCenter,1.0);
    if(clip.w<=1e-5){return deg;}
    clip.x+=(rx*2.0*u_frame.viewport.z)*clip.w;
    clip.y+=(ry*2.0*u_frame.viewport.w)*clip.w;
  }
  return SpriteVsOut(clip,uv,wp,inst.ids.y,inst.ids.w);
}

${pick ? `@fragment fn fs_sprite_pick(i:SpriteVsOut)->@location(0)u32{
  let dux=dpdx(i.uv);let duy=dpdy(i.uv);
  let m=materials[i.materialId];
  let xF=u32(round(max(m.windFlags.z,0.0)));
  let ta=sampPointTex(m,i.materialId,i.uv,dux,duy);
  if(ptClipDiscard(i.worldPos,xF)){discard;}
  let mf=u32(round(max(m.windFlags.w,0.0)));
  let matOp=select(1.0,f32((mf>>8u)&4095u)*(1.0/4095.0),(mf&8u)!=0u);
  let op=select(matOp,u_sp.cfg.y,u_sp.cfg.y>=0.0);
  let alpha=clamp(ta.a*op,0.0,1.0);
  if(alpha<max(u_sp.cfg.x,0.01)){discard;}
  return i.pickId;
}` : `fn evalSpriteFrag(i:SpriteVsOut)->vec4f{
  let dux=dpdx(i.uv);let duy=dpdy(i.uv);
  let m=materials[i.materialId];
  let xF=u32(round(max(m.windFlags.z,0.0)));
  let ta=sampPointTex(m,i.materialId,i.uv,dux,duy);
  if(ptClipDiscard(i.worldPos,xF)){discard;}
  let mf=u32(round(max(m.windFlags.w,0.0)));
  let matOp=select(1.0,f32((mf>>8u)&4095u)*(1.0/4095.0),(mf&8u)!=0u);
  let op=select(matOp,u_sp.cfg.y,u_sp.cfg.y>=0.0);
  let alpha=clamp(ta.a*op,0.0,1.0);
  if(alpha<=max(u_sp.cfg.x,0.002)){discard;}
  let al=m.baseColorRough.rgb*ta.rgb;
  let col=max(al+m.emissiveStrength.rgb*m.emissiveStrength.w,vec3f(0.0));
  if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,al,vec3f(0.0,1.0,0.0),m.baseColorRough.w,0.0,1.0,i.clip.z,i.pickId,u_frame);}
  if((u_sp.hdr.x&2u)!=0u){
    let ul=(mf&4u)!=0u;
    return vec4f(directTm(col,i.clip.xy,u_frame.viewport.zw,select(u_frame.renderParams.x,1.0,ul),select(u_frame.renderParams.w,0.0,ul),(u_frame.modeParams.w>>24u)&3u),alpha);
  }
  return vec4f(col,alpha);
}
struct SpriteGbufOut{@location(0)c:vec4f,@location(2)gb1:vec4f};
@fragment fn fs_sprite(i:SpriteVsOut)->@location(0)vec4f{return evalSpriteFrag(i);}
@fragment fn fs_sprite_gbuf(i:SpriteVsOut)->SpriteGbufOut{return SpriteGbufOut(evalSpriteFrag(i),vec4f(0.0));}`}`;
}

export const POINT_CLOUD_WGSL = /* @__PURE__ */ buildPointWgsl(G0_MAIN_TEX, false);
export const POINT_PICK_WGSL = /* @__PURE__ */ buildPointWgsl(G0_PICK_TEX, true);
export const SPRITE_WGSL = /* @__PURE__ */ buildSpriteWgsl(G0_MAIN_TEX, false);
export const SPRITE_PICK_WGSL = /* @__PURE__ */ buildSpriteWgsl(G0_PICK_TEX, true);

/** Shared dynamic 256 B-aligned uniform slab + deferred buffer retirement (zero wraparound, zero in-flight destroy). */
class DynamicParamSlab {
  constructor(device, label, initialSlots = 64, words = 8) {
    this.device = device;
    this.label = label;
    this.slots = initialSlots;
    this.buf = device.createBuffer({ label, size: initialSlots * SLOT_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.u32 = new Uint32Array(words);
    this.f32 = new Float32Array(this.u32.buffer);
    this._retired = [];
    this._whiteBuf = null;
    this._bufIds = new WeakMap();
    this._nextBufId = 1;
  }
  bufId(b) {
    if (!b) return 0;
    let id = this._bufIds.get(b);
    if (!id) { id = this._nextBufId++; this._bufIds.set(b, id); }
    return id;
  }
  whiteFallback() {
    if (!this._whiteBuf) {
      this._whiteBuf = this.device.createBuffer({ label: `${this.label}-white`, size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(this._whiteBuf, 0, new Uint32Array([0xffffffff, 0, 0, 0]));
    }
    return this._whiteBuf;
  }
  flushRetired() {
    for (let i = 0; i < this._retired.length; i++) {
      try { this._retired[i].destroy(); } catch { /* gone with device */ }
    }
    this._retired.length = 0;
  }
  ensureSlot(slotIndex, onGrow) {
    if (slotIndex < this.slots) return false;
    let next = this.slots;
    while (next <= slotIndex) next *= 2;
    this._retired.push(this.buf);
    this.slots = next;
    this.buf = this.device.createBuffer({ label: this.label, size: next * SLOT_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    onGrow?.();
    return true;
  }
  writeSlot(slotIndex) {
    this.device.queue.writeBuffer(this.buf, slotIndex * SLOT_BYTES, this.u32);
  }
  destroy() {
    this.flushRetired();
    try { this.buf?.destroy(); } catch { /* gone with device */ }
    try { this._whiteBuf?.destroy(); } catch { /* gone with device */ }
    this.buf = this._whiteBuf = null;
  }
}

function buildDepthStencil(depthFormat, depthTest, depthWrite, stencil = null) {
  const ds = {
    format: depthFormat,
    depthWriteEnabled: Boolean(depthTest && depthWrite),
    depthCompare: depthTest ? 'greater-equal' : 'always',
  };
  if (stencil && depthFormat === 'depth24plus-stencil8') {
    const face = (f) => ({
      compare: f?.compare ?? stencil.compare ?? 'always',
      failOp: f?.failOp ?? stencil.failOp ?? 'keep',
      depthFailOp: f?.depthFailOp ?? stencil.depthFailOp ?? 'keep',
      passOp: f?.passOp ?? stencil.passOp ?? 'keep',
    });
    ds.stencilFront = face(stencil.front);
    ds.stencilBack = face(stencil.back);
    ds.stencilReadMask = stencil.readMask ?? 0xff;
    ds.stencilWriteMask = stencil.writeMask ?? 0xff;
  }
  return ds;
}

/** Vertex-pulled screen/world-space attributed point cloud drawer (disc/soft/square/ring, sizeAttenuation, pickAt). */
export class PointCloudDrawer {
  constructor(device, mainSceneLayout, a = null, b = null) {
    this.device = device;
    this.mainSceneLayout = mainSceneLayout;
    const isOpts = typeof a === 'object' && a !== null;
    this.defaultFormat = isOpts ? (a.format ?? 'rgba16float') : typeof a === 'string' ? a : typeof b === 'string' ? b : 'rgba16float';
    this.defaultMsaa = isOpts ? (a.msaa ?? 1) : typeof a === 'number' ? a : typeof b === 'number' ? b : 1;
    this.pickLayout = isOpts ? (a.pickLayout ?? null) : null;
    this._mod = device.createShaderModule({ label: 'point-cloud-shader', code: POINT_CLOUD_WGSL });
    this._pickMod = null;
    this._bgl = device.createBindGroupLayout({
      label: 'point-cloud-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });
    this._pl = device.createPipelineLayout({ bindGroupLayouts: [mainSceneLayout, this._bgl] });
    this._pickPl = null;
    this._slab = new DynamicParamSlab(device, 'point-cloud-params', 64);
    this._pipes = new Map();
    this._bgs = new Map();
  }

  get slots() { return this._slab.slots; }

  setPickLayout(pickLayout) {
    if (pickLayout && pickLayout !== this.pickLayout) {
      this.pickLayout = pickLayout;
      this._pickPl = null;
    }
  }

  beginFrame(minSlots = 0) {
    this._slab.flushRetired();
    if (minSlots > this._slab.slots) this._slab.ensureSlot(minSlots - 1, () => this._bgs.clear());
  }

  _pipeline(format, msaa, depthFormat, depthTest, depthWrite, blendKey, blend, pick, pickLayout, stencil, gbuf = false) {
    const gb = !pick && Boolean(gbuf);
    const stKey = stencil && depthFormat === 'depth24plus-stencil8' ? JSON.stringify(stencil) : '';
    const key = `${format}:${msaa}:${depthFormat}:${depthTest ? 1 : 0}:${depthWrite ? 1 : 0}:${pick ? 'pk' : blendKey}:${stKey}:${gb ? 1 : 0}`;
    let p = this._pipes.get(key);
    if (p) return p;
    if (pick) {
      const plLayout = pickLayout ?? this.pickLayout;
      if (!plLayout) return null;
      this._pickMod ??= this.device.createShaderModule({ label: 'point-pick-shader', code: POINT_PICK_WGSL });
      const pl = plLayout === this.pickLayout
        ? (this._pickPl ??= this.device.createPipelineLayout({ bindGroupLayouts: [plLayout, this._bgl] }))
        : this.device.createPipelineLayout({ bindGroupLayouts: [plLayout, this._bgl] });
      p = this.device.createRenderPipeline({
        label: `point-pick-${key}`,
        layout: pl,
        vertex: { module: this._pickMod, entryPoint: 'vs_point' },
        fragment: { module: this._pickMod, entryPoint: 'fs_point_pick', targets: [{ format: 'r32uint' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: buildDepthStencil(depthFormat, depthTest, depthWrite, stencil),
        multisample: { count: 1 },
      });
    } else {
      const clearGb = Boolean(gb && depthWrite);
      const t0Blend = clearGb && blend
        ? { color: blend.color, alpha: { srcFactor: 'zero', dstFactor: 'zero', operation: 'add' } }
        : blend;
      const targets = gb
        ? [{ format, blend: t0Blend }, { format: 'rgba8unorm', writeMask: 0 }, clearGb ? { format: 'rgb10a2unorm' } : { format: 'rgb10a2unorm', writeMask: 0 }]
        : [{ format, blend }];
      p = this.device.createRenderPipeline({
        label: `point-cloud-${key}`,
        layout: this._pl,
        vertex: { module: this._mod, entryPoint: 'vs_point' },
        fragment: { module: this._mod, entryPoint: clearGb ? 'fs_point_gbuf' : 'fs_point', targets },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: buildDepthStencil(depthFormat, depthTest, depthWrite, stencil),
        multisample: { count: msaa },
      });
    }
    this._pipes.set(key, p);
    return p;
  }

  _bindGroup(world) {
    const inst = world.instances.buffer, vert = world.vertexBuffer, ext = world.extraBuffer ?? this._slab.whiteFallback(), pb = this._slab.buf;
    const key = `${this._slab.bufId(inst)}:${this._slab.bufId(vert)}:${this._slab.bufId(ext)}:${this._slab.bufId(pb)}`;
    let bg = this._bgs.get(key);
    if (!bg) {
      if (this._bgs.size > 8) this._bgs.clear();
      bg = this.device.createBindGroup({
        label: 'point-cloud-bg',
        layout: this._bgl,
        entries: [
          { binding: 0, resource: { buffer: inst } },
          { binding: 1, resource: { buffer: vert } },
          { binding: 2, resource: { buffer: ext } },
          { binding: 3, resource: { buffer: pb, offset: 0, size: SLOT_BYTES } },
        ],
      });
      this._bgs.set(key, bg);
    }
    return bg;
  }

  drawItem(pass, item, slotIndex, world, direct = false, format = 'rgba16float', msaa = 1, opts = null) {
    const mesh = item.mesh;
    const ptCount = mesh?.vertices ?? mesh?.count ?? 0;
    if (!ptCount || !item.n) return 0;
    const look = item.r?.material?.look, raw = item.r?.material?.source;
    const size = Math.max(0, Number(opts?.pointSize ?? opts?.size ?? look?.pointSize ?? raw?.pointSize ?? 4) || 4);
    const shapeName = String(opts?.pointShape ?? opts?.shape ?? look?.pointShape ?? raw?.pointShape ?? 'disc').toLowerCase();
    const shape = SHAPE_CODES[shapeName] ?? 0;
    const atten = Boolean(opts?.sizeAttenuation ?? look?.sizeAttenuation ?? raw?.sizeAttenuation ?? false);
    const depthTest = opts?.depthTest ?? ((look?.depthTest ?? raw?.depthTest) !== false);
    const blending = opts?.blending ?? look?.blending ?? raw?.blending ?? 'normal';
    const customBlend = opts?.blend ?? look?.blend ?? raw?.blend ?? null;
    const { blend, key: blendKey } = resolveBlendState(blending, customBlend);
    const opacityRaw = opts?.opacity ?? raw?.opacity;
    const opacity = opacityRaw != null && Number.isFinite(opacityRaw) ? opacityRaw : -1;
    const pick = Boolean(opts?.pick);
    const explicitDw = opts?.depthWrite ?? look?.depthWrite ?? raw?.depthWrite;
    const depthWrite = pick ? depthTest : (explicitDw != null ? Boolean(explicitDw) : (depthTest && blendKey === 'normal' && shape !== 1 && (opacity < 0 || opacity >= 0.999)));
    const depthFormat = opts?.depthFormat ?? 'depth32float';
    const stencil = opts?.stencil ?? look?.stencil ?? raw?.stencil ?? null;
    const pipe = this._pipeline(format, pick ? 1 : msaa, depthFormat, depthTest, depthWrite, blendKey, blend, pick, opts?.pickLayout ?? null, stencil, Boolean(opts?.gbuf));
    if (!pipe) return 0;

    this._slab.ensureSlot(slotIndex, () => this._bgs.clear());
    const u = this._slab.u32, f = this._slab.f32;
    u[0] = (mesh.baseVertex ?? 0) >>> 0;
    u[1] = ptCount >>> 0;
    u[2] = shape >>> 0;
    u[3] = ((atten ? 1 : 0) | (direct ? 2 : 0)) >>> 0;
    f[4] = size;
    f[5] = Number(opts?.alphaCutoff ?? look?.alphaCutoff ?? raw?.alphaCutoff ?? 0) || 0;
    f[6] = opacity;
    f[7] = 0;
    this._slab.writeSlot(slotIndex);

    pass.setPipeline(pipe);
    if (stencil && depthFormat === 'depth24plus-stencil8' && typeof pass.setStencilReference === 'function') {
      pass.setStencilReference((stencil.reference ?? 0) & 0xff);
    }
    pass.setBindGroup(1, this._bindGroup(world), [slotIndex * SLOT_BYTES]);
    pass.draw(ptCount * 6, item.n, 0, item.first);
    return 1;
  }

  destroy() {
    this._slab.destroy();
    this._pipes.clear();
    this._bgs.clear();
  }
}

/** First-class camera-facing instanced billboard SpriteDrawer (spherical & cylindrical, anchor center, Z-roll rotation, pickAt). */
export class SpriteDrawer {
  constructor(device, mainSceneLayout, a = null, b = null) {
    this.device = device;
    this.mainSceneLayout = mainSceneLayout;
    const isOpts = typeof a === 'object' && a !== null;
    this.defaultFormat = isOpts ? (a.format ?? 'rgba16float') : typeof a === 'string' ? a : typeof b === 'string' ? b : 'rgba16float';
    this.defaultMsaa = isOpts ? (a.msaa ?? 1) : typeof a === 'number' ? a : typeof b === 'number' ? b : 1;
    this.pickLayout = isOpts ? (a.pickLayout ?? null) : null;
    this._mod = device.createShaderModule({ label: 'sprite-shader', code: SPRITE_WGSL });
    this._pickMod = null;
    this._bgl = device.createBindGroupLayout({
      label: 'sprite-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });
    this._pl = device.createPipelineLayout({ bindGroupLayouts: [mainSceneLayout, this._bgl] });
    this._pickPl = null;
    this._slab = new DynamicParamSlab(device, 'sprite-params', 64, 12);
    this._pipes = new Map();
    this._bgs = new Map();
  }

  get slots() { return this._slab.slots; }

  setPickLayout(pickLayout) {
    if (pickLayout && pickLayout !== this.pickLayout) {
      this.pickLayout = pickLayout;
      this._pickPl = null;
    }
  }

  beginFrame(minSlots = 0) {
    this._slab.flushRetired();
    if (minSlots > this._slab.slots) this._slab.ensureSlot(minSlots - 1, () => this._bgs.clear());
  }

  _pipeline(format, msaa, depthFormat, depthTest, depthWrite, blendKey, blend, pick, pickLayout, stencil, gbuf = false) {
    const gb = !pick && Boolean(gbuf);
    const stKey = stencil && depthFormat === 'depth24plus-stencil8' ? JSON.stringify(stencil) : '';
    const key = `${format}:${msaa}:${depthFormat}:${depthTest ? 1 : 0}:${depthWrite ? 1 : 0}:${pick ? 'pk' : blendKey}:${stKey}:${gb ? 1 : 0}`;
    let p = this._pipes.get(key);
    if (p) return p;
    if (pick) {
      const plLayout = pickLayout ?? this.pickLayout;
      if (!plLayout) return null;
      this._pickMod ??= this.device.createShaderModule({ label: 'sprite-pick-shader', code: SPRITE_PICK_WGSL });
      const pl = plLayout === this.pickLayout
        ? (this._pickPl ??= this.device.createPipelineLayout({ bindGroupLayouts: [plLayout, this._bgl] }))
        : this.device.createPipelineLayout({ bindGroupLayouts: [plLayout, this._bgl] });
      p = this.device.createRenderPipeline({
        label: `sprite-pick-${key}`,
        layout: pl,
        vertex: { module: this._pickMod, entryPoint: 'vs_sprite' },
        fragment: { module: this._pickMod, entryPoint: 'fs_sprite_pick', targets: [{ format: 'r32uint' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: buildDepthStencil(depthFormat, depthTest, depthWrite, stencil),
        multisample: { count: 1 },
      });
    } else {
      const clearGb = Boolean(gb && depthWrite);
      const t0Blend = clearGb && blend
        ? { color: blend.color, alpha: { srcFactor: 'zero', dstFactor: 'zero', operation: 'add' } }
        : blend;
      const targets = gb
        ? [{ format, blend: t0Blend }, { format: 'rgba8unorm', writeMask: 0 }, clearGb ? { format: 'rgb10a2unorm' } : { format: 'rgb10a2unorm', writeMask: 0 }]
        : [{ format, blend }];
      p = this.device.createRenderPipeline({
        label: `sprite-${key}`,
        layout: this._pl,
        vertex: { module: this._mod, entryPoint: 'vs_sprite' },
        fragment: { module: this._mod, entryPoint: clearGb ? 'fs_sprite_gbuf' : 'fs_sprite', targets },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: buildDepthStencil(depthFormat, depthTest, depthWrite, stencil),
        multisample: { count: msaa },
      });
    }
    this._pipes.set(key, p);
    return p;
  }

  _bindGroup(world) {
    const inst = world.instances.buffer, pb = this._slab.buf;
    const key = `${this._slab.bufId(inst)}:${this._slab.bufId(pb)}`;
    let bg = this._bgs.get(key);
    if (!bg) {
      if (this._bgs.size > 8) this._bgs.clear();
      bg = this.device.createBindGroup({
        label: 'sprite-bg',
        layout: this._bgl,
        entries: [
          { binding: 0, resource: { buffer: inst } },
          { binding: 1, resource: { buffer: pb, offset: 0, size: SLOT_BYTES } },
        ],
      });
      this._bgs.set(key, bg);
    }
    return bg;
  }

  drawItem(pass, item, slotIndex, world, direct = false, format = 'rgba16float', msaa = 1, opts = null) {
    if (!item.n) return 0;
    const look = item.r?.material?.look, raw = item.r?.material?.source;
    const bb = opts?.billboard ?? look?.billboard ?? raw?.billboard ?? true;
    const cylindrical = bb === 'cylindrical' || Boolean(opts?.cylindrical);
    const atten = (opts?.sizeAttenuation ?? look?.sizeAttenuation ?? raw?.sizeAttenuation) !== false;
    const center = opts?.center ?? opts?.spriteCenter ?? look?.spriteCenter ?? raw?.spriteCenter ?? [0.5, 0.5];
    const rot = Number(opts?.rotation ?? opts?.spriteRotation ?? look?.spriteRotation ?? raw?.spriteRotation ?? 0) || 0;
    const depthTest = opts?.depthTest ?? ((look?.depthTest ?? raw?.depthTest) !== false);
    const blending = opts?.blending ?? look?.blending ?? raw?.blending ?? 'normal';
    const customBlend = opts?.blend ?? look?.blend ?? raw?.blend ?? null;
    const { blend, key: blendKey } = resolveBlendState(blending, customBlend);
    const opacityRaw = opts?.opacity ?? raw?.opacity;
    const opacity = opacityRaw != null && Number.isFinite(opacityRaw) ? opacityRaw : -1;
    const pick = Boolean(opts?.pick);
    const explicitDw = opts?.depthWrite ?? look?.depthWrite ?? raw?.depthWrite;
    const depthWrite = pick ? depthTest : (explicitDw != null ? Boolean(explicitDw) : false);
    const depthFormat = opts?.depthFormat ?? 'depth32float';
    const stencil = opts?.stencil ?? look?.stencil ?? raw?.stencil ?? null;
    const pipe = this._pipeline(format, pick ? 1 : msaa, depthFormat, depthTest, depthWrite, blendKey, blend, pick, opts?.pickLayout ?? null, stencil, Boolean(opts?.gbuf));
    if (!pipe) return 0;

    this._slab.ensureSlot(slotIndex, () => this._bgs.clear());
    const su = this._slab.u32, sf = this._slab.f32;
    su[0] = ((atten ? 1 : 0) | (direct ? 2 : 0) | (cylindrical ? 4 : 0)) >>> 0;
    su[1] = su[2] = su[3] = 0;
    sf[4] = Number(center?.[0] ?? 0.5);
    sf[5] = Number(center?.[1] ?? 0.5);
    sf[6] = Math.cos(rot);
    sf[7] = Math.sin(rot);
    sf[8] = Number(opts?.alphaCutoff ?? look?.alphaCutoff ?? raw?.alphaCutoff ?? 0) || 0;
    sf[9] = opacity;
    sf[10] = sf[11] = 0;
    this._slab.writeSlot(slotIndex);

    pass.setPipeline(pipe);
    if (stencil && depthFormat === 'depth24plus-stencil8' && typeof pass.setStencilReference === 'function') {
      pass.setStencilReference((stencil.reference ?? 0) & 0xff);
    }
    pass.setBindGroup(1, this._bindGroup(world), [slotIndex * SLOT_BYTES]);
    pass.draw(6, item.n, 0, item.first);
    return 1;
  }

  destroy() {
    this._slab.destroy();
    this._pipes.clear();
    this._bgs.clear();
  }
}
