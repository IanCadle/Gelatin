// @gelatin/engine/viewer/software: draws a scene on the processor, for Node, tests, agents and browsers without a GPU.
// It uses the surface, sky, water and glass formulas of the other backends. What it leaves out is listed in BACKEND_SUPPORT.
import { AOV_MODES, aovName, clamp, linearToSrgb, mat4, normalizeEnvironment, srgbToLinear, stablePickId, vec3 } from '../core/index.mjs';
import { asScene } from '../gpu/live-scene.mjs';
let swPrimMod = null, swIoMod = null;
const loadSwPrims = () => swPrimMod ? Promise.resolve(swPrimMod) : import('../gpu/point-cloud.mjs').then((m) => (swPrimMod = m));
const loadSwIo = () => swIoMod ? Promise.resolve(swIoMod) : import('./viewer-io.mjs').then((m) => (swIoMod = m));
import { OCEAN_WAVES } from '../gpu/ocean.mjs';
import { pictureSize } from '../gpu/texture-source.mjs';
import { OrbitCameraController } from './camera.mjs';
import { FallbackRenderer, indicesOf, isFilled, isMirrored, isSolid, isTwoSided, normalMatrix, openTexture, readObjectGroups, readScatter, TONE_MODES, warnScene } from './fallback.mjs';
import { createLight, toneMap } from './software-light.mjs';
import { sampleCpuFieldTex, loadCpuFieldTex, wrappedCoord as wrapped } from '../field/cpu-tex.mjs';

// What a vertex carries: clip (4), world pos (3), normal (3), uv (2), image uv (2), curvature, cavity, thickness, colour (4), tangent (4), uv1 (2), localPos (3), vertexIrradiance (4), surfaceMasks (3).
const STRIDE = 37, IMAGE_U = 12, CURVATURE = 14, CAVITY = 15, THICKNESS = 16, COLOR = 17, TAN = 21, UV1 = 25, LPOS = 27, VIRR = 30, SMASK = 34;
const LINEAR = /* @__PURE__ */ Float32Array.from({ length: 256 }, (_, i) => srgbToLinear(i / 255));
const WHITE = [1, 1, 1, 1], WATER_AOV = [0.03, 0.24, 0.34];
// Reusable module-level scratch buffers for zero-GC vertex placement, near-plane clipping, and rasterization.
let SCRATCH_VERTS = /* @__PURE__ */ new Float64Array(0);
const TRI_DEPTH = /* @__PURE__ */ new Float64Array(3);
const TRI_CORNERS = /* @__PURE__ */ new Int32Array(3);
const TRI_KEPT = /* @__PURE__ */ new Int32Array(4);
const TRI_PARTS = /* @__PURE__ */ new Int32Array(6);
const TRI_T = [0, 0, 0], TRI_B = [0, 0, 0];

// --- images (bounded LRU cache) ---

export const MAX_SOFTWARE_IMAGES = 64;
const IMAGES = /* @__PURE__ */ new Map();
/** Drop all cached decoded images from the software renderer LRU cache. */
export function clearSoftwareImageCache() { IMAGES.clear(); }
function putImage(key, image) {
  IMAGES.delete(key);
  IMAGES.set(key, image);
  while (IMAGES.size > MAX_SOFTWARE_IMAGES) IMAGES.delete(IMAGES.keys().next().value);
}

/** The pixels of an item's texture slot, or null when it has none or they are still loading. `loading` collects what to wait for. */
function imageOf(scene, item, loading, errors, slot = 'baseColorTexture') {
  const source = openTexture('software', scene, item, errors, slot);
  if (!source) return null;
  const { width, height, srgb } = source;
  if (source.rgba) return { rgba: source.rgba, width, height, srgb };
  let image = IMAGES.get(source.key);
  if (image) {
    putImage(source.key, image);
  } else {
    image = { srgb };
    putImage(source.key, image);
    const read = (bitmap) => {
      const [w, h] = pictureSize(bitmap), canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h) : document.createElement('canvas');
      Object.assign(canvas, { width: w, height: h });
      const context = canvas.getContext('2d', { willReadFrequently: true });
      context.drawImage(bitmap, 0, 0);
      Object.assign(image, { rgba: context.getImageData(0, 0, canvas.width, canvas.height).data, width: canvas.width, height: canvas.height });
    };
    const failed = (error) => { image.error = error?.message ?? String(error); source.fail(image.error); };
    if (source.bitmap) try { read(source.bitmap); } catch (error) { failed(error); }
    else if (typeof createImageBitmap === 'undefined') failed('only a browser can decode it; pass { rgba, width, height }');
    else image.loading = source.load().then(read).catch(failed);
  }
  if (image.error) source.fail(image.error);
  if (image.loading && !image.rgba && !image.error) loading?.push(image.loading);
  return image.rgba ? image : null;
}

// ponytail: nearest pixel, so a small textured object sparkles; average over the footprint if that is ever noticed
function sample(image, m, u, v, out) {
  const at = (wrapped(v, image.height, m.wrapT) * image.width + wrapped(u, image.width, m.wrapS)) * 4, d = image.rgba;
  for (let i = 0; i < 3; i++) out[i] = image.srgb ? LINEAR[d[at + i]] : d[at + i] / 255;
  out[3] = d[at + 3] / 255;
}

// --- vertices ---

const BB_SCRATCH = /* @__PURE__ */ new Float64Array(16);
function blendPixel(p, o, c, k, bl) {
  for (let i = 0; i < 3; i++) {
    const d = p[o + i], s = c[i];
    p[o + i] = bl === 'additive' ? d + s * k : bl === 'multiply' ? d * (1 - k + s * k) : bl === 'subtractive' ? Math.max(0, d - s * k) : bl === 'premultiplied' ? s + d * (1 - k) : d + (s - d) * k;
  }
}

const SKIN_B = /* @__PURE__ */ new Float64Array(16);
const skinMat = (sc, e) => {
  const r = e.skin, l = sc?.skins, k = e.skinIndex ?? r;
  const s = r && typeof r === 'object' ? r : l?.length ? (typeof k === 'string' ? l.find((x) => x && (x.id === k || x.name === k)) : l[k ?? 0]) : null;
  const jm = s && (ArrayBuffer.isView(s) ? s : s.jointMatrices);
  return jm?.length >= 16 ? jm : null;
};

/** Everything that moves one copy of a mesh to the screen. `copy` is an instance of a scatter layer, or null. */
function placeVertices(item, copy, env, cam, time, height = 240, scene = null) {
  const { entry } = item, { mesh } = entry, { positions: pos, normals: nrm, uvs, uvs1, attributes: attr, colors, tangents, surfaceMasks } = mesh, look = item.material;
  const smSt = surfaceMasks?.length >= Math.floor(pos.length / 3) * 4 ? 4 : 3;
  const smScale = (surfaceMasks instanceof Uint8Array || surfaceMasks instanceof Uint8ClampedArray) ? 1 / 255 : 1;
  const m = copy?.matrix ?? (look.billboard && swPrimMod ? swPrimMod.buildBillboardMatrix(item, cam, null, height, BB_SCRATCH) : item.matrix);
  const count = Math.floor(pos.length / 3), need = (count + 4) * STRIDE; // four more for a triangle cut by the near plane
  if (SCRATCH_VERTS.length < need) SCRATCH_VERTS = new Float64Array(need);
  const out = SCRATCH_VERTS;
  const n = normalMatrix(m), mirM = isMirrored(m) ? -1 : 1, vp = cam.viewProjGL, channels = colors ? Math.round(colors.length / count) : 0, imageUvs = look.baseColorTexture?.texCoord === 1 ? uvs1 : uvs;
  const hasTan = Boolean(tangents && tangents.length >= count * 4);
  const colScale = (colors instanceof Uint8Array || colors instanceof Uint8ClampedArray) ? 1 / 255 : 1;
  const c = Math.cos(look.uvRotation), s = Math.sin(look.uvRotation), [wx, wz] = env.windDir, sea = item.layer === 'water';
  const beat = time * Math.max(look.windFreq, 0.4) * (0.65 + 0.055 * env.windSpeed), gust = clamp(env.windSpeed * 0.11, 0.15, 2.5);
  const seed = copy ? copy.seed : (item.pickId & 1023) / 1024, windy = copy ? Math.max(look.wind, 0.14 * copy.bend) : look.wind;
  const tintLin = copy?.tint ? copy.tint.map(srgbToLinear) : null;
  const mw = copy ? null : (entry.morphWeights ?? mesh.morphWeights), mo = mw?.length && mesh.morphOffsets?.length > count && mesh.morphPosDeltas ? mesh.morphOffsets : null;
  const mt = !mo && mw?.length && mesh.morphTargets?.length ? mesh.morphTargets : null, mtN = mt ? Math.min(mw.length, mt.length) : 0;
  const jm = !copy && !entry.cpuSkinned && !mesh.cpuSkinned && (mesh.skinOffsets || mesh.joints) ? skinMat(scene, entry) : null;
  const so = jm && mesh.skinOffsets?.length > count && mesh.skinJointIds ? mesh.skinOffsets : null;
  const jArr = so ? mesh.skinJointIds : jm && mesh.joints, wArr = so ? mesh.skinJointWeights : jm && mesh.weights;
  const mp = mo && mesh.morphPosDeltas, mn = mo && mesh.morphNormDeltas, mti = mo && mesh.morphTargetIds;
  for (let i = 0, o = 0; i < count; i++, o += STRIDE) {
    const i3 = i * 3;
    let px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2], ax = nrm ? nrm[i3] : 0, ay = nrm ? nrm[i3 + 1] : 1, az = nrm ? nrm[i3 + 2] : 0;
    let ttx = hasTan ? tangents[i * 4] : 0, tty = hasTan ? tangents[i * 4 + 1] : 0, ttz = hasTan ? tangents[i * 4 + 2] : 0, ttw = hasTan ? tangents[i * 4 + 3] : 0;
    if (mo) {
      for (let k = mo[i], e = mo[i + 1]; k < e; k++) {
        const w = mw[mti[k]] || 0, d = k * 3;
        if (!w) continue;
        px += mp[d] * w; py += mp[d + 1] * w; pz += mp[d + 2] * w;
        if (mn) { ax += mn[d] * w; ay += mn[d + 1] * w; az += mn[d + 2] * w; }
      }
    } else for (let t = 0; t < mtN; t++) {
      const w = mw[t], tp = w && mt[t]?.positions, tn = w && mt[t]?.normals;
      if (tp) { px += tp[i3] * w; py += tp[i3 + 1] * w; pz += tp[i3 + 2] * w; }
      if (tn) { ax += tn[i3] * w; ay += tn[i3 + 1] * w; az += tn[i3 + 2] * w; }
    }
    if (jArr) {
      SKIN_B.fill(0);
      let sw = 0;
      for (let k = so ? so[i] : i * 4, e = so ? so[i + 1] : k + 4, k0 = k; k < e; k++) {
        const w = wArr ? wArr[k] : +(k === k0), j = jArr[k] * 16;
        if (!w || j + 15 >= jm.length) continue;
        sw += w;
        for (let q = 0; q < 16; q++) SKIN_B[q] += jm[j + q] * w;
      }
      if (sw > 1e-6) {
        const inv = 1 / sw;
        for (let q = 0; q < 16; q++) SKIN_B[q] *= inv;
        const b = SKIN_B, sn = normalMatrix(b);
        [px, py, pz] = [b[0] * px + b[4] * py + b[8] * pz + b[12], b[1] * px + b[5] * py + b[9] * pz + b[13], b[2] * px + b[6] * py + b[10] * pz + b[14]];
        [ax, ay, az] = [sn[0] * ax + sn[3] * ay + sn[6] * az, sn[1] * ax + sn[4] * ay + sn[7] * az, sn[2] * ax + sn[5] * ay + sn[8] * az];
        if (hasTan) {
          [ttx, tty, ttz] = [b[0] * ttx + b[4] * tty + b[8] * ttz, b[1] * ttx + b[5] * tty + b[9] * ttz, b[2] * ttx + b[6] * tty + b[10] * ttz];
          if (isMirrored(b)) ttw = -ttw;
        }
      }
    }
    out[o + LPOS] = px; out[o + LPOS + 1] = py; out[o + LPOS + 2] = pz;
    let x = m[0] * px + m[4] * py + m[8] * pz + m[12], y = m[1] * px + m[5] * py + m[9] * pz + m[13], z = m[2] * px + m[6] * py + m[10] * pz + m[14];
    let nx = n[0] * ax + n[3] * ay + n[6] * az, ny = n[1] * ax + n[4] * ay + n[7] * az, nz = n[2] * ax + n[5] * ay + n[8] * az;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    if (hasTan && (ttx * ttx + tty * tty + ttz * ttz) > 1e-8) {
      let wx0 = m[0] * ttx + m[4] * tty + m[8] * ttz, wy0 = m[1] * ttx + m[5] * tty + m[9] * ttz, wz0 = m[2] * ttx + m[6] * tty + m[10] * ttz;
      const dn = wx0 * nx + wy0 * ny + wz0 * nz;
      wx0 -= nx * dn; wy0 -= ny * dn; wz0 -= nz * dn;
      const tl = Math.hypot(wx0, wy0, wz0);
      if (tl > 1e-6) { out[o + TAN] = wx0 / tl; out[o + TAN + 1] = wy0 / tl; out[o + TAN + 2] = wz0 / tl; out[o + TAN + 3] = (ttw < 0 ? -1 : 1) * mirM; }
      else { out[o + TAN] = out[o + TAN + 1] = out[o + TAN + 2] = out[o + TAN + 3] = 0; }
    } else { out[o + TAN] = out[o + TAN + 1] = out[o + TAN + 2] = out[o + TAN + 3] = 0; }
    out[o + UV1] = uvs1 ? uvs1[i * 2] : 0; out[o + UV1 + 1] = uvs1 ? uvs1[i * 2 + 1] : 0;
    const hasVI = Boolean(look.vertexIrradiance && !look.wind && !look.scatterCollapse && attr && attr[i * 4 + 3] < -0.5);
    let curvature = attr && !hasVI ? attr[i * 4] : 0;
    const bends = (attr && !hasVI ? attr[i * 4 + 2] : 0), weight = (copy ? Math.max(bends, copy.bend * clamp(py * 0.25, 0, 1)) : bends) * windy;
    if (sea) {
      const ws = clamp(env.windSpeed / 8, 0.15, 2.2), high = ws ** 0.85 * (1 - clampStep(140, 420, Math.hypot(x - cam.eye[0], z - cam.eye[2])) * 0.72), x0 = x, z0 = z;
      let hx = 0, hz = 0;
      curvature = 0;
      for (const [dx, dz, size, wavelength, steep, speed] of OCEAN_WAVES) {
        const k = 2 * Math.PI / wavelength, a = size * high, f = k * (dx * x0 + dz * z0) - Math.sqrt(9.81 * k) * speed * (0.7 + 0.3 * ws) * time, sin = Math.sin(f), cos = Math.cos(f);
        x += steep * a * dx * cos; y += a * sin; z += steep * a * dz * cos; hx += k * a * dx * cos; hz += k * a * dz * cos;
        curvature += Math.max(sin, 0) * steep;
      }
      const l = Math.hypot(hx, 1, hz);
      nx = -hx / l; ny = 1 / l; nz = -hz / l;
    } else if (weight > 1e-5) {
      const phase = (x * wx + z * wz) * 0.22 + seed * 2 * Math.PI, g = Math.sin(beat * 1.15 + phase) * 0.65 + Math.sin(beat * 2.45 + phase * 1.9 + y * 0.5) * 0.35;
      const across = Math.sin(beat * 5.7 + x * 2.3 + z * 1.7 + seed * 13) * 0.18, push = weight * gust;
      x += (wx * (g + 0.22) - wz * across) * push; y -= Math.abs(g) * weight * 0.12 * gust; z += (wz * (g + 0.22) + wx * across) * push;
    }
    for (let k = 0; k < 4; k++) out[o + k] = vp[k] * x + vp[4 + k] * y + vp[8 + k] * z + vp[12 + k];
    out[o + 4] = x; out[o + 5] = y; out[o + 6] = z; out[o + 7] = nx; out[o + 8] = ny; out[o + 9] = nz;
    if (uvs) { out[o + 10] = uvs[i * 2]; out[o + 11] = uvs[i * 2 + 1]; } else { out[o + 10] = 0; out[o + 11] = 0; }
    if (imageUvs) {
      const u = imageUvs[i * 2] * look.uvScale[0], v = imageUvs[i * 2 + 1] * look.uvScale[1];
      out[o + IMAGE_U] = u * c + v * s + look.uvOffset[0];
      out[o + IMAGE_U + 1] = v * c - u * s + look.uvOffset[1];
    } else { out[o + IMAGE_U] = 0; out[o + IMAGE_U + 1] = 0; }
    out[o + CURVATURE] = curvature; out[o + CAVITY] = attr && !hasVI ? attr[i * 4 + 1] : 1; out[o + THICKNESS] = attr && !hasVI ? attr[i * 4 + 3] : 1;
    if (hasVI) { out[o + VIRR] = attr[i * 4]; out[o + VIRR + 1] = attr[i * 4 + 1]; out[o + VIRR + 2] = attr[i * 4 + 2]; out[o + VIRR + 3] = attr[i * 4 + 3]; }
    else { out[o + VIRR] = 0; out[o + VIRR + 1] = 0; out[o + VIRR + 2] = 0; out[o + VIRR + 3] = 0; }
    if (!copy && surfaceMasks && (i + 1) * smSt <= surfaceMasks.length) {
      const k = i * smSt;
      out[o + SMASK] = surfaceMasks[k] * smScale; out[o + SMASK + 1] = surfaceMasks[k + 1] * smScale; out[o + SMASK + 2] = surfaceMasks[k + 2] * smScale;
    } else { out[o + SMASK] = 1; out[o + SMASK + 1] = 1; out[o + SMASK + 2] = 0; }
    for (let k = 0; k < 4; k++) { const base = k < channels && !copy ? colors[i * channels + k] * colScale : 1; out[o + COLOR + k] = k < 3 && tintLin ? base * tintLin[k] : base; }
  }
  return { data: out, count };
}
const clampStep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

/** Clip triangle (c0, c1, c2) against the near plane into TRI_PARTS without allocating. Returns index count (0, 3, or 6). */
function cutNear(data, count, c0, c1, c2) {
  const d0 = data[c0 * STRIDE + 2] + data[c0 * STRIDE + 3];
  const d1 = data[c1 * STRIDE + 2] + data[c1 * STRIDE + 3];
  const d2 = data[c2 * STRIDE + 2] + data[c2 * STRIDE + 3];
  if (d0 >= 0 && d1 >= 0 && d2 >= 0) { TRI_PARTS[0] = c0; TRI_PARTS[1] = c1; TRI_PARTS[2] = c2; return 3; }
  TRI_CORNERS[0] = c0; TRI_CORNERS[1] = c1; TRI_CORNERS[2] = c2;
  TRI_DEPTH[0] = d0; TRI_DEPTH[1] = d1; TRI_DEPTH[2] = d2;
  let kept = 0, extra = count;
  for (let i = 0; i < 3; i++) {
    const j = i === 2 ? 0 : i + 1, a = TRI_CORNERS[i], b = TRI_CORNERS[j], da = TRI_DEPTH[i], db = TRI_DEPTH[j];
    if (da >= 0) TRI_KEPT[kept++] = a;
    if ((da >= 0) === (db >= 0)) continue;
    const t = da / (da - db), ao = a * STRIDE, bo = b * STRIDE, eo = extra * STRIDE;
    for (let k = 0; k < STRIDE; k++) data[eo + k] = data[ao + k] + (data[bo + k] - data[ao + k]) * t;
    TRI_KEPT[kept++] = extra++;
  }
  if (kept === 3) { TRI_PARTS[0] = TRI_KEPT[0]; TRI_PARTS[1] = TRI_KEPT[1]; TRI_PARTS[2] = TRI_KEPT[2]; return 3; }
  if (kept === 4) {
    TRI_PARTS[0] = TRI_KEPT[0]; TRI_PARTS[1] = TRI_KEPT[1]; TRI_PARTS[2] = TRI_KEPT[2];
    TRI_PARTS[3] = TRI_KEPT[0]; TRI_PARTS[4] = TRI_KEPT[2]; TRI_PARTS[5] = TRI_KEPT[3];
    return 6;
  }
  return 0;
}

// --- drawing ---

/** A camera state as the renderers use it, from a controller, a { eye, target } description, or nothing (then the scene is framed). */
function cameraState(scene, camera, aspect) {
  if (camera?.viewProjGL && camera.view && camera.eye) return camera;
  if (camera?.getCameraState) return camera.getCameraState(aspect);
  const controller = new OrbitCameraController({ ...camera, aspect });
  if (!camera) controller.frameBounds(scene, 1.3, { aspect });
  return controller.getCameraState(aspect);
}

function idColor(pickId, out) {
  const s = Math.imul((Math.imul(pickId, 2654435761) + 17) >>> 0, 747796405) + 2891336453 >>> 0;
  const w = Math.imul(((s >>> ((s >>> 28) + 4)) ^ s) >>> 0, 277803737) >>> 0, h = ((w >>> 22) ^ w) >>> 0;
  for (let i = 0; i < 3; i++) out[i] = 0.18 + 0.82 * ((h >>> (8 * i)) & 255) / 255;
}

/** The picture to show in place of the finished one; `c` is in 0..1, ready for the screen. */
function ingredient(mode, albedo, nx, ny, nz, rough, curvature, ao, distance, pickId, c) {
  if (mode === AOV_MODES.albedo) for (let i = 0; i < 3; i++) c[i] = linearToSrgb(clamp(albedo[i], 0, 1));
  else if (mode === AOV_MODES.normal) { c[0] = nx * 0.5 + 0.5; c[1] = ny * 0.5 + 0.5; c[2] = nz * 0.5 + 0.5; }
  else if (mode === AOV_MODES.curvature) { const k = clamp(curvature * 2.2, 0, 1); c[0] = 0.18 + 0.82 * k; c[1] = 0.2 + 0.42 * k; c[2] = 0.24 - 0.1 * k; }
  else if (mode === AOV_MODES.pickId) idColor(pickId, c);
  else if (mode === AOV_MODES.motion) { c[0] = 0.5; c[1] = 0.5; c[2] = 0; }
  else c.fill(mode === AOV_MODES.roughness ? rough : mode === AOV_MODES.cavity ? ao : clamp(1 - Math.log2(1 + 0.18 * distance) * 0.14, 0, 1));
}

/** Everything in a scene that can be seen, ready to draw. */
function readItems(scene) {
  const seen = (entry) => entry?.mesh?.positions?.length && entry.visible !== false;
  return [
    ...(scene.objects ?? []).flatMap((entry, i) => (seen(entry) ? readObjectGroups(scene, entry, i) : [])),
    ...(scene.scatterLayers ?? []).flatMap((entry, i) => (seen(entry) && entry.records?.byteLength ? readScatter(scene, entry, i) : [])),
  ];
}

/**
 * Draw a scene. The same scene, camera and time always give the same picture, on every computer.
 * Returns { width, height, rgba, depth, pickIds, normals, idMap, camera, stats }; `depth` is metres in front of the camera.
 */
export function renderSoftware(input, camera = null, opts = {}) {
  const started = performance.now(), scene = asScene(input), aov = aovName(opts.aov ?? 'beauty') ?? 'beauty', mode = AOV_MODES[aov], time = opts.time ?? 0;
  const width = Math.max(1, Math.floor(opts.width ?? 320)), height = Math.max(1, Math.floor(opts.height ?? 240)), pixels = width * height;
  const cam = cameraState(scene, camera, width / height), own = normalizeEnvironment(scene.environment), env = opts.environment ? normalizeEnvironment(opts.environment, own) : own;
  if (mode === 0) warnScene('software', scene);

  const picture = new Float32Array(pixels * 3), depth = new Float32Array(pixels).fill(cam.far), pickIds = Object.assign(new Uint32Array(pixels), { width, height }), normals = new Float32Array(pixels * 3), unlitMask = new Uint8Array(pixels), idMap = new Map();
  const tmMode = TONE_MODES[opts.toneMapping] ?? 0;
  const stats = { width, height, aov, trianglesSubmitted: 0, trianglesCulled: 0, trianglesRasterized: 0, pixelsShaded: 0, renderTimeMs: 0 };
  const light = createLight(env, cam, time), v = cam.view, right = [v[0], v[4], v[8]], up = [v[1], v[5], v[9]], [ex, ey, ez] = cam.eye, c = [0, 0, 0];
  const isOrtho = cam.projGL?.[15] === 1;

  if (mode === 0) {
    if (isOrtho) {
      light.sky(-v[2], -v[6], -v[10], true, c);
      for (let o = 0; o < picture.length; o += 3) { picture[o] = c[0]; picture[o + 1] = c[1]; picture[o + 2] = c[2]; }
    } else {
      // Unproject sky rays via camera-relative invViewProj so off-axis `principalOffset`, `roll`, and asymmetric sub-frustums match WebGPU & WebGL 2 pixel-identically!
      const vr = cam.projGL ? new Float64Array(v) : null;
      if (vr) vr.set([0, 0, 0, 1], 12);
      const m = mat4.invert(vr ? mat4.multiply(cam.projGL, vr, new Float64Array(16)) : cam.viewProjGL, new Float64Array(16));
      for (let y = 0, o = 0; y < height; y++) {
        const ny = 1 - 2 * (y + 0.5) / height, y0 = m[4] * ny + m[12], y1 = m[5] * ny + m[13], y2 = m[6] * ny + m[14], y3 = m[7] * ny + m[15];
        for (let x = 0; x < width; x++, o += 3) {
          const nx = 2 * (x + 0.5) / width - 1, iw = 1 / (m[3] * nx + y3 || 1);
          light.sky((m[0] * nx + y0) * iw - (vr ? 0 : ex), (m[1] * nx + y1) * iw - (vr ? 0 : ey), (m[2] * nx + y2) * iw - (vr ? 0 : ez), true, c);
          picture.set(c, o);
        }
      }
    }
  } else {
    const back = mode === AOV_MODES.depth || mode === AOV_MODES.diffuse || mode === AOV_MODES.specular ? [0, 0, 0] : mode === AOV_MODES.motion ? [0.5, 0.5, 0] : mode === AOV_MODES.pickId ? [0.03, 0.04, 0.06] : mode === AOV_MODES.albedo ? [0.151, 0.172, 0.205] : [0.02, 0.025, 0.035];
    for (let i = 0; i < picture.length; i++) picture[i] = back[i % 3];
  }

  const camMask = (opts.layerMask ?? camera?.layerMask ?? 1) >>> 0;
  const ro = (it) => it.entry.renderOrder || 0;
  const items = readItems(scene).filter((it) => ((it.entry.layerMask ?? 1) & camMask) !== 0).sort((a, b) => ro(a) - ro(b));
  for (const item of items) {
    if (!idMap.has(item.pickId)) idMap.set(item.pickId, { id: item.id, name: item.name, layer: item.layer, objectIndex: item.index });
    const relief = item.material.fieldGraph;
    item.pomRange = relief?.hasPom ? relief.heightRangeAt?.(item.material.uniforms) ?? relief.heightRange : null;
    item.image = imageOf(scene, item, opts.loading, opts.errors);
    item.ccNormImg = item.material.clearcoatNormalTexture ? imageOf(scene, item, opts.loading, opts.errors, 'clearcoatNormalTexture') : null;
  }

  const P = new Float64Array(STRIDE), texel = [1, 1, 1, 1], ccTexel = [0.5, 0.5, 1, 1], albedo = [0, 0, 0], glowing = [0, 0, 0], coatNorm = [0, 0, 0];
  let backdrop = null, nearest = depth, curX = 0, curY = 0;
  const behind = (dx, dy, out) => {
    const o = (clamp(Math.floor(curY + 0.5 - dy * height), 0, height - 1) * width + clamp(Math.floor(curX + 0.5 + dx * width), 0, width - 1)) * 3;
    out[0] = backdrop[o]; out[1] = backdrop[o + 1]; out[2] = backdrop[o + 2];
  };
  const fieldInput = {
    pos: [0, 0, 0], normal: [0, 0, 0], uv: [0, 0], uv1: [0, 0], tangent: [0, 0, 0, 0], localPos: [0, 0, 0], vertexScalar: 0,
    sceneAO: 1, contactProximity: 1, rainShelter: 0,
    dpPos: [0, 0, 0], dpUv: [0, 0], dpLocalPos: [0, 0, 0],
    time, curvature: 0, cavity: 1, thickness: 1, viewDir: [0, 0, 1], cameraPos: cam.eye, uniforms: null, sampleTexture: null, loadTexture: null,
  };
  const pomD = new Float64Array(16);
  const fieldExt = { coatRough: 0.05, coatIor: 1.5, coatNormal: null, thickness: null, specular: 1, sss: 0, sheenColor: null, sheenRough: 0.5, pomShadow: 1, vertexIrr: null };
  const plainExt = { coatNormal: null, vertexIrr: null };
  const vIrrScratch = [0, 0, 0, 0];
  const sm = opts.scatterSkyMap ?? scene.scatterSkyMap, smB = sm?.data?.length && sm.width > 0 && sm.height > 0 ? sm.bounds : null, smS = smB ? clamp(+(sm.strength ?? 1), 0, 1) : 0;
  const sampleSky = smS > 1e-4 ? (x, z) => {
    const w = sm.width | 0, h = sm.height | 0, d = sm.data;
    const fx = clamp((x - smB[0]) / Math.max(smB[2] - smB[0], 1e-6), 0.5 / w, 1 - 0.5 / w) * w - 0.5;
    const fy = clamp((z - smB[1]) / Math.max(smB[3] - smB[1], 1e-6), 0.5 / h, 1 - 0.5 / h) * h - 0.5;
    const x0 = Math.max(0, fx | 0), y0 = Math.max(0, fy | 0), x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1), tx = fx - x0, ty = fy - y0;
    const r0 = d[y0 * w + x0] + (d[y0 * w + x1] - d[y0 * w + x0]) * tx, r1 = d[y1 * w + x0] + (d[y1 * w + x1] - d[y1 * w + x0]) * tx;
    return 1 + ((r0 + (r1 - r0) * ty) / 255 - 1) * smS;
  } : null;
  const sampleCcNorm = (item, m, g0, tV, bV, out) => {
    const slot = m.clearcoatNormalTexture;
    const rawU = slot?.texCoord === 1 ? P[UV1] : P[10], rawV = slot?.texCoord === 1 ? P[UV1 + 1] : P[11];
    let su, sv;
    if (slot && (slot.uvOffset != null || slot.uvScale != null || slot.uvRotation != null)) {
      const off = slot.uvOffset ?? [0, 0], sc = typeof slot.uvScale === 'number' ? [slot.uvScale, slot.uvScale] : (slot.uvScale ?? [1, 1]), r = slot.uvRotation ?? 0;
      const u0 = rawU * (sc[0] ?? 1), v0 = rawV * (sc[1] ?? 1), cr = Math.cos(r), sr = Math.sin(r);
      su = u0 * cr + v0 * sr + (off[0] || 0); sv = v0 * cr - u0 * sr + (off[1] || 0);
    } else {
      const u0 = rawU * m.uvScale[0], v0 = rawV * m.uvScale[1], cr = Math.cos(m.uvRotation), sr = Math.sin(m.uvRotation);
      su = u0 * cr + v0 * sr + m.uvOffset[0]; sv = v0 * cr - u0 * sr + m.uvOffset[1];
    }
    sample(item.ccNormImg, m, su, sv, ccTexel);
    const sc = slot?.scale ?? m.normalStrength, tx = (ccTexel[0] * 2 - 1) * sc, ty = (ccTexel[1] * 2 - 1) * sc, tz = Math.max(ccTexel[2] * 2 - 1, 0.05);
    const wx = tV[0] * tx + bV[0] * ty + g0[0] * tz, wy = tV[1] * tx + bV[1] * ty + g0[1] * tz, wz = tV[2] * tx + bV[2] * ty + g0[2] * tz;
    const wl = Math.hypot(wx, wy, wz) || 1;
    out[0] = wx / wl; out[1] = wy / wl; out[2] = wz / wl;
  };

  /** The colour of one pixel goes into `c`. Returns how much it covers what is behind, or 0 for nothing at all. */
  const shade = (item, copy, kind, isBack, x, y, distance, hasT = false) => {
    const m = item.material, t = item.image ? (sample(item.image, m, P[IMAGE_U], P[IMAGE_U + 1], texel), texel) : WHITE;
    let alpha = clamp(t[3] * m.opacity * P[COLOR + 3], 0, 1);
    if (m.alphaCutoff > 0.001 && alpha < m.alphaCutoff) return 0;
    const px = P[4], py = P[5], pz = P[6], l = Math.hypot(P[7], P[8], P[9]) || 1, flip = isBack && m.doubleSided ? -l : l;
    let nx = P[7] / flip, ny = P[8] / flip, nz = P[9] / flip;
    const pixel = y * width + x, curvature = P[CURVATURE], cavity = clamp(P[CAVITY], 0.05, 1), closer = distance < nearest[pixel];
    if (closer) {
      nearest[pixel] = distance;
      pickIds[pixel] = item.pickId;
      normals[pixel * 3] = nx; normals[pixel * 3 + 1] = ny; normals[pixel * 3 + 2] = nz;
      unlitMask[pixel] = m.unlit ? 1 : 0;
    }
    stats.pixelsShaded++;
    albedo[0] = m.color[0] * t[0] * P[COLOR]; albedo[1] = m.color[1] * t[1] * P[COLOR + 1]; albedo[2] = m.color[2] * t[2] * P[COLOR + 2];
    if (kind === 'water') {
      if (mode === 0 || mode === AOV_MODES.specular) light.water(px, py, pz, nx, ny, nz, m, curvature, c);
      else if (mode === AOV_MODES.diffuse) c.fill(0);
      else ingredient(mode, WATER_AOV, nx, ny, nz, 0.06, 0, 1, distance, item.pickId, c);
      return 1;
    }
    if (kind === 'glass') {
      if (mode === 0 || mode === AOV_MODES.specular) { curX = x; curY = y; light.glass(px, py, pz, nx, ny, nz, m, albedo, P[THICKNESS], curvature, isBack, right, up, behind, c); }
      else if (mode === AOV_MODES.diffuse) c.fill(0);
      else ingredient(mode, albedo, nx, ny, nz, m.roughness, curvature, P[CAVITY], distance, item.pickId, c);
      return 1;
    }
    let rough = clamp(m.roughness, 0.03, 0.98), metal = m.metallic, coat = m.clearcoat, ao, ext = null;
    const gx = nx, gy = ny, gz = nz;
    let hasVT = false, vt = null, vb = null;
    if (m.fieldGraph?.cpu || item.ccNormImg) {
      const wtx = P[TAN], wty = P[TAN + 1], wtz = P[TAN + 2], wtw = P[TAN + 3];
      if (wtx * wtx + wty * wty + wtz * wtz > 0.25) {
        const dn = wtx * gx + wty * gy + wtz * gz, tx = wtx - gx * dn, ty = wty - gy * dn, tz = wtz - gz * dn, tl = Math.hypot(tx, ty, tz);
        if (tl > 1e-6) {
          const fs = isBack && m.doubleSided ? -1 : 1, hs = wtw < 0 ? -1 : 1;
          vt = [(tx / tl) * fs, (ty / tl) * fs, (tz / tl) * fs];
          vb = vec3.scale(vec3.cross([gx, gy, gz], vt), hs);
          hasVT = true;
        }
      }
    }
    const getTbn = (nRef) => {
      const tV = hasVT ? vt : vec3.normalize(hasT ? vec3.sub(TRI_T, vec3.scale(nRef, vec3.dot(TRI_T, nRef))) : vec3.cross(Math.abs(nRef[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0], nRef));
      const bV = hasVT ? vb : (hasT ? vec3.normalize(vec3.sub(TRI_B, vec3.scale(nRef, vec3.dot(TRI_B, nRef)))) : vec3.cross(nRef, tV));
      return [tV, bV];
    };
    if (m.fieldGraph?.cpu) {
      const fg = m.fieldGraph, dx = ex - px, dy = ey - py, dz = ez - pz, far = Math.hypot(dx, dy, dz) || 1;
      const isWorldN = m.normalSpace === 'world' || fg.normalSpace === 'world';
      fieldInput.pos[0] = px; fieldInput.pos[1] = py; fieldInput.pos[2] = pz;
      fieldInput.normal[0] = gx; fieldInput.normal[1] = gy; fieldInput.normal[2] = gz;
      fieldInput.uv[0] = P[10]; fieldInput.uv[1] = P[11];
      fieldInput.uv1[0] = P[UV1]; fieldInput.uv1[1] = P[UV1 + 1];
      fieldInput.localPos[0] = P[LPOS]; fieldInput.localPos[1] = P[LPOS + 1]; fieldInput.localPos[2] = P[LPOS + 2];
      fieldInput.curvature = curvature; fieldInput.cavity = P[CAVITY]; fieldInput.thickness = P[THICKNESS];
      fieldInput.sceneAO = P[SMASK]; fieldInput.contactProximity = P[SMASK + 1]; fieldInput.rainShelter = P[SMASK + 2];
      fieldInput.viewDir[0] = dx / far; fieldInput.viewDir[1] = dy / far; fieldInput.viewDir[2] = dz / far;
      fieldInput.uniforms = m.uniforms;
      fieldInput.sampleTexture = fg.textures ? (nm, u, v, lOrW, lod) => sampleCpuFieldTex(fg.textures, nm, u, v, lOrW, lod) : null;
      fieldInput.loadTexture = fg.textures ? (nm, x0, y0, zOrL, lv) => loadCpuFieldTex(fg.textures, nm, x0, y0, zOrL, lv) : null;
      if (hasVT) { fieldInput.tangent[0] = vt[0]; fieldInput.tangent[1] = vt[1]; fieldInput.tangent[2] = vt[2]; fieldInput.tangent[3] = P[TAN + 3] < 0 ? -1 : 1; }
      else { fieldInput.tangent[0] = fieldInput.tangent[1] = fieldInput.tangent[2] = fieldInput.tangent[3] = 0; }
      fieldExt.pomShadow = 1;
      let hitPx = px, hitPy = py, hitPz = pz, hitU = P[10], hitV = P[11], hitLx = P[LPOS], hitLy = P[LPOS + 1], hitLz = P[LPOS + 2];
      let pR1x = 0, pR1y = 0, pR1z = 0, pR2x = 0, pR2y = 0, pR2z = 0, pInv = 0;
      if (item.pomRange && m.normalStrength > 0) {
        const dx0 = pomD[0], dx1 = pomD[1], dx2 = pomD[2], dy0 = pomD[3], dy1 = pomD[4], dy2 = pomD[5];
        const ux0 = pomD[6], ux1 = pomD[7], uy0 = pomD[8], uy1 = pomD[9];
        const lx0 = pomD[10], lx1 = pomD[11], lx2 = pomD[12], ly0 = pomD[13], ly1 = pomD[14], ly2 = pomD[15];
        pR1x = dy1 * gz - dy2 * gy; pR1y = dy2 * gx - dy0 * gz; pR1z = dy0 * gy - dy1 * gx;
        pR2x = gy * dx2 - gz * dx1; pR2y = gz * dx0 - gx * dx2; pR2z = gx * dx1 - gy * dx0;
        const pDt = dx0 * pR1x + dx1 * pR1y + dx2 * pR1z;
        pInv = Math.abs(pDt) > 1e-24 ? 1 / pDt : 0;
        const vx = fieldInput.viewDir[0], vy = fieldInput.viewDir[1], vz = fieldInput.viewDir[2];
        const noV = gx * vx + gy * vy + gz * vz;
        const [hMin, hMax] = item.pomRange, hSpan = Math.max(hMax - hMin, 0);
        const pf0 = clamp((noV - 0.05) / 0.2, 0, 1), pomFade = pf0 * pf0 * (3 - 2 * pf0);
        const hUnitScale = (m.heightUnits ?? fg.heightUnits) === 'metres' ? 1 : 0.35;
        const pDepth = hSpan * Math.max(m.normalStrength * hUnitScale, 0) * pomFade;
        if (pDepth > 1e-5 && hSpan > 1e-6) {
          const invNoV = 1 / Math.max(noV, 0.25), invSpan = 1 / hSpan;
          const fPx = -(vx - gx * noV) * invNoV * pDepth, fPy = -(vy - gy * noV) * invNoV * pDepth, fPz = -(vz - gz * noV) * invNoV * pDepth;
          const fSx = (fPx * pR1x + fPy * pR1y + fPz * pR1z) * pInv, fSy = (fPx * pR2x + fPy * pR2y + fPz * pR2z) * pInv;
          const fUx = ux0 * fSx + uy0 * fSy, fUy = ux1 * fSx + uy1 * fSy;
          const fLx = lx0 * fSx + ly0 * fSy, fLy = lx1 * fSx + ly1 * fSy, fLz = lx2 * fSx + ly2 * fSy;
          const hFn = fg.heightCpu;
          const evalHn = (x0, y0, z0, u0, v0, lx, ly, lz) => {
            fieldInput.pos[0] = x0; fieldInput.pos[1] = y0; fieldInput.pos[2] = z0;
            fieldInput.uv[0] = u0; fieldInput.uv[1] = v0;
            fieldInput.localPos[0] = lx; fieldInput.localPos[1] = ly; fieldInput.localPos[2] = lz;
            const hv = hFn ? hFn(fieldInput) : (fg.cpu(fieldInput).height ?? 0);
            return clamp((hv - hMin) * invSpan, 0, 1);
          };
          const h0 = evalHn(px, py, pz, P[10], P[11], P[LPOS], P[LPOS + 1], P[LPOS + 2]);
          let pT = 0;
          if (h0 < 1) {
            const pN = Math.round(24 - 16 * clamp(noV, 0, 1)), pDtS = 1 / pN;
            let pLo = 0, pHi = 1, pHLo = h0, pHHi = h0, pFound = false;
            for (let ps = 1; ps <= pN; ps++) {
              const pt = ps * pDtS;
              const ph = evalHn(px + fPx * pt, py + fPy * pt, pz + fPz * pt, P[10] + fUx * pt, P[11] + fUy * pt, P[LPOS] + fLx * pt, P[LPOS + 1] + fLy * pt, P[LPOS + 2] + fLz * pt);
              if (ph >= 1 - pt) { pHi = pt; pHHi = ph; pFound = true; break; }
              pLo = pt; pHLo = ph;
            }
            if (pFound) {
              for (let pr = 0; pr < 4; pr++) {
                const pm = 0.5 * (pLo + pHi);
                const phm = evalHn(px + fPx * pm, py + fPy * pm, pz + fPz * pm, P[10] + fUx * pm, P[11] + fUy * pm, P[LPOS] + fLx * pm, P[LPOS + 1] + fLy * pm, P[LPOS + 2] + fLz * pm);
                if (phm >= 1 - pm) { pHi = pm; pHHi = phm; } else { pLo = pm; pHLo = phm; }
              }
              const dLo = (1 - pLo) - pHLo, dHi = pHHi - (1 - pHi);
              pT = pLo + (pHi - pLo) * clamp(dLo / Math.max(dLo + dHi, 1e-6), 0, 1);
            } else { pT = 1; }
          }
          hitPx = px + fPx * pT; hitPy = py + fPy * pT; hitPz = pz + fPz * pT;
          hitU = P[10] + fUx * pT; hitV = P[11] + fUy * pT;
          hitLx = P[LPOS] + fLx * pT; hitLy = P[LPOS + 1] + fLy * pT; hitLz = P[LPOS + 2] + fLz * pT;
          const pHitH = 1 - pT;
          const [sx, sy, sz] = light.sunDir;
          const pNoL = gx * sx + gy * sy + gz * sz;
          if (light.sunIntensity > 1e-4 && pNoL > 0.01 && pHitH < 0.999) {
            const sScale = ((1 - pHitH) * pDepth) / Math.max(pNoL, 0.15);
            const sPx = (sx - gx * pNoL) * sScale, sPy = (sy - gy * pNoL) * sScale, sPz = (sz - gz * pNoL) * sScale;
            const sSx = (sPx * pR1x + sPy * pR1y + sPz * pR1z) * pInv, sSy = (sPx * pR2x + sPy * pR2y + sPz * pR2z) * pInv;
            const sUx = ux0 * sSx + uy0 * sSy, sUy = ux1 * sSx + uy1 * sSy;
            const sLx = lx0 * sSx + ly0 * sSy, sLy = lx1 * sSx + ly1 * sSy, sLz = lx2 * sSx + ly2 * sSy;
            let pOcc = 0;
            for (let pk = 1; pk <= 8; pk++) {
              const pu = (pk - 0.5) * 0.125, pRayH = pHitH + pu * (1 - pHitH);
              const pShH = evalHn(hitPx + sPx * pu, hitPy + sPy * pu, hitPz + sPz * pu, hitU + sUx * pu, hitV + sUy * pu, hitLx + sLx * pu, hitLy + sLy * pu, hitLz + sLz * pu);
              const dOcc = (pShH - pRayH - 0.015) * (1 - pu * 0.5) * 4.5;
              if (dOcc > pOcc) pOcc = dOcc;
            }
            fieldExt.pomShadow = clamp(1 - pOcc, 0, 1);
          }
          fieldInput.pos[0] = hitPx; fieldInput.pos[1] = hitPy; fieldInput.pos[2] = hitPz;
          fieldInput.uv[0] = hitU; fieldInput.uv[1] = hitV;
          fieldInput.localPos[0] = hitLx; fieldInput.localPos[1] = hitLy; fieldInput.localPos[2] = hitLz;
        }
      }
      const f = fg.cpu(fieldInput), fn = f.normal, n0 = fieldInput.normal;
      const fl2 = fn ? fn[0] * fn[0] + fn[1] * fn[1] + fn[2] * fn[2] : 0;
      const hasNorm = isWorldN ? Boolean(fg.hasNormal || fn != null) : (fl2 > 1e-6 && (fn[0] || fn[1]));
      const hasHeight = m.normalStrength > 0 && ((fg.ast?.height && fg.ast.height.op !== 'const') || (!fg.ast && typeof f.height === 'number' && /\bheight\b/.test(fg.glsl ?? '')));
      let nChanged = false, cachedTbn = null;
      const tbnG = () => (cachedTbn ??= getTbn(n0));
      if (hasNorm) {
        if (isWorldN) {
          if (fl2 > 1e-8) { const inv = 1 / Math.sqrt(fl2); nx = fn[0] * inv; ny = fn[1] * inv; nz = fn[2] * inv; }
          else { nx = gx; ny = gy; nz = gz; }
          nChanged = true;
        } else {
          const [tV, bV] = tbnG(), fl = Math.sqrt(fl2), s = m.normalStrength / fl, fz = Math.max(fn[2] / fl, 0.05);
          [nx, ny, nz] = vec3.normalize([0, 1, 2].map((k) => tV[k] * fn[0] * s + bV[k] * fn[1] * s + n0[k] * fz));
          nChanged = true;
        }
      }
      if (hasHeight) {
        const [tV, bV] = tbnG();
        const eps = 1e-3, tLen = hasT ? vec3.len(TRI_T) : 0, bLen = hasT ? vec3.len(TRI_B) : 0;
        const hEval = fg.heightCpu ?? ((inp) => fg.cpu(inp).height ?? f.height);
        fieldInput.pos[0] = hitPx + tV[0] * eps; fieldInput.pos[1] = hitPy + tV[1] * eps; fieldInput.pos[2] = hitPz + tV[2] * eps;
        if (fg.hasPom && pInv !== 0) {
          const etx = (tV[0] * eps * pR1x + tV[1] * eps * pR1y + tV[2] * eps * pR1z) * pInv, ety = (tV[0] * eps * pR2x + tV[1] * eps * pR2y + tV[2] * eps * pR2z) * pInv;
          fieldInput.uv[0] = hitU + pomD[6] * etx + pomD[8] * ety; fieldInput.uv[1] = hitV + pomD[7] * etx + pomD[9] * ety;
          fieldInput.localPos[0] = hitLx + pomD[10] * etx + pomD[13] * ety; fieldInput.localPos[1] = hitLy + pomD[11] * etx + pomD[14] * ety; fieldInput.localPos[2] = hitLz + pomD[12] * etx + pomD[15] * ety;
        } else if (tLen > 1e-6) fieldInput.uv[0] = hitU + eps / tLen;
        const hT = hEval(fieldInput);
        fieldInput.pos[0] = hitPx + bV[0] * eps; fieldInput.pos[1] = hitPy + bV[1] * eps; fieldInput.pos[2] = hitPz + bV[2] * eps;
        if (fg.hasPom && pInv !== 0) {
          const ebx = (bV[0] * eps * pR1x + bV[1] * eps * pR1y + bV[2] * eps * pR1z) * pInv, eby = (bV[0] * eps * pR2x + bV[1] * eps * pR2y + bV[2] * eps * pR2z) * pInv;
          fieldInput.uv[0] = hitU + pomD[6] * ebx + pomD[8] * eby; fieldInput.uv[1] = hitV + pomD[7] * ebx + pomD[9] * eby;
          fieldInput.localPos[0] = hitLx + pomD[10] * ebx + pomD[13] * eby; fieldInput.localPos[1] = hitLy + pomD[11] * ebx + pomD[14] * eby; fieldInput.localPos[2] = hitLz + pomD[12] * ebx + pomD[15] * eby;
        } else { fieldInput.uv[0] = hitU; if (bLen > 1e-6) fieldInput.uv[1] = hitV - eps / bLen; }
        const hB = hEval(fieldInput);
        fieldInput.pos[0] = hitPx; fieldInput.pos[1] = hitPy; fieldInput.pos[2] = hitPz; fieldInput.uv[0] = hitU; fieldInput.uv[1] = hitV;
        fieldInput.localPos[0] = hitLx; fieldInput.localPos[1] = hitLy; fieldInput.localPos[2] = hitLz;
        const kH = m.normalStrength * ((m.heightUnits ?? fg.heightUnits) === 'metres' ? 1 : 0.35), gT = (hT - f.height) / eps, gB = (hB - f.height) / eps;
        [nx, ny, nz] = vec3.normalize([nx - (gT * tV[0] + gB * bV[0]) * kH, ny - (gT * tV[1] + gB * bV[1]) * kH, nz - (gT * tV[2] + gB * bV[2]) * kH]);
        nChanged = true;
      }
      if (f.normalOffset && (f.normalOffset[0] || f.normalOffset[1] || f.normalOffset[2])) {
        [nx, ny, nz] = vec3.normalize([nx + f.normalOffset[0], ny + f.normalOffset[1], nz + f.normalOffset[2]]);
        nChanged = true;
      }
      if (nChanged && closer) { normals[pixel * 3] = nx; normals[pixel * 3 + 1] = ny; normals[pixel * 3 + 2] = nz; }
      const fc = f.color ?? m.color, fe = f.emissive;
      for (let i = 0; i < 3; i++) { albedo[i] = Math.max(fc[i], 0) * P[COLOR + i]; glowing[i] = fe ? Math.max(fe[i], 0) * m.emissiveIntensity : m.emissive[i]; }
      rough = clamp(f.roughness ?? m.roughness, 0.03, 0.98); metal = clamp(f.metallic ?? m.metallic, 0, 1); coat = clamp(f.clearcoat ?? m.clearcoat, 0, 1);
      ao = clamp((1 + (cavity - 1) * clamp(m.cavityDarken * 0.45, 0, 1)) * (f.ao != null ? clamp(f.ao, 0.05, 1) : 1), 0.08, 1);
      if (f.opacity != null) alpha = clamp(alpha * f.opacity, 0, 1);
      fieldExt.coatRough = f.clearcoatRoughness ?? m.clearcoatRoughness;
      fieldExt.coatIor = f.clearcoatIor != null ? clamp(f.clearcoatIor, 1, 3) : m.clearcoatIor;
      fieldExt.thickness = f.thickness != null ? clamp(f.thickness, 0, 1) : null;
      fieldExt.coatNormal = null;
      const fcn = f.clearcoatNormal;
      if (fg.hasClearcoatNormal || fcn != null) {
        const cfl2 = fcn ? fcn[0] * fcn[0] + fcn[1] * fcn[1] + fcn[2] * fcn[2] : 0;
        if (isWorldN) {
          if (cfl2 > 1e-8) { const inv = 1 / Math.sqrt(cfl2); coatNorm[0] = fcn[0] * inv; coatNorm[1] = fcn[1] * inv; coatNorm[2] = fcn[2] * inv; }
          else { coatNorm[0] = gx; coatNorm[1] = gy; coatNorm[2] = gz; }
          fieldExt.coatNormal = coatNorm;
        } else if (cfl2 > 1e-6) {
          const [tV, bV] = tbnG(), cfl = Math.sqrt(cfl2), s = m.normalStrength / cfl, fz = Math.max(fcn[2] / cfl, 0.05);
          const cn = vec3.normalize([0, 1, 2].map((k) => tV[k] * fcn[0] * s + bV[k] * fcn[1] * s + n0[k] * fz));
          coatNorm[0] = cn[0]; coatNorm[1] = cn[1]; coatNorm[2] = cn[2];
          fieldExt.coatNormal = coatNorm;
        }
      } else if (item.ccNormImg) {
        const [tV, bV] = tbnG();
        sampleCcNorm(item, m, n0, tV, bV, coatNorm);
        fieldExt.coatNormal = coatNorm;
      }
      fieldExt.specular = f.specular ?? 1;
      fieldExt.sss = f.sss != null ? clamp(f.sss, 0, 1) : m.sss;
      fieldExt.sheenColor = f.sheenColor ?? m.sheenColor;
      fieldExt.sheenRough = f.sheenRoughness ?? m.sheenRoughness;
      fieldExt.vertexIrr = null;
      ext = fieldExt;
    } else {
      const worn = clamp(curvature * 1.65, 0, 1) * m.edgeWear, dirt = 1 + (0.45 + 0.55 * cavity - 1) * clamp(m.cavityDarken * 0.55, 0, 0.85), seed = copy ? Math.max(copy.seed, 0.01) : 0;
      if (copy && !copy.tint) { albedo[0] *= 0.86 + 0.26 * seed; albedo[1] *= 0.92 + 0.14 * seed; albedo[2] *= 0.84 + 0.1 * seed; }
      const wMix = worn > 0.002 ? worn * 0.72 : 0;
      for (let i = 0; i < 3; i++) { albedo[i] = (albedo[i] + (m.edgeWearColor[i] - albedo[i]) * wMix) * dirt; glowing[i] = m.emissive[i]; }
      if (worn > 0.002) rough = clamp(rough + m.edgeWearRoughDelta * worn, 0.04, 0.98);
      ao = clamp(1 + (cavity - 1) * m.cavityDarken, 0.1, 1);
      plainExt.coatNormal = null;
      plainExt.vertexIrr = null;
      if (item.ccNormImg) {
        const g0 = [gx, gy, gz], [tV, bV] = getTbn(g0);
        sampleCcNorm(item, m, g0, tV, bV, coatNorm);
        plainExt.coatNormal = coatNorm;
        ext = plainExt;
      }
    }
    if (m.vertexIrradiance && P[VIRR + 3] < -0.5) {
      vIrrScratch[0] = P[VIRR]; vIrrScratch[1] = P[VIRR + 1]; vIrrScratch[2] = P[VIRR + 2]; vIrrScratch[3] = P[VIRR + 3];
      if (!ext) ext = plainExt;
      ext.vertexIrr = vIrrScratch;
    }
    const skyV = copy && sampleSky && item.entry.receiveSkyMap !== false ? sampleSky(px, pz) : 1;
    if (mode === 0 || mode === AOV_MODES.diffuse || mode === AOV_MODES.specular) light.surface(px, py, pz, nx, ny, nz, m, albedo, rough, metal, coat, ao, glowing, c, ext, mode, skyV);
    else ingredient(mode, albedo, nx, ny, nz, rough, curvature, ao, distance, item.pickId, c);
    return kind === 'blend' ? alpha : 1;
  };

  const draw = (item, copy, kind, sides, noDepth = false) => {
    const { mesh } = item.entry, topo = item.entry.topology ?? mesh.topology;
    if (topo === 'point-list') { swPrimMod?.drawSoftwarePoints(item, noDepth, { cam, isOrtho, nearZ, zSpan, width, height, mode, depth, nearest, pickIds, picture, stats, c, ingredient, blendPixel }); return; }
    const indices = indicesOf(mesh);
    if (!isFilled(topo)) return;
    const placed = placeVertices(item, copy, env, cam, time, height, scene), { data, count } = placed, mirrored = !item.material.billboard && isMirrored(copy?.matrix ?? item.matrix);
    const start = item.sliceStart || 0, total = Math.floor(Math.min(item.sliceCount ?? (mesh.indexCount ?? indices.length) - start, indices.length - start) / 3);
    stats.trianglesSubmitted += total;
    for (let t = 0, b3 = start; t < total; t++, b3 += 3) {
      const c0 = indices[b3], c1 = indices[b3 + 1], c2 = indices[b3 + 2];
      if (c0 >= count || c1 >= count || c2 >= count) { stats.trianglesCulled++; continue; }
      const i0 = c0 * STRIDE, i1 = c1 * STRIDE, i2 = c2 * STRIDE;
      const w0 = data[i0 + 3], w1 = data[i1 + 3], w2 = data[i2 + 3];
      const x0c = data[i0], x1c = data[i1], x2c = data[i2];
      const y0c = data[i0 + 1], y1c = data[i1 + 1], y2c = data[i2 + 1];
      const z0c = data[i0 + 2], z1c = data[i1 + 2], z2c = data[i2 + 2];
      if ((x0c > w0 && x1c > w1 && x2c > w2) || (-x0c > w0 && -x1c > w1 && -x2c > w2)
        || (y0c > w0 && y1c > w1 && y2c > w2) || (-y0c > w0 && -y1c > w1 && -y2c > w2)
        || (z0c > w0 && z1c > w1 && z2c > w2) || (-z0c > w0 && -z1c > w1 && -z2c > w2)) { stats.trianglesCulled++; continue; }
      const nParts = cutNear(data, count, c0, c1, c2);
      for (let p = 0; p < nParts; p += 3) fill(item, copy, kind, sides, data, TRI_PARTS[p] * STRIDE, TRI_PARTS[p + 1] * STRIDE, TRI_PARTS[p + 2] * STRIDE, mirrored, noDepth);
    }
  };

  const nearZ = cam.near, zSpan = cam.far - cam.near;
  const fill = (item, copy, kind, sides, data, a, b, d, mirrored, noDepth = false) => {
    const wa = 1 / Math.max(data[a + 3], 1e-6), xa = (data[a] * wa * 0.5 + 0.5) * width, ya = (0.5 - data[a + 1] * wa * 0.5) * height;
    let wb = 1 / Math.max(data[b + 3], 1e-6), xb = (data[b] * wb * 0.5 + 0.5) * width, yb = (0.5 - data[b + 1] * wb * 0.5) * height;
    let wd = 1 / Math.max(data[d + 3], 1e-6), xd = (data[d] * wd * 0.5 + 0.5) * width, yd = (0.5 - data[d + 1] * wd * 0.5) * height;
    // Twice the signed area. The screen's y points down, so a front face, counter-clockwise in the world, comes out negative.
    let area = (xb - xa) * (yd - ya) - (yb - ya) * (xd - xa);
    const isBack = (area > 0) !== mirrored;
    if (!(Math.abs(area) >= 1e-5) || sides === (isBack ? 'front' : 'back')) { stats.trianglesCulled++; return; }
    if (area > 0) {
      let tmp = b; b = d; d = tmp;
      tmp = wb; wb = wd; wd = tmp;
      tmp = xb; xb = xd; xd = tmp;
      tmp = yb; yb = yd; yd = tmp;
      area = -area;
    }
    const x0 = Math.max(0, Math.floor(Math.min(xa, xb, xd))), x1 = Math.min(width - 1, Math.ceil(Math.max(xa, xb, xd)) - 1);
    const y0 = Math.max(0, Math.floor(Math.min(ya, yb, yd))), y1 = Math.min(height - 1, Math.ceil(Math.max(ya, yb, yd)) - 1);
    if (x0 > x1 || y0 > y1) { stats.trianglesCulled++; return; }
    stats.trianglesRasterized++;
    // Incremental Pineda edge stepping across the bounding box.
    const dx12 = xd - xb, dy12 = yd - yb, dx20 = xa - xd, dy20 = ya - yd, dx01 = xb - xa, dy01 = yb - ya;
    const invArea = 1 / area, waA = wa * invArea, wbA = wb * invArea, wdA = wd * invArea;
    const sx0 = x0 + 0.5, sy0 = y0 + 0.5;
    let r0 = dx12 * (sy0 - yb) - dy12 * (sx0 - xb);
    let r1 = dx20 * (sy0 - yd) - dy20 * (sx0 - xd);
    let r2 = dx01 * (sy0 - ya) - dy01 * (sx0 - xa);
    const za = data[a + 2], zb = data[b + 2], zd = data[d + 2];
    const wantBl = Boolean(item.material.fieldGraph?.bandLimit && item.material.fieldGraph?.cpu);
    const wantPom = Boolean(item.material.fieldGraph?.hasPom && item.material.fieldGraph?.cpu);
    const wA = isOrtho ? invArea : waA, wB = isOrtho ? invArea : wbA, wD = isOrtho ? invArea : wdA;
    const dqax = -dy12 * wA, dqbx = -dy20 * wB, dqdx = -dy01 * wD, dSx = isOrtho ? 0 : (dqax + dqbx + dqdx);
    const dqay = dx12 * wA, dqby = dx20 * wB, dqdy = dx01 * wD, dSy = isOrtho ? 0 : (dqay + dqby + dqdy);
    let hasT = false;
    if (item.material.fieldGraph?.cpu || item.ccNormImg) {
      const du1 = data[b + 10] - data[a + 10], dv1 = data[b + 11] - data[a + 11], du2 = data[d + 10] - data[a + 10], dv2 = data[d + 11] - data[a + 11], det = du1 * dv2 - dv1 * du2;
      if (Math.abs(det) > 1e-12) {
        for (let k = 0; k < 3; k++) {
          const e1 = data[b + 4 + k] - data[a + 4 + k], e2 = data[d + 4 + k] - data[a + 4 + k];
          TRI_T[k] = (e1 * dv2 - e2 * dv1) / det; TRI_B[k] = (e1 * du2 - e2 * du1) / det;
        }
        hasT = true;
      }
    }
    for (let y = y0; y <= y1; y++, r0 += dx12, r1 += dx20, r2 += dx01) {
      let e0 = r0, e1 = r1, e2 = r2;
      const rowPix = y * width;
      for (let x = x0; x <= x1; x++, e0 -= dy12, e1 -= dy20, e2 -= dy01) {
        if (e0 > 0 || e1 > 0 || e2 > 0) continue;
        let fa, fb, fd, distance;
        if (isOrtho) {
          fa = e0 * invArea; fb = e1 * invArea; fd = e2 * invArea;
          distance = nearZ + ((fa * za + fb * zb + fd * zd) * 0.5 + 0.5) * zSpan;
        } else {
          const qa = e0 * waA, qb = e1 * wbA, qd = e2 * wdA;
          distance = 1 / Math.max(qa + qb + qd, 1e-6);
          fa = qa * distance; fb = qb * distance; fd = qd * distance;
        }
        const pixel = rowPix + x;
        if (distance < nearZ || (!noDepth && distance >= depth[pixel])) continue;
        for (let k = 4; k < STRIDE; k++) P[k] = fa * data[a + k] + fb * data[b + k] + fd * data[d + k];
        if (wantBl || wantPom) {
          const sd = isOrtho ? 1 : distance;
          const fxA = (dqax - fa * dSx) * sd, fxB = (dqbx - fb * dSx) * sd, fxD = (dqdx - fd * dSx) * sd;
          const fyA = (dqay - fa * dSy) * sd, fyB = (dqby - fb * dSy) * sd, fyD = (dqdy - fd * dSy) * sd;
          for (let k = 0; k < 3; k++) {
            const dxk = fxA * data[a + 4 + k] + fxB * data[b + 4 + k] + fxD * data[d + 4 + k];
            const dyk = fyA * data[a + 4 + k] + fyB * data[b + 4 + k] + fyD * data[d + 4 + k];
            const lxk = fxA * data[a + LPOS + k] + fxB * data[b + LPOS + k] + fxD * data[d + LPOS + k];
            const lyk = fyA * data[a + LPOS + k] + fyB * data[b + LPOS + k] + fyD * data[d + LPOS + k];
            if (wantBl) { fieldInput.dpPos[k] = Math.hypot(dxk, dyk); fieldInput.dpLocalPos[k] = Math.hypot(lxk, lyk); }
            if (wantPom) { pomD[k] = dxk; pomD[3 + k] = dyk; pomD[10 + k] = lxk; pomD[13 + k] = lyk; }
          }
          for (let k = 0; k < 2; k++) {
            const uxk = fxA * data[a + 10 + k] + fxB * data[b + 10 + k] + fxD * data[d + 10 + k];
            const uyk = fyA * data[a + 10 + k] + fyB * data[b + 10 + k] + fyD * data[d + 10 + k];
            if (wantBl) fieldInput.dpUv[k] = Math.hypot(uxk, uyk);
            if (wantPom) { pomD[6 + k] = uxk; pomD[8 + k] = uyk; }
          }
        }
        const cover = shade(item, copy, kind, isBack, x, y, noDepth ? nearZ : distance, hasT);
        if (cover === 0) continue;
        blendPixel(picture, pixel * 3, c, cover, item.material.blending);
      }
    }
  };

  const drawItem = (item, kind, sides, noDepth = false) => {
    const reach = item.maxDistance > 0 ? item.entry.mesh.bounds?.radius ?? 1 : 0;
    for (const copy of item.instances ?? [null]) {
      if (copy && (reach || item.minDistance || item.rangeFromOrigin)) {
        const d = vec3.dist([copy.matrix[12], copy.matrix[13], copy.matrix[14]], cam.eye);
        if (d < (item.minDistance ?? 0) || (item.maxDistance > 0 && (item.rangeFromOrigin ? d >= item.maxDistance : d > item.maxDistance + Math.max(reach * Math.hypot(copy.matrix[0], copy.matrix[1], copy.matrix[2]), 0.25)))) continue;
      }
      draw(item, copy, kind, sides, noDepth);
    }
  };
  const bothSides = (item) => (opts.backfaceCull === false || isTwoSided(item) || Boolean(item.material.billboard) ? 'both' : 'front');
  const away = ({ matrix: m }) => (m ? vec3.dist([m[12], m[13], m[14]], cam.eye) : 0);
  const isOverlay = (it) => it.material.depthTest === false;
  const isPointOrBb = (it) => (it.entry.topology ?? it.entry.mesh.topology) === 'point-list' || Boolean(it.material.billboard);
  const customBl = (it) => it.material.blending !== 'normal';
  const sorted = (pred) => items.filter(pred).sort((a, b) => ro(a) - ro(b) || away(b) - away(a));
  for (const item of items) if (!isOverlay(item) && !isPointOrBb(item) && !customBl(item) && isSolid(item)) drawItem(item, 'solid', bothSides(item));
  for (const item of items) if (!isOverlay(item) && item.layer === 'water') drawItem(item, 'water', 'both');
  // From here on things hide nothing behind them, so what is nearest is noted apart from what hides.
  nearest = depth.slice();
  const glass = sorted((it) => !isOverlay(it) && it.layer === 'glass');
  if (glass.length) backdrop = picture.slice();
  for (const item of glass) {
    if (mode === 0) drawItem(item, 'glass', 'back');
    drawItem(item, 'glass', 'front');
  }
  for (const item of sorted((it) => !isOverlay(it) && (it.layer === 'wboit' || isPointOrBb(it) || customBl(it)))) drawItem(item, 'blend', bothSides(item));
  for (const item of sorted(isOverlay)) drawItem(item, 'blend', bothSides(item), true);

  const rgba = new Uint8ClampedArray(pixels * 4).fill(255);
  for (let i = 0; i < pixels; i++) {
    for (let k = 0; k < 3; k++) c[k] = picture[i * 3 + k];
    if (mode === 0 || mode === AOV_MODES.diffuse || mode === AOV_MODES.specular) toneMap(c, Math.max(env.exposure, 0.05), tmMode, unlitMask[i] === 1);
    for (let k = 0; k < 3; k++) rgba[i * 4 + k] = c[k] * 255;
  }
  if (opts.selectionIds?.size > 0 && mode === 0) swIoMod?.applySoftwareSelectionOutline(rgba, pickIds, idMap, width, height, opts.selectionIds, opts.selectionOpts);
  stats.renderTimeMs = performance.now() - started;
  return { width, height, rgba, depth: nearest, pickIds, normals, idMap, camera: cam, stats };
}

// --- what is in the picture ---

/**
 * How much of a picture each object covers, from the ids renderSoftware() returns. `idMap` names them: its idMap, a scene, a list of
 * objects, or { pickId: name }. Objects that cover nothing are listed too, as occluded.
 */
export function analyzeCoverage(pickIds, idMap = null, opts = {}) {
  const total = pickIds?.length ?? 0, width = opts.width ?? pickIds?.width ?? 0, height = opts.height ?? (width ? Math.floor(total / width) : 0);
  const names = new Map(), list = Array.isArray(idMap) ? idMap : idMap?.objects;
  if (list) list.forEach((o, i) => { if (o) { const id = String(o.id ?? o.name ?? `obj_${i}`); names.set((o.pickId >>> 0) || stablePickId(id), id); } });
  else for (const [key, v] of idMap instanceof Map ? idMap : Object.entries(idMap ?? {})) names.set(Number(key) >>> 0, typeof v === 'string' ? v : v?.id ?? v?.name ?? `id_${key}`);

  const found = new Map();
  let background = 0;
  for (let i = 0; i < total; i++) {
    const pid = pickIds[i];
    if (pid === 0) { background++; continue; }
    let f = found.get(pid);
    if (!f) found.set(pid, (f = { pixels: 0, minX: Infinity, minY: Infinity, maxX: -1, maxY: -1 }));
    f.pixels++;
    if (!width) continue;
    const x = i % width, y = (i - x) / width;
    if (x < f.minX) f.minX = x;
    if (x > f.maxX) f.maxX = x;
    if (y < f.minY) f.minY = y;
    if (y > f.maxY) f.maxY = y;
  }

  const percentOf = (n) => (total > 0 ? Number((n / total * 100).toFixed(4)) : 0);
  const objects = [...new Set([...names.keys(), ...found.keys()])].map((pickId) => {
    const { pixels = 0, minX, minY, maxX, maxY } = found.get(pickId) ?? {}, percent = percentOf(pixels), box = pixels > 0 && width ? { minX, minY, maxX, maxY } : null;
    const clippedEdges = box ? ['left', 'right', 'top', 'bottom'].filter((_, i) => [minX === 0, maxX === width - 1, minY === 0, maxY === height - 1][i]) : [];
    return {
      id: names.get(pickId) ?? `pick_${pickId}`, pickId, pixels, percent, coverage: total > 0 ? pixels / total : 0,
      visible: pixels > 0, occluded: pixels === 0, tiny: pixels > 0 && percent < (opts.tinyThresholdPercent ?? 0.5),
      clipped: clippedEdges.length > 0, clippedEdges, bbox: box, bounds: box && { ...box, width: maxX - minX + 1, height: maxY - minY + 1 },
    };
  }).sort((a, b) => b.pixels - a.pixels || a.id.localeCompare(b.id));
  return {
    totalPixels: total, coveredPixels: total - background, backgroundPixels: background,
    sceneCoveragePercent: percentOf(total - background), backgroundPercent: total > 0 ? percentOf(background) : 100,
    objects, byId: Object.fromEntries(objects.map((o) => [o.id, o])),
  };
}

// --- in a page ---

/** Draws with renderSoftware() into a 2D canvas, at most `softwareMaxDim` pixels wide and high and then enlarged. */
export class SoftwareRenderer extends FallbackRenderer {
  constructor(canvas = null, opts = {}) {
    super('software', canvas?.getContext ? opts : canvas ?? opts);
    this.canvas = canvas?.getContext ? canvas : null;
    /** The last picture, as renderSoftware() returned it. */
    this.frame = null;
    this._camMask = 1;
    this._sel = null;
    this._selOpts = null;
  }

  async init(canvas = null, opts = {}) {
    if (canvas?.getContext) this.canvas = canvas;
    Object.assign(this.opts, opts);
    this._context = this.canvas?.getContext('2d') ?? null;
    if (this.canvas && !this._context) throw new Error('This canvas cannot be drawn on with 2D commands.');
    this.resize(this.canvas?.width || 320, this.canvas?.height || 240);
    await Promise.all([loadSwPrims(), loadSwIo()]);
    this.initialized = true;
    return this;
  }

  resize(width, height, dpr = 1) {
    super.resize(width, height, dpr);
    const scale = Math.min(1, (this.opts.softwareMaxDim ?? 480) / Math.max(this.width, this.height));
    this.renderWidth = Math.max(1, Math.round(this.width * scale));
    this.renderHeight = Math.max(1, Math.round(this.height * scale));
  }

  updateMeshVertices(ref, patch, opts = null) {
    const ok = swPrimMod ? swPrimMod.streamVertices(this._world, ref, patch, opts) : false;
    if (ok && opts?.cpuSkinned !== undefined) {
      const r = typeof ref === 'string' || typeof ref === 'number' ? this._world.records.find(ref) : null;
      if (r?.obj) r.obj.cpuSkinned = Boolean(opts.cpuSkinned);
      else if (ref && typeof ref === 'object') ref.cpuSkinned = Boolean(opts.cpuSkinned);
    }
    return ok;
  }
  drawPoints(a, b = null, c = null) { return swPrimMod ? swPrimMod.runFallbackDrawPoints(this, this._world, a, b, c) : null; }
  addSprite(a, b = null) { return swPrimMod ? swPrimMod.runFallbackAddSprite(this, this._world, a, b) : null; }
  setCameraLayerMask(m) { return (this._camMask = m == null ? 1 : (m >>> 0)); }
  getCameraLayerMask() { return this._camMask; }
  setSelection(ids, opts = null) { this._sel = ids?.length ? new Set(ids) : null; this._selOpts = opts; return true; }
  updateTexture() { IMAGES.clear(); return true; }

  _changed(what, m, patch) {
    if (what !== 'dressed' || patch.baseColorTexture == null) return;
    // The same canvas may hold a new picture, so an image that is set again is read again.
    IMAGES.delete(openTexture('software', this.scene, { id: m.id, material: patch })?.key);
  }

  render(camera, time = 0, opts = null) {
    if (this.disposed) return false;
    const started = performance.now();
    this._lastCam = camera; this._lastTime = time;
    const loading = [];
    this.frame = renderSoftware(this.scene, camera, {
      width: this.renderWidth, height: this.renderHeight, aov: this.aovMode, environment: this.environment, time, errors: this._errors, loading,
      toneMapping: this._toneName,
      scatterSkyMap: this._skyM,
      layerMask: opts?.layerMask ?? camera?.layerMask ?? this._camMask, selectionIds: this._sel, selectionOpts: this._selOpts,
    });
    this._drawn(started, 1, this.frame.stats.trianglesRasterized);
    // A texture still decoding is drawn plain this frame, so ask for another once it has arrived.
    if (loading.length && !this._waiting) this._waiting = Promise.all(loading).then(() => { this._waiting = null; if (!this.disposed) this.opts.onNeedsFrame?.(); });
    if (!this._context) return true;
    const picture = new ImageData(this.frame.rgba, this.renderWidth, this.renderHeight);
    if (this.renderWidth === this.width && this.renderHeight === this.height) { this._context.putImageData(picture, 0, 0); return true; }
    const small = (this._small ??= document.createElement('canvas'));
    if (small.width !== this.renderWidth) small.width = this.renderWidth;
    if (small.height !== this.renderHeight) small.height = this.renderHeight;
    small.getContext('2d').putImageData(picture, 0, 0);
    this._context.drawImage(small, 0, 0, this.width, this.height);
    return true;
  }

  async whenTexturesReady() {
    const loading = [];
    for (const item of readItems(this.scene)) imageOf(this.scene, item, loading, this._errors);
    await Promise.all(loading);
  }

  /** What the last frame shows at a pixel. */
  async pickAt(x, y, camera = null, opts = null) {
    const [px, py] = this._pixel(x, y), blocked = this._blocked();
    if (blocked) return this._miss(px, py, blocked);
    const mask = opts?.layerMask != null ? (opts.layerMask >>> 0) : this._camMask;
    const f = mask !== this._camMask
      ? renderSoftware(this.scene, camera ?? this._lastCam, { width: this.renderWidth, height: this.renderHeight, aov: 'pickId', environment: this.environment, time: this._lastTime ?? 0, layerMask: mask })
      : this.frame;
    const id = f.pickIds[Math.min(f.height - 1, Math.floor((py + 0.5) / this.height * f.height)) * f.width + Math.min(f.width - 1, Math.floor((px + 0.5) / this.width * f.width))];
    return id ? this._hit(px, py, id, this._world.picked(id) ?? f.idMap.get(id)) : this._miss(px, py);
  }

  getTelemetry() { return { ...super.getTelemetry(), renderWidth: this.renderWidth, renderHeight: this.renderHeight }; }

  dispose() {
    this.disposed = true; this.initialized = false;
    this.frame = this._context = this._small = null;
  }
}
