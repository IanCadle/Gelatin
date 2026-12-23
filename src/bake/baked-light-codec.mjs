// @gelatin/engine/bake/baked-light-codec — Compact RGB9E5 + SkyVis16 codec, `.g4pack` Section 10
// (`baked_lighting`) serializer/deserializer, and zero-rebake sun-layer switcher.
// Pure, worker-safe, zero GPU/DOM/BVH imports so `loadSceneSnapshot` stays <= 24 KB brotli.

export const BAKED_LIGHTING_MAGIC = 'GBL1';
export const BAKED_LIGHTING_FORMAT_VERSION = 1;
export const BAKED_LIGHTING_FLAG_SUN_LAYERS = 1 << 0;
export const BAKED_LIGHTING_FLAG_VERTEX_MASKS = 1 << 1;
export const BAKED_LIGHTING_FLAG_MASKS_ONLY = 1 << 2;

const RGB9E5_N = 9;
const RGB9E5_B = 15;
const RGB9E5_EMAX = 31;
const RGB9E5_MAX_MANTISSA = (1 << RGB9E5_N) - 1;
const RGB9E5_MAX_VAL = (RGB9E5_MAX_MANTISSA / (1 << RGB9E5_N)) * (1 << (RGB9E5_EMAX - RGB9E5_B));

const TEXT_ENCODER = /* @__PURE__ */ new TextEncoder();
const TEXT_DECODER = /* @__PURE__ */ new TextDecoder('utf-8', { fatal: true });

/** Pack three non-negative linear HDR RGB floats into IEEE/WebGPU `rgb9e5ufloat` (`Uint32`). */
export function packRgb9e5(r, g, b) {
  const rc = Number.isFinite(r) && r > 0 ? (r > RGB9E5_MAX_VAL ? RGB9E5_MAX_VAL : r) : 0;
  const gc = Number.isFinite(g) && g > 0 ? (g > RGB9E5_MAX_VAL ? RGB9E5_MAX_VAL : g) : 0;
  const bc = Number.isFinite(b) && b > 0 ? (b > RGB9E5_MAX_VAL ? RGB9E5_MAX_VAL : b) : 0;
  const maxC = rc > gc ? (rc > bc ? rc : bc) : (gc > bc ? gc : bc);
  if (maxC < 1e-12) return 0;

  let expShared = Math.max(-RGB9E5_B - 1, Math.floor(Math.log2(maxC))) + 1 + RGB9E5_B;
  if (expShared < 0) expShared = 0;
  else if (expShared > RGB9E5_EMAX) expShared = RGB9E5_EMAX;

  let denom = Math.pow(2, expShared - RGB9E5_B - RGB9E5_N);
  const maxM = Math.floor(maxC / denom + 0.5);
  if (maxM === 512) {
    expShared = Math.min(RGB9E5_EMAX, expShared + 1);
    denom = Math.pow(2, expShared - RGB9E5_B - RGB9E5_N);
  }
  const rm = Math.min(511, Math.floor(rc / denom + 0.5));
  const gm = Math.min(511, Math.floor(gc / denom + 0.5));
  const bm = Math.min(511, Math.floor(bc / denom + 0.5));
  return (((expShared & 31) << 27) | ((bm & 511) << 18) | ((gm & 511) << 9) | (rm & 511)) >>> 0;
}

/** Unpack a `rgb9e5ufloat` (`Uint32`) into `out[offset..offset+2]`. */
export function unpackRgb9e5(packed, out = [0, 0, 0], offset = 0) {
  const u = packed >>> 0;
  if (u === 0) {
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = 0;
    return out;
  }
  const exp = (u >>> 27) & 31;
  const scale = Math.pow(2, exp - RGB9E5_B - RGB9E5_N);
  out[offset] = (u & 511) * scale;
  out[offset + 1] = ((u >>> 9) & 511) * scale;
  out[offset + 2] = ((u >>> 18) & 511) * scale;
  return out;
}

/** Quantize `skyVis` in `[0, 1]` to `Uint16`. */
export function packSkyVis16(v) {
  const c = Number.isFinite(v) ? (v < 0 ? 0 : v > 1 ? 1 : v) : 1;
  return Math.round(c * 65535) & 0xffff;
}

/** Decode `Uint16` `skyVis` back into `[0, 1]`. */
export function unpackSkyVis16(u) {
  return ((u >>> 0) & 0xffff) / 65535;
}

/** Normalize a 3D direction vector. */
export function normalizeDir3(dir, fallback = [0.4, 0.7, 0.5]) {
  const x = Number(dir?.[0]);
  const y = Number(dir?.[1]);
  const z = Number(dir?.[2]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return [...fallback];
  const len = Math.hypot(x, y, z);
  if (len <= 1e-8) return [...fallback];
  return [x / len, y / len, z / len];
}

/**
 * Compute per-layer sun blend weights from `{ sunIndex, sunWeights, sunDir, sunScale }`.
 * Smoothly blends between the two nearest baked sun directions when `sunDir` is given.
 */
export function computeSunLayerWeights(sunDirections, opts = {}) {
  const count = Array.isArray(sunDirections) ? sunDirections.length : 0;
  if (count === 0) return [];
  const scale = Number.isFinite(opts?.sunScale) ? Math.max(0, opts.sunScale) : 1;
  const weights = new Array(count).fill(0);

  if (Array.isArray(opts?.sunWeights) && opts.sunWeights.length > 0) {
    for (let i = 0; i < count; i++) {
      const w = Number(opts.sunWeights[i]);
      weights[i] = Number.isFinite(w) && w > 0 ? w * scale : 0;
    }
    return weights;
  }

  if (Number.isInteger(opts?.sunIndex)) {
    const idx = Math.max(0, Math.min(count - 1, opts.sunIndex));
    weights[idx] = scale;
    return weights;
  }

  if (Array.isArray(opts?.sunDir) && opts.sunDir.length >= 3) {
    const d = normalizeDir3(opts.sunDir);
    let bestI = 0, bestDot = -2;
    let secondI = -1, secondDot = -2;
    for (let i = 0; i < count; i++) {
      const sd = normalizeDir3(sunDirections[i]);
      const dp = d[0] * sd[0] + d[1] * sd[1] + d[2] * sd[2];
      if (dp > bestDot) {
        secondI = bestI; secondDot = bestDot;
        bestI = i; bestDot = dp;
      } else if (dp > secondDot) {
        secondI = i; secondDot = dp;
      }
    }
    if (secondI < 0 || bestDot >= 0.9995 || count === 1) {
      weights[bestI] = scale;
      return weights;
    }
    const a0 = Math.acos(Math.max(-1, Math.min(1, bestDot)));
    const a1 = Math.acos(Math.max(-1, Math.min(1, secondDot)));
    const denom = a0 + a1;
    if (denom <= 1e-6) {
      weights[bestI] = scale;
    } else {
      const w0 = a1 / denom;
      const w1 = a0 / denom;
      weights[bestI] = w0 * scale;
      weights[secondI] = w1 * scale;
    }
    return weights;
  }

  weights[0] = scale;
  return weights;
}

/** Shallow-clone a mesh object so its `attributes` and `surfaceMasks` buffers can be written independently per object. */
export function cloneMeshForBake(mesh) {
  if (!mesh || typeof mesh !== 'object') return mesh;
  const copy = { ...mesh };
  if (mesh.attributes) copy.attributes = new Float32Array(mesh.attributes);
  if (mesh.surfaceMasks) {
    copy.surfaceMasks = mesh.surfaceMasks instanceof Uint8Array
      ? new Uint8Array(mesh.surfaceMasks)
      : mesh.surfaceMasks instanceof Float32Array
        ? new Float32Array(mesh.surfaceMasks)
        : mesh.surfaceMasks.slice?.() ?? mesh.surfaceMasks;
  }
  return copy;
}

/** Normalize a mesh's `surfaceMasks` (Uint8Array or Float32Array, stride 3 or 4) into packed `Uint8Array(vc * 4)`. */
export function packSurfaceMasksU8(raw, vc) {
  if (!raw || !(vc > 0)) return null;
  const isU8 = raw instanceof Uint8Array || raw instanceof Uint8ClampedArray;
  const st = raw.length >= vc * 4 ? 4 : (raw.length >= vc * 3 ? 3 : 0);
  if (!st) return null;
  if (isU8 && st === 4 && raw.length === vc * 4) return raw;
  const out = new Uint8Array(vc * 4);
  for (let v = 0; v < vc; v++) {
    const o = v * 4, k = v * st;
    if (isU8) {
      out[o] = raw[k]; out[o + 1] = raw[k + 1]; out[o + 2] = raw[k + 2]; out[o + 3] = st === 4 ? raw[k + 3] : 255;
    } else {
      out[o] = Math.max(0, Math.min(255, Math.round(raw[k] * 255)));
      out[o + 1] = Math.max(0, Math.min(255, Math.round(raw[k + 1] * 255)));
      out[o + 2] = Math.max(0, Math.min(255, Math.round(raw[k + 2] * 255)));
      out[o + 3] = st === 4 ? Math.max(0, Math.min(255, Math.round(raw[k + 3] * 255))) : 255;
    }
  }
  return out;
}

function resolveObjectMaterial(scene, obj) {
  if (!obj) return null;
  if (obj.material && typeof obj.material === 'object' && !Array.isArray(obj.material)) return obj.material;
  const mats = Array.isArray(scene?.materials) ? scene.materials : [];
  if (typeof obj.materialIndex === 'number' && mats[obj.materialIndex]) return mats[obj.materialIndex];
  if (typeof obj.material === 'string') return mats.find((m) => m && (m.id === obj.material || m.name === obj.material)) ?? null;
  return null;
}

function ensureExclusiveBakedMaterial(scene, obj, bakedObjSet, cloneMap) {
  const mat = resolveObjectMaterial(scene, obj);
  if (!mat || typeof mat !== 'object') return;
  const objects = Array.isArray(scene?.objects) ? scene.objects : [];
  let sharedWithUnbaked = false;
  for (let i = 0; i < objects.length; i++) {
    const other = objects[i];
    if (!other || bakedObjSet.has(other)) continue;
    if (resolveObjectMaterial(scene, other) === mat) {
      sharedWithUnbaked = true;
      break;
    }
  }
  if (!sharedWithUnbaked) {
    mat.vertexIrradiance = true;
    return;
  }
  let cloned = cloneMap.get(mat);
  if (!cloned) {
    cloned = {
      ...mat,
      id: `${mat.id ?? mat.name ?? 'material'}_baked_${cloneMap.size}`,
      vertexIrradiance: true,
    };
    cloneMap.set(mat, cloned);
    if (Array.isArray(scene?.materials)) {
      scene.materials.push(cloned);
    }
  }
  obj.material = cloned;
  if (Array.isArray(scene?.materials)) {
    const idx = scene.materials.indexOf(cloned);
    if (idx >= 0) obj.materialIndex = idx;
  }
}

/**
 * Unpack `baked` RGB9E5 + SkyVis16 data (plus active sun-layer weights) into `mesh.attributes`
 * using Gelatin's `0.4g` `vertexIrradiance` convention (`attr.xyz = E_in`, `attr.w = -(1 + skyVis)`),
 * and enable `material.vertexIrradiance = true` on baked objects only.
 */
export function applyBakedLightingSync(scene, baked, opts = {}) {
  if (!scene || !baked || !Array.isArray(baked.entries)) {
    return { updatedObjects: [], weights: [] };
  }
  const objects = Array.isArray(scene.objects) ? scene.objects : [];
  const sunDirs = Array.isArray(baked.sunDirections) ? baked.sunDirections : [];

  let weights;
  if (
    opts?.sunWeights != null
    || opts?.sunIndex != null
    || opts?.sunDir != null
    || opts?.sunScale != null
  ) {
    weights = computeSunLayerWeights(sunDirs, opts);
  } else if (Array.isArray(baked.activeSunWeights) && baked.activeSunWeights.length === sunDirs.length) {
    weights = baked.activeSunWeights.slice();
  } else if (sunDirs.length > 0 && Array.isArray(scene?.environment?.sunDir)) {
    weights = computeSunLayerWeights(sunDirs, { sunDir: scene.environment.sunDir });
  } else {
    weights = computeSunLayerWeights(sunDirs, {});
  }
  baked.activeSunWeights = weights.slice();

  // Resolve entries -> scene objects first so material sharing checks see the full baked set.
  const matched = [];
  const bakedObjSet = new Set();
  const usedObjects = new Set();

  for (let ei = 0; ei < baked.entries.length; ei++) {
    const entry = baked.entries[ei];
    if (!entry || !(entry.vertexCount > 0)) continue;
    let obj = null;
    if (Number.isInteger(entry.objectIndex) && entry.objectIndex >= 0 && entry.objectIndex < objects.length) {
      const cand = objects[entry.objectIndex];
      const vc = Math.floor((cand?.mesh?.positions?.length ?? 0) / 3);
      if (cand && !usedObjects.has(cand) && vc === entry.vertexCount && (!entry.objectId || cand.id === entry.objectId)) {
        obj = cand;
      }
    }
    if (!obj && entry.objectId) {
      for (let oi = 0; oi < objects.length; oi++) {
        const cand = objects[oi];
        if (!cand || usedObjects.has(cand)) continue;
        const vc = Math.floor((cand?.mesh?.positions?.length ?? 0) / 3);
        if (cand.id === entry.objectId && vc === entry.vertexCount) {
          obj = cand;
          break;
        }
      }
    }
    if (!obj && Number.isInteger(entry.meshIndex) && entry.meshIndex >= 0) {
      for (let oi = 0; oi < objects.length; oi++) {
        const cand = objects[oi];
        if (!cand || usedObjects.has(cand)) continue;
        const vc = Math.floor((cand?.mesh?.positions?.length ?? 0) / 3);
        if (cand.meshIndex === entry.meshIndex && vc === entry.vertexCount) {
          obj = cand;
          break;
        }
      }
    }
    if (!obj || !obj.mesh) continue;
    usedObjects.add(obj);
    if (entry.staticIrr) bakedObjSet.add(obj);
    matched.push({ entry, obj });
  }

  const rgb = [0, 0, 0];
  const sunRgb = [0, 0, 0];
  const matCloneMap = new Map();
  const updatedObjects = [];
  let hasLightingEntries = false;
  let hasMaskEntries = false;

  for (let mi = 0; mi < matched.length; mi++) {
    const { entry, obj } = matched[mi];
    const vc = entry.vertexCount | 0;
    const mesh = obj.mesh;

    if (entry.vertexMasks && entry.vertexMasks.length >= vc * 3) {
      const packed = packSurfaceMasksU8(entry.vertexMasks, vc);
      if (packed) {
        mesh.surfaceMasks = packed === entry.vertexMasks ? new Uint8Array(packed) : packed;
        hasMaskEntries = true;
      }
    }

    const staticIrr = entry.staticIrr;
    if (staticIrr) {
      hasLightingEntries = true;
      let attr = mesh.attributes;
      if (!(attr instanceof Float32Array) || attr.length !== vc * 4) {
        attr = new Float32Array(vc * 4);
        mesh.attributes = attr;
      }
      const skyVis = entry.skyVis;
      const sunLayers = Array.isArray(entry.sunLayers) ? entry.sunLayers : null;
      const activeSun = [];
      if (sunLayers) {
        for (let s = 0; s < Math.min(sunLayers.length, weights.length); s++) {
          if (weights[s] > 1e-6 && sunLayers[s]) activeSun.push([sunLayers[s], weights[s]]);
        }
      }

      for (let v = 0; v < vc; v++) {
        unpackRgb9e5(staticIrr[v], rgb, 0);
        let r = rgb[0], g = rgb[1], b = rgb[2];
        for (let s = 0; s < activeSun.length; s++) {
          const [layer, w] = activeSun[s];
          unpackRgb9e5(layer[v], sunRgb, 0);
          r += sunRgb[0] * w;
          g += sunRgb[1] * w;
          b += sunRgb[2] * w;
        }
        const sv = skyVis ? unpackSkyVis16(skyVis[v]) : 1.0;
        const o4 = v * 4;
        attr[o4] = r;
        attr[o4 + 1] = g;
        attr[o4 + 2] = b;
        attr[o4 + 3] = -(1.0 + sv);
      }

      if (opts?.enableMaterial !== false) {
        ensureExclusiveBakedMaterial(scene, obj, bakedObjSet, matCloneMap);
      }
    }
    updatedObjects.push(obj);
  }

  if (hasLightingEntries) scene.bakedLighting = baked;
  if (hasMaskEntries) scene.bakedSurfaceMasks = baked;
  return { updatedObjects, weights };
}

/** Apply decoded or baked surface masks (`mesh.surfaceMasks`) to a scene without modifying `mesh.attributes` or `vertexIrradiance`. */
export function applySurfaceMasksSync(scene, baked, opts = {}) {
  return applyBakedLightingSync(scene, baked, { ...opts, enableMaterial: false });
}

/**
 * Switch or blend baked sun-bounce layers on a scene without re-baking.
 * Accepts `(scene, baked, opts)` or `(scene, opts)` (using `scene.bakedLighting`).
 */
export function setBakedSunLayerSync(scene, bakedOrOpts, maybeOpts = null) {
  const isBaked = Boolean(bakedOrOpts && Array.isArray(bakedOrOpts.entries));
  const baked = isBaked ? bakedOrOpts : scene?.bakedLighting;
  const opts = isBaked ? (maybeOpts ?? {}) : (bakedOrOpts ?? {});
  if (!baked) return { updatedObjects: [], weights: [] };
  return applyBakedLightingSync(scene, baked, opts);
}

function align4(n) {
  return (n + 3) & ~3;
}

/**
 * Serialize a `BakedLightingResult` into a compact binary `.g4pack` Section 10 (`GBL1`) blob.
 * Preserves RGB9E5 static irradiance, SkyVis16, optional sun-bounce layers, and Stage 4.6 vertex-mask slot.
 */
export function encodeBakedLightingSection(baked, objectMeshIndices = null, objects = null) {
  if (!baked || !Array.isArray(baked.entries) || baked.entries.length === 0) {
    return new Uint8Array(0);
  }
  const sunDirs = Array.isArray(baked.sunDirections) ? baked.sunDirections : [];
  const sunCount = sunDirs.length;
  const activeWeights = Array.isArray(baked.activeSunWeights) && baked.activeSunWeights.length === sunCount
    ? baked.activeSunWeights
    : computeSunLayerWeights(sunDirs, {});

  const objIndexById = new Map();
  if (Array.isArray(objects)) {
    for (let i = 0; i < objects.length; i++) {
      if (objects[i]?.id) objIndexById.set(objects[i].id, i);
    }
  }

  let hasAnySun = sunCount > 0;
  let hasAnyMasks = false;
  const encodedEntries = [];
  let totalBytes = 32 + sunCount * 16 + sunCount * 4;

  for (let i = 0; i < baked.entries.length; i++) {
    const e = baked.entries[i];
    if (!e || !(e.vertexCount > 0)) continue;
    const hasLight = Boolean(e.staticIrr && e.skyVis);
    const masksBytes = e.vertexMasks instanceof Uint8Array
      ? e.vertexMasks
      : (ArrayBuffer.isView(e.vertexMasks)
        ? new Uint8Array(e.vertexMasks.buffer, e.vertexMasks.byteOffset, e.vertexMasks.byteLength)
        : null);
    const masksLen = masksBytes ? masksBytes.byteLength : 0;
    if (!hasLight && masksLen === 0) continue;
    const vc = e.vertexCount | 0;
    const idBytes = TEXT_ENCODER.encode(String(e.objectId ?? ''));
    const idPadded = align4(idBytes.byteLength);
    const hasSun = hasLight && sunCount > 0 && Array.isArray(e.sunLayers) && e.sunLayers.length === sunCount;
    if (masksLen > 0) hasAnyMasks = true;
    const entryFlags = (hasSun ? BAKED_LIGHTING_FLAG_SUN_LAYERS : 0)
      | (masksLen > 0 ? BAKED_LIGHTING_FLAG_VERTEX_MASKS : 0)
      | (!hasLight ? BAKED_LIGHTING_FLAG_MASKS_ONLY : 0);

    let objIdx = Number.isInteger(e.objectIndex) ? e.objectIndex : 0xffffffff;
    if (objIdx === 0xffffffff && e.objectId && objIndexById.has(e.objectId)) {
      objIdx = objIndexById.get(e.objectId);
    }
    let meshIdx = Number.isInteger(e.meshIndex) ? e.meshIndex : 0xffffffff;
    if (meshIdx === 0xffffffff && objectMeshIndices && objIdx >= 0 && objIdx < objectMeshIndices.length) {
      const resolvedMi = objectMeshIndices[objIdx];
      if (resolvedMi >= 0) meshIdx = resolvedMi;
    }

    const staticBytes = hasLight ? vc * 4 : 0;
    const skyBytes = hasLight ? align4(vc * 2) : 0;
    const sunBytes = hasSun ? sunCount * vc * 4 : 0;
    const masksPadded = align4(masksLen);
    totalBytes += 24 + idPadded + staticBytes + skyBytes + sunBytes + masksPadded;
    encodedEntries.push({
      e, vc, idBytes, idPadded, hasLight, hasSun, masksBytes, masksLen, masksPadded, entryFlags, objIdx, meshIdx, skyBytes,
    });
  }

  if (encodedEntries.length === 0) return new Uint8Array(0);

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  for (let k = 0; k < 4; k++) out[k] = BAKED_LIGHTING_MAGIC.charCodeAt(k);
  const flags = (hasAnySun ? BAKED_LIGHTING_FLAG_SUN_LAYERS : 0) | (hasAnyMasks ? BAKED_LIGHTING_FLAG_VERTEX_MASKS : 0);
  dv.setUint32(4, BAKED_LIGHTING_FORMAT_VERSION, true);
  dv.setUint32(8, flags >>> 0, true);
  dv.setUint32(12, encodedEntries.length >>> 0, true);
  dv.setUint32(16, sunCount >>> 0, true);
  dv.setFloat32(20, Number.isFinite(baked.sunIntensity) ? baked.sunIntensity : 1.0, true);
  dv.setUint32(24, 0, true);
  dv.setUint32(28, 0, true);

  let pos = 32;
  for (let s = 0; s < sunCount; s++) {
    const d = normalizeDir3(sunDirs[s]);
    dv.setFloat32(pos, d[0], true);
    dv.setFloat32(pos + 4, d[1], true);
    dv.setFloat32(pos + 8, d[2], true);
    dv.setFloat32(pos + 12, 0, true);
    pos += 16;
  }
  for (let s = 0; s < sunCount; s++) {
    dv.setFloat32(pos, Number.isFinite(activeWeights[s]) ? activeWeights[s] : 0, true);
    pos += 4;
  }

  for (let i = 0; i < encodedEntries.length; i++) {
    const rec = encodedEntries[i];
    dv.setUint32(pos, rec.objIdx >>> 0, true);
    dv.setUint32(pos + 4, rec.meshIdx >>> 0, true);
    dv.setUint32(pos + 8, rec.vc >>> 0, true);
    dv.setUint32(pos + 12, rec.idBytes.byteLength >>> 0, true);
    dv.setUint32(pos + 16, rec.entryFlags >>> 0, true);
    dv.setUint32(pos + 20, rec.masksLen >>> 0, true);
    pos += 24;

    out.set(rec.idBytes, pos);
    pos += rec.idPadded;

    if (rec.hasLight) {
      for (let v = 0; v < rec.vc; v++) {
        dv.setUint32(pos + v * 4, rec.e.staticIrr[v] >>> 0, true);
      }
      pos += rec.vc * 4;

      for (let v = 0; v < rec.vc; v++) {
        dv.setUint16(pos + v * 2, rec.e.skyVis[v] & 0xffff, true);
      }
      pos += rec.skyBytes;

      if (rec.hasSun) {
        for (let s = 0; s < sunCount; s++) {
          const layer = rec.e.sunLayers[s];
          for (let v = 0; v < rec.vc; v++) {
            dv.setUint32(pos + v * 4, layer[v] >>> 0, true);
          }
          pos += rec.vc * 4;
        }
      }
    }

    if (rec.masksLen > 0 && rec.masksBytes) {
      out.set(rec.masksBytes, pos);
      pos += rec.masksPadded;
    }
  }

  return out;
}

/**
 * Decode a `.g4pack` Section 10 (`GBL1`) binary blob with strict bounds validation.
 */
export function decodeBakedLightingSection(rawBytes) {
  const bytes = rawBytes instanceof Uint8Array
    ? rawBytes
    : new Uint8Array(rawBytes.buffer ?? rawBytes, rawBytes.byteOffset ?? 0, rawBytes.byteLength ?? rawBytes.length);
  if (bytes.byteLength < 32) {
    throw new RangeError('g4pack: BAKED_LIGHTING section truncated (< 32 bytes).');
  }
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== BAKED_LIGHTING_MAGIC) {
    throw new RangeError(`g4pack: invalid BAKED_LIGHTING magic "${magic}" (expected "${BAKED_LIGHTING_MAGIC}").`);
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint32(4, true);
  if (version !== BAKED_LIGHTING_FORMAT_VERSION) {
    throw new RangeError(`g4pack: unsupported BAKED_LIGHTING version ${version}.`);
  }
  const flags = dv.getUint32(8, true);
  const entryCount = dv.getUint32(12, true);
  const sunCount = dv.getUint32(16, true);
  const sunIntensity = dv.getFloat32(20, true);

  if (entryCount > 1_000_000 || sunCount > 256) {
    throw new RangeError(`g4pack: BAKED_LIGHTING header counts out of bounds (entries=${entryCount}, suns=${sunCount}).`);
  }

  let pos = 32;
  const sunTableBytes = sunCount * 16 + sunCount * 4;
  if (pos + sunTableBytes > bytes.byteLength) {
    throw new RangeError('g4pack: BAKED_LIGHTING sun table truncated.');
  }

  const sunDirections = [];
  for (let s = 0; s < sunCount; s++) {
    sunDirections.push([
      dv.getFloat32(pos, true),
      dv.getFloat32(pos + 4, true),
      dv.getFloat32(pos + 8, true),
    ]);
    pos += 16;
  }
  const activeSunWeights = [];
  for (let s = 0; s < sunCount; s++) {
    activeSunWeights.push(dv.getFloat32(pos, true));
    pos += 4;
  }

  const entries = new Array(entryCount);
  for (let i = 0; i < entryCount; i++) {
    if (pos + 24 > bytes.byteLength) {
      throw new RangeError(`g4pack: BAKED_LIGHTING entry[${i}] header truncated.`);
    }
    const objIdxRaw = dv.getUint32(pos, true);
    const meshIdxRaw = dv.getUint32(pos + 4, true);
    const vc = dv.getUint32(pos + 8, true);
    const idLen = dv.getUint32(pos + 12, true);
    const entryFlags = dv.getUint32(pos + 16, true);
    const masksLen = dv.getUint32(pos + 20, true);
    pos += 24;

    if (vc > 32_000_000 || idLen > 65536 || masksLen > 64 * 1024 * 1024) {
      throw new RangeError(`g4pack: BAKED_LIGHTING entry[${i}] dimensions out of bounds.`);
    }
    const idPadded = align4(idLen);
    const masksOnly = (entryFlags & BAKED_LIGHTING_FLAG_MASKS_ONLY) !== 0;
    const staticBytes = masksOnly ? 0 : vc * 4;
    const skyBytes = masksOnly ? 0 : align4(vc * 2);
    const hasSun = !masksOnly && (entryFlags & BAKED_LIGHTING_FLAG_SUN_LAYERS) !== 0 && sunCount > 0;
    const sunBytes = hasSun ? sunCount * vc * 4 : 0;
    const masksPadded = align4(masksLen);
    const need = idPadded + staticBytes + skyBytes + sunBytes + masksPadded;
    if (pos + need > bytes.byteLength) {
      throw new RangeError(`g4pack: BAKED_LIGHTING entry[${i}] payload truncated.`);
    }

    const objectId = idLen > 0 ? TEXT_DECODER.decode(bytes.subarray(pos, pos + idLen)) : '';
    pos += idPadded;

    let staticIrr = null;
    let skyVis = null;
    let sunLayers = null;
    if (!masksOnly) {
      staticIrr = new Uint32Array(vc);
      for (let v = 0; v < vc; v++) staticIrr[v] = dv.getUint32(pos + v * 4, true);
      pos += staticBytes;

      skyVis = new Uint16Array(vc);
      for (let v = 0; v < vc; v++) skyVis[v] = dv.getUint16(pos + v * 2, true);
      pos += skyBytes;

      if (hasSun) {
        sunLayers = new Array(sunCount);
        for (let s = 0; s < sunCount; s++) {
          const layer = new Uint32Array(vc);
          for (let v = 0; v < vc; v++) layer[v] = dv.getUint32(pos + v * 4, true);
          sunLayers[s] = layer;
          pos += vc * 4;
        }
      }
    }

    let vertexMasks = null;
    if (masksLen > 0) {
      vertexMasks = bytes.slice(pos, pos + masksLen);
      pos += masksPadded;
    }

    entries[i] = {
      objectId,
      objectIndex: objIdxRaw === 0xffffffff ? -1 : objIdxRaw,
      meshIndex: meshIdxRaw === 0xffffffff ? -1 : meshIdxRaw,
      vertexCount: vc,
      ...(staticIrr ? { staticIrr } : null),
      ...(skyVis ? { skyVis } : null),
      ...(sunLayers ? { sunLayers } : null),
      ...(vertexMasks ? { vertexMasks } : null),
    };
  }

  return {
    version,
    flags,
    backend: 'g4pack',
    sunIntensity,
    sunDirections,
    activeSunWeights,
    entries,
  };
}
