// Offline / runtime `.g4pack` snapshot baker:
// compiles a Gelatin `Scene`, `gelatin.ir.v1` document, or loaded GLB asset into a single
// 16-byte aligned binary snapshot with pre-solved world transforms, optional CLOD meshlet DAGs,
// optional 8-wide CWBVH BLAS, baked materials/textures, scatter slabs, animations, and baked DDGI probes.

import { COMPACT_SCATTER_BYTES, computeBounds, entryTransform, mat4, warnOnce } from '../core/index.mjs';
import { isIRDocument, materializeIRToScene } from '../ir/index.mjs';
import { buildCwbvhWasm, buildMeshletDagWasm, loadBvhWasm, loadMeshletWasm } from '../wasm/index.mjs';
import {
  AlignedSlabBuilder,
  encodeG4Pack,
  encodeUtf8,
  G4PACK_COMPRESSION,
  G4PACK_FLAGS,
  G4PACK_SECTION,
  G4PACK_VERSION,
  typedArrayDtype,
} from './format.mjs';

const TEXTURE_SLOTS = Object.freeze([
  'texture', 'map', 'albedoTexture', 'baseColorTexture',
  'normalTexture', 'metallicRoughnessTexture', 'roughnessTexture',
  'occlusionTexture', 'emissiveTexture', 'clearcoatTexture',
  'clearcoatNormalTexture', 'sheenColorTexture', 'sheenRoughnessTexture',
  'transmissionTexture', 'specularTexture', 'specularColorTexture',
  'thicknessTexture', 'iridescenceTexture', 'iridescenceThicknessTexture',
  'anisotropyTexture', 'lightmapTexture',
]);

const TEXTURE_SLOT_SET = /* @__PURE__ */ new Set(TEXTURE_SLOTS);

const MATERIAL_SKIP_KEYS = /* @__PURE__ */ new Set(['fieldGraph']);

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

const isBadKey = (k) => k === '__proto__' || k === 'constructor' || k === 'prototype';
const isInst = (v, name) => typeof globalThis[name] === 'function' && v instanceof globalThis[name];
const stripUndef = (o) => { for (const k of Object.keys(o)) if (o[k] === undefined) delete o[k]; return o; };
const MESH_SLAB_ATTRS = /* @__PURE__ */ [
  ['normals', 'f32'], ['uvs', 'f32'], ['uvs1', 'f32'], ['attributes', 'f32'],
  ['colors', 'f32'], ['tangents', 'f32'], ['sizes', 'f32'], ['weights', 'f32'],
  ['skinOffsets', 'u32'], ['skinJointIds', 'u32'], ['skinJointWeights', 'f32'],
  ['morphOffsets', 'u32'], ['morphTargetIds', 'u32'], ['morphPosDeltas', 'f32'],
  ['morphNormDeltas', 'f32'], ['bakedLight', 'f32'],
];

function hasSerializableTexData(v) {
  if (!v || typeof v !== 'object') return false;
  return Boolean(
    v.rgba?.length || v.bytes?.byteLength || v.ktx2Bytes?.byteLength || v.ktx2?.bytes?.byteLength ||
    v.floatData?.length || v.float32?.length || v.float16?.length || v.rawFloat16?.length ||
    v.mipLevels?.length || v.compressedData?.byteLength ||
    (ArrayBuffer.isView(v.data) && v.data.length > 0 && v.width > 0 && v.height > 0) ||
    typeof v.uri === 'string' || typeof v.url === 'string',
  );
}

function describeLiveTexture(v, depth = 0) {
  if (!v || typeof v !== 'object' || depth > 4) return null;
  if (isInst(v, 'HTMLVideoElement') || (typeof v.readyState === 'number' && typeof v.videoWidth === 'number') || v.tagName === 'VIDEO') return 'HTMLVideoElement';
  if (isInst(v, 'VideoFrame') || (typeof v.codedWidth === 'number' && typeof v.timestamp === 'number' && typeof v.close === 'function')) return 'VideoFrame';
  if (isInst(v, 'HTMLCanvasElement') || isInst(v, 'OffscreenCanvas') || (typeof v.getContext === 'function' && typeof v.width === 'number') || v.tagName === 'CANVAS') return 'Canvas';
  if (isInst(v, 'ImageBitmap') || (typeof v.close === 'function' && typeof v.width === 'number' && typeof v.height === 'number' && !v.rgba && !v.bytes)) return 'ImageBitmap';
  if (isInst(v, 'HTMLImageElement') || v.tagName === 'IMG') return 'HTMLImageElement';
  if (isInst(v, 'GPUTexture') || isInst(v, 'GPUTextureView') || isInst(v, 'GPUExternalTexture') || v.__isExternalTexture || typeof v.createView === 'function' || v.gpuTexture || v.externalTexture) return 'GPU/live texture';
  if (isInst(v, 'Blob')) return 'Blob';
  for (const k of ['source', 'bitmap', 'texture']) {
    if (v[k] && v[k] !== v) { const d = describeLiveTexture(v[k], depth + 1); if (d) return d; }
  }
  return v.video != null ? 'live video' : null;
}

function dropWarn(emitWarn, path, detail) {
  emitWarn?.(`g4pack bake: ${path || 'value'} ${detail} and cannot be serialized into .g4pack; dropped.`);
}

/** Recursively clone JSON-safe values, emitting explicit warnings for unserializable items (functions, symbols, BigInt, circular refs, live/non-plain handles). */
function cloneJsonSafe(value, path = '', emitWarn = null, depth = 0, seen = null) {
  if (value === undefined) return undefined;
  const t = typeof value;
  if (t === 'function' || t === 'symbol' || t === 'bigint') {
    dropWarn(emitWarn, path, `is a ${t === 'bigint' ? 'BigInt' : t}`);
    return undefined;
  }
  if (value === null || t === 'boolean' || t === 'string') return value;
  if (t === 'number') return Number.isFinite(value) ? value : 0;
  if (depth > 24) {
    emitWarn?.(`g4pack bake: ${path || 'value'} exceeds maximum nesting depth (24) and was truncated.`);
    return undefined;
  }
  if (ArrayBuffer.isView(value)) {
    if (value instanceof DataView || isInst(value, 'BigInt64Array') || isInst(value, 'BigUint64Array')) {
      dropWarn(emitWarn, path, `is a ${value.constructor?.name ?? 'binary view'}`);
      return undefined;
    }
    return Array.from(value, (n) => (Number.isFinite(n) ? n : 0));
  }
  if (value instanceof ArrayBuffer || isInst(value, 'SharedArrayBuffer')) {
    dropWarn(emitWarn, path, `is an ${value.constructor?.name ?? 'ArrayBuffer'}`);
    return undefined;
  }
  if (t === 'object') {
    const liveTex = describeLiveTexture(value);
    if (liveTex && !hasSerializableTexData(value)) {
      dropWarn(emitWarn, path, `is a live ${liveTex} handle`);
      return undefined;
    }
    if (!Array.isArray(value)) {
      const proto = Object.getPrototypeOf(value);
      if (proto !== Object.prototype && proto !== null) {
        dropWarn(emitWarn, path, `is a non-serializable ${proto?.constructor?.name || 'object'} handle`);
        return undefined;
      }
    }
    const active = seen ?? new Set();
    if (active.has(value)) {
      dropWarn(emitWarn, path, 'contains a circular reference');
      return undefined;
    }
    active.add(value);
    try {
      if (Array.isArray(value)) {
        const out = [];
        for (let i = 0; i < value.length; i++) {
          const v = cloneJsonSafe(value[i], path ? `${path}[${i}]` : `[${i}]`, emitWarn, depth + 1, active);
          if (v !== undefined) out.push(v);
        }
        return out;
      }
      const out = {};
      const keys = Object.keys(value);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        if (isBadKey(k)) continue;
        const v = cloneJsonSafe(value[k], path ? `${path}.${k}` : k, emitWarn, depth + 1, active);
        if (v !== undefined) out[k] = v;
      }
      return out;
    } finally {
      active.delete(value);
    }
  }
  return undefined;
}

function isTextureObject(v) {
  if (!v || typeof v !== 'object' || Array.isArray(v) || ArrayBuffer.isView(v)) return false;
  return Boolean(
    hasSerializableTexData(v) || describeLiveTexture(v) ||
    (typeof v.width === 'number' && typeof v.height === 'number'),
  );
}

function serializeTexture(tex, texSlab, texCache, texManifest, emitWarn = null, path = 'texture') {
  if (tex == null || typeof tex === 'string' || typeof tex === 'number') return tex;
  if (typeof URL !== 'undefined' && tex instanceof URL) return String(tex);
  if (tex instanceof Uint8Array || tex instanceof ArrayBuffer) {
    const existing = texCache.get(tex);
    if (existing !== undefined) return { $texIndex: existing };
    const idx = texManifest.length;
    texCache.set(tex, idx);
    texManifest.push({ name: null, width: null, height: null, bytes: texSlab.appendBytes(tex) });
    return { $texIndex: idx };
  }
  const liveKind = describeLiveTexture(tex);
  if (liveKind && !hasSerializableTexData(tex)) {
    dropWarn(emitWarn, path, `is a live ${liveKind} texture without serializable CPU pixels or URI`);
    return undefined;
  }
  if (!isTextureObject(tex)) return cloneJsonSafe(tex, path, emitWarn);
  if (!hasSerializableTexData(tex)) {
    dropWarn(emitWarn, path, 'has no serializable pixel bytes or URI');
    return undefined;
  }
  const existing = texCache.get(tex);
  if (existing !== undefined) return { $texIndex: existing };

  const idx = texManifest.length;
  texCache.set(tex, idx);

  const rec = {
    name: tex.name ?? null,
    width: typeof tex.width === 'number' ? tex.width : null,
    height: typeof tex.height === 'number' ? tex.height : null,
    srgb: tex.srgb !== undefined ? Boolean(tex.srgb) : undefined,
    gpuFormat: tex.gpuFormat ?? undefined,
    compressed: tex.compressed ? true : undefined,
    hdr: tex.hdr ? true : undefined,
    mimeType: tex.mimeType ?? undefined,
    uri: typeof tex.uri === 'string' ? tex.uri : undefined,
    url: typeof tex.url === 'string' ? tex.url : undefined,
    wrapS: tex.wrapS ?? undefined,
    wrapT: tex.wrapT ?? undefined,
    magFilter: tex.magFilter ?? undefined,
    minFilter: tex.minFilter ?? undefined,
    texCoord: typeof tex.texCoord === 'number' ? tex.texCoord : undefined,
    repeat: Array.isArray(tex.repeat) || ArrayBuffer.isView(tex.repeat) ? Array.from(tex.repeat) : undefined,
    offset: Array.isArray(tex.offset) || ArrayBuffer.isView(tex.offset) ? Array.from(tex.offset) : undefined,
    rotation: typeof tex.rotation === 'number' ? tex.rotation : undefined,
    strength: typeof tex.strength === 'number' ? tex.strength : undefined,
    scale: typeof tex.scale === 'number' ? tex.scale : undefined,
    flipY: tex.flipY !== undefined ? Boolean(tex.flipY) : undefined,
  };

  if (tex.rgba && tex.rgba.length) {
    rec.rgba = texSlab.appendTyped(tex.rgba, 'u8');
  } else if (!tex.floatData && !tex.float32 && ArrayBuffer.isView(tex.data) && tex.data.length && tex.width > 0 && tex.height > 0) {
    if (tex.data instanceof Float32Array) rec.floatData = texSlab.appendTyped(tex.data, 'f32');
    else rec.rgba = texSlab.appendTyped(tex.data, 'u8');
  }
  const f32 = tex.floatData ?? tex.float32;
  if (f32 && f32.length) {
    rec.floatData = texSlab.appendTyped(f32, 'f32');
  }
  const f16 = tex.float16 ?? tex.rawFloat16;
  if (f16 && f16.length) {
    rec.float16 = texSlab.appendTyped(f16, 'u16');
  }
  const ktxRaw = tex.ktx2Bytes ?? tex.ktx2?.bytes;
  if (ktxRaw && ktxRaw.byteLength) {
    rec.ktx2Bytes = texSlab.appendBytes(ktxRaw);
    if (tex.ktx2 && typeof tex.ktx2 === 'object') {
      rec.ktx2Meta = cloneJsonSafe({
        width: tex.ktx2.width,
        height: tex.ktx2.height,
        srgb: tex.ktx2.srgb,
        gpuFormat: tex.ktx2.gpuFormat,
        vkFormat: tex.ktx2.vkFormat,
        basisFormat: tex.ktx2.basisFormat,
        compressed: tex.ktx2.compressed,
        hdr: tex.ktx2.hdr,
      });
    }
  }
  if (tex.bytes && tex.bytes.byteLength && tex.bytes !== ktxRaw) {
    rec.bytes = texSlab.appendBytes(tex.bytes);
  }
  if (Array.isArray(tex.mipLevels) && tex.mipLevels.length) {
    rec.mipLevels = tex.mipLevels.map((m) => ({
      width: m.width,
      height: m.height,
      data: texSlab.appendBytes(m.data),
    }));
  } else if (tex.compressedData && tex.compressedData.byteLength) {
    rec.compressedData = texSlab.appendBytes(tex.compressedData);
  }

  // Strip undefined keys for compact JSON
  texManifest.push(stripUndef(rec));
  return { $texIndex: idx };
}

function serializeMaterial(mat, texSlab, texCache, texManifest, emitWarn, matIndex) {
  if (!mat || typeof mat !== 'object') return {};
  const label = mat.id ?? matIndex;
  const out = {};
  for (const k of Object.keys(mat)) {
    if (isBadKey(k) || MATERIAL_SKIP_KEYS.has(k)) continue;
    const v = mat[k];
    if (v === undefined) continue;
    const p = `materials["${label}"].${k}`;
    const safe = TEXTURE_SLOT_SET.has(k)
      ? serializeTexture(v, texSlab, texCache, texManifest, emitWarn, p)
      : cloneJsonSafe(v, p, emitWarn);
    if (safe !== undefined) out[k] = safe;
  }
  if (mat.fieldGraph) {
    emitWarn(`g4pack bake: material "${label}" has a procedural fieldGraph which is stripped during .g4pack serialization (only bakedFieldMeta is preserved); bake textures or re-attach defineMaterial() after loadSceneSnapshot().`);
    out.bakedFieldMeta = {
      name: mat.fieldGraph.name ?? mat.id ?? null,
      hasAnalyticalHeightGrad: Boolean(mat.fieldGraph.hasAnalyticalHeightGrad),
      extendedChannels: Array.isArray(mat.fieldGraph.extendedChannels) ? [...mat.fieldGraph.extendedChannels] : undefined,
    };
  }
  return out;
}

function serializeGroups(groups, ensureMaterialIndex, emitWarn, basePath) {
  if (!Array.isArray(groups) || groups.length === 0) return undefined;
  const out = [];
  for (let i = 0; i < groups.length; i++) {
    const g = groups[i];
    if (!g || typeof g !== 'object') continue;
    const gPath = `${basePath}[${i}]`;
    const rec = {};
    if (g.firstIndex !== undefined) rec.firstIndex = g.firstIndex | 0;
    if (g.start !== undefined) rec.start = g.start | 0;
    rec.count = (g.count ?? 0) | 0;
    if (g.materialIndex !== undefined) rec.materialIndex = g.materialIndex | 0;
    if (g.material !== undefined && g.material !== null) {
      if (typeof g.material === 'object' && !Array.isArray(g.material)) {
        rec.$matIndex = ensureMaterialIndex(g.material);
      } else if (typeof g.material === 'string' || typeof g.material === 'number') {
        rec.material = g.material;
      } else {
        cloneJsonSafe(g.material, `${gPath}.material`, emitWarn);
      }
    }
    if (g.id !== undefined) rec.id = String(g.id);
    if (g.name !== undefined) rec.name = String(g.name);
    if (g.pickId !== undefined) rec.pickId = g.pickId >>> 0;
    if (g.layer !== undefined) rec.layer = String(g.layer);
    if (g.userData !== undefined) {
      const ud = cloneJsonSafe(g.userData, `${gPath}.userData`, emitWarn);
      if (ud !== undefined) rec.userData = ud;
    }
    out.push(rec);
  }
  return out.length > 0 ? out : undefined;
}

function serializeLights(rawLights, texSlab, texCache, texManifest, emitWarn) {
  if (!Array.isArray(rawLights) || rawLights.length === 0) return [];
  const out = [];
  for (let i = 0; i < rawLights.length; i++) {
    const l = rawLights[i];
    if (!l || typeof l !== 'object') continue;
    const rec = {};
    for (const k of Object.keys(l)) {
      if (isBadKey(k)) continue;
      const v = l[k];
      if (v === undefined) continue;
      const p = `lights[${i}].${k}`;
      if (k === 'cookie') {
        if (Array.isArray(v)) {
          const faces = v.map((face, fi) => serializeTexture(face, texSlab, texCache, texManifest, emitWarn, `${p}[${fi}]`));
          if (faces.every((f) => f !== undefined)) rec.cookie = faces;
        } else {
          const c = serializeTexture(v, texSlab, texCache, texManifest, emitWarn, p);
          if (c !== undefined) rec.cookie = c;
        }
      } else {
        const safe = cloneJsonSafe(v, p, emitWarn);
        if (safe !== undefined) rec[k] = safe;
      }
    }
    out.push(rec);
  }
  return out;
}

function serializeStyle(style, texSlab, texCache, texManifest, emitWarn) {
  if (style === undefined || style === null || typeof style === 'string') return style;
  if (typeof style !== 'object' || Array.isArray(style)) return cloneJsonSafe(style, 'style', emitWarn);
  const out = {};
  for (const k of Object.keys(style)) {
    if (isBadKey(k) || style[k] === undefined) continue;
    const v = style[k], p = `style.${k}`;
    const safe = (k === 'faceShadowMap' || isTextureObject(v))
      ? serializeTexture(v, texSlab, texCache, texManifest, emitWarn, p)
      : cloneJsonSafe(v, p, emitWarn);
    if (safe !== undefined) out[k] = safe;
  }
  return out;
}

function serializeEnvironment(env, texSlab, texCache, texManifest, emitWarn) {
  if (env == null || typeof env === 'string') return env ?? 'studio';
  if (typeof env !== 'object') return 'studio';
  const out = {};
  for (const k of Object.keys(env)) {
    if (isBadKey(k) || env[k] === undefined) continue;
    const v = env[k], p = `environment.${k}`;
    if (k === 'hdri' && v && typeof v === 'object' && (v.data || v.rgba || v.bytes || v.floatData)) {
      const hdriRec = { width: v.width, height: v.height, name: v.name ?? null };
      if (v.data && ArrayBuffer.isView(v.data)) hdriRec.data = texSlab.appendTyped(v.data);
      else if (v.floatData && ArrayBuffer.isView(v.floatData)) hdriRec.floatData = texSlab.appendTyped(v.floatData, 'f32');
      else if (v.rgba && ArrayBuffer.isView(v.rgba)) hdriRec.rgba = texSlab.appendTyped(v.rgba, 'u8');
      else if (v.bytes && ArrayBuffer.isView(v.bytes)) hdriRec.bytes = texSlab.appendBytes(v.bytes);
      out.hdri = { $hdriInline: hdriRec };
    } else {
      const safe = (k === 'sunCookie' || isTextureObject(v))
        ? serializeTexture(v, texSlab, texCache, texManifest, emitWarn, p)
        : cloneJsonSafe(v, p, emitWarn);
      if (safe !== undefined) out[k] = safe;
    }
  }
  return out;
}

function resolveSceneInput(sceneOrIr) {
  if (!sceneOrIr || typeof sceneOrIr !== 'object') {
    throw new TypeError('bakeSceneSnapshot(): expected a Scene, gelatin.ir.v1 document, or loaded GLB asset.');
  }
  if (isIRDocument(sceneOrIr) || (sceneOrIr.base && typeof sceneOrIr.base === 'object' && !Array.isArray(sceneOrIr.objects))) {
    const scene = materializeIRToScene(sceneOrIr);
    return { scene, sourceKind: 'ir', irDoc: sceneOrIr, extraSkins: null, extraAnimations: null };
  }
  if (sceneOrIr.scene && Array.isArray(sceneOrIr.scene.objects)) {
    return {
      scene: sceneOrIr.scene,
      sourceKind: 'asset',
      irDoc: null,
      extraSkins: sceneOrIr.skins ?? null,
      extraAnimations: sceneOrIr.animations ?? null,
    };
  }
  if (Array.isArray(sceneOrIr.objects)) {
    return { scene: sceneOrIr, sourceKind: 'scene', irDoc: null, extraSkins: null, extraAnimations: null };
  }
  throw new TypeError('bakeSceneSnapshot(): input must be a Scene (with objects[]), gelatin.ir.v1 document, or GLB asset.');
}

function getPrebuiltForMesh(source, meshIndex, mesh) {
  if (!source) return null;
  if (source instanceof Map) return source.get(mesh) ?? source.get(meshIndex) ?? null;
  if (Array.isArray(source)) return source[meshIndex] ?? null;
  if (typeof source === 'object') return source[meshIndex] ?? null;
  return null;
}

function packProbeVolume(vol, probesSlab) {
  const rec = {
    id: vol.id ?? null,
    min: vol.min ? Array.from(vol.min) : null,
    max: vol.max ? Array.from(vol.max) : null,
    probeCounts: vol.probeCounts ? Array.from(vol.probeCounts) : null,
    probeSpacing: typeof vol.probeSpacing === 'number' ? vol.probeSpacing : undefined,
    priority: typeof vol.priority === 'number' ? vol.priority : 0,
    fadeDistance: typeof vol.fadeDistance === 'number' ? vol.fadeDistance : undefined,
    normalBias: typeof vol.normalBias === 'number' ? vol.normalBias : undefined,
    viewBias: typeof vol.viewBias === 'number' ? vol.viewBias : undefined,
    irradianceSize: typeof vol.irradianceSize === 'number' ? vol.irradianceSize : undefined,
    distanceSize: typeof vol.distanceSize === 'number' ? vol.distanceSize : undefined,
    shOrder: typeof vol.shOrder === 'number' ? vol.shOrder : undefined,
    enabled: vol.enabled !== false,
  };
  const arrayKeys = ['irradiance', 'distance', 'visibility', 'sh', 'offsets', 'states', 'positions'];
  for (let i = 0; i < arrayKeys.length; i++) {
    const k = arrayKeys[i];
    const arr = vol[k];
    if (arr && arr.length) {
      const dtype = typedArrayDtype(arr) ?? (k === 'states' ? 'u8' : 'f32');
      rec[k] = probesSlab.appendTyped(arr, dtype);
    }
  }
  for (const k of Object.keys(rec)) if (rec[k] === undefined) delete rec[k];
  return rec;
}

function packSkinsAndAnims(skins, animations, animSlab) {
  const skinsOut = [];
  if (Array.isArray(skins)) {
    for (let i = 0; i < skins.length; i++) {
      const sk = skins[i];
      if (!sk || typeof sk !== 'object') continue;
      const rec = {
        name: sk.name ?? `skin_${i}`,
        joints: Array.isArray(sk.joints) ? sk.joints.map((j) => cloneJsonSafe(j)) : undefined,
        jointCount: sk.jointCount ?? sk.joints?.length ?? 0,
        names: Array.isArray(sk.names) ? [...sk.names] : undefined,
        parents: sk.parents ? animSlab.appendTyped(sk.parents, 'i32') : undefined,
        inverseBindMatrices: sk.inverseBindMatrices ? animSlab.appendTyped(sk.inverseBindMatrices, 'f32') : undefined,
        restPos: sk.restPos ? animSlab.appendTyped(sk.restPos, 'f32') : undefined,
        restQuat: sk.restQuat ? animSlab.appendTyped(sk.restQuat, 'f32') : undefined,
        restScale: sk.restScale ? animSlab.appendTyped(sk.restScale, 'f32') : undefined,
        skinningMode: sk.skinningMode ?? undefined,
      };
      for (const k of Object.keys(rec)) if (rec[k] === undefined) delete rec[k];
      skinsOut.push(rec);
    }
  }

  const animsOut = [];
  if (Array.isArray(animations)) {
    for (let i = 0; i < animations.length; i++) {
      const clip = animations[i];
      if (!clip || typeof clip !== 'object') continue;
      const tracks = [];
      const rawTracks = clip.tracks ?? [];
      for (let t = 0; t < rawTracks.length; t++) {
        const tr = rawTracks[t];
        if (!tr || !tr.times || !tr.values) continue;
        tracks.push({
          target: tr.target ?? tr.node ?? tr.joint ?? t,
          path: tr.path ?? 'translation',
          interpolation: tr.interpolation ?? 'LINEAR',
          stride: tr.stride ?? undefined,
          times: animSlab.appendTyped(tr.times, 'f32'),
          values: animSlab.appendTyped(tr.values, 'f32'),
        });
      }
      animsOut.push({
        name: clip.name ?? `clip_${i}`,
        duration: typeof clip.duration === 'number' ? clip.duration : 0,
        tracks,
      });
    }
  }
  return { skins: skinsOut, animations: animsOut };
}

/**
 * Compile a Gelatin `Scene`, `gelatin.ir.v1` document, or GLB asset into a `.g4pack` binary snapshot.
 *
 * @param {object} sceneOrIr
 * @param {object} [opts]
 * @returns {Promise<{ bytes: Uint8Array, manifest: object, stats: object }>}
 */
export async function bakeSceneSnapshot(sceneOrIr, opts = {}) {
  const t0 = nowMs();
  const { scene, sourceKind, irDoc, extraSkins, extraAnimations } = resolveSceneInput(sceneOrIr);

  const buildMeshlets = Boolean(opts.meshlets || opts.clodAssets);
  const buildCwbvh = Boolean(opts.cwbvh || opts.cwbvhBlas);
  const includeGeometry = opts.includeGeometry !== false;
  const includeIr = Boolean(opts.includeIr && irDoc);

  if (opts.loadWasm) {
    const loads = [];
    if (buildMeshlets) {
      loads.push(loadMeshletWasm().catch(() => {
        // Pure-JS meshlet fallback handles environments without dist/kernels/meshlet.wasm.
        return null;
      }));
    }
    if (buildCwbvh) {
      loads.push(loadBvhWasm().catch(() => {
        // Pure-JS CWBVH fallback handles environments without dist/kernels/bvh.wasm.
        return null;
      }));
    }
    if (loads.length) await Promise.all(loads);
  }

  const geomSlab = new AlignedSlabBuilder(4096);
  const meshletSlab = new AlignedSlabBuilder(4096);
  const cwbvhSlab = new AlignedSlabBuilder(4096);
  const texSlab = new AlignedSlabBuilder(4096);
  const probesSlab = new AlignedSlabBuilder(1024);
  const scatterSlab = new AlignedSlabBuilder(1024);
  const animSlab = new AlignedSlabBuilder(1024);

  const texCache = new Map();
  const texManifest = [];
  const warnings = [];
  const onWarning = typeof opts.onWarning === 'function' ? opts.onWarning : null;
  const emitWarn = (msg) => {
    warnings.push(msg);
    warnOnce(msg);
    if (onWarning) onWarning(msg);
  };

  // 1. Materials & Textures
  const rawMaterials = Array.isArray(scene.materials) ? scene.materials : [];
  const matRefToIndex = new Map();
  const materialsManifest = [];
  for (let i = 0; i < rawMaterials.length; i++) {
    matRefToIndex.set(rawMaterials[i], i);
    materialsManifest.push(serializeMaterial(rawMaterials[i], texSlab, texCache, texManifest, emitWarn, i));
  }
  const ensureMaterialIndex = (mat, fallbackIdx) => {
    if (typeof fallbackIdx === 'number' && fallbackIdx >= 0 && fallbackIdx < materialsManifest.length) {
      if (!mat || rawMaterials[fallbackIdx] === mat) return fallbackIdx;
    }
    if (typeof mat === 'number' && Number.isInteger(mat) && mat >= 0 && mat < materialsManifest.length) return mat;
    if (typeof mat === 'string') {
      const byId = rawMaterials.findIndex((m) => m && (m.id === mat || m.name === mat));
      if (byId >= 0) return byId;
    }
    if (mat && matRefToIndex.has(mat)) return matRefToIndex.get(mat);
    if (mat && typeof mat === 'object' && !Array.isArray(mat)) {
      const idx = materialsManifest.length;
      matRefToIndex.set(mat, idx);
      materialsManifest.push(serializeMaterial(mat, texSlab, texCache, texManifest, emitWarn, idx));
      return idx;
    }
    return 0;
  };
  const resolveMaterialBinding = (mat, fallbackIdx) => {
    if (Array.isArray(mat)) {
      const indices = mat.map((m, mi) => ensureMaterialIndex(m, mi === 0 ? fallbackIdx : undefined));
      return { materialIndex: indices[0] ?? 0, materialIndices: indices.length > 0 ? indices : undefined };
    }
    return { materialIndex: ensureMaterialIndex(mat, fallbackIdx), materialIndices: undefined };
  };

  // 2. Deduplicate meshes across objects & scatterLayers
  const meshRefToIndex = new Map();
  const uniqueMeshes = [];
  const meshObjectIds = [];
  const registerMesh = (mesh, ownerId) => {
    if (!mesh || !mesh.positions) return -1;
    let idx = meshRefToIndex.get(mesh);
    if (idx === undefined) {
      idx = uniqueMeshes.length;
      meshRefToIndex.set(mesh, idx);
      uniqueMeshes.push(mesh);
      meshObjectIds.push([]);
    }
    if (ownerId != null) meshObjectIds[idx].push(ownerId);
    return idx;
  };

  const objects = Array.isArray(scene.objects) ? scene.objects : [];
  const scatterLayers = Array.isArray(scene.scatterLayers) ? scene.scatterLayers : [];
  const objectMeshIndices = new Int32Array(objects.length);
  for (let i = 0; i < objects.length; i++) {
    objectMeshIndices[i] = registerMesh(objects[i]?.mesh, objects[i]?.id ?? `obj_${i}`);
  }
  const scatterMeshIndices = new Int32Array(scatterLayers.length);
  for (let i = 0; i < scatterLayers.length; i++) {
    scatterMeshIndices[i] = registerMesh(scatterLayers[i]?.mesh, scatterLayers[i]?.id ?? `scatter_${i}`);
  }

  if (!includeGeometry && (uniqueMeshes.length > 0 || objects.length > 0)) {
    const msg = buildMeshlets
      ? 'g4pack bake: includeGeometry is false — vertex/index slabs are omitted so hydrated snap.scene objects cannot be drawn directly with mountViewer(); attach snap.clodAssets via attachMeshletRuntime() instead.'
      : 'g4pack bake: includeGeometry is false and meshlets are not built — hydrated snap.scene objects will have no renderable vertex buffers.';
    emitWarn(msg);
  }

  // 3. Serialize unique meshes (+ optional CLOD DAGs + optional CWBVH BLAS)
  const meshesManifest = [];
  const clodManifest = [];
  const cwbvhManifest = [];
  let meshletCount = 0;
  let cwbvhNodes = 0;
  let meshletBackend = null;
  let cwbvhBackend = null;

  for (let mi = 0; mi < uniqueMeshes.length; mi++) {
    const mesh = uniqueMeshes[mi];
    const positions = mesh.positions instanceof Float32Array ? mesh.positions : new Float32Array(mesh.positions);
    const vertexCount = (positions.length / 3) | 0;
    let indices = mesh.indices ?? null;
    if (indices && !(indices instanceof Uint32Array) && !(indices instanceof Uint16Array)) {
      indices = new Uint32Array(indices);
    }
    const indexCount = indices ? indices.length : vertexCount;
    const bounds = mesh.bounds ? cloneJsonSafe(mesh.bounds) : computeBounds(positions);

    const meshRec = {
      vertexCount,
      indexCount,
      bounds,
      topology: mesh.topology ?? 'triangle-list',
      flatShaded: mesh.flatShaded ? true : undefined,
      hasNormals: mesh.hasNormals !== undefined ? Boolean(mesh.hasNormals) : Boolean(mesh.normals),
      depthPrepass: mesh.depthPrepass === false ? false : undefined,
      gearMeta: mesh.gearMeta ? cloneJsonSafe(mesh.gearMeta, `meshes[${mi}].gearMeta`, emitWarn) : undefined,
      sourceTag: mesh.sourceTag ? cloneJsonSafe(mesh.sourceTag, `meshes[${mi}].sourceTag`, emitWarn) : undefined,
      morphTargetNames: Array.isArray(mesh.morphTargetNames) ? cloneJsonSafe(mesh.morphTargetNames, `meshes[${mi}].morphTargetNames`, emitWarn) : undefined,
      morphWeights: mesh.morphWeights?.length ? Array.from(mesh.morphWeights) : undefined,
      groups: serializeGroups(mesh.groups, ensureMaterialIndex, emitWarn, `meshes[${mi}].groups`),
      userData: mesh.userData !== undefined ? cloneJsonSafe(mesh.userData, `meshes[${mi}].userData`, emitWarn) : undefined,
    };

    if (includeGeometry) {
      meshRec.positions = geomSlab.appendTyped(positions, 'f32');
      for (const [k, dt] of MESH_SLAB_ATTRS) {
        if (mesh[k]?.length) meshRec[k] = geomSlab.appendTyped(mesh[k], dt);
      }
      if (mesh.joints?.length) meshRec.joints = geomSlab.appendTyped(mesh.joints, typedArrayDtype(mesh.joints) ?? 'u16');
      if (indices?.length) {
        const iDtype = indices instanceof Uint16Array ? 'u16' : 'u32';
        meshRec.indices = geomSlab.appendTyped(indices, iDtype);
      }
      if (Array.isArray(mesh.morphTargets) && mesh.morphTargets.length) {
        meshRec.morphTargets = mesh.morphTargets.map((mt) => {
          const mtRec = { name: mt.name ?? null };
          if (mt.positions?.length) mtRec.positions = geomSlab.appendTyped(mt.positions, 'f32');
          if (mt.normals?.length) mtRec.normals = geomSlab.appendTyped(mt.normals, 'f32');
          if (mt.tangents?.length) mtRec.tangents = geomSlab.appendTyped(mt.tangents, 'f32');
          return mtRec;
        });
      }
    }
    meshesManifest.push(stripUndef(meshRec));

    const isTriMesh = (!mesh.topology || mesh.topology === 'triangle-list') && vertexCount >= 3;
    let triIndicesU32 = null;
    if (isTriMesh && (buildMeshlets || buildCwbvh)) {
      if (indices && indices.length >= 3) {
        triIndicesU32 = indices instanceof Uint32Array ? indices : new Uint32Array(indices);
      } else if (vertexCount >= 3) {
        const triLen = vertexCount - (vertexCount % 3);
        triIndicesU32 = new Uint32Array(triLen);
        for (let k = 0; k < triLen; k++) triIndicesU32[k] = k;
      }
    }

    // Build / pack CLOD meshlet DAG
    if (buildMeshlets && triIndicesU32 && triIndicesU32.length >= 3) {
      const pre = getPrebuiltForMesh(opts.clodAssets, mi, mesh) ?? mesh.clodAsset ?? null;
      const dag = pre ?? buildMeshletDagWasm(
        { positions, normals: mesh.normals ?? null, uvs: mesh.uvs ?? null, indices: triIndicesU32 },
        opts.meshletOptions ?? {},
      );
      meshletCount += dag.clusterCount | 0;
      meshletBackend = dag.backend ?? meshletBackend;
      const hasLodSpheres = Boolean(dag.lodSpheres && dag.lodSpheres.length === (dag.clusterCount | 0) * 4);
      clodManifest.push({
        meshIndex: mi,
        objectIds: meshObjectIds[mi],
        backend: dag.backend ?? 'js',
        header: meshletSlab.appendTyped(dag.header, 'f32'),
        quantVerts: meshletSlab.appendTyped(dag.quantVerts, 'u32'),
        meshletVerts: meshletSlab.appendTyped(dag.meshletVerts, 'u32'),
        meshletTris: meshletSlab.appendTyped(dag.meshletTris, 'u32'),
        descriptors: meshletSlab.appendTyped(dag.descriptors, 'u32'),
        bvhNodes: meshletSlab.appendTyped(dag.bvhNodes, 'u32'),
        ...(hasLodSpheres ? { lodSpheres: meshletSlab.appendTyped(dag.lodSpheres, 'f32') } : null),
      });
    }

    // Build / pack 8-wide CWBVH BLAS
    if (buildCwbvh && triIndicesU32 && triIndicesU32.length >= 3) {
      const pre = getPrebuiltForMesh(opts.cwbvhBlas, mi, mesh) ?? mesh.cwbvh ?? null;
      const blas = pre ?? buildCwbvhWasm({ positions, indices: triIndicesU32 }, opts.cwbvhOptions ?? {});
      cwbvhNodes += blas.nodeCount | 0;
      cwbvhBackend = blas.backend ?? cwbvhBackend;
      cwbvhManifest.push({
        meshIndex: mi,
        objectIds: meshObjectIds[mi],
        backend: blas.backend ?? 'js',
        header: cwbvhSlab.appendTyped(blas.header, 'f32'),
        nodes: cwbvhSlab.appendTyped(blas.nodes, 'u32'),
        triIndices: cwbvhSlab.appendTyped(blas.triIndices, 'u32'),
      });
    }
  }

  // 4. Objects with pre-solved world transforms (flat Float32Array matrix slab for O(1) hydrate)
  const solvedMatrices = new Float32Array(objects.length * 16);
  const objectsManifest = [];
  for (let i = 0; i < objects.length; i++) {
    const obj = objects[i];
    const tf = entryTransform(obj, `bakeSceneSnapshot("${obj.id ?? i}")`);
    solvedMatrices.set(tf.matrix, i * 16);
    // Detect skewed matrices that cannot be represented losslessly by TRS alone.
    let skewed = false;
    if (obj.transform?.matrix != null || obj.matrix != null) {
      const recon = mat4.fromTRS(tf.pos, tf.quat ? null : tf.rot, tf.scale, tf.quat);
      let mScale = 1;
      for (let k = 0; k < 11; k++) mScale = Math.max(mScale, Math.abs(tf.matrix[k]));
      for (let k = 0; k < 11; k++) {
        if (Math.abs(recon[k] - tf.matrix[k]) > 1e-4 * mScale) { skewed = true; break; }
      }
    }
    const objId = obj.id ?? `obj_${i}`;
    const { materialIndex: matIdx, materialIndices } = resolveMaterialBinding(obj.material, obj.materialIndex);
    const objRec = {
      id: objId,
      name: obj.name ?? objId,
      pickId: obj.pickId ?? (i + 1),
      meshIndex: objectMeshIndices[i],
      materialIndex: matIdx,
      materialIndices,
      groups: serializeGroups(obj.groups, ensureMaterialIndex, emitWarn, `objects["${objId}"].groups`),
      layer: obj.layer ?? 'opaque',
      layerMask: obj.layerMask != null ? (obj.layerMask >>> 0) : undefined,
      renderOrder: obj.renderOrder != null && Number.isFinite(obj.renderOrder) ? obj.renderOrder : undefined,
      castShadow: obj.castShadow !== false,
      receiveShadow: obj.receiveShadow !== false,
      visible: obj.visible !== false,
      pos: tf.pos,
      rot: tf.rot,
      scale: tf.scale,
      quat: tf.quat ?? undefined,
      skewed: skewed || undefined,
      sourceTag: obj.sourceTag ? cloneJsonSafe(obj.sourceTag, `objects["${objId}"].sourceTag`, emitWarn) : undefined,
      userData: obj.userData !== undefined ? cloneJsonSafe(obj.userData, `objects["${objId}"].userData`, emitWarn) : undefined,
      sharedPickId: obj.sharedPickId ? true : undefined,
      skinIndex: typeof obj.skinIndex === 'number' ? obj.skinIndex : undefined,
      nodeIndex: typeof obj.nodeIndex === 'number' ? obj.nodeIndex : undefined,
      sourceMeshIndex: typeof obj.meshIndex === 'number' ? obj.meshIndex : undefined,
      primitiveIndex: typeof obj.primitiveIndex === 'number' ? obj.primitiveIndex : undefined,
      isGround: obj.isGround ? true : undefined,
      floatingAllowed: obj.floatingAllowed ? true : undefined,
      collidable: obj.collidable === false ? false : undefined,
      allowOverlap: obj.allowOverlap ? true : undefined,
      ignorePinClearance: obj.ignorePinClearance ? true : undefined,
      morphWeights: obj.morphWeights?.length ? Array.from(obj.morphWeights) : undefined,
    };
    objectsManifest.push(stripUndef(objRec));
  }
  const objectMatricesSlice = objects.length > 0 ? geomSlab.appendTyped(solvedMatrices, 'f32') : null;

  // 5. Compact Scatter Layers
  const scatterManifest = [];
  for (let i = 0; i < scatterLayers.length; i++) {
    const sl = scatterLayers[i];
    if (!sl) continue;
    const slId = sl.id ?? `scatter_${i}`;
    if (!sl.records) {
      if ((sl.count ?? 0) > 0) emitWarn(`g4pack bake: scatterLayers["${slId}"] has count=${sl.count} without records and cannot be serialized; skipped.`);
      continue;
    }
    if (!(sl.records instanceof ArrayBuffer || ArrayBuffer.isView(sl.records))) {
      emitWarn(`g4pack bake: scatterLayers["${slId}"].records must be packed bytes from packCompactScatter(); skipped.`);
      continue;
    }
    const total = Math.floor(sl.records.byteLength / COMPACT_SCATTER_BYTES);
    let count = sl.count ?? total;
    if (!Number.isInteger(count) || count < 0 || count > total) {
      emitWarn(`g4pack bake: scatterLayers["${slId}"] says count = ${count} but holds ${total} records, so ${total} is written. Pass the number of packed records as count.`);
      count = total;
    }
    const { materialIndex: matIdx, materialIndices } = resolveMaterialBinding(sl.material, sl.materialIndex);
    const recSlice = scatterSlab.appendBytes(sl.records);
    let instanceTransforms;
    if (sl.instanceTransforms && typeof sl.instanceTransforms === 'object') {
      const it = {};
      for (const k of ['translations', 'rotations', 'scales']) {
        if (sl.instanceTransforms[k]?.length) it[k] = scatterSlab.appendTyped(sl.instanceTransforms[k], 'f32');
      }
      if (Object.keys(it).length > 0) instanceTransforms = it;
    }
    scatterManifest.push(stripUndef({
      id: slId,
      name: sl.name ?? slId,
      pickId: sl.pickId ?? undefined,
      meshIndex: scatterMeshIndices[i],
      materialIndex: matIdx,
      materialIndices,
      groups: serializeGroups(sl.groups, ensureMaterialIndex, emitWarn, `scatterLayers["${slId}"].groups`),
      layer: sl.layer ?? 'opaque',
      count,
      boundsRadius: sl.boundsRadius ?? 1,
      maxDistance: sl.maxDistance ?? 0,
      minDistance: sl.minDistance > 0 ? sl.minDistance : undefined,
      leafLighting: sl.leafLighting ? true : undefined,
      receiveSkyMap: sl.receiveSkyMap === false ? false : undefined,
      rangeFromOrigin: sl.rangeFromOrigin ? true : undefined,
      origin: sl.origin != null ? cloneJsonSafe(sl.origin, `scatterLayers["${slId}"].origin`, emitWarn) : undefined,
      layerMask: sl.layerMask != null ? (sl.layerMask >>> 0) : undefined,
      shadowLayerMask: sl.shadowLayerMask != null ? (sl.shadowLayerMask >>> 0) : undefined,
      renderOrder: sl.renderOrder != null && Number.isFinite(sl.renderOrder) ? sl.renderOrder : undefined,
      nodeIndex: typeof sl.nodeIndex === 'number' ? sl.nodeIndex : undefined,
      floatingAllowed: sl.floatingAllowed ? true : undefined,
      userData: sl.userData !== undefined ? cloneJsonSafe(sl.userData, `scatterLayers["${slId}"].userData`, emitWarn) : undefined,
      instanceTransforms,
      castShadow: sl.castShadow !== false,
      visible: sl.visible !== false,
      recordLayout: 'tint-bend-seed',
      records: recSlice,
    }));
  }

  // 6. Baked DDGI Probes
  const rawProbes = opts.bakedProbes ?? scene.bakedProbes ?? null;
  const probesManifest = [];
  let probeCount = 0;
  if (rawProbes) {
    const list = Array.isArray(rawProbes) ? rawProbes : [rawProbes];
    for (let i = 0; i < list.length; i++) {
      const vol = list[i];
      if (!vol || typeof vol !== 'object') continue;
      const packed = packProbeVolume(vol, probesSlab);
      if (packed.probeCounts?.length === 3) {
        probeCount += (packed.probeCounts[0] | 0) * (packed.probeCounts[1] | 0) * (packed.probeCounts[2] | 0);
      }
      probesManifest.push(packed);
    }
  }

  // 7. Skins & Animations
  const skins = scene.skins ?? extraSkins ?? null;
  const animations = scene.animations ?? extraAnimations ?? null;
  const { skins: skinsManifest, animations: animsManifest } = packSkinsAndAnims(skins, animations, animSlab);

  // 8. Decals (strip computed matrices so hydrate regenerates cleanly via addDecal)
  const rawDecals = Array.isArray(scene.decals) ? scene.decals : [];
  const decalsManifest = [];
  for (let i = 0; i < rawDecals.length; i++) {
    const d = rawDecals[i];
    if (!d || typeof d !== 'object') continue;
    const out = {};
    for (const k of Object.keys(d)) {
      if (k === 'matrix' || k === 'invMatrix' || isBadKey(k) || d[k] === undefined) continue;
      const v = d[k], p = `decals[${i}].${k}`;
      const safe = TEXTURE_SLOT_SET.has(k)
        ? serializeTexture(v, texSlab, texCache, texManifest, emitWarn, p)
        : cloneJsonSafe(v, p, emitWarn);
      if (safe !== undefined) out[k] = safe;
    }
    decalsManifest.push(out);
  }

  // 9. Assemble manifest + binary sections
  const environment = serializeEnvironment(scene.environment, texSlab, texCache, texManifest, emitWarn);
  const styleManifest = serializeStyle(scene.style, texSlab, texCache, texManifest, emitWarn);
  const sceneUserData = scene.userData !== undefined ? cloneJsonSafe(scene.userData, 'scene.userData', emitWarn) : undefined;
  const manifest = {
    format: 'gelatin.g4pack.v1',
    version: G4PACK_VERSION,
    sourceKind,
    includeGeometry,
    environment,
    camera: scene.camera ? cloneJsonSafe(scene.camera, 'camera', emitWarn) : null,
    style: styleManifest,
    userData: sceneUserData,
    giVolumes: Array.isArray(scene.giVolumes) && scene.giVolumes.length ? cloneJsonSafe(scene.giVolumes, 'giVolumes', emitWarn) : [],
    decals: decalsManifest,
    lights: serializeLights(scene.lights, texSlab, texCache, texManifest, emitWarn),
    areaLights: Array.isArray(scene.areaLights) && scene.areaLights.length ? cloneJsonSafe(scene.areaLights, 'areaLights', emitWarn) : [],
    materials: materialsManifest,
    textures: texManifest,
    meshes: meshesManifest,
    objects: objectsManifest,
    objectMatrices: objectMatricesSlice,
    scatterLayers: scatterManifest,
    scatterSkyMap: (() => {
      const ssm = opts.scatterSkyMap ?? scene.scatterSkyMap ?? null;
      if (!ssm || !ssm.data?.length || !(ssm.width > 0) || !(ssm.height > 0) || !ssm.bounds || ssm.bounds.length < 4) return undefined;
      const bytes = ssm.data instanceof Uint8Array ? ssm.data : Uint8Array.from(ssm.data);
      return {
        width: ssm.width | 0,
        height: ssm.height | 0,
        bounds: [Number(ssm.bounds[0]), Number(ssm.bounds[1]), Number(ssm.bounds[2]), Number(ssm.bounds[3])],
        strength: Number.isFinite(Number(ssm.strength)) ? Math.max(0, Math.min(1, Number(ssm.strength))) : 1,
        data: scatterSlab.appendBytes(bytes),
      };
    })(),
    clodAssets: clodManifest,
    cwbvhBlas: cwbvhManifest,
    bakedProbes: probesManifest,
    skins: skinsManifest,
    animations: animsManifest,
  };
  if (manifest.style === undefined) delete manifest.style;
  if (manifest.userData === undefined) delete manifest.userData;
  if (manifest.scatterSkyMap === undefined) delete manifest.scatterSkyMap;

  const sections = [];
  let flags = 0;

  sections.push({ kind: G4PACK_SECTION.MANIFEST, bytes: encodeUtf8(JSON.stringify(manifest)) });

  const geomBytes = geomSlab.finish();
  if (geomBytes.byteLength > 0) {
    sections.push({ kind: G4PACK_SECTION.GEOM_SLAB, bytes: geomBytes });
  }
  const meshletBytes = meshletSlab.finish();
  if (meshletBytes.byteLength > 0) {
    flags |= G4PACK_FLAGS.MESHLETS;
    sections.push({ kind: G4PACK_SECTION.MESHLET_SLAB, bytes: meshletBytes });
  }
  const cwbvhBytes = cwbvhSlab.finish();
  if (cwbvhBytes.byteLength > 0) {
    flags |= G4PACK_FLAGS.CWBVH;
    sections.push({ kind: G4PACK_SECTION.CWBVH_SLAB, bytes: cwbvhBytes });
  }
  const texBytes = texSlab.finish();
  if (texBytes.byteLength > 0) {
    sections.push({ kind: G4PACK_SECTION.TEXTURE_SLAB, bytes: texBytes });
  }
  const probesBytes = probesSlab.finish();
  if (probesBytes.byteLength > 0) {
    flags |= G4PACK_FLAGS.PROBES;
    sections.push({ kind: G4PACK_SECTION.PROBES_SLAB, bytes: probesBytes });
  }
  const scatterBytes = scatterSlab.finish();
  if (scatterManifest.length > 0 || scatterBytes.byteLength > 0) { // layers without a record point into it as well
    sections.push({ kind: G4PACK_SECTION.SCATTER_SLAB, bytes: scatterBytes });
  }
  const animBytes = animSlab.finish();
  if (animBytes.byteLength > 0) {
    sections.push({ kind: G4PACK_SECTION.ANIM_SLAB, bytes: animBytes });
  }
  if (includeIr) {
    flags |= G4PACK_FLAGS.HAS_IR;
    sections.push({ kind: G4PACK_SECTION.IR_JSON, bytes: encodeUtf8(JSON.stringify(irDoc)) });
  }
  const rawBakedLighting = opts.bakedLighting ?? scene.bakedLighting ?? null;
  const hasMeshMasks = objects.some((o) => o?.mesh?.surfaceMasks?.length > 0);
  if (rawBakedLighting || hasMeshMasks) {
    const { encodeBakedLightingSection, packSurfaceMasksU8 } = await import('./baked-light-codec.mjs');
    let payload = rawBakedLighting;
    if (hasMeshMasks) {
      const merged = rawBakedLighting?.entries ? rawBakedLighting.entries.map((e) => ({ ...e })) : [];
      const byObjIdx = new Map();
      const byObjId = new Map();
      for (let i = 0; i < merged.length; i++) {
        if (Number.isInteger(merged[i].objectIndex) && merged[i].objectIndex >= 0) byObjIdx.set(merged[i].objectIndex, merged[i]);
        if (merged[i].objectId) byObjId.set(merged[i].objectId, merged[i]);
      }
      for (let i = 0; i < objects.length; i++) {
        const obj = objects[i], m = obj?.mesh;
        if (!m?.surfaceMasks?.length) continue;
        const vc = m.vertexCount ?? Math.floor((m.positions?.length ?? 0) / 3);
        const packedMasks = packSurfaceMasksU8(m.surfaceMasks, vc);
        if (!packedMasks) continue;
        const existing = byObjIdx.get(i) ?? (obj.id ? byObjId.get(obj.id) : null);
        if (existing && existing.vertexCount === vc) {
          existing.vertexMasks ??= packedMasks;
        } else {
          merged.push({
            objectId: String(obj.id ?? `obj_${i}`),
            objectIndex: i,
            meshIndex: objectMeshIndices[i] >= 0 ? objectMeshIndices[i] : -1,
            vertexCount: vc,
            vertexMasks: packedMasks,
          });
        }
      }
      payload = rawBakedLighting ? { ...rawBakedLighting, entries: merged } : { version: 1, flags: 2, entries: merged };
    }
    const bakedLightingBytes = encodeBakedLightingSection(payload, objectMeshIndices, objects);
    if (bakedLightingBytes.byteLength > 0) {
      flags |= G4PACK_FLAGS.BAKED_LIGHTING;
      sections.push({ kind: G4PACK_SECTION.BAKED_LIGHTING, bytes: bakedLightingBytes });
    }
  }

  const packed = await encodeG4Pack(sections, {
    flags,
    compress: opts.compress ?? G4PACK_COMPRESSION.NONE,
    level: opts.level,
    preferWebStreams: opts.preferWebStreams,
  });

  const buildMs = nowMs() - t0;
  const compressionRatio = packed.compressedBytes > 0 ? packed.rawBytes / packed.compressedBytes : 1;

  return {
    bytes: packed.bytes,
    manifest: {
      ...manifest,
      includeGeometry,
      contentHash: packed.contentHash,
      sections: packed.sections,
    },
    warnings,
    stats: {
      rawBytes: packed.rawBytes,
      compressedBytes: packed.compressedBytes,
      compressionRatio: Number(compressionRatio.toFixed(3)),
      buildMs: Number(buildMs.toFixed(2)),
      meshCount: uniqueMeshes.length,
      objectCount: objects.length,
      materialCount: materialsManifest.length,
      textureCount: texManifest.length,
      meshletCount,
      cwbvhNodes,
      probeCount,
      backend: { meshlet: meshletBackend, cwbvh: cwbvhBackend },
    },
  };
}
