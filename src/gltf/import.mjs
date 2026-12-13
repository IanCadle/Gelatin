// glTF 2.0 / GLB import: materials, meshes, nodes, skins and clips, as a ready-to-render scene.

import { computeBounds, createScene, mat4, packCompactScatter, quatNormalize, warnUnknownKeys } from '../core/index.mjs';
import { computeSurfaceDerivatives, computeTriplanarUVs } from '../geom/derivatives.mjs';
import { createAnimationClip } from '../anim/index.mjs';
import { invertOrNull, isNearIdentityMatrix, parentFirstOrder } from '../anim/math.mjs';
import { KTX2_SUPERCOMPRESSION, isKTX2, parseKTX2, parseKTX2Sync, toUint8View } from './ktx2.mjs';
import {
  PRIMITIVE_MODES, createAccessorReader, decodeDataUri, deriveBaseUrl, detectImageMimeType, extractGLB, fetchExternalResourceBytes,
  isGLBBytes, isJsonGltfBytes, isNodeRuntime, resolveGltfBuffers, textDecoder, toUint16Attr, toUint32Attr,
} from './read.mjs';

const SUPPORTED_EXTENSIONS = Object.freeze([
  'KHR_mesh_quantization',
  'EXT_meshopt_compression',
  'KHR_texture_basisu',
  'EXT_texture_webp',
  'EXT_texture_avif',
  'KHR_materials_transmission',
  'KHR_materials_ior',
  'KHR_materials_clearcoat',
  'KHR_materials_volume',
  'KHR_materials_emissive_strength',
  'KHR_materials_unlit',
  'KHR_materials_anisotropy',
  'KHR_materials_dispersion',
  'KHR_materials_pbrSpecularGlossiness',
  'KHR_lights_punctual',
  'EXT_mesh_gpu_instancing',
  'KHR_texture_transform',
]);

const LOAD_OPTIONS = new Set(['buffers', 'baseUrl', 'computeDerivatives', 'environment', 'ktx2Transcoder', 'dracoDecoder', 'ignoreUnsupportedExtensions', 'maxDecodedBytes']);

const SUPPORTED_EXT_SET = new Set(SUPPORTED_EXTENSIONS);

function convertIndicesForMode(rawIndices, vertexCount, mode) {
  const m = mode ?? PRIMITIVE_MODES.TRIANGLES;
  if (m === PRIMITIVE_MODES.TRIANGLES) {
    const list = rawIndices ?? Uint32Array.from({ length: vertexCount }, (_, i) => i);
    // One or two indices left at the end make no triangle.
    return { indices: list.length % 3 ? list.slice(0, list.length - (list.length % 3)) : list, topology: 'triangle-list', isTriangle: true };
  }
  const srcCount = rawIndices ? rawIndices.length : vertexCount;
  const idxAt = (k) => (rawIndices ? rawIndices[k] : k);

  if (m === PRIMITIVE_MODES.TRIANGLE_STRIP) {
    if (srcCount < 3) return { indices: new Uint32Array(0), topology: 'triangle-list', isTriangle: true };
    const out = new Uint32Array((srcCount - 2) * 3);
    let w = 0;
    for (let i = 0; i < srcCount - 2; i++) {
      if ((i & 1) === 0) {
        out[w++] = idxAt(i);
        out[w++] = idxAt(i + 1);
        out[w++] = idxAt(i + 2);
      } else {
        out[w++] = idxAt(i + 1);
        out[w++] = idxAt(i);
        out[w++] = idxAt(i + 2);
      }
    }
    return { indices: out, topology: 'triangle-list', isTriangle: true };
  }
  if (m === PRIMITIVE_MODES.TRIANGLE_FAN) {
    if (srcCount < 3) return { indices: new Uint32Array(0), topology: 'triangle-list', isTriangle: true };
    const out = new Uint32Array((srcCount - 2) * 3);
    const root = idxAt(0);
    let w = 0;
    for (let i = 1; i < srcCount - 1; i++) {
      out[w++] = root;
      out[w++] = idxAt(i);
      out[w++] = idxAt(i + 1);
    }
    return { indices: out, topology: 'triangle-list', isTriangle: true };
  }
  if (m === PRIMITIVE_MODES.POINTS) {
    if (rawIndices) return { indices: rawIndices, topology: 'point-list', isTriangle: false };
    const seq = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) seq[i] = i;
    return { indices: seq, topology: 'point-list', isTriangle: false };
  }
  if (m === PRIMITIVE_MODES.LINES) {
    if (rawIndices) return { indices: rawIndices, topology: 'line-list', isTriangle: false };
    const seq = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) seq[i] = i;
    return { indices: seq, topology: 'line-list', isTriangle: false };
  }
  if (m === PRIMITIVE_MODES.LINE_LOOP) {
    if (srcCount < 2) return { indices: new Uint32Array(0), topology: 'line-list', isTriangle: false };
    const out = new Uint32Array(srcCount * 2);
    for (let i = 0; i < srcCount; i++) {
      out[i * 2] = idxAt(i);
      out[i * 2 + 1] = idxAt((i + 1) % srcCount);
    }
    return { indices: out, topology: 'line-list', isTriangle: false };
  }
  if (m === PRIMITIVE_MODES.LINE_STRIP) {
    if (rawIndices) return { indices: rawIndices, topology: 'line-strip', isTriangle: false };
    const seq = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) seq[i] = i;
    return { indices: seq, topology: 'line-strip', isTriangle: false };
  }
  return null;
}

// Compute flat face normals per glTF 2.0 section 3.7.2.1 when NORMAL is omitted.
// Preserves original vertex/index layout when all faces sharing a vertex have the same normal
// (e.g. coplanar quads/strips); un-indexes only when shared vertices have conflicting face normals.
function generateFlatNormals(positions, indices, extraAttrs, morphTargets, spend) {
  const vertexCount = (positions.length / 3) | 0;
  const triCount = (indices.length / 3) | 0;
  const faceNormals = new Float32Array(triCount * 3);
  const faceValid = new Uint8Array(triCount);
  const vertNormal = new Float32Array(vertexCount * 3);
  const vertHasNormal = new Uint8Array(vertexCount);
  let needsUnindex = false;

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3];
    const i1 = indices[t * 3 + 1];
    const i2 = indices[t * 3 + 2];
    const p0 = i0 * 3, p1 = i1 * 3, p2 = i2 * 3;
    const e1x = positions[p1] - positions[p0];
    const e1y = positions[p1 + 1] - positions[p0 + 1];
    const e1z = positions[p1 + 2] - positions[p0 + 2];
    const e2x = positions[p2] - positions[p0];
    const e2y = positions[p2 + 1] - positions[p0 + 1];
    const e2z = positions[p2 + 2] - positions[p0 + 2];
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(cx, cy, cz);
    if (len > 0) {
      const inv = 1 / len;
      const nx = cx * inv, ny = cy * inv, nz = cz * inv;
      faceNormals[t * 3] = nx;
      faceNormals[t * 3 + 1] = ny;
      faceNormals[t * 3 + 2] = nz;
      faceValid[t] = 1;
      for (let c = 0; c < 3; c++) {
        const vi = indices[t * 3 + c];
        if (!vertHasNormal[vi]) {
          vertHasNormal[vi] = 1;
          vertNormal[vi * 3] = nx;
          vertNormal[vi * 3 + 1] = ny;
          vertNormal[vi * 3 + 2] = nz;
        } else if (!needsUnindex) {
          const dot = vertNormal[vi * 3] * nx + vertNormal[vi * 3 + 1] * ny + vertNormal[vi * 3 + 2] * nz;
          if (dot < 0.9999) needsUnindex = true;
        }
      }
    } else {
      faceNormals[t * 3] = 0;
      faceNormals[t * 3 + 1] = 1;
      faceNormals[t * 3 + 2] = 0;
    }
  }

  if (!needsUnindex) {
    for (let v = 0; v < vertexCount; v++) {
      if (!vertHasNormal[v]) {
        vertNormal[v * 3] = 0;
        vertNormal[v * 3 + 1] = 1;
        vertNormal[v * 3 + 2] = 0;
      }
    }
    return { positions, normals: vertNormal, indices, extraAttrs, morphTargets };
  }

  const newVertCount = triCount * 3;
  const floatsPerVertex = 24 + (morphTargets?.length ?? 0) * 9; // all attributes, at most
  spend(newVertCount * floatsPerVertex * 4, 'Giving every face of a mesh without normals its own vertices');
  const remapFloat = (arr, stride) => {
    if (!arr) return null;
    const out = new Float32Array(newVertCount * stride);
    for (let i = 0; i < newVertCount; i++) {
      const s = indices[i] * stride;
      const d = i * stride;
      for (let k = 0; k < stride; k++) out[d + k] = arr[s + k];
    }
    return out;
  };
  const remapU16 = (arr, stride) => {
    if (!arr) return null;
    const out = new Uint16Array(newVertCount * stride);
    for (let i = 0; i < newVertCount; i++) {
      const s = indices[i] * stride;
      const d = i * stride;
      for (let k = 0; k < stride; k++) out[d + k] = arr[s + k];
    }
    return out;
  };

  const newPositions = remapFloat(positions, 3);
  const newNormals = new Float32Array(newVertCount * 3);
  const newIndices = new Uint32Array(newVertCount);
  for (let t = 0; t < triCount; t++) {
    const nx = faceNormals[t * 3], ny = faceNormals[t * 3 + 1], nz = faceNormals[t * 3 + 2];
    for (let c = 0; c < 3; c++) {
      const vi = t * 3 + c;
      newIndices[vi] = vi;
      newNormals[vi * 3] = nx;
      newNormals[vi * 3 + 1] = ny;
      newNormals[vi * 3 + 2] = nz;
    }
  }

  const colorStride = extraAttrs.colorsIn && vertexCount > 0
    ? Math.max(3, Math.round(extraAttrs.colorsIn.length / vertexCount))
    : 4;
  const newExtra = {
    uvsIn: remapFloat(extraAttrs.uvsIn, 2),
    uvs1In: remapFloat(extraAttrs.uvs1In, 2),
    tangentsIn: remapFloat(extraAttrs.tangentsIn, 4),
    jointsIn: remapU16(extraAttrs.jointsIn, 4),
    weightsIn: remapFloat(extraAttrs.weightsIn, 4),
    colorsIn: remapFloat(extraAttrs.colorsIn, colorStride),
  };

  const newTargets = morphTargets
    ? morphTargets.map((t) => ({
      positionDeltas: remapFloat(t.positionDeltas, 3),
      normalDeltas: remapFloat(t.normalDeltas, 3),
      ...(t.tangentDeltas ? { tangentDeltas: remapFloat(t.tangentDeltas, 3) } : {}),
    }))
    : null;

  return { positions: newPositions, normals: newNormals, indices: newIndices, extraAttrs: newExtra, morphTargets: newTargets };
}

// What one scene object costs against the decoded size limit: a few bytes of JSON can ask for millions.
const OBJECT_BYTES = 1024;

/** Material extensions whose factors have a place on a Gelatin material. */
export const HANDLED_MATERIAL_EXTS = new Set([
  'KHR_materials_transmission',
  'KHR_materials_ior',
  'KHR_materials_clearcoat',
  'KHR_materials_volume',
  'KHR_materials_emissive_strength',
  'KHR_materials_unlit',
  'KHR_materials_anisotropy',
  'KHR_materials_dispersion',
  'KHR_materials_pbrSpecularGlossiness',
]);

// A material has one texture transform and one wrap mode, taken from the first of these it has.
const DRAWN_TEXTURES = ['baseColorTexture', 'metallicRoughnessTexture', 'normalTexture', 'occlusionTexture', 'emissiveTexture', 'transmissionTexture'];
const WRAP_REPEAT = 10497;

function parseMaterial(glMat, idx, textures, warnOnce) {
  const pbr = glMat.pbrMetallicRoughness ?? {};
  const ext = glMat.extensions ?? {};
  const specGloss = ext.KHR_materials_pbrSpecularGlossiness;
  const transmission = ext.KHR_materials_transmission;
  const volume = ext.KHR_materials_volume;
  const clearcoat = ext.KHR_materials_clearcoat;
  const aniso = ext.KHR_materials_anisotropy;
  const id = glMat.name || `material_${idx}`;

  const baseColor = numberList(specGloss?.diffuseFactor ?? pbr.baseColorFactor ?? [1, 1, 1, 1], 4, `Material "${id}" base colour`);
  const alphaMode = glMat.alphaMode ?? 'OPAQUE';
  const mat = {
    id,
    name: id,
    color: baseColor.slice(0, 3),
    opacity: alphaMode === 'OPAQUE' ? 1 : baseColor[3] ?? 1,
    metallic: specGloss ? 0 : pbr.metallicFactor ?? 1,
    roughness: specGloss ? 1 - (specGloss.glossinessFactor ?? 1) : pbr.roughnessFactor ?? 1,
    emissive: [...numberList(glMat.emissiveFactor ?? [0, 0, 0], 3, `Material "${id}" emissiveFactor`)],
    emissiveIntensity: ext.KHR_materials_emissive_strength?.emissiveStrength ?? 1,
    alphaMode,
    alphaCutoff: alphaMode === 'MASK' ? glMat.alphaCutoff ?? 0.5 : 0,
    doubleSided: Boolean(glMat.doubleSided),
    transmission: transmission?.transmissionFactor ?? 0,
    ior: ext.KHR_materials_ior?.ior ?? 1.5,
    clearcoat: clearcoat?.clearcoatFactor ?? 0,
    clearcoatRoughness: clearcoat?.clearcoatRoughnessFactor ?? 0,
  };
  if (ext.KHR_materials_unlit) mat.unlit = true;
  if (aniso) {
    mat.anisotropy = aniso.anisotropyStrength ?? 0;
    mat.anisoAngle = aniso.anisotropyRotation ?? 0;
  }
  if (transmission || volume) {
    // Without a volume glTF glass is thin and clear, where a Gelatin material would get a default tint.
    const distance = volume?.attenuationDistance;
    mat.thickness = volume?.thicknessFactor ?? 0;
    mat.absorption = (volume?.attenuationColor ?? [1, 1, 1]).map((c) => (distance > 0 && c < 1 ? -Math.log(Math.max(c, 1e-6)) / distance : 0));
    mat.dispersion = ext.KHR_materials_dispersion?.dispersion ?? 0;
  }

  const sources = {
    ...glMat,
    baseColorTexture: specGloss?.diffuseTexture ?? pbr.baseColorTexture,
    metallicRoughnessTexture: specGloss ? null : pbr.metallicRoughnessTexture,
    transmissionTexture: transmission?.transmissionTexture,
  };
  let first = null;
  for (const slot of DRAWN_TEXTURES) {
    const ref = sources[slot];
    if (ref?.index === undefined) continue;
    const tex = textures[ref.index];
    if (!tex) warnOnce(`missing_texture_${ref.index}`, `Material "${id}" uses texture[${ref.index}], which is not in the file.`);
    const xf = ref.extensions?.KHR_texture_transform;
    const texCoord = xf?.texCoord ?? ref.texCoord ?? 0;
    if (texCoord > 1) {
      warnOnce('texcoord_high', `Material "${id}" uses texture coordinate set ${texCoord}; only sets 0 (mesh.uvs) and 1 (mesh.uvs1) are kept.`);
    }

    mat[slot] = {
      index: ref.index,
      texCoord,
      ...(ref.scale !== undefined ? { scale: ref.scale } : {}),
      ...(ref.strength !== undefined ? { strength: ref.strength } : {}),
      ...(tex ? { textureName: tex.name, mimeType: tex.mimeType } : {}),
    };

    const uvTransform = { offset: [...(xf?.offset ?? [0, 0])], scale: [...(xf?.scale ?? [1, 1])], rotation: xf?.rotation ?? 0 };
    const wrap = [tex?.sampler?.wrapS ?? WRAP_REPEAT, tex?.sampler?.wrapT ?? WRAP_REPEAT];
    const placed = JSON.stringify(uvTransform);
    if (!first) {
      first = { slot, placed, wrap };
      const { offset, scale, rotation } = uvTransform;
      if (offset[0] !== 0 || offset[1] !== 0) mat.uvOffset = offset;
      if (scale[0] !== 1 || scale[1] !== 1) mat.uvScale = scale;
      if (rotation !== 0) mat.uvRotation = rotation;
      if (wrap[0] !== WRAP_REPEAT) mat.wrapS = wrap[0];
      if (wrap[1] !== WRAP_REPEAT) mat.wrapT = wrap[1];
      continue;
    }
    if (placed !== first.placed) {
      mat[slot].uvTransform = uvTransform;
      warnOnce(`uv_transform_${idx}`, `Material "${id}" places ${slot} differently from ${first.slot}. A material has one texture transform, so it is drawn with that of ${first.slot}; its own is kept as ${slot}.uvTransform for export.`);
    }
    if (`${wrap}` !== `${first.wrap}`) {
      warnOnce(`wrap_${idx}`, `Material "${id}" wraps ${slot} differently from ${first.slot}. A material has one wrap mode, so it is drawn with that of ${first.slot}.`);
    }
  }
  if (specGloss?.specularGlossinessTexture) {
    warnOnce('specgloss_tex', `Material "${id}" uses a specular-glossiness texture, which is not drawn; its factors are converted to metallic-roughness.`);
  }

  // What nothing draws stays in glTF form: whole unknown extensions, and the extra textures of known ones.
  for (const [name, raw] of Object.entries(ext)) {
    const value = raw ?? {};
    const known = HANDLED_MATERIAL_EXTS.has(name);
    const rest = known
      ? Object.fromEntries(Object.entries(value).filter(([k]) => k.endsWith('Texture') && !(k in mat) && !name.endsWith('SpecularGlossiness')))
      : value;
    if (known && Object.keys(rest).length === 0) continue;
    (mat.extensions ??= {})[name] = rest;
    warnOnce(`mat_ext_${name}`, known
      ? `Material "${id}" uses ${Object.keys(rest).join(', ')} of ${name}, which is not drawn; it is kept in material.extensions.`
      : `Material extension "${name}" is not drawn; it is kept in material.extensions.`);
  }
  return mat;
}

function checkFinite(values, what) {
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) throw new Error(`${what} has a non-finite number (${values[i]}) at index ${i}`);
  }
}

// `length` numbers of the file's JSON, or any number of them when it is null.
function numberList(values, length, what) {
  if (!Array.isArray(values) || (length !== null && values.length !== length) || !values.every((v) => Number.isFinite(v) && Number.isFinite(Math.fround(v)))) {
    throw new Error(`${what} must be a list of ${length === null ? '' : `${length} `}finite numbers, got ${JSON.stringify(values)?.slice(0, 80)}`);
  }
  return values;
}

const JSON_LISTS = ['accessors', 'animations', 'buffers', 'bufferViews', 'cameras', 'images', 'materials', 'meshes', 'nodes', 'samplers', 'scenes', 'skins', 'textures'];

function checkLists(owner, keys, what) {
  for (const key of keys) {
    const list = owner[key];
    if (list === undefined) continue;
    const bad = Array.isArray(list) ? list.findIndex((x) => !x || typeof x !== 'object') : -2;
    if (bad !== -1) throw new Error(`${what} "${key}" must be a list of objects${bad < 0 ? '' : `, but entry ${bad} is ${JSON.stringify(list[bad])}`}`);
  }
}

function toFloat32Attr(v) {
  if (!v) return null;
  return v instanceof Float32Array ? v : new Float32Array(v);
}

/**
 * Parse a glTF 2.0 JSON document + resolved binary buffers into Gelatin 4 meshes,
 * materials, textures, nodes, skins, animations, scatter layers, and a ready-to-render `scene`.
 *
 * @param {object} json - Parsed glTF 2.0 JSON object
 * @param {Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView} [binBuffers=[]]
 * @param {object} [opts={}]
 */
export function parseGLTF(json, binBuffers = [], opts = {}) {
  return finishKtx2Images(buildAsset(json, binBuffers, opts));
}

// `preloaded` holds what loadGLTF() had to wait for: { images: Map(index -> { bytes, mimeType }), draco: Map(key -> primitive) }.
function buildAsset(json, binBuffers, opts, preloaded = {}) {
  if (!json || typeof json !== 'object') {
    throw new Error('parseGLTF requires a valid glTF 2.0 JSON object');
  }
  const versionStr = String(json.asset?.version ?? '');
  if (versionStr && !versionStr.startsWith('2.')) {
    throw new Error(`Unsupported glTF asset version "${versionStr}" (expected 2.x)`);
  }
  warnUnknownKeys(opts, LOAD_OPTIONS, 'loadGLB options');
  checkLists(json, JSON_LISTS, 'glTF');
  json.meshes?.forEach((m, i) => checkLists(m, ['primitives'], `glTF mesh[${i}]`));
  json.animations?.forEach((a, i) => checkLists(a, ['channels', 'samplers'], `glTF animation[${i}]`));

  const warnings = [];
  const warnedKeys = new Set();
  function warnOnce(key, msg) {
    if (warnedKeys.has(key)) return;
    warnedKeys.add(key);
    warnings.push(msg);
    console.warn(`[Gelatin4/gltf] ${msg}`);
  }

  const extensionsUsed = Array.isArray(json.extensionsUsed) ? [...json.extensionsUsed] : [];
  const extensionsRequired = Array.isArray(json.extensionsRequired) ? [...json.extensionsRequired] : [];
  let warnedDraco = false;
  for (const extName of extensionsRequired) {
    if (SUPPORTED_EXT_SET.has(extName)) continue;
    if (extName === 'KHR_draco_mesh_compression') {
      if (typeof opts.dracoDecoder !== 'function') {
        warnOnce('draco_required', 'glTF requires KHR_draco_mesh_compression; pass opts.dracoDecoder to decode compressed primitives.');
        warnedDraco = true;
      }
      continue;
    }
    if (!opts.ignoreUnsupportedExtensions) {
      throw new Error(`Unsupported required glTF extension: ${extName}`);
    }
  }
  for (const extName of extensionsUsed) {
    if (SUPPORTED_EXT_SET.has(extName) || extName === 'KHR_draco_mesh_compression') continue;
    warnOnce(`ext_used_${extName}`, `glTF uses unsupported extension "${extName}"; related features may be ignored or approximated.`);
  }

  // 1. Resolve buffers
  const resolvedBuffers = resolveGltfBuffers(json, binBuffers, opts);
  const reader = createAccessorReader(json, resolvedBuffers, opts.maxDecodedBytes);

  // 2. Extract embedded & pre-resolved external images & textures (KTX2, WebP, AVIF, PNG, JPEG)
  const images = (json.images ?? []).map((img, i) => {
    let bytes = null;
    let mimeType = img.mimeType ?? null;
    let uri = img.uri ?? null;

    if (img.bufferView !== undefined) {
      const slice = reader.getBufferViewSlice(img.bufferView);
      reader.spend(slice.bytes.byteLength, `Image[${i}]`);
      bytes = slice.bytes.slice();
    } else if (typeof img.uri === 'string' && img.uri.startsWith('data:')) {
      const decoded = decodeDataUri(img.uri);
      bytes = decoded.bytes;
      if (!mimeType) mimeType = decoded.mimeType;
    } else if (preloaded.images?.has(i)) {
      const extImg = preloaded.images.get(i);
      bytes = extImg.bytes;
      if (!mimeType && extImg.mimeType) mimeType = extImg.mimeType;
    }

    mimeType = mimeType || detectImageMimeType(bytes, uri, 'application/octet-stream');

    const entry = {
      index: i,
      name: img.name ?? `image_${i}`,
      mimeType,
      bytes,
      uri,
    };

    if (!bytes) {
      warnOnce(
        `missing_image_${i}`,
        `Image[${i}] (${uri ?? entry.name}) has no bytes; pass opts.baseUrl or load via loadGLB(url) to fetch external images.`,
      );
    } else if (mimeType === 'image/ktx2' || isKTX2(bytes)) {
      entry.mimeType = 'image/ktx2';
      const ktx2 = parseKTX2Sync(bytes);
      entry.width = ktx2.width;
      entry.height = ktx2.height;
      entry.srgb = ktx2.srgb;
      entry.ktx2 = ktx2;
      if (ktx2.rgba) entry.rgba = ktx2.rgba;
    }

    return entry;
  });

  const glTextures = json.textures ?? [];
  const samplers = json.samplers ?? [];
  const attachImageFields = (target, img) => {
    if (!img) return target;
    if (img.width) target.width = img.width;
    if (img.height) target.height = img.height;
    if (img.rgba) target.rgba = img.rgba;
    if (img.srgb !== undefined) target.srgb = img.srgb;
    if (img.ktx2) target.ktx2 = img.ktx2;
    return target;
  };

  let textures;
  if (glTextures.length > 0) {
    textures = glTextures.map((tex, ti) => {
      // Support KHR_texture_basisu, EXT_texture_webp, EXT_texture_avif, and standard source
      const sourceIdx =
        tex.extensions?.KHR_texture_basisu?.source ??
        tex.extensions?.EXT_texture_webp?.source ??
        tex.extensions?.EXT_texture_avif?.source ??
        tex.source;
      const img = sourceIdx !== undefined ? (images[sourceIdx] ?? null) : null;
      return attachImageFields({
        index: ti,
        name: tex.name ?? img?.name ?? `texture_${ti}`,
        mimeType: img?.mimeType ?? 'application/octet-stream',
        bytes: img?.bytes ?? null,
        uri: img?.uri ?? null,
        imageIndex: sourceIdx ?? null,
        sampler: tex.sampler !== undefined ? (samplers[tex.sampler] ?? null) : null,
      }, img);
    });
  } else {
    textures = images.map((img, i) => attachImageFields({
      index: i,
      name: img.name,
      mimeType: img.mimeType,
      bytes: img.bytes,
      uri: img.uri,
      imageIndex: i,
      sampler: null,
    }, img));
  }

  // 3. Parse PBR Metallic-Roughness materials (+ KHR extensions)
  const materials = (json.materials ?? []).map((m, i) => parseMaterial(m, i, textures, warnOnce));

  let defaultMaterialIndex = null;
  function getDefaultMaterialIndex() {
    defaultMaterialIndex ??= materials.push(parseMaterial({ name: 'gltf_default' }, materials.length, textures, warnOnce)) - 1;
    return defaultMaterialIndex;
  }

  // 4. Parse meshes & primitives
  const meshes = (json.meshes ?? []).map((glMesh, mi) => {
    const meshName = glMesh.name ?? `mesh_${mi}`;
    const defaultWeights = glMesh.weights ? Float32Array.from(numberList(glMesh.weights, null, `glTF mesh[${mi}] weights`)) : null;
    const primitives = [];

    for (let pi = 0; pi < (glMesh.primitives ?? []).length; pi++) {
      const prim = glMesh.primitives[pi];
      const where = `glTF mesh[${mi}] ("${meshName}") primitive[${pi}]`;
      const mode = prim.mode ?? PRIMITIVE_MODES.TRIANGLES;

      const attrs = prim.attributes ?? {};
      const dracoExt = prim.extensions?.KHR_draco_mesh_compression ?? null;

      let positions = null;
      let rawIndices = null;
      let normalsIn = null;
      let uvsIn = null;
      let uvs1In = null;
      let tangentsIn = null;
      let jointsIn = null;
      let weightsIn = null;
      let colorsIn = null;

      if (dracoExt) {
        const dracoKey = `${mi}:${pi}`;
        let decoded = preloaded.draco?.get(dracoKey) ?? null;
        if (!decoded && typeof opts.dracoDecoder === 'function') {
          const slice = reader.getBufferViewSlice(dracoExt.bufferView);
          const maybeRes = opts.dracoDecoder(slice.bytes, dracoExt, prim, json);
          if (maybeRes && typeof maybeRes.then === 'function') {
            throw new Error('Async opts.dracoDecoder requires loadGLB() or loadGLTF() (not synchronous parseGLB/parseGLTF)');
          }
          decoded = maybeRes;
        }
        if (!decoded) {
          if (!warnedDraco) {
            warnOnce('draco_skip', 'Skipping primitive using KHR_draco_mesh_compression (pass opts.dracoDecoder to decode).');
            warnedDraco = true;
          }
          continue;
        }
        const da = decoded.attributes ?? decoded;
        positions = toFloat32Attr(da.POSITION ?? decoded.positions);
        if (!positions) continue;
        rawIndices = toUint32Attr(decoded.indices);
        normalsIn = toFloat32Attr(da.NORMAL ?? decoded.normals);
        uvsIn = toFloat32Attr(da.TEXCOORD_0 ?? decoded.uvs);
        uvs1In = toFloat32Attr(da.TEXCOORD_1 ?? decoded.uvs1);
        tangentsIn = toFloat32Attr(da.TANGENT ?? decoded.tangents);
        jointsIn = toUint16Attr(da.JOINTS_0 ?? decoded.joints);
        weightsIn = toFloat32Attr(da.WEIGHTS_0 ?? decoded.weights);
        colorsIn = toFloat32Attr(da.COLOR_0 ?? decoded.colors);
      } else {
        if (attrs.POSITION === undefined) continue;
        const floats = (name, types) => (attrs[name] === undefined ? null : reader.readFloat32(attrs[name], types, `${where} ${name}`));
        positions = floats('POSITION', ['VEC3']);
        rawIndices = prim.indices !== undefined ? reader.readUint32(prim.indices, ['SCALAR'], `${where} indices`) : null;
        normalsIn = floats('NORMAL', ['VEC3']);
        uvsIn = floats('TEXCOORD_0', ['VEC2']);
        uvs1In = floats('TEXCOORD_1', ['VEC2']);
        tangentsIn = floats('TANGENT', ['VEC4']);
        if (attrs.JOINTS_0 !== undefined) jointsIn = reader.readUint16(attrs.JOINTS_0, ['VEC4'], `${where} JOINTS_0`);
        weightsIn = floats('WEIGHTS_0', ['VEC4']);
        colorsIn = floats('COLOR_0', ['VEC3', 'VEC4']);
        if (attrs.JOINTS_1 !== undefined) {
          warnOnce(`joints_1_${mi}_${pi}`, `Mesh "${meshName}" follows more than 4 joints per vertex; only the first 4 are used.`);
        }
      }

      let vertexCount = (positions.length / 3) | 0;

      checkFinite(positions, `${where} POSITION`);
      const checkLength = (name, values, ...sizes) => {
        if (values && !sizes.some((size) => values.length === vertexCount * size)) {
          throw new Error(`${where} has ${vertexCount} positions, but its ${name} data is for ${values.length / sizes[0]} vertices`);
        }
      };
      for (const [name, values, ...sizes] of [
        ['NORMAL', normalsIn, 3], ['TEXCOORD_0', uvsIn, 2], ['TEXCOORD_1', uvs1In, 2], ['TANGENT', tangentsIn, 4],
        ['WEIGHTS_0', weightsIn, 4], ['COLOR_0', colorsIn, 3, 4],
      ]) {
        checkLength(name, values, ...sizes);
        let bad = 0;
        for (let k = 0; k < (values?.length ?? 0); k++) if (!Number.isFinite(values[k])) { values[k] = 0; bad++; }
        if (bad > 0) warnOnce(`non_finite_${mi}_${pi}_${name}`, `${where} ${name} has ${bad} non-finite numbers; using 0 for them.`);
      }
      checkLength('JOINTS_0', jointsIn, 4);
      // Skinning needs weights that add up to 1. A vertex without any follows its first joint.
      for (let k = 0; weightsIn && k < weightsIn.length; k += 4) {
        const sum = weightsIn[k] + weightsIn[k + 1] + weightsIn[k + 2] + weightsIn[k + 3];
        if (sum > 0) for (let c = k; c < k + 4; c++) weightsIn[c] /= sum;
        else weightsIn[k] = 1;
      }

      if (rawIndices) {
        for (let k = 0; k < rawIndices.length; k++) {
          const idx = rawIndices[k];
          if (idx >= vertexCount) {
            const accDesc = prim.indices !== undefined ? `indices accessor[${prim.indices}]` : 'draco indices';
            throw new Error(
              `${where} index ${idx} out of range [0, ${vertexCount}) (${accDesc})`,
            );
          }
        }
      }

      const topo = convertIndicesForMode(rawIndices, vertexCount, mode);
      if (!topo) {
        warnOnce(`prim_mode_${mode}`, `Skipping unsupported glTF primitive mode ${mode} on mesh "${meshName}".`);
        continue;
      }
      if (!topo.isTriangle) {
        warnOnce(
          `prim_topo_${topo.topology}`,
          `Mesh "${meshName}" uses non-triangle primitive mode ${mode} (${topo.topology}); preserved with mesh.topology.`,
        );
      }
      let indices = topo.indices;

      // Read morph targets before potential flat-normal un-indexing so deltas stay aligned
      let morphTargets = null;
      if (Array.isArray(prim.targets) && prim.targets.length > 0) {
        if (prim.targets.length > 4) {
          warnOnce(
            'morph_gt_4',
            `Mesh "${meshName}" has ${prim.targets.length} morph targets; all targets are parsed, GPU shader evaluates up to 4 simultaneously.`,
          );
        }
        morphTargets = prim.targets.map((t, ti) => {
          const deltas = (name) => {
            if (t?.[name] === undefined) return null;
            const what = `${where} morph target[${ti}] ${name}`;
            const values = reader.readFloat32(t[name], ['VEC3'], what);
            checkLength(`morph target[${ti}] ${name}`, values, 3);
            checkFinite(values, what);
            return values;
          };
          const target = { positionDeltas: deltas('POSITION'), normalDeltas: deltas('NORMAL') };
          if (t?.TANGENT !== undefined) target.tangentDeltas = deltas('TANGENT');
          return target;
        });
      }

      // When NORMAL is omitted on triangles, generate flat face normals per glTF 2.0 spec 3.7.2.1
      let normals;
      if (normalsIn) {
        normals = normalsIn;
      } else if (topo.isTriangle && indices.length >= 3) {
        const flat = generateFlatNormals(
          positions,
          indices,
          { uvsIn, uvs1In, tangentsIn, jointsIn, weightsIn, colorsIn },
          morphTargets,
          reader.spend,
        );
        positions = flat.positions;
        normals = flat.normals;
        indices = flat.indices;
        uvsIn = flat.extraAttrs.uvsIn;
        uvs1In = flat.extraAttrs.uvs1In;
        tangentsIn = flat.extraAttrs.tangentsIn;
        jointsIn = flat.extraAttrs.jointsIn;
        weightsIn = flat.extraAttrs.weightsIn;
        colorsIn = flat.extraAttrs.colorsIn;
        morphTargets = flat.morphTargets;
        vertexCount = (positions.length / 3) | 0;
      } else {
        normals = new Float32Array(vertexCount * 3);
        for (let v = 0; v < vertexCount; v++) normals[v * 3 + 1] = 1;
      }

      const bounds = computeBounds(positions);
      const uvs = uvsIn ?? computeTriplanarUVs(positions, normals, bounds);

      if (prim.material !== undefined && !json.materials?.[prim.material]) {
        warnOnce(`missing_material_${prim.material}`, `${where} uses material[${prim.material}], which is not in the file; using the default material.`);
      }
      const materialIndex = json.materials?.[prim.material] ? prim.material : getDefaultMaterialIndex();

      // Surface derivatives only feed edge wear and cavity darkening, which imported materials do not use.
      let attributes;
      if (opts.computeDerivatives && topo.isTriangle && indices.length >= 3) {
        attributes = computeSurfaceDerivatives(positions, normals, indices);
      } else {
        attributes = new Float32Array(vertexCount * 4);
        for (let v = 0; v < vertexCount; v++) attributes[v * 4 + 1] = attributes[v * 4 + 3] = 1;
      }

      const meshData = {
        name: glMesh.primitives.length > 1 ? `${meshName}_prim${pi}` : meshName,
        positions,
        normals,
        uvs,
        indices,
        attributes,
        bounds,
        vertexCount,
        indexCount: indices.length,
      };
      if (!topo.isTriangle) {
        meshData.topology = topo.topology;
      }

      if (uvs1In) meshData.uvs1 = uvs1In;
      if (tangentsIn) meshData.tangents = tangentsIn;
      if (jointsIn) meshData.joints = jointsIn;
      if (weightsIn) meshData.weights = weightsIn;
      if (colorsIn) meshData.colors = colorsIn;

      if (morphTargets) {
        meshData.morphTargets = morphTargets;
        if (defaultWeights) meshData.morphWeights = new Float32Array(defaultWeights);
      }

      primitives.push({
        primitiveIndex: pi,
        materialIndex,
        mesh: meshData,
      });
    }

    return {
      index: mi,
      name: meshName,
      weights: defaultWeights,
      primitives,
    };
  });

  // 5. Build node hierarchy & world transforms. glTF nodes form trees; links that break that are cut.
  const glNodes = json.nodes ?? [];
  const parentOf = new Int32Array(glNodes.length).fill(-1);
  const childrenOf = glNodes.map((glNode, i) => (Array.isArray(glNode.children) ? glNode.children : []).filter((c) => {
    if (glNodes[c] && parentOf[c] < 0) {
      parentOf[c] = i;
      return true;
    }
    warnOnce(`child_${c}`, glNodes[c]
      ? `Node[${c}] is listed as a child more than once; only its first parent (node[${parentOf[c]}]) is kept.`
      : `Node[${i}] lists child ${c}, which is not in the file.`);
    return false;
  }));
  const claimedParents = parentOf.slice();
  const nodeOrder = parentFirstOrder(parentOf);
  claimedParents.forEach((p, i) => {
    if (p === parentOf[i]) return;
    childrenOf[p] = childrenOf[p].filter((c) => c !== i);
    warnOnce(`cycle_${i}`, `Node[${i}] is its own ancestor; its link to parent node[${p}] is cut.`);
  });

  const nodes = glNodes.map((glNode, i) => {
    let translation, rotation, scale, localMatrix;
    const numbers = (key, fallback) => (glNode[key] === undefined ? fallback : [...numberList(glNode[key], fallback.length, `glTF node[${i}] ${key}`)]);
    const hasMatrix = glNode.matrix !== undefined;
    if (hasMatrix) {
      localMatrix = Float32Array.from(numbers('matrix', Array(16)));
      ({ pos: translation, quat: rotation, scale } = mat4.decompose(localMatrix));
    } else {
      translation = numbers('translation', [0, 0, 0]);
      rotation = quatNormalize(numbers('rotation', [0, 0, 0, 1]));
      scale = numbers('scale', [1, 1, 1]);
      localMatrix = mat4.compose(translation, rotation, scale);
    }

    return {
      index: i,
      name: glNode.name ?? `node_${i}`,
      parent: parentOf[i],
      children: childrenOf[i],
      translation,
      rotation,
      scale,
      localMatrix,
      worldMatrix: new Float32Array(16),
      hasMatrix,
      meshIndex: glNode.mesh ?? null,
      skinIndex: glNode.skin ?? null,
      camera: glNode.camera ?? null,
      weights: glNode.weights ? Float32Array.from(numberList(glNode.weights, null, `glTF node[${i}] weights`)) : null,
      extensions: glNode.extensions ?? null,
      extras: glNode.extras ?? null,
    };
  });

  for (const i of nodeOrder) {
    const node = nodes[i];
    if (node.parent < 0) node.worldMatrix.set(node.localMatrix);
    else mat4.multiply(nodes[node.parent].worldMatrix, node.localMatrix, node.worldMatrix);
    checkFinite(node.worldMatrix, `glTF node[${i}] ("${node.name}") transform`);
    for (const [kind, index, list] of [['mesh', node.meshIndex, json.meshes], ['skin', node.skinIndex, json.skins]]) {
      if (index !== null && !list?.[index]) warnOnce(`node_${kind}_${index}`, `Node "${node.name}" uses ${kind}[${index}], which is not in the file.`);
    }
  }

  // 6. Parse skins. glTF places a skinned mesh by its joints alone, ignoring the node that holds it.
  // Every object of a skin is put at one placement, the world matrix of the first node that uses the
  // skin, and the joint matrices undo it: placement * jointMatrix = jointWorld * inverseBind.
  const skins = (json.skins ?? []).map((glSkin, si) => {
    const name = glSkin.name ?? `skin_${si}`;
    const where = `glTF skin[${si}] ("${name}")`;
    const jointNodeIndices = [...numberList(glSkin.joints, null, `${where} joints`)];
    const jointCount = jointNodeIndices.length;
    if (jointCount === 0) throw new Error(`${where} has no joints`);
    const jointOfNode = new Map();
    jointNodeIndices.forEach((n, j) => {
      if (!nodes[n]) throw new Error(`${where} joint[${j}] is node ${n}, but the file has ${nodes.length} nodes`);
      jointOfNode.set(n, j);
    });

    let inverseBindMatrices;
    if (glSkin.inverseBindMatrices !== undefined) {
      inverseBindMatrices = reader.readFloat32(glSkin.inverseBindMatrices, ['MAT4'], `${where} inverseBindMatrices`);
      if (inverseBindMatrices.length < jointCount * 16) {
        throw new Error(`${where} has ${jointCount} joints, but only ${inverseBindMatrices.length / 16} inverse bind matrices`);
      }
      checkFinite(inverseBindMatrices, `${where} inverseBindMatrices`);
    } else {
      inverseBindMatrices = new Float32Array(jointCount * 16);
      for (let j = 0; j < jointCount; j++) mat4.identity(inverseBindMatrices.subarray(j * 16, j * 16 + 16));
    }

    const meshNode = nodes.find((n) => n.skinIndex === si && n.meshIndex !== null);
    const invMeshMatrix = meshNode && !isNearIdentityMatrix(meshNode.worldMatrix)
      ? invertOrNull(meshNode.worldMatrix)
      : null;

    const jointMatrices = new Float32Array(jointCount * 16);
    const joints = jointNodeIndices.map((ni, j) => {
      const n = nodes[ni];
      const inverseBindMatrix = inverseBindMatrices.subarray(j * 16, j * 16 + 16);
      const jointMatrix = jointMatrices.subarray(j * 16, j * 16 + 16);
      mat4.multiply(n.worldMatrix, inverseBindMatrix, jointMatrix);
      if (invMeshMatrix) mat4.multiply(invMeshMatrix, jointMatrix, jointMatrix);

      const joint = {
        index: j,
        name: n.name,
        parent: jointOfNode.get(n.parent) ?? -1,
        pos: [...n.translation],
        rot: [...n.rotation],
        scale: [...n.scale],
        nodeIndex: ni,
        inverseBindMatrix,
      };
      // Joints can hang off nodes that are not joints; their placement is needed to pose the skin alone.
      if (joint.parent < 0 && n.parent >= 0 && !isNearIdentityMatrix(nodes[n.parent].worldMatrix)) {
        joint.parentWorldMatrix = nodes[n.parent].worldMatrix.slice();
      }
      return joint;
    });

    return {
      index: si,
      name,
      skeletonRoot: glSkin.skeleton ?? null,
      jointNodeIndices,
      joints,
      jointNames: joints.map((j) => j.name),
      jointCount,
      inverseBindMatrices,
      jointMatrices,
      invMeshMatrix,
    };
  });

  // 7. Parse animations into clips. Names are made unique, because mixers address clips by name.
  const clipNames = new Set();
  const animations = (json.animations ?? []).map((glAnim, ai) => {
    let name = glAnim.name ?? `animation_${ai}`;
    if (clipNames.has(name)) name = `${name}_${ai}`;
    clipNames.add(name);

    const tracks = [];
    (glAnim.channels ?? []).forEach((ch, ci) => {
      const where = `glTF animation "${name}" channel[${ci}]`;
      const node = nodes[ch.target?.node];
      const path = ch.target?.path;
      const sampler = glAnim.samplers?.[ch.sampler];
      if (!node || !sampler || !['translation', 'rotation', 'scale', 'weights'].includes(path)) {
        // Channels without a node belong to extensions such as KHR_animation_pointer.
        warnOnce(`anim_${ai}_${path}`, `Skipping ${where}: it needs a node, a sampler and a known path (node ${ch.target?.node}, sampler ${ch.sampler}, path "${path}").`);
        return;
      }
      tracks.push({
        target: node.name,
        targetNode: node.index,
        path,
        interpolation: sampler.interpolation,
        times: reader.readFloat32(sampler.input, ['SCALAR'], `${where} input`),
        values: reader.readFloat32(sampler.output, [{ rotation: 'VEC4', weights: 'SCALAR' }[path] ?? 'VEC3'], `${where} output`),
      });
    });
    return { index: ai, ...createAnimationClip(name, tracks) };
  });

  // 8. Parse optional KHR_lights_punctual and Cameras
  const punctualDefs = json.extensions?.KHR_lights_punctual?.lights ?? [];
  const cameras = (json.cameras ?? []).map((cam, ci) => ({
    index: ci,
    name: cam.name ?? `camera_${ci}`,
    type: cam.type,
    perspective: cam.perspective ?? null,
    orthographic: cam.orthographic ?? null,
  }));

  // 9. Populate ready-to-render Gelatin scene from active glTF scene roots
  const defaultSceneIdx = json.scene ?? 0;
  const glScenes = Array.isArray(json.scenes) && json.scenes.length > 0
    ? json.scenes
    : [{ name: 'default', nodes: nodes.filter((n) => n.parent < 0).map((n) => n.index) }];

  const activeSceneDef = glScenes[defaultSceneIdx] ?? glScenes[0];
  // Without opts.environment the viewer picks the surroundings.
  const scene = Object.assign(createScene(opts.environment ?? null, { materials }), { skins, animations, textures, images, nodes });

  const usedObjIds = new Set();
  function allocUniqueId(base) {
    let candidate = base;
    let suffix = 1;
    while (usedObjIds.has(candidate)) {
      candidate = `${base}_${suffix++}`;
    }
    usedObjIds.add(candidate);
    return candidate;
  }

  // The mesh itself, unless it names joints the skin does not have: those follow the first one.
  function withJointsOf(skin, mesh) {
    if (mesh.joints.every((j) => j < skin.jointCount)) return mesh;
    if (mesh.joints.some((j, k) => j >= skin.jointCount && mesh.weights[k] > 0)) {
      warnOnce(`joint_range_${skin.index}_${mesh.name}`, `Mesh "${mesh.name}" follows joints that skin "${skin.name}" does not have (it has ${skin.jointCount}); using its first joint for them.`);
    }
    return { ...mesh, joints: mesh.joints.map((j) => (j < skin.jointCount ? j : 0)) };
  }

  const processedNodes = new Set();
  function collectSceneRoot(startIdx) {
    const stack = [startIdx];
    while (stack.length > 0) {
      const nodeIdx = stack.pop();
      if (processedNodes.has(nodeIdx)) continue;
      if (!nodes[nodeIdx]) {
        warnOnce(`scene_node_${nodeIdx}`, `The scene lists node ${JSON.stringify(nodeIdx)}, which is not in the file.`);
        continue;
      }
      processedNodes.add(nodeIdx);
      const node = nodes[nodeIdx];

      // KHR_lights_punctual on node
      const lightRef = node.extensions?.KHR_lights_punctual?.light;
      if (lightRef !== undefined && punctualDefs[lightRef]) {
        const def = punctualDefs[lightRef];
        const wm = node.worldMatrix;
        // glTF lights point down local -Z
        const dir = [-wm[8], -wm[9], -wm[10]];
        const dirLen = Math.hypot(dir[0], dir[1], dir[2]) || 1;
        scene.addLight({
          id: def.name ?? node.name,
          type: def.type ?? 'point',
          color: def.color ? [...def.color] : [1, 1, 1],
          intensity: def.intensity ?? 1.0,
          // Without a range the light reaches as far as it can; the renderer decides how far that is.
          ...(def.range != null ? { range: def.range } : {}),
          pos: [wm[12], wm[13], wm[14]],
          direction: [dir[0] / dirLen, dir[1] / dirLen, dir[2] / dirLen],
          ...(def.type === 'spot' ? { spot: { innerConeAngle: 0, outerConeAngle: Math.PI / 4, ...def.spot } } : {}),
          nodeIndex: nodeIdx,
        });
      }

      // Mesh on node (either EXT_mesh_gpu_instancing scatter/objects OR regular renderable object)
      if (node.meshIndex !== null && meshes[node.meshIndex]) {
        const glMesh = meshes[node.meshIndex];
        const gpuInst = node.extensions?.EXT_mesh_gpu_instancing;

        if (gpuInst && gpuInst.attributes) {
          const instAttrs = gpuInst.attributes;
          const readInstances = (name, type) => {
            if (instAttrs[name] === undefined) return null;
            const what = `glTF node "${node.name}" instance ${name}`;
            const values = reader.readFloat32(instAttrs[name], [type], what);
            checkFinite(values, what);
            return values;
          };
          const tData = readInstances('TRANSLATION', 'VEC3');
          const rData = readInstances('ROTATION', 'VEC4');
          const sData = readInstances('SCALE', 'VEC3');

          const counts = [tData && tData.length / 3, rData && rData.length / 4, sData && sData.length / 3].filter((c) => c !== null);
          const instCount = counts[0] ?? 0;
          if (counts.some((c) => c !== instCount)) {
            throw new Error(`glTF node "${node.name}" has instance data of different lengths (${counts.join(', ')})`);
          }
          reader.spend(instCount * glMesh.primitives.length * OBJECT_BYTES, `glTF node "${node.name}" with ${instCount} instances`);

          if (instCount > 0) {
            const hasNodeTransform = !isNearIdentityMatrix(node.worldMatrix);
            const worldTranslations = new Float32Array(instCount * 3);
            const worldRotations = new Float32Array(instCount * 4);
            const worldScales = new Float32Array(instCount * 3);
            const worldMatricesList = new Array(instCount);
            const instanceMatrices = new Array(instCount);
            let allUniformPositive = true;

            for (let k = 0; k < instCount; k++) {
              let pos = tData ? [tData[k * 3], tData[k * 3 + 1], tData[k * 3 + 2]] : [0, 0, 0];
              let quat = rData ? quatNormalize([rData[k * 4], rData[k * 4 + 1], rData[k * 4 + 2], rData[k * 4 + 3]]) : [0, 0, 0, 1];
              let scl = sData ? [sData[k * 3], sData[k * 3 + 1], sData[k * 3 + 2]] : [1, 1, 1];

              const instLocal = mat4.compose(pos, quat, scl);
              const instWorld = mat4.multiply(node.worldMatrix, instLocal);
              instanceMatrices[k] = instLocal;
              if (hasNodeTransform) {
                ({ pos, quat, scale: scl } = mat4.decompose(instWorld));
              }
              worldMatricesList[k] = instWorld;

              worldTranslations[k * 3] = pos[0];
              worldTranslations[k * 3 + 1] = pos[1];
              worldTranslations[k * 3 + 2] = pos[2];
              worldRotations[k * 4] = quat[0];
              worldRotations[k * 4 + 1] = quat[1];
              worldRotations[k * 4 + 2] = quat[2];
              worldRotations[k * 4 + 3] = quat[3];
              worldScales[k * 3] = scl[0];
              worldScales[k * 3 + 1] = scl[1];
              worldScales[k * 3 + 2] = scl[2];

              if (allUniformPositive) {
                const maxS = Math.max(Math.abs(scl[0]), Math.abs(scl[1]), Math.abs(scl[2]));
                if (
                  scl[0] < 0 || scl[1] < 0 || scl[2] < 0 ||
                  Math.abs(scl[0] - scl[1]) > 1e-4 * maxS ||
                  Math.abs(scl[1] - scl[2]) > 1e-4 * maxS
                ) {
                  allUniformPositive = false;
                }
              }
            }

            if (allUniformPositive) {
              for (let pi = 0; pi < glMesh.primitives.length; pi++) {
                const prim = glMesh.primitives[pi];
                const records = new Array(instCount);
                for (let k = 0; k < instCount; k++) {
                  records[k] = {
                    pos: [worldTranslations[k * 3], worldTranslations[k * 3 + 1], worldTranslations[k * 3 + 2]],
                    quat: [worldRotations[k * 4], worldRotations[k * 4 + 1], worldRotations[k * 4 + 2], worldRotations[k * 4 + 3]],
                    scale: worldScales[k * 3],
                    materialId: prim.materialIndex,
                    seed: k & 0xffff,
                  };
                }
                const compact32 = packCompactScatter(records);
                const scatterId = allocUniqueId(
                  glMesh.primitives.length > 1 ? `${node.name}_scatter_${pi}` : `${node.name}_scatter`,
                );
                scene.addScatter(scatterId, prim.mesh, prim.materialIndex, compact32, instCount, {
                  nodeIndex: nodeIdx,
                  instanceTransforms: {
                    translations: worldTranslations,
                    rotations: worldRotations,
                    scales: worldScales,
                  },
                });
              }
            } else {
              // Non-uniform or negative per-instance scales require full 4x4 matrices (GPU auto-instances them)
              for (let pi = 0; pi < glMesh.primitives.length; pi++) {
                const prim = glMesh.primitives[pi];
                for (let k = 0; k < instCount; k++) {
                  const baseName = glMesh.primitives.length > 1 ? `${node.name}_p${pi}_i${k}` : `${node.name}_i${k}`;
                  const objId = allocUniqueId(baseName);
                  const entry = scene.add(objId, prim.mesh, prim.materialIndex, {
                    name: baseName,
                    matrix: worldMatricesList[k],
                    nodeIndex: nodeIdx,
                    meshIndex: node.meshIndex,
                    primitiveIndex: prim.primitiveIndex,
                    morphWeights: node.weights ?? prim.mesh.morphWeights,
                  });
                  entry.instanceMatrix = instanceMatrices[k];
                }
              }
            }
          }
        } else {
          for (let pi = 0; pi < glMesh.primitives.length; pi++) {
            const prim = glMesh.primitives[pi];
            reader.spend(OBJECT_BYTES, `glTF node "${node.name}"`);
            const skin = prim.mesh.joints && prim.mesh.weights ? skins[node.skinIndex] : undefined;
            const placement = skin
              ? (skin.invMeshMatrix ? mat4.invert(skin.invMeshMatrix) : mat4.identity())
              : node.worldMatrix.slice();
            const baseName = glMesh.primitives.length > 1 ? `${node.name}_p${pi}` : node.name;
            const objId = allocUniqueId(baseName);
            scene.add(objId, skin ? withJointsOf(skin, prim.mesh) : prim.mesh, prim.materialIndex, {
              name: baseName,
              matrix: placement,
              nodeIndex: nodeIdx,
              meshIndex: node.meshIndex,
              primitiveIndex: prim.primitiveIndex,
              skinIndex: skin?.index,
              morphWeights: node.weights ?? prim.mesh.morphWeights,
            });
          }
        }
      }

      const ch = node.children;
      for (let c = ch.length - 1; c >= 0; c--) {
        stack.push(ch[c]);
      }
    }
  }

  if (activeSceneDef?.nodes) numberList(activeSceneDef.nodes, null, 'glTF scene nodes').forEach(collectSceneRoot);

  return {
    asset: json.asset ?? { version: '2.0' },
    scene,
    objects: scene.objects,
    meshes,
    materials: scene.materials,
    nodes,
    skins,
    animations,
    textures,
    images,
    scatterLayers: scene.scatterLayers,
    lights: scene.lights,
    cameras,
    warnings,
    extensionsUsed,
    extensionsRequired,
    json,
  };
}

function gltfNeedsAsyncDecode(json, assetOrNull, opts) {
  if (typeof opts.dracoDecoder === 'function') {
    for (const m of (json.meshes ?? [])) {
      for (const p of (m.primitives ?? [])) {
        if (p.extensions?.KHR_draco_mesh_compression) return true;
      }
    }
  }
  if (assetOrNull) {
    for (const img of assetOrNull.images) {
      if (!img.rgba && img.ktx2) {
        if (img.ktx2.supercompressionScheme === KTX2_SUPERCOMPRESSION.ZLIB) return true;
        if ((img.ktx2.needsTranscoder || img.ktx2.compressed) && typeof opts.ktx2Transcoder === 'function') return true;
      }
    }
  }
  return false;
}

async function decodeAsyncKtx2Images(asset, opts) {
  for (const img of asset.images) {
    if (!img.ktx2 || img.rgba) continue;
    const decoded = await parseKTX2(img.ktx2.bytes, opts);
    Object.assign(img, { width: decoded.width, height: decoded.height, srgb: decoded.srgb, ktx2: decoded });
    if (decoded.rgba) img.rgba = decoded.rgba;
  }
  return finishKtx2Images(asset);
}

// Hands decoded pixels to the textures. An image that is still compressed has no `bytes`: they are
// not a picture a browser can decode, and stay available as `ktx2.bytes`.
function finishKtx2Images(asset) {
  const compressed = [];
  for (const img of asset.images) {
    if (!img.ktx2) continue;
    if (!img.rgba) {
      img.bytes = null;
      compressed.push(`"${img.name}" (${img.ktx2.basisFormat ?? img.ktx2.gpuFormat ?? `vkFormat=${img.ktx2.vkFormat}`})`);
    }
    for (const tex of asset.textures) {
      if (tex.imageIndex !== img.index) continue;
      const { width, height, srgb, ktx2, bytes, rgba } = img;
      Object.assign(tex, { width, height, srgb, ktx2, bytes }, rgba ? { rgba } : {});
    }
  }
  if (compressed.length > 0) {
    const msg = `${compressed.length} KTX2 image(s) have no decoded pixels and will not show: ${compressed.slice(0, 3).join(', ')}${compressed.length > 3 ? ', ...' : ''}. Load the file with \`await loadGLB(file, { ktx2Transcoder })\`.`;
    asset.warnings.push(msg);
    console.warn(`[Gelatin4/gltf] ${msg}`);
  }
  return asset;
}

/**
 * Asynchronously parse a glTF 2.0 JSON document + binary buffers, supporting external
 * `buffer.uri` / `image.uri` fetching (via `opts.baseUrl` or absolute URIs), async
 * KTX2 Zlib inflation, optional `opts.ktx2Transcoder` (BasisLZ/UASTC), and optional
 * `opts.dracoDecoder` (`KHR_draco_mesh_compression`) in addition to `EXT_meshopt_compression`
 * and `KHR_mesh_quantization`.
 *
 * @param {object} json
 * @param {Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView} [binBuffers=[]]
 * @param {object} [opts={}]
 */
export async function loadGLTF(json, binBuffers = [], opts = {}) {
  const inputBins = Array.isArray(binBuffers)
    ? [...binBuffers]
    : (binBuffers ? [binBuffers] : []);
  const baseUrl = opts.baseUrl == null ? null : String(opts.baseUrl);

  // Asynchronously fetch any unresolved external buffers referenced by buffer.uri
  const glBuffers = json?.buffers ?? [];
  for (let i = 0; i < glBuffers.length; i++) {
    if (inputBins[i] !== undefined && inputBins[i] !== null) continue;
    if (opts.buffers && opts.buffers[i]) continue;
    const bDesc = glBuffers[i];
    if (!bDesc || typeof bDesc.uri !== 'string' || bDesc.uri.startsWith('data:')) continue;
    if (bDesc.extensions?.EXT_meshopt_compression?.fallback) continue;
    const fetched = await fetchExternalResourceBytes(bDesc.uri, baseUrl);
    if (fetched) inputBins[i] = fetched.bytes;
  }

  // Asynchronously fetch any external images referenced by image.uri (absolute/blob or relative to baseUrl)
  const glImages = json?.images ?? [];
  const preloaded = { images: new Map(), draco: new Map() };
  for (let i = 0; i < glImages.length; i++) {
    const img = glImages[i];
    if (!img || img.bufferView !== undefined || typeof img.uri !== 'string' || img.uri.startsWith('data:')) continue;
    try {
      const fetched = await fetchExternalResourceBytes(img.uri, baseUrl);
      if (fetched) preloaded.images.set(i, fetched);
    } catch (err) {
      console.warn(`[Gelatin4/gltf] Failed to load external image[${i}] ("${img.uri}"): ${err.message}`);
    }
  }

  if (typeof opts.dracoDecoder === 'function') {
    const reader = createAccessorReader(json, resolveGltfBuffers(json, inputBins, opts), opts.maxDecodedBytes);
    const glMeshes = json.meshes ?? [];
    for (let mi = 0; mi < glMeshes.length; mi++) {
      const prims = glMeshes[mi]?.primitives ?? [];
      for (let pi = 0; pi < prims.length; pi++) {
        const prim = prims[pi];
        const dracoExt = prim?.extensions?.KHR_draco_mesh_compression;
        if (!dracoExt) continue;
        const slice = reader.getBufferViewSlice(dracoExt.bufferView);
        const decoded = await opts.dracoDecoder(slice.bytes, dracoExt, prim, json);
        if (decoded) preloaded.draco.set(`${mi}:${pi}`, decoded);
      }
    }
  }

  return decodeAsyncKtx2Images(buildAsset(json, inputBins, opts, preloaded), opts);
}

/**
 * Synchronously parse a GLB 2.0 binary container from an ArrayBuffer or ArrayBufferView.
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 * @param {object} [opts={}]
 */
export function parseGLB(input, opts = {}) {
  const { json, binChunks } = extractGLB(input);
  return parseGLTF(json, binChunks, opts);
}

/**
 * Load a GLB 2.0 binary or `.gltf` JSON asset from an ArrayBuffer, ArrayBufferView (Uint8Array),
 * file path string, URL, Blob, or Response.
 *
 * - For GLB binary inputs (ArrayBuffer / ArrayBufferView): parses synchronously when no async
 *   KTX2 Zlib/transcoder or async Draco decoder is required (always works with `await`).
 * - For `.gltf` JSON, string / URL / Blob / Response inputs (or async KTX2/Draco): returns a Promise.
 *
 * @param {ArrayBuffer | ArrayBufferView | string | URL | Blob | Response} input
 * @param {object} [opts={}]
 */
export function loadGLB(input, opts = {}) {
  if (input && typeof input.then === 'function') {
    return input.then((resolved) => loadGLB(resolved, opts));
  }
  if (input instanceof ArrayBuffer || ArrayBuffer.isView(input)) {
    const bytes = toUint8View(input);
    // Detect JSON .gltf bytes when not GLB magic
    if (!isGLBBytes(bytes) && isJsonGltfBytes(bytes)) {
      const json = JSON.parse(textDecoder.decode(bytes));
      return loadGLTF(json, [], opts);
    }
    const { json, binChunks } = extractGLB(bytes);
    if (gltfNeedsAsyncDecode(json, null, opts)) {
      return loadGLTF(json, binChunks, opts);
    }
    const asset = buildAsset(json, binChunks, opts);
    return gltfNeedsAsyncDecode(json, asset, opts) ? decodeAsyncKtx2Images(asset, opts) : finishKtx2Images(asset);
  }

  return (async () => {
    let rawBin;
    let baseUrl = deriveBaseUrl(input);
    if (typeof Blob !== 'undefined' && input instanceof Blob) {
      rawBin = await input.arrayBuffer();
    } else if (typeof Response !== 'undefined' && input instanceof Response) {
      if (!input.ok) throw new Error(`Failed to load GLB (${input.status} ${input.statusText})`);
      rawBin = await input.arrayBuffer();
    } else if (typeof input === 'string' || input instanceof URL) {
      const str = input instanceof URL ? input.href : input;

      if (str.startsWith('data:')) {
        rawBin = decodeDataUri(str).bytes;
      } else {
        const isHttpLike = /^(https?:|blob:)/i.test(str);
        if (!isHttpLike && isNodeRuntime()) {
          // Dynamic specifier prevents browser bundlers from resolving Node builtins statically.
          const fsSpec = 'node:fs/promises';
          const urlSpec = 'node:url';
          const { readFile } = await import(/* @vite-ignore */ fsSpec);
          let filePath = input;
          if (input instanceof URL || str.startsWith('file:')) {
            const { fileURLToPath } = await import(/* @vite-ignore */ urlSpec);
            filePath = fileURLToPath(input instanceof URL ? input : new URL(str));
          }
          rawBin = await readFile(filePath);
        } else if (typeof fetch === 'function') {
          const res = await fetch(input);
          if (!res.ok) throw new Error(`Failed to fetch GLB "${str}" (${res.status})`);
          if (res.url) baseUrl = deriveBaseUrl(res.url);
          rawBin = await res.arrayBuffer();
        } else {
          throw new Error(`Cannot load GLB from "${str}" in this runtime`);
        }
      }
    } else {
      throw new TypeError('loadGLB expects ArrayBuffer, ArrayBufferView, file path string, URL, Blob, or Response');
    }

    const rawBytes = toUint8View(rawBin);
    const loadOpts = { ...opts, baseUrl: opts.baseUrl ?? baseUrl };

    // Parse as JSON .gltf when bytes start with '{' instead of GLB magic
    if (!isGLBBytes(rawBytes) && isJsonGltfBytes(rawBytes)) {
      const json = JSON.parse(textDecoder.decode(rawBytes));
      return loadGLTF(json, [], loadOpts);
    }

    const { json, binChunks } = extractGLB(rawBytes);
    return loadGLTF(json, binChunks, loadOpts);
  })();
}
