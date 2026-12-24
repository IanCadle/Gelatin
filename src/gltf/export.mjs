// GLB export: a Gelatin scene, a loaded asset or a bare mesh as one GLB 2.0 file.

import {
  encodePNG, entryTransform, eulerToQuat, findMaterial, mat4, normalizeLight, normalizeMaterial, quatNormalize, unpackCompactScatter, vec3, warnOnce, warnUnknownKeys,
} from '../core/index.mjs';
import { invertOrNull, isNearIdentityMatrix, quatFromToUnit } from '../anim/math.mjs';
import { HANDLED_MATERIAL_EXTS, IMPORTED_EXTENSIONS } from './import.mjs';
import { isKTX2, toUint8View } from './ktx2.mjs';
import {
  COMPONENT_TYPES, GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC, GLB_VERSION, IS_LITTLE_ENDIAN, PRIMITIVE_MODES, TYPE_COMPONENTS,
  detectImageMimeType, textEncoder,
} from './read.mjs';

const EXPORT_OPTIONS = new Set(['generator', 'copyright', 'sceneName', 'includeHidden', 'sparseMorphs']);

const TARGET_ARRAY_BUFFER = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER = 34963;
const WRAP_CODES = [10497, 33071, 33648]; // repeat, clamp, mirror

// The material setting behind a member of a handled extension. Most have the same name, but for a "Factor" at the end;
// these are the others.
const EXTENSION_SETTINGS = {
  specularFactor: 'specularFactor', emissiveStrength: 'emissiveIntensity',
  attenuationColor: 'absorption', attenuationDistance: 'absorption', anisotropyStrength: 'anisotropy', anisotropyRotation: 'anisoAngle',
  iridescenceThicknessMinimum: 'iridescenceThicknessRange', iridescenceThicknessMaximum: 'iridescenceThicknessRange',
};

function isDrawableImage(v) {
  if (!v || typeof v !== 'object') return false;
  return (
    (typeof ImageBitmap !== 'undefined' && v instanceof ImageBitmap) ||
    (typeof HTMLImageElement !== 'undefined' && v instanceof HTMLImageElement) ||
    (typeof HTMLCanvasElement !== 'undefined' && v instanceof HTMLCanvasElement) ||
    (typeof OffscreenCanvas !== 'undefined' && v instanceof OffscreenCanvas)
  );
}

function extractDrawableToPNG(drawable) {
  const w = Math.max(1, (drawable.width || drawable.naturalWidth || 0) | 0);
  const h = Math.max(1, (drawable.height || drawable.naturalHeight || 0) | 0);
  if (!w || !h) return null;
  let canvas = null;
  if (typeof OffscreenCanvas !== 'undefined') {
    canvas = new OffscreenCanvas(w, h);
  } else if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
  }
  if (!canvas) return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(drawable, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  return encodePNG(imgData.data, w, h);
}

function isNearVec3(a, bx, by, bz, eps = 1e-6) {
  return Math.abs(a[0] - bx) <= eps && Math.abs(a[1] - by) <= eps && Math.abs(a[2] - bz) <= eps;
}

function isNearIdentityQuat(q, eps = 1e-6) {
  const sign = q[3] < 0 ? -1 : 1;
  return (
    Math.abs(q[0] * sign) <= eps &&
    Math.abs(q[1] * sign) <= eps &&
    Math.abs(q[2] * sign) <= eps &&
    Math.abs(q[3] * sign - 1) <= eps
  );
}

// Compared relative to the size of `a`, so small models are not all "close" to each other.
function matricesClose(a, b, eps = 1e-5) {
  let size = 0;
  for (let i = 0; i < 11; i++) size = Math.max(size, Math.abs(a[i]));
  const offset = Math.max(size, Math.abs(a[12]), Math.abs(a[13]), Math.abs(a[14]));
  for (let i = 0; i < 16; i++) {
    if (Math.abs(a[i] - b[i]) > eps * (i < 12 ? size : offset)) return false;
  }
  return true;
}

class BinaryBufferBuilder {
  constructor() {
    this.chunks = [];
    this.byteLength = 0;
    this.bufferViews = [];
    this.accessors = [];
  }

  align(alignment = 4) {
    const rem = this.byteLength % alignment;
    if (rem !== 0) {
      const pad = alignment - rem;
      this.chunks.push(new Uint8Array(pad));
      this.byteLength += pad;
    }
  }

  appendRawBytes(u8, alignment = 4) {
    this.align(alignment);
    const byteOffset = this.byteLength;
    const copy = new Uint8Array(u8.byteLength);
    copy.set(u8);
    this.chunks.push(copy);
    this.byteLength += copy.byteLength;
    return { byteOffset, byteLength: copy.byteLength };
  }

  appendTypedArray(typedArray, alignment = 4) {
    this.align(alignment);
    const byteOffset = this.byteLength;
    const byteLength = typedArray.byteLength;
    let bytes;
    if (IS_LITTLE_ENDIAN) {
      bytes = new Uint8Array(byteLength);
      bytes.set(new Uint8Array(typedArray.buffer, typedArray.byteOffset, byteLength));
    } else {
      bytes = new Uint8Array(byteLength);
      const dv = new DataView(bytes.buffer);
      const bpe = typedArray.BYTES_PER_ELEMENT;
      for (let i = 0; i < typedArray.length; i++) {
        const o = i * bpe;
        if (typedArray instanceof Float32Array) dv.setFloat32(o, typedArray[i], true);
        else if (typedArray instanceof Uint32Array) dv.setUint32(o, typedArray[i], true);
        else if (typedArray instanceof Uint16Array) dv.setUint16(o, typedArray[i], true);
        else if (typedArray instanceof Int16Array) dv.setInt16(o, typedArray[i], true);
        else if (typedArray instanceof Int8Array) dv.setInt8(o, typedArray[i]);
        else dv.setUint8(o, typedArray[i]);
      }
    }
    this.chunks.push(bytes);
    this.byteLength += byteLength;
    return { byteOffset, byteLength };
  }

  addBufferViewFromBytes(u8, { target = undefined, name = undefined, align = 4 } = {}) {
    const { byteOffset, byteLength } = this.appendRawBytes(u8, align);
    const bv = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    if (name) bv.name = name;
    const idx = this.bufferViews.length;
    this.bufferViews.push(bv);
    return idx;
  }

  addAccessor(typedArray, {
    componentType,
    type,
    target = undefined,
    normalized = false,
    includeMinMax = false,
    name = undefined,
  }) {
    const numComps = TYPE_COMPONENTS[type];
    const count = Math.floor(typedArray.length / numComps);
    const { byteOffset, byteLength } = this.appendTypedArray(typedArray, 4);

    const bv = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    const bvIdx = this.bufferViews.length;
    this.bufferViews.push(bv);

    const acc = {
      bufferView: bvIdx,
      componentType,
      count,
      type,
    };
    if (normalized) acc.normalized = true;
    if (name) acc.name = name;

    if (includeMinMax && count > 0) {
      const min = new Array(numComps).fill(Infinity);
      const max = new Array(numComps).fill(-Infinity);
      for (let i = 0; i < count; i++) {
        const base = i * numComps;
        for (let c = 0; c < numComps; c++) {
          const v = typedArray[base + c];
          if (v < min[c]) min[c] = v;
          if (v > max[c]) max[c] = v;
        }
      }
      acc.min = min;
      acc.max = max;
    }

    const idx = this.accessors.length;
    this.accessors.push(acc);
    return idx;
  }

  /**
   * Add a VEC3 float morph-target delta accessor, emitting glTF 2.0 `accessor.sparse` (with omitted
   * zero base `bufferView`) when `sparseMorphs` is enabled and non-zero vertices cover < 40%.
   */
  addMorphDeltaAccessor(typedArray, { includeMinMax = false, sparseMorphs = true } = {}) {
    const f32 = typedArray instanceof Float32Array ? typedArray : new Float32Array(typedArray);
    const count = Math.floor(f32.length / 3);
    if (!sparseMorphs || count === 0) {
      return this.addAccessor(f32, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'VEC3',
        target: TARGET_ARRAY_BUFFER,
        includeMinMax,
      });
    }

    let nnz = 0;
    let maxIdx = 0;
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      if (f32[o] !== 0 || f32[o + 1] !== 0 || f32[o + 2] !== 0) {
        nnz++;
        maxIdx = i;
      }
    }
    if (nnz >= count * 0.4) {
      return this.addAccessor(f32, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'VEC3',
        target: TARGET_ARRAY_BUFFER,
        includeMinMax,
      });
    }

    const acc = {
      componentType: COMPONENT_TYPES.FLOAT,
      count,
      type: 'VEC3',
    };
    if (nnz === 0) {
      if (includeMinMax) { acc.min = [0, 0, 0]; acc.max = [0, 0, 0]; }
      const idx = this.accessors.length;
      this.accessors.push(acc);
      return idx;
    }

    let idxArr, idxCompType;
    if (maxIdx <= 255) {
      idxArr = new Uint8Array(nnz);
      idxCompType = COMPONENT_TYPES.UNSIGNED_BYTE;
    } else if (maxIdx <= 65535) {
      idxArr = new Uint16Array(nnz);
      idxCompType = COMPONENT_TYPES.UNSIGNED_SHORT;
    } else {
      idxArr = new Uint32Array(nnz);
      idxCompType = COMPONENT_TYPES.UNSIGNED_INT;
    }
    const valArr = new Float32Array(nnz * 3);
    // Implicit zero entries exist because nnz < count; include 0 in min/max bounds per glTF 2.0 spec.
    const min = [0, 0, 0], max = [0, 0, 0];
    let w = 0;
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      const x = f32[o], y = f32[o + 1], z = f32[o + 2];
      if (x === 0 && y === 0 && z === 0) continue;
      idxArr[w] = i;
      const vo = w * 3;
      valArr[vo] = x; valArr[vo + 1] = y; valArr[vo + 2] = z;
      if (x < min[0]) min[0] = x; if (x > max[0]) max[0] = x;
      if (y < min[1]) min[1] = y; if (y > max[1]) max[1] = y;
      if (z < min[2]) min[2] = z; if (z > max[2]) max[2] = z;
      w++;
    }
    // Per glTF 2.0 section 5.3/5.4, sparse bufferViews must NOT specify `target`.
    const idxSlice = this.appendTypedArray(idxArr, 4);
    const idxBvIdx = this.bufferViews.length;
    this.bufferViews.push({ buffer: 0, byteOffset: idxSlice.byteOffset, byteLength: idxSlice.byteLength });
    const valSlice = this.appendTypedArray(valArr, 4);
    const valBvIdx = this.bufferViews.length;
    this.bufferViews.push({ buffer: 0, byteOffset: valSlice.byteOffset, byteLength: valSlice.byteLength });

    acc.sparse = {
      count: nnz,
      indices: { bufferView: idxBvIdx, componentType: idxCompType },
      values: { bufferView: valBvIdx },
    };
    if (includeMinMax) { acc.min = min; acc.max = max; }
    const idx = this.accessors.length;
    this.accessors.push(acc);
    return idx;
  }

  finalize() {
    this.align(4);
    const out = new Uint8Array(this.byteLength);
    let off = 0;
    for (const chunk of this.chunks) {
      out.set(chunk, off);
      off += chunk.byteLength;
    }
    return out;
  }
}

function flattenInverseBindMatrices(ibmInput, jointCount) {
  if (!ibmInput) return null;
  if (ibmInput instanceof Float32Array) return ibmInput;
  if (Array.isArray(ibmInput)) {
    if (ibmInput.length > 0 && (Array.isArray(ibmInput[0]) || ArrayBuffer.isView(ibmInput[0]))) {
      const out = new Float32Array(ibmInput.length * 16);
      for (let i = 0; i < ibmInput.length; i++) {
        out.set(ibmInput[i], i * 16);
      }
      return out;
    }
    return Float32Array.from(ibmInput);
  }
  if (ArrayBuffer.isView(ibmInput)) {
    return new Float32Array(ibmInput);
  }
  if (jointCount > 0) {
    const out = new Float32Array(jointCount * 16);
    for (let j = 0; j < jointCount; j++) {
      out[j * 16] = out[j * 16 + 5] = out[j * 16 + 10] = out[j * 16 + 15] = 1;
    }
    return out;
  }
  return null;
}

function writeTransformToGltfNode(glNode, { pos, rot, quat, scale, matrix }, forceTRS = false) {
  let t = pos ? [pos[0], pos[1], pos[2]] : null;
  let r = quat ? quatNormalize(quat) : (rot ? quatNormalize(eulerToQuat(rot[0], rot[1], rot[2])) : null);
  let s = scale ? [scale[0], scale[1], scale[2]] : null;

  if (matrix) {
    const trsMat = mat4.fromTRS(t, null, s, r);
    if (!t && !r && !s || !matricesClose(matrix, trsMat, 1e-4)) {
      const { pos: p, quat: q, scale: k } = mat4.decompose(matrix);
      if (!forceTRS && !matricesClose(matrix, mat4.compose(p, q, k), 1e-4)) {
        glNode.matrix = Array.from(matrix);
        console.warn(`[Gelatin/gltf] exportGLB: node "${glNode.name}" is sheared, which glTF does not allow; other programs may draw it without the shear.`);
        return;
      }
      [t, r, s] = [p, q, k];
    }
  }

  if (t && !isNearVec3(t, 0, 0, 0)) glNode.translation = [t[0], t[1], t[2]];
  if (r && !isNearIdentityQuat(r)) glNode.rotation = [r[0], r[1], r[2], r[3]];
  if (s && !isNearVec3(s, 1, 1, 1)) glNode.scale = [s[0], s[1], s[2]];
}

/**
 * Export a Gelatin scene (from `createScene` or `loadGLB`) OR `{ objects, materials, skins, animations }`
 * into a spec-compliant, 4-byte-aligned GLB 2.0 binary `Uint8Array`.
 *
 * @param {object} sceneOrAsset
 * @param {object} [opts={}]
 * @returns {Uint8Array}
 */
export function exportGLB(sceneOrAsset, opts = {}) {
  if (!sceneOrAsset || typeof sceneOrAsset !== 'object') {
    throw new TypeError('exportGLB requires a Gelatin scene or asset descriptor');
  }
  warnUnknownKeys(opts, EXPORT_OPTIONS, 'exportGLB options');

  // Unwrap loadGLB() result or accept bare mesh / scene descriptor
  const src = sceneOrAsset.scene && Array.isArray(sceneOrAsset.scene.objects)
    ? sceneOrAsset.scene
    : sceneOrAsset;

  const isBareMesh = Boolean(src.positions && !Array.isArray(src.objects));
  if (!isBareMesh && ![src.objects, src.scatterLayers, src.nodes].some(Array.isArray)) {
    throw new TypeError('exportGLB found nothing to export: pass a scene from createScene() or loadGLB(), or a mesh');
  }
  const inputObjects = isBareMesh
    ? [{ id: src.name ?? 'mesh_0', mesh: src, materialIndex: 0 }]
    : (src.objects ?? []);
  const inputMaterials = Array.isArray(src.materials) ? [...src.materials] : [];
  const inputSkins = Array.isArray(src.skins) ? [...src.skins] : (Array.isArray(sceneOrAsset.skins) ? [...sceneOrAsset.skins] : []);
  const inputAnimations = Array.isArray(src.animations) ? [...src.animations] : (Array.isArray(sceneOrAsset.animations) ? [...sceneOrAsset.animations] : []);
  const inputTextures = Array.isArray(src.textures) ? [...src.textures] : (Array.isArray(sceneOrAsset.textures) ? [...sceneOrAsset.textures] : []);
  const inputNodes = Array.isArray(src.nodes) ? src.nodes : (Array.isArray(sceneOrAsset.nodes) ? sceneOrAsset.nodes : null);
  const inputScatter = Array.isArray(src.scatterLayers) ? src.scatterLayers : [];
  const inputLights = Array.isArray(src.lights) ? src.lights : (Array.isArray(sceneOrAsset.lights) ? sceneOrAsset.lights : []);
  const inputCameras = Array.isArray(src.cameras) ? src.cameras : (Array.isArray(sceneOrAsset.cameras) ? sceneOrAsset.cameras : []);
  const inputVariants = Array.isArray(src.materialVariants) ? src.materialVariants : (Array.isArray(sceneOrAsset.materialVariants) ? sceneOrAsset.materialVariants : []);

  const builder = new BinaryBufferBuilder();
  const extensionsUsed = new Set();
  const extensionsRequired = new Set();
  const inputExtRequired = Array.isArray(sceneOrAsset.extensionsRequired)
    ? sceneOrAsset.extensionsRequired
    : (Array.isArray(src.extensionsRequired) ? src.extensionsRequired : []);

  // 1. Export embedded & inline textures/images
  const glImages = [];
  const glTextures = [];
  const glSamplers = [];
  const imageBytesCache = new Map();
  const inlineTexCache = new Map();
  const textureIndexRemap = new Map();

  function addTextureFromRawBytes(rawBytes, mimeType, { name = undefined, sampler = undefined, cacheKey = undefined } = {}) {
    const u8 = toUint8View(rawBytes);
    const resolvedMime = mimeType ?? detectImageMimeType(u8, undefined, 'image/png');
    const isKtx2Img = resolvedMime === 'image/ktx2' || isKTX2(u8);
    const isWebpImg = resolvedMime === 'image/webp';
    const isAvifImg = resolvedMime === 'image/avif';

    const key = cacheKey ?? u8;
    let imgIdx = imageBytesCache.get(key);
    if (imgIdx === undefined) {
      const bvIdx = builder.addBufferViewFromBytes(u8, { align: 4 });
      imgIdx = glImages.length;
      const imgEntry = {
        bufferView: bvIdx,
        mimeType: isKtx2Img ? 'image/ktx2' : resolvedMime,
      };
      if (name) imgEntry.name = name;
      glImages.push(imgEntry);
      imageBytesCache.set(key, imgIdx);
    }

    let texEntry;
    if (isKtx2Img) {
      texEntry = { extensions: { KHR_texture_basisu: { source: imgIdx } } };
      extensionsUsed.add('KHR_texture_basisu');
      extensionsRequired.add('KHR_texture_basisu');
    } else if (isWebpImg) {
      texEntry = { extensions: { EXT_texture_webp: { source: imgIdx } } };
      extensionsUsed.add('EXT_texture_webp');
      extensionsRequired.add('EXT_texture_webp');
    } else if (isAvifImg) {
      texEntry = { extensions: { EXT_texture_avif: { source: imgIdx } } };
      extensionsUsed.add('EXT_texture_avif');
      extensionsRequired.add('EXT_texture_avif');
    } else {
      texEntry = { source: imgIdx };
    }
    if (name) texEntry.name = name;
    if (sampler && typeof sampler === 'object') {
      const sIdx = glSamplers.length;
      glSamplers.push({ ...sampler });
      texEntry.sampler = sIdx;
    }
    const newTexIdx = glTextures.length;
    glTextures.push(texEntry);
    return newTexIdx;
  }

  function resolveInlineTextureBytes(srcObj) {
    if (!srcObj || typeof srcObj !== 'object') return null;
    const rawBin = srcObj.bytes ?? srcObj.ktx2?.bytes ?? null;
    if (rawBin && (rawBin instanceof ArrayBuffer || ArrayBuffer.isView(rawBin)) && rawBin.byteLength > 0) {
      const u8 = toUint8View(rawBin);
      const mimeType = srcObj.mimeType ?? detectImageMimeType(u8, srcObj.uri, 'image/png');
      return { bytes: u8, mimeType, cacheKey: rawBin };
    }
    const rgbaBuf = srcObj.rgba ?? srcObj.data ?? null;
    if (rgbaBuf && srcObj.width > 0 && srcObj.height > 0) {
      const pngBytes = encodePNG(rgbaBuf, srcObj.width, srcObj.height);
      return { bytes: pngBytes, mimeType: 'image/png', cacheKey: rgbaBuf };
    }
    const drawable = srcObj.bitmap ?? (isDrawableImage(srcObj) ? srcObj : (isDrawableImage(srcObj.image) ? srcObj.image : null));
    if (drawable) {
      const pngBytes = extractDrawableToPNG(drawable);
      if (pngBytes) {
        return { bytes: pngBytes, mimeType: 'image/png', cacheKey: drawable };
      }
      console.warn('[Gelatin/gltf] exportGLB: unable to rasterize inline drawable texture (no 2D canvas available in this runtime).');
    }
    return srcObj.image && !drawable ? resolveInlineTextureBytes(srcObj.image) : null;
  }

  function embedInlineTexture(ref) {
    if (!ref || typeof ref !== 'object') return null;
    if (inlineTexCache.has(ref)) return inlineTexCache.get(ref);
    const resolved = resolveInlineTextureBytes(ref);
    if (!resolved) return null;
    if (inlineTexCache.has(resolved.cacheKey)) {
      const existing = inlineTexCache.get(resolved.cacheKey);
      inlineTexCache.set(ref, existing);
      return existing;
    }
    const newTexIdx = addTextureFromRawBytes(resolved.bytes, resolved.mimeType, {
      name: ref.textureName ?? ref.name,
      sampler: ref.sampler,
      cacheKey: resolved.cacheKey,
    });
    inlineTexCache.set(resolved.cacheKey, newTexIdx);
    inlineTexCache.set(ref, newTexIdx);
    return newTexIdx;
  }

  for (let i = 0; i < inputTextures.length; i++) {
    const tex = inputTextures[i];
    if (!tex) continue;
    const resolved = resolveInlineTextureBytes(tex);
    if (!resolved) continue;
    const newTexIdx = addTextureFromRawBytes(resolved.bytes, resolved.mimeType, {
      name: tex.name,
      sampler: tex.sampler,
      cacheKey: resolved.cacheKey,
    });
    textureIndexRemap.set(i, newTexIdx);
  }

  // 2. Collect & export materials (including inline object materials not in inputMaterials)
  const materialMap = new Map();
  const allMaterials = [];

  function registerMaterial(matObj) {
    if (materialMap.has(matObj)) return materialMap.get(matObj);
    const idx = allMaterials.length;
    allMaterials.push(matObj);
    materialMap.set(matObj, idx);
    return idx;
  }

  inputMaterials.forEach((m, i) => { allMaterials.push(m); if (!materialMap.has(m)) materialMap.set(m, i); });

  // The entries of a list of variant mappings that can be used; the export goes on without the others.
  function usableMappings(list) {
    if (inputVariants.length === 0) return [];
    return [list ?? []].flat().filter((m) => {
      const usable = m?.materialIndex !== undefined && Array.isArray(m.variants);
      if (!usable) warnOnce('exportGLB: an entry of variantMappings is left out. It has to be { materialIndex, variants: [index, ...] }.');
      return usable && m.variants.length > 0;
    });
  }

  // The same choice the renderers make: the object's own material, else the listed one, else the first in the scene.
  const plain = { name: 'default' };
  function materialIndexOf(obj, what) {
    const ref = obj.material ?? obj.materialIndex;
    const found = ref && typeof ref === 'object' ? ref : findMaterial({ materials: inputMaterials }, ref ?? 0);
    // The file lists the variants beside the default material, so one that is switched on does not take its place.
    const variant = usableMappings(obj.variantMappings).find((v) => v.variants.includes(obj.activeVariant));
    const base = inputMaterials[obj.defaultMaterialIndex];
    if (variant && base && found === inputMaterials[variant.materialIndex]) return registerMaterial(base);
    if (!found && ref != null && !(ref === 0 && inputMaterials.length === 0)) {
      console.warn(`[Gelatin/gltf] exportGLB: ${what} uses material ${JSON.stringify(ref)}, which is not in the scene; exporting it with the default material.`);
    }
    return registerMaterial(found ?? plain);
  }

  // Hidden things are left out, unless asked for.
  function shown(entry, what) {
    if (!entry?.mesh) {
      console.warn(`[Gelatin/gltf] exportGLB: ${what} has no mesh and is left out.`);
      return false;
    }
    const { positions, indices } = entry.mesh;
    let broken = positions?.length >= 3 && positions.length % 3 === 0 ? null : 'has no list of positions, three numbers each';
    for (let k = 0; !broken && k < positions.length; k++) if (!Number.isFinite(positions[k])) broken = `has a position that is not a number (${positions[k]} at ${k})`;
    for (let k = 0; !broken && k < indices?.length; k++) if (!(indices[k] * 3 < positions.length)) broken = `has index ${indices[k]}, but only ${positions.length / 3} vertices`;
    if (broken) throw new Error(`exportGLB: the mesh of ${what} ${broken}`);
    if (entry.visible !== false || opts.includeHidden) return true;
    console.warn(`[Gelatin/gltf] exportGLB: omitting hidden ${what} (visible: false; pass opts.includeHidden: true to export).`);
    return false;
  }

  // Every material has to be known before they are written
  const exported = [];
  inputObjects.forEach((obj, i) => {
    const what = `object "${obj?.id ?? obj?.name ?? i}"`;
    if (shown(obj, what)) exported.push({ obj, matIdx: materialIndexOf(obj, what) });
  });
  const scatter = [];
  inputScatter.forEach((sl, i) => {
    const what = `scatter layer "${sl?.id ?? i}"`;
    if (!shown(sl, what)) return;
    const own = sl.material !== undefined || sl.materialIndex !== undefined ? materialIndexOf(sl, what) : null;
    if (sl.instanceTransforms?.translations) {
      scatter.push({ sl, matIdx: own ?? materialIndexOf({}, what), transforms: sl.instanceTransforms });
      return;
    }
    // Each record can name a material of its own; instances in one node share one, so there is a node for each.
    const groups = new Map();
    for (const r of Array.isArray(sl.records) ? sl.records : sl.records ? unpackCompactScatter(sl.records) : []) {
      const matIdx = r.materialId > 0 || own === null ? materialIndexOf({ materialIndex: r.materialId ?? 0 }, what) : own;
      if (!groups.has(matIdx)) groups.set(matIdx, []);
      groups.get(matIdx).push(r);
    }
    for (const [matIdx, recs] of groups) {
      scatter.push({
        sl,
        matIdx,
        transforms: {
          translations: Float32Array.from(recs.flatMap((r) => r.pos ?? [0, 0, 0])),
          rotations: Float32Array.from(recs.flatMap((r) => r.quat ?? (r.rot ? eulerToQuat(...r.rot) : [0, 0, 0, 1]))),
          scales: Float32Array.from(recs.flatMap((r) => Array(3).fill(r.scale ?? 1))),
        },
      });
    }
  });

  // A glTF texture slot for `ref`, or null when its image cannot be written.
  function textureSlot(ref, m, extra = {}, inheritMaterialTransform = true) {
    if (!ref) return null;
    const index = textureIndexRemap.get(ref.index) ?? embedInlineTexture(ref);
    if (index == null) {
      warnOnce(`exportGLB: a picture of material "${m.name ?? m.id}" is left out. It can write the bytes of a file, pixels { rgba, width, height }, an image or a canvas; load a URL or a Blob first.`);
      return null;
    }
    if (m.wrapS + m.wrapT > 0 && glTextures[index].sampler === undefined) {
      glTextures[index].sampler = glSamplers.push({ wrapS: WRAP_CODES[m.wrapS], wrapT: WRAP_CODES[m.wrapT] }) - 1;
    }
    const out = { index, ...extra };
    if (ref.texCoord) out.texCoord = ref.texCoord;
    const xfSrc = ref.uvTransform
      ?? ((ref.uvOffset || ref.uvScale || ref.uvRotation !== undefined)
        ? { offset: ref.uvOffset ?? [0, 0], scale: ref.uvScale ?? [1, 1], rotation: ref.uvRotation ?? 0 }
        : null)
      ?? ref.extensions?.KHR_texture_transform
      ?? (inheritMaterialTransform ? { offset: m.uvOffset, scale: m.uvScale, rotation: m.uvRotation } : null);
    if (xfSrc) {
      const [u, v] = xfSrc.offset ?? [0, 0];
      const [su, sv] = xfSrc.scale ?? [1, 1];
      const rotation = xfSrc.rotation ?? 0;
      const transform = {
        ...(u !== 0 || v !== 0 ? { offset: [u, v] } : {}),
        ...(su !== 1 || sv !== 1 ? { scale: [su, sv] } : {}),
        ...(rotation !== 0 ? { rotation } : {}),
      };
      if (Object.keys(transform).length > 0) {
        out.extensions = { KHR_texture_transform: transform };
        extensionsUsed.add('KHR_texture_transform');
      }
    }
    return out;
  }

  // The slot of a texture that only an extension has: it does not follow the texture transform of the material.
  const extensionSlot = (ref, m) => textureSlot(ref, m, { scale: ref?.scale, strength: ref?.strength }, false);

  // What clips move on the materials, as "<material>/<extension or property>".
  const movedOnMaterials = new Set();
  for (const anim of inputAnimations) {
    for (const pt of (anim?.pointerTracks ?? [])) {
      const hit = /^\/materials\/(\d+)\/(?:extensions\/)?([^/]+)/.exec(pt?.pointer);
      if (hit) movedOnMaterials.add(`${hit[1]}/${hit[2]}`);
    }
  }

  const glMaterials = allMaterials.map((desc, i) => {
    const m = normalizeMaterial(desc); // what the renderers draw
    const name = m.name ?? `material_${i}`;
    const slot = (key, extra) => {
      const value = textureSlot(m[key], m, extra);
      return value ? { [key]: value } : {};
    };
    const extensionSlots = (...keys) => Object.fromEntries(keys.map((key) => [key, extensionSlot(m[key], m)]).filter(([, value]) => value));
    if (m.fieldGraph) {
      console.warn(`[Gelatin/gltf] exportGLB: material "${name}" uses a procedural fieldGraph; exporting sampled PBR constants only.`);
    }
    if (m.texture !== null && !m.baseColorTexture) {
      console.warn(`[Gelatin/gltf] exportGLB: material "${name}" uses procedural texture "${m.texture}", which has no native glTF representation.`);
    }

    const animated = (part) => movedOnMaterials.has(`${i}/${part}`);
    // glTF splits brightness above 1 off into an extension. Where a clip moves the colour or the strength, the other keeps its own value.
    const apart = animated('emissiveFactor') || animated('KHR_materials_emissive_strength');
    const glow = apart ? m.emissive : m.emissive.map((c) => c * m.emissiveIntensity);
    const brightest = Math.max(1, ...glow);
    const strength = apart ? brightest * m.emissiveIntensity : brightest;
    // On the glass and water layers see-through is a separate choice, which only the description records.
    const alphaMode = m.layer === 'cutout' ? 'MASK'
      : m.layer === 'wboit' ? 'BLEND'
      : m.layer === 'opaque' ? 'OPAQUE'
      : desc.alphaMode ?? (m.opacity < 1 ? 'BLEND' : 'OPAQUE');

    // The settings of each extension. It is written when they do something, and when a clip moves one of them: a fade
    // starts at nothing, and needs the extension and its other settings in the file.
    const extensions = {}, settings = {};
    const extend = (key, used, value) => {
      settings[key] = value;
      if (used || animated(key)) extensions[key] = value;
    };
    extend('KHR_materials_emissive_strength', strength !== 1, { emissiveStrength: strength });
    extend('KHR_materials_ior', m.ior !== 1.5, { ior: m.ior });
    extend('KHR_materials_transmission', m.transmission > 0 || m.transmissionTexture, { transmissionFactor: m.transmission, ...slot('transmissionTexture') });
    // The default tint and dispersion come with the transmission, so a fade to glass needs those of its clear end.
    const glass = animated('KHR_materials_transmission') ? normalizeMaterial({ ...desc, transmission: 1 }) : m;
    // Absorption a per metre is the same as keeping exp(-a * d) of the light over a distance d.
    const strongest = Math.max(...glass.absorption);
    const distance = strongest > 4 ? 4 / strongest : 1;
    extend('KHR_materials_volume', strongest > 0 || (glass.thickness > 0 && (glass.transmission > 0 || desc.thickness != null)), {
      thicknessFactor: glass.thickness,
      ...(strongest > 0 ? { attenuationDistance: distance, attenuationColor: glass.absorption.map((a) => Math.exp(-a * distance)) } : {}),
    });
    extend('KHR_materials_dispersion', glass.dispersion > 0, { dispersion: glass.dispersion });
    // glTF has no negative strength: it is the same stretch turned by 90 degrees.
    extend('KHR_materials_anisotropy', m.anisotropy !== 0, {
      anisotropyStrength: Math.abs(m.anisotropy),
      anisotropyRotation: m.anisoAngle + (m.anisotropy < 0 ? Math.PI / 2 : 0),
    });
    extend('KHR_materials_clearcoat', m.clearcoat > 0, { clearcoatFactor: m.clearcoat, clearcoatRoughnessFactor: m.clearcoatRoughness });
    extend('KHR_materials_unlit', m.unlit, {});
    extend('KHR_materials_sheen', m.sheenColor.some((c) => c > 0) || m.sheenRoughness > 0 || m.sheenColorTexture || m.sheenRoughnessTexture, {
      sheenColorFactor: [...m.sheenColor], sheenRoughnessFactor: m.sheenRoughness, ...extensionSlots('sheenColorTexture', 'sheenRoughnessTexture'),
    });
    extend('KHR_materials_iridescence', m.iridescence > 0 || m.iridescenceTexture || m.iridescenceThicknessTexture, {
      iridescenceFactor: m.iridescence,
      iridescenceIor: m.iridescenceIor,
      iridescenceThicknessMinimum: m.iridescenceThicknessRange[0],
      iridescenceThicknessMaximum: m.iridescenceThicknessRange[1],
      ...extensionSlots('iridescenceTexture', 'iridescenceThicknessTexture'),
    });
    extend('KHR_materials_specular', m.specularFactor !== 1 || m.specularColor.some((c) => c !== 1), {
      specularFactor: m.specularFactor, specularColorFactor: [...m.specularColor],
    });
    // A texture that an extension has besides its factors: the extension may not be there yet when they are all zero.
    const addTexture = (name, key) => {
      const value = extensionSlot(m[key], m);
      if (value) extensions[name] = { ...settings[name], [key]: value };
    };
    addTexture('KHR_materials_anisotropy', 'anisotropyTexture');
    addTexture('KHR_materials_volume', 'thicknessTexture');
    addTexture('KHR_materials_clearcoat', 'clearcoatNormalTexture');

    // What the material keeps in glTF form. A setting wins over its copy in here: the setting is what is drawn and
    // edited, and a copy made by the importer is stale even when the setting was deleted.
    for (const [name, value] of Object.entries(desc.extensions ?? {})) {
      const handled = HANDLED_MATERIAL_EXTS.has(name), kept = {}, replaced = {};
      for (const [key, v] of Object.entries(value ?? {})) {
        const setting = EXTENSION_SETTINGS[key] ?? key.replace(/Factor$/, '');
        // The specularFactor of specular-glossiness is a colour, and no setting stands for it.
        if (handled && setting in m && name !== 'KHR_materials_pbrSpecularGlossiness') {
          if (IMPORTED_EXTENSIONS.get(value)?.[key] === v) continue;
          if (setting in desc) {
            replaced[key] = settings[name][key];
            continue;
          }
        }
        if (!key.endsWith('Texture') || !v || typeof v !== 'object') kept[key] = v;
        else {
          const slotVal = extensionSlot(v, m);
          if (slotVal) kept[key] = slotVal;
        }
      }
      if (!handled || Object.keys(kept).length > 0) extensions[name] = { ...replaced, ...extensions[name], ...kept };
    }
    for (const key of Object.keys(extensions)) extensionsUsed.add(key);

    return {
      name,
      pbrMetallicRoughness: {
        baseColorFactor: [...m.color, m.opacity],
        metallicFactor: m.metallic,
        roughnessFactor: m.roughness,
        ...slot('baseColorTexture'),
        ...slot('metallicRoughnessTexture'),
      },
      ...slot('normalTexture', m.normalStrength !== 1 ? { scale: m.normalStrength } : {}),
      ...slot('occlusionTexture', m.aoStrength !== 1 ? { strength: m.aoStrength } : {}),
      ...slot('emissiveTexture'),
      ...(glow.some((c) => c > 0) ? { emissiveFactor: glow.map((c) => c / brightest) } : {}),
      ...(alphaMode !== 'OPAQUE' ? { alphaMode } : {}),
      ...(alphaMode === 'MASK' ? { alphaCutoff: m.alphaCutoff || (desc.alphaCutoff ?? 0.5) } : {}),
      ...(m.doubleSided ? { doubleSided: true } : {}),
      ...(Object.keys(extensions).length > 0 ? { extensions } : {}),
    };
  });

  // 3. Mesh primitive accessor packer (caches geometry accessors per mesh instance)
  const meshAccessorsCache = new Map();

  function buildPrimitiveFromMesh(mesh, materialIndex, variantMappings = null) {
    let cached = meshAccessorsCache.get(mesh);
    if (!cached) {
      const pos = mesh.positions instanceof Float32Array ? mesh.positions : new Float32Array(mesh.positions);
      const vertexCount = (pos.length / 3) | 0;
      const attributes = {};

      attributes.POSITION = builder.addAccessor(pos, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'VEC3',
        target: TARGET_ARRAY_BUFFER,
        includeMinMax: true,
      });

      if (mesh.hasNormals !== false && mesh.normals && mesh.normals.length >= vertexCount * 3) {
        const nrm = mesh.normals instanceof Float32Array ? mesh.normals : new Float32Array(mesh.normals);
        attributes.NORMAL = builder.addAccessor(nrm, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC3',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      const uvSrc = mesh.uvs;
      if (uvSrc && uvSrc.length >= vertexCount * 2) {
        const uv = uvSrc instanceof Float32Array ? uvSrc : new Float32Array(uvSrc);
        attributes.TEXCOORD_0 = builder.addAccessor(uv, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC2',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.uvs1 && mesh.uvs1.length >= vertexCount * 2) {
        const uv1 = mesh.uvs1 instanceof Float32Array ? mesh.uvs1 : new Float32Array(mesh.uvs1);
        attributes.TEXCOORD_1 = builder.addAccessor(uv1, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC2',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.tangents && mesh.tangents.length >= vertexCount * 4) {
        const tan = mesh.tangents instanceof Float32Array ? mesh.tangents : new Float32Array(mesh.tangents);
        attributes.TANGENT = builder.addAccessor(tan, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: 'VEC4',
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.colors && mesh.colors.length >= vertexCount * 3) {
        const col = mesh.colors instanceof Float32Array ? mesh.colors : new Float32Array(mesh.colors);
        const colType = col.length >= vertexCount * 4 ? 'VEC4' : 'VEC3';
        attributes.COLOR_0 = builder.addAccessor(col, {
          componentType: COMPONENT_TYPES.FLOAT,
          type: colType,
          target: TARGET_ARRAY_BUFFER,
        });
      }

      if (mesh.skinOffsets && mesh.skinJointIds && mesh.skinJointWeights && mesh.skinOffsets.length >= vertexCount + 1) {
        const offs = mesh.skinOffsets, jIds = mesh.skinJointIds, jWgts = mesh.skinJointWeights;
        let maxInf = 0;
        for (let v = 0; v < vertexCount; v++) {
          const n = offs[v + 1] - offs[v];
          if (n > maxInf) maxInf = n;
        }
        const numSets = Math.max(1, Math.ceil(maxInf / 4));
        const jSets = Array.from({ length: numSets }, () => new Uint16Array(vertexCount * 4));
        const wSets = Array.from({ length: numSets }, () => new Float32Array(vertexCount * 4));
        const vPairs = [];
        for (let v = 0; v < vertexCount; v++) {
          vPairs.length = 0;
          let sum = 0;
          for (let k = offs[v], end = offs[v + 1]; k < end; k++) {
            const w = jWgts[k];
            if (Number.isFinite(w) && w > 0) {
              vPairs.push([Math.max(0, jIds[k] | 0), w]);
              sum += w;
            }
          }
          if (sum <= 0) {
            jSets[0][v * 4] = 0;
            wSets[0][v * 4] = 1;
            continue;
          }
          vPairs.sort((a, b) => b[1] - a[1]);
          const invSum = 1 / sum;
          for (let i = 0; i < vPairs.length; i++) {
            const s = i >> 2, c = i & 3;
            jSets[s][v * 4 + c] = vPairs[i][0];
            wSets[s][v * 4 + c] = vPairs[i][1] * invSum;
          }
        }
        for (let s = 0; s < numSets; s++) {
          attributes[`JOINTS_${s}`] = builder.addAccessor(jSets[s], {
            componentType: COMPONENT_TYPES.UNSIGNED_SHORT,
            type: 'VEC4',
            target: TARGET_ARRAY_BUFFER,
          });
          attributes[`WEIGHTS_${s}`] = builder.addAccessor(wSets[s], {
            componentType: COMPONENT_TYPES.FLOAT,
            type: 'VEC4',
            target: TARGET_ARRAY_BUFFER,
          });
        }
      } else {
        if (mesh.joints && mesh.joints.length >= vertexCount * 4) {
          const jnt = mesh.joints instanceof Uint16Array ? mesh.joints : Uint16Array.from(mesh.joints);
          attributes.JOINTS_0 = builder.addAccessor(jnt, {
            componentType: COMPONENT_TYPES.UNSIGNED_SHORT,
            type: 'VEC4',
            target: TARGET_ARRAY_BUFFER,
          });
        }
        if (mesh.weights && mesh.weights.length >= vertexCount * 4) {
          const wgt = mesh.weights instanceof Float32Array ? mesh.weights : new Float32Array(mesh.weights);
          attributes.WEIGHTS_0 = builder.addAccessor(wgt, {
            componentType: COMPONENT_TYPES.FLOAT,
            type: 'VEC4',
            target: TARGET_ARRAY_BUFFER,
          });
        }
      }

      let indicesAccessor;
      if (mesh.indices && mesh.indices.length > 0) {
        let maxIdx = 0;
        for (let k = 0; k < mesh.indices.length; k++) {
          if (mesh.indices[k] > maxIdx) maxIdx = mesh.indices[k];
        }
        // Per glTF 2.0 spec, 0xFFFF (65535) is reserved as primitive restart in UNSIGNED_SHORT
        if (maxIdx < 65535) {
          const idx16 = mesh.indices instanceof Uint16Array ? mesh.indices : Uint16Array.from(mesh.indices);
          indicesAccessor = builder.addAccessor(idx16, {
            componentType: COMPONENT_TYPES.UNSIGNED_SHORT,
            type: 'SCALAR',
            target: TARGET_ELEMENT_ARRAY_BUFFER,
          });
        } else {
          const idx32 = mesh.indices instanceof Uint32Array ? mesh.indices : Uint32Array.from(mesh.indices);
          indicesAccessor = builder.addAccessor(idx32, {
            componentType: COMPONENT_TYPES.UNSIGNED_INT,
            type: 'SCALAR',
            target: TARGET_ELEMENT_ARRAY_BUFFER,
          });
        }
      }

      const hasDenseTargets = Boolean(mesh.morphTargets?.some((t) => t && (t.positions || t.normals || t.tangents)));
      let rawTargets = hasDenseTargets ? mesh.morphTargets : null;
      if (!rawTargets && mesh.morphOffsets && mesh.morphTargetIds && mesh.morphPosDeltas && mesh.morphOffsets.length >= vertexCount + 1) {
        const offs = mesh.morphOffsets, tIds = mesh.morphTargetIds, pD = mesh.morphPosDeltas, nD = mesh.morphNormDeltas;
        let maxT = Math.max(mesh.morphWeights?.length ?? 0, mesh.morphTargetNames?.length ?? 0, mesh.morphTargets?.length ?? 0) - 1;
        for (let k = 0; k < tIds.length; k++) if (tIds[k] > maxT) maxT = tIds[k];
        if (maxT >= 0) {
          rawTargets = Array.from({ length: maxT + 1 }, () => ({
            positions: new Float32Array(vertexCount * 3),
            ...(nD ? { normals: new Float32Array(vertexCount * 3) } : {}),
          }));
          for (let v = 0; v < vertexCount; v++) {
            const vo = v * 3;
            for (let k = offs[v], end = offs[v + 1]; k < end; k++) {
              const t = rawTargets[tIds[k]];
              if (!t) continue;
              const ko = k * 3;
              t.positions[vo] += pD[ko]; t.positions[vo + 1] += pD[ko + 1]; t.positions[vo + 2] += pD[ko + 2];
              if (nD && t.normals) {
                t.normals[vo] += nD[ko]; t.normals[vo + 1] += nD[ko + 1]; t.normals[vo + 2] += nD[ko + 2];
              }
            }
          }
        }
      }
      let targets = null;
      if (rawTargets) {
        const useSparseMorphs = opts.sparseMorphs !== false;
        targets = rawTargets.map((t) => {
          const gt = {};
          if (t.positions) gt.POSITION = builder.addMorphDeltaAccessor(t.positions, { includeMinMax: true, sparseMorphs: useSparseMorphs });
          if (t.normals) gt.NORMAL = builder.addMorphDeltaAccessor(t.normals, { includeMinMax: false, sparseMorphs: useSparseMorphs });
          if (t.tangents) gt.TANGENT = builder.addMorphDeltaAccessor(t.tangents, { includeMinMax: false, sparseMorphs: useSparseMorphs });
          return gt;
        });
      }

      let mode = PRIMITIVE_MODES.TRIANGLES;
      if (mesh.topology === 'point-list') {
        mode = PRIMITIVE_MODES.POINTS;
      } else if (mesh.topology === 'line-list') {
        mode = PRIMITIVE_MODES.LINES;
      } else if (mesh.topology === 'line-strip') {
        mode = PRIMITIVE_MODES.LINE_STRIP;
      }

      cached = { attributes, indicesAccessor, targets, mode };
      meshAccessorsCache.set(mesh, cached);
    }

    const prim = {
      attributes: { ...cached.attributes },
      mode: cached.mode,
    };
    if (cached.indicesAccessor !== undefined) prim.indices = cached.indicesAccessor;
    if (materialIndex !== undefined && materialIndex !== null && materialIndex >= 0) prim.material = materialIndex;
    if (cached.targets) prim.targets = cached.targets;
    const mappings = usableMappings(variantMappings).map((m) => ({ material: m.materialIndex, variants: [...m.variants] }));
    if (mappings.length > 0) {
      prim.extensions = { KHR_materials_variants: { mappings } };
      extensionsUsed.add('KHR_materials_variants');
    }
    return prim;
  }

  // 4. Determine which node indices are targeted by animations (must use TRS, never `matrix`)
  const animatedNodeSet = new Set();
  for (const anim of inputAnimations) {
    for (const track of (anim.tracks ?? [])) {
      const tRef = track.targetNode ?? track.target;
      if (typeof tRef === 'number') animatedNodeSet.add(tRef);
    }
    for (const pt of (anim.pointerTracks ?? [])) {
      const m = typeof pt?.pointer === 'string' ? /^\/nodes\/(\d+)\/(translation|rotation|scale|weights)$/.exec(pt.pointer) : null;
      if (m) animatedNodeSet.add(Number(m[1]));
    }
  }

  // 5. Export cameras, before the nodes that point at them
  const glCameras = [];
  const cameraIndex = new Map();
  for (let ci = 0; ci < inputCameras.length; ci++) {
    const cam = inputCameras[ci];
    if (!cam) continue;
    if (cam.type === 'orthographic' && (cam.orthographic || (cam.xmag !== undefined && cam.ymag !== undefined))) {
      const o = cam.orthographic ?? cam;
      cameraIndex.set(ci, glCameras.length);
      glCameras.push({
        ...(cam.name ? { name: cam.name } : {}),
        type: 'orthographic',
        orthographic: {
          xmag: o.xmag ?? 1,
          ymag: o.ymag ?? 1,
          znear: o.znear ?? 0.01,
          zfar: o.zfar ?? 1000,
        },
      });
    } else if (cam.type === 'perspective' || cam.perspective || cam.yfov !== undefined) {
      const p = cam.perspective ?? cam;
      const persp = {
        yfov: p.yfov ?? 0.7853981633974483,
        znear: p.znear ?? 0.01,
      };
      if (p.aspectRatio !== undefined && p.aspectRatio !== null) persp.aspectRatio = p.aspectRatio;
      if (p.zfar !== undefined && p.zfar !== null) persp.zfar = p.zfar;
      cameraIndex.set(ci, glCameras.length);
      glCameras.push({
        ...(cam.name ? { name: cam.name } : {}),
        type: 'perspective',
        perspective: persp,
      });
    }
  }

  // 6. Build glTF Meshes & Nodes
  const glMeshes = [];
  const glNodes = [];
  const nodeNameToIndex = new Map();

  function addNode(glNode) {
    const idx = glNodes.length;
    glNodes.push(glNode);
    if (glNode.name && !nodeNameToIndex.has(glNode.name)) nodeNameToIndex.set(glNode.name, idx);
    return idx;
  }

  function resolveTargetNames(mesh, count) {
    if (!mesh || !(count > 0)) return null;
    const fromArr = Array.isArray(mesh.morphTargetNames) ? mesh.morphTargetNames : null;
    const fromTargets = Array.isArray(mesh.morphTargets) ? mesh.morphTargets : null;
    const fromExtras = Array.isArray(mesh.extras?.targetNames) ? mesh.extras.targetNames : null;
    let hasAny = false;
    const out = new Array(count);
    for (let i = 0; i < count; i++) {
      const candidate = (typeof fromArr?.[i] === 'string' && fromArr[i].length > 0) ? fromArr[i]
        : (typeof fromTargets?.[i]?.name === 'string' && fromTargets[i].name.length > 0) ? fromTargets[i].name
          : (typeof fromExtras?.[i] === 'string' && fromExtras[i].length > 0) ? fromExtras[i]
            : null;
      if (candidate !== null) hasAny = true;
      out[i] = candidate ?? `target_${i}`;
    }
    return hasAny ? out : null;
  }

  function addMesh(name, entries) {
    const glMesh = { name, primitives: entries.map(({ obj, matIdx }) => buildPrimitiveFromMesh(obj.mesh, matIdx, obj.variantMappings)) };
    const weights = entries[0].obj.mesh.morphWeights;
    if (weights?.length) glMesh.weights = Array.from(weights);
    const tCount = glMesh.primitives[0]?.targets?.length ?? 0;
    if (tCount > 0) {
      let targetNames = null;
      for (let i = 0; i < entries.length && !targetNames; i++) {
        targetNames = resolveTargetNames(entries[i].obj.mesh, tCount);
      }
      if (targetNames) glMesh.extras = { ...(glMesh.extras ?? {}), targetNames };
    }
    return glMeshes.push(glMesh) - 1;
  }

  function skinIndexOf(obj) {
    const ref = obj.skinIndex ?? obj.skin;
    if (typeof ref === 'number') return ref >= 0 ? ref : undefined;
    if (ref && typeof ref === 'object') {
      if (!inputSkins.includes(ref)) inputSkins.push(ref);
      return inputSkins.indexOf(ref);
    }
    return (obj.mesh.joints || obj.mesh.skinOffsets) && inputSkins.length === 1 ? 0 : undefined;
  }

  // A node of its own for one object. `local` replaces the object's placement when it gets a parent.
  function addObjectNode({ obj, matIdx }, local = null) {
    const name = obj.id ?? obj.name ?? `node_${glNodes.length}`;
    const glNode = { name, mesh: addMesh(name, [{ obj, matIdx }]) };
    writeTransformToGltfNode(
      glNode,
      local ? { matrix: local } : entryTransform(obj),
      animatedNodeSet.has(glNodes.length),
    );
    const skin = skinIndexOf(obj);
    if (skin !== undefined) {
      glNode.skin = skin;
      placeSkin(skin, obj);
    }
    if (obj.morphWeights?.length) glNode.weights = Array.from(obj.morphWeights);
    if (obj.visible === false) {
      glNode.extensions = { ...glNode.extensions, KHR_node_visibility: { visible: false } };
      extensionsUsed.add('KHR_node_visibility');
    }
    return addNode(glNode);
  }

  // glTF puts a skinned mesh where its joints are and ignores the node that holds it, so the joints have to carry the placement.
  const skinPlacement = new Map();
  function placeSkin(index, obj) {
    const skin = inputSkins[index], world = entryTransform(obj).matrix;
    const matrix = skin?.invMeshMatrix ? mat4.multiply(world, skin.invMeshMatrix) : world;
    if (!skinPlacement.has(index)) skinPlacement.set(index, matrix);
    else if (!matricesClose(skinPlacement.get(index), matrix)) {
      console.warn(`[Gelatin/gltf] exportGLB: skinned object "${obj.id}" shares its skeleton with one that stands elsewhere; glTF draws both in the same place. Give each its own skin.`);
    }
  }

  const sourceNodes = inputNodes ?? [];
  const onNode = sourceNodes.map(() => []);
  const ownNode = [];
  for (const entry of exported) (onNode[entry.obj.nodeIndex] ?? ownNode).push(entry);

  // glTF hides a node with everything below it, a scene hides one object at a time. So the flag of a node gives way to
  // whatever is shown in its branch, and what is hidden there gets a node and a flag of its own.
  const showing = new Set();
  const showBranch = (i) => { for (let p = i; sourceNodes[p] && !showing.has(p); p = sourceNodes[p].parent) showing.add(p); };
  for (const { obj } of exported) if (obj.visible !== false) showBranch(obj.nodeIndex);
  for (const { sl } of scatter) if (sl.visible !== false) showBranch(sl.nodeIndex);
  for (const light of inputLights) if (light && light.enabled !== false) showBranch(light.nodeIndex);
  const hiddenFromAbove = (i) => {
    for (let p = sourceNodes[i].parent, k = 0; sourceNodes[p] && k < sourceNodes.length; p = sourceNodes[p].parent, k++) {
      if (sourceNodes[p].visible === false && !showing.has(p)) return true;
    }
    return false;
  };

  // Imported nodes keep their index, parent and rest transform, because skins and clips refer to them.
  // An object still where its node puts it becomes part of the node's mesh; one that was moved, is hidden
  // beside something shown, or is one of several instances, becomes a child node.
  const posed = new Set(inputAnimations.flatMap((a) => (a?.tracks ?? []).filter((t) => t?.path === 'weights').map((t) => t.targetNode)));
  const moved = [];
  sourceNodes.forEach((n, i) => {
    const glNode = {};
    if (n.name) glNode.name = n.name;
    if (n.children?.length > 0) glNode.children = [...n.children];
    writeTransformToGltfNode(
      glNode,
      { pos: n.translation, quat: n.rotation, scale: n.scale, matrix: n.hasMatrix ? n.localMatrix : null },
      animatedNodeSet.has(i),
    );

    let hidden; // the first object that is apart from the node only because it is hidden
    const inPlace = onNode[i].filter((entry) => {
      const { obj } = entry;
      const skin = inputSkins[obj.skinIndex];
      const world = entryTransform(obj).matrix;
      if (skin && !matricesClose(skin.invMeshMatrix ? mat4.invert(skin.invMeshMatrix) : mat4.identity(), world)) {
        console.warn(`[Gelatin/gltf] exportGLB: skinned object "${obj.id}" was moved, but glTF places skinned meshes by their joints; it is exported where its skeleton is.`);
      }
      const still = Boolean(skin) || matricesClose(n.worldMatrix, world);
      if (still && (obj.visible !== false || !showing.has(i))) return true;
      if (still) hidden ??= obj;
      moved.push({ entry, i, world, still });
      return false;
    });
    if (inPlace.length > 0) {
      glNode.mesh = addMesh(n.name ?? inPlace[0].obj.id, inPlace);
      const skin = inPlace[0].obj.skinIndex ?? n.skinIndex;
      if (typeof skin === 'number') glNode.skin = skin;
    }
    if (cameraIndex.has(n.camera)) glNode.camera = cameraIndex.get(n.camera);
    else if (typeof n.camera === 'number') {
      console.warn(`[Gelatin/gltf] exportGLB: camera ${n.camera} of node "${n.name}" is not in the scene; pass the whole loaded asset to keep its cameras.`);
    }
    // Where a clip plays, the object holds the weights of the moment and the node those at rest.
    const weights = posed.has(i) ? n.weights : (inPlace[0]?.obj ?? hidden)?.morphWeights ?? n.weights;
    if (weights?.length > 0) glNode.weights = Array.from(weights);
    if (!showing.has(i) && (n.visible === false || (inPlace.length > 0 && !hiddenFromAbove(i)))) {
      glNode.extensions = { ...glNode.extensions, KHR_node_visibility: { visible: false } };
      extensionsUsed.add('KHR_node_visibility');
    }
    addNode(glNode);
  });
  const morphParts = [];
  for (const { entry, i, world, still } of moved) {
    const inverse = invertOrNull(sourceNodes[i].worldMatrix);
    const idx = addObjectNode(entry, inverse ? mat4.multiply(inverse, world) : world);
    if (inverse) (glNodes[i].children ??= []).push(idx);
    if (glMeshes[glNodes[idx].mesh].primitives[0].targets) {
      if (still) glNodes[idx].weights = glNodes[i].weights; // one that was moved keeps its own
      (morphParts[i] ??= []).push(idx);
    }
  }
  // The nodes a clip has to aim at to move the morph weights of node `i`: its objects may have nodes of their own now.
  const morphNodes = (i) => (morphParts[i] ? [...(glNodes[i].mesh === undefined ? [] : [i]), ...morphParts[i]] : [i]);
  for (const entry of ownNode) addObjectNode(entry);

  // 7. Export scatter layers via EXT_mesh_gpu_instancing
  scatter.forEach(({ sl, matIdx, transforms }, s) => {
    const prim = buildPrimitiveFromMesh(sl.mesh, matIdx, sl.variantMappings);
    const meshIdx = glMeshes.length;
    const scatterMesh = { name: sl.id ?? `scatter_mesh_${s}`, primitives: [prim] };
    if (prim.targets?.length > 0) {
      const targetNames = resolveTargetNames(sl.mesh, prim.targets.length);
      if (targetNames) scatterMesh.extras = { targetNames };
    }
    glMeshes.push(scatterMesh);

    const instAttrs = {};
    for (const [name, values, type] of [['TRANSLATION', transforms.translations, 'VEC3'], ['ROTATION', transforms.rotations, 'VEC4'], ['SCALE', transforms.scales, 'VEC3']]) {
      if (values) instAttrs[name] = builder.addAccessor(Float32Array.from(values), { componentType: COMPONENT_TYPES.FLOAT, type });
    }

    extensionsUsed.add('EXT_mesh_gpu_instancing');
    const glNode = {
      name: sl.id ?? `scatter_${s}`,
      mesh: meshIdx,
      extensions: {
        EXT_mesh_gpu_instancing: { attributes: instAttrs },
      },
    };
    if (sl.visible === false) {
      glNode.extensions.KHR_node_visibility = { visible: false };
      extensionsUsed.add('KHR_node_visibility');
    }
    // Instances are stored in world space, so their node has to sit at the origin. The node they came
    // from is reset and reused only when nothing else depends on where it is.
    const host = glNodes[sl.nodeIndex];
    const hostIsFree = host && host.mesh === undefined && host.camera === undefined && !host.children?.length
      && !(sourceNodes[sl.nodeIndex]?.parent >= 0) && !animatedNodeSet.has(sl.nodeIndex)
      && !inputLights.some((l) => l?.nodeIndex === sl.nodeIndex);
    if (hostIsFree) {
      for (const key of ['translation', 'rotation', 'scale', 'matrix']) delete host[key];
      host.mesh = glNode.mesh;
      host.extensions = { ...host.extensions, ...glNode.extensions };
    } else {
      addNode(glNode);
    }
  });

  // Helper to ensure referenced node indices exist (supports scenes created without explicit `scene.nodes`)
  function ensureNodeIndex(ref, fallbackNamePrefix = 'joint') {
    if (typeof ref === 'number' && Number.isInteger(ref) && ref >= 0) {
      while (glNodes.length <= ref) {
        const idx = glNodes.length;
        const name = `${fallbackNamePrefix}_${idx}`;
        glNodes.push({ name });
        if (!nodeNameToIndex.has(name)) nodeNameToIndex.set(name, idx);
      }
      return ref;
    }
    if (typeof ref === 'string') {
      if (nodeNameToIndex.has(ref)) return nodeNameToIndex.get(ref);
      const idx = glNodes.length;
      glNodes.push({ name: ref });
      nodeNameToIndex.set(ref, idx);
      return idx;
    }
    if (ref && typeof ref === 'object') {
      const idx = glNodes.length;
      const name = ref.name ?? `${fallbackNamePrefix}_${idx}`;
      const glNode = { name };
      const rotIsQuat = Array.isArray(ref.rot) || ArrayBuffer.isView(ref.rot) ? ref.rot.length === 4 : false;
      writeTransformToGltfNode(
        glNode,
        {
          pos: ref.translation ?? ref.pos,
          rot: rotIsQuat ? null : ref.rot,
          quat: ref.rotation ?? ref.quat ?? (rotIsQuat ? ref.rot : null),
          scale: ref.scale,
          matrix: ref.localMatrix ?? ref.matrix,
        },
        true,
      );
      glNodes.push(glNode);
      if (!nodeNameToIndex.has(name)) nodeNameToIndex.set(name, idx);
      return idx;
    }
    return null;
  }

  // 8. Export Skins (reuse imported node indices & wire joint.parent -> children for hand-built rigs)
  const glSkins = [];
  const skinRemap = new Map(); // a skin without joints is not written, so the ones after it move up
  const isImportedHierarchy = Boolean(inputNodes && inputNodes.length > 0);
  for (let si = 0; si < inputSkins.length; si++) {
    const skin = inputSkins[si];
    if (!skin || !Array.isArray(skin.joints) || skin.joints.length === 0) continue;

    const jointIndices = skin.joints.map((j, ji) => {
      let idx;
      if (isImportedHierarchy && j && typeof j === 'object' && typeof j.nodeIndex === 'number' && j.nodeIndex >= 0 && j.nodeIndex < glNodes.length) {
        idx = j.nodeIndex;
      } else if (isImportedHierarchy && Array.isArray(skin.jointNodeIndices) && typeof skin.jointNodeIndices[ji] === 'number' && skin.jointNodeIndices[ji] >= 0 && skin.jointNodeIndices[ji] < glNodes.length) {
        idx = skin.jointNodeIndices[ji];
      } else {
        idx = ensureNodeIndex(j, 'joint');
      }
      if (skin.jointNames?.[ji] && glNodes[idx] && (!glNodes[idx].name || String(glNodes[idx].name).startsWith('joint_'))) {
        glNodes[idx].name = skin.jointNames[ji];
        nodeNameToIndex.set(skin.jointNames[ji], idx);
      }
      return idx;
    });

    // Wire JointDescriptor.parent into glTF node `children` arrays so hierarchy is preserved
    if (!isImportedHierarchy) {
      for (let ji = 0; ji < skin.joints.length; ji++) {
        const j = skin.joints[ji];
        if (!j || typeof j !== 'object') continue;
        const pLocal = j.parent;
        if (typeof pLocal === 'number' && pLocal >= 0 && pLocal < jointIndices.length && pLocal !== ji) {
          const parentNodeIdx = jointIndices[pLocal];
          const childNodeIdx = jointIndices[ji];
          const pNode = glNodes[parentNodeIdx];
          if (pNode) {
            if (!Array.isArray(pNode.children)) pNode.children = [];
            if (!pNode.children.includes(childNodeIdx)) pNode.children.push(childNodeIdx);
          }
        }
      }
    }

    const glSkin = {
      name: skin.name ?? `skin_${si}`,
      joints: jointIndices,
    };

    // Joints that nothing else holds go under a node with the placement of the mesh.
    const placement = isImportedHierarchy ? null : skinPlacement.get(si);
    const root = skin.rootMatrix && placement ? mat4.multiply(placement, skin.rootMatrix) : placement;
    if (root && !isNearIdentityMatrix(root)) {
      const held = new Set(glNodes.flatMap((n) => n.children ?? []));
      const holder = { name: `${glSkin.name}_root`, children: [...new Set(jointIndices)].filter((j) => !held.has(j)) };
      writeTransformToGltfNode(holder, { matrix: root });
      addNode(holder);
    }

    const skelRef = skin.skeletonRoot;
    if (skelRef !== undefined && skelRef !== null && (typeof skelRef !== 'number' || skelRef >= 0)) {
      const skelIdx = (isImportedHierarchy && typeof skelRef === 'number' && skelRef < glNodes.length)
        ? skelRef
        : ensureNodeIndex(skelRef, 'skeleton');
      if (skelIdx !== null) glSkin.skeleton = skelIdx;
    }

    let rawIbm = skin.inverseBindMatrices;
    if (!rawIbm && skin.joints.every((j) => j && typeof j === 'object' && j.inverseBindMatrix)) {
      rawIbm = skin.joints.map((j) => j.inverseBindMatrix);
    }
    const ibm = flattenInverseBindMatrices(rawIbm, jointIndices.length);
    if (ibm && ibm.length >= jointIndices.length * 16) {
      glSkin.inverseBindMatrices = builder.addAccessor(ibm, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'MAT4',
      });
    }

    skinRemap.set(si, glSkins.push(glSkin) - 1);
  }
  for (const n of glNodes) {
    if (n.skin === undefined) continue;
    if (!skinRemap.has(n.skin)) {
      console.warn(`[Gelatin/gltf] exportGLB: "${n.name}" uses skin ${n.skin}, which has no joints or is not in the scene; it is exported without a skin.`);
    }
    n.skin = skinRemap.get(n.skin); // undefined is not written
  }

  // 9. Export Animations (standard node channels + KHR_animation_pointer channels)
  const glAnimations = [];
  for (let ai = 0; ai < inputAnimations.length; ai++) {
    const anim = inputAnimations[ai];
    const hasTracks = Array.isArray(anim?.tracks) && anim.tracks.length > 0;
    const hasPointers = Array.isArray(anim?.pointerTracks) && anim.pointerTracks.length > 0;
    if (!hasTracks && !hasPointers) continue;

    const samplers = [];
    const channels = [];
    const pointerNodePaths = new Set();
    if (hasPointers) {
      for (const pt of anim.pointerTracks) {
        const m = typeof pt?.pointer === 'string' ? /^\/nodes\/(\d+)\/(translation|rotation|scale|weights)$/.exec(pt.pointer) : null;
        if (m) pointerNodePaths.add(`${m[1]}:${m[2]}`);
      }
    }

    for (const track of (anim.tracks ?? [])) {
      if (!track || !track.path || !track.times || !track.values) continue;
      let targetNodeIdx = null;
      // Node numbers belong to the file the clip came from, so in an imported scene the name has to agree.
      if (typeof track.targetNode === 'number' && (!isImportedHierarchy || sourceNodes[track.targetNode]?.name === track.target)) {
        targetNodeIdx = ensureNodeIndex(track.targetNode, 'node');
      } else if (
        !isImportedHierarchy &&
        typeof track.target === 'number' &&
        track.path !== 'weights' &&
        glSkins.length > 0 &&
        track.target >= 0 &&
        track.target < glSkins[0].joints.length
      ) {
        targetNodeIdx = glSkins[0].joints[track.target];
      } else {
        targetNodeIdx = ensureNodeIndex(track.target, 'node');
      }
      if (targetNodeIdx === null || pointerNodePaths.has(`${targetNodeIdx}:${track.path}`)) continue;

      const times = track.times instanceof Float32Array ? track.times : Float32Array.from(track.times);
      const values = track.values instanceof Float32Array ? track.values : Float32Array.from(track.values);
      if (times.length === 0 || values.length === 0) continue;

      const valueType =
        track.path === 'rotation' ? 'VEC4'
          : track.path === 'weights' ? 'SCALAR'
          : 'VEC3';

      const inputAcc = builder.addAccessor(times, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: 'SCALAR',
        includeMinMax: true,
      });

      const outputAcc = builder.addAccessor(values, {
        componentType: COMPONENT_TYPES.FLOAT,
        type: valueType,
      });

      const samplerIdx = samplers.length;
      samplers.push({
        input: inputAcc,
        interpolation: track.interpolation ?? 'LINEAR',
        output: outputAcc,
      });

      for (const node of track.path === 'weights' ? morphNodes(targetNodeIdx) : [targetNodeIdx]) {
        channels.push({ sampler: samplerIdx, target: { node, path: track.path } });
      }
    }

    for (const pt of (anim.pointerTracks ?? [])) {
      if (!pt || typeof pt.pointer !== 'string' || !pt.times || !pt.values) continue;
      const times = pt.times instanceof Float32Array ? pt.times : Float32Array.from(pt.times);
      const values = pt.values instanceof Float32Array ? pt.values : Float32Array.from(pt.values);
      if (times.length === 0 || values.length === 0) continue;
      const interp = pt.interpolation ?? 'LINEAR';
      const keys = times.length * (interp === 'CUBICSPLINE' ? 3 : 1);
      const comps = pt.stride ?? (keys > 0 ? Math.round(values.length / keys) : 1);
      const valueType = { 1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4' }[comps] ?? 'SCALAR';
      const samplerIdx = samplers.length;
      samplers.push({
        input: builder.addAccessor(times, { componentType: COMPONENT_TYPES.FLOAT, type: 'SCALAR', includeMinMax: true }),
        interpolation: interp,
        output: builder.addAccessor(values, { componentType: COMPONENT_TYPES.FLOAT, type: valueType }),
      });
      const node = /^\/nodes\/(\d+)\/weights$/.exec(pt.pointer)?.[1];
      for (const pointer of node ? morphNodes(+node).map((n) => `/nodes/${n}/weights`) : [pt.pointer]) {
        channels.push({ sampler: samplerIdx, target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer } } } });
      }
      extensionsUsed.add('KHR_animation_pointer');
    }

    if (channels.length > 0) {
      glAnimations.push({
        name: anim.name ?? `animation_${ai}`,
        channels,
        samplers,
      });
    }
  }

  // 10. Export optional KHR_lights_punctual lights (spot cones + direction rotation)
  const glLights = [];
  inputLights.forEach((light, li) => {
    const l = normalizeLight(light, li);
    if (!l) return;
    const { type, pos } = l, name = light.id ?? light.name ?? `light_${li}`;
    const lightDef = {
      name,
      type,
      color: l.color,
      intensity: l.intensity,
      ...(l.range && type !== 'directional' ? { range: l.range } : {}),
    };
    if (type === 'spot') lightDef.spot = { innerConeAngle: l.innerCone, outerConeAngle: l.outerCone };
    extensionsUsed.add('KHR_lights_punctual');
    const extension = { light: glLights.push(lightDef) - 1 };

    // An imported light stays on its node for as long as it is still where that node puts it. glTF lights shine along -Z.
    const dir = quatFromToUnit([0, 0, -1], l.dir);
    const placement = mat4.compose(pos, type === 'point' ? [0, 0, 0, 1] : dir, [1, 1, 1]);
    const shines = (m) => (type === 'point' ? [0, 0, 0] : vec3.normalize([m[8], m[9], m[10]]));
    const here = (m) => [0, 0, 0, 0, 0, 0, 0, 0, ...shines(m), 0, m[12], m[13], m[14], 1];
    const node = sourceNodes[light.nodeIndex];
    if (node && matricesClose(here(node.worldMatrix), here(placement))) {
      const host = glNodes[light.nodeIndex];
      host.extensions = { ...host.extensions, KHR_lights_punctual: extension };
    } else {
      const own = { name, extensions: { KHR_lights_punctual: extension } };
      writeTransformToGltfNode(own, { matrix: placement });
      glNodes.push(own);
    }
  });

  // 11. Determine scene root nodes (all nodes not referenced as a child of another node)
  const childSet = new Set();
  for (const n of glNodes) {
    if (Array.isArray(n.children)) {
      for (const c of n.children) childSet.add(c);
    }
  }
  const rootNodes = [];
  for (let i = 0; i < glNodes.length; i++) {
    if (!childSet.has(i)) rootNodes.push(i);
  }

  // 12. Assemble glTF 2.0 JSON + 4-byte-aligned GLB container
  const binBytes = builder.finalize();
  const gltf = {
    asset: {
      version: '2.0',
      generator: opts.generator ?? 'Gelatin glTF 2.0 Exporter',
      ...(opts.copyright ? { copyright: String(opts.copyright) } : {}),
    },
    scene: 0,
    scenes: [{ name: opts.sceneName ?? 'Scene', nodes: rootNodes }],
  };

  if (glNodes.length > 0) gltf.nodes = glNodes;
  if (glMeshes.length > 0) gltf.meshes = glMeshes;
  if (glMaterials.length > 0) gltf.materials = glMaterials;
  if (glTextures.length > 0) gltf.textures = glTextures;
  if (glImages.length > 0) gltf.images = glImages;
  if (glSamplers.length > 0) gltf.samplers = glSamplers;
  if (glSkins.length > 0) gltf.skins = glSkins;
  if (glAnimations.length > 0) gltf.animations = glAnimations;
  if (glCameras.length > 0) gltf.cameras = glCameras;
  if (builder.accessors.length > 0) gltf.accessors = builder.accessors;
  if (builder.bufferViews.length > 0) gltf.bufferViews = builder.bufferViews;
  if (binBytes.byteLength > 0) gltf.buffers = [{ byteLength: binBytes.byteLength }];
  if (glLights.length > 0) {
    (gltf.extensions ??= {}).KHR_lights_punctual = { lights: glLights };
  }
  if (inputVariants.length > 0) {
    (gltf.extensions ??= {}).KHR_materials_variants = {
      variants: inputVariants.map((v, i) => ({ name: typeof v === 'string' ? v : (v?.name ?? `variant_${i}`) })),
    };
    extensionsUsed.add('KHR_materials_variants');
  }
  for (const ext of inputExtRequired) {
    if (extensionsUsed.has(ext)) extensionsRequired.add(ext);
  }
  if (extensionsUsed.size > 0) {
    gltf.extensionsUsed = Array.from(extensionsUsed);
  }
  if (extensionsRequired.size > 0) {
    gltf.extensionsRequired = Array.from(extensionsRequired);
  }

  const jsonRaw = textEncoder.encode(JSON.stringify(gltf));
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
  const jsonChunkLen = jsonRaw.byteLength + jsonPad;
  const hasBin = binBytes.byteLength > 0;
  const totalLen = 12 + 8 + jsonChunkLen + (hasBin ? 8 + binBytes.byteLength : 0);

  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);

  // 12-byte GLB header
  dv.setUint32(0, GLB_MAGIC, true);
  dv.setUint32(4, GLB_VERSION, true);
  dv.setUint32(8, totalLen, true);

  // JSON chunk (padded with 0x20 space per glTF 2.0 spec)
  dv.setUint32(12, jsonChunkLen, true);
  dv.setUint32(16, GLB_CHUNK_JSON, true);
  out.set(jsonRaw, 20);
  for (let p = 0; p < jsonPad; p++) {
    out[20 + jsonRaw.byteLength + p] = 0x20;
  }

  // BIN chunk (already 4-byte aligned with 0x00 padding)
  if (hasBin) {
    const binOff = 20 + jsonChunkLen;
    dv.setUint32(binOff, binBytes.byteLength, true);
    dv.setUint32(binOff + 4, GLB_CHUNK_BIN, true);
    out.set(binBytes, binOff + 8);
  }

  return out;
}
