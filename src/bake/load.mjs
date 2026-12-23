// Fast zero-copy `.g4pack` snapshot hydrator:
// validates untrusted binary input, decompresses compressed slabs with bomb guards,
// creates zero-copy typed-array views over 16-byte aligned slabs, and hydrates a live Gelatin `Scene`
// plus pre-built CLOD meshlet DAGs, 8-wide CWBVH BLAS, baked DDGI probes, skins, and animations.

import { createScene, warnOnce } from '../core/index.mjs';
import { formatCwbvhResult } from '../wasm/bvh-js.mjs';
import { formatMeshletDagResult } from '../wasm/meshlet-js.mjs';
import {
  assertSafeManifestValue,
  decodeG4Pack,
  decodeUtf8,
  G4PACK_LIMITS,
  G4PACK_SECTION,
  inspectG4Pack,
  readSlabBytesView,
  readSlabTypedView,
} from './format.mjs';

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function hydrateTexture(rec, texSlab, index) {
  const tex = {};
  const copyKeys = [
    'name', 'width', 'height', 'srgb', 'gpuFormat', 'compressed', 'hdr', 'mimeType', 'uri', 'url',
    'wrapS', 'wrapT', 'magFilter', 'minFilter', 'texCoord', 'repeat', 'offset', 'rotation',
    'strength', 'scale', 'flipY',
  ];
  for (let i = 0; i < copyKeys.length; i++) {
    const k = copyKeys[i];
    if (rec[k] !== undefined) tex[k] = rec[k];
  }
  if (rec.rgba) {
    if (!texSlab) throw new RangeError(`g4pack: texture[${index}] references missing TEXTURE_SLAB.`);
    tex.rgba = readSlabTypedView(texSlab, rec.rgba, `textures[${index}].rgba`);
  }
  if (rec.floatData) {
    if (!texSlab) throw new RangeError(`g4pack: texture[${index}] references missing TEXTURE_SLAB.`);
    tex.floatData = readSlabTypedView(texSlab, rec.floatData, `textures[${index}].floatData`);
    tex.float32 = tex.floatData;
  }
  if (rec.float16) {
    if (!texSlab) throw new RangeError(`g4pack: texture[${index}] references missing TEXTURE_SLAB.`);
    tex.float16 = readSlabTypedView(texSlab, rec.float16, `textures[${index}].float16`);
    tex.rawFloat16 = tex.float16;
  }
  if (rec.ktx2Bytes) {
    if (!texSlab) throw new RangeError(`g4pack: texture[${index}] references missing TEXTURE_SLAB.`);
    const ktxBytes = readSlabBytesView(texSlab, rec.ktx2Bytes, `textures[${index}].ktx2Bytes`);
    tex.ktx2 = { ...(rec.ktx2Meta ?? {}), bytes: ktxBytes };
  }
  if (rec.bytes) {
    if (!texSlab) throw new RangeError(`g4pack: texture[${index}] references missing TEXTURE_SLAB.`);
    tex.bytes = readSlabBytesView(texSlab, rec.bytes, `textures[${index}].bytes`);
  }
  if (Array.isArray(rec.mipLevels)) {
    if (!texSlab) throw new RangeError(`g4pack: texture[${index}] references missing TEXTURE_SLAB.`);
    tex.mipLevels = rec.mipLevels.map((m, mi) => ({
      width: m.width,
      height: m.height,
      data: readSlabBytesView(texSlab, m.data, `textures[${index}].mipLevels[${mi}]`),
    }));
    if (tex.mipLevels.length > 0) tex.compressedData = tex.mipLevels[0].data;
  } else if (rec.compressedData) {
    if (!texSlab) throw new RangeError(`g4pack: texture[${index}] references missing TEXTURE_SLAB.`);
    tex.compressedData = readSlabBytesView(texSlab, rec.compressedData, `textures[${index}].compressedData`);
  }
  return tex;
}

function resolveTexRef(v, textures, label) {
  if (v && typeof v === 'object' && !Array.isArray(v) && typeof v.$texIndex === 'number') {
    const ti = v.$texIndex;
    if (!Number.isInteger(ti) || ti < 0 || ti >= textures.length) {
      throw new RangeError(`g4pack: ${label} references out-of-bounds texture index ${ti}.`);
    }
    return textures[ti];
  }
  return v;
}

function hydrateMaterial(rec, textures, index) {
  const mat = {};
  const keys = Object.keys(rec);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    mat[k] = resolveTexRef(rec[k], textures, `material[${index}].${k}`);
  }
  return mat;
}

function hydrateLight(rec, textures, index) {
  if (!rec || typeof rec !== 'object') return rec;
  const out = { ...rec };
  if (out.cookie !== undefined) {
    if (Array.isArray(out.cookie)) {
      out.cookie = out.cookie.map((face, fi) => resolveTexRef(face, textures, `lights[${index}].cookie[${fi}]`));
    } else {
      out.cookie = resolveTexRef(out.cookie, textures, `lights[${index}].cookie`);
    }
  }
  return out;
}

function hydrateGroups(rawGroups, materials, basePath) {
  if (!Array.isArray(rawGroups) || rawGroups.length === 0) return undefined;
  return rawGroups.map((g, gi) => {
    const out = {};
    if (g.firstIndex !== undefined) out.firstIndex = g.firstIndex | 0;
    if (g.start !== undefined) out.start = g.start | 0;
    out.count = (g.count ?? 0) | 0;
    if (g.materialIndex !== undefined) out.materialIndex = g.materialIndex | 0;
    if (typeof g.$matIndex === 'number') {
      const mi = g.$matIndex;
      if (!Number.isInteger(mi) || mi < 0 || mi >= materials.length) {
        throw new RangeError(`g4pack: ${basePath}[${gi}].$matIndex (${mi}) out of bounds.`);
      }
      out.material = materials[mi];
    } else if (g.material !== undefined) {
      out.material = g.material;
    }
    if (g.id !== undefined) out.id = g.id;
    if (g.name !== undefined) out.name = g.name;
    if (g.pickId !== undefined) out.pickId = g.pickId;
    if (g.layer !== undefined) out.layer = g.layer;
    if (g.userData !== undefined) out.userData = g.userData;
    return out;
  });
}

function hydrateMaterialRef(rec, materials, label) {
  if (Array.isArray(rec.materialIndices) && rec.materialIndices.length > 0) {
    const list = rec.materialIndices.map((idx, mi) => {
      if (!Number.isInteger(idx) || idx < 0 || idx >= materials.length) {
        throw new RangeError(`g4pack: ${label}.materialIndices[${mi}] (${idx}) out of bounds.`);
      }
      return materials[idx];
    });
    return { material: list, materialIndex: rec.materialIndices[0] };
  }
  const matIdx = rec.materialIndex | 0;
  return { material: materials[matIdx] ?? null, materialIndex: matIdx };
}

function hydrateEnvironment(env, textures, texSlab) {
  if (env == null || typeof env === 'string') return env ?? 'studio';
  const out = {};
  const keys = Object.keys(env);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    const v = env[k];
    if (k === 'hdri' && v && typeof v === 'object' && v.$hdriInline) {
      const h = v.$hdriInline;
      if (!texSlab) throw new RangeError('g4pack: environment.hdri references missing TEXTURE_SLAB.');
      const hdri = { width: h.width, height: h.height };
      if (h.name != null) hdri.name = h.name;
      if (h.data) hdri.data = readSlabTypedView(texSlab, h.data, 'environment.hdri.data');
      if (h.floatData) hdri.floatData = readSlabTypedView(texSlab, h.floatData, 'environment.hdri.floatData');
      if (h.rgba) hdri.rgba = readSlabTypedView(texSlab, h.rgba, 'environment.hdri.rgba');
      if (h.bytes) hdri.bytes = readSlabBytesView(texSlab, h.bytes, 'environment.hdri.bytes');
      out.hdri = hdri;
    } else if (v && typeof v === 'object' && !Array.isArray(v) && typeof v.$texIndex === 'number') {
      const ti = v.$texIndex;
      if (!Number.isInteger(ti) || ti < 0 || ti >= textures.length) {
        throw new RangeError(`g4pack: environment.${k} references out-of-bounds texture index ${ti}.`);
      }
      out[k] = textures[ti];
    } else {
      out[k] = v;
    }
  }
  return out;
}

function hydrateMesh(rec, geomSlab, index, materials = []) {
  const mesh = {
    vertexCount: rec.vertexCount | 0,
    indexCount: rec.indexCount | 0,
    bounds: rec.bounds ?? null,
    topology: rec.topology ?? 'triangle-list',
  };
  if (rec.flatShaded) mesh.flatShaded = true;
  if (rec.hasNormals !== undefined) mesh.hasNormals = Boolean(rec.hasNormals);
  if (rec.depthPrepass === false) mesh.depthPrepass = false;
  if (rec.gearMeta) mesh.gearMeta = rec.gearMeta;
  if (rec.sourceTag) mesh.sourceTag = rec.sourceTag;
  if (Array.isArray(rec.morphTargetNames)) mesh.morphTargetNames = rec.morphTargetNames;
  if (rec.morphWeights) mesh.morphWeights = Float32Array.from(rec.morphWeights);
  if (rec.userData !== undefined) mesh.userData = rec.userData;
  const groups = hydrateGroups(rec.groups, materials, `meshes[${index}].groups`);
  if (groups) mesh.groups = groups;

  const attrKeys = [
    'positions', 'normals', 'uvs', 'uvs1', 'attributes', 'colors', 'tangents', 'sizes',
    'joints', 'weights', 'skinOffsets', 'skinJointIds', 'skinJointWeights',
    'morphOffsets', 'morphTargetIds', 'morphPosDeltas', 'morphNormDeltas',
    'bakedLight', 'indices',
  ];
  for (let i = 0; i < attrKeys.length; i++) {
    const k = attrKeys[i];
    if (rec[k]) {
      if (!geomSlab) throw new RangeError(`g4pack: meshes[${index}].${k} references missing GEOM_SLAB.`);
      mesh[k] = readSlabTypedView(geomSlab, rec[k], `meshes[${index}].${k}`);
    }
  }
  if (Array.isArray(rec.morphTargets)) {
    if (!geomSlab) throw new RangeError(`g4pack: meshes[${index}].morphTargets references missing GEOM_SLAB.`);
    mesh.morphTargets = rec.morphTargets.map((mt, ti) => {
      const out = { name: mt.name ?? null };
      if (mt.positions) out.positions = readSlabTypedView(geomSlab, mt.positions, `meshes[${index}].morphTargets[${ti}].positions`);
      if (mt.normals) out.normals = readSlabTypedView(geomSlab, mt.normals, `meshes[${index}].morphTargets[${ti}].normals`);
      if (mt.tangents) out.tangents = readSlabTypedView(geomSlab, mt.tangents, `meshes[${index}].morphTargets[${ti}].tangents`);
      return out;
    });
  }
  return mesh;
}

function hydrateClodAssets(clodManifest, meshletSlab, meshes = []) {
  if (!Array.isArray(clodManifest) || clodManifest.length === 0) return [];
  if (!meshletSlab) throw new RangeError('g4pack: manifest declares clodAssets but MESHLET_SLAB section is missing.');
  const out = new Array(clodManifest.length);
  for (let i = 0; i < clodManifest.length; i++) {
    const rec = clodManifest[i];
    const header = readSlabTypedView(meshletSlab, rec.header, `clodAssets[${i}].header`);
    const quantVerts = readSlabTypedView(meshletSlab, rec.quantVerts, `clodAssets[${i}].quantVerts`);
    const meshletVerts = readSlabTypedView(meshletSlab, rec.meshletVerts, `clodAssets[${i}].meshletVerts`);
    const meshletTris = readSlabTypedView(meshletSlab, rec.meshletTris, `clodAssets[${i}].meshletTris`);
    const descriptors = readSlabTypedView(meshletSlab, rec.descriptors, `clodAssets[${i}].descriptors`);
    const bvhNodes = readSlabTypedView(meshletSlab, rec.bvhNodes, `clodAssets[${i}].bvhNodes`);
    const lodSpheres = rec.lodSpheres ? readSlabTypedView(meshletSlab, rec.lodSpheres, `clodAssets[${i}].lodSpheres`) : null;
    const formatted = formatMeshletDagResult(header, quantVerts, meshletVerts, meshletTris, descriptors, bvhNodes, 'g4pack', lodSpheres);
    const cCnt = formatted.clusterCount;
    const dF = formatted.descriptorsF32;
    const lodMap = [];
    let totalTris = 0, maxT = 64, maxV = 64;
    for (let c = 0; c < cCnt; c++) {
      const ob = c * 20;
      const pk = descriptors[ob + 16];
      const vCnt = pk & 0xff, tCnt = (pk >>> 8) & 0xff, lod = (pk >>> 16) & 0xff;
      const se = dF[ob + 12], pe = dF[ob + 13];
      if (tCnt > maxT) maxT = tCnt;
      if (vCnt > maxV) maxV = vCnt;
      totalTris += tCnt;
      let lr = lodMap[lod];
      if (!lr) lodMap[lod] = lr = { start: c, count: 0, tris: 0, minErr: Infinity, maxParentErr: 0 };
      lr.count++;
      lr.tris += tCnt;
      if (se < lr.minErr) lr.minErr = se;
      if (pe > lr.maxParentErr) lr.maxParentErr = pe;
    }
    const active = lodMap.filter(Boolean);
    const lodRanges = active.map((l) => ({
      start: l.start, count: l.count,
      minErr: Number.isFinite(l.minErr) ? l.minErr : 0,
      maxParentErr: l.maxParentErr || 1e9,
    }));
    const perLodMeshlets = active.map((l) => l.count);
    const perLodTriangles = active.map((l) => l.tris);
    const mb = meshes[rec.meshIndex]?.bounds;
    const mn = formatted.boundsMin, ext = formatted.boundsExtent;
    const bf = formatted.bvhNodesF32;
    const bounds = mb && mb.center && Number.isFinite(mb.radius)
      ? mb
      : {
          min: [...mn],
          max: [mn[0] + ext, mn[1] + ext, mn[2] + ext],
          center: bf.length >= 4 && bf[3] > 0 ? [bf[0], bf[1], bf[2]] : [mn[0] + ext * 0.5, mn[1] + ext * 0.5, mn[2] + ext * 0.5],
          radius: bf.length >= 4 && bf[3] > 0 ? bf[3] : Math.max(ext * 0.8660254, 1e-4),
        };
    let compatF32 = null, compatU32 = null;
    const buildCompat = () => {
      if (compatF32) return;
      const buf = new ArrayBuffer(cCnt * 80);
      compatF32 = new Float32Array(buf);
      compatU32 = new Uint32Array(buf);
      let triIdx = 0;
      for (let c = 0; c < cCnt; c++) {
        const ob = c * 20;
        for (let k = 0; k < 14; k++) compatF32[ob + k] = dF[ob + k];
        const pk = descriptors[ob + 16];
        const tCnt = (pk >>> 8) & 0xff, lod = (pk >>> 16) & 0xff;
        compatF32[ob + 14] = lod;
        compatF32[ob + 15] = descriptors[ob + 17];
        compatU32[ob + 16] = triIdx;
        compatU32[ob + 17] = tCnt;
        compatU32[ob + 18] = descriptors[ob + 18];
        compatU32[ob + 19] = c;
        triIdx += tCnt * 3;
      }
    };
    Object.assign(formatted, {
      isClodDag: true,
      meshIndex: rec.meshIndex,
      objectIds: Array.isArray(rec.objectIds) ? rec.objectIds : [],
      sourceBackend: rec.backend ?? 'js',
      clodDescriptorBuffer: descriptors.buffer,
      clodDescriptors: descriptors,
      clodDescriptorsF32: dF,
      quantized: {
        quantVerts,
        meshletVerts,
        meshletTris,
        boundsMin: [...mn],
        boundsExtent: ext,
        vertStrideBytes: 16,
        triStrideBytes: 4,
        vertexCount: formatted.vertexCount,
      },
      maxTrisPerMeshlet: maxT,
      maxVertsPerMeshlet: maxV,
      lodRanges,
      bounds,
      stats: {
        totalTriangles: totalTris,
        lod0Triangles: perLodTriangles[0] ?? 0,
        lod0Tris: perLodTriangles[0] ?? 0,
        lod0Meshlets: perLodMeshlets[0] ?? 0,
        rootClusters: perLodMeshlets[perLodMeshlets.length - 1] ?? 0,
        totalMeshlets: cCnt,
        lodLevels: lodRanges.length || formatted.lodLevels,
        groupCount: formatted.groupCount,
        bvhNodeCount: formatted.bvhNodeCount,
        coneCullRatio: Number((formatted.coneCullRatio ?? 0).toFixed(4)),
        perLodMeshlets,
        perLodTriangles,
        vertexCount: formatted.vertexCount,
        quantizedBytes: quantVerts.byteLength + meshletVerts.byteLength + meshletTris.byteLength,
        uncompressedBytes: formatted.vertexCount * 48 + totalTris * 12,
        buildMs: 0,
        buildBackend: rec.backend ?? 'g4pack',
        backend: 'g4pack',
      },
    });
    Object.defineProperties(formatted, {
      meshletDescriptors: { enumerable: true, get() { buildCompat(); return compatF32; } },
      meshletDescriptorsU32: { enumerable: true, get() { buildCompat(); return compatU32; } },
      meshletDescriptorBuffer: { enumerable: true, get() { buildCompat(); return compatF32.buffer; } },
    });
    out[i] = formatted;
  }
  return out;
}

function hydrateCwbvhBlas(cwbvhManifest, cwbvhSlab) {
  if (!Array.isArray(cwbvhManifest) || cwbvhManifest.length === 0) return [];
  if (!cwbvhSlab) throw new RangeError('g4pack: manifest declares cwbvhBlas but CWBVH_SLAB section is missing.');
  const out = new Array(cwbvhManifest.length);
  for (let i = 0; i < cwbvhManifest.length; i++) {
    const rec = cwbvhManifest[i];
    const header = readSlabTypedView(cwbvhSlab, rec.header, `cwbvhBlas[${i}].header`);
    const nodes = readSlabTypedView(cwbvhSlab, rec.nodes, `cwbvhBlas[${i}].nodes`);
    const triIndices = readSlabTypedView(cwbvhSlab, rec.triIndices, `cwbvhBlas[${i}].triIndices`);
    const formatted = formatCwbvhResult(header, nodes, triIndices, 'g4pack');
    formatted.meshIndex = rec.meshIndex;
    formatted.objectIds = Array.isArray(rec.objectIds) ? rec.objectIds : [];
    formatted.sourceBackend = rec.backend ?? 'js';
    out[i] = formatted;
  }
  return out;
}

function hydrateProbes(probesManifest, probesSlab) {
  if (!Array.isArray(probesManifest) || probesManifest.length === 0) return [];
  const arrayKeys = ['irradiance', 'distance', 'visibility', 'sh', 'offsets', 'states', 'positions'];
  const out = new Array(probesManifest.length);
  for (let i = 0; i < probesManifest.length; i++) {
    const rec = probesManifest[i];
    const vol = { ...rec };
    for (let k = 0; k < arrayKeys.length; k++) {
      const key = arrayKeys[k];
      if (rec[key]) {
        if (!probesSlab) throw new RangeError(`g4pack: bakedProbes[${i}].${key} references missing PROBES_SLAB.`);
        vol[key] = readSlabTypedView(probesSlab, rec[key], `bakedProbes[${i}].${key}`);
      }
    }
    out[i] = vol;
  }
  return out;
}

function hydrateSkinsAndAnims(skinsManifest, animsManifest, animSlab) {
  const skins = [];
  if (Array.isArray(skinsManifest)) {
    for (let i = 0; i < skinsManifest.length; i++) {
      const rec = skinsManifest[i];
      const sk = { ...rec };
      for (const k of ['parents', 'inverseBindMatrices', 'restPos', 'restQuat', 'restScale']) {
        if (rec[k]) {
          if (!animSlab) throw new RangeError(`g4pack: skins[${i}].${k} references missing ANIM_SLAB.`);
          sk[k] = readSlabTypedView(animSlab, rec[k], `skins[${i}].${k}`);
        }
      }
      skins.push(sk);
    }
  }
  const animations = [];
  if (Array.isArray(animsManifest)) {
    for (let i = 0; i < animsManifest.length; i++) {
      const clip = animsManifest[i];
      const tracks = [];
      const rawTracks = clip.tracks ?? [];
      for (let t = 0; t < rawTracks.length; t++) {
        const tr = rawTracks[t];
        if (!animSlab) throw new RangeError(`g4pack: animations[${i}].tracks[${t}] references missing ANIM_SLAB.`);
        tracks.push({
          target: tr.target,
          path: tr.path,
          interpolation: tr.interpolation ?? 'LINEAR',
          stride: tr.stride,
          times: readSlabTypedView(animSlab, tr.times, `animations[${i}].tracks[${t}].times`),
          values: readSlabTypedView(animSlab, tr.values, `animations[${i}].tracks[${t}].values`),
        });
      }
      animations.push({ name: clip.name, duration: clip.duration, tracks });
    }
  }
  return { skins, animations };
}

/**
 * Synchronously inspect a `.g4pack` buffer's header, TOC, content hash, and section sizes
 * without decompressing heavy binary slabs.
 */
export function inspectSceneSnapshot(arrayBufferOrUint8, opts = {}) {
  const info = inspectG4Pack(arrayBufferOrUint8, opts);
  return {
    version: info.version,
    flags: info.flags,
    sectionCount: info.sectionCount,
    totalByteLength: info.totalByteLength,
    totalRawBytes: info.totalRawBytes,
    contentHash: info.contentHash,
    sections: info.sections,
  };
}

/**
 * Load & zero-copy hydrate a `.g4pack` binary snapshot into a live Gelatin `Scene`
 * plus pre-built `clodAssets`, `cwbvhBlas`, `bakedProbes`, and `manifest`.
 *
 * @param {ArrayBuffer | ArrayBufferView} arrayBufferOrUint8
 * @param {object} [opts]
 * @returns {Promise<{ scene: object, clodAssets: object[], cwbvhBlas: object[], bakedProbes: object[], ir: object | null, manifest: object, loadMs: number }>}
 */
export async function loadSceneSnapshot(arrayBufferOrUint8, opts = {}) {
  const t0 = nowMs();
  const decoded = await decodeG4Pack(arrayBufferOrUint8, opts);

  const manifestBytes = decoded.byKind.get(G4PACK_SECTION.MANIFEST);
  if (!manifestBytes) {
    throw new RangeError('g4pack: missing required MANIFEST section.');
  }
  const maxManifestBytes = opts.maxManifestBytes ?? G4PACK_LIMITS.maxManifestBytes;
  if (manifestBytes.byteLength > maxManifestBytes) {
    throw new RangeError(`g4pack: MANIFEST section (${manifestBytes.byteLength} bytes) exceeds limit (${maxManifestBytes}).`);
  }

  let manifest;
  try {
    manifest = JSON.parse(decodeUtf8(manifestBytes));
  } catch (err) {
    throw new RangeError(`g4pack: corrupt MANIFEST JSON (${err?.message ?? err}).`);
  }
  assertSafeManifestValue(manifest);
  if (!manifest || typeof manifest !== 'object' || manifest.format !== 'gelatin.g4pack.v1') {
    throw new RangeError(`g4pack: unexpected manifest format "${manifest?.format}".`);
  }

  const geomSlab = decoded.byKind.get(G4PACK_SECTION.GEOM_SLAB) ?? null;
  const meshletSlab = decoded.byKind.get(G4PACK_SECTION.MESHLET_SLAB) ?? null;
  const cwbvhSlab = decoded.byKind.get(G4PACK_SECTION.CWBVH_SLAB) ?? null;
  const texSlab = decoded.byKind.get(G4PACK_SECTION.TEXTURE_SLAB) ?? null;
  const probesSlab = decoded.byKind.get(G4PACK_SECTION.PROBES_SLAB) ?? null;
  const scatterSlab = decoded.byKind.get(G4PACK_SECTION.SCATTER_SLAB) ?? null;
  const animSlab = decoded.byKind.get(G4PACK_SECTION.ANIM_SLAB) ?? null;
  const irBytes = decoded.byKind.get(G4PACK_SECTION.IR_JSON) ?? null;
  const bakedLightingBytes = decoded.byKind.get(G4PACK_SECTION.BAKED_LIGHTING) ?? null;

  // 1. Textures (zero-copy views over TEXTURE_SLAB)
  const rawTextures = Array.isArray(manifest.textures) ? manifest.textures : [];
  const textures = new Array(rawTextures.length);
  for (let i = 0; i < rawTextures.length; i++) {
    textures[i] = hydrateTexture(rawTextures[i], texSlab, i);
  }

  // 2. Scene + Environment + Camera + Style + GI Volumes + Lights
  const env = hydrateEnvironment(manifest.environment, textures, texSlab);
  const scene = createScene(env);
  if (manifest.camera) scene.camera = manifest.camera;
  if (manifest.style !== undefined) {
    scene.style = manifest.style && typeof manifest.style === 'object' && !Array.isArray(manifest.style)
      ? hydrateMaterial(manifest.style, textures, 'style')
      : manifest.style;
  }
  if (manifest.userData !== undefined) scene.userData = manifest.userData;
  if (Array.isArray(manifest.giVolumes)) {
    for (let i = 0; i < manifest.giVolumes.length; i++) {
      scene.addGiVolume(manifest.giVolumes[i]);
    }
  }
  if (Array.isArray(manifest.decals)) {
    for (let i = 0; i < manifest.decals.length; i++) {
      const hydrated = hydrateMaterial(manifest.decals[i], textures, i);
      const entry = scene.addDecal(hydrated);
      if (hydrated.metallicRoughnessTexture != null) entry.metallicRoughnessTexture = hydrated.metallicRoughnessTexture;
      if (hydrated.emissiveTexture != null) entry.emissiveTexture = hydrated.emissiveTexture;
    }
  }
  if (Array.isArray(manifest.lights)) {
    for (let i = 0; i < manifest.lights.length; i++) {
      scene.addLight(hydrateLight(manifest.lights[i], textures, i));
    }
  }
  if (Array.isArray(manifest.areaLights)) {
    for (let i = 0; i < manifest.areaLights.length; i++) {
      const rawAl = manifest.areaLights[i];
      const al = scene.addAreaLight(rawAl);
      if (rawAl?.name !== undefined) al.name = rawAl.name;
      if (rawAl?.userData !== undefined) al.userData = rawAl.userData;
    }
  }

  // 3. Materials (preserving exact indices)
  const rawMaterials = Array.isArray(manifest.materials) ? manifest.materials : [];
  for (let i = 0; i < rawMaterials.length; i++) {
    const mat = hydrateMaterial(rawMaterials[i], textures, i);
    scene.materials.push(mat);
  }

  // 4. Unique Meshes (zero-copy views over GEOM_SLAB)
  const rawMeshes = Array.isArray(manifest.meshes) ? manifest.meshes : [];
  const meshes = new Array(rawMeshes.length);
  for (let i = 0; i < rawMeshes.length; i++) {
    meshes[i] = hydrateMesh(rawMeshes[i], geomSlab, i, scene.materials);
  }

  // 5. Solved Objects (zero-copy matrix views directly from flat Float32Array in GEOM_SLAB)
  const rawObjects = Array.isArray(manifest.objects) ? manifest.objects : [];
  let objectMatrices = null;
  if (manifest.objectMatrices && rawObjects.length > 0) {
    if (!geomSlab) throw new RangeError('g4pack: objectMatrices references missing GEOM_SLAB.');
    objectMatrices = readSlabTypedView(geomSlab, manifest.objectMatrices, 'objectMatrices');
    if (objectMatrices.length !== rawObjects.length * 16) {
      throw new RangeError(`g4pack: objectMatrices length (${objectMatrices.length}) != ${rawObjects.length * 16}.`);
    }
  }

  for (let i = 0; i < rawObjects.length; i++) {
    const o = rawObjects[i];
    const mi = o.meshIndex;
    if (!Number.isInteger(mi) || mi < -1 || mi >= meshes.length) {
      throw new RangeError(`g4pack: objects[${i}].meshIndex ${mi} out of bounds.`);
    }
    const { material: mat, materialIndex: matIdx } = hydrateMaterialRef(o, scene.materials, `objects[${i}]`);
    const solvedMat = objectMatrices ? objectMatrices.subarray(i * 16, i * 16 + 16) : null;
    const tf = o.skewed && solvedMat
      ? { matrix: solvedMat }
      : o.quat
        ? { pos: o.pos ?? [0, 0, 0], quat: o.quat, scale: o.scale ?? [1, 1, 1] }
        : { pos: o.pos ?? [0, 0, 0], rot: o.rot ?? [0, 0, 0], scale: o.scale ?? [1, 1, 1] };

    const entry = {
      id: o.id,
      name: o.name ?? o.id,
      pickId: o.pickId ?? (i + 1),
      mesh: mi >= 0 ? meshes[mi] : null,
      material: mat,
      materialIndex: matIdx,
      transform: tf,
      layer: o.layer ?? 'opaque',
      castShadow: o.castShadow !== false,
      receiveShadow: o.receiveShadow !== false,
      visible: o.visible !== false,
      sourceTag: o.sourceTag ?? { semanticId: o.id, file: null, line: null, kind: 'mesh' },
    };
    if (solvedMat) entry.solvedMatrix = solvedMat;
    const groups = hydrateGroups(o.groups, scene.materials, `objects[${i}].groups`);
    if (groups) entry.groups = groups;
    if (o.layerMask !== undefined) entry.layerMask = o.layerMask >>> 0;
    if (o.renderOrder !== undefined) entry.renderOrder = o.renderOrder;
    if (o.userData !== undefined) entry.userData = o.userData;
    if (o.sharedPickId) entry.sharedPickId = true;
    if (o.skinIndex !== undefined) entry.skinIndex = o.skinIndex;
    if (o.nodeIndex !== undefined) entry.nodeIndex = o.nodeIndex;
    if (o.sourceMeshIndex !== undefined) entry.meshIndex = o.sourceMeshIndex;
    if (o.primitiveIndex !== undefined) entry.primitiveIndex = o.primitiveIndex;
    if (o.isGround) entry.isGround = true;
    if (o.floatingAllowed) entry.floatingAllowed = true;
    if (o.collidable === false) entry.collidable = false;
    if (o.allowOverlap) entry.allowOverlap = true;
    if (o.ignorePinClearance) entry.ignorePinClearance = true;
    if (o.morphWeights) entry.morphWeights = Float32Array.from(o.morphWeights);
    scene.objects.push(entry);
  }

  // 6. Scatter Layers (zero-copy views over SCATTER_SLAB)
  const rawScatter = Array.isArray(manifest.scatterLayers) ? manifest.scatterLayers : [];
  for (let i = 0; i < rawScatter.length; i++) {
    const sl = rawScatter[i];
    if (!scatterSlab) throw new RangeError(`g4pack: scatterLayers[${i}] references missing SCATTER_SLAB.`);
    const mi = sl.meshIndex;
    if (!Number.isInteger(mi) || mi < -1 || mi >= meshes.length) {
      throw new RangeError(`g4pack: scatterLayers[${i}].meshIndex ${mi} out of bounds.`);
    }
    const { material, materialIndex: matIdx } = hydrateMaterialRef(sl, scene.materials, `scatterLayers[${i}]`);
    let records = readSlabBytesView(scatterSlab, sl.records, `scatterLayers[${i}].records`);
    if (sl.recordLayout !== 'tint-bend-seed' && records.byteLength >= 32) {
      let out = null, dv = new DataView(records.buffer, records.byteOffset, records.byteLength);
      for (let at = 28; at + 4 <= records.byteLength; at += 32) {
        const w = dv.getUint32(at, true);
        if ((w & 0x80000000) === 0 || (w & 0xff00) === 0) continue;
        if (!out) { out = records.slice(); dv = new DataView(out.buffer); }
        dv.setUint32(at, ((w & 0xffff0000) | Math.round(((w & 0xffff) * 255) / 65535)) >>> 0, true);
      }
      if (out) records = out;
    }
    const entry = {
      id: sl.id,
      name: sl.name ?? sl.id,
      pickId: sl.pickId,
      mesh: mi >= 0 ? meshes[mi] : null,
      material,
      materialIndex: matIdx,
      layer: sl.layer ?? 'opaque',
      records,
      count: sl.count | 0,
      boundsRadius: sl.boundsRadius ?? 1,
      maxDistance: sl.maxDistance ?? 0,
      ...(sl.minDistance > 0 ? { minDistance: sl.minDistance } : {}),
      ...(sl.leafLighting ? { leafLighting: true } : {}),
      ...(sl.receiveSkyMap === false ? { receiveSkyMap: false } : {}),
      ...(sl.rangeFromOrigin ? { rangeFromOrigin: true } : {}),
      ...(sl.origin !== undefined ? { origin: sl.origin } : {}),
      ...(sl.layerMask != null ? { layerMask: sl.layerMask >>> 0 } : {}),
      ...(sl.shadowLayerMask != null ? { shadowLayerMask: sl.shadowLayerMask >>> 0 } : {}),
      ...(sl.renderOrder !== undefined ? { renderOrder: sl.renderOrder } : {}),
      ...(sl.nodeIndex !== undefined ? { nodeIndex: sl.nodeIndex } : {}),
      ...(sl.floatingAllowed ? { floatingAllowed: true } : {}),
      ...(sl.userData !== undefined ? { userData: sl.userData } : {}),
      castShadow: sl.castShadow !== false,
      visible: sl.visible !== false,
    };
    const groups = hydrateGroups(sl.groups, scene.materials, `scatterLayers[${i}].groups`);
    if (groups) entry.groups = groups;
    if (sl.instanceTransforms && typeof sl.instanceTransforms === 'object') {
      const it = {};
      for (const k of ['translations', 'rotations', 'scales']) {
        if (sl.instanceTransforms[k]) it[k] = readSlabTypedView(scatterSlab, sl.instanceTransforms[k], `scatterLayers[${i}].instanceTransforms.${k}`);
      }
      entry.instanceTransforms = it;
    }
    scene.scatterLayers.push(entry);
  }

  // 7. Pre-built CLOD Meshlet DAGs, 8-wide CWBVH BLAS, Baked Probes, Skins & Animations
  const clodAssets = hydrateClodAssets(manifest.clodAssets, meshletSlab, meshes);
  const cwbvhBlas = hydrateCwbvhBlas(manifest.cwbvhBlas, cwbvhSlab);
  const bakedProbes = hydrateProbes(manifest.bakedProbes, probesSlab);
  const { skins, animations } = hydrateSkinsAndAnims(manifest.skins, manifest.animations, animSlab);

  const warnings = [];
  const onWarning = typeof opts.onWarning === 'function' ? opts.onWarning : null;
  const emitWarn = (msg) => {
    warnings.push(msg);
    warnOnce(msg);
    if (onWarning) onWarning(msg);
  };
  const missingGeometryMeshes = meshes.filter((m) => m && !m.positions).length;
  if (missingGeometryMeshes > 0) {
    const msg = clodAssets.length > 0
      ? `g4pack load: ${missingGeometryMeshes} mesh(es) were baked with includeGeometry: false (no vertex buffers on snap.scene); pass snap.clodAssets to attachMeshletRuntime() instead of mounting snap.scene directly.`
      : `g4pack load: ${missingGeometryMeshes} mesh(es) were baked with includeGeometry: false and no clodAssets — snap.scene is not directly renderable until mesh geometry is attached.`;
    emitWarn(msg);
  }

  // Attach convenient references onto meshes & scene.
  // Note: `scene.clodAssets` exposes hydrated CLOD DAG buffers for `attachMeshletRuntime(viewer, { assets: snap.clodAssets, instances })`;
  // `mountViewer(el, snap.scene)` does not automatically attach meshlet runtimes.
  for (let i = 0; i < clodAssets.length; i++) {
    const mi = clodAssets[i].meshIndex;
    if (Number.isInteger(mi) && mi >= 0 && mi < meshes.length) {
      meshes[mi].clodAsset = clodAssets[i];
    } else {
      const msg = `g4pack load: clodAssets[${i}] references out-of-range meshIndex ${mi} (meshes.length=${meshes.length}); asset kept in snap.clodAssets only.`;
      emitWarn(msg);
    }
  }
  for (let i = 0; i < cwbvhBlas.length; i++) {
    const mi = cwbvhBlas[i].meshIndex;
    if (Number.isInteger(mi) && mi >= 0 && mi < meshes.length) meshes[mi].cwbvh = cwbvhBlas[i];
  }
  if (manifest.scatterSkyMap && typeof manifest.scatterSkyMap === 'object') {
    if (!scatterSlab) throw new RangeError('g4pack: manifest.scatterSkyMap references missing SCATTER_SLAB.');
    const sm = manifest.scatterSkyMap;
    const rawData = readSlabBytesView(scatterSlab, sm.data, 'scatterSkyMap.data');
    scene.scatterSkyMap = {
      width: sm.width | 0,
      height: sm.height | 0,
      bounds: Array.isArray(sm.bounds) ? sm.bounds.slice(0, 4).map(Number) : [0, 0, 1, 1],
      strength: Number.isFinite(Number(sm.strength)) ? Number(sm.strength) : 1,
      data: rawData,
    };
  }
  if (clodAssets.length) scene.clodAssets = clodAssets;
  if (cwbvhBlas.length) scene.cwbvhBlas = cwbvhBlas;
  if (bakedProbes.length) scene.bakedProbes = bakedProbes;
  if (skins.length) scene.skins = skins;
  if (animations.length) scene.animations = animations;

  let bakedLighting = null;
  if (bakedLightingBytes && bakedLightingBytes.byteLength > 0) {
    const { applyBakedLightingSync, decodeBakedLightingSection } = await import('./baked-light-codec.mjs');
    bakedLighting = decodeBakedLightingSection(bakedLightingBytes);
    applyBakedLightingSync(scene, bakedLighting, { enableMaterial: true });
  }

  let ir = null;
  if (irBytes) {
    try {
      ir = JSON.parse(decodeUtf8(irBytes));
    } catch (err) {
      throw new RangeError(`g4pack: corrupt IR_JSON section (${err?.message ?? err}).`);
    }
    assertSafeManifestValue(ir);
  }

  const loadMs = Number((nowMs() - t0).toFixed(3));
  return {
    scene,
    clodAssets,
    cwbvhBlas,
    bakedProbes,
    bakedLighting,
    ir,
    warnings,
    manifest: {
      ...manifest,
      contentHash: decoded.contentHash,
      sections: decoded.sections,
      totalByteLength: decoded.totalByteLength,
      totalRawBytes: decoded.totalRawBytes,
    },
    loadMs,
  };
}
