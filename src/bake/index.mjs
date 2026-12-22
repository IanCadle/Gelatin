// @gelatin/engine/bake — Cold-boot `.g4pack` compiled scene snapshot pipeline.
// Pre-solves transforms, deduplicates geometry, builds CLOD meshlet DAGs & 8-wide CWBVH BLAS,
// packs textures/probes/scatter/animations into 16-byte aligned zero-copy binary slabs.

export {
  G4PACK_MAGIC,
  G4PACK_VERSION,
  G4PACK_HEADER_BYTES,
  G4PACK_TOC_ENTRY_BYTES,
  G4PACK_ALIGN,
  G4PACK_FLAGS,
  G4PACK_SECTION,
  G4PACK_SECTION_NAME,
  G4PACK_COMPRESSION,
  G4PACK_LIMITS,
  crc32Bytes,
  computeContentHash128,
  hashBytesToHex,
  encodeG4Pack,
  inspectG4Pack,
  decodeG4Pack,
} from './format.mjs';

export { bakeSceneSnapshot } from './bake.mjs';
export { inspectSceneSnapshot, loadSceneSnapshot } from './load.mjs';
export {
  IMPOSTOR_MAGIC,
  IMPOSTOR_PACK_CELL_WGSL,
  IMPOSTOR_BILLBOARD_WGSL,
  octahedralDirToUv,
  octahedralUvToDir,
  octEncodeNormal,
  octDecodeNormal,
  computeOctahedralBlendWeights,
  createImpostorQuadMesh,
  createImpostorMaterial,
  sampleOctahedralImpostorCpu,
  deserializeOctahedralImpostor,
  bakeOctahedralImpostor,
} from './impostor.mjs';
export {
  BAKED_LIGHTING_MAGIC,
  BAKED_LIGHTING_FORMAT_VERSION,
  packRgb9e5,
  unpackRgb9e5,
  packSkyVis16,
  unpackSkyVis16,
  encodeBakedLightingSection,
  decodeBakedLightingSection,
  applyBakedLightingSync as applyBakedLighting,
  applySurfaceMasksSync as applySurfaceMasks,
  setBakedSunLayerSync as setBakedSunLayer,
} from './baked-light-codec.mjs';

/** Lazy-loaded multi-bounce vertex radiosity baker (0 KB cold-boot impact). */
export async function bakeLighting(scene, opts = {}) {
  const mod = await import('./lighting.mjs');
  return mod.bakeLighting(scene, opts);
}

/** Lazy-loaded static surface masks baker (`sceneAO`, `contactProximity`, `rainShelter`; 0 KB cold-boot impact). */
export async function bakeSurfaceMasks(scene, opts = {}) {
  const mod = await import('./lighting.mjs');
  return mod.bakeSurfaceMasks(scene, opts);
}

/** Lazily load the CPU BVH top-down sky-visibility baker for scattered ground layers (`0` eager bundle growth). */
export function bakeScatterSkyMap(scene, options) {
  return import('./scatter-sky-map.mjs').then((m) => m.bakeScatterSkyMap(scene, options));
}

/** Bilinearly sample a baked `ScatterSkyMap` at world `(x, z)` matching GPU half-texel clamped filtering. */
export function sampleScatterSkyMap(map, x, z) {
  if (!map?.data?.length || !(map.width > 0) || !(map.height > 0) || !map.bounds) return 1;
  const s = Math.max(0, Math.min(1, Number(map.strength ?? 1)));
  if (s <= 1e-4) return 1;
  const [minX, minZ, maxX, maxZ] = map.bounds;
  const sx = maxX - minX, sz = maxZ - minZ;
  if (!(sx > 1e-6) || !(sz > 1e-6)) return 1;
  const w = map.width | 0, h = map.height | 0;
  const u = Math.max(0.5 / w, Math.min(1 - 0.5 / w, (x - minX) / sx));
  const v = Math.max(0.5 / h, Math.min(1 - 0.5 / h, (z - minZ) / sz));
  const fx = u * w - 0.5, fy = v * h - 0.5;
  const x0 = Math.max(0, Math.min(w - 1, Math.floor(fx))), x1 = Math.min(x0 + 1, w - 1);
  const y0 = Math.max(0, Math.min(h - 1, Math.floor(fy))), y1 = Math.min(y0 + 1, h - 1);
  const tx = Math.max(0, Math.min(1, fx - x0)), ty = Math.max(0, Math.min(1, fy - y0));
  const d = map.data;
  const vis = ((d[y0 * w + x0] + (d[y0 * w + x1] - d[y0 * w + x0]) * tx) * (1 - ty)
    + (d[y1 * w + x0] + (d[y1 * w + x1] - d[y1 * w + x0]) * tx) * ty) / 255;
  return 1 + (vis - 1) * s;
}
