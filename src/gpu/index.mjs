// @gelatin/engine/gpu: the WebGPU renderer behind mountViewer(), and what its shaders are made of.
export { WebGpuCinemaRenderer } from './renderer.mjs';
export { createProceduralStudioHDRI } from './studio-hdri.mjs';
export { COMMON_WGSL, LIGHTING_HELPERS_WGSL } from './pbr-include.mjs';
export { sampleOceanHeight, sampleOceanState } from './ocean.mjs';
export { computeStrandAbsorption } from './strand-math.mjs';
export { R1_FEATURES, buildGpuDeviceDesc } from '../core/names.mjs';

/** Public 48-byte pre-skinned vertex layout contract (`{ pos, norm, tan }`). */
export const PRE_SKIN_LAYOUT = /* @__PURE__ */ Object.freeze({ strideBytes: 48, posOffset: 0, normOffset: 16, tanOffset: 32, version: 1 });

const isPow2 = (n) => Number.isSafeInteger(n) && n > 0 && (n & (n - 1)) === 0;

/** Compute a WebGPU 1.0 aligned storage buffer slice `{ offset, size, relByteOffset }`, throwing `RangeError` on invalid inputs or above `maxBindingSize`. */
export function alignedStorageSlice(byteOffset, byteSize, alignment = 256, maxBindingSize = 134217728) {
  if (!Number.isSafeInteger(byteOffset) || byteOffset < 0) throw new RangeError(`[Gelatin] alignedStorageSlice byteOffset (${byteOffset}) must be a non-negative integer.`);
  if (!Number.isSafeInteger(byteSize) || byteSize < 0) throw new RangeError(`[Gelatin] alignedStorageSlice byteSize (${byteSize}) must be a non-negative integer.`);
  if (!isPow2(alignment) || alignment < 4) throw new RangeError(`[Gelatin] alignedStorageSlice alignment (${alignment}) must be a power of two >= 4.`);
  if (!Number.isSafeInteger(maxBindingSize) || maxBindingSize < 4) throw new RangeError(`[Gelatin] alignedStorageSlice maxBindingSize (${maxBindingSize}) must be an integer >= 4.`);
  const offset = Math.floor(byteOffset / alignment) * alignment, relByteOffset = byteOffset - offset;
  const size = Math.max(4, Math.ceil((relByteOffset + byteSize) / 4) * 4);
  if (size > maxBindingSize) throw new RangeError(`[Gelatin] alignedStorageSlice requires ${size} bytes, exceeding maxBindingSize (${maxBindingSize} bytes).`);
  return { offset, size, relByteOffset };
}
