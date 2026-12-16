// @gelatin/engine/gpu: the WebGPU renderer behind mountViewer(), and what its shaders are made of.
export { WebGpuCinemaRenderer } from './renderer.mjs';
export { createProceduralStudioHDRI } from './studio-hdri.mjs';
export { COMMON_WGSL } from './pbr-include.mjs';
export { sampleOceanHeight, sampleOceanState } from './ocean.mjs';
export { R1_FEATURES, buildGpuDeviceDesc } from '../core/names.mjs';

/** Public 48-byte pre-skinned vertex layout contract (`{ pos, norm, tan }`). */
export const PRE_SKIN_LAYOUT = /* @__PURE__ */ Object.freeze({ strideBytes: 48, posOffset: 0, normOffset: 16, tanOffset: 32, version: 1 });

/** Compute a WebGPU 1.0 aligned storage buffer slice `{ offset, size, relByteOffset }`, throwing `RangeError` above `maxBindingSize`. */
export function alignedStorageSlice(byteOffset, byteSize, alignment = 256, maxBindingSize = 134217728) {
  const a = Math.max(4, alignment | 0), maxB = Math.max(4, maxBindingSize | 0);
  const start = Math.max(0, Math.floor(byteOffset)), len = Math.max(0, Math.ceil(byteSize));
  const offset = Math.floor(start / a) * a, relByteOffset = start - offset;
  const size = Math.max(4, Math.ceil((relByteOffset + len) / 4) * 4);
  if (size > maxB) throw new RangeError(`[Gelatin] alignedStorageSlice requires ${size} bytes, exceeding maxBindingSize (${maxB} bytes).`);
  return { offset, size, relByteOffset };
}
