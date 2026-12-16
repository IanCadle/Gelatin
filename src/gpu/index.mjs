// @gelatin/engine/gpu: the WebGPU renderer behind mountViewer(), and what its shaders are made of.
export { WebGpuCinemaRenderer } from './renderer.mjs';
export { createProceduralStudioHDRI } from './studio-hdri.mjs';
export { COMMON_WGSL } from './pbr-include.mjs';
export { sampleOceanHeight, sampleOceanState } from './ocean.mjs';
export { R1_FEATURES, buildGpuDeviceDesc } from '../core/names.mjs';
