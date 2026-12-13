/**
 * The WebGPU types that this package mentions, as the page itself knows them: TypeScript 6 and newer have them in `lib: ["DOM"]`, and
 * `@webgpu/types` brings them to older versions. With neither, they are `any`, and nothing is added to the global names of the page.
 */

type OfThePage<Name extends string> = typeof globalThis extends Record<Name, { prototype: infer T }> ? T : any;

export type GPUAdapter = OfThePage<'GPUAdapter'>;
export type GPUBindGroup = OfThePage<'GPUBindGroup'>;
export type GPUBindGroupLayout = OfThePage<'GPUBindGroupLayout'>;
export type GPUBuffer = OfThePage<'GPUBuffer'>;
export type GPUCanvasContext = OfThePage<'GPUCanvasContext'>;
export type GPUCommandEncoder = OfThePage<'GPUCommandEncoder'>;
export type GPUComputePassEncoder = OfThePage<'GPUComputePassEncoder'>;
export type GPUComputePipeline = OfThePage<'GPUComputePipeline'>;
export type GPUDevice = OfThePage<'GPUDevice'>;
export type GPUQueue = OfThePage<'GPUQueue'>;
export type GPURenderPassEncoder = OfThePage<'GPURenderPassEncoder'>;
export type GPURenderPipeline = OfThePage<'GPURenderPipeline'>;
export type GPUSampler = OfThePage<'GPUSampler'>;
export type GPUTexture = OfThePage<'GPUTexture'>;
export type GPUTextureView = OfThePage<'GPUTextureView'>;

// Plain settings objects have no global value to look up. These take whatever the types of the browser take.
export interface GPUBindGroupLayoutEntry {
  binding: number;
  visibility: number;
  buffer?: object;
  sampler?: object;
  texture?: object;
  storageTexture?: object;
  externalTexture?: object;
}
export interface GPUVertexBufferLayout {
  arrayStride: number;
  stepMode?: 'vertex' | 'instance';
  attributes: Iterable<{ format: string; offset: number; shaderLocation: number }>;
}
export interface GPUBlendState { color: object; alpha: object }
export interface GPUMultisampleState { count?: number; mask?: number; alphaToCoverageEnabled?: boolean }
