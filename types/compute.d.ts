/**
 * @module @gelatin/engine/compute
 * Serializable typed GPU compute graph compiler & single-encoder runner,
 * zero-stall multi-slot GPU->CPU readback ring, and full-mip 2D/3D/Cube/BC GPU texture uploaders.
 */

import type { GPUBuffer, GPUCommandEncoder, GPUDevice, GPUTexture, GPUTextureView } from './webgpu.js';

export type ComputeScalarType = 'f32' | 'u32' | 'i32' | 'bool';

export type ComputePrimitiveType =
  | ComputeScalarType
  | 'vec2' | 'vec2f' | 'vec2<f32>'
  | 'vec2u' | 'vec2<u32>'
  | 'vec2i' | 'vec2<i32>'
  | 'vec3' | 'vec3f' | 'vec3<f32>'
  | 'vec3u' | 'vec3<u32>'
  | 'vec3i' | 'vec3<i32>'
  | 'vec4' | 'vec4f' | 'vec4<f32>'
  | 'vec4u' | 'vec4<u32>'
  | 'vec4i' | 'vec4<i32>'
  | 'mat4' | 'mat4x4' | 'mat4x4<f32>';

export type ComputeTypeSpec = ComputePrimitiveType | string | ComputeStructLayout | ComputeStructInput;

export interface ComputeStructFieldInput {
  name: string;
  type: ComputePrimitiveType | string;
}

export interface ComputeStructInput {
  name?: string;
  fields: readonly ComputeStructFieldInput[];
}

export interface ComputeStructFieldLayout {
  name: string;
  type: string;
  scalar: 'f32' | 'u32' | 'i32';
  wgsl: string;
  align: number;
  size: number;
  components: number;
  offset: number;
  wordOffset: number;
  paddingBefore: number;
}

export interface ComputeStructLayout {
  isStruct: true;
  kind: string;
  name: string;
  wgsl: string;
  fields: ComputeStructFieldLayout[];
  byName: Record<string, ComputeStructFieldLayout>;
  align: number;
  size: number;
  stride: number;
  byteSize: number;
  wordStride: number;
  trailingPadding: number;
  wgslDecl: string;
}

export type ComputeReduceOp = 'sum' | 'prod' | 'min' | 'max' | 'bitAnd' | 'bitOr' | 'bitXor';

export interface ComputeExprNode {
  op: string;
  type: string;
  value?: number | boolean;
  name?: string;
  mask?: string;
  fieldName?: string;
  structName?: string;
  slot?: number;
  sourceId?: string;
  args?: ComputeExprNode[];
}

export type ComputeExprInput = ComputeExpr | ComputeExprNode | number | boolean | readonly (number | ComputeExpr)[];

export interface ComputeExpr {
  readonly node: ComputeExprNode;
  readonly type: string;
  readonly x: ComputeExpr;
  readonly y: ComputeExpr;
  readonly z: ComputeExpr;
  readonly w: ComputeExpr;
  swizzle(mask: string): ComputeExpr;
  field(name: string): ComputeExpr;
  get(name: string): ComputeExpr;
  add(other: ComputeExprInput): ComputeExpr;
  sub(other: ComputeExprInput): ComputeExpr;
  mul(other: ComputeExprInput): ComputeExpr;
  div(other: ComputeExprInput): ComputeExpr;
  neg(): ComputeExpr;
  abs(): ComputeExpr;
  sqrt(): ComputeExpr;
  sin(): ComputeExpr;
  cos(): ComputeExpr;
  floor(): ComputeExpr;
  ceil(): ComputeExpr;
  fract(): ComputeExpr;
  min(other: ComputeExprInput): ComputeExpr;
  max(other: ComputeExprInput): ComputeExpr;
  pow(other: ComputeExprInput): ComputeExpr;
  clamp(lo: ComputeExprInput, hi: ComputeExprInput): ComputeExpr;
  dot(other: ComputeExprInput): ComputeExpr;
  length(): ComputeExpr;
  normalize(): ComputeExpr;
  lt(other: ComputeExprInput): ComputeExpr;
  le(other: ComputeExprInput): ComputeExpr;
  gt(other: ComputeExprInput): ComputeExpr;
  ge(other: ComputeExprInput): ComputeExpr;
  eq(other: ComputeExprInput): ComputeExpr;
  ne(other: ComputeExprInput): ComputeExpr;
  bitAnd(other: ComputeExprInput): ComputeExpr;
  bitOr(other: ComputeExprInput): ComputeExpr;
  bitXor(other: ComputeExprInput): ComputeExpr;
  shl(other: ComputeExprInput): ComputeExpr;
  shr(other: ComputeExprInput): ComputeExpr;
  toF32(): ComputeExpr;
  toU32(): ComputeExpr;
  toI32(): ComputeExpr;
}

export interface ComputeExprHelpers {
  const(v: ComputeExprInput, type?: string): ComputeExpr;
  f32(v: number | ComputeExpr): ComputeExpr;
  u32(v: number | ComputeExpr): ComputeExpr;
  i32(v: number | ComputeExpr): ComputeExpr;
  vec2(x: ComputeExprInput, y: ComputeExprInput): ComputeExpr;
  vec3(x: ComputeExprInput, y: ComputeExprInput, z: ComputeExprInput): ComputeExpr;
  vec4(x: ComputeExprInput, y: ComputeExprInput, z: ComputeExprInput, w: ComputeExprInput): ComputeExpr;
  structVal(structName: string, fieldMap: Record<string, ComputeExprInput>): ComputeExpr;
  add(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  sub(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  mul(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  div(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  fma(a: ComputeExprInput, b: ComputeExprInput, c: ComputeExprInput): ComputeExpr;
  min(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  max(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  clamp(x: ComputeExprInput, lo: ComputeExprInput, hi: ComputeExprInput): ComputeExpr;
  mix(a: ComputeExprInput, b: ComputeExprInput, t: ComputeExprInput): ComputeExpr;
  select(cond: ComputeExprInput, whenTrue: ComputeExprInput, whenFalse: ComputeExprInput): ComputeExpr;
  abs(x: ComputeExprInput): ComputeExpr;
  sqrt(x: ComputeExprInput): ComputeExpr;
  sin(x: ComputeExprInput): ComputeExpr;
  cos(x: ComputeExprInput): ComputeExpr;
  dot(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  length(x: ComputeExprInput): ComputeExpr;
  normalize(x: ComputeExprInput): ComputeExpr;
  lt(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  le(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  gt(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  ge(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  eq(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  ne(a: ComputeExprInput, b: ComputeExprInput): ComputeExpr;
  uniform(name: string): ComputeExpr;
  readonly index: ComputeExpr;
}

export interface ComputeMapOptions {
  id?: string;
  noFuse?: boolean;
  workgroupSize?: number;
  dispatchIndirect?: ComputeGraphHandle | string;
}

export interface ComputePrefixSumOptions {
  id?: string;
  op?: ComputeReduceOp;
  exclusive?: boolean;
}

export interface ComputeRadixSortOptions {
  id?: string;
  bits?: number;
  radixBits?: 4 | 8;
}

export interface ComputeGraphHandle {
  readonly id: string;
  readonly type: string;
  readonly count?: ComputeGraphHandle;
  readonly keys?: ComputeGraphHandle | null;
  readonly values?: ComputeGraphHandle | null;
  map(
    fnOrExpr: ((val: ComputeExpr, helpers: ComputeExprHelpers) => ComputeExprInput) | ComputeExprInput,
    opts?: ComputeMapOptions,
  ): ComputeGraphHandle;
  reduce(op?: ComputeReduceOp, opts?: { id?: string }): ComputeGraphHandle;
  prefixSum(opts?: ComputePrefixSumOptions): ComputeGraphHandle;
  compact(
    predOrMask: ComputeGraphHandle | ((val: ComputeExpr, helpers: ComputeExprHelpers) => ComputeExprInput) | ComputeExprNode,
    opts?: { id?: string },
  ): ComputeGraphHandle;
  radixSort(values?: ComputeGraphHandle | null, opts?: ComputeRadixSortOptions): ComputeGraphHandle;
  radixSort(opts: ComputeRadixSortOptions): ComputeGraphHandle;
}

export interface ComputeGraphBuilder extends Omit<ComputeExprHelpers, 'uniform'> {
  struct(name: string, fields: readonly ComputeStructFieldInput[]): ComputeStructLayout;
  uniform(name: string, type?: ComputePrimitiveType | string, defaultValue?: number | readonly number[] | boolean): ComputeExpr;
  input(name: string, type?: ComputeTypeSpec, opts?: { length?: number | null }): ComputeGraphHandle;
  map(
    sources: ComputeGraphHandle | readonly ComputeGraphHandle[] | Record<string, ComputeGraphHandle>,
    exprOrFn: ((arg: any, helpers: ComputeExprHelpers) => ComputeExprInput) | ComputeExprInput,
    opts?: ComputeMapOptions,
  ): ComputeGraphHandle;
  reduce(source: ComputeGraphHandle | string, op?: ComputeReduceOp, opts?: { id?: string }): ComputeGraphHandle;
  prefixSum(source: ComputeGraphHandle | string, opts?: ComputePrefixSumOptions): ComputeGraphHandle;
  compact(
    source: ComputeGraphHandle | string,
    predOrMask: ComputeGraphHandle | ((val: ComputeExpr, helpers: ComputeExprHelpers) => ComputeExprInput) | ComputeExprNode,
    opts?: { id?: string },
  ): ComputeGraphHandle;
  radixSort(
    keys: ComputeGraphHandle | string,
    values?: ComputeGraphHandle | string | null,
    opts?: ComputeRadixSortOptions,
  ): ComputeGraphHandle;
  dispatchIndirect(countHandle: ComputeGraphHandle | string, workgroupSize?: number): { countId: string; workgroupSize: number };
  output(name: string, handle: ComputeGraphHandle | string): ComputeGraphHandle | string;
}

export interface ComputeGraphAst {
  version: 1;
  name: string;
  structs: Record<string, { name: string; fields: ComputeStructFieldInput[] }>;
  uniforms: Array<{ name: string; type: string; defaultValue: number | number[] | boolean }>;
  inputs: Array<{ name: string; type: string; length: number | null }>;
  nodes: Array<Record<string, unknown> & { id: string; kind: string; type: string }>;
  outputs: Record<string, string>;
}

export interface CompiledComputePass {
  id: string;
  kind: 'indirectArgs' | 'map' | 'reduce' | 'prefixSum' | 'compact' | 'radixSort';
  wgsl: string;
  entryPoint?: string;
  entryPoints?: string[];
  storageBufferCount: number;
  workgroupMemoryBytes: number;
  workgroupSize: number;
  outputId?: string;
  outputType?: string;
  predWgsl?: string;
  scanWgsl?: string;
  indirectDispatch?: { countId: string; indirectBufferId: string; workgroupSize: number } | null;
  [key: string]: unknown;
}

export interface CompiledComputeGraph {
  kind: 'CompiledComputeGraph';
  ast: ComputeGraphAst;
  structs: Record<string, ComputeStructLayout>;
  passes: CompiledComputePass[];
  outputs: Record<string, string>;
  hasIndirectDispatch: boolean;
  maxStorageBuffersUsed: number;
  maxWorkgroupMemoryBytes: number;
  fusionReport: {
    originalMapNodes: number;
    emittedMapPasses: number;
    fusedNodesCount: number;
    chains: string[][];
  };
}

export interface DefineComputeGraphOptions {
  name?: string;
  compile?: boolean;
  fuse?: boolean;
  maxStorageBuffers?: number;
}

export interface CompileComputeGraphOptions {
  fuse?: boolean;
  maxStorageBuffers?: number;
}

export interface ComputeGraph {
  kind: 'ComputeGraph';
  ast: ComputeGraphAst;
  compiled: CompiledComputeGraph | null;
  serialize(): string;
  createRunner(device?: GPUDevice | null): ComputeGraphRunner;
}

export type ComputeCpuInputValue = ArrayBufferView | readonly number[] | readonly Record<string, unknown>[];
export type ComputeUniformValues = Record<string, number | readonly number[] | boolean>;

export interface ComputeGraphGpuRunResult {
  outputs: Record<string, GPUBuffer | undefined>;
  buffers: Map<string, GPUBuffer>;
  dispatches: number;
  indirectDispatches: number;
  destroy(): void;
}

export interface ComputeGraphEncodeBindings {
  /** Override device if not passed to `ComputeGraphRunner` constructor. */
  device?: GPUDevice;
  /** Input `GPUBuffer` bindings (zero-copy) or CPU arrays written into persistent cached GPU buffers. */
  inputs?: Record<string, GPUBuffer | ComputeCpuInputValue>;
  /** Optional external output `GPUBuffer` targets keyed by graph output name or internal node ID (`null` unbinds back to internal buffer). */
  outputs?: Record<string, GPUBuffer | null>;
  /** Explicit per-input element counts when binding raw `GPUBuffer`s. */
  counts?: Record<string, number>;
  /** Default element count when binding raw `GPUBuffer`s. */
  count?: number;
  /** Uniform overrides written before dispatch. */
  uniforms?: ComputeUniformValues;
}

export interface ComputeGraphEncodeResult {
  outputs: Record<string, GPUBuffer | undefined>;
  buffers: Map<string, GPUBuffer>;
  dispatches: number;
  indirectDispatches: number;
  bindGroupCreations: number;
  bindGroupHits: number;
}

export declare class ComputeGraphRunner {
  readonly compiled: CompiledComputeGraph;
  device: GPUDevice | null;
  disposed: boolean;

  constructor(graphOrCompiled: ComputeGraph | CompiledComputeGraph | ComputeGraphAst, device?: GPUDevice | null);

  runCpu(
    inputs?: Record<string, ComputeCpuInputValue>,
    uniformValues?: ComputeUniformValues,
  ): Record<string, unknown>;

  runGpu(
    deviceOrNull: GPUDevice | null | undefined,
    inputs?: Record<string, ComputeCpuInputValue>,
    uniformValues?: ComputeUniformValues,
  ): ComputeGraphGpuRunResult;

  /**
   * Record all compute passes directly onto an external `GPUCommandEncoder` using cached
   * pipelines, persistent scratch/uniform buffers, and cached bind groups — zero `queue.submit()`.
   */
  encode(commandEncoder: GPUCommandEncoder, bindings?: ComputeGraphEncodeBindings): ComputeGraphEncodeResult;

  destroy(): void;
  dispose(): void;
}

export declare function layoutStructStd430(
  fieldsOrSpec: readonly ComputeStructFieldInput[] | ComputeStructInput,
  name?: string,
): ComputeStructLayout;

export declare function packStructStd430(
  layout: ComputeStructLayout | readonly ComputeStructFieldInput[] | ComputeStructInput,
  records: readonly Record<string, unknown>[],
): Uint32Array;

export declare function unpackStructStd430(
  layout: ComputeStructLayout | readonly ComputeStructFieldInput[] | ComputeStructInput,
  data: ArrayBuffer | ArrayBufferView,
): Array<Record<string, number | number[]>>;

export declare function defineComputeGraph(
  fn: (g: ComputeGraphBuilder) => ComputeGraphHandle | Record<string, ComputeGraphHandle> | void,
  opts?: DefineComputeGraphOptions,
): ComputeGraph;

export declare function serializeComputeGraph(graphOrAst: ComputeGraph | ComputeGraphAst): string;
export declare function deserializeComputeGraph(json: string | ComputeGraphAst): ComputeGraphAst;

export declare function compileComputeGraph(
  rawAst: ComputeGraph | ComputeGraphAst,
  opts?: CompileComputeGraphOptions,
): CompiledComputeGraph;

// ============================================================================
// Zero-Stall Async GPU->CPU Readback Ring (G2)
// ============================================================================

export interface ReadbackRingOptions {
  /** Number of staging ring slots (`MAP_READ | COPY_DST`). Defaults to `3`. */
  slots?: number;
  /** Optional debug label prefix for staging GPU buffers. */
  label?: string;
}

export interface ReadbackSnapshot {
  readonly bytes: Uint8Array;
  readonly generation: number;
  readonly frame: number;
}

export interface ReadbackRing {
  readonly byteSize: number;
  readonly alignedByteSize: number;
  readonly slotCount: number;
  readonly pending: number;
  readonly disposed: boolean;
  /** Record `copyBufferToBuffer` onto `encoder` if a free staging slot exists; returns `false` (no-op, never stalls) when all slots are busy. */
  encodeCopy(encoder: GPUCommandEncoder, srcBuffer: GPUBuffer, srcOffset?: number, size?: number): boolean;
  /** Kick off non-blocking `mapAsync(GPUMapMode.READ)` on copied slots after `queue.submit()`, copying into the persistent CPU snapshot and unmapping immediately. */
  onSubmitted(): Promise<boolean>;
  /** Most recent resolved CPU byte snapshot (`generation === 0` before first completion). */
  latest(): ReadbackSnapshot;
  /** Zero-copy `Float32Array` view over the persistent CPU snapshot buffer. */
  latestFloat32(): Float32Array;
  /** Destroy all staging buffers and cancel further updates safely. */
  dispose(): void;
}

export declare function createReadbackRing(
  device: GPUDevice,
  byteSize: number,
  opts?: ReadbackRingOptions,
): ReadbackRing;

// ============================================================================
// Full-Mip 2D / 3D / Cube / BC Texture Uploader (G5-upload)
// ============================================================================

export type UploadTextureDimension = '2d' | '2d-array' | '3d' | 'cube';
export type UploadTextureViewDimension = '2d' | '2d-array' | '3d' | 'cube' | 'cube-array';

export type UploadTextureFormat =
  | 'r8unorm'
  | 'rg8unorm'
  | 'rgba8unorm'
  | 'rgba8unorm-srgb'
  | 'rgba16float'
  | 'rg16float'
  | 'r32float'
  | 'rg32float'
  | 'rgba32float'
  | 'r16float'
  | 'bc1-rgba-unorm'
  | 'bc1-rgba-unorm-srgb'
  | 'bc3-rgba-unorm'
  | 'bc3-rgba-unorm-srgb'
  | 'bc4-r-unorm'
  | 'bc5-rg-unorm'
  | 'bc6h-rgb-ufloat'
  | 'bc7-rgba-unorm'
  | 'bc7-rgba-unorm-srgb';

export type UploadTextureData = ArrayBufferView | ArrayBuffer;

export interface UploadTextureMipObject {
  data?: UploadTextureData;
  faces?: readonly UploadTextureData[];
  width?: number;
  height?: number;
  depth?: number;
  depthOrArrayLayers?: number;
  bytesPerRow?: number;
  rowsPerImage?: number;
  offset?: number;
}

export type UploadTextureMipLevel =
  | UploadTextureData
  | readonly UploadTextureData[]
  | UploadTextureMipObject;

export interface UploadTextureDesc {
  dimension?: UploadTextureDimension;
  format?: UploadTextureFormat;
  width: number;
  height: number;
  depth?: number;
  depthOrArrayLayers?: number;
  mipLevelCount?: number;
  mipLevels?: readonly UploadTextureMipLevel[];
  data?: UploadTextureData;
  faces?: readonly UploadTextureData[];
  bytesPerRow?: number;
  rowsPerImage?: number;
  offset?: number;
  usage?: number;
  viewDimension?: UploadTextureViewDimension;
  label?: string;
  checkFeatures?: boolean;
}

export interface UploadedTexture {
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  readonly width: number;
  readonly height: number;
  readonly depthOrArrayLayers: number;
  readonly mipLevelCount: number;
  readonly format: UploadTextureFormat;
  readonly dimension: UploadTextureDimension;
  readonly viewDimension: UploadTextureViewDimension;
  dispose(): void;
}

export declare function uploadTexture(device: GPUDevice, desc: UploadTextureDesc): UploadedTexture;
