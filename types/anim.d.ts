/**
 * @module @gelatin/engine/anim
 * Zero-dependency runtime skeletal animation: hemisphere-aligned Nlerp blend trees,
 * Bollo C2 quintic & spring inertialization, additive layers, bone masks, root motion extraction,
 * dual-quaternion skinning (DQS), double-buffered `prevJointMatrices`, analytical 2-bone IK, and FABRIK.
 */

import type { NumericArray, Quat, QuatInput, TrackCursor, Vec3, Vec3Input } from './core.js';

export type AnimationPath = 'translation' | 'rotation' | 'scale' | 'weights';
export type AnimationInterpolation = 'LINEAR' | 'STEP' | 'CUBICSPLINE';
export type LoopMode = 'repeat' | 'once' | 'pingpong';
export type SkinningMode = 'lbs' | 'dqs';
export type BlendMode = 'override' | 'additive';
export type AdditiveRef = 'rest' | 'firstFrame';
export type FadeMode = 'crossfade' | 'inertial';
export type InertialMode = 'quintic' | 'spring';
export type BoneMask = Set<string | number> | readonly (string | number)[] | Map<string | number, number> | Record<string, number> | Float32Array | null;

export interface RootMotionConfig {
  root?: number | string;
  enabled?: boolean;
  mode?: 'horizontal' | 'full';
  extractTranslation?: boolean;
  extractRotation?: boolean;
  zeroPose?: boolean;
}

export interface RootMotionDelta {
  readonly deltaPos: Float32Array;
  readonly deltaQuat: Float32Array;
}

export interface FABRIKOptions {
  polePos?: NumericArray | null;
  maxIterations?: number;
  tolerance?: number;
  maxAngles?: readonly number[] | null;
}

export interface FABRIKResult {
  positions: Vec3[];
  iterations: number;
  reached: boolean;
  error: number;
}

export interface FABRIKApplyResult extends FABRIKResult {
  localQuats: Quat[];
}

export interface JointInput {
  name?: string;
  parent?: number | string;
  pos?: NumericArray;
  rot?: NumericArray;
  scale?: NumericArray;
  inverseBindMatrix?: NumericArray;
  /** glTF node the joint came from. */
  nodeIndex?: number;
  /** Placement of whatever the root joint hangs from. `setRootMatrix` replaces it. */
  parentWorldMatrix?: NumericArray;
}

/** A skin of an imported model, or anything shaped like one. */
export interface SkinInput {
  index?: number;
  joints: readonly JointInput[];
  inverseBindMatrices?: Float32Array;
  invMeshMatrix?: NumericArray | null;
}

export interface JointDescriptor {
  index: number;
  name: string;
  parent: number;
  pos: Vec3;
  rot: Quat;
  scale: Vec3;
}

export interface JointPosePatch {
  pos?: NumericArray;
  rot?: NumericArray;
  scale?: NumericArray;
}

/** Hierarchical GPU-ready skeleton with zero-GC per-frame joint matrix evaluation. */
export interface Skeleton {
  readonly jointCount: number;
  readonly joints: JointDescriptor[];
  readonly names: string[];
  readonly parents: Int32Array;
  readonly order: Int32Array;
  /** Skin that `mixer.update(dt, viewer)` sends the matrices to: the index of the imported skin, else 0. */
  readonly skinIndex: number;
  readonly bindPos: Float32Array;
  readonly bindRot: Float32Array;
  readonly bindScale: Float32Array;
  readonly localPos: Float32Array;
  readonly localRot: Float32Array;
  readonly localScale: Float32Array;
  readonly localMatrices: Float32Array;
  readonly worldMatrices: Float32Array;
  readonly inverseBindMatrices: Float32Array;
  /** Contiguous `jointCount * 16` column-major skinning matrices ready for `viewer.updateSkinMatrices()`. */
  readonly jointMatrices: Float32Array;
  /** Previous-frame skinning matrices for motion vectors / TAA. */
  readonly prevJointMatrices: Float32Array;
  readonly localDirty: Uint8Array;
  readonly worldDirty: Uint8Array;
  readonly dualQuatPalette: Float32Array | null;
  readonly prevDualQuatPalette: Float32Array | null;
  readonly skinningMode: SkinningMode;
  readonly lastUpdatedJointCount: number;
  readonly rootMatrix: Float32Array | null;
  readonly invMeshMatrix: Float32Array | null;
  setRootMatrix(m: NumericArray | null): void;
  setInvMeshMatrix(m: NumericArray | null): void;
  setSkinningMode(mode: SkinningMode): void;
  getDualQuatPalette(): Float32Array;
  getPrevJointMatrices(): Float32Array;
  capturePrevJointMatrices(): void;
  markJointDirty(idxOrName?: number | string | null): void;
  resolveJoint(idxOrName: number | string): number;
  resolveNodeIndex(nodeIdx: number): number;
  /** Throws when the skeleton has no such joint. */
  setJointPose(idxOrName: number | string, pose: JointPosePatch): void;
  resetToBindPose(): void;
  update(rootMatrix?: NumericArray | null, invMeshMatrix?: NumericArray | null, opts?: { preservePrev?: boolean; trustDirty?: boolean } | null): Float32Array;
  getJointWorldPosition(idxOrName: number | string, out?: Float32Array | number[] | null): Vec3 | Float32Array | null;
  getJointWorldMatrix(idxOrName: number | string, out?: Float32Array): Float32Array | null;
  skinVertices(
    mesh: {
      positions: NumericArray;
      normals?: NumericArray | null;
      tangents?: NumericArray | null;
      indices?: NumericArray | null;
      joints?: NumericArray | null;
      weights?: NumericArray | null;
      skinOffsets?: NumericArray | null;
      skinJointIds?: NumericArray | null;
      skinJointWeights?: NumericArray | null;
    },
    outPositions?: Float32Array | null,
    outNormals?: Float32Array | null,
    outTangents?: Float32Array | null,
  ): { positions: Float32Array; normals: Float32Array | null; tangents?: Float32Array | null };
  applyTwoBoneIK(
    rootJoint: number | string,
    midJoint: number | string,
    endJoint: number | string,
    targetPos: NumericArray,
    polePos?: NumericArray | null,
  ): TwoBoneIKApplyResult;
  applyFABRIK(jointChain: readonly (number | string)[], targetPos: NumericArray, opts?: FABRIKOptions | null): FABRIKApplyResult;
}

export interface AnimationTrackInput {
  /** Name (or number) of the joint, node or object to move. */
  target: number | string;
  /** glTF node number, set by the importer. It wins over `target` when that node has the same name. */
  targetNode?: number;
  path: AnimationPath;
  interpolation?: AnimationInterpolation;
  times: NumericArray;
  values: NumericArray;
  stride?: number;
}

export interface AnimationTrack {
  target: number | string;
  targetNode?: number;
  path: AnimationPath;
  interpolation: AnimationInterpolation;
  times: Float32Array;
  values: Float32Array;
  stride: number;
}

export interface AnimationClip {
  /** Position in the file, on imported clips. */
  readonly index?: number;
  readonly name: string;
  readonly duration: number;
  readonly tracks: AnimationTrack[];
  /** Throws when the clip has no such track. */
  sampleTrack(trackOrIndex: number | AnimationTrack, time: number, out?: Float32Array | null, outOff?: number, cursor?: TrackCursor | null, cursorOff?: number): Float32Array;
}

export interface PlayOptions {
  loop?: LoopMode | boolean;
  weight?: number;
  speed?: number;
  time?: number;
  blendMode?: BlendMode;
  additiveRef?: AdditiveRef;
  mask?: BoneMask;
  fadeMode?: FadeMode;
  inertialMode?: InertialMode;
  halflife?: number;
}

export interface MixerAction {
  readonly name: string;
  readonly clip: AnimationClip;
  active: boolean;
  paused: boolean;
  loop: LoopMode;
  weight: number;
  speed: number;
  time: number;
  direction: 1 | -1;
  blendMode: BlendMode;
  additiveRef: AdditiveRef;
  mask: BoneMask;
}

export interface AnimationLodOptions {
  cameraPos?: Vec3Input | null;
  camera?: { eye?: Vec3Input; viewProjReversedZ?: Float32Array; viewProjGL?: Float32Array } | null;
  frustum?: boolean | Float32Array | readonly number[] | readonly (readonly number[])[] | { planes?: NumericArray; viewProjReversedZ?: Float32Array; viewProjGL?: Float32Array } | ((center: Vec3, radius: number) => boolean) | null;
  frustumPlanes?: NumericArray | null;
  lodDistances?: readonly number[];
  lodIntervals?: readonly number[];
  bounds?: { center?: Vec3Input; radius?: number; min?: Vec3Input; max?: Vec3Input } | null;
  position?: Vec3Input | null;
  radius?: number;
  visible?: boolean;
  sleep?: boolean;
  forceEvaluate?: boolean;
  viewer?: AnimationViewer | null;
}

export interface AnimationLodState {
  lodLevel: number;
  evaluated: boolean;
  culled: boolean;
  throttled: boolean;
  sleeping: boolean;
  evalCount: number;
  skippedCount: number;
  accumDt: number;
}

export interface MixerUpdateResult {
  /** Matrices of the skeleton, or of the model's first skin. */
  jointMatrices: Float32Array | null;
  /** Previous-frame skinning matrices for TAA motion vectors. */
  prevJointMatrices: Float32Array | null;
  /** Dual-quaternion skinning palette when `skinningMode === 'dqs'`, else null. */
  dualQuatPalette: Float32Array | null;
  /** Blended weights when the mixer has no scene objects to give them to; null otherwise. */
  morphWeights: Float32Array | null;
  activeClips: string[];
  rootMotion: RootMotionDelta;
  readonly evaluated: boolean;
  readonly culled: boolean;
  readonly throttled: boolean;
  readonly sleeping: boolean;
  readonly lodLevel: number;
}

export interface AnimationMixerConfig {
  skeleton?: Skeleton | null;
  morphWeights?: Float32Array;
  /** Optional scene object entry, id, or list of entries/ids to auto-sync `morphWeights` onto `viewer.updateMorphWeights()`. */
  morphTarget?: string | number | { id: string | number; morphWeights?: Float32Array } | ReadonlyArray<string | number | { id: string | number; morphWeights?: Float32Array }>;
  targets?: readonly unknown[] | Record<string, unknown> | Map<string, unknown>;
  rootMotion?: RootMotionConfig | string | number | false | null;
  skinningMode?: SkinningMode;
  fadeMode?: FadeMode;
  lodDistances?: readonly number[];
  lodIntervals?: readonly number[];
  bounds?: { center?: Vec3Input; radius?: number; min?: Vec3Input; max?: Vec3Input } | null;
  radius?: number;
}

export interface AnimationMixerOptions {
  rootMotion?: RootMotionConfig | string | number | false | null;
  skinningMode?: SkinningMode;
  fadeMode?: FadeMode;
  lodDistances?: readonly number[];
  lodIntervals?: readonly number[];
  bounds?: { center?: Vec3Input; radius?: number; min?: Vec3Input; max?: Vec3Input } | null;
  radius?: number;
}

/** What the mixer needs of an imported model: the result of `loadGLB()`, or its `scene`. */
export interface AnimationModel {
  nodes: readonly unknown[];
  objects: readonly unknown[];
  skins: readonly unknown[];
  animations?: readonly AnimationClip[];
}

/** The parts of a viewer that `mixer.update(dt, viewer)` calls. */
export interface AnimationViewer {
  updateTransform(id: string, matrix: Float32Array): unknown;
  updateTransforms?(list: readonly { id: string; matrix?: Float32Array; pos?: Vec3Input; quat?: QuatInput; scale?: Vec3Input | number }[]): unknown;
  updateSkinMatrices(skinIndex: number, jointMatrices: Float32Array): unknown;
  updateMorphWeights(id: string | number, weights: Float32Array): unknown;
  updateMaterial?(ref: string | number, patch: Record<string, unknown>): unknown;
  updateLights?(index: number, light: Record<string, unknown>): unknown;
  setVisible?(ref: string | number, visible: boolean): unknown;
}

/** Plays, blends, inertializes, and cross-fades clips on a model, a skeleton, morph weights or scene objects. */
export interface AnimationMixer {
  readonly skeleton: Skeleton | null;
  readonly morphWeights: Float32Array | null;
  readonly timeScale: number;
  readonly clipNames: string[];
  readonly skinningMode: SkinningMode;
  readonly isInertializing: boolean;
  readonly rootMotion: RootMotionDelta;
  readonly prevJointMatrices: Float32Array | null;
  /** Warns when some tracks of the clip match nothing the mixer moves. */
  addClip(clip: AnimationClip, alias?: string): MixerAction;
  play(name: string | AnimationClip, opts?: PlayOptions): MixerAction;
  crossFadeTo(name: string | AnimationClip, fadeDuration?: number, opts?: PlayOptions): MixerAction;
  transitionTo(name: string | AnimationClip, duration?: number, opts?: PlayOptions): MixerAction;
  inertialize(duration?: number, opts?: { inertialMode?: InertialMode; halflife?: number }): void;
  stop(name?: string | null): void;
  setWeight(name: string | AnimationClip, weight: number): void;
  setMask(name: string | AnimationClip, mask: BoneMask): void;
  setBlendMode(name: string | AnimationClip, mode: BlendMode, additiveRef?: AdditiveRef): void;
  setRootMotion(cfg: RootMotionConfig | string | number | false | null): void;
  setSkinningMode(mode: SkinningMode): void;
  getRootMotion(): RootMotionDelta;
  getPrevJointMatrices(skinIndex?: number): Float32Array | null;
  getDualQuatPalette(skinIndex?: number): Float32Array | null;
  setTimeScale(scale: number): void;
  /** Place the whole model or skeleton in the world; null puts it back where the file has it. `exportGLB` does not write this. */
  setRootMatrix(matrix: NumericArray | null): void;
  setBounds(center: Vec3Input | { center?: Vec3Input; radius?: number; min?: Vec3Input; max?: Vec3Input } | null, radius?: number): void;
  setLodConfig(cfg?: { distances?: readonly number[]; intervals?: readonly number[] }): void;
  setSleeping(flag: boolean): void;
  getLodState(): AnimationLodState;
  getAction(name: string): MixerAction | null;
  /** Advance by `dt` seconds and write the pose to the scene. Accepts `(dt, viewer, lodOpts)` or `(dt, lodOpts)`. */
  update(dt?: number, viewerOrOpts?: AnimationViewer | AnimationLodOptions | null, lodOpts?: AnimationLodOptions | null): MixerUpdateResult;
}

export interface TwoBoneIKResult {
  midPos: Vec3;
  endPos: Vec3;
  upperQuat: Quat;
  lowerQuat: Quat;
  reached: boolean;
}

export interface TwoBoneIKApplyResult extends TwoBoneIKResult {
  upperLocalQuat: Quat;
  lowerLocalQuat: Quat;
}

/**
 * Create a skeleton from a list of joints, or from a skin of an imported model: `createSkeleton(asset.skins[0])`.
 * Joints without an inverse bind matrix are bound where the list places them.
 */
export declare function createSkeleton(
  skinOrJoints?: SkinInput | readonly JointInput[],
  opts?: { rootMatrix?: NumericArray | null; invMeshMatrix?: NumericArray | null; skinningMode?: SkinningMode },
): Skeleton;
/**
 * Create an animation clip. Throws, naming the track, on an unknown path or interpolation, a wrong number of values,
 * numbers that are not finite, and times that go backwards.
 */
export declare function createAnimationClip(name: string, tracks?: readonly AnimationTrackInput[]): AnimationClip;
/**
 * Create a mixer. For an imported model pass the loaded asset: its clips are added, and every update moves all of its parts.
 *
 * ```js
 * const asset = await loadGLB('robot.glb');
 * const mixer = createAnimationMixer(asset);
 * mixer.play('Walk'); // mixer.clipNames lists them
 * await mountViewer('#stage', asset.scene, { onTick: (dt, time, viewer) => mixer.update(dt, viewer) });
 * ```
 *
 * Also takes a skeleton, a scene or a list of its objects to move by id, or a config object.
 */
export declare function createAnimationMixer(
  target?: AnimationModel | { scene: AnimationModel } | Skeleton | AnimationMixerConfig | readonly unknown[] | Record<string, unknown> | Map<string, unknown> | null,
  opts?: AnimationMixerOptions | null,
): AnimationMixer;
export interface SkinVerticesOptions {
  skinOffsets?: NumericArray | null;
  skinJointIds?: NumericArray | null;
  skinJointWeights?: NumericArray | null;
  tangents?: NumericArray | null;
  outTangents?: Float32Array | null;
  indices?: NumericArray | null;
}

/** Hemisphere-consistent Swing-Twist decomposition (`q = swing * twist`) around any general unit `axis`. */
export declare function quatSwingTwist<S extends number[] | Float32Array = Quat, T extends number[] | Float32Array = Quat>(
  q: QuatInput,
  axis: Vec3Input,
  outSwing?: S,
  outTwist?: T,
): { swing: S; twist: T };

/** Linear Blend Skinning over 4-bone or variable-weight (>4) CSR vertex buffers with 3x3 inverse-transpose cofactor normals and Gram-Schmidt deformed tangents. */
export declare function skinVerticesLBS(
  positions: NumericArray,
  normals: NumericArray | null | undefined,
  joints: NumericArray | null | undefined,
  weights: NumericArray | null | undefined,
  jointMatrices: NumericArray,
  outPositions: Float32Array,
  outNormals?: Float32Array | null,
  opts?: SkinVerticesOptions | null,
): Float32Array;

/** Hemisphere-aligned Dual-Quaternion Skinning over 4-bone or variable-weight (>4) CSR vertex buffers. */
export declare function skinVerticesDualQuat(
  positions: NumericArray,
  normals: NumericArray | null | undefined,
  joints: NumericArray | null | undefined,
  weights: NumericArray | null | undefined,
  dualQuatPalette: NumericArray,
  outPositions: Float32Array,
  outNormals?: Float32Array | null,
  opts?: SkinVerticesOptions | null,
): Float32Array;

/** Solve 2-bone IK directly on a hierarchical `skeleton` and apply converted local rotations to `rootJoint` and `midJoint`. */
export declare function applyTwoBoneIK(
  skeleton: Skeleton,
  rootJoint: number | string,
  midJoint: number | string,
  endJoint: number | string,
  targetPos: NumericArray,
  polePos?: NumericArray | null,
): TwoBoneIKApplyResult;
