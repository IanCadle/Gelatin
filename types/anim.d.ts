/**
 * @module @gelatin/engine/anim
 * Zero-dependency runtime skeletal animation, multi-clip slerp blend trees,
 * analytical 2-bone IK, and deterministic 4-bone CPU linear-blend skinning.
 */

import type { Bounds, MeshData, MorphTarget, NumericArray, Quat, Vec3 } from './core.js';

export { quatNormalize, quatSlerp, sampleTrack } from './core.js';

export type AnimationPath = 'translation' | 'rotation' | 'scale' | 'weights';
export type AnimationPathInput = AnimationPath | 'pos' | 'position' | 'rot' | 'quat' | 'morphWeights';
export type AnimationInterpolation = 'LINEAR' | 'STEP' | 'CUBICSPLINE';
export type LoopMode = 'repeat' | 'once' | 'pingpong';

export interface JointInput {
  name?: string;
  parent?: number | string;
  pos?: NumericArray;
  translation?: NumericArray;
  rot?: NumericArray;
  rotation?: NumericArray;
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
  translation?: NumericArray;
  rot?: NumericArray;
  rotation?: NumericArray;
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
  readonly rootMatrix: Float32Array | null;
  readonly invMeshMatrix: Float32Array | null;
  setRootMatrix(m: NumericArray | null): void;
  setInvMeshMatrix(m: NumericArray | null): void;
  resolveJoint(idxOrName: number | string): number;
  resolveNodeIndex(nodeIdx: number): number;
  getJointIndex(idxOrName: number | string): number;
  setJointPose(idxOrName: number | string, pose: JointPosePatch): boolean;
  resetToBindPose(): void;
  update(rootMatrix?: NumericArray | null, invMeshMatrix?: NumericArray | null): Float32Array;
  getJointWorldPosition(idxOrName: number | string, out?: Float32Array | number[] | null): Vec3 | Float32Array | null;
  getJointWorldMatrix(idxOrName: number | string, out?: Float32Array): Float32Array | null;
}

export interface AnimationTrackInput {
  /** Name (or number) of the joint, node or object to move. */
  target: number | string;
  /** glTF node number, set by the importer. It wins over `target` when that node has the same name. */
  targetNode?: number;
  path: AnimationPathInput;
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
  sampleTrack(trackOrIndex: number | AnimationTrack, time: number, out?: Float32Array | null, outOff?: number): Float32Array;
}

export interface PlayOptions {
  loop?: LoopMode | boolean;
  weight?: number;
  speed?: number;
  time?: number;
}

export interface CrossFadeOptions {
  loop?: LoopMode | boolean;
  weight?: number;
  speed?: number;
  time?: number;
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
}

export interface MixerUpdateResult {
  /** Matrices of the skeleton, or of the model's first skin. */
  jointMatrices: Float32Array | null;
  /** Blended weights when the mixer has no scene objects to give them to; null otherwise. */
  morphWeights: Float32Array | null;
  activeClips: string[];
}

export interface AnimationMixerConfig {
  skeleton?: Skeleton | null;
  morphWeights?: Float32Array;
  morphTargetCount?: number;
  targets?: readonly unknown[] | Record<string, unknown> | Map<string, unknown>;
  objects?: readonly unknown[] | Record<string, unknown> | Map<string, unknown>;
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
  updateSkinMatrices(skinIndex: number, jointMatrices: Float32Array): unknown;
  updateMorphWeights(id: string, weights: Float32Array): unknown;
}

/** Plays, blends and cross-fades clips on a model, a skeleton, morph weights or scene objects. */
export interface AnimationMixer {
  readonly skeleton: Skeleton | null;
  readonly morphWeights: Float32Array | null;
  readonly timeScale: number;
  readonly clipNames: string[];
  /** Warns when some tracks of the clip match nothing the mixer moves. */
  addClip(clip: AnimationClip, alias?: string): MixerAction;
  play(name: string | AnimationClip, opts?: PlayOptions): MixerAction;
  crossFadeTo(name: string | AnimationClip, fadeDuration?: number, opts?: CrossFadeOptions): MixerAction;
  stop(name?: string | null): void;
  setWeight(name: string | AnimationClip, weight: number): void;
  setTimeScale(scale: number): void;
  /** Place the whole model or skeleton in the world; null puts it back where the file has it. `exportGLB` does not write this. */
  setRootMatrix(matrix: NumericArray | null): void;
  getAction(name: string): MixerAction | null;
  /** Advance by `dt` seconds and write the pose to the scene. Pass the viewer to show it as well. */
  update(dt?: number, viewer?: AnimationViewer | null): MixerUpdateResult;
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

export interface SkinMeshCpuInput {
  positions: Float32Array;
  normals?: Float32Array;
  joints: Uint16Array | Uint8Array | Uint32Array | readonly number[];
  weights: Float32Array | readonly number[];
  morphTargets?: MorphTarget[];
}

export interface SkinMeshCpuOptions {
  positions?: Float32Array;
  normals?: Float32Array;
  morphWeights?: NumericArray | null;
  computeBounds?: boolean;
}

export interface SkinMeshCpuResult {
  positions: Float32Array;
  normals: Float32Array | null;
  bounds?: Bounds;
}

export interface ArticulatedRigFixture {
  mesh: MeshData;
  skeleton: Skeleton;
  waveClip: AnimationClip;
  clips: Record<string, AnimationClip>;
  mixer: AnimationMixer;
}

export declare function quatMultiply(a: NumericArray, b: NumericArray): Quat;

/**
 * Create a skeleton from a list of joints, or from a skin of an imported model: `createSkeleton(asset.skins[0])`.
 * Joints without an inverse bind matrix are bound where the list places them.
 */
export declare function createSkeleton(
  skinOrJoints?: SkinInput | readonly JointInput[],
  opts?: { rootMatrix?: NumericArray | null; invMeshMatrix?: NumericArray | null },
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
 * const viewer = await createViewer(canvas, asset.scene);
 * const mixer = createAnimationMixer(asset);
 * mixer.play('Walk');                 // mixer.clipNames lists them
 * // every frame:
 * mixer.update(dt, viewer);
 * ```
 *
 * Also takes a skeleton, scene objects to move by id, or a config object.
 */
export declare function createAnimationMixer(
  target?: AnimationModel | { scene: AnimationModel } | Skeleton | AnimationMixerConfig | readonly unknown[] | Record<string, unknown> | Map<string, unknown> | null,
): AnimationMixer;
/** Analytical law-of-cosines 2-bone IK solver with C1 smooth reach clamping and pole-vector alignment. */
export declare function solveTwoBoneIK(
  rootPos: NumericArray,
  midPos: NumericArray,
  endPos: NumericArray,
  targetPos: NumericArray,
  polePos?: NumericArray | null,
): TwoBoneIKResult;
/** Solve 2-bone IK directly on a hierarchical `skeleton` and apply converted local rotations to `rootJoint` and `midJoint`. */
export declare function applyTwoBoneIK(
  skeleton: Skeleton,
  rootJoint: number | string,
  midJoint: number | string,
  endJoint: number | string,
  targetPos: NumericArray,
  polePos?: NumericArray | null,
): TwoBoneIKApplyResult;
/** Deterministic 4-bone CPU linear-blend skinning (matching GPU vertex LBS, with optional morph targets). */
export declare function skinMeshCPU(
  mesh: SkinMeshCpuInput,
  jointMatrices: Float32Array | { jointMatrices: Float32Array },
  opts?: SkinMeshCpuOptions,
): SkinMeshCpuResult;
/** Create a ready-to-use articulated skinned character rig fixture with idle/walk/wave clips. */
export declare function createArticulatedRigFixture(opts?: Record<string, unknown>): ArticulatedRigFixture;
