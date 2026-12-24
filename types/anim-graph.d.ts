/**
 * @module @gelatin/engine/anim/graph
 * Hierarchical animation state machine (`createAnimationStateMachine`), 1D binary-search & 2D Johansen
 * gradient-band blend trees (`evaluateBlend1D`, `evaluateBlend2D`), and cross-skeleton humanoid retargeting
 * (`createRetargetMap`, `retargetPose`, `retargetClip`, `HUMANOID_SLOTS`, `HUMANOID_ALIASES`).
 */

import type { AnimationClip, AnimationLodOptions, BoneMask, AnimationMixer, MixerUpdateResult, BlendMode, FadeMode, InertialMode, LoopMode, Skeleton } from './anim.js';
import type { QuatInput, Vec2Input, Vec3Input } from './core.js';

export type StateParamValue = number | boolean | 'trigger';
export type Blend2DMode = 'freeform-directional' | 'freeform-cartesian';

export interface Blend1DNodeDesc {
  clip: string;
  threshold?: number;
  pos?: number;
  speed?: number;
}

export interface Blend2DNodeDesc {
  clip: string;
  pos?: Vec2Input;
  x?: number;
  y?: number;
  speed?: number;
}

export type AnimationStateDesc =
  | { type?: 'clip'; clip: string; loop?: LoopMode | boolean; speed?: number }
  | { type: 'blend1D'; param?: string; paramX?: string; nodes: readonly Blend1DNodeDesc[]; syncPhase?: boolean; loop?: LoopMode | boolean; speed?: number }
  | { type: 'blend2D'; mode?: Blend2DMode; paramX?: string; paramY?: string; nodes: readonly Blend2DNodeDesc[]; syncPhase?: boolean; loop?: LoopMode | boolean; speed?: number };

export interface AnimationTransitionDesc {
  from?: string;
  to: string;
  when?: (params: Readonly<Record<string, number | boolean>>) => boolean;
  exitTime?: number | null;
  duration?: number;
  fadeMode?: FadeMode;
  inertialMode?: InertialMode;
  halflife?: number;
  interruptible?: boolean;
  canTransitionToSelf?: boolean;
}

export interface StateChangeEvent {
  layer: string;
  state: string;
  from?: string | null;
  to?: string | null;
}

/**
 * One layer. The first layer that uses a clip plays the mixer action of that name; a later layer that uses the same clip
 * plays its own copy, registered on the mixer as `<clip>@<layer index>:<layer name>`. `mixer.stop(clip)` stops the copies
 * too, and `mixer.addClip(newClip, clip)` replaces the clip in them.
 */
export interface AnimationLayerDesc {
  name?: string;
  weight?: number;
  blendMode?: BlendMode;
  boneMask?: BoneMask | null;
  mask?: BoneMask | null;
  initial?: string;
  states: Record<string, AnimationStateDesc>;
  transitions?: readonly AnimationTransitionDesc[];
  onStateEnter?: (event: StateChangeEvent) => void;
  onStateExit?: (event: StateChangeEvent) => void;
}

export interface AnimationStateMachineConfig {
  params?: Record<string, StateParamValue>;
  layers?: readonly AnimationLayerDesc[];
  initial?: string;
  states?: Record<string, AnimationStateDesc>;
  transitions?: readonly AnimationTransitionDesc[];
  blendMode?: BlendMode;
  boneMask?: BoneMask | null;
  onStateEnter?: (event: StateChangeEvent) => void;
  onStateExit?: (event: StateChangeEvent) => void;
}

export interface AnimationStateMachine {
  readonly mixer: AnimationMixer;
  setParam(name: string, value: number | boolean): void;
  getParam(name: string): number | boolean | undefined;
  trigger(name: string): void;
  resetTrigger(name: string): void;
  setLayerWeight(layerName: string | null, weight: number): void;
  getState(layerName?: string | null): string;
  getNormalizedTime(layerName?: string | null): number;
  getWeights(layerName?: string | null): Float32Array;
  forceState(stateName: string, opts?: {
    layer?: string | null;
    duration?: number;
    fadeMode?: FadeMode;
    inertialMode?: InertialMode;
    halflife?: number;
    interruptible?: boolean;
  }): void;
  update(dt?: number, viewerOrOpts?: unknown, maybeOpts?: AnimationLodOptions | null): MixerUpdateResult | null;
  /** Ends the machine. What it played stays on the mixer, except for the copies its later layers played. */
  dispose(): void;
}

export declare function evaluateBlend1D(
  sortedThresholds: ArrayLike<number>,
  value: number,
  outWeights: Float32Array | number[],
): Float32Array | number[];

export declare function evaluateBlend2D(
  posX: ArrayLike<number>,
  posY: ArrayLike<number>,
  x: number,
  y: number,
  mode: Blend2DMode,
  outWeights: Float32Array | number[],
  mags?: ArrayLike<number> | null,
): Float32Array | number[];

export declare function createAnimationStateMachine(
  mixer: AnimationMixer,
  config?: AnimationStateMachineConfig,
): AnimationStateMachine;

// ---------------------------------------------------------------------------
// Cross-Skeleton Humanoid Retargeting
// ---------------------------------------------------------------------------

export declare const HUMANOID_SLOTS: readonly string[];
export declare const HUMANOID_ALIASES: Readonly<Record<string, readonly string[]>>;

export declare function normalizeBoneName(name: string): string;
export declare function matchHumanoidBone(name: string): string | null;

export interface RetargetBonePoseOverride {
  pos?: Vec3Input;
  rot?: QuatInput;
  quat?: QuatInput;
  scale?: Vec3Input;
}

export interface RetargetMapOptions {
  map?: Record<string, string> | null;
  autoMatch?: boolean;
  autoAlignBindPose?: boolean;
  srcTPose?: Record<string, RetargetBonePoseOverride> | null;
  dstTPose?: Record<string, RetargetBonePoseOverride> | null;
  hipScale?: number;
}

export interface RetargetBonePair {
  slot: string | null;
  srcIndex: number;
  dstIndex: number;
  srcName: string;
  dstName: string;
}

export interface RetargetMap {
  readonly srcSkel: Skeleton;
  readonly dstSkel: Skeleton;
  readonly pairs: readonly RetargetBonePair[];
  readonly pairCount: number;
  readonly srcIndices: Int32Array;
  readonly dstIndices: Int32Array;
  readonly bindTransfers: Float32Array;
  readonly srcHipsIdx: number;
  readonly dstHipsIdx: number;
  readonly srcHipHeight: number;
  readonly dstHipHeight: number;
  readonly hipScale: number;
}

export interface RetargetPoseOptions {
  retargetRoot?: boolean;
  hipScale?: number;
}

export interface RetargetClipOptions extends RetargetPoseOptions {
  name?: string;
  sampleRate?: number;
  alwaysBakeRootTranslation?: boolean;
}

export declare function createRetargetMap(
  srcSkel: Skeleton,
  dstSkel: Skeleton,
  opts?: RetargetMapOptions,
): RetargetMap;

export declare function retargetPose(
  srcSkel: Skeleton,
  dstSkel: Skeleton,
  retargetMap: RetargetMap,
  opts?: RetargetPoseOptions | null,
): Skeleton;

export declare function retargetClip(
  clip: AnimationClip,
  retargetMap: RetargetMap,
  opts?: RetargetClipOptions,
): AnimationClip;
