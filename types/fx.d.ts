/**
 * @module @gelatin/engine/fx
 * Zero-dependency ergonomic GPU Compute Particles, thin WebXR Bridge,
 * and 3D HRTF Spatial Audio manager. Safe in headless/Node environments.
 */

import type { ColorInput, NumericArray, Quat, Vec3 } from './core.js';
import type { WebGpuCinemaRenderer } from './gpu.js';
import type { ViewerHandle } from './viewer.js';

export declare const PARTICLE_STRIDE_FLOATS: 8;
export declare const PARTICLE_STRIDE_BYTES: 32;
export declare const PARTICLE_COMPUTE_WGSL: string;
export declare const PARTICLE_RENDER_WGSL: string;

export type ParticlePresetName = 'sparks' | 'fireflies' | 'fountain' | 'smoke' | 'aurora';
export type ParticleBlendMode = 'additive' | 'alpha' | 'premultiplied';

export interface ParticlePresetConfig {
  readonly mode: number;
  readonly blend: ParticleBlendMode;
  readonly origin: Vec3;
  readonly spread: Vec3;
  readonly gravity: Vec3;
  readonly curlStrength: number;
  readonly speedMin: number;
  readonly speedMax: number;
  readonly drag: number;
  readonly colorStart: Vec3;
  readonly colorEnd: Vec3;
  readonly size: number;
  readonly lifeMin: number;
  readonly lifeMax: number;
  readonly hdrGain: number;
  readonly stretch: number;
  readonly softness: number;
  readonly opacity: number;
  readonly growOverLife: number;
  readonly twinkle: number;
}

export declare const PARTICLE_PRESETS: Readonly<Record<ParticlePresetName, ParticlePresetConfig>>;

export interface ParticleSystemOptions {
  id?: string;
  preset?: ParticlePresetName;
  count?: number;
  seed?: number;
  blend?: ParticleBlendMode;
  origin?: NumericArray | { x?: number; y?: number; z?: number };
  spread?: number | NumericArray;
  gravity?: number | NumericArray;
  curlStrength?: number;
  speedMin?: number;
  speedMax?: number;
  drag?: number;
  colorStart?: ColorInput;
  colorEnd?: ColorInput;
  size?: number;
  lifeMin?: number;
  lifeMax?: number;
  hdrGain?: number;
  stretch?: number;
  softness?: number;
  opacity?: number;
  growOverLife?: number;
  twinkle?: number;
  autoAttach?: boolean;
}

export interface ParticleSystemState {
  id: string;
  preset: ParticlePresetName;
  mode: number;
  count: number;
  attached: boolean;
  disposed: boolean;
  paused: boolean;
  origin: Vec3;
  spread: Vec3;
  gravity: Vec3;
  curlStrength: number;
  colorStart: Vec3;
  colorEnd: Vec3;
  size: number;
  lifeMin: number;
  lifeMax: number;
  pendingBurst: number;
}

export interface ParticleSystemHandle {
  readonly id: string;
  readonly computePassId: string;
  readonly renderPassId: string;
  readonly count: number;
  readonly preset: ParticlePresetName;
  readonly active: boolean;
  readonly disposed: boolean;
  readonly wgsl: {
    readonly compute: string;
    readonly render: string;
  };
  setOrigin(pos: NumericArray | { x?: number; y?: number; z?: number }): void;
  burst(strength?: number): void;
  updateOptions(patch: Partial<ParticleSystemOptions>): void;
  pause(): void;
  resume(): void;
  getState(): ParticleSystemState;
  dispose(): void;
}

export type WebXRMode = 'immersive-vr' | 'immersive-ar' | 'inline';
export type WebXRReferenceSpaceType = 'viewer' | 'local' | 'local-floor' | 'bounded-floor' | 'unbounded';

export interface WebXRViewPose {
  eye: 'left' | 'right' | 'none' | string;
  projectionMatrix: Float32Array | null;
  viewMatrix: Float32Array | null;
}

export interface WebXRPose {
  time: number;
  eye: Vec3;
  forward: Vec3;
  up: Vec3;
  target: Vec3;
  orientation: Quat;
  views: WebXRViewPose[];
}

export interface WebXRSessionLike {
  requestAnimationFrame(cb: (time: number, frame: unknown) => void): number;
  cancelAnimationFrame?(id: number): void;
  requestReferenceSpace(type: string): Promise<unknown>;
  addEventListener?(type: string, listener: () => void, options?: { once?: boolean }): void;
  end(): Promise<void>;
}

export interface WebXRBridgeOptions {
  referenceSpaceType?: WebXRReferenceSpaceType;
  originOffset?: Vec3;
  restoreCameraOnExit?: boolean;
  onSessionStart?: (info: { mode: WebXRMode; session: WebXRSessionLike; referenceSpace: unknown }) => void;
  onSessionEnd?: (info: { mode: WebXRMode | null }) => void;
  onPose?: (pose: WebXRPose, frame: unknown, session: WebXRSessionLike) => void;
}

export interface WebXREnterResult {
  ok: boolean;
  active: boolean;
  supported: boolean;
  mode: WebXRMode | null;
  session?: WebXRSessionLike;
  reason?: string;
}

export interface WebXRBridgeHandle {
  isSupported(mode?: WebXRMode): Promise<boolean>;
  enterXR(mode?: WebXRMode, sessionOpts?: { requiredFeatures?: string[]; optionalFeatures?: string[] }): Promise<WebXREnterResult>;
  exitXR(): Promise<{ ok: boolean; active: false }>;
  readonly active: boolean;
  readonly mode: WebXRMode | null;
  readonly session: WebXRSessionLike | null;
  readonly lastPose: WebXRPose | null;
  getState(): {
    available: boolean;
    active: boolean;
    mode: WebXRMode | null;
    referenceSpaceType: WebXRReferenceSpaceType;
    originOffset: Vec3;
    lastPose: WebXRPose | null;
  };
  dispose(): void;
}

export type SpatialPanningModel = 'HRTF' | 'equalpower';
export type SpatialDistanceModel = 'linear' | 'inverse' | 'exponential';

export interface SpatialAudioOptions {
  audioContext?: AudioContext | null;
  masterGain?: number;
  panningModel?: SpatialPanningModel;
}

export interface SpatialEmitterOptions {
  pos?: NumericArray;
  refDistance?: number;
  maxDistance?: number;
  rolloffFactor?: number;
  distanceModel?: SpatialDistanceModel;
  panningModel?: SpatialPanningModel;
  coneInnerAngle?: number;
  coneOuterAngle?: number;
  coneOuterGain?: number;
  gain?: number;
}

export interface ToneOptions {
  id?: string;
  pos?: NumericArray;
  frequency?: number;
  detune?: number;
  type?: OscillatorType;
  duration?: number;
  attack?: number;
  release?: number;
  gain?: number;
}

export interface PlayBufferOptions {
  loop?: boolean;
  playbackRate?: number;
  gain?: number;
  offset?: number;
  duration?: number;
}

export interface AudioPlaybackHandle {
  playing: boolean;
  headless?: boolean;
  emitterId?: string;
  oscillator?: OscillatorNode;
  source?: AudioBufferSourceNode;
  stop(): void;
}

export interface SpatialEmitterHandle {
  readonly id: string;
  readonly pos: Vec3;
  setPos(nextPos: NumericArray): boolean;
  setGain(gain: number): void;
  playTone(toneOpts?: ToneOptions): AudioPlaybackHandle;
  playBuffer(buffer: AudioBuffer, playOpts?: PlayBufferOptions): AudioPlaybackHandle;
  dispose(): boolean;
}

export interface SpatialAudioHandle {
  readonly supported: boolean;
  readonly context: AudioContext | null;
  readonly disposed: boolean;
  setListener(pos: NumericArray, forward?: NumericArray, up?: NumericArray): { pos: Vec3; forward: Vec3; up: Vec3 };
  createEmitter(id: string, opts?: SpatialEmitterOptions): SpatialEmitterHandle;
  updateEmitterPos(id: string, pos: NumericArray): boolean;
  removeEmitter(id: string): boolean;
  getEmitter(id: string): Record<string, unknown> | null;
  playTone(idOrOpts: string | ToneOptions, toneOpts?: ToneOptions): AudioPlaybackHandle;
  playBuffer(id: string, audioBuffer: AudioBuffer, playOpts?: PlayBufferOptions): AudioPlaybackHandle;
  setMasterGain(value: number): void;
  resume(): Promise<boolean>;
  suspend(): Promise<boolean>;
  getState(): {
    supported: boolean;
    state: AudioContextState | 'headless';
    masterGain: number;
    listener: { pos: Vec3; forward: Vec3; up: Vec3 };
    emitterCount: number;
    emitterIds: string[];
  };
  dispose(): void;
}

/** Create a GPU compute + billboard particle system wired into a mounted viewer or WebGPU renderer. */
export declare function createParticleSystem(
  viewer: ViewerHandle | WebGpuCinemaRenderer | null,
  opts?: ParticleSystemOptions,
): ParticleSystemHandle;

/** Create a thin optional WebXR bridge with automatic graceful fallback when `navigator.xr` is absent. */
export declare function createWebXRBridge(
  viewer: ViewerHandle | null,
  opts?: WebXRBridgeOptions,
): WebXRBridgeHandle;

/** Create a 3D HRTF `PannerNode` spatial audio manager (safe headless no-op outside browser AudioContext). */
export declare function createSpatialAudio(opts?: SpatialAudioOptions): SpatialAudioHandle;

declare const fxDefault: {
  readonly createParticleSystem: typeof createParticleSystem;
  readonly createWebXRBridge: typeof createWebXRBridge;
  readonly createSpatialAudio: typeof createSpatialAudio;
  readonly PARTICLE_PRESETS: typeof PARTICLE_PRESETS;
};
export default fxDefault;
