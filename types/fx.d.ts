/**
 * @module @gelatin/engine/fx
 * Zero-dependency ergonomic GPU Compute Particles (WebGPU) and
 * 3D HRTF Spatial Audio manager. Safe in headless/Node environments.
 */

import type { ColorInput, NumericArray, Vec3 } from './core.js';
import type { WebGpuCinemaRenderer } from './gpu.js';
import type { ViewerHandle } from './viewer.js';

export type ParticlePresetName =
  | 'sparks'
  | 'fireflies'
  | 'fountain'
  | 'smoke'
  | 'aurora'
  | 'mist'
  | 'marineSnow'
  | 'rain'
  | 'snow'
  | 'embers'
  | 'dust';
export type ParticleBlendMode = 'additive' | 'alpha' | 'premultiplied';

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
  /** Optional world-space Y floor plane for particle bounce (`null` disables floor bounce, default `null`). */
  floorY?: number | null;
  /** Enable soft-particle depth fade against resolved opaque depth (or pass fade distance in metres). */
  depthFade?: boolean | number;
  /** Soft-particle depth fade distance in metres. */
  depthFadeDistance?: number;
  /** Camera-near fade start distance in metres (opacity reaches 0 at or closer than this distance). */
  nearFadeStart?: number;
  /** Camera-near fade full-opacity distance in metres (`<= nearFadeStart` disables camera-near fade). */
  nearFadeEnd?: number;
  autoAttach?: boolean;
}

export interface ParticleSystemState {
  id: string;
  preset: ParticlePresetName;
  mode: number;
  blend: ParticleBlendMode;
  count: number;
  supported: boolean;
  attached: boolean;
  disposed: boolean;
  paused: boolean;
  origin: Vec3;
  spread: Vec3;
  gravity: Vec3;
  curlStrength: number;
  speedMin: number;
  speedMax: number;
  drag: number;
  colorStart: Vec3;
  colorEnd: Vec3;
  size: number;
  lifeMin: number;
  lifeMax: number;
  hdrGain: number;
  stretch: number;
  softness: number;
  opacity: number;
  growOverLife: number;
  twinkle: number;
  floorY: number | null;
  depthFade: boolean;
  depthFadeDistance: number;
  nearFadeStart: number;
  nearFadeEnd: number;
  pendingBurst: number;
}

export interface ParticleSystemHandle {
  readonly id: string;
  readonly computePassId: string;
  readonly renderPassId: string;
  readonly count: number;
  readonly preset: ParticlePresetName;
  readonly blend: ParticleBlendMode;
  /** `true` when backed by a WebGPU viewer/renderer, `false` on WebGL 2, Software, or headless `null`. */
  readonly supported: boolean;
  readonly active: boolean;
  readonly disposed: boolean;
  readonly wgsl: {
    readonly compute: string;
    readonly render: string;
  };
  /** Attach compute and render passes to the configured or supplied WebGPU viewer. Returns `true` if attached. */
  attach(viewer?: ViewerHandle | WebGpuCinemaRenderer | null): boolean;
  setOrigin(pos: NumericArray | { x?: number; y?: number; z?: number }): Vec3;
  burst(strength?: number): number;
  updateOptions(patch: Omit<ParticleSystemOptions, 'id' | 'count' | 'seed' | 'autoAttach'>): void;
  pause(): void;
  resume(): void;
  getState(): ParticleSystemState;
  dispose(): void;
}

export type SpatialPanningModel = 'HRTF' | 'equalpower';
export type SpatialDistanceModel = 'linear' | 'inverse' | 'exponential';

export interface RoomAcousticsOptions {
  enabled?: boolean;
  dimensions?: NumericArray;
  absorption?: number | NumericArray | { low: number; mid: number; high: number };
  wetGain?: number;
  rt60?: number | NumericArray | { low: number; mid: number; high: number };
  earlyReflections?: boolean | number;
  formula?: 'eyring' | 'sabine';
  seed?: number | string;
}

export interface RoomAcousticsState {
  enabled: boolean;
  active: boolean;
  formula: 'eyring' | 'sabine';
  dimensions: Vec3;
  volume: number;
  surfaceArea: number;
  absorption: Vec3;
  rt60: number;
  rt60Bands: { low: number; mid: number; high: number };
  wetGain: number;
  earlyReflections: number;
  seed: number;
  irLength: number;
  sampleRate: number;
}

export interface AudioParamUpdateOptions {
  immediate?: boolean;
}

export interface HrtfStats {
  activeHrtf: number;
  maxHrtfPanners: number;
  equalpowerFallback: number;
  totalEmitters: number;
}

export interface SpatialAudioOptions {
  audioContext?: AudioContext | null;
  masterGain?: number;
  panningModel?: SpatialPanningModel;
  maxHrtfPanners?: number;
  room?: RoomAcousticsOptions | null;
  onError?: (err: Error) => void;
}

export interface SpatialEmitterOptions {
  pos?: NumericArray;
  orientation?: NumericArray;
  occlusion?: number;
  reverbSend?: number;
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
  when?: number;
  syncOutputLatency?: boolean;
}

export interface PlayBufferOptions {
  loop?: boolean;
  playbackRate?: number;
  gain?: number;
  offset?: number;
  duration?: number;
  when?: number;
  syncOutputLatency?: boolean;
}

export interface AudioPlaybackHandle {
  playing: boolean;
  headless?: boolean;
  emitterId?: string;
  oscillator?: OscillatorNode;
  source?: AudioBufferSourceNode;
  startTime?: number;
  stop(): void;
}

export interface SpatialEmitterHandle {
  readonly id: string;
  readonly pos: Vec3;
  readonly orientation: Vec3;
  readonly occlusion: number;
  readonly reverbSend: number;
  setPos(nextPos: NumericArray, opts?: AudioParamUpdateOptions): boolean;
  setOrientation(dir: NumericArray, opts?: AudioParamUpdateOptions): boolean;
  setOcclusion(amount: number, opts?: AudioParamUpdateOptions): boolean;
  setReverbSend(amount: number, opts?: AudioParamUpdateOptions): boolean;
  setGain(gain: number, opts?: AudioParamUpdateOptions): void;
  playTone(toneOpts?: ToneOptions): AudioPlaybackHandle;
  playBuffer(buffer: AudioBuffer, playOpts?: PlayBufferOptions): AudioPlaybackHandle;
  dispose(): boolean;
}

export interface SpatialAudioHandle {
  readonly supported: boolean;
  readonly context: AudioContext | null;
  readonly disposed: boolean;
  setListener(pos: NumericArray, forward?: NumericArray, up?: NumericArray, opts?: AudioParamUpdateOptions): { pos: Vec3; forward: Vec3; up: Vec3 };
  createEmitter(id: string, opts?: SpatialEmitterOptions): SpatialEmitterHandle;
  updateEmitterPos(id: string, pos: NumericArray, opts?: AudioParamUpdateOptions): boolean;
  setEmitterOrientation(id: string, dir: NumericArray, opts?: AudioParamUpdateOptions): boolean;
  setEmitterOcclusion(id: string, amount: number, opts?: AudioParamUpdateOptions): boolean;
  setEmitterReverbSend(id: string, amount: number, opts?: AudioParamUpdateOptions): boolean;
  setRoomAcoustics(opts: RoomAcousticsOptions | null | false): RoomAcousticsState;
  getRoomAcoustics(): RoomAcousticsState;
  updateOcclusion(
    raycastTarget: unknown,
    opts?: { occludedAmount?: number; clearAmount?: number; epsilon?: number; mask?: number; ignore?: unknown; immediate?: boolean; raycast?: (...args: unknown[]) => unknown },
  ): Record<string, number>;
  getHrtfStats(): HrtfStats;
  getLastError(): Error | null;
  getOutputTime(): number;
  removeEmitter(id: string): boolean;
  getEmitter(id: string): Record<string, unknown> | null;
  playTone(idOrOpts: string | ToneOptions, toneOpts?: ToneOptions): AudioPlaybackHandle;
  playBuffer(id: string, audioBuffer: AudioBuffer, playOpts?: PlayBufferOptions): AudioPlaybackHandle;
  setMasterGain(value: number, opts?: AudioParamUpdateOptions): void;
  resume(opts?: { throwOnError?: boolean }): Promise<boolean>;
  suspend(opts?: { throwOnError?: boolean }): Promise<boolean>;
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

/**
 * Create a GPU compute + billboard particle system wired into a mounted WebGPU viewer or renderer.
 * Throws on unknown preset, invalid blend mode, or invalid color string.
 * On WebGL 2 or Software viewers, emits a one-time `console.warn` and returns a handle with `supported: false`.
 */
export declare function createParticleSystem(
  viewer: ViewerHandle | WebGpuCinemaRenderer | null,
  opts?: ParticleSystemOptions,
): ParticleSystemHandle;

/** Create a 3D HRTF `PannerNode` spatial audio manager (safe headless no-op outside browser AudioContext). */
export declare function createSpatialAudio(opts?: SpatialAudioOptions): SpatialAudioHandle;
