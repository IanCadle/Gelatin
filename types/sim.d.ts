/**
 * @module @gelatin/engine/sim
 * Zero-dependency spatial queries (flat spatial-midpoint BVH trimesh, 2D-DDA heightfields,
 * raycast, sphereCast, overlaps, exact triggers), fixed-timestep loop, input manager,
 * deterministic RNG & replay recorder, swept-capsule character controller, and
 * first-class optional `@dimforge/rapier3d-compat` rigid-body physics adapter.
 */

import type { MeshData, NumericArray, Quat, QuatInput, Vec3, Vec3Input } from './core.js';

export declare const SIM_SCHEMA: 'gelatin.sim.v1';

export type BodyTypeName = 'static' | 'dynamic' | 'kinematic';
export type SpatialBodyTypeName = 'static' | 'kinematic';
export type ShapeTypeName = 'sphere' | 'box' | 'capsule' | 'heightfield' | 'trimesh' | 'cylinder';

export declare const BODY_TYPES: Readonly<{
  static: 0;
  dynamic: 1;
  kinematic: 2;
}>;

export declare const SHAPE_TYPES: Readonly<{
  sphere: 0;
  box: 1;
  capsule: 2;
  heightfield: 3;
  trimesh: 4;
  cylinder: 5;
}>;

/** String identifier returned by `world.addBody()` and accepted by all body mutators and queries. */
export type BodyHandle = string;

export interface TrimeshBVH {
  readonly positions: Float32Array;
  readonly indices: Uint32Array;
  readonly triCount: number;
  readonly nodeCount: number;
  readonly bvhMin: Float32Array;
  readonly bvhMax: Float32Array;
  readonly bvhLeft: Int32Array;
  readonly bvhRight: Int32Array;
  readonly triOrder: Uint32Array;
}

export interface HeightfieldBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly minZ: number;
  readonly maxZ: number;
}

export interface HeightfieldShapeSpec {
  type?: 'heightfield';
  heights?: NumericArray;
  data?: NumericArray;
  cols?: number;
  rows?: number;
  side?: number;
  sizeX?: number;
  sizeZ?: number;
  size?: number | readonly [number, number];
  originX?: number;
  originZ?: number;
  heightAt?: (x: number, z: number) => number;
  bounds?: Partial<HeightfieldBounds>;
  normalEps?: number;
}

export interface HeightfieldSample {
  height: number;
  normal: Vec3;
}

export interface HeightfieldCollider {
  readonly _isHeightfieldCollider: true;
  readonly isAnalytic: boolean;
  readonly cols: number;
  readonly rows: number;
  readonly bounds: HeightfieldBounds;
  sample(x: number, z: number): HeightfieldSample | null;
  raycast(origin: NumericArray, dir: NumericArray, maxDist?: number): RaycastHit;
}

export type ShapeSpecObject =
  | { type: 'sphere'; radius?: number }
  | { type: 'box'; halfExtents?: Vec3Input | number; size?: Vec3Input | number }
  | { type: 'capsule'; radius?: number; halfHeight?: number; height?: number }
  | { type: 'cylinder'; radius?: number; halfHeight?: number; height?: number }
  | ({ type: 'heightfield' } & HeightfieldShapeSpec)
  | { type: 'trimesh'; mesh?: MeshData | TrimeshBVH; positions?: NumericArray; indices?: NumericArray };

export interface SpatialBodyDesc {
  id?: string;
  objectId?: string;
  type?: SpatialBodyTypeName;
  shape?: ShapeTypeName | ShapeSpecObject;
  /** Sphere, capsule, or cylinder radius in metres. */
  radius?: number;
  /** Box half-extents `[hx, hy, hz]` (or uniform scalar) in metres. */
  halfExtents?: Vec3Input | number;
  /** Full box size `[sx, sy, sz]` (or uniform scalar), or heightfield world span in metres. */
  size?: Vec3Input | number;
  /** Capsule half-segment length or cylinder half-height in metres. */
  halfHeight?: number;
  /** Capsule or cylinder total height in metres. */
  height?: number;
  /** Heightfield data, `HeightfieldCollider`, or analytic sampler when `shape === 'heightfield'`. */
  heightfield?: HeightfieldShapeSpec | HeightfieldCollider | readonly unknown[];
  heights?: NumericArray;
  data?: NumericArray;
  cols?: number;
  rows?: number;
  side?: number;
  sizeX?: number;
  sizeZ?: number;
  originX?: number;
  originZ?: number;
  heightAt?: (x: number, z: number) => number;
  bounds?: Partial<HeightfieldBounds>;
  normalEps?: number;
  /** Trimesh mesh or pre-built BVH when `shape === 'trimesh'`. */
  mesh?: MeshData | TrimeshBVH;
  positions?: NumericArray;
  indices?: NumericArray;
  pos?: Vec3Input;
  position?: Vec3Input;
  quat?: QuatInput;
  rotation?: QuatInput;
  rot?: Vec3Input | QuatInput;
  linVel?: Vec3Input;
  velocity?: Vec3Input;
  angVel?: Vec3Input;
  layer?: number;
  mask?: number;
}

export interface BodyDesc extends Omit<SpatialBodyDesc, 'type'> {
  type?: BodyTypeName;
  mass?: number;
  restitution?: number;
  friction?: number;
  linearDamping?: number;
  angularDamping?: number;
  canSleep?: boolean;
  /** Enable Continuous Collision Detection (CCD) on dynamic Rapier bodies to prevent fast-body tunneling. */
  ccd?: boolean;
  enableCcd?: boolean;
  /** Create collider as a non-solid sensor/trigger volume. */
  sensor?: boolean;
  isSensor?: boolean;
  lockRotation?: boolean | readonly [boolean, boolean, boolean];
}

export interface BodyTransform {
  pos: Vec3;
  quat: Quat;
}

export interface SpatialBodyState {
  id: string;
  objectId: string;
  type: SpatialBodyTypeName;
  shape: ShapeTypeName;
  pos: Vec3;
  quat: Quat;
  linVel: Vec3;
  angVel: Vec3;
  layer: number;
  mask: number;
}

export interface BodyState {
  id: string;
  objectId: string;
  type: BodyTypeName;
  shape: ShapeTypeName;
  pos: Vec3;
  quat: Quat;
  linVel: Vec3;
  angVel: Vec3;
  awake: boolean;
  mass: number;
  friction: number;
  restitution: number;
  isSensor: boolean;
  layer: number;
  mask: number;
}

export interface TriggerDesc {
  id?: string;
  shape?: 'box' | 'sphere';
  pos?: Vec3Input;
  position?: Vec3Input;
  quat?: QuatInput;
  rotation?: QuatInput;
  rot?: Vec3Input | QuatInput;
  halfExtents?: Vec3Input | number;
  size?: Vec3Input | number;
  radius?: number;
  mask?: number;
  includeStatic?: boolean;
}

export interface TriggerEvent {
  type: 'enter' | 'stay' | 'exit';
  triggerId: string;
  bodyId: string;
  tick: number;
}

export interface StepResult {
  subSteps: number;
  tick: number;
  alpha: number;
  events: readonly TriggerEvent[];
}

export interface SpatialQueryOptions {
  mask?: number;
  ignore?: string | readonly string[] | Set<string> | null;
}

export interface RaycastHit {
  hit: boolean;
  bodyId: string | null;
  distance: number;
  point: Vec3 | null;
  normal: Vec3 | null;
}

export interface SpatialBodySnapshot {
  id: string;
  objectId: string;
  type: SpatialBodyTypeName;
  shape: Record<string, unknown>;
  layer: number;
  mask: number;
  pos: Vec3;
  prevPos: Vec3;
  quat: Quat;
  prevQuat: Quat;
  linVel: Vec3;
  angVel: Vec3;
}

export interface RapierBodySnapshot {
  id: string;
  objectId: string;
  type: BodyTypeName;
  shape: ShapeTypeName;
  layer: number;
  mask: number;
  isSensor: boolean;
  mass: number;
  friction: number;
  restitution: number;
  rbHandle: number | null;
  colHandle: number | null;
  order: number;
  pP: Vec3;
  pQ: Quat;
}

export interface TriggerSnapshot {
  id: string;
  shape?: 'box' | 'sphere';
  pos?: Vec3;
  quat?: Quat;
  halfExtents?: Vec3;
  radius?: number;
  mask?: number;
  includeStatic?: boolean;
  rbHandle?: number | null;
  colHandle?: number | null;
  order?: number;
  pP?: Vec3;
  pQ?: Quat;
  inside: string[];
}

export interface CharacterControllerSnapshot {
  schema: 'gelatin.sim.v1';
  id: string | null;
  position: Vec3;
  velocity: Vec3;
  grounded: boolean;
  onSlope: boolean;
  groundNormal: Vec3;
  coyoteTimer: number;
  extVel: [number, number];
  groundBodyId: string | null;
  lastGroundPos: Vec3 | null;
}

export interface SpatialSnapshot {
  schema: 'gelatin.sim.v1';
  backend: 'spatial';
  tick: number;
  accumulator: number;
  bodies: SpatialBodySnapshot[];
  triggers: TriggerSnapshot[];
  controllers: CharacterControllerSnapshot[];
}

export interface RapierSnapshot {
  schema: 'gelatin.sim.v1';
  backend: 'rapier';
  tick: number;
  accumulator: number;
  gravity: Vec3;
  bodies: RapierBodySnapshot[];
  triggers: TriggerSnapshot[];
  controllers: CharacterControllerSnapshot[];
  raw: number[] | null;
}

export type SimSnapshot = SpatialSnapshot | RapierSnapshot;

export interface SpatialWorldSoA {
  readonly flags: Uint16Array;
  readonly pos: Float32Array;
  readonly prevPos: Float32Array;
  readonly quat: Float32Array;
  readonly prevQuat: Float32Array;
  readonly linVel: Float32Array;
  readonly angVel: Float32Array;
  readonly aabb: Float32Array;
}

export interface SpatialWorldOptions {
  fixedDt?: number;
  maxSubSteps?: number;
  maxBodies?: number;
}

export interface PhysicsSyncViewerLike {
  updateTransform(idOrIndex: string | number, transformOrMatrix: NumericArray | Record<string, unknown>): unknown;
}

export interface PhysicsSyncSceneLike {
  objects?: Array<{
    id?: string;
    transform?: { pos?: Vec3; quat?: Quat; scale?: Vec3 };
    pos?: Vec3;
    quat?: Quat;
    scale?: Vec3;
    matrix?: Float32Array | number[];
  }>;
}

export type SyncSceneTarget = PhysicsSyncSceneLike | PhysicsSyncSceneLike['objects'];
export type SyncSceneOptions = number | PhysicsSyncViewerLike | { alpha?: number; viewer?: PhysicsSyncViewerLike | null };

/** Zero-dependency spatial query, BVH, heightfield, kinematic, trigger, and swept-capsule world (no rigid-body solver). */
export interface SpatialWorld {
  readonly backend: 'spatial';
  readonly tick: number;
  readonly bodyCount: number;
  readonly fixedDt: number;
  readonly soa: SpatialWorldSoA;
  addBody(desc?: SpatialBodyDesc): BodyHandle;
  removeBody(idOrHandle: BodyHandle): boolean;
  hasBody(id: BodyHandle): boolean;
  getBodyTransform(idOrHandle: BodyHandle, alpha?: number, out?: BodyTransform | null): BodyTransform | null;
  getBodyState(idOrHandle: BodyHandle): SpatialBodyState | null;
  setBodyPosition(idOrHandle: BodyHandle, p: NumericArray, qDesc?: NumericArray | null, opts?: { teleport?: boolean } | null): void;
  setLinearVelocity(idOrHandle: BodyHandle, v: NumericArray): void;
  setAngularVelocity(idOrHandle: BodyHandle, v: NumericArray): void;
  setBodyVelocity(idOrHandle: BodyHandle, linVel?: NumericArray | null, angVel?: NumericArray | null): void;
  addTrigger(desc?: TriggerDesc): string;
  removeTrigger(id: string): boolean;
  setTriggerPosition(id: string, p: NumericArray, qDesc?: NumericArray | null): void;
  onTrigger(cb: (event: TriggerEvent) => void): () => void;
  step(dt?: number): StepResult;
  raycast(origin: NumericArray, dir: NumericArray, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  sphereCast(origin: NumericArray, dir: NumericArray, radius: number, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  overlapBox(center: NumericArray, halfExtents: NumericArray, opts?: SpatialQueryOptions): string[];
  overlapSphere(center: NumericArray, radius: number, opts?: SpatialQueryOptions): string[];
  syncToScene(scene: SyncSceneTarget, alphaOrViewer?: SyncSceneOptions, viewer?: PhysicsSyncViewerLike | null): number;
  snapshot(): SpatialSnapshot;
  restore(snap: SpatialSnapshot): void;
  dispose(): void;
}

/** First-class rigid-body physics world backed by optional `@dimforge/rapier3d-compat`. */
export interface PhysicsWorld {
  readonly backend: 'rapier';
  readonly tick: number;
  readonly bodyCount: number;
  readonly fixedDt: number;
  readonly gravity: Float32Array;
  readonly rawWorld: unknown;
  setGravity(gravity: NumericArray): void;
  addBody(desc?: BodyDesc): BodyHandle;
  removeBody(idOrHandle: BodyHandle): boolean;
  hasBody(id: BodyHandle): boolean;
  getBodyTransform(idOrHandle: BodyHandle, alpha?: number, out?: BodyTransform | null): BodyTransform | null;
  getBodyState(idOrHandle: BodyHandle): BodyState | null;
  setBodyPosition(idOrHandle: BodyHandle, p: NumericArray, qDesc?: NumericArray | null, opts?: { teleport?: boolean } | null): void;
  setLinearVelocity(idOrHandle: BodyHandle, v: NumericArray): void;
  setAngularVelocity(idOrHandle: BodyHandle, v: NumericArray): void;
  setBodyVelocity(idOrHandle: BodyHandle, linVel?: NumericArray | null, angVel?: NumericArray | null): void;
  applyImpulse(idOrHandle: BodyHandle, impulse: NumericArray, worldPt?: NumericArray | null): void;
  applyForce(idOrHandle: BodyHandle, force: NumericArray, worldPt?: NumericArray | null): void;
  wakeBody(idOrHandle: BodyHandle): void;
  sleepBody(idOrHandle: BodyHandle): void;
  isSleeping(idOrHandle: BodyHandle): boolean;
  addTrigger(desc?: TriggerDesc): string;
  removeTrigger(id: string): boolean;
  setTriggerPosition(id: string, p: NumericArray, qDesc?: NumericArray | null): void;
  onTrigger(cb: (event: TriggerEvent) => void): () => void;
  step(dt?: number): StepResult;
  raycast(origin: NumericArray, dir: NumericArray, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  sphereCast(origin: NumericArray, dir: NumericArray, radius: number, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  overlapBox(center: NumericArray, halfExtents: NumericArray, opts?: SpatialQueryOptions): string[];
  overlapSphere(center: NumericArray, radius: number, opts?: SpatialQueryOptions): string[];
  syncToScene(scene: SyncSceneTarget, alphaOrViewer?: SyncSceneOptions, viewer?: PhysicsSyncViewerLike | null): number;
  snapshot(): RapierSnapshot;
  restore(snap: RapierSnapshot): void;
  dispose(): void;
}

export interface AttachedRapierPhysicsWorld extends PhysicsWorld {
  /** Sync all bodies into the bound scene (and live viewer GPU transforms if attached). */
  sync(alpha?: number): number;
}

export interface CharacterControllerOptions {
  id?: string;
  radius?: number;
  height?: number;
  maxSlopeDeg?: number;
  stepHeight?: number;
  /** Vertical gravity acceleration in m/s² (negative pulls downward, e.g. `-22`; positive floats upward). */
  gravity?: number;
  jumpSpeed?: number;
  coyoteTime?: number;
  skinWidth?: number;
  snapDistance?: number;
  mask?: number;
  ignore?: string | readonly string[] | Set<string> | null;
  /** Optional kinematic proxy body ID updated each `move()` so the character activates world triggers (automatically excluded from self-collision). */
  syncBody?: BodyHandle | null;
  position?: Vec3Input;
  pos?: Vec3Input;
}

export interface CharacterMoveOptions {
  jump?: boolean;
  /** Per-step vertical gravity override in m/s² (negative pulls downward, `0` disables gravity). */
  gravity?: number;
}

export interface CharacterMoveResult {
  position: Vec3;
  velocity: Vec3;
  grounded: boolean;
  onSlope: boolean;
  groundNormal: Vec3;
  steppedUp: boolean;
  hitBodies: string[];
}

/** First-class swept-capsule character controller with collide-and-slide, stair step-up, slope limit, moving-platform carry, and coyote jump. */
export interface CharacterController {
  id: string | null;
  readonly radius: number;
  readonly height: number;
  readonly position: Vec3;
  readonly velocity: Vec3;
  readonly grounded: boolean;
  readonly onSlope: boolean;
  readonly groundNormal: Vec3;
  readonly coyoteTimer: number;
  move(wishVel: NumericArray, dt?: number, opts?: CharacterMoveOptions): CharacterMoveResult;
  teleport(p: NumericArray): void;
  setVelocity(v: NumericArray): void;
  snapshot(): CharacterControllerSnapshot;
  restore(snap: CharacterControllerSnapshot): void;
}

export interface FixedLoopOptions {
  fixedDt?: number;
  maxSubSteps?: number;
  onTick?: ((fixedDt: number, tick: number) => void) | null;
}

export interface FixedLoopStepResult {
  subSteps: number;
  tick: number;
  alpha: number;
}

export interface FixedLoopSnapshot {
  schema: 'gelatin.sim.v1';
  fixedDt: number;
  tick: number;
  accumulator: number;
  alpha: number;
}

export declare class FixedTimestepLoop {
  readonly fixedDt: number;
  readonly maxSubSteps: number;
  constructor(opts?: FixedLoopOptions | number);
  readonly tick: number;
  readonly accumulator: number;
  readonly alpha: number;
  step(dt?: number, cb?: ((fixedDt: number, tick: number) => void) | null): FixedLoopStepResult;
  reset(): void;
  snapshot(): FixedLoopSnapshot;
  restore(snap: FixedLoopSnapshot): void;
}

export interface SeededRngSnapshot {
  schema: 'gelatin.sim.v1';
  state: number;
}

export interface SeededRng {
  readonly state: number;
  next(): number;
  range(lo: number, hi: number): number;
  int(lo: number, hi: number): number;
  pick<T>(arr: readonly T[]): T | undefined;
  snapshot(): SeededRngSnapshot;
  restore(snap: SeededRngSnapshot): void;
}

export interface ReplayData<T = unknown> {
  schema: 'gelatin.sim.v1';
  meta: Record<string, unknown>;
  frames: Array<{ tick: number; input: T }>;
}

export interface ReplayRecorder<T = unknown> {
  readonly length: number;
  record(tick: number, input: T): void;
  getInput(tick: number): T | null;
  hasTick(tick: number): boolean;
  reset(): void;
  export(): ReplayData<T>;
  import(data: ReplayData<T>): void;
}

export interface InputPointerState {
  x: number;
  y: number;
  dx: number;
  dy: number;
  buttons: number;
  wheel: number;
}

export interface InputManagerOptions {
  bindings?: Record<string, string | readonly string[]>;
}

export interface InputManagerSnapshot {
  schema: 'gelatin.sim.v1';
  down: string[];
  pressed: string[];
  released: string[];
  pointer: InputPointerState;
}

export interface InputManager {
  readonly disposed: boolean;
  bind(action: string, keys: string | readonly string[]): void;
  setKey(code: string, isDown: boolean): void;
  setPointer(patch?: Partial<InputPointerState>): void;
  isDown(keyOrAction: string): boolean;
  wasPressed(keyOrAction: string): boolean;
  wasReleased(keyOrAction: string): boolean;
  getAxis(neg: string, pos: string): number;
  getMoveVector(bindings?: { left?: string; right?: string; forward?: string; backward?: string }): [number, number];
  getPointer(): InputPointerState;
  endFrame(): void;
  snapshot(): InputManagerSnapshot;
  restore(snap: InputManagerSnapshot): void;
  dispose(): void;
}

export interface RapierPhysicsWorldOptions {
  gravity?: Vec3Input;
  fixedDt?: number;
  maxSubSteps?: number;
}

export interface CreatePhysicsWorldOptions extends RapierPhysicsWorldOptions {
  /** Initialized `@dimforge/rapier3d-compat` module (call `await RAPIER.init()` first). */
  rapier?: unknown;
  RAPIER?: unknown;
}

/** Build a flat spatial-midpoint BVH over static triangle geometry for fast trimesh raycasts and sweeps. */
export declare function buildTrimeshBVH(positions: NumericArray, indices?: NumericArray | null): TrimeshBVH;

/** Alias for `buildTrimeshBVH`. */
export declare const createBVH: typeof buildTrimeshBVH;

/** Build a standalone heightfield collider supporting exact 2D-DDA raycasts and height/normal sampling. */
export declare function createHeightfieldCollider(desc: HeightfieldShapeSpec): HeightfieldCollider;

/** Cast a ray against a `SpatialWorld`, `PhysicsWorld`, `HeightfieldCollider`, or `TrimeshBVH`. */
export declare function raycast(
  target: SpatialWorld | PhysicsWorld | HeightfieldCollider | TrimeshBVH,
  origin: NumericArray,
  dir: NumericArray,
  maxDist?: number,
  opts?: SpatialQueryOptions,
): RaycastHit;

/** Sweep a sphere against a `SpatialWorld`, `PhysicsWorld`, or `TrimeshBVH`. */
export declare function sphereCast(
  target: SpatialWorld | PhysicsWorld | TrimeshBVH,
  origin: NumericArray,
  dir: NumericArray,
  radius: number,
  maxDist?: number,
  opts?: SpatialQueryOptions,
): RaycastHit;

/** Create a deterministic fixed-timestep simulation loop. */
export declare function createFixedLoop(opts?: FixedLoopOptions | number): FixedTimestepLoop;

/** Create a deterministic, snapshot-capable PRNG (Mulberry32). */
export declare function createSeededRng(seed?: number): SeededRng;

/** Alias for `createSeededRng`. */
export declare const createDeterministicRNG: typeof createSeededRng;

/** Create a per-tick input replay recorder with JSON-serializable export/import. */
export declare function createReplayRecorder<T = unknown>(opts?: { meta?: Record<string, unknown> }): ReplayRecorder<T>;

/** Create a headless-safe keyboard/pointer input manager with action bindings and snapshot/restore. */
export declare function createInputManager(target?: EventTarget | null, opts?: InputManagerOptions): InputManager;

/** Create a zero-dependency spatial world (raycast, sphereCast, BVH, 2D-DDA heightfields, kinematics, exact triggers, swept-capsule support). */
export declare function createSpatialWorld(opts?: SpatialWorldOptions): SpatialWorld;

/** Create a swept-capsule character controller bound to a `SpatialWorld` or Rapier `PhysicsWorld`. */
export declare function createCharacterController(
  world: SpatialWorld | PhysicsWorld,
  opts?: CharacterControllerOptions,
): CharacterController;

/** Wrap an initialized `@dimforge/rapier3d-compat` module behind Gelatin's ergonomic `PhysicsWorld` API. */
export declare function createRapierPhysicsWorld(RAPIER: unknown, opts?: RapierPhysicsWorldOptions): PhysicsWorld;

/** Alias for `createRapierPhysicsWorld`. */
export declare const createRapierAdapter: typeof createRapierPhysicsWorld;

/**
 * Create a Rapier-backed rigid-body `PhysicsWorld`.
 * Throws an actionable error if an initialized `@dimforge/rapier3d-compat` module is not provided.
 */
export declare function createPhysicsWorld(opts?: CreatePhysicsWorldOptions): PhysicsWorld;
export declare function createPhysicsWorld(RAPIER: unknown, opts?: RapierPhysicsWorldOptions): PhysicsWorld;

/** Create a Rapier physics world bound to a Gelatin scene and optional viewer, adding `world.sync(alpha?)`. */
export declare function attachRapierPhysics(
  RAPIER: unknown,
  scene: SyncSceneTarget | ({ scene?: SyncSceneTarget; viewer?: PhysicsSyncViewerLike | null } & RapierPhysicsWorldOptions),
  viewerOrOpts?: PhysicsSyncViewerLike | RapierPhysicsWorldOptions | null,
  opts?: RapierPhysicsWorldOptions,
): AttachedRapierPhysicsWorld;
