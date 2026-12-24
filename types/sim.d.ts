/**
 * @module @gelatin/engine/sim
 * Zero-dependency spatial queries (16-bin SAH BVH trimesh with watertight Woop–Benthin–Wald rays and `closestPoint`,
 * DynamicAABBTree broadphase, 2D-DDA heightfields, GJK-Ray continuous sweeps, overlaps, exact triggers),
 * fixed-timestep loop, keyboard/pointer-lock/gamepad input manager, swept-capsule character controller,
 * deterministic 3D `verifyWalkability()` playtester, and optional `@dimforge/rapier3d-compat` physics adapter.
 */

import type { GelatinScene, MeshData, NumericArray, Quat, QuatInput, Vec3, Vec3Input } from './core.js';


export type BodyTypeName = 'static' | 'dynamic' | 'kinematic';
export type SpatialBodyTypeName = 'static' | 'kinematic';
export type ShapeTypeName = 'sphere' | 'box' | 'capsule' | 'heightfield' | 'trimesh' | 'cylinder';

export type BodyRef = string | number | { readonly id: string | number };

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
  /** Left out, the grid is square. */
  cols?: number;
  rows?: number;
  /** Metres along x; left out, one metre a cell. `sizeZ` is the same as `sizeX` when left out. */
  sizeX?: number;
  sizeZ?: number;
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
  | { type: 'box'; halfExtents?: Vec3Input | number }
  | { type: 'capsule'; radius?: number; halfHeight?: number }
  | { type: 'cylinder'; radius?: number; halfHeight?: number }
  | ({ type: 'heightfield' } & HeightfieldShapeSpec)
  | { type: 'trimesh'; mesh?: MeshData | TrimeshBVH; positions?: NumericArray; indices?: NumericArray };

export interface SpatialBodyDesc {
  id?: string | number;
  /** Scene object this body moves in `syncToScene()`. Defaults to `id`. */
  objectId?: string | number;
  type?: SpatialBodyTypeName;
  shape?: ShapeTypeName | ShapeSpecObject;
  /** Sphere, capsule, or cylinder radius in metres. */
  radius?: number;
  /** Box half-extents `[hx, hy, hz]` (or uniform scalar) in metres. */
  halfExtents?: Vec3Input | number;
  /** Half the height of a cylinder, or half the straight part of a capsule: total height / 2 - radius. */
  halfHeight?: number;
  /** Heightfield data, `HeightfieldCollider`, or analytic sampler when `shape === 'heightfield'`. */
  heightfield?: HeightfieldShapeSpec | HeightfieldCollider;
  heights?: NumericArray;
  cols?: number;
  rows?: number;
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
  /** Wins over `rot`. */
  quat?: QuatInput;
  /** Euler angles in radians, as on a scene object, or a quaternion. */
  rot?: Vec3Input | QuatInput;
  linVel?: Vec3Input;
  angVel?: Vec3Input;
  /** Bits naming the layers this body is in (default 1). 32 in `createSpatialWorld()`; Rapier has 16, and a higher bit throws. */
  layer?: number;
  /** 32-bit `layerMask` alias matching render scene `layerMask` (default `1`). */
  layerMask?: number;
  /** Bits of the layers this body collides with (default all). Only Rapier bodies collide with each other. */
  mask?: number;
}

export interface BodyDesc extends Omit<SpatialBodyDesc, 'type'> {
  type?: BodyTypeName;
  /** In kilograms. Left out, Rapier works it out from the shape. 0 makes the body static. */
  mass?: number;
  restitution?: number;
  friction?: number;
  linearDamping?: number;
  angularDamping?: number;
  canSleep?: boolean;
  /** Enable Continuous Collision Detection (CCD) on dynamic Rapier bodies to prevent fast-body tunneling. */
  ccd?: boolean;
  /** Create collider as a non-solid sensor/trigger volume. */
  sensor?: boolean;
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
  sensor: boolean;
  layer: number;
  mask: number;
}

/** A zone that reports bodies going in and out. It is not solid and queries do not see it. */
export interface TriggerDesc {
  id?: string | number;
  shape?: 'box' | 'sphere';
  pos?: Vec3Input;
  /** Wins over `rot`. */
  quat?: QuatInput;
  /** Euler angles in radians, as on a scene object, or a quaternion. */
  rot?: Vec3Input | QuatInput;
  halfExtents?: Vec3Input | number;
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
  /** 32-bit `layerMask` filter matching `(body.layerMask & layerMask) !== 0`. */
  layerMask?: number;
  ignore?: BodyRef | Iterable<BodyRef> | null;
}

export interface RaycastHit {
  hit: boolean;
  bodyId: string | null;
  distance: number;
  point: Vec3 | null;
  normal: Vec3 | null;
}

export interface RaycastBatchResult {
  count: number;
  hitCount: number;
  hit: Uint8Array;
  distances: Float32Array;
  points: Float64Array | Float32Array;
  normals: Float32Array;
  bodyIds: Array<string | null>;
}

export interface PhysicsOriginRebaseResult {
  rebased: boolean;
  shifted: boolean;
  shiftDelta32: Float32Array;
  origin64: Float64Array;
  rebaseCount: number;
}

export interface ClosestPointResult {
  point: Vec3;
  normal: Vec3;
  /** Exact Baerentzen-Aanaes angle-weighted vertex/edge/face pseudo-normal for unambiguous signed distance sign. */
  pseudoNormal: Vec3;
  distance: number;
  triIndex: number;
  barycentric: Vec3;
}

/** Reusable zero-allocation scratch target for `closestPoint(bvh, point, out)`. */
export interface ClosestPointScratch {
  point?: Float32Array | Vec3;
  normal?: Float32Array | Vec3;
  pseudoNormal?: Float32Array | Vec3;
  dist?: number;
  distance?: number;
  triIndex?: number;
  u?: number;
  v?: number;
  barycentric?: Float32Array | Vec3;
}

export interface WalkabilityCapsuleOptions {
  radius?: number;
  height?: number;
  stepHeight?: number;
  maxSlopeDeg?: number;
}

export interface WalkabilityOptions {
  from?: Vec3Input;
  to?: Vec3Input;
  waypoints?: readonly Vec3Input[];
  capsule?: WalkabilityCapsuleOptions;
  maxSeconds?: number;
  speed?: number;
  fixedDt?: number;
  goalTolerance?: number;
  ignore?: BodyRef | Iterable<BodyRef> | null;
}

export interface WalkabilityResult {
  ok: boolean;
  reached: boolean;
  elapsedSeconds: number;
  stuckAt: Vec3 | null;
  /** What stops the walker. Empty when only the time ran out, on an open way. */
  blockingObjectIds: string[];
  maxPenetration: number;
  pathSamples: Vec3[];
  remediations: string[];
  distanceRemaining: number;
  waypointsReached: number;
  totalWaypoints: number;
  steppedUpCount: number;
}

export interface SpatialBodySnapshot extends Omit<SpatialBodyState, 'shape'> {
  shape: Record<string, unknown>;
  prevPos: Vec3;
  prevQuat: Quat;
  placed: boolean;
}

/** Gelatin's side of a Rapier body. Where it is and how it moves is in `RapierSnapshot.raw`. */
export interface RapierBodySnapshot {
  id: string;
  objectId: string;
  type: BodyTypeName;
  shape: ShapeTypeName;
  layer: number;
  mask: number;
  prevPos: Vec3;
  prevQuat: Quat;
  /** Rapier's own number for the body. */
  handle: number;
  [internal: string]: unknown;
}

export interface TriggerSnapshot {
  id: string;
  shape: 'box' | 'sphere';
  pos: Vec3;
  quat: Quat;
  halfExtents: Vec3 | null;
  radius: number;
  mask: number;
  includeStatic: boolean;
  inside: string[];
}

export interface CharacterControllerSnapshot {
  schema: 'gelatin.sim.v1';
  kind: 'character';
  id: string;
  position: Vec3;
  velocity: Vec3;
  grounded: boolean;
  onSlope: boolean;
  groundNormal: Vec3;
  coyoteTimer: number;
  extVel: [number, number];
  groundBodyId: string | null;
  /** Where the body underfoot was after the last move. */
  groundAt: { pos: Vec3; quat: Quat } | null;
  height?: number;
  crouching?: boolean;
  mask?: number;
}

export interface SpatialSnapshot {
  schema: 'gelatin.sim.v1';
  kind: 'spatial';
  tick: number;
  accumulator: number;
  /** How many ids were handed out, so new ones never repeat. */
  made: Record<string, number>;
  bodies: SpatialBodySnapshot[];
  triggers: TriggerSnapshot[];
  controllers: CharacterControllerSnapshot[];
}

export interface RapierSnapshot {
  schema: 'gelatin.sim.v1';
  kind: 'rapier';
  tick: number;
  accumulator: number;
  /** How many ids were handed out, so new ones never repeat. */
  made: Record<string, number>;
  gravity: Vec3;
  bodies: RapierBodySnapshot[];
  triggers: TriggerSnapshot[];
  controllers: CharacterControllerSnapshot[];
  /** Rapier's saved world, byte by byte. */
  raw: number[];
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
  /** Enable 1,024 m quantized `PhysicsSector64` rebasing for large (`10,000+ km`) worlds. */
  floatingOrigin?: boolean;
  physicsSector?: unknown;
  sectorSize?: number;
}

/** The part of a viewer that `syncToScene()` uses. */
export interface TransformSink {
  updateTransforms(edits: ReadonlyArray<{ id: string; pos: Vec3; quat: Quat }>): unknown;
}

/** Zero-dependency spatial query, BVH, heightfield, kinematic, trigger, and swept-capsule world (no rigid-body solver). */
export interface SpatialWorld {
  readonly backend: 'spatial';
  readonly tick: number;
  readonly bodyCount: number;
  readonly fixedDt: number;
  readonly soa: SpatialWorldSoA;
  readonly physicsSector: unknown;
  readonly origin64: Float64Array;
  rebaseOrigin(focus64: NumericArray): PhysicsOriginRebaseResult;
  updateOrigin(focus64: NumericArray): PhysicsOriginRebaseResult;
  /** Returns the body's id. Throws on unknown keys and on values that are not finite numbers. */
  addBody(desc?: SpatialBodyDesc): string;
  removeBody(id: BodyRef): boolean;
  hasBody(id: BodyRef): boolean;
  getBodyTransform(id: BodyRef, alpha?: number, out?: BodyTransform | null): BodyTransform | null;
  getBodyState(id: BodyRef): SpatialBodyState | null;
  /** Moves a body, gliding there between frames unless `teleport` is set. Three rotation numbers are Euler angles, four a quaternion. */
  setBodyPosition(id: BodyRef, p: NumericArray, rotation?: NumericArray | null, opts?: { teleport?: boolean } | null): void;
  setLinearVelocity(id: BodyRef, v: NumericArray): void;
  setAngularVelocity(id: BodyRef, v: NumericArray): void;
  setBodyVelocity(id: BodyRef, linVel?: NumericArray | null, angVel?: NumericArray | null): void;
  addTrigger(desc?: TriggerDesc): string;
  removeTrigger(id: BodyRef): boolean;
  setTriggerPosition(id: BodyRef, p: NumericArray, rotation?: NumericArray | null): void;
  onTrigger(cb: (event: TriggerEvent) => void): () => void;
  step(dt?: number): StepResult;
  raycast(origin: NumericArray, dir: NumericArray, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  raycastBatch(origins: NumericArray | readonly NumericArray[], dirs: NumericArray | readonly NumericArray[], maxDist?: number | NumericArray, maskOrOpts?: number | SpatialQueryOptions): RaycastBatchResult;
  sphereCast(origin: NumericArray, dir: NumericArray, radius: number, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  overlapBox(center: NumericArray, halfExtents: NumericArray, opts?: SpatialQueryOptions): string[];
  overlapSphere(center: NumericArray, radius: number, opts?: SpatialQueryOptions): string[];
  /**
   * Puts every scene object where the body with its id is, and moves it on screen when the viewer is given.
   * `alpha` from 0 to 1 is how far between the last two steps. Returns how many objects were placed.
   */
  syncToScene(scene: Pick<GelatinScene, 'objects'>, alpha?: number, viewer?: TransformSink | null): number;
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
  readonly physicsSector: unknown;
  readonly origin64: Float64Array;
  rebaseOrigin(focus64: NumericArray): PhysicsOriginRebaseResult;
  updateOrigin(focus64: NumericArray): PhysicsOriginRebaseResult;
  setGravity(gravity: NumericArray): void;
  /** Returns the body's id. Throws on unknown keys and on values that are not finite numbers. */
  addBody(desc?: BodyDesc): string;
  removeBody(id: BodyRef): boolean;
  hasBody(id: BodyRef): boolean;
  getBodyTransform(id: BodyRef, alpha?: number, out?: BodyTransform | null): BodyTransform | null;
  getBodyState(id: BodyRef): BodyState | null;
  /**
   * Moves a body. A kinematic body arrives at the end of the next step and pushes what is in its way; any other
   * body, or `teleport: true`, is there at once.
   */
  setBodyPosition(id: BodyRef, p: NumericArray, rotation?: NumericArray | null, opts?: { teleport?: boolean } | null): void;
  setLinearVelocity(id: BodyRef, v: NumericArray): void;
  setAngularVelocity(id: BodyRef, v: NumericArray): void;
  setBodyVelocity(id: BodyRef, linVel?: NumericArray | null, angVel?: NumericArray | null): void;
  /** Changes momentum at once, in newton seconds. At `worldPt` it also turns the body. */
  applyImpulse(id: BodyRef, impulse: NumericArray, worldPt?: NumericArray | null): void;
  /** Pushes, in newtons, for the next `step()` call only: call it every frame to keep pushing. */
  applyForce(id: BodyRef, force: NumericArray, worldPt?: NumericArray | null): void;
  wakeBody(id: BodyRef): void;
  sleepBody(id: BodyRef): void;
  isSleeping(id: BodyRef): boolean;
  addTrigger(desc?: TriggerDesc): string;
  removeTrigger(id: BodyRef): boolean;
  setTriggerPosition(id: BodyRef, p: NumericArray, rotation?: NumericArray | null): void;
  onTrigger(cb: (event: TriggerEvent) => void): () => void;
  step(dt?: number): StepResult;
  raycast(origin: NumericArray, dir: NumericArray, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  raycastBatch(origins: NumericArray | readonly NumericArray[], dirs: NumericArray | readonly NumericArray[], maxDist?: number | NumericArray, maskOrOpts?: number | SpatialQueryOptions): RaycastBatchResult;
  sphereCast(origin: NumericArray, dir: NumericArray, radius: number, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  overlapBox(center: NumericArray, halfExtents: NumericArray, opts?: SpatialQueryOptions): string[];
  overlapSphere(center: NumericArray, radius: number, opts?: SpatialQueryOptions): string[];
  /**
   * Puts every scene object where the body with its id is, and moves it on screen when the viewer is given.
   * `alpha` from 0 to 1 is how far between the last two steps. Returns how many objects were placed.
   */
  syncToScene(scene: Pick<GelatinScene, 'objects'>, alpha?: number, viewer?: TransformSink | null): number;
  snapshot(): RapierSnapshot;
  restore(snap: RapierSnapshot): void;
  dispose(): void;
}

export interface CharacterControllerOptions {
  id?: string | number;
  radius?: number;
  height?: number;
  crouchHeight?: number;
  maxSlopeDeg?: number;
  stepHeight?: number;
  /** Vertical gravity acceleration in m/s² (negative pulls downward, e.g. `-22`; positive floats upward). */
  gravity?: number;
  jumpSpeed?: number;
  coyoteTime?: number;
  skinWidth?: number;
  snapDistance?: number;
  mask?: number;
  ignore?: BodyRef | Iterable<BodyRef> | null;
  /** Optional kinematic proxy body ID updated each `move()` so the character activates world triggers (automatically excluded from self-collision). */
  syncBody?: BodyRef | null;
  pos?: Vec3Input;
}

export interface CharacterMoveOptions {
  jump?: boolean;
  /** Per-step vertical gravity override in m/s² (negative pulls downward, `0` disables gravity). */
  gravity?: number;
  crouch?: boolean;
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

/** First-class swept-capsule character controller with collide-and-slide, stair step-up, crouch clearance, slope limit, moving-platform carry, and coyote jump. */
export interface CharacterController {
  readonly id: string;
  readonly radius: number;
  readonly height: number;
  readonly standingHeight: number;
  readonly crouchHeight: number;
  readonly crouching: boolean;
  readonly mask: number;
  readonly position: Vec3;
  readonly velocity: Vec3;
  readonly grounded: boolean;
  readonly onSlope: boolean;
  readonly groundNormal: Vec3;
  readonly coyoteTimer: number;
  move(wishVel: NumericArray, dt?: number, opts?: CharacterMoveOptions): CharacterMoveResult;
  setHeight(nextHeight: number): boolean;
  setCrouch(crouch: boolean): boolean;
  setMask(mask: number): void;
  setIgnore(ids: BodyRef | Iterable<BodyRef> | null): void;
  addIgnore(id: BodyRef): void;
  removeIgnore(id: BodyRef): void;
  /**
   * Puts the feet here, standing still. `grounded` tells at once whether there is ground right under them, so the next `move()` can
   * jump from a floor but not from the air. A moving platform carries the character from the second `move()` on. Without a
   * `gravity` that pulls down, the character does not stand on anything.
   */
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
  kind: 'loop';
  fixedDt: number;
  tick: number;
  accumulator: number;
  alpha: number;
}

export interface FixedTimestepLoop {
  readonly fixedDt: number;
  readonly maxSubSteps: number;
  readonly tick: number;
  readonly accumulator: number;
  readonly alpha: number;
  step(dt?: number, cb?: ((fixedDt: number, tick: number) => void) | null): FixedLoopStepResult;
  reset(): void;
  snapshot(): FixedLoopSnapshot;
  restore(snap: FixedLoopSnapshot): void;
}

export interface InputPointerState {
  x: number;
  y: number;
  dx: number;
  dy: number;
  buttons: number;
  wheel: number;
}

export interface GamepadSnapshot {
  connected: boolean;
  id: string | null;
  leftStick: [number, number];
  rightStick: [number, number];
  leftTrigger: number;
  rightTrigger: number;
  buttons: boolean[];
}

export interface InputManagerOptions {
  bindings?: Record<string, string | readonly string[]>;
  sensitivity?: number;
  preventDefault?: boolean;
  gamepadDeadzone?: number;
  gamepadIndex?: number;
  getGamepads?: () => ArrayLike<unknown>;
}

export interface InputManagerSnapshot {
  schema: 'gelatin.sim.v1';
  kind: 'input';
  down: string[];
  pressed: string[];
  released: string[];
  pointer: InputPointerState;
}

export interface InputManager {
  readonly disposed: boolean;
  readonly sensitivity: number;
  readonly isPointerLocked: boolean;
  setSensitivity(value: number): void;
  requestPointerLock(element?: EventTarget): Promise<boolean>;
  exitPointerLock(): void;
  pollGamepads(index?: number): GamepadSnapshot;
  getGamepad(index?: number): GamepadSnapshot;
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

export interface PhysicsWorldOptions {
  /** Initialized `@dimforge/rapier3d-compat` module (call `await RAPIER.init()` first). */
  rapier: unknown;
  gravity?: Vec3Input;
  fixedDt?: number;
  maxSubSteps?: number;
  floatingOrigin?: boolean;
  physicsSector?: unknown;
  sectorSize?: number;
}

/** Build a 16-bin SAH BVH over static triangle geometry for fast trimesh raycasts, sweeps, and `closestPoint`. */
export declare function buildTrimeshBVH(positions: NumericArray, indices?: NumericArray | null): TrimeshBVH;

/** In-place zero-allocation bottom-up AABB refit over deformed vertex positions (accepts a `TrimeshBVH` or cached `MeshData`). */
export declare function refitTrimeshBVH(meshOrBvh: TrimeshBVH | Pick<MeshData, 'positions' | 'indices'>, positions?: NumericArray | null): TrimeshBVH;

/**
 * Reentrant near-first BVH traversal visiting leaf ranges `[start, end)` into `bvh.triOrder` whose AABB passes
 * `test(node) >= 0` until `onLeaf(start, end)` returns `false`. Optional `getLimit()` enables immediate pop-pruning.
 */
export declare function walkBVH(
  bvh: TrimeshBVH,
  test: (node: number) => number,
  onLeaf: (start: number, end: number) => boolean | void,
  getLimit?: (() => number) | null,
): void;

/**
 * Best-first closest point on a `TrimeshBVH` or raw `MeshData` triangle surface.
 * Raw `MeshData` hashes all vertex positions to catch in-place edits automatically; for zero-overhead
 * hot loops, pre-build a `TrimeshBVH` with `buildTrimeshBVH()` and call `refitTrimeshBVH()` after edits.
 * Pass optional `out` scratch target for zero-allocation queries.
 */
export declare function closestPoint<T extends ClosestPointScratch>(
  meshOrBvh: TrimeshBVH | Pick<MeshData, 'positions' | 'indices'>,
  point: Vec3Input,
  out: T,
): T | null;
export declare function closestPoint(
  meshOrBvh: TrimeshBVH | Pick<MeshData, 'positions' | 'indices'>,
  point: Vec3Input,
  out?: null,
): ClosestPointResult | null;

/** Deterministic zero-GPU 3D walkability playtester stepping a swept-capsule character over full 3D geometry. */
export declare function verifyWalkability(
  worldOrScene: SpatialWorld | PhysicsWorld | Pick<GelatinScene, 'objects'>,
  opts?: WalkabilityOptions,
): WalkabilityResult;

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

/** Create a headless-safe keyboard/pointer input manager with action bindings and snapshot/restore. */
export declare function createInputManager(target?: EventTarget | null, opts?: InputManagerOptions): InputManager;

/** Create a zero-dependency spatial world (raycast, sphereCast, BVH, 2D-DDA heightfields, kinematics, exact triggers, swept-capsule support). */
export declare function createSpatialWorld(opts?: SpatialWorldOptions): SpatialWorld;

/**
 * Create a swept-capsule character controller bound to a `SpatialWorld` or Rapier `PhysicsWorld`. When `pos` is right on
 * ground and `gravity` pulls down, the character stands on it from the start, and the first `move()` can jump. A moving platform
 * carries it from the second `move()` on.
 */
export declare function createCharacterController(
  world: SpatialWorld | PhysicsWorld,
  opts?: CharacterControllerOptions,
): CharacterController;

/**
 * Create a Rapier-backed rigid-body `PhysicsWorld`.
 * Throws an actionable error if an initialized `@dimforge/rapier3d-compat` module is not provided.
 */
export declare function createPhysicsWorld(opts: PhysicsWorldOptions): PhysicsWorld;

export type XpbdAnalyticCollider =
  | { shape?: 'plane'; normal?: Vec3Input; d?: number; y?: number; height?: number }
  | { shape: 'sphere'; pos?: Vec3Input; center?: Vec3Input; radius: number }
  | { shape: 'box'; pos?: Vec3Input; center?: Vec3Input; halfExtents: Vec3Input | number; quat?: QuatInput; rot?: Vec3Input }
  | { shape: 'capsule'; pos?: Vec3Input; center?: Vec3Input; radius: number; halfHeight: number; quat?: QuatInput; rot?: Vec3Input };

export type XpbdColliderInput =
  | XpbdAnalyticCollider
  | TrimeshBVH
  | MeshData
  | HeightfieldCollider
  | SpatialWorld
  | PhysicsWorld
  | Pick<GelatinScene, 'objects'>;

export interface DrapeClothOptions {
  steps?: number;
  duration?: number;
  dt?: number;
  substeps?: number;
  iterations?: number;
  gravity?: Vec3Input | number;
  wind?: Vec3Input;
  damping?: number;
  stretchCompliance?: number;
  bendCompliance?: number;
  friction?: number;
  thickness?: number;
  density?: number;
  pins?: readonly number[] | Set<number> | ((index: number, x: number, y: number, z: number) => boolean) | null;
  settleSpeed?: number;
  settleThreshold?: number;
  minSteps?: number;
  inPlace?: boolean;
  groundY?: number;
}

export interface DrapeClothResult {
  mesh: MeshData;
  positions: Float32Array;
  normals: Float32Array;
  stepsRun: number;
  constraintCount: number;
  maxDisplacement: number;
  settled: boolean;
  kineticEnergy: number;
}

export type DropToRestTarget =
  | MeshData
  | { mesh: MeshData; pos?: Vec3Input; rot?: Vec3Input; quat?: QuatInput; scale?: Vec3Input | number }
  | { halfExtents?: Vec3Input | number; size?: Vec3Input | number; pos?: Vec3Input; rot?: Vec3Input; quat?: QuatInput; scale?: Vec3Input | number };

export interface DropToRestOptions {
  pos?: Vec3Input;
  rot?: Vec3Input;
  quat?: QuatInput;
  scale?: Vec3Input | number;
  gravity?: Vec3Input | number;
  dt?: number;
  maxSteps?: number;
  maxSeconds?: number;
  iterations?: number;
  friction?: number;
  restitution?: number;
  linearDamping?: number;
  angularDamping?: number;
  settleVel?: number;
  settleAngVel?: number;
  skin?: number;
  allowRotation?: boolean;
  ignore?: BodyRef | Iterable<BodyRef> | null;
  groundY?: number;
}

export interface DropToRestResult {
  pos: Vec3;
  rot: Vec3;
  quat: Quat;
  scale: Vec3;
  matrix: Float32Array;
  transform: { pos: Vec3; rot: Vec3; scale: Vec3 };
  settled: boolean;
  steps: number;
  elapsedSeconds: number;
  restNormal: Vec3;
  minClearance: number | null;
  supportPoints: Vec3[];
}

/** Substepped XPBD cloth drape (Macklin et al., SCA 2019 — stiffness independent of iteration count). */
export declare function drapeCloth(
  mesh: MeshData,
  colliders?: XpbdColliderInput | readonly XpbdColliderInput[],
  opts?: DrapeClothOptions,
): DrapeClothResult;

/** Build-time rigid prop settle dropping a mesh or OBB until it rests naturally on surfaces/slopes. */
export declare function dropToRest(
  meshOrBox: DropToRestTarget,
  worldOrBvh?: XpbdColliderInput | readonly XpbdColliderInput[],
  opts?: DropToRestOptions,
): DropToRestResult;
