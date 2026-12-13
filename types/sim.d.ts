/**
 * @module @gelatin/engine/sim
 * Zero-dependency, data-oriented SoA deterministic fixed-timestep physics world,
 * binned-SAH trimesh BVH, heightfield collision, swept-capsule character controller,
 * triggers, bit-exact state snapshots, and optional `@dimforge/rapier3d-compat` drop-in adapter.
 */

import type { MeshData, NumericArray, Quat, Vec3 } from './core.js';

export declare const SIM_SCHEMA: 'gelatin.sim.v1';

export type BodyTypeName = 'static' | 'dynamic' | 'kinematic';
export type ShapeTypeName = 'sphere' | 'box' | 'capsule' | 'heightfield' | 'trimesh';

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

export interface HeightfieldShapeSpec {
  type?: 'heightfield';
  heights?: NumericArray;
  data?: NumericArray;
  cols?: number;
  rows?: number;
  side?: number;
  sizeX?: number;
  sizeZ?: number;
  size?: number;
  originX?: number;
  originZ?: number;
  heightAt?: (x: number, z: number) => number;
  bounds?: { minX?: number; maxX?: number; minY?: number; maxY?: number; minZ?: number; maxZ?: number };
  normalEps?: number;
}

export type ShapeSpecObject =
  | { type: 'sphere'; radius?: number }
  | { type: 'box'; halfExtents?: Vec3; size?: Vec3 }
  | { type: 'capsule'; radius?: number; halfHeight?: number; height?: number }
  | ({ type: 'heightfield' } & HeightfieldShapeSpec)
  | { type: 'trimesh'; mesh?: MeshData | TrimeshBVH; positions?: NumericArray; indices?: NumericArray };

export interface BodyDesc {
  id?: string;
  objectId?: string;
  type?: BodyTypeName;
  shape?: ShapeTypeName | ShapeSpecObject;
  /** Sphere / capsule radius in metres. */
  radius?: number;
  /** Box half-extents `[hx, hy, hz]` in metres. */
  halfExtents?: Vec3;
  /** Full box size `[sx, sy, sz]` in metres (or heightfield world span). */
  size?: Vec3 | number;
  /** Capsule half-segment length or total height in metres. */
  halfHeight?: number;
  height?: number;
  /** Heightfield data or analytic sampler when `shape === 'heightfield'`. */
  heightfield?: HeightfieldShapeSpec | readonly unknown[];
  heights?: NumericArray;
  cols?: number;
  rows?: number;
  side?: number;
  sizeX?: number;
  sizeZ?: number;
  originX?: number;
  originZ?: number;
  heightAt?: (x: number, z: number) => number;
  bounds?: HeightfieldShapeSpec['bounds'];
  /** Trimesh mesh or pre-built BVH when `shape === 'trimesh'`. */
  mesh?: MeshData | TrimeshBVH;
  positions?: NumericArray;
  indices?: NumericArray;
  pos?: Vec3;
  position?: Vec3;
  quat?: Quat;
  rot?: Vec3 | Quat;
  linVel?: Vec3;
  velocity?: Vec3;
  angVel?: Vec3;
  mass?: number;
  restitution?: number;
  friction?: number;
  linearDamping?: number;
  angularDamping?: number;
  canSleep?: boolean;
  lockRotation?: boolean | readonly [boolean, boolean, boolean];
  layer?: number;
  mask?: number;
}

export interface BodyTransform {
  pos: Vec3;
  quat: Quat;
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
}

export interface TriggerDesc {
  id?: string;
  shape?: 'box' | 'sphere';
  pos?: Vec3;
  position?: Vec3;
  quat?: Quat;
  rot?: Vec3 | Quat;
  halfExtents?: Vec3;
  size?: Vec3;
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

export interface BodySnapshot {
  id: string;
  pos: Vec3;
  prevPos: Vec3;
  quat: Quat;
  prevQuat: Quat;
  linVel: Vec3;
  angVel: Vec3;
  force: Vec3;
  torque: Vec3;
  awake: number;
  sleepTimer: number;
}

export interface TriggerSnapshot {
  id: string;
  pos: Vec3;
  quat: Quat;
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
}

/** Deterministic serializable physics state snapshot for rollback, replay, or save/load. */
export interface SimSnapshot {
  schema: 'gelatin.sim.v1';
  backend?: 'rapier';
  tick: number;
  accumulator: number;
  lastAlpha?: number;
  gravity?: Vec3;
  bodies?: BodySnapshot[];
  triggers?: TriggerSnapshot[];
  controllers?: CharacterControllerSnapshot[];
  raw?: number[] | null;
}

export interface PhysicsWorldSoA {
  readonly active: Uint8Array;
  readonly bodyType: Uint8Array;
  readonly shapeType: Uint8Array;
  readonly awake: Uint8Array;
  readonly pos: Float32Array;
  readonly prevPos: Float32Array;
  readonly quat: Float32Array;
  readonly prevQuat: Float32Array;
  readonly linVel: Float32Array;
  readonly angVel: Float32Array;
  readonly invMass: Float32Array;
  readonly aabbMin: Float32Array;
  readonly aabbMax: Float32Array;
}

export interface PhysicsWorldOptions {
  fixedDt?: number;
  maxSubSteps?: number;
  solverIterations?: number;
  gravity?: Vec3;
  sleepThreshold?: number;
  sleepTime?: number;
  baumgarte?: number;
  slop?: number;
  restitutionThreshold?: number;
  defaultRestitution?: number;
  defaultFriction?: number;
  defaultLinearDamping?: number;
  defaultAngularDamping?: number;
  maxBodies?: number;
  maxContacts?: number;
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

/** Deterministic fixed-timestep SoA physics world with OBB/sphere/capsule/heightfield/trimesh-BVH collision. */
export interface PhysicsWorld {
  readonly tick: number;
  readonly bodyCount: number;
  readonly fixedDt: number;
  readonly gravity?: Float32Array;
  readonly soa?: PhysicsWorldSoA;
  readonly rawWorld?: unknown;
  addBody(desc?: BodyDesc): BodyHandle;
  removeBody(idOrHandle: BodyHandle): boolean;
  hasBody(id: BodyHandle): boolean;
  getBodyTransform(idOrHandle: BodyHandle, alpha?: number, out?: BodyTransform | null): BodyTransform | null;
  getBodyState?(idOrHandle: BodyHandle): BodyState | null;
  setBodyPosition(idOrHandle: BodyHandle, p: NumericArray, qDesc?: NumericArray | null, opts?: { teleport?: boolean } | null): void;
  setLinearVelocity(idOrHandle: BodyHandle, v: NumericArray): void;
  setAngularVelocity(idOrHandle: BodyHandle, v: NumericArray): void;
  applyImpulse(idOrHandle: BodyHandle, impulse: NumericArray, worldPt?: NumericArray | null): void;
  applyForce(idOrHandle: BodyHandle, force: NumericArray, worldPt?: NumericArray | null): void;
  wakeBody(idOrHandle: BodyHandle): void;
  sleepBody(idOrHandle: BodyHandle): void;
  isSleeping(idOrHandle: BodyHandle): boolean;
  addTrigger(desc?: TriggerDesc): string;
  removeTrigger(id: string): boolean;
  setTriggerPosition?(id: string, p: NumericArray, qDesc?: NumericArray | null): void;
  onTrigger(cb: (event: TriggerEvent) => void): () => void;
  /** Advance simulation by `dt` seconds using deterministic fixed substeps. */
  step(dt?: number): StepResult;
  raycast(origin: NumericArray, dir: NumericArray, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  sphereCast(origin: NumericArray, dir: NumericArray, radius: number, maxDist?: number, opts?: SpatialQueryOptions): RaycastHit;
  overlapBox(center: NumericArray, halfExtents: NumericArray, opts?: SpatialQueryOptions): string[];
  syncToScene(scene: PhysicsSyncSceneLike | PhysicsSyncSceneLike['objects'], alpha?: number): number;
  snapshot(): SimSnapshot;
  restore(snap: SimSnapshot): void;
  dispose(): void;
}

export interface CharacterControllerOptions {
  id?: string;
  radius?: number;
  height?: number;
  maxSlopeDeg?: number;
  stepHeight?: number;
  gravity?: number;
  jumpSpeed?: number;
  coyoteTime?: number;
  skinWidth?: number;
  snapDistance?: number;
  mask?: number;
  ignore?: string | readonly string[] | Set<string> | null;
  /** Optional kinematic proxy body ID updated each `move()` so the character activates world triggers. */
  syncBody?: BodyHandle | null;
  position?: Vec3;
  pos?: Vec3;
}

export interface CharacterMoveOptions {
  jump?: boolean;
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

/** First-class swept-capsule character controller with collide-and-slide, stair step-up, slope limit, and coyote jump. */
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

export interface RapierAdapterOptions {
  gravity?: Vec3;
  fixedDt?: number;
  maxSubSteps?: number;
}

/** Build a flat binned-SAH BVH over static triangle geometry for fast trimesh collisions and raycasts. */
export declare function buildTrimeshBVH(positions: NumericArray, indices?: NumericArray | null): TrimeshBVH;

/** Create a zero-dependency deterministic fixed-timestep SoA physics world. */
export declare function createPhysicsWorld(opts?: PhysicsWorldOptions): PhysicsWorld;

/** Create a swept-capsule character controller bound to a `PhysicsWorld`. */
export declare function createCharacterController(
  world: PhysicsWorld,
  opts?: CharacterControllerOptions,
): CharacterController;

/** Wrap an initialized `@dimforge/rapier3d-compat` module behind Gelatin's identical `PhysicsWorld` API. */
export declare function createRapierAdapter(RAPIER: unknown, opts?: RapierAdapterOptions): PhysicsWorld;
