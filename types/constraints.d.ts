/**
 * @module @gelatin/engine/constraints
 * General-purpose spatial + kinematic constraint solver (`on`, `against`, `span`, `ground`,
 * `facing`, `align`, `clearance`, `avoid`, `coaxial`, `tangent`, `gearRatio`, `revolute`)
 * with 15-axis OBB SAT overlap tests, pin clearance vectors, and 2.5D A* reachability.
 */

import type { Bounds, GearMeta, MeshData, NumericArray, Vec2, Vec2Input, Vec3, Vec3Input } from './core.js';

export type ConstraintKind =
  | 'on'
  | 'against'
  | 'span'
  | 'ground'
  | 'facing'
  | 'align'
  | 'clearance'
  | 'avoid'
  | 'coaxial'
  | 'tangent'
  | 'gearRatio'
  | 'revolute';

export type AxisName = 'x' | 'y' | 'z';
export type BoxSide = '+x' | '-x' | '+y' | '-y' | '+z' | '-z';
export type AnchorRef = Vec2Input | Vec3Input | string | { node: string; socket?: string } | { x: number; y?: number; z: number };

export interface OnConstraintOptions {
  id?: string;
  socket?: string;
  uv?: Vec2Input;
  /** Along the world axes, in metres. */
  offset?: Vec3Input;
  /** Turn to the target's heading. */
  alignYaw?: boolean;
  /** Lie flat on the target's top face. Without it the subject keeps its own tilt and rests where it first touches a slope. */
  alignToNormal?: boolean;
}
/**
 * The subject rests where the real shapes meet. Across the target it keeps its own `pos` when it has one. When it has none,
 * its middle (for a gear its axle) goes over the middle of the target. `uv`, `socket` or a sideways `offset` decides instead when given.
 */
export interface OnConstraint extends OnConstraintOptions {
  kind: 'on';
  subject: string;
  target: string;
}

export interface AgainstConstraintOptions {
  id?: string;
  /** Face of the target in the target's own axes: `+z` is its front, wherever that points once it is turned. Default `+x`. */
  side?: BoxSide;
  /** Distance between the real shapes. Negative sinks the subject in. */
  gap?: number;
  /** From the middle of that face, along the target's own axes. Left out: a subject with a `pos` keeps it across the face. */
  offset?: Vec3Input;
  /**
   * Left out: a subject with no turn of its own takes the target's heading and so stands flush, unless another rule
   * turns it. A subject that has a turn keeps it and touches with its nearest corner or edge.
   * `true` insists on the target's heading, `false` never turns the subject.
   */
  alignYaw?: boolean;
}
export interface AgainstConstraint extends AgainstConstraintOptions {
  kind: 'against';
  subject: string;
  target: string;
}

export interface SpanConstraintOptions {
  id?: string;
  width?: number;
  deckThickness?: number;
  lateralShift?: number;
  elevationOffset?: number;
  slopePitch?: boolean;
}
export interface SpanConstraint extends SpanConstraintOptions {
  kind: 'span';
  subject: string;
  /** The top of the deck starts here: a point, a socket, or a node id, which stands for the origin of the node, often inside it. */
  from: AnchorRef;
  to: AnchorRef;
}

export interface GroundConstraintOptions {
  id?: string;
  sink?: number;
  alignToNormal?: boolean;
}
/** The ground is `env.sampleHeight`, else the surface of the `isGround` nodes, else y = 0. */
export interface GroundConstraint extends GroundConstraintOptions {
  kind: 'ground';
  subject: string;
}

export interface FacingConstraintOptions {
  id?: string;
  yawOffset?: number;
  pitch?: boolean;
}
export interface FacingConstraint extends FacingConstraintOptions {
  kind: 'facing';
  subject: string;
  target: AnchorRef;
}

export interface AlignConstraintOptions {
  id?: string;
  axes?: readonly AxisName[];
  mode?: 'center' | 'min' | 'max';
}
export interface AlignConstraint extends AlignConstraintOptions {
  kind: 'align';
  subject: string;
  target: string;
}

export interface ClearanceConstraintOptions {
  id?: string;
  /** Smallest allowed gap in metres. Default 0.5. */
  minDistance?: number;
  /** `check` (default) only reports. `resolve` slides the subject where no other rule holds it. */
  mode?: 'check' | 'resolve';
}
export interface ClearanceConstraint extends ClearanceConstraintOptions {
  kind: 'clearance';
  subject: string;
  target: string;
}
export interface AvoidConstraint extends ClearanceConstraintOptions {
  kind: 'avoid';
  subject: string;
  target: string;
}

export interface CoaxialConstraintOptions {
  id?: string;
  axis?: AxisName;
  axialOffset?: number;
  lockRotation?: boolean;
  phase?: number;
}
export interface CoaxialConstraint extends CoaxialConstraintOptions {
  kind: 'coaxial';
  subject: string;
  target: string;
}

export interface TangentConstraintOptions {
  id?: string;
  /** Where around the target it sits. Without it, other rules may choose. */
  theta?: number;
  axis?: AxisName;
  radiusA?: number;
  radiusB?: number;
  teethA?: number;
  teethB?: number;
  axialOffset?: number;
  backlashGap?: number;
  alignPhase?: boolean;
}
export interface TangentConstraint extends TangentConstraintOptions {
  kind: 'tangent';
  subject: string;
  target: string;
}

export interface GearRatioConstraintOptions {
  id?: string;
  axis?: AxisName;
  teethA?: number;
  teethB?: number;
  ratio?: number;
  phase?: number;
}
export interface GearRatioConstraint extends GearRatioConstraintOptions {
  kind: 'gearRatio';
  subject: string;
  target: string;
}

export interface RevoluteConstraintOptions {
  id?: string;
  pivot?: Vec3Input;
  socket?: string;
  axis?: AxisName;
  angle?: number;
  minAngle?: number;
  maxAngle?: number;
  armOffset?: Vec3Input;
}
export interface RevoluteConstraint extends RevoluteConstraintOptions {
  kind: 'revolute';
  subject: string;
  target?: string | null;
}

export type Constraint =
  | OnConstraint
  | AgainstConstraint
  | SpanConstraint
  | GroundConstraint
  | FacingConstraint
  | AlignConstraint
  | ClearanceConstraint
  | AvoidConstraint
  | CoaxialConstraint
  | TangentConstraint
  | GearRatioConstraint
  | RevoluteConstraint;

/** Ergonomic constructors producing JSON-serializable IR constraints. */
export declare const constrain: {
  on(subject: string, target: string, opts?: OnConstraintOptions): OnConstraint;
  against(subject: string, target: string, opts?: AgainstConstraintOptions): AgainstConstraint;
  span(subject: string, from: AnchorRef, to: AnchorRef, opts?: SpanConstraintOptions): SpanConstraint;
  ground(subject: string, opts?: GroundConstraintOptions): GroundConstraint;
  facing(subject: string, target: AnchorRef, opts?: FacingConstraintOptions): FacingConstraint;
  align(subject: string, target: string, opts?: AlignConstraintOptions): AlignConstraint;
  clearance(subject: string, target: string, opts?: ClearanceConstraintOptions): ClearanceConstraint;
  avoid(subject: string, target: string, opts?: ClearanceConstraintOptions): AvoidConstraint;
  coaxial(subject: string, target: string, opts?: CoaxialConstraintOptions): CoaxialConstraint;
  tangent(subject: string, target: string, opts?: TangentConstraintOptions): TangentConstraint;
  gearRatio(subject: string, target: string, opts?: GearRatioConstraintOptions): GearRatioConstraint;
  revolute(subject: string, target?: string | null, opts?: RevoluteConstraintOptions): RevoluteConstraint;
};

/** Oriented Bounding Box in world space. */
export interface OBB {
  center: Vec3;
  axes: [Vec3, Vec3, Vec3];
  halfExtents: Vec3;
}

export interface ObbOverlapResult {
  overlaps: boolean;
  penetrationDepth: number;
  penetrationVector: Vec3;
  axis: Vec3;
}

export interface ObbPinClearanceResult {
  violated: boolean;
  distance: number;
  penetrationDepth: number;
  penetrationVector: Vec3;
  contactPoint: Vec3;
}

export interface SocketDef {
  pos?: Vec3Input;
  normal?: Vec3Input;
}

export interface WorldSocket {
  id: string;
  nodeId: string;
  name: string;
  pos: Vec3;
  normal: Vec3;
  rot: Vec3;
}

export interface SpanFrame {
  from: Vec3;
  to: Vec3;
  length: number;
  horizLength: number;
  spanLength3D: number;
  width: number;
  thickness: number;
  lateralShift: number;
  yaw: number;
  pitch: number;
  forward: Vec3;
  right: Vec3;
  up: Vec3;
  deckTopCenter: Vec3;
  abutmentDeltaY: number;
}

export interface ConstraintNodeInput {
  id: string;
  /** Left out: rules place the node from the middle of their target. Given: `on` and `against` keep it across the target. */
  pos?: Vec3Input;
  rot?: Vec3Input;
  scale?: Vec3Input;
  size?: Vec3Input;
  radius?: number;
  bounds?: Partial<Bounds> & { min: Vec3Input; max: Vec3Input };
  /** With `positions` and `indices`, things touch the real shape. Without them, its box. */
  mesh?: Pick<MeshData, 'bounds' | 'gearMeta'> & Partial<Pick<MeshData, 'positions' | 'indices'>>;
  gear?: Partial<GearMeta>;
  params?: Record<string, unknown>;
  sockets?: Record<string, SocketDef>;
  collidable?: boolean;
  allowOverlap?: boolean;
  ignorePinClearance?: boolean;
  /** Part of the ground that `ground` rules stand on. */
  isGround?: boolean;
}

export interface GearKinematicsInfo {
  drivenBy: string;
  kind: 'tangent' | 'gearRatio';
  teethA: number;
  teethB: number;
  phaseOffset: number;
  ratio: number;
  drivenAngle?: number;
  posB?: Vec3;
  rotB?: number;
  pitchDistance?: number;
  meshPoint?: Vec3;
  theta?: number;
  axis?: AxisName;
  radiusA?: number;
  radiusB?: number;
}

export interface ResolvedConstraintNode extends Omit<ConstraintNodeInput, 'gear'> {
  pos: Vec3;
  rot: Vec3;
  scale: Vec3;
  /** Local size the node was solved at, before `scale`. A span changes it: when `spanFrame` is set, draw at this size. */
  size: Vec3;
  matrix: Float32Array;
  localBounds: Bounds;
  worldBounds: Bounds;
  obb: OBB;
  worldSockets: Record<string, WorldSocket>;
  gear: GearMeta | null;
  kinematics: GearKinematicsInfo | null;
  spanFrame: SpanFrame | null;
}

/** `position` (the default) holds the position. `true` or `all` also holds the rotation. `false` only keeps the place clear. */
export type PinLockMode = boolean | 'position' | 'socket' | 'all';

export interface ConstraintPin {
  id?: string;
  target?: string;
  nodeId?: string;
  space?: 'world' | 'socket';
  worldPos?: Vec3Input;
  socket?: string;
  offset?: Vec3Input;
  lock?: PinLockMode;
  clearanceRadius?: number;
}

export type ConstraintConflictCode =
  | 'PIN_CLEARANCE_VIOLATION'
  | 'OBB_OVERLAP'
  | 'GEAR_INTERPENETRATION'
  | 'GEAR_TOOTH_COLLISION'
  | 'GEAR_MODULE_MISMATCH'
  | 'CLEARANCE_VIOLATION'
  | 'AVOID_VIOLATION'
  | 'REVISION_MISMATCH'
  | 'UNKNOWN_REFERENCE'
  | 'UNKNOWN_KIND'
  | 'INVALID_OPTION'
  | 'UNSATISFIED'
  | 'CONSTRAINT_CYCLE'
  | 'DUPLICATE_NODE_ID'
  | 'INVALID_NODE'
  | 'DEFAULT_SIZE_GUESSED';

export interface ConstraintConflict {
  code: ConstraintConflictCode;
  severity: 'error' | 'warn';
  message: string;
  /** Constraint kind, or `pin`. */
  kind?: ConstraintKind | 'pin' | null;
  /** Position of the rule in the constraints list that was passed in. */
  constraintIndex?: number | null;
  /** How far the result is from what the rule wants. `Infinity` when the two shapes can never meet that way. */
  errorMeters?: number;
  errorDegrees?: number;
  nodeId?: string;
  /** OBB_OVERLAP: too many parts were close together, so only the boxes of these two were compared, not their shapes. */
  boxesOnly?: boolean;
  /** Every node in a circle of rules. */
  nodes?: string[];
  /** Option or field that was not accepted. */
  option?: string;
  penetrationDepth?: number;
  penetrationVector?: Vec3;
  pinId?: string;
  pinNodeId?: string;
  offenderId?: string;
  pinSpace?: 'world' | 'socket';
  pinPos?: Vec3;
  distance?: number;
  requiredClearance?: number;
  contactPoint?: Vec3;
  nodeA?: string;
  nodeB?: string;
  gearA?: string;
  gearB?: string;
  moduleA?: number;
  moduleB?: number;
  subject?: string | null;
  target?: AnchorRef | null;
  actualDistance?: number;
  expectedDistance?: number;
  phaseError?: number;
  expectedRevision?: number;
  receivedRevision?: number;
}

export interface SolveConstraintsEnv {
  sampleHeight?: (x: number, z: number) => number;
  sampleNormal?: (x: number, z: number) => Vec3;
  checkOverlaps?: boolean;
  overlapTolerance?: number;
}

export interface SolveConstraintsResult {
  resolvedNodes: Record<string, ResolvedConstraintNode>;
  nodeList: ResolvedConstraintNode[];
  sockets: Record<string, WorldSocket>;
  conflicts: ConstraintConflict[];
  diagnostics: Array<Record<string, unknown>>;
}

export interface TangentGearPoseInput {
  posA?: Vec3;
  rotA?: number;
  teethA?: number;
  radiusA: number;
  teethB?: number;
  radiusB: number;
  theta?: number;
  axis?: AxisName;
  axialOffset?: number;
  backlashGap?: number;
  alignPhase?: boolean;
}

export interface TangentGearPoseResult {
  posB: Vec3;
  rotB: number;
  pitchDistance: number;
  meshPoint: Vec3;
  phaseOffset: number;
  ratio: number;
  theta: number;
  axis: AxisName;
}

export type WalkableBoxInput =
  | { id?: string; obb: OBB; topY?: number }
  | { id?: string; center: Vec3; axes: [Vec3, Vec3, Vec3]; halfExtents: Vec3; topY?: number }
  | { id?: string; center: Vec3; halfExtents: Vec3; yaw?: number; topY?: number }
  | { id?: string; min: Vec3; max: Vec3; topY?: number };

export interface ReachabilityOptions {
  sampleHeight?: (x: number, z: number) => number;
  walkableBoxes?: readonly WalkableBoxInput[];
  obstacles?: readonly WalkableBoxInput[];
  waterLevel?: number;
  waterClearance?: number;
  maxStepHeight?: number;
  maxSlopeDeg?: number;
  gridStep?: number;
  capsuleRadius?: number;
  capsuleHeight?: number;
  bounds?: { min: Vec3; max: Vec3 } | null;
  maxNodes?: number;
}

export interface AbutmentErrorReport {
  id: string;
  end: 'start' | 'end';
  pos: Vec3;
  terrainY: number;
  deckY: number;
  stepError: number;
  ok: boolean;
}

export interface ReachabilityResult {
  reachable: boolean;
  path: Vec3[];
  pathLength: number;
  maxObservedStep: number;
  maxObservedSlopeDeg: number;
  abutmentErrors: AbutmentErrorReport[];
  blockedReason: 'START_NOT_WALKABLE' | 'GOAL_NOT_WALKABLE' | 'SEARCH_LIMIT_EXCEEDED' | 'NO_WALKABLE_PATH' | 'INVALID_COORDINATES' | null;
  exploredNodes: number;
}

export declare function getGearMeta(node: ConstraintNodeInput | null | undefined): GearMeta | null;
export declare function computeGearRatioAngle(angleA: number, teethA: number, teethB: number, phase?: number): number;
export declare function computeTangentGearPose(opts: TangentGearPoseInput): TangentGearPoseResult;
export declare function computeNodeOBB(localBounds: Bounds, matrix: NumericArray): OBB;
export declare function testObbPinClearance(
  obb: OBB,
  pinPos: Vec3Input,
  clearanceRadius: number,
  opts?: { horizontalOnly?: boolean },
): ObbPinClearanceResult;
export declare function testObbOverlap(obbA: OBB, obbB: OBB, tolerance?: number): ObbOverlapResult;

export type ConstraintOptionSpec =
  | { type: 'number'; above?: number; min?: number }
  | { type: 'numbers'; length: number }
  | { type: 'boolean' | 'string' }
  /** `choice` takes one of `values`, `choices` a list of them. */
  | { type: 'choice' | 'choices'; values: readonly (string | boolean)[] };

export interface ConstraintRule {
  /** `node` takes a node id. `anchor` also takes `"id.socket"`, `{ node, socket }` or a position. */
  readonly references: Readonly<Record<string, { type: 'node' | 'anchor'; optional?: boolean }>>;
  readonly options: Readonly<Record<string, ConstraintOptionSpec>>;
  /** The pair is meant to touch, so contact between them is not an overlap. */
  readonly touches: boolean;
}

/** What each rule type refers to and which options it takes. The solver validates against this same table. */
export declare const CONSTRAINT_RULES: Readonly<Record<ConstraintKind, ConstraintRule>>;

/** Node ids to look references up in: a Map keyed by id, or a Set. */
export type NodeIds = ReadonlyMap<string, unknown> | ReadonlySet<string>;

export type ResolvedReference =
  | { ok: true; nodeId: string; socket: string | null; point: null; reason: null }
  /** A position. Its height is null when it was left out, which means on the ground. */
  | { ok: true; nodeId: null; socket: null; point: [number, number | null, number]; reason: null }
  | { ok: false; nodeId: null; socket: null; point: null; reason: string };

/** Read a reference as the solver does: the whole string as an id first, then `id.socket`, so ids may contain dots. */
export declare function resolveReference(ref: unknown, ids: NodeIds): ResolvedReference;

/** Conflicts a constraint has before solving: unknown kind, options, values or ids. Empty when it is fine. */
export declare function validateConstraint(constraint: unknown, ids: NodeIds): ConstraintConflict[];

/** Ids of the nodes a constraint refers to, apart from its subject. */
export declare function constraintTargets(constraint: Constraint, ids: NodeIds): string[];

/**
 * Solve constraints and pins together, then report unmet rules, overlaps and pin clearance violations.
 * The order of nodes, constraints and pins does not change the layout.
 */
export declare function solveConstraints(
  nodesInput: readonly ConstraintNodeInput[] | Record<string, Omit<ConstraintNodeInput, 'id'> & { id?: string }>,
  constraints?: readonly Constraint[],
  pins?: readonly ConstraintPin[] | Record<string, ConstraintPin>,
  env?: SolveConstraintsEnv,
): SolveConstraintsResult;

/** Deterministic 2.5D A* capsule-swept reachability & bridge abutment step-error verifier. */
export declare function checkReachability(startXZ: Vec2Input, goalXZ: Vec2Input, opts?: ReachabilityOptions): ReachabilityResult;
