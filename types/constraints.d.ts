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
  offset?: Vec3Input;
  alignYaw?: boolean;
}
export interface OnConstraint extends OnConstraintOptions {
  kind: 'on';
  subject: string;
  target: string;
}

export interface AgainstConstraintOptions {
  id?: string;
  side?: BoxSide;
  gap?: number;
  offset?: Vec3Input;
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
  from: AnchorRef;
  to: AnchorRef;
}

export interface GroundConstraintOptions {
  id?: string;
  sink?: number;
  alignToNormal?: boolean;
}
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
  minDistance?: number;
  margin?: number;
  radius?: number;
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
  theta?: number;
  angle?: number;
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
  spanLength3D: number;
  width: number;
  thickness: number;
  lateralShift: number;
  yaw: number;
  forward: Vec3;
  right: Vec3;
  up: Vec3;
  deckTopCenter: Vec3;
  abutmentDeltaY: number;
}

export interface ConstraintNodeInput {
  id: string;
  pos?: Vec3Input;
  rot?: Vec3Input;
  scale?: Vec3Input;
  size?: Vec3Input;
  radius?: number;
  bounds?: Partial<Bounds> & { min: Vec3Input; max: Vec3Input };
  mesh?: Pick<MeshData, 'bounds' | 'gearMeta'>;
  gear?: Partial<GearMeta>;
  params?: Record<string, unknown>;
  sockets?: Record<string, SocketDef>;
  collidable?: boolean;
  allowOverlap?: boolean;
  ignorePinClearance?: boolean;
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
  matrix: Float32Array;
  localBounds: Bounds;
  worldBounds: Bounds;
  obb: OBB;
  worldSockets: Record<string, WorldSocket>;
  gear: GearMeta | null;
  kinematics: GearKinematicsInfo | null;
  spanFrame: SpanFrame | null;
}

export type PinLockMode = boolean | 'position' | 'world' | 'socket' | 'all' | readonly string[];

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
  | 'DEFAULT_SIZE_GUESSED';

export interface ConstraintConflict {
  code: ConstraintConflictCode;
  severity: 'error' | 'warn';
  message: string;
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
  subject?: string;
  target?: string;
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
  blockedReason: 'START_NOT_WALKABLE' | 'GOAL_NOT_WALKABLE' | 'SEARCH_LIMIT_EXCEEDED' | 'NO_WALKABLE_PATH' | null;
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

/** Solve spatial & kinematic constraints, world/socket pins, gear meshing, and OBB overlap checks. */
export declare function solveConstraints(
  nodesInput: readonly ConstraintNodeInput[] | Record<string, Omit<ConstraintNodeInput, 'id'> & { id?: string }>,
  constraints?: readonly Constraint[],
  pins?: readonly ConstraintPin[] | Record<string, ConstraintPin>,
  env?: SolveConstraintsEnv,
): SolveConstraintsResult;

/** Deterministic 2.5D A* capsule-swept reachability & bridge abutment step-error verifier. */
export declare function checkReachability(startXZ: Vec2Input, goalXZ: Vec2Input, opts?: ReachabilityOptions): ReachabilityResult;
