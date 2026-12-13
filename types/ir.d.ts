/**
 * @module @gelatin/engine/ir
 * 4-Layer Non-Destructive IR (`gelatin.ir.v1`):
 * Layer 1 `base` (semver-pinned generators) + Layer 2 `layout` (constraints) +
 * Layer 3 `patches` (reversible, baseRevision-checked) + Layer 4 `pins` & `tombstones`.
 */

import type { Bounds, GearMeta, RenderLayer, SourceTag, Vec2, Vec3, Vec3Input } from './core.js';
import type {
  Constraint,
  ConstraintConflict,
  ConstraintNodeInput,
  ConstraintPin,
  PinLockMode,
  ResolvedConstraintNode,
  SocketDef,
  SolveConstraintsEnv,
  SolveConstraintsResult,
} from './constraints.js';

export declare const IR_SCHEMA: 'gelatin.ir.v1';

export interface IRBaseEntry {
  id: string;
  name?: string;
  generator: string;
  /** SemVer string pinning generator behavior (e.g. `'1.0.0'`). */
  version: string;
  params: Record<string, unknown>;
  pos?: Vec3Input;
  rot?: Vec3Input;
  scale?: Vec3Input;
  size?: Vec3Input;
  bounds?: Bounds;
  gear?: Partial<GearMeta>;
  material?: Record<string, unknown> | string;
  layer?: RenderLayer;
  sockets?: Record<string, SocketDef>;
  collidable?: boolean;
  allowOverlap?: boolean;
  ignorePinClearance?: boolean;
  isGround?: boolean;
  floatingAllowed?: boolean;
  sourceTag?: SourceTag | string;
}

export interface IRPin {
  id: string;
  target: string;
  space: 'world' | 'socket';
  worldPos?: Vec3Input;
  socket?: string;
  offset?: Vec3Input;
  lock: PinLockMode;
  clearanceRadius: number;
}

export interface IRTombstone {
  id: string;
  deletedAtRevision: number;
  reason: string;
  snapshot: IRBaseEntry;
}

export interface IRLayout {
  constraints: Constraint[];
}

export type IRPatchOpKind =
  | 'set_param'
  | 'update_base'
  | 'set_material'
  | 'add_base'
  | 'delete_base'
  | 'tombstone'
  | 'restore_tombstone'
  | 'add_constraint'
  | 'update_constraint'
  | 'remove_constraint'
  | 'set_pin'
  | 'rebind_pin'
  | 'remove_pin';

export type IRPatchOp =
  | { op: 'set_param' | 'update_base'; target?: string; id?: string; params?: Record<string, unknown>; key?: string; value?: unknown; pos?: Vec3Input; rot?: Vec3Input; scale?: Vec3Input; size?: Vec3Input; version?: string; material?: Record<string, unknown> | string }
  | { op: 'set_material'; target?: string; id?: string; material: Record<string, unknown> | string; replace?: boolean }
  | { op: 'add_base'; target?: string; node?: Partial<IRBaseEntry>; entry?: Partial<IRBaseEntry> }
  | { op: 'delete_base' | 'tombstone'; target?: string; id?: string; reason?: string }
  | { op: 'restore_tombstone'; target?: string; id?: string }
  | { op: 'add_constraint'; constraint: Constraint }
  | { op: 'update_constraint'; index?: number; constraintId?: string; subject?: string; kind?: string; changes?: Partial<Constraint>; constraint?: Partial<Constraint> }
  | { op: 'remove_constraint'; index?: number; constraintId?: string; subject?: string; kind?: string }
  | { op: 'set_pin' | 'rebind_pin'; pinId?: string; id?: string; target?: string; pin?: Partial<IRPin>; space?: 'world' | 'socket'; socket?: string; worldPos?: Vec3Input; offset?: Vec3Input; lock?: PinLockMode; clearanceRadius?: number }
  | { op: 'remove_pin'; pinId?: string; id?: string; target?: string }
  | {
      op: IRPatchOpKind | (string & {});
      target?: string;
      id?: string;
      params?: Record<string, unknown>;
      key?: string;
      value?: unknown;
      pos?: Vec3Input;
      rot?: Vec3Input;
      scale?: Vec3Input;
      size?: Vec3Input;
      version?: string;
      material?: Record<string, unknown> | string;
      replace?: boolean;
      node?: Partial<IRBaseEntry>;
      entry?: Partial<IRBaseEntry>;
      reason?: string;
      constraint?: Partial<Constraint>;
      index?: number;
      constraintId?: string;
      subject?: string;
      kind?: string;
      changes?: Partial<Constraint>;
      pinId?: string;
      pin?: Partial<IRPin>;
      space?: 'world' | 'socket' | (string & {});
      socket?: string;
      worldPos?: Vec3Input;
      offset?: Vec3Input;
      lock?: PinLockMode;
      clearanceRadius?: number;
    };

export interface IRPatchRecord {
  id: string;
  baseRevision: number;
  appliedRevision: number;
  description: string | null;
  ops: IRPatchOp[];
}

/** Single-op or multi-op patch input accepted by `planPatch()` and `applyPatch()`. */
export type IRPatch =
  | { id?: string; baseRevision?: number; description?: string; ops: IRPatchOp[] }
  | (IRPatchOp & { id?: string; baseRevision?: number; description?: string });

export interface IRInversePatch {
  kind: 'inverse';
  patchId: string;
  fromRevision: number;
  toRevision: number;
  expectedBeforeHash: string;
  restoredHash: string;
  popPatchCount: number;
  ops: Array<Record<string, unknown>>;
}

export interface IRDocument {
  schema: 'gelatin.ir.v1';
  revision: number;
  base: Record<string, IRBaseEntry>;
  layout: IRLayout;
  patches: IRPatchRecord[];
  pins: Record<string, IRPin>;
  tombstones: Record<string, IRTombstone>;
  meta: Record<string, unknown>;
}

export interface CreateIROptions {
  base?: Record<string, Omit<Partial<IRBaseEntry>, 'id'> & { id?: string }> | readonly (Partial<IRBaseEntry> & { id: string })[];
  layout?: IRLayout | readonly Constraint[];
  patches?: readonly IRPatchRecord[];
  pins?: Record<string, Partial<IRPin>> | readonly (Partial<IRPin> & { id: string })[];
  tombstones?: Record<string, IRTombstone> | readonly IRTombstone[];
  revision?: number;
  meta?: Record<string, unknown>;
}

export interface AnchorFrame {
  id: string;
  center: Vec3;
  right: Vec3;
  forward: Vec3;
  up: Vec3;
  width: number;
  length: number;
  height?: number;
}

export interface SavedEntityAnchor {
  id?: string;
  anchorId: string;
  localUV: Vec2;
  heightOffset: number;
  worldPos: Vec3;
}

export interface RestoredEntityAnchor {
  ok: boolean;
  anchorId: string;
  pos: Vec3;
  localUV: Vec2;
  heightOffset: number;
  delta: Vec3;
  reprojected: boolean;
  reason?: string;
}

export interface EvaluateIRResult extends SolveConstraintsResult {
  anchors: Record<string, AnchorFrame>;
}

export interface IRBuildContext {
  evaluate?: (ir: IRDocument) => EvaluateIRResult;
  buildNode?: (entry: IRBaseEntry, ir: IRDocument) => ConstraintNodeInput | null;
  env?: SolveConstraintsEnv;
  saves?: readonly SavedEntityAnchor[];
  force?: boolean;
}

export interface IRPatchRemediation {
  strategy: 'asymmetric_expand' | 'rebind_pin';
  conflictCode: string;
  pinId: string;
  offenderId: string;
  lateralShift?: number;
  deltaShift?: number;
  socket?: string;
  description: string;
  suggestedPatch: {
    baseRevision: number;
    description: string;
    ops: IRPatchOp[];
  };
}

export interface IRPlanConflict extends ConstraintConflict {
  remediations: IRPatchRemediation[];
}

export interface PlanPatchResultBase {
  baseRevision: number;
  nextRevision: number;
  beforeHash: string;
  afterHash: string;
  geometryRebuilt: string[];
  geometryUnchanged: string[];
  materialsUpdated: string[];
  collisionRebuilt: string[];
  savesAffected: string[];
  conflicts: IRPlanConflict[];
  remediations: IRPatchRemediation[];
}

export type PlanPatchResult =
  | (PlanPatchResultBase & {
      ok: true;
      inversePatch: IRInversePatch;
      resolvedScene: EvaluateIRResult;
      candidateIR: IRDocument;
    })
  | (PlanPatchResultBase & {
      ok: false;
      inversePatch: IRInversePatch | null;
      resolvedScene: EvaluateIRResult | null;
      candidateIR: IRDocument | null;
    });

export type ApplyPatchResult =
  | {
      ok: true;
      ir: IRDocument;
      inversePatch: IRInversePatch;
      conflicts: IRPlanConflict[];
      remediations: IRPatchRemediation[];
      plan: PlanPatchResult;
    }
  | {
      ok: false;
      ir: IRDocument;
      inversePatch: null;
      conflicts: IRPlanConflict[];
      remediations: IRPatchRemediation[];
      plan: PlanPatchResult;
    };

export interface UndoPatchResult {
  ok: boolean;
  ir: IRDocument;
  beforeHash: string;
  afterHash: string;
  exactMatch: boolean;
  error?: string;
}

/** Create a canonical 4-layer `gelatin.ir.v1` document. */
export declare function createIR(opts?: CreateIROptions): IRDocument;
/** Compute deterministic canonical content hash (`g4h:...`) of an IR document. */
export declare function hashIR(ir: IRDocument): string;
/** Evaluate an IR document through the spatial/kinematic constraint solver and extract save anchors. */
export declare function evaluateIR(ir: IRDocument, buildContext?: IRBuildContext): EvaluateIRResult;
/** Dry-run a patch without mutating `ir`, returning blast radius, pin conflicts, and remediations. */
export declare function planPatch(ir: IRDocument, patch: IRPatch, buildContext?: IRBuildContext): PlanPatchResult;
/** Atomically apply a patch to a deep copy of `ir`, rejecting on error conflicts or revision mismatch. */
export declare function applyPatch(ir: IRDocument, patch: IRPatch, buildContext?: IRBuildContext): ApplyPatchResult;
/** Losslessly undo a previously applied patch using its `inversePatch`. */
export declare function undoPatch(ir: IRDocument, inversePatch: IRInversePatch | null, buildContext?: IRBuildContext): UndoPatchResult;
/** Extract canonical top-surface anchor frames from solved constraint nodes. */
export declare function extractAnchors(resolvedNodes: Record<string, ResolvedConstraintNode>): Record<string, AnchorFrame>;
/** Save an entity's world position relative to the best matching semantic anchor surface. */
export declare function saveEntityAnchor(
  entityWorldPos: Vec3Input,
  anchors: Record<string, AnchorFrame> | Record<string, ResolvedConstraintNode> | readonly AnchorFrame[],
): SavedEntityAnchor;
/** Reproject a saved anchor-relative record smoothly onto updated anchors after parametric edits. */
export declare function restoreEntityAnchor(
  saveRecord: SavedEntityAnchor,
  updatedAnchors: Record<string, AnchorFrame> | Record<string, ResolvedConstraintNode> | readonly AnchorFrame[],
  opts?: { clampToDeck?: boolean; edgeMarginUV?: number },
): RestoredEntityAnchor;
