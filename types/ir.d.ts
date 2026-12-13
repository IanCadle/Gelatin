/**
 * @module @gelatin/engine/ir
 * The `gelatin.ir.v1` document: `base` objects, `layout` constraints, the log of applied `patches`, `pins` and
 * `tombstones`. Planning, checking and scene building share one pipeline, so a patch that `applyPatch` accepts also
 * passes `lintScene`.
 */

import type { RenderLayer, SourceTag, Vec2, Vec3, Vec3Input } from './core.js';
import type { RenderSceneInput } from './gpu.js';
import type {
  Constraint,
  ConstraintConflict,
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
  /** Generator parameters under their real names. Aliases, and transforms written here, are moved when a document is read. */
  params: Record<string, unknown>;
  pos?: Vec3Input;
  rot?: Vec3Input;
  scale?: Vec3Input;
  /** Extent of an object whose generator is not built in. For `bevelBox` and `plane` it is read into `params`. */
  size?: Vec3Input;
  material?: Record<string, unknown>;
  layer?: RenderLayer;
  sockets?: Record<string, SocketDef>;
  collidable?: boolean;
  allowOverlap?: boolean;
  ignorePinClearance?: boolean;
  /** Other objects stand on this one. Default: true for `terrainMesh` and the water layer. */
  isGround?: boolean;
  floatingAllowed?: boolean;
  sourceTag?: SourceTag | string;
}

export interface IRPin {
  id: string;
  /** The object it holds. A pin without one only keeps its place clear. */
  target?: string;
  space: 'world' | 'socket';
  worldPos?: Vec3Input;
  socket?: string;
  offset?: Vec3Input;
  lock?: PinLockMode;
  clearanceRadius?: number;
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

/** Every patch operation, by name. */
export declare const IR_PATCH_OPS: ReadonlyArray<IRPatchOpKind>;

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

type EntryFields = Partial<Omit<IRBaseEntry, 'id' | 'name' | 'generator' | 'sourceTag'>>;

export type IRPatchOp =
  | ({ op: 'set_param' | 'update_base'; target?: string; id?: string; key?: string; value?: unknown } & EntryFields)
  | { op: 'set_material'; target?: string; id?: string; material: Record<string, unknown>; replace?: boolean }
  | { op: 'add_base'; target?: string; id?: string; node?: Partial<IRBaseEntry>; entry?: Partial<IRBaseEntry> }
  | { op: 'delete_base' | 'tombstone'; target?: string; id?: string; reason?: string }
  | { op: 'restore_tombstone'; target?: string; id?: string }
  | { op: 'add_constraint'; constraint: Constraint }
  | { op: 'update_constraint'; index?: number; constraintId?: string; subject?: string; kind?: string; changes?: Partial<Constraint>; constraint?: Partial<Constraint> }
  | { op: 'remove_constraint'; index?: number; constraintId?: string; subject?: string; kind?: string }
  | { op: 'set_pin' | 'rebind_pin'; pinId?: string; id?: string; target?: string; pin?: Partial<IRPin>; space?: 'world' | 'socket'; socket?: string; worldPos?: Vec3Input; offset?: Vec3Input; lock?: PinLockMode; clearanceRadius?: number }
  | { op: 'remove_pin'; pinId?: string; id?: string; target?: string };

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
  /** What each changed item was before the patch; `null` means it did not exist. */
  restore: {
    base: Record<string, IRBaseEntry | null>;
    pins: Record<string, IRPin | null>;
    tombstones: Record<string, IRTombstone | null>;
    constraints?: Constraint[];
  };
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
  env?: SolveConstraintsEnv;
  /** Saved entities; a plan lists those whose anchor it changes. */
  saves?: readonly SavedEntityAnchor[];
  /** Refuse a document that would take longer than this, in estimated microseconds. Throws with `code: 'WORK_LIMIT_EXCEEDED'`. */
  maxWork?: number;
}

/** A fix that was tried and works. `suggestedPatch` holds the original operations followed by the fix. */
export interface IRPatchRemediation {
  strategy: 'asymmetric_expand' | 'rebind_pin' | 'remove_constraint';
  conflictCode: string;
  pinId?: string;
  offenderId?: string;
  lateralShift?: number;
  deltaShift?: number;
  nextPos?: Vec3;
  socket?: string;
  sockets?: string[];
  constraintIndices?: number[];
  pinIds?: string[];
  description: string;
  suggestedPatch: {
    baseRevision: number;
    description: string;
    ops: IRPatchOp[];
  };
}

export interface IRPlanConflict extends ConstraintConflict {
  /** The conflict was there before the patch, so it does not block it unless `worsened` is set. */
  preExisting?: boolean;
  worsened?: boolean;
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

/** Does this value claim to be an IR document, rather than a scene with `objects`? */
export declare function isIRDocument(doc: unknown): boolean;
/** Create a canonical document. Throws a TypeError that lists every problem (also in `issues`) when it cannot be read. */
export declare function createIR(layers?: CreateIROptions): IRDocument;
/** Content hash (`g4h:...`) of a document, whatever the order or spelling of its keys. */
export declare function hashIR(ir: IRDocument | CreateIROptions): string;
/** Build every object, solve the layout and extract save anchors. `conflicts` also lists objects that cannot be built. */
export declare function evaluateIR(ir: IRDocument | CreateIROptions, buildContext?: IRBuildContext): EvaluateIRResult;
/** Try a patch without changing `ir`. `ok` is false when the patch adds an error or makes one worse. */
export declare function planPatch(ir: IRDocument | CreateIROptions, patch: IRPatch, buildContext?: IRBuildContext): PlanPatchResult;
/** Apply a patch when its plan is ok. `ir` itself is never changed. */
export declare function applyPatch(ir: IRDocument | CreateIROptions, patch: IRPatch, buildContext?: IRBuildContext): ApplyPatchResult;
/** Undo an applied patch; the result has exactly the hash the document had before it. */
export declare function undoPatch(ir: IRDocument, inversePatch: IRInversePatch): UndoPatchResult;
/**
 * Turn a document into a drawable scene. Throws when it cannot be read or an object cannot be built; layout problems are
 * listed in `conflicts`. Meshes are shared between scenes with the same parameters: treat them as read-only.
 */
export declare function materializeIRToScene(ir: IRDocument | CreateIROptions, buildContext?: IRBuildContext): RenderSceneInput & { conflicts: ConstraintConflict[] };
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
