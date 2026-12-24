/**
 * @module @gelatin/engine/ir
 * The `gelatin.ir.v1` document: `base` objects, `layout` constraints, the log of applied `patches`, `pins` and
 * `tombstones`. Planning, checking and scene building share one pipeline, so a patch that `applyPatch` accepts also
 * passes `lintScene`.
 */

import type { MaterialInput, MeshData, MeshGroup, NumericArray, RenderLayer, SourceTag, TransformInput, Vec2, Vec2Input, Vec3, Vec3Input } from './core.js';
import type { RenderSceneInput, RenderSkinInput } from './gpu.js';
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

export type IRGeneratorName =
  | 'bevelBox' | 'sphere' | 'cylinder' | 'torus' | 'plane' | 'panel'
  | 'lathe' | 'extrude2D' | 'loftSpline' | 'tubeSpline' | 'sweep' | 'convexHull3D'
  | 'involuteGear' | 'sdfMesh' | 'terrainMesh' | 'text3D' | 'raw'
  | (string & {});

export interface IRBaseEntry {
  id: string;
  name?: string;
  generator: IRGeneratorName;
  /** SemVer string pinning generator behavior (e.g. `'1.0.0'`). */
  version: string;
  /** Generator parameters under their real names. Aliases, and transforms written here, are moved when a document is read. */
  params: Record<string, unknown>;
  pos?: Vec3Input;
  rot?: Vec3Input;
  scale?: Vec3Input;
  /** Extent of an object whose generator is not built in. For `bevelBox`, `plane` and `panel` it is read into `params`. */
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
  /** Left out in a document: `socket` when there is a `socket`, otherwise `world`. The place that belongs to the other one is left out, with a warning. */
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

type EntryFields = Partial<Omit<IRBaseEntry, 'id' | 'name' | 'generator' | 'sourceTag'>>;

export type IRPatchOp =
  | ({ op: 'set_param'; target: string } & EntryFields)
  | { op: 'set_material'; target: string; material: Record<string, unknown>; replace?: boolean }
  | { op: 'add_base'; /** Left out: `node.id`. */ target?: string; node: Partial<IRBaseEntry> }
  | { op: 'delete_base'; target: string; reason?: string }
  | { op: 'restore_tombstone'; target: string }
  | { op: 'add_constraint'; constraint: Constraint }
  // `index` or `constraintId` picks a constraint by itself, `subject` the first one about it. Selectors given together have to agree; null counts as left out.
  | { op: 'update_constraint'; index?: number; constraintId?: string; subject?: string; kind?: string; changes: Partial<Constraint> }
  | { op: 'remove_constraint'; index?: number; constraintId?: string; subject?: string; kind?: string }
  // `worldPos` makes it a world pin and `socket` a socket pin; giving both, or a `space` that contradicts them, throws.
  | { op: 'set_pin'; pinId: string; target?: string; space?: 'world' | 'socket'; socket?: string; worldPos?: Vec3Input; offset?: Vec3Input; lock?: PinLockMode; clearanceRadius?: number }
  | { op: 'remove_pin'; pinId: string };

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

export interface IRCamera {
  eye?: Vec3Input;
  target?: Vec3Input;
  up?: Vec3Input;
  fovDeg?: number;
  fovY?: number;
  near?: number;
  far?: number;
  yaw?: number;
  pitch?: number;
  distance?: number;
  /** Optional NDC optical-axis shift `[ox, oy]` (`ox = 2*cx/W - 1`, `oy = 1 - 2*cy/H`). */
  principalOffset?: Vec2Input;
  /** Optional camera roll in radians, right-handed about `normalize(target - eye)`. */
  roll?: number;
}

export interface IRGiVolume {
  id?: string;
  min?: Vec3Input;
  max?: Vec3Input;
  center?: Vec3Input;
  halfExtents?: Vec3Input;
  size?: Vec3Input;
  probeSpacing?: number;
  probeCounts?: Vec3Input;
  priority?: number;
  fadeDistance?: number;
  normalBias?: number;
  viewBias?: number;
  enabled?: boolean;
  portals?: unknown[];
  userData?: unknown;
}

export interface IRDocument {
  schema: 'gelatin.ir.v1';
  revision: number;
  base: Record<string, IRBaseEntry>;
  layout: IRLayout;
  patches: IRPatchRecord[];
  pins: Record<string, IRPin>;
  tombstones: Record<string, IRTombstone>;
  giVolumes?: IRGiVolume[];
  meta: Record<string, unknown>;
}

export interface CreateIROptions {
  base?: Record<string, Omit<Partial<IRBaseEntry>, 'id'> & { id?: string }> | readonly (Partial<IRBaseEntry> & { id: string })[];
  layout?: IRLayout | readonly Constraint[];
  patches?: readonly IRPatchRecord[];
  pins?: Record<string, Partial<IRPin>> | readonly (Partial<IRPin> & { id: string })[];
  tombstones?: Record<string, IRTombstone> | readonly IRTombstone[];
  giVolumes?: readonly IRGiVolume[];
  revision?: number;
  /** `environment` (a preset name or settings) and `camera` are used for pictures and checks. Anything else is yours. */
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
/** Save an entity's world position relative to the best matching semantic anchor surface. */
export declare function saveEntityAnchor(
  entityWorldPos: Vec3Input,
  anchors: Record<string, AnchorFrame> | Record<string, ResolvedConstraintNode> | readonly AnchorFrame[],
): SavedEntityAnchor;
/** One object inside a multi-object / skinned bundle returned by a registered IR generator. */
export interface IRGeneratorBundleObject {
  idSuffix?: string;
  name?: string;
  mesh: MeshData;
  material?: MaterialInput | Record<string, unknown>;
  skeleton?: RenderSkinInput | object;
  skin?: RenderSkinInput | object;
  morphWeights?: NumericArray;
  transform?: TransformInput;
  layer?: RenderLayer;
  renderOrder?: number;
  layerMask?: number;
  groups?: readonly MeshGroup[];
  collidable?: boolean;
  allowOverlap?: boolean;
  isGround?: boolean;
  floatingAllowed?: boolean;
  ignorePinClearance?: boolean;
}

/** Multi-object or skinned scene bundle returned by a custom IR generator. */
export interface IRGeneratorBundle {
  objects: readonly IRGeneratorBundleObject[];
  skeleton?: RenderSkinInput | object;
  skin?: RenderSkinInput | object;
}

/** Specification registered with `registerGenerator(name, spec)`. */
export interface IRGeneratorSpec {
  /** Allowed parameter keys (omit or pass `null` to accept any parameter keys). */
  keys?: readonly string[] | null;
  aliases?: Record<string, string>;
  size?: readonly string[] | null;
  caps?: Record<string, readonly [number, number]>;
  lengths?: Record<string, number>;
  work?: (params: Record<string, unknown>) => number;
  cacheable?: boolean;
  nameAliases?: readonly string[];
  /**
   * Results are shared between entries with the same parameters. When `build` takes `ctx.entry`, these also need the same fields, with the
   * same values in those that it reads; a change of that builds the mesh again. The place of the entry (`pos`, `rot`, `scale`) counts
   * only when `build` reads it. Read what you need during `build`, not later.
   */
  build(params: Record<string, unknown>, ctx?: { entry: IRBaseEntry }): MeshData | IRGeneratorBundle;
}

/** Register a custom IR generator (explicit call only; zero import-time side effects). */
export declare function registerGenerator(name: string, spec: IRGeneratorSpec): string;
/** Remove a previously registered custom IR generator. Returns `true` if removed. */
export declare function unregisterGenerator(name: string): boolean;
/** True when `name` matches either a built-in or registered custom IR generator. */
export declare function hasGenerator(name: string): boolean;

/** Reproject a saved anchor-relative record smoothly onto updated anchors after parametric edits. */
export declare function restoreEntityAnchor(
  saveRecord: SavedEntityAnchor,
  updatedAnchors: Record<string, AnchorFrame> | Record<string, ResolvedConstraintNode> | readonly AnchorFrame[],
  opts?: { clampToDeck?: boolean; edgeMarginUV?: number },
): RestoredEntityAnchor;
