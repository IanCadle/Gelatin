/**
 * @module @gelatin/engine/agent
 * Scene linter, MCP `2025-11-25` stdio server (`capabilities`, `lint`, `plan_patch`, `apply_patch`,
 * `gelatin_render_still` with `backend` + `omittedFeatures`, `gelatin_step_sim`, and `gelatin_check_walkability`),
 * and compact JSON formatter.
 */

import type { SourceTag } from './core.js';
import type { IRDocument, IRBuildContext } from './ir.js';
import type { RenderSceneInput } from './gpu.js';
import type { CoverageReport } from './viewer.js';

export type LintSeverity = 'error' | 'warn' | 'hint';
export type LintStatus = 'ok' | 'warn' | 'error';

export interface LintDiagnostic {
  severity: LintSeverity;
  code: string;
  semanticId: string | null;
  sourceTag: SourceTag | null;
  message: string;
  fixHint: string;
}

export interface LintBudgets {
  maxParts?: number;
  maxTriangles?: number;
  hoistThreshold?: number;
}

export interface LintOptions {
  budgets?: LintBudgets;
  overlapTolerance?: number;
  groundTolerance?: number;
  floatThreshold?: number;
  contactTolerance?: number;
  /** Height of the ground where no ground object and no `sampleHeight` gives one. */
  groundY?: number;
  hoistThreshold?: number;
  checkFraming?: boolean;
  checkOverlaps?: boolean;
  checkGrounding?: boolean;
  renderWidth?: number;
  renderHeight?: number;
  camera?: Record<string, unknown>;
  buildContext?: IRBuildContext;
}

export interface LintSummary {
  errors: number;
  warnings: number;
  hints: number;
  total: number;
  objectCount: number;
  triangleCount: number;
  sceneCoveragePercent: number | null;
}

export interface LintResult {
  status: LintStatus;
  summary: LintSummary;
  diagnostics: LintDiagnostic[];
  coverage: CoverageReport | null;
}

export interface McpWebGpuRenderRequest {
  scene: RenderSceneInput;
  width: number;
  height: number;
  /** `null` when neither the call nor the scene gives a camera (the renderer frames the scene itself). */
  camera: Record<string, unknown> | null;
  /** AOV to draw, e.g. `'beauty'`, `'normal'`, `'depth'`. */
  aov: string;
  /** Environment preset name or environment object passed to the call, if any. */
  environment?: string | Record<string, unknown>;
  /** The IR document when the call was given one, else `null`. */
  ir: Record<string, unknown> | null;
}

/** Give either `png` (encoded bytes) or `rgba` (raw pixels, `width * height * 4`). */
export interface McpWebGpuRenderResult {
  png?: Uint8Array;
  /** Raw RGBA8 pixels; encoded to PNG by the server when `png` is absent. */
  rgba?: Uint8Array | Uint8ClampedArray;
  width?: number;
  height?: number;
  /** Features the renderer did not draw; reported unchanged in the tool result. */
  omittedFeatures?: string[];
  /** Free-form render statistics, reported unchanged in the tool result. */
  stats?: Record<string, unknown>;
  /** Semantic coverage summary, reported unchanged in the tool result. */
  coverage?: Record<string, unknown> | null;
}

export type McpWebGpuRenderer = (
  req: McpWebGpuRenderRequest,
) => Promise<McpWebGpuRenderResult | Uint8Array> | McpWebGpuRenderResult | Uint8Array;

export interface McpRequestOptions {
  /** The only folder images may be written to. Default: the current folder. */
  root?: string;
  /** Default: `MCP_LIMITS.maxPayloadBytes`. */
  maxPayloadBytes?: number;
  /** Optional custom WebGPU still renderer invoked by `gelatin_render_still` when `backend: 'webgpu'`. */
  webgpuRenderer?: McpWebGpuRenderer;
}

export interface McpServerOptions extends McpRequestOptions {
  /** A readable stream. Default: `process.stdin`. */
  input?: unknown;
  /** A writable stream. Default: `process.stdout`. */
  output?: unknown;
}

export interface McpServer {
  stop(): void;
  /** Resolves when every request received so far is answered. */
  flush(): Promise<void>;
}

/** Run automatic physical, spatial, optical, framing, and static-field lint checks on a scene or IR document. */
export declare function lintScene(scene: RenderSceneInput | IRDocument, opts?: LintOptions): LintResult;

/** Serve MCP requests from stdin, one at a time. Messages are lines of JSON, or have a Content-Length header. A JSON-RPC batch gets one array of answers. */
export declare function startMcpServer(opts?: McpServerOptions): McpServer;

/** Format any lint, check, patch, or still result into a strict `<= maxLines` compact JSON string. */
export declare function formatCompactResult(result: unknown, opts?: { maxLines?: number }): string;
