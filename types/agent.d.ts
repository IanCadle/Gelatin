/**
 * @module @gelatin/engine/agent
 * The scene checker, the offline MCP server over stdio, and a compact JSON formatter.
 */

import type { SourceTag } from './core.js';
import type { IRDocument, IRBuildContext } from './ir.js';
export { materializeIRToScene } from './ir.js';
import type { RenderSceneInput } from './gpu.js';
import type { CoverageReport } from './viewer.js';

export declare const MCP_PROTOCOL_VERSION: '2024-11-05';

export declare const MCP_SERVER_INFO: Readonly<{
  name: 'gelatin4-mcp';
  version: string;
}>;

export declare const MCP_LIMITS: Readonly<{
  maxPayloadBytes: number;
  maxJsonDepth: number;
  maxParts: number;
  maxRenderDim: number;
  /** Estimated work of one request, in microseconds. Requests above it are refused before they start. */
  maxWork: number;
}>;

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

export interface McpToolDefinition {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
}

export declare const MCP_TOOLS: ReadonlyArray<McpToolDefinition>;

export interface McpRequest {
  jsonrpc?: '2.0';
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

export interface McpResponse {
  jsonrpc: '2.0';
  id: string | number | null;
  result?: Record<string, unknown>;
  error?: {
    code: number;
    message: string;
    data?: unknown;
  };
}

export interface McpRequestOptions {
  /** The only folder images may be written to. Default: the current folder. */
  root?: string;
  /** Default: `MCP_LIMITS.maxPayloadBytes`. */
  maxPayloadBytes?: number;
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

/** Answer one JSON-RPC 2.0 request, given as an object or as JSON text. Returns `null` for notifications. */
export declare function handleMcpRequest(rawReq: McpRequest | string, opts?: McpRequestOptions): Promise<McpResponse | null>;

/** Serve MCP requests from stdin, one at a time. Messages are lines of JSON, or have a Content-Length header. */
export declare function startMcpServer(opts?: McpServerOptions): McpServer;

/** Format any lint, check, patch, or still result into a strict `<= maxLines` compact JSON string. */
export declare function formatCompactResult(result: unknown, opts?: { maxLines?: number }): string;
