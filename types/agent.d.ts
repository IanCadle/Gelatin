/**
 * @module @gelatin/engine/agent
 * AI Agent Interface: physical/spatial/optical scene linter, Three.js static pre-analyzer
 * (`PortContract v1`), sandboxed offline stdio MCP server, and <= 20-line compact JSON formatter.
 */

import type { SourceTag } from './core.js';
import type { IRDocument, IRBuildContext } from './ir.js';
import type { RenderSceneInput } from './gpu.js';
import type { CoverageReport } from './viewer.js';

export declare const PORT_CONTRACT_SCHEMA: 'gelatin.port-contract.v1';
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

export interface PortApiMatch {
  api: string;
  count: number;
  lines: number[];
  gelatinTarget: string;
}

export interface PortLossyMatch extends PortApiMatch {
  note: string;
}

export interface PortUnsupportedMatch {
  api: string;
  count: number;
  lines: number[];
  workaround: string;
}

export interface PortUnknownMatch {
  api: string;
  count: number;
  lines: number[];
}

export interface PortConversionHint {
  category: string;
  line: number;
  snippet: string;
  replacement: string;
  details: string;
}

export interface PortContractSummary {
  preservedCount: number;
  lossyCount: number;
  unsupportedCount: number;
  unknownCount: number;
  hintCount: number;
  migrationReadiness: 'clean' | 'partial' | 'manual';
  detectedImports: string[];
}

export interface PortContractSavings {
  estimatedThreeBundleKbGz: number;
  estimatedGelatinBundleKbGz: number;
  bundleReductionPercent: number;
  estimatedThreeDrawCalls: number;
  estimatedGelatinDrawCalls: number;
  drawCallReductionPercent: number;
}

export interface PortContractReport {
  schema: 'gelatin.port-contract.v1';
  filename: string;
  framework: 'three' | 'three-tsl' | 'r3f' | 'unknown';
  detectedImports: string[];
  summary: PortContractSummary;
  preserved: PortApiMatch[];
  lossy: PortLossyMatch[];
  unsupported: PortUnsupportedMatch[];
  unknown: PortUnknownMatch[];
  conversionHints: PortConversionHint[];
  savings: PortContractSavings;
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

export interface McpServerOptions {
  input?: unknown;
  output?: unknown;
}

/** Validate a `gelatin.ir.v1` document schema, revision, semver pins, and part limits. */
export declare function validateIRDocument(ir: unknown, opts?: { maxParts?: number }): LintDiagnostic[];

/** Materialize a 4-layer `gelatin.ir.v1` document into a renderable Gelatin 4 scene. */
export declare function materializeIRToScene(ir: IRDocument, opts?: { buildContext?: IRBuildContext }): RenderSceneInput;

/** Run automatic physical, spatial, optical, framing, and static-field lint checks on a scene or IR document. */
export declare function lintScene(scene: RenderSceneInput | IRDocument, opts?: LintOptions): LintResult;

/** Statically analyze a Three.js / React Three Fiber source file and emit a `PortContract v1` report. */
export declare function analyzeThreeSource(sourceText: string, filename?: string): PortContractReport;

/** Dispatch a single JSON-RPC 2.0 MCP request programmatically (sandboxed: 2 MB, depth <= 16, parts <= 512). */
export declare function handleMcpRequest(rawReq: McpRequest | string): Promise<McpResponse>;

/** Start the offline local stdio JSON-RPC 2.0 MCP server. */
export declare function startMcpServer(opts?: McpServerOptions): void;

/** Format any lint, check, patch, still, or port result into a strict `<= maxLines` compact JSON string. */
export declare function formatCompactResult(result: unknown, opts?: { maxLines?: number }): string;
