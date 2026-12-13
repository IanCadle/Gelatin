// @gelatin/engine/agent — AI Agent Interface: Physical/Spatial/Optical Linter,
// Three.js Static Pre-Analyzer, Offline Local MCP Server, and Compact Output Formatter.

export { lintScene, materializeIRToScene, validateIRDocument } from './linter.mjs';
export { analyzeThreeSource, PORT_CONTRACT_SCHEMA } from './port-three.mjs';
export {
  startMcpServer,
  handleMcpRequest,
  MCP_TOOLS,
  MCP_LIMITS,
  MCP_PROTOCOL_VERSION,
  MCP_SERVER_INFO,
} from './mcp.mjs';

/**
 * Format any Gelatin 4 lint / check / patch / still / port result into a strict
 * <= 20-line compact JSON string (with `status: 'ok' | 'warn' | 'error'`), safe for
 * low-token AI agent verification loops.
 */
export function formatCompactResult(result, opts = {}) {
  const maxLines = Math.max(4, opts.maxLines ?? 20);
  if (!result || typeof result !== 'object') {
    return JSON.stringify({ status: 'error', message: String(result) });
  }

  const status = result.status ?? (result.ok === false ? 'error' : 'ok');

  // Compact lint / check shape
  if (Array.isArray(result.diagnostics)) {
    const summary = result.summary ?? {
      errors: result.diagnostics.filter((d) => d.severity === 'error').length,
      warnings: result.diagnostics.filter((d) => d.severity === 'warn').length,
      hints: result.diagnostics.filter((d) => d.severity === 'hint').length,
      total: result.diagnostics.length,
    };

    // Reserve lines for wrapper + summary + optional truncation note; each diagnostic is rendered on 1 compact line
    const needsTruncate = result.diagnostics.length > Math.max(1, maxLines - 6);
    const budget = needsTruncate ? Math.max(1, maxLines - 7) : result.diagnostics.length;
    const shown = result.diagnostics.slice(0, budget).map((d) => ({
      sev: d.severity,
      code: d.code,
      id: d.semanticId ?? null,
      msg: d.message,
      fix: d.fixHint,
    }));
    const hidden = result.diagnostics.length - shown.length;

    const lines = [
      '{',
      `  "status": ${JSON.stringify(status)},`,
      `  "summary": ${JSON.stringify(summary)},`,
      `  "diagnostics": [`,
    ];
    for (let i = 0; i < shown.length; i++) {
      const comma = i < shown.length - 1 ? ',' : '';
      lines.push(`    ${JSON.stringify(shown[i])}${comma}`);
    }
    if (hidden > 0) {
      lines.push(`  ],`);
      lines.push(`  "truncated": ${hidden}`);
    } else {
      lines.push(`  ]`);
    }
    lines.push('}');
    return lines.join('\n');
  }

  // Generic compact JSON fallback guaranteed <= maxLines
  const pretty = JSON.stringify({ status, ...result }, null, 2);
  const prettyLines = pretty.split('\n');
  if (prettyLines.length <= maxLines) return pretty;

  // Render top-level keys one per line for readability within <= maxLines
  const obj = { status, ...result };
  const keys = Object.keys(obj);
  if (keys.length + 2 <= maxLines) {
    const lines = ['{'];
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const comma = i < keys.length - 1 ? ',' : '';
      lines.push(`  ${JSON.stringify(k)}: ${JSON.stringify(obj[k])}${comma}`);
    }
    lines.push('}');
    return lines.join('\n');
  }

  return JSON.stringify(obj);
}
