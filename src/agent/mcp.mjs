// @gelatin/engine/agent/mcp — Offline Local MCP Server (Node stdio JSON-RPC 2.0)
// Strict untrusted-input sandboxing: 2 MB payload cap, JSON depth <= 16, part limit <= 512.
// Exports both `startMcpServer()` (stdio) and `handleMcpRequest(req)` (direct programmatic dispatch).

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { IR_SCHEMA, createIR, planPatch, applyPatch } from '../ir/index.mjs';
import {
  AOV_HOTKEY_MODES,
  ENVIRONMENT_PRESETS,
  renderSoftware,
  analyzeCoverage,
  encodePNG,
} from '../viewer/index.mjs';
import { isWasmLoaded, WASM_ABI_VERSION } from '../wasm/index.mjs';
import { lintScene, materializeIRToScene } from './linter.mjs';
import { analyzeThreeSource } from './port-three.mjs';

export const MCP_PROTOCOL_VERSION = '2024-11-05';
export const MCP_SERVER_INFO = Object.freeze({
  name: 'gelatin4-mcp',
  version: '4.0.0',
});

export const MCP_LIMITS = Object.freeze({
  maxPayloadBytes: 2 * 1024 * 1024, // 2 MB
  maxJsonDepth: 16,
  maxParts: 512,
  maxRenderDim: 1024,
});

const KERNEL_DIR = fileURLToPath(new URL('../../dist/kernels', import.meta.url));

class SandboxError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'SandboxError';
    this.sandboxCode = code;
  }
}

// ============================================================================
// Untrusted Input Sandboxing Guards
// ============================================================================
export function validateUntrustedValue(value, limits = MCP_LIMITS) {
  const maxDepth = limits.maxJsonDepth ?? MCP_LIMITS.maxJsonDepth;

  const walk = (node, depth) => {
    if (depth > maxDepth) {
      throw new SandboxError('JSON_DEPTH_EXCEEDED', `JSON nesting depth exceeds limit (${maxDepth})`);
    }
    if (node === null || typeof node !== 'object') return;
    if (ArrayBuffer.isView(node) || node instanceof ArrayBuffer) return;
    if (Array.isArray(node)) {
      for (let i = 0; i < node.length; i++) walk(node[i], depth + 1);
      return;
    }
    for (const key of Object.keys(node)) {
      if (key === '__proto__' || key === 'constructor' || key === 'prototype') {
        throw new SandboxError('DISALLOWED_KEY', `Disallowed prototype key "${key}" in input payload`);
      }
      walk(node[key], depth + 1);
    }
  };

  walk(value, 0);
}

export function estimatePayloadBytes(value) {
  if (typeof value === 'string') return Buffer.byteLength(value, 'utf8');
  try {
    return Buffer.byteLength(JSON.stringify(value), 'utf8');
  } catch {
    return 0;
  }
}

export function enforcePartLimit(doc, maxParts = MCP_LIMITS.maxParts) {
  if (!doc || typeof doc !== 'object') return;
  let count = 0;
  if (Array.isArray(doc)) {
    count = doc.length;
  } else if (doc.base && typeof doc.base === 'object' && !Array.isArray(doc.base)) {
    count = Object.keys(doc.base).length;
  } else if (Array.isArray(doc.objects)) {
    count = doc.objects.length;
  } else if (Array.isArray(doc.nodes)) {
    count = doc.nodes.length;
  }
  if (count > maxParts) {
    throw new SandboxError(
      'PART_LIMIT_EXCEEDED',
      `Scene/IR part count (${count}) exceeds sandbox limit (${maxParts})`
    );
  }
}

function normalizeIRArg(ir) {
  if (!ir || typeof ir !== 'object' || Array.isArray(ir)) {
    throw new SandboxError('INVALID_IR', 'Expected a Gelatin IR object (gelatin.ir.v1)');
  }
  enforcePartLimit(ir);
  if (ir.schema === IR_SCHEMA && ir.base && ir.layout && ir.pins && ir.tombstones && Array.isArray(ir.patches)) {
    return ir;
  }
  return createIR(ir);
}

// ============================================================================
// Progressive-Disclosure Tool Registry
// ============================================================================
export const MCP_TOOLS = Object.freeze([
  {
    name: 'gelatin_capabilities',
    description: 'Return compact 1-screen Gelatin 4 superpower index, active WASM/GPU limits, and sandbox caps.',
    inputSchema: {
      type: 'object',
      properties: {},
      additionalProperties: false,
    },
  },
  {
    name: 'gelatin_lint',
    description: 'Run automatic physical, spatial, optical, framing, and static-field lint checks on a Gelatin scene or IR JSON.',
    inputSchema: {
      type: 'object',
      properties: {
        scene: { type: 'object', description: 'Runtime Gelatin 4 scene object or IR document.' },
        ir: { type: 'object', description: '4-layer gelatin.ir.v1 document (alias for scene).' },
        opts: {
          type: 'object',
          properties: {
            checkFraming: { type: 'boolean' },
            checkOverlaps: { type: 'boolean' },
            checkGrounding: { type: 'boolean' },
            renderWidth: { type: 'integer' },
            renderHeight: { type: 'integer' },
          },
        },
      },
    },
  },
  {
    name: 'gelatin_plan_patch',
    description: 'Dry-run 4-layer IR patch impact analysis (blast radius, pin conflict detection, and actionable remediations).',
    inputSchema: {
      type: 'object',
      required: ['ir', 'patch'],
      properties: {
        ir: { type: 'object', description: 'Current gelatin.ir.v1 document.' },
        patch: { type: 'object', description: 'Patch with optional baseRevision and op or ops[].' },
        includeFull: { type: 'boolean', description: 'Include full candidateIR in response (default false).' },
      },
    },
  },
  {
    name: 'gelatin_apply_patch',
    description: 'Atomically apply a reversible patch to a gelatin.ir.v1 document and return updated IR + inversePatch.',
    inputSchema: {
      type: 'object',
      required: ['ir', 'patch'],
      properties: {
        ir: { type: 'object', description: 'Current gelatin.ir.v1 document.' },
        patch: { type: 'object', description: 'Patch to apply atomically.' },
      },
    },
  },
  {
    name: 'gelatin_render_still',
    description: 'Render deterministic zero-GPU software still + AOV + semantic viewport coverage analysis + optional PNG file save.',
    inputSchema: {
      type: 'object',
      properties: {
        scene: { type: 'object', description: 'Gelatin scene object or IR document.' },
        ir: { type: 'object', description: '4-layer gelatin.ir.v1 document.' },
        camera: { type: 'object', description: 'Optional { eye, target, fovDeg, near, far }.' },
        width: { type: 'integer', default: 320 },
        height: { type: 'integer', default: 240 },
        aov: { type: 'string', enum: [...AOV_HOTKEY_MODES], default: 'beauty' },
        environment: { type: ['string', 'object'] },
        outPath: { type: 'string', description: 'Optional file path to write encoded PNG bytes.' },
        includeBase64: { type: 'boolean', default: false },
      },
    },
  },
  {
    name: 'gelatin_port_analyze',
    description: 'Run deterministic static Three.js / R3F pre-analyzer and emit a PortContract v1 migration report.',
    inputSchema: {
      type: 'object',
      properties: {
        source: { type: 'string', description: 'Three.js / R3F JS/TS source snippet.' },
        filePath: { type: 'string', description: 'Local path to Three.js / R3F source file.' },
        filename: { type: 'string', description: 'Display filename for the PortContract report.' },
      },
    },
  },
]);

// ============================================================================
// Tool Implementations
// ============================================================================
async function inspectWasmKernels() {
  const loaded = isWasmLoaded();
  const kernels = {};
  for (const name of ['terrain', 'solid', 'spatial']) {
    const filePath = path.join(KERNEL_DIR, `${name}.wasm`);
    try {
      const st = await fs.stat(filePath);
      kernels[name] = { available: true, loaded: loaded[name], bytes: st.size };
    } catch {
      kernels[name] = { available: false, loaded: loaded[name], bytes: 0 };
    }
  }
  return kernels;
}

async function toolCapabilities() {
  const wasmKernels = await inspectWasmKernels();
  return {
    engine: '@gelatin/engine',
    version: '4.0.0',
    schema: IR_SCHEMA,
    superpowers: [
      'Unified GPU/CPU Field Compiler (WGSL + GLSL 300 es + JIT CPU JS, static-hoist Texture2DArray)',
      'Mathematical Geometry with automatic curvature/cavityAO/wind/thickness (involuteGear, sdfMesh, tree3D, raw)',
      'Spatial + Kinematic Constraint Solver (12 constraints, 15-axis OBB SAT, gear meshing, A* reachability)',
      '4-Layer Non-Destructive IR (base, layout, reversible patches, world/socket pins, save anchors)',
      'Baseline WebGPU Cinema Graph -> WebGL 2 -> Zero-GPU Software Rasterizer (AgX, Bloom, 2-cascade CSM, glass, ocean)',
      'Rust/WASM SIMD kernels (terrain erosion, solid involute/SDF, spatial scatter/overlaps) with pure-JS fallback',
    ],
    backends: ['webgpu', 'webgl2', 'software'],
    gpuBaseline: {
      optionalFeaturesRequired: [],
      coopCoepRequired: false,
      vertexStrideBytes: 48,
      renderInstanceBytes: 64,
      compactScatterBytes: 32,
      maxPunctualLights: 8,
      customPasses: ['addComputePass', 'addRenderPass'],
    },
    wasm: {
      abiVersion: WASM_ABI_VERSION,
      kernels: wasmKernels,
    },
    constraints: [
      'on', 'against', 'span', 'ground', 'facing', 'align',
      'clearance', 'avoid', 'coaxial', 'tangent', 'gearRatio', 'revolute',
    ],
    geometryGenerators: [
      'bevelBox', 'sphere', 'cylinder', 'torus', 'plane', 'raw',
      'lathe', 'extrude2D', 'loftSpline', 'tubeSpline', 'involuteGear',
      'sdfMesh', 'tree3D', 'grassClump', 'terrainMesh',
    ],
    aovModes: [...AOV_HOTKEY_MODES],
    environmentPresets: Object.keys(ENVIRONMENT_PRESETS),
    sandboxLimits: { ...MCP_LIMITS },
  };
}

async function toolLint(args = {}) {
  const target = args.scene ?? args.ir;
  if (!target || typeof target !== 'object') {
    throw new SandboxError('INVALID_PARAMS', 'gelatin_lint requires a "scene" or "ir" object');
  }
  enforcePartLimit(target);
  const res = lintScene(target, args.opts ?? {});
  return {
    status: res.status,
    summary: res.summary,
    diagnostics: res.diagnostics,
    coverage: res.coverage
      ? {
          sceneCoveragePercent: res.coverage.sceneCoveragePercent,
          backgroundPercent: res.coverage.backgroundPercent,
          objects: res.coverage.objects.slice(0, 32).map((o) => ({
            id: o.id,
            percent: o.percent,
            occluded: o.occluded,
            tiny: o.tiny,
            clipped: o.clipped,
          })),
        }
      : null,
  };
}

async function toolPlanPatch(args = {}) {
  const ir = normalizeIRArg(args.ir);
  if (!args.patch || typeof args.patch !== 'object') {
    throw new SandboxError('INVALID_PARAMS', 'gelatin_plan_patch requires a "patch" object');
  }
  const plan = planPatch(ir, args.patch, args.buildContext ?? {});
  const out = {
    status: plan.ok ? 'ok' : 'error',
    ok: plan.ok,
    baseRevision: plan.baseRevision,
    nextRevision: plan.nextRevision,
    beforeHash: plan.beforeHash,
    afterHash: plan.afterHash,
    geometryRebuilt: plan.geometryRebuilt,
    geometryUnchanged: plan.geometryUnchanged,
    materialsUpdated: plan.materialsUpdated,
    collisionRebuilt: plan.collisionRebuilt,
    savesAffected: plan.savesAffected,
    conflicts: plan.conflicts,
    remediations: plan.remediations,
  };
  if (args.includeFull) {
    out.candidateIR = plan.candidateIR;
    out.inversePatch = plan.inversePatch;
  }
  return out;
}

async function toolApplyPatch(args = {}) {
  const ir = normalizeIRArg(args.ir);
  if (!args.patch || typeof args.patch !== 'object') {
    throw new SandboxError('INVALID_PARAMS', 'gelatin_apply_patch requires a "patch" object');
  }
  const applied = applyPatch(ir, args.patch, args.buildContext ?? {});
  return {
    status: applied.ok ? 'ok' : 'error',
    ok: applied.ok,
    ir: applied.ir,
    inversePatch: applied.inversePatch,
    conflicts: applied.conflicts,
    remediations: applied.remediations,
    impact: {
      baseRevision: applied.plan.baseRevision,
      nextRevision: applied.plan.nextRevision,
      beforeHash: applied.plan.beforeHash,
      afterHash: applied.plan.afterHash,
      geometryRebuilt: applied.plan.geometryRebuilt,
      geometryUnchanged: applied.plan.geometryUnchanged,
      materialsUpdated: applied.plan.materialsUpdated,
      collisionRebuilt: applied.plan.collisionRebuilt,
    },
  };
}

async function toolRenderStill(args = {}) {
  const target = args.scene ?? args.ir;
  if (!target || typeof target !== 'object') {
    throw new SandboxError('INVALID_PARAMS', 'gelatin_render_still requires a "scene" or "ir" object');
  }
  enforcePartLimit(target);

  const width = Math.max(16, Math.min(MCP_LIMITS.maxRenderDim, Math.round(args.width ?? 320)));
  const height = Math.max(16, Math.min(MCP_LIMITS.maxRenderDim, Math.round(args.height ?? 240)));
  const aov = args.aov ?? 'beauty';
  if (!AOV_HOTKEY_MODES.includes(aov)) {
    throw new SandboxError('INVALID_AOV', `Invalid AOV "${aov}". Valid: ${AOV_HOTKEY_MODES.join(', ')}`);
  }

  const isIR = target.schema === IR_SCHEMA || (target.base && typeof target.base === 'object' && target.layout);
  const renderable = isIR
    ? materializeIRToScene(target, { camera: args.camera, environment: args.environment })
    : target;

  const cam = args.camera ?? renderable.camera ?? null;
  const res = renderSoftware(renderable, cam, {
    width,
    height,
    aov,
    environment: args.environment ?? renderable.environment,
  });
  const coverage = analyzeCoverage(res.pickIds, res.idMap, { width: res.width, height: res.height });
  const pngBytes = encodePNG(res.rgba, res.width, res.height);

  let savedPath = null;
  if (typeof args.outPath === 'string' && args.outPath.trim().length > 0) {
    if (args.outPath.includes('\0')) {
      throw new SandboxError('INVALID_PATH', 'outPath contains null byte');
    }
    const resolved = path.resolve(args.outPath);
    await fs.mkdir(path.dirname(resolved), { recursive: true });
    await fs.writeFile(resolved, pngBytes);
    savedPath = resolved;
  }

  const out = {
    status: 'ok',
    width: res.width,
    height: res.height,
    aov,
    pngBytes: pngBytes.byteLength,
    savedPath,
    stats: {
      trianglesSubmitted: res.stats.trianglesSubmitted,
      trianglesRasterized: res.stats.trianglesRasterized,
      renderTimeMs: Number(res.stats.renderTimeMs.toFixed(2)),
    },
    coverage: {
      sceneCoveragePercent: coverage.sceneCoveragePercent,
      backgroundPercent: coverage.backgroundPercent,
      objects: coverage.objects.slice(0, 32).map((o) => ({
        id: o.id,
        percent: o.percent,
        occluded: o.occluded,
        tiny: o.tiny,
        clipped: o.clipped,
      })),
    },
  };
  if (args.includeBase64) {
    out.pngBase64 = Buffer.from(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength).toString('base64');
  }
  return out;
}

async function toolPortAnalyze(args = {}) {
  let source = args.source;
  let filename = args.filename ?? args.filePath ?? 'snippet.js';

  if (typeof source !== 'string') {
    if (typeof args.filePath !== 'string' || !args.filePath.trim()) {
      throw new SandboxError('INVALID_PARAMS', 'gelatin_port_analyze requires "source" string or "filePath"');
    }
    if (args.filePath.includes('\0')) {
      throw new SandboxError('INVALID_PATH', 'filePath contains null byte');
    }
    const resolved = path.resolve(args.filePath);
    const st = await fs.stat(resolved);
    if (st.size > MCP_LIMITS.maxPayloadBytes) {
      throw new SandboxError(
        'PAYLOAD_TOO_LARGE',
        `Source file (${st.size} bytes) exceeds sandbox limit (${MCP_LIMITS.maxPayloadBytes} bytes)`
      );
    }
    source = await fs.readFile(resolved, 'utf8');
    filename = args.filename ?? path.basename(resolved);
  } else if (Buffer.byteLength(source, 'utf8') > MCP_LIMITS.maxPayloadBytes) {
    throw new SandboxError(
      'PAYLOAD_TOO_LARGE',
      `Source string exceeds sandbox limit (${MCP_LIMITS.maxPayloadBytes} bytes)`
    );
  }

  return analyzeThreeSource(source, filename);
}

// ============================================================================
// JSON-RPC 2.0 Request Dispatcher (Directly Testable Without Child Processes!)
// ============================================================================
function jsonRpcOk(id, result) {
  return { jsonrpc: '2.0', id, result };
}

function jsonRpcError(id, code, message, data = undefined) {
  const err = { code, message };
  if (data !== undefined) err.data = data;
  return { jsonrpc: '2.0', id: id ?? null, error: err };
}

/**
 * Handle a single MCP JSON-RPC 2.0 request (object or raw JSON string).
 * Returns a JSON-RPC response object, or `null` for notifications (no `id`).
 */
export async function handleMcpRequest(rawReq) {
  let req = rawReq;
  if (typeof rawReq === 'string') {
    const bytes = Buffer.byteLength(rawReq, 'utf8');
    if (bytes > MCP_LIMITS.maxPayloadBytes) {
      return jsonRpcError(null, -32600, `Payload size (${bytes} bytes) exceeds 2 MB sandbox limit`);
    }
    try {
      req = JSON.parse(rawReq);
    } catch (err) {
      return jsonRpcError(null, -32700, `Parse error: ${err?.message ?? String(err)}`);
    }
  } else if (req && typeof req === 'object') {
    const bytes = estimatePayloadBytes(req);
    if (bytes > MCP_LIMITS.maxPayloadBytes) {
      return jsonRpcError(req.id ?? null, -32600, `Payload size (${bytes} bytes) exceeds 2 MB sandbox limit`);
    }
  }

  if (!req || typeof req !== 'object' || Array.isArray(req)) {
    return jsonRpcError(null, -32600, 'Invalid Request: expected JSON-RPC 2.0 object');
  }

  const hasId = Object.prototype.hasOwnProperty.call(req, 'id');
  const id = hasId ? req.id : null;

  if (req.jsonrpc !== '2.0' || typeof req.method !== 'string') {
    return jsonRpcError(id, -32600, 'Invalid Request: missing jsonrpc:"2.0" or method');
  }

  try {
    validateUntrustedValue(req);
  } catch (err) {
    if (err instanceof SandboxError) {
      return jsonRpcError(id, -32602, err.message, { sandboxCode: err.sandboxCode });
    }
    return jsonRpcError(id, -32602, err?.message ?? String(err));
  }

  const { method, params = {} } = req;

  // Notifications have no id and produce no response
  if (!hasId && (method === 'notifications/initialized' || method.startsWith('notifications/'))) {
    return null;
  }

  switch (method) {
    case 'initialize':
      return jsonRpcOk(id, {
        protocolVersion: MCP_PROTOCOL_VERSION,
        capabilities: { tools: {} },
        serverInfo: MCP_SERVER_INFO,
      });

    case 'ping':
      return jsonRpcOk(id, {});

    case 'tools/list':
      return jsonRpcOk(id, { tools: MCP_TOOLS });

    case 'tools/call': {
      const toolName = params?.name;
      const toolArgs = params?.arguments ?? {};
      if (typeof toolName !== 'string') {
        return jsonRpcError(id, -32602, 'tools/call requires params.name');
      }

      try {
        let data;
        switch (toolName) {
          case 'gelatin_capabilities':
            data = await toolCapabilities();
            break;
          case 'gelatin_lint':
            data = await toolLint(toolArgs);
            break;
          case 'gelatin_plan_patch':
            data = await toolPlanPatch(toolArgs);
            break;
          case 'gelatin_apply_patch':
            data = await toolApplyPatch(toolArgs);
            break;
          case 'gelatin_render_still':
            data = await toolRenderStill(toolArgs);
            break;
          case 'gelatin_port_analyze':
            data = await toolPortAnalyze(toolArgs);
            break;
          default:
            return jsonRpcError(id, -32601, `Unknown tool "${toolName}"`);
        }

        return jsonRpcOk(id, {
          content: [{ type: 'text', text: JSON.stringify(data, null, 2) }],
          structuredContent: data,
          isError: false,
        });
      } catch (err) {
        if (err instanceof SandboxError) {
          return jsonRpcError(id, -32602, err.message, { sandboxCode: err.sandboxCode });
        }
        const errPayload = { status: 'error', error: err?.message ?? String(err) };
        return jsonRpcOk(id, {
          content: [{ type: 'text', text: JSON.stringify(errPayload) }],
          structuredContent: errPayload,
          isError: true,
        });
      }
    }

    default:
      if (!hasId) return null;
      return jsonRpcError(id, -32601, `Method not found: "${method}"`);
  }
}

// ============================================================================
// Offline Local Node stdio MCP Server (Supports NDJSON + Content-Length Framing)
// ============================================================================
export function startMcpServer(opts = {}) {
  const input = opts.input ?? process.stdin;
  const output = opts.output ?? process.stdout;
  const maxBytes = opts.maxPayloadBytes ?? MCP_LIMITS.maxPayloadBytes;

  let buffer = Buffer.alloc(0);
  let framingMode = 'ndjson'; // flips to 'lsp' if Content-Length headers are seen
  let queue = Promise.resolve();

  const writeResponse = (resp) => {
    if (!resp) return;
    const json = JSON.stringify(resp);
    if (framingMode === 'lsp') {
      const len = Buffer.byteLength(json, 'utf8');
      output.write(`Content-Length: ${len}\r\n\r\n${json}`);
    } else {
      output.write(`${json}\n`);
    }
  };

  const enqueueMessage = (rawJson) => {
    queue = queue
      .then(() => handleMcpRequest(rawJson))
      .then((resp) => writeResponse(resp))
      .catch((err) => {
        writeResponse(jsonRpcError(null, -32603, err?.message ?? String(err)));
      });
  };

  const drainBuffer = () => {
    while (buffer.length > 0) {
      // Skip leading whitespace/newlines
      let start = 0;
      while (start < buffer.length && (buffer[start] === 0x0a || buffer[start] === 0x0d || buffer[start] === 0x20 || buffer[start] === 0x09)) {
        start++;
      }
      if (start > 0) buffer = buffer.subarray(start);
      if (buffer.length === 0) break;

      // Check for LSP Content-Length header framing
      const headPreview = buffer.subarray(0, Math.min(32, buffer.length)).toString('ascii');
      if (/^Content-Length:/i.test(headPreview)) {
        framingMode = 'lsp';
        const sepIdx = buffer.indexOf('\r\n\r\n');
        const altSepIdx = sepIdx === -1 ? buffer.indexOf('\n\n') : -1;
        const headerEnd = sepIdx !== -1 ? sepIdx : altSepIdx;
        const sepLen = sepIdx !== -1 ? 4 : 2;
        if (headerEnd === -1) {
          if (buffer.length > 8192) {
            buffer = Buffer.alloc(0);
            writeResponse(jsonRpcError(null, -32600, 'Malformed MCP header'));
          }
          break;
        }
        const headerStr = buffer.subarray(0, headerEnd).toString('ascii');
        const m = /Content-Length:\s*(\d+)/i.exec(headerStr);
        if (!m) {
          buffer = buffer.subarray(headerEnd + sepLen);
          writeResponse(jsonRpcError(null, -32600, 'Missing Content-Length value'));
          continue;
        }
        const bodyLen = Number(m[1]);
        if (bodyLen > maxBytes) {
          buffer = Buffer.alloc(0);
          writeResponse(jsonRpcError(null, -32600, `Payload (${bodyLen} bytes) exceeds 2 MB sandbox limit`));
          break;
        }
        const totalNeeded = headerEnd + sepLen + bodyLen;
        if (buffer.length < totalNeeded) break;
        const body = buffer.subarray(headerEnd + sepLen, totalNeeded).toString('utf8');
        buffer = buffer.subarray(totalNeeded);
        enqueueMessage(body);
        continue;
      }

      // Newline-delimited JSON framing
      const nlIdx = buffer.indexOf(0x0a);
      if (nlIdx === -1) {
        if (buffer.length > maxBytes) {
          buffer = Buffer.alloc(0);
          writeResponse(jsonRpcError(null, -32600, 'Payload exceeds 2 MB sandbox limit'));
        }
        break;
      }
      const lineBuf = buffer.subarray(0, nlIdx);
      buffer = buffer.subarray(nlIdx + 1);
      if (lineBuf.length > maxBytes) {
        writeResponse(jsonRpcError(null, -32600, `Payload (${lineBuf.length} bytes) exceeds 2 MB sandbox limit`));
        continue;
      }
      const line = lineBuf.toString('utf8').trim();
      if (line.length > 0) enqueueMessage(line);
    }
  };

  const onData = (chunk) => {
    const bufChunk = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    if (buffer.length + bufChunk.length > maxBytes + 65536) {
      buffer = Buffer.alloc(0);
      writeResponse(jsonRpcError(null, -32600, 'Incoming stream buffer exceeds 2 MB sandbox limit'));
      return;
    }
    buffer = buffer.length === 0 ? bufChunk : Buffer.concat([buffer, bufChunk]);
    drainBuffer();
  };

  const onEnd = () => {
    const trailing = buffer.toString('utf8').trim();
    if (trailing.length > 0 && !/^Content-Length:/i.test(trailing)) {
      enqueueMessage(trailing);
      buffer = Buffer.alloc(0);
    }
  };

  input.on('data', onData);
  input.on('end', onEnd);
  if (typeof input.resume === 'function') input.resume();

  return {
    stop() {
      input.off('data', onData);
      input.off('end', onEnd);
    },
    flush: () => queue,
  };
}
