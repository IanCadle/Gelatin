// @gelatin/engine/agent/mcp — Offline Local MCP Server (Node stdio JSON-RPC 2.0)
// Strict untrusted-input sandboxing: 2 MB payload cap, JSON depth <= 16, part limit <= 512,
// strict root-jailed file I/O, JSON-Schema argument validation, native MCP image content,
// and generator DoS protection.

import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { IR_SCHEMA, createIR, planPatch, applyPatch } from '../ir/index.mjs';
import {
  MAX_CLUSTER_LIGHTS,
  ENVIRONMENT_PRESETS as GPU_ENVIRONMENT_PRESETS,
} from '../gpu/index.mjs';
import {
  AOV_HOTKEY_MODES,
  renderSoftware,
  analyzeCoverage,
  encodePNG,
} from '../viewer/index.mjs';
import { isWasmLoaded, WASM_ABI_VERSION } from '../wasm/index.mjs';
import {
  lintScene,
  materializeIRToScene,
  CANONICAL_GENERATORS,
  GENERATOR_LIMITS,
} from './linter.mjs';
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

export const VALID_PATCH_OPS = Object.freeze([
  'set_param', 'update_base', 'set_material', 'add_base', 'delete_base',
  'tombstone', 'restore_tombstone', 'add_constraint', 'update_constraint',
  'remove_constraint', 'set_pin', 'rebind_pin', 'remove_pin',
]);
const VALID_PATCH_OP_SET = new Set(VALID_PATCH_OPS);

const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47];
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

export function validatePatchObject(patch) {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
    throw new SandboxError(
      'INVALID_PARAMS',
      `Patch must be a JSON object with "op" or non-empty "ops" array. Valid ops: ${VALID_PATCH_OPS.join(', ')}`
    );
  }
  let ops;
  if (Array.isArray(patch.ops)) {
    if (patch.ops.length === 0) {
      throw new SandboxError(
        'INVALID_PARAMS',
        `Patch "ops" array must not be empty. Valid ops: ${VALID_PATCH_OPS.join(', ')}`
      );
    }
    ops = patch.ops;
  } else if (typeof patch.op === 'string' && patch.op.trim().length > 0) {
    ops = [patch];
  } else {
    throw new SandboxError(
      'INVALID_PARAMS',
      `Patch must specify "op" or non-empty "ops" array. Valid ops: ${VALID_PATCH_OPS.join(', ')}`
    );
  }
  for (let i = 0; i < ops.length; i++) {
    const op = ops[i];
    if (!op || typeof op !== 'object' || typeof op.op !== 'string' || !VALID_PATCH_OP_SET.has(op.op)) {
      throw new SandboxError(
        'INVALID_PARAMS',
        `Unsupported IR patch op "${op?.op}". Valid ops: ${VALID_PATCH_OPS.join(', ')}`
      );
    }
  }
}

// ============================================================================
// Strict Filesystem Sandbox Helpers (TOOL-6)
// ============================================================================
function resolveSandboxRoot(rootDir) {
  const abs = path.resolve(rootDir ?? process.cwd());
  try {
    return fsSync.realpathSync(abs);
  } catch {
    return abs;
  }
}

function isInsideSandbox(rootReal, targetPath) {
  const normRoot = path.resolve(rootReal);
  const normTarget = path.resolve(targetPath);
  const cmpRoot = process.platform === 'win32' ? normRoot.toLowerCase() : normRoot;
  const cmpTarget = process.platform === 'win32' ? normTarget.toLowerCase() : normTarget;
  const rel = path.relative(cmpRoot, cmpTarget);
  if (rel === '') return true;
  if (rel === '..' || rel.startsWith(`..${path.sep}`) || rel.startsWith('../') || path.isAbsolute(rel)) {
    return false;
  }
  return true;
}

async function resolveExistingAncestorRealpath(targetPath) {
  let curr = path.resolve(targetPath);
  while (true) {
    try {
      return await fs.realpath(curr);
    } catch {
      const parent = path.dirname(curr);
      if (parent === curr) return curr;
      curr = parent;
    }
  }
}

async function resolveSandboxedWritePngPath(userPath, sandboxRoot) {
  if (typeof userPath !== 'string' || userPath.trim().length === 0) {
    throw new SandboxError('INVALID_PATH', 'outPath must be a non-empty string');
  }
  if (userPath.includes('\0')) {
    throw new SandboxError('INVALID_PATH', 'outPath contains null byte');
  }

  const rootReal = resolveSandboxRoot(sandboxRoot);
  const candidate = path.resolve(rootReal, userPath);
  if (!isInsideSandbox(rootReal, candidate) || candidate.toLowerCase() === rootReal.toLowerCase()) {
    throw new SandboxError(
      'PATH_OUTSIDE_SANDBOX',
      `outPath "${userPath}" resolves outside sandbox root "${rootReal}"`
    );
  }

  if (path.extname(candidate).toLowerCase() !== '.png') {
    throw new SandboxError(
      'INVALID_PATH',
      `outPath "${userPath}" must have a ".png" extension`
    );
  }

  // Verify existing parent directory realpath cannot escape sandbox via symlink/junction
  const ancestorReal = await resolveExistingAncestorRealpath(path.dirname(candidate));
  if (!isInsideSandbox(rootReal, ancestorReal)) {
    throw new SandboxError(
      'PATH_OUTSIDE_SANDBOX',
      `outPath "${userPath}" parent directory resolves outside sandbox root via symlink`
    );
  }

  // If file already exists, refuse symlinks, non-files, and non-PNG files!
  let lst = null;
  try {
    lst = await fs.lstat(candidate);
  } catch (err) {
    if (err?.code !== 'ENOENT') throw err;
  }
  if (lst) {
    if (lst.isSymbolicLink()) {
      throw new SandboxError('PATH_OUTSIDE_SANDBOX', `Refusing to write through symbolic link "${userPath}"`);
    }
    if (!lst.isFile()) {
      throw new SandboxError('INVALID_PATH', `outPath "${userPath}" already exists and is not a regular file`);
    }
    const fh = await fs.open(candidate, 'r');
    try {
      const header = Buffer.alloc(4);
      const { bytesRead } = await fh.read(header, 0, 4, 0);
      const isPng =
        bytesRead === 4 &&
        header[0] === PNG_MAGIC[0] &&
        header[1] === PNG_MAGIC[1] &&
        header[2] === PNG_MAGIC[2] &&
        header[3] === PNG_MAGIC[3];
      if (!isPng) {
        throw new SandboxError(
          'REFUSED_OVERWRITE',
          `Refusing to overwrite existing non-PNG file "${userPath}" (missing PNG magic header)`
        );
      }
    } finally {
      await fh.close();
    }
  }

  return candidate;
}

async function resolveSandboxedReadFilePath(userPath, sandboxRoot) {
  if (typeof userPath !== 'string' || userPath.trim().length === 0) {
    throw new SandboxError('INVALID_PATH', 'filePath must be a non-empty string');
  }
  if (userPath.includes('\0')) {
    throw new SandboxError('INVALID_PATH', 'filePath contains null byte');
  }

  const rootReal = resolveSandboxRoot(sandboxRoot);
  const candidate = path.resolve(rootReal, userPath);
  if (!isInsideSandbox(rootReal, candidate)) {
    throw new SandboxError(
      'PATH_OUTSIDE_SANDBOX',
      `filePath "${userPath}" resolves outside sandbox root "${rootReal}"`
    );
  }

  let st;
  try {
    st = await fs.stat(candidate);
  } catch (err) {
    if (err?.code === 'ENOENT') {
      throw new SandboxError('FILE_NOT_FOUND', `Source file "${userPath}" does not exist inside sandbox`);
    }
    throw new SandboxError('INVALID_PATH', `Cannot access "${userPath}": ${err?.message ?? String(err)}`);
  }

  if (!st.isFile()) {
    throw new SandboxError('INVALID_PATH', `filePath "${userPath}" must be a regular file, not a directory`);
  }

  const realTarget = await fs.realpath(candidate);
  if (!isInsideSandbox(rootReal, realTarget)) {
    throw new SandboxError(
      'PATH_OUTSIDE_SANDBOX',
      `filePath "${userPath}" resolves outside sandbox root via symlink`
    );
  }

  return { resolved: realTarget, stat: st };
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
// Progressive-Disclosure Tool Registry (Strict JSON Schema)
// ============================================================================
const CAMERA_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    eye: { type: 'array', minItems: 3, maxItems: 3, items: { type: 'number' } },
    target: { type: 'array', minItems: 3, maxItems: 3, items: { type: 'number' } },
    up: { type: 'array', minItems: 3, maxItems: 3, items: { type: 'number' } },
    fovDeg: { type: 'number', minimum: 1, maximum: 179 },
    fov: { type: 'number', minimum: 1, maximum: 179 },
    near: { type: 'number', exclusiveMinimum: 0 },
    far: { type: 'number', exclusiveMinimum: 0 },
  },
};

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
      additionalProperties: false,
      properties: {
        scene: { type: 'object', description: 'Runtime Gelatin 4 scene object or IR document.' },
        ir: { type: 'object', description: '4-layer gelatin.ir.v1 document (alias for scene).' },
        opts: {
          type: 'object',
          additionalProperties: false,
          properties: {
            checkFraming: { type: 'boolean' },
            checkOverlaps: { type: 'boolean' },
            checkGrounding: { type: 'boolean' },
            renderWidth: { type: 'integer', minimum: 32, maximum: 512 },
            renderHeight: { type: 'integer', minimum: 32, maximum: 512 },
            camera: CAMERA_SCHEMA,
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
      additionalProperties: false,
      required: ['ir', 'patch'],
      properties: {
        ir: { type: 'object', description: 'Current gelatin.ir.v1 document.' },
        patch: { type: 'object', description: 'Patch with optional baseRevision and op or ops[].' },
        includeFull: { type: 'boolean', description: 'Include full candidateIR in response (default false).' },
        buildContext: { type: 'object', description: 'Optional IR build context.' },
      },
    },
  },
  {
    name: 'gelatin_apply_patch',
    description: 'Atomically apply a reversible patch to a gelatin.ir.v1 document and return updated IR + inversePatch.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['ir', 'patch'],
      properties: {
        ir: { type: 'object', description: 'Current gelatin.ir.v1 document.' },
        patch: { type: 'object', description: 'Patch to apply atomically.' },
        buildContext: { type: 'object', description: 'Optional IR build context.' },
      },
    },
  },
  {
    name: 'gelatin_render_still',
    description: 'Render deterministic zero-GPU software still + AOV + semantic viewport coverage analysis + optional sandboxed PNG save or native MCP image content.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        scene: { type: 'object', description: 'Gelatin scene object or IR document.' },
        ir: { type: 'object', description: '4-layer gelatin.ir.v1 document.' },
        camera: { ...CAMERA_SCHEMA, description: 'Optional { eye, target, fovDeg, near, far }.' },
        width: { type: 'integer', minimum: 16, maximum: MCP_LIMITS.maxRenderDim, default: 320 },
        height: { type: 'integer', minimum: 16, maximum: MCP_LIMITS.maxRenderDim, default: 240 },
        aov: { type: 'string', enum: [...AOV_HOTKEY_MODES], default: 'beauty' },
        environment: { type: ['string', 'object'] },
        outPath: { type: 'string', description: 'Optional sandboxed .png path to write encoded PNG bytes.' },
        includeBase64: { type: 'boolean', default: false, description: 'When true, returns a native MCP { type: "image", mimeType: "image/png" } content block.' },
      },
    },
  },
  {
    name: 'gelatin_port_analyze',
    description: 'Run deterministic static Three.js / R3F pre-analyzer and emit a PortContract v1 migration report.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        source: { type: 'string', description: 'Three.js / R3F JS/TS/HTML source snippet.' },
        filePath: { type: 'string', description: 'Sandboxed path to Three.js / R3F source file.' },
        filename: { type: 'string', description: 'Display filename for the PortContract report.' },
      },
    },
  },
]);

const TOOL_BY_NAME = new Map(MCP_TOOLS.map((t) => [t.name, t]));

// ============================================================================
// Strict JSON-Schema Argument Validator (TOOL-8)
// ============================================================================
function matchesType(val, typeName) {
  switch (typeName) {
    case 'object':
      return val !== null && typeof val === 'object' && !Array.isArray(val);
    case 'array':
      return Array.isArray(val);
    case 'string':
      return typeof val === 'string';
    case 'boolean':
      return typeof val === 'boolean';
    case 'number':
      return typeof val === 'number' && Number.isFinite(val);
    case 'integer':
      return typeof val === 'number' && Number.isInteger(val);
    case 'null':
      return val === null;
    default:
      return true;
  }
}

function describeType(val) {
  if (val === null) return 'null';
  if (Array.isArray(val)) return 'array';
  if (typeof val === 'number' && !Number.isFinite(val)) return String(val);
  return typeof val;
}

function validateSchemaValue(val, schema, pathLabel) {
  if (!schema || typeof schema !== 'object') return;
  if (schema.type) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type];
    if (!types.some((t) => matchesType(val, t))) {
      throw new SandboxError(
        'INVALID_PARAMS',
        `Invalid type for "${pathLabel}": expected ${types.join(' | ')}, got ${describeType(val)}`
      );
    }
  }
  if (Array.isArray(schema.enum) && !schema.enum.includes(val)) {
    throw new SandboxError(
      'INVALID_PARAMS',
      `Invalid value for "${pathLabel}": ${JSON.stringify(val)}. Valid: ${schema.enum.join(', ')}`
    );
  }
  if (typeof val === 'number') {
    if (schema.minimum !== undefined && val < schema.minimum) {
      throw new SandboxError('INVALID_PARAMS', `"${pathLabel}" (${val}) must be >= ${schema.minimum}`);
    }
    if (schema.exclusiveMinimum !== undefined && val <= schema.exclusiveMinimum) {
      throw new SandboxError('INVALID_PARAMS', `"${pathLabel}" (${val}) must be > ${schema.exclusiveMinimum}`);
    }
    if (schema.maximum !== undefined && val > schema.maximum) {
      throw new SandboxError('INVALID_PARAMS', `"${pathLabel}" (${val}) must be <= ${schema.maximum}`);
    }
  }
  if (Array.isArray(val)) {
    if (schema.minItems !== undefined && val.length < schema.minItems) {
      throw new SandboxError('INVALID_PARAMS', `"${pathLabel}" must have at least ${schema.minItems} items, got ${val.length}`);
    }
    if (schema.maxItems !== undefined && val.length > schema.maxItems) {
      throw new SandboxError('INVALID_PARAMS', `"${pathLabel}" must have at most ${schema.maxItems} items, got ${val.length}`);
    }
    if (schema.items) {
      for (let i = 0; i < val.length; i++) {
        validateSchemaValue(val[i], schema.items, `${pathLabel}[${i}]`);
      }
    }
  }
  if (val !== null && typeof val === 'object' && !Array.isArray(val)) {
    const props = schema.properties || {};
    if (Array.isArray(schema.required)) {
      for (const reqKey of schema.required) {
        if (val[reqKey] === undefined) {
          throw new SandboxError('INVALID_PARAMS', `Missing required argument "${pathLabel}.${reqKey}"`);
        }
      }
    }
    if (schema.additionalProperties === false) {
      const allowed = Object.keys(props);
      for (const k of Object.keys(val)) {
        if (!Object.prototype.hasOwnProperty.call(props, k)) {
          throw new SandboxError(
            'INVALID_PARAMS',
            `Unknown argument "${pathLabel}.${k}". Allowed: ${allowed.length > 0 ? allowed.join(', ') : '(none)'}`
          );
        }
      }
    }
    for (const [k, propSchema] of Object.entries(props)) {
      if (val[k] !== undefined) {
        validateSchemaValue(val[k], propSchema, `${pathLabel}.${k}`);
      }
    }
  }
}

function validateToolArguments(toolName, args) {
  const toolDef = TOOL_BY_NAME.get(toolName);
  if (!toolDef) return;
  validateSchemaValue(args, toolDef.inputSchema, toolName);
}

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
      'Mathematical Geometry with automatic curvature/cavityAO/wind/thickness (involuteGear, sdfMesh, text3D, raw)',
      'Spatial + Kinematic Constraint Solver (12 constraints, 15-axis OBB SAT, gear meshing, A* reachability)',
      '4-Layer Non-Destructive IR (base, layout, reversible patches, world/socket pins, save anchors)',
      'Baseline WebGPU Cinema Graph -> WebGL 2 -> Zero-GPU Software Rasterizer (AgX, 3-level Bloom, 2-cascade CSM, glass, ocean)',
      'Rust/WASM SIMD kernels (terrain erosion, solid involute/SDF, spatial scatter/overlaps) with pure-JS fallback',
    ],
    backends: ['webgpu', 'webgl2', 'software'],
    gpuBaseline: {
      optionalFeaturesRequired: [],
      coopCoepRequired: false,
      vertexStrideBytes: 48,
      renderInstanceBytes: 64,
      compactScatterBytes: 32,
      maxPunctualLights: MAX_CLUSTER_LIGHTS,
      customPasses: ['addComputePass', 'addRenderPass', 'addShadowPass'],
    },
    wasm: {
      abiVersion: WASM_ABI_VERSION,
      kernels: wasmKernels,
    },
    constraints: [
      'on', 'against', 'span', 'ground', 'facing', 'align',
      'clearance', 'avoid', 'coaxial', 'tangent', 'gearRatio', 'revolute',
    ],
    geometryGenerators: [...CANONICAL_GENERATORS],
    aovModes: [...AOV_HOTKEY_MODES],
    environmentPresets: Object.keys(GPU_ENVIRONMENT_PRESETS),
    generatorLimits: { ...GENERATOR_LIMITS },
    sandboxLimits: { ...MCP_LIMITS },
  };
}

async function toolLint(args = {}) {
  const target = args.scene ?? args.ir;
  if (!target || typeof target !== 'object' || Array.isArray(target)) {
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
  validatePatchObject(args.patch);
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
  validatePatchObject(args.patch);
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

async function toolRenderStill(args = {}, ctx = {}) {
  const target = args.scene ?? args.ir;
  if (!target || typeof target !== 'object' || Array.isArray(target)) {
    throw new SandboxError('INVALID_PARAMS', 'gelatin_render_still requires a "scene" or "ir" object');
  }
  enforcePartLimit(target);

  const width = args.width ?? 320;
  const height = args.height ?? 240;
  const aov = args.aov ?? 'beauty';
  if (!AOV_HOTKEY_MODES.includes(aov)) {
    throw new SandboxError('INVALID_AOV', `Invalid AOV "${aov}". Valid: ${AOV_HOTKEY_MODES.join(', ')}`);
  }

  // Validate environment preset name if specified (TOOL-8)
  const validEnvPresets = Object.keys(GPU_ENVIRONMENT_PRESETS);
  if (typeof args.environment === 'string') {
    if (!Object.prototype.hasOwnProperty.call(GPU_ENVIRONMENT_PRESETS, args.environment)) {
      throw new SandboxError(
        'INVALID_PARAMS',
        `Unknown environment preset "${args.environment}". Valid presets: ${validEnvPresets.join(', ')}`
      );
    }
  } else if (args.environment && typeof args.environment === 'object' && typeof args.environment.preset === 'string') {
    if (!Object.prototype.hasOwnProperty.call(GPU_ENVIRONMENT_PRESETS, args.environment.preset)) {
      throw new SandboxError(
        'INVALID_PARAMS',
        `Unknown environment preset "${args.environment.preset}". Valid presets: ${validEnvPresets.join(', ')}`
      );
    }
  }

  // Validate camera eye != target and near < far
  if (args.camera) {
    if (args.camera.eye && args.camera.target) {
      const dist = Math.hypot(
        args.camera.eye[0] - args.camera.target[0],
        args.camera.eye[1] - args.camera.target[1],
        args.camera.eye[2] - args.camera.target[2]
      );
      if (dist < 1e-6) {
        throw new SandboxError('INVALID_PARAMS', 'camera.eye must not equal camera.target');
      }
    }
    if (args.camera.near !== undefined && args.camera.far !== undefined && args.camera.far <= args.camera.near) {
      throw new SandboxError('INVALID_PARAMS', 'camera.far must be strictly greater than camera.near');
    }
  }

  // Validate outPath BEFORE rendering so rejected paths fail fast and never touch disk (TOOL-6)
  let resolvedOutPath = null;
  if (typeof args.outPath === 'string' && args.outPath.trim().length > 0) {
    resolvedOutPath = await resolveSandboxedWritePngPath(args.outPath, ctx.root);
  }

  const isIR = target.schema === IR_SCHEMA || (target.base && typeof target.base === 'object' && !Array.isArray(target.base));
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

  if (resolvedOutPath) {
    await fs.mkdir(path.dirname(resolvedOutPath), { recursive: true });
    await fs.writeFile(resolvedOutPath, pngBytes);
  }

  const out = {
    status: 'ok',
    width: res.width,
    height: res.height,
    aov,
    pngBytes: pngBytes.byteLength,
    savedPath: resolvedOutPath,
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

  // TOOL-7: Return PNG as native MCP { type: "image", data, mimeType: "image/png" } content block,
  // NEVER duplicating base64 inside text JSON or structuredContent!
  const imageBase64 = args.includeBase64
    ? Buffer.from(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength).toString('base64')
    : null;

  return { _mcpToolResult: true, data: out, imageBase64 };
}

async function toolPortAnalyze(args = {}, ctx = {}) {
  let source = args.source;
  let filename = args.filename ?? args.filePath ?? 'snippet.js';

  if (typeof source !== 'string') {
    if (typeof args.filePath !== 'string' || !args.filePath.trim()) {
      throw new SandboxError('INVALID_PARAMS', 'gelatin_port_analyze requires "source" string or "filePath"');
    }
    const { resolved, stat } = await resolveSandboxedReadFilePath(args.filePath, ctx.root);
    if (stat.size > MCP_LIMITS.maxPayloadBytes) {
      throw new SandboxError(
        'PAYLOAD_TOO_LARGE',
        `Source file (${stat.size} bytes) exceeds sandbox limit (${MCP_LIMITS.maxPayloadBytes} bytes)`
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
 * Best-effort JSON-RPC "id" extractor from the start of an oversized raw payload
 * so callers receive ONE correlated error instead of hanging on `id: null` (TOOL-8).
 */
function extractJsonRpcIdFromPrefix(prefix) {
  if (typeof prefix !== 'string' || prefix.length === 0) return null;
  const slice = prefix.slice(0, 4096);
  const m = /"id"\s*:\s*(?:(-?\d+(?:\.\d+)?)|"((?:[^"\\]|\\.)*)"|null)/.exec(slice);
  if (!m) return null;
  if (m[1] !== undefined) {
    const n = Number(m[1]);
    return Number.isFinite(n) ? n : null;
  }
  if (m[2] !== undefined) {
    try {
      return JSON.parse(`"${m[2]}"`);
    } catch {
      return m[2];
    }
  }
  return null;
}

/**
 * Handle a single MCP JSON-RPC 2.0 request (object or raw JSON string).
 * Returns a JSON-RPC response object, or `null` for notifications (no `id`).
 */
export async function handleMcpRequest(rawReq, opts = {}) {
  const sandboxRoot = resolveSandboxRoot(opts.root);
  const maxBytes = opts.maxPayloadBytes ?? MCP_LIMITS.maxPayloadBytes;

  let req = rawReq;
  if (typeof rawReq === 'string') {
    const bytes = Buffer.byteLength(rawReq, 'utf8');
    if (bytes > maxBytes) {
      const id = extractJsonRpcIdFromPrefix(rawReq);
      return jsonRpcError(id, -32600, `Payload size (${bytes} bytes) exceeds 2 MB sandbox limit`);
    }
    try {
      req = JSON.parse(rawReq);
    } catch (err) {
      return jsonRpcError(null, -32700, `Parse error: ${err?.message ?? String(err)}`);
    }
  } else if (req && typeof req === 'object') {
    const bytes = estimatePayloadBytes(req);
    if (bytes > maxBytes) {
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
      if (!TOOL_BY_NAME.has(toolName)) {
        return jsonRpcError(id, -32601, `Unknown tool "${toolName}"`);
      }

      try {
        validateToolArguments(toolName, toolArgs);

        const ctx = { root: sandboxRoot };
        let res;
        switch (toolName) {
          case 'gelatin_capabilities':
            res = await toolCapabilities();
            break;
          case 'gelatin_lint':
            res = await toolLint(toolArgs);
            break;
          case 'gelatin_plan_patch':
            res = await toolPlanPatch(toolArgs);
            break;
          case 'gelatin_apply_patch':
            res = await toolApplyPatch(toolArgs);
            break;
          case 'gelatin_render_still':
            res = await toolRenderStill(toolArgs, ctx);
            break;
          case 'gelatin_port_analyze':
            res = await toolPortAnalyze(toolArgs, ctx);
            break;
        }

        if (res && res._mcpToolResult) {
          const content = [{ type: 'text', text: JSON.stringify(res.data, null, 2) }];
          if (res.imageBase64) {
            content.push({ type: 'image', data: res.imageBase64, mimeType: 'image/png' });
          }
          return jsonRpcOk(id, {
            content,
            structuredContent: res.data,
            isError: false,
          });
        }

        return jsonRpcOk(id, {
          content: [{ type: 'text', text: JSON.stringify(res, null, 2) }],
          structuredContent: res,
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
  const sandboxRoot = resolveSandboxRoot(opts.root);

  let buffer = Buffer.alloc(0);
  let framingMode = 'ndjson'; // flips to 'lsp' if Content-Length headers are seen
  let discardingLine = false;
  let discardingLspBytes = 0;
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
      .then(() => handleMcpRequest(rawJson, { root: sandboxRoot, maxPayloadBytes: maxBytes }))
      .then((resp) => writeResponse(resp))
      .catch((err) => {
        writeResponse(jsonRpcError(null, -32603, err?.message ?? String(err)));
      });
  };

  const enqueueImmediateError = (resp) => {
    queue = queue.then(() => writeResponse(resp));
  };

  const drainBuffer = () => {
    while (buffer.length > 0) {
      if (discardingLspBytes > 0) {
        if (buffer.length <= discardingLspBytes) {
          discardingLspBytes -= buffer.length;
          buffer = Buffer.alloc(0);
          break;
        }
        buffer = buffer.subarray(discardingLspBytes);
        discardingLspBytes = 0;
      }

      if (discardingLine) {
        const nlIdx = buffer.indexOf(0x0a);
        if (nlIdx === -1) {
          buffer = Buffer.alloc(0);
          break;
        }
        buffer = buffer.subarray(nlIdx + 1);
        discardingLine = false;
        continue;
      }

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
            enqueueImmediateError(jsonRpcError(null, -32600, 'Malformed MCP header'));
          }
          break;
        }
        const headerStr = buffer.subarray(0, headerEnd).toString('ascii');
        const m = /Content-Length:\s*(\d+)/i.exec(headerStr);
        if (!m) {
          buffer = buffer.subarray(headerEnd + sepLen);
          enqueueImmediateError(jsonRpcError(null, -32600, 'Missing Content-Length value'));
          continue;
        }
        const bodyLen = Number(m[1]);
        const bodyStart = headerEnd + sepLen;
        if (bodyLen > maxBytes) {
          const avail = buffer.length - bodyStart;
          const prefix = avail > 0 ? buffer.subarray(bodyStart, bodyStart + Math.min(4096, avail)).toString('utf8') : '';
          const reqId = extractJsonRpcIdFromPrefix(prefix);
          enqueueImmediateError(jsonRpcError(reqId, -32600, `Payload (${bodyLen} bytes) exceeds 2 MB sandbox limit`));
          if (avail >= bodyLen) {
            buffer = buffer.subarray(bodyStart + bodyLen);
            continue;
          }
          discardingLspBytes = bodyLen - avail;
          buffer = Buffer.alloc(0);
          break;
        }
        const totalNeeded = bodyStart + bodyLen;
        if (buffer.length < totalNeeded) break;
        const body = buffer.subarray(bodyStart, totalNeeded).toString('utf8');
        buffer = buffer.subarray(totalNeeded);
        enqueueMessage(body);
        continue;
      }

      // Newline-delimited JSON framing
      const nlIdx = buffer.indexOf(0x0a);
      if (nlIdx === -1) {
        if (buffer.length > maxBytes) {
          const reqId = extractJsonRpcIdFromPrefix(buffer.subarray(0, Math.min(4096, buffer.length)).toString('utf8'));
          enqueueImmediateError(jsonRpcError(reqId, -32600, 'Payload exceeds 2 MB sandbox limit'));
          buffer = Buffer.alloc(0);
          discardingLine = true;
        }
        break;
      }
      const lineBuf = buffer.subarray(0, nlIdx);
      buffer = buffer.subarray(nlIdx + 1);
      if (lineBuf.length > maxBytes) {
        const reqId = extractJsonRpcIdFromPrefix(lineBuf.subarray(0, Math.min(4096, lineBuf.length)).toString('utf8'));
        enqueueImmediateError(jsonRpcError(reqId, -32600, `Payload (${lineBuf.length} bytes) exceeds 2 MB sandbox limit`));
        continue;
      }
      const line = lineBuf.toString('utf8').trim();
      if (line.length > 0) enqueueMessage(line);
    }
  };

  const onData = (chunk) => {
    const bufChunk = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);

    // Fast-path while already discarding the tail of an oversized NDJSON line
    if (discardingLine) {
      const nlIdx = bufChunk.indexOf(0x0a);
      if (nlIdx === -1) return;
      discardingLine = false;
      const tail = bufChunk.subarray(nlIdx + 1);
      if (tail.length > 0) {
        buffer = tail;
        drainBuffer();
      }
      return;
    }

    // Fast-path while already discarding the tail of an oversized LSP body
    if (discardingLspBytes > 0) {
      if (bufChunk.length <= discardingLspBytes) {
        discardingLspBytes -= bufChunk.length;
        return;
      }
      const tail = bufChunk.subarray(discardingLspBytes);
      discardingLspBytes = 0;
      buffer = tail;
      drainBuffer();
      return;
    }

    // If appending would exceed maxBytes and current pending line has no newline yet, reject ONCE with extracted id
    if (buffer.length + bufChunk.length > maxBytes) {
      const existingNl = buffer.indexOf(0x0a);
      const chunkNl = bufChunk.indexOf(0x0a);
      if (existingNl === -1 && (chunkNl === -1 || buffer.length + chunkNl > maxBytes)) {
        const headPreview = (buffer.length > 0 ? buffer : bufChunk).subarray(0, 32).toString('ascii');
        if (!/^Content-Length:/i.test(headPreview)) {
          const prefixBuf = buffer.length >= 4096
            ? buffer.subarray(0, 4096)
            : Buffer.concat([buffer, bufChunk.subarray(0, Math.min(4096 - buffer.length, bufChunk.length))]);
          const reqId = extractJsonRpcIdFromPrefix(prefixBuf.toString('utf8'));
          enqueueImmediateError(jsonRpcError(reqId, -32600, 'Payload exceeds 2 MB sandbox limit'));
          buffer = Buffer.alloc(0);
          if (chunkNl === -1) {
            discardingLine = true;
            return;
          }
          const tail = bufChunk.subarray(chunkNl + 1);
          if (tail.length > 0) {
            buffer = tail;
            drainBuffer();
          }
          return;
        }
      }
    }

    buffer = buffer.length === 0 ? bufChunk : Buffer.concat([buffer, bufChunk]);
    drainBuffer();
  };

  const onEnd = () => {
    if (discardingLine || discardingLspBytes > 0) {
      buffer = Buffer.alloc(0);
      return;
    }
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
