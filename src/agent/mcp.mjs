// @gelatin/engine/agent/mcp — offline MCP server (JSON-RPC 2.0 over stdio).
//
// Requests are untrusted: their size, nesting, number of parts and estimated work are limited, arguments are checked
// against each tool's schema, and files are only written as .png inside the root folder.

import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { CONSTRAINT_RULES } from '../constraints/index.mjs';
import { didYouMean, encodePNG, ENVIRONMENT_PRESETS, MAX_CLUSTER_LIGHTS } from '../core/index.mjs';
import { CANONICAL_GENERATORS, GENERATOR_LIMITS } from '../ir/generators.mjs';
import { applyPatch, IR_PATCH_OPS, IR_SCHEMA, isIRDocument, materializeIRToScene, planPatch } from '../ir/index.mjs';
import { environmentProblems } from '../ir/material.mjs';
import { isDrawable, meshProblems } from '../ir/mesh-check.mjs';
import { cameraProblems } from '../ir/scene.mjs';
import { isObject } from '../ir/util.mjs';
import { AOV_HOTKEY_MODES } from '../viewer/camera.mjs';
import { analyzeCoverage, renderSoftware } from '../viewer/software.mjs';
import { isWasmLoaded, WASM_ABI_VERSION } from '../wasm/index.mjs';
import { lintScene } from './linter.mjs';

const MCP_PROTOCOL_VERSION = '2024-11-05';
const MCP_SERVER_INFO = Object.freeze({
  name: 'gelatin4-mcp',
  version: '4.0.0',
});

export const MCP_LIMITS = Object.freeze({
  maxPayloadBytes: 2 * 1024 * 1024,
  maxJsonDepth: 16,
  maxParts: 512,
  maxRenderDim: 1024,
  /** Problems listed in one answer. The rest are counted in `truncated`. */
  maxListed: 100,
  /** Estimated work of one request, in microseconds. The server answers one request at a time, so a long one blocks it. */
  maxWork: 10_000_000,
});

const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47];
const KERNEL_DIR = fileURLToPath(new URL('../../dist/kernels', import.meta.url));

class SandboxError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'SandboxError';
    this.sandboxCode = code;
  }
}

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------
/** Throws on deep nesting and on keys that could change object prototypes. */
export function validateUntrustedValue(value) {
  const maxDepth = MCP_LIMITS.maxJsonDepth;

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

const TRIANGLE_COST = 3; // microseconds to check and draw one triangle
const countTriangles = (o) => (o?.mesh?.indices?.length ?? 0) / 3;

function refuseWork(work, advice) {
  if (work <= MCP_LIMITS.maxWork) return;
  const seconds = (w) => `${(w / 1e6).toFixed(1)}s`;
  throw new SandboxError('WORK_LIMIT_EXCEEDED', `The request would take about ${seconds(work)}, the limit is ${seconds(MCP_LIMITS.maxWork)}. ${advice}`);
}

/** Documents are estimated by the pipeline itself. Plain scenes bring their meshes, but may repeat them many times. */
function checkSceneWork(scene) {
  const list = (v) => (Array.isArray(v) ? v : []);
  const copies = (layer) => Math.max(1, layer?.count ?? 0, list(layer?.records).length);
  const triangles = list(scene.objects ?? scene.nodes).reduce((sum, o) => sum + countTriangles(o), 0) +
    list(scene.scatterLayers).reduce((sum, layer) => sum + countTriangles(layer) * copies(layer), 0);
  refuseWork(triangles * TRIANGLE_COST, 'Lower the number of triangles or scattered copies.');
}

/** A drawable scene from an IR document or a plain scene. */
export function toScene(doc, buildContext) {
  if (isIRDocument(doc)) return materializeIRToScene(doc, buildContext);
  if (!Array.isArray(doc.objects ?? doc.nodes) || (doc.objects ?? doc.nodes).length === 0) {
    throw new TypeError('Expected a scene with a non-empty "objects" array, or an IR document with a "base" map');
  }
  // The renderer trusts its meshes, and an empty picture would look like success.
  for (const [what, list] of [['Object', doc.objects ?? doc.nodes], ['Scatter layer', doc.scatterLayers ?? []]]) {
    if (!Array.isArray(list)) throw new TypeError('"scatterLayers" must be an array');
    list.forEach((o, i) => {
      const broken = meshProblems(o?.mesh).find((p) => !isDrawable([p]));
      if (broken) throw new TypeError(`${what} "${o?.id ?? i}" ${broken.message}. ${broken.fixHint}`);
    });
  }
  return doc;
}

/** Throws when a camera cannot be used, and says why. */
export function checkCamera(camera) {
  const broken = cameraProblems(camera)[0];
  if (broken) throw new SandboxError('INVALID_PARAMS', `${broken.message} ${broken.fixHint}`);
}

// ---------------------------------------------------------------------------
// Files: only .png, only inside the root folder
// ---------------------------------------------------------------------------
function resolveSandboxRoot(rootDir) {
  const abs = path.resolve(rootDir ?? process.cwd());
  try {
    return fsSync.realpathSync.native(abs); // like fs.realpath() below; the other one keeps short Windows names such as RUNNER~1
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
  // The root may be given by another name than its real one, and a full path in it then starts with that name.
  const given = path.resolve(sandboxRoot ?? process.cwd());
  const candidate = path.resolve(rootReal, path.isAbsolute(userPath) && isInsideSandbox(given, userPath) ? path.relative(given, userPath) : userPath);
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

  if (path.relative(rootReal, candidate).split(path.sep).some((part) => Buffer.byteLength(part) > 255)) {
    throw new SandboxError('INVALID_PATH', 'outPath has a name longer than 255 bytes');
  }

  // On Windows "notes.txt:x.png" is a hidden stream of notes.txt, names such as NUL.png are devices, and some signs
  // are not allowed. A folder whose name ends in a dot or a space can be made, but hardly ever opened or deleted again.
  if (process.platform === 'win32' && path.relative(rootReal, candidate).split(path.sep).some((part) => /[<>:"|?*\x01-\x1f]|[. ]$|^(con|prn|aux|nul|conin\$|conout\$|com[\d¹²³]|lpt[\d¹²³]) *(\.|$)/i.test(part))) {
    throw new SandboxError('INVALID_PATH', `outPath "${userPath}" is not a regular file name on Windows. Use letters, digits, "-" and "_"`);
  }

  // A parent folder may be a link that leads out of the root.
  const ancestorReal = await resolveExistingAncestorRealpath(path.dirname(candidate));
  if (!isInsideSandbox(rootReal, ancestorReal)) {
    throw new SandboxError(
      'PATH_OUTSIDE_SANDBOX',
      `outPath "${userPath}" parent directory resolves outside sandbox root via symlink`
    );
  }

  if (!(await fs.stat(ancestorReal)).isDirectory()) {
    throw new SandboxError('INVALID_PATH', `outPath "${userPath}" goes through "${path.basename(ancestorReal)}", which is a file, not a folder`);
  }

  // Only overwrite plain PNG files. A second hard link could belong to a file outside the root.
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
    if (lst.nlink > 1) {
      throw new SandboxError('REFUSED_OVERWRITE', `Refusing to overwrite "${userPath}": the file is linked from another place`);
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

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------
const CAMERA_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    eye: { type: 'array', minItems: 3, maxItems: 3, items: { type: 'number' } },
    target: { type: 'array', minItems: 3, maxItems: 3, items: { type: 'number' } },
    up: { type: 'array', minItems: 3, maxItems: 3, items: { type: 'number' } },
    fovDeg: { type: 'number', minimum: 1, maximum: 179 },
    near: { type: 'number', exclusiveMinimum: 0 },
    far: { type: 'number', exclusiveMinimum: 0 },
  },
};

const BUILD_CONTEXT_SCHEMA = {
  type: 'object',
  description: 'saves: saved entity anchors; the plan lists the ones whose anchor changes.',
  additionalProperties: false,
  properties: { saves: { type: 'array', items: { type: 'object' } } },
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
            renderWidth: { type: 'integer', minimum: 32, maximum: 256 },
            renderHeight: { type: 'integer', minimum: 32, maximum: 256 },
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
        patch: { type: 'object', description: `Patch with optional baseRevision and op or ops[]. Operations: ${IR_PATCH_OPS.join(', ')}. Example: { op: "set_param", target: "door", pos: [1, 0, 2], params: { width: 0.9 } }.` },
        includeFull: { type: 'boolean', description: 'Include full candidateIR in response (default false).' },
        buildContext: BUILD_CONTEXT_SCHEMA,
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
        buildContext: BUILD_CONTEXT_SCHEMA,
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
]);

const TOOL_BY_NAME = new Map(MCP_TOOLS.map((t) => [t.name, t]));

/** Enough of JSON Schema for the tools above. */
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
        if (!Object.hasOwn(props, k)) {
          throw new SandboxError(
            'INVALID_PARAMS',
            `Unknown argument "${pathLabel}.${k}".${didYouMean(k, allowed)} Allowed: ${allowed.length > 0 ? allowed.join(', ') : '(none)'}`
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
    constraints: Object.keys(CONSTRAINT_RULES),
    patchOps: [...IR_PATCH_OPS],
    geometryGenerators: [...CANONICAL_GENERATORS],
    aovModes: [...AOV_HOTKEY_MODES],
    environmentPresets: Object.keys(ENVIRONMENT_PRESETS),
    generatorLimits: { ...GENERATOR_LIMITS },
    sandboxLimits: { ...MCP_LIMITS },
  };
}

/** The document or scene a tool works on. */
function targetOf(args, tool) {
  const target = args.scene ?? args.ir;
  if (!isObject(target)) throw new SandboxError('INVALID_PARAMS', `${tool} requires a "scene" or "ir" object`);
  if (args.scene !== undefined && args.ir !== undefined) throw new SandboxError('INVALID_PARAMS', `${tool} takes "scene" or "ir", not both`);
  enforcePartLimit(target);
  if (!isIRDocument(target)) checkSceneWork(target);
  return target;
}

export const coverageSummary = ({ sceneCoveragePercent, backgroundPercent, objects }) => ({
  sceneCoveragePercent,
  backgroundPercent,
  objects: objects.slice(0, 32).map(({ id, percent, occluded, tiny, clipped }) => ({ id, percent, occluded, tiny, clipped })),
});

const RANK = { error: 0, warn: 1, hint: 2 };
/** The most important problems of a long list: those a patch brings before those that were there, errors before hints. */
function worstOf(list) {
  if (list.length <= MCP_LIMITS.maxListed) return { listed: list };
  const order = (p) => (p.preExisting ? 3 : 0) + (RANK[p.severity] ?? 0);
  return { listed: list.toSorted((a, b) => order(a) - order(b)).slice(0, MCP_LIMITS.maxListed), truncated: list.length - MCP_LIMITS.maxListed };
}

function toolLint(args) {
  const target = targetOf(args, 'gelatin_lint');
  const { coverage, ...result } = lintScene(target, { ...args.opts, buildContext: { maxWork: MCP_LIMITS.maxWork } });
  const { listed: diagnostics, truncated } = worstOf(result.diagnostics);
  return { ...result, diagnostics, truncated, coverage: coverage && coverageSummary(coverage) };
}

/** What a plan says, without the documents themselves. */
export function planSummary(plan) {
  const { candidateIR, inversePatch, resolvedScene, ...summary } = plan;
  const { listed: conflicts, truncated } = worstOf(plan.conflicts);
  return { status: plan.ok ? 'ok' : 'error', ...summary, conflicts, truncated };
}

const patchContext = (args) => ({ ...args.buildContext, maxWork: MCP_LIMITS.maxWork });

function toolPlanPatch(args) {
  enforcePartLimit(args.ir);
  const plan = planPatch(args.ir, args.patch, patchContext(args));
  return { ...planSummary(plan), ...(args.includeFull ? { candidateIR: plan.candidateIR, inversePatch: plan.inversePatch } : {}) };
}

function toolApplyPatch(args) {
  enforcePartLimit(args.ir);
  const { ir, inversePatch, plan } = applyPatch(args.ir, args.patch, patchContext(args));
  const { status, ok, conflicts, remediations, truncated, ...impact } = planSummary(plan);
  return { status, ok, ir, inversePatch, conflicts: ok ? [] : conflicts, truncated: ok ? undefined : truncated, remediations, impact };
}

function checkEnvironmentArg(env) {
  const [wrong] = environmentProblems(env);
  if (wrong) throw new SandboxError('INVALID_PARAMS', wrong.message);
}

// Microseconds per pixel for the sky and tone mapping, and for each time a surface is shaded over it.
const PIXEL_COST = 2.5;
const SHADE_COST = 1.5;

async function toolRenderStill(args, { root }) {
  const { width = 320, height = 240, aov = 'beauty', environment } = args;
  const target = targetOf(args, 'gelatin_render_still');
  checkEnvironmentArg(environment);
  checkCamera(args.camera ?? target.camera ?? target.meta?.camera);
  // A refused path must not cost a drawing, nor touch the disk.
  const savedPath = args.outPath === undefined ? null : await resolveSandboxedWritePngPath(args.outPath, root);

  const scene = toScene(target, { maxWork: MCP_LIMITS.maxWork });
  const camera = args.camera ?? scene.camera ?? null;
  // Surfaces that cover each other are all shaded, so a tiny drawing tells what the real one will cost.
  const probe = renderSoftware(scene, camera, { width: 32, height: Math.max(8, Math.round((32 * height) / width)), aov, environment });
  const layers = probe.stats.pixelsShaded / (probe.width * probe.height);
  refuseWork(width * height * (PIXEL_COST + SHADE_COST * layers), `About ${layers.toFixed(0)} surfaces cover each pixel. Lower width and height, or draw fewer objects.`);

  const image = renderSoftware(scene, camera, { width, height, aov, environment });
  const png = encodePNG(image.rgba, image.width, image.height);
  if (savedPath) {
    await fs.mkdir(path.dirname(savedPath), { recursive: true });
    await fs.writeFile(savedPath, png);
  }
  const { trianglesSubmitted, trianglesRasterized, renderTimeMs } = image.stats;
  return {
    data: {
      status: 'ok',
      width: image.width,
      height: image.height,
      aov,
      pngBytes: png.byteLength,
      savedPath,
      stats: { trianglesSubmitted, trianglesRasterized, renderTimeMs: Number(renderTimeMs.toFixed(2)) },
      coverage: coverageSummary(analyzeCoverage(image.pickIds, image.idMap, { width: image.width, height: image.height })),
      conflicts: scene.conflicts ?? [],
    },
    // Sent once, as an image block, and never inside the JSON text.
    imageBase64: args.includeBase64 ? Buffer.from(png).toString('base64') : null,
  };
}

const TOOLS = {
  gelatin_capabilities: async () => ({ data: await toolCapabilities() }),
  gelatin_lint: (args) => ({ data: toolLint(args) }),
  gelatin_plan_patch: (args) => ({ data: toolPlanPatch(args) }),
  gelatin_apply_patch: (args) => ({ data: toolApplyPatch(args) }),
  gelatin_render_still: toolRenderStill,
};

// ---------------------------------------------------------------------------
// JSON-RPC
// ---------------------------------------------------------------------------
const jsonRpcOk = (id, result) => ({ jsonrpc: '2.0', id, result });
const jsonRpcError = (id, code, message, data) => ({ jsonrpc: '2.0', id: id ?? null, error: { code, message, ...(data ? { data } : {}) } });

const tooLarge = (id, bytes, maxBytes) =>
  jsonRpcError(id, -32600, `The request has ${bytes} bytes, the limit is ${maxBytes}. Send a smaller document.`, { sandboxCode: 'PAYLOAD_TOO_LARGE' });

/**
 * Finds the id of a request that is too large to parse, so that the caller still gets an answer it can match. It reads
 * bytes as they come and keeps nothing else; an "id" inside params is at a deeper level and does not count.
 */
function createIdScanner() {
  const MAX_TOKEN = 1024;
  let depth = 0;
  let inString = false;
  let escaped = false;
  let isValue = false; // after a colon of the outermost object
  let token = [];
  let key = null;
  let id = null;
  const parsed = () => {
    try {
      return JSON.parse(Buffer.from(token).toString('utf8'));
    } catch {
      return null;
    }
  };
  const endValue = () => {
    const value = key === 'id' && token.length > 0 ? parsed() : null;
    if (typeof value === 'string' || typeof value === 'number') id = value;
    token = [];
  };
  return {
    push(bytes) {
      for (const byte of bytes) {
        const keep = depth === 1 && token.length < MAX_TOKEN;
        if (inString) {
          if (keep) token.push(byte);
          if (escaped) escaped = false;
          else if (byte === 0x5c) escaped = true;
          else if (byte === 0x22) inString = false;
          continue;
        }
        switch (byte) {
          case 0x22: // "
            inString = true;
            if (keep) token.push(byte);
            break;
          case 0x7b: case 0x5b: // { [
            depth++;
            if (depth === 1) token = [];
            break;
          case 0x7d: case 0x5d: // } ]
            if (depth === 1 && isValue) endValue();
            depth--;
            break;
          case 0x3a: // :
            if (depth !== 1) break;
            key = parsed();
            token = [];
            isValue = true;
            break;
          case 0x2c: // ,
            if (depth !== 1) break;
            endValue();
            isValue = false;
            break;
          default:
            if (keep && byte > 0x20) token.push(byte);
        }
      }
    },
    get id() { return id; },
  };
}

/**
 * Answer one JSON-RPC request, given as an object or as JSON text. Returns null for notifications.
 * `root` is the folder images may be written to (default: the current folder).
 */
export async function handleMcpRequest(rawReq, opts = {}) {
  const maxBytes = opts.maxPayloadBytes ?? MCP_LIMITS.maxPayloadBytes;
  let req = rawReq;
  if (typeof rawReq === 'string') {
    const bytes = Buffer.from(rawReq, 'utf8');
    if (bytes.length > maxBytes) {
      const scanner = createIdScanner();
      scanner.push(bytes);
      return tooLarge(scanner.id, bytes.length, maxBytes);
    }
    try {
      req = JSON.parse(rawReq);
    } catch (err) {
      return jsonRpcError(null, -32700, `Parse error: ${err.message}`);
    }
  }
  if (!isObject(req)) return jsonRpcError(null, -32600, 'Invalid Request: expected a JSON-RPC 2.0 object');

  const hasId = Object.hasOwn(req, 'id');
  const id = hasId ? req.id : null;
  if (typeof rawReq !== 'string') {
    const bytes = Buffer.byteLength(JSON.stringify(req), 'utf8');
    if (bytes > maxBytes) return tooLarge(id, bytes, maxBytes);
  }
  if (req.jsonrpc !== '2.0' || typeof req.method !== 'string') {
    return jsonRpcError(id, -32600, 'Invalid Request: missing jsonrpc:"2.0" or method');
  }
  try {
    validateUntrustedValue(req);
  } catch (err) {
    return jsonRpcError(id, -32602, err.message, { sandboxCode: err.sandboxCode });
  }

  const { method, params } = req;
  if (!hasId) return null; // a notification; nothing here acts on one
  switch (method) {
    case 'initialize':
      return jsonRpcOk(id, { protocolVersion: MCP_PROTOCOL_VERSION, capabilities: { tools: {} }, serverInfo: MCP_SERVER_INFO });
    case 'ping':
      return jsonRpcOk(id, {});
    case 'tools/list':
      return jsonRpcOk(id, { tools: MCP_TOOLS });
    case 'tools/call':
      return callTool(id, params?.name, params?.arguments ?? {}, { root: opts.root });
    default:
      return jsonRpcError(id, -32601, `Method not found: "${method}"`);
  }
}

async function callTool(id, name, args, context) {
  if (typeof name !== 'string') return jsonRpcError(id, -32602, 'tools/call requires params.name');
  if (!Object.hasOwn(TOOLS, name)) return jsonRpcError(id, -32601, `Unknown tool "${name}".${didYouMean(name, Object.keys(TOOLS))} Tools: ${Object.keys(TOOLS).join(', ')}`);
  try {
    validateSchemaValue(args, TOOL_BY_NAME.get(name).inputSchema, name);
    const { data, imageBase64 } = await TOOLS[name](args, context);
    return jsonRpcOk(id, {
      content: [
        { type: 'text', text: JSON.stringify(data, null, 2) },
        ...(imageBase64 ? [{ type: 'image', data: imageBase64, mimeType: 'image/png' }] : []),
      ],
      structuredContent: data,
      isError: false,
    });
  } catch (err) {
    const sandboxCode = err.sandboxCode ?? (err.code === 'WORK_LIMIT_EXCEEDED' ? err.code : null);
    if (sandboxCode) return jsonRpcError(id, -32602, err.message, { sandboxCode });
    const data = { status: 'error', error: err.message };
    return jsonRpcOk(id, { content: [{ type: 'text', text: JSON.stringify(data) }], structuredContent: data, isError: true });
  }
}

// ---------------------------------------------------------------------------
// stdio
// ---------------------------------------------------------------------------
const MAX_HEADER_BYTES = 8192;

/**
 * Serve requests from stdin, one at a time and in order. A message is one line of JSON, or has a Content-Length header;
 * answers use the form of the last message.
 */
export function startMcpServer(opts = {}) {
  const input = opts.input ?? process.stdin;
  const output = opts.output ?? process.stdout;
  const maxBytes = opts.maxPayloadBytes ?? MCP_LIMITS.maxPayloadBytes;
  const root = path.resolve(opts.root ?? process.cwd());

  let pending = Buffer.alloc(0);
  let skipped = null; // an oversized message being read past: { left, bytes, scanner }; left is Infinity for a line
  let usesHeaders = false;
  let queue = Promise.resolve();

  const reply = (answer) => {
    const withHeader = usesHeaders;
    queue = queue.then(answer).catch((err) => jsonRpcError(null, -32603, err.message)).then((response) => {
      if (!response) return;
      const json = JSON.stringify(response);
      output.write(withHeader ? `Content-Length: ${Buffer.byteLength(json, 'utf8')}\r\n\r\n${json}` : `${json}\n`);
    });
  };
  const handle = (bytes) => {
    const text = bytes.toString('utf8').trim();
    if (text) reply(() => handleMcpRequest(text, { root, maxPayloadBytes: maxBytes }));
  };
  const skip = (left) => {
    skipped = { left, bytes: 0, scanner: createIdScanner() };
    return true;
  };
  const endSkipping = () => {
    const { bytes, scanner } = skipped;
    skipped = null;
    reply(() => tooLarge(scanner.id, bytes, maxBytes));
  };

  /** Take one message, or part of an oversized one, from `pending`. Returns false when more input is needed. */
  const step = () => {
    if (skipped) {
      const end = skipped.left === Infinity ? pending.indexOf(0x0a) : pending.length >= skipped.left ? skipped.left : -1;
      const part = end === -1 ? pending : pending.subarray(0, end);
      skipped.scanner.push(part);
      skipped.bytes += part.length;
      skipped.left -= part.length;
      pending = pending.subarray(part.length);
      if (end === -1) return false;
      endSkipping();
      return true;
    }
    const start = pending.findIndex((byte) => byte > 0x20);
    pending = pending.subarray(start === -1 ? pending.length : start);
    if (pending.length === 0) return false;

    if (pending[0] === 0x43 || pending[0] === 0x63) { // "C" of Content-Length; JSON cannot start with it
      usesHeaders = true;
      const at = ['\r\n\r\n', '\n\n'].map((end) => [pending.indexOf(end), end.length]).find(([index]) => index !== -1);
      if (!at) {
        if (pending.length <= MAX_HEADER_BYTES) return false;
        pending = Buffer.alloc(0);
        reply(() => jsonRpcError(null, -32600, 'Malformed message header'));
        return false;
      }
      const length = /^content-length:\s*(\d+)\s*$/im.exec(pending.subarray(0, at[0]).toString('latin1'))?.[1];
      const body = pending.subarray(at[0] + at[1]);
      if (length === undefined) {
        pending = body;
        reply(() => jsonRpcError(null, -32600, 'Missing Content-Length value'));
        return true;
      }
      if (Number(length) > maxBytes) {
        pending = body;
        return skip(Number(length));
      }
      if (body.length < Number(length)) return false;
      pending = body.subarray(Number(length));
      handle(body.subarray(0, Number(length)));
      return true;
    }

    usesHeaders = false;
    const end = pending.indexOf(0x0a);
    if ((end === -1 ? pending.length : end) > maxBytes) return skip(Infinity);
    if (end === -1) return false;
    const line = pending.subarray(0, end);
    pending = pending.subarray(end + 1);
    handle(line);
    return true;
  };

  const onData = (chunk) => {
    pending = Buffer.concat([pending, Buffer.from(chunk)]);
    while (step());
  };
  const onEnd = () => {
    if (skipped) endSkipping();
    else if (!usesHeaders) handle(pending); // the last line may lack a line break
    pending = Buffer.alloc(0);
  };
  input.on('data', onData);
  input.on('end', onEnd);
  input.resume?.();

  return {
    stop() {
      input.off('data', onData);
      input.off('end', onEnd);
    },
    flush: () => queue,
  };
}
