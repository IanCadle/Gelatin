// @gelatin/engine/agent/mcp — offline MCP server (JSON-RPC 2.0 over stdio).
//
// Requests are untrusted: their size, nesting, number of parts and estimated work are limited, arguments are checked
// against each tool's schema, and files are only written as .png inside the root folder.

import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { CONSTRAINT_RULES } from '../constraints/index.mjs';
import { didYouMean, encodePNG, entryTransform, ENVIRONMENT_PRESETS, MAX_CLUSTER_LIGHTS, normalizeEnvironment, wornMaterial } from '../core/index.mjs';
import { CANONICAL_GENERATORS, GENERATOR_LIMITS } from '../ir/generators.mjs';
import { applyPatch, IR_PATCH_OPS, IR_SCHEMA, isIRDocument, materializeIRToScene, planPatch } from '../ir/index.mjs';
import { environmentProblems } from '../ir/material.mjs';
import { isDrawable, meshProblems } from '../ir/mesh-check.mjs';
import { cameraProblems } from '../ir/scene.mjs';
import { isObject } from '../ir/util.mjs';
import { AOV_HOTKEY_MODES } from '../viewer/camera.mjs';
import { BACKEND_SUPPORT, isFilled, supports } from '../viewer/fallback.mjs';
import { analyzeCoverage, renderSoftware } from '../viewer/software.mjs';
import { isWasmLoaded, WASM_ABI_VERSION } from '../wasm/index.mjs';
import { lintScene, packJsonScatterLayers } from './linter.mjs';

const MCP_PROTOCOL_VERSION = '2025-11-25';
const SUPPORTED_PROTOCOL_VERSIONS = Object.freeze([
  '2024-11-05',
  '2025-03-26',
  '2025-06-18',
  '2025-11-25',
  '2026-07-28',
]);
const PACKAGE_JSON_PATH = fileURLToPath(new URL('../../package.json', import.meta.url));
let cachedPackageVersion = null;
function getPackageVersion() {
  if (cachedPackageVersion !== null) return cachedPackageVersion;
  try {
    const pkg = JSON.parse(fsSync.readFileSync(PACKAGE_JSON_PATH, 'utf8'));
    if (typeof pkg?.version === 'string' && pkg.version.length > 0) {
      cachedPackageVersion = pkg.version;
      return cachedPackageVersion;
    }
  } catch { /* fallback below when package.json is unavailable in bundled contexts */ }
  cachedPackageVersion = '1.1.0';
  return cachedPackageVersion;
}

/** Escape JSON for safe inline injection inside `<script type="module">` (blocks `</script>`, `<!--`, U+2028/U+2029). */
export function serializeInlineScriptJson(value) {
  return JSON.stringify(value)
    .replace(/</g, '\\u003c')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

export const MCP_LIMITS = Object.freeze({
  maxPayloadBytes: 2 * 1024 * 1024,
  maxJsonDepth: 16,
  maxParts: 512,
  /** Messages in one JSON-RPC batch. Their answers are kept until the last one is ready, and each may hold an image. */
  maxBatch: 64,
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
  const objs = doc.objects ?? doc.nodes;
  const hasScatter = Array.isArray(doc.scatterLayers) && doc.scatterLayers.length > 0;
  if ((!Array.isArray(objs) || objs.length === 0) && !hasScatter) {
    throw new TypeError('Expected a scene with a non-empty "objects" array, or an IR document with a "base" map');
  }
  // The renderer trusts its meshes, and an empty picture would look like success.
  for (const [what, list] of [['Object', objs ?? []], ['Scatter layer', doc.scatterLayers ?? []]]) {
    if (!Array.isArray(list)) throw new TypeError(`"${what === 'Object' ? 'objects' : 'scatterLayers'}" must be an array`);
    list.forEach((o, i) => {
      const broken = meshProblems(o?.mesh).find((p) => !isDrawable([p]));
      if (broken) throw new TypeError(`${what} "${o?.id ?? i}" ${broken.message}. ${broken.fixHint}`);
    });
  }
  return packJsonScatterLayers(doc);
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

function isInsideSandbox(rootReal, targetPath, caseInsensitive = false) {
  const normRoot = path.resolve(rootReal);
  const normTarget = path.resolve(targetPath);
  if (!caseInsensitive) {
    // Compare exact path prefix case-sensitively (`path.win32.relative` lowercases internally and would allow escaping into sibling `../root` on case-sensitive NTFS).
    if (normTarget === normRoot) return true;
    const prefix = normRoot.endsWith(path.sep) ? normRoot : normRoot + path.sep;
    return normTarget.startsWith(prefix);
  }
  const rel = path.relative(normRoot.toLowerCase(), normTarget.toLowerCase());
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
  let mappedPath = userPath;
  if (path.isAbsolute(userPath)) {
    if (isInsideSandbox(given, userPath, false)) {
      mappedPath = path.relative(given, userPath);
    } else if (process.platform === 'win32' && isInsideSandbox(given, userPath, true)) {
      // Allow case-only alias differences on Windows only when the real existing ancestor still resolves inside rootReal case-sensitively.
      const userAncestorReal = await resolveExistingAncestorRealpath(path.dirname(path.resolve(userPath)));
      if (isInsideSandbox(rootReal, userAncestorReal, false)) {
        mappedPath = path.relative(given, userPath);
      }
    }
  }
  const candidate = path.resolve(rootReal, mappedPath);
  if (!isInsideSandbox(rootReal, candidate, false) || candidate === rootReal) {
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

/** Write PNG bytes atomically via a sibling temp file + rename, cleaning up the temp file on failure. */
async function writePngAtomic(savedPath, png) {
  const dir = path.dirname(savedPath);
  await fs.mkdir(dir, { recursive: true });
  const base = path.basename(savedPath);
  const tmpPath = path.join(dir, `.${base}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`);
  try {
    await fs.writeFile(tmpPath, png);
    await fs.rename(tmpPath, savedPath);
  } catch (err) {
    try {
      await fs.unlink(tmpPath);
    } catch { /* temp file may not have been created or was already removed */ }
    throw err;
  }
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------
const VEC3_SCHEMA = { type: 'array', minItems: 3, maxItems: 3, items: { type: 'number' } };
const POINT_SCHEMA = { type: 'array', minItems: 2, maxItems: 3, items: { type: 'number' } };

// A failed call (isError) carries `{ status: 'error', error }`, so every outputSchema accepts that shape too.
const ERROR_RESULT = { required: ['status', 'error'], properties: { status: { const: 'error' } } };
function withErrorResult(tool) {
  const { required, properties, ...rest } = tool.outputSchema;
  return {
    ...tool,
    outputSchema: {
      ...rest,
      properties: {
        ...properties,
        error: { type: 'string', description: 'Why the call failed; present only on isError results.' },
        sandboxCode: { type: 'string', description: 'Machine-readable refusal code when a sandbox or input guard triggered.' },
      },
      anyOf: [{ required }, ERROR_RESULT],
    },
  };
}

const CAMERA_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    eye: VEC3_SCHEMA,
    target: VEC3_SCHEMA,
    up: VEC3_SCHEMA,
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
    description: 'Return compact 1-screen Gelatin superpower index, active WASM/GPU limits, and sandbox caps.',
    annotations: {
      title: 'Gelatin Capabilities',
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
    inputSchema: {
      type: 'object',
      properties: {},
      additionalProperties: false,
    },
    outputSchema: {
      type: 'object',
      required: ['engine', 'version', 'schema', 'protocolVersion', 'supportedProtocolVersions', 'backends', 'constraints', 'patchOps', 'geometryGenerators', 'aovModes', 'environmentPresets', 'sandboxLimits'],
      properties: {
        engine: { type: 'string' },
        version: { type: 'string' },
        schema: { type: 'string' },
        protocolVersion: { type: 'string' },
        supportedProtocolVersions: { type: 'array', items: { type: 'string' } },
        superpowers: { type: 'array', items: { type: 'string' } },
        backends: { type: 'array', items: { type: 'string' } },
        gpuBaseline: { type: 'object' },
        wasm: { type: 'object' },
        constraints: { type: 'array', items: { type: 'string' } },
        patchOps: { type: 'array', items: { type: 'string' } },
        geometryGenerators: { type: 'array', items: { type: 'string' } },
        aovModes: { type: 'array', items: { type: 'string' } },
        environmentPresets: { type: 'array', items: { type: 'string' } },
        generatorLimits: { type: 'object' },
        sandboxLimits: { type: 'object' },
      },
    },
  },
  {
    name: 'gelatin_lint',
    description: 'Run automatic physical, spatial, optical, framing, and static-field lint checks on a Gelatin scene or IR JSON.',
    annotations: {
      title: 'Lint Gelatin Scene',
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        scene: { type: 'object', description: 'Runtime Gelatin scene object or IR document.' },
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
    outputSchema: {
      type: 'object',
      required: ['status', 'summary', 'diagnostics'],
      properties: {
        status: { type: 'string', enum: ['ok', 'warn', 'error'] },
        summary: { type: 'object' },
        diagnostics: { type: 'array', items: { type: 'object' } },
        truncated: { type: ['integer', 'null'] },
        coverage: { type: ['object', 'null'] },
      },
    },
  },
  {
    name: 'gelatin_plan_patch',
    description: 'Dry-run 4-layer IR patch impact analysis (blast radius, pin conflict detection, and actionable remediations).',
    annotations: {
      title: 'Plan IR Patch',
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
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
    outputSchema: {
      type: 'object',
      required: ['status', 'ok', 'baseRevision', 'nextRevision', 'beforeHash', 'afterHash', 'geometryRebuilt', 'geometryUnchanged', 'materialsUpdated', 'collisionRebuilt', 'savesAffected', 'conflicts', 'remediations'],
      properties: {
        status: { type: 'string', enum: ['ok', 'error'] },
        ok: { type: 'boolean' },
        baseRevision: { type: 'integer' },
        nextRevision: { type: 'integer' },
        beforeHash: { type: 'string' },
        afterHash: { type: 'string' },
        geometryRebuilt: { type: 'array', items: { type: 'string' } },
        geometryUnchanged: { type: 'array', items: { type: 'string' } },
        materialsUpdated: { type: 'array', items: { type: 'string' } },
        collisionRebuilt: { type: 'array', items: { type: 'string' } },
        savesAffected: { type: 'array', items: { type: 'string' } },
        conflicts: { type: 'array', items: { type: 'object' } },
        truncated: { type: ['integer', 'null'] },
        remediations: { type: 'array', items: { type: 'object' } },
        candidateIR: { type: ['object', 'null'] },
        inversePatch: { type: ['object', 'null'] },
      },
    },
  },
  {
    name: 'gelatin_apply_patch',
    description: 'Atomically apply a reversible patch to a gelatin.ir.v1 document and return updated IR + inversePatch.',
    annotations: {
      title: 'Apply IR Patch',
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: false,
    },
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
    outputSchema: {
      type: 'object',
      required: ['status', 'ok', 'ir', 'inversePatch', 'conflicts', 'remediations', 'impact'],
      properties: {
        status: { type: 'string', enum: ['ok', 'error'] },
        ok: { type: 'boolean' },
        ir: { type: 'object' },
        inversePatch: { type: ['object', 'null'] },
        conflicts: { type: 'array', items: { type: 'object' } },
        truncated: { type: ['integer', 'null'] },
        remediations: { type: 'array', items: { type: 'object' } },
        impact: { type: 'object' },
      },
    },
  },
  {
    name: 'gelatin_render_still',
    description: 'Render deterministic software (default) or headless WebGPU still + AOV + omitted-feature report + semantic coverage + atomic sandboxed PNG save or native MCP image content.',
    annotations: {
      title: 'Render Still Image',
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        scene: { type: 'object', description: 'Gelatin scene object or IR document.' },
        ir: { type: 'object', description: '4-layer gelatin.ir.v1 document.' },
        backend: { type: 'string', enum: ['software', 'webgpu'], default: 'software', description: 'Rendering backend: "software" (zero-GPU default) or "webgpu" (headless Chrome WebGPU).' },
        camera: { ...CAMERA_SCHEMA, description: 'Optional { eye, target, fovDeg, near, far }.' },
        width: { type: 'integer', minimum: 16, maximum: MCP_LIMITS.maxRenderDim, default: 320 },
        height: { type: 'integer', minimum: 16, maximum: MCP_LIMITS.maxRenderDim, default: 240 },
        aov: { type: 'string', enum: [...AOV_HOTKEY_MODES], default: 'beauty' },
        environment: { type: ['string', 'object'] },
        outPath: { type: 'string', description: 'Optional sandboxed .png path to write encoded PNG bytes atomically.' },
        includeBase64: { type: 'boolean', default: false, description: 'When true, returns a native MCP { type: "image", mimeType: "image/png" } content block.' },
      },
    },
    outputSchema: {
      type: 'object',
      required: ['status', 'backend', 'width', 'height', 'aov', 'pngBytes', 'savedPath', 'omittedFeatures', 'conflicts'],
      properties: {
        status: { type: 'string', enum: ['ok', 'error'] },
        backend: { type: 'string', enum: ['software', 'webgpu'] },
        width: { type: 'integer' },
        height: { type: 'integer' },
        aov: { type: 'string' },
        pngBytes: { type: 'integer' },
        savedPath: { type: ['string', 'null'] },
        omittedFeatures: { type: 'array', items: { type: 'string' } },
        stats: { type: 'object' },
        coverage: { type: ['object', 'null'] },
        conflicts: { type: 'array', items: { type: 'object' } },
      },
    },
  },
  {
    name: 'gelatin_check_walkability',
    description: 'Sweep a 3D character capsule over real scene trimesh geometry (doorways, stairs, clutter) between start/goal or waypoints and report reachability, stuck position, blocking objects, and remediations. A 2-number point [x, z] stands on the ground plane y = 0.',
    annotations: {
      title: 'Check 3D Walkability',
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        scene: { type: 'object', description: 'Gelatin scene object or IR document.' },
        ir: { type: 'object', description: '4-layer gelatin.ir.v1 document.' },
        from: { ...POINT_SCHEMA, description: 'Start feet position [x, y, z], or [x, z] on the ground plane y = 0.' },
        to: { ...POINT_SCHEMA, description: 'Goal feet position [x, y, z], or [x, z] on the ground plane y = 0.' },
        waypoints: { type: 'array', items: POINT_SCHEMA, description: 'Optional sequence of waypoints [x, y, z], or [x, z] on the ground plane y = 0.' },
        capsule: {
          type: 'object',
          additionalProperties: false,
          properties: {
            radius: { type: 'number', minimum: 0.05 },
            height: { type: 'number', exclusiveMinimum: 0, description: 'At least 2 * radius + 0.02.' },
            stepHeight: { type: 'number', minimum: 0 },
            maxSlopeDeg: { type: 'number', minimum: 1, maximum: 89 },
          },
        },
        maxSeconds: { type: 'number', exclusiveMinimum: 0, maximum: 120, default: 20 },
        speed: { type: 'number', minimum: 0.05, maximum: 50, default: 3.5 },
        ignore: { type: 'array', items: { type: 'string' }, description: 'Object IDs to ignore during collision.' },
      },
    },
    outputSchema: {
      type: 'object',
      required: ['status', 'ok', 'reached', 'elapsedSeconds', 'stuckAt', 'blockingObjectIds', 'maxPenetration', 'pathSamples', 'remediations', 'distanceRemaining', 'waypointsReached', 'totalWaypoints', 'steppedUpCount'],
      properties: {
        status: { type: 'string', enum: ['ok', 'error'] },
        ok: { type: 'boolean' },
        reached: { type: 'boolean' },
        elapsedSeconds: { type: 'number' },
        stuckAt: { type: ['array', 'null'], items: { type: 'number' } },
        blockingObjectIds: { type: 'array', items: { type: 'string' } },
        maxPenetration: { type: 'number' },
        pathSamples: { type: 'array', items: { type: 'array', items: { type: 'number' } } },
        remediations: { type: 'array', items: { type: 'string' } },
        distanceRemaining: { type: 'number' },
        waypointsReached: { type: 'integer' },
        totalWaypoints: { type: 'integer' },
        steppedUpCount: { type: 'integer' },
      },
    },
  },
  {
    name: 'gelatin_step_sim',
    description: 'Materialize a scene/IR into a deterministic SpatialWorld, step optional character controller, kinematic bodies, and trigger volumes for a fixed duration/tick count, and return final poses, hits, and trigger events.',
    annotations: {
      title: 'Step Spatial Simulation',
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        scene: { type: 'object', description: 'Gelatin scene object or IR document.' },
        ir: { type: 'object', description: '4-layer gelatin.ir.v1 document.' },
        seconds: { type: 'number', exclusiveMinimum: 0, maximum: 30, description: 'Simulation time in seconds (default 1.0 when steps is omitted).' },
        steps: { type: 'integer', minimum: 1, maximum: 1800, description: 'Exact number of fixed simulation ticks.' },
        fixedDt: { type: 'number', exclusiveMinimum: 0, maximum: 0.25, description: 'Fixed tick duration in seconds (default 1/60).' },
        character: {
          type: 'object',
          additionalProperties: false,
          properties: {
            id: { type: 'string' },
            pos: VEC3_SCHEMA,
            radius: { type: 'number', exclusiveMinimum: 0 },
            height: { type: 'number', exclusiveMinimum: 0 },
            stepHeight: { type: 'number', minimum: 0 },
            maxSlopeDeg: { type: 'number', minimum: 0, maximum: 89 },
            gravity: { type: 'number' },
            jumpSpeed: { type: 'number', minimum: 0 },
            ignore: { type: 'array', items: { type: 'string' } },
          },
        },
        wishVel: { ...VEC3_SCHEMA, description: 'Wished character velocity [vx, vy, vz] during stepping.' },
        jump: { type: 'boolean', description: 'Trigger a character jump on the first tick.' },
        actions: {
          type: 'array',
          maxItems: MCP_LIMITS.maxParts * 2,
          items: {
            type: 'object',
            additionalProperties: false,
            properties: {
              atTick: { type: 'integer', minimum: 0 },
              atSecond: { type: 'number', minimum: 0 },
              wishVel: VEC3_SCHEMA,
              jump: { type: 'boolean' },
              bodyId: { type: 'string' },
              pos: VEC3_SCHEMA,
              linVel: VEC3_SCHEMA,
              angVel: VEC3_SCHEMA,
            },
          },
        },
        bodies: {
          type: 'array',
          maxItems: MCP_LIMITS.maxParts,
          items: {
            type: 'object',
            additionalProperties: false,
            properties: {
              id: { type: 'string' },
              type: { type: 'string', enum: ['static', 'kinematic'] },
              shape: { type: 'string', enum: ['box', 'sphere', 'capsule', 'cylinder'] },
              pos: VEC3_SCHEMA,
              rot: VEC3_SCHEMA,
              halfExtents: VEC3_SCHEMA,
              radius: { type: 'number', exclusiveMinimum: 0 },
              halfHeight: { type: 'number', minimum: 0 },
              linVel: VEC3_SCHEMA,
              angVel: VEC3_SCHEMA,
            },
          },
        },
        triggers: {
          type: 'array',
          maxItems: MCP_LIMITS.maxParts,
          items: {
            type: 'object',
            additionalProperties: false,
            properties: {
              id: { type: 'string' },
              shape: { type: 'string', enum: ['box', 'sphere'] },
              pos: VEC3_SCHEMA,
              halfExtents: VEC3_SCHEMA,
              radius: { type: 'number', exclusiveMinimum: 0 },
              includeStatic: { type: 'boolean' },
            },
          },
        },
      },
    },
    outputSchema: {
      type: 'object',
      required: ['status', 'ticks', 'elapsedSeconds', 'fixedDt', 'bodies', 'character', 'triggerEvents'],
      properties: {
        status: { type: 'string', enum: ['ok', 'error'] },
        ticks: { type: 'integer' },
        elapsedSeconds: { type: 'number' },
        fixedDt: { type: 'number' },
        bodies: { type: 'array', items: { type: 'object' } },
        character: { type: ['object', 'null'] },
        triggerEvents: { type: 'array', items: { type: 'object' } },
      },
    },
  },
].map(withErrorResult));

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
  for (const name of ['terrain', 'solid', 'spatial', 'meshlet', 'bvh']) {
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
    version: getPackageVersion(),
    schema: IR_SCHEMA,
    protocolVersion: MCP_PROTOCOL_VERSION,
    supportedProtocolVersions: [...SUPPORTED_PROTOCOL_VERSIONS],
    superpowers: [
      'Unified GPU/CPU Field Compiler (WGSL + GLSL 300 es + JIT CPU JS, static-hoist Texture2DArray)',
      'Mathematical Geometry with automatic curvature/cavityAO/wind/thickness (involuteGear, sdfMesh, text3D, raw)',
      'Spatial + Kinematic Constraint Solver (12 constraints, 15-axis OBB SAT, GJK contact, gear meshing, JPS reachability)',
      '4-Layer Non-Destructive IR (base, layout, connected-component incremental patches, world/socket pins, save anchors)',
      'Baseline WebGPU Cinema Graph -> WebGL 2 -> Zero-GPU Software Rasterizer (AgX, 3-level Bloom, 2-cascade CSM, glass, ocean)',
      '3D Spatial Simulation & Walkability Verification (Trimesh BVH, Character Controller, fixed-step loop, trigger volumes)',
      'Rust/WASM SIMD128 kernels (terrain, solid, spatial, meshlet CLOD, 8-wide CWBVH) with pure-JS fallback',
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

const QUIET = () => {};
const isFeatureSet = (v) => v != null && v !== false && v !== 0 && v !== 'none' && v !== 'solid' && (!Array.isArray(v) || v.length > 0);

/**
 * Derive the sorted list of scene/environment/material features omitted by `backend` using public
 * `BACKEND_SUPPORT` / `supports` / `isFilled` exports from `src/viewer/fallback.mjs`.
 */
function collectOmittedFeatures(backend, scene, environmentOverride) {
  const omitted = new Set();
  const checkInput = (input) => {
    if (!input || typeof input !== 'object') return;
    for (const [name, value] of Object.entries(input)) {
      if (!Object.hasOwn(BACKEND_SUPPORT, name)) continue;
      if (!supports(backend, name) && isFeatureSet(value)) omitted.add(name);
    }
  };
  const envInput = environmentOverride ?? scene.environment;
  const resolvedEnv = normalizeEnvironment(envInput, null, QUIET);
  checkInput(resolvedEnv);
  if (envInput && typeof envInput === 'object') checkInput(envInput);

  const objects = (scene.objects ?? scene.nodes ?? []).filter(Boolean);
  checkInput({
    lights: scene.lights,
    skinning: scene.skins ?? objects.some((o) => Boolean(o.mesh?.joints)),
  });
  for (const o of objects) {
    if (o.mesh?.morphTargets && o.morphWeights?.some?.((w) => w !== 0)) checkInput({ morphWeights: true });
    const topology = o.topology ?? o.mesh?.topology;
    if (!isFilled(topology)) checkInput({ topology });
  }
  const materials = new Set();
  for (const m of scene.materials ?? []) if (m) materials.add(m);
  for (const o of objects) {
    for (const m of [wornMaterial(scene, o)].flat()) if (m) materials.add(m);
  }
  for (const layer of scene.scatterLayers ?? []) {
    if (!layer) continue;
    for (const m of [layer.material ?? wornMaterial(scene, layer)].flat()) if (m) materials.add(m);
  }
  for (const m of materials) {
    const fg = m.fieldGraph, heightAst = fg?.ast?.height;
    const posOff = Boolean(fg && (fg.hasVertexStage || fg.wgslVertex || fg.ast?.positionOffset));
    const sc = Boolean(m.shadowCatcher || m.layer === 'shadow-catcher');
    checkInput(heightAst || posOff || sc ? { ...m, ...(heightAst ? { height: heightAst.op !== 'const' } : null), ...(posOff ? { positionOffset: true } : null), ...(sc ? { shadowCatcher: true } : null) } : m);
  }
  return [...omitted].sort();
}

/** What the renderer reads from a scene. */
const SCENE_FIELDS = ['environment', 'lights', 'materials', 'objects', 'scatterLayers', 'skins', 'giVolumes', 'style', 'decals', 'areaLights', 'scatterSkyMap', 'textures', 'images'];
/** Holders of settings; what is lost inside one is named by the setting. */
const SCENE_PARTS = new Set([...SCENE_FIELDS, 'material', 'mesh']);
const BUFFER_KIND = /^(?:ArrayBuffer|(?:Uint8Clamped|Uint8|Uint16|Uint32|Int8|Int16|Int32|Float32|Float64)Array)$/;

/**
 * A plain scene as JSON for the page that draws it. Buffers become { $bytes: kind, data: base64 }, which the page turns back
 * into the same kind. `lost` gets the names of the settings that JSON cannot hold.
 */
function serializePlainScene(scene, lost) {
  const pack = (value, key, setting) => {
    const kind = Object.prototype.toString.call(value).slice(8, -1);
    if (BUFFER_KIND.test(kind)) {
      const bytes = kind === 'ArrayBuffer' ? Buffer.from(value) : Buffer.from(value.buffer, value.byteOffset, value.byteLength);
      return { $bytes: kind, data: bytes.toString('base64') };
    }
    if (Array.isArray(value)) return value.map((v) => pack(v, key, setting));
    if (kind === 'Object') {
      return Object.fromEntries(Object.entries(value).filter(([k]) => k !== 'userData')
        .map(([k, v]) => [k, pack(v, k, setting ?? (SCENE_PARTS.has(k) ? null : k))]));
    }
    if (value == null || typeof value === 'string' || typeof value === 'boolean' || Number.isFinite(value)) return value;
    // The functions of a field graph are for the software renderer; WebGPU draws with its shader code.
    if (setting !== 'fieldGraph' || typeof value !== 'function') lost.add(setting ?? key);
    return undefined;
  };
  const fields = { ...scene, lights: scene.lights ?? [], materials: scene.materials ?? [], objects: scene.objects ?? scene.nodes ?? [], scatterLayers: scene.scatterLayers ?? [] };
  return Object.fromEntries(SCENE_FIELDS.map((k) => [k, pack(fields[k], k, null)]));
}

/**
 * Build the HTML page served to headless Chrome for WebGPU still rendering (inline JSON escaped against XSS). `lost` gets the
 * names of the settings of a plain scene that cannot be sent to the page.
 */
export function buildChromeRenderHtml({ ir, scene, camera, width, height, aov, environment, lost = new Set() }) {
  const payload = serializeInlineScriptJson({
    ir: ir ?? null,
    plainScene: ir ? null : serializePlainScene(scene, lost),
    camera,
    width,
    height,
    aov,
    environment: environment ?? null,
  });
  return [
    '<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;padding:0;overflow:hidden;background:#000}canvas{display:block}</style></head><body>',
    `<canvas id="c" width="${width}" height="${height}" style="width:${width}px;height:${height}px"></canvas>`,
    '<script type="module">',
    'import { mountViewer } from "/src/index.mjs";',
    'import { materializeIRToScene } from "/src/ir/index.mjs";',
    `const cfg = ${payload};`,
    'const restore = (v) => {',
    '  if (!v || typeof v !== "object") return v;',
    `  if (${BUFFER_KIND}.test(v.$bytes)) {`,
    '    const text = atob(v.data), bytes = new Uint8Array(text.length);',
    '    for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);',
    '    return v.$bytes === "ArrayBuffer" ? bytes.buffer : new globalThis[v.$bytes](bytes.buffer);',
    '  }',
    '  for (const k in v) v[k] = restore(v[k]);',
    '  return v;',
    '};',
    '(async () => {',
    '  try {',
    '    const scene = cfg.ir ? materializeIRToScene(cfg.ir) : restore(cfg.plainScene);',
    '    if (cfg.plainScene) {',
    '      for (const o of [...scene.objects, ...scene.scatterLayers]) {',
    '        if (!o?.mesh) continue;',
    '        o.mesh.positions = new Float32Array(o.mesh.positions);',
    '        if (o.mesh.normals) o.mesh.normals = new Float32Array(o.mesh.normals);',
    '        if (o.mesh.uvs) o.mesh.uvs = new Float32Array(o.mesh.uvs);',
    '        if (o.mesh.indices) o.mesh.indices = new Uint32Array(o.mesh.indices);',
    '        if (o.mesh.attributes) o.mesh.attributes = new Float32Array(o.mesh.attributes);',
    '      }',
    '    }',
    '    const canvas = document.getElementById("c");',
    '    const viewer = await mountViewer(canvas, scene, {',
    '      preferredBackend: "webgpu", strictBackend: true, continuous: false,',
    '      autoFrame: !cfg.camera, camera: cfg.camera || undefined, environment: cfg.environment || undefined,',
    '    });',
    '    if (cfg.aov && cfg.aov !== "beauty") viewer.setAOVMode?.(cfg.aov);',
    '    await viewer.advance(0);',
    '    await viewer.advance(0);',
    '    window.__G4_TELEMETRY = viewer.getTelemetry?.() ?? {};',
    '    window.__G4_READY = true;',
    '  } catch (err) {',
    '    window.__G4_ERROR = err?.message ?? String(err);',
    '  }',
    '})();',
    '</script></body></html>',
  ].join('\n');
}

/** Render a still frame via headless Chrome WebGPU (`scripts/chrome.mjs`). Never runs inside `node --test`. */
async function renderStillViaChrome({ ir, scene, camera, width, height, aov, environment }) {
  if (Boolean(process.env.NODE_TEST_CONTEXT) || process.execArgv.includes('--test')) {
    throw new Error('WebGPU still rendering via headless Chrome is disabled under node --test. Pass opts.webgpuRenderer for unit tests, or use backend: "software".');
  }
  let chrome = null;
  let server = null;
  try {
    const { openChrome, serve } = await import('../../scripts/chrome.mjs');
    const lost = new Set();
    const html = buildChromeRenderHtml({ ir, scene, camera, width, height, aov, environment, lost });
    server = await serve({ pages: { '/__mcp_render.html': html } });
    chrome = await openChrome({ width, height });
    await chrome.goto(`${server.url}__mcp_render.html`, 'window.__G4_READY || window.__G4_ERROR', 30000);
    const pageError = await chrome.evaluate('window.__G4_ERROR || null');
    if (pageError) throw new Error(pageError);
    const telemetry = await chrome.evaluate('window.__G4_TELEMETRY || {}');
    const b64 = await chrome.screenshot();
    return { png: Buffer.from(b64, 'base64'), stats: telemetry, omittedFeatures: [...lost].sort() };
  } catch (err) {
    throw new Error(`WebGPU still rendering unavailable: ${err.message}. Ensure Chrome with WebGPU is installed (or set GELATIN_CHROME), or use backend: "software".`);
  } finally {
    if (chrome) {
      try { await chrome.close(); } catch { /* ignore cleanup error on shutdown */ }
    }
    if (server) {
      try { server.close(); } catch { /* ignore server close error */ }
    }
  }
}

// Microseconds per pixel for the sky and tone mapping, and for each time a surface is shaded over it.
const PIXEL_COST = 2.5;
const SHADE_COST = 1.5;

async function toolRenderStill(args, { root, webgpuRenderer }) {
  const { width = 320, height = 240, aov = 'beauty', environment, backend = 'software' } = args;
  const target = targetOf(args, 'gelatin_render_still');
  checkEnvironmentArg(environment);
  checkCamera(args.camera ?? target.camera ?? target.meta?.camera);
  // A refused path must not cost a drawing, nor touch the disk.
  const savedPath = args.outPath === undefined ? null : await resolveSandboxedWritePngPath(args.outPath, root);

  const scene = toScene(target, { maxWork: MCP_LIMITS.maxWork });
  const camera = args.camera ?? scene.camera ?? null;

  if (backend === 'webgpu') {
    const rendered = typeof webgpuRenderer === 'function'
      ? await webgpuRenderer({ scene, camera, width, height, aov, environment, ir: isIRDocument(target) ? target : null })
      : await renderStillViaChrome({ ir: isIRDocument(target) ? target : null, scene, camera, width, height, aov, environment });
    const outW = rendered?.width ?? width;
    const outH = rendered?.height ?? height;
    // A renderer may return the PNG bytes themselves, or { png | rgba, width?, height?, omittedFeatures?, stats?, coverage? }.
    const pngBytes = ArrayBuffer.isView(rendered) || rendered instanceof ArrayBuffer ? rendered : rendered?.png;
    const png = pngBytes
      ? Buffer.from(ArrayBuffer.isView(pngBytes) ? new Uint8Array(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength) : new Uint8Array(pngBytes))
      : rendered?.rgba
        ? Buffer.from(encodePNG(rendered.rgba, outW, outH))
        : null;
    if (!png || png.byteLength < 8) {
      throw new Error('WebGPU renderer returned neither a valid PNG buffer nor RGBA pixel data');
    }
    if (savedPath) await writePngAtomic(savedPath, png);
    return {
      data: {
        status: 'ok',
        backend: 'webgpu',
        width: outW,
        height: outH,
        aov,
        pngBytes: png.byteLength,
        savedPath,
        omittedFeatures: Array.isArray(rendered?.omittedFeatures) ? rendered.omittedFeatures.map(String) : [],
        stats: rendered?.stats ?? {},
        coverage: rendered?.coverage ?? null,
        conflicts: scene.conflicts ?? [],
      },
      imageBase64: args.includeBase64 ? png.toString('base64') : null,
    };
  }

  // Surfaces that cover each other are all shaded, so a tiny drawing tells what the real one will cost.
  const probe = renderSoftware(scene, camera, { width: 32, height: Math.max(8, Math.round((32 * height) / width)), aov, environment });
  const layers = probe.stats.pixelsShaded / (probe.width * probe.height);
  refuseWork(width * height * (PIXEL_COST + SHADE_COST * layers), `About ${layers.toFixed(0)} surfaces cover each pixel. Lower width and height, or draw fewer objects.`);

  const image = renderSoftware(scene, camera, { width, height, aov, environment });
  const png = encodePNG(image.rgba, image.width, image.height);
  if (savedPath) await writePngAtomic(savedPath, png);
  const { trianglesSubmitted, trianglesRasterized, renderTimeMs } = image.stats;
  return {
    data: {
      status: 'ok',
      backend: 'software',
      width: image.width,
      height: image.height,
      aov,
      pngBytes: png.byteLength,
      savedPath,
      omittedFeatures: collectOmittedFeatures('software', scene, environment),
      stats: { trianglesSubmitted, trianglesRasterized, renderTimeMs: Number(renderTimeMs.toFixed(2)) },
      coverage: coverageSummary(analyzeCoverage(image.pickIds, image.idMap, { width: image.width, height: image.height })),
      conflicts: scene.conflicts ?? [],
    },
    // Sent once, as an image block, and never inside the JSON text.
    imageBase64: args.includeBase64 ? Buffer.from(png).toString('base64') : null,
  };
}

async function toolCheckWalkability(args) {
  const target = targetOf(args, 'gelatin_check_walkability');
  const hasWaypoints = Array.isArray(args.waypoints) && args.waypoints.length >= 2;
  if (!hasWaypoints && (!args.from || !args.to)) {
    throw new SandboxError('INVALID_PARAMS', 'gelatin_check_walkability requires "from" and "to", or "waypoints" with at least 2 points');
  }
  const scene = toScene(target, { maxWork: MCP_LIMITS.maxWork });
  const sim = await import('../sim/index.mjs');
  if (typeof sim.verifyWalkability !== 'function') {
    throw new Error('verifyWalkability is not exported by @gelatin/engine/sim');
  }
  // [x, z] stands on the ground plane, as the schema says.
  const lift = (p) => (Array.isArray(p) && p.length === 2 ? [p[0], 0, p[1]] : p);
  const result = sim.verifyWalkability(scene, {
    from: lift(args.from),
    to: lift(args.to),
    waypoints: Array.isArray(args.waypoints) ? args.waypoints.map(lift) : args.waypoints,
    capsule: args.capsule,
    maxSeconds: args.maxSeconds ?? 20,
    speed: args.speed ?? 3.5,
    ignore: args.ignore,
  });
  return {
    data: {
      status: result.ok ? 'ok' : 'error',
      ...result,
    },
  };
}

async function toolStepSim(args) {
  const target = targetOf(args, 'gelatin_step_sim');
  const scene = toScene(target, { maxWork: MCP_LIMITS.maxWork });
  const fixedDt = args.fixedDt ?? (1 / 60);
  const requestedSteps = args.steps ?? Math.max(1, Math.round((args.seconds ?? 1) / fixedDt));
  if (requestedSteps > 1800) {
    throw new SandboxError('WORK_LIMIT_EXCEEDED', `Requested simulation requires ${requestedSteps} ticks (limit 1800). Lower seconds or raise fixedDt.`);
  }

  // Refuse quadratic bodies x triggers x ticks work before constructing the world.
  const objects = (scene.objects ?? scene.nodes ?? []).filter(Boolean);
  let sceneBodies = 0;
  let sceneTris = 0;
  for (let i = 0; i < objects.length; i++) {
    const o = objects[i];
    if (o.visible === false || o.collidable === false) continue;
    if (!o.mesh?.positions || o.mesh.positions.length < 9) continue;
    sceneBodies++;
    sceneTris += countTriangles(o) || Math.floor(o.mesh.positions.length / 9);
  }
  const extraBodies = (args.bodies ?? []).length;
  const triggerCount = (args.triggers ?? []).length;
  const hasCharacterAction = (args.actions ?? []).some((a) => a.wishVel !== undefined || a.jump !== undefined);
  const hasCharacter = Boolean(args.character || args.wishVel || args.jump !== undefined || hasCharacterAction);
  const totalBodies = sceneBodies + extraBodies + (hasCharacter && triggerCount > 0 ? 1 : 0);
  const simWork =
    sceneTris * TRIANGLE_COST +
    requestedSteps * (totalBodies * 10 + triggerCount * 15 + totalBodies * triggerCount + (hasCharacter ? 250 : 0));
  refuseWork(simWork, 'Lower steps/seconds, bodies, triggers, or scene triangle count.');

  const { createSpatialWorld, createCharacterController, createFixedLoop } = await import('../sim/index.mjs');
  const world = createSpatialWorld({ fixedDt, maxSubSteps: 1 });
  const trackedBodies = [];
  const trackedSet = new Set();
  const trackBody = (id) => {
    if (!trackedSet.has(id)) { trackedSet.add(id); trackedBodies.push(id); }
  };

  try {
    // Load collidable scene meshes into the spatial world, baking non-unit scale into vertex positions
    for (let i = 0; i < objects.length; i++) {
      const o = objects[i];
      if (o.visible === false || o.collidable === false) continue;
      if (!o.mesh?.positions || o.mesh.positions.length < 9) continue;
      const baseId = String(o.id ?? `obj_${i}`);
      let bodyId = baseId;
      for (let suffix = 2; world.hasBody(bodyId); suffix++) bodyId = `${baseId}_${suffix}`;
      const tf = entryTransform(o, `object "${baseId}"`);
      const [sx, sy, sz] = tf.scale;
      let positions = o.mesh.positions;
      if (Math.abs(sx - 1) > 1e-6 || Math.abs(sy - 1) > 1e-6 || Math.abs(sz - 1) > 1e-6) {
        const scaled = new Float32Array(positions.length);
        for (let k = 0; k < positions.length; k += 3) {
          scaled[k] = positions[k] * sx;
          scaled[k + 1] = positions[k + 1] * sy;
          scaled[k + 2] = positions[k + 2] * sz;
        }
        positions = scaled;
      }
      const indices = o.mesh.indices ?? Uint32Array.from({ length: Math.floor(positions.length / 3) }, (_, k) => k);
      world.addBody({
        id: bodyId,
        objectId: baseId,
        type: 'static',
        pos: tf.pos,
        ...(tf.quat ? { quat: tf.quat } : { rot: tf.rot }),
        shape: { type: 'trimesh', positions, indices },
      });
    }

    // Spawn optional user-defined bodies
    for (const b of args.bodies ?? []) {
      const id = world.addBody(b);
      trackBody(id);
    }

    // Register optional trigger volumes
    const triggerEvents = [];
    for (const t of args.triggers ?? []) world.addTrigger(t);
    if ((args.triggers ?? []).length > 0) {
      world.onTrigger((ev) => {
        if (triggerEvents.length < 500) triggerEvents.push(ev);
      });
    }

    // Optional character controller (created when `character`, `wishVel`, `jump`, or character actions are given)
    let character = null;
    if (hasCharacter) {
      const charOpts = { ...(args.character ?? {}) };
      if ((args.triggers ?? []).length > 0 && !charOpts.syncBody) {
        const radius = Math.max(0.05, charOpts.radius ?? 0.35);
        const height = Math.max(radius * 2 + 0.01, charOpts.height ?? 1.8);
        const halfHeight = Math.max(0, (height - 2 * radius) * 0.5);
        const startPos = charOpts.pos ?? [0, 0, 0];
        const syncId = world.addBody({
          id: charOpts.id ? `${charOpts.id}_body` : '__character_body',
          type: 'kinematic',
          shape: 'capsule',
          radius,
          halfHeight,
          pos: [startPos[0], startPos[1] + height * 0.5, startPos[2]],
        });
        charOpts.syncBody = syncId;
      }
      character = createCharacterController(world, charOpts);
    }

    // Group timed actions by tick index
    const actionsByTick = new Map();
    for (const act of args.actions ?? []) {
      const tickIdx = act.atTick !== undefined ? act.atTick : Math.max(0, Math.round((act.atSecond ?? 0) / fixedDt));
      if (!actionsByTick.has(tickIdx)) actionsByTick.set(tickIdx, [act]);
      else actionsByTick.get(tickIdx).push(act);
    }

    let curWishVel = args.wishVel ? [...args.wishVel] : [0, 0, 0];
    let pendingJump = args.jump === true;
    let steppedUpCount = 0;
    const hitBodies = new Set();

    const loop = createFixedLoop({ fixedDt, maxSubSteps: 1 });
    for (let stepIdx = 0; stepIdx < requestedSteps; stepIdx++) {
      loop.step(fixedDt, (tickDt, tick) => {
        let tickJump = pendingJump;
        pendingJump = false;
        const scheduled = actionsByTick.get(tick);
        if (scheduled) {
          for (const act of scheduled) {
            if (act.wishVel !== undefined) curWishVel = [...act.wishVel];
            if (act.jump === true) tickJump = true;
            if (act.bodyId !== undefined) {
              trackBody(act.bodyId);
              if (act.pos !== undefined) world.setBodyPosition(act.bodyId, act.pos);
              if (act.linVel !== undefined || act.angVel !== undefined) {
                world.setBodyVelocity(act.bodyId, act.linVel ?? null, act.angVel ?? null);
              }
            }
          }
        }
        world.step(tickDt);
        if (character) {
          const res = character.move(curWishVel, tickDt, { jump: tickJump });
          if (res.steppedUp) steppedUpCount++;
          for (const hb of res.hitBodies) hitBodies.add(hb);
        }
      });
    }

    const bodies = trackedBodies
      .map((id) => world.getBodyState(id))
      .filter(Boolean)
      .map(({ id, type, shape, pos, quat, linVel, angVel }) => ({ id, type, shape, pos, quat, linVel, angVel }));

    return {
      data: {
        status: 'ok',
        ticks: loop.tick,
        elapsedSeconds: Number((loop.tick * fixedDt).toFixed(6)),
        fixedDt,
        bodies,
        character: character ? {
          position: character.position,
          velocity: character.velocity,
          grounded: character.grounded,
          onSlope: character.onSlope,
          groundNormal: character.groundNormal,
          steppedUpCount,
          hitBodies: [...hitBodies].sort(),
        } : null,
        triggerEvents,
      },
    };
  } finally {
    world.dispose();
  }
}

const TOOLS = {
  gelatin_capabilities: async () => ({ data: await toolCapabilities() }),
  gelatin_lint: (args) => ({ data: toolLint(args) }),
  gelatin_plan_patch: (args) => ({ data: toolPlanPatch(args) }),
  gelatin_apply_patch: (args) => ({ data: toolApplyPatch(args) }),
  gelatin_render_still: toolRenderStill,
  gelatin_check_walkability: toolCheckWalkability,
  gelatin_step_sim: toolStepSim,
};

// ---------------------------------------------------------------------------
// JSON-RPC
// ---------------------------------------------------------------------------
const jsonRpcOk = (id, result) => ({ jsonrpc: '2.0', id, result });
const jsonRpcError = (id, code, message, data) => ({ jsonrpc: '2.0', id: id ?? null, error: { code, message, ...(data ? { data } : {}) } });

const notARequest = () => jsonRpcError(null, -32600, 'Invalid Request: expected a JSON-RPC 2.0 object');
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

/** The answers to the messages of a batch, in order, or null when all of them were notifications. */
async function answerBatch(batch, opts) {
  if (batch.length === 0) return jsonRpcError(null, -32600, 'Invalid Request: the batch is empty');
  if (batch.length > MCP_LIMITS.maxBatch) {
    return jsonRpcError(null, -32600, `The batch holds ${batch.length} messages, the limit is ${MCP_LIMITS.maxBatch}. Send fewer at a time.`, { sandboxCode: 'BATCH_LIMIT_EXCEEDED' });
  }
  const answers = [];
  for (const message of batch) {
    const answer = isObject(message) ? await handleMcpRequest(message, { ...opts, inBatch: true }) : notARequest();
    if (answer) answers.push(answer);
  }
  return answers.length > 0 ? answers : null;
}

/**
 * Answer one JSON-RPC request, given as an object or as JSON text, or a batch of them (MCP 2025-03-26) with an array of
 * answers. Returns null for notifications.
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
  if (Array.isArray(req)) {
    const bytes = typeof rawReq === 'string' ? 0 : Buffer.byteLength(JSON.stringify(req), 'utf8');
    return bytes > maxBytes ? tooLarge(null, bytes, maxBytes) : answerBatch(req, opts);
  }
  if (!isObject(req)) return notARequest();

  const hasId = Object.hasOwn(req, 'id');
  const rawId = hasId ? req.id : null;
  const validId = !hasId || typeof rawId === 'string' || (typeof rawId === 'number' && Number.isInteger(rawId));
  const id = validId ? rawId : null;
  if (typeof rawReq !== 'string' && !opts.inBatch) { // a batch was measured as a whole
    const bytes = Buffer.byteLength(JSON.stringify(req), 'utf8');
    if (bytes > maxBytes) return tooLarge(id, bytes, maxBytes);
  }
  if (req.jsonrpc !== '2.0' || typeof req.method !== 'string') {
    return jsonRpcError(id, -32600, 'Invalid Request: missing jsonrpc:"2.0" or method');
  }
  if (!hasId) return null; // a notification; never reply, even if params are unusual
  if (!validId) {
    return jsonRpcError(null, -32600, 'Invalid Request: id must be a string or integer');
  }
  try {
    validateUntrustedValue(req);
  } catch (err) {
    return jsonRpcError(id, -32602, err.message, { sandboxCode: err.sandboxCode });
  }

  const { method, params } = req;
  switch (method) {
    case 'initialize': {
      if (opts.inBatch) return jsonRpcError(id, -32600, 'Invalid Request: initialize must be sent alone, not in a batch');
      const requested = typeof params?.protocolVersion === 'string' ? params.protocolVersion : null;
      const protocolVersion = requested && SUPPORTED_PROTOCOL_VERSIONS.includes(requested)
        ? requested
        : MCP_PROTOCOL_VERSION;
      return jsonRpcOk(id, { protocolVersion, capabilities: { tools: {} }, serverInfo: { name: 'gelatin-mcp', version: getPackageVersion() } });
    }
    case 'ping':
      return jsonRpcOk(id, {});
    case 'tools/list':
      return jsonRpcOk(id, { tools: MCP_TOOLS });
    case 'tools/call':
      if (!isObject(params) || (params.arguments !== undefined && !isObject(params.arguments))) {
        return jsonRpcError(id, -32602, 'tools/call requires params to be an object with optional object arguments');
      }
      return callTool(id, params.name, params.arguments ?? {}, { root: opts.root, webgpuRenderer: opts.webgpuRenderer });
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
    const data = sandboxCode
      ? { status: 'error', error: err.message, sandboxCode }
      : { status: 'error', error: err.message };
    return jsonRpcOk(id, {
      content: [{ type: 'text', text: JSON.stringify(data) }],
      structuredContent: data,
      isError: true,
      ...(sandboxCode ? { _meta: { sandboxCode } } : {}),
    });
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
  const webgpuRenderer = opts.webgpuRenderer;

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
    if (text) reply(() => handleMcpRequest(text, { root, maxPayloadBytes: maxBytes, webgpuRenderer }));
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
