#!/usr/bin/env node
// gelatin.mjs — Stateless 1:1 CLI Parity for Gelatin.
// Commands: help | schema | check | plan-patch | stills | bake | build-meshlets | mcp

import { readFileSync, realpathSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

import { bakeSceneSnapshot, loadSceneSnapshot } from './src/bake/index.mjs';
import { CONSTRAINT_RULES } from './src/constraints/index.mjs';
import { encodePNG, ENVIRONMENT_PRESETS, MATERIAL_KEYS, RENDER_LAYERS } from './src/core/index.mjs';
import { loadGLB } from './src/gltf/index.mjs';
import { CANONICAL_GENERATORS } from './src/ir/generators.mjs';
import { IR_PATCH_OPS, IR_SCHEMA, planPatch } from './src/ir/index.mjs';
import { AOV_HOTKEY_MODES } from './src/viewer/camera.mjs';
import { analyzeCoverage, renderSoftware } from './src/viewer/software.mjs';
import { formatCompactResult, lintScene, startMcpServer } from './src/agent/index.mjs';
import { packJsonScatterLayers } from './src/agent/linter.mjs';
import { checkCamera, coverageSummary, enforcePartLimit, planSummary, toScene, validateUntrustedValue, MCP_LIMITS } from './src/agent/mcp.mjs';

let CLI_VERSION = '1.1.0';
try {
  CLI_VERSION = JSON.parse(readFileSync(fileURLToPath(new URL('./package.json', import.meta.url)), 'utf8')).version ?? CLI_VERSION;
} catch { /* fallback to default version if package.json is unavailable */ }

const HELP_TEXT = `Gelatin CLI (@gelatin/engine v${CLI_VERSION}) — Stateless AI & Developer Verification Tool

SUPERPOWERS
  - Unified Field Compiler : 1 expression -> WGSL + GLSL 300 es + JIT CPU JS + hoist baking
  - Mathematical Geometry  : bevelBox, involuteGear, sdfMesh, text3D, lathe, extrude2D, loftSpline, tubeSpline, terrainMesh, raw
  - Spatial + Kinematics   : 12 constraints, 15-axis OBB SAT, gear meshing, JPS reachability
  - 4-Layer Non-Destructive: base (semver) + layout + reversible patches + world/socket pins
  - Zero-GPU Verification  : software rasterizer + 8 AOVs + pixel coverage + PNG stills + verifyWalkability
  - Baseline Cinema Graph  : WebGPU (baseline 1.0 + feature-detected accelerators, 0 COOP/COEP) -> WebGL 2 -> Software
  - Cold-Boot Snapshots    : .g4pack binary scenes, CLOD meshlets, and 8-wide CWBVH BLAS

COMMANDS (installed: npx gelatin <cmd> | repo checkout: node gelatin.mjs <cmd>)
  npx gelatin help
  npx gelatin schema [ir|material|constraints|scene]
  npx gelatin check <ir.json> [--no-framing] [--max-lines 20]
  npx gelatin plan-patch <ir.json> <patch.json>
  npx gelatin stills <ir.json> [--out dir] [--aov beauty|normal|curvature|pickId] [--width 320] [--height 240]
  npx gelatin bake <input.json|.glb> --out <scene.g4pack> [--meshlets] [--cwbvh] [--compress]
  npx gelatin build-meshlets <input.json|.glb> --out <meshlets.g4pack> [--cwbvh] [--compress]
  npx gelatin mcp [--root dir]`;

const SCHEMAS = {
  ir: {
    schema: IR_SCHEMA,
    layers: {
      base: 'Record<semanticId, { id, name?, generator, version? (semver), params, pos?, rot? (radians), scale?, size?, material?, layer?, sockets?, collidable?, allowOverlap?, isGround?, floatingAllowed?, ignorePinClearance?, sourceTag? }>',
      layout: '{ constraints: Constraint[] }',
      patches: 'Array<{ id, baseRevision, appliedRevision, description?, ops }>',
      pins: 'Record<pinId, { id, target?, space: "world"|"socket", worldPos?, socket?, offset?, lock?, clearanceRadius? }>',
      tombstones: 'Record<semanticId, { id, deletedAtRevision, reason, snapshot }>',
    },
    generators: [...CANONICAL_GENERATORS],
    patchOps: [...IR_PATCH_OPS],
    example: {
      schema: IR_SCHEMA,
      revision: 0,
      base: {
        deck: { id: 'deck', generator: 'bevelBox', version: '1.0.0', params: { width: 4, height: 0.4, length: 10 }, material: { color: '#7a7268', roughness: 0.72 } },
      },
      layout: { constraints: [{ kind: 'ground', subject: 'deck' }] },
      patches: [],
      pins: {},
      tombstones: {},
    },
  },
  material: {
    kind: 'MaterialDesc',
    units: {
      color: '"#hex", a CSS color name or linear [r, g, b]; luminance 0.008..0.95 unless metal',
      roughness: '0..1',
      metallic: '0..1',
      clearcoat: '0..1',
      emissive: 'color; emissiveIntensity scales it and may exceed 1',
      layer: RENDER_LAYERS.join(' | '),
      transmission: '0..1; layer "glass" when it is above 0',
      ior: '>= 1 (water 1.333, crown glass 1.5, sapphire 1.77)',
      thickness: 'metres of glass or water that light passes through',
      anisotropy: '-1..1, with anisoMode radial | lathe',
    },
    keys: [...MATERIAL_KEYS],
    fieldInputs: ['pos', 'normal', 'uv', 'time', 'curvature', 'cavity', 'thickness', 'viewDir', 'cameraPos'],
    fieldOps: ['fbm', 'ridged', 'voronoi', 'noise3D', 'checker', 'sdfSphere', 'sdfBox', 'sdfCylinder', 'sdfTorus', 'sdfCapsule', 'smoothUnion', 'smoothSubtract', 'repeat'],
  },
  constraints: {
    usage: 'A constraint is { kind, subject, ...references, ...options }. A reference is an id, "id.socket", { node, socket } or [x, y, z].',
    kinds: CONSTRAINT_RULES,
  },
  scene: {
    units: 'Right-handed Y-up metres; CCW outward triangle winding',
    vertexLayout: '48 B interleaved: pos(3) + normal(3) + uv(2) + attr(4: curvature, cavityAO, wind, thickness)',
    instanceLayout: '64 B RenderInstanceGpu (3x4 affine + meshSliceId + materialId + flagsLod + stablePickId)',
    scatterLayout: '32 B CompactScatterRecord (pos.xyz + scale + quat_snorm16[4] + archMat + seedBend)',
    environmentPresets: Object.keys(ENVIRONMENT_PRESETS),
    aovModes: [...AOV_HOTKEY_MODES],
    viewerAPI: 'mountViewer(el, scene, { quality, preferredBackend, environment, camera, onPick, onTick }) | <gelatin-viewer>',
  },
};

function parseCommandArgs(args, options = {}) {
  const { values, positionals } = parseArgs({
    args,
    options,
    strict: true,
    allowPositionals: true,
  });
  return { flags: values, positional: positionals };
}

function parseIntFlag(raw, name, min, max) {
  const s = String(raw).trim();
  if (!/^-?\d+$/.test(s)) {
    throw new Error(`Invalid --${name} value ${JSON.stringify(raw)}: expected an integer in [${min}, ${max}]`);
  }
  const n = Number(s);
  if (!Number.isSafeInteger(n) || n < min || n > max) {
    throw new Error(`Invalid --${name} value ${n}: must be an integer in [${min}, ${max}]`);
  }
  return n;
}

async function readTextLimited(filePath) {
  const resolved = path.resolve(filePath);
  const st = await fs.stat(resolved);
  if (st.size > MCP_LIMITS.maxPayloadBytes) {
    throw new Error(`File "${filePath}" (${st.size} bytes) exceeds the limit of ${MCP_LIMITS.maxPayloadBytes} bytes`);
  }
  return { resolved, text: await fs.readFile(resolved, 'utf8') };
}

async function readJsonLimited(filePath) {
  const { resolved, text } = await readTextLimited(filePath);
  let data;
  try {
    data = JSON.parse(text);
  } catch (err) {
    throw new Error(`"${filePath}" is not valid JSON: ${err.message}`);
  }
  validateUntrustedValue(data);
  if (data === null || typeof data !== 'object' || Array.isArray(data)) {
    throw new Error(`"${filePath}" must hold a JSON object, got ${data === null ? 'null' : Array.isArray(data) ? 'array' : typeof data}`);
  }
  return { resolved, data };
}

async function cmdSchema(rest) {
  const { positional } = parseCommandArgs(rest, {});
  if (positional.length > 1) {
    console.error(JSON.stringify({ status: 'error', message: `Unexpected extra argument "${positional[1]}". Usage: node gelatin.mjs schema [ir|material|constraints|scene]` }));
    return 1;
  }
  const topic = (positional[0] || '').toLowerCase();
  if (!topic) {
    console.log(JSON.stringify({
      status: 'ok',
      topics: Object.keys(SCHEMAS),
      usage: 'node gelatin.mjs schema <ir|material|constraints|scene>',
    }, null, 2));
    return 0;
  }
  if (!SCHEMAS[topic]) {
    console.error(JSON.stringify({ status: 'error', message: `Unknown schema topic "${topic}". Valid: ${Object.keys(SCHEMAS).join(', ')}` }));
    return 1;
  }
  console.log(JSON.stringify({ status: 'ok', topic, schema: SCHEMAS[topic] }, null, 2));
  return 0;
}

async function cmdCheck(rest) {
  const { positional, flags } = parseCommandArgs(rest, {
    'no-framing': { type: 'boolean', default: false },
    'max-lines': { type: 'string' },
  });
  const filePath = positional[0];
  if (!filePath || positional.length > 1) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs check <ir.json> [--no-framing] [--max-lines 20]' }));
    return 1;
  }
  const maxLines = flags['max-lines'] !== undefined
    ? parseIntFlag(flags['max-lines'], 'max-lines', 8, 100)
    : 20;

  const { data } = await readJsonLimited(filePath);
  enforcePartLimit(data);
  const res = lintScene(data, {
    checkFraming: flags['no-framing'] ? false : true,
  });
  console.log(formatCompactResult(res, { maxLines }));
  return res.status === 'error' ? 1 : 0;
}

async function cmdPlanPatch(rest) {
  const { positional } = parseCommandArgs(rest, {});
  const [irPath, patchPath] = positional;
  if (!irPath || !patchPath || positional.length > 2) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs plan-patch <ir.json> <patch.json>' }));
    return 1;
  }
  const { data: ir } = await readJsonLimited(irPath);
  const { data: patch } = await readJsonLimited(patchPath);
  enforcePartLimit(ir);
  const plan = planPatch(ir, patch);
  console.log(JSON.stringify(planSummary(plan), null, 2));
  return plan.ok ? 0 : 1;
}

async function cmdStills(rest) {
  const { positional, flags } = parseCommandArgs(rest, {
    out: { type: 'string' },
    aov: { type: 'string' },
    width: { type: 'string' },
    height: { type: 'string' },
  });
  const irPath = positional[0];
  if (!irPath || positional.length > 1) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs stills <ir.json> [--out dir] [--aov beauty|normal|curvature|pickId] [--width 320] [--height 240]' }));
    return 1;
  }

  const width = flags.width !== undefined
    ? parseIntFlag(flags.width, 'width', 16, MCP_LIMITS.maxRenderDim)
    : 320;
  const height = flags.height !== undefined
    ? parseIntFlag(flags.height, 'height', 16, MCP_LIMITS.maxRenderDim)
    : 240;

  const aovArg = typeof flags.aov === 'string' ? flags.aov : 'beauty';
  const aovs = aovArg === 'all'
    ? ['beauty', 'normal', 'curvature', 'pickId']
    : aovArg.split(',').map((s) => s.trim()).filter(Boolean);

  if (aovs.length === 0) {
    console.error(JSON.stringify({ status: 'error', message: `Invalid --aov value. Valid: ${AOV_HOTKEY_MODES.join(', ')}, all` }));
    return 1;
  }
  for (const aov of aovs) {
    if (!AOV_HOTKEY_MODES.includes(aov)) {
      console.error(JSON.stringify({ status: 'error', message: `Invalid AOV "${aov}". Valid: ${AOV_HOTKEY_MODES.join(', ')}` }));
      return 1;
    }
  }

  const { resolved, data } = await readJsonLimited(irPath);
  enforcePartLimit(data);
  const scene = toScene(data);
  checkCamera(scene.camera);

  const outDir = path.resolve(typeof flags.out === 'string' ? flags.out : path.join(path.dirname(resolved), 'stills'));
  await fs.mkdir(outDir, { recursive: true });

  const stem = path.basename(resolved, path.extname(resolved));
  const files = [];
  let coverage = null;

  for (const aov of aovs) {
    const res = renderSoftware(scene, scene.camera ?? null, { width, height, aov });
    const png = encodePNG(res.rgba, res.width, res.height);
    const outPath = path.join(outDir, `${stem}_${aov}.png`);
    await fs.writeFile(outPath, png);
    files.push({
      aov,
      path: outPath,
      bytes: png.byteLength,
      renderTimeMs: Number(res.stats.renderTimeMs.toFixed(2)),
    });
    coverage ??= coverageSummary(analyzeCoverage(res.pickIds, res.idMap, { width: res.width, height: res.height }));
  }

  console.log(JSON.stringify({
    status: 'ok',
    width,
    height,
    outDir,
    files,
    coverage,
    conflicts: scene.conflicts ?? [],
  }, null, 2));
  return 0;
}

async function writeBytesAtomic(outPath, bytes) {
  const dir = path.dirname(outPath);
  await fs.mkdir(dir, { recursive: true });
  const tmpPath = `${outPath}.${process.pid}.${Date.now()}.tmp`;
  try {
    await fs.writeFile(tmpPath, bytes);
    await fs.rename(tmpPath, outPath);
  } catch (err) {
    await fs.unlink(tmpPath).catch(() => {
      // Best-effort cleanup of temp file after failed atomic write.
    });
    throw err;
  }
}

async function loadBakeInput(filePath) {
  const resolved = path.resolve(filePath);
  const ext = path.extname(resolved).toLowerCase();
  if (ext === '.glb' || ext === '.gltf') {
    const asset = await loadGLB(resolved);
    return { resolved, input: asset, inputKind: ext.slice(1) };
  }
  if (ext === '.g4pack') {
    const buf = await fs.readFile(resolved);
    const loaded = await loadSceneSnapshot(buf);
    return { resolved, input: loaded.scene, inputKind: 'g4pack' };
  }
  const { data } = await readJsonLimited(filePath);
  enforcePartLimit(data);
  return { resolved, input: packJsonScatterLayers(data), inputKind: 'json' };
}

function resolveCliCompression(flags) {
  if (typeof flags.codec === 'string') {
    const c = flags.codec.trim().toLowerCase();
    if (c !== 'none' && c !== 'deflate-raw' && c !== 'gzip') {
      throw new Error(`Invalid --codec "${flags.codec}" (expected none, deflate-raw, or gzip)`);
    }
    return c;
  }
  return flags.compress ? 'deflate-raw' : 'none';
}

async function cmdBake(rest) {
  const { positional, flags } = parseCommandArgs(rest, {
    out: { type: 'string' },
    meshlets: { type: 'boolean', default: false },
    cwbvh: { type: 'boolean', default: false },
    compress: { type: 'boolean', default: false },
    codec: { type: 'string' },
    'include-ir': { type: 'boolean', default: false },
  });
  const inputPath = positional[0];
  if (!inputPath || positional.length > 1) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs bake <input.json|.glb> --out <scene.g4pack> [--meshlets] [--cwbvh] [--compress]' }));
    return 1;
  }
  const { resolved, input, inputKind } = await loadBakeInput(inputPath);
  const stem = path.basename(resolved, path.extname(resolved));
  const outPath = path.resolve(typeof flags.out === 'string' && flags.out.trim() ? flags.out : path.join(path.dirname(resolved), `${stem}.g4pack`));
  const compress = resolveCliCompression(flags);

  const baked = await bakeSceneSnapshot(input, {
    meshlets: Boolean(flags.meshlets),
    cwbvh: Boolean(flags.cwbvh),
    compress,
    includeIr: Boolean(flags['include-ir']),
    loadWasm: Boolean(flags.meshlets || flags.cwbvh),
  });
  await writeBytesAtomic(outPath, baked.bytes);

  console.log(JSON.stringify({
    status: 'ok',
    command: 'bake',
    input: resolved,
    inputKind,
    out: outPath,
    bytes: baked.bytes.byteLength,
    compression: compress,
    contentHash: baked.manifest.contentHash,
    stats: baked.stats,
  }, null, 2));
  return 0;
}

async function cmdBuildMeshlets(rest) {
  const { positional, flags } = parseCommandArgs(rest, {
    out: { type: 'string' },
    cwbvh: { type: 'boolean', default: false },
    compress: { type: 'boolean', default: false },
    codec: { type: 'string' },
    'include-geometry': { type: 'boolean', default: false },
  });
  const inputPath = positional[0];
  if (!inputPath || positional.length > 1) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs build-meshlets <input.json|.glb> --out <meshlets.g4pack> [--cwbvh] [--compress]' }));
    return 1;
  }
  const { resolved, input, inputKind } = await loadBakeInput(inputPath);
  const stem = path.basename(resolved, path.extname(resolved));
  const outPath = path.resolve(typeof flags.out === 'string' && flags.out.trim() ? flags.out : path.join(path.dirname(resolved), `${stem}.meshlets.g4pack`));
  const compress = resolveCliCompression(flags);

  const baked = await bakeSceneSnapshot(input, {
    meshlets: true,
    cwbvh: Boolean(flags.cwbvh),
    includeGeometry: Boolean(flags['include-geometry']),
    compress,
    loadWasm: true,
  });
  await writeBytesAtomic(outPath, baked.bytes);

  console.log(JSON.stringify({
    status: 'ok',
    command: 'build-meshlets',
    input: resolved,
    inputKind,
    out: outPath,
    bytes: baked.bytes.byteLength,
    compression: compress,
    contentHash: baked.manifest.contentHash,
    stats: baked.stats,
  }, null, 2));
  return 0;
}

async function cmdMcp(rest) {
  const { positional, flags } = parseCommandArgs(rest, {
    root: { type: 'string' },
  });
  if (positional.length > 0) {
    console.error(JSON.stringify({ status: 'error', message: `Unexpected argument "${positional[0]}". Usage: node gelatin.mjs mcp [--root dir]` }));
    return 1;
  }
  let rootDir = process.cwd();
  if (typeof flags.root === 'string') {
    const resolvedRoot = path.resolve(flags.root);
    const st = await fs.stat(resolvedRoot);
    if (!st.isDirectory()) {
      throw new Error(`--root "${flags.root}" must be an existing directory`);
    }
    rootDir = resolvedRoot;
  }
  startMcpServer({ root: rootDir });
  return null; // keep stdio event loop running
}

export async function runCli(argv = process.argv.slice(2)) {
  const [cmd, ...rest] = argv;

  if (!cmd || cmd === 'help' || cmd === '--help' || cmd === '-h') {
    console.log(HELP_TEXT);
    return 0;
  }

  try {
    switch (cmd) {
      case 'schema':
        return await cmdSchema(rest);
      case 'check':
        return await cmdCheck(rest);
      case 'plan-patch':
        return await cmdPlanPatch(rest);
      case 'stills':
        return await cmdStills(rest);
      case 'bake':
        return await cmdBake(rest);
      case 'build-meshlets':
        return await cmdBuildMeshlets(rest);
      case 'mcp':
        return await cmdMcp(rest);
      default:
        console.error(JSON.stringify({
          status: 'error',
          message: `Unknown command "${cmd}". Run "node gelatin.mjs help".`,
        }));
        return 1;
    }
  } catch (err) {
    console.error(JSON.stringify({
      status: 'error',
      message: err?.message ?? String(err),
    }));
    return 1;
  }
}

function isExecutedDirectly() {
  if (!process.argv[1]) return false;
  let argvUrl;
  try {
    argvUrl = pathToFileURL(realpathSync(process.argv[1])).href;
  } catch {
    argvUrl = pathToFileURL(path.resolve(process.argv[1])).href;
  }
  if (import.meta.url === argvUrl) return true;
  if (process.platform === 'win32') {
    let selfUrl = import.meta.url;
    try {
      selfUrl = pathToFileURL(realpathSync(fileURLToPath(import.meta.url))).href;
    } catch { /* the path as it was given is compared */ }
    return selfUrl.toLowerCase() === argvUrl.toLowerCase();
  }
  return false;
}

if (isExecutedDirectly()) {
  const code = await runCli(process.argv.slice(2));
  if (typeof code === 'number') process.exit(code);
}
