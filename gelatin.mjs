#!/usr/bin/env node
// gelatin.mjs — Stateless 1:1 CLI Parity for Gelatin 4.
// Commands: help | schema | check | plan-patch | stills | port | mcp

import { realpathSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

import { IR_SCHEMA, createIR, planPatch } from './src/ir/index.mjs';
import { ENVIRONMENT_PRESETS } from './src/gpu/index.mjs';
import {
  AOV_HOTKEY_MODES,
  renderSoftware,
  analyzeCoverage,
  encodePNG,
} from './src/viewer/index.mjs';
import {
  lintScene,
  materializeIRToScene,
  validateIRDocument,
  analyzeThreeSource,
  startMcpServer,
  formatCompactResult,
  MCP_LIMITS,
} from './src/agent/index.mjs';
import {
  validateUntrustedValue,
  enforcePartLimit,
  validatePatchObject,
  VALID_PATCH_OPS,
} from './src/agent/mcp.mjs';

const HELP_TEXT = `Gelatin 4 CLI (@gelatin/engine v4.0.0) — Stateless AI & Developer Verification Tool

SUPERPOWERS
  - Unified Field Compiler : 1 expression -> WGSL + GLSL 300 es + JIT CPU JS + hoist baking
  - Mathematical Geometry  : bevelBox, involuteGear, sdfMesh, text3D, lathe, extrude2D, loftSpline, tubeSpline, terrainMesh, raw
  - Spatial + Kinematics   : 12 constraints, 15-axis OBB SAT, gear meshing, A* reachability
  - 4-Layer Non-Destructive: base (semver) + layout + reversible patches + world/socket pins
  - Zero-GPU Verification  : software rasterizer + 8 AOVs + pixel coverage + PNG stills
  - Baseline Cinema Graph  : WebGPU (0 optional features, 0 COOP/COEP) -> WebGL 2 -> Software

COMMANDS
  node gelatin.mjs help
  node gelatin.mjs schema [ir|material|constraints|scene]
  node gelatin.mjs check <ir.json> [--no-framing] [--max-lines 20]
  node gelatin.mjs plan-patch <ir.json> <patch.json>
  node gelatin.mjs stills <ir.json> [--out dir] [--aov beauty|normal|curvature|pickId] [--width 320] [--height 240]
  node gelatin.mjs port --analyze <three-file.js>
  node gelatin.mjs mcp [--root dir]`;

const SCHEMAS = {
  ir: {
    schema: IR_SCHEMA,
    layers: {
      base: 'Record<semanticId, { id, generator, version (semver), params, pos?, rot?, scale?, material?, layer?, sockets? }>',
      layout: '{ constraints: Constraint[] }',
      patches: 'Array<{ id, baseRevision, appliedRevision, description?, ops }>',
      pins: 'Record<pinId, { id, target, space: "world"|"socket", worldPos?, socket?, offset?, lock, clearanceRadius }>',
      tombstones: 'Record<semanticId, { id, deletedAtRevision, reason, snapshot }>',
    },
    patchOps: [...VALID_PATCH_OPS],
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
    channels: {
      color: 'vec3 linear RGB or "#hex" sRGB (auto-converted); dielectric luminance 0.008..0.95',
      roughness: 'f32 [0.02..1.0]',
      metallic: 'f32 [0.0..1.0]',
      height: 'f32 bump/height',
      clearcoat: 'f32 [0.0..1.0]',
      emissive: 'vec3 HDR linear RGB',
    },
    optics: {
      layer: 'opaque | cutout | water | glass | wboit',
      transmission: 'f32 [0..1] (glass requires layer:"glass", depthWrite:false, ior > 1.0)',
      ior: 'f32 (water: 1.333, crown glass: 1.50, sapphire: 1.77)',
      thickness: 'f32 metres (Beer-Lambert absorption path)',
      dispersion: 'f32 [0..0.18] RGB chromatic dispersion',
      anisotropy: 'f32 [-0.95..0.95], anisoMode: 0|radial|lathe',
    },
    fieldInputs: ['pos', 'normal', 'uv', 'time', 'curvature', 'cavity', 'thickness', 'viewDir', 'cameraPos'],
    fieldOps: ['fbm', 'ridged', 'voronoi', 'noise3D', 'checker', 'sdfSphere', 'sdfBox', 'sdfCylinder', 'sdfTorus', 'sdfCapsule', 'smoothUnion', 'smoothSubtract', 'repeat'],
  },
  constraints: {
    kinds: {
      on: '{ kind: "on", subject, target, socket?, uv?: [u,v], offset?: [x,y,z], alignYaw? }',
      against: '{ kind: "against", subject, target, side?: "+x"|"-x"|"+y"|"-y"|"+z"|"-z", gap?, offset? }',
      span: '{ kind: "span", subject, from, to, width?, deckThickness?, lateralShift?, slopePitch? }',
      ground: '{ kind: "ground", subject, sink?, alignToNormal? }',
      facing: '{ kind: "facing", subject, target, yawOffset?, pitch? }',
      align: '{ kind: "align", subject, target, axes?: ["x","z"], mode?: "center"|"min"|"max" }',
      clearance: '{ kind: "clearance", subject, target, minDistance, mode?: "check"|"resolve" }',
      avoid: '{ kind: "avoid", subject, target, minDistance, mode?: "check"|"resolve" }',
      coaxial: '{ kind: "coaxial", subject, target, axis?: "x"|"y"|"z", axialOffset?, lockRotation? }',
      tangent: '{ kind: "tangent", subject, target, theta?, axis?, backlashGap?, alignPhase? }',
      gearRatio: '{ kind: "gearRatio", subject, target, teethA?, teethB?, ratio?, phase? }',
      revolute: '{ kind: "revolute", subject, target?, pivot?, axis?, angle?, minAngle?, maxAngle?, armOffset? }',
    },
    diagnostics: ['PIN_CLEARANCE_VIOLATION', 'OBB_OVERLAP', 'GEAR_INTERPENETRATION', 'GEAR_TOOTH_COLLISION', 'CLEARANCE_VIOLATION', 'AVOID_VIOLATION'],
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
    throw new Error(`File "${filePath}" (${st.size} bytes) exceeds 2 MB limit`);
  }
  return { resolved, text: await fs.readFile(resolved, 'utf8') };
}

async function readJsonLimited(filePath) {
  const { resolved, text } = await readTextLimited(filePath);
  const parsed = JSON.parse(text);
  validateUntrustedValue(parsed);
  return { resolved, data: parsed };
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
  if (data && typeof data === 'object') enforcePartLimit(data);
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
  const { data: rawIR } = await readJsonLimited(irPath);
  const { data: patch } = await readJsonLimited(patchPath);
  if (!rawIR || typeof rawIR !== 'object' || Array.isArray(rawIR)) {
    throw new Error(`Invalid IR JSON in "${irPath}": expected an object, got ${rawIR === null ? 'null' : Array.isArray(rawIR) ? 'array' : typeof rawIR}`);
  }
  enforcePartLimit(rawIR);
  validatePatchObject(patch);

  const ir = (rawIR.schema === IR_SCHEMA && rawIR.base && rawIR.layout && rawIR.pins && rawIR.tombstones && Array.isArray(rawIR.patches))
    ? rawIR
    : createIR(rawIR);
  const plan = planPatch(ir, patch);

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
  console.log(JSON.stringify(out, null, 2));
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
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new Error(`Invalid scene/IR JSON in "${irPath}": expected an object, got ${data === null ? 'null' : Array.isArray(data) ? 'array' : typeof data}`);
  }
  enforcePartLimit(data);

  const isIR = !Array.isArray(data.objects) && !Array.isArray(data.nodes) && (
    data.schema !== undefined || data.base !== undefined || (data.layout !== undefined && typeof data.layout === 'object')
  );
  let scene;
  if (isIR) {
    const diags = validateIRDocument(data, { maxParts: MCP_LIMITS.maxParts });
    const firstErr = diags.find((d) => d.severity === 'error');
    if (firstErr) {
      throw new Error(`${firstErr.code}: ${firstErr.message}`);
    }
    scene = materializeIRToScene(data);
  } else {
    const objs = data.objects ?? data.nodes;
    if (!Array.isArray(objs) || objs.length === 0) {
      throw new Error(`Invalid scene JSON in "${irPath}": expected non-empty "objects" array or IR "base" map`);
    }
    scene = data;
  }

  const outDir = path.resolve(typeof flags.out === 'string' ? flags.out : path.join(path.dirname(resolved), 'stills'));
  await fs.mkdir(outDir, { recursive: true });

  const stem = path.basename(resolved, path.extname(resolved));
  const files = [];
  let coverageSummary = null;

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
    if (!coverageSummary) {
      const cov = analyzeCoverage(res.pickIds, res.idMap, { width: res.width, height: res.height });
      coverageSummary = {
        sceneCoveragePercent: cov.sceneCoveragePercent,
        backgroundPercent: cov.backgroundPercent,
        objects: cov.objects.slice(0, 16).map((o) => ({
          id: o.id,
          percent: o.percent,
          occluded: o.occluded,
          clipped: o.clipped,
        })),
      };
    }
  }

  console.log(JSON.stringify({
    status: 'ok',
    width,
    height,
    outDir,
    files,
    coverage: coverageSummary,
  }, null, 2));
  return 0;
}

async function cmdPort(rest) {
  const { positional, flags } = parseCommandArgs(rest, {
    analyze: { type: 'string' },
  });
  const targetFile = typeof flags.analyze === 'string' ? flags.analyze : positional[0];
  if (!targetFile || (typeof flags.analyze === 'string' && positional.length > 0) || positional.length > 1) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs port --analyze <three-file.js>' }));
    return 1;
  }
  const { resolved, text } = await readTextLimited(targetFile);
  const report = analyzeThreeSource(text, path.basename(resolved));
  console.log(JSON.stringify(report, null, 2));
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
      case 'port':
        return await cmdPort(rest);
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
    let message = err?.message ?? String(err);
    if (/Unsupported IR patch op/.test(message) && !message.includes('Valid ops:')) {
      message += `. Valid ops: ${VALID_PATCH_OPS.join(', ')}`;
    }
    console.error(JSON.stringify({
      status: 'error',
      message,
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
    } catch {}
    return selfUrl.toLowerCase() === argvUrl.toLowerCase();
  }
  return false;
}

if (isExecutedDirectly()) {
  const code = await runCli(process.argv.slice(2));
  if (typeof code === 'number') process.exit(code);
}
