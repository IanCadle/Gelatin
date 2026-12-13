#!/usr/bin/env node
// gelatin.mjs — Stateless 1:1 CLI Parity for Gelatin 4.
// Commands: help | schema | check | plan-patch | stills | port | mcp

import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { IR_SCHEMA, createIR, planPatch } from './src/ir/index.mjs';
import {
  AOV_HOTKEY_MODES,
  ENVIRONMENT_PRESETS,
  renderSoftware,
  analyzeCoverage,
  encodePNG,
} from './src/viewer/index.mjs';
import {
  lintScene,
  materializeIRToScene,
  analyzeThreeSource,
  startMcpServer,
  formatCompactResult,
  MCP_LIMITS,
} from './src/agent/index.mjs';
import { validateUntrustedValue, enforcePartLimit } from './src/agent/mcp.mjs';

const HELP_TEXT = `Gelatin 4 CLI (@gelatin/engine v4.0.0) — Stateless AI & Developer Verification Tool

SUPERPOWERS
  - Unified Field Compiler : 1 expression -> WGSL + GLSL 300 es + JIT CPU JS + hoist baking
  - Mathematical Geometry  : bevelBox, involuteGear, sdfMesh, tree3D, loftSpline, tubeSpline, raw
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
  node gelatin.mjs mcp`;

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
    patchOps: [
      'set_param', 'update_base', 'set_material', 'add_base', 'delete_base',
      'tombstone', 'restore_tombstone', 'add_constraint', 'update_constraint',
      'remove_constraint', 'set_pin', 'rebind_pin', 'remove_pin',
    ],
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
      color: 'vec3 linear RGB or "#hex" sRGB (auto-converted); dielectric luminance 0.03..0.90',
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

function parseFlags(argv) {
  const positional = [];
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i];
    if (tok.startsWith('--')) {
      const eq = tok.indexOf('=');
      if (eq !== -1) {
        flags[tok.slice(2, eq)] = tok.slice(eq + 1);
      } else {
        const key = tok.slice(2);
        const next = argv[i + 1];
        if (next !== undefined && !next.startsWith('--')) {
          flags[key] = next;
          i++;
        } else {
          flags[key] = true;
        }
      }
    } else {
      positional.push(tok);
    }
  }
  return { positional, flags };
}

async function cmdSchema(positional) {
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

async function cmdCheck(positional, flags) {
  const filePath = positional[0];
  if (!filePath) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs check <ir.json>' }));
    return 1;
  }
  const { data } = await readJsonLimited(filePath);
  enforcePartLimit(data);
  const res = lintScene(data, {
    checkFraming: flags['no-framing'] ? false : true,
  });
  const maxLines = Math.max(8, Math.min(20, Number(flags['max-lines'] ?? 20)));
  console.log(formatCompactResult(res, { maxLines }));
  return res.status === 'error' ? 1 : 0;
}

async function cmdPlanPatch(positional) {
  const [irPath, patchPath] = positional;
  if (!irPath || !patchPath) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs plan-patch <ir.json> <patch.json>' }));
    return 1;
  }
  const { data: rawIR } = await readJsonLimited(irPath);
  const { data: patch } = await readJsonLimited(patchPath);
  enforcePartLimit(rawIR);
  const ir = rawIR.schema === IR_SCHEMA ? rawIR : createIR(rawIR);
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

async function cmdStills(positional, flags) {
  const irPath = positional[0];
  if (!irPath) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs stills <ir.json> [--out dir] [--aov beauty|normal|curvature|pickId]' }));
    return 1;
  }
  const { resolved, data } = await readJsonLimited(irPath);
  enforcePartLimit(data);

  const isIR = data.schema === IR_SCHEMA || (data.base && typeof data.base === 'object' && data.layout);
  const scene = isIR ? materializeIRToScene(data) : data;
  const outDir = path.resolve(typeof flags.out === 'string' ? flags.out : path.join(path.dirname(resolved), 'stills'));
  await fs.mkdir(outDir, { recursive: true });

  const width = Math.max(16, Math.min(MCP_LIMITS.maxRenderDim, Math.round(Number(flags.width ?? 320))));
  const height = Math.max(16, Math.min(MCP_LIMITS.maxRenderDim, Math.round(Number(flags.height ?? 240))));
  const aovArg = typeof flags.aov === 'string' ? flags.aov : 'beauty';
  const aovs = aovArg === 'all'
    ? ['beauty', 'normal', 'curvature', 'pickId']
    : aovArg.split(',').map((s) => s.trim()).filter(Boolean);

  for (const aov of aovs) {
    if (!AOV_HOTKEY_MODES.includes(aov)) {
      console.error(JSON.stringify({ status: 'error', message: `Invalid AOV "${aov}". Valid: ${AOV_HOTKEY_MODES.join(', ')}` }));
      return 1;
    }
  }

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

async function cmdPort(positional, flags) {
  const targetFile = typeof flags.analyze === 'string' ? flags.analyze : positional[0];
  if (!targetFile) {
    console.error(JSON.stringify({ status: 'error', message: 'Usage: node gelatin.mjs port --analyze <three-file.js>' }));
    return 1;
  }
  const { resolved, text } = await readTextLimited(targetFile);
  const report = analyzeThreeSource(text, path.basename(resolved));
  console.log(JSON.stringify(report, null, 2));
  return 0;
}

export async function runCli(argv = process.argv.slice(2)) {
  const [cmd, ...rest] = argv;
  const { positional, flags } = parseFlags(rest);

  if (!cmd || cmd === 'help' || cmd === '--help' || cmd === '-h') {
    console.log(HELP_TEXT);
    return 0;
  }

  try {
    switch (cmd) {
      case 'schema':
        return await cmdSchema(positional);
      case 'check':
        return await cmdCheck(positional, flags);
      case 'plan-patch':
        return await cmdPlanPatch(positional);
      case 'stills':
        return await cmdStills(positional, flags);
      case 'port':
        return await cmdPort(positional, flags);
      case 'mcp':
        startMcpServer();
        return null; // keep stdio event loop running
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

const isMain = process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
if (isMain) {
  const code = await runCli(process.argv.slice(2));
  if (typeof code === 'number') process.exit(code);
}
