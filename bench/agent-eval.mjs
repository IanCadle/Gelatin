#!/usr/bin/env node
// AI-Agent Authoring Benchmark Scaffolding (`bench:agent` — Gelatin 4 vs Three.js).
// Evaluates 30 deterministic 3D scene-authoring prompts with the same model on both engines:
//   - First-try syntax + lint/check pass rate
//   - Non-blank still / visual verification hook
//   - Prompt + completion tokens, retries, and lines of code
//   - Paired bootstrap 95% CI comparison via bench/stats.mjs
//
// Usage:
//   node bench/agent-eval.mjs --list
//   node bench/agent-eval.mjs --dry-run [--category lighting] [--limit 10] [--out dist/agent-eval-report.json]
//   node bench/agent-eval.mjs --runner ./my-llm-runner.mjs [--out dist/agent-eval-report.json]

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { ROOT, flag, option } from '../scripts/chrome.mjs';
import { aggregatePairedMetric, summarize } from './stats.mjs';

export const AGENT_EVAL_PROMPTS = [
  // 1. Primitives & Spatial Layout
  { id: 'A-01', category: 'primitives', title: 'Red sphere on studio floor', prompt: 'Create a 1 m radius metallic red sphere resting cleanly on a matte white 10x10 m floor at y=0, lit by a 45-degree sun and framed at 45 deg FOV.', checks: ['floor_contact', 'non_blank', 'no_overlap'] },
  { id: 'A-02', category: 'primitives', title: 'Three-tier pedestal stack', prompt: 'Stack three centered beveled boxes (widths 3 m, 2 m, 1 m; heights 0.5 m each) resting flush with zero gaps or interpenetration.', checks: ['stack_flush', 'no_overlap', 'non_blank'] },
  { id: 'A-03', category: 'primitives', title: 'Radial colonnade of 12 pillars', prompt: 'Arrange 12 cylindrical marble pillars (radius 0.25 m, height 4 m) evenly on a 6 m radius circle with a ring architrave on top.', checks: ['radial_symmetry', 'no_overlap', 'non_blank'] },

  // 2. Mechanical Constraints & Pins
  { id: 'A-04', category: 'constraints', title: 'Meshed 3-gear train', prompt: 'Create three involute gears (36, 24, 18 teeth, module 0.01 m) meshed tangentially with aligned tooth phases and zero overlap.', checks: ['gear_mesh', 'no_overlap', 'non_blank'] },
  { id: 'A-05', category: 'constraints', title: 'Span bridge between abutments', prompt: 'Place two stone abutments 10 m apart along X and span a 2.5 m wide timber deck cleanly between their inner faces.', checks: ['span_exact', 'no_overlap', 'non_blank'] },
  { id: 'A-06', category: 'constraints', title: 'Pin-protected widening edit', prompt: 'Widen a 2 m walkway to 3.6 m without colliding with a pinned lamp post 1.8 m off center; expand asymmetrically to preserve 0.5 m clearance.', checks: ['pin_clearance', 'no_overlap', 'non_blank'] },

  // 3. Procedural Materials & Fields
  { id: 'A-07', category: 'materials', title: 'Brushed brass vs matte basalt', prompt: 'Render two side-by-side spheres: anisotropic brushed brass (metalness 0.92, roughness 0.22) and matte rough basalt (roughness 0.88).', checks: ['material_contrast', 'non_blank'] },
  { id: 'A-08', category: 'materials', title: 'Height-blended snow mountain shader', prompt: 'Author a procedural surface material that blends dark slate rock on steep slopes into bright snow above y=2.5 m using smoothstep and 3D FBM noise.', checks: ['field_compile', 'non_blank'] },
  { id: 'A-09', category: 'materials', title: 'Clear glass carafe over checkerboard', prompt: 'Place a transmissive glass cylinder (ior 1.5, roughness 0.04) in front of a high-contrast colored checkerboard backdrop.', checks: ['transmission_visible', 'non_blank'] },

  // 4. Lighting & Shadows
  { id: 'A-10', category: 'lighting', title: 'Off-screen shadow caster', prompt: 'Frame a lit floor where a box positioned just outside the camera frustum casts a crisp directional shadow across the center of the view.', checks: ['shadow_present', 'non_blank'] },
  { id: 'A-11', category: 'lighting', title: 'Gallery with 64 colored point lights', prompt: 'Illuminate a 24x24 m dark floor using an 8x8 grid of warm and cool point lights at y=0.8 m with soft inverse-square falloff.', checks: ['multi_light', 'non_blank'] },
  { id: 'A-12', category: 'lighting', title: 'Dramatic spotlight museum plinth', prompt: 'Light a central bronze torus on a dark pedestal using a tight overhead spotlight casting shadows onto the floor.', checks: ['spot_shadow', 'non_blank'] },

  // 5. Outdoor Nature & Scatter
  { id: 'A-13', category: 'outdoor', title: 'Eroded coastal hill with rocks', prompt: 'Generate a 65x65 eroded heightfield island surrounded by water at y=0 and scatter 80 craggy boulders seated on the terrain surface.', checks: ['terrain_seated', 'non_blank'] },
  { id: 'A-14', category: 'outdoor', title: 'Meadow with 10,000 grass blades', prompt: 'Build a gently rolling meadow covered with 10,000 instanced wind-animated grass blades oriented upright on the terrain.', checks: ['scatter_packed', 'non_blank'] },
  { id: 'A-15', category: 'outdoor', title: 'Golden-hour cliff overlook', prompt: 'Create a warm sunset coastal scene (low sun elevation 12 deg, mild atmospheric fog) looking out across a dark cliff toward the horizon.', checks: ['sunset_sky', 'non_blank'] },

  // 6. Architectural Interiors
  { id: 'A-16', category: 'interior', title: 'Sunlit minimalist room with window', prompt: 'Construct a 6x3x6 m room with a recessed window opening on the east wall allowing a slanted sunbeam to hit the wood floor.', checks: ['interior_bounds', 'sun_aperture', 'non_blank'] },
  { id: 'A-17', category: 'interior', title: 'Walkable corridor with doorway clearance', prompt: 'Build two adjacent rooms connected by a 1.1 m wide, 2.2 m tall doorway with furniture arranged so a 0.35 m radius capsule can walk through.', checks: ['walkable_path', 'no_overlap', 'non_blank'] },
  { id: 'A-18', category: 'interior', title: 'Studio product sweep with soft lighting', prompt: 'Place a brushed metal trophy on a neutral grey studio sweep illuminated by balanced key, fill, and rim lighting.', checks: ['studio_lighting', 'non_blank'] },

  // 7. Animation & Skinning
  { id: 'A-19', category: 'animation', title: 'Orbiting solar system', prompt: 'Animate a central glowing sun with three orbiting planets at distinct angular speeds and axial tilts, steppable deterministically by dt.', checks: ['deterministic_step', 'non_blank'] },
  { id: 'A-20', category: 'animation', title: 'Pendulum clock escapement', prompt: 'Build an articulated pendulum swinging sinusoidally around a top pivot with a synchronized rotating gear wheel.', checks: ['pivot_hinge', 'deterministic_step', 'non_blank'] },
  { id: 'A-21', category: 'animation', title: 'Keyframed camera flythrough', prompt: 'Animate a smooth camera path orbiting a central sculpture over 4 seconds while keeping the sculpture framed.', checks: ['camera_track', 'non_blank'] },

  // 8. Live Edits & Interaction
  { id: 'A-22', category: 'live-edit', title: 'Live object spawn and color swap', prompt: 'Mount a scene with one red sphere, then dynamically change its color to green and add a blue cube at x=2 without rebuilding the whole scene.', checks: ['live_update', 'non_blank'] },
  { id: 'A-23', category: 'live-edit', title: 'Pickable object inspector', prompt: 'Render three separated colored spheres and implement click/coordinate picking returning the exact object id under screen pixel (x, y).', checks: ['pick_hit', 'non_blank'] },
  { id: 'A-24', category: 'live-edit', title: 'Dynamic visibility toggle and mesh swap', prompt: 'Start with a 5x5 grid of cubes, hide the diagonal cubes, and swap the center cube mesh to a sphere at runtime.', checks: ['live_visibility', 'live_mesh_swap', 'non_blank'] },

  // 9. Stylized & Emissive
  { id: 'A-25', category: 'stylized', title: 'Neon cyberpunk alley sign', prompt: 'Create a dark glossy rain-slicked floor reflecting bright cyan and magenta emissive geometric bars with subtle bloom.', checks: ['emissive_bloom', 'non_blank'] },
  { id: 'A-26', category: 'stylized', title: 'Low-poly faceted crystal cluster', prompt: 'Generate a cluster of 7 flat-shaded angular crystal prisms rising at varied angles from a dark stone base.', checks: ['flat_normals', 'non_blank'] },
  { id: 'A-27', category: 'stylized', title: 'Matte clay architectural massing', prompt: 'Render a stepped architectural courtyard entirely in matte warm clay (roughness 0.95) with clean soft ambient occlusion and directional sun.', checks: ['clay_matte', 'non_blank'] },

  // 10. Camera, Views & Precision
  { id: 'A-28', category: 'camera', title: 'Orthographic architectural elevation', prompt: 'Render two identical spheres separated by 8 m in depth using an orthographic camera so both project to the exact same screen diameter.', checks: ['ortho_equal_size', 'non_blank'] },
  { id: 'A-29', category: 'camera', title: 'Picture-in-picture dual viewport', prompt: 'Display a main perspective camera view of a scene alongside a top-right inset viewport showing a rear camera angle.', checks: ['multi_view', 'non_blank'] },
  { id: 'A-30', category: 'camera', title: 'High-precision far-from-origin scene', prompt: 'Place a 1 m cube at world coordinate x=100,000 m and smoothly pan the camera past it without vertex jitter.', checks: ['far_origin_stable', 'non_blank'] },
];

/** Scores a single prompt submission for one engine. */
export function scoreSubmission({
  id,
  engine,
  code = '',
  tokensIn = 0,
  tokensOut = 0,
  retries = 0,
  lintOk = false,
  stillOk = false,
  error = null,
}) {
  const passed = Boolean(lintOk && stillOk && !error);
  const firstTryPass = passed && retries === 0;
  const loc = code ? code.split(/\r?\n/).filter((l) => l.trim().length > 0).length : 0;
  const tokensTotal = Math.max(0, Number(tokensIn) || 0) + Math.max(0, Number(tokensOut) || 0);
  return {
    id,
    engine,
    passed,
    firstTryPass,
    lintOk: Boolean(lintOk),
    stillOk: Boolean(stillOk),
    retries: Math.max(0, Number(retries) || 0),
    tokensIn: Math.max(0, Number(tokensIn) || 0),
    tokensOut: Math.max(0, Number(tokensOut) || 0),
    tokensTotal,
    loc,
    error: error ? String(error) : null,
  };
}

/** Aggregates paired Gelatin vs Three.js prompt submissions into a scoreboard with bootstrap 95% CIs. */
export function evaluateAgentBenchmark(pairs) {
  const valid = pairs.filter((p) => p?.gelatin && p?.three);
  const n = valid.length;
  const rate = (arr, pred) => (arr.length ? Number((arr.filter(pred).length / arr.length).toFixed(4)) : 0);

  const gList = valid.map((p) => p.gelatin);
  const tList = valid.map((p) => p.three);
  const tokenCmp = aggregatePairedMetric(
    tList.map((r) => Math.max(1, r.tokensTotal)),
    gList.map((r) => Math.max(1, r.tokensTotal)),
  );
  const locCmp = aggregatePairedMetric(
    tList.map((r) => Math.max(1, r.loc)),
    gList.map((r) => Math.max(1, r.loc)),
  );

  return {
    promptCount: n,
    gelatin: {
      firstTryPassRate: rate(gList, (r) => r.firstTryPass),
      passRate: rate(gList, (r) => r.passed),
      tokens: summarize(gList.map((r) => r.tokensTotal)),
      retries: summarize(gList.map((r) => r.retries)),
      loc: summarize(gList.map((r) => r.loc)),
    },
    three: {
      firstTryPassRate: rate(tList, (r) => r.firstTryPass),
      passRate: rate(tList, (r) => r.passed),
      tokens: summarize(tList.map((r) => r.tokensTotal)),
      retries: summarize(tList.map((r) => r.retries)),
      loc: summarize(tList.map((r) => r.loc)),
    },
    tokenEfficiencyRatio: tokenCmp.medianRatio ? Number(tokenCmp.medianRatio.toFixed(2)) : null,
    tokenEfficiencyCi95: tokenCmp.ci95 ? tokenCmp.ci95.map((v) => Number(v.toFixed(2))) : null,
    locEfficiencyRatio: locCmp.medianRatio ? Number(locCmp.medianRatio.toFixed(2)) : null,
    locEfficiencyCi95: locCmp.ci95 ? locCmp.ci95.map((v) => Number(v.toFixed(2))) : null,
  };
}

/** Deterministic offline dry-run verifying prompt schema, unique IDs, and scoring pipeline. */
export function runDryRun(prompts = AGENT_EVAL_PROMPTS) {
  const seen = new Set();
  for (const p of prompts) {
    if (!p.id || seen.has(p.id)) throw new Error(`Duplicate or missing prompt id: ${p.id}`);
    seen.add(p.id);
    if (!p.prompt || !p.category || !Array.isArray(p.checks) || !p.checks.length) {
      throw new Error(`Invalid prompt spec for ${p.id}`);
    }
  }
  const pairs = prompts.map((p) => ({
    id: p.id,
    gelatin: scoreSubmission({ id: p.id, engine: 'gelatin', code: '// dry-run stub\n', tokensIn: 100, tokensOut: 100, retries: 0, lintOk: true, stillOk: true }),
    three: scoreSubmission({ id: p.id, engine: 'three', code: '// dry-run stub\n// line 2\n', tokensIn: 100, tokensOut: 100, retries: 0, lintOk: true, stillOk: true }),
  }));
  return { mode: 'dry-run', validPrompts: prompts.length, summary: evaluateAgentBenchmark(pairs), pairs };
}

// CLI entry point (zero side effects when imported as a module)
const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
if (isMain) {
  const cat = option('--category', null);
  const limit = Number(option('--limit', AGENT_EVAL_PROMPTS.length));
  const selected = AGENT_EVAL_PROMPTS
    .filter((p) => !cat || p.category === cat)
    .slice(0, Math.max(1, limit));

  if (flag('--list')) {
    for (const p of selected) console.log(`${p.id}  [${p.category.padEnd(11)}]  ${p.title}`);
    process.exit(0);
  }

  const runnerPath = option('--runner', null);
  let output;
  if (runnerPath) {
    const mod = await import(pathToFileURL(path.resolve(ROOT, runnerPath)).href);
    if (typeof mod.evaluatePrompt !== 'function') {
      throw new Error(`Runner ${runnerPath} must export async function evaluatePrompt(prompt, engine).`);
    }
    const pairs = [];
    for (const p of selected) {
      const gelatin = scoreSubmission({ id: p.id, engine: 'gelatin', ...(await mod.evaluatePrompt(p, 'gelatin')) });
      const three = scoreSubmission({ id: p.id, engine: 'three', ...(await mod.evaluatePrompt(p, 'three')) });
      pairs.push({ id: p.id, gelatin, three });
    }
    output = { mode: 'live', timestamp: new Date().toISOString(), runner: runnerPath, summary: evaluateAgentBenchmark(pairs), pairs };
  } else {
    output = { ...runDryRun(selected), timestamp: new Date().toISOString() };
  }

  const outPath = path.resolve(ROOT, option('--out', path.join('dist', 'agent-eval-report.json')));
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(output, null, 2) + '\n', 'utf8');
  console.log(`bench:agent (${output.mode}): ${output.summary.promptCount} prompts evaluated -> ${outPath}`);
}
