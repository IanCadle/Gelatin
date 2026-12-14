// Policy R4 CI gate evaluator & §12 Blowout Tracker Markdown generator.
// Reads committed benchmark JSON offline — NEVER performs network calls to npm `three@latest`.
import fs from 'node:fs';
import path from 'node:path';
import { evaluatePolicyR4 } from './stats.mjs';

export const TRACKER_SPEC = [
  { id: 'P-01', name: '1,000 moving objects', kind: 'substantive', unit: 'ms' },
  { id: 'P-02', name: 'Meshlets, 1B tris', kind: 'substantive', unit: 'ms' },
  { id: 'P-03', name: 'Meshlets, 10B tris', kind: 'substantive', unit: 'ms' },
  { id: 'P-04', name: 'Meshlets, 500M tris', kind: 'substantive', unit: 'ms' },
  { id: 'P-05', name: '256 lights', kind: 'substantive', unit: 'ms' },
  { id: 'P-06', name: 'Meshlets 2M, far', kind: 'substantive', unit: 'ms' },
  { id: 'P-07', name: 'Meshlets 2M, mid', kind: 'substantive', unit: 'ms' },
  { id: 'P-08', name: 'Small scene, effects on', kind: 'substantive', unit: 'ms' },
  { id: 'P-09', name: 'Meshlets, 100M tris', kind: 'substantive', unit: 'ms' },
  { id: 'P-10', name: 'One ball (R4 near-floor)', kind: 'near-floor', unit: 'ms' },
  { id: 'P-11', name: 'Meshlets, 25M tris', kind: 'substantive', unit: 'ms' },
  { id: 'P-12', name: 'Small scene, effects off (R4 near-floor)', kind: 'near-floor', unit: 'ms' },
  { id: 'P-13', name: 'Meshlets 2M, close up', kind: 'substantive', unit: 'ms' },
  { id: 'P-14', name: 'Meshlet build, 125k tris', kind: 'substantive', unit: 'ms' },
  { id: 'P-15', name: '25M meshlets, shadows + textures', kind: 'substantive', unit: 'ms' },
  { id: 'P-16a', name: 'Time to first frame — cold cache (R4)', kind: 'first-frame', unit: 'ms', targetMs: 25 },
  { id: 'P-16b', name: 'Time to first frame — warm cache (R4)', kind: 'first-frame', unit: 'ms', targetMs: 12 },
  { id: 'P-17', name: 'Occluded city 25M (Hi-Z on)', kind: 'substantive', unit: 'ms' },
  { id: 'P-18', name: 'Add object cost', kind: 'substantive', unit: 'ms' },
  { id: 'P-19', name: 'Remove object cost', kind: 'substantive', unit: 'ms' },
  { id: 'P-20', name: 'Hide object cost', kind: 'substantive', unit: 'ms' },
  { id: 'P-21', name: 'Change texture cost', kind: 'substantive', unit: 'ms' },
  { id: 'P-22', name: 'Deform mesh cost', kind: 'substantive', unit: 'ms' },
  { id: 'P-23', name: '10,000 moving objects', kind: 'substantive', unit: 'ms' },
  { id: 'P-24', name: 'Download size, WebGPU + meshlets (Brotli-11)', kind: 'bundle', unit: 'KB' },
  { id: 'P-25', name: 'GPU memory, 25M textured scene (asset / total)', kind: 'vram', unit: 'MB' },
  { id: 'P-27', name: 'Moving object under TAA (textured bg)', kind: 'substantive', unit: 'ms' },
];

/** Extracts numeric major/minor version or Three revision (e.g. "^0.187.0" -> { raw: "0.187.0", revision: 187 }). */
export function parseThreeVersion(spec) {
  if (!spec) return { raw: null, revision: null };
  const s = String(spec).trim();
  const revMatch = /^r(\d+)$/i.exec(s);
  if (revMatch) return { raw: s, revision: Number(revMatch[1]) };
  const semver = /(\d+)\.(\d+)\.(\d+)/.exec(s);
  if (semver) return { raw: `${semver[1]}.${semver[2]}.${semver[3]}`, revision: Number(semver[2]) };
  return { raw: s, revision: null };
}

/** Compares the report's Three.js version against the pinned version in package.json (hermetic, offline). */
export function checkPinnedThreeVersion(report, rootDir) {
  const pkgPath = path.join(rootDir, 'package.json');
  let pinnedSpec = null;
  if (fs.existsSync(pkgPath)) {
    const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
    pinnedSpec = pkg.devDependencies?.three ?? pkg.dependencies?.three ?? null;
  }
  const pinned = parseThreeVersion(pinnedSpec);
  const reported = parseThreeVersion(report?.threeVersion ?? report?.runtime?.threeVersion);
  const match = !reported.revision || !pinned.revision || reported.revision === pinned.revision;
  return {
    pinnedSpec,
    pinnedRevision: pinned.revision,
    reportedVersion: reported.raw,
    reportedRevision: reported.revision,
    match,
    note: match
      ? `Pinned Three.js r${pinned.revision ?? '?'} (${pinnedSpec ?? 'unknown'}) matches report.`
      : `Pinned Three.js r${pinned.revision} (${pinnedSpec}) differs from report r${reported.revision} (${reported.raw}).`,
  };
}

function legacyRow(gVal, tVal, extra = {}) {
  if (!(gVal > 0) || !(tVal > 0)) return { unmeasured: true, ...extra };
  return {
    ok: true,
    gelatinMs: gVal,
    threeMs: tVal,
    wallRatio: tVal / gVal,
    ...extra,
  };
}

/** Extracts normalized row metrics from either v4.0 ABBA `report.rows` or legacy report + `perf.json`. */
export function extractTrackerRows(report, { perfReport = null } = {}) {
  const byId = new Map();

  // 1. Primary: v4.0 structured `report.rows` map (produced by upgraded bench-gpu-vs-three.mjs)
  if (report?.rows && typeof report.rows === 'object') {
    for (const [id, data] of Object.entries(report.rows)) {
      byId.set(id, data);
    }
  }

  // 2. Fallback: legacy gpu-bench-report.json + dist/shared/perf.json
  const l = report?.benchmark1_naniteLadder ?? {};
  const s2 = report?.benchmark2_matchedScene ?? {};
  const sh = report?.benchmark3_shadowedTexturedMeshlets25M ?? {};
  const ct = report?.benchmark4_occludedCity25M ?? {};
  const pb = report?.preprocessBuild ?? {};
  const pf = perfReport ?? {};

  const fallback = {
    'P-01': legacyRow(pf.perf_1000_moving?.gelatin?.ms, pf.perf_1000_moving?.three?.ms, {
      cpuRatio: (pf.perf_1000_moving?.three?.cpu && pf.perf_1000_moving?.gelatin?.cpu)
        ? pf.perf_1000_moving.three.cpu / pf.perf_1000_moving.gelatin.cpu : null,
    }),
    'P-02': legacyRow(l['1B']?.gelatin4Matched?.views?.overview?.wallMsPerFrame, l['1B']?.threeOccOff?.views?.overview?.wallMsPerFrame ?? l['1B']?.threeOccOn?.views?.overview?.wallMsPerFrame),
    'P-03': legacyRow(l['10B']?.gelatin4Matched?.views?.overview?.wallMsPerFrame, l['10B']?.threeOccOff?.views?.overview?.wallMsPerFrame ?? l['10B']?.threeOccOn?.views?.overview?.wallMsPerFrame),
    'P-04': legacyRow(l['500M']?.gelatin4Matched?.views?.overview?.wallMsPerFrame, l['500M']?.threeOccOff?.views?.overview?.wallMsPerFrame ?? l['500M']?.threeOccOn?.views?.overview?.wallMsPerFrame),
    'P-05': legacyRow(pf.perf_256_lights?.gelatin?.ms, pf.perf_256_lights?.three?.ms),
    'P-06': legacyRow(l['2M']?.gelatin4Matched?.views?.far?.wallMsPerFrame, l['2M']?.threeOccOff?.views?.far?.wallMsPerFrame ?? l['2M']?.threeOccOn?.views?.far?.wallMsPerFrame),
    'P-07': legacyRow(l['2M']?.gelatin4Matched?.views?.mid?.wallMsPerFrame, l['2M']?.threeOccOff?.views?.mid?.wallMsPerFrame ?? l['2M']?.threeOccOn?.views?.mid?.wallMsPerFrame),
    'P-08': legacyRow(s2.withPostEffects?.gelatin4?.wallMsPerFrame, s2.withPostEffects?.threeTuned?.wallMsPerFrame),
    'P-09': legacyRow(l['100M']?.gelatin4Matched?.views?.overview?.wallMsPerFrame, l['100M']?.threeOccOff?.views?.overview?.wallMsPerFrame ?? l['100M']?.threeOccOn?.views?.overview?.wallMsPerFrame),
    'P-10': legacyRow(pf.perf_one_ball?.gelatin?.ms, pf.perf_one_ball?.three?.ms, {
      cpuRatio: (pf.perf_one_ball?.three?.cpu && pf.perf_one_ball?.gelatin?.cpu)
        ? pf.perf_one_ball.three.cpu / pf.perf_one_ball.gelatin.cpu : null,
    }),
    'P-11': legacyRow(l['25M']?.gelatin4Matched?.views?.overview?.wallMsPerFrame, l['25M']?.threeOccOff?.views?.overview?.wallMsPerFrame ?? l['25M']?.threeOccOn?.views?.overview?.wallMsPerFrame),
    'P-12': legacyRow(s2.noPostEffects?.gelatin4?.wallMsPerFrame, s2.noPostEffects?.threeTuned?.wallMsPerFrame),
    'P-13': legacyRow(l['2M']?.gelatin4Matched?.views?.close?.wallMsPerFrame, l['2M']?.threeOccOff?.views?.close?.wallMsPerFrame ?? l['2M']?.threeOccOn?.views?.close?.wallMsPerFrame),
    'P-14': legacyRow(pb.gelatin4?.medianMs, pb.threejs?.medianMs),
    'P-15': legacyRow(sh.gelatin4?.views?.overview?.wallMsPerFrame, sh.threejs?.views?.overview?.wallMsPerFrame),
    'P-16a': legacyRow(pf.perf_first_frame?.gelatin?.ms, pf.perf_first_frame?.three?.ms),
    'P-17': legacyRow(ct.hizOn?.wallMsPerFrame, ct.threeHizOn?.wallMsPerFrame),
    'P-23': legacyRow(pf.perf_10000_moving?.gelatin?.ms, pf.perf_10000_moving?.three?.ms),
    'P-27': legacyRow(pf.perf_taa_moving_textured?.gelatin?.ms, pf.perf_taa_moving_textured?.three?.ms),
  };

  return TRACKER_SPEC.map((spec) => {
    const raw = byId.get(spec.id) ?? fallback[spec.id] ?? { unmeasured: true };
    const normalized = {
      id: spec.id,
      name: spec.name,
      kind: spec.kind,
      unit: spec.unit,
      targetMs: spec.targetMs,
      ...raw,
    };
    const verdict = evaluatePolicyR4(normalized);
    return { ...normalized, verdict };
  });
}

/** Evaluates a full benchmark report for `--gate` CI mode. */
export function evaluateGateReport(report, { rootDir = process.cwd(), perfReport = null, strictCi = false, requireAllMeasured = false } = {}) {
  const versionCheck = checkPinnedThreeVersion(report, rootDir);
  const rows = extractTrackerRows(report, { perfReport }).map((r) => ({
    ...r,
    verdict: evaluatePolicyR4(r, { strictCi }),
  }));

  const counts = { green: 0, yellow: 0, red: 0, unmeasured: 0 };
  for (const r of rows) counts[r.verdict.status] = (counts[r.verdict.status] ?? 0) + 1;

  const measuredCount = rows.length - counts.unmeasured;
  const allMeasuredGreen = measuredCount > 0 && counts.red === 0 && counts.yellow === 0;
  const passed = versionCheck.match && allMeasuredGreen && (!requireAllMeasured || counts.unmeasured === 0);

  return {
    passed,
    versionCheck,
    counts,
    measuredCount,
    totalRows: rows.length,
    rows,
  };
}

const fmtNum = (n, digits = 2) => (typeof n === 'number' && Number.isFinite(n) ? n.toFixed(digits) : '—');
const fmtRatio = (r, ci) => {
  if (!(r > 0)) return '—';
  if (ci && ci[0] > 0 && ci[1] > 0) return `${r.toFixed(2)}x [${ci[0].toFixed(2)}, ${ci[1].toFixed(2)}]`;
  return `${r.toFixed(2)}x`;
};

/** Generates a §12-style Markdown Blowout Tracker table from an evaluated gate result. */
export function formatGateMarkdown(evaluation, report = {}) {
  const lines = [
    '# Gelatin 4 vs Three.js — Automated Blowout Tracker (Policy R4)',
    '',
    `- **Generated:** ${new Date().toISOString()}`,
    `- **Report timestamp:** ${report.timestamp ?? 'unknown'}`,
    `- **Resolution:** ${report.resolution ?? 'unknown'} | **ABBA Runs:** ${report.runs ?? 'legacy'} | **Window:** ${report.windowMs ? `${report.windowMs} ms` : 'legacy'}`,
    `- **GPU:** ${report.gpu ? `${report.gpu.vendor} / ${report.gpu.architecture} / ${report.gpu.description || report.gpu.device}` : 'unknown'}`,
    `- **Three.js Version Check (offline pinned):** ${evaluation.versionCheck.match ? 'PASS' : 'MISMATCH'} — ${evaluation.versionCheck.note}`,
    `- **Score:** 🟢 ${evaluation.counts.green} · 🟡 ${evaluation.counts.yellow} · 🔴 ${evaluation.counts.red} · ⬜ ${evaluation.counts.unmeasured} (total ${evaluation.totalRows})`,
    '',
    '| ID | Test | Gelatin | Three.js | Ratio (95% CI) | CPU Ratio | GPU Ratio | rAF p95 (G / T) | Status | Notes |',
    '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |',
  ];

  for (const r of evaluation.rows) {
    let gCell = '—';
    let tCell = '—';
    let ratioCell = '—';
    if (r.kind === 'vram' && !r.unmeasured) {
      gCell = `${fmtNum(r.gelatinAssetMB, 1)} / ${fmtNum(r.gelatinTotalMB, 1)} MB`;
      tCell = `${fmtNum(r.threeAssetMB, 1)} / ${fmtNum(r.threeTotalMB, 1)} MB`;
      ratioCell = `asset ${fmtNum(r.assetRatio)}x / tot ${fmtNum(r.totalRatio)}x`;
    } else if (r.kind === 'bundle' && !r.unmeasured) {
      gCell = `${fmtNum(r.gelatinKB, 1)} KB`;
      tCell = `${fmtNum(r.threeKB, 1)} KB`;
      ratioCell = fmtRatio(r.wallRatio ?? r.ratio);
    } else if (!r.unmeasured) {
      gCell = `${fmtNum(r.gelatinMs, 3)} ${r.unit}`;
      tCell = `${fmtNum(r.threeMs, 3)} ${r.unit}`;
      ratioCell = fmtRatio(r.wallRatio, r.wallCi95);
    }
    const rafCell = (r.gelatinRafP95 != null || r.threeRafP95 != null)
      ? `${fmtNum(r.gelatinRafP95, 2)} / ${fmtNum(r.threeRafP95, 2)}`
      : '—';
    const reasonCell = String(r.verdict.reason ?? '').replace(/\s+/g, ' ').replace(/\|/g, '\\|').trim();
    lines.push(
      `| ${r.id} | ${r.name} | ${gCell} | ${tCell} | ${ratioCell} | ${fmtRatio(r.cpuRatio, r.cpuCi95)} | ${fmtRatio(r.gpuRatio, r.gpuCi95)} | ${rafCell} | ${r.verdict.icon} | ${reasonCell} |`,
    );
  }
  lines.push('');
  return lines.join('\n');
}
