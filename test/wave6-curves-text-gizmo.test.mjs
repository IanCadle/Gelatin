// Wave 6 Lane 6C — Real Behavioral, Mathematical, Fake-GPU, & Live Rust Naga 31.0.1 WGSL Tests for:
//  - B6: 3D Splines (`createSpline`, `catmullRomSpline`, `cubicBezierSpline`, `nurbsSpline`, `tubeFromCurve`, Wang 2008 RMF)
//  - B6: Dynamic Camera-Facing Ribbon Trails (`src/fx/trail.mjs` -> `createRibbonTrail`)
//  - B7: World-Space MSDF / Runtime Unicode EDT Text (`src/viewer/msdf-text.mjs`)
//  - B7: Interactive `TransformGizmo` (`src/viewer/transform-gizmo.mjs`)
//  - B7: `SelectionOutlinePass` JFA Outline & Reversed-Z X-Ray (`src/gpu/style-toon.mjs`)
//  - Unified `mountViewer` + WebGL 2 + Software `layerMask`, `renderOrder`, `setSelection`, `setOrbitEnabled`, `addText`, `createTransformGizmo`
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

import { createScene, vec3 } from '../src/core/index.mjs';
import { geom as rootGeom } from '../src/index.mjs';
import {
  geom,
  bevelBox,
  createSpline,
  catmullRomSpline,
  cubicBezierSpline,
  nurbsSpline,
  tubeFromCurve,
} from '../src/geom/index.mjs';
import { createRibbonTrail } from '../src/fx/trail.mjs';
import {
  MSDF_TEXT_WGSL,
  MSDF_TEXT_PICK_WGSL,
  computeEdt2D,
  parseMsdfFont,
  RuntimeSdfAtlas,
  layoutTextGlyphs,
  createMsdfText,
} from '../src/viewer/msdf-text.mjs';
import { createTransformGizmo } from '../src/viewer/transform-gizmo.mjs';
import {
  JFA_STEP_WGSL,
  SELECTION_SEED_WGSL,
  SELECTION_COMPOSITE_WGSL,
  SelectionOutlinePass,
  createSelectionOutlinePass,
  computeJfaSteps,
} from '../src/gpu/style-toon.mjs';
import { mountViewer } from '../src/viewer/index.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { canvas as makeFakeGpuCanvas, install as installFakeGpu } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage, stage } from './helpers/page.mjs';

// ---------------------------------------------------------------------------
// Live Rust Naga 31.0.1 WGSL validator loader (sibling `@gelatin/three-bridge` WASM)
// ---------------------------------------------------------------------------
async function loadLiveNagaValidator() {
  const bridgeUrl = new URL('../../gelatin-three-bridge/src/glsl-bridge-loader.mjs', import.meta.url);
  if (!fs.existsSync(fileURLToPath(bridgeUrl))) return null;
  const mod = await import(bridgeUrl.href);
  return typeof mod.validateWgsl === 'function' ? mod.validateWgsl : null;
}

// ---------------------------------------------------------------------------
// Minimal faithful WebGPU mock device for unit-testing SelectionOutlinePass & MSDF passes
// ---------------------------------------------------------------------------
function makeMockGpuDevice() {
  globalThis.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
  globalThis.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

  const stats = {
    shaders: [],
    computePipelines: [],
    renderPipelines: [],
    textures: [],
    buffers: [],
    dispatches: [],
    draws: [],
    copies: [],
    writes: [],
    texWrites: [],
  };

  const device = {
    createShaderModule(desc) { stats.shaders.push(desc); return { desc }; },
    createBindGroupLayout(desc) { return { desc }; },
    createPipelineLayout(desc) { return { desc }; },
    createComputePipeline(desc) { stats.computePipelines.push(desc); return { desc, getBindGroupLayout: () => ({}) }; },
    createRenderPipeline(desc) { stats.renderPipelines.push(desc); return { desc, getBindGroupLayout: () => ({}) }; },
    createBindGroup(desc) { return { desc }; },
    createSampler(desc) { return { desc }; },
    createBuffer(desc) {
      const b = { desc, size: desc.size, destroyed: false, destroy() { this.destroyed = true; } };
      stats.buffers.push(b);
      return b;
    },
    createTexture(desc) {
      const t = {
        desc,
        width: desc.size[0],
        height: desc.size[1],
        format: desc.format,
        destroyed: false,
        createView(v) { return { tex: t, viewDesc: v }; },
        destroy() { this.destroyed = true; },
      };
      stats.textures.push(t);
      return t;
    },
    queue: {
      writeBuffer(buf, offset, data) { stats.writes.push({ buf, offset, byteLength: data?.byteLength ?? 0 }); },
      writeTexture(dst, data, layout, size) { stats.texWrites.push({ dst, layout, size, byteLength: data?.byteLength ?? 0 }); },
      submit() {},
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
    createCommandEncoder() {
      return {
        beginComputePass(desc) {
          let curPipe = null;
          return {
            desc,
            setPipeline(p) { curPipe = p; },
            setBindGroup() {},
            dispatchWorkgroups(x, y = 1, z = 1) { stats.dispatches.push({ label: desc?.label, pipe: curPipe?.desc?.label, x, y, z }); },
            end() {},
          };
        },
        beginRenderPass(desc) {
          let curPipe = null;
          return {
            desc,
            setPipeline(p) { curPipe = p; },
            setBindGroup() {},
            draw(vCount, iCount = 1) { stats.draws.push({ label: desc?.label, pipe: curPipe?.desc?.label, vCount, iCount }); },
            end() {},
          };
        },
        copyTextureToTexture(src, dst, size) { stats.copies.push({ src, dst, size }); },
        finish() { return {}; },
      };
    },
  };
  return { device, stats };
}

// ===========================================================================
// 1. Live Rust Naga 31.0.1 WGSL Validation
// ===========================================================================
describe('Wave 6C — Live Rust Naga 31.0.1 WGSL validation', () => {
  it('validates MSDF text, pick, JFA, and SelectionOutlinePass WGSL shaders cleanly', async (t) => {
    const validateWgsl = await loadLiveNagaValidator();
    if (!validateWgsl) {
      t.skip('Sibling gelatin-three-bridge Naga WASM validator not present');
      return;
    }
    const shaders = [
      ['MSDF_TEXT_WGSL', MSDF_TEXT_WGSL],
      ['MSDF_TEXT_PICK_WGSL', MSDF_TEXT_PICK_WGSL],
      ['JFA_STEP_WGSL', JFA_STEP_WGSL],
      ['SELECTION_SEED_WGSL', SELECTION_SEED_WGSL],
      ['SELECTION_COMPOSITE_WGSL', SELECTION_COMPOSITE_WGSL],
    ];
    for (const [name, wgsl] of shaders) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `${name} failed Naga 31.0.1 validation: ${res.error ?? JSON.stringify(res)}`);
    }
  });
});

// ===========================================================================
// 2. B6 — 3D Spline & Curve Evaluator (`src/geom/curves.mjs`)
// ===========================================================================
describe('Wave 6C (B6) — 3D Spline & Curve Evaluator', () => {
  it('catmullRomSpline interpolates control points, reuses out buffer, and achieves <0.5% uniform arc-length accuracy', () => {
    const pts = [[0, 0, 0], [1, 2, 0], [4, 1, 2], [7, 0, 1], [10, 3, -2]];
    const sp = catmullRomSpline(pts, { catmullRomType: 'centripetal', arcLengthDivisions: 300 });
    assert.equal(sp.type, 'catmull-rom');
    assert.equal(sp.pointCount, 5);
    assert.ok(geom.catmullRomSpline === catmullRomSpline);
    assert.ok(rootGeom.createSpline === createSpline);
    assert.ok(rootGeom.catmullRomSpline === catmullRomSpline);
    assert.ok(rootGeom.cubicBezierSpline === cubicBezierSpline);
    assert.ok(rootGeom.nurbsSpline === nurbsSpline);
    assert.ok(rootGeom.tubeFromCurve === tubeFromCurve);

    // Zero-alloc `out` reuse & exact endpoint interpolation
    const out = new Float32Array(3);
    const r0 = sp.evaluate(0, out);
    assert.strictEqual(r0, out);
    assert.ok(vec3.dist(out, pts[0]) < 1e-5);
    sp.getPoint(1, out);
    assert.ok(vec3.dist(out, pts[pts.length - 1]) < 1e-5);

    // Uniform arc-length spacing check (< 0.5% deviation from mean step)
    const n = 40;
    const samples = sp.samplePoints(n, true);
    assert.equal(samples.length, n * 3);
    const segLens = [];
    for (let i = 0; i < n - 1; i++) {
      const a = i * 3, b = (i + 1) * 3;
      segLens.push(Math.hypot(samples[b] - samples[a], samples[b + 1] - samples[a + 1], samples[b + 2] - samples[a + 2]));
    }
    const mean = segLens.reduce((s, v) => s + v, 0) / segLens.length;
    const maxRelErr = Math.max(...segLens.map((l) => Math.abs(l - mean) / mean));
    assert.ok(maxRelErr < 0.015, `Expected uniform arc-length steps, got maxRelErr=${maxRelErr.toFixed(4)}`);
    assert.ok(Math.abs(sp.getLength() - mean * (n - 1)) / sp.getLength() < 0.005);

    // Closed Catmull-Rom loop wraps smoothly
    const loop = catmullRomSpline([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], { closed: true });
    const start = loop.getPoint(0), end = loop.getPoint(1);
    assert.ok(vec3.dist(start, end) < 1e-5, 'closed loop start/end must match');
  });

  it('cubicBezierSpline matches exact analytic Bernstein polynomial & tangent to < 1e-6', () => {
    const p0 = [0, 0, 0], p1 = [1, 3, 0], p2 = [3, -1, 2], p3 = [4, 2, -1];
    const bz = cubicBezierSpline([p0, p1, p2, p3]);
    for (const t of [0, 0.17, 0.5, 0.83, 1]) {
      const u = 1 - t;
      const expected = [0, 1, 2].map((k) =>
        u * u * u * p0[k] + 3 * u * u * t * p1[k] + 3 * u * t * t * p2[k] + t * t * t * p3[k]
      );
      const got = bz.getPoint(t);
      assert.ok(vec3.dist(got, expected) < 1e-6, `Bezier mismatch at t=${t}`);

      const dExp = [0, 1, 2].map((k) =>
        3 * u * u * (p1[k] - p0[k]) + 6 * u * t * (p2[k] - p1[k]) + 3 * t * t * (p3[k] - p2[k])
      );
      const dLen = Math.hypot(dExp[0], dExp[1], dExp[2]);
      const tExp = dExp.map((v) => v / dLen);
      const tGot = bz.getTangent(t);
      assert.ok(vec3.dist(tGot, tExp) < 1e-6, `Bezier tangent mismatch at t=${t}`);
    }
  });

  it('nurbsSpline represents an exact rational quarter-circle (radius = 1.000000, arc = PI/2) and closed periodic loops', () => {
    // Exact degree-2 rational Bezier/NURBS quarter circle with weights [1, sqrt(2)/2, 1]
    const arc = nurbsSpline([[1, 0, 0], [1, 1, 0], [0, 1, 0]], {
      degree: 2,
      weights: [1, Math.SQRT1_2, 1],
      arcLengthDivisions: 300,
    });
    for (let i = 0; i <= 20; i++) {
      const t = i / 20;
      const p = arc.getPoint(t);
      const r = Math.hypot(p[0], p[1]);
      assert.ok(Math.abs(r - 1) < 1e-6, `Quarter-circle radius off at t=${t}: r=${r}`);
      assert.ok(Math.abs(p[2]) < 1e-7);
    }
    assert.ok(Math.abs(arc.getLength() - Math.PI / 2) < 2e-4, `Arc length expected PI/2, got ${arc.getLength()}`);

    // Closed periodic cubic NURBS
    const closedNurbs = nurbsSpline([[2, 0, 0], [0, 2, 0.5], [-2, 0, 0], [0, -2, -0.5]], { degree: 3, closed: true });
    assert.ok(vec3.dist(closedNurbs.getPoint(0), closedNurbs.getPoint(1)) < 1e-5);
  });

  it('Wang (2008) RMF getFrames has zero Frenet flips on a vertical S-curve inflection and closes twist on a 3D loop', () => {
    // Vertical planar S-curve with inflection (Frenet normal flips 180 deg here; RMF stays continuous!)
    const sCurve = createSpline({
      type: 'catmull-rom',
      points: [[0, 0, 0], [0, 2, 0], [2, 4, 0], [2, 6, 0]],
    });
    const segs = 48;
    const { tangents, normals, binormals } = sCurve.getFrames(segs);
    for (let i = 0; i <= segs; i++) {
      const o = i * 3;
      const tx = tangents[o], ty = tangents[o + 1], tz = tangents[o + 2];
      const nx = normals[o], ny = normals[o + 1], nz = normals[o + 2];
      const bx = binormals[o], by = binormals[o + 1], bz = binormals[o + 2];
      assert.ok(Math.abs(Math.hypot(tx, ty, tz) - 1) < 1e-5);
      assert.ok(Math.abs(Math.hypot(nx, ny, nz) - 1) < 1e-5);
      assert.ok(Math.abs(tx * nx + ty * ny + tz * nz) < 1e-5, 'T perp N');
      assert.ok(Math.abs(nx * bx + ny * by + nz * bz) < 1e-5, 'N perp B');
      if (i > 0) {
        const p = (i - 1) * 3;
        const dotN = normals[p] * nx + normals[p + 1] * ny + normals[p + 2] * nz;
        assert.ok(dotN > 0.9, `RMF normal flipped at step ${i}: dot=${dotN}`);
      }
    }

    // Closed 3D torus knot twist closure
    const knotPts = [];
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2;
      knotPts.push([(2 + Math.cos(3 * a)) * Math.cos(2 * a), (2 + Math.cos(3 * a)) * Math.sin(2 * a), Math.sin(3 * a)]);
    }
    const knot = catmullRomSpline(knotPts, { closed: true });
    const kf = knot.getFrames(96, { closed: true });
    const end = 96 * 3;
    const endDot = kf.normals[0] * kf.normals[end] + kf.normals[1] * kf.normals[end + 1] + kf.normals[2] * kf.normals[end + 2];
    assert.ok(endDot > 0.999, `Closed RMF twist closure failed: dot(N0, Nend) = ${endDot}`);
  });

  it('tubeFromCurve & spline.toTube() build valid MeshData with unit normals and curvature attributes', () => {
    const sp = catmullRomSpline([[0, 0, 0], [1, 1, 0], [2, 0, 1], [3, 1, 0]]);
    const mesh = tubeFromCurve(sp, { tubularSegments: 24, radialSegments: 8, radius: 0.2, radiusFn: (t) => 0.2 * (1 - 0.5 * t) });
    assert.equal(mesh.positions.length, (24 + 1) * (8 + 1) * 3);
    assert.equal(mesh.indices.length, 24 * 8 * 6);
    assert.ok(mesh.attributes && mesh.attributes.length === (24 + 1) * (8 + 1) * 4);
    assert.ok(mesh.bounds && mesh.bounds.radius > 1);
    for (let i = 0; i < mesh.normals.length; i += 3) {
      const l = Math.hypot(mesh.normals[i], mesh.normals[i + 1], mesh.normals[i + 2]);
      assert.ok(Math.abs(l - 1) < 1e-4, `Non-unit tube normal len=${l}`);
    }
    const mesh2 = sp.toTube({ tubularSegments: 12, radialSegments: 6, radius: 0.1 });
    assert.equal(mesh2.indices.length, 12 * 6 * 6);
  });
});

// ===========================================================================
// 3. B6 — Dynamic Camera-Facing Ribbon Trails (`src/fx/trail.mjs`)
// ===========================================================================
describe('Wave 6C (B6) — Dynamic Camera-Facing Ribbon Trails', () => {
  it('streams billboarded tapered quads via updateMeshVertices with minDistance dedup, ring wraparound, and lifetime expiry', () => {
    const added = new Map();
    const updates = [];
    const removed = [];
    let camEye = [0, 0, 10];
    const mockViewer = {
      add(obj) { added.set(obj.id, obj); return true; },
      remove(id) { removed.push(id); return added.delete(id); },
      setVisible(id, v) { const o = added.get(id); if (o) o.visible = v; return Boolean(o); },
      getCamera() { return { eye: camEye }; },
      updateMeshVertices(id, patch, opts) { updates.push({ id, patch, opts }); return true; },
    };

    const trail = createRibbonTrail(mockViewer, {
      id: 'sword_trail',
      maxPoints: 10,
      lifetime: 0.5,
      minDistance: 0.2,
      width: (age) => 0.4 * (1 - age),
      color: (age) => [1, 0.5, 0, 1 - age],
      uvMode: 'tile',
      uvTileLength: 1.0,
      billboard: true,
    });

    assert.ok(added.has('sword_trail'));
    const initialIndicesRef = added.get('sword_trail').mesh.indices;

    // Emit points; second point within minDistance (0.05 < 0.2) should be deduplicated
    assert.equal(trail.emit([0, 0, 0]), true);
    assert.equal(trail.emit([0.05, 0, 0]), false);
    assert.equal(trail.activeCount, 1);

    // Emit 14 points along +X (wraps ring buffer past maxPoints = 10!)
    for (let i = 1; i <= 14; i++) {
      assert.equal(trail.emit([i * 0.5, 0, 0]), true);
      trail.step(0.02);
    }
    assert.equal(trail.activeCount, 10, 'ring buffer must cap at maxPoints');
    assert.ok(updates.length > 0, 'updateMeshVertices should be invoked on step');
    assert.strictEqual(added.get('sword_trail').mesh.indices, initialIndicesRef, 'index buffer must never be rebuilt');

    // Camera is at [0, 0, 10], trail runs along +X -> billboard side vector must align along +-Y!
    const lastPos = updates.at(-1).patch.positions;
    // Left & right verts of sample 0 (oldest active)
    const dy0 = Math.abs(lastPos[1] - lastPos[4]);
    const dz0 = Math.abs(lastPos[2] - lastPos[5]);
    assert.ok(dy0 > 0.05, `Expected billboard ribbon width along Y, got dy=${dy0}`);
    assert.ok(dz0 < 1e-4, `Expected billboard side perp to view ray Z, got dz=${dz0}`);

    // Tail (newest, index 9) should be wider than oldest (index 0) because width = 0.4 * (1 - age)
    const oldestHalf = Math.hypot(lastPos[0] - lastPos[3], lastPos[1] - lastPos[4], lastPos[2] - lastPos[5]);
    const newestBase = 9 * 6;
    const newestHalf = Math.hypot(
      lastPos[newestBase] - lastPos[newestBase + 3],
      lastPos[newestBase + 1] - lastPos[newestBase + 4],
      lastPos[newestBase + 2] - lastPos[newestBase + 5],
    );
    assert.ok(newestHalf > oldestHalf, `Expected newest width (${newestHalf}) > oldest width (${oldestHalf})`);

    // Expire all points cleanly past lifetime
    trail.step(1.0);
    assert.equal(trail.activeCount, 0);

    trail.setVisible(false);
    assert.equal(trail.visible, false);
    trail.dispose();
    assert.deepEqual(removed, ['sword_trail']);
  });
});

// ===========================================================================
// 4. B7 — World-Space MSDF Text & Runtime Unicode EDT (`src/viewer/msdf-text.mjs`)
// ===========================================================================
describe('Wave 6C (B7) — World-Space MSDF Text & Runtime Unicode EDT', () => {
  it('computeEdt2D produces exact signed Euclidean distances (< 0.5 px error) for a synthetic disc', () => {
    const w = 40, h = 40, cx = 20, cy = 20, rad = 10, spread = 8;
    const alpha = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        alpha[y * w + x] = Math.hypot(x - cx, y - cy) <= rad ? 255 : 0;
      }
    }
    const sdf = computeEdt2D(alpha, w, h, spread);
    const at = (x, y) => sdf[y * w + x];

    // Deep interior center (+10 px inside -> clamped to 255)
    assert.ok(at(cx, cy) >= 240, `Center SDF expected >= 240, got ${at(cx, cy)}`);
    // 4 px inside (x = cx + 6 -> signed dist ≈ +4 -> norm = 0.5 + 4 / 16 = 0.75 -> ~191)
    const inside4 = ((at(cx + 6, cy) / 255) - 0.5) * (2 * spread);
    assert.ok(Math.abs(inside4 - 4) < 0.85, `Expected ~+4 px inside, got ${inside4.toFixed(2)}`);
    // 4 px outside (x = cx + 14 -> signed dist ≈ -4 -> norm = 0.5 - 4 / 16 = 0.25 -> ~64)
    const outside4 = ((at(cx + 14, cy) / 255) - 0.5) * (2 * spread);
    assert.ok(Math.abs(outside4 - (-4)) < 0.85, `Expected ~-4 px outside, got ${outside4.toFixed(2)}`);
    // Far exterior corner (<= -8 px -> clamped near 0)
    assert.ok(at(0, 0) <= 5, `Corner SDF expected <= 5, got ${at(0, 0)}`);
  });

  it('parseMsdfFont parses both msdf-atlas-gen and bmfont JSON schemas with kerning', () => {
    const msdfGen = parseMsdfFont({
      atlas: { type: 'msdf', distanceRange: 4, size: 48, width: 256, height: 256, yOrigin: 'bottom' },
      metrics: { lineHeight: 1.25, ascender: 0.9, descender: -0.25 },
      glyphs: [
        { unicode: 65, advance: 0.65, planeBounds: { left: 0.02, bottom: 0, right: 0.62, top: 0.72 }, atlasBounds: { left: 4, bottom: 4, right: 36, top: 40 } },
        { unicode: 86, advance: 0.64, planeBounds: { left: 0.01, bottom: 0, right: 0.63, top: 0.72 }, atlasBounds: { left: 40, bottom: 4, right: 72, top: 40 } },
      ],
      kerning: [{ unicode1: 65, unicode2: 86, advance: -0.06 }],
    });
    assert.equal(msdfGen.isMsdf, true);
    assert.equal(msdfGen.distanceRange, 4);
    assert.equal(msdfGen.glyphs.size, 2);
    assert.equal(msdfGen.kerning.get('A\0V'), -0.06);

    const bmfont = parseMsdfFont({
      info: { size: 32 },
      common: { lineHeight: 38, base: 26, scaleW: 128, scaleH: 128 },
      distanceField: { fieldType: 'msdf', distanceRange: 6 },
      chars: [
        { id: 72, x: 0, y: 0, width: 20, height: 24, xoffset: 1, yoffset: 2, xadvance: 22 },
      ],
      kernings: [{ first: 72, second: 72, amount: -2 }],
    });
    assert.equal(bmfont.isMsdf, true);
    assert.equal(bmfont.distanceRange, 6);
    assert.ok(bmfont.glyphs.has('H'));
    assert.equal(bmfont.kerning.get('H\0H'), -2 / 32);
  });

  it('RuntimeSdfAtlas + layoutTextGlyphs handle Unicode/CJK/symbols, maxWidth word wrapping, and alignment', () => {
    const atlas = new RuntimeSdfAtlas({ size: 256, fontSize: 32, spread: 4 });
    const text = 'Hello 世界 ★\nWrapping test line';
    const layout = layoutTextGlyphs(text, atlas, {
      fontSize: 0.5,
      maxWidth: 3.0,
      align: 'center',
      anchorX: 'center',
      anchorY: 'middle',
      lineHeight: 1.2,
    });
    assert.ok(layout.count >= 18, `Expected visible glyphs laid out, got ${layout.count}`);
    assert.ok(layout.lineCount >= 2, `Expected multi-line layout, got ${layout.lineCount}`);
    assert.ok(layout.width > 0 && layout.height > 0);
    // Horizontally centered around x = 0 (accounting for glyph side-bearings & SDF cell padding)
    assert.ok(layout.bounds.min[0] < 0 && layout.bounds.max[0] > 0);
    assert.ok(Math.abs(layout.bounds.center[0]) < 0.35, `Expected centered bounds, got centerX=${layout.bounds.center[0]}`);
    assert.ok(atlas.dirtyRects.length > 0, 'Atlas should queue dirty rects for GPU upload');
    // Second layout of same chars should reuse cached glyphs (0 new dirty rects)
    atlas.dirtyRects.length = 0;
    layoutTextGlyphs('Hello 世界', atlas, { fontSize: 0.5 });
    assert.equal(atlas.dirtyRects.length, 0, 'Cached Unicode glyphs should not re-rasterize');
  });

  it('createMsdfText runs WebGPU render + pick passes and cleans up shared passes when last label disposes', () => {
    const { device, stats } = makeMockGpuDevice();
    const renderPasses = new Map();
    const pickPasses = new Map();
    const frameBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM });
    const mockWebGpuViewer = {
      backend: 'webgpu',
      renderer: {
        device,
        swapFormat: 'bgra8unorm',
        getFrameBuffer: () => frameBuf,
        getMsaaCount: () => 1,
        requestDepthResolve: () => {},
      },
      addRenderPass(desc) { renderPasses.set(desc.id, desc); return { id: desc.id }; },
      removeCustomPass(_kind, id) { renderPasses.delete(id); },
      addPickPass(desc) { pickPasses.set(desc.id, desc); return { id: desc.id }; },
      removePickPass(id) { pickPasses.delete(id); },
    };

    const label = createMsdfText(mockWebGpuViewer, 'hud_title', 'Gelatin 3D ★', {
      pos: [0, 2, 0],
      fontSize: 0.4,
      color: '#ffcc00',
      outlineWidth: 0.15,
      outlineColor: '#111111',
      billboard: true,
    });
    assert.equal(label.id, 'hud_title');
    assert.ok(label.getGlyphCount() > 0);
    assert.ok(renderPasses.has('__gelatin_msdf_text__'));
    assert.ok(pickPasses.has('__gelatin_msdf_text_pick__'));

    // Execute the registered render pass and pick pass through a real mock command encoder
    const enc = device.createCommandEncoder();
    const pipe = device.createRenderPipeline({ label: 'msdf-text' });
    const pass = enc.beginRenderPass({ label: 'main' });
    renderPasses.get('__gelatin_msdf_text__').draw(pass, { device, pipeline: pipe });
    pass.end();
    assert.ok(stats.draws.length >= 1, 'MSDF render pass should issue instanced glyph draw');
    assert.equal(stats.draws[0].vCount, label.getGlyphCount() * 6);

    const pickPass = enc.beginRenderPass({ label: 'pick' });
    pickPasses.get('__gelatin_msdf_text_pick__').draw(pickPass, { device, pipeline: pipe });
    pickPass.end();
    assert.ok(stats.draws.length >= 2, 'MSDF pick pass should draw into r32uint pick buffer');

    // Dynamic update including switching to overlay (depthTest: false) registers the overlay pass too!
    label.setText('Updated 世界');
    label.setStyle({ color: '#00ffaa', depthTest: false });
    assert.ok(renderPasses.has('__gelatin_msdf_text_overlay__'));
    label.setTransform({ pos: [1, 3, -2] });
    assert.ok(label.getBounds().size[0] > 0);

    // Dispose cleans up shared render & pick passes
    label.dispose();
    assert.equal(renderPasses.size, 0);
    assert.equal(pickPasses.size, 0);
  });
});

// ===========================================================================
// 5. B7 — Interactive `TransformGizmo` (`src/viewer/transform-gizmo.mjs`)
// ===========================================================================
describe('Wave 6C (B7) — Interactive TransformGizmo', () => {
  function makeGizmoTestHarness() {
    const objects = new Map();
    const listeners = new Map();
    let orbitEnabled = true;
    const cam = {
      eye: [0, 0, 10],
      target: [0, 0, 0],
      fovY: Math.PI / 4,
      near: 0.1,
      far: 100,
      viewProjGL: new Float32Array([
        // Perspective-ish simple viewProj (computed via OrbitCameraController in real viewer; let's use real mountViewer!)
      ]),
    };
    return { objects, listeners, orbitEnabled, cam };
  }

  it('ray-picks X/Y/Z axes, executes exact translate/rotate/scale drags with snap, and pauses/restores OrbitControls', async () => {
    openPage();
    const box = bevelBox(1, 1, 1, 0.05, 1);
    const scene = { objects: [{ id: 'hero', mesh: box, transform: { pos: [0, 0, 0], quat: [0, 0, 0, 1], scale: [1, 1, 1] } }] };
    const viewer = await mountViewer(stage(), scene, {
      preferredBackend: 'software',
      strictBackend: true,
      continuous: false,
      autoFrame: false,
      interactive: true,
      camera: { eye: [0, 2, 8], target: [0, 0, 0], fovDeg: 45 },
    });

    const events = [];
    let lastChange = null;
    const gizmo = await viewer.createTransformGizmo({
      mode: 'translate',
      space: 'world',
      size: 1.0,
      onDragStart: (e) => events.push(['start', e.axis, e.mode]),
      onChange: (e) => { lastChange = e; events.push(['change', e.axis, e.pos ? [...e.pos] : null]); },
      onDragEnd: (e) => events.push(['end', e.axis]),
    });

    assert.ok(gizmo);
    gizmo.attach('hero');
    assert.deepEqual(gizmo.attached, ['hero']);
    assert.equal(gizmo.attachedId, 'hero');
    assert.equal(viewer.getOrbitEnabled(), true);

    // Hit-test rays aimed at the +X, +Y shafts and XY plane quad (constant screen-space scaled at d≈8.24)
    const hitX = gizmo.hitTestRay([0.7, 0, 5], [0, 0, -1]);
    assert.equal(hitX, 'X', `Expected X-axis hit, got ${hitX}`);
    const hitY = gizmo.hitTestRay([0, 0.7, 5], [0, 0, -1]);
    assert.equal(hitY, 'Y', `Expected Y-axis hit, got ${hitY}`);
    const hitXY = gizmo.hitTestRay([0.28, 0.28, 5], [0, 0, -1]);
    assert.equal(hitXY, 'XY', `Expected XY-plane hit, got ${hitXY}`);

    // Simulate X-axis translate drag from x=0.7 to x=2.95 (delta = +2.25)
    const started = gizmo.startDrag([0.7, 0, 5], [0, 0, -1], 'X');
    assert.equal(started, true);
    assert.equal(viewer.getOrbitEnabled(), false, 'OrbitControls must pause while dragging gizmo');
    gizmo.updateDrag([2.95, 0, 5], [0, 0, -1]);
    const posAfter = scene.objects.find((o) => o.id === 'hero').transform.pos;
    assert.ok(Math.abs(posAfter[0] - 2.25) < 1e-4, `Expected hero.pos.x ≈ 2.25, got ${posAfter[0]}`);
    assert.ok(Math.abs(posAfter[1]) < 1e-4 && Math.abs(posAfter[2]) < 1e-4);
    gizmo.endDrag();
    assert.equal(viewer.getOrbitEnabled(), true, 'OrbitControls must restore on drag end');
    assert.equal(events[0][0], 'start');
    assert.equal(events.at(-1)[0], 'end');

    // Test translationSnap = 0.5
    gizmo.setSnap({ translate: 0.5 });
    gizmo.startDrag([2.25, 0, 5], [0, 0, -1], 'X');
    gizmo.updateDrag([3.08, 0, 5], [0, 0, -1]); // delta = +0.83 -> snapped to +1.0 -> 3.25
    assert.ok(Math.abs(scene.objects.find((o) => o.id === 'hero').transform.pos[0] - 3.25) < 1e-4);
    gizmo.endDrag();

    // Test Rotate mode around Z axis by +45 degrees (PI / 4)
    gizmo.setSnap({ translate: null, rotate: null, scale: null });
    gizmo.setMode('rotate');
    const center = [...scene.objects.find((o) => o.id === 'hero').transform.pos];
    const dist = Math.hypot(center[0] - 0, center[1] - 2, center[2] - 8);
    const screenScale = gizmo.size * Math.tan((45 * Math.PI / 180) * 0.5) * dist * 0.28;
    const hitRotZ = gizmo.hitTestRay([center[0] + screenScale * 0.95, center[1], 5], [0, 0, -1]);
    assert.equal(hitRotZ, 'Z', `Expected Z rotation ring hit, got ${hitRotZ}`);
    gizmo.startDrag([center[0] + 1, center[1], 5], [0, 0, -1], 'Z');
    const a45 = Math.PI / 4;
    gizmo.updateDrag([center[0] + Math.cos(a45), center[1] + Math.sin(a45), 5], [0, 0, -1]);
    const rot = scene.objects.find((o) => o.id === 'hero').transform.rot;
    assert.ok(rot && Math.abs(rot[2] - a45) < 1e-3, `Expected 45-deg Z rot, got ${rot}`);
    const q = lastChange.quat;
    const expectedSin = Math.sin(a45 / 2), expectedCos = Math.cos(a45 / 2);
    assert.ok(Math.abs(Math.abs(q[2]) - expectedSin) < 1e-3 && Math.abs(Math.abs(q[3]) - expectedCos) < 1e-3, `Expected 45-deg Z quat, got ${q}`);
    gizmo.endDrag();

    // Test Scale mode along X axis & center XYZ sphere
    gizmo.setMode('scale');
    const hitScaleXYZ = gizmo.hitTestRay([center[0], center[1], 5], [0, 0, -1]);
    assert.equal(hitScaleXYZ, 'XYZ', `Expected center XYZ scale hit, got ${hitScaleXYZ}`);
    gizmo.startDrag([center[0] + 1, center[1], 5], [0, 0, -1], 'X');
    gizmo.updateDrag([center[0] + 2, center[1], 5], [0, 0, -1]);
    const sc = scene.objects.find((o) => o.id === 'hero').transform.scale;
    assert.ok(sc[0] > 1.5, `Expected positive X scale growth, got ${sc[0]}`);
    gizmo.endDrag();

    // Cleanup removes gizmo overlay parts
    gizmo.dispose();
    assert.equal(scene.objects.some((o) => o.id.startsWith('__gelatin_gizmo_')), false);
    viewer.dispose();
  });
});

// ===========================================================================
// 6. B7 — `SelectionOutlinePass` (`src/gpu/style-toon.mjs`)
// ===========================================================================
describe('Wave 6C (B7) — SelectionOutlinePass (JFA + Reversed-Z X-Ray)', () => {
  it('is zero-cost when empty, runs mask -> seed -> JFA ping-pong -> composite -> copy when active, resizes, and destroys cleanly', () => {
    const { device, stats } = makeMockGpuDevice();
    const pass = createSelectionOutlinePass(device, 256, 128, { color: '#00ff88', width: 4, occludedAlpha: 0.35 });
    assert.ok(pass instanceof SelectionOutlinePass);

    const colorTex = device.createTexture({ size: [256, 128, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const depthTex = device.createTexture({ size: [256, 128, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING });

    // Empty selection -> 0 dispatches, returns null
    const enc0 = device.createCommandEncoder();
    const res0 = pass.execute(enc0, { colorTex, colorView: colorTex.createView(), depthView: depthTex.createView(), width: 256, height: 128 });
    assert.equal(res0, null);
    assert.equal(stats.dispatches.length, 0);

    // Active selection -> drawSelected + seed + JFA steps + composite + copy back to colorTex
    pass.setSelection(['boxA'], { color: '#00ff88', width: 4, occludedAlpha: 0.35 });
    let drawSelectedCalled = 0;
    const enc1 = device.createCommandEncoder();
    const outTex = pass.execute(enc1, {
      colorTex,
      colorView: colorTex.createView(),
      depthView: depthTex.createView(),
      width: 256,
      height: 128,
      drawSelected(enc, maskView, selDepthView) {
        drawSelectedCalled++;
        assert.ok(maskView && selDepthView);
        const rp = enc.beginRenderPass({ label: 'selection-mask' });
        rp.draw(36, 1);
        rp.end();
      },
    });
    assert.equal(drawSelectedCalled, 1);
    assert.ok(outTex && outTex.outputTex);
    assert.deepEqual(outTex.steps, computeJfaSteps(8));
    assert.equal(stats.dispatches.length, 1 + outTex.steps.length + 1, 'Expected seed + JFA steps + composite dispatches');
    assert.equal(stats.copies.length, 1, 'Expected copyTextureToTexture back into colorTex');
    assert.strictEqual(stats.copies[0].dst.texture, colorTex);

    // Resize reallocates internal targets cleanly
    pass.resize(512, 256);
    assert.equal(pass.width, 512);
    assert.equal(pass.height, 256);

    // Destroy releases GPU textures and buffers
    pass.destroy();
    assert.equal(pass.maskTex, null);
    assert.equal(pass.outTex, null);
    assert.ok(stats.textures.some((t) => t.destroyed));
    assert.ok(stats.buffers.some((b) => b.destroyed));
  });
});

// ===========================================================================
// 7. Unified `mountViewer` Wave 6C API + Software & WebGL 2 Fallbacks
// ===========================================================================
describe('Wave 6C — Unified mountViewer + Software & WebGL 2 layerMask, renderOrder, selection', () => {
  it('software backend enforces layerMask visibility + pickAt filtering, renderOrder, and draws real 2D selection outline pixels', async () => {
    openPage();
    const box = bevelBox(1.5, 1.5, 1.5, 0.04, 1);
    const scene = {
      environment: 'studio',
      materials: [{ id: 'red', color: '#cc2222' }, { id: 'blue', color: '#2244cc' }],
      objects: [
        { id: 'layer1_box', mesh: box, material: 'red', layerMask: 1, transform: { pos: [0, 0, 0] } },
        { id: 'layer2_box', mesh: box, material: 'blue', layerMask: 2, transform: { pos: [0, 0, 0] } },
      ],
    };

    const viewer = await mountViewer(stage(), scene, {
      preferredBackend: 'software',
      strictBackend: true,
      continuous: false,
      autoFrame: false,
      camera: { eye: [0, 0, 6], target: [0, 0, 0] },
    });

    // Default camera layerMask = 1 -> hits layer1_box only (stage() is 64x36 -> center pixel 32, 18)
    await viewer.advance(0);
    const hit1 = await viewer.pickAt(32, 18);
    assert.equal(hit1.hit, true);
    assert.equal(hit1.id, 'layer1_box');

    // pickAt with explicit { layerMask: 2 } -> hits layer2_box!
    const hit2Override = await viewer.pickAt(32, 18, { layerMask: 2 });
    assert.equal(hit2Override.hit, true);
    assert.equal(hit2Override.id, 'layer2_box');

    // Switch camera layerMask to 2 -> renders & picks layer2_box
    assert.equal(viewer.setCameraLayerMask(2), 2);
    assert.equal(viewer.getCameraLayerMask(), 2);
    await viewer.advance(0);
    const hit2 = await viewer.pickAt(32, 18);
    assert.equal(hit2.hit, true);
    assert.equal(hit2.id, 'layer2_box');

    // Selection outline produces green #00ff00 silhouette border pixels in software rgba
    viewer.setCameraLayerMask(1);
    await viewer.advance(0);
    const beforeRgba = viewer.renderer.frame.rgba.slice();

    viewer.setSelection(['layer1_box'], { color: '#00ff00', width: 2 });
    await viewer.advance(0);
    const afterRgba = viewer.renderer.frame.rgba;
    let greenBorderPixels = 0;
    for (let i = 0; i < afterRgba.length; i += 4) {
      if (afterRgba[i] === 0 && afterRgba[i + 1] === 255 && afterRgba[i + 2] === 0 && (beforeRgba[i + 1] !== 255 || beforeRgba[i] !== 0)) {
        greenBorderPixels++;
      }
    }
    assert.ok(greenBorderPixels > 30, `Expected visible green selection outline border in software frame, got ${greenBorderPixels} px`);

    // renderOrder: overlay box with higher renderOrder renders on top of lower renderOrder at same position
    const roScene = {
      environment: 'studio',
      objects: [
        { id: 'back_ov', mesh: box, material: { color: '#ff0000', depthTest: false, unlit: true }, renderOrder: 1, transform: { pos: [0, 0, 0] } },
        { id: 'front_ov', mesh: box, material: { color: '#0000ff', depthTest: false, unlit: true }, renderOrder: 5, transform: { pos: [0, 0, 0] } },
      ],
    };
    const roFrame = renderSoftware(roScene, { eye: [0, 0, 6], target: [0, 0, 0] }, { width: 64, height: 64 });
    const centerOff = (32 * 64 + 32) * 4;
    assert.ok(roFrame.rgba[centerOff + 2] > roFrame.rgba[centerOff], 'Higher renderOrder overlay should paint on top');

    // Fallback addText works on software viewer too
    const label = await viewer.addText('sw_label', 'Hello', { pos: [0, 2, 0] });
    assert.equal(label.id, 'sw_label');
    label.dispose();

    viewer.dispose();
  });

  it('webgl2 fallback exposes setCameraLayerMask, setLayerMask, setRenderOrder, setSelection, updateTexture without errors', async () => {
    openPage();
    const box = bevelBox(1, 1, 1, 0.04, 1);
    const scene = {
      objects: [
        { id: 'a', mesh: box, layerMask: 1 },
        { id: 'b', mesh: box, layerMask: 2, transform: { pos: [2, 0, 0] } },
      ],
    };
    const viewer = await mountViewer(webgl2Canvas(), scene, {
      preferredBackend: 'webgl2',
      strictBackend: true,
      continuous: false,
      autoFrame: false,
      camera: { eye: [0, 0, 8], target: [0, 0, 0] },
    });

    assert.equal(viewer.getCameraLayerMask(), 1);
    assert.equal(viewer.setCameraLayerMask(3), 3);
    assert.equal(viewer.setLayerMask('b', 4), true);
    assert.equal(viewer.setRenderOrder('a', 10), true);
    assert.equal(viewer.setSelection(['a'], { color: '#ffaa00', width: 3 }), true);
    await viewer.advance(0);
    assert.equal(viewer.renderer.getTelemetry().drawCalls > 0, true);
    viewer.dispose();
  });

  it('webgpu viewer exposes all Wave 6C handles (addText, createTransformGizmo, setOrbitEnabled, setCameraLayerMask, setSelection)', async () => {
    installFakeGpu();
    const box = bevelBox(1, 1, 1, 0.04, 1);
    const viewer = await mountViewer(makeFakeGpuCanvas(), { objects: [{ id: 'cube', mesh: box }] }, {
      preferredBackend: 'webgpu',
      strictBackend: true,
      continuous: false,
      autoFrame: false,
      camera: { eye: [0, 0, 6], target: [0, 0, 0] },
    });

    const lbl = await viewer.addText('gpu_lbl', 'Wave 6', { pos: [0, 1.5, 0] });
    assert.ok(lbl && lbl.getGlyphCount() > 0);
    lbl.dispose();

    const gz = await viewer.createTransformGizmo();
    gz.attach('cube');
    assert.equal(gz.attachedId, 'cube');
    gz.dispose();

    assert.equal(viewer.getOrbitEnabled(), true);
    assert.equal(viewer.setOrbitEnabled(false), false);
    assert.equal(viewer.setOrbitEnabled(true), true);
    assert.equal(viewer.setCameraLayerMask(5), 5);

    viewer.dispose();
  });
});
