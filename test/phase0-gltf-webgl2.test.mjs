// Phase 0 PR 0.3B & PR 0.3C — Real Behavioral & Mathematical Oracle Tests for:
//  - glTF 2.0 >4-weight (`JOINTS_0..k` / `WEIGHTS_0..k`) CSR import/export & >8 morph targets (dense + sparse CSR)
//  - WebGL 2 multi-row RGBA32F joint texture (`W = 1024`, `256` joints/row, `1,185` joints, boundary & partial updates)
//  - WebGL 2 >4-weight CSR skinning & sparse CSR morph CPU deformation fallback vs independent scalar oracle
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { mat4, VERTEX_STRIDE_FLOATS } from '../src/core/index.mjs';
import { raw } from '../src/geom/index.mjs';
import { exportGLB } from '../src/gltf/export.mjs';
import { parseGLB } from '../src/gltf/import.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { JOINT_TEX_WIDTH, JOINTS_PER_ROW, uploadGlPose } from '../src/viewer/viewer-io.mjs';

// ---------------------------------------------------------------------------
// Independent scalar deformation oracle (zero shared code with src/)
// ---------------------------------------------------------------------------
function deformScalarOracle(mesh, jointMatrices, morphWeights) {
  const vc = Math.floor(mesh.positions.length / 3);
  const pos = new Float32Array(mesh.positions);
  const nrm = new Float32Array(mesh.normals);

  // 1. Morph targets (dense or sparse CSR)
  if (morphWeights) {
    if (mesh.morphTargets?.length) {
      for (let t = 0; t < mesh.morphTargets.length; t++) {
        const w = morphWeights[t] || 0;
        if (!w) continue;
        const tg = mesh.morphTargets[t];
        if (tg.positions) for (let i = 0; i < pos.length; i++) pos[i] += tg.positions[i] * w;
        if (tg.normals) for (let i = 0; i < nrm.length; i++) nrm[i] += tg.normals[i] * w;
      }
    } else if (mesh.morphOffsets && mesh.morphTargetIds && mesh.morphPosDeltas) {
      for (let v = 0; v < vc; v++) {
        for (let k = mesh.morphOffsets[v]; k < mesh.morphOffsets[v + 1]; k++) {
          const w = morphWeights[mesh.morphTargetIds[k]] || 0;
          if (!w) continue;
          pos[v * 3] += mesh.morphPosDeltas[k * 3] * w;
          pos[v * 3 + 1] += mesh.morphPosDeltas[k * 3 + 1] * w;
          pos[v * 3 + 2] += mesh.morphPosDeltas[k * 3 + 2] * w;
          if (mesh.morphNormDeltas) {
            nrm[v * 3] += mesh.morphNormDeltas[k * 3] * w;
            nrm[v * 3 + 1] += mesh.morphNormDeltas[k * 3 + 1] * w;
            nrm[v * 3 + 2] += mesh.morphNormDeltas[k * 3 + 2] * w;
          }
        }
      }
    }
  }

  // 2. Linear-blend skinning (CSR >4 weights or 4-weight fallback)
  if (jointMatrices) {
    for (let v = 0; v < vc; v++) {
      const pairs = [];
      if (mesh.skinOffsets && mesh.skinJointIds && mesh.skinJointWeights) {
        for (let k = mesh.skinOffsets[v]; k < mesh.skinOffsets[v + 1]; k++) {
          pairs.push([mesh.skinJointIds[k], mesh.skinJointWeights[k]]);
        }
      } else if (mesh.joints && mesh.weights) {
        for (let c = 0; c < 4; c++) pairs.push([mesh.joints[v * 4 + c], mesh.weights[v * 4 + c]]);
      }
      let wSum = 0;
      const M = new Float64Array(16);
      for (const [j, w] of pairs) {
        if (!(w > 0)) continue;
        wSum += w;
        for (let c = 0; c < 16; c++) M[c] += jointMatrices[j * 16 + c] * w;
      }
      if (wSum > 0) {
        for (let c = 0; c < 16; c++) M[c] /= wSum;
        const px = pos[v * 3], py = pos[v * 3 + 1], pz = pos[v * 3 + 2];
        pos[v * 3] = M[0] * px + M[4] * py + M[8] * pz + M[12];
        pos[v * 3 + 1] = M[1] * px + M[5] * py + M[9] * pz + M[13];
        pos[v * 3 + 2] = M[2] * px + M[6] * py + M[10] * pz + M[14];
        const nx = nrm[v * 3], ny = nrm[v * 3 + 1], nz = nrm[v * 3 + 2];
        const c0x = M[5] * M[10] - M[6] * M[9], c0y = M[6] * M[8] - M[4] * M[10], c0z = M[4] * M[9] - M[5] * M[8];
        const c1x = M[9] * M[2] - M[10] * M[1], c1y = M[10] * M[0] - M[8] * M[2], c1z = M[8] * M[1] - M[9] * M[0];
        const c2x = M[1] * M[6] - M[2] * M[5], c2y = M[2] * M[4] - M[0] * M[6], c2z = M[0] * M[5] - M[1] * M[4];
        const detSign = (M[0] * c0x + M[1] * c0y + M[2] * c0z) < 0 ? -1 : 1;
        const rnx = (c0x * nx + c1x * ny + c2x * nz) * detSign;
        const rny = (c0y * nx + c1y * ny + c2y * nz) * detSign;
        const rnz = (c0z * nx + c1z * ny + c2z * nz) * detSign;
        const l = Math.hypot(rnx, rny, rnz) || 1;
        nrm[v * 3] = rnx / l; nrm[v * 3 + 1] = rny / l; nrm[v * 3 + 2] = rnz / l;
      }
    }
  }
  return { positions: pos, normals: nrm };
}

function readGlbJson(glb) {
  const dv = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
  const jsonLen = dv.getUint32(12, true);
  return JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + jsonLen)));
}

/** Build deterministic unequal-transform joint matrices for N joints (distinct rot + translation + non-trivial pose). */
function makeUnequalJoints(n, phase = 0) {
  const mats = new Float32Array(n * 16);
  const joints = [];
  for (let j = 0; j < n; j++) {
    const a = (j + 1) * 0.27 + phase;
    const pos = [Math.sin(a) * (0.4 + j * 0.15), Math.cos(a * 0.8) * (0.3 + j * 0.12), (j - n * 0.5) * 0.2];
    const rot = [0.15 * Math.sin(a), 0.35 * Math.cos(a), 0.2 * Math.sin(a * 1.3)];
    const m = mat4.fromTRS(pos, rot, [1 + 0.04 * (j % 3), 1, 1]);
    mats.set(m, j * 16);
    joints.push({ index: j, name: `bone_${j}`, parent: j === 0 ? -1 : 0, pos, rot: [0, 0, 0, 1], scale: [1, 1, 1] });
  }
  const ibm = new Float32Array(n * 16);
  for (let j = 0; j < n; j++) mat4.identity(ibm.subarray(j * 16, j * 16 + 16));
  return { jointCount: n, jointMatrices: mats, inverseBindMatrices: ibm, joints };
}

/** Build a 3-vertex triangle fixture with `infCount` unequal joint influences/vert + 9 active morph targets (5.5 mm & 0.33 mm). */
function makeDeformFixture(infCount, { sparseMorph = false } = {}) {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uvs = new Float32Array([0, 0, 1, 0, 0, 1]);
  const indices = new Uint32Array([0, 1, 2]);
  const vc = 3;

  // Unequal positive weights across all `infCount` joints per vertex
  const skinOffsets = new Uint32Array(vc + 1);
  const skinJointIds = new Uint32Array(vc * infCount);
  const skinJointWeights = new Float32Array(vc * infCount);
  const joints4 = new Uint16Array(vc * 4);
  const weights4 = new Float32Array(vc * 4);
  for (let v = 0; v < vc; v++) {
    skinOffsets[v] = v * infCount;
    let sum = 0;
    const rawW = [];
    for (let k = 0; k < infCount; k++) {
      const j = (k + v) % infCount;
      const w = 1 / (k + 1.5); // strictly decreasing unequal weights
      rawW.push([j, w]);
      sum += w;
    }
    for (let k = 0; k < infCount; k++) {
      skinJointIds[v * infCount + k] = rawW[k][0];
      skinJointWeights[v * infCount + k] = rawW[k][1] / sum;
    }
    let top4Sum = 0;
    for (let c = 0; c < Math.min(4, infCount); c++) top4Sum += rawW[c][1];
    for (let c = 0; c < Math.min(4, infCount); c++) {
      joints4[v * 4 + c] = rawW[c][0];
      weights4[v * 4 + c] = rawW[c][1] / top4Sum;
    }
  }
  skinOffsets[vc] = vc * infCount;

  // 9 active morph targets: target 0 = +5.5 mm (+0.0055 X), targets 1..7 = small offsets, target 8 (9th!) = +0.33 mm (+0.00033 Y)
  const morphWeights = new Float32Array([1.0, 0.5, 0.25, 0.2, 0.15, 0.1, 0.08, 0.05, 1.0]);
  const targetDeltas = [
    [0.0055, 0, 0],     // 5.5 mm known-answer target 0
    [0, 0.001, 0],
    [0, 0, 0.002],
    [0.0005, 0, 0],
    [0, 0.0004, 0],
    [0, 0, 0.0006],
    [0.0002, 0.0002, 0],
    [0, 0, 0.0001],
    [0, 0.00033, 0],    // 0.33 mm known-answer 9th target (index 8)!
  ];

  const mesh = { positions, normals, uvs, indices, vertexCount: vc, indexCount: 3, morphWeights };
  if (infCount > 4) {
    mesh.skinOffsets = skinOffsets;
    mesh.skinJointIds = skinJointIds;
    mesh.skinJointWeights = skinJointWeights;
    mesh.joints = joints4;
    mesh.weights = weights4;
  } else {
    mesh.joints = joints4;
    mesh.weights = weights4;
  }

  if (sparseMorph) {
    const morphOffsets = new Uint32Array(vc + 1);
    const morphTargetIds = new Uint32Array(vc * targetDeltas.length);
    const morphPosDeltas = new Float32Array(vc * targetDeltas.length * 3);
    for (let v = 0; v < vc; v++) {
      morphOffsets[v] = v * targetDeltas.length;
      for (let t = 0; t < targetDeltas.length; t++) {
        const idx = v * targetDeltas.length + t;
        morphTargetIds[idx] = t;
        morphPosDeltas[idx * 3] = targetDeltas[t][0];
        morphPosDeltas[idx * 3 + 1] = targetDeltas[t][1];
        morphPosDeltas[idx * 3 + 2] = targetDeltas[t][2];
      }
    }
    morphOffsets[vc] = vc * targetDeltas.length;
    mesh.morphOffsets = morphOffsets;
    mesh.morphTargetIds = morphTargetIds;
    mesh.morphPosDeltas = morphPosDeltas;
  } else {
    mesh.morphTargets = targetDeltas.map(([dx, dy, dz]) => {
      const p = new Float32Array(vc * 3);
      for (let v = 0; v < vc; v++) { p[v * 3] = dx; p[v * 3 + 1] = dy; p[v * 3 + 2] = dz; }
      return { positions: p };
    });
  }

  return mesh;
}

// ---------------------------------------------------------------------------
// Recording WebGL 2 mock with real 2D RGBA32F pixel memory & VBO capture
// ---------------------------------------------------------------------------
function createRecordingWebGl2(width = 64, height = 48) {
  const GL = {
    TEXTURE_2D: 0x0de1, TEXTURE0: 0x84c0,
    RGBA: 0x1908, RGBA8: 0x8058, SRGB8_ALPHA8: 0x8c43, RGBA16F: 0x881a, RGBA32F: 0x8814, RGBA32UI: 0x8d70, RGBA_INTEGER: 0x8d99, RGB8: 0x8051,
    DEPTH_COMPONENT: 0x1902, DEPTH_COMPONENT24: 0x81a6, DEPTH_ATTACHMENT: 0x8d00, COLOR_ATTACHMENT0: 0x8ce0,
    TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800, TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803,
    TEXTURE_COMPARE_MODE: 0x884c, COMPARE_REF_TO_TEXTURE: 0x884e,
    NEAREST: 0x2600, LINEAR: 0x2601, LINEAR_MIPMAP_LINEAR: 0x2703,
    REPEAT: 0x2901, CLAMP_TO_EDGE: 0x812f, MIRRORED_REPEAT: 0x8370,
    FLOAT: 0x1406, UNSIGNED_BYTE: 0x1401, UNSIGNED_SHORT: 0x1403, UNSIGNED_INT: 0x1405,
    ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, UNIFORM_BUFFER: 0x8a11,
    STATIC_DRAW: 0x88e4, DYNAMIC_DRAW: 0x88e8,
    VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86,
    FRAMEBUFFER: 0x8d40, RENDERBUFFER: 0x8d41,
    TRIANGLES: 4, COLOR_BUFFER_BIT: 0x4000, DEPTH_BUFFER_BIT: 0x0100,
    CULL_FACE: 0x0b44, BLEND: 0x0be2, DEPTH_TEST: 0x0b71, SCISSOR_TEST: 0x0c11,
    FRONT: 0x0404, BACK: 0x0405, CW: 0x0900, CCW: 0x0901, LEQUAL: 0x0203, ALWAYS: 0x0207,
    SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303, COLOR: 0x1800, DEPTH: 0x1801,
  };

  let nextId = 1, activeUnit = 0, boundArrayBuf = null, curProg = null;
  const unitTex = new Map();
  const texAllocCalls = [];
  const texSubCalls = [];
  const uniformsSet = new Map();
  const shaderSources = [];
  const bufferUploads = new Map();
  const draws = [];

  const gl = {
    ...GL,
    drawingBufferWidth: width,
    drawingBufferHeight: height,
    getExtension: () => null,
    getParameter: () => 16,
    isContextLost: () => false,
    createShader: (type) => ({ id: nextId++, type, src: '' }),
    shaderSource: (sh, src) => { sh.src = src; shaderSources.push({ type: sh.type, src }); },
    compileShader: () => {},
    deleteShader: () => {},
    createProgram: () => ({ id: nextId++, uniforms: ['VP', 'W', 'NM', 'M', 'E', 'H', 'LC', 'LT', 'A', 'LM', 'ST', 'px', 'far', 'pid', 'joints', 'shaded', 'bt', 'jt', 'sm', 'uLocSm', 'uHdriMap', 'IVP', 'PT'] }),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: (p, param) => (param === GL.LINK_STATUS ? true : param === GL.ACTIVE_UNIFORMS ? p.uniforms.length : 0),
    getActiveUniform: (p, i) => ({ name: p.uniforms[i] }),
    getUniformLocation: (_p, name) => name,
    getUniformBlockIndex: () => 0xffffffff,
    uniformBlockBinding: () => {},
    useProgram: (p) => { curProg = p; },
    deleteProgram: () => {},
    createTexture: () => ({ id: nextId++, width: 0, height: 0, format: 0, data: null }),
    deleteTexture: () => {},
    activeTexture: (u) => { activeUnit = u - GL.TEXTURE0; },
    bindTexture: (_t, tex) => { unitTex.set(activeUnit, tex); },
    texImage2D: (_t, level, internalFormat, w, h, _b, _fmt, type, pixels) => {
      const tex = unitTex.get(activeUnit);
      tex.width = w; tex.height = h; tex.format = internalFormat;
      tex.data = type === GL.FLOAT ? new Float32Array(w * h * 4) : new Uint8Array(w * h * 4);
      if (pixels && ArrayBuffer.isView(pixels)) tex.data.set(pixels.subarray(0, tex.data.length));
      texAllocCalls.push({ unit: activeUnit, tex, internalFormat, width: w, height: h, hasPixels: Boolean(pixels) });
    },
    texSubImage2D: (_t, _level, xoff, yoff, w, h, _fmt, _type, pixels) => {
      const tex = unitTex.get(activeUnit);
      assert.ok(xoff >= 0 && yoff >= 0 && xoff + w <= tex.width && yoff + h <= tex.height,
        `texSubImage2D out of bounds: [${xoff}..${xoff + w}) x [${yoff}..${yoff + h}) on ${tex.width}x${tex.height}`);
      for (let r = 0; r < h; r++) {
        const srcOff = r * w * 4;
        const dstOff = ((yoff + r) * tex.width + xoff) * 4;
        tex.data.set(pixels.subarray(srcOff, srcOff + w * 4), dstOff);
      }
      texSubCalls.push({ unit: activeUnit, tex, xoff, yoff, w, h });
    },
    texStorage2D: () => {},
    copyTexSubImage2D: () => {},
    generateMipmap: () => {},
    texParameteri: () => {},
    createBuffer: () => ({ id: nextId++ }),
    deleteBuffer: () => {},
    bindBuffer: (target, buf) => { if (target === GL.ARRAY_BUFFER) boundArrayBuf = buf; },
    bindBufferBase: () => {},
    bufferData: (target, data) => {
      if (target === GL.ARRAY_BUFFER && boundArrayBuf && ArrayBuffer.isView(data)) {
        bufferUploads.set(boundArrayBuf, new Float32Array(data.buffer, data.byteOffset, Math.floor(data.byteLength / 4)).slice());
      }
    },
    bufferSubData: (target, offset, data) => {
      if (target === GL.ARRAY_BUFFER && boundArrayBuf && ArrayBuffer.isView(data)) {
        const existing = bufferUploads.get(boundArrayBuf) ?? new Float32Array(Math.floor((offset + data.byteLength) / 4));
        const src = new Float32Array(data.buffer, data.byteOffset, Math.floor(data.byteLength / 4));
        existing.set(src, offset / 4);
        bufferUploads.set(boundArrayBuf, existing);
      }
    },
    createVertexArray: () => ({ id: nextId++, boundVbo: null }),
    deleteVertexArray: () => {},
    bindVertexArray: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttribDivisor: () => {},
    vertexAttrib4f: () => {},
    createFramebuffer: () => ({ id: nextId++ }),
    deleteFramebuffer: () => {},
    bindFramebuffer: () => {},
    framebufferTexture2D: () => {},
    createRenderbuffer: () => ({ id: nextId++ }),
    deleteRenderbuffer: () => {},
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    framebufferRenderbuffer: () => {},
    viewport: () => {},
    scissor: () => {},
    clear: () => {},
    clearBufferuiv: () => {},
    clearBufferfv: () => {},
    enable: () => {},
    disable: () => {},
    cullFace: () => {},
    frontFace: () => {},
    depthMask: () => {},
    depthFunc: () => {},
    blendFunc: () => {},
    uniform1i: (loc, v) => { uniformsSet.set(loc, v); },
    uniform1ui: (loc, v) => { uniformsSet.set(loc, v); },
    uniform1f: (loc, v) => { uniformsSet.set(loc, v); },
    uniform2f: () => {},
    uniform3fv: () => {},
    uniform4f: () => {},
    uniform4fv: () => {},
    uniformMatrix3fv: () => {},
    uniformMatrix4fv: () => {},
    drawArrays: () => {},
    drawElements: (mode, count) => { draws.push({ prog: curProg, mode, count, joints: uniformsSet.get('joints') ?? 0 }); },
    drawElementsInstanced: () => {},
    readPixels: () => {},
  };

  const canvas = {
    width, height,
    getContext: (kind) => (kind === 'webgl2' ? gl : null),
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  return { canvas, gl, texAllocCalls, texSubCalls, shaderSources, bufferUploads, draws, unitTex };
}

// ===========================================================================
// 1. PR 0.3B — glTF >4-Weight (JOINTS_1/2) & >8-Morph Round-Trip Parity
// ===========================================================================
describe('Phase 0 PR 0.3B — glTF JOINTS_1/2 & >8-Morph Import/Export', () => {
  for (const infCount of [4, 8, 12]) {
    it(`round-trips ${infCount} unequal-transform joints + 9 active morph targets (5.5 mm & 0.33 mm) with exact oracle parity`, () => {
      const mesh = makeDeformFixture(infCount);
      const skin = makeUnequalJoints(infCount, 0.3);
      const scene = {
        objects: [{ id: `char_${infCount}`, mesh, skinIndex: 0, morphWeights: mesh.morphWeights }],
        skins: [skin],
      };

      const glb = exportGLB(scene);
      const json = readGlbJson(glb);
      const prim = json.meshes[0].primitives[0];

      // Verify exact JOINTS_k / WEIGHTS_k attribute sets emitted
      const expectedSets = Math.ceil(infCount / 4);
      for (let s = 0; s < expectedSets; s++) {
        assert.ok(prim.attributes[`JOINTS_${s}`] !== undefined, `Missing JOINTS_${s} for ${infCount}-joint mesh`);
        assert.ok(prim.attributes[`WEIGHTS_${s}`] !== undefined, `Missing WEIGHTS_${s} for ${infCount}-joint mesh`);
      }
      assert.equal(prim.attributes[`JOINTS_${expectedSets}`], undefined, 'No extraneous JOINTS sets');
      assert.equal(prim.targets.length, 9, 'All 9 morph targets must be preserved without truncating at 8');

      // Re-import via parseGLB and compare deformed vertices against independent scalar oracle
      const imported = parseGLB(glb);
      const impMesh = imported.objects[0].mesh;
      assert.equal(impMesh.morphTargets.length, 9, 'All 9 morph targets preserved on import');

      if (infCount <= 4) {
        assert.equal(impMesh.skinOffsets, undefined, '4-weight mesh must stay on fast 4-weight path (no CSR overhead)');
      } else {
        assert.ok(impMesh.skinOffsets instanceof Uint32Array, `${infCount}-weight mesh must populate CSR skinOffsets`);
        assert.ok(impMesh.skinJointIds instanceof Uint32Array);
        assert.ok(impMesh.skinJointWeights instanceof Float32Array);
        assert.equal(impMesh.skinOffsets[3], 3 * infCount, 'Zero influences lost across round-trip');
        // Verify top-4 fallback weights are also present and sum to 1
        for (let v = 0; v < 3; v++) {
          const s4 = impMesh.weights[v * 4] + impMesh.weights[v * 4 + 1] + impMesh.weights[v * 4 + 2] + impMesh.weights[v * 4 + 3];
          assert.ok(Math.abs(s4 - 1) < 1e-5, `Top-4 fallback weight sum must equal 1, got ${s4}`);
        }
      }

      // Compare independent oracle on original mesh vs imported mesh (with posed jointMatrices!)
      const expected = deformScalarOracle(mesh, skin.jointMatrices, mesh.morphWeights);
      const actual = deformScalarOracle(impMesh, skin.jointMatrices, mesh.morphWeights);
      for (let i = 0; i < expected.positions.length; i++) {
        assert.ok(Math.abs(actual.positions[i] - expected.positions[i]) < 1e-5,
          `${infCount}-joint pos[${i}] mismatch: got ${actual.positions[i]}, expected ${expected.positions[i]}`);
      }

      // Verify the 9th morph target (0.33 mm = 0.00033) measurably shifted Y vs zeroing target 8!
      const noMorph8Weights = new Float32Array(mesh.morphWeights);
      noMorph8Weights[8] = 0;
      const without9th = deformScalarOracle(impMesh, null, noMorph8Weights);
      const with9th = deformScalarOracle(impMesh, null, mesh.morphWeights);
      assert.ok(Math.abs((with9th.positions[1] - without9th.positions[1]) - 0.00033) < 1e-6, '0.33 mm 9th morph target must survive round-trip');

      // For >4 joints, verify top-4-only truncation WOULD have differed significantly (> 1 cm), proving influences 5..N are active!
      if (infCount > 4) {
        const top4Only = deformScalarOracle({ ...impMesh, skinOffsets: null }, skin.jointMatrices, mesh.morphWeights);
        let maxDiff = 0;
        for (let i = 0; i < expected.positions.length; i++) maxDiff = Math.max(maxDiff, Math.abs(top4Only.positions[i] - expected.positions[i]));
        assert.ok(maxDiff > 0.01, `Expected >1 cm difference between top-4 and full ${infCount}-joint deformation, got ${maxDiff}`);
      }
    });
  }

  it('exports sparse CSR morph meshes (9 targets, 0.33 mm + 5.5 mm) into glTF targets and round-trips cleanly', () => {
    const sparseMesh = makeDeformFixture(8, { sparseMorph: true });
    const skin = makeUnequalJoints(8, 0.5);
    const glb = exportGLB({ objects: [{ id: 'sparse_head', mesh: sparseMesh, skinIndex: 0, morphWeights: sparseMesh.morphWeights }], skins: [skin] });
    const imported = parseGLB(glb);
    const impMesh = imported.objects[0].mesh;
    assert.equal(impMesh.morphTargets.length, 9);

    const expected = deformScalarOracle(sparseMesh, skin.jointMatrices, sparseMesh.morphWeights);
    const actual = deformScalarOracle(impMesh, skin.jointMatrices, sparseMesh.morphWeights);
    for (let i = 0; i < expected.positions.length; i++) {
      assert.ok(Math.abs(actual.positions[i] - expected.positions[i]) < 1e-5);
    }
  });
});

// ===========================================================================
// 2. PR 0.3C — WebGL 2 Multi-Row Joint Texture (769 Joints = 3×256 + 1 & Partial Updates)
// ===========================================================================
describe('Phase 0 PR 0.3C — WebGL 2 Multi-Row Joint Texture (769 Joints)', () => {
  /** Exact replica of GLSL `joint(float j)` texelFetch addressing: `x = (i << 2) & 1023, y = i >> 8`. */
  function glslSampleJoint(tex, jointIdx, totalJoints) {
    const i = Math.max(0, Math.min(totalJoints - 1, Math.floor(jointIdx + 0.5)));
    const x = (i << 2) & 1023;
    const y = i >> 8;
    const mat = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      const off = (y * tex.width + (x + c)) * 4;
      mat[c * 4] = tex.data[off];
      mat[c * 4 + 1] = tex.data[off + 1];
      mat[c * 4 + 2] = tex.data[off + 2];
      mat[c * 4 + 3] = tex.data[off + 3];
    }
    return mat;
  }

  it('packs 769 joints (3 full rows of 256 + 1) into 1024x4 RGBA32F, reads exact matrices at all row boundaries, and handles cross-row partial updates', () => {
    const N = 769;
    const { gl, texAllocCalls, texSubCalls } = createRecordingWebGl2();
    const s = { skin: new Map(), st: { u: -1, t: Array(16) } };
    const mk = (_kind, own) => { const t = gl.createTexture(); own.push(['Texture', t]); return t; };

    const jm = new Float32Array(N * 16);
    for (let j = 0; j < N; j++) {
      for (let c = 0; c < 16; c++) jm[j * 16 + c] = j * 100 + c + 0.25;
    }
    const skin = { source: { jointMatrices: jm }, joints: N };

    // Initial allocation + full upload
    uploadGlPose(gl, s, skin, 2, mk);
    assert.equal(JOINT_TEX_WIDTH, 1024);
    assert.equal(JOINTS_PER_ROW, 256);
    assert.equal(texAllocCalls.length, 1);
    assert.equal(texAllocCalls[0].width, 1024);
    assert.equal(texAllocCalls[0].height, 4, 'ceil(769 / 256) === 4 rows');
    assert.equal(texSubCalls.length, 2, '1 call for 3 full rows (0..767) + 1 call for 1-joint tail row 3');
    assert.deepEqual([texSubCalls[0].xoff, texSubCalls[0].yoff, texSubCalls[0].w, texSubCalls[0].h], [0, 0, 1024, 3]);
    assert.deepEqual([texSubCalls[1].xoff, texSubCalls[1].yoff, texSubCalls[1].w, texSubCalls[1].h], [0, 3, 4, 1]);

    const tex = s.skin.get(skin).tex;
    const boundaries = [0, 1, 255, 256, 511, 512, 767, 768];
    for (const j of boundaries) {
      const got = glslSampleJoint(tex, j, N);
      const exp = jm.subarray(j * 16, j * 16 + 16);
      assert.deepEqual([...got], [...exp], `Joint ${j} mismatch on multi-row texture`);
    }

    // Partial update crossing row boundary 255 -> 256 (joints 254..258)
    texSubCalls.length = 0;
    for (let j = 254; j <= 258; j++) for (let c = 0; c < 16; c++) jm[j * 16 + c] = -j * 10 - c;
    uploadGlPose(gl, s, skin, 2, mk, { startJoint: 254, jointCount: 5 });
    assert.equal(texSubCalls.length, 2, 'Partial update across row 0->1 boundary splits cleanly into 2 row-aligned sub-uploads');
    assert.deepEqual([texSubCalls[0].xoff, texSubCalls[0].yoff, texSubCalls[0].w, texSubCalls[0].h], [254 * 4, 0, 2 * 4, 1]);
    assert.deepEqual([texSubCalls[1].xoff, texSubCalls[1].yoff, texSubCalls[1].w, texSubCalls[1].h], [0, 1, 3 * 4, 1]);

    for (let j = 253; j <= 259; j++) {
      assert.deepEqual([...glslSampleJoint(tex, j, N)], [...jm.subarray(j * 16, j * 16 + 16)], `Joint ${j} mismatch after partial row 0->1 update`);
    }

    // Partial update crossing row boundary 511 -> 512 (joints 510..514) and tail row 767 -> 768 (joints 766..768)
    texSubCalls.length = 0;
    for (let j = 510; j <= 514; j++) for (let c = 0; c < 16; c++) jm[j * 16 + c] = 5000 + j + c * 0.5;
    uploadGlPose(gl, s, skin, 2, mk, { startJoint: 510, jointCount: 5 });
    assert.equal(texSubCalls.length, 2);
    for (let j = 509; j <= 515; j++) {
      assert.deepEqual([...glslSampleJoint(tex, j, N)], [...jm.subarray(j * 16, j * 16 + 16)], `Joint ${j} mismatch after row 1->2 partial update`);
    }

    texSubCalls.length = 0;
    for (let j = 766; j <= 768; j++) for (let c = 0; c < 16; c++) jm[j * 16 + c] = 9000 + j + c * 0.25;
    uploadGlPose(gl, s, skin, 2, mk, { startJoint: 766, jointCount: 3 });
    assert.equal(texSubCalls.length, 2);
    for (let j = 765; j <= 768; j++) {
      assert.deepEqual([...glslSampleJoint(tex, j, N)], [...jm.subarray(j * 16, j * 16 + 16)], `Joint ${j} mismatch after row 2->3 tail update`);
    }
  });
});

// ===========================================================================
// 2b. `raw()` / `buildMeshData()` preservation of tangents, groups, and CSR buffers
// ===========================================================================
describe('Phase 0 — geom.raw() / buildMeshData() CSR & group preservation', () => {
  it('accepts tangents, groups, and CSR skin/morph buffers cleanly without warnings', () => {
    const warnings = [];
    const origWarn = console.warn;
    console.warn = (...a) => warnings.push(a.join(' '));
    try {
      const m = raw({
        positions: [0, 0, 0, 1, 0, 0, 0, 1, 0],
        indices: [0, 1, 2],
        tangents: [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1],
        groups: [{ firstIndex: 0, count: 3, materialIndex: 0 }],
        skinOffsets: [0, 5, 10, 15],
        skinJointIds: [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4],
        skinJointWeights: new Float32Array(15).fill(0.2),
        morphOffsets: [0, 1, 2, 3],
        morphTargetIds: [8, 8, 8],
        morphPosDeltas: [0, 0.00033, 0, 0, 0.00033, 0, 0, 0.00033, 0],
        morphNormDeltas: [0, 0, 0, 0, 0, 0, 0, 0, 0],
        computeDerivatives: false,
      });
      assert.equal(warnings.length, 0, `Unexpected warnings: ${warnings.join('; ')}`);
      assert.ok(m.tangents instanceof Float32Array && m.tangents.length === 12);
      assert.equal(m.groups.length, 1);
      assert.ok(m.skinOffsets instanceof Uint32Array && m.skinOffsets[3] === 15);
      assert.ok(m.skinJointIds instanceof Uint32Array && m.skinJointWeights instanceof Float32Array);
      assert.ok(m.morphOffsets instanceof Uint32Array && m.morphTargetIds instanceof Uint32Array);
      assert.ok(m.morphPosDeltas instanceof Float32Array && m.morphNormDeltas instanceof Float32Array);
    } finally {
      console.warn = origWarn;
    }
  });
});

// ===========================================================================
// 3. PR 0.3C — WebGL 2 >4-Weight CSR Skin & Sparse CSR Morph End-to-End
// ===========================================================================
describe('Phase 0 PR 0.3C — WebGL 2 CSR Variable Weights & Sparse Morph Fallback', () => {
  it('deforms a 12-joint CSR + 9-target sparse morph mesh in WebGL 2 matching the scalar oracle to < 1e-5, and keeps 4-weight meshes on GPU', async () => {
    const mock = createRecordingWebGl2();
    const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
    await r.init(mock.canvas);

    // Confirm compiled vertex shader uses multi-row joint addressing `(i<<2)&1023, i>>8`
    const vsSrc = mock.shaderSources.find((sh) => sh.type === mock.gl.VERTEX_SHADER && sh.src.includes('mat4 joint('));
    assert.ok(vsSrc && vsSrc.src.includes('(i<<2)&1023') && vsSrc.src.includes('i>>8'), 'WebGL 2 vertex shader must use multi-row joint texture addressing');

    const csrMesh = makeDeformFixture(12, { sparseMorph: true });
    const skin12 = makeUnequalJoints(12, 0.4);
    const fast4Mesh = makeDeformFixture(4);
    delete fast4Mesh.morphTargets;
    delete fast4Mesh.morphWeights;
    const skin4 = makeUnequalJoints(4, 0.2);

    r.setScene({
      objects: [
        { id: 'csr_head', mesh: csrMesh, skinIndex: 0, morphWeights: csrMesh.morphWeights },
        { id: 'fast_body', mesh: fast4Mesh, skinIndex: 1 },
      ],
      skins: [skin12, skin4],
    });

    const cam = { eye: [0, 0, 5], target: [0, 0, 0], fovY: Math.PI / 4, near: 0.1, far: 100 };
    r.render(cam, 0);

    // Inspect the uploaded morphed/CSR-skinned VBO for `csr_head`
    const csrItem = r._s.items.find((it) => it.id === 'csr_head');
    const fastItem = r._s.items.find((it) => it.id === 'fast_body');
    assert.equal(csrItem.cpuSkinned, true, '12-joint CSR mesh must run CPU deformation fallback');
    assert.ok(!fastItem.cpuSkinned, '4-weight non-morphed mesh must remain on fast GPU vertex skinning path');

    const uploadedVbo = mock.bufferUploads.get(csrItem.morphed);
    assert.ok(uploadedVbo, 'CSR-deformed VBO must be uploaded');
    const oracle1 = deformScalarOracle(csrMesh, skin12.jointMatrices, csrMesh.morphWeights);
    for (let v = 0; v < 3; v++) {
      const o = v * VERTEX_STRIDE_FLOATS;
      for (let c = 0; c < 3; c++) {
        assert.ok(Math.abs(uploadedVbo[o + c] - oracle1.positions[v * 3 + c]) < 1e-5, `v${v} pos[${c}] mismatch`);
        assert.ok(Math.abs(uploadedVbo[o + 3 + c] - oracle1.normals[v * 3 + c]) < 1e-5, `v${v} norm[${c}] mismatch`);
      }
    }

    // Confirm no double-skinning on GPU: csr_head draw passes joints === 0, fast_body passes joints === 4
    const drawJointCounts = mock.draws.map((d) => d.joints);
    assert.ok(drawJointCounts.includes(0), 'CPU-skinned CSR item must pass joints=0 to GLSL to avoid double-skinning');
    assert.ok(drawJointCounts.includes(4), 'Fast 4-weight item must pass joints=4 to GPU vertex shader');

    // Live animation update (`updateSkinMatrices`) must immediately re-deform CSR VBO to match updated oracle!
    const skin12Moved = makeUnequalJoints(12, 1.35);
    assert.equal(r.updateSkinMatrices('csr_head', skin12Moved.jointMatrices), true);
    const updatedVbo = mock.bufferUploads.get(csrItem.morphed);
    const oracle2 = deformScalarOracle(csrMesh, skin12Moved.jointMatrices, csrMesh.morphWeights);
    for (let v = 0; v < 3; v++) {
      const o = v * VERTEX_STRIDE_FLOATS;
      for (let c = 0; c < 3; c++) {
        assert.ok(Math.abs(updatedVbo[o + c] - oracle2.positions[v * 3 + c]) < 1e-5, `Post-update v${v} pos[${c}] mismatch`);
      }
    }

    r.dispose();
  });
});
