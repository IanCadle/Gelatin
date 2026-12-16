// PR 0.5 Lane 2 Tests: WebGL 2 MeshData.groups + Per-Group pickId,
// Cofactor Normals + Gram-Schmidt Deformed Tangents, Strict CSR Joint-ID Validation,
// and glFieldFs tangent-space `normal` output.
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createScene, mat4, stablePickId } from '../src/core/index.mjs';
import { geom } from '../src/geom/index.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { glFieldFs } from '../src/viewer/viewer-io.mjs';

/** Recording mock WebGL 2 context capturing drawElements slices, uniforms, VBO/tangent uploads, and pick readPixels. */
function createRecordingGl(width = 128, height = 128) {
  let nextId = 1, activeProg = null, boundArrayBuf = null, boundVao = null, boundFbo = null;
  let pickReadValue = 0;
  const bufferUploads = new Map();
  const vaoAttribs = new Map();
  const draws = [];
  const pickDraws = [];
  const uniformsByProg = new Map();
  const shaderSources = [];
  const createdBuffers = [];

  const getUniformMap = (p) => {
    let m = uniformsByProg.get(p);
    if (!m) uniformsByProg.set(p, (m = new Map()));
    return m;
  };
  const progKind = new Map();

  const gl = {
    drawingBufferWidth: width, drawingBufferHeight: height,
    VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86,
    ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, STATIC_DRAW: 0x88e4, DYNAMIC_DRAW: 0x88e8,
    TEXTURE_2D: 0x0de1, TEXTURE0: 0x84c0,
    RGBA: 0x1908, RGBA8: 0x8058, SRGB8_ALPHA8: 0x8c43, RGBA32F: 0x8814, RGBA32UI: 0x8d70, RGBA_INTEGER: 0x8d99, RGB8: 0x8051,
    DEPTH_COMPONENT: 0x1902, DEPTH_COMPONENT24: 0x81a6, DEPTH_ATTACHMENT: 0x8d00, COLOR_ATTACHMENT0: 0x8ce0,
    UNSIGNED_BYTE: 0x1401, UNSIGNED_SHORT: 0x1403, UNSIGNED_INT: 0x1405, FLOAT: 0x1406,
    NEAREST: 0x2600, LINEAR: 0x2601, LINEAR_MIPMAP_LINEAR: 0x2703,
    REPEAT: 0x2901, CLAMP_TO_EDGE: 0x812f, MIRRORED_REPEAT: 0x8370,
    TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800, TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803,
    TEXTURE_COMPARE_MODE: 0x884c, COMPARE_REF_TO_TEXTURE: 0x884e,
    FRAMEBUFFER: 0x8d40, RENDERBUFFER: 0x8d41,
    COLOR_BUFFER_BIT: 0x4000, DEPTH_BUFFER_BIT: 0x0100, COLOR: 0x1800, DEPTH: 0x1801,
    CULL_FACE: 0x0b44, DEPTH_TEST: 0x0b71, BLEND: 0x0be2, SCISSOR_TEST: 0x0c11,
    FRONT: 0x0404, BACK: 0x0405, CW: 0x0900, CCW: 0x0901, LEQUAL: 0x0203, ALWAYS: 0x0207,
    SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303, TRIANGLES: 4,
    getExtension: () => null,
    getParameter: () => 4,
    createProgram: () => ({ id: nextId++ }),
    createShader: (type) => ({ id: nextId++, type }),
    shaderSource: (sh, src) => { sh.src = src; shaderSources.push({ type: sh.type, src }); },
    compileShader: () => {},
    attachShader: (p, sh) => {
      if (sh.type === 0x8b30 && sh.src?.includes('out uvec4 fc')) progKind.set(p, 'pick');
      else if (sh.type === 0x8b30 && sh.src?.includes('void main(){if(M[6].w')) progKind.set(p, 'shadow');
    },
    linkProgram: () => {},
    getProgramParameter: (_p, param) => (param === 0x8b82 ? true : param === 0x8b86 ? 9 : 0),
    getActiveUniform: (_p, i) => ({ name: ['M', 'W', 'NM', 'VP', 'E', 'H', 'joints', 'pid', 'shaded'][i] }),
    getUniformLocation: (_p, name) => ({ name }),
    getShaderInfoLog: () => '',
    getProgramInfoLog: () => '',
    isContextLost: () => false,
    deleteShader: () => {},
    deleteProgram: () => {},
    useProgram: (p) => { activeProg = p; },
    uniform1i: (loc, v) => { if (loc && activeProg) getUniformMap(activeProg).set(loc.name, v); },
    uniform1ui: (loc, v) => { if (loc && activeProg) getUniformMap(activeProg).set(loc.name, v >>> 0); },
    uniform1f: (loc, v) => { if (loc && activeProg) getUniformMap(activeProg).set(loc.name, v); },
    uniform2f: () => {},
    uniform3fv: () => {},
    uniform4f: () => {},
    uniform4fv: (loc, v) => { if (loc && activeProg) getUniformMap(activeProg).set(loc.name, Float32Array.from(v)); },
    uniformMatrix3fv: () => {},
    uniformMatrix4fv: () => {},
    createBuffer: () => { const b = { id: nextId++ }; createdBuffers.push(b); return b; },
    deleteBuffer: () => {},
    bindBuffer: (target, b) => { if (target === 0x8892) boundArrayBuf = b; },
    bufferData: (target, data) => {
      if (target === 0x8892 && boundArrayBuf && ArrayBuffer.isView(data)) {
        bufferUploads.set(boundArrayBuf, new data.constructor(data));
      }
    },
    bufferSubData: (target, _off, data) => {
      if (target === 0x8892 && boundArrayBuf && ArrayBuffer.isView(data)) {
        bufferUploads.set(boundArrayBuf, new data.constructor(data));
      }
    },
    createVertexArray: () => { const v = { id: nextId++ }; vaoAttribs.set(v, new Map()); return v; },
    deleteVertexArray: () => {},
    bindVertexArray: (v) => { boundVao = v; },
    enableVertexAttribArray: () => {},
    vertexAttribPointer: (loc, size, type) => {
      if (boundVao) vaoAttribs.get(boundVao)?.set(loc, { buf: boundArrayBuf, size, type });
    },
    vertexAttribDivisor: () => {},
    vertexAttrib4f: () => {},
    createTexture: () => ({ id: nextId++ }),
    deleteTexture: () => {},
    activeTexture: () => {},
    bindTexture: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    texStorage2D: () => {},
    texParameteri: () => {},
    generateMipmap: () => {},
    createFramebuffer: () => ({ id: nextId++ }),
    deleteFramebuffer: () => {},
    bindFramebuffer: (_t, fb) => { boundFbo = fb; },
    framebufferTexture2D: () => {},
    createRenderbuffer: () => ({ id: nextId++ }),
    deleteRenderbuffer: () => {},
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    framebufferRenderbuffer: () => {},
    viewport: () => {},
    scissor: () => {},
    enable: () => {},
    disable: () => {},
    cullFace: () => {},
    frontFace: () => {},
    depthMask: () => {},
    depthFunc: () => {},
    blendFunc: () => {},
    clear: () => {},
    clearBufferuiv: () => {},
    clearBufferfv: () => {},
    drawArrays: () => {},
    drawElements: (mode, count, type, offset) => {
      const um = getUniformMap(activeProg);
      const rec = {
        mode, count, type, offset,
        vao: boundVao,
        pid: um.get('pid') ?? 0,
        joints: um.get('joints') ?? 0,
        color: um.get('M') ? Array.from(um.get('M').subarray(0, 3)) : null,
        kind: progKind.get(activeProg) ?? 'main',
        fbo: boundFbo,
      };
      if (rec.kind === 'pick') pickDraws.push(rec);
      else draws.push(rec);
    },
    drawElementsInstanced: (mode, count, type, offset, instanceCount) => {
      const um = getUniformMap(activeProg);
      draws.push({ mode, count, type, offset, instanceCount, vao: boundVao, pid: um.get('pid') ?? 0, kind: progKind.get(activeProg) ?? 'main' });
    },
    readPixels: (_x, _y, _w, _h, _fmt, _type, dst) => {
      dst[0] = pickReadValue >>> 0;
    },
  };

  return {
    gl,
    canvas: { width, height, getContext: () => gl },
    bufferUploads,
    vaoAttribs,
    draws,
    pickDraws,
    shaderSources,
    createdBuffers,
    setPickReadValue(v) { pickReadValue = v >>> 0; },
  };
}

/** Build a 2-triangle single-slab mesh split into 2 MeshData.groups sharing one vertex/index buffer. */
function makeTwoGroupMesh({ withIds = true, withCsrSkin = false } = {}) {
  const positions = new Float32Array([
    -1, -0.5, 0,   0, -0.5, 0,  -0.5, 0.5, 0, // group 0: left triangle (indices 0..2)
     0, -0.5, 0,   1, -0.5, 0,   0.5, 0.5, 0, // group 1: right triangle (indices 3..5)
  ]);
  const normals = new Float32Array([
    0, 0, 1, 0, 0, 1, 0, 0, 1,
    0, 0, 1, 0, 0, 1, 0, 0, 1,
  ]);
  const uvs = new Float32Array([0, 0, 1, 0, 0.5, 1, 0, 0, 1, 0, 0.5, 1]);
  const tangents = new Float32Array([
    1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1,
    1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1,
  ]);
  const indices = new Uint32Array([0, 1, 2, 3, 4, 5]);
  const groups = [
    { start: 0, count: 3, materialIndex: 0, ...(withIds ? { id: 'face_skin', name: 'Face Skin' } : {}) },
    { start: 3, count: 3, materialIndex: 1, ...(withIds ? { id: 'left_eye', name: 'Left Eye', pickId: 0x4242 } : {}) },
  ];
  const extra = withCsrSkin ? {
    skinOffsets: new Uint32Array([0, 1, 2, 3, 4, 5, 6]),
    skinJointIds: new Uint32Array([0, 0, 0, 0, 0, 0]),
    skinJointWeights: new Float32Array([1, 1, 1, 1, 1, 1]),
  } : {};
  return geom.raw({ positions, normals, uvs, tangents, indices, groups, ...extra });
}

describe('PR 0.5 Lane 2 — WebGL 2 MeshData.groups & Per-Group pickId', () => {
  it('draws each MeshGroup slice with its own material, shared vertex/index slab, and distinct per-group pickId', async () => {
    const mock = createRecordingGl();
    const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
    await r.init(mock.canvas);

    const mesh = makeTwoGroupMesh({ withIds: true });
    const matSkin = { id: 'mat_skin', color: [0.9, 0.2, 0.1] };
    const matEye = { id: 'mat_eye', color: [0.1, 0.3, 0.95] };
    const scene = createScene('studio');
    const idxSkin = scene.addMaterial(matSkin);
    const idxEye = scene.addMaterial(matEye);
    mesh.groups[0].materialIndex = idxSkin;
    mesh.groups[1].materialIndex = idxEye;
    scene.add('head_unified', mesh, idxSkin);
    r.setScene(scene);

    const cam = { eye: [0, 0, 4], target: [0, 0, 0], fovY: Math.PI / 4, near: 0.1, far: 100 };
    r.render(cam, 0);

    // 1. Both groups share ONE WebGL 2 mesh slab (1 gm, 1 VBO, 1 IBO), drawn via 2 sliced drawElements calls!
    assert.equal(r._s.mesh.size, 1, 'grouped mesh must allocate only 1 shared GPU mesh slab');
    assert.equal(r._s.items.length, 2, '2 MeshData.groups must expand to 2 draw items sharing gm');
    assert.equal(r._s.items[0].gm, r._s.items[1].gm, 'both group items must share identical gm');
    assert.equal(r._s.items[0].vao, r._s.items[1].vao, 'both group items must share identical VAO');

    const mainDraws = mock.draws.filter((d) => d.kind === 'main');
    assert.equal(mainDraws.length, 2, 'expected 2 sliced drawElements calls');
    assert.equal(mainDraws[0].count, 3);
    assert.equal(mainDraws[0].offset, 0);
    assert.equal(mainDraws[1].count, 3);
    assert.equal(mainDraws[1].offset, 3 * 4, 'second group byte offset must be start(3) * sizeof(uint32)');

    // Distinct per-group materials reach M[0].rgb!
    assert.ok(mainDraws[0].color[0] > 0.8 && mainDraws[0].color[2] < 0.2, 'group 0 must draw with mat_skin color');
    assert.ok(mainDraws[1].color[2] > 0.8 && mainDraws[1].color[0] < 0.2, 'group 1 must draw with mat_eye color');

    // Distinct per-group pickIds (matching WebGPU LiveScene `${objId}/${groupId}` & explicit g.pickId)!
    const expectedSkinPid = stablePickId('head_unified/face_skin');
    const expectedEyePid = 0x4242;
    assert.equal(r._s.items[0].pickId, expectedSkinPid);
    assert.equal(r._s.items[1].pickId, expectedEyePid);
    assert.notEqual(r._s.items[0].pickId, r._s.items[1].pickId);

    // 2. Picking emits both distinct pickIds and resolves each group's id/name!
    mock.setPickReadValue(expectedSkinPid);
    const hitSkin = await r.pickAt(32, 64, cam);
    assert.equal(hitSkin.hit, true);
    assert.equal(hitSkin.pickId, expectedSkinPid);
    assert.equal(hitSkin.id, 'face_skin');
    assert.equal(hitSkin.objectId, 'face_skin');
    assert.equal(hitSkin.name, 'Face Skin');

    mock.setPickReadValue(expectedEyePid);
    const hitEye = await r.pickAt(96, 64, cam);
    assert.equal(hitEye.hit, true);
    assert.equal(hitEye.pickId, expectedEyePid);
    assert.equal(hitEye.id, 'left_eye');
    assert.equal(hitEye.objectId, 'left_eye');
    assert.equal(hitEye.name, 'Left Eye');

    assert.equal(mock.pickDraws.length, 4, '2 pickAt calls x 2 group slices = 4 pick draws');
    assert.deepEqual(mock.pickDraws.slice(0, 2).map((d) => [d.offset, d.count, d.pid]), [
      [0, 3, expectedSkinPid],
      [12, 3, expectedEyePid],
    ]);

    // 3. Live updateTransform syncs siblings, and removeObject cleans up all group slices + groupPick entries!
    assert.equal(r.updateTransform('head_unified', { pos: [2, 3, 4], scale: [-1, 1, 1] }), true);
    assert.equal(r._s.items[0].mirrored, true);
    assert.equal(r._s.items[1].mirrored, true, 'sibling group must inherit mirrored winding state');
    assert.equal(r.removeObject('head_unified'), true);
    assert.equal(r._s.items.length, 0, 'removeObject must remove all group slices');
    assert.equal(r._s.groupPick.size, 0, 'removeObject must clear groupPick entries');

    // 4. Also verify inline `group.material` + `material: [matA, matB]` array syntax on raw scene object!
    const meshArr = makeTwoGroupMesh({ withIds: true });
    meshArr.groups[1].material = { color: [0.1, 0.9, 0.2] }; // inline group.material overrides materialIndex
    mock.draws.length = 0;
    r.setScene({
      objects: [{ id: 'arr_obj', mesh: meshArr, material: [{ color: [0.95, 0.15, 0.1] }, { color: [0.1, 0.1, 0.9] }] }],
    });
    r.render(cam, 0);
    const arrDraws = mock.draws.filter((d) => d.kind === 'main');
    assert.equal(arrDraws.length, 2);
    assert.ok(arrDraws[0].color[0] > 0.8 && arrDraws[0].color[1] < 0.25, 'group 0 resolves from material array[0]');
    assert.ok(arrDraws[1].color[1] > 0.8 && arrDraws[1].color[2] < 0.3, 'group 1 resolves inline group.material override');

    r.dispose();
  });

  it('deforms a CSR-skinned multi-group mesh ONCE on the shared vertex slab and shares VAO across slices', async () => {
    const mock = createRecordingGl();
    const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
    await r.init(mock.canvas);

    const mesh = makeTwoGroupMesh({ withIds: true, withCsrSkin: true });
    const jm = mat4.fromTRS([1.5, 0, 0], [0, 0, 0], [1, 1, 1]);
    const scene = createScene('studio');
    const m0 = scene.addMaterial({ color: '#dd4444' });
    const m1 = scene.addMaterial({ color: '#4444dd' });
    mesh.groups[0].materialIndex = m0;
    mesh.groups[1].materialIndex = m1;
    scene.addSkin({ jointCount: 1, jointMatrices: jm });
    scene.add('skinned_grouped', mesh, m0, { skinIndex: 0 });
    r.setScene(scene);

    assert.equal(r._s.items.length, 2);
    assert.equal(r._s.items[0].cpuSkinned, true);
    assert.equal(r._s.items[1].cpuSkinned, true);
    assert.equal(r._s.items[0].morphed, r._s.items[1].morphed, 'all groups must share ONE deformed VBO');
    assert.equal(r._s.items[0].morphedTan, r._s.items[1].morphedTan, 'all groups must share ONE deformed tangent VBO');
    assert.equal(r._s.items[0].vao, r._s.items[1].vao, 'all groups must share ONE deformed VAO');

    // Update pose -> deformed VBO moves by +3 on X
    const jm2 = mat4.fromTRS([3.0, 0, 0], [0, 0, 0], [1, 1, 1]);
    assert.equal(r.updateSkinMatrices('skinned_grouped', jm2), true);
    const uploaded = mock.bufferUploads.get(r._s.items[0].morphed);
    assert.ok(Math.abs(uploaded[0] - 2.0) < 1e-5, `expected v0.x = -1 + 3 = 2.0, got ${uploaded[0]}`);
    assert.equal(r._s.items[0].vao, r._s.items[1].vao);

    r.dispose();
  });
});

describe('PR 0.5 Lane 2 — WebGL 2 Cofactor Normals & Gram-Schmidt Deformed Tangents', () => {
  function runSingleJointScaleCase(scale, restNormal, restTangent) {
    const mock = createRecordingGl();
    const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
    return r.init(mock.canvas).then(() => {
      // Single triangle whose rest normal is restNormal and rest tangent is restTangent
      const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
      const normals = new Float32Array([...restNormal, ...restNormal, ...restNormal]);
      const uvs = new Float32Array([0, 0, 1, 0, 0, 1]);
      const tangents = new Float32Array([...restTangent, ...restTangent, ...restTangent]);
      const indices = new Uint32Array([0, 1, 2]);
      const mesh = geom.raw({
        positions, normals, uvs, tangents, indices,
        skinOffsets: new Uint32Array([0, 1, 2, 3]),
        skinJointIds: new Uint32Array([0, 0, 0]),
        skinJointWeights: new Float32Array([1, 1, 1]),
      });
      const jm = mat4.fromTRS([0, 0, 0], [0, 0, 0], scale);
      r.setScene({
        objects: [{ id: 'scaled', mesh, skinIndex: 0 }],
        skins: [{ jointCount: 1, jointMatrices: jm }],
      });
      const item = r._s.items[0];
      const vbo = mock.bufferUploads.get(item.morphed);
      const tanVbo = mock.bufferUploads.get(item.morphedTan);
      const loc10 = mock.vaoAttribs.get(item.vao)?.get(10);
      assert.equal(loc10?.buf, item.morphedTan, 'deformed tangent VBO must be bound at attribute location 10');
      const out = {
        normal: [vbo[3], vbo[4], vbo[5]],
        tangent: [tanVbo[0], tanVbo[1], tanVbo[2], tanVbo[3]],
      };
      r.dispose();
      return out;
    });
  }

  it('computes exact 3x3 inverse-transpose cofactor normals & Gram-Schmidt tangents under non-uniform scale (2, 0.5, 1)', async () => {
    // Diagonal rest normal n = normalize(1, 1, 0), rest tangent t = normalize(1, -1, 0) (orthogonal to n, w = +1)
    const invS2 = Math.SQRT1_2;
    const { normal, tangent } = await runSingleJointScaleCase([2, 0.5, 1], [invS2, invS2, 0], [invS2, -invS2, 0, 1]);

    // Analytical oracle under S = diag(2, 0.5, 1):
    // S^{-T} * n = (invS2 / 2, invS2 / 0.5, 0) = invS2 * (0.5, 2, 0) -> normalized = (1/sqrt(17), 4/sqrt(17), 0)
    const expNx = 1 / Math.sqrt(17), expNy = 4 / Math.sqrt(17), expNz = 0;
    assert.ok(Math.abs(normal[0] - expNx) < 1e-5, `cofactor nx expected ${expNx}, got ${normal[0]}`);
    assert.ok(Math.abs(normal[1] - expNy) < 1e-5, `cofactor ny expected ${expNy}, got ${normal[1]}`);
    assert.ok(Math.abs(normal[2] - expNz) < 1e-5, `cofactor nz expected ${expNz}, got ${normal[2]}`);

    // Analytical tangent under S = diag(2, 0.5, 1):
    // S * t = invS2 * (2, -0.5, 0), which is ALREADY perpendicular to cofactor normal (dot = 2*1 - 0.5*4 = 0)!
    // Normalized = (4/sqrt(17), -1/sqrt(17), 0), handedness w = +1 (det > 0).
    const expTx = 4 / Math.sqrt(17), expTy = -1 / Math.sqrt(17), expTz = 0;
    assert.ok(Math.abs(tangent[0] - expTx) < 1e-5, `tangent x expected ${expTx}, got ${tangent[0]}`);
    assert.ok(Math.abs(tangent[1] - expTy) < 1e-5, `tangent y expected ${expTy}, got ${tangent[1]}`);
    assert.ok(Math.abs(tangent[2] - expTz) < 1e-5, `tangent z expected ${expTz}, got ${tangent[2]}`);
    assert.equal(tangent[3], 1, 'positive-det non-uniform scale preserves handedness w = +1');

    // Verify strict orthogonality & unit length
    const dotTN = tangent[0] * normal[0] + tangent[1] * normal[1] + tangent[2] * normal[2];
    assert.ok(Math.abs(dotTN) < 1e-6, `Gram-Schmidt tangent must be orthogonal to cofactor normal (dot=${dotTN})`);
    assert.ok(Math.abs(Math.hypot(tangent[0], tangent[1], tangent[2]) - 1) < 1e-6);
  });

  it('flips tangent handedness w under mirrored negative scale (-2, 0.5, 1) and preserves cofactor normal orientation', async () => {
    const invS2 = Math.SQRT1_2;
    const { normal, tangent } = await runSingleJointScaleCase([-2, 0.5, 1], [invS2, invS2, 0], [invS2, -invS2, 0, 1]);

    // Under S = diag(-2, 0.5, 1): det = -1 < 0 -> detSign = -1.
    // Cofactor columns: c0 = (0.5, 0, 0), c1 = (0, -2, 0), c2 = (0, 0, -1).
    // C * n * detSign = (-0.5*nx, 2*ny, nz) -> normalized (-1/sqrt(17), 4/sqrt(17), 0)!
    const expNx = -1 / Math.sqrt(17), expNy = 4 / Math.sqrt(17);
    assert.ok(Math.abs(normal[0] - expNx) < 1e-5, `reflected cofactor nx expected ${expNx}, got ${normal[0]}`);
    assert.ok(Math.abs(normal[1] - expNy) < 1e-5, `reflected cofactor ny expected ${expNy}, got ${normal[1]}`);
    assert.equal(tangent[3], -1, 'negative-det mirrored joint scale must flip tangent handedness w to -1');
    const dotTN = tangent[0] * normal[0] + tangent[1] * normal[1] + tangent[2] * normal[2];
    assert.ok(Math.abs(dotTN) < 1e-6, `reflected tangent must stay orthogonal to cofactor normal (dot=${dotTN})`);
  });

  it('uses geometric triangle normal fallback without NaNs when joint scale is singular (1, 1, 0)', async () => {
    // Triangle lies in XY plane (v0=(0,0,0), v1=(1,0,0), v2=(0,1,0)), collapsed along Z (det = 0):
    // geometric face normal is strictly (0, 0, +1)!
    const { normal, tangent } = await runSingleJointScaleCase([1, 1, 0], [0, 0, 1], [1, 0, 0, 1]);
    assert.ok(normal.every(Number.isFinite) && tangent.every(Number.isFinite), 'singular scale must produce finite normals & tangents');
    assert.ok(Math.abs(normal[2] - 1) < 1e-5, `singular geometric fallback must recover face normal (0,0,1), got ${normal}`);
    assert.ok(Math.abs(tangent[0] - 1) < 1e-5 && tangent[3] === 1);
  });
});

describe('PR 0.5 Lane 2 — Strict CSR Joint-ID Validation (RangeError)', () => {
  it('throws a descriptive RangeError when CSR skinJointIds contains an out-of-range joint index instead of silently clamping', async () => {
    const mock = createRecordingGl();
    const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
    await r.init(mock.canvas);

    const makeBadMesh = (badJointId) => geom.raw({
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: new Float32Array([0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2]),
      skinOffsets: new Uint32Array([0, 1, 2, 3]),
      skinJointIds: new Uint32Array([0, badJointId, 0]),
      skinJointWeights: new Float32Array([1, 1, 1]),
    });

    const skin4 = { jointCount: 4, jointMatrices: new Float32Array(4 * 16) };
    for (let j = 0; j < 4; j++) mat4.identity(skin4.jointMatrices.subarray(j * 16, j * 16 + 16));

    assert.throws(
      () => r.setScene({ objects: [{ id: 'bad_hi', mesh: makeBadMesh(4), skinIndex: 0 }], skins: [skin4] }),
      (err) => err instanceof RangeError && /skinJointIds\[1\]/.test(err.message) && /jointCount=4/.test(err.message),
      'jointId == jointCount (4) must throw RangeError naming index and jointCount',
    );

    assert.throws(
      () => r.setScene({ objects: [{ id: 'bad_far', mesh: makeBadMesh(999), skinIndex: 0 }], skins: [skin4] }),
      (err) => err instanceof RangeError && /999/.test(err.message) && /out of range/i.test(err.message),
      'jointId = 999 must throw descriptive RangeError',
    );

    // Raw uncoerced negative signed joint id (Int32Array) must also throw RangeError!
    const negMesh = {
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: new Float32Array([0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2]),
      skinOffsets: new Uint32Array([0, 1, 2, 3]),
      skinJointIds: new Int32Array([0, -1, 0]),
      skinJointWeights: new Float32Array([1, 1, 1]),
    };
    assert.throws(
      () => r.setScene({ objects: [{ id: 'bad_neg', mesh: negMesh, skinIndex: 0 }], skins: [skin4] }),
      (err) => err instanceof RangeError && /-1/.test(err.message),
      'negative jointId must throw RangeError',
    );

    r.dispose();
  });
});

describe('PR 0.5 Lane 2 — glFieldFs Tangent-Space `normal` Output Support', () => {
  it('applies tangent-space o.normal via vertex TBN / cotangent frame with orthonormal fallback when G4MaterialOut declares normal', () => {
    const srcWithNormal = `
struct G4FieldInput { vec3 pos; vec3 normal; vec2 uv; float time; float curvature; float cavity; float thickness; vec3 viewDir; vec3 cameraPos; vec4 tangent; };
struct G4MaterialOut { vec3 color; float roughness; float metallic; vec3 normal; };
G4MaterialOut g4_eval_material(G4FieldInput inp) {
  return G4MaterialOut(vec3(0.8), 0.25, 0.0, vec3(0.5, 0.0, 0.866));
}`;
    const fs = glFieldFs(srcWithNormal, []);
    assert.match(fs, /vec3 fn0=o\.normal;/, 'glFieldFs must read o.normal when declared on G4MaterialOut');
    assert.match(fs, /mat3 ftbn=hasVT\?mat3\(vT,vB,N\):frame\(N,/, 'glFieldFs must build tangent-space TBN from vertex tangent or cotangent frame');
    assert.match(fs, /vec3 nw=ftbn\*vec3\(fn0\.xy\*M\[5\]\.y,max\(fn0\.z,\.05\)\);/, 'glFieldFs must transform tangent-space normal into world space');

    const srcWithoutNormal = `
struct G4FieldInput { vec3 pos; vec3 normal; vec2 uv; float time; float curvature; float cavity; float thickness; vec3 viewDir; vec3 cameraPos; };
struct G4MaterialOut { vec3 color; float roughness; float metallic; };
G4MaterialOut g4_eval_material(G4FieldInput inp) {
  return G4MaterialOut(vec3(0.8), 0.25, 0.0);
}`;
    const fsPlain = glFieldFs(srcWithoutNormal, []);
    assert.doesNotMatch(fsPlain, /o\.normal/, 'glFieldFs must not reference o.normal when not declared on G4MaterialOut');
  });
});
