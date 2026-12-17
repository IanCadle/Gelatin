import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';

import * as root from '../src/index.mjs';
import * as geomMod from '../src/geom/index.mjs';
import {
  bevelBox,
  catmullRomSpline,
  computePrincipalCurvature,
  createSpline,
  mergeMeshes,
  offsetPolygon,
  panel,
  sphere,
  sweep,
  terrainMesh,
  tubeFromCurve,
  voronoiFracture,
} from '../src/geom/index.mjs';
import { checkReachability } from '../src/constraints/index.mjs';
import { KTX2_SUPERCOMPRESSION, parseKTX2, parseKTX2Sync } from '../src/gltf/ktx2.mjs';
import { loadGLB, parseGLB, parseGLTF } from '../src/gltf/import.mjs';
import { createAnimationMixer } from '../src/anim/index.mjs';

function buildGLB(jsonObj, binChunk = null) {
  const jsonBytes = Buffer.from(JSON.stringify(jsonObj), 'utf8');
  const jsonPad = (4 - (jsonBytes.length % 4)) % 4;
  const jsonLen = jsonBytes.length + jsonPad;
  const binBytes = binChunk ? Buffer.from(binChunk.buffer, binChunk.byteOffset, binChunk.byteLength) : null;
  const binPad = binBytes ? (4 - (binBytes.length % 4)) % 4 : 0;
  const binLen = binBytes ? binBytes.length + binPad : 0;
  const totalLen = 12 + 8 + jsonLen + (binBytes ? 8 + binLen : 0);
  const out = Buffer.alloc(totalLen);
  out.writeUInt32LE(0x46546c67, 0); // glTF
  out.writeUInt32LE(2, 4);
  out.writeUInt32LE(totalLen, 8);
  out.writeUInt32LE(jsonLen, 12);
  out.writeUInt32LE(0x4e4f534a, 16); // JSON
  jsonBytes.copy(out, 20);
  for (let i = 0; i < jsonPad; i++) out[20 + jsonBytes.length + i] = 0x20;
  if (binBytes) {
    const off = 20 + jsonLen;
    out.writeUInt32LE(binLen, off);
    out.writeUInt32LE(0x004e4942, off + 4); // BIN
    binBytes.copy(out, off + 8);
  }
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

function buildSyntheticKTX2({ vkFormat, width, height, supercompressionScheme = 0, mipData, uncompressedByteLength }) {
  const headerLen = 80;
  const levelIndexLen = 24;
  const dfdOffset = headerLen + levelIndexLen;
  const dfdLen = 4; // minimal totalSize header
  const dataOffset = dfdOffset + dfdLen;
  const out = new Uint8Array(dataOffset + mipData.byteLength);
  const magic = [0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a];
  out.set(magic, 0);
  const dv = new DataView(out.buffer);
  dv.setUint32(12, vkFormat, true);
  dv.setUint32(16, 1, true); // typeSize
  dv.setUint32(20, width, true);
  dv.setUint32(24, height, true);
  dv.setUint32(28, 0, true);
  dv.setUint32(32, 0, true);
  dv.setUint32(36, 1, true); // faceCount
  dv.setUint32(40, 1, true); // levelCount
  dv.setUint32(44, supercompressionScheme, true);
  dv.setUint32(48, dfdOffset, true);
  dv.setUint32(52, dfdLen, true);
  dv.setUint32(80, dataOffset, true); // level[0].byteOffset low
  dv.setUint32(88, mipData.byteLength, true); // byteLength low
  dv.setUint32(96, uncompressedByteLength ?? mipData.byteLength, true); // uncompressedByteLength low
  dv.setUint32(dfdOffset, dfdLen, true);
  out.set(mipData, dataOffset);
  return out;
}

describe('Launch P2 Wave 1 — Lane 3 (geom / constraints / glTF)', () => {
  it('#28: root.geom exposes the exact same keys as geom module including triangulateContours', () => {
    assert.deepStrictEqual(Object.keys(root.geom).sort(), Object.keys(geomMod.geom).sort());
    assert.strictEqual(root.geom.triangulateContours, geomMod.geom.triangulateContours);
    const tris = root.geom.triangulateContours([[[0, 0], [2, 0], [2, 2], [0, 2]]]);
    assert.strictEqual(tris.length, 6);
  });

  it('#27/#79: panel supports facing and doubleSided options with correct orientation & winding', () => {
    const px = panel(2, 3, { facing: '+x' });
    assert.ok(px.normals[0] > 0.99 && Math.abs(px.normals[1]) < 1e-5 && Math.abs(px.normals[2]) < 1e-5);
    const py = panel(2, 3, { facing: '+y' });
    assert.ok(py.normals[1] > 0.99 && Math.abs(py.normals[0]) < 1e-5 && Math.abs(py.normals[2]) < 1e-5);
    const nz = panel(2, 3, { facing: '-z' });
    assert.ok(nz.normals[2] < -0.99);

    const single = panel(2, 2, { doubleSided: false });
    const dbl = panel(2, 2, { doubleSided: true, facing: '+y' });
    assert.strictEqual(dbl.indexCount, single.indexCount * 2);
    // Front face points +Y, back face points -Y
    const vHalf = dbl.vertexCount / 2;
    assert.ok(dbl.normals[1] > 0.99);
    assert.ok(dbl.normals[vHalf * 3 + 1] < -0.99);
  });

  it('#27/#79: sweep accepts upHint (aliasing up) and offsetPolygon accepts arcTolerance', () => {
    const profile = [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]];
    const pathPts = [[0, 0, 0], [1, 0, 0], [2, 0, 1]];
    const mUp = sweep(profile, pathPts, { up: [0, 1, 0] });
    const mHint = sweep(profile, pathPts, { upHint: [0, 1, 0] });
    assert.deepStrictEqual(Array.from(mHint.positions), Array.from(mUp.positions));

    const sq = [[0, 0], [2, 0], [2, 2], [0, 2]];
    const coarse = offsetPolygon(sq, 0.5, { join: 'round', arcTolerance: 0.2 });
    const fine = offsetPolygon(sq, 0.5, { join: 'round', arcTolerance: 0.005 });
    assert.ok(fine.length > coarse.length, `expected fine (${fine.length}) > coarse (${coarse.length})`);
    assert.throws(() => offsetPolygon(sq, 0.5, { join: 'round', arcTolerance: 0 }), RangeError);
    assert.throws(() => offsetPolygon(sq, 0.5, { join: 'round', arcTolerance: NaN }), RangeError);

    // voronoiFracture minVolume also accepted without unknown option
    const shards = voronoiFracture(bevelBox(1, 1, 1, 0.05, 1), 4, { minVolume: 1e-4, seed: 7 });
    assert.ok(shards.length >= 1);
  });

  it('#74: computePrincipalCurvature returns both mean/gaussian and meanCurvature/gaussianCurvature', () => {
    const s = sphere(2.0, 16, 12);
    const res = computePrincipalCurvature(s.positions, s.normals, s.indices);
    assert.ok(res.mean instanceof Float32Array);
    assert.ok(res.gaussian instanceof Float32Array);
    assert.strictEqual(res.mean, res.meanCurvature);
    assert.strictEqual(res.gaussian, res.gaussianCurvature);
    assert.strictEqual(res.mean.length, s.vertexCount);
    assert.ok(Number.isFinite(res.mean[0]));
    assert.ok(Number.isFinite(res.gaussian[0]));

    const empty = computePrincipalCurvature(new Float32Array(0), new Float32Array(0), new Uint32Array(0));
    assert.strictEqual(empty.mean, empty.meanCurvature);
    assert.strictEqual(empty.gaussian, empty.gaussianCurvature);
  });

  it('#75/#76: terrainMesh supports 2-arg opts, computeDerivatives, uvMode metric, centered box, {polygon}, and {x,y} hole points', () => {
    const side = 11;
    const h = new Float32Array(side * side);
    for (let z = 0; z < side; z++) {
      for (let x = 0; x < side; x++) {
        h[z * side + x] = Math.sin(x * 0.5) * 0.8 + Math.cos(z * 0.5) * 0.8;
      }
    }

    const base = terrainMesh(h, { size: 10 });
    const noDeriv = terrainMesh(h, { size: 10, computeDerivatives: false });
    for (let i = 0; i < noDeriv.vertexCount; i++) {
      assert.strictEqual(noDeriv.attributes[i * 4], 0);
      assert.strictEqual(noDeriv.attributes[i * 4 + 1], 1);
      assert.strictEqual(noDeriv.attributes[i * 4 + 2], 0);
      assert.strictEqual(noDeriv.attributes[i * 4 + 3], 1);
    }

    const metric = terrainMesh(h, null, null, { size: 20, uvMode: 'metric' });
    const lastUvIdx = (metric.vertexCount - 1) * 2;
    assert.ok(Math.abs(metric.uvs[lastUvIdx] - 20) < 1e-4);
    assert.ok(Math.abs(metric.uvs[lastUvIdx + 1] - 20) < 1e-4);

    // Centered box hole { x, z, width, depth }
    const centeredBox = terrainMesh(h, { size: 10, holes: [{ x: 0, z: 0, width: 3, depth: 3 }] });
    assert.ok(centeredBox.indexCount < base.indexCount, 'centered box hole should cut triangles');

    // Wrapped { polygon } hole
    const wrappedPoly = terrainMesh(h, {
      size: 10,
      holes: [{ polygon: [[-2, -2], [2, -2], [2, 2], [-2, 2]] }],
    });
    assert.ok(wrappedPoly.indexCount < base.indexCount, '{ polygon } hole should cut triangles');

    // #76: { x, y } Point2D polygon hole produces exact same cut as [x, z] array form
    const arrPoly = terrainMesh(h, {
      size: 10,
      holes: [[[-2, -2], [2, -2], [2, 2], [-2, 2]]],
    });
    const objPoly = terrainMesh(h, {
      size: 10,
      holes: [[{ x: -2, y: -2 }, { x: 2, y: -2 }, { x: 2, y: 2 }, { x: -2, y: 2 }]],
    });
    assert.strictEqual(objPoly.indexCount, arrPoly.indexCount);
    assert.strictEqual(wrappedPoly.indexCount, arrPoly.indexCount);

    // Non-finite hole coordinates throw RangeError
    assert.throws(
      () => terrainMesh(h, { size: 10, holes: [[{ x: NaN, y: 0 }, { x: 1, y: 0 }, { x: 0, y: 1 }]] }),
      RangeError,
    );
  });

  it('#77: checkReachability passes diagonal corner gaps wider than capsule diameter and blocks narrower ones', () => {
    const runGap = (d) => checkReachability([-3, 3], [3, -3], {
      obstacles: [
        { min: [-50, 0, -50], max: [0, 2, 0] },
        { min: [d, 0, d], max: [50, 2, 50] },
      ],
      capsuleRadius: 0.32,
      gridStep: 0.1,
    });

    const r53 = runGap(0.53);
    assert.strictEqual(r53.reachable, true, `d=0.53 (gap 0.75m > 0.64m) should be reachable, got ${r53.blockedReason}`);
    const r60 = runGap(0.6);
    assert.strictEqual(r60.reachable, true, `d=0.60 (gap 0.85m > 0.64m) should be reachable, got ${r60.blockedReason}`);
    const r40 = runGap(0.4);
    assert.strictEqual(r40.reachable, false, 'd=0.40 (gap 0.566m < 0.64m) should be blocked');
  });

  it('#78: mergeMeshes preserves CSR skinning (>4 influences) and CSR morph deltas', () => {
    const makeSkinnedCsr = (offsetX, jointBase, morphDx) => {
      const m = bevelBox(0.5, 0.5, 0.5, 0.05, 0);
      const vc = m.vertexCount;
      // 6 influences per vertex
      const skinOffsets = new Uint32Array(vc + 1);
      const skinJointIds = new Uint16Array(vc * 6);
      const skinJointWeights = new Float32Array(vc * 6);
      for (let v = 0; v < vc; v++) {
        m.positions[v * 3] += offsetX;
        skinOffsets[v] = v * 6;
        for (let k = 0; k < 6; k++) {
          skinJointIds[v * 6 + k] = jointBase + k;
          skinJointWeights[v * 6 + k] = 1 / 6;
        }
      }
      skinOffsets[vc] = vc * 6;
      // 1 morph target on first 2 vertices
      const morphOffsets = new Uint32Array(vc + 1);
      for (let v = 0; v <= vc; v++) morphOffsets[v] = Math.min(v, 2);
      const morphTargetIds = new Uint16Array([0, 0]);
      const morphPosDeltas = new Float32Array([morphDx, 0, 0, morphDx * 2, 0, 0]);
      return {
        ...m,
        skinOffsets,
        skinJointIds,
        skinJointWeights,
        morphOffsets,
        morphTargetIds,
        morphPosDeltas,
        morphTargetNames: ['smile'],
        morphWeights: new Float32Array([0.5]),
      };
    };

    const a = makeSkinnedCsr(-1, 0, 0.1);
    const b = makeSkinnedCsr(1, 10, 0.25);
    const merged = mergeMeshes([a, b]);

    assert.ok(merged.skinOffsets instanceof Uint32Array);
    assert.strictEqual(merged.skinOffsets.length, a.vertexCount + b.vertexCount + 1);
    assert.strictEqual(merged.skinJointIds.length, (a.vertexCount + b.vertexCount) * 6);
    // Verify 6th influence of mesh A vertex 0 and mesh B vertex 0 survived intact
    assert.strictEqual(merged.skinJointIds[5], 5);
    const bStart = merged.skinOffsets[a.vertexCount];
    assert.strictEqual(bStart, a.vertexCount * 6);
    assert.strictEqual(merged.skinJointIds[bStart + 5], 15);
    assert.ok(Math.abs(merged.skinJointWeights[bStart + 5] - 1 / 6) < 1e-6);

    // Verify CSR morph deltas preserved for both A and B
    assert.ok(merged.morphOffsets instanceof Uint32Array);
    assert.strictEqual(merged.morphOffsets.length, a.vertexCount + b.vertexCount + 1);
    assert.strictEqual(merged.morphTargetIds.length, 4);
    assert.ok(Math.abs(merged.morphPosDeltas[0] - 0.1) < 1e-6);
    const bMorphStart = merged.morphOffsets[a.vertexCount];
    assert.strictEqual(bMorphStart, 2);
    assert.ok(Math.abs(merged.morphPosDeltas[bMorphStart * 3] - 0.25) < 1e-6);
    assert.deepStrictEqual(merged.morphTargetNames, ['smile']);
  });

  it('#80: checkReachability abutmentErrors respects explicit walkableBox topY', () => {
    const res = checkReachability([0, 0], [10, 0], {
      sampleHeight: (x) => (x > 2.6 && x < 7.4 ? -2 : 0.6),
      walkableBoxes: [{ id: 'bridge', min: [2.5, 0, -1], max: [7.5, 0.2, 1], topY: 0.5 }],
      maxStepHeight: 0.35,
    });
    assert.strictEqual(res.reachable, true);
    assert.strictEqual(res.abutmentErrors.length, 2);
    for (const err of res.abutmentErrors) {
      assert.strictEqual(err.deckY, 0.5);
      assert.ok(Math.abs(err.stepError - 0.1) < 1e-5, `expected stepError ~0.1, got ${err.stepError}`);
      assert.strictEqual(err.ok, true);
    }
  });

  it('#81: createSpline and tubeFromCurve reject non-finite coords, reject unknown options, and honor zero radiusFn taper', () => {
    assert.throws(() => createSpline({ points: [[0, 0, 0], [1, NaN, 0], [2, 0, 0]] }), RangeError);
    assert.throws(() => catmullRomSpline([[0, 0, 0], [1, Infinity, 0], [2, 0, 0]]), RangeError);
    assert.throws(() => createSpline({ points: [[0, 0, 0], [1, 0, 0]], unknownOpt: true }), TypeError);
    assert.throws(() => createSpline({ type: 'invalid', points: [[0, 0, 0], [1, 0, 0]] }), RangeError);

    const s = catmullRomSpline([[0, 0, 0], [1, 0, 0], [2, 0, 0]]);
    assert.throws(() => tubeFromCurve(s, { radialSegment: 4 }), TypeError);

    const tapered = tubeFromCurve(s, {
      tubularSegments: 4,
      radialSegments: 6,
      radius: 1.0,
      radiusFn: (u) => 1 - u,
    });
    // Last ring at u=1 should be near (2, 0, 0) with radius ~1e-5 (not radius 1.0!)
    const stride = 7; // radialSegments + 1
    const lastRingStart = 4 * stride;
    let maxDistFromCenter = 0;
    for (let j = 0; j < stride; j++) {
      const idx = (lastRingStart + j) * 3;
      const d = Math.hypot(tapered.positions[idx] - 2, tapered.positions[idx + 1], tapered.positions[idx + 2]);
      if (d > maxDistFromCenter) maxDistFromCenter = d;
    }
    assert.ok(maxDistFromCenter < 1e-3, `expected tapered tip radius ~1e-5, got ${maxDistFromCenter}`);
  });

  it('#91: sync parseGLB/parseKTX2Sync refuse still-deflated ZLIB BC7 KTX2 and warn cleanly while async loadGLB inflates it', async () => {
    // 4x4 BC7 block = 16 bytes
    const rawBc7 = new Uint8Array(16);
    for (let i = 0; i < 16; i++) rawBc7[i] = 0x10 + i;
    const deflated = zlib.deflateSync(rawBc7);
    const ktx2 = buildSyntheticKTX2({
      vkFormat: 145, // VK_FORMAT_BC7_UNORM_BLOCK
      width: 4,
      height: 4,
      supercompressionScheme: KTX2_SUPERCOMPRESSION.ZLIB,
      mipData: deflated,
      uncompressedByteLength: 16,
    });

    const syncParsed = parseKTX2Sync(ktx2);
    assert.strictEqual(syncParsed.needsTranscoder, true);

    const glb = buildGLB(
      {
        asset: { version: '2.0' },
        extensionsUsed: ['KHR_texture_basisu'],
        buffers: [{ byteLength: ktx2.byteLength }],
        bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: ktx2.byteLength }],
        images: [{ bufferView: 0, mimeType: 'image/ktx2', name: 'bc7_zlib' }],
        textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
        materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
      },
      ktx2,
    );

    const syncAsset = parseGLB(glb);
    assert.strictEqual(syncAsset.images[0].compressedData, undefined);
    assert.strictEqual(syncAsset.images[0].mipLevels, undefined);
    assert.strictEqual(syncAsset.textures[0].compressedData, undefined);
    assert.ok(
      syncAsset.warnings.some((w) => /ZLIB|loadGLB/i.test(w)),
      `expected sync warning mentioning ZLIB/loadGLB, got: ${JSON.stringify(syncAsset.warnings)}`,
    );

    const asyncAsset = await loadGLB(glb);
    assert.strictEqual(asyncAsset.images[0].ktx2.needsTranscoder, false);
    assert.ok(asyncAsset.images[0].compressedData instanceof Uint8Array);
    assert.deepStrictEqual(Array.from(asyncAsset.images[0].compressedData), Array.from(rawBc7));
    assert.strictEqual(asyncAsset.warnings.length, 0);

    const asyncKtx = await parseKTX2(ktx2);
    assert.strictEqual(asyncKtx.needsTranscoder, false);
    assert.deepStrictEqual(Array.from(asyncKtx.mipLevels[0].data), Array.from(rawBc7));
  });

  it('#92: loadGLB(bytes, { baseUrl }) fetches external buffers and images from baseUrl', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-glb-ext-'));
    try {
      // External triangle position buffer (3 vertices * 3 floats = 36 bytes)
      const posF32 = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
      const posBytes = new Uint8Array(posF32.buffer);
      fs.writeFileSync(path.join(tmpDir, 'extra.bin'), posBytes);

      // Minimal valid 1x1 PNG signature bytes
      const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44]);
      fs.writeFileSync(path.join(tmpDir, 'tex.png'), pngBytes);

      const glb = buildGLB({
        asset: { version: '2.0' },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0 }],
        buffers: [{ uri: 'extra.bin', byteLength: posBytes.byteLength }],
        bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: posBytes.byteLength }],
        accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] }],
        images: [{ uri: 'tex.png' }],
        textures: [{ source: 0 }],
        materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
      });

      const asset = await loadGLB(glb, { baseUrl: tmpDir });
      assert.strictEqual(asset.meshes.length, 1);
      const primMesh = asset.meshes[0].primitives[0].mesh;
      assert.strictEqual(primMesh.vertexCount, 3);
      assert.ok(Math.abs(primMesh.positions[3] - 1) < 1e-6);
      assert.ok(asset.images[0].bytes instanceof Uint8Array);
      assert.strictEqual(asset.images[0].bytes.byteLength, pngBytes.byteLength);
      assert.strictEqual(asset.warnings.length, 0);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('#93: KHR_animation_pointer validates samplers and drops NaN/non-monotonic/bad-stride channels cleanly', () => {
    const timesNan = new Float32Array([0, NaN]);
    const transVals = new Float32Array([0, 0, 0, 1, 2, 3]);
    const timesDec = new Float32Array([1.0, 0.5]);
    const valsNan = new Float32Array([0, NaN, 0, 1, 2, 3]);
    const bin = Buffer.concat([
      Buffer.from(timesNan.buffer),
      Buffer.from(transVals.buffer),
      Buffer.from(timesDec.buffer),
      Buffer.from(valsNan.buffer),
    ]);
    const gltf = {
      asset: { version: '2.0' },
      extensionsUsed: ['KHR_animation_pointer'],
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ name: 'node_0', translation: [0, 0, 0] }],
      buffers: [{ byteLength: bin.byteLength }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: 8 },
        { buffer: 0, byteOffset: 8, byteLength: 24 },
        { buffer: 0, byteOffset: 32, byteLength: 8 },
        { buffer: 0, byteOffset: 40, byteLength: 24 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 2, type: 'SCALAR' },
        { bufferView: 1, componentType: 5126, count: 2, type: 'VEC3' },
        { bufferView: 2, componentType: 5126, count: 2, type: 'SCALAR' },
        { bufferView: 3, componentType: 5126, count: 2, type: 'VEC3' },
      ],
      animations: [
        {
          name: 'bad_ptr_anim',
          samplers: [
            { input: 0, output: 1, interpolation: 'LINEAR' },
            { input: 2, output: 1, interpolation: 'LINEAR' },
            { input: 0, output: 3, interpolation: 'BOGUS' },
          ],
          channels: [
            {
              sampler: 0,
              target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer: '/nodes/0/translation' } } },
            },
            {
              sampler: 1,
              target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer: '/nodes/0/translation' } } },
            },
            {
              sampler: 2,
              target: { path: 'pointer', extensions: { KHR_animation_pointer: { pointer: '/materials/0/emissiveFactor' } } },
            },
          ],
        },
      ],
    };

    const asset = parseGLTF(gltf, [new Uint8Array(bin.buffer, bin.byteOffset, bin.byteLength)]);
    assert.strictEqual(asset.animations.length, 1);
    const clip = asset.animations[0];
    assert.ok(Number.isFinite(clip.duration), `clip.duration must be finite, got ${clip.duration}`);
    assert.strictEqual(clip.duration, 0);
    assert.strictEqual(clip.tracks.length, 0);
    assert.strictEqual(clip.pointerTracks, undefined);
    assert.ok(asset.warnings.length >= 3);
    assert.ok(asset.warnings.some((w) => w.includes('bad_ptr_anim') && w.includes('/nodes/0/translation')));

    const mixer = createAnimationMixer(asset);
    mixer.play(clip);
    assert.doesNotThrow(() => mixer.update(0.25));
  });

  it('#27/#79 contract: every option key declared in types/geom.d.ts is accepted by its runtime geom function', () => {
    const dts = fs.readFileSync(path.resolve('types/geom.d.ts'), 'utf8');
    const parseIface = (name) => {
      const m = dts.match(new RegExp(`export interface ${name}(?:\\s+extends\\s+(\\w+))?\\s*\\{([\\s\\S]*?)\\n\\}`));
      assert.ok(m, `interface ${name} not found in types/geom.d.ts`);
      const keys = m[1] ? parseIface(m[1]) : [];
      for (const line of m[2].split('\n')) {
        const km = line.match(/^\s*(\w+)\??\s*:/);
        if (km && !keys.includes(km[1])) keys.push(km[1]);
      }
      return keys;
    };

    const box = bevelBox(1, 1, 1, 0.05, 1);
    const sq = [[0, 0], [1, 0], [1, 1], [0, 1]];
    const pathPts = [[0, 0, 0], [1, 0, 0], [2, 0, 1]];
    const spline = catmullRomSpline(pathPts);
    const hf = new Float32Array(9);
    const rings = [
      [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
      [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
    ];

    const targets = [
      ['ComputeNormalsOptions', (o) => geomMod.computeNormals(box, o)],
      ['SurfaceDerivativesOptions', (o) => geomMod.computeSurfaceDerivatives(box, o)],
      ['OceanClipmapGridOptions', (o) => geomMod.oceanClipmapGrid({ spokes: 8, rings: 4, innerRings: 2, ...o })],
      ['SplineOptions', (o) => geomMod.createSpline({ points: pathPts, ...o })],
      ['SplineFrameOptions', (o) => spline.getFrames(4, o)],
      ['TubeFromCurveOptions', (o) => geomMod.tubeFromCurve(spline, { tubularSegments: 4, radialSegments: 4, ...o })],
      ['ValidateMeshOptions', (o) => geomMod.validate(box, o)],
      ['PrimitiveOptions', (o) => geomMod.sphere(1, 8, 6, o)],
      ['BevelBoxOptions', (o) => geomMod.bevelBox(1, 1, 1, 0.05, 1, o)],
      ['PanelOptions', (o) => geomMod.panel(1, 1, o)],
      ['GridOptions', (o) => geomMod.grid(2, 2, (u, v) => [u, 0, v], o)],
      ['MeshBuilderBuildOptions', (o) => {
        const b = new geomMod.MeshBuilder();
        b.addTriangle([0, 0, 0], [1, 0, 0], [0, 1, 0]);
        return b.build(o);
      }],
      ['LatheOptions', (o) => geomMod.lathe([[0.1, 0], [0.5, 0.5], [0.1, 1]], 6, o)],
      ['Extrude2DOptions', (o) => geomMod.extrude2D(sq, 1, o)],
      ['LoftSplineOptions', (o) => geomMod.loftSpline(rings, o)],
      ['SamplePathFramesOptions', (o) => geomMod.samplePathFrames(pathPts, o)],
      ['SweepOptions', (o) => geomMod.sweep(sq, pathPts, o)],
      ['TubeSplineOptions', (o) => geomMod.tubeSpline(pathPts, 0.1, o)],
      ['OffsetPolygonOptions', (o) => geomMod.offsetPolygon(sq, 0.1, o)],
      ['ConvexHull3DOptions', (o) => geomMod.convexHull3D([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], o)],
      ['VoronoiFractureOptions', (o) => geomMod.voronoiFracture(box, 2, o)],
      ['InvoluteGearOptions', (o) => geomMod.involuteGear({ teeth: 8, toothSteps: 2, ...o })],
      ['SdfMeshOptions', (o) => geomMod.sdfMesh((x, y, z) => Math.hypot(x, y, z) - 0.5, { resolution: 6, ...o })],
      ['TerrainMeshOptions', (o) => geomMod.terrainMesh(hf, o)],
      ['Text3DOptions', (o) => geomMod.text3D('A', o)],
    ];

    for (const [iface, call] of targets) {
      const keys = parseIface(iface);
      for (const key of keys) {
        try {
          call({ [key]: undefined });
        } catch (err) {
          assert.ok(
            !/unknown option/i.test(String(err?.message ?? err)),
            `${iface}.${key} rejected as unknown option: ${err?.message}`,
          );
        }
      }
    }
  });
});
