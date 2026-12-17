import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { MeshBuilder, cylinder, grid, plane, text3D, validate } from '../src/geom/index.mjs';
import { checkReachability } from '../src/constraints/index.mjs';
import { exportGLB } from '../src/gltf/export.mjs';
import { loadGLB, loadGLTF, parseGLB } from '../src/gltf/import.mjs';
import { extractGLB } from '../src/gltf/read.mjs';

function buildGLB(jsonObj, binChunk = null) {
  const jsonBytes = Buffer.from(JSON.stringify(jsonObj), 'utf8');
  const jsonPad = (4 - (jsonBytes.length % 4)) % 4;
  const jsonLen = jsonBytes.length + jsonPad;
  const binBytes = binChunk ? Buffer.from(binChunk.buffer, binChunk.byteOffset, binChunk.byteLength) : null;
  const binPad = binBytes ? (4 - (binBytes.length % 4)) % 4 : 0;
  const binLen = binBytes ? binBytes.length + binPad : 0;
  const totalLen = 12 + 8 + jsonLen + (binBytes ? 8 + binLen : 0);
  const out = Buffer.alloc(totalLen);
  out.writeUInt32LE(0x46546c67, 0);
  out.writeUInt32LE(2, 4);
  out.writeUInt32LE(totalLen, 8);
  out.writeUInt32LE(jsonLen, 12);
  out.writeUInt32LE(0x4e4f534a, 16);
  jsonBytes.copy(out, 20);
  for (let i = 0; i < jsonPad; i++) out[20 + jsonBytes.length + i] = 0x20;
  if (binBytes) {
    const off = 20 + jsonLen;
    out.writeUInt32LE(binLen, off);
    out.writeUInt32LE(0x004e4942, off + 4);
    binBytes.copy(out, off + 8);
  }
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

describe('Launch P3 Wave 2 — Lane 3 (geom / constraints / glTF Lows)', () => {
  it('#101: grid() works with omitted fn (default flat +Y plane) and rejects non-function fn', () => {
    const m = grid(8, 8);
    assert.strictEqual(m.vertexCount, 81);
    assert.strictEqual(m.indexCount, 8 * 8 * 6);
    assert.ok(m.normals[1] > 0.999, `expected +Y normal, got [${m.normals[0]}, ${m.normals[1]}, ${m.normals[2]}]`);
    assert.strictEqual(validate(m).valid, true);

    const mDef = grid();
    assert.strictEqual(mDef.vertexCount, 17 * 17);
    assert.throws(() => grid(4, 4, 'not-a-fn'), TypeError);
  });

  it('#145: MeshBuilder.addMesh computes valid normals and UVs for parts lacking them and clears stale buffers', () => {
    const b = new MeshBuilder();
    const p = plane(1, 1);
    b.addMesh(p);
    // Append a bare triangle in XY plane (CCW facing +Z) with NO normals and NO uvs
    const tri = {
      positions: new Float32Array([0, 0, 1, 1, 0, 1, 0, 1, 1]),
      indices: new Uint32Array([0, 1, 2]),
    };
    b.addMesh(tri);
    const merged = b.build();

    // First part keeps plane's +Y normal
    assert.ok(merged.normals[1] > 0.999);
    // Second part gets computed unit +Z normal (NOT [0, 0, 0]!)
    const triVStart = p.vertexCount;
    for (let v = 0; v < 3; v++) {
      const o = (triVStart + v) * 3;
      const nx = merged.normals[o], ny = merged.normals[o + 1], nz = merged.normals[o + 2];
      const len = Math.hypot(nx, ny, nz);
      assert.ok(Math.abs(len - 1) < 1e-4, `vertex ${v} normal should be unit length, got ${len}`);
      assert.ok(nz > 0.99, `vertex ${v} normal should face +Z, got [${nx}, ${ny}, ${nz}]`);
    }
    // Second part UVs are finite and not all collapsed to (0, 0)
    const u0 = merged.uvs[triVStart * 2], v0 = merged.uvs[triVStart * 2 + 1];
    const u1 = merged.uvs[(triVStart + 1) * 2], v1 = merged.uvs[(triVStart + 1) * 2 + 1];
    const u2 = merged.uvs[(triVStart + 2) * 2], v2 = merged.uvs[(triVStart + 2) * 2 + 1];
    assert.ok(
      Math.hypot(u1 - u0, v1 - v0) > 1e-4 || Math.hypot(u2 - u0, v2 - v0) > 1e-4,
      'bare triangle UVs should not collapse to (0, 0)',
    );

    // clear() must wipe prior normals/UVs so reuse never leaks stale values
    b.clear();
    b.addMesh(tri);
    const second = b.build();
    assert.strictEqual(second.vertexCount, 3);
    assert.ok(second.normals[2] > 0.99);
  });

  it('#146: checkReachability throws RangeError outside bounds and returns exact start/goal path endpoints', () => {
    assert.throws(
      () => checkReachability([-5, 0], [3, 0], { bounds: { min: [-1, 0, -1], max: [5, 0, 1] } }),
      RangeError,
    );
    assert.throws(
      () => checkReachability([0, 0], [8, 0], { bounds: { min: [-1, 0, -1], max: [5, 0, 1] } }),
      RangeError,
    );

    const res = checkReachability([0.23, 0.11], [7.3, 5.4]);
    assert.strictEqual(res.reachable, true);
    const first = res.path[0];
    const last = res.path[res.path.length - 1];
    assert.ok(Math.hypot(first[0] - 0.23, first[2] - 0.11) < 1e-6, `start mismatch: ${JSON.stringify(first)}`);
    assert.ok(Math.hypot(last[0] - 7.3, last[2] - 5.4) < 1e-6, `goal mismatch: ${JSON.stringify(last)}`);
  });

  it('#147: text3d builds glyph definitions lazily (not at module import time) and still extrudes valid text', async () => {
    const src = fs.readFileSync(path.resolve('src/geom/text3d.mjs'), 'utf8');
    assert.ok(!/^\s*const\s+GLYPHS\s*=\s*buildGlyphDefs\(/m.test(src), 'GLYPHS must not be eagerly constructed at import time');
    assert.ok(/let\s+GLYPHS\s*=\s*null/.test(src), 'GLYPHS should be lazily initialized');

    const m = text3D('HI', { size: 1, depth: 0.2, bevel: 0.02 });
    assert.ok(m.vertexCount > 0 && m.indexCount > 0);
    assert.strictEqual(validate(m).valid, true);
  });

  it('#148: cylinder warns via warnOnce when bevel is clamped or dropped on cones', () => {
    const warns = [];
    const origWarn = console.warn;
    console.warn = (...args) => warns.push(args.join(' '));
    try {
      cylinder(0.5, 0.5, 1, 16, 0.05); // valid bevel: no warning
      const afterValid = warns.length;
      cylinder(0.5, 0.5, 1, 16, 0.4); // clamped bevel
      const afterClamp = warns.length;
      cylinder(0, 0.5, 1, 16, 0.05); // cone: dropped bevel
      const afterDrop = warns.length;

      assert.strictEqual(afterValid, 0, `unexpected warning on valid bevel: ${JSON.stringify(warns)}`);
      assert.ok(afterClamp > afterValid, 'expected warning when cylinder bevel is clamped');
      assert.ok(afterDrop > afterClamp, 'expected warning when cone bevel is dropped');
      assert.ok(warns.some((w) => /clamped/i.test(w)));
      assert.ok(warns.some((w) => /dropped/i.test(w)));
    } finally {
      console.warn = origWarn;
    }
  });

  it('#158: loadGLTF and loadGLB forward allowFileUris and maxExternalBytes options to external resource fetching', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-gltf-fileuri-'));
    try {
      const posF32 = new Float32Array([0, 0, 0, 2, 0, 0, 0, 2, 0]);
      const posBytes = new Uint8Array(posF32.buffer);
      const binPath = path.join(tmpDir, 'tri.bin');
      fs.writeFileSync(binPath, posBytes);
      const fileUri = pathToFileURL(binPath).href;

      const gltf = {
        asset: { version: '2.0' },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0 }],
        buffers: [{ uri: fileUri, byteLength: posBytes.byteLength }],
        bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: posBytes.byteLength }],
        accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [2, 2, 0] }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
      };

      // Blocked by default
      await assert.rejects(() => loadGLTF(gltf, []), /Blocked file: URI/);

      // Succeeds with allowFileUris: true (and no unknown-option warning)
      const warns = [];
      const origWarn = console.warn;
      console.warn = (...args) => warns.push(args.join(' '));
      try {
        const asset = await loadGLTF(gltf, [], { allowFileUris: true, maxExternalBytes: 1024 });
        assert.strictEqual(asset.meshes[0].primitives[0].mesh.vertexCount, 3);
        assert.ok(Math.abs(asset.meshes[0].primitives[0].mesh.positions[3] - 2) < 1e-6);

        // Also reachable via loadGLB(bytes, { allowFileUris: true })
        const glbBytes = buildGLB(gltf);
        const glbAsset = await loadGLB(glbBytes, { allowFileUris: true, maxExternalBytes: 1024 });
        assert.strictEqual(glbAsset.meshes[0].primitives[0].mesh.vertexCount, 3);
        assert.ok(!warns.some((w) => /allowFileUris|maxExternalBytes/.test(w)), `unexpected option warning: ${JSON.stringify(warns)}`);
      } finally {
        console.warn = origWarn;
      }

      // maxExternalBytes is enforced
      await assert.rejects(
        () => loadGLTF(gltf, [], { allowFileUris: true, maxExternalBytes: 4 }),
        /maxExternalBytes/,
      );
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('#159: exportGLB writes extensionsRequired for WebP/KTX2/AVIF textures without fallback source and preserves on round-trip', () => {
    // Synthetic WebP header bytes (RIFF....WEBP)
    const webpBytes = new Uint8Array([
      0x52, 0x49, 0x46, 0x46, 0x10, 0x00, 0x00, 0x00,
      0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
      0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]);
    const posF32 = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const bin = Buffer.concat([Buffer.from(posF32.buffer), Buffer.from(webpBytes)]);
    const glbIn = buildGLB(
      {
        asset: { version: '2.0' },
        extensionsUsed: ['EXT_texture_webp'],
        extensionsRequired: ['EXT_texture_webp'],
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0 }],
        buffers: [{ byteLength: bin.byteLength }],
        bufferViews: [
          { buffer: 0, byteOffset: 0, byteLength: posF32.byteLength },
          { buffer: 0, byteOffset: posF32.byteLength, byteLength: webpBytes.byteLength },
        ],
        accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] }],
        images: [{ bufferView: 1, mimeType: 'image/webp' }],
        textures: [{ extensions: { EXT_texture_webp: { source: 0 } } }],
        materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
      },
      new Uint8Array(bin.buffer, bin.byteOffset, bin.byteLength),
    );

    const parsed = parseGLB(glbIn);
    assert.deepStrictEqual(parsed.extensionsRequired, ['EXT_texture_webp']);
    const glbOut = exportGLB(parsed);
    const { json: outJson } = extractGLB(glbOut);
    assert.ok(outJson.extensionsUsed?.includes('EXT_texture_webp'));
    assert.ok(outJson.extensionsRequired?.includes('EXT_texture_webp'), `missing EXT_texture_webp in extensionsRequired: ${JSON.stringify(outJson.extensionsRequired)}`);

    // Core PNG texture should NOT add extensionsRequired
    const pngGlb = exportGLB({
      objects: [{ id: 'p', mesh: plane(1, 1), materialIndex: 0 }],
      materials: [{
        name: 'pngMat',
        baseColorTexture: { rgba: new Uint8Array([255, 0, 0, 255]), width: 1, height: 1 },
      }],
    });
    const { json: pngJson } = extractGLB(pngGlb);
    assert.strictEqual(pngJson.extensionsRequired, undefined);
  });
});
