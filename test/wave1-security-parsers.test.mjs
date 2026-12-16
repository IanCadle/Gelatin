// Wave 1 Lane 1C — Adversarial runtime security & parser bounds tests
// Covers: parseHDR (54.02), glTF fetchExternalResourceBytes (54.04), CLOD v2 hash/CRC cache (33.06/54.01),
// g4pack bounded decompression, chrome.mjs serve() DNS rebinding defense (55.01), and NOTICE packaging (53.07).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { parseHDR, encodeHDR } from '../src/gpu/hdri.mjs';
import { fetchExternalResourceBytes } from '../src/gltf/read.mjs';
import {
  CLOD_CACHE_SCHEMA_VERSION,
  CLOD_CACHE_STORAGE_NAME,
  computeMeshContentHash,
  serializeClodCacheBlob,
  deserializeClodCacheBlob,
  openMeshletCache,
  buildMeshletHierarchyAsync,
} from '../src/meshlet/clod.mjs';
import { buildMeshletDagJs } from '../src/wasm/meshlet-js.mjs';
import {
  G4PACK_COMPRESSION,
  compressSectionBytes,
  decompressSectionBytes,
} from '../src/bake/format.mjs';
import { serve, ROOT } from '../scripts/chrome.mjs';

const ENC = new TextEncoder();

// ============================================================================
// 1. Radiance HDR parser bounds & pre-allocation DoS guards (54.02)
// ============================================================================

test('parseHDR rejects 32768x32768 and 9000x9000 header bombs before allocating Float32Array', () => {
  const bomb32k = ENC.encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 32768 +X 32768\nAAAA');
  const t0 = performance.now();
  assert.throws(() => parseHDR(bomb32k), /HDR: size/i);
  assert.ok(performance.now() - t0 < 250, '32768x32768 rejection must fail instantaneously without allocating');

  const bomb9k = ENC.encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 9000 +X 9000\nAAAA');
  assert.throws(() => parseHDR(bomb9k), /HDR: size/i);

  // Custom opts.maxDim / opts.maxPixels enforcement
  const validSmall = encodeHDR(8, 8, new Float32Array(8 * 8 * 4).fill(1));
  assert.throws(() => parseHDR(validSmall, { maxDim: 4 }), /HDR: size/i);
  assert.throws(() => parseHDR(validSmall, { maxPixels: 32 }), /HDR: size/i);
});

test('parseHDR rejects 4096x4096 header with tiny payload before allocating 256 MiB output buffer', () => {
  const header = ENC.encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4096 +X 4096\n');
  const payload = new Uint8Array(64);
  const combined = new Uint8Array(header.length + payload.length);
  combined.set(header, 0);
  combined.set(payload, header.length);

  const t0 = performance.now();
  assert.throws(() => parseHDR(combined), /HDR: EOF/i);
  assert.ok(performance.now() - t0 < 250, '4096x4096 tiny-payload EOF rejection must occur pre-allocation');
});

test('parseHDR round-trips valid encodeHDR radiance data cleanly', () => {
  const w = 4, h = 2;
  const src = new Float32Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    src[i * 4 + 0] = 0.5 + i * 0.25;
    src[i * 4 + 1] = 1.0 + i * 0.5;
    src[i * 4 + 2] = 2.0 + i;
    src[i * 4 + 3] = 1.0;
  }
  const encoded = encodeHDR(w, h, src);
  const parsed = parseHDR(encoded);
  assert.equal(parsed.width, w);
  assert.equal(parsed.height, h);
  assert.equal(parsed.data.length, w * h * 4);
  for (let i = 0; i < w * h; i++) {
    for (let c = 0; c < 3; c++) {
      const expected = src[i * 4 + c];
      const got = parsed.data[i * 4 + c];
      assert.ok(Math.abs(got - expected) / Math.max(expected, 1) < 0.03, `pixel ${i} ch ${c}: ${got} vs ${expected}`);
    }
    assert.equal(parsed.data[i * 4 + 3], 1);
  }
});

// ============================================================================
// 2. glTF external resource confinement & bounded streaming fetch (54.04)
// ============================================================================

test('fetchExternalResourceBytes enforces baseDir confinement, blocks symlinks/junctions, file: URIs, and unknown schemes', async () => {
  const tmpRoot = await fsp.mkdtemp(path.join(os.tmpdir(), 'gelatin-gltf-sec-'));
  const outsideDir = path.join(tmpRoot, 'outside');
  const assetsDir = path.join(tmpRoot, 'assets');
  const subDir = path.join(assetsDir, 'sub');
  await fsp.mkdir(outsideDir, { recursive: true });
  await fsp.mkdir(subDir, { recursive: true });

  const secretPath = path.join(outsideDir, 'secret.bin');
  const okPath = path.join(assetsDir, 'model.bin');
  const subOkPath = path.join(subDir, 'tex.bin');
  await fsp.writeFile(secretPath, new Uint8Array([9, 8, 7, 6]));
  await fsp.writeFile(okPath, new Uint8Array([1, 2, 3, 4]));
  await fsp.writeFile(subOkPath, new Uint8Array([5, 6, 7, 8]));

  // Directory junction on Windows (requires no elevation) or symlink on POSIX
  const escapeDirLink = path.join(assetsDir, 'escape-dir');
  let createdEscapeLink = false;
  try {
    await fsp.symlink(outsideDir, escapeDirLink, process.platform === 'win32' ? 'junction' : 'dir');
    createdEscapeLink = true;
  } catch {
    createdEscapeLink = false;
  }

  try {
    // Legitimate relative paths inside baseDir succeed
    const okRes = await fetchExternalResourceBytes('model.bin', assetsDir);
    assert.deepEqual([...okRes.bytes], [1, 2, 3, 4]);

    const subRes = await fetchExternalResourceBytes('sub/tex.bin', assetsDir);
    assert.deepEqual([...subRes.bytes], [5, 6, 7, 8]);

    // Local size cap enforcement
    await assert.rejects(
      () => fetchExternalResourceBytes('model.bin', assetsDir, { maxExternalBytes: 2 }),
      RangeError,
    );

    // Traversal attempts blocked
    for (const badUri of [
      '../outside/secret.bin',
      'sub/../../outside/secret.bin',
      '%2e%2e/outside/secret.bin',
      secretPath,
      '/etc/passwd',
      'C:/Windows/win.ini',
      'model.bin\0.png',
    ]) {
      await assert.rejects(
        () => fetchExternalResourceBytes(badUri, assetsDir),
        /Blocked|Invalid/i,
        `expected rejection for URI: ${badUri}`,
      );
    }

    // Real canonical realpath escape via symlink/junction must be blocked!
    assert.ok(createdEscapeLink, 'expected directory symlink/junction to be created for escape test');
    await assert.rejects(
      () => fetchExternalResourceBytes('escape-dir/secret.bin', assetsDir),
      /symlink escape/i,
    );

    // file: URI blocked by default, allowed ONLY with allowFileUris: true
    const okFileUri = pathToFileURL(okPath).href;
    await assert.rejects(
      () => fetchExternalResourceBytes(okFileUri, assetsDir),
      /Blocked file: URI/i,
    );
    const allowedFileRes = await fetchExternalResourceBytes(okFileUri, assetsDir, { allowFileUris: true });
    assert.deepEqual([...allowedFileRes.bytes], [1, 2, 3, 4]);

    // Disallowed schemes blocked
    for (const badScheme of ['javascript:alert(1)', 'ftp://example.com/model.bin']) {
      await assert.rejects(
        () => fetchExternalResourceBytes(badScheme, assetsDir),
        /Blocked unsupported URI scheme/i,
      );
    }
  } finally {
    await fsp.rm(tmpRoot, { recursive: true, force: true });
  }
});

test('fetchExternalResourceBytes enforces maxExternalBytes on data: URIs, Content-Length, and chunked HTTP streams', async () => {
  // Exact 1-byte base64 boundary passes at maxExternalBytes: 1 and rejects at 0
  const oneByte = await fetchExternalResourceBytes('data:application/octet-stream;base64,AA==', null, { maxExternalBytes: 1 });
  assert.equal(oneByte.bytes.byteLength, 1);
  await assert.rejects(
    () => fetchExternalResourceBytes('data:application/octet-stream;base64,AAAA', null, { maxExternalBytes: 2 }),
    RangeError,
  );
  // Large data URI rejected pre-decode
  const hugeDataUri = `data:application/octet-stream;base64,${'A'.repeat(2000)}`;
  await assert.rejects(
    () => fetchExternalResourceBytes(hugeDataUri, null, { maxExternalBytes: 64 }),
    RangeError,
  );

  // Mock globalThis.fetch for Content-Length rejection + chunked ReadableStream mid-stream abort
  const origFetch = globalThis.fetch;
  try {
    let readerCancelled = false;
    globalThis.fetch = async (url) => {
      if (String(url).includes('oversized-header')) {
        return {
          ok: true,
          status: 200,
          headers: new Headers({ 'content-length': '100000', 'content-type': 'application/octet-stream' }),
          body: null,
          async arrayBuffer() { throw new Error('arrayBuffer must not be called when Content-Length exceeds limit'); },
        };
      }
      if (String(url).includes('chunked-bomb')) {
        let emitted = 0;
        const stream = new ReadableStream({
          pull(controller) {
            emitted++;
            controller.enqueue(new Uint8Array(64).fill(emitted));
            if (emitted >= 10) controller.close();
          },
          cancel() {
            readerCancelled = true;
          },
        });
        return {
          ok: true,
          status: 200,
          headers: new Headers({ 'content-type': 'application/octet-stream' }),
          body: stream,
        };
      }
      return {
        ok: true,
        status: 200,
        headers: new Headers({ 'content-type': 'application/octet-stream' }),
        body: new ReadableStream({
          start(controller) {
            controller.enqueue(new Uint8Array([10, 20, 30]));
            controller.close();
          },
        }),
      };
    };

    await assert.rejects(
      () => fetchExternalResourceBytes('https://example.test/oversized-header.bin', null, { maxExternalBytes: 128 }),
      RangeError,
    );

    await assert.rejects(
      () => fetchExternalResourceBytes('https://example.test/chunked-bomb.bin', null, { maxExternalBytes: 150 }),
      RangeError,
    );
    assert.equal(readerCancelled, true, 'oversized chunked stream reader must be cancelled immediately');

    const okHttp = await fetchExternalResourceBytes('https://example.test/small.bin', null, { maxExternalBytes: 128 });
    assert.deepEqual([...okHttp.bytes], [10, 20, 30]);
  } finally {
    globalThis.fetch = origFetch;
  }
});

// ============================================================================
// 3. CLOD full-span content hash, v2 cache storage, and CRC-32 blob integrity (33.06 / 54.01)
// ============================================================================

function makeGridMesh(cols, rows) {
  const vCount = (cols + 1) * (rows + 1);
  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const i = r * (cols + 1) + c;
      positions[i * 3 + 0] = c / cols;
      positions[i * 3 + 1] = Math.sin(c * 0.3) * Math.cos(r * 0.3) * 0.1;
      positions[i * 3 + 2] = r / rows;
      normals[i * 3 + 1] = 1;
      uvs[i * 2 + 0] = c / cols;
      uvs[i * 2 + 1] = r / rows;
    }
  }
  const indices = new Uint32Array(cols * rows * 6);
  let k = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const a = r * (cols + 1) + c;
      const b = a + 1;
      const d = a + (cols + 1);
      const e = d + 1;
      indices[k++] = a; indices[k++] = d; indices[k++] = b;
      indices[k++] = b; indices[k++] = d; indices[k++] = e;
    }
  }
  return { positions, normals, uvs, indices };
}

test('computeMeshContentHash hashes full span beyond 4096 words plus targetReduction and backend', () => {
  // 80x80 grid => 6561 vertices => 19683 floats (far beyond the old 4096-word stride window)
  const mesh = makeGridMesh(80, 80);
  const baseHash = computeMeshContentHash(mesh, { targetReduction: 0.5, backend: 'js' });
  assert.match(baseHash, /^[0-9a-f]{32}$/);

  // Mutate a single float past word index 15000 (vertex 5003) — previously invisible to strided sampling!
  const mutated = { ...mesh, positions: new Float32Array(mesh.positions) };
  mutated.positions[5003 * 3 + 1] += 0.00125;
  const mutHash = computeMeshContentHash(mutated, { targetReduction: 0.5, backend: 'js' });
  assert.notEqual(mutHash, baseHash, 'full-span content hash must detect single-float change past word 4096');

  // Option & backend sensitivity
  const redHash = computeMeshContentHash(mesh, { targetReduction: 0.4, backend: 'js' });
  assert.notEqual(redHash, baseHash, 'targetReduction change must invalidate CLOD cache key');

  const wasmHash = computeMeshContentHash(mesh, { targetReduction: 0.5, backend: 'wasm' });
  assert.notEqual(wasmHash, baseHash, 'backend key (wasm vs js) must be part of CLOD cache key');
});

test('CLOD cache v2 storage name and CRC-32 + bounds-checked blob serialization', async () => {
  assert.equal(CLOD_CACHE_SCHEMA_VERSION, 2);
  assert.equal(CLOD_CACHE_STORAGE_NAME, 'gelatin-clod-v2');

  // Verify openMeshletCache requests 'gelatin-clod-v2' on OPFS
  let requestedDir = null;
  const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  try {
    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        storage: {
          async getDirectory() {
            return {
              async getDirectoryHandle(name) {
                requestedDir = name;
                return {
                  async getFileHandle() { throw new Error('miss'); },
                  async removeEntry() {},
                };
              },
            };
          },
        },
      },
    });
    const cache = await openMeshletCache();
    assert.equal(cache.kind, 'opfs');
    assert.equal(requestedDir, 'gelatin-clod-v2');
  } finally {
    if (origNavDesc) Object.defineProperty(globalThis, 'navigator', origNavDesc);
    else delete globalThis.navigator;
  }

  // Build real CLOD DAG and verify serialize -> deserialize round-trip
  const mesh = makeGridMesh(10, 10);
  const dag = buildMeshletDagJs(mesh.positions, mesh.normals, mesh.uvs, mesh.indices, { maxVerts: 64, maxTris: 64 });
  const blob = serializeClodCacheBlob(dag);
  const restored = deserializeClodCacheBlob(blob);
  assert.ok(restored, 'valid v2 CLOD cache blob must deserialize');
  assert.equal(restored.clusterCount, dag.clusterCount);
  assert.equal(restored.bvhNodeCount, dag.bvhNodeCount);
  assert.equal(restored.vertexCount, dag.vertexCount);
  assert.deepEqual([...restored.descriptors], [...dag.descriptors]);
  assert.deepEqual([...restored.bvhNodes], [...dag.bvhNodes]);
  assert.deepEqual([...restored.quantVerts], [...dag.quantVerts]);

  // Single-bit corruption anywhere in payload or metadata must fail CRC and return null (never throw)
  const flippedPayload = new Uint8Array(blob);
  flippedPayload[flippedPayload.length - 1] ^= 0x01;
  assert.equal(deserializeClodCacheBlob(flippedPayload), null);

  const flippedMeta = new Uint8Array(blob);
  flippedMeta[20] ^= 0x04;
  assert.equal(deserializeClodCacheBlob(flippedMeta), null);

  // Truncated blob returns null
  assert.equal(deserializeClodCacheBlob(blob.subarray(0, blob.length - 8)), null);
  assert.equal(deserializeClodCacheBlob(new Uint8Array(8)), null);

  // Wrong version (v1) returns null
  const v1Blob = new Uint8Array(blob);
  new DataView(v1Blob.buffer).setUint32(4, 1, true);
  assert.equal(deserializeClodCacheBlob(v1Blob), null);

  // End-to-end: corrupted cache entry triggers clean rebuild without throwing
  const store = new Map();
  const customCache = {
    kind: 'mock',
    async get(k) { return store.get(k) ?? null; },
    async set(k, v) { store.set(k, v); },
    async delete(k) { store.delete(k); },
  };
  const key = computeMeshContentHash(mesh, { forceJs: true, backend: 'js' });
  store.set(key, flippedPayload);
  const rebuilt = await buildMeshletHierarchyAsync(mesh, { forceJs: true, cacheAdapter: customCache });
  assert.equal(rebuilt.fromCache, false, 'corrupted cache blob must miss and trigger rebuild');
  assert.ok(rebuilt.stats.totalMeshlets > 0);
  const cachedHit = await buildMeshletHierarchyAsync(mesh, { forceJs: true, cacheAdapter: customCache });
  assert.equal(cachedHit.fromCache, true, 'subsequent build must hit freshly written v2 cache');
});

// ============================================================================
// 4. g4pack bounded decompression parity (Node zlib + Web DecompressionStream)
// ============================================================================

test('decompressSectionBytes blocks zip-bomb outputs exceeding declared rawBytes on zlib and WebStream paths', async () => {
  const raw = new Uint8Array(16384); // highly compressible zero buffer
  const { bytes: gzBytes, codec } = await compressSectionBytes(raw, G4PACK_COMPRESSION.GZIP);
  assert.equal(codec, G4PACK_COMPRESSION.GZIP);
  assert.ok(gzBytes.byteLength < 256);

  // Valid round-trip
  const okNode = await decompressSectionBytes(gzBytes, G4PACK_COMPRESSION.GZIP, raw.byteLength, 65536, { preferWebStreams: false });
  assert.equal(okNode.byteLength, raw.byteLength);

  // Decompression bomb: attacker claims expectedRawBytes = 128 while stream expands to 16384
  await assert.rejects(
    () => decompressSectionBytes(gzBytes, G4PACK_COMPRESSION.GZIP, 128, 65536, { preferWebStreams: false }),
    (err) => err instanceof RangeError || err?.code === 'ERR_BUFFER_TOO_LARGE',
  );
  await assert.rejects(
    () => decompressSectionBytes(gzBytes, G4PACK_COMPRESSION.GZIP, 128, 65536, { preferWebStreams: true }),
    RangeError,
  );
  // Oversized or invalid expectedRawBytes
  await assert.rejects(
    () => decompressSectionBytes(gzBytes, G4PACK_COMPRESSION.GZIP, 100_000, 65536),
    RangeError,
  );
  await assert.rejects(
    () => decompressSectionBytes(gzBytes, G4PACK_COMPRESSION.GZIP, -1, 65536),
    RangeError,
  );
});

// ============================================================================
// 5. scripts/chrome.mjs serve() DNS rebinding & path traversal defense (55.01)
// ============================================================================

function rawHttpGet(port, reqPath, hostHeader) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        path: reqPath,
        method: 'GET',
        headers: hostHeader === null ? {} : { Host: hostHeader },
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => resolve({ status: res.statusCode, body: Buffer.concat(chunks).toString('utf8') }));
      },
    );
    req.on('error', reject);
    req.end();
  });
}

test('serve() blocks DNS rebinding Host headers with 403 and allows loopback origins', async () => {
  const srv = await serve({ port: 0, pages: { '/ping': 'pong' } });
  const port = Number(new URL(srv.url).port);
  try {
    for (const badHost of ['evil.com', '127.0.0.1.evil.com', 'localhost.attacker.test:8080', '192.168.1.5:3000']) {
      const res = await rawHttpGet(port, '/ping', badHost);
      assert.equal(res.status, 403, `Host "${badHost}" must be rejected with 403, got ${res.status}`);
    }

    for (const goodHost of [`127.0.0.1:${port}`, `localhost:${port}`, `[::1]:${port}`]) {
      const res = await rawHttpGet(port, '/ping', goodHost);
      assert.equal(res.status, 200, `Host "${goodHost}" must succeed, got ${res.status}`);
      assert.equal(res.body, 'pong');
    }

    // Path traversal blocked even with valid loopback Host
    const trav = await rawHttpGet(port, '/..%2f..%2fpackage.json', `127.0.0.1:${port}`);
    assert.equal(trav.status, 403, `path traversal must return 403, got ${trav.status}`);
  } finally {
    srv.close();
  }
});

// ============================================================================
// 6. Third-party NOTICE & package.json packaging (53.07)
// ============================================================================

test('NOTICE file exists with third-party attributions and is listed in package.json files', () => {
  const noticePath = path.join(ROOT, 'NOTICE');
  assert.ok(fs.existsSync(noticePath), 'NOTICE file must exist at repository root');
  const notice = fs.readFileSync(noticePath, 'utf8');
  for (const term of ['meshoptimizer', 'Basis Universal', 'XeGTAO', 'LTC', 'Khronos PBR Neutral']) {
    assert.ok(notice.includes(term), `NOTICE must attribute ${term}`);
  }

  const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
  assert.ok(Array.isArray(pkg.files) && pkg.files.includes('NOTICE'), 'package.json files must include "NOTICE"');
});
