import test from 'node:test';
import assert from 'node:assert/strict';

import {
  isHDR,
  parseHDR,
  encodeHDR,
  createProceduralStudioHDRI,
  float32ToFloat16Array,
  createDefaultHdriFallback,
  createHdriEnvironment,
  HDRI_BLIT_WGSL,
  HDRI_GGX_PREFILTER_WGSL,
  HDRI_IRRADIANCE_WGSL,
} from '../src/gpu/hdri.mjs';

function float16ToFloat32(h) {
  const sign = (h & 0x8000) ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) return sign * mant * Math.pow(2, -24);
  if (exp === 31) return mant ? NaN : sign * Infinity;
  return sign * (1 + mant / 1024) * Math.pow(2, exp - 15);
}

test('hdri: isHDR detects #?RADIANCE and #?RGBE and rejects non-HDR', () => {
  const rad = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\0\0\0\0');
  const rgbe = new TextEncoder().encode('#?RGBE\n\n-Y 1 +X 1\n\0\0\0\0');
  assert.equal(isHDR(rad), true);
  assert.equal(isHDR(rad.buffer), true);
  assert.equal(isHDR(rgbe), true);
  assert.equal(isHDR(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])), false);
  assert.equal(isHDR(new Uint8Array([0x23, 0x3f, 0x46, 0x41, 0x4b, 0x45])), false);
  assert.equal(isHDR(new Uint8Array(3)), false);
  assert.equal(isHDR(null), false);
});

test('hdri: encodeHDR -> isHDR -> parseHDR round-trip across dark, mid, and bright HDR', () => {
  const width = 4, height = 2;
  const pixels = [
    [0.0, 0.0, 0.0],
    [0.002, 0.004, 0.008],
    [0.18, 0.25, 0.32],
    [1.0, 0.5, 0.25],
    [12.5, 8.25, 4.125],
    [24.0, 18.5, 6.0],
    [250.0, 120.0, 50.0],
    [90000.0, 100.0, 10.0], // firefly > 65000 should clamp on decode
  ];
  const src = new Float32Array(width * height * 4);
  for (let i = 0; i < pixels.length; i++) {
    src[i * 4] = pixels[i][0];
    src[i * 4 + 1] = pixels[i][1];
    src[i * 4 + 2] = pixels[i][2];
    src[i * 4 + 3] = 1.0;
  }

  const encoded = encodeHDR(width, height, src);
  assert.equal(isHDR(encoded), true);

  const decoded = parseHDR(encoded);
  assert.equal(decoded.width, width);
  assert.equal(decoded.height, height);
  assert.equal(decoded.exposure, 1);
  assert.equal(decoded.gamma, 1);
  assert.equal(decoded.data.length, width * height * 4);

  // Pixel 0: exact black
  assert.equal(decoded.data[0], 0);
  assert.equal(decoded.data[1], 0);
  assert.equal(decoded.data[2], 0);
  assert.equal(decoded.data[3], 1);

  // Pixels 1..6: RGBE 8-bit shared-exponent precision (< 1% on dominant channel)
  for (let i = 1; i <= 6; i++) {
    const peak = Math.max(...pixels[i]);
    for (let c = 0; c < 3; c++) {
      const got = decoded.data[i * 4 + c];
      const expVal = pixels[i][c];
      const tol = Math.max(peak * 0.01, 1e-4);
      assert.ok(Math.abs(got - expVal) <= tol, `px ${i} ch ${c}: got ${got}, expected ${expVal} ± ${tol}`);
    }
    assert.equal(decoded.data[i * 4 + 3], 1);
  }

  // Pixel 7: firefly clamped to 65000 so rgba16float never overflows to Inf
  assert.equal(decoded.data[7 * 4], 65000);
  assert.ok(Number.isFinite(decoded.data[7 * 4 + 1]));
});

test('hdri: parseHDR decodes new-style adaptive RLE scanlines (runs > 128 and literals <= 128)', () => {
  const width = 10, height = 2;
  const header = '#?RGBE\r\n# synthetic RLE test\r\nFORMAT=32-bit_rle_rgbe\r\nEXPOSURE=1.5\r\nGAMMA=2.2\r\n\r\n-Y 2 +X 10\r\n';
  const hdrBytes = new TextEncoder().encode(header);

  // Scanline 0: 6 identical bright pixels [200, 100, 50, 132] + 4 literal pixels
  const litR = [128, 255, 0, 160];
  const litG = [64, 128, 0, 80];
  const litB = [32, 64, 0, 40];
  const litE = [129, 130, 0, 131];

  const scan0 = [
    0x02, 0x02, 0x00, width,
    128 + 6, 200, 4, ...litR, // R: run of 6 + 4 literals
    128 + 6, 100, 4, ...litG, // G
    128 + 6, 50, 4, ...litB,  // B
    128 + 6, 132, 4, ...litE, // E
  ];

  // Scanline 1: 10 identical dim pixels [140, 150, 160, 126]
  const scan1 = [
    0x02, 0x02, 0x00, width,
    128 + 10, 140,
    128 + 10, 150,
    128 + 10, 160,
    128 + 10, 126,
  ];

  const buf = new Uint8Array(hdrBytes.length + scan0.length + scan1.length);
  buf.set(hdrBytes, 0);
  buf.set(scan0, hdrBytes.length);
  buf.set(scan1, hdrBytes.length + scan0.length);

  const parsed = parseHDR(buf);
  assert.equal(parsed.width, width);
  assert.equal(parsed.height, height);
  assert.equal(parsed.exposure, 1.5);
  assert.equal(parsed.gamma, 2.2);

  // Check run pixels 0..5 on row 0: (c + 0.5) * 2^(132 - 136) = (c + 0.5) / 16
  for (let x = 0; x < 6; x++) {
    const o = x * 4;
    assert.ok(Math.abs(parsed.data[o] - 200.5 / 16) < 1e-5);
    assert.ok(Math.abs(parsed.data[o + 1] - 100.5 / 16) < 1e-5);
    assert.ok(Math.abs(parsed.data[o + 2] - 50.5 / 16) < 1e-5);
    assert.equal(parsed.data[o + 3], 1);
  }

  // Check literal pixels 6..9 on row 0
  for (let k = 0; k < 4; k++) {
    const o = (6 + k) * 4;
    const e = litE[k];
    if (e === 0) {
      assert.equal(parsed.data[o], 0);
      assert.equal(parsed.data[o + 1], 0);
      assert.equal(parsed.data[o + 2], 0);
    } else {
      const s = Math.pow(2, e - 136);
      assert.ok(Math.abs(parsed.data[o] - (litR[k] + 0.5) * s) < 1e-5);
      assert.ok(Math.abs(parsed.data[o + 1] - (litG[k] + 0.5) * s) < 1e-5);
      assert.ok(Math.abs(parsed.data[o + 2] - (litB[k] + 0.5) * s) < 1e-5);
    }
  }

  // Check row 1: 10 identical pixels (c + 0.5) * 2^(126 - 136) = (c + 0.5) / 1024
  for (let x = 0; x < width; x++) {
    const o = (width + x) * 4;
    assert.ok(Math.abs(parsed.data[o] - 140.5 / 1024) < 1e-6);
    assert.ok(Math.abs(parsed.data[o + 1] - 150.5 / 1024) < 1e-6);
    assert.ok(Math.abs(parsed.data[o + 2] - 160.5 / 1024) < 1e-6);
  }
});

test('hdri: parseHDR supports old-style RLE and +Y / -X resolution flips', () => {
  // 2x2 with +Y 2 -X 2 (flipped both vertically and horizontally) + old-style repeat
  const hdr = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n+Y 2 -X 2\n');
  // Row 0 in file -> bottom row (dy=1), col 0 -> right (dx=1), col 1 -> left (dx=0)
  // Row 1 in file -> top row (dy=0), col 0 repeated once via old-style RLE (1, 1, 1, 1)
  const payload = new Uint8Array([
    128, 0, 0, 129,  // file(0,0) -> dst(x=1, y=1): red ~1.0
    0, 128, 0, 129,  // file(1,0) -> dst(x=0, y=1): green ~1.0
    0, 0, 128, 129,  // file(0,1) -> dst(x=1, y=0): blue ~1.0
    1, 1, 1, 1,      // old-style repeat x1 -> dst(x=0, y=0): blue ~1.0
  ]);
  const full = new Uint8Array(hdr.length + payload.length);
  full.set(hdr, 0);
  full.set(payload, hdr.length);

  const out = parseHDR(full);
  assert.equal(out.width, 2);
  assert.equal(out.height, 2);
  // dst(0,0) and dst(1,0) should be blue-dominant
  assert.ok(out.data[2] > 0.9 && out.data[0] < 0.02);
  assert.ok(out.data[4 + 2] > 0.9 && out.data[4] < 0.02);
  // dst(0,1) green-dominant, dst(1,1) red-dominant
  assert.ok(out.data[8 + 1] > 0.9 && out.data[8] < 0.02);
  assert.ok(out.data[12] > 0.9 && out.data[12 + 1] < 0.02);
});

test('hdri: createProceduralStudioHDRI generates finite high-DR warm/cool studio map', () => {
  const env = createProceduralStudioHDRI();
  assert.equal(env.width, 256);
  assert.equal(env.height, 128);
  assert.ok(env.data instanceof Float32Array);
  assert.equal(env.data.length, 256 * 128 * 4);

  let maxLum = 0;
  let warmMaxDiff = -Infinity;
  let coolMaxDiff = -Infinity;
  let floorLumSum = 0;

  for (let y = 0; y < env.height; y++) {
    for (let x = 0; x < env.width; x++) {
      const o = (y * env.width + x) * 4;
      const r = env.data[o], g = env.data[o + 1], b = env.data[o + 2], a = env.data[o + 3];
      assert.ok(Number.isFinite(r) && r >= 0);
      assert.ok(Number.isFinite(g) && g >= 0);
      assert.ok(Number.isFinite(b) && b >= 0);
      assert.equal(a, 1);
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      if (lum > maxLum) maxLum = lum;
      if (r - b > warmMaxDiff) warmMaxDiff = r - b;
      if (b - r > coolMaxDiff) coolMaxDiff = b - r;
      if (y === env.height - 1) floorLumSum += lum;
    }
  }

  assert.ok(maxLum > 12.0 && maxLum < 40.0, `Expected HDR studio peak in [12, 40], got ${maxLum}`);
  assert.ok(warmMaxDiff > 2.0, `Expected distinct warm key panel, got max(R-B)=${warmMaxDiff}`);
  assert.ok(coolMaxDiff > 2.0, `Expected distinct cool cyan fill panel, got max(B-R)=${coolMaxDiff}`);
  assert.ok(floorLumSum / env.width < 0.1, 'Expected dark studio floor gradient at nadir');

  // Verify studio HDRI round-trips through encodeHDR -> parseHDR
  const rt = parseHDR(encodeHDR(env.width, env.height, env.data));
  assert.equal(rt.width, env.width);
  assert.equal(rt.height, env.height);
});

test('hdri: float32ToFloat16Array accuracy, subnormals, and NaN/Inf overflow clamping', () => {
  const input = new Float32Array([
    0,
    -0,
    1.0,
    -2.5,
    0.001,
    100.0,
    Math.pow(2, -14),  // smallest normal: 0x0400
    Math.pow(2, -15),  // subnormal: 0x0200
    Math.pow(2, -24),  // smallest subnormal: 0x0001
    1e-20,             // underflow to 0
    65504,             // max finite f16: 0x7bff
    65520,             // would round to Inf in IEEE -> must clamp to 65504
    1e9,               // huge positive -> clamp to 65504
    -1e9,              // huge negative -> clamp to -65504
    Infinity,          // +Inf -> 65504
    -Infinity,         // -Inf -> -65504
    NaN,               // NaN -> 0
  ]);

  const h = float32ToFloat16Array(input);
  assert.ok(h instanceof Uint16Array);
  assert.equal(h.length, input.length);

  // No float16 element may EVER have exponent 31 (Inf or NaN)
  for (let i = 0; i < h.length; i++) {
    assert.notEqual(h[i] & 0x7c00, 0x7c00, `index ${i} produced Inf/NaN half-float 0x${h[i].toString(16)}`);
  }

  assert.equal(h[0], 0x0000);
  assert.equal(h[1], 0x8000);
  assert.ok(float16ToFloat32(h[1]) === 0);
  assert.equal(h[2], 0x3c00);
  assert.equal(h[3], 0xc100);
  assert.ok(Math.abs(float16ToFloat32(h[4]) - 0.001) < 1e-6);
  assert.equal(float16ToFloat32(h[5]), 100.0);
  assert.equal(h[6], 0x0400);
  assert.equal(h[7], 0x0200);
  assert.equal(h[8], 0x0001);
  assert.equal(h[9], 0x0000);
  assert.equal(h[10], 0x7bff);
  assert.equal(h[11], 0x7bff);
  assert.equal(float16ToFloat32(h[12]), 65504);
  assert.equal(float16ToFloat32(h[13]), -65504);
  assert.equal(float16ToFloat32(h[14]), 65504);
  assert.equal(float16ToFloat32(h[15]), -65504);
  assert.equal(h[16], 0x0000);
});

test('hdri: WGSL shader exports have valid entry points and zero reserved keywords', () => {
  const reserved = new Set([
    'meta', 'active', 'filter', 'sample', 'target', 'ref', 'in', 'out', 'mod', 'layout', 'set',
    'abstract', 'alignas', 'alignof', 'as', 'asm', 'async', 'attribute', 'auto', 'await',
    'cast', 'catch', 'class', 'coherent', 'common', 'compile', 'concept', 'crate', 'debugger',
    'delete', 'do', 'enum', 'explicit', 'export', 'extends', 'extern', 'external', 'final',
    'finally', 'friend', 'from', 'get', 'goto', 'groupshared', 'highp', 'impl', 'implements',
    'import', 'inline', 'instanceof', 'interface', 'lowp', 'macro', 'match', 'mediump',
    'module', 'move', 'mut', 'mutable', 'namespace', 'new', 'nil', 'null', 'nullptr', 'of',
    'operator', 'package', 'partition', 'pass', 'patch', 'precise', 'precision', 'priv',
    'protected', 'pub', 'public', 'readonly', 'register', 'require', 'resource', 'restrict',
    'self', 'shared', 'sizeof', 'smooth', 'static', 'std', 'subroutine', 'super', 'template',
    'this', 'throw', 'trait', 'try', 'type', 'typedef', 'typeof', 'union', 'unless', 'unsafe',
    'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl', 'where', 'with', 'writeonly', 'yield',
  ]);

  const shaders = [
    ['HDRI_BLIT_WGSL', HDRI_BLIT_WGSL, 'cs_hdri_blit'],
    ['HDRI_GGX_PREFILTER_WGSL', HDRI_GGX_PREFILTER_WGSL, 'cs_hdri_prefilter'],
    ['HDRI_IRRADIANCE_WGSL', HDRI_IRRADIANCE_WGSL, 'cs_hdri_irradiance'],
  ];

  for (const [name, code, entry] of shaders) {
    assert.equal(typeof code, 'string', `${name} must be a string`);
    assert.ok(code.includes(`fn ${entry}(`), `${name} missing entry point ${entry}`);
    assert.ok(code.includes('@compute @workgroup_size(8,8,1)'), `${name} missing @compute workgroup_size`);
    assert.ok(code.includes('texture_storage_2d<rgba16float,write>'), `${name} must write rgba16float storage texture`);
    assert.ok(code.includes('textureSampleLevel('), `${name} must use textureSampleLevel in compute`);

    const tokens = code.match(/\b[A-Za-z_][A-Za-z0-9_]*\b/g) || [];
    for (const tok of tokens) {
      assert.ok(!reserved.has(tok), `${name} contains WGSL reserved keyword "${tok}"`);
    }
  }
});

test('hdri: createDefaultHdriFallback & createHdriEnvironment GPU pipeline + WeakMap cache', async () => {
  const stats = {
    shaderModules: 0,
    pipelines: 0,
    textures: [],
    buffers: [],
    samplers: [],
    submits: 0,
    passes: 0,
    dispatches: [],
    bgUniformOffsets: [],
    destroyed: 0,
    workDoneCallbacks: [],
  };

  const mockDevice = {
    createShaderModule({ code }) { stats.shaderModules++; return { code }; },
    createBindGroupLayout(desc) { return { desc }; },
    createPipelineLayout(desc) { return { desc }; },
    async createComputePipelineAsync(desc) { stats.pipelines++; return { desc }; },
    createSampler(desc) { stats.samplers.push(desc); return { desc }; },
    createBuffer(desc) {
      const b = { desc, destroy() { stats.destroyed++; } };
      stats.buffers.push(b);
      return b;
    },
    createTexture(desc) {
      const t = {
        desc,
        createView(v) { return { texture: t, view: v }; },
        destroy() { stats.destroyed++; },
      };
      stats.textures.push(t);
      return t;
    },
    createBindGroup(desc) {
      for (const e of desc.entries) {
        if (e.resource && typeof e.resource.offset === 'number') stats.bgUniformOffsets.push(e.resource.offset);
      }
      return { desc };
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          stats.passes++;
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) { stats.dispatches.push([x, y, z]); },
            end() {},
          };
        },
        finish() { return { cmd: true }; },
      };
    },
    queue: {
      writeTexture() {},
      writeBuffer() {},
      submit() { stats.submits++; },
      onSubmittedWorkDone() {
        return { then(fn) { stats.workDoneCallbacks.push(fn); } };
      },
    },
  };

  // Fallback check
  const fb = createDefaultHdriFallback(mockDevice);
  assert.equal(fb.width, 1);
  assert.equal(fb.height, 1);
  assert.equal(fb.mipCount, 1);
  assert.equal(fb.isActive, false);
  assert.equal(stats.samplers[0].addressModeU, 'repeat');
  assert.equal(stats.samplers[0].addressModeV, 'clamp-to-edge');
  fb.destroy();
  assert.equal(stats.destroyed, 2);

  // Full PMREM + Irradiance bake from encoded .hdr bytes
  const studio = createProceduralStudioHDRI(256, 128);
  const hdrBytes = encodeHDR(studio.width, studio.height, studio.data);
  const env1 = await createHdriEnvironment(mockDevice, hdrBytes);
  assert.equal(env1.width, 256);
  assert.equal(env1.height, 128);
  assert.equal(env1.mipCount, 6);
  assert.equal(env1.isActive, true);
  assert.ok(env1.bakeTimeMs >= 0);
  assert.equal(stats.pipelines, 4); // blit + ggx + irradiance + srcMip
  assert.equal(stats.submits, 1);
  assert.equal(stats.passes, 11); // 8 srcTex mip passes (256x128 -> 1x1) + blit + ggx + irradiance
  assert.equal(stats.dispatches.length, 15); // 8 srcTex mips + 1 blit + 5 GGX mips + 1 irradiance
  assert.ok(stats.bgUniformOffsets.every((o) => o % 256 === 0));

  // Second bake on same device must reuse cached pipelines (still 4 pipelines total!)
  const env2 = await createHdriEnvironment(mockDevice, {
    width: 1024,
    height: 512,
    data: new Uint16Array(1024 * 512 * 4),
  });
  assert.equal(env2.width, 512);
  assert.equal(env2.height, 256);
  assert.equal(env2.mipCount, 6);
  assert.equal(stats.pipelines, 4, 'Compute pipelines must be WeakMap-cached per GPUDevice');

  // Verify temporary resources clean up onSubmittedWorkDone and destroy() works
  const beforeCleanup = stats.destroyed;
  for (const cb of stats.workDoneCallbacks) cb();
  assert.equal(stats.destroyed, beforeCleanup + 4); // 2 x (srcTex + uniBuf)
  env1.destroy();
  env2.destroy();
  assert.equal(stats.destroyed, beforeCleanup + 8);

  // URL fetch path + custom size option
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => ({
    ok: true,
    status: 200,
    async arrayBuffer() { return hdrBytes.buffer.slice(hdrBytes.byteOffset, hdrBytes.byteOffset + hdrBytes.byteLength); },
  });
  try {
    const env3 = await createHdriEnvironment(mockDevice, 'https://example.test/studio.hdr', { size: 128, mipCount: 5 });
    assert.equal(env3.width, 128);
    assert.equal(env3.height, 64);
    assert.equal(env3.mipCount, 5);
    assert.equal(stats.pipelines, 4);
    env3.destroy();
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('hdri: parseHDR handles cumulative EXPOSURE, X-major orientation, and rejects malformed inputs', () => {
  // Cumulative EXPOSURE=2.0 and EXPOSURE=0.25 => 0.5, X-major +X 2 -Y 1
  const hdr = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=2.0\nEXPOSURE=0.25\n\n+X 2 -Y 1\n');
  const px = new Uint8Array([128, 0, 0, 129, 0, 128, 0, 129]);
  const full = new Uint8Array(hdr.length + px.length);
  full.set(hdr, 0);
  full.set(px, hdr.length);
  const res = parseHDR(full);
  assert.equal(res.width, 2);
  assert.equal(res.height, 1);
  assert.equal(res.exposure, 0.5);
  assert.ok(res.data[0] > 0.9 && res.data[4 + 1] > 0.9);

  // Malformed inputs must throw cleanly
  assert.throws(() => parseHDR(new Uint8Array([1, 2, 3, 4, 5, 6])), /magic/i);
  assert.throws(() => parseHDR(new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n\0\0\0\0')), /format/i);
  assert.throws(() => parseHDR(new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n')), /header/i);
  assert.throws(() => parseHDR(new TextEncoder().encode('#?RADIANCE\n\n-Y 1 +X 8\n\x02\x02\x00\x09')), /RLE/i);
});
