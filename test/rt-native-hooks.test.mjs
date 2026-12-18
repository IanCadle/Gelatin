import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  RT_DDGI_TRACE_WGSL,
  RT_SSR_HYBRID_WGSL,
  RT_SHADOWS_WGSL,
  RT_PATHTRACE_WGSL,
} from '../src/gpu/rt-shaders.mjs';
import { CascadedDdgiSystem } from '../src/gpu/ddgi-cascade.mjs';
import { TaauUpscaler } from '../src/gpu/taau.mjs';

describe('Wave 2 Hardware Ray Queries — Zero-Chunk Web Hygiene & Native Hooks', () => {
  it('enforces 0-chunk web hygiene: rt-shaders.mjs is never imported anywhere in src/', () => {
    const srcRoot = path.resolve('src');
    const offenders = [];
    const walk = (dir) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) walk(full);
        else if (entry.name.endsWith('.mjs') && entry.name !== 'rt-shaders.mjs') {
          const text = fs.readFileSync(full, 'utf8');
          if (text.includes('rt-shaders')) offenders.push(path.relative(srcRoot, full));
        }
      }
    };
    walk(srcRoot);
    assert.deepEqual(offenders, [], `src/ files must never import rt-shaders.mjs: ${offenders.join(', ')}`);
  });

  it('uses portable enable wgpu_ray_query; subset only (never Vulkan-only vertex_return)', () => {
    for (const [name, src] of [
      ['RT_DDGI_TRACE_WGSL', RT_DDGI_TRACE_WGSL],
      ['RT_SSR_HYBRID_WGSL', RT_SSR_HYBRID_WGSL],
      ['RT_SHADOWS_WGSL', RT_SHADOWS_WGSL],
      ['RT_PATHTRACE_WGSL', RT_PATHTRACE_WGSL],
    ]) {
      assert.ok(src.includes('enable wgpu_ray_query;'), `${name} missing enable wgpu_ray_query;`);
      assert.ok(!src.includes('wgpu_ray_query_vertex_return'), `${name} must not use Vulkan-only vertex_return`);
      assert.ok(src.includes('acceleration_structure'), `${name} missing acceleration_structure binding`);
      assert.ok(src.includes('rayQueryInitialize'), `${name} missing rayQueryInitialize`);
    }
  });

  it('DdgiCascadeSystem auto-detects gelatinNative.rayQuery without web overhead', () => {
    const prev = globalThis.gelatinNative;
    try {
      delete globalThis.gelatinNative;
      const webSys = new CascadedDdgiSystem(null);
      assert.equal(webSys.hwRayQuery, false);
      assert.equal(webSys.hwRayBudget, null);
      assert.equal(webSys.getHwTracePipeline(), null);

      globalThis.gelatinNative = {
        rayQuery: { supported: true, backend: 'Vulkan', wgsl: { ddgi: RT_DDGI_TRACE_WGSL } },
      };
      const nativeSys = new CascadedDdgiSystem(null);
      assert.equal(nativeSys.hwRayQuery, true);
      assert.equal(nativeSys.hwRayBudget.totalRaysPerFrame, 49152);
    } finally {
      if (prev === undefined) delete globalThis.gelatinNative;
      else globalThis.gelatinNative = prev;
    }
  });

  it('TaauUpscaler dispatches to gelatinNative.upscaler fast-path when active and preserves full return contract', () => {
    const prev = globalThis.gelatinNative;
    try {
      let called = null;
      globalThis.gelatinNative = {
        upscaler: {
          available: ['metalfx', 'taau-wgsl'],
          active: 'metalfx',
          syncMode: 'inline',
          execute(enc, desc) {
            called = { enc, desc };
            return true;
          },
        },
      };
      // Minimal stub device + TaauUpscaler instance exercising execute() without GPU
      const fakeUp = Object.create(TaauUpscaler.prototype);
      fakeUp.disposed = false;
      fakeUp.device = { queue: { writeBuffer() {} } };
      fakeUp.uniBuf = {};
      fakeUp.uniScratch = new ArrayBuffer(512);
      fakeUp.renderWidth = 640;
      fakeUp.renderHeight = 360;
      fakeUp.displayWidth = 1280;
      fakeUp.displayHeight = 720;
      fakeUp.scale = 0.5;
      fakeUp.mode = 'taau';
      fakeUp.sharpness = 0.25;
      fakeUp.reactiveScale = 1.0;
      fakeUp.disocclusionThreshold = 0.12;
      fakeUp.blendMin = 0.04;
      fakeUp.blendMax = 0.92;
      fakeUp.historyIndex = 0;
      fakeUp.hasHistory = false;
      fakeUp.hasPrevDepth = false;
      fakeUp.frameIndex = 0;
      fakeUp.histTex = [{ label: 'h0' }, { label: 'h1' }];
      fakeUp.histView = [{ label: 'hv0' }, { label: 'hv1' }];
      fakeUp.fallbackDepthView = { label: 'fd' };
      fakeUp.fallbackMotionView = { label: 'fm' };
      fakeUp.fallbackReactiveView = { label: 'fr' };
      fakeUp.getJitter = () => ({ pxX: 0.25, pxY: -0.25 });

      const enc = { beginComputePass() { throw new Error('WGSL pass should be bypassed when MetalFX handles frame'); } };
      const res = fakeUp.execute(enc, {
        colorView: { label: 'hdr' },
        depthView: { label: 'depth' },
        motionView: { label: 'mv' },
        reactiveView: { label: 'rx' },
      });

      assert.ok(called, 'expected gelatinNative.upscaler.execute to be invoked');
      assert.equal(called.desc.renderWidth, 640);
      assert.equal(called.desc.displayWidth, 1280);
      assert.equal(called.desc.reactiveView.label, 'rx');
      assert.equal(res.upscaler, 'metalfx');
      assert.equal(res.outputTex.label, 'h1');
      assert.equal(res.outputView.label, 'hv1');
      assert.equal(res.displayWidth, 1280);
      assert.equal(fakeUp.frameIndex, 1);
      assert.equal(fakeUp.hasHistory, true);
    } finally {
      if (prev === undefined) delete globalThis.gelatinNative;
      else globalThis.gelatinNative = prev;
    }
  });
});
