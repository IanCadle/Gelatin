// Wave 14B Public API, FieldGraph Vertex-Control Integration, @gelatin/engine/world Subpath & Naga 31.0.1 Tests
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

import {
  defineMaterial,
  compileSdfCpu,
  compileVertexField,
  MAX_LOOP_ITERATIONS,
  grid,
} from '../src/index.mjs';
import * as fieldPublic from '../src/field/public.mjs';
import * as worldPublic from '../src/world/index.mjs';

const NAGA_BIN = path.join(os.homedir(), '.cargo', 'bin', process.platform === 'win32' ? 'naga.exe' : 'naga');
const HAS_NAGA = fs.existsSync(NAGA_BIN);

function validateWgslWithNaga(wgsl, label) {
  if (!HAS_NAGA) return { skipped: true };
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'g4-v14-api-naga-'));
  const filePath = path.join(tmpDir, `${label}.wgsl`);
  try {
    fs.writeFileSync(filePath, wgsl, 'utf8');
    execFileSync(NAGA_BIN, [filePath], { stdio: ['ignore', 'pipe', 'pipe'] });
    return { skipped: false, ok: true };
  } catch (err) {
    const stderr = err.stderr ? err.stderr.toString('utf8') : String(err);
    assert.fail(`Naga validation failed for ${label}:\n${stderr}\n--- WGSL ---\n${wgsl}`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

describe('Wave 14B — FieldGraph Vertex Control Wired into defineMaterial()', () => {
  it('exposes compileVertexField, buildDisplacedVertexWgsl, and MAX_LOOP_ITERATIONS on @gelatin/engine/field', () => {
    assert.equal(fieldPublic.MAX_LOOP_ITERATIONS, 256);
    assert.equal(MAX_LOOP_ITERATIONS, 256);
    assert.equal(typeof fieldPublic.defineMaterial, 'function');
    assert.equal(typeof fieldPublic.compileSdfCpu, 'function');
    assert.equal(typeof fieldPublic.compileVertexField, 'function');
    assert.equal(typeof fieldPublic.buildDisplacedVertexWgsl, 'function');
    assert.equal(typeof compileVertexField, 'function');
    assert.equal(typeof compileSdfCpu, 'function');
  });

  it('compiles defineMaterial() with Var, If/Else, TDR-bounded Loop, positionOffset, and auto-AD vertexNormal with zero warnings', () => {
    const warnings = [];
    const origWarn = console.warn;
    console.warn = (...args) => warnings.push(args.join(' '));
    try {
      const mat = defineMaterial(({ pos, normal, time, Var, If, Loop, sin, cos, color, uniform }) => {
        const amp = uniform('amp', 0.15);
        const h = Var(0);
        Loop(4, ({ i, Break, Continue }) => {
          If(i.eq(2), () => Continue());
          If(i.gt(3), () => Break());
          const freq = i.toFloat().add(1);
          h.addAssign(sin(pos.x.mul(freq).add(time)).mul(amp).mul(0.25));
        });
        const tint = Var(color('#3b7a57'));
        If(h.gt(0), () => {
          tint.assign(color('#6ca965'));
        }).Else(() => {
          tint.assign(color('#2d5a42'));
        });
        return {
          positionOffset: normal.mul(h).add(cos(pos.z).mul(0.02)),
          maxDisplacement: 0.25,
          displacementSpace: 'local',
          color: tint,
          roughness: 0.65,
          metallic: 0,
        };
      }, { id: 'waving-grass' });

      assert.deepEqual(warnings, [], 'defineMaterial with vertex/control-flow must emit zero warnings');
      assert.equal(mat.kind, 'MaterialDesc');
      assert.equal(mat.id, 'waving-grass');
      assert.equal(mat.uniforms.amp, 0.15);
      assert.equal(mat.fieldGraph.hasVertexStage, true);
      assert.equal(mat.fieldGraph.hasSurfaceStage, true);
      assert.equal(mat.fieldGraph.hasControlFlow, true);
      assert.equal(mat.fieldGraph.displacementSpace, 'local');
      assert.equal(mat.fieldGraph.maxDisplacement, 0.25);
      assert.equal(mat.fieldGraph.autoDerivedNormal, true);
      assert.equal(mat.fieldGraph.usesAnalyticalAd, true);
      assert.equal(typeof mat.fieldGraph.evalVertexCpu, 'function');
      assert.equal(typeof mat.fieldGraph.evalSurfaceCpu, 'function');

      // Verify CPU evaluation matches math
      const v0 = mat.fieldGraph.evalVertexCpu({ pos: [0.5, 0, 0.3], normal: [0, 1, 0], time: 0.4, uniforms: { amp: 0.15 } });
      assert.ok(Number.isFinite(v0.positionOffset[1]) && Math.abs(v0.positionOffset[1]) > 0);
      const nLen = Math.hypot(...v0.vertexNormal);
      assert.ok(Math.abs(nLen - 1) < 1e-5, `expected unit normal, got length ${nLen}`);

      // Verify g4_eval_material bridge WGSL + all 5 displaced passes pass Naga 31.0.1!
      assert.match(mat.fieldGraph.wgsl, /\bfn\s+g4_eval_material\b/);
      assert.match(mat.fieldGraph.wgsl, /\bfn\s+g4_default_uniforms\b/);
      validateWgslWithNaga(mat.fieldGraph.wgsl, 'define-material-bridge');
      for (const pass of ['pbr', 'depth', 'vsm', 'pick', 'visbuffer']) {
        const passWgsl = fieldPublic.buildDisplacedVertexWgsl(mat, { pass });
        validateWgslWithNaga(passWgsl, `define-material-pass-${pass}`);
      }
    } finally {
      console.warn = origWarn;
    }
  });

  it('enforces Loop TDR guard (<= 256) inside defineMaterial() and preserves pure functional backward compatibility', () => {
    assert.throws(() => {
      defineMaterial(({ normal, Var, Loop }) => {
        const acc = Var(0);
        Loop(MAX_LOOP_ITERATIONS + 1, () => { acc.addAssign(0.001); });
        return { positionOffset: normal.mul(acc), color: [0.5, 0.5, 0.5] };
      });
    }, /256/);

    // Pure functional material keeps 100% legacy AST + analytical height gradient path
    const stone = defineMaterial(({ pos, fbm, color, mix }) => {
      const n = fbm(pos.mul(2), 3);
      return { color: mix(color('#555'), color('#999'), n), roughness: 0.8, height: n.mul(0.05) };
    }, { id: 'legacy-stone' });
    assert.ok(stone.fieldGraph.ast !== null);
    assert.equal(stone.fieldGraph.hasAnalyticalHeightGrad, true);
    assert.equal(stone.fieldGraph.hasVertexStage, undefined);
  });
});

describe('Wave 14B — @gelatin/engine/world Subpath & package.json Exports', () => {
  it('registers ./world in package.json with matching types and ESM entry', () => {
    const pkg = JSON.parse(fs.readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
    assert.ok(pkg.exports['./world'], 'package.json exports must contain ./world');
    assert.equal(pkg.exports['./world'].import, './src/world/index.mjs');
    assert.equal(pkg.exports['./world'].types, './types/world.d.ts');
    assert.ok(fs.existsSync(new URL('../types/world.d.ts', import.meta.url)));
  });

  it('exports all Huge Worlds v1.4 coordinators and integrates them cleanly at 10,000 km', async () => {
    const requiredExports = [
      'createWorldStreamer', 'WorldStreamer', 'DEFAULT_WORLD_RINGS', 'chunkKey', 'parseChunkKey', 'computeChunkBounds64',
      'FloatingOrigin64', 'createFloatingOrigin', 'PhysicsSector64', 'createPhysicsSector', 'SpatialAudioOrigin64', 'createSpatialAudioOrigin',
      'VirtualShadowMapSystem', 'VsmPagePool', 'computeVsmClipmapLevels',
      'RuntimeVirtualTextureSystem', 'createRuntimeVirtualTextureSystem', 'buildRvtBakeWgsl',
      'PlanetaryAtmosphereSystem', 'createPlanetaryAtmosphereSystem', 'PLANET_ATMO_DEFAULTS', 'computeOrbitalPlanetFrame',
      'CascadedDdgiSystem', 'SwVisRasterizer', 'resolveSwPixelThreshold',
      'OutOfCoreDagStreamer', 'DualSlabAllocator', 'evaluateCrackFreeDagCutCpu',
    ];
    for (const name of requiredExports) {
      assert.ok(name in worldPublic, `@gelatin/engine/world must export ${name}`);
    }

    const origin = worldPublic.createFloatingOrigin({ sectorSize: 256, initialEye64: [10_000_000, 120, -4000] });
    const phys = worldPublic.createPhysicsSector({ initialFocus64: origin.eye64 });
    const audio = worldPublic.createSpatialAudioOrigin();
    audio.setListener(origin.eye64, [0, 0, -1], [0, 1, 0]);
    const relAudio = audio.emitterRelative([10_000_005, 120, -4000]);
    assert.ok(Math.abs(relAudio[0] - 5) < 1e-4);
    assert.ok(phys.worldToPhysics(origin.eye64).every((v) => Math.abs(v) <= 1024));

    const vsm = new worldPublic.VirtualShadowMapSystem(null, { levels: 6 });
    const rvt = worldPublic.createRuntimeVirtualTextureSystem(null, { mipCount: 10 });
    const atmo = worldPublic.createPlanetaryAtmosphereSystem(null);
    const ddgi = new worldPublic.CascadedDdgiSystem(null);
    const sw = new worldPublic.SwVisRasterizer(null, { width: 640, height: 360 });
    const dag = new worldPublic.OutOfCoreDagStreamer(null);

    const committed = [];
    const streamer = worldPublic.createWorldStreamer({
      chunkSize: 64,
      floatingOrigin: origin,
      vsm,
      rvt,
      rings: [{ lod: 0, radiusChunks: 1 }],
      generateChunk({ cx, cz, sizeMeters }) {
        const mesh = grid(4, 4, (u, v) => [u * sizeMeters, (u + cx + v + cz) * 0.1, v * sizeMeters]);
        return { mesh, byteLength: mesh.positions.byteLength };
      },
      onCommitChunk({ key }) {
        committed.push(key);
        return key;
      },
    });

    streamer.update(origin.eye64, [0, 0, -1]);
    await streamer.flushInFlight();
    streamer.update(origin.eye64, [0, 0, -1]);
    assert.ok(committed.length > 0, 'WorldStreamer should commit at least one chunk');

    vsm.update(origin.eye64, [0.4, 0.7, 0.5], origin.rteOrigin64);
    rvt.updateCamera(origin.eye64, origin.rteOrigin64);
    const frame = atmo.updatePlanetFrame({ eye64: [0, 500_000, 0], sunDir: [0.4, 0.7, 0.5] });
    assert.equal(frame.inVacuum, true);
    ddgi.updateOrigin64(origin.eye64, origin.rteOrigin64);

    streamer.dispose();
    vsm.dispose();
    rvt.dispose();
    atmo.dispose();
    ddgi.dispose();
    sw.dispose();
    dag.dispose();
  });
});
