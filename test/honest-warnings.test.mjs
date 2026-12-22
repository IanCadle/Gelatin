import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { install, canvas } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';

function captureWarnings() {
  const list = [];
  const orig = console.warn;
  console.warn = (...args) => { list.push(args.join(' ')); };
  return {
    list,
    restore() { console.warn = orig; },
  };
}

test('honest warnings: experimental features, ssrVndf no-op, cameraExposure 0.05 floor, llms.txt, and CHANGELOG.md (F24, F57, F13, F17, F39, F53, F54, F58)', async () => {
  install();
  const cap = captureWarnings();
  const renderers = [];
  try {
    // 1. cameraExposure >= 0.05 must NOT warn about the 0.05 floor
    {
      const rOk = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, cameraExposure: { ev100: 1 } });
      renderers.push(rOk);
      await rOk.init(canvas(160, 90));
      await rOk._extOp('cameraExposure', { ev100: 1 });
      const floorWarns = cap.list.filter((w) => /cameraExposure/i.test(w) && /0\.05/.test(w));
      assert.equal(floorWarns.length, 0, `exposure >= 0.05 must not warn, got: ${floorWarns.join(' | ')}`);
    }

    // 2. Each of the 6 options/APIs invoked multiple times must emit EXACTLY ONE honest warning each
    const r1 = new WebGpuCinemaRenderer({
      msaa: 1,
      ssao: false,
      ssgi: false,
      shadows: 'vsm',
      rvt: true,
      localShadowAtlas: true,
      ssrVndf: true,
      cameraExposure: { aperture: 8, shutterSpeed: 1 / 125, iso: 100 },
    });
    renderers.push(r1);
    await r1.init(canvas(160, 90));

    const scene = createScene({ preset: 'studio' });
    scene.add('box', geom.bevelBox(1, 1, 1, 0.02, 1), { color: '#aaa' });
    scene.addGiVolume({ id: 'room1', min: [-3, 0, -3], max: [3, 3, 3] });
    scene.addGiVolume({ id: 'room2', min: [3, 0, -3], max: [9, 3, 3] });
    await r1.setScene(scene);

    // Repeat triggers on same renderer and a second renderer — every warning must still fire EXACTLY ONCE
    await r1.setVsm(true);
    await r1.setVsm({ poolPages: 128 });
    await r1.setVsm(false);
    await r1.setRvt(true);
    await r1.setRvt({ blendWeight: 0.5 });
    await r1.setRvt(false);
    await r1.setGI({ volumes: scene.giVolumes });
    await r1._extOp('cameraExposure', { ev100: 15 });

    const r2 = new WebGpuCinemaRenderer({
      msaa: 1,
      ssao: false,
      ssgi: false,
      shadows: 'vsm',
      rvt: true,
      localShadowAtlas: { size: 2048 },
      ssrVndf: { samples: 4 },
      cameraExposure: { ev100: 12 },
    });
    renderers.push(r2);
    await r2.init(canvas(160, 90));
    await r2._extOp('cameraExposure', { ev100: 12 });
    await new Promise((done) => setTimeout(done, 40));

    const vsmWarns = cap.list.filter((w) => /vsm/i.test(w));
    assert.equal(vsmWarns.length, 1, `shadows:'vsm' / setVsm() must warn exactly once; got ${vsmWarns.length}: ${vsmWarns.join(' | ')}`);
    assert.match(vsmWarns[0], /experimental/i);
    assert.match(vsmWarns[0], /shadows:\s*true|standard sun shadows/i);

    const rvtWarns = cap.list.filter((w) => /\brvt\b/i.test(w));
    assert.equal(rvtWarns.length, 1, `rvt / setRvt() must warn exactly once; got ${rvtWarns.length}: ${rvtWarns.join(' | ')}`);
    assert.match(rvtWarns[0], /experimental/i);
    assert.match(rvtWarns[0], /shadow|lamp/i);
    assert.match(rvtWarns[0], /defineMaterial|standard PBR/i);

    const giVolWarns = cap.list.filter((w) => /addGiVolume/i.test(w));
    assert.equal(giVolWarns.length, 1, `addGiVolume / setGI({ volumes }) must warn exactly once; got ${giVolWarns.length}: ${giVolWarns.join(' | ')}`);
    assert.match(giVolWarns[0], /experimental/i);
    assert.match(giVolWarns[0], /ddgi/i);
    assert.doesNotMatch(giVolWarns[0], /v1\.2\+|in v1\.1/i, 'warning must not cite outdated v1.1/v1.2+ milestones');

    const atlasWarns = cap.list.filter((w) => /localShadowAtlas/i.test(w));
    assert.equal(atlasWarns.length, 1, `localShadowAtlas must warn exactly once; got ${atlasWarns.length}: ${atlasWarns.join(' | ')}`);
    assert.match(atlasWarns[0], /experimental/i);
    assert.match(atlasWarns[0], /12|shadows:\s*true/i);

    const vndfWarns = cap.list.filter((w) => /ssrVndf/i.test(w));
    assert.equal(vndfWarns.length, 1, `ssrVndf must warn exactly once; got ${vndfWarns.length}: ${vndfWarns.join(' | ')}`);
    assert.match(vndfWarns[0], /no effect/i);

    const camExpWarns = cap.list.filter((w) => /cameraExposure/i.test(w));
    assert.equal(camExpWarns.length, 1, `cameraExposure below 0.05 floor must warn exactly once; got ${camExpWarns.length}: ${camExpWarns.join(' | ')}`);
    assert.match(camExpWarns[0], /0\.05/);
  } finally {
    for (const r of renderers) r.dispose();
    cap.restore();
  }

  // 3. CHANGELOG.md:274 names the real defineMaterial() channel `specular` (F57)
  const changelog = fs.readFileSync(new URL('../CHANGELOG.md', import.meta.url), 'utf8');
  const matRow = changelog.split(/\r?\n/).find((l) => l.includes('`bakePreset`, `sheen`, `iridescence`, `specular`'));
  assert.ok(matRow, 'CHANGELOG.md migration row for plain MaterialDesc keys must exist');
  assert.doesNotMatch(matRow, /specularFactor|specularColor/, `CHANGELOG.md row must name "specular" for defineMaterial(), got: ${matRow}`);
  assert.match(matRow, /`specular`\).*instead of plain/i, `CHANGELOG.md row must point to defineMaterial() "specular" channel, got: ${matRow}`);

  // 4. llms.txt documents experimental status and working alternatives for shadows:'vsm', rvt, addGiVolume, localShadowAtlas
  const llms = fs.readFileSync(new URL('../llms.txt', import.meta.url), 'utf8');
  assert.match(llms, /shadows:\s*'vsm'[^.\n]*experimental/i, 'llms.txt must mark shadows: "vsm" experimental');
  assert.match(llms, /rvt[^.\n]*experimental/i, 'llms.txt must mark rvt experimental');
  assert.match(llms, /addGiVolume[^.\n]*experimental/i, 'llms.txt must mark addGiVolume experimental');
  assert.match(llms, /localShadowAtlas[^.\n]*experimental/i, 'llms.txt must mark localShadowAtlas experimental');
});
