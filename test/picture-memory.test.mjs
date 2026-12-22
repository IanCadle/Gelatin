import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';

install();

const MB512 = 512 * 1024 * 1024;
const image = (w = 128, h = w, fill = 128) => ({ width: w, height: h, rgba: new Uint8Array(w * h * 4).fill(fill) });
const texBytes = (t) => {
  if (!t || !t.width || !t.height) return 0;
  const fmt = t.format || 'rgba8unorm';
  const bpp = fmt === 'rg8unorm' ? 2 : /^bc1-/.test(fmt) ? 0.5 : /^(bc[357]|etc2-|astc-)/.test(fmt) ? 1 : 4;
  const layers = t.depthOrArrayLayers ?? t.layers ?? t.d?.size?.[2] ?? 1;
  const mips = t.mipLevelCount ?? t.d?.mipLevelCount ?? 1;
  return t.width * t.height * bpp * layers * (mips > 1 ? 4 / 3 : 1);
};
const pageBytes = (a) => (!a || !(a.layerCount > 0) ? 0 : texBytes(a.albedoArray) + texBytes(a.normalArray) + texBytes(a.ormArray));
const totalTextureBytes = (r) => pageBytes(r.pbrBaker) + pageBytes(r._textures?.arrays) + pageBytes(r._textures?.smallArrays);

function captureWarn() {
  const list = [];
  const orig = console.warn;
  console.warn = (...args) => { list.push(args.join(' ')); };
  return { list, restore() { console.warn = orig; } };
}

test('F31 default: 20 small + 1 2K picture keeps 2K sharpness and warns once with MiB used and compactTextures hint (at <= 32 layers)', async () => {
  log.errors.length = 0;
  const cap = captureWarn();
  const scene = createScene('outdoor');
  const mesh = geom.sphere(0.3, 8, 5);
  for (let i = 0; i < 20; i++) scene.add(`small${i}`, mesh, { baseColorTexture: image(128, 128, 40 + i) });
  scene.add('hero', mesh, { baseColorTexture: image(2048, 8, 220) });

  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: false });
  const rSame = new WebGpuCinemaRenderer({ msaa: 1, shadows: false });
  try {
    await r.init(canvas(160, 90));
    await r.setScene(scene);
    await r.whenTexturesReady();
    await r.whenReady();

    assert.equal(r._textures.arrays.size, 2048, 'default keeps 2K sharpness for existing scenes');
    assert.ok(r._textures.arrays.layerCount <= 32, `expected <= 32 layers, got ${r._textures.arrays.layerCount}`);
    assert.equal(r._textures.smallArrays, null);

    // Trigger another rebuild on the same renderer: must STILL warn only once.
    assert.equal(r.updateMaterial('small0', { normalTexture: image(128, 128, 90) }), true);
    await r.whenTexturesReady();
    await r.whenReady();

    const warns = cap.list.filter((w) => /compactTextures/.test(w));
    assert.equal(warns.length, 1, `expected exactly 1 compactTextures warning, got ${warns.length}: ${warns.join(' | ')}`);
    assert.match(warns[0], /\d+\s*MiB/i, `warning must state memory used in MiB: ${warns[0]}`);
    assert.match(warns[0], /compactTextures/, `warning must point to compactTextures: ${warns[0]}`);

    // All-small scene must NOT emit the enlargement warning.
    const smallOnly = createScene('outdoor');
    for (let i = 0; i < 6; i++) smallOnly.add(`s${i}`, mesh, { baseColorTexture: image(128, 128, 20 + i) });
    await rSame.init(canvas(160, 90));
    await rSame.setScene(smallOnly);
    await rSame.whenTexturesReady();
    await rSame.whenReady();
    assert.equal(cap.list.filter((w) => /compactTextures/.test(w)).length, 1, 'all-small scene must not warn');
    assert.deepEqual(log.errors, []);
  } finally {
    r.dispose();
    rSame.dispose();
    cap.restore();
  }
});

test('F31 default onWarning callback receives structured texture-atlas-enlarged warning once', async () => {
  log.errors.length = 0;
  const warnings = [];
  const scene = createScene('outdoor');
  const mesh = geom.sphere(0.3, 8, 5);
  for (let i = 0; i < 5; i++) scene.add(`s${i}`, mesh, { baseColorTexture: image(128, 128, 10 + i) });
  scene.add('big', mesh, { baseColorTexture: image(2048, 8, 200) });

  const r = new WebGpuCinemaRenderer({ msaa: 1, shadows: false, onWarning: (w) => warnings.push(w) });
  try {
    await r.init(canvas(160, 90));
    await r.setScene(scene);
    await r.whenTexturesReady();
    await r.whenReady();
    const hits = warnings.filter((w) => w.code === 'texture-atlas-enlarged');
    assert.equal(hits.length, 1, `expected 1 structured warning, got ${hits.length}`);
    assert.match(hits[0].message, /\d+\s*MiB/i);
    assert.match(hits[0].message, /compactTextures/);
    assert.deepEqual(log.errors, []);
  } finally {
    r.dispose();
  }
});

test('5.9 compactTextures splits small pictures off 2K with 6 materials (no 12-material threshold) and 20 materials', async () => {
  log.errors.length = 0;
  const cap = captureWarn();
  const mesh = geom.sphere(0.3, 8, 5);

  for (const [smallCount, largeCount] of [[5, 1], [2, 4], [19, 1], [20, 1]]) {
    const scene = createScene('outdoor');
    for (let i = 0; i < smallCount; i++) scene.add(`s${i}`, mesh, { baseColorTexture: image(128, 128, 30 + i) });
    for (let i = 0; i < largeCount; i++) scene.add(`hero${i}`, mesh, { baseColorTexture: image(2048, 8, 240 - i) });

    const r = new WebGpuCinemaRenderer({ msaa: 1, compactTextures: true, shadows: false });
    try {
      await r.init(canvas(160, 90));
      await r.setScene(scene);
      await r.whenTexturesReady();
      await r.whenReady();

      const t = r._textures;
      assert.ok(t.smallArrays, `smallCount=${smallCount}, largeCount=${largeCount}: expected smallArrays page`);
      assert.ok(t.smallArrays.size <= 1024, `smallCount=${smallCount}: small pictures must not be stored at 2K (got ${t.smallArrays.size})`);
      assert.equal(t.smallArrays.layerCount, smallCount);
      assert.equal(t.arrays.size, 2048);
      assert.equal(t.arrays.layerCount, largeCount);
      assert.equal(t.views().main, t.smallArrays);
      assert.equal(t.views().ext, t.arrays);
      assert.equal(r._world.records.find('s0').material.images.flags & 16, 0, 'small material samples main page');
      assert.equal(r._world.records.find('hero0').material.images.flags & 16, 16, '2K material samples ext page');
      assert.ok(totalTextureBytes(r) <= MB512, `smallCount=${smallCount}: exceeded 512 MiB (${Math.round(totalTextureBytes(r) / 1048576)} MiB)`);
    } finally {
      r.dispose();
    }
  }
  assert.equal(cap.list.filter((w) => /compactTextures/.test(w)).length, 0, 'compactTextures: true must not emit enlargement warning');
  assert.deepEqual(log.errors, []);
  cap.restore();
});

test('5.9 compactTextures with built-in texture places small pictures in the built-in page (no 3rd texture slot)', async () => {
  log.errors.length = 0;
  const mesh = geom.sphere(0.3, 8, 5);
  const cam = { eye: [0, 1.5, 4], target: [0, 0, 0] };

  for (const smallCount of [5, 20]) {
    const scene = createScene('outdoor');
    scene.add('plasterWall', mesh, { texture: 'plaster' });
    for (let i = 0; i < smallCount; i++) {
      scene.add(`small${i}`, mesh, { baseColorTexture: image(128, 128, 50 + i), normalTexture: i < 2 ? image(128, 128, 120 + i) : undefined });
    }
    scene.add('hero2k', mesh, { baseColorTexture: image(2048, 8, 230), normalTexture: image(2048, 8, 128) });

    const r = new WebGpuCinemaRenderer({ msaa: 1, compactTextures: true, shadows: false });
    try {
      await r.init(canvas(160, 90));
      await r.setScene(scene);
      await r.whenTexturesReady();
      await r.whenReady();

      const t = r._textures;
      assert.ok(t.smallArrays, `built-in + ${smallCount} small: expected smallArrays page`);
      assert.ok(t.smallArrays.baseCount > 0, 'smallArrays must include built-in texture layers');
      assert.ok(t.smallArrays.size <= 1024, `small pictures + built-in must not be stored at 2K (got ${t.smallArrays.size})`);
      assert.equal(t.smallArrays.layerCount, t.smallArrays.baseCount + smallCount);
      assert.equal(t.arrays.size, 2048);
      assert.equal(t.arrays.layerCount, 1);
      assert.equal(t.views().main, t.smallArrays);
      assert.equal(t.views().ext, t.arrays);

      const wallMat = r._world.records.find('plasterWall').material;
      const smallMat = r._world.records.find('small0').material;
      const heroMat = r._world.records.find('hero2k').material;
      assert.equal(wallMat.images, null, 'built-in material stays on main page built-in layer');
      assert.equal(smallMat.images.flags & 16, 0, 'small picture samples main page (alongside built-in)');
      assert.ok(smallMat.images.layer >= t.smallArrays.baseCount, 'small picture layer sits above built-in layers');
      assert.equal(heroMat.images.flags & 16, 16, '2K picture samples ext page');
      assert.equal(heroMat.images.layer, 0);

      // Re-running place() with no changes must not spuriously rebuild smallArrays.
      const buildsBefore = t.rebuildCount;
      t.place([...r._world.bySource.values()]);
      assert.equal(t.rebuildCount, buildsBefore, 'steady place() with built-in + smallArrays must not rebuild');

      // Render a frame under strict WebGPU 1.0 fake-gpu limits (<= 16 sampled textures, 0 errors).
      r.render(cam, 0, { force: true });
      assert.ok(totalTextureBytes(r) <= MB512, `built-in + ${smallCount} small exceeded 512 MiB (${Math.round(totalTextureBytes(r) / 1048576)} MiB)`);

      // Removing the built-in material frees built-in layers from smallArrays cleanly.
      assert.equal(r.updateMaterial('plasterWall', { texture: null, color: '#888888' }), true);
      await r.whenTexturesReady();
      await r.whenReady();
      assert.equal(t.smallArrays.baseCount, 0, 'removing last built-in material releases built-in layers from smallArrays');
      assert.equal(t.smallArrays.layerCount, smallCount);
      assert.equal(t.arrays.layerCount, 1);
      assert.deepEqual(log.errors, []);
    } finally {
      r.dispose();
    }
  }
});

test('5.9 compactTextures stays strictly inside the 512 MiB GPU texture memory budget', async () => {
  log.errors.length = 0;
  const mesh = geom.sphere(0.3, 8, 5);

  // Case A: Heavy split scene with built-in texture (20 x 1024px full PBR + 5 x 2048px full PBR + plaster)
  // Without budget clamping smallArrays at 1024px would push total past ~700 MiB; shrinking smallArrays keeps 2K sharp within 512 MiB.
  {
    const scene = createScene('outdoor');
    scene.add('wall', mesh, { texture: 'plaster' });
    for (let i = 0; i < 20; i++) {
      scene.add(`s${i}`, mesh, {
        baseColorTexture: image(1024, 4, 20 + i),
        normalTexture: image(1024, 4, 80 + i),
        metallicRoughnessTexture: image(1024, 4, 140 + i),
      });
    }
    for (let i = 0; i < 5; i++) {
      scene.add(`big${i}`, mesh, {
        baseColorTexture: image(2048, 4, 180 + i),
        normalTexture: image(2048, 4, 128),
        metallicRoughnessTexture: image(2048, 4, 100 + i),
      });
    }
    const r = new WebGpuCinemaRenderer({ msaa: 1, compactTextures: true, shadows: false });
    try {
      await r.init(canvas(160, 90));
      await r.setScene(scene);
      await r.whenTexturesReady();
      await r.whenReady();
      assert.ok(r._textures.smallArrays, 'heavy split scene keeps separate small page');
      assert.equal(r._textures.arrays.size, 2048, 'shrinking small page preserves 2K page inside 512 MiB');
      assert.ok(totalTextureBytes(r) <= MB512, `heavy split exceeded 512 MiB: ${Math.round(totalTextureBytes(r) / 1048576)} MiB`);
      assert.deepEqual(log.errors, []);
    } finally {
      r.dispose();
    }
  }

  // Case B: Extreme 2K count (12 x 2048px full PBR + 4 x 128px, <= 32 slices)
  // 12 uncompressed 2K full-PBR layers alone would exceed 640 MiB; compactTextures must clamp to <= 512 MiB.
  {
    const scene = createScene('outdoor');
    for (let i = 0; i < 12; i++) {
      scene.add(`big${i}`, mesh, {
        baseColorTexture: image(2048, 4, 40 + i),
        normalTexture: image(2048, 4, 128),
        metallicRoughnessTexture: image(2048, 4, 90 + i),
      });
    }
    for (let i = 0; i < 4; i++) scene.add(`small${i}`, mesh, { baseColorTexture: image(128, 4, 10 + i) });
    const r = new WebGpuCinemaRenderer({ msaa: 1, compactTextures: true, shadows: false });
    try {
      await r.init(canvas(160, 90));
      await r.setScene(scene);
      await r.whenTexturesReady();
      await r.whenReady();
      assert.ok(r._textures.arrays.size <= 1024, `12 full-PBR 2K layers must demote below 2K to stay <= 512 MiB (got ${r._textures.arrays.size})`);
      assert.ok(totalTextureBytes(r) <= MB512, `extreme 2K exceeded 512 MiB: ${Math.round(totalTextureBytes(r) / 1048576)} MiB`);
      assert.deepEqual(log.errors, []);
    } finally {
      r.dispose();
    }
  }
});
