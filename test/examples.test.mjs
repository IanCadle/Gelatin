// Builds every example, shows it on the stand-in for WebGPU and presses its buttons. Nothing may warn: an old setting
// name, an id that is not there or a broken shape all say so.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { test } from 'node:test';
import { install, log } from './helpers/fake-gpu.mjs';
import { openPage, stage } from './helpers/page.mjs';
import { mountViewer } from '../src/index.mjs';
import { normalizeEnvironment, normalizeMaterial } from '../src/core/index.mjs';

const EXAMPLES = {
  'beacon-cove': ['createBeaconCoveShowcase', (show, viewer) => { for (const time of ['day', 'night', 'dusk']) show.setTimeOfDay(time, viewer); return show.applyBridgePatch(viewer); }],
  'chronograph-watch': ['createChronographWatchShowcase', (show, viewer) => show.toggleSapphire(viewer)],
  'compute-nebula': ['createComputeNebulaShowcase', () => {}],
};

for (const [file, [create, press]] of Object.entries(EXAMPLES)) {
  test(`example: ${file} builds, draws and takes every button without a warning`, async () => {
    install();
    openPage();
    const said = [], { warn, error } = console;
    console.warn = console.error = (...args) => said.push(args.join(' '));
    let viewer;
    try {
      const show = await (await import(`../examples/${file}.mjs`))[create]();
      viewer = await mountViewer(stage(), null, { continuous: false, preferredBackend: 'webgpu', strictBackend: true, onTick: (dt, time, v) => show.onTick?.(dt, time, v) });
      if (show.attachToViewer) await show.attachToViewer(viewer); else await viewer.setScene(show.scene);
      await viewer.advance(0.1);
      await press(show, viewer);
      await viewer.advance(0.1);
      normalizeEnvironment(show.scene.environment);
      show.scene.materials.forEach(normalizeMaterial);
    } finally {
      viewer?.dispose();
      Object.assign(console, { warn, error });
    }
    const hasWasmKernels = fs.existsSync(new URL('../dist/kernels/terrain.wasm', import.meta.url));
    const unexpected = hasWasmKernels
      ? said
      : said.filter((m) => !/Gelatin WASM kernel "[^"]+" not found .* \(ENOENT\); falling back to pure-JS kernel\./.test(m));
    assert.deepEqual([...unexpected, ...log.errors], []);
  });
}
