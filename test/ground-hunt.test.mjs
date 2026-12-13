// Erosion and scattering: the sizes and masks they are given are used, or refused by name.
import test from 'node:test';
import assert from 'node:assert/strict';
import { terrainMesh } from '../src/geom/index.mjs';
import { erodeHeightfieldWasm, loadAllWasm, poissonScatterWasm } from '../src/wasm/index.mjs';

await loadAllWasm().catch(() => {}); // without the kernels both runs use JavaScript

const side = 17;
const hills = Float32Array.from({ length: side * side }, (_, i) => Math.sin(i) * 3);

test('erosion reads the size of the ground from either setting', () => {
  for (const forceJs of [false, true]) {
    const byWorld = erodeHeightfieldWasm(hills, side, { worldSize: 160, forceJs });
    const byCell = erodeHeightfieldWasm(hills, side, { cellSize: 10, forceJs });
    assert.deepEqual(byWorld.height, byCell.height);
    assert.equal(byWorld.sampleHeight(31, -52), byCell.sampleHeight(31, -52));
    assert.throws(() => erodeHeightfieldWasm(hills, side, { worldSize: 160, cellSize: 1, forceJs }), /cellSize 1 .* worldSize is 160/);
  }
});

test('heights that are not a square of usable numbers are refused, the same with and without the kernel', () => {
  for (const forceJs of [false, true]) {
    for (const bad of [NaN, Infinity, 1e50, 3e38]) {
      const heights = Array.from(hills);
      heights[40] = bad;
      assert.throws(() => erodeHeightfieldWasm(heights, side, { forceJs }), /index 40/, `erode ${bad}`);
      assert.throws(() => poissonScatterWasm({ mask: heights, forceJs }), /index 40/, `mask ${bad}`);
    }
    assert.throws(() => erodeHeightfieldWasm(hills, side - 1, { forceJs }), /289 values.*16 x 16/);
    assert.throws(() => poissonScatterWasm({ mask: hills, maskSide: 16, forceJs }), /289 values.*16 x 16/);
  }
});

test('scatter limits without a mask, or the wrong way round, are refused', () => {
  for (const limit of [{ minHeight: 1 }, { maxHeight: 1 }, { maxSlope: 1 }, { maskSide: 4 }]) {
    assert.throws(() => poissonScatterWasm(limit), new RegExp(`${Object.keys(limit)[0]} needs a mask`));
  }
  assert.throws(() => poissonScatterWasm({ mask: hills, minHeight: 3, maxHeight: 1 }), /minHeight 3 is above maxHeight 1/);
});

test('eroded ground has the same height where it is sampled and where it is meshed', () => {
  const land = erodeHeightfieldWasm(hills, side, { worldSize: 32 });
  const { positions: P } = terrainMesh(land.height, land.moisture, land.curvature, { size: 32 });
  for (let i = 0; i < P.length; i += 3) assert.ok(Math.abs(land.sampleHeight(P[i], P[i + 2]) - P[i + 1]) < 1e-4, `vertex ${i / 3}`);
});
