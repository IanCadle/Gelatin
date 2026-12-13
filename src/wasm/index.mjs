// @gelatin/engine/wasm: optional Rust SIMD kernels, loaded on request in Node or the browser.
// Every function also works without them: a JavaScript copy does the same arithmetic in 32-bit
// floats, so the result does not depend on which one ran.

import { clamp, computeBounds, createPRNG, seedToU32, warnOnce, VERTEX_STRIDE_FLOATS } from '../core/index.mjs';
import { packSdfOps, sdfFromOps } from '../geom/sdf-ops.mjs';
import { settleNormals, thinWallAt, warnThinWalls } from '../geom/sdf-mesh.mjs';
import { validateOpts } from '../geom/util.mjs';

export const WASM_ABI_VERSION = 5;

const REQUIRED_EXPORTS = {
  terrain: ['memory', 'abi_version', 'prepare_terrain', 'erode_terrain'],
  solid: ['memory', 'abi_version', 'reserve_ops', 'sdf_grid_mesh', 'get_verts_ptr', 'get_indices_ptr', 'get_index_count'],
  spatial: ['memory', 'abi_version', 'reserve_scatter_mask', 'set_scatter_filter', 'poisson_scatter', 'get_scatter_ptr'],
};

// ============================================================================
// Lazy Loader (Node fs/promises + Browser fetch)
// ============================================================================

let customBaseUrl = null;
const loadedKernels = { terrain: null, solid: null, spatial: null };
const pendingLoads = { terrain: null, solid: null, spatial: null };

export function setWasmBaseUrl(baseUrl) {
  customBaseUrl = baseUrl ? String(baseUrl).replace(/[\\/]+$/, '') : null;
}

export function isWasmLoaded() {
  return {
    terrain: loadedKernels.terrain !== null,
    solid: loadedKernels.solid !== null,
    spatial: loadedKernels.spatial !== null,
  };
}

function isNodeRuntime() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}

function resolveKernelUrl(name, source) {
  if (source instanceof URL) return source;
  if (typeof source === 'string') {
    if (/^(https?:|file:|data:|blob:|\/)/i.test(source)) return source;
    if (/^[A-Za-z]:[\\/]|^\\\\/.test(source)) return source;
    return new URL(source, import.meta.url);
  }
  if (customBaseUrl) return `${customBaseUrl}/${name}.wasm`;
  return new URL(`../../dist/kernels/${name}.wasm`, import.meta.url);
}

async function instantiateKernel(name, source) {
  let instance;

  if (source instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(source, {});
  } else if (source instanceof Uint8Array || source instanceof ArrayBuffer) {
    const res = await WebAssembly.instantiate(source, {});
    instance = res.instance ?? res;
  } else {
    const loc = resolveKernelUrl(name, source);
    const isRemoteOrData =
      (loc instanceof URL && /^(https?:|data:|blob:)$/i.test(loc.protocol)) ||
      (typeof loc === 'string' && /^(https?:|data:|blob:)/i.test(loc));
    const isFileUrl =
      !isRemoteOrData &&
      ((loc instanceof URL && loc.protocol === 'file:') ||
        (typeof loc === 'string' && isNodeRuntime()));

    if (isNodeRuntime() && isFileUrl) {
      // Dynamic specifier avoids static browser-bundler resolution of node:* builtins.
      const fsSpec = 'node:fs/promises';
      const urlSpec = 'node:url';
      const { readFile } = await import(/* @vite-ignore */ fsSpec);
      const { fileURLToPath } = await import(/* @vite-ignore */ urlSpec);
      let filePath;
      if (loc instanceof URL) {
        filePath = fileURLToPath(loc);
      } else if (/^file:/i.test(loc)) {
        filePath = fileURLToPath(new URL(loc));
      } else {
        filePath = loc;
      }
      const bytes = await readFile(filePath);
      const res = await WebAssembly.instantiate(bytes, {});
      instance = res.instance;
    } else if (typeof fetch === 'function') {
      const response = await fetch(loc);
      if (!response.ok) {
        throw new Error(
          `Failed to fetch Gelatin WASM kernel "${name}" (${response.status}) from "${loc}". ` +
          `Under Vite dev server, add optimizeDeps: { exclude: ['@gelatin/engine'] } to vite.config; ` +
          `or host dist/kernels/*.wasm and call setWasmBaseUrl('/path/to/kernels') before loading.`,
        );
      }
      if (typeof WebAssembly.instantiateStreaming === 'function') {
        try {
          const res = await WebAssembly.instantiateStreaming(response.clone(), {});
          instance = res.instance;
        } catch {
          const bytes = await response.arrayBuffer();
          const res = await WebAssembly.instantiate(bytes, {});
          instance = res.instance;
        }
      } else {
        const bytes = await response.arrayBuffer();
        const res = await WebAssembly.instantiate(bytes, {});
        instance = res.instance;
      }
    } else {
      throw new Error(`No WASM loader available for Gelatin kernel "${name}"`);
    }
  }

  const exportsObj = instance.exports;
  for (const sym of REQUIRED_EXPORTS[name]) {
    if (!(sym in exportsObj)) {
      throw new TypeError(`Gelatin WASM kernel "${name}" missing required export "${sym}"`);
    }
  }
  const ver = exportsObj.abi_version();
  if (ver !== WASM_ABI_VERSION) {
    throw new RangeError(
      `Gelatin WASM kernel "${name}" ABI mismatch: expected v${WASM_ABI_VERSION}, got v${ver}`,
    );
  }

  return exportsObj;
}

function loadKernelCached(name, source) {
  if (source === undefined && loadedKernels[name]) {
    return Promise.resolve(loadedKernels[name]);
  }
  if (source === undefined && pendingLoads[name]) {
    return pendingLoads[name];
  }
  const promise = instantiateKernel(name, source)
    .then((api) => {
      loadedKernels[name] = api;
      return api;
    })
    .finally(() => {
      if (pendingLoads[name] === promise) pendingLoads[name] = null;
    });
  if (source === undefined) pendingLoads[name] = promise;
  return promise;
}

export function loadTerrainWasm(source) {
  return loadKernelCached('terrain', source);
}

export function loadSolidWasm(source) {
  return loadKernelCached('solid', source);
}

export function loadSpatialWasm(source) {
  return loadKernelCached('spatial', source);
}

export async function loadAllWasm(sources = {}) {
  const [terrain, solid, spatial] = await Promise.all([
    loadTerrainWasm(sources.terrain),
    loadSolidWasm(sources.solid),
    loadSpatialWasm(sources.spatial),
  ]);
  return { terrain, solid, spatial };
}

const f = Math.fround;

/** Throw unless `grid` is side x side heights small enough for 32-bit sums. */
function checkHeights(where, grid, side) {
  if (grid.length !== side * side) throw new RangeError(`${where} has ${grid.length} values, which is not a ${side} x ${side} square`);
  for (let i = 0; i < grid.length; i++) {
    if (!(Number.isFinite(grid[i]) && Math.abs(grid[i]) <= 1e30)) throw new RangeError(`${where} has a value at index ${i} that is not a usable height: ${grid[i]}`);
  }
}

/** Copy the first `count` values of `source` into kernel memory at `ptr`. */
function stage(api, ptr, source, count) {
  new Float32Array(api.memory.buffer, ptr, count).set(source.length === count ? source : source.slice(0, count));
}

/** Bilinear height at world (x, z), clamped to the grid edge. The grid covers worldSize, centred on 0. */
function sampleGrid(grid, side, worldSize, x, z) {
  const maxIdx = side - 1;
  const u = f(clamp(f(f(x / worldSize) + 0.5), 0, 1) * maxIdx);
  const v = f(clamp(f(f(z / worldSize) + 0.5), 0, 1) * maxIdx);
  const x0 = Math.min(side - 2, Math.floor(u));
  const z0 = Math.min(side - 2, Math.floor(v));
  const fx = f(u - x0);
  const fz = f(v - z0);
  const row0 = z0 * side + x0;
  const row1 = row0 + side;
  const h0 = f(grid[row0] + f(f(grid[row0 + 1] - grid[row0]) * fx));
  const h1 = f(grid[row1] + f(f(grid[row1 + 1] - grid[row1]) * fx));
  return f(h0 + f(f(h1 - h0) * fz));
}

// ============================================================================
// 1. Terrain erosion
// ============================================================================

function erodeHeightfieldJs(input, side, cellSizeIn, steps, rainIn, talusIn) {
  const n = side * side;
  const height = new Float32Array(n);
  height.set(input.subarray ? input.subarray(0, n) : input.slice(0, n));
  const moisture = new Float32Array(n);
  const curvature = new Float32Array(n);

  let water = new Float32Array(n);
  let sediment = new Float32Array(n);
  let nextWater = new Float32Array(n);
  let nextSed = new Float32Array(n);
  const delta = new Float32Array(n);

  const cellSize = f(cellSizeIn);
  const rain = f(rainIn);
  const talus = f(talusIn);
  const SQRT2_F = f(Math.SQRT2);
  const diag = f(cellSize * SQRT2_F);
  const invCell = f(1 / cellSize);
  const invDiag = f(1 / diag);
  const rainStep = f(rain * cellSize);
  const talusCard = f(talus * cellSize);
  const talusDiag = f(talus * diag);
  const C08 = f(0.8);
  const C036 = f(0.36);
  const C15 = f(1.5);
  const C065 = f(0.65);
  const C038 = f(0.38);
  const C068 = f(0.68);
  const C05 = f(0.5);
  const C085 = f(0.85);
  const C012 = f(0.12);
  const C045 = f(0.45);
  const C_EPS = f(1e-9);
  const INV12 = f(1 / 12);

  for (let step = 0; step < steps; step++) {
    if (rainStep > 0) {
      for (let i = 0; i < n; i++) water[i] = f(water[i] + rainStep);
    }
    nextWater.fill(0);
    nextSed.fill(0);
    delta.fill(0);

    for (let r = 0; r < side; r++) {
      const row = r * side;
      const hasUp = r > 0;
      const hasDn = r + 1 < side;
      for (let c = 0; c < side; c++) {
        const i = row + c;
        const hi = height[i];
        const wi = water[i];
        let grade = 0;
        let excess = 0;
        let target = i;
        let apron = i;

        const hasLeft = c > 0;
        const hasRight = c + 1 < side;

        const visit = (j, invD, talusD) => {
          const drop = f(hi - height[j]);
          const g = f(f(f(drop + wi) - water[j]) * invD);
          if (g > grade) {
            grade = g;
            target = j;
          }
          const loose = f(drop - talusD);
          if (loose > excess) {
            excess = loose;
            apron = j;
          }
        };

        if (hasRight) visit(i + 1, invCell, talusCard);
        if (hasLeft) visit(i - 1, invCell, talusCard);
        if (hasDn) visit(i + side, invCell, talusCard);
        if (hasUp) visit(i - side, invCell, talusCard);
        if (hasRight && hasDn) visit(i + side + 1, invDiag, talusDiag);
        if (hasLeft && hasDn) visit(i + side - 1, invDiag, talusDiag);
        if (hasRight && hasUp) visit(i - side + 1, invDiag, talusDiag);
        if (hasLeft && hasUp) visit(i - side - 1, invDiag, talusDiag);

        if (wi > C_EPS) {
          const flow = Math.max(0, Math.min(f(wi * C08), f(f(grade * cellSize) * C036)));
          const capacity = f(f(flow * Math.min(grade, C15)) * C065);
          const si = sediment[i];
          const rate = capacity > si ? C038 : C068;
          const maxErode = Math.max(0, f(f(grade * cellSize) * C05));
          const exchange = Math.min(f(f(capacity - si) * rate), maxErode);
          const transported = Math.max(0, f(si + exchange));
          const frac = Math.max(0, Math.min(1, f(flow / wi)));
          const out = f(transported * frac);
          delta[i] = f(delta[i] - exchange);
          nextWater[target] = f(nextWater[target] + f(flow * C085));
          nextWater[i] = f(nextWater[i] + f(f(wi - flow) * C085));
          nextSed[target] = f(nextSed[target] + out);
          nextSed[i] = f(nextSed[i] + f(transported - out));
        }

        if (excess > 0) {
          const slide = Math.min(f(C012 * excess), f(C045 * Math.max(0, f(hi - height[apron]))));
          delta[i] = f(delta[i] - slide);
          delta[apron] = f(delta[apron] + slide);
        }
      }
    }

    for (let i = 0; i < n; i++) height[i] = f(height[i] + delta[i]);
    [water, nextWater] = [nextWater, water];
    [sediment, nextSed] = [nextSed, sediment];
  }

  let maxW = 0;
  for (let i = 0; i < n; i++) {
    height[i] = f(height[i] + sediment[i]);
    if (water[i] > maxW) maxW = water[i];
  }
  if (maxW > C_EPS) {
    const invW = f(1 / maxW);
    for (let i = 0; i < n; i++) {
      moisture[i] = Math.max(0, Math.min(1, f(water[i] * invW)));
    }
  }

  const curvScale = f(2 * invCell);
  for (let r = 0; r < side; r++) {
    const r0 = r > 0 ? r - 1 : 0;
    const r1 = r + 1 < side ? r + 1 : r;
    const row = r * side;
    const row0 = r0 * side;
    const row1 = r1 * side;
    for (let c = 0; c < side; c++) {
      const c0 = c > 0 ? c - 1 : 0;
      const c1 = c + 1 < side ? c + 1 : c;
      const hc = height[row + c];
      const card = f(f(f(height[row + c0] + height[row + c1]) + height[row0 + c]) + height[row1 + c]);
      const dsum = f(f(f(height[row0 + c0] + height[row0 + c1]) + height[row1 + c0]) + height[row1 + c1]);
      const avg = f(f(f(card * 2) + dsum) * INV12);
      curvature[row + c] = Math.max(-1, Math.min(1, f(f(hc - avg) * curvScale)));
    }
  }

  return { height, moisture, curvature };
}

const ERODE_OPTS = new Set(['cellSize', 'steps', 'rain', 'talus', 'worldSize', 'forceJs']);

/**
 * Hydraulic + thermal erosion of a side x side heightfield, with the resulting moisture (0..1)
 * and curvature (-1..1). The input is not changed.
 */
export function erodeHeightfieldWasm(heightfield, side, opts = {}) {
  if (typeof heightfield?.length !== 'number') {
    throw new TypeError('erodeHeightfieldWasm(heightfield, side, opts): heightfield must be an array of heights');
  }
  validateOpts('erodeHeightfieldWasm', opts, ERODE_OPTS);
  const { steps = 24, rain = 0.075, talus = 0.85, forceJs = false } = opts ?? {};
  if (!Number.isInteger(side) || side < 3 || side > 513) {
    throw new RangeError(`Invalid terrain grid side: ${side} (expected integer in 3..513)`);
  }
  const n = side * side;
  checkHeights('erodeHeightfieldWasm: the heightfield', heightfield, side);
  // Either size gives the other
  const cellSize = opts?.cellSize ?? (opts?.worldSize == null ? 1 : opts.worldSize / (side - 1));
  const worldSize = opts?.worldSize ?? (side - 1) * cellSize;
  if (!Number.isFinite(cellSize) || cellSize <= 0) {
    throw new RangeError(`Invalid erosion cellSize: ${cellSize} (must be finite and > 0)`);
  }
  if (!Number.isInteger(steps) || steps < 0 || steps > 256) {
    throw new RangeError(`Invalid erosion steps: ${steps} (must be integer in 0..256)`);
  }
  if (!Number.isFinite(rain) || rain < 0) {
    throw new RangeError(`Invalid erosion rain: ${rain} (must be finite and >= 0)`);
  }
  if (!Number.isFinite(talus) || talus < 0) {
    throw new RangeError(`Invalid erosion talus: ${talus} (must be finite and >= 0)`);
  }
  if (!Number.isFinite(worldSize) || worldSize <= 0) {
    throw new RangeError(`Invalid erosion worldSize: ${worldSize} (must be finite and > 0)`);
  }
  if (Math.abs(worldSize - (side - 1) * cellSize) > worldSize * 1e-3) {
    throw new RangeError(`erodeHeightfieldWasm: cellSize ${cellSize} makes ${side} x ${side} samples cover ${(side - 1) * cellSize}, but worldSize is ${worldSize}. Give one of them.`);
  }

  const api = forceJs ? null : loadedKernels.terrain;
  let result;
  if (api) {
    const ptr = api.prepare_terrain(side);
    stage(api, ptr, heightfield, n);
    if (!api.erode_terrain(side, cellSize, steps, rain, talus)) throw new RangeError('WASM erode_terrain rejected arguments');
    // The call may have grown memory, which detaches older views
    const planes = new Float32Array(api.memory.buffer, ptr, 3 * n);
    result = { height: planes.slice(0, n), moisture: planes.slice(n, 2 * n), curvature: planes.slice(2 * n) };
  } else {
    result = erodeHeightfieldJs(heightfield, side, cellSize, steps, rain, talus);
  }
  return {
    ...result,
    side,
    backend: api ? 'wasm' : 'js',
    sampleHeight: (x, z) => sampleGrid(result.height, side, worldSize, x, z),
  };
}

// ============================================================================
// 2. Declarative SDF shapes to a mesh
// ============================================================================

function unpackMesh(packedVerts, indices, backend) {
  const vertexCount = packedVerts.length / VERTEX_STRIDE_FLOATS;
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const attributes = new Float32Array(vertexCount * 4);

  for (let v = 0; v < vertexCount; v++) {
    const src = v * VERTEX_STRIDE_FLOATS;
    const p3 = v * 3;
    const u2 = v * 2;
    const a4 = v * 4;
    positions[p3] = packedVerts[src];
    positions[p3 + 1] = packedVerts[src + 1];
    positions[p3 + 2] = packedVerts[src + 2];
    normals[p3] = packedVerts[src + 3];
    normals[p3 + 1] = packedVerts[src + 4];
    normals[p3 + 2] = packedVerts[src + 5];
    uvs[u2] = packedVerts[src + 6];
    uvs[u2 + 1] = packedVerts[src + 7];
    attributes[a4] = packedVerts[src + 8];
    attributes[a4 + 1] = packedVerts[src + 9];
    attributes[a4 + 2] = packedVerts[src + 10];
    attributes[a4 + 3] = packedVerts[src + 11];
  }

  settleNormals(positions, indices, normals);

  return {
    positions,
    normals,
    uvs,
    attributes,
    indices,
    bounds: computeBounds(positions),
    vertexCount,
    indexCount: indices.length,
    backend,
  };
}

function buildSdfMeshJs(sdf, res, boundsHalfIn) {
  const f32 = Math.fround;
  const boundsHalf = f32(boundsHalfIn);
  // Distance to the shapes, cut off by the sampled cube so the mesh always closes
  const evalSdf = (px, py, pz) => {
    const x = f32(px), y = f32(py), z = f32(pz);
    return Math.max(sdf(x, y, z), f32(Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) - boundsHalf));
  };
  const normalAt = (x, y, z) => {
    const d0 = evalSdf(x + gradEps, y - gradEps, z - gradEps);
    const d1 = evalSdf(x - gradEps, y - gradEps, z + gradEps);
    const d2 = evalSdf(x - gradEps, y + gradEps, z - gradEps);
    const d3 = evalSdf(x + gradEps, y + gradEps, z + gradEps);
    const nx = f32(f32(f32(d0 - d1) - d2) + d3);
    const ny = f32(f32(f32(-d0 - d1) + d2) + d3);
    const nz = f32(f32(f32(-d0 + d1) - d2) + d3);
    const l = f32(Math.sqrt(f32(f32(f32(nx * nx) + f32(ny * ny)) + f32(nz * nz))));
    if (!(l > f32(1e-8))) return [0, 1, 0];
    const inv = f32(1 / l);
    return [f32(nx * inv), f32(ny * inv), f32(nz * inv)];
  };
  const n = res + 1;
  const nn = n * n;
  const total = n * nn;
  const step = f32(f32(2 * boundsHalf) / res);
  const invSpan = f32(0.5 / boundsHalf);
  const stride = [1, n, nn];

  const tiny = f32(step * f32(1e-5));

  const field = new Float32Array(total);
  for (let z = 0; z < n; z++) {
    const wz = f32(f32(z * step) - boundsHalf);
    const zOff = z * nn;
    for (let y = 0; y < n; y++) {
      const wy = f32(f32(y * step) - boundsHalf);
      const yzOff = zOff + y * n;
      for (let x = 0; x < n; x++) {
        const wx = f32(f32(x * step) - boundsHalf);
        const d = evalSdf(wx, wy, wz);
        // Outside on the cube's own faces whatever the rounding says, and never exactly zero
        const onEdge = x === 0 || y === 0 || z === 0 || x === res || y === res || z === res;
        field[yzOff + x] = d === 0 || (onEdge && d < tiny) ? tiny : d;
      }
    }
  }

  const ids = new Int32Array(total).fill(-1);
  const verts = [];
  const indices = [];
  const gradEps = f32(step * f32(0.15));
  const lapH = f32(step * f32(0.35));
  const invLapH2 = f32(1 / f32(lapH * lapH));
  const aoStep = f32(boundsHalf * f32(0.12));
  const thickProbe = f32(boundsHalf * 0.25);
  const margin = f32(step * f32(0.02));
  const inner = f32(step - margin);

  for (let z = 0; z < res; z++) {
    const z0 = f32(f32(z * step) - boundsHalf);
    for (let y = 0; y < res; y++) {
      const y0 = f32(f32(y * step) - boundsHalf);
      for (let x = 0; x < res; x++) {
        const idx = x + y * n + z * nn;
        const f = [
          field[idx],
          field[idx + 1],
          field[idx + n],
          field[idx + n + 1],
          field[idx + nn],
          field[idx + nn + 1],
          field[idx + nn + n],
          field[idx + nn + n + 1],
        ];
        const s0 = f[0] < 0;
        if (
          (f[1] < 0) === s0 &&
          (f[2] < 0) === s0 &&
          (f[3] < 0) === s0 &&
          (f[4] < 0) === s0 &&
          (f[5] < 0) === s0 &&
          (f[6] < 0) === s0 &&
          (f[7] < 0) === s0
        ) {
          continue;
        }

        let sx = 0, sy = 0, sz = 0, cnt = 0;
        for (let axis = 0; axis < 3; axis++) {
          const bit = 1 << axis;
          for (let corner = 0; corner < 8; corner++) {
            if (corner & bit) continue;
            const end = corner | bit;
            if ((f[corner] < 0) === (f[end] < 0)) continue;
            const t = Math.max(0, Math.min(1, f32(f[corner] / f32(f[corner] - f[end]))));
            const cx = axis === 0 ? t : corner & 1;
            const cy = axis === 1 ? t : (corner >> 1) & 1;
            const cz = axis === 2 ? t : (corner >> 2) & 1;
            sx = f32(sx + cx);
            sy = f32(sy + cy);
            sz = f32(sz + cz);
            cnt++;
          }
        }
        const invC = cnt > 0 ? f32(1 / cnt) : 0.5;
        const x0 = f32(f32(x * step) - boundsHalf);
        let px = f32(x0 + f32(f32(sx * invC) * step));
        let py = f32(y0 + f32(f32(sy * invC) * step));
        let pz = f32(z0 + f32(f32(sz * invC) * step));

        for (let it = 0; it < 2; it++) {
          const d = evalSdf(px, py, pz);
          const g = normalAt(px, py, pz);
          px = clamp(f32(px - f32(d * g[0])), f32(x0 + margin), f32(x0 + inner));
          py = clamp(f32(py - f32(d * g[1])), f32(y0 + margin), f32(y0 + inner));
          pz = clamp(f32(pz - f32(d * g[2])), f32(z0 + margin), f32(z0 + inner));
        }

        const nrm = normalAt(px, py, pz);
        const f0 = evalSdf(px, py, pz);
        let lap = f32(evalSdf(px + lapH, py, pz) + evalSdf(px - lapH, py, pz));
        lap = f32(lap + evalSdf(px, py + lapH, pz));
        lap = f32(lap + evalSdf(px, py - lapH, pz));
        lap = f32(lap + evalSdf(px, py, pz + lapH));
        lap = f32(lap + evalSdf(px, py, pz - lapH));
        lap = f32(f32(lap - f32(6 * f0)) * invLapH2);
        const rawCurv = f32(f32(0.5 * lap) * f32(boundsHalf * f32(0.35)));
        const curv = clamp(f32(rawCurv / f32(1 + f32(Math.abs(rawCurv) * 0.5))), 0, 1);

        const along = (dist) => evalSdf(px + f32(nrm[0] * dist), py + f32(nrm[1] * dist), pz + f32(nrm[2] * dist));
        let occ = 0;
        let weight = 1;
        for (let tap = 1; tap <= 6; tap++) {
          const dist = f32(aoStep * tap);
          occ = f32(occ + f32(f32(Math.max(0, f32(dist - along(dist))) / dist) * weight));
          weight = f32(weight * f32(0.65));
        }
        const cavityAO = clamp(f32(1 - f32(occ * f32(0.55))), f32(0.05), 1);
        const thickness = clamp(f32(-along(-thickProbe) / thickProbe), f32(0.05), 1);

        const ax = Math.abs(nrm[0]);
        const ay = Math.abs(nrm[1]);
        const az = Math.abs(nrm[2]);
        const alongX = ax >= ay && ax >= az;
        const alongY = !alongX && ay >= ax && ay >= az;
        const u = f32(f32((alongX ? pz : px) * invSpan) + 0.5);
        const v = f32(f32((alongY ? pz : py) * invSpan) + 0.5);

        const vid = verts.length / VERTEX_STRIDE_FLOATS;
        ids[idx] = vid;
        verts.push(px, py, pz, nrm[0], nrm[1], nrm[2], u, v, curv, cavityAO, 0, thickness);

        const coords = [x, y, z];
        for (let axis = 0; axis < 3; axis++) {
          const aU = (axis + 1) % 3;
          const aV = (axis + 2) % 3;
          if (coords[aU] === 0 || coords[aV] === 0) continue;
          if ((f[0] < 0) === (f[1 << axis] < 0)) continue;
          const su = stride[aU];
          const sv = stride[aV];
          const a = ids[idx];
          const b = ids[idx - su];
          const c = ids[idx - su - sv];
          const d = ids[idx - sv];
          if (a < 0 || b < 0 || c < 0 || d < 0) continue;
          if (f[0] < 0) indices.push(a, b, c, a, c, d);
          else indices.push(a, c, b, a, d, c);
        }
      }
    }
  }

  return { vertices: new Float32Array(verts), indices: new Uint32Array(indices) };
}

const SDF_WASM_OPTS = new Set(['resolution', 'boundsHalf', 'forceJs']);

/**
 * Mesh a list of SDF shapes (see sdfFromOps) inside the cube -boundsHalf..+boundsHalf.
 * A shape that reaches the cube is cut flat there.
 */
export function buildSdfMeshWasm(ops, opts = {}) {
  const packed = packSdfOps(ops);
  validateOpts('buildSdfMeshWasm', opts, SDF_WASM_OPTS);
  const { resolution = 32, boundsHalf = 1.5, forceJs = false } = opts ?? {};
  if (!Number.isInteger(resolution) || resolution < 4 || resolution > 96) {
    throw new RangeError(`SDF resolution must be an integer in 4..96, got ${resolution}`);
  }
  if (!Number.isFinite(boundsHalf) || boundsHalf <= 0) {
    throw new RangeError(`SDF boundsHalf must be finite and > 0, got ${boundsHalf}`);
  }
  if (ops.length > 256) {
    throw new RangeError(`SDF op count must be in 1..256, got ${ops.length}`);
  }

  const api = forceJs ? null : loadedKernels.solid;
  const sdf = sdfFromOps(ops);
  let vertices, indices;
  if (api) {
    stage(api, api.reserve_ops(packed.length), packed, packed.length);
    const count = api.sdf_grid_mesh(resolution, boundsHalf, ops.length);
    vertices = new Float32Array(api.memory.buffer, api.get_verts_ptr(), count * VERTEX_STRIDE_FLOATS).slice();
    indices = new Uint32Array(api.memory.buffer, api.get_indices_ptr(), count ? api.get_index_count() : 0).slice();
  } else {
    ({ vertices, indices } = buildSdfMeshJs(sdf, resolution, boundsHalf));
  }
  if (indices.length === 0) {
    throw new RangeError('SDF surface is empty within the given bounds');
  }

  const mesh = unpackMesh(vertices, indices, api ? 'wasm' : 'js');
  const { positions, normals, bounds } = mesh;
  const cell = (2 * boundsHalf) / resolution;
  if (Math.max(...bounds.max, ...bounds.min.map((v) => -v)) > boundsHalf - cell * 0.03) {
    warnOnce(`buildSdfMeshWasm: the shape reaches boundsHalf ${boundsHalf} and is cut flat there; use a larger boundsHalf to keep it whole.`);
  }
  const walls = [];
  for (let i = 0; i < positions.length; i += 3) {
    walls.push(thinWallAt(sdf, cell, positions[i], positions[i + 1], positions[i + 2], normals[i], normals[i + 1], normals[i + 2]));
  }
  warnThinWalls('buildSdfMeshWasm', walls, cell, resolution);
  return mesh;
}

// ============================================================================
// 3. Poisson-disk scatter
// ============================================================================

function sampleGridSlope(grid, side, worldSize, x, z) {
  const cell = f(worldSize / (side - 1));
  const half = f(worldSize * 0.5);
  const xm = Math.max(f(x - cell), -half);
  const xp = Math.min(f(x + cell), half);
  const zm = Math.max(f(z - cell), -half);
  const zp = Math.min(f(z + cell), half);
  const dx = Math.max(f(xp - xm), f(1e-5));
  const dz = Math.max(f(zp - zm), f(1e-5));
  const gx = f(f(sampleGrid(grid, side, worldSize, xp, z) - sampleGrid(grid, side, worldSize, xm, z)) / dx);
  const gz = f(f(sampleGrid(grid, side, worldSize, x, zp) - sampleGrid(grid, side, worldSize, x, zm)) / dz);
  return f(Math.sqrt(f(f(gx * gx) + f(gz * gz))));
}

function poissonScatterJs(countMax, minDist, worldSize, seed, mask, maskSide, minH, maxH, maxSlope) {
  const half = f(worldSize * 0.5);
  const minDistSq = f(minDist * minDist);
  const gw = clamp(Math.ceil(f(worldSize / f(minDist / f(Math.SQRT2)))), 1, 512);
  const invCell = f(1 / f(worldSize / gw));
  const reach = clamp(Math.ceil(f(minDist * invCell)), 1, 3);
  const cellOf = (v) => clamp(Math.trunc(f(f(v + half) * invCell)), 0, gw - 1);

  const head = new Int32Array(gw * gw).fill(-1);
  const next = [];
  const points = [];
  const active = [];
  const rng = createPRNG(seed);
  const random = () => f(rng.next());

  const passesMask = (x, z) => {
    if (!mask) return true;
    const h = sampleGrid(mask, maskSide, worldSize, x, z);
    return h >= minH && h <= maxH && (maxSlope < 0 || sampleGridSlope(mask, maskSide, worldSize, x, z) <= maxSlope);
  };
  const isClear = (x, z) => {
    const gx = cellOf(x), gz = cellOf(z);
    for (let cz = Math.max(0, gz - reach); cz <= Math.min(gw - 1, gz + reach); cz++) {
      for (let cx = Math.max(0, gx - reach); cx <= Math.min(gw - 1, gx + reach); cx++) {
        for (let p = head[cz * gw + cx]; p >= 0; p = next[p]) {
          const dx = f(points[p * 2] - x), dz = f(points[p * 2 + 1] - z);
          if (f(f(dx * dx) + f(dz * dz)) < minDistSq) return false;
        }
      }
    }
    return true;
  };
  const tryInsert = (x, z) => {
    if (!passesMask(x, z) || !isClear(x, z)) return false;
    const id = next.length;
    const cell = cellOf(z) * gw + cellOf(x);
    points.push(x, z);
    next.push(head[cell]);
    head[cell] = id;
    active.push(id);
    return true;
  };

  // Several starts reach separate islands of the mask
  for (let start = mask ? 32 : 4; start > 0 && next.length < countMax; start--) {
    for (let t = 0; t < 64; t++) {
      const x = f(f(random() - 0.5) * worldSize);
      const z = f(f(random() - 0.5) * worldSize);
      if (tryInsert(x, z)) break;
    }
    while (active.length > 0 && next.length < countMax) {
      const slot = Math.min(active.length - 1, Math.trunc(f(random() * active.length)));
      const bx = points[active[slot] * 2];
      const bz = points[active[slot] * 2 + 1];
      let accepted = false;
      for (let k = 0; k < 51 && next.length < countMax; k++) {
        const ox = f(f(random() * 4) - 2);
        const oz = f(f(random() * 4) - 2);
        const rSq = f(f(ox * ox) + f(oz * oz));
        if (rSq < 1 || rSq > 4) continue;
        const cx = f(bx + f(minDist * ox));
        const cz = f(bz + f(minDist * oz));
        if (cx < -half || cx > half || cz < -half || cz > half) continue;
        if (tryInsert(cx, cz)) accepted = true;
      }
      if (!accepted) {
        active[slot] = active[active.length - 1];
        active.pop();
      }
    }
  }
  return new Float32Array(points);
}

const SCATTER_OPTS = new Set(['countMax', 'minDist', 'worldSize', 'seed', 'mask', 'maskSide', 'minHeight', 'maxHeight', 'maxSlope', 'forceJs']);

/**
 * Scatter `[x, z]` points at least minDist apart over a square of worldSize, centred on 0.
 * With a `mask` heightfield, only where its height is within minHeight..maxHeight and, if
 * maxSlope is given, its slope (rise over run) is no more than that.
 */
export function poissonScatterWasm(opts = {}) {
  validateOpts('poissonScatterWasm', opts, SCATTER_OPTS, {}, ['minHeight', 'maxHeight', 'maxSlope']);
  const o = opts ?? {};
  const { countMax = 256, seed = 42, mask = null, forceJs = false } = o;
  const maskSide = o.maskSide ?? (mask ? Math.sqrt(mask.length) : 0);
  const minDist = f(o.minDist ?? 1);
  const worldSize = f(o.worldSize ?? 32);

  if (!Number.isInteger(countMax) || countMax < 1) {
    throw new RangeError(`poissonScatterWasm: countMax must be an integer >= 1, got ${countMax}`);
  }
  if (!Number.isFinite(minDist) || minDist <= 0) {
    throw new RangeError(`poissonScatterWasm: minDist must be finite and > 0, got ${o.minDist}`);
  }
  if (!Number.isFinite(worldSize) || worldSize <= 0) {
    throw new RangeError(`poissonScatterWasm: worldSize must be finite and > 0, got ${o.worldSize}`);
  }
  if (mask) {
    if (!Number.isInteger(maskSide) || maskSide < 2 || maskSide > 513) {
      throw new RangeError(`poissonScatterWasm: mask must be a square list of heights, 2 x 2 to 513 x 513, got ${mask.length} values`);
    }
    checkHeights('poissonScatterWasm: the mask', mask, maskSide);
  } else {
    const idle = ['maskSide', 'minHeight', 'maxHeight', 'maxSlope'].find((k) => o[k] != null);
    if (idle) throw new TypeError(`poissonScatterWasm: ${idle} needs a mask, the heights it is checked against`);
  }
  const limit = (name, fallback) => {
    const v = o[name] ?? fallback;
    if (typeof v !== 'number' || Number.isNaN(v)) throw new RangeError(`poissonScatterWasm: ${name} must be a number, got ${v}`);
    return f(clamp(v, -3e38, 3e38));
  };
  const minH = limit('minHeight', -Infinity);
  const maxH = limit('maxHeight', Infinity);
  if (minH > maxH) throw new RangeError(`poissonScatterWasm: minHeight ${minH} is above maxHeight ${maxH}`);
  if (o.maxSlope < 0) throw new RangeError(`poissonScatterWasm: maxSlope must be >= 0, got ${o.maxSlope}`);
  const maxSlope = limit('maxSlope', -1);

  // The kernel holds at most 131072 points
  const api = forceJs || countMax > 131072 ? null : loadedKernels.spatial;
  let points;
  if (api) {
    if (mask) stage(api, api.reserve_scatter_mask(maskSide), mask, maskSide * maskSide);
    api.set_scatter_filter(mask ? maskSide : 0, minH, maxH, maxSlope);
    const count = api.poisson_scatter(countMax, minDist, worldSize, seedToU32(seed));
    points = new Float32Array(api.memory.buffer, api.get_scatter_ptr(), count * 2).slice();
  } else {
    const grid = mask && !(mask instanceof Float32Array) ? Float32Array.from(mask) : mask;
    points = poissonScatterJs(countMax, minDist, worldSize, seed, grid, maskSide, minH, maxH, maxSlope);
  }
  return { points, count: points.length / 2, backend: api ? 'wasm' : 'js' };
}
