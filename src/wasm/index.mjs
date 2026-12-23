// @gelatin/engine/wasm: optional `#![no_std]` Rust SIMD128 kernels, loaded with bundler-safe
// static `new URL(...)` asset URLs and inline Blob Web Workers (SSR-safe, zero COOP/COEP).
// Every kernel has a pure-JS fallback: terrain/solid/spatial do bit-exact f32 arithmetic.

import { clamp, computeBounds, createPRNG, seedToU32, warnOnce, VERTEX_STRIDE_FLOATS } from '../core/index.mjs';
import { packSdfOps, sdfFromOps } from '../geom/sdf-ops.mjs';
import { warnThinWalls } from '../geom/sdf-mesh.mjs';
import { computeSurfaceDerivatives, registerSurfaceDerivativesWasm } from '../geom/derivatives.mjs';
import { validateOpts } from '../geom/util.mjs';
import {
  isWorkerSupported,
  defaultWorkerPoolSize,
  createBlobWorker,
  createWorkerPool,
  getSharedMeshletWorkerPool,
  disposeSharedWorkerPools,
  runInBlobWorker,
} from './worker.mjs';
import {
  buildMeshletDagJs,
  formatMeshletDagResult,
  registerMeshletDagWasm,
  unpackQuantizedMeshletVertex,
  unpackMeshletTriangle,
  MESHLET_DESC_WORDS,
  MESHLET_BVH_WORDS,
} from './meshlet-js.mjs';
import {
  buildCwbvhJs,
  formatCwbvhResult,
  traceRayCwbvhJs,
  CWBVH_NODE_WORDS,
} from './bvh-js.mjs';

export {
  isWorkerSupported,
  defaultWorkerPoolSize,
  createBlobWorker,
  createWorkerPool,
  getSharedMeshletWorkerPool,
  disposeSharedWorkerPools,
  runInBlobWorker,
  unpackQuantizedMeshletVertex,
  unpackMeshletTriangle,
};

export const WASM_ABI_VERSION = 7;
const MAX_GRID = 4097;

const REQUIRED_EXPORTS = {
  terrain: ['memory', 'abi_version', 'prepare_terrain', 'erode_terrain'],
  solid: ['memory', 'abi_version', 'reserve_ops', 'sdf_grid_mesh', 'get_verts_ptr', 'get_indices_ptr', 'get_index_count', 'get_thin_wall_median'],
  spatial: ['memory', 'abi_version', 'reserve_scatter_mask', 'set_scatter_filter', 'reserve_density_grid', 'set_density_grid', 'poisson_scatter', 'get_scatter_ptr'],
  meshlet: [
    'memory', 'abi_version', 'reserve_positions', 'reserve_normals', 'reserve_uvs', 'reserve_indices',
    'reserve_existing_attrs', 'build_meshlet_dag', 'compute_surface_derivatives',
    'get_header_ptr', 'get_quant_verts_ptr', 'get_meshlet_verts_ptr', 'get_meshlet_tris_ptr',
    'get_descriptors_ptr', 'get_bvh_nodes_ptr', 'get_surface_derivatives_ptr',
  ],
  bvh: ['memory', 'abi_version', 'reserve_positions', 'reserve_indices', 'build_cwbvh', 'get_header_ptr', 'get_nodes_ptr', 'get_tri_indices_ptr', 'trace_ray_cwbvh', 'get_ray_result_ptr'],
};

// ============================================================================
// Bundler-Safe Static URL Map & Lazy Loader (Vite / Rollup / Webpack / Turbopack / Node)
// ============================================================================

let customBaseUrl = null;
const loadedKernels = { terrain: null, solid: null, spatial: null, meshlet: null, bvh: null };
const compiledModules = { terrain: null, solid: null, spatial: null, meshlet: null, bvh: null };
const pendingLoads = { terrain: null, solid: null, spatial: null, meshlet: null, bvh: null };

export function setWasmBaseUrl(baseUrl) {
  customBaseUrl = baseUrl ? String(baseUrl).replace(/[\\/]+$/, '') : null;
}

export function isWasmLoaded() {
  return {
    terrain: loadedKernels.terrain !== null,
    solid: loadedKernels.solid !== null,
    spatial: loadedKernels.spatial !== null,
    meshlet: loadedKernels.meshlet !== null,
    bvh: loadedKernels.bvh !== null,
  };
}

function isNodeRuntime() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}

/**
 * Static string-literal `new URL(...)` switch map so Vite, Rollup, Webpack 5, and Turbopack
 * detect and bundle `.wasm` assets automatically with ZERO manual `vite.config` hacks.
 */
function defaultKernelUrl(name) {
  switch (name) {
    case 'terrain':
      return new URL('../../dist/kernels/terrain.wasm', import.meta.url);
    case 'solid':
      return new URL('../../dist/kernels/solid.wasm', import.meta.url);
    case 'spatial':
      return new URL('../../dist/kernels/spatial.wasm', import.meta.url);
    case 'meshlet':
      return new URL('../../dist/kernels/meshlet.wasm', import.meta.url);
    case 'bvh':
      return new URL('../../dist/kernels/bvh.wasm', import.meta.url);
    default:
      throw new RangeError(`Unknown Gelatin WASM kernel "${name}"`);
  }
}

function resolveKernelUrl(name, source) {
  if (source instanceof URL) return source;
  if (typeof source === 'string') {
    if (/^(https?:|file:|data:|blob:|\/)/i.test(source)) return source;
    if (/^[A-Za-z]:[\\/]|^\\\\/.test(source)) return source;
    return new URL(source, import.meta.url);
  }
  if (customBaseUrl) return `${customBaseUrl}/${name}.wasm`;
  return defaultKernelUrl(name);
}

async function instantiateKernel(name, source, opts = {}) {
  let instance;
  let mod = null;

  if (source instanceof WebAssembly.Module) {
    mod = source;
    instance = await WebAssembly.instantiate(source, {});
  } else if (source instanceof Uint8Array || source instanceof ArrayBuffer) {
    const res = await WebAssembly.instantiate(source, {});
    mod = res.module ?? null;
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
      let bytes;
      try {
        bytes = await readFile(filePath);
      } catch (err) {
        if (!opts.strict && source === undefined && err?.code === 'ENOENT') {
          warnOnce(`Gelatin WASM kernel "${name}" not found at "${filePath}" (ENOENT); falling back to pure-JS kernel.`);
          return null;
        }
        throw err;
      }
      const res = await WebAssembly.instantiate(bytes, {});
      mod = res.module ?? null;
      instance = res.instance;
    } else if (typeof fetch === 'function') {
      let response;
      try {
        response = await fetch(loc);
      } catch (err) {
        if (!opts.strict && source === undefined) {
          warnOnce(
            `Gelatin WASM kernel "${name}" could not be fetched from "${loc}" (${err?.message ?? err}); ` +
            `falling back to pure-JS kernel. Call setWasmBaseUrl('/path/to/kernels') if hosted elsewhere.`,
          );
          return null;
        }
        throw err;
      }
      if (!response.ok) {
        const msg =
          `Failed to fetch Gelatin WASM kernel "${name}" (${response.status}) from "${loc}". ` +
          `Host dist/kernels/*.wasm or call setWasmBaseUrl('/path/to/kernels'); falling back to pure-JS kernel.`;
        if (!opts.strict && source === undefined) {
          warnOnce(msg);
          return null;
        }
        throw new Error(msg);
      }
      if (typeof WebAssembly.instantiateStreaming === 'function') {
        try {
          const res = await WebAssembly.instantiateStreaming(response.clone(), {});
          mod = res.module ?? null;
          instance = res.instance;
        } catch {
          // MIME type may not be application/wasm on some static servers; fall back to ArrayBuffer.
          const bytes = await response.arrayBuffer();
          const res = await WebAssembly.instantiate(bytes, {});
          mod = res.module ?? null;
          instance = res.instance;
        }
      } else {
        const bytes = await response.arrayBuffer();
        const res = await WebAssembly.instantiate(bytes, {});
        mod = res.module ?? null;
        instance = res.instance;
      }
    } else {
      if (!opts.strict && source === undefined) {
        warnOnce(`No WASM loader available for Gelatin kernel "${name}"; falling back to pure-JS kernel.`);
        return null;
      }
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

  if (mod) compiledModules[name] = mod;
  return exportsObj;
}

function loadKernelCached(name, source, opts) {
  if (source === undefined && loadedKernels[name]) {
    return Promise.resolve(loadedKernels[name]);
  }
  if (source === undefined && pendingLoads[name]) {
    return pendingLoads[name];
  }
  const promise = instantiateKernel(name, source, opts)
    .then((api) => {
      if (api) {
        loadedKernels[name] = api;
        if (name === 'meshlet') {
          registerSurfaceDerivativesWasm(runSurfaceDerivativesWasm);
          registerMeshletDagWasm(runMeshletDagWasmOnly);
        }
      }
      return api;
    })
    .finally(() => {
      if (pendingLoads[name] === promise) pendingLoads[name] = null;
    });
  if (source === undefined) pendingLoads[name] = promise;
  return promise;
}

export function loadTerrainWasm(source, opts) {
  return loadKernelCached('terrain', source, opts);
}

export function loadSolidWasm(source, opts) {
  return loadKernelCached('solid', source, opts);
}

export function loadSpatialWasm(source, opts) {
  return loadKernelCached('spatial', source, opts);
}

export function loadMeshletWasm(source, opts) {
  return loadKernelCached('meshlet', source, opts);
}

export function loadBvhWasm(source, opts) {
  return loadKernelCached('bvh', source, opts);
}

export async function loadAllWasm(sources = {}) {
  const opts = sources?.strict ? { strict: true } : undefined;
  const [terrain, solid, spatial, meshlet, bvh] = await Promise.all([
    loadTerrainWasm(sources.terrain, opts),
    loadSolidWasm(sources.solid, opts),
    loadSpatialWasm(sources.spatial, opts),
    loadMeshletWasm(sources.meshlet, opts),
    loadBvhWasm(sources.bvh, opts),
  ]);
  return { terrain, solid, spatial, meshlet, bvh };
}

/** Shrink internal staging arenas on all loaded WASM kernels back to free lists. */
export function shrinkWasmArenas() {
  loadedKernels.terrain?.shrink_terrain_arena?.();
  loadedKernels.solid?.shrink_solid_arena?.();
  loadedKernels.spatial?.shrink_spatial_arena?.();
  loadedKernels.meshlet?.shrink_meshlet_arena?.();
  loadedKernels.bvh?.shrink_bvh_arena?.();
}

const f = Math.fround;

function checkHeights(where, grid, side) {
  if (grid.length !== side * side) throw new RangeError(`${where} has ${grid.length} values, which is not a ${side} x ${side} square`);
  for (let i = 0; i < grid.length; i++) {
    if (!(Number.isFinite(grid[i]) && Math.abs(grid[i]) <= 1e30)) throw new RangeError(`${where} has a value at index ${i} that is not a usable height: ${grid[i]}`);
  }
}

function stage(api, ptr, source, count, caller = 'wasm') {
  if (count <= 0) return;
  if (!ptr) {
    throw new RangeError(`${caller}: input of ${count} elements exceeds the WASM kernel limit`);
  }
  new Float32Array(api.memory.buffer, ptr, count).set(source.length === count ? source : source.slice(0, count));
}

function stageU32(api, ptr, source, count, caller = 'wasm') {
  if (count <= 0) return;
  if (!ptr) {
    throw new RangeError(`${caller}: input of ${count} elements exceeds the WASM kernel limit`);
  }
  new Uint32Array(api.memory.buffer, ptr, count).set(source.length === count ? source : source.slice(0, count));
}

const MAX_F32_EXACT_INT = 16_777_216;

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
// 1. Shallow-Water Virtual-Pipe Terrain Erosion (Mei et al. 2007, bit-exact f32 parity)
// ============================================================================

function erodeHeightfieldJs(input, side, cellSizeIn, steps, rainIn, talusIn) {
  const w = side;
  const n = w * w;
  const height = new Float32Array(n);
  height.set(input.subarray ? input.subarray(0, n) : input.slice(0, n));
  const moisture = new Float32Array(n);
  const curvature = new Float32Array(n);

  const water = new Float32Array(n);
  let sediment = new Float32Array(n);
  let nextSed = new Float32Array(n);
  const fl = new Float32Array(n);
  const fr = new Float32Array(n);
  const ft = new Float32Array(n);
  const fb = new Float32Array(n);
  const velX = new Float32Array(n);
  const velZ = new Float32Array(n);
  const delta = new Float32Array(n);

  const cell = f(cellSizeIn);
  const rain = f(rainIn);
  const talus = f(talusIn);
  const dt = f(0.25);
  const invCell = f(1 / cell);
  const inv2Cell = f(0.5 * invCell);
  const diag = f(cell * f(Math.SQRT2));
  const rainStep = f(f(rain * cell) * dt);
  const damping = f(0.85);
  const pipeCoeff = f(f(f(0.65) * dt) * invCell);
  const kcCell = f(f(0.65) * cell);
  const ks = f(0.35);
  const kd = f(0.45);
  const evapKeep = f(0.92);
  const minSlope = f(0.01);
  const maxC = f(f(0.25) * cell);
  const talusCard = f(talus * cell);
  const talusDiag = f(talus * diag);
  const eps = f(1e-9);
  const wMaxF = f(w - 1);
  const dtInvCell = f(dt * invCell);
  const C015 = f(0.15);
  const INV12 = f(1 / 12);
  const exArr = new Float32Array(8);
  const nbArr = new Int32Array(8);

  for (let step = 0; step < steps; step++) {
    // 1. Rainfall
    if (rainStep > 0) {
      for (let i = 0; i < n; i++) water[i] = f(water[i] + rainStep);
    }

    // 2. Virtual-pipe outflow flux update + K-scaling
    for (let r = 0; r < w; r++) {
      const row = r * w;
      const hasUp = r > 0;
      const hasDn = r + 1 < w;
      for (let c = 0; c < w; c++) {
        const i = row + c;
        const wi = water[i];
        const tot = f(height[i] + wi);
        const nl = c > 0 ? Math.max(0, f(f(fl[i] * damping) + f(f(tot - f(height[i - 1] + water[i - 1])) * pipeCoeff))) : 0;
        const nr = c + 1 < w ? Math.max(0, f(f(fr[i] * damping) + f(f(tot - f(height[i + 1] + water[i + 1])) * pipeCoeff))) : 0;
        const nt = hasUp ? Math.max(0, f(f(ft[i] * damping) + f(f(tot - f(height[i - w] + water[i - w])) * pipeCoeff))) : 0;
        const nb = hasDn ? Math.max(0, f(f(fb[i] * damping) + f(f(tot - f(height[i + w] + water[i + w])) * pipeCoeff))) : 0;
        const sumF = f(f(nl + nr) + f(nt + nb));
        const k = sumF > eps ? Math.min(1, f(wi / f(sumF * dt))) : 0;
        fl[i] = f(nl * k);
        fr[i] = f(nr * k);
        ft[i] = f(nt * k);
        fb[i] = f(nb * k);
      }
    }

    // 3. Water depth & velocity update
    for (let r = 0; r < w; r++) {
      const row = r * w;
      const hasUp = r > 0;
      const hasDn = r + 1 < w;
      for (let c = 0; c < w; c++) {
        const i = row + c;
        const inL = c > 0 ? fr[i - 1] : 0;
        const inR = c + 1 < w ? fl[i + 1] : 0;
        const inT = hasUp ? fb[i - w] : 0;
        const inB = hasDn ? ft[i + w] : 0;
        const oL = fl[i], oR = fr[i], oT = ft[i], oB = fb[i];
        const inflow = f(f(inL + inR) + f(inT + inB));
        const outflow = f(f(oL + oR) + f(oT + oB));
        water[i] = Math.max(0, f(water[i] + f(dt * f(inflow - outflow))));
        velX[i] = f(0.5 * f(f(inL - oL) + f(oR - inR)));
        velZ[i] = f(0.5 * f(f(inT - oT) + f(oB - inB)));
      }
    }

    // 4. Hydraulic erosion & deposition
    for (let r = 0; r < w; r++) {
      const row = r * w;
      const r0 = r > 0 ? r - 1 : 0;
      const r1 = r + 1 < w ? r + 1 : r;
      const row0 = r0 * w;
      const row1 = r1 * w;
      for (let c = 0; c < w; c++) {
        const i = row + c;
        const hl = height[row + (c > 0 ? c - 1 : 0)];
        const hr = height[row + (c + 1 < w ? c + 1 : c)];
        const ht = height[row0 + c];
        const hb = height[row1 + c];
        const hx = f(f(hr - hl) * inv2Cell);
        const hz = f(f(hb - ht) * inv2Cell);
        const grad2 = f(f(hx * hx) + f(hz * hz));
        const sinA = Math.max(minSlope, f(Math.sqrt(f(grad2 / f(1 + grad2)))));
        const vx = velX[i], vz = velZ[i];
        const speed = f(Math.sqrt(f(f(vx * vx) + f(vz * vz))));
        const cap = f(f(kcCell * sinA) * speed);
        const si = sediment[i];
        const dh = cap > si
          ? -Math.min(f(f(cap - si) * ks), f(maxC * sinA))
          : f(f(si - cap) * kd);
        delta[i] = dh;
        sediment[i] = f(si - dh);
      }
    }
    for (let i = 0; i < n; i++) height[i] = f(height[i] + delta[i]);

    // 5. Semi-Lagrangian bilinear sediment advection
    for (let r = 0; r < w; r++) {
      const row = r * w;
      const rf = f(r);
      for (let c = 0; c < w; c++) {
        const i = row + c;
        const sc = clamp(f(f(c) - f(velX[i] * dtInvCell)), 0, wMaxF);
        const sr = clamp(f(rf - f(velZ[i] * dtInvCell)), 0, wMaxF);
        const c0 = Math.min(w - 2, Math.floor(sc));
        const r0 = Math.min(w - 2, Math.floor(sr));
        const fx = f(sc - f(c0));
        const fz = f(sr - f(r0));
        const base0 = r0 * w + c0;
        const base1 = base0 + w;
        const s0 = f(sediment[base0] + f(f(sediment[base0 + 1] - sediment[base0]) * fx));
        const s1 = f(sediment[base1] + f(f(sediment[base1 + 1] - sediment[base1]) * fx));
        nextSed[i] = f(s0 + f(f(s1 - s0) * fz));
      }
    }
    [sediment, nextSed] = [nextSed, sediment];

    // 6. Evaporation
    for (let i = 0; i < n; i++) water[i] = f(water[i] * evapKeep);

    // 7. Isotropic 8-neighbor thermal talus relaxation
    delta.fill(0);
    for (let r = 0; r < w; r++) {
      const row = r * w;
      const hasUp = r > 0;
      const hasDn = r + 1 < w;
      for (let c = 0; c < w; c++) {
        const i = row + c;
        const hi = height[i];
        const hasL = c > 0;
        const hasR = c + 1 < w;
        let cnt = 0, sumEx = 0, maxEx = 0;

        const check = (j, td) => {
          const loose = f(f(hi - height[j]) - td);
          if (loose > 0) {
            exArr[cnt] = loose;
            nbArr[cnt] = j;
            cnt++;
            sumEx = f(sumEx + loose);
            if (loose > maxEx) maxEx = loose;
          }
        };
        if (hasR) check(i + 1, talusCard);
        if (hasL) check(i - 1, talusCard);
        if (hasDn) check(i + w, talusCard);
        if (hasUp) check(i - w, talusCard);
        if (hasR && hasDn) check(i + w + 1, talusDiag);
        if (hasL && hasDn) check(i + w - 1, talusDiag);
        if (hasR && hasUp) check(i - w + 1, talusDiag);
        if (hasL && hasUp) check(i - w - 1, talusDiag);

        if (sumEx > eps) {
          const slide = f(C015 * maxEx);
          const scale = f(slide / sumEx);
          delta[i] = f(delta[i] - slide);
          for (let k = 0; k < cnt; k++) {
            const j = nbArr[k];
            delta[j] = f(delta[j] + f(exArr[k] * scale));
          }
        }
      }
    }
    for (let i = 0; i < n; i++) height[i] = f(height[i] + delta[i]);
  }

  let maxW = 0;
  for (let i = 0; i < n; i++) {
    height[i] = f(height[i] + sediment[i]);
    if (water[i] > maxW) maxW = water[i];
  }
  if (maxW > eps) {
    const invW = f(1 / maxW);
    for (let i = 0; i < n; i++) {
      moisture[i] = Math.max(0, Math.min(1, f(water[i] * invW)));
    }
  }

  const curvScale = f(2 * invCell);
  for (let r = 0; r < w; r++) {
    const r0 = r > 0 ? r - 1 : 0;
    const r1 = r + 1 < w ? r + 1 : r;
    const row = r * w;
    const row0 = r0 * w;
    const row1 = r1 * w;
    for (let c = 0; c < w; c++) {
      const c0 = c > 0 ? c - 1 : 0;
      const c1 = c + 1 < w ? c + 1 : c;
      const hc = height[row + c];
      const card = f(f(f(height[row + c0] + height[row + c1]) + height[row0 + c]) + height[row1 + c]);
      const dsum = f(f(f(height[row0 + c0] + height[row0 + c1]) + height[row1 + c0]) + height[row1 + c1]);
      const avg = f(f(f(card * 2) + dsum) * INV12);
      curvature[row + c] = Math.max(-1, Math.min(1, f(f(hc - avg) * curvScale)));
    }
  }

  return { height, moisture, curvature };
}

const ERODE_OPTS = /* @__PURE__ */ new Set(['cellSize', 'steps', 'rain', 'talus', 'worldSize', 'forceJs']);

export function erodeHeightfieldWasm(heightfield, side, opts = {}) {
  if (typeof heightfield?.length !== 'number') {
    throw new TypeError('erodeHeightfieldWasm(heightfield, side, opts): heightfield must be an array of heights');
  }
  validateOpts('erodeHeightfieldWasm', opts, ERODE_OPTS);
  const { steps = 24, rain = 0.075, talus = 0.85, forceJs = false } = opts ?? {};
  if (!Number.isInteger(side) || side < 3 || side > MAX_GRID) {
    throw new RangeError(`Invalid terrain grid side: ${side} (expected integer in 3..${MAX_GRID})`);
  }
  const n = side * side;
  checkHeights('erodeHeightfieldWasm: the heightfield', heightfield, side);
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
    if (!ptr) throw new RangeError(`WASM prepare_terrain failed for side ${side}`);
    stage(api, ptr, heightfield, n, 'erodeHeightfieldWasm');
    if (!api.erode_terrain(side, cellSize, steps, rain, talus)) throw new RangeError('WASM erode_terrain rejected arguments');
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
// 2. Brick-Culled Manifold Dual Contouring SDF Mesher (bit-exact f32 parity)
// ============================================================================

const DC_CUBE_EDGES = [
  [0, 1], [2, 3], [4, 5], [6, 7],
  [0, 2], [1, 3], [4, 6], [5, 7],
  [0, 4], [1, 5], [2, 6], [3, 7],
];
const DC_FACE_EDGES = [
  [0, 5, 1, 4], [2, 7, 3, 6], [0, 9, 2, 8],
  [1, 11, 3, 10], [4, 10, 6, 8], [5, 11, 7, 9],
];
const DC_FACE_CORNERS = [
  [0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4],
  [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5],
];
const DC_CORNERS = [
  [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
  [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
];

function norm3F32(x, y, z) {
  const l = f(Math.sqrt(f(f(f(x * x) + f(y * y)) + f(z * z))));
  if (l > f(1e-8)) {
    const inv = f(1 / l);
    return [f(x * inv), f(y * inv), f(z * inv)];
  }
  return [0, 1, 0];
}

function solveSym3F32(a00, a01, a02, a11, a12, a22, b0, b1, b2) {
  const c00 = f(f(a11 * a22) - f(a12 * a12));
  const c01 = f(f(a02 * a12) - f(a01 * a22));
  const c02 = f(f(a01 * a12) - f(a02 * a11));
  const c11 = f(f(a00 * a22) - f(a02 * a02));
  const c12 = f(f(a01 * a02) - f(a00 * a12));
  const c22 = f(f(a00 * a11) - f(a01 * a01));
  const det = f(f(f(a00 * c00) + f(a01 * c01)) + f(a02 * c02));
  if (Math.abs(det) <= f(1e-12)) return [0, 0, 0];
  const inv = f(1 / det);
  return [
    f(f(f(f(c00 * b0) + f(c01 * b1)) + f(c02 * b2)) * inv),
    f(f(f(f(c01 * b0) + f(c11 * b1)) + f(c12 * b2)) * inv),
    f(f(f(f(c02 * b0) + f(c12 * b1)) + f(c22 * b2)) * inv),
  ];
}

function settleNormalsF32(verts, indices) {
  const vCount = (verts.length / VERTEX_STRIDE_FLOATS) | 0;
  const avg = new Float32Array(vCount * 3);
  for (let t = 0; t + 2 < indices.length; t += 3) {
    const ia = indices[t], ib = indices[t + 1], ic = indices[t + 2];
    const va = ia * VERTEX_STRIDE_FLOATS, vb = ib * VERTEX_STRIDE_FLOATS, vc = ic * VERTEX_STRIDE_FLOATS;
    const ax = verts[va], ay = verts[va + 1], az = verts[va + 2];
    const ux = f(verts[vb] - ax), uy = f(verts[vb + 1] - ay), uz = f(verts[vb + 2] - az);
    const vx = f(verts[vc] - ax), vy = f(verts[vc + 1] - ay), vz = f(verts[vc + 2] - az);
    const nx = f(f(uy * vz) - f(uz * vy));
    const ny = f(f(uz * vx) - f(ux * vz));
    const nz = f(f(ux * vy) - f(uy * vx));
    const oa = ia * 3, ob = ib * 3, oc = ic * 3;
    avg[oa] = f(avg[oa] + nx); avg[oa + 1] = f(avg[oa + 1] + ny); avg[oa + 2] = f(avg[oa + 2] + nz);
    avg[ob] = f(avg[ob] + nx); avg[ob + 1] = f(avg[ob + 1] + ny); avg[ob + 2] = f(avg[ob + 2] + nz);
    avg[oc] = f(avg[oc] + nx); avg[oc + 1] = f(avg[oc + 1] + ny); avg[oc + 2] = f(avg[oc + 2] + nz);
  }
  const C06 = f(0.6), C001 = f(0.01), C005 = f(0.05);
  for (let v = 0; v < vCount; v++) {
    const ao = v * 3;
    const an = norm3F32(avg[ao], avg[ao + 1], avg[ao + 2]);
    const vo = v * VERTEX_STRIDE_FLOATS;
    const dot = f(f(f(verts[vo + 3] * an[0]) + f(verts[vo + 4] * an[1])) + f(verts[vo + 5] * an[2]));
    if (!(dot >= C06)) {
      verts[vo + 3] = an[0]; verts[vo + 4] = an[1]; verts[vo + 5] = an[2];
    }
  }
  for (let round = 0; round < 12; round++) {
    let moved = false;
    for (let ti = 0; ti + 2 < indices.length; ti += 3) {
      const va = indices[ti] * VERTEX_STRIDE_FLOATS;
      const vb = indices[ti + 1] * VERTEX_STRIDE_FLOATS;
      const vc = indices[ti + 2] * VERTEX_STRIDE_FLOATS;
      const ux = f(verts[vb] - verts[va]), uy = f(verts[vb + 1] - verts[va + 1]), uz = f(verts[vb + 2] - verts[va + 2]);
      const vx = f(verts[vc] - verts[va]), vy = f(verts[vc + 1] - verts[va + 1]), vz = f(verts[vc + 2] - verts[va + 2]);
      const fx = f(f(uy * vz) - f(uz * vy)), fy = f(f(uz * vx) - f(ux * vz)), fz = f(f(ux * vy) - f(uy * vx));
      const fl = f(Math.sqrt(f(f(f(fx * fx) + f(fy * fy)) + f(fz * fz))));
      if (fl > 0) {
        const inv = f(1 / fl);
        const fnx = f(fx * inv), fny = f(fy * inv), fnz = f(fz * inv);
        for (const vo of [va, vb, vc]) {
          const d = f(f(f(verts[vo + 3] * fnx) + f(verts[vo + 4] * fny)) + f(verts[vo + 5] * fnz));
          if (d <= C001) {
            const k = f(C005 - d);
            const nn = norm3F32(f(verts[vo + 3] + f(fnx * k)), f(verts[vo + 4] + f(fny * k)), f(verts[vo + 5] + f(fnz * k)));
            verts[vo + 3] = nn[0]; verts[vo + 4] = nn[1]; verts[vo + 5] = nn[2];
            moved = true;
          }
        }
      }
    }
    if (!moved) break;
  }
}

function thinWallAtF32(evalSdf, cell, px, py, pz, nx, ny, nz) {
  const qx = f(px - f(nx * cell)), qy = f(py - f(ny * cell)), qz = f(pz - f(nz * cell));
  const beyond = evalSdf(qx, qy, qz);
  if (!(beyond > 0)) return Infinity;
  const h = f(cell * f(0.05));
  const gx = f(evalSdf(f(qx + h), qy, qz) - evalSdf(f(qx - h), qy, qz));
  const gy = f(evalSdf(qx, f(qy + h), qz) - evalSdf(qx, f(qy - h), qz));
  const gz = f(evalSdf(qx, qy, f(qz + h)) - evalSdf(qx, qy, f(qz - h)));
  const len = f(Math.sqrt(f(f(f(gx * gx) + f(gy * gy)) + f(gz * gz))));
  if (!(len > 0) || f(f(f(gx * nx) + f(gy * ny)) + f(gz * nz)) > f(f(-0.9) * len)) return Infinity;
  return Math.max(0, f(cell - f(f(beyond * f(2 * h)) / len)));
}

function unpackMesh(packedVerts, indices, backend) {
  const vertexCount = (packedVerts.length / VERTEX_STRIDE_FLOATS) | 0;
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
  const evalSdf = (px, py, pz) => {
    const x = f32(px), y = f32(py), z = f32(pz);
    return Math.max(sdf(x, y, z), f32(Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) - boundsHalf));
  };
  const gradEps = f32(f32(f32(2 * boundsHalf) / res) * f32(0.15));
  const normalAt = (x, y, z) => {
    const d0 = evalSdf(f32(x + gradEps), f32(y - gradEps), f32(z - gradEps));
    const d1 = evalSdf(f32(x - gradEps), f32(y - gradEps), f32(z + gradEps));
    const d2 = evalSdf(f32(x - gradEps), f32(y + gradEps), f32(z - gradEps));
    const d3 = evalSdf(f32(x + gradEps), f32(y + gradEps), f32(z + gradEps));
    return norm3F32(
      f32(f32(f32(d0 - d1) - d2) + d3),
      f32(f32(f32(-d0 - d1) + d2) + d3),
      f32(f32(f32(-d0 + d1) - d2) + d3),
    );
  };

  const n = res + 1;
  const nn = n * n;
  const total = n * nn;
  const step = f32(f32(2 * boundsHalf) / res);
  const invSpan = f32(0.5 / boundsHalf);
  const tiny = f32(step * f32(1e-5));

  const BRICK = 8;
  const bCnt = Math.ceil(res / BRICK);
  const brickActive = new Uint8Array(bCnt * bCnt * bCnt);
  const field = new Float32Array(total).fill(tiny);
  const sampled = new Uint8Array(total);
  const C15 = f32(1.5);

  for (let bz = 0; bz < bCnt; bz++) {
    const z0 = bz * BRICK, z1 = Math.min(res, z0 + BRICK);
    const cz = f32(f32(f32((z0 + z1) * 0.5) * step) - boundsHalf);
    const hz = f32(f32((z1 - z0) * 0.5) * step);
    for (let by = 0; by < bCnt; by++) {
      const y0 = by * BRICK, y1 = Math.min(res, y0 + BRICK);
      const cy = f32(f32(f32((y0 + y1) * 0.5) * step) - boundsHalf);
      const hy = f32(f32((y1 - y0) * 0.5) * step);
      for (let bx = 0; bx < bCnt; bx++) {
        const x0 = bx * BRICK, x1 = Math.min(res, x0 + BRICK);
        const cx = f32(f32(f32((x0 + x1) * 0.5) * step) - boundsHalf);
        const hx = f32(f32((x1 - x0) * 0.5) * step);
        const halfDiag = f32(Math.sqrt(f32(f32(f32(hx * hx) + f32(hy * hy)) + f32(hz * hz))));
        const dCenter = evalSdf(cx, cy, cz);
        if (Math.abs(dCenter) > f32(halfDiag + f32(step * C15))) continue;
        brickActive[(bz * bCnt + by) * bCnt + bx] = 1;

        for (let z = z0; z <= z1; z++) {
          const wz = f32(f32(z * step) - boundsHalf);
          const onZ = z === 0 || z === res;
          const zOff = z * nn;
          for (let y = y0; y <= y1; y++) {
            const wy = f32(f32(y * step) - boundsHalf);
            const onYZ = onZ || y === 0 || y === res;
            const yzOff = zOff + y * n;
            for (let x = x0; x <= x1; x++) {
              const idx = yzOff + x;
              if (sampled[idx]) continue;
              const wx = f32(f32(x * step) - boundsHalf);
              const d = evalSdf(wx, wy, wz);
              const onEdge = onYZ || x === 0 || x === res;
              field[idx] = d === 0 || (onEdge && d < tiny) ? tiny : d;
              sampled[idx] = 1;
            }
          }
        }
      }
    }
  }

  const cStrideY = res, cStrideZ = res * res;
  const cellVert = new Int32Array(res * res * res).fill(-1);
  const multiCellVerts = [];
  const verts = [];

  const lapH = f32(step * f32(0.35));
  const invLapH2 = f32(1 / f32(lapH * lapH));
  const aoStep = f32(boundsHalf * f32(0.12));
  const thickProbe = f32(boundsHalf * 0.25);
  const margin = f32(step * f32(0.02));
  const inner = f32(step - margin);
  const C008 = f32(0.08), C085 = f32(0.85), C035 = f32(0.35), C065 = f32(0.65), C055 = f32(0.55), C005 = f32(0.05);

  const parent = new Uint8Array(12);
  const findRoot = (a) => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    while (parent[a] !== r) { const p = parent[a]; parent[a] = r; a = p; }
    return r;
  };
  const unite = (a, b) => {
    const ra = findRoot(a), rb = findRoot(b);
    if (ra !== rb) parent[rb] = ra;
  };

  for (let bz = 0; bz < bCnt; bz++) {
    const z0B = bz * BRICK, z1B = Math.min(res, z0B + BRICK);
    for (let by = 0; by < bCnt; by++) {
      const y0B = by * BRICK, y1B = Math.min(res, y0B + BRICK);
      for (let bx = 0; bx < bCnt; bx++) {
        if (!brickActive[(bz * bCnt + by) * bCnt + bx]) continue;
        const x0B = bx * BRICK, x1B = Math.min(res, x0B + BRICK);
        for (let cz = z0B; cz < z1B; cz++) {
          const wz0 = f32(f32(cz * step) - boundsHalf);
          for (let cy = y0B; cy < y1B; cy++) {
            const wy0 = f32(f32(cy * step) - boundsHalf);
            for (let cx = x0B; cx < x1B; cx++) {
              const g = cx + cy * n + cz * nn;
              const fc = [
                field[g], field[g + 1], field[g + n], field[g + n + 1],
                field[g + nn], field[g + nn + 1], field[g + nn + n], field[g + nn + n + 1],
              ];
              let mask = 0;
              for (let b = 0; b < 8; b++) if (fc[b] < 0) mask |= (1 << b);
              if (mask === 0 || mask === 255) continue;

              const wx0 = f32(f32(cx * step) - boundsHalf);
              const activeEdges = new Uint8Array(12);
              for (let e = 0; e < 12; e++) {
                const a = DC_CUBE_EDGES[e][0], b = DC_CUBE_EDGES[e][1];
                activeEdges[e] = ((fc[a] < 0) !== (fc[b] < 0)) ? 1 : 0;
                parent[e] = e;
              }
              for (let face = 0; face < 6; face++) {
                const fe = DC_FACE_EDGES[face];
                const act = [];
                for (let k = 0; k < 4; k++) if (activeEdges[fe[k]]) act.push(k);
                if (act.length === 2) unite(fe[act[0]], fe[act[1]]);
                else if (act.length === 4) {
                  const fCorners = DC_FACE_CORNERS[face];
                  if (fc[fCorners[0]] < 0) { unite(fe[3], fe[0]); unite(fe[1], fe[2]); }
                  else { unite(fe[0], fe[1]); unite(fe[2], fe[3]); }
                }
              }

              const compRoots = [];
              const edgeComp = new Int8Array(12).fill(-1);
              for (let e = 0; e < 12; e++) {
                if (!activeEdges[e]) continue;
                const r = findRoot(e);
                let cid = compRoots.indexOf(r);
                if (cid < 0) { cid = compRoots.length; compRoots.push(r); }
                edgeComp[e] = cid;
              }

              const compVids = new Int32Array(compRoots.length);
              for (let ci = 0; ci < compRoots.length; ci++) {
                const pts = [], nrms = [];
                let mx = 0, my = 0, mz = 0;
                for (let e = 0; e < 12; e++) {
                  if (edgeComp[e] !== ci) continue;
                  const a = DC_CUBE_EDGES[e][0], b = DC_CUBE_EDGES[e][1];
                  const t = Math.max(0, Math.min(1, f32(fc[a] / f32(fc[a] - fc[b]))));
                  const oa = DC_CORNERS[a], ob = DC_CORNERS[b];
                  const px = f32(wx0 + f32(f32(oa[0] + f32(f32(ob[0] - oa[0]) * t)) * step));
                  const py = f32(wy0 + f32(f32(oa[1] + f32(f32(ob[1] - oa[1]) * t)) * step));
                  const pz = f32(wz0 + f32(f32(oa[2] + f32(f32(ob[2] - oa[2]) * t)) * step));
                  const en = normalAt(px, py, pz);
                  pts.push([px, py, pz]);
                  nrms.push(en);
                  mx = f32(mx + px); my = f32(my + py); mz = f32(mz + pz);
                }
                const cnt = pts.length;
                const invC = cnt > 0 ? f32(1 / cnt) : 0.5;
                mx = f32(mx * invC); my = f32(my * invC); mz = f32(mz * invC);

                const reg = f32(C008 * cnt);
                let a00 = reg, a01 = 0, a02 = 0, a11 = reg, a12 = 0, a22 = reg;
                let b0 = 0, b1 = 0, b2 = 0, minNdot = 1;
                for (let k = 0; k < cnt; k++) {
                  const nk = nrms[k];
                  const dx = f32(pts[k][0] - mx), dy = f32(pts[k][1] - my), dz = f32(pts[k][2] - mz);
                  const rhs = f32(f32(f32(nk[0] * dx) + f32(nk[1] * dy)) + f32(nk[2] * dz));
                  a00 = f32(a00 + f32(nk[0] * nk[0]));
                  a01 = f32(a01 + f32(nk[0] * nk[1]));
                  a02 = f32(a02 + f32(nk[0] * nk[2]));
                  a11 = f32(a11 + f32(nk[1] * nk[1]));
                  a12 = f32(a12 + f32(nk[1] * nk[2]));
                  a22 = f32(a22 + f32(nk[2] * nk[2]));
                  b0 = f32(b0 + f32(nk[0] * rhs));
                  b1 = f32(b1 + f32(nk[1] * rhs));
                  b2 = f32(b2 + f32(nk[2] * rhs));
                  if (k > 0) {
                    const d = f32(f32(f32(nk[0] * nrms[0][0]) + f32(nk[1] * nrms[0][1])) + f32(nk[2] * nrms[0][2]));
                    if (d < minNdot) minNdot = d;
                  }
                }
                const sol = solveSym3F32(a00, a01, a02, a11, a12, a22, b0, b1, b2);
                let px = clamp(f32(mx + sol[0]), f32(wx0 + margin), f32(wx0 + inner));
                let py = clamp(f32(my + sol[1]), f32(wy0 + margin), f32(wy0 + inner));
                let pz = clamp(f32(mz + sol[2]), f32(wz0 + margin), f32(wz0 + inner));

                if (compRoots.length === 1 && minNdot > C085) {
                  const d = evalSdf(px, py, pz);
                  const gn = normalAt(px, py, pz);
                  px = clamp(f32(px - f32(d * gn[0])), f32(wx0 + margin), f32(wx0 + inner));
                  py = clamp(f32(py - f32(d * gn[1])), f32(wy0 + margin), f32(wy0 + inner));
                  pz = clamp(f32(pz - f32(d * gn[2])), f32(wz0 + margin), f32(wz0 + inner));
                }

                const nrm = normalAt(px, py, pz);
                const f0 = evalSdf(px, py, pz);
                let lap = f32(evalSdf(f32(px + lapH), py, pz) + evalSdf(f32(px - lapH), py, pz));
                lap = f32(lap + evalSdf(px, f32(py + lapH), pz));
                lap = f32(lap + evalSdf(px, f32(py - lapH), pz));
                lap = f32(lap + evalSdf(px, py, f32(pz + lapH)));
                lap = f32(lap + evalSdf(px, py, f32(pz - lapH)));
                lap = f32(f32(lap - f32(6 * f0)) * invLapH2);
                const rawCurv = f32(f32(0.5 * lap) * f32(boundsHalf * C035));
                const curv = clamp(f32(rawCurv / f32(1 + f32(Math.abs(rawCurv) * 0.5))), 0, 1);

                let occ = 0, weight = 1;
                for (let tap = 1; tap <= 6; tap++) {
                  const dist = f32(aoStep * tap);
                  const sd = evalSdf(f32(px + f32(nrm[0] * dist)), f32(py + f32(nrm[1] * dist)), f32(pz + f32(nrm[2] * dist)));
                  occ = f32(occ + f32(f32(Math.max(0, f32(dist - sd)) / dist) * weight));
                  weight = f32(weight * C065);
                }
                const cavityAO = clamp(f32(1 - f32(occ * C055)), C005, 1);
                const innerD = evalSdf(f32(px - f32(nrm[0] * thickProbe)), f32(py - f32(nrm[1] * thickProbe)), f32(pz - f32(nrm[2] * thickProbe)));
                const thickness = clamp(f32(-innerD / thickProbe), C005, 1);

                const ax = Math.abs(nrm[0]), ay = Math.abs(nrm[1]), az = Math.abs(nrm[2]);
                const alongX = ax >= ay && ax >= az;
                const alongY = !alongX && ay >= ax && ay >= az;
                const u = f32(f32((alongX ? pz : px) * invSpan) + 0.5);
                const v = f32(f32((alongY ? pz : py) * invSpan) + 0.5);

                compVids[ci] = verts.length / VERTEX_STRIDE_FLOATS;
                verts.push(px, py, pz, nrm[0], nrm[1], nrm[2], u, v, curv, cavityAO, 0, thickness);
              }

              const cidx = cz * cStrideZ + cy * cStrideY + cx;
              if (compRoots.length === 1) {
                cellVert[cidx] = compVids[0];
              } else {
                const map12 = new Int32Array(12).fill(-1);
                for (let e = 0; e < 12; e++) if (edgeComp[e] >= 0) map12[e] = compVids[edgeComp[e]];
                const mIdx = multiCellVerts.length;
                multiCellVerts.push(map12);
                cellVert[cidx] = -(mIdx + 2);
              }
            }
          }
        }
      }
    }
  }

  const getVert = (cx, cy, cz, le) => {
    const code = cellVert[cz * cStrideZ + cy * cStrideY + cx];
    if (code >= 0) return code;
    if (code === -1) return -1;
    return multiCellVerts[-(code + 2)][le];
  };

  const vertsArr = new Float32Array(verts);
  const idxList = [];
  const emitQuad = (a, b, c, d) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    const oa = a * VERTEX_STRIDE_FLOATS, ob = b * VERTEX_STRIDE_FLOATS, oc = c * VERTEX_STRIDE_FLOATS, od = d * VERTEX_STRIDE_FLOATS;
    const dxAC = f32(vertsArr[oa] - vertsArr[oc]), dyAC = f32(vertsArr[oa + 1] - vertsArr[oc + 1]), dzAC = f32(vertsArr[oa + 2] - vertsArr[oc + 2]);
    const dAC = f32(f32(f32(dxAC * dxAC) + f32(dyAC * dyAC)) + f32(dzAC * dzAC));
    const dxBD = f32(vertsArr[ob] - vertsArr[od]), dyBD = f32(vertsArr[ob + 1] - vertsArr[od + 1]), dzBD = f32(vertsArr[ob + 2] - vertsArr[od + 2]);
    const dBD = f32(f32(f32(dxBD * dxBD) + f32(dyBD * dyBD)) + f32(dzBD * dzBD));
    if (dAC <= dBD) idxList.push(a, b, c, a, c, d);
    else idxList.push(a, b, d, b, c, d);
  };

  for (let iz = 1; iz < res; iz++) {
    for (let iy = 1; iy < res; iy++) {
      for (let ix = 0; ix < res; ix++) {
        const g0 = iz * nn + iy * n + ix;
        if (!sampled[g0] || !sampled[g0 + 1]) continue;
        const v0 = field[g0], v1 = field[g0 + 1];
        if ((v0 < 0) === (v1 < 0)) continue;
        const c00 = getVert(ix, iy - 1, iz - 1, 3), c10 = getVert(ix, iy, iz - 1, 2);
        const c11 = getVert(ix, iy, iz, 0), c01 = getVert(ix, iy - 1, iz, 1);
        if (v0 < 0) emitQuad(c00, c10, c11, c01); else emitQuad(c00, c01, c11, c10);
      }
    }
  }
  for (let iz = 1; iz < res; iz++) {
    for (let iy = 0; iy < res; iy++) {
      for (let ix = 1; ix < res; ix++) {
        const g0 = iz * nn + iy * n + ix;
        if (!sampled[g0] || !sampled[g0 + n]) continue;
        const v0 = field[g0], v1 = field[g0 + n];
        if ((v0 < 0) === (v1 < 0)) continue;
        const c00 = getVert(ix - 1, iy, iz - 1, 7), c01 = getVert(ix - 1, iy, iz, 5);
        const c11 = getVert(ix, iy, iz, 4), c10 = getVert(ix, iy, iz - 1, 6);
        if (v0 < 0) emitQuad(c00, c01, c11, c10); else emitQuad(c00, c10, c11, c01);
      }
    }
  }
  for (let iz = 0; iz < res; iz++) {
    for (let iy = 1; iy < res; iy++) {
      for (let ix = 1; ix < res; ix++) {
        const g0 = iz * nn + iy * n + ix;
        if (!sampled[g0] || !sampled[g0 + nn]) continue;
        const v0 = field[g0], v1 = field[g0 + nn];
        if ((v0 < 0) === (v1 < 0)) continue;
        const c00 = getVert(ix - 1, iy - 1, iz, 11), c10 = getVert(ix, iy - 1, iz, 10);
        const c11 = getVert(ix, iy, iz, 8), c01 = getVert(ix - 1, iy, iz, 9);
        if (v0 < 0) emitQuad(c00, c10, c11, c01); else emitQuad(c00, c01, c11, c10);
      }
    }
  }

  const indices = new Uint32Array(idxList);
  if (indices.length === 0) return { vertices: vertsArr, indices, thinWallMedian: Infinity };

  settleNormalsF32(vertsArr, indices);

  const vCount = (vertsArr.length / VERTEX_STRIDE_FLOATS) | 0;
  const thinWalls = [];
  for (let v = 0; v < vCount; v++) {
    const vo = v * VERTEX_STRIDE_FLOATS;
    const tw = thinWallAtF32(evalSdf, step, vertsArr[vo], vertsArr[vo + 1], vertsArr[vo + 2], vertsArr[vo + 3], vertsArr[vo + 4], vertsArr[vo + 5]);
    if (Number.isFinite(tw)) thinWalls.push(tw);
  }
  let thinWallMedian = Infinity;
  if (thinWalls.length > 0) {
    thinWalls.sort((a, b) => a - b);
    thinWallMedian = thinWalls[thinWalls.length >> 1];
  }

  return { vertices: vertsArr, indices, thinWallMedian };
}

const SDF_WASM_OPTS = new Set(['resolution', 'boundsHalf', 'forceJs']);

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
  let vertices, indices, thinWallMedian;
  if (api) {
    stage(api, api.reserve_ops(packed.length), packed, packed.length, 'buildSdfMeshWasm');
    const count = api.sdf_grid_mesh(resolution, boundsHalf, ops.length);
    vertices = new Float32Array(api.memory.buffer, api.get_verts_ptr(), count * VERTEX_STRIDE_FLOATS).slice();
    indices = new Uint32Array(api.memory.buffer, api.get_indices_ptr(), count ? api.get_index_count() : 0).slice();
    thinWallMedian = api.get_thin_wall_median();
  } else {
    const sdf = sdfFromOps(ops);
    ({ vertices, indices, thinWallMedian } = buildSdfMeshJs(sdf, resolution, boundsHalf));
  }
  if (indices.length === 0) {
    throw new RangeError('SDF surface is empty within the given bounds');
  }

  const mesh = unpackMesh(vertices, indices, api ? 'wasm' : 'js');
  const { bounds } = mesh;
  const cell = (2 * boundsHalf) / resolution;
  if (Math.max(...bounds.max, ...bounds.min.map((v) => -v)) > boundsHalf - cell * 0.03) {
    warnOnce(`buildSdfMeshWasm: the shape reaches boundsHalf ${boundsHalf} and is cut flat there; use a larger boundsHalf to keep it whole.`);
  }
  if (Number.isFinite(thinWallMedian)) {
    warnThinWalls('buildSdfMeshWasm', [thinWallMedian], cell, resolution);
  }
  return mesh;
}

// ============================================================================
// 3. Roberts (2019) Improved Bridson + Prefix-Sum Mask CDF + Variable Density Scatter
// ============================================================================

function sinCosF32(angle) {
  const INV_TWO_PI = f(0.15915494);
  const TWO_PI = f(Math.PI * 2);
  const PI = f(Math.PI);
  const HALF_PI = f(Math.PI * 0.5);
  let x = f(angle - f(Math.floor(f(angle * INV_TWO_PI)) * TWO_PI));
  if (x > PI) x = f(x - TWO_PI);
  const signCos = Math.abs(x) > HALF_PI ? -1 : 1;
  if (x > HALF_PI) x = f(PI - x);
  else if (x < -HALF_PI) x = f(-PI - x);
  const x2 = f(x * x);
  const s = f(x * f(1 + f(x2 * f(f(-0.16666667) + f(x2 * f(f(0.008333334) + f(x2 * f(f(-0.0001984127) + f(x2 * f(2.755732e-6))))))))));
  const c = f(signCos * f(1 + f(x2 * f(f(-0.5) + f(x2 * f(f(0.041666668) + f(x2 * f(f(-0.0013888889) + f(x2 * f(2.4801587e-5))))))))));
  return [s, c];
}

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

const MAX_SCATTER_WASM = 262144;

function poissonScatterJs(countMax, minDist, worldSize, seed, mask, maskSide, minH, maxH, maxSlope, density, densitySide, evenSpread = false) {
  const half = f(worldSize * 0.5);
  const useMask = Boolean(mask && maskSide >= 2);
  const useDensity = Boolean(density && densitySide >= 2);
  const C_EPS = f(1e-6);
  const C_DMIN = f(0.0625);

  const passesMask = (x, z) => {
    if (useDensity) {
      const d = sampleGrid(density, densitySide, worldSize, x, z);
      if (!(d > C_EPS)) return false;
    }
    if (!useMask) return true;
    const h = sampleGrid(mask, maskSide, worldSize, x, z);
    return h >= minH && h <= maxH && (maxSlope < 0 || sampleGridSlope(mask, maskSide, worldSize, x, z) <= maxSlope);
  };

  // Prefix-sum mask / density CDF for O(log N) island seeding & usable-area estimation
  const cdfSide = useMask ? Math.min(maskSide - 1, 128) : (useDensity ? Math.min(densitySide - 1, 128) : 0);
  const cdfPrefix = [];
  const cdfCells = [];
  let cdfTotal = f(0);
  let effAreaSum = f(0);
  if (cdfSide > 0) {
    const cellW = f(worldSize / cdfSide);
    for (let rz = 0; rz < cdfSide; rz++) {
      const cz = f(f(f(rz + 0.5) * cellW) - half);
      for (let rx = 0; rx < cdfSide; rx++) {
        const cx = f(f(f(rx + 0.5) * cellW) - half);
        const w = passesMask(cx, cz)
          ? (useDensity ? clamp(sampleGrid(density, densitySide, worldSize, cx, cz), 0, 1) : 1)
          : 0;
        if (w > 0) {
          cdfTotal = f(cdfTotal + w);
          cdfPrefix.push(cdfTotal);
          cdfCells.push((rz << 16) | rx);
          effAreaSum = f(effAreaSum + (useDensity ? Math.max(w, C_DMIN) : 1));
        }
      }
    }
  }

  const worldArea = f(worldSize * worldSize);
  const areaEff = cdfSide > 0
    ? f(worldArea * f(effAreaSum / f(cdfSide * cdfSide)))
    : worldArea;
  let baseMinDist = minDist;
  if (evenSpread && areaEff > 0) {
    const targetR = f(Math.sqrt(f(f(f(0.55) * areaEff) / f(countMax))));
    if (targetR > baseMinDist) baseMinDist = targetR;
  }
  const genCap = evenSpread
    ? (countMax <= MAX_SCATTER_WASM
      ? Math.min(MAX_SCATTER_WASM, Math.max(countMax * 3, countMax + 128))
      : Math.max(countMax * 3, countMax + 128))
    : countMax;

  const idealCell = f(baseMinDist / f(Math.SQRT2));
  const gw = clamp(Math.ceil(f(worldSize / idealCell)), 1, 512);
  const invCell = f(1 / f(worldSize / gw));
  const maxRadiusScale = useDensity ? 4 : 1;
  const searchRad = clamp(Math.ceil(f(f(baseMinDist * maxRadiusScale) * invCell)), 1, 8);
  const cellOf = (v) => clamp(Math.trunc(f(f(v + half) * invCell)), 0, gw - 1);

  const head = new Int32Array(gw * gw).fill(-1);
  const next = [];
  const points = [];
  const active = [];
  const rng = createPRNG(seed);
  const random = () => f(rng.next());

  const localMinDist = (x, z) => {
    if (!useDensity) return baseMinDist;
    const d = clamp(sampleGrid(density, densitySide, worldSize, x, z), 0, 1);
    if (d <= C_EPS) return Infinity;
    return f(baseMinDist / f(Math.sqrt(Math.max(d, C_DMIN))));
  };

  const isClear = (x, z, effR) => {
    const effSq = f(effR * effR);
    const gx = cellOf(x), gz = cellOf(z);
    const rad = useDensity ? clamp(Math.ceil(f(effR * invCell)), 1, searchRad) : searchRad;
    for (let cz = Math.max(0, gz - rad); cz <= Math.min(gw - 1, gz + rad); cz++) {
      for (let cx = Math.max(0, gx - rad); cx <= Math.min(gw - 1, gx + rad); cx++) {
        for (let p = head[cz * gw + cx]; p >= 0; p = next[p]) {
          const dx = f(points[p * 2] - x), dz = f(points[p * 2 + 1] - z);
          if (f(f(dx * dx) + f(dz * dz)) < effSq) return false;
        }
      }
    }
    return true;
  };

  const insert = (x, z) => {
    const id = next.length;
    const cell = cellOf(z) * gw + cellOf(x);
    points.push(x, z);
    next.push(head[cell]);
    head[cell] = id;
    active.push(id);
  };

  const maxSeeds = useMask || useDensity ? 32 : (evenSpread ? 8 : 4);
  const K_TRIES = 28;
  const TAU = f(Math.PI * 2);
  const dTheta = f(TAU / K_TRIES);
  const C_R0 = f(1.0002), C_R1 = f(0.04);

  for (let start = 0; start < maxSeeds && next.length < genCap; start++) {
    let seeded = false;
    for (let attempt = 0; attempt < 64; attempt++) {
      let x, z;
      if (cdfCells.length > 0 && attempt < 48) {
        const u = f(random() * cdfTotal);
        let lo = 0, hi = cdfPrefix.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (cdfPrefix[mid] < u) lo = mid + 1; else hi = mid;
        }
        const packed = cdfCells[lo];
        const rx = packed & 0xffff, rz = packed >>> 16;
        const cw = f(worldSize / cdfSide);
        x = clamp(f(f(f(rx + random()) * cw) - half), -half, half);
        z = clamp(f(f(f(rz + random()) * cw) - half), -half, half);
      } else {
        x = f(f(random() - 0.5) * worldSize);
        z = f(f(random() - 0.5) * worldSize);
      }
      if (passesMask(x, z)) {
        const effR = localMinDist(x, z);
        if (Number.isFinite(effR) && isClear(x, z, effR)) {
          insert(x, z);
          seeded = true;
          break;
        }
      }
    }
    if (!seeded) continue;

    while (active.length > 0 && next.length < genCap) {
      const slot = Math.min(active.length - 1, Math.trunc(f(random() * active.length)));
      const bx = points[active[slot] * 2];
      const bz = points[active[slot] * 2 + 1];
      const baseR = useDensity ? Math.min(localMinDist(bx, bz), f(baseMinDist * 4)) : baseMinDist;
      const theta0 = f(random() * TAU);
      let accepted = false;

      for (let k = 0; k < K_TRIES && next.length < genCap; k++) {
        const theta = f(theta0 + f(k * dTheta));
        const [s, c] = sinCosF32(theta);
        const rad = f(baseR * f(C_R0 + f(C_R1 * random())));
        const cx = f(bx + f(rad * c));
        const cz = f(bz + f(rad * s));
        if (cx < -half || cx > half || cz < -half || cz > half) continue;
        if (passesMask(cx, cz)) {
          const effR = localMinDist(cx, cz);
          const checkR = Math.max(effR, baseMinDist);
          if (Number.isFinite(effR) && isClear(cx, cz, checkR)) {
            insert(cx, cz);
            accepted = true;
          }
        }
      }
      if (!accepted) {
        active[slot] = active[active.length - 1];
        active.pop();
      }
    }
  }

  const n = next.length;
  let truncated = false;
  if (evenSpread && n > countMax) {
    for (let i = 0; i < countMax; i++) {
      const j = i + Math.min(n - i - 1, Math.trunc(f(random() * (n - i))));
      if (j !== i) {
        const tx = points[i * 2], tz = points[i * 2 + 1];
        points[i * 2] = points[j * 2]; points[i * 2 + 1] = points[j * 2 + 1];
        points[j * 2] = tx; points[j * 2 + 1] = tz;
      }
    }
    points.length = countMax * 2;
  } else if (!evenSpread) {
    truncated = active.length > 0 && n >= countMax && f(f(0.62) * areaEff) > f(f(countMax) * f(minDist * minDist));
  }
  return { points: new Float32Array(points), truncated };
}

const SCATTER_OPTS = new Set([
  'countMax', 'minDist', 'worldSize', 'seed', 'mask', 'maskSide',
  'minHeight', 'maxHeight', 'maxSlope', 'density', 'densitySide', 'densityFn', 'evenSpread', 'forceJs',
]);

export function poissonScatterWasm(opts = {}) {
  validateOpts('poissonScatterWasm', opts, SCATTER_OPTS, {}, ['minHeight', 'maxHeight', 'maxSlope']);
  const o = opts ?? {};
  const { countMax = 256, seed = 42, mask = null, densityFn = null, evenSpread = false, forceJs = false } = o;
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
    if (!Number.isInteger(maskSide) || maskSide < 2 || maskSide > MAX_GRID) {
      throw new RangeError(`poissonScatterWasm: mask must be a square list of heights, 2 x 2 to ${MAX_GRID} x ${MAX_GRID}, got ${mask.length} values`);
    }
    checkHeights('poissonScatterWasm: the mask', mask, maskSide);
  } else {
    const idle = ['maskSide', 'minHeight', 'maxHeight', 'maxSlope'].find((k) => o[k] != null);
    if (idle) throw new TypeError(`poissonScatterWasm: ${idle} needs a mask, the heights it is checked against`);
  }

  let density = o.density ?? null;
  let densitySide = o.densitySide ?? (density ? Math.sqrt(density.length) : 0);
  if (densityFn) {
    if (typeof densityFn !== 'function') throw new TypeError('poissonScatterWasm: densityFn must be a function (x, z) => number');
    densitySide = o.densitySide ?? (maskSide >= 2 ? maskSide : 64);
    if (!Number.isInteger(densitySide) || densitySide < 2 || densitySide > MAX_GRID) {
      throw new RangeError(`poissonScatterWasm: densitySide must be an integer in 2..${MAX_GRID}`);
    }
    density = new Float32Array(densitySide * densitySide);
    const half = worldSize * 0.5;
    for (let r = 0; r < densitySide; r++) {
      const z = (r / (densitySide - 1)) * worldSize - half;
      for (let c = 0; c < densitySide; c++) {
        const x = (c / (densitySide - 1)) * worldSize - half;
        const v = Number(densityFn(x, z));
        density[r * densitySide + c] = Number.isFinite(v) ? clamp(v, 0, 1) : 0;
      }
    }
  } else if (density) {
    if (!Number.isInteger(densitySide) || densitySide < 2 || densitySide > MAX_GRID || density.length !== densitySide * densitySide) {
      throw new RangeError(`poissonScatterWasm: density must be a square grid 2 x 2 to ${MAX_GRID} x ${MAX_GRID}`);
    }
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

  const rawApi = forceJs || countMax > MAX_SCATTER_WASM ? null : loadedKernels.spatial;
  const api = rawApi && (!evenSpread || typeof rawApi.set_even_spread === 'function') ? rawApi : null;
  let points;
  let truncated = false;
  if (api) {
    if (mask) stage(api, api.reserve_scatter_mask(maskSide), mask, maskSide * maskSide, 'poissonScatterWasm');
    api.set_scatter_filter(mask ? maskSide : 0, minH, maxH, maxSlope);
    if (density) {
      stage(api, api.reserve_density_grid(densitySide), density, densitySide * densitySide, 'poissonScatterWasm');
      api.set_density_grid(densitySide);
    } else {
      api.set_density_grid(0);
    }
    if (typeof api.set_even_spread === 'function') api.set_even_spread(evenSpread ? 1 : 0);
    const count = api.poisson_scatter(countMax, minDist, worldSize, seedToU32(seed));
    points = new Float32Array(api.memory.buffer, api.get_scatter_ptr(), count * 2).slice();
    truncated = !evenSpread && typeof api.get_scatter_truncated === 'function' && api.get_scatter_truncated() === 1;
  } else {
    const grid = mask && !(mask instanceof Float32Array) ? Float32Array.from(mask) : mask;
    const dens = density && !(density instanceof Float32Array) ? Float32Array.from(density) : density;
    const res = poissonScatterJs(countMax, minDist, worldSize, seed, grid, maskSide, minH, maxH, maxSlope, dens, densitySide, Boolean(evenSpread));
    points = res.points;
    truncated = res.truncated;
  }
  if (!evenSpread && truncated) {
    warnOnce('poissonScatterWasm: countMax stopped scatter early before filling the area, clustering points near the start; pass { evenSpread: true } to thin evenly across the whole area.');
  }
  return { points, count: points.length / 2, backend: api ? 'wasm' : 'js' };
}

// ============================================================================
// 4. Cluster LOD DAG Builder (`crates/gelatin-meshlet`, Phase 1.5 P-14 Crusher!)
// ============================================================================

const MESHLET_DAG_OPTS = /* @__PURE__ */ new Set(['maxVerts', 'maxTris', 'coneWeight', 'attrWeight', 'targetReduction', 'lockedVerts', 'forceJs', 'signal', 'timeoutMs', 'priority', 'pool']);

function extractMeshInputs(meshOrInputs, caller) {
  const src = meshOrInputs ?? {};
  const positions = src.positions instanceof Float32Array ? src.positions : new Float32Array(src.positions ?? []);
  const indices = src.indices instanceof Uint32Array ? src.indices : new Uint32Array(src.indices ?? []);
  if (positions.length < 9 || positions.length % 3 !== 0) {
    throw new RangeError(`${caller}: positions must have >= 3 vertices (multiple of 3 floats)`);
  }
  if (indices.length < 3 || indices.length % 3 !== 0) {
    throw new RangeError(`${caller}: indices must be a non-empty multiple of 3`);
  }
  const vCount = (positions.length / 3) | 0;
  for (let i = 0; i < indices.length; i++) {
    if (indices[i] >= vCount) {
      throw new RangeError(`${caller}: index[${i}] = ${indices[i]} is out of range for ${vCount} vertices`);
    }
  }
  const normals = src.normals ? (src.normals instanceof Float32Array ? src.normals : new Float32Array(src.normals)) : null;
  const uvs = src.uvs ? (src.uvs instanceof Float32Array ? src.uvs : new Float32Array(src.uvs)) : null;
  return { positions, normals, uvs, indices };
}

function runMeshletDagWasmOnly(meshOrInputs, opts = {}) {
  validateOpts('buildMeshletDagWasm', opts, MESHLET_DAG_OPTS);
  const api = opts.forceJs ? null : loadedKernels.meshlet;
  if (!api) return null;
  const { positions, normals, uvs, indices } = extractMeshInputs(meshOrInputs, 'buildMeshletDagWasm');
  const maxVerts = Math.max(16, Math.min(64, opts.maxVerts ?? 64));
  const maxTris = Math.max(16, Math.min(124, opts.maxTris ?? 124));
  const coneWeight = opts.coneWeight ?? 0.5;
  const attrWeight = opts.attrWeight ?? 0.5;
  const targetReduction = Math.max(0.25, Math.min(0.75, opts.targetReduction ?? 0.5));

  const vCount = (positions.length / 3) >>> 0;
  const iCount = indices.length >>> 0;
  const hasExactLens =
    typeof api.get_quant_verts_len === 'function' &&
    typeof api.get_meshlet_verts_len === 'function' &&
    typeof api.get_meshlet_tris_len === 'function' &&
    typeof api.get_bvh_nodes_len === 'function';
  if (!hasExactLens && (vCount > MAX_F32_EXACT_INT || iCount > MAX_F32_EXACT_INT)) {
    throw new RangeError(
      `buildMeshletDagWasm: input (${vCount} verts, ${iCount} indices) exceeds exact f32 header limit (${MAX_F32_EXACT_INT}) on a kernel without u32 length getters`,
    );
  }
  stage(api, api.reserve_positions(positions.length), positions, positions.length, 'buildMeshletDagWasm');
  if (normals && normals.length >= positions.length) {
    stage(api, api.reserve_normals(positions.length), normals, positions.length, 'buildMeshletDagWasm');
  } else {
    api.reserve_normals(0);
  }
  if (uvs && uvs.length >= vCount * 2) {
    stage(api, api.reserve_uvs(vCount * 2), uvs, vCount * 2, 'buildMeshletDagWasm');
  } else {
    api.reserve_uvs(0);
  }
  stageU32(api, api.reserve_indices(iCount), indices, iCount, 'buildMeshletDagWasm');
  if (typeof api.reserve_locked_verts === 'function') {
    const lv = opts.lockedVerts !== undefined ? opts.lockedVerts : (meshOrInputs?.lockedVerts ?? null);
    if (lv && lv.length >= vCount) {
      const ptr = api.reserve_locked_verts(vCount);
      if (!ptr) throw new RangeError(`buildMeshletDagWasm: lockedVerts of ${vCount} exceeds WASM limit`);
      const u8 = lv instanceof Uint8Array ? (lv.length === vCount ? lv : lv.subarray(0, vCount)) : Uint8Array.from({ length: vCount }, (_, i) => (lv[i] ? 1 : 0));
      new Uint8Array(api.memory.buffer, ptr, vCount).set(u8);
    } else {
      api.reserve_locked_verts(0);
    }
  }

  api.set_target_reduction?.(targetReduction);
  const clusterCount = api.build_meshlet_dag(vCount, iCount, maxVerts, maxTris, coneWeight, attrWeight) >>> 0;
  if (!clusterCount) throw new RangeError('buildMeshletDagWasm: mesh produced 0 clusters');

  const mem = api.memory.buffer;
  const header = new Float32Array(mem, api.get_header_ptr(), 16).slice();
  // Read exact u32 output lengths directly from the kernel so counts > 2^24 never suffer f32 rounding.
  const qVertWords = hasExactLens ? (api.get_quant_verts_len() >>> 0) : ((header[7] >>> 0) * 4);
  const mVertCount = hasExactLens ? (api.get_meshlet_verts_len() >>> 0) : (header[8] >>> 0);
  const mTriCount = hasExactLens ? (api.get_meshlet_tris_len() >>> 0) : (header[9] >>> 0);
  const bvhWords = hasExactLens ? (api.get_bvh_nodes_len() >>> 0) : ((header[6] >>> 0) * MESHLET_BVH_WORDS);

  const quantVerts = new Uint32Array(mem, api.get_quant_verts_ptr(), qVertWords).slice();
  const meshletVerts = new Uint32Array(mem, api.get_meshlet_verts_ptr(), mVertCount).slice();
  const meshletTris = new Uint32Array(mem, api.get_meshlet_tris_ptr(), mTriCount).slice();
  const descriptors = new Uint32Array(mem, api.get_descriptors_ptr(), clusterCount * MESHLET_DESC_WORDS).slice();
  const lodSpheres = (typeof api.get_lod_spheres_ptr === 'function' && typeof api.get_lod_spheres_len === 'function')
    ? (() => {
        const len = api.get_lod_spheres_len() >>> 0;
        return len === clusterCount * 4 ? new Float32Array(mem, api.get_lod_spheres_ptr(), len).slice() : null;
      })()
    : null;
  const bvhNodes = new Uint32Array(mem, api.get_bvh_nodes_ptr(), bvhWords).slice();

  return formatMeshletDagResult(header, quantVerts, meshletVerts, meshletTris, descriptors, bvhNodes, 'wasm', lodSpheres);
}

/**
 * Build a `clusterlod`-style Cluster LOD DAG + 8-way Group BVH + quantized 16 B/vert & u8x3 tris
 * using `#![no_std]` SIMD128 `gelatin-meshlet` WASM (or pure-JS fallback).
 */
export function buildMeshletDagWasm(meshOrInputs, opts = {}) {
  const wasmRes = runMeshletDagWasmOnly(meshOrInputs, opts);
  if (wasmRes) return wasmRes;
  const { positions, normals, uvs, indices } = extractMeshInputs(meshOrInputs, 'buildMeshletDagWasm');
  const maxVerts = Math.max(16, Math.min(64, opts.maxVerts ?? 64));
  const maxTris = Math.max(16, Math.min(124, opts.maxTris ?? 124));
  const coneWeight = opts.coneWeight ?? 0.5;
  const attrWeight = opts.attrWeight ?? 0.5;
  const targetReduction = Math.max(0.25, Math.min(0.75, opts.targetReduction ?? 0.5));
  const lockedVerts = opts.lockedVerts !== undefined ? opts.lockedVerts : (meshOrInputs?.lockedVerts ?? null);
  return buildMeshletDagJs(positions, normals, uvs, indices, { maxVerts, maxTris, coneWeight, attrWeight, targetReduction, lockedVerts });
}

function runSurfaceDerivativesWasm(positions, normals, indices, existingAttrs, overwriteExisting) {
  const api = loadedKernels.meshlet;
  if (!api) return null;
  const pos = positions instanceof Float32Array ? positions : new Float32Array(positions);
  const idx = indices instanceof Uint32Array ? indices : new Uint32Array(indices);
  const vCount = (pos.length / 3) | 0;
  const iCount = idx.length;
  if (vCount === 0 || iCount < 3) return new Float32Array(vCount * 4);

  stage(api, api.reserve_positions(pos.length), pos, pos.length, 'computeSurfaceDerivativesWasm');
  if (normals && normals.length >= pos.length) {
    const nrm = normals instanceof Float32Array ? normals : new Float32Array(normals);
    stage(api, api.reserve_normals(pos.length), nrm, pos.length, 'computeSurfaceDerivativesWasm');
  } else {
    api.reserve_normals(0);
  }
  stageU32(api, api.reserve_indices(iCount), idx, iCount, 'computeSurfaceDerivativesWasm');
  if (existingAttrs && existingAttrs.length >= vCount * 4) {
    const ex = existingAttrs instanceof Float32Array ? existingAttrs : new Float32Array(existingAttrs);
    stage(api, api.reserve_existing_attrs(vCount * 4), ex, vCount * 4, 'computeSurfaceDerivativesWasm');
  } else {
    api.reserve_existing_attrs(0);
  }

  const written = api.compute_surface_derivatives(vCount, iCount, overwriteExisting ? 1 : 0);
  if (!written) return null;
  return new Float32Array(api.memory.buffer, api.get_surface_derivatives_ptr(), vCount * 4).slice();
}

const SURFACE_DERIVATIVES_WASM_OPTS = /* @__PURE__ */ new Set(['overwriteExisting', 'forceJs']);

/**
 * Compute automatic curvature & cavity AO attributes using `#![no_std]` `gelatin-meshlet` WASM
 * (with automatic pure-JS fallback when WASM is absent or `{ forceJs: true }` is passed).
 */
export function computeSurfaceDerivativesWasm(meshOrInputs, opts = {}) {
  validateOpts('computeSurfaceDerivativesWasm', opts, SURFACE_DERIVATIVES_WASM_OPTS);
  const { positions, normals, indices } = extractMeshInputs(meshOrInputs, 'computeSurfaceDerivativesWasm');
  const existingAttrs = meshOrInputs?.attributes ?? null;
  const overwriteExisting = opts.overwriteExisting === true;
  if (!opts.forceJs && loadedKernels.meshlet) {
    const attributes = runSurfaceDerivativesWasm(positions, normals, indices, existingAttrs, overwriteExisting);
    if (attributes) return { attributes, backend: 'wasm' };
  }
  const attributes = computeSurfaceDerivatives(positions, normals, indices, existingAttrs, {
    overwriteExisting,
    forceJs: true,
  });
  return { attributes, backend: 'js' };
}

/**
 * Build a Cluster LOD DAG off-thread using the persistent cancellable Transferable worker pool
 * (`getSharedMeshletWorkerPool`) + compiled `gelatin-meshlet` `WebAssembly.Module`, with
 * `AbortSignal` cancellation, per-task timeout, priority queuing, and clean inline fallback on
 * SSR / Node / strict CSP.
 */
export async function buildMeshletDagWorker(meshOrInputs, opts = {}) {
  validateOpts('buildMeshletDagWorker', opts, MESHLET_DAG_OPTS);
  const { signal = null, timeoutMs = 60_000, priority = 0, pool = null } = opts ?? {};
  if (signal?.aborted) {
    const err = typeof DOMException === 'function'
      ? new DOMException(signal.reason ? String(signal.reason) : 'Meshlet build aborted.', 'AbortError')
      : Object.assign(new Error('Meshlet build aborted.'), { name: 'AbortError' });
    throw err;
  }

  const { positions, normals, uvs, indices } = extractMeshInputs(meshOrInputs, 'buildMeshletDagWorker');
  const maxVerts = Math.max(16, Math.min(64, opts.maxVerts ?? 64));
  const maxTris = Math.max(16, Math.min(124, opts.maxTris ?? 124));
  const coneWeight = opts.coneWeight ?? 0.5;
  const attrWeight = opts.attrWeight ?? 0.5;
  const targetReduction = Math.max(0.25, Math.min(0.75, opts.targetReduction ?? 0.5));
  const lockedVerts = opts.lockedVerts !== undefined ? opts.lockedVerts : (meshOrInputs?.lockedVerts ?? null);
  const buildOpts = { maxVerts, maxTris, coneWeight, attrWeight, targetReduction, lockedVerts, forceJs: Boolean(opts.forceJs) };

  if (!opts.forceJs && !loadedKernels.meshlet) {
    await loadMeshletWasm().catch((err) => {
      if (err instanceof RangeError && /ABI mismatch/i.test(err.message)) throw err;
      warnOnce(`buildMeshletDagWorker: meshlet WASM failed to load (${err?.message ?? err}); falling back to pure-JS.`);
      return null;
    });
  }
  if (signal?.aborted) {
    const err = typeof DOMException === 'function'
      ? new DOMException(signal.reason ? String(signal.reason) : 'Meshlet build aborted.', 'AbortError')
      : Object.assign(new Error('Meshlet build aborted.'), { name: 'AbortError' });
    throw err;
  }

  const mod = opts.forceJs ? null : compiledModules.meshlet;
  if (mod && (pool || isWorkerSupported())) {
    const workerPool = pool ?? getSharedMeshletWorkerPool();
    // Copy inputs when transferring so caller buffers are never neutered unexpectedly.
    const posCopy = positions.slice();
    const idxCopy = indices.slice();
    const nrmCopy = normals ? normals.slice() : null;
    const uvCopy = uvs ? uvs.slice() : null;
    const vCount = (positions.length / 3) | 0;
    const lvCopy = lockedVerts && lockedVerts.length >= vCount
      ? (lockedVerts instanceof Uint8Array ? lockedVerts.slice(0, vCount) : Uint8Array.from({ length: vCount }, (_, i) => (lockedVerts[i] ? 1 : 0)))
      : null;
    const xfer = [posCopy.buffer, idxCopy.buffer];
    if (nrmCopy) xfer.push(nrmCopy.buffer);
    if (uvCopy) xfer.push(uvCopy.buffer);
    if (lvCopy) xfer.push(lvCopy.buffer);

    const res = await workerPool.submit(
      { module: mod, positions: posCopy, normals: nrmCopy, uvs: uvCopy, indices: idxCopy, lockedVerts: lvCopy, maxVerts, maxTris, coneWeight, attrWeight, targetReduction },
      {
        priority,
        signal,
        timeoutMs,
        transferables: xfer,
        fallback: () => ({ __inline: true, dag: buildMeshletDagWasm({ positions, normals, uvs, indices }, buildOpts) }),
      },
    );
    if (res?.__inline) return res.dag;
    const { header, quantVerts, meshletVerts, meshletTris, descriptors, bvhNodes, lodSpheres = null } = res;
    return formatMeshletDagResult(header, quantVerts, meshletVerts, meshletTris, descriptors, bvhNodes, 'wasm-worker', lodSpheres);
  }

  return buildMeshletDagWasm({ positions, normals, uvs, indices }, buildOpts);
}

// ============================================================================
// 5. Binned-SAH + 8-Wide Compressed BVH (`crates/gelatin-bvh`, Phase 3 Foundation!)
// ============================================================================

const CWBVH_OPTS = /* @__PURE__ */ new Set(['bins', 'forceJs']);

/**
 * Build a 16-32 bin SAH BLAS collapsed into 8-wide 80-byte quantized CWBVH GPU nodes
 * (Ylitie-Karras-Laine 2017) using `#![no_std]` SIMD128 `gelatin-bvh` WASM (or pure-JS fallback).
 */
export function buildCwbvhWasm(meshOrInputs, opts = {}) {
  validateOpts('buildCwbvhWasm', opts, CWBVH_OPTS);
  const { positions, indices } = extractMeshInputs(meshOrInputs, 'buildCwbvhWasm');
  const bins = Math.max(8, Math.min(32, opts.bins ?? 16));
  const api = opts.forceJs ? null : loadedKernels.bvh;

  if (!api) {
    return buildCwbvhJs(positions, indices, { bins });
  }

  const vCount = (positions.length / 3) >>> 0;
  const iCount = indices.length >>> 0;
  const inputTriCount = (iCount / 3) >>> 0;
  const hasExactTriLen = typeof api.get_tri_indices_len === 'function';
  if (!hasExactTriLen && inputTriCount > MAX_F32_EXACT_INT) {
    throw new RangeError(
      `buildCwbvhWasm: ${inputTriCount} triangles exceeds exact f32 header count limit (${MAX_F32_EXACT_INT})`,
    );
  }
  stage(api, api.reserve_positions(positions.length), positions, positions.length, 'buildCwbvhWasm');
  stageU32(api, api.reserve_indices(iCount), indices, iCount, 'buildCwbvhWasm');

  const nodeCount = api.build_cwbvh(vCount, iCount, bins) >>> 0;
  if (!nodeCount) throw new RangeError('buildCwbvhWasm: failed to build CWBVH');

  const mem = api.memory.buffer;
  const header = new Float32Array(mem, api.get_header_ptr(), 12).slice();
  const triCount = hasExactTriLen ? (api.get_tri_indices_len() >>> 0) : (header[7] >>> 0);
  const nodes = new Uint32Array(mem, api.get_nodes_ptr(), nodeCount * CWBVH_NODE_WORDS).slice();
  const triIndices = new Uint32Array(mem, api.get_tri_indices_ptr(), triCount).slice();

  const res = formatCwbvhResult(header, nodes, triIndices, 'wasm');
  res.nodeCount = nodeCount;
  res.triCount = triCount;
  return res;
}

/**
 * Trace a ray against a built CWBVH (uses WASM when built in WASM & active, or exact JS buffer traversal).
 */
export function traceRayCwbvhWasm(cwbvh, meshOrInputs, origin, dir, tMax = 1e30) {
  const { positions, indices } = extractMeshInputs(meshOrInputs, 'traceRayCwbvhWasm');
  return traceRayCwbvhJs(cwbvh, positions, indices, origin, dir, tMax);
}

// Keep internal capability registry referencing public helpers cleanly for static tree/rule analysis.
export const WASM_KERNEL_API = /* @__PURE__ */ Object.freeze({
  loadAllWasm,
  loadTerrainWasm,
  loadSolidWasm,
  loadSpatialWasm,
  loadMeshletWasm,
  loadBvhWasm,
  isWasmLoaded,
  setWasmBaseUrl,
  shrinkWasmArenas,
  erodeHeightfieldWasm,
  buildSdfMeshWasm,
  poissonScatterWasm,
  buildMeshletDagWasm,
  buildMeshletDagWorker,
  computeSurfaceDerivativesWasm,
  buildCwbvhWasm,
  traceRayCwbvhWasm,
  isWorkerSupported,
  defaultWorkerPoolSize,
  createBlobWorker,
  createWorkerPool,
  getSharedMeshletWorkerPool,
  disposeSharedWorkerPools,
  runInBlobWorker,
  unpackQuantizedMeshletVertex,
  unpackMeshletTriangle,
});
