// @gelatin/engine/wasm — Zero-dependency ESM WASM lazy loader (Node + Browser),
// deterministic pure-JS fallbacks, and calibrated Hardware Cost Router.

export const WASM_ABI_VERSION = 4;
export const VERTEX_STRIDE_FLOATS = 12;
export const SDF_OP_STRIDE = 12;

export const SDF_PRIM = Object.freeze({
  SPHERE: 0,
  BOX: 1,
  CYLINDER: 2,
  TORUS: 3,
  CAPSULE: 4,
});

export const SDF_OP = Object.freeze({
  UNION: 0,
  SUBTRACT: 1,
  INTERSECT: 2,
  SMOOTH_UNION: 3,
  SMOOTH_SUBTRACT: 4,
  SMOOTH_INTERSECT: 5,
});

const PRIM_NAME_MAP = {
  sphere: SDF_PRIM.SPHERE,
  box: SDF_PRIM.BOX,
  cylinder: SDF_PRIM.CYLINDER,
  torus: SDF_PRIM.TORUS,
  capsule: SDF_PRIM.CAPSULE,
};

const OP_NAME_MAP = {
  union: SDF_OP.UNION,
  subtract: SDF_OP.SUBTRACT,
  difference: SDF_OP.SUBTRACT,
  intersect: SDF_OP.INTERSECT,
  intersection: SDF_OP.INTERSECT,
  smooth_union: SDF_OP.SMOOTH_UNION,
  smoothUnion: SDF_OP.SMOOTH_UNION,
  smin: SDF_OP.SMOOTH_UNION,
  smooth_subtract: SDF_OP.SMOOTH_SUBTRACT,
  smoothSubtract: SDF_OP.SMOOTH_SUBTRACT,
  smooth_intersect: SDF_OP.SMOOTH_INTERSECT,
  smoothIntersect: SDF_OP.SMOOTH_INTERSECT,
};

const REQUIRED_EXPORTS = {
  terrain: [
    'memory',
    'abi_version',
    'prepare_terrain',
    'erode_terrain',
    'quantize_u16',
    'sample_height',
  ],
  solid: [
    'memory',
    'abi_version',
    'get_verts_ptr',
    'get_indices_ptr',
    'get_index_count',
    'reserve_ops',
    'involute_gear_mesh',
    'sdf_grid_mesh',
  ],
  spatial: [
    'memory',
    'abi_version',
    'reserve_aabbs',
    'check_overlaps',
    'get_overlaps_ptr',
    'poisson_scatter',
    'get_scatter_ptr',
    'capsule_sweep_heightfield',
  ],
};

// ============================================================================
// Lazy Loader (Node fs/promises + Browser fetch)
// ============================================================================

let customBaseUrl = null;
const loadedKernels = { terrain: null, solid: null, spatial: null };
const pendingLoads = { terrain: null, solid: null, spatial: null };
let lastStagedTerrainRef = null;
let lastStagedTerrainSide = 0;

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

// ============================================================================
// Calibrated Hardware Cost Router
// ============================================================================

/**
 * Calibrated execution backend selector choosing between JS, WASM SIMD, and WebGPU
 * based on workload shape, compute volume, GPU availability, and CPU readback stall cost.
 *
 * @param {object} opts
 * @param {'erosion'|'hydraulic'|'thermal'|'sdf'|'gear'|'solid'|'scatter'|'overlaps'|'spatial'|'sweep'|'field'} [opts.kind='erosion']
 * @param {number} [opts.gridSize=129]
 * @param {number} [opts.steps=24]
 * @param {boolean} [opts.hasWebGPU=false]
 * @param {boolean} [opts.needsCpuReadback=true]
 * @param {boolean} [opts.hasWasm=true]
 * @returns {'js' | 'wasm' | 'webgpu'}
 */
export function selectExecutionBackend({
  kind = 'erosion',
  gridSize = 129,
  steps = 24,
  hasWebGPU = false,
  needsCpuReadback = true,
  hasWasm = true,
} = {}) {
  const n = Math.max(0, Number(gridSize) || 0);
  const iters = Math.max(1, Number(steps) || 1);
  const cpuFast = hasWasm ? 'wasm' : 'js';

  switch (kind) {
    case 'erosion':
    case 'hydraulic':
    case 'thermal': {
      const work = n * n * iters;
      // Tiny grids: V8 JIT beats WASM marshalling + buffer copy.
      if (n <= 32 || work < 16384) return 'js';
      if (hasWebGPU) {
        // GPU-resident terrain avoids staging mapAsync readback stall.
        if (!needsCpuReadback && n >= 129 && work >= 262144) return 'webgpu';
        // With CPU readback (e.g. physics heightfield), only very heavy dispatches beat WASM SIMD.
        if (needsCpuReadback && n >= 257 && work >= 2000000) return 'webgpu';
      }
      return cpuFast;
    }

    case 'sdf': {
      if (n <= 12) return 'js';
      if (hasWebGPU && !needsCpuReadback && n >= 64) return 'webgpu';
      return cpuFast;
    }

    case 'gear':
    case 'solid': {
      if (n <= 8) return 'js';
      return cpuFast;
    }

    case 'scatter':
    case 'overlaps':
    case 'spatial':
    case 'sweep': {
      if (n <= 64) return 'js';
      return cpuFast;
    }

    case 'field':
    default: {
      const work = n * n * iters;
      if (work < 16384) return 'js';
      if (hasWebGPU && (!needsCpuReadback ? work >= 262144 : work >= 2000000)) {
        return 'webgpu';
      }
      return cpuFast;
    }
  }
}

// ============================================================================
// Shared Geometry Unpacking & Math Helpers
// ============================================================================

function unpackPackedMesh(packedVerts, indices, backend) {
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

  return {
    vertices: packedVerts,
    positions,
    normals,
    uvs,
    attributes,
    indices,
    vertexCount,
    indexCount: indices.length,
    backend,
  };
}

function sampleGridBilinearJs(grid, side, worldSize, x, z) {
  const maxIdx = side - 1;
  const u = Math.max(0, Math.min(1, x / worldSize + 0.5)) * maxIdx;
  const v = Math.max(0, Math.min(1, z / worldSize + 0.5)) * maxIdx;
  const x0 = Math.min(side - 2, Math.floor(u));
  const z0 = Math.min(side - 2, Math.floor(v));
  const fx = u - x0;
  const fz = v - z0;
  const row0 = z0 * side + x0;
  const row1 = row0 + side;
  const h0 = grid[row0] + (grid[row0 + 1] - grid[row0]) * fx;
  const h1 = grid[row1] + (grid[row1 + 1] - grid[row1]) * fx;
  return h0 + (h1 - h0) * fz;
}

function quantizeFieldJs(height, minH, maxH, count = height.length) {
  const n = Math.min(count, height.length);
  const out = new Uint16Array(n);
  const invSpan = Math.fround(1 / Math.fround(maxH - minH));
  const minHf = Math.fround(minH);
  for (let i = 0; i < n; i++) {
    const t = Math.max(0, Math.min(1, Math.fround(Math.fround(Math.fround(height[i]) - minHf) * invSpan)));
    out[i] = Math.min(65535, Math.floor(Math.fround(Math.fround(t * 65535) + 0.5)));
  }
  return out;
}

function minMaxHeight(arr) {
  let minH = Infinity;
  let maxH = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (v < minH) minH = v;
    if (v > maxH) maxH = v;
  }
  if (!Number.isFinite(minH)) return [0, 1];
  if (maxH <= minH) maxH = minH + 1e-4;
  return [minH, maxH];
}

// ============================================================================
// 1. Terrain Erosion, Curvature, Quantization, Sampling
// ============================================================================

function erodeHeightfieldJs(input, side, cellSizeIn, steps, rainIn, talusIn) {
  const f = Math.fround;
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

/**
 * Run deterministic hydraulic + thermal erosion and curvature analysis.
 * Uses loaded WASM kernel if available; transparently falls back to pure-JS otherwise.
 */
export function erodeHeightfieldWasm(heightfieldOrOpts, sideArg, optsArg = {}) {
  let heightfield = heightfieldOrOpts;
  let side = sideArg;
  let opts = optsArg;
  if (
    heightfieldOrOpts &&
    !(heightfieldOrOpts instanceof Float32Array) &&
    !(heightfieldOrOpts instanceof Float64Array) &&
    !Array.isArray(heightfieldOrOpts)
  ) {
    opts = heightfieldOrOpts;
    heightfield = opts.heightfield ?? opts.height;
    side = opts.side;
  }

  if (!heightfield || !Number.isInteger(side) || side < 3 || side > 513) {
    throw new RangeError(`Invalid terrain grid side: ${side} (expected integer in 3..513)`);
  }
  const n = side * side;
  if (heightfield.length < n) {
    throw new RangeError(`Heightfield length ${heightfield.length} < ${n}`);
  }

  const cellSize = opts.cellSize ?? 1.0;
  const steps = opts.steps ?? 24;
  const rain = opts.rain ?? 0.075;
  const talus = opts.talus ?? 0.85;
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
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(heightfield[i])) {
      throw new RangeError(`Heightfield contains non-finite value at index ${i} (${heightfield[i]})`);
    }
  }
  const worldSize = opts.worldSize ?? (side - 1) * cellSize;
  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.terrain);

  if (api) {
    const ptr = api.prepare_terrain(side);
    if (!ptr) throw new RangeError(`WASM prepare_terrain failed for side=${side}`);
    new Float32Array(api.memory.buffer, ptr, n).set(
      heightfield instanceof Float32Array && heightfield.length === n
        ? heightfield
        : Float32Array.from(heightfield.slice(0, n)),
    );
    const ok = api.erode_terrain(side, cellSize, steps, rain, talus);
    if (!ok) throw new RangeError('WASM erode_terrain rejected arguments');

    // Reacquire buffer view after WASM call (memory may have grown).
    const planes = new Float32Array(api.memory.buffer, ptr, 3 * n);
    const height = planes.slice(0, n);
    const moisture = planes.slice(n, 2 * n);
    const curvature = planes.slice(2 * n, 3 * n);
    lastStagedTerrainRef = height;
    lastStagedTerrainSide = side;

    const [autoMin, autoMax] = minMaxHeight(height);
    const minH = opts.minH ?? autoMin;
    const maxH = opts.maxH !== undefined && opts.maxH > minH ? opts.maxH : Math.max(autoMax, minH + 1e-4);

    const qPtr = api.quantize_u16(side, minH, maxH);
    const quantized = qPtr
      ? new Uint16Array(api.memory.buffer, qPtr, n).slice()
      : quantizeFieldJs(height, minH, maxH, n);

    return {
      height,
      moisture,
      curvature,
      quantized,
      minHeight: minH,
      maxHeight: maxH,
      side,
      backend: 'wasm',
      sampleHeight: (x, z, ws = worldSize) => sampleGridBilinearJs(height, side, ws, x, z),
    };
  }

  const { height, moisture, curvature } = erodeHeightfieldJs(
    heightfield,
    side,
    cellSize,
    steps,
    rain,
    talus,
  );
  const [autoMin, autoMax] = minMaxHeight(height);
  const minH = opts.minH ?? autoMin;
  const maxH = opts.maxH !== undefined && opts.maxH > minH ? opts.maxH : Math.max(autoMax, minH + 1e-4);
  const quantized = quantizeFieldJs(height, minH, maxH, n);

  return {
    height,
    moisture,
    curvature,
    quantized,
    minHeight: minH,
    maxHeight: maxH,
    side,
    backend: 'js',
    sampleHeight: (x, z, ws = worldSize) => sampleGridBilinearJs(height, side, ws, x, z),
  };
}

export function quantizeHeightfieldWasm(heightfield, side, minH, maxH, opts = {}) {
  if (!heightfield || !Number.isInteger(side) || side < 3 || side > 513) {
    throw new RangeError(`Invalid terrain grid side: ${side} (expected integer in 3..513)`);
  }
  const n = side * side;
  if (heightfield.length < n) {
    throw new RangeError(`Heightfield length ${heightfield.length} < ${n}`);
  }
  if (!Number.isFinite(minH) || !Number.isFinite(maxH) || maxH <= minH) {
    throw new RangeError(`Invalid quantization range [${minH}, ${maxH}] (requires finite minH < maxH)`);
  }
  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.terrain);
  if (api) {
    const ptr = api.prepare_terrain(side);
    if (ptr) {
      new Float32Array(api.memory.buffer, ptr, n).set(
        heightfield instanceof Float32Array && heightfield.length === n
          ? heightfield
          : Float32Array.from(heightfield.slice(0, n)),
      );
      lastStagedTerrainRef = heightfield;
      lastStagedTerrainSide = side;
      const qPtr = api.quantize_u16(side, minH, maxH);
      if (qPtr) return new Uint16Array(api.memory.buffer, qPtr, n).slice();
    }
  }
  return quantizeFieldJs(heightfield, minH, maxH, n);
}

export function sampleHeightWasm(heightfield, side, worldSize, x, z, opts = {}) {
  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.terrain);
  if (
    api &&
    opts.alreadyStaged &&
    (!heightfield || (heightfield === lastStagedTerrainRef && side === lastStagedTerrainSide))
  ) {
    return api.sample_height(side, worldSize, x, z);
  }
  return sampleGridBilinearJs(heightfield, side, worldSize, x, z);
}

// --- 2D Exact EDT + Eikonal Fast-Sweeping + Ray-Tube Shoaling + Surf Shelter ---

const EIK_INF = 1e20;
const EIK_GRAV = 9.81;
const EIK_DMIN = 0.3;
const EIK_DMAX = 14;
const EIK_ISLET = 64;
const EIK_RAY_L = 50;
const EIK_RAY_STEP = 3;
const EIK_RAY_BAND = 300;
const EIK_KAPPA_MAX = 1 / 25;
const EIK_SMAX = 6;
const EIK_HYST = 0.3;
const EIK_S_STEP = 1.5;
const EIK_S_DEEP = 12;

const eikClampi = (x, hi) => (x < 0 ? 0 : x > hi ? hi : x);

function eikEdt1d(f, n, d, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -EIK_INF;
  z[1] = EIK_INF;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (k > 0 && s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = EIK_INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

function eikEdt2d(mask, size) {
  const out = new Float64Array(size * size);
  for (let i = 0; i < out.length; i++) out[i] = mask[i] ? 0 : EIK_INF;
  const f = new Float64Array(size);
  const d = new Float64Array(size);
  const v = new Int32Array(size);
  const z = new Float64Array(size + 1);
  for (let x = 0; x < size; x++) {
    for (let y = 0; y < size; y++) f[y] = out[y * size + x];
    eikEdt1d(f, size, d, v, z);
    for (let y = 0; y < size; y++) out[y * size + x] = d[y];
  }
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) f[x] = out[y * size + x];
    eikEdt1d(f, size, d, v, z);
    for (let x = 0; x < size; x++) out[y * size + x] = d[x];
  }
  return out;
}

function eikBoxBlur(src, size, r) {
  const tmp = new Float32Array(src.length);
  const dst = new Float32Array(src.length);
  const w = 2 * r + 1;
  const hi = size - 1;
  for (let y = 0; y < size; y++) {
    const o = y * size;
    let s = 0;
    for (let i = -r; i <= r; i++) s += src[o + eikClampi(i, hi)];
    for (let x = 0; x < size; x++) {
      tmp[o + x] = s / w;
      s += src[o + eikClampi(x + r + 1, hi)] - src[o + eikClampi(x - r, hi)];
    }
  }
  for (let x = 0; x < size; x++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += tmp[eikClampi(i, hi) * size + x];
    for (let y = 0; y < size; y++) {
      dst[y * size + x] = s / w;
      s += tmp[eikClampi(y + r + 1, hi) * size + x] - tmp[eikClampi(y - r, hi) * size + x];
    }
  }
  return dst;
}

function eikSweepPass(T, open, slow, size, di, dj) {
  const W = size + 2;
  let changed = 0;
  for (let jj = 0, j = dj > 0 ? 0 : size - 1; jj < size; jj++, j += dj) {
    for (let ii = 0, i = di > 0 ? 0 : size - 1; ii < size; ii++, i += di) {
      const k = j * size + i;
      const p = k + 2 * j + W + 1;
      if (open[p] !== 1) continue;
      open[p] = 0;
      const l = T[p - 1];
      const r = T[p + 1];
      const u = T[p - W];
      const v = T[p + W];
      const a = l < r ? l : r;
      const b = u < v ? u : v;
      const f = slow[k];
      const d = a > b ? a - b : b - a;
      const t = d >= f ? (a < b ? a : b) + f : 0.5 * (a + b + Math.sqrt(2 * f * f - d * d));
      if (t < T[p] - 1e-4) {
        T[p] = t;
        changed++;
        if (open[p - 1] === 0) open[p - 1] = 1;
        if (open[p + 1] === 0) open[p + 1] = 1;
        if (open[p - W] === 0) open[p - W] = 1;
        if (open[p + W] === 0) open[p + W] = 1;
      }
    }
  }
  return changed;
}

function bakeShoreMapJs(bed, height, size, extent) {
  const n = size * size;
  const texel = extent / size;
  const land = new Uint8Array(n);
  const sea = new Uint8Array(n);
  for (let k = 0; k < n; k++) {
    land[k] = bed[k] > 0 ? 1 : 0;
    sea[k] = bed[k] <= 0 ? 1 : 0;
  }

  const toLand = eikEdt2d(land, size);
  const toSea = eikEdt2d(sea, size);
  let sdf = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    sdf[k] = sea[k] ? (Math.sqrt(toLand[k]) - 0.5) * texel : -(Math.sqrt(toSea[k]) - 0.5) * texel;
  }
  sdf = eikBoxBlur(eikBoxBlur(sdf, size, 2), size, 2);

  const shore = new Float32Array(n * 4);
  const inv2T = 1 / (2 * texel);
  for (let j = 0; j < size; j++) {
    const jm = (j > 0 ? j - 1 : 0) * size;
    const jp = (j < size - 1 ? j + 1 : size - 1) * size;
    const row = j * size;
    for (let i = 0; i < size; i++) {
      const im = i > 0 ? i - 1 : 0;
      const ip = i < size - 1 ? i + 1 : size - 1;
      const k = row + i;
      const o = k * 4;
      shore[o] = bed[k];
      shore[o + 1] = sdf[k];
      shore[o + 2] = (sdf[row + ip] - sdf[row + im]) * inv2T;
      shore[o + 3] = (sdf[jp + i] - sdf[jm + i]) * inv2T;
    }
  }

  // Wet mask with small islets flooded
  const wet = sea.slice();
  const seen = new Uint8Array(n);
  const stack = new Int32Array(n);
  const comp = new Int32Array(n);
  for (let s = 0; s < n; s++) {
    if (sea[s] || seen[s]) continue;
    let top = 0;
    let cnt = 0;
    stack[top++] = s;
    seen[s] = 1;
    while (top > 0) {
      const k = stack[--top];
      const i = k % size;
      comp[cnt++] = k;
      if (i > 0 && !sea[k - 1] && !seen[k - 1]) { seen[k - 1] = 1; stack[top++] = k - 1; }
      if (i < size - 1 && !sea[k + 1] && !seen[k + 1]) { seen[k + 1] = 1; stack[top++] = k + 1; }
      if (k >= size && !sea[k - size] && !seen[k - size]) { seen[k - size] = 1; stack[top++] = k - size; }
      if (k < n - size && !sea[k + size] && !seen[k + size]) { seen[k + size] = 1; stack[top++] = k + size; }
    }
    if (cnt < EIK_ISLET) for (let q = 0; q < cnt; q++) wet[comp[q]] = 1;
  }

  const c = new Float32Array(n);
  const slow = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    c[k] = Math.sqrt(EIK_GRAV * Math.min(EIK_DMAX, Math.max(EIK_DMIN, -height[k])));
    slow[k] = texel / c[k];
  }

  const W = size + 2;
  const T = new Float64Array(W * W).fill(Infinity);
  const open = new Uint8Array(W * W).fill(2);
  for (let j = 0; j < size; j++) open.fill(1, (j + 1) * W + 1, (j + 1) * W + 1 + size);
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const k = j * size + i;
      const w = wet[k];
      const h = height[k];
      let dx = Infinity;
      let dy = Infinity;
      if (i > 0 && wet[k - 1] !== w && h !== height[k - 1]) dx = h / (h - height[k - 1]);
      if (i < size - 1 && wet[k + 1] !== w && h !== height[k + 1]) dx = Math.min(dx, h / (h - height[k + 1]));
      if (j > 0 && wet[k - size] !== w && h !== height[k - size]) dy = h / (h - height[k - size]);
      if (j < size - 1 && wet[k + size] !== w && h !== height[k + size]) dy = Math.min(dy, h / (h - height[k + size]));
      if (dx === Infinity && dy === Infinity) continue;
      const d = dx === Infinity ? dy : dy === Infinity ? dx : (dx * dy) / (Math.sqrt(dx * dx + dy * dy) || 1);
      const p = k + 2 * j + W + 1;
      T[p] = d * slow[k];
      open[p] = 2;
    }
  }

  for (let it = 0; it < 12; it++) {
    const ch =
      eikSweepPass(T, open, slow, size, 1, 1) +
      eikSweepPass(T, open, slow, size, -1, 1) +
      eikSweepPass(T, open, slow, size, 1, -1) +
      eikSweepPass(T, open, slow, size, -1, -1);
    if (ch === 0) break;
  }

  let tau = new Float32Array(n);
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const k = j * size + i;
      const t = T[k + 2 * j + size + 3];
      tau[k] = t === Infinity ? 0 : wet[k] ? t : -t;
    }
  }
  tau = eikBoxBlur(eikBoxBlur(tau, size, 2), size, 2);

  const dirX = new Float32Array(n);
  const dirZ = new Float32Array(n);
  const coh = new Float32Array(n);
  for (let j = 0; j < size; j++) {
    const jm = j > 0 ? -size : 0;
    const jp = j < size - 1 ? size : 0;
    for (let i = 0; i < size; i++) {
      const k = j * size + i;
      const im = i > 0 ? -1 : 0;
      const ip = i < size - 1 ? 1 : 0;
      const gx = tau[k + ip] - tau[k + im];
      const gz = tau[k + jp] - tau[k + jm];
      const g = Math.sqrt(gx * gx + gz * gz);
      if (g > 1e-9) {
        dirX[k] = -gx / g;
        dirZ[k] = -gz / g;
      }
      const q = Math.min(1, Math.max(0, ((g * inv2T) * c[k] - 0.7) / 0.25));
      coh[k] = q * q * (3 - 2 * q);
    }
  }

  let kappa = new Float32Array(n);
  for (let j = 0; j < size; j++) {
    const jm = j > 0 ? -size : 0;
    const jp = j < size - 1 ? size : 0;
    for (let i = 0; i < size; i++) {
      const k = j * size + i;
      const im = i > 0 ? -1 : 0;
      const ip = i < size - 1 ? 1 : 0;
      const kp = -((dirX[k + ip] - dirX[k + im]) + (dirZ[k + jp] - dirZ[k + jm])) * inv2T;
      kappa[k] = Math.min(EIK_KAPPA_MAX, Math.max(-EIK_KAPPA_MAX, kp)) * coh[k];
    }
  }
  kappa = eikBoxBlur(eikBoxBlur(kappa, size, 2), size, 2);
  const fade = eikBoxBlur(eikBoxBlur(coh, size, 2), size, 2);

  const h = size >> 1;
  const G = new Float32Array(h * h);
  const ds = EIK_RAY_STEP * texel;
  const raySteps = Math.ceil((2.5 * EIK_RAY_L) / ds);
  const wts = new Float32Array(raySteps);
  for (let s = 0; s < raySteps; s++) wts[s] = Math.exp((-s * ds) / EIK_RAY_L) * ds;
  for (let J = 0; J < h; J++) {
    for (let I = 0; I < h; I++) {
      const i = 2 * I;
      const j = 2 * J;
      const k = j * size + i;
      const band = Math.min(1, Math.max(0, (EIK_RAY_BAND - sdf[k]) / 80));
      if (sdf[k] < -3 * texel || band === 0) continue;
      let x = i;
      let y = j;
      let g = 0;
      for (let s = 0; s < raySteps; s++) {
        const ii = Math.min(size - 2, x | 0);
        const jj = Math.min(size - 2, y | 0);
        const m = jj * size + ii;
        const fx = x - ii;
        const fy = y - jj;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;
        g += wts[s] * (kappa[m] * w00 + kappa[m + 1] * w10 + kappa[m + size] * w01 + kappa[m + size + 1] * w11);
        x -= EIK_RAY_STEP * (dirX[m] * w00 + dirX[m + 1] * w10 + dirX[m + size] * w01 + dirX[m + size + 1] * w11);
        y -= EIK_RAY_STEP * (dirZ[m] * w00 + dirZ[m + 1] * w10 + dirZ[m + size] * w01 + dirZ[m + size + 1] * w11);
        if (x < 0 || y < 0 || x > size - 1 || y > size - 1) break;
      }
      G[J * h + I] = g * band;
    }
  }

  const travel = new Float32Array(n * 4);
  for (let j = 0; j < size; j++) {
    const y = Math.min(h - 1, j * 0.5);
    const J = Math.min(h - 2, y | 0);
    const fy = y - J;
    for (let i = 0; i < size; i++) {
      const x = Math.min(h - 1, i * 0.5);
      const I = Math.min(h - 2, x | 0);
      const fx = x - I;
      const m = J * h + I;
      const g = (G[m] * (1 - fx) + G[m + 1] * fx) * (1 - fy) + (G[m + h] * (1 - fx) + G[m + h + 1] * fx) * fy;
      const k = j * size + i;
      const green = 1 / Math.sqrt(Math.sqrt(Math.min(1, Math.max(0.04, Math.max(-height[k], 0.6) / EIK_DMAX))));
      const o = k * 4;
      travel[o] = tau[k];
      travel[o + 1] = dirX[k];
      travel[o + 2] = dirZ[k];
      travel[o + 3] = Math.min(2.5, Math.max(0.3, g === 0 ? green : green * Math.exp(0.5 * g))) * fade[k];
    }
  }

  const S = new Float32Array(n).fill(EIK_SMAX);
  const surfSteps = Math.ceil(1500 / (EIK_S_STEP * texel));
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const k = j * size + i;
      if (sdf[k] > 400 || sdf[k] < -60) continue;
      let x = i;
      let y = j;
      let isWet = false;
      let runMax = -Infinity;
      let sVal = EIK_SMAX;
      for (let st = 0; st < surfSteps; st++) {
        const ii = Math.min(size - 2, x | 0);
        const jj = Math.min(size - 2, y | 0);
        const m = jj * size + ii;
        const fx = x - ii;
        const fy = y - jj;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;
        const d = -(height[m] * w00 + height[m + 1] * w10 + height[m + size] * w01 + height[m + size + 1] * w11);
        if (d > 0) isWet = true;
        if (isWet) {
          if (d <= 0 && runMax > EIK_HYST) { sVal = 0; break; }
          if (d > EIK_S_DEEP) break;
          if (d < runMax - EIK_HYST && d < sVal) sVal = d;
          if (d > runMax) runMax = d;
        }
        x -= EIK_S_STEP * (dirX[m] * w00 + dirX[m + 1] * w10 + dirX[m + size] * w01 + dirX[m + size + 1] * w11);
        y -= EIK_S_STEP * (dirZ[m] * w00 + dirZ[m + 1] * w10 + dirZ[m + size] * w01 + dirZ[m + size + 1] * w11);
        if (x < 0 || y < 0 || x > size - 1 || y > size - 1) break;
      }
      S[k] = Math.max(0, sVal);
    }
  }
  const surf = eikBoxBlur(eikBoxBlur(S, size, 2), size, 2);
  return { shore, travel, surf };
}

/**
 * Bake coastal shore SDF, Eikonal wave travel-time / propagation / ray-tube shoaling,
 * and surf shelter depth via SIMD128 Rust WASM (with automatic pure-JS fallback).
 *
 * @param {Float32Array|ArrayLike<number>} heightGrid      Bed height grid (size * size)
 * @param {Float32Array|ArrayLike<number>|null} domeHeightGrid  Optional obstacle-raised bathymetry grid
 * @param {number} size   Grid resolution (4..1024, e.g. 512)
 * @param {number} extent World-space extent in metres (e.g. 2400)
 * @param {object} [opts] Optional `{ forceJs?: boolean, kernel?: object }`
 * @returns {{ shore: Float32Array, travel: Float32Array, surf: Float32Array, backend: 'wasm' | 'js', bakeMs: number }}
 */
export function bakeShoreMapWasm(heightGrid, domeHeightGrid, size, extent, opts = {}) {
  if (!heightGrid || !Number.isInteger(size) || size < 4 || size > 1024) {
    throw new RangeError(`Invalid Eikonal shore grid size: ${size}`);
  }
  if (!Number.isFinite(extent) || extent <= 0) {
    throw new RangeError(`Invalid Eikonal shore extent: ${extent}`);
  }
  const n = size * size;
  if (heightGrid.length < n) {
    throw new RangeError(`heightGrid length ${heightGrid.length} < ${n}`);
  }
  const domeGrid = domeHeightGrid ?? heightGrid;
  if (domeGrid.length < n) {
    throw new RangeError(`domeHeightGrid length ${domeGrid.length} < ${n}`);
  }

  const now = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());
  const t0 = now();
  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.terrain);

  if (api && typeof api.prepare_eikonal === 'function') {
    const ptr = api.prepare_eikonal(size);
    if (!ptr) throw new RangeError(`WASM prepare_eikonal failed for size=${size}`);
    const staging = new Float32Array(api.memory.buffer, ptr, 2 * n);
    staging.set(
      heightGrid instanceof Float32Array && heightGrid.length === n
        ? heightGrid
        : Float32Array.from(heightGrid.slice(0, n)),
      0,
    );
    staging.set(
      domeGrid instanceof Float32Array && domeGrid.length === n
        ? domeGrid
        : Float32Array.from(domeGrid.slice(0, n)),
      n,
    );
    const ok = api.solve_eikonal_shore(size, extent);
    if (!ok) throw new RangeError('WASM solve_eikonal_shore rejected arguments');

    // Reacquire buffer after WASM call in case linear memory grew.
    const buf = api.memory.buffer;
    const shore = new Float32Array(buf, api.get_shore_out_ptr(), n * 4).slice();
    const travel = new Float32Array(buf, api.get_travel_out_ptr(), n * 4).slice();
    const surf = new Float32Array(buf, api.get_surf_out_ptr(), n).slice();
    return { shore, travel, surf, backend: 'wasm', bakeMs: now() - t0 };
  }

  const bed = heightGrid instanceof Float32Array && heightGrid.length === n
    ? heightGrid
    : Float32Array.from(heightGrid.slice(0, n));
  const height = domeGrid === heightGrid
    ? bed
    : (domeGrid instanceof Float32Array && domeGrid.length === n
      ? domeGrid
      : Float32Array.from(domeGrid.slice(0, n)));
  const { shore, travel, surf } = bakeShoreMapJs(bed, height, size, extent);
  return { shore, travel, surf, backend: 'js', bakeMs: now() - t0 };
}

// ============================================================================
// 2. Solid Geometry: Involute Spur Gear & Flat-Buffer SDF CSG Surface Nets
// ============================================================================

function norm3Js(x, y, z) {
  const l = Math.hypot(x, y, z);
  return l > 1e-8 ? [x / l, y / l, z / l] : [0, 1, 0];
}

function norm2Js(x, z) {
  const l = Math.hypot(x, z);
  return l > 1e-8 ? [x / l, z / l] : [1, 0];
}

function buildInvoluteGearJs({
  teeth = 16,
  moduleM = 0.05,
  thickness = 0.08,
  boreR = 0.12,
  bevel = 0.008,
  pressureDeg = 20,
}) {
  const zF = teeth;
  const alphaDeg = pressureDeg > 0 ? Math.max(10, Math.min(35, pressureDeg)) : 20;
  const alpha = (alphaDeg * Math.PI) / 180;
  const rP = 0.5 * moduleM * zF;
  const rB = rP * Math.cos(alpha);
  const rA = rP + moduleM;
  const rF = Math.max(0.25 * moduleM, rP - 1.25 * moduleM);
  const bore = Math.min(boreR, rF * 0.85);
  const halfT = 0.5 * thickness;

  const halfPitch = Math.PI / zF;
  const halfTooth = Math.PI / (2 * zF);
  const invAlpha = Math.tan(alpha) - alpha;

  const flankAngle = (r) => {
    if (r <= rB) return Math.min(halfPitch * 0.92, halfTooth + invAlpha);
    const ratio = r / rB;
    const tanPhi = Math.sqrt(Math.max(0, ratio * ratio - 1));
    const phi = Math.atan(tanPhi);
    return Math.max(0.06 * halfTooth, Math.min(halfPitch * 0.92, halfTooth + invAlpha - (tanPhi - phi)));
  };

  const rStart = Math.max(rF, rB);
  const flRoot = flankAngle(rStart);
  const flTip = flankAngle(rA);
  const rootGap = Math.max(0, halfPitch - flRoot);
  const rootMargin = rootGap * 0.45;
  const filletAngOffset = Math.min(0.015, rootGap * 0.12);

  const halfTipWidth = rA * flTip;
  const maxRadBev = Math.min(
    0.35 * halfTipWidth,
    0.35 * Math.max(0.05 * moduleM, rF * rootGap),
    0.35 * Math.max(0.05 * moduleM, rF - bore),
    0.30 * moduleM,
  );
  const bevY = Math.min(bevel, halfT * 0.75);
  const bevR = Math.min(bevel, maxRadBev);
  const hasBevel = bevY > 1e-6 && bevR > 1e-6;

  const profile = [];
  const pushP = (angle, r, curv, ao) => {
    profile.push({ x: r * Math.cos(angle), z: r * Math.sin(angle), angle, curv, ao, uArc: 0 });
  };

  for (let t = 0; t < teeth; t++) {
    const center = (t * Math.PI * 2) / zF;
    pushP(center - halfPitch, rF, -0.5, 0.35);
    if (rootMargin > 1e-4) pushP(center - flRoot - rootMargin, rF, -0.45, 0.35);
    if (rF < rB - 1e-5 && filletAngOffset > 1e-5) {
      pushP(center - flRoot - filletAngOffset, rF + 0.25 * (rStart - rF), -0.35, 0.35);
    }
    for (let k = 0; k < 4; k++) {
      const u = k / 3;
      const r = rStart + u * (rA - rStart);
      pushP(
        center - flankAngle(r),
        r,
        k === 3 ? 1.0 : k === 0 ? -0.2 : 0.15 + 0.65 * u,
        k === 3 ? 1.0 : k === 0 ? 0.35 : 0.45 + 0.5 * u,
      );
    }
    pushP(center, rA, 1.0, 1.0);
    for (let k = 3; k >= 0; k--) {
      const u = k / 3;
      const r = rStart + u * (rA - rStart);
      pushP(
        center + flankAngle(r),
        r,
        k === 3 ? 1.0 : k === 0 ? -0.2 : 0.15 + 0.65 * u,
        k === 3 ? 1.0 : k === 0 ? 0.35 : 0.45 + 0.5 * u,
      );
    }
    if (rF < rB - 1e-5 && filletAngOffset > 1e-5) {
      pushP(center + flRoot + filletAngOffset, rF + 0.25 * (rStart - rF), -0.35, 0.35);
    }
    if (rootMargin > 1e-4) pushP(center + flRoot + rootMargin, rF, -0.45, 0.35);
  }

  const m = profile.length;
  const segNorm = new Array(m);
  let perim = 0;
  for (let i = 0; i < m; i++) {
    const a = profile[i];
    const b = profile[(i + 1) % m];
    const dx = b.x - a.x;
    const dz = b.z - a.z;
    a.uArc = perim;
    perim += Math.hypot(dx, dz);
    segNorm[i] = norm2Js(dz, -dx);
  }
  const invPerim = perim > 1e-8 ? 1 / perim : 1;
  for (let i = 0; i < m; i++) profile[i].uArc *= invPerim;

  const inset = new Array(m);
  const capAngles = new Array(m);
  for (let i = 0; i < m; i++) {
    const p = profile[i];
    if (!hasBevel) {
      inset[i] = [p.x, p.z];
      capAngles[i] = p.angle;
    } else {
      const n0 = segNorm[(i + m - 1) % m];
      const n1 = segNorm[i];
      const [ax, az] = norm2Js(n0[0] + n1[0], n0[1] + n1[1]);
      const dot = Math.max(0.6, n0[0] * ax + n0[1] * az);
      const miter = Math.min(1.2, 1 / dot);
      let ix = p.x - ax * bevR * miter;
      let iz = p.z - az * bevR * miter;
      const ir = Math.hypot(ix, iz);
      const minR = bore + bevR * 1.2;
      if (ir < minR && ir > 1e-6) {
        const s = minR / ir;
        ix *= s;
        iz *= s;
      }
      inset[i] = [ix, iz];
      capAngles[i] = Math.atan2(iz, ix);
    }
  }

  const verts = [];
  const indices = [];
  const pushV = (p, n, uv, attr) => {
    const id = verts.length / VERTEX_STRIDE_FLOATS;
    verts.push(p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], attr[0], attr[1], attr[2], attr[3]);
    return id;
  };

  const yTop = halfT;
  const yBot = -halfT;
  const ySideTop = hasBevel ? halfT - bevY : halfT;
  const ySideBot = hasBevel ? -halfT + bevY : -halfT;
  const uvScale = 0.5 / rA;

  // Outer wall
  for (let i = 0; i < m; i++) {
    const j = (i + 1) % m;
    const a = profile[i];
    const b = profile[j];
    const [nx, nz] = segNorm[i];
    const u0 = a.uArc;
    const u1 = j === 0 ? 1 : b.uArc;
    const vBot = hasBevel ? bevY / thickness : 0;
    const vTop = 1 - vBot;
    const id0 = pushV([a.x, ySideBot, a.z], [nx, 0, nz], [u0, vBot], [a.curv, a.ao, 0, thickness]);
    const id1 = pushV([a.x, ySideTop, a.z], [nx, 0, nz], [u0, vTop], [a.curv, a.ao, 0, thickness]);
    const id2 = pushV([b.x, ySideTop, b.z], [nx, 0, nz], [u1, vTop], [b.curv, b.ao, 0, thickness]);
    const id3 = pushV([b.x, ySideBot, b.z], [nx, 0, nz], [u1, vBot], [b.curv, b.ao, 0, thickness]);
    indices.push(id0, id1, id2, id0, id2, id3);
  }

  // Bevel strips
  if (hasBevel) {
    for (let i = 0; i < m; i++) {
      const j = (i + 1) % m;
      const a = profile[i];
      const b = profile[j];
      const ia = inset[i];
      const ib = inset[j];
      const [nx, nz] = segNorm[i];
      const u0 = a.uArc;
      const u1 = j === 0 ? 1 : b.uArc;
      const nt = norm3Js(nx * bevY, bevR, nz * bevY);
      const nb = norm3Js(nx * bevY, -bevR, nz * bevY);
      const aoA = Math.max(0.5, a.ao);
      const aoB = Math.max(0.5, b.ao);

      const t0 = pushV([a.x, ySideTop, a.z], nt, [u0, 0.9], [1, aoA, 0, thickness]);
      const t1 = pushV([ia[0], yTop, ia[1]], nt, [u0, 1.0], [1, aoA, 0, thickness]);
      const t2 = pushV([ib[0], yTop, ib[1]], nt, [u1, 1.0], [1, aoB, 0, thickness]);
      const t3 = pushV([b.x, ySideTop, b.z], nt, [u1, 0.9], [1, aoB, 0, thickness]);
      indices.push(t0, t1, t2, t0, t2, t3);

      const b0 = pushV([ia[0], yBot, ia[1]], nb, [u0, 0.0], [1, aoA, 0, thickness]);
      const b1 = pushV([a.x, ySideBot, a.z], nb, [u0, 0.1], [1, aoA, 0, thickness]);
      const b2 = pushV([b.x, ySideBot, b.z], nb, [u1, 0.1], [1, aoB, 0, thickness]);
      const b3 = pushV([ib[0], yBot, ib[1]], nb, [u1, 0.0], [1, aoB, 0, thickness]);
      indices.push(b0, b1, b2, b0, b2, b3);
    }
  }

  // Top & bottom caps + bore (with inner bore chamfer matching Rust solid kernel)
  const hasBore = bore > 1e-5;
  const boreBev = hasBevel && hasBore
    ? Math.min(bevR, bore * 0.25, (rF - bore) * 0.2)
    : 0;
  const capInR = bore + boreBev;

  if (hasBore) {
    const topIn = verts.length / VERTEX_STRIDE_FLOATS;
    for (const ang of capAngles) {
      const ix = capInR * Math.cos(ang);
      const iz = capInR * Math.sin(ang);
      const cIn = boreBev > 1e-6 ? 1.0 : 0.0;
      pushV([ix, yTop, iz], [0, 1, 0], [ix * uvScale + 0.5, iz * uvScale + 0.5], [cIn, 0.85, 0, thickness]);
    }
    const topOut = verts.length / VERTEX_STRIDE_FLOATS;
    for (let i = 0; i < m; i++) {
      const [ox, oz] = inset[i];
      const pt = profile[i];
      pushV(
        [ox, yTop, oz],
        [0, 1, 0],
        [ox * uvScale + 0.5, oz * uvScale + 0.5],
        [hasBevel ? 1 : pt.curv, pt.ao, 0, thickness],
      );
    }
    const botIn = verts.length / VERTEX_STRIDE_FLOATS;
    for (const ang of capAngles) {
      const ix = capInR * Math.cos(ang);
      const iz = capInR * Math.sin(ang);
      const cIn = boreBev > 1e-6 ? 1.0 : 0.0;
      pushV([ix, yBot, iz], [0, -1, 0], [ix * uvScale + 0.5, iz * uvScale + 0.5], [cIn, 0.85, 0, thickness]);
    }
    const botOut = verts.length / VERTEX_STRIDE_FLOATS;
    for (let i = 0; i < m; i++) {
      const [ox, oz] = inset[i];
      const pt = profile[i];
      pushV(
        [ox, yBot, oz],
        [0, -1, 0],
        [ox * uvScale + 0.5, oz * uvScale + 0.5],
        [hasBevel ? 1 : pt.curv, pt.ao, 0, thickness],
      );
    }
    for (let i = 0; i < m; i++) {
      const j = (i + 1) % m;
      indices.push(topIn + i, topIn + j, topOut + j, topIn + i, topOut + j, topOut + i);
      indices.push(botIn + i, botOut + j, botIn + j, botIn + i, botOut + i, botOut + j);
    }

    const yBoreTop = boreBev > 1e-6 ? yTop - boreBev : yTop;
    const yBoreBot = boreBev > 1e-6 ? yBot + boreBev : yBot;

    const boreBot = verts.length / VERTEX_STRIDE_FLOATS;
    for (let i = 0; i <= m; i++) {
      const ang = capAngles[i % m];
      const c = Math.cos(ang);
      const s = Math.sin(ang);
      pushV([bore * c, yBoreBot, bore * s], [-c, 0, -s], [i / m, 0], [-0.35, 0.45, 0, thickness]);
    }
    const boreTop = verts.length / VERTEX_STRIDE_FLOATS;
    for (let i = 0; i <= m; i++) {
      const ang = capAngles[i % m];
      const c = Math.cos(ang);
      const s = Math.sin(ang);
      pushV([bore * c, yBoreTop, bore * s], [-c, 0, -s], [i / m, 1], [-0.35, 0.45, 0, thickness]);
    }
    for (let i = 0; i < m; i++) {
      indices.push(boreBot + i, boreTop + i + 1, boreTop + i, boreBot + i, boreBot + i + 1, boreTop + i + 1);
    }

    if (boreBev > 1e-6) {
      const invS2 = Math.SQRT1_2;
      for (let side = 0; side < 2; side++) {
        const isTop = side === 0;
        const yInner = isTop ? yBoreTop : yBot;
        const yOuter = isTop ? yTop : yBoreBot;
        const rInner = isTop ? bore : capInR;
        const rOuter = isTop ? capInR : bore;
        const ny = isTop ? invS2 : -invS2;

        const ring0 = verts.length / VERTEX_STRIDE_FLOATS;
        for (let i = 0; i <= m; i++) {
          const ang = capAngles[i % m];
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          pushV([rInner * c, yInner, rInner * s], [-c * invS2, ny, -s * invS2], [i / m, 0], [1.0, 0.65, 0, thickness]);
        }
        const ring1 = verts.length / VERTEX_STRIDE_FLOATS;
        for (let i = 0; i <= m; i++) {
          const ang = capAngles[i % m];
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          pushV([rOuter * c, yOuter, rOuter * s], [-c * invS2, ny, -s * invS2], [i / m, 1], [1.0, 0.65, 0, thickness]);
        }
        for (let i = 0; i < m; i++) {
          indices.push(ring0 + i, ring1 + i + 1, ring1 + i, ring0 + i, ring0 + i + 1, ring1 + i + 1);
        }
      }
    }
  } else {
    const tc = pushV([0, yTop, 0], [0, 1, 0], [0.5, 0.5], [0, 1, 0, thickness]);
    const topOut = verts.length / VERTEX_STRIDE_FLOATS;
    for (let i = 0; i < m; i++) {
      const [ox, oz] = inset[i];
      const pt = profile[i];
      pushV(
        [ox, yTop, oz],
        [0, 1, 0],
        [ox * uvScale + 0.5, oz * uvScale + 0.5],
        [hasBevel ? 1 : pt.curv, pt.ao, 0, thickness],
      );
    }
    const bc = pushV([0, yBot, 0], [0, -1, 0], [0.5, 0.5], [0, 1, 0, thickness]);
    const botOut = verts.length / VERTEX_STRIDE_FLOATS;
    for (let i = 0; i < m; i++) {
      const [ox, oz] = inset[i];
      const pt = profile[i];
      pushV(
        [ox, yBot, oz],
        [0, -1, 0],
        [ox * uvScale + 0.5, oz * uvScale + 0.5],
        [hasBevel ? 1 : pt.curv, pt.ao, 0, thickness],
      );
    }
    for (let i = 0; i < m; i++) {
      const j = (i + 1) % m;
      indices.push(tc, topOut + j, topOut + i);
      indices.push(bc, botOut + i, botOut + j);
    }
  }

  return unpackPackedMesh(new Float32Array(verts), new Uint32Array(indices), 'js');
}

/**
 * Build a mechanical involute spur gear mesh with exact beveled crests (`curvature = 1`)
 * and tooth root cavities (`cavityAO = 0.35`).
 */
export function buildInvoluteGearWasm(opts = {}) {
  const teeth = opts.teeth ?? 16;
  const moduleM = opts.module ?? opts.moduleM ?? 0.05;
  const thickness = opts.thickness ?? 0.08;
  const boreR = opts.boreRadius ?? opts.boreR ?? 0.12;
  const bevel = opts.bevel ?? 0.008;
  const pressureDeg = opts.pressureDeg ?? 20.0;

  if (!Number.isInteger(teeth) || teeth < 4 || teeth > 256) {
    throw new RangeError(`Involute gear teeth must be an integer in 4..256, got ${teeth}`);
  }
  if (!Number.isFinite(moduleM) || moduleM <= 0) {
    throw new RangeError(`Involute gear module must be finite and > 0, got ${moduleM}`);
  }
  if (!Number.isFinite(thickness) || thickness <= 0) {
    throw new RangeError(`Involute gear thickness must be finite and > 0, got ${thickness}`);
  }
  if (!Number.isFinite(boreR) || boreR < 0) {
    throw new RangeError(`Involute gear boreRadius must be finite and >= 0, got ${boreR}`);
  }
  if (!Number.isFinite(bevel) || bevel < 0) {
    throw new RangeError(`Involute gear bevel must be finite and >= 0, got ${bevel}`);
  }
  if (!Number.isFinite(pressureDeg)) {
    throw new RangeError(`Involute gear pressureDeg must be finite, got ${pressureDeg}`);
  }

  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.solid);

  if (api) {
    const vertCount = api.involute_gear_mesh(
      teeth,
      moduleM,
      thickness,
      boreR,
      bevel,
      pressureDeg,
    );
    if (!vertCount) throw new RangeError('WASM involute_gear_mesh rejected parameters');
    const idxCount = api.get_index_count();
    const vPtr = api.get_verts_ptr();
    const iPtr = api.get_indices_ptr();
    const packed = new Float32Array(
      api.memory.buffer,
      vPtr,
      vertCount * VERTEX_STRIDE_FLOATS,
    ).slice();
    const indices = new Uint32Array(api.memory.buffer, iPtr, idxCount).slice();
    return unpackPackedMesh(packed, indices, 'wasm');
  }

  return buildInvoluteGearJs({ teeth, moduleM, thickness, boreR, bevel, pressureDeg });
}

/**
 * Pack an array of declarative SDF CSG op descriptors (or pass-through Float32Array)
 * into the 12-float-per-op layout expected by `gelatin-solid::sdf_grid_mesh`.
 */
export function packSdfOps(ops) {
  if (ops instanceof Float32Array) {
    if (ops.length === 0 || ops.length % SDF_OP_STRIDE !== 0) {
      throw new RangeError(`Packed SDF op buffer length must be a multiple of ${SDF_OP_STRIDE}`);
    }
    for (let i = 0; i < ops.length; i++) {
      if (!Number.isFinite(ops[i])) {
        throw new RangeError(`Packed SDF op buffer contains non-finite value at index ${i} (${ops[i]})`);
      }
    }
    const opCount = ops.length / SDF_OP_STRIDE;
    return { buffer: ops, opCount, rz: new Float32Array(opCount) };
  }
  if (!Array.isArray(ops) || ops.length === 0) {
    throw new RangeError('SDF ops must be a non-empty array or Float32Array');
  }
  const opCount = ops.length;
  const buf = new Float32Array(opCount * SDF_OP_STRIDE);
  const rz = new Float32Array(opCount);

  for (let i = 0; i < opCount; i++) {
    const o = ops[i];
    if (!o || typeof o !== 'object') {
      throw new TypeError(`SDF op[${i}] must be an object`);
    }
    const base = i * SDF_OP_STRIDE;
    const rawType = o.type !== undefined ? o.type : o.prim;
    const rawOp = o.op !== undefined ? o.op : o.combine;
    if (typeof rawType === 'string' && !(rawType in PRIM_NAME_MAP)) {
      throw new RangeError(`Unknown SDF type "${rawType}". Use one of: ${Object.keys(PRIM_NAME_MAP).join(', ')}`);
    }
    if (typeof rawOp === 'string' && !(rawOp in OP_NAME_MAP)) {
      throw new RangeError(`Unknown SDF op "${rawOp}". Use one of: ${Object.keys(OP_NAME_MAP).join(', ')}`);
    }
    const prim =
      typeof rawType === 'number' ? rawType : (PRIM_NAME_MAP[rawType ?? 'sphere'] ?? SDF_PRIM.SPHERE);
    const combine =
      typeof rawOp === 'number' ? rawOp : (OP_NAME_MAP[rawOp ?? 'union'] ?? SDF_OP.UNION);
    if (!Number.isInteger(prim) || prim < 0 || prim > 4) {
      throw new RangeError(`Invalid SDF primitive id ${prim} at op[${i}]`);
    }
    if (!Number.isInteger(combine) || combine < 0 || combine > 5) {
      throw new RangeError(`Invalid SDF combine op id ${combine} at op[${i}]`);
    }
    const pos = o.pos ?? o.center ?? o.a ?? [0, 0, 0];

    buf[base] = prim;
    buf[base + 1] = combine;
    buf[base + 2] = pos[0] ?? 0;
    buf[base + 3] = pos[1] ?? 0;
    buf[base + 4] = pos[2] ?? 0;

    if (prim === SDF_PRIM.SPHERE) {
      if (o.radius === undefined && o.r === undefined && o.params === undefined && o.size !== undefined) {
        throw new RangeError(`SDF sphere at op[${i}] expects "radius" (not "size")`);
      }
      buf[base + 5] = o.radius ?? o.r ?? o.params?.[0] ?? 0.5;
    } else if (prim === SDF_PRIM.BOX) {
      const h = o.halfExtents
        ?? (o.size ? [o.size[0] * 0.5, o.size[1] * 0.5, o.size[2] * 0.5] : null)
        ?? (o.params ? [o.params[0], o.params[1], o.params[2]] : [0.5, 0.5, 0.5]);
      buf[base + 5] = h[0];
      buf[base + 6] = h[1];
      buf[base + 7] = h[2];
      buf[base + 8] = o.round ?? o.bevel ?? 0;
    } else if (prim === SDF_PRIM.CYLINDER) {
      buf[base + 5] = o.radius ?? o.r ?? o.params?.[0] ?? 0.3;
      buf[base + 6] = o.halfHeight ?? (o.height != null ? o.height * 0.5 : (o.params?.[1] ?? 0.5));
      buf[base + 8] = o.round ?? 0;
    } else if (prim === SDF_PRIM.TORUS) {
      buf[base + 5] = o.majorRadius ?? o.radius ?? o.params?.[0] ?? 0.5;
      buf[base + 6] = o.minorRadius ?? o.tube ?? o.params?.[1] ?? 0.15;
    } else if (prim === SDF_PRIM.CAPSULE) {
      if (o.a && o.b) {
        buf[base + 2] = o.a[0];
        buf[base + 3] = o.a[1];
        buf[base + 4] = o.a[2];
        buf[base + 5] = o.b[0];
        buf[base + 6] = o.b[1];
        buf[base + 7] = o.b[2];
        buf[base + 8] = o.radius ?? o.r ?? 0.2;
      } else {
        buf[base + 5] = o.radius ?? o.r ?? o.params?.[0] ?? 0.2;
        buf[base + 6] = o.halfHeight ?? (o.height != null ? o.height * 0.5 : (o.params?.[1] ?? 0.4));
        buf[base + 8] = 0;
      }
    }

    const rot = o.rot ?? [0, 0, 0];
    buf[base + 9] = rot[0] ?? 0;
    buf[base + 10] = rot[1] ?? 0;
    rz[i] = rot[2] ?? 0;
    buf[base + 11] = o.k ?? o.smooth ?? o.smoothK ?? 0;

    for (let k = 0; k < SDF_OP_STRIDE; k++) {
      if (!Number.isFinite(buf[base + k])) {
        throw new RangeError(`SDF op[${i}] contains non-finite numeric parameter at slot ${k} (${buf[base + k]})`);
      }
    }
    if (!Number.isFinite(rz[i])) {
      throw new RangeError(`SDF op[${i}] contains non-finite rot[2] (${rz[i]})`);
    }
  }

  return { buffer: buf, opCount, rz };
}

function sminJs(a, b, k) {
  const f = Math.fround;
  const h = f(Math.max(0, f(k - Math.abs(f(a - b)))) / k);
  return f(Math.min(a, b) - f(f(f(h * h) * k) * 0.25));
}

function evalSdfJs(ops, opRz, opCount, pxIn, pyIn, pzIn) {
  const f = Math.fround;
  const px = f(pxIn);
  const py = f(pyIn);
  const pz = f(pzIn);
  let field = Infinity;
  for (let idx = 0; idx < opCount; idx++) {
    const b = idx * SDF_OP_STRIDE;
    const prim = ops[b] | 0;
    let qx = f(px - ops[b + 2]);
    let qy = f(py - ops[b + 3]);
    let qz = f(pz - ops[b + 4]);
    const rx = ops[b + 9];
    const ry = ops[b + 10];
    const rz = opRz ? opRz[idx] : 0;
    if (prim !== 4 && (rx !== 0 || ry !== 0 || rz !== 0)) {
      if (ry !== 0) {
        const s = f(Math.sin(-ry));
        const c = f(Math.cos(-ry));
        const nx = f(f(c * qx) + f(s * qz));
        const nz = f(f(-s * qx) + f(c * qz));
        qx = nx;
        qz = nz;
      }
      if (rx !== 0) {
        const s = f(Math.sin(-rx));
        const c = f(Math.cos(-rx));
        const ny = f(f(c * qy) - f(s * qz));
        const nz = f(f(s * qy) + f(c * qz));
        qy = ny;
        qz = nz;
      }
      if (rz !== 0) {
        const s = f(Math.sin(-rz));
        const c = f(Math.cos(-rz));
        const nx = f(f(c * qx) - f(s * qy));
        const ny = f(f(s * qx) + f(c * qy));
        qx = nx;
        qy = ny;
      }
    }

    let d = 1e6;
    if (prim === 0) {
      d = f(f(Math.sqrt(f(f(f(qx * qx) + f(qy * qy)) + f(qz * qz)))) - ops[b + 5]);
    } else if (prim === 1) {
      const dx = f(Math.abs(qx) - ops[b + 5]);
      const dy = f(Math.abs(qy) - ops[b + 6]);
      const dz = f(Math.abs(qz) - ops[b + 7]);
      const ox = Math.max(0, dx);
      const oy = Math.max(0, dy);
      const oz = Math.max(0, dz);
      d = f(
        f(
          f(Math.sqrt(f(f(f(ox * ox) + f(oy * oy)) + f(oz * oz)))) +
            Math.min(0, Math.max(dx, dy, dz)),
        ) - Math.max(0, ops[b + 8]),
      );
    } else if (prim === 2) {
      const dr = f(f(Math.sqrt(f(f(qx * qx) + f(qz * qz)))) - ops[b + 5]);
      const dy = f(Math.abs(qy) - ops[b + 6]);
      const ox = Math.max(0, dr);
      const oy = Math.max(0, dy);
      d = f(f(f(Math.sqrt(f(f(ox * ox) + f(oy * oy)))) + Math.min(0, Math.max(dr, dy))) - Math.max(0, ops[b + 8]));
    } else if (prim === 3) {
      const rxz = f(f(Math.sqrt(f(f(qx * qx) + f(qz * qz)))) - ops[b + 5]);
      d = f(f(Math.sqrt(f(f(rxz * rxz) + f(qy * qy)))) - ops[b + 6]);
    } else if (prim === 4) {
      if (ops[b + 8] > 0) {
        const bax = f(ops[b + 5] - ops[b + 2]);
        const bay = f(ops[b + 6] - ops[b + 3]);
        const baz = f(ops[b + 7] - ops[b + 4]);
        const baSq = Math.max(f(1e-12), f(f(f(bax * bax) + f(bay * bay)) + f(baz * baz)));
        const h = Math.max(0, Math.min(1, f(f(f(f(qx * bax) + f(qy * bay)) + f(qz * baz)) / baSq)));
        const dx = f(qx - f(bax * h));
        const dy = f(qy - f(bay * h));
        const dz = f(qz - f(baz * h));
        d = f(f(Math.sqrt(f(f(f(dx * dx) + f(dy * dy)) + f(dz * dz)))) - ops[b + 8]);
      } else {
        const cy = f(qy - Math.max(-ops[b + 6], Math.min(ops[b + 6], qy)));
        d = f(f(Math.sqrt(f(f(f(qx * qx) + f(cy * cy)) + f(qz * qz)))) - ops[b + 5]);
      }
    }

    if (idx === 0) {
      field = d;
      continue;
    }
    const mode = ops[b + 1] | 0;
    const k = ops[b + 11];
    if (mode === 0) field = k > 1e-6 ? sminJs(field, d, k) : Math.min(field, d);
    else if (mode === 1) field = k > 1e-6 ? -sminJs(-field, d, k) : Math.max(field, -d);
    else if (mode === 2) field = k > 1e-6 ? -sminJs(-field, -d, k) : Math.max(field, d);
    else if (mode === 3) field = sminJs(field, d, Math.max(f(1e-4), k));
    else if (mode === 4) field = -sminJs(-field, d, Math.max(f(1e-4), k));
    else if (mode === 5) field = -sminJs(-field, -d, Math.max(f(1e-4), k));
  }
  return field;
}

function sdfNormalJs(ops, opRz, opCount, x, y, z, eps) {
  const f = Math.fround;
  const d0 = evalSdfJs(ops, opRz, opCount, f(x + eps), f(y - eps), f(z - eps));
  const d1 = evalSdfJs(ops, opRz, opCount, f(x - eps), f(y - eps), f(z + eps));
  const d2 = evalSdfJs(ops, opRz, opCount, f(x - eps), f(y + eps), f(z - eps));
  const d3 = evalSdfJs(ops, opRz, opCount, f(x + eps), f(y + eps), f(z + eps));
  return norm3Js(d0 - d1 - d2 + d3, -d0 - d1 + d2 + d3, -d0 + d1 - d2 + d3);
}

function buildSdfMeshJs(ops, opRz, opCount, res, boundsHalfIn) {
  const f32 = Math.fround;
  const boundsHalf = f32(boundsHalfIn);
  const n = res + 1;
  const nn = n * n;
  const total = n * nn;
  const step = f32(f32(2 * boundsHalf) / res);
  const invSpan = f32(0.5 / boundsHalf);
  const stride = [1, n, nn];

  const field = new Float32Array(total);
  for (let z = 0; z < n; z++) {
    const wz = f32(f32(z * step) - boundsHalf);
    const zOff = z * nn;
    for (let y = 0; y < n; y++) {
      const wy = f32(f32(y * step) - boundsHalf);
      const yzOff = zOff + y * n;
      for (let x = 0; x < n; x++) {
        const wx = f32(f32(x * step) - boundsHalf);
        const d = evalSdfJs(ops, opRz, opCount, wx, wy, wz);
        field[yzOff + x] = d === 0 ? 1e-7 : d;
      }
    }
  }

  const ids = new Int32Array(total).fill(-1);
  const verts = [];
  const indices = [];
  const gradEps = f32(Math.max(1e-4, step * 0.15));
  const lapH = f32(Math.max(1e-4, step * 0.35));
  const invLapH2 = f32(1 / f32(lapH * lapH));
  const aoStep = f32(boundsHalf * 0.12);
  const thickProbe = f32(boundsHalf * 0.25);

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
          const d = evalSdfJs(ops, opRz, opCount, px, py, pz);
          const g = sdfNormalJs(ops, opRz, opCount, px, py, pz, gradEps);
          px = Math.max(x0, Math.min(f32(x0 + step), f32(px - f32(d * g[0]))));
          py = Math.max(y0, Math.min(f32(y0 + step), f32(py - f32(d * g[1]))));
          pz = Math.max(z0, Math.min(f32(z0 + step), f32(pz - f32(d * g[2]))));
        }

        const nrm = sdfNormalJs(ops, opRz, opCount, px, py, pz, gradEps);
        const f0 = evalSdfJs(ops, opRz, opCount, px, py, pz);
        const lap =
          (evalSdfJs(ops, opRz, opCount, px + lapH, py, pz) +
            evalSdfJs(ops, opRz, opCount, px - lapH, py, pz) +
            evalSdfJs(ops, opRz, opCount, px, py + lapH, pz) +
            evalSdfJs(ops, opRz, opCount, px, py - lapH, pz) +
            evalSdfJs(ops, opRz, opCount, px, py, pz + lapH) +
            evalSdfJs(ops, opRz, opCount, px, py, pz - lapH) -
            6 * f0) *
          invLapH2;
        const rawCurv = 0.5 * lap * (boundsHalf * 0.35);
        const curv = Math.max(-1, Math.min(1, rawCurv / (1 + Math.abs(rawCurv) * 0.5)));

        let occ = 0;
        let weight = 1;
        for (let tap = 1; tap <= 6; tap++) {
          const dist = aoStep * tap;
          const sd = evalSdfJs(ops, opRz, opCount, px + nrm[0] * dist, py + nrm[1] * dist, pz + nrm[2] * dist);
          occ += (Math.max(0, dist - sd) / dist) * weight;
          weight *= 0.65;
        }
        const cavityAO = Math.max(0.05, Math.min(1, 1 - occ * 0.55));
        const innerD = evalSdfJs(
          ops,
          opRz,
          opCount,
          px - nrm[0] * thickProbe,
          py - nrm[1] * thickProbe,
          pz - nrm[2] * thickProbe,
        );
        const thickness = Math.max(0.05, Math.min(1, -innerD / thickProbe));

        const ax = Math.abs(nrm[0]);
        const ay = Math.abs(nrm[1]);
        const az = Math.abs(nrm[2]);
        const u = (ax >= ay && ax >= az ? pz : px) * invSpan + 0.5;
        const v = (ay >= ax && ay >= az ? pz : py) * invSpan + 0.5;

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

  if (indices.length === 0) {
    throw new RangeError('SDF surface is empty within the given bounds');
  }

  return unpackPackedMesh(new Float32Array(verts), new Uint32Array(indices), 'js');
}

/**
 * Evaluate a declarative SDF CSG op list (or flat Float32Array) and extract a Surface Nets mesh
 * with analytical SDF normals, Laplacian curvature, and 6-tap SDF ambient occlusion.
 */
export function buildSdfMeshWasm(ops, opts = {}) {
  const { buffer, opCount, rz } = packSdfOps(ops);
  const res = opts.resolution ?? opts.res ?? 32;
  const boundsHalf = opts.boundsHalf ?? 1.5;

  if (!Number.isInteger(res) || res < 4 || res > 96) {
    throw new RangeError(`SDF resolution must be an integer in 4..96, got ${res}`);
  }
  if (!Number.isFinite(boundsHalf) || boundsHalf <= 0) {
    throw new RangeError(`SDF boundsHalf must be finite and > 0, got ${boundsHalf}`);
  }
  if (opCount < 1 || opCount > 256) {
    throw new RangeError(`SDF op count must be in 1..256, got ${opCount}`);
  }

  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.solid);

  if (api) {
    const opPtr = api.reserve_ops(buffer.length);
    if (!opPtr) throw new RangeError(`WASM reserve_ops failed for ${opCount} ops`);
    new Float32Array(api.memory.buffer, opPtr, buffer.length).set(buffer);
    if (rz && typeof api.reserve_op_rz === 'function') {
      const rzPtr = api.reserve_op_rz(opCount);
      if (rzPtr) {
        new Float32Array(api.memory.buffer, rzPtr, opCount).set(rz);
      }
    }
    const vertCount = api.sdf_grid_mesh(res, boundsHalf, opCount);
    if (!vertCount) throw new RangeError('WASM sdf_grid_mesh produced empty surface or invalid args');
    const idxCount = api.get_index_count();
    const vPtr = api.get_verts_ptr();
    const iPtr = api.get_indices_ptr();
    const packed = new Float32Array(
      api.memory.buffer,
      vPtr,
      vertCount * VERTEX_STRIDE_FLOATS,
    ).slice();
    const indices = new Uint32Array(api.memory.buffer, iPtr, idxCount).slice();
    return unpackPackedMesh(packed, indices, 'wasm');
  }

  return buildSdfMeshJs(buffer, rz, opCount, res, boundsHalf);
}

// ============================================================================
// 3. Spatial Kernels: Poisson-Disk Scatter, SAP AABB Overlaps, Capsule Sweep
// ============================================================================

function mulberry32(seed) {
  let s = (seed >>> 0) || 0x9e3779b9;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleGridSlopeJs(grid, side, worldSize, x, z) {
  const cell = worldSize / (side - 1);
  const half = worldSize * 0.5;
  const xm = Math.max(-half, x - cell);
  const xp = Math.min(half, x + cell);
  const zm = Math.max(-half, z - cell);
  const zp = Math.min(half, z + cell);
  const gx =
    (sampleGridBilinearJs(grid, side, worldSize, xp, z) -
      sampleGridBilinearJs(grid, side, worldSize, xm, z)) /
    Math.max(1e-5, xp - xm);
  const gz =
    (sampleGridBilinearJs(grid, side, worldSize, x, zp) -
      sampleGridBilinearJs(grid, side, worldSize, x, zm)) /
    Math.max(1e-5, zp - zm);
  return Math.hypot(gx, gz);
}

function poissonScatterJs({
  countMax,
  minDist,
  worldSize,
  seed,
  mask,
  maskSide,
  minH,
  maxH,
  maxSlope,
}) {
  const useMask = Boolean(mask && maskSide >= 2 && mask.length >= maskSide * maskSide);
  const half = worldSize * 0.5;
  const minDistSq = minDist * minDist;
  const idealCell = minDist / Math.SQRT2;
  const gw = Math.max(1, Math.min(512, Math.ceil(worldSize / idealCell)));
  const cell = worldSize / gw;
  const invCell = 1 / cell;
  const rad = Math.max(1, Math.min(3, Math.ceil(minDist * invCell)));

  const head = new Int32Array(gw * gw).fill(-1);
  const next = [];
  const points = [];
  const active = [];
  const rand = mulberry32(seed);

  const passesMask = (x, z) => {
    if (!useMask) return true;
    const h = sampleGridBilinearJs(mask, maskSide, worldSize, x, z);
    if (h < minH || h > maxH) return false;
    if (maxSlope >= 0 && sampleGridSlopeJs(mask, maskSide, worldSize, x, z) > maxSlope) return false;
    return true;
  };

  const isClear = (x, z) => {
    const gx = Math.max(0, Math.min(gw - 1, Math.floor((x + half) * invCell)));
    const gz = Math.max(0, Math.min(gw - 1, Math.floor((z + half) * invCell)));
    const xLo = Math.max(0, gx - rad);
    const xHi = Math.min(gw - 1, gx + rad);
    const zLo = Math.max(0, gz - rad);
    const zHi = Math.min(gw - 1, gz + rad);
    for (let cz = zLo; cz <= zHi; cz++) {
      const row = cz * gw;
      for (let cx = xLo; cx <= xHi; cx++) {
        let p = head[row + cx];
        while (p >= 0) {
          const dx = points[p * 2] - x;
          const dz = points[p * 2 + 1] - z;
          if (dx * dx + dz * dz < minDistSq) return false;
          p = next[p];
        }
      }
    }
    return true;
  };

  const insert = (x, z) => {
    const id = points.length / 2;
    points.push(x, z);
    const gx = Math.max(0, Math.min(gw - 1, Math.floor((x + half) * invCell)));
    const gz = Math.max(0, Math.min(gw - 1, Math.floor((z + half) * invCell)));
    const cIdx = gz * gw + gx;
    next.push(head[cIdx]);
    head[cIdx] = id;
    active.push(id);
  };

  const maxSeeds = useMask ? 32 : 4;
  for (let attempt = 0; attempt < maxSeeds && points.length / 2 < countMax; attempt++) {
    let seeded = false;
    for (let t = 0; t < 64; t++) {
      const x = (rand() - 0.5) * worldSize;
      const z = (rand() - 0.5) * worldSize;
      if (passesMask(x, z) && isClear(x, z)) {
        insert(x, z);
        seeded = true;
        break;
      }
    }
    if (!seeded) continue;

    while (active.length > 0 && points.length / 2 < countMax) {
      const slot = Math.min(active.length - 1, Math.floor(rand() * active.length));
      const base = active[slot];
      const bx = points[base * 2];
      const bz = points[base * 2 + 1];
      let accepted = false;
      for (let k = 0; k < 30; k++) {
        const ang = rand() * Math.PI * 2;
        const r = minDist * Math.sqrt(1 + 3 * rand());
        const cx = bx + r * Math.cos(ang);
        const cz = bz + r * Math.sin(ang);
        if (cx < -half || cx > half || cz < -half || cz > half) continue;
        if (passesMask(cx, cz) && isClear(cx, cz)) {
          insert(cx, cz);
          accepted = true;
          if (points.length / 2 >= countMax) break;
        }
      }
      if (!accepted) {
        active[slot] = active[active.length - 1];
        active.pop();
      }
    }
  }

  return {
    points: new Float32Array(points),
    count: points.length / 2,
    backend: 'js',
  };
}

/**
 * Bridson fast 2D Poisson-disk scatter returning `[x, z]` float pairs,
 * optionally filtered by a height/slope terrain mask.
 */
export function poissonScatterWasm(opts = {}) {
  const countMax = opts.countMax ?? opts.maxCount ?? 256;
  const minDist = opts.minDist ?? 1.0;
  const worldSize = opts.worldSize ?? 32.0;
  const seed = (opts.seed ?? 42) >>> 0;
  const mask = opts.mask ?? null;
  const maskSide = opts.maskSide ?? (mask ? Math.sqrt(mask.length) : 0);

  if (!Number.isInteger(countMax) || countMax < 1) {
    throw new RangeError(`poissonScatterWasm: countMax must be an integer >= 1, got ${countMax}`);
  }
  if (!Number.isFinite(minDist) || minDist <= 0) {
    throw new RangeError(`poissonScatterWasm: minDist must be finite and > 0, got ${minDist}`);
  }
  if (!Number.isFinite(worldSize) || worldSize <= 0) {
    throw new RangeError(`poissonScatterWasm: worldSize must be finite and > 0, got ${worldSize}`);
  }
  if (mask && (!Number.isInteger(maskSide) || maskSide < 2 || mask.length < maskSide * maskSide)) {
    throw new RangeError(`Scatter mask has ${mask.length} values, which is not a ${maskSide} x ${maskSide} square`);
  }

  const rawMinH = opts.minHeight ?? opts.minH ?? -1e9;
  const rawMaxH = opts.maxHeight ?? opts.maxH ?? 1e9;
  const rawMaxSlope = opts.maxSlope ?? -1;
  if (Number.isNaN(rawMinH) || Number.isNaN(rawMaxH) || Number.isNaN(rawMaxSlope)) {
    throw new RangeError('poissonScatterWasm: minHeight, maxHeight, and maxSlope must not be NaN');
  }
  const finite = (v) => Math.max(-3e38, Math.min(3e38, v));
  const minH = finite(rawMinH);
  const maxH = finite(rawMaxH);
  const maxSlope = finite(rawMaxSlope);
  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.spatial);

  // Fall back transparently to JS when countMax exceeds WASM kernel capacity (MAX_SCATTER = 131072)
  if (api && countMax <= 131072) {
    if (mask && maskSide >= 2 && typeof api.reserve_scatter_mask === 'function') {
      const n = maskSide * maskSide;
      const mPtr = api.reserve_scatter_mask(maskSide);
      if (!mPtr) {
        throw new RangeError(`Scatter mask ${maskSide} x ${maskSide} is too large for the WASM kernel (max 513 x 513)`);
      }
      new Float32Array(api.memory.buffer, mPtr, n).set(
        mask instanceof Float32Array && mask.length === n
          ? mask
          : Float32Array.from(mask.slice(0, n)),
      );
      api.set_scatter_filter(maskSide, minH, maxH, maxSlope);
    } else if (typeof api.set_scatter_filter === 'function') {
      api.set_scatter_filter(0, 0, 0, -1);
    }

    const count = api.poisson_scatter(countMax, minDist, worldSize, seed);
    const ptr = api.get_scatter_ptr();
    const points = count > 0 ? new Float32Array(api.memory.buffer, ptr, count * 2).slice() : new Float32Array(0);
    return { points, count, backend: 'wasm' };
  }

  return poissonScatterJs({
    countMax,
    minDist,
    worldSize,
    seed,
    mask,
    maskSide,
    minH,
    maxH,
    maxSlope,
  });
}

function packAabbs(aabbs) {
  if (aabbs instanceof Float32Array) {
    return { flat: aabbs, count: Math.floor(aabbs.length / 6) };
  }
  const count = aabbs.length;
  const flat = new Float32Array(count * 6);
  for (let i = 0; i < count; i++) {
    const b = aabbs[i];
    const off = i * 6;
    if (Array.isArray(b)) {
      flat[off] = b[0];
      flat[off + 1] = b[1];
      flat[off + 2] = b[2];
      flat[off + 3] = b[3];
      flat[off + 4] = b[4];
      flat[off + 5] = b[5];
    } else {
      flat[off] = b.min[0];
      flat[off + 1] = b.min[1];
      flat[off + 2] = b.min[2];
      flat[off + 3] = b.max[0];
      flat[off + 4] = b.max[1];
      flat[off + 5] = b.max[2];
    }
  }
  return { flat, count };
}

function unpackOverlaps(raw, count, backend, truncated = false) {
  const pairs = new Array(count);
  for (let k = 0; k < count; k++) {
    const off = k * 5;
    pairs[k] = {
      i: raw[off] | 0,
      j: raw[off + 1] | 0,
      pen: [raw[off + 2], raw[off + 3], raw[off + 4]],
    };
  }
  return { count, raw, pairs, truncated, backend };
}

function checkOverlapsJs(flat, count, clearance) {
  if (count < 2) return unpackOverlaps(new Float32Array(0), 0, 'js');
  const order = Array.from({ length: count }, (_, i) => i);
  order.sort((a, b) => flat[a * 6] - flat[b * 6] || a - b);

  const out = [];
  for (let oi = 0; oi < count; oi++) {
    const ia = order[oi];
    const ba = ia * 6;
    const ax0 = flat[ba], ay0 = flat[ba + 1], az0 = flat[ba + 2];
    const ax1 = flat[ba + 3], ay1 = flat[ba + 4], az1 = flat[ba + 5];
    const limitX = ax1 + clearance;

    for (let oj = oi + 1; oj < count; oj++) {
      const ib = order[oj];
      const bb = ib * 6;
      const bx0 = flat[bb];
      if (bx0 >= limitX) break;
      const by0 = flat[bb + 1], bz0 = flat[bb + 2];
      const bx1 = flat[bb + 3], by1 = flat[bb + 4], bz1 = flat[bb + 5];

      const oxP = limitX - bx0;
      const oxN = bx1 + clearance - ax0;
      if (oxP <= 0 || oxN <= 0) continue;
      const oyP = ay1 + clearance - by0;
      const oyN = by1 + clearance - ay0;
      if (oyP <= 0 || oyN <= 0) continue;
      const ozP = az1 + clearance - bz0;
      const ozN = bz1 + clearance - az0;
      if (ozP <= 0 || ozN <= 0) continue;

      const px = oxP <= oxN ? -oxP : oxN;
      const py = oyP <= oyN ? -oyP : oyN;
      const pz = ozP <= ozN ? -ozP : ozN;
      const apx = Math.abs(px), apy = Math.abs(py), apz = Math.abs(pz);

      let mx = 0, my = 0, mz = 0;
      if (apx <= apy && apx <= apz) mx = px;
      else if (apy <= apz) my = py;
      else mz = pz;

      if (ia < ib) {
        out.push(ia, ib, mx, my, mz);
      } else {
        out.push(ib, ia, -mx, -my, -mz);
      }
    }
  }
  const raw = new Float32Array(out);
  return unpackOverlaps(raw, out.length / 5, 'js');
}

/**
 * Detect overlapping AABBs within `clearance` using Sweep-and-Prune.
 * Returns `{ count, raw: Float32Array(count*5), pairs: [{i, j, pen}], backend }`.
 */
export function checkOverlapsWasm(aabbs, opts = {}) {
  const { flat, count: packedCount } = packAabbs(aabbs);
  const count = opts.count ?? packedCount;
  const clearance = opts.clearance ?? 0.0;

  if (!Number.isInteger(count) || count < 0 || count > packedCount) {
    throw new RangeError(`checkOverlapsWasm: count (${count}) must be an integer in 0..${packedCount}`);
  }
  if (!Number.isFinite(clearance)) {
    throw new RangeError(`checkOverlapsWasm: clearance must be a finite number, got ${clearance}`);
  }

  // Validate coordinates: reject NaN loudly; clamp ±Infinity slabs to finite ±1e30
  let workFlat = flat;
  const totalFloats = count * 6;
  let hasInf = false;
  for (let k = 0; k < totalFloats; k++) {
    const v = flat[k];
    if (Number.isNaN(v)) {
      throw new RangeError(`checkOverlapsWasm: AABB ${Math.floor(k / 6)} contains NaN at coordinate ${k % 6}`);
    }
    if (!Number.isFinite(v)) hasInf = true;
  }
  if (hasInf) {
    workFlat = new Float32Array(totalFloats);
    for (let k = 0; k < totalFloats; k++) {
      const v = flat[k];
      workFlat[k] = Number.isFinite(v) ? v : (v > 0 ? 1e30 : -1e30);
    }
  }

  if (count < 2) {
    return unpackOverlaps(new Float32Array(0), 0, loadedKernels.spatial && !opts.forceJs ? 'wasm' : 'js', false);
  }
  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.spatial);

  // Fall back transparently to JS when count exceeds WASM MAX_AABBS (65536)
  if (api && count <= 65536) {
    const ptr = api.reserve_aabbs(count);
    if (!ptr) throw new RangeError(`WASM reserve_aabbs failed for count=${count}`);
    new Float32Array(api.memory.buffer, ptr, totalFloats).set(workFlat.subarray(0, totalFloats));
    const pairCount = api.check_overlaps(count, clearance);
    const truncated = typeof api.was_overlaps_truncated === 'function'
      ? api.was_overlaps_truncated() !== 0
      : pairCount >= 262144;
    if (truncated) {
      if (typeof console !== 'undefined' && console.warn) {
        console.warn(`checkOverlapsWasm: overlap pair count exceeded WASM buffer cap (${pairCount} pairs returned); result is truncated.`);
      }
    }
    const outPtr = api.get_overlaps_ptr();
    const raw =
      pairCount > 0
        ? new Float32Array(api.memory.buffer, outPtr, pairCount * 5).slice()
        : new Float32Array(0);
    return unpackOverlaps(raw, pairCount, 'wasm', truncated);
  }

  return checkOverlapsJs(workFlat, count, clearance);
}

function segmentHitsAabbXzJs(ax, az, bx, bz, minX, maxX, minZ, maxZ) {
  const dx = bx - ax;
  const dz = bz - az;
  let tMin = 0;
  let tMax = 1;
  if (Math.abs(dx) < 1e-12) {
    if (ax < minX || ax > maxX) return null;
  } else {
    const inv = 1 / dx;
    let t0 = (minX - ax) * inv;
    let t1 = (maxX - ax) * inv;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > tMin) tMin = t0;
    if (t1 < tMax) tMax = t1;
    if (tMin > tMax) return null;
  }
  if (Math.abs(dz) < 1e-12) {
    if (az < minZ || az > maxZ) return null;
  } else {
    const inv = 1 / dz;
    let t0 = (minZ - az) * inv;
    let t1 = (maxZ - az) * inv;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > tMin) tMin = t0;
    if (t1 < tMax) tMax = t1;
    if (tMin > tMax) return null;
  }
  return tMin;
}

/**
 * Swept upright capsule reachability & step-height check across a terrain heightfield
 * plus an optional list of bridge/obstacle AABBs.
 * Returns `{ fraction, reachable, backend }`.
 */
export function capsuleSweepHeightfieldWasm(heightfield, side, opts = {}) {
  if (!heightfield || !Number.isInteger(side) || side < 3 || side > 513) {
    throw new RangeError(`capsuleSweepHeightfieldWasm: side must be an integer in 3..513, got ${side}`);
  }
  const n = side * side;
  if (heightfield.length < n) {
    throw new RangeError(`capsuleSweepHeightfieldWasm: heightfield length ${heightfield.length} < ${n}`);
  }
  const worldSize = opts.worldSize ?? side - 1;
  const start = opts.from ?? opts.start ?? [0, 0];
  const end = opts.to ?? opts.end ?? [0, 0];
  const x0 = opts.x0 ?? start[0];
  const z0 = opts.z0 ?? start[start.length - 1];
  const x1 = opts.x1 ?? end[0];
  const z1 = opts.z1 ?? end[end.length - 1];
  const radius = opts.radius ?? 0.4;
  const maxStepHeight = opts.maxStepHeight ?? 0.5;
  if (!Number.isFinite(worldSize) || worldSize <= 0) {
    throw new RangeError(`capsuleSweepHeightfieldWasm: worldSize must be finite and > 0, got ${worldSize}`);
  }
  if (!Number.isFinite(x0) || !Number.isFinite(z0) || !Number.isFinite(x1) || !Number.isFinite(z1)) {
    throw new RangeError(`capsuleSweepHeightfieldWasm: start/end coordinates must be finite`);
  }
  if (!Number.isFinite(radius) || radius <= 0) {
    throw new RangeError(`capsuleSweepHeightfieldWasm: radius must be finite and > 0, got ${radius}`);
  }
  if (!Number.isFinite(maxStepHeight) || maxStepHeight < 0) {
    throw new RangeError(`capsuleSweepHeightfieldWasm: maxStepHeight must be finite and >= 0, got ${maxStepHeight}`);
  }
  const bridges = opts.bridges ?? opts.aabbs ?? [];
  const { flat: bridgeFlat, count: bridgeCount } = packAabbs(bridges);
  const api = opts.forceJs ? null : (opts.kernel ?? loadedKernels.spatial);

  if (api && typeof api.reserve_heightfield === 'function') {
    const hfPtr = api.reserve_heightfield(side);
    if (!hfPtr) throw new RangeError(`WASM reserve_heightfield failed for side=${side}`);
    new Float32Array(api.memory.buffer, hfPtr, n).set(
      heightfield instanceof Float32Array && heightfield.length === n
        ? heightfield
        : Float32Array.from(heightfield.slice(0, n)),
    );
    if (bridgeCount > 0) {
      const bPtr = api.reserve_aabbs(bridgeCount);
      if (!bPtr) throw new RangeError(`WASM reserve_aabbs failed for bridges=${bridgeCount}`);
      new Float32Array(api.memory.buffer, bPtr, bridgeCount * 6).set(
        bridgeFlat.subarray(0, bridgeCount * 6),
      );
    }
    const fraction = api.capsule_sweep_heightfield(
      side,
      worldSize,
      bridgeCount,
      x0,
      z0,
      x1,
      z1,
      radius,
      maxStepHeight,
    );
    return { fraction, reachable: fraction >= 1.0, backend: 'wasm' };
  }

  // Pure-JS fallback (matches Rust kernel step sizing & continuous segment-vs-box wall test)
  const capsuleH = Math.max(1.5, radius * 2 + maxStepHeight * 2);
  let curY = sampleGridBilinearJs(heightfield, side, worldSize, x0, z0);
  for (let b = 0; b < bridgeCount; b++) {
    const off = b * 6;
    if (
      x0 >= bridgeFlat[off] - radius &&
      x0 <= bridgeFlat[off + 3] + radius &&
      z0 >= bridgeFlat[off + 2] - radius &&
      z0 <= bridgeFlat[off + 5] + radius
    ) {
      const maxY = bridgeFlat[off + 4];
      if (maxY > curY && maxY <= curY + maxStepHeight * 2) curY = maxY;
    }
  }
  const dx = x1 - x0;
  const dz = z1 - z0;
  const dist = Math.hypot(dx, dz);
  if (dist < 1e-6) return { fraction: 1.0, reachable: true, backend: 'js' };

  const cellSize = worldSize / (side - 1);
  const stepLen = Math.max(0.05, Math.min(1.0, Math.min(radius * 0.5, cellSize * 0.5)));
  const steps = Math.max(1, Math.min(2048, Math.ceil(dist / stepLen)));
  const ds = dist / steps;
  const maxSlope = Math.max(0.85, maxStepHeight / Math.max(0.15, radius));

  let prevX = x0;
  let prevZ = z0;

  for (let s = 1; s <= steps; s++) {
    const t = s / steps;
    const x = x0 + dx * t;
    const z = z0 + dz * t;

    // Continuous segment test against expanded obstacle AABBs prevents wall tunneling.
    let earliestHit = null;
    for (let b = 0; b < bridgeCount; b++) {
      const off = b * 6;
      const minY = bridgeFlat[off + 1];
      const maxY = bridgeFlat[off + 4];
      if (maxY > curY + maxStepHeight && minY < curY + capsuleH) {
        const hitT = segmentHitsAabbXzJs(
          prevX,
          prevZ,
          x,
          z,
          bridgeFlat[off] - radius,
          bridgeFlat[off + 3] + radius,
          bridgeFlat[off + 2] - radius,
          bridgeFlat[off + 5] + radius,
        );
        if (hitT !== null && (earliestHit === null || hitT < earliestHit)) {
          earliestHit = hitT;
        }
      }
    }
    if (earliestHit !== null) {
      const frac = ((s - 1) + earliestHit) / steps;
      return { fraction: frac, reachable: false, backend: 'js' };
    }

    let supportY = sampleGridBilinearJs(heightfield, side, worldSize, x, z);
    let onBridge = false;
    for (let b = 0; b < bridgeCount; b++) {
      const off = b * 6;
      if (
        x < bridgeFlat[off] - radius ||
        x > bridgeFlat[off + 3] + radius ||
        z < bridgeFlat[off + 2] - radius ||
        z > bridgeFlat[off + 5] + radius
      ) {
        continue;
      }
      const minY = bridgeFlat[off + 1];
      const maxY = bridgeFlat[off + 4];
      if (maxY <= curY + maxStepHeight) {
        if (maxY > supportY) {
          supportY = maxY;
          onBridge = true;
        }
      } else if (minY < curY + capsuleH) {
        const frac = (s - 1) / steps;
        return { fraction: frac, reachable: false, backend: 'js' };
      }
    }
    const dy = supportY - curY;
    if (dy > maxStepHeight || (!onBridge && dy > 0 && dy / ds > maxSlope)) {
      const frac = (s - 1) / steps;
      return { fraction: frac, reachable: false, backend: 'js' };
    }
    curY = supportY;
    prevX = x;
    prevZ = z;
  }

  return { fraction: 1.0, reachable: true, backend: 'js' };
}
