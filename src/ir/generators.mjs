// From a document entry ({ generator, params }) to a real mesh. Every reader of a document (planning, checking,
// stills, scene building) gets its meshes here, so they all see the same shape and size.
//
// The geom functions own their options, defaults and value checks. This file only maps document keys onto their
// positional arguments and limits how much work one entry may ask for.

import {
  bevelBox, sphere, cylinder, torus, plane, panel, lathe, extrude2D, loftSpline, tubeSpline, sweep,
  convexHull3D, involuteGear, sdfMesh, terrainMesh, text3D, raw,
} from '../geom/index.mjs';
import { GEAR_OPTS } from '../geom/gear.mjs';
import { EXTRUDE2D_OPTS, LATHE_OPTS, LOFT_OPTS, SWEEP_OPTS, TUBE_OPTS } from '../geom/parametric.mjs';
import { SDF_MESH_OPTS } from '../geom/sdf-mesh.mjs';
import { sdfFromOps } from '../geom/sdf-ops.mjs';
import { TERRAIN_OPTS } from '../geom/terrain.mjs';
import { TEXT3D_OPTS } from '../geom/text3d.mjs';
import { computeBounds, didYouMean, mat4, normalizeTransform, stableStringify } from '../core/index.mjs';
import { meshProblems } from './mesh-check.mjs';

/** Largest values one entry may ask for. They keep a single object from stalling or exhausting the process. */
export const GENERATOR_LIMITS = Object.freeze({
  maxSegments: 256,
  maxMinorSegments: 128,
  maxSubdivisions: 8,
  maxTeeth: 2048,
  maxSpokes: 64,
  maxToothSteps: 8,
  maxSdfResolution: 192,
  maxSdfPrimitives: 256,
  maxTerrainSide: 257,
  maxSplinePoints: 2048,
  maxLoftRings: 256,
  maxProfilePoints: 512,
  maxTextLength: 256,
  maxRawFloats: 1_500_000,
});
const L = GENERATOR_LIMITS;

function defaultTerrain(side, seed = 42, amplitude = 2) {
  const heights = new Float32Array(side * side);
  const ph1 = (seed * 0.713) % (Math.PI * 2);
  const ph2 = (seed * 1.371) % (Math.PI * 2);
  for (let iz = 0; iz < side; iz++) {
    const v = iz / (side - 1) - 0.5;
    for (let ix = 0; ix < side; ix++) {
      const u = ix / (side - 1) - 0.5;
      const r = Math.hypot(u, v) * 2;
      const hill = Math.max(0, 1 - r * r * 0.65);
      const waves = 0.55 * Math.sin(u * 6.5 + ph1) * Math.cos(v * 6.5 + ph2) + 0.25 * Math.sin((u + v) * 11);
      heights[iz * side + ix] = amplitude * (0.45 * hill + 0.35 * (waves * 0.5 + 0.5));
    }
  }
  return heights;
}

const sdfCells = ({ resolution = 32 }) => {
  const r = Array.isArray(resolution) ? resolution : [resolution, resolution, resolution];
  return r[0] * r[1] * r[2];
};
const count = (list) => (Array.isArray(list) ? list.length : 0);

/**
 * keys:    every parameter: the positional arguments of the geom function and its own list of options
 * aliases: other spellings, replaced by the real name when a document is read
 * size:    the parameters that a `size` value sets
 * caps:    allowed [min, max] of a number, or of each number in an array
 * lengths: longest allowed list or text
 * work:    rough cost of building, checking and drawing the object once, in microseconds on an ordinary computer
 */
const GENERATORS = {
  bevelBox: {
    keys: ['width', 'height', 'length', 'bevel', 'bevelSegs', 'omitFaces', 'uvMode'],
    aliases: { w: 'width', h: 'height', thickness: 'height', deckThickness: 'height', depth: 'length', d: 'length' },
    size: ['width', 'height', 'length'],
    caps: { bevelSegs: [0, L.maxSubdivisions] },
    work: ({ bevelSegs = 1 }) => 3 * (12 + 48 * (bevelSegs + 1) ** 2),
    // The geom default bevel is 4 cm, which rounds a thin plank into a rod. Documents get 4% of the thinnest side.
    build: ({ width = 1, height = 1, length = 1, bevel = Math.max(0, Math.min(width, height, length) * 0.04), bevelSegs = 1, omitFaces, uvMode }) => {
      const opts = {};
      if (omitFaces !== undefined) opts.omitFaces = omitFaces;
      if (uvMode !== undefined) opts.uvMode = uvMode;
      return bevelBox(width, height, length, bevel, bevelSegs, Object.keys(opts).length ? opts : undefined);
    },
  },
  sphere: {
    keys: ['radius', 'widthSegs', 'heightSegs'],
    aliases: { r: 'radius', segments: 'widthSegs' },
    caps: { widthSegs: [3, L.maxSegments], heightSegs: [2, L.maxSegments] },
    work: ({ widthSegs = 32, heightSegs = 20 }) => 8 * widthSegs * heightSegs,
    build: ({ radius, widthSegs, heightSegs }) => sphere(radius, widthSegs, heightSegs),
  },
  cylinder: {
    keys: ['radius', 'rTop', 'rBot', 'height', 'segs', 'bevel'],
    aliases: { r: 'radius', radiusTop: 'rTop', radiusBottom: 'rBot', h: 'height', segments: 'segs', radialSegs: 'segs' },
    caps: { segs: [3, L.maxSegments] },
    work: ({ segs = 32 }) => 60 * segs,
    build: ({ radius, rTop = radius, rBot = radius, height, segs, bevel }) => {
      if (radius !== undefined && rTop !== radius && rBot !== radius) {
        throw new RangeError('"radius" has no effect when rTop and rBot are both set; remove it');
      }
      return cylinder(rTop, rBot, height, segs, bevel);
    },
  },
  torus: {
    keys: ['majorR', 'minorR', 'majorSegs', 'minorSegs'],
    aliases: { radius: 'majorR', tube: 'minorR', segments: 'majorSegs' },
    caps: { majorSegs: [3, L.maxSegments], minorSegs: [3, L.maxMinorSegments] },
    work: ({ majorSegs = 40, minorSegs = 20 }) => 8 * majorSegs * minorSegs,
    build: ({ majorR, minorR, majorSegs, minorSegs }) => torus(majorR, minorR, majorSegs, minorSegs),
  },
  plane: {
    keys: ['width', 'depth', 'segX', 'segZ'],
    aliases: { w: 'width', d: 'depth', length: 'depth', segmentsX: 'segX', widthSegments: 'segX', segmentsZ: 'segZ', heightSegments: 'segZ' },
    size: ['width', 'depth'],
    caps: { segX: [1, L.maxSegments], segZ: [1, L.maxSegments] },
    work: ({ segX = 1, segZ = 1 }) => 8 * segX * segZ,
    build: ({ width, depth, segX, segZ }) => plane(width, depth, segX, segZ),
  },
  panel: {
    keys: ['width', 'height', 'segX', 'segY', 'thickness', 'omitFaces', 'uvMode', 'computeDerivatives'],
    aliases: { w: 'width', h: 'height', depth: 'thickness', segmentsX: 'segX', segmentsY: 'segY' },
    size: ['width', 'height'],
    caps: { segX: [1, L.maxSegments], segY: [1, L.maxSegments] },
    work: ({ segX = 1, segY = 1, thickness = 0 }) =>
      8 * segX * segY * (thickness > 0 ? 2 : 1) + (thickness > 0 ? 16 * (segX + segY) : 0),
    build: ({ width, height, ...opts }) => panel(width, height, opts),
  },
  lathe: {
    keys: ['profile2D', 'segs', ...LATHE_OPTS],
    aliases: { profile: 'profile2D', points: 'profile2D', segments: 'segs' },
    caps: { segs: [3, L.maxSegments] },
    lengths: { profile2D: L.maxProfilePoints },
    work: ({ profile2D, segs = 48 }) => 12 * count(profile2D) * segs,
    build: ({ profile2D, segs, ...opts }) => lathe(profile2D, segs, opts),
  },
  extrude2D: {
    keys: ['points2D', 'depth', ...EXTRUDE2D_OPTS],
    aliases: { points: 'points2D', shape: 'points2D', polygon: 'points2D', height: 'depth', thickness: 'depth', bevel: 'bevelSize' },
    caps: { bevelSegs: [0, L.maxSubdivisions] },
    lengths: { points2D: L.maxSplinePoints, holes: L.maxProfilePoints },
    work: ({ points2D, holes, bevelSegs = 2 }) => {
      const n = count(points2D) + (Array.isArray(holes) ? holes.reduce((s, h) => s + count(h), 0) : 0);
      return 25 * n * (bevelSegs + 2) + (n * n) / 4; // the second term is the polygon triangulation
    },
    build: ({ points2D, depth, ...opts }) => extrude2D(points2D, depth, opts),
  },
  loftSpline: {
    keys: ['rings3D', ...LOFT_OPTS],
    aliases: { rings: 'rings3D', sections: 'rings3D' },
    lengths: { rings3D: L.maxLoftRings },
    work: ({ rings3D }) => 20 * count(rings3D) * Math.max(0, ...(Array.isArray(rings3D) ? rings3D.map(count) : [])),
    build: ({ rings3D, ...opts }) => {
      if (Array.isArray(rings3D) && rings3D.some((r) => count(r) > L.maxSegments)) {
        throw limitError(`each ring of "rings3D" may have at most ${L.maxSegments} points`);
      }
      return loftSpline(rings3D, opts);
    },
  },
  tubeSpline: {
    keys: ['pathPoints3D', 'radius', ...TUBE_OPTS],
    aliases: { path: 'pathPoints3D', points: 'pathPoints3D', r: 'radius', segs: 'radialSegs', segments: 'radialSegs' },
    caps: { radialSegs: [3, L.maxMinorSegments], subdivisions: [1, 64] },
    lengths: { pathPoints3D: L.maxSplinePoints },
    work: ({ pathPoints3D, radialSegs = 12, smooth, subdivisions = smooth ? 6 : 1 }) => 20 * count(pathPoints3D) * radialSegs * subdivisions,
    build: ({ pathPoints3D, radius, ...opts }) => tubeSpline(pathPoints3D, radius, opts),
  },
  sweep: {
    keys: ['profile2D', 'pathPoints3D', ...SWEEP_OPTS],
    aliases: { profile: 'profile2D', path: 'pathPoints3D', points: 'pathPoints3D', upHint: 'up' },
    caps: { subdivisions: [1, 64] },
    lengths: { profile2D: L.maxProfilePoints, pathPoints3D: L.maxSplinePoints },
    work: ({ profile2D, pathPoints3D, smooth, subdivisions = smooth ? 6 : 1 }) =>
      24 * count(profile2D) * count(pathPoints3D) * subdivisions,
    build: ({ profile2D, pathPoints3D, ...opts }) => sweep(profile2D, pathPoints3D, opts),
  },
  convexHull3D: {
    keys: ['points', 'mergeCoplanar', 'uvMode', 'computeDerivatives'],
    aliases: { points3D: 'points', vertices: 'points' },
    lengths: { points: L.maxSplinePoints },
    work: ({ points }) => 40 * count(points) * Math.max(1, Math.log2(Math.max(2, count(points)))),
    build: ({ points, ...opts }) => convexHull3D(points, opts),
  },
  involuteGear: {
    keys: [...GEAR_OPTS],
    caps: { teeth: [6, L.maxTeeth], spokes: [0, L.maxSpokes], toothSteps: [2, L.maxToothSteps] },
    work: ({ teeth = 24, toothSteps = 4 }) => 100 * teeth * (toothSteps + 2),
    build: (opts) => involuteGear(opts),
  },
  sdfMesh: {
    keys: ['primitives', 'sdfFn', ...SDF_MESH_OPTS],
    caps: { resolution: [4, L.maxSdfResolution], aoSteps: [0, 8] },
    lengths: { primitives: L.maxSdfPrimitives },
    work: (p) => sdfCells(p) * (3 + count(p.primitives) / 4),
    build: ({ sdfFn, primitives, ...opts }) => {
      if (sdfFn && primitives) throw new TypeError('give either "primitives" or "sdfFn", not both');
      return sdfMesh(sdfFn ?? sdfFromOps(primitives), opts);
    },
  },
  terrainMesh: {
    keys: ['heightfield', 'moisture', 'curvature', 'seed', 'amplitude', ...TERRAIN_OPTS],
    aliases: { resolution: 'side' },
    caps: { side: [2, L.maxTerrainSide] },
    lengths: { heightfield: L.maxTerrainSide ** 2 },
    work: ({ heightfield, side = 33 }) => 8 * (count(heightfield) || side * side),
    build: ({ heightfield, moisture, curvature, seed, amplitude, side = heightfield ? undefined : 33, ...opts }) => {
      if (heightfield && (seed !== undefined || amplitude !== undefined)) {
        throw new TypeError('"seed" and "amplitude" shape the default terrain and have no effect next to a heightfield; remove them');
      }
      return terrainMesh(heightfield ?? defaultTerrain(side, seed, amplitude), moisture, curvature, { ...opts, side });
    },
  },
  text3D: {
    keys: ['text', ...TEXT3D_OPTS],
    aliases: { bevelSize: 'bevel' },
    caps: { bevelSegs: [0, L.maxSubdivisions] },
    lengths: { text: L.maxTextLength },
    work: ({ text, bevelSegs = 2 }) => 2500 * String(text ?? '').length * (bevelSegs + 1),
    build: ({ text, ...opts }) => {
      if (typeof text !== 'string' || !text.trim()) throw new TypeError('"text" must be a non-empty string');
      return text3D(text, opts);
    },
  },
  raw: {
    keys: [
      'positions', 'normals', 'uvs', 'uvs1', 'colors', 'attributes', 'indices', 'computeDerivatives',
      'joints', 'skinIndices', 'weights', 'skinWeights', 'morphTargets', 'tangents', 'groups',
      'skinOffsets', 'skinJointIds', 'skinJointWeights',
      'morphOffsets', 'morphTargetIds', 'morphPosDeltas', 'morphNormDeltas',
    ],
    lengths: { positions: L.maxRawFloats, indices: L.maxRawFloats },
    work: ({ positions, indices }) => count(indices) || count(positions),
    build: (p) => {
      const {
        positions, normals, uvs, attributes, indices, computeDerivatives,
        uvs1, colors, joints, skinIndices, weights, skinWeights, morphTargets, tangents, groups,
        skinOffsets, skinJointIds, skinJointWeights,
        morphOffsets, morphTargetIds, morphPosDeltas, morphNormDeltas,
      } = p;
      const mesh = raw({ positions, normals, uvs, attributes, indices, computeDerivatives });
      const toF32 = (v) => (v instanceof Float32Array ? v : new Float32Array(v));
      const toU32 = (v) => (v instanceof Uint32Array ? v : new Uint32Array(v));
      const j = joints ?? skinIndices, w = weights ?? skinWeights;
      if (j != null) mesh.joints = j instanceof Uint16Array || j instanceof Uint8Array ? j : new Uint16Array(j);
      if (w != null) mesh.weights = toF32(w);
      if (uvs1 != null) mesh.uvs1 = toF32(uvs1);
      if (colors != null) mesh.colors = toF32(colors);
      if (tangents != null) mesh.tangents = toF32(tangents);
      if (morphTargets != null) {
        mesh.morphTargets = morphTargets.map((t) => ({
          ...t,
          ...(t?.positions ? { positions: toF32(t.positions) } : null),
          ...(t?.normals ? { normals: toF32(t.normals) } : null),
          ...(t?.tangents ? { tangents: toF32(t.tangents) } : null),
        }));
      }
      if (groups != null) mesh.groups = groups;
      if (skinOffsets != null) mesh.skinOffsets = toU32(skinOffsets);
      if (skinJointIds != null) mesh.skinJointIds = toU32(skinJointIds);
      if (skinJointWeights != null) mesh.skinJointWeights = toF32(skinJointWeights);
      if (morphOffsets != null) mesh.morphOffsets = toU32(morphOffsets);
      if (morphTargetIds != null) mesh.morphTargetIds = toU32(morphTargetIds);
      if (morphPosDeltas != null) mesh.morphPosDeltas = toF32(morphPosDeltas);
      if (morphNormDeltas != null) mesh.morphNormDeltas = toF32(morphNormDeltas);
      return mesh;
    },
  },
};

export const CANONICAL_GENERATORS = /* @__PURE__ */ Object.freeze(Object.keys(GENERATORS));

const NAMES = /* @__PURE__ */ new Map([
  ...CANONICAL_GENERATORS.map((name) => [name.toLowerCase(), name]),
  ['box', 'bevelBox'], ['primitive', 'bevelBox'], ['gear', 'involuteGear'],
  ['hull', 'convexHull3D'], ['sdf', 'sdfMesh'], ['terrain', 'terrainMesh'], ['text', 'text3D'],
]);

const CUSTOM_GENERATORS = /* @__PURE__ */ new Map();
const CUSTOM_NAMES = /* @__PURE__ */ new Map();

function getSpec(name) {
  const canon = resolveGeneratorName(name);
  return canon ? (GENERATORS[canon] ?? CUSTOM_GENERATORS.get(canon) ?? null) : null;
}

function purgeCacheFor(name) {
  const prefix = `${name}{`;
  for (const [k, v] of cache) {
    if (k.startsWith(prefix) || k.startsWith(`${name}[`)) {
      cache.delete(k);
      cacheCost -= v.cost;
    }
  }
}

/**
 * Register a custom IR generator (explicit call only; zero import-time side effects).
 * `spec.build(params, ctx)` may return either a single `MeshData` or a multi-object/skinned bundle
 * `{ objects: [{ idSuffix?, mesh, material?, skeleton?, morphWeights?, transform? }] }`.
 */
export function registerGenerator(name, spec) {
  if (typeof name !== 'string' || !name.trim()) {
    throw new TypeError('[Gelatin] registerGenerator: name must be a non-empty string.');
  }
  const canon = name.trim(), lower = canon.toLowerCase();
  if (NAMES.has(lower)) {
    throw new Error(`[Gelatin] registerGenerator: cannot overwrite built-in generator "${NAMES.get(lower)}".`);
  }
  if (!spec || typeof spec !== 'object' || typeof spec.build !== 'function') {
    throw new TypeError(`[Gelatin] registerGenerator("${canon}"): spec must be an object with a build(params) function.`);
  }
  if (hasGenerator(canon)) unregisterGenerator(canon);
  const entry = {
    keys: Array.isArray(spec.keys) ? [...spec.keys] : null,
    aliases: spec.aliases && typeof spec.aliases === 'object' ? { ...spec.aliases } : {},
    size: Array.isArray(spec.size) ? [...spec.size] : null,
    caps: spec.caps && typeof spec.caps === 'object' ? { ...spec.caps } : {},
    lengths: spec.lengths && typeof spec.lengths === 'object' ? { ...spec.lengths } : {},
    work: typeof spec.work === 'function' ? spec.work : () => 1000,
    build: spec.build,
    cacheable: spec.cacheable !== false,
    entryReads: null, // the fields of `ctx.entry` that `build` has read, once it has taken that
    nameAliases: Array.isArray(spec.nameAliases) ? spec.nameAliases.map((a) => String(a).trim().toLowerCase()).filter(Boolean) : [],
  };
  CUSTOM_GENERATORS.set(canon, entry);
  CUSTOM_NAMES.set(lower, canon);
  for (const alias of entry.nameAliases) {
    if (!NAMES.has(alias)) CUSTOM_NAMES.set(alias, canon);
  }
  purgeCacheFor(canon);
  return canon;
}

/** Remove a previously registered custom IR generator. Returns `true` if removed, `false` if not registered. */
export function unregisterGenerator(name) {
  if (typeof name !== 'string' || !name.trim()) {
    throw new TypeError('[Gelatin] unregisterGenerator: name must be a non-empty string.');
  }
  const lower = name.trim().toLowerCase();
  const canon = CUSTOM_NAMES.get(lower);
  if (!canon) return false;
  const spec = CUSTOM_GENERATORS.get(canon);
  CUSTOM_GENERATORS.delete(canon);
  CUSTOM_NAMES.delete(canon.toLowerCase());
  for (const alias of spec?.nameAliases ?? []) {
    if (CUSTOM_NAMES.get(alias) === canon) CUSTOM_NAMES.delete(alias);
  }
  purgeCacheFor(canon);
  return true;
}

/** True when `name` matches either a built-in or registered custom IR generator. */
export function hasGenerator(name) {
  return resolveGeneratorName(name) !== null;
}

/** The built-in or registered generator that `name` means, or null. */
export function resolveGeneratorName(name) {
  if (typeof name !== 'string') return null;
  const lower = name.trim().toLowerCase();
  return NAMES.get(lower) || CUSTOM_NAMES.get(lower) || null;
}

/** Which real parameters a document key sets, as [name, value] pairs: aliases and `size` are translated here. */
export function paramTargets(generator, key, value) {
  const spec = getSpec(generator);
  if (!spec) return [[key, value]];
  if (key === 'size' && spec.size) {
    const list = Array.isArray(value) ? value : spec.size.map(() => value);
    if (list.length !== spec.size.length) {
      throw new TypeError(`"size" must be a number or [${spec.size.join(', ')}], got ${JSON.stringify(value)}`);
    }
    return spec.size.map((name, i) => [name, list[i]]);
  }
  return [[spec.aliases?.[key] ?? key, value]];
}

/** The parameters that give a spanning object the solved size [width, height, length], or null for other shapes. */
export function spanParams({ generator, params }, [width, height, length]) {
  const name = resolveGeneratorName(generator);
  if (name === 'bevelBox') return { ...params, width, height, length };
  return name === 'extrude2D' ? { ...params, depth: length } : null;
}

/** Is this a parameter of the generator, under its own name or another? */
export const takesParam = (generator, key) => {
  const spec = getSpec(generator);
  return Boolean(spec && ((spec.keys && spec.keys.includes(key)) || Object.hasOwn(spec.aliases ?? {}, key)));
};

export const takesSize = (generator) => Boolean(getSpec(generator)?.size);

const limitError = (message) => Object.assign(new RangeError(message), { code: 'BUDGET_PARAM_EXCEEDED' });

function checkLimits(spec, params) {
  for (const [key, v] of Object.entries(params)) {
    if (key !== 'text' && typeof v === 'string' && v.trim() && Number.isFinite(Number(v))) throw new TypeError(`"${key}" must be a number, got the text ${JSON.stringify(v)}`);
  }
  for (const [key, [lo, hi]] of Object.entries(spec.caps ?? {})) {
    for (const v of params[key] === undefined ? [] : [params[key]].flat()) {
      if (typeof v !== 'number' || !Number.isFinite(v)) throw new TypeError(`"${key}" must be a number, got ${JSON.stringify(v)}`);
      if (v < lo || v > hi) throw limitError(`"${key}" = ${v} is outside the allowed range [${lo}, ${hi}]`);
    }
  }
  for (const [key, max] of Object.entries(spec.lengths ?? {})) {
    if (params[key]?.length > max) throw limitError(`"${key}" has ${params[key].length} items, the limit is ${max}`);
  }
}

/** The generator name and the parameters that shape its mesh. `lateralShift` only moves a span, so it is left out. */
function recipe(entry) {
  const name = resolveGeneratorName(entry.generator);
  const { lateralShift, ...params } = entry.params;
  return { name, spec: name ? (GENERATORS[name] ?? CUSTOM_GENERATORS.get(name) ?? null) : null, params };
}

/** Rough cost of an entry, in microseconds. Zero when the build would be refused straight away. */
export function estimateEntryWork(entry) {
  const { spec, params } = recipe(entry);
  if (!spec) return 0;
  try {
    checkLimits(spec, params);
  } catch {
    return 0;
  }
  return Math.ceil(spec.work(params));
}

// Planning evaluates the same document several times, so built meshes are kept, least recently used out first.
// The key is the content (not the entry object), which stays correct when a document is edited in place.
const CACHE_LIMIT = 4_000_000; // vertices plus key characters
const cache = new Map();
let cacheCost = 0;

/**
 * Runs `build`. A custom generator gets a plain copy of the entry, whose fields note in `spec.entryReads` that they are
 * read, until `build` returns. A field that the entry does not have is looked up in the prototype, which notes it too.
 */
function runBuild(spec, params, entry) {
  if (spec.entryReads === undefined) return spec.build(params, { entry });
  let building = true;
  const note = (key) => { if (building && !(key in Object.prototype)) spec.entryReads.add(key); };
  let given = Object.create(new Proxy({}, { get: (t, key) => { note(key); return t[key]; }, has: (t, key) => { note(key); return key in t; } }));
  const plain = given;
  for (const key of Object.keys(entry)) {
    Object.defineProperty(given, key, { enumerable: true, configurable: true, get() { note(key); return entry[key]; }, set(value) { entry[key] = value; } });
  }
  try {
    return spec.build(params, {
      get entry() { if (building) spec.entryReads ??= new Set(); return given; },
      set entry(value) { given = value; },
    });
  } finally {
    building = false;
    if (Object.isExtensible(plain)) Object.setPrototypeOf(plain, Object.prototype);
    const reads = spec.entryReads;
    if (reads && Object.keys(entry).every((key) => reads.has(key))) reads.add('*'); // a spread: fields that come later count as well
  }
}

function entryKey(spec, entry) {
  const reads = spec?.entryReads;
  if (!reads?.size) return '';
  return stableStringify(reads.has('*') ? entry : Object.fromEntries([...reads].map((key) => [key, entry[key]])));
}

/** A string that changes exactly when the entry's own shape does. Ask for it after buildEntryMesh, which finds out what the shape depends on. */
export function geometryKey(entry) {
  return stableStringify([resolveGeneratorName(entry.generator) ?? entry.generator, entry.version, entry.params, entry.size, entryKey(getSpec(entry.generator), entry)]);
}

function buildBundleProxy(bundle) {
  const objs = bundle.objects;
  if (!Array.isArray(objs) || objs.length === 0) {
    throw Object.assign(new TypeError('generator bundle must have a non-empty "objects" array'), { code: 'GENERATOR_ERROR' });
  }
  const problems = [];
  let totalVerts = 0, totalIdx = 0;
  for (let k = 0; k < objs.length; k++) {
    const sub = objs[k];
    if (!sub?.mesh?.positions) {
      throw Object.assign(new TypeError(`bundle objects[${k}] must include a valid "mesh"`), { code: 'GENERATOR_ERROR' });
    }
    if (!sub.mesh.bounds) sub.mesh.bounds = computeBounds(sub.mesh.positions);
    const subProbs = meshProblems(sub.mesh);
    const tag = sub.idSuffix ? ` (${sub.idSuffix})` : objs.length > 1 ? ` (part ${k})` : '';
    for (const p of subProbs) problems.push(tag ? { ...p, message: `${p.message}${tag}` } : p);
    totalVerts += Math.floor(sub.mesh.positions.length / 3);
    totalIdx += sub.mesh.indices ? sub.mesh.indices.length : Math.floor(sub.mesh.positions.length / 3);
  }
  const positions = new Float32Array(totalVerts * 3);
  const indices = new Uint32Array(totalIdx);
  let vOff = 0, iOff = 0;
  for (let k = 0; k < objs.length; k++) {
    const sub = objs[k], srcP = sub.mesh.positions, vc = Math.floor(srcP.length / 3);
    const m = sub.transform ? normalizeTransform(sub.transform).matrix : null;
    if (m) {
      for (let v = 0; v < vc; v++) {
        const px = srcP[v * 3], py = srcP[v * 3 + 1], pz = srcP[v * 3 + 2], o = (vOff + v) * 3;
        positions[o] = m[0] * px + m[4] * py + m[8] * pz + m[12];
        positions[o + 1] = m[1] * px + m[5] * py + m[9] * pz + m[13];
        positions[o + 2] = m[2] * px + m[6] * py + m[10] * pz + m[14];
      }
    } else {
      positions.set(srcP.subarray(0, vc * 3), vOff * 3);
    }
    const srcI = sub.mesh.indices;
    if (srcI) {
      for (let t = 0; t < srcI.length; t++) indices[iOff + t] = srcI[t] + vOff;
      iOff += srcI.length;
    } else {
      for (let v = 0; v < vc; v++) indices[iOff + v] = v + vOff;
      iOff += vc;
    }
    vOff += vc;
  }
  const mesh = { positions, indices, bounds: computeBounds(positions), vertexCount: totalVerts, indexCount: totalIdx, __bundle: bundle };
  return { mesh, bundle, problems };
}

/**
 * Build the mesh (or multi-object bundle proxy) of one entry. Returns { mesh, bundle?, problems }, shared between callers:
 * treat the mesh as read-only. Throws an Error with `code` and `fixHint` when the entry cannot be built.
 */
export function buildEntryMesh(entry) {
  const { name, spec, params } = recipe(entry);
  if (!spec) {
    const all = [...CANONICAL_GENERATORS, ...CUSTOM_GENERATORS.keys()];
    throw Object.assign(new Error(`unknown generator "${entry.generator}".${didYouMean(entry.generator, all)}`), {
      code: 'IR_UNKNOWN_GENERATOR',
      fixHint: `Use one of: ${all.join(', ')} — or register a custom generator with registerGenerator(name, spec).`,
    });
  }
  const cacheable = spec.cacheable !== false && !Object.values(params).some((v) => typeof v === 'function');
  const cacheKey = () => (cacheable ? name + stableStringify(params) + entryKey(spec, entry) : null);
  let key = cacheKey();
  const hit = cache.get(key);
  if (hit) {
    cache.delete(key);
    cache.set(key, hit);
    return hit.built;
  }
  let result;
  try {
    checkLimits(spec, params);
    if (spec.keys) {
      for (const k of Object.keys(params)) {
        if (!spec.keys.includes(k)) {
          throw Object.assign(new TypeError(`unknown parameter "${k}".${didYouMean(k, spec.keys)}`), { code: 'IR_UNKNOWN_PARAM' });
        }
      }
    }
    result = runBuild(spec, params, entry);
    key = cacheKey();
  } catch (err) {
    err.code ??= 'GENERATOR_ERROR';
    err.fixHint ??= spec.keys ? `${name} takes: ${spec.keys.join(', ')}` : `Check parameters for generator "${name}"`;
    throw err;
  }
  const built = result && typeof result === 'object' && Array.isArray(result.objects)
    ? buildBundleProxy(result)
    : { mesh: result, problems: meshProblems(result) };
  if (cacheable && built.mesh?.positions) {
    const cost = built.mesh.positions.length / 3 + key.length;
    if (cost <= CACHE_LIMIT) {
      cache.set(key, { built, cost });
      cacheCost += cost;
      for (const [oldKey, old] of cache) {
        if (cacheCost <= CACHE_LIMIT) break;
        cache.delete(oldKey);
        cacheCost -= old.cost;
      }
    }
  }
  return built;
}
