// The scene container, object transforms, and the one way to look things up by id.
import { parseColorLinear } from './color.mjs';
import { materialLayer, RENDER_LAYERS } from './material.mjs';
import { clamp, mat4, matrixToEuler, quatNormalize, quatToEuler } from './math.mjs';
import { ANYTHING, didYouMean, DIRECTION, ENVIRONMENT_KEYS, numberFrom, oneOf, readOptions, TRIPLE, warnOnce, warnUnknownKeys } from './names.mjs';
import { resolveUniquePickId } from './random.mjs';

/** Where in the source a node, mesh or material came from, for diagnostics. */
export function sourceTag(semanticId, meta = {}) {
  return { semanticId, file: meta.file ?? null, line: meta.line ?? null, kind: meta.kind ?? 'node' };
}

const OLD_TRANSFORM_KEYS = { position: 'pos', translation: 'pos', rotation: 'rot', quaternion: 'quat' };
const PLACE_KEYS = ['pos', 'rot', 'quat', 'scale', 'matrix'];

function sameTurnAndSize(a, b) {
  let size = 0;
  for (let k = 0; k < 11; k++) size = Math.max(size, Math.abs(b[k]));
  for (let k = 0; k < 11; k++) if (!(Math.abs(a[k] - b[k]) <= 1e-5 * size)) return false;
  return true;
}

const fail = (message) => { throw new Error(`[Gelatin] ${message}`); };
const needObject = (desc, where) => { if (!desc || typeof desc !== 'object') fail(`${where}: expected an object, got ${JSON.stringify(desc)}.`); };

function finiteNumber(value, fallback, where, key, lo = -Infinity, hi = Infinity, strictPositive = false) {
  const n = value == null ? fallback : Number(value);
  if (!Number.isFinite(n) || (strictPositive ? n <= lo : n < lo)) {
    fail(`${where}: ${key} must be a ${strictPositive ? 'positive ' : ''}finite number.`);
  }
  return clamp(n, lo, hi);
}

function vec3Check(value, fallback, where, key, unit = false, positive = false) {
  const a = value ? [Number(value[0]), Number(value[1]), Number(value[2])] : fallback;
  if (!a || a.some((x) => !Number.isFinite(x) || (positive && x <= 0))) {
    fail(`${where}: ${key} must be 3 ${positive ? 'positive ' : ''}finite numbers.`);
  }
  if (!unit) return a;
  const len = Math.hypot(a[0], a[1], a[2]);
  if (!(len > 1e-8)) fail(`${where}: ${key} must be non-zero.`);
  return [a[0] / len, a[1] / len, a[2] / len];
}

/**
 * Turn a partial transform into a complete one: { pos, rot, scale, quat, matrix }, freshly allocated.
 *
 * `pos` is [x, y, z]; `rot` is YXZ Euler radians [x, y, z] or a quaternion [x, y, z, w]; `quat` is a quaternion;
 * `scale` is a number or [x, y, z]; `matrix` is 16 column-major numbers, which may also be given instead of the object.
 * A matrix wins over all but `pos`, which moves it, and the rest is read back from it. A quaternion wins over Euler angles.
 * Parts left out come from `prev` (an earlier result), else from identity. `quat` is null when the turn was given as angles.
 * Throws, starting with `where`, on old names, wrong lengths and non-finite numbers.
 */
function parseTransform(input = null, prev = null, where = 'transform', withMatrix = true) {
  const t = input?.length === 16 ? { matrix: input } : input ?? {};
  for (const old in OLD_TRANSFORM_KEYS) if (t[old] !== undefined) fail(`${where}: use "${OLD_TRANSFORM_KEYS[old]}", not "${old}".`);
  const list = (key, value, ...sizes) => {
    const a = Array.from(value);
    if (!sizes.includes(a.length) || !a.every(Number.isFinite)) fail(`${where}: ${key} must be ${sizes.join(' or ')} finite numbers, got ${JSON.stringify(a)}.`);
    return a;
  };
  const unit = (key, value) => {
    const q = list(key, value, 4);
    if (Math.hypot(...q) === 0) fail(`${where}: ${key} is a zero quaternion, which has no direction.`);
    return quatNormalize(q);
  };

  if (t.matrix != null) {
    const matrix = Float32Array.from(list('matrix', t.matrix, 16));
    if (t.pos != null) matrix.set(list('pos', t.pos, 3), 12);
    const { pos, quat, scale } = mat4.decompose(matrix), rot = matrixToEuler(matrix);
    const idle = ['rot', 'quat', 'scale'].filter((k) => t[k] != null);
    if (idle.length && !sameTurnAndSize(mat4.fromTRS(pos, t.quat || t.rot ? t.rot : rot, t.scale ?? scale, t.quat), matrix)) {
      warnOnce(`${where}: ${idle.join(' and ')} beside a matrix is not used, because the matrix holds the turn and the size too. Give one or the other.`);
    }
    return { pos, rot, scale, quat, matrix };
  }
  const pos = t.pos != null ? list('pos', t.pos, 3) : [...(prev?.pos ?? [0, 0, 0])];
  const scale = t.scale != null ? list('scale', typeof t.scale === 'number' ? [t.scale, t.scale, t.scale] : t.scale, 3) : [...(prev?.scale ?? [1, 1, 1])];
  let rot, quat = null;
  if (t.quat != null) quat = unit('quat', t.quat);
  else if (t.rot != null) { rot = list('rot', t.rot, 3, 4); if (rot.length === 4) quat = unit('rot', rot); }
  else { rot = [...(prev?.rot ?? [0, 0, 0])]; if (prev?.quat) quat = [...prev.quat]; }
  if (quat) rot = quatToEuler(quat);
  return { pos, rot, scale, quat, matrix: withMatrix ? mat4.fromTRS(pos, rot, scale, quat) : null };
}

export function normalizeTransform(input = null, prev = null, where = 'transform') {
  return parseTransform(input, prev, where, true);
}

// What an entry keeps of its place, so that each part of it is written down once: position, angles and scale. A matrix that is
// skewed, which those cannot say, is kept as it is.
const kept = ({ pos, rot, scale, matrix }, fromMatrix) => (fromMatrix && !sameTurnAndSize(mat4.fromTRS(pos, rot, scale), matrix) ? { matrix } : { pos, rot, scale });

/**
 * Where an object of a scene is, as a complete transform with its matrix. `entry.transform` decides it; plain data without one may
 * have the same settings on the entry itself. Throws, like normalizeTransform(), when they are wrong.
 */
export function entryTransform(entry, where = `object "${entry.id}"`) {
  if (!entry.transform) return normalizeTransform(entry, null, where);
  const idle = PLACE_KEYS.filter((key) => entry[key] != null);
  if (idle.length) warnOnce(`${where}: ${idle.join(' and ')} beside "transform" is not used. Set it inside: transform: { ${idle[0]}: ... }.`);
  return normalizeTransform(entry.transform, null, where);
}

const sound = (v) => v?.length === 3 && Number.isFinite(v[0]) && Number.isFinite(v[1]) && Number.isFinite(v[2]);
const own = (v, given) => (given ? [v[0], v[1], v[2]] : v);

/**
 * Give an object of a scene another place: 16 numbers, `{ matrix }`, or any of `{ pos, rot, quat, scale }`, where what is left out stays.
 * Writes `entry.transform` and puts the matrix in `out`, which it returns. Throws when `change` is wrong, and then nothing has changed.
 */
export function moveEntry(entry, change, out = new Float32Array(16)) {
  const now = entry.transform, t = now?.length === 16 ? { matrix: now } : now, { quat } = change;
  // Thousands of plain moves per frame skip the full check; anything unusual goes to it and gets its error text.
  if (t && t.matrix == null && t.quat == null && change.length === undefined && change.matrix == null && (change.pos ?? change.rot ?? change.scale ?? quat) != null
    && (quat == null || (change.rot == null && quat.length === 4 && Math.hypot(...quat) > 0)) && !change.position && !change.translation && !change.rotation && !change.quaternion) {
    const pos = change.pos ?? t.pos ?? [0, 0, 0], rot = quat ? quatToEuler(quat) : change.rot ?? t.rot ?? [0, 0, 0], size = change.scale ?? t.scale ?? 1, scale = typeof size === 'number' ? [size, size, size] : size;
    if (sound(pos) && sound(rot) && sound(scale)) {
      entry.transform = { pos: own(pos, change.pos), rot: own(rot, change.rot), scale: own(scale, change.scale) };
      return mat4.fromTRS(pos, rot, scale, quat, out);
    }
  }
  const { pos, rot, scale } = change;
  const where = `transform of "${entry.id}"`, given = change.length === 16 || change.matrix != null, skewed = t?.matrix != null && 'matrix' in kept(entryTransform(entry), true);
  // Only a place can be given to a skewed matrix without losing the skew.
  const moves = skewed && !given && pos != null && (rot ?? quat ?? scale) == null;
  if (skewed && !given && !moves) warnOnce(`${where}: its matrix is skewed, and a turn or a scale straightens it. Give a whole matrix to keep the skew.`);
  const n = normalizeTransform(moves ? { matrix: t.matrix, ...change } : change, given || moves ? null : entryTransform(entry), where);
  for (const key of PLACE_KEYS) delete entry[key];
  entry.transform = kept(n, given || moves);
  out.set(n.matrix);
  return out;
}

// O(1) WeakMap lookup cache for createScene() and plain scenes; auto-resyncs on in-place array edits or renames.
const SCENE_INDICES = /* @__PURE__ */ new WeakMap();
function buildListCache(arr) {
  const ok = Array.isArray(arr), len = ok ? arr.length : 0;
  const by = new Map();
  const idx = new Map();
  if (ok) {
    for (let i = 0; i < len; i++) {
      const item = arr[i];
      if (!item) continue;
      by.set(item, item);
      idx.set(item, i);
      if (typeof item.id === 'string' && !by.has(item.id)) by.set(item.id, item);
      if (typeof item.pickId === 'number' && !by.has(item.pickId)) by.set(item.pickId, item);
    }
    for (let i = 0; i < len; i++) {
      const item = arr[i];
      if (typeof item?.name === 'string' && !by.has(item.name)) by.set(item.name, item);
    }
  }
  return { arr, len, first: ok ? arr[0] : 0, last: ok ? arr[len - 1] : 0, by, idx };
}
function lookupList(scene, slot, arr, ref) {
  let slots = SCENE_INDICES.get(scene);
  if (!slots) SCENE_INDICES.set(scene, slots = []);
  const ok = Array.isArray(arr), len = ok ? arr.length : 0, first = ok ? arr[0] : 0, last = ok ? arr[len - 1] : 0;
  let cached = slots[slot];
  let fresh = false;
  if (!cached || cached.arr !== arr || cached.len !== len || cached.first !== first || cached.last !== last) {
    cached = slots[slot] = buildListCache(arr);
    fresh = true;
  }
  const hit = cached.by.get(ref);
  if (hit !== undefined) {
    if (fresh) return hit;
    const at = cached.idx.get(hit);
    const refOk = ref === hit || (typeof ref === 'string' ? (hit.id === ref || hit.name === ref) : (typeof ref === 'number' && hit.pickId === ref));
    if (at !== undefined && arr[at] === hit && refOk) return hit;
    cached = slots[slot] = buildListCache(arr);
    return cached.by.get(ref) ?? null;
  }
  if (!fresh && ok && len > 0) {
    // Check for in-place replacement or rename without allocating a Map on genuine misses.
    for (let i = 0; i < len; i++) {
      const item = arr[i];
      if (!item) continue;
      if (item === ref || item.id === ref || item.pickId === ref || item.name === ref) {
        cached = slots[slot] = buildListCache(arr);
        return cached.by.get(ref) ?? null;
      }
    }
  }
  return null;
}

export function findObject(scene, ref) {
  if (!scene || typeof scene !== 'object') return null;
  return lookupList(scene, 0, scene.objects, ref);
}

export function findMaterial(scene, ref) {
  if (typeof ref === 'number') return scene?.materials?.[ref] ?? null;
  if (!scene || typeof scene !== 'object') return null;
  if (typeof ref === 'string') {
    const obj = lookupList(scene, 0, scene.objects, ref);
    if (obj?.id === ref) return wornMaterial(scene, obj);
    const scatter = lookupList(scene, 1, scene.scatterLayers, ref);
    if (scatter?.id === ref) return wornMaterial(scene, scatter);
  }
  return lookupList(scene, 2, scene.materials, ref);
}

/**
 * The material an object or scatter layer asks for: its `material` when that is one, else the one at `materialIndex`, else the one
 * `material` gives the id, name or index of, else the first of the scene. Null when the scene has no such material.
 * `find` looks an id, name or index up, for a caller that has something faster than reading the list.
 */
export function wornMaterial(scene, entry, find = (ref) => findMaterial(scene ? { materials: scene.materials } : null, ref)) {
  const { material: ref, materialIndex: at } = entry;
  if (ref && typeof ref === 'object') return ref;
  return (typeof at === 'number' && scene?.materials?.[at]) || (find((typeof ref === 'string' ? ref : at ?? ref) ?? 0) ?? null);
}

const freeId = (idMap, wanted) => {
  if (!idMap.has(wanted)) return wanted;
  let n = 2, id = `${wanted}_${n}`;
  while (idMap.has(id)) { n++; id = `${wanted}_${n}`; }
  return id;
};

/**
 * Split 'id.part' (such as 'arm.left.tip') where ids may contain dots. `hasId` says whether an id exists.
 * The whole text is tried as an id first, then the longest id that matches. Returns { id, part } (part is null for a whole id), or null.
 */
export function splitDottedId(ref, hasId) {
  if (hasId(ref)) return { id: ref, part: null };
  for (let dot = ref.lastIndexOf('.'); dot > 0; dot = ref.lastIndexOf('.', dot - 1)) {
    if (hasId(ref.slice(0, dot))) return { id: ref.slice(0, dot), part: ref.slice(dot + 1) };
  }
  return null;
}

// Same setting values: arrays and plain objects by content, everything else (images, functions) by identity.
function same(a, b) {
  if (Object.is(a, b)) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  const list = (v) => Array.isArray(v) || ArrayBuffer.isView(v);
  const plain = (v) => Object.getPrototypeOf(v) === Object.prototype;
  if (!(list(a) && list(b)) && !(plain(a) && plain(b))) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((k) => Object.hasOwn(b, k) && same(a[k], b[k]));
}

// defineMaterial() output carries a content hash, which is cheaper and safer to compare than its expression graph.
const sameMaterial = (a, b) => {
  const rest = ({ fieldGraph, sourceTag: _, id, ...m }) => m;
  return (a.fieldGraph === b.fieldGraph || (a.hash != null && a.hash === b.hash)) && same(rest(a), rest(b));
};

// Copied to the entry as given. The last five are read by the scene checker.
const ADD_EXTRAS = /* @__PURE__ */ 'userData sharedPickId skinIndex nodeIndex meshIndex primitiveIndex allowOverlap isGround floatingAllowed collidable ignorePinClearance renderOrder layerMask groups dynamic movable bakeLighting contactOccluder'.split(' ');
const SCATTER_EXTRAS = /* @__PURE__ */ 'userData nodeIndex instanceTransforms floatingAllowed renderOrder layerMask shadowLayerMask'.split(' ');
// A spread keeps a pure call alive in bundlers unless it is inside a function.
const ADD_KEYS = /* @__PURE__ */ (() => new Set([
  ...PLACE_KEYS, 'layer', 'castShadow', 'receiveShadow', 'visible',
  'pickId', 'name', 'morphWeights', 'sourceTag', ...ADD_EXTRAS,
]))();
const ADD_EXTRA_SET = /* @__PURE__ */ (() => new Set(ADD_EXTRAS))();
const REMOVED_ADD_KEYS = /* @__PURE__ */ Object.freeze({ tags: 'userData', meta: 'userData', bounds: 'Bounds belong to the mesh: set mesh.bounds.' });
const ADD_OLD_KEYS = /* @__PURE__ */ Object.freeze({ ...REMOVED_ADD_KEYS, ...OLD_TRANSFORM_KEYS });
const RENDER_LAYER_SET = /* @__PURE__ */ (() => new Set(RENDER_LAYERS))();
const SCATTER_KEYS = /* @__PURE__ */ (() => new Set(['pickId', 'name', 'boundsRadius', 'maxDistance', 'minDistance', 'rangeFromOrigin', 'leafLighting', 'receiveSkyMap', 'castShadow', 'visible', ...SCATTER_EXTRAS]))();
const MATERIAL_SETS_CUTOFF = 'Set alphaCutoff on the material.';
const REMOVED_SCATTER_KEYS = { maxDrawDist: 'maxDistance', alphaCutoff: MATERIAL_SETS_CUTOFF, alphaCutout: MATERIAL_SETS_CUTOFF };

const HALF_ANGLE = [(v) => v >= 0 && v < Math.PI, 'radians from 0 to pi'];
const STYLE_MODES = ['pbr', 'lowpoly', 'toon'];
const AREA_SHAPES = ['rect', 'disk', 'tube'];

/** Normalize plain-data `scene.style` (`'pbr' | 'toon' | 'lowpoly'` or detailed config object). */
export function normalizeStyle(input = 'pbr') {
  if (input == null) return { mode: 'pbr' };
  const raw = typeof input === 'string' ? { mode: input } : input;
  if (typeof raw !== 'object' || Array.isArray(raw)) fail('scene.style: expected a mode string or config object.');
  const mode = String(raw.mode ?? 'pbr').trim().toLowerCase();
  if (!STYLE_MODES.includes(mode)) fail(`scene.style: unknown mode "${raw.mode}".${didYouMean(mode, STYLE_MODES)}`);
  const out = { mode }, isToon = mode === 'toon', isLow = mode === 'lowpoly';
  const num = (k, fb, lo, hi, required = true) => { if (required || raw[k] != null) out[k] = finiteNumber(raw[k], fb, 'scene.style', k, lo, hi); };
  const col = (k, fb, required = true) => { if (required || raw[k] != null) out[k] = raw[k] == null ? fb : parseColorLinear(raw[k], fb, `scene.style.${k}`); };
  num('outlineWidth', isToon ? 1.5 : 0, 0, 32, isToon || isLow);
  col('outlineColor', isToon ? [0.03, 0.03, 0.05] : isLow ? [0.05, 0.05, 0.07] : [0, 0, 0], isToon || isLow);
  if (isToon || isLow) {
    num('flattenedGi', isToon ? 0.85 : 0.35, 0, 1);
    col('shadowTint', isToon ? [0.32, 0.36, 0.5] : [0.35, 0.38, 0.48], isToon);
  }
  if (isLow) out.flatNormals = raw.flatNormals !== false;
  if (isToon) {
    num('bands', 3, 2, 16);
    out.bands = Math.round(out.bands);
    out.ramp = raw.ramp ?? null;
    num('rimStrength', 0.25, 0, 4);
    col('rimColor', [1, 1, 1]);
    num('rimPower', 3, 0.25, 32);
    num('specularThreshold', 0.55, 0, 1);
    num('specularSmoothness', 0.08, 0, 1);
    if (raw.normalTransfer != null) out.normalTransfer = Boolean(raw.normalTransfer);
    if (raw.faceShadowMap != null) out.faceShadowMap = raw.faceShadowMap;
  }
  if (isToon || raw.lut != null) out.lut = raw.lut ?? null;
  return out;
}

/** Every setting of a light, with what it must be. `nodeIndex` is the glTF node that an imported light came from. */
export const LIGHT_SETTINGS = /* @__PURE__ */ (() => {
  const nonNeg = numberFrom(0), posNum = numberFrom(0.001), o = {
    type: oneOf(['point', 'spot', 'directional', ...AREA_SHAPES, 'area']), shape: oneOf(AREA_SHAPES),
    pos: TRIPLE, dir: DIRECTION, right: DIRECTION, up: DIRECTION, intensity: nonNeg, radius: nonNeg, cookieIntensity: nonNeg, iesIntensityScale: nonNeg,
    range: posNum, width: posNum, height: posNum, length: posNum, innerCone: HALF_ANGLE, outerCone: HALF_ANGLE,
  };
  for (const k of 'id name color twoSided castShadow enabled nodeIndex layerMask cookie cookieSize cookieMatrix cookieRepeat ies useRawCandela userData dynamic switches movable bakeLighting'.split(' ')) o[k] = ANYTHING;
  return o;
})();
const CONES = 'Use outerCone and innerCone, half angles in radians.';
const OLD_LIGHT_KEYS = {
  position: 'pos', direction: 'dir', power: 'intensity', shadow: 'castShadow', angle: 'outerCone', outerAngle: 'outerCone', innerAngle: 'innerCone', spot: CONES, penumbra: CONES,
  target: 'Use dir, the way from the light to what it lights.', distance: 'range',
};
/** The usable settings of light number `i`. */
export const readLight = (light, i, say = warnOnce) => readOptions(light, LIGHT_SETTINGS, `light "${light?.id ?? light?.name ?? i}"`, OLD_LIGHT_KEYS, say);

/**
 * Create a scene: plain lists plus functions that fill them in.
 *
 * `environment` is a preset name or settings. Every scene starts from the defaults; null leaves the choice to the viewer.
 * `materials` (optional) is a ready list whose positions are kept, for loaders whose meshes already refer to them by index.
 */
export function createScene(environment = {}, opts = null) {
  const o = opts && typeof opts === 'object' ? opts : null;
  const given = o?.materials ?? [];
  let env = environment;
  if (o) {
    let ep = o.environment && typeof o.environment === 'object' ? { ...o.environment } : typeof o.environment === 'string' ? { preset: o.environment } : null;
    for (const k in o) if (ENVIRONMENT_KEYS.has(k) && Object.hasOwn(o, k)) (ep ??= {})[k] = o[k];
    if (ep) env = typeof env === 'string' ? { preset: env, ...ep } : (env && typeof env === 'object' ? { ...env, ...ep } : ep);
  }
  const objects = [], materials = [], scatterLayers = [], lights = [], skins = [], areaLights = [], giVolumes = [], decals = [];
  const usedPickIds = new Set(), usedIds = new Set(), matIndexById = new Map();
  let matSyncLen = 0, matSyncFirst, matSyncLast, nextAutoMat = 0, hasManualMatPrefix = false;
  let styleState = o?.style != null ? normalizeStyle(o.style) : { mode: 'pbr' };

  const scene = {
    environment: env, objects, materials, scatterLayers, lights, skins, areaLights, giVolumes, decals,
    get style() { return styleState; },
    set style(value) { styleState = normalizeStyle(value); },
    setStyle(value) { styleState = normalizeStyle(value); return styleState; },
    addMaterial, add, addScatter, addLight, addSkin, addAreaLight, addGiVolume, addDecal,
  };

  function syncMatMapIfMutated() {
    const len = materials.length;
    if (len === matSyncLen && (!len || (materials[0] === matSyncFirst && materials[len - 1] === matSyncLast))) return;
    matIndexById.clear();
    hasManualMatPrefix = false;
    for (let i = 0; i < len; i++) {
      const id = materials[i]?.id;
      if (id !== undefined && !matIndexById.has(id)) {
        matIndexById.set(id, i);
        if (typeof id === 'string' && id.startsWith('mat_')) hasManualMatPrefix = true;
      }
    }
    matSyncLen = len;
    matSyncFirst = len ? materials[0] : undefined;
    matSyncLast = len ? materials[len - 1] : undefined;
  }

  function lookupMatIndex(id) {
    syncMatMapIfMutated();
    const hit = matIndexById.get(id);
    if (hit !== undefined) return hit;
    if (typeof id === 'string' && id.startsWith('mat_')) {
      const n = Number(id.slice(4));
      if (Number.isInteger(n) && n >= 0 && n < materials.length && materials[n]?.id === id) return n;
    }
    return -1;
  }

  const push = (desc, wanted) => {
    const index = materials.length;
    let id;
    if (wanted == null) {
      let n = index > nextAutoMat ? index : nextAutoMat;
      if (hasManualMatPrefix) while (matIndexById.has(`mat_${n}`)) n++;
      id = `mat_${n}`;
      nextAutoMat = n + 1;
    } else {
      if (typeof wanted === 'string' && wanted.startsWith('mat_') && !hasManualMatPrefix) {
        for (let i = 0; i < index; i++) {
          const mid = materials[i]?.id;
          if (mid !== undefined && !matIndexById.has(mid)) matIndexById.set(mid, i);
        }
        hasManualMatPrefix = true;
      }
      id = freeId(matIndexById, wanted);
    }
    const stored = { ...desc, id };
    materials.push(stored);
    if (wanted != null || hasManualMatPrefix) matIndexById.set(id, index);
    matSyncLen = index + 1;
    if (index === 0) matSyncFirst = stored;
    matSyncLast = stored;
    return index;
  };
  for (const desc of given) push(desc, desc.id);

  /**
   * Add a material and return its index. Adding the same id with the same settings again returns the first index.
   * Colliding id with different settings throws unless `{ allowRename: true }` is passed.
   */
  function addMaterial(desc, opts = null) {
    needObject(desc, 'addMaterial');
    if (Array.isArray(desc)) fail('addMaterial: expected a single material object, got an array.');
    if (desc.id == null) {
      if (materials.length !== matSyncLen) syncMatMapIfMutated();
      return push(desc, null);
    }
    const at = lookupMatIndex(desc.id);
    if (at >= 0) {
      if (sameMaterial(materials[at], desc)) return at;
      if (!opts?.allowRename) fail(`addMaterial: id "${desc.id}" is already used by a different material. Use a unique id, or pass { allowRename: true } to rename automatically.`);
      const index = push(desc, desc.id);
      warnOnce(`addMaterial: id "${desc.id}" is already used by a different material; the new one is "${materials[index].id}".`);
      return index;
    }
    return push(desc, desc.id);
  }

  function materialAt(material, id, fn = 'scene.add') {
    const where = `${fn}("${id}")`;
    if (typeof material === 'string') {
      const found = lookupMatIndex(material);
      if (found < 0) fail(`${where}: there is no material "${material}".${didYouMean(material, materials.map((m) => m.id))} Add it first, or give its settings.`);
      return found;
    }
    const index = typeof material === 'number' ? material : addMaterial(material);
    if (!materials[index]) fail(`${where}: there is no material ${index}; the scene has ${materials.length}.`);
    return index;
  }

  /** Add an object. Returns its entry, which is also in `scene.objects`. */
  function add(id, mesh, material, opts = null) {
    if (usedIds.has(id) && objects.some((x) => x.id === id)) warnOnce(`scene.add("${id}"): the id is already used; looking it up finds the first one.`);
    const o = opts;
    let transform, hasExtras = false;
    if (!o) {
      transform = { pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] };
    } else {
      let hasOld = false, hasUnknown = false;
      for (const k in o) {
        if (ADD_EXTRA_SET.has(k)) hasExtras = true;
        else if (!ADD_KEYS.has(k) && k.charCodeAt(0) !== 95 && Object.hasOwn(o, k)) {
          hasUnknown = true;
          if (k in OLD_TRANSFORM_KEYS) hasOld = true;
        }
      }
      if (hasUnknown) warnUnknownKeys(o, ADD_KEYS, `scene.add("${id}")`, ADD_OLD_KEYS);
      const { pos: p, rot: r, scale: s, matrix, quat } = o;
      const sNum = typeof s === 'number';
      if (!hasOld && matrix == null && quat == null && (p == null || sound(p)) && (r == null || sound(r)) && (s == null || (sNum ? Number.isFinite(s) : sound(s)))) {
        transform = { pos: p ? [p[0], p[1], p[2]] : [0, 0, 0], rot: r ? [r[0], r[1], r[2]] : [0, 0, 0], scale: s == null ? [1, 1, 1] : sNum ? [s, s, s] : [s[0], s[1], s[2]] };
      } else {
        const fm = matrix != null;
        transform = kept(parseTransform(o, null, `scene.add("${id}")`, fm), fm);
      }
    }
    let materialIndex, entryMat, desc;
    if (Array.isArray(material)) {
      if (!material.length) fail(`scene.add("${id}"): material array must not be empty.`);
      const indices = material.map((m) => materialAt(m, id));
      materialIndex = indices[0];
      entryMat = indices.map((idx) => materials[idx]);
      desc = entryMat[0];
    } else {
      materialIndex = materialAt(material, id);
      desc = entryMat = materials[materialIndex];
    }
    let layer = o?.layer ?? materialLayer(desc);
    if (!RENDER_LAYER_SET.has(layer)) {
      warnOnce(`scene.add("${id}"): unknown layer "${layer}" (valid: ${RENDER_LAYERS.join(', ')}).${didYouMean(layer, RENDER_LAYERS)}`);
      layer = materialLayer(desc);
    }
    const entry = {
      id, name: o?.name ?? id, pickId: resolveUniquePickId(id, usedPickIds, o?.pickId ?? null), mesh, material: entryMat, materialIndex, transform, layer,
      castShadow: o?.castShadow ?? (layer !== 'water' && layer !== 'wboit'), receiveShadow: o?.receiveShadow ?? true, visible: o?.visible ?? true,
      sourceTag: o?.sourceTag ?? { semanticId: id, file: null, line: null, kind: 'mesh' },
    };
    if (hasExtras) for (const k of ADD_EXTRAS) if (o[k] != null) entry[k] = o[k];
    if (o?.morphWeights) entry.morphWeights = Float32Array.from(o.morphWeights);
    usedIds.add(id);
    objects.push(entry);
    return entry;
  }

  /** Add `count` instances of one mesh from packCompactScatter() records. `maxDistance` 0 draws them at any distance. */
  function addScatter(id, mesh, material, records, count, opts = null) {
    const o = opts ?? {};
    if (opts) warnUnknownKeys(opts, SCATTER_KEYS, `scene.addScatter("${id}")`, REMOVED_SCATTER_KEYS);
    const materialIndex = materialAt(material, id, 'scene.addScatter'), desc = materials[materialIndex];
    const entry = {
      id, name: o.name ?? id, pickId: resolveUniquePickId(id, usedPickIds, o.pickId ?? null), mesh, material: desc, materialIndex,
      layer: materialLayer(desc), records, count, boundsRadius: o.boundsRadius ?? mesh.bounds?.radius ?? 1, maxDistance: o.maxDistance ?? 0,
      ...(Number.isFinite(o.minDistance) && o.minDistance > 0 ? { minDistance: o.minDistance } : {}),
      ...(o.leafLighting ? { leafLighting: true } : {}),
      ...(o.receiveSkyMap === false ? { receiveSkyMap: false } : {}),
      ...(o.rangeFromOrigin ? { rangeFromOrigin: true } : {}),
      castShadow: o.castShadow ?? true, visible: o.visible ?? true,
    };
    for (const k of SCATTER_EXTRAS) if (o[k] != null) entry[k] = o[k];
    scatterLayers.push(entry);
    return entry;
  }

  function addLight(light) { readLight(light, lights.length); return lights.push(light) - 1; }

  /** Register a skin / skeleton in `scene.skins`, assigning its `index` / `skinIndex` if unset, and return the index. */
  function addSkin(skin) {
    needObject(skin, 'addSkin');
    const existing = skins.indexOf(skin);
    if (existing >= 0) return existing;
    const idx = skins.length;
    skins.push(skin);
    try {
      if (skin.index == null) skin.index = idx;
      if ('skinIndex' in skin && skin.skinIndex === 0 && idx > 0) skin.skinIndex = idx;
    } catch { /* frozen or read-only skin descriptor */ }
    return idx;
  }

  /** Add an LTC area light (`rect`, `disk`, or `tube`) stored as plain data in `scene.areaLights`. */
  function addAreaLight(desc) {
    needObject(desc, 'addAreaLight');
    const id = desc.id != null ? String(desc.id) : `area_light_${areaLights.length}`, where = `addAreaLight("${id}")`;
    const rawShape = desc.shape ?? (desc.type && desc.type !== 'area' ? desc.type : 'rect');
    const shape = String(rawShape).trim().toLowerCase();
    if (!AREA_SHAPES.includes(shape)) fail(`${where}: unknown shape "${rawShape}" (valid: ${AREA_SHAPES.join(', ')}).${didYouMean(shape, AREA_SHAPES)}`);
    const rawDir = desc.dir ?? desc.direction ?? desc.normal;
    const hasDir = rawDir != null, hasRight = desc.right != null, hasUp = desc.up != null;
    const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const norm3 = (v, fb) => { const l = Math.hypot(v[0], v[1], v[2]); return l > 1e-8 ? [v[0] / l, v[1] / l, v[2] / l] : fb; };
    const ortho = (v, axis, fb) => {
      const d = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
      const p = [v[0] - axis[0] * d, v[1] - axis[1] * d, v[2] - axis[2] * d];
      if (Math.hypot(p[0], p[1], p[2]) > 1e-6) return norm3(p, fb);
      const d2 = fb[0] * axis[0] + fb[1] * axis[1] + fb[2] * axis[2];
      const p2 = [fb[0] - axis[0] * d2, fb[1] - axis[1] * d2, fb[2] - axis[2] * d2];
      return norm3(p2, Math.abs(axis[0]) > 0.9 ? [0, 0, 1] : [1, 0, 0]);
    };
    let dir, right, up;
    if (!hasDir && hasRight && hasUp) {
      right = vec3Check(desc.right, [1, 0, 0], where, 'right', true);
      up = ortho(vec3Check(desc.up, [0, 0, 1], where, 'up', true), right, Math.abs(right[1]) > 0.9 ? [0, 0, 1] : [0, 1, 0]);
      dir = norm3(cross3(right, up), [0, -1, 0]);
    } else if (!hasDir && hasRight) {
      right = vec3Check(desc.right, [1, 0, 0], where, 'right', true);
      dir = ortho([0, -1, 0], right, [0, 0, -1]);
      up = norm3(cross3(dir, right), [0, 0, 1]);
    } else {
      dir = vec3Check(rawDir, [0, -1, 0], where, desc.dir != null ? 'dir' : (desc.direction != null ? 'direction' : 'normal'), true);
      if (hasRight) {
        right = ortho(vec3Check(desc.right, [1, 0, 0], where, 'right', true), dir, Math.abs(dir[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]);
        up = norm3(cross3(dir, right), [0, 0, 1]);
      } else {
        const defUp = Math.abs(dir[1]) > 0.98 ? [0, 0, 1] : [0, 1, 0];
        up = ortho(hasUp ? vec3Check(desc.up, defUp, where, 'up', true) : defUp, dir, defUp);
        right = norm3(cross3(up, dir), [1, 0, 0]);
      }
    }
    const posNum = (k, fb) => finiteNumber(desc[k], fb, where, k, 0, Infinity, true);
    const entry = {
      id, ...(desc.name != null ? { name: String(desc.name) } : null),
      type: shape, shape, pos: vec3Check(desc.pos ?? desc.position, [0, 3, 0], where, 'pos'), dir, right, up,
      color: desc.color != null ? parseColorLinear(desc.color, [1, 1, 1], `${where} color`) : [1, 1, 1],
      intensity: finiteNumber(desc.intensity, 10, where, 'intensity', 0),
      twoSided: Boolean(desc.twoSided), castShadow: Boolean(desc.castShadow), enabled: desc.enabled !== false,
    };
    if (desc.range != null) entry.range = posNum('range', 20);
    if (desc.layerMask != null) entry.layerMask = desc.layerMask >>> 0;
    if (desc.userData !== undefined) entry.userData = desc.userData;
    if (shape === 'rect') { entry.width = posNum('width', 1); entry.height = posNum('height', 1); }
    else { entry.radius = posNum('radius', shape === 'disk' ? 0.5 : 0.05); if (shape === 'tube') entry.length = posNum('length', 1); }
    areaLights.push(entry);
    return entry;
  }

  /** Add a room-bounded DDGI volume stored as plain data in `scene.giVolumes`. */
  function addGiVolume(desc) {
    needObject(desc, 'addGiVolume');
    const id = desc.id != null ? String(desc.id) : `gi_${giVolumes.length}`, where = `addGiVolume("${id}")`;
    const min = vec3Check(desc.min, null, where, 'min'), max = vec3Check(desc.max, null, where, 'max');
    for (let k = 0; k < 3; k++) if (min[k] >= max[k]) fail(`${where}: min[${k}] must be < max[${k}].`);
    const probeSpacing = finiteNumber(desc.probeSpacing, 1.5, where, 'probeSpacing', 0, Infinity, true);
    const nonNeg = (v, fb) => (Number.isFinite(v) && v >= 0 ? v : fb);
    const entry = {
      id, min, max, probeSpacing,
      probeCounts: [0, 1, 2].map((k) => Math.max(2, desc.probeCounts ? Math.round(desc.probeCounts[k]) : Math.ceil((max[k] - min[k]) / probeSpacing) + 1)),
      priority: Number.isFinite(desc.priority) ? desc.priority : 0,
      fadeDistance: nonNeg(desc.fadeDistance, 0.25), normalBias: nonNeg(desc.normalBias, 0.05), viewBias: nonNeg(desc.viewBias, 0.2),
      enabled: desc.enabled !== false,
    };
    if (desc.portals) entry.portals = desc.portals;
    if (desc.userData !== undefined) entry.userData = desc.userData;
    warnOnce('scene.addGiVolume() / setGI({ volumes }) is an experimental preview: room-bounded GI volumes are not wired into live scene shading and activate no bounced light. Use gi: "ddgi" (or viewer.setGI("ddgi")) for live bounced light instead.');
    giVolumes.push(entry);
    return entry;
  }

  /** Add a projected OBB decal stored as plain data in `scene.decals`. */
  function addDecal(desc) {
    needObject(desc, 'addDecal');
    const id = desc.id != null ? String(desc.id) : `decal_${decals.length}`, where = `addDecal("${id}")`;
    const tf = normalizeTransform(desc, null, where);
    const s = desc.size == null ? null : (typeof desc.size === 'number' ? [desc.size, desc.size, desc.size] : desc.size);
    const halfExtents = vec3Check(desc.halfExtents ?? (s && [s[0] * 0.5, s[1] * 0.5, s[2] * 0.5]), [0.5, 0.25, 0.5], where, 'halfExtents/size', false, true);
    const entry = {
      id, pos: tf.pos, rot: tf.rot, scale: tf.scale, ...(tf.quat ? { quat: tf.quat } : {}),
      halfExtents, matrix: tf.matrix, invMatrix: mat4.invert(tf.matrix),
      color: desc.color != null ? parseColorLinear(desc.color, [1, 1, 1], `${where} color`) : [1, 1, 1],
      opacity: finiteNumber(desc.opacity, 1, where, 'opacity', 0, 1),
      priority: Number.isFinite(desc.priority) ? Math.round(desc.priority) : 0,
      fadeAngleDeg: finiteNumber(desc.fadeAngle ?? desc.angleFade ?? desc.fadeAngleDeg, 75, where, 'fadeAngleDeg', 1, 180),
      layerMask: (desc.layerMask ?? -1) >>> 0,
      visible: desc.visible !== false,
    };
    if (desc.roughness != null) entry.roughness = clamp(Number(desc.roughness), 0, 1);
    if (desc.metallic != null) entry.metallic = clamp(Number(desc.metallic), 0, 1);
    if (desc.emissive != null) entry.emissive = parseColorLinear(desc.emissive, [0, 0, 0], `${where} emissive`);
    if (desc.normalStrength != null) entry.normalStrength = clamp(Number(desc.normalStrength), 0, 4);
    for (const k of ['baseColorTexture', 'texture', 'normalTexture', 'metallicRoughnessTexture', 'emissiveTexture', 'userData']) if (desc[k] != null) entry[k] = desc[k];
    decals.push(entry);
    return entry;
  }

  if (o) {
    for (const l of o.lights ?? []) addLight(l);
    for (const sk of o.skins ?? []) addSkin(sk);
    for (const g of o.giVolumes ?? []) addGiVolume(g);
    for (const d of o.decals ?? []) addDecal(d);
    for (const a of o.areaLights ?? []) addAreaLight(a);
    for (const k in o) if (Object.hasOwn(o, k) && !ENVIRONMENT_KEYS.has(k) && !(k in scene)) scene[k] = o[k];
  }
  return scene;
}
