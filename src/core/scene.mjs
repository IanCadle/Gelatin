// The scene container, object transforms, and the one way to look things up by id.
import { materialLayer, RENDER_LAYERS } from './material.mjs';
import { mat4, quatNormalize, quatToEuler } from './math.mjs';
import { ANYTHING, didYouMean, DIRECTION, numberFrom, oneOf, readOptions, TRIPLE, warnOnce, warnUnknownKeys } from './names.mjs';
import { resolveUniquePickId } from './random.mjs';

/** Where in the source a node, mesh or material came from, for diagnostics. */
export function sourceTag(semanticId, meta = {}) {
  return { semanticId, file: meta.file ?? null, line: meta.line ?? null, kind: meta.kind ?? 'node' };
}

const OLD_TRANSFORM_KEYS = { position: 'pos', translation: 'pos', rotation: 'rot', quaternion: 'quat' };

function sameTurnAndSize(a, b) {
  let size = 0;
  for (let k = 0; k < 11; k++) size = Math.max(size, Math.abs(b[k]));
  for (let k = 0; k < 11; k++) if (!(Math.abs(a[k] - b[k]) <= 1e-5 * size)) return false;
  return true;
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
export function normalizeTransform(input = null, prev = null, where = 'transform') {
  const t = input?.length === 16 ? { matrix: input } : input ?? {};
  for (const [old, key] of Object.entries(OLD_TRANSFORM_KEYS)) {
    if (t[old] !== undefined) throw new Error(`[Gelatin4] ${where}: use "${key}", not "${old}".`);
  }
  const list = (key, value, ...sizes) => {
    const a = Array.from(value);
    if (!sizes.includes(a.length) || !a.every(Number.isFinite)) {
      throw new Error(`[Gelatin4] ${where}: ${key} must be ${sizes.join(' or ')} finite numbers, got ${JSON.stringify(a)}.`);
    }
    return a;
  };
  const unit = (key, value) => {
    const q = list(key, value, 4);
    if (Math.hypot(...q) === 0) throw new Error(`[Gelatin4] ${where}: ${key} is a zero quaternion, which has no direction.`);
    return quatNormalize(q);
  };

  if (t.matrix != null) {
    const matrix = Float32Array.from(list('matrix', t.matrix, 16));
    if (t.pos != null) matrix.set(list('pos', t.pos, 3), 12);
    const { pos, quat, scale } = mat4.decompose(matrix);
    const idle = ['rot', 'quat', 'scale'].filter((key) => t[key] != null);
    if (idle.length && !sameTurnAndSize(mat4.fromTRS(pos, t.quat || t.rot ? t.rot : quatToEuler(quat), t.scale ?? scale, t.quat), matrix)) {
      warnOnce(`${where}: ${idle.join(' and ')} beside a matrix is not used, because the matrix holds the turn and the size too. Give one or the other.`);
    }
    return { pos, rot: quatToEuler(quat), scale, quat, matrix };
  }
  const pos = t.pos != null ? list('pos', t.pos, 3) : [...(prev?.pos ?? [0, 0, 0])];
  const scale = t.scale != null ? list('scale', typeof t.scale === 'number' ? [t.scale, t.scale, t.scale] : t.scale, 3) : [...(prev?.scale ?? [1, 1, 1])];
  let rot, quat = null;
  if (t.quat != null) quat = unit('quat', t.quat);
  else if (t.rot != null) {
    rot = list('rot', t.rot, 3, 4);
    if (rot.length === 4) quat = unit('rot', rot);
  } else {
    rot = [...(prev?.rot ?? [0, 0, 0])];
    if (prev?.quat) quat = [...prev.quat];
  }
  if (quat) rot = quatToEuler(quat);
  return { pos, rot, scale, quat, matrix: mat4.fromTRS(pos, rot, scale, quat) };
}

// What an entry keeps of its place, so that each part of it is written down once: position, angles and scale. A matrix that is
// skewed, which those cannot say, is kept as it is.
const kept = ({ pos, rot, scale, matrix }, fromMatrix) => (fromMatrix && !sameTurnAndSize(mat4.fromTRS(pos, rot, scale), matrix) ? { matrix } : { pos, rot, scale });
const PLACE_KEYS = ['pos', 'rot', 'quat', 'scale', 'matrix'];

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

/**
 * Find an object. A string is the whole id, dots included, then a name. A number is a pick id, the stable number that picking
 * returns; it is never a position in `scene.objects`, because positions move when objects are removed.
 * An object entry finds itself while it is still in the scene. Returns the entry, or null.
 */
// ponytail: linear scan; keep an id Map beside the scene if thousands of lookups per frame show up in a profile.
export function findObject(scene, ref) {
  const objects = scene?.objects ?? [];
  if (typeof ref === 'string') return objects.find((o) => o.id === ref) ?? objects.find((o) => o.name === ref) ?? null;
  if (typeof ref === 'number') return objects.find((o) => o.pickId === ref) ?? null;
  return objects.includes(ref) ? ref : null;
}

/**
 * Find a material. A string is the id of an object or scatter layer first (giving the material it wears), then a material id,
 * then a material name. A number is the index addMaterial() returned; materials are never removed, so it stays right.
 * Returns the material, or null.
 */
export function findMaterial(scene, ref) {
  const materials = scene?.materials ?? [];
  if (typeof ref === 'number') return materials[ref] ?? null;
  if (typeof ref !== 'string') return materials.includes(ref) ? ref : null;
  const worn = entryById(scene, ref);
  if (worn) return wornMaterial(scene, worn);
  return materials.find((m) => m.id === ref) ?? materials.find((m) => m.name === ref) ?? null;
}

const entryById = (scene, id) => [scene?.objects, scene?.scatterLayers].flatMap((list) => list ?? []).find((o) => o.id === id);

/**
 * The material an object or scatter layer asks for: its `material` when that is one, else the one at `materialIndex`, else the one
 * `material` gives the id, name or index of, else the first of the scene. Null when the scene has no such material.
 * `find` looks an id, name or index up, for a caller that has something faster than reading the list.
 */
export function wornMaterial(scene, entry, find = (ref) => findMaterial({ materials: scene?.materials }, ref)) {
  const { material: ref, materialIndex: at } = entry;
  if (ref && typeof ref === 'object') return ref;
  return (typeof at === 'number' && scene?.materials?.[at]) || (find((typeof ref === 'string' ? ref : at ?? ref) ?? 0) ?? null);
}

const freeId = (materials, wanted) => {
  let id = wanted;
  for (let n = 2; materials.some((m) => m.id === id); n++) id = `${wanted}_${n}`;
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
const ADD_EXTRAS = ['userData', 'sharedPickId', 'skinIndex', 'nodeIndex', 'meshIndex', 'primitiveIndex', 'allowOverlap', 'isGround', 'floatingAllowed', 'collidable', 'ignorePinClearance'];
const SCATTER_EXTRAS = ['userData', 'nodeIndex', 'instanceTransforms', 'floatingAllowed'];
// A spread keeps a pure call alive in bundlers unless it is inside a function.
const ADD_KEYS = /* @__PURE__ */ (() => new Set([
  'pos', 'rot', 'quat', 'scale', 'matrix', 'layer', 'castShadow', 'receiveShadow', 'visible',
  'pickId', 'name', 'morphWeights', 'sourceTag', ...ADD_EXTRAS,
]))();
const REMOVED_ADD_KEYS = { tags: 'userData', meta: 'userData', bounds: 'Bounds belong to the mesh: set mesh.bounds.' };
const SCATTER_KEYS = /* @__PURE__ */ (() => ['pickId', 'name', 'boundsRadius', 'maxDistance', 'castShadow', 'visible', ...SCATTER_EXTRAS])();
const MATERIAL_SETS_CUTOFF = 'Set alphaCutoff on the material.';
const REMOVED_SCATTER_KEYS = { maxDrawDist: 'maxDistance', alphaCutoff: MATERIAL_SETS_CUTOFF, alphaCutout: MATERIAL_SETS_CUTOFF };

const HALF_ANGLE = [(v) => v >= 0 && v < Math.PI, 'radians from 0 to pi'];
/** Every setting of a light, with what it must be. `nodeIndex` is the glTF node that an imported light came from. */
export const LIGHT_SETTINGS = /* @__PURE__ */ (() => ({
  id: ANYTHING, name: ANYTHING, type: oneOf(['point', 'spot', 'directional']), pos: TRIPLE, dir: DIRECTION, color: ANYTHING, intensity: numberFrom(0), range: numberFrom(0.001),
  radius: numberFrom(0), innerCone: HALF_ANGLE, outerCone: HALF_ANGLE, castShadow: ANYTHING, enabled: ANYTHING, nodeIndex: ANYTHING,
}))();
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
export function createScene(environment = {}, { materials: given = [] } = {}) {
  const objects = [], materials = [], scatterLayers = [], lights = [];
  const usedPickIds = new Set(), usedIds = new Set();

  const push = (desc, wanted) => {
    let n = materials.length;
    while (materials.some((m) => m.id === `mat_${n}`)) n++;
    materials.push({ ...desc, id: wanted == null ? `mat_${n}` : freeId(materials, wanted) });
    return materials.length - 1;
  };
  for (const desc of given) push(desc, desc.id);

  /** Add a material and return its index. Adding the same id with the same settings again returns the first index. */
  function addMaterial(desc) {
    if (!desc || typeof desc !== 'object') throw new Error(`[Gelatin4] addMaterial: expected a material description, got ${JSON.stringify(desc)}.`);
    const at = desc.id == null ? -1 : materials.findIndex((m) => m.id === desc.id);
    if (at >= 0 && sameMaterial(materials[at], desc)) return at;
    const index = push(desc, desc.id);
    if (at >= 0) warnOnce(`addMaterial: id "${desc.id}" is already used by a different material; the new one is "${materials[index].id}".`);
    return index;
  }

  function materialAt(material, where) {
    if (typeof material === 'string') {
      const found = materials.findIndex((m) => m.id === material);
      if (found < 0) throw new Error(`[Gelatin4] ${where}: there is no material "${material}".${didYouMean(material, materials.map((m) => m.id))} Add it first, or give its settings.`);
      return found;
    }
    const index = typeof material === 'number' ? material : addMaterial(material);
    if (!materials[index]) throw new Error(`[Gelatin4] ${where}: there is no material ${index}; the scene has ${materials.length}.`);
    return index;
  }

  /** Add an object. Returns its entry, which is also in `scene.objects`. */
  function add(id, mesh, material, opts = {}) {
    const where = `scene.add("${id}")`, o = opts ?? {};
    warnUnknownKeys(o, ADD_KEYS, where, { ...REMOVED_ADD_KEYS, ...OLD_TRANSFORM_KEYS });
    // An id may come back after its object was removed, so a hit is checked against the live list.
    if (usedIds.has(id) && objects.some((x) => x.id === id)) warnOnce(`${where}: the id is already used; looking it up finds the first one.`);
    const transform = kept(normalizeTransform(o, null, where), o.matrix != null);
    const materialIndex = materialAt(material, where);
    const desc = materials[materialIndex];
    let layer = o.layer ?? materialLayer(desc);
    if (!RENDER_LAYERS.includes(layer)) {
      warnOnce(`${where}: unknown layer "${layer}" (valid: ${RENDER_LAYERS.join(', ')}).${didYouMean(layer, RENDER_LAYERS)}`);
      layer = materialLayer(desc);
    }
    const entry = {
      id,
      name: o.name ?? id,
      pickId: resolveUniquePickId(id, usedPickIds, o.pickId ?? null),
      mesh,
      material: desc,
      materialIndex,
      transform,
      layer,
      castShadow: o.castShadow ?? (layer !== 'water' && layer !== 'wboit'),
      receiveShadow: o.receiveShadow ?? true,
      visible: o.visible ?? true,
      sourceTag: o.sourceTag ?? sourceTag(id, { kind: 'mesh' }),
    };
    for (const key of ADD_EXTRAS) if (o[key] != null) entry[key] = o[key];
    if (o.morphWeights) entry.morphWeights = Float32Array.from(o.morphWeights);
    usedIds.add(id);
    objects.push(entry);
    return entry;
  }

  /** Add `count` instances of one mesh from packCompactScatter() records. `maxDistance` 0 draws them at any distance. */
  function addScatter(id, mesh, material, records, count, opts = {}) {
    const where = `scene.addScatter("${id}")`, o = opts ?? {};
    warnUnknownKeys(o, SCATTER_KEYS, where, REMOVED_SCATTER_KEYS);
    const materialIndex = materialAt(material, where);
    const entry = {
      id,
      name: o.name ?? id,
      pickId: resolveUniquePickId(id, usedPickIds, o.pickId ?? null),
      mesh,
      material: materials[materialIndex],
      materialIndex,
      layer: materialLayer(materials[materialIndex]),
      records,
      count,
      boundsRadius: o.boundsRadius ?? mesh.bounds?.radius ?? 1,
      maxDistance: o.maxDistance ?? 0,
      castShadow: o.castShadow ?? true,
      visible: o.visible ?? true,
    };
    for (const key of SCATTER_EXTRAS) if (o[key] != null) entry[key] = o[key];
    scatterLayers.push(entry);
    return entry;
  }

  const addLight = (light) => { readLight(light, lights.length); return lights.push(light) - 1; };

  return { environment, objects, materials, scatterLayers, lights, addMaterial, add, addScatter, addLight };
}
