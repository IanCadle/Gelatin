// The gelatin.ir.v1 document: which keys it may hold, how raw input is read, and how its parts refer to each other.
//
// `readIR` is the only reader of outside input. It runs once at each entry point and returns a canonical document in
// which every value is stored in exactly one place:
//   - a transform is on the entry (never in params)
//   - generator parameters use their real names (never aliases or a compound `size`)
//   - the width, deckThickness and lateralShift of a span are parameters of the spanning object
// The rest of src/ir relies on that shape and does not check it again.

import { didYouMean, MATERIAL_KEYS, normalizeTransform, RENDER_LAYERS, warnOnce } from '../core/index.mjs';
import { paramTargets, resolveGeneratorName, takesParam, takesSize } from './generators.mjs';
import { clone, isObject, nonFinitePath, problem } from './util.mjs';

export const IR_SCHEMA = 'gelatin.ir.v1';

const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;
const ROOT_KEYS = ['schema', 'revision', 'base', 'layout', 'patches', 'pins', 'tombstones', 'meta', 'giVolumes'];
const ENTRY_KEYS = [
  'id', 'name', 'generator', 'version', 'params', 'pos', 'rot', 'quat', 'scale', 'size', 'material', 'layer', 'sockets',
  'collidable', 'allowOverlap', 'ignorePinClearance', 'isGround', 'floatingAllowed', 'sourceTag',
];
// Where a setting belongs that is easily written one level too high, or under the name it has elsewhere.
const ROOT_HOMES = { camera: 'meta.camera', environment: 'meta.environment', constraints: 'layout.constraints' };
const ENTRY_HOMES = { position: 'pos', rotation: 'rot', type: 'generator', kind: 'generator' };
const TOMBSTONE_KEYS = ['id', 'deletedAtRevision', 'reason', 'snapshot'];
const FLAGS = ['collidable', 'allowOverlap', 'ignorePinClearance', 'isGround', 'floatingAllowed'];
const TRANSFORM_KEYS = ['pos', 'rot', 'quat', 'scale'];
export const SPAN_PARAMS = ['width', 'deckThickness', 'lateralShift'];

/** Does this JSON value claim to be an IR document (rather than a scene with `objects`)? */
export function isIRDocument(doc) {
  return isObject(doc) && !Array.isArray(doc.objects) && !Array.isArray(doc.nodes) &&
    (doc.schema !== undefined || doc.base !== undefined || isObject(doc.layout));
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const show = (v) => (v === null ? 'null' : Array.isArray(v) ? `array ${JSON.stringify(v)}` : typeof v === 'object' ? 'object' : JSON.stringify(v) ?? typeof v);

/**
 * Write one document key of an entry to the place that owns it. With `keep`, a value that is already there wins and a
 * different one is an error; without it (a patch), the new value replaces the old one.
 */
export function writeParam(entry, key, value, keep = false) {
  const moves = TRANSFORM_KEYS.includes(key) ? [[entry, key, value]]
    : paramTargets(entry.generator, key, value).map(([name, v]) => [entry.params, name, v]);
  for (const [owner, name, v] of moves) {
    if (keep && owner[name] !== undefined && !same(owner[name], v)) {
      throw new TypeError(`"${key}" = ${JSON.stringify(v)} and "${name}" = ${JSON.stringify(owner[name])} set the same value; keep one`);
    }
    owner[name] = v;
  }
}

/** The parameter that holds a span value on its subject. A subject of an unknown generator may call it `thickness`. */
export function spanParamKey(entry, key) {
  return key === 'deckThickness' && !resolveGeneratorName(entry.generator) && entry.params.thickness !== undefined && entry.params.deckThickness === undefined
    ? 'thickness' : key;
}

/** Read outside input. Returns { ir, issues }; `ir` is only meaningful when there are no issues. */
export function readIR(raw) {
  const issues = [];
  const bad = (code, id, message, fixHint) => issues.push(problem(code, id, message, fixHint));
  const ir = { schema: IR_SCHEMA, revision: 0, base: {}, layout: { constraints: [] }, patches: [], pins: {}, tombstones: {}, meta: {} };
  if (!isObject(raw)) {
    bad('IR_INVALID_ROOT', null, `IR document must be a JSON object, got ${show(raw)}`, `Use createIR({ base, layout, pins }) with schema "${IR_SCHEMA}"`);
    return { ir, issues };
  }

  const checkKeys = (obj, allowed, id, where, homeOf = () => null) => {
    for (const k of Object.keys(obj)) {
      if (!allowed.includes(k)) {
        const home = homeOf(k);
        bad('IR_UNKNOWN_KEY', id, `Unknown key "${k}" on ${where}.${home ? ` Write it as "${home}".` : didYouMean(k, allowed)}`, `Allowed keys: ${allowed.join(', ')}`);
      }
    }
  };
  const checkFinite = (value, id, where) => {
    const at = nonFinitePath(value, where);
    if (at) bad('NON_FINITE_VALUE', id, `${at} is not a finite number`, 'Use finite numbers only');
  };
  const checkVec3 = (value, id, where) => {
    if (!Array.isArray(value) || value.length !== 3 || !value.every(Number.isFinite)) {
      bad('IR_INVALID_TRANSFORM', id, `${where} must be [x, y, z] with three finite numbers, got ${show(value)}`, 'Give three finite numbers');
    }
  };
  /** [id, copy] for each item of a layer given as a map, or as an array of items that carry their id. */
  const readItems = (layer, name, what) => {
    if (layer === undefined) return [];
    if (layer === null || typeof layer !== 'object') {
      bad(`IR_INVALID_${name.toUpperCase()}`, null, `IR "${name}" must be a map of ${what === 'entry' ? 'entries' : `${what}s`} by id, got ${show(layer)}`, `Use { "${what}Id": { ... } }`);
      return [];
    }
    const seen = new Set();
    const out = [];
    for (const [key, item] of Object.entries(layer)) {
      if (item === undefined) continue;
      const id = Array.isArray(layer) ? item?.id : key;
      if (!isObject(item) || typeof id !== 'string' || !id.trim() || id === '__proto__') {
        bad('IR_INVALID_ITEM', typeof id === 'string' ? id : null, `${name}[${JSON.stringify(key)}] must be an object${Array.isArray(layer) ? ' with a string "id"' : ' under a usable id'}, got ${show(item)}`, `Give each ${what} as an object`);
      } else if (seen.has(id)) {
        bad('IR_DUPLICATE_ID', id, `${name} holds "${id}" twice`, 'Give each item its own id');
      } else if (item.id !== undefined && item.id !== id) {
        bad('IR_ID_MISMATCH', id, `${name} entry "${id}" has a different id "${item.id}" inside`, `Set its id to "${id}" or leave it out`);
      } else {
        seen.add(id);
        out.push([id, { id, ...clone(item) }]);
      }
    }
    return out;
  };

  checkKeys(raw, ROOT_KEYS, null, 'the IR document', (k) => ROOT_HOMES[k]);
  if (raw.schema !== undefined && raw.schema !== IR_SCHEMA) {
    bad('IR_SCHEMA_MISMATCH', null, `Invalid IR schema ${show(raw.schema)} (expected "${IR_SCHEMA}")`, `Set schema to "${IR_SCHEMA}"`);
  }
  if (raw.revision !== undefined) {
    ir.revision = raw.revision;
    if (!Number.isInteger(raw.revision) || raw.revision < 0) {
      bad('IR_INVALID_REVISION', null, `IR revision must be a whole number >= 0, got ${show(raw.revision)}`, 'Start at 0; applyPatch() counts it up');
    }
  }

  const readEntry = (id, e) => {
    const where = `base entry "${id}"`;
    checkKeys(e, ENTRY_KEYS, id, where, (k) => ENTRY_HOMES[k] ?? (takesParam(e.generator, k) ? `params.${k}` : MATERIAL_KEYS.has(k) ? `material.${k}` : null));
    e.version ??= '1.0.0';
    e.generator ??= 'primitive';
    e.params ??= {};
    if (typeof e.version !== 'string' || !SEMVER_RE.test(e.version)) {
      bad('IR_INVALID_SEMVER', id, `${where} has an invalid semver version ${show(e.version)}`, 'Use a version such as "1.0.0"');
    }
    if (typeof e.generator !== 'string') {
      bad('IR_UNKNOWN_GENERATOR', id, `generator of ${where} must be a name, got ${show(e.generator)}`, 'Give the generator as a string');
      return e;
    }
    if (!isObject(e.params)) {
      bad('IR_INVALID_PARAM', id, `params of ${where} must be an object, got ${show(e.params)}`, 'Give params as { name: value }');
      return e;
    }
    try {
      const params = e.params;
      e.params = {};
      for (const [k, v] of Object.entries(params)) writeParam(e, k, v, true);
      if (e.size !== undefined && resolveGeneratorName(e.generator)) {
        if (!takesSize(e.generator)) throw new TypeError(`"size" has no effect on ${resolveGeneratorName(e.generator)}; set its own parameters`);
        writeParam(e, 'size', e.size, true);
        delete e.size;
      }
    } catch (err) {
      bad('IR_INVALID_PARAM', id, `${where}: ${err.message}`, 'Set each value once, under its own name');
    }
    const given = Object.fromEntries(TRANSFORM_KEYS.filter((k) => e[k] !== undefined).map((k) => [k, e[k]]));
    try {
      const full = normalizeTransform(given, null, where);
      for (const k of TRANSFORM_KEYS) delete e[k];
      if (given.pos != null) e.pos = full.pos;
      if (given.rot != null || given.quat != null) e.rot = full.rot; // the solver turns objects by their angles
      if (given.scale != null) e.scale = full.scale;
    } catch (err) {
      bad('IR_INVALID_TRANSFORM', id, err.message.replace('[Gelatin] ', ''), 'Use pos: [x, y, z], rot: [x, y, z] in radians and scale: a number or [x, y, z]');
    }
    if (e.size !== undefined) checkVec3(e.size, id, `"size" of ${where}`);
    if (Array.isArray(e.size) && !e.size.every((v) => v > 0)) {
      bad('IR_INVALID_PARAM', id, `"size" of ${where} must be positive, got ${show(e.size)}`, 'Give [width, height, length] in metres');
    }
    checkFinite(e.params, id, `${id}.params`);
    for (const k of FLAGS) {
      if (e[k] !== undefined && typeof e[k] !== 'boolean') bad('IR_INVALID_FLAG', id, `"${k}" of ${where} must be true or false, got ${show(e[k])}`, `Set ${k} to true or false`);
    }
    if (e.layer !== undefined && !RENDER_LAYERS.includes(e.layer)) {
      bad('INVALID_LAYER', id, `layer ${show(e.layer)} of ${where} does not exist.${didYouMean(e.layer, RENDER_LAYERS)}`, `Use one of: ${RENDER_LAYERS.join(', ')}`);
    }
    if (e.material !== undefined && !isObject(e.material)) {
      bad('IR_INVALID_MATERIAL', id, `material of ${where} must be an object, got ${show(e.material)}`, 'Use material: { color: "#rrggbb", roughness: 0.5 }');
    }
    if (e.sockets !== undefined && !isObject(e.sockets)) {
      bad('IR_INVALID_SOCKET', id, `sockets of ${where} must be a map, got ${show(e.sockets)}`, 'Use sockets: { name: { pos: [x, y, z], normal: [x, y, z] } }');
    } else {
      for (const [name, s] of Object.entries(e.sockets ?? {})) {
        if (!isObject(s)) bad('IR_INVALID_SOCKET', id, `socket "${name}" of ${where} must be an object, got ${show(s)}`, 'Use { pos: [x, y, z], normal: [x, y, z] }');
        else for (const k of ['pos', 'normal']) if (s[k] !== undefined) checkVec3(s[k], id, `"${k}" of socket "${id}.${name}"`);
      }
    }
    return e;
  };
  for (const [id, entry] of readItems(raw.base, 'base', 'entry')) ir.base[id] = readEntry(id, entry);

  for (const [id, tomb] of readItems(raw.tombstones, 'tombstones', 'tombstone')) {
    checkKeys(tomb, TOMBSTONE_KEYS, id, `tombstone "${id}"`);
    if (Object.hasOwn(ir.base, id)) {
      bad('IR_DUPLICATE_ID', id, `"${id}" is in base and in tombstones at the same time`, 'Delete one of the two');
    }
    ir.tombstones[id] = tomb;
  }

  // The solver checks kinds, options and references, and reports what is wrong as conflicts.
  const constraints = Array.isArray(raw.layout) ? raw.layout : isObject(raw.layout) || raw.layout === undefined ? raw.layout?.constraints ?? [] : null;
  if (isObject(raw.layout)) checkKeys(raw.layout, ['constraints'], null, '"layout"');
  if (!Array.isArray(constraints)) {
    bad('IR_INVALID_LAYOUT', null, `IR "layout" must be { constraints: [...] }, got ${show(raw.layout)}`, 'Set layout to { constraints: [] }');
  } else {
    ir.layout.constraints = constraints.map((source, i) => {
      const c = clone(source);
      if (!isObject(c)) {
        bad('IR_INVALID_CONSTRAINT', null, `layout.constraints[${i}] must be an object, got ${show(c)}`, 'Example: { kind: "ground", subject: "deck" }');
        return c;
      }
      const subject = Object.hasOwn(ir.base, c.subject) ? ir.base[c.subject] : null;
      if (c.kind === 'span' && subject && isObject(subject.params)) {
        for (const key of SPAN_PARAMS) {
          if (c[key] === undefined) continue;
          try {
            writeParam(subject, spanParamKey(subject, key), c[key], true);
            delete c[key];
          } catch (err) {
            bad('IR_INVALID_CONSTRAINT', c.subject, `The span of "${c.subject}" and its base entry disagree: ${err.message}`, `Set ${key} on the base entry "${c.subject}" only`);
          }
        }
      }
      return c;
    });
  }

  // The solver checks the fields of a pin. A pin named after an object holds that object, also once it is deleted.
  for (const [id, pin] of readItems(raw.pins, 'pins', 'pin')) {
    if (pin.target === undefined && Object.hasOwn(ir.base, id)) pin.target = id;
    pin.space ??= pin.socket ? 'socket' : 'world';
    const unused = pin.space === 'socket' ? 'worldPos' : 'socket';
    if (pin[unused] != null) warnOnce(`IR pin "${id}" is ${pin.space === 'socket' ? 'on a socket' : 'in the world'}, so its "${unused}" is left out. Give a pin either "worldPos" or "socket".`);
    delete pin[unused];
    ir.pins[id] = pin;
  }

  if (raw.patches !== undefined) {
    if (Array.isArray(raw.patches)) ir.patches = clone(raw.patches);
    else bad('IR_INVALID_PATCHES', null, `IR "patches" must be an array, got ${show(raw.patches)}`, 'Start with patches: []');
  }
  if (raw.meta !== undefined) {
    if (isObject(raw.meta)) {
      ir.meta = clone(raw.meta);
      const { environment, camera } = raw.meta;
      if (environment != null && typeof environment !== 'string' && !isObject(environment)) bad('INVALID_ENVIRONMENT', null, `meta.environment must be a preset name or an object, got ${show(environment)}`, 'Use meta: { environment: "studio" }');
      if (camera != null && !isObject(camera)) bad('CAMERA', null, `meta.camera must be an object, got ${show(camera)}`, 'Use meta: { camera: { eye: [x, y, z], target: [x, y, z] } }');
    }
    else bad('IR_INVALID_META', null, `IR "meta" must be an object, got ${show(raw.meta)}`, 'Use meta: {}');
  }
  if (raw.giVolumes !== undefined) {
    if (!Array.isArray(raw.giVolumes)) {
      bad('IR_INVALID_GI_VOLUMES', null, `IR "giVolumes" must be an array of GI volume boxes, got ${show(raw.giVolumes)}`, 'Use giVolumes: [{ id: "room", min: [-5, 0, -5], max: [5, 3, 5] }]');
    } else {
      ir.giVolumes = raw.giVolumes.map((vol, i) => {
        if (!isObject(vol)) {
          bad('IR_INVALID_GI_VOLUMES', null, `giVolumes[${i}] must be an object, got ${show(vol)}`, 'Give each GI volume as { id?, min, max } or { id?, center, halfExtents }');
          return clone(vol);
        }
        const vid = typeof vol.id === 'string' ? vol.id : null;
        checkFinite(vol, vid, `giVolumes[${i}]`);
        for (const k of ['min', 'max', 'center', 'halfExtents', 'size']) {
          if (vol[k] !== undefined) checkVec3(vol[k], vid, `giVolumes[${i}].${k}`);
        }
        if (Array.isArray(vol.min) && Array.isArray(vol.max) && vol.min.length === 3 && vol.max.length === 3 &&
            vol.min.every(Number.isFinite) && vol.max.every(Number.isFinite) &&
            (vol.min[0] >= vol.max[0] || vol.min[1] >= vol.max[1] || vol.min[2] >= vol.max[2])) {
          bad('IR_INVALID_GI_VOLUMES', vid, `giVolumes[${i}].min must be strictly less than max on all axes`, 'Ensure min[k] < max[k] for x, y, z');
        }
        return clone(vol);
      });
    }
  }
  return { ir, issues };
}

/** Read outside input, or throw an error that lists every problem found. */
export function parseIR(raw) {
  const { ir, issues } = readIR(raw);
  if (issues.length > 0) {
    throw Object.assign(new TypeError(issues.map((p) => `${p.code}: ${p.message}`).join('\n')), { code: issues[0].code, issues });
  }
  return ir;
}
