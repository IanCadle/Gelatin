// Builds small GLB files in code, so the tests need no model files.

const COMPONENT = { Float32Array: 5126, Uint16Array: 5123, Uint32Array: 5125, Uint8Array: 5121 };
const SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

export function pack(json, bin = new Uint8Array(0)) {
  const text = new TextEncoder().encode(JSON.stringify(json));
  const jsonLen = Math.ceil(text.length / 4) * 4, binLen = Math.ceil(bin.length / 4) * 4;
  const out = new Uint8Array(20 + jsonLen + (binLen ? 8 + binLen : 0)).fill(0x20, 20, 20 + jsonLen);
  const dv = new DataView(out.buffer);
  [0x46546c67, 2, out.length, jsonLen, 0x4e4f534a].forEach((v, i) => dv.setUint32(i * 4, v, true));
  out.set(text, 20);
  if (binLen) {
    dv.setUint32(20 + jsonLen, binLen, true);
    dv.setUint32(24 + jsonLen, 0x004e4942, true);
    out.set(bin, 28 + jsonLen);
  }
  return out;
}

export function glbBuilder() {
  const bytes = [], bufferViews = [], accessors = [];
  const view = (array, extra = {}) => {
    while (bytes.length % 4) bytes.push(0);
    bufferViews.push({ buffer: 0, byteOffset: bytes.length, byteLength: array.byteLength, ...extra });
    bytes.push(...new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
    return bufferViews.length - 1;
  };
  const accessor = (array, type = 'VEC3', extra = {}) => {
    accessors.push({ bufferView: view(array), componentType: COMPONENT[array.constructor.name], type, count: array.length / SIZE[type], ...extra });
    return accessors.length - 1;
  };
  return {
    accessors,
    view,
    accessor,
    floats: (values, type = 'VEC3') => accessor(Float32Array.from(values), type),
    finish: (json) => pack({
      asset: { version: '2.0' }, ...json, accessors, bufferViews, buffers: [{ byteLength: bytes.length }],
    }, Uint8Array.from(bytes)),
  };
}

export const TRIANGLE = [0, 0, 0, 1, 0, 0, 0, 1, 0];
export const UP = [0, 0, 1, 0, 0, 1, 0, 0, 1];

/** A linear clip channel: one value per second, starting at 0. */
export function channel(b, animation, node, path, values, type = path === 'rotation' ? 'VEC4' : path === 'weights' ? 'SCALAR' : 'VEC3', keys = 2) {
  const input = b.floats(Array.from({ length: keys }, (_, i) => i), 'SCALAR');
  const sampler = animation.samplers.push({ input, output: b.floats(values, type) }) - 1;
  animation.channels.push({ sampler, target: { node, path } });
}

/** What was printed with console.warn while `fn` ran. */
export function warningsOf(fn) {
  const said = [], original = console.warn;
  console.warn = (m) => said.push(String(m));
  try { fn(); } finally { console.warn = original; }
  return said;
}

/** A viewer that only writes down what it was told. */
export function fakeViewer() {
  const calls = { transforms: new Map(), skins: new Map(), morphs: new Map(), count: 0 };
  return {
    calls,
    updateTransform(id, m) { calls.transforms.set(id, Float32Array.from(m)); calls.count++; },
    updateSkinMatrices(i, m) { calls.skins.set(i, Float32Array.from(m)); calls.count++; },
    updateMorphWeights(id, w) { calls.morphs.set(id, [...w]); calls.count++; },
  };
}

export function near(actual, expected, eps = 1e-5, what = 'value') {
  if (actual.length !== expected.length) throw new Error(`${what}: ${actual.length} numbers, expected ${expected.length}`);
  for (let i = 0; i < expected.length; i++) {
    if (!(Math.abs(actual[i] - expected[i]) <= eps)) throw new Error(`${what}[${i}] is ${actual[i]}, expected ${expected[i]} (all: ${Array.from(actual)})`);
  }
}
