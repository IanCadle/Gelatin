// Small glTF files, written here byte by byte so that neither engine's exporter has a hand in them. Each returns the
// address of a .glb in memory. They copy what trips importers in real files: a turned mesh node with five textures, an
// armature in centimetres with its own rotation, and a skeleton whose pose in the file is not the pose it was bound in.
import { box, sphere, image } from './lib.mjs';

const FLOAT = 5126, USHORT = 5123, UBYTE = 5121, SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
function writer() {
  const json = { asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0] }], bufferViews: [], accessors: [], buffers: [] }, parts = []; let bytes = 0;
  const view = (data) => { const u8 = new Uint8Array(data.buffer, data.byteOffset, data.byteLength), pad = new Uint8Array((4 - u8.length % 4) % 4); json.bufferViews.push({ buffer: 0, byteOffset: bytes, byteLength: u8.length }); parts.push(u8, pad); bytes += u8.length + pad.length; return json.bufferViews.length - 1; };
  return {
    json, view,
    accessor(data, type, componentType = FLOAT) {
      const n = SIZE[type], a = { bufferView: view(data), componentType, type, count: data.length / n }, axis = (f) => Array.from({ length: n }, (_, k) => data.filter((_, i) => i % n === k).reduce((x, y) => f(x, y)));
      if (type === 'VEC3' || type === 'SCALAR' && componentType === FLOAT) { a.min = axis(Math.min); a.max = axis(Math.max); }
      json.accessors.push(a); return json.accessors.length - 1;
    },
    url() {
      json.buffers.push({ byteLength: bytes });
      const text = new TextEncoder().encode(JSON.stringify(json)), pad = (4 - text.length % 4) % 4, head = new Uint32Array([0x46546c67, 2, 28 + text.length + pad + bytes, text.length + pad, 0x4e4f534a]);
      return URL.createObjectURL(new Blob([head, text, ' '.repeat(pad), new Uint32Array([bytes, 0x004e4942]), ...parts], { type: 'model/gltf-binary' }));
    },
  };
}
const png = async ({ rgba, width, height }) => { const c = new OffscreenCanvas(width, height); c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0); return new Uint8Array(await (await c.convertToBlob({ type: 'image/png' })).arrayBuffer()); };

export async function helmet() {
  const w = writer(), m = sphere(.95, 64, 48), J = w.json, turn = (a) => { const o = []; for (let i = 0; i < a.length; i += 3) o.push(a[i], a[i + 2], -a[i + 1]); return new Float32Array(o); };
  // the mesh lies on its back, and the node stands it up again
  J.meshes = [{ primitives: [{ attributes: { POSITION: w.accessor(turn(m.P), 'VEC3'), NORMAL: w.accessor(turn(m.N), 'VEC3'), TEXCOORD_0: w.accessor(new Float32Array(m.U), 'VEC2') }, indices: w.accessor(new Uint16Array(m.I), 'SCALAR', USHORT), material: 0 }] }];
  J.nodes = [{ mesh: 0, rotation: [-Math.SQRT1_2, 0, 0, Math.SQRT1_2] }];
  const plates = (a, b) => image(64, 64, (x, y) => ((x >> 3 ^ y >> 3) & 1 ? a : b));
  J.images = []; J.textures = [];
  const tex = async (i) => { J.images.push({ mimeType: 'image/png', bufferView: w.view(await png(i)) }); J.textures.push({ source: J.images.length - 1 }); return { index: J.textures.length - 1 }; };
  J.materials = [{
    pbrMetallicRoughness: { baseColorTexture: await tex(plates([230, 210, 190, 255], [200, 60, 40, 255])), metallicRoughnessTexture: await tex(plates([255, 90, 40, 255], [255, 200, 0, 255])) },
    normalTexture: await tex(plates([128, 128, 255, 255], [160, 128, 250, 255])), occlusionTexture: await tex(plates([255, 255, 255, 255], [200, 200, 200, 255])),
    emissiveTexture: await tex(plates([0, 0, 0, 255], [40, 20, 0, 255])), emissiveFactor: [1, 1, 1],
  }];
  return w.url();
}

// A figure of boxes, 1.8 m tall, standing with its arms out.
const PARTS = [['hips', .5, .7, .3, 0, 1.15], ['head', .3, .3, .3, 0, 1.65], ['armL', .75, .15, .15, .625, 1.4], ['armR', .75, .15, .15, -.625, 1.4], ['legL', .2, .8, .25, .13, .4], ['legR', .2, .8, .25, -.13, .4]];
const JOINTS = { hips: [0, .8, 0], head: [0, 1.5, 0], armL: [.25, 1.4, 0], armR: [-.25, 1.4, 0], legL: [.13, .8, 0], legR: [-.13, .8, 0] };
const DOWN = 80 * Math.PI / 180, about = ([x, y, z], a) => [x * Math.sin(a / 2), y * Math.sin(a / 2), z * Math.sin(a / 2), Math.cos(a / 2)];
/** `unit`: how many metres one unit of the armature is. The armature is turned a quarter about X, so up is -Z inside it. */
function figure({ size = 1, unit = 1, armsDown = false, clip }) {
  const w = writer(), J = w.json, names = Object.keys(JOINTS), P = [], N = [], I = [], joint = [], weight = [];
  PARTS.forEach(([name, a, b, c, x, y]) => { const m = box(a, b, c), o = P.length / 3; m.P.forEach((v, i) => P.push((v + [x, y, 0][i % 3]) * size)); N.push(...m.N); I.push(...m.I.map((i) => i + o)); for (let i = 0; i < m.P.length / 3; i++) { joint.push(names.indexOf(name), 0, 0, 0); weight.push(1, 0, 0, 0); } });
  const inside = ([x, y, z]) => [x * size / unit, z * size / unit, -y * size / unit]; // world to armature: turn back, then scale
  const inverse = names.flatMap((n) => { const s = 1 / unit, [x, y, z] = inside(JOINTS[n]); return [s, 0, 0, 0, 0, 0, -s, 0, 0, s, 0, 0, -x, -y, -z, 1]; });
  const armTurn = (n, a) => about([0, 1, 0], n === 'armL' ? -a : a); // the world's Z is the armature's Y
  J.nodes = [
    { name: 'armature', scale: [unit, unit, unit], rotation: about([1, 0, 0], Math.PI / 2), children: [1] },
    ...names.map((n) => { const p = inside(JOINTS[n]), h = inside(JOINTS.hips); return { name: n, translation: n === 'hips' ? p : p.map((v, i) => v - h[i]), ...(n === 'hips' && { children: names.slice(1).map((_, i) => i + 2) }), ...(armsDown && n.startsWith('arm') && { rotation: armTurn(n, DOWN) }) }; }),
    { name: 'body', mesh: 0, skin: 0 },
  ];
  J.scenes[0].nodes = [0, J.nodes.length - 1];
  J.skins = [{ joints: names.map((_, i) => i + 1), skeleton: 1, inverseBindMatrices: w.accessor(new Float32Array(inverse), 'MAT4') }];
  J.materials = [{ pbrMetallicRoughness: { baseColorFactor: [.9, .8, .7, 1], metallicFactor: 0, roughnessFactor: .8 } }];
  J.meshes = [{ primitives: [{ attributes: { POSITION: w.accessor(new Float32Array(P), 'VEC3'), NORMAL: w.accessor(new Float32Array(N), 'VEC3'), JOINTS_0: w.accessor(new Uint8Array(joint), 'VEC4', UBYTE), WEIGHTS_0: w.accessor(new Float32Array(weight), 'VEC4') }, indices: w.accessor(new Uint16Array(I), 'SCALAR', USHORT), material: 0 }] }];
  if (clip) {
    const input = w.accessor(new Float32Array([0, .5, 1]), 'SCALAR'), swing = (n) => [0, .15, 0].flatMap((d) => armTurn(n, DOWN - d));
    J.animations = [{ name: clip, channels: ['armL', 'armR'].map((n, i) => ({ sampler: i, target: { node: names.indexOf(n) + 1, path: 'rotation' } })), samplers: ['armL', 'armR'].map((n) => ({ input, interpolation: 'LINEAR', output: w.accessor(new Float32Array(swing(n)), 'VEC4') })) }];
  }
  return w.url();
}
/** Bound with its arms out. The clip "Run" takes them down. */
export const runner = async () => figure({ unit: .01, clip: 'Run' });
/** Bound with its arms out, but its arms hang down in the file. It has no clip. */
export const robot = async () => figure({ size: 2.4, armsDown: true });
