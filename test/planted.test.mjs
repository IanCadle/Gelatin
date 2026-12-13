// One test for each planted bug that the rest of the suite let through.
import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log, devices, memory } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { drawnObjects, frameOf } from './helpers/drawn.mjs';
import { mountViewer, geom, packCompactScatter, parseColorLinear } from '../src/index.mjs';
import { stablePickId } from '../src/core/index.mjs';
import { packLights } from '../src/gpu/light-pack.mjs';
import { compileField, compileSdfCpu } from '../src/field/index.mjs';
import { createIR, applyPatch } from '../src/ir/index.mjs';
import { lintScene } from '../src/agent/index.mjs';
import { createAnimationClip, createAnimationMixer } from '../src/anim/index.mjs';
import { createCharacterController, createSpatialWorld } from '../src/sim/index.mjs';
import { createParticleSystem } from '../src/fx/index.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy } from '../src/meshlet/index.mjs';
import { solveConstraints } from '../src/constraints/index.mjs';
import { OrbitCameraController } from '../src/viewer/camera.mjs';
import { RangeAllocator } from '../src/gpu/scene-records.mjs';
import { exportGLB, loadGLB } from '../src/gltf/index.mjs';
import { parseKTX2 } from '../src/gltf/ktx2.mjs';
import { decodeMeshoptVertexBuffer } from '../src/gltf/meshopt.mjs';
import { encodeKTX2RGBA8 } from './helpers/compress.mjs';

install();
globalThis.requestAnimationFrame = (f) => setTimeout(() => f(performance.now()), 4);
globalThis.cancelAnimationFrame = clearTimeout;
console.warn = () => {};

const box = geom.bevelBox(1, 1, 1, 0.04, 1);
const picture = (n) => ({ rgba: new Uint8Array(16 * 16 * 4).fill(n), width: 16, height: 16 });
const at = (id, pos, more = {}) => ({ id, mesh: box, material: 'm', transform: { pos, rot: [0, 0, 0], scale: [1, 1, 1] }, ...more });
const CAMERA = { eye: [0, 0, 20], target: [0, 0, 0] };
async function mounted(scene, use, { backend = 'webgpu', size = [320, 180] } = {}) {
  const c = backend === 'webgpu' ? canvas(...size) : webgl2Canvas(...size);
  const v = await mountViewer(c, { materials: [{ id: 'm', color: '#888' }], ...scene }, { preferredBackend: backend, strictBackend: true, continuous: false, autoFrame: false, camera: CAMERA });
  const settle = async () => { for (let i = 0; i < 3; i++) { await v.advance(0); await new Promise((r) => setTimeout(r, 2)); } };
  await settle();
  try { return await use(v, c, settle); } finally { v.dispose(); }
}

test('a hue below 0 goes round the wheel', () => {
  for (const [h, same] of [[-120, 240], [-30, 330], [-400, 320]]) assert.deepEqual(parseColorLinear(`hsl(${h} 80% 50%)`), parseColorLinear(`hsl(${same} 80% 50%)`));
});

test('see-through things are drawn from far to near, on both graphics backends', async () => {
  const glass = { materials: [{ id: 'm', color: '#888', opacity: 0.5, transparent: true }], objects: [at('near', [0, 0, 9]), at('far', [0, 0, -9]), at('middle', [0, 0, 1])] };
  const order = [stablePickId('far'), stablePickId('middle'), stablePickId('near')];
  await mounted(glass, async (v) => {
    log.calls.length = 0; await v.advance(0);
    const seen = log.calls.filter((c) => c.pipeline?.d.fragment?.targets?.some((t) => t?.blend) && c.kind.startsWith('drawIndexed')).flatMap((c) => Object.keys(drawnObjects([c])).map(Number)).filter((id) => order.includes(id));
    assert.deepEqual(seen.slice(0, 3), order);
  });
  await mounted(glass, async (v, c) => {
    c.gl.calls.length = 0; await v.advance(0);
    const seen = c.gl.calls.filter((x) => x.kind !== 'drawArrays' && x.state.blend !== 'none').map((x) => x.uniforms.get('pid')).filter((id) => order.includes(id));
    assert.deepEqual(seen, order);
  }, { backend: 'webgl2' });
});

test('a view on half of the canvas has the shape of that half', async () => {
  const half = await mounted({ objects: [at('a', [0, 0, 0])] }, async (v) => { v.setViews([{ rect: [0, 0, 0.5, 1] }]); log.calls.length = 0; await v.advance(0); return frameOf(log.calls); });
  const whole = await mounted({ objects: [at('a', [0, 0, 0])] }, async (v) => { log.calls.length = 0; await v.advance(0); return frameOf(log.calls); }, { size: [160, 180] });
  assert.deepEqual(half.slice(0, 64), whole.slice(0, 64), 'the same camera as on a canvas of that size');
});

test('a point light starts at its own six shadow pictures', () => {
  const out = new Float32Array(48), matrices = new Float32Array(16 * 32);
  const slices = packLights([{ type: 'spot', pos: [0, 5, 0], castShadow: true }, { type: 'point', pos: [1, 5, 0], castShadow: true }, { type: 'point', pos: [2, 5, 0] }], true, out, matrices);
  assert.deepEqual([slices, out[14], out[30], out[46]], [7, 1, -2, 0], 'spot: slice 0; point: slices 1 to 6; the last has none');
});

test('memory comes back after adding and removing morphing objects, and after replacing textures and meshes', async () => {
  const n = box.positions.length / 3, face = { ...box, morphTargets: [{ positions: new Float32Array(n * 3).fill(0.1) }] };
  await mounted({ objects: [at('a', [0, 0, 0], { material: 'photo' })], materials: [{ id: 'm' }, { id: 'photo', color: '#fff', baseColorTexture: picture(1) }] }, async (v, _, settle) => {
    const round = async (i) => {
      for (let k = 0; k < 8; k++) v.add(at(`f${i}_${k}`, [k, 0, 0], { mesh: face, material: { id: `t${i}_${k}`, color: '#fff', baseColorTexture: picture(20 + i * 8 + k) } }));
      for (let k = 0; k < 40; k++) v.setMesh('a', geom.sphere(0.5 + k / 50 + i, 24, 16));
      v.setTexture('photo', 'baseColorTexture', picture(100 + i));
      await settle();
      for (let k = 0; k < 8; k++) v.remove(`f${i}_${k}`);
      await settle();
    };
    for (let i = 0; i < 3; i++) await round(i);
    const start = memory(devices.at(-1));
    for (let i = 3; i < 13; i++) await round(i);
    assert.deepEqual(memory(devices.at(-1)), start);
  });
});

test('sun shadows reach enlarged copies in a scatter layer', async () => {
  const shared = (mesh, scale) => mounted({ objects: [], scatterLayers: [{ id: 'rocks', mesh, materialIndex: 0, count: 1, records: packCompactScatter([{ pos: [0, 0, 0], scale }]) }] }, async (v) => { log.calls.length = 0; await v.advance(0); const c = log.calls.find((x) => x.groups[0]); return frameOf([{ ...c, kind: 'drawIndexed' }]); });
  assert.deepEqual(await shared(geom.sphere(1, 12, 8), 8), await shared(geom.sphere(8, 12, 8), 1));
});

test('framing fits a ball into a narrow canvas', async () => {
  for (const size of [[90, 360], [360, 90]]) {
    await mounted({ objects: [at('ball', [0, 0, 0], { mesh: geom.sphere(1, 24, 16) })] }, async (v) => {
      v.frame(); await v.advance(0);
      for (const p of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) { const s = v.project(p); assert.ok(s.x >= 0 && s.x <= size[0] && s.y >= 0 && s.y <= size[1], `${size}: ${p} is at ${s.x}, ${s.y}`); }
    }, { size });
  }
});

test('smooth subtract cuts b out of a, rounded by k / 4 at the seam', () => {
  const sdf = compileSdfCpu(({ pos, smoothSubtract }) => smoothSubtract(pos.x, pos.y, 0.4));
  for (const [x, y, d] of [[0, 0, 0.1], [3, 0, 3], [0, -3, 3]]) assert.ok(Math.abs(sdf.eval(x, y, 0) - d) < 1e-6, `${sdf.eval(x, y, 0)} at ${x}, ${y}, expected ${d}`);
});

test('step(edge, x) keeps its order in every language', () => {
  const made = compileField(({ pos, step, vec3 }) => ({ color: vec3(step(0.25, pos.x), 0, 0) }));
  for (const code of [made.wgsl, made.glsl].map(String)) assert.match(code, /step\(0\.25, [^)]*pos\.x/);
});

test('outer edges are worn and inner corners are dark, not the other way round', () => {
  // An L seen from the side: six corners, of which one (at 1, 1) points inwards.
  const m = geom.extrude2D([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], 1, { bevelSize: 0, computeDerivatives: true });
  const near = (x, y) => { let sum = [0, 0], n = 0; for (let i = 0; i < m.positions.length / 3; i++) if (Math.hypot(m.positions[i * 3] - x, m.positions[i * 3 + 1] - y) < 1e-4) { sum[0] += m.attributes[i * 4]; sum[1] += m.attributes[i * 4 + 1]; n++; } assert.ok(n, `a vertex at ${x}, ${y}`); return sum.map((v) => v / n); };
  const inner = near(1, 1), outer = near(2, 1);
  assert.ok(outer[0] > inner[0], `worn: ${outer[0]} outside, ${inner[0]} inside`);
  assert.ok(outer[1] > inner[1], `light: ${outer[1]} outside, ${inner[1]} inside`);
});

test('setting a pin again keeps what is not named, and an object added again is no longer marked as deleted', () => {
  const node = { id: 'a', generator: 'box', params: { size: [1, 1, 1] }, pos: [0, 0.5, 0] };
  let ir = createIR({ base: { a: node } });
  const patch = (...ops) => { const r = applyPatch(ir, { ops }); assert.equal(r.ok, true, JSON.stringify(r.conflicts)); ir = r.ir; };
  patch({ op: 'set_pin', pinId: 'p', target: 'a', worldPos: [0, 0.5, 0], clearanceRadius: 0.2 });
  patch({ op: 'set_pin', pinId: 'p', worldPos: [1, 0.5, 0] });
  assert.deepEqual([ir.pins.p.target, ir.pins.p.clearanceRadius, ir.pins.p.worldPos], ['a', 0.2, [1, 0.5, 0]]);
  patch({ op: 'add_base', node: { ...node, id: 'b', pos: [5, 0.5, 0] } });
  patch({ op: 'remove_pin', pinId: 'p' }, { op: 'delete_base', target: 'a' });
  assert.deepEqual(Object.keys(ir.tombstones), ['a']);
  patch({ op: 'add_base', node });
  assert.deepEqual(Object.keys(ir.tombstones), []);
});

test('the object a pin is fixed to may stand inside its clearance', () => {
  const objects = [{ id: 'post', mesh: box, transform: { pos: [0, 0.5, 0] } }, { id: 'lamp', mesh: box, transform: { pos: [0, 1.5, 0] } }];
  const found = (pin) => lintScene({ objects, pins: [{ id: 'p', target: 'lamp', clearanceRadius: 0.3, ...pin }] }).diagnostics.filter((d) => d.code === 'PIN_CLEARANCE_VIOLATION').map((d) => d.semanticId);
  assert.deepEqual(found({ space: 'world', worldPos: [0, 1.5, 0] }), ['post'], 'a pin in the world is not fixed to the post');
  assert.deepEqual(found({ space: 'socket', socket: 'post.top' }), []);
});

test('a driven gear turns the same whether a tangent or its own position put it there', () => {
  const gear = (id, teeth, pos) => ({ id, gear: { teeth, module: 0.1 }, size: [teeth * 0.1, 0.1, teeth * 0.1], pos });
  const solve = (nodes, rules) => solveConstraints(nodes, rules, [], {}).resolvedNodes.b;
  const drive = { kind: 'gearRatio', subject: 'b', target: 'a' }, pitch = (2 * Math.PI) / 12;
  const a = gear('a', 24, [0, 0, 0]), placed = solve([a, gear('b', 12)], [{ kind: 'tangent', subject: 'b', target: 'a', theta: 0.6 }, drive]);
  const alone = solve([a, gear('b', 12, placed.pos)], [drive]);
  const off = (alone.rot[1] - placed.rot[1]) / pitch;
  assert.ok(Math.abs(off - Math.round(off)) < 1e-6, `${off} teeth apart`);
  // A tooth of one gear meets a gap of the other on the line between the centres.
  const angle = Math.atan2(-placed.pos[2], placed.pos[0]), teethAt = (n, yaw, dir) => ((dir - yaw) / (2 * Math.PI)) * n;
  const sum = teethAt(24, 0, angle) + teethAt(12, placed.rot[1], angle + Math.PI);
  assert.ok(Math.abs(sum - Math.floor(sum) - 0.5) < 1e-6, `tooth and gap: ${sum}`);
});

test('free ranges on both sides of a released one join into one', () => {
  const r = new RangeAllocator(30);
  assert.deepEqual([r.alloc(10), r.alloc(10), r.alloc(10)], [0, 10, 20]);
  r.release(0, 10); r.release(20, 10); r.release(10, 10);
  assert.deepEqual([r.used, r.alloc(30), r.alloc(1)], [0, 0, -1]);
});

test('a mirrored object keeps its outside on WebGL 2', async () => {
  const objects = [at('plain', [0, 0, 0]), at('mirrored', [2, 0, 0])]; objects[1].transform.scale = [-1, 1, 1];
  await mounted({ objects }, async (v, c) => {
    c.gl.calls.length = 0; await v.advance(0);
    const front = (id) => c.gl.calls.filter((x) => x.uniforms.get('pid') === stablePickId(id)).map((x) => x.state.front);
    assert.ok(front('plain').length && front('mirrored').length);
    assert.ok(front('plain').every((f) => f === 'CCW') && front('mirrored').every((f) => f === 'CW'), `${front('plain')} and ${front('mirrored')}`);
  }, { backend: 'webgl2' });
});

test('dragging down or right moves the picture that way', () => {
  const cam = new OrbitCameraController({ eye: [0, 0, 10], target: [0, 0, 0] });
  cam.pan(0.1, 0.1);
  assert.ok(cam.desiredTarget[0] < 0 && cam.desiredTarget[1] > 0, String(cam.desiredTarget));
});

test('a crossfade starts from the weight the old clip had', () => {
  const clip = (name, x) => createAnimationClip(name, [{ target: 'door', path: 'translation', times: [0], values: [x, 0, 0] }]);
  const door = { id: 'door', pos: [0, 0, 0] }, mixer = createAnimationMixer([door]);
  mixer.addClip(clip('open', 4)); mixer.addClip(clip('shut', 0));
  mixer.play('open'); mixer.update(0.1);
  mixer.crossFadeTo('shut', 1); mixer.update(0.25);
  assert.ok(Math.abs(door.pos[0] - 3) < 1e-5, `a quarter of the way from 4 to 0, got ${door.pos[0]}`);
});

test('a texture keeps its wrap mode through an export', () => {
  const png = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='), (c) => c.charCodeAt(0));
  const texture = { bytes: png, mimeType: 'image/png', sampler: { wrapS: 33071, wrapT: 33648 } };
  const glb = exportGLB({ objects: [{ id: 'a', mesh: box, material: 'm' }], materials: [{ id: 'm', color: '#fff', baseColorTexture: texture }] });
  const json = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + new DataView(glb.buffer, glb.byteOffset).getUint32(12, true))));
  assert.deepEqual(json.samplers?.[json.textures[0].sampler], { wrapS: 33071, wrapT: 33648 });
  assert.ok(loadGLB(glb).materials[0].baseColorTexture);
});

test('the two mixed colours of a BC1 block lie a third and two thirds of the way', async () => {
  // Colours 0xffff (white) and 0x001f (blue), and one row of each index.
  const file = encodeKTX2RGBA8(4, 4, new Uint8Array(64)), dv = new DataView(file.buffer);
  dv.setUint32(12, 131, true); dv.setUint32(16, 1, true);
  const data = Number(dv.getBigUint64(80, true)); dv.setBigUint64(88, 8n, true); dv.setBigUint64(96, 8n, true);
  dv.setUint16(data, 0xffe0, true); dv.setUint16(data + 2, 0x001f, true); dv.setUint32(data + 4, 0xffaa5500, true);
  const { rgba } = await parseKTX2(file), row = (y) => [...rgba.subarray(y * 16, y * 16 + 4)];
  assert.deepEqual([row(0), row(1), row(2), row(3)], [[255, 255, 0, 255], [0, 0, 255, 255], [170, 170, 85, 255], [85, 85, 170, 255]]);
});

test('a meshopt channel marked as unchanged stays unchanged in the second block', () => {
  const block = 256, count = 2 * block, body = [0xff, ...new Uint8Array(4 * block).fill(2), 0xaa], tail = new Uint8Array(24);
  const out = decodeMeshoptVertexBuffer(Uint8Array.from([0xa1, ...body, ...tail]), count, 4);
  assert.deepEqual([out[0], out[4 * (block - 1)], out[4 * block], out[4 * count - 1]], [1, 0, 0, 0], 'one step per vertex, then none');
});

test('particles leave nothing behind in the viewer', async () => {
  await mounted({ objects: [at('a', [0, 0, 0])] }, async (v) => {
    const r = v.renderer, passes = new Set(), { addComputePass, addRenderPass, removeCustomPass } = r;
    r.addComputePass = (d) => { passes.add(d.id); return addComputePass.call(r, d); };
    r.addRenderPass = (d) => { passes.add(d.id); return addRenderPass.call(r, d); };
    r.removeCustomPass = (id) => { passes.delete(id); return removeCustomPass.call(r, id); };
    const ps = createParticleSystem(v, { count: 64 });
    await v.advance(0);
    assert.ok(passes.size >= 2, 'one pass moves them, one draws them');
    ps.dispose();
    assert.deepEqual([...passes], []);
  });
});

test('the second asset of a detailed mesh finds its own vertices', async () => {
  const ball = buildMeshletHierarchy(geom.sphere(1, 24, 16)), ring = buildMeshletHierarchy(geom.torus(1, 0.3, 24, 12));
  await mounted({ objects: [] }, async (v) => {
    const device = devices.at(-1), before = new Set(device.live);
    const rt = attachMeshletRuntime(v, [ball, ring], { instances: [{ asset: 0, pos: [0, 0, 0] }, { asset: 1, pos: [3, 0, 0] }] });
    assert.equal(rt.attached, true);
    const bytes = (ball.stats.totalMeshlets + ring.stats.totalMeshlets) * 80;
    const buffer = [...device.live].find((b) => !before.has(b) && b.kind === 'buffer' && b.size === bytes);
    const words = new Uint32Array(buffer.mem.slice().buffer), first = ball.stats.totalMeshlets * 20;
    assert.equal(words[first + 16] - ring.meshletDescriptorsU32[16], ball.triangleIndices.length);
    assert.equal(words[first + 18] - ring.meshletDescriptorsU32[18], ball.vertexData.length / 12);
    rt.dispose();
  });
});

test('holding the jump key jumps once', () => {
  const world = createSpatialWorld();
  world.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [5, 0.5, 5], pos: [0, -0.5, 0] });
  const player = createCharacterController(world, { pos: [0, 0.01, 0] });
  for (let i = 0; i < 5; i++) player.move([0, 0, 0], 1 / 60);
  assert.equal(player.grounded, true);
  player.move([0, 0, 0], 1 / 60, { jump: true });
  let speed = player.velocity[1];
  for (let i = 0; i < 12; i++) { player.move([0, 0, 0], 1 / 60, { jump: true }); assert.ok(player.velocity[1] < speed, 'it only slows down on the way up'); speed = player.velocity[1]; }
});

test('a WebGL 2 viewer on a canvas of the page gives everything back, joints of skins included', async () => {
  const n = box.positions.length / 3, skinned = { ...box, joints: new Uint16Array(n * 4), weights: Float32Array.from({ length: n * 4 }, (_, i) => Number(i % 4 === 0)) };
  const left = await mounted({ objects: [at('a', [0, 0, 0], { mesh: skinned, skinIndex: 0 })], skins: [{ id: 's', jointMatrices: Float32Array.from({ length: 16 }, (_, i) => Number(i % 5 === 0)) }] }, (v, c) => c.gl.live, { backend: 'webgl2' });
  assert.deepEqual([...left].map((r) => r.kind), []);
});
