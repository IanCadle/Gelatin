// The declarations in types/ against the running package: a member that is promised is there, and a result has no field left out.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { canvas, install } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage, stage } from './helpers/page.mjs';
import { createParticleSystem, createSpatialAudio } from '../src/fx/index.mjs';
import { createScene, geom, mountViewer, OrbitCameraController } from '../src/index.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy } from '../src/meshlet/index.mjs';

const dir = new URL('../types/', import.meta.url);
const text = fs.readdirSync(dir).map((f) => fs.readFileSync(new URL(f, dir), 'utf8')).join('\n').replaceAll('\r\n', '\n').replace(/\/\*[\s\S]*?\*\/|^\s*\/\/.*$/gm, '');

/** Members of an interface or class, with those of the interfaces it extends: name to whether it may be missing. */
function members(name, out = new Map()) {
  const heads = [...text.matchAll(new RegExp(`(?:interface|class) ${name}\\b(?:<[^{]*?>)?(?: extends ([^{]+))? \\{([\\s\\S]*?)(?:\\n\\}|\\}\\n)`, 'g'))];
  assert.ok(heads.length, `types/ has no ${name}`);
  for (const [, parents, body] of heads) {
    for (const p of parents?.match(/^\w+(?=$|,)|(?<=, )\w+(?=$|,)/g) ?? []) members(p.trim(), out);
    let depth = 0;
    for (const line of body.split('\n')) {
      const m = depth === 0 && line.match(/^\s*(?:readonly )?(\w+)(\??)(?:<.*?>)?[:(]/);
      if (m && m[1] !== 'constructor') out.set(m[1], Boolean(m[2]));
      depth += (line.match(/[{([]/g)?.length ?? 0) - (line.match(/[})\]]/g)?.length ?? 0);
    }
  }
  return out;
}
const missing = (name, value) => [...members(name)].filter(([k, optional]) => !optional && !(k in value)).map(([k]) => `${name}.${k} is not there`);
const extra = (name, value) => Object.keys(value).filter((k) => k[0] !== '_' && !members(name).has(k)).map((k) => `${name}.${k} is not in types/`);
const both = (name, value) => [...missing(name, value), ...extra(name, value)];

test('types: nothing is added to the global names of the page', () => assert.doesNotMatch(text, /declare global/));

const STATS = { webgpu: 'GpuTelemetry', webgl2: 'FallbackTelemetry', software: 'FallbackTelemetry' }, RENDERER = { webgpu: 'WebGpuCinemaRenderer', webgl2: 'WebGl2FallbackRenderer' };
for (const backend of ['webgpu', 'webgl2', 'software']) test(`types: the viewer and its answers have what is promised, on ${backend}`, async (t) => {
  openPage(); install(); t.mock.method(console, 'warn', () => {});
  const scene = createScene(); scene.add('box', geom.bevelBox(1, 1, 1), { id: 'm' }); scene.addLight({ pos: [0, 2, 0] });
  const viewer = await mountViewer(backend === 'webgl2' ? webgl2Canvas() : backend === 'webgpu' ? canvas() : stage(), scene, { preferredBackend: backend, strictBackend: true, continuous: false });
  t.after(() => viewer.dispose());
  const found = [
    ...both('ViewerHandle', viewer), ...both('AdvanceResult', await viewer.advance(0)), ...both('ViewerTelemetry', viewer.getTelemetry()), ...(RENDERER[backend] ? both(STATS[backend], viewer.renderer.getTelemetry()) : []),
    ...both('CameraState', viewer.getCamera()), ...both('InspectResult', await viewer.inspect()), ...both('ProjectResult', viewer.project('box')), ...both('PickHit', await viewer.pickAt(160, 90)),
    ...(RENDERER[backend] ? missing(RENDERER[backend], viewer.renderer) : []), ...missing('OrbitCameraController', new OrbitCameraController(null)),
    ...both('ParticleSystemHandle', createParticleSystem(viewer)), ...both('SpatialAudioHandle', createSpatialAudio(viewer)),
    ...both('MeshletRuntimeController', attachMeshletRuntime(viewer, { assets: [buildMeshletHierarchy(geom.sphere(1, 16, 12))], instances: [{ pos: [0, 0, 0] }] })),
  ];
  assert.deepEqual(found, []);
});
