// glTF import and export: limits on untrusted files, node trees, materials, UV sets, round trips.
import test from 'node:test';
import assert from 'node:assert/strict';
import { entryTransform, MATERIAL_KEYS, createScene, mat4, normalizeMaterial, packCompactScatter } from '../src/core/index.mjs';
import { geom } from '../src/geom/index.mjs';
import { exportGLB, loadGLB, parseGLB, parseGLTF } from '../src/gltf/index.mjs';
import { parseKTX2Sync } from '../src/gltf/ktx2.mjs';
import { decodeMeshoptIndexBuffer, decodeMeshoptIndexSequence, decodeMeshoptVertexBuffer } from '../src/gltf/meshopt.mjs';
import { encodeKTX2RGBA8 } from './helpers/compress.mjs';
import { TRIANGLE, UP, channel, glbBuilder, near, pack, warningsOf } from './helpers/glb.mjs';

const at = (m) => [m[12], m[13], m[14]];
const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10, 0, 0, 0, 0]);

function triangle(b, extra = {}) {
  return { attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats(UP), ...extra } };
}

// One textured triangle per material.
function withMaterials(materials, { json = {}, sampler } = {}) {
  const b = glbBuilder();
  const uv = b.floats([0, 0, 1, 0, 0, 1], 'VEC2'), uv1 = b.floats([0.5, 0.5, 0.75, 0.5, 0.5, 0.75], 'VEC2');
  const image = b.view(PNG);
  return b.finish({
    nodes: materials.map((m, i) => ({ name: `n${i}`, mesh: i })),
    meshes: materials.map((m, i) => ({ primitives: [{ ...triangle(b, { TEXCOORD_0: uv, TEXCOORD_1: uv1 }), material: i }] })),
    images: [{ bufferView: image, mimeType: 'image/png' }],
    samplers: sampler ? [sampler] : undefined,
    textures: [{ source: 0, ...(sampler ? { sampler: 0 } : {}) }, { source: 0 }],
    materials,
    ...json,
  });
}
const quiet = (glb, opts) => { let asset; warningsOf(() => { asset = parseGLB(glb, opts); }); return asset; };

// --- Untrusted files ---

test('a claimed count is checked before any memory is reserved', () => {
  const claim = (accessor) => pack({
    asset: { version: '2.0' }, accessors: [accessor], meshes: [{ name: 'rock', primitives: [{ attributes: { POSITION: 0 } }] }], nodes: [{ mesh: 0 }],
  });
  const before = process.memoryUsage().arrayBuffers;
  assert.throws(() => parseGLB(claim({ componentType: 5126, type: 'VEC3', count: 100_000_000 })), /accessor\[0\] with 100000000 VEC3.*maxDecodedBytes/);
  assert.throws(() => parseGLB(claim({ componentType: 5126, type: 'VEC3', count: -3 })), /accessor\[0\].*count/);
  assert.throws(() => parseGLB(claim({ componentType: 5126, type: 'VEC3', count: 1.5 })), /accessor\[0\].*count/);
  assert.ok(process.memoryUsage().arrayBuffers - before < 16e6);

  const b = glbBuilder();
  const prim = triangle(b);
  b.accessors[0].count = 4;
  assert.throws(() => parseGLB(b.finish({ meshes: [{ primitives: [prim] }] })), /accessor\[0\] out of bounds/);
});

test('many small claims together also reach the limit, and the limit can be raised', () => {
  const b = glbBuilder();
  const prim = triangle(b);
  const glb = b.finish({ nodes: Array.from({ length: 50 }, () => ({ mesh: 0 })), meshes: [{ primitives: [prim] }] });
  assert.throws(() => parseGLB(glb, { maxDecodedBytes: 20_000 }), /limit of 20000 decoded bytes/);
  assert.equal(parseGLB(glb).objects.length, 50);
});

test('positions that are not numbers are refused with the mesh named', () => {
  const b = glbBuilder();
  const bad = b.floats([0, 0, 0, NaN, 0, 0, 0, 1, 0]);
  const glb = b.finish({ nodes: [{ mesh: 0 }], meshes: [{ name: 'rock', primitives: [{ attributes: { POSITION: bad } }] }] });
  assert.throws(() => parseGLB(glb), /"rock".*primitive\[0\] POSITION.*non-finite.*index 3/);
});

test('attributes of another length, and data of another type, are refused', () => {
  const b = glbBuilder();
  const short = { attributes: { POSITION: b.floats(TRIANGLE), NORMAL: b.floats([0, 0, 1]) } };
  assert.throws(() => parseGLB(b.finish({ meshes: [{ name: 'm', primitives: [short] }] })), /"m".*3 positions.*NORMAL.*1 vertices/);
  const c = glbBuilder();
  const flat = { attributes: { POSITION: c.floats([0, 0, 1, 0, 0, 1], 'VEC2') } };
  assert.throws(() => parseGLB(c.finish({ meshes: [{ name: 'm', primitives: [flat] }] })), /POSITION needs VEC3.*VEC2/);
});

test('meshopt and KTX2 data are checked against their real size', () => {
  assert.throws(() => decodeMeshoptVertexBuffer(new Uint8Array(64).fill(0xa0), 2 ** 30, 16), /meshopt/i);
  assert.throws(() => decodeMeshoptIndexBuffer(new Uint8Array(64).fill(0xe1), 3 * 2 ** 28, 4), /meshopt/i);
  assert.throws(() => decodeMeshoptIndexSequence(new Uint8Array(64).fill(0xd1), 2 ** 30, 4), /meshopt/i);

  const ktx = encodeKTX2RGBA8(2, 2, new Uint8Array(16).fill(200));
  assert.equal(parseKTX2Sync(ktx).width, 2);
  const claim = (width, height) => {
    const copy = ktx.slice(), dv = new DataView(copy.buffer);
    dv.setUint32(20, width, true);
    dv.setUint32(24, height, true);
    return copy;
  };
  assert.throws(() => parseKTX2Sync(claim(16000, 16000)), /KTX2/);
  assert.throws(() => parseKTX2Sync(claim(1e9, 1e9)), /KTX2/);
  assert.throws(() => parseKTX2Sync(claim(0, 2)), /KTX2/);
});

// --- Node trees ---

test('loops, second parents and missing children are cut with a warning', () => {
  const b = glbBuilder();
  const meshes = [{ primitives: [triangle(b)] }];
  const glb = b.finish({
    meshes,
    scenes: [{ nodes: [0, 1, 2] }],
    nodes: [
      { name: 'self', mesh: 0, children: [0] },
      { name: 'a', mesh: 0, translation: [1, 0, 0], children: [3, 99] },
      { name: 'b', mesh: 0, translation: [0, 5, 0], children: [3] },
      { name: 'shared', mesh: 0, translation: [0, 1, 0] },
    ],
  });
  let asset;
  const said = warningsOf(() => { asset = parseGLB(glb); }).join('\n');
  assert.match(said, /Node\[0\] is its own ancestor/);
  assert.match(said, /Node\[3\].*more than once.*node\[1\]/);
  assert.match(said, /child 99/);
  assert.equal(asset.objects.length, 4);
  near(at(entryTransform(asset.objects.find((o) => o.id === 'shared')).matrix), [1, 1, 0]);
});

test('clip names are made unique, so every clip can be played', () => {
  const b = glbBuilder();
  const clips = [0, 1].map((x) => {
    const clip = { name: 'Take 001', channels: [], samplers: [] };
    channel(b, clip, 0, 'translation', [0, 0, 0, x, 0, 0]);
    return clip;
  });
  const asset = parseGLB(b.finish({ nodes: [{ name: 'n' }], animations: clips }));
  assert.deepEqual(asset.animations.map((c) => c.name), ['Take 001', 'Take 001_1']);
});

test('skin weights always add up to 1', () => {
  const b = glbBuilder();
  const prim = triangle(b, { JOINTS_0: b.accessor(new Uint16Array(12), 'VEC4'), WEIGHTS_0: b.floats([1, 1, 0, 0, 0, 0, 0, 0, 0.5, 0.25, 0.25, 0], 'VEC4') });
  const asset = parseGLB(b.finish({ nodes: [{ mesh: 0, skin: 0 }, { name: 'j' }], meshes: [{ primitives: [prim] }], skins: [{ joints: [1] }] }));
  near(asset.objects[0].mesh.weights, [0.5, 0.5, 0, 0, 1, 0, 0, 0, 0.5, 0.25, 0.25, 0]);
});

// --- Materials ---

test('imported data has no hidden fields, so a copy is the whole thing', () => {
  const asset = quiet(withMaterials([{
    name: 'paint', pbrMetallicRoughness: { baseColorFactor: [0.5, 0.25, 0.125, 1], baseColorTexture: { index: 0, extensions: { KHR_texture_transform: { scale: [2, 3] } } } },
  }]));
  const hidden = [];
  const look = (value, path, depth = 0) => {
    if (!value || typeof value !== 'object' || ArrayBuffer.isView(value) || value instanceof ArrayBuffer || depth > 6) return;
    for (const key of Reflect.ownKeys(value)) {
      if (Array.isArray(value) && key === 'length') continue;
      const d = Object.getOwnPropertyDescriptor(value, key);
      if (!d.enumerable || d.get || String(key).startsWith('_')) hidden.push(`${path}.${String(key)}`);
      else look(d.value, `${path}.${String(key)}`, depth + 1);
    }
  };
  for (const key of ['materials', 'objects', 'meshes', 'nodes', 'skins', 'textures', 'images', 'animations']) look(asset[key], key);
  assert.deepEqual(hidden, []);
  const material = asset.materials[0];
  assert.deepEqual({ ...material, color: '#ff0000' }.color, '#ff0000');
  assert.deepEqual(material.color, [0.5, 0.25, 0.125]);
});

test('materials use only names the engine accepts', () => {
  const asset = quiet(withMaterials([
    { name: 'plain' },
    {
      name: 'everything', alphaMode: 'MASK', alphaCutoff: 0.3, doubleSided: true, emissiveFactor: [1, 0.5, 0], emissiveTexture: { index: 0 },
      normalTexture: { index: 0, scale: 0.5 }, occlusionTexture: { index: 0, strength: 0.5 },
      pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicRoughnessTexture: { index: 0 }, metallicFactor: 0.4, roughnessFactor: 0.6 },
      extensions: {
        KHR_materials_clearcoat: { clearcoatFactor: 0.7, clearcoatRoughnessFactor: 0.2, clearcoatNormalTexture: { index: 1 } },
        KHR_materials_emissive_strength: { emissiveStrength: 4 }, KHR_materials_anisotropy: { anisotropyStrength: 0.5, anisotropyRotation: 1 },
        KHR_materials_sheen: { sheenColorFactor: [1, 0, 0] }, KHR_materials_unlit: {},
      },
    },
  ]));
  for (const m of asset.materials) assert.deepEqual(Object.keys(m).filter((k) => !MATERIAL_KEYS.has(k)), [], m.id);
  const m = normalizeMaterial(asset.materials[1]);
  assert.deepEqual(
    [m.layer, m.alphaCutoff, m.metallic, m.roughness, m.clearcoat, m.emissiveIntensity, m.normalStrength, m.aoStrength, m.anisotropy, m.anisoAngle, m.unlit],
    ['cutout', 0.3, 0.4, 0.6, 0.7, 4, 0.5, 0.5, 0.5, 1, true],
  );
  assert.deepEqual(Object.keys(asset.materials[1].extensions), ['KHR_materials_clearcoat', 'KHR_materials_sheen']);
});

test('glass without a volume is clear, and a volume keeps its tint', () => {
  const [thin, thick] = quiet(withMaterials([
    { name: 'thin', extensions: { KHR_materials_transmission: { transmissionFactor: 1 } } },
    {
      name: 'thick',
      extensions: {
        KHR_materials_transmission: { transmissionFactor: 1 },
        KHR_materials_volume: { thicknessFactor: 0.5, attenuationDistance: 2, attenuationColor: [1, Math.exp(-1), Math.exp(-2)] },
      },
    },
  ])).materials.map(normalizeMaterial);
  assert.deepEqual([thin.layer, thin.absorption, thin.thickness, thin.dispersion], ['glass', [0, 0, 0], 0, 0]);
  near(thick.absorption, [0, 0.5, 1]);
  assert.equal(thick.thickness, 0.5);
});

test('a texture transform goes on the material and leaves the mesh alone', () => {
  const transform = { extensions: { KHR_texture_transform: { offset: [0.1, 0.2], scale: [2, 3], rotation: 0.5 } } };
  const material = { name: 'tiles', pbrMetallicRoughness: { baseColorTexture: { index: 0, ...transform } }, normalTexture: { index: 0, ...transform } };
  const asset = parseGLB(withMaterials([material], { sampler: { wrapS: 33071, wrapT: 33648 } }));
  const m = asset.materials[0];
  assert.deepEqual([m.uvOffset, m.uvScale, m.uvRotation], [[0.1, 0.2], [2, 3], 0.5]);
  assert.deepEqual([normalizeMaterial(m).wrapS, normalizeMaterial(m).wrapT], [1, 2]);
  assert.equal(m.baseColorTexture.uvTransform, undefined);
  near(asset.objects[0].mesh.uvs, [0, 0, 1, 0, 0, 1]);

  const back = parseGLB(exportGLB(asset));
  assert.deepEqual([back.materials[0].uvOffset, back.materials[0].uvScale, back.materials[0].uvRotation], [[0.1, 0.2], [2, 3], 0.5]);
  near(back.objects[0].mesh.uvs, [0, 0, 1, 0, 0, 1]);
});

test('textures placed differently in one material keep independent per-slot UV transforms and survive export', () => {
  const glb = withMaterials([{
    name: 'cloth', pbrMetallicRoughness: { baseColorTexture: { index: 0, extensions: { KHR_texture_transform: { scale: [2, 2] } } } },
    normalTexture: { index: 0, extensions: { KHR_texture_transform: { scale: [8, 8] } } },
  }]);
  let asset;
  const said = warningsOf(() => { asset = parseGLB(glb); });
  assert.deepEqual(said, []);
  assert.deepEqual(asset.materials[0].uvScale, [2, 2]);
  assert.deepEqual(asset.materials[0].baseColorTexture.uvScale, [2, 2]);
  assert.deepEqual(asset.materials[0].normalTexture.uvScale, [8, 8]);
  assert.deepEqual(asset.materials[0].normalTexture.uvTransform.scale, [8, 8]);
  const back = quiet(exportGLB(asset)).materials[0];
  assert.deepEqual(back.uvScale, [2, 2]);
  assert.deepEqual(back.normalTexture.uvScale, [8, 8]);
  assert.deepEqual(back.normalTexture.uvTransform.scale, [8, 8]);
});

test('the second UV set stays on the mesh and each texture says which set it uses', () => {
  let asset;
  assert.deepEqual(warningsOf(() => {
    asset = parseGLB(withMaterials([{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } }, occlusionTexture: { index: 0, texCoord: 1 } }]));
  }), []);
  for (const a of [asset, quiet(exportGLB(asset))]) {
    near(a.objects[0].mesh.uvs, [0, 0, 1, 0, 0, 1]);
    near(a.objects[0].mesh.uvs1, [0.5, 0.5, 0.75, 0.5, 0.5, 0.75]);
    assert.equal(a.materials[0].baseColorTexture.texCoord, 0);
    assert.equal(a.materials[0].occlusionTexture.texCoord, 1);
  }
});

test('extensions nothing draws come back out of an export, with their textures', () => {
  const asset = quiet(withMaterials([{
    name: 'velvet',
    extensions: {
      KHR_materials_sheen: { sheenRoughnessFactor: 0.4, sheenColorTexture: { index: 1 } },
      KHR_materials_clearcoat: { clearcoatFactor: 1, clearcoatNormalTexture: { index: 1 } },
    },
  }]));
  const { json } = quiet(exportGLB(asset));
  const ext = json.materials[0].extensions;
  assert.equal(ext.KHR_materials_sheen.sheenRoughnessFactor, 0.4);
  assert.ok(json.textures[ext.KHR_materials_sheen.sheenColorTexture.index]);
  assert.equal(ext.KHR_materials_clearcoat.clearcoatFactor, 1);
  assert.ok(json.textures[ext.KHR_materials_clearcoat.clearcoatNormalTexture.index]);
  assert.ok(json.extensionsUsed.includes('KHR_materials_sheen'));
});

// --- Export ---

test('an export draws like its scene: live edits, engine defaults and see-through layers', () => {
  const scene = createScene('studio');
  scene.add('a', geom.bevelBox(1, 1, 1, 0.05), { id: 'glow', color: '#ff0000', emissive: 3, opacity: 0.5 });
  scene.add('b', geom.bevelBox(1, 1, 1, 0.05), { id: 'plain' });
  scene.add('c', geom.bevelBox(1, 1, 1, 0.05), { id: 'lens', transmission: 0.9, absorption: [0, 1, 8], thickness: 0.2 });
  const back = quiet(exportGLB(scene));
  const [glow, plain, lens] = back.materials.map(normalizeMaterial);
  assert.deepEqual([glow.layer, glow.opacity], ['wboit', 0.5]);
  near(glow.color, [1, 0, 0]);
  near(glow.emissive.map((c) => c * glow.emissiveIntensity), [3, 3, 3]);
  near(plain.color, [0.78, 0.78, 0.78]);
  near(lens.absorption, [0, 1, 8], 1e-4);
  assert.equal(lens.thickness, 0.2);

  const asset = quiet(withMaterials([{ name: 'm', pbrMetallicRoughness: { metallicFactor: 0.7 } }]));
  asset.materials[0].metallic = 0;
  asset.materials[0].color = 'lime';
  const edited = quiet(exportGLB(asset)).materials[0];
  assert.equal(edited.metallic, 0);
  near(edited.color, [0, 1, 0]);
});

test('objects moved after import are exported where they are, and their children stay put', () => {
  const b = glbBuilder();
  const asset = parseGLB(b.finish({
    meshes: [{ primitives: [triangle(b)] }],
    scenes: [{ nodes: [0] }],
    nodes: [{ name: 'root', mesh: 0, translation: [1, 0, 0], children: [1] }, { name: 'child', mesh: 0, translation: [0, 2, 0] }],
  }));
  const root = asset.objects.find((o) => o.id === 'root');
  root.transform = { matrix: mat4.fromTRS([7, 7, 7]) };
  const places = quiet(exportGLB(asset)).objects.map((o) => at(entryTransform(o).matrix).join()).sort();
  assert.deepEqual(places, ['1,2,0', '7,7,7']);
});

test('instances keep their places through import and export, also under a moved node', () => {
  const b = glbBuilder();
  const TRANSLATION = b.floats([0, 0, 0, 1, 0, 0]);
  const stretch = b.floats([1, 2, 1, 1, 3, 1]);
  const json = (SCALE) => ({
    extensionsUsed: ['EXT_mesh_gpu_instancing'],
    meshes: [{ primitives: [triangle(b)] }],
    nodes: [{ name: 'field', mesh: 0, translation: [0, 5, 0], extensions: { EXT_mesh_gpu_instancing: { attributes: { TRANSLATION, ...SCALE } } } }],
  });
  const layer = parseGLB(b.finish(json({})));
  assert.equal(layer.scatterLayers[0].count, 2);
  assert.equal(layer.scatterLayers[0].maxDistance, 0);
  near(quiet(exportGLB(layer)).scatterLayers[0].instanceTransforms.translations, [0, 5, 0, 1, 5, 0]);

  const objects = parseGLB(b.finish(json({ SCALE: stretch })));
  assert.equal(objects.objects.length, 2, 'uneven scales need a full matrix each');
  const back = quiet(exportGLB(objects)).objects;
  assert.deepEqual(back.map((o) => at(entryTransform(o).matrix).join()).sort(), ['0,5,0', '1,5,0']);
});

test('a camera that is not in the export is dropped with a warning, not left dangling', () => {
  const asset = parseGLB(pack({
    asset: { version: '2.0' }, nodes: [{ name: 'eye', camera: 0 }], cameras: [{ type: 'perspective', perspective: { yfov: 1, znear: 0.1 } }],
  }));
  assert.equal(parseGLB(exportGLB(asset)).nodes[0].camera, 0);
  let json;
  const said = warningsOf(() => { json = parseGLB(exportGLB(asset.scene)).json; });
  assert.match(said.join('\n'), /camera 0 of node "eye"/);
  assert.equal(json.nodes[0].camera, undefined);
});

test('scatter layers made in code are exported from their records', () => {
  const scene = createScene(null);
  scene.addScatter('grass', geom.bevelBox(1, 1, 1, 0.05), { id: 'g' }, packCompactScatter([{ pos: [1, 2, 3], scale: 2 }, { pos: [4, 5, 6] }]), 2);
  const { translations, scales } = parseGLB(exportGLB(scene)).scatterLayers[0].instanceTransforms;
  near(translations, [1, 2, 3, 4, 5, 6]);
  near(scales, [2, 2, 2, 1, 1, 1]);
});

test('a loaded scene is a core scene with the file added to it', async () => {
  const asset = await loadGLB(withMaterials([{ name: 'dup' }, { name: 'dup', pbrMetallicRoughness: { metallicFactor: 0 } }]));
  assert.equal(asset.scene.environment, null);
  assert.equal(new Set(asset.materials.map((m) => m.id)).size, 2);
  assert.equal(asset.objects[1].material, asset.materials[1]);
  assert.equal(asset.scene.add('extra', geom.bevelBox(1, 1, 1, 0.05), 0).materialIndex, 0);
  assert.equal(parseGLTF({ asset: { version: '2.0' } }, [], { environment: 'dusk' }).scene.environment, 'dusk');
});
