// Matched Gelatin 4 scene builder for the 7 Core Flagship Style Scenes (v4.0 §3.2).
// Consumes canonical specs from bench/styles/scenes.mjs with identical camera, locked exposure,
// per-style tone mapping, and matched quality presets.
import { createScene, geom, ENVIRONMENT_PRESETS, packCompactScatterFlat } from '../../src/index.mjs';
import { getStyleScene, QUALITY_PRESETS, RESOLUTIONS } from './scenes.mjs';

function makeBoxRaw(w, h, d) {
  const P = [], N = [], U = [], I = [];
  const faces = [
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[0, 1, 0], [1, 0, 0], [0, 0, -1]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  ];
  for (const [n, u, v] of faces) {
    const b = P.length / 3, s = [w / 2, h / 2, d / 2];
    for (const [a, c] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      for (let k = 0; k < 3; k++) P.push((n[k] + u[k] * a + v[k] * c) * s[k]);
      N.push(...n);
      U.push((a + 1) / 2, 1 - (c + 1) / 2);
    }
    I.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  return geom.raw({ positions: P, normals: N, uvs: U, indices: I, computeDerivatives: false });
}

function buildGelatinShape(shape, args = []) {
  switch (shape) {
    case 'box': return makeBoxRaw(args[0] ?? 1, args[1] ?? 1, args[2] ?? 1);
    case 'bevelBox': return geom.bevelBox(args[0] ?? 1, args[1] ?? 1, args[2] ?? 1, args[3] ?? 0.04, args[4] ?? 2);
    case 'sphere': return geom.sphere(args[0] ?? 0.5, args[1] ?? 32, args[2] ?? 20);
    case 'cylinder': return geom.cylinder(args[0] ?? 0.5, args[1] ?? 0.5, args[2] ?? 1, args[3] ?? 24, args[4] ?? 0);
    case 'torus': return geom.torus(args[0] ?? 0.5, args[1] ?? 0.15, args[2] ?? 40, args[3] ?? 20);
    case 'plane': return geom.plane(args[0] ?? 1, args[1] ?? 1, args[2] ?? 1, args[3] ?? 1);
    default: throw new Error(`Unsupported style shape "${shape}"`);
  }
}

function toGelatinMaterial(m) {
  const out = {
    id: m.id,
    color: m.color ?? [0.8, 0.8, 0.8],
    roughness: m.roughness ?? 0.7,
    metallic: m.metallic ?? 0.0,
    ...(m.clearcoat !== undefined ? { clearcoat: m.clearcoat, clearcoatRoughness: m.clearcoatRoughness ?? 0.1 } : {}),
    ...(m.emissive ? { emissive: m.emissive, emissiveIntensity: m.emissiveIntensity ?? 1.0 } : {}),
    ...(m.doubleSided ? { doubleSided: true } : {}),
    ...(m.map ? { baseColorTexture: { rgba: m.map.rgba, width: m.map.width, height: m.map.height, srgb: m.map.srgb !== false } } : {}),
  };
  if (m.glass) {
    Object.assign(out, {
      layer: 'glass',
      transmission: m.transmission ?? 1.0,
      ior: m.ior ?? 1.5,
      thickness: m.thickness ?? 0.08,
    });
  }
  return out;
}

/**
 * Builds a matched Gelatin 4 `Scene` + `rendererOptions` + camera pose for any Core Style `S-xx`.
 * Purely deterministic and safe to call in Node (no WebGPU device required until mounted).
 */
export function buildGelatinStyleScene(styleId, { quality = 'high', resolution = 'primary', viewpoint = 'hero' } = {}) {
  const spec = getStyleScene(styleId);
  const preset = QUALITY_PRESETS[quality] ?? QUALITY_PRESETS.high;
  const res = typeof resolution === 'string' ? (RESOLUTIONS[resolution] ?? RESOLUTIONS.primary) : resolution;
  const data = spec.buildData();
  const env = data.environment;
  const basePreset = ENVIRONMENT_PRESETS[env.preset] ?? ENVIRONMENT_PRESETS.studio;

  const scene = createScene({
    ...basePreset,
    sunDir: env.sunDir,
    sunIntensity: env.sunIntensity,
    ambientIntensity: env.ambientIntensity,
    exposure: spec.exposure,
    bloomStrength: preset.bloom ? (env.bloomStrength ?? 0) : 0,
    fogDensity: env.fogDensity ?? 0,
    waterLevel: env.waterLevel ?? -10000,
    cloudCoverage: env.cloudCoverage ?? 0,
    shadowStrength: preset.shadows ? 1.0 : 0.0,
    skyZenith: env.bg,
    skyHorizon: env.bg,
    groundColor: env.bg,
    vignette: 0,
  });

  // Preserve per-style metadata & locked exposure for renderer/harness consumers
  scene.styleMeta = {
    id: spec.id,
    style: spec.style,
    toneMapping: spec.toneMapping,
    exposure: spec.exposure,
    autoExposure: false,
    styleSpec: spec.styleSpec,
  };

  // Register room-bounded GI volumes when Scene supports addGiVolume (Phase 1) or store plain metadata
  if (data.giVolumes?.length) {
    if (typeof scene.addGiVolume === 'function') {
      for (const vol of data.giVolumes) scene.addGiVolume(vol);
    } else {
      scene.giVolumes = data.giVolumes.map((v) => ({ ...v }));
    }
  }

  // Terrain mesh for S-03 Outdoor Nature
  if (data.terrain) {
    const terrainMesh = geom.terrainMesh(data.terrain.height, data.terrain.moisture, data.terrain.curvature, {
      size: data.terrain.worldSize,
      side: data.terrain.side,
    });
    const tMat = scene.addMaterial({ id: 'coastal_terrain', color: [0.27, 0.31, 0.25], roughness: 0.86, metallic: 0.0 });
    scene.add('terrain', terrainMesh, tMat, { pos: [0, 0, 0], castShadow: preset.shadows });
  }

  // Cache materials by id so repeated materials share one slot cleanly
  const matCache = new Map();
  const getMat = (m) => {
    const key = m.id ?? JSON.stringify(m);
    if (!matCache.has(key)) matCache.set(key, scene.addMaterial(toGelatinMaterial(m)));
    return matCache.get(key);
  };

  for (const obj of data.objects) {
    const mesh = buildGelatinShape(obj.shape, obj.args);
    const matIdx = getMat(obj.mat);
    scene.add(obj.id, mesh, matIdx, {
      pos: obj.pos ?? [0, 0, 0],
      rot: obj.rot ?? [0, 0, 0],
      scale: obj.scale ?? [1, 1, 1],
      castShadow: obj.castShadow !== false && preset.shadows,
      ...(obj.mat.glass ? { layer: 'glass' } : {}),
    });
  }

  // Instanced groups: dense grass uses compact 32B scatter; structural groups use auto-instanced scene.add
  for (const grp of data.instancedGroups ?? []) {
    const mesh = buildGelatinShape(grp.shape, grp.args);
    const matIdx = getMat(grp.mat);
    const count = grp.transforms.length;
    if (count >= 500 && typeof scene.addScatter === 'function') {
      const positions = new Float32Array(count * 3);
      const scales = new Float32Array(count);
      const rotY = new Float32Array(count);
      const seeds = new Uint16Array(count);
      for (let i = 0; i < count; i++) {
        const t = grp.transforms[i];
        positions[i * 3] = t.pos[0]; positions[i * 3 + 1] = t.pos[1]; positions[i * 3 + 2] = t.pos[2];
        scales[i] = t.scale?.[0] ?? 1;
        rotY[i] = t.rot?.[1] ?? 0;
        seeds[i] = i & 0xffff;
      }
      const packed = packCompactScatterFlat({ count, positions, scales, rotY, seeds, bends: 0.7 });
      scene.addScatter(grp.id, mesh, matIdx, packed, count, { castShadow: preset.shadows, maxDistance: 160 });
    } else {
      for (let i = 0; i < count; i++) {
        const t = grp.transforms[i];
        scene.add(`${grp.id}_${i}`, mesh, matIdx, {
          pos: t.pos, rot: t.rot ?? [0, 0, 0], scale: t.scale ?? [1, 1, 1], castShadow: preset.shadows,
        });
      }
    }
  }

  scene.lights = (data.lights ?? []).map((l) => ({
    type: l.type ?? 'point',
    pos: l.pos,
    color: l.color ?? [1, 1, 1],
    intensity: l.intensity,
    range: l.range ?? 30,
    castShadow: Boolean(l.shadow && preset.shadows),
    ...(l.type === 'spot' ? { dir: l.dir, outerCone: l.outerCone ?? 0.6, innerCone: (l.outerCone ?? 0.6) * 0.8 } : {}),
  }));

  const vp = spec.viewpoints[viewpoint] ?? spec.viewpoints.hero;
  const rendererOptions = {
    width: res.width,
    height: res.height,
    msaa: preset.taa ? 1 : preset.msaa,
    shadows: preset.shadows,
    shadowSize: preset.shadowSize,
    ssao: preset.ao,
    ssgi: preset.gi,
    ssr: preset.ssr,
    taa: preset.taa,
    toneMapping: spec.toneMapping,
    exposure: spec.exposure,
    autoExposure: false,
  };

  return {
    id: spec.id,
    engine: 'gelatin',
    scene,
    hdri: env.hdri ?? null,
    camera: { eye: vp.eye, target: vp.target, up: vp.up, fovDeg: vp.fov, near: vp.near, far: vp.far },
    rendererOptions,
    preset,
    resolution: res,
    spec,
  };
}
