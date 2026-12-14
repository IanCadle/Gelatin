// Fair, idiomatic, tuned Three.js r187 scene builder for the 7 Core Flagship Style Scenes (v4.0 §3.2).
// Uses THREE.InstancedMesh, shadowMap.autoUpdate = false on static scenes, flatShading: true on S-05,
// matched per-style tone mapping (AgXToneMapping / NeutralToneMapping / NoToneMapping), and locked exposure.
import * as THREE from 'three';
import { getStyleScene, QUALITY_PRESETS, RESOLUTIONS } from './scenes.mjs';

function mapThreeToneMapping(name) {
  if (name === 'agx') return THREE.AgXToneMapping;
  if (name === 'pbr-neutral') return THREE.NeutralToneMapping ?? THREE.AgXToneMapping;
  if (name === 'none') return THREE.NoToneMapping;
  return THREE.AgXToneMapping;
}

function buildThreeGeometry(shape, args = []) {
  switch (shape) {
    case 'box':
    case 'bevelBox':
      return new THREE.BoxGeometry(args[0] ?? 1, args[1] ?? 1, args[2] ?? 1);
    case 'sphere':
      return new THREE.SphereGeometry(args[0] ?? 0.5, args[1] ?? 32, args[2] ?? 20);
    case 'cylinder':
      return new THREE.CylinderGeometry(args[0] ?? 0.5, args[1] ?? 0.5, args[2] ?? 1, args[3] ?? 24);
    case 'torus':
      return new THREE.TorusGeometry(args[0] ?? 0.5, args[1] ?? 0.15, args[3] ?? 20, args[2] ?? 40);
    case 'plane': {
      const g = new THREE.PlaneGeometry(args[0] ?? 1, args[1] ?? 1, args[2] ?? 1, args[3] ?? 1);
      g.rotateX(-Math.PI / 2);
      return g;
    }
    default:
      throw new Error(`Unsupported style shape "${shape}"`);
  }
}

function makeThreeTexture(tex) {
  const t = new THREE.DataTexture(tex.rgba, tex.width, tex.height, THREE.RGBAFormat);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = tex.srgb !== false ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.generateMipmaps = true;
  t.needsUpdate = true;
  return t;
}

function makeThreeMaterial(m, texturesToDispose) {
  const color = new THREE.Color().setRGB(...(m.color ?? [0.8, 0.8, 0.8]));
  const map = m.map ? makeThreeTexture(m.map) : null;
  if (map) texturesToDispose.push(map);

  if (m.toon) {
    return new THREE.MeshToonMaterial({
      color,
      ...(map ? { map } : {}),
      side: m.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
    });
  }
  if (m.glass || m.clearcoat !== undefined) {
    return new THREE.MeshPhysicalMaterial({
      color,
      roughness: m.roughness ?? 0.2,
      metalness: m.metallic ?? 0.0,
      ...(m.glass ? { transmission: m.transmission ?? 1.0, ior: m.ior ?? 1.5, thickness: m.thickness ?? 0.08 } : {}),
      ...(m.clearcoat !== undefined ? { clearcoat: m.clearcoat, clearcoatRoughness: m.clearcoatRoughness ?? 0.1 } : {}),
      ...(map ? { map } : {}),
      flatShading: Boolean(m.flatShading),
      side: m.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
    });
  }
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: m.roughness ?? 0.7,
    metalness: m.metallic ?? 0.0,
    ...(map ? { map } : {}),
    flatShading: Boolean(m.flatShading),
    side: m.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
  });
  if (m.emissive) {
    mat.emissive.setRGB(...m.emissive);
    mat.emissiveIntensity = m.emissiveIntensity ?? 1.0;
  }
  return mat;
}

/**
 * Builds a fair, idiomatic, tuned Three.js r187 scene matching any Core Style `S-xx`.
 * Works purely in Node (no WebGPU device needed to construct/validate scene graph) and in Chrome.
 */
export function buildThreeStyleScene(styleId, { quality = 'high', resolution = 'primary', viewpoint = 'hero' } = {}) {
  const spec = getStyleScene(styleId);
  const preset = QUALITY_PRESETS[quality] ?? QUALITY_PRESETS.high;
  const res = typeof resolution === 'string' ? (RESOLUTIONS[resolution] ?? RESOLUTIONS.primary) : resolution;
  const data = spec.buildData();
  const env = data.environment;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color().setRGB(...env.bg);
  if (env.fogDensity > 0) scene.fog = new THREE.FogExp2(scene.background.clone(), env.fogDensity);

  const disposables = [];

  if (env.hdri) {
    const h = env.hdri;
    const hTex = new THREE.DataTexture(h.data, h.width, h.height, THREE.RGBAFormat, THREE.FloatType);
    hTex.mapping = THREE.EquirectangularReflectionMapping;
    hTex.magFilter = hTex.minFilter = THREE.LinearFilter;
    hTex.needsUpdate = true;
    scene.environment = hTex;
    disposables.push(hTex);
  }

  // Directional sun + ambient/hemisphere fill matching Gelatin
  const sunDir = env.sunDir ?? [0.5, 0.8, 0.5];
  const sunLen = Math.hypot(...sunDir) || 1;
  const sun = new THREE.DirectionalLight(0xffffff, env.sunIntensity ?? 3.0);
  sun.position.set((sunDir[0] / sunLen) * 40, (sunDir[1] / sunLen) * 40, (sunDir[2] / sunLen) * 40);
  sun.castShadow = Boolean(preset.shadows && (env.sunIntensity ?? 0) > 0.1);
  if (sun.castShadow) {
    sun.shadow.mapSize.set(preset.shadowSize, preset.shadowSize);
    const ext = styleId === 'S-03' ? 50 : 14;
    sun.shadow.camera.left = -ext; sun.shadow.camera.right = ext;
    sun.shadow.camera.top = ext; sun.shadow.camera.bottom = -ext;
    sun.shadow.camera.near = 0.5; sun.shadow.camera.far = 140;
    sun.shadow.normalBias = 0.025;
  }
  scene.add(sun);
  scene.add(new THREE.AmbientLight(0xffffff, env.ambientIntensity ?? 0.5));

  for (const l of data.lights ?? []) {
    const col = new THREE.Color().setRGB(...(l.color ?? [1, 1, 1]));
    let light;
    if (l.type === 'spot') {
      light = new THREE.SpotLight(col, l.intensity, l.range ?? 30, l.outerCone ?? 0.6, 0.2, 2);
      light.position.set(...l.pos);
      const d = l.dir ?? [0, -1, 0];
      light.target.position.set(l.pos[0] + d[0], l.pos[1] + d[1], l.pos[2] + d[2]);
      scene.add(light.target);
    } else {
      light = new THREE.PointLight(col, l.intensity, l.range ?? 30, 2);
      light.position.set(...l.pos);
    }
    if (l.shadow && preset.shadows) {
      light.castShadow = true;
      light.shadow.mapSize.set(Math.min(1024, preset.shadowSize), Math.min(1024, preset.shadowSize));
      light.shadow.normalBias = 0.02;
    }
    scene.add(light);
  }

  // Terrain for S-03
  if (data.terrain) {
    const { side, worldSize, height } = data.terrain;
    const tGeo = new THREE.PlaneGeometry(worldSize, worldSize, side - 1, side - 1);
    tGeo.rotateX(-Math.PI / 2);
    const posAttr = tGeo.attributes.position;
    for (let i = 0; i < height.length; i++) posAttr.setY(i, height[i]);
    posAttr.needsUpdate = true;
    tGeo.computeVertexNormals();
    const tMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(0.27, 0.31, 0.25), roughness: 0.86, metalness: 0.0 });
    const tMesh = new THREE.Mesh(tGeo, tMat);
    tMesh.castShadow = preset.shadows;
    tMesh.receiveShadow = preset.shadows;
    scene.add(tMesh);
    disposables.push(tGeo, tMat);
  }

  const matCache = new Map();
  const getMat = (m) => {
    const key = m.id ?? JSON.stringify(m);
    if (!matCache.has(key)) {
      const built = makeThreeMaterial(m, disposables);
      matCache.set(key, built);
      disposables.push(built);
    }
    return matCache.get(key);
  };

  for (const obj of data.objects) {
    const g = buildThreeGeometry(obj.shape, obj.args);
    disposables.push(g);
    const mesh = new THREE.Mesh(g, getMat(obj.mat));
    mesh.name = obj.id;
    if (obj.pos) mesh.position.set(...obj.pos);
    if (obj.rot) mesh.rotation.set(...obj.rot);
    if (obj.scale) mesh.scale.set(...obj.scale);
    mesh.castShadow = obj.castShadow !== false && !obj.mat.glass && preset.shadows;
    mesh.receiveShadow = preset.shadows;
    mesh.updateMatrix();
    mesh.matrixAutoUpdate = false;
    scene.add(mesh);
  }

  // Fair tuned Three.js InstancedMesh for every instanced group
  const dm = new THREE.Matrix4(), dp = new THREE.Vector3(), dq = new THREE.Quaternion(), de = new THREE.Euler(), ds = new THREE.Vector3();
  let totalInstances = 0;
  for (const grp of data.instancedGroups ?? []) {
    const g = buildThreeGeometry(grp.shape, grp.args);
    const mat = getMat(grp.mat);
    const inst = new THREE.InstancedMesh(g, mat, grp.transforms.length);
    inst.name = grp.id;
    for (let i = 0; i < grp.transforms.length; i++) {
      const t = grp.transforms[i];
      dp.set(...t.pos);
      de.set(...(t.rot ?? [0, 0, 0]));
      dq.setFromEuler(de);
      ds.set(...(t.scale ?? [1, 1, 1]));
      dm.compose(dp, dq, ds);
      inst.setMatrixAt(i, dm);
    }
    inst.instanceMatrix.needsUpdate = true;
    inst.castShadow = preset.shadows;
    inst.receiveShadow = preset.shadows;
    scene.add(inst);
    disposables.push(g, inst);
    totalInstances += grp.transforms.length;
  }

  const vp = spec.viewpoints[viewpoint] ?? spec.viewpoints.hero;
  const camera = new THREE.PerspectiveCamera(vp.fov, res.width / res.height, vp.near, vp.far);
  camera.up.set(...vp.up);
  camera.position.set(...vp.eye);
  camera.lookAt(...vp.target);
  camera.updateMatrixWorld();

  const rendererConfig = {
    width: res.width,
    height: res.height,
    antialias: !preset.taa && preset.msaa > 1,
    toneMapping: mapThreeToneMapping(spec.toneMapping),
    toneMappingName: spec.toneMapping,
    toneMappingExposure: spec.exposure,
    shadowMapEnabled: preset.shadows,
    shadowMapAutoUpdate: !spec.staticShadows, // Tuned Three.js caches static shadow maps!
    aoEnabled: preset.ao,
    aoSamples: preset.aoSamples,
    giEnabled: preset.gi,
    ssrEnabled: preset.ssr,
    taaEnabled: preset.taa,
    bloomStrength: preset.bloom ? (env.bloomStrength ?? 0) : 0,
  };

  return {
    id: spec.id,
    engine: 'three',
    threeRevision: THREE.REVISION,
    scene,
    camera,
    rendererConfig,
    preset,
    resolution: res,
    spec,
    stats: {
      objectCount: data.objects.length,
      instancedGroups: (data.instancedGroups ?? []).length,
      totalInstances,
      lightCount: (data.lights ?? []).length + 2,
    },
    dispose() {
      for (const d of disposables) d.dispose?.();
    },
  };
}
