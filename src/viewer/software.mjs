// @gelatin/engine/viewer/software — Zero-GPU deterministic Software Rasterizer,
// semantic pixel coverage analyzer, and zero-dependency PNG encoder.

import {
  mat4,
  vec3,
  stablePickId,
  COMPACT_SCATTER_BYTES,
} from '../core/index.mjs';
import { OrbitCameraController } from './camera.mjs';

// --- Color & Material / Environment Normalizers (shared by Software & WebGL2) ---

export function parseColor(input, fallback = [0.75, 0.75, 0.78]) {
  if (!input && input !== 0) return [fallback[0], fallback[1], fallback[2]];
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    return [
      Number.isFinite(input[0]) ? input[0] : fallback[0],
      Number.isFinite(input[1]) ? input[1] : fallback[1],
      Number.isFinite(input[2]) ? input[2] : fallback[2],
    ];
  }
  if (typeof input === 'number') {
    return [
      Math.pow(((input >> 16) & 255) / 255, 2.2),
      Math.pow(((input >> 8) & 255) / 255, 2.2),
      Math.pow((input & 255) / 255, 2.2),
    ];
  }
  if (typeof input === 'string') {
    const hex = input.trim().replace(/^#/, '');
    if (hex.length === 3) {
      const r = parseInt(hex[0] + hex[0], 16) / 255;
      const g = parseInt(hex[1] + hex[1], 16) / 255;
      const b = parseInt(hex[2] + hex[2], 16) / 255;
      return [Math.pow(r, 2.2), Math.pow(g, 2.2), Math.pow(b, 2.2)];
    }
    if (hex.length >= 6) {
      const r = parseInt(hex.slice(0, 2), 16) / 255;
      const g = parseInt(hex.slice(2, 4), 16) / 255;
      const b = parseInt(hex.slice(4, 6), 16) / 255;
      return [Math.pow(r, 2.2), Math.pow(g, 2.2), Math.pow(b, 2.2)];
    }
  }
  if (typeof input === 'object' && 'r' in input) {
    return [input.r ?? fallback[0], input.g ?? fallback[1], input.b ?? fallback[2]];
  }
  return [fallback[0], fallback[1], fallback[2]];
}

export const ENVIRONMENT_PRESETS = {
  outdoor: {
    preset: 'outdoor',
    sunDirection: vec3.normalize([0.52, 0.74, 0.42]),
    sunColor: [1.0, 0.94, 0.84],
    sunIntensity: 3.4,
    skyZenith: [0.12, 0.30, 0.68],
    skyHorizon: [0.64, 0.77, 0.90],
    groundColor: [0.18, 0.17, 0.15],
    fogColor: [0.64, 0.76, 0.88],
    fogDensity: 0.0035,
    ambientIntensity: 0.55,
    exposure: 1.0,
    cyclorama: false,
    windStrength: 0.35,
    windDir: [0.85, 0.0, 0.52],
  },
  coastal: {
    preset: 'coastal',
    sunDirection: vec3.normalize([0.58, 0.66, 0.48]),
    sunColor: [1.0, 0.95, 0.86],
    sunIntensity: 3.6,
    skyZenith: [0.10, 0.28, 0.66],
    skyHorizon: [0.62, 0.79, 0.92],
    groundColor: [0.14, 0.19, 0.22],
    fogColor: [0.64, 0.78, 0.90],
    fogDensity: 0.0038,
    ambientIntensity: 0.58,
    exposure: 1.0,
    cyclorama: false,
    windStrength: 0.55,
    windDir: [0.86, 0.0, 0.51],
  },
  alpine: {
    preset: 'alpine',
    sunDirection: vec3.normalize([0.44, 0.78, 0.44]),
    sunColor: [1.0, 0.97, 0.92],
    sunIntensity: 3.8,
    skyZenith: [0.07, 0.22, 0.62],
    skyHorizon: [0.58, 0.74, 0.92],
    groundColor: [0.22, 0.24, 0.26],
    fogColor: [0.62, 0.74, 0.88],
    fogDensity: 0.0025,
    ambientIntensity: 0.62,
    exposure: 1.02,
    cyclorama: false,
    windStrength: 0.4,
    windDir: [0.75, 0.0, 0.66],
  },
  dawn: {
    preset: 'dawn',
    sunDirection: vec3.normalize([0.85, 0.18, 0.49]),
    sunColor: [1.0, 0.68, 0.42],
    sunIntensity: 3.2,
    skyZenith: [0.14, 0.20, 0.44],
    skyHorizon: [0.96, 0.62, 0.46],
    groundColor: [0.16, 0.14, 0.15],
    fogColor: [0.86, 0.62, 0.54],
    fogDensity: 0.0048,
    ambientIntensity: 0.46,
    exposure: 1.04,
    cyclorama: false,
    windStrength: 0.3,
    windDir: [0.8, 0.0, 0.6],
  },
  dusk: {
    preset: 'dusk',
    sunDirection: vec3.normalize([-0.82, 0.16, 0.55]),
    sunColor: [1.0, 0.48, 0.22],
    sunIntensity: 3.5,
    skyZenith: [0.08, 0.11, 0.32],
    skyHorizon: [0.92, 0.42, 0.22],
    groundColor: [0.12, 0.10, 0.11],
    fogColor: [0.76, 0.42, 0.28],
    fogDensity: 0.005,
    ambientIntensity: 0.38,
    exposure: 1.06,
    cyclorama: false,
    windStrength: 0.42,
    windDir: [0.9, 0.0, 0.43],
  },
  studio: {
    preset: 'studio',
    sunDirection: vec3.normalize([0.58, 0.72, 0.38]),
    sunColor: [1.0, 0.98, 0.95],
    sunIntensity: 2.8,
    skyZenith: [0.22, 0.24, 0.28],
    skyHorizon: [0.46, 0.48, 0.52],
    groundColor: [0.16, 0.17, 0.19],
    fogColor: [0.42, 0.44, 0.48],
    fogDensity: 0.0012,
    ambientIntensity: 0.72,
    exposure: 1.05,
    cyclorama: true,
    windStrength: 0.05,
    windDir: [1.0, 0.0, 0.0],
  },
  sunset: {
    preset: 'sunset',
    sunDirection: vec3.normalize([0.82, 0.22, 0.52]),
    sunColor: [1.0, 0.56, 0.24],
    sunIntensity: 3.8,
    skyZenith: [0.10, 0.14, 0.36],
    skyHorizon: [0.95, 0.48, 0.24],
    groundColor: [0.16, 0.11, 0.09],
    fogColor: [0.85, 0.48, 0.30],
    fogDensity: 0.0045,
    ambientIntensity: 0.42,
    exposure: 1.05,
    cyclorama: false,
    windStrength: 0.45,
    windDir: [0.9, 0.0, 0.43],
  },
  night: {
    preset: 'night',
    sunDirection: vec3.normalize([-0.45, 0.68, -0.58]),
    sunColor: [0.55, 0.70, 1.0],
    sunIntensity: 1.4,
    skyZenith: [0.012, 0.020, 0.055],
    skyHorizon: [0.055, 0.085, 0.16],
    groundColor: [0.025, 0.03, 0.045],
    fogColor: [0.045, 0.07, 0.13],
    fogDensity: 0.006,
    ambientIntensity: 0.28,
    exposure: 1.15,
    cyclorama: false,
    windStrength: 0.25,
    windDir: [0.7, 0.0, 0.7],
  },
  overcast: {
    preset: 'overcast',
    sunDirection: vec3.normalize([0.25, 0.92, 0.28]),
    sunColor: [0.92, 0.94, 0.98],
    sunIntensity: 1.9,
    skyZenith: [0.36, 0.40, 0.46],
    skyHorizon: [0.66, 0.69, 0.73],
    groundColor: [0.22, 0.22, 0.22],
    fogColor: [0.64, 0.67, 0.71],
    fogDensity: 0.006,
    ambientIntensity: 0.85,
    exposure: 1.0,
    cyclorama: false,
    windStrength: 0.5,
    windDir: [0.6, 0.0, 0.8],
  },
};

export function normalizeEnvironment(envInput = {}) {
  const presetName = typeof envInput === 'string'
    ? envInput
    : (envInput?.preset ?? envInput?.mode ?? 'outdoor');
  const base = ENVIRONMENT_PRESETS[presetName] ?? ENVIRONMENT_PRESETS.outdoor;
  const e = typeof envInput === 'object' && envInput !== null ? envInput : {};
  const sunDirRaw = e.sunDirection ?? e.sunDir ?? base.sunDirection;
  const windDirRaw = e.windDir ?? e.windDirection ?? base.windDir;
  const derivedWind = typeof e.windSpeed === 'number' ? Math.min(2.0, e.windSpeed / 12.0) : undefined;
  return {
    preset: presetName,
    sunDirection: vec3.normalize(sunDirRaw),
    sunColor: parseColor(e.sunColor, base.sunColor),
    sunIntensity: e.sunIntensity ?? e.sunPower ?? base.sunIntensity,
    skyZenith: parseColor(e.skyZenith ?? e.zenithColor, base.skyZenith),
    skyHorizon: parseColor(e.skyHorizon ?? e.horizonColor, base.skyHorizon),
    groundColor: parseColor(e.groundColor, base.groundColor),
    fogColor: parseColor(e.fogColor ?? e.skyHorizon ?? e.horizonColor, base.fogColor),
    fogDensity: e.fogDensity ?? base.fogDensity,
    ambientIntensity: e.ambientIntensity ?? base.ambientIntensity,
    exposure: e.exposure ?? base.exposure,
    cyclorama: e.cyclorama ?? base.cyclorama,
    windStrength: e.windStrength ?? e.wind ?? derivedWind ?? base.windStrength,
    windDir: vec3.normalize([windDirRaw[0] ?? 1, 0, windDirRaw[2] ?? 0]),
  };
}

export function normalizeMaterial(matInput = {}, layerHint = 'opaque') {
  const m = matInput && typeof matInput === 'object' ? matInput : {};
  const albedo = parseColor(m.albedo ?? m.baseColor ?? m.color, [0.72, 0.73, 0.76]);
  const emissive = parseColor(m.emissive, [0, 0, 0]);
  const emissiveIntensity = m.emissiveIntensity ?? 1.0;
  const transmission = m.transmission ?? (layerHint === 'glass' ? 0.85 : 0.0);
  const opacity = m.opacity ?? m.alpha ?? (transmission > 0.05 ? Math.max(0.15, 1.0 - transmission * 0.75) : 1.0);
  const layer = m.layer ?? layerHint ?? (transmission > 0.05 ? 'glass' : 'opaque');
  const attenuationColor = parseColor(m.attenuationColor ?? m.tint ?? m.absorptionColor, [
    Math.min(1, albedo[0] * 0.65 + 0.35),
    Math.min(1, albedo[1] * 0.75 + 0.25),
    Math.min(1, albedo[2] * 0.85 + 0.15),
  ]);
  return {
    albedo,
    roughness: clamp01(m.roughness ?? (layer === 'glass' ? 0.06 : layer === 'water' ? 0.08 : 0.45)),
    metallic: clamp01(m.metallic ?? m.metalness ?? 0.0),
    emissive: [emissive[0] * emissiveIntensity, emissive[1] * emissiveIntensity, emissive[2] * emissiveIntensity],
    aoStrength: m.aoStrength ?? m.ao ?? 1.0,
    curvatureWear: m.curvatureWear ?? m.edgeWearStrength ?? m.edgeWear ?? 0.35,
    edgeColor: parseColor(m.edgeColor ?? m.edgeWearColor ?? m.wearColor, [
      Math.min(1, albedo[0] * 0.55 + 0.45),
      Math.min(1, albedo[1] * 0.55 + 0.45),
      Math.min(1, albedo[2] * 0.55 + 0.45),
    ]),
    cavityDarkening: m.cavityDarkening ?? m.cavityDarken ?? m.cavityStrength ?? 0.65,
    anisotropy: clamp01(Math.abs(m.anisotropy ?? 0.0)),
    anisotropyRotation: m.anisotropyRotation ?? m.anisoAngleRad ?? 0.0,
    clearcoat: clamp01(m.clearcoat ?? (layer === 'glass' ? 0.6 : 0.0)),
    clearcoatRoughness: clamp01(m.clearcoatRoughness ?? m.clearcoatRough ?? 0.08),
    ior: m.ior ?? (layer === 'water' ? 1.333 : 1.5),
    transmission: clamp01(transmission),
    opacity: clamp01(opacity),
    thickness: m.thickness ?? 0.5,
    attenuationColor,
    subsurface: clamp01(m.subsurface ?? m.sssWrap ?? m.sss ?? 0.0),
    alphaCutoff: m.alphaCutoff ?? 0.5,
    doubleSided: Boolean(m.doubleSided ?? (layer === 'cutout' || layer === 'water' || layer === 'glass')),
    layer,
  };
}

export function unpackCompactScatter(buffer) {
  const count = Math.floor(buffer.byteLength / COMPACT_SCATTER_BYTES);
  const f32 = new Float32Array(buffer);
  const i16 = new Int16Array(buffer);
  const u32 = new Uint32Array(buffer);
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    const fOff = i * 8;
    const sOff = i * 16 + 8;
    const uOff = i * 8 + 6;
    const qx = i16[sOff] / 32767;
    const qy = i16[sOff + 1] / 32767;
    const qz = i16[sOff + 2] / 32767;
    const qw = i16[sOff + 3] / 32767;
    const qLen = Math.hypot(qx, qy, qz, qw) || 1;
    const archMat = u32[uOff];
    const seedBend = u32[uOff + 1];
    out[i] = {
      pos: [f32[fOff], f32[fOff + 1], f32[fOff + 2]],
      scale: f32[fOff + 3],
      quat: [qx / qLen, qy / qLen, qz / qLen, qw / qLen],
      archetypeId: archMat & 0xffff,
      materialId: (archMat >>> 16) & 0xffff,
      seed: seedBend & 0xffff,
      bend: ((seedBend >>> 16) & 0xffff) / 65535,
    };
  }
  return out;
}

export function resolveMaterialForObject(obj, sceneMaterials) {
  if (obj.material && typeof obj.material === 'object') {
    return normalizeMaterial(obj.material, obj.layer ?? obj.material.layer ?? 'opaque');
  }
  if (Array.isArray(sceneMaterials)) {
    const idx = obj.materialIndex ?? (typeof obj.material === 'number' ? obj.material : null);
    if (idx !== null && sceneMaterials[idx]) {
      return normalizeMaterial(sceneMaterials[idx], obj.layer ?? sceneMaterials[idx].layer ?? 'opaque');
    }
    if (typeof obj.material === 'string' || typeof obj.materialId === 'string') {
      const key = obj.material ?? obj.materialId;
      const found = sceneMaterials.find((m) => m && (m.id === key || m.name === key));
      if (found) return normalizeMaterial(found, obj.layer ?? found.layer ?? 'opaque');
    }
  } else if (sceneMaterials && typeof sceneMaterials === 'object') {
    const key = obj.material ?? obj.materialId ?? obj.materialIndex;
    if (key !== undefined && sceneMaterials[key]) {
      return normalizeMaterial(sceneMaterials[key], obj.layer ?? sceneMaterials[key].layer ?? 'opaque');
    }
  }
  return normalizeMaterial({}, obj.layer ?? 'opaque');
}

export function extractSceneRenderList(scene) {
  if (!scene) return { items: [], idMap: new Map(), environment: normalizeEnvironment() };

  // Accept bare MeshData or array of objects
  let rawObjects;
  let sceneMaterials = null;
  let rawScatters = [];
  let envRaw = {};

  if (Array.isArray(scene)) {
    rawObjects = scene;
  } else if (scene.positions && scene.indices) {
    rawObjects = [{ id: scene.id ?? 'mesh_0', mesh: scene }];
  } else {
    rawObjects = scene.objects ?? scene.nodes ?? [];
    sceneMaterials = scene.materials ?? null;
    rawScatters = scene.scatters ?? scene.foliage ?? [];
    envRaw = scene.environment ?? scene.env ?? {};
  }

  const items = [];
  const idMap = new Map();

  for (let i = 0; i < rawObjects.length; i++) {
    const obj = rawObjects[i];
    if (!obj || obj.visible === false || !obj.mesh) continue;
    const id = String(obj.id ?? obj.name ?? `obj_${i}`);
    const pickId = (obj.pickId >>> 0) || stablePickId(id);
    const mat = resolveMaterialForObject(obj, sceneMaterials);
    const layer = obj.layer ?? mat.layer ?? (mat.transmission > 0.05 ? 'glass' : 'opaque');
    const matrix = obj.matrix
      ? new Float32Array(obj.matrix)
      : mat4.fromTRS(obj.transform?.pos, obj.transform?.rot, obj.transform?.scale, obj.transform?.quat);

    if (!idMap.has(pickId)) {
      idMap.set(pickId, { id, name: obj.name ?? id, layer, objectIndex: i });
    }

    items.push({
      id,
      pickId,
      mesh: obj.mesh,
      matrix,
      material: mat,
      layer,
      castShadow: obj.castShadow !== false,
      objectIndex: i,
    });
  }

  // Expand compact scatter / foliage layers into render items
  for (let s = 0; s < rawScatters.length; s++) {
    const sc = rawScatters[s];
    if (!sc || sc.visible === false) continue;
    const id = String(sc.id ?? sc.name ?? `scatter_${s}`);
    const pickId = (sc.pickId >>> 0) || stablePickId(id);
    const archetypes = sc.archetypes ?? (sc.mesh ? [sc.mesh] : []);
    if (!archetypes.length) continue;

    let records = sc.records;
    if (!records && (sc.buffer || sc.compactBuffer)) {
      records = unpackCompactScatter(sc.buffer ?? sc.compactBuffer);
    }
    const baseMat = resolveMaterialForObject(sc, sceneMaterials);
    const layer = sc.layer ?? baseMat.layer ?? 'cutout';

    if (!idMap.has(pickId)) {
      idMap.set(pickId, { id, name: sc.name ?? id, layer, objectIndex: -1 - s, isScatter: true });
    }

    if (records && records.length) {
      for (let r = 0; r < records.length; r++) {
        const rec = records[r];
        const mesh = archetypes[rec.archetypeId ?? 0] ?? archetypes[0];
        if (!mesh) continue;
        const scVal = typeof rec.scale === 'number' ? [rec.scale, rec.scale, rec.scale] : (rec.scale ?? [1, 1, 1]);
        const matrix = mat4.fromTRS(rec.pos ?? [0, 0, 0], rec.rot ?? [0, 0, 0], scVal, rec.quat ?? null);
        const recMat = (Array.isArray(sc.materials) && sc.materials[rec.materialId])
          ? normalizeMaterial(sc.materials[rec.materialId], layer)
          : baseMat;
        items.push({
          id,
          pickId,
          mesh,
          matrix,
          material: recMat,
          layer,
          castShadow: sc.castShadow !== false,
          seed: rec.seed ?? r,
          bend: rec.bend ?? 0.5,
        });
      }
    } else if (sc.matrices && sc.matrices.length >= 16) {
      const count = Math.floor(sc.matrices.length / 16);
      const mesh = archetypes[0];
      for (let r = 0; r < count; r++) {
        const matrix = new Float32Array(sc.matrices.buffer, sc.matrices.byteOffset + r * 64, 16);
        items.push({
          id,
          pickId,
          mesh,
          matrix,
          material: baseMat,
          layer,
          castShadow: sc.castShadow !== false,
        });
      }
    }
  }

  return { items, idMap, environment: normalizeEnvironment(envRaw) };
}

// --- Math & Shading Utilities ---

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

function mix3(a, b, t) {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

// Compute inverse-transpose of upper-left 3x3 of column-major mat4 (for exact world normals)
function computeNormalMatrix3(m) {
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const c10 = -(a01 * a22 - a02 * a21);
  const c11 = a00 * a22 - a02 * a20;
  const c12 = -(a00 * a21 - a01 * a20);
  const c20 = a01 * a12 - a02 * a11;
  const c21 = -(a00 * a12 - a02 * a10);
  const c22 = a00 * a11 - a01 * a10;

  const det = a00 * c00 + a01 * c01 + a02 * c02;
  const invDet = Math.abs(det) > 1e-12 ? 1 / det : 1;
  // Cofactor matrix IS det * (M^-1)^T directly!
  return [
    c00 * invDet, c01 * invDet, c02 * invDet,
    c10 * invDet, c11 * invDet, c12 * invDet,
    c20 * invDet, c21 * invDet, c22 * invDet,
  ];
}

// AgX-inspired soft filmic tone mapping (matches WebGL2 & cinema look)
function toneMapAgX(r, g, b) {
  // Slight AgX inset matrix to desaturate extreme highlights gracefully
  const ir = 0.842479 * r + 0.078434 * g + 0.079224 * b;
  const ig = 0.042328 * r + 0.878469 * g + 0.079166 * b;
  const ib = 0.042376 * r + 0.078434 * g + 0.879143 * b;

  const curve = (x) => {
    const v = Math.max(0, x);
    return (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
  };
  const cr = curve(ir), cg = curve(ig), cb = curve(ib);

  // Subtle outset restoration
  const or = clamp01(1.196879 * cr - 0.098021 * cg - 0.099030 * cb);
  const og = clamp01(-0.052897 * cr + 1.151903 * cg - 0.098961 * cb);
  const ob = clamp01(-0.052972 * cr - 0.098043 * cg + 1.151074 * cb);
  return [or, og, ob];
}

function linearToSRGBByte(c) {
  const v = clamp01(c);
  const s = v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
  return Math.round(clamp01(s) * 255);
}

function evalSkyRadiance(dx, dy, dz, env) {
  const upT = clamp01(dy);
  const downT = clamp01(-dy);

  let col;
  if (env.cyclorama) {
    const g = smoothstep(-0.35, 0.75, dy);
    col = mix3(env.groundColor, env.skyHorizon, g);
    const zt = smoothstep(0.15, 0.95, dy);
    col = mix3(col, env.skyZenith, zt * 0.65);
  } else if (dy >= 0) {
    const h = Math.pow(1 - upT, 3.2);
    col = mix3(env.skyZenith, env.skyHorizon, h);
    // Mie atmospheric sun halo + crisp sun disc
    const sDot = dx * env.sunDirection[0] + dy * env.sunDirection[1] + dz * env.sunDirection[2];
    if (sDot > 0) {
      const halo = Math.pow(sDot, 12) * 0.45 + Math.pow(sDot, 96) * 0.85;
      const disc = smoothstep(0.9985, 0.9996, sDot) * 4.5;
      const boost = (halo + disc) * (env.sunIntensity * 0.35);
      col[0] += env.sunColor[0] * boost;
      col[1] += env.sunColor[1] * boost;
      col[2] += env.sunColor[2] * boost;
    }
  } else {
    const g = Math.pow(downT, 0.55);
    col = mix3(env.skyHorizon, env.groundColor, g);
  }
  return col;
}

function pickIdToRGB(pickId) {
  if (!pickId) return [12, 14, 18];
  // Golden-ratio hash for maximally distinct vivid false colors
  const h = Math.imul(pickId ^ 0x9e3779b9, 0x45d9f3b) >>> 0;
  const r = 64 + ((h >>> 0) & 191);
  const g = 64 + ((h >>> 8) & 191);
  const b = 64 + ((h >>> 16) & 191);
  return [r, g, b];
}

// --- Near-Plane Clipping in GL Clip Space (z + w >= 0) ---

function lerpVertex(a, b, t) {
  return {
    cx: a.cx + (b.cx - a.cx) * t,
    cy: a.cy + (b.cy - a.cy) * t,
    cz: a.cz + (b.cz - a.cz) * t,
    cw: a.cw + (b.cw - a.cw) * t,
    wx: a.wx + (b.wx - a.wx) * t,
    wy: a.wy + (b.wy - a.wy) * t,
    wz: a.wz + (b.wz - a.wz) * t,
    nx: a.nx + (b.nx - a.nx) * t,
    ny: a.ny + (b.ny - a.ny) * t,
    nz: a.nz + (b.nz - a.nz) * t,
    u: a.u + (b.u - a.u) * t,
    v: a.v + (b.v - a.v) * t,
    curv: a.curv + (b.curv - a.curv) * t,
    cav: a.cav + (b.cav - a.cav) * t,
    wind: a.wind + (b.wind - a.wind) * t,
    thick: a.thick + (b.thick - a.thick) * t,
  };
}

function clipTriangleNear(v0, v1, v2) {
  // Inside near plane when cz + cw >= 0 (and cw > 1e-5)
  const d0 = v0.cz + v0.cw;
  const d1 = v1.cz + v1.cw;
  const d2 = v2.cz + v2.cw;
  if (d0 >= 0 && d1 >= 0 && d2 >= 0) {
    return [[v0, v1, v2]];
  }
  if (d0 < 0 && d1 < 0 && d2 < 0) {
    return [];
  }
  const poly = [v0, v1, v2];
  const dists = [d0, d1, d2];
  const out = [];
  for (let i = 0; i < 3; i++) {
    const cur = poly[i];
    const nxt = poly[(i + 1) % 3];
    const dc = dists[i];
    const dn = dists[(i + 1) % 3];
    const curIn = dc >= 0;
    const nxtIn = dn >= 0;
    if (curIn) out.push(cur);
    if (curIn !== nxtIn) {
      const denom = dc - dn;
      const t = Math.abs(denom) > 1e-9 ? clamp01(dc / denom) : 0.5;
      out.push(lerpVertex(cur, nxt, t));
    }
  }
  if (out.length === 3) return [[out[0], out[1], out[2]]];
  if (out.length === 4) return [[out[0], out[1], out[2]], [out[0], out[2], out[3]]];
  return [];
}

function resolveCameraState(scene, camera, aspect) {
  if (!camera) {
    const ctrl = new OrbitCameraController({ aspect });
    ctrl.frameBounds(scene, 1.3, { aspect });
    return ctrl.getCameraState(aspect);
  }
  if (typeof camera.getCameraState === 'function') {
    return camera.getCameraState(aspect);
  }
  if (camera.viewProjGL && camera.eye) {
    return camera;
  }
  const ctrl = new OrbitCameraController({
    eye: camera.eye,
    target: camera.target ?? [0, 0, 0],
    up: camera.up ?? [0, 1, 0],
    fovY: camera.fovY,
    fovDeg: camera.fovDeg,
    near: camera.near,
    far: camera.far,
    aspect,
  });
  return ctrl.getCameraState(aspect);
}

// --- Software Rasterizer ---

/**
 * Deterministic CPU Software Rasterizer for offline verification & AI spatial inspection.
 * Returns { width, height, rgba, depth, pickIds, normals, idMap, stats }.
 */
export function renderSoftware(scene, camera = null, opts = {}) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const width = Math.max(1, (opts.width ?? 320) | 0);
  const height = Math.max(1, (opts.height ?? 240) | 0);
  const pixelCount = width * height;
  const aspect = width / height;
  const aov = opts.aov ?? 'beauty';
  const time = opts.time ?? 0;

  const { items, idMap, environment: sceneEnv } = extractSceneRenderList(scene);
  const env = opts.environment ? normalizeEnvironment({ ...sceneEnv, ...opts.environment }) : sceneEnv;
  const cam = resolveCameraState(scene, camera, aspect);

  const rgba = new Uint8ClampedArray(pixelCount * 4);
  const hdr = new Float32Array(pixelCount * 3); // Linear HDR accumulation for clean glass blending + tone map
  const depth = new Float32Array(pixelCount);
  const pickIds = new Uint32Array(pixelCount);
  const normals = new Float32Array(pixelCount * 3);

  const far = cam.far ?? 1000;
  const near = cam.near ?? 0.05;
  depth.fill(far);

  // Attach dimensions as non-enumerable metadata for analyzeCoverage convenience
  Object.defineProperty(pickIds, 'width', { value: width, enumerable: false, configurable: true });
  Object.defineProperty(pickIds, 'height', { value: height, enumerable: false, configurable: true });

  // 1. Fill atmospheric sky / background
  const invVP = mat4.invert(cam.viewProjGL);
  const eyeX = cam.eye[0], eyeY = cam.eye[1], eyeZ = cam.eye[2];

  if (aov === 'beauty') {
    for (let y = 0; y < height; y++) {
      const ndcY = 1 - ((y + 0.5) / height) * 2;
      for (let x = 0; x < width; x++) {
        const ndcX = ((x + 0.5) / width) * 2 - 1;
        // Unproject ray to far plane
        const rx = invVP[0] * ndcX + invVP[4] * ndcY + invVP[8] + invVP[12];
        const ry = invVP[1] * ndcX + invVP[5] * ndcY + invVP[9] + invVP[13];
        const rz = invVP[2] * ndcX + invVP[6] * ndcY + invVP[10] + invVP[14];
        const rw = invVP[3] * ndcX + invVP[7] * ndcY + invVP[11] + invVP[15];
        const iw = Math.abs(rw) > 1e-9 ? 1 / rw : 1;
        let dx = rx * iw - eyeX;
        let dy = ry * iw - eyeY;
        let dz = rz * iw - eyeZ;
        const dLen = Math.hypot(dx, dy, dz) || 1;
        dx /= dLen; dy /= dLen; dz /= dLen;

        const sky = evalSkyRadiance(dx, dy, dz, env);
        const idx3 = (y * width + x) * 3;
        hdr[idx3] = sky[0];
        hdr[idx3 + 1] = sky[1];
        hdr[idx3 + 2] = sky[2];
      }
    }
  } else {
    // Clean neutral dark backdrop for AOV inspection modes
    for (let i = 0; i < pixelCount; i++) {
      const i4 = i * 4;
      rgba[i4] = 14;
      rgba[i4 + 1] = 16;
      rgba[i4 + 2] = 22;
      rgba[i4 + 3] = 255;
    }
  }

  // Partition render items into opaque/cutout/water first, then glass/wboit back-to-front
  const opaqueItems = [];
  const transItems = [];
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (it.layer === 'glass' || it.layer === 'wboit' || it.material.transmission > 0.05 || it.material.opacity < 0.98) {
      transItems.push(it);
    } else {
      opaqueItems.push(it);
    }
  }
  // Sort transparent objects back-to-front by world origin distance to camera
  transItems.sort((a, b) => {
    const da = (a.matrix[12] - eyeX) ** 2 + (a.matrix[13] - eyeY) ** 2 + (a.matrix[14] - eyeZ) ** 2;
    const db = (b.matrix[12] - eyeX) ** 2 + (b.matrix[13] - eyeY) ** 2 + (b.matrix[14] - eyeZ) ** 2;
    return db - da;
  });

  const vp = cam.viewProjGL;
  const sunX = env.sunDirection[0], sunY = env.sunDirection[1], sunZ = env.sunDirection[2];
  const sunR = env.sunColor[0] * env.sunIntensity;
  const sunG = env.sunColor[1] * env.sunIntensity;
  const sunB = env.sunColor[2] * env.sunIntensity;

  // Fill bounce light opposite sun
  const fillLen = Math.hypot(-sunX, 0.35, -sunZ) || 1;
  const fillX = -sunX / fillLen, fillY = 0.35 / fillLen, fillZ = -sunZ / fillLen;

  const stats = {
    trianglesSubmitted: 0,
    trianglesCulled: 0,
    trianglesRasterized: 0,
    pixelsShaded: 0,
    renderTimeMs: 0,
  };

  const rasterizeItem = (item, isTransparentPass) => {
    const mesh = item.mesh;
    const pos = mesh.positions;
    const nrm = mesh.normals;
    const uv = mesh.uvs;
    const attr = mesh.attributes;
    const indices = mesh.indices;
    if (!pos || !indices || indices.length < 3) return;

    const m = item.matrix;
    const mvp = mat4.multiply(vp, m);
    const nMat = computeNormalMatrix3(m);
    const mat = item.material;
    const isWater = item.layer === 'water';
    const isGlass = isTransparentPass && (item.layer === 'glass' || mat.transmission > 0.05);
    const doubleSided = opts.backfaceCull === false || mat.doubleSided || isTransparentPass || isWater;
    const pickId = item.pickId;
    const pickRGB = aov === 'pickId' ? pickIdToRGB(pickId) : null;

    const vCount = mesh.vertexCount ?? Math.floor(pos.length / 3);
    // Pre-transform vertices once per mesh item for speed
    const tv = new Array(vCount);
    const m0 = m[0], m1 = m[1], m2 = m[2];
    const m4 = m[4], m5 = m[5], m6 = m[6];
    const m8 = m[8], m9 = m[9], m10 = m[10];
    const m12 = m[12], m13 = m[13], m14 = m[14];

    const v00 = mvp[0], v01 = mvp[1], v02 = mvp[2], v03 = mvp[3];
    const v10 = mvp[4], v11 = mvp[5], v12 = mvp[6], v13 = mvp[7];
    const v20 = mvp[8], v21 = mvp[9], v22 = mvp[10], v23 = mvp[11];
    const v30 = mvp[12], v31 = mvp[13], v32 = mvp[14], v33 = mvp[15];

    const nm0 = nMat[0], nm1 = nMat[1], nm2 = nMat[2];
    const nm3 = nMat[3], nm4 = nMat[4], nm5 = nMat[5];
    const nm6 = nMat[6], nm7 = nMat[7], nm8 = nMat[8];

    const windS = env.windStrength * (item.bend ?? 1.0);
    const windPhaseBase = (item.seed ?? 0) * 1.37 + time * 2.1;

    for (let i = 0; i < vCount; i++) {
      const i3 = i * 3;
      const px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2];
      let wx = m0 * px + m4 * py + m8 * pz + m12;
      let wy = m1 * px + m5 * py + m9 * pz + m13;
      let wz = m2 * px + m6 * py + m10 * pz + m14;

      const i4 = i * 4;
      const curv = attr ? attr[i4] : 0;
      const cav = attr ? attr[i4 + 1] : 1;
      const wind = attr ? attr[i4 + 2] : 0;
      const thick = attr ? attr[i4 + 3] : mat.thickness;

      let cx, cy, cz, cw;
      if (wind > 1e-4 && windS > 1e-4 && time !== 0) {
        const sway = Math.sin(windPhaseBase + wx * 0.8 + wz * 0.6) * wind * windS * 0.25;
        wx += env.windDir[0] * sway;
        wz += env.windDir[2] * sway;
        cx = vp[0] * wx + vp[4] * wy + vp[8] * wz + vp[12];
        cy = vp[1] * wx + vp[5] * wy + vp[9] * wz + vp[13];
        cz = vp[2] * wx + vp[6] * wy + vp[10] * wz + vp[14];
        cw = vp[3] * wx + vp[7] * wy + vp[11] * wz + vp[15];
      } else {
        cx = v00 * px + v10 * py + v20 * pz + v30;
        cy = v01 * px + v11 * py + v21 * pz + v31;
        cz = v02 * px + v12 * py + v22 * pz + v32;
        cw = v03 * px + v13 * py + v23 * pz + v33;
      }

      const lnx = nrm ? nrm[i3] : 0;
      const lny = nrm ? nrm[i3 + 1] : 1;
      const lnz = nrm ? nrm[i3 + 2] : 0;
      let wnx = nm0 * lnx + nm1 * lny + nm2 * lnz;
      let wny = nm3 * lnx + nm4 * lny + nm5 * lnz;
      let wnz = nm6 * lnx + nm7 * lny + nm8 * lnz;
      const nl = Math.hypot(wnx, wny, wnz) || 1;
      wnx /= nl; wny /= nl; wnz /= nl;

      tv[i] = {
        cx, cy, cz, cw,
        wx, wy, wz,
        nx: wnx, ny: wny, nz: wnz,
        u: uv ? uv[i * 2] : 0,
        v: uv ? uv[i * 2 + 1] : 0,
        curv, cav, wind, thick,
      };
    }

    const triCount = Math.floor((mesh.indexCount ?? indices.length) / 3);
    for (let t = 0; t < triCount; t++) {
      stats.trianglesSubmitted++;
      const a = tv[indices[t * 3]];
      const b = tv[indices[t * 3 + 1]];
      const c = tv[indices[t * 3 + 2]];
      if (!a || !b || !c) continue;

      // Fast frustum reject in clip space (all 3 outside same plane)
      if ((a.cx < -a.cw && b.cx < -b.cw && c.cx < -c.cw) ||
          (a.cx > a.cw && b.cx > b.cw && c.cx > c.cw) ||
          (a.cy < -a.cw && b.cy < -b.cw && c.cy < -c.cw) ||
          (a.cy > a.cw && b.cy > b.cw && c.cy > c.cw) ||
          (a.cz > a.cw && b.cz > b.cw && c.cz > c.cw) ||
          (a.cz < -a.cw && b.cz < -b.cw && c.cz < -c.cw)) {
        stats.trianglesCulled++;
        continue;
      }

      const clipped = clipTriangleNear(a, b, c);
      for (let ct = 0; ct < clipped.length; ct++) {
        let p0 = clipped[ct][0];
        let p1 = clipped[ct][1];
        let p2 = clipped[ct][2];

        const iw0 = 1 / Math.max(1e-6, p0.cw);
        const iw1 = 1 / Math.max(1e-6, p1.cw);
        const iw2 = 1 / Math.max(1e-6, p2.cw);

        let x0 = (p0.cx * iw0 * 0.5 + 0.5) * width;
        let y0 = (0.5 - p0.cy * iw0 * 0.5) * height;
        let x1 = (p1.cx * iw1 * 0.5 + 0.5) * width;
        let y1 = (0.5 - p1.cy * iw1 * 0.5) * height;
        let x2 = (p2.cx * iw2 * 0.5 + 0.5) * width;
        let y2 = (0.5 - p2.cy * iw2 * 0.5) * height;

        // Signed 2x area in Y-down screen space: front-facing CCW has area < 0
        let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (Math.abs(area) < 1e-5) {
          stats.trianglesCulled++;
          continue;
        }
        let flipped = false;
        if (area > 0) {
          if (!doubleSided) {
            stats.trianglesCulled++;
            continue;
          }
          // Swap p1 and p2 so edge equations always have area < 0
          const tp = p1; p1 = p2; p2 = tp;
          const tx = x1; x1 = x2; x2 = tx;
          const ty = y1; y1 = y2; y2 = ty;
          area = -area;
          flipped = true;
        }

        const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
        const maxX = Math.min(width - 1, Math.ceil(Math.max(x0, x1, x2)) - 1);
        const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
        const maxY = Math.min(height - 1, Math.ceil(Math.max(y0, y1, y2)) - 1);
        if (minX > maxX || minY > maxY) {
          stats.trianglesCulled++;
          continue;
        }

        stats.trianglesRasterized++;
        const invArea = 1 / area;
        const _iw0 = 1 / Math.max(1e-6, p0.cw);
        const _iw1 = 1 / Math.max(1e-6, p1.cw);
        const _iw2 = 1 / Math.max(1e-6, p2.cw);

        // Edge equation increments: E(x, y) = (bx - ax)*(y - ay) - (by - ay)*(x - ax)
        const e0dx = -(y2 - y1), e0dy = (x2 - x1);
        const e1dx = -(y0 - y2), e1dy = (x0 - x2);
        const e2dx = -(y1 - y0), e2dy = (x1 - x0);

        const startX = minX + 0.5;
        const startY = minY + 0.5;
        let rowW0 = (x2 - x1) * (startY - y1) - (y2 - y1) * (startX - x1);
        let rowW1 = (x0 - x2) * (startY - y2) - (y0 - y2) * (startX - x2);
        let rowW2 = (x1 - x0) * (startY - y0) - (y1 - y0) * (startX - x0);

        const normalSign = flipped ? -1 : 1;

        for (let py = minY; py <= maxY; py++) {
          let w0 = rowW0;
          let w1 = rowW1;
          let w2 = rowW2;
          let pixIdx = py * width + minX;

          for (let px = minX; px <= maxX; px++, pixIdx++) {
            if (w0 <= 0 && w1 <= 0 && w2 <= 0) {
              const b0 = w0 * invArea;
              const b1 = w1 * invArea;
              const b2 = 1 - b0 - b1;

              const iw = b0 * _iw0 + b1 * _iw1 + b2 * _iw2;
              const zLin = 1 / Math.max(1e-6, iw);

              if (zLin >= near && zLin < depth[pixIdx]) {
                stats.pixelsShaded++;
                const pb0 = b0 * _iw0 * zLin;
                const pb1 = b1 * _iw1 * zLin;
                const pb2 = b2 * _iw2 * zLin;

                let nx = (pb0 * p0.nx + pb1 * p1.nx + pb2 * p2.nx) * normalSign;
                let ny = (pb0 * p0.ny + pb1 * p1.ny + pb2 * p2.ny) * normalSign;
                let nz = (pb0 * p0.nz + pb1 * p1.nz + pb2 * p2.nz) * normalSign;
                const wx = pb0 * p0.wx + pb1 * p1.wx + pb2 * p2.wx;
                const wy = pb0 * p0.wy + pb1 * p1.wy + pb2 * p2.wy;
                const wz = pb0 * p0.wz + pb1 * p1.wz + pb2 * p2.wz;

                if (isWater) {
                  // Subtle analytical multi-wave Gerstner ripple perturbation
                  const g1 = Math.cos(wx * 2.4 + wz * 1.1 + time * 1.9) * 0.055;
                  const g2 = Math.cos(wx * -1.7 + wz * 3.1 + time * 2.5) * 0.04;
                  const g3 = Math.cos(wx * 4.8 + wz * -3.5 + time * 3.2) * 0.02;
                  nx += g1 - g2 + g3;
                  nz += g1 * 0.6 + g2 * 1.1 - g3;
                }

                const nLen = Math.hypot(nx, ny, nz) || 1;
                nx /= nLen; ny /= nLen; nz /= nLen;

                const curv = pb0 * p0.curv + pb1 * p1.curv + pb2 * p2.curv;
                const cav = clamp01(pb0 * p0.cav + pb1 * p1.cav + pb2 * p2.cav);
                const thick = Math.max(0.05, pb0 * p0.thick + pb1 * p1.thick + pb2 * p2.thick);

                // Write depth, pickId, normal (glass updates pickId & normal on nearest hit so AI sees it!)
                if (!isTransparentPass) {
                  depth[pixIdx] = zLin;
                }
                pickIds[pixIdx] = pickId;
                const nOff = pixIdx * 3;
                normals[nOff] = nx;
                normals[nOff + 1] = ny;
                normals[nOff + 2] = nz;

                if (aov === 'beauty') {
                  // View direction (surface -> eye)
                  let vx = eyeX - wx, vy = eyeY - wy, vz = eyeZ - wz;
                  const vLen = Math.hypot(vx, vy, vz) || 1;
                  vx /= vLen; vy /= vLen; vz /= vLen;

                  const nDotV = Math.max(0.001, nx * vx + ny * vy + nz * vz);
                  const nDotL = Math.max(0, nx * sunX + ny * sunY + nz * sunZ);
                  const nDotFill = Math.max(0, nx * fillX + ny * fillY + nz * fillZ);

                  // Reflection vector R = 2*(N.V)*N - V
                  const rx = 2 * nDotV * nx - vx;
                  const ry = 2 * nDotV * ny - vy;
                  const rz = 2 * nDotV * nz - vz;
                  const envRefl = evalSkyRadiance(rx, ry, rz, env);

                  // Curvature edge-wear + cavity AO
                  const edgeFactor = clamp01(curv * 1.4) * mat.curvatureWear;
                  const cavityAO = 1 - (1 - cav) * mat.cavityDarkening * mat.aoStrength;

                  const baseR = mat.albedo[0] + (mat.edgeColor[0] - mat.albedo[0]) * edgeFactor;
                  const baseG = mat.albedo[1] + (mat.edgeColor[1] - mat.albedo[1]) * edgeFactor;
                  const baseB = mat.albedo[2] + (mat.edgeColor[2] - mat.albedo[2]) * edgeFactor;

                  const rough = clamp(mat.roughness - edgeFactor * 0.12, 0.04, 1.0);
                  const metal = mat.metallic;

                  // Half vector H = normalize(L + V)
                  let hx = sunX + vx, hy = sunY + vy, hz = sunZ + vz;
                  const hLen = Math.hypot(hx, hy, hz) || 1;
                  hx /= hLen; hy /= hLen; hz /= hLen;
                  const nDotH = Math.max(0, nx * hx + ny * hy + nz * hz);
                  const vDotH = Math.max(0, vx * hx + vy * hy + vz * hz);

                  // GGX NDF + Schlick Fresnel
                  const a2 = Math.pow(rough * rough, 2);
                  const denomD = nDotH * nDotH * (a2 - 1) + 1;
                  const D = a2 / (Math.PI * denomD * denomD + 1e-6);
                  const k = ((rough + 1) * (rough + 1)) * 0.125;
                  const G = (nDotV / (nDotV * (1 - k) + k)) * (nDotL / (nDotL * (1 - k) + k));
                  const f0Base = Math.pow((mat.ior - 1) / (mat.ior + 1), 2);
                  const f0R = f0Base * (1 - metal) + baseR * metal;
                  const f0G = f0Base * (1 - metal) + baseG * metal;
                  const f0B = f0Base * (1 - metal) + baseB * metal;

                  const fresH = Math.pow(1 - vDotH, 5);
                  const fresV = Math.pow(1 - nDotV, 5);
                  const specScale = (D * G) / (4 * nDotV * nDotL + 0.001);

                  const specR = (f0R + (1 - f0R) * fresH) * specScale * nDotL * sunR;
                  const specG = (f0G + (1 - f0G) * fresH) * specScale * nDotL * sunG;
                  const specB = (f0B + (1 - f0B) * fresH) * specScale * nDotL * sunB;

                  // Clearcoat specular lobe
                  let coatR = 0, coatG = 0, coatB = 0;
                  if (mat.clearcoat > 0.01) {
                    const ca2 = Math.pow(Math.max(0.04, mat.clearcoatRoughness) ** 2, 2);
                    const cDen = nDotH * nDotH * (ca2 - 1) + 1;
                    const cD = ca2 / (Math.PI * cDen * cDen + 1e-6);
                    const cF = 0.04 + 0.96 * fresH;
                    const cVal = mat.clearcoat * cD * cF * 0.25 * nDotL;
                    coatR = cVal * sunR; coatG = cVal * sunG; coatB = cVal * sunB;
                  }

                  let outR, outG, outB;
                  if (isGlass) {
                    // Optical glass: Beer-Lambert absorption tint over existing HDR backdrop + Fresnel reflection
                    const bgR = hdr[nOff], bgG = hdr[nOff + 1], bgB = hdr[nOff + 2];
                    const absorb = Math.exp(-thick * 0.65);
                    const tintR = mat.attenuationColor[0] * (1 - absorb) + absorb;
                    const tintG = mat.attenuationColor[1] * (1 - absorb) + absorb;
                    const tintB = mat.attenuationColor[2] * (1 - absorb) + absorb;

                    const F = clamp01(f0Base + (1 - f0Base) * fresV + 0.06);
                    const refrR = bgR * tintR;
                    const refrG = bgG * tintG;
                    const refrB = bgB * tintB;

                    outR = refrR * (1 - F) + (envRefl[0] * 1.15 + specR + coatR) * F + specR * 0.45 + edgeFactor * 0.12;
                    outG = refrG * (1 - F) + (envRefl[1] * 1.15 + specG + coatG) * F + specG * 0.45 + edgeFactor * 0.14;
                    outB = refrB * (1 - F) + (envRefl[2] * 1.15 + specB + coatB) * F + specB * 0.45 + edgeFactor * 0.16;
                  } else {
                    // Hemisphere ambient + diffuse + environment specular + subsurface + water Fresnel
                    const hemiT = ny * 0.5 + 0.5;
                    const ambR = (env.groundColor[0] + (env.skyHorizon[0] - env.groundColor[0]) * hemiT) * env.ambientIntensity * cavityAO;
                    const ambG = (env.groundColor[1] + (env.skyHorizon[1] - env.groundColor[1]) * hemiT) * env.ambientIntensity * cavityAO;
                    const ambB = (env.groundColor[2] + (env.skyHorizon[2] - env.groundColor[2]) * hemiT) * env.ambientIntensity * cavityAO;

                    const kd = (1 - metal) / Math.PI;
                    const diffTerm = nDotL + nDotFill * 0.18;
                    const envSpecFactor = (1 - rough * 0.78) * cavityAO;
                    const envFR = (f0R + (Math.max(1 - rough, f0R) - f0R) * fresV) * envSpecFactor;
                    const envFG = (f0G + (Math.max(1 - rough, f0G) - f0G) * fresV) * envSpecFactor;
                    const envFB = (f0B + (Math.max(1 - rough, f0B) - f0B) * fresV) * envSpecFactor;

                    // Subtle curvature edge rim highlight
                    const edgeSheen = edgeFactor * (0.15 + 0.35 * fresV) * cavityAO;

                    // Subsurface back-scatter (foliage/wax)
                    const sss = mat.subsurface > 0.01
                      ? mat.subsurface * Math.pow(clamp01(-(vx * sunX + vy * sunY + vz * sunZ) * 0.5 + 0.5), 3) * 0.45
                      : 0;

                    outR = baseR * (kd * (nDotL * sunR + nDotFill * env.skyHorizon[0] * 0.45) + ambR * (1 - metal) + sss * sunR)
                         + specR + coatR + envRefl[0] * envFR + mat.emissive[0] + edgeSheen * mat.edgeColor[0];
                    outG = baseG * (kd * (nDotL * sunG + nDotFill * env.skyHorizon[1] * 0.45) + ambG * (1 - metal) + sss * sunG)
                         + specG + coatG + envRefl[1] * envFG + mat.emissive[1] + edgeSheen * mat.edgeColor[1];
                    outB = baseB * (kd * (nDotL * sunB + nDotFill * env.skyHorizon[2] * 0.45) + ambB * (1 - metal) + sss * sunB)
                         + specB + coatB + envRefl[2] * envFB + mat.emissive[2] + edgeSheen * mat.edgeColor[2];

                    if (isWater) {
                      const wf = clamp01(0.02 + 0.98 * fresV);
                      const deepR = baseR * 0.35, deepG = baseG * 0.55, deepB = baseB * 0.65;
                      outR = deepR * (1 - wf) + envRefl[0] * wf + specR * 1.2;
                      outG = deepG * (1 - wf) + envRefl[1] * wf + specG * 1.2;
                      outB = deepB * (1 - wf) + envRefl[2] * wf + specB * 1.2;
                    }

                    // Alpha blend for non-glass translucent layers (wboit / semi-transparent)
                    if (isTransparentPass && mat.opacity < 0.99) {
                      const a = mat.opacity;
                      outR = hdr[nOff] * (1 - a) + outR * a;
                      outG = hdr[nOff + 1] * (1 - a) + outG * a;
                      outB = hdr[nOff + 2] * (1 - a) + outB * a;
                    }
                  }

                  // Exponential distance atmospheric fog
                  if (env.fogDensity > 0) {
                    const fog = 1 - Math.exp(-env.fogDensity * zLin);
                    outR = outR + (env.fogColor[0] - outR) * fog;
                    outG = outG + (env.fogColor[1] - outG) * fog;
                    outB = outB + (env.fogColor[2] - outB) * fog;
                  }

                  hdr[nOff] = outR;
                  hdr[nOff + 1] = outG;
                  hdr[nOff + 2] = outB;
                } else {
                  // Diagnostic AOV buffer output
                  const i4 = pixIdx * 4;
                  if (aov === 'albedo') {
                    rgba[i4] = linearToSRGBByte(mat.albedo[0]);
                    rgba[i4 + 1] = linearToSRGBByte(mat.albedo[1]);
                    rgba[i4 + 2] = linearToSRGBByte(mat.albedo[2]);
                    rgba[i4 + 3] = 255;
                  } else if (aov === 'normal') {
                    rgba[i4] = Math.round((nx * 0.5 + 0.5) * 255);
                    rgba[i4 + 1] = Math.round((ny * 0.5 + 0.5) * 255);
                    rgba[i4 + 2] = Math.round((nz * 0.5 + 0.5) * 255);
                    rgba[i4 + 3] = 255;
                  } else if (aov === 'roughness') {
                    const rByte = Math.round(mat.roughness * 255);
                    rgba[i4] = rByte; rgba[i4 + 1] = rByte; rgba[i4 + 2] = rByte; rgba[i4 + 3] = 255;
                  } else if (aov === 'curvature') {
                    const cByte = Math.round(clamp01(curv) * 255);
                    rgba[i4] = cByte; rgba[i4 + 1] = cByte; rgba[i4 + 2] = cByte; rgba[i4 + 3] = 255;
                  } else if (aov === 'cavity') {
                    const cByte = Math.round(cav * 255);
                    rgba[i4] = cByte; rgba[i4 + 1] = cByte; rgba[i4 + 2] = cByte; rgba[i4 + 3] = 255;
                  } else if (aov === 'depth') {
                    const dNorm = clamp01(1 - Math.log(1 + Math.max(0, zLin - near)) / Math.log(1 + Math.max(1, far - near)));
                    const dByte = Math.round(dNorm * 255);
                    rgba[i4] = dByte; rgba[i4 + 1] = dByte; rgba[i4 + 2] = dByte; rgba[i4 + 3] = 255;
                  } else if (aov === 'pickId') {
                    rgba[i4] = pickRGB[0];
                    rgba[i4 + 1] = pickRGB[1];
                    rgba[i4 + 2] = pickRGB[2];
                    rgba[i4 + 3] = 255;
                  }
                }
              }
            }
            w0 += e0dx;
            w1 += e1dx;
            w2 += e2dx;
          }
          rowW0 += e0dy;
          rowW1 += e1dy;
          rowW2 += e2dy;
        }
      }
    }
  };

  for (let i = 0; i < opaqueItems.length; i++) rasterizeItem(opaqueItems[i], false);
  for (let i = 0; i < transItems.length; i++) rasterizeItem(transItems[i], true);

  // Final AgX tone mapping + sRGB encode for beauty AOV
  if (aov === 'beauty') {
    const exp = env.exposure;
    for (let i = 0; i < pixelCount; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      const [tr, tg, tb] = toneMapAgX(hdr[i3] * exp, hdr[i3 + 1] * exp, hdr[i3 + 2] * exp);
      rgba[i4] = linearToSRGBByte(tr);
      rgba[i4 + 1] = linearToSRGBByte(tg);
      rgba[i4 + 2] = linearToSRGBByte(tb);
      rgba[i4 + 3] = 255;
    }
  }

  stats.renderTimeMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

  return {
    width,
    height,
    rgba,
    depth,
    pickIds,
    normals,
    idMap,
    camera: cam,
    stats,
  };
}

// --- Semantic Coverage Analyzer ---

/**
 * Compute exact viewport pixel coverage % per named semantic object,
 * including occlusion, tiny-object detection, and edge-clipping diagnostics.
 */
export function analyzeCoverage(pickIds, idMap = null, opts = {}) {
  const totalPixels = pickIds?.length ?? 0;
  const width = opts.width ?? pickIds?.width ?? null;
  const height = opts.height ?? pickIds?.height ?? (width ? Math.floor(totalPixels / width) : null);

  // Normalize idMap into Map<pickId, semanticId>
  const known = new Map();
  if (idMap instanceof Map) {
    for (const [k, v] of idMap.entries()) {
      const pid = Number(k) >>> 0;
      const label = typeof v === 'string' ? v : (v?.id ?? v?.name ?? `id_${pid}`);
      known.set(pid, label);
    }
  } else if (Array.isArray(idMap)) {
    for (let i = 0; i < idMap.length; i++) {
      const o = idMap[i];
      if (!o) continue;
      const label = String(o.id ?? o.name ?? `obj_${i}`);
      const pid = (o.pickId >>> 0) || stablePickId(label);
      known.set(pid, label);
    }
  } else if (idMap && typeof idMap === 'object') {
    if (Array.isArray(idMap.objects) || Array.isArray(idMap.nodes)) {
      const list = idMap.objects ?? idMap.nodes;
      for (let i = 0; i < list.length; i++) {
        const o = list[i];
        if (!o) continue;
        const label = String(o.id ?? o.name ?? `obj_${i}`);
        const pid = (o.pickId >>> 0) || stablePickId(label);
        known.set(pid, label);
      }
    } else {
      for (const [k, v] of Object.entries(idMap)) {
        const pid = Number(k) >>> 0;
        const label = typeof v === 'string' ? v : (v?.id ?? v?.name ?? `id_${pid}`);
        known.set(pid, label);
      }
    }
  }

  const counts = new Map();
  const bboxes = width && height ? new Map() : null;
  let backgroundPixels = 0;

  if (bboxes) {
    for (let y = 0; y < height; y++) {
      const rowOff = y * width;
      for (let x = 0; x < width; x++) {
        const pid = pickIds[rowOff + x];
        if (pid === 0) {
          backgroundPixels++;
          continue;
        }
        counts.set(pid, (counts.get(pid) ?? 0) + 1);
        let bb = bboxes.get(pid);
        if (!bb) {
          bboxes.set(pid, { minX: x, minY: y, maxX: x, maxY: y });
        } else {
          if (x < bb.minX) bb.minX = x;
          if (x > bb.maxX) bb.maxX = x;
          if (y < bb.minY) bb.minY = y;
          if (y > bb.maxY) bb.maxY = y;
        }
      }
    }
  } else {
    for (let i = 0; i < totalPixels; i++) {
      const pid = pickIds[i];
      if (pid === 0) {
        backgroundPixels++;
      } else {
        counts.set(pid, (counts.get(pid) ?? 0) + 1);
      }
    }
  }

  // Merge all known pickIds and observed pickIds
  const allPickIds = new Set([...known.keys(), ...counts.keys()]);
  const objects = [];
  const byId = {};

  for (const pid of allPickIds) {
    const id = known.get(pid) ?? `pick_${pid}`;
    const pixels = counts.get(pid) ?? 0;
    const coverage = totalPixels > 0 ? pixels / totalPixels : 0;
    const percent = Number((coverage * 100).toFixed(4));
    const bb = bboxes ? bboxes.get(pid) ?? null : null;
    const clippedEdges = [];
    if (bb && width && height) {
      if (bb.minX === 0) clippedEdges.push('left');
      if (bb.maxX === width - 1) clippedEdges.push('right');
      if (bb.minY === 0) clippedEdges.push('top');
      if (bb.maxY === height - 1) clippedEdges.push('bottom');
    }
    const entry = {
      id,
      pickId: pid,
      pixels,
      percent,
      coverage,
      occluded: pixels === 0,
      tiny: pixels > 0 && percent < 0.5,
      clipped: clippedEdges.length > 0,
      clippedEdges,
      bounds: bb
        ? {
            minX: bb.minX,
            minY: bb.minY,
            maxX: bb.maxX,
            maxY: bb.maxY,
            width: bb.maxX - bb.minX + 1,
            height: bb.maxY - bb.minY + 1,
          }
        : null,
    };
    objects.push(entry);
    byId[id] = entry;
  }

  objects.sort((a, b) => b.pixels - a.pixels || a.id.localeCompare(b.id));
  const coveredPixels = totalPixels - backgroundPixels;

  return {
    totalPixels,
    coveredPixels,
    backgroundPixels,
    sceneCoveragePercent: totalPixels > 0 ? Number(((coveredPixels / totalPixels) * 100).toFixed(4)) : 0,
    backgroundPercent: totalPixels > 0 ? Number(((backgroundPixels / totalPixels) * 100).toFixed(4)) : 100,
    objects,
    byId,
  };
}

// --- Zero-Dependency PNG Encoder (Node zlib.deflateSync + RFC 1950/1951 Stored-Block Fallback) ---

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(bytes) {
  let s1 = 1;
  let s2 = 0;
  const MOD = 65521;
  let i = 0;
  const len = bytes.length;
  // Process in 5552-byte chunks to avoid uint32 overflow before modulo
  while (i < len) {
    const end = Math.min(len, i + 5552);
    for (; i < end; i++) {
      s1 += bytes[i];
      s2 += s1;
    }
    s1 %= MOD;
    s2 %= MOD;
  }
  return ((s2 << 16) | s1) >>> 0;
}

function deflateStoredZlib(raw) {
  const MAX_BLOCK = 65535;
  const numBlocks = Math.max(1, Math.ceil(raw.length / MAX_BLOCK));
  const out = new Uint8Array(2 + raw.length + numBlocks * 5 + 4);
  // Zlib header (CMF=0x78 deflate 32K, FLG=0x01 -> check bits valid)
  out[0] = 0x78;
  out[1] = 0x01;
  let dst = 2;
  let src = 0;

  for (let b = 0; b < numBlocks; b++) {
    const remaining = raw.length - src;
    const blockLen = Math.min(MAX_BLOCK, remaining);
    const isFinal = b === numBlocks - 1;
    const nlen = (~blockLen) & 0xffff;

    out[dst++] = isFinal ? 0x01 : 0x00;
    out[dst++] = blockLen & 0xff;
    out[dst++] = (blockLen >>> 8) & 0xff;
    out[dst++] = nlen & 0xff;
    out[dst++] = (nlen >>> 8) & 0xff;
    if (blockLen > 0) {
      out.set(raw.subarray(src, src + blockLen), dst);
      dst += blockLen;
      src += blockLen;
    }
  }

  const checksum = adler32(raw);
  out[dst++] = (checksum >>> 24) & 0xff;
  out[dst++] = (checksum >>> 16) & 0xff;
  out[dst++] = (checksum >>> 8) & 0xff;
  out[dst++] = checksum & 0xff;
  return out;
}

function getNodeDeflateSync() {
  try {
    if (typeof process !== 'undefined' && typeof process.getBuiltinModule === 'function') {
      const mod = process.getBuiltinModule('node:' + 'zlib');
      if (mod && typeof mod.deflateSync === 'function') return mod.deflateSync;
    }
  } catch {
    // Browser or non-Node runtime
  }
  return null;
}

function makePngChunk(typeStr, data) {
  const len = data.length;
  const chunk = new Uint8Array(12 + len);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, len, false);
  chunk[4] = typeStr.charCodeAt(0);
  chunk[5] = typeStr.charCodeAt(1);
  chunk[6] = typeStr.charCodeAt(2);
  chunk[7] = typeStr.charCodeAt(3);
  if (len > 0) chunk.set(data, 8);
  const crc = crc32(chunk.subarray(4, 8 + len));
  view.setUint32(8 + len, crc, false);
  return chunk;
}

/**
 * Minimal zero-dependency RGBA PNG encoder -> Uint8Array.
 * Uses Node's `zlib.deflateSync` when available, else RFC 1950/1951 uncompressed deflate fallback.
 */
export function encodePNG(rgba, width, height) {
  const w = width | 0;
  const h = height | 0;
  if (w <= 0 || h <= 0) throw new Error(`Invalid PNG dimensions: ${width}x${height}`);
  const rowBytes = w * 4;
  if (rgba.length < rowBytes * h) {
    throw new Error(`RGBA buffer too small: expected ${rowBytes * h}, got ${rgba.length}`);
  }

  // Build filtered scanlines (filter type 0 = None)
  const raw = new Uint8Array(h * (1 + rowBytes));
  for (let y = 0; y < h; y++) {
    const dst = y * (1 + rowBytes);
    const src = y * rowBytes;
    raw[dst] = 0;
    raw.set(
      rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray
        ? rgba.subarray(src, src + rowBytes)
        : rgba.slice(src, src + rowBytes),
      dst + 1
    );
  }

  const nodeDeflate = getNodeDeflateSync();
  let compressed;
  if (nodeDeflate) {
    const buf = nodeDeflate(raw, { level: 6 });
    compressed = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  } else {
    compressed = deflateStoredZlib(raw);
  }

  // IHDR chunk (13 bytes)
  const ihdrData = new Uint8Array(13);
  const ihdrView = new DataView(ihdrData.buffer);
  ihdrView.setUint32(0, w, false);
  ihdrView.setUint32(4, h, false);
  ihdrData[8] = 8; // bit depth
  ihdrData[9] = 6; // color type: RGBA
  ihdrData[10] = 0; // compression: deflate
  ihdrData[11] = 0; // filter: adaptive
  ihdrData[12] = 0; // interlace: none

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = makePngChunk('IHDR', ihdrData);
  const idat = makePngChunk('IDAT', compressed);
  const iend = makePngChunk('IEND', new Uint8Array(0));

  const png = new Uint8Array(sig.length + ihdr.length + idat.length + iend.length);
  let off = 0;
  png.set(sig, off); off += sig.length;
  png.set(ihdr, off); off += ihdr.length;
  png.set(idat, off); off += idat.length;
  png.set(iend, off);
  return png;
}
