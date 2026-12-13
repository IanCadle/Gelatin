// @gelatin/engine/agent/linter — Automatic Physical, Spatial & Optical Linter for Gelatin 4.
// Inspects runtime scenes AND 4-layer gelatin.ir.v1 documents for schema/generator validity,
// floating/ungrounded/sunk solids, triangle-confirmed OBB interpenetration, pin clearance,
// inverted winding, bad normals/indices/scales, out-of-range PBR materials, camera framing,
// lighting sanity, and unbaked static fields.

import {
  mat4,
  computeBounds,
  transformBounds,
  stablePickId,
  sourceTag as makeSourceTag,
} from '../core/index.mjs';
import {
  computeNodeOBB,
  testObbOverlap,
  testObbPinClearance,
} from '../constraints/index.mjs';
import { analyzeFieldGraph, srgbToLinear } from '../field/index.mjs';
import {
  bevelBox,
  sphere,
  cylinder,
  torus,
  plane,
  lathe,
  extrude2D,
  loftSpline,
  tubeSpline,
  involuteGear,
  sdfMesh,
  terrainMesh,
  text3D,
  raw as rawMesh,
} from '../geom/index.mjs';
import { IR_SCHEMA, createIR, evaluateIR } from '../ir/index.mjs';
import { renderSoftware, analyzeCoverage } from '../viewer/index.mjs';

const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;
const VALID_CONSTRAINT_KINDS = new Set([
  'on', 'against', 'span', 'ground', 'facing', 'align',
  'clearance', 'avoid', 'coaxial', 'tangent', 'gearRatio', 'revolute',
]);

const DEFAULT_BUDGETS = Object.freeze({
  maxParts: 512,
  maxTriangles: 2_000_000,
  minDielectricLuminance: 0.008,
  maxDielectricLuminance: 0.95,
  minMetalLuminance: 0.008,
  hoistThreshold: 20,
});

// Strict DoS / resource caps for untrusted IR & MCP requests (TOOL-8)
export const GENERATOR_LIMITS = Object.freeze({
  maxSegments: 256,
  maxMinorSegments: 128,
  maxSubdivisions: 8,
  maxTeeth: 2048,
  maxSpokes: 64,
  maxToothSteps: 8,
  maxSdfResolution: 64,
  maxTerrainSide: 257,
  maxSplinePoints: 2048,
  maxLoftRings: 256,
  maxProfilePoints: 512,
  maxTextLength: 256,
  maxRawFloats: 1_500_000,
});

export const CANONICAL_GENERATORS = Object.freeze([
  'bevelBox', 'sphere', 'cylinder', 'torus', 'plane', 'raw',
  'lathe', 'extrude2D', 'loftSpline', 'tubeSpline', 'involuteGear',
  'sdfMesh', 'terrainMesh', 'text3D',
]);

const GENERATOR_ALIASES = Object.freeze({
  bevelbox: 'bevelBox',
  box: 'bevelBox',
  primitive: 'bevelBox',
  sphere: 'sphere',
  dome: 'sphere',
  cylinder: 'cylinder',
  pillar: 'cylinder',
  column: 'cylinder',
  lantern: 'cylinder',
  post: 'cylinder',
  drum: 'cylinder',
  cone: 'cylinder',
  torus: 'torus',
  ring: 'torus',
  plane: 'plane',
  water: 'plane',
  ground: 'plane',
  floor: 'plane',
  lathe: 'lathe',
  extrude2d: 'extrude2D',
  loftspline: 'loftSpline',
  tubespline: 'tubeSpline',
  involutegear: 'involuteGear',
  gear: 'involuteGear',
  sdfmesh: 'sdfMesh',
  sdf: 'sdfMesh',
  terrainmesh: 'terrainMesh',
  terrain: 'terrainMesh',
  text3d: 'text3D',
  text: 'text3D',
  raw: 'raw',
});

const COMMON_TRANSFORM_PARAM_KEYS = ['pos', 'rot', 'scale'];

const GENERATOR_PARAM_SPECS = Object.freeze({
  bevelBox: {
    keys: new Set(['width', 'w', 'height', 'h', 'thickness', 'deckThickness', 'length', 'depth', 'd', 'size', 'bevel', 'bevelSegs', 'lateralShift', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['width', 'w', 'height', 'h', 'thickness', 'deckThickness', 'length', 'depth', 'd']),
    nonNegative: new Set(['bevel']),
    caps: { bevelSegs: [0, GENERATOR_LIMITS.maxSubdivisions] },
    finiteNum: new Set(['lateralShift']),
  },
  sphere: {
    keys: new Set(['radius', 'r', 'widthSegs', 'heightSegs', 'segments', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['radius', 'r']),
    nonNegative: new Set(),
    caps: {
      widthSegs: [3, GENERATOR_LIMITS.maxSegments],
      heightSegs: [2, GENERATOR_LIMITS.maxSegments],
      segments: [3, GENERATOR_LIMITS.maxSegments],
    },
    finiteNum: new Set(),
  },
  cylinder: {
    keys: new Set(['rTop', 'radiusTop', 'rBot', 'radiusBottom', 'radius', 'r', 'height', 'h', 'segs', 'segments', 'radialSegs', 'bevel', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['radius', 'r', 'height', 'h']),
    nonNegative: new Set(['rTop', 'radiusTop', 'rBot', 'radiusBottom', 'bevel']),
    caps: {
      segs: [3, GENERATOR_LIMITS.maxSegments],
      segments: [3, GENERATOR_LIMITS.maxSegments],
      radialSegs: [3, GENERATOR_LIMITS.maxSegments],
    },
    finiteNum: new Set(),
  },
  torus: {
    keys: new Set(['majorR', 'radius', 'minorR', 'tube', 'majorSegs', 'minorSegs', 'segments', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['majorR', 'radius', 'minorR', 'tube']),
    nonNegative: new Set(),
    caps: {
      majorSegs: [3, GENERATOR_LIMITS.maxSegments],
      segments: [3, GENERATOR_LIMITS.maxSegments],
      minorSegs: [3, GENERATOR_LIMITS.maxMinorSegments],
    },
    finiteNum: new Set(),
  },
  plane: {
    keys: new Set(['width', 'w', 'depth', 'length', 'd', 'size', 'segX', 'segZ', 'segmentsX', 'segmentsZ', 'widthSegments', 'heightSegments', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['width', 'w', 'depth', 'length', 'd']),
    nonNegative: new Set(),
    caps: {
      segX: [1, GENERATOR_LIMITS.maxSegments],
      segZ: [1, GENERATOR_LIMITS.maxSegments],
      segmentsX: [1, GENERATOR_LIMITS.maxSegments],
      segmentsZ: [1, GENERATOR_LIMITS.maxSegments],
      widthSegments: [1, GENERATOR_LIMITS.maxSegments],
      heightSegments: [1, GENERATOR_LIMITS.maxSegments],
    },
    finiteNum: new Set(),
  },
  lathe: {
    keys: new Set(['profile2D', 'profile', 'points', 'segs', 'segments', 'capBottom', 'capTop', 'creaseAngleDeg', 'phiStart', 'phiLength', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['phiLength']),
    nonNegative: new Set(['creaseAngleDeg']),
    caps: {
      segs: [3, GENERATOR_LIMITS.maxSegments],
      segments: [3, GENERATOR_LIMITS.maxSegments],
    },
    finiteNum: new Set(['phiStart']),
  },
  extrude2D: {
    keys: new Set(['points2D', 'points', 'shape', 'polygon', 'depth', 'height', 'thickness', 'bevelSize', 'bevel', 'bevelSegs', 'holes', 'centerZ', 'axis', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['depth', 'height', 'thickness']),
    nonNegative: new Set(['bevelSize', 'bevel']),
    caps: { bevelSegs: [0, GENERATOR_LIMITS.maxSubdivisions] },
    finiteNum: new Set(),
  },
  loftSpline: {
    keys: new Set(['rings3D', 'rings', 'sections', 'closed', 'ringClosed', 'capStart', 'capEnd', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(),
    nonNegative: new Set(),
    caps: {},
    finiteNum: new Set(),
  },
  tubeSpline: {
    keys: new Set(['pathPoints3D', 'path', 'points', 'radius', 'r', 'radialSegs', 'segs', 'segments', 'closed', 'capEnds', 'radiusFn', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['radius', 'r']),
    nonNegative: new Set(),
    caps: {
      radialSegs: [3, GENERATOR_LIMITS.maxMinorSegments],
      segs: [3, GENERATOR_LIMITS.maxMinorSegments],
      segments: [3, GENERATOR_LIMITS.maxMinorSegments],
    },
    finiteNum: new Set(),
  },
  involuteGear: {
    keys: new Set(['teeth', 'module', 'thickness', 'boreRadius', 'spokes', 'rimWidth', 'bevel', 'pressureAngleDeg', 'hubRadius', 'toothSteps', 'backlash', 'axis', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['module', 'thickness', 'pressureAngleDeg']),
    nonNegative: new Set(['boreRadius', 'bevel', 'rimWidth', 'hubRadius', 'backlash']),
    caps: {
      teeth: [6, GENERATOR_LIMITS.maxTeeth],
      spokes: [0, GENERATOR_LIMITS.maxSpokes],
      toothSteps: [2, GENERATOR_LIMITS.maxToothSteps],
    },
    finiteNum: new Set(),
  },
  sdfMesh: {
    keys: new Set(['sdfFn', 'primitives', 'bounds', 'resolution', 'iso', 'aoRadius', 'aoSteps', 'projectToSurface', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['aoRadius']),
    nonNegative: new Set(),
    caps: { aoSteps: [0, 8] },
    finiteNum: new Set(['iso']),
  },
  terrainMesh: {
    keys: new Set(['heightfield', 'moisture', 'curvature', 'size', 'side', 'resolution', 'waterLevel', 'uvTile', 'seed', 'amplitude', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['size', 'uvTile']),
    nonNegative: new Set(['amplitude']),
    caps: {
      side: [2, GENERATOR_LIMITS.maxTerrainSide],
      resolution: [2, GENERATOR_LIMITS.maxTerrainSide],
    },
    finiteNum: new Set(['waterLevel', 'seed']),
  },
  text3D: {
    keys: new Set(['text', 'size', 'depth', 'bevel', 'bevelSize', 'bevelSegs', 'align', 'verticalAlign', 'letterSpacing', 'lineHeight', 'smallCapsScale', 'centerZ', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(['size', 'depth', 'lineHeight', 'smallCapsScale']),
    nonNegative: new Set(['bevel', 'bevelSize']),
    caps: { bevelSegs: [0, GENERATOR_LIMITS.maxSubdivisions] },
    finiteNum: new Set(['letterSpacing']),
  },
  raw: {
    keys: new Set(['positions', 'normals', 'uvs', 'attributes', 'indices', 'computeDerivatives', ...COMMON_TRANSFORM_PARAM_KEYS]),
    positive: new Set(),
    nonNegative: new Set(),
    caps: {},
    finiteNum: new Set(),
  },
});

const KNOWN_MATERIAL_KEYS = new Set([
  'id', 'name', 'kind', 'label', 'sourceTag', 'layer',
  'color', 'albedo', 'baseColor', 'roughness', 'metallic', 'metalness',
  'emissive', 'emissiveIntensity', 'emissiveStrength', 'emissiveTexture',
  'clearcoat', 'clearcoatRoughness', 'clearcoatRough',
  'ior', 'transmission', 'opacity', 'alpha', 'transparent', 'depthWrite', 'alphaCutoff', 'alphaMode', 'doubleSided',
  'thickness', 'dispersion', 'absorption', 'beerLambert', 'attenuationColor', 'tint', 'absorptionColor', 'attenuationDistance',
  'anisotropy', 'anisoMode', 'brushedMode', 'anisoAngle', 'anisoAngleRad', 'anisotropyRotation',
  'texture', 'textureLayer', 'pbrLayer', 'uvScale', 'tiling', 'triplanar', 'triplanarWeight',
  'normalStrength', 'bumpStrength', 'normalTexture', 'baseColorTexture', 'metallicRoughnessTexture', 'occlusionTexture',
  'edgeWear', 'edgeWearStrength', 'curvatureWear', 'edgeWearColor', 'wearColor', 'edgeColor', 'edgeWearRoughDelta',
  'cavityDarken', 'cavityDarkening', 'cavityStrength', 'cavityAO', 'aoStrength', 'ao',
  'shorelineWetness', 'wetness', 'moss', 'mossTop', 'mossAmount',
  'sss', 'sssWrap', 'subsurface', 'wind', 'windAmp', 'windFreq', 'flags',
  'fieldGraph', 'baked', 'textureBaked', 'bakePreset', 'bark', 'canopy',
  'sheen', 'sheenColor', 'sheenRoughness', 'specular', 'specularColor', 'height',
]);

// ============================================================================
// String Distance Helper (Closest-Match Suggestions for Typos)
// ============================================================================
function levenshtein(a, b) {
  const m = a.length, n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Array(n + 1);
  let curr = new Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    const tmp = prev; prev = curr; curr = tmp;
  }
  return prev[n];
}

function closestMatch(word, candidates, maxDist = 3) {
  const low = String(word).toLowerCase();
  let best = null;
  let bestD = maxDist + 1;
  for (const c of candidates) {
    const d = levenshtein(low, String(c).toLowerCase());
    if (d < bestD) {
      bestD = d;
      best = c;
    }
  }
  return best;
}

// ============================================================================
// Color & Luminance Helpers (Linear Rec.709)
// ============================================================================
function hasNonFiniteColorElement(input) {
  if (typeof input === 'number') return !Number.isFinite(input);
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    for (let i = 0; i < Math.min(input.length, 4); i++) {
      if (typeof input[i] !== 'number' || !Number.isFinite(input[i])) return true;
    }
  }
  if (input && typeof input === 'object' && ('r' in input || 'g' in input || 'b' in input)) {
    for (const k of ['r', 'g', 'b']) {
      if (typeof input[k] !== 'number' || !Number.isFinite(input[k])) return true;
    }
  }
  return false;
}

function parseLinearRgb(input) {
  if (input === null || input === undefined) return null;
  if (typeof input === 'number') {
    if (!Number.isFinite(input) || input < 0) return null;
    const r = ((input >> 16) & 255) / 255;
    const g = ((input >> 8) & 255) / 255;
    const b = (input & 255) / 255;
    return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b)];
  }
  if (typeof input === 'string') {
    const raw = input.trim();
    const hex = raw.startsWith('#') ? raw.slice(1) : (raw.startsWith('0x') || raw.startsWith('0X') ? raw.slice(2) : null);
    if (hex === null) return null;
    if (hex.length === 3 && /^[0-9a-fA-F]{3}$/.test(hex)) {
      return [
        srgbToLinear(parseInt(hex[0] + hex[0], 16) / 255),
        srgbToLinear(parseInt(hex[1] + hex[1], 16) / 255),
        srgbToLinear(parseInt(hex[2] + hex[2], 16) / 255),
      ];
    }
    if ((hex.length === 6 || hex.length === 8) && /^[0-9a-fA-F]+$/.test(hex)) {
      return [
        srgbToLinear(parseInt(hex.slice(0, 2), 16) / 255),
        srgbToLinear(parseInt(hex.slice(2, 4), 16) / 255),
        srgbToLinear(parseInt(hex.slice(4, 6), 16) / 255),
      ];
    }
    return null;
  }
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    if (input.length < 3) return null;
    if (typeof input[0] !== 'number' || typeof input[1] !== 'number' || typeof input[2] !== 'number') return null;
    let r = input[0], g = input[1], b = input[2];
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return null;
    if (r > 1.01 || g > 1.01 || b > 1.01) {
      r = srgbToLinear(Math.min(255, Math.max(0, r)) / 255);
      g = srgbToLinear(Math.min(255, Math.max(0, g)) / 255);
      b = srgbToLinear(Math.min(255, Math.max(0, b)) / 255);
    }
    return [r, g, b];
  }
  if (typeof input === 'object' && 'r' in input && 'g' in input && 'b' in input) {
    const r = input.r, g = input.g, b = input.b;
    if (typeof r === 'number' && typeof g === 'number' && typeof b === 'number' &&
        Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  return null;
}

function rec709Luminance(rgb) {
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

function isIRDocument(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return false;
  if (Array.isArray(input.objects) || Array.isArray(input.nodes)) return false;
  return (
    input.schema !== undefined ||
    input.base !== undefined ||
    (input.layout !== undefined && typeof input.layout === 'object')
  );
}

function normalizeTag(tagOrObj, semanticId, kind = 'node') {
  if (!tagOrObj) return makeSourceTag(semanticId, { kind });
  if (typeof tagOrObj === 'string') return makeSourceTag(tagOrObj, { kind });
  if (tagOrObj.semanticId) return tagOrObj;
  return makeSourceTag(semanticId, { file: tagOrObj.file ?? null, line: tagOrObj.line ?? null, kind: tagOrObj.kind ?? kind });
}

function isGroundLike(obj) {
  if (!obj) return false;
  if (obj.isGround || obj.grounded === true) return true;
  if (obj.layer === 'water') return true;
  const id = String(obj.id ?? obj.name ?? '').toLowerCase();
  const gen = String(obj.generator ?? '').toLowerCase();
  if (gen === 'terrain' || gen === 'terrainmesh' || gen === 'water' || gen === 'plane' || gen === 'ground') return true;
  return /^(ground|floor|terrain|water|ocean|sea|sky|baseplate|foundation|platform|stage|deck_base|cliff|land|island|bank)/.test(id);
}

function isAirborneLike(obj) {
  if (!obj) return false;
  if (obj.floatingAllowed === false) return false;
  if (obj.floatingAllowed === true) return true;
  const id = String(obj.id ?? obj.name ?? '').toLowerCase();
  return /(?:^|[/_-])(cloud|clouds|sun|moon|star|stars|bird|birds|gull|seagull|hawk|eagle|butterfly|balloon|drone|kite|blimp|airplane|aircraft|helicopter|ufo|satellite|planet|comet|asteroid|nebula|aurora|rainbow|lightning|mist|smoke|particle|particles|spark|sparks|firefly|wisp|sky)(?:[/_-\d]|$)/.test(id);
}

function isNonFiniteVec(arr) {
  if (!arr || (!Array.isArray(arr) && !ArrayBuffer.isView(arr))) return false;
  for (let i = 0; i < arr.length; i++) {
    if (typeof arr[i] !== 'number' || !Number.isFinite(arr[i])) return true;
  }
  return false;
}

function validateVec3Prop(val, label) {
  if (val === undefined) return null;
  if (!Array.isArray(val) && !ArrayBuffer.isView(val)) {
    return `${label} must be a 3-element array of finite numbers, got ${val === null ? 'null' : typeof val}`;
  }
  if (val.length !== 3) {
    return `${label} must have exactly 3 components [x, y, z], got length ${val.length}`;
  }
  for (let i = 0; i < 3; i++) {
    if (typeof val[i] !== 'number' || !Number.isFinite(val[i])) {
      return `${label}[${i}] must be a finite number, got ${JSON.stringify(val[i])}`;
    }
  }
  return null;
}

export function resolveGeneratorName(name) {
  if (typeof name !== 'string' || !name.trim()) return null;
  return GENERATOR_ALIASES[name.trim().toLowerCase()] ?? null;
}

// ============================================================================
// Generator Parameter & DoS Cap Validator (shared by IR Validator & Materializer)
// ============================================================================
function validateGeneratorParams(id, rawGen, params, tag) {
  const diags = [];
  const push = (severity, code, message, fixHint) => {
    diags.push({ severity, code, semanticId: id, sourceTag: tag, message, fixHint });
  };

  const canonical = resolveGeneratorName(rawGen);
  if (!canonical) {
    const sug = closestMatch(String(rawGen ?? ''), CANONICAL_GENERATORS, 4);
    push(
      'error',
      'IR_UNKNOWN_GENERATOR',
      `Base entry "${id}" has unknown generator "${rawGen}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
      `Use a valid generator: ${CANONICAL_GENERATORS.join(', ')}`
    );
    return { canonical: null, diagnostics: diags };
  }

  if (params === undefined) {
    params = {};
  } else if (params === null || typeof params !== 'object' || Array.isArray(params)) {
    push(
      'error',
      'IR_INVALID_PARAM',
      `Base entry "${id}" params must be an object, got ${params === null ? 'null' : Array.isArray(params) ? 'array' : typeof params}`,
      `Provide params as a JSON object for "${canonical}"`
    );
    return { canonical, diagnostics: diags };
  }

  const spec = GENERATOR_PARAM_SPECS[canonical];
  const validKeyList = Array.from(spec.keys).filter((k) => !COMMON_TRANSFORM_PARAM_KEYS.includes(k));

  for (const [k, v] of Object.entries(params)) {
    if (!spec.keys.has(k)) {
      const sug = closestMatch(k, validKeyList, 3);
      push(
        'error',
        'IR_UNKNOWN_PARAM',
        `Unknown parameter "${k}" for ${canonical} "${id}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
        `Valid parameters for ${canonical}: ${validKeyList.join(', ')}`
      );
      continue;
    }

    if (k === 'pos' || k === 'rot' || k === 'scale') {
      const err = validateVec3Prop(v, `${id}.params.${k}`);
      if (err) push('error', 'IR_INVALID_TRANSFORM', err, `Provide finite [x, y, z] array for ${k}`);
      continue;
    }

    if (k === 'size' && (canonical === 'bevelBox' || canonical === 'plane')) {
      if (Array.isArray(v)) {
        const expected = canonical === 'plane' ? 2 : 3;
        if (v.length < expected || v.some((x) => typeof x !== 'number' || !Number.isFinite(x) || x <= 0)) {
          push('error', 'IR_INVALID_PARAM', `Parameter "${k}" on "${id}" must be positive finite numbers`, `Provide positive finite dimensions for "${k}"`);
        }
      } else if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) {
        push('error', 'IR_INVALID_PARAM', `Parameter "${k}" on "${id}" must be a positive finite number or array, got ${JSON.stringify(v)}`, `Set "${k}" to a positive number`);
      }
      continue;
    }

    if (spec.positive.has(k)) {
      if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) {
        push(
          'error',
          'IR_INVALID_PARAM',
          `Parameter "${k}" on ${canonical} "${id}" must be a positive finite number (> 0), got ${JSON.stringify(v)}`,
          `Set "${k}" to a finite number > 0`
        );
      }
      continue;
    }

    if (spec.nonNegative.has(k)) {
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
        push(
          'error',
          'IR_INVALID_PARAM',
          `Parameter "${k}" on ${canonical} "${id}" must be a non-negative finite number (>= 0), got ${JSON.stringify(v)}`,
          `Set "${k}" to a finite number >= 0`
        );
      }
      continue;
    }

    if (Object.prototype.hasOwnProperty.call(spec.caps, k)) {
      const [lo, hi] = spec.caps[k];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        push('error', 'IR_INVALID_PARAM', `Parameter "${k}" on ${canonical} "${id}" must be a finite number, got ${JSON.stringify(v)}`, `Set "${k}" in [${lo}, ${hi}]`);
      } else if (v < lo || v > hi) {
        push(
          'error',
          'BUDGET_PARAM_EXCEEDED',
          `Parameter "${k}"=${v} on ${canonical} "${id}" is outside safe range [${lo}, ${hi}]`,
          `Keep "${k}" within [${lo}, ${hi}] to prevent excessive tessellation or OOM`
        );
      }
      continue;
    }

    if (spec.finiteNum.has(k)) {
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        push('error', 'IR_INVALID_PARAM', `Parameter "${k}" on ${canonical} "${id}" must be a finite number, got ${JSON.stringify(v)}`, `Provide a finite number for "${k}"`);
      }
    }
  }

  // Generator-specific structural & DoS checks
  if (canonical === 'cylinder') {
    const rTop = params.rTop ?? params.radiusTop ?? params.radius ?? params.r;
    const rBot = params.rBot ?? params.radiusBottom ?? params.radius ?? params.r;
    if (rTop === 0 && rBot === 0) {
      push('error', 'IR_INVALID_PARAM', `Cylinder "${id}" cannot have both top and bottom radius equal to 0`, 'Set a positive radius');
    }
  }

  if (canonical === 'lathe') {
    const prof = params.profile2D ?? params.profile ?? params.points;
    if (!Array.isArray(prof) || prof.length < 2) {
      push('error', 'IR_INVALID_PARAM', `lathe "${id}" requires "profile2D" array with at least 2 [r, y] points`, 'Provide params.profile2D = [[r0, y0], [r1, y1], ...]');
    } else if (prof.length > GENERATOR_LIMITS.maxProfilePoints) {
      push('error', 'BUDGET_PARAM_EXCEEDED', `lathe "${id}" profile has ${prof.length} points (limit ${GENERATOR_LIMITS.maxProfilePoints})`, `Keep profile2D length <= ${GENERATOR_LIMITS.maxProfilePoints}`);
    }
  }

  if (canonical === 'extrude2D') {
    const pts = params.points2D ?? params.points ?? params.shape ?? params.polygon;
    if (!Array.isArray(pts) || pts.length < 3) {
      push('error', 'IR_INVALID_PARAM', `extrude2D "${id}" requires "points2D" array with at least 3 [x, y] points`, 'Provide params.points2D = [[x0, y0], [x1, y1], [x2, y2], ...]');
    } else if (pts.length > GENERATOR_LIMITS.maxSplinePoints) {
      push('error', 'BUDGET_PARAM_EXCEEDED', `extrude2D "${id}" polygon has ${pts.length} points (limit ${GENERATOR_LIMITS.maxSplinePoints})`, `Keep points2D length <= ${GENERATOR_LIMITS.maxSplinePoints}`);
    }
  }

  if (canonical === 'loftSpline') {
    const rings = params.rings3D ?? params.rings ?? params.sections;
    if (!Array.isArray(rings) || rings.length < 2) {
      push('error', 'IR_INVALID_PARAM', `loftSpline "${id}" requires "rings3D" array with at least 2 cross-section rings`, 'Provide params.rings3D = [[[x,y,z], ...], [[x,y,z], ...]]');
    } else if (rings.length > GENERATOR_LIMITS.maxLoftRings) {
      push('error', 'BUDGET_PARAM_EXCEEDED', `loftSpline "${id}" has ${rings.length} rings (limit ${GENERATOR_LIMITS.maxLoftRings})`, `Keep rings3D length <= ${GENERATOR_LIMITS.maxLoftRings}`);
    } else if (rings.some((r) => !Array.isArray(r) || r.length < 2 || r.length > GENERATOR_LIMITS.maxSegments)) {
      push('error', 'IR_INVALID_PARAM', `loftSpline "${id}" each ring must have 2..${GENERATOR_LIMITS.maxSegments} 3D points`, 'Verify rings3D entries are arrays of [x, y, z] points');
    }
  }

  if (canonical === 'tubeSpline') {
    const pts = params.pathPoints3D ?? params.path ?? params.points;
    if (!Array.isArray(pts) || pts.length < 2) {
      push('error', 'IR_INVALID_PARAM', `tubeSpline "${id}" requires "pathPoints3D" array with at least 2 [x, y, z] points`, 'Provide params.pathPoints3D = [[x0,y0,z0], [x1,y1,z1], ...]');
    } else if (pts.length > GENERATOR_LIMITS.maxSplinePoints) {
      push('error', 'BUDGET_PARAM_EXCEEDED', `tubeSpline "${id}" path has ${pts.length} points (limit ${GENERATOR_LIMITS.maxSplinePoints})`, `Keep pathPoints3D length <= ${GENERATOR_LIMITS.maxSplinePoints}`);
    }
  }

  if (canonical === 'sdfMesh') {
    const res = params.resolution;
    if (res !== undefined) {
      const vals = Array.isArray(res) ? res : [res];
      if (vals.length === 0 || vals.some((r) => typeof r !== 'number' || !Number.isFinite(r) || r < 4 || r > GENERATOR_LIMITS.maxSdfResolution)) {
        push(
          'error',
          'BUDGET_PARAM_EXCEEDED',
          `sdfMesh "${id}" resolution ${JSON.stringify(res)} is outside safe range [4, ${GENERATOR_LIMITS.maxSdfResolution}]`,
          `Set resolution in [4, ${GENERATOR_LIMITS.maxSdfResolution}]`
        );
      }
    }
    if (typeof params.sdfFn !== 'function' && (!Array.isArray(params.primitives) || params.primitives.length === 0)) {
      push(
        'error',
        'IR_INVALID_PARAM',
        `sdfMesh "${id}" requires either a programmatic "sdfFn" function or a non-empty declarative "primitives" array`,
        'Provide params.primitives = [{ prim: "sphere"|"box"|"cylinder"|"torus", pos: [0,0,0], params: [...] }] or pass sdfFn programmatically'
      );
    }
  }

  if (canonical === 'terrainMesh') {
    if (params.heightfield !== undefined) {
      const hf = params.heightfield;
      if (!Array.isArray(hf) && !ArrayBuffer.isView(hf)) {
        push('error', 'IR_INVALID_PARAM', `terrainMesh "${id}" heightfield must be an array or Float32Array`, 'Provide numeric heightfield samples or omit for default terrain');
      } else if (hf.length < 4 || hf.length > GENERATOR_LIMITS.maxTerrainSide * GENERATOR_LIMITS.maxTerrainSide) {
        push('error', 'BUDGET_PARAM_EXCEEDED', `terrainMesh "${id}" heightfield length ${hf.length} is outside [4, ${GENERATOR_LIMITS.maxTerrainSide ** 2}]`, `Use side <= ${GENERATOR_LIMITS.maxTerrainSide}`);
      }
    }
  }

  if (canonical === 'text3D') {
    if (typeof params.text !== 'string' || params.text.trim().length === 0) {
      push('error', 'IR_INVALID_PARAM', `text3D "${id}" requires a non-empty "text" string`, 'Provide params.text = "HELLO"');
    } else if (params.text.length > GENERATOR_LIMITS.maxTextLength) {
      push('error', 'BUDGET_PARAM_EXCEEDED', `text3D "${id}" text length (${params.text.length}) exceeds limit (${GENERATOR_LIMITS.maxTextLength})`, `Keep text <= ${GENERATOR_LIMITS.maxTextLength} characters`);
    }
  }

  if (canonical === 'raw') {
    const pos = params.positions;
    if (!Array.isArray(pos) && !ArrayBuffer.isView(pos)) {
      push('error', 'IR_INVALID_PARAM', `raw "${id}" requires "positions" array`, 'Provide params.positions = [x0,y0,z0, ...]');
    } else if (pos.length < 9 || pos.length % 3 !== 0) {
      push('error', 'IR_INVALID_PARAM', `raw "${id}" positions must contain at least 3 vertices (multiple of 3 floats)`, 'Provide at least 9 finite position floats');
    } else if (pos.length > GENERATOR_LIMITS.maxRawFloats) {
      push('error', 'BUDGET_PARAM_EXCEEDED', `raw "${id}" positions length (${pos.length}) exceeds limit (${GENERATOR_LIMITS.maxRawFloats})`, 'Reduce vertex count');
    }
  }

  return { canonical, diagnostics: diags };
}

// ============================================================================
// IR Schema, Reference & Budget Validator (TOOL-2)
// ============================================================================
export function validateIRDocument(ir, opts = {}) {
  const diagnostics = [];
  const maxParts = opts.maxParts ?? DEFAULT_BUDGETS.maxParts;
  if (!ir || typeof ir !== 'object' || Array.isArray(ir)) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_INVALID_ROOT',
      semanticId: null,
      sourceTag: null,
      message: `IR document must be a JSON object, got ${ir === null ? 'null' : Array.isArray(ir) ? 'array' : typeof ir}`,
      fixHint: `Use createIR({ base, layout, pins }) matching schema "${IR_SCHEMA}"`,
    });
    return diagnostics;
  }

  if (ir.schema !== undefined && ir.schema !== IR_SCHEMA) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_SCHEMA_MISMATCH',
      semanticId: null,
      sourceTag: null,
      message: `Invalid IR schema "${ir.schema}" (expected "${IR_SCHEMA}")`,
      fixHint: `Set schema to "${IR_SCHEMA}"`,
    });
  }

  if (ir.revision !== undefined && (!Number.isInteger(ir.revision) || ir.revision < 0)) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_INVALID_REVISION',
      semanticId: null,
      sourceTag: null,
      message: `IR revision must be a non-negative integer, got ${JSON.stringify(ir.revision)}`,
      fixHint: 'Set revision to 0 or a valid integer managed by applyPatch()',
    });
  }

  if (ir.base === undefined || ir.base === null || typeof ir.base !== 'object' || Array.isArray(ir.base)) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_INVALID_BASE',
      semanticId: null,
      sourceTag: null,
      message: `IR "base" must be an object map keyed by semanticId, got ${Array.isArray(ir.base) ? 'array' : ir.base === null ? 'null' : typeof ir.base}`,
      fixHint: 'Define base as { myPart: { id: "myPart", generator: "bevelBox", version: "1.0.0", params: {...} } }',
    });
  }

  if (ir.layout === undefined) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_MISSING_LAYOUT',
      semanticId: null,
      sourceTag: null,
      message: 'IR document is missing required "layout" layer',
      fixHint: 'Add layout: { constraints: [...] } (use createIR({ base, layout }))',
    });
  } else if (ir.layout !== null && typeof ir.layout !== 'object') {
    diagnostics.push({
      severity: 'error',
      code: 'IR_INVALID_LAYOUT',
      semanticId: null,
      sourceTag: null,
      message: `IR "layout" must be an object { constraints: [...] }, got ${typeof ir.layout}`,
      fixHint: 'Set layout: { constraints: [] }',
    });
  }

  const baseObj = (ir.base && typeof ir.base === 'object' && !Array.isArray(ir.base)) ? ir.base : {};
  const tombstones = (ir.tombstones && typeof ir.tombstones === 'object' && !Array.isArray(ir.tombstones)) ? ir.tombstones : {};
  const baseEntries = Object.entries(baseObj);
  const activeBaseIds = new Set(baseEntries.filter(([k]) => !tombstones[k]).map(([k]) => k));
  const validIdList = Array.from(activeBaseIds);

  if (baseEntries.length > maxParts) {
    diagnostics.push({
      severity: 'error',
      code: 'BUDGET_PARTS_EXCEEDED',
      semanticId: null,
      sourceTag: null,
      message: `IR base part count (${baseEntries.length}) exceeds limit (${maxParts})`,
      fixHint: 'Pack repeated foliage/props into CompactScatterRecord arrays or stay <= 512 named base parts',
    });
  }

  if (activeBaseIds.size === 0 && !Array.isArray(ir.base) && ir.base !== undefined) {
    diagnostics.push({
      severity: 'error',
      code: 'EMPTY_SCENE',
      semanticId: null,
      sourceTag: null,
      message: 'IR document contains 0 active base objects',
      fixHint: 'Add at least one named entry to ir.base',
    });
  }

  for (const [key, entry] of baseEntries) {
    if (tombstones[key]) continue;
    const tag = normalizeTag(entry?.sourceTag, key, entry?.generator ?? 'node');
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
      diagnostics.push({
        severity: 'error',
        code: 'IR_INVALID_BASE_ENTRY',
        semanticId: key,
        sourceTag: tag,
        message: `Base entry "${key}" must be an object`,
        fixHint: 'Provide { id, generator, version, params }',
      });
      continue;
    }

    if (entry.id !== undefined && entry.id !== key) {
      diagnostics.push({
        severity: 'error',
        code: 'IR_ID_MISMATCH',
        semanticId: key,
        sourceTag: tag,
        message: `Base entry "${key}" has mismatched id "${entry.id}" (must match key "${key}")`,
        fixHint: `Set entry.id to "${key}" or omit id so createIR() derives it from the map key`,
      });
    }

    if (entry.version !== undefined && !SEMVER_RE.test(String(entry.version))) {
      diagnostics.push({
        severity: 'error',
        code: 'IR_INVALID_SEMVER',
        semanticId: key,
        sourceTag: tag,
        message: `Base generator "${key}" has invalid semver "${entry.version}"`,
        fixHint: 'Use strict semver such as "1.0.0"',
      });
    }

    for (const prop of ['pos', 'rot', 'scale']) {
      if (entry[prop] !== undefined) {
        const err = validateVec3Prop(entry[prop], `Base entry "${key}".${prop}`);
        if (err) {
          diagnostics.push({
            severity: 'error',
            code: 'IR_INVALID_TRANSFORM',
            semanticId: key,
            sourceTag: tag,
            message: err,
            fixHint: `Provide finite [x, y, z] array for "${prop}"`,
          });
        }
      }
    }

    if (!entry.mesh) {
      const genName = entry.generator ?? 'bevelBox';
      const { diagnostics: genDiags } = validateGeneratorParams(key, genName, entry.params, tag);
      for (const d of genDiags) diagnostics.push(d);
    }
  }

  // Validate layout constraints and check dangling subject/target references
  const constraints = Array.isArray(ir.layout)
    ? ir.layout
    : Array.isArray(ir.layout?.constraints)
      ? ir.layout.constraints
      : ir.layout?.constraints !== undefined
        ? null
        : [];

  if (constraints === null) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_INVALID_LAYOUT',
      semanticId: null,
      sourceTag: null,
      message: 'IR layout.constraints must be an array',
      fixHint: 'Set layout.constraints to an array of constraint objects',
    });
  } else {
    const TARGET_REQUIRED_KINDS = new Set([
      'on', 'against', 'facing', 'align', 'clearance', 'avoid', 'coaxial', 'tangent', 'gearRatio',
    ]);
    for (let i = 0; i < constraints.length; i++) {
      const c = constraints[i];
      if (!c || typeof c !== 'object' || Array.isArray(c) || !VALID_CONSTRAINT_KINDS.has(c.kind)) {
        const sug = c?.kind ? closestMatch(String(c.kind), VALID_CONSTRAINT_KINDS, 3) : null;
        diagnostics.push({
          severity: 'error',
          code: 'IR_INVALID_CONSTRAINT',
          semanticId: c?.subject ?? `constraint_${i}`,
          sourceTag: makeSourceTag(c?.subject ?? `constraint_${i}`, { kind: 'constraint' }),
          message: `Constraint[${i}] has unknown kind "${c?.kind}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
          fixHint: `Use one of: ${Array.from(VALID_CONSTRAINT_KINDS).join(', ')}`,
        });
        continue;
      }

      if (typeof c.subject !== 'string' || !c.subject.trim()) {
        diagnostics.push({
          severity: 'error',
          code: 'IR_INVALID_CONSTRAINT',
          semanticId: `constraint_${i}`,
          sourceTag: makeSourceTag(`constraint_${i}`, { kind: 'constraint' }),
          message: `Constraint[${i}] ("${c.kind}") is missing required "subject" semantic ID`,
          fixHint: `Set subject to one of: ${validIdList.join(', ') || '<baseId>'}`,
        });
      } else if (activeBaseIds.size > 0 && !activeBaseIds.has(c.subject)) {
        const sug = closestMatch(c.subject, validIdList, 3);
        diagnostics.push({
          severity: 'error',
          code: 'IR_DANGLING_REF',
          semanticId: c.subject,
          sourceTag: makeSourceTag(c.subject, { kind: 'constraint' }),
          message: `Constraint[${i}] ("${c.kind}") references unknown subject "${c.subject}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
          fixHint: `Valid base IDs: ${validIdList.join(', ')}`,
        });
      }

      if (TARGET_REQUIRED_KINDS.has(c.kind)) {
        if (typeof c.target !== 'string' || !c.target.trim()) {
          diagnostics.push({
            severity: 'error',
            code: 'IR_INVALID_CONSTRAINT',
            semanticId: c.subject ?? `constraint_${i}`,
            sourceTag: makeSourceTag(c.subject ?? `constraint_${i}`, { kind: 'constraint' }),
            message: `Constraint[${i}] ("${c.kind}") is missing required "target" semantic ID`,
            fixHint: `Set target to one of: ${validIdList.join(', ') || '<baseId>'}`,
          });
        } else if (activeBaseIds.size > 0 && !activeBaseIds.has(c.target)) {
          const sug = closestMatch(c.target, validIdList, 3);
          diagnostics.push({
            severity: 'error',
            code: 'IR_DANGLING_REF',
            semanticId: c.target,
            sourceTag: makeSourceTag(c.target, { kind: 'constraint' }),
            message: `Constraint[${i}] ("${c.kind}") references unknown target "${c.target}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
            fixHint: `Valid base IDs: ${validIdList.join(', ')}`,
          });
        }
      } else if (c.kind === 'revolute' && typeof c.target === 'string' && activeBaseIds.size > 0 && !activeBaseIds.has(c.target)) {
        const sug = closestMatch(c.target, validIdList, 3);
        diagnostics.push({
          severity: 'error',
          code: 'IR_DANGLING_REF',
          semanticId: c.target,
          sourceTag: makeSourceTag(c.target, { kind: 'constraint' }),
          message: `Constraint[${i}] ("revolute") references unknown target "${c.target}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
          fixHint: `Valid base IDs: ${validIdList.join(', ')}`,
        });
      } else if (c.kind === 'span') {
        for (const endKey of ['from', 'to']) {
          const nodeRef = c[endKey]?.node;
          if (typeof nodeRef === 'string' && activeBaseIds.size > 0 && !activeBaseIds.has(nodeRef)) {
            const sug = closestMatch(nodeRef, validIdList, 3);
            diagnostics.push({
              severity: 'error',
              code: 'IR_DANGLING_REF',
              semanticId: nodeRef,
              sourceTag: makeSourceTag(nodeRef, { kind: 'constraint' }),
              message: `Span constraint[${i}] "${endKey}.node" references unknown base ID "${nodeRef}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
              fixHint: `Valid base IDs: ${validIdList.join(', ')}`,
            });
          }
        }
      }
    }
  }

  // Validate pins and check dangling target / host socket references
  if (ir.pins !== undefined && (ir.pins === null || typeof ir.pins !== 'object' || Array.isArray(ir.pins))) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_INVALID_PINS',
      semanticId: null,
      sourceTag: null,
      message: 'IR "pins" must be an object map keyed by pin ID',
      fixHint: 'Set pins to {} or { pinId: { id, target, space: "world"|"socket", ... } }',
    });
  } else if (ir.pins && typeof ir.pins === 'object') {
    for (const [pinKey, pin] of Object.entries(ir.pins)) {
      if (!pin || typeof pin !== 'object' || Array.isArray(pin)) continue;
      const pid = pin.id ?? pinKey;
      const targetId = pin.target ?? pin.nodeId ?? pinKey;
      if (pin.space !== undefined && pin.space !== 'world' && pin.space !== 'socket') {
        diagnostics.push({
          severity: 'error',
          code: 'IR_INVALID_PIN_SPACE',
          semanticId: pid,
          sourceTag: makeSourceTag(pid, { kind: 'pin' }),
          message: `Pin "${pid}" has invalid space "${pin.space}"`,
          fixHint: 'Set pin.space to "world" or "socket"',
        });
      }
      if (pin.space === 'world' && pin.worldPos !== undefined) {
        const err = validateVec3Prop(pin.worldPos, `Pin "${pid}".worldPos`);
        if (err) {
          diagnostics.push({
            severity: 'error',
            code: 'NON_FINITE_VALUE',
            semanticId: pid,
            sourceTag: makeSourceTag(pid, { kind: 'pin' }),
            message: err,
            fixHint: 'Provide finite [x, y, z] coordinates for worldPos',
          });
        }
      }
      if (activeBaseIds.size > 0 && !activeBaseIds.has(targetId)) {
        const sug = closestMatch(targetId, validIdList, 3);
        diagnostics.push({
          severity: 'error',
          code: 'IR_DANGLING_REF',
          semanticId: pid,
          sourceTag: makeSourceTag(pid, { kind: 'pin' }),
          message: `Pin "${pid}" targets nonexistent base node "${targetId}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
          fixHint: `Valid base IDs: ${validIdList.join(', ')}`,
        });
      }
      if (pin.space === 'socket' && typeof pin.socket === 'string' && pin.socket.includes('.')) {
        const hostId = pin.socket.slice(0, pin.socket.lastIndexOf('.'));
        if (activeBaseIds.size > 0 && !activeBaseIds.has(hostId)) {
          const sug = closestMatch(hostId, validIdList, 3);
          diagnostics.push({
            severity: 'error',
            code: 'IR_DANGLING_REF',
            semanticId: pid,
            sourceTag: makeSourceTag(pid, { kind: 'pin' }),
            message: `Pin "${pid}" socket "${pin.socket}" references nonexistent host node "${hostId}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
            fixHint: `Valid base IDs: ${validIdList.join(', ')}`,
          });
        }
      }
    }
  }

  return diagnostics;
}

// ============================================================================
// Declarative SDF Evaluator (for JSON IR sdfMesh with params.primitives)
// ============================================================================
function buildDeclarativeSdfFn(primitives) {
  const smin = (a, b, k) => {
    if (!(k > 1e-6)) return Math.min(a, b);
    const h = Math.max(k - Math.abs(a - b), 0) / k;
    return Math.min(a, b) - h * h * k * 0.25;
  };
  const smax = (a, b, k) => -smin(-a, -b, k);
  const evalPrim = (pr, x, y, z) => {
    const pos = pr.pos ?? [0, 0, 0];
    const px = x - (pos[0] ?? 0), py = y - (pos[1] ?? 0), pz = z - (pos[2] ?? 0);
    const pm = pr.params ?? [];
    switch (pr.prim) {
      case 'sphere':
        return Math.hypot(px, py, pz) - (pm[0] ?? 0.5);
      case 'box': {
        const bx = Math.abs(px) - (pm[0] ?? 0.5);
        const by = Math.abs(py) - (pm[1] ?? 0.5);
        const bz = Math.abs(pz) - (pm[2] ?? 0.5);
        return Math.hypot(Math.max(bx, 0), Math.max(by, 0), Math.max(bz, 0)) + Math.min(Math.max(bx, by, bz), 0);
      }
      case 'cylinder': {
        const dx = Math.hypot(px, pz) - (pm[0] ?? 0.4);
        const dy = Math.abs(py) - (pm[1] ?? 0.5);
        return Math.min(Math.max(dx, dy), 0) + Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
      }
      case 'torus': {
        const qx = Math.hypot(px, pz) - (pm[0] ?? 0.5);
        return Math.hypot(qx, py) - (pm[1] ?? 0.15);
      }
      default:
        throw new Error(`Unknown SDF primitive "${pr.prim}". Valid: sphere, box, cylinder, torus`);
    }
  };
  return (x, y, z) => {
    let d = evalPrim(primitives[0], x, y, z);
    for (let i = 1; i < primitives.length; i++) {
      const pr = primitives[i];
      const di = evalPrim(pr, x, y, z);
      const k = pr.smoothK ?? 0;
      if (pr.combine === 'subtract') d = Math.max(d, -di);
      else if (pr.combine === 'smoothSubtract') d = smax(d, -di, k);
      else if (pr.combine === 'intersect') d = Math.max(d, di);
      else if (pr.combine === 'smoothUnion') d = smin(d, di, k);
      else d = Math.min(d, di);
    }
    return d;
  };
}

function buildDefaultTerrainHeightfield(side, size, seed = 42, amplitude = 2.0) {
  const hf = new Float32Array(side * side);
  const ph1 = (seed * 0.713) % (Math.PI * 2);
  const ph2 = (seed * 1.371) % (Math.PI * 2);
  for (let iz = 0; iz < side; iz++) {
    const v = iz / (side - 1) - 0.5;
    for (let ix = 0; ix < side; ix++) {
      const u = ix / (side - 1) - 0.5;
      const r = Math.hypot(u, v) * 2;
      const hill = Math.max(0, 1 - r * r * 0.65);
      const waves = 0.55 * Math.sin(u * 6.5 + ph1) * Math.cos(v * 6.5 + ph2) + 0.25 * Math.sin((u + v) * 11.0);
      hf[iz * side + ix] = amplitude * (0.45 * hill + 0.35 * (waves * 0.5 + 0.5));
    }
  }
  return hf;
}

// ============================================================================
// IR -> Renderable Scene Materializer (TOOL-3: Real Dispatch, Zero Silent Fallbacks)
// ============================================================================
function buildMeshForIREntry(id, entry, resolvedNode = null) {
  if (entry.mesh && entry.mesh.positions && entry.mesh.indices) {
    return {
      parts: [{ mesh: entry.mesh, material: entry.material }],
      bounds: entry.mesh.bounds ?? computeBounds(entry.mesh.positions),
      gearMeta: entry.mesh.gearMeta ?? null,
    };
  }

  const rawGen = entry.generator ?? 'bevelBox';
  const tag = normalizeTag(entry.sourceTag, id, rawGen);
  const { canonical, diagnostics } = validateGeneratorParams(id, rawGen, entry.params, tag);
  if (!canonical || diagnostics.length > 0) {
    throw new Error(diagnostics.map((d) => d.message).join('; '));
  }

  const p = entry.params || {};
  const sz = resolvedNode?.localBounds?.size ?? entry.size ?? (Array.isArray(p.size) ? p.size : [
    p.width ?? p.w ?? (typeof p.size === 'number' ? p.size : 1),
    p.height ?? p.h ?? p.thickness ?? p.deckThickness ?? 1,
    p.length ?? p.depth ?? p.d ?? (typeof p.size === 'number' ? p.size : 1),
  ]);

  switch (canonical) {
    case 'bevelBox': {
      const w = p.width ?? p.w ?? sz[0] ?? 1;
      const h = p.height ?? p.h ?? p.thickness ?? p.deckThickness ?? sz[1] ?? 1;
      const d = p.length ?? p.depth ?? p.d ?? sz[2] ?? 1;
      const bevel = p.bevel ?? Math.min(w, h, d) * 0.04;
      const m = bevelBox(w, h, d, bevel, p.bevelSegs ?? 1);
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'sphere': {
      const r = p.radius ?? p.r ?? Math.max(sz[0], sz[1], sz[2]) * 0.5;
      const ws = p.widthSegs ?? p.segments ?? 24;
      const hs = p.heightSegs ?? Math.max(8, Math.round(ws * 0.65));
      const m = sphere(r, ws, hs);
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'cylinder': {
      const rTop = p.rTop ?? p.radiusTop ?? p.radius ?? p.r ?? sz[0] * 0.5;
      const rBot = p.rBot ?? p.radiusBottom ?? p.radius ?? p.r ?? sz[0] * 0.5;
      const h = p.height ?? p.h ?? sz[1] ?? 1;
      const segs = p.segs ?? p.segments ?? p.radialSegs ?? 24;
      const m = cylinder(rTop, rBot, h, segs, p.bevel ?? 0);
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'torus': {
      const majorR = p.majorR ?? p.radius ?? 0.5;
      const minorR = p.minorR ?? p.tube ?? 0.14;
      const majorSegs = p.majorSegs ?? p.segments ?? 32;
      const minorSegs = p.minorSegs ?? 16;
      const m = torus(majorR, minorR, majorSegs, minorSegs);
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'plane': {
      const w = p.width ?? p.w ?? (Array.isArray(p.size) ? p.size[0] : p.size) ?? sz[0] ?? 10;
      const d = p.depth ?? p.length ?? p.d ?? (Array.isArray(p.size) ? p.size[1] : p.size) ?? sz[2] ?? 10;
      const sx = p.segX ?? p.segmentsX ?? p.widthSegments ?? 2;
      const szSegs = p.segZ ?? p.segmentsZ ?? p.heightSegments ?? 2;
      const m = plane(w, d, sx, szSegs);
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'lathe': {
      const prof = p.profile2D ?? p.profile ?? p.points;
      const segs = p.segs ?? p.segments ?? 32;
      const m = lathe(prof, segs, {
        capBottom: p.capBottom,
        capTop: p.capTop,
        creaseAngleDeg: p.creaseAngleDeg,
        phiStart: p.phiStart,
        phiLength: p.phiLength,
      });
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'extrude2D': {
      const pts = p.points2D ?? p.points ?? p.shape ?? p.polygon;
      const depth = p.depth ?? p.height ?? p.thickness ?? 1;
      const m = extrude2D(pts, depth, {
        bevelSize: p.bevelSize ?? p.bevel ?? 0,
        bevelSegs: p.bevelSegs ?? 2,
        holes: p.holes ?? [],
        centerZ: p.centerZ ?? true,
        axis: p.axis ?? 'z',
      });
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'loftSpline': {
      const rings = p.rings3D ?? p.rings ?? p.sections;
      const m = loftSpline(rings, {
        closed: p.closed ?? false,
        ringClosed: p.ringClosed ?? true,
        capStart: p.capStart ?? false,
        capEnd: p.capEnd ?? false,
      });
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'tubeSpline': {
      const pts = p.pathPoints3D ?? p.path ?? p.points;
      const radius = p.radius ?? p.r ?? 0.05;
      const m = tubeSpline(pts, radius, {
        radialSegs: p.radialSegs ?? p.segs ?? p.segments ?? 12,
        closed: p.closed ?? false,
        capEnds: p.capEnds ?? true,
        radiusFn: typeof p.radiusFn === 'function' ? p.radiusFn : null,
      });
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'involuteGear': {
      const m = involuteGear(p);
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: m.gearMeta ?? null };
    }
    case 'sdfMesh': {
      const fn = typeof p.sdfFn === 'function' ? p.sdfFn : buildDeclarativeSdfFn(p.primitives);
      const m = sdfMesh(fn, {
        bounds: p.bounds,
        resolution: p.resolution ?? 24,
        iso: p.iso ?? 0,
        aoRadius: p.aoRadius ?? null,
        aoSteps: p.aoSteps ?? 4,
        projectToSurface: p.projectToSurface ?? true,
      });
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'terrainMesh': {
      const size = p.size ?? 120;
      const side = p.side ?? p.resolution ?? (p.heightfield ? Math.round(Math.sqrt(p.heightfield.length)) : 33);
      const hf = p.heightfield ?? buildDefaultTerrainHeightfield(side, size, p.seed ?? 42, p.amplitude ?? 2.0);
      const m = terrainMesh(hf, p.moisture ?? null, p.curvature ?? null, {
        size,
        side,
        waterLevel: p.waterLevel ?? 0,
        uvTile: p.uvTile ?? 12,
      });
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'text3D': {
      const m = text3D(p.text, {
        size: p.size ?? 1.0,
        depth: p.depth ?? 0.18,
        bevel: p.bevel ?? p.bevelSize ?? 0.02,
        bevelSegs: p.bevelSegs ?? 2,
        align: p.align ?? 'center',
        verticalAlign: p.verticalAlign ?? 'baseline',
        letterSpacing: p.letterSpacing ?? 0,
        lineHeight: p.lineHeight ?? 1.32,
        smallCapsScale: p.smallCapsScale ?? 0.78,
        centerZ: p.centerZ ?? true,
      });
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    case 'raw': {
      const m = rawMesh(p);
      return { parts: [{ mesh: m, material: entry.material }], bounds: m.bounds, gearMeta: null };
    }
    default:
      throw new Error(`Unsupported generator "${canonical}"`);
  }
}

function normalizeIRForMaterialization(rawIr, { stripDanglingRefs = false } = {}) {
  if (!rawIr || typeof rawIr !== 'object' || Array.isArray(rawIr)) {
    throw new Error('Expected a Gelatin IR object');
  }
  const safeBase = {};
  if (rawIr.base && typeof rawIr.base === 'object' && !Array.isArray(rawIr.base)) {
    for (const [k, v] of Object.entries(rawIr.base)) {
      if (!v || typeof v !== 'object' || Array.isArray(v)) continue;
      const copy = { ...v, id: k };
      // Preserve semver check cleanly: if invalid semver, keep fallback 1.0.0 only during safe lint normalization
      if (copy.version !== undefined && !SEMVER_RE.test(String(copy.version))) {
        if (stripDanglingRefs) copy.version = '1.0.0';
      }
      safeBase[k] = copy;
    }
  }
  const safeTombstones = (rawIr.tombstones && typeof rawIr.tombstones === 'object' && !Array.isArray(rawIr.tombstones))
    ? rawIr.tombstones
    : {};
  const activeIds = new Set(Object.keys(safeBase).filter((k) => !safeTombstones[k]));

  const rawConstraints = Array.isArray(rawIr.layout)
    ? rawIr.layout
    : Array.isArray(rawIr.layout?.constraints)
      ? rawIr.layout.constraints
      : [];
  const safeConstraints = stripDanglingRefs
    ? rawConstraints.filter((c) => {
        if (!c || typeof c !== 'object' || !VALID_CONSTRAINT_KINDS.has(c.kind)) return false;
        if (typeof c.subject !== 'string' || !activeIds.has(c.subject)) return false;
        if (typeof c.target === 'string' && !activeIds.has(c.target)) return false;
        if (c.kind === 'span') {
          if (typeof c.from?.node === 'string' && !activeIds.has(c.from.node)) return false;
          if (typeof c.to?.node === 'string' && !activeIds.has(c.to.node)) return false;
        }
        return true;
      })
    : rawConstraints;

  const safePins = {};
  if (rawIr.pins && typeof rawIr.pins === 'object' && !Array.isArray(rawIr.pins)) {
    for (const [pk, pin] of Object.entries(rawIr.pins)) {
      if (!pin || typeof pin !== 'object' || Array.isArray(pin)) continue;
      const target = pin.target ?? pin.nodeId ?? pk;
      if (stripDanglingRefs) {
        if (!activeIds.has(target)) continue;
        if (pin.space === 'socket' && typeof pin.socket === 'string' && pin.socket.includes('.')) {
          const hostId = pin.socket.slice(0, pin.socket.lastIndexOf('.'));
          if (!activeIds.has(hostId)) continue;
        }
      }
      safePins[pk] = pin;
    }
  }

  return createIR({
    base: safeBase,
    layout: { constraints: safeConstraints },
    patches: Array.isArray(rawIr.patches) ? rawIr.patches : [],
    pins: safePins,
    tombstones: safeTombstones,
    revision: Number.isInteger(rawIr.revision) && rawIr.revision >= 0 ? rawIr.revision : 0,
    meta: rawIr.meta && typeof rawIr.meta === 'object' ? rawIr.meta : {},
  });
}

/**
 * Convert a 4-layer `gelatin.ir.v1` document into a renderable Gelatin 4 scene object
 * by normalizing via `createIR`, building real procedural meshes, and running `evaluateIR`.
 */
export function materializeIRToScene(ir, opts = {}) {
  const collectErrors = Array.isArray(opts._collectErrors) ? opts._collectErrors : null;
  const normalizedIR = normalizeIRForMaterialization(ir, { stripDanglingRefs: Boolean(collectErrors) });

  // Build real meshes first so evaluateIR uses exact mesh bounds & gearMeta!
  const builtMap = new Map();
  const buildFailures = new Set();
  for (const [id, entry] of Object.entries(normalizedIR.base || {})) {
    if (normalizedIR.tombstones && normalizedIR.tombstones[id]) continue;
    try {
      const built = buildMeshForIREntry(id, entry, null);
      builtMap.set(id, built);
    } catch (err) {
      buildFailures.add(id);
      if (collectErrors) {
        collectErrors.push({
          severity: 'error',
          code: 'GENERATOR_ERROR',
          semanticId: id,
          sourceTag: normalizeTag(entry.sourceTag, id, entry.generator ?? 'node'),
          message: `Failed to generate "${id}" (${entry.generator ?? 'bevelBox'}): ${err?.message ?? String(err)}`,
          fixHint: `Fix generator name/params on "${id}" (valid generators: ${CANONICAL_GENERATORS.join(', ')})`,
        });
      } else {
        throw err;
      }
    }
  }

  // Filter out base entries that failed to build or have invalid non-vec3 pos/rot/scale before evaluateIR
  const evalBase = {};
  for (const [id, entry] of Object.entries(normalizedIR.base || {})) {
    if (buildFailures.has(id)) continue;
    if (validateVec3Prop(entry.pos, 'pos') || validateVec3Prop(entry.rot, 'rot') || validateVec3Prop(entry.scale, 'scale')) {
      continue;
    }
    evalBase[id] = entry;
  }
  const evalIR = {
    ...normalizedIR,
    base: evalBase,
    layout: {
      constraints: (normalizedIR.layout?.constraints || []).filter((c) => c && evalBase[c.subject] && (typeof c.target !== 'string' || evalBase[c.target])),
    },
    pins: Object.fromEntries(
      Object.entries(normalizedIR.pins || {}).filter(([pk, pin]) => pin && evalBase[pin.target ?? pin.nodeId ?? pk])
    ),
  };

  const userBuildNode = opts.buildContext?.buildNode;
  const buildContext = {
    ...(opts.buildContext || {}),
    buildNode(entry, doc) {
      if (typeof userBuildNode === 'function') return userBuildNode(entry, doc);
      const built = builtMap.get(entry.id);
      const p = entry.params || {};
      const node = {
        id: entry.id,
        pos: entry.pos ? [...entry.pos] : [...(p.pos ?? [0, 0, 0])],
        rot: entry.rot ? [...entry.rot] : [...(p.rot ?? [0, 0, 0])],
        scale: entry.scale ? [...entry.scale] : [...(p.scale ?? [1, 1, 1])],
        size: built?.bounds?.size ? [...built.bounds.size] : [1, 1, 1],
        params: { ...p },
        sockets: entry.sockets ? structuredClone(entry.sockets) : {},
        collidable: entry.collidable !== false,
        allowOverlap: entry.allowOverlap === true,
        ignorePinClearance: entry.ignorePinClearance === true,
      };
      if (built?.bounds) node.bounds = built.bounds;
      if (entry.bounds) node.bounds = structuredClone(entry.bounds);
      if (entry.gear) node.gear = structuredClone(entry.gear);
      else if (built?.gearMeta) node.gear = { ...built.gearMeta };
      return node;
    },
  };

  const solved = evaluateIR(evalIR, buildContext);
  const objects = [];

  for (const [id, entry] of Object.entries(evalIR.base || {})) {
    if (evalIR.tombstones && evalIR.tombstones[id]) continue;
    const node = solved.resolvedNodes?.[id];
    const built = builtMap.get(id);
    if (!node || !built) continue;

    // Re-build span-resized bevelBox if span constraint dynamically changed its length
    let parts = built.parts;
    if (node.spanFrame && resolveGeneratorName(entry.generator ?? 'bevelBox') === 'bevelBox') {
      parts = buildMeshForIREntry(id, entry, node).parts;
    }

    const pickId = stablePickId(id);
    const baseTag = normalizeTag(entry.sourceTag, id, entry.generator ?? 'node');

    for (let k = 0; k < parts.length; k++) {
      const part = parts[k];
      const mat = part.material ?? entry.material ?? { color: '#9aa4b0', roughness: 0.55 };
      const layer = entry.layer ?? mat?.layer ?? (mat?.transmission > 0.05 ? 'glass' : 'opaque');
      objects.push({
        id,
        name: entry.name ?? id,
        pickId,
        mesh: part.mesh,
        matrix: node.matrix,
        transform: { pos: [...node.pos], rot: [...node.rot], scale: [...node.scale] },
        bounds: node.localBounds,
        worldBounds: node.worldBounds,
        obb: node.obb,
        material: mat,
        layer,
        generator: entry.generator,
        collidable: entry.collidable !== false,
        allowOverlap: entry.allowOverlap === true,
        isGround: entry.isGround ?? isGroundLike({ id, generator: entry.generator, layer }),
        floatingAllowed: entry.floatingAllowed ?? isAirborneLike({ id }),
        sourceTag: baseTag,
        _isSecondaryPart: k > 0,
      });
    }
  }

  return {
    objects,
    environment: normalizedIR.meta?.environment ?? opts.environment ?? 'coastal',
    camera: normalizedIR.meta?.camera ?? opts.camera ?? null,
    constraints: evalIR.layout?.constraints ?? [],
    pins: Object.values(evalIR.pins || {}),
    _ir: normalizedIR,
    _solved: solved,
  };
}

// ============================================================================
// Exact Mesh Geometry Validation Helpers (TOOL-4)
// ============================================================================
function checkMeshIntegrity(obj, pushDiag) {
  const mesh = obj.mesh;
  if (!mesh || !mesh.positions || mesh.positions.length < 9) {
    pushDiag(
      'error',
      'MISSING_MESH',
      obj.id,
      obj.sourceTag,
      `Object "${obj.id}" has missing or empty mesh positions`,
      'Assign a valid MeshData from @gelatin/engine/geom (positions & indices)'
    );
    return { valid: false, finite: false, validIndices: false };
  }

  const p = mesh.positions;
  const vertCount = Math.floor(p.length / 3);
  let finite = true;

  // Check ALL vertex positions (never sample!)
  for (let k = 0; k < p.length; k++) {
    if (!Number.isFinite(p[k])) {
      finite = false;
      pushDiag(
        'error',
        'NON_FINITE_GEOMETRY',
        obj.id,
        obj.sourceTag,
        `Object "${obj.id}" mesh contains NaN/Infinity in vertex positions (float index ${k})`,
        'Ensure procedural generator inputs (radii, divisions, bounds) are positive and finite'
      );
      break;
    }
  }

  // Check ALL vertex normals (non-finite & zero-length)
  let normalsValid = true;
  if (mesh.normals && mesh.normals.length > 0) {
    const n = mesh.normals;
    let nonFiniteNormal = false;
    let zeroNormalCount = 0;
    for (let k = 0; k < n.length; k++) {
      if (!Number.isFinite(n[k])) {
        nonFiniteNormal = true;
        break;
      }
    }
    if (nonFiniteNormal) {
      normalsValid = false;
      pushDiag(
        'error',
        'NON_FINITE_GEOMETRY',
        obj.id,
        obj.sourceTag,
        `Object "${obj.id}" mesh contains NaN/Infinity in vertex normals`,
        'Recompute normals via geom.computeNormals(positions, indices)'
      );
    } else {
      const nVerts = Math.floor(n.length / 3);
      for (let i = 0; i < nVerts; i++) {
        const nx = n[i * 3], ny = n[i * 3 + 1], nz = n[i * 3 + 2];
        if (nx * nx + ny * ny + nz * nz < 1e-10) zeroNormalCount++;
      }
      if (zeroNormalCount > 0 && (zeroNormalCount >= 3 || zeroNormalCount / Math.max(1, nVerts) > 0.05)) {
        normalsValid = false;
        pushDiag(
          'error',
          'NORMAL',
          obj.id,
          obj.sourceTag,
          `Object "${obj.id}" mesh has ${zeroNormalCount}/${nVerts} zero-length vertex normal(s)`,
          'Recompute unit vertex normals via geom.computeNormals(positions, indices)'
        );
      }
    }
  }

  // Check ALL triangle indices are valid integers within [0, vertCount)
  let validIndices = true;
  const idx = mesh.indices;
  if (idx) {
    if (idx.length < 3) {
      validIndices = false;
      pushDiag(
        'error',
        'MISSING_MESH',
        obj.id,
        obj.sourceTag,
        `Object "${obj.id}" mesh has fewer than 3 indices`,
        'Provide at least one valid triangle in mesh.indices'
      );
    } else {
      for (let k = 0; k < idx.length; k++) {
        const vi = idx[k];
        if (!Number.isInteger(vi) || vi < 0 || vi >= vertCount) {
          validIndices = false;
          pushDiag(
            'error',
            'INDEX',
            obj.id,
            obj.sourceTag,
            `Object "${obj.id}" mesh has out-of-range index ${vi} at indices[${k}] (vertexCount=${vertCount})`,
            `Ensure every triangle index is an integer in [0, ${vertCount - 1}]`
          );
          break;
        }
      }
    }
  }

  // Inside-out / inverted triangle winding check (only when positions & indices are valid)
  if (finite && validIndices && idx && idx.length >= 12) {
    checkMeshWinding(obj, mesh, normalsValid, pushDiag);
  }

  return { valid: finite && validIndices, finite, validIndices };
}

function checkMeshWinding(obj, mesh, hasValidNormals, pushDiag) {
  const p = mesh.positions;
  const idx = mesh.indices;
  const n = hasValidNormals ? mesh.normals : null;
  const triCount = Math.floor(idx.length / 3);

  // 1. Check geometric triangle normal agreement with stored vertex normals
  let agree = 0;
  let disagree = 0;
  const lb = obj.localBounds;
  const cx = lb?.center?.[0] ?? 0, cy = lb?.center?.[1] ?? 0, cz = lb?.center?.[2] ?? 0;
  const diag = Math.max(1e-4, lb?.radius ? lb.radius * 2 : 1);
  const quant = 1 / (diag * 1e-4);

  // Also compute signed volume & quantized boundary edge closure (for meshes <= 40k tris)
  const checkClosure = triCount <= 40_000;
  const edgeCounts = checkClosure ? new Map() : null;
  let signedVol6 = 0;

  const qKey = (vi) => {
    const o = vi * 3;
    return `${Math.round(p[o] * quant)},${Math.round(p[o + 1] * quant)},${Math.round(p[o + 2] * quant)}`;
  };

  for (let t = 0; t < triCount; t++) {
    const a = idx[t * 3], b = idx[t * 3 + 1], c = idx[t * 3 + 2];
    const ax = p[a * 3], ay = p[a * 3 + 1], az = p[a * 3 + 2];
    const bx = p[b * 3], by = p[b * 3 + 1], bz = p[b * 3 + 2];
    const cxp = p[c * 3], cyp = p[c * 3 + 1], czp = p[c * 3 + 2];

    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cxp - ax, e2y = cyp - ay, e2z = czp - az;
    const gx = e1y * e2z - e1z * e2y;
    const gy = e1z * e2x - e1x * e2z;
    const gz = e1x * e2y - e1y * e2x;
    const gl = Math.hypot(gx, gy, gz);

    if (gl > 1e-12 && n) {
      const nx = n[a * 3] + n[b * 3] + n[c * 3];
      const ny = n[a * 3 + 1] + n[b * 3 + 1] + n[c * 3 + 1];
      const nz = n[a * 3 + 2] + n[b * 3 + 2] + n[c * 3 + 2];
      const nl = Math.hypot(nx, ny, nz);
      if (nl > 1e-6) {
        const dot = (gx * nx + gy * ny + gz * nz) / (gl * nl);
        if (dot > 0.1) agree++;
        else if (dot < -0.1) disagree++;
      }
    }

    if (checkClosure) {
      const rx0 = ax - cx, ry0 = ay - cy, rz0 = az - cz;
      const rx1 = bx - cx, ry1 = by - cy, rz1 = bz - cz;
      const rx2 = cxp - cx, ry2 = cyp - cy, rz2 = czp - cz;
      signedVol6 +=
        rx0 * (ry1 * rz2 - rz1 * ry2) +
        ry0 * (rz1 * rx2 - rx1 * rz2) +
        rz0 * (rx1 * ry2 - ry1 * rx2);

      const ka = qKey(a), kb = qKey(b), kc = qKey(c);
      if (ka !== kb) {
        const fwd = `${ka}>${kb}`, rev = `${kb}>${ka}`;
        const rc = edgeCounts.get(rev) || 0;
        if (rc > 0) edgeCounts.set(rev, rc - 1);
        else edgeCounts.set(fwd, (edgeCounts.get(fwd) || 0) + 1);
      }
      if (kb !== kc) {
        const fwd = `${kb}>${kc}`, rev = `${kc}>${kb}`;
        const rc = edgeCounts.get(rev) || 0;
        if (rc > 0) edgeCounts.set(rev, rc - 1);
        else edgeCounts.set(fwd, (edgeCounts.get(fwd) || 0) + 1);
      }
      if (kc !== ka) {
        const fwd = `${kc}>${ka}`, rev = `${ka}>${kc}`;
        const rc = edgeCounts.get(rev) || 0;
        if (rc > 0) edgeCounts.set(rev, rc - 1);
        else edgeCounts.set(fwd, (edgeCounts.get(fwd) || 0) + 1);
      }
    }
  }

  let inverted = false;
  let reason = '';
  if (agree + disagree >= 4 && disagree / (agree + disagree) > 0.75) {
    inverted = true;
    reason = `${disagree}/${agree + disagree} triangles are wound opposite to vertex normals`;
  } else if (checkClosure && edgeCounts) {
    let unmatched = 0;
    for (const v of edgeCounts.values()) unmatched += v;
    const bboxVol = Math.max(1e-12, (lb?.size?.[0] ?? 1) * (lb?.size?.[1] ?? 1) * (lb?.size?.[2] ?? 1));
    // Strictly closed watertight solid (0 boundary half-edges) with negative signed volume
    if (unmatched === 0 && signedVol6 < -1e-6 * bboxVol) {
      inverted = true;
      reason = `closed solid has negative signed volume (${(signedVol6 / 6).toExponential(2)})`;
    }
  }

  if (inverted) {
    pushDiag(
      'error',
      'INSIDE_OUT',
      obj.id,
      obj.sourceTag,
      `Object "${obj.id}" mesh has inverted (inside-out) triangle winding (${reason})`,
      'Flip triangle winding to outward right-handed CCW order (swap indices[k+1] and indices[k+2])'
    );
  }
}

// ============================================================================
// Exact Triangle-Triangle & Containment Mesh Intersection Test (TOOL-4)
// Eliminates OBB false alarms on hollow/concentric assemblies (rings, bowls, nuts, watch case)
// ============================================================================
function getWorldMeshPositions(obj) {
  if (obj._worldPositions) return obj._worldPositions;
  const p = obj.mesh?.positions;
  if (!p) return null;
  const m = obj.matrix;
  const wp = new Float32Array(p.length);
  const n = Math.floor(p.length / 3);
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const x = p[o], y = p[o + 1], z = p[o + 2];
    wp[o] = m[0] * x + m[4] * y + m[8] * z + m[12];
    wp[o + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    wp[o + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
  }
  obj._worldPositions = wp;
  return wp;
}

function segmentTriangleIntersect(p0x, p0y, p0z, p1x, p1y, p1z, ax, ay, az, bx, by, bz, cx, cy, cz) {
  const dx = p1x - p0x, dy = p1y - p0y, dz = p1z - p0z;
  const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
  const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
  const hx = dy * e2z - dz * e2y;
  const hy = dz * e2x - dx * e2z;
  const hz = dx * e2y - dy * e2x;
  const a = e1x * hx + e1y * hy + e1z * hz;
  if (a > -1e-9 && a < 1e-9) return false;
  const f = 1 / a;
  const sx = p0x - ax, sy = p0y - ay, sz = p0z - az;
  const u = f * (sx * hx + sy * hy + sz * hz);
  if (u < 1e-4 || u > 1 - 1e-4) return false;
  const qx = sy * e1z - sz * e1y;
  const qy = sz * e1x - sx * e1z;
  const qz = sx * e1y - sy * e1x;
  const v = f * (dx * qx + dy * qy + dz * qz);
  if (v < 1e-4 || u + v > 1 - 1e-4) return false;
  const t = f * (e2x * qx + e2y * qy + e2z * qz);
  return t > 1e-4 && t < 1 - 1e-4;
}

function rayHitsMeshParity(ox, oy, oz, dx, dy, dz, wp, idx) {
  let hits = 0;
  for (let i = 0; i < idx.length; i += 3) {
    const i0 = idx[i] * 3, i1 = idx[i + 1] * 3, i2 = idx[i + 2] * 3;
    const ax = wp[i0], ay = wp[i0 + 1], az = wp[i0 + 2];
    const e1x = wp[i1] - ax, e1y = wp[i1 + 1] - ay, e1z = wp[i1 + 2] - az;
    const e2x = wp[i2] - ax, e2y = wp[i2 + 1] - ay, e2z = wp[i2 + 2] - az;
    const hx = dy * e2z - dz * e2y;
    const hy = dz * e2x - dx * e2z;
    const hz = dx * e2y - dy * e2x;
    const a = e1x * hx + e1y * hy + e1z * hz;
    if (a > -1e-10 && a < 1e-10) continue;
    const f = 1 / a;
    const sx = ox - ax, sy = oy - ay, sz = oz - az;
    const u = f * (sx * hx + sy * hy + sz * hz);
    if (u < 0 || u > 1) continue;
    const qx = sy * e1z - sz * e1y;
    const qy = sz * e1x - sx * e1z;
    const qz = sx * e1y - sy * e1x;
    const v = f * (dx * qx + dy * qy + dz * qz);
    if (v < 0 || u + v > 1) continue;
    const t = f * (e2x * qx + e2y * qy + e2z * qz);
    if (t > 1e-6) hits++;
  }
  return (hits & 1) === 1;
}

const PROBE_DIRS = [
  [0.73114, 0.51729, 0.44481],
  [-0.41293, 0.81247, 0.41159],
  [0.29183, -0.47129, 0.83228],
];

function isPointInsideMesh(px, py, pz, wp, idx) {
  let odd = 0;
  for (let d = 0; d < 3; d++) {
    const dir = PROBE_DIRS[d];
    if (rayHitsMeshParity(px, py, pz, dir[0], dir[1], dir[2], wp, idx)) odd++;
  }
  return odd >= 2;
}

function collectOverlapTriangles(wp, idx, minX, minY, minZ, maxX, maxY, maxZ) {
  const tris = [];
  for (let i = 0; i < idx.length; i += 3) {
    const i0 = idx[i] * 3, i1 = idx[i + 1] * 3, i2 = idx[i + 2] * 3;
    const x0 = wp[i0], y0 = wp[i0 + 1], z0 = wp[i0 + 2];
    const x1 = wp[i1], y1 = wp[i1 + 1], z1 = wp[i1 + 2];
    const x2 = wp[i2], y2 = wp[i2 + 1], z2 = wp[i2 + 2];
    const txMax = Math.max(x0, x1, x2), txMin = Math.min(x0, x1, x2);
    if (txMax < minX || txMin > maxX) continue;
    const tyMax = Math.max(y0, y1, y2), tyMin = Math.min(y0, y1, y2);
    if (tyMax < minY || tyMin > maxY) continue;
    const tzMax = Math.max(z0, z1, z2), tzMin = Math.min(z0, z1, z2);
    if (tzMax < minZ || tzMin > maxZ) continue;
    tris.push([x0, y0, z0, x1, y1, z1, x2, y2, z2, txMin, txMax, tyMin, tyMax, tzMin, tzMax]);
  }
  return tris;
}

function testTrianglePairHit(a, b) {
  if (a[10] < b[9] || b[10] < a[9] || a[12] < b[11] || b[12] < a[11] || a[14] < b[13] || b[14] < a[13]) return false;
  return (
    segmentTriangleIntersect(a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]) ||
    segmentTriangleIntersect(a[3], a[4], a[5], a[6], a[7], a[8], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]) ||
    segmentTriangleIntersect(a[6], a[7], a[8], a[0], a[1], a[2], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]) ||
    segmentTriangleIntersect(b[0], b[1], b[2], b[3], b[4], b[5], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]) ||
    segmentTriangleIntersect(b[3], b[4], b[5], b[6], b[7], b[8], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]) ||
    segmentTriangleIntersect(b[6], b[7], b[8], b[0], b[1], b[2], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8])
  );
}

/**
 * Confirm whether two OBB-overlapping objects genuinely penetrate in 3D triangle geometry.
 * Returns `{ intersects: boolean, coincident: boolean }`.
 */
function confirmMeshInterpenetration(objA, objB) {
  if (!objA._meshValid || !objB._meshValid || !objA.mesh?.indices || !objB.mesh?.indices) {
    return { intersects: true, coincident: false };
  }
  const wa = objA.worldBounds, wb = objB.worldBounds;
  const pad = 1e-4;
  const minX = Math.max(wa.min[0], wb.min[0]) - pad;
  const maxX = Math.min(wa.max[0], wb.max[0]) + pad;
  const minY = Math.max(wa.min[1], wb.min[1]) - pad;
  const maxY = Math.min(wa.max[1], wb.max[1]) + pad;
  const minZ = Math.max(wa.min[2], wb.min[2]) - pad;
  const maxZ = Math.min(wa.max[2], wb.max[2]) + pad;

  const wpA = getWorldMeshPositions(objA);
  const wpB = getWorldMeshPositions(objB);
  const idxA = objA.mesh.indices;
  const idxB = objB.mesh.indices;

  // 1. Detect co-located / z-fighting identical bounds with matching geometry
  const diag = Math.max(1e-3, Math.hypot(wa.size[0], wa.size[1], wa.size[2]), Math.hypot(wb.size[0], wb.size[1], wb.size[2]));
  const tol = diag * 1e-3;
  const boundsMatch =
    Math.abs(wa.min[0] - wb.min[0]) <= tol && Math.abs(wa.max[0] - wb.max[0]) <= tol &&
    Math.abs(wa.min[1] - wb.min[1]) <= tol && Math.abs(wa.max[1] - wb.max[1]) <= tol &&
    Math.abs(wa.min[2] - wb.min[2]) <= tol && Math.abs(wa.max[2] - wb.max[2]) <= tol;

  if (boundsMatch) {
    // Verify at least one vertex of A lies nearly coincident with a vertex of B
    const nA = Math.min(64, Math.floor(wpA.length / 3));
    const nB = Math.floor(wpB.length / 3);
    const stepA = Math.max(1, Math.floor((wpA.length / 3) / nA));
    const tol2 = (tol * 2) ** 2;
    for (let i = 0; i < wpA.length / 3; i += stepA) {
      const ax = wpA[i * 3], ay = wpA[i * 3 + 1], az = wpA[i * 3 + 2];
      for (let j = 0; j < nB; j++) {
        const dx = ax - wpB[j * 3], dy = ay - wpB[j * 3 + 1], dz = az - wpB[j * 3 + 2];
        if (dx * dx + dy * dy + dz * dz <= tol2) {
          return { intersects: true, coincident: true };
        }
      }
    }
  }

  // 2. Collect triangles inside intersection AABB
  const tA = collectOverlapTriangles(wpA, idxA, minX, minY, minZ, maxX, maxY, maxZ);
  const tB = collectOverlapTriangles(wpB, idxB, minX, minY, minZ, maxX, maxY, maxZ);

  // 3. Edge-vs-triangle crossing check (accelerated with 8x8x8 grid when dense)
  if (tA.length > 0 && tB.length > 0) {
    if (tA.length * tB.length <= 120_000) {
      for (let i = 0; i < tA.length; i++) {
        const a = tA[i];
        for (let j = 0; j < tB.length; j++) {
          if (testTrianglePairHit(a, tB[j])) {
            return { intersects: true, coincident: false };
          }
        }
      }
    } else {
      const G = 8;
      const invX = G / Math.max(maxX - minX, 1e-6);
      const invY = G / Math.max(maxY - minY, 1e-6);
      const invZ = G / Math.max(maxZ - minZ, 1e-6);
      const cells = new Map();
      const clampG = (v) => (v < 0 ? 0 : v >= G ? G - 1 : v | 0);
      for (let j = 0; j < tB.length; j++) {
        const b = tB[j];
        const x0 = clampG((b[9] - minX) * invX), x1 = clampG((b[10] - minX) * invX);
        const y0 = clampG((b[11] - minY) * invY), y1 = clampG((b[12] - minY) * invY);
        const z0 = clampG((b[13] - minZ) * invZ), z1 = clampG((b[14] - minZ) * invZ);
        for (let gx = x0; gx <= x1; gx++) {
          for (let gy = y0; gy <= y1; gy++) {
            for (let gz = z0; gz <= z1; gz++) {
              const key = (gx << 6) | (gy << 3) | gz;
              let list = cells.get(key);
              if (!list) { list = []; cells.set(key, list); }
              list.push(b);
            }
          }
        }
      }
      for (let i = 0; i < tA.length; i++) {
        const a = tA[i];
        const x0 = clampG((a[9] - minX) * invX), x1 = clampG((a[10] - minX) * invX);
        const y0 = clampG((a[11] - minY) * invY), y1 = clampG((a[12] - minY) * invY);
        const z0 = clampG((a[13] - minZ) * invZ), z1 = clampG((a[14] - minZ) * invZ);
        for (let gx = x0; gx <= x1; gx++) {
          for (let gy = y0; gy <= y1; gy++) {
            for (let gz = z0; gz <= z1; gz++) {
              const list = cells.get((gx << 6) | (gy << 3) | gz);
              if (!list) continue;
              for (let j = 0; j < list.length; j++) {
                if (testTrianglePairHit(a, list[j])) {
                  return { intersects: true, coincident: false };
                }
              }
            }
          }
        }
      }
    }
  }

  // 4. Full containment test (ray parity from sample surface point of smaller mesh into larger mesh)
  // Correctly distinguishes solid-inside-solid from ball-in-hollow-cup / ring-around-post / plasma-in-hollow-core!
  if (tA.length > 0 && idxB.length <= 60_000) {
    const tri = tA[0];
    const px = (tri[0] + tri[3] + tri[6]) / 3;
    const py = (tri[1] + tri[4] + tri[7]) / 3;
    const pz = (tri[2] + tri[5] + tri[8]) / 3;
    if (isPointInsideMesh(px, py, pz, wpB, idxB)) {
      return { intersects: true, coincident: false };
    }
  }
  if (tB.length > 0 && idxA.length <= 60_000) {
    const tri = tB[0];
    const px = (tri[0] + tri[3] + tri[6]) / 3;
    const py = (tri[1] + tri[4] + tri[7]) / 3;
    const pz = (tri[2] + tri[5] + tri[8]) / 3;
    if (isPointInsideMesh(px, py, pz, wpA, idxA)) {
      return { intersects: true, coincident: false };
    }
  }

  return { intersects: false, coincident: false };
}

// ============================================================================
// Scene Normalization for Linting
// ============================================================================
function extractLintObjects(sceneInput, opts = {}, collectErrors = null) {
  let irDoc = null;
  let solved = null;
  let renderScene = null;
  let rawObjects = [];
  let sceneMaterials = null;
  let constraints = [];
  let pins = [];
  let camera = opts.camera ?? null;
  let sampleHeight = opts.sampleHeight ?? null;
  let extraFields = [];
  let environment = null;
  let lights = null;

  if (isIRDocument(sceneInput)) {
    irDoc = sceneInput;
    renderScene = materializeIRToScene(sceneInput, { ...opts, _collectErrors: collectErrors });
    solved = renderScene._solved;
    rawObjects = renderScene.objects;
    constraints = renderScene.constraints;
    pins = renderScene.pins;
    camera = camera ?? renderScene.camera;
    environment = renderScene.environment ?? sceneInput.meta?.environment ?? null;
  } else if (Array.isArray(sceneInput)) {
    rawObjects = sceneInput;
    renderScene = { objects: sceneInput };
  } else if (sceneInput && typeof sceneInput === 'object') {
    rawObjects = Array.isArray(sceneInput.objects)
      ? sceneInput.objects
      : Array.isArray(sceneInput.nodes)
        ? sceneInput.nodes
        : [];
    sceneMaterials = sceneInput.materials ?? null;
    constraints = sceneInput.constraints ?? sceneInput.layout?.constraints ?? [];
    pins = Array.isArray(sceneInput.pins) ? sceneInput.pins : Object.values(sceneInput.pins || {});
    camera = camera ?? sceneInput.camera ?? null;
    sampleHeight = sampleHeight ?? sceneInput.sampleHeight ?? sceneInput.env?.sampleHeight ?? null;
    extraFields = Array.isArray(sceneInput.fields) ? sceneInput.fields : [];
    environment = sceneInput.environment ?? sceneInput.env ?? null;
    lights = Array.isArray(sceneInput.lights) ? sceneInput.lights : null;
    renderScene = sceneInput;
  }

  const objects = [];
  const primaryIdCounts = new Map();
  const duplicateIds = [];

  for (let i = 0; i < rawObjects.length; i++) {
    const obj = rawObjects[i];
    if (!obj || obj.visible === false) continue;
    const id = String(obj.id ?? obj.name ?? `obj_${i}`);
    const isSecondary = obj._isSecondaryPart === true;

    let uid = id;
    if (!isSecondary) {
      const prevCount = primaryIdCounts.get(id) ?? 0;
      primaryIdCounts.set(id, prevCount + 1);
      if (prevCount > 0) {
        uid = `${id}#dup${prevCount}`;
        duplicateIds.push({ id, index: i, sourceTag: normalizeTag(obj.sourceTag, id, obj.generator ?? 'node') });
      }
    } else {
      uid = `${id}#sub${i}`;
    }

    const mesh = obj.mesh ?? null;
    let localBounds = obj.bounds ?? mesh?.bounds ?? null;
    if (!localBounds && mesh?.positions?.length) {
      localBounds = computeBounds(mesh.positions);
    }
    if (!localBounds && obj.size) {
      const [sx, sy, sz] = obj.size;
      localBounds = {
        min: [-sx * 0.5, -sy * 0.5, -sz * 0.5],
        max: [sx * 0.5, sy * 0.5, sz * 0.5],
        center: [0, 0, 0],
        size: [sx, sy, sz],
        radius: Math.hypot(sx, sy, sz) * 0.5,
      };
    }
    if (!localBounds) {
      localBounds = { min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5], center: [0, 0, 0], size: [1, 1, 1], radius: 0.866 };
    }

    const pos = obj.transform?.pos ?? obj.pos ?? [0, 0, 0];
    const rot = obj.transform?.rot ?? obj.rot ?? [0, 0, 0];
    const scale = obj.transform?.scale ?? obj.scale ?? [1, 1, 1];
    const quat = obj.transform?.quat ?? obj.quat ?? null;
    const matrix = obj.matrix
      ? new Float32Array(obj.matrix)
      : mat4.fromTRS(pos, rot, scale, quat);

    const worldBounds = obj.worldBounds ?? transformBounds(localBounds, matrix);
    const obb = obj.obb ?? computeNodeOBB(localBounds, matrix);

    // Resolve raw material object (preserve original flags like depthWrite / omitted ior)
    let rawMat = null;
    if (obj.material && typeof obj.material === 'object') {
      rawMat = obj.material;
    } else if (Array.isArray(sceneMaterials)) {
      const idx = obj.materialIndex ?? (typeof obj.material === 'number' ? obj.material : null);
      if (idx !== null && sceneMaterials[idx]) rawMat = sceneMaterials[idx];
      else if (typeof obj.material === 'string' || typeof obj.materialId === 'string') {
        const key = obj.material ?? obj.materialId;
        rawMat = sceneMaterials.find((m) => m && (m.id === key || m.name === key)) ?? null;
      }
    } else if (sceneMaterials && typeof sceneMaterials === 'object') {
      const key = obj.material ?? obj.materialId ?? obj.materialIndex;
      if (key !== undefined && sceneMaterials[key]) rawMat = sceneMaterials[key];
    }

    const layer = obj.layer ?? rawMat?.layer ?? ((rawMat?.transmission ?? 0) > 0.05 ? 'glass' : 'opaque');
    const sourceTag = normalizeTag(obj.sourceTag ?? rawMat?.sourceTag, id, obj.generator ?? 'node');

    objects.push({
      id,
      uid,
      index: i,
      isSecondary,
      mesh,
      localBounds,
      worldBounds,
      obb,
      matrix,
      pos,
      rot,
      scale,
      instances: Array.isArray(obj.instances) ? obj.instances : null,
      material: rawMat,
      layer,
      collidable: obj.collidable !== false,
      allowOverlap: obj.allowOverlap === true,
      ignorePinClearance: obj.ignorePinClearance === true,
      isGround: obj.isGround === true || isGroundLike({ ...obj, id, layer }),
      floatingAllowed: obj.floatingAllowed === true || (obj.floatingAllowed !== false && isAirborneLike({ ...obj, id })),
      fieldGraph: obj.fieldGraph ?? null,
      sourceTag,
      raw: obj,
      _meshValid: false,
      _worldPositions: null,
    });
  }

  return {
    irDoc,
    solved,
    renderScene,
    objects,
    duplicateIds,
    sceneMaterials,
    constraints,
    pins,
    camera,
    sampleHeight,
    extraFields,
    environment,
    lights,
  };
}

// ============================================================================
// Automatic Physical, Spatial & Optical Linter
// ============================================================================

/**
 * Run automatic physical, spatial, optical, framing, and static-field lint checks
 * on a Gelatin 4 scene or 4-layer `gelatin.ir.v1` document.
 */
export function lintScene(scene, opts = {}) {
  const diagnostics = [];
  const pushDiag = (severity, code, semanticId, sourceTag, message, fixHint) => {
    diagnostics.push({
      severity,
      code,
      semanticId: semanticId ?? null,
      sourceTag: sourceTag ?? (semanticId ? makeSourceTag(semanticId) : null),
      message,
      fixHint,
    });
  };

  const budgets = { ...DEFAULT_BUDGETS, ...(opts.budgets || {}) };
  const overlapTolerance = opts.overlapTolerance ?? 1e-3;
  const groundTolerance = opts.groundTolerance ?? 0.04;
  const floatThreshold = opts.floatThreshold ?? 0.08;
  const hoistThreshold = opts.hoistThreshold ?? budgets.hoistThreshold;

  const finalize = (objectCount = 0, triangleCount = 0, coverage = null) => {
    let errors = 0, warnings = 0, hints = 0;
    for (const d of diagnostics) {
      if (d.severity === 'error') errors++;
      else if (d.severity === 'warn') warnings++;
      else hints++;
    }
    const status = errors > 0 ? 'error' : warnings > 0 ? 'warn' : 'ok';
    return {
      status,
      summary: {
        errors,
        warnings,
        hints,
        total: diagnostics.length,
        objectCount,
        triangleCount,
        sceneCoveragePercent: coverage ? coverage.sceneCoveragePercent : null,
      },
      diagnostics,
      coverage,
    };
  };

  // 0a. Root type & document shape checks (TOOL-2)
  if (!scene || typeof scene !== 'object') {
    pushDiag(
      'error',
      'IR_INVALID_ROOT',
      null,
      null,
      `Expected a Gelatin scene or IR object, got ${scene === null ? 'null' : typeof scene}`,
      `Provide a scene { objects: [...] } or IR document matching schema "${IR_SCHEMA}"`
    );
    return finalize(0, 0, null);
  }

  const isIR = isIRDocument(scene);
  const irMatErrors = [];

  if (isIR) {
    const schemaDiags = validateIRDocument(scene, { maxParts: budgets.maxParts });
    for (const d of schemaDiags) diagnostics.push(d);
  } else if (Array.isArray(scene)) {
    if (scene.length === 0) {
      pushDiag(
        'error',
        'EMPTY_SCENE',
        null,
        null,
        'Scene array contains 0 objects',
        'Provide at least one scene object with { id, mesh, material }'
      );
      return finalize(0, 0, null);
    }
  } else {
    // Plain non-IR object: must have objects or nodes array
    const hasObjects = Array.isArray(scene.objects) || Array.isArray(scene.nodes);
    if (!hasObjects) {
      const keys = Object.keys(scene);
      if (keys.length === 0) {
        pushDiag(
          'error',
          'EMPTY_SCENE',
          null,
          null,
          'Empty object {} has neither IR "base" nor scene "objects"',
          `Provide a scene { objects: [...] } or IR document { schema: "${IR_SCHEMA}", base: {...}, layout: { constraints: [] } }`
        );
      } else {
        const hintKey = keys.includes('meshes') ? ' Did you mean "objects"?' : '';
        pushDiag(
          'error',
          'INVALID_SCENE_SHAPE',
          null,
          null,
          `Unrecognized document shape: found key(s) [${keys.join(', ')}] but no "objects", "nodes", or IR "base".${hintKey}`,
          `Use { objects: [...] } for a runtime scene or { schema: "${IR_SCHEMA}", base: {...}, layout: { constraints: [] } } for IR`
        );
      }
      return finalize(0, 0, null);
    }
    if ((scene.objects ?? scene.nodes).length === 0) {
      pushDiag(
        'error',
        'EMPTY_SCENE',
        null,
        null,
        'Scene contains 0 objects',
        'Add at least one object via scene.add(id, mesh, material)'
      );
      return finalize(0, 0, null);
    }
  }

  const ctx = extractLintObjects(scene, opts, irMatErrors);
  // Avoid duplicating errors already reported by validateIRDocument
  const existingErrorMsgs = new Set(diagnostics.map((d) => `${d.semanticId}|${d.message}`));
  for (const d of irMatErrors) {
    if (!existingErrorMsgs.has(`${d.semanticId}|${d.message}`)) {
      // Only push GENERATOR_ERROR if validateIRDocument didn't already report an IR_* error for that id
      const alreadyReportedGen = diagnostics.some(
        (x) => x.semanticId === d.semanticId && (x.code.startsWith('IR_') || x.code === 'BUDGET_PARAM_EXCEEDED')
      );
      if (!alreadyReportedGen) diagnostics.push(d);
    }
  }

  const primaryObjects = ctx.objects.filter((o) => !o.isSecondary);

  // Report duplicate primary object IDs (TOOL-4)
  for (const dup of ctx.duplicateIds) {
    pushDiag(
      'error',
      'DUPLICATE',
      dup.id,
      dup.sourceTag,
      `Duplicate object id "${dup.id}" at objects[${dup.index}] (IDs must be unique for picking, transforms, and constraints)`,
      `Assign a distinct semantic id to each object instead of reusing "${dup.id}"`
    );
  }

  // Budget, transform, scale & full mesh integrity checks
  let totalTriangles = 0;
  for (const obj of ctx.objects) {
    if (obj.mesh?.indices) totalTriangles += Math.floor(obj.mesh.indices.length / 3);

    const hasBadTransform =
      isNonFiniteVec(obj.pos) || isNonFiniteVec(obj.rot) || isNonFiniteVec(obj.scale) || isNonFiniteVec(obj.matrix);
    if (hasBadTransform) {
      pushDiag(
        'error',
        'NON_FINITE_VALUE',
        obj.id,
        obj.sourceTag,
        `Object "${obj.id}" has NaN/Infinity in transform matrix`,
        'Check transform pos/rot/scale math for division by zero or undefined inputs'
      );
    } else if (!obj.isSecondary) {
      // Scale checks: zero scale, negative scale, extreme unit error
      const sx = obj.scale?.[0] ?? 1, sy = obj.scale?.[1] ?? 1, sz = obj.scale?.[2] ?? 1;
      const m = obj.matrix;
      const col0 = Math.hypot(m[0], m[1], m[2]);
      const col1 = Math.hypot(m[4], m[5], m[6]);
      const col2 = Math.hypot(m[8], m[9], m[10]);
      const det3 =
        m[0] * (m[5] * m[10] - m[6] * m[9]) -
        m[4] * (m[1] * m[10] - m[2] * m[9]) +
        m[8] * (m[1] * m[6] - m[2] * m[5]);

      if (Math.abs(sx) < 1e-9 || Math.abs(sy) < 1e-9 || Math.abs(sz) < 1e-9 || col0 < 1e-9 || col1 < 1e-9 || col2 < 1e-9) {
        pushDiag(
          'error',
          'SCALE',
          obj.id,
          obj.sourceTag,
          `Object "${obj.id}" has degenerate zero scale [${sx}, ${sy}, ${sz}]`,
          'Use strictly positive non-zero scale on all 3 axes'
        );
      } else if (sx < 0 || sy < 0 || sz < 0 || det3 < -1e-9) {
        pushDiag(
          'warn',
          'SCALE',
          obj.id,
          obj.sourceTag,
          `Object "${obj.id}" has negative scale [${sx}, ${sy}, ${sz}], which flips face winding and normals`,
          'Use positive scale values and mirror geometry explicitly if needed'
        );
      }

      if (!obj.isGround && obj.layer !== 'water') {
        const maxDim = Math.max(obj.worldBounds.size[0], obj.worldBounds.size[1], obj.worldBounds.size[2]);
        if (Number.isFinite(maxDim) && maxDim > 1000) {
          pushDiag(
            'warn',
            'SCALE',
            obj.id,
            obj.sourceTag,
            `Object "${obj.id}" spans ${maxDim.toFixed(1)}m (> 1 km) — possible unit mismatch (e.g. millimetres entered as metres)`,
            'Gelatin 4 uses metres; verify object dimensions and transform.scale'
          );
        }
      }
    }

    const integrity = checkMeshIntegrity(obj, pushDiag);
    obj._meshValid = integrity.valid && !hasBadTransform;
  }

  if (primaryObjects.length > budgets.maxParts) {
    pushDiag(
      'warn',
      'BUDGET_PARTS_EXCEEDED',
      null,
      null,
      `Scene has ${primaryObjects.length} named parts (recommended limit <= ${budgets.maxParts})`,
      'Use packCompactScatter() for repeated foliage/props to keep draw and scene graph budgets tight'
    );
  }
  if (totalTriangles > budgets.maxTriangles) {
    pushDiag(
      'warn',
      'BUDGET_TRIANGLES_EXCEEDED',
      null,
      null,
      `Scene triangle count (${totalTriangles}) exceeds budget (${budgets.maxTriangles})`,
      'Reduce SDF resolution or primitive tessellation segments on background meshes'
    );
  }

  // Collect intentionally contacting / constrained pairs from layout constraints & socket pins
  const pairKey = (a, b) => (a < b ? `${a}|${b}` : `${b}|${a}`);
  const contactPairs = new Set();
  const constraintAdj = new Map();
  const addAdj = (a, b) => {
    if (!a || !b || a === b) return;
    if (!constraintAdj.has(a)) constraintAdj.set(a, new Set());
    if (!constraintAdj.has(b)) constraintAdj.set(b, new Set());
    constraintAdj.get(a).add(b);
    constraintAdj.get(b).add(a);
  };

  const groundedByConstraint = new Set();
  for (const c of ctx.constraints) {
    if (!c) continue;
    if (c.kind === 'ground' && c.subject) groundedByConstraint.add(c.subject);
    if (c.subject && typeof c.target === 'string' &&
      (c.kind === 'on' || c.kind === 'against' || c.kind === 'coaxial' || c.kind === 'tangent' || c.kind === 'revolute')) {
      contactPairs.add(pairKey(c.subject, c.target));
      addAdj(c.subject, c.target);
    }
    if (c.kind === 'span' && c.subject) {
      groundedByConstraint.add(c.subject);
      if (c.from?.node) { contactPairs.add(pairKey(c.subject, c.from.node)); addAdj(c.subject, c.from.node); }
      if (c.to?.node) { contactPairs.add(pairKey(c.subject, c.to.node)); addAdj(c.subject, c.to.node); }
    }
  }

  const worldPinnedIds = new Set();
  for (const pin of ctx.pins) {
    if (!pin) continue;
    const pid = pin.target ?? pin.nodeId ?? pin.id;
    if (pin.space === 'world') worldPinnedIds.add(pid);
    if (pin.space === 'socket' && typeof pin.socket === 'string' && pin.socket.includes('.')) {
      const hostId = pin.socket.slice(0, pin.socket.lastIndexOf('.'));
      contactPairs.add(pairKey(pid, hostId));
      addAdj(pid, hostId);
    }
  }

  const objById = new Map();
  for (const o of primaryObjects) {
    if (!objById.has(o.id)) objById.set(o.id, o);
  }

  // 1. Report any solver-level kinematic / clearance conflicts directly (if IR evaluated)
  const reportedPinViolations = new Set();
  const reportedOverlapPairs = new Set();

  if (ctx.solved?.conflicts?.length) {
    for (const cf of ctx.solved.conflicts) {
      if (cf.code === 'PIN_CLEARANCE_VIOLATION') {
        const key = `${cf.pinId}|${cf.offenderId}`;
        reportedPinViolations.add(key);
        const offender = objById.get(cf.offenderId);
        pushDiag(
          'error',
          'PIN_CLEARANCE_VIOLATION',
          cf.offenderId,
          offender?.sourceTag ?? makeSourceTag(cf.offenderId),
          cf.message,
          `Run planPatch() to apply asymmetric_expand or rebind_pin away from pinned "${cf.pinNodeId}" (clear >= ${cf.requiredClearance}m)`
        );
      } else if (cf.code === 'OBB_OVERLAP') {
        const aObj = objById.get(cf.nodeA);
        const bObj = objById.get(cf.nodeB);
        if (aObj && bObj && aObj._meshValid && bObj._meshValid) {
          const hit = confirmMeshInterpenetration(aObj, bObj);
          if (!hit.intersects) continue;
        }
        reportedOverlapPairs.add(pairKey(cf.nodeA, cf.nodeB));
        const pv = cf.penetrationVector ?? [0, 0, 0];
        pushDiag(
          'error',
          'OBB_INTERPENETRATION',
          cf.nodeA,
          aObj?.sourceTag ?? makeSourceTag(cf.nodeA),
          cf.message,
          `Separate "${cf.nodeB}" by [${pv.map((v) => Number(v.toFixed(3))).join(', ')}] or use constrain.against()/constrain.clearance()`
        );
      } else {
        const sem = cf.subject ?? cf.gearA ?? cf.nodeA ?? null;
        const targetObj = sem ? objById.get(sem) : null;
        pushDiag(
          cf.severity ?? 'error',
          cf.code ?? 'CONSTRAINT_CONFLICT',
          sem,
          targetObj?.sourceTag ?? (sem ? makeSourceTag(sem) : null),
          cf.message ?? `Constraint conflict: ${cf.code}`,
          'Adjust constraint parameters or gear pitch/phase via constrain.tangent() / constrain.clearance()'
        );
      }
    }
  }

  // 2. Pin clearance checks (for runtime scenes that did not run evaluateIR)
  if (!ctx.solved && ctx.pins.length > 0) {
    for (const pin of ctx.pins) {
      const clearanceRadius = pin?.clearanceRadius ?? 0;
      if (clearanceRadius <= 0) continue;
      const pinId = pin.id ?? pin.target;
      const pinNodeId = pin.target ?? pin.nodeId ?? pin.id;
      const pinNode = objById.get(pinNodeId);
      const pinPos = pin.space === 'world' && pin.worldPos
        ? pin.worldPos
        : (pinNode ? pinNode.pos : null);
      if (!pinPos) continue;
      const attachedHostId = pin.space === 'socket' && typeof pin.socket === 'string' && pin.socket.includes('.')
        ? pin.socket.slice(0, pin.socket.lastIndexOf('.'))
        : null;

      for (const other of primaryObjects) {
        if (other.id === pinNodeId || other.id === attachedHostId) continue;
        if (!other.collidable || other.ignorePinClearance || other.isGround) continue;
        const pinMinY = pinNode ? pinNode.worldBounds.min[1] : pinPos[1] - clearanceRadius;
        const pinMaxY = pinNode ? pinNode.worldBounds.max[1] : pinPos[1] + clearanceRadius;
        if (other.worldBounds.max[1] < pinMinY - clearanceRadius || other.worldBounds.min[1] > pinMaxY + clearanceRadius) continue;

        const check = testObbPinClearance(other.obb, pinPos, clearanceRadius, { horizontalOnly: true });
        if (check.violated) {
          reportedPinViolations.add(`${pinId}|${other.id}`);
          pushDiag(
            'error',
            'PIN_CLEARANCE_VIOLATION',
            other.id,
            other.sourceTag,
            `Object "${other.id}" violates clearance (${clearanceRadius.toFixed(3)}m) of pinned "${pinNodeId}" (distance=${check.distance.toFixed(3)}m, penetration=${check.penetrationDepth.toFixed(3)}m)`,
            `Shift "${other.id}" by [${check.penetrationVector.map((v) => Number(v.toFixed(3))).join(', ')}] or rebind pin "${pinId}" to a socket`
          );
        }
      }
    }
  }

  // 3. Interpenetrating OBBs confirmed with exact triangle-triangle + containment tests (TOOL-4)
  if (opts.checkOverlaps !== false) {
    for (let i = 0; i < primaryObjects.length; i++) {
      const a = primaryObjects[i];
      if (!a.collidable || a.allowOverlap || a.isGround || a.layer === 'water' || !a._meshValid) continue;
      for (let j = i + 1; j < primaryObjects.length; j++) {
        const b = primaryObjects[j];
        if (!b.collidable || b.allowOverlap || b.isGround || b.layer === 'water' || !b._meshValid) continue;
        const pk = pairKey(a.uid, b.uid);
        const semPk = pairKey(a.id, b.id);
        if ((a.id !== b.id && contactPairs.has(semPk)) || reportedOverlapPairs.has(pk) || (a.id !== b.id && reportedOverlapPairs.has(semPk))) continue;
        if (reportedPinViolations.has(`${a.id}|${b.id}`) || reportedPinViolations.has(`${b.id}|${a.id}`)) continue;

        // Fast AABB broadphase reject
        const wa = a.worldBounds, wb = b.worldBounds;
        if (
          wa.max[0] <= wb.min[0] + overlapTolerance || wb.max[0] <= wa.min[0] + overlapTolerance ||
          wa.max[1] <= wb.min[1] + overlapTolerance || wb.max[1] <= wa.min[1] + overlapTolerance ||
          wa.max[2] <= wb.min[2] + overlapTolerance || wb.max[2] <= wa.min[2] + overlapTolerance
        ) {
          continue;
        }

        const sat = testObbOverlap(a.obb, b.obb, overlapTolerance);
        if (!sat.overlaps) continue;

        // Confirm real mesh triangle intersection / containment (eliminates hollow/concentric OBB false alarms!)
        const hit = confirmMeshInterpenetration(a, b);
        if (!hit.intersects) continue;

        reportedOverlapPairs.add(pk);
        const pv = sat.penetrationVector.map((v) => Number(v.toFixed(3)));
        // Exact co-located z-fighting is an error; general unconstrained mesh contact is a hint
        // (avoids false errors on deliberate mechanical joins like wheels-on-axle or watch press-fits)
        const sev = hit.coincident ? 'error' : 'hint';
        const kindLabel = hit.coincident ? 'Coincident z-fighting overlap' : 'Mesh interpenetration';
        pushDiag(
          sev,
          'OBB_INTERPENETRATION',
          a.id,
          a.sourceTag,
          `${kindLabel} between "${a.id}" and "${b.id}" (depth=${sat.penetrationDepth.toFixed(4)}m)`,
          `Translate "${b.id}" by [${pv.join(', ')}] or set allowOverlap: true if this join is intentional`
        );
      }
    }
  }

  // 4. Floating / Disconnected Geometry, Ungrounded Objects, Sunk Solids & Floating Scatter
  if (opts.checkGrounding !== false && primaryObjects.length > 0) {
    const groundObjects = primaryObjects.filter((o) => o.isGround && o.layer !== 'water');

    const getSupportGroundInfo = (cx, cz, excludeUid = null) => {
      if (typeof ctx.sampleHeight === 'function') {
        return { y: ctx.sampleHeight(cx, cz), hasExplicitFlatGround: true, hasExplicitGround: true };
      }
      let bestY = null;
      let bestIsFlat = false;
      for (const g of groundObjects) {
        if (g.uid === excludeUid) continue;
        if (cx >= g.worldBounds.min[0] - 0.05 && cx <= g.worldBounds.max[0] + 0.05 &&
            cz >= g.worldBounds.min[2] - 0.05 && cz <= g.worldBounds.max[2] + 0.05) {
          if (bestY === null || g.worldBounds.max[1] > bestY) {
            bestY = g.worldBounds.max[1];
            bestIsFlat = (g.worldBounds.max[1] - g.worldBounds.min[1]) < 0.05;
          }
        }
      }
      if (bestY !== null) return { y: bestY, hasExplicitFlatGround: bestIsFlat, hasExplicitGround: true };
      return { y: opts.groundY ?? 0, hasExplicitFlatGround: false, hasExplicitGround: false };
    };

    const getSupportGroundY = (obj) => getSupportGroundInfo(obj.worldBounds.center[0], obj.worldBounds.center[2], obj.uid).y;

    // Build support graph: edge (a <-> b) if AABB/OBB surfaces touch or overlap within contactTol
    const contactTol = opts.contactTolerance ?? 0.05;
    const supportAdj = new Map();
    for (const o of primaryObjects) {
      const init = new Set();
      for (const cid of constraintAdj.get(o.id) || []) {
        const targetObj = objById.get(cid);
        if (targetObj) init.add(targetObj.uid);
      }
      supportAdj.set(o.uid, init);
    }

    for (let i = 0; i < primaryObjects.length; i++) {
      const a = primaryObjects[i];
      for (let j = i + 1; j < primaryObjects.length; j++) {
        const b = primaryObjects[j];
        const wa = a.worldBounds, wb = b.worldBounds;
        const gapX = Math.max(0, wa.min[0] - wb.max[0], wb.min[0] - wa.max[0]);
        const gapY = Math.max(0, wa.min[1] - wb.max[1], wb.min[1] - wa.max[1]);
        const gapZ = Math.max(0, wa.min[2] - wb.max[2], wb.min[2] - wa.max[2]);
        if (gapX <= contactTol && gapY <= contactTol && gapZ <= contactTol) {
          supportAdj.get(a.uid).add(b.uid);
          supportAdj.get(b.uid).add(a.uid);
        }
      }
    }

    // Seed grounded set
    const groundedSet = new Set();
    const queue = [];
    const markGrounded = (uid) => {
      if (!groundedSet.has(uid)) {
        groundedSet.add(uid);
        queue.push(uid);
      }
    };

    for (const o of primaryObjects) {
      if (o.isGround || o.floatingAllowed || o.layer === 'water' || worldPinnedIds.has(o.id) || groundedByConstraint.has(o.id)) {
        markGrounded(o.uid);
        continue;
      }
      if (o.instances && o.instances.length > 0) {
        // Instanced objects are checked per-instance below rather than by parent origin
        markGrounded(o.uid);
        continue;
      }
      const gy = getSupportGroundY(o);
      const minY = o.worldBounds.min[1];
      const maxY = o.worldBounds.max[1];
      if (minY <= gy + groundTolerance && maxY >= gy - groundTolerance) {
        markGrounded(o.uid);
      }
    }

    while (queue.length > 0) {
      const curr = queue.shift();
      for (const nxt of supportAdj.get(curr) || []) {
        markGrounded(nxt);
      }
    }

    for (const o of primaryObjects) {
      if (o.isGround || o.floatingAllowed || o.layer === 'water') continue;

      // Check per-instance floating scatter (TOOL-4: scatter instances 3m in the air)
      if (o.instances && o.instances.length > 0) {
        const sampleCount = Math.min(256, o.instances.length);
        const step = Math.max(1, Math.floor(o.instances.length / sampleCount));
        let floatingCount = 0;
        let maxGap = 0;
        let sampleGy = 0;
        for (let k = 0; k < o.instances.length; k += step) {
          const inst = o.instances[k];
          if (!inst || typeof inst !== 'object') continue;
          const ipos = inst.pos ?? inst.transform?.pos ?? [0, 0, 0];
          const irot = inst.rot ?? inst.transform?.rot ?? [0, 0, 0];
          const iscale = inst.scale ?? inst.transform?.scale ?? [1, 1, 1];
          const iquat = inst.quat ?? inst.transform?.quat ?? null;
          const imat = inst.matrix ? new Float32Array(inst.matrix) : mat4.fromTRS(ipos, irot, iscale, iquat);
          const iwb = transformBounds(o.localBounds, imat);
          const gInfo = getSupportGroundInfo(iwb.center[0], iwb.center[2], o.uid);
          const gap = iwb.min[1] - gInfo.y;
          if (gap > floatThreshold) {
            floatingCount++;
            if (gap > maxGap) { maxGap = gap; sampleGy = gInfo.y; }
          }
        }
        if (floatingCount > 0) {
          pushDiag(
            'warn',
            'FLOATING_GEOMETRY',
            o.id,
            o.sourceTag,
            `Instanced object "${o.id}" has ${floatingCount} floating instance(s) (up to ${maxGap.toFixed(3)}m above ground Y=${sampleGy.toFixed(3)}m)`,
            `Sample terrain/floor height for each instance of "${o.id}" so minY rests on the ground surface`
          );
        }
        continue;
      }

      const gInfo = getSupportGroundInfo(o.worldBounds.center[0], o.worldBounds.center[2], o.uid);
      const gy = gInfo.y;
      const gapAboveGround = o.worldBounds.min[1] - gy;

      if (o.worldBounds.max[1] < gy - floatThreshold) {
        pushDiag(
          'warn',
          'BURIED_OBJECT',
          o.id,
          o.sourceTag,
          `Object "${o.id}" lies entirely below ground (top Y=${o.worldBounds.max[1].toFixed(3)}m < ground=${gy.toFixed(3)}m)`,
          `Apply constrain.ground("${o.id}") to place it cleanly on the surface`
        );
        continue;
      }

      // Partially sunk into an explicit flat floor/ground (TOOL-4: box half-sunk in floor)
      if (gInfo.hasExplicitFlatGround && !o.allowOverlap && !groundedByConstraint.has(o.id)) {
        const sinkDepth = gy - o.worldBounds.min[1];
        const objHeight = o.worldBounds.max[1] - o.worldBounds.min[1];
        if (sinkDepth > Math.max(groundTolerance * 2, 0.08) && objHeight > 1e-4 && sinkDepth > objHeight * 0.15) {
          pushDiag(
            'warn',
            'BURIED_OBJECT',
            o.id,
            o.sourceTag,
            `Object "${o.id}" is sunk ${sinkDepth.toFixed(3)}m into floor Y=${gy.toFixed(3)}m (${Math.round((sinkDepth / objHeight) * 100)}% below surface)`,
            `Raise "${o.id}" by +${sinkDepth.toFixed(3)}m or use constrain.ground("${o.id}")`
          );
        }
      }

      if (!groundedSet.has(o.uid) && gapAboveGround > groundTolerance) {
        const neighbors = supportAdj.get(o.uid);
        const isDisconnected = !neighbors || neighbors.size === 0;
        if (isDisconnected && gapAboveGround >= floatThreshold) {
          pushDiag(
            'warn',
            'FLOATING_GEOMETRY',
            o.id,
            o.sourceTag,
            `Object "${o.id}" is floating and disconnected (${gapAboveGround.toFixed(3)}m above ground Y=${gy.toFixed(3)}m with no physical support)`,
            `Add constrain.ground("${o.id}") or constrain.on("${o.id}", "<supportId>")`
          );
        } else {
          pushDiag(
            'warn',
            'UNGROUNDED_OBJECT',
            o.id,
            o.sourceTag,
            `Object "${o.id}" is ungrounded (${gapAboveGround.toFixed(3)}m above ground Y=${gy.toFixed(3)}m without grounded support chain)`,
            `Ground the supporting base object with constrain.ground() or anchor "${o.id}" with constrain.on()`
          );
        }
      }
    }
  }

  // 5. Material Optical, Range, Color & Typo Checks + Static Field Hoist Analysis (TOOL-2, TOOL-4)
  const checkedMaterials = new Set();
  const inspectMaterial = (mat, semanticId, fallbackTag, layerHint = 'opaque') => {
    if (!mat || typeof mat !== 'object') return;
    const matKey = mat.id ? `mat:${mat.id}` : `obj:${semanticId}`;
    if (checkedMaterials.has(matKey)) return;
    checkedMaterials.add(matKey);

    const tag = normalizeTag(mat.sourceTag ?? fallbackTag, semanticId, 'material');

    // 5a. Unknown / misspelled material keys (TOOL-4: colour, rougness)
    for (const k of Object.keys(mat)) {
      if (k.startsWith('_')) continue;
      if (!KNOWN_MATERIAL_KEYS.has(k)) {
        const sug = closestMatch(k, KNOWN_MATERIAL_KEYS, 3);
        pushDiag(
          'warn',
          'UNKNOWN',
          semanticId,
          tag,
          `Unknown material property "${k}" on "${semanticId}"${sug ? ` (did you mean "${sug}"?)` : ''}`,
          sug ? `Rename "${k}" to "${sug}"` : 'Check valid MaterialDesc properties via "gelatin schema material"'
        );
      }
    }

    // 5b. Numeric PBR scalar finiteness & physical range checks
    const checkUnitRange = (prop, val) => {
      if (val === undefined) return;
      if (typeof val !== 'number' || !Number.isFinite(val)) {
        pushDiag(
          'error',
          'NON_FINITE_VALUE',
          semanticId,
          tag,
          `Material "${prop}" on "${semanticId}" must be a finite number, got ${String(val)}`,
          `Set "${prop}" to a finite number in [0, 1]`
        );
      } else if (val < 0 || val > 1) {
        pushDiag(
          'error',
          'RANGE',
          semanticId,
          tag,
          `Material "${prop}"=${val} on "${semanticId}" is out of physical range [0, 1]`,
          `Clamp "${prop}" into [0, 1]`
        );
      }
    };
    checkUnitRange('roughness', mat.roughness);
    checkUnitRange('metallic', mat.metallic);
    checkUnitRange('metalness', mat.metalness);
    checkUnitRange('clearcoat', mat.clearcoat);
    checkUnitRange('clearcoatRoughness', mat.clearcoatRoughness);
    checkUnitRange('transmission', mat.transmission);
    checkUnitRange('opacity', mat.opacity);
    checkUnitRange('alpha', mat.alpha);
    checkUnitRange('alphaCutoff', mat.alphaCutoff);
    checkUnitRange('sss', mat.sss);
    checkUnitRange('subsurface', mat.subsurface);

    if (mat.anisotropy !== undefined) {
      if (typeof mat.anisotropy !== 'number' || !Number.isFinite(mat.anisotropy)) {
        pushDiag('error', 'NON_FINITE_VALUE', semanticId, tag, `Material "anisotropy" on "${semanticId}" must be finite`, 'Set anisotropy in [-0.95, 0.95]');
      } else if (mat.anisotropy < -1 || mat.anisotropy > 1) {
        pushDiag('error', 'RANGE', semanticId, tag, `Material "anisotropy"=${mat.anisotropy} on "${semanticId}" is out of range [-1, 1]`, 'Set anisotropy in [-0.95, 0.95]');
      }
    }

    const layer = mat.layer ?? layerHint ?? 'opaque';
    const metallic = Number.isFinite(Number(mat.metallic ?? mat.metalness ?? 0)) ? Number(mat.metallic ?? mat.metalness ?? 0) : 0;
    const transmission = Number.isFinite(Number(mat.transmission ?? 0)) ? Number(mat.transmission ?? 0) : 0;
    const opacity = mat.opacity !== undefined && Number.isFinite(Number(mat.opacity)) ? Number(mat.opacity) : 1;
    const isTransparent = layer === 'glass' || layer === 'wboit' || transmission > 0.05 || opacity < 0.98 || mat.transparent === true;
    const isGlassLike = layer === 'glass' || transmission > 0.05;

    // 5c. Color validity (NaN / invalid string / negative channels) & luminance checks
    const colorKey = mat.albedo !== undefined ? 'albedo' : mat.baseColor !== undefined ? 'baseColor' : mat.color !== undefined ? 'color' : null;
    const rawColor = colorKey ? mat[colorKey] : undefined;
    let rgb = null;
    if (rawColor !== undefined && rawColor !== null) {
      if (hasNonFiniteColorElement(rawColor)) {
        pushDiag(
          'error',
          'NON_FINITE_VALUE',
          semanticId,
          tag,
          `Material "${colorKey}" on "${semanticId}" contains NaN/Infinity`,
          'Provide finite RGB values [0..1] or a valid "#RRGGBB" sRGB hex string'
        );
      } else {
        rgb = parseLinearRgb(rawColor);
        if (rgb === null) {
          pushDiag(
            'error',
            'INVALID_COLOR',
            semanticId,
            tag,
            `Material "${colorKey}"=${JSON.stringify(rawColor)} on "${semanticId}" is not a valid color`,
            'Use "#RRGGBB" hex string, 0xRRGGBB integer, or [r, g, b] linear tuple'
          );
        } else if (rgb[0] < 0 || rgb[1] < 0 || rgb[2] < 0) {
          pushDiag(
            'error',
            'RANGE',
            semanticId,
            tag,
            `Material "${colorKey}" on "${semanticId}" has negative color component(s)`,
            'Keep RGB color channels >= 0'
          );
        }
      }
    }

    if (mat.emissive !== undefined && mat.emissive !== null) {
      if (hasNonFiniteColorElement(mat.emissive)) {
        pushDiag('error', 'NON_FINITE_VALUE', semanticId, tag, `Material "emissive" on "${semanticId}" contains NaN/Infinity`, 'Use finite HDR RGB values');
      } else if (parseLinearRgb(mat.emissive) === null) {
        pushDiag('error', 'INVALID_COLOR', semanticId, tag, `Material "emissive"=${JSON.stringify(mat.emissive)} on "${semanticId}" is not a valid color`, 'Use "#RRGGBB" hex or [r, g, b]');
      }
    }

    const emissiveRgb = parseLinearRgb(mat.emissive);
    const emissiveLum = emissiveRgb ? rec709Luminance(emissiveRgb) * (mat.emissiveIntensity ?? mat.emissiveStrength ?? 1) : 0;

    if (rgb && !isGlassLike && layer !== 'water' && emissiveLum < 0.5) {
      const lum = rec709Luminance(rgb);
      if (metallic < 0.5) {
        if (lum < budgets.minDielectricLuminance) {
          pushDiag(
            'warn',
            'ALBEDO_BLACK_CRUSH',
            semanticId,
            tag,
            `Dielectric material on "${semanticId}" has linear albedo luminance ${lum.toFixed(4)} < ${budgets.minDielectricLuminance} (risks black crush under PBR/AgX)`,
            'Raise dielectric albedo above #1a1a1a (dark rubber ~0.01 linear; charcoal ~0.04 linear)'
          );
        } else if (lum > budgets.maxDielectricLuminance) {
          pushDiag(
            'warn',
            'ALBEDO_HIGHLIGHT_CLIP',
            semanticId,
            tag,
            `Dielectric material on "${semanticId}" has linear albedo luminance ${lum.toFixed(4)} > ${budgets.maxDielectricLuminance} (risks AgX highlight clipping)`,
            'Lower dielectric albedo luminance <= 0.95 linear (bright snow/paint ~#f5f5f5 sRGB)'
          );
        }
      } else if (lum < budgets.minMetalLuminance) {
        pushDiag(
          'warn',
          'ALBEDO_BLACK_CRUSH',
          semanticId,
          tag,
          `Metallic material on "${semanticId}" has near-zero F0 reflectance (luminance ${lum.toFixed(4)} < ${budgets.minMetalLuminance})`,
          'Real metals have non-zero base reflectance F0 (e.g. iron ~#56585c, dark titanium ~#3a3e44)'
        );
      }
    }

    // 5d. Glass / transparent optical validation (depthWrite & IOR)
    if (isTransparent) {
      if (mat.depthWrite === true) {
        pushDiag(
          'error',
          'GLASS_DEPTH_WRITE',
          semanticId,
          tag,
          `Transparent/glass material on "${semanticId}" sets depthWrite: true, breaking refraction and behind-glass sorting`,
          `Set depthWrite: false and layer: 'glass' on "${semanticId}"`
        );
      }
      if (isGlassLike) {
        const hasExplicitIor = mat.ior !== undefined && mat.ior !== null;
        const iorVal = Number(mat.ior);
        if (!hasExplicitIor && mat.kind !== 'MaterialDesc') {
          pushDiag(
            'warn',
            'GLASS_MISSING_IOR',
            semanticId,
            tag,
            `Glass/transmissive material on "${semanticId}" omits physical ior`,
            'Set physical ior (water: 1.333, crown glass: 1.50, sapphire crystal: 1.77)'
          );
        } else if (hasExplicitIor && (!Number.isFinite(iorVal) || iorVal <= 1.0 || iorVal > 3.0)) {
          pushDiag(
            'warn',
            'GLASS_INVALID_IOR',
            semanticId,
            tag,
            `Glass/transmissive material on "${semanticId}" has non-physical ior=${mat.ior}`,
            'Set ior in (1.0, 3.0] (e.g. 1.50 for crown glass, 1.77 for sapphire)'
          );
        }
        if (mat.layer === 'opaque' || (layerHint === 'opaque' && !mat.layer && transmission > 0.1)) {
          pushDiag(
            'warn',
            'GLASS_WRONG_LAYER',
            semanticId,
            tag,
            `Transmissive material (transmission=${transmission}) on "${semanticId}" is assigned to opaque layer`,
            `Set layer: 'glass' on "${semanticId}" to route through the refractive glass pass`
          );
        }
      }
    }

    // 5e. Heavy unbaked static field expressions (hoistCandidates from src/field/)
    const fg = mat.fieldGraph;
    if (fg && !mat.baked && !mat.textureBaked) {
      let candidates = fg.hoistCandidates;
      if (!Array.isArray(candidates) && fg.ast) {
        candidates = analyzeFieldGraph(fg.ast, { hoistThreshold }).hoistCandidates;
      }
      if (Array.isArray(candidates) && candidates.length > 0) {
        for (const hc of candidates) {
          if (hc.isDynamic) continue;
          const cost = hc.estimatedCost ?? 0;
          if (cost < hoistThreshold) continue;
          const sev = cost >= 60 ? 'warn' : 'hint';
          const hcTag = hc.sourceTag ?? tag;
          pushDiag(
            sev,
            'UNBAKED_STATIC_FIELD',
            semanticId,
            hcTag,
            `Heavy unbaked static field subgraph "${hc.op}" on "${semanticId}" (cost=${cost}, channel=${hc.channel ?? 'value'}) can be hoisted to ${hc.bakeTarget ?? 'Texture2DArray'}`,
            `Bake static field subgraph once via bakeProceduralMaterialArrays() (${hc.channelsRequired ?? 1}ch) instead of evaluating per fragment`
          );
        }
      }
    }
  };

  for (const obj of primaryObjects) {
    inspectMaterial(obj.material, obj.id, obj.sourceTag, obj.layer);
    if (obj.fieldGraph && !obj.material?.fieldGraph) {
      inspectMaterial({ fieldGraph: obj.fieldGraph, sourceTag: obj.sourceTag }, obj.id, obj.sourceTag, obj.layer);
    }
  }
  // Also inspect materials on raw IR base entries that failed geometry generation so material errors are never hidden
  if (isIR && scene.base && typeof scene.base === 'object' && !Array.isArray(scene.base)) {
    for (const [id, entry] of Object.entries(scene.base)) {
      if (entry && typeof entry === 'object' && entry.material && !checkedMaterials.has(`obj:${id}`)) {
        inspectMaterial(entry.material, id, normalizeTag(entry.sourceTag, id, 'material'), entry.layer ?? 'opaque');
      }
    }
  }
  if (Array.isArray(ctx.sceneMaterials)) {
    ctx.sceneMaterials.forEach((m, idx) => inspectMaterial(m, m?.id ?? m?.name ?? `material_${idx}`, m?.sourceTag));
  } else if (ctx.sceneMaterials && typeof ctx.sceneMaterials === 'object') {
    for (const [k, m] of Object.entries(ctx.sceneMaterials)) {
      inspectMaterial(m, m?.id ?? k, m?.sourceTag);
    }
  }
  for (let i = 0; i < ctx.extraFields.length; i++) {
    const f = ctx.extraFields[i];
    if (!f) continue;
    const candidates = f.hoistCandidates ?? (f.ast ? analyzeFieldGraph(f.ast, { hoistThreshold }).hoistCandidates : []);
    for (const hc of candidates || []) {
      if (!hc.isDynamic && (hc.estimatedCost ?? 0) >= hoistThreshold) {
        pushDiag(
          (hc.estimatedCost ?? 0) >= 60 ? 'warn' : 'hint',
          'UNBAKED_STATIC_FIELD',
          hc.sourceTag?.semanticId ?? `field_${i}`,
          hc.sourceTag ?? makeSourceTag(`field_${i}`, { kind: 'field' }),
          `Heavy unbaked static field "${hc.op}" (cost=${hc.estimatedCost}) is hoistable to ${hc.bakeTarget ?? 'Texture2DArray'}`,
          'Bake static field expressions once into a GPU Texture2DArray slice'
        );
      }
    }
  }

  // 5f. Zero lighting / unlit dark scene check (TOOL-4)
  if (ctx.environment && typeof ctx.environment === 'object') {
    const env = ctx.environment;
    const sunZero = env.sunIntensity !== undefined && Number(env.sunIntensity) <= 0;
    const ambZero = env.ambientIntensity !== undefined && Number(env.ambientIntensity) <= 0;
    const hasSoftboxes = Array.isArray(env.softboxes) && env.softboxes.some((sb) => (sb?.intensity ?? 0) > 0);
    const hasHdri = Boolean(env.hdri || env.hdriUrl);
    const hasPunctualLights = Array.isArray(ctx.lights) && ctx.lights.some((l) => (l?.intensity ?? 1) > 0);
    const hasEmissive = primaryObjects.some((o) => {
      const e = parseLinearRgb(o.material?.emissive);
      return e && rec709Luminance(e) * (o.material?.emissiveIntensity ?? o.material?.emissiveStrength ?? 1) > 0.05;
    });
    if (sunZero && ambZero && !hasSoftboxes && !hasHdri && !hasPunctualLights && !hasEmissive) {
      pushDiag(
        'warn',
        'LIGHT',
        null,
        makeSourceTag('lighting', { kind: 'environment' }),
        'Scene has zero active light sources (sunIntensity=0, ambientIntensity=0, 0 punctual lights) and will render dark',
        'Set positive sunIntensity/ambientIntensity or add lights via scene.addLight()'
      );
    }
  }

  // 6. Camera Validation & Viewport Coverage Framing Analysis
  let cameraValid = true;
  if (ctx.camera && typeof ctx.camera === 'object') {
    const cam = ctx.camera;
    const eyeErr = cam.eye !== undefined ? validateVec3Prop(cam.eye, 'camera.eye') : null;
    const tgtErr = cam.target !== undefined ? validateVec3Prop(cam.target, 'camera.target') : null;
    if (eyeErr || tgtErr) {
      cameraValid = false;
      pushDiag(
        'error',
        'CAMERA',
        'camera',
        makeSourceTag('camera', { kind: 'camera' }),
        eyeErr || tgtErr,
        'Provide finite [x, y, z] arrays for camera.eye and camera.target'
      );
    } else if (cam.eye && cam.target) {
      const dist = Math.hypot(
        cam.eye[0] - cam.target[0],
        cam.eye[1] - cam.target[1],
        cam.eye[2] - cam.target[2]
      );
      if (dist < 1e-6) {
        cameraValid = false;
        pushDiag(
          'error',
          'CAMERA',
          'camera',
          makeSourceTag('camera', { kind: 'camera' }),
          `Camera eye [${cam.eye.join(', ')}] equals target [${cam.target.join(', ')}] (degenerate zero view direction)`,
          'Move camera.eye away from camera.target so view distance > 0'
        );
      }
    }
    const fov = cam.fovDeg ?? cam.fov;
    if (fov !== undefined && (typeof fov !== 'number' || !Number.isFinite(fov) || fov <= 0 || fov >= 180)) {
      cameraValid = false;
      pushDiag('error', 'CAMERA', 'camera', makeSourceTag('camera', { kind: 'camera' }), `Invalid camera fov=${fov} (must be in (0, 180))`, 'Set camera.fovDeg between 10 and 120');
    }
    if (cam.near !== undefined && (typeof cam.near !== 'number' || !Number.isFinite(cam.near) || cam.near <= 0)) {
      cameraValid = false;
      pushDiag('error', 'CAMERA', 'camera', makeSourceTag('camera', { kind: 'camera' }), `Invalid camera near=${cam.near} (must be > 0)`, 'Set camera.near > 0');
    }
    if (cam.far !== undefined && (typeof cam.far !== 'number' || !Number.isFinite(cam.far) || (cam.near !== undefined && cam.far <= cam.near))) {
      cameraValid = false;
      pushDiag('error', 'CAMERA', 'camera', makeSourceTag('camera', { kind: 'camera' }), `Invalid camera far=${cam.far}`, 'Set camera.far > camera.near');
    }
  }

  let coverage = null;
  const renderableObjects = ctx.objects.filter((o) => o._meshValid && o.mesh && o.mesh.positions && o.mesh.indices && o.mesh.indices.length >= 3);
  if (opts.checkFraming !== false && cameraValid && renderableObjects.length > 0 && ctx.renderScene) {
    const rw = Math.max(32, Math.min(512, opts.renderWidth ?? 160));
    const rh = Math.max(32, Math.min(512, opts.renderHeight ?? 120));
    // Build safe render scene containing only valid meshes so invalid indices/NaNs don't break software rasterizer
    const safeRenderScene = renderableObjects.length === ctx.objects.length
      ? ctx.renderScene
      : { ...(typeof ctx.renderScene === 'object' && !Array.isArray(ctx.renderScene) ? ctx.renderScene : {}), objects: renderableObjects.map((o) => o.raw) };

    try {
      const res = renderSoftware(safeRenderScene, ctx.camera, {
        width: rw,
        height: rh,
        aov: 'pickId',
      });
      coverage = analyzeCoverage(res.pickIds, res.idMap, { width: res.width, height: res.height });

      if (coverage.sceneCoveragePercent < 1.0) {
        pushDiag(
          'error',
          'CAMERA_EMPTY_FRAME',
          null,
          makeSourceTag('camera', { kind: 'camera' }),
          `Camera framing captures only ${coverage.sceneCoveragePercent.toFixed(2)}% of viewport pixels (< 1%)`,
          'Call camera.frameBounds(scene, 1.25) or verify camera eye/target/near/far planes'
        );
      } else if (coverage.sceneCoveragePercent > 96.0) {
        const hasLandscape = primaryObjects.some((o) => o.isGround);
        pushDiag(
          hasLandscape ? 'hint' : 'warn',
          'CAMERA_OVERFILLED',
          null,
          makeSourceTag('camera', { kind: 'camera' }),
          `Geometry fills ${coverage.sceneCoveragePercent.toFixed(1)}% of viewport (camera may be clipped inside geometry or zoomed too tight)`,
          'Pull camera back or call camera.frameBounds(scene, 1.3)'
        );
      }

      if (coverage.objects.length <= 64) {
        for (const co of coverage.objects) {
          const obj = objById.get(co.id);
          if (co.occluded) {
            pushDiag(
              'warn',
              'OBJECT_OCCLUDED_OR_OFFSCREEN',
              co.id,
              obj?.sourceTag ?? makeSourceTag(co.id),
              `Object "${co.id}" has 0 visible pixels in camera frame (off-screen or fully occluded)`,
              'Adjust camera viewpoint/padding or check occluding foreground solids'
            );
          } else if (co.tiny && !obj?.isGround) {
            pushDiag(
              'hint',
              'OBJECT_TINY_COVERAGE',
              co.id,
              obj?.sourceTag ?? makeSourceTag(co.id),
              `Object "${co.id}" occupies only ${co.percent.toFixed(2)}% of viewport (< 0.5%)`,
              'Move camera closer or enlarge hero detail if intended as a focal element'
            );
          } else if (co.clipped && co.clippedEdges.length >= 2 && !obj?.isGround && obj?.layer !== 'water') {
            pushDiag(
              'hint',
              'OBJECT_EDGE_CLIPPED',
              co.id,
              obj?.sourceTag ?? makeSourceTag(co.id),
              `Object "${co.id}" is clipped against ${co.clippedEdges.join(', ')} viewport edge(s)`,
              'Increase camera framing padding (e.g. camera.frameBounds(scene, 1.35))'
            );
          }
        }
      }
    } catch (err) {
      pushDiag(
        'warn',
        'FRAMING_CHECK_FAILED',
        null,
        makeSourceTag('camera', { kind: 'camera' }),
        `Software framing pass failed: ${err?.message ?? String(err)}`,
        'Verify mesh index buffers and camera parameters are valid'
      );
    }
  }

  return finalize(primaryObjects.length, totalTriangles, coverage);
}
