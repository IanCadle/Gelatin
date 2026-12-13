// @gelatin/engine/gpu/pbr-baker — GPU Compute Procedural PBR Texture Array Baker
// Bakes 10+ tileable 512x512 RGBA8 PBR material layers (albedo, tangent normal, ORM) + full compute mipmaps
// using 100% baseline WebGPU (zero optional features, zero downloaded PNGs, fast 2-pass base -> Sobel normal bake).

export const PBR_TEX_SIZE = 512;
export const PBR_TEX_MIPS = 10; // log2(512) + 1 = 10
export const PBR_BASE_LAYER_COUNT = 10;

export const MATERIAL_TEXTURE_LAYERS = Object.freeze({
  plaster: 0,
  matte: 0,
  neutral: 0,
  basalt: 1,
  cliff: 1,
  rock: 1,
  timber: 2,
  wood: 2,
  planks: 2,
  masonry: 3,
  stone: 3,
  lighthouse: 3,
  sand: 4,
  beach: 4,
  pebbles: 4,
  titanium: 5,
  steel: 5,
  brushedMetal: 5,
  metal: 5,
  bark: 6,
  pineBark: 6,
  brass: 7,
  gold: 7,
  bronze: 7,
  foliage: 8,
  pine: 8,
  needles: 8,
  leaves: 8,
  slate: 9,
  cobbles: 9,
  wetRock: 9,
});

export function resolveTextureLayer(nameOrIndex, customLayerMap = null) {
  if (nameOrIndex === null || nameOrIndex === undefined) return -1;
  if (typeof nameOrIndex === 'number') {
    return Number.isFinite(nameOrIndex) ? Math.floor(nameOrIndex) : -1;
  }
  const key = String(nameOrIndex).trim();
  if (!key || key === 'none' || key === 'solid') return -1;
  if (customLayerMap && customLayerMap.has(key)) return customLayerMap.get(key);
  if (Object.prototype.hasOwnProperty.call(MATERIAL_TEXTURE_LAYERS, key)) {
    return MATERIAL_TEXTURE_LAYERS[key];
  }
  const lower = key.toLowerCase();
  for (const [k, v] of Object.entries(MATERIAL_TEXTURE_LAYERS)) {
    if (k.toLowerCase() === lower) return v;
  }
  if (customLayerMap) {
    for (const [k, v] of customLayerMap.entries()) {
      if (k.toLowerCase() === lower) return v;
    }
  }
  return 0;
}

// Shared periodic tileable noise & Voronoi library in WGSL so EVERY baked texture tiles seamlessly!
const BAKER_NOISE_LIB_WGSL = /* wgsl */ `
struct BakeParams {
  layerId   : u32,
  size      : u32,
  seed      : f32,
  bumpScale : f32,
};

struct BakeSample {
  albedo : vec3f,
  height : f32,
  ao     : f32,
  rough  : f32,
  metal  : f32,
  mask   : f32,
};

@group(0) @binding(0) var<uniform> u_bake : BakeParams;
@group(0) @binding(1) var outAlbedo : texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var outOrm    : texture_storage_2d<rgba8unorm, write>;

fn pmod2(p : vec2f, period : vec2f) -> vec2f {
  return p - floor(p / period) * period;
}

fn hash21p(pIn : vec2f, period : vec2f, seed : f32) -> f32 {
  let p = pmod2(pIn, period);
  var q = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973) + vec3f(seed * 0.173));
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn hash22p(pIn : vec2f, period : vec2f, seed : f32) -> vec2f {
  let p = pmod2(pIn, period);
  var q = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973) + vec3f(seed * 0.137));
  q += dot(q, q.yzx + 33.33);
  return fract((q.xx + q.yz) * q.zy);
}

fn vnoiseP(uv : vec2f, period : vec2f, seed : f32) -> f32 {
  let p = uv * period;
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21p(i + vec2f(0.0, 0.0), period, seed);
  let b = hash21p(i + vec2f(1.0, 0.0), period, seed);
  let c = hash21p(i + vec2f(0.0, 1.0), period, seed);
  let d = hash21p(i + vec2f(1.0, 1.0), period, seed);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbmP(uv : vec2f, baseFreq : vec2f, octaves : u32, seed : f32) -> f32 {
  var sum = 0.0;
  var amp = 0.5;
  var freq = baseFreq;
  var norm = 0.0;
  for (var o = 0u; o < octaves; o++) {
    sum += vnoiseP(uv, freq, seed + f32(o) * 19.31) * amp;
    norm += amp;
    freq *= 2.0;
    amp *= 0.5;
  }
  return sum / max(norm, 1e-5);
}

fn ridgedP(uv : vec2f, baseFreq : vec2f, octaves : u32, seed : f32) -> f32 {
  var sum = 0.0;
  var amp = 0.5;
  var freq = baseFreq;
  var norm = 0.0;
  for (var o = 0u; o < octaves; o++) {
    let n = 1.0 - abs(vnoiseP(uv, freq, seed + f32(o) * 23.17) * 2.0 - 1.0);
    sum += n * n * amp;
    norm += amp;
    freq *= 2.0;
    amp *= 0.5;
  }
  return sum / max(norm, 1e-5);
}

// Returns vec4f(f1Dist, edgeDist, cellId, f2Dist)
fn voronoiP(uv : vec2f, period : vec2f, jitter : f32, seed : f32) -> vec4f {
  let p = uv * period;
  let ip = floor(p);
  let fp = p - ip;
  var d1 = 8.0;
  var d2 = 8.0;
  var id = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let off = vec2f(f32(x), f32(y));
      let cell = ip + off;
      let rnd = hash22p(cell, period, seed);
      let r = off + mix(vec2f(0.5), rnd, jitter) - fp;
      let d = dot(r, r);
      if (d < d1) {
        d2 = d1;
        d1 = d;
        id = hash21p(cell, period, seed + 7.13);
      } else if (d < d2) {
        d2 = d;
      }
    }
  }
  let s1 = sqrt(d1);
  let s2 = sqrt(d2);
  return vec4f(s1, s2 - s1, id, s2);
}
`;

// Pass 1: Evaluates each procedural PBR material ONCE per pixel -> writes albedo + ORM(ao, rough, metal, height)
export const BAKE_BUILTIN_WGSL = /* wgsl */ `
${BAKER_NOISE_LIB_WGSL}

fn evalBuiltinMaterial(layer : u32, uv : vec2f, seed : f32) -> BakeSample {
  var s : BakeSample;
  s.albedo = vec3f(0.75);
  s.height = 0.5;
  s.ao = 1.0;
  s.rough = 0.6;
  s.metal = 0.0;
  s.mask = 1.0;

  if (layer == 0u) {
    // Layer 0: Neutral micro-grain plaster / architectural matte
    let coarse = fbmP(uv, vec2f(6.0, 6.0), 4u, seed + 1.0);
    let fine = fbmP(uv, vec2f(32.0, 32.0), 3u, seed + 9.0);
    let trowel = vnoiseP(fract(uv + vec2f(coarse * 0.05, 0.0)), vec2f(10.0, 4.0), seed + 3.0);
    let h = coarse * 0.45 + fine * 0.35 + trowel * 0.20;
    s.height = h;
    s.albedo = mix(vec3f(0.76, 0.75, 0.72), vec3f(0.90, 0.89, 0.86), h);
    s.ao = mix(0.86, 1.0, smoothstep(0.15, 0.75, h));
    s.rough = clamp(0.68 + (0.5 - fine) * 0.22, 0.42, 0.92);
    return s;
  }

  if (layer == 1u) {
    // Layer 1: Coastal Basalt Cliff (layered geological strata, Voronoi rock fractures, crevices, subtle moss)
    let warp = vec2f(
      fbmP(uv, vec2f(4.0, 4.0), 3u, seed + 2.0) - 0.5,
      fbmP(uv, vec2f(4.0, 4.0), 3u, seed + 11.0) - 0.5
    ) * 0.08;
    let wuv = fract(uv + warp);
    let vorBig = voronoiP(wuv, vec2f(5.0, 5.0), 0.85, seed + 5.0);
    let vorMed = voronoiP(wuv, vec2f(11.0, 11.0), 0.90, seed + 17.0);
    let strata = 0.5 + 0.5 * sin((wuv.y * 10.0 + fbmP(wuv, vec2f(4.0, 8.0), 3u, seed + 21.0) * 1.4) * 6.2831853);
    let crag = ridgedP(wuv, vec2f(8.0, 8.0), 4u, seed + 31.0);
    let grain = fbmP(uv, vec2f(48.0, 48.0), 3u, seed + 43.0);

    let crackBig = smoothstep(0.02, 0.14, vorBig.y);
    let crackMed = smoothstep(0.015, 0.10, vorMed.y);
    let crevices = crackBig * (0.55 + 0.45 * crackMed);

    let h = clamp((0.35 * strata + 0.45 * crag + 0.20 * grain) * (0.28 + 0.72 * crevices), 0.0, 1.0);
    let darkBasalt = vec3f(0.065, 0.072, 0.082);
    let midBasalt  = vec3f(0.145, 0.155, 0.168);
    let mineral    = vec3f(0.24, 0.23, 0.20);
    var col = mix(darkBasalt, midBasalt, smoothstep(0.18, 0.78, h));
    col = mix(col, mineral, smoothstep(0.68, 0.96, crag) * 0.45 + vorBig.z * 0.12);

    let mossNoise = fbmP(uv, vec2f(9.0, 9.0), 3u, seed + 61.0);
    let mossMask = smoothstep(0.56, 0.78, mossNoise) * smoothstep(0.10, 0.45, 1.0 - crevices) * 0.55;
    col = mix(col, vec3f(0.10, 0.17, 0.07), mossMask);

    s.height = h;
    s.albedo = col;
    s.ao = clamp(0.28 + 0.72 * crevices * (0.7 + 0.3 * crag), 0.18, 1.0);
    s.rough = clamp(0.76 + (1.0 - crevices) * 0.18 - smoothstep(0.7, 0.95, crag) * 0.15, 0.45, 0.96);
    s.mask = crevices;
    return s;
  }

  if (layer == 2u) {
    // Layer 2: Weathered Coastal Timber Planks (plank seams, wood grain fibers, knots, salt-bleached edges)
    let plankCount = 6.0;
    let py = uv.y * plankCount;
    let plankIdx = floor(py);
    let fy = fract(py);
    let rowShift = hash21p(vec2f(plankIdx, 0.0), vec2f(plankCount, 1.0), seed + 3.0);
    let px = fract(uv.x * 2.0 + rowShift);
    let plankSeed = hash21p(vec2f(plankIdx, floor(uv.x * 2.0 + rowShift)), vec2f(plankCount, 2.0), seed + 13.0);

    let seamY = smoothstep(0.0, 0.032, fy) * smoothstep(0.0, 0.032, 1.0 - fy);
    let seamX = smoothstep(0.0, 0.014, px) * smoothstep(0.0, 0.014, 1.0 - px);
    let seam = seamY * seamX;
    let edgeBleach = 1.0 - smoothstep(0.02, 0.18, min(fy, 1.0 - fy));

    let fiberWarp = fbmP(uv, vec2f(4.0, 24.0), 3u, seed + plankSeed * 40.0);
    let rings = sin((uv.y * 54.0 + fiberWarp * 4.5 + plankSeed * 12.0) * 6.2831853) * 0.5 + 0.5;
    let streaks = fbmP(uv, vec2f(6.0, 64.0), 3u, seed + 29.0);
    let fineGrain = vnoiseP(uv, vec2f(16.0, 128.0), seed + 51.0);

    let knotUv = fract(vec2f(uv.x * 2.0 + plankSeed, py)) - vec2f(0.55, 0.5);
    let knotDist = length(knotUv * vec2f(1.0, 2.8));
    let knot = smoothstep(0.28, 0.06, knotDist) * step(0.55, plankSeed);

    let grainH = rings * 0.35 + streaks * 0.45 + fineGrain * 0.20;
    let h = clamp((0.35 + 0.65 * grainH) * (0.15 + 0.85 * seam) - knot * 0.14, 0.0, 1.0);

    let rawWood = mix(vec3f(0.18, 0.125, 0.085), vec3f(0.32, 0.24, 0.17), grainH);
    let plankTint = mix(0.84, 1.14, plankSeed);
    var col = rawWood * plankTint;
    col = mix(col, vec3f(0.46, 0.44, 0.40), edgeBleach * 0.48 + streaks * 0.18);
    col = mix(col, vec3f(0.08, 0.055, 0.04), knot * 0.72);
    col *= (0.28 + 0.72 * seam);

    s.height = h;
    s.albedo = col;
    s.ao = clamp((0.25 + 0.75 * seam) * (0.82 + 0.18 * grainH), 0.15, 1.0);
    s.rough = clamp(0.70 + (1.0 - grainH) * 0.22 + edgeBleach * 0.10, 0.48, 0.96);
    s.mask = seam;
    return s;
  }

  if (layer == 3u) {
    // Layer 3: Whitewashed Lighthouse Masonry (ashlar stone courses, mortar grooves, salt weathering)
    let rows = 8.0;
    let cols = 4.0;
    let ry = uv.y * rows;
    let rowIdx = floor(ry);
    let fy = fract(ry);
    let stagger = select(0.0, 0.5, (u32(rowIdx) & 1u) != 0u);
    let rx = uv.x * cols + stagger;
    let colIdx = floor(rx);
    let fx = fract(rx);
    let blockId = hash21p(vec2f(colIdx, rowIdx), vec2f(cols, rows), seed + 7.0);

    let jitter = (fbmP(uv, vec2f(24.0, 24.0), 3u, seed + 19.0) - 0.5) * 0.028;
    let my = smoothstep(0.018, 0.068, fy + jitter) * smoothstep(0.018, 0.068, 1.0 - fy - jitter);
    let mx = smoothstep(0.012, 0.042, fx + jitter) * smoothstep(0.012, 0.042, 1.0 - fx - jitter);
    let stoneMask = mx * my;

    let stucco = fbmP(uv, vec2f(12.0, 12.0), 3u, seed + 33.0);
    let pitting = ridgedP(uv, vec2f(32.0, 32.0), 3u, seed + 47.0);
    let weather = fbmP(uv, vec2f(5.0, 10.0), 3u, seed + 71.0);

    let h = clamp(0.22 + stoneMask * (0.58 + 0.14 * stucco + 0.08 * blockId - 0.08 * pitting), 0.0, 1.0);
    let whitewash = mix(vec3f(0.76, 0.74, 0.70), vec3f(0.92, 0.90, 0.86), 0.4 + 0.45 * stucco + 0.15 * blockId);
    let saltStain = vec3f(0.56, 0.55, 0.50);
    let mortarCol = vec3f(0.36, 0.35, 0.33);
    var col = mix(mortarCol, whitewash, stoneMask);
    col = mix(col, saltStain, smoothstep(0.58, 0.85, weather) * 0.38);

    s.height = h;
    s.albedo = col;
    s.ao = clamp(0.42 + 0.58 * stoneMask * (0.85 + 0.15 * stucco), 0.25, 1.0);
    s.rough = clamp(0.74 + (1.0 - stoneMask) * 0.18 + (1.0 - stucco) * 0.12, 0.52, 0.97);
    s.mask = stoneMask;
    return s;
  }

  if (layer == 4u) {
    // Layer 4: Rippled Wet Coastal Sand & Pebbles (wind/wave sand ripples + fine mineral sparkle)
    let warp = fbmP(uv, vec2f(4.0, 4.0), 3u, seed + 3.0) * 0.16;
    let rip1 = sin((uv.y * 12.0 + uv.x * 2.0 + warp * 4.0) * 6.2831853) * 0.5 + 0.5;
    let rip2 = sin((uv.y * 24.0 - uv.x * 3.0 + warp * 6.0) * 6.2831853) * 0.5 + 0.5;
    let ripples = pow(max(rip1, 1e-5), 1.35) * 0.72 + rip2 * 0.28;

    let sandGrain = vnoiseP(uv, vec2f(96.0, 96.0), seed + 17.0);
    let sparkle = step(0.91, vnoiseP(uv, vec2f(128.0, 128.0), seed + 53.0));
    let peb = voronoiP(uv, vec2f(18.0, 18.0), 0.92, seed + 29.0);
    let pebMask = smoothstep(0.24, 0.10, peb.x) * step(0.72, peb.z);

    let h = clamp(ripples * 0.55 + sandGrain * 0.16 + pebMask * 0.28, 0.0, 1.0);
    let sandDry = vec3f(0.62, 0.53, 0.39);
    let sandTrough = vec3f(0.44, 0.36, 0.25);
    let pebCol = mix(vec3f(0.24, 0.22, 0.20), vec3f(0.52, 0.47, 0.41), fract(peb.z * 7.3));
    var col = mix(sandTrough, sandDry, smoothstep(0.15, 0.85, ripples));
    col = mix(col, col * 1.15, sparkle * 0.35);
    col = mix(col, pebCol, pebMask * 0.85);

    s.height = h;
    s.albedo = col;
    s.ao = clamp(0.74 + 0.26 * ripples - pebMask * 0.10, 0.45, 1.0);
    s.rough = clamp(0.78 - sparkle * 0.48 - pebMask * 0.25 + (1.0 - ripples) * 0.08, 0.18, 0.94);
    s.metal = sparkle * 0.25;
    s.mask = ripples;
    return s;
  }

  if (layer == 5u) {
    // Layer 5: Anisotropic Brushed Titanium / Steel (ultra-fine directional lathe/sunburst micro-scratches)
    let streak1 = fbmP(uv, vec2f(4.0, 128.0), 3u, seed + 11.0);
    let streak2 = vnoiseP(uv, vec2f(8.0, 256.0), seed + 37.0);
    let micro = vnoiseP(uv, vec2f(64.0, 256.0), seed + 61.0);
    let macroVar = fbmP(uv, vec2f(4.0, 4.0), 3u, seed + 83.0);
    let brush = streak1 * 0.55 + streak2 * 0.30 + micro * 0.15;

    let h = clamp(0.42 + brush * 0.26 + macroVar * 0.06, 0.0, 1.0);
    let baseTi = mix(vec3f(0.68, 0.70, 0.73), vec3f(0.84, 0.86, 0.89), brush * 0.75 + macroVar * 0.25);

    s.height = h;
    s.albedo = baseTi;
    s.ao = clamp(0.92 + 0.08 * brush, 0.85, 1.0);
    s.rough = clamp(0.16 + (1.0 - brush) * 0.20 + (0.5 - macroVar) * 0.04, 0.10, 0.42);
    s.metal = 0.98;
    s.mask = brush;
    return s;
  }

  if (layer == 6u) {
    // Layer 6: Sculpted Pine Bark (deep vertical bark fissures & lichen speckles)
    let warp = (fbmP(uv, vec2f(4.0, 8.0), 3u, seed + 5.0) - 0.5) * 0.09;
    let buv = fract(vec2f(uv.x + warp, uv.y));
    let plates = voronoiP(buv, vec2f(10.0, 4.0), 0.88, seed + 17.0);
    let ridges = ridgedP(buv, vec2f(14.0, 5.0), 4u, seed + 29.0);
    let flake = fbmP(buv, vec2f(28.0, 14.0), 3u, seed + 47.0);

    let fissure = smoothstep(0.03, 0.18, plates.y);
    let h = clamp((0.22 + 0.78 * fissure) * (0.45 + 0.55 * ridges) * (0.8 + 0.2 * flake), 0.0, 1.0);

    let deepBark = vec3f(0.055, 0.038, 0.028);
    let midBark  = vec3f(0.18, 0.115, 0.075);
    let redPlate = vec3f(0.28, 0.165, 0.105);
    var col = mix(deepBark, midBark, smoothstep(0.15, 0.65, h));
    col = mix(col, redPlate, smoothstep(0.55, 0.90, ridges) * fissure * 0.65);

    let lichen = smoothstep(0.70, 0.86, fbmP(uv, vec2f(16.0, 16.0), 3u, seed + 73.0)) * fissure;
    col = mix(col, vec3f(0.42, 0.47, 0.36), lichen * 0.65);

    s.height = h;
    s.albedo = col;
    s.ao = clamp(0.22 + 0.78 * fissure * (0.75 + 0.25 * ridges), 0.15, 1.0);
    s.rough = clamp(0.84 + (1.0 - fissure) * 0.12 - lichen * 0.06, 0.68, 0.98);
    s.mask = fissure;
    return s;
  }

  if (layer == 7u) {
    // Layer 7: Horological Brushed Brass / Gold (fine linear hairlines + micro-patina)
    let streak1 = fbmP(uv, vec2f(4.0, 128.0), 3u, seed + 13.0);
    let streak2 = vnoiseP(uv, vec2f(8.0, 256.0), seed + 41.0);
    let patina = fbmP(uv, vec2f(6.0, 6.0), 3u, seed + 67.0);
    let brush = streak1 * 0.62 + streak2 * 0.38;

    let h = clamp(0.45 + brush * 0.22, 0.0, 1.0);
    let goldBright = vec3f(0.95, 0.77, 0.38);
    let brassDeep  = vec3f(0.76, 0.56, 0.22);
    var col = mix(brassDeep, goldBright, 0.35 + 0.50 * brush + 0.15 * patina);
    col = mix(col, vec3f(0.58, 0.42, 0.18), smoothstep(0.66, 0.90, patina) * 0.22);

    s.height = h;
    s.albedo = col;
    s.ao = clamp(0.90 + 0.10 * brush, 0.84, 1.0);
    s.rough = clamp(0.15 + (1.0 - brush) * 0.19 + smoothstep(0.65, 0.92, patina) * 0.14, 0.10, 0.46);
    s.metal = 0.96;
    s.mask = brush;
    return s;
  }

  if (layer == 8u) {
    // Layer 8: Botanical Foliage / Pine Needles (organic needle/leaf cluster variation)
    let n1 = fbmP(uv, vec2f(24.0, 6.0), 3u, seed + 9.0);
    let n2 = fbmP(fract(uv + vec2f(0.37, 0.19)), vec2f(6.0, 24.0), 3u, seed + 23.0);
    let diagUv = fract(vec2f(uv.x + uv.y, uv.x - uv.y));
    let n3 = ridgedP(diagUv, vec2f(18.0, 18.0), 3u, seed + 51.0);
    let clu = voronoiP(uv, vec2f(12.0, 12.0), 0.9, seed + 77.0);

    let needles = max(max(n1, n2), n3 * 0.85);
    let h = clamp(needles * 0.72 + (1.0 - clu.x) * 0.28, 0.0, 1.0);

    let deepPine   = vec3f(0.035, 0.095, 0.042);
    let coastalGrn = vec3f(0.085, 0.195, 0.072);
    let freshTip   = vec3f(0.175, 0.295, 0.095);
    var col = mix(deepPine, coastalGrn, smoothstep(0.25, 0.70, h));
    col = mix(col, freshTip, smoothstep(0.68, 0.94, needles) * (0.5 + 0.5 * clu.z));

    s.height = h;
    s.albedo = col;
    s.ao = clamp(0.35 + 0.65 * smoothstep(0.15, 0.85, h), 0.22, 1.0);
    s.rough = clamp(0.58 + (1.0 - needles) * 0.26, 0.42, 0.88);
    s.mask = smoothstep(0.22, 0.52, h);
    return s;
  }

  // Layer 9: Darkened Slate / Wet Shoreline Cobbles
  let cob = voronoiP(uv, vec2f(7.0, 7.0), 0.88, seed + 15.0);
  let strata = ridgedP(uv, vec2f(12.0, 20.0), 3u, seed + 39.0);
  let micro = fbmP(uv, vec2f(36.0, 36.0), 3u, seed + 63.0);
  let cobEdge = smoothstep(0.025, 0.15, cob.y);
  let dome = smoothstep(0.75, 0.05, cob.x);
  let h = clamp((0.20 + 0.80 * cobEdge) * (0.45 + 0.35 * dome + 0.20 * strata), 0.0, 1.0);

  let wetCrevice = vec3f(0.03, 0.035, 0.042);
  let darkSlate  = mix(vec3f(0.08, 0.09, 0.105), vec3f(0.15, 0.16, 0.175), cob.z);
  var col = mix(wetCrevice, darkSlate, cobEdge);
  col += vec3f(0.04, 0.045, 0.05) * smoothstep(0.65, 0.95, strata) * cobEdge;
  col *= (0.85 + 0.30 * micro);

  s.height = h;
  s.albedo = col;
  s.ao = clamp(0.25 + 0.75 * cobEdge, 0.18, 1.0);
  s.rough = clamp(0.22 + (1.0 - cobEdge) * 0.15 + micro * 0.22, 0.12, 0.62);
  s.metal = 0.02;
  s.mask = cobEdge;
  return s;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_material(@builtin(global_invocation_id) gid : vec3u) {
  let sz = u_bake.size;
  if (gid.x >= sz || gid.y >= sz) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / f32(sz);
  let c = evalBuiltinMaterial(u_bake.layerId, uv, u_bake.seed);
  let px = vec2i(gid.xy);
  textureStore(outAlbedo, px, vec4f(clamp(c.albedo, vec3f(0.0), vec3f(1.0)), clamp(c.mask, 0.0, 1.0)));
  textureStore(outOrm,    px, vec4f(clamp(c.ao, 0.0, 1.0), clamp(c.rough, 0.04, 1.0), clamp(c.metal, 0.0, 1.0), clamp(c.height, 0.0, 1.0)));
}
`;

// Pass 2: Seamless periodic Sobel normal reconstruction from baked ORM height channel (orm.a)
export const BAKE_NORMAL_WGSL = /* wgsl */ `
struct NormalParams {
  size      : u32,
  bumpScale : f32,
  pad0      : u32,
  pad1      : u32,
};

@group(0) @binding(0) var<uniform> u_nrm : NormalParams;
@group(0) @binding(1) var srcOrm : texture_2d<f32>;
@group(0) @binding(2) var dstNormal : texture_storage_2d<rgba8unorm, write>;

fn sampleH(px : vec2i, mask : i32) -> f32 {
  let wrapped = vec2i(px.x & mask, px.y & mask);
  return textureLoad(srcOrm, wrapped, 0).a;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_normal(@builtin(global_invocation_id) gid : vec3u) {
  let sz = u_nrm.size;
  if (gid.x >= sz || gid.y >= sz) { return; }
  let mask = i32(sz - 1u);
  let p = vec2i(gid.xy);

  let tl = sampleH(p + vec2i(-1, -1), mask);
  let t  = sampleH(p + vec2i( 0, -1), mask);
  let tr = sampleH(p + vec2i( 1, -1), mask);
  let l  = sampleH(p + vec2i(-1,  0), mask);
  let r  = sampleH(p + vec2i( 1,  0), mask);
  let bl = sampleH(p + vec2i(-1,  1), mask);
  let b  = sampleH(p + vec2i( 0,  1), mask);
  let br = sampleH(p + vec2i( 1,  1), mask);

  let dx = ((tr + 2.0 * r + br) - (tl + 2.0 * l + bl)) * (0.25 * u_nrm.bumpScale);
  let dy = ((bl + 2.0 * b + br) - (tl + 2.0 * t + tr)) * (0.25 * u_nrm.bumpScale);
  let n = normalize(vec3f(-dx, -dy, 1.0));
  textureStore(dstNormal, p, vec4f(n * 0.5 + 0.5, 1.0));
}
`;

export const MIP_DOWNSAMPLE_WGSL = /* wgsl */ `
struct MipParams {
  dstSize  : u32,
  isNormal : u32,
  pad0     : u32,
  pad1     : u32,
};

@group(0) @binding(0) var<uniform> u_mip : MipParams;
@group(0) @binding(1) var srcTex : texture_2d<f32>;
@group(0) @binding(2) var dstTex : texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_mip_downsample(@builtin(global_invocation_id) gid : vec3u) {
  let sz = u_mip.dstSize;
  if (gid.x >= sz || gid.y >= sz) { return; }
  let base = vec2i(gid.xy) * 2;
  let s00 = textureLoad(srcTex, base + vec2i(0, 0), 0);
  let s10 = textureLoad(srcTex, base + vec2i(1, 0), 0);
  let s01 = textureLoad(srcTex, base + vec2i(0, 1), 0);
  let s11 = textureLoad(srcTex, base + vec2i(1, 1), 0);
  var avg = (s00 + s10 + s01 + s11) * 0.25;
  if (u_mip.isNormal != 0u) {
    let rawN = (s00.xyz + s10.xyz + s01.xyz + s11.xyz) * 0.5 - vec3f(1.0);
    let n = select(vec3f(0.0, 0.0, 1.0), normalize(rawN), dot(rawN, rawN) > 1e-6);
    avg = vec4f(n * 0.5 + 0.5, 1.0);
  }
  textureStore(dstTex, vec2i(gid.xy), avg);
}
`;

function buildCustomFieldBakeWgsl(customWgsl) {
  return /* wgsl */ `
${BAKER_NOISE_LIB_WGSL}

// --- Author Field Graph Material Snippet ---
${customWgsl}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_custom(@builtin(global_invocation_id) gid : vec3u) {
  let sz = u_bake.size;
  if (gid.x >= sz || gid.y >= sz) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / f32(sz);
  let c = evalFieldMaterial(uv, u_bake.seed, u_bake.bumpScale);
  let px = vec2i(gid.xy);
  textureStore(outAlbedo, px, vec4f(clamp(c.albedo, vec3f(0.0), vec3f(1.0)), clamp(c.mask, 0.0, 1.0)));
  textureStore(outOrm,    px, vec4f(clamp(c.ao, 0.0, 1.0), clamp(c.rough, 0.04, 1.0), clamp(c.metal, 0.0, 1.0), clamp(c.height, 0.0, 1.0)));
}
`;
}

// Per-layer normal bump intensity matching physical material relief
const BUILTIN_BUMP_SCALES = [1.8, 5.2, 3.6, 3.8, 3.0, 1.3, 5.4, 1.3, 3.4, 4.2];

/**
 * Bakes all built-in procedural PBR material layers (plus any custom author fieldGraph WGSL snippets)
 * into three shared 512x512 RGBA8 texture_2d_array<f32> textures with full GPU-generated mipmap chains.
 *
 * @param {GPUDevice} device
 * @param {Array<{ id?: string, name?: string, wgsl: string, seed?: number, scale?: number, bumpScale?: number }>} [extraFieldMaterials]
 */
export async function bakeProceduralMaterialArrays(device, extraFieldMaterials = []) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const extras = Array.isArray(extraFieldMaterials) ? extraFieldMaterials : [];
  const totalLayers = PBR_BASE_LAYER_COUNT + extras.length;
  const size = PBR_TEX_SIZE;
  const mipCount = PBR_TEX_MIPS;
  const customLayerMap = new Map();

  const texDesc = (label) => ({
    label,
    size: [size, size, totalLayers],
    mipLevelCount: mipCount,
    dimension: '2d',
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
  });

  const albedoArray = device.createTexture(texDesc('gelatin4.pbr.albedoArray'));
  const normalArray = device.createTexture(texDesc('gelatin4.pbr.normalArray'));
  const ormArray    = device.createTexture(texDesc('gelatin4.pbr.ormArray'));

  const bakeBgl = device.createBindGroupLayout({
    label: 'gelatin4.pbr.bakeBgl',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
    ],
  });

  const normalBgl = device.createBindGroupLayout({
    label: 'gelatin4.pbr.normalBgl',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
    ],
  });

  const mipBgl = device.createBindGroupLayout({
    label: 'gelatin4.pbr.mipBgl',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
    ],
  });

  const [bakePipeline, normalPipeline, mipPipeline] = await Promise.all([
    device.createComputePipelineAsync({
      label: 'gelatin4.pbr.bakePipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bakeBgl] }),
      compute: {
        module: device.createShaderModule({ label: 'gelatin4.pbr.bakeModule', code: BAKE_BUILTIN_WGSL }),
        entryPoint: 'cs_bake_material',
      },
    }),
    device.createComputePipelineAsync({
      label: 'gelatin4.pbr.normalPipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [normalBgl] }),
      compute: {
        module: device.createShaderModule({ label: 'gelatin4.pbr.normalModule', code: BAKE_NORMAL_WGSL }),
        entryPoint: 'cs_bake_normal',
      },
    }),
    device.createComputePipelineAsync({
      label: 'gelatin4.pbr.mipPipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [mipBgl] }),
      compute: {
        module: device.createShaderModule({ label: 'gelatin4.pbr.mipModule', code: MIP_DOWNSAMPLE_WGSL }),
        entryPoint: 'cs_mip_downsample',
      },
    }),
  ]);

  // Compile custom author field materials if provided
  const customPipelines = [];
  for (let i = 0; i < extras.length; i++) {
    const ext = extras[i];
    const layerIdx = PBR_BASE_LAYER_COUNT + i;
    const key = ext.id ?? ext.name ?? `custom_${i}`;
    customLayerMap.set(key, layerIdx);
    try {
      const code = buildCustomFieldBakeWgsl(ext.wgsl);
      const mod = device.createShaderModule({ label: `gelatin4.pbr.custom.${key}`, code });
      const pipe = await device.createComputePipelineAsync({
        label: `gelatin4.pbr.customPipe.${key}`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [bakeBgl] }),
        compute: { module: mod, entryPoint: 'cs_bake_custom' },
      });
      customPipelines.push({ layerIdx, pipe, seed: ext.seed ?? (101 + i * 17), scale: ext.scale ?? 1.0, bumpScale: ext.bumpScale ?? 3.2 });
    } catch (err) {
      console.warn(`[Gelatin4 PBR Baker] Custom field material "${key}" failed to compile; falling back to plaster.`, err);
      customPipelines.push({ layerIdx, pipe: null, seed: 101 + i * 17, scale: 1.0, bumpScale: 2.0 });
    }
  }

  const tDispatch0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  // Uniform buffers aligned to 256 bytes per layer/mip so everything submits in ONE command buffer!
  const align = 256;
  const bakeUniformBuf = device.createBuffer({
    label: 'gelatin4.pbr.bakeUniforms',
    size: totalLayers * align,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const bakeData = new ArrayBuffer(totalLayers * align);
  const normalUniformBuf = device.createBuffer({
    label: 'gelatin4.pbr.normalUniforms',
    size: totalLayers * align,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const normalData = new ArrayBuffer(totalLayers * align);

  for (let layer = 0; layer < totalLayers; layer++) {
    const isCustom = layer >= PBR_BASE_LAYER_COUNT;
    const ext = isCustom ? customPipelines[layer - PBR_BASE_LAYER_COUNT] : null;
    const u32 = new Uint32Array(bakeData, layer * align, 4);
    const f32 = new Float32Array(bakeData, layer * align, 4);
    u32[0] = (isCustom && !ext?.pipe) ? 0 : layer;
    u32[1] = size;
    f32[2] = isCustom ? (ext?.seed ?? 101) : (17.0 + layer * 31.0);
    f32[3] = isCustom ? (ext?.scale ?? 1.0) : 1.0;

    const nu32 = new Uint32Array(normalData, layer * align, 4);
    const nf32 = new Float32Array(normalData, layer * align, 4);
    nu32[0] = size;
    nf32[1] = isCustom ? (ext?.bumpScale ?? 3.2) : (BUILTIN_BUMP_SCALES[layer] ?? 3.0);
    nu32[2] = 0;
    nu32[3] = 0;
  }
  device.queue.writeBuffer(bakeUniformBuf, 0, bakeData);
  device.queue.writeBuffer(normalUniformBuf, 0, normalData);

  const mipSlots = (mipCount - 1) * 2;
  const mipUniformBuf = device.createBuffer({
    label: 'gelatin4.pbr.mipUniforms',
    size: mipSlots * align,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const mipData = new ArrayBuffer(mipSlots * align);
  for (let m = 1; m < mipCount; m++) {
    const dstSize = Math.max(1, size >> m);
    for (let isN = 0; isN < 2; isN++) {
      const slot = (m - 1) * 2 + isN;
      const u32 = new Uint32Array(mipData, slot * align, 4);
      u32[0] = dstSize;
      u32[1] = isN;
      u32[2] = 0;
      u32[3] = 0;
    }
  }
  device.queue.writeBuffer(mipUniformBuf, 0, mipData);

  const encoder = device.createCommandEncoder({ label: 'gelatin4.pbr.bakeEncoder' });
  const wg0 = Math.ceil(size / 8);

  // 1. Bake mip 0 Albedo + ORM (with Height in A) for all layers
  {
    const pass = encoder.beginComputePass({ label: 'gelatin4.pbr.bakeBaseMip0' });
    for (let layer = 0; layer < totalLayers; layer++) {
      const isCustom = layer >= PBR_BASE_LAYER_COUNT;
      const ext = isCustom ? customPipelines[layer - PBR_BASE_LAYER_COUNT] : null;
      pass.setPipeline((isCustom && ext?.pipe) ? ext.pipe : bakePipeline);
      const bg = device.createBindGroup({
        layout: bakeBgl,
        entries: [
          { binding: 0, resource: { buffer: bakeUniformBuf, offset: layer * align, size: 16 } },
          { binding: 1, resource: albedoArray.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }) },
          { binding: 2, resource: ormArray.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }) },
        ],
      });
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(wg0, wg0, 1);
    }
    pass.end();
  }

  // 2. Bake mip 0 Seamless Periodic Sobel Normals from ORM.a Height for all layers
  {
    const pass = encoder.beginComputePass({ label: 'gelatin4.pbr.bakeNormalsMip0' });
    pass.setPipeline(normalPipeline);
    for (let layer = 0; layer < totalLayers; layer++) {
      const bg = device.createBindGroup({
        layout: normalBgl,
        entries: [
          { binding: 0, resource: { buffer: normalUniformBuf, offset: layer * align, size: 16 } },
          { binding: 1, resource: ormArray.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }) },
          { binding: 2, resource: normalArray.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }) },
        ],
      });
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(wg0, wg0, 1);
    }
    pass.end();
  }

  // 3. Generate mipmaps 1..9 for all 3 texture arrays & all layers
  const arrays = [
    { tex: albedoArray, isNormal: 0 },
    { tex: normalArray, isNormal: 1 },
    { tex: ormArray,    isNormal: 0 },
  ];
  for (let m = 1; m < mipCount; m++) {
    const dstSize = Math.max(1, size >> m);
    const wg = Math.ceil(dstSize / 8);
    const pass = encoder.beginComputePass({ label: `gelatin4.pbr.mip${m}` });
    pass.setPipeline(mipPipeline);
    for (const arr of arrays) {
      const slot = (m - 1) * 2 + arr.isNormal;
      for (let layer = 0; layer < totalLayers; layer++) {
        const bg = device.createBindGroup({
          layout: mipBgl,
          entries: [
            { binding: 0, resource: { buffer: mipUniformBuf, offset: slot * align, size: 16 } },
            { binding: 1, resource: arr.tex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: m - 1, mipLevelCount: 1 }) },
            { binding: 2, resource: arr.tex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: m, mipLevelCount: 1 }) },
          ],
        });
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wg, wg, 1);
      }
    }
    pass.end();
  }

  device.queue.submit([encoder.finish()]);
  const tDispatch1 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  device.queue.onSubmittedWorkDone().then(() => {
    try { bakeUniformBuf.destroy(); } catch {}
    try { normalUniformBuf.destroy(); } catch {}
    try { mipUniformBuf.destroy(); } catch {}
  });

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const albedoView = albedoArray.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: totalLayers, baseMipLevel: 0, mipLevelCount: mipCount });
  const normalView = normalArray.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: totalLayers, baseMipLevel: 0, mipLevelCount: mipCount });
  const ormView    = ormArray.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: totalLayers, baseMipLevel: 0, mipLevelCount: mipCount });

  return {
    albedoArray,
    normalArray,
    ormArray,
    albedoView,
    normalView,
    ormView,
    layerCount: totalLayers,
    mipCount,
    size,
    customLayerMap,
    bakeTimeMs: tDispatch1 - tDispatch0,
    totalInitMs: t1 - t0,
    destroy() {
      try { albedoArray.destroy(); } catch {}
      try { normalArray.destroy(); } catch {}
      try { ormArray.destroy(); } catch {}
    },
  };
}
