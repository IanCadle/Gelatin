// The sky, air and surfaces of the software backend: the formulas of src/gpu/pbr-include.mjs in JavaScript.
// Functions write a colour into `out` instead of returning a new array, because they run several times for each pixel.
import { clamp, ENV_MODES, linearToSrgb, vec3 } from '../core/index.mjs';

const { PI, abs, exp, max, min, sqrt } = Math;
const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const pow5 = (v) => { const c = clamp(1 - v, 0, 1), c2 = c * c; return c2 * c2 * c; };
const GGX = (nh, a) => { const k = a / max(1 - nh * nh + (nh * a) * (nh * a), 1e-7); return (k * k) / PI; };
const visible = (nv, nl, a) => { const q = a * a; return 0.5 / max(nl * sqrt(nv * nv * (1 - q) + q) + nv * sqrt(nl * nl * (1 - q) + q), 1e-5); };
const dCh = (r, nh) => { const a = max(r * r, 0.0049), ir = 1 / a; return (2 + ir) * max(1 - nh * nh, 0.0078125) ** (ir * 0.5) / (2 * PI); };
const vSh = (nv, nl) => 1 / max(4 * (nl + nv - nl * nv), 1e-4);
const eSh = (x, r) => clamp(0.157 * r + (0.92 - 0.5 * r) * (1 - clamp(x, 0, 1)) ** (2.5 + 2.5 * (1 - r)), 0, 1);
/** Analytical height-correlated GGX directional albedo (scale, bias) matching Smith V_GGX, returning Ess = scale + bias. */
function ggxAB(rough, nv, out) {
  const a = rough * rough, x = 1 - nv;
  const ess = clamp(1 / (1 + a * a * (0.171 * nv + 1.81 * nv * nv) + a * (2.14 * nv * x + 0.128 * x)), 0.15, 1);
  const tb = min(pow5(nv) / (1 + 35 * a * rough * x * x), ess);
  out[0] = ess - tb; out[1] = tb;
  return ess;
}
const ggxE = (f0, r, nv, ab) => { const ess = ggxAB(r, nv, ab); return clamp((f0 * ab[0] + ab[1]) * (1 + f0 * (1 / ess - 1)), 0, 0.999); };
const ggxEAvg = (f0, r, ab) => 0.5 * (ggxE(f0, r, 0.45970084, ab) + ggxE(f0, r, 0.88807383, ab));
/** Reflectance of glass or water for light that arrives at cosine `ci`. */
function dielectric(ci, ior) {
  const c = clamp(ci, 0, 1), q = ior * ior - 1 + c * c;
  if (q <= 0) return 1;
  const g = sqrt(q), a = (g - c) / (g + c), b = (c * (g + c) - 1) / max(c * (g - c) + 1, 1e-5);
  return clamp(0.5 * a * a * (1 + b * b), 0, 1);
}

const hash = (x, y) => {
  const fract = (v) => v - Math.floor(v);
  let a = fract(x * 0.1031), b = fract(y * 0.1031), c = a;
  const d = a * (b + 33.33) + b * (c + 33.33) + c * (a + 33.33);
  a += d; b += d; c += d;
  return fract((a + b) * c);
};
function valueNoise(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy, u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
  const top = hash(ix, iy) * (1 - u) + hash(ix + 1, iy) * u, low = hash(ix, iy + 1) * (1 - u) + hash(ix + 1, iy + 1) * u;
  return top * (1 - v) + low * v;
}

/** Display tone curve (`0` AgX, `1` Khronos PBR Neutral + sRGB OETF, `2` linear none + sRGB OETF). `unlit` skips camera exposure. */
export function toneMap(c, exposure, mode = 0, unlit = false) {
  const scale = unlit ? 1 : max(exposure, 0.05);
  let r = max(c[0] * scale, 0), g = max(c[1] * scale, 0), b = max(c[2] * scale, 0);
  if (mode === 2) {
    c[0] = linearToSrgb(clamp(r, 0, 1));
    c[1] = linearToSrgb(clamp(g, 0, 1));
    c[2] = linearToSrgb(clamp(b, 0, 1));
    return;
  }
  if (mode === 1) {
    const x = min(r, min(g, b)), ofs = x < 0.08 ? x - 6.25 * x * x : 0.04;
    r -= ofs; g -= ofs; b -= ofs;
    const pk = max(r, max(g, b));
    if (pk >= 0.76) {
      const d = 0.24, np = 1 - (d * d) / (pk + d - 0.76), f = np / pk, desat = 1 - 1 / (0.15 * (pk - np) + 1);
      r = r * f + (np - r * f) * desat;
      g = g * f + (np - g * f) * desat;
      b = b * f + (np - b * f) * desat;
    }
    c[0] = linearToSrgb(clamp(r, 0, 1));
    c[1] = linearToSrgb(clamp(g, 0, 1));
    c[2] = linearToSrgb(clamp(b, 0, 1));
    return;
  }
  const curve = (x) => {
    const v = (clamp(Math.log2(max(x, 1e-6)), -12.47393, 4.026069) + 12.47393) / 16.5, v2 = v * v, v4 = v2 * v2;
    return 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  };
  const x = curve(0.84248 * r + 0.07843 * g + 0.07922 * b), y = curve(0.04233 * r + 0.87847 * g + 0.07917 * b), z = curve(0.04238 * r + 0.07843 * g + 0.87914 * b);
  c[0] = clamp(1.19688 * x - 0.09802 * y - 0.09903 * z, 0, 1);
  c[1] = clamp(-0.0529 * x + 1.1519 * y - 0.09896 * z, 0, 1);
  c[2] = clamp(-0.05297 * x - 0.09804 * y + 1.15107 * z, 0, 1);
}

const SEA = [0.42, 0.135, 0.058], FOAMY = [0.04, 0.36, 0.34]; // what water soaks up in each metre, and how a lit crest glows

export function createLight(env, cam, time) {
  const mode = ENV_MODES[env.preset] ?? 0, studio = mode === 5, night = mode === 3;
  const [sx, sy, sz] = env.sunDir, [ex, ey, ez] = cam.eye, { sunColor, sunIntensity, skyZenith, skyHorizon, groundColor, fogDensity } = env;
  const isOrtho = cam.projGL?.[15] === 1, ovx = cam.view[2], ovy = cam.view[6], ovz = cam.view[10];
  const ambient = max(env.ambientIntensity, 0.05), clear = studio || fogDensity <= 1e-5;
  const boxes = env.softboxes.filter((b) => b.intensity > 0.001).map((b) => {
    const x = vec3.normalize(vec3.cross(abs(b.dir[1]) > 0.94 ? [1, 0, 0] : [0, 1, 0], b.dir));
    return { ...b, x, y: vec3.cross(b.dir, x), card: max(b.width, 0.08), spread: clamp(b.width, 0.06, 0.85) };
  });
  const glow = 0.55 * (1 - smoothstep(-0.05, 0.42, clamp(sy, -0.2, 1))), haze = (night ? 0.015 : 0.055) * max(sunIntensity * 0.32, 0.25) * 0.3916 / (4 * PI);
  const a = [0, 0, 0], e = [0, 0, 0], r0 = [0, 0, 0], r1 = [0, 0, 0], shEnv = [0, 0, 0], F0 = [0, 0, 0];
  const abV = [0, 0], abL = [0, 0], abA1 = [0, 0], abA2 = [0, 0], abC = [0, 0], Ev = [0, 0, 0], Eavg = [0, 0, 0], through = [0, 0, 0];

  function studioSky(x, y, z, cards, out) {
    const h = clamp(y, -1, 1), up = max(h, 0) ** 0.55, down = 1 - smoothstep(-0.35, 0.04, h), band = max(1 - abs(h - 0.06) * 2.1, 0) ** 3;
    const layer = (low, high, floor, rim) => { const c = low + (high - low) * up; return c + (floor - c) * down + rim * band; };
    out[0] = layer(0.045, 0.018, 0.014, 0.028); out[1] = layer(0.052, 0.022, 0.016, 0.034); out[2] = layer(0.068, 0.03, 0.021, 0.046);
    if (cards) for (const b of boxes) {
      const toward = x * b.dir[0] + y * b.dir[1] + z * b.dir[2];
      if (toward <= 0.05) continue;
      const px = x / toward - b.dir[0], py = y / toward - b.dir[1], pz = z / toward - b.dir[2], w = b.card, tall = w * 0.55;
      const u = px * b.x[0] + py * b.x[1] + pz * b.x[2], v = px * b.y[0] + py * b.y[1] + pz * b.y[2];
      const k = b.intensity * 0.85 * (1 - smoothstep(-0.02, 0.06, max(abs(u) - w, abs(v) - tall))) * (1 - 0.25 * min(Math.hypot(u / w, v / tall), 1));
      for (let i = 0; i < 3; i++) out[i] += b.color[i] * k;
    }
  }

  /** Daylight without the sun itself. */
  function air(x, y, z, out) {
    const toSun = clamp(x * sx + y * sy + z * sz, -1, 1), h = 1 - clamp(y, 0, 1), n = max(1.6084 - 1.56 * toSun, 0.008), h2 = h * h, h4 = h2 * h2;
    const low = h ** 3.2, sun = glow * h4 * h2 * max(toSun * 0.5 + 0.5, 0) ** 3 + 0.14 * h4 + haze / (n * sqrt(n));
    const floor = y < 0 ? 1 - smoothstep(-0.35, 0, y) : 0, lit = max(env.ambientIntensity, 0.2);
    for (let i = 0; i < 3; i++) {
      const c = skyZenith[i] + (skyHorizon[i] - skyZenith[i]) * low + sunColor[i] * sun;
      out[i] = max(c + (groundColor[i] * lit - c) * floor, 0);
    }
  }

  function sky(x, y, z, withSun, out) {
    const l = Math.hypot(x, y, z) || 1;
    x /= l; y /= l; z /= l;
    if (studio) { studioSky(x, y, z, withSun, out); return; }
    air(x, y, z, out);
    if (!withSun) return;
    const k = clamp(x * sx + y * sy + z * sz, -1, 1);
    if (night) {
      const moon = smoothstep(0.9991, 0.99965, k) * 4.5 + max(k, 0) ** 48 * 0.28;
      out[0] += 0.78 * moon; out[1] += 0.86 * moon; out[2] += moon;
    } else {
      const disc = (smoothstep(0.99935, 0.99982, k) * 28 + max(k, 0) ** 220 * 2.2) * max(sunIntensity * 0.35, 0.4);
      for (let i = 0; i < 3; i++) out[i] += sunColor[i] * disc;
    }
  }

  const mixInto = (c, other, k) => { for (let i = 0; i < 3; i++) c[i] += (other[i] - c[i]) * k; };

  /** Fade a colour at a point of the world towards the sky. */
  function fog(c, x, y, z) {
    if (clear) return;
    const dx = x - ex, dy = y - ey, dz = z - ez, s = max(Math.hypot(dx, dy, dz), 1e-4), thin = exp(-max(y - env.waterLevel, 0) * max(env.fogHeightFalloff, 0.002));
    sky(dx / s, max(dy / s, 0.005), dz / s, false, a);
    mixInto(c, a, clamp(1 - exp(-s * fogDensity * (0.35 + 0.65 * thin)), 0, 0.96));
  }
  function fadeOut(c, x, y, z) {
    if (clear) return;
    const dx = x - ex, dy = y - ey, dz = z - ez, k = smoothstep(min(cam.far * 0.32, 145), min(cam.far * 0.8, 380), Math.hypot(dx, dy, dz));
    if (k <= 1e-4) return;
    sky(dx, dy, dz, false, a);
    mixInto(c, a, k);
  }

  function mirrored(x, y, z, rough, blur, out) {
    const soft = rough < 0.72 ? a : out;
    if (studio) { soft[0] = 0.16; soft[1] = 0.18; soft[2] = 0.22; } else air(x * 0.4, max(y * 0.4 + 0.25, 0.05), z * 0.4, soft);
    if (rough >= 0.72) return;
    sky(x, y, z, rough < 0.36, out);
    mixInto(out, soft, clamp(blur, 0, 1));
  }
  function environmentBrdf(rough, nv) {
    const q = 1 - rough, k = min(q * q, 2 ** (-9.28 * nv)) * q + 0.0425 - 0.0275 * rough;
    return [-1.04 * k + 1.04 - 0.572 * rough, 1.04 * k - 0.04 + 0.022 * rough];
  }

  /** p: the point. n: its normal. m: the material. Everything else is what the pixel itself says. */
  function surface(px, py, pz, nx, ny, nz, m, albedo, rough, metal, coat, ao, glowing, out, ext = null, aov = 0, skyVis = 1) {
    const dOn = aov !== 9 ? 1 : 0, sOn = aov !== 8 ? 1 : 0;
    if (m.unlit) { for (let i = 0; i < 3; i++) out[i] = aov === 9 ? 0 : aov === 8 ? albedo[i] : albedo[i] + glowing[i]; return; }
    let vx = isOrtho ? ovx : ex - px, vy = isOrtho ? ovy : ey - py, vz = isOrtho ? ovz : ez - pz;
    const vl = isOrtho ? 1 : (Math.hypot(vx, vy, vz) || 1);
    vx /= vl; vy /= vl; vz /= vl;
    const facing = nx * vx + ny * vy + nz * vz, nv = max(facing, 1e-4), nl = nx * sx + ny * sy + nz * sz, alpha = max(rough * rough, 0.0025);
    const rx = 2 * facing * nx - vx, ry = 2 * facing * ny - vy, rz = 2 * facing * nz - vz;
    const cN = ext?.coatNormal, cnx = cN ? cN[0] : nx, cny = cN ? cN[1] : ny, cnz = cN ? cN[2] : nz;
    const facingC = cnx * vx + cny * vy + cnz * vz, nvC = max(facingC, 1e-4), nlC = cnx * sx + cny * sy + cnz * sz;
    const rcx = 2 * facingC * cnx - vx, rcy = 2 * facingC * cny - vy, rcz = 2 * facingC * cnz - vz;
    const coatRough = clamp(ext?.coatRough ?? m.clearcoatRoughness, 0.02, 0.95), coatAlpha = max(coatRough * coatRough, 4e-4);
    const ccIor = clamp(ext?.coatIor ?? m.clearcoatIor ?? 1.5, 1, 3), ccR0 = (ccIor - 1) / (ccIor + 1), ccF0 = ccR0 * ccR0;
    const coatAdd = m.clearcoatMode === 'additive';
    const rawSss = clamp(ext?.sss ?? m.sss ?? 0, 0, 1), thOv = ext?.thickness;
    const sss = rawSss > 0.005 ? rawSss : (m.ssss && thOv != null ? clamp(m.ssssStrength ?? 1, 0, 1) : 0);
    const ior = max(m.ior ?? 1.5, 1), iF = (ior - 1) / (ior + 1), iF0 = iF * iF;
    const spF = ext?.specular != null ? 1 : clamp(m.specularFactor ?? 1, 0, 1);
    const spC = m.specularColor;
    const f90 = ext?.specular != null ? 1 : spF + (1 - spF) * metal;
    const f0Ext = ext?.specular != null ? clamp(0.04 * max(ext.specular, 0), 0, 0.99) : -1;
    const shC = ext?.sheenColor ?? m.sheenColor, shR = clamp(ext?.sheenRough ?? m.sheenRoughness ?? 0.5, 0.07, 1);
    const shM = shC ? max(shC[0], shC[1], shC[2]) : 0;
    const essV = ggxAB(rough, nv, abV), ms = 1 / essV - 1;
    const essA1 = ggxAB(rough, 0.45970084, abA1), essA2 = ggxAB(rough, 0.88807383, abA2), msA1 = 1 / essA1 - 1, msA2 = 1 / essA2 - 1;
    for (let i = 0; i < 3; i++) {
      const f0d = f0Ext >= 0 ? f0Ext : Math.min(iF0 * max(spC ? spC[i] : 1, 0), 1) * spF;
      const f0 = f0d + (albedo[i] - f0d) * metal;
      F0[i] = f0;
      Ev[i] = clamp((f0 * abV[0] + f90 * abV[1]) * (1 + f0 * ms), 0, 0.999);
      Eavg[i] = 0.5 * (clamp((f0 * abA1[0] + f90 * abA1[1]) * (1 + f0 * msA1), 0, 0.999) + clamp((f0 * abA2[0] + f90 * abA2[1]) * (1 + f0 * msA2), 0, 0.999));
      out[i] = 0; through[i] = 0;
    }
    let cEssV = 1, cMs = 1, cEv = 0, cEavg = 0;
    if (coat > 0.005) {
      cEssV = ggxAB(coatRough, nvC, abC); cMs = 1 + ccF0 * (1 / cEssV - 1);
      cEv = clamp((ccF0 * abC[0] + abC[1]) * cMs, 0, 0.999);
      cEavg = ggxEAvg(ccF0, coatRough, abC);
    }

    const dimmed = (ext?.pomShadow ?? 1) * (1 + (smoothstep(0.12, 0.68, ao) - 1) * 0.35 * (1 - max(nl, 0)));
    let shine = 0, fresnel = 0, keep = 1, coatShine = 0, shDirect = 0, shAtten = 1, essL = 1, msL = 0;
    if (nl > 0 || (coat > 0.005 && nlC > 0)) {
      const hx = vx + sx, hy = vy + sy, hz = vz + sz, hl = Math.hypot(hx, hy, hz) || 1;
      fresnel = pow5((vx * hx + vy * hy + vz * hz) / hl);
      if (nl > 0) {
        const nh = max((nx * hx + ny * hy + nz * hz) / hl, 0);
        shine = GGX(nh, alpha) * visible(nv, nl, alpha);
        essL = ggxAB(rough, nl, abL); msL = 1 / essL - 1;
        if (shM > 0.001) { shAtten = 1 - shM * max(eSh(nv, shR), eSh(nl, shR)); shDirect = dCh(shR, nh) * vSh(nv, nl) * nl; }
      }
      if (coat > 0.005) {
        if (nlC > 0) {
          const nhC = max((cnx * hx + cny * hy + cnz * hz) / hl, 0);
          const k = (ccF0 + (1 - ccF0) * fresnel) * coat;
          const cEl = ggxE(ccF0, coatRough, nlC, abC);
          keep = coatAdd ? 1 : (1 - coat * cEv) * (1 - coat * cEl) / max(1 - coat * cEavg, 1e-3);
          coatShine = k * GGX(nhC, coatAlpha) * visible(nvC, nlC, coatAlpha) * cMs * nlC * sOn;
        } else if (!coatAdd) {
          keep = 1 - coat * cEv;
        }
      }
    }
    if (sss > 0.005 && dOn) {
      const wrap = max((nl + 0.55) / 1.55, 0) * 0.25, dl = (1 - metal) / PI;
      if (thOv != null) {
        const hasAbs = m.absorption[0] ** 2 + m.absorption[1] ** 2 + m.absorption[2] ** 2 > 0.001;
        const thD = max(clamp(thOv, 0, 1) * 2.5, 0.05), back = max(-(vx * sx + vy * sy + vz * sz), 0) ** 3 * 0.85 + max(-nl, 0) * 0.25;
        for (let i = 0; i < 3; i++) {
          const sig = hasAbs ? max(m.absorption[i], 0.05) : (i === 0 ? 0.55 : i === 1 ? 2.6 : 4.2);
          through[i] = sss * (wrap + exp(-sig * thD) * back) * dl;
        }
      } else {
        const t0 = sss * (wrap + max(-(vx * sx + vy * sy + vz * sz), 0) ** 3 * 0.65) * dl;
        through[0] = through[1] = through[2] = t0;
      }
    }
    for (let i = 0; i < 3; i++) {
      const f = F0[i] + (f90 - F0[i]) * fresnel, mc = 1 + F0[i] * ms;
      const El = nl > 0 ? clamp((F0[i] * abL[0] + f90 * abL[1]) * (1 + F0[i] * msL), 0, 0.999) : 0;
      const diffW = (1 - Ev[i]) * (1 - El) / max(1 - Eavg[i], 1e-3);
      const baseDir = nl > 0 ? ((diffW * (1 - metal) * albedo[i] / PI * dOn + f * shine * mc * sOn) * nl * shAtten + (shM > 0.001 ? shC[i] * shDirect * sOn : 0)) : 0;
      out[i] = (baseDir * keep + coatShine + albedo[i] * through[i]) * sunColor[i] * sunIntensity * dimmed;
    }

    if (studio) for (const b of boxes) {
      const [bx, by, bz] = b.dir, along = bx * rx + by * ry + bz * rz, wide = max(clamp(rough * rough + b.spread * 0.24, 0.001225, 1), 0.0025);
      let lx = along * rx - bx, ly = along * ry - by, lz = along * rz - bz;
      const reach = clamp(b.spread / max(Math.hypot(lx, ly, lz), 1e-4), 0, 1);
      lx = bx + lx * reach; ly = by + ly * reach; lz = bz + lz * reach;
      const ll = Math.hypot(lx, ly, lz), l = (nx * lx + ny * ly + nz * lz) / ll, base = 0.18 + 0.82 * max(nx * bx + ny * by + nz * bz, 0);
      let spec = 0, f5 = 0, gloss = 0, keepB = 1;
      if (l > 0) {
        const hx = vx + lx / ll, hy = vy + ly / ll, hz = vz + lz / ll, hl = Math.hypot(hx, hy, hz) || 1, nh = max((nx * hx + ny * hy + nz * hz) / hl, 0);
        f5 = pow5((vx * hx + vy * hy + vz * hz) / hl);
        spec = GGX(nh, wide) * visible(nv, l, wide) * l * clamp(alpha / wide * 1.15, 0.22, 1);
      }
      if (coat > 0.005) {
        const alongC = bx * rcx + by * rcy + bz * rcz;
        let lcx = alongC * rcx - bx, lcy = alongC * rcy - by, lcz = alongC * rcz - bz;
        const reachC = clamp(b.spread / max(Math.hypot(lcx, lcy, lcz), 1e-4), 0, 1);
        lcx = bx + lcx * reachC; lcy = by + lcy * reachC; lcz = bz + lcz * reachC;
        const llc = Math.hypot(lcx, lcy, lcz), lC = (cnx * lcx + cny * lcy + cnz * lcz) / llc;
        if (!coatAdd) keepB = 1 - coat * cEv;
        if (lC > 0) {
          const hcx = vx + lcx / llc, hcy = vy + lcy / llc, hcz = vz + lcz / llc, hcl = Math.hypot(hcx, hcy, hcz) || 1;
          const nhC = max((cnx * hcx + cny * hcy + cnz * hcz) / hcl, 0), f5C = pow5((vx * hcx + vy * hcy + vz * hcz) / hcl);
          const c = max(coatAlpha + b.spread * 0.16, 4e-4);
          gloss = (ccF0 + (1 - ccF0) * f5C) * coat * GGX(nhC, c) * visible(nvC, lC, c) * cMs * lC * 0.85;
        }
      }
      let bShA = 1, bShD = 0;
      if (shM > 0.001) {
        const nl0 = max(nx * bx + ny * by + nz * bz, 0), h0x = vx + bx, h0y = vy + by, h0z = vz + bz, h0l = Math.hypot(h0x, h0y, h0z) || 1;
        bShA = 1 - shM * max(eSh(nv, shR), eSh(nl0, shR));
        bShD = dCh(shR, max((nx * h0x + ny * h0y + nz * h0z) / h0l, 0)) * vSh(nv, max(nl0, 0.01)) * nl0;
      }
      for (let i = 0; i < 3; i++) {
        const bCol = (((1 - Ev[i]) * (1 - metal) * albedo[i] / PI * base * dOn + (F0[i] + (f90 - F0[i]) * f5) * spec * (1 + F0[i] * ms) * sOn) * bShA + (shM > 0.001 ? shC[i] * bShD * sOn : 0)) * keepB + gloss * sOn;
        out[i] += bCol * b.color[i] * b.intensity;
      }
    }

    if (studio) { const up = ny * 0.5 + 0.5; e[0] = 0.07 + 0.21 * up; e[1] = 0.08 + 0.22 * up; e[2] = 0.1 + 0.24 * up; } else {
      air(nx * 0.5, max(ny * 0.7 + 0.3, 0.08), nz * 0.5, a);
      const up = smoothstep(-0.35, 0.85, ny), bounce = 0.28 + 0.35 * max(sy, 0.05);
      for (let i = 0; i < 3; i++) { const low = groundColor[i] * bounce, high = skyHorizon[i] * 0.72 * 0.45 + a[i] * 0.55; e[i] = low + (high - low) * up; }
    }
    const open = clamp((nv + ao) ** (2 ** (-16 * rough - 1)) - 1 + ao, 0.05, 1), [eScale, eBias] = environmentBrdf(rough, nv);
    mirrored(rx, ry, rz, rough, rough * rough * 1.15, r0);
    let coatScale = 0, shEv = 0, iblKeep = 1;
    if (shM > 0.001) { shEv = eSh(nv, shR); mirrored(rx, ry, rz, max(shR, 0.5), 0.85, shEnv); }
    if (coat > 0.005) {
      mirrored(rcx, rcy, rcz, coatRough, coatRough * coatRough, r1);
      const [cs, cb] = environmentBrdf(coatRough, nvC), openC = clamp((nvC + ao) ** (2 ** (-16 * coatRough - 1)) - 1 + ao, 0.05, 1);
      coatScale = (ccF0 * cs + cb) * (1 + ccF0 * (1 / max(cs + cb, 0.05) - 1)) * coat * openC;
      if (!coatAdd) iblKeep = 1 - coat * cEv;
    }
    const vi = ext?.vertexIrr;
    if (vi && vi[3] < -0.5) {
      const viSky = clamp(-vi[3] - 1, 0, 1) * skyVis;
      const invPiAmb = 1 / (PI * ambient);
      for (let i = 0; i < 3; i++) {
        const room = max(vi[i], 0) * invPiAmb;
        e[i] = e[i] * viSky + room;
        r0[i] = r0[i] * viSky + room;
        if (shM > 0.001) shEnv[i] = shEnv[i] * viSky + room;
        if (coat > 0.005) r1[i] = r1[i] * viSky + room;
      }
    } else if (skyVis !== 1) {
      for (let i = 0; i < 3; i++) {
        e[i] *= skyVis; r0[i] *= skyVis;
        if (shM > 0.001) shEnv[i] *= skyVis;
        if (coat > 0.005) r1[i] *= skyVis;
      }
    }
    for (let i = 0; i < 3; i++) {
      const fE = clamp((F0[i] * eScale + f90 * eBias) * (1 + F0[i] * ms), 0, 1);
      let ibl = max(1 - fE, 0) * (1 - metal) * albedo[i] * e[i] * ao * dOn + r0[i] * fE * open * sOn;
      if (shM > 0.001) ibl = ibl * (1 - shM * shEv) + shC[i] * shEv * shEnv[i] * open * sOn;
      out[i] += ambient * (ibl * iblKeep + r1[i] * coatScale * sOn) + (aov === 0 ? glowing[i] : 0);
    }
    if (aov === 0) { fog(out, px, py, pz); fadeOut(out, px, py, pz); }
    for (let i = 0; i < 3; i++) out[i] = max(out[i], 0);
  }

  /** Open sea: deep, without foam or a sea bed. `crest` is how high on a wave the point is. */
  function water(px, py, pz, nx, ny, nz, m, crest, out) {
    const dx = px - ex, dy = py - ey, dz = pz - ez, s = Math.hypot(dx, dy, dz) || 1, vx = -dx / s, vy = -dy / s, vz = -dz / s, [wx, wz] = env.windDir;
    const ripple = (x, y) => valueNoise(px * 0.65 + wx * time * 0.42 + x, pz * 0.65 + wz * time * 0.42 + y) * 0.5
      + valueNoise(px * 1.45 + wz * time * 0.68 + 7.3 + x * 2.2, pz * 1.45 - wx * time * 0.68 + 11.1 + y * 2.2) * 0.32
      + valueNoise(px * 3.2 + wx * time * 1.05 - 4.2 + x * 4.5, pz * 3.2 + wz * time * 1.05 + 19.7 + y * 4.5) * 0.18;
    const h = ripple(0, 0), steep = 0.48 * (1 - smoothstep(35, 240, s) * 0.78) / 0.06, rx0 = -(ripple(0.06, 0) - h) * steep, rz0 = -(ripple(0, 0.06) - h) * steep, rl = Math.hypot(rx0, 1, rz0);
    nx += rx0 / rl * 0.55; ny /= rl; nz += rz0 / rl * 0.55;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    const facing = nx * vx + ny * vy + nz * vz, nv = max(facing, 1e-4), nl = max(nx * sx + ny * sy + nz * sz, 0);
    const hx = vx + sx, hy = vy + sy, hz = vz + sz, nh = max((nx * hx + ny * hy + nz * hz) / (Math.hypot(hx, hy, hz) || 1), 0);
    const bx = nx * 0.45 - sx, by = ny * 0.45 - sy, bz = nz * 0.45 - sz, back = max(vx * bx + vy * by + vz * bz, 0) ** 4 * clamp(crest * 0.9, 0, 1) * 0.85;
    const spark = (GGX(nh, 0.028) * visible(nv, nl, 0.028) * 0.06 + GGX(nh, 0.14) * visible(nv, nl, 0.14) * 0.025) * nl * sunIntensity, f = 0.02 + 0.98 * pow5(nv);
    sky(2 * facing * nx - vx, max(2 * facing * ny - vy, 0.015), 2 * facing * nz - vz, true, e);
    const deep = max(env.ambientIntensity * 0.7 + 0.3, 0.25), own = m.absorption, soak = own[0] ** 2 + own[1] ** 2 + own[2] ** 2 > 0.001 ? own : SEA;
    out[0] = 0.008 * deep; out[1] = 0.042 * deep; out[2] = 0.078 * deep;
    for (let i = 0; i < 3; i++) {
      const body = out[i] * (1 - exp(-40 * soak[i])) + FOAMY[i] * sunColor[i] * back;
      out[i] = body + (e[i] - body) * f + sunColor[i] * spark;
    }
    fog(out, px, py, pz);
    if (!studio) {
      const far = smoothstep(min(cam.far * 0.11, 54), min(cam.far * 0.3, 118), s);
      sky(dx, dy, dz, false, a);
      mixInto(out, a, clamp(max(far * far, (1 - smoothstep(0, 0.09, abs(dy / s))) * smoothstep(38, 96, s)), 0, 1));
    }
  }

  function glint(nx, ny, nz, vx, vy, vz, rough, ior, out) {
    const facing = nx * vx + ny * vy + nz * vz, nv = max(facing, 1e-4), nl = max(nx * sx + ny * sy + nz * sz, 0), alpha = max(rough * rough, 0.002);
    const rx = 2 * facing * nx - vx, ry = 2 * facing * ny - vy, rz = 2 * facing * nz - vz, hx = vx + sx, hy = vy + sy, hz = vz + sz, hl = Math.hypot(hx, hy, hz) || 1;
    const f = dielectric(nv, ior), k = dielectric((vx * hx + vy * hy + vz * hz) / hl, ior) * GGX(max((nx * hx + ny * hy + nz * hz) / hl, 0), alpha) * visible(nv, nl, alpha) * nl * sunIntensity;
    sky(rx, ry, rz, true, out);
    for (let i = 0; i < 3; i++) out[i] = out[i] * f + sunColor[i] * k;
    if (studio) for (const b of boxes) {
      const [bx, by, bz] = b.dir, along = bx * rx + by * ry + bz * rz;
      let lx = along * rx - bx, ly = along * ry - by, lz = along * rz - bz;
      const reach = clamp(b.spread / max(Math.hypot(lx, ly, lz), 1e-4), 0, 1);
      lx = bx + lx * reach; ly = by + ly * reach; lz = bz + lz * reach;
      const ll = Math.hypot(lx, ly, lz), l = (nx * lx + ny * ly + nz * lz) / ll;
      if (l <= 0) continue;
      const gx = vx + lx / ll, gy = vy + ly / ll, gz = vz + lz / ll, gl = Math.hypot(gx, gy, gz) || 1, c = max(rough * rough + b.spread * 0.14, 0.003);
      const s = dielectric((vx * gx + vy * gy + vz * gz) / gl, ior) * GGX(max((nx * gx + ny * gy + nz * gz) / gl, 0), c) * visible(nv, l, c) * l * b.intensity * 0.9;
      for (let i = 0; i < 3; i++) out[i] += b.color[i] * s;
    }
  }

  /** `behind(shiftX, shiftY, out)` reads the picture behind the glass, moved by a part of its width and height. */
  function glass(px, py, pz, nx, ny, nz, m, albedo, thick, curvature, inside, right, up, behind, out) {
    let vx = ex - px, vy = ey - py, vz = ez - pz;
    const vl = Math.hypot(vx, vy, vz) || 1, ior = max(m.ior, 1.05), q = m.thickness * max(thick, 0.25);
    vx /= vl; vy /= vl; vz /= vl;
    if (inside) {
      behind(0, 0, out);
      glint(-nx, -ny, -nz, vx, vy, vz, clamp(m.roughness, 0.02, 0.65), ior, r0);
      for (let i = 0; i < 3; i++) out[i] += r0[i] * 0.28 * m.transmission * exp(-m.absorption[i] * max(q, 0.005)) * albedo[i];
      return;
    }
    const facing = nx * vx + ny * vy + nz * vz, nv = max(facing, 1e-4), f = dielectric(nv, ior), deep = max(q, 0.004), bend = (ior - 1) * clamp(deep * 0.35 + 0.035, 0.015, 0.16) * (1 - nv * 0.55);
    behind(-(nx * right[0] + ny * right[1] + nz * right[2]) * bend, -(nx * up[0] + ny * up[1] + nz * up[2]) * bend, out);
    const path = deep / max(sqrt(max(1 - (1 - nv * nv) / (ior * ior), 0.02)), 0.15), nl = max(nx * sx + ny * sy + nz * sz, 0);
    glint(nx, ny, nz, vx, vy, vz, clamp(m.roughness, 0.02, 0.85), ior, r0);
    sky(2 * facing * nx - vx, 2 * facing * ny - vy, 2 * facing * nz - vz, true, r1);
    const edge = (1 - nv) ** 4 * (0.18 + 0.35 * clamp(curvature, 0, 1)) * m.transmission;
    for (let i = 0; i < 3; i++) {
      out[i] = out[i] * exp(-m.absorption[i] * path) * (0.45 + 0.55 * albedo[i]) * (1 - f) * m.transmission
        + albedo[i] / PI * (nl * sunColor[i] * sunIntensity + max(env.ambientIntensity, 0.15) * 0.8) * (1 - f) * (1 - m.transmission) + r0[i] + r1[i] * edge + m.emissive[i];
    }
    fog(out, px, py, pz);
    for (let i = 0; i < 3; i++) out[i] = max(out[i], 0);
  }

  return { sky, surface, water, glass, sunDir: [sx, sy, sz], sunIntensity };
}
