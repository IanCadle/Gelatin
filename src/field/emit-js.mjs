// @gelatin/engine/field/emit-js — Compiles Field AST into a fast JIT-compiled CPU JS evaluator
// with 1:1 bit-exact lattice hash / procedural noise / Voronoi / SDF parity with WGSL and GLSL 300 es,
// plus compileSdfCpu() providing eval, gradient, normal, curvature, AO, WGSL, and GLSL.

import { analyzeFieldGraph, invokeBuilder, TYPE_WIDTH, INPUT_TYPES } from './ast.mjs';
import { emitWGSL } from './emit-wgsl.mjs';
import { emitGLSL } from './emit-glsl.mjs';
import {
  planBandLimit, makeBlCpuRuntime, normDpVec, maxCompCpu, zeroFwCpu,
  evalNodeFwCpu, evalNodeLvCpu, applyLostBumpRoughnessCpu,
} from './band-limit.mjs';

// --- 1:1 Deterministic Runtime Matching WGSL & GLSL 300 es (PCG3D/2D + Quilez Voronoi) ---
const pcgScratch = /* @__PURE__ */ new Uint32Array(3);
const INV_24 = 1.0 / 16777216.0;

function g4_pcg3d_into(ix, iy, iz) {
  let x = (Math.imul(ix | 0, 1664525) + 1013904223) >>> 0;
  let y = (Math.imul(iy | 0, 1664525) + 1013904223) >>> 0;
  let z = (Math.imul(iz | 0, 1664525) + 1013904223) >>> 0;
  x = (x + Math.imul(y, z)) >>> 0;
  y = (y + Math.imul(z, x)) >>> 0;
  z = (z + Math.imul(x, y)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  y = (y ^ (y >>> 16)) >>> 0;
  z = (z ^ (z >>> 16)) >>> 0;
  x = (x + Math.imul(y, z)) >>> 0;
  y = (y + Math.imul(z, x)) >>> 0;
  z = (z + Math.imul(x, y)) >>> 0;
  pcgScratch[0] = x;
  pcgScratch[1] = y;
  pcgScratch[2] = z;
}

function g4_pcg2d_into(ix, iy) {
  let x = (Math.imul(ix | 0, 1664525) + 1013904223) >>> 0;
  let y = (Math.imul(iy | 0, 1664525) + 1013904223) >>> 0;
  x = (x + Math.imul(y, 1664525)) >>> 0;
  y = (y + Math.imul(x, 1664525)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  y = (y ^ (y >>> 16)) >>> 0;
  x = (x + Math.imul(y, 1664525)) >>> 0;
  y = (y + Math.imul(x, 1664525)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  y = (y ^ (y >>> 16)) >>> 0;
  pcgScratch[0] = x;
  pcgScratch[1] = y;
}

function g4_hash_lat(ix, iy, iz) {
  g4_pcg3d_into(ix, iy, iz);
  return pcgScratch[0];
}

function g4_hash_lat2(ix, iy) {
  g4_pcg2d_into(ix, iy);
  return pcgScratch[0];
}

function g4_hash33(ix, iy, iz) {
  g4_pcg3d_into(ix, iy, iz);
  return [(pcgScratch[0] >>> 8) * INV_24, (pcgScratch[1] >>> 8) * INV_24, (pcgScratch[2] >>> 8) * INV_24];
}

function g4_hash3(ix, iy, iz) {
  g4_pcg3d_into(ix, iy, iz);
  return (((pcgScratch[0] ^ pcgScratch[1] ^ pcgScratch[2]) >>> 0) >>> 8) * INV_24;
}

function g4_hash22(ix, iy) {
  g4_pcg2d_into(ix, iy);
  return [(pcgScratch[0] >>> 8) * INV_24, (pcgScratch[1] >>> 8) * INV_24];
}

function g4_hash2(ix, iy) {
  g4_pcg2d_into(ix, iy);
  return (((pcgScratch[0] ^ pcgScratch[1]) >>> 0) >>> 8) * INV_24;
}

function g4_grad2(h, px, py) {
  const g = h & 7;
  const a = (g & 1) === 0 ? 1.0 : -1.0;
  const b = (g & 2) === 0 ? 0.5 : -0.5;
  return g < 4 ? (a * px + b * py) : (b * px + a * py);
}

function g4_noise2d_xy(px, py) {
  const flx = Math.floor(px);
  const fly = Math.floor(py);
  const ix = flx | 0;
  const iy = fly | 0;
  const fx = px - flx;
  const fy = py - fly;
  const ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
  const uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
  const n00 = g4_grad2(g4_hash_lat2(ix,     iy),     fx,       fy);
  const n10 = g4_grad2(g4_hash_lat2(ix + 1, iy),     fx - 1.0, fy);
  const n01 = g4_grad2(g4_hash_lat2(ix,     iy + 1), fx,       fy - 1.0);
  const n11 = g4_grad2(g4_hash_lat2(ix + 1, iy + 1), fx - 1.0, fy - 1.0);
  const nx0 = n00 + (n10 - n00) * ux;
  const nx1 = n01 + (n11 - n01) * ux;
  const val = (nx0 + (nx1 - nx0) * uy) * 0.5 + 0.5;
  return val < 0.0 ? 0.0 : (val > 1.0 ? 1.0 : val);
}

function g4_noise2d(p) {
  return g4_noise2d_xy(p[0], p[1]);
}

function g4_grad3(h, px, py, pz) {
  const g = h & 15;
  const u = g < 8 ? px : py;
  const v = g < 4 ? py : ((g === 12 || g === 14) ? px : pz);
  const a = (g & 1) === 0 ? u : -u;
  const b = (g & 2) === 0 ? v : -v;
  return a + b;
}

function g4_noise3d_xyz(px, py, pz) {
  const flx = Math.floor(px);
  const fly = Math.floor(py);
  const flz = Math.floor(pz);
  const ix = flx | 0;
  const iy = fly | 0;
  const iz = flz | 0;
  const fx = px - flx;
  const fy = py - fly;
  const fz = pz - flz;
  const ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
  const uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
  const uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
  const n000 = g4_grad3(g4_hash_lat(ix,     iy,     iz),     fx,       fy,       fz);
  const n100 = g4_grad3(g4_hash_lat(ix + 1, iy,     iz),     fx - 1.0, fy,       fz);
  const n010 = g4_grad3(g4_hash_lat(ix,     iy + 1, iz),     fx,       fy - 1.0, fz);
  const n110 = g4_grad3(g4_hash_lat(ix + 1, iy + 1, iz),     fx - 1.0, fy - 1.0, fz);
  const n001 = g4_grad3(g4_hash_lat(ix,     iy,     iz + 1), fx,       fy,       fz - 1.0);
  const n101 = g4_grad3(g4_hash_lat(ix + 1, iy,     iz + 1), fx - 1.0, fy,       fz - 1.0);
  const n011 = g4_grad3(g4_hash_lat(ix,     iy + 1, iz + 1), fx,       fy - 1.0, fz - 1.0);
  const n111 = g4_grad3(g4_hash_lat(ix + 1, iy + 1, iz + 1), fx - 1.0, fy - 1.0, fz - 1.0);
  const nx00 = n000 + (n100 - n000) * ux;
  const nx10 = n010 + (n110 - n010) * ux;
  const nx01 = n001 + (n101 - n001) * ux;
  const nx11 = n011 + (n111 - n011) * ux;
  const nxy0 = nx00 + (nx10 - nx00) * uy;
  const nxy1 = nx01 + (nx11 - nx01) * uy;
  const val = (nxy0 + (nxy1 - nxy0) * uz) * 0.5 + 0.5;
  return val < 0.0 ? 0.0 : (val > 1.0 ? 1.0 : val);
}

function g4_noise3d(p) {
  return g4_noise3d_xyz(p[0], p[1], p[2]);
}

function g4_fbm(p, octaves, lacunarity, gain) {
  let sum = 0.0;
  let amp = 0.5;
  let norm = 0.0;
  let qx = p[0], qy = p[1], qz = p[2];
  const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
  for (let i = 0; i < n; i++) {
    sum += amp * g4_noise3d_xyz(qx, qy, qz);
    norm += amp;
    qx = qx * lacunarity + 17.13;
    qy = qy * lacunarity + 31.71;
    qz = qz * lacunarity + 47.29;
    amp *= gain;
  }
  return sum / (norm > 1e-6 ? norm : 1e-6);
}

function g4_fbm2d(p, octaves, lacunarity, gain) {
  let sum = 0.0;
  let amp = 0.5;
  let norm = 0.0;
  let qx = p[0], qy = p[1];
  const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
  for (let i = 0; i < n; i++) {
    sum += amp * g4_noise2d_xy(qx, qy);
    norm += amp;
    qx = qx * lacunarity + 17.13;
    qy = qy * lacunarity + 31.71;
    amp *= gain;
  }
  return sum / (norm > 1e-6 ? norm : 1e-6);
}

function g4_ridged(p, octaves, lacunarity, gain) {
  let sum = 0.0;
  let amp = 0.5;
  let norm = 0.0;
  let qx = p[0], qy = p[1], qz = p[2];
  const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
  for (let i = 0; i < n; i++) {
    const r = 1.0 - Math.abs(g4_noise3d_xyz(qx, qy, qz) * 2.0 - 1.0);
    sum += amp * r * r;
    norm += amp;
    qx = qx * lacunarity + 17.13;
    qy = qy * lacunarity + 31.71;
    qz = qz * lacunarity + 47.29;
    amp *= gain;
  }
  return sum / (norm > 1e-6 ? norm : 1e-6);
}

function g4_ridged2d(p, octaves, lacunarity, gain) {
  let sum = 0.0;
  let amp = 0.5;
  let norm = 0.0;
  let qx = p[0], qy = p[1];
  const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
  for (let i = 0; i < n; i++) {
    const r = 1.0 - Math.abs(g4_noise2d_xy(qx, qy) * 2.0 - 1.0);
    sum += amp * r * r;
    norm += amp;
    qx = qx * lacunarity + 17.13;
    qy = qy * lacunarity + 31.71;
    amp *= gain;
  }
  return sum / (norm > 1e-6 ? norm : 1e-6);
}

function g4_voronoi2d(p) {
  const flx = Math.floor(p[0]);
  const fly = Math.floor(p[1]);
  const ix = flx | 0;
  const iy = fly | 0;
  const fpx = p[0] - flx;
  const fpy = p[1] - fly;
  let md = 8.0;
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      g4_pcg2d_into(ix + x, iy + y);
      const rx = x + (pcgScratch[0] >>> 8) * INV_24 - fpx;
      const ry = y + (pcgScratch[1] >>> 8) * INV_24 - fpy;
      const d = rx * rx + ry * ry;
      if (d < md) md = d;
    }
  }
  const r = Math.sqrt(md);
  return r > 1.0 ? 1.0 : r;
}

function g4_voronoi2_ext(p) {
  const flx = Math.floor(p[0]);
  const fly = Math.floor(p[1]);
  const ix = flx | 0;
  const iy = fly | 0;
  const fpx = p[0] - flx;
  const fpy = p[1] - fly;
  let md = 8.0;
  let mrx = 0.0, mry = 0.0;
  let mgx = 0, mgy = 0;
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      g4_pcg2d_into(ix + x, iy + y);
      const rx = x + (pcgScratch[0] >>> 8) * INV_24 - fpx;
      const ry = y + (pcgScratch[1] >>> 8) * INV_24 - fpy;
      const d = rx * rx + ry * ry;
      if (d < md) {
        md = d;
        mrx = rx; mry = ry;
        mgx = x; mgy = y;
      }
    }
  }
  let md2 = 8.0;
  for (let y = -2; y <= 2; y++) {
    for (let x = -2; x <= 2; x++) {
      if (x === 0 && y === 0) continue;
      const gx = mgx + x, gy = mgy + y;
      g4_pcg2d_into(ix + gx, iy + gy);
      const rx = gx + (pcgScratch[0] >>> 8) * INV_24 - fpx;
      const ry = gy + (pcgScratch[1] >>> 8) * INV_24 - fpy;
      const dfx = rx - mrx, dfy = ry - mry;
      const dl = dfx * dfx + dfy * dfy;
      if (dl > 1e-6) {
        const invL = 1.0 / Math.sqrt(dl);
        const dist = (0.5 * (mrx + rx) * dfx + 0.5 * (mry + ry) * dfy) * invL;
        if (dist < md2) md2 = dist;
      }
    }
  }
  const f1 = Math.sqrt(md);
  const cid = g4_hash2(ix + mgx, iy + mgy);
  return [f1 > 1.0 ? 1.0 : f1, md2 > 0.0 ? md2 : 0.0, cid];
}

function g4_voronoi(p) {
  const flx = Math.floor(p[0]);
  const fly = Math.floor(p[1]);
  const flz = Math.floor(p[2]);
  const ix = flx | 0;
  const iy = fly | 0;
  const iz = flz | 0;
  const fpx = p[0] - flx;
  const fpy = p[1] - fly;
  const fpz = p[2] - flz;
  let md = 8.0;
  for (let z = -1; z <= 1; z++) {
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        g4_pcg3d_into(ix + x, iy + y, iz + z);
        const rx = x + (pcgScratch[0] >>> 8) * INV_24 - fpx;
        const ry = y + (pcgScratch[1] >>> 8) * INV_24 - fpy;
        const rz = z + (pcgScratch[2] >>> 8) * INV_24 - fpz;
        const d = rx * rx + ry * ry + rz * rz;
        if (d < md) md = d;
      }
    }
  }
  const r = Math.sqrt(md);
  return r > 1.0 ? 1.0 : r;
}

function g4_voronoi3_ext(p) {
  const flx = Math.floor(p[0]);
  const fly = Math.floor(p[1]);
  const flz = Math.floor(p[2]);
  const ix = flx | 0;
  const iy = fly | 0;
  const iz = flz | 0;
  const fpx = p[0] - flx;
  const fpy = p[1] - fly;
  const fpz = p[2] - flz;
  let md = 8.0;
  let mrx = 0.0, mry = 0.0, mrz = 0.0;
  let mgx = 0, mgy = 0, mgz = 0;
  for (let z = -1; z <= 1; z++) {
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        g4_pcg3d_into(ix + x, iy + y, iz + z);
        const rx = x + (pcgScratch[0] >>> 8) * INV_24 - fpx;
        const ry = y + (pcgScratch[1] >>> 8) * INV_24 - fpy;
        const rz = z + (pcgScratch[2] >>> 8) * INV_24 - fpz;
        const d = rx * rx + ry * ry + rz * rz;
        if (d < md) {
          md = d;
          mrx = rx; mry = ry; mrz = rz;
          mgx = x; mgy = y; mgz = z;
        }
      }
    }
  }
  let md2 = 8.0;
  for (let z = -1; z <= 1; z++) {
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        if (x === 0 && y === 0 && z === 0) continue;
        const gx = mgx + x, gy = mgy + y, gz = mgz + z;
        g4_pcg3d_into(ix + gx, iy + gy, iz + gz);
        const rx = gx + (pcgScratch[0] >>> 8) * INV_24 - fpx;
        const ry = gy + (pcgScratch[1] >>> 8) * INV_24 - fpy;
        const rz = gz + (pcgScratch[2] >>> 8) * INV_24 - fpz;
        const dfx = rx - mrx, dfy = ry - mry, dfz = rz - mrz;
        const dl = dfx * dfx + dfy * dfy + dfz * dfz;
        if (dl > 1e-6) {
          const invL = 1.0 / Math.sqrt(dl);
          const dist = (0.5 * (mrx + rx) * dfx + 0.5 * (mry + ry) * dfy + 0.5 * (mrz + rz) * dfz) * invL;
          if (dist < md2) md2 = dist;
        }
      }
    }
  }
  const f1 = Math.sqrt(md);
  const cid = g4_hash3(ix + mgx, iy + mgy, iz + mgz);
  return [f1 > 1.0 ? 1.0 : f1, md2 > 0.0 ? md2 : 0.0, cid];
}

function g4_checker(p) {
  const s = (Math.floor(p[0]) + Math.floor(p[1]) + Math.floor(p[2])) * 0.5;
  return (s - Math.floor(s)) * 2.0;
}

// --- SDF Primitives & CSG ---
function g4_sdf_sphere(p, r) {
  return Math.hypot(p[0], p[1], p[2]) - r;
}

function g4_sdf_box(p, b) {
  const qx = Math.abs(p[0]) - b[0];
  const qy = Math.abs(p[1]) - b[1];
  const qz = Math.abs(p[2]) - b[2];
  const mx = qx > 0.0 ? qx : 0.0;
  const my = qy > 0.0 ? qy : 0.0;
  const mz = qz > 0.0 ? qz : 0.0;
  const inside = Math.min(Math.max(qx, Math.max(qy, qz)), 0.0);
  return Math.hypot(mx, my, mz) + inside;
}

function g4_sdf_cylinder(p, r, h) {
  const dx = Math.hypot(p[0], p[2]) - r;
  const dy = Math.abs(p[1]) - h;
  const mx = dx > 0.0 ? dx : 0.0;
  const my = dy > 0.0 ? dy : 0.0;
  return Math.min(Math.max(dx, dy), 0.0) + Math.hypot(mx, my);
}

function g4_sdf_torus(p, t) {
  const qx = Math.hypot(p[0], p[2]) - t[0];
  const qy = p[1];
  return Math.hypot(qx, qy) - t[1];
}

function g4_sdf_capsule(p, a, b, r) {
  const pax = p[0] - a[0], pay = p[1] - a[1], paz = p[2] - a[2];
  const bax = b[0] - a[0], bay = b[1] - a[1], baz = b[2] - a[2];
  const denom = bax * bax + bay * bay + baz * baz;
  let h = (pax * bax + pay * bay + paz * baz) / (denom > 1e-8 ? denom : 1e-8);
  if (h < 0.0) h = 0.0;
  else if (h > 1.0) h = 1.0;
  return Math.hypot(pax - bax * h, pay - bay * h, paz - baz * h) - r;
}

function g4_smooth_union(a, b, k) {
  const kk = k > 1e-6 ? k : 1e-6;
  let h = 0.5 + 0.5 * (b - a) / kk;
  if (h < 0.0) h = 0.0;
  else if (h > 1.0) h = 1.0;
  return b + (a - b) * h - kk * h * (1.0 - h);
}

function g4_smooth_subtract(a, b, k) {
  const kk = k > 1e-6 ? k : 1e-6;
  let h = 0.5 - 0.5 * (a + b) / kk;
  if (h < 0.0) h = 0.0;
  else if (h > 1.0) h = 1.0;
  return a + (-b - a) * h + kk * h * (1.0 - h);
}

function g4_smooth_intersect(a, b, k) {
  const kk = k > 1e-6 ? k : 1e-6;
  let h = 0.5 - 0.5 * (b - a) / kk;
  if (h < 0.0) h = 0.0;
  else if (h > 1.0) h = 1.0;
  return b + (a - b) * h + kk * h * (1.0 - h);
}

function g4_repeat_axis(pv, cv) {
  if (Math.abs(cv) <= 1e-8) return pv;
  const q = pv + cv * 0.5;
  return (q - cv * Math.floor(q / cv)) - cv * 0.5;
}

function g4_repeat(p, c) {
  return [
    g4_repeat_axis(p[0], c[0]),
    g4_repeat_axis(p[1], c[1]),
    g4_repeat_axis(p[2], c[2]),
  ];
}

// --- Scalar & Componentwise Vector Math Helpers ---
function s_mod(x, y) { return x - y * Math.floor(x / y); }
function s_fract(x) { return x - Math.floor(x); }
function s_clamp(x, lo, hi) { return Math.min(Math.max(x, lo), hi); }
function s_sat(x) { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); }
function s_mix(a, b, t) { return a + (b - a) * t; }
function s_step(edge, x) { return x < edge ? 0.0 : 1.0; }
function s_round(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return (f % 2 === 0) ? f : f + 1;
}
function s_pow(x, y) {
  if (y === 0.0) return 1.0;
  if (Math.abs(x) < 1e-12) {
    if (y < 0.0) return 1e30;
    return 0.0;
  }
  if (x < 0.0) {
    const r = s_round(y);
    if (Math.abs(y - r) < 1e-6) {
      const p = Math.pow(-x, r);
      const odd = Math.abs(r - 2.0 * Math.floor(r * 0.5)) > 0.5;
      return odd ? -p : p;
    }
  }
  return Math.pow(x, y);
}
function s_smoothstep(e0, e1, x) {
  const d = e1 - e0;
  if (d === 0.0) return x < e0 ? 0.0 : 1.0;
  let t = (x - e0) / d;
  if (t < 0.0) t = 0.0;
  else if (t > 1.0) t = 1.0;
  return t * t * (3.0 - 2.0 * t);
}

function mapVec1(v, fn) {
  const n = v.length;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = fn(v[i]);
  return out;
}

function mapVec2(a, b, fn) {
  const n = a.length;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = fn(a[i], b[i]);
  return out;
}

function mapVec3(a, b, c, fn) {
  const n = a.length;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = fn(a[i], b[i], c[i]);
  return out;
}

const FIELD_JS_RUNTIME_BASE = {
  // Scalar helpers
  mod: s_mod,
  pow: s_pow,
  fract: s_fract,
  clamp: s_clamp,
  sat: s_sat,
  mix: s_mix,
  step: s_step,
  round: s_round,
  smoothstep: s_smoothstep,

  // Vector splat & swizzle
  splat2: (s) => [s, s],
  splat3: (s) => [s, s, s],
  splat4: (s) => [s, s, s, s],
  swiz2: (v, i0, i1) => [v[i0], v[i1]],
  swiz3: (v, i0, i1, i2) => [v[i0], v[i1], v[i2]],
  swiz4: (v, i0, i1, i2, i3) => [v[i0], v[i1], v[i2], v[i3]],

  // Vector arithmetic & math
  vadd: (a, b) => mapVec2(a, b, (x, y) => x + y),
  vsub: (a, b) => mapVec2(a, b, (x, y) => x - y),
  vmul: (a, b) => mapVec2(a, b, (x, y) => x * y),
  vmuls: (v, s) => mapVec1(v, (x) => x * s),
  vdiv: (a, b) => mapVec2(a, b, (x, y) => x / y),
  vdivs: (v, s) => mapVec1(v, (x) => x / s),
  vneg: (v) => mapVec1(v, (x) => -x),
  vmod: (a, b) => mapVec2(a, b, s_mod),
  vpow: (a, b) => mapVec2(a, b, s_pow),
  vsqrt: (v) => mapVec1(v, Math.sqrt),
  vabs: (v) => mapVec1(v, Math.abs),
  vmin: (a, b) => mapVec2(a, b, Math.min),
  vmax: (a, b) => mapVec2(a, b, Math.max),
  vclamp: (x, lo, hi) => mapVec3(x, lo, hi, s_clamp),
  vsat: (v) => mapVec1(v, s_sat),
  vmix: (a, b, t) => mapVec3(a, b, t, s_mix),
  vmixs: (a, b, t) => mapVec2(a, b, (x, y) => x + (y - x) * t),
  vsmoothstep: (e0, e1, x) => mapVec3(e0, e1, x, s_smoothstep),
  vstep: (e, x) => mapVec2(e, x, s_step),
  vfract: (v) => mapVec1(v, s_fract),
  vfloor: (v) => mapVec1(v, Math.floor),
  vceil: (v) => mapVec1(v, Math.ceil),
  vround: (v) => mapVec1(v, s_round),
  vsign: (v) => mapVec1(v, Math.sign),
  vsin: (v) => mapVec1(v, Math.sin),
  vcos: (v) => mapVec1(v, Math.cos),
  vtan: (v) => mapVec1(v, Math.tan),
  vasin: (v) => mapVec1(v, Math.asin),
  vacos: (v) => mapVec1(v, Math.acos),
  vatan: (v) => mapVec1(v, Math.atan),
  vatan2: (y, x) => mapVec2(y, x, Math.atan2),
  vexp: (v) => mapVec1(v, Math.exp),
  vlog: (v) => mapVec1(v, Math.log),

  // Vector geometry ops
  dot: (a, b) => {
    let s = 0.0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  },
  cross: (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ],
  length: (v) => {
    if (typeof v === 'number') return Math.abs(v);
    if (v.length === 2) return Math.hypot(v[0], v[1]);
    if (v.length === 3) return Math.hypot(v[0], v[1], v[2]);
    return Math.hypot(v[0], v[1], v[2], v[3]);
  },
  distance: (a, b) => {
    if (typeof a === 'number') return Math.abs(a - b);
    if (a.length === 2) return Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (a.length === 3) return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]);
  },
  normalize: (v) => {
    const n = v.length;
    let sum = 0.0;
    for (let i = 0; i < n; i++) sum += v[i] * v[i];
    const len = Math.sqrt(sum);
    if (len <= 1e-8) return new Array(n).fill(0.0);
    const inv = 1.0 / len;
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = v[i] * inv;
    return out;
  },
  reflect: (inc, norm) => {
    const n = inc.length;
    let d = 0.0;
    for (let i = 0; i < n; i++) d += norm[i] * inc[i];
    const k = 2.0 * d;
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = inc[i] - k * norm[i];
    return out;
  },

  // Derivative footprint helper for CPU fwidth/dpdx/dpdy evaluation
  derivFootprint: (w, fp) => {
    if (fp == null) return w === 1 ? 0 : new Array(w).fill(0);
    if (w === 1) return typeof fp === 'number' ? fp : (fp[0] ?? 0);
    if (typeof fp === 'number') return new Array(w).fill(fp);
    const out = new Array(w);
    for (let i = 0; i < w; i++) out[i] = fp[i] ?? fp[0] ?? 0;
    return out;
  },

  // Procedural & SDF
  hash33: g4_hash33,
  hash3: g4_hash3,
  hash22: g4_hash22,
  hash2: g4_hash2,
  noise2d: g4_noise2d,
  noise3d: g4_noise3d,
  fbm: g4_fbm,
  fbm2d: g4_fbm2d,
  ridged: g4_ridged,
  ridged2d: g4_ridged2d,
  voronoi: g4_voronoi,
  voronoi2d: g4_voronoi2d,
  voronoi3Ext: g4_voronoi3_ext,
  voronoi2Ext: g4_voronoi2_ext,
  checker: g4_checker,
  sdfSphere: g4_sdf_sphere,
  sdfBox: g4_sdf_box,
  sdfCylinder: g4_sdf_cylinder,
  sdfTorus: g4_sdf_torus,
  sdfCapsule: g4_sdf_capsule,
  smoothUnion: g4_smooth_union,
  smoothSubtract: g4_smooth_subtract,
  smoothIntersect: g4_smooth_intersect,
  repeat: g4_repeat,
  normDpVec,
  maxComp: maxCompCpu,
  applyLostBumpRoughness: applyLostBumpRoughnessCpu,
  evalNodeFwCpu,
  evalNodeLvCpu,
};

export const FIELD_JS_RUNTIME = /* @__PURE__ */ Object.freeze({
  ...FIELD_JS_RUNTIME_BASE,
  .../* @__PURE__ */ makeBlCpuRuntime(FIELD_JS_RUNTIME_BASE),
});

const SWIZ_IDX = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };

function jsNum(n) {
  if (!Number.isFinite(n)) return '0';
  if (Object.is(n, -0)) return '0';
  return String(n);
}

const BUILTIN_INPUT_KEYS = /* @__PURE__ */ (() => new Set([...Object.keys(INPUT_TYPES), 'position', 'uniforms']))();

function emitJsNode(node, ref, mode) {
  const a = node.args.map(ref);
  const isScalar = node.type === 'f32' || node.type === 'bool';
  const w = TYPE_WIDTH[node.type];

  switch (node.op) {
    case 'const':
      if (node.type === 'bool') return node.value ? 'true' : 'false';
      if (node.type === 'f32') return jsNum(node.value);
      return `[${node.value.map(jsNum).join(', ')}]`;
    case 'input':
      if (mode === 'xyz' && node.value === 'pos') return '_pos';
      if (mode === 'xyz' && node.value === 'time') return '_time';
      return `_${node.value}`;
    case 'uniform': {
      const k = JSON.stringify(node.value.name);
      const def = JSON.stringify(node.value.defaultValue);
      if (BUILTIN_INPUT_KEYS.has(node.value.name)) {
        return `(_um && _um[${k}] !== undefined ? _um[${k}] : ${def})`;
      }
      return `(_um && _um[${k}] !== undefined ? _um[${k}] : (_u && _u[${k}] !== undefined ? _u[${k}] : ${def}))`;
    }
    case 'construct': {
      const parts = node.args.map((arg, i) => {
        if (arg.type === 'f32') return a[i];
        return `...(${a[i]})`;
      });
      return `[${parts.join(', ')}]`;
    }
    case 'splat':
      return `rt.splat${w}(${a[0]})`;
    case 'swizzle': {
      const idxs = Array.from(node.value).map((ch) => SWIZ_IDX[ch]);
      if (idxs.length === 1) return `(${a[0]})[${idxs[0]}]`;
      return `rt.swiz${idxs.length}(${a[0]}, ${idxs.join(', ')})`;
    }
    case 'add': return isScalar ? `(${a[0]} + ${a[1]})` : `rt.vadd(${a[0]}, ${a[1]})`;
    case 'sub': return isScalar ? `(${a[0]} - ${a[1]})` : `rt.vsub(${a[0]}, ${a[1]})`;
    case 'mul': {
      if (isScalar) return `(${a[0]} * ${a[1]})`;
      if (node.args[0].type === 'f32') return `rt.vmuls(${a[1]}, ${a[0]})`;
      if (node.args[1].type === 'f32') return `rt.vmuls(${a[0]}, ${a[1]})`;
      return `rt.vmul(${a[0]}, ${a[1]})`;
    }
    case 'div': {
      if (isScalar) return `(${a[0]} / ${a[1]})`;
      if (node.args[1].type === 'f32') return `rt.vdivs(${a[0]}, ${a[1]})`;
      return `rt.vdiv(${a[0]}, ${a[1]})`;
    }
    case 'neg': return isScalar ? `(-(${a[0]}))` : `rt.vneg(${a[0]})`;
    case 'mod': return isScalar ? `rt.mod(${a[0]}, ${a[1]})` : `rt.vmod(${a[0]}, ${a[1]})`;
    case 'pow': return isScalar ? `rt.pow(${a[0]}, ${a[1]})` : `rt.vpow(${a[0]}, ${a[1]})`;
    case 'sqrt': return isScalar ? `Math.sqrt(${a[0]})` : `rt.vsqrt(${a[0]})`;
    case 'abs': return isScalar ? `Math.abs(${a[0]})` : `rt.vabs(${a[0]})`;
    case 'min': return isScalar ? `Math.min(${a[0]}, ${a[1]})` : `rt.vmin(${a[0]}, ${a[1]})`;
    case 'max': return isScalar ? `Math.max(${a[0]}, ${a[1]})` : `rt.vmax(${a[0]}, ${a[1]})`;
    case 'clamp': return isScalar ? `rt.clamp(${a[0]}, ${a[1]}, ${a[2]})` : `rt.vclamp(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'saturate': return isScalar ? `rt.sat(${a[0]})` : `rt.vsat(${a[0]})`;
    case 'mix': {
      if (isScalar) return `rt.mix(${a[0]}, ${a[1]}, ${a[2]})`;
      if (node.args[2].type === 'f32') return `rt.vmixs(${a[0]}, ${a[1]}, ${a[2]})`;
      return `rt.vmix(${a[0]}, ${a[1]}, ${a[2]})`;
    }
    case 'smoothstep': return isScalar ? `rt.smoothstep(${a[0]}, ${a[1]}, ${a[2]})` : `rt.vsmoothstep(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'step': return isScalar ? `rt.step(${a[0]}, ${a[1]})` : `rt.vstep(${a[0]}, ${a[1]})`;
    case 'fract': return isScalar ? `rt.fract(${a[0]})` : `rt.vfract(${a[0]})`;
    case 'floor': return isScalar ? `Math.floor(${a[0]})` : `rt.vfloor(${a[0]})`;
    case 'ceil': return isScalar ? `Math.ceil(${a[0]})` : `rt.vceil(${a[0]})`;
    case 'round': return isScalar ? `rt.round(${a[0]})` : `rt.vround(${a[0]})`;
    case 'sign': return isScalar ? `Math.sign(${a[0]})` : `rt.vsign(${a[0]})`;
    case 'sin': return isScalar ? `Math.sin(${a[0]})` : `rt.vsin(${a[0]})`;
    case 'cos': return isScalar ? `Math.cos(${a[0]})` : `rt.vcos(${a[0]})`;
    case 'tan': return isScalar ? `Math.tan(${a[0]})` : `rt.vtan(${a[0]})`;
    case 'asin': return isScalar ? `Math.asin(${a[0]})` : `rt.vasin(${a[0]})`;
    case 'acos': return isScalar ? `Math.acos(${a[0]})` : `rt.vacos(${a[0]})`;
    case 'atan': return isScalar ? `Math.atan(${a[0]})` : `rt.vatan(${a[0]})`;
    case 'atan2': return isScalar ? `Math.atan2(${a[0]}, ${a[1]})` : `rt.vatan2(${a[0]}, ${a[1]})`;
    case 'exp': return isScalar ? `Math.exp(${a[0]})` : `rt.vexp(${a[0]})`;
    case 'log': return isScalar ? `Math.log(${a[0]})` : `rt.vlog(${a[0]})`;
    case 'fwidth':
    case 'dpdx':
    case 'dpdy':
      return mode === 'xyz'
        ? (isScalar ? '0' : `[${new Array(w).fill('0').join(', ')}]`)
        : `rt.derivFootprint(${w}, c.derivativeFootprint)`;
    case 'dot': return `rt.dot(${a[0]}, ${a[1]})`;
    case 'cross': return `rt.cross(${a[0]}, ${a[1]})`;
    case 'normalize': return `rt.normalize(${a[0]})`;
    case 'length': return `rt.length(${a[0]})`;
    case 'distance': return `rt.distance(${a[0]}, ${a[1]})`;
    case 'reflect': return `rt.reflect(${a[0]}, ${a[1]})`;
    case 'lt': return `(${a[0]} < ${a[1]})`;
    case 'le': return `(${a[0]} <= ${a[1]})`;
    case 'gt': return `(${a[0]} > ${a[1]})`;
    case 'ge': return `(${a[0]} >= ${a[1]})`;
    case 'eq': return `(${a[0]} === ${a[1]})`;
    case 'ne': return `(${a[0]} !== ${a[1]})`;
    case 'select': {
      const condExpr = node.args[0].type === 'bool' ? a[0] : `(${a[0]} > 0.0)`;
      return `((${condExpr}) ? (${a[1]}) : (${a[2]}))`;
    }
    case 'noise2D': return `rt.noise2d(${a[0]})`;
    case 'noise3D': return `rt.noise3d(${a[0]})`;
    case 'fbm': return `rt.fbm(${a[0]}, ${node.value.octaves}, ${jsNum(node.value.lacunarity)}, ${jsNum(node.value.gain)})`;
    case 'fbm2D': return `rt.fbm2d(${a[0]}, ${node.value.octaves}, ${jsNum(node.value.lacunarity)}, ${jsNum(node.value.gain)})`;
    case 'ridged': return `rt.ridged(${a[0]}, ${node.value.octaves}, ${jsNum(node.value.lacunarity)}, ${jsNum(node.value.gain)})`;
    case 'ridged2D': return `rt.ridged2d(${a[0]}, ${node.value.octaves}, ${jsNum(node.value.lacunarity)}, ${jsNum(node.value.gain)})`;
    case 'voronoi': return `rt.voronoi(${a[0]})`;
    case 'voronoi2D': return `rt.voronoi2d(${a[0]})`;
    case 'voronoi3Ext': return `rt.voronoi3Ext(${a[0]})`;
    case 'voronoi2Ext': return `rt.voronoi2Ext(${a[0]})`;
    case 'checker': return `rt.checker(${a[0]})`;
    case 'sdfSphere': return `rt.sdfSphere(${a[0]}, ${a[1]})`;
    case 'sdfBox': return `rt.sdfBox(${a[0]}, ${a[1]})`;
    case 'sdfCylinder': return `rt.sdfCylinder(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'sdfTorus': return `rt.sdfTorus(${a[0]}, ${a[1]})`;
    case 'sdfCapsule': return `rt.sdfCapsule(${a[0]}, ${a[1]}, ${a[2]}, ${a[3]})`;
    case 'smoothUnion': return `rt.smoothUnion(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'smoothSubtract': return `rt.smoothSubtract(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'smoothIntersect': return `rt.smoothIntersect(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'repeat': return `rt.repeat(${a[0]}, ${a[1]})`;
    default:
      throw new Error(`Unsupported JS AST op: '${node.op}'`);
  }
}

function emitJsBlCall(node, a0, fwVecExpr, fwScalarExpr) {
  switch (node.op) {
    case 'checker': return `rt.checkerBl(${a0}, ${fwVecExpr})`;
    case 'noise2D': return `rt.noise2dBl(${a0}, ${fwScalarExpr})`;
    case 'noise3D': return `rt.noise3dBl(${a0}, ${fwScalarExpr})`;
    case 'fbm': return `rt.fbmBl(${a0}, ${node.value.octaves}, ${jsNum(node.value.lacunarity)}, ${jsNum(node.value.gain)}, ${fwScalarExpr})`;
    case 'fbm2D': return `rt.fbm2dBl(${a0}, ${node.value.octaves}, ${jsNum(node.value.lacunarity)}, ${jsNum(node.value.gain)}, ${fwScalarExpr})`;
    case 'ridged': return `rt.ridgedBl(${a0}, ${node.value.octaves}, ${jsNum(node.value.lacunarity)}, ${jsNum(node.value.gain)}, ${fwScalarExpr})`;
    case 'ridged2D': return `rt.ridged2dBl(${a0}, ${node.value.octaves}, ${jsNum(node.value.lacunarity)}, ${jsNum(node.value.gain)}, ${fwScalarExpr})`;
    case 'voronoi': return `rt.voronoiBl(${a0}, ${fwScalarExpr})`;
    case 'voronoi2D': return `rt.voronoi2dBl(${a0}, ${fwScalarExpr})`;
    case 'voronoi3Ext': return `rt.voronoi3ExtBl(${a0}, ${fwScalarExpr})`;
    case 'voronoi2Ext': return `rt.voronoi2ExtBl(${a0}, ${fwScalarExpr})`;
    default: return null;
  }
}

function jsZeroFw(type) {
  const w = TYPE_WIDTH[type] ?? 1;
  return w === 1 ? '0' : `[${new Array(w).fill('0').join(', ')}]`;
}

function emitJsFwExpr(node, fwRef, valRef, hasFw, nodeIdx) {
  const isS = node.type === 'f32';
  const a = node.args;
  switch (node.op) {
    case 'input':
      if (node.value === 'pos') return '_dpPos';
      if (node.value === 'uv') return '_dpUv';
      if (node.value === 'localPos') return '_dpLocalPos';
      return jsZeroFw(node.type);
    case 'swizzle': {
      const m = node.value, src = fwRef(a[0]);
      if (m.length === 1) return `${src}[${SWIZ_IDX[m[0]]}]`;
      return `[${Array.from(m, (ch) => `${src}[${SWIZ_IDX[ch]}]`).join(', ')}]`;
    }
    case 'splat': {
      const w = TYPE_WIDTH[node.type];
      return `rt.splat${w}(${fwRef(a[0])})`;
    }
    case 'construct': {
      const parts = a.map((c) => {
        const fc = hasFw(c) ? fwRef(c) : jsZeroFw(c.type);
        return c.type === 'f32' ? fc : `...${fc}`;
      });
      return `[${parts.join(', ')}]`;
    }
    case 'neg': case 'abs': case 'sin': case 'cos':
    case 'repeat': case 'mod': case 'fract': case 'clamp': case 'saturate':
      return fwRef(a[0]);
    case 'add': case 'sub': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      if (h0 && h1) return isS ? `(${fwRef(a[0])} + ${fwRef(a[1])})` : `rt.vadd(${fwRef(a[0])}, ${fwRef(a[1])})`;
      return h0 ? fwRef(a[0]) : fwRef(a[1]);
    }
    case 'mul': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      const mTerm = (fExpr, fType, vExpr, vType) => {
        if (isS) return `(${fExpr} * Math.abs(${vExpr}))`;
        if (fType === 'f32') return `rt.vmuls(rt.vabs(${vExpr}), ${fExpr})`;
        if (vType === 'f32') return `rt.vmuls(${fExpr}, Math.abs(${vExpr}))`;
        return `rt.vmul(${fExpr}, rt.vabs(${vExpr}))`;
      };
      const t0 = h0 ? mTerm(fwRef(a[0]), a[0].type, valRef(a[1]), a[1].type) : '';
      const t1 = h1 ? mTerm(fwRef(a[1]), a[1].type, valRef(a[0]), a[0].type) : '';
      if (h0 && h1) return isS ? `(${t0} + ${t1})` : `rt.vadd(${t0}, ${t1})`;
      return t0 || t1;
    }
    default: {
      const fArgs = `[${a.map((c) => (hasFw(c) ? fwRef(c) : jsZeroFw(c.type))).join(', ')}]`;
      const vArgs = `[${a.map((c) => valRef(c)).join(', ')}]`;
      return `rt.evalNodeFwCpu(_blNodes[${nodeIdx}], ${fArgs}, ${vArgs}, ${valRef(node)})`;
    }
  }
}

export function emitJS(exprOrMaterial, opts = {}) {
  const graph = opts._graph ?? analyzeFieldGraph(exprOrMaterial, opts);
  const mode = opts.mode ?? 'ctx'; // 'ctx' | 'xyz'
  const bandLimit = Boolean(opts.bandLimit);
  const bumpScale = opts.bumpScale !== undefined ? Math.max(0, Number(opts.bumpScale) || 0) : 0.35;
  const blPlan = bandLimit && mode === 'ctx' ? planBandLimit(graph, { bumpScale }) : null;
  const useBl = Boolean(blPlan?.hasAny);

  const lines = [];
  if (mode === 'xyz') {
    lines.push('const _pos = [x, y, z];');
    if (graph.usedInputs.has('time')) lines.push('const _time = t || 0;');
    if (graph.usedInputs.has('normal')) lines.push('const _normal = [0, 1, 0];');
    if (graph.usedInputs.has('uv')) lines.push('const _uv = [0, 0];');
    if (graph.usedInputs.has('curvature')) lines.push('const _curvature = 0;');
    if (graph.usedInputs.has('cavity')) lines.push('const _cavity = 1;');
    if (graph.usedInputs.has('thickness')) lines.push('const _thickness = 1;');
    if (graph.usedInputs.has('viewDir')) lines.push('const _viewDir = [0, 0, 1];');
    if (graph.usedInputs.has('cameraPos')) lines.push('const _cameraPos = [0, 0, 0];');
    if (graph.usedInputs.has('tangent')) lines.push('const _tangent = [1, 0, 0, 1];');
    if (graph.usedInputs.has('uv1')) lines.push('const _uv1 = [0, 0];');
    if (graph.usedInputs.has('localPos')) lines.push('const _localPos = [x, y, z];');
    if (graph.usedInputs.has('vertexScalar')) lines.push('const _vertexScalar = 0;');
    if (graph.usedInputs.has('sceneAO')) lines.push('const _sceneAO = 1;');
    if (graph.usedInputs.has('contactProximity')) lines.push('const _contactProximity = 1;');
    if (graph.usedInputs.has('rainShelter')) lines.push('const _rainShelter = 0;');
    if (graph.usedUniforms.size > 0) {
      lines.push('const _um = null;');
      lines.push('const _u = null;');
    }
  } else {
    lines.push('const c = ctx || {};');
    if (graph.usedInputs.has('pos')) lines.push('const _pos = c.pos || c.position || [0, 0, 0];');
    if (graph.usedInputs.has('normal')) lines.push('const _normal = c.normal || [0, 1, 0];');
    if (graph.usedInputs.has('uv')) lines.push('const _uv = c.uv || [0, 0];');
    if (graph.usedInputs.has('time')) lines.push('const _time = c.time !== undefined ? c.time : 0;');
    if (graph.usedInputs.has('curvature')) lines.push('const _curvature = c.curvature !== undefined ? c.curvature : 0;');
    if (graph.usedInputs.has('cavity')) lines.push('const _cavity = c.cavity !== undefined ? c.cavity : 1;');
    if (graph.usedInputs.has('thickness')) lines.push('const _thickness = c.thickness !== undefined ? c.thickness : 1;');
    if (graph.usedInputs.has('viewDir')) lines.push('const _viewDir = c.viewDir || [0, 0, 1];');
    if (graph.usedInputs.has('cameraPos')) lines.push('const _cameraPos = c.cameraPos || [0, 0, 0];');
    if (graph.usedInputs.has('tangent')) lines.push('const _tangent = c.tangent || c.worldTan || [1, 0, 0, 1];');
    if (graph.usedInputs.has('uv1')) lines.push('const _uv1 = c.uv1 || c.uv || [0, 0];');
    if (graph.usedInputs.has('localPos')) lines.push('const _localPos = c.localPos || c.pos || c.position || [0, 0, 0];');
    if (graph.usedInputs.has('vertexScalar')) lines.push('const _vertexScalar = c.vertexScalar !== undefined ? c.vertexScalar : 0;');
    if (graph.usedInputs.has('sceneAO')) lines.push('const _sceneAO = c.sceneAO !== undefined ? c.sceneAO : 1;');
    if (graph.usedInputs.has('contactProximity')) lines.push('const _contactProximity = c.contactProximity !== undefined ? c.contactProximity : 1;');
    if (graph.usedInputs.has('rainShelter')) lines.push('const _rainShelter = c.rainShelter !== undefined ? c.rainShelter : 0;');
    if (graph.usedUniforms.size > 0) {
      lines.push('const _um = c.uniforms || null;');
      lines.push('const _u = c;');
    }
    if (useBl) {
      if (blPlan.needDpPos) lines.push('const _dpPos = rt.normDpVec(c.dpPos, 3);');
      if (blPlan.needDpUv) lines.push('const _dpUv = rt.normDpVec(c.dpUv, 2);');
      if (blPlan.needDpLocalPos) lines.push('const _dpLocalPos = rt.normDpVec(c.dpLocalPos, 3);');
      if (blPlan.hasLostBump) {
        const dpP = blPlan.needDpPos ? 'rt.maxComp(_dpPos)' : '0';
        const dpU = blPlan.needDpUv ? 'rt.maxComp(_dpUv)' : '0';
        const dpL = blPlan.needDpLocalPos ? 'rt.maxComp(_dpLocalPos)' : '0';
        lines.push(`const _bl_dpP = ${dpP}; const _bl_dpU = ${dpU}; const _bl_dpL = ${dpL};`);
        lines.push('const _bl_dpRef = _bl_dpP > 1e-6 ? _bl_dpP : (_bl_dpU > 1e-6 ? _bl_dpU : _bl_dpL);');
      }
    }
  }

  const exprCache = new Map();
  const fwCache = new Map();
  const lvCache = new Map();
  const blNodes = [];
  let fwIdx = 0;
  let lvIdx = 0;
  const ref = (child) => {
    const bound = graph.boundVars.get(child.key);
    if (bound) return bound;
    return exprCache.get(child.key);
  };
  const hasFw = (c) => Boolean(useBl && blPlan.hasFwKeys.has(c.key) && fwCache.has(c.key));
  const fwRef = (c) => fwCache.get(c.key);
  const hasLv = (c) => Boolean(useBl && blPlan.heightVarKeys.has(c.key) && lvCache.has(c.key));
  const lvRef = (c) => lvCache.get(c.key);

  for (const node of graph.topoNodes) {
    let code;
    if (useBl && blPlan.blNodeKeys.has(node.key)) {
      const a0 = node.args[0];
      const fwArg0 = fwRef(a0);
      code = emitJsBlCall(node, ref(a0), fwArg0, `rt.maxComp(${fwArg0})`);
    } else {
      code = emitJsNode(node, ref, mode);
    }
    const varName = graph.boundVars.get(node.key);
    if (varName) {
      lines.push(`const ${varName} = ${code};`);
      exprCache.set(node.key, varName);
    } else {
      exprCache.set(node.key, code);
    }
    if (useBl && blPlan.hasFwKeys.has(node.key)) {
      const ni = blNodes.length;
      blNodes.push(node);
      const fwCode = emitJsFwExpr(node, fwRef, ref, hasFw, ni);
      if (node.op === 'input') {
        fwCache.set(node.key, fwCode);
      } else {
        const fn = `_fw${fwIdx++}`;
        lines.push(`const ${fn} = ${fwCode};`);
        fwCache.set(node.key, fn);
      }
    }
    if (useBl && blPlan.heightVarKeys.has(node.key)) {
      const ni = blNodes.length;
      blNodes.push(node);
      const lArgs = `[${node.args.map((c) => (hasLv(c) ? lvRef(c) : '0')).join(', ')}]`;
      const vArgs = `[${node.args.map((c) => ref(c)).join(', ')}]`;
      const fwS0 = node.args[0] && hasFw(node.args[0]) ? `rt.maxComp(${fwRef(node.args[0])})` : '0';
      const ln = `_lv${lvIdx++}`;
      lines.push(`const ${ln} = rt.evalNodeLvCpu(_blNodes[${ni}], ${lArgs}, ${vArgs}, ${fwS0}, _bl_dpRef);`);
      lvCache.set(node.key, ln);
    }
  }

  if (graph.isMaterial) {
    const fields = graph.rootEntries.map((r) => {
      if (r.name === 'roughness' && useBl && blPlan.hasLostBump) {
        return `  roughness: rt.applyLostBumpRoughness(${ref(r.expr)}, ${lvRef(graph.channels.height)}, ${jsNum(bumpScale)}),`;
      }
      return `  ${r.name}: ${ref(r.expr)},`;
    }).join('\n');
    lines.push(`return {\n${fields}\n};`);
  } else {
    lines.push(`return ${ref(graph.rootEntries[0].expr)};`);
  }

  const body = lines.join('\n');

  // Lazy JIT compilation (safe under a strict content security policy): defers `new Function()` until first CPU eval
  // and transparently falls back to the CSP-safe AST interpreter if `unsafe-eval` is disallowed.
  let compiledFn = null;
  let useInterpreter = false;
  const evalOpts = useBl ? { bandLimit: true, bumpScale, _blPlan: blPlan } : null;
  const fn = mode === 'xyz'
    ? function g4_eval_xyz_lazy(x, y, z, t) {
        if (!compiledFn && !useInterpreter) {
          try {
            compiledFn = new Function('rt', '_blNodes', `return function g4_eval_xyz(x, y, z, t) {\n${body}\n};`)(FIELD_JS_RUNTIME, blNodes);
          } catch {
            useInterpreter = true;
          }
        }
        if (useInterpreter) return evalGraphCpu(graph, { pos: [x, y, z], time: t || 0 }, evalOpts);
        return compiledFn(x, y, z, t);
      }
    : function g4_eval_field_lazy(ctx) {
        if (!compiledFn && !useInterpreter) {
          try {
            compiledFn = new Function('rt', '_blNodes', `return function g4_eval_field(ctx) {\n${body}\n};`)(FIELD_JS_RUNTIME, blNodes);
          } catch {
            useInterpreter = true;
          }
        }
        if (useInterpreter) return evalGraphCpu(graph, ctx, evalOpts);
        return compiledFn(ctx);
      };

  return {
    fn,
    code: body,
    usedInputs: Array.from(graph.usedInputs),
    usedHelpers: Array.from(graph.usedHelpers),
    isDynamic: graph.isDynamic,
    estimatedCost: graph.totalEstimatedCost,
  };
}

// --- CSP-safe direct AST interpreter (zero `new Function` / `eval`) ---
export function evalGraphCpu(graph, ctx, opts = null) {
  const c = ctx || {};
  const rt = FIELD_JS_RUNTIME;
  const um = c.uniforms || null;
  const bandLimit = Boolean(opts?.bandLimit);
  const bumpScale = opts?.bumpScale !== undefined ? Math.max(0, Number(opts.bumpScale) || 0) : 0.35;
  const blPlan = bandLimit ? (opts?._blPlan ?? planBandLimit(graph, { bumpScale })) : null;
  const useBl = Boolean(blPlan?.hasAny);
  const dpPos = useBl ? normDpVec(c.dpPos, 3) : null;
  const dpUv = useBl ? normDpVec(c.dpUv, 2) : null;
  const dpLocalPos = useBl ? normDpVec(c.dpLocalPos, 3) : null;
  const dpRef = useBl && blPlan.hasLostBump
    ? (maxCompCpu(dpPos) > 1e-6 ? maxCompCpu(dpPos) : (maxCompCpu(dpUv) > 1e-6 ? maxCompCpu(dpUv) : maxCompCpu(dpLocalPos)))
    : 0;
  const inputs = {
    pos: c.pos || c.position || [0, 0, 0],
    normal: c.normal || [0, 1, 0],
    uv: c.uv || [0, 0],
    time: c.time !== undefined ? c.time : 0,
    curvature: c.curvature !== undefined ? c.curvature : 0,
    cavity: c.cavity !== undefined ? c.cavity : 1,
    thickness: c.thickness !== undefined ? c.thickness : 1,
    viewDir: c.viewDir || [0, 0, 1],
    cameraPos: c.cameraPos || [0, 0, 0],
    tangent: c.tangent || c.worldTan || [1, 0, 0, 1],
    uv1: c.uv1 || c.uv || [0, 0],
    localPos: c.localPos || c.pos || c.position || [0, 0, 0],
    vertexScalar: c.vertexScalar !== undefined ? c.vertexScalar : 0,
    sceneAO: c.sceneAO !== undefined ? c.sceneAO : 1,
    contactProximity: c.contactProximity !== undefined ? c.contactProximity : 1,
    rainShelter: c.rainShelter !== undefined ? c.rainShelter : 0,
  };

  const vals = new Map();
  const fws = useBl ? new Map() : null;
  const lvs = useBl && blPlan.hasLostBump ? new Map() : null;
  for (const node of graph.topoNodes) {
    const isScalar = node.type === 'f32' || node.type === 'bool';
    const w = TYPE_WIDTH[node.type];
    const args = node.args;
    const isBl = useBl && blPlan.blNodeKeys.has(node.key);
    let v;
    if (isBl) {
      const a0 = vals.get(args[0].key);
      const fw0 = fws.get(args[0].key);
      const fwS = maxCompCpu(fw0);
      switch (node.op) {
        case 'noise2D': v = rt.noise2dBl(a0, fwS); break;
        case 'noise3D': v = rt.noise3dBl(a0, fwS); break;
        case 'fbm': v = rt.fbmBl(a0, node.value.octaves, node.value.lacunarity, node.value.gain, fwS); break;
        case 'fbm2D': v = rt.fbm2dBl(a0, node.value.octaves, node.value.lacunarity, node.value.gain, fwS); break;
        case 'ridged': v = rt.ridgedBl(a0, node.value.octaves, node.value.lacunarity, node.value.gain, fwS); break;
        case 'ridged2D': v = rt.ridged2dBl(a0, node.value.octaves, node.value.lacunarity, node.value.gain, fwS); break;
        case 'voronoi': v = rt.voronoiBl(a0, fwS); break;
        case 'voronoi2D': v = rt.voronoi2dBl(a0, fwS); break;
        case 'voronoi3Ext': v = rt.voronoi3ExtBl(a0, fwS); break;
        case 'voronoi2Ext': v = rt.voronoi2ExtBl(a0, fwS); break;
        case 'checker': v = rt.checkerBl(a0, fw0); break;
        default: throw new Error(`Unsupported band-limited CPU AST op: '${node.op}'`);
      }
    } else switch (node.op) {
      case 'const':
        v = Array.isArray(node.value) ? [...node.value] : node.value;
        break;
      case 'input':
        v = inputs[node.value];
        break;
      case 'uniform': {
        const name = node.value.name;
        if (um && um[name] !== undefined) v = um[name];
        else if (!BUILTIN_INPUT_KEYS.has(name) && c[name] !== undefined) v = c[name];
        else v = Array.isArray(node.value.defaultValue) ? [...node.value.defaultValue] : node.value.defaultValue;
        break;
      }
      case 'construct': {
        v = [];
        for (let i = 0; i < args.length; i++) {
          const av = vals.get(args[i].key);
          if (args[i].type === 'f32') v.push(av);
          else v.push(...av);
        }
        break;
      }
      case 'splat': {
        const s = vals.get(args[0].key);
        v = w === 2 ? [s, s] : (w === 3 ? [s, s, s] : [s, s, s, s]);
        break;
      }
      case 'swizzle': {
        const src = vals.get(args[0].key);
        const mask = node.value;
        if (mask.length === 1) v = src[SWIZ_IDX[mask[0]]];
        else {
          v = new Array(mask.length);
          for (let i = 0; i < mask.length; i++) v[i] = src[SWIZ_IDX[mask[i]]];
        }
        break;
      }
      case 'add': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key); v = isScalar ? a0 + a1 : rt.vadd(a0, a1); break; }
      case 'sub': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key); v = isScalar ? a0 - a1 : rt.vsub(a0, a1); break; }
      case 'mul': {
        const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key);
        if (isScalar) v = a0 * a1;
        else if (args[0].type === 'f32') v = rt.vmuls(a1, a0);
        else if (args[1].type === 'f32') v = rt.vmuls(a0, a1);
        else v = rt.vmul(a0, a1);
        break;
      }
      case 'div': {
        const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key);
        if (isScalar) v = a0 / a1;
        else if (args[1].type === 'f32') v = rt.vdivs(a0, a1);
        else v = rt.vdiv(a0, a1);
        break;
      }
      case 'neg': { const a0 = vals.get(args[0].key); v = isScalar ? -a0 : rt.vneg(a0); break; }
      case 'mod': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key); v = isScalar ? rt.mod(a0, a1) : rt.vmod(a0, a1); break; }
      case 'pow': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key); v = isScalar ? rt.pow(a0, a1) : rt.vpow(a0, a1); break; }
      case 'sqrt': { const a0 = vals.get(args[0].key); v = isScalar ? Math.sqrt(a0) : rt.vsqrt(a0); break; }
      case 'abs': { const a0 = vals.get(args[0].key); v = isScalar ? Math.abs(a0) : rt.vabs(a0); break; }
      case 'min': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key); v = isScalar ? Math.min(a0, a1) : rt.vmin(a0, a1); break; }
      case 'max': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key); v = isScalar ? Math.max(a0, a1) : rt.vmax(a0, a1); break; }
      case 'clamp': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key), a2 = vals.get(args[2].key); v = isScalar ? rt.clamp(a0, a1, a2) : rt.vclamp(a0, a1, a2); break; }
      case 'saturate': { const a0 = vals.get(args[0].key); v = isScalar ? rt.sat(a0) : rt.vsat(a0); break; }
      case 'mix': {
        const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key), a2 = vals.get(args[2].key);
        if (isScalar) v = rt.mix(a0, a1, a2);
        else if (args[2].type === 'f32') v = rt.vmixs(a0, a1, a2);
        else v = rt.vmix(a0, a1, a2);
        break;
      }
      case 'smoothstep': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key), a2 = vals.get(args[2].key); v = isScalar ? rt.smoothstep(a0, a1, a2) : rt.vsmoothstep(a0, a1, a2); break; }
      case 'step': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key); v = isScalar ? rt.step(a0, a1) : rt.vstep(a0, a1); break; }
      case 'fract': { const a0 = vals.get(args[0].key); v = isScalar ? rt.fract(a0) : rt.vfract(a0); break; }
      case 'floor': { const a0 = vals.get(args[0].key); v = isScalar ? Math.floor(a0) : rt.vfloor(a0); break; }
      case 'ceil': { const a0 = vals.get(args[0].key); v = isScalar ? Math.ceil(a0) : rt.vceil(a0); break; }
      case 'round': { const a0 = vals.get(args[0].key); v = isScalar ? rt.round(a0) : rt.vround(a0); break; }
      case 'sign': { const a0 = vals.get(args[0].key); v = isScalar ? Math.sign(a0) : rt.vsign(a0); break; }
      case 'sin': { const a0 = vals.get(args[0].key); v = isScalar ? Math.sin(a0) : rt.vsin(a0); break; }
      case 'cos': { const a0 = vals.get(args[0].key); v = isScalar ? Math.cos(a0) : rt.vcos(a0); break; }
      case 'tan': { const a0 = vals.get(args[0].key); v = isScalar ? Math.tan(a0) : rt.vtan(a0); break; }
      case 'asin': { const a0 = vals.get(args[0].key); v = isScalar ? Math.asin(a0) : rt.vasin(a0); break; }
      case 'acos': { const a0 = vals.get(args[0].key); v = isScalar ? Math.acos(a0) : rt.vacos(a0); break; }
      case 'atan': { const a0 = vals.get(args[0].key); v = isScalar ? Math.atan(a0) : rt.vatan(a0); break; }
      case 'atan2': { const a0 = vals.get(args[0].key), a1 = vals.get(args[1].key); v = isScalar ? Math.atan2(a0, a1) : rt.vatan2(a0, a1); break; }
      case 'exp': { const a0 = vals.get(args[0].key); v = isScalar ? Math.exp(a0) : rt.vexp(a0); break; }
      case 'log': { const a0 = vals.get(args[0].key); v = isScalar ? Math.log(a0) : rt.vlog(a0); break; }
      case 'fwidth':
      case 'dpdx':
      case 'dpdy':
        v = rt.derivFootprint(w, c.derivativeFootprint);
        break;
      case 'dot': v = rt.dot(vals.get(args[0].key), vals.get(args[1].key)); break;
      case 'cross': v = rt.cross(vals.get(args[0].key), vals.get(args[1].key)); break;
      case 'normalize': v = rt.normalize(vals.get(args[0].key)); break;
      case 'length': v = rt.length(vals.get(args[0].key)); break;
      case 'distance': v = rt.distance(vals.get(args[0].key), vals.get(args[1].key)); break;
      case 'reflect': v = rt.reflect(vals.get(args[0].key), vals.get(args[1].key)); break;
      case 'lt': v = vals.get(args[0].key) < vals.get(args[1].key); break;
      case 'le': v = vals.get(args[0].key) <= vals.get(args[1].key); break;
      case 'gt': v = vals.get(args[0].key) > vals.get(args[1].key); break;
      case 'ge': v = vals.get(args[0].key) >= vals.get(args[1].key); break;
      case 'eq': v = vals.get(args[0].key) === vals.get(args[1].key); break;
      case 'ne': v = vals.get(args[0].key) !== vals.get(args[1].key); break;
      case 'select': {
        const cond = args[0].type === 'bool' ? vals.get(args[0].key) : (vals.get(args[0].key) > 0.0);
        v = cond ? vals.get(args[1].key) : vals.get(args[2].key);
        break;
      }
      case 'noise2D': v = rt.noise2d(vals.get(args[0].key)); break;
      case 'noise3D': v = rt.noise3d(vals.get(args[0].key)); break;
      case 'fbm': v = rt.fbm(vals.get(args[0].key), node.value.octaves, node.value.lacunarity, node.value.gain); break;
      case 'fbm2D': v = rt.fbm2d(vals.get(args[0].key), node.value.octaves, node.value.lacunarity, node.value.gain); break;
      case 'ridged': v = rt.ridged(vals.get(args[0].key), node.value.octaves, node.value.lacunarity, node.value.gain); break;
      case 'ridged2D': v = rt.ridged2d(vals.get(args[0].key), node.value.octaves, node.value.lacunarity, node.value.gain); break;
      case 'voronoi': v = rt.voronoi(vals.get(args[0].key)); break;
      case 'voronoi2D': v = rt.voronoi2d(vals.get(args[0].key)); break;
      case 'voronoi3Ext': v = rt.voronoi3Ext(vals.get(args[0].key)); break;
      case 'voronoi2Ext': v = rt.voronoi2Ext(vals.get(args[0].key)); break;
      case 'checker': v = rt.checker(vals.get(args[0].key)); break;
      case 'sdfSphere': v = rt.sdfSphere(vals.get(args[0].key), vals.get(args[1].key)); break;
      case 'sdfBox': v = rt.sdfBox(vals.get(args[0].key), vals.get(args[1].key)); break;
      case 'sdfCylinder': v = rt.sdfCylinder(vals.get(args[0].key), vals.get(args[1].key), vals.get(args[2].key)); break;
      case 'sdfTorus': v = rt.sdfTorus(vals.get(args[0].key), vals.get(args[1].key)); break;
      case 'sdfCapsule': v = rt.sdfCapsule(vals.get(args[0].key), vals.get(args[1].key), vals.get(args[2].key), vals.get(args[3].key)); break;
      case 'smoothUnion': v = rt.smoothUnion(vals.get(args[0].key), vals.get(args[1].key), vals.get(args[2].key)); break;
      case 'smoothSubtract': v = rt.smoothSubtract(vals.get(args[0].key), vals.get(args[1].key), vals.get(args[2].key)); break;
      case 'smoothIntersect': v = rt.smoothIntersect(vals.get(args[0].key), vals.get(args[1].key), vals.get(args[2].key)); break;
      case 'repeat': v = rt.repeat(vals.get(args[0].key), vals.get(args[1].key)); break;
      default:
        throw new Error(`Unsupported CPU AST op: '${node.op}'`);
    }
    vals.set(node.key, v);
    if (useBl && blPlan.hasFwKeys.has(node.key)) {
      if (node.op === 'input') {
        fws.set(node.key, node.value === 'pos' ? dpPos : node.value === 'uv' ? dpUv : node.value === 'localPos' ? dpLocalPos : zeroFwCpu(node.type));
      } else {
        const fwArgs = args.map((ch) => (fws.has(ch.key) ? fws.get(ch.key) : zeroFwCpu(ch.type)));
        const valArgs = args.map((ch) => vals.get(ch.key));
        fws.set(node.key, evalNodeFwCpu(node, fwArgs, valArgs, v));
      }
    }
    if (lvs && blPlan.heightVarKeys.has(node.key)) {
      const lvArgs = args.map((ch) => lvs.get(ch.key) ?? 0);
      const valArgs = args.map((ch) => vals.get(ch.key));
      const fwS0 = args[0] && fws.has(args[0].key) ? maxCompCpu(fws.get(args[0].key)) : 0;
      lvs.set(node.key, evalNodeLvCpu(node, lvArgs, valArgs, fwS0, dpRef));
    }
  }

  if (graph.isMaterial) {
    const out = {};
    for (const r of graph.rootEntries) out[r.name] = vals.get(r.expr.key);
    if (lvs && blPlan.hasLostBump) {
      out.roughness = applyLostBumpRoughnessCpu(out.roughness, lvs.get(graph.channels.height.key) ?? 0, bumpScale);
    }
    return out;
  }
  return vals.get(graph.rootEntries[0].expr.key);
}

// --- Specialized SDF Compiler: CPU eval / gradient / normal / curvature / AO + WGSL + GLSL ---
export function compileSdfCpu(sdfBuilderFn, opts = {}) {
  const ast = invokeBuilder(sdfBuilderFn);
  if (ast.type !== 'f32') {
    throw new TypeError(`compileSdfCpu() expects a scalar 'f32' SDF Expr, got '${ast.type}'`);
  }

  const graph = analyzeFieldGraph(ast, opts);
  const jsRes = emitJS(ast, { ...opts, _graph: graph, mode: 'xyz' });
  const wgslRes = emitWGSL(ast, {
    ...opts,
    _graph: graph,
    fnName: opts.fnName ?? 'g4_eval_sdf',
    inputMode: 'posOnly',
  });
  const glslRes = emitGLSL(ast, {
    ...opts,
    _graph: graph,
    fnName: opts.fnName ?? 'g4_eval_sdf',
    inputMode: 'posOnly',
  });

  const rawEval = jsRes.fn;
  const evalFn = (x, y, z, t = 0) => {
    if (Array.isArray(x)) return rawEval(x[0], x[1], x[2], y ?? 0);
    return rawEval(x, y, z, t);
  };

  // Tetrahedron finite-difference gradient (4 SDF evaluations, O(h^2) accurate)
  const gradient = (x, y, z, eps = 1e-4, t = 0) => {
    if (Array.isArray(x)) {
      t = z ?? 0;
      eps = y ?? 1e-4;
      [x, y, z] = x;
    }
    const f0 = rawEval(x + eps, y - eps, z - eps, t);
    const f1 = rawEval(x - eps, y - eps, z + eps, t);
    const f2 = rawEval(x - eps, y + eps, z - eps, t);
    const f3 = rawEval(x + eps, y + eps, z + eps, t);
    const inv = 1.0 / (4.0 * eps);
    return [
      (f0 - f1 - f2 + f3) * inv,
      (-f0 - f1 + f2 + f3) * inv,
      (-f0 + f1 - f2 + f3) * inv,
    ];
  };

  const normal = (x, y, z, eps = 1e-4, t = 0) => {
    const g = gradient(x, y, z, eps, t);
    const len = Math.hypot(g[0], g[1], g[2]);
    if (len <= 1e-8) return [0, 1, 0];
    return [g[0] / len, g[1] / len, g[2] / len];
  };

  // Mean curvature H = 0.5 * Laplacian(f) / |grad(f)| (+1/R convex sphere, -1/R concave cavity, 0 plane)
  const curvature = (x, y, z, eps = 1e-3, t = 0) => {
    if (Array.isArray(x)) {
      t = z ?? 0;
      eps = y ?? 1e-3;
      [x, y, z] = x;
    }
    const c = rawEval(x, y, z, t);
    const xp = rawEval(x + eps, y, z, t);
    const xm = rawEval(x - eps, y, z, t);
    const yp = rawEval(x, y + eps, z, t);
    const ym = rawEval(x, y - eps, z, t);
    const zp = rawEval(x, y, z + eps, t);
    const zm = rawEval(x, y, z - eps, t);
    const lap = (xp + xm + yp + ym + zp + zm - 6.0 * c) / (eps * eps);
    const gx = (xp - xm) / (2.0 * eps);
    const gy = (yp - ym) / (2.0 * eps);
    const gz = (zp - zm) / (2.0 * eps);
    const gLen = Math.hypot(gx, gy, gz);
    return (0.5 * lap) / (gLen > 1e-6 ? gLen : 1e-6);
  };

  // Multi-step SDF ambient occlusion along surface normal (1 = open, 0 = occluded cavity)
  // Array form ao([x, y, z], steps?, stepSize?, t?) keeps the scalar form's trailing positional meaning;
  // defaults are applied after the shift so they never leak into the wrong slot.
  const ao = (x, y, z, steps, stepSize, t) => {
    if (Array.isArray(x)) {
      t = steps;
      stepSize = z;
      steps = y;
      [x, y, z] = x;
    }
    steps ??= 5;
    stepSize ??= 0.08;
    t ??= 0;
    const n = normal(x, y, z, 1e-4, t);
    let occ = 0.0;
    let weight = 1.0;
    for (let i = 1; i <= steps; i++) {
      const h = stepSize * i;
      const d = rawEval(x + n[0] * h, y + n[1] * h, z + n[2] * h, t);
      occ += (h - d) * weight;
      weight *= 0.5;
    }
    const v = 1.0 - Math.max(0.0, occ) * 2.5;
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
  };

  return {
    eval: evalFn,
    gradient,
    normal,
    curvature,
    ao,
    wgsl: wgslRes.code,
    glsl: glslRes.code,
    ast,
    isDynamic: graph.isDynamic,
    estimatedCost: graph.totalEstimatedCost,
    hoistCandidates: graph.hoistCandidates,
    sourceTags: graph.sourceTags,
    optimizationReport: graph.optimizationReport,
    hash: graph.hash,
  };
}
