// @gelatin/engine/gpu/studio-hdri — Tiny procedural studio HDRI generator (tree-shakeable from heavy GPU PMREM shaders)
import { numberFrom, readOptions } from '../core/names.mjs';

const TWO_PI = Math.PI * 2;
const MAX_HDR = 65000;
const clampHdr = (v) => (v > MAX_HDR ? MAX_HDR : (v > 0 ? v : 0));
const norm3 = (x, y, z) => { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l]; };
const sstep = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const STUDIO = /* @__PURE__ */ (() => Object.fromEntries(['exposure', 'keyIntensity', 'fillIntensity', 'rimIntensity', 'sunIntensity'].map((k) => [k, numberFrom(0)])))();

export function createProceduralStudioHDRI(width = 256, height = 128, settings = {}) {
  readOptions({ width, height }, { width: numberFrom(8), height: numberFrom(4) }, 'createProceduralStudioHDRI(width, height, settings)');
  const opts = readOptions(settings, STUDIO, 'createProceduralStudioHDRI settings');
  const w = Math.max(8, width | 0), h = Math.max(4, height | 0), exp = opts.exposure ?? 1;
  const panels = [
    [[0.68, 0.52, 0.52], [1, 0.84, 0.62], (opts.keyIntensity ?? 15) * exp, 0.36, 0.24],
    [[-0.78, 0.34, -0.52], [0.38, 0.78, 1], (opts.fillIntensity ?? 6.5) * exp, 0.52, 0.34],
    [[-0.18, 0.78, 0.6], [0.92, 0.96, 1], (opts.rimIntensity ?? 9.5) * exp, 0.42, 0.14],
  ].map(([dir, col, intensity, hw, hh]) => {
    const d = norm3(...dir), a = Math.abs(d[1]) > 0.95 ? 1 : 0, b = 1 - a;
    const tx = norm3(b * d[2], -a * d[2], a * d[1] - b * d[0]);
    const ty = [d[1] * tx[2] - d[2] * tx[1], d[2] * tx[0] - d[0] * tx[2], d[0] * tx[1] - d[1] * tx[0]];
    return { d, tx, ty, col, intensity, hw, hh };
  });
  const keyD = panels[0].d, sunInt = (opts.sunIntensity ?? 8) * exp;
  const data = new Float32Array(w * h * 4);
  const bg = [[0.14, 0.035, 0.015, 0.06], [0.155, 0.045, 0.017, 0.07], [0.19, 0.075, 0.024, 0.095]];

  for (let y = 0; y < h; y++) {
    const th = ((y + 0.5) / h) * Math.PI, st = Math.sin(th), ct = Math.cos(th);
    const up = Math.max(ct, 0) ** 0.55, fl = sstep(0.04, -0.45, ct), bd = Math.max(1 - Math.abs(ct - 0.05) * 2.4, 0) ** 3;
    const b0 = ((bg[0][0] * (1 - up) + bg[0][1] * up) * (1 - fl) + bg[0][2] * fl + bg[0][3] * bd) * exp;
    const b1 = ((bg[1][0] * (1 - up) + bg[1][1] * up) * (1 - fl) + bg[1][2] * fl + bg[1][3] * bd) * exp;
    const b2 = ((bg[2][0] * (1 - up) + bg[2][1] * up) * (1 - fl) + bg[2][2] * fl + bg[2][3] * bd) * exp;

    for (let x = 0; x < w; x++) {
      const phi = ((x + 0.5) / w - 0.5) * TWO_PI, dx = st * Math.cos(phi), dz = st * Math.sin(phi);
      let r = b0, g = b1, b = b2;
      for (const pn of panels) {
        const ca = dx * pn.d[0] + ct * pn.d[1] + dz * pn.d[2];
        if (ca > 0.08) {
          const rx = dx / ca - pn.d[0], ry = ct / ca - pn.d[1], rz = dz / ca - pn.d[2];
          const px = rx * pn.tx[0] + ry * pn.tx[1] + rz * pn.tx[2], py = rx * pn.ty[0] + ry * pn.ty[1] + rz * pn.ty[2];
          const mk = sstep(0.06, -0.02, Math.max(Math.abs(px) - pn.hw, Math.abs(py) - pn.hh));
          if (mk > 0) {
            const s = pn.intensity * mk * (1 - 0.22 * Math.min(1, Math.hypot(px / pn.hw, py / pn.hh)));
            r += pn.col[0] * s; g += pn.col[1] * s; b += pn.col[2] * s;
          }
        }
      }
      const kd = dx * keyD[0] + ct * keyD[1] + dz * keyD[2];
      if (kd > 0.7) { const c = (kd ** 96) * sunInt; r += c; g += c * 0.9; b += c * 0.74; }
      const o = (y * w + x) * 4;
      data[o] = clampHdr(r); data[o + 1] = clampHdr(g); data[o + 2] = clampHdr(b); data[o + 3] = 1;
    }
  }
  return { width: w, height: h, data };
}
