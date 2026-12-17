// @gelatin/engine/gpu/strand-math — Pure Chiang (2016) / d'Eon (2011) hair/fur absorption helper (tree-shakeable, 0 GPU deps)
import { clamp, parseColorLinear } from '../core/index.mjs';

/**
 * Convert melanin concentration + redness or linear RGB reflectance to Chiang (2016) / d'Eon (2011)
 * volumetric absorption coefficients `sigma_a` (per fibre radius).
 * Accepts either `(melanin, redness = 0.35)` or `{ color, melanin, melaninRedness, absorption, azimuthalRoughness, betaN }`.
 */
export function computeStrandAbsorption(paramsOrMelanin = {}, redness = 0.35) {
  if (typeof paramsOrMelanin === 'number') {
    const m = clamp(paramsOrMelanin || 0, 0, 1);
    const r = clamp(Number(redness ?? 0.35) || 0, 0, 1);
    const s = m * m * 8.0;
    return [
      s * (0.419 * (1 - r) + 0.187 * r),
      s * (0.697 * (1 - r) + 0.4 * r),
      s * (1.37 * (1 - r) + 1.05 * r),
    ];
  }
  const params = paramsOrMelanin || {};
  if (params.absorption && params.absorption.length >= 3) {
    return [
      Math.max(0, Number(params.absorption[0]) || 0),
      Math.max(0, Number(params.absorption[1]) || 0),
      Math.max(0, Number(params.absorption[2]) || 0),
    ];
  }
  if (params.melanin != null) {
    return computeStrandAbsorption(Number(params.melanin), params.melaninRedness ?? 0.35);
  }
  const bn = clamp(Number(params.azimuthalRoughness ?? params.betaN ?? 0.35), 0.05, 1.0);
  const c = params.color != null || params.baseColor != null
    ? parseColorLinear(params.color ?? params.baseColor, [0.18, 0.11, 0.06])
    : [0.18, 0.11, 0.06];
  const denom = 5.969 - 0.215 * bn + 2.532 * bn * bn - 10.73 * (bn ** 3) + 5.574 * (bn ** 4) + 0.245 * (bn ** 5);
  return c.map((ch) => {
    const k = Math.log(clamp(ch, 1e-4, 1.0)) / Math.max(denom, 0.5);
    return k * k;
  });
}
