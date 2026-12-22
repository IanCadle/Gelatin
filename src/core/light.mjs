// What a light is when a setting is left out. The renderer and the exporter read lights through this.
import { parseColorLinear } from './color.mjs';
import { readLight } from './scene.mjs';

const EXT_K = 'layerMask cookie cookieIntensity cookieSize cookieMatrix cookieRepeat ies iesIntensityScale useRawCandela'.split(' ');

/**
 * Light number `i` with every setting filled in: the colour linear, `dir` of length 1, the cones as half angles in radians,
 * and `range` null when none is given. Null when the light is switched off.
 */
export function normalizeLight(given, i) {
  if (!given || given.enabled === false) return null;
  let clean = given;
  for (const k of EXT_K) if (k in given) { clean = { ...given }; for (const j of EXT_K) delete clean[j]; break; }
  const light = readLight(clean, i), dir = light.dir ?? [0, -1, 0], length = Math.hypot(...dir), outerCone = light.outerCone ?? 0.45;
  const type = light.type ?? (light.shape ? light.shape : (light.dir ? 'spot' : 'point'));
  const out = {
    type,
    color: parseColorLinear(light.color, [1, 0.85, 0.55], `light "${light.id ?? light.name ?? i}" color`),
    intensity: light.intensity ?? 10,
    pos: Array.from(light.pos ?? [0, 5, 0]),
    dir: Array.from(dir, (v) => v / length),
    range: light.range ?? null,
    radius: light.radius ?? 0.25,
    outerCone, innerCone: light.innerCone ?? outerCone * 0.65,
    castShadow: Boolean(light.castShadow),
    layerMask: given.layerMask == null ? 1 : (given.layerMask >>> 0),
  };
  for (let j = 1; j < EXT_K.length; j++) {
    const k = EXT_K[j];
    if (given[k] != null) out[k] = j === 5 || j === 8 ? Boolean(given[k]) : (j === 2 || j === 7 ? Number(given[k]) : given[k]);
  }
  if (type === 'rect' || type === 'disk' || type === 'tube' || type === 'area') {
    const shape = light.shape ?? (type === 'area' ? 'rect' : type);
    const rawUp = light.up ?? (Math.abs(out.dir[1]) > 0.98 ? [0, 0, 1] : [0, 1, 0]);
    const upLen = Math.hypot(rawUp[0], rawUp[1], rawUp[2]) || 1;
    out.shape = shape;
    out.up = [rawUp[0] / upLen, rawUp[1] / upLen, rawUp[2] / upLen];
    if (light.right) {
      const rLen = Math.hypot(light.right[0], light.right[1], light.right[2]) || 1;
      out.right = [light.right[0] / rLen, light.right[1] / rLen, light.right[2] / rLen];
    }
    out.twoSided = Boolean(light.twoSided);
    if (shape === 'rect') {
      out.width = light.width ?? 1;
      out.height = light.height ?? 1;
    } else if (shape === 'tube') {
      out.length = light.length ?? 1;
    }
  }
  return out;
}
