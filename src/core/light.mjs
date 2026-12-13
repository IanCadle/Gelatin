// What a light is when a setting is left out. Every renderer and the exporter read lights through this.
import { parseColorLinear } from './color.mjs';
import { warnOnce } from './names.mjs';

export const LIGHT_TYPES = ['point', 'spot', 'directional'];

/**
 * A light with every setting filled in: the colour linear, `dir` of length 1, the cones as half angles in radians, and
 * `range` null when none is given. Null when the light is switched off, or its type is unknown, with a warning.
 */
export function normalizeLight(light, name = light?.id ?? light?.name ?? 'light') {
  if (!light || light.enabled === false) return null;
  const dir = light.dir ?? light.direction ?? [0, -1, 0], length = Math.hypot(...dir) || 1;
  const type = light.type ? String(light.type).toLowerCase() : light.dir || light.direction ? 'spot' : 'point';
  if (!LIGHT_TYPES.includes(type)) {
    warnOnce(`Light "${name}" has the unsupported type "${light.type}" and is left out (valid: ${LIGHT_TYPES.join(', ')}).`);
    return null;
  }
  const outerCone = light.outerCone ?? light.outerAngle ?? light.spot?.outerConeAngle ?? light.angle ?? 0.45;
  return {
    type, outerCone,
    innerCone: light.innerCone ?? light.innerAngle ?? light.spot?.innerConeAngle ?? outerCone * 0.65,
    color: parseColorLinear(light.color, [1, 0.85, 0.55], `light "${name}" color`),
    intensity: light.intensity ?? light.power ?? 10,
    pos: Array.from(light.pos ?? light.position ?? [0, 5, 0]),
    dir: Array.from(dir, (v) => v / length),
    range: Number.isFinite(light.range) && light.range > 0 ? light.range : null,
    radius: light.radius ?? 0.25,
    castShadow: Boolean(light.castShadow ?? light.shadow),
  };
}
