// What a light is when a setting is left out. The renderer and the exporter read lights through this.
import { parseColorLinear } from './color.mjs';
import { readLight } from './scene.mjs';

/**
 * Light number `i` with every setting filled in: the colour linear, `dir` of length 1, the cones as half angles in radians,
 * and `range` null when none is given. Null when the light is switched off.
 */
export function normalizeLight(given, i) {
  if (!given || given.enabled === false) return null;
  const light = readLight(given, i), dir = light.dir ?? [0, -1, 0], length = Math.hypot(...dir), outerCone = light.outerCone ?? 0.45;
  return {
    type: light.type ?? (light.dir ? 'spot' : 'point'),
    color: parseColorLinear(light.color, [1, 0.85, 0.55], `light "${light.id ?? light.name ?? i}" color`),
    intensity: light.intensity ?? 10,
    pos: Array.from(light.pos ?? [0, 5, 0]),
    dir: Array.from(dir, (v) => v / length),
    range: light.range ?? null,
    radius: light.radius ?? 0.25,
    outerCone, innerCone: light.innerCone ?? outerCone * 0.65,
    castShadow: Boolean(light.castShadow),
  };
}
