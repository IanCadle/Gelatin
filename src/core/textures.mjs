// The built-in procedural textures: names, layer numbers, and the average look a backend without them draws instead.
import { closestName, warnOnce } from './names.mjs';

/** In layer order. The first name is the main one. Colours are linear averages of what the baker draws. */
export const BUILTIN_TEXTURES = /* @__PURE__ */ Object.freeze([
  { names: ['plaster', 'matte', 'neutral'], color: [0.83, 0.82, 0.79], roughness: 0.72, metallic: 0 },
  { names: ['basalt', 'cliff', 'rock'], color: [0.11, 0.12, 0.13], roughness: 0.82, metallic: 0 },
  { names: ['timber', 'wood', 'planks'], color: [0.25, 0.18, 0.12], roughness: 0.76, metallic: 0 },
  { names: ['masonry', 'stone'], color: [0.72, 0.70, 0.66], roughness: 0.80, metallic: 0 },
  { names: ['sand', 'beach', 'pebbles'], color: [0.52, 0.44, 0.32], roughness: 0.76, metallic: 0 },
  { names: ['titanium', 'steel', 'brushedMetal', 'metal'], color: [0.76, 0.78, 0.81], roughness: 0.24, metallic: 0.96 },
  { names: ['bark', 'pineBark'], color: [0.14, 0.09, 0.06], roughness: 0.88, metallic: 0 },
  { names: ['brass', 'gold', 'bronze'], color: [0.84, 0.65, 0.28], roughness: 0.22, metallic: 0.96 },
  { names: ['foliage', 'pine', 'needles', 'leaves'], color: [0.08, 0.18, 0.06], roughness: 0.68, metallic: 0 },
  { names: ['slate', 'cobbles', 'wetRock'], color: [0.10, 0.11, 0.13], roughness: 0.32, metallic: 0.02 },
]);

/**
 * Layer number of a material's `texture`: a built-in name in any case, a name in `custom` (Map of name to layer), or a layer number.
 * -1 means untextured: null, 'none', 'solid', or an unknown name, which warns once.
 */
export function resolveTextureLayer(ref, custom = null) {
  if (ref == null) return -1;
  if (typeof ref === 'number') return Number.isInteger(ref) ? ref : -1;
  const name = String(ref).trim(), low = name.toLowerCase();
  if (!name || low === 'none' || low === 'solid') return -1;
  if (custom?.has(name)) return custom.get(name);
  const layer = BUILTIN_TEXTURES.findIndex((t) => t.names.some((n) => n.toLowerCase() === low));
  if (layer >= 0) return layer;
  for (const [key, value] of custom ?? []) if (key.toLowerCase() === low) return value;
  const all = [...BUILTIN_TEXTURES.flatMap((t) => t.names), ...(custom?.keys() ?? [])], near = closestName(name, all);
  warnOnce(`Unknown texture "${name}"; drawn without one (built in: ${BUILTIN_TEXTURES.map((t) => t.names[0]).join(', ')}).${near ? ` Did you mean "${near}"?` : ''}`);
  return -1;
}
