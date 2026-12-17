// Light descriptions as the GPU buffers hold them, and the camera matrices of the lights that cast shadows.
// (Extended Z-binning, 2D tile bitmasks, Wronski spot spheres & 2D local shadow atlas live in lazy shadow-light-grid.mjs.)
import { clamp, mat4, normalizeLight, warnOnce } from '../core/index.mjs';

/** Lights that always reach the shader; more than these are sorted into the cluster grid on the graphics card. */
export const MAX_UNIFORM_LIGHTS = 8;
/** Shadow maps for lights: one per spot, six per point. */
export const MAX_LOCAL_SHADOWS = 12;

const CUBE_FACES = [
  [[1, 0, 0], [0, 1, 0]], [[-1, 0, 0], [0, 1, 0]],
  [[0, 1, 0], [0, 0, -1]], [[0, -1, 0], [0, 0, 1]],
  [[0, 0, 1], [0, 1, 0]], [[0, 0, -1], [0, 1, 0]],
];

const FAST_LIGHT_KEYS = /* @__PURE__ */ new Set('id name type pos dir color intensity range radius innerCone outerCone castShadow enabled nodeIndex layerMask cookie cookieIntensity cookieSize cookieMatrix cookieRepeat ies iesIntensityScale useRawCandela shadowNormalBias shadowBias shadowNear'.split(' '));
export const hasLightExt = (lights, env) => Boolean((env && ((env.sunLayerMask ?? 1) >>> 0 !== 1 || env.sunCookie != null)) || lights?.some?.((l) => l && l.enabled !== false && ((l.layerMask ?? 1) >>> 0 !== 1 || l.cookie != null || l.ies != null)));

const _lastPackedCounts = /* @__PURE__ */ new WeakMap();

function perspective01(fovY, near, far) {
  const f = 1 / Math.tan(fovY * 0.5), nf = 1 / (near - far), out = new Float32Array(16);
  out[0] = out[5] = f; out[10] = far * nf; out[11] = -1; out[14] = near * far * nf;
  return out;
}

function isFastKeysOnly(light) {
  for (const k in light) if (!FAST_LIGHT_KEYS.has(k)) return false;
  return true;
}

/**
 * Fill `out` (16 floats per light) and `matrices` (16 floats per shadow slice). Returns how many slices are used.
 * Zero-GC fast path for plain numeric lights; falls back to `normalizeLight()` for strings/hex/typos/area lights.
 */
export function packLights(lights, withShadows, out, matrices, rteOrigin = null, sliceMasks = null) {
  const n = lights?.length ?? 0;
  const ox = rteOrigin ? rteOrigin[0] : 0, oy = rteOrigin ? rteOrigin[1] : 0, oz = rteOrigin ? rteOrigin[2] : 0;
  let slices = 0;

  for (let i = 0; i < n; i++) {
    const light = lights[i], o = i * 16;
    if (!light || light.enabled === false) {
      out.fill(0, o, o + 16);
      continue;
    }

    // Zero-GC fast path for common non-shadowing numeric point/spot/directional lights (zero object/array allocations!).
    const rawType = light.type;
    const isPlainType = rawType === 'point' || rawType === 'spot' || rawType === 'directional' || (rawType === undefined && light.shape === undefined);
    if (isPlainType && !(light.castShadow && withShadows) && isFastKeysOnly(light)) {
      const col = light.color;
      let c0 = 1, c1 = 0.85, c2 = 0.55, colOk = col == null;
      if (!colOk && typeof col === 'object' && col.length >= 3) {
        c0 = col[0]; c1 = col[1]; c2 = col[2];
        colOk = Number.isFinite(c0) && c0 >= 0 && Number.isFinite(c1) && c1 >= 0 && Number.isFinite(c2) && c2 >= 0;
      }
      const pos = light.pos;
      let p0 = 0, p1 = 5, p2 = 0, posOk = pos == null;
      if (!posOk && typeof pos === 'object' && pos.length >= 3) {
        p0 = pos[0]; p1 = pos[1]; p2 = pos[2];
        posOk = Number.isFinite(p0) && Number.isFinite(p1) && Number.isFinite(p2);
      }
      const power = light.intensity === undefined ? 10 : light.intensity;
      const powerOk = typeof power === 'number' && Number.isFinite(power) && power >= 0;
      const rangeVal = light.range;
      const rangeOk = rangeVal == null || (typeof rangeVal === 'number' && Number.isFinite(rangeVal) && rangeVal >= 0.001);
      const radiusVal = light.radius === undefined ? 0.25 : light.radius;
      const radiusOk = typeof radiusVal === 'number' && Number.isFinite(radiusVal) && radiusVal >= 0;
      const dir = light.dir;
      let d0 = 0, d1 = -1, d2 = 0, dirOk = dir == null;
      if (!dirOk && typeof dir === 'object' && dir.length >= 3) {
        const dl = Math.hypot(dir[0], dir[1], dir[2]);
        if (Number.isFinite(dl) && dl > 1e-8) { d0 = dir[0] / dl; d1 = dir[1] / dl; d2 = dir[2] / dl; dirOk = true; }
      }
      const outer = light.outerCone === undefined ? 0.45 : light.outerCone;
      const inner = light.innerCone === undefined ? outer * 0.65 : light.innerCone;
      const coneOk = typeof outer === 'number' && Number.isFinite(outer) && outer > 0 && outer < Math.PI * 0.5
        && typeof inner === 'number' && Number.isFinite(inner) && inner > 0 && inner < Math.PI * 0.5;

      if (colOk && posOk && powerOk && rangeOk && radiusOk && dirOk && coneOk) {
        const type = rawType ?? (dir != null ? 'spot' : 'point');
        out[o + 4] = c0; out[o + 5] = c1; out[o + 6] = c2; out[o + 7] = power;
        out[o + 8] = type === 'point' ? 0 : d0; out[o + 9] = type === 'point' ? -1 : d1; out[o + 10] = type === 'point' ? 0 : d2;
        out[o + 11] = out[o + 12] = -2;
        out[o + 13] = radiusVal;
        out[o + 14] = 0;
        if (type === 'directional') {
          out[o] = 0; out[o + 1] = 0; out[o + 2] = 0; out[o + 3] = 1e6;
          out[o + 13] = 0.25; out[o + 15] = 2;
        } else {
          out[o] = p0 - ox; out[o + 1] = p1 - oy; out[o + 2] = p2 - oz;
          out[o + 3] = rangeVal ?? clamp(Math.sqrt(Math.max(power, 0.1) / 0.002), 45, 5000);
          out[o + 15] = 1;
          if (type === 'spot') {
            out[o + 11] = Math.cos(outer);
            out[o + 12] = Math.cos(inner);
          }
        }
        continue;
      }
    }

    // Slow/full validation path (strings, hex, unknown keys, area lights, local shadow casters).
    out.fill(0, o, o + 16);
    const hasShOpt = light.shadowNormalBias !== undefined || light.shadowBias !== undefined || light.shadowNear !== undefined;
    let cleanLight = light;
    if (hasShOpt) { cleanLight = { ...light }; delete cleanLight.shadowNormalBias; delete cleanLight.shadowBias; delete cleanLight.shadowNear; }
    const l = normalizeLight(cleanLight, i);
    if (!l) continue;
    const { type, pos, intensity: power } = l, d = type === 'point' ? [0, -1, 0] : l.dir;
    const px = pos[0] - ox, py = pos[1] - oy, pz = pos[2] - oz;
    out[o + 4] = l.color[0]; out[o + 5] = l.color[1]; out[o + 6] = l.color[2]; out[o + 7] = power;
    out[o + 8] = d[0]; out[o + 9] = d[1]; out[o + 10] = d[2];
    out[o + 11] = out[o + 12] = -2;
    out[o + 13] = l.radius; out[o + 15] = 1;
    if (type === 'directional') { out[o + 3] = 1e6; out[o + 13] = 0.25; out[o + 15] = 2; continue; }

    const range = l.range ?? clamp(Math.sqrt(Math.max(power, 0.1) / 0.002), 45, 5000);
    out[o] = px; out[o + 1] = py; out[o + 2] = pz; out[o + 3] = range;
    const rawNear = Number(light.shadowNear);
    const near = Number.isFinite(rawNear) && rawNear > 0 ? clamp(rawNear, 0.005, Math.max(0.01, range * 0.5)) : clamp(range * 0.004, 0.02, 0.25);
    const wantsShadow = l.castShadow && withShadows;
    const rawNb = light.shadowNormalBias, rawDb = light.shadowBias;
    const hasCustomBias = (rawNb !== undefined && Number.isFinite(Number(rawNb))) || (rawDb !== undefined && Number.isFinite(Number(rawDb)));
    const encSh = (sl1) => {
      if (!hasCustomBias) return sl1;
      const nb = rawNb !== undefined && Number.isFinite(Number(rawNb)) ? clamp(Number(rawNb), 0, 0.255) : 0.004;
      const db = rawDb !== undefined && Number.isFinite(Number(rawDb)) ? clamp(Number(rawDb), 0, 0.0204) : 0.0003;
      return (sl1 & 15) | (clamp(Math.round(nb * 2000), 0, 511) << 4) | (clamp(Math.round(db * 25000), 0, 511) << 13) | 4194304;
    };
    const look = (projection, towards, up) => {
      if (sliceMasks) sliceMasks[slices] = l.layerMask;
      matrices.set(mat4.multiply(projection, mat4.lookAt([px, py, pz], [px + towards[0], py + towards[1], pz + towards[2]], up)), slices++ * 16);
    };
    const need = type === 'spot' ? 1 : 6, room = slices + need <= MAX_LOCAL_SHADOWS;
    if (wantsShadow && !room) warnOnce(`Light ${i} casts no shadow: the ${MAX_LOCAL_SHADOWS} shadow maps for lights are used up (a spot light takes 1, a point light 6).`);
    if (type === 'spot') {
      out[o + 11] = Math.cos(l.outerCone); out[o + 12] = Math.cos(l.innerCone);
      if (!wantsShadow || !room) continue;
      out[o + 14] = encSh(slices + 1);
      look(perspective01(clamp(l.outerCone * 2 + 0.08, 0.2, 2.95), near, range), d, Math.abs(d[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0]);
    } else if (wantsShadow && room) {
      out[o + 14] = -encSh(slices + 1);
      const projection = perspective01(Math.PI * 0.5, near, range);
      for (const [towards, up] of CUBE_FACES) look(projection, towards, up);
    }
  }

  // Zero only trailing slots vacated when light count shrinks (avoids full 4096-float fill every frame!).
  const prev = _lastPackedCounts.get(out) ?? (out.length >> 4);
  if (n < prev) out.fill(0, n * 16, Math.min(prev * 16, out.length));
  _lastPackedCounts.set(out, n);
  return slices;
}
