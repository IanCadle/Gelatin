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

function perspective01(fovY, near, far) {
  const f = 1 / Math.tan(fovY * 0.5), nf = 1 / (near - far), out = new Float32Array(16);
  out[0] = out[5] = f; out[10] = far * nf; out[11] = -1; out[14] = near * far * nf;
  return out;
}

/** Fill `out` (16 floats per light) and `matrices` (16 floats per shadow slice). Returns how many slices are used. */
export function packLights(lights, withShadows, out, matrices) {
  let slices = 0;
  out.fill(0);
  lights.forEach((light, i) => {
    const o = i * 16, l = normalizeLight(light, i);
    if (!l) return;
    const { type, pos, intensity: power } = l, d = type === 'point' ? [0, -1, 0] : l.dir;
    out.set(l.color, o + 4); out[o + 7] = power;
    out.set(d, o + 8); out[o + 11] = out[o + 12] = -2;
    out[o + 13] = l.radius; out[o + 15] = 1;
    if (type === 'directional') { out[o + 3] = 1e6; out[o + 13] = 0.25; out[o + 15] = 2; return; }

    const range = l.range ?? clamp(Math.sqrt(Math.max(power, 0.1) / 0.002), 45, 5000);
    out.set(pos, o); out[o + 3] = range;
    const near = clamp(range * 0.01, 0.1, 0.5), wantsShadow = l.castShadow && withShadows;
    const look = (projection, towards, up) => matrices.set(mat4.multiply(projection, mat4.lookAt(pos, [pos[0] + towards[0], pos[1] + towards[1], pos[2] + towards[2]], up)), slices++ * 16);
    const need = type === 'spot' ? 1 : 6, room = slices + need <= MAX_LOCAL_SHADOWS;
    if (wantsShadow && !room) warnOnce(`Light ${i} casts no shadow: the ${MAX_LOCAL_SHADOWS} shadow maps for lights are used up (a spot light takes 1, a point light 6).`);
    if (type === 'spot') {
      out[o + 11] = Math.cos(l.outerCone); out[o + 12] = Math.cos(l.innerCone);
      if (!wantsShadow || !room) return;
      out[o + 14] = slices + 1;
      look(perspective01(clamp(l.outerCone * 2 + 0.08, 0.2, 2.95), near, range), d, Math.abs(d[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0]);
    } else if (wantsShadow && room) {
      out[o + 14] = -(slices + 1);
      const projection = perspective01(Math.PI * 0.5, near, range);
      for (const [towards, up] of CUBE_FACES) look(projection, towards, up);
    }
  });
  return slices;
}
