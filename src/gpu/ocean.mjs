// The ocean surface: six waves, the same in the shaders of every renderer and here, so that a script can float a boat on them.
export const OCEAN_WAVES = Object.freeze([
  [0.86, 0.51, 0.22, 26, 0.36, 1], [0.34, 0.94, 0.14, 15.5, 0.32, 1.08],
  [-0.58, 0.815, 0.09, 9.2, 0.26, 1.15], [0.96, -0.28, 0.055, 5.4, 0.22, 1.22],
  [-0.25, -0.968, 0.032, 3.1, 0.18, 1.3], [0.707, -0.707, 0.018, 1.85, 0.14, 1.4],
].map(Object.freeze));

export function sampleOceanState(x, z, time = 0, windSpeed = 8, waterLevel = 0, opts = null) {
  const ws = Math.max(0.15, Math.min(2.2, windSpeed / 8)), ss = 0.7 + 0.3 * ws;
  let as = Math.pow(ws, 0.85);
  const cam = opts?.cameraPos ?? opts?.camPos ?? null;
  if (cam && cam.length >= 2) {
    const cx = Number(cam[0]) || 0;
    const cz = Number(cam.length >= 3 ? cam[2] : cam[1]) || 0;
    const u = Math.max(0, Math.min(1, (Math.hypot(x - cx, z - cz) - 140) / 280));
    as *= 1 - u * u * (3 - 2 * u) * 0.72;
  }
  let dx = 0, dy = 0, dz = 0, hx = 0, hz = 0;
  for (let i = 0; i < 6; i++) {
    const [wx, wz, a0, wl, st, sm] = OCEAN_WAVES[i], k = 6.283185307179586 / wl, a = a0 * as;
    const ph = k * (wx * x + wz * z) - Math.sqrt(9.81 * k) * sm * ss * time, s = Math.sin(ph), c = Math.cos(ph);
    dx += st * a * wx * c; dz += st * a * wz * c; dy += a * s; hx += k * a * wx * c; hz += k * a * wz * c;
  }
  const nL = Math.hypot(-hx, 1, -hz) || 1;
  return { height: waterLevel + dy, displacement: [dx, dy, dz], normal: [-hx / nL, 1 / nL, -hz / nL] };
}
export const sampleOceanHeight = (x, z, t = 0, ws = 8, wl = 0, opts = null) => sampleOceanState(x, z, t, ws, wl, opts).height;
