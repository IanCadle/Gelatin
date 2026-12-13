// @gelatin/engine/viewer/software: draws a scene on the processor, for Node, tests, agents and browsers without a GPU.
// It uses the surface, sky, water and glass formulas of the other backends. What it leaves out is listed in BACKEND_SUPPORT.
import { AOV_MODES, clamp, linearToSrgb, MATERIAL_KEYS, normalizeEnvironment, srgbToLinear, stablePickId, vec3 } from '../core/index.mjs';
import { OCEAN_WAVES } from '../gpu/shaders.mjs';
import { OrbitCameraController } from './camera.mjs';
import { aovName, asScene, FallbackRenderer, isMirrored, isSolid, isTwoSided, normalMatrix, openTexture, readObject, readScatter, warnScene } from './fallback.mjs';
import { createLight, toneMap } from './software-light.mjs';

// What a vertex carries: clip position (4), world position (3), normal (3), uv (2), uv of the image (2), curvature, cavity, thickness, colour (4).
const STRIDE = 21, IMAGE_U = 12, CURVATURE = 14, CAVITY = 15, THICKNESS = 16, COLOR = 17;
const LINEAR = /* @__PURE__ */ Float32Array.from({ length: 256 }, (_, i) => srgbToLinear(i / 255));
const WHITE = [1, 1, 1, 1];

// --- images ---

const IMAGES = /* @__PURE__ */ new Map(); // ponytail: images stay until the page closes; give each renderer its own list if pages come to load many

/** The pixels of an item's colour image, or null when it has none or they are still loading. `loading` collects what to wait for. */
function imageOf(scene, item, loading) {
  const source = openTexture('software', scene, item);
  if (!source) return null;
  const { width, height, srgb } = source;
  if (source.rgba) return { rgba: source.rgba, width, height, srgb };
  if (!IMAGES.has(source.key)) {
    const image = { srgb };
    IMAGES.set(source.key, image);
    const read = (bitmap) => {
      const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(bitmap.width, bitmap.height) : document.createElement('canvas');
      Object.assign(canvas, { width: bitmap.width, height: bitmap.height });
      const context = canvas.getContext('2d', { willReadFrequently: true });
      context.drawImage(bitmap, 0, 0);
      Object.assign(image, { rgba: context.getImageData(0, 0, canvas.width, canvas.height).data, width: canvas.width, height: canvas.height });
    };
    const failed = (error) => source.fail(error?.message ?? String(error));
    if (source.bitmap) try { read(source.bitmap); } catch (error) { failed(error); }
    else if (typeof createImageBitmap === 'undefined') source.fail('only a browser can decode it; pass { rgba, width, height }');
    else image.loading = source.load().then(read).catch(failed);
  }
  const image = IMAGES.get(source.key);
  if (image.loading) loading?.push(image.loading);
  return image.rgba ? image : null;
}

const wrapped = (v, size, mode) => {
  const t = mode === 1 ? clamp(v, 0, 1) : mode === 2 ? 1 - Math.abs(v - 2 * Math.floor(v / 2) - 1) : v - Math.floor(v);
  return Math.min(size - 1, Math.floor(t * size));
};

// ponytail: nearest pixel, so a small textured object sparkles; average over the footprint if that is ever noticed
function sample(image, m, u, v, out) {
  const at = (wrapped(v, image.height, m.wrapT) * image.width + wrapped(u, image.width, m.wrapS)) * 4, d = image.rgba;
  for (let i = 0; i < 3; i++) out[i] = image.srgb ? LINEAR[d[at + i]] : d[at + i] / 255;
  out[3] = d[at + 3] / 255;
}

// --- vertices ---

/** Everything that moves one copy of a mesh to the screen. `copy` is an instance of a scatter layer, or null. */
function placeVertices(item, copy, env, cam, time) {
  const { mesh } = item.entry, { positions: pos, normals: nrm, uvs, uvs1, attributes: attr, colors } = mesh, m = copy?.matrix ?? item.matrix, look = item.material;
  const count = Math.floor(pos.length / 3), out = new Float64Array((count + 4) * STRIDE); // four more for a triangle cut by the near plane
  const n = normalMatrix(m), vp = cam.viewProjGL, channels = colors ? Math.round(colors.length / count) : 0, imageUvs = look.baseColorTexture?.texCoord === 1 ? uvs1 : uvs;
  const c = Math.cos(look.uvRotation), s = Math.sin(look.uvRotation), [wx, wz] = env.windDir, sea = item.layer === 'water';
  const beat = time * Math.max(look.windFreq, 0.4) * (0.65 + 0.055 * env.windSpeed), gust = clamp(env.windSpeed * 0.11, 0.15, 2.5);
  const seed = copy ? copy.seed : (item.pickId & 1023) / 1024, windy = copy ? Math.max(look.wind, 0.14 * copy.bend) : look.wind;
  for (let i = 0, o = 0; i < count; i++, o += STRIDE) {
    const px = pos[i * 3], py = pos[i * 3 + 1], pz = pos[i * 3 + 2];
    let x = m[0] * px + m[4] * py + m[8] * pz + m[12], y = m[1] * px + m[5] * py + m[9] * pz + m[13], z = m[2] * px + m[6] * py + m[10] * pz + m[14];
    const ax = nrm ? nrm[i * 3] : 0, ay = nrm ? nrm[i * 3 + 1] : 1, az = nrm ? nrm[i * 3 + 2] : 0;
    let nx = n[0] * ax + n[3] * ay + n[6] * az, ny = n[1] * ax + n[4] * ay + n[7] * az, nz = n[2] * ax + n[5] * ay + n[8] * az;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    let curvature = attr ? attr[i * 4] : 0;
    const bends = (attr ? attr[i * 4 + 2] : 0), weight = (copy ? Math.max(bends, copy.bend * clamp(py * 0.25, 0, 1)) : bends) * windy;
    if (sea) {
      const ws = clamp(env.windSpeed / 8, 0.15, 2.2), high = ws ** 0.85 * (1 - clampStep(140, 420, Math.hypot(x - cam.eye[0], z - cam.eye[2])) * 0.72), x0 = x, z0 = z;
      let hx = 0, hz = 0;
      curvature = 0;
      for (const [dx, dz, size, wavelength, steep, speed] of OCEAN_WAVES) {
        const k = 2 * Math.PI / wavelength, a = size * high, f = k * (dx * x0 + dz * z0) - Math.sqrt(9.81 * k) * speed * (0.7 + 0.3 * ws) * time, sin = Math.sin(f), cos = Math.cos(f);
        x += steep * a * dx * cos; y += a * sin; z += steep * a * dz * cos; hx += k * a * dx * cos; hz += k * a * dz * cos;
        curvature += Math.max(sin, 0) * steep;
      }
      const l = Math.hypot(hx, 1, hz);
      nx = -hx / l; ny = 1 / l; nz = -hz / l;
    } else if (weight > 1e-5) {
      const phase = (x * wx + z * wz) * 0.22 + seed * 2 * Math.PI, g = Math.sin(beat * 1.15 + phase) * 0.65 + Math.sin(beat * 2.45 + phase * 1.9 + y * 0.5) * 0.35;
      const across = Math.sin(beat * 5.7 + x * 2.3 + z * 1.7 + seed * 13) * 0.18, push = weight * gust;
      x += (wx * (g + 0.22) - wz * across) * push; y -= Math.abs(g) * weight * 0.12 * gust; z += (wz * (g + 0.22) + wx * across) * push;
    }
    for (let k = 0; k < 4; k++) out[o + k] = vp[k] * x + vp[4 + k] * y + vp[8 + k] * z + vp[12 + k];
    out[o + 4] = x; out[o + 5] = y; out[o + 6] = z; out[o + 7] = nx; out[o + 8] = ny; out[o + 9] = nz;
    if (uvs) { out[o + 10] = uvs[i * 2]; out[o + 11] = uvs[i * 2 + 1]; }
    if (imageUvs) {
      const u = imageUvs[i * 2] * look.uvScale[0], v = imageUvs[i * 2 + 1] * look.uvScale[1];
      out[o + IMAGE_U] = u * c + v * s + look.uvOffset[0];
      out[o + IMAGE_U + 1] = v * c - u * s + look.uvOffset[1];
    }
    out[o + CURVATURE] = curvature; out[o + CAVITY] = attr ? attr[i * 4 + 1] : 1; out[o + THICKNESS] = attr ? attr[i * 4 + 3] : 1;
    for (let k = 0; k < 4; k++) out[o + COLOR + k] = k < channels && !copy ? colors[i * channels + k] : 1;
  }
  return { data: out, count };
}
const clampStep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

/** The parts of a triangle in front of the camera, as a list of vertex numbers, three for each triangle. New corners go behind the mesh's own. */
function cutNear({ data, count }, corners) {
  const depth = corners.map((v) => data[v * STRIDE + 2] + data[v * STRIDE + 3]);
  if (depth.every((d) => d >= 0)) return corners;
  const kept = [];
  for (let i = 0, extra = count; i < 3; i++) {
    const a = corners[i], b = corners[(i + 1) % 3], da = depth[i], db = depth[(i + 1) % 3];
    if (da >= 0) kept.push(a);
    if (da >= 0 === db >= 0) continue;
    const t = da / (da - db);
    for (let k = 0; k < STRIDE; k++) data[extra * STRIDE + k] = data[a * STRIDE + k] + (data[b * STRIDE + k] - data[a * STRIDE + k]) * t;
    kept.push(extra++);
  }
  return kept.length === 4 ? [kept[0], kept[1], kept[2], kept[0], kept[2], kept[3]] : kept;
}

// --- drawing ---

/** A camera state as the renderers use it, from a controller, a { eye, target } description, or nothing (then the scene is framed). */
function cameraState(scene, camera, aspect) {
  if (camera?.viewProjGL && camera.view && camera.eye) return camera;
  if (camera?.getCameraState) return camera.getCameraState(aspect);
  const controller = new OrbitCameraController({ ...camera, aspect });
  if (!camera) controller.frameBounds(scene, 1.3, { aspect });
  return controller.getCameraState(aspect);
}

function idColor(pickId, out) {
  const s = Math.imul((Math.imul(pickId, 2654435761) + 17) >>> 0, 747796405) + 2891336453 >>> 0;
  const w = Math.imul(((s >>> ((s >>> 28) + 4)) ^ s) >>> 0, 277803737) >>> 0, h = ((w >>> 22) ^ w) >>> 0;
  for (let i = 0; i < 3; i++) out[i] = 0.18 + 0.82 * ((h >>> (8 * i)) & 255) / 255;
}

/** The picture to show in place of the finished one; `c` is in 0..1, ready for the screen. */
function ingredient(mode, albedo, nx, ny, nz, rough, curvature, ao, distance, pickId, c) {
  if (mode === AOV_MODES.albedo) for (let i = 0; i < 3; i++) c[i] = linearToSrgb(clamp(albedo[i], 0, 1));
  else if (mode === AOV_MODES.normal) { c[0] = nx * 0.5 + 0.5; c[1] = ny * 0.5 + 0.5; c[2] = nz * 0.5 + 0.5; }
  else if (mode === AOV_MODES.curvature) { const k = clamp(curvature * 2.2, 0, 1); c[0] = 0.18 + 0.82 * k; c[1] = 0.2 + 0.42 * k; c[2] = 0.24 - 0.1 * k; }
  else if (mode === AOV_MODES.pickId) idColor(pickId, c);
  else c.fill(mode === AOV_MODES.roughness ? rough : mode === AOV_MODES.cavity ? ao : clamp(1 - Math.log2(1 + 0.18 * distance) * 0.14, 0, 1));
}

/**
 * Draw a scene. The same scene, camera and time always give the same picture, on every computer.
 * Returns { width, height, rgba, depth, pickIds, normals, idMap, camera, stats }; `depth` is metres in front of the camera.
 */
export function renderSoftware(input, camera = null, opts = {}) {
  const started = performance.now(), scene = asScene(input), aov = aovName(opts.aov ?? 'beauty') ?? 'beauty', mode = AOV_MODES[aov], time = opts.time ?? 0;
  const width = Math.max(1, Math.floor(opts.width ?? 320)), height = Math.max(1, Math.floor(opts.height ?? 240)), pixels = width * height;
  const cam = cameraState(scene, camera, width / height), own = normalizeEnvironment(scene.environment), env = opts.environment ? normalizeEnvironment(opts.environment, own) : own;
  if (mode === 0) warnScene('software', scene);

  const picture = new Float32Array(pixels * 3), depth = new Float32Array(pixels).fill(cam.far), pickIds = Object.assign(new Uint32Array(pixels), { width, height }), normals = new Float32Array(pixels * 3), idMap = new Map();
  const stats = { width, height, aov, trianglesSubmitted: 0, trianglesCulled: 0, trianglesRasterized: 0, pixelsShaded: 0, renderTimeMs: 0 };
  const light = createLight(env, cam, time), v = cam.view, right = [v[0], v[4], v[8]], up = [v[1], v[5], v[9]], [ex, ey, ez] = cam.eye, c = [0, 0, 0];

  if (mode === 0) {
    const tall = Math.tan(cam.fovY / 2), wide = tall * cam.aspect;
    for (let y = 0, o = 0; y < height; y++) for (let x = 0; x < width; x++, o += 3) {
      const a = (2 * (x + 0.5) / width - 1) * wide, b = (1 - 2 * (y + 0.5) / height) * tall;
      light.sky(right[0] * a + up[0] * b - v[2], right[1] * a + up[1] * b - v[6], right[2] * a + up[2] * b - v[10], true, c);
      picture[o] = c[0]; picture[o + 1] = c[1]; picture[o + 2] = c[2];
    }
  } else {
    const back = mode === AOV_MODES.depth ? [0, 0, 0] : mode === AOV_MODES.pickId ? [0.03, 0.04, 0.06] : mode === AOV_MODES.albedo ? [0.151, 0.172, 0.205] : [0.02, 0.025, 0.035];
    for (let i = 0; i < picture.length; i++) picture[i] = back[i % 3];
  }

  const items = [];
  (scene.objects ?? []).forEach((entry, i) => { if (entry?.mesh?.positions && entry.mesh.indices && entry.visible !== false) items.push(readObject(scene, entry, i)); });
  (scene.scatterLayers ?? []).forEach((entry, i) => { if (entry?.mesh && entry.visible !== false) items.push(...readScatter(scene, entry, i)); });
  for (const item of items) {
    if (!idMap.has(item.pickId)) idMap.set(item.pickId, { id: item.id, name: item.name, layer: item.layer, objectIndex: item.index });
    item.image = imageOf(scene, item, opts.loading);
  }

  const P = new Float64Array(STRIDE), texel = [1, 1, 1, 1], albedo = [0, 0, 0], glowing = [0, 0, 0];
  let backdrop = null, nearest = depth;
  const behind = (x, y, dx, dy, out) => {
    const o = (clamp(Math.floor(y + 0.5 - dy * height), 0, height - 1) * width + clamp(Math.floor(x + 0.5 + dx * width), 0, width - 1)) * 3;
    for (let i = 0; i < 3; i++) out[i] = backdrop[o + i];
  };

  /** The colour of one pixel goes into `c`. Returns how much it covers what is behind, or 0 for nothing at all. */
  const shade = (item, copy, kind, isBack, x, y, distance) => {
    const m = item.material, t = item.image ? (sample(item.image, m, P[IMAGE_U], P[IMAGE_U + 1], texel), texel) : WHITE, alpha = clamp(t[3] * m.opacity * P[COLOR + 3], 0, 1);
    if (m.alphaCutoff > 0.001 && alpha < m.alphaCutoff) return 0;
    const px = P[4], py = P[5], pz = P[6], l = Math.hypot(P[7], P[8], P[9]) || 1, flip = isBack && m.doubleSided ? -l : l, nx = P[7] / flip, ny = P[8] / flip, nz = P[9] / flip;
    const pixel = y * width + x, curvature = P[CURVATURE], cavity = clamp(P[CAVITY], 0.05, 1);
    if (distance < nearest[pixel]) {
      nearest[pixel] = distance;
      pickIds[pixel] = item.pickId;
      normals[pixel * 3] = nx; normals[pixel * 3 + 1] = ny; normals[pixel * 3 + 2] = nz;
    }
    stats.pixelsShaded++;
    for (let i = 0; i < 3; i++) albedo[i] = m.color[i] * t[i] * P[COLOR + i];
    if (kind === 'water') {
      if (mode === 0) light.water(px, py, pz, nx, ny, nz, m, curvature, c);
      else ingredient(mode, [0.03, 0.24, 0.34], nx, ny, nz, 0.06, 0, 1, distance, item.pickId, c);
      return 1;
    }
    if (kind === 'glass') {
      if (mode === 0) light.glass(px, py, pz, nx, ny, nz, m, albedo, P[THICKNESS], curvature, isBack, right, up, (dx, dy, out) => behind(x, y, dx, dy, out), c);
      else ingredient(mode, albedo, nx, ny, nz, m.roughness, curvature, P[CAVITY], distance, item.pickId, c);
      return 1;
    }
    let rough = clamp(m.roughness, 0.03, 0.98), metal = m.metallic, coat = m.clearcoat, ao;
    if (m.fieldGraph?.cpu) {
      const dx = ex - px, dy = ey - py, dz = ez - pz, far = Math.hypot(dx, dy, dz) || 1;
      const f = m.fieldGraph.cpu({
        pos: [px, py, pz], normal: [nx, ny, nz], uv: [P[10], P[11]], time, curvature, cavity: P[CAVITY], thickness: P[THICKNESS],
        viewDir: [dx / far, dy / far, dz / far], cameraPos: cam.eye, uniforms: m.uniforms,
      });
      for (let i = 0; i < 3; i++) { albedo[i] = Math.max(f.color[i], 0) * P[COLOR + i]; glowing[i] = Math.max(f.emissive[i], 0) * m.emissiveIntensity; }
      rough = clamp(f.roughness, 0.03, 0.98); metal = clamp(f.metallic, 0, 1); coat = clamp(f.clearcoat, 0, 1);
      ao = clamp(1 + (cavity - 1) * clamp(m.cavityDarken * 0.45, 0, 1), 0.08, 1);
    } else {
      const worn = clamp(curvature * 1.65, 0, 1) * m.edgeWear, dirt = 1 + (0.45 + 0.55 * cavity - 1) * clamp(m.cavityDarken * 0.55, 0, 0.85), seed = copy ? Math.max(copy.seed, 0.01) : 0;
      if (copy) { albedo[0] *= 0.86 + 0.26 * seed; albedo[1] *= 0.92 + 0.14 * seed; albedo[2] *= 0.84 + 0.1 * seed; }
      for (let i = 0; i < 3; i++) { albedo[i] = (albedo[i] + (m.edgeWearColor[i] - albedo[i]) * (worn > 0.002 ? worn * 0.72 : 0)) * dirt; glowing[i] = m.emissive[i]; }
      if (worn > 0.002) rough = clamp(rough + m.edgeWearRoughDelta * worn, 0.04, 0.98);
      ao = clamp(1 + (cavity - 1) * m.cavityDarken, 0.1, 1);
    }
    if (mode === 0) light.surface(px, py, pz, nx, ny, nz, m, albedo, rough, metal, coat, ao, glowing, c);
    else ingredient(mode, albedo, nx, ny, nz, rough, curvature, ao, distance, item.pickId, c);
    return kind === 'blend' ? alpha : 1;
  };

  /** Draw the front, the back or both sides of one copy of an item. */
  const draw = (item, copy, kind, sides) => {
    const { mesh } = item.entry, { indices } = mesh;
    if (mesh.topology && !mesh.topology.startsWith('triangle')) return; // lines and points have no area to fill
    const placed = placeVertices(item, copy, env, cam, time), { data } = placed, mirrored = isMirrored(copy?.matrix ?? item.matrix);
    const total = Math.floor((mesh.indexCount ?? indices.length) / 3);
    stats.trianglesSubmitted += total;
    for (let t = 0; t < total; t++) {
      const corners = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]], [i0, i1, i2] = corners.map((i) => i * STRIDE);
      const outside = (axis, sign) => sign * data[i0 + axis] > data[i0 + 3] && sign * data[i1 + axis] > data[i1 + 3] && sign * data[i2 + axis] > data[i2 + 3];
      if (!(Math.max(...corners) < placed.count) || outside(0, 1) || outside(0, -1) || outside(1, 1) || outside(1, -1) || outside(2, 1) || outside(2, -1)) { stats.trianglesCulled++; continue; }
      const parts = cutNear(placed, corners);
      for (let p = 0; p < parts.length; p += 3) fill(item, copy, kind, sides, data, parts[p] * STRIDE, parts[p + 1] * STRIDE, parts[p + 2] * STRIDE, mirrored);
    }
  };

  const fill = (item, copy, kind, sides, data, a, b, d, mirrored) => {
    const wa = 1 / Math.max(data[a + 3], 1e-6), xa = (data[a] * wa * 0.5 + 0.5) * width, ya = (0.5 - data[a + 1] * wa * 0.5) * height;
    let wb = 1 / Math.max(data[b + 3], 1e-6), xb = (data[b] * wb * 0.5 + 0.5) * width, yb = (0.5 - data[b + 1] * wb * 0.5) * height;
    let wd = 1 / Math.max(data[d + 3], 1e-6), xd = (data[d] * wd * 0.5 + 0.5) * width, yd = (0.5 - data[d + 1] * wd * 0.5) * height;
    // Twice the signed area. The screen's y points down, so a front face, counter-clockwise in the world, comes out negative.
    let area = (xb - xa) * (yd - ya) - (yb - ya) * (xd - xa);
    const isBack = (area > 0) !== mirrored;
    if (!(Math.abs(area) >= 1e-5) || sides === (isBack ? 'front' : 'back')) { stats.trianglesCulled++; return; }
    if (area > 0) { [b, d] = [d, b]; [wb, wd] = [wd, wb]; [xb, xd] = [xd, xb]; [yb, yd] = [yd, yb]; area = -area; }
    const x0 = Math.max(0, Math.floor(Math.min(xa, xb, xd))), x1 = Math.min(width - 1, Math.ceil(Math.max(xa, xb, xd)) - 1);
    const y0 = Math.max(0, Math.floor(Math.min(ya, yb, yd))), y1 = Math.min(height - 1, Math.ceil(Math.max(ya, yb, yd)) - 1);
    if (x0 > x1 || y0 > y1) { stats.trianglesCulled++; return; }
    stats.trianglesRasterized++;
    for (let y = y0; y <= y1; y++) {
      const sy = y + 0.5, ea = (xd - xb) * (sy - yb), eb = (xa - xd) * (sy - yd), ed = (xb - xa) * (sy - ya);
      for (let x = x0; x <= x1; x++) {
        const sx = x + 0.5, ka = ea - (yd - yb) * (sx - xb), kb = eb - (ya - yd) * (sx - xd), kd = ed - (yb - ya) * (sx - xa);
        if (ka > 0 || kb > 0 || kd > 0) continue;
        const qa = ka / area * wa, qb = kb / area * wb, qd = kd / area * wd, distance = 1 / Math.max(qa + qb + qd, 1e-6), pixel = y * width + x;
        if (distance < cam.near || distance >= depth[pixel]) continue;
        const fa = qa * distance, fb = qb * distance, fd = qd * distance;
        for (let k = 4; k < STRIDE; k++) P[k] = fa * data[a + k] + fb * data[b + k] + fd * data[d + k];
        const cover = shade(item, copy, kind, isBack, x, y, distance), o = pixel * 3;
        if (cover === 0) continue;
        for (let i = 0; i < 3; i++) picture[o + i] += (c[i] - picture[o + i]) * cover;
      }
    }
  };

  const drawItem = (item, kind, sides) => {
    const reach = item.maxDistance > 0 ? item.entry.mesh.bounds?.radius ?? 1 : 0;
    for (const copy of item.instances ?? [null]) {
      if (reach && vec3.dist([copy.matrix[12], copy.matrix[13], copy.matrix[14]], cam.eye) > item.maxDistance + Math.max(reach * Math.hypot(copy.matrix[0], copy.matrix[1], copy.matrix[2]), 0.25)) continue;
      draw(item, copy, kind, sides);
    }
  };
  const bothSides = (item) => (opts.backfaceCull === false || isTwoSided(item) ? 'both' : 'front');
  const away = ({ matrix: m }) => (m ? vec3.dist([m[12], m[13], m[14]], cam.eye) : 0), sorted = (layer) => items.filter((item) => item.layer === layer).sort((a, b) => away(b) - away(a));
  for (const item of items) if (isSolid(item)) drawItem(item, 'solid', bothSides(item));
  for (const item of items) if (item.layer === 'water') drawItem(item, 'water', 'both');
  // From here on things hide nothing behind them, so what is nearest is noted apart from what hides.
  nearest = depth.slice();
  const glass = sorted('glass');
  if (glass.length) backdrop = picture.slice();
  for (const item of glass) {
    if (mode === 0) drawItem(item, 'glass', 'back');
    drawItem(item, 'glass', 'front');
  }
  for (const item of sorted('wboit')) drawItem(item, 'blend', bothSides(item));

  const rgba = new Uint8ClampedArray(pixels * 4).fill(255);
  for (let i = 0; i < pixels; i++) {
    for (let k = 0; k < 3; k++) c[k] = picture[i * 3 + k];
    if (mode === 0) toneMap(c, Math.max(env.exposure, 0.05));
    for (let k = 0; k < 3; k++) rgba[i * 4 + k] = c[k] * 255;
  }
  stats.renderTimeMs = performance.now() - started;
  return { width, height, rgba, depth: nearest, pickIds, normals, idMap, camera: cam, stats };
}

// --- what is in the picture ---

/**
 * How much of a picture each object covers, from the ids renderSoftware() returns. `idMap` names them: its idMap, a scene, a list of
 * objects, or { pickId: name }. Objects that cover nothing are listed too, as occluded.
 */
export function analyzeCoverage(pickIds, idMap = null, opts = {}) {
  const total = pickIds?.length ?? 0, width = opts.width ?? pickIds?.width ?? 0, height = opts.height ?? (width ? Math.floor(total / width) : 0);
  const names = new Map(), list = Array.isArray(idMap) ? idMap : idMap?.objects;
  if (list) list.forEach((o, i) => { if (o) { const id = String(o.id ?? o.name ?? `obj_${i}`); names.set((o.pickId >>> 0) || stablePickId(id), id); } });
  else for (const [key, v] of idMap instanceof Map ? idMap : Object.entries(idMap ?? {})) names.set(Number(key) >>> 0, typeof v === 'string' ? v : v?.id ?? v?.name ?? `id_${key}`);

  const found = new Map();
  let background = 0;
  for (let i = 0; i < total; i++) {
    const pid = pickIds[i];
    if (pid === 0) { background++; continue; }
    let f = found.get(pid);
    if (!f) found.set(pid, (f = { pixels: 0, minX: Infinity, minY: Infinity, maxX: -1, maxY: -1 }));
    f.pixels++;
    if (!width) continue;
    const x = i % width, y = (i - x) / width;
    if (x < f.minX) f.minX = x;
    if (x > f.maxX) f.maxX = x;
    if (y < f.minY) f.minY = y;
    if (y > f.maxY) f.maxY = y;
  }

  const percentOf = (n) => (total > 0 ? Number((n / total * 100).toFixed(4)) : 0);
  const objects = [...new Set([...names.keys(), ...found.keys()])].map((pickId) => {
    const { pixels = 0, minX, minY, maxX, maxY } = found.get(pickId) ?? {}, percent = percentOf(pixels), box = pixels > 0 && width ? { minX, minY, maxX, maxY } : null;
    const clippedEdges = box ? ['left', 'right', 'top', 'bottom'].filter((_, i) => [minX === 0, maxX === width - 1, minY === 0, maxY === height - 1][i]) : [];
    return {
      id: names.get(pickId) ?? `pick_${pickId}`, pickId, pixels, percent, coverage: total > 0 ? pixels / total : 0,
      visible: pixels > 0, occluded: pixels === 0, tiny: pixels > 0 && percent < (opts.tinyThresholdPercent ?? 0.5),
      clipped: clippedEdges.length > 0, clippedEdges, bbox: box, bounds: box && { ...box, width: maxX - minX + 1, height: maxY - minY + 1 },
    };
  }).sort((a, b) => b.pixels - a.pixels || a.id.localeCompare(b.id));
  return {
    totalPixels: total, coveredPixels: total - background, backgroundPixels: background,
    sceneCoveragePercent: percentOf(total - background), backgroundPercent: total > 0 ? percentOf(background) : 100,
    objects, byId: Object.fromEntries(objects.map((o) => [o.id, o])),
  };
}

// --- in a page ---

/** Draws with renderSoftware() into a 2D canvas, at most `softwareMaxDim` pixels wide and high and then enlarged. */
export class SoftwareRenderer extends FallbackRenderer {
  constructor(canvas = null, opts = {}) {
    super('software', canvas?.getContext ? opts : canvas ?? opts);
    this.canvas = canvas?.getContext ? canvas : null;
    /** The last picture, as renderSoftware() returned it. */
    this.frame = null;
  }

  async init(canvas = null, opts = {}) {
    if (canvas?.getContext) this.canvas = canvas;
    Object.assign(this.opts, opts);
    this._context = this.canvas?.getContext('2d') ?? null;
    if (this.canvas && !this._context) throw new Error('This canvas cannot be drawn on with 2D commands.');
    this.resize(this.canvas?.width || 320, this.canvas?.height || 240);
    return this;
  }

  resize(width, height, dpr = 1) {
    super.resize(width, height, dpr);
    const scale = Math.min(1, (this.opts.softwareMaxDim ?? 480) / Math.max(this.width, this.height));
    this.renderWidth = Math.max(1, Math.round(this.width * scale));
    this.renderHeight = Math.max(1, Math.round(this.height * scale));
  }

  _changed(what, _target, patch) {
    if (what !== 'material' || patch?.baseColorTexture == null) return;
    // The same canvas may hold a new picture, so an image that is set again is read again.
    IMAGES.delete(openTexture('software', this.scene, { id: 'updateTexture', material: patch })?.key);
  }

  render(camera, time = 0) {
    if (this._disposed) return false;
    const loading = [];
    this.frame = renderSoftware(this.scene, camera, { width: this.renderWidth, height: this.renderHeight, aov: this.aovMode, environment: this.environment, time, loading });
    this._loading = loading;
    this._frameTimeMs = this.frame.stats.renderTimeMs;
    if (!this._context) return true;
    const picture = new ImageData(this.frame.rgba, this.renderWidth, this.renderHeight);
    if (this.renderWidth === this.width && this.renderHeight === this.height) { this._context.putImageData(picture, 0, 0); return true; }
    const small = (this._small ??= document.createElement('canvas'));
    if (small.width !== this.renderWidth) small.width = this.renderWidth;
    if (small.height !== this.renderHeight) small.height = this.renderHeight;
    small.getContext('2d').putImageData(picture, 0, 0);
    this._context.drawImage(small, 0, 0, this.width, this.height);
    return true;
  }

  /** Images are first asked for when a frame needs them, so draw once before waiting. */
  whenTexturesReady() { return Promise.all(this._loading ?? []).then(() => {}); }

  async pickAt(x, y) {
    const px = clamp(Math.floor(x || 0), 0, this.width - 1), py = clamp(Math.floor(y || 0), 0, this.height - 1), f = this.frame;
    if (!f) return this._hit(px, py);
    const sx = Math.min(f.width - 1, Math.floor((px + 0.5) / this.width * f.width)), sy = Math.min(f.height - 1, Math.floor((py + 0.5) / this.height * f.height)), i = sy * f.width + sx;
    const found = f.idMap.get(f.pickIds[i]);
    if (!found) return this._hit(px, py);
    const cam = f.camera, v = cam.view, tall = Math.tan(cam.fovY / 2), a = (2 * (sx + 0.5) / f.width - 1) * tall * cam.aspect, b = (1 - 2 * (sy + 0.5) / f.height) * tall, depth = f.depth[i];
    return this._hit(px, py, { ...found, pickId: f.pickIds[i], index: found.objectIndex }, {
      depth, normal: Array.from(f.normals.subarray(i * 3, i * 3 + 3)),
      worldPos: cam.eye.map((e, k) => e + depth * (v[k * 4] * a + v[k * 4 + 1] * b - v[k * 4 + 2])),
    });
  }

  getTelemetry() {
    const { trianglesRasterized = 0 } = this.frame?.stats ?? {};
    return { ...super.getTelemetry(), renderWidth: this.renderWidth, renderHeight: this.renderHeight, drawCalls: this.frame ? 1 : 0, triangles: trianglesRasterized, instances: this.frame?.idMap.size ?? 0 };
  }

  dispose() {
    this._disposed = true;
    this.frame = this._context = this._small = null;
  }
}

// viewer/index.mjs still imports these from here; they belong to core.
export {
  ENVIRONMENT_KEYS as KNOWN_ENV_KEYS, ENVIRONMENT_PRESETS, encodePNG, normalizeEnvironment, normalizeMaterial,
  resolveTextureLayer as resolveProceduralFallback,
} from '../core/index.mjs';
export const KNOWN_MATERIAL_KEYS = /* @__PURE__ */ new Set([...MATERIAL_KEYS, 'kind', 'height', 'hash', 'isDynamic', 'estimatedCost']);
