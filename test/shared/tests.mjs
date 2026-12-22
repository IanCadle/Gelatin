// Each test is engine neutral: it describes a scene, then checks pixels or state. Returns { ok, why, ...numbers }.
import { SLOW, Unsupported, W, H, C, Cam, box, sphere, quad, floor, image, isRed, isGreen, isBlue, gpu, raf } from './lib.mjs';
import { summarize } from '../../bench/stats.mjs';
import { helmet, runner, robot } from './models.mjs';

const V = (eye, target = [0, 0, 0], o = {}) => new Cam({ eye, target, ...o });
const O = (id, mesh, color, o = {}) => ({ id, mesh, ...o, mat: { color, ...o.mat } });
const yaw = (a) => [0, Math.sin(a / 2), 0, Math.cos(a / 2)];
const flat = { sun: 0, ambient: 1.5, shadows: false };
const shadowEnv = { sunDir: [-.6, .8, 0], sun: 4, ambient: .3 };
const dark = { sun: 0, ambient: 0, bg: [0, 0, 0] };
const go = async (E, spec, cam) => { await E.scene(spec); E.cam(cam); return E.shot(6); };
const near = (a, b, t) => Math.abs(a - b) <= t;
const px = (s, c, p, r) => { const q = c.project(p); return s.at(q[0], q[1], r); };
const lum = (s, c, p, r) => { const q = c.project(p); return s.lum(q[0], q[1], r); };
const ratio = (s, c, a, b) => +(lum(s, c, a) / lum(s, c, b)).toFixed(2);
const noise = (n) => image(n, n, (x, y) => { const v = ((x ^ y) & 1) * 255; return [v, v, v, 255]; });
const mid = (s) => s.at(W / 2, H / 2);
let seed = 1; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

const quadFloor = () => { const q = quad(30, 30, 40), P = q.P.slice(); for (let i = 0; i < P.length; i += 3) { P[i + 2] = -P[i + 1]; P[i + 1] = 0; } return { P, N: q.N.map((_, i) => +(i % 3 === 1)), U: q.U, I: q.I }; };
const subdivBox = (n) => {
  const P = [], N = [], U = [], I = [], f = box();
  for (let k = 0; k < 6; k++) {
    const v = (i) => f.P.slice((k * 4 + i) * 3, (k * 4 + i) * 3 + 3), a = v(0), b = v(1), d = v(3), nn = f.N.slice(k * 12, k * 12 + 3), o = P.length / 3;
    for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) { for (let q = 0; q < 3; q++) P.push(a[q] + (b[q] - a[q]) * i / n + (d[q] - a[q]) * j / n); N.push(...nn); U.push(i / n, j / n); }
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const p = o + j * (n + 1) + i, q = p + n + 1; I.push(p, p + 1, q + 1, p, q + 1, q); }
  }
  return { P, N, U, I };
};
async function fields(E, pick) {
  if (!E.fields) throw new Unsupported('checks the gelatin field compiler');
  const wrong = await E.fields(pick); return { ok: !wrong.length, why: wrong.length ? `${wrong.length} wrong. ${wrong.join(' | ')}` : 'same numbers as the processor version' };
}
async function reset(E, spec) { if (E.name === 'three') { E.s.clear(); E.by.clear(); } await E.scene(spec); }

// Box at (0,4,0); the sun slants toward +x, so its shadow is centred near x=3.
async function shadow(E, o, eye, target, fov = 45) {
  const c = V(eye, target, { fov }), m = o.meshlet ? subdivBox(24) : box();
  const s = await go(E, { env: shadowEnv, objects: [O('f', floor(), C.white, { pos: [0, -.1, 0] }), O('b', m, C.red, { pos: [0, 4, 0], scale: [2, 1, 2], ...o })] }, c);
  const r = ratio(s, c, [3, 0, 0], [5, 0, 1.6]), p = c.project([0, 4, 0]);
  return { ok: r < .6, why: `shadow/lit brightness ${r} (caster at pixel ${p[0] | 0},${p[1] | 0})` };
}
async function lamp(E, l) {
  const c = V([0, 9, 9]), s = await go(E, { env: { sun: 0, ambient: .15, bg: [.02, .02, .02] }, lights: [l], objects: [O('f', floor(), C.white, { pos: [0, -.1, 0] }), O('b', box(1, .2, 1), C.red, { pos: [0, 2, 0] })] }, c);
  const r = ratio(s, c, [0, 0, .75], [0, 0, 1.6]); return { ok: r < .6, why: `floor under the box / lit floor ${r}` };
}
async function manyLights(E, n) {
  const L = [], c = V([0, 30, .01]);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) L.push({ pos: [(i - (n - 1) / 2) * 1.4, .6, (j - (n - 1) / 2) * 1.4], power: 1.5, range: 1.6, color: [1, .1, .1] });
  const s = await go(E, { env: dark, lights: L, objects: [O('f', quadFloor(), C.white)] }, c);
  const on = L.filter((l) => px(s, c, [l.pos[0], 0, l.pos[2]], 1)[0] > 40).length;
  return { ok: on === L.length, why: `${on} of ${L.length} lamps light the floor` };
}
// Cost of one live edit in a 300 object textured scene. Must stay under 16 ms, and the picture must be right.
async function edit(E, fn, check, extra = []) {
  const t = noise(256), g = sphere(.3, 32, 24), os = [...extra], ms = [], cpuMs = []; let how;
  for (let i = 0; i < 300; i++) os.push(O('o' + i, g, [1, 1, 1], { pos: [i % 20 - 10, (i / 20 | 0) - 7, -6], mat: i < 8 ? { map: t } : {} }));
  await E.scene({ env: flat, objects: os }); E.cam(V([0, 0, 14])); await E.shot(4);
  for (let i = 0; i < (SLOW ? 2 : 10); i++) {
    const a = performance.now();
    how = await fn(i);
    const c = performance.now() - a;
    E.draw();
    await E.device().queue.onSubmittedWorkDone();
    ms.push(performance.now() - a);
    cpuMs.push(c);
  }
  const s = await E.shot(3), right = check(s), st = summarize(ms), cst = summarize(cpuMs), m = st.median;
  return {
    ok: right && (SLOW || m < 16),
    ms: +m.toFixed(2),
    iqr: +st.iqr.toFixed(2),
    p95: +st.p95.toFixed(2),
    p99: +st.p99.toFixed(2),
    cpuMs: +cst.median.toFixed(2),
    why: `${SLOW ? 'picture checked, speed not judged' : `median ${m.toFixed(2)} ms (IQR ${st.iqr.toFixed(2)}, p95 ${st.p95.toFixed(2)}) per edit`} (${how})${right ? '' : ', WRONG PICTURE'}`,
  };
}
// Continuous timed-window throughput measurement in TDR-safe bounded chunks (no every-4th-frame drain bubble).
async function perf(E, minFrames, fn, { minMs = SLOW ? 0 : 2000, chunkMs = 180, maxChunkFrames = 512 } = {}) {
  const q = E.device().queue;
  for (const end = performance.now() + (SLOW ? 0 : 1000); performance.now() < end;) { fn?.(0); E.draw(); await q.onSubmittedWorkDone(); } // until the card has raised its clock
  await q.onSubmittedWorkDone();
  // Quick 2-frame probe to choose a TDR-safe chunk size (~chunkMs per submit drain).
  const p0 = performance.now();
  for (let i = 0; i < 2; i++) { fn?.(i); E.draw(); }
  await q.onSubmittedWorkDone();
  const probeMs = Math.max(0.05, (performance.now() - p0) / 2);
  let chunkFrames = Math.max(1, Math.min(maxChunkFrames, Math.floor(chunkMs / probeMs)));
  if (probeMs > 80) chunkFrames = Math.min(chunkFrames, 4);

  const cpuSamples = [];
  let totalFrames = 0, totalWallMs = 0, chunks = 0;
  while (totalFrames < minFrames || totalWallMs < minMs) {
    const t0 = performance.now();
    for (let i = 0; i < chunkFrames; i++) {
      const a = performance.now();
      fn?.(totalFrames + i);
      E.draw();
      cpuSamples.push(performance.now() - a);
    }
    await q.onSubmittedWorkDone();
    totalWallMs += Math.max(0.001, performance.now() - t0);
    totalFrames += chunkFrames;
    chunks++;
    if (totalFrames >= 60000) break;
  }
  const ms = totalWallMs / totalFrames;
  const cpuSt = summarize(cpuSamples);
  return {
    ok: true,
    info: true,
    frames: totalFrames,
    chunks,
    elapsedMs: +totalWallMs.toFixed(1),
    ms: +ms.toFixed(3),
    cpu: +cpuSt.mean.toFixed(3),
    cpuMedian: +cpuSt.median.toFixed(3),
    cpuIqr: +cpuSt.iqr.toFixed(3),
    cpuP95: +cpuSt.p95.toFixed(3),
    cpuP99: +cpuSt.p99.toFixed(3),
    why: `${ms.toFixed(3)} ms/frame (${totalFrames} frames in ${(totalWallMs / 1000).toFixed(2)}s), JS ${cpuSt.mean.toFixed(3)} ms (p95 ${cpuSt.p95.toFixed(3)})`,
  };
}
// Silhouette of a glTF model: what changes against the same view without it.
async function model(E, url, o, cam) {
  await E.glb(url, { ...o, empty: true }); E.cam(cam); const a = await E.shot(8); await E.glb(url, o); E.cam(cam); const b = await E.shot(8); let l = W, r = 0, t = H, d = 0, n = 0;
  b.count((R, G, B, x, y) => { const i = (y * W + x) * 4; if (Math.max(Math.abs(R - a.d[i]), Math.abs(G - a.d[i + 1]), Math.abs(B - a.d[i + 2])) > 16) { n++; l = Math.min(l, x); r = Math.max(r, x); t = Math.min(t, y); d = Math.max(d, y); } });
  return { n, w: r - l + 1, h: d - t + 1 };
}

export const tests = {
  // ---------- basics ----------
  async projection(E) {
    const pts = [[-2, 1, 0], [2, 1, -3], [0, -1, 2], [1.5, -.8, 1]], c = V([1, 2, 8]);
    const s = await go(E, { env: flat, objects: pts.map((p, i) => O('p' + i, sphere(.12, 16, 12), C.red, { pos: p })) }, c), n = pts.filter((p) => isRed(...px(s, c, p, 1))).length;
    return { ok: n === 4, why: `${n}/4 balls found where the maths says` };
  },
  async light_direction(E) {
    const c = V([0, 0, 5]), s = await go(E, { env: { sunDir: [1, 0, .3], sun: 4, ambient: .2, shadows: false }, objects: [O('b', sphere(1), C.white)] }, c), r = lum(s, c, [.8, 0, .6]), l = lum(s, c, [-.8, 0, .6]);
    return { ok: r > l * 1.6, why: `lit side ${r}, dark side ${l}` };
  },
  async negative_scale(E) {
    const c = V([0, 1, 6]), s = await go(E, { env: { sunDir: [.4, .5, 1], sun: 4, ambient: .2, shadows: false }, objects: [O('a', box(), C.white, { pos: [-1.2, 0, 0] }), O('b', box(), C.white, { pos: [1.2, 0, 0], scale: [-1, 1, 1] })] }, c);
    const a = lum(s, c, [-1.2, 0, .5]), b = lum(s, c, [1.2, 0, .5]); return { ok: near(a, b, 12), why: `front face ${a}, mirrored copy ${b}` };
  },
  async nonuniform_scale_normals(E) { // squashed ball: the point above centre faces the light more than the centre does
    const c = V([0, 0, 8]), s = await go(E, { env: { sunDir: [0, 1, 1], sun: 4, ambient: .1, shadows: false }, objects: [O('a', sphere(1, 96, 64), C.white, { scale: [1, .25, 1] })] }, c);
    const a = lum(s, c, [0, .25 * Math.sin(.3), Math.cos(.3)], 1), b = lum(s, c, [0, 0, 1], 1); return { ok: a > b * 1.05, why: `upper point ${a}, centre ${b}` };
  },
  async depth_far(E) { // two walls 0.5 m apart seen from 2 km, near plane 0.1
    const c = V([0, 0, 2000], [0, 0, 0], { fov: 2, far: 5000 }), s = await go(E, { env: flat, objects: [O('back', quad(40, 40), C.red), O('front', quad(40, 40), C.green, { pos: [0, 0, .5] })] }, c), bad = s.count(isRed), good = s.count(isGreen);
    return { ok: good > 1000 && bad < good * .002, why: `wrong pixels ${bad}, right ${good}` };
  },
  async far_from_origin(E) { // 100 km out, camera sliding smoothly (intensity-weighted red centroid avoids D3D12 4x MSAA binary-threshold 1 px aliasing even at o=0)
    const o = 1e5, xs = []; await E.scene({ env: flat, objects: [O('a', box(), C.red, { pos: [o, 0, 0] })] });
    for (let i = 0; i < 12; i++) { const d = i * .004; E.cam(V([o + d, 0, 5], [o + d, 0, 0])); const s = await E.shot(1); let m = 0, n = 0; s.count((r, g, b, x) => { const w = Math.max(0, r - Math.max(g, b)); if (w > 0) { m += x * w; n += w; } }); xs.push(m / n); }
    const st = xs.slice(1).map((v, i) => v - xs[i]), j = Math.max(...st) - Math.min(...st); return { ok: j < .8, why: `step jitter ${j.toFixed(2)} px` };
  },
  async orthographic(E) {
    await E.scene({ env: dark, objects: [O('a', sphere(1), [0, 0, 0], { mat: { emissive: [1, 0, 0] } })] }); E.cam(V([0, 0, 10], [0, 0, 0], { ortho: 6, far: 50 }));
    const w = async (z) => { E.move('a', { pos: [0, 0, z] }); return (await E.shot(3)).count(isRed); }, a = await w(-4), b = await w(4);
    return { ok: a > 500 && near(a, b, a * .02), why: `area far ${a}, near ${b} (must match)` };
  },
  // Half a pixel up, so that it does not lie between two rows and colour both by half.
  async lines(E) { await E.scene({ env: flat, objects: [] }); E.cam(V([0, 0, 5])); await E.prim('line', { points: [[-1, .006, 0], [1, .006, 0]], color: [1, 0, 0] }); const n = (await E.shot(4)).count(isRed); return { ok: n > 100, why: `${n} line pixels` }; },

  // ---------- shadows ----------
  shadow_in_view: (E) => shadow(E, {}, [0, 7, 12], [2, 0, 0]),
  shadow_caster_off_screen: (E) => shadow(E, {}, [4, 4, 7], [5.2, 0, 0], 20),
  shadow_meshlet_in_view: (E) => shadow(E, { meshlet: true }, [0, 7, 12], [2, 0, 0]),
  shadow_meshlet_caster_off_screen: (E) => shadow(E, { meshlet: true }, [4, 4, 7], [5.2, 0, 0], 20),
  async shadow_follows_moving_object(E) { // scene is small when loaded, then the caster walks 12 m away
    const c = V([12, 7, 12], [14, 0, 0]); await E.scene({ env: shadowEnv, objects: [O('f', floor(60), C.white, { pos: [0, -.1, 0], cast: false }), O('b', box(2, 1, 2), C.red, { pos: [0, 1, 0] })] }); E.cam(c); await E.shot(3); E.move('b', { pos: [12, 4, 0] });
    const s = await E.shot(4), r = ratio(s, c, [15, 0, 0], [17, 0, 1.6]); return { ok: r < .6, why: `shadow/lit brightness ${r}` };
  },
  async colour_survives_adding_an_object(E) {
    await E.scene({ env: flat, objects: [O('a', sphere(1), C.red)] }); E.cam(V([0, 0, 6])); await E.shot(2); E.color('a', C.green); await E.add(O('n', sphere(.2), C.blue, { pos: [2, 0, 0] })); const s = await E.shot(3);
    return { ok: isGreen(...mid(s)), why: `ball painted green, then another object added: ball is ${isGreen(...mid(s)) ? 'green' : 'back to its old colour'}` };
  },
  async shadow_onto_meshlet(E) {
    const c = V([0, 7, 12], [2, 0, 0]), s = await go(E, { env: shadowEnv, objects: [O('f', quadFloor(), C.white, { meshlet: true }), O('b', box(2, 1, 2), C.red, { pos: [0, 4, 0] })] }, c), r = ratio(s, c, [3, 0, 0], [3, 0, 5]);
    return { ok: r < .6, why: `shadow/lit brightness ${r}` };
  },
  async shadow_small_scene(E) { // 10 cm box: bias that is too large detaches the shadow
    const c = V([.3, .4, .6], [0, 0, 0], { near: .01 }), s = await go(E, { env: { ...shadowEnv, shadowRange: .6 }, objects: [O('f', floor(2), C.white, { pos: [0, -.1, 0] }), O('b', box(.1, .1, .1), C.red, { pos: [0, .05, 0] })] }, c), r = ratio(s, c, [.064, 0, 0], [0, 0, .2]);
    return { ok: r < .7, why: `brightness beside the contact edge ${r}` };
  },
  shadow_spot_light: (E) => lamp(E, { spot: .7, dir: [0, -1, 0], pos: [0, 5, 0], power: 400, shadow: true }),
  shadow_point_light: (E) => lamp(E, { pos: [0, 5, 0], power: 300, shadow: true }),

  // ---------- lights ----------
  async light_falloff(E) {
    const f = async (d) => { await reset(E, { env: dark, lights: [{ pos: [0, 0, d], power: 4, range: 100 }], objects: [O('w', quad(8, 8), C.grey)] }); E.cam(V([0, 0, 12])); return (await E.shot(6)).lum(W / 2, H / 2); }, a = await f(1), b = await f(2);
    return { ok: a > b && b > 4, why: `tone mapped brightness at 1 m ${a}, at 2 m ${b}` };
  },
  lights_64: (E) => manyLights(E, 8),
  lights_256: (E) => manyLights(E, 16),
  async hdri_white_furnace(E) { // a white rough ball in a uniform world must vanish
    const d = new Float32Array(64 * 32 * 4).fill(.5); for (let i = 3; i < d.length; i += 4) d[i] = 1;
    const s = await go(E, { env: { ...dark, shadows: false, hdri: { data: d, width: 64, height: 32 } }, objects: [O('b', sphere(1), [1, 1, 1], { mat: { rough: 1 } })] }, V([0, 0, 5])), a = s.lum(W / 2, H / 2), b = s.lum(30, 30);
    return { ok: near(a, b, b * .08), why: `ball ${a}, background ${b}` };
  },

  // ---------- materials and textures ----------
  async texture_orientation(E) {
    const t = image(64, 64, (x, y) => y < 32 ? (x < 32 ? [255, 0, 0, 255] : [0, 255, 0, 255]) : (x < 32 ? [0, 0, 255, 255] : [255, 255, 255, 255])), c = V([0, 0, 4]), s = await go(E, { env: flat, objects: [O('q', quad(2, 2), [1, 1, 1], { mat: { map: t } })] }, c);
    const up = isRed(...px(s, c, [-.5, .5, 0])), dn = isRed(...px(s, c, [-.5, -.5, 0])); return { ok: up || dn, why: `first image row is drawn at ${up ? 'v=1 (top)' : dn ? 'v=0 (bottom)' : 'neither edge'}` };
  },
  async texture_2048_sharp(E) { // 2 px stripes in a 2048 px image, seen at about one texel per pixel
    const t = image(2048, 2048, (x) => (x >> 1 & 1) ? [255, 255, 255, 255] : [0, 0, 0, 255]), s = await go(E, { env: flat, objects: [O('q', quad(2, 2), [1, 1, 1], { mat: { map: t } })] }, V([0, 0, 1], [0, 0, 0], { fov: 10 })); let hi = 0, lo = 255;
    for (let x = 200; x < 440; x++) { const v = s.lum(x, H / 2, 0); hi = Math.max(hi, v); lo = Math.min(lo, v); } return { ok: hi - lo > 90, why: `stripe contrast ${(hi - lo).toFixed(0)} of 255` };
  },
  async texture_from_url(E) {
    const k = new OffscreenCanvas(64, 64), x = k.getContext('2d'); x.fillStyle = '#f00'; x.fillRect(0, 0, 64, 64); const url = URL.createObjectURL(await k.convertToBlob());
    const s = await go(E, { env: flat, objects: [O('q', quad(2, 2), [1, 1, 1], { mat: { map: { url } } })] }, V([0, 0, 4])); return { ok: isRed(...mid(s)), why: `centre ${mid(s)}` };
  },
  async texture_missing_is_reported(E) {
    const w = console.warn, r = console.error; let threw = '', log = ''; console.warn = console.error = (...a) => { log += a.join(' '); };
    try { await go(E, { env: flat, objects: [O('q', quad(2, 2), [1, 1, 1], { mat: { map: { url: '/nope.png' } } })] }, V([0, 0, 4])); } catch (e) { threw = String(e.message ?? e.type ?? e); } console.warn = w; console.error = r;
    return { ok: !!(threw || log), why: threw ? `rejected: ${threw.slice(0, 80)}` : log ? `logged: ${log.slice(0, 80)}` : 'silent: no throw, no log' };
  },
  async normal_map(E) {
    const m = (v) => ({ mat: { normalMap: image(16, 16, () => v) } }), c = V([0, 0, 5]), s = await go(E, { env: { sunDir: [1, 0, .4], sun: 4, ambient: .1, shadows: false }, objects: [O('a', quad(), C.white, { pos: [-1.5, 0, 0], ...m([128, 128, 255, 255]) }), O('b', quad(), C.white, m([218, 128, 218, 255])), O('d', quad(), C.white, { pos: [1.5, 0, 0], ...m([38, 128, 218, 255]) })] }, c);
    const [a, b, d] = [-1.5, 0, 1.5].map((x) => lum(s, c, [x, 0, 0])); return { ok: b > a * 1.1 && a > d * 1.1, why: `tilted to the light ${b}, flat ${a}, tilted away ${d}` };
  },
  async normal_map_green(E) { // green above 128 tilts up, the OpenGL and glTF convention
    const m = (v) => ({ mat: { normalMap: image(16, 16, () => v) } }), c = V([0, 0, 5]), s = await go(E, { env: { sunDir: [0, 1, .4], sun: 4, ambient: .1, shadows: false }, objects: [O('b', quad(), C.white, { pos: [-1, 0, 0], ...m([128, 218, 218, 255]) }), O('d', quad(), C.white, { pos: [1, 0, 0], ...m([128, 38, 218, 255]) })] }, c), b = lum(s, c, [-1, 0, 0]), d = lum(s, c, [1, 0, 0]);
    return { ok: b > d * 1.3, why: `tilted up to the light ${b}, tilted down ${d}` };
  },
  async normal_map_mirrored_uv(E) { // mirrored UVs are how most characters are unwrapped; green must still mean up
    const q = quad(), M = { ...q, U: q.U.map((u, i) => i & 1 ? u : 1 - u) }, m = (v) => ({ mat: { normalMap: image(16, 16, () => v) } }), c = V([0, 0, 5]), s = await go(E, { env: { sunDir: [0, 1, .4], sun: 4, ambient: .1, shadows: false }, objects: [O('b', M, C.white, { pos: [-1, 0, 0], ...m([128, 218, 218, 255]) }), O('d', M, C.white, { pos: [1, 0, 0], ...m([128, 38, 218, 255]) })] }, c), b = lum(s, c, [-1, 0, 0]), d = lum(s, c, [1, 0, 0]);
    return { ok: b > d * 1.3, why: `tilted up to the light ${b}, tilted down ${d}` };
  },
  async emissive(E) { const s = await go(E, { env: dark, objects: [O('a', sphere(1), [0, 0, 0], { mat: { emissive: [1, 0, 0] } })] }, V([0, 0, 5])); return { ok: isRed(...mid(s)), why: `centre ${mid(s)} with every light off` }; },
  async alpha_cutout(E) {
    const t = image(64, 64, (x) => [255, 255, 255, x < 32 ? 255 : 0]), c = V([0, 0, 4]), s = await go(E, { env: flat, objects: [O('back', quad(4, 4), C.green, { pos: [0, 0, -1] }), O('q', quad(2, 2), C.red, { mat: { map: t, alphaCutoff: .5 } })] }, c), a = px(s, c, [-.5, 0, 0]), b = px(s, c, [.5, 0, 0]);
    return { ok: isRed(...a) && isGreen(...b), why: `solid half ${a}, cut half ${b}` };
  },
  async alpha_blend(E) { const s = await go(E, { env: flat, objects: [O('back', quad(4, 4), C.green, { pos: [0, 0, -1] }), O('q', quad(1, 1), C.red, { mat: { opacity: .5 } })] }, V([0, 0, 4])), m = mid(s); return { ok: m[0] > 60 && m[1] > 40, why: `half red over green reads ${m}` }; },
  async glass(E) { const s = await go(E, { env: flat, objects: [O('back', quad(4, 4), C.green, { pos: [0, 0, -1] }), O('q', quad(1, 1), [1, 1, 1], { mat: { glass: true } })] }, V([0, 0, 4])), m = mid(s); return { ok: isGreen(...m), why: `green wall through clear glass reads ${m}` }; },
  async frosted_glass(E) {
    const chk = image(128, 128, (x, y) => ((((x >> 3) ^ (y >> 3)) & 1) ? [245, 245, 245, 255] : [12, 12, 12, 255]));
    const c = V([0, 0, 4]), s = await go(E, { env: flat, objects: [
      O('back', quad(6, 4), [1, 1, 1], { pos: [0, 0, -1], mat: { map: chk } }),
      O('clear', quad(1.4, 1.4), [1, 1, 1], { pos: [-.95, 0, .2], mat: { glass: true, rough: 0, ior: 1.5, thickness: .25 } }),
      O('frost', quad(1.4, 1.4), [1, 1, 1], { pos: [.95, 0, .2], mat: { glass: true, rough: .6, ior: 1.5, thickness: .25 } }),
    ] }, c);
    const spread = (p) => { const q = c.project(p); let lo = 255, hi = 0; for (let dy = -24; dy <= 24; dy += 4) for (let dx = -24; dx <= 24; dx += 4) { const l = s.lum(q[0] + dx, q[1] + dy, 0); if (l < lo) lo = l; if (l > hi) hi = l; } return +(hi - lo).toFixed(1); };
    const a = spread([-.95, 0, .2]), b = spread([.95, 0, .2]);
    return { ok: a > 70 && b < a * .55, why: `checker contrast through clear (r=0) ${a}, frosted (r=0.6) ${b}` };
  },
  async glass_maps(E) {
    const chk = image(128, 128, (x, y) => ((((x >> 3) ^ (y >> 3)) & 1) ? [245, 245, 245, 255] : [12, 12, 12, 255]));
    const rMap = image(64, 64, (x) => [255, x < 32 ? 0 : 178, 0, 255]);
    const c = V([0, 0, 4]), s = await go(E, { env: flat, objects: [
      O('back', quad(6, 4), [1, 1, 1], { pos: [0, 0, -1], mat: { map: chk } }),
      O('pane', quad(2.6, 1.4), [1, 1, 1], { pos: [0, 0, .2], mat: { glass: true, rough: 1, ior: 1.5, thickness: .25, roughMap: rMap } }),
    ] }, c);
    const spread = (p) => { const q = c.project(p); let lo = 255, hi = 0; for (let dy = -20; dy <= 20; dy += 4) for (let dx = -20; dx <= 20; dx += 4) { const l = s.lum(q[0] + dx, q[1] + dy, 0); if (l < lo) lo = l; if (l > hi) hi = l; } return +(hi - lo).toFixed(1); };
    const clearHalf = spread([-.65, 0, .2]), frostHalf = spread([.65, 0, .2]);
    const nUp = image(16, 16, () => [128, 174, 238, 255]), nDn = image(16, 16, () => [128, 82, 238, 255]);
    const sn = await go(E, { env: { sunDir: [0, .65, .76], sun: 12, ambient: .02, bg: [0, 0, 0], shadows: false }, objects: [
      O('back', quad(6, 4), [0, 0, 0], { pos: [0, 0, -1] }),
      O('up', quad(1.2, 1.2), [1, 1, 1], { pos: [-.9, 0, .2], mat: { glass: true, rough: .14, ior: 1.5, thickness: .1, normalMap: nUp } }),
      O('dn', quad(1.2, 1.2), [1, 1, 1], { pos: [.9, 0, .2], mat: { glass: true, rough: .14, ior: 1.5, thickness: .1, normalMap: nDn } }),
    ] }, c);
    const lu = lum(sn, c, [-.9, 0, .2]), ld = lum(sn, c, [.9, 0, .2]);
    const split = image(64, 64, (x) => (x < 32 ? [230, 15, 15, 255] : [15, 15, 230, 255]));
    const nR = image(16, 16, () => [228, 128, 190, 255]), nL = image(16, 16, () => [28, 128, 190, 255]);
    const sr1 = await go(E, { env: flat, objects: [O('back', quad(6, 4), [1, 1, 1], { pos: [0, 0, -1], mat: { map: split } }), O('p', quad(1.2, 1.2), [1, 1, 1], { pos: [0, 0, .2], mat: { glass: true, rough: 0, ior: 1.5, thickness: .3, normalMap: nR } })] }, c);
    const sr2 = await go(E, { env: flat, objects: [O('back', quad(6, 4), [1, 1, 1], { pos: [0, 0, -1], mat: { map: split } }), O('p', quad(1.2, 1.2), [1, 1, 1], { pos: [0, 0, .2], mat: { glass: true, rough: 0, ior: 1.5, thickness: .3, normalMap: nL } })] }, c);
    const c1 = mid(sr1), c2 = mid(sr2);
    return { ok: clearHalf > 70 && frostHalf < clearHalf * .55 && lu > ld * 1.4 && isRed(...c1) && isBlue(...c2), why: `roughMap ${clearHalf} vs ${frostHalf}; normalMap refl ${lu} vs ${ld}; refr R=${c1} L=${c2}` };
  },
  async double_sided(E) {
    const c = V([0, 0, 5]), s = await go(E, { env: { sunDir: [0, 0, 1], sun: 4, ambient: .2, shadows: false }, objects: [O('a', quad(), C.white, { pos: [-1, 0, 0], quat: yaw(Math.PI), mat: { doubleSided: true } }), O('c', quad(), C.white, {}), O('b', quad(), C.red, { pos: [1.2, 0, 0], quat: yaw(Math.PI) })] }, c);
    const a = lum(s, c, [-1, 0, 0]), f = lum(s, c, [0, 0, 0]), b = isRed(...px(s, c, [1.2, 0, 0])); return { ok: near(a, f, 15) && !b, why: `back of double sided quad ${a}, front of a normal quad ${f}; single sided back ${b ? 'VISIBLE' : 'culled'}` };
  },

  // ---------- changing a live scene ----------
  async move(E) { await E.scene({ env: flat, objects: [O('a', sphere(.5), C.red), O('b', sphere(.5), C.blue, { pos: [2, 0, 0] })] }); const c = V([0, 0, 8]); E.cam(c); await E.shot(3); E.move('a', { pos: [-2, 1, 0] }); const s = await E.shot(3), r = [isRed(...px(s, c, [-2, 1, 0])), !isRed(...mid(s)), isBlue(...px(s, c, [2, 0, 0]))]; return { ok: r.every(Boolean), why: `moved ${r[0]}, old place empty ${r[1]}, other object untouched ${r[2]}` }; },
  async move_by_id(E) { await E.scene({ env: flat, objects: [O('a', sphere(.5), C.red)] }); const c = V([0, 0, 8]); E.cam(c); await E.shot(2); const r = E.moveById('a', { pos: [2, 0, 0] }), s = await E.shot(3), ok = isRed(...px(s, c, [2, 0, 0])); return { ok, why: `moved ${ok}, call returned ${r}` }; },
  async change_colour(E) { await E.scene({ env: flat, objects: [O('a', sphere(1), C.red), O('b', sphere(.4), C.red, { pos: [2, 0, 0] })] }); const c = V([0, 0, 6]); E.cam(c); await E.shot(2); E.color('a', C.green); const s = await E.shot(3); return { ok: isGreen(...mid(s)) && isRed(...px(s, c, [2, 0, 0])), why: `changed ball ${mid(s)}, other ball ${px(s, c, [2, 0, 0])}` }; },
  add_object_cost: (E) => edit(E, (i) => E.add(O('n' + i, sphere(.5), C.red, { pos: [0, 0, 3] })), (s) => isRed(...mid(s))),
  remove_object_cost: (E) => edit(E, (i) => E.remove('o' + i), () => true),
  hide_object_cost: (E) => edit(E, (i) => E.visible('o' + i, false), () => true),
  change_texture_cost: (E) => edit(E, (i) => E.setMap('t', image(256, 256, () => i % 2 ? [255, 0, 0, 255] : [0, 255, 0, 255])), (s) => isRed(...mid(s)), [O('t', quad(2, 2), [1, 1, 1], { pos: [0, 0, 4], mat: { map: image(256, 256, () => [0, 0, 255, 255]) } })]),
  deform_mesh_cost: (E) => edit(E, (i) => E.setMesh('t', quad(1 + i * .2, 1, 40)), () => true, [O('t', quad(1, 1, 40), C.red, { pos: [0, 0, 4] })]),
  async spawn_despawn_leak(E) {
    await E.scene({ env: flat, objects: [O('a', sphere(1), C.red)] }); E.cam(V([0, 0, 6])); await E.shot(4);
    const cyc = async (k) => { for (let i = 0; i < k; i++) { await E.add(O('x', sphere(.3, 24, 16), C.blue, { pos: [1, 0, 0] })); await E.frames(1); await E.remove('x'); await E.frames(1); } return [gpu.live.size, gpu.bytes]; }, [first, more] = SLOW ? [3, 6] : [10, 40], a = await cyc(first), b = await cyc(more);
    return { ok: b[0] - a[0] < 10 && b[1] - a[1] < 2e6, why: `${more} more add/remove cycles left ${b[0] - a[0]} GPU objects, ${((b[1] - a[1]) / 1e6).toFixed(1)} MB` };
  },
  async nan_transform_contained(E) {
    await E.scene({ env: flat, objects: [O('a', sphere(1), C.red), O('b', sphere(.3), C.blue, { pos: [2, 0, 0] })] }); E.cam(V([0, 0, 6])); await E.shot(2); let t = ''; try { E.move('b', { pos: [NaN, 0, 0] }); } catch (e) { t = e.message; }
    const s = await E.shot(6), ok = isRed(...mid(s)); return { ok, why: (t ? `rejected: ${t.slice(0, 60)}; ` : 'accepted silently; ') + `rest of the scene ${ok ? 'still drawn' : 'GONE'}` };
  },

  // ---------- picking ----------
  async pick(E) { const c = V([0, 0, 8]), pos = { a: [-2, 0, 0], b: [0, 1, 0], d: [2, 0, 0] }, r = []; await E.scene({ env: flat, objects: Object.entries(pos).map(([k, p]) => O(k, sphere(.5), C.red, { pos: p })) }); E.cam(c); await E.shot(3); for (const [k, p] of Object.entries(pos)) r.push([k, await E.pick(...c.project(p).slice(0, 2))]); r.push([null, await E.pick(5, 5)]); return { ok: r.every(([a, b]) => a === b), why: r.map((x) => `${x[0]}=${x[1]}`).join(' ') }; },
  async pick_after_move(E) { const c = V([0, 0, 8]); await E.scene({ env: flat, objects: [O('a', sphere(.5), C.red), O('b', sphere(.5), C.red, { pos: [2, 0, 0] })] }); E.cam(c); await E.shot(3); E.move('a', { pos: [-2, 0, 0] }); await E.shot(3); const p = await E.pick(...c.project([-2, 0, 0]).slice(0, 2)), q = await E.pick(W / 2, H / 2); return { ok: p === 'a' && q === null, why: `new place ${p}, old place ${q}` }; },
  async pick_concurrent(E) { const c = V([0, 0, 8]); await E.scene({ env: flat, objects: ['a', 'b', 'd'].map((k, i) => O(k, sphere(.5), C.red, { pos: [i * 2 - 2, 0, 0] })) }); E.cam(c); await E.shot(3); const r = await Promise.all([0, 1, 2].map((i) => E.pick(...c.project([i * 2 - 2, 0, 0]).slice(0, 2)).catch((e) => 'ERR ' + e.message.slice(0, 60)))); return { ok: r.join() === 'a,b,d', why: r.join(' | ') }; },
  async pick_meshlet(E) { await E.scene({ env: flat, objects: [O('m', sphere(1, 96, 64), C.red, { meshlet: true })] }); E.cam(V([0, 0, 8])); await E.shot(6); const p = await E.pick(W / 2, H / 2); return { ok: p !== null, why: `got ${p}` }; },

  // ---------- views and lifetime ----------
  async resize(E) {
    await E.scene({ env: flat, objects: [O('a', sphere(1), C.red)] }); E.cam(V([0, 0, 6])); await E.shot(2); await E.resize(400, 400); await E.frames(4); E.draw();
    const cv = E.canvas(), x = new OffscreenCanvas(400, 400).getContext('2d'); x.drawImage(cv, 0, 0, 400, 400); const d = x.getImageData(0, 0, 400, 400).data; let l = 400, r = 0, t = 400, b = 0;
    for (let i = 0; i < d.length; i += 4) if (isRed(d[i], d[i + 1], d[i + 2])) { const X = i / 4 % 400, Y = i / 1600 | 0; l = Math.min(l, X); r = Math.max(r, X); t = Math.min(t, Y); b = Math.max(b, Y); }
    return { ok: cv.width === 400 && cv.height === 400 && near(r - l, b - t, 3), why: `canvas ${cv.width}x${cv.height}, ball ${r - l}x${b - t}` };
  },
  async two_views(E) { await E.scene({ env: flat, objects: [O('a', sphere(1), C.red), O('b', sphere(1), C.blue, { pos: [0, 0, -6] })] }); E.cam(V([0, 0, 6])); await E.shot(2); E.viewport(V([0, 0, -12], [0, 0, -6]), 0, 0, 200, 120); const s = await E.shot(3); return { ok: isRed(...mid(s)) && isBlue(...s.at(100, 60)), why: `main view ${mid(s)}, inset ${s.at(100, 60)}` }; },
  async render_to_texture(E) { await E.scene({ env: flat, objects: [O('tv', quad(3, 2), C.white), O('b', sphere(1), C.red, { pos: [0, 0, 50] })] }); E.cam(V([0, 0, 5])); await E.renderTarget('tv', V([0, 0, 54], [0, 0, 50])); const s = await E.shot(4); return { ok: isRed(...mid(s)), why: `screen centre ${mid(s)}` }; },
  async two_instances(E, make) {
    const st = document.createElement('div'); st.style.cssText = 'width:640px;height:360px'; document.body.append(st); await E.scene({ env: flat, objects: [O('a', sphere(1), C.red)] }); E.cam(V([0, 0, 5])); const F = await make(st); await F.scene({ env: flat, objects: [O('a', sphere(1), C.blue)] }); F.cam(V([0, 0, 5]));
    const a = mid(await E.shot(3)), b = mid(await F.shot(3)); await F.dispose(); const c = mid(await E.shot(3)); return { ok: isRed(...a) && isBlue(...b) && isRed(...c), why: `A ${a}, B ${b}, A after B is disposed ${c}` };
  },
  async dispose_frees_gpu(E) { E.device(); await E.scene({ env: flat, objects: [O('a', sphere(1), C.red, { mat: { map: noise(512) } })] }); E.cam(V([0, 0, 5])); await E.shot(3); const n = gpu.bytes; await E.dispose(); await new Promise((r) => setTimeout(r, 300)); return { ok: gpu.bytes < n * .1, why: `${(n / 1e6).toFixed(0)} MB before, ${(gpu.bytes / 1e6).toFixed(0)} MB after` }; },
  async remount_20_times(E, make, stage) {
    await E.dispose(); stage.replaceChildren();
    const n = SLOW ? 4 : 20; for (let i = 0; i < n; i++) { const F = await make(stage); await F.scene({ env: flat, objects: [O('a', sphere(1), C.red)] }); F.cam(V([0, 0, 5])); const s = await F.shot(2); if (!isRed(...mid(s))) return { ok: false, why: `broke at mount ${i + 1}` }; await F.dispose(); stage.replaceChildren(); }
    return { ok: !gpu.errors.length, why: `${n} mounts, ${(gpu.bytes / 1e6).toFixed(0)} MB left` };
  },
  async device_lost(E) {
    await E.scene({ env: flat, objects: [O('a', sphere(1), C.red)] }); E.cam(V([0, 0, 5])); await E.shot(3); const heard = [], w = console.error, q = console.warn; console.error = console.warn = (...a) => heard.push(a.join(' ').slice(0, 90));
    if (E.loseDevice) E.loseDevice(); else E.device().destroy(); await new Promise((r) => setTimeout(r, SLOW ? 6000 : 1500)); let s, err = ''; try { s = await Promise.race([E.shot(3), new Promise((_, r) => setTimeout(() => r(new Error('hangs')), 3000))]); } catch (e) { err = e.message.slice(0, 80); } console.error = w; console.warn = q;
    const ok = !!s && isRed(...mid(s)); return { ok, why: ok ? 'recovered by itself' : `no picture; ${err || 'draw returns normally'}; page was told: ${heard[0] ?? 'nothing'}` };
  },

  // ---------- assets ----------
  glb_helmet: async (E) => { const m = await model(E, await helmet(), {}, V([0, 0, 3.2])); return { ok: m.n > 35000, ...m, why: `${m.n} model pixels, ${m.w}x${m.h}` }; },
  glb_skinned_clip: async (E) => { const m = await model(E, await runner(), { clip: 'Run', time: .3 }, V([0, 1, -4], [0, .9, 0])); return { ok: m.n > 3000 && m.w < m.h * .8, ...m, why: `silhouette ${m.w}x${m.h}: ${m.w < m.h * .8 ? 'running' : 'stuck in the T-pose'}` }; },
  glb_skinned_rest_pose: async (E) => { const m = await model(E, await robot(), {}, V([0, 2.5, 9], [0, 2.2, 0])); return { ok: m.w < m.h, ...m, why: `silhouette ${m.w}x${m.h}: arms ${m.w < m.h ? 'down, as in the file' : 'spread and detached'}` }; },

  // ---------- temporal ----------
  async taa_moving_object(E, make, stage) {
    await E.dispose(); stage.replaceChildren(); const c = V([0, 0, 8]), A = await make(stage, { taa: true }); await A.scene({ env: dark, objects: [O('a', sphere(.6), [0, 0, 0], { pos: [-3, 0, 0], mat: { emissive: [1, 0, 0] } })] }); A.cam(c); await A.shot(16);
    for (let i = 0; i < 24; i++) { A.move('a', { pos: [-3 + i * .2, 0, 0] }); A.draw(); await raf(); } const s = await A.shot(0), x = c.project([1.6, 0, 0]), n = s.count((r, g, b, X, Y) => Math.hypot(X - x[0], Y - x[1]) > 40 && isRed(r, g, b)); return { ok: n < 40, why: `${n} ghost pixels around a moving ball` };
  },
  async taa_still_is_stable(E, make, stage) { await E.dispose(); stage.replaceChildren(); const A = await make(stage, { taa: true }); await A.scene({ env: flat, objects: [O('a', box(3, .02, .02), C.red, { quat: [0, 0, Math.sin(.05), Math.cos(.05)] })] }); A.cam(V([0, 0, 8])); const a = await A.shot(40), b = await A.shot(1), d = a.diff(b, 12); return { ok: d < 20, why: `${d} pixels still flicker after 40 still frames` }; },
  async long_run_stable(E) {
    await E.scene({ env: shadowEnv, objects: [O('f', floor(20), C.white, { pos: [0, -.1, 0] }), O('a', box(), C.red, { pos: [0, .5, 0] })] }); E.cam(V([0, 2, 8])); const a = await E.shot(10), n = gpu.live.size, frames = SLOW ? 60 : 1500;
    for (let i = 0; i < frames; i++) { E.draw(); if (i % 10 === 0) await raf(); } const d = a.diff(await E.shot(3), 10), m = gpu.live.size - n; return { ok: d < 50 && m < 20, why: `${frames} frames: ${d} pixels drifted, ${m} extra GPU objects` };
  },

  // ---------- meshlets ----------
  async meshlet_matches_mesh(E) { const mk = (m) => ({ env: { sunDir: [.5, .7, .6], sun: 4, ambient: .3, shadows: false }, objects: [O('a', sphere(1, 256, 160), C.white, { meshlet: m, mat: { rough: .5 } })] }), c = V([0, 1, 5]); await E.scene(mk(false)); E.cam(c); const a = await E.shot(6); await reset(E, mk(true)); E.cam(c); const d = a.diff(await E.shot(8), 20); return { ok: d < 60, why: `${d} pixels differ from the normal mesh` }; },
  async meshlet_900_small_objects(E) { // 900 copies of a 12 triangle box
    const copies = []; for (let i = 0; i < 900; i++) copies.push([i % 36 - 17.5, (i / 36 | 0) - 12, 0]); const c = V([0, 0, 34]), s = await go(E, { env: flat, objects: [O('b', box(.6, .6, .6), C.red, { meshlet: true, copies })] }, c), n = copies.filter((p) => isRed(...px(s, c, p, 1))).length;
    return { ok: n === 900, why: `${n} of 900 boxes drawn` };
  },
  async meshlet_flat_shaded_far(E) { // a ball whose triangles share no vertices, small on screen: it must not lose pixels
    const b = sphere(1, 160, 100), P = [], N = [], U = []; for (let i = 0; i < b.I.length; i++) { const v = b.I[i]; P.push(...b.P.slice(v * 3, v * 3 + 3)); U.push(0, 0); } for (let i = 0; i < P.length; i += 9) { const u = [P[i + 3] - P[i], P[i + 4] - P[i + 1], P[i + 5] - P[i + 2]], w = [P[i + 6] - P[i], P[i + 7] - P[i + 1], P[i + 8] - P[i + 2]], n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...n) || 1; for (let k = 0; k < 3; k++) N.push(n[0] / l, n[1] / l, n[2] / l); }
    const F = { P, N, U, I: P.slice(0, P.length / 3).map((_, i) => i) }, mk = (m) => ({ env: flat, objects: [O('a', F, C.red, { meshlet: m })] }), c = V([0, 0, 30]); await E.scene(mk(false)); E.cam(c); const n = (await E.shot(6)).count(isRed); await reset(E, mk(true)); E.cam(c); const m = (await E.shot(8)).count(isRed);
    return { ok: m > n * .95, why: `${n} pixels as a normal mesh, ${m} as meshlets` };
  },
  async meshlet_hard_edges_and_uv(E) { const t = image(256, 256, (x, y) => (x >> 5 ^ y >> 5) & 1 ? [255, 255, 255, 255] : [30, 60, 200, 255]), b = subdivBox(40), mk = (m) => ({ env: { sunDir: [.3, .9, .5], sun: 4, ambient: .3, shadows: false }, objects: [O('a', b, [1, 1, 1], { meshlet: m, mat: { map: t } })] }), c = V([2.2, 1.8, 2.6]); await E.scene(mk(false)); E.cam(c); const a = await E.shot(6); await reset(E, mk(true)); E.cam(c); const d = a.diff(await E.shot(8), 24); return { ok: d < 250, why: `${d} pixels differ from the normal mesh` }; },
  async meshlet_occlusion_still(E) { const mk = (h) => ({ env: flat, objects: [O('wall', box(3, 3, .2), C.red, { pos: [0, 0, 2] }), ...[-2.2, 0, 2.2].map((x, i) => O('m' + i, sphere(1, 128, 96), C.green, { pos: [x, 0, 0], meshlet: true, hiz: h }))] }), c = V([0, .5, 9]); await E.scene(mk(false)); E.cam(c); const a = await E.shot(8); await reset(E, mk(true)); E.cam(c); const d = a.diff(await E.shot(8)); return { ok: d < 10, why: `${d} pixels change when occlusion culling is on` }; },

  // ---------- gelatin only ----------
  /** The first things a page does: a computed colour on the screen, a pick, a picture file. */
  async smoke(E) {
    if (!E.smoke) throw new Unsupported('checks the gelatin viewer'); await E.dispose(); document.getElementById('stage').replaceChildren();
    const { left, right, pick, report, png } = await E.smoke(), [w, h] = png;
    return { ok: isRed(...left) && isGreen(...right) && pick.hit && pick.objectId === 'box' && report.canvasBlack === false && w === W && h === H, why: `left ${left}, right ${right}, picked ${pick.objectId}, canvasBlack ${report.canvasBlack}, PNG ${w}x${h}` };
  },
  /** Every function that a field may use compiles and gives the numbers of the processor version. */
  field_functions: (E) => fields(E, (name) => name !== 'tag'),
  field_tag_with_line_breaks: (E) => fields(E, (name) => name === 'tag'),

  // ---------- speed: only with --perf, and only on a graphics card ----------
  async perf_one_ball(E) { await E.scene({ objects: [O('a', sphere(1), C.red)] }); E.cam(V([0, 0, 5])); await E.frames(10); return perf(E, 300); },
  async perf_1000_moving(E) { const g = box(.4, .4, .4), os = []; for (let i = 0; i < 1000; i++) os.push(O('o' + i, g, [rnd(), rnd(), rnd()], { pos: [i % 40 - 20, 0, (i / 40 | 0) - 12] })); await E.scene({ objects: [O('f', floor(60), C.white, { pos: [0, -2, 0] }), ...os] }); E.cam(V([0, 20, 30])); await E.frames(10); return perf(E, 120, (f) => { for (let i = 0; i < 1000; i++) E.move('o' + i, { pos: [i % 40 - 20, Math.sin(f * .1 + i), (i / 40 | 0) - 12] }); }); },
  async perf_10000_moving(E) { // P-23: 10,000 moving objects
    const g = box(.35, .35, .35), os = [];
    for (let i = 0; i < 10000; i++) os.push(O('o' + i, g, [rnd(), rnd(), rnd()], { pos: [i % 100 - 50, 0, (i / 100 | 0) - 50] }));
    await E.scene({ objects: [O('f', floor(140), C.white, { pos: [0, -2, 0] }), ...os] }); E.cam(V([0, 48, 72])); await E.frames(6);
    return perf(E, 60, (f) => { for (let i = 0; i < 10000; i++) E.move('o' + i, { pos: [i % 100 - 50, Math.sin(f * .1 + i * .37), (i / 100 | 0) - 50] }); });
  },
  async perf_256_lights(E) { await manyLights(E, 16); return perf(E, 200); },
  // P-16: Time from mount to first finished GPU frame — NO `await raf()` phase jitter!
  async perf_first_frame(E, make, stage) {
    await E.dispose(); stage.replaceChildren();
    const t = performance.now();
    const F = await make(stage);
    await F.scene({ objects: [O('f', floor(), C.white, { pos: [0, -.1, 0] }), O('a', sphere(1), C.red, { pos: [0, 1, 0] })] });
    F.cam(V([0, 3, 8]));
    await F.firstFrame();
    const ms = performance.now() - t;
    return { ok: true, info: true, ms: +ms.toFixed(2), why: `${ms.toFixed(2)} ms from mount to first finished frame (no rAF jitter)` };
  },
  // P-27: Moving object under TAA on a high-contrast textured background (fixes black-bg blind spot of taa_moving_object).
  async perf_taa_moving_textured(E, make, stage) {
    await E.dispose(); stage.replaceChildren();
    const checker = image(256, 256, (x, y) => ((x >> 4) ^ (y >> 4)) & 1 ? [210, 215, 225, 255] : [45, 58, 78, 255]);
    const c = V([0, 0, 8]), A = await make(stage, { taa: true });
    // Capture reference textured background without the moving sphere
    await A.scene({ env: flat, objects: [O('bg', quad(14, 9), [1, 1, 1], { pos: [0, 0, -2], mat: { map: checker } })] });
    A.cam(c); const bgRef = await A.shot(12);
    await reset(A, { env: flat, objects: [O('bg', quad(14, 9), [1, 1, 1], { pos: [0, 0, -2], mat: { map: checker } }), O('a', sphere(.6), [0, 0, 0], { pos: [-3, 0, 0], mat: { emissive: [1, 0, 0] } })] });
    A.cam(c); await A.shot(12);
    for (let i = 0; i < 24; i++) { A.move('a', { pos: [-3 + i * .2, 0, 0] }); A.draw(); await raf(); }
    const s = await A.shot(0), x = c.project([1.6, 0, 0]);
    const ghostPixels = s.count((r, g, b, X, Y) => {
      if (Math.hypot(X - x[0], Y - x[1]) <= 42) return false;
      const o = (Y * W + X) * 4;
      return Math.max(Math.abs(r - bgRef.d[o]), Math.abs(g - bgRef.d[o + 1]), Math.abs(b - bgRef.d[o + 2])) > 24;
    });
    const timing = await perf(A, 120, (f) => { A.move('a', { pos: [-3 + ((f % 48) * .125), 0, 0] }); });
    return { ...timing, ghostPixels, why: `${timing.ms.toFixed(3)} ms/frame, ${ghostPixels} ghost pixels on textured background` };
  },
};
