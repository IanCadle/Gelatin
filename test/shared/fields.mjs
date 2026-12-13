// One small field for every field function, with what it means in plain JavaScript. test/fields.test.mjs checks the
// processor version against the plain JavaScript; the shared test `field_functions` compiles every one of them for
// WebGPU and for WebGL 2 and checks that the graphics card gives the same numbers.
import { compileField } from '../../src/field/index.mjs';

const V = (p) => (typeof p === 'number' ? [p] : p), sum = (a) => a.reduce((s, v) => s + v, 0), len = (a) => Math.hypot(...a);
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi), mix = (a, b, t) => a + (b - a) * t, dot = (a, b) => sum(a.map((v, i) => v * b[i]));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** A function that works on each component: tried on a number and on vectors of two, three and four. */
const each = (f, js) => [(c) => {
  const { x, y, z } = c.pos, add = (v, k) => [...k].map((n) => v[n]).reduce((a, b) => a.add(b));
  return c.vec4(f(x, c), add(f(c.vec2(x, y), c), 'xy'), add(f(c.pos, c), 'xyz'), add(f(c.vec4(x, y, z, x.add(y)), c), 'xyzw'));
}, ([x, y, z]) => [[x], [x, y], [x, y, z], [x, y, z, x + y]].map((v) => sum(v.map((n) => js(n))))];
const bool = (f, js) => [(c) => c.select(f(c), 1, 0), (p) => (js(p) ? 1 : 0)];
const smooth = (a, b, k) => clamp(.5 + .5 * (b - a) / k, 0, 1), union = (a, b, k) => { const h = smooth(a, b, k); return mix(b, a, h) - k * h * (1 - h); };
const ball = (p, at, r) => len(p.map((v, i) => v - at[i])) - r, balls = (c) => [c.sdfSphere(c.pos, .8), c.sdfSphere(c.pos.sub([.5, 0, 0]), .6)];

/** name -> [field, the same in plain JavaScript or undefined for noise]. The argument is the position. */
export const FIELDS = {
  add: each((v) => v.add(.25), (n) => n + .25), sub: each((v) => v.sub(.25), (n) => n - .25), mul: each((v) => v.mul(3), (n) => n * 3),
  div: each((v) => v.div(3), (n) => n / 3), neg: each((v) => v.neg(), (n) => -n), mod: each((v) => v.mod(.7), (n) => n - .7 * Math.floor(n / .7)),
  pow: each((v, { pow }) => pow(v.abs().add(.1), 1.7), (n) => (Math.abs(n) + .1) ** 1.7),
  pow_whole: each((v) => v.pow(2).add(v.pow(3)).add(v.pow(5)), (n) => n ** 2 + n ** 3 + n ** 5),
  sqrt: each((v) => v.abs().sqrt(), (n) => Math.sqrt(Math.abs(n))), abs: each((v) => v.abs(), Math.abs),
  min: each((v) => v.min(.2), (n) => Math.min(n, .2)), max: each((v) => v.max(.2), (n) => Math.max(n, .2)),
  clamp: each((v, { clamp: f }) => f(v, -.5, .5), (n) => clamp(n, -.5, .5)), saturate: each((v) => v.saturate(), (n) => clamp(n, 0, 1)),
  mix: each((v, { mix: f }) => f(v, v.mul(3), .25), (n) => mix(n, n * 3, .25)),
  smoothstep: each((v, { smoothstep: f }) => f(-1, 1.5, v), (n) => { const t = clamp((n + 1) / 2.5, 0, 1); return t * t * (3 - 2 * t); }),
  step: each((v, { step: f }) => f(.1, v), (n) => (n >= .1 ? 1 : 0)), fract: each((v) => v.fract(), (n) => n - Math.floor(n)),
  floor: each((v) => v.floor(), Math.floor), ceil: each((v) => v.ceil(), Math.ceil), round: each((v) => v.round(), Math.round), sign: each((v) => v.sign(), Math.sign),
  sin: each((v) => v.sin(), Math.sin), cos: each((v) => v.cos(), Math.cos), tan: each((v) => v.mul(.4).tan(), (n) => Math.tan(n * .4)),
  asin: each((v) => v.mul(.2).asin(), (n) => Math.asin(n * .2)), acos: each((v) => v.mul(.2).acos(), (n) => Math.acos(n * .2)), atan: each((v) => v.atan(), Math.atan),
  atan2: each((v, { atan2 }) => atan2(v, v.mul(v).sub(1.3)), (n) => Math.atan2(n, n * n - 1.3)),
  exp: each((v) => v.exp(), Math.exp), log: each((v) => v.abs().add(.1).log(), (n) => Math.log(Math.abs(n) + .1)),
  // Arguments that are all fixed numbers go through other shader code, because WGSL works them out while it compiles.
  fixed_numbers: [({ pos, float }) => pos.x.add(float(4).sqrt()).add(float(8).div(5)).add(float(3).log()).add(float(.5).asin()).add(float(.5).acos()), ([x]) => x + 2 + 1.6 + Math.log(3) + Math.asin(.5) + Math.acos(.5)],

  float: [({ float, pos }) => pos.x.mul(float(2.5)), ([x]) => x * 2.5], vec2: [({ vec2, pos }) => vec2(pos.y, 2), ([, y]) => [y, 2]],
  vec3: [({ vec3, pos }) => vec3(pos.xy, 1), ([x, y]) => [x, y, 1]], vec4: [({ vec4, pos }) => vec4(pos, 1), (p) => [...p, 1]],
  color: [({ color, pos }) => color('#ff8000').mul(pos.x), ([x]) => [x, x * ((128 / 255 + .055) / 1.055) ** 2.4, 0]],
  swizzle: [({ pos }) => pos.zyx.mul([1, 2, 3]), ([x, y, z]) => [z, y * 2, x * 3]],
  uniform: [({ uniform, pos }) => uniform('size', 'f32', 1.5).mul(pos).add(uniform('tint', 'vec3', [.1, .2, .3])), (p) => p.map((v, i) => v * 1.5 + [.1, .2, .3][i])],
  input: [({ input, pos }) => input('uv').x.add(pos.x), ([x], i) => x + i.uv[0]],
  inputs: [(c) => c.normal.add(c.viewDir).add(c.cameraPos).add(c.vec3(c.uv, c.time)).add(c.vec3(c.curvature, c.cavity, c.thickness)),
    (p, i) => [0, 1, 2].map((k) => i.normal[k] + i.viewDir[k] + i.cameraPos[k] + [...i.uv, i.time][k] + [i.curvature, i.cavity, i.thickness][k])],
  tag: [({ pos }) => { const t = pos.x.add(1).tag('a\nb\r\nc\u2028d\u0085e\vf\fg\u2029*/ h', 'a\u2028b.mjs', 3); return t.mul(t); }, ([x]) => (x + 1) ** 2],

  dot: [({ dot: f, pos }) => f(pos, pos.zxy), ([x, y, z]) => dot([x, y, z], [z, x, y])], cross: [({ cross: f, pos }) => f(pos, pos.zxy), ([x, y, z]) => cross([x, y, z], [z, x, y])],
  length: [({ vec4, pos }) => vec4(pos.x.length(), pos.xy.length(), pos.length(), vec4(pos, 1).length()), ([x, y, z]) => [Math.abs(x), len([x, y]), len([x, y, z]), len([x, y, z, 1])]],
  distance: [({ distance, pos }) => distance(pos, [1, 0, -1]), (p) => ball(p, [1, 0, -1], 0)],
  normalize: [({ vec4, pos }) => vec4(pos.normalize(), vec4(pos, 1).normalize().w.add(pos.xy.normalize().x)), (p) => [...p.map((v) => v / len(p)), 1 / len([...p, 1]) + p[0] / len(p.slice(0, 2))]],
  normalize_zero: [({ pos }) => pos.mul(0).normalize(), () => [0, 0, 0]],
  reflect: [({ reflect, pos }) => reflect(pos, [0, 1, 0]), ([x, y, z]) => [x, -y, z]],

  lt: bool(({ pos }) => pos.x.lt(pos.y), ([x, y]) => x < y), le: bool(({ pos }) => pos.x.le(pos.x), () => true), gt: bool(({ pos }) => pos.x.gt(pos.y), ([x, y]) => x > y),
  ge: bool(({ pos }) => pos.x.ge(pos.y), ([x, y]) => x >= y), eq: bool(({ pos }) => pos.x.floor().eq(0), ([x]) => Math.floor(x) === 0), ne: bool(({ pos }) => pos.x.floor().ne(0), ([x]) => Math.floor(x) !== 0),
  select: [({ select, pos }) => select(pos.x.gt(0), pos, pos.mul(-2)), (p) => p.map((v) => (p[0] > 0 ? v : v * -2))],

  noise: [({ noise, pos }) => noise(pos.mul(2.3))], noise3D: [({ noise3D, pos }) => noise3D(pos.mul(1.7))],
  fbm: [({ fbm, pos }) => fbm(pos, 5, 2.1, .45)], ridged: [({ ridged, pos }) => ridged(pos, 3)], voronoi: [({ voronoi, pos }) => voronoi(pos.mul(2))],
  checker: [({ checker, pos }) => checker(pos), (p) => Math.abs(sum(p.map(Math.floor)) % 2)],

  sdfSphere: [({ sdfSphere, pos }) => sdfSphere(pos, .7), (p) => len(p) - .7],
  sdfBox: [({ sdfBox, pos }) => sdfBox(pos, [.4, .5, .6]), (p) => { const q = p.map((v, i) => Math.abs(v) - [.4, .5, .6][i]); return len(q.map((v) => Math.max(v, 0))) + Math.min(Math.max(...q), 0); }],
  sdfCylinder: [({ sdfCylinder, pos }) => sdfCylinder(pos, .5, .9), ([x, y, z]) => { const a = len([x, z]) - .5, b = Math.abs(y) - .9; return Math.min(Math.max(a, b), 0) + len([Math.max(a, 0), Math.max(b, 0)]); }],
  sdfTorus: [({ sdfTorus, pos }) => sdfTorus(pos, [.8, .2]), ([x, y, z]) => len([len([x, z]) - .8, y]) - .2],
  sdfCapsule: [({ sdfCapsule, pos }) => sdfCapsule(pos, [0, -.5, 0], [0, .5, 0], .3), ([x, y, z]) => len([x, y - clamp(y, -.5, .5), z]) - .3],
  smoothUnion: [(c) => c.smoothUnion(...balls(c), .2), (p) => union(ball(p, [0, 0, 0], .8), ball(p, [.5, 0, 0], .6), .2)],
  smoothSubtract: [(c) => c.smoothSubtract(...balls(c), .2), (p) => -union(-ball(p, [0, 0, 0], .8), ball(p, [.5, 0, 0], .6), .2)],
  smoothIntersect: [(c) => c.smoothIntersect(...balls(c), .2), (p) => -union(-ball(p, [0, 0, 0], .8), -ball(p, [.5, 0, 0], .6), .2)],
  repeat: [({ repeat, pos }) => repeat(pos, [.5, .7, 0]), ([x, y, z]) => [x + .25 - .5 * Math.floor((x + .25) / .5) - .25, y + .35 - .7 * Math.floor((y + .35) / .7) - .35, z]],
};

/** Sixteen positions on both sides of zero, and the other inputs, made from the position. */
export const POINTS = Array.from({ length: 16 }, (_, i) => [0, 1, 2].map((k) => +(Math.sin(i * 2.399 + k * 2.1 + .3) * 1.9).toFixed(3)));
export const inputsAt = ([x, y, z]) => ({ pos: [x, y, z], normal: [y, z, x], uv: [x, y], time: z, curvature: x, cavity: y, thickness: z, viewDir: [z, x, y], cameraPos: [-x, -y, -z] });
export const onCpu = (field) => POINTS.map((p) => V(field.cpu(inputsAt(p))));
/** The first point where two answers differ, in words, or null. */
export function firstDifference(is, want) {
  for (const [i, p] of POINTS.entries()) if (is[i].length < want[i].length || want[i].some((v, k) => !(Math.abs(is[i][k] - v) <= 2e-3 * Math.max(1, Math.abs(v))))) return `at ${p} it gives ${is[i].map((v) => +v.toFixed(4))}, expected ${want[i].map((v) => +v.toFixed(4))}`;
  return null;
}

const N = POINTS.length, SIZE = { f32: 1, vec2: 2, vec3: 3, vec4: 4 }, zeros = (type) => ', 0.0'.repeat(4 - SIZE[type]);
const list = (point) => POINTS.map(point).join(', ');
async function webgpu() {
  const device = await (await navigator.gpu.requestAdapter()).requestDevice();
  return async (field) => {
    const call = field.uniforms.length ? 'g4_eval_field(i, g4_default_uniforms())' : 'g4_eval_field(i)';
    device.pushErrorScope('validation');
    const module = device.createShaderModule({ code: `${field.wgsl}
@group(0) @binding(0) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(${N}) fn main(@builtin(local_invocation_index) n: u32) {
  var points = array<vec3f, ${N}>(${list((p) => `vec3f(${p})`)}); let p = points[n];
  let i = G4FieldInput(p, p.yzx, p.xy, p.z, p.x, p.y, p.z, p.zxy, -p);
  result[n] = vec4f(${call}${zeros(field.type)});
}` });
    const wrong = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error').map((m) => m.message);
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module } }), invalid = await device.popErrorScope();
    if (wrong.length || invalid) throw new Error(wrong.join('; ') || invalid.message);
    const out = device.createBuffer({ size: N * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), read = device.createBuffer({ size: N * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: out } }] })); pass.dispatchWorkgroups(1); pass.end();
    encoder.copyBufferToBuffer(out, 0, read, 0, N * 16); device.queue.submit([encoder.finish()]); await read.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(read.getMappedRange().slice(0)); out.destroy(); read.destroy();
    return POINTS.map((_, n) => [...all.subarray(n * 4, n * 4 + SIZE[field.type])]);
  };
}
function webgl2() {
  const gl = new OffscreenCanvas(N, 1).getContext('webgl2'), float = gl.getExtension('EXT_color_buffer_float'), target = gl.createTexture();
  if (!float) throw new Error('this WebGL 2 cannot draw to 32-bit float textures');
  gl.bindTexture(gl.TEXTURE_2D, target); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, N, 1);
  gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer()); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0);
  const head = '#version 300 es\nprecision highp float; precision highp int;\n';
  return async (field) => {
    const call = field.uniforms.length ? 'g4_eval_field(i, g4_default_uniforms())' : 'g4_eval_field(i)', program = gl.createProgram();
    for (const [type, code] of [[gl.VERTEX_SHADER, `${head}void main() { gl_Position = vec4(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1., 0., 1.); }`], [gl.FRAGMENT_SHADER, `${head}${field.glsl}
out vec4 result;
void main() {
  vec3 points[${N}] = vec3[${N}](${list((p) => `vec3(${p})`)}); vec3 p = points[int(gl_FragCoord.x)];
  G4FieldInput i; i.pos = p; i.normal = p.yzx; i.uv = p.xy; i.time = p.z; i.curvature = p.x; i.cavity = p.y; i.thickness = p.z; i.viewDir = p.zxy; i.cameraPos = -p;
  result = vec4(${call}${zeros(field.type)});
}`]]) {
      const shader = gl.createShader(type); gl.shaderSource(shader, code); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader).trim());
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program); if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program); gl.viewport(0, 0, N, 1); gl.drawArrays(gl.TRIANGLES, 0, 3);
    const all = new Float32Array(N * 4); gl.readPixels(0, 0, N, 1, gl.RGBA, gl.FLOAT, all); gl.deleteProgram(program);
    return POINTS.map((_, n) => [...all.subarray(n * 4, n * 4 + SIZE[field.type])]);
  };
}

/** Runs these fields on the graphics card and returns what went wrong, in words. */
export async function checkOnGpu(backend, names) {
  const run = await (backend === 'webgl2' ? webgl2 : webgpu)(), problems = [];
  for (const name of names) {
    const [build] = FIELDS[name];
    try { const field = compileField(build), wrong = firstDifference(await run(field), onCpu(field)); if (wrong) problems.push(`${name}: ${wrong}`); } catch (e) { problems.push(`${name} does not compile: ${e.message.slice(0, 200)}`); }
  }
  return problems;
}
