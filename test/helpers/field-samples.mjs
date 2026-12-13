// One small expression per field function, so every helper a material can pull into a shader is emitted at least once.
// Used by test/field.test.mjs, and by anything that can compile the result for real. Each entry takes the builder context.
export const FIELD_SAMPLES = {
  float: (f) => f.float(0.5), vec2: (f) => f.vec2(f.uv.x, 0.5).x, vec3: (f) => f.vec3(f.uv, 0.5), vec4: (f) => f.vec4(f.pos, 1).w,
  color: (f) => f.color('#336699'), uniform: (f) => f.uniform('level', 'f32', 0.5), uniformVec3: (f) => f.uniform('tint', 'vec3', [0.1, 0.2, 0.3]),
  input: (f) => f.input('thickness'), normal: (f) => f.normal, curvature: (f) => f.curvature, cavity: (f) => f.cavity, thickness: (f) => f.thickness,
  viewDir: (f) => f.viewDir, cameraPos: (f) => f.cameraPos, time: (f) => f.time,
  tag: (f) => f.tag(f.sin(f.pos.x), 'wave', 'a.mjs', 3),
  add: (f) => f.add(f.pos, 1), sub: (f) => f.sub(1, f.pos), mul: (f) => f.mul(f.pos, 2), div: (f) => f.div(1, f.pos), neg: (f) => f.neg(f.pos),
  mod: (f) => f.mod(f.pos, 2), modScalar: (f) => f.mod(f.pos.x, 2), pow: (f) => f.pow(f.pos, 2.5), pow2: (f) => f.pow(f.pos, 2), pow3: (f) => f.pow(f.pos.x, 3),
  sqrt: (f) => f.sqrt(f.pos), abs: (f) => f.abs(f.pos), min: (f) => f.min(f.pos, 1), max: (f) => f.max(f.pos, 0),
  clamp: (f) => f.clamp(f.pos, 0, 1), saturate: (f) => f.saturate(f.pos), mix: (f) => f.mix(f.color('#000'), f.color('#fff'), f.uv.x),
  smoothstep: (f) => f.smoothstep(0, 1, f.pos), smoothstepScalar: (f) => f.smoothstep(0, 1, f.pos.x), step: (f) => f.step(0.5, f.pos),
  fract: (f) => f.fract(f.pos), floor: (f) => f.floor(f.pos), ceil: (f) => f.ceil(f.pos), round: (f) => f.round(f.pos), sign: (f) => f.sign(f.pos),
  sin: (f) => f.sin(f.pos), cos: (f) => f.cos(f.pos), tan: (f) => f.tan(f.pos), asin: (f) => f.asin(f.pos), acos: (f) => f.acos(f.pos),
  atan: (f) => f.atan(f.pos), atan2: (f) => f.atan2(f.pos.y, f.pos.x), atan2Vec: (f) => f.atan2(f.pos, f.normal), exp: (f) => f.exp(f.pos), log: (f) => f.log(f.pos),
  dot: (f) => f.dot(f.pos, f.normal), cross: (f) => f.cross(f.pos, f.normal), normalize: (f) => f.normalize(f.pos), normalize2: (f) => f.normalize(f.uv).x,
  length: (f) => f.length(f.pos), distance: (f) => f.distance(f.pos, f.cameraPos), reflect: (f) => f.reflect(f.viewDir, f.normal),
  lt: (f) => f.select(f.lt(f.pos.x, 0), 0, 1), le: (f) => f.select(f.le(f.pos.x, 0), 0, 1), gt: (f) => f.select(f.gt(f.pos.x, 0), 0, 1),
  ge: (f) => f.select(f.ge(f.pos.x, 0), 0, 1), eq: (f) => f.select(f.eq(f.pos.x, 0), 0, 1), ne: (f) => f.select(f.ne(f.pos.x, 0), 0, 1),
  select: (f) => f.select(f.pos.x, f.color('#f00'), f.color('#0f0')),
  noise3D: (f) => f.noise3D(f.pos), noise: (f) => f.noise(f.pos.xy), fbm: (f) => f.fbm(f.pos, 5), ridged: (f) => f.ridged(f.pos, { octaves: 3, gain: 0.4 }),
  voronoi: (f) => f.voronoi(f.pos), checker: (f) => f.checker(f.pos), repeat: (f) => f.repeat(f.pos, [1, 0, 2]),
  sdfSphere: (f) => f.sdfSphere(f.pos, 0.5), sdfBox: (f) => f.sdfBox(f.pos, [0.5, 0.4, 0.3]), sdfCylinder: (f) => f.sdfCylinder(f.pos, 0.4, 0.6),
  sdfTorus: (f) => f.sdfTorus(f.pos, 0.7, 0.2), sdfCapsule: (f) => f.sdfCapsule(f.pos),
  smoothUnion: (f) => f.smoothUnion(f.pos.x, f.pos.y), smoothSubtract: (f) => f.smoothSubtract(f.pos.x, f.pos.y), smoothIntersect: (f) => f.smoothIntersect(f.pos.x, f.pos.y),
};

/** Tag names that could end the comment they are written in, or pull the next line into it. */
export const NASTY_TAGS = ['a\nb', 'a\r\nb', 'a\u2028b', 'a\u2029b', 'a\u0085b', 'a\vb', 'a\fb', 'a\0b', 'ends in a backslash\\', '*/ } /*', 'étage 木材 🪵'];
