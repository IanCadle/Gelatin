// @gelatin/engine/field/vertex-pass-wgsl — Cross-Pass Displaced Vertex WGSL Generator
// Wires any compiled vertex FieldGraph (`compileVertexField()` or `defineMaterial()`) into
// baseline WebGPU 1.0 + Naga 31.0.1 geometry passes: 'pbr' | 'depth' | 'vsm' | 'shadow' | 'pick' | 'visbuffer'.

const PASS_SHARED_STRUCTS_WGSL = /* wgsl */ `
struct G4PassFrame {
  viewProj : mat4x4<f32>,
  prevViewProj : mat4x4<f32>,
  shadowViewProj : mat4x4<f32>,
  timePrevPad : vec4<f32>, // x=time, y=prevTime, z=near, w=far
};

struct G4PassInstance {
  m0 : vec4<f32>,
  m1 : vec4<f32>,
  m2 : vec4<f32>,
  ids : vec4<u32>, // x=objectId, y=materialId, z=flags, w=clusterSlot
};

struct G4PassVertexIn {
  @location(0) position : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec4<f32>,
  @location(4) vertexColor : vec4<f32>,
};

fn g4_pass_xPos(inst : G4PassInstance, p : vec3<f32>) -> vec3<f32> {
  let q = vec4<f32>(p, 1.0);
  return vec3<f32>(dot(inst.m0, q), dot(inst.m1, q), dot(inst.m2, q));
}

fn g4_pass_xNrm(inst : G4PassInstance, n : vec3<f32>) -> vec3<f32> {
  let r0 = inst.m0.xyz;
  let r1 = inst.m1.xyz;
  let r2 = inst.m2.xyz;
  let c0 = cross(r1, r2);
  let c1 = cross(r2, r0);
  let c2 = cross(r0, r1);
  let sgn = select(1.0, -1.0, dot(r0, c0) < 0.0);
  let v = vec3<f32>(dot(c0, n), dot(c1, n), dot(c2, n)) * sgn;
  let l = length(v);
  return select(vec3<f32>(0.0, 1.0, 0.0), v / max(l, 1e-8), l > 1e-8);
}
`;

/**
 * Emit a complete, standalone baseline WebGPU 1.0 + Naga 31.0.1 WGSL module wiring a compiled
 * vertex FieldGraph (from `compileVertexField()` or `defineMaterial()`) into Gelatin geometry passes:
 *   `'pbr' | 'depth' | 'vsm' | 'shadow' | 'pick' | 'visbuffer'`
 */
export function buildDisplacedVertexWgsl(compiledOrMat, { pass = 'pbr', includeFragment = true } = {}) {
  const compiled = compiledOrMat?.fieldGraph?.vertexCompiled
    ?? compiledOrMat?.vertexCompiled
    ?? compiledOrMat;
  if (!compiled || typeof compiled.wgsl !== 'string') {
    throw new TypeError('buildDisplacedVertexWgsl requires a compiled vertex field from compileVertexField() or defineMaterial()');
  }

  const hasUniforms = compiled.usedUniforms.length > 0;
  const isWorld = compiled.displacementSpace === 'world';
  const texBindings = [];
  let nextB = hasUniforms ? 3 : 2;
  const boundNames = new Set();
  for (const t of compiled.texturesUsed) {
    if (!boundNames.has(t.texture)) {
      boundNames.add(t.texture);
      const tType = t.dimension === '3d' ? 'texture_3d<f32>' : t.dimension === 'cube' ? 'texture_cube<f32>' : t.dimension === '2d-array' ? 'texture_2d_array<f32>' : 'texture_2d<f32>';
      texBindings.push(`@group(0) @binding(${nextB++}) var ${t.texture} : ${tType};`);
    }
    if (t.sampler && !boundNames.has(t.sampler)) {
      boundNames.add(t.sampler);
      texBindings.push(`@group(0) @binding(${nextB++}) var ${t.sampler} : sampler;`);
    }
  }

  const bindings = [
    '@group(0) @binding(0) var<uniform> u_pass : G4PassFrame;',
    '@group(0) @binding(1) var<storage, read> passInstances : array<G4PassInstance>;',
    ...(hasUniforms ? ['@group(0) @binding(2) var<uniform> u_field : G4FieldUniforms;'] : []),
    ...texBindings,
  ].join('\n');

  const extraList = compiled.surfExtraInputs ?? [];
  const needDpPos = extraList.some((k) => k === 'dpPos' || k === 'dpLocalPos' || k === 'dposDx' || k === 'dposDy' || k === 'dlocalDx' || k === 'dlocalDy');
  const needDpUv = extraList.some((k) => k === 'dpUv' || k === 'duvDx' || k === 'duvDy');
  const SURF_EXTRA_DEFAULTS = {
    uv1: 'in.uv', localPos: 'in.worldPos', vertexScalar: '0.0',
    sceneAO: '1.0', contactProximity: '1.0', rainShelter: '0.0',
    curvature: '0.0', cavity: '1.0', thickness: '1.0',
    viewDir: 'vec3<f32>(0.0, 0.0, 1.0)', cameraPos: 'vec3<f32>(0.0, 0.0, 3.0)',
    dpPos: 'sqrt(g4_dx * g4_dx + g4_dy * g4_dy)',
    dpUv: 'sqrt(g4_ux * g4_ux + g4_uy * g4_uy)',
    dpLocalPos: 'sqrt(g4_dx * g4_dx + g4_dy * g4_dy)',
    duvDx: 'g4_ux', duvDy: 'g4_uy',
    dposDx: 'g4_dx', dposDy: 'g4_dy',
    dlocalDx: 'g4_dx', dlocalDy: 'g4_dy',
  };
  const extraSurfArgs = extraList.map((k) => `, ${SURF_EXTRA_DEFAULTS[k] ?? '0.0'}`).join('');
  const evalCall = hasUniforms ? 'g4_eval_vertex(fvIn, u_field)' : 'g4_eval_vertex(fvIn)';
  const surfCall = `g4_eval_surface(fvIn${hasUniforms ? ', u_field' : ''}${extraSurfArgs})`;

  const evalSnippet = isWorld
    ? `
  let baseWp = g4_pass_xPos(inst, v.position);
  let baseWn = g4_pass_xNrm(inst, v.normal);
  let fvIn = G4FieldVertexIn(baseWp, baseWn, v.tangent, v.uv, u_pass.timePrevPad.x, u_pass.timePrevPad.y, f32(ii), v.vertexColor);
  let fvOut = ${evalCall};
  let worldPos = baseWp + fvOut.positionOffset;
  let prevWorldPos = baseWp + fvOut.prevPositionOffset;
  let worldNormal = fvOut.vertexNormal;
`
    : `
  let fvIn = G4FieldVertexIn(v.position, v.normal, v.tangent, v.uv, u_pass.timePrevPad.x, u_pass.timePrevPad.y, f32(ii), v.vertexColor);
  let fvOut = ${evalCall};
  let worldPos = g4_pass_xPos(inst, v.position + fvOut.positionOffset);
  let prevWorldPos = g4_pass_xPos(inst, v.position + fvOut.prevPositionOffset);
  let worldNormal = g4_pass_xNrm(inst, fvOut.vertexNormal);
`;

  const needSurfaceCode = pass === 'pbr' && includeFragment && compiled.hasSurfaceStage;
  const fieldBody = needSurfaceCode ? compiled.wgsl : (compiled.wgslVertex || compiled.wgsl);
  const header = `${PASS_SHARED_STRUCTS_WGSL}\n${bindings}\n\n${fieldBody}`;

  if (pass === 'depth') {
    return `${header}
@vertex
fn vs_depth_displaced(v : G4PassVertexIn, @builtin(instance_index) ii : u32) -> @builtin(position) vec4<f32> {
  let inst = passInstances[ii];
  ${evalSnippet}
  return u_pass.viewProj * vec4<f32>(worldPos, 1.0);
}
`;
  }

  if (pass === 'vsm' || pass === 'shadow') {
    return `${header}
@vertex
fn vs_shadow_displaced(v : G4PassVertexIn, @builtin(instance_index) ii : u32) -> @builtin(position) vec4<f32> {
  let inst = passInstances[ii];
  ${evalSnippet}
  return u_pass.shadowViewProj * vec4<f32>(worldPos, 1.0);
}
`;
  }

  if (pass === 'pick') {
    return `${header}
struct G4PickOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) @interpolate(flat) objectId : u32,
};

@vertex
fn vs_pick_displaced(v : G4PassVertexIn, @builtin(instance_index) ii : u32) -> G4PickOut {
  let inst = passInstances[ii];
  ${evalSnippet}
  return G4PickOut(u_pass.viewProj * vec4<f32>(worldPos, 1.0), inst.ids.x);
}
${includeFragment ? `
@fragment
fn fs_pick_displaced(in : G4PickOut) -> @location(0) u32 {
  return in.objectId;
}
` : ''}`;
  }

  if (pass === 'visbuffer') {
    return `${header}
struct G4VisOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) currClip : vec4<f32>,
  @location(1) prevClip : vec4<f32>,
  @location(2) @interpolate(flat) clusterSlot : u32,
};

@vertex
fn vs_visbuf_displaced(v : G4PassVertexIn, @builtin(instance_index) ii : u32) -> G4VisOut {
  let inst = passInstances[ii];
  ${evalSnippet}
  let currClip = u_pass.viewProj * vec4<f32>(worldPos, 1.0);
  let prevClip = u_pass.prevViewProj * vec4<f32>(prevWorldPos, 1.0);
  return G4VisOut(currClip, currClip, prevClip, inst.ids.w);
}
${includeFragment ? `
struct G4VisFragOut {
  @location(0) visId : u32,
  @location(1) velocity : vec2<f32>,
};

@fragment
fn fs_visbuf_displaced(in : G4VisOut) -> G4VisFragOut {
  let currNdc = in.currClip.xy / max(abs(in.currClip.w), 1e-6);
  let prevNdc = in.prevClip.xy / max(abs(in.prevClip.w), 1e-6);
  let vel = (currNdc - prevNdc) * 0.5;
  return G4VisFragOut((in.clusterSlot + 1u) << 7u, vel);
}
` : ''}`;
  }

  // Default: 'pbr' Forward PBR + Motion Vector + Optional Surface Evaluation
  const dpHoist = `${needDpPos ? '\n  let g4_dx = dpdx(in.worldPos);\n  let g4_dy = dpdy(in.worldPos);' : ''}${needDpUv ? '\n  let g4_ux = dpdx(in.uv);\n  let g4_uy = dpdy(in.uv);' : ''}`;
  const fragBody = compiled.hasSurfaceStage
    ? `${dpHoist}
  let fvIn = G4FieldVertexIn(in.worldPos, normalize(in.worldNormal), vec4<f32>(1.0, 0.0, 0.0, 1.0), in.uv, u_pass.timePrevPad.x, u_pass.timePrevPad.y, 0.0, vec4<f32>(1.0));
  let surf = ${surfCall};
  let col = ${compiled.wgsl.includes('color : vec3<f32>') ? 'surf.color' : 'vec3<f32>(0.5)'};
  let ndl = max(dot(normalize(in.worldNormal), normalize(vec3<f32>(0.4, 0.7, 0.5))), 0.08);
  return vec4<f32>(col * ndl, 1.0);`
    : `
  let ndl = max(dot(normalize(in.worldNormal), normalize(vec3<f32>(0.4, 0.7, 0.5))), 0.08);
  return vec4<f32>(vec3<f32>(ndl), 1.0);`;

  return `${header}
struct G4PbrDisplacedOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNormal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) prevWorldPos : vec3<f32>,
};

@vertex
fn vs_pbr_displaced(v : G4PassVertexIn, @builtin(instance_index) ii : u32) -> G4PbrDisplacedOut {
  let inst = passInstances[ii];
  ${evalSnippet}
  return G4PbrDisplacedOut(
    u_pass.viewProj * vec4<f32>(worldPos, 1.0),
    worldPos,
    worldNormal,
    v.uv,
    prevWorldPos
  );
}
${includeFragment ? `
@fragment
fn fs_pbr_displaced(in : G4PbrDisplacedOut) -> @location(0) vec4<f32> {
${fragBody}
}
` : ''}`;
}
