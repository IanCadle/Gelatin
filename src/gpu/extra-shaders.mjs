// @gelatin/engine/gpu/extra-shaders — Lazy-loaded Skinned, Scatter, Cluster Lights, Scatter Cull & Custom Field PBR Shaders
import {
  G0_F, G0_FM, COMMON_WGSL, SHD_OPAQUE_COMMON_WGSL, MAT_UV_WGSL, PBR_GROUP0_BINDINGS_WGSL, PBR_SHADING_INCLUDE_WGSL,
  G1_I, V_COL, MESH_VSOUT, SHD_H, PBR_FS, PBR_FS_DIRECT, PBR_M_VS,
} from './shaders-core.mjs';
import { extractFieldUniforms, packUniforms } from './field-uniforms.mjs';
export { extractFieldUniforms, packUniforms };

export const G1_SC = `@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;@group(1)@binding(1)var<storage,read>visibleIndices:array<u32>;`;
export const SKIN_G1 = `${G1_I}@group(1)@binding(1)var<storage,read>jointMatrices:array<mat4x4f>;@group(1)@binding(2)var<storage,read>morphDeltas:array<vec4f>;@group(1)@binding(3)var<uniform>u_skinMeta:SkinMetaGpu;`;
const SKIN_BASE = `struct SkinMetaGpu{morphWeights0:vec4f,morphWeights1:vec4f,morphIndices0:vec4u,morphIndices1:vec4u,params:vec4u};struct SkG{pos:vec3f,norm:vec3f,tan:vec4f};
fn evSkCore(pos:vec3f,nrm:vec3f,tan:vec4f,jts:vec4u,wts:vec4f,vi:u32)->SkG{var lp=pos;var ln=nrm;var lt=tan;let mc=min(u_skinMeta.params.x,8u);
if(mc>0u){let lv=select(0u,vi-u_skinMeta.params.y,vi>=u_skinMeta.params.y);let vs=u_skinMeta.params.z;let mb=u_skinMeta.params.w;
for(var k=0u;k<8u;k++){if(k>=mc){break;}var w=0.0;var t=0u;if(k<4u){w=u_skinMeta.morphWeights0[k];t=u_skinMeta.morphIndices0[k];}else{w=u_skinMeta.morphWeights1[k-4u];t=u_skinMeta.morphIndices1[k-4u];}
if(abs(w)>1e-5){let ix=mb+(t*vs+lv)*2u;lp+=morphDeltas[ix].xyz*w;ln+=morphDeltas[ix+1u].xyz*w;}}}
let ws=wts.x+wts.y+wts.z+wts.w;if(ws>1e-5){let iw=1.0/ws;let mj=max(arrayLength(&jointMatrices),1u)-1u;
let sm=jointMatrices[min(jts.x,mj)]*(wts.x*iw)+jointMatrices[min(jts.y,mj)]*(wts.y*iw)+jointMatrices[min(jts.z,mj)]*(wts.z*iw)+jointMatrices[min(jts.w,mj)]*(wts.w*iw);
lp=(sm*vec4f(lp,1.0)).xyz;let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);let ds=select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0);ln=safeNormalize((c0*ln.x+c1*ln.y+c2*ln.z)*ds,ln);let tv=(sm*vec4f(lt.xyz,0.0)).xyz;lt=vec4f(select(vec3f(0.0),safeNormalize(tv,vec3f(0.0)),dot(tv,tv)>1e-8),lt.w*ds);}return SkG(lp,ln,lt);}`;
export const SKIN_H = `struct VertexInSkinned{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)joints:vec4u,@location(5)weights:vec4f,@location(6)vCol:vec4f,@location(7)uv1:vec2f,@location(8)tangent:vec4f};${SKIN_BASE}
fn evSk(v:VertexInSkinned,vi:u32)->SkG{return evSkCore(v.position,v.normal,v.tangent,v.joints,v.weights,vi);}`;

export const SHADOW_SKINNED_WGSL = `${SHD_H}${SKIN_G1}${SKIN_H}@vertex fn vs_shadow_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->ShO{let n=instances[ii];if((n.ids.z&1u)==0u){return ShO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1);}let m=materials[n.ids.y];let sg=evSk(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return ShO(shC(wp),v.uv,n.ids.y,v.uv1);}`;
export const SHADOW_SCATTER_WGSL = `${SHD_H}@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;${V_COL}@vertex fn vs_shadow_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->ShO{let r=scatterRecords[ii];let mid=r.packed.z>>16u;let m=materials[mid];return ShO(shC(scWp(r,uScQ(r),v.position,v.attr.z,m,u_frame)),v.uv,mid,v.uv1);}`;
export const SHADOW_SCATTER_RANGE_WGSL = SHADOW_SCATTER_WGSL
  .replace('@vertex', 'struct CU{planes:array<vec4f,6>,params:vec4u,cam:vec4f,bnd:vec4f};@group(1)@binding(1)var<uniform>u_cull:CU;@vertex')
  .replace('let mid=', 'if(u_cull.cam.w>0.0&&distance(r.posScale.xyz+qRot(uScQ(r),u_cull.bnd.xyz*abs(r.posScale.w)),u_cull.cam.xyz)>u_cull.cam.w+max(u_cull.bnd.w*abs(r.posScale.w),0.25)){return ShO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1);}let mid=');

const PBR_SK_VS = `@vertex fn vs_pbr_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];if((n.ids.z&1u)==0u){return MeshVsOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.uv,v.attr,vec3f(0.0),0u,0u,0.0,v.vCol,v.uv1,vec4f(0.0));}let m=materials[n.ids.y];let sg=evSk(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let lc=vec3f(-sg.pos.z,0.0,sg.pos.x);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);var wt=vec4f(0.0);if(G4_KHR_EXT){wt=xTan(n,sg.tan);}return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,sg.norm),v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,wt);}`;
const SC_TINT_WGSL = `fn scTint(w:u32)->vec3f{if((w&0x80000000u)==0u){return vec3f(1.0);}let c=vec3f(f32((w>>26u)&31u),f32((w>>21u)&31u),f32((w>>16u)&31u))*(1.0/31.0);return select(pow((c+vec3f(0.055))/1.055,vec3f(2.4)),c*(1.0/12.92),c<=vec3f(0.04045));}`;
const PBR_SC_VS = `${V_COL}${SC_TINT_WGSL}@vertex fn vs_pbr_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{let ri=visibleIndices[ii];let r=scatterRecords[ri];let q=uScQ(r);let mid=r.packed.z>>16u;let m=materials[mid];let wp=scWp(r,q,v.position,v.attr.z,m,u_frame);var wt=vec4f(0.0);if(G4_KHR_EXT){let rt=qRot(q,v.tangent.xyz);wt=vec4f(select(vec3f(0.0),safeNormalize(rt,vec3f(0.0)),dot(rt,rt)>1e-8),v.tangent.w);}let hasT=(r.packed.w&0x80000000u)!=0u;let isd=select(max(f32(r.packed.w&65535u)/65535.0,0.01),0.0,hasT);return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,safeNormalize(qRot(q,v.normal),vec3f(0.0,1.0,0.0)),v.uv,v.attr,qRot(q,vec3f(-v.position.z,0.0,v.position.x)),mid,(r.packed.z&65535u)+1048576u+(ri&65535u),isd,vec4f(v.vCol.rgb*scTint(r.packed.w),v.vCol.a),v.uv1,wt);}`;

// Group 0 (`mainScene`) binds 12 sampled textures in fragment stage; WebGPU 1.0 baseline maxSampledTexturesPerShaderStage is 16.
const GROUP0_SAMPLED_TEXTURES = 12;

/** Normalize `defineMaterial({ textures })` descriptors into deterministic `@group(2)` binding slots obeying WebGPU 1.0 texture limits. */
export function normalizeExtTextureSpecs(textures, texturesUsed = null, maxSampledTexturesPerStage = 16) {
  if (!textures || typeof textures !== 'object') return [];
  const entries = Array.isArray(textures) ? textures.map((t) => [t.name, t]) : Object.entries(textures);
  const maxExt = Math.max(0, (maxSampledTexturesPerStage | 0) - GROUP0_SAMPLED_TEXTURES);
  if (entries.length > maxExt) {
    console.warn(`[Gelatin] defineMaterial() external textures (${entries.length}) exceed WebGPU 1.0 per-stage budget (${maxExt} remaining after 12 engine textures); clamping to ${maxExt}.`);
  }
  const usedList = Array.isArray(texturesUsed) ? texturesUsed : [];
  const seenSamplers = new Set();
  const out = [];
  for (let i = 0; i < Math.min(entries.length, maxExt); i++) {
    const [rawName, spec] = entries[i];
    if (!rawName || !spec || typeof spec !== 'object') continue;
    const wgslName = String(rawName).replace(/[^A-Za-z0-9_]/g, '_');
    const dimension = spec.dimension === '3d' || spec.dimension === 'cube' ? spec.dimension : '2d';
    const sampleType = spec.sampleType === 'unfilterable-float' ? 'unfilterable-float' : 'float';
    const matched = usedList.find((u) => u && u.texture === wgslName && u.sampler);
    let samplerName = String(spec.samplerName || matched?.sampler || `${wgslName}_smp`).replace(/[^A-Za-z0-9_]/g, '_');
    if (seenSamplers.has(samplerName)) samplerName = `${wgslName}_smp`;
    seenSamplers.add(samplerName);
    out.push({
      name: String(rawName),
      wgslName,
      dimension,
      sampleType,
      samplerName,
      bindingTex: 1 + out.length * 2,
      bindingSmp: 2 + out.length * 2,
      view: spec.view ?? null,
      texture: spec.texture ?? null,
      sampler: spec.sampler ?? null,
    });
  }
  return out;
}

/** Emit `@group(2)` WGSL bindings for external material textures (`@binding(0)` uniform buffer, `@binding(1+)` textures & samplers). */
export function buildExternalTextureBindingsWgsl(extSpecs, hasLiveUniforms = false) {
  if (!extSpecs?.length) return '';
  const lines = [];
  if (!hasLiveUniforms) lines.push('@group(2)@binding(0)var<uniform>u_g4f:array<vec4f,1>;');
  for (const t of extSpecs) {
    const wgslDim = t.dimension === '3d' ? 'texture_3d<f32>' : t.dimension === 'cube' ? 'texture_cube<f32>' : 'texture_2d<f32>';
    lines.push(`@group(2)@binding(${t.bindingTex})var ${t.wgslName}:${wgslDim};`);
    lines.push(`@group(2)@binding(${t.bindingSmp})var ${t.samplerName}:sampler;`);
  }
  return `${lines.join('\n')}\n`;
}

/** Build `@group(2)` bind group for a defineMaterial() with uniforms and/or external 2D/3D/cube textures. */
export function buildFieldGroup2(scene, m) {
  const d = scene.device, specs = m.extTexSpecs ?? [];
  if (!specs.length) {
    return m.uniforms ? d.createBindGroup({ layout: scene.layouts.fUni, entries: [{ binding: 0, resource: { buffer: m.uniforms } }] }) : null;
  }
  if (!m.uniforms) m.uniforms = scene.makeBuffer(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const fb = (scene._fieldExtFb ??= { tex: new Map(), smp: {} });
  const getFbView = (dim) => {
    let entry = fb.tex.get(dim);
    if (!entry) {
      const size = dim === 'cube' ? [1, 1, 6] : [1, 1, 1];
      const t = d.createTexture({
        size, dimension: dim === '3d' ? '3d' : '2d', format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const px = new Uint8Array(dim === 'cube' ? 24 : 4);
      px.fill(255);
      d.queue.writeTexture({ texture: t }, px, { bytesPerRow: 4, rowsPerImage: 1 }, size);
      entry = { texture: t, view: t.createView({ dimension: dim }) };
      fb.tex.set(dim, entry);
    }
    return entry.view;
  };
  const getSmp = (sampleType) => {
    const key = sampleType === 'unfilterable-float' ? 'nf' : 'f';
    if (!fb.smp[key]) {
      fb.smp[key] = key === 'nf'
        ? d.createSampler({ magFilter: 'nearest', minFilter: 'nearest', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' })
        : d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
    }
    return fb.smp[key];
  };
  const entries = [{ binding: 0, resource: { buffer: m.uniforms } }];
  const views = m.extTexViews ?? {};
  for (const t of specs) {
    const ov = views[t.name];
    let view = null, sampler = null;
    if (ov) {
      if (typeof ov.createView === 'function') view = ov.createView({ dimension: t.dimension });
      else if (ov.view) { view = ov.view; sampler = ov.sampler ?? null; }
      else if (ov.texture && typeof ov.texture.createView === 'function') { view = ov.texture.createView({ dimension: t.dimension }); sampler = ov.sampler ?? null; }
      else view = ov;
    } else if (t.view) view = t.view;
    else if (t.texture && typeof t.texture.createView === 'function') view = t.texture.createView({ dimension: t.dimension });
    sampler ??= t.sampler ?? getSmp(t.sampleType);
    entries.push({ binding: t.bindingTex, resource: view ?? getFbView(t.dimension) });
    entries.push({ binding: t.bindingSmp, resource: sampler });
  }
  return d.createBindGroup({ layout: scene.layouts.fieldGroup2(specs), entries });
}

export const PBR_MESH_SKINNED_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${SKIN_G1}${SKIN_H}${PBR_FS}${PBR_SK_VS}`;
export const PBR_SCATTER_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_SC}${PBR_FS}${PBR_SC_VS}`;
export const PBR_SCATTER_DIRECT_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_SC}${PBR_FS_DIRECT}${PBR_SC_VS}`;

export function buildCustomFieldPbrWgsl(fieldWgsl, mode = 'mesh', opts = {}) {
  const m = mode === true ? 'skinned' : mode === false ? 'mesh' : (mode || 'mesh');
  const s = String(fieldWgsl || ''), hIn = /\bstruct\s+G4FieldInput\b/.test(s), hOut = /\bstruct\s+G4MaterialOut\b/.test(s);
  const inBody = /\bstruct\s+G4FieldInput\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const pre = (!hIn ? 'struct G4FieldInput{pos:vec3f,normal:vec3f,uv:vec2f,time:f32,curvature:f32,cavity:f32,thickness:f32,viewDir:vec3f,cameraPos:vec3f,vCol:vec4f};\n' : '') +
    (!hOut ? 'struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32,height:f32,emissive:vec3f,clearcoat:f32};\n' : '');
  const hCam = !hIn || /\bcameraPos\s*:/.test(inBody), hU = /\bstruct\s+G4FieldUniforms\b/.test(s), hAo = /\bao\s*:/.test(s), hNo = /\bnormalOffset\s*:/.test(s);
  const vColM = /\b(?:vCol|vertexColor)\s*:\s*(vec[34](?:<f32>|f)?)/.exec(inBody);
  const vColArg = !hIn ? ',i.vCol' : vColM ? (vColM[1].startsWith('vec3') ? ',i.vCol.rgb' : ',i.vCol') : '';
  const hH = !hOut || /\bheight\s*:/.test(s), hEm = !hOut || /\bemissive\s*:/.test(s), hCo = !hOut || /\bclearcoat\s*:/.test(s);
  const gradFn = opts?.heightGradFn || (s.match(/\bfn\s+([A-Za-z0-9_]+_height_grad)\s*\(/)?.[1] ?? null);
  const hasAnalyticGrad = Boolean(gradFn && new RegExp(`\\bfn\\s+${gradFn}\\b`).test(s));
  const hasVtx = /\bfn\s+g4_eval_vertex\b/.test(s);
  const vtxWorld = opts?.displacementSpace === 'world';
  const g1 = m === 'skinned' ? `${SKIN_G1}${SKIN_H}` : m === 'scatter' ? G1_SC : G1_I;
  let uniDecl = '';
  let uniSetup = 'let fo=g4_eval_material(fi);';
  let gradCall = hasAnalyticGrad ? `${gradFn}(fi)` : '';
  if (hU) {
    const hasDefFn = /\bfn\s+g4_default_uniforms\b/.test(s);
    const fields = extractFieldUniforms({ wgsl: s, uniforms: opts?.uniforms, ast: opts?.ast });
    const baseDecl = hasDefFn ? 'var g4u:G4FieldUniforms=g4_default_uniforms();' : 'var g4u:G4FieldUniforms;';
    if (hasDefFn) {
      uniDecl = baseDecl;
      uniSetup = `${baseDecl}let fo=g4_eval_material(fi,g4u);`;
    } else {
      const fNum = (n) => { const x = Number.isFinite(Number(n)) ? Number(n) : 0; const st = String(x); return st.includes('.') || st.includes('e') || st.includes('E') ? st : st + '.0'; };
      const inits = fields.map((fl) => {
        const val = fl.defaultValue;
        if (fl.type === 'bool') return `g4u.${fl.wgslField}=${val ? 'true' : 'false'};`;
        if (fl.type === 'f32') return `g4u.${fl.wgslField}=${fNum(Array.isArray(val) ? val[0] : val)};`;
        const w = fl.type === 'vec4' ? 4 : fl.type === 'vec3' ? 3 : 2;
        const arr = Array.isArray(val) || ArrayBuffer.isView(val) ? val : [0, 0, 0, 0];
        return `g4u.${fl.wgslField}=vec${w}<f32>(${Array.from({ length: w }, (_, j) => fNum(arr[j] ?? 0)).join(',')});`;
      }).join('');
      uniDecl = `${baseDecl}${inits}`;
      uniSetup = `${uniDecl}let fo=g4_eval_material(fi,g4u);`;
    }
    if (hasAnalyticGrad) {
      const gradTakesU = new RegExp(`\\bfn\\s+${gradFn}\\s*\\([^)]*,`).test(s);
      gradCall = gradTakesU ? `${gradFn}(fi,g4u)` : `${gradFn}(fi)`;
    }
  }
  const vtxCall = hU ? `${uniDecl}let fvo=g4_eval_vertex(fvi,g4u);` : 'let fvo=g4_eval_vertex(fvi);';
  const displacedMeshVs = `${V_COL}@vertex fn vs_pbr_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];if((n.ids.z&1u)==0u){return MeshVsOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.uv,v.attr,vec3f(0.0),0u,0u,0.0,v.vCol,v.uv1,vec4f(0.0));}let m=materials[n.ids.y];${vtxWorld
    ? `let bp=xPos(n,v.position);let bn=xNrm(n,v.normal);let bt=xTan(n,v.tangent);let fvi=G4FieldVertexIn(bp,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),v.vCol);${vtxCall}let wp=wSway(bp+fvo.positionOffset,v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let wn=safeNormalize(fvo.vertexNormal,bn);`
    : `let fvi=G4FieldVertexIn(v.position,v.normal,v.tangent,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),v.vCol);${vtxCall}let dp=v.position+fvo.positionOffset;let wp=wSway(xPos(n,dp),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let wn=xNrm(n,fvo.vertexNormal);`}let lc=vec3f(-v.position.z,0.0,v.position.x);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);var wt=vec4f(0.0);if(G4_KHR_EXT){wt=xTan(n,v.tangent);}return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,wt);}`;
  const displacedSkinnedVs = `@vertex fn vs_pbr_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];if((n.ids.z&1u)==0u){return MeshVsOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.uv,v.attr,vec3f(0.0),0u,0u,0.0,v.vCol,v.uv1,vec4f(0.0));}let m=materials[n.ids.y];let sg=evSk(v,vi);${vtxWorld
    ? `let bp=xPos(n,sg.pos);let bn=xNrm(n,sg.norm);let bt=xTan(n,sg.tan);let fvi=G4FieldVertexIn(bp,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),v.vCol);${vtxCall}let wp=wSway(bp+fvo.positionOffset,v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let wn=safeNormalize(fvo.vertexNormal,bn);`
    : `let fvi=G4FieldVertexIn(sg.pos,sg.norm,sg.tan,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),v.vCol);${vtxCall}let dp=sg.pos+fvo.positionOffset;let wp=wSway(xPos(n,dp),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let wn=xNrm(n,fvo.vertexNormal);`}let lc=vec3f(-sg.pos.z,0.0,sg.pos.x);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);var wt=vec4f(0.0);if(G4_KHR_EXT){wt=xTan(n,sg.tan);}return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,wt);}`;
  const displacedScatterVs = `${V_COL}${SC_TINT_WGSL}@vertex fn vs_pbr_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{let ri=visibleIndices[ii];let r=scatterRecords[ri];let q=uScQ(r);let mid=r.packed.z>>16u;let m=materials[mid];${vtxWorld
    ? `let bp=r.posScale.xyz+qRot(q,v.position*r.posScale.w);let bn=safeNormalize(qRot(q,v.normal),vec3f(0.0,1.0,0.0));let rt0=qRot(q,v.tangent.xyz);let bt=vec4f(select(vec3f(0.0),safeNormalize(rt0,vec3f(0.0)),dot(rt0,rt0)>1e-8),v.tangent.w);let fvi=G4FieldVertexIn(bp,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ri),v.vCol);${vtxCall}let sd=f32(r.packed.w&65535u)/65535.0;let bd=select(f32(r.packed.w>>16u)*(1.0/32767.0),0.0,(r.packed.w&0x80000000u)!=0u);let wp=wSway(bp+fvo.positionOffset,max(v.attr.z,bd*clamp(v.position.y*0.25,0.0,1.0)),max(m.windFlags.x,0.14*bd),m.windFlags.y,sd,u_frame);let wn=safeNormalize(fvo.vertexNormal,bn);`
    : `let fvi=G4FieldVertexIn(v.position,v.normal,v.tangent,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ri),v.vCol);${vtxCall}let dp=v.position+fvo.positionOffset;let wp=scWp(r,q,dp,v.attr.z,m,u_frame);let wn=safeNormalize(qRot(q,fvo.vertexNormal),vec3f(0.0,1.0,0.0));`}var wt=vec4f(0.0);if(G4_KHR_EXT){let rt=qRot(q,v.tangent.xyz);wt=vec4f(select(vec3f(0.0),safeNormalize(rt,vec3f(0.0)),dot(rt,rt)>1e-8),v.tangent.w);}let hasT=(r.packed.w&0x80000000u)!=0u;let isd=select(max(f32(r.packed.w&65535u)/65535.0,0.01),0.0,hasT);return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,v.attr,qRot(q,vec3f(-v.position.z,0.0,v.position.x)),mid,(r.packed.z&65535u)+1048576u+(ri&65535u),isd,vec4f(v.vCol.rgb*scTint(r.packed.w),v.vCol.a),v.uv1,wt);}`;
  const vs = hasVtx
    ? (m === 'skinned' ? displacedSkinnedVs : m === 'scatter' ? displacedScatterVs : displacedMeshVs)
    : (m === 'skinned' ? PBR_SK_VS : m === 'scatter' ? PBR_SC_VS : PBR_M_VS);
  // Extend FrameUniforms with trailing timeInfo (x=prevTime, y=dt) matched by renderer's 1296 B frame buffer (`13.09`).
  const pbrInclude = hasVtx ? PBR_SHADING_INCLUDE_WGSL.replace('postParams:vec4f};', 'postParams:vec4f,timeInfo:vec4f};') : PBR_SHADING_INCLUDE_WGSL;
  // Prefer analytical forward-mode AD bump gradient when emitted (eliminates 2x2 quad dpdx/dpdy block artifacts).
  const bumpCode = hasAnalyticGrad
    ? `let hg=${gradCall};let sg=hg-Ng*dot(hg,Ng);N=safeNormalize(N-sg*(mt.texMapping.w*0.35),Ng);`
    : (hH ? 'let dhx=dpdx(fo.height);let dhy=dpdy(fo.height);let r1=cross(dy,Ng);let r2=cross(Ng,dx);let dt=dot(dx,r1);N=safeNormalize(N-select(vec3f(0.0),(dhx*r1+dhy*r2)/dt,abs(dt)>1e-30)*(mt.texMapping.w*0.35),Ng);' : '');
  const extSpecs = Array.isArray(opts?.extTextures) ? opts.extTextures : normalizeExtTextureSpecs(opts?.textures, opts?.texturesUsed, opts?.maxSampledTexturesPerStage ?? 16);
  const extBindWgsl = buildExternalTextureBindingsWgsl(extSpecs, /\bvar<uniform>\s*u_g4f\b/.test(s));
  return `${pbrInclude}${MESH_VSOUT}${g1}\n${extBindWgsl}${pre}${s}
fn evalCfCore(i:MeshVsOut,ff:bool,isBlend:bool)->vec4f{
let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let mt=materials[i.materialId];
let n0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let Ng=select(n0,-n0,!ff&&mt.windFlags.z>0.5);let dnx=dpdx(Ng);let dny=dpdy(Ng);let gAa=min(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.18);
let Vf=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));
let fi=G4FieldInput(i.worldPos,Ng,i.uv,u_frame.camPosTime.w,i.attr.x,i.attr.y,i.attr.w${hCam ? ',Vf,u_frame.camPosTime.xyz' : ''}${vColArg});
${uniSetup}
var N=Ng;${bumpCode}
${hNo ? 'N=safeNormalize(N+fo.normalOffset,Ng);' : ''}
let ao=clamp(mix(1.0,clamp(i.attr.y,0.05,1.0),clamp(mt.wearCavity.y*0.45,0.0,1.0))${hAo ? '*clamp(fo.ao,0.05,1.0)' : ''},0.08,1.0);
let pv=PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.materialId,i.pickId,i.instSeed);
let rg0=clamp(fo.roughness,0.03,0.98);let res=shadePbrSurface(pv,mt,Ng,N,dx,dy,ux,uy,max(fo.color,vec3f(0.0))*i.vCol.rgb,sqrt(clamp(rg0*rg0+gAa,0.0009,0.9604)),clamp(fo.metallic,0.0,1.0),${hCo ? 'clamp(fo.clearcoat,0.0,1.0)' : 'mt.metalClearcoat.y'},clamp(mt.metalClearcoat.z,0.03,0.95),ao,${hEm ? 'max(fo.emissive,vec3f(0.0))*mt.emissiveStrength.w' : '(mt.emissiveStrength.rgb*mt.emissiveStrength.w)'});
if(isBlend){let mf=u32(round(max(mt.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);return vec4f(res.rgb,select(op*i.vCol.a,1.0,u_frame.modeParams.y!=0u));}
return res;}
@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,false);}
@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,true);}${vs}`;
}

export const DEPTH_PREPASS_WGSL = `${SHD_OPAQUE_COMMON_WGSL}${G0_FM}${G1_I}${V_COL}
@vertex fn vs_depth_prepass(v:VertexInCol,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{
let n=instances[ii];if((n.ids.z&1u)==0u){return vec4f(2.0,2.0,2.0,1.0);}
let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);
return u_frame.viewProj*vec4f(wp,1.0);}`;

export const CLUSTER_LIGHTS_WGSL = `${COMMON_WGSL}${G0_F}@group(0)@binding(1)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(2)var<storage,read_write>clusterGrid:array<vec2u>;@group(0)@binding(3)var<storage,read_write>clusterIndices:array<u32>;
var<workgroup>wgSp:array<vec4f,64>;var<workgroup>wgPw:array<f32,64>;
@compute @workgroup_size(64,1,1)fn cs_cluster_lights(@builtin(global_invocation_id)g:vec3u,@builtin(local_invocation_id)lid:vec3u){
let ci=g.x;let inB=ci<4608u;let li=lid.x;
let cx=ci%16u;let cy=(ci/16u)%9u;let cz=min(ci/144u,31u);let rV=u_frame.camRightNear.xyz;let uV=u_frame.camUpFar.xyz;let rL=max(length(rV),1e-5);let uL=max(length(uV),1e-5);
let rU=rV/rL;let uU=uV/uL;let fU=safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0));let zn=max(u_frame.camRightNear.w,0.01);let zfCam=max(u_frame.camUpFar.w,zn+1.0);
let m0=clusterGrid[4608u];let zBiasRaw=bitcast<f32>(m0.x);let zFarRaw=bitcast<f32>(m0.y);
let useMeta=zFarRaw>zBiasRaw&&zBiasRaw>=0.005;
let zBias=select(zn,zBiasRaw,useMeta);let zFar=select(zfCam,zFarRaw,useMeta);
let zr=max(zFar/max(zBias,0.01),1.001);
let z0=select(zBias*pow(zr,f32(cz-1u)*(1.0/31.0)),zn,cz==0u);
let z1=select(zBias*pow(zr,f32(cz)*(1.0/31.0)),zBias,cz==0u);
let x0=(f32(cx)*0.125-1.0)*rL;let x1=(f32(cx+1u)*0.125-1.0)*rL;
let yt=(1.0-f32(cy)*(2.0/9.0))*uL;let yb=(1.0-f32(cy+1u)*(2.0/9.0))*uL;let mn=vec3f(min(x0*z0,x0*z1),min(yb*z0,yb*z1),z0);let mx=vec3f(max(x1*z0,x1*z1),max(yt*z0,yt*z1),z1);
let nL=normalize(vec2f(1.0,-x0));let nR=normalize(vec2f(-1.0,x1));let nB=normalize(vec2f(1.0,-yb));let nT=normalize(vec2f(-1.0,yt));
let cc=(mn+mx)*0.5;let tot=min(u_frame.modeParams.z,256u);let bs=ci*64u;
var idxs:array<u32,64>;var scs:array<f32,64>;var cn=0u;var mnI=0u;var mnS=1e30;
for(var base=0u;base<tot;base+=64u){
  let idx=base+li;
  if(idx<tot){
    let lt=clusterLights[idx];
    if(lt.spotExtra.w<0.5){wgSp[li]=vec4f(0.0);wgPw[li]=-1.0;}
    else if(lt.spotExtra.w>1.5){wgSp[li]=vec4f(0.0,0.0,0.0,-1.0);wgPw[li]=1e9+lt.colorPower.w;}
    else{
      var rn=max(lt.posRange.w,0.25);var wpC=lt.posRange.xyz;
      // Wronski (2014) tight spot-cone bounding sphere cuts false cluster hits!
      if(lt.dirCos.w>-1.5){let ca=clamp(lt.dirCos.w,-1.0,0.9999);let dr=safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0));if(ca>0.70710678){let rS=rn/(2.0*ca);wpC+=dr*rS;rn=rS;}else{wpC+=dr*(rn*ca);rn*=sqrt(max(0.0,1.0-ca*ca));}}
      let rl=wpC-u_frame.camPosTime.xyz;
      wgSp[li]=vec4f(dot(rl,rU),dot(rl,uU),dot(rl,fU),rn);
      wgPw[li]=lt.colorPower.w*max(max(lt.colorPower.r,lt.colorPower.g),max(lt.colorPower.b,0.1));
    }
  }else{wgSp[li]=vec4f(0.0);wgPw[li]=-1.0;}
  workgroupBarrier();
  if(inB){
    let nChunk=min(64u,tot-base);
    for(var j=0u;j<nChunk;j++){
      let pw=wgPw[j];if(pw<0.0){continue;}
      let sp=wgSp[j];var hit=false;var score=pw;
      if(sp.w<0.0){hit=true;}
      else if(sp.z+sp.w>=z0&&sp.z-sp.w<=z1&&sp.x*nL.x+sp.z*nL.y>=-sp.w&&sp.x*nR.x+sp.z*nR.y>=-sp.w&&sp.y*nB.x+sp.z*nB.y>=-sp.w&&sp.y*nT.x+sp.z*nT.y>=-sp.w){
        let d=sp.xyz-clamp(sp.xyz,mn,mx);
        if(dot(d,d)<=sp.w*sp.w){hit=true;let dc=sp.xyz-cc;score=pw/(dot(dc,dc)+0.25);}
      }
      if(hit){let liIdx=base+j;
        if(cn<64u){idxs[cn]=liIdx;scs[cn]=score;if(score<mnS){mnS=score;mnI=cn;}cn+=1u;}
        else if(score>mnS){idxs[mnI]=liIdx;scs[mnI]=score;mnS=scs[0];mnI=0u;for(var k=1u;k<64u;k++){if(scs[k]<mnS){mnS=scs[k];mnI=k;}}}
      }
    }
  }
  workgroupBarrier();
}
if(inB){for(var k=0u;k<cn;k++){clusterIndices[bs+k]=idxs[k];}clusterGrid[ci]=vec2u(bs,cn);}}`;

// Drobot (2017) 2D 16x16 per-tile 256-light bitmask culler (8 x u32 words per tile -> ZERO silent light drops!).
export const ZBIN_TILE_LIGHTS_WGSL = `${COMMON_WGSL}${G0_F}
@group(0)@binding(1)var<storage,read>tileLights:array<PointLightGpu>;
@group(0)@binding(2)var<storage,read_write>tileLightMasks:array<u32>;
@group(0)@binding(3)var<uniform>u_tileMeta:vec4u; // x=tilesX, y=tilesY, z=lightCount, w=0
@compute @workgroup_size(8,8,1)
fn cs_tile_light_masks(@builtin(global_invocation_id)gid:vec3u){
  if(gid.x>=u_tileMeta.x||gid.y>=u_tileMeta.y){return;}
  let tileIdx=gid.y*u_tileMeta.x+gid.x;let base=tileIdx*8u;
  var masks=array<u32,8>(0u,0u,0u,0u,0u,0u,0u,0u);
  let rV=u_frame.camRightNear.xyz;let uV=u_frame.camUpFar.xyz;let rL=max(length(rV),1e-5);let uL=max(length(uV),1e-5);
  let rU=rV/rL;let uU=uV/uL;let fU=safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0));
  let tx0=(f32(gid.x)/f32(u_tileMeta.x))*2.0-1.0;let tx1=(f32(gid.x+1u)/f32(u_tileMeta.x))*2.0-1.0;
  let ty1=1.0-(f32(gid.y)/f32(u_tileMeta.y))*2.0;let ty0=1.0-(f32(gid.y+1u)/f32(u_tileMeta.y))*2.0;
  let tot=min(u_tileMeta.z,256u);
  for(var i=0u;i<tot;i++){
    let lt=tileLights[i];if(lt.spotExtra.w<0.5){continue;}
    var hit=false;
    if(lt.spotExtra.w>1.5){hit=true;}
    else{
      var rn=max(lt.posRange.w,0.25);var wpC=lt.posRange.xyz;
      if(lt.dirCos.w>-1.5){let ca=clamp(lt.dirCos.w,-1.0,0.9999);let dr=safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0));if(ca>0.70710678){let rS=rn/(2.0*ca);wpC+=dr*rS;rn=rS;}else{wpC+=dr*(rn*ca);rn*=sqrt(max(0.0,1.0-ca*ca));}}
      let rl=wpC-u_frame.camPosTime.xyz;let vz=dot(rl,fU);
      if(vz+rn>u_frame.camRightNear.w){
        if(vz<=rn){hit=true;}
        else{
          let vx=dot(rl,rU)/(vz*rL);let vy=dot(rl,uU)/(vz*uL);
          let rx=rn/(max(vz-rn,0.01)*rL);let ry=rn/(max(vz-rn,0.01)*uL);
          hit=(vx+rx>=tx0)&&(vx-rx<=tx1)&&(vy+ry>=ty0)&&(vy-ry<=ty1);
        }
      }
    }
    if(hit){masks[i>>5u]|=(1u<<(i&31u));}
  }
  for(var w=0u;w<8u;w++){tileLightMasks[base+w]=masks[w];}
}`;

export const CULL_COMPUTE_WGSL = `struct CompactScatterRecord{posScale:vec4f,packed:vec4u};struct CU{planes:array<vec4f,6>,params:vec4u,cam:vec4f,bnd:vec4f};
@group(0)@binding(0)var<uniform>u:CU;@group(0)@binding(1)var<storage,read>sr:array<CompactScatterRecord>;@group(0)@binding(2)var<storage,read_write>vi:array<u32>;@group(0)@binding(3)var<storage,read_write>da:array<atomic<u32>>;
@compute @workgroup_size(64,1,1)fn cs_cull_scatter(@builtin(global_invocation_id)g:vec3u){let ix=g.x;if(ix>=u.params.x){return;}let r=sr[ix];let sc=abs(r.posScale.w);if(sc<=1e-5){return;}
let q0=vec4f(unpack2x16snorm(r.packed.x),unpack2x16snorm(r.packed.y));let ql=dot(q0,q0);let q=select(vec4f(0.0,0.0,0.0,1.0),q0*inverseSqrt(ql),ql>1e-8);
let bv=u.bnd.xyz*sc;let qt=2.0*cross(q.xyz,bv);let wc=r.posScale.xyz+bv+q.w*qt+cross(q.xyz,qt);let wr=max(u.bnd.w*sc,0.25);
if(u.cam.w>0.0){let df=wc-u.cam.xyz;if(dot(df,df)>(u.cam.w+wr)*(u.cam.w+wr)){return;}}
for(var p=0u;p<6u;p++){if(dot(u.planes[p].xyz,wc)+u.planes[p].w<-wr){return;}}vi[atomicAdd(&da[1],1u)]=ix;}`;

export const PICK_HDR = `${COMMON_WGSL}${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var texSampler:sampler;@group(0)@binding(4)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(5)var<storage,read>matExt:array<vec4f>;`;
export const PICK_TAIL = `struct PO{@builtin(position)clip:vec4f,@location(0)@interpolate(flat)pid:u32,@location(1)uv:vec2f,@location(2)@interpolate(flat)mid:u32,@location(3)vColA:f32,@location(4)uv1:vec2f};
${MAT_UV_WGSL}
@fragment fn fs_pick(i:PO)->@location(0)vec4u{return vec4u(i.pid,0u,0u,1u);}
@fragment fn fs_pick_cutout(i:PO)->@location(0)vec4u{let m=materials[i.mid];let c=m.optics.w;if(c>0.001){let mf=u32(round(max(m.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);let l=i32(round(m.texMapping.x));var ta=1.0;if(l>=0){let uv=matUv(slotPick(i.uv,i.uv1,i.mid,0u),max(m.texMapping.y,0.001),i.mid,0.0);if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,uv,l,0.0).a;}else{ta=textureSampleLevel(albedoTex,texSampler,uv,l,0.0).a;}}if(ta*op*i.vColA<c){discard;}}return vec4u(i.pid,0u,0u,1u);}`;

export const PICK_MESH_WGSL = `${PICK_HDR}${G1_I}${V_COL}${PICK_TAIL}@vertex fn vs_pick_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];if((n.ids.z&1u)==0u){return PO(vec4f(2.0,2.0,2.0,1.0),0u,v.uv,0u,0.0,v.uv1);}let m=materials[n.ids.y];return PO(u_frame.viewProj*vec4f(wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame),1.0),n.ids.w,v.uv,n.ids.y,v.vCol.a,v.uv1);}`;
export const PICK_SKINNED_WGSL = `${PICK_HDR}${SKIN_G1}${SKIN_H}${PICK_TAIL}@vertex fn vs_pick_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];if((n.ids.z&1u)==0u){return PO(vec4f(2.0,2.0,2.0,1.0),0u,v.uv,0u,0.0,v.uv1);}let m=materials[n.ids.y];let sg=evSk(v,vi);return PO(u_frame.viewProj*vec4f(wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame),1.0),n.ids.w,v.uv,n.ids.y,v.vCol.a,v.uv1);}`;
export const PICK_SCATTER_WGSL = `${PICK_HDR}${G1_SC}${V_COL}${PICK_TAIL}@vertex fn vs_pick_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->PO{let ri=visibleIndices[ii];let r=scatterRecords[ri];let mid=r.packed.z>>16u;return PO(u_frame.viewProj*vec4f(scWp(r,uScQ(r),v.position,v.attr.z,materials[mid],u_frame),1.0),(r.packed.z&65535u)+1048576u+(ri&65535u),v.uv,mid,v.vCol.a,v.uv1);}`;
