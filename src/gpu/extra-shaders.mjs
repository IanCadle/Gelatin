// @gelatin/engine/gpu/extra-shaders — Lazy-loaded Skinned, Scatter, Cluster Lights, Scatter Cull & Custom Field PBR Shaders
import { AREA_LIGHTS_BIT, LOCAL_PROBES_BIT, SCATTER_SKY_MAP_BIT, EVAL_CLIP_WGSL, SCATTER_WGSL, traitBits, rememberShaderCode, hasFieldVertex } from './pbr-include.mjs';
import { resolveOptionalTextureSlots } from './pipelines.mjs';
export { resolveOptionalTextureSlots };
import {
  G0_F, G0_FM, COMMON_WGSL, SHD_OPAQUE_COMMON_WGSL, MAT_UV_WGSL, PBR_GROUP0_BINDINGS_WGSL, PBR_SHADING_INCLUDE_WGSL,
  G1_I, V_COL, MESH_VSOUT, SHD_H, PBR_FS, PBR_FS_DIRECT, PBR_M_VS, PBR_MESH_WGSL,
} from './shaders-core.mjs';
import { extractFieldUniforms, packUniforms } from './field-uniforms.mjs';
export { extractFieldUniforms, packUniforms };

export const G1_SC = `${SCATTER_WGSL}\n@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;@group(1)@binding(1)var<storage,read>visibleIndices:array<u32>;`;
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
export const SHADOW_SCATTER_WGSL = `${SHD_H}${SCATTER_WGSL}@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;${V_COL}@vertex fn vs_shadow_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->ShO{let r=scatterRecords[ii];let mid=r.packed.z>>16u;let m=materials[mid];return ShO(shC(scWp(r,uScQ(r),v.position,v.attr,m,u_frame)),v.uv,mid,v.uv1);}`;
export const SHADOW_SCATTER_RANGE_WGSL = SHADOW_SCATTER_WGSL
  .replace('@vertex', 'struct CU{planes:array<vec4f,6>,params:vec4u,cam:vec4f,bnd:vec4f};@group(1)@binding(1)var<uniform>u_cull:CU;@vertex')
  .replace('let mid=', 'let nearCut=bitcast<f32>(u_cull.params.y);let offset=r.posScale.xyz-u_cull.cam.xyz;let d2=dot(offset,offset);if(d2<nearCut*nearCut||(u_cull.params.z!=0u&&u_cull.cam.w>0.0&&d2>=u_cull.cam.w*u_cull.cam.w)){return ShO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1);}if(u_cull.params.z==0u){if(u_cull.cam.w>0.0&&distance(r.posScale.xyz+qRot(uScQ(r),u_cull.bnd.xyz*abs(r.posScale.w)),u_cull.cam.xyz)>u_cull.cam.w+max(u_cull.bnd.w*abs(r.posScale.w),0.25)){return ShO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1);}}let mid=');

const PBR_SK_VS = `@vertex fn vs_pbr_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];if((n.ids.z&1u)==0u){return MeshVsOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.uv,v.attr,vec3f(0.0),0u,0u,0.0,v.vCol,v.uv1,vec4f(0.0));}let m=materials[n.ids.y];let sg=evSk(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let lc=vec3f(-sg.pos.z,0.0,sg.pos.x);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);var wt=vec4f(0.0);if(G4_KHR_EXT){wt=xTan(n,sg.tan);}return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,sg.norm),v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,wt);}`;
const SC_TINT_WGSL = `fn scTint(w:u32)->vec3f{if((w&0x80000000u)==0u){return vec3f(1.0);}let c=vec3f(f32((w>>26u)&31u),f32((w>>21u)&31u),f32((w>>16u)&31u))*(1.0/31.0);return select(pow((c+vec3f(0.055))/1.055,vec3f(2.4)),c*(1.0/12.92),c<=vec3f(0.04045));}`;
const PBR_SC_VS = `${V_COL}${SC_TINT_WGSL}@vertex fn vs_pbr_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{let ri=visibleIndices[ii];let r=scatterRecords[ri];let q=uScQ(r);let mid=r.packed.z>>16u;let m=materials[mid];let wp=scWp(r,q,v.position,v.attr,m,u_frame);var wt=vec4f(0.0);if(G4_KHR_EXT){let rt=qRot(q,v.tangent.xyz);wt=vec4f(select(vec3f(0.0),safeNormalize(rt,vec3f(0.0)),dot(rt,rt)>1e-8),v.tangent.w);}let hasT=(r.packed.w&0x80000000u)!=0u;let isd=select(max(scSeed(r.packed.w),0.01),0.0,hasT);return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,safeNormalize(qRot(q,v.normal),vec3f(0.0,1.0,0.0)),v.uv,scSurface(v.attr,m),qRot(q,vec3f(-v.position.z,0.0,v.position.x)),mid,(r.packed.z&65535u)+1048576u+(ri&65535u),isd,vec4f(v.vCol.rgb*scTint(r.packed.w),v.vCol.a),v.uv1,wt);}`;

// Group 0 (`mainScene`) binds 12 sampled textures in fragment stage; WebGPU 1.0 baseline maxSampledTexturesPerShaderStage is 16.
const GROUP0_SAMPLED_TEXTURES = 12;

/** Normalize `defineMaterial({ textures })` descriptors into deterministic `@group(2)` binding slots obeying device per-stage texture limits. */
export function normalizeExtTextureSpecs(textures, texturesUsed = null, maxSampledTexturesPerStage = 16, lightExtActive = false, sunVisActive = false, contactShadowActive = false, areaLightLutActive = false, localProbesActive = false, scatterSkyActive = false) {
  if (!textures || typeof textures !== 'object') return [];
  const entries = Array.isArray(textures) ? textures.map((t) => [t.name, t]) : Object.entries(textures);
  const maxTex = Math.max(16, maxSampledTexturesPerStage | 0);
  const reserved = GROUP0_SAMPLED_TEXTURES + (lightExtActive ? 1 : 0) + (sunVisActive ? 2 : 0) + (contactShadowActive ? 1 : 0) + (areaLightLutActive ? 1 : 0) + (localProbesActive ? 1 : 0) + (scatterSkyActive ? 1 : 0);
  const maxExt = Math.max(0, maxTex - reserved);
  const reserving = [`${GROUP0_SAMPLED_TEXTURES} core PBR`, localProbesActive && '1 local-probe', contactShadowActive && '1 contact-shadow', areaLightLutActive && '1 area-light-table', lightExtActive && '1 light-cookie', sunVisActive && '2 strand-DOM', scatterSkyActive && '1 scatter-sky-map'].filter(Boolean).join(' + ');
  const dropped = entries.length > maxExt ? entries.slice(maxExt).map(([n]) => String(n)) : null;
  if (dropped) {
    console.warn(`[Gelatin] defineMaterial() external textures (${entries.length}) exceed WebGPU 1.0 device per-stage budget (${maxExt} remaining of ${maxTex} after ${reserved} engine textures: ${reserving}); dropped: ${dropped.join(', ')}.`);
  }
  const usedList = Array.isArray(texturesUsed) ? texturesUsed : [];
  const seenSamplers = new Set();
  const out = [];
  let nextBind = 1;
  for (let i = 0; i < Math.min(entries.length, maxExt); i++) {
    const [rawName, spec] = entries[i];
    if (!rawName || !spec || typeof spec !== 'object') continue;
    const wgslName = String(rawName).replace(/[^A-Za-z0-9_]/g, '_');
    const dimension = spec.dimension === 'external' || spec.dimension === '3d' || spec.dimension === 'cube' || spec.dimension === '2d-array' ? spec.dimension : '2d';
    const sampleType = spec.sampleType === 'unfilterable-float' ? 'unfilterable-float' : 'float';
    const matched = usedList.find((u) => u && u.texture === wgslName && u.sampler);
    const loadOnly = usedList.some((u) => u && u.texture === wgslName) && !matched;
    const needsSampler = spec.sampler !== null && !loadOnly;
    let samplerName = needsSampler ? String(spec.samplerName || matched?.sampler || `${wgslName}_smp`).replace(/[^A-Za-z0-9_]/g, '_') : null;
    if (needsSampler) {
      if (seenSamplers.has(samplerName)) samplerName = `${wgslName}_smp`;
      seenSamplers.add(samplerName);
    }
    const bindingTex = nextBind++;
    const bindingSmp = needsSampler ? nextBind++ : -1;
    out.push({
      name: String(rawName),
      wgslName,
      dimension,
      sampleType,
      needsSampler,
      samplerName,
      bindingTex,
      bindingSmp,
      source: spec.source ?? null,
      view: spec.view ?? null,
      texture: spec.texture ?? null,
      sampler: spec.sampler ?? null,
    });
  }
  if (dropped) Object.defineProperty(out, '_overflow', { value: { dropped, required: entries.length, maxExt, maxTex, reserved, reserving } });
  return out;
}

const LIGHT_EXT_BIT_EX = /* @__PURE__ */ traitBits({ LIGHT_EXT: true });
/** Single shared `extTexSpecs` resolver used by BOTH pipeline creation (`buildFieldPipelines`) and `@group(2)` bind-group creation (`readFields`/`runSetMaterialTextures`). */
export function resolveExtTexSpecs(ctx, graph, _label = '', mode = null) {
  if (!graph?.textures) return [];
  const maxTex = ctx?.device?.limits?.maxSampledTexturesPerShaderStage ?? 16;
  const entries = Array.isArray(graph.textures) ? graph.textures : Object.entries(graph.textures);
  const lx = Boolean(ctx?._lightExtActive ?? (ctx?.traits >= 0 && (ctx.traits & LIGHT_EXT_BIT_EX)));
  const sv = Boolean(ctx?._sunVisActive);
  const cs = Boolean(ctx?._contactShadowActive);
  const al = Boolean(ctx?._areaLightsActive || (ctx?.traits >= 0 && (ctx.traits & AREA_LIGHTS_BIT)));
  const lp = Boolean(mode !== 'scatter' && (ctx?._localProbesActive || (ctx?.traits >= 0 && (ctx.traits & LOCAL_PROBES_BIT))) && !lx);
  const ssm = Boolean(mode === 'scatter' && (ctx?._scatterSkyActive || (ctx?.traits >= 0 && (ctx.traits & SCATTER_SKY_MAP_BIT))));
  // Plan §1.4 rule 2: shed optional built-in features (surface local probes -> contact shadows -> area lights -> lamp patterns -> strand DOM -> scatter sky map)
  // rather than dropping the material's own textures/shader whenever maxTex - 12 can fit them.
  const plan = resolveOptionalTextureSlots(maxTex, entries.length, { localProbes: lp, contactShadows: cs, areaLights: al, lightCookies: lx, strandDom: sv, scatterSkyMap: ssm }, GROUP0_SAMPLED_TEXTURES);
  const out = normalizeExtTextureSpecs(graph.textures, graph.texturesUsed, maxTex, plan.lightCookies, plan.strandDom, plan.contactShadows, plan.areaLights, plan.localProbes, plan.scatterSkyMap);
  if (plan.droppedFeatures.length) Object.defineProperty(out, '_droppedFeatures', { value: plan.droppedFeatures });
  return out;
}

/** Emit `@group(2)` WGSL bindings for external material textures (`@binding(0)` uniform buffer, `@binding(1+)` textures & samplers). */
export function buildExternalTextureBindingsWgsl(extSpecs, hasLiveUniforms = false) {
  if (!extSpecs?.length) return '';
  const lines = [];
  if (!hasLiveUniforms) lines.push('@group(2)@binding(0)var<uniform>u_g4f:array<vec4f,1>;');
  for (const t of extSpecs) {
    const wgslDim = t.dimension === 'external' ? 'texture_external' : t.dimension === '3d' ? 'texture_3d<f32>' : t.dimension === 'cube' ? 'texture_cube<f32>' : t.dimension === '2d-array' ? 'texture_2d_array<f32>' : 'texture_2d<f32>';
    lines.push(`@group(2)@binding(${t.bindingTex})var ${t.wgslName}:${wgslDim};`);
    if (t.needsSampler !== false && t.bindingSmp >= 0 && t.samplerName) {
      lines.push(`@group(2)@binding(${t.bindingSmp})var ${t.samplerName}:sampler;`);
    }
  }
  return `${lines.join('\n')}\n`;
}

const extG2Cache = new WeakMap();
export function getFieldGroup2Layout(device, layouts, extSpecs) {
  if (typeof layouts?.fieldGroup2 === 'function') return layouts.fieldGroup2(extSpecs);
  if (!extSpecs?.length) return layouts.fUni;
  let map = extG2Cache.get(layouts);
  if (!map) extG2Cache.set(layouts, (map = new Map()));
  const key = extSpecs.map((t) => `${t.dimension}:${t.sampleType}:${t.needsSampler !== false ? 1 : 0}`).join('|');
  let bgl = map.get(key);
  if (!bgl) {
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    bgl = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: VF, buffer: { type: 'uniform' } }, ...extSpecs.flatMap((t) => [
        t.dimension === 'external'
          ? { binding: t.bindingTex, visibility: VF, externalTexture: {} }
          : { binding: t.bindingTex, visibility: VF, texture: { sampleType: t.sampleType, viewDimension: t.dimension } },
        ...(t.needsSampler !== false && t.bindingSmp >= 0
          ? [{ binding: t.bindingSmp, visibility: VF, sampler: { type: t.dimension !== 'external' && t.sampleType === 'unfilterable-float' ? 'non-filtering' : 'filtering' } }]
          : []),
      ])],
    });
    map.set(key, bgl);
  }
  return bgl;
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
    let resource = null, sampler = null;
    if (t.dimension === 'external') {
      const isExtObj = (v) => Boolean(v && ((typeof GPUExternalTexture !== 'undefined' && v instanceof GPUExternalTexture) || v.__isExternalTexture));
      if (isExtObj(ov)) resource = ov;
      else if (ov?.externalTexture) { resource = ov.externalTexture; sampler = ov.sampler ?? null; }
      else {
        const src = ov?.source ?? t.source;
        const ready = src && (typeof src.readyState !== 'number' || src.readyState >= 2);
        if (ready && typeof d.importExternalTexture === 'function') {
          try { resource = d.importExternalTexture({ source: src }); } catch { /* fallback to 2D view when video/frame unavailable */ }
        }
        if (!resource && ov) {
          if (typeof ov.createView === 'function') resource = ov.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 });
          else if (ov.view) { resource = ov.view; sampler = ov.sampler ?? null; }
          else if (ov.texture?.createView) { resource = ov.texture.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 }); sampler = ov.sampler ?? null; }
        }
      }
      entries.push({ binding: t.bindingTex, resource: resource ?? getFbView('2d') });
      if (t.needsSampler !== false && t.bindingSmp >= 0) {
        sampler ??= t.sampler ?? getSmp('float');
        entries.push({ binding: t.bindingSmp, resource: sampler });
      }
      continue;
    }
    if (ov) {
      if (typeof ov.createView === 'function') resource = ov.createView({ dimension: t.dimension });
      else if (ov.view) { resource = ov.view; sampler = ov.sampler ?? null; }
      else if (ov.texture && typeof ov.texture.createView === 'function') { resource = ov.texture.createView({ dimension: t.dimension }); sampler = ov.sampler ?? null; }
      else resource = ov;
    } else if (t.view) resource = t.view;
    else if (t.texture && typeof t.texture.createView === 'function') resource = t.texture.createView({ dimension: t.dimension });
    entries.push({ binding: t.bindingTex, resource: resource ?? getFbView(t.dimension) });
    if (t.needsSampler !== false && t.bindingSmp >= 0) {
      sampler ??= t.sampler ?? getSmp(t.sampleType);
      entries.push({ binding: t.bindingSmp, resource: sampler });
    }
  }
  return d.createBindGroup({ layout: getFieldGroup2Layout(d, scene.layouts, specs), entries });
}

export const PBR_MESH_SKINNED_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${SKIN_G1}${SKIN_H}${PBR_FS}${PBR_SK_VS}`;
export const PBR_SCATTER_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_SC}${PBR_FS}${PBR_SC_VS}`;
export const PBR_SCATTER_DIRECT_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}${G1_SC}${PBR_FS_DIRECT}${PBR_SC_VS}`;

// Two-sided, diffuse canopy scattering. Keep the supplied bent normal on both
// faces, use directional transmission, filtered opacity, cascaded sun shadows
// and air perspective. This is opt-in for simple non-metallic vegetation only.
const LEAF_FS = `
${EVAL_CLIP_WGSL.replace('fn evalClip(', 'fn leafClip(')}
var<private> leafCoverage:f32=1.;
fn leafLight(i:MeshVsOut)->vec4f{
 let m=materials[i.materialId];
 let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);
 let us=max(.001,m.texMapping.y);
 let coord=TexUv(i.uv*us,dpdx(i.uv)*us*.72,dpdy(i.uv)*us*.72);
 let flags=u32(round(m.windFlags.w));
 let mask=u32(round(m.windFlags.z));
 if(G4_CLIP&&leafClip(i.worldPos,mask,u_frame)){discard;}
 var sampleColor=vec4f(1.);
 if(m.texMapping.x>=0.){
   sampleColor=sampA((flags&16u)!=0u,u32(round(m.texMapping.x)),coord);
   leafCoverage=clamp(.5+2.1*(sampleColor.a*i.vCol.a-m.optics.w),0.,1.);
   if(leafCoverage<.125){discard;}
 }
 if(i.attr.z<0.){
   leafCoverage*=1.+i.attr.z;
   if(leafCoverage<.125){discard;}
 }
 let n=safeNormalize(i.worldNorm,vec3f(0.,1.,0.));
 let sun=u_frame.sunDirPower;
 let cosine=dot(n,sun.xyz);
 var shadow=1.;
 if(i.instSeed>=-0.0005){
   let footprint=smoothstep(.000018,.00009,max(dot(dx,dx),dot(dy,dy)));
   if(footprint>0.&&u_frame.shadowCascade.w<0.){
     let delta=i.worldPos.xz-u_frame.shadowCascade.yz;
     let extent=u_frame.shadowCascade.w*u_frame.shadowCascade.w;
     var local=1.-smoothstep(.483*extent,extent,dot(delta,delta));
     var visibility=1.;
     if(local>.001){
       let p=u_frame.shadowViewProj0*vec4f(i.worldPos+n*u_frame.shadowParams.y,1.);
       let tex=p.xy*vec2f(.5,-.5)+.5;
       local*=1.-smoothstep(.84,.992,max(abs(p.x),abs(p.y)));
       visibility=textureSampleCompareLevel(shadowMap,shadowSampler,cUv(tex),0,clamp(p.z-u_frame.shadowParams.z,0.,1.));
     }
     var distant=1.;
     if(local<.999&&u_frame.shadowCascade.x<0.){distant=landscapeVis(i.worldPos,n,false);}
     shadow=mix(1.,mix(distant,visibility,local),u_frame.shadowParams.w);
     if(footprint<1.){shadow=mix(evSh(i.worldPos,n,i.clip.xy,dx,dy),shadow,footprint);}
   }else{shadow=evSh(i.worldPos,n,i.clip.xy,dx,dy);}
 }
 var indirect=mix(u_frame.groundFog.rgb*.60,u_frame.skyZenith.rgb,clamp(.46+n.y*.44,0.,1.))*u_frame.sunColorAmb.w;
 if(u_frame.hdriParams.w>.25){
   indirect=textureSampleLevel(hdriIrrTex,hdriSampler,hdriUv(n,u_frame.hdriParams.y),0.).rgb*u_frame.hdriParams.x;
 }
 let viewDir=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,n);
 let forward=pow(max(dot(-viewDir,sun.xyz),0.),4.);
 let through=vec3f(.88,1.,.43)*max(0.,-cosine)*(.32+.66*forward);
 let flux=u_frame.sunColorAmb.rgb*(sun.w*INV_PI*shadow);
 let gloss=.04*pow(max(dot(reflect(-sun.xyz,n),viewDir),0.),18.)*max(0.,cosine);
 let direct=flux*(.08+.84*max(0.,cosine)+through);
 let base=i.vCol.rgb*m.baseColorRough.rgb*sampleColor.rgb;
 let lit=flux*gloss+base*(indirect+direct)+m.emissiveStrength.rgb*m.emissiveStrength.w;
 let color=applyAerialFog(lit,i.worldPos,u_frame);
 return vec4f(color,select(.48,14.,u_frame.postParams.x>.001));
}
struct LeafSamples { @location(0) color:vec4f, @builtin(sample_mask) coverage:u32 }
@fragment fn fs_leaf4(i:MeshVsOut)->LeafSamples{
 let color=leafLight(i);
 return LeafSamples(color,cutMask4(leafCoverage,i.clip.xy));
}
@fragment fn fs_leaf(i:MeshVsOut)->@location(0)vec4f{
 let color=leafLight(i);if(leafCoverage<.5){discard;}return color;
}
@fragment fn fs_leaf_direct(i:MeshVsOut)->@location(0)vec4f{
 return vec4f(directTm(leafLight(i).rgb,i.clip.xy,u_frame.viewport.zw,u_frame.renderParams.x,u_frame.renderParams.w,(u_frame.modeParams.w>>24u)&3u),leafCoverage);
}
@fragment fn fs_leaf_direct1(i:MeshVsOut)->@location(0)vec4f{
 let color=leafLight(i);if(leafCoverage<.5){discard;}
 return vec4f(directTm(color.rgb,i.clip.xy,u_frame.viewport.zw,u_frame.renderParams.x,u_frame.renderParams.w,(u_frame.modeParams.w>>24u)&3u),1.);
}`;
export const LEAF_SCATTER_WGSL = PBR_SCATTER_WGSL.replace('scSurface(v.attr,m)',
  'scCoverage(r,v.attr,m,u_frame.camPosTime.xyz,scSurface(v.attr,m))') + LEAF_FS;

export function buildCustomFieldPbrWgsl(fieldWgsl, mode = 'mesh', opts = {}) {
  const m = mode === true ? 'skinned' : mode === false ? 'mesh' : (mode || 'mesh');
  const s = String(fieldWgsl || ''), hIn = /\bstruct\s+G4FieldInput\b/.test(s), hOut = /\bstruct\s+G4MaterialOut\b/.test(s);
  const inBody = /\bstruct\s+G4FieldInput\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const outBody = /\bstruct\s+G4MaterialOut\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const hasIn = (name) => (hIn ? new RegExp(`\\b${name}\\s*:`).test(inBody) : new RegExp(`\\.${name}\\b`).test(s));
  const hasOut = (name) => (hOut ? new RegExp(`\\b${name}\\s*:`).test(outBody) : false);
  const synTan = !hIn && (hasIn('tangent') || hasIn('worldTan'));
  const synUv1 = !hIn && hasIn('uv1');
  const synLocal = !hIn && hasIn('localPos');
  const synVScalar = !hIn && hasIn('vertexScalar');
  const synSceneAO = !hIn && hasIn('sceneAO');
  const synContactProx = !hIn && hasIn('contactProximity');
  const synRainShelter = !hIn && hasIn('rainShelter');
  const synMatId = !hIn && hasIn('materialId');
  const pre = (!hIn ? `struct G4FieldInput{pos:vec3f,normal:vec3f,uv:vec2f,time:f32,curvature:f32,cavity:f32,thickness:f32,viewDir:vec3f,cameraPos:vec3f${synTan ? ',tangent:vec4f' : ''}${synUv1 ? ',uv1:vec2f' : ''}${synLocal ? ',localPos:vec3f' : ''}${synVScalar ? ',vertexScalar:f32' : ''}${synSceneAO ? ',sceneAO:f32' : ''}${synContactProx ? ',contactProximity:f32' : ''}${synRainShelter ? ',rainShelter:f32' : ''}${synMatId ? ',materialId:u32' : ''},vCol:vec4f};\n` : '') +
    (!hOut ? 'struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32,height:f32,emissive:vec3f,clearcoat:f32};\n' : '');
  const hU = /\bstruct\s+G4FieldUniforms\b/.test(s);
  const hAo = hasOut('ao'), hNo = hasOut('normalOffset'), hNrm = hasOut('normal'), hOp = hasOut('opacity');
  const hH = !hOut || hasOut('height'), hEm = !hOut || hasOut('emissive'), hCo = !hOut || hasOut('clearcoat');
  const hCcr = hasOut('clearcoatRoughness'), hSpec = hasOut('specular'), hShC = hasOut('sheenColor'), hShR = hasOut('sheenRoughness'), hSss = hasOut('sss');
  const hTh = Boolean(opts?.hasThickness || hasOut('thickness'));
  const hCcIor = Boolean(opts?.hasClearcoatIor || hasOut('clearcoatIor'));
  const hCcNrm = Boolean(opts?.hasClearcoatNormal || hasOut('clearcoatNormal'));
  const worldNrm = opts?.normalSpace === 'world';
  const usePom = Boolean(/\bfn\s+g4_eval_material_height\b/.test(s) && /\bG4_POM_MIN\b/.test(s));
  // A relief range that depends on uniforms comes from the live ones.
  const pomRange = usePom && /\bfn\s+g4_pom_range\b/.test(s) ? 'let pRg=g4_pom_range(g4u);let G4_POM_MIN=pRg.x;let G4_POM_MAX=pRg.y;' : '';
  const hScale = opts?.heightUnits === 'metres' ? '1.0' : '0.35';
  const needTan = hasIn('tangent') || hasIn('worldTan') || (!worldNrm && (hNrm || hCcNrm));
  const needDpLocal = hasIn('dpLocalPos') || hasIn('dlocalDx') || hasIn('dlocalDy') || (usePom && hasIn('localPos'));
  const needLocal = hasIn('localPos') || needDpLocal;
  const needVScalar = hasIn('vertexScalar');
  const needMasks = hasIn('sceneAO') || hasIn('contactProximity') || hasIn('rainShelter');
  const useMaskAttr = needMasks && (m === 'mesh' || m === 'skinned');
  const vColDef = useMaskAttr && m === 'mesh' ? V_COL.replace('};', ',@location(8)sMask:vec4f};') : V_COL;
  const skinHDef = useMaskAttr && m === 'skinned' ? SKIN_H.replace('};', ',@location(9)sMask:vec4f};') : SKIN_H;
  const gradFn = opts?.heightGradFn || (s.match(/\bfn\s+([A-Za-z0-9_]+_height_grad)\s*\(/)?.[1] ?? null);
  const hasAnalyticGrad = Boolean(gradFn && new RegExp(`\\bfn\\s+${gradFn}\\b`).test(s));
  const hasVtx = /\bfn\s+g4_eval_vertex\b/.test(s);
  const vtxWorld = opts?.displacementSpace === 'world';
  const g1 = m === 'skinned' ? `${SKIN_G1}${skinHDef}` : m === 'scatter' ? G1_SC : m === 'terrain' ? (opts?.terrainG1 ?? '') : G1_I;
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
  let nextLoc = 11;
  const localLoc = needLocal ? nextLoc++ : -1;
  const scalarLoc = needVScalar ? nextLoc++ : -1;
  const maskLoc = useMaskAttr ? nextLoc++ : -1;
  const vsExtra = `${needLocal ? `,@location(${localLoc})localPos:vec3f` : ''}${needVScalar ? `,@location(${scalarLoc})vScalar:f32` : ''}${useMaskAttr ? `,@location(${maskLoc})sMask:vec4f` : ''}`;
  const vsOutStruct = vsExtra ? MESH_VSOUT.replace('@location(10)worldTan:vec4f};', `@location(10)worldTan:vec4f${vsExtra}};`) : MESH_VSOUT;
  const cullExtra = `${needLocal ? ',vec3f(0.0)' : ''}${needVScalar ? ',0.0' : ''}${useMaskAttr ? ',vec4f(1.0,1.0,0.0,0.0)' : ''}`;
  const tanGuard = needTan ? '(true||G4_KHR_EXT)' : 'G4_KHR_EXT';
  const displacedMeshVs = `${vColDef}@vertex fn vs_pbr_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];if((n.ids.z&1u)==0u){return MeshVsOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.uv,v.attr,vec3f(0.0),0u,0u,0.0,v.vCol,v.uv1,vec4f(0.0)${cullExtra});}let m=materials[n.ids.y];${vtxWorld
    ? `let bp=xPos(n,v.position);let bn=xNrm(n,v.normal);let bt=xTan(n,v.tangent);let fvi=G4FieldVertexIn(bp+u_frame.rteOrigin.xyz,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),v.vCol);${vtxCall}let wp=wSway(bp+fvo.positionOffset,v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let wn=safeNormalize(fvo.vertexNormal,bn);let lpOut=v.position;`
    : `let fvi=G4FieldVertexIn(v.position,v.normal,v.tangent,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),v.vCol);${vtxCall}let dp=v.position+fvo.positionOffset;let wp=wSway(xPos(n,dp),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let wn=xNrm(n,fvo.vertexNormal);let lpOut=dp;`}let lc=vec3f(-v.position.z,0.0,v.position.x);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);var wt=vec4f(0.0);if(${tanGuard}){wt=xTan(n,v.tangent);}${needVScalar ? 'let g4_vs=0.0;' : ''}return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,wt${needLocal ? ',lpOut' : ''}${needVScalar ? ',g4_vs' : ''}${useMaskAttr ? ',v.sMask' : ''});}`;
  const displacedSkinnedVs = `@vertex fn vs_pbr_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MeshVsOut{let n=instances[ii];if((n.ids.z&1u)==0u){return MeshVsOut(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.uv,v.attr,vec3f(0.0),0u,0u,0.0,v.vCol,v.uv1,vec4f(0.0)${cullExtra});}let m=materials[n.ids.y];let sg=evSk(v,vi);${vtxWorld
    ? `let bp=xPos(n,sg.pos);let bn=xNrm(n,sg.norm);let bt=xTan(n,sg.tan);let fvi=G4FieldVertexIn(bp+u_frame.rteOrigin.xyz,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),v.vCol);${vtxCall}let wp=wSway(bp+fvo.positionOffset,v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let wn=safeNormalize(fvo.vertexNormal,bn);let lpOut=sg.pos;`
    : `let fvi=G4FieldVertexIn(sg.pos,sg.norm,sg.tan,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),v.vCol);${vtxCall}let dp=sg.pos+fvo.positionOffset;let wp=wSway(xPos(n,dp),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);let wn=xNrm(n,fvo.vertexNormal);let lpOut=dp;`}let lc=vec3f(-sg.pos.z,0.0,sg.pos.x);let isd=select(-2.0,0.0,(n.ids.z&4u)!=0u);var wt=vec4f(0.0);if(${tanGuard}){wt=xTan(n,sg.tan);}return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,v.attr,vec3f(dot(n.m0.xyz,lc),dot(n.m1.xyz,lc),dot(n.m2.xyz,lc)),n.ids.y,n.ids.w,isd,v.vCol,v.uv1,wt${needLocal ? ',lpOut' : ''}${needVScalar ? ',0.0' : ''}${useMaskAttr ? ',v.sMask' : ''});}`;
  const displacedScatterVs = `${V_COL}${SC_TINT_WGSL}@vertex fn vs_pbr_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->MeshVsOut{let ri=visibleIndices[ii];let r=scatterRecords[ri];let q=uScQ(r);let mid=r.packed.z>>16u;let m=materials[mid];${vtxWorld
    ? `let bp=r.posScale.xyz+qRot(q,v.position*r.posScale.w);let bn=safeNormalize(qRot(q,v.normal),vec3f(0.0,1.0,0.0));let rt0=qRot(q,v.tangent.xyz);let bt=vec4f(select(vec3f(0.0),safeNormalize(rt0,vec3f(0.0)),dot(rt0,rt0)>1e-8),v.tangent.w);let fvi=G4FieldVertexIn(bp+u_frame.rteOrigin.xyz,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ri),v.vCol);${vtxCall}let sd=scSeed(r.packed.w);let bd=scBend(r.packed.w);let wp=wSway(bp+fvo.positionOffset,max(v.attr.z,bd*clamp(v.position.y*0.25,0.0,1.0)),max(m.windFlags.x,0.14*bd),m.windFlags.y,sd,u_frame);let wn=safeNormalize(fvo.vertexNormal,bn);let lpOut=v.position;`
    : `let fvi=G4FieldVertexIn(v.position,v.normal,v.tangent,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ri),v.vCol);${vtxCall}let dp=v.position+fvo.positionOffset;let wp=scWp(r,q,dp,v.attr,m,u_frame);let wn=safeNormalize(qRot(q,fvo.vertexNormal),vec3f(0.0,1.0,0.0));let lpOut=dp;`}var wt=vec4f(0.0);if(${tanGuard}){let rt=qRot(q,v.tangent.xyz);wt=vec4f(select(vec3f(0.0),safeNormalize(rt,vec3f(0.0)),dot(rt,rt)>1e-8),v.tangent.w);}let hasT=(r.packed.w&0x80000000u)!=0u;let isd=select(max(scSeed(r.packed.w),0.01),0.0,hasT);return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,v.uv,scSurface(v.attr,m),qRot(q,vec3f(-v.position.z,0.0,v.position.x)),mid,(r.packed.z&65535u)+1048576u+(ri&65535u),isd,vec4f(v.vCol.rgb*scTint(r.packed.w),v.vCol.a),v.uv1,wt${needLocal ? ',lpOut' : ''}${needVScalar ? ',0.0' : ''});}`;
  const patchBaseVs = (code, lpExpr, isMesh) => {
    let out = useMaskAttr && isMesh ? code.replace(V_COL, vColDef) : code;
    if (needTan) out = out.replace('if(G4_KHR_EXT){', 'if(true||G4_KHR_EXT){');
    if (needLocal || needVScalar || useMaskAttr) {
      out = out.replace('v.vCol,v.uv1,vec4f(0.0));}', `v.vCol,v.uv1,vec4f(0.0)${cullExtra});}`);
      if (needVScalar && isMesh) out = out.replace('return MeshVsOut(u_frame.viewProj', 'let g4_vs=0.0;return MeshVsOut(u_frame.viewProj');
      out = out.replace(',v.uv1,wt);}', `,v.uv1,wt${needLocal ? `,${lpExpr}` : ''}${needVScalar ? (isMesh ? ',g4_vs' : ',0.0') : ''}${useMaskAttr ? ',v.sMask' : ''});}`);
    }
    return out;
  };
  const terrainVs = hasVtx
    ? `@vertex fn vs_terrain(@location(0) gridPos:vec2f,@builtin(instance_index) ii:u32)->MeshVsOut{let tp=patches[ii];let ev=evalTerrainVertex(gridPos,tp);let bp=ev[0].xyz;let bn=ev[1].xyz;let bt=vec4f(safeNormalize(vec3f(bn.y,-bn.x,0.0),vec3f(1.0,0.0,0.0)),-1.0);let wAbs=bp+u_frame.rteOrigin.xyz;let uv1=(bp.xz+u_terrain.worldMat.xy)*u_terrain.worldMat.z;let mid=u32(round(max(u_terrain.worldMat.w,0.0)));let lp0=vec3f(bp.x+u_terrain.worldMat.x,ev[0].w,bp.z+u_terrain.worldMat.y);let fvi=G4FieldVertexIn(wAbs,bn,bt,wAbs.xz,u_frame.camPosTime.w,u_frame.timeInfo.x,f32(ii),vec4f(1.0));${vtxCall}let wp=bp+fvo.positionOffset;let wn=safeNormalize(fvo.vertexNormal,bn);let lpOut=lp0+fvo.positionOffset;return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,(wp+u_frame.rteOrigin.xyz).xz,vec4f(0.0,1.0,0.0,1.0),vec3f(0.0),mid,0u,0.0,vec4f(1.0,1.0,1.0,1.0-ev[1].w),uv1,bt${needLocal ? ',lpOut' : ''}${needVScalar ? ',0.0' : ''});}`
    : `@vertex fn vs_terrain(@location(0) gridPos:vec2f,@builtin(instance_index) ii:u32)->MeshVsOut{let tp=patches[ii];let ev=evalTerrainVertex(gridPos,tp);let wp=ev[0].xyz;let wn=ev[1].xyz;let wAbs=wp+u_frame.rteOrigin.xyz;let uv1=(wp.xz+u_terrain.worldMat.xy)*u_terrain.worldMat.z;let mid=u32(round(max(u_terrain.worldMat.w,0.0)));let wt=vec4f(safeNormalize(vec3f(wn.y,-wn.x,0.0),vec3f(1.0,0.0,0.0)),-1.0);${needLocal ? 'let lpOut=vec3f(wp.x+u_terrain.worldMat.x,ev[0].w,wp.z+u_terrain.worldMat.y);' : ''}return MeshVsOut(u_frame.viewProj*vec4f(wp,1.0),wp,wn,wAbs.xz,vec4f(0.0,1.0,0.0,1.0),vec3f(0.0),mid,0u,0.0,vec4f(1.0,1.0,1.0,1.0-ev[1].w),uv1,wt${needLocal ? ',lpOut' : ''}${needVScalar ? ',0.0' : ''});}`;
  const vs = m === 'terrain'
    ? terrainVs
    : hasVtx
      ? (m === 'skinned' ? displacedSkinnedVs : m === 'scatter' ? displacedScatterVs : displacedMeshVs)
      : (m === 'skinned' ? patchBaseVs(PBR_SK_VS, 'sg.pos', false) : m === 'scatter' ? patchBaseVs(PBR_SC_VS, 'v.position', false) : patchBaseVs(PBR_M_VS, 'v.position', true));
  let pbrInclude = PBR_SHADING_INCLUDE_WGSL;
  if (hSss) pbrInclude = pbrInclude.replace(/G4_SSS&&/g, 'true&&');
  if (hShC || hShR) {
    pbrInclude = `${pbrInclude}\nvar<private> g4_fShC:vec3f;var<private> g4_fShR:f32;var<private> g4_fShOn:bool;`
      .replace('/*G4_FSH*/', 'if(g4_fShOn){shC=g4_fShC;shR=clamp(g4_fShR,0.07,1.0);shM=max(shC.r,max(shC.g,shC.b));}')
      .replaceAll('G4_KHR_EXT&&bp.shM>0.001', '(G4_KHR_EXT||g4_fShOn)&&bp.shM>0.001')
      .replaceAll('G4_KHR_EXT&&q.shM>0.001', '(G4_KHR_EXT||g4_fShOn)&&q.shM>0.001')
      .replaceAll('G4_KHR_EXT&&shM>0.001', '(G4_KHR_EXT||g4_fShOn)&&shM>0.001');
  }
  if (usePom) {
    pbrInclude = `${pbrInclude}\nvar<private> g4_pomSh:f32=1.0;`
      .replace('sh*=mix(1.0,smoothstep(0.12,0.68,ao),0.35*(1.0-max(dot(N,sd),0.0)));',
        'sh*=g4_pomSh*mix(1.0,smoothstep(0.12,0.68,ao),0.35*(1.0-max(dot(N,sd),0.0)));');
  }
  const extSpecs = Array.isArray(opts?.extTextures) ? opts.extTextures : normalizeExtTextureSpecs(opts?.textures, opts?.texturesUsed, opts?.maxSampledTexturesPerStage ?? 16, Boolean(opts?.lightExtActive), Boolean(opts?.sunVisActive), Boolean(opts?.contactShadowActive));
  const extBindWgsl = buildExternalTextureBindingsWgsl(extSpecs, /\bvar<uniform>\s*u_g4f\b/.test(s));
  // Build positional G4FieldInput(...) in exact struct declaration order (supports classic 7/9/10-field & Phase-0 13-field structs!).
  const buildFiExpr = (posExpr, uvExpr, lpExpr) => {
    const fmMap = {
      pos: posExpr, normal: 'Ng', uv: uvExpr, time: 'u_frame.camPosTime.w',
      materialId: 'i.materialId',
      curvature: 'i.attr.x', cavity: 'i.attr.y', thickness: 'i.attr.w',
      viewDir: 'Vf', cameraPos: 'u_frame.camPosTime.xyz+u_frame.rteOrigin.xyz',
      tangent: 'wtF', worldTan: 'wtF', uv1: 'i.uv1', localPos: lpExpr,
      vertexScalar: 'i.vScalar',
      sceneAO: useMaskAttr ? 'i.sMask.x' : '1.0',
      contactProximity: useMaskAttr ? 'i.sMask.y' : '1.0',
      rainShelter: useMaskAttr ? 'i.sMask.z' : '0.0',
      dpPos: 'sqrt(dx*dx+dy*dy)', dpUv: 'sqrt(ux*ux+uy*uy)', dpLocalPos: 'sqrt(dlx*dlx+dly*dly)',
      duvDx: 'ux', duvDy: 'uy', dposDx: 'dx', dposDy: 'dy', dlocalDx: 'dlx', dlocalDy: 'dly',
    };
    let args;
    if (!hIn) {
      args = [posExpr, 'Ng', uvExpr, 'u_frame.camPosTime.w', 'i.attr.x', 'i.attr.y', 'i.attr.w', 'Vf', 'u_frame.camPosTime.xyz+u_frame.rteOrigin.xyz'];
      if (synTan) args.push('wtF');
      if (synUv1) args.push('i.uv1');
      if (synLocal) args.push(lpExpr);
      if (synVScalar) args.push('i.vScalar');
      if (synMatId) args.push('i.materialId');
      args.push('i.vCol');
    } else {
      args = [];
      for (const fm of inBody.matchAll(/([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,;]+)/g)) {
        const fnm = fm[1], ftp = fm[2].trim();
        if (fnm === 'vCol' || fnm === 'vertexColor') args.push(ftp.startsWith('vec3') ? 'i.vCol.rgb' : 'i.vCol');
        else if (fnm in fmMap) args.push(fmMap[fnm]);
        else args.push(ftp.startsWith('vec4') ? 'vec4f(0.0)' : ftp.startsWith('vec3') ? 'vec3f(0.0)' : ftp.startsWith('vec2') ? 'vec2f(0.0)' : ftp === 'u32' ? '0u' : ftp === 'i32' ? '0' : ftp === 'bool' ? 'false' : '0.0');
      }
    }
    return `G4FieldInput(${args.join(',')})`;
  };
  const hCall = (fiExpr) => (hU ? `g4_eval_material_height(${fiExpr},g4u)` : `g4_eval_material_height(${fiExpr})`);
  // Prefer analytical forward-mode AD bump gradient when emitted; for POM non-AD height use pre-shift tangent-space finite differences (zero dpdx/dpdy after shift).
  const bumpCode = hasAnalyticGrad
    ? `let hg=${gradCall};let sg=hg-Ng*dot(hg,Ng);N=safeNormalize(N-sg*(mt.texMapping.w*${hScale}),Ng);`
    : (usePom
      ? `let pT0=select(safeNormalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(Ng.y)>0.95),Ng),vec3f(1.0,0.0,0.0)),vT,hasVT);let pB0=select(cross(Ng,pT0),vB,hasVT);let pEps=clamp(max(length(dx),length(dy))*0.5,1e-4,0.05);let pETx=dot(pT0*pEps,pR1)*pInv;let pETy=dot(pT0*pEps,pR2)*pInv;let pEBx=dot(pB0*pEps,pR1)*pInv;let pEBy=dot(pB0*pEps,pR2)*pInv;let pHT=${hCall(buildFiExpr('pHitP+pT0*pEps', 'pHitU+ux*pETx+uy*pETy', needLocal ? 'pHitL+dlx*pETx+dly*pETy' : 'vec3f(0.0)'))};let pHB=${hCall(buildFiExpr('pHitP+pB0*pEps', 'pHitU+ux*pEBx+uy*pEBy', needLocal ? 'pHitL+dlx*pEBx+dly*pEBy' : 'vec3f(0.0)'))};let pSg=pT0*((pHT-fo.height)/pEps)+pB0*((pHB-fo.height)/pEps);N=safeNormalize(N-pSg*(mt.texMapping.w*${hScale}),Ng);`
      : (hH ? `let dhx=dpdx(fo.height);let dhy=dpdy(fo.height);let r1=cross(dy,Ng);let r2=cross(Ng,dx);let dt=dot(dx,r1);N=safeNormalize(N-select(vec3f(0.0),(dhx*r1+dhy*r2)/dt,abs(dt)>1e-30)*(mt.texMapping.w*${hScale}),Ng);` : ''));
  const fiDecl = usePom
    ? `${uniDecl}${pomRange}let p0W=i.worldPos+u_frame.rteOrigin.xyz;var pHitP=p0W;var pHitU=i.uv;${needLocal ? 'var pHitL=i.localPos;' : ''}g4_pomSh=1.0;let pR1=cross(dy,Ng);let pR2=cross(Ng,dx);let pDt=dot(dx,pR1);let pInv=select(0.0,1.0/pDt,abs(pDt)>1e-24);let pNoV=dot(Ng,Vf);let pSpan=max(G4_POM_MAX-G4_POM_MIN,0.0);let pDepth=pSpan*max(mt.texMapping.w*${hScale},0.0)*smoothstep(0.05,0.25,pNoV);if(pDepth>1e-5&&pSpan>1e-6){let pVTan=Vf-Ng*pNoV;let pFullP=(-pVTan/max(pNoV,0.25))*pDepth;let pFSx=dot(pFullP,pR1)*pInv;let pFSy=dot(pFullP,pR2)*pInv;let pFullU=ux*pFSx+uy*pFSy;${needLocal ? 'let pFullL=dlx*pFSx+dly*pFSy;' : ''}let pInvS=1.0/pSpan;let pH0=clamp((${hCall(buildFiExpr('p0W', 'i.uv', needLocal ? 'i.localPos' : 'vec3f(0.0)'))}-G4_POM_MIN)*pInvS,0.0,1.0);var pT=0.0;if(pH0<1.0){let pN=u32(round(mix(24.0,8.0,clamp(pNoV,0.0,1.0))));let pDtS=1.0/f32(pN);var pLo=0.0;var pHi=1.0;var pHLo=pH0;var pHHi=pH0;var pFound=false;for(var ps=1u;ps<=pN;ps+=1u){let pt=f32(ps)*pDtS;let ph=clamp((${hCall(buildFiExpr('p0W+pFullP*pt', 'i.uv+pFullU*pt', needLocal ? 'i.localPos+pFullL*pt' : 'vec3f(0.0)'))}-G4_POM_MIN)*pInvS,0.0,1.0);if(ph>=1.0-pt){pHi=pt;pHHi=ph;pFound=true;break;}pLo=pt;pHLo=ph;}if(pFound){for(var pr=0u;pr<4u;pr+=1u){let pm=0.5*(pLo+pHi);let phm=clamp((${hCall(buildFiExpr('p0W+pFullP*pm', 'i.uv+pFullU*pm', needLocal ? 'i.localPos+pFullL*pm' : 'vec3f(0.0)'))}-G4_POM_MIN)*pInvS,0.0,1.0);if(phm>=1.0-pm){pHi=pm;pHHi=phm;}else{pLo=pm;pHLo=phm;}}let dLo=(1.0-pLo)-pHLo;let dHi=pHHi-(1.0-pHi);pT=mix(pLo,pHi,clamp(dLo/max(dLo+dHi,1e-6),0.0,1.0));}else{pT=1.0;}}pHitP=p0W+pFullP*pT;pHitU=i.uv+pFullU*pT;${needLocal ? 'pHitL=i.localPos+pFullL*pT;' : ''}let pHitH=1.0-pT;let pSun=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let pNoL=dot(Ng,pSun);if(u_frame.sunDirPower.w>1e-4&&pNoL>0.01&&pHitH<0.999){let pLTan=pSun-Ng*pNoL;let pShP=(pLTan/max(pNoL,0.15))*((1.0-pHitH)*pDepth);let pSSx=dot(pShP,pR1)*pInv;let pSSy=dot(pShP,pR2)*pInv;let pShU=ux*pSSx+uy*pSSy;${needLocal ? 'let pShL=dlx*pSSx+dly*pSSy;' : ''}var pOcc=0.0;for(var pk=1u;pk<=8u;pk+=1u){let pu=(f32(pk)-0.5)*0.125;let pRayH=pHitH+pu*(1.0-pHitH);let pShH=clamp((${hCall(buildFiExpr('pHitP+pShP*pu', 'pHitU+pShU*pu', needLocal ? 'pHitL+pShL*pu' : 'vec3f(0.0)'))}-G4_POM_MIN)*pInvS,0.0,1.0);pOcc=max(pOcc,(pShH-pRayH-0.015)*(1.0-pu*0.5)*4.5);}g4_pomSh=clamp(1.0-pOcc,0.0,1.0);}}let fi=${buildFiExpr('pHitP', 'pHitU', needLocal ? 'pHitL' : 'vec3f(0.0)')};let fo=${hU ? 'g4_eval_material(fi,g4u)' : 'g4_eval_material(fi)'};`
    : `let fi=${buildFiExpr('i.worldPos+u_frame.rteOrigin.xyz', 'i.uv', 'i.localPos')};\n${uniSetup}`;
  const matMods = [];
  if (hSss) matMods.push('mt.absorptionSss.w=clamp(fo.sss,0.0,1.0);');
  if (hSpec) matMods.push('let spF0=clamp(0.04*max(fo.specular,0.0),0.0,0.99);let spS=sqrt(spF0);mt.metalClearcoat.w=(1.0+spS)/max(1.0-spS,1e-4);');
  if (hShC || hShR) matMods.push(`g4_fShOn=true;g4_fShC=${hShC ? 'max(fo.sheenColor,vec3f(0.0))' : 'vec3f(0.0)'};g4_fShR=${hShR ? 'clamp(fo.sheenRoughness,0.07,1.0)' : '0.5'};`);
  if (hCcIor) matMods.push('g4_cc.w=clamp(fo.clearcoatIor,1.0,3.0);');
  const tbnDecl = !worldNrm && (hNrm || hCcNrm) ? 'var fTbn=cotF(Ng,dx,dy,ux,uy);if(hasVT){fTbn=mat3x3f(vT,vB,Ng);}' : '';
  const nrmCode = hNrm ? (worldNrm ? 'N=safeNormalize(fo.normal,Ng);' : 'let fN0=safeNormalize(fo.normal,vec3f(0.0,0.0,1.0));N=safeNormalize(fTbn*vec3f(fN0.xy*mt.texMapping.w,max(fN0.z,0.05)),Ng);') : '';
  const ccNrmCode = hCcNrm ? (worldNrm ? 'g4_cc=vec4f(safeNormalize(fo.clearcoatNormal,Ng),g4_cc.w);' : 'let fCN0=safeNormalize(fo.clearcoatNormal,vec3f(0.0,0.0,1.0));g4_cc=vec4f(safeNormalize(fTbn*vec3f(fCN0.xy*mt.texMapping.w,max(fCN0.z,0.05)),Ng),g4_cc.w);') : '';
  const fsEntries = m === 'terrain'
    ? `@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{var j=i;j.vCol=vec4f(1.0);let r=evalCfCore(j,ff,false);if(i.vCol.a<0.5){discard;}return r;}
@fragment fn fs_pbr_direct(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{var j=i;j.vCol=vec4f(1.0);let r=evalCfCore(j,ff,false);if(i.vCol.a<0.5){discard;}let ul=r.a<-0.5&&r.a>-1.5;return vec4f(directTm(r.rgb,i.clip.xy,u_frame.viewport.zw,select(u_frame.renderParams.x,1.0,ul),select(u_frame.renderParams.w,0.0,ul),(u_frame.modeParams.w>>24u)&3u),1.0);}`
    : `struct WboitOut{@location(0)accum:vec4f,@location(1)reveal:vec4f};
struct G4CutOut{@location(0)c:vec4f,@builtin(sample_mask)mask:u32};
@fragment fn fs_pbr(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,false);}
@fragment fn fs_pbr_cutout4(i:MeshVsOut,@builtin(front_facing)ff:bool)->G4CutOut{g4_cutSmooth=true;let c=evalCfCore(i,ff,false);return G4CutOut(c,cutMask4(g4_cutCov,i.clip.xy));}
@fragment fn fs_pbr_blend(i:MeshVsOut,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalCfCore(i,ff,true);}
@fragment fn fs_wboit_accum(i:MeshVsOut,@builtin(front_facing)ff:bool)->WboitOut{let r=evalCfCore(i,ff,true);let a=clamp(r.a,0.0,1.0);if(a<=0.002){discard;}let lz=rzLin(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w);let w=clamp(pow(a,1.2)*max(1e-2,min(512.0,0.03/(1e-5+pow(lz/200.0,4.0)))),1e-2,512.0);return WboitOut(vec4f(r.rgb*a,a)*w,vec4f(a));}`;
  return `${pbrInclude}${vsOutStruct}${g1}\n${extBindWgsl}${pre}${s}
fn evalCfCore(i:MeshVsOut,ff:bool,isBlend:bool)->vec4f{
g4_cutCov=1.0;
let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);${needDpLocal ? 'let dlx=dpdx(i.localPos);let dly=dpdy(i.localPos);' : ''}var mt=materials[i.materialId];
let n0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let xF=u32(round(max(mt.windFlags.z,0.0)));let fs=select(1.0,-1.0,!ff&&(xF&1u)!=0u);let Ng=n0*fs;${usePom ? 'let dnx=dpdx(Ng);let dny=dpdy(Ng);let gAa=select(clamp(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.0,0.18),0.0,(xF&16u)!=0u);' : ''}
let Vf=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));
var hasVT=false;var vT=vec3f(1.0,0.0,0.0);var vB=vec3f(0.0,0.0,1.0);var wtF=vec4f(0.0);
if(dot(i.worldTan.xyz,i.worldTan.xyz)>0.25){hasVT=true;vT=safeNormalize(i.worldTan.xyz-n0*dot(i.worldTan.xyz,n0),vec3f(1.0,0.0,0.0))*fs;vB=cross(n0,vT)*select(1.0,-1.0,i.worldTan.w<0.0);wtF=vec4f(vT,select(1.0,-1.0,i.worldTan.w<0.0));}
${fiDecl}
let mf=u32(round(max(mt.windFlags.w,0.0)));let cfOp=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u)${hOp ? '*clamp(fo.opacity,0.0,1.0)' : ''};
let cfA=clamp(cfOp*i.vCol.a,0.0,1.0);${usePom ? '' : 'let cfFw=fwidth(cfA);'}
if(!isBlend){if((xF&2u)!=0u){if(cfA<max(cutIgn(i.clip.xy),0.01)){discard;}}else if(g4_cutSmooth){g4_cutCov=cutCov(mt.optics.w,cfA,${usePom ? '0.48' : 'cfFw'});if(g4_cutCov<select(0.125,0.001,u_frame.photoParams.x>0.5)){discard;}}else if(mt.optics.w>0.001&&cfA<mt.optics.w){discard;}}
var N=Ng;${tbnDecl}${nrmCode}${bumpCode}
${hNo ? 'N=safeNormalize(N+fo.normalOffset,Ng);' : ''}
${usePom ? '' : 'let dnx=dpdx(N);let dny=dpdy(N);let gAa=select(clamp(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.0,0.18),0.0,(xF&16u)!=0u);'}
let ao=clamp(mix(1.0,select(clamp(i.attr.y,0.05,1.0),1.0,(xF&8388608u)!=0u&&i.attr.w< -0.5),clamp(mt.wearCavity.y*0.45,0.0,1.0))${hAo ? '*clamp(fo.ao,0.05,1.0)' : ''},0.08,1.0);
${matMods.join('')}${ccNrmCode}
let pv=PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,${hTh ? 'vec4f(i.attr.xyz,clamp(fo.thickness,0.0,1.0))' : 'i.attr'},i.worldRad,i.materialId,i.pickId,i.instSeed);
let rg0=clamp(fo.roughness,0.03,0.98);let cr0=${hCcr ? 'clamp(fo.clearcoatRoughness,0.02,0.95)' : 'clamp(mt.metalClearcoat.z,0.02,0.95)'};let res=${needTan || hShC || hShR ? 'shadePbrSurfaceEx' : 'shadePbrSurface'}(pv,mt,Ng,N,dx,dy,ux,uy,max(fo.color,vec3f(0.0))*i.vCol.rgb,sqrt(clamp(rg0*rg0+gAa,0.0009,0.9604)),clamp(fo.metallic,0.0,1.0),${hCo ? 'clamp(fo.clearcoat,0.0,1.0)' : 'mt.metalClearcoat.y'},sqrt(clamp(cr0*cr0+gAa,0.0004,0.9025)),ao,${hEm ? 'max(fo.emissive,vec3f(0.0))*mt.emissiveStrength.w' : '(mt.emissiveStrength.rgb*mt.emissiveStrength.w)'}${needTan || hShC || hShR ? ',vT,vB,hasVT,vec3f(1.0,0.5,1.0)' : ''});
if(isBlend){return vec4f(select(res.rgb,res.rgb/max(u_frame.renderParams.x,0.05),res.a<-0.5&&res.a>-1.5),select(cfOp*i.vCol.a,1.0,u_frame.modeParams.y!=0u));}
return res;}
${fsEntries}${vs}`;
}

export const DEPTH_PREPASS_WGSL = `${SHD_OPAQUE_COMMON_WGSL}${G0_FM}${G1_I}${V_COL}
@vertex fn vs_depth_prepass(v:VertexInCol,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{
let n=instances[ii];if((n.ids.z&1u)==0u){return vec4f(2.0,2.0,2.0,1.0);}
let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);
return u_frame.viewProj*vec4f(wp,1.0);}`;

export const DEPTH_PREPASS_CLIP_WGSL = `${SHD_OPAQUE_COMMON_WGSL}${EVAL_CLIP_WGSL}${G0_FM}${G1_I}${V_COL}
struct ZpCO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)@interpolate(flat)mid:u32};
@vertex fn vs_depth_prepass_clip(v:VertexInCol,@builtin(instance_index)ii:u32)->ZpCO{
let n=instances[ii];if((n.ids.z&1u)==0u){return ZpCO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),0u);}
let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);
return ZpCO(u_frame.viewProj*vec4f(wp,1.0),wp,n.ids.y);}
@fragment fn fs_depth_prepass_clip(i:ZpCO){let m=materials[i.mid];if(evalClip(i.wp,u32(round(max(m.windFlags.z,0.0))),u_frame)){discard;}}`;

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
let nearCut=bitcast<f32>(u.params.y);let offset=r.posScale.xyz-u.cam.xyz;let d2=dot(offset,offset);
if(d2<nearCut*nearCut||(u.params.z!=0u&&u.cam.w>0.0&&d2>=u.cam.w*u.cam.w)){return;}
let q0=vec4f(unpack2x16snorm(r.packed.x),unpack2x16snorm(r.packed.y));let ql=dot(q0,q0);let q=select(vec4f(0.0,0.0,0.0,1.0),q0*inverseSqrt(ql),ql>1e-8);
let bv=u.bnd.xyz*sc;let qt=2.0*cross(q.xyz,bv);let wc=r.posScale.xyz+bv+q.w*qt+cross(q.xyz,qt);let wr=max(u.bnd.w*sc,0.25);
if(u.params.z==0u&&u.cam.w>0.0){let df=wc-u.cam.xyz;if(dot(df,df)>(u.cam.w+wr)*(u.cam.w+wr)){return;}}
for(var p=0u;p<6u;p++){if(dot(u.planes[p].xyz,wc)+u.planes[p].w<-wr){return;}}vi[atomicAdd(&da[1],1u)]=ix;}`;

export const PICK_HDR = `${COMMON_WGSL}${EVAL_CLIP_WGSL}${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var texSampler:sampler;@group(0)@binding(4)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(5)var<storage,read>matExt:array<vec4f>;`;
export const PICK_TAIL = `struct PO{@builtin(position)clip:vec4f,@location(0)@interpolate(flat)pid:u32,@location(1)uv:vec2f,@location(2)@interpolate(flat)mid:u32,@location(3)vColA:f32,@location(4)uv1:vec2f,@location(5)wp:vec3f};
${MAT_UV_WGSL}
@fragment fn fs_pick(i:PO)->@location(0)vec4u{let m=materials[i.mid];if(evalClip(i.wp,u32(round(max(m.windFlags.z,0.0))),u_frame)){discard;}return vec4u(i.pid,0u,0u,1u);}
@fragment fn fs_pick_cutout(i:PO)->@location(0)vec4u{let m=materials[i.mid];if(evalClip(i.wp,u32(round(max(m.windFlags.z,0.0))),u_frame)){discard;}let c=m.optics.w;if(c>0.001){let mf=u32(round(max(m.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);let l=i32(round(m.texMapping.x));var ta=1.0;if(l>=0){let uv=matUv(slotPick(i.uv,i.uv1,i.mid,0u),max(m.texMapping.y,0.001),i.mid,0.0);if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,uv,l,0.0).a;}else{ta=textureSampleLevel(albedoTex,texSampler,uv,l,0.0).a;}}if(ta*op*i.vColA<c){discard;}}return vec4u(i.pid,0u,0u,1u);}`;

export const PICK_MESH_WGSL = `${PICK_HDR}${G1_I}${V_COL}${PICK_TAIL}@vertex fn vs_pick_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];if((n.ids.z&1u)==0u){return PO(vec4f(2.0,2.0,2.0,1.0),0u,v.uv,0u,0.0,v.uv1,vec3f(0.0));}let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);return PO(u_frame.viewProj*vec4f(wp,1.0),n.ids.w,v.uv,n.ids.y,v.vCol.a,v.uv1,wp);}`;
export const PICK_SKINNED_WGSL = `${PICK_HDR}${SKIN_G1}${SKIN_H}${PICK_TAIL}@vertex fn vs_pick_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];if((n.ids.z&1u)==0u){return PO(vec4f(2.0,2.0,2.0,1.0),0u,v.uv,0u,0.0,v.uv1,vec3f(0.0));}let m=materials[n.ids.y];let sg=evSk(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);return PO(u_frame.viewProj*vec4f(wp,1.0),n.ids.w,v.uv,n.ids.y,v.vCol.a,v.uv1,wp);}`;
export const PICK_SCATTER_WGSL = `${PICK_HDR}${G1_SC}${V_COL}${PICK_TAIL}@vertex fn vs_pick_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->PO{let ri=visibleIndices[ii];let r=scatterRecords[ri];let mid=r.packed.z>>16u;let wp=scWp(r,uScQ(r),v.position,v.attr,materials[mid],u_frame);return PO(u_frame.viewProj*vec4f(wp,1.0),(r.packed.z&65535u)+1048576u+(ri&65535u),v.uv,mid,v.vCol.a,v.uv1,wp);}`;

// Clip-aware shadow shaders: used lazily ONLY when scene or material clip planes are active so sunlight enters cross-sections!
const SHD_CLIP_H = `${COMMON_WGSL}${EVAL_CLIP_WGSL}${G0_FM}@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var texSampler:sampler;@group(0)@binding(4)var<uniform>u_cascade:vec4u;@group(0)@binding(5)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(6)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(7)var<storage,read>matExt:array<vec4f>;
struct ShCO{@builtin(position)clip:vec4f,@location(0)uv:vec2f,@location(1)@interpolate(flat)mid:u32,@location(2)uv1:vec2f,@location(3)wp:vec3f};
fn shC(wp:vec3f)->vec4f{if(u_cascade.x==0u){return u_frame.shadowViewProj0*vec4f(wp,1.0);}if(u_cascade.x==1u){return u_frame.shadowViewProj1*vec4f(wp,1.0);}if(u_cascade.x==2u){return u_frame.shadowViewProj2*vec4f(wp,1.0);}if(u_cascade.x==3u){return u_frame.shadowViewProj3*vec4f(wp,1.0);}return localShadowMats[min(u_cascade.x-4u,11u)]*vec4f(wp,1.0);}
${MAT_UV_WGSL}
@fragment fn fs_shadow_clip(i:ShCO){let m=materials[i.mid];if(evalClip(i.wp,u32(round(max(m.windFlags.z,0.0))),u_frame)){discard;}}
@fragment fn fs_shadow_clip_cutout(i:ShCO){let m=materials[i.mid];if(evalClip(i.wp,u32(round(max(m.windFlags.z,0.0))),u_frame)){discard;}let c=m.optics.w;if(c>0.001){let mf=u32(round(max(m.windFlags.w,0.0)));let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);let l=i32(round(m.texMapping.x));var ta=1.0;if(l>=0){let uv=matUv(slotPick(i.uv,i.uv1,i.mid,0u),max(m.texMapping.y,0.001),i.mid,0.0);if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,uv,l,0.0).a;}else{ta=textureSampleLevel(albedoTex,texSampler,uv,l,0.0).a;}}if(ta*op<c){discard;}}}`;

export const SHADOW_CLIP_WGSL = `${SHD_CLIP_H}${G1_I}${V_COL}@vertex fn vs_shadow_clip(v:VertexInCol,@builtin(instance_index)ii:u32)->ShCO{let n=instances[ii];if((n.ids.z&1u)==0u){return ShCO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1,vec3f(0.0));}let m=materials[n.ids.y];let wp=wSway(xPos(n,v.position),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return ShCO(shC(wp),v.uv,n.ids.y,v.uv1,wp);}`;
export const SHADOW_SKINNED_CLIP_WGSL = `${SHD_CLIP_H}${SKIN_G1}${SKIN_H}@vertex fn vs_shadow_clip_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->ShCO{let n=instances[ii];if((n.ids.z&1u)==0u){return ShCO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1,vec3f(0.0));}let m=materials[n.ids.y];let sg=evSk(v,vi);let wp=wSway(xPos(n,sg.pos),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.001,u_frame);return ShCO(shC(wp),v.uv,n.ids.y,v.uv1,wp);}`;

function buildFieldVertexCall(s, opts = {}) {
  if (!/\bstruct\s+G4FieldUniforms\b/.test(s)) return 'let fvo=g4_eval_vertex(fvi);';
  if (/\bfn\s+g4_default_uniforms\b/.test(s)) return 'var g4u:G4FieldUniforms=g4_default_uniforms();let fvo=g4_eval_vertex(fvi,g4u);';
  if (/\bfn\s+g4_default_vertex_uniforms\b/.test(s)) return 'var g4u:G4FieldUniforms=g4_default_vertex_uniforms();let fvo=g4_eval_vertex(fvi,g4u);';
  const fields = extractFieldUniforms({ wgsl: s, uniforms: opts?.uniforms, ast: opts?.ast });
  const fNum = (n) => { const x = Number.isFinite(Number(n)) ? Number(n) : 0; const st = String(x); return st.includes('.') || st.includes('e') || st.includes('E') ? st : st + '.0'; };
  const inits = fields.map((fl) => {
    const val = fl.defaultValue;
    if (fl.type === 'bool') return `g4u.${fl.wgslField}=${val ? 'true' : 'false'};`;
    if (fl.type === 'f32') return `g4u.${fl.wgslField}=${fNum(Array.isArray(val) ? val[0] : val)};`;
    const w = fl.type === 'vec4' ? 4 : fl.type === 'vec3' ? 3 : 2;
    const arr = Array.isArray(val) || ArrayBuffer.isView(val) ? val : [0, 0, 0, 0];
    return `g4u.${fl.wgslField}=vec${w}<f32>(${Array.from({ length: w }, (_, j) => fNum(arr[j] ?? 0)).join(',')});`;
  }).join('');
  return `var g4u:G4FieldUniforms;${inits}let fvo=g4_eval_vertex(fvi,g4u);`;
}

function displacedWpBody(mode, vtxWorld, vtxCall, instExpr) {
  if (mode === 'skinned') {
    return vtxWorld
      ? `let sg=evSk(v,vi);let bp=xPos(n,sg.pos);let bn=xNrm(n,sg.norm);let bt=xTan(n,sg.tan);let fvi=G4FieldVertexIn(bp+u_frame.rteOrigin.xyz,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,${instExpr},v.vCol);${vtxCall}let wp=wSway(bp+fvo.positionOffset,v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);`
      : `let sg=evSk(v,vi);let fvi=G4FieldVertexIn(sg.pos,sg.norm,sg.tan,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,${instExpr},v.vCol);${vtxCall}let dp=sg.pos+fvo.positionOffset;let wp=wSway(xPos(n,dp),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);`;
  }
  if (mode === 'scatter') {
    return vtxWorld
      ? `let bp=r.posScale.xyz+qRot(q,v.position*r.posScale.w);let bn=safeNormalize(qRot(q,v.normal),vec3f(0.0,1.0,0.0));let rt0=qRot(q,v.tangent.xyz);let bt=vec4f(select(vec3f(0.0),safeNormalize(rt0,vec3f(0.0)),dot(rt0,rt0)>1e-8),v.tangent.w);let fvi=G4FieldVertexIn(bp+u_frame.rteOrigin.xyz,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,${instExpr},v.vCol);${vtxCall}let sd=scSeed(r.packed.w);let bd=scBend(r.packed.w);let wp=wSway(bp+fvo.positionOffset,max(v.attr.z,bd*clamp(v.position.y*0.25,0.0,1.0)),max(m.windFlags.x,0.14*bd),m.windFlags.y,sd,u_frame);`
      : `let fvi=G4FieldVertexIn(v.position,v.normal,v.tangent,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,${instExpr},v.vCol);${vtxCall}let dp=v.position+fvo.positionOffset;let wp=scWp(r,q,dp,v.attr,m,u_frame);`;
  }
  return vtxWorld
    ? `let bp=xPos(n,v.position);let bn=xNrm(n,v.normal);let bt=xTan(n,v.tangent);let fvi=G4FieldVertexIn(bp+u_frame.rteOrigin.xyz,bn,bt,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,${instExpr},v.vCol);${vtxCall}let wp=wSway(bp+fvo.positionOffset,v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);`
    : `let fvi=G4FieldVertexIn(v.position,v.normal,v.tangent,v.uv,u_frame.camPosTime.w,u_frame.timeInfo.x,${instExpr},v.vCol);${vtxCall}let dp=v.position+fvo.positionOffset;let wp=wSway(xPos(n,dp),v.attr.z,m.windFlags.x,m.windFlags.y,f32(n.ids.w&1023u)*0.0009765625,u_frame);`;
}

const SCATTER_SHADOW_G1 = `${SCATTER_WGSL}\n@group(1)@binding(0)var<storage,read>scatterRecords:array<CompactScatterRecord>;struct CU{planes:array<vec4f,6>,params:vec4u,cam:vec4f,bnd:vec4f};@group(1)@binding(1)var<uniform>u_cull:CU;`;

/** Build a vertex-displaced shadow WGSL module for `'mesh'`, `'skinned'`, or `'scatter'` (plain or clipped). */
export function buildDisplacedShadowWgsl(fieldWgsl, mode = 'mesh', opts = {}) {
  const m = mode === true ? 'skinned' : mode === false ? 'mesh' : (mode || 'mesh');
  const s = String(fieldWgsl || ''), clip = Boolean(opts?.clip), vtxWorld = opts?.displacementSpace === 'world';
  const vtxCall = buildFieldVertexCall(s, opts), extBind = opts?.extBindWgsl || '';
  const hdr = clip ? SHD_CLIP_H : SHD_H, outT = clip ? 'ShCO' : 'ShO';
  const cullRet = clip ? 'ShCO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1,vec3f(0.0))' : 'ShO(vec4f(2.0,2.0,2.0,1.0),v.uv,0u,v.uv1)';
  const outRet = (mid) => (clip ? `ShCO(shC(wp),v.uv,${mid},v.uv1,wp)` : `ShO(shC(wp),v.uv,${mid},v.uv1)`);
  if (m === 'scatter') {
    const ep = clip ? 'vs_shadow_clip_scatter' : 'vs_shadow_scatter';
    const body = displacedWpBody('scatter', vtxWorld, vtxCall, 'f32(ii)');
    return `${hdr}${SCATTER_SHADOW_G1}${V_COL}\n${extBind}${s}\n@vertex fn ${ep}(v:VertexInCol,@builtin(instance_index)ii:u32)->${outT}{let r=scatterRecords[ii];let nearCut=bitcast<f32>(u_cull.params.y);let offset=r.posScale.xyz-u_cull.cam.xyz;let d2=dot(offset,offset);if(d2<nearCut*nearCut||(u_cull.params.z!=0u&&u_cull.cam.w>0.0&&d2>=u_cull.cam.w*u_cull.cam.w)){return ${cullRet};}let q=uScQ(r);if(u_cull.params.z==0u){if(u_cull.cam.w>0.0&&distance(r.posScale.xyz+qRot(q,u_cull.bnd.xyz*abs(r.posScale.w)),u_cull.cam.xyz)>u_cull.cam.w+max(u_cull.bnd.w*abs(r.posScale.w),0.25)){return ${cullRet};}}let mid=r.packed.z>>16u;let m=materials[mid];${body}return ${outRet('mid')};}`;
  }
  if (m === 'skinned') {
    const ep = clip ? 'vs_shadow_clip_skinned' : 'vs_shadow_mesh_skinned';
    const body = displacedWpBody('skinned', vtxWorld, vtxCall, 'f32(ii)');
    return `${hdr}${SKIN_G1}${SKIN_H}\n${extBind}${s}\n@vertex fn ${ep}(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->${outT}{let n=instances[ii];if((n.ids.z&1u)==0u){return ${cullRet};}let m=materials[n.ids.y];${body}return ${outRet('n.ids.y')};}`;
  }
  const ep = clip ? 'vs_shadow_clip' : 'vs_shadow_mesh';
  const body = displacedWpBody('mesh', vtxWorld, vtxCall, 'f32(ii)');
  return `${hdr}${G1_I}${V_COL}\n${extBind}${s}\n@vertex fn ${ep}(v:VertexInCol,@builtin(instance_index)ii:u32)->${outT}{let n=instances[ii];if((n.ids.z&1u)==0u){return ${cullRet};}let m=materials[n.ids.y];${body}return ${outRet('n.ids.y')};}`;
}

/** Build a vertex-displaced opaque depth-prepass WGSL module (plain or clipped). */
export function buildDisplacedDepthWgsl(fieldWgsl, opts = {}) {
  const s = String(fieldWgsl || ''), clip = Boolean(opts?.clip), vtxWorld = opts?.displacementSpace === 'world';
  const vtxCall = buildFieldVertexCall(s, opts), extBind = opts?.extBindWgsl || '';
  const body = displacedWpBody('mesh', vtxWorld, vtxCall, 'f32(ii)');
  if (clip) {
    return `${SHD_OPAQUE_COMMON_WGSL}${EVAL_CLIP_WGSL}${G0_FM}${G1_I}${V_COL}\n${extBind}${s}\nstruct ZpCO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)@interpolate(flat)mid:u32};
@vertex fn vs_depth_prepass_clip(v:VertexInCol,@builtin(instance_index)ii:u32)->ZpCO{let n=instances[ii];if((n.ids.z&1u)==0u){return ZpCO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),0u);}let m=materials[n.ids.y];${body}return ZpCO(u_frame.viewProj*vec4f(wp,1.0),wp,n.ids.y);}
@fragment fn fs_depth_prepass_clip(i:ZpCO){let m=materials[i.mid];if(evalClip(i.wp,u32(round(max(m.windFlags.z,0.0))),u_frame)){discard;}}`;
  }
  return `${SHD_OPAQUE_COMMON_WGSL}${G0_FM}${G1_I}${V_COL}\n${extBind}${s}\n@vertex fn vs_depth_prepass(v:VertexInCol,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{let n=instances[ii];if((n.ids.z&1u)==0u){return vec4f(2.0,2.0,2.0,1.0);}let m=materials[n.ids.y];${body}return u_frame.viewProj*vec4f(wp,1.0);}`;
}

/** Build a vertex-displaced pick WGSL module for `'mesh'`, `'skinned'`, or `'scatter'`. */
export function buildDisplacedPickWgsl(fieldWgsl, mode = 'mesh', opts = {}) {
  const m = mode === true ? 'skinned' : mode === false ? 'mesh' : (mode || 'mesh');
  const s = String(fieldWgsl || ''), vtxWorld = opts?.displacementSpace === 'world';
  const vtxCall = buildFieldVertexCall(s, opts), extBind = opts?.extBindWgsl || '';
  if (m === 'scatter') {
    const body = displacedWpBody('scatter', vtxWorld, vtxCall, 'f32(ri)');
    return `${PICK_HDR}${G1_SC}${V_COL}${PICK_TAIL}\n${extBind}${s}\n@vertex fn vs_pick_scatter(v:VertexInCol,@builtin(instance_index)ii:u32)->PO{let ri=visibleIndices[ii];let r=scatterRecords[ri];let q=uScQ(r);let mid=r.packed.z>>16u;let m=materials[mid];${body}return PO(u_frame.viewProj*vec4f(wp,1.0),(r.packed.z&65535u)+1048576u+(ri&65535u),v.uv,mid,v.vCol.a,v.uv1,wp);}`;
  }
  if (m === 'skinned') {
    const body = displacedWpBody('skinned', vtxWorld, vtxCall, 'f32(ii)');
    return `${PICK_HDR}${SKIN_G1}${SKIN_H}${PICK_TAIL}\n${extBind}${s}\n@vertex fn vs_pick_mesh_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];if((n.ids.z&1u)==0u){return PO(vec4f(2.0,2.0,2.0,1.0),0u,v.uv,0u,0.0,v.uv1,vec3f(0.0));}let m=materials[n.ids.y];${body}return PO(u_frame.viewProj*vec4f(wp,1.0),n.ids.w,v.uv,n.ids.y,v.vCol.a,v.uv1,wp);}`;
  }
  const body = displacedWpBody('mesh', vtxWorld, vtxCall, 'f32(ii)');
  return `${PICK_HDR}${G1_I}${V_COL}${PICK_TAIL}\n${extBind}${s}\n@vertex fn vs_pick_mesh(v:VertexInCol,@builtin(instance_index)ii:u32)->PO{let n=instances[ii];if((n.ids.z&1u)==0u){return PO(vec4f(2.0,2.0,2.0,1.0),0u,v.uv,0u,0.0,v.uv1,vec3f(0.0));}let m=materials[n.ids.y];${body}return PO(u_frame.viewProj*vec4f(wp,1.0),n.ids.w,v.uv,n.ids.y,v.vCol.a,v.uv1,wp);}`;
}

// WebGPU 1.0 depth-only 1x copy (avoids illegal copyTextureToTexture on depth24plus-stencil8) & sparse MSAA stencil bit-plane resolve.
export const DEPTH_COPY_1X_WGSL = `@group(0)@binding(0)var srcDepth:texture_depth_2d;
@vertex fn vs_depth_copy_1x(@builtin(vertex_index)v:u32)->@builtin(position)vec4f{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return vec4f(p,0.0,1.0);}
@fragment fn fs_depth_copy_1x(@builtin(position)p:vec4f)->@builtin(frag_depth)f32{let sz=vec2i(textureDimensions(srcDepth));return textureLoad(srcDepth,clamp(vec2i(p.xy),vec2i(0),sz-vec2i(1)),0);}`;

export const STENCIL_BIT_RESOLVE_WGSL = `override STENCIL_BIT:u32=1u;
@group(0)@binding(0)var srcStencil:texture_multisampled_2d<u32>;
@vertex fn vs_stencil_bit(@builtin(vertex_index)v:u32)->@builtin(position)vec4f{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return vec4f(p,0.0,1.0);}
@fragment fn fs_stencil_bit(@builtin(position)p:vec4f){let sz=vec2i(textureDimensions(srcStencil));let s=textureLoad(srcStencil,clamp(vec2i(p.xy),vec2i(0),sz-vec2i(1)),0).x;if((s&STENCIL_BIT)==0u){discard;}}`;

// Multi-Attachment MRT PBR shader generator for offscreen renderToTexture({ colorAttachments: [...] }).
const MRT_OUT_EXPR = /* @__PURE__ */ Object.freeze({
  beauty: ['vec4f', 'vec4f(res.rgb,1.0)'],
  normal: ['vec4f', 'vec4f(N*0.5+0.5,rg)'],
  albedo: ['vec4f', 'vec4f(al,ao)'],
  roughness: ['vec4f', 'vec4f(rg,mt,ao,1.0)'],
  depth: ['vec4f', 'vec4f(rzLin(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w),i.clip.z,f32(i.pickId),1.0)'],
  pickId: ['vec4u', 'vec4u(i.pickId,0u,0u,1u)'],
});

export function buildPbrMrtWgsl(semantics = ['beauty', 'normal', 'albedo', 'depth']) {
  const list = Array.isArray(semantics) && semantics.length ? semantics : ['beauty'];
  const fields = list.map((s, k) => `@location(${k})o${k}:${(MRT_OUT_EXPR[s] ?? MRT_OUT_EXPR.beauty)[0]}`).join(',');
  const vals = list.map((s) => (MRT_OUT_EXPR[s] ?? MRT_OUT_EXPR.beauty)[1]).join(',');
  return `${PBR_SHADING_INCLUDE_WGSL}${EVAL_CLIP_WGSL}${MESH_VSOUT}${G1_I}${PBR_M_VS}
struct MrtOut{${fields}};
fn evalMrtCore(i:MeshVsOut,ff:bool,holes:bool)->MrtOut{
let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);
let m=materials[i.materialId];let xF=u32(round(max(m.windFlags.z,0.0)));let mf=u32(round(max(m.windFlags.w,0.0)));
let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let fs=select(1.0,-1.0,!ff&&(xF&1u)!=0u);let Ng=Ng0*fs;
let li=i32(round(m.texMapping.x));let ht=G4_PICTURES&&li>=0;let lu=u32(max(li,0));let ex=(mf&1u)!=0u;let uExt=(mf&16u)!=0u;
let op=select(1.0,f32((mf>>8u)&4095u)/4095.0,(mf&8u)!=0u);let us=max(m.texMapping.y,0.001);let ns=m.texMapping.w;
var ta=vec4f(1.0);var to=vec4f(1.0);var N=Ng;var vT=vec3f(1.0,0.0,0.0);var vB=vec3f(0.0,0.0,1.0);var hasVT=false;
if(G4_KHR_EXT&&dot(i.worldTan.xyz,i.worldTan.xyz)>0.25){hasVT=true;vT=safeNormalize(i.worldTan.xyz-Ng0*dot(i.worldTan.xyz,Ng0),vec3f(1.0,0.0,0.0))*fs;vB=cross(Ng0,vT)*select(1.0,-1.0,i.worldTan.w<0.0);}
if(ht){
  let gx=matSlotUvD(ux,us,i.materialId,0u);let gy=matSlotUvD(uy,us,i.materialId,0u);
  let uv0=matSlotUv(slotPick(i.uv,i.uv1,i.materialId,0u),us,i.materialId,0u,max(max(abs(gx.x),abs(gx.y)),max(abs(gy.x),abs(gy.y))));
  var nxy=vec2f(0.5);
  if(uExt){
    ta=textureSampleGrad(extAlbedoTex,texSampler,uv0,lu,gx,gy);
    if((mf&128u)==0u){to=textureSampleGrad(extOrmTex,texSampler,uv0,lu,gx,gy);}
    if((mf&64u)==0u){nxy=textureSampleGrad(extNormalTex,texSampler,uv0,lu,gx,gy).xy;}
  }else{
    ta=textureSampleGrad(albedoTex,texSampler,uv0,lu,gx,gy);
    if((mf&128u)==0u){to=textureSampleGrad(ormTex,texSampler,uv0,lu,gx,gy);}
    if((mf&64u)==0u){nxy=textureSampleGrad(normalTex,texSampler,uv0,lu,gx,gy).xy;}
  }
  if((mf&64u)==0u){let rn=recN(nxy);var tbn=cotF(Ng,dx,dy,gx,gy);if(G4_KHR_EXT&&hasVT){tbn=mat3x3f(vT,vB,Ng);}N=safeNormalize(tbn*vec3f(rn.xy*ns,max(rn.z,0.05)),Ng);}
}
if(evalClip(i.worldPos,xF,u_frame)){discard;}
if(holes&&m.optics.w>0.001&&clamp(ta.a*op*i.vCol.a,0.0,1.0)<m.optics.w){discard;}
let dnx=dpdx(N);let dny=dpdy(N);let gAa=select(clamp(0.25*max(dot(dnx,dnx),dot(dny,dny)),0.0,0.18),0.0,(xF&16u)!=0u);
let useBvl=(xF&4u)!=0u;
var al=m.baseColorRough.rgb*ta.rgb*select(i.vCol.rgb,vec3f(1.0),useBvl);
var rg=clamp(m.baseColorRough.w*select(select(1.0,mix(0.65,1.35,to.g),ht),to.g,ex&&ht),0.03,0.98);
let mt=clamp(m.metalClearcoat.x*select(select(1.0,mix(0.88,1.06,to.b),ht&&m.metalClearcoat.x>0.5),to.b,ex&&ht),0.0,1.0);
let cv=select(clamp(i.attr.y,0.05,1.0),1.0,(xF&8388608u)!=0u&&i.attr.w< -0.5);let ao=clamp(mix(1.0,to.r,clamp(m.wearCavity.w,0.0,1.0))*mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);
var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if(useBvl){em+=al*(1.0-mt)*i.vCol.rgb*INV_PI;}
if(G4_KHR_EXT&&ht){let kb=i.materialId*16u;if(kb+15u<arrayLength(&matExt)){let kf=u32(round(max(matExt[kb+15u].x,0.0)));let shO=kf&3u;let irO=(kf>>2u)&3u;let mid=i.materialId;
if(shO>0u){let aMx=select(textureNumLayers(albedoTex),textureNumLayers(extAlbedoTex),uExt);if(lu+shO<aMx){let shS=select(0u,5u,(kf&256u)!=0u);let shT=select(10u,9u,(kf&16u)!=0u);let gxS=matSlotUvD(ux,us,mid,shS);let gyS=matSlotUvD(uy,us,mid,shS);let uvS=matSlotUv(slotPick(i.uv,i.uv1,mid,shT),us,mid,shS,max(max(abs(gxS.x),abs(gxS.y)),max(abs(gyS.x),abs(gyS.y))));var s0:vec4f;if(uExt){s0=textureSampleGrad(extAlbedoTex,texSampler,uvS,lu+shO,gxS,gyS);}else{s0=textureSampleGrad(albedoTex,texSampler,uvS,lu+shO,gxS,gyS);}g4_shMap=vec4f(select(vec3f(1.0),s0.rgb,(kf&16u)!=0u),select(1.0,s0.a,(kf&32u)!=0u));}}
if(irO>0u){let oMx=select(textureNumLayers(ormTex),textureNumLayers(extOrmTex),uExt);if(lu+irO<oMx){let irS=select(0u,5u,(kf&512u)!=0u);let irT=select(12u,11u,(kf&64u)!=0u);let gxI=matSlotUvD(ux,us,mid,irS);let gyI=matSlotUvD(uy,us,mid,irS);let uvI=matSlotUv(slotPick(i.uv,i.uv1,mid,irT),us,mid,irS,max(max(abs(gxI.x),abs(gxI.y)),max(abs(gyI.x),abs(gyI.y))));var o0:vec4f;if(uExt){o0=textureSampleGrad(extOrmTex,texSampler,uvI,lu+irO,gxI,gyI);}else{o0=textureSampleGrad(ormTex,texSampler,uvI,lu+irO,gxI,gyI);}g4_irMap=vec2f(select(1.0,o0.r,(kf&64u)!=0u),select(1.0,o0.g,(kf&128u)!=0u));}}}}
let pv=PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.materialId,i.pickId,i.instSeed);
let cr0=clamp(m.metalClearcoat.z,0.02,0.95);let res=shadePbrSurfaceEx(pv,m,Ng,N,dx,dy,ux,uy,al,sqrt(clamp(rg*rg+gAa,0.0009,0.9604)),mt,m.metalClearcoat.y,sqrt(clamp(cr0*cr0+gAa,0.0004,0.9025)),ao,em,vT,vB,hasVT,vec3f(1.0,0.5,1.0));
return MrtOut(${vals});}
@fragment fn fs_pbr_mrt(i:MeshVsOut,@builtin(front_facing)ff:bool)->MrtOut{return evalMrtCore(i,ff,false);}
@fragment fn fs_pbr_mrt_cutout(i:MeshVsOut,@builtin(front_facing)ff:bool)->MrtOut{return evalMrtCore(i,ff,true);}`;
}

export const PBR_MRT_WGSL = /* @__PURE__ */ buildPbrMrtWgsl(['beauty', 'normal', 'albedo', 'depth']);

/** Let the material shader read its uniforms from a buffer, 16 bytes each, instead of the defaults written into it. */
export function withLiveUniforms(wgsl, fields) {
  if (!fields.length) return wgsl;
  const read = { f32: '.x', vec2: '.xy', vec3: '.xyz', vec4: '', bool: '.x>0.5' };
  return `${wgsl.replace(/\bfn\s+g4_default_uniforms\b/, 'fn g4_declared_uniforms')}
@group(2)@binding(0)var<uniform>u_g4f:array<vec4f,${fields.length}>;
fn g4_default_uniforms()->G4FieldUniforms{return G4FieldUniforms(${fields.map((f, k) => `u_g4f[${k}]${read[f.type]}`).join(',')});}`;
}

const VB_SKIN = /* @__PURE__ */ Object.freeze({
  arrayStride: 24, stepMode: 'vertex',
  attributes: [{ shaderLocation: 4, offset: 0, format: 'uint16x4' }, { shaderLocation: 5, offset: 8, format: 'float32x4' }],
});
const makeExtraEnv = ({ mod, pl, b, vbStd, colorUv, depthFormat, BLEND }) => ({
  cp: (layout, code, entryPoint) => () => ({ _c: 1, layout, compute: { module: mod(code), entryPoint } }),
  vb1: [vbStd], vbSC: [vbStd, VB_SKIN, colorUv(6)],
  plShS: pl(b.sh, b.ms), plShSc: pl(b.sh, b.ss), plPS: pl(b.mainScene, b.ms), plPSc: pl(b.mainScene, b.sc),
  plCl: pl(b.cl), plPk: pl(b.pk, b.mi), plPkS: pl(b.pk, b.ms), plPkSc: pl(b.pk, b.sc),
  dsM32: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
  dsR: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'greater-equal' },
  dsA: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
  hdrBl: [{ format: 'rgba16float', blend: BLEND.alpha }], pkT: [{ format: 'r32uint' }],
});

export function registerPostDescribed(described, m, args) {
  if (described.comp) return;
  const { rp, pl, b, swapT } = args, { cp, dsA } = makeExtraEnv(args);
  Object.assign(described, {
    dRes: rp(pl(b.dr), m.DEPTH_RESOLVE_WGSL, 'vs_resolve_depth', 'fs_resolve_depth', { t: [], ds: dsA }),
    gbufRes: rp(pl(b.gbRes), m.GBUF_RESOLVE_WGSL, 'vs_resolve_gbuf', 'fs_resolve_gbuf', { t: [{ format: 'rgba8unorm' }, { format: 'rgb10a2unorm' }] }),
    comp: rp(pl(b.cp), m.COMPOSITE_AGX_WGSL, 'vs_post', 'fs_composite', { t: swapT }),
    ssContact: rp(pl(b.cs), m.SS_CONTACT_SHADOW_WGSL, 'vs_post', 'fs_contact_shadow', { t: [{ format: 'r8unorm' }] }),
    sGen: rp(pl(b.sg), m.SSAO_GEN_WGSL, 'vs_post', 'fs_ssao_gen'),
    sBlr: rp(pl(b.sb), m.SSAO_BLUR_WGSL, 'vs_post', 'fs_ssao_blur'),
    sGenR8: rp(pl(b.sg), m.SSAO_GEN_WGSL, 'vs_post', 'fs_ssao_gen_r8', { t: [{ format: 'r8unorm' }] }),
    sBlrR8: rp(pl(b.sb), m.SSAO_BLUR_WGSL, 'vs_post', 'fs_ssao_blur_r8', { t: [{ format: 'r8unorm' }] }),
    ssr: rp(pl(b.ssr), m.SSR_WGSL, 'vs_post', 'fs_ssr'),
    ssrBlr: rp(pl(b.sb), m.SSR_BLUR_WGSL, 'vs_post', 'fs_ssr_blur'),
    taa: rp(pl(b.taa), m.TAA_WGSL, 'vs_post', 'fs_taa'),
    taaComp: rp(pl(b.taa), m.TAA_WGSL, 'vs_post', 'fs_taa_composite', { t: [{ format: 'rgba16float' }, { format: swapT[0].format }] }),
    bCsDn: cp(pl(b.blDn), m.BLOOM_WGSL, 'cs_bloom_down'),
    bCsUp: cp(pl(b.blUp), m.BLOOM_UP_WGSL, 'cs_bloom_up'),
  });
}

export function registerTransDescribed(described, m, args) {
  if (described.w) return;
  const { rp, pl, b, plP, vbC, dsM, BLEND } = args, { vb1, vbSC, plPS, dsR, hdrBl } = makeExtraEnv(args);
  const plGlass = pl(b.tr, b.mi, b.glass), plWater = pl(b.tr, b.mi, b.water), plGlassS = pl(b.tr, b.ms, b.glass);
  const hdrPre = [{ format: 'rgba16float', blend: BLEND.premultiplied }];
  const addB = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
  const revB = { color: { srcFactor: 'zero', dstFactor: 'one-minus-src', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' } };
  const wbT = [{ format: 'rgba16float', blend: addB }, { format: 'r8unorm', blend: revB }];
  Object.assign(described, {
    w: rp(plWater, m.WATER_WGSL, 'vs_water', 'fs_water', { vb: vb1, ds: dsM, m: 0 }),
    gB: rp(plGlass, m.GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vbC, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 0 }),
    gBCW: rp(plGlass, m.GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vbC, c: 'front', ff: 'cw', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 0 }),
    gF: rp(plGlass, m.GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vbC, c: 'back', ds: dsR, m: 0 }),
    gFCW: rp(plGlass, m.GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vbC, c: 'back', ff: 'cw', ds: dsR, m: 0 }),
    gSB: rp(plGlassS, m.GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_back', { vb: vbSC, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 0 }),
    gSBCW: rp(plGlassS, m.GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_back', { vb: vbSC, c: 'front', ff: 'cw', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 0 }),
    gSF: rp(plGlassS, m.GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_front', { vb: vbSC, c: 'back', ds: dsR, m: 0 }),
    gSFCW: rp(plGlassS, m.GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_front', { vb: vbSC, c: 'back', ff: 'cw', ds: dsR, m: 0 }),
    wboit: rp(plP, m.WBOIT_ACCUM_WGSL, 'vs_pbr_mesh', 'fs_wboit_accum', { vb: vbC, t: wbT, ds: dsR, m: 0 }),
    wboitCW: rp(plP, m.WBOIT_ACCUM_WGSL, 'vs_pbr_mesh', 'fs_wboit_accum', { vb: vbC, ff: 'cw', t: wbT, ds: dsR, m: 0 }),
    wboitS: rp(plPS, m.WBOIT_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_wboit_accum', { vb: vbSC, t: wbT, ds: dsR, m: 0 }),
    wboitSCW: rp(plPS, m.WBOIT_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_wboit_accum', { vb: vbSC, ff: 'cw', t: wbT, ds: dsR, m: 0 }),
    wboitRes: rp(pl(b.wboitRes), m.WBOIT_RESOLVE_WGSL, 'vs_post', 'fs_wboit_resolve', { t: hdrBl }),
    shCatch: rp(plP, m.SHADOW_CATCHER_WGSL, 'vs_pbr_mesh', 'fs_shadow_catcher', { vb: vbC, c: 'back', t: hdrPre, ds: dsR, m: 0 }),
    shCatchCW: rp(plP, m.SHADOW_CATCHER_WGSL, 'vs_pbr_mesh', 'fs_shadow_catcher', { vb: vbC, c: 'back', ff: 'cw', t: hdrPre, ds: dsR, m: 0 }),
    shCatchDS: rp(plP, m.SHADOW_CATCHER_WGSL, 'vs_pbr_mesh', 'fs_shadow_catcher', { vb: vbC, t: hdrPre, ds: dsR, m: 0 }),
  });
}

/** Register lazy skinned, scatter, transparent-blend, clip-shadow, depth-copy, pick & compute pipeline descriptors (moved from eager pipelines.mjs). */
export function registerExtraDescribed(described, args) {
  if (described.pSO) return;
  const { rp, pl, b, plSh, plP, vbC, dsSh, dsM, swapT } = args;
  const { cp, vbSC, plShS, plShSc, plPS, plPSc, plCl, plPk, plPkS, plPkSc, dsM32, dsR, dsA, hdrBl, pkT } = makeExtraEnv(args);
  const cutFs = args.msaa === 4 ? 'fs_pbr_cutout4' : 'fs_pbr_cutout';
  const cutDirectFs = args.msaa > 1 ? 'fs_pbr_cutout_direct' : 'fs_pbr_cutout_direct1';
  Object.assign(described, {
    pTr: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, c: 'back', t: hdrBl, ds: dsR, m: 0 }),
    pTrCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, c: 'back', ff: 'cw', t: hdrBl, ds: dsR, m: 0 }),
    pTrDS: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, t: hdrBl, ds: dsR, m: 0 }),
    pTrDSCW: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, ff: 'cw', t: hdrBl, ds: dsR, m: 0 }),
    shSO: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, c: 'back', ds: dsSh }),
    shSOCW: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, c: 'back', ff: 'cw', ds: dsSh }),
    shSC: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', 'fs_shadow_cutout', { vb: vbSC, t: [], ds: dsSh }),
    shSD: rp(plShS, SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, ds: dsSh }),
    shOClip: rp(plSh, SHADOW_CLIP_WGSL, 'vs_shadow_clip', 'fs_shadow_clip', { vb: vbC, c: 'back', t: [], ds: dsSh }),
    shOCWClip: rp(plSh, SHADOW_CLIP_WGSL, 'vs_shadow_clip', 'fs_shadow_clip', { vb: vbC, c: 'back', ff: 'cw', t: [], ds: dsSh }),
    shCClip: rp(plSh, SHADOW_CLIP_WGSL, 'vs_shadow_clip', 'fs_shadow_clip_cutout', { vb: vbC, t: [], ds: dsSh }),
    shDClip: rp(plSh, SHADOW_CLIP_WGSL, 'vs_shadow_clip', 'fs_shadow_clip', { vb: vbC, t: [], ds: dsSh }),
    shSOClip: rp(plShS, SHADOW_SKINNED_CLIP_WGSL, 'vs_shadow_clip_skinned', 'fs_shadow_clip', { vb: vbSC, c: 'back', t: [], ds: dsSh }),
    shSOCWClip: rp(plShS, SHADOW_SKINNED_CLIP_WGSL, 'vs_shadow_clip_skinned', 'fs_shadow_clip', { vb: vbSC, c: 'back', ff: 'cw', t: [], ds: dsSh }),
    shSCClip: rp(plShS, SHADOW_SKINNED_CLIP_WGSL, 'vs_shadow_clip_skinned', 'fs_shadow_clip_cutout', { vb: vbSC, t: [], ds: dsSh }),
    shSDClip: rp(plShS, SHADOW_SKINNED_CLIP_WGSL, 'vs_shadow_clip_skinned', 'fs_shadow_clip', { vb: vbSC, t: [], ds: dsSh }),
    dCopy1x: rp(pl(b.dCopy), DEPTH_COPY_1X_WGSL, 'vs_depth_copy_1x', 'fs_depth_copy_1x', { t: [], ds: dsA }),
    dCopyToTd: rp(pl(b.dCopy), DEPTH_COPY_1X_WGSL, 'vs_depth_copy_1x', 'fs_depth_copy_1x', { t: [], ds: { format: 'depth24plus-stencil8', depthWriteEnabled: true, depthCompare: 'always' } }),
    shScO: rp(plShSc, SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', null, { vb: vbC, c: 'back', ds: dsSh }),
    shScC: rp(plShSc, SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', 'fs_shadow_cutout', { vb: vbC, t: [], ds: dsSh }),
    shScD: rp(plShSc, SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', null, { vb: vbC, ds: dsSh }),
    pSO: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, c: 'back', ds: dsM, m: 1 }),
    pSOCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, c: 'back', ff: 'cw', ds: dsM, m: 1 }),
    pSC: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', cutFs, { vb: vbSC, ds: dsM, m: 1 }),
    pSD: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, ds: dsM, m: 1 }),
    pSCCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', cutFs, { vb: vbSC, ff: 'cw', ds: dsM, m: 1 }),
    pSDCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, ff: 'cw', ds: dsM, m: 1 }),
    pSTr: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, c: 'back', t: hdrBl, ds: dsR, m: 0 }),
    pSTrCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, c: 'back', ff: 'cw', t: hdrBl, ds: dsR, m: 0 }),
    pSTrDS: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, t: hdrBl, ds: dsR, m: 0 }),
    pSTrDSCW: rp(plPS, PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, ff: 'cw', t: hdrBl, ds: dsR, m: 0 }),
    pScLeaf: rp(plPSc, LEAF_SCATTER_WGSL, 'vs_pbr_scatter', args.msaa === 4 ? 'fs_leaf4' : 'fs_leaf', { vb: vbC, ds: dsM, m: 1 }),
    pScLeafDirect: rp(plPSc, LEAF_SCATTER_WGSL, 'vs_pbr_scatter', args.msaa === 4 ? 'fs_leaf_direct' : 'fs_leaf_direct1', { vb: vbC, t: swapT, ds: dsM, m: args.msaa === 4 ? 2 : 1 }),
    pScO: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vbC, c: 'back', ds: dsM, m: 1 }),
    pScC: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', cutFs, { vb: vbC, ds: dsM, m: 1 }),
    pScD: rp(plPSc, PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vbC, ds: dsM, m: 1 }),
    pScODirect: rp(plPSc, PBR_SCATTER_DIRECT_WGSL, 'vs_pbr_scatter', 'fs_pbr_direct', { vb: vbC, c: 'back', t: swapT, ds: dsM, m: 1 }),
    pScCDirect: rp(plPSc, PBR_SCATTER_DIRECT_WGSL, 'vs_pbr_scatter', cutDirectFs, { vb: vbC, t: swapT, ds: dsM, m: 2 }),
    pScDDirect: rp(plPSc, PBR_SCATTER_DIRECT_WGSL, 'vs_pbr_scatter', 'fs_pbr_direct', { vb: vbC, t: swapT, ds: dsM, m: 1 }),
    cull: cp(plCl, CULL_COMPUTE_WGSL, 'cs_cull_scatter'),
    cl: cp(plCl, CLUSTER_LIGHTS_WGSL, 'cs_cluster_lights'),
    tileLights: cp(pl(b.tileL), ZBIN_TILE_LIGHTS_WGSL, 'cs_tile_light_masks'),
    zPreO: rp(plP, DEPTH_PREPASS_WGSL, 'vs_depth_prepass', null, { vb: vbC, c: 'back', ds: dsM, m: 1 }),
    zPreOCW: rp(plP, DEPTH_PREPASS_WGSL, 'vs_depth_prepass', null, { vb: vbC, c: 'back', ff: 'cw', ds: dsM, m: 1 }),
    zPreD: rp(plP, DEPTH_PREPASS_WGSL, 'vs_depth_prepass', null, { vb: vbC, ds: dsM, m: 1 }),
    zPreOClip: rp(plP, DEPTH_PREPASS_CLIP_WGSL, 'vs_depth_prepass_clip', 'fs_depth_prepass_clip', { vb: vbC, c: 'back', t: [], ds: dsM, m: 1 }),
    zPreOCWClip: rp(plP, DEPTH_PREPASS_CLIP_WGSL, 'vs_depth_prepass_clip', 'fs_depth_prepass_clip', { vb: vbC, c: 'back', ff: 'cw', t: [], ds: dsM, m: 1 }),
    zPreDClip: rp(plP, DEPTH_PREPASS_CLIP_WGSL, 'vs_depth_prepass_clip', 'fs_depth_prepass_clip', { vb: vbC, t: [], ds: dsM, m: 1 }),
    pk: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vbC, c: 'back', t: pkT, ds: dsM32 }),
    pkCW: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vbC, c: 'back', ff: 'cw', t: pkT, ds: dsM32 }),
    pkC: rp(plPk, PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick_cutout', { vb: vbC, t: pkT, ds: dsM32 }),
    pkS: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSC, c: 'back', t: pkT, ds: dsM32 }),
    pkSCW: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSC, c: 'back', ff: 'cw', t: pkT, ds: dsM32 }),
    pkSC: rp(plPkS, PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick_cutout', { vb: vbSC, t: pkT, ds: dsM32 }),
    pkScO: rp(plPkSc, PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick', { vb: vbC, c: 'back', t: pkT, ds: dsM32 }),
    pkScC: rp(plPkSc, PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick_cutout', { vb: vbC, t: pkT, ds: dsM32 }),
  });
}

/** Lazy 1-bit stencil resolve pipeline builder for 4x MSAA rt.dStencilV -> 1x rt.td. */
export function getStencilResolveBitPipe(pipes, bit) {
  const b = bit & 7;
  if (pipes._stBitPipes[b]) return pipes._stBitPipes[b];
  const m = pipes._mod(STENCIL_BIT_RESOLVE_WGSL);
  const mask = 1 << b;
  const face = { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'replace' };
  return (pipes._stBitPipes[b] = pipes.device.createRenderPipeline({
    layout: pipes.device.createPipelineLayout({ bindGroupLayouts: [pipes.layouts.stRes] }),
    vertex: { module: m, entryPoint: 'vs_stencil_bit' },
    fragment: { module: m, entryPoint: 'fs_stencil_bit', targets: [], constants: { STENCIL_BIT: mask } },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus-stencil8', depthWriteEnabled: false, depthCompare: 'always', stencilFront: face, stencilBack: face, stencilWriteMask: mask },
  }));
}

/** Build custom defineMaterial() field pipeline variants inside lazy extra-shaders.mjs (saves eager /gpu Brotli). */
export function buildFieldPipelines(pipes, graph, mode, made, BLEND, injectDdgiWgsl, patchCrowdSkinWgsl, shaderProblem) {
  const d = pipes.device, l = pipes.layouts;
  const addB = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
  const revB = { color: { srcFactor: 'zero', dstFactor: 'one-minus-src', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' } };
  const variants = [
    ['opaque', 'fs_pbr', { format: 'rgba16float' }, true, 'back', pipes.msaa],
    ['cutout', pipes.msaa === 4 ? 'fs_pbr_cutout4' : 'fs_pbr', { format: 'rgba16float' }, true, 'none', pipes.msaa],
    ['blend', 'fs_pbr_blend', { format: 'rgba16float', blend: BLEND.alpha }, false, 'back', 1],
    ['blendDS', 'fs_pbr_blend', { format: 'rgba16float', blend: BLEND.alpha }, false, 'none', 1],
    ['wboit', 'fs_wboit_accum', [{ format: 'rgba16float', blend: addB }, { format: 'r8unorm', blend: revB }], false, 'none', 1],
  ];
  const fields = extractFieldUniforms(graph);
  const lightExtActive = Boolean(pipes.traits >= 0 && (pipes.traits & LIGHT_EXT_BIT_EX));
  const sunVisActive = Boolean(pipes._sunVisActive);
  const extTextures = resolveExtTexSpecs(pipes, graph, made.label, mode);
  made.hasExtTextures = Boolean(graph.textures && (Array.isArray(graph.textures) ? graph.textures.length : Object.keys(graph.textures).length));
  const ov = extTextures._overflow;
  if (ov) {
    const sampledDropped = ov.dropped.filter((raw) => {
      const wn = String(raw).replace(/[^A-Za-z0-9_]/g, '_');
      return (Array.isArray(graph.texturesUsed) && graph.texturesUsed.some((u) => u?.texture === wn))
        || new RegExp(`\\b${wn}\\b`).test(graph.wgsl || '');
    });
    if (sampledDropped.length) {
      made.fail(`external texture(s) [${sampledDropped.join(', ')}] exceed device maxSampledTexturesPerShaderStage=${ov.maxTex} (${ov.maxExt} slot(s) remaining after ${ov.reserved} engine textures: ${ov.reserving}); reduce defineMaterial({ textures }) or disable forceBaseline/light-cookies/strand-DOM.`);
      return Promise.resolve();
    }
  }
  const group2Layout = fields.length || extTextures.length ? getFieldGroup2Layout(d, l, extTextures) : null;
  made.group2Layout = group2Layout;
  made.extTextures = extTextures;
  const dispSpace = graph.displacementSpace ?? graph.vertexCompiled?.displacementSpace;
  d.pushErrorScope?.('validation');
  const code = injectDdgiWgsl(patchCrowdSkinWgsl(buildCustomFieldPbrWgsl(withLiveUniforms(graph.wgsl, fields), mode, {
    ast: graph.ast,
    hasAnalyticalHeightGrad: graph.hasAnalyticalHeightGrad,
    heightGradFn: graph.heightGradFn,
    displacementSpace: dispSpace,
    hasThickness: graph.hasThickness,
    hasClearcoatIor: graph.hasClearcoatIor,
    hasClearcoatNormal: graph.hasClearcoatNormal,
    normalSpace: graph.normalSpace,
    heightUnits: graph.heightUnits,
    extTextures,
    lightExtActive,
    sunVisActive,
  })), pipes.ddgiWgsl);
  const module = rememberShaderCode(d.createShaderModule({ code }), code);
  const groups = [l.mainScene, { mesh: l.mi, skinned: l.ms, scatter: l.sc }[mode], ...(group2Layout ? [group2Layout] : [])];
  const layout = d.createPipelineLayout({ bindGroupLayouts: groups });
  pipes._plGroups?.set(layout, groups);
  const like = pipes.described[{ mesh: 'pO', skinned: 'pSO', scatter: 'pScO' }[mode]];
  const vbMask = (mode === 'mesh' || mode === 'skinned') && code.includes('sMask:vec4f')
    ? { arrayStride: 4, stepMode: 'vertex', attributes: [{ shaderLocation: mode === 'skinned' ? 9 : 8, offset: 0, format: 'unorm8x4' }] }
    : null;
  for (const [variant, entryPoint, target, depthWriteEnabled, cullMode, sampleCount] of variants) {
    for (const [suffix, frontFace] of [['', 'ccw'], ['CW', 'cw']]) {
      const k = made.name(variant + suffix);
      pipes.described[k] = Object.assign((overrideMod = null) => {
        const base = like(), m = overrideMod ?? module;
        return {
          ...base, layout, vertex: { ...base.vertex, module: m, ...(vbMask ? { buffers: [...base.vertex.buffers, vbMask] } : null) }, fragment: { module: m, entryPoint, targets: Array.isArray(target) ? target : [target] },
          primitive: { topology: 'triangle-list', cullMode, frontFace },
          depthStencil: { ...base.depthStencil, depthWriteEnabled },
          multisample: { count: sampleCount },
        };
      }, { fs: entryPoint, code, extTexCount: extTextures.length, label: made.label || made.id });
    }
  }
  if (hasFieldVertex(graph)) {
    const vtxSrc = withLiveUniforms(graph.wgslVertex || graph.wgsl, fields);
    const vtxExt = extTextures.filter((t) => new RegExp(`\\b${t.wgslName}\\b`).test(vtxSrc));
    const vtxExtBind = buildExternalTextureBindingsWgsl(vtxExt, /\bvar<uniform>\s*u_g4f\b/.test(vtxSrc));
    const vtxOpts = { ast: graph.ast, uniforms: graph.uniforms, displacementSpace: dispSpace, extBindWgsl: vtxExtBind };
    const mkLazyMod = (src) => { let modRef = null; return () => (modRef ??= rememberShaderCode(d.createShaderModule({ code: src }), src)); };

    // 1. Displaced shadows (sun + local lamps, plain + clipped)
    const shGroups = [l.sh, { mesh: l.mi, skinned: l.ms, scatter: l.ss }[mode], ...(group2Layout ? [group2Layout] : [])];
    const shLayout = d.createPipelineLayout({ bindGroupLayouts: shGroups });
    pipes._plGroups?.set(shLayout, shGroups);
    const likeSh = pipes.described[{ mesh: 'shO', skinned: 'shSO', scatter: 'shScO' }[mode]];
    const shCode = patchCrowdSkinWgsl(buildDisplacedShadowWgsl(vtxSrc, mode, { ...vtxOpts, clip: false }));
    const shClipCode = patchCrowdSkinWgsl(buildDisplacedShadowWgsl(vtxSrc, mode, { ...vtxOpts, clip: true }));
    const getShMod = mkLazyMod(shCode), getShClipMod = mkLazyMod(shClipCode);
    const shVs = { mesh: 'vs_shadow_mesh', skinned: 'vs_shadow_mesh_skinned', scatter: 'vs_shadow_scatter' }[mode];
    const shClipVs = { mesh: 'vs_shadow_clip', skinned: 'vs_shadow_clip_skinned', scatter: 'vs_shadow_clip_scatter' }[mode];
    const shSpecs = mode === 'scatter'
      ? [['shO', null, 'back', 'ccw'], ['shC', 'fs_shadow_cutout', 'none', 'ccw'], ['shD', null, 'none', 'ccw']]
      : [['shO', null, 'back', 'ccw'], ['shOCW', null, 'back', 'cw'], ['shC', 'fs_shadow_cutout', 'none', 'ccw'], ['shD', null, 'none', 'ccw']];
    for (const [vk, fsEp, cullMode, frontFace] of shSpecs) {
      pipes.described[made.name(vk)] = Object.assign((overrideMod = null) => {
        const base = likeSh(), m = overrideMod ?? getShMod();
        return {
          layout: shLayout,
          vertex: { ...base.vertex, module: m, entryPoint: shVs },
          ...(fsEp ? { fragment: { module: m, entryPoint: fsEp, targets: [] } } : {}),
          primitive: { topology: 'triangle-list', cullMode, frontFace },
          depthStencil: base.depthStencil,
        };
      }, { fs: fsEp, code: shCode });
      const clipFs = fsEp ? 'fs_shadow_clip_cutout' : 'fs_shadow_clip';
      pipes.described[made.name(`${vk}Clip`)] = Object.assign((overrideMod = null) => {
        const base = likeSh(), m = overrideMod ?? getShClipMod();
        return {
          layout: shLayout,
          vertex: { ...base.vertex, module: m, entryPoint: shClipVs },
          fragment: { module: m, entryPoint: clipFs, targets: [] },
          primitive: { topology: 'triangle-list', cullMode, frontFace },
          depthStencil: base.depthStencil,
        };
      }, { fs: clipFs, code: shClipCode });
    }

    // 2. Displaced opaque depth prepass (mesh mode: plain + clipped)
    if (mode === 'mesh') {
      const likeZ = pipes.described.zPreO;
      const zCode = buildDisplacedDepthWgsl(vtxSrc, { ...vtxOpts, clip: false });
      const zClipCode = buildDisplacedDepthWgsl(vtxSrc, { ...vtxOpts, clip: true });
      const getZMod = mkLazyMod(zCode), getZClipMod = mkLazyMod(zClipCode);
      for (const [vk, cullMode, frontFace] of [['zPreO', 'back', 'ccw'], ['zPreOCW', 'back', 'cw'], ['zPreD', 'none', 'ccw']]) {
        pipes.described[made.name(vk)] = Object.assign((overrideMod = null) => {
          const base = likeZ(), m = overrideMod ?? getZMod();
          return {
            layout,
            vertex: { ...base.vertex, module: m, entryPoint: 'vs_depth_prepass' },
            primitive: { topology: 'triangle-list', cullMode, frontFace },
            depthStencil: base.depthStencil,
            multisample: base.multisample,
          };
        }, { fs: null, code: zCode });
        pipes.described[made.name(`${vk}Clip`)] = Object.assign((overrideMod = null) => {
          const base = likeZ(), m = overrideMod ?? getZClipMod();
          return {
            layout,
            vertex: { ...base.vertex, module: m, entryPoint: 'vs_depth_prepass_clip' },
            fragment: { module: m, entryPoint: 'fs_depth_prepass_clip', targets: [] },
            primitive: { topology: 'triangle-list', cullMode, frontFace },
            depthStencil: base.depthStencil,
            multisample: base.multisample,
          };
        }, { fs: 'fs_depth_prepass_clip', code: zClipCode });
      }
    }

    // 3. Displaced picking (mesh, skinned, scatter)
    const pkGroups = [l.pk, { mesh: l.mi, skinned: l.ms, scatter: l.sc }[mode], ...(group2Layout ? [group2Layout] : [])];
    const pkLayout = d.createPipelineLayout({ bindGroupLayouts: pkGroups });
    pipes._plGroups?.set(pkLayout, pkGroups);
    const likePk = pipes.described[{ mesh: 'pk', skinned: 'pkS', scatter: 'pkScO' }[mode]];
    const pkCode = patchCrowdSkinWgsl(buildDisplacedPickWgsl(vtxSrc, mode, vtxOpts));
    const getPkMod = mkLazyMod(pkCode);
    const pkVs = { mesh: 'vs_pick_mesh', skinned: 'vs_pick_mesh_skinned', scatter: 'vs_pick_scatter' }[mode];
    const pkSpecs = mode === 'scatter'
      ? [['pkO', 'fs_pick', 'back', 'ccw'], ['pkC', 'fs_pick_cutout', 'none', 'ccw']]
      : [['pk', 'fs_pick', 'back', 'ccw'], ['pkCW', 'fs_pick', 'back', 'cw'], ['pkC', 'fs_pick_cutout', 'none', 'ccw']];
    for (const [vk, fsEp, cullMode, frontFace] of pkSpecs) {
      pipes.described[made.name(vk)] = Object.assign((overrideMod = null) => {
        const base = likePk(), m = overrideMod ?? getPkMod();
        return {
          layout: pkLayout,
          vertex: { ...base.vertex, module: m, entryPoint: pkVs },
          fragment: { module: m, entryPoint: fsEp, targets: base.fragment.targets },
          primitive: { topology: 'triangle-list', cullMode, frontFace },
          depthStencil: base.depthStencil,
        };
      }, { fs: fsEp, code: pkCode });
    }
  }
  return shaderProblem(d, module).then((why) => { if (why) made.fail(why); });
}
