// @gelatin/engine/gpu/hdri — Radiance HDR (.hdr) RGBE Codec & Baseline WebGPU 1.0 FIS PMREM / GPU L2 SH Baker

import { ANYTHING, numberFrom, readOptions, warnOnce } from '../core/names.mjs';

const TWO_PI = Math.PI * 2;
const MAX_HDR = 65000;
const EXP_LUT = /* @__PURE__ */ (() => {
  const lut = new Float64Array(256);
  for (let e = 1; e < 256; e++) lut[e] = 2 ** (e - 136);
  return lut;
})();
const PIPES = /* @__PURE__ */ new WeakMap();
const CUBE_PIPES = /* @__PURE__ */ new WeakMap();
const CUBE_PIPES_SYNC = /* @__PURE__ */ new WeakMap();

const HEAD_WGSL = `struct HdriParams{dstW:u32,dstH:u32,p2:f32,p3:u32};
@group(0)@binding(0)var<uniform>u_hp:HdriParams;@group(0)@binding(1)var srcTex:texture_2d<f32>;@group(0)@binding(2)var linSamp:sampler;@group(0)@binding(3)var dstTex:texture_storage_2d<rgba16float,write>;
fn eqCl(c:vec3f)->vec3f{return clamp(c,vec3f(0.0),vec3f(65000.0));}
fn eqSmp(uv:vec2f)->vec3f{return eqCl(textureSampleLevel(srcTex,linSamp,uv,0.0).rgb);}
fn eqSmpLod(uv:vec2f,lod:f32)->vec3f{return eqCl(textureSampleLevel(srcTex,linSamp,uv,lod).rgb);}
fn eqPx(g:vec2u)->vec2f{return(vec2f(g)+0.5)/vec2f(f32(u_hp.dstW),f32(u_hp.dstH));}`;

const EQ_WGSL = `const PI:f32=3.14159265359;const TWO_PI:f32=6.28318530718;
fn eqDir(uv:vec2f)->vec3f{let phi=(uv.x-0.5)*TWO_PI;let th=uv.y*PI;let st=sin(th);return vec3f(st*cos(phi),cos(th),st*sin(phi));}
fn eqUv(d:vec3f)->vec2f{let az=select(atan2(d.z,d.x),0.0,abs(d.x)+abs(d.z)<1e-7);return vec2f(fract(az/TWO_PI+0.5),acos(clamp(d.y,-1.0,1.0))/PI);}
fn hms(i:u32,n:u32)->vec2f{return vec2f(f32(i)/f32(n),f32(reverseBits(i))*2.3283064365386963e-10);}
fn eqOnb(nv:vec3f)->mat3x3f{let up=select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(nv.y)>0.999);let tx=normalize(cross(up,nv));return mat3x3f(tx,cross(nv,tx),nv);}`;

const CUBE_FACE_WGSL = `fn faceDirCube(face:u32,u:f32,v:f32)->vec3f{
if(face==0u){return normalize(vec3f(1.0,-v,-u));}
if(face==1u){return normalize(vec3f(-1.0,-v,u));}
if(face==2u){return normalize(vec3f(u,1.0,v));}
if(face==3u){return normalize(vec3f(u,-1.0,-v));}
if(face==4u){return normalize(vec3f(u,-v,1.0));}
return normalize(vec3f(-u,-v,-1.0));}`;

export const HDRI_BLIT_WGSL = `${HEAD_WGSL}
@compute @workgroup_size(8,8,1)fn cs_hdri_blit(@builtin(global_invocation_id)gid:vec3u){if(gid.x>=u_hp.dstW||gid.y>=u_hp.dstH){return;}textureStore(dstTex,vec2i(gid.xy),vec4f(eqSmp(eqPx(gid.xy)),1.0));}`;

// 4-tap box downsample for equirectangular HDR source mip pyramid (eliminates sun-spike fireflies in FIS PMREM!).
export const HDRI_MIP_WGSL = `${HEAD_WGSL}
@compute @workgroup_size(8,8,1)fn cs_hdri_mip(@builtin(global_invocation_id)gid:vec3u){if(gid.x>=u_hp.dstW||gid.y>=u_hp.dstH){return;}
let inv=vec2f(1.0/f32(u_hp.dstW),1.0/f32(u_hp.dstH));let uv=(vec2f(gid.xy)+0.5)*inv;let o=inv*0.25;
let c=0.25*(eqSmp(uv+vec2f(-o.x,-o.y))+eqSmp(uv+vec2f(o.x,-o.y))+eqSmp(uv+vec2f(-o.x,o.y))+eqSmp(uv+vec2f(o.x,o.y)));
textureStore(dstTex,vec2i(gid.xy),vec4f(c,1.0));}`;

// Filtered Importance Sampling (FIS) GGX prefilter over mip-mapped equirectangular HDR source.
export const HDRI_GGX_PREFILTER_WGSL = `${HEAD_WGSL}
${EQ_WGSL}
fn ggxD(ndh:f32,a:f32)->f32{let a2=a*a;let d=ndh*ndh*(a2-1.0)+1.0;return a2/max(PI*d*d,1e-6);}
fn importanceSampleGGX(xi:vec2f,onb:mat3x3f,rg:f32)->vec3f{let a=rg*rg;let a2=a*a;let phi=TWO_PI*xi.x;let ct=sqrt(clamp((1.0-xi.y)/(1.0+(a2-1.0)*xi.y),0.0,1.0));let st=sqrt(max(1.0-ct*ct,0.0));return normalize(onb*vec3f(cos(phi)*st,sin(phi)*st,ct));}
@compute @workgroup_size(8,8,1)fn cs_hdri_prefilter(@builtin(global_invocation_id)gid:vec3u){if(gid.x>=u_hp.dstW||gid.y>=u_hp.dstH){return;}
let nv=eqDir(eqPx(gid.xy));let onb=eqOnb(nv);let rg=clamp(u_hp.p2,0.02,1.0);let cnt=max(u_hp.p3,1u);let a=rg*rg;
let sDim=vec2f(textureDimensions(srcTex,0));let saTexel=4.0*PI/max(sDim.x*sDim.y,64.0);
let maxLod=max(f32(textureNumLevels(srcTex))-1.0,0.0);
var acc=vec3f(0.0);var wSum=0.0;
for(var i=0u;i<cnt;i++){let hv=importanceSampleGGX(hms(i,cnt),onb,rg);let lv=normalize(2.0*dot(nv,hv)*hv-nv);let ndl=max(dot(nv,lv),0.0);
if(ndl>0.0){let ndh=max(dot(nv,hv),1e-4);let pdf=max(ggxD(ndh,a)*0.25,1e-5);let saSmp=1.0/(f32(cnt)*pdf);let lod=clamp(0.5*log2(max(saSmp/saTexel,1.0))+1.0,0.0,maxLod);acc+=eqSmpLod(eqUv(lv),lod)*ndl;wSum+=ndl;}}
textureStore(dstTex,vec2i(gid.xy),vec4f(eqCl(select(vec3f(0.0),acc/max(wSum,1e-5),wSum>1e-5)),1.0));}`;

export const HDRI_IRRADIANCE_WGSL = `${HEAD_WGSL}
${EQ_WGSL}
@compute @workgroup_size(8,8,1)fn cs_hdri_irradiance(@builtin(global_invocation_id)gid:vec3u){if(gid.x>=u_hp.dstW||gid.y>=u_hp.dstH){return;}
let onb=eqOnb(eqDir(eqPx(gid.xy)));let cnt=max(u_hp.p3,1u);let maxLod=max(f32(textureNumLevels(srcTex))-1.0,0.0);let irrLod=clamp(maxLod-3.0,0.0,maxLod);var acc=vec3f(0.0);
for(var i=0u;i<cnt;i++){let xi=hms(i,cnt);let phi=TWO_PI*xi.x;let st=sqrt(clamp(xi.y,0.0,1.0));let ct=sqrt(max(1.0-xi.y,0.0));acc+=eqSmpLod(eqUv(normalize(onb*vec3f(cos(phi)*st,sin(phi)*st,ct))),irrLod);}
textureStore(dstTex,vec2i(gid.xy),vec4f(eqCl(acc/f32(cnt)),1.0));}`;

// Equirectangular -> 6-face Cubemap conversion + mip downsample for Cubemap PMREM FIS source pyramid.
export const HDRI_EQUIRECT_TO_CUBE_WGSL = `struct CubeConvParams{dstSize:u32,srcSize:u32,roughness:f32,samples:u32};
@group(0)@binding(0)var<uniform>u_cc:CubeConvParams;
@group(0)@binding(1)var eqSrc:texture_2d<f32>;
@group(0)@binding(2)var linSamp:sampler;
@group(0)@binding(3)var dstCubeArr:texture_storage_2d_array<rgba16float,write>;
${EQ_WGSL}
${CUBE_FACE_WGSL}
@compute @workgroup_size(8,8,1)fn cs_hdri_eq_to_cube(@builtin(global_invocation_id)gid:vec3u){
if(gid.x>=u_cc.dstSize||gid.y>=u_cc.dstSize||gid.z>=6u){return;}
let uv=((vec2f(gid.xy)+0.5)/f32(u_cc.dstSize))*2.0-1.0;
let d=faceDirCube(gid.z,uv.x,uv.y);
let col=clamp(textureSampleLevel(eqSrc,linSamp,eqUv(d),0.0).rgb,vec3f(0.0),vec3f(65000.0));
textureStore(dstCubeArr,vec2i(gid.xy),i32(gid.z),vec4f(col,1.0));}`;

// 6-face Cubemap 2D-array 4-tap box downsample for rawCubeTex FIS source mip pyramid.
export const HDRI_CUBE_MIP_WGSL = `struct CubeMipParams{dstSize:u32,p1:u32,p2:u32,p3:u32};
@group(0)@binding(0)var<uniform>u_cm:CubeMipParams;
@group(0)@binding(1)var srcCubeArr:texture_2d_array<f32>;
@group(0)@binding(2)var dstCubeArr:texture_storage_2d_array<rgba16float,write>;
@compute @workgroup_size(8,8,1)fn cs_hdri_cube_mip(@builtin(global_invocation_id)gid:vec3u){
if(gid.x>=u_cm.dstSize||gid.y>=u_cm.dstSize||gid.z>=6u){return;}
let sDim=vec2i(textureDimensions(srcCubeArr,0))-vec2i(1);let b=vec2i(gid.xy)*2;let f=i32(gid.z);
let c=0.25*(textureLoad(srcCubeArr,min(b,sDim),f,0).rgb+textureLoad(srcCubeArr,min(b+vec2i(1,0),sDim),f,0).rgb+textureLoad(srcCubeArr,min(b+vec2i(0,1),sDim),f,0).rgb+textureLoad(srcCubeArr,min(b+vec2i(1,1),sDim),f,0).rgb);
textureStore(dstCubeArr,vec2i(gid.xy),f,vec4f(clamp(c,vec3f(0.0),vec3f(65000.0)),1.0));}`;

// Cubemap Filtered Importance Sampling (FIS) GGX PMREM prefilter writing 6-face cubemap array mips.
export const HDRI_CUBE_FIS_PMREM_WGSL = `struct CubePmremParams{dstSize:u32,srcSize:u32,roughness:f32,samples:u32};
@group(0)@binding(0)var<uniform>u_cp:CubePmremParams;
@group(0)@binding(1)var srcCube:texture_cube<f32>;
@group(0)@binding(2)var cubeSamp:sampler;
@group(0)@binding(3)var dstCubeArr:texture_storage_2d_array<rgba16float,write>;
${EQ_WGSL}
${CUBE_FACE_WGSL}
fn ggxNormD(ndh:f32,a:f32)->f32{let a2=a*a;let d=ndh*ndh*(a2-1.0)+1.0;return a2/max(PI*d*d,1e-6);}
fn ggxFisSample(xi:vec2f,onb:mat3x3f,rg:f32)->vec3f{let a=rg*rg;let a2=a*a;let phi=TWO_PI*xi.x;let ct=sqrt(clamp((1.0-xi.y)/(1.0+(a2-1.0)*xi.y),0.0,1.0));let st=sqrt(max(1.0-ct*ct,0.0));return normalize(onb*vec3f(cos(phi)*st,sin(phi)*st,ct));}
@compute @workgroup_size(8,8,1)fn cs_hdri_cube_pmrem(@builtin(global_invocation_id)gid:vec3u){
if(gid.x>=u_cp.dstSize||gid.y>=u_cp.dstSize||gid.z>=6u){return;}
let uv=((vec2f(gid.xy)+0.5)/f32(u_cp.dstSize))*2.0-1.0;
let nv=faceDirCube(gid.z,uv.x,uv.y);
if(u_cp.roughness<=0.01){let c0=clamp(textureSampleLevel(srcCube,cubeSamp,nv,0.0).rgb,vec3f(0.0),vec3f(65000.0));textureStore(dstCubeArr,vec2i(gid.xy),i32(gid.z),vec4f(c0,1.0));return;}
let onb=eqOnb(nv);let rg=clamp(u_cp.roughness,0.02,1.0);let a=rg*rg;let cnt=max(u_cp.samples,1u);
let srcRes=max(f32(u_cp.srcSize),16.0);let saTexel=4.0*PI/(6.0*srcRes*srcRes);
let maxLod=max(f32(textureNumLevels(srcCube))-1.0,0.0);
var acc=vec3f(0.0);var wSum=0.0;
for(var i=0u;i<cnt;i++){
let hv=ggxFisSample(hms(i,cnt),onb,rg);let lv=normalize(2.0*dot(nv,hv)*hv-nv);let ndl=max(dot(nv,lv),0.0);
if(ndl>0.0){let ndh=max(dot(nv,hv),1e-4);let pdf=max(ggxNormD(ndh,a)*0.25,1e-5);let saSmp=1.0/(f32(cnt)*pdf);let lod=clamp(0.5*log2(max(saSmp/saTexel,1.0))+0.5,0.0,maxLod);
acc+=clamp(textureSampleLevel(srcCube,cubeSamp,lv,lod).rgb,vec3f(0.0),vec3f(65000.0))*ndl;wSum+=ndl;}}
let res=select(vec3f(0.0),acc/max(wSum,1e-5),wSum>1e-5);
textureStore(dstCubeArr,vec2i(gid.xy),i32(gid.z),vec4f(res,1.0));}`;

// GPU workgroup-reduced 9-coefficient L2 Spherical Harmonics projection from cubemap (1 KB workgroup shared memory).
export const HDRI_CUBE_L2_SH_WGSL = `@group(0)@binding(0)var srcCube:texture_cube<f32>;
@group(0)@binding(1)var cubeSamp:sampler;
@group(0)@binding(2)var<storage,read_write>shOut:array<vec4f,9>;
var<workgroup>wgAcc:array<vec4f,64>;
const PI:f32=3.14159265359;
${CUBE_FACE_WGSL}
fn shEvalBasis(d:vec3f,k:u32)->f32{
if(k==0u){return 0.282095;}
if(k==1u){return 0.488603*d.y;}
if(k==2u){return 0.488603*d.z;}
if(k==3u){return 0.488603*d.x;}
if(k==4u){return 1.092548*d.x*d.y;}
if(k==5u){return 1.092548*d.y*d.z;}
if(k==6u){return 0.315392*(3.0*d.z*d.z-1.0);}
if(k==7u){return 1.092548*d.x*d.z;}
return 0.546274*(d.x*d.x-d.y*d.y);}
@compute @workgroup_size(64,1,1)fn cs_hdri_cube_sh(@builtin(local_invocation_index)lid:u32,@builtin(workgroup_id)wid:vec3u){
let k=wid.x;if(k>=9u){return;}
let grid=16u;let invG=1.0/f32(grid);
var sum=vec3f(0.0);var wSum=0.0;
for(var idx=lid;idx<6u*grid*grid;idx+=64u){
let face=idx/(grid*grid);let rem=idx%(grid*grid);let iy=rem/grid;let ix=rem%grid;
let u=(f32(ix)+0.5)*invG*2.0-1.0;let v=(f32(iy)+0.5)*invG*2.0-1.0;
let d=faceDirCube(face,u,v);let tmp=1.0+u*u+v*v;let dw=4.0/(sqrt(tmp)*tmp);
let rad=clamp(textureSampleLevel(srcCube,cubeSamp,d,1.0).rgb,vec3f(0.0),vec3f(65000.0));
sum+=rad*(shEvalBasis(d,k)*dw);wSum+=dw;}
wgAcc[lid]=vec4f(sum,wSum);
workgroupBarrier();
for(var s=32u;s>0u;s>>=1u){if(lid<s){wgAcc[lid]+=wgAcc[lid+s];}workgroupBarrier();}
if(lid==0u){let norm=4.0*PI/max(wgAcc[0].w,1e-4);shOut[k]=vec4f(wgAcc[0].xyz*norm,0.0);}}`;

export const HDRI_SH_TO_IRR_WGSL = `@group(0)@binding(0)var<storage,read>shIn:array<vec4f,9>;
@group(0)@binding(1)var dstIrr:texture_storage_2d<rgba16float,write>;
const PI:f32=3.14159265359;const TWO_PI:f32=6.28318530718;
@compute @workgroup_size(8,8,1)fn cs_hdri_sh_to_irr(@builtin(global_invocation_id)gid:vec3u){
if(gid.x>=64u||gid.y>=32u){return;}
let uv=(vec2f(gid.xy)+0.5)/vec2f(64.0,32.0);
let phi=(uv.x-0.5)*TWO_PI;let th=uv.y*PI;let st=sin(th);
let n=vec3f(cos(phi)*st,cos(th),sin(phi)*st);
var c=shIn[0].rgb*0.282095;
c+=(shIn[1].rgb*n.y+shIn[2].rgb*n.z+shIn[3].rgb*n.x)*(0.488603*0.666667);
c+=(shIn[4].rgb*(1.092548*n.x*n.y)+shIn[5].rgb*(1.092548*n.y*n.z)+shIn[6].rgb*(0.315392*(3.0*n.z*n.z-1.0))+shIn[7].rgb*(1.092548*n.x*n.z)+shIn[8].rgb*(0.546274*(n.x*n.x-n.y*n.y)))*0.25;
textureStore(dstIrr,vec2i(gid.xy),vec4f(max(c,vec3f(0.0)),1.0));}`;

/** CPU L2 Spherical Harmonics projection (9 RGB coefficients) for equirectangular float32 RGBA maps. */
export function projectEquirectToL2SH(width, height, rgbaFloat32) {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const sh = new Float32Array(27);
  let wSum = 0;
  for (let y = 0; y < h; y++) {
    const th = ((y + 0.5) / h) * Math.PI;
    const st = Math.sin(th);
    const ct = Math.cos(th);
    const dw = st;
    for (let x = 0; x < w; x++) {
      const phi = ((x + 0.5) / w - 0.5) * TWO_PI;
      const dx = st * Math.cos(phi);
      const dy = ct;
      const dz = st * Math.sin(phi);
      const o = (y * w + x) * 4;
      const r = Math.max(0, Math.min(MAX_HDR, rgbaFloat32[o] || 0));
      const g = Math.max(0, Math.min(MAX_HDR, rgbaFloat32[o + 1] || 0));
      const b = Math.max(0, Math.min(MAX_HDR, rgbaFloat32[o + 2] || 0));
      const basis = [
        0.282095,
        0.488603 * dy,
        0.488603 * dz,
        0.488603 * dx,
        1.092548 * dx * dy,
        1.092548 * dy * dz,
        0.315392 * (3 * dz * dz - 1),
        1.092548 * dx * dz,
        0.546274 * (dx * dx - dy * dy),
      ];
      for (let k = 0; k < 9; k++) {
        const bw = basis[k] * dw;
        sh[k * 3 + 0] += r * bw;
        sh[k * 3 + 1] += g * bw;
        sh[k * 3 + 2] += b * bw;
      }
      wSum += dw;
    }
  }
  const scale = (4 * Math.PI) / Math.max(wSum, 1e-6);
  for (let i = 0; i < 27; i++) sh[i] *= scale;
  return sh;
}

const DEC = /* @__PURE__ */ new TextDecoder();
const toU8 = (v) => v instanceof Uint8Array ? v : v instanceof ArrayBuffer ? new Uint8Array(v) : ArrayBuffer.isView(v) ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : null;
const clampHdr = (v) => v > MAX_HDR ? MAX_HDR : (v > 0 ? v : 0);
const fail = (m) => { throw new Error(`HDR: ${m}`); };

export function isHDR(bytes) {
  const u8 = toU8(bytes);
  if (!u8 || u8.length < 6 || u8[0] !== 35 || u8[1] !== 63) return false;
  const s = DEC.decode(u8.subarray(0, Math.min(10, u8.length)));
  return s.startsWith('#?RADIANCE') || s.startsWith('#?RGBE');
}

const DEFAULT_MAX_HDR_DIM = 8192;
const DEFAULT_MAX_HDR_PIXELS = 67_108_864; // 8192 * 8192

export function parseHDR(input, opts = {}) {
  const u8 = toU8(input);
  if (!isHDR(u8)) fail('magic');

  const maxDim = opts?.maxDim ?? DEFAULT_MAX_HDR_DIM;
  const maxPixels = opts?.maxPixels ?? DEFAULT_MAX_HDR_PIXELS;
  const len = u8.length;
  let pos = 0, exposure = 1, gamma = 1, blank = false, line;
  const nextLine = () => {
    if (pos >= len) return null;
    let e = u8.indexOf(10, pos);
    const next = e < 0 ? len : e + 1;
    if (e < 0) e = len;
    if (e > pos && u8[e - 1] === 13) e--;
    const s = DEC.decode(u8.subarray(pos, e));
    pos = next;
    return s.trim();
  };

  while ((line = nextLine()) !== null) {
    if (!line) { blank = true; break; }
    const eq = line[0] === '#' ? -1 : line.indexOf('=');
    if (eq < 0) continue;
    const k = line.slice(0, eq).trim().toUpperCase(), v = line.slice(eq + 1).trim(), n = +v;
    if (k === 'FORMAT' && v.toLowerCase() !== '32-bit_rle_rgbe') fail(`format ${v}`);
    if (k === 'EXPOSURE' && n > 0 && Number.isFinite(n)) exposure *= n;
    if (k === 'GAMMA' && n > 0 && Number.isFinite(n)) gamma = n;
  }
  if (!blank) fail('header');

  let resLine = '';
  while (!resLine && (line = nextLine()) !== null) resLine = line;
  const m = /^([+-])([XY])\s+(\d+)\s+([+-])([XY])\s+(\d+)$/.exec(resLine);
  if (!m || m[2] === m[5]) fail('size');
  const swapped = m[2] === 'X';
  const width = +(swapped ? m[3] : m[6]), height = +(swapped ? m[6] : m[3]);
  const flipX = (swapped ? m[1] : m[4]) === '-', flipY = (swapped ? m[4] : m[1]) === '+';
  const pixels = width * height;
  if (!(width > 0 && height > 0) || width > maxDim || height > maxDim || !Number.isSafeInteger(pixels) || pixels > maxPixels) {
    fail(`size (${width}x${height} exceeds limit ${maxDim} / ${maxPixels} px)`);
  }

  const scanCount = swapped ? width : height, scanLen = swapped ? height : width;
  // Minimum mathematically possible payload before allocating output Float32Array(width * height * 4)
  const minBytesPerScan = scanLen > 127 ? 8 : 4;
  if (len - pos < scanCount * minBytesPerScan) fail('EOF');

  const ch = [0, 1, 2, 3].map(() => new Uint8Array(scanLen));
  const data = new Float32Array(pixels * 4);

  for (let sc = 0; sc < scanCount; sc++) {
    if (pos + 4 > len) fail('EOF');
    const b0 = u8[pos], b1 = u8[pos + 1], b2 = u8[pos + 2], b3 = u8[pos + 3];
    if (scanLen <= 0x7fff && b0 === 2 && b1 === 2 && !(b2 & 0x80)) {
      if (((b2 << 8) | b3) !== scanLen) fail('RLE');
      pos += 4;
      for (const dst of ch) {
        for (let x = 0; x < scanLen;) {
          if (pos >= len) fail('EOF');
          const cnt = u8[pos++];
          if (cnt > 128) {
            const run = cnt - 128;
            if (pos >= len || x + run > scanLen) fail('RLE');
            dst.fill(u8[pos++], x, x + run);
            x += run;
          } else {
            if (!cnt || pos + cnt > len || x + cnt > scanLen) fail('RLE');
            dst.set(u8.subarray(pos, pos + cnt), x);
            pos += cnt; x += cnt;
          }
        }
      }
    } else {
      for (let x = 0, rs = 0; x < scanLen;) {
        if (pos + 4 > len) fail('EOF');
        const rv = u8[pos++], gv = u8[pos++], bv = u8[pos++], ev = u8[pos++];
        if (rv === 1 && gv === 1 && bv === 1) {
          const run = ev << rs;
          if (!x || x + run > scanLen) fail('RLE');
          for (const dst of ch) dst.fill(dst[x - 1], x, x + run);
          x += run; rs += 8;
        } else {
          ch[0][x] = rv; ch[1][x] = gv; ch[2][x] = bv; ch[3][x] = ev;
          x++; rs = 0;
        }
      }
    }

    for (let i = 0; i < scanLen; i++) {
      const sx = swapped ? sc : i, sy = swapped ? i : sc;
      const o = ((flipY ? height - 1 - sy : sy) * width + (flipX ? width - 1 - sx : sx)) * 4;
      const e = ch[3][i];
      if (!e) data[o] = data[o + 1] = data[o + 2] = 0;
      else {
        const s = EXP_LUT[e];
        for (let c = 0; c < 3; c++) data[o + c] = clampHdr((ch[c][i] + 0.5) * s);
      }
      data[o + 3] = 1;
    }
  }
  return { width, height, data, exposure, gamma };
}

export function encodeHDR(width, height, rgbaFloat32) {
  const w = width | 0, h = height | 0, count = w * h;
  if (w <= 0 || h <= 0 || !rgbaFloat32 || rgbaFloat32.length < count * 4) fail('encode');
  const hdr = `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${h} +X ${w}\n`;
  const out = new Uint8Array(hdr.length + count * 4);
  for (let i = 0; i < hdr.length; i++) out[i] = hdr.charCodeAt(i);
  const posF = (x) => (Number.isFinite(x) && x > 0 ? x : 0);

  for (let i = 0, o = hdr.length; i < count; i++, o += 4) {
    const p = i * 4, rc = posF(rgbaFloat32[p]), gc = posF(rgbaFloat32[p + 1]), bc = posF(rgbaFloat32[p + 2]);
    const v = Math.max(rc, gc, bc);
    if (v < 1e-32) continue;
    let e = Math.floor(Math.log2(v)) + 1, sc = 2 ** -e;
    if (v * sc >= 1) { e++; sc *= 0.5; } else if (v * sc < 0.5) { e--; sc *= 2; }
    let eb = e + 128;
    if (eb <= 0) continue;
    if (eb > 255) { eb = 255; sc = 2 ** -127; }
    const s = sc * 256;
    out[o] = Math.min(255, Math.floor(rc * s));
    out[o + 1] = Math.min(255, Math.floor(gc * s));
    out[o + 2] = Math.min(255, Math.floor(bc * s));
    out[o + 3] = eb;
  }
  return out;
}

export { createProceduralStudioHDRI } from './studio-hdri.mjs';

export function float32ToFloat16Array(f32) {
  const len = f32.length, out = new Uint16Array(len);
  const u32 = f32 instanceof Float32Array && !(f32.byteOffset & 3)
    ? new Uint32Array(f32.buffer, f32.byteOffset, len)
    : new Uint32Array(Float32Array.from(f32).buffer);
  for (let i = 0; i < len; i++) {
    const x = u32[i], s = (x >>> 16) & 0x8000, exp = (x >>> 23) & 0xff, mant = x & 0x7fffff;
    if (exp === 0xff) { out[i] = mant ? 0 : (s | 0x7bff); continue; }
    const e = exp - 112;
    if (e >= 31) out[i] = s | 0x7bff;
    else if (e < -10) out[i] = s;
    else {
      const sub = e <= 0, m = sub ? (mant | 0x800000) : mant, sh = sub ? 14 - e : 13;
      const half = 1 << (sh - 1), lo = m & ((1 << sh) - 1);
      let q = (m >>> sh) + (sub ? 0 : (e << 10));
      if (lo > half || (lo === half && (q & 1))) q++;
      out[i] = s | (q > 0x7bff ? 0x7bff : q);
    }
  }
  return out;
}

const v2d = (t, b = 0, c = 1) => t.createView({ dimension: '2d', baseMipLevel: b, mipLevelCount: c });
const mkTex = (d, w, h, m, usage) => d.createTexture({ size: [w, h, 1], mipLevelCount: m, format: 'rgba16float', usage });
const eqSamp = (d) => d.createSampler({ addressModeU: 'repeat', addressModeV: 'clamp-to-edge', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
const kill = (...xs) => { for (const x of xs) try { x?.destroy(); } catch { /* already gone with its device */ } };

export function createDefaultHdriFallback(device) {
  const blk = new Uint16Array([0, 0, 0, 0x3c00]);
  const mk1 = () => { const t = mkTex(device, 1, 1, 1, 6); device.queue.writeTexture({ texture: t }, blk, { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]); return t; };
  const envTex = mk1(), irrTex = mk1();
  const envView = v2d(envTex);
  return {
    envTex, envView, bgView: envView, irrTex, irrView: v2d(irrTex), sampler: eqSamp(device),
    width: 1, height: 1, mipCount: 1, isActive: false,
    destroy() { kill(envTex, irrTex); },
  };
}

function getHdriPipelines(device) {
  let cached = PIPES.get(device);
  if (cached) return cached;
  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'uniform' } },
      { binding: 1, visibility: 4, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: 4, sampler: { type: 'filtering' } },
      { binding: 3, visibility: 4, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
    ],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const mkP = (code, entryPoint) => device.createComputePipelineAsync({ layout, compute: { module: device.createShaderModule({ code }), entryPoint } });
  cached = Promise.all([
    mkP(HDRI_BLIT_WGSL, 'cs_hdri_blit'),
    mkP(HDRI_MIP_WGSL, 'cs_hdri_mip'),
    mkP(HDRI_GGX_PREFILTER_WGSL, 'cs_hdri_prefilter'),
    mkP(HDRI_IRRADIANCE_WGSL, 'cs_hdri_irradiance'),
  ]).then(([blitPipe, mipPipe, prefilterPipe, irrPipe]) => ({ bgl, blitPipe, mipPipe, prefilterPipe, irrPipe }))
    .catch((e) => { PIPES.delete(device); throw e; });
  PIPES.set(device, cached);
  return cached;
}

function getCubemapPmremPipelines(device) {
  let cached = CUBE_PIPES.get(device);
  if (cached) return cached;
  const C = 4;
  const mkBgl = (entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, visibility: C, ...e })) });
  const stoArr = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } };
  const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };

  const bglEqToCube = mkBgl([
    { buffer: { type: 'uniform' } },
    { texture: { sampleType: 'float', viewDimension: '2d' } },
    { sampler: { type: 'filtering' } },
    stoArr,
  ]);
  const bglCubeMip = mkBgl([
    { buffer: { type: 'uniform' } },
    { texture: { sampleType: 'float', viewDimension: '2d-array' } },
    stoArr,
  ]);
  const bglCubePmrem = mkBgl([
    { buffer: { type: 'uniform' } },
    { texture: { sampleType: 'float', viewDimension: 'cube' } },
    { sampler: { type: 'filtering' } },
    stoArr,
  ]);
  const bglCubeSh = mkBgl([
    { texture: { sampleType: 'float', viewDimension: 'cube' } },
    { sampler: { type: 'filtering' } },
    { buffer: { type: 'storage' } },
  ]);
  const bglShIrr = mkBgl([
    { buffer: { type: 'read-only-storage' } },
    sto2d,
  ]);

  const mkP = (bgl, code, entryPoint) => {
    const desc = {
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: device.createShaderModule({ code }), entryPoint },
    };
    return typeof device.createComputePipelineAsync === 'function'
      ? device.createComputePipelineAsync(desc)
      : Promise.resolve(device.createComputePipeline(desc));
  };

  cached = Promise.all([
    mkP(bglEqToCube, HDRI_EQUIRECT_TO_CUBE_WGSL, 'cs_hdri_eq_to_cube'),
    mkP(bglCubeMip, HDRI_CUBE_MIP_WGSL, 'cs_hdri_cube_mip'),
    mkP(bglCubePmrem, HDRI_CUBE_FIS_PMREM_WGSL, 'cs_hdri_cube_pmrem'),
    mkP(bglCubeSh, HDRI_CUBE_L2_SH_WGSL, 'cs_hdri_cube_sh'),
    mkP(bglShIrr, HDRI_SH_TO_IRR_WGSL, 'cs_hdri_sh_to_irr'),
  ]).then(([eqToCubePipe, cubeMipPipe, cubePmremPipe, cubeShPipe, shIrrPipe]) => ({
    bglEqToCube, bglCubeMip, bglCubePmrem, bglCubeSh, bglShIrr,
    eqToCubePipe, cubeMipPipe, cubePmremPipe, cubeShPipe, shIrrPipe,
  })).catch((e) => { CUBE_PIPES.delete(device); throw e; });
  CUBE_PIPES.set(device, cached);
  return cached;
}

const BAKE = /* @__PURE__ */ (() => ({
  size: ANYTHING,
  mipCount: numberFrom(1),
  samples: numberFrom(8),
  irradianceSamples: numberFrom(16),
  keepBg: ANYTHING,
  cubemap: ANYTHING,
  cubeSize: numberFrom(16),
  computeSH: ANYTHING,
  useFIS: ANYTHING,
}))();

async function resolveHdriSource(source) {
  if (typeof source === 'string') {
    const resp = await fetch(source);
    if (!resp.ok) fail(`fetch ${resp.status}`);
    return parseHDR(await resp.arrayBuffer());
  }
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) return parseHDR(source);
  if (source?.width > 0 && source?.height > 0 && source?.data) return source;
  throw new TypeError('Unsupported HDRI source');
}

/**
 * Bakes a 6-face Cubemap PMREM via Filtered Importance Sampling (FIS) + GPU workgroup-reduced 9-coeff L2 SH irradiance
 * (plus equirectangular compatibility views so mainScene bindings continue working seamlessly).
 */
export async function createCubemapPmremEnvironment(device, source, settings = {}) {
  const opts = readOptions(settings, BAKE, 'createCubemapPmremEnvironment');
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()), t0 = now();
  const parsed = await resolveHdriSource(source);
  const srcW = parsed.width | 0, srcH = parsed.height | 0, need = srcW * srcH * 4;
  if (parsed.data.length < need) fail('pixels');
  const trimmed = parsed.data.length === need ? parsed.data : (parsed.data.subarray ? parsed.data.subarray(0, need) : parsed.data.slice(0, need));
  const u16 = parsed.data instanceof Uint16Array ? trimmed : float32ToFloat16Array(trimmed);
  const shCoeffs = trimmed instanceof Float32Array ? projectEquirectToL2SH(srcW, srcH, trimmed) : null;

  const cubeSize = Math.max(16, (opts.cubeSize ?? 128) | 0);
  const mipCount = Math.max(1, Math.min(opts.mipCount ?? 6, Math.floor(Math.log2(cubeSize)) + 1));
  const ggxS = Math.max(8, (opts.samples ?? 64) | 0);

  const [eqPipes, cubePipes] = await Promise.all([getHdriPipelines(device), getCubemapPmremPipelines(device)]);
  const srcMipCount = Math.max(1, Math.floor(Math.log2(Math.max(srcW, srcH))) + 1);
  const srcTex = mkTex(device, srcW, srcH, srcMipCount, 14);
  device.queue.writeTexture({ texture: srcTex, mipLevel: 0 }, u16, { bytesPerRow: srcW * 8, rowsPerImage: srcH }, [srcW, srcH, 1]);
  const srcView = v2d(srcTex, 0, srcMipCount);

  const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
  const rawCubeMipCount = Math.max(1, Math.floor(Math.log2(cubeSize)) + 1);
  const rawCubeTex = device.createTexture({ size: [cubeSize, cubeSize, 6], mipLevelCount: rawCubeMipCount, format: 'rgba16float', usage: STO });
  const rawCubeMipArrViews = Array.from({ length: rawCubeMipCount }, (_, m) => rawCubeTex.createView({
    dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 6, baseMipLevel: m, mipLevelCount: 1,
  }));
  const rawCubeView = rawCubeTex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: rawCubeMipCount });

  const pmremCubeTex = device.createTexture({ size: [cubeSize, cubeSize, 6], mipLevelCount: mipCount, format: 'rgba16float', usage: STO });
  const pmremCubeView = pmremCubeTex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: mipCount });
  const pmremMipArrViews = Array.from({ length: mipCount }, (_, m) => pmremCubeTex.createView({
    dimension: '2d-array',
    baseArrayLayer: 0,
    arrayLayerCount: 6,
    baseMipLevel: m,
    mipLevelCount: 1,
  }));

  const envW = Math.max(64, cubeSize * 2), envH = Math.max(32, cubeSize);
  const envTex = mkTex(device, envW, envH, mipCount, 14);
  const irrTex = mkTex(device, 64, 32, 1, 12);
  const shBuf = device.createBuffer({ size: 9 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });

  const sampler = eqSamp(device);
  const cubeSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });

  const srcMipSlots = Math.max(0, srcMipCount - 1);
  const cubeMipSlots = Math.max(0, rawCubeMipCount - 1);
  const totalSlots = 1 + mipCount + mipCount + srcMipSlots + cubeMipSlots;
  const uniData = new ArrayBuffer(totalSlots * 256);
  const setSlot = (s, u0, u1, f2, u3) => {
    const u32 = new Uint32Array(uniData, s * 256, 4);
    const f32 = new Float32Array(uniData, s * 256, 4);
    u32[0] = u0; u32[1] = u1; f32[2] = f2; u32[3] = u3;
  };
  setSlot(0, cubeSize, srcW, 0, 0);
  for (let m = 0; m < mipCount; m++) {
    setSlot(1 + m, Math.max(1, cubeSize >> m), cubeSize, mipCount > 1 ? m / (mipCount - 1) : 0, m === 0 ? 1 : ggxS);
  }
  const eqBaseSlot = 1 + mipCount;
  setSlot(eqBaseSlot, envW, envH, 0, 0);
  for (let m = 1; m < mipCount; m++) {
    setSlot(eqBaseSlot + m, Math.max(1, envW >> m), Math.max(1, envH >> m), m / (mipCount - 1), ggxS);
  }
  const srcMipBase = eqBaseSlot + mipCount;
  for (let m = 1; m < srcMipCount; m++) {
    setSlot(srcMipBase + m - 1, Math.max(1, srcW >> m), Math.max(1, srcH >> m), 0, 0);
  }
  const cubeMipBase = srcMipBase + srcMipSlots;
  for (let m = 1; m < rawCubeMipCount; m++) {
    setSlot(cubeMipBase + m - 1, Math.max(1, cubeSize >> m), 0, 0, 0);
  }

  const uniBuf = device.createBuffer({ size: uniData.byteLength, usage: 72 });
  device.queue.writeBuffer(uniBuf, 0, uniData);

  const enc = device.createCommandEncoder();
  // 0. Build equirectangular source mip pyramid (1 pass/mip -> zero sync-scope hazards, firefly-free FIS!).
  for (let m = 1; m < srcMipCount; m++) {
    const mw = Math.max(1, srcW >> m), mh = Math.max(1, srcH >> m);
    const mp = enc.beginComputePass();
    mp.setPipeline(eqPipes.mipPipe);
    mp.setBindGroup(0, device.createBindGroup({
      layout: eqPipes.bgl,
      entries: [
        { binding: 0, resource: { buffer: uniBuf, offset: (srcMipBase + m - 1) * 256, size: 16 } },
        { binding: 1, resource: v2d(srcTex, m - 1, 1) },
        { binding: 2, resource: sampler },
        { binding: 3, resource: v2d(srcTex, m, 1) },
      ],
    }));
    mp.dispatchWorkgroups(Math.ceil(mw / 8), Math.ceil(mh / 8), 1);
    mp.end();
  }

  // 1. Equirect -> raw 6-face cubemap mip 0, then generate rawCubeTex mip pyramid.
  const pEq = enc.beginComputePass();
  pEq.setPipeline(cubePipes.eqToCubePipe);
  pEq.setBindGroup(0, device.createBindGroup({
    layout: cubePipes.bglEqToCube,
    entries: [
      { binding: 0, resource: { buffer: uniBuf, offset: 0, size: 16 } },
      { binding: 1, resource: srcView },
      { binding: 2, resource: sampler },
      { binding: 3, resource: rawCubeMipArrViews[0] },
    ],
  }));
  pEq.dispatchWorkgroups(Math.ceil(cubeSize / 8), Math.ceil(cubeSize / 8), 6);
  pEq.end();

  for (let m = 1; m < rawCubeMipCount; m++) {
    const sz = Math.max(1, cubeSize >> m);
    const mp = enc.beginComputePass();
    mp.setPipeline(cubePipes.cubeMipPipe);
    mp.setBindGroup(0, device.createBindGroup({
      layout: cubePipes.bglCubeMip,
      entries: [
        { binding: 0, resource: { buffer: uniBuf, offset: (cubeMipBase + m - 1) * 256, size: 16 } },
        { binding: 1, resource: rawCubeMipArrViews[m - 1] },
        { binding: 2, resource: rawCubeMipArrViews[m] },
      ],
    }));
    mp.dispatchWorkgroups(Math.ceil(sz / 8), Math.ceil(sz / 8), 6);
    mp.end();
  }

  const pass = enc.beginComputePass();

  // 2. Cubemap FIS GGX PMREM across all mip levels.
  pass.setPipeline(cubePipes.cubePmremPipe);
  for (let m = 0; m < mipCount; m++) {
    const sz = Math.max(1, cubeSize >> m);
    pass.setBindGroup(0, device.createBindGroup({
      layout: cubePipes.bglCubePmrem,
      entries: [
        { binding: 0, resource: { buffer: uniBuf, offset: (1 + m) * 256, size: 16 } },
        { binding: 1, resource: rawCubeView },
        { binding: 2, resource: cubeSampler },
        { binding: 3, resource: pmremMipArrViews[m] },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(sz / 8), Math.ceil(sz / 8), 6);
  }

  // 3. GPU workgroup-reduced 9-coeff L2 Spherical Harmonics + 64x32 irradiance map reconstruction.
  pass.setPipeline(cubePipes.cubeShPipe);
  pass.setBindGroup(0, device.createBindGroup({
    layout: cubePipes.bglCubeSh,
    entries: [
      { binding: 0, resource: rawCubeView },
      { binding: 1, resource: cubeSampler },
      { binding: 2, resource: { buffer: shBuf } },
    ],
  }));
  pass.dispatchWorkgroups(9, 1, 1);

  pass.setPipeline(cubePipes.shIrrPipe);
  pass.setBindGroup(0, device.createBindGroup({
    layout: cubePipes.bglShIrr,
    entries: [
      { binding: 0, resource: { buffer: shBuf } },
      { binding: 1, resource: v2d(irrTex, 0) },
    ],
  }));
  pass.dispatchWorkgroups(64 / 8, 32 / 8, 1);

  // 4. Equirectangular compatibility mips via FIS prefilter.
  pass.setPipeline(eqPipes.blitPipe);
  pass.setBindGroup(0, device.createBindGroup({
    layout: eqPipes.bgl,
    entries: [
      { binding: 0, resource: { buffer: uniBuf, offset: eqBaseSlot * 256, size: 16 } },
      { binding: 1, resource: srcView },
      { binding: 2, resource: sampler },
      { binding: 3, resource: v2d(envTex, 0) },
    ],
  }));
  pass.dispatchWorkgroups(Math.ceil(envW / 8), Math.ceil(envH / 8), 1);

  if (mipCount > 1) {
    pass.setPipeline(eqPipes.prefilterPipe);
    for (let m = 1; m < mipCount; m++) {
      const mw = Math.max(1, envW >> m), mh = Math.max(1, envH >> m);
      pass.setBindGroup(0, device.createBindGroup({
        layout: eqPipes.bgl,
        entries: [
          { binding: 0, resource: { buffer: uniBuf, offset: (eqBaseSlot + m) * 256, size: 16 } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: sampler },
          { binding: 3, resource: v2d(envTex, m) },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(mw / 8), Math.ceil(mh / 8), 1);
    }
  }
  pass.end();

  const keepBg = Boolean(opts.keepBg) && srcW > envW;
  device.queue.submit([enc.finish()]);
  const bakeTimeMs = now() - t0;
  device.queue.onSubmittedWorkDone?.().then(() => (keepBg ? kill(rawCubeTex, uniBuf) : kill(srcTex, rawCubeTex, uniBuf)));

  const envView = v2d(envTex, 0, mipCount);
  return {
    envTex, envView,
    bgTex: keepBg ? srcTex : null,
    bgView: keepBg ? srcView : envView,
    irrTex, irrView: v2d(irrTex),
    cubeTex: pmremCubeTex, cubeView: pmremCubeView,
    shBuffer: shBuf, shCoeffs,
    sampler, cubeSampler,
    width: envW, height: envH, cubeSize,
    bgWidth: keepBg ? srcW : envW, bgHeight: keepBg ? srcH : envH,
    mipCount, isActive: true, bakeTimeMs, pmremMode: 'cubemap-fis',
    destroy() { kill(envTex, irrTex, pmremCubeTex, shBuf, rawCubeTex, uniBuf, keepBg ? srcTex : null); },
  };
}

export async function createHdriEnvironment(device, source, settings = {}) {
  const opts = readOptions(settings, BAKE, 'setHDRI');
  if (opts.cubemap || opts.computeSH) {
    return createCubemapPmremEnvironment(device, source, settings);
  }
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()), t0 = now();
  const parsed = await resolveHdriSource(source);

  const srcW = parsed.width | 0, srcH = parsed.height | 0, need = srcW * srcH * 4;
  if (parsed.data.length < need) fail('pixels');
  const trimmed = parsed.data.length === need ? parsed.data : (parsed.data.subarray ? parsed.data.subarray(0, need) : parsed.data.slice(0, need));
  const u16 = parsed.data instanceof Uint16Array ? trimmed : float32ToFloat16Array(trimmed);

  const pipes = await getHdriPipelines(device);
  const sz = opts.size;
  let p2 = 1; while (p2 < srcW && p2 < 4096) p2 <<= 1;
  const envW = Math.max(32, (Array.isArray(sz) ? sz[0] : sz > 0 ? sz : Math.max(256, Math.min(512, p2))) | 0);
  const envH = Math.max(16, (Array.isArray(sz) ? sz[1] : sz > 0 ? envW >> 1 : Math.max(128, envW >> 1)) | 0);
  const mipCount = Math.max(1, Math.min(opts.mipCount ?? 6, Math.floor(Math.log2(Math.max(envW, envH))) + 1));
  const irrW = 64, irrH = 32, ggxS = Math.max(8, (opts.samples ?? 64) | 0), irrS = Math.max(16, (opts.irradianceSamples ?? 128) | 0);

  const srcMipCount = Math.max(1, Math.floor(Math.log2(Math.max(srcW, srcH))) + 1);
  const srcTex = mkTex(device, srcW, srcH, srcMipCount, 14);
  device.queue.writeTexture({ texture: srcTex, mipLevel: 0 }, u16, { bytesPerRow: srcW * 8, rowsPerImage: srcH }, [srcW, srcH, 1]);
  const srcView = v2d(srcTex, 0, srcMipCount);
  const envTex = mkTex(device, envW, envH, mipCount, 14);
  const irrTex = mkTex(device, irrW, irrH, 1, 12);
  const sampler = eqSamp(device);

  const srcMipSlots = Math.max(0, srcMipCount - 1);
  const uniData = new ArrayBuffer((mipCount + 1 + srcMipSlots) * 256);
  const setSlot = (s, w, h, f2, u3) => {
    const u32 = new Uint32Array(uniData, s * 256, 4);
    u32[0] = w; u32[1] = h; new Float32Array(uniData, s * 256 + 8, 1)[0] = f2; u32[3] = u3;
  };
  setSlot(0, envW, envH, 0, 0);
  for (let m = 1; m < mipCount; m++) setSlot(m, Math.max(1, envW >> m), Math.max(1, envH >> m), m / (mipCount - 1), ggxS);
  setSlot(mipCount, irrW, irrH, 0, irrS);
  const srcMipBase = mipCount + 1;
  for (let m = 1; m < srcMipCount; m++) setSlot(srcMipBase + m - 1, Math.max(1, srcW >> m), Math.max(1, srcH >> m), 0, 0);

  const uniBuf = device.createBuffer({ size: uniData.byteLength, usage: 72 });
  device.queue.writeBuffer(uniBuf, 0, uniData);

  const enc = device.createCommandEncoder();
  // Generate box-filtered source mip pyramid BEFORE FIS prefilter (eliminates 40,000-nit solar fireflies on rough PBR!).
  for (let m = 1; m < srcMipCount; m++) {
    const mw = Math.max(1, srcW >> m), mh = Math.max(1, srcH >> m);
    const mp = enc.beginComputePass();
    mp.setPipeline(pipes.mipPipe);
    mp.setBindGroup(0, device.createBindGroup({
      layout: pipes.bgl,
      entries: [
        { binding: 0, resource: { buffer: uniBuf, offset: (srcMipBase + m - 1) * 256, size: 16 } },
        { binding: 1, resource: v2d(srcTex, m - 1, 1) },
        { binding: 2, resource: sampler },
        { binding: 3, resource: v2d(srcTex, m, 1) },
      ],
    }));
    mp.dispatchWorkgroups(Math.ceil(mw / 8), Math.ceil(mh / 8), 1);
    mp.end();
  }
  const run = (pipe, jobs) => {
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    for (const [slot, dstV, w, h] of jobs) {
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipes.bgl,
        entries: [
          { binding: 0, resource: { buffer: uniBuf, offset: slot * 256, size: 16 } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: sampler },
          { binding: 3, resource: dstV },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
    }
    pass.end();
  };

  run(pipes.blitPipe, [[0, v2d(envTex, 0), envW, envH]]);
  if (mipCount > 1) {
    const mips = [];
    for (let m = 1; m < mipCount; m++) mips.push([m, v2d(envTex, m), Math.max(1, envW >> m), Math.max(1, envH >> m)]);
    run(pipes.prefilterPipe, mips);
  }
  run(pipes.irrPipe, [[mipCount, v2d(irrTex, 0), irrW, irrH]]);

  const keepBg = Boolean(opts.keepBg) && srcW > envW;
  device.queue.submit([enc.finish()]);
  const bakeTimeMs = now() - t0;
  device.queue.onSubmittedWorkDone?.().then(() => (keepBg ? kill(uniBuf) : kill(srcTex, uniBuf)));

  const envView = v2d(envTex, 0, mipCount);
  return {
    envTex, envView, bgTex: keepBg ? srcTex : null, bgView: keepBg ? srcView : envView,
    irrTex, irrView: v2d(irrTex), sampler,
    width: envW, height: envH, bgWidth: keepBg ? srcW : envW, bgHeight: keepBg ? srcH : envH,
    mipCount, isActive: true, bakeTimeMs,
    destroy() { kill(envTex, irrTex, keepBg ? srcTex : null); },
  };
}

const CUBE_COPY0_WGSL = `struct CubeCopy0{dstSize:u32,p1:u32,p2:u32,p3:u32};
@group(0)@binding(0)var<uniform>u_c0:CubeCopy0;
@group(0)@binding(1)var srcArr:texture_2d_array<f32>;
@group(0)@binding(2)var dstArr:texture_storage_2d_array<rgba16float,write>;
@compute @workgroup_size(8,8,1)fn cs_hdri_cube_copy0(@builtin(global_invocation_id)gid:vec3u){
if(gid.x>=u_c0.dstSize||gid.y>=u_c0.dstSize||gid.z>=6u){return;}
let c=clamp(textureLoad(srcArr,vec2i(gid.xy),i32(gid.z),0).rgb,vec3f(0.0),vec3f(65000.0));
textureStore(dstArr,vec2i(gid.xy),i32(gid.z),vec4f(c,1.0));}`;

function getCubemapPmremPipelinesSync(device) {
  let cached = CUBE_PIPES_SYNC.get(device);
  if (cached) return cached;
  const C = 4;
  const mkBgl = (entries) => device.createBindGroupLayout({ entries: entries.map((e, binding) => ({ binding, visibility: C, ...e })) });
  const stoArr = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } };
  const bglCubeMip = mkBgl([
    { buffer: { type: 'uniform' } },
    { texture: { sampleType: 'float', viewDimension: '2d-array' } },
    stoArr,
  ]);
  const bglCubePmrem = mkBgl([
    { buffer: { type: 'uniform' } },
    { texture: { sampleType: 'float', viewDimension: 'cube' } },
    { sampler: { type: 'filtering' } },
    stoArr,
  ]);
  const bglCubeSh = mkBgl([
    { texture: { sampleType: 'float', viewDimension: 'cube' } },
    { sampler: { type: 'filtering' } },
    { buffer: { type: 'storage' } },
  ]);
  const mkP = (bgl, code, entryPoint) => device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    compute: { module: device.createShaderModule({ code }), entryPoint },
  });
  cached = {
    bglCubeMip, bglCubePmrem, bglCubeSh,
    cubeCopy0Pipe: mkP(bglCubeMip, CUBE_COPY0_WGSL, 'cs_hdri_cube_copy0'),
    cubeMipPipe: mkP(bglCubeMip, HDRI_CUBE_MIP_WGSL, 'cs_hdri_cube_mip'),
    cubePmremPipe: mkP(bglCubePmrem, HDRI_CUBE_FIS_PMREM_WGSL, 'cs_hdri_cube_pmrem'),
    cubeShPipe: mkP(bglCubeSh, HDRI_CUBE_L2_SH_WGSL, 'cs_hdri_cube_sh'),
    cubeSampler: device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' }),
  };
  CUBE_PIPES_SYNC.set(device, cached);
  return cached;
}

/**
 * Prefilters an existing 6-layer cubemap `GPUTexture` on the GPU using Gelatin's canonical
 * `HDRI_CUBE_MIP_WGSL` + `HDRI_CUBE_FIS_PMREM_WGSL` + `HDRI_CUBE_L2_SH_WGSL` compute shaders.
 * Runs synchronously on the GPU command queue; optional `computeSH` also schedules non-blocking CPU readback into `shCoefficients`.
 */
export function prefilterCubemapTexture(device, rawCubeTex, opts = {}) {
  const cubeSize = Math.max(1, (rawCubeTex.width ?? opts.size ?? 128) | 0);
  const fullMips = Math.max(1, Math.floor(Math.log2(cubeSize)) + 1);
  const wantPmrem = opts.pmrem !== false;
  const wantMipmaps = Boolean(opts.mipmaps || wantPmrem || opts.computeSH);
  const wantSh = Boolean(opts.computeSH);
  const mipCount = Math.max(1, Math.min((opts.mipCount ?? 6) | 0, fullMips));
  const ggxSamples = Math.max(8, (opts.samples ?? 64) | 0);
  const pipes = getCubemapPmremPipelinesSync(device);
  const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;

  const canReuseRaw = rawCubeTex.format === 'rgba16float'
    && (rawCubeTex.mipLevelCount ?? rawCubeTex._mipLevelCount ?? 1) >= fullMips
    && ((rawCubeTex.usage ?? 0) & GPUTextureUsage.STORAGE_BINDING) !== 0;

  const srcTex = canReuseRaw
    ? rawCubeTex
    : device.createTexture({ size: [cubeSize, cubeSize, 6], mipLevelCount: fullMips, format: 'rgba16float', usage: STO | GPUTextureUsage.COPY_DST });
  const ownsSrc = srcTex !== rawCubeTex;
  const srcMipArrViews = Array.from({ length: fullMips }, (_, m) => srcTex.createView({
    dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 6, baseMipLevel: m, mipLevelCount: 1,
  }));
  const srcCubeView = srcTex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: fullMips });

  const pmremTex = wantPmrem
    ? (opts.pmremTexture && opts.pmremTexture.width === cubeSize && opts.pmremTexture.height === cubeSize
      && (opts.pmremTexture.mipLevelCount ?? opts.pmremTexture._mipLevelCount ?? 1) === mipCount
      ? opts.pmremTexture
      : device.createTexture({ size: [cubeSize, cubeSize, 6], mipLevelCount: mipCount, format: 'rgba16float', usage: STO | GPUTextureUsage.COPY_SRC }))
    : null;
  if (pmremTex) pmremTex._mipLevelCount = mipCount;
  const pmremCubeView = pmremTex ? pmremTex.createView({ dimension: 'cube', baseMipLevel: 0, mipLevelCount: mipCount }) : null;
  const pmremMipArrViews = pmremTex
    ? Array.from({ length: mipCount }, (_, m) => pmremTex.createView({
      dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 6, baseMipLevel: m, mipLevelCount: 1,
    }))
    : null;

  const mipSlots = wantMipmaps ? Math.max(0, fullMips - 1) : 0;
  const pmremSlots = wantPmrem ? mipCount : 0;
  const totalSlots = 1 + mipSlots + pmremSlots;
  const uniData = new ArrayBuffer(totalSlots * 256);
  const setSlot = (s, u0, u1, f2, u3) => {
    const u32 = new Uint32Array(uniData, s * 256, 4);
    const f32 = new Float32Array(uniData, s * 256, 4);
    u32[0] = u0; u32[1] = u1; f32[2] = f2; u32[3] = u3;
  };
  setSlot(0, cubeSize, 0, 0, 0);
  for (let m = 1; m < fullMips && wantMipmaps; m++) setSlot(m, Math.max(1, cubeSize >> m), 0, 0, 0);
  const pmremBase = 1 + mipSlots;
  for (let m = 0; m < pmremSlots; m++) {
    setSlot(pmremBase + m, Math.max(1, cubeSize >> m), cubeSize, mipCount > 1 ? m / (mipCount - 1) : 0, m === 0 ? 1 : ggxSamples);
  }
  const uniBuf = device.createBuffer({ size: uniData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(uniBuf, 0, uniData);

  const enc = device.createCommandEncoder();
  if (ownsSrc) {
    const rawArr0 = rawCubeTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 6, baseMipLevel: 0, mipLevelCount: 1 });
    const cp = enc.beginComputePass();
    cp.setPipeline(pipes.cubeCopy0Pipe);
    cp.setBindGroup(0, device.createBindGroup({
      layout: pipes.bglCubeMip,
      entries: [
        { binding: 0, resource: { buffer: uniBuf, offset: 0, size: 16 } },
        { binding: 1, resource: rawArr0 },
        { binding: 2, resource: srcMipArrViews[0] },
      ],
    }));
    cp.dispatchWorkgroups(Math.ceil(cubeSize / 8), Math.ceil(cubeSize / 8), 6);
    cp.end();
  }

  if (wantMipmaps) {
    for (let m = 1; m < fullMips; m++) {
      const sz = Math.max(1, cubeSize >> m);
      const mp = enc.beginComputePass();
      mp.setPipeline(pipes.cubeMipPipe);
      mp.setBindGroup(0, device.createBindGroup({
        layout: pipes.bglCubeMip,
        entries: [
          { binding: 0, resource: { buffer: uniBuf, offset: m * 256, size: 16 } },
          { binding: 1, resource: srcMipArrViews[m - 1] },
          { binding: 2, resource: srcMipArrViews[m] },
        ],
      }));
      mp.dispatchWorkgroups(Math.ceil(sz / 8), Math.ceil(sz / 8), 6);
      mp.end();
    }
  }

  let shBuf = null;
  let shReadBuf = null;
  let shCoefficients = null;
  let shReady = null;
  if (wantPmrem || wantSh) {
    const pass = enc.beginComputePass();
    if (wantPmrem) {
      pass.setPipeline(pipes.cubePmremPipe);
      for (let m = 0; m < mipCount; m++) {
        const sz = Math.max(1, cubeSize >> m);
        pass.setBindGroup(0, device.createBindGroup({
          layout: pipes.bglCubePmrem,
          entries: [
            { binding: 0, resource: { buffer: uniBuf, offset: (pmremBase + m) * 256, size: 16 } },
            { binding: 1, resource: srcCubeView },
            { binding: 2, resource: pipes.cubeSampler },
            { binding: 3, resource: pmremMipArrViews[m] },
          ],
        }));
        pass.dispatchWorkgroups(Math.ceil(sz / 8), Math.ceil(sz / 8), 6);
      }
    }
    if (wantSh) {
      shBuf = device.createBuffer({ size: 9 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      shCoefficients = new Float32Array(27);
      pass.setPipeline(pipes.cubeShPipe);
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipes.bglCubeSh,
        entries: [
          { binding: 0, resource: srcCubeView },
          { binding: 1, resource: pipes.cubeSampler },
          { binding: 2, resource: { buffer: shBuf } },
        ],
      }));
      pass.dispatchWorkgroups(9, 1, 1);
    }
    pass.end();
    if (wantSh && opts.readbackSH !== false) {
      shReadBuf = device.createBuffer({ size: 9 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyBufferToBuffer(shBuf, 0, shReadBuf, 0, 9 * 16);
    }
  }

  device.queue.submit([enc.finish()]);
  if (shReadBuf) {
    shReady = shReadBuf.mapAsync(GPUMapMode.READ).then(() => {
      const f = new Float32Array(shReadBuf.getMappedRange(0, 9 * 16));
      for (let k = 0; k < 9; k++) {
        shCoefficients[k * 3 + 0] = f[k * 4 + 0];
        shCoefficients[k * 3 + 1] = f[k * 4 + 1];
        shCoefficients[k * 3 + 2] = f[k * 4 + 2];
      }
      shReadBuf.unmap();
      kill(shReadBuf);
      return shCoefficients;
    }).catch((err) => {
      warnOnce('hdri:sh-readback', `Cubemap L2 SH readback failed (${err?.message ?? err}); returning zeroed SH coefficients.`);
      kill(shReadBuf);
      return shCoefficients;
    });
  }
  device.queue.onSubmittedWorkDone?.().then(() => (ownsSrc ? kill(srcTex, uniBuf) : kill(uniBuf)))
    .catch(() => { /* device lost */ });

  return {
    pmremTexture: pmremTex,
    pmremCubeView,
    mipLevelCount: wantPmrem ? mipCount : fullMips,
    shBuffer: shBuf,
    shCoefficients,
    shReady,
    cubeSampler: pipes.cubeSampler,
    destroy() { kill(pmremTex, shBuf, shReadBuf, ownsSrc ? srcTex : null, uniBuf); },
  };
}
