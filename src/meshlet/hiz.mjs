// Lazy 2-Pass `var<workgroup>` Multi-Mip HZB Pyramid Builder (`0 KB` in default eager `@gelatin/engine/meshlet`).
import { clamp } from '../core/index.mjs';

const prevPow2 = (n) => 1 << (31 - Math.clz32(Math.max(1, n)));

const HIZ_WG_HDR = `struct HzWgUniform{sw:u32,sh:u32,dw:u32,dh:u32,mipCount:u32,p0:u32,p1:u32,p2:u32};@group(0)@binding(0)var<uniform>u_hz:HzWgUniform;${[0, 1, 2, 3].map((i) => `@group(0)@binding(${i + 2})var dst${i}:texture_storage_2d<r32float,write>;`).join('')}var<workgroup>hzTile:array<f32,256>;fn hzM(li:u32,s:u32)->f32{return min(min(hzTile[li],hzTile[li+s]),min(hzTile[li+s*16u],hzTile[li+s*17u]));}fn hzRed(lx:u32,ly:u32,gx:u32,gy:u32,d0:f32){let li=ly*16u+lx;hzTile[li]=d0;if(gx<u_hz.dw&&gy<u_hz.dh){textureStore(dst0,vec2i(i32(gx),i32(gy)),vec4f(d0,0.0,0.0,1.0));}${[1, 2, 3].map((k) => { const m = (1 << k) - 1, s = 1 << (k - 1); return `workgroupBarrier();if(u_hz.mipCount>${k}u&&(lx&${m}u)==0u&&(ly&${m}u)==0u){let d=hzM(li,${s}u);${k < 3 ? 'hzTile[li]=d;' : ''}if((gx>>${k}u)<max(1u,u_hz.dw>>${k}u)&&(gy>>${k}u)<max(1u,u_hz.dh>>${k}u)){textureStore(dst${k},vec2i(i32(gx>>${k}u),i32(gy>>${k}u)),vec4f(d,0.0,0.0,1.0));}}`; }).join('')}}`;

export const HIZ_WORKGROUP_WGSL = `${HIZ_WG_HDR}@group(0)@binding(1)var srcDepth:texture_depth_2d;@compute @workgroup_size(16,16,1)fn cs_hiz_wg_depth(@builtin(global_invocation_id)g:vec3u,@builtin(local_invocation_id)l:vec3u){let dw=max(u_hz.dw,1u);let dh=max(u_hz.dh,1u);var d0=1.0;if(g.x<dw&&g.y<dh){let x0=(g.x*u_hz.sw)/dw;let x1=min(max(x0+1u,((g.x+1u)*u_hz.sw+dw-1u)/dw),u_hz.sw);let y0=(g.y*u_hz.sh)/dh;let y1=min(max(y0+1u,((g.y+1u)*u_hz.sh+dh-1u)/dh),u_hz.sh);for(var y=y0;y<y1;y++){for(var x=x0;x<x1;x++){d0=min(d0,textureLoad(srcDepth,vec2i(i32(x),i32(y)),0));}}}hzRed(l.x,l.y,g.x,g.y,d0);}`;

export const HIZ_WORKGROUP_CHAIN_WGSL = `${HIZ_WG_HDR}@group(0)@binding(1)var srcTex:texture_2d<f32>;@compute @workgroup_size(16,16,1)fn cs_hiz_wg_chain(@builtin(global_invocation_id)g:vec3u,@builtin(local_invocation_id)l:vec3u){let dw=max(u_hz.dw,1u);let dh=max(u_hz.dh,1u);var d0=1.0;if(g.x<dw&&g.y<dh){let b=vec2i(g.xy)*2;let m=vec2i(max(i32(u_hz.sw)-1,0),max(i32(u_hz.sh)-1,0));d0=min(min(textureLoad(srcTex,min(b,m),0).x,textureLoad(srcTex,min(b+vec2i(1,0),m),0).x),min(textureLoad(srcTex,min(b+vec2i(0,1),m),0).x,textureLoad(srcTex,min(b+vec2i(1,1),m),0).x));}hzRed(l.x,l.y,g.x,g.y,d0);}`;

export function ensureHiZImpl(g, device, makeBuffer, computePipeline, group, srcW, srcH, depth) {
  const w = clamp(prevPow2(srcW >> 1), 1, 512), h = clamp(prevPow2(srcH >> 1), 1, 256);
  const C = GPUShaderStage.COMPUTE, D2 = '2d', R32 = 'r32float', ST = GPUTextureUsage.STORAGE_BINDING;
  if (!g.hiZPipes) {
    const wgPipe = (sampleType, code, entry) => {
      const layout = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, texture: { sampleType, viewDimension: D2 } },
          ...[2, 3, 4, 5].map((binding) => ({ binding, visibility: C, storageTexture: { access: 'write-only', format: R32, viewDimension: D2 } })),
        ],
      });
      return { layout, pipeline: computePipeline(layout, device.createShaderModule({ code }), entry) };
    };
    g.hiZPipes = {
      wgDepth: wgPipe('depth', HIZ_WORKGROUP_WGSL, 'cs_hiz_wg_depth'),
      wgChain: wgPipe('unfilterable-float', HIZ_WORKGROUP_CHAIN_WGSL, 'cs_hiz_wg_chain'),
    };
  }
  if (g.hiZ?.w !== w || g.hiZ.h !== h || g.hiZ.srcW !== srcW || g.hiZ.srcH !== srcH) {
    g.hiZ?.destroy();
    const mips = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const texture = device.createTexture({ size: [w, h, 1], mipLevelCount: mips, dimension: D2, format: R32, usage: GPUTextureUsage.TEXTURE_BINDING | ST });
    const levels = Array.from({ length: mips }, (_, m) => texture.createView({ dimension: D2, baseMipLevel: m, mipLevelCount: 1 }));
    const passStarts = [];
    for (let m = 0; m < mips; m += 4) passStarts.push(m);
    const data = new Uint32Array(passStarts.length * 64);
    passStarts.forEach((m, pi) => {
      data.set([m ? Math.max(1, w >> (m - 1)) : srcW, m ? Math.max(1, h >> (m - 1)) : srcH, Math.max(1, w >> m), Math.max(1, h >> m), Math.min(4, mips - m), 0, 0, 0], pi * 64);
    });
    const sizes = makeBuffer('Hi-Z', data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data);
    const dummyTex = [0, 1, 2].map(() => device.createTexture({ size: [1, 1, 1], dimension: D2, format: R32, usage: ST }));
    const dummyViews = dummyTex.map((t) => t.createView());
    const buildBg = (pi, from) => {
      const m = passStarts[pi], pipe = pi ? g.hiZPipes.wgChain : g.hiZPipes.wgDepth;
      return group(pipe.layout, [{ buffer: sizes, offset: pi * 256, size: 32 }], [from, ...[0, 1, 2, 3].map((k) => levels[m + k] ?? dummyViews[k - 1])]);
    };
    g.hiZ = {
      w, h, srcW, srcH, mips, passStarts, buildBg,
      steps: passStarts.map((m, pi) => (pi ? buildBg(pi, levels[m - 1]) : null)),
      depth: null,
      view: texture.createView({ dimension: D2, baseMipLevel: 0, mipLevelCount: mips }),
      destroy() { texture.destroy(); sizes.destroy(); for (const dt of dummyTex) dt.destroy(); },
    };
    g.groups = null;
  }
  if (g.hiZ.depth !== depth) {
    g.hiZ.depth = depth;
    g.hiZ.steps[0] = g.hiZ.buildBg(0, depth);
  }
}

export function buildHiZPyramidImpl(g, encoder) {
  const p = encoder.beginComputePass();
  g.hiZ.passStarts.forEach((m, pi) => {
    p.setPipeline(pi ? g.hiZPipes.wgChain.pipeline : g.hiZPipes.wgDepth.pipeline);
    p.setBindGroup(0, g.hiZ.steps[pi]);
    p.dispatchWorkgroups(Math.ceil(Math.max(1, g.hiZ.w >> m) / 16), Math.ceil(Math.max(1, g.hiZ.h >> m) / 16), 1);
  });
  p.end();
}
