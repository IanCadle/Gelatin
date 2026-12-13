// A sculpture or canyon with up to a million triangles, for meshlet checks and benchmarks.
import { clamp } from '../../src/core/index.mjs';
import { computeNormals } from '../../src/geom/index.mjs';

export function createHighPolyMeshletDemoMesh(opts = {}) {
  const targetTris = clamp((opts.targetTriangles ?? 120000) | 0, 512, 1000000);
  const isCanyon = opts.preset === 'canyon';
  const segV = isCanyon ? Math.max(16, Math.round(Math.sqrt(targetTris / 2))) : (opts.segmentsV ? (opts.segmentsV | 0) : Math.max(16, Math.round(Math.sqrt(targetTris / 4))));
  const segU = isCanyon ? segV : (opts.segmentsU ? (opts.segmentsU | 0) : Math.max(32, segV * 2));
  const vCount = isCanyon ? (segU + 1) * (segV + 1) : segU * segV;
  const positions = new Float32Array(vCount * 3), uvs = new Float32Array(vCount * 2);
  const attrs = new Float32Array(vCount * 4), indices = new Uint32Array(segU * segV * 6);
  if (isCanyon) {
    const size = opts.size ?? 24.0, amp = opts.detailAmp ?? 4.2, stride = segU + 1;
    for (let j = 0; j <= segV; j++) for (let i = 0; i <= segU; i++) {
      const u = i / segU, v = j / segV, x = (u - 0.5) * size, z = (v - 0.5) * size, idx = j * stride + i;
      const ridge = 1 - Math.abs(Math.sin(x * 0.42 + Math.cos(z * 0.35) * 1.4));
      const strata = Math.sin(x * 1.15 - z * 0.9) * 0.28 + Math.cos(x * 2.6 + z * 2.1) * 0.11 + Math.sin(x * 5.2 - z * 4.7) * 0.04;
      const gx = x - Math.sin(z * 0.22) * 3.2, gorge = Math.exp(-gx * gx * 0.09);
      positions[idx * 3] = x; positions[idx * 3 + 1] = (ridge * 0.65 + strata + 0.35 * Math.cos(Math.sqrt(x * x + z * z) * 0.4)) * amp * (1 - 0.72 * gorge); positions[idx * 3 + 2] = z;
      uvs[idx * 2] = u * 8; uvs[idx * 2 + 1] = v * 8;
      attrs[idx * 4] = clamp((ridge - 0.45) * 1.5, 0, 1); attrs[idx * 4 + 1] = clamp(0.35 + 0.65 * (1 - gorge * 0.75) * (0.5 + 0.5 * ridge), 0.12, 1); attrs[idx * 4 + 3] = 1;
    }
    for (let j = 0, k = 0; j < segV; j++) for (let i = 0; i < segU; i++) {
      const a = j * stride + i, b = a + 1, c = a + stride;
      indices[k++] = a; indices[k++] = c; indices[k++] = b; indices[k++] = b; indices[k++] = c; indices[k++] = c + 1;
    }
  } else {
    const R = opts.radius ?? 2.4, tube = opts.tube ?? 0.85, detail = opts.detailAmp ?? 0.09;
    for (let i = 0; i < segU; i++) {
      const u = i / segU, phi = u * Math.PI * 2, cP = Math.cos(phi), sP = Math.sin(phi);
      const waveR = R + Math.sin(phi * 3) * (tube * 0.22), waveY = Math.cos(phi * 3) * (tube * 0.28);
      for (let j = 0; j < segV; j++) {
        const v = j / segV, theta = v * Math.PI * 2, flutes = Math.sin((theta + phi * 3) * 6) * 0.65 + Math.cos(phi * 9 - theta * 3) * 0.35;
        const localR = tube * (1 + detail * flutes), ring = waveR + localR * Math.cos(theta), idx = i * segV + j;
        positions[idx * 3] = ring * cP; positions[idx * 3 + 1] = waveY + localR * Math.sin(theta); positions[idx * 3 + 2] = ring * sP;
        uvs[idx * 2] = u * 6; uvs[idx * 2 + 1] = v * 3;
        attrs[idx * 4] = clamp(flutes * 0.75 + 0.15, 0, 1); attrs[idx * 4 + 1] = clamp(0.62 + flutes * 0.38, 0.15, 1); attrs[idx * 4 + 3] = 1;
      }
    }
    for (let i = 0, k = 0; i < segU; i++) {
      const iN = (i + 1) % segU;
      for (let j = 0; j < segV; j++) {
        const jN = (j + 1) % segV, a = i * segV + j, b = iN * segV + j, c = iN * segV + jN, d = i * segV + jN;
        indices[k++] = a; indices[k++] = c; indices[k++] = b; indices[k++] = a; indices[k++] = d; indices[k++] = c;
      }
    }
  }
  return { positions, normals: computeNormals(positions, indices), uvs, attrs, attributes: attrs, indices, vertexCount: vCount, indexCount: indices.length };
}
