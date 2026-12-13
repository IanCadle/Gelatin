// A small skinned mesh with three bones and a two-second wave, for skinning and round-trip checks.
import { computeBounds, eulerToQuat, mat4 } from '../../src/core/index.mjs';
import { computeNormals } from '../../src/geom/index.mjs';
import { createAnimationClip, createAnimationMixer, createSkeleton } from '../../src/anim/index.mjs';

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/** The positions of a mesh posed by `jointMatrices`, as the vertex shader moves them. */
export function skinPositions({ positions, joints, weights }, jointMatrices) {
  const out = new Float32Array(positions.length);
  weights.forEach((weight, i) => {
    const v = Math.floor(i / 4) * 3;
    const moved = mat4.transformPoint(jointMatrices.subarray(joints[i] * 16, joints[i] * 16 + 16), positions.subarray(v, v + 3));
    for (let k = 0; k < 3; k++) out[v + k] += moved[k] * weight;
  });
  return out;
}

/**
 * Build a clean procedural 3-bone articulated winged/armature skinned mesh,
 * matching skeleton, and smooth 2-second looping `waveClip` animation.
 * Ideal for verifying GPU/CPU skinning and GLB export/import round-trips.
 */
export function createArticulatedRigFixture(opts = {}) {
  const length = opts.length ?? 1.8;
  const radius = opts.radius ?? 0.14;
  const ringsPerBone = Math.max(2, Math.round(opts.ringsPerBone ?? 6));
  const radialSegments = Math.max(6, Math.round(opts.radialSegments ?? 12));
  const duration = opts.duration ?? 2.0;
  const samples = Math.max(5, Math.round(opts.samples ?? 25));

  const segLen = length / 3;
  const totalRings = ringsPerBone * 3;
  const ringVerts = radialSegments + 1; // +1 for clean UV seam closure
  const bodyVertCount = (totalRings + 1) * ringVerts;
  const bottomCenterIdx = bodyVertCount;
  const topCenterIdx = bodyVertCount + 1;
  const vertexCount = bodyVertCount + 2;

  const positions = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const attributes = new Float32Array(vertexCount * 4);
  const joints = new Uint16Array(vertexCount * 4);
  const weights = new Float32Array(vertexCount * 4);

  function assignSkinWeights(vIdx, y) {
    const u = Math.max(0, Math.min(3, y / segLen));
    const o = vIdx * 4;
    if (u <= 0.65) {
      joints[o] = 0; joints[o + 1] = 0; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = 1; weights[o + 1] = 0; weights[o + 2] = 0; weights[o + 3] = 0;
    } else if (u < 1.35) {
      const w1 = smoothstep(0.65, 1.35, u);
      const w0 = 1 - w1;
      joints[o] = 0; joints[o + 1] = 1; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = w0; weights[o + 1] = w1; weights[o + 2] = 0; weights[o + 3] = 0;
    } else if (u <= 1.65) {
      joints[o] = 1; joints[o + 1] = 0; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = 1; weights[o + 1] = 0; weights[o + 2] = 0; weights[o + 3] = 0;
    } else if (u < 2.35) {
      const w2 = smoothstep(1.65, 2.35, u);
      const w1 = 1 - w2;
      joints[o] = 1; joints[o + 1] = 2; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = w1; weights[o + 1] = w2; weights[o + 2] = 0; weights[o + 3] = 0;
    } else {
      joints[o] = 2; joints[o + 1] = 0; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = 1; weights[o + 1] = 0; weights[o + 2] = 0; weights[o + 3] = 0;
    }
  }

  // Generate sculpted winged armature rings along +Y
  for (let r = 0; r <= totalRings; r++) {
    const v = r / totalRings;
    const y = v * length;
    const taper = 1.0 - 0.58 * v;
    // Sculpted joint collar ribs at bone transitions (v = 1/3, 2/3)
    const rib1 = Math.exp(-Math.pow((v - 1 / 3) * 14, 2)) * 0.16;
    const rib2 = Math.exp(-Math.pow((v - 2 / 3) * 14, 2)) * 0.14;
    const collar = 1.0 + rib1 + rib2;
    // Aerodynamic wing flare peaking across mid & upper segments
    const wingFlare = 1.0 + 1.65 * Math.sin(v * Math.PI) * (0.35 + 0.65 * v);
    const rx = radius * taper * collar * wingFlare;
    const rz = radius * taper * collar * 0.55;

    for (let s = 0; s <= radialSegments; s++) {
      const u = s / radialSegments;
      const theta = u * Math.PI * 2;
      const c = Math.cos(theta);
      const sn = Math.sin(theta);

      const vIdx = r * ringVerts + s;
      const p3 = vIdx * 3;
      const p2 = vIdx * 2;
      const p4 = vIdx * 4;

      positions[p3]     = c * rx;
      positions[p3 + 1] = y;
      positions[p3 + 2] = sn * rz;

      uvs[p2]     = u;
      uvs[p2 + 1] = v;

      // Attributes: [curvature, cavityAO, wind, thickness]
      const wingEdge = Math.abs(c);
      const jointCrease = Math.max(rib1, rib2) * 3.0;
      attributes[p4]     = Math.min(1, 0.25 + 0.55 * wingEdge * wingEdge + jointCrease);
      attributes[p4 + 1] = Math.max(0.25, 1.0 - 0.35 * (1 - v) - 0.25 * jointCrease);
      attributes[p4 + 2] = v;
      attributes[p4 + 3] = Math.max(0.15, taper * 0.85);

      assignSkinWeights(vIdx, y);
    }
  }

  // Watertight bottom cap center (y = 0) & top cap center (y = length)
  positions[bottomCenterIdx * 3 + 0] = 0;
  positions[bottomCenterIdx * 3 + 1] = 0;
  positions[bottomCenterIdx * 3 + 2] = 0;
  uvs[bottomCenterIdx * 2 + 0] = 0.5;
  uvs[bottomCenterIdx * 2 + 1] = 0;
  attributes[bottomCenterIdx * 4 + 0] = 0.1;
  attributes[bottomCenterIdx * 4 + 1] = 0.6;
  attributes[bottomCenterIdx * 4 + 2] = 0;
  attributes[bottomCenterIdx * 4 + 3] = 1.0;
  assignSkinWeights(bottomCenterIdx, 0);

  positions[topCenterIdx * 3 + 0] = 0;
  positions[topCenterIdx * 3 + 1] = length;
  positions[topCenterIdx * 3 + 2] = 0;
  uvs[topCenterIdx * 2 + 0] = 0.5;
  uvs[topCenterIdx * 2 + 1] = 1;
  attributes[topCenterIdx * 4 + 0] = 0.7;
  attributes[topCenterIdx * 4 + 1] = 1.0;
  attributes[topCenterIdx * 4 + 2] = 1.0;
  attributes[topCenterIdx * 4 + 3] = 0.25;
  assignSkinWeights(topCenterIdx, length);

  // Build CCW outward triangle indices
  const bodyTriCount = totalRings * radialSegments * 2;
  const capTriCount = radialSegments * 2;
  const indexCount = (bodyTriCount + capTriCount) * 3;
  const indices = new Uint32Array(indexCount);
  let idxPtr = 0;

  for (let r = 0; r < totalRings; r++) {
    const row0 = r * ringVerts;
    const row1 = (r + 1) * ringVerts;
    for (let s = 0; s < radialSegments; s++) {
      const a = row0 + s;
      const b = row0 + s + 1;
      const c = row1 + s + 1;
      const d = row1 + s;
      indices[idxPtr++] = a;
      indices[idxPtr++] = d;
      indices[idxPtr++] = c;
      indices[idxPtr++] = a;
      indices[idxPtr++] = c;
      indices[idxPtr++] = b;
    }
  }

  // Bottom cap (outward -Y)
  for (let s = 0; s < radialSegments; s++) {
    indices[idxPtr++] = bottomCenterIdx;
    indices[idxPtr++] = s;
    indices[idxPtr++] = s + 1;
  }

  // Top cap (outward +Y)
  const topRow = totalRings * ringVerts;
  for (let s = 0; s < radialSegments; s++) {
    indices[idxPtr++] = topCenterIdx;
    indices[idxPtr++] = topRow + s + 1;
    indices[idxPtr++] = topRow + s;
  }

  const normals = computeNormals(positions, indices);
  // Weld UV seam normals (s = 0 and s = radialSegments) for seamless cylindrical shading
  for (let r = 0; r <= totalRings; r++) {
    const a = (r * ringVerts) * 3;
    const b = (r * ringVerts + radialSegments) * 3;
    const nx = normals[a] + normals[b];
    const ny = normals[a + 1] + normals[b + 1];
    const nz = normals[a + 2] + normals[b + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-10) {
      const inv = 1 / len;
      normals[a] = normals[b] = nx * inv;
      normals[a + 1] = normals[b + 1] = ny * inv;
      normals[a + 2] = normals[b + 2] = nz * inv;
    }
  }
  const bounds = computeBounds(positions);

  const mesh = {
    positions,
    normals,
    uvs,
    indices,
    attributes,
    joints,
    weights,
    bounds,
    vertexCount,
    indexCount,
  };

  // Matching 3-bone skeleton
  const skeleton = createSkeleton([
    { name: 'root', parent: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: 'mid',  parent: 0,  pos: [0, segLen, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: 'tip',  parent: 1,  pos: [0, segLen, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
  ]);

  // Smooth 2-second looping wave animation across all 3 bones
  const times = new Float32Array(samples);
  const rootPosVals = new Float32Array(samples * 3);
  const rootRotVals = new Float32Array(samples * 4);
  const midRotVals = new Float32Array(samples * 4);
  const tipRotVals = new Float32Array(samples * 4);

  for (let i = 0; i < samples; i++) {
    const frac = i / (samples - 1);
    const t = frac * duration;
    const phi = frac * Math.PI * 2;
    times[i] = t;

    // Subtle vertical hover & base sway on root
    rootPosVals[i * 3 + 0] = 0;
    rootPosVals[i * 3 + 1] = 0.03 * (1 - Math.cos(phi));
    rootPosVals[i * 3 + 2] = 0;

    const qRoot = eulerToQuat(0.06 * Math.sin(phi), 0.12 * Math.sin(phi), 0.24 * Math.sin(phi));
    const qMid = eulerToQuat(0.10 * Math.sin(phi - 0.6), 0.18 * Math.sin(phi - 0.4), 0.56 * Math.sin(phi - 0.75));
    const qTip = eulerToQuat(0.14 * Math.sin(2 * phi), 0.12 * Math.sin(phi - 1.1), 0.78 * Math.sin(phi - 1.5));

    rootRotVals[i * 4 + 0] = qRoot[0];
    rootRotVals[i * 4 + 1] = qRoot[1];
    rootRotVals[i * 4 + 2] = qRoot[2];
    rootRotVals[i * 4 + 3] = qRoot[3];

    midRotVals[i * 4 + 0] = qMid[0];
    midRotVals[i * 4 + 1] = qMid[1];
    midRotVals[i * 4 + 2] = qMid[2];
    midRotVals[i * 4 + 3] = qMid[3];

    tipRotVals[i * 4 + 0] = qTip[0];
    tipRotVals[i * 4 + 1] = qTip[1];
    tipRotVals[i * 4 + 2] = qTip[2];
    tipRotVals[i * 4 + 3] = qTip[3];
  }

  const waveClip = createAnimationClip('wave', [
    { target: 0, path: 'translation', interpolation: 'LINEAR', times, values: rootPosVals },
    { target: 0, path: 'rotation',    interpolation: 'LINEAR', times, values: rootRotVals },
    { target: 1, path: 'rotation',    interpolation: 'LINEAR', times, values: midRotVals },
    { target: 2, path: 'rotation',    interpolation: 'LINEAR', times, values: tipRotVals },
  ]);

  const clips = { wave: waveClip };
  const mixer = createAnimationMixer(skeleton);
  mixer.addClip(waveClip);

  return {
    mesh,
    skeleton,
    waveClip,
    clips,
    mixer,
  };
}
