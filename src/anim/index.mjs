// @gelatin/engine/anim — Zero-dependency runtime skeletal animation, multi-clip blend tree,
// analytical 2-bone IK, and deterministic 4-bone CPU linear-blend skinning.
// Conventions: column-major Float32Array(16) matrices, right-handed Y-up metres, [x, y, z, w] quaternions.

import { computeBounds, eulerToQuat, mat4 } from '../core/index.mjs';
import {
  EPS, decomposeMatrix, didYouMean, parentFirstOrder, quatFromToUnit, quatMultiply, quatNormalize, quatToEuler,
} from './math.mjs';

export { quatMultiply, quatNormalize };

const SLERP_DOT_THRESHOLD = 0.9995;
const ZERO3 = Object.freeze([0, 0, 0]);

// ============================================================================
// Low-level Zero-Allocation Math Helpers (Offset-based TypedArray Operations)
// ============================================================================

// Shortest-path normalized quaternion slerp writing directly to out[outOff..outOff+3]
function slerpOffset(a, aOff, b, bOff, t, out, outOff) {
  let ax = a[aOff], ay = a[aOff + 1], az = a[aOff + 2], aw = a[aOff + 3];
  let bx = b[bOff], by = b[bOff + 1], bz = b[bOff + 2], bw = b[bOff + 3];

  const aLen = Math.hypot(ax, ay, az, aw);
  if (aLen > EPS) {
    const invA = 1 / aLen;
    ax *= invA; ay *= invA; az *= invA; aw *= invA;
  } else {
    ax = 0; ay = 0; az = 0; aw = 1;
  }

  const bLen = Math.hypot(bx, by, bz, bw);
  if (bLen > EPS) {
    const invB = 1 / bLen;
    bx *= invB; by *= invB; bz *= invB; bw *= invB;
  } else {
    bx = 0; by = 0; bz = 0; bw = 1;
  }

  let dot = ax * bx + ay * by + az * bz + aw * bw;
  if (dot < 0) {
    dot = -dot;
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
  }

  let rx, ry, rz, rw;
  if (dot > SLERP_DOT_THRESHOLD) {
    rx = ax + (bx - ax) * t;
    ry = ay + (by - ay) * t;
    rz = az + (bz - az) * t;
    rw = aw + (bw - aw) * t;
  } else {
    const theta = Math.acos(dot > 1 ? 1 : dot);
    const sinTheta = Math.sin(theta);
    const invSin = sinTheta > EPS ? 1 / sinTheta : 1;
    const s0 = Math.sin((1 - t) * theta) * invSin;
    const s1 = Math.sin(t * theta) * invSin;
    rx = s0 * ax + s1 * bx;
    ry = s0 * ay + s1 * by;
    rz = s0 * az + s1 * bz;
    rw = s0 * aw + s1 * bw;
  }

  const rLen = Math.hypot(rx, ry, rz, rw);
  if (rLen > EPS) {
    const invR = 1 / rLen;
    out[outOff]     = rx * invR;
    out[outOff + 1] = ry * invR;
    out[outOff + 2] = rz * invR;
    out[outOff + 3] = rw * invR;
  } else {
    out[outOff]     = 0;
    out[outOff + 1] = 0;
    out[outOff + 2] = 0;
    out[outOff + 3] = 1;
  }
}

function normalizeQuatOffset(arr, off) {
  const x = arr[off], y = arr[off + 1], z = arr[off + 2], w = arr[off + 3];
  const len = Math.hypot(x, y, z, w);
  if (len > EPS) {
    const inv = 1 / len;
    arr[off]     = x * inv;
    arr[off + 1] = y * inv;
    arr[off + 2] = z * inv;
    arr[off + 3] = w * inv;
  } else {
    arr[off]     = 0;
    arr[off + 1] = 0;
    arr[off + 2] = 0;
    arr[off + 3] = 1;
  }
}

function writeRotInput(rot, out, off) {
  if (!rot) {
    out[off] = 0; out[off + 1] = 0; out[off + 2] = 0; out[off + 3] = 1;
    return;
  }
  if (rot.length === 3) {
    const q = eulerToQuat(rot[0], rot[1], rot[2]);
    out[off] = q[0]; out[off + 1] = q[1]; out[off + 2] = q[2]; out[off + 3] = q[3];
  } else {
    out[off] = rot[0] ?? 0;
    out[off + 1] = rot[1] ?? 0;
    out[off + 2] = rot[2] ?? 0;
    out[off + 3] = rot[3] ?? 1;
  }
  normalizeQuatOffset(out, off);
}

export function quatSlerp(a, b, t, out = new Float32Array(4)) {
  slerpOffset(a, 0, b, 0, t, out, 0);
  return out;
}

function quatRotateVec3(q, v) {
  const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const vx = v[0], vy = v[1], vz = v[2];
  // t = 2 * cross(q.xyz, v); v' = v + qw * t + cross(q.xyz, t)
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function quatFromAxisAngle(axis, angle) {
  const half = angle * 0.5;
  const s = Math.sin(half);
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  if (len < EPS) return [0, 0, 0, 1];
  const inv = s / len;
  return [axis[0] * inv, axis[1] * inv, axis[2] * inv, Math.cos(half)];
}

function quatConjugate(q) {
  return [-q[0], -q[1], -q[2], q[3]];
}

// One view per `stride`-long slice, made once so per-frame matrix code allocates nothing.
function sliceViews(array, stride) {
  return Array.from({ length: array.length / stride }, (_, i) => array.subarray(i * stride, (i + 1) * stride));
}

function toMatrix(m, what) {
  if (!m) return null;
  if (m.length !== 16) throw new Error(`${what} needs 16 numbers, got ${m.length}`);
  return Float32Array.from(m);
}

// ============================================================================
// 1. Skeleton (Hierarchical Joint Pose, Auto-IBM, Zero-GC Skinning Matrices)
// ============================================================================

/**
 * Create a hierarchical GPU-ready skeleton from a list of joints, or from an imported skin
 * (`createSkeleton(asset.skins[0])`). To play a whole imported model use `createAnimationMixer(asset)`.
 */
export function createSkeleton(skinOrJoints = [], opts = null) {
  const skin = Array.isArray(skinOrJoints) ? null : skinOrJoints;
  const joints = skin ? skin.joints : skinOrJoints;
  if (!Array.isArray(joints)) {
    throw new TypeError('createSkeleton(skinOrJoints): expected an array of joints or a skin with a `joints` array');
  }
  const jointCount = joints.length;
  const names = new Array(jointCount);
  const nameToIndex = new Map();
  const nodeIndexToJoint = new Map();
  for (let i = 0; i < jointCount; i++) {
    const j = joints[i];
    if (!j || typeof j !== 'object') {
      throw new TypeError(
        `createSkeleton: joints[${i}] is ${j}, expected a joint object { name, parent, pos, rot, scale, inverseBindMatrix }`,
      );
    }
    names[i] = j.name ?? `joint_${i}`;
    if (!nameToIndex.has(names[i])) nameToIndex.set(names[i], i);
    if (typeof j.nodeIndex === 'number' && !nodeIndexToJoint.has(j.nodeIndex)) nodeIndexToJoint.set(j.nodeIndex, i);
  }
  if (!skin && nodeIndexToJoint.size > 0 && opts?.invMeshMatrix === undefined) {
    console.warn(
      '[Gelatin4/anim] createSkeleton got the joints of an imported skin without the skin, so the placement of its mesh is lost. Pass the skin itself: createSkeleton(asset.skins[0]).',
    );
  }

  const parents = new Int32Array(jointCount).fill(-1);
  for (let i = 0; i < jointCount; i++) {
    const parent = joints[i].parent ?? -1;
    const p = typeof parent === 'string' ? nameToIndex.get(parent) : parent;
    if (!Number.isInteger(p) || p >= jointCount) {
      throw new Error(
        `createSkeleton: joint "${names[i]}" has unknown parent ${JSON.stringify(parent)}.${typeof parent === 'string' ? didYouMean(parent, names) : ''}`,
      );
    }
    if (p >= 0) parents[i] = p;
  }
  const order = parentFirstOrder(parents);

  const bindPos = new Float32Array(jointCount * 3);
  const bindRot = new Float32Array(jointCount * 4);
  const bindScale = new Float32Array(jointCount * 3);
  const localMatrices = new Float32Array(jointCount * 16);
  const worldMatrices = new Float32Array(jointCount * 16);
  const inverseBindMatrices = new Float32Array(jointCount * 16);
  const jointMatrices = new Float32Array(jointCount * 16);
  const local = sliceViews(localMatrices, 16);
  const world = sliceViews(worldMatrices, 16);
  const inverseBind = sliceViews(inverseBindMatrices, 16);
  const skinning = sliceViews(jointMatrices, 16);

  for (let i = 0; i < jointCount; i++) {
    const j = joints[i];
    bindPos.set(j.pos ?? j.translation ?? ZERO3, i * 3);
    writeRotInput(j.rot ?? j.rotation, bindRot, i * 4);
    bindScale.set(j.scale ?? [1, 1, 1], i * 3);
  }
  const localPos = bindPos.slice();
  const localRot = bindRot.slice();
  const localScale = bindScale.slice();
  const pos = sliceViews(localPos, 3);
  const rot = sliceViews(localRot, 4);
  const scale = sliceViews(localScale, 3);

  let rootMatrix = null;
  let invMeshMatrix = null;
  let dirty = false;

  // World matrices of the local pose; `above(i)` is the matrix above root joint i, if any.
  function composeWorld(above) {
    for (let k = 0; k < jointCount; k++) {
      const i = order[k];
      mat4.fromTRS(pos[i], ZERO3, scale[i], rot[i], local[i]);
      const parent = parents[i] >= 0 ? world[parents[i]] : above(i);
      if (parent) mat4.multiply(parent, local[i], world[i]);
      else world[i].set(local[i]);
    }
  }

  // Joints without an inverse bind matrix are bound where the list itself places them.
  composeWorld(() => null);
  for (let i = 0; i < jointCount; i++) {
    const ibm = joints[i].inverseBindMatrix ?? skin?.inverseBindMatrices?.subarray(i * 16, i * 16 + 16);
    if (ibm) inverseBind[i].set(toMatrix(ibm, `createSkeleton: inverse bind matrix of joint "${names[i]}"`));
    else mat4.invert(world[i], inverseBind[i]);
  }

  const importedParents = joints.map((j, i) =>
    (parents[i] < 0 ? toMatrix(j.parentWorldMatrix, `createSkeleton: parentWorldMatrix of joint "${names[i]}"`) : null));
  const aboveRoot = (i) => rootMatrix ?? importedParents[i];

  function setRootMatrix(m) {
    rootMatrix = toMatrix(m, 'setRootMatrix');
    dirty = true;
  }

  function setInvMeshMatrix(m) {
    invMeshMatrix = toMatrix(m, 'setInvMeshMatrix');
    dirty = true;
  }

  function resolveJoint(idxOrName) {
    if (typeof idxOrName === 'string') return nameToIndex.get(idxOrName) ?? -1;
    return Number.isInteger(idxOrName) && idxOrName >= 0 && idxOrName < jointCount ? idxOrName : -1;
  }

  function resolveNodeIndex(nodeIdx) {
    return nodeIndexToJoint.get(nodeIdx) ?? -1;
  }

  function setJointPose(idxOrName, pose) {
    const i = resolveJoint(idxOrName);
    if (i < 0 || !pose) return false;
    const p = pose.pos ?? pose.translation;
    const r = pose.rot ?? pose.rotation;
    if (p) pos[i].set(p);
    if (r) writeRotInput(r, localRot, i * 4);
    if (pose.scale) scale[i].set(pose.scale);
    dirty = true;
    return true;
  }

  function resetToBindPose() {
    localPos.set(bindPos);
    localRot.set(bindRot);
    localScale.set(bindScale);
    dirty = true;
  }

  // Passing rootMatrix/invMeshMatrix stores them, so later mixer.update() calls keep them.
  function update(newRootMatrix = undefined, newInvMeshMatrix = undefined) {
    if (newRootMatrix !== undefined) setRootMatrix(newRootMatrix);
    if (newInvMeshMatrix !== undefined) setInvMeshMatrix(newInvMeshMatrix);
    composeWorld(aboveRoot);
    for (let i = 0; i < jointCount; i++) {
      mat4.multiply(world[i], inverseBind[i], skinning[i]);
      if (invMeshMatrix) mat4.multiply(invMeshMatrix, skinning[i], skinning[i]);
    }
    dirty = false;
    return jointMatrices;
  }
  update(opts?.rootMatrix, opts?.invMeshMatrix ?? skin?.invMeshMatrix);

  function getJointWorldPosition(idxOrName, out = [0, 0, 0]) {
    const i = resolveJoint(idxOrName);
    if (i < 0) return null;
    if (dirty) update();
    out[0] = world[i][12];
    out[1] = world[i][13];
    out[2] = world[i][14];
    return out;
  }

  function getJointWorldMatrix(idxOrName, out = new Float32Array(16)) {
    const i = resolveJoint(idxOrName);
    if (i < 0) return null;
    if (dirty) update();
    out.set(world[i]);
    return out;
  }

  return {
    jointCount,
    joints: names.map((name, i) => ({
      index: i,
      name,
      parent: parents[i],
      pos: [...bindPos.subarray(i * 3, i * 3 + 3)],
      rot: [...bindRot.subarray(i * 4, i * 4 + 4)],
      scale: [...bindScale.subarray(i * 3, i * 3 + 3)],
    })),
    names,
    parents,
    order,
    skinIndex: skin?.index ?? 0,
    bindPos,
    bindRot,
    bindScale,
    localPos,
    localRot,
    localScale,
    localMatrices,
    worldMatrices,
    inverseBindMatrices,
    jointMatrices,
    get rootMatrix() { return rootMatrix; },
    get invMeshMatrix() { return invMeshMatrix; },
    setRootMatrix,
    setInvMeshMatrix,
    resolveJoint,
    resolveNodeIndex,
    getJointIndex: resolveJoint,
    setJointPose,
    resetToBindPose,
    update,
    getJointWorldPosition,
    getJointWorldMatrix,
  };
}

// ============================================================================
// 2. Animation Clip (O(log N) Keyframe Search, Slerp, Step & Cubic-Hermite)
// ============================================================================

const TRACK_PATHS = {
  translation: 'translation', pos: 'translation', position: 'translation',
  rotation: 'rotation', rot: 'rotation', quat: 'rotation',
  scale: 'scale',
  weights: 'weights', morphWeights: 'weights',
};
const INTERPOLATIONS = ['LINEAR', 'STEP', 'CUBICSPLINE'];

// Binary search returning largest lo such that times[lo] <= t < times[lo + 1]
// Precondition: n >= 2 and times[0] <= t < times[n - 1]
function findKeyframeIndex(times, n, t) {
  let lo = 0;
  let hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

// Sample a normalized track into out[outOff .. outOff + stride - 1] with ZERO allocations
export function sampleTrack(track, time, out = null, outOff = 0) {
  const times = track.times;
  const values = track.values;
  const stride = track.stride;
  const n = times.length;
  const dst = out ?? new Float32Array(stride);

  if (n === 0 || stride === 0) return dst;

  const isRot = track.path === 'rotation';
  const interp = track.interpolation;

  // Clamp to boundary keyframes (glTF 2.0 specification)
  if (n === 1 || time <= times[0]) {
    const srcOff = interp === 'CUBICSPLINE' ? stride : 0;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[srcOff + k];
    if (isRot) normalizeQuatOffset(dst, outOff);
    return dst;
  }

  const last = n - 1;
  if (time >= times[last]) {
    const srcOff = interp === 'CUBICSPLINE' ? (last * 3 + 1) * stride : last * stride;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[srcOff + k];
    if (isRot) normalizeQuatOffset(dst, outOff);
    return dst;
  }

  const i0 = findKeyframeIndex(times, n, time);
  const i1 = i0 + 1;
  const t0 = times[i0];
  const t1 = times[i1];
  const dt = t1 - t0;

  if (interp === 'STEP' || dt <= 1e-12) {
    const srcOff = interp === 'CUBICSPLINE' ? (i0 * 3 + 1) * stride : i0 * stride;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[srcOff + k];
    if (isRot) normalizeQuatOffset(dst, outOff);
    return dst;
  }

  const alpha = (time - t0) / dt;

  if (interp === 'LINEAR') {
    const o0 = i0 * stride;
    const o1 = i1 * stride;
    if (isRot) {
      slerpOffset(values, o0, values, o1, alpha, dst, outOff);
    } else {
      for (let k = 0; k < stride; k++) {
        const v0 = values[o0 + k];
        dst[outOff + k] = v0 + (values[o1 + k] - v0) * alpha;
      }
    }
    return dst;
  }

  // CUBICSPLINE (glTF 2.0 Appendix C cubic Hermite spline)
  // Each keyframe packs [inTangent(stride), value(stride), outTangent(stride)]
  const s = alpha;
  const s2 = s * s;
  const s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1;
  const h10 = (s3 - 2 * s2 + s) * dt;
  const h01 = -2 * s3 + 3 * s2;
  const h11 = (s3 - s2) * dt;

  const v0Off = (i0 * 3 + 1) * stride;
  const b0Off = (i0 * 3 + 2) * stride;
  const a1Off = (i1 * 3 + 0) * stride;
  const v1Off = (i1 * 3 + 1) * stride;

  for (let k = 0; k < stride; k++) {
    dst[outOff + k] =
      h00 * values[v0Off + k] +
      h10 * values[b0Off + k] +
      h01 * values[v1Off + k] +
      h11 * values[a1Off + k];
  }
  if (isRot) normalizeQuatOffset(dst, outOff);
  return dst;
}

/**
 * Create an immutable animation clip with O(log N) binary search keyframe sampling.
 * Track times and values must be finite and times must not go backwards.
 */
export function createAnimationClip(name, tracks = []) {
  const clipName = String(name ?? 'clip');
  let duration = 0;

  const normalizedTracks = Array.from(tracks, (raw, i) => {
    const path = Object.hasOwn(TRACK_PATHS, raw.path) ? TRACK_PATHS[raw.path] : null;
    const interpolation = String(raw.interpolation ?? 'LINEAR').toUpperCase();
    const target = raw.target ?? raw.targetNode;
    const where = `Animation clip "${clipName}" track[${i}] (${JSON.stringify(target)} ${raw.path}, ${interpolation})`;
    if (!path) throw new Error(`${where} has an unsupported path (expected translation, rotation, scale or weights)`);
    if (!INTERPOLATIONS.includes(interpolation)) {
      throw new Error(`${where} has an unsupported interpolation (expected ${INTERPOLATIONS.join(', ')})`);
    }

    const times = raw.times instanceof Float32Array ? raw.times : new Float32Array(raw.times ?? []);
    const values = raw.values instanceof Float32Array ? raw.values : new Float32Array(raw.values ?? []);
    const keys = times.length * (interpolation === 'CUBICSPLINE' ? 3 : 1);
    const stride = path === 'rotation' ? 4
      : path !== 'weights' ? 3
      : raw.stride ?? (keys > 0 ? values.length / keys : 0);
    if (!Number.isInteger(stride) || values.length < keys * stride || (keys > 0 && stride === 0)) {
      throw new Error(
        `${where} has ${values.length} values for ${times.length} keyframes (expected ${path === 'weights' ? `a multiple of ${keys}` : keys * stride})`,
      );
    }
    for (let k = 0; k < times.length; k++) {
      if (!Number.isFinite(times[k]) || (k > 0 && times[k] < times[k - 1])) {
        throw new Error(`${where} has a bad time at keyframe ${k} (${times[k]}): times must be finite and must not go backwards`);
      }
    }
    for (let k = 0; k < values.length; k++) {
      if (!Number.isFinite(values[k])) throw new Error(`${where} has a non-finite value (${values[k]}) at index ${k}`);
    }
    if (times.length > 0) duration = Math.max(duration, times[times.length - 1]);

    const track = { target, path, interpolation, times, values, stride };
    if (raw.targetNode !== undefined) track.targetNode = raw.targetNode;
    return track;
  });

  return {
    name: clipName,
    duration,
    tracks: normalizedTracks,
    sampleTrack(trackOrIndex, time, out = null, outOff = 0) {
      const track = typeof trackOrIndex === 'number' ? normalizedTracks[trackOrIndex] : trackOrIndex;
      if (!track) throw new Error(`Animation clip "${clipName}" has no track ${trackOrIndex} (it has ${normalizedTracks.length})`);
      return sampleTrack(track, time, out, outOff);
    },
  };
}

// ============================================================================
// 3. Animation Mixer (Multi-Clip Blend Tree, CrossFade)
// ============================================================================

function normalizeLoopMode(loop) {
  if (loop === undefined || loop === true || loop === 'repeat') return 'repeat';
  if (loop === false || loop === 'once' || loop === 'clamp') return 'once';
  if (loop === 'pingpong') return 'pingpong';
  throw new Error(`Unsupported animation loop mode: "${loop}" (expected 'repeat', 'once', 'pingpong', or boolean)`);
}

// Finish a weighted sum: clips that add up to less than full weight leave the rest to the rest value.
function finishBlend(sum, w, rest, out, o, n) {
  const scale = w > 1 ? 1 / w : 1;
  const restWeight = w < 1 ? 1 - w : 0;
  for (let k = o; k < o + n; k++) out[k] = sum[k] * scale + rest[k] * restWeight;
}

// Blends weighted translations, rotations and scales for `count` joints, nodes or objects.
function createPoseBlender(count) {
  const posSum = new Float64Array(count * 3), posW = new Float64Array(count);
  const rotSum = new Float64Array(count * 4), rotW = new Float64Array(count);
  const scaleSum = new Float64Array(count * 3), scaleW = new Float64Array(count);

  function addVec3(sum, weights, i, v, w) {
    for (let k = 0; k < 3; k++) sum[i * 3 + k] += v[k] * w;
    weights[i] += w;
  }

  return {
    reset() {
      posSum.fill(0); posW.fill(0); rotW.fill(0); scaleSum.fill(0); scaleW.fill(0);
    },
    add(i, path, v, w) {
      if (path === 'translation') addVec3(posSum, posW, i, v, w);
      else if (path === 'scale') addVec3(scaleSum, scaleW, i, v, w);
      else {
        const total = rotW[i] + w;
        if (rotW[i] === 0) for (let k = 0; k < 4; k++) rotSum[i * 4 + k] = v[k];
        else slerpOffset(rotSum, i * 4, v, 0, w / total, rotSum, i * 4);
        rotW[i] = total;
      }
    },
    resolve(rest, out) {
      for (let i = 0; i < count; i++) {
        finishBlend(posSum, posW[i], rest.pos, out.pos, i * 3, 3);
        finishBlend(scaleSum, scaleW[i], rest.scale, out.scale, i * 3, 3);
        if (rotW[i] > 0 && rotW[i] < 1) slerpOffset(rest.rot, i * 4, rotSum, i * 4, rotW[i], out.rot, i * 4);
        else for (let k = i * 4; k < i * 4 + 4; k++) out.rot[k] = rotW[i] > 0 ? rotSum[k] : rest.rot[k];
      }
    },
  };
}

// Blends morph weights into `out` and hands them to the scene objects that share them.
function createMorphChannel(out, objects) {
  const rest = Float32Array.from(out);
  const sum = new Float32Array(out.length);
  const weight = new Float32Array(out.length);
  const shown = objects.map(() => null);
  return {
    out,
    reset() { sum.fill(0); weight.fill(0); },
    add(v, count, w) {
      for (let m = 0; m < Math.min(count, sum.length); m++) {
        sum[m] += v[m] * w;
        weight[m] += w;
      }
    },
    resolve(viewer) {
      for (let m = 0; m < out.length; m++) finishBlend(sum, weight[m], rest, out, m, 1);
      for (let i = 0; i < objects.length; i++) {
        if (shown[i]?.every((v, m) => v === out[m])) continue;
        shown[i] ??= new Float32Array(out.length);
        shown[i].set(out);
        viewer?.updateMorphWeights(objects[i].id, out);
        objects[i].morphWeights = shown[i]; // after the viewer, which stores its own copy
      }
    },
  };
}

const createPose = (count) => ({
  pos: new Float64Array(count * 3),
  rot: new Float64Array(count * 4),
  scale: new Float64Array(count * 3),
});

const poseViews = (pose) => ({ pos: sliceViews(pose.pos, 3), rot: sliceViews(pose.rot, 4), scale: sliceViews(pose.scale, 3) });

// Moves a scene object here and, when there is a viewer, on screen.
function placeObject(obj, matrix, { translation, rotation, scale }, viewer) {
  viewer?.updateTransform(obj.id, matrix);
  obj.matrix = Float32Array.from(matrix);
  obj.transform = { pos: [...translation], rot: quatToEuler(rotation), scale: [...scale], quat: [...rotation] };
}

// A rig is something a clip can move. `find` turns a track into an index into `rest` and `pose`
// (-1 when the track is not for this rig); `apply` shows the blended pose.

function createSkeletonRig(skeleton) {
  return {
    names: skeleton.names,
    count: skeleton.jointCount,
    rest: { pos: skeleton.bindPos, rot: skeleton.bindRot, scale: skeleton.bindScale },
    pose: { pos: skeleton.localPos, rot: skeleton.localRot, scale: skeleton.localScale },
    find(track) {
      const i = skeleton.resolveNodeIndex(track.targetNode);
      // Node numbers belong to the file the clip came from, so the name has to agree.
      return i >= 0 && skeleton.names[i] === track.target ? i : skeleton.resolveJoint(track.target);
    },
    setRootMatrix: skeleton.setRootMatrix,
    apply(viewer) {
      skeleton.update();
      viewer?.updateSkinMatrices(skeleton.skinIndex, skeleton.jointMatrices);
    },
  };
}

// Plain objects and scene entries, each moved on its own with no parents.
function createTargetsRig(entries) {
  const count = entries.length;
  const rest = createPose(count);
  const pose = createPose(count);
  const view = poseViews(pose);
  const bound = new Uint8Array(count);
  const matrix = new Float32Array(16);
  const names = entries.map(([name]) => name);
  const objects = entries.map(([, obj]) => obj);

  objects.forEach((obj, i) => {
    const t = obj.transform ?? obj;
    const s = t.scale ?? 1;
    rest.pos.set(t.pos ?? t.translation ?? ZERO3, i * 3);
    writeRotInput(t.quat ?? t.rot ?? t.rotation, rest.rot, i * 4);
    rest.scale.set(typeof s === 'number' ? [s, s, s] : s, i * 3);
  });

  function write(obj, key, values) {
    const dst = obj[key];
    if (dst?.length === values.length) for (let k = 0; k < values.length; k++) dst[k] = values[k];
    else obj[key] = [...values];
  }

  return {
    names,
    count,
    rest,
    pose,
    bound,
    find(track) {
      const i = typeof track.target === 'number' ? track.target : names.indexOf(track.target);
      const obj = objects[i];
      // Imported objects are placed in the world; an imported clip moves nodes relative to their parents.
      if (!obj || (track.targetNode !== undefined && obj.nodeIndex !== undefined)) return -1;
      return i;
    },
    morphObjects(i) {
      const obj = objects[i];
      return obj.morphWeights || obj.mesh?.targets ? { objects: [obj], rest: obj.morphWeights ?? [] } : null;
    },
    apply(viewer) {
      for (let i = 0; i < count; i++) {
        if (!bound[i]) continue;
        const obj = objects[i];
        const pos = view.pos[i], rot = view.rot[i], scale = view.scale[i];
        mat4.fromTRS(pos, ZERO3, scale, rot, matrix);
        if (obj.transform) {
          placeObject(obj, matrix, { translation: pos, rotation: rot, scale }, viewer);
          continue;
        }
        write(obj, 'translation' in obj && !('pos' in obj) ? 'translation' : 'pos', pos);
        write(obj, 'scale', scale);
        if (obj.rot?.length === 4 && !obj.quat) write(obj, 'rot', rot);
        else if (obj.rotation?.length === 4 && !obj.quat) write(obj, 'rotation', rot);
        else {
          write(obj, 'quat', rot);
          if (obj.rot) write(obj, 'rot', quatToEuler(rot));
        }
        if (obj.matrix) write(obj, 'matrix', matrix);
      }
    },
  };
}

// An imported model: clips move its nodes, and the nodes place its objects and skins.
function createModelRig(model) {
  const { nodes, skins } = model;
  const count = nodes.length;
  const parents = Int32Array.from(nodes, (n) => n.parent);
  const order = parentFirstOrder(parents);
  const rest = createPose(count);
  const restView = poseViews(rest);
  const pose = createPose(count);
  const view = poseViews(pose);
  const bound = new Uint8Array(count);
  const moved = new Uint8Array(count);
  // Node matrices inside the model, before `root` places the whole model in the world.
  const modelMatrices = sliceViews(new Float32Array(count * 16), 16);
  const scratch = new Float32Array(16);
  let root = null;
  let rootChanged = false;

  const nameToIndex = new Map();
  nodes.forEach((n, i) => { if (!nameToIndex.has(n.name)) nameToIndex.set(n.name, i); });

  const rigid = nodes.map(() => []);
  const skinned = [];
  for (const obj of model.objects) {
    if (skins[obj.skinIndex]) skinned.push(obj);
    else if (nodes[obj.nodeIndex]) rigid[obj.nodeIndex].push(obj);
  }
  const jointViews = skins.map((skin) => ({
    inverseBind: sliceViews(skin.inverseBindMatrices, 16),
    out: sliceViews(skin.jointMatrices, 16),
  }));

  // Copies `matrix` into `dst` and says whether that changed anything.
  function store(matrix, dst) {
    let changed = false;
    for (let k = 0; k < 16; k++) {
      if (dst[k] !== matrix[k]) { dst[k] = matrix[k]; changed = true; }
    }
    return changed;
  }

  function place(obj, matrix, viewer) {
    placeObject(obj, matrix, decomposeMatrix(matrix), viewer);
  }

  return {
    names: nodes.map((n) => n.name),
    count,
    rest,
    pose,
    bound,
    find(track) {
      // Node numbers belong to the file the clip came from, so the name has to agree.
      if (nodes[track.targetNode]?.name === track.target) return track.targetNode;
      if (typeof track.target === 'number') return nodes[track.target] ? track.target : -1;
      return nameToIndex.get(track.target) ?? -1;
    },
    morphObjects(i) {
      const objects = model.objects.filter((o) => o.nodeIndex === i && o.mesh.targets);
      return objects.length > 0 ? { objects, rest: nodes[i].weights ?? objects[0].mesh.morphWeights ?? [] } : null;
    },
    setRootMatrix(m) {
      root = toMatrix(m, 'setRootMatrix');
      rootChanged = true;
    },
    // What sits on a moving node but cannot be moved by the mixer.
    unmovable() {
      const moves = bound.slice();
      for (const i of order) if (parents[i] >= 0 && moves[parents[i]]) moves[i] = 1;
      return [
        ...(model.scatterLayers ?? []).filter((l) => moves[l.nodeIndex]).map((l) => `instanced layer "${l.id}"`),
        ...(model.lights ?? []).filter((l) => moves[l.nodeIndex]).map((l) => `light "${l.id}"`),
      ];
    },
    readRest() {
      nodes.forEach((n, i) => {
        restView.pos[i].set(n.translation);
        restView.rot[i].set(n.rotation);
        restView.scale[i].set(n.scale);
      });
    },
    apply(viewer) {
      for (let k = 0; k < count; k++) {
        const i = order[k], node = nodes[i], parent = parents[i];
        let matrix = node.hasMatrix && !bound[i]
          ? node.localMatrix
          : mat4.fromTRS(view.pos[i], ZERO3, view.scale[i], view.rot[i], scratch);
        if (parent >= 0) matrix = mat4.multiply(modelMatrices[parent], matrix, scratch);
        moved[i] = store(matrix, modelMatrices[i]) ? 1 : 0;
        if (root) matrix = mat4.multiply(root, modelMatrices[i], scratch);
        if (!store(matrix, node.worldMatrix)) continue;
        for (const obj of rigid[i]) {
          place(obj, obj.instanceMatrix ? mat4.multiply(node.worldMatrix, obj.instanceMatrix) : node.worldMatrix, viewer);
        }
      }

      skins.forEach((skin, s) => {
        const { inverseBind, out } = jointViews[s];
        let changed = false;
        skin.jointNodeIndices.forEach((n, j) => {
          if (!moved[n]) return;
          mat4.multiply(modelMatrices[n], inverseBind[j], out[j]);
          if (skin.invMeshMatrix) mat4.multiply(skin.invMeshMatrix, out[j], out[j]);
          changed = true;
        });
        if (changed) viewer?.updateSkinMatrices(s, skin.jointMatrices);
      });
      if (rootChanged) {
        rootChanged = false;
        for (const obj of skinned) {
          const inv = skins[obj.skinIndex].invMeshMatrix;
          const rest = inv ? mat4.invert(inv) : mat4.identity();
          place(obj, root ? mat4.multiply(root, rest) : rest, viewer);
        }
      }
    },
  };
}

// The names and objects in a list, Map or { name: object } of mixer targets.
function listTargets(targets) {
  if (Array.isArray(targets)) return targets.map((obj, i) => [obj?.id ?? obj?.name ?? `target_${i}`, obj]);
  return targets instanceof Map ? [...targets].map(([k, v]) => [String(k), v]) : Object.entries(targets);
}

/**
 * Create a mixer that plays, blends and cross-fades clips.
 *
 * For an imported model pass the loaded asset. Its clips are added, and every update moves all of
 * its parts (rigid, skinned and morphed) in the scene and in the viewer:
 *
 *   const asset = await loadGLB('robot.glb');
 *   const viewer = await createViewer(canvas, asset.scene);
 *   const mixer = createAnimationMixer(asset);
 *   mixer.play('Walk');
 *   // every frame: mixer.update(dt, viewer);
 *
 * Also accepts a skeleton, scene objects to move by id, or { skeleton, targets, morphWeights, morphTargetCount }.
 */
export function createAnimationMixer(target = null) {
  const model = target?.scene ?? target;
  const isModel = [model?.nodes, model?.objects, model?.skins].every(Array.isArray) && model.nodes.length > 0;
  const isSkeleton = (x) => typeof x?.update === 'function' && x.jointMatrices instanceof Float32Array;

  const rigs = [];
  let skeleton = null;
  let ownMorphWeights = null;
  if (isModel) {
    rigs.push(createModelRig(model));
  } else if (isSkeleton(target)) {
    skeleton = target;
  } else if (target) {
    const isConfig = ['skeleton', 'morphWeights', 'morphTargetCount', 'targets', 'objects'].some((k) => k in target);
    const isOne = ['pos', 'translation', 'rot', 'quat', 'transform'].some((k) => k in target);
    if (isConfig) {
      if (target.skeleton && !isSkeleton(target.skeleton)) {
        throw new TypeError('createAnimationMixer: `skeleton` must come from createSkeleton()');
      }
      skeleton = target.skeleton ?? null;
      ownMorphWeights = target.morphWeights ?? (target.morphTargetCount > 0 ? new Float32Array(target.morphTargetCount) : null);
    }
    const list = isConfig ? target.targets ?? target.objects : isOne ? [target] : target;
    const entries = list ? listTargets(list) : [];
    for (const [name, obj] of entries) {
      if (!obj || typeof obj !== 'object') throw new TypeError(`createAnimationMixer: target "${name}" is not an object to move`);
    }
    if (entries.length > 0) rigs.push(createTargetsRig(entries));
  }
  if (skeleton) rigs.unshift(createSkeletonRig(skeleton));
  for (const rig of rigs) rig.blender = createPoseBlender(rig.count);

  const channels = [];
  const channelByObject = new Map();
  let sharedChannel = null;
  let sharedTarget;
  if (ownMorphWeights) channels.push(sharedChannel = createMorphChannel(ownMorphWeights, []));

  let sample = new Float32Array(16);
  const actionsByName = new Map();
  const actionList = [];
  let timeScale = 1;

  const activeClips = [];
  const updateResult = {
    jointMatrices: skeleton?.jointMatrices ?? (isModel ? model.skins[0]?.jointMatrices : null) ?? null,
    get morphWeights() { return sharedChannel?.out ?? null; },
    activeClips,
  };

  // Weights tracks go to the objects they name. A skeleton has no objects, so there one target's
  // weights come back from update() as `morphWeights`.
  function findMorphChannel(track) {
    for (const rig of rigs) {
      const i = rig.morphObjects ? rig.find(track) : -1;
      const found = i >= 0 ? rig.morphObjects(i) : null;
      if (!found) continue;
      const key = found.objects[0];
      if (!channelByObject.has(key)) {
        const out = new Float32Array(Math.max(track.stride, found.rest.length));
        out.set(found.rest);
        const channel = createMorphChannel(out, found.objects);
        channelByObject.set(key, channel);
        channels.push(channel);
      }
      return channelByObject.get(key);
    }
    if (!ownMorphWeights && rigs.some((rig) => rig.morphObjects)) return null;
    if (sharedTarget !== undefined && sharedTarget !== track.target) return null;
    sharedTarget = track.target;
    if (!sharedChannel) channels.push(sharedChannel = createMorphChannel(new Float32Array(track.stride), []));
    return sharedChannel;
  }

  function bindTrack(track) {
    if (track.path === 'weights') {
      const channel = findMorphChannel(track);
      return channel && { track, channel };
    }
    for (const rig of rigs) {
      const index = rig.find(track);
      if (index < 0) continue;
      if (rig.bound) rig.bound[index] = 1;
      return { track, rig, index };
    }
    return null;
  }

  function bindClip(clip, name) {
    const bindings = [];
    let unmatched = null;
    for (const track of clip.tracks) {
      if (track.stride > sample.length) sample = new Float32Array(track.stride);
      const binding = bindTrack(track);
      if (binding) bindings.push(binding);
      else unmatched ??= track;
    }
    if (unmatched) {
      const hint = unmatched.targetNode !== undefined && !isModel
        ? ' Pass the loaded asset, createAnimationMixer(asset), to play every track of an imported clip.'
        : didYouMean(unmatched.target, rigs.flatMap((rig) => rig.names));
      console.warn(
        `[Gelatin4/anim] Clip "${name}" bound ${bindings.length}/${clip.tracks.length} tracks: nothing to move for target ${JSON.stringify(unmatched.target)} (${unmatched.path}).${hint}`,
      );
    }
    const still = isModel ? rigs[0].unmovable() : [];
    if (still.length > 0) {
      console.warn(`[Gelatin4/anim] Clip "${name}" moves nodes that carry ${still.join(', ')}, which stay where they are: the mixer moves mesh objects only.`);
    }
    return bindings;
  }

  function addClip(clip, alias = null) {
    if (!Array.isArray(clip?.tracks)) {
      throw new TypeError('addClip expects a clip with a `tracks` array, as made by createAnimationClip() or loadGLB()');
    }
    const ready = clip.tracks.every((t) =>
      t.stride !== undefined && t.times instanceof Float32Array && t.values instanceof Float32Array
      && TRACK_PATHS[t.path] === t.path && INTERPOLATIONS.includes(t.interpolation));
    const normClip = ready ? clip : createAnimationClip(clip.name, clip.tracks);
    const name = alias || normClip.name;
    if (!name) throw new Error('addClip requires a clip with a name or an explicit alias');

    const bindings = bindClip(normClip, name);
    const existing = actionsByName.get(name);
    if (existing) {
      console.warn(
        `[Gelatin4/anim] Animation clip "${name}" already exists on this mixer and is being overwritten. Pass a unique alias to addClip(clip, alias) to keep both.`,
      );
      existing.clip = normClip;
      existing.bindings = bindings;
      return existing;
    }
    const action = {
      name,
      clip: normClip,
      bindings,
      active: false,
      paused: false,
      time: 0,
      _phase: 0,
      _lastFoldedTime: 0,
      weight: 0,
      speed: 1,
      loop: 'repeat',
      direction: 1,
      fading: false,
      fadeStartWeight: 0,
      fadeTargetWeight: 0,
      fadeElapsed: 0,
      fadeDuration: 0,
      stopOnFadeEnd: false,
    };
    actionsByName.set(name, action);
    actionList.push(action);
    return action;
  }

  function getAction(nameOrClip) {
    if (typeof nameOrClip === 'string') {
      const a = actionsByName.get(nameOrClip);
      if (a) return a;
      const names = [...actionsByName.keys()];
      throw new Error(
        `Animation clip "${nameOrClip}" is not registered on this mixer.${didYouMean(nameOrClip, names)} Registered clips: ${names.join(', ') || 'none'}`,
      );
    }
    if (nameOrClip && typeof nameOrClip === 'object' && nameOrClip.name) {
      return actionsByName.get(nameOrClip.name) ?? addClip(nameOrClip);
    }
    throw new Error('Expected clip name or clip object');
  }

  function setActionTime(action, time) {
    action.time = time;
    action._phase = time;
    action._lastFoldedTime = time;
  }

  function play(name, opts = {}) {
    const action = getAction(name);
    action.active = true;
    action.paused = false;
    action.loop = normalizeLoopMode(opts.loop);
    action.weight = Math.max(0, opts.weight ?? 1);
    action.speed = opts.speed ?? 1;
    setActionTime(action, opts.time ?? 0);
    action.direction = 1;
    action.fading = false;
    action.stopOnFadeEnd = false;
    return action;
  }

  function stopAction(action) {
    action.active = false;
    action.weight = 0;
    setActionTime(action, 0);
    action.fading = false;
    action.stopOnFadeEnd = false;
  }

  function startFade(action, weight, duration, stopAtEnd) {
    action.fading = true;
    action.fadeStartWeight = action.weight;
    action.fadeTargetWeight = weight;
    action.fadeElapsed = 0;
    action.fadeDuration = duration;
    action.stopOnFadeEnd = stopAtEnd;
  }

  function crossFadeTo(name, fadeDuration = 0.25, opts = {}) {
    const target = getAction(name);
    const weight = Math.max(0, opts.weight ?? 1);
    for (const a of actionList) {
      if (a === target || !a.active) continue;
      if (fadeDuration > 0) startFade(a, 0, fadeDuration, true);
      else stopAction(a);
    }

    if (!target.active) {
      setActionTime(target, 0);
      target.direction = 1;
      target.weight = 0;
    }
    if (opts.time !== undefined) setActionTime(target, opts.time);
    if (opts.loop !== undefined) target.loop = normalizeLoopMode(opts.loop);
    if (opts.speed !== undefined) target.speed = opts.speed;
    target.active = true;
    target.paused = false;
    if (fadeDuration > 0) {
      startFade(target, weight, fadeDuration, false);
    } else {
      target.weight = weight;
      target.fading = false;
      target.stopOnFadeEnd = false;
    }
    return target;
  }

  function stop(name = null) {
    if (name === null) actionList.forEach(stopAction);
    else stopAction(getAction(name));
  }

  function setWeight(name, w) {
    const action = getAction(name);
    action.weight = Math.max(0, w);
    action.fading = false;
    action.stopOnFadeEnd = false;
  }

  function setTimeScale(s) {
    timeScale = Number.isFinite(s) ? s : 1;
  }

  // Places the whole model or skeleton in the world; null puts it back where the file has it.
  function setRootMatrix(m) {
    const movable = rigs.filter((rig) => rig.setRootMatrix);
    if (movable.length === 0) {
      throw new Error('setRootMatrix needs a mixer made from an imported asset or a skeleton; move plain targets directly');
    }
    for (const rig of movable) rig.setRootMatrix(m);
  }

  function advanceActionTime(action, scaledDt) {
    const dur = action.clip.duration;
    if (dur <= 0) {
      action.time = 0;
      action._phase = 0;
      action._lastFoldedTime = 0;
      return;
    }
    const mode = action.loop;
    if (mode === 'pingpong') {
      const period = dur * 2;
      if (action.time !== action._lastFoldedTime) {
        action._phase = action.direction < 0 ? period - action.time : action.time;
      }
      let phase = action._phase + scaledDt * action.speed;
      phase = ((phase % period) + period) % period;
      action._phase = phase;
      if (phase <= dur) {
        action.time = phase;
        action.direction = 1;
      } else {
        action.time = period - phase;
        action.direction = -1;
      }
      action._lastFoldedTime = action.time;
      return;
    }

    let t = action.time + scaledDt * action.speed;
    if (mode === 'repeat') {
      action.time = ((t % dur) + dur) % dur;
    } else {
      // 'once' — clamp cleanly at ends
      action.time = t < 0 ? 0 : t > dur ? dur : t;
    }
    action._phase = action.time;
    action._lastFoldedTime = action.time;
  }

  // Advance playback and show the blended pose. With a viewer, what moved is also moved on screen.
  function update(dt = 0, viewer = null) {
    if (viewer && typeof viewer.updateTransform !== 'function') {
      throw new TypeError('mixer.update(dt, viewer): viewer must be what `await createViewer(...)` returned');
    }
    const scaledDt = (Number.isFinite(dt) ? dt : 0) * timeScale;
    for (const rig of rigs) rig.blender.reset();
    for (const channel of channels) channel.reset();
    activeClips.length = 0;

    for (const action of actionList) {
      if (!action.active) continue;

      if (action.fading) {
        action.fadeElapsed += Math.abs(scaledDt);
        const f = action.fadeDuration > 0 ? Math.min(1, action.fadeElapsed / action.fadeDuration) : 1;
        action.weight = action.fadeStartWeight + (action.fadeTargetWeight - action.fadeStartWeight) * f;
        if (f >= 1) {
          action.fading = false;
          action.weight = action.fadeTargetWeight;
          if (action.stopOnFadeEnd && action.weight <= 0) {
            action.active = false;
            action.stopOnFadeEnd = false;
            continue;
          }
        }
      }

      if (!action.paused) advanceActionTime(action, scaledDt);
      if (action.weight <= 0) continue;
      activeClips.push(action.name);

      for (const { track, rig, index, channel } of action.bindings) {
        sampleTrack(track, action.time, sample, 0);
        if (channel) channel.add(sample, track.stride, action.weight);
        else rig.blender.add(index, track.path, sample, action.weight);
      }
    }

    for (const rig of rigs) {
      rig.readRest?.();
      rig.blender.resolve(rig.rest, rig.pose);
      rig.apply(viewer);
    }
    for (const channel of channels) channel.resolve(viewer);
    return updateResult;
  }

  if (isModel) for (const clip of model.animations ?? []) addClip(clip);

  return {
    skeleton,
    get morphWeights() { return sharedChannel?.out ?? null; },
    get timeScale() { return timeScale; },
    get clipNames() { return [...actionsByName.keys()]; },
    addClip,
    play,
    crossFadeTo,
    stop,
    setWeight,
    setTimeScale,
    setRootMatrix,
    getAction(name) { return actionsByName.get(name) ?? null; },
    update,
  };
}

// ============================================================================
// 4. Analytical Law-of-Cosines 2-Bone IK Solver (C1 Smooth Reach Clamping)
// ============================================================================

/**
 * Exact analytical law-of-cosines 2-bone inverse kinematics solver with smooth reach clamping.
 * Never NaNs or hyperextends, and returns local-hierarchy-ready `upperQuat` & `lowerQuat`
 * such that rotating `(midPos - rootPos)` by `upperQuat` produces `solvedMid - rootPos` and
 * rotating `(endPos - midPos)` by `quatMultiply(upperQuat, lowerQuat)` produces `solvedEnd - solvedMid`.
 *
 * @param {number[] | Float32Array} rootPos
 * @param {number[] | Float32Array} midPos
 * @param {number[] | Float32Array} endPos
 * @param {number[] | Float32Array} targetPos
 * @param {number[] | Float32Array | null} [polePos=null]
 */
export function solveTwoBoneIK(rootPos, midPos, endPos, targetPos, polePos = null) {
  const ax = rootPos[0], ay = rootPos[1], az = rootPos[2];
  const bx = midPos[0],  by = midPos[1],  bz = midPos[2];
  const cx = endPos[0],  cy = endPos[1],  cz = endPos[2];
  const tx = targetPos[0], ty = targetPos[1], tz = targetPos[2];

  const v1x = bx - ax, v1y = by - ay, v1z = bz - az;
  const v2x = cx - bx, v2y = cy - by, v2z = cz - bz;
  const L1 = Math.hypot(v1x, v1y, v1z);
  const L2 = Math.hypot(v2x, v2y, v2z);

  if (L1 < EPS || L2 < EPS) {
    return {
      midPos: [bx, by, bz],
      endPos: [cx, cy, cz],
      upperQuat: [0, 0, 0, 1],
      lowerQuat: [0, 0, 0, 1],
      reached: false,
    };
  }

  const d1 = [v1x / L1, v1y / L1, v1z / L1];
  const d2 = [v2x / L2, v2y / L2, v2z / L2];

  // Target vector & raw distance
  let ux = tx - ax, uy = ty - ay, uz = tz - az;
  const dRaw = Math.hypot(ux, uy, uz);

  if (dRaw > EPS) {
    const invD = 1 / dRaw;
    ux *= invD;
    uy *= invD;
    uz *= invD;
  } else {
    // Target coincides with root: fall back smoothly to initial root->end or upper bone direction
    const ex = cx - ax, ey = cy - ay, ez = cz - az;
    const eLen = Math.hypot(ex, ey, ez);
    if (eLen > EPS) {
      ux = ex / eLen; uy = ey / eLen; uz = ez / eLen;
    } else {
      ux = d1[0]; uy = d1[1]; uz = d1[2];
    }
  }

  // C1-smooth reach clamping inside (|L1 - L2|, L1 + L2) so acos never singularities or hyperextends
  const dMin = Math.abs(L1 - L2);
  const dMax = L1 + L2;
  const reachTol = Math.max(1e-4, 1e-4 * dMax);
  const reached = dRaw >= dMin - reachTol && dRaw <= dMax + reachTol;

  const eps = Math.min(1e-5 * dMax, 1e-5);
  const minKnee = dMin + eps;
  const maxKnee = Math.max(minKnee, dMax - eps);
  const halfEps = 0.5 * eps;

  let d;
  if (dRaw > maxKnee) {
    const excess = dRaw - maxKnee;
    d = maxKnee + halfEps * (excess / (excess + halfEps));
  } else if (dRaw < minKnee) {
    const excess = minKnee - dRaw;
    d = minKnee - halfEps * (excess / (excess + halfEps));
  } else {
    d = dRaw;
  }

  // Exact Law of Cosines for angle alpha between target axis u and upper bone
  let cosAlpha = (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d);
  if (cosAlpha > 1) cosAlpha = 1;
  else if (cosAlpha < -1) cosAlpha = -1;
  const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

  // Build orthonormal bend-plane direction `p` perpendicular to target axis `u`
  let px, py, pz;
  if (polePos) {
    px = polePos[0] - ax;
    py = polePos[1] - ay;
    pz = polePos[2] - az;
  } else {
    px = v1x;
    py = v1y;
    pz = v1z;
  }

  let proj = px * ux + py * uy + pz * uz;
  px -= proj * ux;
  py -= proj * uy;
  pz -= proj * uz;
  let pLen = Math.hypot(px, py, pz);

  // Fallback 1: initial bend direction perpendicular to u
  if (pLen < 1e-6) {
    proj = v1x * ux + v1y * uy + v1z * uz;
    px = v1x - proj * ux;
    py = v1y - proj * uy;
    pz = v1z - proj * uz;
    pLen = Math.hypot(px, py, pz);
  }
  // Fallback 2: guaranteed non-collinear world axis
  if (pLen < 1e-6) {
    const refX = Math.abs(uz) < 0.9 ? 0 : 1;
    const refY = 0;
    const refZ = Math.abs(uz) < 0.9 ? 1 : 0;
    proj = refX * ux + refY * uy + refZ * uz;
    px = refX - proj * ux;
    py = refY - proj * uy;
    pz = refZ - proj * uz;
    pLen = Math.hypot(px, py, pz) || 1;
  }
  px /= pLen;
  py /= pLen;
  pz /= pLen;

  // Solved world-space mid and end positions
  const solvedMid = [
    ax + (L1 * cosAlpha) * ux + (L1 * sinAlpha) * px,
    ay + (L1 * cosAlpha) * uy + (L1 * sinAlpha) * py,
    az + (L1 * cosAlpha) * uz + (L1 * sinAlpha) * pz,
  ];
  const solvedEnd = [
    ax + d * ux,
    ay + d * uy,
    az + d * uz,
  ];

  // Solved unit bone directions
  const nd1 = [
    (solvedMid[0] - ax) / L1,
    (solvedMid[1] - ay) / L1,
    (solvedMid[2] - az) / L1,
  ];
  const nd2 = [
    (solvedEnd[0] - solvedMid[0]) / L2,
    (solvedEnd[1] - solvedMid[1]) / L2,
    (solvedEnd[2] - solvedMid[2]) / L2,
  ];

  // Solved bend-plane normal n' = normalize(u x p)
  const nSolvedX = uy * pz - uz * py;
  const nSolvedY = uz * px - ux * pz;
  const nSolvedZ = ux * py - uy * px;
  const nSolvedLen = Math.hypot(nSolvedX, nSolvedY, nSolvedZ);
  const nSolved = nSolvedLen > EPS
    ? [nSolvedX / nSolvedLen, nSolvedY / nSolvedLen, nSolvedZ / nSolvedLen]
    : null;

  // Upper bone rotation: align rest d1 -> solved nd1 (and preserve bend-plane normal if rest pose was bent)
  let upperQuat = quatFromToUnit(d1, nd1, nSolved);

  const nRestX = d1[1] * d2[2] - d1[2] * d2[1];
  const nRestY = d1[2] * d2[0] - d1[0] * d2[2];
  const nRestZ = d1[0] * d2[1] - d1[1] * d2[0];
  const nRestLen = Math.hypot(nRestX, nRestY, nRestZ);
  if (nRestLen > 1e-5 && nSolved) {
    const nRest = [nRestX / nRestLen, nRestY / nRestLen, nRestZ / nRestLen];
    const nSwung = quatRotateVec3(upperQuat, nRest);
    // Project nSwung orthogonal to nd1 and measure signed twist angle to nSolved
    const dProj = nSwung[0] * nd1[0] + nSwung[1] * nd1[1] + nSwung[2] * nd1[2];
    const sx = nSwung[0] - dProj * nd1[0];
    const sy = nSwung[1] - dProj * nd1[1];
    const sz = nSwung[2] - dProj * nd1[2];
    const sLen = Math.hypot(sx, sy, sz);
    if (sLen > 1e-6) {
      const ux0 = sx / sLen, uy0 = sy / sLen, uz0 = sz / sLen;
      const cosT = Math.max(-1, Math.min(1, ux0 * nSolved[0] + uy0 * nSolved[1] + uz0 * nSolved[2]));
      const cxT = uy0 * nSolved[2] - uz0 * nSolved[1];
      const cyT = uz0 * nSolved[0] - ux0 * nSolved[2];
      const czT = ux0 * nSolved[1] - uy0 * nSolved[0];
      const sinT = cxT * nd1[0] + cyT * nd1[1] + czT * nd1[2];
      const twistAngle = Math.atan2(sinT, cosT);
      if (Math.abs(twistAngle) > 1e-7) {
        upperQuat = quatNormalize(quatMultiply(quatFromAxisAngle(nd1, twistAngle), upperQuat));
      }
    }
  }

  // Lower bone local rotation: satisfies quatRotateVec3(upperQuat * lowerQuat, d2) === nd2
  const invUpper = [-upperQuat[0], -upperQuat[1], -upperQuat[2], upperQuat[3]];
  const localTargetD2 = quatRotateVec3(invUpper, nd2);
  const localHingeAxis = nSolved ? quatRotateVec3(invUpper, nSolved) : null;
  const lowerQuat = quatFromToUnit(d2, localTargetD2, localHingeAxis);

  return {
    midPos: solvedMid,
    endPos: solvedEnd,
    upperQuat,
    lowerQuat,
    reached,
  };
}

/**
 * Solve 2-bone IK directly on a hierarchical `skeleton` and apply the converted
 * local joint rotations to `rootJoint` and `midJoint`, properly honoring arbitrary
 * parent/rest rotations and skeleton root transforms.
 *
 * @param {object} skeleton - Skeleton created by `createSkeleton()`
 * @param {number | string} rootJoint
 * @param {number | string} midJoint
 * @param {number | string} endJoint
 * @param {number[] | Float32Array} targetPos - Target world position
 * @param {number[] | Float32Array | null} [polePos=null] - Optional pole world position
 */
export function applyTwoBoneIK(skeleton, rootJoint, midJoint, endJoint, targetPos, polePos = null) {
  const a = skeleton.resolveJoint(rootJoint);
  const b = skeleton.resolveJoint(midJoint);
  const c = skeleton.resolveJoint(endJoint);
  if (a < 0 || b < 0 || c < 0) {
    throw new Error(`applyTwoBoneIK: unresolved joint(s) (${rootJoint}, ${midJoint}, ${endJoint})`);
  }

  skeleton.update();
  const rootPos = skeleton.getJointWorldPosition(a);
  const midPos = skeleton.getJointWorldPosition(b);
  const endPos = skeleton.getJointWorldPosition(c);

  const ik = solveTwoBoneIK(rootPos, midPos, endPos, targetPos, polePos);

  const worldParentQuat = (jointIdx) => {
    const p = skeleton.parents[jointIdx];
    if (p >= 0) return decomposeMatrix(skeleton.worldMatrices, p * 16).rotation;
    // Recover effective root-ancestor rotation (handles both skeleton.rootMatrix and per-root parentWorldMatrix)
    const jWorld = decomposeMatrix(skeleton.worldMatrices, jointIdx * 16).rotation;
    const jLocal = [
      skeleton.localRot[jointIdx * 4],
      skeleton.localRot[jointIdx * 4 + 1],
      skeleton.localRot[jointIdx * 4 + 2],
      skeleton.localRot[jointIdx * 4 + 3],
    ];
    return quatNormalize(quatMultiply(jWorld, quatConjugate(jLocal)));
  };

  // Convert upper world-space delta rotation into joint `a`'s local rotation
  const qAParentWorld = worldParentQuat(a);
  const qAWorldOld = decomposeMatrix(skeleton.worldMatrices, a * 16).rotation;
  const qBWorldOld = decomposeMatrix(skeleton.worldMatrices, b * 16).rotation;
  const upperLocalQuat = quatNormalize(
    quatMultiply(quatConjugate(qAParentWorld), quatMultiply(ik.upperQuat, qAWorldOld)),
  );
  skeleton.setJointPose(a, { rot: upperLocalQuat });
  skeleton.update();

  // Convert lower world-space delta rotation (upperQuat * lowerQuat) into joint `b`'s local rotation
  const qBParentWorldNew = worldParentQuat(b);
  const lowerWorldDelta = quatNormalize(quatMultiply(ik.upperQuat, ik.lowerQuat));
  const lowerLocalQuat = quatNormalize(
    quatMultiply(quatConjugate(qBParentWorldNew), quatMultiply(lowerWorldDelta, qBWorldOld)),
  );
  skeleton.setJointPose(b, { rot: lowerLocalQuat });
  skeleton.update();

  return {
    ...ik,
    upperLocalQuat,
    lowerLocalQuat,
  };
}

// ============================================================================
// 5. Deterministic 4-Bone CPU Linear-Blend Skinning (Matching GPU Vertex LBS)
// ============================================================================

/**
 * Deterministic 4-bone linear-blend skinning of mesh positions and normals.
 * Matches GPU vertex shader LBS for software rendering, hit-testing, and tests.
 *
 * @param {{
 *   positions: Float32Array,
 *   normals?: Float32Array,
 *   joints: Uint16Array | Uint8Array | Uint32Array | number[],
 *   weights: Float32Array | number[],
 *   morphTargets?: Array<{ positions?: Float32Array, normals?: Float32Array }>
 * }} mesh
 * @param {Float32Array | { jointMatrices: Float32Array }} jointMatrices
 * @param {{ positions?: Float32Array, normals?: Float32Array, morphWeights?: Float32Array | number[], computeBounds?: boolean }} [opts]
 */
export function skinMeshCPU(mesh, jointMatrices, opts = {}) {
  const mats = jointMatrices instanceof Float32Array ? jointMatrices : jointMatrices?.jointMatrices;
  if (!mats) throw new Error('skinMeshCPU requires a Float32Array of jointMatrices or a skeleton');

  const srcPos = mesh.positions;
  const srcNrm = mesh.normals ?? null;
  const joints = mesh.joints;
  const weights = mesh.weights;
  const vCount = (srcPos.length / 3) | 0;
  const jointCount = (mats.length / 16) | 0;

  const outPos = opts.positions && opts.positions.length >= vCount * 3
    ? opts.positions
    : new Float32Array(vCount * 3);
  const outNrm = srcNrm
    ? (opts.normals && opts.normals.length >= vCount * 3 ? opts.normals : new Float32Array(vCount * 3))
    : null;

  const morphTargets = mesh.morphTargets ?? mesh.targets;
  const morphWeights = opts.morphWeights ?? null;
  const morphLen = morphTargets && morphWeights ? Math.min(morphTargets.length, morphWeights.length) : 0;

  for (let v = 0; v < vCount; v++) {
    const p3 = v * 3;
    const j4 = v * 4;

    let px = srcPos[p3];
    let py = srcPos[p3 + 1];
    let pz = srcPos[p3 + 2];
    let nx = srcNrm ? srcNrm[p3] : 0;
    let ny = srcNrm ? srcNrm[p3 + 1] : 1;
    let nz = srcNrm ? srcNrm[p3 + 2] : 0;

    // Optional morph target delta accumulation (glTF 2.0: morphs applied before skinning)
    for (let t = 0; t < morphLen; t++) {
      const mw = morphWeights[t];
      if (mw === 0) continue;
      const mt = morphTargets[t];
      const dp = mt?.positions ?? mt?.positionDeltas;
      const dn = mt?.normals ?? mt?.normalDeltas;
      if (dp) {
        px += dp[p3] * mw;
        py += dp[p3 + 1] * mw;
        pz += dp[p3 + 2] * mw;
      }
      if (srcNrm && dn) {
        nx += dn[p3] * mw;
        ny += dn[p3 + 1] * mw;
        nz += dn[p3 + 2] * mw;
      }
    }

    let w0 = weights[j4];
    let w1 = weights[j4 + 1];
    let w2 = weights[j4 + 2];
    let w3 = weights[j4 + 3];

    const j0 = joints[j4];
    const j1 = joints[j4 + 1];
    const j2 = joints[j4 + 2];
    const j3 = joints[j4 + 3];

    // Guard out-of-range joint indices and renormalize active weights
    if (j0 >= jointCount) w0 = 0;
    if (j1 >= jointCount) w1 = 0;
    if (j2 >= jointCount) w2 = 0;
    if (j3 >= jointCount) w3 = 0;

    const wSum = w0 + w1 + w2 + w3;
    if (wSum <= EPS) {
      outPos[p3] = px;
      outPos[p3 + 1] = py;
      outPos[p3 + 2] = pz;
      if (outNrm) {
        const nLen = Math.hypot(nx, ny, nz);
        if (nLen > EPS) {
          const inv = 1 / nLen;
          outNrm[p3] = nx * inv;
          outNrm[p3 + 1] = ny * inv;
          outNrm[p3 + 2] = nz * inv;
        } else {
          outNrm[p3] = 0; outNrm[p3 + 1] = 1; outNrm[p3 + 2] = 0;
        }
      }
      continue;
    }

    if (Math.abs(wSum - 1) > 1e-6) {
      const invW = 1 / wSum;
      w0 *= invW; w1 *= invW; w2 *= invW; w3 *= invW;
    }

    // Linearly blend 3x4 affine skinning matrix M = sum(w_k * J_{j_k})
    let m0 = 0, m1 = 0, m2 = 0;
    let m4 = 0, m5 = 0, m6 = 0;
    let m8 = 0, m9 = 0, m10 = 0;
    let m12 = 0, m13 = 0, m14 = 0;

    if (w0 !== 0) {
      const o = j0 * 16;
      m0 += mats[o] * w0;     m1 += mats[o + 1] * w0;  m2 += mats[o + 2] * w0;
      m4 += mats[o + 4] * w0; m5 += mats[o + 5] * w0;  m6 += mats[o + 6] * w0;
      m8 += mats[o + 8] * w0; m9 += mats[o + 9] * w0;  m10 += mats[o + 10] * w0;
      m12 += mats[o + 12] * w0; m13 += mats[o + 13] * w0; m14 += mats[o + 14] * w0;
    }
    if (w1 !== 0) {
      const o = j1 * 16;
      m0 += mats[o] * w1;     m1 += mats[o + 1] * w1;  m2 += mats[o + 2] * w1;
      m4 += mats[o + 4] * w1; m5 += mats[o + 5] * w1;  m6 += mats[o + 6] * w1;
      m8 += mats[o + 8] * w1; m9 += mats[o + 9] * w1;  m10 += mats[o + 10] * w1;
      m12 += mats[o + 12] * w1; m13 += mats[o + 13] * w1; m14 += mats[o + 14] * w1;
    }
    if (w2 !== 0) {
      const o = j2 * 16;
      m0 += mats[o] * w2;     m1 += mats[o + 1] * w2;  m2 += mats[o + 2] * w2;
      m4 += mats[o + 4] * w2; m5 += mats[o + 5] * w2;  m6 += mats[o + 6] * w2;
      m8 += mats[o + 8] * w2; m9 += mats[o + 9] * w2;  m10 += mats[o + 10] * w2;
      m12 += mats[o + 12] * w2; m13 += mats[o + 13] * w2; m14 += mats[o + 14] * w2;
    }
    if (w3 !== 0) {
      const o = j3 * 16;
      m0 += mats[o] * w3;     m1 += mats[o + 1] * w3;  m2 += mats[o + 2] * w3;
      m4 += mats[o + 4] * w3; m5 += mats[o + 5] * w3;  m6 += mats[o + 6] * w3;
      m8 += mats[o + 8] * w3; m9 += mats[o + 9] * w3;  m10 += mats[o + 10] * w3;
      m12 += mats[o + 12] * w3; m13 += mats[o + 13] * w3; m14 += mats[o + 14] * w3;
    }

    outPos[p3]     = m0 * px + m4 * py + m8  * pz + m12;
    outPos[p3 + 1] = m1 * px + m5 * py + m9  * pz + m13;
    outPos[p3 + 2] = m2 * px + m6 * py + m10 * pz + m14;

    if (outNrm) {
      // Exact cofactor 3x3 normal transform (equals M3x3 up to positive scale for rigid/uniform bones,
      // and remains exact under non-uniform bone scaling!)
      let c00 = m5 * m10 - m6 * m9;
      let c01 = m6 * m8  - m4 * m10;
      let c02 = m4 * m9  - m5 * m8;
      let c10 = m9 * m2  - m10 * m1;
      let c11 = m10 * m0 - m8 * m2;
      let c12 = m8 * m1  - m9 * m0;
      let c20 = m1 * m6  - m2 * m5;
      let c21 = m2 * m4  - m0 * m6;
      let c22 = m0 * m5  - m1 * m4;

      const det = m0 * c00 + m1 * c01 + m2 * c02;
      let tx, ty, tz;
      if (Math.abs(det) > 1e-10) {
        const sgn = det < 0 ? -1 : 1;
        tx = (c00 * nx + c10 * ny + c20 * nz) * sgn;
        ty = (c01 * nx + c11 * ny + c21 * nz) * sgn;
        tz = (c02 * nx + c12 * ny + c22 * nz) * sgn;
      } else {
        tx = m0 * nx + m4 * ny + m8  * nz;
        ty = m1 * nx + m5 * ny + m9  * nz;
        tz = m2 * nx + m6 * ny + m10 * nz;
      }
      const nLen = Math.hypot(tx, ty, tz);
      if (nLen > 1e-10) {
        const inv = 1 / nLen;
        outNrm[p3]     = tx * inv;
        outNrm[p3 + 1] = ty * inv;
        outNrm[p3 + 2] = tz * inv;
      } else {
        outNrm[p3]     = 0;
        outNrm[p3 + 1] = 1;
        outNrm[p3 + 2] = 0;
      }
    }
  }

  const result = { positions: outPos, normals: outNrm };
  if (opts.computeBounds !== false) {
    result.bounds = computeBounds(outPos);
  }
  return result;
}

// ============================================================================
// 6. Procedural 3-Bone Articulated Winged/Armature Rig Fixture
// ============================================================================

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function computeAreaWeightedNormals(positions, indices) {
  const vCount = (positions.length / 3) | 0;
  const normals = new Float32Array(vCount * 3);
  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i] * 3;
    const i1 = indices[i + 1] * 3;
    const i2 = indices[i + 2] * 3;

    const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
    const e1x = positions[i1] - ax, e1y = positions[i1 + 1] - ay, e1z = positions[i1 + 2] - az;
    const e2x = positions[i2] - ax, e2y = positions[i2 + 1] - ay, e2z = positions[i2 + 2] - az;

    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    normals[i0] += nx; normals[i0 + 1] += ny; normals[i0 + 2] += nz;
    normals[i1] += nx; normals[i1 + 1] += ny; normals[i1 + 2] += nz;
    normals[i2] += nx; normals[i2 + 1] += ny; normals[i2 + 2] += nz;
  }

  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-10) {
      const inv = 1 / len;
      normals[o] *= inv;
      normals[o + 1] *= inv;
      normals[o + 2] *= inv;
    } else {
      normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0;
    }
  }
  return normals;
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

  const normals = computeAreaWeightedNormals(positions, indices);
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
