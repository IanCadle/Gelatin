// @gelatin/engine/anim — Zero-dependency runtime skeletal animation, hemisphere-aligned Nlerp
// & additive blend tree, Bollo inertialization, bone masks, root motion, DQS/LBS, and analytic 2-bone + FABRIK IK.
// Conventions: column-major Float32Array(16) matrices, right-handed Y-up metres, [x, y, z, w] quaternions.

import {
  createTrackCursor, didYouMean, entryTransform, eulerToQuat, mat4, moveEntry,
  quatNormalize, quatToEuler, sampleTrack, warnUnknownKeys,
} from '../core/index.mjs';
import {
  EPS, clampQuinticVelocity, mat4ToDualQuat, mat4ToQuat, parentFirstOrder,
  quatConjugate, quatExp, quatExtractTwistY, quatFromAxisAngle, quatFromToUnit,
  quatLog, quatMultiply, quatRotateVec3, quatScaleAngle, quatSwingTwist, quinticInertialValue,
  skinVerticesDualQuat, skinVerticesLBS, solveFABRIK, stepSpringDamper,
} from './math.mjs';

export { quatSwingTwist, skinVerticesLBS, skinVerticesDualQuat };

const ZERO3 = Object.freeze([0, 0, 0]);
const UP_Y = Object.freeze([0, 1, 0]);
const ID_QUAT = Object.freeze([0, 0, 0, 1]);

function finite(value, what) {
  if (!Number.isFinite(value)) throw new RangeError(`${what} must be a finite number, got ${typeof value === 'object' ? JSON.stringify(value) : value}`);
  return value;
}

// Names other engines use for the place of a thing. Ignoring them would leave it at its starting place.
const OTHER_NAMES = { position: 'pos', translation: 'pos', rotation: 'rot', quaternion: 'quat' };
function checkPlace(thing, what) {
  const key = Object.keys(OTHER_NAMES).find((k) => k in thing && !(OTHER_NAMES[k] in thing));
  if (key) throw new TypeError(`${what} has "${key}". Use "${OTHER_NAMES[key]}".`);
}

// `rot` is YXZ Euler angles or a quaternion; missing means no turn.
function writeRotInput(rot, out, off) {
  quatNormalize(rot?.length === 3 ? eulerToQuat(...rot) : rot ?? ID_QUAT, out, 0, off);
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

function checkEnum(val, def, a, b, label, where) {
  if (val === undefined || val === a) return val ?? def;
  if (val === b) return b;
  throw new RangeError(`${where}: ${label} must be "${a}" or "${b}", got ${JSON.stringify(val)}`);
}
const checkSkinningMode = (m, w) => checkEnum(m, 'lbs', 'lbs', 'dqs', 'skinningMode', w);
const checkBlendMode = (m, w) => checkEnum(m, 'override', 'override', 'additive', 'blendMode', w);
const checkFadeMode = (m, w) => checkEnum(m, 'crossfade', 'crossfade', 'inertial', 'fadeMode', w);
const checkInertialMode = (m, w) => checkEnum(m, 'quintic', 'quintic', 'spring', 'inertialMode', w);

// ============================================================================
// 1. Skeleton (SoA Dirty-Flagged Joint Pose, DQS/LBS, Double-Buffered prevJoints)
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
    checkPlace(j, `createSkeleton: joint "${names[i]}"`);
    if (!nameToIndex.has(names[i])) nameToIndex.set(names[i], i);
    if (typeof j.nodeIndex === 'number' && !nodeIndexToJoint.has(j.nodeIndex)) nodeIndexToJoint.set(j.nodeIndex, i);
  }
  if (!skin && nodeIndexToJoint.size > 0 && opts?.invMeshMatrix === undefined) {
    console.warn(
      '[Gelatin/anim] createSkeleton got the joints of an imported skin without the skin, so the placement of its mesh is lost. Pass the skin itself: createSkeleton(asset.skins[0]).',
    );
  }

  const parents = new Int32Array(jointCount).fill(-1);
  for (let i = 0; i < jointCount; i++) {
    const parent = joints[i].parent ?? -1;
    const p = typeof parent === 'string' ? nameToIndex.get(parent) : parent;
    if (!Number.isInteger(p) || p >= jointCount) {
      throw new Error(
        `createSkeleton: joint "${names[i]}" has unknown parent ${JSON.stringify(parent)}.${didYouMean(parent, names)}`,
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
  const prevJointMatrices = new Float32Array(jointCount * 16);
  const localDirty = new Uint8Array(jointCount).fill(1);
  const worldDirty = new Uint8Array(jointCount).fill(1);
  const local = sliceViews(localMatrices, 16);
  const world = sliceViews(worldMatrices, 16);
  const inverseBind = sliceViews(inverseBindMatrices, 16);
  const mulScratch = new Float32Array(16);

  for (let i = 0; i < jointCount; i++) {
    const j = joints[i];
    bindPos.set(j.pos ?? ZERO3, i * 3);
    writeRotInput(j.rot, bindRot, i * 4);
    bindScale.set(j.scale ?? [1, 1, 1], i * 3);
  }
  const localPos = bindPos.slice();
  const localRot = bindRot.slice();
  const localScale = bindScale.slice();
  const cachedPos = localPos.slice();
  const cachedRot = localRot.slice();
  const cachedScale = localScale.slice();
  const pos = sliceViews(localPos, 3);
  const scale = sliceViews(localScale, 3);

  let skinningMode = checkSkinningMode(opts?.skinningMode, 'createSkeleton');
  let dualQuatPalette = skinningMode === 'dqs' ? new Float32Array(jointCount * 8) : null;
  let prevDualQuatPalette = skinningMode === 'dqs' ? new Float32Array(jointCount * 8) : null;
  let rootMatrix = null;
  let invMeshMatrix = null;
  let dirty = true;
  let rootDirty = true;
  let invMeshDirty = true;
  let initialized = false;
  let lastUpdatedJointCount = 0;

  // Bind-pose world matrices and automatic inverse bind matrices.
  for (let k = 0; k < jointCount; k++) {
    const i = order[k];
    mat4.compose(localPos, localRot, localScale, localMatrices, i * 3, i * 4, i * 3, i * 16);
    if (parents[i] >= 0) mat4.multiply(worldMatrices, localMatrices, worldMatrices, parents[i] * 16, i * 16, i * 16);
    else world[i].set(local[i]);
  }
  for (let i = 0; i < jointCount; i++) {
    const ibm = joints[i].inverseBindMatrix ?? skin?.inverseBindMatrices?.subarray(i * 16, i * 16 + 16);
    if (ibm) inverseBind[i].set(toMatrix(ibm, `createSkeleton: inverse bind matrix of joint "${names[i]}"`));
    else mat4.invert(world[i], inverseBind[i]);
  }

  const importedParents = joints.map((j, i) =>
    (parents[i] < 0 ? toMatrix(j.parentWorldMatrix, `createSkeleton: parentWorldMatrix of joint "${names[i]}"`) : null));

  function syncDualQuats() {
    if (!dualQuatPalette) {
      dualQuatPalette = new Float32Array(jointCount * 8);
      prevDualQuatPalette = new Float32Array(jointCount * 8);
    }
    for (let i = 0; i < jointCount; i++) {
      mat4ToDualQuat(jointMatrices, dualQuatPalette, i * 16, i * 8);
      mat4ToDualQuat(prevJointMatrices, prevDualQuatPalette, i * 16, i * 8);
    }
    return dualQuatPalette;
  }

  function ensureDualQuats() {
    if (!dualQuatPalette || skinningMode !== 'dqs') return syncDualQuats();
    return dualQuatPalette;
  }

  function setSkinningMode(mode) {
    skinningMode = checkSkinningMode(mode, 'setSkinningMode');
    if (skinningMode === 'dqs') syncDualQuats();
  }

  function setRootMatrix(m) {
    rootMatrix = toMatrix(m, 'setRootMatrix');
    rootDirty = true;
    dirty = true;
  }

  function setInvMeshMatrix(m) {
    invMeshMatrix = toMatrix(m, 'setInvMeshMatrix');
    invMeshDirty = true;
    dirty = true;
  }

  function resolveJoint(idxOrName) {
    if (typeof idxOrName === 'string') return nameToIndex.get(idxOrName) ?? -1;
    return Number.isInteger(idxOrName) && idxOrName >= 0 && idxOrName < jointCount ? idxOrName : -1;
  }

  function resolveNodeIndex(nodeIdx) {
    return nodeIndexToJoint.get(nodeIdx) ?? -1;
  }

  function markJointDirty(idxOrName = null) {
    if (idxOrName === null || idxOrName === undefined) {
      localDirty.fill(1);
    } else {
      const i = resolveJoint(idxOrName);
      if (i < 0) return;
      localDirty[i] = 1;
    }
    dirty = true;
  }

  function setJointPose(idxOrName, pose) {
    const i = resolveJoint(idxOrName);
    if (i < 0) throw new Error(`setJointPose: the skeleton has no joint ${JSON.stringify(idxOrName)}.${typeof idxOrName === 'string' ? didYouMean(idxOrName, names) : ''}`);
    checkPlace(pose, `setJointPose: the pose of "${names[i]}"`);
    if (pose.pos) pos[i].set(pose.pos);
    if (pose.rot) writeRotInput(pose.rot, localRot, i * 4);
    if (pose.scale) scale[i].set(pose.scale);
    localDirty[i] = 1;
    dirty = true;
  }

  function resetToBindPose() {
    localPos.set(bindPos);
    localRot.set(bindRot);
    localScale.set(bindScale);
    localDirty.fill(1);
    dirty = true;
  }

  function capturePrevJointMatrices() {
    prevJointMatrices.set(jointMatrices);
    if (prevDualQuatPalette && dualQuatPalette) prevDualQuatPalette.set(dualQuatPalette);
  }

  // Passing rootMatrix/invMeshMatrix stores them, so later mixer.update() calls keep them.
  function update(newRootMatrix = undefined, newInvMeshMatrix = undefined, updateOpts = null) {
    if (newRootMatrix !== undefined) setRootMatrix(newRootMatrix);
    if (newInvMeshMatrix !== undefined) setInvMeshMatrix(newInvMeshMatrix);
    if (initialized && !updateOpts?.preservePrev) capturePrevJointMatrices();

    if (!updateOpts?.trustDirty) {
      for (let i = 0; i < jointCount; i++) {
        if (localDirty[i]) continue;
        const p3 = i * 3, r4 = i * 4;
        if (
          localPos[p3] !== cachedPos[p3] || localPos[p3 + 1] !== cachedPos[p3 + 1] || localPos[p3 + 2] !== cachedPos[p3 + 2]
          || localRot[r4] !== cachedRot[r4] || localRot[r4 + 1] !== cachedRot[r4 + 1]
          || localRot[r4 + 2] !== cachedRot[r4 + 2] || localRot[r4 + 3] !== cachedRot[r4 + 3]
          || localScale[p3] !== cachedScale[p3] || localScale[p3 + 1] !== cachedScale[p3 + 1] || localScale[p3 + 2] !== cachedScale[p3 + 2]
        ) {
          localDirty[i] = 1;
        }
      }
    }

    let updated = 0;
    for (let k = 0; k < jointCount; k++) {
      const i = order[k];
      const p = parents[i];
      const lDirty = localDirty[i];
      const pDirty = p >= 0 ? worldDirty[p] : rootDirty;
      const mOff = i * 16;
      if (lDirty) {
        const p3 = i * 3, r4 = i * 4;
        cachedPos[p3] = localPos[p3]; cachedPos[p3 + 1] = localPos[p3 + 1]; cachedPos[p3 + 2] = localPos[p3 + 2];
        cachedRot[r4] = localRot[r4]; cachedRot[r4 + 1] = localRot[r4 + 1]; cachedRot[r4 + 2] = localRot[r4 + 2]; cachedRot[r4 + 3] = localRot[r4 + 3];
        cachedScale[p3] = localScale[p3]; cachedScale[p3 + 1] = localScale[p3 + 1]; cachedScale[p3 + 2] = localScale[p3 + 2];
        mat4.compose(localPos, localRot, localScale, localMatrices, p3, r4, p3, mOff);
        localDirty[i] = 0;
      }
      if (lDirty || pDirty) {
        worldDirty[i] = 1;
        if (p >= 0) {
          mat4.multiply(worldMatrices, localMatrices, worldMatrices, p * 16, mOff, mOff);
        } else {
          const above = rootMatrix ?? importedParents[i];
          if (above) mat4.multiply(above, localMatrices, worldMatrices, 0, mOff, mOff);
          else world[i].set(local[i]);
        }
      } else {
        worldDirty[i] = 0;
      }
      if (worldDirty[i] || invMeshDirty) {
        if (invMeshMatrix) {
          // Use scratch buffer to avoid mat4.multiply out === b aliasing.
          mat4.multiply(worldMatrices, inverseBindMatrices, mulScratch, mOff, mOff, 0);
          mat4.multiply(invMeshMatrix, mulScratch, jointMatrices, 0, 0, mOff);
        } else {
          mat4.multiply(worldMatrices, inverseBindMatrices, jointMatrices, mOff, mOff, mOff);
        }
        if (dualQuatPalette && skinningMode === 'dqs') mat4ToDualQuat(jointMatrices, dualQuatPalette, mOff, i * 8);
        updated++;
      }
    }

    rootDirty = false;
    invMeshDirty = false;
    dirty = false;
    lastUpdatedJointCount = updated;
    if (!initialized) {
      capturePrevJointMatrices();
      initialized = true;
    }
    return jointMatrices;
  }
  update(opts?.rootMatrix, opts?.invMeshMatrix ?? skin?.invMeshMatrix);

  function getJointWorldPosition(idxOrName, out = [0, 0, 0]) {
    const i = resolveJoint(idxOrName);
    if (i < 0) return null;
    if (dirty) update(undefined, undefined, { preservePrev: true });
    out[0] = world[i][12];
    out[1] = world[i][13];
    out[2] = world[i][14];
    return out;
  }

  function getJointWorldMatrix(idxOrName, out = new Float32Array(16)) {
    const i = resolveJoint(idxOrName);
    if (i < 0) return null;
    if (dirty) update(undefined, undefined, { preservePrev: true });
    out.set(world[i]);
    return out;
  }

  function skinVertices(mesh, outPositions = null, outNormals = null, outTangents = null) {
    if (dirty) update(undefined, undefined, { preservePrev: true });
    const dstPos = outPositions ?? new Float32Array(mesh.positions.length);
    const dstNorm = outNormals ?? (mesh.normals ? new Float32Array(mesh.normals.length) : null);
    const dstTan = outTangents ?? (mesh.tangents ? new Float32Array(mesh.tangents.length) : null);
    const skinOpts = (mesh.skinOffsets || dstTan || mesh.indices) ? {
      skinOffsets: mesh.skinOffsets ?? null,
      skinJointIds: mesh.skinJointIds ?? null,
      skinJointWeights: mesh.skinJointWeights ?? null,
      tangents: mesh.tangents ?? null,
      outTangents: dstTan,
      indices: mesh.indices ?? null,
    } : null;
    if (skinningMode === 'dqs') {
      skinVerticesDualQuat(mesh.positions, mesh.normals, mesh.joints, mesh.weights, ensureDualQuats(), dstPos, dstNorm, skinOpts);
    } else {
      skinVerticesLBS(mesh.positions, mesh.normals, mesh.joints, mesh.weights, jointMatrices, dstPos, dstNorm, skinOpts);
    }
    return dstTan ? { positions: dstPos, normals: dstNorm, tangents: dstTan } : { positions: dstPos, normals: dstNorm };
  }

  const api = {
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
    prevJointMatrices,
    localDirty,
    worldDirty,
    get dualQuatPalette() { return dualQuatPalette; },
    get prevDualQuatPalette() { return prevDualQuatPalette; },
    get skinningMode() { return skinningMode; },
    get lastUpdatedJointCount() { return lastUpdatedJointCount; },
    get rootMatrix() { return rootMatrix; },
    get invMeshMatrix() { return invMeshMatrix; },
    importedParents,
    setSkinningMode,
    getDualQuatPalette: ensureDualQuats,
    getPrevJointMatrices() { return prevJointMatrices; },
    capturePrevJointMatrices,
    markJointDirty,
    setRootMatrix,
    setInvMeshMatrix,
    resolveJoint,
    resolveNodeIndex,
    setJointPose,
    resetToBindPose,
    update,
    getJointWorldPosition,
    getJointWorldMatrix,
    skinVertices,
    applyTwoBoneIK(rootJoint, midJoint, endJoint, targetPos, polePos = null) {
      return applyTwoBoneIK(api, rootJoint, midJoint, endJoint, targetPos, polePos);
    },
    applyFABRIK(jointChain, targetPos, ikOpts = null) {
      return applyFABRIK(api, jointChain, targetPos, ikOpts);
    },
  };
  return api;
}

// ============================================================================
// 2. Animation Clip (O(1) Cursor-Hinted / O(log N) Keyframe Sampling)
// ============================================================================

const TRACK_PATHS = ['translation', 'rotation', 'scale', 'weights'];
const INTERPOLATIONS = ['LINEAR', 'STEP', 'CUBICSPLINE'];

/**
 * Create an immutable animation clip with O(1) cursor-hinted (and O(log N) fallback) keyframe sampling.
 * Track times and values must be finite and times must not go backwards.
 */
export function createAnimationClip(name, tracks = []) {
  const clipName = String(name ?? 'clip');
  let duration = 0;

  const normalizedTracks = Array.from(tracks, (raw, i) => {
    const { path } = raw;
    const interpolation = String(raw.interpolation ?? 'LINEAR').toUpperCase();
    const target = raw.target ?? raw.targetNode;
    const where = `Animation clip "${clipName}" track[${i}] (${JSON.stringify(target)} ${raw.path}, ${interpolation})`;
    if (!TRACK_PATHS.includes(path)) throw new Error(`${where} has an unsupported path (expected ${TRACK_PATHS.join(', ')})`);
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
    sampleTrack(trackOrIndex, time, out = null, outOff = 0, cursor = null, cursorOff = 0) {
      const track = typeof trackOrIndex === 'number' ? normalizedTracks[trackOrIndex] : trackOrIndex;
      if (!track) throw new Error(`Animation clip "${clipName}" has no track ${trackOrIndex} (it has ${normalizedTracks.length})`);
      return sampleTrack(track, time, out, outOff, cursor, cursorOff);
    },
  };
}

// ============================================================================
// 3. Animation Mixer (Hemisphere-Aligned Nlerp, Additive, Masks, Inertialization, Root Motion)
// ============================================================================

function normalizeLoopMode(loop) {
  if (loop === undefined || loop === true || loop === 'repeat') return 'repeat';
  if (loop === false || loop === 'once') return 'once';
  if (loop === 'pingpong') return 'pingpong';
  throw new Error(`Unsupported animation loop mode: "${loop}" (expected 'repeat', 'once', 'pingpong', or boolean)`);
}

// Blends base weighted translations, rotations (hemisphere-aligned Nlerp) and scales + additive layers.
function createPoseBlender(count) {
  const posSum = new Float64Array(count * 3), posW = new Float64Array(count);
  const rotSum = new Float64Array(count * 4), rotRef = new Float64Array(count * 4), rotW = new Float64Array(count);
  const scaleSum = new Float64Array(count * 3), scaleW = new Float64Array(count);

  let hasAdditive = false;
  let addPos = null, addPosMask = null, addRot = null, addRotMask = null, addScale = null, addScaleMask = null;
  const qRefInv = new Float64Array(4), qDelta = new Float64Array(4), qScaled = new Float64Array(4), qTmp = new Float64Array(4);

  function ensureAdditive() {
    if (!addPos) {
      addPos = new Float64Array(count * 3);
      addPosMask = new Uint8Array(count);
      addRot = new Float64Array(count * 4);
      addRotMask = new Uint8Array(count);
      addScale = new Float64Array(count * 3);
      addScaleMask = new Uint8Array(count);
    }
    hasAdditive = true;
  }

  return {
    reset() {
      posSum.fill(0); posW.fill(0);
      rotSum.fill(0); rotW.fill(0);
      scaleSum.fill(0); scaleW.fill(0);
      if (hasAdditive) {
        addPos.fill(0); addPosMask.fill(0);
        addRotMask.fill(0);
        addScale.fill(0); addScaleMask.fill(0);
        hasAdditive = false;
      }
    },
    add(i, path, v, w) {
      if (path === 'translation') {
        const o = i * 3;
        posSum[o] += v[0] * w; posSum[o + 1] += v[1] * w; posSum[o + 2] += v[2] * w;
        posW[i] += w;
      } else if (path === 'scale') {
        const o = i * 3;
        scaleSum[o] += v[0] * w; scaleSum[o + 1] += v[1] * w; scaleSum[o + 2] += v[2] * w;
        scaleW[i] += w;
      } else {
        const o = i * 4;
        if (rotW[i] === 0) {
          rotRef[o] = v[0]; rotRef[o + 1] = v[1]; rotRef[o + 2] = v[2]; rotRef[o + 3] = v[3];
          rotSum[o] = v[0] * w; rotSum[o + 1] = v[1] * w; rotSum[o + 2] = v[2] * w; rotSum[o + 3] = v[3] * w;
        } else {
          const dot = rotRef[o] * v[0] + rotRef[o + 1] * v[1] + rotRef[o + 2] * v[2] + rotRef[o + 3] * v[3];
          const s = dot < 0 ? -w : w;
          rotSum[o] += v[0] * s; rotSum[o + 1] += v[1] * s; rotSum[o + 2] += v[2] * s; rotSum[o + 3] += v[3] * s;
        }
        rotW[i] += w;
      }
    },
    addAdditive(i, path, v, w, refBuf, refOff) {
      ensureAdditive();
      if (path === 'translation') {
        const o = i * 3;
        addPos[o]     += (v[0] - refBuf[refOff]) * w;
        addPos[o + 1] += (v[1] - refBuf[refOff + 1]) * w;
        addPos[o + 2] += (v[2] - refBuf[refOff + 2]) * w;
        addPosMask[i] = 1;
      } else if (path === 'scale') {
        const o = i * 3;
        const r0 = refBuf[refOff], r1 = refBuf[refOff + 1], r2 = refBuf[refOff + 2];
        addScale[o]     += ((r0 !== 0 ? v[0] / r0 : 1) - 1) * w;
        addScale[o + 1] += ((r1 !== 0 ? v[1] / r1 : 1) - 1) * w;
        addScale[o + 2] += ((r2 !== 0 ? v[2] / r2 : 1) - 1) * w;
        addScaleMask[i] = 1;
      } else {
        const o = i * 4;
        quatConjugate(refBuf, qRefInv, refOff, 0);
        quatMultiply(qRefInv, v, qDelta, 0, 0, 0);
        quatScaleAngle(qDelta, w, qScaled, 0, 0);
        if (!addRotMask[i]) {
          addRot[o] = qScaled[0]; addRot[o + 1] = qScaled[1]; addRot[o + 2] = qScaled[2]; addRot[o + 3] = qScaled[3];
          addRotMask[i] = 1;
        } else {
          quatMultiply(addRot, qScaled, qTmp, o, 0, 0);
          quatNormalize(qTmp, addRot, 0, o);
        }
      }
    },
    resolve(rest, out, dirtyFlags = null) {
      const rp = rest.pos, rr = rest.rot, rs = rest.scale;
      const op = out.pos, or = out.rot, os = out.scale;
      for (let i = 0; i < count; i++) {
        const p3 = i * 3, r4 = i * 4;
        // Translation
        let pw = posW[i], px, py, pz;
        if (pw === 0) {
          px = rp[p3]; py = rp[p3 + 1]; pz = rp[p3 + 2];
        } else {
          const sc = pw > 1 ? 1 / pw : 1, rw = pw < 1 ? 1 - pw : 0;
          px = posSum[p3] * sc + rp[p3] * rw;
          py = posSum[p3 + 1] * sc + rp[p3 + 1] * rw;
          pz = posSum[p3 + 2] * sc + rp[p3 + 2] * rw;
        }
        if (hasAdditive && addPosMask[i]) {
          px += addPos[p3]; py += addPos[p3 + 1]; pz += addPos[p3 + 2];
        }

        // Scale
        let sw = scaleW[i], sx, sy, sz;
        if (sw === 0) {
          sx = rs[p3]; sy = rs[p3 + 1]; sz = rs[p3 + 2];
        } else {
          const sc = sw > 1 ? 1 / sw : 1, rw = sw < 1 ? 1 - sw : 0;
          sx = scaleSum[p3] * sc + rs[p3] * rw;
          sy = scaleSum[p3 + 1] * sc + rs[p3 + 1] * rw;
          sz = scaleSum[p3 + 2] * sc + rs[p3 + 2] * rw;
        }
        if (hasAdditive && addScaleMask[i]) {
          sx *= 1 + addScale[p3]; sy *= 1 + addScale[p3 + 1]; sz *= 1 + addScale[p3 + 2];
        }

        // Rotation (order-independent hemisphere-aligned Nlerp)
        const rw = rotW[i];
        let qx, qy, qz, qw;
        if (rw === 0) {
          qx = rr[r4]; qy = rr[r4 + 1]; qz = rr[r4 + 2]; qw = rr[r4 + 3];
        } else {
          const len = Math.hypot(rotSum[r4], rotSum[r4 + 1], rotSum[r4 + 2], rotSum[r4 + 3]);
          if (len > 1e-12) {
            const inv = 1 / len;
            qx = rotSum[r4] * inv; qy = rotSum[r4 + 1] * inv; qz = rotSum[r4 + 2] * inv; qw = rotSum[r4 + 3] * inv;
          } else {
            qx = rr[r4]; qy = rr[r4 + 1]; qz = rr[r4 + 2]; qw = rr[r4 + 3];
          }
          if (rw < 1) {
            const restW = 1 - rw;
            const dotR = qx * rr[r4] + qy * rr[r4 + 1] + qz * rr[r4 + 2] + qw * rr[r4 + 3];
            const s = dotR < 0 ? -restW : restW;
            qx = qx * rw + rr[r4] * s;
            qy = qy * rw + rr[r4 + 1] * s;
            qz = qz * rw + rr[r4 + 2] * s;
            qw = qw * rw + rr[r4 + 3] * s;
            const l2 = Math.hypot(qx, qy, qz, qw);
            if (l2 > 1e-12) { const inv2 = 1 / l2; qx *= inv2; qy *= inv2; qz *= inv2; qw *= inv2; }
            else { qx = rr[r4]; qy = rr[r4 + 1]; qz = rr[r4 + 2]; qw = rr[r4 + 3]; }
          }
          // Canonicalize sign to rest hemisphere when unambiguous so permutation outputs match component-wise.
          const canonDot = qx * rr[r4] + qy * rr[r4 + 1] + qz * rr[r4 + 2] + qw * rr[r4 + 3];
          if (canonDot < -1e-6) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
        }
        if (hasAdditive && addRotMask[i]) {
          qTmp[0] = qx; qTmp[1] = qy; qTmp[2] = qz; qTmp[3] = qw;
          quatMultiply(qTmp, addRot, qDelta, 0, r4, 0);
          quatNormalize(qDelta, qDelta, 0, 0);
          qx = qDelta[0]; qy = qDelta[1]; qz = qDelta[2]; qw = qDelta[3];
        }

        if (dirtyFlags) {
          if (
            op[p3] !== px || op[p3 + 1] !== py || op[p3 + 2] !== pz
            || or[r4] !== qx || or[r4 + 1] !== qy || or[r4 + 2] !== qz || or[r4 + 3] !== qw
            || os[p3] !== sx || os[p3 + 1] !== sy || os[p3 + 2] !== sz
          ) {
            dirtyFlags[i] = 1;
          }
        }
        op[p3] = px; op[p3 + 1] = py; op[p3 + 2] = pz;
        or[r4] = qx; or[r4 + 1] = qy; or[r4 + 2] = qz; or[r4 + 3] = qw;
        os[p3] = sx; os[p3 + 1] = sy; os[p3 + 2] = sz;
      }
    },
  };
}

// Per-rig inertialization state (Bollo 2016/2018 C2 quintic + Holden critically-damped spring).
function createInertializer(count) {
  const prevPos = new Float64Array(count * 3);
  const prevRot = new Float64Array(count * 4);
  const prevScale = new Float64Array(count * 3);
  const velPos = new Float64Array(count * 3);
  const velRot = new Float64Array(count * 3);
  const velScale = new Float64Array(count * 3);
  let hasPrev = false;

  // Snapshot & offset buffers allocated lazily on first transition.
  let snapPos = null, snapRot = null, snapScale = null;
  let snapVelPos = null, snapVelRot = null, snapVelScale = null;
  let offPos = null, offRot = null, offScale = null;
  let offVelPos = null, offVelRot = null, offVelScale = null;

  const qInv = new Float64Array(4), qDiff = new Float64Array(4), qOff = new Float64Array(4), qOut = new Float64Array(4);
  const vRot = new Float64Array(3);

  let pending = false;
  let active = false;
  let elapsed = 0;
  let duration = 0;
  let mode = 'quintic';
  let halflife = 0.0625;

  function ensureBuffers() {
    if (snapPos) return;
    snapPos = new Float64Array(count * 3);
    snapRot = new Float64Array(count * 4);
    snapScale = new Float64Array(count * 3);
    snapVelPos = new Float64Array(count * 3);
    snapVelRot = new Float64Array(count * 3);
    snapVelScale = new Float64Array(count * 3);
    offPos = new Float64Array(count * 3);
    offRot = new Float64Array(count * 3);
    offScale = new Float64Array(count * 3);
    offVelPos = new Float64Array(count * 3);
    offVelRot = new Float64Array(count * 3);
    offVelScale = new Float64Array(count * 3);
  }

  return {
    get active() { return active || pending; },
    trigger(currentPose, dur, opts = null) {
      if (dur <= 0) { pending = false; active = false; return; }
      ensureBuffers();
      if (hasPrev) {
        snapPos.set(prevPos); snapRot.set(prevRot); snapScale.set(prevScale);
        snapVelPos.set(velPos); snapVelRot.set(velRot); snapVelScale.set(velScale);
      } else {
        snapPos.set(currentPose.pos); snapRot.set(currentPose.rot); snapScale.set(currentPose.scale);
        snapVelPos.fill(0); snapVelRot.fill(0); snapVelScale.fill(0);
      }
      duration = dur;
      mode = checkInertialMode(opts?.inertialMode, 'transitionTo');
      halflife = opts?.halflife !== undefined ? Math.max(1e-4, finite(opts.halflife, 'halflife')) : Math.max(1e-4, dur * 0.25);
      pending = true;
      active = false;
      elapsed = 0;
    },
    cancel() { pending = false; active = false; },
    apply(pose, stepDt, dirtyFlags = null) {
      const pp = pose.pos, pr = pose.rot, ps = pose.scale;
      if (pending) {
        for (let i = 0; i < count; i++) {
          const p3 = i * 3, r4 = i * 4;
          for (let k = 0; k < 3; k++) {
            const dx = snapPos[p3 + k] - pp[p3 + k];
            const ds = snapScale[p3 + k] - ps[p3 + k];
            offPos[p3 + k] = dx;
            offScale[p3 + k] = ds;
            offVelPos[p3 + k] = mode === 'quintic' ? clampQuinticVelocity(dx, snapVelPos[p3 + k], duration) : snapVelPos[p3 + k];
            offVelScale[p3 + k] = mode === 'quintic' ? clampQuinticVelocity(ds, snapVelScale[p3 + k], duration) : snapVelScale[p3 + k];
          }
          quatConjugate(pr, qInv, r4, 0);
          quatMultiply(snapRot, qInv, qDiff, r4, 0, 0);
          quatLog(qDiff, vRot, 0, 0);
          for (let k = 0; k < 3; k++) {
            offRot[p3 + k] = vRot[k];
            offVelRot[p3 + k] = mode === 'quintic' ? clampQuinticVelocity(vRot[k], snapVelRot[p3 + k], duration) : snapVelRot[p3 + k];
          }
        }
        pending = false;
        active = true;
        elapsed = 0;
      }

      if (active) {
        if (mode === 'quintic') {
          elapsed += stepDt;
          const u = duration > 0 ? Math.min(1, elapsed / duration) : 1;
          if (u >= 1) {
            active = false;
          } else {
            for (let i = 0; i < count; i++) {
              const p3 = i * 3, r4 = i * 4;
              for (let k = 0; k < 3; k++) {
                pp[p3 + k] += quinticInertialValue(offPos[p3 + k], offVelPos[p3 + k], u, duration);
                ps[p3 + k] += quinticInertialValue(offScale[p3 + k], offVelScale[p3 + k], u, duration);
                vRot[k] = quinticInertialValue(offRot[p3 + k], offVelRot[p3 + k], u, duration);
              }
              quatExp(vRot, qOff, 0, 0);
              quatMultiply(qOff, pr, qOut, 0, r4, 0);
              quatNormalize(qOut, pr, 0, r4);
              if (dirtyFlags) dirtyFlags[i] = 1;
            }
          }
        } else {
          const maxP = stepSpringDamper(offPos, offVelPos, count * 3, stepDt, halflife);
          const maxR = stepSpringDamper(offRot, offVelRot, count * 3, stepDt, halflife);
          const maxS = stepSpringDamper(offScale, offVelScale, count * 3, stepDt, halflife);
          if (maxP < 1e-5 && maxR < 1e-5 && maxS < 1e-5) {
            active = false;
          } else {
            for (let i = 0; i < count; i++) {
              const p3 = i * 3, r4 = i * 4;
              pp[p3] += offPos[p3]; pp[p3 + 1] += offPos[p3 + 1]; pp[p3 + 2] += offPos[p3 + 2];
              ps[p3] += offScale[p3]; ps[p3 + 1] += offScale[p3 + 1]; ps[p3 + 2] += offScale[p3 + 2];
              quatExp(offRot, qOff, p3, 0);
              quatMultiply(qOff, pr, qOut, 0, r4, 0);
              quatNormalize(qOut, pr, 0, r4);
              if (dirtyFlags) dirtyFlags[i] = 1;
            }
          }
        }
      }

      // Record displayed pose & velocity for any subsequent transition.
      if (hasPrev && stepDt > 1e-6) {
        const invDt = 1 / stepDt;
        for (let i = 0; i < count; i++) {
          const p3 = i * 3, r4 = i * 4;
          for (let k = 0; k < 3; k++) {
            velPos[p3 + k] = (pp[p3 + k] - prevPos[p3 + k]) * invDt;
            velScale[p3 + k] = (ps[p3 + k] - prevScale[p3 + k]) * invDt;
          }
          quatConjugate(prevRot, qInv, r4, 0);
          quatMultiply(pr, qInv, qDiff, r4, 0, 0);
          quatLog(qDiff, vRot, 0, 0);
          velRot[p3] = vRot[0] * invDt; velRot[p3 + 1] = vRot[1] * invDt; velRot[p3 + 2] = vRot[2] * invDt;
        }
      } else if (!hasPrev) {
        velPos.fill(0); velRot.fill(0); velScale.fill(0);
      }
      prevPos.set(pp); prevRot.set(pr); prevScale.set(ps);
      hasPrev = true;
    },
  };
}

// Blends morph weights into `out` (base + additive) and hands them to the scene objects that share them.
function createMorphChannel(out, objects, refIds = null) {
  const rest = Float32Array.from(out);
  const sum = new Float32Array(out.length);
  const weight = new Float32Array(out.length);
  const addSum = new Float32Array(out.length);
  const shown = objects.map(() => null);
  const refs = refIds ? [...refIds] : [];
  let shownRef = null;
  let lastRefViewer = null;
  let hasAdd = false;
  return {
    out,
    rest,
    refs,
    reset() {
      sum.fill(0); weight.fill(0);
      if (hasAdd) { addSum.fill(0); hasAdd = false; }
    },
    add(v, count, w) {
      for (let m = 0; m < Math.min(count, sum.length); m++) {
        sum[m] += v[m] * w;
        weight[m] += w;
      }
    },
    addAdditive(v, count, w, ref = rest) {
      hasAdd = true;
      for (let m = 0; m < Math.min(count, addSum.length); m++) {
        addSum[m] += (v[m] - (ref[m] ?? 0)) * w;
      }
    },
    resolve(viewer) {
      for (let m = 0; m < out.length; m++) {
        const w = weight[m];
        const sc = w > 1 ? 1 / w : 1, rw = w < 1 ? 1 - w : 0;
        out[m] = sum[m] * sc + rest[m] * rw + (hasAdd ? addSum[m] : 0);
      }
      for (let i = 0; i < objects.length; i++) {
        if (shown[i]?.every((v, m) => v === out[m])) continue;
        shown[i] ??= new Float32Array(out.length);
        shown[i].set(out);
        viewer?.updateMorphWeights?.(objects[i].id, out);
        objects[i].morphWeights = shown[i]; // after the viewer, which stores its own copy
      }
      if (objects.length === 0 && refs.length > 0 && viewer?.updateMorphWeights) {
        if (viewer !== lastRefViewer || !shownRef || !shownRef.every((v, m) => v === out[m])) {
          lastRefViewer = viewer;
          shownRef ??= new Float32Array(out.length);
          shownRef.set(out);
          for (let i = 0; i < refs.length; i++) viewer.updateMorphWeights(refs[i], out);
        }
      }
    },
  };
}

// Runtime evaluator for glTF KHR_animation_pointer tracks (materials, texture transforms, lights, node visibility).
const POINTER_TEX_SLOTS = /* @__PURE__ */ Object.freeze({
  baseColorTexture: 'baseColorTexture',
  metallicRoughnessTexture: 'metallicRoughnessTexture',
  normalTexture: 'normalTexture',
  occlusionTexture: 'occlusionTexture',
  emissiveTexture: 'emissiveTexture',
  transmissionTexture: 'transmissionTexture',
  anisotropyTexture: 'anisotropyTexture',
  thicknessTexture: 'thicknessTexture',
  clearcoatNormalTexture: 'clearcoatNormalTexture',
  sheenColorTexture: 'sheenColorTexture',
  sheenRoughnessTexture: 'sheenRoughnessTexture',
  iridescenceTexture: 'iridescenceTexture',
  iridescenceThicknessTexture: 'iridescenceThicknessTexture',
});

function parsePointerSegments(track) {
  if (Array.isArray(track.segments) && track.segments.length > 0) return track.segments;
  if (typeof track.pointer === 'string' && track.pointer.startsWith('/')) {
    return track.pointer.slice(1).split('/').map((s) => s.replace(/~1/g, '/').replace(/~0/g, '~'));
  }
  return [];
}

function readPointerRest(target, spec, stride) {
  const out = new Float32Array(stride);
  if (spec.kind === 'mat') {
    const m = target;
    if (spec.field === 'baseColorFactor') {
      const c = m.color ?? [1, 1, 1];
      out[0] = c[0] ?? 1; out[1] = c[1] ?? 1; out[2] = c[2] ?? 1;
      if (stride >= 4) out[3] = m.opacity ?? 1;
    } else if (spec.field === 'emissive' || spec.field === 'sheenColor' || spec.field === 'specularColor') {
      const fb = spec.field === 'specularColor' ? 1 : 0;
      const c = m[spec.field] ?? [fb, fb, fb];
      out[0] = c[0] ?? fb; out[1] = c[1] ?? fb; out[2] = c[2] ?? fb;
    } else if (spec.field === 'iridescenceThicknessMin') {
      out[0] = m.iridescenceThicknessRange?.[0] ?? 100;
    } else if (spec.field === 'iridescenceThicknessMax') {
      out[0] = m.iridescenceThicknessRange?.[1] ?? 400;
    } else if (spec.field === 'uvOffset' || spec.field === 'uvScale' || spec.field === 'uvRotation') {
      const tex = spec.slot ? m[spec.slot] : null;
      const xf = tex?.uvTransform;
      if (spec.field === 'uvOffset') {
        const v = tex?.uvOffset ?? xf?.offset ?? m.uvOffset ?? [0, 0];
        out[0] = v[0] ?? 0; out[1] = v[1] ?? 0;
      } else if (spec.field === 'uvScale') {
        const v = tex?.uvScale ?? xf?.scale ?? m.uvScale ?? [1, 1];
        out[0] = v[0] ?? 1; out[1] = v[1] ?? 1;
      } else {
        out[0] = tex?.uvRotation ?? xf?.rotation ?? m.uvRotation ?? 0;
      }
    } else {
      const dflt = spec.field === 'ior' ? 1.5 : spec.field === 'iridescenceIor' ? 1.3 : spec.field === 'specularFactor' || spec.field === 'emissiveIntensity' ? 1 : 0;
      out[0] = m[spec.field] ?? dflt;
    }
  } else if (spec.kind === 'light') {
    if (spec.field === 'color') {
      const c = target.color ?? [1, 1, 1];
      out[0] = c[0] ?? 1; out[1] = c[1] ?? 1; out[2] = c[2] ?? 1;
    } else {
      out[0] = target[spec.field] ?? (spec.field === 'intensity' ? 1 : 0);
    }
  } else if (spec.kind === 'nodeVisible') {
    out[0] = target.visible === false ? 0 : 1;
  }
  return out;
}

function createPointerSystem(model) {
  const byKey = new Map();
  const channels = [];
  const matHasBaseUvTrack = new Set();

  function resolvePointerSpec(track) {
    const segs = parsePointerSegments(track);
    if (segs.length < 3) return null;

    // /materials/<idx>/...
    if (segs[0] === 'materials' && Array.isArray(model?.materials)) {
      const matIdx = Number(segs[1]);
      if (!Number.isInteger(matIdx) || matIdx < 0 || matIdx >= model.materials.length) return null;
      const mat = model.materials[matIdx];
      const ref = mat?.id ?? matIdx;
      const rest = segs.slice(2);
      const joined = rest.join('/');

      // Texture transform: .../<slot>/extensions/KHR_texture_transform/(offset|scale|rotation)
      const xfIdx = rest.indexOf('KHR_texture_transform');
      if (xfIdx >= 2 && rest[xfIdx - 1] === 'extensions' && xfIdx + 1 < rest.length) {
        const slotName = POINTER_TEX_SLOTS[rest[xfIdx - 2]] ?? null;
        const prop = rest[xfIdx + 1];
        const field = prop === 'offset' ? 'uvOffset' : prop === 'scale' ? 'uvScale' : prop === 'rotation' ? 'uvRotation' : null;
        if (slotName && field) {
          if (slotName === 'baseColorTexture') matHasBaseUvTrack.add(matIdx);
          return { key: `m:${matIdx}:${slotName}:${field}`, kind: 'mat', matIdx, mat, ref, slot: slotName, field };
        }
      }

      const FIELD_MAP = {
        'pbrMetallicRoughness/baseColorFactor': 'baseColorFactor',
        'pbrMetallicRoughness/metallicFactor': 'metallic',
        'pbrMetallicRoughness/roughnessFactor': 'roughness',
        'emissiveFactor': 'emissive',
        'extensions/KHR_materials_emissive_strength/emissiveStrength': 'emissiveIntensity',
        'extensions/KHR_materials_transmission/transmissionFactor': 'transmission',
        'extensions/KHR_materials_ior/ior': 'ior',
        'extensions/KHR_materials_clearcoat/clearcoatFactor': 'clearcoat',
        'extensions/KHR_materials_clearcoat/clearcoatRoughnessFactor': 'clearcoatRoughness',
        'extensions/KHR_materials_sheen/sheenColorFactor': 'sheenColor',
        'extensions/KHR_materials_sheen/sheenRoughnessFactor': 'sheenRoughness',
        'extensions/KHR_materials_iridescence/iridescenceFactor': 'iridescence',
        'extensions/KHR_materials_iridescence/iridescenceIor': 'iridescenceIor',
        'extensions/KHR_materials_iridescence/iridescenceThicknessMinimum': 'iridescenceThicknessMin',
        'extensions/KHR_materials_iridescence/iridescenceThicknessMaximum': 'iridescenceThicknessMax',
        'extensions/KHR_materials_anisotropy/anisotropyStrength': 'anisotropy',
        'extensions/KHR_materials_anisotropy/anisotropyRotation': 'anisoAngle',
        'extensions/KHR_materials_dispersion/dispersion': 'dispersion',
        'extensions/KHR_materials_specular/specularFactor': 'specularFactor',
        'extensions/KHR_materials_specular/specularColorFactor': 'specularColor',
      };
      const field = FIELD_MAP[joined];
      if (field) return { key: `m:${matIdx}:${field}`, kind: 'mat', matIdx, mat, ref, slot: null, field };
      return null;
    }

    // /lights/<idx>/<prop> or /extensions/KHR_lights_punctual/lights/<idx>/<prop>
    let lightIdx = -1, lightProp = null;
    if (segs[0] === 'lights' && segs.length === 3) {
      lightIdx = Number(segs[1]); lightProp = segs[2];
    } else if (segs[0] === 'extensions' && segs[1] === 'KHR_lights_punctual' && segs[2] === 'lights' && segs.length === 5) {
      lightIdx = Number(segs[3]); lightProp = segs[4];
    }
    if (lightIdx >= 0 && Array.isArray(model?.lights) && lightIdx < model.lights.length) {
      if (lightProp === 'color' || lightProp === 'intensity' || lightProp === 'range') {
        return { key: `l:${lightIdx}:${lightProp}`, kind: 'light', lightIdx, light: model.lights[lightIdx], field: lightProp };
      }
    }

    // /nodes/<idx>/extensions/KHR_node_visibility/visible
    if (segs[0] === 'nodes' && segs[2] === 'extensions' && segs[3] === 'KHR_node_visibility' && segs[4] === 'visible' && Array.isArray(model?.nodes)) {
      const nodeIdx = Number(segs[1]);
      if (Number.isInteger(nodeIdx) && nodeIdx >= 0 && nodeIdx < model.nodes.length) {
        const objs = (model.objects ?? []).filter((o) => o.nodeIndex === nodeIdx);
        return { key: `nv:${nodeIdx}`, kind: 'nodeVisible', node: model.nodes[nodeIdx], objects: objs, field: 'visible' };
      }
    }
    return null;
  }

  function bindTrack(track) {
    const spec = resolvePointerSpec(track);
    if (!spec) return null;
    let ch = byKey.get(spec.key);
    if (!ch) {
      const target = spec.kind === 'mat' ? spec.mat : spec.kind === 'light' ? spec.light : spec.node;
      const stride = Math.max(1, track.stride || 1);
      const rest = readPointerRest(target, spec, stride);
      ch = {
        spec,
        stride,
        rest,
        sum: new Float32Array(stride),
        out: Float32Array.from(rest),
        shown: null,
        weight: 0,
      };
      byKey.set(spec.key, ch);
      channels.push(ch);
    }
    return { track, channel: ch };
  }

  const matPatches = new Map();
  let lastViewer = null;

  return {
    get count() { return channels.length; },
    bindTrack,
    reset() {
      for (let i = 0; i < channels.length; i++) {
        channels[i].sum.fill(0);
        channels[i].weight = 0;
      }
    },
    add(channel, values, w) {
      const n = Math.min(channel.stride, values.length);
      for (let k = 0; k < n; k++) channel.sum[k] += values[k] * w;
      channel.weight += w;
    },
    resolve(viewer) {
      if (channels.length === 0) return;
      const viewerChanged = viewer && viewer !== lastViewer;
      if (viewer) lastViewer = viewer;
      matPatches.clear();

      for (let i = 0; i < channels.length; i++) {
        const ch = channels[i];
        if (ch.weight === 0 && !ch.shown) continue;
        const w = ch.weight;
        const sc = w > 1 ? 1 / w : 1, rw = w < 1 ? 1 - w : 0;
        let dirty = viewerChanged || !ch.shown;
        for (let k = 0; k < ch.stride; k++) {
          const v = ch.sum[k] * sc + ch.rest[k] * rw;
          ch.out[k] = v;
          if (!dirty && Math.abs(v - ch.shown[k]) > 1e-6) dirty = true;
        }
        if (!dirty) continue;
        ch.shown ??= new Float32Array(ch.stride);
        ch.shown.set(ch.out);

        const s = ch.spec;
        if (s.kind === 'mat') {
          let entry = matPatches.get(s.matIdx);
          if (!entry) { entry = { ref: s.ref, mat: s.mat, patch: {} }; matPatches.set(s.matIdx, entry); }
          const m = s.mat, p = entry.patch, v = ch.out;
          if (s.field === 'baseColorFactor') {
            const rgb = [v[0], v[1], v[2]];
            m.color = rgb; p.color = rgb;
            if (ch.stride >= 4 && m.alphaMode !== 'OPAQUE') { m.opacity = v[3]; p.opacity = v[3]; }
          } else if (s.field === 'emissive' || s.field === 'sheenColor' || s.field === 'specularColor') {
            const rgb = [v[0], v[1], v[2]];
            m[s.field] = rgb; p[s.field] = rgb;
          } else if (s.field === 'iridescenceThicknessMin' || s.field === 'iridescenceThicknessMax') {
            const cur = m.iridescenceThicknessRange ? [m.iridescenceThicknessRange[0], m.iridescenceThicknessRange[1]] : [100, 400];
            if (s.field === 'iridescenceThicknessMin') cur[0] = Math.max(0, v[0]);
            else cur[1] = Math.max(0, v[0]);
            m.iridescenceThicknessRange = cur; p.iridescenceThicknessRange = cur;
          } else if (s.field === 'uvOffset' || s.field === 'uvScale' || s.field === 'uvRotation') {
            const val = s.field === 'uvRotation' ? v[0] : [v[0], v[1]];
            if (s.slot && m[s.slot] && typeof m[s.slot] === 'object') {
              m[s.slot][s.field] = val;
              if (m[s.slot].uvTransform) {
                const tk = s.field === 'uvOffset' ? 'offset' : s.field === 'uvScale' ? 'scale' : 'rotation';
                m[s.slot].uvTransform[tk] = val;
              }
            }
            // Drive material-level UV transform directly for baseColorTexture or when no baseColorTexture pointer owns it.
            if (s.slot === 'baseColorTexture' || !matHasBaseUvTrack.has(s.matIdx)) {
              m[s.field] = val;
              p[s.field] = val;
            } else if (!('uvRotation' in p) && !('uvOffset' in p) && !('uvScale' in p)) {
              // Trigger a lightweight material uniform repack without reloading GPU textures.
              p.uvRotation = m.uvRotation ?? 0;
            }
          } else {
            m[s.field] = v[0]; p[s.field] = v[0];
          }
        } else if (s.kind === 'light') {
          const val = s.field === 'color' ? [ch.out[0], ch.out[1], ch.out[2]] : ch.out[0];
          s.light[s.field] = val;
          viewer?.updateLights?.(s.lightIdx, { [s.field]: val });
        } else if (s.kind === 'nodeVisible') {
          const vis = ch.out[0] > 0.5;
          s.node.visible = vis;
          for (let oi = 0; oi < s.objects.length; oi++) {
            s.objects[oi].visible = vis;
            viewer?.setVisible?.(s.objects[oi].id, vis);
          }
        }
      }

      if (viewer?.updateMaterial) {
        for (const { ref, patch } of matPatches.values()) {
          viewer.updateMaterial(ref, patch);
        }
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

// Flush a batched list of transform updates to the viewer (uses `updateTransforms` when available).
function flushTransformBatch(batch, viewer) {
  if (!viewer || batch.length === 0) { batch.length = 0; return; }
  if (typeof viewer.updateTransforms === 'function') {
    viewer.updateTransforms(batch);
  } else {
    for (let i = 0; i < batch.length; i++) {
      const item = batch[i];
      viewer.updateTransform(item.id, item.matrix ?? item);
    }
  }
  batch.length = 0;
}

// A rig is something a clip can move. `find` turns a track into an index into `rest` and `pose`
// (-1 when the track is not for this rig); `apply` shows the blended pose.

function createSkeletonRig(skeleton) {
  let lastViewer = null;
  return {
    names: skeleton.names,
    count: skeleton.jointCount,
    rest: { pos: skeleton.bindPos, rot: skeleton.bindRot, scale: skeleton.bindScale },
    pose: { pos: skeleton.localPos, rot: skeleton.localRot, scale: skeleton.localScale },
    dirtyFlags: skeleton.localDirty,
    find(track) {
      const i = skeleton.resolveNodeIndex(track.targetNode);
      // Node numbers belong to the file the clip came from, so the name has to agree.
      return i >= 0 && skeleton.names[i] === track.target ? i : skeleton.resolveJoint(track.target);
    },
    setRootMatrix: skeleton.setRootMatrix,
    capturePrev() { skeleton.capturePrevJointMatrices(); },
    setSkinningMode(mode) { skeleton.setSkinningMode(mode); },
    getPrevJointMatrices() { return skeleton.prevJointMatrices; },
    getDualQuatPalette() { return skeleton.getDualQuatPalette(); },
    apply(viewer) {
      skeleton.update(undefined, undefined, { preservePrev: true, trustDirty: true });
      if (viewer && (viewer !== lastViewer || skeleton.lastUpdatedJointCount > 0)) {
        lastViewer = viewer;
        viewer.updateSkinMatrices(skeleton.skinIndex, skeleton.jointMatrices);
      }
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
  const dirtyFlags = new Uint8Array(count).fill(1);
  const matrix = new Float32Array(16);
  const names = entries.map(([name]) => name);
  const objects = entries.map(([, obj]) => obj);
  const batchEntries = objects.map((obj, i) => ({ id: obj.id, pos: view.pos[i], quat: view.rot[i], scale: view.scale[i] }));
  const batch = [];

  objects.forEach((obj, i) => {
    const t = obj.transform ? entryTransform(obj) : obj;
    const s = t.scale ?? 1;
    checkPlace(t, `createAnimationMixer: target "${names[i]}"`);
    rest.pos.set(t.pos ?? ZERO3, i * 3);
    writeRotInput(t.quat ?? t.rot, rest.rot, i * 4);
    rest.scale.set(typeof s === 'number' ? [s, s, s] : s, i * 3);
  });
  pose.pos.set(rest.pos); pose.rot.set(rest.rot); pose.scale.set(rest.scale);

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
    dirtyFlags,
    find(track) {
      const i = typeof track.target === 'number' ? track.target : names.indexOf(track.target);
      const obj = objects[i];
      // Imported objects are placed in the world; an imported clip moves nodes relative to their parents.
      if (!obj || (track.targetNode !== undefined && obj.nodeIndex !== undefined)) return -1;
      return i;
    },
    morphObjects(i) {
      const obj = objects[i];
      return obj.morphWeights || obj.mesh?.morphTargets ? { objects: [obj], rest: obj.morphWeights ?? [] } : null;
    },
    apply(viewer) {
      batch.length = 0;
      for (let i = 0; i < count; i++) {
        if (!bound[i] || !dirtyFlags[i]) continue;
        dirtyFlags[i] = 0;
        const obj = objects[i];
        const pos = view.pos[i], rot = view.rot[i], scale = view.scale[i];
        if (obj.transform) {
          moveEntry(obj, { pos, quat: rot, scale });
          if (viewer) batch.push(batchEntries[i]);
          continue;
        }
        write(obj, 'pos', pos);
        write(obj, 'scale', scale);
        if (obj.rot?.length === 4 && !obj.quat) write(obj, 'rot', rot);
        else {
          write(obj, 'quat', rot);
          if (obj.rot) write(obj, 'rot', quatToEuler(rot));
        }
        if (obj.matrix) write(obj, 'matrix', mat4.compose(pos, rot, scale, matrix));
      }
      flushTransformBatch(batch, viewer);
    },
  };
}

// An imported model: clips move its nodes, and the nodes place its objects and skins.
function createModelRig(model, initialSkinningMode = 'lbs') {
  const { nodes, skins } = model;
  const count = nodes.length;
  const parents = Int32Array.from(nodes, (n) => n.parent);
  const order = parentFirstOrder(parents);
  const rest = createPose(count);
  const pose = createPose(count);
  const bound = new Uint8Array(count);
  const localDirty = new Uint8Array(count).fill(1);
  const worldDirty = new Uint8Array(count).fill(1);
  const moved = new Uint8Array(count);
  // Node local & model-space matrices (SoA flat buffers), before `root` places the whole model in the world.
  const localMatrices = new Float32Array(count * 16);
  const modelMatricesBuf = new Float32Array(count * 16);
  const modelMatrices = sliceViews(modelMatricesBuf, 16);
  const scratchA = new Float32Array(16);
  const scratchB = new Float32Array(16);
  let root = null;
  let rootChanged = false;
  let skinningMode = initialSkinningMode;

  const nameToIndex = new Map();
  for (let i = 0; i < count; i++) {
    if (!nameToIndex.has(nodes[i].name)) nameToIndex.set(nodes[i].name, i);
  }

  const rigid = nodes.map(() => []);
  const skinned = [];
  const instanceOut = new Map();
  for (const obj of model.objects) {
    if (skins[obj.skinIndex]) skinned.push(obj);
    else if (nodes[obj.nodeIndex]) {
      rigid[obj.nodeIndex].push(obj);
      if (obj.instanceMatrix) instanceOut.set(obj, new Float32Array(16));
    }
  }
  const skinnedOut = new Map();
  for (const obj of skinned) skinnedOut.set(obj, new Float32Array(16));

  const skinData = skins.map((skin) => {
    const prev = Float32Array.from(skin.jointMatrices);
    skin.prevJointMatrices = prev;
    let dq = null, prevDq = null;
    if (skinningMode === 'dqs') {
      dq = new Float32Array(skin.jointCount * 8);
      prevDq = new Float32Array(skin.jointCount * 8);
      for (let j = 0; j < skin.jointCount; j++) mat4ToDualQuat(skin.jointMatrices, dq, j * 16, j * 8);
      prevDq.set(dq);
      skin.dualQuatPalette = dq;
      skin.prevDualQuatPalette = prevDq;
    }
    return {
      skin,
      inverseBind: skin.inverseBindMatrices,
      out: skin.jointMatrices,
      prev,
      dq,
      prevDq,
    };
  });

  const batch = [];

  function syncSkinDQ(entry) {
    if (!entry.dq) {
      entry.dq = new Float32Array(entry.skin.jointCount * 8);
      entry.prevDq = new Float32Array(entry.skin.jointCount * 8);
      entry.skin.dualQuatPalette = entry.dq;
      entry.skin.prevDualQuatPalette = entry.prevDq;
    }
    for (let j = 0; j < entry.skin.jointCount; j++) {
      mat4ToDualQuat(entry.out, entry.dq, j * 16, j * 8);
      mat4ToDualQuat(entry.prev, entry.prevDq, j * 16, j * 8);
    }
    return entry.dq;
  }

  function ensureSkinDQ(entry) {
    if (!entry.dq || skinningMode !== 'dqs') return syncSkinDQ(entry);
    return entry.dq;
  }

  // Copies `matrix` into `dst` and says whether that changed anything.
  function store(matrix, dst, mOff = 0) {
    let changed = false;
    for (let k = 0; k < 16; k++) {
      if (dst[k] !== matrix[mOff + k]) { dst[k] = matrix[mOff + k]; changed = true; }
    }
    return changed;
  }

  function readRest() {
    for (let i = 0; i < count; i++) {
      const n = nodes[i], p3 = i * 3, r4 = i * 4;
      const t = n.translation, r = n.rotation, s = n.scale;
      rest.pos[p3] = t[0]; rest.pos[p3 + 1] = t[1]; rest.pos[p3 + 2] = t[2];
      rest.rot[r4] = r[0]; rest.rot[r4 + 1] = r[1]; rest.rot[r4 + 2] = r[2]; rest.rot[r4 + 3] = r[3];
      rest.scale[p3] = s[0]; rest.scale[p3 + 1] = s[1]; rest.scale[p3 + 2] = s[2];
    }
  }
  readRest();
  pose.pos.set(rest.pos); pose.rot.set(rest.rot); pose.scale.set(rest.scale);

  return {
    names: nodes.map((n) => n.name),
    count,
    rest,
    pose,
    bound,
    dirtyFlags: localDirty,
    find(track) {
      // Node numbers belong to the file the clip came from, so the name has to agree.
      if (nodes[track.targetNode]?.name === track.target) return track.targetNode;
      if (typeof track.target === 'number') return nodes[track.target] ? track.target : -1;
      return nameToIndex.get(track.target) ?? -1;
    },
    morphObjects(i) {
      const objects = model.objects.filter((o) => o.nodeIndex === i && o.mesh.morphTargets);
      return objects.length > 0 ? { objects, rest: nodes[i].weights ?? objects[0].mesh.morphWeights ?? [] } : null;
    },
    setRootMatrix(m) {
      root = toMatrix(m, 'setRootMatrix');
      rootChanged = true;
    },
    capturePrev() {
      for (let s = 0; s < skinData.length; s++) {
        const entry = skinData[s];
        entry.prev.set(entry.out);
        if (entry.prevDq && entry.dq) entry.prevDq.set(entry.dq);
      }
    },
    setSkinningMode(mode) {
      skinningMode = checkSkinningMode(mode, 'setSkinningMode');
      if (skinningMode === 'dqs') {
        for (let s = 0; s < skinData.length; s++) syncSkinDQ(skinData[s]);
      }
    },
    getPrevJointMatrices(skinIndex = 0) { return skinData[skinIndex]?.prev ?? null; },
    getDualQuatPalette(skinIndex = 0) {
      const entry = skinData[skinIndex];
      return entry ? ensureSkinDQ(entry) : null;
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
    readRest,
    apply(viewer) {
      batch.length = 0;
      for (let k = 0; k < count; k++) {
        const i = order[k], node = nodes[i], parent = parents[i];
        const lDirty = localDirty[i];
        const pDirty = parent >= 0 ? worldDirty[parent] : false;
        const mOff = i * 16;

        if (!lDirty && !pDirty && !rootChanged) {
          worldDirty[i] = 0;
          moved[i] = 0;
          continue;
        }
        if (lDirty) {
          if (node.hasMatrix && !bound[i]) {
            localMatrices.set(node.localMatrix, mOff);
          } else {
            mat4.compose(pose.pos, pose.rot, pose.scale, localMatrices, i * 3, i * 4, i * 3, mOff);
          }
          localDirty[i] = 0;
        }

        if (lDirty || pDirty) {
          if (parent >= 0) {
            mat4.multiply(modelMatricesBuf, localMatrices, scratchA, parent * 16, mOff, 0);
            moved[i] = store(scratchA, modelMatrices[i]) ? 1 : 0;
          } else {
            moved[i] = store(localMatrices, modelMatrices[i], mOff) ? 1 : 0;
          }
          worldDirty[i] = moved[i] || rootChanged ? 1 : 0;
        } else {
          moved[i] = 0;
          worldDirty[i] = rootChanged ? 1 : 0;
        }

        let worldSrc = modelMatrices[i];
        if (root) {
          mat4.multiply(root, modelMatrices[i], scratchB);
          worldSrc = scratchB;
        }
        if (!store(worldSrc, node.worldMatrix)) continue;
        for (let r = 0; r < rigid[i].length; r++) {
          const obj = rigid[i][r];
          let place = node.worldMatrix;
          if (obj.instanceMatrix) {
            place = instanceOut.get(obj);
            mat4.multiply(node.worldMatrix, obj.instanceMatrix, place);
          }
          moveEntry(obj, place);
          if (viewer) batch.push({ id: obj.id, matrix: place });
        }
      }

      for (let s = 0; s < skinData.length; s++) {
        const entry = skinData[s];
        const { skin, inverseBind, out } = entry;
        let changed = false;
        const jni = skin.jointNodeIndices;
        for (let j = 0; j < jni.length; j++) {
          const n = jni[j];
          if (!moved[n]) continue;
          const jOff = j * 16;
          if (skin.invMeshMatrix) {
            mat4.multiply(modelMatricesBuf, inverseBind, scratchA, n * 16, jOff, 0);
            mat4.multiply(skin.invMeshMatrix, scratchA, out, 0, 0, jOff);
          } else {
            mat4.multiply(modelMatricesBuf, inverseBind, out, n * 16, jOff, jOff);
          }
          if (entry.dq && skinningMode === 'dqs') mat4ToDualQuat(out, entry.dq, jOff, j * 8);
          changed = true;
        }
        if (changed) viewer?.updateSkinMatrices(s, out);
      }

      if (rootChanged) {
        rootChanged = false;
        for (let i = 0; i < skinned.length; i++) {
          const obj = skinned[i];
          const inv = skins[obj.skinIndex].invMeshMatrix;
          const restMat = inv ? mat4.invert(inv, scratchA) : mat4.identity(scratchA);
          const place = skinnedOut.get(obj);
          if (root) mat4.multiply(root, restMat, place);
          else place.set(restMat);
          moveEntry(obj, place);
          if (viewer) batch.push({ id: obj.id, matrix: place });
        }
      }
      flushTransformBatch(batch, viewer);
    },
  };
}

// The names and objects in a list, Map or { name: object } of mixer targets.
function listTargets(targets) {
  if (Array.isArray(targets)) return targets.map((obj, i) => [obj?.id ?? obj?.name ?? `target_${i}`, obj]);
  if (targets && typeof targets === 'object') {
    if (Array.isArray(targets.objects)) return listTargets(targets.objects);
    if ('id' in targets && ('mesh' in targets || 'transform' in targets || 'morphWeights' in targets)) {
      return [[String(targets.id), targets]];
    }
  }
  return targets instanceof Map ? [...targets].map(([k, v]) => [String(k), v]) : Object.entries(targets);
}

// Resolve a bone/node mask (null, Set, Array, Map, plain Record<name, weight>, or TypedArray) into per-binding weights.
function buildBindingMaskWeights(bindings, mask) {
  if (mask == null) return null;
  const out = new Float32Array(bindings.length);
  const isSet = mask instanceof Set;
  const isArr = Array.isArray(mask);
  const isMap = mask instanceof Map;
  const isView = ArrayBuffer.isView(mask);
  const setLookup = isArr ? new Set(mask) : null;

  for (let b = 0; b < bindings.length; b++) {
    const { track, rig, index } = bindings[b];
    const name = rig ? rig.names[index] : track.target;
    let w = 0;
    if (isView) {
      w = rig && index >= 0 && index < mask.length ? mask[index] : 0;
    } else if (isSet) {
      w = (mask.has(name) || (rig && mask.has(index)) || mask.has(track.target)) ? 1 : 0;
    } else if (setLookup) {
      w = (setLookup.has(name) || (rig && setLookup.has(index)) || setLookup.has(track.target)) ? 1 : 0;
    } else if (isMap) {
      if (mask.has(name)) w = mask.get(name);
      else if (rig && mask.has(index)) w = mask.get(index);
      else if (mask.has(track.target)) w = mask.get(track.target);
    } else if (typeof mask === 'object') {
      if (name !== undefined && Object.hasOwn(mask, name)) w = mask[name];
      else if (rig && Object.hasOwn(mask, index)) w = mask[index];
      else if (Object.hasOwn(mask, track.target)) w = mask[track.target];
    } else {
      throw new TypeError('Animation mask must be null, a Set, Array, Map, TypedArray, or { jointName: weight } object');
    }
    finite(w, `mask weight for "${name}"`);
    out[b] = w < 0 ? 0 : w > 1 ? 1 : w;
  }
  return out;
}

/**
 * Create a mixer that plays, blends, inertializes, masks, and extracts root motion from clips.
 *
 * For an imported model pass the loaded asset. Its clips are added, and every update moves all of
 * its parts (rigid, skinned and morphed) in the scene and in the viewer:
 *
 *   const asset = await loadGLB('robot.glb');
 *   const mixer = createAnimationMixer(asset);
 *   mixer.play('Walk');
 *   await mountViewer('#stage', asset.scene, { onTick: (dt, time, viewer) => mixer.update(dt, viewer) });
 *
 * Also accepts a skeleton, a scene or a list of its objects to move by id, or { skeleton, targets, morphWeights }.
 */
const DEFAULT_ANIM_LOD_DISTANCES = /* @__PURE__ */ Object.freeze([20, 50, 100]);
const DEFAULT_ANIM_LOD_INTERVALS = /* @__PURE__ */ Object.freeze([0, 1 / 30, 1 / 15, 1 / 5]);

function extractAnimFrustumPlanes(vp, out, reversedZ = false) {
  const wp = (i, a, b, c, d) => {
    const iv = 1 / (Math.hypot(a, b, c) || 1), o = i * 4;
    out[o] = a * iv; out[o + 1] = b * iv; out[o + 2] = c * iv; out[o + 3] = d * iv;
  };
  wp(0, vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8], vp[15] + vp[12]);
  wp(1, vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8], vp[15] - vp[12]);
  wp(2, vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9], vp[15] + vp[13]);
  wp(3, vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9], vp[15] - vp[13]);
  if (reversedZ) wp(4, vp[2], vp[6], vp[10], vp[14]);
  else wp(4, vp[3] + vp[2], vp[7] + vp[6], vp[11] + vp[10], vp[15] + vp[14]);
  wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
  return out;
}

function sphereInsidePlanes(planes, cx, cy, cz, r) {
  for (let i = 0; i < 24; i += 4) {
    if (planes[i] * cx + planes[i + 1] * cy + planes[i + 2] * cz + planes[i + 3] < -r) return false;
  }
  return true;
}

function testAnimFrustumVisible(frustum, cx, cy, cz, r, scratch) {
  if (frustum == null) return true;
  if (typeof frustum === 'boolean') return frustum;
  if (typeof frustum === 'function') return Boolean(frustum([cx, cy, cz], r));
  if (frustum.planes != null) return testAnimFrustumVisible(frustum.planes, cx, cy, cz, r, scratch);
  if (frustum.viewProjReversedZ?.length === 16) return sphereInsidePlanes(extractAnimFrustumPlanes(frustum.viewProjReversedZ, scratch, true), cx, cy, cz, r);
  if (frustum.viewProjGL?.length === 16) return sphereInsidePlanes(extractAnimFrustumPlanes(frustum.viewProjGL, scratch, false), cx, cy, cz, r);
  if (frustum.length === 24) return sphereInsidePlanes(frustum, cx, cy, cz, r);
  if (frustum.length === 16) return sphereInsidePlanes(extractAnimFrustumPlanes(frustum, scratch, false), cx, cy, cz, r);
  if (Array.isArray(frustum) && frustum.length === 6 && frustum[0]?.length >= 4) {
    for (let i = 0; i < 6; i++) {
      const p = frustum[i];
      if (p[0] * cx + p[1] * cy + p[2] * cz + p[3] < -r) return false;
    }
    return true;
  }
  return true;
}

function isAnimLodOptions(v) {
  return Boolean(v && typeof v === 'object' && (
    'cameraPos' in v || 'frustum' in v || 'frustumPlanes' in v || 'lodDistances' in v || 'lodIntervals' in v
    || 'bounds' in v || 'position' in v || 'radius' in v || 'sleep' in v || 'visible' in v || 'camera' in v
    || 'viewer' in v || 'forceEvaluate' in v
  ));
}

export function createAnimationMixer(target = null, opts = null) {
  const model = target?.scene ?? target;
  const isModel = [model?.nodes, model?.objects, model?.skins].every(Array.isArray) && model.nodes.length > 0;
  const isSkeleton = (x) => typeof x?.update === 'function' && x.jointMatrices instanceof Float32Array;

  let skinningMode = checkSkinningMode(opts?.skinningMode, 'createAnimationMixer');
  let defaultFadeMode = checkFadeMode(opts?.fadeMode, 'createAnimationMixer');
  let initialRootMotion = opts?.rootMotion ?? null;

  const rigs = [];
  let skeleton = null;
  let ownMorphWeights = null;
  let ownMorphRefs = [];
  let ownMorphObjs = [];
  if (isModel) {
    rigs.push(createModelRig(model, skinningMode));
  } else if (isSkeleton(target)) {
    skeleton = target;
    if (opts?.skinningMode !== undefined) skeleton.setSkinningMode(skinningMode);
    else skinningMode = skeleton.skinningMode ?? 'lbs';
  } else if (target) {
    const CONFIG_KEYS = ['skeleton', 'morphWeights', 'morphTarget', 'targets', 'rootMotion', 'skinningMode', 'fadeMode', 'lodDistances', 'lodIntervals', 'bounds', 'radius'];
    const isConfig = CONFIG_KEYS.some((k) => k in target);
    const isOne = ['pos', 'rot', 'quat', 'transform', ...Object.keys(OTHER_NAMES)].some((k) => k in target);
    if (isConfig) {
      warnUnknownKeys(target, CONFIG_KEYS, 'createAnimationMixer options');
      if (target.skeleton && !isSkeleton(target.skeleton)) {
        throw new TypeError('createAnimationMixer: `skeleton` must come from createSkeleton()');
      }
      skeleton = target.skeleton ?? null;
      ownMorphWeights = target.morphWeights ?? null;
      if (target.morphTarget != null) {
        const mtList = Array.isArray(target.morphTarget) ? target.morphTarget : [target.morphTarget];
        for (const mt of mtList) {
          if (typeof mt === 'string' || typeof mt === 'number') ownMorphRefs.push(mt);
          else if (mt && typeof mt === 'object' && mt.id != null) ownMorphObjs.push(mt);
        }
      }
      if (target.skinningMode !== undefined) {
        skinningMode = checkSkinningMode(target.skinningMode, 'createAnimationMixer');
        skeleton?.setSkinningMode(skinningMode);
      } else if (skeleton) {
        skinningMode = skeleton.skinningMode ?? 'lbs';
      }
      if (target.fadeMode !== undefined) defaultFadeMode = checkFadeMode(target.fadeMode, 'createAnimationMixer');
      if (target.rootMotion !== undefined) initialRootMotion = target.rootMotion;
    }
    const list = isConfig ? target.targets : Array.isArray(model.objects) ? model.objects : isOne ? [target] : target;
    const entries = list ? listTargets(list) : [];
    for (const [name, obj] of entries) {
      if (!obj || typeof obj !== 'object') throw new TypeError(`createAnimationMixer: target "${name}" is not an object to move`);
    }
    if (entries.length > 0) {
      rigs.push(createTargetsRig(entries));
      if (ownMorphWeights && ownMorphObjs.length === 0 && ownMorphRefs.length === 0) {
        for (const [, obj] of entries) {
          if (obj.id != null && (obj.morphWeights || obj.mesh?.morphTargets)) ownMorphObjs.push(obj);
        }
      }
    }
  }
  if (skeleton) rigs.unshift(createSkeletonRig(skeleton));
  for (const rig of rigs) {
    rig.blender = createPoseBlender(rig.count);
    rig.inertial = createInertializer(rig.count);
  }

  const channels = [];
  const channelByObject = new Map();
  let sharedChannel = null;
  let sharedTarget;
  if (ownMorphWeights) channels.push(sharedChannel = createMorphChannel(ownMorphWeights, ownMorphObjs, ownMorphRefs));
  else if (ownMorphObjs.length > 0 || ownMorphRefs.length > 0) {
    const restLen = ownMorphObjs[0]?.morphWeights?.length ?? ownMorphObjs[0]?.mesh?.morphTargets?.length ?? 0;
    if (restLen > 0) {
      const buf = new Float32Array(restLen);
      if (ownMorphObjs[0]?.morphWeights) buf.set(ownMorphObjs[0].morphWeights);
      channels.push(sharedChannel = createMorphChannel(buf, ownMorphObjs, ownMorphRefs));
    }
  }
  if (sharedChannel) {
    for (const o of ownMorphObjs) channelByObject.set(o, sharedChannel);
  }
  const pointerSystem = (isModel || Array.isArray(model?.materials) || Array.isArray(model?.lights)) ? createPointerSystem(model) : null;

  let sample = new Float32Array(16);
  const actionsByName = new Map();
  const actionList = [];
  let timeScale = 1;

  // Root motion extraction state (zero-GC per step).
  let rootMotionCfg = null;
  const rmDeltaPos = new Float32Array(3);
  const rmDeltaQuat = new Float32Array([0, 0, 0, 1]);
  const rootMotionOut = { deltaPos: rmDeltaPos, deltaQuat: rmDeltaQuat };
  const rmPosSum = new Float64Array(3);
  const rmRotSum = new Float64Array(4);
  const rmRotRef = new Float64Array(4);
  const rmS0 = new Float32Array(4), rmS1 = new Float32Array(4), rmS2 = new Float32Array(4), rmS3 = new Float32Array(4);
  const rmQ0 = new Float64Array(4), rmQ1 = new Float64Array(4), rmQ2 = new Float64Array(4), rmQ3 = new Float64Array(4);

  function setRootMotion(cfg) {
    if (!cfg || cfg === false || cfg.enabled === false) {
      rootMotionCfg = null;
      rmDeltaPos.fill(0);
      rmDeltaQuat[0] = 0; rmDeltaQuat[1] = 0; rmDeltaQuat[2] = 0; rmDeltaQuat[3] = 1;
      return;
    }
    const raw = typeof cfg === 'object' ? cfg : { root: cfg };
    const mode = raw.mode ?? 'horizontal';
    if (mode !== 'horizontal' && mode !== 'full') {
      throw new RangeError(`setRootMotion: mode must be "horizontal" or "full", got ${JSON.stringify(mode)}`);
    }
    const targetRef = raw.root ?? 0;
    let foundRig = null, foundIdx = -1;
    for (const rig of rigs) {
      if (typeof targetRef === 'number') {
        if (Number.isInteger(targetRef) && targetRef >= 0 && targetRef < rig.count) {
          foundRig = rig; foundIdx = targetRef; break;
        }
      } else {
        const idx = rig.names.indexOf(targetRef);
        if (idx >= 0) { foundRig = rig; foundIdx = idx; break; }
      }
    }
    if (!foundRig) {
      const allNames = rigs.flatMap((r) => r.names);
      throw new Error(`setRootMotion: unknown root joint/node ${JSON.stringify(targetRef)}.${typeof targetRef === 'string' ? didYouMean(targetRef, allNames) : ''}`);
    }
    rootMotionCfg = {
      rig: foundRig,
      index: foundIdx,
      mode,
      extractTranslation: raw.extractTranslation !== false,
      extractRotation: raw.extractRotation !== false,
      zeroPose: raw.zeroPose !== false,
    };
  }
  if (initialRootMotion) setRootMotion(initialRootMotion);

  function getPrevJointMatrices(skinIndex = 0) {
    for (const rig of rigs) {
      if (rig.getPrevJointMatrices) return rig.getPrevJointMatrices(skinIndex);
    }
    return null;
  }

  function getDualQuatPalette(skinIndex = 0) {
    for (const rig of rigs) {
      if (rig.getDualQuatPalette) return rig.getDualQuatPalette(skinIndex);
    }
    return null;
  }

  function setSkinningMode(mode) {
    skinningMode = checkSkinningMode(mode, 'setSkinningMode');
    for (const rig of rigs) rig.setSkinningMode?.(skinningMode);
  }

  const activeClips = [];
  // Frustum/distance update-rate LOD & sleeping skip state (35.02, 35.05).
  let lodDistances = Array.isArray(opts?.lodDistances ?? target?.lodDistances) ? [...(opts?.lodDistances ?? target?.lodDistances)] : DEFAULT_ANIM_LOD_DISTANCES;
  let lodIntervals = Array.isArray(opts?.lodIntervals ?? target?.lodIntervals) ? [...(opts?.lodIntervals ?? target?.lodIntervals)] : DEFAULT_ANIM_LOD_INTERVALS;
  const rootOrigin = new Float64Array(3);
  let boundsCenter = null;
  let boundsRadius = Number.isFinite(opts?.radius ?? target?.radius) ? Math.max(0, Number(opts?.radius ?? target?.radius)) : 1.5;
  const initBounds = opts?.bounds ?? target?.bounds;
  if (initBounds) {
    if (initBounds.center) boundsCenter = new Float64Array([initBounds.center[0] || 0, initBounds.center[1] || 0, initBounds.center[2] || 0]);
    else if (initBounds.min && initBounds.max) {
      boundsCenter = new Float64Array([(initBounds.min[0] + initBounds.max[0]) * 0.5, (initBounds.min[1] + initBounds.max[1]) * 0.5, (initBounds.min[2] + initBounds.max[2]) * 0.5]);
      boundsRadius = Math.hypot(initBounds.max[0] - initBounds.min[0], initBounds.max[1] - initBounds.min[1], initBounds.max[2] - initBounds.min[2]) * 0.5;
    }
    if (Number.isFinite(initBounds.radius)) boundsRadius = Math.max(0, Number(initBounds.radius));
  }
  const frustumScratch = new Float32Array(24);
  let lodAccumDt = 0;
  let lodLevel = 0;
  let lodEvaluated = false;
  let lodCulled = false;
  let lodThrottled = false;
  let lodSleeping = false;
  let hasEvaluatedOnce = false;
  let poseDirty = true;
  let manualSleep = false;
  let evalCount = 0;
  let skippedCount = 0;
  let prevSynced = true;
  const wakePose = () => { poseDirty = true; manualSleep = false; prevSynced = false; };

  function setBounds(center, radius = boundsRadius) {
    if (center == null) {
      boundsCenter = null;
    } else if (center.center || (center.min && center.max)) {
      const c = center.center ?? [(center.min[0] + center.max[0]) * 0.5, (center.min[1] + center.max[1]) * 0.5, (center.min[2] + center.max[2]) * 0.5];
      boundsCenter = new Float64Array([Number(c[0]) || 0, Number(c[1]) || 0, Number(c[2]) || 0]);
      if (Number.isFinite(center.radius)) boundsRadius = Math.max(0, Number(center.radius));
      else if (center.min && center.max) boundsRadius = Math.hypot(center.max[0] - center.min[0], center.max[1] - center.min[1], center.max[2] - center.min[2]) * 0.5;
    } else {
      boundsCenter = new Float64Array([Number(center[0]) || 0, Number(center[1]) || 0, Number(center[2]) || 0]);
      if (Number.isFinite(radius)) boundsRadius = Math.max(0, Number(radius));
    }
  }

  function setLodConfig(cfg = {}) {
    if (Array.isArray(cfg?.distances)) lodDistances = [...cfg.distances];
    if (Array.isArray(cfg?.intervals)) lodIntervals = [...cfg.intervals];
    poseDirty = true;
  }

  function setSleeping(flag) {
    manualSleep = Boolean(flag);
    if (!manualSleep) poseDirty = true;
  }

  function getLodState() {
    return {
      lodLevel,
      evaluated: lodEvaluated,
      culled: lodCulled,
      throttled: lodThrottled,
      sleeping: lodSleeping,
      evalCount,
      skippedCount,
      accumDt: lodAccumDt,
    };
  }

  const updateResult = {
    jointMatrices: skeleton?.jointMatrices ?? (isModel ? model.skins[0]?.jointMatrices : null) ?? null,
    get prevJointMatrices() { return getPrevJointMatrices(0); },
    get dualQuatPalette() { return skinningMode === 'dqs' ? getDualQuatPalette(0) : null; },
    get morphWeights() { return sharedChannel?.out ?? null; },
    activeClips,
    rootMotion: rootMotionOut,
    get evaluated() { return lodEvaluated; },
    get culled() { return lodCulled; },
    get throttled() { return lodThrottled; },
    get sleeping() { return lodSleeping; },
    get lodLevel() { return lodLevel; },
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
    if (!ownMorphWeights && ownMorphObjs.length === 0 && ownMorphRefs.length === 0 && rigs.some((rig) => rig.morphObjects)) return null;
    if (sharedTarget !== undefined && sharedTarget !== track.target) return null;
    sharedTarget = track.target;
    if (!sharedChannel) channels.push(sharedChannel = createMorphChannel(new Float32Array(track.stride), ownMorphObjs, ownMorphRefs));
    return sharedChannel;
  }

  function bindTrack(track) {
    if (track.path === 'weights') {
      const channel = findMorphChannel(track);
      return channel && { track, channel, firstFrame: null };
    }
    for (const rig of rigs) {
      const index = rig.find(track);
      if (index < 0) continue;
      if (rig.bound) rig.bound[index] = 1;
      return { track, rig, index, firstFrame: null };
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
        `[Gelatin/anim] Clip "${name}" bound ${bindings.length}/${clip.tracks.length} tracks: nothing to move for target ${JSON.stringify(unmatched.target)} (${unmatched.path}).${hint}`,
      );
    }
    const still = isModel ? rigs[0].unmovable() : [];
    if (still.length > 0) {
      console.warn(`[Gelatin/anim] Clip "${name}" moves nodes that carry ${still.join(', ')}, which stay where they are: the mixer moves mesh objects only.`);
    }
    return bindings;
  }

  function addClip(clip, alias = null) {
    if (!Array.isArray(clip?.tracks)) {
      throw new TypeError('addClip expects a clip with a `tracks` array, as made by createAnimationClip() or loadGLB()');
    }
    const ready = clip.tracks.every((t) =>
      t.stride !== undefined && t.times instanceof Float32Array && t.values instanceof Float32Array
      && TRACK_PATHS.includes(t.path) && INTERPOLATIONS.includes(t.interpolation));
    const normClip = ready ? clip : Object.assign(createAnimationClip(clip.name, clip.tracks), clip.pointerTracks ? { pointerTracks: clip.pointerTracks } : null);
    const name = alias || normClip.name;
    if (!name) throw new Error('addClip requires a clip with a name or an explicit alias');

    const bindings = bindClip(normClip, name);
    const pointerBindings = [];
    if (pointerSystem && Array.isArray(normClip.pointerTracks)) {
      for (const pt of normClip.pointerTracks) {
        if ((pt.stride || 1) > sample.length) sample = new Float32Array(pt.stride);
        const pb = pointerSystem.bindTrack(pt);
        if (pb) pointerBindings.push(pb);
      }
    }
    const existing = actionsByName.get(name);
    if (existing) {
      console.warn(
        `[Gelatin/anim] Animation clip "${name}" already exists on this mixer and is being overwritten. Pass a unique alias to addClip(clip, alias) to keep both.`,
      );
      for (const action of [existing, ...existing._copies]) {
        action.clip = normClip;
        action.bindings = bindings;
        action.pointerBindings = pointerBindings;
        action._cursors = createTrackCursor(bindings.length);
        action._pointerCursors = createTrackCursor(pointerBindings.length);
        action._maskWeights = action.mask ? buildBindingMaskWeights(bindings, action.mask) : null;
      }
      return existing;
    }
    const action = {
      name,
      clip: normClip,
      bindings,
      pointerBindings,
      _cursors: createTrackCursor(bindings.length),
      _pointerCursors: createTrackCursor(pointerBindings.length),
      _copies: [], // the same clip in later layers of a state machine; stop(name) and addClip(clip, name) reach them too
      active: false,
      paused: false,
      time: 0,
      _phase: 0,
      _lastFoldedTime: 0,
      weight: 0,
      speed: 1,
      loop: 'repeat',
      direction: 1,
      blendMode: 'override',
      additiveRef: 'rest',
      mask: null,
      _maskWeights: null,
      fading: false,
      fadeStartWeight: 0,
      fadeTargetWeight: 0,
      fadeElapsed: 0,
      fadeDuration: 0,
      stopOnFadeEnd: false,
      _prevTime: 0,
      _wraps: 0,
      _lastEvalTime: NaN,
      _lastEvalWeight: NaN,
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

  const PLAY_KEYS = ['loop', 'weight', 'speed', 'time', 'blendMode', 'additiveRef', 'mask', 'fadeMode', 'inertialMode', 'halflife'];
  function readPlayOptions(opts, where) {
    warnUnknownKeys(opts, PLAY_KEYS, `${where} options`);
    for (const key of ['weight', 'speed', 'time', 'halflife']) if (opts[key] !== undefined) finite(opts[key], `${where}: ${key}`);
    if (opts.loop !== undefined) normalizeLoopMode(opts.loop);
    if (opts.blendMode !== undefined) checkBlendMode(opts.blendMode, where);
    if (opts.additiveRef !== undefined && opts.additiveRef !== 'rest' && opts.additiveRef !== 'firstFrame') {
      throw new RangeError(`${where}: additiveRef must be "rest" or "firstFrame", got ${JSON.stringify(opts.additiveRef)}`);
    }
    if (opts.fadeMode !== undefined) checkFadeMode(opts.fadeMode, where);
    if (opts.inertialMode !== undefined) checkInertialMode(opts.inertialMode, where);
  }

  function applyMaskToAction(action, mask) {
    action.mask = mask ?? null;
    action._maskWeights = buildBindingMaskWeights(action.bindings, action.mask);
  }

  function play(name, opts = {}) {
    const action = getAction(name);
    readPlayOptions(opts, 'play');
    action.active = true;
    action.paused = false;
    action.loop = normalizeLoopMode(opts.loop);
    action.weight = Math.max(0, opts.weight ?? 1);
    action.speed = opts.speed ?? 1;
    if (opts.blendMode !== undefined) action.blendMode = checkBlendMode(opts.blendMode, 'play');
    if (opts.additiveRef !== undefined) action.additiveRef = opts.additiveRef;
    if ('mask' in opts) applyMaskToAction(action, opts.mask);
    setActionTime(action, opts.time ?? 0);
    action._cursors.fill(0);
    action._pointerCursors.fill(0);
    action.direction = 1;
    action.fading = false;
    action.stopOnFadeEnd = false;
    wakePose();
    return action;
  }

  function stopAction(action) {
    action.active = false;
    action.weight = 0;
    setActionTime(action, 0);
    action._cursors.fill(0);
    action._pointerCursors.fill(0);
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

  function inertialize(duration = 0.25, opts = {}) {
    finite(duration, 'inertialize(duration): duration');
    if (opts?.inertialMode !== undefined) checkInertialMode(opts.inertialMode, 'inertialize');
    if (opts?.halflife !== undefined) finite(opts.halflife, 'inertialize: halflife');
    for (const rig of rigs) rig.inertial.trigger(rig.pose, duration, opts);
    wakePose();
  }

  function transitionTo(name, duration = 0.25, opts = {}) {
    const target = getAction(name);
    finite(duration, 'transitionTo(name, seconds, options): seconds');
    readPlayOptions(opts, 'transitionTo');
    if (opts.fadeMode === 'crossfade') return crossFadeTo(name, duration, opts);

    if (duration > 0) {
      for (const rig of rigs) rig.inertial.trigger(rig.pose, duration, opts);
    } else {
      for (const rig of rigs) rig.inertial.cancel();
    }

    const weight = Math.max(0, opts.weight ?? 1);
    const targetMode = opts.blendMode !== undefined ? checkBlendMode(opts.blendMode, 'transitionTo') : target.blendMode;
    for (const a of actionList) {
      if (a === target || !a.active) continue;
      if (targetMode === 'override' && a.blendMode === 'override') stopAction(a);
    }

    if (!target.active) {
      setActionTime(target, 0);
      target._cursors.fill(0);
      target._pointerCursors.fill(0);
      target.direction = 1;
    }
    if (opts.time !== undefined) setActionTime(target, opts.time);
    if (opts.loop !== undefined) target.loop = normalizeLoopMode(opts.loop);
    if (opts.speed !== undefined) target.speed = opts.speed;
    target.blendMode = targetMode;
    if (opts.additiveRef !== undefined) target.additiveRef = opts.additiveRef;
    if ('mask' in opts) applyMaskToAction(target, opts.mask);
    target.active = true;
    target.paused = false;
    target.weight = weight;
    target.fading = false;
    target.stopOnFadeEnd = false;
    wakePose();
    return target;
  }

  function crossFadeTo(name, fadeDuration = 0.25, opts = {}) {
    const target = getAction(name);
    finite(fadeDuration, 'crossFadeTo(name, seconds, options): seconds');
    readPlayOptions(opts, 'crossFadeTo');
    const mode = opts.fadeMode ?? defaultFadeMode;
    if (mode === 'inertial') return transitionTo(name, fadeDuration, { ...opts, fadeMode: 'inertial' });

    const weight = Math.max(0, opts.weight ?? 1);
    const targetMode = opts.blendMode !== undefined ? checkBlendMode(opts.blendMode, 'crossFadeTo') : target.blendMode;
    for (const a of actionList) {
      if (a === target || !a.active) continue;
      if (a.blendMode !== targetMode) continue;
      if (fadeDuration > 0) startFade(a, 0, fadeDuration, true);
      else stopAction(a);
    }

    if (!target.active) {
      setActionTime(target, 0);
      target._cursors.fill(0);
      target._pointerCursors.fill(0);
      target.direction = 1;
      target.weight = 0;
    }
    if (opts.time !== undefined) setActionTime(target, opts.time);
    if (opts.loop !== undefined) target.loop = normalizeLoopMode(opts.loop);
    if (opts.speed !== undefined) target.speed = opts.speed;
    target.blendMode = targetMode;
    if (opts.additiveRef !== undefined) target.additiveRef = opts.additiveRef;
    if ('mask' in opts) applyMaskToAction(target, opts.mask);
    target.active = true;
    target.paused = false;
    if (fadeDuration > 0) {
      startFade(target, weight, fadeDuration, false);
    } else {
      target.weight = weight;
      target.fading = false;
      target.stopOnFadeEnd = false;
    }
    wakePose();
    return target;
  }

  function stop(name = null) {
    if (name === null) {
      actionList.forEach(stopAction);
      for (const rig of rigs) rig.inertial.cancel();
    } else {
      const action = getAction(name);
      stopAction(action);
      action._copies.forEach(stopAction);
    }
    wakePose();
  }

  function setWeight(name, w) {
    const action = getAction(name);
    action.weight = Math.max(0, finite(w, 'setWeight: weight'));
    action.fading = false;
    action.stopOnFadeEnd = false;
    wakePose();
  }

  function setMask(name, mask) {
    applyMaskToAction(getAction(name), mask);
    wakePose();
  }

  function setBlendMode(name, mode, additiveRef = undefined) {
    const action = getAction(name);
    action.blendMode = checkBlendMode(mode, 'setBlendMode');
    if (additiveRef !== undefined) {
      if (additiveRef !== 'rest' && additiveRef !== 'firstFrame') {
        throw new RangeError(`setBlendMode: additiveRef must be "rest" or "firstFrame", got ${JSON.stringify(additiveRef)}`);
      }
      action.additiveRef = additiveRef;
    }
    wakePose();
  }

  function setTimeScale(s) {
    timeScale = finite(s, 'setTimeScale: scale');
  }

  // Places the whole model or skeleton in the world; null puts it back where the file has it.
  function setRootMatrix(m) {
    const movable = rigs.filter((rig) => rig.setRootMatrix);
    if (movable.length === 0) {
      throw new Error('setRootMatrix needs a mixer made from an imported asset or a skeleton; move plain targets directly');
    }
    for (const rig of movable) rig.setRootMatrix(m);
    rootOrigin[0] = m ? (m[12] || 0) : 0;
    rootOrigin[1] = m ? (m[13] || 0) : 0;
    rootOrigin[2] = m ? (m[14] || 0) : 0;
    wakePose();
  }

  function advanceActionTime(action, scaledDt) {
    const dur = action.clip.duration;
    if (dur <= 0) {
      action.time = 0;
      action._phase = 0;
      action._lastFoldedTime = 0;
      return 0;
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
      return 0;
    }

    const rawT = action.time + scaledDt * action.speed;
    let wraps = 0;
    if (mode === 'repeat') {
      wraps = Math.floor(rawT / dur);
      action.time = ((rawT % dur) + dur) % dur;
    } else {
      // 'once' — clamp cleanly at ends
      action.time = rawT < 0 ? 0 : rawT > dur ? dur : rawT;
    }
    action._phase = action.time;
    action._lastFoldedTime = action.time;
    return wraps;
  }

  // Accumulate loop-aware root motion delta for one root-bound track over prevTime -> currTime.
  function accumulateRootTrackDelta(track, prevTime, currTime, dur, wraps, w, posAccum, rotAccum) {
    const forward = wraps > 0, extra = Math.abs(wraps) - 1;
    if (track.path === 'translation' && rootMotionCfg.extractTranslation) {
      sampleTrack(track, prevTime, rmS0, 0);
      sampleTrack(track, currTime, rmS1, 0);
      if (wraps === 0) {
        for (let k = 0; k < 3; k++) rmPosSum[k] += (rmS1[k] - rmS0[k]) * w;
      } else {
        sampleTrack(track, forward ? 0 : dur, rmS2, 0);
        sampleTrack(track, forward ? dur : 0, rmS3, 0);
        for (let k = 0; k < 3; k++) {
          rmPosSum[k] += ((rmS3[k] - rmS0[k]) + extra * (rmS3[k] - rmS2[k]) + (rmS1[k] - rmS2[k])) * w;
        }
      }
      return posAccum + w;
    }
    if (track.path === 'rotation' && rootMotionCfg.extractRotation) {
      sampleTrack(track, prevTime, rmS0, 0);
      sampleTrack(track, currTime, rmS1, 0);
      if (wraps === 0) {
        quatConjugate(rmS0, rmQ0, 0, 0);
        quatMultiply(rmS1, rmQ0, rmQ1, 0, 0, 0);
      } else {
        sampleTrack(track, forward ? 0 : dur, rmS2, 0);
        sampleTrack(track, forward ? dur : 0, rmS3, 0);
        quatConjugate(rmS0, rmQ0, 0, 0);
        quatMultiply(rmS3, rmQ0, rmQ2, 0, 0, 0);
        quatConjugate(rmS2, rmQ0, 0, 0);
        quatMultiply(rmS1, rmQ0, rmQ3, 0, 0, 0);
        if (extra > 0) {
          quatMultiply(rmS3, rmQ0, rmQ1, 0, 0, 0);
          quatScaleAngle(rmQ1, extra, rmQ1, 0, 0);
          quatMultiply(rmQ1, rmQ2, rmQ2, 0, 0, 0);
        }
        quatMultiply(rmQ3, rmQ2, rmQ1, 0, 0, 0);
      }
      quatNormalize(rmQ1, rmQ1, 0, 0);
      if (rmQ1[3] < 0) for (let k = 0; k < 4; k++) rmQ1[k] = -rmQ1[k];
      if (rotAccum === 0) {
        rmRotRef.set(rmQ1);
        for (let k = 0; k < 4; k++) rmRotSum[k] = rmQ1[k] * w;
      } else {
        const dot = rmRotRef[0] * rmQ1[0] + rmRotRef[1] * rmQ1[1] + rmRotRef[2] * rmQ1[2] + rmRotRef[3] * rmQ1[3];
        const s = dot < 0 ? -w : w;
        for (let k = 0; k < 4; k++) rmRotSum[k] += rmQ1[k] * s;
      }
      return rotAccum + w;
    }
    return 0;
  }

  // Advance playback and show the blended pose. Accepts `(dt, viewer, lodOpts)` or `(dt, lodOpts)`.
  function update(dt = 0, viewerOrOpts = null, maybeOpts = null) {
    const isViewer = (v) => Boolean(v && (typeof v.updateTransform === 'function' || typeof v.updateTransforms === 'function'));
    let viewer = null;
    let lodOpts = null;
    if (viewerOrOpts != null) {
      if (isViewer(viewerOrOpts)) {
        viewer = viewerOrOpts;
        lodOpts = maybeOpts && typeof maybeOpts === 'object' ? maybeOpts : null;
      } else if (isAnimLodOptions(viewerOrOpts)) {
        lodOpts = viewerOrOpts;
        viewer = lodOpts.viewer ?? null;
        if (viewer != null && !isViewer(viewer)) {
          throw new TypeError('mixer.update(dt, viewer): viewer must be the one `await mountViewer(...)` returns and `onTick` receives');
        }
      } else {
        throw new TypeError('mixer.update(dt, viewer): viewer must be the one `await mountViewer(...)` returns and `onTick` receives');
      }
    }
    const scaledDt = finite(dt, 'mixer.update(dt, viewer): dt') * timeScale;
    const stepDt = Math.abs(scaledDt);

    activeClips.length = 0;
    let poseChanged = poseDirty;
    for (let ai = 0; ai < actionList.length; ai++) {
      const action = actionList[ai];
      if (!action.active) continue;

      if (action.fading) {
        action.fadeElapsed += stepDt;
        const f = action.fadeDuration > 0 ? Math.min(1, action.fadeElapsed / action.fadeDuration) : 1;
        action.weight = action.fadeStartWeight + (action.fadeTargetWeight - action.fadeStartWeight) * f;
        poseChanged = true;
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

      action._prevTime = action.time;
      action._wraps = action.paused ? 0 : advanceActionTime(action, scaledDt);
      if (action.weight <= 0) continue;
      activeClips.push(action.name);
      if (action.time !== action._lastEvalTime || action.weight !== action._lastEvalWeight) poseChanged = true;
    }

    const hasActiveInertial = rigs.some((r) => r.inertial.active);
    const forceEval = Boolean(lodOpts?.forceEvaluate);

    // 1. Sleeping skip (35.05): skip sampling & matrix evaluation when explicitly sleeping or truly idle (no active clips).
    const wantSleep = !forceEval && (
      lodOpts?.sleep === true || manualSleep
      || (hasEvaluatedOnce && activeClips.length === 0 && !poseChanged && !hasActiveInertial && !rootMotionCfg)
    );
    if (wantSleep) {
      if (!prevSynced) {
        for (const rig of rigs) rig.capturePrev?.();
        prevSynced = true;
      }
      lodSleeping = true;
      lodCulled = false;
      lodThrottled = false;
      lodEvaluated = false;
      skippedCount++;
      if (rootMotionCfg) {
        rmDeltaPos.fill(0);
        rmDeltaQuat[0] = 0; rmDeltaQuat[1] = 0; rmDeltaQuat[2] = 0; rmDeltaQuat[3] = 1;
      }
      return updateResult;
    }

    // Resolve world-space bounding sphere for frustum culling & distance LOD (35.02).
    let cx = boundsCenter ? boundsCenter[0] : rootOrigin[0];
    let cy = boundsCenter ? boundsCenter[1] : rootOrigin[1];
    let cz = boundsCenter ? boundsCenter[2] : rootOrigin[2];
    let radius = boundsRadius;
    if (lodOpts) {
      const ob = lodOpts.bounds;
      if (ob) {
        if (ob.center) { cx = ob.center[0] || 0; cy = ob.center[1] || 0; cz = ob.center[2] || 0; }
        else if (ob.min && ob.max) {
          cx = (ob.min[0] + ob.max[0]) * 0.5; cy = (ob.min[1] + ob.max[1]) * 0.5; cz = (ob.min[2] + ob.max[2]) * 0.5;
          radius = Math.hypot(ob.max[0] - ob.min[0], ob.max[1] - ob.min[1], ob.max[2] - ob.min[2]) * 0.5;
        }
        if (Number.isFinite(ob.radius)) radius = Math.max(0, Number(ob.radius));
      } else if (lodOpts.position) {
        cx = lodOpts.position[0] || 0; cy = lodOpts.position[1] || 0; cz = lodOpts.position[2] || 0;
      }
      if (Number.isFinite(lodOpts.radius)) radius = Math.max(0, Number(lodOpts.radius));

      // 2. Frustum culling (35.02): clocks above already advanced; skip sampling & matrix eval when off-screen.
      if (!forceEval) {
        let visible = lodOpts.visible !== false;
        const fsrc = lodOpts.frustum ?? lodOpts.frustumPlanes ?? lodOpts.camera;
        if (visible && fsrc != null) visible = testAnimFrustumVisible(fsrc, cx, cy, cz, radius, frustumScratch);
        if (!visible) {
          lodCulled = true;
          lodSleeping = false;
          lodThrottled = false;
          lodEvaluated = false;
          lodAccumDt += stepDt;
          skippedCount++;
          if (rootMotionCfg) {
            rmDeltaPos.fill(0);
            rmDeltaQuat[0] = 0; rmDeltaQuat[1] = 0; rmDeltaQuat[2] = 0; rmDeltaQuat[3] = 1;
          }
          return updateResult;
        }

        // 3. Distance update-rate LOD (35.02): step clocks every frame, evaluate skin/tracks at reduced cadence.
        const camPos = lodOpts.cameraPos ?? lodOpts.camera?.eye;
        if (camPos) {
          const dist = Math.hypot(cx - (camPos[0] || 0), cy - (camPos[1] || 0), cz - (camPos[2] || 0));
          const dists = Array.isArray(lodOpts.lodDistances) ? lodOpts.lodDistances : lodDistances;
          const intervals = Array.isArray(lodOpts.lodIntervals) ? lodOpts.lodIntervals : lodIntervals;
          let level = 0;
          while (level < dists.length && dist >= dists[level]) level++;
          lodLevel = level;
          const interval = intervals[Math.min(level, intervals.length - 1)] ?? 0;
          lodAccumDt += stepDt;
          if (interval > 0 && hasEvaluatedOnce && !poseDirty && lodAccumDt + 1e-9 < interval) {
            lodThrottled = true;
            lodCulled = false;
            lodSleeping = false;
            lodEvaluated = false;
            skippedCount++;
            if (rootMotionCfg) {
              rmDeltaPos.fill(0);
              rmDeltaQuat[0] = 0; rmDeltaQuat[1] = 0; rmDeltaQuat[2] = 0; rmDeltaQuat[3] = 1;
            }
            return updateResult;
          }
        } else {
          lodLevel = 0;
        }
      }
    } else {
      lodLevel = 0;
    }

    const evalDt = lodAccumDt > 0 ? lodAccumDt : stepDt;
    lodAccumDt = 0;
    lodEvaluated = true;
    lodCulled = false;
    lodThrottled = false;
    lodSleeping = false;
    hasEvaluatedOnce = true;
    poseDirty = false;
    prevSynced = false;
    evalCount++;

    // Snapshot previous-frame joint matrices once per mixer step (before applying this frame's pose).
    for (const rig of rigs) {
      rig.capturePrev?.();
      rig.readRest?.();
      rig.blender.reset();
    }
    for (const channel of channels) channel.reset();
    pointerSystem?.reset();

    let rmPosW = 0, rmRotW = 0;
    if (rootMotionCfg) {
      rmPosSum.fill(0);
      rmRotSum.fill(0);
      rmDeltaPos.fill(0);
      rmDeltaQuat[0] = 0; rmDeltaQuat[1] = 0; rmDeltaQuat[2] = 0; rmDeltaQuat[3] = 1;
    }

    for (let ai = 0; ai < actionList.length; ai++) {
      const action = actionList[ai];
      if (!action.active || action.weight <= 0) continue;

      const prevTime = action._prevTime;
      const wraps = action._wraps;
      action._lastEvalTime = action.time;
      action._lastEvalWeight = action.weight;

      const bindings = action.bindings;
      const cursors = action._cursors;
      const maskW = action._maskWeights;
      const isAdditive = action.blendMode === 'additive';
      const useFirstFrame = isAdditive && action.additiveRef === 'firstFrame';
      const checkRM = Boolean(rootMotionCfg && !isAdditive && !action.paused && scaledDt !== 0);

      for (let b = 0; b < bindings.length; b++) {
        const bw = maskW ? maskW[b] : 1;
        const w = action.weight * bw;
        if (w <= 0) continue;
        const binding = bindings[b];
        const { track, rig, index, channel } = binding;
        sampleTrack(track, action.time, sample, 0, cursors, b);
        if (channel) {
          if (isAdditive) {
            if (useFirstFrame) {
              binding.firstFrame ??= sampleTrack(track, track.times[0] ?? 0, new Float32Array(track.stride), 0);
              channel.addAdditive(sample, track.stride, w, binding.firstFrame);
            } else {
              channel.addAdditive(sample, track.stride, w, channel.rest);
            }
          } else {
            channel.add(sample, track.stride, w);
          }
        } else {
          if (isAdditive) {
            if (useFirstFrame) {
              binding.firstFrame ??= sampleTrack(track, track.times[0] ?? 0, new Float32Array(track.stride), 0);
              rig.blender.addAdditive(index, track.path, sample, w, binding.firstFrame, 0);
            } else {
              const refBuf = track.path === 'translation' ? rig.rest.pos
                : track.path === 'scale' ? rig.rest.scale : rig.rest.rot;
              const refOff = track.path === 'rotation' ? index * 4 : index * 3;
              rig.blender.addAdditive(index, track.path, sample, w, refBuf, refOff);
            }
          } else {
            rig.blender.add(index, track.path, sample, w);
          }
          if (checkRM && rig === rootMotionCfg.rig && index === rootMotionCfg.index) {
            if (track.path === 'translation') {
              rmPosW = accumulateRootTrackDelta(track, prevTime, action.time, action.clip.duration, wraps, w, rmPosW, rmRotW);
            } else if (track.path === 'rotation') {
              rmRotW = accumulateRootTrackDelta(track, prevTime, action.time, action.clip.duration, wraps, w, rmPosW, rmRotW);
            }
          }
        }
      }
      for (let pb = 0; pb < action.pointerBindings.length; pb++) {
        const { track, channel } = action.pointerBindings[pb];
        sampleTrack(track, action.time, sample, 0, action._pointerCursors, pb);
        pointerSystem.add(channel, sample, action.weight);
      }
    }

    // Finalize root motion deltas.
    if (rootMotionCfg) {
      if (rmPosW > 0) {
        const inv = rmPosW > 1 ? 1 / rmPosW : 1;
        rmDeltaPos[0] = rmPosSum[0] * inv;
        rmDeltaPos[1] = rootMotionCfg.mode === 'full' ? rmPosSum[1] * inv : 0;
        rmDeltaPos[2] = rmPosSum[2] * inv;
      }
      if (rmRotW > 0) {
        const len = Math.hypot(rmRotSum[0], rmRotSum[1], rmRotSum[2], rmRotSum[3]);
        if (len > 1e-12) {
          const inv = 1 / len;
          rmQ0[0] = rmRotSum[0] * inv; rmQ0[1] = rmRotSum[1] * inv; rmQ0[2] = rmRotSum[2] * inv; rmQ0[3] = rmRotSum[3] * inv;
          if (rmRotW < 1) {
            const rw = 1 - rmRotW;
            const s = rmQ0[3] < 0 ? -rw : rw;
            rmQ0[0] *= rmRotW; rmQ0[1] *= rmRotW; rmQ0[2] *= rmRotW; rmQ0[3] = rmQ0[3] * rmRotW + s;
            quatNormalize(rmQ0, rmQ0, 0, 0);
          }
          if (rootMotionCfg.mode === 'horizontal') quatSwingTwist(rmQ0, UP_Y, rmQ2, rmDeltaQuat);
          else { rmDeltaQuat[0] = rmQ0[0]; rmDeltaQuat[1] = rmQ0[1]; rmDeltaQuat[2] = rmQ0[2]; rmDeltaQuat[3] = rmQ0[3]; }
        }
      }
    }

    for (const rig of rigs) {
      rig.blender.resolve(rig.rest, rig.pose, rig.dirtyFlags);
      if (rootMotionCfg && rootMotionCfg.zeroPose && rig === rootMotionCfg.rig) {
        const idx = rootMotionCfg.index, p3 = idx * 3, r4 = idx * 4;
        if (rootMotionCfg.extractTranslation) {
          rig.pose.pos[p3] = rig.rest.pos[p3];
          if (rootMotionCfg.mode === 'full') rig.pose.pos[p3 + 1] = rig.rest.pos[p3 + 1];
          rig.pose.pos[p3 + 2] = rig.rest.pos[p3 + 2];
        }
        if (rootMotionCfg.extractRotation) {
          if (rootMotionCfg.mode === 'full') {
            for (let k = 0; k < 4; k++) rig.pose.rot[r4 + k] = rig.rest.rot[r4 + k];
          } else {
            quatExtractTwistY(rig.pose.rot, rmQ0, r4, 0);
            quatExtractTwistY(rig.rest.rot, rmQ1, r4, 0);
            quatConjugate(rmQ0, rmQ2, 0, 0);
            quatMultiply(rmQ2, rig.pose.rot, rmQ3, 0, r4, 0); // swing
            quatMultiply(rmQ1, rmQ3, rmQ2, 0, 0, 0);          // restYaw * swing
            quatNormalize(rmQ2, rig.pose.rot, 0, r4);
          }
        }
        if (rig.dirtyFlags) rig.dirtyFlags[idx] = 1;
      }
      rig.inertial.apply(rig.pose, evalDt, rig.dirtyFlags);
      rig.apply(viewer);
    }
    for (const channel of channels) channel.resolve(viewer);
    pointerSystem?.resolve(viewer);
    return updateResult;
  }

  if (isModel) for (const clip of model.animations ?? []) addClip(clip);

  return {
    skeleton,
    get morphWeights() { return sharedChannel?.out ?? null; },
    get timeScale() { return timeScale; },
    get clipNames() { return [...actionsByName.keys()]; },
    get skinningMode() { return skinningMode; },
    get isInertializing() { return rigs.some((r) => r.inertial.active); },
    get rootMotion() { return rootMotionOut; },
    get prevJointMatrices() { return getPrevJointMatrices(0); },
    addClip,
    play,
    crossFadeTo,
    transitionTo,
    inertialize,
    stop,
    setWeight,
    setMask,
    setBlendMode,
    setRootMotion,
    setSkinningMode,
    setTimeScale,
    setRootMatrix,
    setBounds,
    setLodConfig,
    setSleeping,
    getLodState,
    getRootMotion() { return rootMotionOut; },
    getPrevJointMatrices,
    getDualQuatPalette,
    getAction(name) { return actionsByName.get(name) ?? null; },
    update,
  };
}

// ============================================================================
// 4. Analytic Local-Space 2-Bone IK & Multi-Joint FABRIK Solver
// ============================================================================

const IK_ROOT = new Float64Array(3);
const IK_MID = new Float64Array(3);
const IK_END = new Float64Array(3);
const IK_QA_PARENT = new Float64Array(4);
const IK_QA_OLD = new Float64Array(4);
const IK_QB_PARENT = new Float64Array(4);
const IK_QB_OLD = new Float64Array(4);
const IK_Q_TMP1 = new Float64Array(4);
const IK_Q_TMP2 = new Float64Array(4);
const IK_Q_CONJ = new Float64Array(4);

// Recover world rotation of `jointIdx`'s parent without mat4.decompose or heap allocations.
function worldParentQuatInto(skeleton, jointIdx, out) {
  const p = skeleton.parents[jointIdx];
  if (p >= 0) return mat4ToQuat(skeleton.worldMatrices, out, p * 16, 0);
  mat4ToQuat(skeleton.worldMatrices, IK_Q_TMP1, jointIdx * 16, 0);
  quatConjugate(skeleton.localRot, IK_Q_TMP2, jointIdx * 4, 0);
  quatMultiply(IK_Q_TMP1, IK_Q_TMP2, out, 0, 0, 0);
  return quatNormalize(out, out, 0, 0);
}

/**
 * Exact analytical law-of-cosines 2-bone inverse kinematics solver with smooth reach clamping.
 * Never NaNs or hyperextends, and returns `upperQuat` & `lowerQuat` such that rotating `(midPos - rootPos)`
 * by `upperQuat` produces `solvedMid - rootPos` and rotating `(endPos - midPos)` by `quatMultiply(upperQuat, lowerQuat)`
 * produces `solvedEnd - solvedMid`.
 */
function solveTwoBoneIK(rootPos, midPos, endPos, targetPos, polePos = null) {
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

  let ux = tx - ax, uy = ty - ay, uz = tz - az;
  const dRaw = Math.hypot(ux, uy, uz);
  if (dRaw > EPS) {
    const invD = 1 / dRaw;
    ux *= invD; uy *= invD; uz *= invD;
  } else {
    const ex = cx - ax, ey = cy - ay, ez = cz - az;
    const eLen = Math.hypot(ex, ey, ez);
    if (eLen > EPS) { ux = ex / eLen; uy = ey / eLen; uz = ez / eLen; }
    else { ux = d1[0]; uy = d1[1]; uz = d1[2]; }
  }

  // C1-smooth reach clamping inside (|L1 - L2|, L1 + L2)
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

  let cosAlpha = (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d);
  if (cosAlpha > 1) cosAlpha = 1;
  else if (cosAlpha < -1) cosAlpha = -1;
  const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

  let px = polePos ? polePos[0] - ax : v1x;
  let py = polePos ? polePos[1] - ay : v1y;
  let pz = polePos ? polePos[2] - az : v1z;
  let proj = px * ux + py * uy + pz * uz;
  px -= proj * ux; py -= proj * uy; pz -= proj * uz;
  let pLen = Math.hypot(px, py, pz);

  if (pLen < 1e-6) {
    proj = v1x * ux + v1y * uy + v1z * uz;
    px = v1x - proj * ux; py = v1y - proj * uy; pz = v1z - proj * uz;
    pLen = Math.hypot(px, py, pz);
  }
  if (pLen < 1e-6) {
    const refX = Math.abs(uz) < 0.9 ? 0 : 1, refZ = Math.abs(uz) < 0.9 ? 1 : 0;
    proj = refX * ux + refZ * uz;
    px = refX - proj * ux; py = -proj * uy; pz = refZ - proj * uz;
    pLen = Math.hypot(px, py, pz) || 1;
  }
  px /= pLen; py /= pLen; pz /= pLen;

  const solvedMid = [
    ax + (L1 * cosAlpha) * ux + (L1 * sinAlpha) * px,
    ay + (L1 * cosAlpha) * uy + (L1 * sinAlpha) * py,
    az + (L1 * cosAlpha) * uz + (L1 * sinAlpha) * pz,
  ];
  const solvedEnd = [ax + d * ux, ay + d * uy, az + d * uz];

  const nd1 = [(solvedMid[0] - ax) / L1, (solvedMid[1] - ay) / L1, (solvedMid[2] - az) / L1];
  const nd2 = [(solvedEnd[0] - solvedMid[0]) / L2, (solvedEnd[1] - solvedMid[1]) / L2, (solvedEnd[2] - solvedMid[2]) / L2];

  const nSolvedX = uy * pz - uz * py, nSolvedY = uz * px - ux * pz, nSolvedZ = ux * py - uy * px;
  const nSolvedLen = Math.hypot(nSolvedX, nSolvedY, nSolvedZ);
  const nSolved = nSolvedLen > EPS ? [nSolvedX / nSolvedLen, nSolvedY / nSolvedLen, nSolvedZ / nSolvedLen] : null;

  let upperQuat = quatFromToUnit(d1, nd1, nSolved);

  const nRestX = d1[1] * d2[2] - d1[2] * d2[1];
  const nRestY = d1[2] * d2[0] - d1[0] * d2[2];
  const nRestZ = d1[0] * d2[1] - d1[1] * d2[0];
  const nRestLen = Math.hypot(nRestX, nRestY, nRestZ);
  if (nRestLen > 1e-5 && nSolved) {
    const nRest = [nRestX / nRestLen, nRestY / nRestLen, nRestZ / nRestLen];
    const nSwung = quatRotateVec3(upperQuat, nRest);
    const dProj = nSwung[0] * nd1[0] + nSwung[1] * nd1[1] + nSwung[2] * nd1[2];
    const sx = nSwung[0] - dProj * nd1[0], sy = nSwung[1] - dProj * nd1[1], sz = nSwung[2] - dProj * nd1[2];
    const sLen = Math.hypot(sx, sy, sz);
    if (sLen > 1e-6) {
      const ux0 = sx / sLen, uy0 = sy / sLen, uz0 = sz / sLen;
      const cosT = Math.max(-1, Math.min(1, ux0 * nSolved[0] + uy0 * nSolved[1] + uz0 * nSolved[2]));
      const cxT = uy0 * nSolved[2] - uz0 * nSolved[1];
      const cyT = uz0 * nSolved[0] - ux0 * nSolved[2];
      const czT = ux0 * nSolved[1] - uy0 * nSolved[0];
      const twistAngle = Math.atan2(cxT * nd1[0] + cyT * nd1[1] + czT * nd1[2], cosT);
      if (Math.abs(twistAngle) > 1e-7) {
        upperQuat = quatNormalize(quatMultiply(quatFromAxisAngle(nd1, twistAngle), upperQuat));
      }
    }
  }

  const invUpper = [-upperQuat[0], -upperQuat[1], -upperQuat[2], upperQuat[3]];
  const localTargetD2 = quatRotateVec3(invUpper, nd2);
  const localHingeAxis = nSolved ? quatRotateVec3(invUpper, nSolved) : null;
  const lowerQuat = quatFromToUnit(d2, localTargetD2, localHingeAxis);

  return { midPos: solvedMid, endPos: solvedEnd, upperQuat, lowerQuat, reached };
}

function isDescendant(skeleton, child, ancestor) {
  let j = child;
  do j = skeleton.parents[j];
  while (j >= 0 && j !== ancestor);
  return j === ancestor;
}

/**
 * Solve 2-bone IK directly on a hierarchical `skeleton` using fast analytic local-space conversion:
 * zero `mat4.decompose` calls and a single dirty-flagged `skeleton.update()` pass.
 */
export function applyTwoBoneIK(skeleton, rootJoint, midJoint, endJoint, targetPos, polePos = null) {
  const a = skeleton.resolveJoint(rootJoint);
  const b = skeleton.resolveJoint(midJoint);
  const c = skeleton.resolveJoint(endJoint);
  if (a < 0 || b < 0 || c < 0) {
    throw new Error(`applyTwoBoneIK: unresolved joint(s) (${rootJoint}, ${midJoint}, ${endJoint})`);
  }
  if (!isDescendant(skeleton, b, a) || !isDescendant(skeleton, c, b)) {
    throw new Error(`applyTwoBoneIK: each joint must hang below the one before it, such as hip, knee, foot; got ${rootJoint}, ${midJoint}, ${endJoint}`);
  }
  for (const [name, p] of [['targetPos', targetPos], ['polePos', polePos ?? ZERO3]]) {
    if (p?.length !== 3 || !Array.prototype.every.call(p, Number.isFinite)) {
      throw new TypeError(`applyTwoBoneIK: ${name} must be [x, y, z] with finite numbers, got ${p}`);
    }
  }

  // Refresh world matrices only if skeleton is currently dirty, without clobbering prevJointMatrices.
  skeleton.getJointWorldPosition(a, IK_ROOT);
  const wm = skeleton.worldMatrices;
  IK_MID[0] = wm[b * 16 + 12]; IK_MID[1] = wm[b * 16 + 13]; IK_MID[2] = wm[b * 16 + 14];
  IK_END[0] = wm[c * 16 + 12]; IK_END[1] = wm[c * 16 + 13]; IK_END[2] = wm[c * 16 + 14];

  const ik = solveTwoBoneIK(IK_ROOT, IK_MID, IK_END, targetPos, polePos);

  // Analytic local-space conversion: qBParentNew = upperQuat * qBParentOld, so upperQuat cancels out exactly!
  worldParentQuatInto(skeleton, a, IK_QA_PARENT);
  quatMultiply(IK_QA_PARENT, skeleton.localRot, IK_QA_OLD, 0, a * 4, 0);

  if (skeleton.parents[b] === a) {
    IK_QB_PARENT.set(IK_QA_OLD);
  } else {
    mat4ToQuat(wm, IK_QB_PARENT, skeleton.parents[b] * 16, 0);
  }
  quatMultiply(IK_QB_PARENT, skeleton.localRot, IK_QB_OLD, 0, b * 4, 0);

  quatConjugate(IK_QA_PARENT, IK_Q_CONJ, 0, 0);
  quatMultiply(ik.upperQuat, IK_QA_OLD, IK_Q_TMP1, 0, 0, 0);
  const upperLocalQuat = quatNormalize(quatMultiply(IK_Q_CONJ, IK_Q_TMP1));

  quatConjugate(IK_QB_PARENT, IK_Q_CONJ, 0, 0);
  quatMultiply(ik.lowerQuat, IK_QB_OLD, IK_Q_TMP1, 0, 0, 0);
  const lowerLocalQuat = quatNormalize(quatMultiply(IK_Q_CONJ, IK_Q_TMP1));

  skeleton.setJointPose(a, { rot: upperLocalQuat });
  skeleton.setJointPose(b, { rot: lowerLocalQuat });
  skeleton.update(undefined, undefined, { preservePrev: true });

  return { ...ik, upperLocalQuat, lowerLocalQuat };
}

/**
 * Solve multi-joint FABRIK on a hierarchical `skeleton` chain `[root, ..., end]` and apply exact
 * analytic local rotations in a single parent-to-child pass with one final `skeleton.update()`.
 */
function applyFABRIK(skeleton, jointChain, targetPos, opts = null) {
  if (!Array.isArray(jointChain) || jointChain.length < 2) {
    throw new RangeError(`applyFABRIK: jointChain must have at least 2 joints, got ${jointChain?.length}`);
  }
  const n = jointChain.length;
  const ids = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    ids[i] = skeleton.resolveJoint(jointChain[i]);
    if (ids[i] < 0) throw new Error(`applyFABRIK: unresolved joint ${JSON.stringify(jointChain[i])}`);
    if (i > 0 && !isDescendant(skeleton, ids[i], ids[i - 1])) {
      throw new Error(`applyFABRIK: joint ${JSON.stringify(jointChain[i])} must hang below ${JSON.stringify(jointChain[i - 1])}`);
    }
  }
  if (targetPos?.length !== 3 || !Array.prototype.every.call(targetPos, Number.isFinite)) {
    throw new TypeError(`applyFABRIK: targetPos must be [x, y, z] with finite numbers, got ${targetPos}`);
  }
  if (opts?.polePos != null && (opts.polePos.length !== 3 || !Array.prototype.every.call(opts.polePos, Number.isFinite))) {
    throw new TypeError(`applyFABRIK: polePos must be [x, y, z] with finite numbers, got ${opts.polePos}`);
  }

  skeleton.getJointWorldPosition(ids[0], IK_ROOT);
  const wm = skeleton.worldMatrices;
  const origPositions = new Array(n);
  for (let i = 0; i < n; i++) {
    const o = ids[i] * 16;
    origPositions[i] = [wm[o + 12], wm[o + 13], wm[o + 14]];
  }

  const solved = solveFABRIK(origPositions, targetPos, opts);
  let poleNormal = null;
  if (opts?.polePos) {
    const ux = targetPos[0] - origPositions[0][0], uy = targetPos[1] - origPositions[0][1], uz = targetPos[2] - origPositions[0][2];
    const px = opts.polePos[0] - origPositions[0][0], py = opts.polePos[1] - origPositions[0][1], pz = opts.polePos[2] - origPositions[0][2];
    const nx = uy * pz - uz * py, ny = uz * px - ux * pz, nz = ux * py - uy * px;
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > EPS) poleNormal = [nx / nLen, ny / nLen, nz / nLen];
  }

  let qAccum = [0, 0, 0, 1];
  const localQuats = new Array(n - 1);
  for (let k = 0; k < n - 1; k++) {
    const j = ids[k];
    const p0 = origPositions[k], p1 = origPositions[k + 1];
    const s0 = solved.positions[k], s1 = solved.positions[k + 1];
    const ox = p1[0] - p0[0], oy = p1[1] - p0[1], oz = p1[2] - p0[2];
    const sx = s1[0] - s0[0], sy = s1[1] - s0[1], sz = s1[2] - s0[2];
    const oLen = Math.hypot(ox, oy, oz), sLen = Math.hypot(sx, sy, sz);
    if (oLen < EPS || sLen < EPS) {
      localQuats[k] = [
        skeleton.localRot[j * 4], skeleton.localRot[j * 4 + 1],
        skeleton.localRot[j * 4 + 2], skeleton.localRot[j * 4 + 3],
      ];
      continue;
    }
    const dOld = [ox / oLen, oy / oLen, oz / oLen];
    const dNew = [sx / sLen, sy / sLen, sz / sLen];
    const dCur = quatRotateVec3(qAccum, dOld);
    const qStep = quatFromToUnit(dCur, dNew, poleNormal);
    const qNewAccum = quatNormalize(quatMultiply(qStep, qAccum));

    // Exact single-pass conversion: qLocalNew = conj(qJParentOld) * (conj(qAccum) * qStep * qAccum) * qJWorldOld
    worldParentQuatInto(skeleton, j, IK_QA_PARENT);
    quatMultiply(IK_QA_PARENT, skeleton.localRot, IK_QA_OLD, 0, j * 4, 0);
    quatConjugate(qAccum, IK_Q_CONJ, 0, 0);
    quatMultiply(IK_Q_CONJ, qNewAccum, IK_Q_TMP1, 0, 0, 0);
    quatMultiply(IK_Q_TMP1, IK_QA_OLD, IK_Q_TMP2, 0, 0, 0);
    quatConjugate(IK_QA_PARENT, IK_Q_CONJ, 0, 0);
    const localQ = quatNormalize(quatMultiply(IK_Q_CONJ, IK_Q_TMP2));

    skeleton.setJointPose(j, { rot: localQ });
    localQuats[k] = localQ;
    qAccum = qNewAccum;
  }

  skeleton.update(undefined, undefined, { preservePrev: true });
  return { ...solved, localQuats };
}
