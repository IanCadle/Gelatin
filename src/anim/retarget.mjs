// @gelatin/engine/anim/retarget — Cross-Skeleton Humanoid Retargeting (`B8.3`)
// Automatic 55-slot humanoid bone matcher across Mixamo, VRM 0.x/1.0, ReadyPlayerMe, UE4/UE5 Mannequin,
// Unity Humanoid & Rigify; exact bind-pose rest-orientation delta transfer (`T-pose <-> A-pose`),
// missing intermediate bone composition, hip-height root translation scaling, zero-alloc live `retargetPose`
// AND offline baked `retargetClip`.
import { mat4, quatNormalize, sampleTrack } from '../core/index.mjs';
import { createAnimationClip } from './index.mjs';
import { mat4ToQuat, quatConjugate, quatFromToUnit, quatMultiply } from './math.mjs';

// ============================================================================
// 1. 55 Canonical Humanoid Slots & Cross-Ecosystem Alias Matcher
// ============================================================================

export const HUMANOID_SLOTS = /* @__PURE__ */ Object.freeze([
  'hips', 'spine', 'chest', 'upperChest', 'neck', 'head', 'jaw', 'leftEye', 'rightEye',
  'leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand',
  'rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand',
  'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes',
  'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes',
  'leftThumbProximal', 'leftThumbIntermediate', 'leftThumbDistal',
  'leftIndexProximal', 'leftIndexIntermediate', 'leftIndexDistal',
  'leftMiddleProximal', 'leftMiddleIntermediate', 'leftMiddleDistal',
  'leftRingProximal', 'leftRingIntermediate', 'leftRingDistal',
  'leftLittleProximal', 'leftLittleIntermediate', 'leftLittleDistal',
  'rightThumbProximal', 'rightThumbIntermediate', 'rightThumbDistal',
  'rightIndexProximal', 'rightIndexIntermediate', 'rightIndexDistal',
  'rightMiddleProximal', 'rightMiddleIntermediate', 'rightMiddleDistal',
  'rightRingProximal', 'rightRingIntermediate', 'rightRingDistal',
  'rightLittleProximal', 'rightLittleIntermediate', 'rightLittleDistal',
]);

// Parent-to-child canonical direction pairs used for automatic T-pose <-> A-pose limb bind-pose alignment
const LIMB_DIRECTION_CHILD = /* @__PURE__ */ Object.freeze({
  leftShoulder: 'leftUpperArm',
  leftUpperArm: 'leftLowerArm',
  leftLowerArm: 'leftHand',
  rightShoulder: 'rightUpperArm',
  rightUpperArm: 'rightLowerArm',
  rightLowerArm: 'rightHand',
  leftUpperLeg: 'leftLowerLeg',
  leftLowerLeg: 'leftFoot',
  rightUpperLeg: 'rightLowerLeg',
  rightLowerLeg: 'rightFoot',
});

const LEAF_ALIGN_INHERIT = /* @__PURE__ */ Object.freeze({
  leftHand: 'leftLowerArm',
  rightHand: 'rightLowerArm',
});

function buildFingerAliases(side) {
  const s = side === 'left' ? 'left' : 'right';
  const fingers = [
    ['Thumb', ['thumb', 'fthumb', 'handthumb', 'thumbfinger']],
    ['Index', ['index', 'findex', 'handindex', 'indexfinger']],
    ['Middle', ['middle', 'fmiddle', 'handmiddle', 'middlefinger']],
    ['Ring', ['ring', 'fring', 'handring', 'ringfinger']],
    ['Little', ['little', 'pinky', 'fpinky', 'handpinky', 'pinkyfinger', 'littlefinger']],
  ];
  const phalanges = [
    ['Proximal', ['proximal', '1', '01', 'a', 'metacarpal1', 'base']],
    ['Intermediate', ['intermediate', '2', '02', 'b', 'mid']],
    ['Distal', ['distal', '3', '03', 'c', 'tip']],
  ];
  const out = {};
  for (const [fCap, fToks] of fingers) {
    for (const [pCap, pToks] of phalanges) {
      const slot = `${s}${fCap}${pCap}`;
      const list = [];
      for (const ft of fToks) {
        for (const pt of pToks) {
          list.push(`${s}${ft}${pt}`);
        }
      }
      out[slot] = Object.freeze(list);
    }
  }
  return out;
}

export const HUMANOID_ALIASES = /* @__PURE__ */ Object.freeze({
  hips: Object.freeze(['hips', 'pelvis', 'hip', 'rootpelvis', 'cog', 'waist', 'bip']),
  spine: Object.freeze(['spine', 'spine0', 'spine01', 'spine1', 'abdomen', 'lowerback', 'torso']),
  chest: Object.freeze(['chest', 'spine02', 'spine2', 'spine1chest', 'ribcage', 'upperback', 'torso1']),
  upperChest: Object.freeze(['upperchest', 'spine03', 'spine3', 'chest1', 'chestupper']),
  neck: Object.freeze(['neck', 'neck01', 'neck1', 'cervical']),
  head: Object.freeze(['head', 'head01', 'skull']),
  jaw: Object.freeze(['jaw', 'chin']),
  leftEye: Object.freeze(['lefteye', 'lefteyeball']),
  rightEye: Object.freeze(['righteye', 'righteyeball']),
  leftShoulder: Object.freeze(['leftshoulder', 'leftclavicle', 'leftcollar', 'leftcollarbone']),
  leftUpperArm: Object.freeze(['leftupperarm', 'leftarm', 'leftuparm', 'leftbicep', 'lefthumerus']),
  leftLowerArm: Object.freeze(['leftlowerarm', 'leftforearm', 'leftelbow', 'leftarmlower']),
  leftHand: Object.freeze(['lefthand', 'leftwrist', 'leftpalm']),
  rightShoulder: Object.freeze(['rightshoulder', 'rightclavicle', 'rightcollar', 'rightcollarbone']),
  rightUpperArm: Object.freeze(['rightupperarm', 'rightarm', 'rightuparm', 'rightbicep', 'righthumerus']),
  rightLowerArm: Object.freeze(['rightlowerarm', 'rightforearm', 'rightelbow', 'rightarmlower']),
  rightHand: Object.freeze(['righthand', 'rightwrist', 'rightpalm']),
  leftUpperLeg: Object.freeze(['leftupperleg', 'leftupleg', 'leftthigh', 'lefthipleg', 'leftfemur']),
  leftLowerLeg: Object.freeze(['leftlowerleg', 'leftleg', 'leftcalf', 'leftshin', 'leftknee']),
  leftFoot: Object.freeze(['leftfoot', 'leftankle']),
  leftToes: Object.freeze(['lefttoes', 'lefttoe', 'lefttoebase', 'leftball', 'leftfoottoe']),
  rightUpperLeg: Object.freeze(['rightupperleg', 'rightupleg', 'rightthigh', 'righthipleg', 'rightfemur']),
  rightLowerLeg: Object.freeze(['rightlowerleg', 'rightleg', 'rightcalf', 'rightshin', 'rightknee']),
  rightFoot: Object.freeze(['rightfoot', 'rightankle']),
  rightToes: Object.freeze(['righttoes', 'righttoe', 'righttoebase', 'rightball', 'rightfoottoe']),
  ...buildFingerAliases('left'),
  ...buildFingerAliases('right'),
});

// Build reverse O(1) lookup table once (pure constant init — zero side effects)
const ALIAS_TO_SLOT = /* @__PURE__ */ (() => {
  const m = new Map();
  for (const [slot, aliases] of Object.entries(HUMANOID_ALIASES)) {
    m.set(slot.toLowerCase(), slot);
    for (const a of aliases) {
      if (!m.has(a)) m.set(a, slot);
    }
  }
  return m;
})();

/**
 * Normalize bone names across Mixamo, VRM, ReadyPlayerMe, UE4/UE5, Unity, and Rigify into
 * canonical `<side?><token>` form (e.g. `mixamorig:LeftArm` -> `leftarm`, `upperarm_l` -> `leftupperarm`,
 * `DEF-forearm.R` -> `rightforearm`, `J_Bip_L_LowerLeg` -> `leftlowerleg`).
 */
export function normalizeBoneName(name) {
  let s = String(name ?? '').trim();
  // Strip namespace & rig prefixes (`mixamorig:`, `mixamorig1:`, `ValveBiped.`, `Bip01 `, `Armature|`, `DEF-`, `ORG-`, `MCH-`, `CC_Base_`, `J_Bip_C_`, `J_Bip_L_`, `J_Bip_R_`)
  s = s.replace(/^.*[:|/\\]/, '');
  // Extract VRM `J_Bip_L_` / `J_Bip_R_` / `J_Bip_C_` side tags before stripping prefix
  let side = '';
  const vrmSide = /^J_Bip_([LRC])_/i.exec(s);
  if (vrmSide) {
    const c = vrmSide[1].toUpperCase();
    if (c === 'L') side = 'left';
    else if (c === 'R') side = 'right';
    s = s.slice(vrmSide[0].length);
  }
  s = s.replace(/^(?:(?:mixamorig\d*|valvebiped|bip0*\d+|cc_base|armature|character\d*|def|org|mch|rig|sk|jnt|bn|bone)[_.\-\s]+)+/i, '');
  // Remove leading/trailing `_l` / `_r` / `.L` / `.R` / `-L` / `-R` / `L_` / `R_` side tags
  if (!side) {
    const tail = /(?:[_.\-\s])(left|right|l|r)$/i.exec(s);
    if (tail) {
      const t = tail[1].toLowerCase();
      side = t === 'l' || t === 'left' ? 'left' : 'right';
      s = s.slice(0, tail.index);
    } else {
      const head = /^(left|right|l|r)(?:[_.\-\s])/i.exec(s);
      if (head) {
        const h = head[1].toLowerCase();
        side = h === 'l' || h === 'left' ? 'left' : 'right';
        s = s.slice(head[0].length);
      } else if (/^Left(?=[A-Z0-9])/.test(s)) {
        side = 'left';
        s = s.slice(4);
      } else if (/^Right(?=[A-Z0-9])/.test(s)) {
        side = 'right';
        s = s.slice(5);
      } else if (/^L(?=[A-Z])/.test(s) && s.length > 2) {
        side = 'left';
        s = s.slice(1);
      } else if (/^R(?=[A-Z])/.test(s) && s.length > 2) {
        side = 'right';
        s = s.slice(1);
      }
    }
  }
  // Remove duplicate leading side if present and collapse separators
  let core = s.toLowerCase().replace(/[^a-z0-9]/g, '');
  if (!side) {
    if (core.startsWith('left') && core.length > 4) { side = 'left'; core = core.slice(4); }
    else if (core.startsWith('right') && core.length > 5) { side = 'right'; core = core.slice(5); }
  }
  // Normalize Mixamo/Rigify spine numbering (`spine.001` -> `spine01` -> `spine1` handled via aliases)
  core = core.replace(/^spine00(\d)$/, 'spine0$1');
  return side ? `${side}${core}` : core;
}

/** Match any rig bone name to one of the 55 canonical `HUMANOID_SLOTS`, or `null` if non-humanoid. */
export function matchHumanoidBone(name) {
  const norm = normalizeBoneName(name);
  if (!norm) return null;
  const direct = ALIAS_TO_SLOT.get(norm);
  if (direct) return direct;
  // Normalize zero-padded digits (`01` -> `1`) for Rigify/UE finger & spine variants
  const compact = norm.replace(/0+(\d)/g, '$1');
  return ALIAS_TO_SLOT.get(compact) ?? null;
}

// ============================================================================
// 2. Bind-Pose Math Helpers (Zero-Alloc World Matrices & Quaternions)
// ============================================================================

function computeBindWorldState(skel, poseOverride = null) {
  const n = skel.jointCount;
  const parents = skel.parents;
  const order = skel.order;
  const localPos = new Float32Array(skel.bindPos);
  const localRot = new Float32Array(skel.bindRot);
  const localScale = new Float32Array(skel.bindScale);

  if (poseOverride && typeof poseOverride === 'object') {
    for (const [nameOrIdx, pose] of Object.entries(poseOverride)) {
      const idx = skel.resolveJoint ? skel.resolveJoint(nameOrIdx) : skel.names.indexOf(nameOrIdx);
      if (idx < 0 || !pose) continue;
      if (pose.pos) localPos.set(pose.pos, idx * 3);
      if (pose.rot) quatNormalize(pose.rot, localRot, 0, idx * 4);
      if (pose.quat) quatNormalize(pose.quat, localRot, 0, idx * 4);
      if (pose.scale) localScale.set(pose.scale, idx * 3);
    }
  }

  const localMats = new Float32Array(n * 16);
  const worldMats = new Float32Array(n * 16);
  const worldPos = new Float32Array(n * 3);
  const worldQuat = new Float32Array(n * 4);

  for (let k = 0; k < n; k++) {
    const i = order[k];
    const p = parents[i];
    const mOff = i * 16;
    mat4.compose(localPos, localRot, localScale, localMats, i * 3, i * 4, i * 3, mOff);
    if (p >= 0) {
      mat4.multiply(worldMats, localMats, worldMats, p * 16, mOff, mOff);
    } else {
      const above = skel.rootMatrix ?? skel.importedParents?.[i] ?? null;
      if (above) mat4.multiply(above, localMats, worldMats, 0, mOff, mOff);
      else worldMats.set(localMats.subarray(mOff, mOff + 16), mOff);
    }
    worldPos[i * 3] = worldMats[mOff + 12];
    worldPos[i * 3 + 1] = worldMats[mOff + 13];
    worldPos[i * 3 + 2] = worldMats[mOff + 14];
    mat4ToQuat(worldMats, worldQuat, mOff, i * 4);
  }
  return { worldMats, worldPos, worldQuat, localPos, localRot, localScale };
}

function measureHipHeight(skel, worldPos, hipsIdx) {
  if (hipsIdx < 0) return 0;
  let minY = Infinity;
  for (let i = 0; i < skel.jointCount; i++) {
    const y = worldPos[i * 3 + 1];
    if (y < minY) minY = y;
  }
  const hipY = worldPos[hipsIdx * 3 + 1];
  const fromFloor = hipY - Math.min(0, minY);
  return Math.abs(fromFloor) > 1e-4 ? Math.abs(fromFloor) : Math.abs(hipY);
}

// ============================================================================
// 3. `createRetargetMap`, `retargetPose`, & `retargetClip`
// ============================================================================

/**
 * Build a precomputed retarget map between `srcSkel` and `dstSkel` with automatic humanoid bone matching,
 * exact bind-pose rest-orientation delta transfer (`T-pose <-> A-pose`), missing intermediate bone handling,
 * and hip-height root translation scaling.
 */
export function createRetargetMap(srcSkel, dstSkel, opts = {}) {
  if (!srcSkel || !dstSkel || typeof srcSkel.jointCount !== 'number' || typeof dstSkel.jointCount !== 'number') {
    throw new TypeError('createRetargetMap(srcSkel, dstSkel, opts): requires two Gelatin skeletons from createSkeleton()');
  }

  const autoAlign = opts.autoAlignBindPose !== false;
  const srcBind = computeBindWorldState(srcSkel, opts.srcTPose ?? null);
  const dstBind = computeBindWorldState(dstSkel, opts.dstTPose ?? null);

  // Match canonical slots on both skeletons (explicit `opts.map` overrides auto-matching)
  const srcBySlot = new Map();
  const dstBySlot = new Map();
  const srcSlotOf = new Array(srcSkel.jointCount).fill(null);
  const dstSlotOf = new Array(dstSkel.jointCount).fill(null);

  for (let i = 0; i < srcSkel.jointCount; i++) {
    const slot = matchHumanoidBone(srcSkel.names[i]);
    if (slot && !srcBySlot.has(slot)) {
      srcBySlot.set(slot, i);
      srcSlotOf[i] = slot;
    }
  }
  for (let i = 0; i < dstSkel.jointCount; i++) {
    const slot = matchHumanoidBone(dstSkel.names[i]);
    if (slot && !dstBySlot.has(slot)) {
      dstBySlot.set(slot, i);
      dstSlotOf[i] = slot;
    }
  }

  // Spine promotion fallback: if src has `spine`/`chest`/`upperChest` (Mixamo Spine/Spine1/Spine2) and dst only has `spine`/`chest`,
  // ensure upper torso still matches cleanly without losing chest rotation!
  if (!dstBySlot.has('chest') && dstBySlot.has('upperChest') && srcBySlot.has('chest')) {
    dstBySlot.set('chest', dstBySlot.get('upperChest'));
  }

  const pairMap = new Map(); // dstIdx -> { srcIdx, dstIdx, slot }
  const explicit = opts.map ?? null;
  if (explicit && typeof explicit === 'object') {
    for (const [srcName, dstName] of Object.entries(explicit)) {
      const si = srcSkel.resolveJoint(srcName);
      const di = dstSkel.resolveJoint(dstName);
      if (si >= 0 && di >= 0) {
        pairMap.set(di, { srcIdx: si, dstIdx: di, slot: dstSlotOf[di] ?? srcSlotOf[si] ?? null });
      }
    }
  }

  if (opts.autoMatch !== false) {
    for (const slot of HUMANOID_SLOTS) {
      const si = srcBySlot.get(slot);
      const di = dstBySlot.get(slot);
      if (si !== undefined && di !== undefined && !pairMap.has(di)) {
        pairMap.set(di, { srcIdx: si, dstIdx: di, slot });
      }
    }
    // Also match exact identical non-humanoid joint names if neither side was matched
    for (let di = 0; di < dstSkel.jointCount; di++) {
      if (pairMap.has(di)) continue;
      const si = srcSkel.resolveJoint(dstSkel.names[di]);
      if (si >= 0) pairMap.set(di, { srcIdx: si, dstIdx: di, slot: dstSlotOf[di] ?? null });
    }
  }

  // Order mapped pairs strictly in destination parent-first topological order
  const orderedPairs = [];
  for (let k = 0; k < dstSkel.jointCount; k++) {
    const di = dstSkel.order[k];
    const entry = pairMap.get(di);
    if (entry) orderedPairs.push(entry);
  }

  // Compute per-slot bind-pose world alignment quaternions (T-pose <-> A-pose auto-alignment when no explicit TPose provided)
  const slotAlignQuat = new Map();
  const hasExplicitTPose = Boolean(opts.srcTPose || opts.dstTPose);
  const vSrc = [0, 0, 0];
  const vDst = [0, 0, 0];
  if (autoAlign && !hasExplicitTPose) {
    for (const [slot, childSlot] of Object.entries(LIMB_DIRECTION_CHILD)) {
      const si = srcBySlot.get(slot), sc = srcBySlot.get(childSlot);
      const di = dstBySlot.get(slot), dc = dstBySlot.get(childSlot);
      if (si === undefined || sc === undefined || di === undefined || dc === undefined) continue;
      vSrc[0] = srcBind.worldPos[sc * 3] - srcBind.worldPos[si * 3];
      vSrc[1] = srcBind.worldPos[sc * 3 + 1] - srcBind.worldPos[si * 3 + 1];
      vSrc[2] = srcBind.worldPos[sc * 3 + 2] - srcBind.worldPos[si * 3 + 2];
      vDst[0] = dstBind.worldPos[dc * 3] - dstBind.worldPos[di * 3];
      vDst[1] = dstBind.worldPos[dc * 3 + 1] - dstBind.worldPos[di * 3 + 1];
      vDst[2] = dstBind.worldPos[dc * 3 + 2] - dstBind.worldPos[di * 3 + 2];
      const lS = Math.hypot(vSrc[0], vSrc[1], vSrc[2]);
      const lD = Math.hypot(vDst[0], vDst[1], vDst[2]);
      if (lS < 1e-5 || lD < 1e-5) continue;
      vSrc[0] /= lS; vSrc[1] /= lS; vSrc[2] /= lS;
      vDst[0] /= lD; vDst[1] /= lD; vDst[2] /= lD;
      const dot = vSrc[0] * vDst[0] + vSrc[1] * vDst[1] + vSrc[2] * vDst[2];
      if (dot < 0.9998) {
        const qa = quatFromToUnit(vDst, vSrc, new Float32Array(4));
        slotAlignQuat.set(slot, qa);
      }
    }
    for (const [leafSlot, parentSlot] of Object.entries(LEAF_ALIGN_INHERIT)) {
      if (!slotAlignQuat.has(leafSlot) && slotAlignQuat.has(parentSlot)) {
        slotAlignQuat.set(leafSlot, slotAlignQuat.get(parentSlot));
      }
    }
  }

  // Precompute per-pair bind-transfer quaternion `Q_transfer = inv(Q_src_ref_world) * Q_dst_ref_world`
  // so runtime per-joint retargeting is `Q_dst_world = Q_src_world * Q_transfer`!
  const pairCount = orderedPairs.length;
  const srcIndices = new Int32Array(pairCount);
  const dstIndices = new Int32Array(pairCount);
  const bindTransfers = new Float32Array(pairCount * 4);
  const qInvSrc = new Float32Array(4);
  const qDstRef = new Float32Array(4);

  for (let i = 0; i < pairCount; i++) {
    const p = orderedPairs[i];
    srcIndices[i] = p.srcIdx;
    dstIndices[i] = p.dstIdx;
    quatConjugate(srcBind.worldQuat, qInvSrc, p.srcIdx * 4, 0);
    const align = p.slot ? slotAlignQuat.get(p.slot) : null;
    if (align) {
      quatMultiply(align, dstBind.worldQuat, qDstRef, 0, p.dstIdx * 4, 0);
      quatNormalize(qDstRef, qDstRef, 0, 0);
    } else {
      qDstRef.set(dstBind.worldQuat.subarray(p.dstIdx * 4, p.dstIdx * 4 + 4));
    }
    quatMultiply(qInvSrc, qDstRef, bindTransfers, 0, 0, i * 4);
    quatNormalize(bindTransfers, bindTransfers, i * 4, i * 4);
  }

  // Hips / root translation scaling
  let rootPairIdx = orderedPairs.findIndex((p) => p.slot === 'hips');
  if (rootPairIdx < 0 && orderedPairs.length > 0) rootPairIdx = 0;
  const srcHipsIdx = rootPairIdx >= 0 ? orderedPairs[rootPairIdx].srcIdx : -1;
  const dstHipsIdx = rootPairIdx >= 0 ? orderedPairs[rootPairIdx].dstIdx : -1;
  const srcHipHeight = measureHipHeight(srcSkel, srcBind.worldPos, srcHipsIdx);
  const dstHipHeight = measureHipHeight(dstSkel, dstBind.worldPos, dstHipsIdx);
  const hipScale = opts.hipScale !== undefined && Number.isFinite(Number(opts.hipScale))
    ? Number(opts.hipScale)
    : (srcHipHeight > 1e-4 && dstHipHeight > 1e-4 ? dstHipHeight / srcHipHeight : 1.0);

  // Preallocated scratch buffers inside map so `retargetPose()` makes 0 heap allocations!
  const scratch = {
    srcWorldQuat: new Float32Array(srcSkel.jointCount * 4),
    dstWorldQuat: new Float32Array(dstSkel.jointCount * 4),
    dstLocalMat: new Float32Array(16),
    dstWorldMats: new Float32Array(dstSkel.jointCount * 16),
    invParentMat: new Float32Array(16),
    qTmpA: new Float32Array(4),
    qTmpB: new Float32Array(4),
    qAbove: new Float32Array(4),
    qInvParent: new Float32Array(4),
    dstMappedMask: new Uint8Array(dstSkel.jointCount),
    dstToPair: new Int32Array(dstSkel.jointCount).fill(-1),
  };
  for (let i = 0; i < pairCount; i++) {
    scratch.dstMappedMask[dstIndices[i]] = 1;
    scratch.dstToPair[dstIndices[i]] = i;
  }

  return {
    srcSkel,
    dstSkel,
    pairs: orderedPairs.map((p) => ({
      slot: p.slot,
      srcIndex: p.srcIdx,
      dstIndex: p.dstIdx,
      srcName: srcSkel.names[p.srcIdx],
      dstName: dstSkel.names[p.dstIdx],
    })),
    pairCount,
    srcIndices,
    dstIndices,
    bindTransfers,
    srcBindWorldPos: srcBind.worldPos,
    dstBindWorldPos: dstBind.worldPos,
    srcBindWorldQuat: srcBind.worldQuat,
    dstBindWorldQuat: dstBind.worldQuat,
    srcHipsIdx,
    dstHipsIdx,
    srcHipHeight,
    dstHipHeight,
    hipScale,
    scratch,
  };
}

/**
 * Live zero-allocation frame-by-frame pose transfer from `srcSkel` onto `dstSkel` using `retargetMap`.
 * Transfers exact world-space rotation deltas (handling T-pose <-> A-pose & missing intermediate bones)
 * plus hip-height-scaled root translation.
 */
export function retargetPose(srcSkel, dstSkel, retargetMap, opts = null) {
  const sc = retargetMap.scratch;
  const retargetRoot = opts?.retargetRoot !== false;
  const hipScale = opts?.hipScale !== undefined ? Number(opts.hipScale) : retargetMap.hipScale;

  // Ensure source world matrices reflect latest source local pose
  srcSkel.update(undefined, undefined, { preservePrev: true });

  // Extract current source world rotations (zero-alloc)
  const srcCount = srcSkel.jointCount;
  for (let i = 0; i < srcCount; i++) {
    mat4ToQuat(srcSkel.worldMatrices, sc.srcWorldQuat, i * 16, i * 4);
  }

  // Walk destination skeleton strictly in parent-first order so unmapped intermediate dst bones
  // propagate their bind local rotations seamlessly into mapped descendants!
  const dstCount = dstSkel.jointCount;
  const dstParents = dstSkel.parents;
  const dstOrder = dstSkel.order;
  const dstToPair = sc.dstToPair;
  const transfers = retargetMap.bindTransfers;
  const srcIndices = retargetMap.srcIndices;
  const qTmpA = sc.qTmpA;
  const qTmpB = sc.qTmpB;
  const qInvP = sc.qInvParent;

  for (let k = 0; k < dstCount; k++) {
    const di = dstOrder[k];
    const p = dstParents[di];
    const above = p < 0 ? (dstSkel.rootMatrix ?? dstSkel.importedParents?.[di] ?? null) : null;
    const pairIdx = dstToPair[di];
    const r4 = di * 4;
    const p3 = di * 3;
    const mOff = di * 16;

    if (pairIdx >= 0) {
      const si = srcIndices[pairIdx];
      // Q_dst_world = Q_src_world * (inv(Q_src_ref) * Q_dst_ref)
      quatMultiply(sc.srcWorldQuat, transfers, qTmpA, si * 4, pairIdx * 4, 0);
      quatNormalize(qTmpA, sc.dstWorldQuat, 0, r4);

      if (p >= 0) {
        quatConjugate(sc.dstWorldQuat, qInvP, p * 4, 0);
        quatMultiply(qInvP, sc.dstWorldQuat, qTmpB, 0, r4, 0);
        quatNormalize(qTmpB, qTmpB, 0, 0);
      } else if (above) {
        mat4ToQuat(above, sc.qAbove, 0, 0);
        quatConjugate(sc.qAbove, qInvP, 0, 0);
        quatMultiply(qInvP, sc.dstWorldQuat, qTmpB, 0, r4, 0);
        quatNormalize(qTmpB, qTmpB, 0, 0);
      } else {
        qTmpB[0] = sc.dstWorldQuat[r4];
        qTmpB[1] = sc.dstWorldQuat[r4 + 1];
        qTmpB[2] = sc.dstWorldQuat[r4 + 2];
        qTmpB[3] = sc.dstWorldQuat[r4 + 3];
      }
      // Hemisphere-align against current dst localRot to eliminate 360-degree sign flips
      const dot = qTmpB[0] * dstSkel.localRot[r4] + qTmpB[1] * dstSkel.localRot[r4 + 1]
        + qTmpB[2] * dstSkel.localRot[r4 + 2] + qTmpB[3] * dstSkel.localRot[r4 + 3];
      const sgn = dot < 0 ? -1 : 1;
      dstSkel.localRot[r4] = qTmpB[0] * sgn;
      dstSkel.localRot[r4 + 1] = qTmpB[1] * sgn;
      dstSkel.localRot[r4 + 2] = qTmpB[2] * sgn;
      dstSkel.localRot[r4 + 3] = qTmpB[3] * sgn;

      // Hip-height scaled root translation transfer
      if (retargetRoot && di === retargetMap.dstHipsIdx && retargetMap.srcHipsIdx >= 0) {
        const sH = retargetMap.srcHipsIdx;
        const smOff = sH * 16;
        const dx = (srcSkel.worldMatrices[smOff + 12] - retargetMap.srcBindWorldPos[sH * 3]) * hipScale;
        const dy = (srcSkel.worldMatrices[smOff + 13] - retargetMap.srcBindWorldPos[sH * 3 + 1]) * hipScale;
        const dz = (srcSkel.worldMatrices[smOff + 14] - retargetMap.srcBindWorldPos[sH * 3 + 2]) * hipScale;
        const wx = retargetMap.dstBindWorldPos[di * 3] + dx;
        const wy = retargetMap.dstBindWorldPos[di * 3 + 1] + dy;
        const wz = retargetMap.dstBindWorldPos[di * 3 + 2] + dz;
        const parentMat = p >= 0 ? sc.dstWorldMats.subarray(p * 16, p * 16 + 16) : above;
        if (parentMat) {
          mat4.invert(parentMat, sc.invParentMat);
          const im = sc.invParentMat;
          dstSkel.localPos[p3] = im[0] * wx + im[4] * wy + im[8] * wz + im[12];
          dstSkel.localPos[p3 + 1] = im[1] * wx + im[5] * wy + im[9] * wz + im[13];
          dstSkel.localPos[p3 + 2] = im[2] * wx + im[6] * wy + im[10] * wz + im[14];
        } else {
          dstSkel.localPos[p3] = wx;
          dstSkel.localPos[p3 + 1] = wy;
          dstSkel.localPos[p3 + 2] = wz;
        }
      }
      dstSkel.localDirty[di] = 1;
    } else {
      // Unmapped destination joint: preserve bind local pose & update world rotation for children
      if (p >= 0) {
        quatMultiply(sc.dstWorldQuat, dstSkel.localRot, qTmpA, p * 4, r4, 0);
        quatNormalize(qTmpA, sc.dstWorldQuat, 0, r4);
      } else if (above) {
        mat4ToQuat(above, sc.qAbove, 0, 0);
        quatMultiply(sc.qAbove, dstSkel.localRot, qTmpA, 0, r4, 0);
        quatNormalize(qTmpA, sc.dstWorldQuat, 0, r4);
      } else {
        sc.dstWorldQuat[r4] = dstSkel.localRot[r4];
        sc.dstWorldQuat[r4 + 1] = dstSkel.localRot[r4 + 1];
        sc.dstWorldQuat[r4 + 2] = dstSkel.localRot[r4 + 2];
        sc.dstWorldQuat[r4 + 3] = dstSkel.localRot[r4 + 3];
      }
    }

    // Keep dstWorldMats updated in parent-first order for hip parent inversion
    mat4.compose(dstSkel.localPos, dstSkel.localRot, dstSkel.localScale, sc.dstLocalMat, p3, r4, p3, 0);
    if (p >= 0) {
      mat4.multiply(sc.dstWorldMats, sc.dstLocalMat, sc.dstWorldMats, p * 16, 0, mOff);
    } else if (above) {
      mat4.multiply(above, sc.dstLocalMat, sc.dstWorldMats, 0, 0, mOff);
    } else {
      sc.dstWorldMats.set(sc.dstLocalMat, mOff);
    }
  }

  dstSkel.markJointDirty(null);
  dstSkel.update(undefined, undefined, { preservePrev: true });
  return dstSkel;
}

/**
 * Offline clip retargeting: bakes a source `AnimationClip` onto `retargetMap.dstSkel` with zero runtime
 * retarget overhead during playback. Preserves exact keyframe union (or uniform `opts.sampleRate`),
 * hemisphere-continuous quaternions, and hip-height-scaled root translation.
 */
export function retargetClip(clip, retargetMap, opts = {}) {
  if (!clip || !Array.isArray(clip.tracks)) {
    throw new TypeError('retargetClip(clip, retargetMap, opts): expected a Gelatin AnimationClip');
  }
  const { srcSkel, dstSkel, pairs, dstHipsIdx, srcHipsIdx } = retargetMap;
  const clipName = String(opts.name ?? clip.name ?? 'retargeted');
  const duration = Number(clip.duration ?? 0);

  // Collect sorted unique sample timestamps
  let times;
  if (opts.sampleRate && opts.sampleRate > 0 && duration > 0) {
    const dt = 1 / Number(opts.sampleRate);
    const count = Math.max(2, Math.ceil(duration * opts.sampleRate) + 1);
    times = new Float32Array(count);
    for (let i = 0; i < count; i++) times[i] = Math.min(duration, i * dt);
    times[count - 1] = duration;
  } else {
    const tSet = new Set();
    for (const tr of clip.tracks) {
      if (!tr.times) continue;
      for (let i = 0; i < tr.times.length; i++) tSet.add(Number(tr.times[i]));
    }
    if (tSet.size === 0) tSet.add(0);
    const sorted = [...tSet].sort((a, b) => a - b);
    times = Float32Array.from(sorted);
  }

  // Bind source clip tracks to source skeleton joint indices once
  const boundTracks = [];
  let hasRootTransTrack = false;
  for (const tr of clip.tracks) {
    if (tr.path !== 'rotation' && tr.path !== 'translation' && tr.path !== 'scale') continue;
    const ji = typeof tr.target === 'string'
      ? srcSkel.resolveJoint(tr.target)
      : (tr.targetNode !== undefined ? srcSkel.resolveNodeIndex(tr.targetNode) : srcSkel.resolveJoint(tr.target));
    if (ji < 0) continue;
    if (ji === srcHipsIdx && tr.path === 'translation') hasRootTransTrack = true;
    boundTracks.push({ track: tr, jointIdx: ji });
  }

  // Save current poses so baking does not permanently disturb caller's live skeletons
  const savedSrcPos = srcSkel.localPos.slice();
  const savedSrcRot = srcSkel.localRot.slice();
  const savedSrcScale = srcSkel.localScale.slice();
  const savedDstPos = dstSkel.localPos.slice();
  const savedDstRot = dstSkel.localRot.slice();
  const savedDstScale = dstSkel.localScale.slice();

  const frameCount = times.length;
  const rotTracksData = pairs.map(() => new Float32Array(frameCount * 4));
  const includeRootTrans = opts.retargetRoot !== false && dstHipsIdx >= 0 && (hasRootTransTrack || Boolean(opts.alwaysBakeRootTranslation));
  const rootTransData = includeRootTrans ? new Float32Array(frameCount * 3) : null;
  const sampleBuf = new Float32Array(4);

  try {
    dstSkel.resetToBindPose();
    for (let fi = 0; fi < frameCount; fi++) {
      const t = times[fi];
      srcSkel.resetToBindPose();
      for (let bi = 0; bi < boundTracks.length; bi++) {
        const { track, jointIdx } = boundTracks[bi];
        sampleTrack(track, t, sampleBuf, 0);
        if (track.path === 'rotation') {
          quatNormalize(sampleBuf, srcSkel.localRot, 0, jointIdx * 4);
        } else if (track.path === 'translation') {
          srcSkel.localPos[jointIdx * 3] = sampleBuf[0];
          srcSkel.localPos[jointIdx * 3 + 1] = sampleBuf[1];
          srcSkel.localPos[jointIdx * 3 + 2] = sampleBuf[2];
        } else if (track.path === 'scale') {
          srcSkel.localScale[jointIdx * 3] = sampleBuf[0];
          srcSkel.localScale[jointIdx * 3 + 1] = sampleBuf[1];
          srcSkel.localScale[jointIdx * 3 + 2] = sampleBuf[2];
        }
        srcSkel.localDirty[jointIdx] = 1;
      }

      retargetPose(srcSkel, dstSkel, retargetMap, opts);

      for (let pi = 0; pi < pairs.length; pi++) {
        const di = pairs[pi].dstIndex;
        const dstArr = rotTracksData[pi];
        const f4 = fi * 4;
        let qx = dstSkel.localRot[di * 4];
        let qy = dstSkel.localRot[di * 4 + 1];
        let qz = dstSkel.localRot[di * 4 + 2];
        let qw = dstSkel.localRot[di * 4 + 3];
        if (fi > 0) {
          const p4 = (fi - 1) * 4;
          const dot = qx * dstArr[p4] + qy * dstArr[p4 + 1] + qz * dstArr[p4 + 2] + qw * dstArr[p4 + 3];
          if (dot < 0) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
        }
        dstArr[f4] = qx; dstArr[f4 + 1] = qy; dstArr[f4 + 2] = qz; dstArr[f4 + 3] = qw;
      }

      if (rootTransData) {
        const f3 = fi * 3;
        rootTransData[f3] = dstSkel.localPos[dstHipsIdx * 3];
        rootTransData[f3 + 1] = dstSkel.localPos[dstHipsIdx * 3 + 1];
        rootTransData[f3 + 2] = dstSkel.localPos[dstHipsIdx * 3 + 2];
      }
    }
  } finally {
    srcSkel.localPos.set(savedSrcPos);
    srcSkel.localRot.set(savedSrcRot);
    srcSkel.localScale.set(savedSrcScale);
    srcSkel.markJointDirty(null);
    srcSkel.update(undefined, undefined, { preservePrev: true });

    dstSkel.localPos.set(savedDstPos);
    dstSkel.localRot.set(savedDstRot);
    dstSkel.localScale.set(savedDstScale);
    dstSkel.markJointDirty(null);
    dstSkel.update(undefined, undefined, { preservePrev: true });
  }

  const outTracks = [];
  if (rootTransData) {
    outTracks.push({
      target: dstSkel.names[dstHipsIdx],
      path: 'translation',
      interpolation: 'LINEAR',
      times: Float32Array.from(times),
      values: rootTransData,
    });
  }
  for (let pi = 0; pi < pairs.length; pi++) {
    outTracks.push({
      target: pairs[pi].dstName,
      path: 'rotation',
      interpolation: 'LINEAR',
      times: Float32Array.from(times),
      values: rotTracksData[pi],
    });
  }

  return createAnimationClip(clipName, outTracks);
}
