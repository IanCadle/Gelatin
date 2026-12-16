// @gelatin/engine/anim/graph — Hierarchical Animation State Machine, 1D/2D Blend Trees & Cross-Skeleton Retargeting (`B8.3`)
// Tree-shakeable subpath (`0 B` added to `@gelatin/engine/anim` 28 KB budget!).

export {
  evaluateBlend1D,
  evaluateBlend2D,
  createAnimationStateMachine,
} from './state-machine.mjs';

export {
  HUMANOID_SLOTS,
  HUMANOID_ALIASES,
  normalizeBoneName,
  matchHumanoidBone,
  createRetargetMap,
  retargetPose,
  retargetClip,
} from './retarget.mjs';
