// @gelatin/engine/sim: rays and shape checks against solid bodies, a walking character, triggers, optional Rapier physics,
// a fixed-step loop, 3D walkability verification, and input. Nothing here needs another package; Rapier is passed in by the caller.
// Metres, Y up, right-handed. Quaternions are [x, y, z, w].
export { buildTrimeshBVH, closestPoint, raycast, refitTrimeshBVH, sphereCast, walkBVH } from './bvh.mjs';
export { createHeightfieldCollider } from './heightfield.mjs';
export { createSpatialWorld } from './spatial-world.mjs';
export { createPhysicsWorld } from './rapier-world.mjs';
export { createCharacterController } from './character.mjs';
export { createFixedLoop } from './loop.mjs';
export { createInputManager } from './input.mjs';
export { verifyWalkability } from './walkability.mjs';
export { drapeCloth, dropToRest } from './xpbd.mjs';
