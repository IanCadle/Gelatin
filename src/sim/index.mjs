// @gelatin/engine/sim: rays and shape checks against solid bodies, a walking character, triggers, optional Rapier physics,
// a fixed-step loop, input, and replays. Nothing here needs another package; Rapier is passed in by the caller.
// Metres, Y up, right-handed. Quaternions are [x, y, z, w].
export { SIM_SCHEMA } from './snapshot.mjs';
export { BODY_TYPES, SHAPE_TYPES } from './bodies.mjs';
export { buildTrimeshBVH, raycast, sphereCast } from './bvh.mjs';
export { createHeightfieldCollider } from './heightfield.mjs';
export { createSpatialWorld } from './spatial-world.mjs';
export { createRapierPhysicsWorld, createPhysicsWorld } from './rapier-world.mjs';
export { createCharacterController } from './character.mjs';
export { FixedTimestepLoop, createFixedLoop, createReplayRecorder, createSeededRng } from './loop.mjs';
export { createInputManager } from './input.mjs';
