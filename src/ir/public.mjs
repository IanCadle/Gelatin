// What @gelatin/engine/ir offers. index.mjs has more, for the other modules and the tests.
export {
  createIR, hashIR, evaluateIR, planPatch, applyPatch, undoPatch, saveEntityAnchor, restoreEntityAnchor, materializeIRToScene,
  registerGenerator, unregisterGenerator, hasGenerator,
} from './index.mjs';
