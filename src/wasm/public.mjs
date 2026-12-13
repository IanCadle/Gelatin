// What @gelatin/engine/wasm offers. index.mjs has more, for the other modules and the tests.
export {
  loadAllWasm, loadTerrainWasm, loadSolidWasm, loadSpatialWasm, isWasmLoaded, setWasmBaseUrl, erodeHeightfieldWasm, poissonScatterWasm,
  buildSdfMeshWasm,
} from './index.mjs';
