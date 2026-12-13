// @gelatin/engine/gltf: read and write glTF 2.0 / GLB, with KTX2 textures and meshopt compression. No dependencies.
export {
  COMPONENT_BYTE_SIZES, COMPONENT_TYPES, GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC, GLB_VERSION, PRIMITIVE_MODES, TYPE_COMPONENTS,
} from './read.mjs';
export { SUPPORTED_EXTENSIONS, loadGLB, loadGLTF, parseGLB, parseGLTF } from './import.mjs';
export { exportGLB } from './export.mjs';
export * from './ktx2.mjs';
export * from './meshopt.mjs';
