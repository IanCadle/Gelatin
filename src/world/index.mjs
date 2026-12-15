// @gelatin/engine/world — Huge Worlds v1.4 subpath (lazy-imported so root & GPU bundles stay lean).
// Exports floating-origin Float64 coordinates, procedural chunk streaming, Virtual Shadow Maps,
// Runtime Virtual Texturing, orbital Hillaire planetary atmosphere, cascaded DDGI global illumination,
// hybrid compute software rasterization, and out-of-core Cluster-LOD DAG page streaming.

export {
  DEFAULT_WORLD_RINGS,
  chunkKey,
  parseChunkKey,
  computeChunkBounds64,
  WorldStreamer,
  createWorldStreamer,
} from './streamer.mjs';

export {
  FloatingOrigin64,
  createFloatingOrigin,
  PhysicsSector64,
  createPhysicsSector,
  SpatialAudioOrigin64,
  createSpatialAudioOrigin,
} from '../core/floating-origin.mjs';

export {
  VsmPagePool,
  VirtualShadowMapSystem,
  computeVsmClipmapLevels,
} from '../gpu/vsm.mjs';

export {
  RuntimeVirtualTextureSystem,
  createRuntimeVirtualTextureSystem,
  buildRvtBakeWgsl,
} from '../gpu/rvt.mjs';

export {
  PLANET_ATMO_DEFAULTS,
  computeOrbitalPlanetFrame,
  PlanetaryAtmosphereSystem,
  createPlanetaryAtmosphereSystem,
} from '../gpu/planet-atmo.mjs';

export {
  CascadedDdgiSystem,
} from '../gpu/ddgi-cascade.mjs';

export {
  SwVisRasterizer,
  resolveSwPixelThreshold,
} from '../meshlet/sw-raster.mjs';

export {
  DualSlabAllocator,
  OutOfCoreDagStreamer,
  evaluateCrackFreeDagCutCpu,
} from '../meshlet/dag-streamer.mjs';
