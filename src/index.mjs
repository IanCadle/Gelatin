// @gelatin/engine v4.0 — AI-native programmable WebGPU/WASM 3D engine.
// Zero runtime dependencies, zero COOP/COEP headers, tree-shakable subpath exports.

export * from './core/index.mjs';
export {
  field, compileField, defineMaterial, compileSdfCpu,
  float, vec2, vec3 as fvec3, vec4 as fvec4, color, tag,
  pos, position, normal, uv, time, curvature, cavity, thickness,
  noise3D, noise, fbm, ridged, voronoi, checker,
  sdfSphere, sdfBox, sdfCylinder, sdfTorus, sdfCapsule,
  smoothUnion, smoothSubtract, smoothIntersect, repeat,
} from './field/index.mjs';
export { geom } from './geom/index.mjs';
export {
  bevelBox, sphere, cylinder, torus, plane, raw,
  lathe, extrude2D, loftSpline, tubeSpline, involuteGear,
  sdfMesh, tree3D, grassClump, terrainMesh, text3D,
  computeNormals, computeSurfaceDerivatives, mergeMeshes, transformMesh,
} from './geom/index.mjs';
export {
  constrain, solveConstraints, checkReachability,
  computeGearRatioAngle, computeTangentGearPose, getGearMeta,
  computeNodeOBB, testObbOverlap, testObbPinClearance,
} from './constraints/index.mjs';
export {
  IR_SCHEMA, createIR, hashIR, evaluateIR,
  planPatch, applyPatch, undoPatch,
  extractAnchors, saveEntityAnchor, restoreEntityAnchor,
} from './ir/index.mjs';
export {
  mountViewer, defineGelatinElement,
  renderSoftware, analyzeCoverage, encodePNG,
  OrbitCameraController, WebGl2FallbackRenderer,
} from './viewer/index.mjs';
export {
  loadTerrainWasm, loadSolidWasm, loadSpatialWasm, loadAllWasm,
  erodeHeightfieldWasm, buildInvoluteGearWasm, buildSdfMeshWasm,
  poissonScatterWasm, checkOverlapsWasm, capsuleSweepHeightfieldWasm,
  selectExecutionBackend, setWasmBaseUrl, isWasmLoaded,
} from './wasm/index.mjs';
export { sampleOceanHeight, sampleOceanState, AOV_MODES, ENVIRONMENT_PRESETS } from './gpu/index.mjs';

import { mat4, stablePickId, sourceTag } from './core/index.mjs';

// Convenience declarative scene builder keeping core zero-preset and composable
export function createScene(environment = {}) {
  const objects = [];
  const materials = [];
  const scatterLayers = [];
  const lights = [];
  const matIndexById = new Map();

  function addMaterial(matDesc) {
    const id = matDesc.id ?? `mat_${materials.length}`;
    if (matIndexById.has(id)) return matIndexById.get(id);
    const idx = materials.length;
    materials.push({ ...matDesc, id });
    matIndexById.set(id, idx);
    return idx;
  }

  function add(id, mesh, material, opts = {}) {
    const materialIndex = typeof material === 'number' ? material : addMaterial(material);
    const transform = {
      pos: opts.pos ?? [0, 0, 0],
      rot: opts.rot ?? [0, 0, 0],
      scale: opts.scale ?? [1, 1, 1],
      quat: opts.quat ?? null,
    };
    const matrix = opts.matrix ?? mat4.fromTRS(transform.pos, transform.rot, transform.scale, transform.quat);
    const matObj = materials[materialIndex] ?? {};
    const inferredLayer = opts.layer
      ?? (matObj.kind === 'water' ? 'water'
      : (matObj.kind === 'glass' || (matObj.transmission ?? 0) > 0.05) ? 'glass'
      : (matObj.alphaCutout ?? 0) > 0 ? 'cutout'
      : matObj.transparent ? 'wboit' : 'opaque');

    const entry = {
      id,
      pickId: opts.pickId ?? stablePickId(id),
      mesh,
      material: matObj,
      materialIndex,
      transform,
      matrix,
      layer: inferredLayer,
      castShadow: opts.castShadow ?? (inferredLayer !== 'water' && inferredLayer !== 'wboit'),
      receiveShadow: opts.receiveShadow ?? true,
      visible: opts.visible ?? true,
      sourceTag: opts.sourceTag ?? sourceTag(id, { kind: 'mesh' }),
    };
    objects.push(entry);
    return entry;
  }

  function addScatter(id, mesh, material, compact32Buffer, count, opts = {}) {
    const materialIndex = typeof material === 'number' ? material : addMaterial(material);
    const entry = {
      id,
      pickId: opts.pickId ?? stablePickId(id),
      mesh,
      materialIndex,
      material: materials[materialIndex],
      compact32: compact32Buffer,
      records: compact32Buffer,
      buffer: compact32Buffer,
      count,
      boundsRadius: opts.boundsRadius ?? (mesh.bounds?.radius ?? 1.0),
      maxDistance: opts.maxDistance ?? 220,
      castShadow: opts.castShadow ?? true,
      alphaCutout: opts.alphaCutout ?? (materials[materialIndex]?.alphaCutout ?? 0),
    };
    scatterLayers.push(entry);
    return entry;
  }

  function addLight(light) {
    lights.push(light);
    return lights.length - 1;
  }

  return {
    environment,
    objects,
    materials,
    scatterLayers,
    lights,
    addMaterial,
    add,
    addScatter,
    addLight,
  };
}
