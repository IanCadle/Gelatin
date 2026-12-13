// @gelatin/engine/agent/port-three — Deterministic Three.js / R3F Static Pre-Analyzer.
// Zero external parser dependencies: scans JS/TS/HTML (<script>) source and emits an honest
// PortContract v1 JSON report with preserved/lossy/unsupported/unknown APIs, exact conversion
// hints, and measured Brotli bundle & draw-call estimates.

import { srgbToLinear } from '../field/index.mjs';
import { MAX_CLUSTER_LIGHTS } from '../gpu/index.mjs';

export const PORT_CONTRACT_SCHEMA = 'gelatin.port-contract.v1';

// Measured Brotli (q11) bundle baselines matching README.md / scripts/build-bundle.mjs
const MEASURED_BUNDLE_KB_BR = Object.freeze({
  threeCore: 151.9,
  gelatinViewer: 103.8,
  gelatinWebGpuCore: 66.9,
  gelatinGltf: 34.3,
  gelatinAnim: 12.7,
  gelatinFx: 11.7,
  gelatinSim: 18.0,
});

// ============================================================================
// API Migration Catalog (Preserved / Lossy / Unsupported)
// ============================================================================
const PRESERVED_CATALOG = [
  { api: 'BufferGeometry', symbols: ['BufferGeometry'], re: /\bBufferGeometry\b/g, target: 'geom.raw({ positions, normals, uvs, indices })' },
  { api: 'BoxGeometry', symbols: ['BoxGeometry'], re: /\bBoxGeometry\b/g, target: 'geom.bevelBox(w, h, d, bevel, bevelSegs)' },
  { api: 'SphereGeometry', symbols: ['SphereGeometry'], re: /\bSphereGeometry\b/g, target: 'geom.sphere(r, widthSegs, heightSegs)' },
  { api: 'CylinderGeometry', symbols: ['CylinderGeometry'], re: /\bCylinderGeometry\b/g, target: 'geom.cylinder(rTop, rBot, h, segs, bevel)' },
  { api: 'ConeGeometry', symbols: ['ConeGeometry'], re: /\bConeGeometry\b/g, target: 'geom.cylinder(0, radius, height, segs)' },
  { api: 'LatheGeometry', symbols: ['LatheGeometry'], re: /\bLatheGeometry\b/g, target: 'geom.lathe(profile2D, segs)' },
  { api: 'ExtrudeGeometry', symbols: ['ExtrudeGeometry'], re: /\bExtrudeGeometry\b/g, target: 'geom.extrude2D(points2D, depth, opts)' },
  { api: 'TubeGeometry', symbols: ['TubeGeometry'], re: /\bTubeGeometry\b/g, target: 'geom.tubeSpline(pathPoints3D, radius, opts)' },
  { api: 'InstancedMesh', symbols: ['InstancedMesh'], re: /\bInstancedMesh\b/g, target: 'packCompactScatter(records) (32B GPU indirect)' },
  { api: 'BatchedMesh', symbols: ['BatchedMesh'], re: /\bBatchedMesh\b/g, target: 'packSceneV2(objects) (64B SoA mega-buffer indirect)' },
  { api: 'MeshStandardMaterial', symbols: ['MeshStandardMaterial'], re: /\bMeshStandardMaterial\b/g, target: 'defineMaterial(...) or PBR MaterialDesc' },
  { api: 'MeshPhysicalMaterial', symbols: ['MeshPhysicalMaterial'], re: /\bMeshPhysicalMaterial\b/g, target: 'defineMaterial(...) + layer:"glass" / ior / clearcoat' },
  { api: 'MeshBasicMaterial', symbols: ['MeshBasicMaterial'], re: /\bMeshBasicMaterial\b/g, target: 'MaterialDesc with emissive / roughness: 1' },
  { api: 'MeshLambertMaterial', symbols: ['MeshLambertMaterial'], re: /\bMeshLambertMaterial\b/g, target: 'MaterialDesc { roughness: 0.9, metallic: 0 }' },
  { api: 'MeshPhongMaterial', symbols: ['MeshPhongMaterial'], re: /\bMeshPhongMaterial\b/g, target: 'MaterialDesc { roughness: 0.3, metallic: 0 }' },
  { api: 'OrbitControls', symbols: ['OrbitControls'], re: /\bOrbitControls\b/g, target: 'mountViewer() built-in OrbitCameraController' },
  { api: 'PerspectiveCamera', symbols: ['PerspectiveCamera'], re: /\bPerspectiveCamera\b/g, target: 'mountViewer({ camera }) / OrbitCameraController' },
  { api: 'WebGLRenderer', symbols: ['WebGLRenderer'], re: /\bWebGLRenderer\b/g, target: 'mountViewer() (WebGPU -> WebGL 2 -> Software)' },
  { api: 'WebGPURenderer', symbols: ['WebGPURenderer'], re: /\bWebGPURenderer\b/g, target: 'mountViewer() / WebGpuCinemaRenderer (0 optional features)' },
  { api: 'Raycaster', symbols: ['Raycaster'], re: /\bRaycaster\b/g, target: 'viewer.pickAt(x, y) GPU/Software stablePickId picking' },
  { api: 'DirectionalLight', symbols: ['DirectionalLight'], re: /\bDirectionalLight\b/g, target: 'environment: { sunElevation, sunAzimuth, sunColor, sunIntensity }' },
  { api: 'HemisphereLight', symbols: ['HemisphereLight'], re: /\bHemisphereLight\b/g, target: 'environment: { skyZenith, skyHorizon, groundColor }' },
  { api: 'AmbientLight', symbols: ['AmbientLight'], re: /\bAmbientLight\b/g, target: 'environment: { ambientIntensity }' },
  { api: 'PointLight', symbols: ['PointLight'], re: /\bPointLight\b/g, target: `scene.lights (up to ${MAX_CLUSTER_LIGHTS} dynamic clustered punctual lights)` },
  { api: 'SpotLight', symbols: ['SpotLight'], re: /\bSpotLight\b/g, target: `scene.lights (up to ${MAX_CLUSTER_LIGHTS} clustered lights) / studio softboxes` },
  { api: 'Fog', symbols: ['Fog', 'FogExp2'], re: /\bFog(?:Exp2)?\b/g, target: 'environment: { fogDensity, fogHeightFalloff, skyHorizon }' },
  { api: 'useFrame', symbols: ['useFrame'], re: /\buseFrame\b/g, target: 'mountViewer(..., { onTick(dt, elapsed, handle) })' },
  { api: 'TextGeometry / FontLoader', symbols: ['TextGeometry', 'FontLoader'], re: /\b(?:TextGeometry|FontLoader)\b/g, target: 'geom.text3D(text, { size, depth, bevel, align }) (built-in watertight 3D vector typography)' },
  { api: 'GLTFLoader / useGLTF', symbols: ['GLTFLoader', 'useGLTF'], re: /\b(?:GLTFLoader|useGLTF)\b/g, target: 'loadGLB(buf) / parseGLTF(json, bins) / exportGLB(scene) (@gelatin/engine/gltf)' },
  { api: 'SkinnedMesh / AnimationMixer', symbols: ['SkinnedMesh', 'Skeleton', 'Bone', 'AnimationMixer', 'morphTargetInfluences'], re: /\b(?:SkinnedMesh|Skeleton|Bone|AnimationMixer|morphTargetInfluences)\b/g, target: 'createSkeleton / createAnimationClip / createAnimationMixer + GPU skinning (@gelatin/engine/anim)' },
  { api: 'PositionalAudio / AudioListener', symbols: ['AudioListener', 'PositionalAudio', 'AudioLoader'], re: /\b(?:AudioListener|PositionalAudio|AudioLoader)\b/g, target: 'createSpatialAudio(opts) 3D HRTF PannerNode manager (@gelatin/engine/fx)' },
  { api: 'Canvas (R3F)', symbols: ['Canvas'], re: /<Canvas\b/g, target: '<gelatin-viewer> custom element or mountViewer(el, scene)' },
];

const LOSSY_CATALOG = [
  {
    api: 'PlaneGeometry',
    symbols: ['PlaneGeometry'],
    re: /\bPlaneGeometry\b/g,
    target: 'geom.plane(w, d, segX, segZ) with rot: [Math.PI / 2, 0, 0] for XY walls',
    note: 'Axis orientation differs: Three.js PlaneGeometry lies in the XY plane (+Z normal), while Gelatin geom.plane() lies in the XZ plane (+Y normal). Rotate X by +PI/2 for vertical walls/billboards.',
  },
  {
    api: 'TorusGeometry',
    symbols: ['TorusGeometry'],
    re: /\bTorusGeometry\b/g,
    target: 'geom.torus(majorR, minorR, majorSegs, minorSegs) with rot: [Math.PI / 2, 0, 0] for XY rings',
    note: 'Axis orientation differs: Three.js TorusGeometry lies in the XY plane (Z axis), while Gelatin geom.torus() lies in the XZ plane (Y axis). Rotate X by +PI/2 to match Three.js orientation.',
  },
  {
    api: 'ShapeGeometry',
    symbols: ['ShapeGeometry'],
    re: /\bShapeGeometry\b/g,
    target: 'geom.extrude2D(points2D, depth) or geom.triangulatePolygon2D(outer, holes)',
    note: 'Convert THREE.Shape / Path contours to 2D point loops and build via geom.extrude2D() or geom.triangulatePolygon2D().',
  },
  {
    api: 'EffectComposer',
    symbols: ['EffectComposer', 'UnrealBloomPass', 'RenderPass', 'OutputPass', 'SSAOPass', 'SMAAPass', 'Bloom'],
    re: /\b(?:EffectComposer|UnrealBloomPass|RenderPass|OutputPass|SSAOPass|SMAAPass|Bloom)\b/g,
    target: 'Built-in Reversed-Z HDR + 3-level Dual-Kawase Bloom + AgX composite',
    note: 'Remove EffectComposer pass graph; tune environment.{bloomStrength, bloomThreshold, exposure} or add custom addRenderPass().',
  },
  {
    api: 'onBeforeCompile',
    symbols: ['onBeforeCompile'],
    re: /\bonBeforeCompile\b/g,
    target: 'defineMaterial(({ pos, normal, curvature, cavity, fbm }) => ...)',
    note: 'Shader string patching is replaced by typed triple-target field graphs (WGSL + GLSL 300 es + CPU JS).',
  },
  {
    api: 'three/tsl',
    symbols: ['MeshStandardNodeMaterial', 'MeshPhysicalNodeMaterial', 'tslFn', 'positionLocal', 'normalWorld'],
    re: /\b(?:Mesh(?:Standard|Physical)NodeMaterial|tslFn|positionLocal|normalWorld|uniform\s*\()/g,
    matchImports: ['three/tsl', 'three/webgpu'],
    target: 'defineMaterial() / compileField() unified GPU+CPU AST',
    note: 'TSL node graphs port cleanly to Gelatin field expressions with automatic static hoisting and 1:1 CPU evaluation.',
  },
  {
    api: 'ShaderMaterial',
    symbols: ['ShaderMaterial', 'RawShaderMaterial'],
    re: /\b(?:Raw)?ShaderMaterial\b/g,
    target: 'defineMaterial() or renderer.addRenderPass({ id, wgsl, ... })',
    note: 'GLSL-only custom shaders need porting to unified field expressions or baseline WGSL custom render passes.',
  },
  {
    api: 'PMREMGenerator / RGBELoader',
    symbols: ['PMREMGenerator', 'RGBELoader', 'EXRLoader'],
    re: /\b(?:PMREMGenerator|RGBELoader|EXRLoader)\b/g,
    target: 'viewer.setHDRI(urlOrHdrBuffer) / setEnvironment({ hdri }) GPU Compute PMREM + Diffuse Irradiance IBL',
    note: 'Radiance .hdr (RGBE RLE) files and float equirectangular HDRIs bake directly on WebGPU compute into 6-mip GGX specular + irradiance IBL, alongside zero-byte procedural presets.',
  },
  {
    api: 'KTX2Loader / MeshoptDecoder',
    symbols: ['KTX2Loader', 'MeshoptDecoder'],
    re: /\b(?:KTX2Loader|MeshoptDecoder)\b/g,
    target: 'Built-in @gelatin/engine/gltf (EXT_meshopt_compression, KHR_mesh_quantization, KHR_texture_basisu / KTX2)',
    note: 'Gelatin 4 decodes meshopt vertex/index buffers, quantized attributes, and KTX2 containers natively with zero external WASM dependencies (pass optional ktx2Transcoder for BasisLZ/UASTC).',
  },
  {
    api: 'TextureLoader / CanvasTexture',
    symbols: ['TextureLoader', 'CanvasTexture', 'DataTexture'],
    re: /\b(?:TextureLoader|CanvasTexture|DataTexture)\b/g,
    target: 'material.{baseColorTexture, normalTexture, metallicRoughnessTexture} or defineMaterial() GPU Texture2DArray',
    note: 'External bitmaps, glTF/KTX2 textures, and procedural field expressions bind directly into GPU Texture2DArray slices.',
  },
  {
    api: 'Manual position.set / coordinates',
    symbols: [],
    re: /\.position\.set\s*\(|\.position\.[xyz]\s*=/g,
    target: 'constrain.ground() / constrain.on() / constrain.against() / constrain.span()',
    note: 'Hardcoded world positions drift during edits; migrate spatial relations to declarative constraints + 4-layer IR.',
  },
  {
    api: 'Water / Ocean addon',
    symbols: ['Water', 'Water2', 'Ocean'],
    re: /\b(?:Water|Water2|Ocean)\b/g,
    target: 'Built-in Gerstner ocean layer:"water" + sampleOceanHeight(x, z, t)',
    note: 'Use layer:"water" on a plane mesh; Gelatin 4 provides synchronized GPU wave shading and CPU buoyancy sampling.',
  },
  {
    api: 'RapierPhysics / Physics addon',
    symbols: ['RapierPhysics', 'AmmoPhysics', 'JoltPhysics'],
    re: /\b(?:RapierPhysics|AmmoPhysics|JoltPhysics)\b/g,
    target: 'createPhysicsWorld({ rapier }) or createSpatialWorld() (@gelatin/engine/sim)',
    note: 'Port Three rigid-body physics to createPhysicsWorld({ rapier: RAPIER }) (@dimforge/rapier3d-compat), or use zero-dep createSpatialWorld() for raycast/sphereCast/BVH/character sweep.',
  },
];

const UNSUPPORTED_CATALOG = [
  {
    api: 'WebXR / VRButton',
    symbols: ['WebXRManager', 'VRButton', 'ARButton'],
    re: /\b(?:WebXRManager|VRButton|ARButton|renderer\.xr)\b/g,
    workaround: 'No built-in WebXR session manager; bind navigator.xr directly and submit stereo views via renderer.render(camera, time, { viewport, targetTexture }).',
  },
  {
    api: 'OrthographicCamera',
    symbols: ['OrthographicCamera'],
    re: /\bOrthographicCamera\b/g,
    workaround: 'Gelatin 4 built-in OrbitCameraController is perspective-only; emulate ortho with narrow fovDeg at large distance or supply a custom orthographic projection matrix in a custom pass.',
  },
  {
    api: 'Sprite / SpriteMaterial',
    symbols: ['Sprite', 'SpriteMaterial'],
    re: /\b(?:Sprite|SpriteMaterial)\b/g,
    workaround: 'No built-in Sprite primitive; use camera-facing billboard quads via addRenderPass() or createParticleSystem() (@gelatin/engine/fx).',
  },
  {
    api: 'Points / PointsMaterial',
    symbols: ['Points', 'PointsMaterial'],
    re: /\b(?:Points|PointsMaterial)\b/g,
    workaround: 'No built-in point-cloud primitive; use createParticleSystem() (@gelatin/engine/fx) or a custom GPU billboard addRenderPass().',
  },
  {
    api: 'Line / LineSegments / Line2',
    symbols: ['Line', 'LineSegments', 'LineLoop', 'Line2', 'LineBasicMaterial', 'LineDashedMaterial', 'LineMaterial', 'LineGeometry', 'LineSegments2', 'LineSegmentsGeometry', 'EdgesGeometry', 'WireframeGeometry'],
    re: /\b(?:Line|LineSegments|LineLoop|Line2|LineSegments2|LineBasicMaterial|LineDashedMaterial|LineMaterial|LineGeometry|LineSegmentsGeometry|EdgesGeometry|WireframeGeometry)\b/g,
    workaround: 'Gelatin 4 renders triangle meshes; replace thin lines with geom.tubeSpline() ribbons or a custom WGSL line-list addRenderPass().',
  },
  {
    api: 'RectAreaLight',
    symbols: ['RectAreaLight', 'RectAreaLightUniformsLib', 'RectAreaLightHelper'],
    re: /\b(?:RectAreaLight|RectAreaLightUniformsLib|RectAreaLightHelper)\b/g,
    workaround: 'No LTC RectAreaLight pass; approximate with environment.softboxes in studio mode or emissive meshes + clustered point/spot lights.',
  },
  {
    api: 'VideoTexture',
    symbols: ['VideoTexture'],
    re: /\bVideoTexture\b/g,
    workaround: 'No built-in VideoTexture wrapper; stream video frames via WebGPU copyExternalImageToTexture in a custom render pass.',
  },
  {
    api: 'WebGLRenderTarget / CubeCamera / Reflector',
    symbols: ['WebGLRenderTarget', 'WebGLCubeRenderTarget', 'CubeCamera', 'Reflector', 'Refractor'],
    re: /\b(?:WebGLRenderTarget|WebGLCubeRenderTarget|CubeCamera|Reflector|Refractor)\b/g,
    workaround: 'Use built-in setSSR(true) for screen-space reflections, setHDRI() for IBL, or addRenderPass() / addComputePass() for custom offscreen targets.',
  },
  {
    api: 'MeshToonMaterial / OutlineEffect',
    symbols: ['MeshToonMaterial', 'OutlineEffect'],
    re: /\b(?:MeshToonMaterial|OutlineEffect)\b/g,
    workaround: 'No built-in toon/outline post effect; author stepped shading via defineMaterial() and inverted-hull or edge-detect addRenderPass().',
  },
  {
    api: 'DecalGeometry',
    symbols: ['DecalGeometry'],
    re: /\bDecalGeometry\b/g,
    workaround: 'No built-in decal projector; blend decal masks inside defineMaterial() or clip triangles into a geom.raw() overlay mesh.',
  },
  {
    api: 'TransformControls',
    symbols: ['TransformControls'],
    re: /\bTransformControls\b/g,
    workaround: 'No built-in 3D gizmo; build handle meshes + viewer.pickAt() + viewer.updateTransform().',
  },
  {
    api: 'Clipping Planes',
    symbols: ['clippingPlanes', 'localClippingEnabled'],
    re: /\b(?:clippingPlanes|localClippingEnabled)\b/g,
    workaround: 'Arbitrary clipping planes are not built into the default PBR pipeline; discard fragments in a custom WGSL addRenderPass() or SDF clip.',
  },
  {
    api: 'Stencil Buffer Operations',
    symbols: ['stencilWrite', 'stencilFunc', 'stencilRef', 'stencilZPass', 'stencilFail'],
    re: /\b(?:stencilWrite|stencilFunc|stencilRef|stencilZPass|stencilFail)\b/g,
    workaround: 'Default render graph uses depth-only Reversed-Z; implement stencil masking in a custom addRenderPass() pipeline.',
  },
  {
    api: 'DRACOLoader',
    symbols: ['DRACOLoader'],
    re: /\bDRACOLoader\b/g,
    workaround: 'Pass { dracoDecoder } to loadGLB() or re-compress with gltfpack (EXT_meshopt_compression + KHR_mesh_quantization, natively supported with zero deps).',
  },
  {
    api: 'Non-glTF Format Loaders (FBX/OBJ/PLY/STL/USDZ/SVG)',
    symbols: ['FBXLoader', 'OBJLoader', 'MTLLoader', 'USDZLoader', 'STLLoader', 'PLYLoader', 'ColladaLoader', 'SVGLoader', 'PCDLoader', 'TDSLoader', 'VTKLoader', 'PDBLoader', 'LDrawLoader'],
    re: /\b(?:FBXLoader|OBJLoader|MTLLoader|USDZLoader|STLLoader|PLYLoader|ColladaLoader|SVGLoader|PCDLoader|TDSLoader|VTKLoader|PDBLoader|LDrawLoader)\b/g,
    workaround: 'Convert legacy/CAD formats offline to standard GLB 2.0 and load via loadGLB() from @gelatin/engine/gltf.',
  },
  {
    api: 'CSS2DRenderer / CSS3DRenderer',
    symbols: ['CSS2DRenderer', 'CSS3DRenderer', 'CSS2DObject', 'CSS3DObject'],
    workaround: 'Project 3D anchors via camera.viewProjGL to HTML overlay pins outside the canvas.',
    re: /\b(?:CSS2DRenderer|CSS3DRenderer|CSS2DObject|CSS3DObject)\b/g,
  },
];

// Build fast lookup of every symbol explicitly covered by our catalogs
const CATALOGED_SYMBOLS = new Set();
for (const list of [PRESERVED_CATALOG, LOSSY_CATALOG, UNSUPPORTED_CATALOG]) {
  for (const item of list) {
    for (const sym of item.symbols || []) CATALOGED_SYMBOLS.add(sym);
  }
}

// Standard JS/DOM built-ins & basic Three.js math/scene containers that do not represent unported renderer features
const IGNORED_BUILTIN_SYMBOLS = new Set([
  // JS / Web built-ins
  'Object', 'Array', 'Map', 'Set', 'WeakMap', 'WeakSet', 'Promise', 'Date', 'RegExp',
  'Error', 'TypeError', 'RangeError', 'SyntaxError', 'ReferenceError', 'URL', 'URLSearchParams',
  'Image', 'ImageData', 'Audio', 'AudioContext', 'AudioBuffer', 'Event', 'CustomEvent',
  'ResizeObserver', 'IntersectionObserver', 'MutationObserver', 'AbortController',
  'TextEncoder', 'TextDecoder', 'Blob', 'File', 'FileReader', 'FormData', 'Headers',
  'Request', 'Response', 'WebSocket', 'Worker', 'XMLHttpRequest', 'DOMParser',
  'Float32Array', 'Float64Array', 'Int8Array', 'Int16Array', 'Int32Array',
  'Uint8Array', 'Uint8ClampedArray', 'Uint16Array', 'Uint32Array',
  'BigInt64Array', 'BigUint64Array', 'ArrayBuffer', 'DataView', 'SharedArrayBuffer',
  'Function', 'Proxy', 'Number', 'String', 'Boolean', 'Symbol', 'Math', 'JSON', 'Intl',
  'CanvasRenderingContext2D', 'OffscreenCanvas', 'Path2D', 'DOMMatrix', 'HTMLElement',
  'Stats', 'GUI', 'PerformanceObserver', 'FileSystemFileHandle',
  // Basic Three.js math / scene-graph / attribute / enum constants trivially mapped in Gelatin
  'Vector2', 'Vector3', 'Vector4', 'Matrix3', 'Matrix4', 'Quaternion', 'Euler',
  'Box2', 'Box3', 'Sphere', 'Ray', 'Frustum', 'Spherical', 'Cylindrical', 'Triangle', 'Line3',
  'Color', 'MathUtils', 'Scene', 'Group', 'Object3D', 'Mesh', 'Clock', 'Timer',
  'EventDispatcher', 'LoadingManager', 'DefaultLoadingManager', 'FileLoader', 'Cache', 'Layers',
  'BufferAttribute', 'InterleavedBuffer', 'InterleavedBufferAttribute',
  'Float32BufferAttribute', 'Uint16BufferAttribute', 'Uint32BufferAttribute',
  'Int32BufferAttribute', 'Uint8BufferAttribute', 'InstancedBufferAttribute', 'InstancedBufferGeometry',
  'AnimationClip', 'KeyframeTrack', 'VectorKeyframeTrack', 'QuaternionKeyframeTrack',
  'NumberKeyframeTrack', 'BooleanKeyframeTrack', 'ColorKeyframeTrack', 'StringKeyframeTrack',
  'SRGBColorSpace', 'LinearSRGBColorSpace', 'NoColorSpace',
  'FrontSide', 'BackSide', 'DoubleSide',
  'RepeatWrapping', 'ClampToEdgeWrapping', 'MirroredRepeatWrapping',
  'LinearFilter', 'NearestFilter', 'LinearMipmapLinearFilter', 'NearestMipmapLinearFilter',
  'ACESFilmicToneMapping', 'AgXToneMapping', 'NoToneMapping', 'LinearToneMapping', 'ReinhardToneMapping', 'CineonToneMapping',
  'PCFSoftShadowMap', 'PCFShadowMap', 'BasicShadowMap', 'VSMShadowMap',
  'AdditiveBlending', 'NormalBlending', 'MultiplyBlending', 'NoBlending', 'CustomBlending',
  'RGBAFormat', 'RGBFormat', 'RedFormat', 'UnsignedByteType', 'HalfFloatType', 'FloatType',
  'StaticDrawUsage', 'DynamicDrawUsage', 'StreamDrawUsage',
  'LoopRepeat', 'LoopOnce', 'LoopPingPong',
  'InterpolateLinear', 'InterpolateDiscrete', 'InterpolateSmooth',
  'EquirectangularReflectionMapping', 'EquirectangularRefractionMapping', 'CubeReflectionMapping', 'UVMapping',
]);

// ============================================================================
// HTML Script Extractor + Comment/String Lexical Cleaner (Exact Line Offsets)
// ============================================================================
function buildLineStarts(src) {
  const starts = [0];
  for (let i = 0; i < src.length; i++) {
    if (src.charCodeAt(i) === 10) starts.push(i + 1);
  }
  return starts;
}

function offsetToLine(starts, offset) {
  let lo = 0, hi = starts.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (starts[mid] <= offset) lo = mid + 1;
    else hi = mid - 1;
  }
  return hi + 1;
}

function blankPreserveNewlines(str) {
  const out = new Array(str.length);
  for (let i = 0; i < str.length; i++) {
    out[i] = str.charCodeAt(i) === 10 ? '\n' : ' ';
  }
  return out.join('');
}

/**
 * For HTML documents, blank out everything outside executable JS `<script>` bodies while
 * preserving exact character offsets & newlines so HTML prose apostrophes never corrupt JS parsing.
 */
function extractHtmlScriptsPreserveOffsets(raw, filename = '') {
  const lowerName = String(filename).toLowerCase();
  const looksHtml =
    lowerName.endsWith('.html') ||
    lowerName.endsWith('.htm') ||
    /^\s*(?:<!doctype\s+html|<html\b|<head\b|<body\b|<meta\b)/i.test(raw);
  if (!looksHtml) return raw;

  const scriptRe = /<script\b([^>]*)>([\s\S]*?)<\/script>/gi;
  let out = '';
  let lastEnd = 0;
  let foundAnyScript = false;
  let m;

  while ((m = scriptRe.exec(raw)) !== null) {
    foundAnyScript = true;
    const attrs = m[1] || '';
    const body = m[2] || '';
    const openTagEnd = m.index + m[0].indexOf('>') + 1;
    const bodyEnd = openTagEnd + body.length;

    const typeMatch = /\btype\s*=\s*(?:["']([^"']+)["']|([^\s>]+))/i.exec(attrs);
    const scriptType = (typeMatch ? (typeMatch[1] ?? typeMatch[2] ?? '') : '').trim().toLowerCase();
    const isJsScript =
      scriptType === '' ||
      scriptType === 'module' ||
      scriptType === 'text/javascript' ||
      scriptType === 'application/javascript' ||
      scriptType === 'text/ecmascript' ||
      scriptType === 'application/ecmascript';

    out += blankPreserveNewlines(raw.slice(lastEnd, openTagEnd));
    out += isJsScript ? body : blankPreserveNewlines(body);
    out += blankPreserveNewlines(raw.slice(bodyEnd, m.index + m[0].length));
    lastEnd = m.index + m[0].length;
  }

  if (!foundAnyScript) return raw;
  out += blankPreserveNewlines(raw.slice(lastEnd));
  return out;
}

/**
 * Strip JS/TS single-line & multi-line comments while preserving exact offsets & newlines.
 * Returns `{ codeNoComments, codeSymbols }` where `codeSymbols` also blanks string interiors
 * (keeping `${...}` template expressions) so strings cannot trigger false API symbol matches.
 */
function lexCleanPreserveOffsets(src) {
  const n = src.length;
  const noComments = new Array(n);
  const noStrings = new Array(n);
  let i = 0;
  let quote = 0; // 0 none, 39 ', 34 ", 96 `
  let templateExprDepth = 0;
  const templateBraceStack = [];
  let prevSigChar = ''; // tracks rough regex-vs-division context

  const canPrecedeRegex = (ch) =>
    ch === '' || ch === '(' || ch === '[' || ch === '{' || ch === ',' || ch === ';' ||
    ch === ':' || ch === '=' || ch === '!' || ch === '?' || ch === '&' || ch === '|' ||
    ch === '+' || ch === '-' || ch === '*' || ch === '%' || ch === '~' || ch === '^' || ch === '\n';

  while (i < n) {
    const ch = src.charCodeAt(i);
    const c = src[i];

    if (quote) {
      noComments[i] = c;
      if (ch === 92 && i + 1 < n) { // escape sequence
        noComments[i + 1] = src[i + 1];
        noStrings[i] = ' ';
        noStrings[i + 1] = src.charCodeAt(i + 1) === 10 ? '\n' : ' ';
        i += 2;
        continue;
      }
      // Handle `${ ... }` inside template literal
      if (quote === 96 && ch === 36 && i + 1 < n && src.charCodeAt(i + 1) === 123) {
        noComments[i + 1] = '{';
        noStrings[i] = ' ';
        noStrings[i + 1] = ' ';
        templateBraceStack.push(1);
        templateExprDepth++;
        quote = 0;
        prevSigChar = '{';
        i += 2;
        continue;
      }
      if (ch === quote) {
        noStrings[i] = c;
        quote = 0;
        prevSigChar = '"';
      } else {
        noStrings[i] = ch === 10 ? '\n' : ' ';
      }
      i++;
      continue;
    }

    // Track braces when inside a template `${...}` expression
    if (templateExprDepth > 0) {
      if (ch === 123) { // '{'
        templateBraceStack[templateBraceStack.length - 1]++;
      } else if (ch === 125) { // '}'
        templateBraceStack[templateBraceStack.length - 1]--;
        if (templateBraceStack[templateBraceStack.length - 1] === 0) {
          templateBraceStack.pop();
          templateExprDepth--;
          noComments[i] = '}';
          noStrings[i] = ' ';
          quote = 96; // resume template string!
          i++;
          continue;
        }
      }
    }

    if (ch === 39 || ch === 34 || ch === 96) {
      quote = ch;
      noComments[i] = c;
      noStrings[i] = c;
      i++;
      continue;
    }

    if (ch === 47 && i + 1 < n) { // '/'
      const next = src.charCodeAt(i + 1);
      if (next === 47) { // //
        noComments[i] = ' '; noComments[i + 1] = ' ';
        noStrings[i] = ' '; noStrings[i + 1] = ' ';
        i += 2;
        while (i < n && src.charCodeAt(i) !== 10) {
          noComments[i] = ' ';
          noStrings[i] = ' ';
          i++;
        }
        continue;
      }
      if (next === 42) { // /*
        noComments[i] = ' '; noComments[i + 1] = ' ';
        noStrings[i] = ' '; noStrings[i + 1] = ' ';
        i += 2;
        while (i < n) {
          if (src.charCodeAt(i) === 42 && i + 1 < n && src.charCodeAt(i + 1) === 47) {
            noComments[i] = ' '; noComments[i + 1] = ' ';
            noStrings[i] = ' '; noStrings[i + 1] = ' ';
            i += 2;
            break;
          }
          const nl = src.charCodeAt(i) === 10 ? '\n' : ' ';
          noComments[i] = nl;
          noStrings[i] = nl;
          i++;
        }
        continue;
      }
      // Regex literal detection so `/foo'bar/` doesn't open a stray string
      if (canPrecedeRegex(prevSigChar)) {
        let j = i + 1;
        let inClass = false;
        let validRegex = false;
        while (j < n && src.charCodeAt(j) !== 10) {
          const rc = src.charCodeAt(j);
          if (rc === 92) { j += 2; continue; }
          if (rc === 91) inClass = true;
          else if (rc === 93) inClass = false;
          else if (rc === 47 && !inClass) { validRegex = true; break; }
          j++;
        }
        if (validRegex) {
          while (i <= j) {
            noComments[i] = src[i];
            noStrings[i] = ' ';
            i++;
          }
          prevSigChar = '/';
          continue;
        }
      }
    }

    noComments[i] = c;
    noStrings[i] = c;
    if (ch !== 32 && ch !== 9 && ch !== 13) prevSigChar = c;
    i++;
  }

  return {
    codeNoComments: noComments.join(''),
    codeSymbols: noStrings.join(''),
  };
}

function scanMatches(code, re, lineStarts) {
  const lines = [];
  const seenLine = new Set();
  let count = 0;
  re.lastIndex = 0;
  let m;
  while ((m = re.exec(code)) !== null) {
    count++;
    const line = offsetToLine(lineStarts, m.index);
    if (!seenLine.has(line) && lines.length < 8) {
      seenLine.add(line);
      lines.push(line);
    }
    if (m.index === re.lastIndex) re.lastIndex++;
  }
  return { count, lines };
}

function hexIntToLinearTuple(hexStr) {
  const clean = hexStr.replace(/^0x|^#/i, '');
  let r, g, b;
  if (clean.length === 3) {
    r = parseInt(clean[0] + clean[0], 16) / 255;
    g = parseInt(clean[1] + clean[1], 16) / 255;
    b = parseInt(clean[2] + clean[2], 16) / 255;
  } else {
    const val = parseInt(clean.slice(0, 6), 16);
    r = ((val >> 16) & 255) / 255;
    g = ((val >> 8) & 255) / 255;
    b = (val & 255) / 255;
  }
  return [
    Number(srgbToLinear(r).toFixed(4)),
    Number(srgbToLinear(g).toFixed(4)),
    Number(srgbToLinear(b).toFixed(4)),
  ];
}

// ============================================================================
// Uncatalogued API Collector (`THREE.X`, named `three*` imports, `new X`)
// ============================================================================
function collectUnknownApis(codeNoComments, codeSymbols, lineStarts, matchedSymbols) {
  const occurrences = new Map(); // sym -> { count, lines: Set<number> }
  const record = (sym, offset) => {
    if (!sym || IGNORED_BUILTIN_SYMBOLS.has(sym) || matchedSymbols.has(sym) || CATALOGED_SYMBOLS.has(sym)) {
      return;
    }
    let entry = occurrences.get(sym);
    if (!entry) {
      entry = { count: 0, lines: [] };
      occurrences.set(sym, entry);
    }
    entry.count++;
    const line = offsetToLine(lineStarts, offset);
    if (entry.lines.length < 8 && !entry.lines.includes(line)) {
      entry.lines.push(line);
    }
  };

  // Track locally declared classes/functions so user helper classes aren't falsely flagged as unknown Three APIs
  const localDecls = new Set();
  const localDeclRe = /\b(?:class|function)\s+([A-Z]\w*)\b/g;
  let dm;
  while ((dm = localDeclRe.exec(codeSymbols)) !== null) {
    localDecls.add(dm[1]);
  }

  // 1. Named imports from three*, @react-three/*, three-stdlib*, postprocessing*
  const namedImportRe = /import\s*\{([^}]*)\}\s*from\s*['"]((?:three(?:\/[^'"]*)?|@react-three\/[^'"]+|three-stdlib(?:\/[^'"]*)?|postprocessing(?:\/[^'"]*)?))['"]/g;
  let nim;
  while ((nim = namedImportRe.exec(codeNoComments)) !== null) {
    const specList = nim[1].split(',');
    for (const rawSpec of specList) {
      const cleaned = rawSpec.trim();
      if (!cleaned) continue;
      const parts = cleaned.split(/\s+as\s+/);
      const imported = parts[0].trim();
      if (/^[A-Za-z_]\w*$/.test(imported)) {
        record(imported, nim.index);
      }
    }
  }

  // 2. Every `THREE.<PascalCase>` member access (and detect namespace alias `import * as T from 'three'`)
  const threeNamespaces = new Set(['THREE']);
  const nsRe = /import\s*\*\s*as\s+([A-Za-z_$]\w*)\s+from\s*['"]three(?:\/webgpu)?['"]/g;
  let nsm;
  while ((nsm = nsRe.exec(codeNoComments)) !== null) {
    threeNamespaces.add(nsm[1]);
  }
  const nsAlternation = Array.from(threeNamespaces).map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
  const nsMemberRe = new RegExp(`\\b(?:${nsAlternation})\\.([A-Z]\\w*)\\b`, 'g');
  let mm;
  while ((mm = nsMemberRe.exec(codeSymbols)) !== null) {
    record(mm[1], mm.index);
  }

  // 3. Every `new <PascalCase>` instantiation (excluding locally declared classes)
  const newRe = /\bnew\s+(?:[A-Za-z_$]\w*\.)*([A-Z]\w*)\b/g;
  let nm;
  while ((nm = newRe.exec(codeSymbols)) !== null) {
    const sym = nm[1];
    if (localDecls.has(sym)) continue;
    record(sym, nm.index);
  }

  return Array.from(occurrences.entries())
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([api, info]) => ({
      api,
      count: info.count,
      lines: info.lines,
      note: 'Not in Gelatin 4 migration catalog — inspect usage and verify whether Gelatin has an equivalent or requires custom geometry/pass.',
    }));
}

// ============================================================================
// Main Static Pre-Analyzer -> PortContract v1
// ============================================================================

/**
 * Statically analyze a Three.js / React Three Fiber source file (JS, TS, or HTML) and emit
 * a deterministic, honest `PortContract v1` JSON migration report.
 */
export function analyzeThreeSource(sourceText, filename = 'scene.js') {
  const raw = typeof sourceText === 'string' ? sourceText : '';
  const jsOnly = extractHtmlScriptsPreserveOffsets(raw, filename);
  const { codeNoComments, codeSymbols } = lexCleanPreserveOffsets(jsOnly);
  const lineStarts = buildLineStarts(jsOnly);

  // 1. Detect module imports
  const detectedImports = [];
  const importSet = new Set();
  const importRe = /(?:import\s+(?:[^'"]+\s+from\s+)?|require\s*\(\s*)['"]([^'"]+)['"]/g;
  let im;
  while ((im = importRe.exec(codeNoComments)) !== null) {
    const spec = im[1];
    if (/^(three|@react-three\/|postprocessing|three-stdlib)/.test(spec)) {
      if (!importSet.has(spec)) {
        importSet.add(spec);
        detectedImports.push(spec);
      }
    }
  }
  detectedImports.sort();

  const usesR3F = detectedImports.some((s) => s.startsWith('@react-three/')) || /<Canvas\b|\buseFrame\b/.test(codeSymbols);
  const usesTSL = detectedImports.some((s) => s === 'three/tsl' || s === 'three/webgpu') || /\bMesh(?:Standard|Physical)NodeMaterial\b/.test(codeSymbols);
  const usesThree = detectedImports.some((s) => s.startsWith('three')) || /\bTHREE\./.test(codeSymbols) || /\bMeshStandardMaterial\b|\bWebGLRenderer\b/.test(codeSymbols);
  const framework = usesR3F ? 'r3f' : usesTSL ? 'three-tsl' : usesThree ? 'three' : 'unknown';

  const matchedSymbols = new Set();

  // 2. Classify known catalog APIs
  const preserved = [];
  for (const item of PRESERVED_CATALOG) {
    const hit = scanMatches(codeSymbols, item.re, lineStarts);
    if (hit.count > 0) {
      for (const s of item.symbols || []) matchedSymbols.add(s);
      preserved.push({
        api: item.api,
        count: hit.count,
        lines: hit.lines,
        gelatinTarget: item.target,
      });
    }
  }

  const lossy = [];
  for (const item of LOSSY_CATALOG) {
    const hit = scanMatches(codeSymbols, item.re, lineStarts);
    const importHit = Array.isArray(item.matchImports) && item.matchImports.some((imp) => importSet.has(imp));
    if (hit.count > 0 || importHit) {
      for (const s of item.symbols || []) matchedSymbols.add(s);
      lossy.push({
        api: item.api,
        count: Math.max(hit.count, importHit ? 1 : 0),
        lines: hit.lines,
        gelatinTarget: item.target,
        note: item.note,
      });
    }
  }

  const unsupported = [];
  for (const item of UNSUPPORTED_CATALOG) {
    const hit = scanMatches(codeSymbols, item.re, lineStarts);
    if (hit.count > 0) {
      for (const s of item.symbols || []) matchedSymbols.add(s);
      unsupported.push({
        api: item.api,
        count: hit.count,
        lines: hit.lines,
        workaround: item.workaround,
      });
    }
  }

  // 2b. Collect every remaining Three.js / addon / constructor API not in the catalog (TOOL-5)
  const unknown = collectUnknownApis(codeNoComments, codeSymbols, lineStarts, matchedSymbols);

  // 3. Exact Conversion Hints
  const conversionHints = [];

  // 3a. Three.js sRGB hex -> linear RGB conversion hints
  const hexColorRe = /(?:(?:color|emissive|attenuationColor|sheenColor|specularColor)\s*:\s*(?:0x([0-9a-fA-F]{6})|['"]#([0-9a-fA-F]{3,6})['"])|new\s+(?:THREE\.)?Color\s*\(\s*(?:0x([0-9a-fA-F]{6})|['"]#([0-9a-fA-F]{3,6})['"])\s*\))/g;
  let cm;
  let colorHintCount = 0;
  const seenHex = new Set();
  while ((cm = hexColorRe.exec(codeNoComments)) !== null && colorHintCount < 6) {
    const hex = cm[1] ?? cm[2] ?? cm[3] ?? cm[4];
    if (!hex) continue;
    const normHex = hex.toLowerCase();
    if (seenHex.has(normHex)) continue;
    seenHex.add(normHex);
    colorHintCount++;
    const lin = hexIntToLinearTuple(normHex);
    const line = offsetToLine(lineStarts, cm.index);
    const lum = Number((0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]).toFixed(4));
    conversionHints.push({
      category: 'srgb_to_linear',
      line,
      snippet: cm[0].trim(),
      replacement: `color('#${normHex}') /* linear: [${lin.join(', ')}], lum=${lum} */`,
      details: lum < 0.008
        ? 'sRGB hex converts to linear luminance < 0.008 (black crush risk; raise above #1a1a1a).'
        : lum > 0.95
          ? 'sRGB hex converts to linear luminance > 0.95 (AgX highlight clip risk on dielectrics; cap <= #f5f5f5).'
          : 'Pass "#hex" to Gelatin defineMaterial color() or MaterialDesc — auto-converted sRGB -> linear.',
    });
  }

  // 3a-2. PlaneGeometry / TorusGeometry XY vs XZ orientation difference (TOOL-5)
  const orientMatch = /\b(PlaneGeometry|TorusGeometry)\b/.exec(codeSymbols);
  if (orientMatch) {
    const isPlane = orientMatch[1] === 'PlaneGeometry';
    conversionHints.push({
      category: 'axis_orientation',
      line: offsetToLine(lineStarts, orientMatch.index),
      snippet: orientMatch[1],
      replacement: isPlane
        ? `scene.add('wall', geom.plane(w, h), mat, { rot: [Math.PI / 2, 0, 0] })`
        : `scene.add('ring', geom.torus(majorR, minorR), mat, { rot: [Math.PI / 2, 0, 0] })`,
      details: `Three.js ${orientMatch[1]} lies in XY (+Z axis), whereas Gelatin's ${isPlane ? 'geom.plane()' : 'geom.torus()'} lies in XZ (+Y axis). Apply rot: [Math.PI / 2, 0, 0] if preserving vertical XY orientation.`,
    });
  }

  // 3b. MeshPhysicalMaterial transmission/ior -> Gelatin optical glass
  const physMatch = /\bMeshPhysicalMaterial\b/.exec(codeSymbols);
  const hasTransmission = /\btransmission\s*:/.test(codeSymbols);
  const hasIor = /\bior\s*:/.test(codeSymbols);
  if (physMatch || hasTransmission) {
    const line = offsetToLine(lineStarts, physMatch ? physMatch.index : codeSymbols.search(/\btransmission\s*:/));
    const iorMatch = /\bior\s*:\s*([0-9.]+)/.exec(codeSymbols);
    const transMatch = /\btransmission\s*:\s*([0-9.]+)/.exec(codeSymbols);
    const iorVal = iorMatch ? Number(iorMatch[1]) : 1.5;
    const transVal = transMatch ? Number(transMatch[1]) : 0.9;
    conversionHints.push({
      category: 'optical_glass',
      line,
      snippet: physMatch ? 'MeshPhysicalMaterial({ transmission, ior, ... })' : 'transmission / ior',
      replacement: `{ layer: 'glass', transmission: ${transVal}, ior: ${iorVal}, thickness: 0.08, dispersion: 0.025, depthWrite: false }`,
      details: hasIor
        ? 'Maps directly to Gelatin 4 dedicated refractive glass pass (Beer-Lambert absorption + RGB chromatic dispersion).'
        : 'Add explicit physical ior (1.50 crown glass, 1.77 sapphire) and depthWrite: false for Gelatin 4 glass pass.',
    });
  }

  // 3c. position.set -> constrain.on / constrain.ground
  const posMatches = scanMatches(codeSymbols, /\.position\.set\s*\([^)]*\)|\.position\.[xyz]\s*=/g, lineStarts);
  if (posMatches.count > 0) {
    conversionHints.push({
      category: 'declarative_constraints',
      line: posMatches.lines[0],
      snippet: `${posMatches.count} manual .position mutation(s)`,
      replacement: `constrain.ground('base'), constrain.on('prop', 'base', { uv: [0.5, 0.5] })`,
      details: 'Replace brittle hardcoded world coordinates with Gelatin 4 spatial/kinematic constraints so edits never cause floating or interpenetrating geometry.',
    });
  }

  // 3d. EffectComposer / ToneMapping -> Built-in AgX + 3-level Dual-Kawase Bloom
  const postMatch = /\b(?:EffectComposer|UnrealBloomPass|ACESFilmicToneMapping|AgXToneMapping)\b/.exec(codeSymbols);
  if (postMatch) {
    conversionHints.push({
      category: 'builtin_agx_bloom',
      line: offsetToLine(lineStarts, postMatch.index),
      snippet: postMatch[0],
      replacement: `environment: { preset: 'studio', bloomStrength: 0.22, bloomThreshold: 1.15, exposure: 1.05 }`,
      details: 'Delete EffectComposer boilerplate — Gelatin 4 executes Reversed-Z HDR, 3-level Dual-Kawase Bloom, and AgX tone mapping natively in one cinema graph.',
    });
  }

  // 3e. three/tsl / onBeforeCompile / ShaderMaterial -> defineMaterial unified GPU/CPU field
  const shaderMatch = /\b(?:onBeforeCompile|Mesh(?:Standard|Physical)NodeMaterial|(?:Raw)?ShaderMaterial)\b/.exec(codeSymbols)
    || (importSet.has('three/tsl') ? { 0: 'three/tsl', index: codeNoComments.indexOf('three/tsl') } : null);
  if (shaderMatch) {
    conversionHints.push({
      category: 'unified_field_material',
      line: offsetToLine(lineStarts, Math.max(0, shaderMatch.index)),
      snippet: shaderMatch[0],
      replacement: `defineMaterial('mat', ({ pos, curvature, cavity, fbm, mix, color }) => ({ color: mix(color('#6b5e50'), color('#b5aa9c'), curvature), roughness: fbm(pos.mul(4), 4).mul(0.3).add(0.4) }))`,
      details: 'Single authored field compiles simultaneously to WGSL (WebGPU), GLSL 300 es (WebGL 2), and JIT CPU JS with automatic static-hoist Texture2DArray baking.',
    });
  }

  // 3f. Raycaster -> GPU/Software stablePickId picking
  const rayMatch = /\bRaycaster\b/.exec(codeSymbols);
  if (rayMatch) {
    conversionHints.push({
      category: 'stable_picking',
      line: offsetToLine(lineStarts, rayMatch.index),
      snippet: 'THREE.Raycaster',
      replacement: `mountViewer(el, scene, { onPick(hit) { console.log(hit.id, hit.pickId); } })`,
      details: 'Gelatin 4 renders a deterministic R32Uint stablePickId pass on WebGPU, WebGL 2, and Software — no CPU ray-triangle traversal needed.',
    });
  }

  // 3g. OrbitControls / WebGLRenderer -> mountViewer
  const renderMatch = /\b(?:WebGLRenderer|WebGPURenderer|OrbitControls)\b/.exec(codeSymbols);
  if (renderMatch) {
    conversionHints.push({
      category: 'unified_viewer',
      line: offsetToLine(lineStarts, renderMatch.index),
      snippet: renderMatch[0],
      replacement: `await mountViewer('#app', scene, { quality: 'high', autoFrame: true })`,
      details: 'Replaces renderer, resize observer, DPR clamp, visibility pause, OrbitControls, and AOV hotkeys (0-7) with a single mountViewer() call.',
    });
  }

  // 4. Honest Bundle & Draw-Call Savings Estimator (based on measured Brotli q11 gates in README.md)
  let threeKb = usesThree || usesR3F || usesTSL ? MEASURED_BUNDLE_KB_BR.threeCore : 0;
  if (usesTSL) threeKb += 65;
  if (/\bOrbitControls\b/.test(codeSymbols)) threeKb += 6;
  if (/\b(?:EffectComposer|UnrealBloomPass)\b/.test(codeSymbols) || detectedImports.some((s) => s.includes('postprocessing'))) threeKb += 18;
  if (/\b(?:GLTFLoader|useGLTF)\b/.test(codeSymbols)) threeKb += 15;
  if (/\b(?:DRACOLoader|KTX2Loader)\b/.test(codeSymbols)) threeKb += 75;
  if (usesR3F) threeKb += 65;
  if (detectedImports.some((s) => s === '@react-three/drei')) threeKb += 35;
  if (threeKb === 0 && (preserved.length + lossy.length + unsupported.length + unknown.length > 0)) {
    threeKb = MEASURED_BUNDLE_KB_BR.threeCore;
  }

  let gelatinKb = MEASURED_BUNDLE_KB_BR.gelatinViewer;
  if (/\b(?:GLTFLoader|useGLTF|KTX2Loader|MeshoptDecoder|DRACOLoader)\b/.test(codeSymbols)) gelatinKb += MEASURED_BUNDLE_KB_BR.gelatinGltf;
  if (/\b(?:SkinnedMesh|Skeleton|AnimationMixer)\b/.test(codeSymbols)) gelatinKb += MEASURED_BUNDLE_KB_BR.gelatinAnim;
  if (/\b(?:AudioListener|PositionalAudio)\b/.test(codeSymbols)) gelatinKb += MEASURED_BUNDLE_KB_BR.gelatinFx;
  if (/\b(?:RapierPhysics|AmmoPhysics|JoltPhysics)\b/.test(codeSymbols)) gelatinKb += MEASURED_BUNDLE_KB_BR.gelatinSim;

  threeKb = Number(threeKb.toFixed(1));
  gelatinKb = threeKb > 0 ? Number(gelatinKb.toFixed(1)) : 0;
  const bundleReductionPercent = threeKb > 0
    ? Number((((threeKb - gelatinKb) / threeKb) * 100).toFixed(1))
    : 0;

  // Estimate draw calls
  const meshCount = scanMatches(codeSymbols, /\bnew\s+(?:THREE\.)?(?:Mesh|InstancedMesh|BatchedMesh)\b|<mesh\b/g, lineStarts).count;
  const loopMultiplier = /\bfor\s*\([^)]*<\s*(\d+)/.exec(codeSymbols);
  const loopExtra = loopMultiplier ? Math.min(200, Math.max(0, Number(loopMultiplier[1]) - 1)) : 0;
  const shadowPassMult = /\bcastShadow\b|\bshadowMap\.enabled\b/.test(codeSymbols) ? 2 : 1;
  const postPassExtra = /\bEffectComposer\b/.test(codeSymbols) ? 4 : 0;
  const estimatedThreeDrawCalls = Math.max(1, (Math.max(1, meshCount) + (meshCount > 0 && loopExtra > 0 ? Math.min(loopExtra, 64) : 0)) * shadowPassMult + postPassExtra);

  const layerCount = 1 + (hasTransmission || physMatch ? 1 : 0) + (/\bWater\b|\bOcean\b/.test(codeSymbols) ? 1 : 0);
  const estimatedGelatinDrawCalls = Math.min(estimatedThreeDrawCalls, layerCount + 1);
  const drawCallReductionPercent = estimatedThreeDrawCalls > estimatedGelatinDrawCalls
    ? Number((((estimatedThreeDrawCalls - estimatedGelatinDrawCalls) / estimatedThreeDrawCalls) * 100).toFixed(1))
    : 0;

  // Honest migrationReadiness: NEVER "clean" when unsupported or unknown APIs exist!
  const migrationReadiness = (unsupported.length > 0 || unknown.length > 0)
    ? 'partial'
    : lossy.length > 0
      ? 'guided'
      : preserved.length > 0
        ? 'clean'
        : 'unknown';

  return {
    schema: PORT_CONTRACT_SCHEMA,
    filename,
    framework,
    detectedImports,
    summary: {
      preservedCount: preserved.length,
      lossyCount: lossy.length,
      unsupportedCount: unsupported.length,
      unknownCount: unknown.length,
      hintCount: conversionHints.length,
      migrationReadiness,
      detectedImports,
    },
    preserved,
    lossy,
    unsupported,
    unknown,
    conversionHints,
    savings: {
      estimatedThreeBundleKbGz: threeKb,
      estimatedGelatinBundleKbGz: gelatinKb,
      bundleReductionPercent,
      estimatedThreeDrawCalls,
      estimatedGelatinDrawCalls,
      drawCallReductionPercent,
    },
  };
}
