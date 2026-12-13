// @gelatin/engine/agent/port-three — Deterministic Three.js / R3F Static Pre-Analyzer.
// Zero external parser dependencies: scans JS/TS source and emits a compact PortContract v1
// JSON report with preserved/lossy/unsupported APIs, exact conversion hints, and savings estimates.

import { srgbToLinear } from '../field/index.mjs';

export const PORT_CONTRACT_SCHEMA = 'gelatin.port-contract.v1';

// ============================================================================
// API Migration Catalog (Preserved / Lossy / Unsupported)
// ============================================================================
const PRESERVED_CATALOG = [
  { api: 'BufferGeometry', re: /\bBufferGeometry\b/g, target: 'geom.raw({ positions, normals, uvs, indices })' },
  { api: 'BoxGeometry', re: /\bBoxGeometry\b/g, target: 'geom.bevelBox(w, h, d, bevel, bevelSegs)' },
  { api: 'SphereGeometry', re: /\bSphereGeometry\b/g, target: 'geom.sphere(r, widthSegs, heightSegs)' },
  { api: 'CylinderGeometry', re: /\bCylinderGeometry\b/g, target: 'geom.cylinder(rTop, rBot, h, segs, bevel)' },
  { api: 'TorusGeometry', re: /\bTorusGeometry\b/g, target: 'geom.torus(majorR, minorR, majorSegs, minorSegs)' },
  { api: 'PlaneGeometry', re: /\bPlaneGeometry\b/g, target: 'geom.plane(w, d, segX, segZ)' },
  { api: 'LatheGeometry', re: /\bLatheGeometry\b/g, target: 'geom.lathe(profile2D, segs)' },
  { api: 'ExtrudeGeometry', re: /\bExtrudeGeometry\b/g, target: 'geom.extrude2D(points2D, depth, opts)' },
  { api: 'TubeGeometry', re: /\bTubeGeometry\b/g, target: 'geom.tubeSpline(pathPoints3D, radius, opts)' },
  { api: 'InstancedMesh', re: /\bInstancedMesh\b/g, target: 'packCompactScatter(records) (32B GPU indirect)' },
  { api: 'BatchedMesh', re: /\bBatchedMesh\b/g, target: 'packSceneV2(objects) (64B SoA mega-buffer indirect)' },
  { api: 'MeshStandardMaterial', re: /\bMeshStandardMaterial\b/g, target: 'defineMaterial(...) or PBR MaterialDesc' },
  { api: 'MeshPhysicalMaterial', re: /\bMeshPhysicalMaterial\b/g, target: 'defineMaterial(...) + layer:"glass" / ior / clearcoat' },
  { api: 'MeshBasicMaterial', re: /\bMeshBasicMaterial\b/g, target: 'MaterialDesc with emissive / roughness: 1' },
  { api: 'MeshLambertMaterial', re: /\bMeshLambertMaterial\b/g, target: 'MaterialDesc { roughness: 0.9, metallic: 0 }' },
  { api: 'MeshPhongMaterial', re: /\bMeshPhongMaterial\b/g, target: 'MaterialDesc { roughness: 0.3, metallic: 0 }' },
  { api: 'OrbitControls', re: /\bOrbitControls\b/g, target: 'mountViewer() built-in OrbitCameraController' },
  { api: 'PerspectiveCamera', re: /\bPerspectiveCamera\b/g, target: 'mountViewer({ camera }) / OrbitCameraController' },
  { api: 'WebGLRenderer', re: /\bWebGLRenderer\b/g, target: 'mountViewer() (WebGPU -> WebGL 2 -> Software)' },
  { api: 'WebGPURenderer', re: /\bWebGPURenderer\b/g, target: 'mountViewer() / WebGpuCinemaRenderer (0 optional features)' },
  { api: 'Raycaster', re: /\bRaycaster\b/g, target: 'viewer.pickAt(x, y) GPU/Software stablePickId picking' },
  { api: 'DirectionalLight', re: /\bDirectionalLight\b/g, target: 'environment: { sunDirection, sunColor, sunIntensity }' },
  { api: 'HemisphereLight', re: /\bHemisphereLight\b/g, target: 'environment: { skyZenith, skyHorizon, groundColor }' },
  { api: 'AmbientLight', re: /\bAmbientLight\b/g, target: 'environment: { ambientIntensity }' },
  { api: 'PointLight', re: /\bPointLight\b/g, target: 'scene.lights (up to 8 dynamic punctual lights)' },
  { api: 'SpotLight', re: /\bSpotLight\b/g, target: 'scene.lights / studio softboxes' },
  { api: 'Fog', re: /\bFog(?:Exp2)?\b/g, target: 'environment: { fogColor, fogDensity }' },
  { api: 'useFrame', re: /\buseFrame\b/g, target: 'mountViewer(..., { onTick(dt, elapsed, handle) })' },
  { api: 'TextGeometry / FontLoader', re: /\b(?:TextGeometry|FontLoader)\b/g, target: 'geom.text3D(text, { size, depth, bevel, align }) (built-in watertight 3D vector typography)' },
  { api: 'GLTFLoader / useGLTF', re: /\b(?:GLTFLoader|useGLTF)\b/g, target: 'loadGLB(buf) / parseGLTF(json, bins) / exportGLB(scene) (@gelatin/engine/gltf)' },
  { api: 'SkinnedMesh / AnimationMixer', re: /\b(?:SkinnedMesh|Skeleton|Bone|AnimationMixer|morphTargetInfluences)\b/g, target: 'createSkeleton / createAnimationClip / createAnimationMixer + GPU skinning (@gelatin/engine/anim)' },
  { api: 'WebXR / VRButton', re: /\b(?:WebXRManager|VRButton|ARButton|renderer\.xr)\b/g, target: 'createWebXRBridge(viewer, opts) (@gelatin/engine/fx)' },
  { api: 'PositionalAudio / AudioListener', re: /\b(?:AudioListener|PositionalAudio|AudioLoader)\b/g, target: 'createSpatialAudio(opts) 3D HRTF PannerNode manager (@gelatin/engine/fx)' },
  { api: 'Canvas (R3F)', re: /<Canvas\b/g, target: '<gelatin-viewer> custom element or mountViewer(el, scene)' },
];

const LOSSY_CATALOG = [
  {
    api: 'EffectComposer',
    re: /\b(?:EffectComposer|UnrealBloomPass|RenderPass|OutputPass|SSAOPass|SMAAPass|Bloom)\b/g,
    target: 'Built-in Reversed-Z HDR + 5-mip Dual-Kawase Bloom + AgX composite',
    note: 'Remove EffectComposer pass graph; tune environment.{bloomStrength, bloomThreshold, exposure} or add custom addRenderPass().',
  },
  {
    api: 'onBeforeCompile',
    re: /\bonBeforeCompile\b/g,
    target: 'defineMaterial(({ pos, normal, curvature, cavity, fbm }) => ...)',
    note: 'Shader string patching is replaced by typed triple-target field graphs (WGSL + GLSL 300 es + CPU JS).',
  },
  {
    api: 'three/tsl',
    re: /(?:['"]three\/tsl['"]|\bMesh(?:Standard|Physical)NodeMaterial\b|\btslFn\b|\bpositionLocal\b|\bnormalWorld\b|\buniform\s*\()/g,
    target: 'defineMaterial() / compileField() unified GPU+CPU AST',
    note: 'TSL node graphs port cleanly to Gelatin field expressions with automatic static hoisting and 1:1 CPU evaluation.',
  },
  {
    api: 'ShaderMaterial',
    re: /\b(?:Raw)?ShaderMaterial\b/g,
    target: 'defineMaterial() or renderer.addRenderPass({ id, wgsl, ... })',
    note: 'GLSL-only custom shaders need porting to unified field expressions or baseline WGSL custom render passes.',
  },
  {
    api: 'PMREMGenerator / RGBELoader',
    re: /\b(?:PMREMGenerator|RGBELoader|EXRLoader)\b/g,
    target: 'viewer.setHDRI(urlOrHdrBuffer) / setEnvironment({ hdri }) GPU Compute PMREM + Diffuse Irradiance IBL',
    note: 'Radiance .hdr (RGBE RLE) files and float equirectangular HDRIs bake directly on WebGPU compute into 6-mip GGX specular + irradiance IBL, alongside zero-byte procedural presets.',
  },
  {
    api: 'KTX2Loader / MeshoptDecoder',
    re: /\b(?:KTX2Loader|MeshoptDecoder)\b/g,
    target: 'Built-in @gelatin/engine/gltf (EXT_meshopt_compression, KHR_mesh_quantization, KHR_texture_basisu / KTX2)',
    note: 'Gelatin 4 decodes meshopt vertex/index buffers, quantized attributes, and KTX2 containers natively with zero external WASM dependencies (pass optional ktx2Transcoder for BasisLZ/UASTC).',
  },
  {
    api: 'TextureLoader / CanvasTexture',
    re: /\b(?:TextureLoader|CanvasTexture|DataTexture)\b/g,
    target: 'material.{baseColorTexture, normalTexture, metallicRoughnessTexture} or defineMaterial() GPU Texture2DArray',
    note: 'External bitmaps, glTF/KTX2 textures, and procedural field expressions bind directly into GPU Texture2DArray slices.',
  },
  {
    api: 'Manual position.set / coordinates',
    re: /\.position\.set\s*\(|\.position\.[xyz]\s*=/g,
    target: 'constrain.ground() / constrain.on() / constrain.against() / constrain.span()',
    note: 'Hardcoded world positions drift during edits; migrate spatial relations to declarative constraints + 4-layer IR.',
  },
  {
    api: 'Water / Ocean addon',
    re: /\b(?:Water|Water2|Ocean)\b/g,
    target: 'Built-in Gerstner ocean layer:"water" + sampleOceanHeight(x, z, t)',
    note: 'Use layer:"water" on a plane mesh; Gelatin 4 provides synchronized GPU wave shading and CPU buoyancy sampling.',
  },
];

const UNSUPPORTED_CATALOG = [
  {
    api: 'DRACOLoader',
    re: /\bDRACOLoader\b/g,
    workaround: 'Pass { dracoDecoder } to loadGLB() or re-compress with gltfpack (EXT_meshopt_compression + KHR_mesh_quantization, natively supported with zero deps).',
  },
  {
    api: 'FBXLoader / OBJLoader / USDZLoader',
    re: /\b(?:FBXLoader|OBJLoader|MTLLoader|USDZLoader|STLLoader)\b/g,
    workaround: 'Convert legacy FBX/OBJ/USDZ offline to standard GLB 2.0 and load via loadGLB() from @gelatin/engine/gltf.',
  },
  {
    api: 'CSS2DRenderer / CSS3DRenderer',
    re: /\b(?:CSS2DRenderer|CSS3DRenderer|CSS2DObject|CSS3DObject)\b/g,
    workaround: 'Project 3D anchors via camera.viewProjGL to HTML overlay pins outside the canvas.',
  },
];

// ============================================================================
// Comment/Line Indexing Helpers (Zero-Dependency Lexical Cleaner)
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
  return hi + 1; // 1-based line number
}

/**
 * Strip JS/TS single-line and multi-line comments while preserving exact byte offsets & newlines
 * so line numbers reported for matches remain 100% accurate.
 */
function stripCommentsPreserveOffsets(src) {
  const n = src.length;
  const out = new Array(n);
  let i = 0;
  let quote = 0; // 0 none, 39 ', 34 ", 96 `
  while (i < n) {
    const ch = src.charCodeAt(i);
    if (quote) {
      out[i] = src[i];
      if (ch === 92 && i + 1 < n) { // backslash escape
        out[i + 1] = src[i + 1];
        i += 2;
        continue;
      }
      if (ch === quote) quote = 0;
      i++;
      continue;
    }
    if (ch === 39 || ch === 34 || ch === 96) {
      quote = ch;
      out[i] = src[i];
      i++;
      continue;
    }
    if (ch === 47 && i + 1 < n) { // '/'
      const next = src.charCodeAt(i + 1);
      if (next === 47) { // //
        out[i] = ' ';
        out[i + 1] = ' ';
        i += 2;
        while (i < n && src.charCodeAt(i) !== 10) {
          out[i] = ' ';
          i++;
        }
        continue;
      }
      if (next === 42) { // /*
        out[i] = ' ';
        out[i + 1] = ' ';
        i += 2;
        while (i < n) {
          if (src.charCodeAt(i) === 42 && i + 1 < n && src.charCodeAt(i + 1) === 47) {
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            break;
          }
          out[i] = src.charCodeAt(i) === 10 ? '\n' : ' ';
          i++;
        }
        continue;
      }
    }
    out[i] = src[i];
    i++;
  }
  return out.join('');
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
// Main Static Pre-Analyzer -> PortContract v1
// ============================================================================

/**
 * Statically analyze a Three.js / React Three Fiber source file and emit a deterministic
 * `PortContract v1` JSON migration report with conversion hints and bundle/draw-call savings.
 */
export function analyzeThreeSource(sourceText, filename = 'scene.js') {
  const raw = typeof sourceText === 'string' ? sourceText : '';
  const code = stripCommentsPreserveOffsets(raw);
  const lineStarts = buildLineStarts(code);

  // 1. Detect module imports
  const detectedImports = [];
  const importSet = new Set();
  const importRe = /(?:import\s+(?:[^'"]+\s+from\s+)?|require\s*\(\s*)['"]([^'"]+)['"]/g;
  let im;
  while ((im = importRe.exec(code)) !== null) {
    const spec = im[1];
    if (/^(three|@react-three\/|postprocessing|three-stdlib)/.test(spec)) {
      if (!importSet.has(spec)) {
        importSet.add(spec);
        detectedImports.push(spec);
      }
    }
  }
  detectedImports.sort();

  const usesR3F = detectedImports.some((s) => s.startsWith('@react-three/')) || /<Canvas\b|\buseFrame\b/.test(code);
  const usesTSL = detectedImports.some((s) => s === 'three/tsl' || s === 'three/webgpu') || /\bMesh(?:Standard|Physical)NodeMaterial\b/.test(code);
  const usesThree = detectedImports.some((s) => s.startsWith('three')) || /\bTHREE\./.test(code) || /\bMeshStandardMaterial\b|\bWebGLRenderer\b/.test(code);
  const framework = usesR3F ? 'r3f' : usesTSL ? 'three-tsl' : usesThree ? 'three' : 'unknown';

  // 2. Classify APIs
  const preserved = [];
  for (const item of PRESERVED_CATALOG) {
    const hit = scanMatches(code, item.re, lineStarts);
    if (hit.count > 0) {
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
    const hit = scanMatches(code, item.re, lineStarts);
    if (hit.count > 0) {
      lossy.push({
        api: item.api,
        count: hit.count,
        lines: hit.lines,
        gelatinTarget: item.target,
        note: item.note,
      });
    }
  }

  const unsupported = [];
  for (const item of UNSUPPORTED_CATALOG) {
    const hit = scanMatches(code, item.re, lineStarts);
    if (hit.count > 0) {
      unsupported.push({
        api: item.api,
        count: hit.count,
        lines: hit.lines,
        workaround: item.workaround,
      });
    }
  }

  // 3. Exact Conversion Hints
  const conversionHints = [];

  // 3a. Three.js sRGB hex -> linear RGB conversion hints
  const hexColorRe = /(?:(?:color|emissive|attenuationColor|sheenColor|specularColor)\s*:\s*(?:0x([0-9a-fA-F]{6})|['"]#([0-9a-fA-F]{3,6})['"])|new\s+(?:THREE\.)?Color\s*\(\s*(?:0x([0-9a-fA-F]{6})|['"]#([0-9a-fA-F]{3,6})['"])\s*\))/g;
  let cm;
  let colorHintCount = 0;
  const seenHex = new Set();
  while ((cm = hexColorRe.exec(code)) !== null && colorHintCount < 6) {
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
      details: lum < 0.03
        ? 'sRGB hex converts to linear luminance < 0.03 (black crush risk on dielectrics; raise brightness unless metallic).'
        : lum > 0.90
          ? 'sRGB hex converts to linear luminance > 0.90 (AgX clip risk on dielectrics; cap <= #eaeaea).'
          : 'Pass "#hex" to Gelatin defineMaterial color() or MaterialDesc — auto-converted sRGB -> linear.',
    });
  }

  // 3b. MeshPhysicalMaterial transmission/ior -> Gelatin optical glass
  const physMatch = /\bMeshPhysicalMaterial\b/.exec(code);
  const hasTransmission = /\btransmission\s*:/.test(code);
  const hasIor = /\bior\s*:/.test(code);
  if (physMatch || hasTransmission) {
    const line = offsetToLine(lineStarts, physMatch ? physMatch.index : code.search(/\btransmission\s*:/));
    const iorMatch = /\bior\s*:\s*([0-9.]+)/.exec(code);
    const transMatch = /\btransmission\s*:\s*([0-9.]+)/.exec(code);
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
  const posMatches = scanMatches(code, /\.position\.set\s*\([^)]*\)|\.position\.[xyz]\s*=/g, lineStarts);
  if (posMatches.count > 0) {
    conversionHints.push({
      category: 'declarative_constraints',
      line: posMatches.lines[0],
      snippet: `${posMatches.count} manual .position mutation(s)`,
      replacement: `constrain.ground('base'), constrain.on('prop', 'base', { uv: [0.5, 0.5] })`,
      details: 'Replace brittle hardcoded world coordinates with Gelatin 4 spatial/kinematic constraints so edits never cause floating or interpenetrating geometry.',
    });
  }

  // 3d. EffectComposer / ToneMapping -> Built-in AgX + Bloom
  const postMatch = /\b(?:EffectComposer|UnrealBloomPass|ACESFilmicToneMapping|AgXToneMapping)\b/.exec(code);
  if (postMatch) {
    conversionHints.push({
      category: 'builtin_agx_bloom',
      line: offsetToLine(lineStarts, postMatch.index),
      snippet: postMatch[0],
      replacement: `environment: { preset: 'studio', bloomStrength: 0.22, bloomThreshold: 1.15, exposure: 1.05 }`,
      details: 'Delete EffectComposer boilerplate — Gelatin 4 executes Reversed-Z HDR, 5-mip Dual-Kawase Bloom, and AgX tone mapping natively in one cinema graph.',
    });
  }

  // 3e. three/tsl / onBeforeCompile / ShaderMaterial -> defineMaterial unified GPU/CPU field
  const shaderMatch = /(?:['"]three\/tsl['"]|\bonBeforeCompile\b|\bMesh(?:Standard|Physical)NodeMaterial\b|\b(?:Raw)?ShaderMaterial\b)/.exec(code);
  if (shaderMatch) {
    conversionHints.push({
      category: 'unified_field_material',
      line: offsetToLine(lineStarts, shaderMatch.index),
      snippet: shaderMatch[0],
      replacement: `defineMaterial('mat', ({ pos, curvature, cavity, fbm, mix, color }) => ({ color: mix(color('#6b5e50'), color('#b5aa9c'), curvature), roughness: fbm(pos.mul(4), 4).mul(0.3).add(0.4) }))`,
      details: 'Single authored field compiles simultaneously to WGSL (WebGPU), GLSL 300 es (WebGL 2), and JIT CPU JS with automatic static-hoist Texture2DArray baking.',
    });
  }

  // 3f. Raycaster -> GPU/Software stablePickId picking
  const rayMatch = /\bRaycaster\b/.exec(code);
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
  const renderMatch = /\b(?:WebGLRenderer|WebGPURenderer|OrbitControls)\b/.exec(code);
  if (renderMatch) {
    conversionHints.push({
      category: 'unified_viewer',
      line: offsetToLine(lineStarts, renderMatch.index),
      snippet: renderMatch[0],
      replacement: `await mountViewer('#app', scene, { quality: 'high', autoFrame: true })`,
      details: 'Replaces renderer, resize observer, DPR clamp, visibility pause, OrbitControls, and AOV hotkeys (0-7) with a single mountViewer() call.',
    });
  }

  // 4. Bundle & Draw-Call Savings Estimator
  let threeKbGz = usesThree || usesR3F || usesTSL ? 175 : 0;
  if (usesTSL) threeKbGz += 85;
  if (/\bOrbitControls\b/.test(code)) threeKbGz += 6;
  if (/\b(?:EffectComposer|UnrealBloomPass)\b/.test(code) || detectedImports.some((s) => s.includes('postprocessing'))) threeKbGz += 18;
  if (/\b(?:GLTFLoader|useGLTF)\b/.test(code)) threeKbGz += 15;
  if (/\b(?:DRACOLoader|KTX2Loader)\b/.test(code)) threeKbGz += 75;
  if (usesR3F) threeKbGz += 65; // React + @react-three/fiber
  if (detectedImports.some((s) => s === '@react-three/drei')) threeKbGz += 35;
  if (threeKbGz === 0 && (preserved.length + lossy.length + unsupported.length > 0)) threeKbGz = 175;

  const gelatinKbGz = 28; // Zero-dep Gelatin 4 JS core gzipped footprint
  const bundleReductionPercent = threeKbGz > 0
    ? Number((((threeKbGz - gelatinKbGz) / threeKbGz) * 100).toFixed(1))
    : 0;

  // Estimate draw calls
  const meshCount = scanMatches(code, /\bnew\s+(?:THREE\.)?(?:Mesh|InstancedMesh|BatchedMesh)\b|<mesh\b/g, lineStarts).count;
  const loopMultiplier = /\bfor\s*\([^)]*<\s*(\d+)/.exec(code);
  const loopExtra = loopMultiplier ? Math.min(200, Math.max(0, Number(loopMultiplier[1]) - 1)) : 0;
  const shadowPassMult = /\bcastShadow\b|\bshadowMap\.enabled\b/.test(code) ? 2 : 1;
  const postPassExtra = /\bEffectComposer\b/.test(code) ? 4 : 0;
  const estimatedThreeDrawCalls = Math.max(1, (Math.max(1, meshCount) + (meshCount > 0 && loopExtra > 0 ? Math.min(loopExtra, 64) : 0)) * shadowPassMult + postPassExtra);

  const layerCount = 1 + (hasTransmission || physMatch ? 1 : 0) + (/\bWater\b|\bOcean\b/.test(code) ? 1 : 0);
  const estimatedGelatinDrawCalls = Math.min(estimatedThreeDrawCalls, layerCount + 1); // 1 indirect draw per layer + composite
  const drawCallReductionPercent = estimatedThreeDrawCalls > estimatedGelatinDrawCalls
    ? Number((((estimatedThreeDrawCalls - estimatedGelatinDrawCalls) / estimatedThreeDrawCalls) * 100).toFixed(1))
    : 0;

  const migrationReadiness = unsupported.length > 0
    ? 'partial'
    : lossy.length > 0
      ? 'guided'
      : 'clean';

  return {
    schema: PORT_CONTRACT_SCHEMA,
    filename,
    framework,
    summary: {
      preservedCount: preserved.length,
      lossyCount: lossy.length,
      unsupportedCount: unsupported.length,
      hintCount: conversionHints.length,
      migrationReadiness,
      detectedImports,
    },
    preserved,
    lossy,
    unsupported,
    conversionHints,
    savings: {
      estimatedThreeBundleKbGz: threeKbGz,
      estimatedGelatinBundleKbGz: gelatinKbGz,
      bundleReductionPercent,
      estimatedThreeDrawCalls,
      estimatedGelatinDrawCalls,
      drawCallReductionPercent,
    },
  };
}
