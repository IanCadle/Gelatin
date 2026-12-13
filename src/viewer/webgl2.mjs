// @gelatin/engine/viewer/webgl2 — Lean WebGL 2 Cinema Compatibility Renderer
// Matches WebGpuCinemaRenderer's public API with physical sky + studio cyclorama,
// Cook-Torrance GGX PBR + curvature wear + cavity AO + anisotropy + clearcoat,
// directional shadow map, animated Gerstner water, instanced foliage, dual-pass glass,
// AgX tone mapping, all 8 AOV modes, GPU pick pass, and full context-loss/dispose safety.

import {
  mat4,
  vec3,
  stablePickId,
  VERTEX_STRIDE_FLOATS,
  VERTEX_STRIDE_BYTES,
} from '../core/index.mjs';
import { resolveBounds } from './camera.mjs';
import {
  normalizeEnvironment,
  normalizeMaterial,
  resolveMaterialForObject,
  unpackCompactScatter,
} from './software.mjs';

export const WEBGL2_AOV_MODES = Object.freeze({
  beauty: 0,
  albedo: 1,
  normal: 2,
  roughness: 3,
  curvature: 4,
  cavity: 5,
  depth: 6,
  pickId: 7,
});

const AOV_NAMES = ['beauty', 'albedo', 'normal', 'roughness', 'curvature', 'cavity', 'depth', 'pickId'];

const LAYER_CODES = {
  opaque: 0,
  cutout: 1,
  water: 2,
  glass: 3,
  wboit: 4,
};

// --- GLSL ES 3.00 Shared Shaders ---

const GLSL_TONEMAP_AND_SKY = /* glsl */ `
vec3 agxToneMap(vec3 col) {
  // Troy Sobotka / Khronos AgX approximation
  const mat3 agxMat = mat3(
    0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104
  );
  const mat3 agxOut = mat3(
    1.19687900512017, -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
    -0.0990297440797205, -0.0989611768448433, 1.15107367264116
  );
  vec3 v = max(agxMat * max(col, vec3(0.0)), vec3(1e-6));
  v = clamp((log2(v) + 12.47393) / (4.026069 + 12.47393), 0.0, 1.0);
  vec3 v2 = v * v;
  vec3 v4 = v2 * v2;
  vec3 poly = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  vec3 outCol = agxOut * poly;
  return clamp(outCol, 0.0, 1.0);
}

vec3 linearToSRGB(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

vec3 evalSky(
  vec3 dir,
  vec3 sunDir,
  vec3 sunColor,
  float sunIntensity,
  vec3 skyZenith,
  vec3 skyHorizon,
  vec3 groundColor,
  float cyclorama
) {
  vec3 d = normalize(dir);
  if (cyclorama > 0.5) {
    float g = smoothstep(-0.38, 0.72, d.y);
    vec3 col = mix(groundColor, skyHorizon, g);
    col = mix(col, skyZenith, smoothstep(0.15, 0.95, d.y) * 0.65);
    // Subtle overhead studio softbox sheen
    float softbox = smoothstep(0.75, 0.96, d.y) * 0.25;
    float keyBox = smoothstep(0.82, 0.97, dot(d, normalize(sunDir))) * 0.35;
    return col + vec3(softbox + keyBox);
  }
  if (d.y >= 0.0) {
    float h = pow(1.0 - clamp(d.y, 0.0, 1.0), 3.2);
    vec3 col = mix(skyZenith, skyHorizon, h);
    float sDot = max(0.0, dot(d, normalize(sunDir)));
    float halo = pow(sDot, 10.0) * 0.42 + pow(sDot, 84.0) * 0.95;
    float disc = smoothstep(0.9988, 0.9997, sDot) * 5.0;
    col += sunColor * (halo + disc) * (sunIntensity * 0.32);
    return col;
  } else {
    float g = pow(clamp(-d.y, 0.0, 1.0), 0.55);
    return mix(skyHorizon, groundColor, g);
  }
}
`;

const SKY_VS = `#version 300 es
precision highp float;
out vec2 v_ndc;
void main() {
  // Fullscreen triangle from gl_VertexID (0, 1, 2)
  vec2 pos = vec2(
    (gl_VertexID == 1) ? 3.0 : -1.0,
    (gl_VertexID == 2) ? 3.0 : -1.0
  );
  v_ndc = pos;
  gl_Position = vec4(pos, 0.99999, 1.0);
}
`;

const SKY_FS = `#version 300 es
precision highp float;
in vec2 v_ndc;
out vec4 fragColor;

uniform mat4 u_invViewProj;
uniform vec3 u_eye;
uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform float u_sunIntensity;
uniform vec3 u_skyZenith;
uniform vec3 u_skyHorizon;
uniform vec3 u_groundColor;
uniform float u_cyclorama;
uniform float u_exposure;
uniform int u_aovMode;
` + GLSL_TONEMAP_AND_SKY + `
void main() {
  if (u_aovMode != 0) {
    fragColor = vec4(0.055, 0.062, 0.085, 1.0);
    return;
  }
  vec4 farP = u_invViewProj * vec4(v_ndc, 1.0, 1.0);
  vec3 worldFar = farP.xyz / max(abs(farP.w), 1e-6) * sign(farP.w);
  vec3 rayDir = normalize(worldFar - u_eye);
  vec3 sky = evalSky(
    rayDir, u_sunDir, u_sunColor, u_sunIntensity,
    u_skyZenith, u_skyHorizon, u_groundColor, u_cyclorama
  );
  vec3 mapped = agxToneMap(sky * u_exposure);
  fragColor = vec4(mapped, 1.0);
}
`;

function buildMainVS(instanced) {
  return `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_attr; // curvature, cavityAO, wind, thickness
${instanced ? `
layout(location = 4) in vec4 a_instRow0;
layout(location = 5) in vec4 a_instRow1;
layout(location = 6) in vec4 a_instRow2;
layout(location = 7) in vec4 a_instMeta; // seed, bend, pickId, tintVar
` : ''}

uniform mat4 u_viewProj;
uniform mat4 u_model;
uniform mat3 u_normalMat;
uniform float u_time;
uniform int u_layer;
uniform float u_windStrength;
uniform vec3 u_windDir;
uniform float u_pickId;

out vec3 v_worldPos;
out vec3 v_worldNormal;
out vec2 v_uv;
out vec4 v_attr;
out float v_linearDepth;
out float v_pickId;
out float v_tintVar;

void applyGerstner(inout vec3 p, inout vec3 n, float t) {
  vec2 xz = p.xz;
  vec3 disp = vec3(0.0);
  vec3 tang = vec3(1.0, 0.0, 0.0);
  vec3 bino = vec3(0.0, 0.0, 1.0);

  vec4 waves[4];
  waves[0] = vec4(0.86, 0.50, 0.065, 1.55);
  waves[1] = vec4(-0.42, 0.90, 0.045, 2.35);
  waves[2] = vec4(0.32, -0.94, 0.030, 3.60);
  waves[3] = vec4(-0.92, -0.38, 0.018, 5.40);

  for (int i = 0; i < 4; i++) {
    vec2 dir = normalize(waves[i].xy);
    float steep = waves[i].z;
    float k = waves[i].w;
    float c = sqrt(9.8 / k);
    float f = k * (dot(dir, xz) - c * t * 0.55);
    float a = steep / k;
    float sf = sin(f);
    float cf = cos(f);

    disp.x += dir.x * (a * cf);
    disp.y += a * sf;
    disp.z += dir.y * (a * cf);

    tang += vec3(-dir.x * dir.x * steep * sf, dir.x * steep * cf, -dir.x * dir.y * steep * sf);
    bino += vec3(-dir.x * dir.y * steep * sf, dir.y * steep * cf, -dir.y * dir.y * steep * sf);
  }
  p += disp;
  n = normalize(cross(bino, tang));
}

void main() {
  vec3 localPos = a_pos;
  vec3 localNormal = a_normal;
  vec3 worldPos;
  vec3 worldNormal;
  float seed = 0.0;
  float bend = 1.0;

  ${instanced ? `
  vec4 lp = vec4(localPos, 1.0);
  worldPos = vec3(dot(a_instRow0, lp), dot(a_instRow1, lp), dot(a_instRow2, lp));
  mat3 m3 = mat3(
    a_instRow0.x, a_instRow1.x, a_instRow2.x,
    a_instRow0.y, a_instRow1.y, a_instRow2.y,
    a_instRow0.z, a_instRow1.z, a_instRow2.z
  );
  float det3 = determinant(m3);
  mat3 nMat = (abs(det3) > 1e-8) ? transpose(inverse(m3)) : mat3(1.0);
  worldNormal = normalize(nMat * localNormal);
  seed = a_instMeta.x;
  bend = a_instMeta.y;
  v_pickId = a_instMeta.z > 0.5 ? a_instMeta.z : u_pickId;
  v_tintVar = a_instMeta.w;
  ` : `
  worldPos = (u_model * vec4(localPos, 1.0)).xyz;
  worldNormal = normalize(u_normalMat * localNormal);
  v_pickId = u_pickId;
  v_tintVar = 0.0;
  `}

  if (u_layer == 2) {
    applyGerstner(worldPos, worldNormal, u_time);
  } else if (a_attr.z > 0.001 && u_windStrength > 0.001) {
    float phase = u_time * 2.2 + seed * 1.73 + worldPos.x * 0.65 + worldPos.z * 0.45;
    float gust = sin(phase) * 0.7 + sin(phase * 2.13 + 0.9) * 0.3;
    float disp = gust * a_attr.z * u_windStrength * bend * 0.28;
    worldPos.xz += u_windDir.xz * disp;
    worldPos.y -= abs(disp) * 0.14;
  }

  vec4 clip = u_viewProj * vec4(worldPos, 1.0);
  v_worldPos = worldPos;
  v_worldNormal = worldNormal;
  v_uv = a_uv;
  v_attr = a_attr;
  v_linearDepth = max(clip.w, 0.0001);
  gl_Position = clip;
}
`;
}

const MAIN_FS = `#version 300 es
precision highp float;

in vec3 v_worldPos;
in vec3 v_worldNormal;
in vec2 v_uv;
in vec4 v_attr;
in float v_linearDepth;
in float v_pickId;
in float v_tintVar;

out vec4 fragColor;

// Camera & environment
uniform vec3 u_eye;
uniform float u_near;
uniform float u_far;
uniform float u_time;
uniform int u_aovMode;
uniform int u_layer;
uniform int u_glassPass; // 0=normal, 1=glass back-face, 2=glass front-face

uniform vec3 u_sunDir;
uniform vec3 u_sunColor;
uniform float u_sunIntensity;
uniform vec3 u_skyZenith;
uniform vec3 u_skyHorizon;
uniform vec3 u_groundColor;
uniform vec3 u_fogColor;
uniform float u_fogDensity;
uniform float u_ambientIntensity;
uniform float u_exposure;
uniform float u_cyclorama;

// Shadow map
uniform sampler2D u_shadowMap;
uniform mat4 u_lightVP;
uniform float u_hasShadow;
uniform vec2 u_shadowTexelSize;

// Material uniforms
uniform vec3 u_albedo;
uniform float u_roughness;
uniform float u_metallic;
uniform vec3 u_emissive;
uniform float u_aoStrength;
uniform float u_curvatureWear;
uniform vec3 u_edgeColor;
uniform float u_cavityDarkening;
uniform float u_anisotropy;
uniform float u_anisotropyRot;
uniform float u_clearcoat;
uniform float u_clearcoatRoughness;
uniform float u_ior;
uniform float u_transmission;
uniform float u_opacity;
uniform float u_thickness;
uniform vec3 u_attenuationColor;
uniform float u_subsurface;

const float PI = 3.14159265359;
` + GLSL_TONEMAP_AND_SKY + `

float distributionGGX(float NdotH, float rough) {
  float a = rough * rough;
  float a2 = a * a;
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-6);
}

float distributionGGXAniso(vec3 N, vec3 H, vec3 T, vec3 B, float ax, float ay) {
  float ToH = dot(T, H);
  float BoH = dot(B, H);
  float NoH = max(dot(N, H), 0.0);
  float d = (ToH * ToH) / (ax * ax) + (BoH * BoH) / (ay * ay) + NoH * NoH;
  return 1.0 / max(PI * ax * ay * d * d, 1e-6);
}

float geometrySmith(float NdotV, float NdotL, float rough) {
  float r = rough + 1.0;
  float k = (r * r) * 0.125;
  float gv = NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
  float gl = NdotL / max(NdotL * (1.0 - k) + k, 1e-5);
  return gv * gl;
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float rough) {
  return F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float sampleShadow(vec3 worldPos, vec3 N, vec3 L) {
  if (u_hasShadow < 0.5) return 1.0;
  float NdotL = max(dot(N, L), 0.0);
  float bias = max(0.0025 * (1.0 - NdotL), 0.0008);
  vec4 lp = u_lightVP * vec4(worldPos + N * 0.015, 1.0);
  vec3 proj = (lp.xyz / max(abs(lp.w), 1e-6)) * 0.5 + 0.5;
  if (proj.x <= 0.01 || proj.x >= 0.99 || proj.y <= 0.01 || proj.y >= 0.99 || proj.z > 1.0) {
    return 1.0;
  }
  // 4-tap PCF shadow filter
  float vis = 0.0;
  vec2 offsets[4];
  offsets[0] = vec2(-0.75, -0.75);
  offsets[1] = vec2( 0.75, -0.75);
  offsets[2] = vec2(-0.75,  0.75);
  offsets[3] = vec2( 0.75,  0.75);
  for (int i = 0; i < 4; i++) {
    float mapD = texture(u_shadowMap, proj.xy + offsets[i] * u_shadowTexelSize).r;
    vis += (proj.z - bias <= mapD) ? 1.0 : 0.0;
  }
  return vis * 0.25;
}

vec3 pickIdToColor(float pidF) {
  uint pid = uint(max(0.0, floor(pidF + 0.5)));
  if (pid == 0u) return vec3(0.05, 0.06, 0.08);
  uint h = (pid ^ 2654435769u) * 73244475u;
  float r = float(64u + (h & 191u)) / 255.0;
  float g = float(64u + ((h >> 8u) & 191u)) / 255.0;
  float b = float(64u + ((h >> 16u) & 191u)) / 255.0;
  return vec3(r, g, b);
}

void main() {
  vec3 N = normalize(v_worldNormal);
  if (!gl_FrontFacing) N = -N;

  // High-frequency water ripple normal detail
  if (u_layer == 2) {
    float r1 = cos(v_worldPos.x * 5.2 + v_worldPos.z * 2.9 + u_time * 2.6) * 0.032;
    float r2 = cos(v_worldPos.x * -3.8 + v_worldPos.z * 6.4 - u_time * 3.1) * 0.025;
    float r3 = sin(v_worldPos.x * 11.0 - v_worldPos.z * 9.5 + u_time * 4.2) * 0.012;
    N = normalize(N + vec3(r1 + r2 + r3, 0.0, r1 * 0.7 - r2 * 1.1 + r3));
  }

  float curvature = clamp(v_attr.x, 0.0, 1.0);
  float cavityRaw = clamp(v_attr.y, 0.0, 1.0);
  float thickness = max(0.05, v_attr.w * u_thickness);

  // Per-instance foliage natural hue/value variation
  vec3 albedo = u_albedo * (1.0 + v_tintVar * vec3(0.12, 0.16, 0.06));
  float edgeWear = clamp(curvature * 1.35, 0.0, 1.0) * u_curvatureWear;
  vec3 baseColor = mix(albedo, u_edgeColor, edgeWear);
  float rough = clamp(u_roughness - edgeWear * 0.12, 0.04, 1.0);
  float metal = clamp(u_metallic, 0.0, 1.0);
  float cavityAO = 1.0 - (1.0 - cavityRaw) * u_cavityDarkening * u_aoStrength;

  // Diagnostic AOV outputs
  if (u_aovMode == 1) {
    fragColor = vec4(linearToSRGB(baseColor), 1.0);
    return;
  } else if (u_aovMode == 2) {
    fragColor = vec4(N * 0.5 + 0.5, 1.0);
    return;
  } else if (u_aovMode == 3) {
    fragColor = vec4(vec3(rough), 1.0);
    return;
  } else if (u_aovMode == 4) {
    fragColor = vec4(vec3(curvature), 1.0);
    return;
  } else if (u_aovMode == 5) {
    fragColor = vec4(vec3(cavityRaw), 1.0);
    return;
  } else if (u_aovMode == 6) {
    float dNorm = clamp(1.0 - log(1.0 + max(0.0, v_linearDepth - u_near)) / log(1.0 + max(1.0, u_far - u_near)), 0.0, 1.0);
    fragColor = vec4(vec3(dNorm), 1.0);
    return;
  } else if (u_aovMode == 7) {
    fragColor = vec4(pickIdToColor(v_pickId), 1.0);
    return;
  }

  vec3 V = normalize(u_eye - v_worldPos);
  vec3 L = normalize(u_sunDir);
  vec3 H = normalize(V + L);

  float NdotV = max(dot(N, V), 0.001);
  float NdotL = max(dot(N, L), 0.0);
  float NdotH = max(dot(N, H), 0.0);
  float VdotH = max(dot(V, H), 0.0);

  vec3 R = reflect(-V, N);
  vec3 envRefl = evalSky(
    R, u_sunDir, u_sunColor, u_sunIntensity,
    u_skyZenith, u_skyHorizon, u_groundColor, u_cyclorama
  );
  // Roughness-based prefilter approximation blending toward hemisphere average
  vec3 hemiColor = mix(u_groundColor, u_skyHorizon, N.y * 0.5 + 0.5);
  vec3 envSpec = mix(envRefl, hemiColor, rough * rough * 0.82);

  float f0Scalar = pow((u_ior - 1.0) / (u_ior + 1.0), 2.0);
  vec3 F0 = mix(vec3(f0Scalar), baseColor, metal);
  vec3 F = fresnelSchlick(VdotH, F0);

  // Isotropic or Anisotropic GGX NDF
  float D;
  if (u_anisotropy > 0.005) {
    vec3 upVec = abs(N.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 T0 = normalize(cross(upVec, N));
    vec3 B0 = cross(N, T0);
    float ca = cos(u_anisotropyRot), sa = sin(u_anisotropyRot);
    vec3 T = T0 * ca + B0 * sa;
    vec3 B = -T0 * sa + B0 * ca;
    float a = rough * rough;
    float aspect = sqrt(1.0 - 0.9 * u_anisotropy);
    float ax = max(0.002, a / aspect);
    float ay = max(0.002, a * aspect);
    D = distributionGGXAniso(N, H, T, B, ax, ay);
  } else {
    D = distributionGGX(NdotH, rough);
  }

  float G = geometrySmith(NdotV, NdotL, rough);
  vec3 specDirect = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);

  // Clearcoat secondary GGX lobe
  vec3 coatSpec = vec3(0.0);
  float coatAtten = 1.0;
  if (u_clearcoat > 0.005) {
    float cRough = clamp(u_clearcoatRoughness, 0.04, 1.0);
    float cD = distributionGGX(NdotH, cRough);
    float cG = geometrySmith(NdotV, NdotL, cRough);
    float cF = 0.04 + 0.96 * pow(1.0 - VdotH, 5.0);
    coatSpec = vec3(u_clearcoat * cD * cG * cF / max(4.0 * NdotV * NdotL, 0.001));
    coatAtten = 1.0 - u_clearcoat * (0.04 + 0.96 * pow(1.0 - NdotV, 5.0));
  }

  float shadow = sampleShadow(v_worldPos, N, L);
  // Soft directional ground-bounce fill opposite sun
  vec3 fillDir = normalize(vec3(-L.x, 0.35, -L.z));
  float NdotFill = max(dot(N, fillDir), 0.0);

  vec3 sunRad = u_sunColor * u_sunIntensity;
  vec3 kD = (vec3(1.0) - F) * (1.0 - metal);

  // Optical glass dual-pass shading
  if (u_glassPass > 0) {
    vec3 absorb = exp(-thickness * (vec3(1.0) - u_attenuationColor) * 1.45);
    float fres = clamp(f0Scalar + (1.0 - f0Scalar) * pow(1.0 - NdotV, 5.0), 0.0, 1.0);
    vec3 glassColor;
    float alpha;
    if (u_glassPass == 1) {
      // Back-face internal tint + subtle grazing internal reflection
      glassColor = u_attenuationColor * envSpec * 0.55 + specDirect * sunRad * 0.35;
      alpha = clamp((1.0 - u_transmission * 0.72) * 0.5 + fres * 0.35, 0.08, 0.65);
    } else {
      // Front-face Fresnel reflection, sharp specular + Beer-Lambert tint + curvature edge glint
      vec3 refl = envRefl * (0.95 + 0.25 * u_clearcoat) + (specDirect + coatSpec) * sunRad * NdotL * 1.35;
      vec3 bodyTint = mix(u_attenuationColor, vec3(1.0), 0.35) * absorb * hemiColor * 0.45;
      glassColor = mix(bodyTint, refl, clamp(fres + 0.14, 0.0, 1.0)) + vec3(edgeWear * 0.25);
      alpha = clamp(mix(1.0 - u_transmission * 0.78, 0.94, fres) + length(specDirect) * 0.06, 0.14, 0.96);
    }
    if (u_fogDensity > 0.0) {
      float fog = 1.0 - exp(-u_fogDensity * v_linearDepth);
      glassColor = mix(glassColor, u_fogColor, fog);
    }
    fragColor = vec4(agxToneMap(glassColor * u_exposure), alpha);
    return;
  }

  vec3 color;
  if (u_layer == 2) {
    // Animated Gerstner Water Surface
    float wf = clamp(0.02 + 0.98 * pow(1.0 - NdotV, 5.0), 0.0, 1.0);
    vec3 shallowTint = baseColor * vec3(0.45, 0.85, 0.92);
    vec3 deepTint = baseColor * vec3(0.08, 0.22, 0.32);
    vec3 waterBody = mix(deepTint, shallowTint, clamp(NdotL * 0.65 + 0.2, 0.0, 1.0));
    float crestFoam = smoothstep(0.08, 0.22, v_worldPos.y) * 0.25;
    color = mix(waterBody, envRefl, wf) + specDirect * sunRad * NdotL * (0.65 + 0.35 * shadow) * 1.35 + vec3(crestFoam);
  } else {
    // Standard PBR + Curvature Edge Glint + Cavity Darkening + Subsurface Scattering
    vec3 direct = (kD * baseColor / PI + specDirect) * sunRad * NdotL * shadow * coatAtten
                + coatSpec * sunRad * NdotL * shadow;
    vec3 fill = (baseColor / PI) * (1.0 - metal) * u_skyHorizon * 0.32 * NdotFill * cavityAO;

    // Ground/sky hemisphere ambient + IBL specular approximation
    vec3 envF = fresnelSchlickRoughness(NdotV, F0, rough);
    vec3 ambDiff = (1.0 - envF) * (1.0 - metal) * baseColor * hemiColor * u_ambientIntensity * cavityAO;
    vec3 ambSpec = envSpec * envF * (1.0 - rough * 0.65) * cavityAO;
    vec3 coatEnv = (u_clearcoat > 0.005)
      ? envRefl * (0.04 + 0.96 * pow(1.0 - NdotV, 5.0)) * u_clearcoat * (1.0 - u_clearcoatRoughness * 0.7) * cavityAO
      : vec3(0.0);

    // Foliage / translucent subsurface scattering
    vec3 sss = vec3(0.0);
    if (u_subsurface > 0.005) {
      float backScatter = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0);
      sss = baseColor * sunRad * u_subsurface * (backScatter * 0.65 + 0.12) * (0.4 + 0.6 * shadow);
    }

    // Subtle curvature edge rim highlight
    vec3 edgeRim = u_edgeColor * edgeWear * (0.12 + 0.30 * pow(1.0 - NdotV, 3.0)) * cavityAO;

    color = direct + fill + ambDiff + ambSpec + coatEnv + sss + edgeRim + u_emissive;
  }

  if (u_fogDensity > 0.0) {
    float fog = 1.0 - exp(-u_fogDensity * v_linearDepth);
    color = mix(color, u_fogColor, fog);
  }

  vec3 mapped = agxToneMap(color * u_exposure);
  fragColor = vec4(mapped, u_opacity);
}
`;

function buildShadowVS(instanced) {
  return `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 3) in vec4 a_attr;
${instanced ? `
layout(location = 4) in vec4 a_instRow0;
layout(location = 5) in vec4 a_instRow1;
layout(location = 6) in vec4 a_instRow2;
layout(location = 7) in vec4 a_instMeta;
` : ''}

uniform mat4 u_lightVP;
uniform mat4 u_model;
uniform float u_time;
uniform float u_windStrength;
uniform vec3 u_windDir;

void main() {
  vec3 worldPos;
  float seed = 0.0;
  float bend = 1.0;
  ${instanced ? `
  vec4 lp = vec4(a_pos, 1.0);
  worldPos = vec3(dot(a_instRow0, lp), dot(a_instRow1, lp), dot(a_instRow2, lp));
  seed = a_instMeta.x;
  bend = a_instMeta.y;
  ` : `
  worldPos = (u_model * vec4(a_pos, 1.0)).xyz;
  `}
  if (a_attr.z > 0.001 && u_windStrength > 0.001) {
    float phase = u_time * 2.2 + seed * 1.73 + worldPos.x * 0.65 + worldPos.z * 0.45;
    float disp = (sin(phase) * 0.7 + sin(phase * 2.13 + 0.9) * 0.3) * a_attr.z * u_windStrength * bend * 0.28;
    worldPos.xz += u_windDir.xz * disp;
  }
  gl_Position = u_lightVP * vec4(worldPos, 1.0);
}
`;
}

const SHADOW_FS = `#version 300 es
precision highp float;
void main() {}
`;

function buildPickVS(instanced) {
  return `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 3) in vec4 a_attr;
${instanced ? `
layout(location = 4) in vec4 a_instRow0;
layout(location = 5) in vec4 a_instRow1;
layout(location = 6) in vec4 a_instRow2;
layout(location = 7) in vec4 a_instMeta;
` : ''}

uniform mat4 u_viewProj;
uniform mat4 u_model;
uniform float u_time;
uniform float u_windStrength;
uniform vec3 u_windDir;
uniform float u_pickId;

flat out uint v_pickId;

void main() {
  vec3 worldPos;
  float seed = 0.0;
  float bend = 1.0;
  ${instanced ? `
  vec4 lp = vec4(a_pos, 1.0);
  worldPos = vec3(dot(a_instRow0, lp), dot(a_instRow1, lp), dot(a_instRow2, lp));
  seed = a_instMeta.x;
  bend = a_instMeta.y;
  float pidF = a_instMeta.z > 0.5 ? a_instMeta.z : u_pickId;
  v_pickId = uint(max(0.0, floor(pidF + 0.5)));
  ` : `
  worldPos = (u_model * vec4(a_pos, 1.0)).xyz;
  v_pickId = uint(max(0.0, floor(u_pickId + 0.5)));
  `}
  if (a_attr.z > 0.001 && u_windStrength > 0.001) {
    float phase = u_time * 2.2 + seed * 1.73 + worldPos.x * 0.65 + worldPos.z * 0.45;
    float disp = (sin(phase) * 0.7 + sin(phase * 2.13 + 0.9) * 0.3) * a_attr.z * u_windStrength * bend * 0.28;
    worldPos.xz += u_windDir.xz * disp;
  }
  gl_Position = u_viewProj * vec4(worldPos, 1.0);
}
`;
}

const PICK_FS = `#version 300 es
precision highp float;
flat in uint v_pickId;
out vec4 fragColor;
void main() {
  float r = float(v_pickId & 255u) / 255.0;
  float g = float((v_pickId >> 8u) & 255u) / 255.0;
  float b = float((v_pickId >> 16u) & 255u) / 255.0;
  fragColor = vec4(r, g, b, 1.0);
}
`;

// --- Matrix Helpers ---

function computeNormalMat3ColumnMajor(m) {
  // Inverse-transpose of upper-left 3x3 of column-major mat4, returned column-major Float32Array(9)
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const c10 = -(a01 * a22 - a02 * a21);
  const c11 = a00 * a22 - a02 * a20;
  const c12 = -(a00 * a21 - a01 * a20);
  const c20 = a01 * a12 - a02 * a11;
  const c21 = -(a00 * a12 - a02 * a10);
  const c22 = a00 * a11 - a01 * a10;

  const det = a00 * c00 + a01 * c01 + a02 * c02;
  const inv = Math.abs(det) > 1e-12 ? 1 / det : 1;

  // Column-major 3x3 of cofactor matrix
  return new Float32Array([
    c00 * inv, c10 * inv, c20 * inv,
    c01 * inv, c11 * inv, c21 * inv,
    c02 * inv, c12 * inv, c22 * inv,
  ]);
}

function packInterleavedMesh(mesh) {
  const pos = mesh.positions;
  const nrm = mesh.normals;
  const uv = mesh.uvs;
  const attr = mesh.attributes;
  const vCount = mesh.vertexCount ?? Math.floor(pos.length / 3);
  const verts = new Float32Array(vCount * VERTEX_STRIDE_FLOATS);

  for (let v = 0; v < vCount; v++) {
    const dst = v * VERTEX_STRIDE_FLOATS;
    verts[dst]     = pos[v * 3];
    verts[dst + 1] = pos[v * 3 + 1];
    verts[dst + 2] = pos[v * 3 + 2];
    if (nrm) {
      verts[dst + 3] = nrm[v * 3];
      verts[dst + 4] = nrm[v * 3 + 1];
      verts[dst + 5] = nrm[v * 3 + 2];
    } else {
      verts[dst + 3] = 0; verts[dst + 4] = 1; verts[dst + 5] = 0;
    }
    if (uv) {
      verts[dst + 6] = uv[v * 2];
      verts[dst + 7] = uv[v * 2 + 1];
    }
    if (attr) {
      verts[dst + 8]  = attr[v * 4];
      verts[dst + 9]  = attr[v * 4 + 1];
      verts[dst + 10] = attr[v * 4 + 2];
      verts[dst + 11] = attr[v * 4 + 3];
    } else {
      verts[dst + 8] = 0;
      verts[dst + 9] = 1;
      verts[dst + 10] = 0;
      verts[dst + 11] = 1;
    }
  }

  const indices = mesh.indices instanceof Uint32Array
    ? mesh.indices
    : new Uint32Array(mesh.indices);
  return { vertices: verts, indices, indexCount: mesh.indexCount ?? indices.length };
}

// --- WebGl2FallbackRenderer ---

export class WebGl2FallbackRenderer {
  constructor(canvasOrOpts = null, opts = {}) {
    if (canvasOrOpts && typeof canvasOrOpts.getContext === 'function') {
      this.canvas = canvasOrOpts;
      this.opts = opts;
    } else {
      this.canvas = null;
      this.opts = canvasOrOpts || opts || {};
    }

    this.backend = 'webgl2';
    this.gl = null;
    this.width = 1;
    this.height = 1;
    this.dpr = 1;
    this.aovMode = 'beauty';
    this.aovCode = 0;
    this.shadowSize = this.opts.shadowSize ?? 1024;
    this.environment = normalizeEnvironment(this.opts.environment);

    this._contextLost = false;
    this._disposed = false;
    this._rawScene = null;
    this._lastCamera = null;
    this._lastTime = 0;

    // Scene state
    this._meshCache = new Map();
    this._objects = [];
    this._objectById = new Map();
    this._instancedGroups = [];
    this._idMap = new Map();
    this._sceneBounds = resolveBounds(null);

    // GL resource tracking for leak-free teardown & context restoration
    this._programs = new Set();
    this._buffers = new Set();
    this._vaos = new Set();
    this._textures = new Set();
    this._fbos = new Set();
    this._rbos = new Set();
    this._sceneBuffers = [];
    this._sceneVaos = [];

    // Core GPU pipeline objects
    this._skyProg = null;
    this._skyVao = null;
    this._mainProg = null;
    this._mainInstProg = null;
    this._shadowProg = null;
    this._shadowInstProg = null;
    this._pickProg = null;
    this._pickInstProg = null;

    this._shadowFbo = null;
    this._shadowTex = null;
    this._pickFbo = null;
    this._pickColorTex = null;
    this._pickDepthRbo = null;
    this._pickW = 0;
    this._pickH = 0;

    this._onContextLost = null;
    this._onContextRestored = null;

    this._telemetry = {
      backend: 'webgl2',
      width: 1,
      height: 1,
      dpr: 1,
      drawCalls: 0,
      triangles: 0,
      instances: 0,
      frameTimeMs: 0,
      fps: 0,
      aovMode: 'beauty',
      contextLost: false,
    };
  }

  async init(canvas = null, opts = {}) {
    if (canvas && typeof canvas.getContext === 'function') {
      this.canvas = canvas;
    }
    this.opts = { ...this.opts, ...opts };
    if (!this.canvas) {
      throw new Error('WebGl2FallbackRenderer.init requires an HTMLCanvasElement');
    }

    const gl = this.canvas.getContext('webgl2', {
      antialias: this.opts.antialias !== false,
      alpha: false,
      depth: true,
      stencil: false,
      preserveDrawingBuffer: true,
      powerPreference: this.opts.powerPreference ?? 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL 2 context unavailable');
    }
    this.gl = gl;
    this.width = Math.max(1, this.canvas.width || 300);
    this.height = Math.max(1, this.canvas.height || 150);

    this._setupContextListeners();
    this._initCorePipelines();

    if (this._rawScene) {
      this._uploadSceneToGPU(this._rawScene);
    }
    return this;
  }

  capabilities() {
    const gl = this.gl;
    return {
      backend: 'webgl2',
      instancing: true,
      shadows: Boolean(this._shadowFbo),
      floatTextures: Boolean(gl?.getExtension('EXT_color_buffer_float')),
      maxTextureSize: gl ? gl.getParameter(gl.MAX_TEXTURE_SIZE) : 0,
      maxVertexAttribs: gl ? gl.getParameter(gl.MAX_VERTEX_ATTRIBS) : 0,
      computePasses: false,
      aovModes: [...AOV_NAMES],
    };
  }

  _setupContextListeners() {
    if (!this.canvas || typeof this.canvas.addEventListener !== 'function') return;
    this._removeContextListeners();
    this._onContextLost = (e) => {
      e.preventDefault();
      this._contextLost = true;
      this._telemetry.contextLost = true;
      // Handles are invalid after context loss; clear tracked sets without calling gl.delete*
      this._programs.clear();
      this._buffers.clear();
      this._vaos.clear();
      this._textures.clear();
      this._fbos.clear();
      this._rbos.clear();
      this._sceneBuffers = [];
      this._sceneVaos = [];
      this._meshCache.clear();
      this._shadowFbo = null;
      this._shadowTex = null;
      this._pickFbo = null;
      this._pickColorTex = null;
      this._pickDepthRbo = null;
      this._pickW = 0;
      this._pickH = 0;
    };
    this._onContextRestored = () => {
      if (this._disposed) return;
      this._contextLost = false;
      this._telemetry.contextLost = false;
      this._initCorePipelines();
      if (this._rawScene) {
        this._uploadSceneToGPU(this._rawScene);
      }
      if (this._lastCamera) {
        this.render(this._lastCamera, this._lastTime);
      }
    };
    this.canvas.addEventListener('webglcontextlost', this._onContextLost, false);
    this.canvas.addEventListener('webglcontextrestored', this._onContextRestored, false);
  }

  _removeContextListeners() {
    if (!this.canvas || typeof this.canvas.removeEventListener !== 'function') return;
    if (this._onContextLost) {
      this.canvas.removeEventListener('webglcontextlost', this._onContextLost, false);
      this._onContextLost = null;
    }
    if (this._onContextRestored) {
      this.canvas.removeEventListener('webglcontextrestored', this._onContextRestored, false);
      this._onContextRestored = null;
    }
  }

  _compileShader(type, source) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`WebGL2 shader compile failed:\n${log}`);
    }
    return shader;
  }

  _createProgram(vsSrc, fsSrc, uniformNames) {
    const gl = this.gl;
    const vs = this._compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSrc);
    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program);
      gl.deleteProgram(program);
      throw new Error(`WebGL2 program link failed:\n${log}`);
    }
    this._programs.add(program);
    const uniforms = {};
    for (const name of uniformNames) {
      uniforms[name] = gl.getUniformLocation(program, name);
    }
    return { program, uniforms };
  }

  _initCorePipelines() {
    const gl = this.gl;
    if (!gl) return;

    const mainUniforms = [
      'u_viewProj', 'u_model', 'u_normalMat', 'u_time', 'u_layer', 'u_windStrength', 'u_windDir', 'u_pickId',
      'u_eye', 'u_near', 'u_far', 'u_aovMode', 'u_glassPass',
      'u_sunDir', 'u_sunColor', 'u_sunIntensity', 'u_skyZenith', 'u_skyHorizon', 'u_groundColor',
      'u_fogColor', 'u_fogDensity', 'u_ambientIntensity', 'u_exposure', 'u_cyclorama',
      'u_shadowMap', 'u_lightVP', 'u_hasShadow', 'u_shadowTexelSize',
      'u_albedo', 'u_roughness', 'u_metallic', 'u_emissive', 'u_aoStrength',
      'u_curvatureWear', 'u_edgeColor', 'u_cavityDarkening',
      'u_anisotropy', 'u_anisotropyRot', 'u_clearcoat', 'u_clearcoatRoughness',
      'u_ior', 'u_transmission', 'u_opacity', 'u_thickness', 'u_attenuationColor', 'u_subsurface',
    ];

    this._skyProg = this._createProgram(SKY_VS, SKY_FS, [
      'u_invViewProj', 'u_eye', 'u_sunDir', 'u_sunColor', 'u_sunIntensity',
      'u_skyZenith', 'u_skyHorizon', 'u_groundColor', 'u_cyclorama', 'u_exposure', 'u_aovMode',
    ]);
    this._skyVao = gl.createVertexArray();
    this._vaos.add(this._skyVao);

    this._mainProg = this._createProgram(buildMainVS(false), MAIN_FS, mainUniforms);
    this._mainInstProg = this._createProgram(buildMainVS(true), MAIN_FS, mainUniforms);

    const shadowUniforms = ['u_lightVP', 'u_model', 'u_time', 'u_windStrength', 'u_windDir'];
    this._shadowProg = this._createProgram(buildShadowVS(false), SHADOW_FS, shadowUniforms);
    this._shadowInstProg = this._createProgram(buildShadowVS(true), SHADOW_FS, shadowUniforms);

    const pickUniforms = ['u_viewProj', 'u_model', 'u_time', 'u_windStrength', 'u_windDir', 'u_pickId'];
    this._pickProg = this._createProgram(buildPickVS(false), PICK_FS, pickUniforms);
    this._pickInstProg = this._createProgram(buildPickVS(true), PICK_FS, pickUniforms);

    this._initShadowMap();
  }

  _initShadowMap() {
    const gl = this.gl;
    if (!gl || this.shadowSize <= 0) return;

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24,
      this.shadowSize, this.shadowSize, 0,
      gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, tex, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);

    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);

    if (status === gl.FRAMEBUFFER_COMPLETE) {
      this._shadowTex = tex;
      this._shadowFbo = fbo;
      this._textures.add(tex);
      this._fbos.add(fbo);
    } else {
      gl.deleteTexture(tex);
      gl.deleteFramebuffer(fbo);
      this._shadowTex = null;
      this._shadowFbo = null;
    }
  }

  _ensurePickFbo(w, h) {
    const gl = this.gl;
    if (!gl) return false;
    if (this._pickFbo && this._pickW === w && this._pickH === h) return true;

    if (this._pickFbo) {
      gl.deleteFramebuffer(this._pickFbo);
      this._fbos.delete(this._pickFbo);
    }
    if (this._pickColorTex) {
      gl.deleteTexture(this._pickColorTex);
      this._textures.delete(this._pickColorTex);
    }
    if (this._pickDepthRbo) {
      gl.deleteRenderbuffer(this._pickDepthRbo);
      this._rbos.delete(this._pickDepthRbo);
    }

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const rbo = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, rbo);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rbo);

    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);

    if (ok) {
      this._pickFbo = fbo;
      this._pickColorTex = tex;
      this._pickDepthRbo = rbo;
      this._pickW = w;
      this._pickH = h;
      this._fbos.add(fbo);
      this._textures.add(tex);
      this._rbos.add(rbo);
      return true;
    }
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(tex);
    gl.deleteRenderbuffer(rbo);
    this._pickFbo = null;
    this._pickColorTex = null;
    this._pickDepthRbo = null;
    return false;
  }

  _deleteSceneResources() {
    const gl = this.gl;
    if (gl && !this._contextLost) {
      for (const vao of this._sceneVaos) {
        gl.deleteVertexArray(vao);
        this._vaos.delete(vao);
      }
      for (const buf of this._sceneBuffers) {
        gl.deleteBuffer(buf);
        this._buffers.delete(buf);
      }
    }
    this._sceneVaos = [];
    this._sceneBuffers = [];
    this._meshCache.clear();
    this._objects = [];
    this._objectById.clear();
    this._instancedGroups = [];
    this._idMap.clear();
  }

  _uploadMesh(mesh) {
    if (this._meshCache.has(mesh)) return this._meshCache.get(mesh);
    const gl = this.gl;
    const { vertices, indices, indexCount } = packInterleavedMesh(mesh);

    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    this._bindStandardVertexLayout(gl);
    gl.bindVertexArray(null);

    this._buffers.add(vbo);
    this._buffers.add(ibo);
    this._vaos.add(vao);
    this._sceneBuffers.push(vbo, ibo);
    this._sceneVaos.push(vao);

    const gpuMesh = { vbo, ibo, vao, indexCount, triangleCount: Math.floor(indexCount / 3) };
    this._meshCache.set(mesh, gpuMesh);
    return gpuMesh;
  }

  _bindStandardVertexLayout(gl) {
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, VERTEX_STRIDE_BYTES, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, VERTEX_STRIDE_BYTES, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, VERTEX_STRIDE_BYTES, 32);
  }

  setScene(scene) {
    this._rawScene = scene;
    if (!this.gl || this._contextLost) return;
    this._uploadSceneToGPU(scene);
  }

  _uploadSceneToGPU(scene) {
    this._deleteSceneResources();
    if (!scene) return;

    const gl = this.gl;
    let rawObjects;
    let sceneMaterials = null;
    let rawScatters = [];

    if (Array.isArray(scene)) {
      rawObjects = scene;
    } else if (scene.positions && scene.indices) {
      rawObjects = [{ id: scene.id ?? 'mesh_0', mesh: scene }];
    } else {
      rawObjects = scene.objects ?? scene.nodes ?? [];
      sceneMaterials = scene.materials ?? null;
      rawScatters = scene.scatters ?? scene.foliage ?? [];
      if (scene.environment || scene.env) {
        this.environment = normalizeEnvironment(scene.environment ?? scene.env);
      }
    }

    this._sceneBounds = resolveBounds(scene);

    for (let i = 0; i < rawObjects.length; i++) {
      const obj = rawObjects[i];
      if (!obj || !obj.mesh) continue;
      const id = String(obj.id ?? obj.name ?? `obj_${i}`);
      const pickId = (obj.pickId >>> 0) || stablePickId(id);
      const material = resolveMaterialForObject(obj, sceneMaterials);
      const layer = obj.layer ?? material.layer ?? (material.transmission > 0.05 ? 'glass' : 'opaque');
      const matrix = obj.matrix
        ? new Float32Array(obj.matrix)
        : mat4.fromTRS(obj.transform?.pos, obj.transform?.rot, obj.transform?.scale, obj.transform?.quat);
      const normalMat = computeNormalMat3ColumnMajor(matrix);
      const gpuMesh = this._uploadMesh(obj.mesh);

      const entry = {
        id,
        name: obj.name ?? id,
        pickId,
        layer,
        layerCode: LAYER_CODES[layer] ?? 0,
        materialIndex: obj.materialIndex ?? i,
        materialId: obj.materialId ?? (typeof obj.material === 'string' ? obj.material : null),
        material,
        matrix,
        normalMat,
        visible: obj.visible !== false,
        castShadow: obj.castShadow !== false,
        gpuMesh,
        objectIndex: i,
      };
      this._objects.push(entry);
      this._objectById.set(id, entry);
      this._idMap.set(pickId, { id, name: entry.name, layer, objectIndex: i });
    }

    // Build GPU instanced scatter/foliage batches (drawElementsInstanced)
    for (let s = 0; s < rawScatters.length; s++) {
      const sc = rawScatters[s];
      if (!sc || sc.visible === false) continue;
      const id = String(sc.id ?? sc.name ?? `scatter_${s}`);
      const pickId = (sc.pickId >>> 0) || stablePickId(id);
      const archetypes = sc.archetypes ?? (sc.mesh ? [sc.mesh] : []);
      if (!archetypes.length) continue;

      let records = sc.records;
      if (!records && (sc.buffer || sc.compactBuffer)) {
        records = unpackCompactScatter(sc.buffer ?? sc.compactBuffer);
      }
      const baseMat = resolveMaterialForObject(sc, sceneMaterials);
      const layer = sc.layer ?? baseMat.layer ?? 'cutout';
      this._idMap.set(pickId, { id, name: sc.name ?? id, layer, objectIndex: -1 - s, isScatter: true });

      // Bucket records by (archetypeId, materialId) for minimal draw calls
      const buckets = new Map();
      if (records && records.length) {
        for (let r = 0; r < records.length; r++) {
          const rec = records[r];
          const aIdx = rec.archetypeId ?? 0;
          const mIdx = rec.materialId ?? 0;
          const key = `${aIdx}:${mIdx}`;
          if (!buckets.has(key)) buckets.set(key, { aIdx, mIdx, list: [] });
          buckets.get(key).list.push(rec);
        }
      } else if (sc.matrices && sc.matrices.length >= 16) {
        const count = Math.floor(sc.matrices.length / 16);
        const list = [];
        for (let r = 0; r < count; r++) {
          list.push({
            matrix: new Float32Array(sc.matrices.buffer, sc.matrices.byteOffset + r * 64, 16),
            seed: r,
            bend: 0.5,
          });
        }
        buckets.set('0:0', { aIdx: 0, mIdx: 0, list });
      }

      for (const { aIdx, mIdx, list } of buckets.values()) {
        const mesh = archetypes[aIdx] ?? archetypes[0];
        if (!mesh || !list.length) continue;
        const gpuMesh = this._uploadMesh(mesh);
        const count = list.length;
        const instData = new Float32Array(count * 16); // 4 vec4s = 64 bytes per instance

        for (let i = 0; i < count; i++) {
          const rec = list[i];
          const m = rec.matrix ?? mat4.fromTRS(
            rec.pos ?? [0, 0, 0],
            rec.rot ?? [0, 0, 0],
            typeof rec.scale === 'number' ? [rec.scale, rec.scale, rec.scale] : (rec.scale ?? [1, 1, 1]),
            rec.quat ?? null
          );
          const o = i * 16;
          // 3x4 affine rows
          instData[o + 0] = m[0]; instData[o + 1] = m[4]; instData[o + 2]  = m[8];  instData[o + 3]  = m[12];
          instData[o + 4] = m[1]; instData[o + 5] = m[5]; instData[o + 6]  = m[9];  instData[o + 7]  = m[13];
          instData[o + 8] = m[2]; instData[o + 9] = m[6]; instData[o + 10] = m[10]; instData[o + 11] = m[14];
          const seed = rec.seed ?? i;
          const tint = (((seed * 2654435761) >>> 0) / 4294967295) * 2 - 1;
          instData[o + 12] = seed;
          instData[o + 13] = rec.bend ?? 0.5;
          instData[o + 14] = pickId;
          instData[o + 15] = tint;
        }

        const instVbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
        gl.bufferData(gl.ARRAY_BUFFER, instData, gl.STATIC_DRAW);

        const instVao = gl.createVertexArray();
        gl.bindVertexArray(instVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, gpuMesh.vbo);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gpuMesh.ibo);
        this._bindStandardVertexLayout(gl);

        gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
        for (let loc = 0; loc < 4; loc++) {
          gl.enableVertexAttribArray(4 + loc);
          gl.vertexAttribPointer(4 + loc, 4, gl.FLOAT, false, 64, loc * 16);
          gl.vertexAttribDivisor(4 + loc, 1);
        }
        gl.bindVertexArray(null);

        this._buffers.add(instVbo);
        this._vaos.add(instVao);
        this._sceneBuffers.push(instVbo);
        this._sceneVaos.push(instVao);

        const mat = (Array.isArray(sc.materials) && sc.materials[mIdx])
          ? normalizeMaterial(sc.materials[mIdx], layer)
          : baseMat;

        this._instancedGroups.push({
          id,
          pickId,
          layer,
          layerCode: LAYER_CODES[layer] ?? 1,
          material: mat,
          gpuMesh,
          vao: instVao,
          count,
          castShadow: sc.castShadow !== false,
        });
      }
    }
  }

  updateMaterial(idOrIndex, patch) {
    if (!patch || typeof patch !== 'object') return false;
    let updated = false;
    for (const obj of this._objects) {
      const match =
        obj.id === idOrIndex ||
        obj.name === idOrIndex ||
        obj.materialId === idOrIndex ||
        obj.materialIndex === idOrIndex ||
        obj.objectIndex === idOrIndex;
      if (match) {
        obj.material = normalizeMaterial({ ...obj.material, ...patch }, patch.layer ?? obj.layer);
        if (patch.layer) {
          obj.layer = patch.layer;
          obj.layerCode = LAYER_CODES[patch.layer] ?? 0;
        }
        updated = true;
      }
    }
    for (const grp of this._instancedGroups) {
      if (grp.id === idOrIndex) {
        grp.material = normalizeMaterial({ ...grp.material, ...patch }, patch.layer ?? grp.layer);
        updated = true;
      }
    }
    return updated;
  }

  updateTransform(idOrIndex, transformOrMatrix) {
    const obj = typeof idOrIndex === 'number'
      ? this._objects[idOrIndex]
      : this._objectById.get(String(idOrIndex));
    if (!obj || !transformOrMatrix) return false;

    if (ArrayBuffer.isView(transformOrMatrix) || Array.isArray(transformOrMatrix)) {
      obj.matrix = new Float32Array(transformOrMatrix);
    } else {
      obj.matrix = mat4.fromTRS(
        transformOrMatrix.pos,
        transformOrMatrix.rot,
        transformOrMatrix.scale,
        transformOrMatrix.quat
      );
    }
    obj.normalMat = computeNormalMat3ColumnMajor(obj.matrix);
    return true;
  }

  setEnvironment(envPatch) {
    if (typeof envPatch === 'string') {
      this.environment = normalizeEnvironment(envPatch);
    } else {
      this.environment = normalizeEnvironment({ ...this.environment, ...envPatch });
    }
  }

  setAOVMode(mode) {
    if (typeof mode === 'number') {
      const idx = Math.max(0, Math.min(AOV_NAMES.length - 1, mode | 0));
      this.aovCode = idx;
      this.aovMode = AOV_NAMES[idx];
    } else if (typeof mode === 'string' && mode in WEBGL2_AOV_MODES) {
      this.aovMode = mode;
      this.aovCode = WEBGL2_AOV_MODES[mode];
    }
    this._telemetry.aovMode = this.aovMode;
  }

  resize(width, height, dpr = 1) {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    if (this.canvas) {
      if (this.canvas.width !== w) this.canvas.width = w;
      if (this.canvas.height !== h) this.canvas.height = h;
    }
    this._telemetry.width = w;
    this._telemetry.height = h;
    this._telemetry.dpr = dpr;
  }

  _computeLightVP() {
    const b = this._sceneBounds;
    const r = Math.max(b.radius || 5, 2.0) * 1.4;
    const c = b.center;
    const sunDir = this.environment.sunDirection;
    const lightEye = [
      c[0] + sunDir[0] * r * 2.5,
      c[1] + sunDir[1] * r * 2.5,
      c[2] + sunDir[2] * r * 2.5,
    ];
    const up = Math.abs(sunDir[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
    const lView = mat4.lookAt(lightEye, c, up);
    const lProj = mat4.orthoGL(-r, r, -r, r, 0.1, r * 6.0);
    return mat4.multiply(lProj, lView);
  }

  _bindCommonMainUniforms(prog, cam, lightVP, timeSec) {
    const gl = this.gl;
    const u = prog.uniforms;
    const env = this.environment;

    gl.uniformMatrix4fv(u.u_viewProj, false, cam.viewProjGL);
    gl.uniform3fv(u.u_eye, cam.eye);
    gl.uniform1f(u.u_near, cam.near ?? 0.05);
    gl.uniform1f(u.u_far, cam.far ?? 1000);
    gl.uniform1f(u.u_time, timeSec);
    gl.uniform1i(u.u_aovMode, this.aovCode);
    gl.uniform1f(u.u_windStrength, env.windStrength);
    gl.uniform3fv(u.u_windDir, env.windDir);

    gl.uniform3fv(u.u_sunDir, env.sunDirection);
    gl.uniform3fv(u.u_sunColor, env.sunColor);
    gl.uniform1f(u.u_sunIntensity, env.sunIntensity);
    gl.uniform3fv(u.u_skyZenith, env.skyZenith);
    gl.uniform3fv(u.u_skyHorizon, env.skyHorizon);
    gl.uniform3fv(u.u_groundColor, env.groundColor);
    gl.uniform3fv(u.u_fogColor, env.fogColor);
    gl.uniform1f(u.u_fogDensity, env.fogDensity);
    gl.uniform1f(u.u_ambientIntensity, env.ambientIntensity);
    gl.uniform1f(u.u_exposure, env.exposure);
    gl.uniform1f(u.u_cyclorama, env.cyclorama ? 1.0 : 0.0);

    gl.uniformMatrix4fv(u.u_lightVP, false, lightVP);
    gl.uniform1f(u.u_hasShadow, this._shadowTex ? 1.0 : 0.0);
    gl.uniform2f(u.u_shadowTexelSize, 1 / this.shadowSize, 1 / this.shadowSize);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._shadowTex);
    gl.uniform1i(u.u_shadowMap, 0);
  }

  _bindMaterialUniforms(u, mat, layerCode, glassPass) {
    const gl = this.gl;
    gl.uniform1i(u.u_layer, layerCode);
    gl.uniform1i(u.u_glassPass, glassPass);
    gl.uniform3fv(u.u_albedo, mat.albedo);
    gl.uniform1f(u.u_roughness, mat.roughness);
    gl.uniform1f(u.u_metallic, mat.metallic);
    gl.uniform3fv(u.u_emissive, mat.emissive);
    gl.uniform1f(u.u_aoStrength, mat.aoStrength);
    gl.uniform1f(u.u_curvatureWear, mat.curvatureWear);
    gl.uniform3fv(u.u_edgeColor, mat.edgeColor);
    gl.uniform1f(u.u_cavityDarkening, mat.cavityDarkening);
    gl.uniform1f(u.u_anisotropy, mat.anisotropy);
    gl.uniform1f(u.u_anisotropyRot, mat.anisotropyRotation);
    gl.uniform1f(u.u_clearcoat, mat.clearcoat);
    gl.uniform1f(u.u_clearcoatRoughness, mat.clearcoatRoughness);
    gl.uniform1f(u.u_ior, mat.ior);
    gl.uniform1f(u.u_transmission, mat.transmission);
    gl.uniform1f(u.u_opacity, mat.opacity);
    gl.uniform1f(u.u_thickness, mat.thickness);
    gl.uniform3fv(u.u_attenuationColor, mat.attenuationColor);
    gl.uniform1f(u.u_subsurface, mat.subsurface);
  }

  render(camera, timeSec = 0) {
    if (this._disposed || this._contextLost || !this.gl) return;
    const t0 = performance.now();
    const gl = this.gl;
    this._lastCamera = camera;
    this._lastTime = timeSec;

    let drawCalls = 0;
    let triangles = 0;
    let instances = 0;

    const lightVP = this._computeLightVP();

    // --- 1. Directional Shadow Map Pass ---
    if (this._shadowFbo && this.aovCode === 0) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._shadowFbo);
      gl.viewport(0, 0, this.shadowSize, this.shadowSize);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.depthFunc(gl.LEQUAL);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);

      gl.useProgram(this._shadowProg.program);
      const su = this._shadowProg.uniforms;
      gl.uniformMatrix4fv(su.u_lightVP, false, lightVP);
      gl.uniform1f(su.u_time, timeSec);
      gl.uniform1f(su.u_windStrength, this.environment.windStrength);
      gl.uniform3fv(su.u_windDir, this.environment.windDir);

      for (const obj of this._objects) {
        if (!obj.visible || !obj.castShadow || obj.layer === 'water' || obj.layer === 'glass') continue;
        gl.uniformMatrix4fv(su.u_model, false, obj.matrix);
        gl.bindVertexArray(obj.gpuMesh.vao);
        gl.drawElements(gl.TRIANGLES, obj.gpuMesh.indexCount, gl.UNSIGNED_INT, 0);
        drawCalls++;
        triangles += obj.gpuMesh.triangleCount;
      }

      if (this._instancedGroups.length) {
        gl.useProgram(this._shadowInstProg.program);
        const siu = this._shadowInstProg.uniforms;
        gl.uniformMatrix4fv(siu.u_lightVP, false, lightVP);
        gl.uniform1f(siu.u_time, timeSec);
        gl.uniform1f(siu.u_windStrength, this.environment.windStrength);
        gl.uniform3fv(siu.u_windDir, this.environment.windDir);
        gl.disable(gl.CULL_FACE);

        for (const grp of this._instancedGroups) {
          if (!grp.castShadow) continue;
          gl.bindVertexArray(grp.vao);
          gl.drawElementsInstanced(gl.TRIANGLES, grp.gpuMesh.indexCount, gl.UNSIGNED_INT, 0, grp.count);
          drawCalls++;
          triangles += grp.gpuMesh.triangleCount * grp.count;
        }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    // --- 2. Main Canvas Setup & Physical Sky / Studio Cyclorama Pass ---
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.width, this.height);
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.clearDepth(1.0);
    gl.clearColor(0.05, 0.06, 0.08, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(this._skyProg.program);
    const skyU = this._skyProg.uniforms;
    const invVP = mat4.invert(camera.viewProjGL);
    gl.uniformMatrix4fv(skyU.u_invViewProj, false, invVP);
    gl.uniform3fv(skyU.u_eye, camera.eye);
    gl.uniform3fv(skyU.u_sunDir, this.environment.sunDirection);
    gl.uniform3fv(skyU.u_sunColor, this.environment.sunColor);
    gl.uniform1f(skyU.u_sunIntensity, this.environment.sunIntensity);
    gl.uniform3fv(skyU.u_skyZenith, this.environment.skyZenith);
    gl.uniform3fv(skyU.u_skyHorizon, this.environment.skyHorizon);
    gl.uniform3fv(skyU.u_groundColor, this.environment.groundColor);
    gl.uniform1f(skyU.u_cyclorama, this.environment.cyclorama ? 1.0 : 0.0);
    gl.uniform1f(skyU.u_exposure, this.environment.exposure);
    gl.uniform1i(skyU.u_aovMode, this.aovCode);
    gl.bindVertexArray(this._skyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    drawCalls++;

    // --- 3. Opaque, Cutout & Animated Water Pass ---
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);

    const glassObjects = [];
    const wboitObjects = [];

    gl.useProgram(this._mainProg.program);
    this._bindCommonMainUniforms(this._mainProg, camera, lightVP, timeSec);
    const mu = this._mainProg.uniforms;

    for (const obj of this._objects) {
      if (!obj.visible) continue;
      if (obj.layer === 'glass' || obj.material.transmission > 0.05) {
        glassObjects.push(obj);
        continue;
      }
      if (obj.layer === 'wboit' || obj.material.opacity < 0.98) {
        wboitObjects.push(obj);
        continue;
      }

      if (obj.material.doubleSided || obj.layer === 'cutout' || obj.layer === 'water') {
        gl.disable(gl.CULL_FACE);
      } else {
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
      }

      gl.uniformMatrix4fv(mu.u_model, false, obj.matrix);
      gl.uniformMatrix3fv(mu.u_normalMat, false, obj.normalMat);
      gl.uniform1f(mu.u_pickId, obj.pickId);
      this._bindMaterialUniforms(mu, obj.material, obj.layerCode, 0);

      gl.bindVertexArray(obj.gpuMesh.vao);
      gl.drawElements(gl.TRIANGLES, obj.gpuMesh.indexCount, gl.UNSIGNED_INT, 0);
      drawCalls++;
      triangles += obj.gpuMesh.triangleCount;
      instances++;
    }

    // --- 4. Instanced Foliage / Scatter Pass (drawElementsInstanced) ---
    if (this._instancedGroups.length) {
      gl.useProgram(this._mainInstProg.program);
      this._bindCommonMainUniforms(this._mainInstProg, camera, lightVP, timeSec);
      const miu = this._mainInstProg.uniforms;

      for (const grp of this._instancedGroups) {
        if (grp.material.doubleSided || grp.layer === 'cutout') {
          gl.disable(gl.CULL_FACE);
        } else {
          gl.enable(gl.CULL_FACE);
          gl.cullFace(gl.BACK);
        }
        gl.uniform1f(miu.u_pickId, grp.pickId);
        this._bindMaterialUniforms(miu, grp.material, grp.layerCode, 0);
        gl.bindVertexArray(grp.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, grp.gpuMesh.indexCount, gl.UNSIGNED_INT, 0, grp.count);
        drawCalls++;
        triangles += grp.gpuMesh.triangleCount * grp.count;
        instances += grp.count;
      }
    }

    // --- 5. Dual-Pass Optical Glass & Semi-Transparent Pass ---
    if (glassObjects.length || wboitObjects.length) {
      const eye = camera.eye;
      const distSq = (o) =>
        (o.matrix[12] - eye[0]) ** 2 + (o.matrix[13] - eye[1]) ** 2 + (o.matrix[14] - eye[2]) ** 2;
      glassObjects.sort((a, b) => distSq(b) - distSq(a));
      wboitObjects.sort((a, b) => distSq(b) - distSq(a));

      gl.useProgram(this._mainProg.program);
      this._bindCommonMainUniforms(this._mainProg, camera, lightVP, timeSec);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);

      // Dual-pass glass: back faces first, then front faces!
      for (const obj of glassObjects) {
        gl.uniformMatrix4fv(mu.u_model, false, obj.matrix);
        gl.uniformMatrix3fv(mu.u_normalMat, false, obj.normalMat);
        gl.uniform1f(mu.u_pickId, obj.pickId);
        gl.bindVertexArray(obj.gpuMesh.vao);

        gl.enable(gl.CULL_FACE);
        // Pass 1: back faces
        gl.cullFace(gl.FRONT);
        this._bindMaterialUniforms(mu, obj.material, obj.layerCode, this.aovCode === 0 ? 1 : 0);
        gl.drawElements(gl.TRIANGLES, obj.gpuMesh.indexCount, gl.UNSIGNED_INT, 0);
        drawCalls++;
        triangles += obj.gpuMesh.triangleCount;

        // Pass 2: front faces
        gl.cullFace(gl.BACK);
        this._bindMaterialUniforms(mu, obj.material, obj.layerCode, this.aovCode === 0 ? 2 : 0);
        gl.drawElements(gl.TRIANGLES, obj.gpuMesh.indexCount, gl.UNSIGNED_INT, 0);
        drawCalls++;
        triangles += obj.gpuMesh.triangleCount;
        instances++;
      }

      // Semi-transparent WBOIT/translucent objects
      gl.disable(gl.CULL_FACE);
      for (const obj of wboitObjects) {
        gl.uniformMatrix4fv(mu.u_model, false, obj.matrix);
        gl.uniformMatrix3fv(mu.u_normalMat, false, obj.normalMat);
        gl.uniform1f(mu.u_pickId, obj.pickId);
        this._bindMaterialUniforms(mu, obj.material, obj.layerCode, 0);
        gl.bindVertexArray(obj.gpuMesh.vao);
        gl.drawElements(gl.TRIANGLES, obj.gpuMesh.indexCount, gl.UNSIGNED_INT, 0);
        drawCalls++;
        triangles += obj.gpuMesh.triangleCount;
        instances++;
      }

      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.cullFace(gl.BACK);
    }

    gl.bindVertexArray(null);

    const frameTimeMs = performance.now() - t0;
    this._telemetry.drawCalls = drawCalls;
    this._telemetry.triangles = triangles;
    this._telemetry.instances = instances;
    this._telemetry.frameTimeMs = frameTimeMs;
    this._telemetry.fps = frameTimeMs > 0 ? Math.min(240, 1000 / Math.max(frameTimeMs, 1)) : 60;
  }

  /**
   * Pixel-exact GPU pick at (x, y) in canvas backing-pixel coordinates (or CSS coords scaled if opts.css).
   */
  async pickAt(x, y, camera = this._lastCamera) {
    if (this._disposed || this._contextLost || !this.gl || !camera) return null;
    const gl = this.gl;
    if (!this._ensurePickFbo(this.width, this.height)) return null;

    const px = Math.max(0, Math.min(this.width - 1, Math.floor(x)));
    const py = Math.max(0, Math.min(this.height - 1, Math.floor(y)));
    const glY = this.height - 1 - py;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this._pickFbo);
    gl.viewport(0, 0, this.width, this.height);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(px, glY, 1, 1);
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.depthFunc(gl.LEQUAL);
    gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(this._pickProg.program);
    const pu = this._pickProg.uniforms;
    gl.uniformMatrix4fv(pu.u_viewProj, false, camera.viewProjGL);
    gl.uniform1f(pu.u_time, this._lastTime);
    gl.uniform1f(pu.u_windStrength, this.environment.windStrength);
    gl.uniform3fv(pu.u_windDir, this.environment.windDir);

    for (const obj of this._objects) {
      if (!obj.visible) continue;
      if (obj.material.doubleSided || obj.layer === 'glass' || obj.layer === 'water' || obj.layer === 'cutout') {
        gl.disable(gl.CULL_FACE);
      } else {
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
      }
      gl.uniformMatrix4fv(pu.u_model, false, obj.matrix);
      gl.uniform1f(pu.u_pickId, obj.pickId);
      gl.bindVertexArray(obj.gpuMesh.vao);
      gl.drawElements(gl.TRIANGLES, obj.gpuMesh.indexCount, gl.UNSIGNED_INT, 0);
    }

    if (this._instancedGroups.length) {
      gl.useProgram(this._pickInstProg.program);
      const piu = this._pickInstProg.uniforms;
      gl.uniformMatrix4fv(piu.u_viewProj, false, camera.viewProjGL);
      gl.uniform1f(piu.u_time, this._lastTime);
      gl.uniform1f(piu.u_windStrength, this.environment.windStrength);
      gl.uniform3fv(piu.u_windDir, this.environment.windDir);
      gl.disable(gl.CULL_FACE);

      for (const grp of this._instancedGroups) {
        gl.uniform1f(piu.u_pickId, grp.pickId);
        gl.bindVertexArray(grp.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, grp.gpuMesh.indexCount, gl.UNSIGNED_INT, 0, grp.count);
      }
    }

    const pixel = new Uint8Array(4);
    gl.readPixels(px, glY, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);

    gl.disable(gl.SCISSOR_TEST);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const pickId = (pixel[0] | (pixel[1] << 8) | (pixel[2] << 16)) >>> 0;
    if (!pickId) return null;
    const meta = this._idMap.get(pickId) ?? { id: `pick_${pickId}`, name: `pick_${pickId}`, layer: 'opaque', objectIndex: -1 };
    return {
      pickId,
      id: meta.id,
      name: meta.name,
      layer: meta.layer,
      objectIndex: meta.objectIndex,
      x: px,
      y: py,
    };
  }

  getTelemetry() {
    return {
      ...this._telemetry,
      capabilities: this.capabilities(),
    };
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._removeContextListeners();

    const gl = this.gl;
    if (gl && !this._contextLost) {
      for (const vao of this._vaos) gl.deleteVertexArray(vao);
      for (const buf of this._buffers) gl.deleteBuffer(buf);
      for (const tex of this._textures) gl.deleteTexture(tex);
      for (const fbo of this._fbos) gl.deleteFramebuffer(fbo);
      for (const rbo of this._rbos) gl.deleteRenderbuffer(rbo);
      for (const prog of this._programs) gl.deleteProgram(prog);
    }

    this._vaos.clear();
    this._buffers.clear();
    this._textures.clear();
    this._fbos.clear();
    this._rbos.clear();
    this._programs.clear();
    this._sceneBuffers = [];
    this._sceneVaos = [];
    this._meshCache.clear();
    this._objects = [];
    this._objectById.clear();
    this._instancedGroups = [];
    this._idMap.clear();
    this._rawScene = null;
    this._lastCamera = null;
    this.gl = null;
  }
}
