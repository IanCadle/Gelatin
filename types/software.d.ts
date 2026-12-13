// The software renderer by itself, exported by `@gelatin/engine`: pictures without a page or a graphics card.
import type { RenderCameraInput, RenderSceneInput } from './gpu.js';
import type { CameraState, CoverageAnalysisOptions, CoverageReport, RenderSoftwareOptions, SoftwareRenderResult } from './viewer.js';

/** Deterministic zero-GPU CPU software rasterizer for offline verification, stills, and AI visual checks. */
export declare function renderSoftware(
  scene: RenderSceneInput | null,
  camera?: RenderCameraInput | CameraState | null,
  opts?: RenderSoftwareOptions,
): SoftwareRenderResult;

/** Compute per-object viewport pixel coverage, occlusion, and edge-clipping diagnostics from `pickIds`. */
export declare function analyzeCoverage(
  pickIds: Uint32Array,
  idMap?: Map<number, unknown> | RenderSceneInput | readonly unknown[] | Record<string, unknown> | null,
  opts?: CoverageAnalysisOptions,
): CoverageReport;
