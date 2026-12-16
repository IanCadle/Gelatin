/**
 * @module @gelatin/engine/fx/trail
 * Zero-GC camera-facing or fixed-up dynamic ribbon trails streaming in-place
 * via `viewer.updateMeshVertices` (`0` index/pipeline rebuilds).
 */

import type { ColorInput, MaterialBlendPreset, MeshData, Vec3Input } from './core.js';
import type { ExternalTextureSource } from './gpu.js';
import type { ViewerHandle } from './viewer.js';

export type RibbonTrailWidthSpec = number | ((age01: number) => number);
export type RibbonTrailColorSpec = ColorInput | readonly [number, number, number, number] | ((age01: number) => ColorInput | readonly [number, number, number, number]);

export interface RibbonTrailOptions {
  /** Scene object id (auto-generated when omitted). */
  id?: string;
  /** Maximum ring-buffer control points (default `64`, minimum `2`). */
  maxPoints?: number;
  /** Point lifetime in seconds, or `Infinity` for persistent trails (default `0.6`). */
  lifetime?: number;
  /** Minimum world-space distance in metres before a new point is accepted (default `0.05`). */
  minDistance?: number;
  /** Ribbon width in metres, or a `(age01: number) => number` taper callback (default `0.15`). */
  width?: RibbonTrailWidthSpec;
  /** Base ribbon colour or `(age01: number) => ColorInput` gradient callback (default `'#ffffff'`). */
  color?: RibbonTrailColorSpec;
  /** Base material opacity (default `1`). */
  opacity?: number;
  /** Camera-facing billboarding when `true`, or fixed `up` ribbon when `false` (default `true`). */
  billboard?: boolean;
  /** Fixed ribbon up axis used when `billboard: false` (default `[0, 1, 0]`). */
  up?: Vec3Input;
  /** UV mapping mode along the trail: `'stretch'` (0..1) or `'tile'` by arc length (default `'stretch'`). */
  uvMode?: 'stretch' | 'tile';
  /** World-space metres per U tile when `uvMode: 'tile'` (default `1.0`). */
  uvTileLength?: number;
  /** UV scroll speed in U units per second (default `0`). */
  uvScrollSpeed?: number;
  /** Material blend preset (`'normal'`, `'additive'`, etc.; default `'normal'`). */
  blending?: MaterialBlendPreset;
  /** Enable depth testing (default `true`). */
  depthTest?: boolean;
  /** Enable depth writing (default `false`). */
  depthWrite?: boolean;
  /** Optional texture map applied along the ribbon. */
  texture?: ExternalTextureSource;
}

export interface RibbonTrailEmitOptions {
  /** Force point insertion even when closer than `minDistance`. */
  force?: boolean;
  /** Optional per-point ribbon width override in metres. */
  width?: number;
  /** Optional per-point colour override. */
  color?: ColorInput | readonly [number, number, number, number];
}

export interface RibbonTrailHandle {
  readonly id: string;
  readonly mesh: MeshData;
  readonly activeCount: number;
  readonly visible: boolean;
  emit(pos: Vec3Input | { x: number; y: number; z: number }, opts?: RibbonTrailEmitOptions | null): boolean;
  step(dt?: number): number;
  clear(): void;
  setVisible(visible: boolean): void;
  dispose(): void;
}

/**
 * Create a dynamic camera-facing (or fixed-up) ribbon trail backed by a zero-GC ring buffer
 * streaming in-place through `viewer.updateMeshVertices()`.
 */
export declare function createRibbonTrail(viewer: ViewerHandle | null | undefined, opts?: RibbonTrailOptions): RibbonTrailHandle;
