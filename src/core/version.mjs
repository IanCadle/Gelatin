// Package version & runtime build metadata (`@gelatin/engine/core`).

/** Current `@gelatin/engine` package SemVer string. */
export const ENGINE_VERSION = '1.7.3';

/** Returns a fresh build metadata snapshot for telemetry, diagnostics, and bug reports. */
export function getBuildInfo() {
  return {
    name: '@gelatin/engine',
    version: ENGINE_VERSION,
    wasmAbiVersion: 7,
  };
}
