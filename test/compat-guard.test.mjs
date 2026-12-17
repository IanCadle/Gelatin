import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import {
  collectApiSurface,
  compareApiSurfaces,
  extractDtsSurface,
  parseSemver,
  runCompatCli,
} from '../scripts/check-compat.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const BASELINE = JSON.parse(fs.readFileSync(path.join(ROOT, 'scripts', 'api-surface.json'), 'utf8'));

test('compat guard: live repository holds cleanly against locked v1.x baseline', async () => {
  const current = await collectApiSurface(ROOT);
  const report = compareApiSurfaces(BASELINE, current);
  assert.equal(report.ok, true, `Expected zero breaking changes, got:\n${report.breaking.join('\n')}`);
  assert.equal(report.breaking.length, 0);
  assert.equal(current.subpaths.length >= 24, true);
  assert.equal(current.abi.WASM_ABI_VERSION, BASELINE.abi.WASM_ABI_VERSION);
});

test('compat guard: detects removed subpath, removed/mutated export, removed member, required option & ABI break on same major', async () => {
  const base = await collectApiSurface(ROOT);
  const broken = structuredClone(base);

  // 1. Remove a subpath export
  broken.subpaths = broken.subpaths.filter((s) => s !== './testing');
  // 2. Remove a runtime export & mutate typeof of another
  delete broken.runtimeExports['.'].mountViewer;
  broken.runtimeExports['.'].createScene = 'object';
  // 3. Remove a ViewerHandle method & turn an optional MountViewerOptions key required & add a required input property
  const viewerDts = broken.dts['types/viewer.d.ts'];
  viewerDts.types.ViewerHandle = viewerDts.types.ViewerHandle.filter((m) => m !== 'compactMemory');
  viewerDts.types.MountViewerOptions = viewerDts.types.MountViewerOptions.map((m) => (m === 'trackVram?' ? 'trackVram' : m));
  viewerDts.types.MountViewerOptions.push('brandNewRequiredFlag');
  // 4. Bump WASM ABI version on 1.x
  broken.abi.WASM_ABI_VERSION = base.abi.WASM_ABI_VERSION + 1;

  const report = compareApiSurfaces(base, broken);
  assert.equal(report.ok, false);
  const joined = report.breaking.join('\n');
  assert.match(joined, /Removed package\.json subpath export "\.\/testing"/);
  assert.match(joined, /Removed runtime export "mountViewer"/);
  assert.match(joined, /Changed runtime export "createScene".*typeof/);
  assert.match(joined, /Removed member "ViewerHandle\.compactMemory"/);
  assert.match(joined, /Made optional member "MountViewerOptions\.trackVram" required/);
  assert.match(joined, /Added new REQUIRED input property "MountViewerOptions\.brandNewRequiredFlag"/);
  assert.match(joined, /Changed ABI constant "WASM_ABI_VERSION"/);
});

test('compat guard: allows backwards-compatible additive changes on same major & enforces CHANGELOG on major bump', async () => {
  const base = await collectApiSurface(ROOT);
  const additive = structuredClone(base);
  additive.version = '1.6.0';
  additive.hasChangelogForVersion = true;
  additive.subpaths.push('./future');
  additive.runtimeExports['.'].newHelperFn = 'function';
  additive.dts['types/viewer.d.ts'].types.MountViewerOptions.push('newOptionalFlag?');
  additive.dts['types/viewer.d.ts'].types.ViewerHandle.push('newViewerMethod');

  const okReport = compareApiSurfaces(base, additive);
  assert.equal(okReport.ok, true, `Additive changes must pass:\n${okReport.breaking.join('\n')}`);
  assert.ok(okReport.additions.length >= 4);

  // Missing CHANGELOG entry for a version bump must fail even on additive changes
  const noChangelog = structuredClone(additive);
  noChangelog.hasChangelogForVersion = false;
  const noLogReport = compareApiSurfaces(base, noChangelog);
  assert.equal(noLogReport.ok, false);
  assert.match(noLogReport.breaking.join('\n'), /CHANGELOG\.md/);
});

test('compat guard: --update refuses breaking changes on same major; --update-major refuses without major bump', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-compat-'));
  try {
    const fakeBaselinePath = path.join(tmpDir, 'api-surface.json');
    const fakeBaseline = structuredClone(BASELINE);
    // Pretend an old export existed in baseline that is now missing in current repo
    fakeBaseline.runtimeExports['.'].removedLegacyExport = 'function';
    fs.writeFileSync(fakeBaselinePath, JSON.stringify(fakeBaseline, null, 2));

    const resUpdate = await runCompatCli(['--update'], { rootDir: ROOT, baselinePath: fakeBaselinePath });
    assert.equal(resUpdate.exitCode, 1, '--update must refuse to overwrite baseline when breaking changes exist on same major');

    const resMajor = await runCompatCli(['--update-major'], { rootDir: ROOT, baselinePath: fakeBaselinePath });
    assert.equal(resMajor.exitCode, 1, '--update-major must refuse when package.json major has not been bumped');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('compat guard: extractDtsSurface and parseSemver handle edge cases cleanly', () => {
  assert.deepEqual(parseSemver('1.5.0'), { major: 1, minor: 5, patch: 0, raw: '1.5.0' });
  assert.equal(parseSemver('not-a-version'), null);
  const parsed = extractDtsSurface(`
    export interface SampleOptions {
      /** nested object must not leak inner keys as top-level members */
      nested?: {
        innerOnly: number;
      };
      readonly flag?: boolean;
      requiredKey: string;
    }
    export declare function runSample(opts?: SampleOptions): void;
  `);
  assert.deepEqual(parsed.symbols, ['SampleOptions', 'runSample']);
  assert.deepEqual(parsed.types.SampleOptions, ['flag?', 'nested?', 'requiredKey']);
});
