import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  createGelatinReact, isAbortError, mountViewerWithAbort, useGelatinViewer,
} from '../src/react/index.mjs';
import * as testingMod from '../scripts/chrome.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const readText = (rel) => fs.readFileSync(path.join(ROOT, rel), 'utf8');

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function flushMicrotasks(ticks = 6) {
  let p = Promise.resolve();
  for (let i = 0; i < ticks; i++) p = p.then(() => Promise.resolve());
  return p;
}

/** Minimal faithful React 18/19 hook runner supporting SSR (no effects) and StrictMode double-invoke. */
function createMiniReact({ ssr = false } = {}) {
  let cursor = 0;
  const states = [];
  const refs = [];
  const effects = [];
  const pendingEffects = [];
  let onStateChange = null;

  const depsChanged = (prev, next) => {
    if (!prev || !next) return true;
    if (prev.length !== next.length) return true;
    for (let i = 0; i < prev.length; i++) if (!Object.is(prev[i], next[i])) return true;
    return false;
  };

  const react = {
    useState(init) {
      const idx = cursor++;
      if (!(idx in states)) states[idx] = typeof init === 'function' ? init() : init;
      const setState = (next) => {
        const prev = states[idx];
        const value = typeof next === 'function' ? next(prev) : next;
        if (!Object.is(prev, value)) {
          states[idx] = value;
          onStateChange?.();
        }
      };
      return [states[idx], setState];
    },
    useRef(init) {
      const idx = cursor++;
      if (!(idx in refs)) refs[idx] = { current: init };
      return refs[idx];
    },
    useEffect(fn, deps) {
      const idx = cursor++;
      if (ssr) return;
      const prev = effects[idx];
      if (!prev || depsChanged(prev.deps, deps)) {
        pendingEffects.push({ idx, fn, deps });
      }
    },
    createElement(type, props, ...children) {
      return { type, props: props ?? {}, children };
    },
  };

  const runPendingEffects = ({ strictDoubleInvoke = false } = {}) => {
    while (pendingEffects.length) {
      const item = pendingEffects.shift();
      const prev = effects[item.idx];
      if (prev?.cleanup) prev.cleanup();
      const cleanup1 = item.fn();
      if (strictDoubleInvoke) {
        if (typeof cleanup1 === 'function') cleanup1();
        const cleanup2 = item.fn();
        effects[item.idx] = { deps: item.deps, cleanup: typeof cleanup2 === 'function' ? cleanup2 : null };
      } else {
        effects[item.idx] = { deps: item.deps, cleanup: typeof cleanup1 === 'function' ? cleanup1 : null };
      }
    }
  };

  return {
    react,
    render(fn, { strictDoubleInvoke = false, assignRef = null } = {}) {
      cursor = 0;
      const out = fn();
      const hostRef = out?.children?.[0]?.props?.ref ?? out?.props?.ref;
      if (assignRef && hostRef) hostRef.current = assignRef;
      if (!ssr) runPendingEffects({ strictDoubleInvoke });
      return out;
    },
    unmount() {
      for (const eff of effects) {
        if (eff?.cleanup) eff.cleanup();
      }
      effects.length = 0;
      pendingEffects.length = 0;
    },
    setOnStateChange(cb) { onStateChange = cb; },
  };
}

function makeFakeViewer(id, backend = 'webgpu') {
  const calls = { disposed: 0, scenes: [], environments: [], aovs: [] };
  return {
    id,
    backend,
    calls,
    setScene(scene, opts) { calls.scenes.push({ scene, opts }); return Promise.resolve(scene); },
    setEnvironment(env) { calls.environments.push(env); },
    setAOVMode(aov) { calls.aovs.push(aov); },
    dispose() { calls.disposed++; },
  };
}

test('package.json declares sideEffects: false, ./react & ./testing exports, published harness files, and zero runtime dependencies', () => {
  const pkg = JSON.parse(readText('package.json'));

  assert.strictEqual(pkg.sideEffects, false, 'package.json must set "sideEffects": false');
  assert.equal(pkg.dependencies, undefined, 'core package must have zero runtime dependencies');

  assert.deepEqual(pkg.exports['./react'], {
    types: './types/react.d.ts',
    import: './src/react/index.mjs',
    default: './src/react/index.mjs',
  });
  assert.deepEqual(pkg.exports['./testing'], {
    types: './types/testing.d.ts',
    import: './scripts/chrome.mjs',
    default: './scripts/chrome.mjs',
  });

  for (const key of ['./react', './testing']) {
    const entry = pkg.exports[key];
    assert.ok(fs.existsSync(path.join(ROOT, entry.import)), `${key}.import missing: ${entry.import}`);
    assert.ok(fs.existsSync(path.join(ROOT, entry.types)), `${key}.types missing: ${entry.types}`);
  }

  assert.ok(pkg.files.includes('scripts/chrome.mjs'), 'package.json files must include scripts/chrome.mjs');
  assert.ok(pkg.files.includes('scripts/frames.mjs'), 'package.json files must include scripts/frames.mjs');
});

test('AGENTS.md encodes Locked Policy R1, v4.0 code-splitting, and zero-silent-failure standards', () => {
  const agents = readText('AGENTS.md');
  assert.doesNotMatch(agents, /The renderer may not ask for optional WebGPU features or special page headers\./);
  assert.match(agents, /Locked Policy R1/);
  for (const feature of [
    'texture-compression-bc',
    'texture-compression-etc2',
    'texture-compression-astc',
    'subgroups',
    'shader-f16',
    'primitive_index',
  ]) {
    assert.ok(agents.includes(feature), `AGENTS.md must name optional feature "${feature}"`);
  }
  assert.match(agents, /baseline WGSL 1\.0 twin/i);
  assert.match(agents, /force-disabled/i);
  assert.match(agents, /"sideEffects": false/);
  assert.match(agents, /SSR-safe/);
  assert.match(agents, /Zero silent failures/i);
  assert.match(agents, /@gelatin\/engine\/react/);
  assert.match(agents, /@gelatin\/engine\/testing/);
});

test('@gelatin/engine/testing exports chrome harness & cross-process GPU mutex cleanly without launching Chrome', async () => {
  for (const name of [
    'ROOT', 'DEFAULT_GPU_LOCK_PATH', 'sleep', 'flag', 'option',
    'isPidAlive', 'acquireGpuLock', 'withGpuLock', 'serve', 'openChrome',
  ]) {
    assert.ok(name in testingMod, `@gelatin/engine/testing missing export "${name}"`);
  }

  assert.equal(testingMod.isPidAlive(process.pid), true);
  assert.equal(testingMod.isPidAlive(-1), false);

  const lockDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gelatin-dx-lock-'));
  const lockPath = path.join(lockDir, 'gpu.lock');
  try {
    const val = await testingMod.withGpuLock((lock) => {
      assert.equal(lock.lockPath, lockPath);
      assert.equal(lock.released, false);
      assert.equal(fs.existsSync(lockPath), true);
      return 42;
    }, { lockPath, label: 'dx-test' });
    assert.equal(val, 42);
    assert.equal(fs.existsSync(lockPath), false, 'lockfile must be cleaned up after withGpuLock');

    await assert.rejects(
      testingMod.withGpuLock(() => { throw new Error('boom'); }, { lockPath, label: 'dx-err' }),
      /boom/,
    );
    assert.equal(fs.existsSync(lockPath), false, 'lockfile must be released even when callback throws');
  } finally {
    fs.rmSync(lockDir, { recursive: true, force: true });
  }

  const srv = await testingMod.serve({ pages: { '/ping.txt': 'pong' }, coopCoep: true });
  try {
    const res = await fetch(`${srv.url}ping.txt`);
    assert.equal(res.status, 200);
    assert.equal(await res.text(), 'pong');
    assert.equal(res.headers.get('cross-origin-opener-policy'), 'same-origin');
    assert.equal(res.headers.get('cross-origin-embedder-policy'), 'require-corp');
  } finally {
    srv.close();
  }
});

test('@gelatin/engine/react is strictly SSR-safe in a clean Node process with no window, document, or Worker', () => {
  const reactModUrl = pathToFileURL(path.join(ROOT, 'src/react/index.mjs')).href;
  const script = `
    import assert from 'node:assert/strict';
    assert.equal(typeof globalThis.window, 'undefined');
    assert.equal(typeof globalThis.document, 'undefined');
    assert.equal(typeof globalThis.Worker, 'undefined');

    const mod = await import(${JSON.stringify(reactModUrl)});
    const ssrReact = {
      useState(init) { return [typeof init === 'function' ? init() : init, () => {}]; },
      useRef(init) { return { current: init }; },
      useEffect() { /* SSR does not execute effects */ },
      createElement(type, props, ...children) { return { type, props, children }; },
    };

    const { GelatinCanvas } = mod.createGelatinReact(ssrReact);
    const el = GelatinCanvas({
      id: 'viewport',
      className: 'canvas-host',
      'aria-label': '3D preview',
      quality: 'high',
      shadows: true,
      scene: { objects: [] },
      fallback: 'Loading 3D...',
    });

    assert.equal(el.type, 'div');
    assert.equal(el.props.id, 'viewport');
    assert.equal(el.props.className, 'canvas-host');
    assert.equal(el.props['aria-label'], '3D preview');
    assert.equal('quality' in el.props, false, 'viewer props must not leak onto DOM div');
    assert.equal('shadows' in el.props, false, 'viewer props must not leak onto DOM div');
    assert.equal('scene' in el.props, false, 'scene prop must not leak onto DOM div');
    assert.equal(el.children[0]?.props?.['data-gelatin-canvas-host'], '');
    assert.deepEqual(el.children[1]?.children, ['Loading 3D...']);

    await assert.rejects(() => mod.mountViewerWithAbort('#app'), /SSR|document is undefined/i);
    assert.equal(await mod.mountViewerWithAbort('#app', null, { signal: AbortSignal.abort() }), null);
    assert.equal(typeof globalThis.window, 'undefined');
    assert.equal(typeof globalThis.document, 'undefined');
    assert.equal(typeof globalThis.Worker, 'undefined');
  `;

  execFileSync(process.execPath, ['--input-type=module', '-e', script], {
    cwd: ROOT,
    stdio: 'pipe',
  });
});

test('mountViewerWithAbort handles pre-abort, mid-flight StrictMode abort, AbortError, and real errors', async () => {
  assert.equal(isAbortError(new DOMException('aborted', 'AbortError')), true);
  assert.equal(isAbortError({ name: 'AbortError' }), true);
  assert.equal(isAbortError(new Error('other')), false);
  assert.equal(isAbortError(null), false);

  // 1. Pre-aborted signal must not call mount at all
  let called = 0;
  const pre = await mountViewerWithAbort({}, null, {
    signal: AbortSignal.abort(),
    mount: async () => { called++; return makeFakeViewer('never'); },
  });
  assert.equal(pre, null);
  assert.equal(called, 0);

  // 2. Mid-flight abort where mount resolves late -> handle disposed immediately, resolves null
  const ac1 = new AbortController();
  const d1 = deferred();
  let seenSignal = null;
  const p1 = mountViewerWithAbort({}, { id: 's1' }, {
    signal: ac1.signal,
    mount: async (_el, _scene, opts) => {
      seenSignal = opts.signal;
      return d1.promise;
    },
  });
  await flushMicrotasks();
  assert.equal(seenSignal, ac1.signal);
  ac1.abort();
  const lateViewer = makeFakeViewer('late');
  d1.resolve(lateViewer);
  assert.equal(await p1, null);
  assert.equal(lateViewer.calls.disposed, 1, 'late-resolving viewer must be disposed when aborted');

  // 3. Mid-flight abort where mount rejects with AbortError -> resolves null
  const ac2 = new AbortController();
  const p2 = mountViewerWithAbort({}, null, {
    signal: ac2.signal,
    mount: async () => { throw new DOMException('cancelled', 'AbortError'); },
  });
  assert.equal(await p2, null);

  // 4. Genuine error when NOT aborted must propagate (zero silent failure)
  await assert.rejects(
    () => mountViewerWithAbort({}, null, {
      mount: async () => { throw new Error('WebGPU init failed'); },
    }),
    /WebGPU init failed/,
  );

  // 5. Missing container throws clearly
  await assert.rejects(() => mountViewerWithAbort(null), /requires a container/i);
});

test('useGelatinViewer & createGelatinReact survive React 18/19 StrictMode double-mount and sync live props without remounting', async () => {
  // Invalid React arguments must fail loudly
  assert.throws(() => createGelatinReact(null), TypeError);
  assert.throws(() => createGelatinReact({ useEffect() {}, useRef() {}, useState() {} }), TypeError);
  assert.throws(() => useGelatinViewer({}, { current: null }), TypeError);

  const prevDoc = globalThis.document;
  globalThis.document = {};
  try {
    const mini = createMiniReact();
    const { GelatinCanvas } = createGelatinReact(mini.react);
    const mounts = [];
    const readyEvents = [];
    const errorEvents = [];

    const mockMount = async (_container, scene, opts) => {
      const gate = deferred();
      mounts.push({ scene, opts, gate });
      return gate.promise;
    };

    const sceneA = { id: 'sceneA' };
    const sceneB = { id: 'sceneB' };
    const hostEl = { tagName: 'DIV' };
    let props = {
      scene: sceneA,
      environment: 'studio',
      aov: 'beauty',
      mount: mockMount,
      onReady: (v) => readyEvents.push(v.id),
      onError: (e) => errorEvents.push(e.message),
      fallback: 'loading',
    };

    // StrictMode mount: runs mount1 -> cleanup1 (aborts mount1) -> mount2
    const el1 = mini.render(() => GelatinCanvas(props), { strictDoubleInvoke: true, assignRef: hostEl });
    assert.deepEqual(el1.children[1]?.children, ['loading']);
    await flushMicrotasks();
    assert.equal(mounts.length, 2, 'StrictMode double-invoke should issue 2 mounts');
    assert.equal(mounts[0].opts.signal.aborted, true, 'first StrictMode mount signal must be aborted');
    assert.equal(mounts[1].opts.signal.aborted, false, 'second StrictMode mount signal must stay active');

    // Update environment while mount #2 is still pending -> should reconcile right after mount #2 resolves!
    props = { ...props, environment: 'sunset' };
    mini.render(() => GelatinCanvas(props));

    // Resolve aborted mount #1 first -> must dispose immediately and NOT fire onReady
    const staleViewer = makeFakeViewer('v1');
    mounts[0].gate.resolve(staleViewer);
    await flushMicrotasks();
    assert.equal(staleViewer.calls.disposed, 1, 'aborted StrictMode mount #1 must be disposed immediately');
    assert.deepEqual(readyEvents, []);

    // Resolve active mount #2 -> becomes ready and applies queued 'sunset' environment
    const liveViewer = makeFakeViewer('v2', 'webgpu');
    mounts[1].gate.resolve(liveViewer);
    await flushMicrotasks();
    assert.deepEqual(readyEvents, ['v2']);
    assert.deepEqual(liveViewer.calls.environments, ['sunset']);
    assert.equal(liveViewer.calls.disposed, 0);

    // Re-render after ready: fallback disappears, live scene & aov update without remounting WebGPU!
    props = { ...props, scene: sceneB, aov: 'normal' };
    const el2 = mini.render(() => GelatinCanvas(props));
    await flushMicrotasks();
    assert.equal(el2.children[1], null, 'fallback must clear once viewer is ready');
    assert.equal(mounts.length, 2, 'updating scene/aov must NOT remount viewer');
    assert.equal(liveViewer.calls.scenes.length, 1);
    assert.equal(liveViewer.calls.scenes[0].scene, sceneB);
    assert.deepEqual(liveViewer.calls.aovs, ['normal']);

    // Changing mountKey cleanly disposes v2 and mounts v3
    props = { ...props, mountKey: 2 };
    mini.render(() => GelatinCanvas(props));
    await flushMicrotasks();
    assert.equal(liveViewer.calls.disposed, 1, 'old viewer must be disposed on mountKey change');
    assert.equal(mounts.length, 3);
    const v3 = makeFakeViewer('v3', 'webgl2');
    mounts[2].gate.resolve(v3);
    await flushMicrotasks();
    assert.deepEqual(readyEvents, ['v2', 'v3']);

    // Setting enabled: false disposes v3 cleanly without mounting another viewer
    props = { ...props, enabled: false };
    mini.render(() => GelatinCanvas(props));
    await flushMicrotasks();
    assert.equal(v3.calls.disposed, 1);
    assert.equal(mounts.length, 3);
    assert.deepEqual(errorEvents, []);

    mini.unmount();
  } finally {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
  }
});
