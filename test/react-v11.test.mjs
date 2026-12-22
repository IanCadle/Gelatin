// v1.1.0 @gelatin/engine/react GelatinCanvas prop forwarding tests (zero DOM leaks).
import test from 'node:test';
import assert from 'node:assert/strict';

import { createGelatinReact } from '../src/react/index.mjs';

function makeMockReact() {
  let state = null;
  const refs = [];
  let refCursor = 0;
  const effects = [];
  return {
    createElement(type, props, ...children) {
      return { type, props: props ?? {}, children };
    },
    useState(init) {
      if (state === null) state = typeof init === 'function' ? init() : init;
      return [state, (next) => { state = typeof next === 'function' ? next(state) : next; }];
    },
    useRef(init) {
      if (refCursor >= refs.length) refs.push({ current: init });
      return refs[refCursor++];
    },
    useEffect(fn, deps) {
      effects.push({ fn, deps });
    },
    runEffects() {
      const cleanups = [];
      for (const e of effects) {
        const c = e.fn();
        if (typeof c === 'function') cleanups.push(c);
      }
      return cleanups;
    },
    getRefs: () => refs,
  };
}

test('react v1.1.0: GelatinCanvas forwards all tested MountViewerOptions and never leaks them onto <div>', async () => {
  const react = makeMockReact();
  const { GelatinCanvas } = createGelatinReact(react);

  const onDeviceLostPermanent = () => {};
  const captured = [];
  const fakeMount = async (el, scene, opts) => {
    captured.push({ el, scene, opts });
    return { backend: 'software', dispose() {}, setScene() {}, setEnvironment() {}, setAOVMode() {} };
  };

  const v4Props = {
    drs: true,
    targetFrameMs: 16.6,
    grid: { size: 20, divisions: 20 },
    forceBaseline: true,
    gpuCull: false,
    deferMaterialVariants: true,
    compactTextures: true,
    maxExternalTextureSize: 1024,
    anisotropy: 16,
    sunCascades: 4,
    shadowRefreshMs: 20,
    contactShadows: true,
    taaMotionWeight: 0.48,
    taaJitterScale: 0.5,
    edgeSmoothing: true,
    recoveryBackoffMs: 750,
    maxFieldPipelines: 12,
    onDeviceLostPermanent,
    ariaLabel: 'Interactive 3D viewport',
  };

  const origDoc = globalThis.document;
  globalThis.document = {};
  try {
    const el = GelatinCanvas({
      id: 'stage-root',
      className: 'viewport-box',
      'data-testid': 'g4-canvas',
      scene: { objects: [] },
      mount: fakeMount,
      ...v4Props,
    });

    assert.equal(el.type, 'div');
    assert.equal(el.props.id, 'stage-root');
    assert.equal(el.props.className, 'viewport-box');
    assert.equal(el.props['data-testid'], 'g4-canvas');

    // None of the viewer options may leak onto DOM <div> props
    for (const key of Object.keys(v4Props)) {
      assert.equal(Object.hasOwn(el.props, key), false, `Expected "${key}" NOT to leak onto <div> props`);
    }

    // Attach ref on dedicated empty canvas host and flush effect to confirm mountViewer receives every forwarded option
    const hostRef = el.children?.[0]?.props?.ref ?? el.props.ref;
    hostRef.current = { tagName: 'DIV' };
    const cleanups = react.runEffects();
    await new Promise((r) => setTimeout(r, 15));

    assert.equal(captured.length, 1);
    const forwarded = captured[0].opts;
    for (const name of ['compactTextures', 'maxExternalTextureSize', 'anisotropy', 'sunCascades', 'shadowRefreshMs', 'deferMaterialVariants', 'contactShadows', 'taaMotionWeight', 'taaJitterScale', 'edgeSmoothing']) {
      assert.equal(forwarded[name], v4Props[name]);
    }
    assert.equal(forwarded.drs, true);
    assert.equal(forwarded.targetFrameMs, 16.6);
    assert.deepEqual(forwarded.grid, { size: 20, divisions: 20 });
    assert.equal(forwarded.forceBaseline, true);
    assert.equal(forwarded.gpuCull, false);
    assert.equal(forwarded.recoveryBackoffMs, 750);
    assert.equal(forwarded.maxFieldPipelines, 12);
    assert.equal(forwarded.onDeviceLostPermanent, onDeviceLostPermanent);
    assert.equal(forwarded.ariaLabel, 'Interactive 3D viewport');

    for (const c of cleanups) c();
  } finally {
    if (origDoc === undefined) delete globalThis.document;
    else globalThis.document = origDoc;
  }
});
