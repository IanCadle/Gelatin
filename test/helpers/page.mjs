import { canvas } from './fake-gpu.mjs';

/** One small canvas, which the software fallback paints through a 2D context. */
export function stage() {
  const base = canvas(64, 36), image = (width, height) => ({ width, height, data: new Uint8ClampedArray(width * height * 4) });
  const flat = { createImageData: image, getImageData: (_x, _y, w, h) => image(w, h), putImageData() {}, drawImage() {}, clearRect() {} };
  return { ...base, tagName: 'CANVAS', toBlob: (done) => done(new Blob([])), getContext: (kind) => (kind === '2d' ? flat : base.getContext(kind)) };
}

/** The parts of a web page that `mountViewer` uses. Every element is a small canvas. */
export function openPage() {
  Object.assign(globalThis, {
    ImageData: class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } },
    document: { hidden: false, querySelector: stage, createElement: stage, addEventListener() {}, removeEventListener() {} },
    requestAnimationFrame: (f) => setTimeout(() => f(performance.now()), 4),
    cancelAnimationFrame: clearTimeout,
  });
}
