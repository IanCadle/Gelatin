// page.html?list=1 names the tests. page.html?engine=gelatin|gelatin-webgl2|three&test=<name>[&cpu] runs one.
import { hookGpu, gpu, Unsupported } from './lib.mjs';
import { tests } from './tests.mjs';
const q = new URLSearchParams(location.search), stage = document.getElementById('stage');
if (q.has('list')) window.result = Object.keys(tests);
else {
  hookGpu(); let r;
  try {
    const [engine, backend] = q.get('engine').split('-'), { make } = await import(`./${engine}.mjs`), start = (at, o) => make(at, o, backend), E = await start(stage);
    r = await tests[q.get('test')](E, start, stage); r.status = r.info ? 'info' : r.ok ? 'pass' : 'fail';
    E.draw?.(); // leaves a picture for the screenshot
  } catch (e) { r ??= { status: e instanceof Unsupported ? 'missing' : 'error', why: String(e?.message ?? e).slice(0, 300), stack: String(e?.stack).slice(0, 600) }; }
  if (gpu.errors.length) { r.gpuErrors = gpu.errors.length; r.gpuError = gpu.errors[0]; if (r.status === 'pass') r.status = 'fail'; }
  window.result = r;
}
window.done = 1;
