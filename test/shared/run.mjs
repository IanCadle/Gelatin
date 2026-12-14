// The shared tests: the same scene and the same check in gelatin (WebGPU and WebGL 2) and in three.js.
//   npm run test:shared -- [--engine gelatin,gelatin-webgl2,three] [--only a,b] [--out folder] [--gpu [--perf]]
// Draws on the processor. --gpu uses the graphics card; speeds are judged only then, and --perf measures only then.
// Fails when a test that is not in known.json does not pass, and when one that is in there does.
import fs from 'node:fs';
import path from 'node:path';
import { ROOT, flag, openChrome, option, serve } from '../../scripts/chrome.mjs';

const cpu = !flag('--gpu'), perf = flag('--perf'), engines = option('--engine', 'gelatin,gelatin-webgl2').split(','), only = option('--only')?.split(',');
if (perf && cpu) throw new Error('--perf measures speed, so it needs --gpu');
const out = path.resolve(ROOT, option('--out', 'dist/shared')), known = JSON.parse(fs.readFileSync(new URL('./known.json', import.meta.url), 'utf8'));
fs.mkdirSync(out, { recursive: true });

const server = await serve({ coopCoep: perf }), page = `${server.url}test/shared/page.html`, results = {}, problems = [];
let told = false;
let chrome = await openChrome({ cpu, width: 640, height: 360, uncapped: true, developerFeatures: perf && !cpu, lockLabel: 'test:shared' });
try {
  await chrome.goto(`${page}?list`, 'window.done'); const names = await chrome.evaluate('window.result');
  const unknown = [...(only ?? []), ...Object.values(known).flatMap(Object.keys)].filter((t) => !names.includes(t));
  if (unknown.length) throw new Error(`There is no test called ${unknown.join(', ')}. Tests: ${names.join(', ')}`);
  console.log('Drawing with:', chrome.adapters);
  if (!chrome.adapters.WebGPU && engines.some((e) => e !== 'gelatin-webgl2')) throw new Error('This Chrome offers no WebGPU adapter. Use another one (GELATIN_CHROME), or only --engine gelatin-webgl2');
  for (const test of only ?? names.filter((t) => t.startsWith('perf_') === perf)) for (const engine of engines) {
    let r, time = performance.now(); chrome.logs.length = 0;
    try { await chrome.goto(`${page}?engine=${engine}&test=${test}${cpu ? '&cpu' : ''}`, 'window.done', cpu ? 180000 : 60000); r = await chrome.evaluate('window.result'); await chrome.screenshot(path.join(out, `${test}.${engine}.png`)); } catch (e) {
      r = { status: 'error', why: e.message.slice(0, 300) }; // the page may hang for good, so start afresh
      await chrome.close(); chrome = await openChrome({ cpu, width: 640, height: 360, uncapped: true, developerFeatures: perf && !cpu, lockLabel: 'test:shared' });
    }
    r.seconds = +((performance.now() - time) / 1000).toFixed(1); (results[test] ??= {})[engine] = r;
    if (r.status === 'error' && !told) { told = true; console.error([...chrome.logs.map((l) => l.text), chrome.said()].join('\n')); } // once: the first one is the cause
    const excuse = known[engine]?.[test], good = r.status === 'pass' || r.status === 'info';
    const wrong = excuse ? good && `passes now: take it out of known.json ("${excuse}")` : !good && 'not expected';
    if (wrong) problems.push(`${test} ${engine}: ${wrong}`);
    console.log(`${test.padEnd(34)} ${engine.padEnd(15)} ${r.status.padEnd(8)} ${wrong ? '<-- ' : ''}${r.why ?? ''}${r.gpuErrors ? ` [${r.gpuErrors} WebGPU errors: ${r.gpuError}]` : ''}`);
  }
} finally {
  await chrome.close(); server.close();
  fs.writeFileSync(path.join(out, perf ? 'perf.json' : 'results.json'), JSON.stringify(results, null, 1));
}
const all = Object.values(results).flatMap(Object.values), n = (s) => all.filter((r) => r.status === s).length;
console.log(`\n${all.length} runs: ${n('pass') + n('info')} pass, ${n('fail')} fail, ${n('missing')} missing, ${n('error')} error. Results: ${path.relative(ROOT, out)}`);
for (const p of problems) console.error(`  ${p}`);
process.exitCode = problems.length || !all.length ? 1 : 0;
