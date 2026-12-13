// Pictures of the example pages, saved in dist/shots: node scripts/capture-webgpu.mjs [--cpu]
import path from 'node:path';
import { ROOT, flag, openChrome, serve, sleep } from './chrome.mjs';

const site = await serve();
const chrome = await openChrome({ cpu: flag('--cpu') });
const loaded = `document.getElementById('loading')?.classList.contains('done') && !!window.__gelatinViewer`;
// A picture on the processor needs longer to settle than one on a card.
const settle = () => sleep(flag('--cpu') ? 8000 : 2000);

async function waitLoaded() {
  for (let i = 0; i < 400; i++) {
    if (await chrome.evaluate(loaded)) return settle();
    await sleep(150);
  }
  throw new Error('The example page did not finish loading');
}

async function click(button) {
  if (!await chrome.evaluate(`(() => { const b = ${button}; b?.click(); return !!b; })()`)) throw new Error(`No such button: ${button}`);
}

async function shoot(name) {
  await chrome.screenshot(path.join(ROOT, 'dist/shots', `${name}.png`));
  const t = await chrome.evaluate(`window.__gelatinViewer.getTelemetry()`);
  console.log(name, JSON.stringify({ fps: Math.round(t.fps), cpuSubmitMs: t.cpuSubmitMs, drawCalls: t.drawCalls, triangles: t.triangles }));
}

const tab = (scene) => `document.querySelector('.tab-btn[data-scene="${scene}"]')`;
try {
  await chrome.goto(`${site.url}examples/index.html`, loaded, 120000);
  await settle();
  await shoot('beacon-cove-golden');

  await click(`document.querySelector('#action-dock .act-btn.primary')`);
  await settle();
  await shoot('beacon-cove-dusk-patched');

  await click(tab('chronograph-watch'));
  await waitLoaded();
  await shoot('chronograph-watch');

  await click(`[...document.querySelectorAll('#action-dock button')].find((b) => b.textContent.includes('Escapement'))`);
  await settle();
  await shoot('chronograph-escapement');

  await click(tab('compute-nebula'));
  await waitLoaded();
  await shoot('compute-nebula-100k');

  const faults = chrome.logs.filter((l) => l.type !== 'log' && l.type !== 'info');
  for (const l of faults) console.error(`${l.type}: ${l.text}`);
  if (faults.length) process.exitCode = 1;
} finally {
  await chrome.close();
  site.close();
}
