// Checks of speed that hold on a slow or busy machine: a job is measured against a plain loop timed in the same run, never
// against the clock alone.
import assert from 'node:assert/strict';

const ids = Array.from({ length: 10_000 }, (_, i) => `o${i}`), places = new Map(ids.map((id, i) => [id, i])), matrices = new Float32Array(ids.length * 16);
/** Find 10,000 things by id and write a matrix for each. */
function plainLoop() {
  for (const id of ids) { const at = places.get(id) * 16; for (let k = 0; k < 16; k++) matrices[at + k] = at * 0.5 + k; }
}

/**
 * The best time of each job in ms. The jobs take turns, so a busy moment does not land on one of them alone, until `enough(best)`
 * holds. Other programs only ever make a job look slower, so a job that is quick gets there, and one that is slow never does.
 */
export function bestTimes(jobs, enough, { least = 30, most = 150 } = {}) {
  const names = Object.keys(jobs), best = Object.fromEntries(names.map((k) => [k, Infinity]));
  for (let round = 0; round < most && (round < least || !enough(best)); round++) {
    for (const k of names) { const start = performance.now(); jobs[k](round); best[k] = Math.min(best[k], performance.now() - start); }
  }
  return best;
}

/** Check that each job takes at most `limits[name]` times as long as a plain loop over 10,000 things. `jobs` get the round's number. */
export function assertQuick(t, jobs, limits) {
  const { loop, ...best } = bestTimes({ loop: plainLoop, ...jobs }, (b) => Object.keys(limits).every((k) => b[k] <= limits[k] * b.loop));
  const loops = Object.fromEntries(Object.entries(best).map(([k, ms]) => [k, ms / loop]));
  t.diagnostic(`plain loop ${loop.toFixed(2)} ms; in loops: ${Object.entries(loops).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', ')}`);
  for (const [k, limit] of Object.entries(limits)) assert.ok(loops[k] <= limit, `${k} took ${loops[k].toFixed(2)} plain loops, more than ${limit}`);
}
