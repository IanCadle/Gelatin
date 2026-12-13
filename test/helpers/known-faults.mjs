import test from 'node:test';
import assert from 'node:assert/strict';

/**
 * test() with a list of known faults: { test name: reason }. A test on the list is reported as `todo` while it
 * fails, and fails once it passes, so a fixed fault must be taken off the list.
 */
export const testWithKnownFaults = (faults) => (name, run) => test(name, async (t) => {
  const reason = faults[name];
  try { await run(t); } catch (e) { if (reason) t.todo(reason); throw e; }
  assert.equal(reason, undefined, 'this works now: take its line off the list of known faults');
});
