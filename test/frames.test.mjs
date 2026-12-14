import test from 'node:test';
import assert from 'node:assert/strict';
import { frameCounter } from '../scripts/frames.mjs';

const card = () => { class Queue { submit() {} async onSubmittedWorkDone() {} } return { counter: frameCounter(Queue), queue: new Queue() }; };

test('a benchmark counts the frames that were sent to the graphics card', async () => {
  const { counter, queue } = card();
  const { frames } = await counter.time(queue, 5, () => { queue.submit([]); queue.submit([]); });
  assert.equal(frames, 5);
});
test('a benchmark stops when a frame is skipped', async () => {
  const { counter, queue } = card();
  let n = 0;
  await assert.rejects(counter.time(queue, 5, () => { queue.submit([]); return ++n < 3; }), /skipped a frame/);
});
test('a benchmark stops when a frame sends nothing', async () => {
  const { counter, queue } = card();
  await assert.rejects(counter.time(queue, 5, () => {}), /sent nothing/);
});
test('a benchmark warms up for a time, not for a number of frames', async () => {
  const { counter, queue } = card(), start = performance.now();
  await counter.warmUp(queue, () => { queue.submit([]); }, 30);
  assert.ok(performance.now() - start >= 30 && counter.sent >= 8);
});
