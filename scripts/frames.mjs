// Runs in the page of the speed tests. A speed is total time divided by a number of frames, so every one of those
// frames must really be drawn: a render() that refuses, or that sends nothing to the graphics card, stops the test.
export function frameCounter(Queue = globalThis.GPUQueue) {
  let sent = 0;
  const { submit } = Queue.prototype;
  Queue.prototype.submit = function (...args) { sent++; return submit.apply(this, args); };
  const draw = (render) => {
    const before = sent;
    if (render() === false) throw new Error('render() skipped a frame');
    if (sent === before) throw new Error('render() returned, but sent nothing to the graphics card');
  };
  return {
    draw,
    get sent() { return sent; },
    /** Draws `count` frames and waits until the card has finished them. Returns the number drawn and the time per frame. */
    async time(queue, count, render) {
      let drawn = 0;
      const start = performance.now();
      for (; drawn < count; drawn++) draw(() => render(drawn));
      await queue.onSubmittedWorkDone();
      const ms = Math.max(0.001, (performance.now() - start) / drawn);
      return { frames: drawn, wallMsPerFrame: Number(ms.toFixed(3)), uncappedFps: Number((1000 / ms).toFixed(1)) };
    },
    /** Draws for `ms` milliseconds. A card lowers its clock when it has nothing to do, such as while shaders are built, and takes a while to raise it. */
    async warmUp(queue, render, ms = 1000) { for (const end = performance.now() + ms; performance.now() < end;) await this.time(queue, 8, render); },
  };
}
