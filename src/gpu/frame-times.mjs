// Frame rate as the viewer sees it: the time from the start of one frame to the start of the next.

const PAUSE_MS = 1000;

export class FrameTimes {
  constructor() { this.list = []; this.last = 0; }

  /** Call when a frame starts that was really drawn. A gap longer than a second is a pause, not a slow frame. */
  add(now) {
    const ms = now - this.last;
    if (this.last > 0 && ms > 0 && ms < PAUSE_MS) { this.list.push(ms); if (this.list.length > 60) this.list.shift(); }
    this.last = now;
  }

  /** Over the last 60 frames. All null until two frames were drawn. */
  stats() {
    const t = [...this.list].sort((a, b) => a - b), at = (q) => (t.length ? Number(t[Math.min(t.length - 1, Math.floor(t.length * q))].toFixed(2)) : null), p50 = at(0.5);
    return { fps: p50 > 0 ? Math.round(1000 / p50) : null, frameMsP50: p50, frameMsP95: at(0.95) };
  }
}
