// The fixed-step loop, the seeded random numbers and the replay recorder.

import { clamp, createPRNG } from '../core/index.mjs';
import { checkCount, checkNumber, checkPositive } from './checks.mjs';
import { max, min } from './math.mjs';
import { checkSnapshot, stamp } from './snapshot.mjs';

export class FixedTimestepLoop {
  constructor(opts = {}) {
    const options = typeof opts === 'number' ? { fixedDt: opts } : (opts ?? {});
    const who = 'fixed loop';
    this.fixedDt = checkPositive(options.fixedDt ?? 1 / 60, who, 'fixedDt');
    this.maxSubSteps = checkCount(options.maxSubSteps ?? 4, who, 'maxSubSteps');
    this._onTick = typeof options.onTick === 'function' ? options.onTick : null;
    this._tick = 0;
    this._accumulator = 0;
    this._alpha = 1;
  }
  get tick() {
    return this._tick;
  }
  get accumulator() {
    return this._accumulator;
  }
  get alpha() {
    return this._alpha;
  }
  step(dt = this.fixedDt, onTick = this._onTick) {
    if (!(checkNumber(dt, 'step()', 'dt') > 0)) return { subSteps: 0, tick: this._tick, alpha: this._alpha };
    const { fixedDt, maxSubSteps } = this;
    let left = min(this._accumulator + dt, fixedDt * maxSubSteps);
    let subSteps = 0;
    // A step that falls short by rounding alone still counts.
    while (left + 1e-12 >= fixedDt && subSteps < maxSubSteps) {
      onTick?.(fixedDt, this._tick);
      this._tick++;
      left = max(0, left - fixedDt);
      subSteps++;
    }
    this._accumulator = left;
    this._alpha = clamp(left / fixedDt, 0, 1);
    return { subSteps, tick: this._tick, alpha: this._alpha };
  }
  reset() {
    this._tick = 0;
    this._accumulator = 0;
    this._alpha = 1;
  }
  snapshot() {
    return stamp('loop', { fixedDt: this.fixedDt, tick: this._tick, accumulator: this._accumulator, alpha: this._alpha });
  }
  restore(saved) {
    checkSnapshot(saved, 'loop');
    this._set(saved.tick, saved.accumulator);
  }
  _set(tick, accumulator) {
    this._tick = tick;
    this._accumulator = accumulator;
    this._alpha = clamp(accumulator / this.fixedDt, 0, 1);
  }
}

export const createFixedLoop = (opts = {}) => new FixedTimestepLoop(opts);

// The engine's one random generator (`createPRNG`), plus saving and loading.
export function createSeededRng(seed = 1) {
  const rng = createPRNG(seed);
  return Object.assign(rng, {
    snapshot: () => stamp('rng', { state: rng.state }),
    restore(saved) {
      checkSnapshot(saved, 'rng');
      rng.state = saved.state;
    },
  });
}

export function createReplayRecorder(opts = {}) {
  let frames = new Map();
  let meta = opts.meta ? { ...opts.meta } : {};
  const copy = (value) => (value && typeof value === 'object' ? structuredClone(value) : value);
  return {
    get length() {
      return frames.size;
    },
    record: (tick, input) => {
      frames.set(tick | 0, copy(input));
    },
    getInput: (tick) => (frames.has(tick | 0) ? copy(frames.get(tick | 0)) : null),
    hasTick: (tick) => frames.has(tick | 0),
    reset: () => {
      frames.clear();
    },
    export: () =>
      stamp('replay', {
        meta: copy(meta),
        frames: [...frames.entries()].sort((a, b) => a[0] - b[0]).map(([tick, input]) => ({ tick, input: copy(input) })),
      }),
    import(saved) {
      checkSnapshot(saved, 'replay');
      if (!Array.isArray(saved.frames)) throw new Error('Invalid replay data.');
      frames = new Map();
      meta = saved.meta ? copy(saved.meta) : {};
      for (const frame of saved.frames) frames.set(frame.tick | 0, copy(frame.input));
    },
  };
}
