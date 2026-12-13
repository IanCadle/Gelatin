// Keys and pointer, as named actions.

import { hypot } from './math.mjs';
import { checkSnapshot, stamp } from './snapshot.mjs';

const DEFAULT_ACTIONS = {
  forward: ['KeyW', 'ArrowUp'],
  backward: ['KeyS', 'ArrowDown'],
  left: ['KeyA', 'ArrowLeft'],
  right: ['KeyD', 'ArrowRight'],
  jump: ['Space'],
  sprint: ['ShiftLeft', 'ShiftRight'],
  crouch: ['ControlLeft', 'KeyC'],
};

export function createInputManager(target = null, opts = {}) {
  const host = target ?? (typeof window !== 'undefined' ? window : null);
  const actions = new Map();
  const down = new Set();
  const pressed = new Set();
  const released = new Set();

  const bind = (action, codes) => {
    actions.set(String(action), new Set(Array.isArray(codes) ? codes : [codes]));
  };

  for (const [key, value] of Object.entries({ ...DEFAULT_ACTIONS, ...(opts.bindings ?? {}) })) bind(key, value);
  const pointer = { x: 0, y: 0, dx: 0, dy: 0, buttons: 0, wheel: 0 };
  let disposed = false;

  const setKey = (code, on) => {
    const key = String(code);
    if (on) {
      if (!down.has(key)) pressed.add(key);
      down.add(key);
    } else {
      if (down.has(key)) released.add(key);
      down.delete(key);
    }
  };

  const setButton = (event, on) => {
    const bit = 1 << (event.button ?? 0);
    pointer.buttons = event.buttons ?? (on ? pointer.buttons | bit : pointer.buttons & ~bit);
  };

  const events = [
    ['keydown', (event) => setKey(event.code || event.key, true)],
    ['keyup', (event) => setKey(event.code || event.key, false)],
    [
      'blur',
      () => {
        for (const key of down) released.add(key);
        down.clear();
        pointer.buttons = 0;
      },
    ],
    [
      'pointermove',
      (event) => {
        const x = +event.clientX || 0;
        const y = +event.clientY || 0;
        pointer.dx += Number.isFinite(event.movementX) ? event.movementX : x - pointer.x;
        pointer.dy += Number.isFinite(event.movementY) ? event.movementY : y - pointer.y;
        pointer.x = x;
        pointer.y = y;
        pointer.buttons = event.buttons ?? pointer.buttons;
      },
    ],
    ['pointerdown', (event) => setButton(event, true)],
    ['pointerup', (event) => setButton(event, false)],
    [
      'wheel',
      (event) => {
        pointer.wheel += +event.deltaY || 0;
      },
      { passive: true },
    ],
  ];

  const listen = (method) => {
    if (host?.[method]) for (const [type, handler, options] of events) host[method](type, handler, options);
  };

  listen('addEventListener');
  const isIn = (codes, key) => codes.has(key) || [...(actions.get(key) ?? [])].some((code) => codes.has(code));
  const isDown = (key) => isIn(down, key);
  const getAxis = (negative, positive) => (isDown(positive) ? 1 : 0) - (isDown(negative) ? 1 : 0);
  return {
    get disposed() {
      return disposed;
    },
    bind,
    setKey,
    setPointer(values = {}) {
      for (const [key, value] of Object.entries(values))
        if (key in pointer && value != null)
          pointer[key] = key === 'buttons' ? value | 0 : key === 'x' || key === 'y' ? +value || 0 : pointer[key] + (+value || 0);
    },
    isDown,
    wasPressed: (key) => isIn(pressed, key),
    wasReleased: (key) => isIn(released, key),
    getAxis,
    getMoveVector(names = {}) {
      const x = getAxis(names.left ?? 'left', names.right ?? 'right');
      const z = getAxis(names.forward ?? 'forward', names.backward ?? 'backward');
      const length = hypot(x, z);
      return length > 1 ? [x / length, z / length] : [x, z];
    },
    getPointer: () => ({ ...pointer }),
    endFrame() {
      pressed.clear();
      released.clear();
      pointer.dx = pointer.dy = pointer.wheel = 0;
    },
    snapshot: () => stamp('input', { down: [...down], pressed: [...pressed], released: [...released], pointer: { ...pointer } }),
    restore(saved) {
      checkSnapshot(saved, 'input');
      for (const [key, codes] of [
        ['down', down],
        ['pressed', pressed],
        ['released', released],
      ]) {
        codes.clear();
        for (const code of saved[key] ?? []) codes.add(code);
      }
      if (saved.pointer) Object.assign(pointer, saved.pointer);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      listen('removeEventListener');
      down.clear();
      pressed.clear();
      released.clear();
    },
  };
}
