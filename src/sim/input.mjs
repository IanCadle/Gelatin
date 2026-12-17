// Keys, pointer (with unadjusted pointer lock & sensitivity), and Gamepad API as named actions.

import { checkKeys, checkNumber } from './checks.mjs';
import { abs, hypot, max } from './math.mjs';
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

const INPUT_OPTIONS = ['bindings', 'sensitivity', 'preventDefault', 'gamepadDeadzone', 'gamepadIndex', 'getGamepads'];

function isEditableTarget(el) {
  if (!el || typeof el !== 'object') return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || !!el.isContentEditable;
}

function applyRadialDeadzone(x, y, deadzone) {
  const len = hypot(x, y);
  if (len <= deadzone) return [0, 0];
  const scaled = min1((len - deadzone) / (1 - deadzone)) / len;
  return [x * scaled, y * scaled];
}

const min1 = (v) => (v > 1 ? 1 : v);

export function createInputManager(target = null, opts = {}) {
  if (opts != null) checkKeys(opts, INPUT_OPTIONS, 'createInputManager()');
  const host = target ?? (typeof window !== 'undefined' ? window : null);
  let sensitivity = opts?.sensitivity != null ? checkNumber(opts.sensitivity, 'createInputManager()', 'sensitivity', 0) : 1;
  const preventBoundKeys = opts?.preventDefault !== false;
  const gamepadDeadzone = opts?.gamepadDeadzone != null
    ? checkNumber(opts.gamepadDeadzone, 'createInputManager()', 'gamepadDeadzone', 0)
    : 0.15;
  const gamepadIndex = opts?.gamepadIndex != null ? checkNumber(opts.gamepadIndex, 'createInputManager()', 'gamepadIndex', 0) : 0;
  const getGamepadsFn = typeof opts?.getGamepads === 'function'
    ? opts.getGamepads
    : () => (typeof navigator !== 'undefined' && typeof navigator.getGamepads === 'function' ? navigator.getGamepads() : []);

  const actions = new Map();
  const boundCodes = new Set();
  const down = new Set();
  const pressed = new Set();
  const released = new Set();

  const rebuildBoundCodes = () => {
    boundCodes.clear();
    for (const set of actions.values()) for (const code of set) boundCodes.add(code);
  };

  const bind = (action, codes) => {
    const list = Array.isArray(codes) ? codes : [codes];
    actions.set(String(action), new Set(list));
    rebuildBoundCodes();
  };

  for (const [key, value] of Object.entries({ ...DEFAULT_ACTIONS, ...(opts?.bindings ?? {}) })) bind(key, value);
  const pointer = { x: 0, y: 0, dx: 0, dy: 0, buttons: 0, wheel: 0 };
  const gamepadState = {
    connected: false,
    id: null,
    leftStick: [0, 0],
    rightStick: [0, 0],
    leftTrigger: 0,
    rightTrigger: 0,
    buttons: [],
  };
  let disposed = false;
  let lockedElement = null;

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
    [
      'keydown',
      (event) => {
        const code = event.code || event.key;
        if (preventBoundKeys && boundCodes.has(code) && !isEditableTarget(event.target)) {
          event.preventDefault?.();
        }
        setKey(code, true);
      },
    ],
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
        const rawDx = Number.isFinite(event.movementX) ? event.movementX : x - pointer.x;
        const rawDy = Number.isFinite(event.movementY) ? event.movementY : y - pointer.y;
        pointer.dx += rawDx * sensitivity;
        pointer.dy += rawDy * sensitivity;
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

  // Zero-allocation action membership check (replaces `[...(actions.get(key) ?? [])].some(...)`).
  const isIn = (codes, key) => {
    if (codes.has(key)) return true;
    const bound = actions.get(key);
    if (!bound) return false;
    for (const code of bound) if (codes.has(code)) return true;
    return false;
  };

  const pollGamepads = (index = gamepadIndex) => {
    const pads = getGamepadsFn() || [];
    const pad = pads[index] ?? null;
    if (!pad || pad.connected === false) {
      gamepadState.connected = false;
      gamepadState.id = null;
      gamepadState.leftStick[0] = gamepadState.leftStick[1] = 0;
      gamepadState.rightStick[0] = gamepadState.rightStick[1] = 0;
      gamepadState.leftTrigger = gamepadState.rightTrigger = 0;
      gamepadState.buttons.length = 0;
      return gamepadState;
    }
    const axes = pad.axes ?? [];
    const [lx, ly] = applyRadialDeadzone(axes[0] || 0, axes[1] || 0, gamepadDeadzone);
    const [rx, ry] = applyRadialDeadzone(axes[2] || 0, axes[3] || 0, gamepadDeadzone);
    gamepadState.connected = true;
    gamepadState.id = pad.id ?? null;
    gamepadState.leftStick[0] = lx;
    gamepadState.leftStick[1] = ly;
    gamepadState.rightStick[0] = rx;
    gamepadState.rightStick[1] = ry;
    const btns = pad.buttons ?? [];
    gamepadState.leftTrigger = btns[6]?.value ?? (btns[6]?.pressed ? 1 : 0);
    gamepadState.rightTrigger = btns[7]?.value ?? (btns[7]?.pressed ? 1 : 0);
    gamepadState.buttons.length = btns.length;
    for (let i = 0; i < btns.length; i++) gamepadState.buttons[i] = !!btns[i]?.pressed;
    return gamepadState;
  };

  /** Feature-detected Pointer Lock with `{ unadjustedMovement: true }` and graceful fallback. */
  async function requestPointerLock(element = host) {
    if (!element || typeof element.requestPointerLock !== 'function') return false;
    lockedElement = element;
    let res;
    try {
      res = element.requestPointerLock({ unadjustedMovement: true });
    } catch (err) {
      // Older browsers throw synchronously (TypeError) on the options argument; retry once with zero args.
      if (err && err.name !== 'TypeError') return false;
      try {
        const fallback = element.requestPointerLock();
        if (fallback && typeof fallback.then === 'function') await fallback;
        return true;
      } catch {
        return false;
      }
    }
    if (res && typeof res.then === 'function') {
      try {
        await res;
        return true;
      } catch (err) {
        // Retry without unadjustedMovement only when the browser rejects raw mouse input.
        if (err && (err.name === 'NotSupportedError' || err.name === 'TypeError')) {
          try {
            const fallback = element.requestPointerLock();
            if (fallback && typeof fallback.then === 'function') await fallback;
            return true;
          } catch {
            return false;
          }
        }
        return false;
      }
    }
    return true;
  }

  function exitPointerLock() {
    if (typeof document !== 'undefined' && typeof document.exitPointerLock === 'function') {
      document.exitPointerLock();
    }
  }

  const isDown = (key) => isIn(down, key);
  const getAxis = (negative, positive) => (isDown(positive) ? 1 : 0) - (isDown(negative) ? 1 : 0);

  return {
    get disposed() {
      return disposed;
    },
    get sensitivity() {
      return sensitivity;
    },
    get isPointerLocked() {
      if (typeof document === 'undefined' || document.pointerLockElement == null) return false;
      const lockEl = document.pointerLockElement;
      if (lockedElement && lockEl === lockedElement) return true;
      const isGlobalHost = !host || (typeof window !== 'undefined' && host === window) || host === document;
      return isGlobalHost ? true : lockEl === host;
    },
    setSensitivity(value) {
      sensitivity = checkNumber(value, 'setSensitivity()', 'sensitivity', 0);
    },
    requestPointerLock,
    exitPointerLock,
    pollGamepads,
    getGamepad(index = gamepadIndex) {
      return pollGamepads(index);
    },
    bind,
    setKey,
    setPointer(values = {}) {
      for (const [key, value] of Object.entries(values))
        if (key in pointer && value != null) {
          if (key === 'buttons') pointer[key] = value | 0;
          else if (key === 'x' || key === 'y') pointer[key] = +value || 0;
          else if (key === 'dx' || key === 'dy') pointer[key] += (+value || 0) * sensitivity;
          else pointer[key] += +value || 0;
        }
    },
    isDown,
    wasPressed: (key) => isIn(pressed, key),
    wasReleased: (key) => isIn(released, key),
    getAxis,
    getMoveVector(names = {}) {
      let x = getAxis(names.left ?? 'left', names.right ?? 'right');
      let z = getAxis(names.forward ?? 'forward', names.backward ?? 'backward');
      const pad = pollGamepads();
      if (pad.connected) {
        if (abs(pad.leftStick[0]) > abs(x)) x = pad.leftStick[0];
        if (abs(pad.leftStick[1]) > abs(z)) z = pad.leftStick[1];
      }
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
