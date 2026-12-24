// @gelatin/engine/anim/state-machine — Hierarchical Animation State Machine & 1D/2D Blend Trees (`B8.3`)
// Binary-search 1D blend trees, Johansen (2009) gradient-band 2D blend trees (`freeform-cartesian` &
// `freeform-directional`), normalized foot-cycle phase sync, auto-reset triggers, `anyState` (`from: '*'`),
// normalized `exitTime` guards, interruptible Bollo inertialized/crossfade transitions, zero per-frame GC.

function clamp01(v) {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function signedAngle2D(ax, ay, bx, by) {
  return Math.atan2(ax * by - ay * bx, ax * bx + ay * by);
}

/**
 * Binary-search 1D blend-space evaluator (`O(log N)`, zero allocations).
 * `sortedThresholds` must be ascending (`Float32Array` or number[]). Writes normalized weights into `outWeights`.
 */
export function evaluateBlend1D(sortedThresholds, value, outWeights) {
  const n = sortedThresholds.length;
  for (let i = 0; i < n; i++) outWeights[i] = 0;
  if (n === 0) return outWeights;
  if (n === 1 || value <= sortedThresholds[0]) {
    outWeights[0] = 1;
    return outWeights;
  }
  if (value >= sortedThresholds[n - 1]) {
    outWeights[n - 1] = 1;
    return outWeights;
  }
  // Binary search for largest lo such that sortedThresholds[lo] <= value
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (sortedThresholds[mid] <= value) lo = mid;
    else hi = mid;
  }
  const t0 = sortedThresholds[lo];
  const t1 = sortedThresholds[hi];
  const span = t1 - t0;
  const f = span > 1e-8 ? clamp01((value - t0) / span) : 0;
  outWeights[lo] = 1 - f;
  outWeights[hi] = f;
  return outWeights;
}

/**
 * Johansen (2009) Gradient-Band 2D blend-space evaluator (zero allocations, C1-continuous,
 * exact partition of unity `sum(w) === 1`, exact interpolation at every sample point).
 * Supports `'freeform-cartesian'` (Euclidean) and `'freeform-directional'` (polar magnitude + angle).
 */
export function evaluateBlend2D(posX, posY, x, y, mode, outWeights, mags = null) {
  const n = posX.length;
  for (let i = 0; i < n; i++) outWeights[i] = 0;
  if (n === 0) return outWeights;
  if (n === 1) {
    outWeights[0] = 1;
    return outWeights;
  }

  const isDir = mode === 'freeform-directional';
  const magP = isDir ? Math.hypot(x, y) : 0;
  let totalW = 0;

  if (!isDir) {
    // Freeform Cartesian (Johansen §6.2.1)
    for (let i = 0; i < n; i++) {
      const ix = posX[i], iy = posY[i];
      const ipx = x - ix, ipy = y - iy;
      let h = 1;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const vx = posX[j] - ix;
        const vy = posY[j] - iy;
        const d2 = vx * vx + vy * vy;
        if (d2 < 1e-12) continue;
        const w = 1 - (ipx * vx + ipy * vy) / d2;
        if (w < h) h = w;
        if (h <= 0) { h = 0; break; }
      }
      if (h > 0) {
        outWeights[i] = h;
        totalW += h;
      }
    }
  } else {
    // Freeform Directional (Johansen §6.2.2 polar metric: radial ratio + 2.0 * signed angle)
    const ANG_SCALE = 2.0;
    for (let i = 0; i < n; i++) {
      const ix = posX[i], iy = posY[i];
      const mi = mags ? mags[i] : Math.hypot(ix, iy);
      let h = 1;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const jx = posX[j], jy = posY[j];
        const mj = mags ? mags[j] : Math.hypot(jx, jy);
        const avgM = 0.5 * (mi + mj);
        const invAvg = avgM > 1e-6 ? 1 / avgM : 1;

        const rIJ = (mj - mi) * invAvg;
        const rIP = (magP - mi) * invAvg;
        let aIJ = 0;
        let aIP = 0;
        if (mi > 1e-6) {
          aIJ = mj > 1e-6 ? signedAngle2D(ix, iy, jx, jy) * ANG_SCALE : 0;
          aIP = magP > 1e-6 ? signedAngle2D(ix, iy, x, y) * ANG_SCALE : 0;
        }
        const d2 = rIJ * rIJ + aIJ * aIJ;
        if (d2 < 1e-12) continue;
        const w = 1 - (rIP * rIJ + aIP * aIJ) / d2;
        if (w < h) h = w;
        if (h <= 0) { h = 0; break; }
      }
      if (h > 0) {
        outWeights[i] = h;
        totalW += h;
      }
    }
  }

  if (totalW > 1e-8) {
    const inv = 1 / totalW;
    for (let i = 0; i < n; i++) outWeights[i] *= inv;
  } else {
    // Fallback to nearest sample point if degenerate collinear/coincident configuration
    let best = 0;
    let bestD2 = Infinity;
    for (let i = 0; i < n; i++) {
      const dx = x - posX[i], dy = y - posY[i];
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) { bestD2 = d2; best = i; }
    }
    outWeights[best] = 1;
  }
  return outWeights;
}

function normalizeLoopValue(loop) {
  if (loop === undefined || loop === true || loop === 'repeat') return 'repeat';
  if (loop === false || loop === 'once') return 'once';
  if (loop === 'pingpong') return 'pingpong';
  return 'repeat';
}

function resolveAction(mixer, clipName, where) {
  const act = mixer?.getAction?.(clipName);
  if (!act) {
    throw new Error(`createAnimationStateMachine (${where}): clip "${clipName}" is not registered on the mixer.`);
  }
  return act;
}

/** Take an action out of the pose. Its clock stays, so a machine that still plays it goes on from there. */
function silence(action) {
  action.active = false;
  action.weight = 0;
  action.fading = false;
}

/**
 * Create a zero-allocation hierarchical animation state machine with 1D/2D blend trees,
 * foot-cycle phase synchronization, triggers, `anyState`, `exitTime`, and Bollo inertialized transitions.
 */
export function createAnimationStateMachine(mixer, config = {}) {
  if (!mixer || typeof mixer.update !== 'function' || typeof mixer.getAction !== 'function') {
    throw new TypeError('createAnimationStateMachine(mixer, config): requires a Gelatin AnimationMixer from createAnimationMixer()');
  }

  // 1. Parameter store (numeric, boolean, and auto-resetting triggers)
  const rawParams = config.params ?? {};
  const triggerKeys = new Set();
  const params = Object.create(null);
  for (const [k, v] of Object.entries(rawParams)) {
    if (v === 'trigger') {
      triggerKeys.add(k);
      params[k] = false;
    } else {
      params[k] = v;
    }
  }

  // Track exactly which trigger indices are read inside `when(p)` with zero allocations and no bitmask aliasing/32-cap.
  // Dynamic registration also exposes params/triggers added at runtime via setParam()/trigger().
  const triggerKeyList = [];
  let accessedFlags = new Uint8Array(0);
  let accessedList = new Int32Array(0);
  let accessedCount = 0;
  const definedReaderKeys = new Set();
  const paramReader = Object.create(null);

  function bindTriggerReader(k) {
    let idx = triggerKeyList.indexOf(k);
    if (idx < 0) {
      idx = triggerKeyList.length;
      triggerKeyList.push(k);
      const nextFlags = new Uint8Array(triggerKeyList.length);
      nextFlags.set(accessedFlags);
      accessedFlags = nextFlags;
      const nextList = new Int32Array(triggerKeyList.length);
      nextList.set(accessedList);
      accessedList = nextList;
    }
    Object.defineProperty(paramReader, k, {
      configurable: true,
      enumerable: true,
      get() {
        if (params[k] && !accessedFlags[idx]) {
          accessedFlags[idx] = 1;
          accessedList[accessedCount++] = idx;
        }
        return Boolean(params[k]);
      },
    });
    definedReaderKeys.add(k);
  }

  function bindValueReader(k) {
    if (definedReaderKeys.has(k)) return;
    Object.defineProperty(paramReader, k, {
      configurable: true,
      enumerable: true,
      get() { return params[k]; },
    });
    definedReaderKeys.add(k);
  }

  for (const k of triggerKeys) bindTriggerReader(k);
  for (const k of Object.keys(params)) {
    if (!triggerKeys.has(k)) bindValueReader(k);
  }

  // Normalize single-layer shorthand into `layers[]`
  const rawLayers = Array.isArray(config.layers) && config.layers.length > 0
    ? config.layers
    : [{
        name: 'base',
        weight: 1,
        blendMode: config.blendMode ?? 'override',
        boneMask: config.boneMask ?? null,
        initial: config.initial,
        states: config.states ?? {},
        transitions: config.transitions ?? [],
        onStateEnter: config.onStateEnter,
        onStateExit: config.onStateExit,
      }];

  // Unique action table for zero-alloc weight accumulation across layers & crossfades.
  // An action has one clock, blend mode and mask, so each layer needs its own: the first layer to use a clip plays the
  // clip's own action, and every later layer plays a copy under an alias. States of one layer share the action.
  const uniqueActions = [];
  const copies = []; // { copy, own }: own is the clip's own action
  const slotLayer = [];
  const actionToSlot = new Map();
  const registerAction = (clipName, li, layerName, stateName) => {
    const own = resolveAction(mixer, clipName, `${layerName}.${stateName}`);
    let action = own;
    let slot = actionToSlot.get(own);
    // An earlier machine may still have copies of this clip in the pose. If it is in use, its next update() plays them again.
    if (slot === undefined) own._copies.forEach(silence);
    else if (slotLayer[slot] !== li) {
      const alias = `${clipName}@${li}:${layerName}`;
      action = mixer.getAction(alias);
      if (action?.clip !== own.clip) {
        action = mixer.addClip(own.clip, alias);
        own._copies.push(action);
      }
      slot = actionToSlot.get(action);
      if (slot === undefined) copies.push({ copy: action, own });
    }
    if (slot === undefined) {
      slot = uniqueActions.length;
      actionToSlot.set(action, slot);
      uniqueActions.push(action);
      slotLayer.push(li);
    }
    return { action, slot };
  };

  // Compile each layer, state, blend tree, and transition once
  const layers = rawLayers.map((rawL, li) => {
    const layerName = String(rawL.name ?? `layer_${li}`);
    const blendMode = rawL.blendMode === 'additive' ? 'additive' : 'override';
    const boneMask = rawL.boneMask ?? rawL.mask ?? null;
    const statesMap = new Map();
    const rawStates = rawL.states ?? {};
    const stateEntries = Object.entries(rawStates);
    if (stateEntries.length === 0) {
      throw new Error(`createAnimationStateMachine: layer "${layerName}" must define at least one state.`);
    }

    for (const [stateName, rawS] of stateEntries) {
      const type = rawS.type ?? (rawS.nodes ? (rawS.paramX || rawS.paramY ? 'blend2D' : 'blend1D') : 'clip');
      const loop = normalizeLoopValue(rawS.loop);
      const speed = Number.isFinite(rawS.speed) ? Number(rawS.speed) : 1;

      if (type === 'clip') {
        const { action, slot } = registerAction(rawS.clip, li, layerName, stateName);
        const dur = Math.max(action.clip.duration || 0, 0);
        statesMap.set(stateName, {
          name: stateName,
          type: 'clip',
          loop,
          speed,
          syncPhase: false,
          nodes: [{ clip: rawS.clip, action, slot, speed, duration: dur }],
          weights: new Float32Array([1]),
          phase: 0,
          elapsed: 0,
          normalizedTime: 0,
        });
      } else if (type === 'blend1D') {
        const rawNodes = Array.isArray(rawS.nodes) ? rawS.nodes : [];
        if (rawNodes.length === 0) throw new Error(`createAnimationStateMachine: blend1D state "${stateName}" requires non-empty nodes[].`);
        const sorted = rawNodes.map((n) => ({
          clip: n.clip,
          threshold: Number(n.threshold ?? n.pos ?? 0),
          speed: Number.isFinite(n.speed) ? Number(n.speed) : 1,
        })).sort((a, b) => a.threshold - b.threshold);
        const thresholds = Float32Array.from(sorted, (n) => n.threshold);
        const nodes = sorted.map((n) => {
          const { action, slot } = registerAction(n.clip, li, layerName, stateName);
          return { clip: n.clip, action, slot, speed: n.speed, duration: Math.max(action.clip.duration || 0, 0) };
        });
        statesMap.set(stateName, {
          name: stateName,
          type: 'blend1D',
          param: String(rawS.param ?? rawS.paramX ?? ''),
          loop,
          speed,
          syncPhase: Boolean(rawS.syncPhase),
          thresholds,
          nodes,
          weights: new Float32Array(nodes.length),
          phase: 0,
          elapsed: 0,
          normalizedTime: 0,
        });
      } else if (type === 'blend2D') {
        const rawNodes = Array.isArray(rawS.nodes) ? rawS.nodes : [];
        if (rawNodes.length === 0) throw new Error(`createAnimationStateMachine: blend2D state "${stateName}" requires non-empty nodes[].`);
        const posX = new Float32Array(rawNodes.length);
        const posY = new Float32Array(rawNodes.length);
        const mags = new Float32Array(rawNodes.length);
        const nodes = rawNodes.map((n, ni) => {
          const px = Number(n.pos?.[0] ?? n.x ?? 0);
          const py = Number(n.pos?.[1] ?? n.y ?? 0);
          posX[ni] = px;
          posY[ni] = py;
          mags[ni] = Math.hypot(px, py);
          const { action, slot } = registerAction(n.clip, li, layerName, stateName);
          return { clip: n.clip, action, slot, speed: Number.isFinite(n.speed) ? Number(n.speed) : 1, duration: Math.max(action.clip.duration || 0, 0) };
        });
        statesMap.set(stateName, {
          name: stateName,
          type: 'blend2D',
          mode: rawS.mode === 'freeform-cartesian' ? 'freeform-cartesian' : 'freeform-directional',
          paramX: String(rawS.paramX ?? 'x'),
          paramY: String(rawS.paramY ?? 'y'),
          loop,
          speed,
          syncPhase: Boolean(rawS.syncPhase),
          posX,
          posY,
          mags,
          nodes,
          weights: new Float32Array(nodes.length),
          phase: 0,
          elapsed: 0,
          normalizedTime: 0,
        });
      } else {
        throw new RangeError(`createAnimationStateMachine: unsupported state type "${type}" on "${layerName}.${stateName}".`);
      }
    }

    const initialName = rawL.initial ?? stateEntries[0][0];
    if (!statesMap.has(initialName)) {
      throw new Error(`createAnimationStateMachine: layer "${layerName}" initial state "${initialName}" not found.`);
    }

    const transitions = (rawL.transitions ?? []).map((t) => {
      if (!statesMap.has(t.to)) {
        throw new Error(`createAnimationStateMachine: transition target "${t.to}" not found in layer "${layerName}".`);
      }
      return {
        from: t.from ?? '*',
        to: t.to,
        when: typeof t.when === 'function' ? t.when : null,
        exitTime: t.exitTime !== undefined && t.exitTime !== null ? Number(t.exitTime) : null,
        duration: Math.max(0, Number(t.duration ?? 0.2)),
        fadeMode: t.fadeMode === 'crossfade' ? 'crossfade' : 'inertial',
        inertialMode: t.inertialMode,
        halflife: t.halflife,
        interruptible: t.interruptible !== false,
        canTransitionToSelf: Boolean(t.canTransitionToSelf),
      };
    });

    return {
      name: layerName,
      weight: clamp01(Number(rawL.weight ?? 1)),
      blendMode,
      boneMask,
      states: statesMap,
      transitions,
      current: statesMap.get(initialName),
      prev: null,
      fadeElapsed: 0,
      fadeDuration: 0,
      fadeActive: false,
      fadeInterruptible: true,
      onStateEnter: typeof rawL.onStateEnter === 'function' ? rawL.onStateEnter : (typeof config.onStateEnter === 'function' ? config.onStateEnter : null),
      onStateExit: typeof rawL.onStateExit === 'function' ? rawL.onStateExit : (typeof config.onStateExit === 'function' ? config.onStateExit : null),
    };
  });

  // Preallocated per-action accumulator buffers (0 per-frame allocations!)
  const actionCount = uniqueActions.length;
  const accumWeights = new Float32Array(actionCount);
  const accumSpeeds = new Float32Array(actionCount);
  const accumLoop = new Array(actionCount);
  const accumBlendMode = new Array(actionCount);
  const accumMask = new Array(actionCount);
  const accumSyncTime = new Float32Array(actionCount);
  const accumHasSyncTime = new Uint8Array(actionCount);

  function evaluateStateWeights(state) {
    if (state.type === 'clip') {
      state.weights[0] = 1;
    } else if (state.type === 'blend1D') {
      evaluateBlend1D(state.thresholds, Number(params[state.param] ?? 0), state.weights);
    } else if (state.type === 'blend2D') {
      evaluateBlend2D(state.posX, state.posY, Number(params[state.paramX] ?? 0), Number(params[state.paramY] ?? 0), state.mode, state.weights, state.mags);
    }
    return state.weights;
  }

  function resetStatePlayback(state) {
    state.phase = 0;
    state.elapsed = 0;
    state.normalizedTime = 0;
    const nodes = state.nodes;
    for (let i = 0; i < nodes.length; i++) {
      const act = nodes[i].action;
      act.time = 0;
      act.direction = 1;
    }
  }

  function enterState(layer, nextState, transition, isInitial = false) {
    const prevState = layer.current;
    if (!isInitial && prevState) {
      layer.onStateExit?.({ layer: layer.name, state: prevState.name, to: nextState.name });
    }
    const dur = transition ? transition.duration : 0;
    const fadeMode = transition ? transition.fadeMode : 'inertial';

    if (!isInitial && dur > 0 && fadeMode === 'inertial') {
      mixer.inertialize(dur, {
        ...(transition.inertialMode ? { inertialMode: transition.inertialMode } : null),
        ...(transition.halflife !== undefined ? { halflife: transition.halflife } : null),
      });
      layer.prev = null;
      layer.fadeActive = false;
      layer.fadeElapsed = 0;
      layer.fadeDuration = 0;
    } else if (!isInitial && dur > 0 && fadeMode === 'crossfade') {
      layer.prev = prevState;
      layer.fadeActive = true;
      layer.fadeElapsed = 0;
      layer.fadeDuration = dur;
      layer.fadeInterruptible = transition.interruptible;
    } else {
      layer.prev = null;
      layer.fadeActive = false;
      layer.fadeElapsed = 0;
      layer.fadeDuration = 0;
    }

    layer.current = nextState;
    resetStatePlayback(nextState);
    evaluateStateWeights(nextState);
    layer.onStateEnter?.({ layer: layer.name, state: nextState.name, from: isInitial ? null : prevState?.name ?? null });
  }

  function advanceStateClock(state, dt) {
    const nodes = state.nodes;
    const weights = state.weights;
    const stateSpeed = state.speed;
    let wDur = 0;
    let wSum = 0;
    for (let i = 0; i < nodes.length; i++) {
      const w = weights[i];
      if (w > 1e-6 && nodes[i].duration > 1e-6) {
        wDur += (nodes[i].duration / Math.max(Math.abs(nodes[i].speed), 1e-4)) * w;
        wSum += w;
      }
    }
    const effDur = wSum > 1e-6 ? wDur / wSum : (nodes[0]?.duration || 0);
    state.elapsed += dt * stateSpeed;
    if (effDur > 1e-6) {
      const dPhase = (dt * stateSpeed) / effDur;
      if (state.loop === 'once') {
        state.phase = clamp01(state.phase + dPhase);
        state.normalizedTime = state.phase;
      } else {
        const nextP = state.phase + dPhase;
        state.phase = ((nextP % 1) + 1) % 1;
        state.normalizedTime = state.elapsed / effDur;
      }
    } else {
      state.phase = 0;
      state.normalizedTime = state.elapsed > 0 ? 1 : 0;
    }
    return effDur;
  }

  function accumulateStateActions(layer, state, stateGain, dt, effDur) {
    if (stateGain <= 1e-6) return;
    const nodes = state.nodes;
    const weights = state.weights;
    const stateSpeed = state.speed;
    for (let i = 0; i < nodes.length; i++) {
      const w = weights[i] * stateGain;
      if (w <= 1e-6) continue;
      const node = nodes[i];
      const s = node.slot;
      accumWeights[s] += w;
      accumLoop[s] = state.loop;
      accumBlendMode[s] = layer.blendMode;
      accumMask[s] = layer.boneMask;
      if (state.syncPhase && effDur > 1e-6 && node.duration > 1e-6) {
        // Lock clip playback rate to match the shared normalized foot-cycle phase
        accumSpeeds[s] = (node.duration / effDur) * stateSpeed;
        accumSyncTime[s] = state.phase * node.duration;
        accumHasSyncTime[s] = 1;
      } else {
        accumSpeeds[s] = node.speed * stateSpeed;
      }
    }
  }

  function checkTransitions(layer) {
    if (layer.fadeActive && !layer.fadeInterruptible) return;
    const cur = layer.current;
    const list = layer.transitions;
    for (let i = 0; i < list.length; i++) {
      const tr = list[i];
      if (tr.from !== '*' && tr.from !== cur.name) continue;
      if (tr.to === cur.name && !tr.canTransitionToSelf) continue;
      if (tr.exitTime !== null && cur.normalizedTime < tr.exitTime) continue;

      for (let ai = 0; ai < accessedCount; ai++) accessedFlags[accessedList[ai]] = 0;
      accessedCount = 0;
      const ok = tr.when ? Boolean(tr.when(paramReader)) : true;
      if (!ok) continue;

      // Consume any trigger parameters that fired this transition
      for (let ai = 0; ai < accessedCount; ai++) {
        const idx = accessedList[ai];
        accessedFlags[idx] = 0;
        params[triggerKeyList[idx]] = false;
      }
      accessedCount = 0;
      enterState(layer, layer.states.get(tr.to), tr, false);
      return;
    }
  }

  // Initialize initial states and apply initial bone masks/blend modes once
  for (let li = 0; li < layers.length; li++) {
    const layer = layers[li];
    enterState(layer, layer.current, null, true);
  }

  let disposed = false;

  function update(dt = 0, viewerOrOpts = null, maybeOpts = null) {
    if (disposed) return null;
    const stepDt = Math.max(0, Number(dt) || 0);

    accumWeights.fill(0);
    accumHasSyncTime.fill(0);

    for (let li = 0; li < layers.length; li++) {
      const layer = layers[li];
      // Evaluate current blend weights & check transitions
      evaluateStateWeights(layer.current);
      checkTransitions(layer);

      let curGain = layer.weight;
      let prevGain = 0;
      if (layer.fadeActive && layer.prev) {
        layer.fadeElapsed += stepDt;
        const f = layer.fadeDuration > 0 ? clamp01(layer.fadeElapsed / layer.fadeDuration) : 1;
        curGain = layer.weight * f;
        prevGain = layer.weight * (1 - f);
        if (f >= 1) {
          layer.fadeActive = false;
          layer.prev = null;
          prevGain = 0;
          curGain = layer.weight;
        }
      }

      if (layer.prev && prevGain > 1e-6) {
        evaluateStateWeights(layer.prev);
        const prevDur = advanceStateClock(layer.prev, stepDt);
        accumulateStateActions(layer, layer.prev, prevGain, stepDt, prevDur);
      }

      const curDur = advanceStateClock(layer.current, stepDt);
      accumulateStateActions(layer, layer.current, curGain, stepDt, curDur);
    }

    for (let i = 0; i < copies.length; i++) copies[i].copy.additiveRef = copies[i].own.additiveRef;

    // Apply accumulated action weights & playback properties directly into mixer (0 allocs!)
    for (let s = 0; s < actionCount; s++) {
      const act = uniqueActions[s];
      const w = accumWeights[s];
      if (w > 1e-6) {
        const wasActive = act.active;
        act.active = true;
        act.paused = false;
        act.fading = false;
        act.stopOnFadeEnd = false;
        act.weight = w;
        act.speed = accumSpeeds[s];
        act.loop = accumLoop[s];
        if (act.blendMode !== accumBlendMode[s]) mixer.setBlendMode(act.name, accumBlendMode[s]);
        if (act.mask !== accumMask[s]) mixer.setMask(act.name, accumMask[s]);
        if (accumHasSyncTime[s]) {
          // Keep phase-synced clips tightly aligned before mixer steps `dt * speed`
          const targetT = accumSyncTime[s];
          const dur = act.clip.duration || 0;
          const preT = dur > 1e-6 ? (((targetT - stepDt * act.speed) % dur) + dur) % dur : 0;
          if (!wasActive || stepDt === 0 || Math.abs(act.time - preT) > 1e-3) {
            act.time = stepDt === 0 ? targetT : preT;
          }
        }
      } else if (act.active || act.weight > 0) {
        silence(act);
      }
    }

    return mixer.update(stepDt, viewerOrOpts, maybeOpts);
  }

  function findLayer(layerName) {
    if (!layerName) return layers[0];
    const found = layers.find((l) => l.name === layerName);
    if (!found) throw new Error(`AnimationStateMachine: unknown layer "${layerName}".`);
    return found;
  }

  return {
    mixer,
    setParam(name, value) {
      if (triggerKeys.has(name)) {
        params[name] = Boolean(value);
      } else {
        if (!definedReaderKeys.has(name)) bindValueReader(name);
        params[name] = value;
      }
    },
    getParam(name) {
      return params[name];
    },
    trigger(name) {
      if (!triggerKeys.has(name)) {
        triggerKeys.add(name);
        bindTriggerReader(name);
      }
      params[name] = true;
    },
    resetTrigger(name) {
      if (name in params) params[name] = false;
    },
    setLayerWeight(layerName, weight) {
      findLayer(layerName).weight = clamp01(Number(weight) || 0);
    },
    getState(layerName = null) {
      return findLayer(layerName).current.name;
    },
    getNormalizedTime(layerName = null) {
      return findLayer(layerName).current.normalizedTime;
    },
    getWeights(layerName = null) {
      const st = findLayer(layerName).current;
      return st.weights;
    },
    forceState(stateName, opts = {}) {
      const layer = findLayer(opts.layer ?? null);
      const target = layer.states.get(stateName);
      if (!target) throw new Error(`AnimationStateMachine.forceState: unknown state "${stateName}" in layer "${layer.name}".`);
      enterState(layer, target, {
        duration: Number(opts.duration ?? 0),
        fadeMode: opts.fadeMode ?? 'inertial',
        inertialMode: opts.inertialMode,
        halflife: opts.halflife,
        interruptible: opts.interruptible !== false,
      }, false);
    },
    update,
    dispose() {
      disposed = true;
      for (const { copy } of copies) silence(copy);
    },
  };
}
