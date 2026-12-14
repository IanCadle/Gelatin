// @gelatin/engine/constraints — spatial and kinematic constraint solver.
//
// Pins and rules are sorted together and each object is solved once, after everything it depends on. The order of
// the lists never matters: which rule wins an axis is fixed by the table in rules.mjs.

import { mat4, stableStringify, vec3, warnUnknownKeys } from '../core/index.mjs';
import { computeNodeOBB, overlapSlack, testObbOverlap, testObbPinClearance } from './boxes.mjs';
import { boundsOf, createSurfaces } from './contact.mjs';
import { compose, eulerOf, headingOf, intoWorld, rotationOf, standOn, unit } from './frames.mjs';
import { getGearMeta } from './gears.mjs';
import { isNumbers } from './options.mjs';
import { PIN_RULES, RULES, anchorPosition, locksRotation, planesOf, readConstraint, readPin } from './rules.mjs';

export { computeNodeOBB, testObbOverlap, testObbPinClearance } from './boxes.mjs';
export { computeGearRatioAngle, computeTangentGearPose, getGearMeta } from './gears.mjs';
export { resolveReference } from './options.mjs';
export { CONSTRAINT_RULES, constraintTargets, validateConstraint } from './rules.mjs';
export { checkReachability } from './reachability.mjs';

/** Constructors for plain JSON constraints. */
export const constrain = {
  on: (subject, target, opts = {}) => ({ kind: 'on', subject, target, ...opts }),
  against: (subject, target, opts = {}) => ({ kind: 'against', subject, target, ...opts }),
  span: (subject, from, to, opts = {}) => ({ kind: 'span', subject, from, to, ...opts }),
  ground: (subject, opts = {}) => ({ kind: 'ground', subject, ...opts }),
  facing: (subject, target, opts = {}) => ({ kind: 'facing', subject, target, ...opts }),
  align: (subject, target, opts = {}) => ({ kind: 'align', subject, target, ...opts }),
  clearance: (subject, target, opts = {}) => ({ kind: 'clearance', subject, target, ...opts }),
  avoid: (subject, target, opts = {}) => ({ kind: 'avoid', subject, target, ...opts }),
  coaxial: (subject, target, opts = {}) => ({ kind: 'coaxial', subject, target, ...opts }),
  tangent: (subject, target, opts = {}) => ({ kind: 'tangent', subject, target, ...opts }),
  gearRatio: (subject, target, opts = {}) => ({ kind: 'gearRatio', subject, target, ...opts }),
  revolute: (subject, target, opts = {}) => ({ kind: 'revolute', subject, target, ...opts }),
};

const AXIS_NAMES = ['x', 'y', 'z'];
const listed = (names) => (names.length > 12 ? `${names.slice(0, 10).join(', ')} and ${names.length - 10} more` : names.join(', '));
const ENV_KEYS = ['sampleHeight', 'sampleNormal', 'checkOverlaps', 'overlapTolerance'];
const PRIORITY = Object.keys(RULES);

// ---------------------------------------------------------------------------
// Nodes
// ---------------------------------------------------------------------------
const boundsFrom = (min, max) => {
  const size = vec3.sub(max, min);
  return { min: [...min], max: [...max], size, center: vec3.scale(vec3.add(min, max), 0.5), radius: vec3.len(size) * 0.5 };
};

// Local bounds of a node, or null when nothing says how big it is
function localBoundsOf(node, gear) {
  const b = node.bounds?.min && node.bounds?.max ? node.bounds : node.mesh?.bounds;
  if (b) return { ...boundsFrom(b.min, b.max), ...(b.radius !== undefined ? { radius: b.radius } : {}) };
  const size = node.size ?? (node.radius !== undefined ? [1, 1, 1].map((k) => k * 2 * node.radius) : null)
    ?? (gear ? AXIS_NAMES.map((a) => (a === gear.axis ? gear.thickness : gear.outerRadius * 2)) : null);
  return size ? boundsFrom(vec3.scale(size, -0.5), vec3.scale(size, 0.5)) : null;
}

function derive(n) {
  n.matrix = mat4.fromTRS(n.pos, n.rot, n.scale, null, new Float64Array(16));
  n.worldBounds = boundsOf(n);
  n.obb = computeNodeOBB(n.localBounds, n.matrix);
  const turn = rotationOf(n.rot);
  n.worldSockets = {};
  for (const [name, socket] of Object.entries(n.sockets)) {
    n.worldSockets[name] = {
      id: `${n.id}.${name}`,
      nodeId: n.id,
      name,
      pos: mat4.transformPoint(n.matrix, socket.pos ?? [0, 0, 0]),
      normal: vec3.normalize(intoWorld(turn, socket.normal ?? [0, 1, 0])),
      rot: [...n.rot],
    };
  }
}

function readNode(raw, id, report, diagnostics) {
  const read = (key, fallback) => {
    const value = raw[key];
    if (value === undefined || value === null) return [...fallback];
    if (key === 'scale' && Number.isFinite(value)) return [value, value, value];
    if (isNumbers(value, 3)) return [...value];
    report({ code: 'INVALID_OPTION', nodeId: id, option: key, message: `Node "${id}" has an invalid ${key} ${JSON.stringify(value)}: use an array of 3 finite numbers` });
    return [...fallback];
  };
  const gear = getGearMeta(raw);
  let localBounds = localBoundsOf(raw, gear);
  if (!localBounds || !isNumbers(localBounds.size, 3)) {
    if (localBounds) {
      report({ code: 'INVALID_OPTION', nodeId: id, option: 'size', message: `Node "${id}" has a size or bounds that are not finite numbers` });
    } else {
      diagnostics.push({ kind: 'default_size_guessed', nodeId: id, message: `Node "${id}" has no size, bounds, mesh or radius; using [1, 1, 1]` });
    }
    localBounds = boundsFrom([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
  }
  const n = {
    ...raw,
    id,
    pos: read('pos', [0, 0, 0]),
    rot: read('rot', [0, 0, 0]),
    scale: read('scale', [1, 1, 1]),
    size: [...localBounds.size],
    localBounds,
    sockets: { ...raw.sockets },
    gear,
    kinematics: null,
    spanFrame: null,
  };
  derive(n);
  return n;
}

// ---------------------------------------------------------------------------
// Order — integer-ID iterative Tarjan SCC
// ---------------------------------------------------------------------------
/**
 * Strongly connected components of integer vertices `0..count-1`, dependencies first (Tarjan).
 * Iterative and typed-array backed so tall stacks of thousands of objects never overflow or allocate Maps.
 */
function dependencyGroupsInt(count, adj) {
  const order = new Int32Array(count).fill(-1);
  const low = new Int32Array(count);
  const onStack = new Uint8Array(count);
  const stack = new Int32Array(count);
  const walkNode = new Int32Array(count);
  const walkPos = new Int32Array(count);
  let nextOrder = 0, stackLen = 0, walkLen = 0;
  const groups = [];
  for (let root = 0; root < count; root++) {
    if (order[root] !== -1) continue;
    order[root] = low[root] = nextOrder++;
    stack[stackLen++] = root;
    onStack[root] = 1;
    walkNode[walkLen] = root;
    walkPos[walkLen] = 0;
    walkLen++;
    while (walkLen > 0) {
      const top = walkLen - 1;
      const u = walkNode[top];
      const edges = adj[u];
      const pos = walkPos[top];
      if (edges && pos < edges.length) {
        walkPos[top] = pos + 1;
        const v = edges[pos];
        if (order[v] === -1) {
          order[v] = low[v] = nextOrder++;
          stack[stackLen++] = v;
          onStack[v] = 1;
          walkNode[walkLen] = v;
          walkPos[walkLen] = 0;
          walkLen++;
        } else if (onStack[v] && order[v] < low[u]) {
          low[u] = order[v];
        }
        continue;
      }
      walkLen--;
      if (walkLen > 0) {
        const parent = walkNode[walkLen - 1];
        if (low[u] < low[parent]) low[parent] = low[u];
      }
      if (low[u] !== order[u]) continue;
      const group = [];
      while (true) {
        const w = stack[--stackLen];
        onStack[w] = 0;
        group.push(w);
        if (w === u) break;
      }
      groups.push(group);
    }
  }
  return groups;
}

const targetsOf = (r) => Object.values(r.refs).map((at) => at.nodeId).filter((id) => id !== null);

/**
 * Drop rules that place things in a circle, and report them. Positions are followed axis by axis, so lining up A with
 * B in x and B with A in z is fine. Rules that only turn their subject, or only look, place nothing.
 */
function dropCircles(rules, ids, idToIdx, conflict) {
  const n = ids.length;
  const fixed = new Uint8Array(n);
  const turning = new Uint8Array(n);
  for (const r of rules) {
    if (r.pin && r.row === PIN_RULES.world && r.c.lock !== false) fixed[r.subjectIdx] = 1;
    if (r.row.turn) turning[r.subjectIdx] = 1;
  }
  const adj = new Array(n * 3);
  const linksOf = (r) => {
    if (!r.row.claim || fixed[r.subjectIdx] || (r.row.targetAxes && r.targetIdx >= 0 && turning[r.targetIdx])) return [];
    const axes = r.row.axes(r);
    const out = [];
    for (let ai = 0; ai < axes.length; ai++) {
      const i = axes[ai];
      const from = r.subjectIdx * 3 + i;
      for (let ti = 0; ti < r.targetIndices.length; ti++) {
        const tIdx = r.targetIndices[ti];
        if (r.row.sameAxis) {
          out.push([from, tIdx * 3 + i]);
        } else {
          out.push([from, tIdx * 3], [from, tIdx * 3 + 1], [from, tIdx * 3 + 2]);
        }
      }
    }
    return out;
  };
  for (const r of rules) {
    const links = linksOf(r);
    for (let i = 0; i < links.length; i++) {
      const [from, to] = links[i];
      if (!adj[from]) adj[from] = [to];
      else adj[from].push(to);
    }
  }
  const circleId = new Int32Array(n * 3).fill(-1);
  const circleNodes = [];
  for (const group of dependencyGroupsInt(n * 3, adj)) {
    if (group.length <= 1) continue;
    const cid = circleNodes.length;
    const nodeSet = new Set();
    for (let i = 0; i < group.length; i++) {
      circleId[group[i]] = cid;
      nodeSet.add(ids[(group[i] / 3) | 0]);
    }
    circleNodes.push([...nodeSet].sort());
  }
  return rules.filter((r) => {
    const links = linksOf(r);
    for (let i = 0; i < links.length; i++) {
      const cid = circleId[links[i][0]];
      if (cid >= 0 && cid === circleId[links[i][1]]) {
        const nodes = circleNodes[cid];
        conflict(r, 'CONSTRAINT_CYCLE', {
          nodes,
          message: `${r.label} is part of a circle: the positions of ${listed(nodes.map((id) => `"${id}"`))} all wait for each other`,
        });
        return false;
      }
    }
    return true;
  });
}

/**
 * Without a sampleHeight, what is marked isGround is the ground. Only ground that rests on nothing but other ground
 * counts, so the order is always clear; ground that has a ground rule itself stands on ground without rules.
 */
function findGrounds(rules, s) {
  const all = s.nodesByIdx.filter((n) => n.isGround);
  if (typeof s.env.sampleHeight === 'function' || all.length === 0) return;
  const nCount = s.nodesByIdx.length;
  const rulesOfIdx = new Array(nCount);
  for (const r of rules) {
    if (!rulesOfIdx[r.subjectIdx]) rulesOfIdx[r.subjectIdx] = [r];
    else rulesOfIdx[r.subjectIdx].push(r);
  }
  const state = new Int8Array(nCount); // 0 = unknown, 1 = false, 2 = true
  const isBase = (idx) => {
    if (state[idx] !== 0) return state[idx] === 2;
    state[idx] = 1;
    const ok = s.nodesByIdx[idx].isGround === true &&
      (rulesOfIdx[idx] ?? []).every((r) => r.targetIndices.every(isBase));
    state[idx] = ok ? 2 : 1;
    return ok;
  };
  const base = all.filter((n) => isBase(s.idToIdx.get(n.id)));
  const fixed = base.filter((n) => !rulesOfIdx[s.idToIdx.get(n.id)]);
  for (const r of rules) {
    if (r.kind === 'ground' || Object.values(r.refs).some((at) => at.point?.[1] === null)) {
      r.grounds = state[r.subjectIdx] === 2 ? fixed : base;
    }
  }
}

// ---------------------------------------------------------------------------
// Solving
// ---------------------------------------------------------------------------
const isMissingSocket = (r, s) => Object.values(r.refs).some((at) => anchorPosition(at, s, r) === null);

/**
 * The point that lies on every plane asked for, or as many as can be met, first come first served. A plane nearly
 * parallel to those before it is refused: where it would cross them is nowhere near.
 */
function meetingPoint() {
  const held = []; // directions at right angles to each other, and how far along each the point is
  return {
    held,
    add(normal, distance, least) {
      let rest = normal, at = distance;
      for (const h of held) {
        const k = vec3.dot(normal, h.way);
        rest = vec3.sub(rest, vec3.scale(h.way, k));
        at -= k * h.at;
      }
      const length = vec3.len(rest);
      if (length < least) return false;
      held.push({ way: vec3.scale(rest, 1 / length), at: at / length });
      return true;
    },
    point: () => held.reduce((p, h) => vec3.add(p, vec3.scale(h.way, h.at)), [0, 0, 0]),
  };
}

// The next guess is worked out on the tangent plane. Past about 70 degrees that is worse than a blunter one.
function soften({ way, normal }) {
  const lean = vec3.sub(normal, way), steep = vec3.len(lean);
  return steep > 2.8 ? vec3.add(way, vec3.scale(lean, 2.8 / steep)) : normal;
}

const isPositionDependentClaim = (r) =>
  r.kind === 'against' || r.kind === 'ground' || (r.kind === 'on' && !r.c.socket);

/**
 * Move a node to where its rules want it: first every plane a rule holds, by priority, then the defaults for what is
 * left free. Heights and contacts depend on where along a surface the node ends up, so this repeats until it stays.
 */
function settlePosition(n, home, ready, s) {
  let posDependent = false;
  for (let i = 0; i < ready.length; i++) {
    if (isPositionDependentClaim(ready[i])) { posDependent = true; break; }
  }
  for (let pass = 0; ; pass++) {
    s.effort += ready.length;
    const meeting = meetingPoint();
    const at = [null, null, null], won = [];
    for (let ri = 0; ri < ready.length; ri++) {
      const r = ready[ri];
      const claim = r.row.claim?.(r, n, s);
      if (!claim) continue;
      if (at[0] === null && claim.at[0] !== null && claim.at[0] !== undefined) at[0] = claim.at[0];
      if (at[1] === null && claim.at[1] !== null && claim.at[1] !== undefined) at[1] = claim.at[1];
      if (at[2] === null && claim.at[2] !== null && claim.at[2] !== undefined) at[2] = claim.at[2];
      const planes = planesOf(r, claim, n);
      for (let pi = 0; pi < planes.length; pi++) {
        const plane = planes[pi];
        const normal = soften(plane);
        if (meeting.add(normal, vec3.dot(normal, n.pos) + plane.step, 0.01)) won.push({ r, way: plane.way });
      }
    }
    const held = meeting.held.map((h) => h.way);
    meeting.add(unit(0), at[0] ?? home.pos[0], 0.3);
    meeting.add(unit(2), at[2] ?? home.pos[2], 0.3);
    meeting.add(unit(1), at[1] ?? home.pos[1], 0.3);
    const before = n.pos;
    const nextPos = meeting.point();
    const moved = Math.hypot(nextPos[0] - before[0], nextPos[1] - before[1], nextPos[2] - before[2]);
    if (moved > 0) {
      n.pos = nextPos;
      derive(n);
    }
    // Linear/constant claims settle in one exact pass; contact/ground claims iterate until fixed point.
    if (!posDependent || moved < 1e-10 || pass === 50) return { won, held };
  }
}

/** Put one node where its rules want it, given where everything it refers to is now. Returns { moved, needsMore }. */
function place(idx, rules, s) {
  const n = s.nodesByIdx[idx];
  const home = s.homeByIdx[idx];
  const prevMat = new Float64Array(n.matrix);
  const prevSize0 = n.size[0], prevSize1 = n.size[1], prevSize2 = n.size[2];
  const ready = rules.filter((r) => !isMissingSocket(r, s));

  const o = { own: [...home.rot], held: [null, null, null], frame: null, slope: null, flush: null };
  n.kinematics = null;
  for (let i = 0; i < ready.length; i++) ready[i].row.turn?.(ready[i], n, s, o);
  if (o.flush !== null && !o.frame && !o.held[1]) o.own[1] = o.flush;
  if (home.keepsRotation) n.rot = [...home.rot];
  else if (o.frame) n.rot = eulerOf(compose(o.frame, rotationOf(o.own)));
  else if (o.slope) n.rot = eulerOf(standOn(o.slope, headingOf(o.own)));
  else n.rot = o.own;
  derive(n);

  const { won, held } = settlePosition(n, home, ready, s);
  const pushes = ready.filter((r) => r.row.push);
  // Moving clear of one thing can bring it too close to another.
  let pushMoved = false;
  let pushK = 0;
  for (pushK = 0, pushMoved = pushes.length > 0; pushMoved && pushK < 8; pushK++) {
    pushMoved = false;
    s.effort += pushes.length;
    for (let i = 0; i < pushes.length; i++) {
      const step = pushes[i].row.push(pushes[i], n, held);
      if (!step) continue;
      n.pos = vec3.add(n.pos, step);
      derive(n);
      pushMoved = true;
    }
  }
  s.holdersByIdx[idx] = { position: won, turn: o.held };
  let most = Math.max(
    Math.abs(n.size[0] - prevSize0),
    Math.abs(n.size[1] - prevSize1),
    Math.abs(n.size[2] - prevSize2),
  );
  const m = n.matrix;
  for (let k = 0; k < 16; k++) {
    const d = Math.abs(m[k] - prevMat[k]);
    if (d > most) most = d;
  }
  return { moved: most, needsMore: pushMoved && pushK === 8 };
}

/**
 * Solve a strongly connected group of integer node indices using a dirty bitset and reverse dependency adjacency.
 * Normally that is one node, placed once. In multi-node coupled SCCs (facing each other, mutual avoidance), only
 * nodes whose inputs actually changed are re-evaluated on subsequent passes until all dirty bits clear.
 */
function settle(group, rulesByIdx, dependentsByIdx, s, conflict) {
  const gLen = group.length;
  if (gLen === 1) {
    const idx = group[0];
    const uRules = rulesByIdx[idx];
    if (!uRules || uRules.length === 0) return;
    let res = place(idx, uRules, s);
    if (!res.needsMore && !uRules.some((r) => r.row.aims?.(r.c))) return;
    const limit = 101;
    for (let k = 0; res.moved > 1e-9 || res.needsMore; k++) {
      if (k === limit || s.effort > s.maxEffort) {
        const id = s.ids[idx];
        conflict(uRules[0], 'CONSTRAINT_CYCLE', {
          nodes: [id],
          message: `The rules on "${id}" never settle: each move changes what another rule asks for (${listed(uRules.map((r) => r.label))})`,
        });
        return;
      }
      res = place(idx, uRules, s);
    }
    return;
  }

  // Multi-node SCC: build local index map + local reverse adjacency + dirty bitset wave
  const localOf = s.localScratch;
  const selfAims = new Uint8Array(gLen);
  const words = (gLen + 31) >>> 5;
  let curDirty = new Uint32Array(words);
  let nextDirty = new Uint32Array(words);

  for (let li = 0; li < gLen; li++) {
    const idx = group[li];
    localOf[idx] = li;
    const uRules = rulesByIdx[idx];
    if (uRules && uRules.length > 0) {
      curDirty[li >>> 5] |= 1 << (li & 31);
      for (let ri = 0; ri < uRules.length; ri++) {
        if (uRules[ri].row.aims?.(uRules[ri].c)) { selfAims[li] = 1; break; }
      }
    }
  }

  const localDeps = new Array(gLen);
  for (let li = 0; li < gLen; li++) {
    const rev = dependentsByIdx[group[li]];
    if (!rev || rev.length === 0) { localDeps[li] = null; continue; }
    const out = [];
    for (let j = 0; j < rev.length; j++) {
      const dli = localOf[rev[j]];
      if (dli >= 0 && rulesByIdx[rev[j]]?.length > 0) out.push(dli);
    }
    localDeps[li] = out.length > 0 ? out : null;
  }

  const clearScratch = () => {
    for (let li = 0; li < gLen; li++) localOf[group[li]] = -1;
  };

  const limit = 100 + gLen;
  for (let k = 0; ; k++) {
    let anyDirty = false;
    for (let w = 0; w < words; w++) if (curDirty[w] !== 0) { anyDirty = true; break; }
    if (!anyDirty) { clearScratch(); return; }
    if (k > limit || s.effort > s.maxEffort) {
      clearScratch();
      const groupIds = group.map((idx) => s.ids[idx]);
      const rules = group.flatMap((idx) => rulesByIdx[idx] ?? []);
      const names = listed(groupIds.map((id) => `"${id}"`).sort());
      conflict(rules[0], 'CONSTRAINT_CYCLE', {
        nodes: [...groupIds].sort(),
        message: `The rules on ${names} never settle: each move changes what another rule asks for (${listed(rules.map((r) => r.label))})`,
      });
      return;
    }

    nextDirty.fill(0);
    for (let w = 0; w < words; w++) {
      let bits = curDirty[w];
      while (bits !== 0) {
        const lsb = bits & -bits;
        const bit = 31 - Math.clz32(lsb);
        bits ^= lsb;
        const li = (w << 5) + bit;
        const idx = group[li];
        const res = place(idx, rulesByIdx[idx], s);
        if (res.moved > 1e-9 || res.needsMore) {
          const deps = localDeps[li];
          if (deps) {
            for (let j = 0; j < deps.length; j++) {
              const dli = deps[j];
              nextDirty[dli >>> 5] |= 1 << (dli & 31);
            }
          }
          if (selfAims[li] || res.needsMore) {
            nextDirty[li >>> 5] |= 1 << (li & 31);
          }
        }
      }
    }
    const tmp = curDirty;
    curDirty = nextDirty;
    nextDirty = tmp;
  }
}

// ---------------------------------------------------------------------------
// Checking
// ---------------------------------------------------------------------------
const nameOf = (way) => AXIS_NAMES.find((_, i) => Math.abs(way[i]) > 0.9999)
  ?? `the direction [${way.map((v) => Number(v.toFixed(2))).join(', ')}]`;

/** Ask each rule whether the finished layout is what it wanted, looking only at what it controls. */
function checkRule(r, s, conflict, diagnostics) {
  const n = s.nodesByIdx[r.subjectIdx];
  if (isMissingSocket(r, s)) {
    const at = Object.values(r.refs).find((ref) => anchorPosition(ref, s, r) === null);
    const known = Object.keys(s.nodes.get(at.nodeId).worldSockets);
    conflict(r, 'UNKNOWN_REFERENCE', {
      target: `${at.nodeId}.${at.socket}`,
      message: `${r.label}: unknown socket "${at.socket}" on node "${at.nodeId}" (${known.length > 0 ? `it has: ${known.join(', ')}` : 'it has no sockets'})`,
    });
    return;
  }
  // Authored numbers are rounded to about a millimetre, but a millimetre is a lot on a watch hand.
  const tolerance = Math.min(2e-3, Math.max(1e-5, 0.01 * Math.max(...n.worldBounds.size)));
  const holders = s.holdersByIdx[r.subjectIdx] ?? { position: [], turn: [] };
  const unsatisfied = ({ meters = 0, degrees = 0, text, tolerance: slack = tolerance }) => {
    if (meters <= slack && degrees <= 0.1) return;
    const by = [meters > slack && Number.isFinite(meters) ? `${meters.toFixed(4)}m` : null, degrees > 0.1 ? `${degrees.toFixed(2)} degrees` : null]
      .filter(Boolean).join(' and ');
    conflict(r, 'UNSATISFIED', {
      ...(meters > slack ? { errorMeters: meters } : {}),
      ...(degrees > 0.1 ? { errorDegrees: degrees } : {}),
      message: `${r.label} unsatisfied${by ? ` by ${by}` : ''}${text ? `: ${text}` : ''}`,
    });
  };

  const claim = r.row.claim?.(r, n, s);
  const planes = claim ? planesOf(r, claim, n) : [];
  const degrees = (r.row.turned?.(r, n, s) ?? 0) * 180 / Math.PI;
  const winners = planes.filter((p) => Math.abs(p.step) > tolerance).flatMap((p) => {
    const others = holders.position.filter((w) => w.r !== r && Math.abs(vec3.dot(w.way, p.way)) > 1e-3).map((w) => w.r.label);
    return others.length > 0 ? [`${nameOf(p.way)} is set by ${[...new Set(others)].join(' and ')}`] : [];
  });
  if (degrees > 0.1) {
    for (const other of new Set(holders.turn)) if (other && other !== r) winners.push(`the turn is set by ${other.label}`);
  }
  unsatisfied({ meters: Math.hypot(...planes.map((p) => p.step)), degrees, text: winners.join(', ') });
  r.row.check?.(r, n, s, {
    unsatisfied,
    conflict: (code, extra) => conflict(r, code, extra),
    diagnostic: (d) => diagnostics.push(d),
  });
}

function checkPinClearances(pins, s, report) {
  const pairs = new Set();
  for (const { c: pin, subject, refs } of pins) {
    const clearance = pin.clearanceRadius ?? 0;
    if (clearance <= 0) continue;
    const node = s.nodes.get(subject);
    const at = pin.space === 'world' && pin.worldPos ? [...pin.worldPos] : node.pos;
    const low = (node?.worldBounds.min[1] ?? at[1] - clearance) - clearance;
    const high = (node?.worldBounds.max[1] ?? at[1] + clearance) + clearance;
    for (const other of s.nodes.values()) {
      if (other.id === subject || other.id === refs.target?.nodeId) continue;
      if (other.ignorePinClearance || other.collidable === false) continue;
      if (other.worldBounds.max[1] < low || other.worldBounds.min[1] > high) continue;
      const hit = testObbPinClearance(other.obb, at, clearance, { horizontalOnly: true });
      if (!hit.violated) continue;
      pairs.add(pairKey(subject, other.id));
      const name = subject ?? pin.id;
      report({
        code: 'PIN_CLEARANCE_VIOLATION',
        pinId: pin.id ?? subject,
        pinNodeId: name,
        offenderId: other.id,
        pinSpace: pin.space,
        pinPos: [...at],
        distance: hit.distance,
        requiredClearance: clearance,
        penetrationDepth: hit.penetrationDepth,
        penetrationVector: hit.penetrationVector,
        contactPoint: hit.contactPoint,
        message: `Node "${other.id}" violates clearance (${clearance.toFixed(3)}m) of ${pin.space}-pinned "${name}" (distance=${hit.distance.toFixed(3)}m, penetration=${hit.penetrationDepth.toFixed(3)}m)`,
      });
    }
  }
  return pairs;
}

const pairKey = (a, b) => JSON.stringify(a < b ? [a, b] : [b, a]);

function bestSweepAxis(list) {
  let sx = 0, sy = 0, sz = 0, sx2 = 0, sy2 = 0, sz2 = 0;
  const inv = 1 / list.length;
  for (let i = 0; i < list.length; i++) {
    const c = list[i].worldBounds.center;
    sx += c[0]; sy += c[1]; sz += c[2];
    sx2 += c[0] * c[0]; sy2 += c[1] * c[1]; sz2 += c[2] * c[2];
  }
  const vx = sx2 * inv - (sx * inv) ** 2;
  const vy = sy2 * inv - (sy * inv) ** 2;
  const vz = sz2 * inv - (sz * inv) ** 2;
  return vy > vx && vy >= vz ? 1 : vz > vx && vz > vy ? 2 : 0;
}

function checkOverlaps(nodes, skip, tolerance, report) {
  const rank = new Map(nodes.map((n, i) => [n, i])), found = [];
  const solid = nodes.filter((n) => n.collidable !== false && !n.allowOverlap);
  if (solid.length < 2) return;
  const axis = bestSweepAxis(solid);
  const a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
  const pad = tolerance != null && tolerance < 0 ? -tolerance : 0;
  solid.sort((a, b) => a.worldBounds.min[axis] - b.worldBounds.min[axis]);
  for (let i = 0; i < solid.length; i++) {
    const { min, max } = solid[i].worldBounds;
    const limit = max[axis] + pad;
    for (let j = i + 1; j < solid.length && solid[j].worldBounds.min[axis] < limit; j++) {
      const other = solid[j].worldBounds;
      if (other.min[a1] >= max[a1] + pad || other.max[a1] <= min[a1] - pad ||
          other.min[a2] >= max[a2] + pad || other.max[a2] <= min[a2] - pad) continue;
      const [a, b] = rank.get(solid[i]) < rank.get(solid[j]) ? [solid[i], solid[j]] : [solid[j], solid[i]];
      if (skip.has(pairKey(a.id, b.id))) continue;
      const hit = testObbOverlap(a.obb, b.obb, tolerance ?? overlapSlack(a.worldBounds, b.worldBounds));
      if (hit.overlaps) found.push({ a, b, hit });
    }
  }
  for (const { a, b, hit } of found.sort((p, q) => rank.get(p.a) - rank.get(q.a) || rank.get(p.b) - rank.get(q.b))) {
    report({
      code: 'OBB_OVERLAP',
      nodeA: a.id,
      nodeB: b.id,
      penetrationDepth: hit.penetrationDepth,
      penetrationVector: hit.penetrationVector,
      message: `Solid overlap between "${a.id}" and "${b.id}" (depth=${hit.penetrationDepth.toFixed(4)}m)`,
    });
  }
}

/**
 * Solve every constraint and pin, then report what could not be met, overlaps and pin clearance violations.
 * A resolved node's `size` is the size it was solved at: draw it at that size when `spanFrame` is set.
 */
export function solveConstraints(nodesInput, constraints = [], pins = [], env = {}) {
  warnUnknownKeys(env, ENV_KEYS, 'solveConstraints env');
  const conflicts = [], diagnostics = [];
  const report = (c) => conflicts.push({ severity: 'error', ...c });
  const conflict = (r, code, extra) => report({
    code,
    kind: r.kind,
    subject: r.subject,
    target: r.c.target ?? r.c.from ?? null,
    ...(r.pin ? { pinId: r.c.id ?? r.subject, target: r.c.socket ?? null } : { constraintIndex: r.index }),
    ...extra,
  });

  const s = {
    nodes: new Map(),
    home: new Map(),
    swings: new Map(),
    surfaces: createSurfaces(),
    effort: 0,
    maxEffort: 200_000,
    env: env ?? {},
    ids: [],
    idToIdx: new Map(),
    nodesByIdx: [],
    homeByIdx: [],
    holdersByIdx: [],
    localScratch: null,
  };
  const list = Array.isArray(nodesInput) ? nodesInput : Object.entries(nodesInput ?? {}).map(([id, n]) => ({ ...n, id }));
  for (const [i, raw] of list.entries()) {
    if (typeof raw?.id !== 'string' || raw.id === '') {
      report({ code: 'INVALID_NODE', message: `Node ${i} needs an "id" string, got ${raw === null || typeof raw !== 'object' ? raw : `id ${raw.id}`}` });
      continue;
    }
    if (s.nodes.has(raw.id)) {
      report({ code: 'DUPLICATE_NODE_ID', nodeId: raw.id, message: `Duplicate node id "${raw.id}" passed to solveConstraints` });
    }
    const n = readNode(raw, raw.id, report, diagnostics);
    s.nodes.set(raw.id, n);
    s.home.set(raw.id, { pos: [...n.pos], rot: [...n.rot], placed: raw.pos != null, keepsRotation: false });
  }

  // Assign deterministic compact integer IDs 0..N-1 in sorted node-ID order.
  const ids = [...s.nodes.keys()].sort();
  const nCount = ids.length;
  s.ids = ids;
  s.nodesByIdx = new Array(nCount);
  s.homeByIdx = new Array(nCount);
  s.holdersByIdx = new Array(nCount);
  s.localScratch = new Int32Array(nCount).fill(-1);
  for (let i = 0; i < nCount; i++) {
    const id = ids[i];
    s.idToIdx.set(id, i);
    s.nodesByIdx[i] = s.nodes.get(id);
    s.homeByIdx[i] = s.home.get(id);
  }

  // Pins first, then rules by priority and content, so the order they were listed in cannot matter.
  const bySortKey = (a, b) => a.rank - b.rank || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
  const pinList = (Array.isArray(pins) ? pins : Object.entries(pins ?? {}).map(([id, pin]) => ({ id, ...pin }))).map((raw) => {
    const c = { ...raw, space: raw.space ?? (raw.socket !== undefined ? 'socket' : 'world') };
    return { c, pin: true, kind: 'pin', rank: c.space === 'socket' ? 1 : 0, key: stableStringify(c) };
  }).sort(bySortKey).filter((r) => {
    const { conflicts: found, refs, label, nodeId } = readPin(r.c, s.nodes);
    conflicts.push(...found);
    return refs && Object.assign(r, { row: PIN_RULES[r.c.space], refs, label, subject: nodeId });
  });
  const ruleList = [...(constraints ?? [])].map((c, index) => ({
    c, index, kind: c?.kind, rank: PRIORITY.indexOf(c?.kind), key: stableStringify(c),
  })).sort(bySortKey).filter((r) => {
    const { conflicts: found, refs, label } = readConstraint(r.c, s.nodes, r.index);
    conflicts.push(...found);
    return refs && Object.assign(r, { row: RULES[r.kind], refs, label, subject: r.c.subject });
  });
  const all = [...pinList.filter((r) => r.subject !== null), ...ruleList];
  for (const r of all) {
    r.subjectIdx = s.idToIdx.get(r.subject);
    r.target = s.nodes.get(r.refs.target?.nodeId);
    r.targetIdx = r.refs.target?.nodeId !== undefined && r.refs.target?.nodeId !== null ? s.idToIdx.get(r.refs.target.nodeId) : -1;
    r.targetIndices = targetsOf(r).map((id) => s.idToIdx.get(id));
    r.home = s.homeByIdx[r.subjectIdx];
    r.grounds = [];
    if (r.pin && locksRotation(r.c)) r.home.keepsRotation = true;
  }

  findGrounds(all, s);
  const rules = dropCircles(all, ids, s.idToIdx, conflict);
  s.maxEffort += 20 * rules.length;

  // Build integer-indexed rule lists, forward dependencies, and reverse dependent adjacency
  const rulesByIdx = new Array(nCount);
  const depsByIdx = new Array(nCount);
  const dependentsByIdx = new Array(nCount);
  for (let i = 0; i < rules.length; i++) {
    const r = rules[i];
    const u = r.subjectIdx;
    if (!rulesByIdx[u]) {
      rulesByIdx[u] = [r];
      depsByIdx[u] = [];
    } else {
      rulesByIdx[u].push(r);
    }
    if (r.row.follows?.(r.c) !== false) {
      const deps = depsByIdx[u];
      for (let t = 0; t < r.targetIndices.length; t++) {
        const v = r.targetIndices[t];
        deps.push(v);
        if (!dependentsByIdx[v]) dependentsByIdx[v] = [u];
        else dependentsByIdx[v].push(u);
      }
      for (let g = 0; g < r.grounds.length; g++) {
        const gv = s.idToIdx.get(r.grounds[g].id);
        deps.push(gv);
        if (!dependentsByIdx[gv]) dependentsByIdx[gv] = [u];
        else dependentsByIdx[gv].push(u);
      }
    }
  }
  // Deduplicate reverse adjacency deterministically so dirty propagation never visits duplicates
  for (let v = 0; v < nCount; v++) {
    const rev = dependentsByIdx[v];
    if (rev && rev.length > 1) {
      rev.sort((a, b) => a - b);
      let w = 1;
      for (let r = 1; r < rev.length; r++) if (rev[r] !== rev[w - 1]) rev[w++] = rev[r];
      rev.length = w;
    }
  }

  for (const group of dependencyGroupsInt(nCount, depsByIdx)) {
    if (group.length > 1 || rulesByIdx[group[0]]) settle(group, rulesByIdx, dependentsByIdx, s, conflict);
  }

  for (const r of rules) checkRule(r, s, conflict, diagnostics);

  const skip = checkPinClearances(pinList, s, report);
  for (const r of all) {
    if (r.row.touches) for (const id of targetsOf(r)) skip.add(pairKey(r.subject, id));
  }
  const nodeList = [...s.nodes.values()];
  if (s.env.checkOverlaps !== false) checkOverlaps(nodeList, skip, s.env.overlapTolerance, report);

  const sockets = {};
  for (const n of nodeList) {
    n.matrix = Float32Array.from(n.matrix);
    for (const socket of Object.values(n.worldSockets)) sockets[socket.id] = socket;
  }
  return { resolvedNodes: Object.fromEntries(s.nodes), nodeList, sockets, conflicts, diagnostics };
}
