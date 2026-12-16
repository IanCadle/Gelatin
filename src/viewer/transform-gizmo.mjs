// @gelatin/engine/viewer/transform-gizmo — Wave 6 B7 Interactive 3D TransformGizmo (Translate / Rotate / Scale)
// Built natively on Wave 5 `lists.overlay` (`depthTest: false`) + capsule-SDF `RibbonLineDrawer` (`0 B` in eager `/viewer`).
import { eulerToQuat, mat4, quatNormalize, vec3 } from '../core/index.mjs';
import { bevelBox, cylinder, plane, sphere } from '../geom/primitives.mjs';

let _gizmoSeq = 0;

const AXIS_COLORS = /* @__PURE__ */ Object.freeze({
  X: '#ef4444', Y: '#22c55e', Z: '#3b82f6',
  XY: '#eab308', YZ: '#06b6d4', XZ: '#ec4899',
  XYZ: '#e5e7eb', HOVER: '#facc15',
});

function quatMul(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return quatNormalize([
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ]);
}

function quatRotateVec(q, v) {
  const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const vx = v[0], vy = v[1], vz = v[2];
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function quatFromAxisAngle(axis, angle) {
  const half = angle * 0.5, s = Math.sin(half), c = Math.cos(half);
  const len = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  return quatNormalize([(axis[0] / len) * s, (axis[1] / len) * s, (axis[2] / len) * s, c]);
}

/** Exact closest parameter `s` along line `(p0, d0)` to ray `(ro, rd)` + squared separation. */
function rayLineClosest(ro, rd, p0, d0) {
  const wx = ro[0] - p0[0], wy = ro[1] - p0[1], wz = ro[2] - p0[2];
  const b = d0[0] * rd[0] + d0[1] * rd[1] + d0[2] * rd[2];
  const d = d0[0] * wx + d0[1] * wy + d0[2] * wz;
  const e = rd[0] * wx + rd[1] * wy + rd[2] * wz;
  const denom = 1 - b * b;
  if (denom < 1e-6) return { s: d, t: Math.max(0, -e), dist2: Infinity };
  const s = (d - b * e) / denom;
  const t = (b * d - e) / denom;
  const cx = (p0[0] + d0[0] * s) - (ro[0] + rd[0] * t);
  const cy = (p0[1] + d0[1] * s) - (ro[1] + rd[1] * t);
  const cz = (p0[2] + d0[2] * s) - (ro[2] + rd[2] * t);
  return { s, t, dist2: cx * cx + cy * cy + cz * cz };
}

/** Ray-plane intersection `(ro + t*rd) dot n = p0 dot n`. Returns hit point + `t`, or null. */
function rayPlaneHit(ro, rd, p0, n) {
  const denom = rd[0] * n[0] + rd[1] * n[1] + rd[2] * n[2];
  if (Math.abs(denom) < 1e-6) return null;
  const t = ((p0[0] - ro[0]) * n[0] + (p0[1] - ro[1]) * n[1] + (p0[2] - ro[2]) * n[2]) / denom;
  if (t < 0) return null;
  return { t, point: [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t] };
}

function unprojectScreenRay(cam, ndcX, ndcY) {
  const vp = cam?.viewProjGL;
  if (!vp) {
    const eye = cam?.eye ?? [0, 0, 5];
    const tgt = cam?.target ?? [0, 0, 0];
    return { origin: [...eye], dir: vec3.normalize(vec3.sub(tgt, eye)) };
  }
  const inv = mat4.invert(vp, new Float32Array(16));
  if (!inv) {
    const eye = cam.eye ?? [0, 0, 5];
    return { origin: [...eye], dir: vec3.normalize(vec3.sub(cam.target ?? [0, 0, 0], eye)) };
  }
  const mul = (x, y, z) => {
    const ox = inv[0] * x + inv[4] * y + inv[8] * z + inv[12];
    const oy = inv[1] * x + inv[5] * y + inv[9] * z + inv[13];
    const oz = inv[2] * x + inv[6] * y + inv[10] * z + inv[14];
    const ow = inv[3] * x + inv[7] * y + inv[11] * z + inv[15];
    const iw = Math.abs(ow) > 1e-8 ? 1 / ow : 1;
    return [ox * iw, oy * iw, oz * iw];
  };
  const pNear = mul(ndcX, ndcY, -1);
  const pFar = mul(ndcX, ndcY, 1);
  const dir = vec3.normalize(vec3.sub(pFar, pNear));
  return { origin: cam.ortho ? pNear : [...(cam.eye ?? pNear)], dir };
}

function buildRingPoints(center, uAxis, vAxis, radius, segs = 36) {
  const pts = new Float32Array((segs + 1) * 3);
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2, ca = Math.cos(a) * radius, sa = Math.sin(a) * radius, o = i * 3;
    pts[o] = center[0] + uAxis[0] * ca + vAxis[0] * sa;
    pts[o + 1] = center[1] + uAxis[1] * ca + vAxis[1] * sa;
    pts[o + 2] = center[2] + uAxis[2] * ca + vAxis[2] * sa;
  }
  return pts;
}

function readObjectTransform(viewer, id, getScene = null) {
  const scObj = getScene?.() ?? viewer?.renderer?.scene ?? viewer?.scene;
  const obj = scObj?.objects?.find?.((o) => o.id === id);
  const tr = obj?.transform ?? obj ?? {};
  const p = tr.pos ?? obj?.pos;
  const pos = p ? [Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0] : [0, 0, 0];
  let quat;
  const q = tr.quat ?? obj?.quat;
  const r = tr.rot ?? obj?.rot;
  if (q) quat = quatNormalize([q[0], q[1], q[2], q[3]]);
  else if (r) quat = eulerToQuat(r[0] ?? 0, r[1] ?? 0, r[2] ?? 0);
  else quat = [0, 0, 0, 1];
  const sc = tr.scale ?? obj?.scale;
  const scale = typeof sc === 'number'
    ? [sc, sc, sc]
    : (sc ? [Number(sc[0]) || 1, Number(sc[1]) || 1, Number(sc[2]) || 1] : [1, 1, 1]);
  return { pos, quat, scale };
}

/**
 * Create an interactive 3D TransformGizmo (Translate / Rotate / Scale) using Wave 5 overlay primitives (`depthTest: false`)
 * and analytic ray-handle drag math that automatically pauses OrbitControls during active drags.
 */
export function createTransformGizmo(viewer, opts = {}) {
  const prefix = `__gelatin_gizmo_${++_gizmoSeq}_`;
  const state = {
    mode: opts.mode === 'rotate' || opts.mode === 'scale' ? opts.mode : 'translate',
    space: opts.space === 'local' ? 'local' : 'world',
    size: Math.max(0.1, Number(opts.size ?? 1.0)),
    showX: opts.showX !== false,
    showY: opts.showY !== false,
    showZ: opts.showZ !== false,
    translationSnap: opts.translationSnap ?? null,
    rotationSnap: opts.rotationSnap ?? null,
    scaleSnap: opts.scaleSnap ?? null,
    onChange: typeof opts.onChange === 'function' ? opts.onChange : null,
    onDragStart: typeof opts.onDragStart === 'function' ? opts.onDragStart : null,
    onDragEnd: typeof opts.onDragEnd === 'function' ? opts.onDragEnd : null,
  };

  let attachedIds = [];
  let hoveredAxis = null;
  let dragging = null; // { axis, startPos, startQuat, startScale, bases, startS, startHit, startAngle, targets, hadOrbit }
  let disposed = false;
  let visible = false;
  const overlayIds = new Set();

  // Shared lightweight handle tip meshes (built once lazily)
  const tipCone = cylinder(0.001, 0.06, 0.22, 12, 0);
  const tipCube = bevelBox(0.11, 0.11, 0.11, 0, 1);
  const centerBall = sphere(0.09, 10, 8);
  const planeQuad = plane(0.26, 0.26, 1, 1);

  const getScene = typeof opts.getScene === 'function' ? opts.getScene : null;
  const getOriginAndQuat = () => {
    if (!attachedIds.length) return null;
    if (attachedIds.length === 1) return readObjectTransform(viewer, attachedIds[0], getScene);
    let cx = 0, cy = 0, cz = 0;
    for (const id of attachedIds) {
      const t = readObjectTransform(viewer, id, getScene);
      cx += t.pos[0]; cy += t.pos[1]; cz += t.pos[2];
    }
    const inv = 1 / attachedIds.length;
    return { pos: [cx * inv, cy * inv, cz * inv], quat: [0, 0, 0, 1], scale: [1, 1, 1] };
  };

  const getAxes = (quat) => {
    if (state.space === 'local' && quat) {
      return {
        X: vec3.normalize(quatRotateVec(quat, [1, 0, 0])),
        Y: vec3.normalize(quatRotateVec(quat, [0, 1, 0])),
        Z: vec3.normalize(quatRotateVec(quat, [0, 0, 1])),
      };
    }
    return { X: [1, 0, 0], Y: [0, 1, 0], Z: [0, 0, 1] };
  };

  const computeScale = (origin) => {
    const cam = viewer?.getCamera?.();
    if (!cam) return state.size;
    if (cam.ortho) return Math.max(1e-4, state.size * (cam.orthoHeight ?? 5) * 0.14);
    const dist = Math.max(0.05, vec3.dist(cam.eye ?? [0, 0, 5], origin));
    return Math.max(1e-4, state.size * dist * Math.tan((cam.fovY ?? Math.PI / 4) * 0.5) * 0.28);
  };

  const hideOverlays = () => {
    for (const oid of overlayIds) viewer?.setVisible?.(oid, false);
    visible = false;
  };

  const applyTransform = (id, xform) => (viewer?.updateTransform ? viewer.updateTransform(id, xform) : viewer?.setTransform?.(id, xform));

  const upsertMesh = (key, mesh, color, xform, opacity = 0.96) => {
    const oid = prefix + key;
    const mat = { color, unlit: true, doubleSided: true, opacity, depthTest: false, depthWrite: false };
    if (!overlayIds.has(oid)) {
      overlayIds.add(oid);
      viewer?.add?.({ id: oid, mesh, material: mat, transform: xform, castShadow: false, receiveShadow: false });
    } else {
      viewer?.setVisible?.(oid, true);
      viewer?.setMesh?.(oid, mesh);
      viewer?.updateMaterial?.(oid, mat);
      applyTransform(oid, xform);
    }
  };

  const upsertLine = (key, pts, color, width = 3.2) => {
    const oid = prefix + key;
    overlayIds.add(oid);
    viewer?.drawLines?.(oid, pts, { color, width, depthTest: false, depthWrite: false, pairs: false });
    viewer?.setVisible?.(oid, true);
  };

  const update = () => {
    if (disposed || !viewer) return;
    const tr = getOriginAndQuat();
    if (!tr) { hideOverlays(); return; }
    visible = true;
    const origin = tr.pos;
    const axes = getAxes(tr.quat);
    const s = computeScale(origin);
    const active = dragging?.axis ?? hoveredAxis;

    // Hide all first so mode switches leave zero stale handles
    for (const oid of overlayIds) viewer?.setVisible?.(oid, false);

    const enabled = { X: state.showX, Y: state.showY, Z: state.showZ };
    const baseQuat = state.space === 'local' ? tr.quat : [0, 0, 0, 1];

    if (state.mode === 'translate' || state.mode === 'scale') {
      const tipMesh = state.mode === 'translate' ? tipCone : tipCube;
      const tipRot = {
        X: quatMul(baseQuat, quatFromAxisAngle([0, 0, 1], -Math.PI * 0.5)),
        Y: baseQuat,
        Z: quatMul(baseQuat, quatFromAxisAngle([1, 0, 0], Math.PI * 0.5)),
      };
      for (const k of ['X', 'Y', 'Z']) {
        if (!enabled[k]) continue;
        const a = axes[k];
        const col = active === k ? AXIS_COLORS.HOVER : AXIS_COLORS[k];
        const end = [origin[0] + a[0] * s, origin[1] + a[1] * s, origin[2] + a[2] * s];
        upsertLine(`axis_${k}`, new Float32Array([origin[0], origin[1], origin[2], end[0], end[1], end[2]]), col, active === k ? 4.5 : 3.2);
        upsertMesh(`tip_${k}`, tipMesh, col, { pos: end, quat: tipRot[k], scale: [s, s, s] }, 0.98);
      }
      if (state.mode === 'translate') {
        const planes = [
          ['XY', axes.X, axes.Y, quatMul(baseQuat, quatFromAxisAngle([1, 0, 0], Math.PI * 0.5))],
          ['XZ', axes.X, axes.Z, baseQuat],
          ['YZ', axes.Y, axes.Z, quatMul(baseQuat, quatFromAxisAngle([0, 0, 1], Math.PI * 0.5))],
        ];
        for (const [pk, u, v, pq] of planes) {
          if (!enabled[pk[0]] || !enabled[pk[1]]) continue;
          const col = active === pk ? AXIS_COLORS.HOVER : AXIS_COLORS[pk];
          const mid = [
            origin[0] + (u[0] + v[0]) * 0.31 * s,
            origin[1] + (u[1] + v[1]) * 0.31 * s,
            origin[2] + (u[2] + v[2]) * 0.31 * s,
          ];
          upsertMesh(`plane_${pk}`, planeQuad, col, { pos: mid, quat: pq, scale: [s, s, s] }, active === pk ? 0.65 : 0.35);
        }
      } else {
        const col = active === 'XYZ' ? AXIS_COLORS.HOVER : AXIS_COLORS.XYZ;
        upsertMesh('center_XYZ', centerBall, col, { pos: origin, scale: [s, s, s] }, 0.95);
      }
    } else {
      // Rotate mode: 3 orthogonal circles around X, Y, Z
      const rings = [['X', axes.Y, axes.Z], ['Y', axes.X, axes.Z], ['Z', axes.X, axes.Y]];
      for (const [k, u, v] of rings) {
        if (!enabled[k]) continue;
        const col = active === k ? AXIS_COLORS.HOVER : AXIS_COLORS[k];
        upsertLine(`ring_${k}`, buildRingPoints(origin, u, v, 0.95 * s, 36), col, active === k ? 4.5 : 3.0);
      }
    }
  };

  /** Analytic ray-handle hit test (returns `'X'|'Y'|'Z'|'XY'|'YZ'|'XZ'|'XYZ'` or `null`, zero GPU readback!). */
  const hitTestRay = (rayOrigin, rayDir) => {
    const tr = getOriginAndQuat();
    if (!tr) return null;
    const origin = tr.pos;
    const axes = getAxes(tr.quat);
    const s = computeScale(origin);
    const rd = vec3.normalize(rayDir);
    const enabled = { X: state.showX, Y: state.showY, Z: state.showZ };
    let bestAxis = null, bestT = Infinity;

    if (state.mode === 'scale') {
      // Center uniform-scale sphere
      const oc = vec3.sub(origin, rayOrigin);
      const t = vec3.dot(oc, rd);
      if (t > 0) {
        const proj = vec3.add(rayOrigin, vec3.scale(rd, t));
        if (vec3.dist(proj, origin) <= 0.16 * s) { bestAxis = 'XYZ'; bestT = t; }
      }
    }

    if (state.mode === 'translate' || state.mode === 'scale') {
      const thresh2 = (0.12 * s) ** 2;
      for (const k of ['X', 'Y', 'Z']) {
        if (!enabled[k]) continue;
        const hit = rayLineClosest(rayOrigin, rd, origin, axes[k]);
        if (hit.t > 0 && hit.s >= 0.08 * s && hit.s <= 1.25 * s && hit.dist2 <= thresh2 && hit.t < bestT) {
          bestT = hit.t; bestAxis = k;
        }
      }
      if (state.mode === 'translate') {
        const planes = [
          ['XY', axes.X, axes.Y, axes.Z],
          ['YZ', axes.Y, axes.Z, axes.X],
          ['XZ', axes.X, axes.Z, axes.Y],
        ];
        for (const [pk, u, v, n] of planes) {
          if (!enabled[pk[0]] || !enabled[pk[1]]) continue;
          const h = rayPlaneHit(rayOrigin, rd, origin, n);
          if (!h || h.t >= bestT) continue;
          const rel = vec3.sub(h.point, origin);
          const du = vec3.dot(rel, u) / s, dv = vec3.dot(rel, v) / s;
          if (du >= 0.16 && du <= 0.46 && dv >= 0.16 && dv <= 0.46) {
            bestT = h.t; bestAxis = pk;
          }
        }
      }
    } else {
      const ringR = 0.95 * s, band = 0.13 * s;
      for (const k of ['X', 'Y', 'Z']) {
        if (!enabled[k]) continue;
        const h = rayPlaneHit(rayOrigin, rd, origin, axes[k]);
        if (!h || h.t >= bestT) continue;
        const r = vec3.dist(h.point, origin);
        if (Math.abs(r - ringR) <= band) {
          bestT = h.t; bestAxis = k;
        }
      }
    }
    return bestAxis;
  };

  const screenRay = (clientX, clientY) => {
    const canvas = viewer?.canvas;
    const rect = canvas?.getBoundingClientRect?.() ?? { left: 0, top: 0, width: canvas?.width || 1, height: canvas?.height || 1 };
    const ndcX = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / Math.max(1, rect.height)) * 2;
    return unprojectScreenRay(viewer?.getCamera?.(), ndcX, ndcY);
  };

  const startDrag = (rayOrigin, rayDir, axisOverride = null) => {
    if (disposed || !attachedIds.length) return false;
    const axis = axisOverride ?? hitTestRay(rayOrigin, rayDir);
    if (!axis) return false;
    const tr = getOriginAndQuat();
    const axes = getAxes(tr.quat);
    const s = computeScale(tr.pos);
    const rd = vec3.normalize(rayDir);
    const targets = attachedIds.map((id) => ({ id, ...readObjectTransform(viewer, id, getScene) }));

    let startS = 0, startHit = null, startAngle = 0, planeNormal = null, rotU = null, rotV = null;
    if (state.mode === 'rotate') {
      planeNormal = axes[axis];
      rotU = axis === 'X' ? axes.Y : axes.X;
      rotV = vec3.cross(planeNormal, rotU);
      const h = rayPlaneHit(rayOrigin, rd, tr.pos, planeNormal);
      if (!h) return false;
      const rel = vec3.sub(h.point, tr.pos);
      startAngle = Math.atan2(vec3.dot(rel, rotV), vec3.dot(rel, rotU));
    } else if (axis.length === 2) {
      planeNormal = axis === 'XY' ? axes.Z : axis === 'YZ' ? axes.X : axes.Y;
      const h = rayPlaneHit(rayOrigin, rd, tr.pos, planeNormal);
      if (!h) return false;
      startHit = h.point;
    } else if (axis === 'XYZ') {
      const cam = viewer?.getCamera?.();
      planeNormal = vec3.normalize(vec3.sub(cam?.eye ?? [0, 0, 5], tr.pos));
      const h = rayPlaneHit(rayOrigin, rd, tr.pos, planeNormal);
      if (!h) return false;
      startHit = h.point;
    } else {
      startS = rayLineClosest(rayOrigin, rd, tr.pos, axes[axis]).s;
    }

    const hadOrbit = viewer?.setOrbitEnabled ? viewer.getOrbitEnabled?.() !== false : null;
    viewer?.setOrbitEnabled?.(false);

    dragging = { axis, startPos: tr.pos, startQuat: tr.quat, startScale: tr.scale, axes, scaleLen: s, startS, startHit, startAngle, planeNormal, rotU, rotV, targets, hadOrbit };
    update();
    state.onDragStart?.({ ids: [...attachedIds], axis, mode: state.mode });
    return true;
  };

  const updateDrag = (rayOrigin, rayDir) => {
    if (disposed || !dragging) return false;
    const rd = vec3.normalize(rayDir);
    const { axis, startPos, axes, scaleLen, startS, startHit, startAngle, planeNormal, rotU, rotV, targets } = dragging;

    if (state.mode === 'translate') {
      let delta = [0, 0, 0];
      if (axis.length === 1) {
        let d = rayLineClosest(rayOrigin, rd, startPos, axes[axis]).s - startS;
        if (state.translationSnap > 0) d = Math.round(d / state.translationSnap) * state.translationSnap;
        delta = vec3.scale(axes[axis], d);
      } else {
        const h = rayPlaneHit(rayOrigin, rd, startPos, planeNormal);
        if (!h) return false;
        const raw = vec3.sub(h.point, startHit);
        const u = axes[axis[0]], v = axes[axis[1]];
        let du = vec3.dot(raw, u), dv = vec3.dot(raw, v);
        if (state.translationSnap > 0) {
          du = Math.round(du / state.translationSnap) * state.translationSnap;
          dv = Math.round(dv / state.translationSnap) * state.translationSnap;
        }
        delta = vec3.add(vec3.scale(u, du), vec3.scale(v, dv));
      }
      for (const t of targets) {
        const pos = vec3.add(t.pos, delta);
        applyTransform(t.id, { pos, quat: t.quat, scale: t.scale });
        state.onChange?.({ id: t.id, pos, quat: t.quat, scale: t.scale, axis, mode: state.mode });
      }
    } else if (state.mode === 'rotate') {
      const h = rayPlaneHit(rayOrigin, rd, startPos, planeNormal);
      if (!h) return false;
      const rel = vec3.sub(h.point, startPos);
      let dAngle = Math.atan2(vec3.dot(rel, rotV), vec3.dot(rel, rotU)) - startAngle;
      if (state.rotationSnap > 0) dAngle = Math.round(dAngle / state.rotationSnap) * state.rotationSnap;
      const dq = quatFromAxisAngle(planeNormal, dAngle);
      for (const t of targets) {
        const quat = state.space === 'world' ? quatMul(dq, t.quat) : quatMul(t.quat, quatFromAxisAngle(axis === 'X' ? [1, 0, 0] : axis === 'Y' ? [0, 1, 0] : [0, 0, 1], dAngle));
        const pos = targets.length > 1 ? vec3.add(startPos, quatRotateVec(dq, vec3.sub(t.pos, startPos))) : t.pos;
        applyTransform(t.id, { pos, quat, scale: t.scale });
        state.onChange?.({ id: t.id, pos, quat, scale: t.scale, axis, mode: state.mode });
      }
    } else {
      // Scale
      let factor = [1, 1, 1];
      if (axis === 'XYZ') {
        const h = rayPlaneHit(rayOrigin, rd, startPos, planeNormal);
        if (!h) return false;
        const raw = vec3.sub(h.point, startHit);
        const cam = viewer?.getCamera?.();
        const right = cam?.right ?? [1, 0, 0];
        let f = Math.max(1e-4, 1 + vec3.dot(raw, right) / Math.max(scaleLen, 1e-4));
        if (state.scaleSnap > 0) f = Math.max(state.scaleSnap, Math.round(f / state.scaleSnap) * state.scaleSnap);
        factor = [f, f, f];
      } else {
        const d = rayLineClosest(rayOrigin, rd, startPos, axes[axis]).s - startS;
        let f = Math.max(1e-4, 1 + d / Math.max(scaleLen, 1e-4));
        if (state.scaleSnap > 0) f = Math.max(state.scaleSnap, Math.round(f / state.scaleSnap) * state.scaleSnap);
        const idx = axis === 'X' ? 0 : axis === 'Y' ? 1 : 2;
        factor[idx] = f;
      }
      for (const t of targets) {
        const scale = [t.scale[0] * factor[0], t.scale[1] * factor[1], t.scale[2] * factor[2]];
        applyTransform(t.id, { pos: t.pos, quat: t.quat, scale });
        state.onChange?.({ id: t.id, pos: t.pos, quat: t.quat, scale, axis, mode: state.mode });
      }
    }
    update();
    return true;
  };

  const endDrag = () => {
    if (!dragging) return false;
    const prev = dragging;
    dragging = null;
    if (prev.hadOrbit !== null) viewer?.setOrbitEnabled?.(prev.hadOrbit);
    update();
    state.onDragEnd?.({ ids: [...attachedIds], axis: prev.axis, mode: state.mode });
    return true;
  };

  // Capture-phase canvas pointer listeners so gizmo grabs cleanly without OrbitControls fighting
  const onPointerDown = (e) => {
    if (disposed || !attachedIds.length || e.button !== 0) return;
    const { origin, dir } = screenRay(e.clientX, e.clientY);
    if (startDrag(origin, dir)) {
      e.stopImmediatePropagation?.();
      e.preventDefault?.();
    }
  };
  const onPointerMove = (e) => {
    if (disposed || !attachedIds.length) return;
    const { origin, dir } = screenRay(e.clientX, e.clientY);
    if (dragging) {
      e.stopImmediatePropagation?.();
      e.preventDefault?.();
      updateDrag(origin, dir);
    } else {
      const next = hitTestRay(origin, dir);
      if (next !== hoveredAxis) { hoveredAxis = next; update(); }
    }
  };
  const onPointerUp = () => { if (dragging) endDrag(); };

  const canvas = viewer?.canvas;
  if (canvas?.addEventListener) {
    canvas.addEventListener('pointerdown', onPointerDown, true);
    canvas.addEventListener('pointermove', onPointerMove, true);
    if (typeof window !== 'undefined' && window.addEventListener) {
      window.addEventListener('pointerup', onPointerUp, true);
      window.addEventListener('pointercancel', onPointerUp, true);
    }
  }

  return {
    get mode() { return state.mode; },
    get space() { return state.space; },
    get size() { return state.size; },
    get attached() { return [...attachedIds]; },
    get attachedId() { return attachedIds[0] ?? null; },
    get hoveredAxis() { return hoveredAxis; },
    get dragging() { return Boolean(dragging); },
    get visible() { return visible; },
    attach(idOrIds) {
      if (disposed) return;
      attachedIds = Array.isArray(idOrIds) ? idOrIds.map(String) : (idOrIds != null ? [String(idOrIds)] : []);
      update();
    },
    detach() {
      if (dragging) endDrag();
      attachedIds = [];
      hoveredAxis = null;
      hideOverlays();
    },
    setMode(m) {
      if (m === 'translate' || m === 'rotate' || m === 'scale') { state.mode = m; update(); }
    },
    setSpace(s) {
      if (s === 'world' || s === 'local') { state.space = s; update(); }
    },
    setSize(n) {
      if (Number.isFinite(n) && n > 0) { state.size = Number(n); update(); }
    },
    setSnap(snaps = {}) {
      if ('translate' in snaps || 'translationSnap' in snaps) state.translationSnap = snaps.translate ?? snaps.translationSnap ?? null;
      if ('rotate' in snaps || 'rotationSnap' in snaps) state.rotationSnap = snaps.rotate ?? snaps.rotationSnap ?? null;
      if ('scale' in snaps || 'scaleSnap' in snaps) state.scaleSnap = snaps.scale ?? snaps.scaleSnap ?? null;
    },
    update,
    hitTestRay,
    screenRay,
    startDrag,
    updateDrag,
    endDrag,
    dispose() {
      if (disposed) return;
      if (dragging) endDrag();
      disposed = true;
      if (canvas?.removeEventListener) {
        canvas.removeEventListener('pointerdown', onPointerDown, true);
        canvas.removeEventListener('pointermove', onPointerMove, true);
      }
      if (typeof window !== 'undefined' && window.removeEventListener) {
        window.removeEventListener('pointerup', onPointerUp, true);
        window.removeEventListener('pointercancel', onPointerUp, true);
      }
      for (const oid of overlayIds) viewer?.remove?.(oid);
      overlayIds.clear();
      attachedIds = [];
    },
  };
}
