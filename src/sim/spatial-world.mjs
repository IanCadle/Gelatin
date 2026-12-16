// Zero-dependency spatial world backed by a flat typed-array Dynamic AABB Tree (fat AABBs, O(log N) updates),
// analytic ray-primitive tests, GJK-Ray continuous sweeps, Binned-SAH trimesh BVH, and 2D-DDA heightfields.

import { BODY_TYPES, BOX, CAPSULE, CYLINDER, HEIGHTFIELD, SHAPE_NAMES, SPHERE, TRIMESH, TYPE_NAMES, readBody } from './bodies.mjs';
import { buildBVH, castBVH, walkBVH } from './bvh.mjs';
import {
  CONTACT,
  FIRST,
  HIT,
  capsuleToTriangle,
  gjkCastCapsule,
  rayBox,
  rayBoxLocal,
  rayCapsuleLocal,
  rayCylinderLocal,
  raySphereLocal,
  setRay,
} from './casts.mjs';
import { checkCount, checkKeys } from './checks.mjs';
import {
  GROUND,
  castHeightfield,
  cellIndex,
  cellMisses,
  distanceToGround,
  eachCellTriangle,
  sampleGround,
  samplePatch,
} from './heightfield.mjs';
import {
  VEC_A,
  VEC_B,
  VEC_C,
  abs,
  blendPose,
  boxReach,
  dotRow,
  drift,
  hypot,
  max,
  min,
  quatToAxes,
  read,
  sqrt,
  toLocal,
  toWorld,
  write,
} from './math.mjs';
import {
  NEAR,
  PLANES,
  SEG_PAIR,
  TRI,
  TRI_POINT,
  boxHitsBox,
  boxHitsCylinder,
  closestOnTriangle,
  closestSegmentSegment,
  distanceToBox,
  distanceToCapsule,
  distanceToCylinder,
  loadTriangle,
  minAlongSegment,
  setNearest,
  triangleHitsBox,
} from './shapes.mjs';
import { createWorld } from './world.mjs';

// ---------------------------------------------------------------------------
// Dynamic AABB Tree (Erin Catto / Box2D style flat typed-array BVH, fat AABBs)
// ---------------------------------------------------------------------------

const FAT_PAD = 0.12;
const NULL_NODE = -1;

// Reentrant pooled query stacks for DynamicAABBTree.
const TREE_STACK_POOL = [];
function rentTreeStack() {
  return TREE_STACK_POOL.length ? TREE_STACK_POOL.pop() : new Int32Array(128);
}
function releaseTreeStack(st) {
  if (TREE_STACK_POOL.length < 16) TREE_STACK_POOL.push(st);
}

class DynamicAABBTree {
  constructor(initialCap = 64) {
    this.cap = max(32, initialCap);
    this.root = NULL_NODE;
    this.freeHead = 0;
    this.min = new Float32Array(this.cap * 3);
    this.max = new Float32Array(this.cap * 3);
    this.parent = new Int32Array(this.cap);
    this.left = new Int32Array(this.cap);
    this.right = new Int32Array(this.cap);
    this.height = new Int32Array(this.cap);
    this.body = new Int32Array(this.cap);
    this._initFree(0, this.cap);
  }

  _initFree(from, to) {
    for (let i = from; i < to - 1; i++) {
      this.parent[i] = i + 1;
      this.height[i] = -1;
      this.body[i] = NULL_NODE;
    }
    this.parent[to - 1] = NULL_NODE;
    this.height[to - 1] = -1;
    this.body[to - 1] = NULL_NODE;
  }

  clear() {
    this.root = NULL_NODE;
    this.freeHead = 0;
    this._initFree(0, this.cap);
  }

  /** Shift all live tree node bounds by `(dx, dy, dz)` in O(N) without rebuilding or losing AVL balance. */
  shiftAll(dx, dy, dz) {
    if (this.root === NULL_NODE || (!dx && !dy && !dz)) return;
    const mn = this.min, mx = this.max, h = this.height;
    for (let i = 0; i < this.cap; i++) {
      if (h[i] < 0) continue;
      const at = i * 3;
      mn[at] += dx; mn[at + 1] += dy; mn[at + 2] += dz;
      mx[at] += dx; mx[at + 1] += dy; mx[at + 2] += dz;
    }
  }

  _allocNode() {
    if (this.freeHead === NULL_NODE) {
      const oldCap = this.cap;
      const newCap = oldCap * 2;
      const growF = (arr) => { const n = new Float32Array(newCap * 3); n.set(arr); return n; };
      const growI = (arr) => { const n = new Int32Array(newCap); n.set(arr); return n; };
      this.min = growF(this.min);
      this.max = growF(this.max);
      this.parent = growI(this.parent);
      this.left = growI(this.left);
      this.right = growI(this.right);
      this.height = growI(this.height);
      this.body = growI(this.body);
      this.cap = newCap;
      this._initFree(oldCap, newCap);
      this.freeHead = oldCap;
    }
    const id = this.freeHead;
    this.freeHead = this.parent[id];
    this.parent[id] = NULL_NODE;
    this.left[id] = NULL_NODE;
    this.right[id] = NULL_NODE;
    this.height[id] = 0;
    this.body[id] = NULL_NODE;
    return id;
  }

  _freeNode(id) {
    this.parent[id] = this.freeHead;
    this.height[id] = -1;
    this.body[id] = NULL_NODE;
    this.freeHead = id;
  }

  insert(bodySlot, x0, y0, z0, x1, y1, z1) {
    const leaf = this._allocNode();
    const at = leaf * 3;
    this.min[at] = x0 - FAT_PAD;
    this.min[at + 1] = y0 - FAT_PAD;
    this.min[at + 2] = z0 - FAT_PAD;
    this.max[at] = x1 + FAT_PAD;
    this.max[at + 1] = y1 + FAT_PAD;
    this.max[at + 2] = z1 + FAT_PAD;
    this.body[leaf] = bodySlot;
    this.height[leaf] = 0;
    this._insertLeaf(leaf);
    return leaf;
  }

  remove(leaf) {
    if (leaf === NULL_NODE) return;
    this._removeLeaf(leaf);
    this._freeNode(leaf);
  }

  /** Update body leaf in O(1) if still inside fat AABB, else O(log N) remove+reinsert. */
  update(leaf, x0, y0, z0, x1, y1, z1, dx = 0, dy = 0, dz = 0) {
    const at = leaf * 3;
    if (
      x0 >= this.min[at] && y0 >= this.min[at + 1] && z0 >= this.min[at + 2] &&
      x1 <= this.max[at] && y1 <= this.max[at + 1] && z1 <= this.max[at + 2]
    ) {
      return;
    }
    this._removeLeaf(leaf);
    let minX = x0 - FAT_PAD, minY = y0 - FAT_PAD, minZ = z0 - FAT_PAD;
    let maxX = x1 + FAT_PAD, maxY = y1 + FAT_PAD, maxZ = z1 + FAT_PAD;
    // Velocity lookahead widens fat box along motion direction to avoid frequent re-inserts.
    if (dx < 0) minX += dx * 2; else maxX += dx * 2;
    if (dy < 0) minY += dy * 2; else maxY += dy * 2;
    if (dz < 0) minZ += dz * 2; else maxZ += dz * 2;
    this.min[at] = minX; this.min[at + 1] = minY; this.min[at + 2] = minZ;
    this.max[at] = maxX; this.max[at + 1] = maxY; this.max[at + 2] = maxZ;
    this._insertLeaf(leaf);
  }

  _area(n) {
    const at = n * 3;
    const dx = this.max[at] - this.min[at];
    const dy = this.max[at + 1] - this.min[at + 1];
    const dz = this.max[at + 2] - this.min[at + 2];
    return dx * dy + dy * dz + dz * dx;
  }

  _unionArea(n, lx0, ly0, lz0, lx1, ly1, lz1) {
    const at = n * 3;
    const dx = (this.max[at] > lx1 ? this.max[at] : lx1) - (this.min[at] < lx0 ? this.min[at] : lx0);
    const dy = (this.max[at + 1] > ly1 ? this.max[at + 1] : ly1) - (this.min[at + 1] < ly0 ? this.min[at + 1] : ly0);
    const dz = (this.max[at + 2] > lz1 ? this.max[at + 2] : lz1) - (this.min[at + 2] < lz0 ? this.min[at + 2] : lz0);
    return dx * dy + dy * dz + dz * dx;
  }

  _refit(n, c1, c2) {
    const a = n * 3, b = c1 * 3, c = c2 * 3;
    this.min[a]     = this.min[b]     < this.min[c]     ? this.min[b]     : this.min[c];
    this.min[a + 1] = this.min[b + 1] < this.min[c + 1] ? this.min[b + 1] : this.min[c + 1];
    this.min[a + 2] = this.min[b + 2] < this.min[c + 2] ? this.min[b + 2] : this.min[c + 2];
    this.max[a]     = this.max[b]     > this.max[c]     ? this.max[b]     : this.max[c];
    this.max[a + 1] = this.max[b + 1] > this.max[c + 1] ? this.max[b + 1] : this.max[c + 1];
    this.max[a + 2] = this.max[b + 2] > this.max[c + 2] ? this.max[b + 2] : this.max[c + 2];
    this.height[n] = 1 + (this.height[c1] > this.height[c2] ? this.height[c1] : this.height[c2]);
  }

  _insertLeaf(leaf) {
    if (this.root === NULL_NODE) {
      this.root = leaf;
      this.parent[leaf] = NULL_NODE;
      return;
    }
    const lat = leaf * 3;
    const lx0 = this.min[lat], ly0 = this.min[lat + 1], lz0 = this.min[lat + 2];
    const lx1 = this.max[lat], ly1 = this.max[lat + 1], lz1 = this.max[lat + 2];

    // Greedy SAH descent to choose best sibling.
    let index = this.root;
    while (this.left[index] !== NULL_NODE) {
      const c1 = this.left[index];
      const c2 = this.right[index];
      const area = this._area(index);
      const combinedArea = this._unionArea(index, lx0, ly0, lz0, lx1, ly1, lz1);
      const cost = 2 * combinedArea;
      const inheritanceCost = 2 * (combinedArea - area);

      const cost1 = this.left[c1] === NULL_NODE
        ? this._unionArea(c1, lx0, ly0, lz0, lx1, ly1, lz1) + inheritanceCost
        : (this._unionArea(c1, lx0, ly0, lz0, lx1, ly1, lz1) - this._area(c1)) + inheritanceCost;
      const cost2 = this.left[c2] === NULL_NODE
        ? this._unionArea(c2, lx0, ly0, lz0, lx1, ly1, lz1) + inheritanceCost
        : (this._unionArea(c2, lx0, ly0, lz0, lx1, ly1, lz1) - this._area(c2)) + inheritanceCost;

      if (cost < cost1 && cost < cost2) break;
      index = cost1 < cost2 ? c1 : c2;
    }

    const sibling = index;
    const oldParent = this.parent[sibling];
    const newParent = this._allocNode();
    this.parent[newParent] = oldParent;
    this.left[newParent] = sibling;
    this.right[newParent] = leaf;
    this.parent[sibling] = newParent;
    this.parent[leaf] = newParent;
    this._refit(newParent, sibling, leaf);

    if (oldParent !== NULL_NODE) {
      if (this.left[oldParent] === sibling) this.left[oldParent] = newParent;
      else this.right[oldParent] = newParent;
    } else {
      this.root = newParent;
    }

    // Walk back up refitting and AVL-balancing.
    index = this.parent[leaf];
    while (index !== NULL_NODE) {
      index = this._balance(index);
      this._refit(index, this.left[index], this.right[index]);
      index = this.parent[index];
    }
  }

  _removeLeaf(leaf) {
    if (leaf === this.root) {
      this.root = NULL_NODE;
      return;
    }
    const parent = this.parent[leaf];
    const grandParent = this.parent[parent];
    const sibling = this.left[parent] === leaf ? this.right[parent] : this.left[parent];

    if (grandParent !== NULL_NODE) {
      if (this.left[grandParent] === parent) this.left[grandParent] = sibling;
      else this.right[grandParent] = sibling;
      this.parent[sibling] = grandParent;
      this._freeNode(parent);

      let index = grandParent;
      while (index !== NULL_NODE) {
        index = this._balance(index);
        this._refit(index, this.left[index], this.right[index]);
        index = this.parent[index];
      }
    } else {
      this.root = sibling;
      this.parent[sibling] = NULL_NODE;
      this._freeNode(parent);
    }
  }

  _balance(iA) {
    if (this.left[iA] === NULL_NODE || this.height[iA] < 2) return iA;
    const iB = this.left[iA];
    const iC = this.right[iA];
    const balance = this.height[iC] - this.height[iB];

    if (balance > 1) {
      const iF = this.left[iC];
      const iG = this.right[iC];
      this.left[iC] = iA;
      this.parent[iC] = this.parent[iA];
      this.parent[iA] = iC;
      if (this.parent[iC] !== NULL_NODE) {
        if (this.left[this.parent[iC]] === iA) this.left[this.parent[iC]] = iC;
        else this.right[this.parent[iC]] = iC;
      } else {
        this.root = iC;
      }
      if (this.height[iF] > this.height[iG]) {
        this.right[iC] = iF;
        this.right[iA] = iG;
        this.parent[iG] = iA;
        this._refit(iA, iB, iG);
        this._refit(iC, iA, iF);
      } else {
        this.right[iC] = iG;
        this.right[iA] = iF;
        this.parent[iF] = iA;
        this._refit(iA, iB, iF);
        this._refit(iC, iA, iG);
      }
      return iC;
    }

    if (balance < -1) {
      const iD = this.left[iB];
      const iE = this.right[iB];
      this.left[iB] = iA;
      this.parent[iB] = this.parent[iA];
      this.parent[iA] = iB;
      if (this.parent[iB] !== NULL_NODE) {
        if (this.left[this.parent[iB]] === iA) this.left[this.parent[iB]] = iB;
        else this.right[this.parent[iB]] = iB;
      } else {
        this.root = iB;
      }
      if (this.height[iD] > this.height[iE]) {
        this.right[iB] = iD;
        this.left[iA] = iE;
        this.parent[iE] = iA;
        this._refit(iA, iC, iE);
        this._refit(iB, iA, iD);
      } else {
        this.right[iB] = iE;
        this.left[iA] = iD;
        this.parent[iD] = iA;
        this._refit(iA, iC, iD);
        this._refit(iB, iA, iE);
      }
      return iB;
    }
    return iA;
  }

  /** Collect all body slots whose fat AABB overlaps [x0..x1, y0..y1, z0..z1] into `out`, sorted by slot. */
  queryBox(x0, y0, z0, x1, y1, z1, tightAabb, out) {
    if (this.root === NULL_NODE) return out;
    let st = rentTreeStack();
    try {
      let top = 0;
      st[top++] = this.root;
      const mn = this.min, mx = this.max, left = this.left, right = this.right, body = this.body;
      while (top > 0) {
        const n = st[--top];
        const at = n * 3;
        if (mx[at] < x0 || mn[at] > x1 || mx[at + 1] < y0 || mn[at + 1] > y1 || mx[at + 2] < z0 || mn[at + 2] > z1) continue;
        const l = left[n];
        if (l === NULL_NODE) {
          const slot = body[n];
          const bAt = slot * 6;
          if (
            tightAabb[bAt + 3] >= x0 && tightAabb[bAt] <= x1 &&
            tightAabb[bAt + 4] >= y0 && tightAabb[bAt + 1] <= y1 &&
            tightAabb[bAt + 5] >= z0 && tightAabb[bAt + 2] <= z1
          ) {
            out.push(slot);
          }
        } else {
          if (top + 2 > st.length) {
            const grown = new Int32Array(st.length * 2);
            grown.set(st);
            st = grown;
          }
          st[top++] = right[n];
          st[top++] = l;
        }
      }
    } finally {
      releaseTreeStack(st);
    }
    if (out.length > 1) out.sort((a, b) => a - b);
    return out;
  }

  /** Collect all body slots whose fat AABB intersects the current `RAY` (padded by `pad` and vertical `length`). */
  queryRay(pad, length, maxT, tightAabb, out) {
    if (this.root === NULL_NODE) return out;
    let st = rentTreeStack();
    try {
      let top = 0;
      st[top++] = this.root;
      const mn = this.min, mx = this.max, left = this.left, right = this.right, body = this.body;
      while (top > 0) {
        const n = st[--top];
        const at = n * 3;
        if (
          rayBox(
            mn[at] - pad,
            mn[at + 1] - length - pad,
            mn[at + 2] - pad,
            mx[at] + pad,
            mx[at + 1] + pad,
            mx[at + 2] + pad,
            maxT,
          ) < 0
        ) continue;
        const l = left[n];
        if (l === NULL_NODE) {
          const slot = body[n];
          const bAt = slot * 6;
          if (
            rayBox(
              tightAabb[bAt] - pad,
              tightAabb[bAt + 1] - length - pad,
              tightAabb[bAt + 2] - pad,
              tightAabb[bAt + 3] + pad,
              tightAabb[bAt + 4] + pad,
              tightAabb[bAt + 5] + pad,
              maxT,
            ) >= 0
          ) {
            out.push(slot);
          }
        } else {
          if (top + 2 > st.length) {
            const grown = new Int32Array(st.length * 2);
            grown.set(st);
            st = grown;
          }
          st[top++] = right[n];
          st[top++] = l;
        }
      }
    } finally {
      releaseTreeStack(st);
    }
    if (out.length > 1) out.sort((a, b) => a - b);
    return out;
  }
}

export function createSpatialWorld(opts = {}) {
  checkKeys(opts, ['fixedDt', 'maxSubSteps', 'maxBodies', 'floatingOrigin', 'physicsSector', 'sectorSize'], 'createSpatialWorld()');
  const WIDTHS = [1, 2, 3, 3, 4, 4, 3, 3, 3, 9, 6]; // numbers per slot, in the order of the arrays in grow()
  // `flags` of a slot: these two bits, the body type from bit 3 on, the shape from bit 5 on.
  const ACTIVE = 1;
  const PLACED = 2; // moved by hand since the last tick, so `prevPos` and `prevQuat` already hold where it came from
  let capacity = max(16, checkCount(opts.maxBodies ?? 256, 'createSpatialWorld()', 'maxBodies'));
  let slotCount = 0;
  let flags;
  let layers; // layer, mask
  let pos;
  let prevPos;
  let quat;
  let prevQuat;
  let linVel;
  let angVel;
  let sizes; // half sizes of a box, else radius and half height
  let axes;
  let aabb; // low corner, high corner, in the world
  let leafOf = new Int32Array(capacity).fill(NULL_NODE);

  function grow(size) {
    const old = [flags, layers, pos, prevPos, quat, prevQuat, linVel, angVel, sizes, axes, aabb];
    [flags, layers, pos, prevPos, quat, prevQuat, linVel, angVel, sizes, axes, aabb] = WIDTHS.map((width, k) => {
      const bigger = new (k === 0 ? Uint16Array : k === 1 ? Uint32Array : Float32Array)(size * width);
      if (old[k]) bigger.set(old[k]);
      return bigger;
    });
    const nextLeaf = new Int32Array(size).fill(NULL_NODE);
    if (leafOf) nextLeaf.set(leafOf);
    leafOf = nextLeaf;
    capacity = size;
  }

  grow(capacity);
  const tree = new DynamicAABBTree(capacity * 2);
  const shapeData = [];
  const ids = [];
  const objectIds = [];
  const slotOf = new Map();
  const free = [];
  const isActive = (i) => (flags[i] & ACTIVE) !== 0;
  const typeOf = (i) => (flags[i] >> 3) & 3;
  const kindOf = (i) => (flags[i] >> 5) & 7;

  const toBodySpace = (i, x, y, z, out) => {
    const at = i * 3;
    toLocal(axes, i * 9, x - pos[at], y - pos[at + 1], z - pos[at + 2], out);
  };

  const describe = (i) => ({
    id: ids[i],
    objectId: objectIds[i],
    type: TYPE_NAMES[typeOf(i)],
    shape: SHAPE_NAMES[kindOf(i)],
    pos: read(pos, i * 3, 3),
    quat: read(quat, i * 4, 4),
    linVel: read(linVel, i * 3, 3),
    angVel: read(angVel, i * 3, 3),
    layer: layers[i * 2],
    mask: layers[i * 2 + 1],
  });

  const describeShape = (i) => {
    const kind = kindOf(i);
    const type = SHAPE_NAMES[kind];
    const [radius, halfHeight] = read(sizes, i * 3, 2);
    if (kind === SPHERE) return { type, radius };
    if (kind === BOX) return { type, halfExtents: read(sizes, i * 3, 3) };
    if (kind === TRIMESH) return { type, positions: [...shapeData[i].positions], indices: [...shapeData[i].indices] };
    if (kind !== HEIGHTFIELD) return { type, radius, halfHeight };
    const { heightAt, heights, cols, rows, sizeX, sizeZ, originX, originZ } = shapeData[i];
    return heightAt ? { type, isAnalytic: true } : { type, heights: [...heights], cols, rows, sizeX, sizeZ, originX, originZ };
  };

  const keepPose = (i) => {
    const at3 = i * 3;
    const at4 = i * 4;
    for (let k = 0; k < 3; k++) prevPos[at3 + k] = pos[at3 + k];
    for (let k = 0; k < 4; k++) prevQuat[at4 + k] = quat[at4 + k];
  };

  const clear = () => {
    flags.fill(0);
    leafOf.fill(NULL_NODE);
    tree.clear();
    slotOf.clear();
    free.length = shapeData.length = ids.length = objectIds.length = 0;
    slotCount = 0;
  };

  /** The axes, tight AABB, and Dynamic AABB Tree leaf that follow from where a body is. */
  function updateDerived(i, dx = 0, dy = 0, dz = 0) {
    const at3 = i * 3;
    const at6 = i * 6;
    const at9 = i * 9;
    const kind = kindOf(i);
    quatToAxes(quat, i * 4, axes, at9);
    VEC_B.set(pos.subarray(at3, at3 + 3));
    if (kind === SPHERE) VEC_A.fill(sizes[at3]);
    else if (kind === BOX) boxReach(axes, at9, sizes[at3], sizes[at3 + 1], sizes[at3 + 2], VEC_A);
    else if (kind === CAPSULE || kind === CYLINDER) {
      const radius = sizes[at3];
      const half = sizes[at3 + 1];
      const flat = kind === CYLINDER;
      for (let k = 0; k < 3; k++) {
        const up = axes[at9 + 3 + k];
        VEC_A[k] = abs(up) * half + radius * (flat ? sqrt(max(0, 1 - up * up)) : 1);
      }
    } else {
      const data = shapeData[i];
      const terrain = kind === HEIGHTFIELD;
      const low = terrain ? data.bounds : data.bvhMin;
      const high = terrain ? data.bounds : data.bvhMax;
      const highAt = terrain ? 3 : 0;
      toWorld(axes, at9, (low[0] + high[highAt]) * 0.5, (low[1] + high[highAt + 1]) * 0.5, (low[2] + high[highAt + 2]) * 0.5, VEC_C);
      for (let k = 0; k < 3; k++) VEC_B[k] += VEC_C[k];
      boxReach(
        axes,
        at9,
        (high[highAt] - low[0]) * 0.5,
        (high[highAt + 1] - low[1]) * 0.5 + (terrain ? 1e-3 : 0),
        (high[highAt + 2] - low[2]) * 0.5,
        VEC_A,
      );
    }
    const minX = VEC_B[0] - VEC_A[0], minY = VEC_B[1] - VEC_A[1], minZ = VEC_B[2] - VEC_A[2];
    const maxX = VEC_B[0] + VEC_A[0], maxY = VEC_B[1] + VEC_A[1], maxZ = VEC_B[2] + VEC_A[2];
    aabb[at6] = minX; aabb[at6 + 1] = minY; aabb[at6 + 2] = minZ;
    aabb[at6 + 3] = maxX; aabb[at6 + 4] = maxY; aabb[at6 + 5] = maxZ;

    const leaf = leafOf[i];
    if (leaf === NULL_NODE) leafOf[i] = tree.insert(i, minX, minY, minZ, maxX, maxY, maxZ);
    else tree.update(leaf, minX, minY, minZ, maxX, maxY, maxZ, dx, dy, dz);
  }

  function add(body) {
    const i = free.length ? free.pop() : slotCount++;
    const at3 = i * 3;
    const at4 = i * 4;
    if (i >= capacity) grow(capacity * 2);
    flags[i] = ACTIVE | (BODY_TYPES[body.type] << 3) | (body.kind << 5);
    layers[i * 2] = body.layer;
    layers[i * 2 + 1] = body.mask;
    shapeData[i] = body.kind === TRIMESH && !body.data.bvhMin ? buildBVH(body.data) : body.data;
    ids[i] = body.id;
    objectIds[i] = body.objectId;
    slotOf.set(body.id, i);
    write(sizes, at3, body.dim, 3);
    write(linVel, at3, body.linVel, 3);
    write(angVel, at3, body.angVel, 3);
    write(pos, at3, body.pos, 3);
    write(prevPos, at3, body.prevPos ?? body.pos, 3);
    write(quat, at4, body.quat, 4);
    write(prevQuat, at4, body.prevQuat ?? body.quat, 4);
    if (body.placed) flags[i] |= PLACED;
    leafOf[i] = NULL_NODE;
    updateDerived(i);
  }

  /** Calls back for each triangle (in `TRI`, world space) of terrain or mesh `i` that may touch a world box, until that returns false. */
  function eachTri(i, cx, cy, cz, halfX, halfY, halfZ, callback) {
    const data = shapeData[i];
    const at3 = i * 3;
    const at9 = i * 9;
    const atX = pos[at3];
    const atY = pos[at3 + 1];
    const atZ = pos[at3 + 2];
    toBodySpace(i, cx, cy, cz, VEC_A);
    const rx = abs(axes[at9]) * halfX + abs(axes[at9 + 1]) * halfY + abs(axes[at9 + 2]) * halfZ + 1e-5;
    const ry = abs(axes[at9 + 3]) * halfX + abs(axes[at9 + 4]) * halfY + abs(axes[at9 + 5]) * halfZ + 1e-5;
    const rz = abs(axes[at9 + 6]) * halfX + abs(axes[at9 + 7]) * halfY + abs(axes[at9 + 8]) * halfZ + 1e-5;
    const lowX = VEC_A[0] - rx, lowY = VEC_A[1] - ry, lowZ = VEC_A[2] - rz;
    const highX = VEC_A[0] + rx, highY = VEC_A[1] + ry, highZ = VEC_A[2] + rz;
    if (kindOf(i) === TRIMESH) {
      const { positions: points, indices: corners, bvhMin: boxMin, bvhMax: boxMax, triOrder: order } = data;
      walkBVH(
        data,
        (node) => {
          const at = node * 3;
          return boxMax[at] < lowX || boxMin[at] > highX || boxMax[at + 1] < lowY || boxMin[at + 1] > highY || boxMax[at + 2] < lowZ || boxMin[at + 2] > highZ ? -1 : 0;
        },
        (start, end) => {
          for (let k = start; k < end; k++) {
            loadTriangle(points, corners, order[k] * 3, atX, atY, atZ, axes, at9);
            if (callback() === false) return false;
          }
        },
      );
      return;
    }
    const field = data.heightAt ? samplePatch(data, lowX, lowZ, highX, highZ) : data;
    if (!field) return;
    const { heights, cols } = field;
    let more = true;
    for (
      let iz = cellIndex(lowZ, field.originZ, field.cellZ, field.rows),
        lastZ = cellIndex(highZ, field.originZ, field.cellZ, field.rows);
      iz <= lastZ;
      iz++
    )
      for (
        let ix = cellIndex(lowX, field.originX, field.cellX, cols), lastX = cellIndex(highX, field.originX, field.cellX, cols);
        ix <= lastX;
        ix++
      ) {
        if (cellMisses(heights, cols, iz * cols + ix, lowY, highY)) continue;
        eachCellTriangle(field, atX, atY, atZ, axes, at9, ix, iz, () => {
          more &&= callback() !== false;
        });
        if (!more) return;
      }
  }

  // Terrain is solid underneath: a shape whose centre is below the surface counts as touching it.
  const buried = (i, x, y, z) => {
    if (kindOf(i) !== HEIGHTFIELD) return false;
    toBodySpace(i, x, y, z, VEC_B);
    return sampleGround(shapeData[i], VEC_B[0], VEC_B[2]) && VEC_B[1] <= GROUND[0];
  };

  // A box as the body at hand sees it.
  const boxCenter = new Float64Array(3);
  const boxAxes = new Float64Array(9);

  /** World-space support function of primitive body `i` (SPHERE, BOX, CAPSULE, CYLINDER) along direction `(vx, vy, vz)`. */
  function supportBody(vx, vy, vz, out, i) {
    const at3 = i * 3;
    const at9 = i * 9;
    const kind = kindOf(i);
    const bx = pos[at3], by = pos[at3 + 1], bz = pos[at3 + 2];
    const s0 = sizes[at3], s1 = sizes[at3 + 1], s2 = sizes[at3 + 2];
    if (kind === SPHERE) {
      const l = hypot(vx, vy, vz);
      if (l > 1e-12) {
        const inv = s0 / l;
        out[0] = bx + vx * inv; out[1] = by + vy * inv; out[2] = bz + vz * inv;
      } else {
        out[0] = bx + s0; out[1] = by; out[2] = bz;
      }
      return;
    }
    const lx = dotRow(axes, at9, vx, vy, vz);
    const ly = dotRow(axes, at9 + 3, vx, vy, vz);
    const lz = dotRow(axes, at9 + 6, vx, vy, vz);
    let px, py, pz;
    if (kind === BOX) {
      px = lx >= 0 ? s0 : -s0;
      py = ly >= 0 ? s1 : -s1;
      pz = lz >= 0 ? s2 : -s2;
    } else if (kind === CAPSULE) {
      const l = hypot(lx, ly, lz);
      const inv = l > 1e-12 ? s0 / l : 0;
      px = lx * inv;
      py = (ly >= 0 ? s1 : -s1) + ly * inv;
      pz = lz * inv;
    } else {
      // CYLINDER
      const rad = hypot(lx, lz);
      if (rad > 1e-12) {
        const inv = s0 / rad;
        px = lx * inv;
        pz = lz * inv;
      } else {
        px = s0;
        pz = 0;
      }
      py = ly >= 0 ? s1 : -s1;
    }
    out[0] = bx + axes[at9] * px + axes[at9 + 3] * py + axes[at9 + 6] * pz;
    out[1] = by + axes[at9 + 1] * px + axes[at9 + 4] * py + axes[at9 + 7] * pz;
    out[2] = bz + axes[at9 + 2] * px + axes[at9 + 5] * py + axes[at9 + 8] * pz;
  }

  /** Write into `CONTACT` how an upright segment stands to body `i`, which is not terrain or a mesh. */
  function capsuleToBody(px, py, pz, length, i) {
    const at3 = i * 3;
    const at9 = i * 9;
    const kind = kindOf(i);
    const bx = pos[at3];
    const by = pos[at3 + 1];
    const bz = pos[at3 + 2];
    const sizeX = sizes[at3];
    const sizeY = sizes[at3 + 1];
    toLocal(axes, at9, px - bx, py - by, pz - bz, VEC_A);
    const ux = axes[at9 + 1] * length;
    const uy = axes[at9 + 4] * length;
    const uz = axes[at9 + 7] * length;
    if (kind === SPHERE || kind === CAPSULE) {
      // Exact analytic segment-to-segment (zero iterations!).
      const hh = kind === CAPSULE ? sizeY : 0;
      const dSq = closestSegmentSegment(VEC_A[0], VEC_A[1], VEC_A[2], VEC_A[0] + ux, VEC_A[1] + uy, VEC_A[2] + uz, 0, -hh, 0, 0, hh, 0);
      const dist = sqrt(dSq);
      setNearest(SEG_PAIR[3], SEG_PAIR[4], SEG_PAIR[5], SEG_PAIR[0], SEG_PAIR[1], SEG_PAIR[2]);
      NEAR[0] = SEG_PAIR[3] + NEAR[3] * sizeX;
      NEAR[1] = SEG_PAIR[4] + NEAR[4] * sizeX;
      NEAR[2] = SEG_PAIR[5] + NEAR[5] * sizeX;
      CONTACT[0] = dist - sizeX;
    } else {
      const distanceAt =
        kind === BOX
          ? (x, y, z) => distanceToBox(x, y, z, sizeX, sizeY, sizes[at3 + 2])
          : (x, y, z) => distanceToCylinder(x, y, z, sizeX, sizeY);
      CONTACT[0] = minAlongSegment(distanceAt, VEC_A[0], VEC_A[1], VEC_A[2], ux, uy, uz);
    }
    toWorld(axes, at9, NEAR[0], NEAR[1], NEAR[2], VEC_C);
    toWorld(axes, at9, NEAR[3], NEAR[4], NEAR[5], VEC_B);
    CONTACT[1] = bx + VEC_C[0];
    CONTACT[2] = by + VEC_C[1];
    CONTACT[3] = bz + VEC_C[2];
    write(CONTACT, 4, VEC_B, 3);
  }

  function boxHitsBody(i, [cx, cy, cz], turn, [hx, hy, hz], [reachX, reachY, reachZ]) {
    const at3 = i * 3;
    const at9 = i * 9;
    const kind = kindOf(i);
    const bx = pos[at3];
    const by = pos[at3 + 1];
    const bz = pos[at3 + 2];
    if (kind === SPHERE || kind === CAPSULE) {
      const half = kind === CAPSULE ? sizes[at3 + 1] : 0;
      const sx = axes[at9 + 3] * half;
      const sy = axes[at9 + 4] * half;
      const sz = axes[at9 + 5] * half;
      toLocal(turn, 0, bx - sx - cx, by - sy - cy, bz - sz - cz, VEC_B);
      toLocal(turn, 0, sx * 2, sy * 2, sz * 2, VEC_C);
      return (
        minAlongSegment((x, y, z) => distanceToBox(x, y, z, hx, hy, hz), VEC_B[0], VEC_B[1], VEC_B[2], VEC_C[0], VEC_C[1], VEC_C[2]) <=
        sizes[at3]
      );
    }
    if (kind === BOX) return boxHitsBox(cx, cy, cz, turn, [hx, hy, hz], bx, by, bz, axes, at9, sizes.subarray(at3, at3 + 3));
    if (kind === CYLINDER) {
      toBodySpace(i, cx, cy, cz, boxCenter);
      for (let axis = 0; axis < 3; axis++)
        for (let k = 0; k < 3; k++)
          boxAxes[axis * 3 + k] = dotRow(axes, at9 + k * 3, turn[axis * 3], turn[axis * 3 + 1], turn[axis * 3 + 2]);
      return boxHitsCylinder(boxCenter, boxAxes, hx, hy, hz, sizes[at3], sizes[at3 + 1]);
    }
    let hit = buried(i, cx, cy, cz);
    if (!hit)
      eachTri(i, cx, cy, cz, reachX, reachY, reachZ, () => {
        for (let v = 0; v < 9; v += 3) {
          toLocal(turn, 0, TRI[v] - cx, TRI[v + 1] - cy, TRI[v + 2] - cz, boxCenter);
          PLANES.set(boxCenter, v);
        }
        return !(hit = triangleHitsBox(hx, hy, hz));
      });
    return hit;
  }

  function sphereHitsBody(i, [cx, cy, cz], r) {
    const kind = kindOf(i);
    if (kind !== HEIGHTFIELD && kind !== TRIMESH) {
      capsuleToBody(cx, cy, cz, 0, i);
      return CONTACT[0] <= r;
    }
    let hit = buried(i, cx, cy, cz);
    if (!hit)
      eachTri(i, cx, cy, cz, r, r, r, () => {
        closestOnTriangle(cx, cy, cz);
        return !(hit = (cx - TRI_POINT[0]) ** 2 + (cy - TRI_POINT[1]) ** 2 + (cz - TRI_POINT[2]) ** 2 <= r * r);
      });
    return hit;
  }

  /** Bodies only move by their own velocity. */
  function tick(dt) {
    for (let i = 0; i < slotCount; i++) {
      if (!isActive(i)) continue;
      const at3 = i * 3;
      const at4 = i * 4;
      if (flags[i] & PLACED) flags[i] &= ~PLACED;
      else keepPose(i);
      if (!typeOf(i) || !(linVel[at3] || linVel[at3 + 1] || linVel[at3 + 2] || angVel[at3] || angVel[at3 + 1] || angVel[at3 + 2])) continue;
      const dx = linVel[at3] * dt, dy = linVel[at3 + 1] * dt, dz = linVel[at3 + 2] * dt;
      drift(pos, at3, quat, at4, linVel, at3, angVel, at3, dt);
      updateDerived(i, dx, dy, dz);
    }
  }

  const sweepCandidates = [];

  function shiftOrigin(delta) {
    const dx = delta[0], dy = delta[1], dz = delta[2];
    if (!dx && !dy && !dz) return;
    for (let i = 0; i < slotCount; i++) {
      if (!isActive(i)) continue;
      const at3 = i * 3, at6 = i * 6;
      pos[at3] += dx; pos[at3 + 1] += dy; pos[at3 + 2] += dz;
      prevPos[at3] += dx; prevPos[at3 + 1] += dy; prevPos[at3 + 2] += dz;
      aabb[at6] += dx; aabb[at6 + 1] += dy; aabb[at6 + 2] += dz;
      aabb[at6 + 3] += dx; aabb[at6 + 4] += dy; aabb[at6 + 5] += dz;
    }
    tree.shiftAll(dx, dy, dz);
  }

  /** Run a single ray or capsule sweep; writes best hit into `FIRST` and returns hit slot (`-1` on miss). */
  function sweepSlot(ox, oy, oz, length, radius, dx, dy, dz, maxT, mask, ignored) {
    let slot = -1;
    FIRST[0] = maxT + 1;
    const isRay = radius === 0 && length === 0;
    const pad = isRay ? 0 : radius + 0.01;
    setRay(ox, oy, oz, dx, dy, dz);
    sweepCandidates.length = 0;
    const candidates = tree.queryRay(pad, length, maxT, aabb, sweepCandidates);
    for (let c = 0; c < candidates.length; c++) {
      const i = candidates[c];
      if ((layers[i * 2] & mask) === 0 || ignored?.has(ids[i])) continue;
      const at3 = i * 3;
      const at6 = i * 6;
      const at9 = i * 9;
      const kind = kindOf(i);
      const within = min(maxT, FIRST[0]);
      setRay(ox, oy, oz, dx, dy, dz);
      if (
        rayBox(
          aabb[at6] - pad,
          aabb[at6 + 1] - length - pad,
          aabb[at6 + 2] - pad,
          aabb[at6 + 3] + pad,
          aabb[at6 + 4] + pad,
          aabb[at6 + 5] + pad,
          within,
        ) < 0
      )
        continue;
      if (kind === HEIGHTFIELD || kind === TRIMESH) {
        const keepFirst = () => {
          if (HIT[0] < FIRST[0]) {
            FIRST.set(HIT);
            slot = i;
          }
        };
        (kind === HEIGHTFIELD ? castHeightfield : castBVH)(
          shapeData[i],
          pos[at3],
          pos[at3 + 1],
          pos[at3 + 2],
          axes,
          at9,
          ox,
          oy,
          oz,
          dx,
          dy,
          dz,
          length,
          radius,
          within,
          keepFirst,
        );
      } else if (isRay) {
        // Exact analytic ray-vs-primitive (zero iterations, machine precision).
        const bx = pos[at3], by = pos[at3 + 1], bz = pos[at3 + 2];
        toLocal(axes, at9, ox - bx, oy - by, oz - bz, VEC_A);
        toLocal(axes, at9, dx, dy, dz, VEC_B);
        let hit = false;
        if (kind === SPHERE) hit = raySphereLocal(VEC_A[0], VEC_A[1], VEC_A[2], VEC_B[0], VEC_B[1], VEC_B[2], sizes[at3], within, bx, by, bz, axes, at9);
        else if (kind === BOX) hit = rayBoxLocal(VEC_A[0], VEC_A[1], VEC_A[2], VEC_B[0], VEC_B[1], VEC_B[2], sizes[at3], sizes[at3 + 1], sizes[at3 + 2], within, bx, by, bz, axes, at9);
        else if (kind === CYLINDER) hit = rayCylinderLocal(VEC_A[0], VEC_A[1], VEC_A[2], VEC_B[0], VEC_B[1], VEC_B[2], sizes[at3], sizes[at3 + 1], within, bx, by, bz, axes, at9);
        else hit = rayCapsuleLocal(VEC_A[0], VEC_A[1], VEC_A[2], VEC_B[0], VEC_B[1], VEC_B[2], sizes[at3], sizes[at3 + 1], within, bx, by, bz, axes, at9);
        if (hit && HIT[0] < FIRST[0]) {
          FIRST.set(HIT);
          slot = i;
        }
      } else if (gjkCastCapsule(ox, oy, oz, dx, dy, dz, radius, length, within, supportBody, capsuleToBody, i) && HIT[0] < FIRST[0]) {
        FIRST.set(HIT);
        slot = i;
      }
    }
    return slot;
  }

  /** The first body a ray or capsule meets: distance, id, direction away from it, point. */
  function sweep(ox, oy, oz, length, radius, dx, dy, dz, maxT, mask, ignored) {
    const slot = sweepSlot(ox, oy, oz, length, radius, dx, dy, dz, maxT, mask, ignored);
    return slot < 0 ? null : [FIRST[0], ids[slot], FIRST[4], FIRST[5], FIRST[6], FIRST[1], FIRST[2], FIRST[3]];
  }

  /** Zero-allocation batch raycast writing directly into flat typed-array output buffers. */
  function sweepBatch(count, origins, dirs, distArr, scalarDist, mask, ignored, secX, secY, secZ, outHit, outDist, outPts, outNorms, outIds) {
    let hitCount = 0;
    for (let r = 0; r < count; r++) {
      const k = r * 3;
      const dx = dirs[k], dy = dirs[k + 1], dz = dirs[k + 2];
      const len = hypot(dx, dy, dz);
      const maxT = scalarDist >= 0 ? scalarDist : (distArr[r] ?? 0);
      if (len <= 1e-12 || !(maxT > 0)) continue;
      const inv = 1 / len;
      const slot = sweepSlot(origins[k] - secX, origins[k + 1] - secY, origins[k + 2] - secZ, 0, 0, dx * inv, dy * inv, dz * inv, maxT, mask, ignored);
      if (slot >= 0) {
        outHit[r] = 1;
        hitCount++;
        outDist[r] = FIRST[0];
        outIds[r] = ids[slot];
        outPts[k] = FIRST[1] + secX; outPts[k + 1] = FIRST[2] + secY; outPts[k + 2] = FIRST[3] + secZ;
        outNorms[k] = FIRST[4]; outNorms[k + 1] = FIRST[5]; outNorms[k + 2] = FIRST[6];
      }
    }
    return hitCount;
  }

  /** Move `feet` until the capsule stands `skin` clear of everything, out of the deepest body first. */
  function pushOut(feet, radius, length, mask, ignored, hits, skin) {
    const reach = radius + skin;
    for (let pass = 0; pass < 4; pass++) {
      const [ox, y, oz] = feet;
      const oy = y + radius;
      const y0 = y - skin;
      const y1 = y + length + 2 * radius + skin;
      let deepest = 1e-5;
      let slot = -1;
      let pushX = 0, pushY = 0, pushZ = 0;
      const keepDeepest = (i, dist, nx, ny, nz) => {
        const d = reach - dist;
        if (d > deepest) {
          deepest = d;
          slot = i;
          pushX = nx * d; pushY = ny * d; pushZ = nz * d;
        }
      };
      const candidates = tree.queryBox(ox - reach, y0, oz - reach, ox + reach, y1, oz + reach, aabb, []);
      for (let c = 0; c < candidates.length; c++) {
        const i = candidates[c];
        if ((layers[i * 2] & mask) === 0 || ignored?.has(ids[i])) continue;
        const kind = kindOf(i);
        if (kind === HEIGHTFIELD && shapeData[i].heightAt) {
          toBodySpace(i, ox, oy, oz, VEC_A);
          const dist = distanceToGround(shapeData[i], VEC_A[0], VEC_A[1], VEC_A[2]);
          toWorld(axes, i * 9, GROUND[1], GROUND[2], GROUND[3], VEC_C);
          keepDeepest(i, dist, VEC_C[0], VEC_C[1], VEC_C[2]);
        } else if (kind === HEIGHTFIELD || kind === TRIMESH)
          eachTri(i, ox, (y0 + y1) * 0.5, oz, reach, (y1 - y0) * 0.5, reach, () => {
            capsuleToTriangle(ox, oy, oz, length);
            keepDeepest(i, CONTACT[0], CONTACT[4], CONTACT[5], CONTACT[6]);
          });
        else {
          capsuleToBody(ox, oy, oz, length, i);
          keepDeepest(i, CONTACT[0], CONTACT[4], CONTACT[5], CONTACT[6]);
        }
      }
      if (slot < 0) break;
      feet[0] += pushX;
      feet[1] += pushY;
      feet[2] += pushZ;
      hits?.add(ids[slot]);
    }
  }

  return createWorld('spatial', opts, {
    has: (id) => slotOf.has(id),
    ids: () => slotOf.keys(),
    add,
    tick,
    sweep,
    sweepBatch,
    shiftOrigin,
    pushOut,
    clear,
    remove(id) {
      const i = slotOf.get(id);
      tree.remove(leafOf[i]);
      leafOf[i] = NULL_NODE;
      flags[i] = 0;
      slotOf.delete(id);
      ids[i] = objectIds[i] = shapeData[i] = null;
      free.push(i);
    },
    place(id, position, rotation, teleport) {
      const i = slotOf.get(id);
      const at3 = i * 3;
      const at4 = i * 4;
      const jump = teleport ?? !typeOf(i);
      const dx = position[0] - pos[at3], dy = position[1] - pos[at3 + 1], dz = position[2] - pos[at3 + 2];
      if (!jump && !(flags[i] & PLACED)) keepPose(i);
      write(pos, at3, position, 3);
      if (rotation) write(quat, at4, rotation, 4);
      if (jump) keepPose(i);
      flags[i] = jump ? flags[i] & ~PLACED : flags[i] | PLACED;
      updateDerived(i, jump ? 0 : dx, jump ? 0 : dy, jump ? 0 : dz);
    },
    setVelocity(id, linear, angular) {
      const at3 = slotOf.get(id) * 3;
      if (linear) write(linVel, at3, linear, 3);
      if (angular) write(angVel, at3, angular, 3);
    },
    transform(id, alpha, out) {
      const i = slotOf.get(id);
      return i === undefined ? null : blendPose(prevPos, i * 3, pos, i * 3, prevQuat, i * 4, quat, i * 4, alpha, out);
    },
    state(id) {
      const i = slotOf.get(id);
      return i === undefined ? null : describe(i);
    },
    each(callback) {
      for (let i = 0; i < slotCount; i++) if (isActive(i)) callback(ids[i], objectIds[i]);
    },
    overlap(volume, accepts) {
      const { pos: center, halfExtents: half } = volume;
      if (half) boxReach(volume.axes, 0, half[0], half[1], half[2], VEC_A);
      else VEC_A.fill(volume.radius);
      const reach = [VEC_A[0], VEC_A[1], VEC_A[2]];
      const close = tree.queryBox(
        center[0] - reach[0],
        center[1] - reach[1],
        center[2] - reach[2],
        center[0] + reach[0],
        center[1] + reach[1],
        center[2] + reach[2],
        aabb,
        [],
      );
      const out = [];
      for (let c = 0; c < close.length; c++) {
        const i = close[c];
        if (
          accepts(layers[i * 2], TYPE_NAMES[typeOf(i)], ids[i]) &&
          (half ? boxHitsBody(i, center, volume.axes, half, reach) : sphereHitsBody(i, center, volume.radius))
        ) {
          out.push(ids[i]);
        }
      }
      return out;
    },
    save() {
      const bodies = [];
      for (let i = 0; i < slotCount; i++)
        if (isActive(i))
          bodies.push({
            ...describe(i),
            shape: describeShape(i),
            prevPos: read(prevPos, i * 3, 3),
            prevQuat: read(prevQuat, i * 4, 4),
            placed: (flags[i] & PLACED) !== 0,
          });
      return { bodies };
    },
    load(snapshot) {
      // Read it all before touching the world, so a bad snapshot leaves the world as it was.
      const list = snapshot.bodies.map(({ prevPos, prevQuat, placed, ...body }) => {
        if (body.shape.isAnalytic) {
          const i = slotOf.get(body.id);
          const field = i === undefined ? null : shapeData[i];
          if (!field?.heightAt)
            throw new Error(`restore(): add body "${body.id}" with its heightAt function first. A snapshot cannot hold a function.`);
          body.shape = { type: 'heightfield', heightfield: { _field: field } };
        }
        return { ...readBody(body, body.id, false), quat: body.quat, prevPos, prevQuat, placed };
      });
      clear();
      for (const body of list) add(body);
    },
    api: {
      get bodyCount() {
        return slotOf.size;
      },
      get soa() {
        return { flags, pos, prevPos, quat, prevQuat, linVel, angVel, aabb };
      },
    },
  });
}
