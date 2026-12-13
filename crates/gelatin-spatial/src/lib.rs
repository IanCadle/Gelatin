//! Gelatin 4 deterministic spatial kernels:
//! - Sweep-and-Prune (SAP) AABB overlap + clearance penetration solver.
//! - Bridson fast 2D Poisson-disk scatter with optional terrain height/slope mask filtering.
//! - Swept capsule reachability & step-height verification over heightfield + bridge AABBs.

use core::f32::consts::{SQRT_2, TAU};
use gelatin_abi::{
    is_finite_nonneg, is_finite_pos, resize_staging_zeroed, MAX_AABBS, MAX_GRID, MAX_OVERLAPS,
    MAX_SCATTER,
};
use std::cell::RefCell;

gelatin_abi::export_abi_version!();

#[derive(Default)]
struct SpatialState {
    /// Staged AABBs: 6 floats each [minX, minY, minZ, maxX, maxY, maxZ].
    aabbs: Vec<f32>,
    /// Overlap results: 5 floats each [i, j, penX, penY, penZ].
    overlaps: Vec<f32>,
    /// True if the last `check_overlaps` call exceeded `MAX_OVERLAPS` and dropped pairs.
    overlaps_truncated: bool,
    /// Poisson scatter results: 2 floats each [x, z].
    scatter: Vec<f32>,
    /// Optional scatter height/slope mask (side * side).
    scatter_mask: Vec<f32>,
    filter_side: usize,
    filter_min_h: f32,
    filter_max_h: f32,
    filter_max_slope: f32,
    /// Optional heightfield for swept capsule reachability checks (side * side).
    heightfield: Vec<f32>,
}

thread_local! {
    static STATE: RefCell<SpatialState> = RefCell::new(SpatialState::default());
}

// ============================================================================
// 1. AABB Staging & Sweep-and-Prune Overlap Detection
// ============================================================================

/// Reserve staging buffer for `count` AABBs (6 floats each: minX,minY,minZ,maxX,maxY,maxZ).
#[no_mangle]
pub extern "C" fn reserve_aabbs(count: usize) -> *mut f32 {
    if count == 0 || count > MAX_AABBS {
        return core::ptr::null_mut();
    }
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        resize_staging_zeroed(&mut st.aabbs, count * 6, MAX_AABBS * 6, 0.0)
    })
}

/// Pointer to overlap output records: 5 floats per pair `[i, j, penX, penY, penZ]`.
#[no_mangle]
pub extern "C" fn get_overlaps_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().overlaps.as_ptr())
}

/// Returns `1` if the last `check_overlaps` call was truncated at `MAX_OVERLAPS`, else `0`.
#[no_mangle]
pub extern "C" fn was_overlaps_truncated() -> u32 {
    STATE.with(|s| u32::from(s.borrow().overlaps_truncated))
}

/// Detect all AABB pairs within `clearance` using deterministic X-axis Sweep-and-Prune.
/// Writes `[i, j, penX, penY, penZ]` (MTV separating box `i` from box `j`) for each overlap.
/// Returns the number of overlapping pairs.
#[no_mangle]
pub extern "C" fn check_overlaps(count: usize, clearance: f32) -> u32 {
    if count < 2 || count > MAX_AABBS || !clearance.is_finite() {
        STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.overlaps.clear();
            st.overlaps_truncated = false;
        });
        return 0;
    }

    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.overlaps_truncated = false;
        if st.aabbs.len() < count * 6 {
            st.overlaps.clear();
            return 0;
        }
        let aabbs = &st.aabbs[..count * 6];
        if aabbs.iter().any(|v| !v.is_finite()) {
            st.overlaps.clear();
            return 0;
        }

        // Build X-sorted index order for Sweep-and-Prune.
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_unstable_by(|&a, &b| {
            let ax = aabbs[a * 6];
            let bx = aabbs[b * 6];
            ax.total_cmp(&bx).then_with(|| a.cmp(&b))
        });

        let mut out: Vec<f32> = Vec::new();
        let mut pairs = 0usize;
        let mut truncated = false;

        for oi in 0..count {
            let ia = order[oi];
            let ba = ia * 6;
            let ax0 = aabbs[ba];
            let ay0 = aabbs[ba + 1];
            let az0 = aabbs[ba + 2];
            let ax1 = aabbs[ba + 3];
            let ay1 = aabbs[ba + 4];
            let az1 = aabbs[ba + 5];
            let limit_x = ax1 + clearance;

            for oj in (oi + 1)..count {
                let ib = order[oj];
                let bb = ib * 6;
                let bx0 = aabbs[bb];
                // Sweep-and-Prune early exit along sorted X axis.
                if bx0 >= limit_x {
                    break;
                }
                let by0 = aabbs[bb + 1];
                let bz0 = aabbs[bb + 2];
                let bx1 = aabbs[bb + 3];
                let by1 = aabbs[bb + 4];
                let bz1 = aabbs[bb + 5];

                // Compute overlap depth on each axis with clearance margin.
                let ox_pos = limit_x - bx0;
                let ox_neg = (bx1 + clearance) - ax0;
                if ox_pos <= 0.0 || ox_neg <= 0.0 {
                    continue;
                }
                let oy_pos = (ay1 + clearance) - by0;
                let oy_neg = (by1 + clearance) - ay0;
                if oy_pos <= 0.0 || oy_neg <= 0.0 {
                    continue;
                }
                let oz_pos = (az1 + clearance) - bz0;
                let oz_neg = (bz1 + clearance) - az0;
                if oz_pos <= 0.0 || oz_neg <= 0.0 {
                    continue;
                }

                // Minimum Translation Vector (pushing ia out of ib).
                let px = if ox_pos <= ox_neg { -ox_pos } else { ox_neg };
                let py = if oy_pos <= oy_neg { -oy_pos } else { oy_neg };
                let pz = if oz_pos <= oz_neg { -oz_pos } else { oz_neg };

                let (apx, apy, apz) = (px.abs(), py.abs(), pz.abs());
                let mut mtv = if apx <= apy && apx <= apz {
                    [px, 0.0, 0.0]
                } else if apy <= apz {
                    [0.0, py, 0.0]
                } else {
                    [0.0, 0.0, pz]
                };

                // Canonical pair ordering (lo < hi); negate MTV if swapped.
                let (lo, hi) = if ia < ib {
                    (ia, ib)
                } else {
                    mtv = [-mtv[0], -mtv[1], -mtv[2]];
                    (ib, ia)
                };

                if pairs < MAX_OVERLAPS {
                    out.extend_from_slice(&[lo as f32, hi as f32, mtv[0], mtv[1], mtv[2]]);
                    pairs += 1;
                } else {
                    truncated = true;
                }
            }
        }

        st.overlaps = out;
        st.overlaps_truncated = truncated;
        pairs as u32
    })
}

// ============================================================================
// 2. Bridson Fast 2D Poisson-Disk Scatter (+ Optional Height/Slope Mask)
// ============================================================================

struct Mulberry32(u32);

impl Mulberry32 {
    #[inline]
    fn new(seed: u32) -> Self {
        Self(if seed == 0 { 0x9e37_79b9 } else { seed })
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = (self.0 ^ (self.0 >> 15)).wrapping_mul(self.0 | 1);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61))) ^ t;
        ((t ^ (t >> 14)) as f32) * (1.0 / 4294967296.0)
    }

    #[inline]
    fn next_index(&mut self, len: usize) -> usize {
        ((self.next_f32() * (len as f32)) as usize).min(len - 1)
    }
}

#[inline]
fn sample_grid_bilinear(grid: &[f32], side: usize, world_size: f32, x: f32, z: f32) -> f32 {
    let max_idx = (side - 1) as f32;
    let u = ((x / world_size) + 0.5).clamp(0.0, 1.0) * max_idx;
    let v = ((z / world_size) + 0.5).clamp(0.0, 1.0) * max_idx;
    let x0 = (u.floor() as usize).min(side - 2);
    let z0 = (v.floor() as usize).min(side - 2);
    let fx = u - x0 as f32;
    let fz = v - z0 as f32;
    let row0 = z0 * side + x0;
    let row1 = row0 + side;
    let h00 = grid[row0];
    let h10 = grid[row0 + 1];
    let h01 = grid[row1];
    let h11 = grid[row1 + 1];
    let h0 = h00 + (h10 - h00) * fx;
    let h1 = h01 + (h11 - h01) * fx;
    h0 + (h1 - h0) * fz
}

#[inline]
fn sample_grid_slope(grid: &[f32], side: usize, world_size: f32, x: f32, z: f32) -> f32 {
    let cell = world_size / (side - 1) as f32;
    let half = world_size * 0.5;
    let xm = (x - cell).max(-half);
    let xp = (x + cell).min(half);
    let zm = (z - cell).max(-half);
    let zp = (z + cell).min(half);
    let dx = (xp - xm).max(1e-5);
    let dz = (zp - zm).max(1e-5);
    let gx = (sample_grid_bilinear(grid, side, world_size, xp, z)
        - sample_grid_bilinear(grid, side, world_size, xm, z))
        / dx;
    let gz = (sample_grid_bilinear(grid, side, world_size, x, zp)
        - sample_grid_bilinear(grid, side, world_size, x, zm))
        / dz;
    (gx * gx + gz * gz).sqrt()
}

/// Reserve optional `side * side` f32 mask/heightfield buffer for `poisson_scatter`.
#[no_mangle]
pub extern "C" fn reserve_scatter_mask(side: usize) -> *mut f32 {
    if !(2..=MAX_GRID).contains(&side) {
        return core::ptr::null_mut();
    }
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        resize_staging_zeroed(&mut st.scatter_mask, side * side, MAX_GRID * MAX_GRID, 0.0)
    })
}

/// Configure height/slope filtering for `poisson_scatter`.
/// Pass `side == 0` to disable mask filtering.
/// If `max_slope < 0.0`, only `[min_h, max_h]` value range is tested (weight/inclusion mask).
#[no_mangle]
pub extern "C" fn set_scatter_filter(side: usize, min_h: f32, max_h: f32, max_slope: f32) {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if side < 2
            || side > MAX_GRID
            || !min_h.is_finite()
            || !max_h.is_finite()
            || !max_slope.is_finite()
        {
            st.filter_side = 0;
        } else {
            st.filter_side = side;
            st.filter_min_h = min_h;
            st.filter_max_h = max_h;
            st.filter_max_slope = max_slope;
        }
    });
}

/// Pointer to packed `[x, z]` scatter pairs (2 floats per point).
#[no_mangle]
pub extern "C" fn get_scatter_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().scatter.as_ptr())
}

/// Bridson fast 2D Poisson-disk scatter across `[-world_size/2, +world_size/2]^2`.
/// Respects optional height/slope mask when configured via `reserve_scatter_mask` + `set_scatter_filter`.
/// Returns number of generated `[x, z]` points.
#[no_mangle]
pub extern "C" fn poisson_scatter(
    count_max: usize,
    min_dist: f32,
    world_size: f32,
    seed: u32,
) -> u32 {
    if count_max == 0
        || count_max > MAX_SCATTER
        || !is_finite_pos(min_dist)
        || !is_finite_pos(world_size)
    {
        STATE.with(|s| s.borrow_mut().scatter.clear());
        return 0;
    }

    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let use_mask = st.filter_side >= 2 && st.scatter_mask.len() == st.filter_side * st.filter_side;
        let filter_side = st.filter_side;
        let min_h = st.filter_min_h;
        let max_h = st.filter_max_h;
        let max_slope = st.filter_max_slope;

        let half = world_size * 0.5;
        let min_dist_sq = min_dist * min_dist;
        let ideal_cell = min_dist / SQRT_2;
        let ideal_gw = (world_size / ideal_cell).ceil() as usize;
        // Cap grid side at 512 (1 MB head array); linked-list per cell handles arbitrary density.
        let gw = ideal_gw.clamp(1, 512);
        let cell = world_size / (gw as f32);
        let inv_cell = 1.0 / cell;
        let search_rad = ((min_dist * inv_cell).ceil() as isize).clamp(1, 3);

        let mut head = vec![-1_i32; gw * gw];
        let mut next: Vec<i32> = Vec::with_capacity(count_max.min(4096));
        let mut points: Vec<f32> = Vec::with_capacity(count_max.min(4096) * 2);
        let mut active: Vec<usize> = Vec::with_capacity(count_max.min(4096));
        let mut rng = Mulberry32::new(seed);

        let passes_mask = |mask: &[f32], x: f32, z: f32| -> bool {
            if !use_mask {
                return true;
            }
            let h = sample_grid_bilinear(mask, filter_side, world_size, x, z);
            if h < min_h || h > max_h {
                return false;
            }
            if max_slope >= 0.0 {
                let slope = sample_grid_slope(mask, filter_side, world_size, x, z);
                if slope > max_slope {
                    return false;
                }
            }
            true
        };

        let is_clear = |points: &[f32], head: &[i32], next: &[i32], x: f32, z: f32| -> bool {
            let gx = (((x + half) * inv_cell) as isize).clamp(0, (gw - 1) as isize);
            let gz = (((z + half) * inv_cell) as isize).clamp(0, (gw - 1) as isize);
            let x_lo = (gx - search_rad).max(0);
            let x_hi = (gx + search_rad).min((gw - 1) as isize);
            let z_lo = (gz - search_rad).max(0);
            let z_hi = (gz + search_rad).min((gw - 1) as isize);
            for cz in z_lo..=z_hi {
                let row = (cz as usize) * gw;
                for cx in x_lo..=x_hi {
                    let mut p_idx = head[row + cx as usize];
                    while p_idx >= 0 {
                        let pi = p_idx as usize;
                        let dx = points[pi * 2] - x;
                        let dz = points[pi * 2 + 1] - z;
                        if dx * dx + dz * dz < min_dist_sq {
                            return false;
                        }
                        p_idx = next[pi];
                    }
                }
            }
            true
        };

        let insert = |points: &mut Vec<f32>,
                      head: &mut [i32],
                      next: &mut Vec<i32>,
                      active: &mut Vec<usize>,
                      x: f32,
                      z: f32| {
            let id = points.len() / 2;
            points.push(x);
            points.push(z);
            let gx = (((x + half) * inv_cell) as usize).min(gw - 1);
            let gz = (((z + half) * inv_cell) as usize).min(gw - 1);
            let cell_idx = gz * gw + gx;
            next.push(head[cell_idx]);
            head[cell_idx] = id as i32;
            active.push(id);
        };

        // Reseed across domain up to 32 attempts (populates disconnected mask islands too).
        let max_seeds = if use_mask { 32 } else { 4 };
        let k_candidates = 30;
        let mask_ref = &st.scatter_mask;

        for _ in 0..max_seeds {
            if points.len() / 2 >= count_max {
                break;
            }
            // Find an initial valid seed point.
            let mut seeded = false;
            for _ in 0..64 {
                let x = (rng.next_f32() - 0.5) * world_size;
                let z = (rng.next_f32() - 0.5) * world_size;
                if passes_mask(mask_ref, x, z) && is_clear(&points, &head, &next, x, z) {
                    insert(&mut points, &mut head, &mut next, &mut active, x, z);
                    seeded = true;
                    break;
                }
            }
            if !seeded {
                continue;
            }

            while !active.is_empty() && points.len() / 2 < count_max {
                let a_slot = rng.next_index(active.len());
                let base_id = active[a_slot];
                let bx = points[base_id * 2];
                let bz = points[base_id * 2 + 1];
                let mut accepted = false;

                for _ in 0..k_candidates {
                    let ang = rng.next_f32() * TAU;
                    // Area-uniform annulus sampling in [min_dist, 2 * min_dist].
                    let r = min_dist * (1.0 + 3.0 * rng.next_f32()).sqrt();
                    let (s_ang, c_ang) = ang.sin_cos();
                    let cx = bx + r * c_ang;
                    let cz = bz + r * s_ang;
                    if cx < -half || cx > half || cz < -half || cz > half {
                        continue;
                    }
                    if passes_mask(mask_ref, cx, cz) && is_clear(&points, &head, &next, cx, cz) {
                        insert(&mut points, &mut head, &mut next, &mut active, cx, cz);
                        accepted = true;
                        if points.len() / 2 >= count_max {
                            break;
                        }
                    }
                }

                if !accepted {
                    active.swap_remove(a_slot);
                }
            }
        }

        let count = (points.len() / 2) as u32;
        st.scatter = points;
        count
    })
}

// ============================================================================
// 3. Swept Capsule Reachability / Step-Height Check over Heightfield + Bridges
// ============================================================================

/// Reserve `side * side` f32 heightfield buffer for `capsule_sweep_heightfield`.
#[no_mangle]
pub extern "C" fn reserve_heightfield(side: usize) -> *mut f32 {
    if !(3..=MAX_GRID).contains(&side) {
        return core::ptr::null_mut();
    }
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        resize_staging_zeroed(&mut st.heightfield, side * side, MAX_GRID * MAX_GRID, 0.0)
    })
}

#[inline]
fn segment_hits_aabb_xz(
    ax: f32,
    az: f32,
    bx: f32,
    bz: f32,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
) -> Option<f32> {
    let dx = bx - ax;
    let dz = bz - az;
    let mut t_min = 0.0_f32;
    let mut t_max = 1.0_f32;
    if dx.abs() < 1e-12 {
        if ax < min_x || ax > max_x {
            return None;
        }
    } else {
        let inv = 1.0 / dx;
        let mut t0 = (min_x - ax) * inv;
        let mut t1 = (max_x - ax) * inv;
        if t0 > t1 {
            core::mem::swap(&mut t0, &mut t1);
        }
        t_min = t_min.max(t0);
        t_max = t_max.min(t1);
        if t_min > t_max {
            return None;
        }
    }
    if dz.abs() < 1e-12 {
        if az < min_z || az > max_z {
            return None;
        }
    } else {
        let inv = 1.0 / dz;
        let mut t0 = (min_z - az) * inv;
        let mut t1 = (max_z - az) * inv;
        if t0 > t1 {
            core::mem::swap(&mut t0, &mut t1);
        }
        t_min = t_min.max(t0);
        t_max = t_max.min(t1);
        if t_min > t_max {
            return None;
        }
    }
    Some(t_min)
}

/// Swept upright capsule reachability & step-height check from `(x0, z0)` to `(x1, z1)`
/// across the staged terrain heightfield + `bridge_count` AABBs (staged via `reserve_aabbs`).
///
/// Bridge AABBs whose top surface `maxY <= cur_y + max_step_height` act as walkable decks;
/// taller AABBs intersecting the capsule body act as blocking walls/obstacles.
///
/// Returns reachable fraction `t` in `[0.0, 1.0]` (`1.0` = full path reachable),
/// or `-1.0` on invalid arguments.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn capsule_sweep_heightfield(
    side: usize,
    world_size: f32,
    bridge_count: usize,
    x0: f32,
    z0: f32,
    x1: f32,
    z1: f32,
    radius: f32,
    max_step_height: f32,
) -> f32 {
    if !(3..=MAX_GRID).contains(&side)
        || !is_finite_pos(world_size)
        || bridge_count > MAX_AABBS
        || !x0.is_finite()
        || !z0.is_finite()
        || !x1.is_finite()
        || !z1.is_finite()
        || !is_finite_pos(radius)
        || !is_finite_nonneg(max_step_height)
    {
        return -1.0;
    }

    STATE.with(|s| {
        let st = s.borrow();
        let n = side * side;
        if st.heightfield.len() != n || st.aabbs.len() < bridge_count * 6 {
            return -1.0;
        }
        let hf = &st.heightfield;
        let aabbs = &st.aabbs[..bridge_count * 6];
        let capsule_height = (radius * 2.0 + max_step_height * 2.0).max(1.5);

        let eval_surface = |x: f32, z: f32, cur_y: f32| -> Option<(f32, bool)> {
            let mut support_y = sample_grid_bilinear(hf, side, world_size, x, z);
            let mut on_bridge = false;

            for b in 0..bridge_count {
                let off = b * 6;
                let min_x = aabbs[off];
                let min_y = aabbs[off + 1];
                let min_z = aabbs[off + 2];
                let max_x = aabbs[off + 3];
                let max_y = aabbs[off + 4];
                let max_z = aabbs[off + 5];

                if x < min_x - radius
                    || x > max_x + radius
                    || z < min_z - radius
                    || z > max_z + radius
                {
                    continue;
                }

                if max_y <= cur_y + max_step_height {
                    // Walkable deck / bridge surface.
                    if max_y > support_y {
                        support_y = max_y;
                        on_bridge = true;
                    }
                } else if min_y < cur_y + capsule_height {
                    // Un-steppable obstacle intersecting the capsule volume.
                    return None;
                }
            }

            Some((support_y, on_bridge))
        };

        // Initial support height at start position.
        let mut cur_y = sample_grid_bilinear(hf, side, world_size, x0, z0);
        for b in 0..bridge_count {
            let off = b * 6;
            if x0 >= aabbs[off] - radius
                && x0 <= aabbs[off + 3] + radius
                && z0 >= aabbs[off + 2] - radius
                && z0 <= aabbs[off + 5] + radius
            {
                let max_y = aabbs[off + 4];
                if max_y > cur_y && max_y <= cur_y + max_step_height * 2.0 {
                    cur_y = max_y;
                }
            }
        }

        let dx = x1 - x0;
        let dz = z1 - z0;
        let dist = (dx * dx + dz * dz).sqrt();
        if dist < 1e-6 {
            return 1.0;
        }

        let cell_size = world_size / (side - 1) as f32;
        let step_len = (radius * 0.5).min(cell_size * 0.5).clamp(0.05, 1.0);
        let steps = ((dist / step_len).ceil() as usize).clamp(1, 2048);
        let ds = dist / (steps as f32);
        let max_climb_slope = (max_step_height / radius.max(0.15)).max(0.85);

        let mut prev_x = x0;
        let mut prev_z = z0;

        for s_idx in 1..=steps {
            let t = (s_idx as f32) / (steps as f32);
            let x = x0 + dx * t;
            let z = z0 + dz * t;

            // Continuous segment test against expanded obstacle AABBs prevents wall tunneling.
            let mut earliest_hit: Option<f32> = None;
            for b in 0..bridge_count {
                let off = b * 6;
                let min_y = aabbs[off + 1];
                let max_y = aabbs[off + 4];
                if max_y > cur_y + max_step_height && min_y < cur_y + capsule_height {
                    if let Some(hit_t) = segment_hits_aabb_xz(
                        prev_x,
                        prev_z,
                        x,
                        z,
                        aabbs[off] - radius,
                        aabbs[off + 3] + radius,
                        aabbs[off + 2] - radius,
                        aabbs[off + 5] + radius,
                    ) {
                        earliest_hit = Some(match earliest_hit {
                            Some(cur_min) => cur_min.min(hit_t),
                            None => hit_t,
                        });
                    }
                }
            }
            if let Some(hit_t) = earliest_hit {
                return (((s_idx - 1) as f32) + hit_t) / (steps as f32);
            }

            match eval_surface(x, z, cur_y) {
                None => return ((s_idx - 1) as f32) / (steps as f32),
                Some((next_y, on_bridge)) => {
                    let dy = next_y - cur_y;
                    if dy > max_step_height {
                        return ((s_idx - 1) as f32) / (steps as f32);
                    }
                    if !on_bridge && dy > 0.0 && (dy / ds) > max_climb_slope {
                        return ((s_idx - 1) as f32) / (steps as f32);
                    }
                    cur_y = next_y;
                }
            }
            prev_x = x;
            prev_z = z;
        }

        1.0
    })
}
