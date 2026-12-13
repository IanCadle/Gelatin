//! Gelatin 4 deterministic Bridson 2D Poisson-disk scatter with optional terrain height/slope mask.
//! The JavaScript fallback in src/wasm/index.mjs does the same f32 arithmetic and must stay in step.

use core::f32::consts::SQRT_2;
use gelatin_abi::{is_finite_pos, resize_staging_zeroed, MAX_GRID, MAX_SCATTER};
use std::cell::RefCell;

gelatin_abi::export_abi_version!();

#[derive(Default)]
struct SpatialState {
    /// Poisson scatter results: 2 floats each [x, z].
    scatter: Vec<f32>,
    /// Optional scatter height/slope mask (side * side).
    scatter_mask: Vec<f32>,
    filter_side: usize,
    filter_min_h: f32,
    filter_max_h: f32,
    filter_max_slope: f32,
}

thread_local! {
    static STATE: RefCell<SpatialState> = RefCell::new(SpatialState::default());
}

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
        // Each try lands in the square around the annulus and 59% hit it: about 30 candidates.
        let tries = 51;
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

                for _ in 0..tries {
                    // Area-uniform annulus [min_dist, 2 * min_dist] by rejection. No sin or cos, so
                    // JavaScript gets the same numbers.
                    let ox = rng.next_f32() * 4.0 - 2.0;
                    let oz = rng.next_f32() * 4.0 - 2.0;
                    let r_sq = ox * ox + oz * oz;
                    if !(1.0..=4.0).contains(&r_sq) {
                        continue;
                    }
                    let cx = bx + min_dist * ox;
                    let cz = bz + min_dist * oz;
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
