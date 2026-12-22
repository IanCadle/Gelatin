//! Gelatin `#![no_std]` SIMD128 Roberts (2019) Improved Bridson 2D Poisson-disk scatter
//! with prefix-sum mask CDF seeding, optional variable-density grid modulation, and
//! explicit `core::arch::wasm32::f32x4` SIMD128 neighbor clearance checks.
//!
//! Bit-exact `f32` parity with the JS `Math.fround` fallback in `src/wasm/index.mjs`.

#![no_std]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::{SQRT_2, TAU};
use gelatin_abi::math::{ceil_f32, floor_f32, sin_cos_f32, sqrt_f32};
use gelatin_abi::{
    is_finite_pos, resize_staging_zeroed, shrink_vec, WasmCell, MAX_GRID, MAX_SCATTER,
};

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

gelatin_abi::wasm_no_std_runtime!();

struct SpatialState {
    /// Poisson scatter results: 2 floats each [x, z].
    scatter: Vec<f32>,
    /// Optional scatter height/slope mask (side * side).
    scatter_mask: Vec<f32>,
    /// Optional density grid in [0, 1] (density_side * density_side).
    density_grid: Vec<f32>,
    filter_side: usize,
    filter_min_h: f32,
    filter_max_h: f32,
    filter_max_slope: f32,
    density_side: usize,
    even_spread: bool,
    last_truncated: u32,
}

impl SpatialState {
    const fn new() -> Self {
        Self {
            scatter: Vec::new(),
            scatter_mask: Vec::new(),
            density_grid: Vec::new(),
            filter_side: 0,
            filter_min_h: f32::NEG_INFINITY,
            filter_max_h: f32::INFINITY,
            filter_max_slope: -1.0,
            density_side: 0,
            even_spread: false,
            last_truncated: 0,
        }
    }
}

static STATE: WasmCell<SpatialState> = WasmCell::new(SpatialState::new());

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
    let x0 = (floor_f32(u) as usize).min(side - 2);
    let z0 = (floor_f32(v) as usize).min(side - 2);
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
    sqrt_f32(gx * gx + gz * gz)
}

#[no_mangle]
pub extern "C" fn reserve_scatter_mask(side: usize) -> *mut f32 {
    if !(2..=MAX_GRID).contains(&side) {
        return core::ptr::null_mut();
    }
    let Some(n) = side.checked_mul(side) else {
        return core::ptr::null_mut();
    };
    unsafe {
        let st = STATE.get_mut();
        resize_staging_zeroed(&mut st.scatter_mask, n, MAX_GRID * MAX_GRID, 0.0)
    }
}

#[no_mangle]
pub extern "C" fn set_scatter_filter(side: usize, min_h: f32, max_h: f32, max_slope: f32) {
    unsafe {
        let st = STATE.get_mut();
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
    }
}

#[no_mangle]
pub extern "C" fn reserve_density_grid(side: usize) -> *mut f32 {
    if !(2..=MAX_GRID).contains(&side) {
        return core::ptr::null_mut();
    }
    let Some(n) = side.checked_mul(side) else {
        return core::ptr::null_mut();
    };
    unsafe {
        let st = STATE.get_mut();
        resize_staging_zeroed(&mut st.density_grid, n, MAX_GRID * MAX_GRID, 0.0)
    }
}

#[no_mangle]
pub extern "C" fn set_density_grid(side: usize) {
    unsafe {
        let st = STATE.get_mut();
        if side >= 2 && side <= MAX_GRID && st.density_grid.len() == side * side {
            st.density_side = side;
        } else {
            st.density_side = 0;
        }
    }
}

#[no_mangle]
pub extern "C" fn set_even_spread(enabled: u32) {
    unsafe {
        STATE.get_mut().even_spread = enabled != 0;
    }
}

#[no_mangle]
pub extern "C" fn get_scatter_truncated() -> u32 {
    unsafe { STATE.get_ref().last_truncated }
}

#[no_mangle]
pub extern "C" fn shrink_spatial_arena() {
    unsafe {
        let st = STATE.get_mut();
        shrink_vec(&mut st.scatter);
        shrink_vec(&mut st.scatter_mask);
        shrink_vec(&mut st.density_grid);
        st.filter_side = 0;
        st.density_side = 0;
        st.even_spread = false;
        st.last_truncated = 0;
    }
}

#[no_mangle]
pub extern "C" fn get_scatter_ptr() -> *const f32 {
    unsafe { STATE.get_ref().scatter.as_ptr() }
}

/// SIMD128 4-wide distance check for a batch of candidate neighbor coordinates.
#[inline]
fn batch_violates_dist_sq(xs: &[f32; 4], zs: &[f32; 4], n: usize, x: f32, z: f32, min_sq: f32) -> bool {
    #[cfg(target_arch = "wasm32")]
    if n == 4 {
        unsafe {
            let vx = v128_load(xs.as_ptr() as *const v128);
            let vz = v128_load(zs.as_ptr() as *const v128);
            let dx = f32x4_sub(vx, f32x4_splat(x));
            let dz = f32x4_sub(vz, f32x4_splat(z));
            let d2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dz, dz));
            let cmp = f32x4_lt(d2, f32x4_splat(min_sq));
            return i32x4_bitmask(cmp) != 0;
        }
    }
    for i in 0..n {
        let dx = xs[i] - x;
        let dz = zs[i] - z;
        if dx * dx + dz * dz < min_sq {
            return true;
        }
    }
    false
}

/// Roberts (2019) improved Bridson 2D Poisson-disk scatter with prefix-sum mask CDF seeding
/// and optional variable-density grid modulation.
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
        unsafe { STATE.get_mut().scatter.clear() };
        return 0;
    }

    unsafe {
        let st = STATE.get_mut();
        let use_mask = st.filter_side >= 2 && st.scatter_mask.len() == st.filter_side * st.filter_side;
        let use_density = st.density_side >= 2 && st.density_grid.len() == st.density_side * st.density_side;
        let filter_side = st.filter_side;
        let min_h = st.filter_min_h;
        let max_h = st.filter_max_h;
        let max_slope = st.filter_max_slope;
        let density_side = st.density_side;
        let even_spread = st.even_spread;
        st.last_truncated = 0;

        let half = world_size * 0.5;
        let mask_ref = &st.scatter_mask;
        let dens_ref = &st.density_grid;

        let passes_mask = |x: f32, z: f32| -> bool {
            if use_density {
                let d = sample_grid_bilinear(dens_ref, density_side, world_size, x, z);
                if !(d > 1e-6) {
                    return false;
                }
            }
            if !use_mask {
                return true;
            }
            let h = sample_grid_bilinear(mask_ref, filter_side, world_size, x, z);
            if h < min_h || h > max_h {
                return false;
            }
            if max_slope >= 0.0 {
                let slope = sample_grid_slope(mask_ref, filter_side, world_size, x, z);
                if slope > max_slope {
                    return false;
                }
            }
            true
        };

        // Prefix-sum CDF over mask / density cells so disconnected valid islands are seeded cleanly
        // and even-spread spacing uses exact usable density-weighted area!
        let cdf_side: usize = if use_mask {
            (filter_side - 1).min(128)
        } else if use_density {
            (density_side - 1).min(128)
        } else {
            0
        };
        let mut cdf_prefix: Vec<f32> = Vec::new();
        let mut cdf_cells: Vec<u32> = Vec::new();
        let mut cdf_total: f32 = 0.0;
        let mut eff_area_sum: f32 = 0.0;
        if cdf_side > 0 {
            let cell_w = world_size / (cdf_side as f32);
            cdf_prefix.reserve(cdf_side * cdf_side / 2);
            cdf_cells.reserve(cdf_side * cdf_side / 2);
            for rz in 0..cdf_side {
                let cz = ((rz as f32) + 0.5) * cell_w - half;
                for rx in 0..cdf_side {
                    let cx = ((rx as f32) + 0.5) * cell_w - half;
                    let w = if passes_mask(cx, cz) {
                        if use_density {
                            sample_grid_bilinear(dens_ref, density_side, world_size, cx, cz).clamp(0.0, 1.0)
                        } else {
                            1.0_f32
                        }
                    } else {
                        0.0_f32
                    };
                    if w > 0.0 {
                        cdf_total += w;
                        cdf_prefix.push(cdf_total);
                        cdf_cells.push(((rz as u32) << 16) | (rx as u32));
                        eff_area_sum += if use_density { w.max(0.0625) } else { 1.0_f32 };
                    }
                }
            }
        }

        let world_area = world_size * world_size;
        let area_eff = if cdf_side > 0 {
            world_area * (eff_area_sum / ((cdf_side * cdf_side) as f32))
        } else {
            world_area
        };
        let mut base_min_dist = min_dist;
        if even_spread && area_eff > 0.0 {
            let target_r = sqrt_f32((0.55_f32 * area_eff) / (count_max as f32));
            if target_r > base_min_dist {
                base_min_dist = target_r;
            }
        }
        let gen_cap = if even_spread {
            count_max
                .saturating_mul(3)
                .max(count_max.saturating_add(128))
                .min(MAX_SCATTER)
        } else {
            count_max
        };

        let ideal_cell = base_min_dist / SQRT_2;
        let ideal_gw = ceil_f32(world_size / ideal_cell) as usize;
        let gw = ideal_gw.clamp(1, 512);
        let cell = world_size / (gw as f32);
        let inv_cell = 1.0 / cell;
        let max_radius_scale = if use_density { 4.0_f32 } else { 1.0_f32 };
        let search_rad = (ceil_f32((base_min_dist * max_radius_scale) * inv_cell) as isize).clamp(1, 8);

        let mut head = vec![-1_i32; gw * gw];
        let mut next: Vec<i32> = Vec::with_capacity(gen_cap.min(4096));
        let mut points: Vec<f32> = Vec::with_capacity(gen_cap.min(4096) * 2);
        let mut active: Vec<usize> = Vec::with_capacity(gen_cap.min(4096));
        let mut rng = Mulberry32::new(seed);

        let local_min_dist = |x: f32, z: f32| -> f32 {
            if !use_density {
                return base_min_dist;
            }
            let d = sample_grid_bilinear(dens_ref, density_side, world_size, x, z).clamp(0.0, 1.0);
            if d <= 1e-6 {
                return f32::INFINITY;
            }
            base_min_dist / sqrt_f32(d.max(0.0625))
        };

        let is_clear = |points: &[f32], head: &[i32], next: &[i32], x: f32, z: f32, eff_r: f32| -> bool {
            let eff_sq = eff_r * eff_r;
            let gx = (((x + half) * inv_cell) as isize).clamp(0, (gw - 1) as isize);
            let gz = (((z + half) * inv_cell) as isize).clamp(0, (gw - 1) as isize);
            let rad = if use_density {
                (ceil_f32(eff_r * inv_cell) as isize).clamp(1, search_rad)
            } else {
                search_rad
            };
            let x_lo = (gx - rad).max(0);
            let x_hi = (gx + rad).min((gw - 1) as isize);
            let z_lo = (gz - rad).max(0);
            let z_hi = (gz + rad).min((gw - 1) as isize);

            let mut bx = [0.0_f32; 4];
            let mut bz = [0.0_f32; 4];
            let mut bcnt = 0usize;

            for cz in z_lo..=z_hi {
                let row = (cz as usize) * gw;
                for cx in x_lo..=x_hi {
                    let mut p_idx = head[row + cx as usize];
                    while p_idx >= 0 {
                        let pi = p_idx as usize;
                        bx[bcnt] = points[pi * 2];
                        bz[bcnt] = points[pi * 2 + 1];
                        bcnt += 1;
                        if bcnt == 4 {
                            if batch_violates_dist_sq(&bx, &bz, 4, x, z, eff_sq) {
                                return false;
                            }
                            bcnt = 0;
                        }
                        p_idx = next[pi];
                    }
                }
            }
            if bcnt > 0 && batch_violates_dist_sq(&bx, &bz, bcnt, x, z, eff_sq) {
                return false;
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

        let max_seeds = if use_mask || use_density {
            32
        } else if even_spread {
            8
        } else {
            4
        };
        // Roberts (2019) improved Bridson: K=28 equiangular steps tightly hugging r * (1 + eps)
        const K_TRIES: usize = 28;
        let d_theta = TAU / (K_TRIES as f32);

        for _ in 0..max_seeds {
            if points.len() / 2 >= gen_cap {
                break;
            }
            let mut seeded = false;
            for attempt in 0..64 {
                let (x, z) = if !cdf_cells.is_empty() && attempt < 48 {
                    // Binary search in prefix-sum CDF for O(log N) island seeding
                    let u = rng.next_f32() * cdf_total;
                    let mut lo = 0usize;
                    let mut hi = cdf_prefix.len() - 1;
                    while lo < hi {
                        let mid = (lo + hi) >> 1;
                        if cdf_prefix[mid] < u {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    let packed = cdf_cells[lo];
                    let rx = (packed & 0xffff) as f32;
                    let rz = (packed >> 16) as f32;
                    let cw = world_size / (cdf_side as f32);
                    let sx = (rx + rng.next_f32()) * cw - half;
                    let sz = (rz + rng.next_f32()) * cw - half;
                    (sx.clamp(-half, half), sz.clamp(-half, half))
                } else {
                    (
                        (rng.next_f32() - 0.5) * world_size,
                        (rng.next_f32() - 0.5) * world_size,
                    )
                };
                if passes_mask(x, z) {
                    let eff_r = local_min_dist(x, z);
                    if eff_r.is_finite() && is_clear(&points, &head, &next, x, z, eff_r) {
                        insert(&mut points, &mut head, &mut next, &mut active, x, z);
                        seeded = true;
                        break;
                    }
                }
            }
            if !seeded {
                continue;
            }

            while !active.is_empty() && points.len() / 2 < gen_cap {
                let a_slot = rng.next_index(active.len());
                let base_id = active[a_slot];
                let bx = points[base_id * 2];
                let bz = points[base_id * 2 + 1];
                let base_r = if use_density {
                    local_min_dist(bx, bz).min(base_min_dist * 4.0)
                } else {
                    base_min_dist
                };
                let theta0 = rng.next_f32() * TAU;
                let mut accepted = false;

                for k in 0..K_TRIES {
                    let theta = theta0 + (k as f32) * d_theta;
                    let (s, c) = sin_cos_f32(theta);
                    let rad = base_r * (1.0002_f32 + 0.04_f32 * rng.next_f32());
                    let cx = bx + rad * c;
                    let cz = bz + rad * s;
                    if cx < -half || cx > half || cz < -half || cz > half {
                        continue;
                    }
                    if passes_mask(cx, cz) {
                        let eff_r = local_min_dist(cx, cz);
                        let check_r = eff_r.max(base_min_dist);
                        if eff_r.is_finite() && is_clear(&points, &head, &next, cx, cz, check_r) {
                            insert(&mut points, &mut head, &mut next, &mut active, cx, cz);
                            accepted = true;
                            if points.len() / 2 >= gen_cap {
                                break;
                            }
                        }
                    }
                }

                if !accepted {
                    active.swap_remove(a_slot);
                }
            }
        }

        let n = points.len() / 2;
        if even_spread && n > count_max {
            for i in 0..count_max {
                let j = i + rng.next_index(n - i);
                if j != i {
                    points.swap(i * 2, j * 2);
                    points.swap(i * 2 + 1, j * 2 + 1);
                }
            }
            points.truncate(count_max * 2);
        } else if !even_spread {
            let truncated = !active.is_empty()
                && n >= count_max
                && (0.62_f32 * area_eff) > (count_max as f32) * (min_dist * min_dist);
            st.last_truncated = if truncated { 1 } else { 0 };
        }

        let count = (points.len() / 2) as u32;
        st.scatter = points;
        count
    }
}
