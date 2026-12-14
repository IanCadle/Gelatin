//! Gelatin 4 `#![no_std]` SIMD128 deterministic shallow-water virtual-pipe hydraulic erosion
//! (Mei et al. 2007) + isotropic 8-neighbor thermal talus relaxation + curvature analysis.
//!
//! No `MAX_GRID = 513` cap (supports grids up to 4097x4097).
//! Uses explicit `core::arch::wasm32::f32x4` IEEE-754 SIMD128 matching the JS `Math.fround`
//! fallback bit-for-bit.

#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use core::f32::consts::SQRT_2;
use core::mem::swap;
use gelatin_abi::math::{floor_f32, sqrt_f32};
use gelatin_abi::{
    is_finite_nonneg, is_finite_pos, resize_staging_zeroed, shrink_vec, WasmCell, MAX_GRID,
};

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

gelatin_abi::wasm_no_std_runtime!();

struct TerrainState {
    /// Contiguous 3-plane buffer: [height (n), moisture (n), curvature (n)].
    planes: Vec<f32>,
    water: Vec<f32>,
    sediment: Vec<f32>,
    next_sed: Vec<f32>,
    flux_l: Vec<f32>,
    flux_r: Vec<f32>,
    flux_t: Vec<f32>,
    flux_b: Vec<f32>,
    vel_x: Vec<f32>,
    vel_z: Vec<f32>,
    delta: Vec<f32>,
}

impl TerrainState {
    const fn new() -> Self {
        Self {
            planes: Vec::new(),
            water: Vec::new(),
            sediment: Vec::new(),
            next_sed: Vec::new(),
            flux_l: Vec::new(),
            flux_r: Vec::new(),
            flux_t: Vec::new(),
            flux_b: Vec::new(),
            vel_x: Vec::new(),
            vel_z: Vec::new(),
            delta: Vec::new(),
        }
    }
}

static STATE: WasmCell<TerrainState> = WasmCell::new(TerrainState::new());

/// Allocate and zero `3 * side * side` floats: `[height, moisture, curvature]`.
#[no_mangle]
pub extern "C" fn prepare_terrain(side: usize) -> *mut f32 {
    if !(3..=MAX_GRID).contains(&side) {
        return core::ptr::null_mut();
    }
    let Some(n) = side.checked_mul(side) else {
        return core::ptr::null_mut();
    };
    let Some(total) = n.checked_mul(3) else {
        return core::ptr::null_mut();
    };
    unsafe {
        let st = STATE.get_mut();
        resize_staging_zeroed(&mut st.planes, total, 3 * MAX_GRID * MAX_GRID, 0.0)
    }
}

/// Reclaim internal terrain arena buffers back to the allocator free lists.
#[no_mangle]
pub extern "C" fn shrink_terrain_arena() {
    unsafe {
        let st = STATE.get_mut();
        shrink_vec(&mut st.planes);
        shrink_vec(&mut st.water);
        shrink_vec(&mut st.sediment);
        shrink_vec(&mut st.next_sed);
        shrink_vec(&mut st.flux_l);
        shrink_vec(&mut st.flux_r);
        shrink_vec(&mut st.flux_t);
        shrink_vec(&mut st.flux_b);
        shrink_vec(&mut st.vel_x);
        shrink_vec(&mut st.vel_z);
        shrink_vec(&mut st.delta);
    }
}

/// Run shallow-water virtual-pipe hydraulic erosion + isotropic thermal talus relaxation
/// on plane 0 (`height`), write normalized water accumulation into plane 1 (`moisture`),
/// and signed 8-neighbor curvature into plane 2 (`curvature`).
/// Returns `1` on success, `0` on invalid arguments.
#[no_mangle]
pub extern "C" fn erode_terrain(
    side: usize,
    cell_size: f32,
    steps: u32,
    rain: f32,
    talus: f32,
) -> u32 {
    if !(3..=MAX_GRID).contains(&side)
        || !is_finite_pos(cell_size)
        || steps > 256
        || !is_finite_nonneg(rain)
        || !is_finite_nonneg(talus)
    {
        return 0;
    }
    let n = side * side;
    unsafe {
        let st = STATE.get_mut();
        if st.planes.len() != 3 * n {
            return 0;
        }
        for &h in &st.planes[..n] {
            if !h.is_finite() {
                return 0;
            }
        }

        st.water.resize(n, 0.0);
        st.water.fill(0.0);
        st.sediment.resize(n, 0.0);
        st.sediment.fill(0.0);
        st.next_sed.resize(n, 0.0);
        st.flux_l.resize(n, 0.0);
        st.flux_l.fill(0.0);
        st.flux_r.resize(n, 0.0);
        st.flux_r.fill(0.0);
        st.flux_t.resize(n, 0.0);
        st.flux_t.fill(0.0);
        st.flux_b.resize(n, 0.0);
        st.flux_b.fill(0.0);
        st.vel_x.resize(n, 0.0);
        st.vel_z.resize(n, 0.0);
        st.delta.resize(n, 0.0);

        let TerrainState {
            planes,
            water,
            sediment,
            next_sed,
            flux_l,
            flux_r,
            flux_t,
            flux_b,
            vel_x,
            vel_z,
            delta,
        } = st;

        let (height, rest) = planes.split_at_mut(n);
        let (moisture, curvature) = rest.split_at_mut(n);

        solve_shallow_water(
            height,
            moisture,
            curvature,
            water,
            sediment,
            next_sed,
            flux_l,
            flux_r,
            flux_t,
            flux_b,
            vel_x,
            vel_z,
            delta,
            side,
            cell_size,
            steps,
            rain,
            talus,
        );
        1
    }
}

#[inline]
fn add_scalar_simd(slice: &mut [f32], val: f32) {
    let n = slice.len();
    let mut i = 0usize;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        let v_add = f32x4_splat(val);
        let ptr = slice.as_mut_ptr();
        while i + 4 <= n {
            let cur = v128_load(ptr.add(i) as *const v128);
            v128_store(ptr.add(i) as *mut v128, f32x4_add(cur, v_add));
            i += 4;
        }
    }
    while i < n {
        slice[i] += val;
        i += 1;
    }
}

#[inline]
fn mul_scalar_simd(slice: &mut [f32], val: f32) {
    let n = slice.len();
    let mut i = 0usize;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        let v_mul = f32x4_splat(val);
        let ptr = slice.as_mut_ptr();
        while i + 4 <= n {
            let cur = v128_load(ptr.add(i) as *const v128);
            v128_store(ptr.add(i) as *mut v128, f32x4_mul(cur, v_mul));
            i += 4;
        }
    }
    while i < n {
        slice[i] *= val;
        i += 1;
    }
}

#[inline]
fn add_slice_simd(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    let mut i = 0usize;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        while i + 4 <= n {
            let a = v128_load(dp.add(i) as *const v128);
            let b = v128_load(sp.add(i) as *const v128);
            v128_store(dp.add(i) as *mut v128, f32x4_add(a, b));
            i += 4;
        }
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_shallow_water(
    height: &mut [f32],
    moisture: &mut [f32],
    curvature: &mut [f32],
    water: &mut [f32],
    sediment: &mut Vec<f32>,
    next_sed: &mut Vec<f32>,
    fl: &mut [f32],
    fr: &mut [f32],
    ft: &mut [f32],
    fb: &mut [f32],
    vel_x: &mut [f32],
    vel_z: &mut [f32],
    delta: &mut [f32],
    w: usize,
    cell: f32,
    steps: u32,
    rain: f32,
    talus: f32,
) {
    let n = w * w;
    let dt: f32 = 0.25;
    let inv_cell: f32 = 1.0 / cell;
    let inv_2cell: f32 = 0.5 * inv_cell;
    let diag: f32 = cell * SQRT_2;
    let rain_step: f32 = rain * cell * dt;
    let damping: f32 = 0.85;
    let pipe_coeff: f32 = 0.65 * dt * inv_cell;
    let kc: f32 = 0.65;
    let ks: f32 = 0.35;
    let kd: f32 = 0.45;
    let evap_keep: f32 = 0.92;
    let min_slope: f32 = 0.01;
    let talus_card: f32 = talus * cell;
    let talus_diag: f32 = talus * diag;
    let eps: f32 = 1e-9;
    let w_max_f: f32 = (w - 1) as f32;

    for _ in 0..steps {
        // 1. Rainfall (SIMD128)
        if rain_step > 0.0 {
            add_scalar_simd(water, rain_step);
        }

        // 2. Virtual-pipe outflow flux update + mass-conserving K-scaling
        for r in 0..w {
            let row = r * w;
            let has_up = r > 0;
            let has_dn = r + 1 < w;
            let mut c = 0usize;

            // Interior vectorized pass (r in 1..w-1, c in 1..w-1): 4 cells at once via SIMD128!
            if has_up && has_dn && w >= 6 {
                // Scalar left boundary c = 0
                update_flux_cell(
                    height, water, fl, fr, ft, fb, row, 0, r, w, damping, pipe_coeff, dt, eps,
                );
                c = 1;
                #[cfg(target_arch = "wasm32")]
                unsafe {
                    let v_zero = f32x4_splat(0.0);
                    let v_one = f32x4_splat(1.0);
                    let v_damp = f32x4_splat(damping);
                    let v_pipe = f32x4_splat(pipe_coeff);
                    let v_dt = f32x4_splat(dt);
                    let v_eps = f32x4_splat(eps);
                    let hp = height.as_ptr();
                    let wp = water.as_ptr();
                    let flp = fl.as_mut_ptr();
                    let frp = fr.as_mut_ptr();
                    let ftp = ft.as_mut_ptr();
                    let fbp = fb.as_mut_ptr();
                    while c + 4 <= w - 1 {
                        let i = row + c;
                        let hi = v128_load(hp.add(i) as *const v128);
                        let wi = v128_load(wp.add(i) as *const v128);
                        let tot = f32x4_add(hi, wi);

                        let tot_l = f32x4_add(
                            v128_load(hp.add(i - 1) as *const v128),
                            v128_load(wp.add(i - 1) as *const v128),
                        );
                        let tot_r = f32x4_add(
                            v128_load(hp.add(i + 1) as *const v128),
                            v128_load(wp.add(i + 1) as *const v128),
                        );
                        let tot_t = f32x4_add(
                            v128_load(hp.add(i - w) as *const v128),
                            v128_load(wp.add(i - w) as *const v128),
                        );
                        let tot_b = f32x4_add(
                            v128_load(hp.add(i + w) as *const v128),
                            v128_load(wp.add(i + w) as *const v128),
                        );

                        let nl = f32x4_max(
                            v_zero,
                            f32x4_add(
                                f32x4_mul(v128_load(flp.add(i) as *const v128), v_damp),
                                f32x4_mul(f32x4_sub(tot, tot_l), v_pipe),
                            ),
                        );
                        let nr = f32x4_max(
                            v_zero,
                            f32x4_add(
                                f32x4_mul(v128_load(frp.add(i) as *const v128), v_damp),
                                f32x4_mul(f32x4_sub(tot, tot_r), v_pipe),
                            ),
                        );
                        let nt = f32x4_max(
                            v_zero,
                            f32x4_add(
                                f32x4_mul(v128_load(ftp.add(i) as *const v128), v_damp),
                                f32x4_mul(f32x4_sub(tot, tot_t), v_pipe),
                            ),
                        );
                        let nb = f32x4_max(
                            v_zero,
                            f32x4_add(
                                f32x4_mul(v128_load(fbp.add(i) as *const v128), v_damp),
                                f32x4_mul(f32x4_sub(tot, tot_b), v_pipe),
                            ),
                        );

                        let sum_f = f32x4_add(f32x4_add(nl, nr), f32x4_add(nt, nb));
                        let mask = f32x4_gt(sum_f, v_eps);
                        let denom = f32x4_mul(sum_f, v_dt);
                        let k_raw = f32x4_min(v_one, f32x4_div(wi, denom));
                        let k = v128_bitselect(k_raw, v_zero, mask);

                        v128_store(flp.add(i) as *mut v128, f32x4_mul(nl, k));
                        v128_store(frp.add(i) as *mut v128, f32x4_mul(nr, k));
                        v128_store(ftp.add(i) as *mut v128, f32x4_mul(nt, k));
                        v128_store(fbp.add(i) as *mut v128, f32x4_mul(nb, k));
                        c += 4;
                    }
                }
            }
            while c < w {
                update_flux_cell(
                    height, water, fl, fr, ft, fb, row, c, r, w, damping, pipe_coeff, dt, eps,
                );
                c += 1;
            }
        }

        // 3. Water depth & velocity update (SIMD128 interior)
        for r in 0..w {
            let row = r * w;
            let has_up = r > 0;
            let has_dn = r + 1 < w;
            let mut c = 0usize;

            if has_up && has_dn && w >= 6 {
                update_water_vel_cell(water, fl, fr, ft, fb, vel_x, vel_z, row, 0, r, w, dt);
                c = 1;
                #[cfg(target_arch = "wasm32")]
                unsafe {
                    let v_zero = f32x4_splat(0.0);
                    let v_dt = f32x4_splat(dt);
                    let v_half = f32x4_splat(0.5);
                    let wp = water.as_mut_ptr();
                    let flp = fl.as_ptr();
                    let frp = fr.as_ptr();
                    let ftp = ft.as_ptr();
                    let fbp = fb.as_ptr();
                    let vxp = vel_x.as_mut_ptr();
                    let vzp = vel_z.as_mut_ptr();
                    while c + 4 <= w - 1 {
                        let i = row + c;
                        let in_l = v128_load(frp.add(i - 1) as *const v128);
                        let in_r = v128_load(flp.add(i + 1) as *const v128);
                        let in_t = v128_load(fbp.add(i - w) as *const v128);
                        let in_b = v128_load(ftp.add(i + w) as *const v128);

                        let o_l = v128_load(flp.add(i) as *const v128);
                        let o_r = v128_load(frp.add(i) as *const v128);
                        let o_t = v128_load(ftp.add(i) as *const v128);
                        let o_b = v128_load(fbp.add(i) as *const v128);

                        let inflow = f32x4_add(f32x4_add(in_l, in_r), f32x4_add(in_t, in_b));
                        let outflow = f32x4_add(f32x4_add(o_l, o_r), f32x4_add(o_t, o_b));
                        let wi = v128_load(wp.add(i) as *const v128);
                        let w_new = f32x4_max(v_zero, f32x4_add(wi, f32x4_mul(v_dt, f32x4_sub(inflow, outflow))));
                        v128_store(wp.add(i) as *mut v128, w_new);

                        let vx = f32x4_mul(
                            v_half,
                            f32x4_add(f32x4_sub(in_l, o_l), f32x4_sub(o_r, in_r)),
                        );
                        let vz = f32x4_mul(
                            v_half,
                            f32x4_add(f32x4_sub(in_t, o_t), f32x4_sub(o_b, in_b)),
                        );
                        v128_store(vxp.add(i) as *mut v128, vx);
                        v128_store(vzp.add(i) as *mut v128, vz);
                        c += 4;
                    }
                }
            }
            while c < w {
                update_water_vel_cell(water, fl, fr, ft, fb, vel_x, vel_z, row, c, r, w, dt);
                c += 1;
            }
        }

        // 4. Hydraulic erosion & deposition (SIMD128 interior, symmetric Jacobi via `delta`)
        for r in 0..w {
            let row = r * w;
            let has_up = r > 0;
            let has_dn = r + 1 < w;
            let mut c = 0usize;

            if has_up && has_dn && w >= 6 {
                erode_deposit_cell(
                    height, delta, sediment, vel_x, vel_z, row, 0, r, w, cell, inv_2cell, kc, ks, kd,
                    min_slope,
                );
                c = 1;
                #[cfg(target_arch = "wasm32")]
                unsafe {
                    let v_one = f32x4_splat(1.0);
                    let v_inv2c = f32x4_splat(inv_2cell);
                    let v_min_s = f32x4_splat(min_slope);
                    let v_kc_c = f32x4_splat(kc * cell);
                    let v_ks = f32x4_splat(ks);
                    let v_kd = f32x4_splat(kd);
                    let v_max_c = f32x4_splat(0.25 * cell);
                    let hp = height.as_ptr();
                    let dp = delta.as_mut_ptr();
                    let sp = sediment.as_mut_ptr();
                    let vxp = vel_x.as_ptr();
                    let vzp = vel_z.as_ptr();
                    while c + 4 <= w - 1 {
                        let i = row + c;
                        let hr = v128_load(hp.add(i + 1) as *const v128);
                        let hl = v128_load(hp.add(i - 1) as *const v128);
                        let hb = v128_load(hp.add(i + w) as *const v128);
                        let ht = v128_load(hp.add(i - w) as *const v128);
                        let hx = f32x4_mul(f32x4_sub(hr, hl), v_inv2c);
                        let hz = f32x4_mul(f32x4_sub(hb, ht), v_inv2c);
                        let grad2 = f32x4_add(f32x4_mul(hx, hx), f32x4_mul(hz, hz));
                        let sin_a = f32x4_max(v_min_s, f32x4_sqrt(f32x4_div(grad2, f32x4_add(v_one, grad2))));

                        let vx = v128_load(vxp.add(i) as *const v128);
                        let vz = v128_load(vzp.add(i) as *const v128);
                        let speed = f32x4_sqrt(f32x4_add(f32x4_mul(vx, vx), f32x4_mul(vz, vz)));
                        let cap = f32x4_mul(f32x4_mul(v_kc_c, sin_a), speed);
                        let si = v128_load(sp.add(i) as *const v128);

                        let is_erode = f32x4_gt(cap, si);
                        let max_erode = f32x4_mul(v_max_c, sin_a);
                        let erode_amt = f32x4_min(f32x4_mul(f32x4_sub(cap, si), v_ks), max_erode);
                        let dep_amt = f32x4_mul(f32x4_sub(si, cap), v_kd);

                        let dh = v128_bitselect(f32x4_neg(erode_amt), dep_amt, is_erode);
                        v128_store(dp.add(i) as *mut v128, dh);
                        v128_store(sp.add(i) as *mut v128, f32x4_sub(si, dh));
                        c += 4;
                    }
                }
            }
            while c < w {
                erode_deposit_cell(
                    height, delta, sediment, vel_x, vel_z, row, c, r, w, cell, inv_2cell, kc, ks, kd,
                    min_slope,
                );
                c += 1;
            }
        }
        add_slice_simd(height, delta);

        // 5. Semi-Lagrangian bilinear sediment advection (isotropic in any flow direction)
        let dt_inv_cell = dt * inv_cell;
        for r in 0..w {
            let row = r * w;
            let rf = r as f32;
            for c in 0..w {
                let i = row + c;
                let sc = ((c as f32) - vel_x[i] * dt_inv_cell).clamp(0.0, w_max_f);
                let sr = (rf - vel_z[i] * dt_inv_cell).clamp(0.0, w_max_f);
                let c0 = (floor_f32(sc) as usize).min(w - 2);
                let r0 = (floor_f32(sr) as usize).min(w - 2);
                let fx = sc - (c0 as f32);
                let fz = sr - (r0 as f32);
                let base0 = r0 * w + c0;
                let base1 = base0 + w;
                let s0 = sediment[base0] + (sediment[base0 + 1] - sediment[base0]) * fx;
                let s1 = sediment[base1] + (sediment[base1 + 1] - sediment[base1]) * fx;
                next_sed[i] = s0 + (s1 - s0) * fz;
            }
        }
        swap(sediment, next_sed);

        // 6. Evaporation (SIMD128)
        mul_scalar_simd(water, evap_keep);

        // 7. Isotropic 8-neighbor thermal talus relaxation (distributes proportionally, no grid ridges)
        delta.fill(0.0);
        for r in 0..w {
            let row = r * w;
            let has_up = r > 0;
            let has_dn = r + 1 < w;
            for c in 0..w {
                let i = row + c;
                let hi = height[i];
                let has_l = c > 0;
                let has_r = c + 1 < w;

                let mut ex = [0.0_f32; 8];
                let mut nb = [0usize; 8];
                let mut cnt = 0usize;
                let mut sum_ex = 0.0_f32;
                let mut max_ex = 0.0_f32;

                let mut check = |j: usize, t_d: f32| {
                    let loose = (hi - height[j]) - t_d;
                    if loose > 0.0 {
                        ex[cnt] = loose;
                        nb[cnt] = j;
                        cnt += 1;
                        sum_ex += loose;
                        if loose > max_ex {
                            max_ex = loose;
                        }
                    }
                };
                if has_r {
                    check(i + 1, talus_card);
                }
                if has_l {
                    check(i - 1, talus_card);
                }
                if has_dn {
                    check(i + w, talus_card);
                }
                if has_up {
                    check(i - w, talus_card);
                }
                if has_r && has_dn {
                    check(i + w + 1, talus_diag);
                }
                if has_l && has_dn {
                    check(i + w - 1, talus_diag);
                }
                if has_r && has_up {
                    check(i - w + 1, talus_diag);
                }
                if has_l && has_up {
                    check(i - w - 1, talus_diag);
                }

                if sum_ex > eps {
                    let slide = 0.15 * max_ex;
                    let scale = slide / sum_ex;
                    delta[i] -= slide;
                    for k in 0..cnt {
                        delta[nb[k]] += ex[k] * scale;
                    }
                }
            }
        }
        add_slice_simd(height, delta);
    }

    // Finalize: deposit remaining suspended sediment & compute normalized moisture
    add_slice_simd(height, sediment);
    let mut max_w = 0.0_f32;
    for &wv in water.iter() {
        if wv > max_w {
            max_w = wv;
        }
    }
    if max_w > eps {
        let inv_w = 1.0 / max_w;
        let mut i = 0usize;
        #[cfg(target_arch = "wasm32")]
        unsafe {
            let v_zero = f32x4_splat(0.0);
            let v_one = f32x4_splat(1.0);
            let v_inv = f32x4_splat(inv_w);
            let wp = water.as_ptr();
            let mp = moisture.as_mut_ptr();
            while i + 4 <= n {
                let wv = v128_load(wp.add(i) as *const v128);
                let mv = f32x4_min(v_one, f32x4_max(v_zero, f32x4_mul(wv, v_inv)));
                v128_store(mp.add(i) as *mut v128, mv);
                i += 4;
            }
        }
        while i < n {
            moisture[i] = (water[i] * inv_w).clamp(0.0, 1.0);
            i += 1;
        }
    } else {
        moisture.fill(0.0);
    }

    // 8-neighbor signed curvature in [-1, 1] (SIMD128 interior)
    let curv_scale = 2.0 * inv_cell;
    let inv12 = 1.0_f32 / 12.0_f32;
    for r in 0..w {
        let r0 = r.saturating_sub(1);
        let r1 = if r + 1 < w { r + 1 } else { r };
        let row = r * w;
        let row0 = r0 * w;
        let row1 = r1 * w;
        let mut c = 0usize;

        if r > 0 && r + 1 < w && w >= 6 {
            curvature[row] = curv_cell(height, row, row0, row1, 0, w, inv12, curv_scale);
            c = 1;
            #[cfg(target_arch = "wasm32")]
            unsafe {
                let v_two = f32x4_splat(2.0);
                let v_inv12 = f32x4_splat(inv12);
                let v_scale = f32x4_splat(curv_scale);
                let v_lo = f32x4_splat(-1.0);
                let v_hi = f32x4_splat(1.0);
                let hp = height.as_ptr();
                let cp = curvature.as_mut_ptr();
                while c + 4 <= w - 1 {
                    let hc = v128_load(hp.add(row + c) as *const v128);
                    let card = f32x4_add(
                        f32x4_add(
                            f32x4_add(
                                v128_load(hp.add(row + c - 1) as *const v128),
                                v128_load(hp.add(row + c + 1) as *const v128),
                            ),
                            v128_load(hp.add(row0 + c) as *const v128),
                        ),
                        v128_load(hp.add(row1 + c) as *const v128),
                    );
                    let dsum = f32x4_add(
                        f32x4_add(
                            f32x4_add(
                                v128_load(hp.add(row0 + c - 1) as *const v128),
                                v128_load(hp.add(row0 + c + 1) as *const v128),
                            ),
                            v128_load(hp.add(row1 + c - 1) as *const v128),
                        ),
                        v128_load(hp.add(row1 + c + 1) as *const v128),
                    );
                    let avg = f32x4_mul(f32x4_add(f32x4_mul(card, v_two), dsum), v_inv12);
                    let cv = f32x4_min(v_hi, f32x4_max(v_lo, f32x4_mul(f32x4_sub(hc, avg), v_scale)));
                    v128_store(cp.add(row + c) as *mut v128, cv);
                    c += 4;
                }
            }
        }
        while c < w {
            curvature[row + c] = curv_cell(height, row, row0, row1, c, w, inv12, curv_scale);
            c += 1;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_flux_cell(
    height: &[f32],
    water: &[f32],
    fl: &mut [f32],
    fr: &mut [f32],
    ft: &mut [f32],
    fb: &mut [f32],
    row: usize,
    c: usize,
    r: usize,
    w: usize,
    damping: f32,
    pipe_coeff: f32,
    dt: f32,
    eps: f32,
) {
    let i = row + c;
    let wi = water[i];
    let tot = height[i] + wi;
    let nl = if c > 0 {
        (fl[i] * damping + (tot - (height[i - 1] + water[i - 1])) * pipe_coeff).max(0.0)
    } else {
        0.0
    };
    let nr = if c + 1 < w {
        (fr[i] * damping + (tot - (height[i + 1] + water[i + 1])) * pipe_coeff).max(0.0)
    } else {
        0.0
    };
    let nt = if r > 0 {
        (ft[i] * damping + (tot - (height[i - w] + water[i - w])) * pipe_coeff).max(0.0)
    } else {
        0.0
    };
    let nb = if r + 1 < w {
        (fb[i] * damping + (tot - (height[i + w] + water[i + w])) * pipe_coeff).max(0.0)
    } else {
        0.0
    };
    let sum_f = (nl + nr) + (nt + nb);
    let k = if sum_f > eps {
        (wi / (sum_f * dt)).min(1.0)
    } else {
        0.0
    };
    fl[i] = nl * k;
    fr[i] = nr * k;
    ft[i] = nt * k;
    fb[i] = nb * k;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_water_vel_cell(
    water: &mut [f32],
    fl: &[f32],
    fr: &[f32],
    ft: &[f32],
    fb: &[f32],
    vel_x: &mut [f32],
    vel_z: &mut [f32],
    row: usize,
    c: usize,
    r: usize,
    w: usize,
    dt: f32,
) {
    let i = row + c;
    let in_l = if c > 0 { fr[i - 1] } else { 0.0 };
    let in_r = if c + 1 < w { fl[i + 1] } else { 0.0 };
    let in_t = if r > 0 { fb[i - w] } else { 0.0 };
    let in_b = if r + 1 < w { ft[i + w] } else { 0.0 };
    let o_l = fl[i];
    let o_r = fr[i];
    let o_t = ft[i];
    let o_b = fb[i];
    let inflow = (in_l + in_r) + (in_t + in_b);
    let outflow = (o_l + o_r) + (o_t + o_b);
    water[i] = (water[i] + dt * (inflow - outflow)).max(0.0);
    vel_x[i] = 0.5 * ((in_l - o_l) + (o_r - in_r));
    vel_z[i] = 0.5 * ((in_t - o_t) + (o_b - in_b));
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn erode_deposit_cell(
    height: &[f32],
    delta: &mut [f32],
    sediment: &mut [f32],
    vel_x: &[f32],
    vel_z: &[f32],
    row: usize,
    c: usize,
    r: usize,
    w: usize,
    cell: f32,
    inv_2cell: f32,
    kc: f32,
    ks: f32,
    kd: f32,
    min_slope: f32,
) {
    let i = row + c;
    let hl = height[row + c.saturating_sub(1)];
    let hr = height[row + if c + 1 < w { c + 1 } else { c }];
    let ht = height[r.saturating_sub(1) * w + c];
    let hb = height[(if r + 1 < w { r + 1 } else { r }) * w + c];
    let hx = (hr - hl) * inv_2cell;
    let hz = (hb - ht) * inv_2cell;
    let grad2 = hx * hx + hz * hz;
    let sin_a = sqrt_f32(grad2 / (1.0 + grad2)).max(min_slope);
    let vx = vel_x[i];
    let vz = vel_z[i];
    let speed = sqrt_f32(vx * vx + vz * vz);
    let cap = (kc * cell) * sin_a * speed;
    let si = sediment[i];
    let dh = if cap > si {
        -(((cap - si) * ks).min((0.25 * cell) * sin_a))
    } else {
        (si - cap) * kd
    };
    delta[i] = dh;
    sediment[i] = si - dh;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn curv_cell(
    height: &[f32],
    row: usize,
    row0: usize,
    row1: usize,
    c: usize,
    w: usize,
    inv12: f32,
    curv_scale: f32,
) -> f32 {
    let c0 = c.saturating_sub(1);
    let c1 = if c + 1 < w { c + 1 } else { c };
    let hc = height[row + c];
    let card = ((height[row + c0] + height[row + c1]) + height[row0 + c]) + height[row1 + c];
    let dsum = ((height[row0 + c0] + height[row0 + c1]) + height[row1 + c0]) + height[row1 + c1];
    let avg = (card * 2.0 + dsum) * inv12;
    ((hc - avg) * curv_scale).clamp(-1.0, 1.0)
}
