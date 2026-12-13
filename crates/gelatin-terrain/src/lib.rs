//! Gelatin 4 deterministic hydraulic + thermal terrain erosion, curvature analysis,
//! u16 physics quantization, and bilinear height sampling kernel (f32 SIMD-friendly).

use core::f32::consts::SQRT_2;
use gelatin_abi::{is_finite_nonneg, is_finite_pos, resize_staging, resize_staging_zeroed, MAX_GRID};
use std::cell::RefCell;
use std::mem::swap;

gelatin_abi::export_abi_version!();

#[derive(Default)]
struct TerrainState {
    /// Contiguous 3-plane buffer: [height (n), moisture (n), curvature (n)].
    planes: Vec<f32>,
    /// Reusable simulation scratch buffers (avoids reallocations across calls).
    water: Vec<f32>,
    sediment: Vec<f32>,
    next_water: Vec<f32>,
    next_sed: Vec<f32>,
    delta: Vec<f32>,
    /// 1:1 cell-parity quantized u16 heightfield for deterministic physics collision.
    quantized: Vec<u16>,
}

thread_local! {
    static STATE: RefCell<TerrainState> = RefCell::new(TerrainState::default());
}

/// Allocate and zero `3 * side * side` floats: `[height, moisture, curvature]`.
/// Host writes initial height values into `[0..side*side)` then invokes `erode_terrain`.
#[no_mangle]
pub extern "C" fn prepare_terrain(side: usize) -> *mut f32 {
    if !(3..=MAX_GRID).contains(&side) {
        return core::ptr::null_mut();
    }
    let total = 3 * side * side;
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        resize_staging_zeroed(&mut st.planes, total, 3 * MAX_GRID * MAX_GRID, 0.0)
    })
}

/// Run deterministic hydraulic transport + thermal talus relaxation on plane 0 (`height`),
/// store normalized water accumulation in plane 1 (`moisture`), and compute signed
/// 8-neighbor Laplacian curvature/concavity in plane 2 (`curvature`).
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
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if st.planes.len() != 3 * n {
            return 0;
        }
        // Reject non-finite height inputs before mutating state.
        for &h in &st.planes[..n] {
            if !h.is_finite() {
                return 0;
            }
        }

        // Prepare scratch buffers.
        st.water.resize(n, 0.0);
        st.water.fill(0.0);
        st.sediment.resize(n, 0.0);
        st.sediment.fill(0.0);
        st.next_water.resize(n, 0.0);
        st.next_sed.resize(n, 0.0);
        st.delta.resize(n, 0.0);

        let TerrainState {
            planes,
            water,
            sediment,
            next_water,
            next_sed,
            delta,
            ..
        } = &mut *st;

        let (height, rest) = planes.split_at_mut(n);
        let (moisture, curvature) = rest.split_at_mut(n);

        solve_erosion(
            height,
            moisture,
            curvature,
            water,
            sediment,
            next_water,
            next_sed,
            delta,
            side,
            cell_size,
            steps,
            rain,
            talus,
        );
        1
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_erosion(
    height: &mut [f32],
    moisture: &mut [f32],
    curvature: &mut [f32],
    water: &mut Vec<f32>,
    sediment: &mut Vec<f32>,
    next_water: &mut Vec<f32>,
    next_sed: &mut Vec<f32>,
    delta: &mut Vec<f32>,
    w: usize,
    cell: f32,
    steps: u32,
    rain: f32,
    talus: f32,
) {
    let n = w * w;
    let diag = cell * SQRT_2;
    let inv_cell = 1.0 / cell;
    let inv_diag = 1.0 / diag;
    let rain_step = rain * cell;
    let talus_card = talus * cell;
    let talus_diag = talus * diag;

    for _ in 0..steps {
        if rain_step > 0.0 {
            for v in water.iter_mut() {
                *v += rain_step;
            }
        }
        next_water.fill(0.0);
        next_sed.fill(0.0);
        delta.fill(0.0);

        for r in 0..w {
            let row = r * w;
            let has_up = r > 0;
            let has_dn = r + 1 < w;
            for c in 0..w {
                let i = row + c;
                let hi = height[i];
                let wi = water[i];
                let mut grade = 0.0_f32;
                let mut excess = 0.0_f32;
                let mut target = i;
                let mut apron = i;

                let has_left = c > 0;
                let has_right = c + 1 < w;

                // Fixed 8-neighbor traversal order for deterministic ridge tie-breaking.
                let mut visit = |j: usize, inv_d: f32, talus_d: f32| {
                    let drop = hi - height[j];
                    let g = (drop + wi - water[j]) * inv_d;
                    if g > grade {
                        grade = g;
                        target = j;
                    }
                    let loose = drop - talus_d;
                    if loose > excess {
                        excess = loose;
                        apron = j;
                    }
                };

                if has_right {
                    visit(i + 1, inv_cell, talus_card);
                }
                if has_left {
                    visit(i - 1, inv_cell, talus_card);
                }
                if has_dn {
                    visit(i + w, inv_cell, talus_card);
                }
                if has_up {
                    visit(i - w, inv_cell, talus_card);
                }
                if has_right && has_dn {
                    visit(i + w + 1, inv_diag, talus_diag);
                }
                if has_left && has_dn {
                    visit(i + w - 1, inv_diag, talus_diag);
                }
                if has_right && has_up {
                    visit(i - w + 1, inv_diag, talus_diag);
                }
                if has_left && has_up {
                    visit(i - w - 1, inv_diag, talus_diag);
                }

                // Hydraulic erosion & sediment transport.
                if wi > 1e-9 {
                    let flow = (wi * 0.8).min(grade * cell * 0.36).max(0.0);
                    let capacity = flow * grade.min(1.5) * 0.65;
                    let si = sediment[i];
                    let rate = if capacity > si { 0.38 } else { 0.68 };
                    let max_erode = (grade * cell * 0.5).max(0.0);
                    let exchange = ((capacity - si) * rate).min(max_erode);
                    let transported = (si + exchange).max(0.0);
                    let out = transported * (flow / wi).clamp(0.0, 1.0);
                    delta[i] -= exchange;
                    next_water[target] += flow * 0.85;
                    next_water[i] += (wi - flow) * 0.85;
                    next_sed[target] += out;
                    next_sed[i] += transported - out;
                }

                // Thermal talus relaxation.
                if excess > 0.0 {
                    let slide = (0.12 * excess).min(0.45 * (hi - height[apron]).max(0.0));
                    delta[i] -= slide;
                    delta[apron] += slide;
                }
            }
        }

        for i in 0..n {
            height[i] += delta[i];
        }
        swap(water, next_water);
        swap(sediment, next_sed);
    }

    // Deposit remaining suspended sediment and record normalized moisture [0, 1].
    let mut max_w = 0.0_f32;
    for i in 0..n {
        height[i] += sediment[i];
        if water[i] > max_w {
            max_w = water[i];
        }
    }
    if max_w > 1e-9 {
        let inv_w = 1.0 / max_w;
        for i in 0..n {
            moisture[i] = (water[i] * inv_w).clamp(0.0, 1.0);
        }
    } else {
        moisture.fill(0.0);
    }

    // Compute isotropic 8-neighbor signed curvature / concavity in [-1, 1] into plane 2.
    // Positive = convex ridge/crest, negative = concave gully/basin.
    let curv_scale = 2.0 * inv_cell;
    for r in 0..w {
        let r0 = r.saturating_sub(1);
        let r1 = if r + 1 < w { r + 1 } else { r };
        let row = r * w;
        let row0 = r0 * w;
        let row1 = r1 * w;
        for c in 0..w {
            let c0 = c.saturating_sub(1);
            let c1 = if c + 1 < w { c + 1 } else { c };
            let hc = height[row + c];
            let card = height[row + c0] + height[row + c1] + height[row0 + c] + height[row1 + c];
            let diag_sum =
                height[row0 + c0] + height[row0 + c1] + height[row1 + c0] + height[row1 + c1];
            let avg = (card * 2.0 + diag_sum) * (1.0 / 12.0);
            curvature[row + c] = ((hc - avg) * curv_scale).clamp(-1.0, 1.0);
        }
    }
}

/// Produce a 1:1 cell-parity quantized `u16` heightfield mapped linearly from `[min_h, max_h]`
/// onto `[0, 65535]` for deterministic physics heightfield collision.
#[no_mangle]
pub extern "C" fn quantize_u16(side: usize, min_h: f32, max_h: f32) -> *const u16 {
    if !(3..=MAX_GRID).contains(&side) || !min_h.is_finite() || !max_h.is_finite() || max_h <= min_h
    {
        return core::ptr::null();
    }
    let n = side * side;
    let inv_span = 1.0 / (max_h - min_h);
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if st.planes.len() != 3 * n {
            return core::ptr::null();
        }
        st.quantized.resize(n, 0);
        let TerrainState {
            planes, quantized, ..
        } = &mut *st;
        let height = &planes[..n];
        for i in 0..n {
            let t = ((height[i] - min_h) * inv_span).clamp(0.0, 1.0);
            quantized[i] = (t * 65535.0 + 0.5) as u16;
        }
        quantized.as_ptr()
    })
}

/// Exact bilinear height sample in world coordinates `x, z in [-world_size/2, +world_size/2]`.
#[no_mangle]
pub extern "C" fn sample_height(side: usize, world_size: f32, x: f32, z: f32) -> f32 {
    if !(3..=MAX_GRID).contains(&side)
        || !is_finite_pos(world_size)
        || !x.is_finite()
        || !z.is_finite()
    {
        return 0.0;
    }
    let n = side * side;
    STATE.with(|s| {
        let st = s.borrow();
        if st.planes.len() != 3 * n {
            return 0.0;
        }
        let max_idx = (side - 1) as f32;
        let u = ((x / world_size) + 0.5).clamp(0.0, 1.0) * max_idx;
        let v = ((z / world_size) + 0.5).clamp(0.0, 1.0) * max_idx;
        let x0 = (u.floor() as usize).min(side - 2);
        let z0 = (v.floor() as usize).min(side - 2);
        let fx = u - x0 as f32;
        let fz = v - z0 as f32;
        let row0 = z0 * side + x0;
        let row1 = row0 + side;
        let h00 = st.planes[row0];
        let h10 = st.planes[row0 + 1];
        let h01 = st.planes[row1];
        let h11 = st.planes[row1 + 1];
        let h0 = h00 + (h10 - h00) * fx;
        let h1 = h01 + (h11 - h01) * fx;
        h0 + (h1 - h0) * fz
    })
}

// ============================================================================
// 2D Exact EDT + Eikonal Fast-Sweeping + Ray-Tube Shoaling + Surf Shelter
// ============================================================================

const MAX_EIKONAL_SIZE: usize = 1024;
const EDT_INF: f64 = 1e20;
const GRAV: f32 = 9.81;
const DMIN: f32 = 0.3;
const DMAX: f32 = 14.0;
const ISLET_MIN: usize = 64;
const RAY_L: f32 = 50.0;
const RAY_STEP: f32 = 3.0;
const RAY_BAND: f32 = 300.0;
const KAPPA_MAX: f32 = 1.0 / 25.0;
const SMAX: f32 = 6.0;
const HYST: f32 = 0.3;
const S_STEP: f32 = 1.5;
const S_DEEP: f32 = 12.0;

#[derive(Default)]
struct EikonalState {
    /// Input staging: [bed (n), dome_height (n)].
    input: Vec<f32>,
    /// Output RGBA32F: (bed, sdf, d_sdf/dx, d_sdf/dz).
    shore_out: Vec<f32>,
    /// Output RGBA32F: (tau, dir.x, dir.z, shoal).
    travel_out: Vec<f32>,
    /// Output R32F: surf shelter depth S.
    surf_out: Vec<f32>,
    /// Reusable scratch buffers.
    sea: Vec<u8>,
    wet: Vec<u8>,
    seen: Vec<u8>,
    stack: Vec<usize>,
    comp: Vec<usize>,
    edt_a: Vec<f64>,
    edt_b: Vec<f64>,
    sdf: Vec<f32>,
    blur_tmp: Vec<f32>,
    blur_dst: Vec<f32>,
    blur_sum: Vec<f32>,
    speed_c: Vec<f32>,
    slow: Vec<f64>,
    t_pad: Vec<f64>,
    open_pad: Vec<u8>,
    tau: Vec<f32>,
    dir_x: Vec<f32>,
    dir_z: Vec<f32>,
    coh: Vec<f32>,
    kappa: Vec<f32>,
    fade: Vec<f32>,
    ray_g: Vec<f32>,
    surf_raw: Vec<f32>,
    /// Interleaved [height, dir_x, dir_z, kappa] for single-cacheline SIMD128 bilinear sampling.
    field4: Vec<[f32; 4]>,
}

thread_local! {
    static EIKONAL: RefCell<EikonalState> = RefCell::new(EikonalState::default());
}

/// Allocate staging buffer of `2 * size * size` floats:
/// - `[0..n)` = bed height grid (`bed`)
/// - `[n..2*n)` = obstacle/dome bathymetry height grid (`height`, defaults to `bed` if left NaN).
#[no_mangle]
pub extern "C" fn prepare_eikonal(size: usize) -> *mut f32 {
    if !(4..=MAX_EIKONAL_SIZE).contains(&size) {
        return core::ptr::null_mut();
    }
    let n = size * size;
    let total = 2 * n;
    EIKONAL.with(|s| {
        let mut st = s.borrow_mut();
        let ptr = resize_staging(&mut st.input, total, 2 * MAX_EIKONAL_SIZE * MAX_EIKONAL_SIZE, 0.0);
        if ptr.is_null() {
            return ptr;
        }
        st.input[..n].fill(0.0);
        st.input[n..total].fill(f32::NAN);
        ptr
    })
}

/// Return pointer to `size * size * 4` floats: `(bed, sdf, grad_sdf.x, grad_sdf.z)`.
#[no_mangle]
pub extern "C" fn get_shore_out_ptr() -> *const f32 {
    EIKONAL.with(|s| s.borrow().shore_out.as_ptr())
}

/// Return pointer to `size * size * 4` floats: `(tau, dir.x, dir.z, shoal)`.
#[no_mangle]
pub extern "C" fn get_travel_out_ptr() -> *const f32 {
    EIKONAL.with(|s| s.borrow().travel_out.as_ptr())
}

/// Return pointer to `size * size` floats: surf shelter depth `S`.
#[no_mangle]
pub extern "C" fn get_surf_out_ptr() -> *const f32 {
    EIKONAL.with(|s| s.borrow().surf_out.as_ptr())
}

#[inline]
fn edt1d(f: &[f64], n: usize, d: &mut [f64], v: &mut [i32], z: &mut [f64]) {
    let mut k: usize = 0;
    v[0] = 0;
    z[0] = -EDT_INF;
    z[1] = EDT_INF;
    for q in 1..n {
        let qf = q as f64;
        let qq = f[q] + qf * qf;
        let mut vk = v[k] as usize;
        let mut vkf = vk as f64;
        let mut s = (qq - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
        while k > 0 && s <= z[k] {
            k -= 1;
            vk = v[k] as usize;
            vkf = vk as f64;
            s = (qq - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
        }
        k += 1;
        v[k] = q as i32;
        z[k] = s;
        z[k + 1] = EDT_INF;
    }
    k = 0;
    for q in 0..n {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let vk = v[k] as usize;
        let diff = qf - vk as f64;
        d[q] = diff * diff + f[vk];
    }
}

/// Cache-blocked 2D transpose (f64) so both EDT passes run sequentially along L1 rows.
fn transpose_f64(src: &[f64], dst: &mut [f64], n: usize) {
    const BLK: usize = 32;
    let mut y0 = 0;
    while y0 < n {
        let y_end = (y0 + BLK).min(n);
        let mut x0 = 0;
        while x0 < n {
            let x_end = (x0 + BLK).min(n);
            for y in y0..y_end {
                let s_row = y * n;
                for x in x0..x_end {
                    dst[x * n + y] = src[s_row + x];
                }
            }
            x0 += BLK;
        }
        y0 += BLK;
    }
}

/// Exact 2D Felzenszwalb squared Euclidean distance transform to cells where `sea[k] == target_val`.
/// Result is written into `out_a` in row-major order.
fn edt2d_mask(
    sea: &[u8],
    target_val: u8,
    size: usize,
    out_a: &mut [f64],
    out_b: &mut [f64],
) {
    let mut f = vec![0.0_f64; size];
    let mut d = vec![0.0_f64; size];
    let mut v = vec![0_i32; size];
    let mut z = vec![0.0_f64; size + 1];

    // Pass 1: 1D EDT along rows.
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            f[x] = if sea[row + x] == target_val { 0.0 } else { EDT_INF };
        }
        edt1d(&f, size, &mut d, &mut v, &mut z);
        out_a[row..row + size].copy_from_slice(&d);
    }

    // Transpose so columns become contiguous rows.
    transpose_f64(out_a, out_b, size);

    // Pass 2: 1D EDT along columns (now contiguous rows of out_b).
    for x in 0..size {
        let row = x * size;
        edt1d(&out_b[row..row + size], size, &mut d, &mut v, &mut z);
        out_b[row..row + size].copy_from_slice(&d);
    }

    // Transpose back to row-major in out_a.
    transpose_f64(out_b, out_a, size);
}

#[inline]
fn clamp_idx(i: isize, hi: isize) -> usize {
    if i < 0 {
        0
    } else if i > hi {
        hi as usize
    } else {
        i as usize
    }
}

/// Separable clamp-to-edge box blur with branchless interior & SIMD128 vertical pass.
fn box_blur(
    src: &[f32],
    tmp: &mut [f32],
    dst: &mut [f32],
    running: &mut [f32],
    size: usize,
    r: usize,
) {
    let w = (2 * r + 1) as f32;
    let inv_w = 1.0 / w;
    let hi = (size - 1) as isize;
    let ri = r as isize;

    // Horizontal pass with branchless interior.
    let mid_end = size.saturating_sub(r + 1);
    let left_end = r.min(size);
    let right_start = mid_end.max(left_end);
    for y in 0..size {
        let o = y * size;
        let row_src = &src[o..o + size];
        let row_tmp = &mut tmp[o..o + size];
        let mut s = 0.0_f32;
        for i in -ri..=ri {
            s += row_src[clamp_idx(i, hi)];
        }
        for x in 0..left_end {
            row_tmp[x] = s * inv_w;
            let xi = x as isize;
            s += row_src[clamp_idx(xi + ri + 1, hi)] - row_src[clamp_idx(xi - ri, hi)];
        }
        for x in left_end..mid_end {
            row_tmp[x] = s * inv_w;
            s += row_src[x + r + 1] - row_src[x - r];
        }
        for x in right_start..size {
            row_tmp[x] = s * inv_w;
            let xi = x as isize;
            s += row_src[clamp_idx(xi + ri + 1, hi)] - row_src[clamp_idx(xi - ri, hi)];
        }
    }

    // Vertical pass (row-major over x for contiguous SIMD128 f32x4 vectorization).
    running[..size].fill(0.0);
    for i in -ri..=ri {
        let row = clamp_idx(i, hi) * size;
        let src_row = &tmp[row..row + size];
        for x in 0..size {
            running[x] += src_row[x];
        }
    }
    for y in 0..size {
        let out_row = &mut dst[y * size..(y + 1) * size];
        let yi = y as isize;
        let add_row = &tmp[clamp_idx(yi + ri + 1, hi) * size..][..size];
        let sub_row = &tmp[clamp_idx(yi - ri, hi) * size..][..size];
        for x in 0..size {
            out_row[x] = running[x] * inv_w;
            running[x] += add_row[x] - sub_row[x];
        }
    }
}

fn box_blur_twice(
    src: &mut [f32],
    tmp: &mut [f32],
    dst: &mut [f32],
    running: &mut [f32],
    size: usize,
    r: usize,
) {
    box_blur(src, tmp, dst, running, size, r);
    box_blur(dst, tmp, src, running, size, r);
}

#[inline(always)]
fn bilinear4(field4: &[[f32; 4]], size: usize, m: usize, fx: f32, fy: f32) -> [f32; 4] {
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    // SAFETY: Caller guarantees ii <= size - 2 and jj <= size - 2, so m + size + 1 < field4.len().
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let p00 = v128_load(field4.as_ptr().add(m) as *const v128);
        let p10 = v128_load(field4.as_ptr().add(m + 1) as *const v128);
        let p01 = v128_load(field4.as_ptr().add(m + size) as *const v128);
        let p11 = v128_load(field4.as_ptr().add(m + size + 1) as *const v128);
        let acc = f32x4_add(
            f32x4_add(f32x4_mul(p00, f32x4_splat(w00)), f32x4_mul(p10, f32x4_splat(w10))),
            f32x4_add(f32x4_mul(p01, f32x4_splat(w01)), f32x4_mul(p11, f32x4_splat(w11))),
        );
        let mut out = [0.0_f32; 4];
        v128_store(out.as_mut_ptr() as *mut v128, acc);
        out
    }
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        let a = *field4.get_unchecked(m);
        let b = *field4.get_unchecked(m + 1);
        let c = *field4.get_unchecked(m + size);
        let d = *field4.get_unchecked(m + size + 1);
        [
            a[0] * w00 + b[0] * w10 + c[0] * w01 + d[0] * w11,
            a[1] * w00 + b[1] * w10 + c[1] * w01 + d[1] * w11,
            a[2] * w00 + b[2] * w10 + c[2] * w01 + d[2] * w11,
            a[3] * w00 + b[3] * w10 + c[3] * w01 + d[3] * w11,
        ]
    }
}

fn sweep_pass(
    t_pad: &mut [f64],
    open_pad: &mut [u8],
    slow: &[f64],
    size: usize,
    di: isize,
    dj: isize,
) -> usize {
    let w = size + 2;
    assert!(t_pad.len() >= w * w && open_pad.len() >= w * w && slow.len() >= size * size);
    let mut changed = 0usize;
    let j_start: isize = if dj > 0 { 0 } else { (size - 1) as isize };
    let i_start: isize = if di > 0 { 0 } else { (size - 1) as isize };

    let mut j = j_start;
    for _ in 0..size {
        let ju = j as usize;
        let row_k = ju * size;
        let row_p = (ju + 1) * w + 1;
        let mut i = i_start;
        for _ in 0..size {
            let iu = i as usize;
            let p = row_p + iu;
            // SAFETY: 0 <= iu < size and 0 <= ju < size => p-1, p+1, p-w, p+w are in bounds of w*w.
            unsafe {
                if *open_pad.get_unchecked(p) == 1 {
                    *open_pad.get_unchecked_mut(p) = 0;
                    let l = *t_pad.get_unchecked(p - 1);
                    let r = *t_pad.get_unchecked(p + 1);
                    let u = *t_pad.get_unchecked(p - w);
                    let v = *t_pad.get_unchecked(p + w);
                    let a = if l < r { l } else { r };
                    let b = if u < v { u } else { v };
                    let f = *slow.get_unchecked(row_k + iu);
                    let d = if a > b { a - b } else { b - a };
                    let t = if d >= f {
                        (if a < b { a } else { b }) + f
                    } else {
                        0.5 * (a + b + (2.0 * f * f - d * d).sqrt())
                    };
                    if t < *t_pad.get_unchecked(p) - 1e-4 {
                        *t_pad.get_unchecked_mut(p) = t;
                        changed += 1;
                        if *open_pad.get_unchecked(p - 1) == 0 {
                            *open_pad.get_unchecked_mut(p - 1) = 1;
                        }
                        if *open_pad.get_unchecked(p + 1) == 0 {
                            *open_pad.get_unchecked_mut(p + 1) = 1;
                        }
                        if *open_pad.get_unchecked(p - w) == 0 {
                            *open_pad.get_unchecked_mut(p - w) = 1;
                        }
                        if *open_pad.get_unchecked(p + w) == 0 {
                            *open_pad.get_unchecked_mut(p + w) = 1;
                        }
                    }
                }
            }
            i += di;
        }
        j += dj;
    }
    changed
}

/// Solve 2D Exact EDT + Eikonal fast-sweeping travel time + ray-tube shoaling + surf shelter.
/// Returns `1` on success, `0` on invalid arguments.
#[no_mangle]
pub extern "C" fn solve_eikonal_shore(size: usize, extent: f32) -> u32 {
    if !(4..=MAX_EIKONAL_SIZE).contains(&size) || !is_finite_pos(extent) {
        return 0;
    }
    let n = size * size;
    EIKONAL.with(|s| {
        let mut st = s.borrow_mut();
        if st.input.len() != 2 * n {
            return 0;
        }
        for &h in &st.input[..n] {
            if !h.is_finite() {
                return 0;
            }
        }
        if st.input[n].is_nan() {
            for k in 0..n {
                st.input[n + k] = st.input[k];
            }
        } else {
            for &h in &st.input[n..2 * n] {
                if !h.is_finite() {
                    return 0;
                }
            }
        }

        let w_pad = size + 2;
        let n_pad = w_pad * w_pad;
        let half = size >> 1;

        st.shore_out.resize(n * 4, 0.0);
        st.travel_out.resize(n * 4, 0.0);
        st.surf_out.resize(n, 0.0);
        st.sea.resize(n, 0);
        st.wet.resize(n, 0);
        st.seen.resize(n, 0);
        st.stack.resize(n, 0);
        st.comp.resize(n, 0);
        st.edt_a.resize(n, 0.0);
        st.edt_b.resize(n, 0.0);
        st.sdf.resize(n, 0.0);
        st.blur_tmp.resize(n, 0.0);
        st.blur_dst.resize(n, 0.0);
        st.blur_sum.resize(size, 0.0);
        st.speed_c.resize(n, 0.0);
        st.slow.resize(n, 0.0);
        st.t_pad.resize(n_pad, f64::INFINITY);
        st.open_pad.resize(n_pad, 2);
        st.tau.resize(n, 0.0);
        st.dir_x.resize(n, 0.0);
        st.dir_z.resize(n, 0.0);
        st.coh.resize(n, 0.0);
        st.kappa.resize(n, 0.0);
        st.fade.resize(n, 0.0);
        st.ray_g.resize(half * half, 0.0);
        st.surf_raw.resize(n, SMAX);
        st.field4.resize(n, [0.0; 4]);

        let EikonalState {
            input,
            shore_out,
            travel_out,
            surf_out,
            sea,
            wet,
            seen,
            stack,
            comp,
            edt_a,
            edt_b,
            sdf,
            blur_tmp,
            blur_dst,
            blur_sum,
            speed_c,
            slow,
            t_pad,
            open_pad,
            tau,
            dir_x,
            dir_z,
            coh,
            kappa,
            fade,
            ray_g,
            surf_raw,
            field4,
        } = &mut *st;

        let (bed, height) = input.split_at(n);
        let texel_f64 = (extent as f64) / (size as f64);
        let texel = texel_f64 as f32;

        // 1. Sea mask (bed <= 0) & Exact 2D Felzenszwalb EDT -> signed coast distance (m).
        for k in 0..n {
            sea[k] = if bed[k] <= 0.0 { 1 } else { 0 };
        }
        // Distance to land (sea == 0) for sea cells.
        edt2d_mask(sea, 0, size, edt_a, edt_b);
        for k in 0..n {
            if sea[k] != 0 {
                sdf[k] = ((edt_a[k].sqrt() - 0.5) * texel_f64) as f32;
            }
        }
        // Distance to sea (sea == 1) for land cells.
        edt2d_mask(sea, 1, size, edt_a, edt_b);
        for k in 0..n {
            if sea[k] == 0 {
                sdf[k] = -((edt_a[k].sqrt() - 0.5) * texel_f64) as f32;
            }
        }
        // Double box blur (r = 2) on sdf.
        box_blur_twice(sdf, blur_tmp, blur_dst, blur_sum, size, 2);

        // Pack shore_out: (bed, sdf, d_sdf/dx, d_sdf/dz).
        let inv_2texel = 1.0 / (2.0 * texel);
        for j in 0..size {
            let jm = j.saturating_sub(1) * size;
            let jp = (j + 1).min(size - 1) * size;
            let row = j * size;
            for i in 0..size {
                let im = i.saturating_sub(1);
                let ip = (i + 1).min(size - 1);
                let k = row + i;
                let o = k * 4;
                shore_out[o] = bed[k];
                shore_out[o + 1] = sdf[k];
                shore_out[o + 2] = (sdf[row + ip] - sdf[row + im]) * inv_2texel;
                shore_out[o + 3] = (sdf[jp + i] - sdf[jm + i]) * inv_2texel;
            }
        }

        // 2. Flood small islets (< 64 texels) in wet mask.
        wet.copy_from_slice(sea);
        seen.fill(0);
        for s_idx in 0..n {
            if sea[s_idx] != 0 || seen[s_idx] != 0 {
                continue;
            }
            let mut top = 0usize;
            let mut cnt = 0usize;
            stack[top] = s_idx;
            top += 1;
            seen[s_idx] = 1;
            while top > 0 {
                top -= 1;
                let k = stack[top];
                let i = k % size;
                comp[cnt] = k;
                cnt += 1;
                if i > 0 && sea[k - 1] == 0 && seen[k - 1] == 0 {
                    seen[k - 1] = 1;
                    stack[top] = k - 1;
                    top += 1;
                }
                if i + 1 < size && sea[k + 1] == 0 && seen[k + 1] == 0 {
                    seen[k + 1] = 1;
                    stack[top] = k + 1;
                    top += 1;
                }
                if k >= size && sea[k - size] == 0 && seen[k - size] == 0 {
                    seen[k - size] = 1;
                    stack[top] = k - size;
                    top += 1;
                }
                if k + size < n && sea[k + size] == 0 && seen[k + size] == 0 {
                    seen[k + size] = 1;
                    stack[top] = k + size;
                    top += 1;
                }
            }
            if cnt < ISLET_MIN {
                for &idx in &comp[..cnt] {
                    wet[idx] = 1;
                }
            }
        }

        // 3. Wave phase speed c = sqrt(g * clamp(-height, DMIN, DMAX)) & slowness = texel / c.
        for k in 0..n {
            let depth = (-height[k]).clamp(DMIN, DMAX);
            let ck = (GRAV * depth).sqrt();
            speed_c[k] = ck;
            slow[k] = texel_f64 / (ck as f64);
        }

        // 4. Sub-texel waterline seeding into padded T & open grids.
        t_pad.fill(f64::INFINITY);
        open_pad.fill(2);
        for j in 0..size {
            let start = (j + 1) * w_pad + 1;
            open_pad[start..start + size].fill(1);
        }
        for j in 0..size {
            let row = j * size;
            let p_row = (j + 1) * w_pad + 1;
            for i in 0..size {
                let k = row + i;
                let w_cell = wet[k];
                let h = height[k] as f64;
                let mut dx = f64::INFINITY;
                let mut dy = f64::INFINITY;
                if i > 0 && wet[k - 1] != w_cell {
                    let denom = h - (height[k - 1] as f64);
                    if denom != 0.0 {
                        dx = h / denom;
                    }
                }
                if i + 1 < size && wet[k + 1] != w_cell {
                    let denom = h - (height[k + 1] as f64);
                    if denom != 0.0 {
                        let f = h / denom;
                        if f < dx {
                            dx = f;
                        }
                    }
                }
                if j > 0 && wet[k - size] != w_cell {
                    let denom = h - (height[k - size] as f64);
                    if denom != 0.0 {
                        dy = h / denom;
                    }
                }
                if j + 1 < size && wet[k + size] != w_cell {
                    let denom = h - (height[k + size] as f64);
                    if denom != 0.0 {
                        let f = h / denom;
                        if f < dy {
                            dy = f;
                        }
                    }
                }
                if dx.is_infinite() && dy.is_infinite() {
                    continue;
                }
                let d = if dx.is_infinite() {
                    dy
                } else if dy.is_infinite() {
                    dx
                } else {
                    let hyp = (dx * dx + dy * dy).sqrt();
                    dx * dy / if hyp != 0.0 { hyp } else { 1.0 }
                };
                let p = p_row + i;
                t_pad[p] = d * slow[k];
                open_pad[p] = 2;
            }
        }

        // 5. 4-direction Gauss-Seidel fast sweeping (locked), up to 12 iterations.
        for _ in 0..12 {
            let changed = sweep_pass(t_pad, open_pad, slow, size, 1, 1)
                + sweep_pass(t_pad, open_pad, slow, size, -1, 1)
                + sweep_pass(t_pad, open_pad, slow, size, 1, -1)
                + sweep_pass(t_pad, open_pad, slow, size, -1, -1);
            if changed == 0 {
                break;
            }
        }

        // 6. Signed tau & double box blur (r = 2).
        for j in 0..size {
            let row = j * size;
            let p_row = (j + 1) * w_pad + 1;
            for i in 0..size {
                let k = row + i;
                let t = t_pad[p_row + i];
                tau[k] = if t.is_infinite() {
                    0.0
                } else if wet[k] != 0 {
                    t as f32
                } else {
                    -(t as f32)
                };
            }
        }
        box_blur_twice(tau, blur_tmp, blur_dst, blur_sum, size, 2);

        // 7. Front direction (-grad tau / |grad tau|) and coherence.
        dir_x.fill(0.0);
        dir_z.fill(0.0);
        for j in 0..size {
            let jm = j.saturating_sub(1) * size;
            let jp = (j + 1).min(size - 1) * size;
            let row = j * size;
            for i in 0..size {
                let im = i.saturating_sub(1);
                let ip = (i + 1).min(size - 1);
                let k = row + i;
                let gx = tau[row + ip] - tau[row + im];
                let gz = tau[jp + i] - tau[jm + i];
                let g = (gx * gx + gz * gz).sqrt();
                if g > 1e-9 {
                    let inv_g = 1.0 / g;
                    dir_x[k] = -gx * inv_g;
                    dir_z[k] = -gz * inv_g;
                }
                let q = ((g * inv_2texel * speed_c[k] - 0.7) / 0.25).clamp(0.0, 1.0);
                coh[k] = q * q * (3.0 - 2.0 * q);
            }
        }

        // 8. Front curvature kappa = -div(dir) clamped * coh, double blurred; fade = double blurred coh.
        for j in 0..size {
            let jm = j.saturating_sub(1) * size;
            let jp = (j + 1).min(size - 1) * size;
            let row = j * size;
            for i in 0..size {
                let im = i.saturating_sub(1);
                let ip = (i + 1).min(size - 1);
                let k = row + i;
                let kp = -((dir_x[row + ip] - dir_x[row + im])
                    + (dir_z[jp + i] - dir_z[jm + i]))
                    * inv_2texel;
                kappa[k] = kp.clamp(-KAPPA_MAX, KAPPA_MAX) * coh[k];
            }
        }
        box_blur_twice(kappa, blur_tmp, blur_dst, blur_sum, size, 2);

        fade.copy_from_slice(coh);
        box_blur_twice(fade, blur_tmp, blur_dst, blur_sum, size, 2);

        // Pack [height, dir_x, dir_z, kappa] into one cache-aligned AoS4 buffer for SIMD128 ray marching.
        for k in 0..n {
            field4[k] = [height[k], dir_x[k], dir_z[k], kappa[k]];
        }

        // 9. Ray-tube convergence G on coarse (size >> 1)^2 grid.
        ray_g.fill(0.0);
        let ds = RAY_STEP * texel;
        let ray_steps = ((2.5 * RAY_L) / ds).ceil().max(1.0) as usize;
        let mut wts = vec![0.0_f32; ray_steps];
        for s_step in 0..ray_steps {
            wts[s_step] = (-(s_step as f32) * ds / RAY_L).exp() * ds;
        }
        let max_coord = (size - 1) as f32;
        let max_idx = size - 2;
        assert!(field4.len() >= size * size);
        for cj in 0..half {
            for ci in 0..half {
                let i = 2 * ci;
                let j = 2 * cj;
                let k = j * size + i;
                let band = ((RAY_BAND - sdf[k]) / 80.0).clamp(0.0, 1.0);
                if sdf[k] < -3.0 * texel || band == 0.0 {
                    continue;
                }
                let mut x = i as f32;
                let mut y = j as f32;
                let mut g = 0.0_f32;
                for &wt in &wts {
                    let ii = (x as usize).min(max_idx);
                    let jj = (y as usize).min(max_idx);
                    let m = jj * size + ii;
                    let fx = x - ii as f32;
                    let fy = y - jj as f32;
                    let sample = bilinear4(field4, size, m, fx, fy);
                    g += wt * sample[3];
                    x -= RAY_STEP * sample[1];
                    y -= RAY_STEP * sample[2];
                    if !(x >= 0.0 && y >= 0.0 && x <= max_coord && y <= max_coord) {
                        break;
                    }
                }
                ray_g[cj * half + ci] = g * band;
            }
        }

        // 10. Pack travel_out: (tau, dir.x, dir.z, shoal).
        let half_max_coord = (half - 1) as f32;
        let half_max_idx = half.saturating_sub(2);
        for j in 0..size {
            let y = (j as f32 * 0.5).min(half_max_coord);
            let cj = (y as usize).min(half_max_idx);
            let fy = y - cj as f32;
            let row = j * size;
            for i in 0..size {
                let x = (i as f32 * 0.5).min(half_max_coord);
                let ci = (x as usize).min(half_max_idx);
                let fx = x - ci as f32;
                let m = cj * half + ci;
                let g = (ray_g[m] * (1.0 - fx) + ray_g[m + 1] * fx) * (1.0 - fy)
                    + (ray_g[m + half] * (1.0 - fx) + ray_g[m + half + 1] * fx) * fy;
                let k = row + i;
                let d_norm = ((-height[k]).max(0.6) / DMAX).clamp(0.04, 1.0);
                let green = 1.0 / d_norm.sqrt().sqrt();
                let raw_shoal = if g == 0.0 {
                    green
                } else {
                    green * (0.5 * g).exp()
                };
                let o = k * 4;
                travel_out[o] = tau[k];
                travel_out[o + 1] = dir_x[k];
                travel_out[o + 2] = dir_z[k];
                travel_out[o + 3] = raw_shoal.clamp(0.3, 2.5) * fade[k];
            }
        }

        // 11. Surf shelter depth S marched seaward along -dir, then double box blurred.
        surf_raw.fill(SMAX);
        let surf_steps = (1500.0 / (S_STEP * texel)).ceil().max(1.0) as usize;
        for j in 0..size {
            let row = j * size;
            for i in 0..size {
                let k = row + i;
                if sdf[k] > 400.0 || sdf[k] < -60.0 {
                    continue;
                }
                let mut x = i as f32;
                let mut y = j as f32;
                let mut is_wet = false;
                let mut run_max = f32::NEG_INFINITY;
                let mut s_val = SMAX;
                for _ in 0..surf_steps {
                    let ii = (x as usize).min(max_idx);
                    let jj = (y as usize).min(max_idx);
                    let m = jj * size + ii;
                    let fx = x - ii as f32;
                    let fy = y - jj as f32;
                    let sample = bilinear4(field4, size, m, fx, fy);
                    let d = -sample[0];
                    if d > 0.0 {
                        is_wet = true;
                    }
                    if is_wet {
                        if d <= 0.0 && run_max > HYST {
                            s_val = 0.0;
                            break;
                        }
                        if d > S_DEEP {
                            break;
                        }
                        if d < run_max - HYST && d < s_val {
                            s_val = d;
                        }
                        if d > run_max {
                            run_max = d;
                        }
                    }
                    x -= S_STEP * sample[1];
                    y -= S_STEP * sample[2];
                    if !(x >= 0.0 && y >= 0.0 && x <= max_coord && y <= max_coord) {
                        break;
                    }
                }
                surf_raw[k] = s_val.max(0.0);
            }
        }

        surf_out.copy_from_slice(surf_raw);
        box_blur_twice(surf_out, blur_tmp, blur_dst, blur_sum, size, 2);

        1
    })
}
