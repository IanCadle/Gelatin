//! Gelatin 4 deterministic hydraulic + thermal terrain erosion and curvature analysis (f32 SIMD-friendly).

use core::f32::consts::SQRT_2;
use gelatin_abi::{is_finite_nonneg, is_finite_pos, resize_staging_zeroed, MAX_GRID};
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
