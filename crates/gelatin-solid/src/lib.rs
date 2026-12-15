//! Gelatin 4 `#![no_std]` SIMD128 SDF CSG evaluator + `8^3` coarse Lipschitz brick culling +
//! Manifold Dual Contouring (Schaefer et al. 2007) with regularized 3x3 QEF sharp-feature
//! placement, in-WASM `settle_normals`, and in-WASM `thin_wall_at` diagnostics.
//!
//! Output vertex layout (12 f32s = 48 bytes per vertex):
//!   [pos.x, pos.y, pos.z, norm.x, norm.y, norm.z, uv.u, uv.v, curvature, cavityAO, wind, thickness]

#![no_std]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use gelatin_abi::math::{abs_f32, sqrt_f32};
use gelatin_abi::{
    is_finite_pos, resize_staging_zeroed, shrink_vec, WasmCell, MAX_SDF_OPS, VERTEX_STRIDE,
};

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

gelatin_abi::wasm_no_std_runtime!();

/// prim, combine, pos (3), inverse rotation by rows (9), params (3), smoothK, round, mirrorMask, shell.
pub const OP_STRIDE: usize = 21;

const CUBE_EDGES: [[usize; 2]; 12] = [
    [0, 1], [2, 3], [4, 5], [6, 7], // 0..3: X
    [0, 2], [1, 3], [4, 6], [5, 7], // 4..7: Y
    [0, 4], [1, 5], [2, 6], [3, 7], // 8..11: Z
];

const CUBE_FACE_EDGES: [[usize; 4]; 6] = [
    [0, 5, 1, 4],   // z=0
    [2, 7, 3, 6],   // z=1
    [0, 9, 2, 8],   // y=0
    [1, 11, 3, 10], // y=1
    [4, 10, 6, 8],  // x=0
    [5, 11, 7, 9],  // x=1
];

const CUBE_FACE_CORNERS: [[usize; 4]; 6] = [
    [0, 1, 3, 2],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 3, 7, 5],
];

const CORNER_OFFSETS: [[f32; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];

struct SolidState {
    verts: Vec<f32>,
    indices: Vec<u32>,
    ops: Vec<f32>,
    thin_wall_median: f32,
}

impl SolidState {
    const fn new() -> Self {
        Self {
            verts: Vec::new(),
            indices: Vec::new(),
            ops: Vec::new(),
            thin_wall_median: f32::INFINITY,
        }
    }
}

static STATE: WasmCell<SolidState> = WasmCell::new(SolidState::new());

#[inline]
fn push_vert(
    verts: &mut Vec<f32>,
    p: [f32; 3],
    n: [f32; 3],
    uv: [f32; 2],
    attr: [f32; 4],
) -> u32 {
    let id = (verts.len() / VERTEX_STRIDE) as u32;
    verts.extend_from_slice(&[
        p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], attr[0], attr[1], attr[2], attr[3],
    ]);
    id
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = sqrt_f32((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
    if l > 1e-8 {
        let inv = 1.0 / l;
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[no_mangle]
pub extern "C" fn get_verts_ptr() -> *const f32 {
    unsafe { STATE.get_ref().verts.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_indices_ptr() -> *const u32 {
    unsafe { STATE.get_ref().indices.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_index_count() -> u32 {
    unsafe { STATE.get_ref().indices.len() as u32 }
}

/// Median detected thin-wall thickness (< cell), or `+inf` if no thin walls were detected.
#[no_mangle]
pub extern "C" fn get_thin_wall_median() -> f32 {
    unsafe { STATE.get_ref().thin_wall_median }
}

#[no_mangle]
pub extern "C" fn shrink_solid_arena() {
    unsafe {
        let st = STATE.get_mut();
        shrink_vec(&mut st.verts);
        shrink_vec(&mut st.indices);
        shrink_vec(&mut st.ops);
        st.thin_wall_median = f32::INFINITY;
    }
}

#[no_mangle]
pub extern "C" fn reserve_ops(len: usize) -> *mut f32 {
    unsafe {
        let st = STATE.get_mut();
        resize_staging_zeroed(&mut st.ops, len, MAX_SDF_OPS * OP_STRIDE, 0.0)
    }
}

#[inline(always)]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - abs_f32(a - b)).max(0.0) / k;
    a.min(b) - ((h * h) * k) * 0.25
}

#[inline(always)]
fn eval_prim(op: &[f32], p: [f32; 3]) -> f32 {
    let mirror_mask = op[19] as i32;
    let mx = if (mirror_mask & 1) != 0 { abs_f32(p[0]) } else { p[0] };
    let my = if (mirror_mask & 2) != 0 { abs_f32(p[1]) } else { p[1] };
    let mz = if (mirror_mask & 4) != 0 { abs_f32(p[2]) } else { p[2] };
    let dx = mx - op[2];
    let dy = my - op[3];
    let dz = mz - op[4];
    let qx = (op[5] * dx + op[6] * dy) + op[7] * dz;
    let qy = (op[8] * dx + op[9] * dy) + op[10] * dz;
    let qz = (op[11] * dx + op[12] * dy) + op[13] * dz;

    let a = op[14];
    let b = op[15];
    let c = op[16];

    let mut d = match op[0] as i32 {
        0 => sqrt_f32((qx * qx + qy * qy) + qz * qz) - a,
        1 => {
            let ex = abs_f32(qx) - a;
            let ey = abs_f32(qy) - b;
            let ez = abs_f32(qz) - c;
            let ox = ex.max(0.0);
            let oy = ey.max(0.0);
            let oz = ez.max(0.0);
            sqrt_f32((ox * ox + oy * oy) + oz * oz) + ex.max(ey).max(ez).min(0.0)
        }
        2 => {
            let er = sqrt_f32(qx * qx + qz * qz) - a;
            let ey = abs_f32(qy) - b;
            let or = er.max(0.0);
            let oy = ey.max(0.0);
            sqrt_f32(or * or + oy * oy) + er.max(ey).min(0.0)
        }
        3 => {
            let ring = sqrt_f32(qx * qx + qz * qz) - a;
            sqrt_f32(ring * ring + qy * qy) - b
        }
        4 => {
            let cy = qy - qy.clamp(-b, b);
            sqrt_f32((qx * qx + cy * cy) + qz * qz) - a
        }
        5 => {
            // ellipsoid [rx, ry, rz] (IQ bound-safe with origin guard)
            let px = qx / a;
            let py = qy / b;
            let pz = qz / c;
            let k0 = sqrt_f32((px * px + py * py) + pz * pz);
            let rx2 = px / a;
            let ry2 = py / b;
            let rz2 = pz / c;
            let k1 = sqrt_f32((rx2 * rx2 + ry2 * ry2) + rz2 * rz2);
            if k1 < 1e-8 {
                -(a.min(b.min(c)))
            } else {
                (k0 * (k0 - 1.0)) / k1
            }
        }
        6 => {
            // cappedCone [rBot, rTop, halfHeight] along +Y (IQ exact)
            let qr = sqrt_f32(qx * qx + qz * qz);
            let k1x = b;
            let k1y = c;
            let k2x = b - a;
            let k2y = 2.0 * c;
            let r_cap = if qy < 0.0 { a } else { b };
            let cax = qr - qr.min(r_cap);
            let cay = abs_f32(qy) - c;
            let k2_dot = k2x * k2x + k2y * k2y;
            let t = (((k1x - qr) * k2x + (k1y - qy) * k2y) / k2_dot).clamp(0.0, 1.0);
            let cbx = (qr - k1x) + k2x * t;
            let cby = (qy - k1y) + k2y * t;
            let ca2 = cax * cax + cay * cay;
            let cb2 = cbx * cbx + cby * cby;
            let dist = sqrt_f32(ca2.min(cb2));
            if cbx < 0.0 && cay < 0.0 { -dist } else { dist }
        }
        _ => {
            // 7: roundBox [halfWidth, halfHeight, halfDepth] + round
            let rr = op[18].min(a.min(b.min(c)));
            let bx = (a - rr).max(0.0);
            let by = (b - rr).max(0.0);
            let bz = (c - rr).max(0.0);
            let ex = abs_f32(qx) - bx;
            let ey = abs_f32(qy) - by;
            let ez = abs_f32(qz) - bz;
            let ox = ex.max(0.0);
            let oy = ey.max(0.0);
            let oz = ez.max(0.0);
            (sqrt_f32((ox * ox + oy * oy) + oz * oz) + ex.max(ey).max(ez).min(0.0)) - rr
        }
    };

    let shell = op[20];
    if shell > 0.0 {
        d = abs_f32(d) - shell;
    }
    d
}

fn eval_sdf(ops: &[f32], bounds_half: f32, p: [f32; 3]) -> f32 {
    let mut field = 0.0_f32;
    for (idx, op) in ops.chunks_exact(OP_STRIDE).enumerate() {
        let d = eval_prim(op, p);
        if idx == 0 {
            field = d;
            continue;
        }
        let k = op[17];
        field = match op[1] as i32 {
            0 => field.min(d),
            1 => field.max(-d),
            2 => field.max(d),
            3 => smin(field, d, k),
            4 => -smin(-field, d, k),
            _ => -smin(-field, -d, k),
        };
    }
    field.max(abs_f32(p[0]).max(abs_f32(p[1])).max(abs_f32(p[2])) - bounds_half)
}

/// Evaluate SDF simultaneously at 4 X-positions `[px0, px1, px2, px3]` sharing `(py, pz)` using SIMD128 `f32x4`.
/// Exact IEEE-754 f32 parity with scalar `eval_sdf`!
#[cfg(target_arch = "wasm32")]
#[inline]
unsafe fn eval_sdf_x4(ops: &[f32], bounds_half: f32, px: v128, py: f32, pz: f32) -> v128 {
    let v_zero = f32x4_splat(0.0);
    let v_qtr = f32x4_splat(0.25);
    let v_bh = f32x4_splat(bounds_half);
    let v_py = f32x4_splat(py);
    let v_pz = f32x4_splat(pz);

    let mut field = v_zero;
    for (idx, op) in ops.chunks_exact(OP_STRIDE).enumerate() {
        let mirror_mask = op[19] as i32;
        let mx = if (mirror_mask & 1) != 0 { f32x4_abs(px) } else { px };
        let my = if (mirror_mask & 2) != 0 { f32x4_abs(v_py) } else { v_py };
        let mz = if (mirror_mask & 4) != 0 { f32x4_abs(v_pz) } else { v_pz };
        let dx = f32x4_sub(mx, f32x4_splat(op[2]));
        let dy = f32x4_sub(my, f32x4_splat(op[3]));
        let dz = f32x4_sub(mz, f32x4_splat(op[4]));
        let qx = f32x4_add(
            f32x4_add(f32x4_mul(f32x4_splat(op[5]), dx), f32x4_mul(f32x4_splat(op[6]), dy)),
            f32x4_mul(f32x4_splat(op[7]), dz),
        );
        let qy = f32x4_add(
            f32x4_add(f32x4_mul(f32x4_splat(op[8]), dx), f32x4_mul(f32x4_splat(op[9]), dy)),
            f32x4_mul(f32x4_splat(op[10]), dz),
        );
        let qz = f32x4_add(
            f32x4_add(f32x4_mul(f32x4_splat(op[11]), dx), f32x4_mul(f32x4_splat(op[12]), dy)),
            f32x4_mul(f32x4_splat(op[13]), dz),
        );

        let va = f32x4_splat(op[14]);
        let vb = f32x4_splat(op[15]);
        let vc = f32x4_splat(op[16]);

        let mut d = match op[0] as i32 {
            0 => f32x4_sub(
                f32x4_sqrt(f32x4_add(
                    f32x4_add(f32x4_mul(qx, qx), f32x4_mul(qy, qy)),
                    f32x4_mul(qz, qz),
                )),
                va,
            ),
            1 => {
                let ex = f32x4_sub(f32x4_abs(qx), va);
                let ey = f32x4_sub(f32x4_abs(qy), vb);
                let ez = f32x4_sub(f32x4_abs(qz), vc);
                let ox = f32x4_max(ex, v_zero);
                let oy = f32x4_max(ey, v_zero);
                let oz = f32x4_max(ez, v_zero);
                let out_d = f32x4_sqrt(f32x4_add(
                    f32x4_add(f32x4_mul(ox, ox), f32x4_mul(oy, oy)),
                    f32x4_mul(oz, oz),
                ));
                let in_d = f32x4_min(f32x4_max(f32x4_max(ex, ey), ez), v_zero);
                f32x4_add(out_d, in_d)
            }
            2 => {
                let er = f32x4_sub(f32x4_sqrt(f32x4_add(f32x4_mul(qx, qx), f32x4_mul(qz, qz))), va);
                let ey = f32x4_sub(f32x4_abs(qy), vb);
                let or = f32x4_max(er, v_zero);
                let oy = f32x4_max(ey, v_zero);
                f32x4_add(
                    f32x4_sqrt(f32x4_add(f32x4_mul(or, or), f32x4_mul(oy, oy))),
                    f32x4_min(f32x4_max(er, ey), v_zero),
                )
            }
            3 => {
                let ring = f32x4_sub(f32x4_sqrt(f32x4_add(f32x4_mul(qx, qx), f32x4_mul(qz, qz))), va);
                f32x4_sub(f32x4_sqrt(f32x4_add(f32x4_mul(ring, ring), f32x4_mul(qy, qy))), vb)
            }
            4 => {
                let neg_b = f32x4_neg(vb);
                let cy = f32x4_sub(qy, f32x4_min(f32x4_max(qy, neg_b), vb));
                f32x4_sub(
                    f32x4_sqrt(f32x4_add(
                        f32x4_add(f32x4_mul(qx, qx), f32x4_mul(cy, cy)),
                        f32x4_mul(qz, qz),
                    )),
                    va,
                )
            }
            5 => {
                let v_eps = f32x4_splat(1e-8);
                let v_one = f32x4_splat(1.0);
                let p_x = f32x4_div(qx, va);
                let p_y = f32x4_div(qy, vb);
                let p_z = f32x4_div(qz, vc);
                let k0 = f32x4_sqrt(f32x4_add(
                    f32x4_add(f32x4_mul(p_x, p_x), f32x4_mul(p_y, p_y)),
                    f32x4_mul(p_z, p_z),
                ));
                let r_x = f32x4_div(p_x, va);
                let r_y = f32x4_div(p_y, vb);
                let r_z = f32x4_div(p_z, vc);
                let k1 = f32x4_sqrt(f32x4_add(
                    f32x4_add(f32x4_mul(r_x, r_x), f32x4_mul(r_y, r_y)),
                    f32x4_mul(r_z, r_z),
                ));
                let safe_k1 = f32x4_max(k1, v_eps);
                let d_eval = f32x4_div(f32x4_mul(k0, f32x4_sub(k0, v_one)), safe_k1);
                let d_org = f32x4_splat(-(op[14].min(op[15].min(op[16]))));
                v128_bitselect(d_org, d_eval, f32x4_lt(k1, v_eps))
            }
            6 => {
                let v_one = f32x4_splat(1.0);
                let qr = f32x4_sqrt(f32x4_add(f32x4_mul(qx, qx), f32x4_mul(qz, qz)));
                let k2x = f32x4_splat(op[15] - op[14]);
                let k2y = f32x4_splat(2.0 * op[16]);
                let k2_dot = f32x4_splat((op[15] - op[14]) * (op[15] - op[14]) + (2.0 * op[16]) * (2.0 * op[16]));
                let r_cap = v128_bitselect(va, vb, f32x4_lt(qy, v_zero));
                let cax = f32x4_sub(qr, f32x4_min(qr, r_cap));
                let cay = f32x4_sub(f32x4_abs(qy), vc);
                let t_num = f32x4_add(
                    f32x4_mul(f32x4_sub(vb, qr), k2x),
                    f32x4_mul(f32x4_sub(vc, qy), k2y),
                );
                let t = f32x4_min(f32x4_max(f32x4_div(t_num, k2_dot), v_zero), v_one);
                let cbx = f32x4_add(f32x4_sub(qr, vb), f32x4_mul(k2x, t));
                let cby = f32x4_add(f32x4_sub(qy, vc), f32x4_mul(k2y, t));
                let ca2 = f32x4_add(f32x4_mul(cax, cax), f32x4_mul(cay, cay));
                let cb2 = f32x4_add(f32x4_mul(cbx, cbx), f32x4_mul(cby, cby));
                let dist = f32x4_sqrt(f32x4_min(ca2, cb2));
                let inside = v128_and(f32x4_lt(cbx, v_zero), f32x4_lt(cay, v_zero));
                v128_bitselect(f32x4_neg(dist), dist, inside)
            }
            _ => {
                let rr_s = op[18].min(op[14].min(op[15].min(op[16])));
                let vrr = f32x4_splat(rr_s);
                let vbx = f32x4_splat((op[14] - rr_s).max(0.0));
                let vby = f32x4_splat((op[15] - rr_s).max(0.0));
                let vbz = f32x4_splat((op[16] - rr_s).max(0.0));
                let ex = f32x4_sub(f32x4_abs(qx), vbx);
                let ey = f32x4_sub(f32x4_abs(qy), vby);
                let ez = f32x4_sub(f32x4_abs(qz), vbz);
                let ox = f32x4_max(ex, v_zero);
                let oy = f32x4_max(ey, v_zero);
                let oz = f32x4_max(ez, v_zero);
                let out_d = f32x4_sqrt(f32x4_add(
                    f32x4_add(f32x4_mul(ox, ox), f32x4_mul(oy, oy)),
                    f32x4_mul(oz, oz),
                ));
                let in_d = f32x4_min(f32x4_max(f32x4_max(ex, ey), ez), v_zero);
                f32x4_sub(f32x4_add(out_d, in_d), vrr)
            }
        };

        let shell = op[20];
        if shell > 0.0 {
            d = f32x4_sub(f32x4_abs(d), f32x4_splat(shell));
        }

        if idx == 0 {
            field = d;
            continue;
        }
        let vk = f32x4_splat(op[17]);
        field = match op[1] as i32 {
            0 => f32x4_min(field, d),
            1 => f32x4_max(field, f32x4_neg(d)),
            2 => f32x4_max(field, d),
            3 => {
                let h = f32x4_div(f32x4_max(f32x4_sub(vk, f32x4_abs(f32x4_sub(field, d))), v_zero), vk);
                f32x4_sub(f32x4_min(field, d), f32x4_mul(f32x4_mul(f32x4_mul(h, h), vk), v_qtr))
            }
            4 => {
                let nf = f32x4_neg(field);
                let h = f32x4_div(f32x4_max(f32x4_sub(vk, f32x4_abs(f32x4_sub(nf, d))), v_zero), vk);
                f32x4_neg(f32x4_sub(f32x4_min(nf, d), f32x4_mul(f32x4_mul(f32x4_mul(h, h), vk), v_qtr)))
            }
            _ => {
                let nf = f32x4_neg(field);
                let nd = f32x4_neg(d);
                let h = f32x4_div(f32x4_max(f32x4_sub(vk, f32x4_abs(f32x4_sub(nf, nd))), v_zero), vk);
                f32x4_neg(f32x4_sub(f32x4_min(nf, nd), f32x4_mul(f32x4_mul(f32x4_mul(h, h), vk), v_qtr)))
            }
        };
    }

    let box_d = f32x4_sub(f32x4_max(f32x4_max(f32x4_abs(px), f32x4_abs(v_py)), f32x4_abs(v_pz)), v_bh);
    f32x4_max(field, box_d)
}

#[inline]
fn sdf_normal(ops: &[f32], bounds_half: f32, p: [f32; 3], eps: f32) -> [f32; 3] {
    let d0 = eval_sdf(ops, bounds_half, [p[0] + eps, p[1] - eps, p[2] - eps]);
    let d1 = eval_sdf(ops, bounds_half, [p[0] - eps, p[1] - eps, p[2] + eps]);
    let d2 = eval_sdf(ops, bounds_half, [p[0] - eps, p[1] + eps, p[2] - eps]);
    let d3 = eval_sdf(ops, bounds_half, [p[0] + eps, p[1] + eps, p[2] + eps]);
    norm3([
        ((d0 - d1) - d2) + d3,
        ((-d0 - d1) + d2) + d3,
        ((-d0 + d1) - d2) + d3,
    ])
}

/// Solve symmetric positive-definite 3x3 system `A * x = b` via exact cofactors.
#[inline]
fn solve_sym3(
    a00: f32,
    a01: f32,
    a02: f32,
    a11: f32,
    a12: f32,
    a22: f32,
    b0: f32,
    b1: f32,
    b2: f32,
) -> [f32; 3] {
    let c00 = a11 * a22 - a12 * a12;
    let c01 = a02 * a12 - a01 * a22;
    let c02 = a01 * a12 - a02 * a11;
    let c11 = a00 * a22 - a02 * a02;
    let c12 = a01 * a02 - a00 * a12;
    let c22 = a00 * a11 - a01 * a01;
    let det = (a00 * c00 + a01 * c01) + a02 * c02;
    if !det.is_finite() || abs_f32(det) <= 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let inv = 1.0 / det;
    let sx = ((c00 * b0 + c01 * b1) + c02 * b2) * inv;
    let sy = ((c01 * b0 + c11 * b1) + c12 * b2) * inv;
    let sz = ((c02 * b0 + c12 * b1) + c22 * b2) * inv;
    if sx.is_finite() && sy.is_finite() && sz.is_finite() {
        [sx, sy, sz]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// In-WASM `settle_normals` matching `src/geom/sdf-mesh.mjs` `settleNormals` in exact f32 math.
fn settle_normals_in_place(verts: &mut [f32], indices: &[u32]) {
    let v_count = verts.len() / VERTEX_STRIDE;
    let mut avg = vec![0.0_f32; v_count * 3];

    let mut t = 0usize;
    while t + 2 < indices.len() {
        let ia = indices[t] as usize;
        let ib = indices[t + 1] as usize;
        let ic = indices[t + 2] as usize;
        let va = ia * VERTEX_STRIDE;
        let vb = ib * VERTEX_STRIDE;
        let vc = ic * VERTEX_STRIDE;
        let ax = verts[va];
        let ay = verts[va + 1];
        let az = verts[va + 2];
        let ux = verts[vb] - ax;
        let uy = verts[vb + 1] - ay;
        let uz = verts[vb + 2] - az;
        let vx = verts[vc] - ax;
        let vy = verts[vc + 1] - ay;
        let vz = verts[vc + 2] - az;
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;

        let oa = ia * 3;
        let ob = ib * 3;
        let oc = ic * 3;
        avg[oa] += nx;
        avg[oa + 1] += ny;
        avg[oa + 2] += nz;
        avg[ob] += nx;
        avg[ob + 1] += ny;
        avg[ob + 2] += nz;
        avg[oc] += nx;
        avg[oc + 1] += ny;
        avg[oc + 2] += nz;
        t += 3;
    }

    for v in 0..v_count {
        let ao = v * 3;
        let an = norm3([avg[ao], avg[ao + 1], avg[ao + 2]]);
        let vo = v * VERTEX_STRIDE;
        let dot = (verts[vo + 3] * an[0] + verts[vo + 4] * an[1]) + verts[vo + 5] * an[2];
        if !(dot >= 0.6) {
            verts[vo + 3] = an[0];
            verts[vo + 4] = an[1];
            verts[vo + 5] = an[2];
        }
    }

    for _round in 0..12 {
        let mut moved = false;
        let mut ti = 0usize;
        while ti + 2 < indices.len() {
            let ia = indices[ti] as usize;
            let ib = indices[ti + 1] as usize;
            let ic = indices[ti + 2] as usize;
            let va = ia * VERTEX_STRIDE;
            let vb = ib * VERTEX_STRIDE;
            let vc = ic * VERTEX_STRIDE;
            let ux = verts[vb] - verts[va];
            let uy = verts[vb + 1] - verts[va + 1];
            let uz = verts[vb + 2] - verts[va + 2];
            let vx = verts[vc] - verts[va];
            let vy = verts[vc + 1] - verts[va + 1];
            let vz = verts[vc + 2] - verts[va + 2];
            let fx = uy * vz - uz * vy;
            let fy = uz * vx - ux * vz;
            let fz = ux * vy - uy * vx;
            let fl = sqrt_f32((fx * fx + fy * fy) + fz * fz);
            if fl > 0.0 {
                let inv = 1.0 / fl;
                let fnx = fx * inv;
                let fny = fy * inv;
                let fnz = fz * inv;
                for &vo in &[va, vb, vc] {
                    let d = (verts[vo + 3] * fnx + verts[vo + 4] * fny) + verts[vo + 5] * fnz;
                    if d <= 0.01 {
                        let k = 0.05 - d;
                        let nn = norm3([
                            verts[vo + 3] + fnx * k,
                            verts[vo + 4] + fny * k,
                            verts[vo + 5] + fnz * k,
                        ]);
                        verts[vo + 3] = nn[0];
                        verts[vo + 4] = nn[1];
                        verts[vo + 5] = nn[2];
                        moved = true;
                    }
                }
            }
            ti += 3;
        }
        if !moved {
            break;
        }
    }
}

/// In-WASM thin-wall check matching `thinWallAt` from `src/geom/sdf-mesh.mjs`.
#[inline]
fn thin_wall_at(ops: &[f32], bounds_half: f32, cell: f32, p: [f32; 3], n: [f32; 3]) -> f32 {
    let px = p[0] - n[0] * cell;
    let py = p[1] - n[1] * cell;
    let pz = p[2] - n[2] * cell;
    let beyond = eval_sdf(ops, bounds_half, [px, py, pz]);
    if !(beyond > 0.0) {
        return f32::INFINITY;
    }
    let h = cell * 0.05;
    let gx = eval_sdf(ops, bounds_half, [px + h, py, pz])
        - eval_sdf(ops, bounds_half, [px - h, py, pz]);
    let gy = eval_sdf(ops, bounds_half, [px, py + h, pz])
        - eval_sdf(ops, bounds_half, [px, py - h, pz]);
    let gz = eval_sdf(ops, bounds_half, [px, py, pz + h])
        - eval_sdf(ops, bounds_half, [px, py, pz - h]);
    let len = sqrt_f32((gx * gx + gy * gy) + gz * gz);
    if !(len > 0.0) || ((gx * n[0] + gy * n[1]) + gz * n[2]) > (-0.9 * len) {
        return f32::INFINITY;
    }
    (cell - ((beyond * (2.0 * h)) / len)).max(0.0)
}

#[inline]
fn find_root(parent: &mut [u8; 12], mut a: usize) -> usize {
    let mut r = a;
    while parent[r] as usize != r {
        r = parent[r] as usize;
    }
    while parent[a] as usize != r {
        let p = parent[a] as usize;
        parent[a] = r as u8;
        a = p;
    }
    r
}

#[inline]
fn unite(parent: &mut [u8; 12], a: usize, b: usize) {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra != rb {
        parent[rb] = ra as u8;
    }
}

/// Evaluate staged SDF CSG ops with `8^3` coarse Lipschitz brick culling + SIMD128 `eval_sdf_x4` +
/// Manifold Dual Contouring (per-cell connected components + regularized 3x3 QEF sharp-feature
/// placement) + in-WASM `settle_normals` + in-WASM `thin_wall_at`.
/// Returns vertex count (`0` on failure or empty surface).
#[no_mangle]
pub extern "C" fn sdf_grid_mesh(res: usize, bounds_half: f32, op_count: usize) -> u32 {
    if !(4..=192).contains(&res)
        || !is_finite_pos(bounds_half)
        || !(1..=MAX_SDF_OPS).contains(&op_count)
    {
        return 0;
    }

    let ops_copy: Vec<f32> = unsafe {
        let st = STATE.get_ref();
        match st.ops.get(..op_count * OP_STRIDE) {
            Some(ops) if ops.iter().all(|v| v.is_finite()) => ops.to_vec(),
            _ => Vec::new(),
        }
    };
    if ops_copy.is_empty() {
        return 0;
    }

    let n = res + 1;
    let nn = n * n;
    let total = n * nn;
    let step = (2.0 * bounds_half) / (res as f32);
    let inv_span = 0.5 / bounds_half;
    let tiny = step * 1e-5;

    // 1. 8^3 coarse Lipschitz brick culling: skip evaluating interior/exterior empty bricks!
    const BRICK: usize = 8;
    let bx_cnt = (res + BRICK - 1) / BRICK;
    let by_cnt = bx_cnt;
    let bz_cnt = bx_cnt;
    let mut brick_active = vec![0u8; bx_cnt * by_cnt * bz_cnt];
    let mut field = vec![tiny; total];
    let mut sampled = vec![0u8; total];

    for bz in 0..bz_cnt {
        let z0 = bz * BRICK;
        let z1 = (z0 + BRICK).min(res);
        let cz = ((z0 + z1) as f32) * 0.5 * step - bounds_half;
        let hz = ((z1 - z0) as f32) * 0.5 * step;
        for by in 0..by_cnt {
            let y0 = by * BRICK;
            let y1 = (y0 + BRICK).min(res);
            let cy = ((y0 + y1) as f32) * 0.5 * step - bounds_half;
            let hy = ((y1 - y0) as f32) * 0.5 * step;
            for bx in 0..bx_cnt {
                let x0 = bx * BRICK;
                let x1 = (x0 + BRICK).min(res);
                let cx = ((x0 + x1) as f32) * 0.5 * step - bounds_half;
                let hx = ((x1 - x0) as f32) * 0.5 * step;
                let half_diag = sqrt_f32((hx * hx + hy * hy) + hz * hz);
                let d_center = eval_sdf(&ops_copy, bounds_half, [cx, cy, cz]);
                let margin_cull = half_diag * 1.12 + step * 1.5;
                if abs_f32(d_center) > margin_cull {
                    continue;
                }
                brick_active[(bz * by_cnt + by) * bx_cnt + bx] = 1;

                // Sample corners of this active brick using SIMD128 4-wide X evaluation!
                for z in z0..=z1 {
                    let wz = (z as f32) * step - bounds_half;
                    let on_z = z == 0 || z == res;
                    let z_off = z * nn;
                    for y in y0..=y1 {
                        let wy = (y as f32) * step - bounds_half;
                        let on_yz = on_z || y == 0 || y == res;
                        let yz_off = z_off + y * n;
                        let mut x = x0;
                        #[cfg(target_arch = "wasm32")]
                        unsafe {
                            while x + 4 <= x1 + 1 {
                                let base_i = yz_off + x;
                                if sampled[base_i] != 0
                                    && sampled[base_i + 1] != 0
                                    && sampled[base_i + 2] != 0
                                    && sampled[base_i + 3] != 0
                                {
                                    x += 4;
                                    continue;
                                }
                                let px = f32x4(
                                    (x as f32) * step - bounds_half,
                                    ((x + 1) as f32) * step - bounds_half,
                                    ((x + 2) as f32) * step - bounds_half,
                                    ((x + 3) as f32) * step - bounds_half,
                                );
                                let dv = eval_sdf_x4(&ops_copy, bounds_half, px, wy, wz);
                                let vals = [
                                    f32x4_extract_lane::<0>(dv),
                                    f32x4_extract_lane::<1>(dv),
                                    f32x4_extract_lane::<2>(dv),
                                    f32x4_extract_lane::<3>(dv),
                                ];
                                for k in 0..4 {
                                    let xi = x + k;
                                    let idx = yz_off + xi;
                                    if sampled[idx] == 0 {
                                        let d = vals[k];
                                        let on_edge = on_yz || xi == 0 || xi == res;
                                        field[idx] = if d == 0.0 || (on_edge && d < tiny) {
                                            tiny
                                        } else {
                                            d
                                        };
                                        sampled[idx] = 1;
                                    }
                                }
                                x += 4;
                            }
                        }
                        while x <= x1 {
                            let idx = yz_off + x;
                            if sampled[idx] == 0 {
                                let wx = (x as f32) * step - bounds_half;
                                let d = eval_sdf(&ops_copy, bounds_half, [wx, wy, wz]);
                                let on_edge = on_yz || x == 0 || x == res;
                                field[idx] = if d == 0.0 || (on_edge && d < tiny) {
                                    tiny
                                } else {
                                    d
                                };
                                sampled[idx] = 1;
                            }
                            x += 1;
                        }
                    }
                }
            }
        }
    }

    // 2. Manifold Dual Contouring: per-cell connected-component splitting + QEF sharp placement.
    let c_stride_y = res;
    let c_stride_z = res * res;
    let mut cell_vert = vec![-1_i32; res * res * res];
    let mut multi_cell_verts: Vec<[i32; 12]> = Vec::new();
    let mut verts: Vec<f32> = Vec::with_capacity(4096 * VERTEX_STRIDE);

    let grad_eps = step * 0.15;
    let lap_h = step * 0.35;
    let inv_lap_h2 = 1.0 / (lap_h * lap_h);
    let ao_step = bounds_half * 0.12;
    let thick_probe = bounds_half * 0.25;
    let margin = step * 0.02;
    let inner = step - margin;

    for bz in 0..bz_cnt {
        let z0_b = bz * BRICK;
        let z1_b = (z0_b + BRICK).min(res);
        for by in 0..by_cnt {
            let y0_b = by * BRICK;
            let y1_b = (y0_b + BRICK).min(res);
            for bx in 0..bx_cnt {
                if brick_active[(bz * by_cnt + by) * bx_cnt + bx] == 0 {
                    continue;
                }
                let x0_b = bx * BRICK;
                let x1_b = (x0_b + BRICK).min(res);

                for cz in z0_b..z1_b {
                    let wz0 = (cz as f32) * step - bounds_half;
                    for cy in y0_b..y1_b {
                        let wy0 = (cy as f32) * step - bounds_half;
                        for cx in x0_b..x1_b {
                            let g = cx + cy * n + cz * nn;
                            let fc = [
                                field[g],
                                field[g + 1],
                                field[g + n],
                                field[g + n + 1],
                                field[g + nn],
                                field[g + nn + 1],
                                field[g + nn + n],
                                field[g + nn + n + 1],
                            ];
                            let mut mask = 0u8;
                            for b in 0..8 {
                                if fc[b] < 0.0 {
                                    mask |= 1 << b;
                                }
                            }
                            if mask == 0 || mask == 255 {
                                continue;
                            }

                            let wx0 = (cx as f32) * step - bounds_half;

                            let mut active_edges = [0u8; 12];
                            let mut parent = [0u8; 12];
                            for e in 0..12 {
                                let a = CUBE_EDGES[e][0];
                                let b = CUBE_EDGES[e][1];
                                active_edges[e] = if (fc[a] < 0.0) != (fc[b] < 0.0) { 1 } else { 0 };
                                parent[e] = e as u8;
                            }

                            for face in 0..6 {
                                let fe = CUBE_FACE_EDGES[face];
                                let mut act = [0usize; 4];
                                let mut ac = 0usize;
                                for k in 0..4 {
                                    if active_edges[fe[k]] != 0 {
                                        act[ac] = k;
                                        ac += 1;
                                    }
                                }
                                if ac == 2 {
                                    unite(&mut parent, fe[act[0]], fe[act[1]]);
                                } else if ac == 4 {
                                    let f_corners = CUBE_FACE_CORNERS[face];
                                    if fc[f_corners[0]] < 0.0 {
                                        unite(&mut parent, fe[3], fe[0]);
                                        unite(&mut parent, fe[1], fe[2]);
                                    } else {
                                        unite(&mut parent, fe[0], fe[1]);
                                        unite(&mut parent, fe[2], fe[3]);
                                    }
                                }
                            }

                            let mut comp_roots = [0usize; 4];
                            let mut comp_cnt = 0usize;
                            let mut edge_comp = [-1_i8; 12];
                            for e in 0..12 {
                                if active_edges[e] == 0 {
                                    continue;
                                }
                                let r = find_root(&mut parent, e);
                                let mut cid = None;
                                for j in 0..comp_cnt {
                                    if comp_roots[j] == r {
                                        cid = Some(j);
                                        break;
                                    }
                                }
                                let id = match cid {
                                    Some(j) => j,
                                    None => {
                                        let j = comp_cnt;
                                        comp_roots[j] = r;
                                        comp_cnt += 1;
                                        j
                                    }
                                };
                                edge_comp[e] = id as i8;
                            }

                            let mut comp_vids = [-1_i32; 4];
                            for ci in 0..comp_cnt {
                                // Collect zero-crossing points & normals for Dual Contouring QEF
                                let mut pts = [[0.0_f32; 3]; 12];
                                let mut nrms = [[0.0_f32; 3]; 12];
                                let mut cnt = 0usize;
                                let mut mx = 0.0_f32;
                                let mut my = 0.0_f32;
                                let mut mz = 0.0_f32;

                                for e in 0..12 {
                                    if edge_comp[e] != ci as i8 {
                                        continue;
                                    }
                                    let a = CUBE_EDGES[e][0];
                                    let b = CUBE_EDGES[e][1];
                                    let denom = fc[a] - fc[b];
                                    let t = if abs_f32(denom) > 1e-12 {
                                        (fc[a] / denom).clamp(0.0, 1.0)
                                    } else {
                                        0.5
                                    };
                                    let oa = CORNER_OFFSETS[a];
                                    let ob = CORNER_OFFSETS[b];
                                    let px = wx0 + (oa[0] + (ob[0] - oa[0]) * t) * step;
                                    let py = wy0 + (oa[1] + (ob[1] - oa[1]) * t) * step;
                                    let pz = wz0 + (oa[2] + (ob[2] - oa[2]) * t) * step;
                                    let en = sdf_normal(&ops_copy, bounds_half, [px, py, pz], grad_eps);
                                    pts[cnt] = [px, py, pz];
                                    nrms[cnt] = en;
                                    mx += px;
                                    my += py;
                                    mz += pz;
                                    cnt += 1;
                                }

                                let inv_c = if cnt > 0 { 1.0 / (cnt as f32) } else { 0.5 };
                                mx *= inv_c;
                                my *= inv_c;
                                mz *= inv_c;

                                // Regularized 3x3 QEF around mass point (preserves crisp 90 deg CSG edges!)
                                let reg = 0.08 * (cnt as f32);
                                let mut a00 = reg;
                                let mut a01 = 0.0_f32;
                                let mut a02 = 0.0_f32;
                                let mut a11 = reg;
                                let mut a12 = 0.0_f32;
                                let mut a22 = reg;
                                let mut b0 = 0.0_f32;
                                let mut b1 = 0.0_f32;
                                let mut b2 = 0.0_f32;
                                let mut min_ndot = 1.0_f32;

                                for k in 0..cnt {
                                    let nk = nrms[k];
                                    let dx = pts[k][0] - mx;
                                    let dy = pts[k][1] - my;
                                    let dz = pts[k][2] - mz;
                                    let rhs = (nk[0] * dx + nk[1] * dy) + nk[2] * dz;
                                    a00 += nk[0] * nk[0];
                                    a01 += nk[0] * nk[1];
                                    a02 += nk[0] * nk[2];
                                    a11 += nk[1] * nk[1];
                                    a12 += nk[1] * nk[2];
                                    a22 += nk[2] * nk[2];
                                    b0 += nk[0] * rhs;
                                    b1 += nk[1] * rhs;
                                    b2 += nk[2] * rhs;
                                    if k > 0 {
                                        let d = (nk[0] * nrms[0][0] + nk[1] * nrms[0][1]) + nk[2] * nrms[0][2];
                                        if d < min_ndot {
                                            min_ndot = d;
                                        }
                                    }
                                }

                                let sol = solve_sym3(a00, a01, a02, a11, a12, a22, b0, b1, b2);
                                let mut p = [
                                    (mx + sol[0]).clamp(wx0 + margin, wx0 + inner),
                                    (my + sol[1]).clamp(wy0 + margin, wy0 + inner),
                                    (mz + sol[2]).clamp(wz0 + margin, wz0 + inner),
                                ];

                                // On smooth cells, 1 Newton projection step snaps tightly to SDF=0;
                                // on sharp features (min_ndot <= 0.85), preserve the exact QEF corner!
                                if comp_cnt == 1 && min_ndot > 0.85 {
                                    let d = eval_sdf(&ops_copy, bounds_half, p);
                                    let gn = sdf_normal(&ops_copy, bounds_half, p, grad_eps);
                                    p[0] = (p[0] - d * gn[0]).clamp(wx0 + margin, wx0 + inner);
                                    p[1] = (p[1] - d * gn[1]).clamp(wy0 + margin, wy0 + inner);
                                    p[2] = (p[2] - d * gn[2]).clamp(wz0 + margin, wz0 + inner);
                                }

                                let nrm = sdf_normal(&ops_copy, bounds_half, p, grad_eps);

                                // Mean curvature via 7-tap Laplacian
                                let f0 = eval_sdf(&ops_copy, bounds_half, p);
                                let mut lap = eval_sdf(&ops_copy, bounds_half, [p[0] + lap_h, p[1], p[2]])
                                    + eval_sdf(&ops_copy, bounds_half, [p[0] - lap_h, p[1], p[2]]);
                                lap += eval_sdf(&ops_copy, bounds_half, [p[0], p[1] + lap_h, p[2]]);
                                lap += eval_sdf(&ops_copy, bounds_half, [p[0], p[1] - lap_h, p[2]]);
                                lap += eval_sdf(&ops_copy, bounds_half, [p[0], p[1], p[2] + lap_h]);
                                lap += eval_sdf(&ops_copy, bounds_half, [p[0], p[1], p[2] - lap_h]);
                                lap = (lap - 6.0 * f0) * inv_lap_h2;
                                let raw_curv = (0.5 * lap) * (bounds_half * 0.35);
                                let curv = (raw_curv / (1.0 + abs_f32(raw_curv) * 0.5)).clamp(0.0, 1.0);

                                // 6-tap SDF AO
                                let mut occ = 0.0_f32;
                                let mut weight = 1.0_f32;
                                for tap in 1..=6 {
                                    let dist = ao_step * (tap as f32);
                                    let sd = eval_sdf(
                                        &ops_copy,
                                        bounds_half,
                                        [p[0] + nrm[0] * dist, p[1] + nrm[1] * dist, p[2] + nrm[2] * dist],
                                    );
                                    occ += ((dist - sd).max(0.0) / dist) * weight;
                                    weight *= 0.65;
                                }
                                let cavity_ao = (1.0 - occ * 0.55).clamp(0.05, 1.0);

                                // Thickness probe along -normal
                                let inner_d = eval_sdf(
                                    &ops_copy,
                                    bounds_half,
                                    [
                                        p[0] - nrm[0] * thick_probe,
                                        p[1] - nrm[1] * thick_probe,
                                        p[2] - nrm[2] * thick_probe,
                                    ],
                                );
                                let thickness = (-inner_d / thick_probe).clamp(0.05, 1.0);

                                let ax = abs_f32(nrm[0]);
                                let ay = abs_f32(nrm[1]);
                                let az = abs_f32(nrm[2]);
                                let uv = if ax >= ay && ax >= az {
                                    [p[2] * inv_span + 0.5, p[1] * inv_span + 0.5]
                                } else if ay >= ax && ay >= az {
                                    [p[0] * inv_span + 0.5, p[2] * inv_span + 0.5]
                                } else {
                                    [p[0] * inv_span + 0.5, p[1] * inv_span + 0.5]
                                };

                                comp_vids[ci] = push_vert(
                                    &mut verts,
                                    p,
                                    nrm,
                                    uv,
                                    [curv, cavity_ao, 0.0, thickness],
                                ) as i32;
                            }

                            let cidx = cz * c_stride_z + cy * c_stride_y + cx;
                            if comp_cnt == 1 {
                                cell_vert[cidx] = comp_vids[0];
                            } else {
                                let mut map12 = [-1_i32; 12];
                                for e in 0..12 {
                                    if edge_comp[e] >= 0 {
                                        map12[e] = comp_vids[edge_comp[e] as usize];
                                    }
                                }
                                let m_idx = multi_cell_verts.len() as i32;
                                multi_cell_verts.push(map12);
                                cell_vert[cidx] = -(m_idx + 2);
                            }
                        }
                    }
                }
            }
        }
    }

    let get_vert = |cx: usize, cy: usize, cz: usize, local_edge: usize| -> i32 {
        let code = cell_vert[cz * c_stride_z + cy * c_stride_y + cx];
        if code >= 0 {
            code
        } else if code == -1 {
            -1
        } else {
            multi_cell_verts[(-(code + 2)) as usize][local_edge]
        }
    };

    let mut indices: Vec<u32> = Vec::with_capacity(verts.len() / 2);
    let mut emit_quad = |a: i32, b: i32, c: i32, d: i32| {
        if a < 0 || b < 0 || c < 0 || d < 0 {
            return;
        }
        let (au, bu, cu, du) = (a as usize, b as usize, c as usize, d as usize);
        let oa = au * VERTEX_STRIDE;
        let ob = bu * VERTEX_STRIDE;
        let oc = cu * VERTEX_STRIDE;
        let od = du * VERTEX_STRIDE;
        let dx_ac = verts[oa] - verts[oc];
        let dy_ac = verts[oa + 1] - verts[oc + 1];
        let dz_ac = verts[oa + 2] - verts[oc + 2];
        let d_ac = (dx_ac * dx_ac + dy_ac * dy_ac) + dz_ac * dz_ac;
        let dx_bd = verts[ob] - verts[od];
        let dy_bd = verts[ob + 1] - verts[od + 1];
        let dz_bd = verts[ob + 2] - verts[od + 2];
        let d_bd = (dx_bd * dx_bd + dy_bd * dy_bd) + dz_bd * dz_bd;
        if d_ac <= d_bd {
            indices.extend_from_slice(&[a as u32, b as u32, c as u32, a as u32, c as u32, d as u32]);
        } else {
            indices.extend_from_slice(&[a as u32, b as u32, d as u32, b as u32, c as u32, d as u32]);
        }
    };

    // 3. Emit manifold dual quads on interior sign-changing grid edges
    for iz in 1..res {
        for iy in 1..res {
            for ix in 0..res {
                let g0 = iz * nn + iy * n + ix;
                if sampled[g0] == 0 || sampled[g0 + 1] == 0 {
                    continue;
                }
                let v0 = field[g0];
                let v1 = field[g0 + 1];
                if (v0 < 0.0) == (v1 < 0.0) {
                    continue;
                }
                let c00 = get_vert(ix, iy - 1, iz - 1, 3);
                let c10 = get_vert(ix, iy, iz - 1, 2);
                let c11 = get_vert(ix, iy, iz, 0);
                let c01 = get_vert(ix, iy - 1, iz, 1);
                if v0 < 0.0 {
                    emit_quad(c00, c10, c11, c01);
                } else {
                    emit_quad(c00, c01, c11, c10);
                }
            }
        }
    }

    for iz in 1..res {
        for iy in 0..res {
            for ix in 1..res {
                let g0 = iz * nn + iy * n + ix;
                if sampled[g0] == 0 || sampled[g0 + n] == 0 {
                    continue;
                }
                let v0 = field[g0];
                let v1 = field[g0 + n];
                if (v0 < 0.0) == (v1 < 0.0) {
                    continue;
                }
                let c00 = get_vert(ix - 1, iy, iz - 1, 7);
                let c01 = get_vert(ix - 1, iy, iz, 5);
                let c11 = get_vert(ix, iy, iz, 4);
                let c10 = get_vert(ix, iy, iz - 1, 6);
                if v0 < 0.0 {
                    emit_quad(c00, c01, c11, c10);
                } else {
                    emit_quad(c00, c10, c11, c01);
                }
            }
        }
    }

    for iz in 0..res {
        for iy in 1..res {
            for ix in 1..res {
                let g0 = iz * nn + iy * n + ix;
                if sampled[g0] == 0 || sampled[g0 + nn] == 0 {
                    continue;
                }
                let v0 = field[g0];
                let v1 = field[g0 + nn];
                if (v0 < 0.0) == (v1 < 0.0) {
                    continue;
                }
                let c00 = get_vert(ix - 1, iy - 1, iz, 11);
                let c10 = get_vert(ix, iy - 1, iz, 10);
                let c11 = get_vert(ix, iy, iz, 8);
                let c01 = get_vert(ix - 1, iy, iz, 9);
                if v0 < 0.0 {
                    emit_quad(c00, c10, c11, c01);
                } else {
                    emit_quad(c00, c01, c11, c10);
                }
            }
        }
    }

    if indices.is_empty() {
        return 0;
    }

    // 4. In-WASM `settle_normals` (zero JS post-pass needed!)
    settle_normals_in_place(&mut verts, &indices);

    // 5. In-WASM `thin_wall_at` check (eliminates per-vertex JS SDF loop!)
    let v_count = verts.len() / VERTEX_STRIDE;
    let mut thin_walls: Vec<f32> = Vec::new();
    for v in 0..v_count {
        let vo = v * VERTEX_STRIDE;
        let tw = thin_wall_at(
            &ops_copy,
            bounds_half,
            step,
            [verts[vo], verts[vo + 1], verts[vo + 2]],
            [verts[vo + 3], verts[vo + 4], verts[vo + 5]],
        );
        if tw.is_finite() {
            thin_walls.push(tw);
        }
    }
    let thin_median = if thin_walls.is_empty() {
        f32::INFINITY
    } else {
        // Compact in-place heapsort (avoids core driftsort bloat in wasm32 cdylib)
        let n_tw = thin_walls.len();
        let sift = |arr: &mut [f32], mut root: usize, end: usize| loop {
            let child = root * 2 + 1;
            if child >= end {
                break;
            }
            let mut sw = root;
            if arr[sw] < arr[child] {
                sw = child;
            }
            if child + 1 < end && arr[sw] < arr[child + 1] {
                sw = child + 1;
            }
            if sw == root {
                break;
            }
            arr.swap(root, sw);
            root = sw;
        };
        let mut s_i = n_tw / 2;
        while s_i > 0 {
            s_i -= 1;
            sift(&mut thin_walls, s_i, n_tw);
        }
        let mut e_i = n_tw;
        while e_i > 1 {
            e_i -= 1;
            thin_walls.swap(0, e_i);
            sift(&mut thin_walls, 0, e_i);
        }
        thin_walls[n_tw >> 1]
    };

    unsafe {
        let st = STATE.get_mut();
        st.verts = verts;
        st.indices = indices;
        st.thin_wall_median = thin_median;
    }
    v_count as u32
}
