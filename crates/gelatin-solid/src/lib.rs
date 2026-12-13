//! Gelatin 4 deterministic SDF CSG evaluator + Surface Nets extractor with analytical SDF gradient
//! normals, Laplacian mean curvature, and 6-tap SDF ambient occlusion.
//!
//! src/geom/sdf-ops.mjs packs the ops and src/wasm/index.mjs holds the JavaScript fallback. Both do
//! the same f32 arithmetic and must stay in step.
//!
//! Output vertex layout (12 f32s = 48 bytes per vertex):
//!   [pos.x, pos.y, pos.z, norm.x, norm.y, norm.z, uv.u, uv.v, curvature, cavityAO, wind, thickness]

use gelatin_abi::{is_finite_pos, resize_staging_zeroed, MAX_SDF_OPS, VERTEX_STRIDE};
use std::cell::RefCell;

gelatin_abi::export_abi_version!();

/// prim, combine, pos (3), inverse rotation by rows (9), params (3), smooth k.
pub const OP_STRIDE: usize = 18;

#[derive(Default)]
struct SolidState {
    verts: Vec<f32>,
    indices: Vec<u32>,
    ops: Vec<f32>,
}

thread_local! {
    static STATE: RefCell<SolidState> = RefCell::new(SolidState::default());
}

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
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-8 {
        let inv = 1.0 / l;
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Pointer to packed vertex float buffer (12 floats per vertex).
#[no_mangle]
pub extern "C" fn get_verts_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().verts.as_ptr())
}

/// Pointer to packed u32 triangle index buffer.
#[no_mangle]
pub extern "C" fn get_indices_ptr() -> *const u32 {
    STATE.with(|s| s.borrow().indices.as_ptr())
}

/// Number of u32 triangle indices produced by the last mesh call.
#[no_mangle]
pub extern "C" fn get_index_count() -> u32 {
    STATE.with(|s| s.borrow().indices.len() as u32)
}

/// Reserve flat f32 buffer for SDF CSG operations (`op_count * OP_STRIDE` floats).
#[no_mangle]
pub extern "C" fn reserve_ops(len: usize) -> *mut f32 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        resize_staging_zeroed(&mut st.ops, len, MAX_SDF_OPS * OP_STRIDE, 0.0)
    })
}

#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn eval_prim(op: &[f32], p: [f32; 3]) -> f32 {
    let (dx, dy, dz) = (p[0] - op[2], p[1] - op[3], p[2] - op[4]);
    let qx = op[5] * dx + op[6] * dy + op[7] * dz;
    let qy = op[8] * dx + op[9] * dy + op[10] * dz;
    let qz = op[11] * dx + op[12] * dy + op[13] * dz;
    let (a, b, c) = (op[14], op[15], op[16]);

    match op[0] as i32 {
        // Sphere: radius
        0 => (qx * qx + qy * qy + qz * qz).sqrt() - a,
        // Box: half extents
        1 => {
            let (ex, ey, ez) = (qx.abs() - a, qy.abs() - b, qz.abs() - c);
            let (ox, oy, oz) = (ex.max(0.0), ey.max(0.0), ez.max(0.0));
            (ox * ox + oy * oy + oz * oz).sqrt() + ex.max(ey).max(ez).min(0.0)
        }
        // Cylinder along Y: radius, half height
        2 => {
            let (er, ey) = ((qx * qx + qz * qz).sqrt() - a, qy.abs() - b);
            let (or, oy) = (er.max(0.0), ey.max(0.0));
            (or * or + oy * oy).sqrt() + er.max(ey).min(0.0)
        }
        // Torus around Y: ring radius, tube radius
        3 => {
            let ring = (qx * qx + qz * qz).sqrt() - a;
            (ring * ring + qy * qy).sqrt() - b
        }
        // Capsule along Y: radius, half height
        _ => {
            let cy = qy - qy.clamp(-b, b);
            (qx * qx + cy * cy + qz * qz).sqrt() - a
        }
    }
}

/// Distance to the combined shapes, cut off by the sampled cube so the mesh always closes.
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
    field.max(p[0].abs().max(p[1].abs()).max(p[2].abs()) - bounds_half)
}

#[inline]
fn sdf_normal(ops: &[f32], bounds_half: f32, p: [f32; 3], eps: f32) -> [f32; 3] {
    // 4-tap tetrahedron gradient (exact for smooth SDFs, 33% fewer taps than 6-tap).
    let d0 = eval_sdf(ops, bounds_half, [p[0] + eps, p[1] - eps, p[2] - eps]);
    let d1 = eval_sdf(ops, bounds_half, [p[0] - eps, p[1] - eps, p[2] + eps]);
    let d2 = eval_sdf(ops, bounds_half, [p[0] - eps, p[1] + eps, p[2] - eps]);
    let d3 = eval_sdf(ops, bounds_half, [p[0] + eps, p[1] + eps, p[2] + eps]);
    norm3([d0 - d1 - d2 + d3, -d0 - d1 + d2 + d3, -d0 + d1 - d2 + d3])
}

/// Evaluate the staged SDF CSG ops on a `(res+1)^3` grid over `[-bounds_half, +bounds_half]^3`,
/// extract a clean manifold surface via projected Surface Nets, compute analytical SDF gradient
/// normals, Laplacian mean curvature, and 6-tap SDF ambient occlusion into `cavityAO`.
/// Returns vertex count (`0` on failure or empty surface).
#[no_mangle]
pub extern "C" fn sdf_grid_mesh(res: usize, bounds_half: f32, op_count: usize) -> u32 {
    if !(4..=96).contains(&res)
        || !is_finite_pos(bounds_half)
        || !(1..=MAX_SDF_OPS).contains(&op_count)
    {
        return 0;
    }

    let ops_copy: Vec<f32> = STATE.with(|s| {
        let st = s.borrow();
        match st.ops.get(..op_count * OP_STRIDE) {
            Some(ops) if ops.iter().all(|v| v.is_finite()) => ops.to_vec(),
            _ => Vec::new(),
        }
    });
    if ops_copy.is_empty() {
        return 0;
    }

    let n = res + 1;
    let nn = n * n;
    let total = n * nn;
    let step = (2.0 * bounds_half) / (res as f32);
    let inv_span = 0.5 / bounds_half;
    let stride = [1usize, n, nn];

    // 1. Sample SDF on grid vertices.
    let tiny = step * 1e-5;
    let mut field = vec![0.0_f32; total];
    for z in 0..n {
        let wz = (z as f32) * step - bounds_half;
        let z_off = z * nn;
        for y in 0..n {
            let wy = (y as f32) * step - bounds_half;
            let yz_off = z_off + y * n;
            for x in 0..n {
                let wx = (x as f32) * step - bounds_half;
                let d = eval_sdf(&ops_copy, bounds_half, [wx, wy, wz]);
                // Outside on the cube's own faces whatever the rounding says, and never exactly zero.
                let on_edge = [x, y, z].iter().any(|&i| i == 0 || i == res);
                field[yz_off + x] = if d == 0.0 || (on_edge && d < tiny) { tiny } else { d };
            }
        }
    }

    // 2. Dual Surface Nets vertex placement + Newton-Raphson SDF projection + shading attrs.
    let mut ids = vec![u32::MAX; total];
    let mut verts: Vec<f32> = Vec::with_capacity(4096 * VERTEX_STRIDE);
    let mut indices: Vec<u32> = Vec::with_capacity(12288);

    let grad_eps = step * 0.15;
    let lap_h = step * 0.35;
    let inv_lap_h2 = 1.0 / (lap_h * lap_h);
    let ao_step = bounds_half * 0.12;
    let thick_probe = bounds_half * 0.25;
    let margin = step * 0.02;

    for z in 0..res {
        let z0 = (z as f32) * step - bounds_half;
        for y in 0..res {
            let y0 = (y as f32) * step - bounds_half;
            for x in 0..res {
                let idx = x + y * n + z * nn;
                let f = [
                    field[idx],
                    field[idx + 1],
                    field[idx + n],
                    field[idx + n + 1],
                    field[idx + nn],
                    field[idx + nn + 1],
                    field[idx + nn + n],
                    field[idx + nn + n + 1],
                ];
                let s0 = f[0] < 0.0;
                if (f[1] < 0.0) == s0
                    && (f[2] < 0.0) == s0
                    && (f[3] < 0.0) == s0
                    && (f[4] < 0.0) == s0
                    && (f[5] < 0.0) == s0
                    && (f[6] < 0.0) == s0
                    && (f[7] < 0.0) == s0
                {
                    continue;
                }

                // Average linear zero-crossings across the 12 cell edges.
                let mut sum = [0.0_f32; 3];
                let mut crossings = 0.0_f32;
                for axis in 0..3 {
                    let bit = 1usize << axis;
                    for corner in 0..8usize {
                        if corner & bit != 0 {
                            continue;
                        }
                        let end = corner | bit;
                        if (f[corner] < 0.0) == (f[end] < 0.0) {
                            continue;
                        }
                        let t = (f[corner] / (f[corner] - f[end])).clamp(0.0, 1.0);
                        let mut c = [
                            (corner & 1) as f32,
                            ((corner >> 1) & 1) as f32,
                            ((corner >> 2) & 1) as f32,
                        ];
                        c[axis] = t;
                        sum[0] += c[0];
                        sum[1] += c[1];
                        sum[2] += c[2];
                        crossings += 1.0;
                    }
                }
                let inv_c = if crossings > 0.0 { 1.0 / crossings } else { 0.5 };
                let x0 = (x as f32) * step - bounds_half;
                let mut p = [
                    x0 + sum[0] * inv_c * step,
                    y0 + sum[1] * inv_c * step,
                    z0 + sum[2] * inv_c * step,
                ];

                // 2 Newton-Raphson projection steps onto exact SDF=0 surface, kept just inside the
                // cell so neighbouring vertices never meet.
                for _ in 0..2 {
                    let d = eval_sdf(&ops_copy, bounds_half, p);
                    let g = sdf_normal(&ops_copy, bounds_half, p, grad_eps);
                    p[0] = (p[0] - d * g[0]).clamp(x0 + margin, x0 + (step - margin));
                    p[1] = (p[1] - d * g[1]).clamp(y0 + margin, y0 + (step - margin));
                    p[2] = (p[2] - d * g[2]).clamp(z0 + margin, z0 + (step - margin));
                }

                // Analytical gradient normal.
                let nrm = sdf_normal(&ops_copy, bounds_half, p, grad_eps);

                // Mean curvature via 7-tap Laplacian (H = 0.5 * div(grad f)).
                let f0 = eval_sdf(&ops_copy, bounds_half, p);
                let lap = (eval_sdf(&ops_copy, bounds_half, [p[0] + lap_h, p[1], p[2]])
                    + eval_sdf(&ops_copy, bounds_half, [p[0] - lap_h, p[1], p[2]])
                    + eval_sdf(&ops_copy, bounds_half, [p[0], p[1] + lap_h, p[2]])
                    + eval_sdf(&ops_copy, bounds_half, [p[0], p[1] - lap_h, p[2]])
                    + eval_sdf(&ops_copy, bounds_half, [p[0], p[1], p[2] + lap_h])
                    + eval_sdf(&ops_copy, bounds_half, [p[0], p[1], p[2] - lap_h])
                    - 6.0 * f0)
                    * inv_lap_h2;
                let raw_curv = 0.5 * lap * (bounds_half * 0.35);
                let curv = (raw_curv / (1.0 + raw_curv.abs() * 0.5)).clamp(0.0, 1.0);

                // 6-tap SDF ambient occlusion along normal into cavityAO.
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

                // Local interior thickness probe along -normal.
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

                // Dominant-axis triplanar UV.
                let (ax, ay, az) = (nrm[0].abs(), nrm[1].abs(), nrm[2].abs());
                let uv = if ax >= ay && ax >= az {
                    [p[2] * inv_span + 0.5, p[1] * inv_span + 0.5]
                } else if ay >= ax && ay >= az {
                    [p[0] * inv_span + 0.5, p[2] * inv_span + 0.5]
                } else {
                    [p[0] * inv_span + 0.5, p[1] * inv_span + 0.5]
                };

                ids[idx] = push_vert(&mut verts, p, nrm, uv, [curv, cavity_ao, 0.0, thickness]);

                // Emit dual quads for each of the 3 grid edges originating at (x, y, z).
                let coords = [x, y, z];
                for axis in 0..3 {
                    let a_u = (axis + 1) % 3;
                    let a_v = (axis + 2) % 3;
                    if coords[a_u] == 0 || coords[a_v] == 0 {
                        continue;
                    }
                    if (f[0] < 0.0) == (f[1 << axis] < 0.0) {
                        continue;
                    }
                    let u = stride[a_u];
                    let v = stride[a_v];
                    let (a, b, c, d) = (ids[idx], ids[idx - u], ids[idx - u - v], ids[idx - v]);
                    if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                        continue;
                    }
                    if f[0] < 0.0 {
                        indices.extend_from_slice(&[a, b, c, a, c, d]);
                    } else {
                        indices.extend_from_slice(&[a, c, b, a, d, c]);
                    }
                }
            }
        }
    }

    if indices.is_empty() {
        return 0;
    }

    let vert_count = (verts.len() / VERTEX_STRIDE) as u32;
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.verts = verts;
        st.indices = indices;
    });
    vert_count
}
