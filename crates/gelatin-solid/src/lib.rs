//! Gelatin 4 deterministic solid geometry kernels:
//! - Mechanical involute spur gear with beveled crests/roots and exact curvature/cavityAO.
//! - Flat-buffer SDF CSG evaluator + Surface Nets extractor with analytical SDF gradient normals,
//!   Laplacian mean curvature, and 6-tap SDF ambient occlusion.
//!
//! Output vertex layout (12 f32s = 48 bytes per vertex):
//!   [pos.x, pos.y, pos.z, norm.x, norm.y, norm.z, uv.u, uv.v, curvature, cavityAO, wind, thickness]

use core::f32::consts::{PI, TAU};
use gelatin_abi::{
    is_finite_nonneg, is_finite_pos, resize_staging_zeroed, MAX_INDICES, MAX_SDF_OPS, MAX_VERTS,
    VERTEX_STRIDE,
};
use std::cell::RefCell;

gelatin_abi::export_abi_version!();

pub const OP_STRIDE: usize = 12;

#[derive(Default)]
struct SolidState {
    verts: Vec<f32>,
    indices: Vec<u32>,
    ops: Vec<f32>,
    op_rz: Vec<f32>,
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

#[inline]
fn norm2(x: f32, z: f32) -> (f32, f32) {
    let l = (x * x + z * z).sqrt();
    if l > 1e-8 {
        (x / l, z / l)
    } else {
        (1.0, 0.0)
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

/// Number of vertices produced by the last mesh call.
#[no_mangle]
pub extern "C" fn get_vert_count() -> u32 {
    STATE.with(|s| (s.borrow().verts.len() / VERTEX_STRIDE) as u32)
}

/// Reserve flat f32 buffer for SDF CSG operations (`op_count * 12` floats).
#[no_mangle]
pub extern "C" fn reserve_ops(len: usize) -> *mut f32 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.op_rz.clear();
        resize_staging_zeroed(&mut st.ops, len, MAX_SDF_OPS * OP_STRIDE, 0.0)
    })
}

/// Reserve optional per-op Z Euler rotation buffer (`op_count` floats).
#[no_mangle]
pub extern "C" fn reserve_op_rz(count: usize) -> *mut f32 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        resize_staging_zeroed(&mut st.op_rz, count, MAX_SDF_OPS, 0.0)
    })
}

// ============================================================================
// 1. Mechanical Involute Spur Gear Mesh
// ============================================================================

#[derive(Clone, Copy)]
struct GearPt {
    x: f32,
    z: f32,
    angle: f32,
    curv: f32,
    ao: f32,
    u_arc: f32,
}

/// Build an exact mechanical involute spur gear centered at origin with rotation axis along +Y.
/// Sets `curvature = 1.0` on tooth crests & bevels, and `cavityAO = 0.35` in tooth roots.
/// Returns vertex count (`0` on invalid parameters).
#[no_mangle]
pub extern "C" fn involute_gear_mesh(
    teeth: u32,
    module_m: f32,
    thickness: f32,
    bore_r: f32,
    bevel: f32,
    pressure_deg: f32,
) -> u32 {
    if !(4..=256).contains(&teeth)
        || !is_finite_pos(module_m)
        || !is_finite_pos(thickness)
        || !is_finite_nonneg(bore_r)
        || !is_finite_nonneg(bevel)
        || !pressure_deg.is_finite()
    {
        return 0;
    }

    let z_f = teeth as f32;
    let alpha_deg = if pressure_deg > 0.0 {
        pressure_deg.clamp(10.0, 35.0)
    } else {
        20.0
    };
    let alpha = alpha_deg * (PI / 180.0);

    let r_p = 0.5 * module_m * z_f;
    let r_b = r_p * alpha.cos();
    let r_a = r_p + module_m;
    let r_f = (r_p - 1.25 * module_m).max(0.25 * module_m);
    let bore = bore_r.min(r_f * 0.85);
    let half_t = 0.5 * thickness;

    let half_pitch = PI / z_f;
    let half_tooth = PI / (2.0 * z_f);
    let inv_alpha = alpha.tan() - alpha;

    let flank_angle = |r: f32| -> f32 {
        if r <= r_b {
            (half_tooth + inv_alpha).min(half_pitch * 0.92)
        } else {
            let ratio = r / r_b;
            let tan_phi = (ratio * ratio - 1.0).max(0.0).sqrt();
            let phi = tan_phi.atan();
            let inv_r = tan_phi - phi;
            (half_tooth + inv_alpha - inv_r)
                .clamp(0.06 * half_tooth, half_pitch * 0.92)
        }
    };

    let r_start = r_f.max(r_b);
    let fl_root = flank_angle(r_start);
    let fl_tip = flank_angle(r_a);
    let root_gap = (half_pitch - fl_root).max(0.0);
    let root_margin = root_gap * 0.45;
    let fillet_ang_offset = (root_gap * 0.12).min(0.015);

    // Clamp bevel so chamfers never fold over on narrow tooth tips or concave roots.
    let half_tip_width = r_a * fl_tip;
    let max_rad_bev = (0.35 * half_tip_width)
        .min(0.35 * (r_f * root_gap).max(0.05 * module_m))
        .min(0.35 * (r_f - bore).max(0.05 * module_m))
        .min(0.30 * module_m);
    let bev_y = bevel.min(half_t * 0.75);
    let bev_r = bevel.min(max_rad_bev);
    let has_bevel = bev_y > 1e-6 && bev_r > 1e-6;

    // Generate monotonically angle-ordered contour points per tooth (zero duplicate angles).
    let mut profile: Vec<GearPt> = Vec::with_capacity(teeth as usize * 14);
    for t in 0..teeth {
        let center = (t as f32) * (TAU / z_f);

        let mut push_p = |angle: f32, r: f32, curv: f32, ao: f32| {
            let (s, c) = angle.sin_cos();
            profile.push(GearPt {
                x: r * c,
                z: r * s,
                angle,
                curv,
                ao,
                u_arc: 0.0,
            });
        };

        // 1. Root valley midpoint
        push_p(center - half_pitch, r_f, -0.5, 0.35);
        // 2. Root fillet start
        if root_margin > 1e-4 {
            push_p(center - fl_root - root_margin, r_f, -0.45, 0.35);
        }
        // 3. Base/root transition corner (only when root sits below base circle)
        if r_f < r_b - 1e-5 && fillet_ang_offset > 1e-5 {
            let r_fillet = r_f + 0.25 * (r_start - r_f);
            push_p(center - fl_root - fillet_ang_offset, r_fillet, -0.35, 0.35);
        }

        // 4..7. Rising involute flank (4 samples up to tip crest)
        for k in 0..4 {
            let u = (k as f32) / 3.0;
            let r = r_start + u * (r_a - r_start);
            let ang = center - flank_angle(r);
            if k == 3 {
                push_p(ang, r_a, 1.0, 1.0);
            } else if k == 0 {
                push_p(ang, r, -0.2, 0.35);
            } else {
                push_p(ang, r, 0.15 + 0.65 * u, 0.45 + 0.50 * u);
            }
        }

        // 8. Tooth tip crest midpoint
        push_p(center, r_a, 1.0, 1.0);

        // 9..12. Falling involute flank (4 samples down from tip crest)
        for k in (0..4).rev() {
            let u = (k as f32) / 3.0;
            let r = r_start + u * (r_a - r_start);
            let ang = center + flank_angle(r);
            if k == 3 {
                push_p(ang, r_a, 1.0, 1.0);
            } else if k == 0 {
                push_p(ang, r, -0.2, 0.35);
            } else {
                push_p(ang, r, 0.15 + 0.65 * u, 0.45 + 0.50 * u);
            }
        }

        // 13. Falling root transition corner
        if r_f < r_b - 1e-5 && fillet_ang_offset > 1e-5 {
            let r_fillet = r_f + 0.25 * (r_start - r_f);
            push_p(center + fl_root + fillet_ang_offset, r_fillet, -0.35, 0.35);
        }
        // 14. Trailing root fillet
        if root_margin > 1e-4 {
            push_p(center + fl_root + root_margin, r_f, -0.45, 0.35);
        }
    }

    let m = profile.len();
    if m < 12 {
        return 0;
    }

    // Compute perimeter arc-length U coordinates and per-segment outward 2D normals.
    let mut seg_norm: Vec<(f32, f32)> = Vec::with_capacity(m);
    let mut total_perim = 0.0_f32;
    for i in 0..m {
        let a = profile[i];
        let b = profile[(i + 1) % m];
        let dx = b.x - a.x;
        let dz = b.z - a.z;
        let len = (dx * dx + dz * dz).sqrt();
        profile[i].u_arc = total_perim;
        total_perim += len;
        // Outward normal for increasing angle (x=r*cos, z=r*sin) is (+dz, -dx)
        seg_norm.push(norm2(dz, -dx));
    }
    let inv_perim = if total_perim > 1e-8 {
        1.0 / total_perim
    } else {
        1.0
    };
    for pt in &mut profile {
        pt.u_arc *= inv_perim;
    }

    // Compute inset contour for top/bottom bevel rings and matching cap polar angles.
    let mut inset: Vec<(f32, f32)> = Vec::with_capacity(m);
    let mut cap_angles: Vec<f32> = Vec::with_capacity(m);
    for i in 0..m {
        let p = profile[i];
        if !has_bevel {
            inset.push((p.x, p.z));
            cap_angles.push(p.angle);
        } else {
            let n0 = seg_norm[(i + m - 1) % m];
            let n1 = seg_norm[i];
            let (ax, az) = norm2(n0.0 + n1.0, n0.1 + n1.1);
            let dot = (n0.0 * ax + n0.1 * az).max(0.6);
            let miter = (1.0 / dot).min(1.2);
            let mut ix = p.x - ax * bev_r * miter;
            let mut iz = p.z - az * bev_r * miter;
            // Ensure inset point stays outside bore + margin.
            let ir = (ix * ix + iz * iz).sqrt();
            let min_r = bore + bev_r * 1.2;
            if ir < min_r && ir > 1e-6 {
                let s = min_r / ir;
                ix *= s;
                iz *= s;
            }
            inset.push((ix, iz));
            cap_angles.push(iz.atan2(ix));
        }
    }

    let mut verts = Vec::with_capacity(m * 16 * VERTEX_STRIDE);
    let mut indices = Vec::with_capacity(m * 30);

    let y_top = half_t;
    let y_bot = -half_t;
    let y_side_top = if has_bevel { half_t - bev_y } else { half_t };
    let y_side_bot = if has_bevel { -half_t + bev_y } else { -half_t };
    let uv_scale = 0.5 / r_a;

    // --- 1. Outer vertical tooth wall (crisp per-segment normals) ---
    for i in 0..m {
        let j = (i + 1) % m;
        let a = profile[i];
        let b = profile[j];
        let (nx, nz) = seg_norm[i];
        let u0 = a.u_arc;
        let u1 = if j == 0 { 1.0 } else { b.u_arc };
        let v_bot = if has_bevel { bev_y / thickness } else { 0.0 };
        let v_top = 1.0 - v_bot;

        let id0 = push_vert(
            &mut verts,
            [a.x, y_side_bot, a.z],
            [nx, 0.0, nz],
            [u0, v_bot],
            [a.curv, a.ao, 0.0, thickness],
        );
        let id1 = push_vert(
            &mut verts,
            [a.x, y_side_top, a.z],
            [nx, 0.0, nz],
            [u0, v_top],
            [a.curv, a.ao, 0.0, thickness],
        );
        let id2 = push_vert(
            &mut verts,
            [b.x, y_side_top, b.z],
            [nx, 0.0, nz],
            [u1, v_top],
            [b.curv, b.ao, 0.0, thickness],
        );
        let id3 = push_vert(
            &mut verts,
            [b.x, y_side_bot, b.z],
            [nx, 0.0, nz],
            [u1, v_bot],
            [b.curv, b.ao, 0.0, thickness],
        );
        // Outward winding: (+Y) x (+T) = +R
        indices.extend_from_slice(&[id0, id1, id2, id0, id2, id3]);
    }

    // --- 2. Top & bottom outer bevel strips (exact curvature = 1.0 on bevels!) ---
    if has_bevel {
        for i in 0..m {
            let j = (i + 1) % m;
            let a = profile[i];
            let b = profile[j];
            let ia = inset[i];
            let ib = inset[j];
            let (nx, nz) = seg_norm[i];
            let u0 = a.u_arc;
            let u1 = if j == 0 { 1.0 } else { b.u_arc };
            let nt = norm3([nx * bev_y, bev_r, nz * bev_y]);
            let nb = norm3([nx * bev_y, -bev_r, nz * bev_y]);
            let ao_a = a.ao.max(0.5);
            let ao_b = b.ao.max(0.5);

            // Top bevel: from outer (y_side_top) up-inward to inset (y_top)
            let t0 = push_vert(
                &mut verts,
                [a.x, y_side_top, a.z],
                nt,
                [u0, 0.9],
                [1.0, ao_a, 0.0, thickness],
            );
            let t1 = push_vert(
                &mut verts,
                [ia.0, y_top, ia.1],
                nt,
                [u0, 1.0],
                [1.0, ao_a, 0.0, thickness],
            );
            let t2 = push_vert(
                &mut verts,
                [ib.0, y_top, ib.1],
                nt,
                [u1, 1.0],
                [1.0, ao_b, 0.0, thickness],
            );
            let t3 = push_vert(
                &mut verts,
                [b.x, y_side_top, b.z],
                nt,
                [u1, 0.9],
                [1.0, ao_b, 0.0, thickness],
            );
            indices.extend_from_slice(&[t0, t1, t2, t0, t2, t3]);

            // Bottom bevel: from inset (y_bot) up-outward to outer (y_side_bot)
            let b0 = push_vert(
                &mut verts,
                [ia.0, y_bot, ia.1],
                nb,
                [u0, 0.0],
                [1.0, ao_a, 0.0, thickness],
            );
            let b1 = push_vert(
                &mut verts,
                [a.x, y_side_bot, a.z],
                nb,
                [u0, 0.1],
                [1.0, ao_a, 0.0, thickness],
            );
            let b2 = push_vert(
                &mut verts,
                [b.x, y_side_bot, b.z],
                nb,
                [u1, 0.1],
                [1.0, ao_b, 0.0, thickness],
            );
            let b3 = push_vert(
                &mut verts,
                [ib.0, y_bot, ib.1],
                nb,
                [u1, 0.0],
                [1.0, ao_b, 0.0, thickness],
            );
            indices.extend_from_slice(&[b0, b1, b2, b0, b2, b3]);
        }
    }

    // --- 3. Top and bottom planar faces (+Y and -Y) ---
    let has_bore = bore > 1e-5;
    let bore_bev = if has_bevel && has_bore {
        bev_r.min(bore * 0.25).min((r_f - bore) * 0.2)
    } else {
        0.0
    };
    let cap_in_r = bore + bore_bev;

    if has_bore {
        let top_in_base = (verts.len() / VERTEX_STRIDE) as u32;
        for &ang in &cap_angles {
            let (s, c) = ang.sin_cos();
            let ix = cap_in_r * c;
            let iz = cap_in_r * s;
            let c_in = if bore_bev > 1e-6 { 1.0 } else { 0.0 };
            push_vert(
                &mut verts,
                [ix, y_top, iz],
                [0.0, 1.0, 0.0],
                [ix * uv_scale + 0.5, iz * uv_scale + 0.5],
                [c_in, 0.85, 0.0, thickness],
            );
        }
        let top_out_base = (verts.len() / VERTEX_STRIDE) as u32;
        for i in 0..m {
            let (ox, oz) = inset[i];
            let pt = profile[i];
            let c_out = if has_bevel { 1.0 } else { pt.curv };
            push_vert(
                &mut verts,
                [ox, y_top, oz],
                [0.0, 1.0, 0.0],
                [ox * uv_scale + 0.5, oz * uv_scale + 0.5],
                [c_out, pt.ao, 0.0, thickness],
            );
        }

        let bot_in_base = (verts.len() / VERTEX_STRIDE) as u32;
        for &ang in &cap_angles {
            let (s, c) = ang.sin_cos();
            let ix = cap_in_r * c;
            let iz = cap_in_r * s;
            let c_in = if bore_bev > 1e-6 { 1.0 } else { 0.0 };
            push_vert(
                &mut verts,
                [ix, y_bot, iz],
                [0.0, -1.0, 0.0],
                [ix * uv_scale + 0.5, iz * uv_scale + 0.5],
                [c_in, 0.85, 0.0, thickness],
            );
        }
        let bot_out_base = (verts.len() / VERTEX_STRIDE) as u32;
        for i in 0..m {
            let (ox, oz) = inset[i];
            let pt = profile[i];
            let c_out = if has_bevel { 1.0 } else { pt.curv };
            push_vert(
                &mut verts,
                [ox, y_bot, oz],
                [0.0, -1.0, 0.0],
                [ox * uv_scale + 0.5, oz * uv_scale + 0.5],
                [c_out, pt.ao, 0.0, thickness],
            );
        }

        for i in 0..m {
            let j = (i + 1) % m;
            let ti0 = top_in_base + i as u32;
            let ti1 = top_in_base + j as u32;
            let to0 = top_out_base + i as u32;
            let to1 = top_out_base + j as u32;
            // (+T) x (+R) = +Y
            indices.extend_from_slice(&[ti0, ti1, to1, ti0, to1, to0]);

            let bi0 = bot_in_base + i as u32;
            let bi1 = bot_in_base + j as u32;
            let bo0 = bot_out_base + i as u32;
            let bo1 = bot_out_base + j as u32;
            // Reverse for -Y
            indices.extend_from_slice(&[bi0, bo1, bi1, bi0, bo0, bo1]);
        }

        // --- 4. Inner bore cylinder wall (+ optional bore bevels) ---
        let y_bore_top = if bore_bev > 1e-6 {
            y_top - bore_bev
        } else {
            y_top
        };
        let y_bore_bot = if bore_bev > 1e-6 {
            y_bot + bore_bev
        } else {
            y_bot
        };

        let bore_bot_base = (verts.len() / VERTEX_STRIDE) as u32;
        for i in 0..=m {
            let ang = cap_angles[i % m];
            let (s, c) = ang.sin_cos();
            let u = (i as f32) / (m as f32);
            push_vert(
                &mut verts,
                [bore * c, y_bore_bot, bore * s],
                [-c, 0.0, -s],
                [u, 0.0],
                [-0.35, 0.45, 0.0, thickness],
            );
        }
        let bore_top_base = (verts.len() / VERTEX_STRIDE) as u32;
        for i in 0..=m {
            let ang = cap_angles[i % m];
            let (s, c) = ang.sin_cos();
            let u = (i as f32) / (m as f32);
            push_vert(
                &mut verts,
                [bore * c, y_bore_top, bore * s],
                [-c, 0.0, -s],
                [u, 1.0],
                [-0.35, 0.45, 0.0, thickness],
            );
        }
        for i in 0..m {
            let a0 = bore_bot_base + i as u32;
            let a1 = a0 + 1;
            let b0 = bore_top_base + i as u32;
            let b1 = b0 + 1;
            // Inward normal -R
            indices.extend_from_slice(&[a0, b1, b0, a0, a1, b1]);
        }

        if bore_bev > 1e-6 {
            let inv_s2 = core::f32::consts::FRAC_1_SQRT_2;
            for side in 0..2 {
                let is_top = side == 0;
                let y_inner = if is_top { y_bore_top } else { y_bot };
                let y_outer = if is_top { y_top } else { y_bore_bot };
                let r_inner = if is_top { bore } else { cap_in_r };
                let r_outer = if is_top { cap_in_r } else { bore };
                let ny = if is_top { inv_s2 } else { -inv_s2 };

                let ring0 = (verts.len() / VERTEX_STRIDE) as u32;
                for i in 0..=m {
                    let ang = cap_angles[i % m];
                    let (s, c) = ang.sin_cos();
                    let u = (i as f32) / (m as f32);
                    push_vert(
                        &mut verts,
                        [r_inner * c, y_inner, r_inner * s],
                        [-c * inv_s2, ny, -s * inv_s2],
                        [u, 0.0],
                        [1.0, 0.65, 0.0, thickness],
                    );
                }
                let ring1 = (verts.len() / VERTEX_STRIDE) as u32;
                for i in 0..=m {
                    let ang = cap_angles[i % m];
                    let (s, c) = ang.sin_cos();
                    let u = (i as f32) / (m as f32);
                    push_vert(
                        &mut verts,
                        [r_outer * c, y_outer, r_outer * s],
                        [-c * inv_s2, ny, -s * inv_s2],
                        [u, 1.0],
                        [1.0, 0.65, 0.0, thickness],
                    );
                }
                for i in 0..m {
                    let a0 = ring0 + i as u32;
                    let a1 = a0 + 1;
                    let b0 = ring1 + i as u32;
                    let b1 = b0 + 1;
                    indices.extend_from_slice(&[a0, b1, b0, a0, a1, b1]);
                }
            }
        }
    } else {
        // Solid hub (bore == 0): triangle fan from center vertex.
        let top_center = push_vert(
            &mut verts,
            [0.0, y_top, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5],
            [0.0, 1.0, 0.0, thickness],
        );
        let top_out_base = (verts.len() / VERTEX_STRIDE) as u32;
        for i in 0..m {
            let (ox, oz) = inset[i];
            let pt = profile[i];
            let c_out = if has_bevel { 1.0 } else { pt.curv };
            push_vert(
                &mut verts,
                [ox, y_top, oz],
                [0.0, 1.0, 0.0],
                [ox * uv_scale + 0.5, oz * uv_scale + 0.5],
                [c_out, pt.ao, 0.0, thickness],
            );
        }
        let bot_center = push_vert(
            &mut verts,
            [0.0, y_bot, 0.0],
            [0.0, -1.0, 0.0],
            [0.5, 0.5],
            [0.0, 1.0, 0.0, thickness],
        );
        let bot_out_base = (verts.len() / VERTEX_STRIDE) as u32;
        for i in 0..m {
            let (ox, oz) = inset[i];
            let pt = profile[i];
            let c_out = if has_bevel { 1.0 } else { pt.curv };
            push_vert(
                &mut verts,
                [ox, y_bot, oz],
                [0.0, -1.0, 0.0],
                [ox * uv_scale + 0.5, oz * uv_scale + 0.5],
                [c_out, pt.ao, 0.0, thickness],
            );
        }
        for i in 0..m {
            let j = (i + 1) % m;
            indices.extend_from_slice(&[
                top_center,
                top_out_base + j as u32,
                top_out_base + i as u32,
            ]);
            indices.extend_from_slice(&[
                bot_center,
                bot_out_base + i as u32,
                bot_out_base + j as u32,
            ]);
        }
    }

    let vert_count = verts.len() / VERTEX_STRIDE;
    if vert_count > MAX_VERTS || indices.len() > MAX_INDICES {
        return 0;
    }

    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.verts = verts;
        st.indices = indices;
    });
    vert_count as u32
}

// ============================================================================
// 2. Flat-Buffer SDF CSG + Surface Nets Mesh Extractor
// ============================================================================

#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn eval_prim(op: &[f32], rz: f32, p: [f32; 3]) -> f32 {
    let prim = op[0] as i32;
    let mut qx = p[0] - op[2];
    let mut qy = p[1] - op[3];
    let mut qz = p[2] - op[4];

    // Optional inverse YXZ Euler rotation (rx = op[9], ry = op[10], rz) for non-capsule primitives.
    let rx = op[9];
    let ry = op[10];
    if prim != 4 && (rx != 0.0 || ry != 0.0 || rz != 0.0) {
        if ry != 0.0 {
            let (s, c) = (-ry).sin_cos();
            let nx = c * qx + s * qz;
            let nz = -s * qx + c * qz;
            qx = nx;
            qz = nz;
        }
        if rx != 0.0 {
            let (s, c) = (-rx).sin_cos();
            let ny = c * qy - s * qz;
            let nz = s * qy + c * qz;
            qy = ny;
            qz = nz;
        }
        if rz != 0.0 {
            let (s, c) = (-rz).sin_cos();
            let nx = c * qx - s * qy;
            let ny = s * qx + c * qy;
            qx = nx;
            qy = ny;
        }
    }

    match prim {
        // 0: Sphere (p0 = radius)
        0 => (qx * qx + qy * qy + qz * qz).sqrt() - op[5],
        // 1: Box (p0,p1,p2 = half-extents, extra = rounding)
        1 => {
            let dx = qx.abs() - op[5];
            let dy = qy.abs() - op[6];
            let dz = qz.abs() - op[7];
            let ox = dx.max(0.0);
            let oy = dy.max(0.0);
            let oz = dz.max(0.0);
            (ox * ox + oy * oy + oz * oz).sqrt() + dx.max(dy).max(dz).min(0.0) - op[8].max(0.0)
        }
        // 2: Cylinder along Y (p0 = radius, p1 = half_height, extra = rounding)
        2 => {
            let dr = (qx * qx + qz * qz).sqrt() - op[5];
            let dy = qy.abs() - op[6];
            let ox = dr.max(0.0);
            let oy = dy.max(0.0);
            (ox * ox + oy * oy).sqrt() + dr.max(dy).min(0.0) - op[8].max(0.0)
        }
        // 3: Torus in XZ plane (p0 = major_r, p1 = minor_r)
        3 => {
            let r_xz = (qx * qx + qz * qz).sqrt() - op[5];
            (r_xz * r_xz + qy * qy).sqrt() - op[6]
        }
        // 4: Capsule (endpoint A=op[2..5], endpoint B=op[5..8], radius=op[8];
        //             if op[8] <= 0, centered Y-capsule radius=op[5], half_h=op[6])
        4 => {
            if op[8] > 0.0 {
                let bax = op[5] - op[2];
                let bay = op[6] - op[3];
                let baz = op[7] - op[4];
                let ba_sq = (bax * bax + bay * bay + baz * baz).max(1e-12);
                let h = ((qx * bax + qy * bay + qz * baz) / ba_sq).clamp(0.0, 1.0);
                let dx = qx - bax * h;
                let dy = qy - bay * h;
                let dz = qz - baz * h;
                (dx * dx + dy * dy + dz * dz).sqrt() - op[8]
            } else {
                let cy = qy - qy.clamp(-op[6], op[6]);
                (qx * qx + cy * cy + qz * qz).sqrt() - op[5]
            }
        }
        _ => 1e6,
    }
}

fn eval_sdf(ops: &[f32], op_rz: &[f32], op_count: usize, p: [f32; 3]) -> f32 {
    let mut field = f32::INFINITY;
    for idx in 0..op_count {
        let base = idx * OP_STRIDE;
        let op = &ops[base..base + OP_STRIDE];
        let rz = if idx < op_rz.len() { op_rz[idx] } else { 0.0 };
        let d = eval_prim(op, rz, p);
        if idx == 0 {
            field = d;
            continue;
        }
        let mode = op[1] as i32;
        let k = op[11];
        field = match mode {
            // 0: union (or smooth union if k > 0)
            0 => {
                if k > 1e-6 {
                    smin(field, d, k)
                } else {
                    field.min(d)
                }
            }
            // 1: subtract (or smooth subtract if k > 0)
            1 => {
                if k > 1e-6 {
                    -smin(-field, d, k)
                } else {
                    field.max(-d)
                }
            }
            // 2: intersect (or smooth intersect if k > 0)
            2 => {
                if k > 1e-6 {
                    -smin(-field, -d, k)
                } else {
                    field.max(d)
                }
            }
            // 3: smooth_union
            3 => smin(field, d, k.max(1e-4)),
            // 4: smooth_subtract
            4 => -smin(-field, d, k.max(1e-4)),
            // 5: smooth_intersect
            5 => -smin(-field, -d, k.max(1e-4)),
            _ => field.min(d),
        };
    }
    field
}

#[inline]
fn sdf_normal(ops: &[f32], op_rz: &[f32], op_count: usize, p: [f32; 3], eps: f32) -> [f32; 3] {
    // 4-tap tetrahedron gradient (exact for smooth SDFs, 33% fewer taps than 6-tap).
    let d0 = eval_sdf(ops, op_rz, op_count, [p[0] + eps, p[1] - eps, p[2] - eps]);
    let d1 = eval_sdf(ops, op_rz, op_count, [p[0] - eps, p[1] - eps, p[2] + eps]);
    let d2 = eval_sdf(ops, op_rz, op_count, [p[0] - eps, p[1] + eps, p[2] - eps]);
    let d3 = eval_sdf(ops, op_rz, op_count, [p[0] + eps, p[1] + eps, p[2] + eps]);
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

    let (ops_copy, rz_copy): (Vec<f32>, Vec<f32>) = STATE.with(|s| {
        let st = s.borrow();
        let needed = op_count * OP_STRIDE;
        if st.ops.len() < needed {
            return (Vec::new(), Vec::new());
        }
        let slice = &st.ops[..needed];
        if slice.iter().any(|v| !v.is_finite()) {
            return (Vec::new(), Vec::new());
        }
        let rz = if st.op_rz.len() >= op_count {
            let rs = &st.op_rz[..op_count];
            if rs.iter().any(|v| !v.is_finite()) {
                return (Vec::new(), Vec::new());
            }
            rs.to_vec()
        } else {
            vec![0.0_f32; op_count]
        };
        (slice.to_vec(), rz)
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
    let mut field = vec![0.0_f32; total];
    for z in 0..n {
        let wz = (z as f32) * step - bounds_half;
        let z_off = z * nn;
        for y in 0..n {
            let wy = (y as f32) * step - bounds_half;
            let yz_off = z_off + y * n;
            for x in 0..n {
                let wx = (x as f32) * step - bounds_half;
                let d = eval_sdf(&ops_copy, &rz_copy, op_count, [wx, wy, wz]);
                field[yz_off + x] = if d == 0.0 { 1e-7 } else { d };
            }
        }
    }

    // 2. Dual Surface Nets vertex placement + Newton-Raphson SDF projection + shading attrs.
    let mut ids = vec![u32::MAX; total];
    let mut verts: Vec<f32> = Vec::with_capacity(4096 * VERTEX_STRIDE);
    let mut indices: Vec<u32> = Vec::with_capacity(12288);

    let grad_eps = (step * 0.15).max(1e-4);
    let lap_h = (step * 0.35).max(1e-4);
    let inv_lap_h2 = 1.0 / (lap_h * lap_h);
    let ao_step = bounds_half * 0.12;
    let thick_probe = bounds_half * 0.25;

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

                if verts.len() / VERTEX_STRIDE >= MAX_VERTS {
                    break;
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

                // 2 Newton-Raphson projection steps onto exact SDF=0 surface, clamped to cell.
                for _ in 0..2 {
                    let d = eval_sdf(&ops_copy, &rz_copy, op_count, p);
                    let g = sdf_normal(&ops_copy, &rz_copy, op_count, p, grad_eps);
                    p[0] = (p[0] - d * g[0]).clamp(x0, x0 + step);
                    p[1] = (p[1] - d * g[1]).clamp(y0, y0 + step);
                    p[2] = (p[2] - d * g[2]).clamp(z0, z0 + step);
                }

                // Analytical gradient normal.
                let nrm = sdf_normal(&ops_copy, &rz_copy, op_count, p, grad_eps);

                // Mean curvature via 7-tap Laplacian (H = 0.5 * div(grad f)).
                let f0 = eval_sdf(&ops_copy, &rz_copy, op_count, p);
                let lap = (eval_sdf(&ops_copy, &rz_copy, op_count, [p[0] + lap_h, p[1], p[2]])
                    + eval_sdf(&ops_copy, &rz_copy, op_count, [p[0] - lap_h, p[1], p[2]])
                    + eval_sdf(&ops_copy, &rz_copy, op_count, [p[0], p[1] + lap_h, p[2]])
                    + eval_sdf(&ops_copy, &rz_copy, op_count, [p[0], p[1] - lap_h, p[2]])
                    + eval_sdf(&ops_copy, &rz_copy, op_count, [p[0], p[1], p[2] + lap_h])
                    + eval_sdf(&ops_copy, &rz_copy, op_count, [p[0], p[1], p[2] - lap_h])
                    - 6.0 * f0)
                    * inv_lap_h2;
                let raw_curv = 0.5 * lap * (bounds_half * 0.35);
                let curv = (raw_curv / (1.0 + raw_curv.abs() * 0.5)).clamp(-1.0, 1.0);

                // 6-tap SDF ambient occlusion along normal into cavityAO.
                let mut occ = 0.0_f32;
                let mut weight = 1.0_f32;
                for tap in 1..=6 {
                    let dist = ao_step * (tap as f32);
                    let sd = eval_sdf(
                        &ops_copy,
                        &rz_copy,
                        op_count,
                        [p[0] + nrm[0] * dist, p[1] + nrm[1] * dist, p[2] + nrm[2] * dist],
                    );
                    occ += ((dist - sd).max(0.0) / dist) * weight;
                    weight *= 0.65;
                }
                let cavity_ao = (1.0 - occ * 0.55).clamp(0.05, 1.0);

                // Local interior thickness probe along -normal.
                let inner_d = eval_sdf(
                    &ops_copy,
                    &rz_copy,
                    op_count,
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
                    if indices.len() + 6 > MAX_INDICES {
                        break;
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
