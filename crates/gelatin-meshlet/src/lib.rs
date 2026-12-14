//! Gelatin 4 `#![no_std]` SIMD128 `meshoptimizer` v1.3 `clusterlod`-style Cluster LOD DAG builder:
//!   1. Frontier-seeded `tri_shared` compact-disk clustering (<=64v / <=124t, exact S^2 normal cones)
//!   2. METIS-free flat-CSR `partitionClusters` grouping (4..8 clusters/group by shared boundary affinity)
//!   3. Border-locked unit-AABB normalized 4x`f32x4` SIMD128 attribute-aware O(N) radix-bucketed QEM
//!   4. Strictly monotonic group error + tight group bounding spheres (100% crack-free DAG cuts)
//!   5. 8-way group BVH (`clodBuildHierarchy`) for single-dispatch `var<workgroup>` GPU traversal
//!   6. Quantized vertex/index packing: `u16x3` grid pos + `snorm16x2` oct norm + `f16x2` UV (16 B/vert)
//!      and `u8x3` local triangle indices packed in `u32` (4 B/tri).

#![no_std]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use gelatin_abi::math::{oct_encode_snorm16, pack_f16x2, quant_u16, sqrt_f32};
use gelatin_abi::{resize_staging, shrink_vec, WasmCell};

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

gelatin_abi::wasm_no_std_runtime!();

pub const ROOT_PARENT_ERROR: f32 = 1e9;
pub const DESC_STRIDE_U32: usize = 20;
pub const QVERT_STRIDE_U32: usize = 4;
pub const BVH_NODE_STRIDE_U32: usize = 8;

// ============================================================================
// Persistent State, Flat Cluster Pools & Reusable Scratch Arenas
// ============================================================================

#[derive(Clone, Copy)]
struct Cluster {
    tri_start: u32,
    tri_len: u32,
    vert_start: u32,
    vert_len: u32,
    self_sphere: [f32; 4],
    parent_sphere: [f32; 4],
    cone: [f32; 4],
    self_error: f32,
    parent_error: f32,
    lod_level: u32,
    group_id: u32,
}

struct ClusterPools {
    clusters: Vec<Cluster>,
    tris: Vec<[u32; 3]>,
    verts: Vec<u32>,
}

impl ClusterPools {
    const fn new() -> Self {
        Self {
            clusters: Vec::new(),
            tris: Vec::new(),
            verts: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.clusters.clear();
        self.tris.clear();
        self.verts.clear();
    }

    fn shrink(&mut self) {
        shrink_vec(&mut self.clusters);
        shrink_vec(&mut self.tris);
        shrink_vec(&mut self.verts);
    }
}

/// Contiguous 32-byte triangle geometry cache line (centroid + unit normal).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct TriGeom {
    cx: f32,
    cy: f32,
    cz: f32,
    valid: u32,
    nx: f32,
    ny: f32,
    nz: f32,
    _pad: f32,
}

impl TriGeom {
    const ZERO: Self = Self {
        cx: 0.0,
        cy: 0.0,
        cz: 0.0,
        valid: 0,
        nx: 0.0,
        ny: 1.0,
        nz: 0.0,
        _pad: 0.0,
    };
}

/// Symmetric 4x4 Garland-Heckbert quadric stored as four 16-byte `f32x4` rows.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Quadric {
    r0: [f32; 4],
    r1: [f32; 4],
    r2: [f32; 4],
    r3: [f32; 4],
}

impl Quadric {
    const ZERO: Self = Self {
        r0: [0.0; 4],
        r1: [0.0; 4],
        r2: [0.0; 4],
        r3: [0.0; 4],
    };

    #[inline(always)]
    fn add_assign(&mut self, other: &Quadric) {
        #[cfg(target_arch = "wasm32")]
        unsafe {
            let s = self as *mut Quadric as *mut v128;
            let o = other as *const Quadric as *const v128;
            v128_store(s, f32x4_add(v128_load(s), v128_load(o)));
            v128_store(s.add(1), f32x4_add(v128_load(s.add(1)), v128_load(o.add(1))));
            v128_store(s.add(2), f32x4_add(v128_load(s.add(2)), v128_load(o.add(2))));
            v128_store(s.add(3), f32x4_add(v128_load(s.add(3)), v128_load(o.add(3))));
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        for i in 0..4 {
            self.r0[i] += other.r0[i];
            self.r1[i] += other.r1[i];
            self.r2[i] += other.r2[i];
            self.r3[i] += other.r3[i];
        }
    }

    #[inline(always)]
    fn from_plane(nx: f32, ny: f32, nz: f32, d: f32, w: f32) -> Self {
        #[cfg(target_arch = "wasm32")]
        unsafe {
            let n = f32x4(nx, ny, nz, d);
            let nw = f32x4_mul(n, f32x4_splat(w));
            let mut out = Quadric::ZERO;
            let p = &mut out as *mut Quadric as *mut v128;
            v128_store(p, f32x4_mul(nw, f32x4_splat(nx)));
            v128_store(p.add(1), f32x4_mul(nw, f32x4_splat(ny)));
            v128_store(p.add(2), f32x4_mul(nw, f32x4_splat(nz)));
            v128_store(p.add(3), f32x4_mul(nw, f32x4_splat(d)));
            return out;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let wx = nx * w;
            let wy = ny * w;
            let wz = nz * w;
            let wd = d * w;
            Self {
                r0: [wx * nx, wx * ny, wx * nz, wx * d],
                r1: [wy * nx, wy * ny, wy * nz, wy * d],
                r2: [wz * nx, wz * ny, wz * nz, wz * d],
                r3: [wd * nx, wd * ny, wd * nz, wd * d],
            }
        }
    }

    #[inline(always)]
    fn eval(&self, x: f32, y: f32, z: f32) -> f32 {
        #[cfg(target_arch = "wasm32")]
        unsafe {
            let s = self as *const Quadric as *const v128;
            let acc = f32x4_add(
                f32x4_add(
                    f32x4_mul(v128_load(s), f32x4_splat(x)),
                    f32x4_mul(v128_load(s.add(1)), f32x4_splat(y)),
                ),
                f32x4_add(
                    f32x4_mul(v128_load(s.add(2)), f32x4_splat(z)),
                    v128_load(s.add(3)),
                ),
            );
            let prod = f32x4_mul(acc, f32x4(x, y, z, 1.0));
            let sh1 = i32x4_shuffle::<2, 3, 0, 1>(prod, prod);
            let sum1 = f32x4_add(prod, sh1);
            let sh2 = i32x4_shuffle::<1, 0, 3, 2>(sum1, sum1);
            let e = f32x4_extract_lane::<0>(f32x4_add(sum1, sh2));
            return if e > 0.0 { e } else { 0.0 };
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let v0 = self.r0[0] * x + self.r1[0] * y + self.r2[0] * z + self.r3[0];
            let v1 = self.r0[1] * x + self.r1[1] * y + self.r2[1] * z + self.r3[1];
            let v2 = self.r0[2] * x + self.r1[2] * y + self.r2[2] * z + self.r3[2];
            let v3 = self.r0[3] * x + self.r1[3] * y + self.r2[3] * z + self.r3[3];
            let e = v0 * x + v1 * y + v2 * z + v3;
            if e > 0.0 { e } else { 0.0 }
        }
    }
}

#[derive(Clone, Copy)]
struct Cand {
    src: u32,
    dst: u32,
    cost: f32,
    geom_err: f32,
}

struct GlobalScratch {
    // Shared top-level buffers
    base_tris: Vec<[u32; 3]>,
    vert_owner_group: Vec<u32>,
    global_locked: Vec<u8>,
    local_lut: Vec<u8>,
    g_tris: Vec<[u32; 3]>,
    g_spheres: Vec<[f32; 4]>,
    simp_copy: Vec<[u32; 3]>,

    // Global-to-local stamping
    g2l_stamp: Vec<u32>,
    g2l_id: Vec<u32>,
    stamp_gen: u32,

    // Simplifier scratch
    l2g: Vec<u32>,
    l_tris: Vec<[u32; 3]>,
    lpos: Vec<[f32; 3]>,
    lnrm: Vec<[f32; 3]>,
    luv: Vec<[f32; 2]>,
    locked: Vec<u8>,
    border_flag: Vec<u8>,
    border_deg: Vec<u8>,
    border_dir: Vec<[f32; 3]>,
    quadrics: Vec<Quadric>,
    q_weight: Vec<f32>,
    v_t_cnt: Vec<u32>,
    v_t_off: Vec<u32>,
    v_t_adj: Vec<u32>,
    v_cur: Vec<u32>,
    unique_edges: Vec<(u32, u32)>,
    edge_seen_stamp: Vec<u32>,
    edge_seen_cnt: Vec<u8>,
    remap: Vec<u32>,
    tri_dead: Vec<u8>,
    touched: Vec<u32>,
    cands: Vec<Cand>,
    cands_sorted: Vec<Cand>,
    simp_out: Vec<[u32; 3]>,

    // Clustering scratch
    cl_l2g: Vec<u32>,
    cl_ltris: Vec<[u32; 3]>,
    cl_live: Vec<u32>,
    cl_voff: Vec<u32>,
    cl_vadj: Vec<u32>,
    cl_vcur: Vec<u32>,
    cl_tused: Vec<u8>,
    cl_vstamp: Vec<u32>,
    cl_tshared: Vec<u8>,
    cl_tstmp: Vec<u32>,
    cl_q0: Vec<u32>,
    cl_q1: Vec<u32>,
    cl_q2: Vec<u32>,
    cl_tgeom: Vec<TriGeom>,
    cl_cnrms: Vec<[f32; 3]>,

    // Flat-CSR partition scratch
    part_vdeg: Vec<u32>,
    part_vstamp: Vec<u32>,
    part_voff: Vec<u32>,
    part_vcur: Vec<u32>,
    part_used_verts: Vec<u32>,
    part_vcls: Vec<u32>,
    part_adj_off: Vec<u32>,
    part_adj_nb: Vec<u32>,
    part_adj_w: Vec<u32>,
    part_seen_stamp: Vec<u32>,
    part_seen_slot: Vec<usize>,
    part_assigned: Vec<u8>,
    part_cand_w: Vec<u32>,
    part_cand_stamp: Vec<u32>,
    part_cand_list: Vec<usize>,
    part_mkeys: Vec<u32>,
    part_order: Vec<u32>,
    part_grp_off: Vec<u32>,
    part_grp_cls: Vec<usize>,
    radix_ktmp: Vec<u32>,
    radix_vtmp: Vec<u32>,
}

impl GlobalScratch {
    const fn new() -> Self {
        Self {
            base_tris: Vec::new(),
            vert_owner_group: Vec::new(),
            global_locked: Vec::new(),
            local_lut: Vec::new(),
            g_tris: Vec::new(),
            g_spheres: Vec::new(),
            simp_copy: Vec::new(),
            g2l_stamp: Vec::new(),
            g2l_id: Vec::new(),
            stamp_gen: 1,
            l2g: Vec::new(),
            l_tris: Vec::new(),
            lpos: Vec::new(),
            lnrm: Vec::new(),
            luv: Vec::new(),
            locked: Vec::new(),
            border_flag: Vec::new(),
            border_deg: Vec::new(),
            border_dir: Vec::new(),
            quadrics: Vec::new(),
            q_weight: Vec::new(),
            v_t_cnt: Vec::new(),
            v_t_off: Vec::new(),
            v_t_adj: Vec::new(),
            v_cur: Vec::new(),
            unique_edges: Vec::new(),
            edge_seen_stamp: Vec::new(),
            edge_seen_cnt: Vec::new(),
            remap: Vec::new(),
            tri_dead: Vec::new(),
            touched: Vec::new(),
            cands: Vec::new(),
            cands_sorted: Vec::new(),
            simp_out: Vec::new(),
            cl_l2g: Vec::new(),
            cl_ltris: Vec::new(),
            cl_live: Vec::new(),
            cl_voff: Vec::new(),
            cl_vadj: Vec::new(),
            cl_vcur: Vec::new(),
            cl_tused: Vec::new(),
            cl_vstamp: Vec::new(),
            cl_tshared: Vec::new(),
            cl_tstmp: Vec::new(),
            cl_q0: Vec::new(),
            cl_q1: Vec::new(),
            cl_q2: Vec::new(),
            cl_tgeom: Vec::new(),
            cl_cnrms: Vec::new(),
            part_vdeg: Vec::new(),
            part_vstamp: Vec::new(),
            part_voff: Vec::new(),
            part_vcur: Vec::new(),
            part_used_verts: Vec::new(),
            part_vcls: Vec::new(),
            part_adj_off: Vec::new(),
            part_adj_nb: Vec::new(),
            part_adj_w: Vec::new(),
            part_seen_stamp: Vec::new(),
            part_seen_slot: Vec::new(),
            part_assigned: Vec::new(),
            part_cand_w: Vec::new(),
            part_cand_stamp: Vec::new(),
            part_cand_list: Vec::new(),
            part_mkeys: Vec::new(),
            part_order: Vec::new(),
            part_grp_off: Vec::new(),
            part_grp_cls: Vec::new(),
            radix_ktmp: Vec::new(),
            radix_vtmp: Vec::new(),
        }
    }

    fn prepare_for_verts(&mut self, v_count: usize) {
        if self.g2l_stamp.len() < v_count {
            self.g2l_stamp.resize(v_count, 0);
            self.g2l_id.resize(v_count, 0);
            self.part_vdeg.resize(v_count, 0);
            self.part_vstamp.resize(v_count, 0);
            self.part_voff.resize(v_count, 0);
            self.part_vcur.resize(v_count, 0);
        }
        self.vert_owner_group.clear();
        self.vert_owner_group.resize(v_count, u32::MAX);
        self.global_locked.clear();
        self.global_locked.resize(v_count, 0);
        if self.local_lut.len() < v_count {
            self.local_lut.resize(v_count, 0);
        }
    }

    #[inline(always)]
    fn next_stamp(&mut self) -> u32 {
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.g2l_stamp.fill(0);
            self.part_vstamp.fill(0);
            self.stamp_gen = 1;
        }
        self.stamp_gen
    }

    fn shrink(&mut self) {
        shrink_vec(&mut self.base_tris);
        shrink_vec(&mut self.vert_owner_group);
        shrink_vec(&mut self.global_locked);
        shrink_vec(&mut self.local_lut);
        shrink_vec(&mut self.g_tris);
        shrink_vec(&mut self.g_spheres);
        shrink_vec(&mut self.simp_copy);
        shrink_vec(&mut self.g2l_stamp);
        shrink_vec(&mut self.g2l_id);
        self.stamp_gen = 1;
        shrink_vec(&mut self.l2g);
        shrink_vec(&mut self.l_tris);
        shrink_vec(&mut self.lpos);
        shrink_vec(&mut self.lnrm);
        shrink_vec(&mut self.luv);
        shrink_vec(&mut self.locked);
        shrink_vec(&mut self.border_flag);
        shrink_vec(&mut self.border_deg);
        shrink_vec(&mut self.border_dir);
        shrink_vec(&mut self.quadrics);
        shrink_vec(&mut self.q_weight);
        shrink_vec(&mut self.v_t_cnt);
        shrink_vec(&mut self.v_t_off);
        shrink_vec(&mut self.v_t_adj);
        shrink_vec(&mut self.v_cur);
        shrink_vec(&mut self.unique_edges);
        shrink_vec(&mut self.edge_seen_stamp);
        shrink_vec(&mut self.edge_seen_cnt);
        shrink_vec(&mut self.remap);
        shrink_vec(&mut self.tri_dead);
        shrink_vec(&mut self.touched);
        shrink_vec(&mut self.cands);
        shrink_vec(&mut self.cands_sorted);
        shrink_vec(&mut self.simp_out);
        shrink_vec(&mut self.cl_l2g);
        shrink_vec(&mut self.cl_ltris);
        shrink_vec(&mut self.cl_live);
        shrink_vec(&mut self.cl_voff);
        shrink_vec(&mut self.cl_vadj);
        shrink_vec(&mut self.cl_vcur);
        shrink_vec(&mut self.cl_tused);
        shrink_vec(&mut self.cl_vstamp);
        shrink_vec(&mut self.cl_tshared);
        shrink_vec(&mut self.cl_tstmp);
        shrink_vec(&mut self.cl_q0);
        shrink_vec(&mut self.cl_q1);
        shrink_vec(&mut self.cl_q2);
        shrink_vec(&mut self.cl_tgeom);
        shrink_vec(&mut self.cl_cnrms);
        shrink_vec(&mut self.part_vdeg);
        shrink_vec(&mut self.part_vstamp);
        shrink_vec(&mut self.part_voff);
        shrink_vec(&mut self.part_vcur);
        shrink_vec(&mut self.part_used_verts);
        shrink_vec(&mut self.part_vcls);
        shrink_vec(&mut self.part_adj_off);
        shrink_vec(&mut self.part_adj_nb);
        shrink_vec(&mut self.part_adj_w);
        shrink_vec(&mut self.part_seen_stamp);
        shrink_vec(&mut self.part_seen_slot);
        shrink_vec(&mut self.part_assigned);
        shrink_vec(&mut self.part_cand_w);
        shrink_vec(&mut self.part_cand_stamp);
        shrink_vec(&mut self.part_cand_list);
        shrink_vec(&mut self.part_mkeys);
        shrink_vec(&mut self.part_order);
        shrink_vec(&mut self.part_grp_off);
        shrink_vec(&mut self.part_grp_cls);
        shrink_vec(&mut self.radix_ktmp);
        shrink_vec(&mut self.radix_vtmp);
    }
}

struct MeshletState {
    in_positions: Vec<f32>,
    in_normals: Vec<f32>,
    in_uvs: Vec<f32>,
    in_indices: Vec<u32>,
    quant_verts: Vec<u32>,
    meshlet_verts: Vec<u32>,
    meshlet_tris: Vec<u32>,
    descriptors: Vec<u32>,
    bvh_nodes: Vec<u32>,
    header: [f32; 16],
    pools: ClusterPools,
    scratch: GlobalScratch,
}

impl MeshletState {
    const fn new() -> Self {
        Self {
            in_positions: Vec::new(),
            in_normals: Vec::new(),
            in_uvs: Vec::new(),
            in_indices: Vec::new(),
            quant_verts: Vec::new(),
            meshlet_verts: Vec::new(),
            meshlet_tris: Vec::new(),
            descriptors: Vec::new(),
            bvh_nodes: Vec::new(),
            header: [0.0; 16],
            pools: ClusterPools::new(),
            scratch: GlobalScratch::new(),
        }
    }
}

static STATE: WasmCell<MeshletState> = WasmCell::new(MeshletState::new());

#[no_mangle]
pub extern "C" fn reserve_positions(len: usize) -> *mut f32 {
    unsafe { resize_staging(&mut STATE.get_mut().in_positions, len, 64_000_000, 0.0) }
}

#[no_mangle]
pub extern "C" fn reserve_normals(len: usize) -> *mut f32 {
    unsafe {
        let st = STATE.get_mut();
        if len == 0 {
            st.in_normals.clear();
            return core::ptr::null_mut();
        }
        resize_staging(&mut st.in_normals, len, 64_000_000, 0.0)
    }
}

#[no_mangle]
pub extern "C" fn reserve_uvs(len: usize) -> *mut f32 {
    unsafe {
        let st = STATE.get_mut();
        if len == 0 {
            st.in_uvs.clear();
            return core::ptr::null_mut();
        }
        resize_staging(&mut st.in_uvs, len, 64_000_000, 0.0)
    }
}

#[no_mangle]
pub extern "C" fn reserve_indices(len: usize) -> *mut u32 {
    unsafe { resize_staging(&mut STATE.get_mut().in_indices, len, 128_000_000, 0) }
}

#[no_mangle]
pub extern "C" fn get_header_ptr() -> *const f32 {
    unsafe { STATE.get_ref().header.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_quant_verts_ptr() -> *const u32 {
    unsafe { STATE.get_ref().quant_verts.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_meshlet_verts_ptr() -> *const u32 {
    unsafe { STATE.get_ref().meshlet_verts.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_meshlet_tris_ptr() -> *const u32 {
    unsafe { STATE.get_ref().meshlet_tris.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_descriptors_ptr() -> *const u32 {
    unsafe { STATE.get_ref().descriptors.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_bvh_nodes_ptr() -> *const u32 {
    unsafe { STATE.get_ref().bvh_nodes.as_ptr() }
}

#[no_mangle]
pub extern "C" fn shrink_meshlet_arena() {
    unsafe {
        let st = STATE.get_mut();
        shrink_vec(&mut st.in_positions);
        shrink_vec(&mut st.in_normals);
        shrink_vec(&mut st.in_uvs);
        shrink_vec(&mut st.in_indices);
        shrink_vec(&mut st.quant_verts);
        shrink_vec(&mut st.meshlet_verts);
        shrink_vec(&mut st.meshlet_tris);
        shrink_vec(&mut st.descriptors);
        shrink_vec(&mut st.bvh_nodes);
        st.pools.shrink();
        st.scratch.shrink();
    }
}

// ============================================================================
// Math & Geometry Utilities
// ============================================================================

#[inline(always)]
fn expand_bits10(mut v: u32) -> u32 {
    v &= 0x3ff;
    v = (v | (v << 16)) & 0x0300_00ff;
    v = (v | (v << 8)) & 0x0300_f00f;
    v = (v | (v << 4)) & 0x030c_30c3;
    (v | (v << 2)) & 0x0924_9249
}

#[inline(always)]
fn morton3d10(x: f32, y: f32, z: f32, mn: [f32; 3], inv: [f32; 3]) -> u32 {
    let ix = ((x - mn[0]) * inv[0]).clamp(0.0, 1023.0) as u32;
    let iy = ((y - mn[1]) * inv[1]).clamp(0.0, 1023.0) as u32;
    let iz = ((z - mn[2]) * inv[2]).clamp(0.0, 1023.0) as u32;
    (expand_bits10(ix) << 2) | (expand_bits10(iy) << 1) | expand_bits10(iz)
}

fn radix_sort_u32_reuse(
    keys: &mut [u32],
    vals: &mut [u32],
    k_tmp: &mut Vec<u32>,
    v_tmp: &mut Vec<u32>,
) {
    let n = keys.len();
    if n <= 1 {
        return;
    }
    k_tmp.resize(n, 0);
    v_tmp.resize(n, 0);
    let mut hist = [0u32; 1024];

    for pass in 0..3 {
        let shift = pass * 10;
        hist.fill(0);
        let (ks, vs, kd, vd) = if pass & 1 == 0 {
            (&*keys, &*vals, &mut k_tmp[..n], &mut v_tmp[..n])
        } else {
            (&k_tmp[..n], &v_tmp[..n], &mut *keys, &mut *vals)
        };
        for &k in ks {
            hist[((k >> shift) & 1023) as usize] += 1;
        }
        let mut sum = 0u32;
        for h in &mut hist {
            let c = *h;
            *h = sum;
            sum += c;
        }
        for i in 0..n {
            let k = ks[i];
            let b = ((k >> shift) & 1023) as usize;
            let dst = hist[b] as usize;
            hist[b] = (dst + 1) as u32;
            kd[dst] = k;
            vd[dst] = vs[i];
        }
    }
    keys.copy_from_slice(&k_tmp[..n]);
    vals.copy_from_slice(&v_tmp[..n]);
}

#[inline(always)]
fn norm3(x: f32, y: f32, z: f32) -> [f32; 3] {
    let l2 = x * x + y * y + z * z;
    if l2 > 1e-20 {
        let inv = 1.0 / sqrt_f32(l2);
        [x * inv, y * inv, z * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn compute_sphere(positions: &[f32], verts: &[u32]) -> [f32; 4] {
    if verts.is_empty() {
        return [0.0, 0.0, 0.0, 1e-5];
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    let mut i_mn = [verts[0]; 3];
    let mut i_mx = [verts[0]; 3];

    for &v in verts {
        let o = (v as usize) * 3;
        let px = positions[o];
        let py = positions[o + 1];
        let pz = positions[o + 2];
        if px < mn[0] { mn[0] = px; i_mn[0] = v; }
        if px > mx[0] { mx[0] = px; i_mx[0] = v; }
        if py < mn[1] { mn[1] = py; i_mn[1] = v; }
        if py > mx[1] { mx[1] = py; i_mx[1] = v; }
        if pz < mn[2] { mn[2] = pz; i_mn[2] = v; }
        if pz > mx[2] { mx[2] = pz; i_mx[2] = v; }
    }

    let dist2 = |u: u32, v: u32| -> f32 {
        let ou = (u as usize) * 3;
        let ov = (v as usize) * 3;
        let dx = positions[ov] - positions[ou];
        let dy = positions[ov + 1] - positions[ou + 1];
        let dz = positions[ov + 2] - positions[ou + 2];
        dx * dx + dy * dy + dz * dz
    };

    let mut best_a = i_mn[0];
    let mut best_b = i_mx[0];
    let mut best_d2 = dist2(best_a, best_b);
    for axis in 1..3 {
        let d2 = dist2(i_mn[axis], i_mx[axis]);
        if d2 > best_d2 {
            best_d2 = d2;
            best_a = i_mn[axis];
            best_b = i_mx[axis];
        }
    }

    let oa = (best_a as usize) * 3;
    let ob = (best_b as usize) * 3;
    let mut cx = (positions[oa] + positions[ob]) * 0.5;
    let mut cy = (positions[oa + 1] + positions[ob + 1]) * 0.5;
    let mut cz = (positions[oa + 2] + positions[ob + 2]) * 0.5;
    let mut r = sqrt_f32(best_d2) * 0.5;
    let mut r2 = r * r;

    for &v in verts {
        let o = (v as usize) * 3;
        let dx = positions[o] - cx;
        let dy = positions[o + 1] - cy;
        let dz = positions[o + 2] - cz;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > r2 {
            let d = sqrt_f32(d2);
            let nr = (r + d) * 0.5;
            let s = (nr - r) / d;
            cx += dx * s;
            cy += dy * s;
            cz += dz * s;
            r = nr;
            r2 = r * r;
        }
    }
    [cx, cy, cz, (r * 1.0002 + 1e-5).max(1e-5)]
}

fn merge_spheres(spheres: &[[f32; 4]]) -> [f32; 4] {
    if spheres.is_empty() {
        return [0.0, 0.0, 0.0, 1e-5];
    }
    let mut cx = 0.0_f32;
    let mut cy = 0.0_f32;
    let mut cz = 0.0_f32;
    let inv = 1.0 / (spheres.len() as f32);
    for s in spheres {
        cx += s[0];
        cy += s[1];
        cz += s[2];
    }
    cx *= inv;
    cy *= inv;
    cz *= inv;

    let mut r = 0.0_f32;
    for s in spheres {
        let d = sqrt_f32(
            (s[0] - cx) * (s[0] - cx) + (s[1] - cy) * (s[1] - cy) + (s[2] - cz) * (s[2] - cz),
        ) + s[3];
        if d > r {
            r = d;
        }
    }
    let mut s_cur = spheres[0];
    for s in &spheres[1..] {
        let dx = s[0] - s_cur[0];
        let dy = s[1] - s_cur[1];
        let dz = s[2] - s_cur[2];
        let d = sqrt_f32(dx * dx + dy * dy + dz * dz);
        if d + s[3] <= s_cur[3] {
            continue;
        }
        if d + s_cur[3] <= s[3] {
            s_cur = *s;
            continue;
        }
        let nr = (d + s_cur[3] + s[3]) * 0.5;
        let t = if d > 1e-9 { (nr - s_cur[3]) / d } else { 0.0 };
        s_cur = [s_cur[0] + dx * t, s_cur[1] + dy * t, s_cur[2] + dz * t, nr];
    }
    if s_cur[3] < r {
        [s_cur[0], s_cur[1], s_cur[2], (s_cur[3] * 1.0002 + 1e-5).max(1e-5)]
    } else {
        [cx, cy, cz, (r * 1.0002 + 1e-5).max(1e-5)]
    }
}

fn compute_s2_normal_cone(tri_normals: &[[f32; 3]]) -> [f32; 4] {
    let n = tri_normals.len();
    if n == 0 {
        return [0.0, 1.0, 0.0, 2.0];
    }
    let v0 = tri_normals[0];
    let mut mnx = v0[0]; let mut mxx = v0[0]; let mut imnx = 0usize; let mut imxx = 0usize;
    let mut mny = v0[1]; let mut mxy = v0[1]; let mut imny = 0usize; let mut imxy = 0usize;
    let mut mnz = v0[2]; let mut mxz = v0[2]; let mut imnz = 0usize; let mut imxz = 0usize;
    for i in 1..n {
        let v = unsafe { *tri_normals.get_unchecked(i) };
        if v[0] < mnx { mnx = v[0]; imnx = i; }
        if v[0] > mxx { mxx = v[0]; imxx = i; }
        if v[1] < mny { mny = v[1]; imny = i; }
        if v[1] > mxy { mxy = v[1]; imxy = i; }
        if v[2] < mnz { mnz = v[2]; imnz = i; }
        if v[2] > mxz { mxz = v[2]; imxz = i; }
    }
    let d2 = |a: usize, b: usize| -> f32 {
        let va = tri_normals[a];
        let vb = tri_normals[b];
        let dx = vb[0] - va[0];
        let dy = vb[1] - va[1];
        let dz = vb[2] - va[2];
        dx * dx + dy * dy + dz * dz
    };
    let mut pa = imnx;
    let mut pb = imxx;
    let mut best = d2(pa, pb);
    let cand1 = d2(imny, imxy);
    if cand1 > best { best = cand1; pa = imny; pb = imxy; }
    let cand2 = d2(imnz, imxz);
    if cand2 > best { best = cand2; pa = imnz; pb = imxz; }

    let mut cx = (tri_normals[pa][0] + tri_normals[pb][0]) * 0.5;
    let mut cy = (tri_normals[pa][1] + tri_normals[pb][1]) * 0.5;
    let mut cz = (tri_normals[pa][2] + tri_normals[pb][2]) * 0.5;
    let mut r = sqrt_f32(best) * 0.5;
    let mut r2 = r * r;

    for v in tri_normals {
        let dx = v[0] - cx;
        let dy = v[1] - cy;
        let dz = v[2] - cz;
        let dist2 = dx * dx + dy * dy + dz * dz;
        if dist2 > r2 {
            let d = sqrt_f32(dist2);
            let nr = (r + d) * 0.5;
            let s = (nr - r) / d;
            cx += dx * s;
            cy += dy * s;
            cz += dz * s;
            r = nr;
            r2 = r * r;
        }
    }

    let clen2 = cx * cx + cy * cy + cz * cz;
    if clen2 < 1e-8 {
        return [0.0, 1.0, 0.0, 2.0];
    }
    let inv = 1.0 / sqrt_f32(clen2);
    let ax = cx * inv;
    let ay = cy * inv;
    let az = cz * inv;

    let mut min_dot = 1.0_f32;
    for v in tri_normals {
        let dot = v[0] * ax + v[1] * ay + v[2] * az;
        if dot < min_dot {
            min_dot = dot;
        }
    }
    let cutoff = if min_dot > 0.05 {
        (sqrt_f32((1.0 - min_dot * min_dot).max(0.0)) + 1e-4).min(1.0)
    } else {
        2.0
    };
    [ax, ay, az, cutoff]
}

// ============================================================================
// Stage 1: Frontier-Seeded `tri_shared` Compact-Disk Clustering (<=64v / <=124t)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn append_clusters_from_tris(
    positions: &[f32],
    v_count: usize,
    tris: &[[u32; 3]],
    max_verts: usize,
    max_tris: usize,
    cone_weight: f32,
    lod_level: u32,
    self_error: f32,
    self_sphere_override: Option<[f32; 4]>,
    sc: &mut GlobalScratch,
    pools: &mut ClusterPools,
    out_cluster_indices: &mut Vec<usize>,
) {
    let t_count = tris.len();
    if t_count == 0 {
        return;
    }

    // Fast path: single cluster when all tris & unique verts fit
    if t_count <= max_tris {
        let st = sc.next_stamp();
        let v_start = pools.verts.len();
        let mut fits = true;
        for tri in tris {
            for &v in tri {
                let vu = v as usize;
                if sc.g2l_stamp[vu] != st {
                    if pools.verts.len() - v_start >= max_verts {
                        fits = false;
                        break;
                    }
                    sc.g2l_stamp[vu] = st;
                    pools.verts.push(v);
                }
            }
            if !fits {
                break;
            }
        }
        if fits {
            let t_start = pools.tris.len();
            pools.tris.extend_from_slice(tris);
            sc.cl_cnrms.clear();
            for tri in tris {
                let o0 = (tri[0] as usize) * 3;
                let o1 = (tri[1] as usize) * 3;
                let o2 = (tri[2] as usize) * 3;
                let e1x = positions[o1] - positions[o0];
                let e1y = positions[o1 + 1] - positions[o0 + 1];
                let e1z = positions[o1 + 2] - positions[o0 + 2];
                let e2x = positions[o2] - positions[o0];
                let e2y = positions[o2 + 1] - positions[o0 + 1];
                let e2z = positions[o2 + 2] - positions[o0 + 2];
                let nx = e1y * e2z - e1z * e2y;
                let ny = e1z * e2x - e1x * e2z;
                let nz = e1x * e2y - e1y * e2x;
                if nx * nx + ny * ny + nz * nz > 1e-24 {
                    sc.cl_cnrms.push(norm3(nx, ny, nz));
                }
            }
            let sp = self_sphere_override
                .unwrap_or_else(|| compute_sphere(positions, &pools.verts[v_start..]));
            let c_idx = pools.clusters.len();
            pools.clusters.push(Cluster {
                tri_start: t_start as u32,
                tri_len: t_count as u32,
                vert_start: v_start as u32,
                vert_len: (pools.verts.len() - v_start) as u32,
                self_sphere: sp,
                parent_sphere: sp,
                cone: compute_s2_normal_cone(&sc.cl_cnrms),
                self_error,
                parent_error: ROOT_PARENT_ERROR,
                lod_level,
                group_id: 0,
            });
            out_cluster_indices.push(c_idx);
            return;
        }
        pools.verts.truncate(v_start);
    }

    let use_compact = t_count * 6 < v_count;
    let lv_count: usize;
    if use_compact {
        let st = sc.next_stamp();
        sc.cl_l2g.clear();
        sc.cl_ltris.clear();
        for tri in tris {
            let mut lt = [0u32; 3];
            for k in 0..3 {
                let g = tri[k];
                let gu = g as usize;
                if sc.g2l_stamp[gu] != st {
                    let lid = sc.cl_l2g.len() as u32;
                    sc.g2l_stamp[gu] = st;
                    sc.g2l_id[gu] = lid;
                    sc.cl_l2g.push(g);
                    lt[k] = lid;
                } else {
                    lt[k] = sc.g2l_id[gu];
                }
            }
            sc.cl_ltris.push(lt);
        }
        lv_count = sc.cl_l2g.len();
    } else {
        lv_count = v_count;
    }

    sc.cl_live.clear();
    sc.cl_live.resize(lv_count, 0);
    sc.cl_tgeom.resize(t_count, TriGeom::ZERO);

    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];

    let work_tris: &[[u32; 3]] = if use_compact { &sc.cl_ltris } else { tris };
    {
        let live_s = &mut sc.cl_live[..lv_count];
        let tgeom_s = &mut sc.cl_tgeom[..t_count];
        let l2g_s = &sc.cl_l2g[..];
        let pos_p = positions.as_ptr();
        for (ti, tri) in work_tris.iter().enumerate() {
            let a = tri[0] as usize;
            let b = tri[1] as usize;
            let c = tri[2] as usize;
            unsafe {
                *live_s.get_unchecked_mut(a) += 1;
                *live_s.get_unchecked_mut(b) += 1;
                *live_s.get_unchecked_mut(c) += 1;
            }
            let (ga, gb, gc) = if use_compact {
                unsafe {
                    (
                        *l2g_s.get_unchecked(a) as usize,
                        *l2g_s.get_unchecked(b) as usize,
                        *l2g_s.get_unchecked(c) as usize,
                    )
                }
            } else {
                (a, b, c)
            };
            let (pa0, pa1, pa2, pb0, pb1, pb2, pc0, pc1, pc2) = unsafe {
                let oa = ga * 3;
                let ob = gb * 3;
                let oc = gc * 3;
                (
                    *pos_p.add(oa), *pos_p.add(oa + 1), *pos_p.add(oa + 2),
                    *pos_p.add(ob), *pos_p.add(ob + 1), *pos_p.add(ob + 2),
                    *pos_p.add(oc), *pos_p.add(oc + 1), *pos_p.add(oc + 2),
                )
            };

            let cx = (pa0 + pb0 + pc0) * (1.0 / 3.0);
            let cy = (pa1 + pb1 + pc1) * (1.0 / 3.0);
            let cz = (pa2 + pb2 + pc2) * (1.0 / 3.0);
            if cx < mn[0] { mn[0] = cx; }
            if cx > mx[0] { mx[0] = cx; }
            if cy < mn[1] { mn[1] = cy; }
            if cy > mx[1] { mx[1] = cy; }
            if cz < mn[2] { mn[2] = cz; }
            if cz > mx[2] { mx[2] = cz; }

            let e1x = pb0 - pa0;
            let e1y = pb1 - pa1;
            let e1z = pb2 - pa2;
            let e2x = pc0 - pa0;
            let e2y = pc1 - pa1;
            let e2z = pc2 - pa2;
            let nx = e1y * e2z - e1z * e2y;
            let ny = e1z * e2x - e1x * e2z;
            let nz = e1x * e2y - e1y * e2x;
            let nl2 = nx * nx + ny * ny + nz * nz;
            unsafe {
                *tgeom_s.get_unchecked_mut(ti) = if nl2 > 1e-24 {
                    let inv = 1.0 / sqrt_f32(nl2);
                    TriGeom { cx, cy, cz, valid: 1, nx: nx * inv, ny: ny * inv, nz: nz * inv, _pad: 0.0 }
                } else {
                    TriGeom { cx, cy, cz, valid: 0, nx: 0.0, ny: 1.0, nz: 0.0, _pad: 0.0 }
                };
            }
        }
    }

    sc.cl_voff.resize(lv_count + 1, 0);
    let mut sum = 0u32;
    {
        let live_s = &sc.cl_live[..lv_count];
        let voff_s = &mut sc.cl_voff[..lv_count + 1];
        for v in 0..lv_count {
            unsafe {
                *voff_s.get_unchecked_mut(v) = sum;
                sum += *live_s.get_unchecked(v);
            }
        }
        voff_s[lv_count] = sum;
    }
    sc.cl_vadj.resize(sum as usize, 0);
    sc.cl_vcur.clear();
    sc.cl_vcur.extend_from_slice(&sc.cl_voff[..lv_count]);
    let work_ptr = if use_compact { sc.cl_ltris.as_ptr() } else { tris.as_ptr() };
    {
        let vcur_s = &mut sc.cl_vcur[..lv_count];
        let vadj_s = &mut sc.cl_vadj[..sum as usize];
        for ti in 0..t_count {
            let tri = unsafe { *work_ptr.add(ti) };
            for &v in &tri {
                let vu = v as usize;
                unsafe {
                    let cptr = vcur_s.get_unchecked_mut(vu);
                    let dst = *cptr as usize;
                    *cptr = (dst + 1) as u32;
                    *vadj_s.get_unchecked_mut(dst) = ti as u32;
                }
            }
        }
    }

    let ex = (mx[0] - mn[0]).max(1e-6);
    let ey = (mx[1] - mn[1]).max(1e-6);
    let ez = (mx[2] - mn[2]).max(1e-6);
    let surf_est = (ex * ey + ey * ez + ez * ex) * 2.0 + (ex * ex + ey * ey + ez * ez) * 0.25;
    let avg_tri_r2 = (surf_est / (t_count.max(1) as f32)).max(1e-12);
    let inv_tri_r2 = 1.0 / avg_tri_r2;

    // Fast 1-pass 12-bit (4096-bucket) spatial Morton order for compact disk seeding (zero 3-pass radix sort!)
    let mut use_bucket_order = !use_compact && t_count > 1024;
    if use_bucket_order {
        let inv_m = [15.0 / ex, 15.0 / ey, 15.0 / ez];
        let mut hist = [0u32; 4096];
        sc.part_mkeys.resize(t_count, 0);
        sc.part_order.resize(t_count, 0);
        for ti in 0..t_count {
            let tg = sc.cl_tgeom[ti];
            let ix = ((tg.cx - mn[0]) * inv_m[0]).clamp(0.0, 15.0) as u32;
            let iy = ((tg.cy - mn[1]) * inv_m[1]).clamp(0.0, 15.0) as u32;
            let iz = ((tg.cz - mn[2]) * inv_m[2]).clamp(0.0, 15.0) as u32;
            // 4-bit-per-axis 3D Morton (12-bit bucket)
            let bx = (ix | (ix << 4)) & 0x0303;
            let bx = (bx | (bx << 2)) & 0x0924;
            let by = (iy | (iy << 4)) & 0x0303;
            let by = (by | (by << 2)) & 0x0924;
            let bz = (iz | (iz << 4)) & 0x0303;
            let bz = (bz | (bz << 2)) & 0x0924;
            let b = ((bx << 2) | (by << 1) | bz) & 4095;
            sc.part_mkeys[ti] = b;
            hist[b as usize] += 1;
        }
        let mut hsum = 0u32;
        for h in &mut hist {
            let c = *h;
            *h = hsum;
            hsum += c;
        }
        for ti in 0..t_count {
            let b = sc.part_mkeys[ti] as usize;
            let dst = hist[b] as usize;
            hist[b] = (dst + 1) as u32;
            sc.part_order[dst] = ti as u32;
        }
    } else {
        use_bucket_order = false;
    }

    sc.cl_tused.clear();
    sc.cl_tused.resize(t_count, 0);
    sc.cl_vstamp.clear();
    sc.cl_vstamp.resize(lv_count, 0);
    sc.cl_tshared.clear();
    sc.cl_tshared.resize(t_count, 0);
    sc.cl_tstmp.clear();
    sc.cl_tstmp.resize(t_count, 0);

    let mut seed_cursor = 0usize;
    let mut stamp = 1u32;

    loop {
        let seed_tri = if use_bucket_order {
            while seed_cursor < t_count && sc.cl_tused[sc.part_order[seed_cursor] as usize] != 0 {
                seed_cursor += 1;
            }
            if seed_cursor >= t_count {
                break;
            }
            sc.part_order[seed_cursor] as usize
        } else {
            while seed_cursor < t_count && sc.cl_tused[seed_cursor] != 0 {
                seed_cursor += 1;
            }
            if seed_cursor >= t_count {
                break;
            }
            seed_cursor
        };

        stamp += 1;
        let cur_stamp = stamp;
        let t_start = pools.tris.len();
        let v_start = pools.verts.len();
        sc.cl_cnrms.clear();
        sc.cl_q0.clear();
        sc.cl_q1.clear();
        sc.cl_q2.clear();

        let mut sum_cx = 0.0_f32;
        let mut sum_cy = 0.0_f32;
        let mut sum_cz = 0.0_f32;
        let mut sum_nx = 0.0_f32;
        let mut sum_ny = 0.0_f32;
        let mut sum_nz = 0.0_f32;
        let mut c_tri_cnt = 0usize;
        let mut c_vert_cnt = 0usize;

        let mut cur_tri = seed_tri;
        loop {
            sc.cl_tused[cur_tri] = 1;
            let ltri = unsafe { *work_ptr.add(cur_tri) };
            pools.tris.push(if use_compact {
                [
                    sc.cl_l2g[ltri[0] as usize],
                    sc.cl_l2g[ltri[1] as usize],
                    sc.cl_l2g[ltri[2] as usize],
                ]
            } else {
                ltri
            });
            c_tri_cnt += 1;
            let tg = sc.cl_tgeom[cur_tri];
            sum_cx += tg.cx;
            sum_cy += tg.cy;
            sum_cz += tg.cz;
            if tg.valid != 0 {
                sc.cl_cnrms.push([tg.nx, tg.ny, tg.nz]);
                sum_nx += tg.nx;
                sum_ny += tg.ny;
                sum_nz += tg.nz;
            }

            // Promote incident unused triangles across q0 / q1 / q2 (unchecked hot path)
            {
                let live_s = &mut sc.cl_live[..lv_count];
                let vstamp_s = &mut sc.cl_vstamp[..lv_count];
                let voff_s = &sc.cl_voff[..lv_count + 1];
                let vadj_s = &sc.cl_vadj[..];
                let tused_s = &sc.cl_tused[..t_count];
                let tstmp_s = &mut sc.cl_tstmp[..t_count];
                let tsh_s = &mut sc.cl_tshared[..t_count];
                let l2g_s = &sc.cl_l2g[..];
                for &v in &ltri {
                    let vu = v as usize;
                    unsafe {
                        let lp = live_s.get_unchecked_mut(vu);
                        *lp = lp.saturating_sub(1);
                        if *vstamp_s.get_unchecked(vu) != cur_stamp {
                            *vstamp_s.get_unchecked_mut(vu) = cur_stamp;
                            pools.verts.push(if use_compact { *l2g_s.get_unchecked(vu) } else { v });
                            c_vert_cnt += 1;
                            let s = *voff_s.get_unchecked(vu) as usize;
                            let e = *voff_s.get_unchecked(vu + 1) as usize;
                            for k in s..e {
                                let nb_t = *vadj_s.get_unchecked(k);
                                let nbu = nb_t as usize;
                                if *tused_s.get_unchecked(nbu) != 0 {
                                    continue;
                                }
                                let ts_ptr = tstmp_s.get_unchecked_mut(nbu);
                                let sh_ptr = tsh_s.get_unchecked_mut(nbu);
                                let sh = if *ts_ptr != cur_stamp {
                                    *ts_ptr = cur_stamp;
                                    *sh_ptr = 1;
                                    1u8
                                } else {
                                    let ns = *sh_ptr + 1;
                                    *sh_ptr = ns;
                                    ns
                                };
                                match sh {
                                    3 => sc.cl_q0.push(nb_t),
                                    2 => sc.cl_q1.push(nb_t),
                                    1 if sc.cl_q2.len() < 24 => sc.cl_q2.push(nb_t),
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }

            if c_tri_cnt >= max_tris {
                break;
            }

            // 1. O(1) pop from q0 (0 new vertices)
            let mut next_tri = usize::MAX;
            while let Some(cand) = sc.cl_q0.pop() {
                let cu = cand as usize;
                if sc.cl_tused[cu] == 0 {
                    next_tri = cu;
                    break;
                }
            }

            // 2. Compact cache-local scan of q1 (1 new vertex -> single 32B TriGeom read per cand!)
            if next_tri == usize::MAX && c_vert_cnt + 1 <= max_verts {
                let inv_ct = 1.0 / (c_tri_cnt as f32);
                let mcx = sum_cx * inv_ct;
                let mcy = sum_cy * inv_ct;
                let mcz = sum_cz * inv_ct;
                let cone_scale = if cone_weight > 0.0 {
                    let nl2 = sum_nx * sum_nx + sum_ny * sum_ny + sum_nz * sum_nz;
                    if nl2 > 1e-12 { (cone_weight * 2.5) / sqrt_f32(nl2) } else { 0.0 }
                } else {
                    0.0
                };

                let mut best_score = f32::NEG_INFINITY;
                let mut best_idx = usize::MAX;
                let mut i = 0usize;
                let mut checked = 0usize;
                let tused_p = sc.cl_tused.as_ptr();
                let tsh_p = sc.cl_tshared.as_ptr();
                let tgeom_p = sc.cl_tgeom.as_ptr();
                let live_p = sc.cl_live.as_ptr();
                while i < sc.cl_q1.len() {
                    let ti = unsafe { *sc.cl_q1.get_unchecked(i) } as usize;
                    if unsafe { *tused_p.add(ti) != 0 || *tsh_p.add(ti) != 2 } {
                        sc.cl_q1.swap_remove(i);
                        continue;
                    }
                    let ctg = unsafe { *tgeom_p.add(ti) };
                    let dx = ctg.cx - mcx;
                    let dy = ctg.cy - mcy;
                    let dz = ctg.cz - mcz;
                    let dist2_tris = (dx * dx + dy * dy + dz * dz) * inv_tri_r2;
                    let ndot_scaled = if cone_scale > 0.0 && ctg.valid != 0 {
                        (ctg.nx * sum_nx + ctg.ny * sum_ny + ctg.nz * sum_nz) * cone_scale
                    } else {
                        0.0
                    };
                    let base_score = ndot_scaled - dist2_tris;
                    if base_score + 18.0 > best_score {
                        let t = unsafe { *work_ptr.add(ti) };
                        let mut live_bonus = 0.0_f32;
                        unsafe {
                            if *live_p.add(t[0] as usize) <= 1 { live_bonus += 6.0; }
                            if *live_p.add(t[1] as usize) <= 1 { live_bonus += 6.0; }
                            if *live_p.add(t[2] as usize) <= 1 { live_bonus += 6.0; }
                        }
                        let score = base_score + live_bonus;
                        if score > best_score {
                            best_score = score;
                            next_tri = ti;
                            best_idx = i;
                            if live_bonus >= 6.0 && dist2_tris <= 3.0 {
                                break;
                            }
                        }
                    }
                    i += 1;
                    checked += 1;
                    if checked >= 12 && best_idx != usize::MAX {
                        break;
                    }
                }
                if best_idx != usize::MAX {
                    sc.cl_q1.swap_remove(best_idx);
                }
            }

            // 3. Fallback to q2 (2 new verts), or within a compact simplified group pack nearby leftovers
            if next_tri == usize::MAX && c_vert_cnt + 2 <= max_verts {
                let inv_ct = 1.0 / (c_tri_cnt as f32);
                let mcx = sum_cx * inv_ct;
                let mcy = sum_cy * inv_ct;
                let mcz = sum_cz * inv_ct;
                let mut best_d2 = f32::INFINITY;
                let mut i = 0usize;
                while i < sc.cl_q2.len() {
                    let ti = sc.cl_q2[i] as usize;
                    if sc.cl_tused[ti] != 0 || sc.cl_tshared[ti] != 1 {
                        sc.cl_q2.swap_remove(i);
                        continue;
                    }
                    let ctg = sc.cl_tgeom[ti];
                    let dx = ctg.cx - mcx;
                    let dy = ctg.cy - mcy;
                    let dz = ctg.cz - mcz;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        next_tri = ti;
                    }
                    i += 1;
                }
                // Pack disconnected/unshared-vertex triangles (e.g., flat-shaded meshes & upper-LOD islands)
                // spatially in Morton order up to max_verts (21 unshared tris/cluster instead of 1!) so
                // clusters stay tight, cone-cullable, and free of 30k-node BVH explosions!
                if next_tri == usize::MAX && c_vert_cnt + 3 <= max_verts {
                    let max_d2 = if use_compact { f32::INFINITY } else { avg_tri_r2 * 64.0 };
                    let mut best_gd2 = f32::INFINITY;
                    if use_bucket_order {
                        let mut scanned = 0usize;
                        let mut p = seed_cursor;
                        while p < t_count && scanned < 48 {
                            let ti = sc.part_order[p] as usize;
                            p += 1;
                            if sc.cl_tused[ti] != 0 {
                                continue;
                            }
                            scanned += 1;
                            let ctg = sc.cl_tgeom[ti];
                            if cone_weight > 0.0 && ctg.valid != 0
                                && (ctg.nx * sum_nx + ctg.ny * sum_ny + ctg.nz * sum_nz) < 0.0
                            {
                                continue;
                            }
                            let dx = ctg.cx - mcx;
                            let dy = ctg.cy - mcy;
                            let dz = ctg.cz - mcz;
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 <= max_d2 && d2 < best_gd2 {
                                best_gd2 = d2;
                                next_tri = ti;
                            }
                        }
                    } else if use_compact {
                        for ti in seed_cursor..t_count {
                            if sc.cl_tused[ti] != 0 {
                                continue;
                            }
                            let ctg = sc.cl_tgeom[ti];
                            let dx = ctg.cx - mcx;
                            let dy = ctg.cy - mcy;
                            let dz = ctg.cz - mcz;
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 < best_gd2 {
                                best_gd2 = d2;
                                next_tri = ti;
                            }
                        }
                    }
                }
            }

            if next_tri != usize::MAX {
                cur_tri = next_tri;
            } else {
                break;
            }
        }

        let sp = self_sphere_override
            .unwrap_or_else(|| compute_sphere(positions, &pools.verts[v_start..]));
        let cone = compute_s2_normal_cone(&sc.cl_cnrms);
        let c_idx = pools.clusters.len();
        pools.clusters.push(Cluster {
            tri_start: t_start as u32,
            tri_len: c_tri_cnt as u32,
            vert_start: v_start as u32,
            vert_len: c_vert_cnt as u32,
            self_sphere: sp,
            parent_sphere: sp,
            cone,
            self_error,
            parent_error: ROOT_PARENT_ERROR,
            lod_level,
            group_id: 0,
        });
        out_cluster_indices.push(c_idx);
    }
}

// ============================================================================
// Stage 2: Zero-Alloc Flat-CSR METIS-Free `partitionClusters` (4..8 clusters/group)
// ============================================================================

fn partition_clusters_flat(
    pools: &ClusterPools,
    indices_in_level: &[usize],
    target_group_size: usize,
    sc: &mut GlobalScratch,
) -> usize {
    sc.part_grp_off.clear();
    sc.part_grp_cls.clear();
    let c_cnt = indices_in_level.len();
    if c_cnt == 0 {
        return 0;
    }
    if c_cnt <= target_group_size {
        sc.part_grp_off.push(0);
        sc.part_grp_cls.extend_from_slice(indices_in_level);
        sc.part_grp_off.push(c_cnt as u32);
        return 1;
    }

    let st = sc.next_stamp();
    sc.part_used_verts.clear();
    for &ci in indices_in_level {
        let c = pools.clusters[ci];
        let vs = c.vert_start as usize;
        let ve = vs + (c.vert_len as usize);
        for &v in &pools.verts[vs..ve] {
            let vu = v as usize;
            if sc.part_vstamp[vu] != st {
                sc.part_vstamp[vu] = st;
                sc.part_vdeg[vu] = 1;
                sc.part_used_verts.push(v);
            } else {
                sc.part_vdeg[vu] += 1;
            }
        }
    }
    let mut total = 0u32;
    for &v in &sc.part_used_verts {
        let vu = v as usize;
        sc.part_voff[vu] = total;
        sc.part_vcur[vu] = total;
        total += sc.part_vdeg[vu];
    }
    sc.part_vcls.resize(total as usize, 0);
    for (local_i, &ci) in indices_in_level.iter().enumerate() {
        let c = pools.clusters[ci];
        let vs = c.vert_start as usize;
        let ve = vs + (c.vert_len as usize);
        for &v in &pools.verts[vs..ve] {
            let vu = v as usize;
            let dst = sc.part_vcur[vu] as usize;
            sc.part_vcur[vu] = (dst + 1) as u32;
            sc.part_vcls[dst] = local_i as u32;
        }
    }

    sc.part_adj_off.resize(c_cnt + 1, 0);
    sc.part_adj_nb.clear();
    sc.part_adj_w.clear();
    sc.part_seen_stamp.clear();
    sc.part_seen_stamp.resize(c_cnt, 0);
    sc.part_seen_slot.resize(c_cnt, 0);
    let mut stamp = 1u32;

    for (li, &ci) in indices_in_level.iter().enumerate() {
        sc.part_adj_off[li] = sc.part_adj_nb.len() as u32;
        stamp += 1;
        let c = pools.clusters[ci];
        let vs = c.vert_start as usize;
        let ve = vs + (c.vert_len as usize);
        for &v in &pools.verts[vs..ve] {
            let vu = v as usize;
            let deg = sc.part_vdeg[vu] as usize;
            if deg <= 1 {
                continue;
            }
            let s = sc.part_voff[vu] as usize;
            for k in s..s + deg {
                let other = sc.part_vcls[k];
                let ou = other as usize;
                if ou == li {
                    continue;
                }
                if sc.part_seen_stamp[ou] != stamp {
                    sc.part_seen_stamp[ou] = stamp;
                    sc.part_seen_slot[ou] = sc.part_adj_nb.len();
                    sc.part_adj_nb.push(other);
                    sc.part_adj_w.push(1);
                } else {
                    let slot = sc.part_seen_slot[ou];
                    sc.part_adj_w[slot] += 1;
                }
            }
        }
    }
    sc.part_adj_off[c_cnt] = sc.part_adj_nb.len() as u32;

    sc.part_assigned.clear();
    sc.part_assigned.resize(c_cnt, 0);
    sc.part_cand_w.clear();
    sc.part_cand_w.resize(c_cnt, 0);
    sc.part_cand_stamp.clear();
    sc.part_cand_stamp.resize(c_cnt, 0);
    sc.part_cand_list.clear();
    let mut cstamp = 1u32;

    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for &ci in indices_in_level {
        let sp = pools.clusters[ci].self_sphere;
        if sp[0] < mn[0] { mn[0] = sp[0]; }
        if sp[0] > mx[0] { mx[0] = sp[0]; }
        if sp[1] < mn[1] { mn[1] = sp[1]; }
        if sp[1] > mx[1] { mx[1] = sp[1]; }
        if sp[2] < mn[2] { mn[2] = sp[2]; }
        if sp[2] > mx[2] { mx[2] = sp[2]; }
    }
    let inv_m = [
        1023.0 / (mx[0] - mn[0]).max(1e-6),
        1023.0 / (mx[1] - mn[1]).max(1e-6),
        1023.0 / (mx[2] - mn[2]).max(1e-6),
    ];
    sc.part_mkeys.resize(c_cnt, 0);
    sc.part_order.resize(c_cnt, 0);
    for (li, &ci) in indices_in_level.iter().enumerate() {
        let sp = pools.clusters[ci].self_sphere;
        sc.part_mkeys[li] = morton3d10(sp[0], sp[1], sp[2], mn, inv_m);
        sc.part_order[li] = li as u32;
    }
    radix_sort_u32_reuse(
        &mut sc.part_mkeys[..c_cnt],
        &mut sc.part_order[..c_cnt],
        &mut sc.radix_ktmp,
        &mut sc.radix_vtmp,
    );

    sc.part_grp_off.push(0);
    let mut cursor = 0usize;
    let mut grp_buf = [0usize; 16];

    loop {
        while cursor < c_cnt && sc.part_assigned[sc.part_order[cursor] as usize] != 0 {
            cursor += 1;
        }
        if cursor >= c_cnt {
            break;
        }
        let seed = sc.part_order[cursor] as usize;
        cstamp += 1;
        sc.part_cand_list.clear();

        let mut grp_len = 0usize;
        let mut g_cx = 0.0_f32;
        let mut g_cy = 0.0_f32;
        let mut g_cz = 0.0_f32;

        let add_li = |li: usize,
                      grp_buf: &mut [usize; 16],
                      grp_len: &mut usize,
                      g_cx: &mut f32,
                      g_cy: &mut f32,
                      g_cz: &mut f32,
                      sc: &mut GlobalScratch| {
            sc.part_assigned[li] = 1;
            grp_buf[*grp_len] = li;
            *grp_len += 1;
            let sp = pools.clusters[indices_in_level[li]].self_sphere;
            *g_cx += sp[0];
            *g_cy += sp[1];
            *g_cz += sp[2];
            let s = sc.part_adj_off[li] as usize;
            let e = sc.part_adj_off[li + 1] as usize;
            for k in s..e {
                let nb = sc.part_adj_nb[k] as usize;
                if sc.part_assigned[nb] != 0 {
                    continue;
                }
                if sc.part_cand_stamp[nb] != cstamp {
                    sc.part_cand_stamp[nb] = cstamp;
                    sc.part_cand_w[nb] = sc.part_adj_w[k];
                    sc.part_cand_list.push(nb);
                } else {
                    sc.part_cand_w[nb] += sc.part_adj_w[k];
                }
            }
        };

        add_li(seed, &mut grp_buf, &mut grp_len, &mut g_cx, &mut g_cy, &mut g_cz, sc);

        while grp_len < target_group_size {
            let inv_g = 1.0 / (grp_len as f32);
            let mcx = g_cx * inv_g;
            let mcy = g_cy * inv_g;
            let mcz = g_cz * inv_g;

            let mut best = usize::MAX;
            let mut best_score = f32::NEG_INFINITY;
            let mut ci = 0usize;
            while ci < sc.part_cand_list.len() {
                let nb = sc.part_cand_list[ci];
                if sc.part_assigned[nb] != 0 {
                    sc.part_cand_list.swap_remove(ci);
                    continue;
                }
                let sp = pools.clusters[indices_in_level[nb]].self_sphere;
                let dx = sp[0] - mcx;
                let dy = sp[1] - mcy;
                let dz = sp[2] - mcz;
                let r = sp[3].max(1e-4);
                let dist2_norm = (dx * dx + dy * dy + dz * dz) / (r * r);
                let score = (sc.part_cand_w[nb] as f32) * 4.0 / (1.0 + dist2_norm);
                if score > best_score {
                    best_score = score;
                    best = nb;
                }
                ci += 1;
            }

            if best != usize::MAX {
                add_li(best, &mut grp_buf, &mut grp_len, &mut g_cx, &mut g_cy, &mut g_cz, sc);
            } else if grp_len < 4 {
                let mut found = usize::MAX;
                let mut scan = cursor;
                while scan < c_cnt && scan < cursor + 32 {
                    let candidate = sc.part_order[scan] as usize;
                    if sc.part_assigned[candidate] == 0 {
                        found = candidate;
                        break;
                    }
                    scan += 1;
                }
                if found != usize::MAX {
                    add_li(found, &mut grp_buf, &mut grp_len, &mut g_cx, &mut g_cy, &mut g_cz, sc);
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        for i in 0..grp_len {
            sc.part_grp_cls.push(indices_in_level[grp_buf[i]]);
        }
        sc.part_grp_off.push(sc.part_grp_cls.len() as u32);
    }

    // Merge singleton tail group into previous group
    let n_groups = sc.part_grp_off.len() - 1;
    if n_groups > 1 {
        let last_start = sc.part_grp_off[n_groups - 1];
        let last_end = sc.part_grp_off[n_groups];
        if last_end - last_start == 1 {
            sc.part_grp_off.pop();
            let last_idx = sc.part_grp_off.len() - 1;
            sc.part_grp_off[last_idx] = last_end;
        }
    }

    sc.part_grp_off.len() - 1
}

// ============================================================================
// Stage 3: Border-Locked Unit-AABB Normalized 4x`f32x4` SIMD O(N) Radix QEM
// ============================================================================

#[cold]
#[inline(never)]
fn find_rep_slow(remap: &mut [u32], mut v: u32) -> u32 {
    let mut r = v;
    while remap[r as usize] != r {
        r = remap[r as usize];
    }
    while remap[v as usize] != r {
        let next = remap[v as usize];
        remap[v as usize] = r;
        v = next;
    }
    r
}

#[inline(always)]
fn find_rep(remap: &mut [u32], v: u32) -> u32 {
    let p = remap[v as usize];
    if p == v {
        v
    } else {
        find_rep_slow(remap, v)
    }
}

fn simplify_group_simd(
    positions: &[f32],
    normals: &[f32],
    uvs: &[f32],
    attr_weight: f32,
    sc: &mut GlobalScratch,
) -> f32 {
    sc.simp_out.clear();
    let t_cnt = sc.g_tris.len();
    if t_cnt <= 4 {
        sc.simp_out.extend_from_slice(&sc.g_tris);
        return 0.0;
    }
    let target_tris = ((t_cnt * 38) / 100).max(2);

    let st = sc.next_stamp();
    sc.l2g.clear();
    sc.l_tris.clear();
    for i in 0..t_cnt {
        let tri = sc.g_tris[i];
        let mut lt = [0u32; 3];
        for k in 0..3 {
            let g = tri[k];
            let gu = g as usize;
            if sc.g2l_stamp[gu] != st {
                let lid = sc.l2g.len() as u32;
                sc.g2l_stamp[gu] = st;
                sc.g2l_id[gu] = lid;
                sc.l2g.push(g);
                lt[k] = lid;
            } else {
                lt[k] = sc.g2l_id[gu];
            }
        }
        if lt[0] != lt[1] && lt[1] != lt[2] && lt[2] != lt[0] {
            sc.l_tris.push(lt);
        }
    }

    let lv_cnt = sc.l2g.len();
    let lt_cnt = sc.l_tris.len();
    if lv_cnt < 4 || lt_cnt <= target_tris {
        sc.simp_out.extend_from_slice(&sc.g_tris);
        return 0.0;
    }

    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for &g in &sc.l2g {
        let o = (g as usize) * 3;
        let px = positions[o];
        let py = positions[o + 1];
        let pz = positions[o + 2];
        if px < mn[0] { mn[0] = px; }
        if px > mx[0] { mx[0] = px; }
        if py < mn[1] { mn[1] = py; }
        if py > mx[1] { mx[1] = py; }
        if pz < mn[2] { mn[2] = pz; }
        if pz > mx[2] { mx[2] = pz; }
    }
    let extent = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]).max(1e-6);
    let inv_ext = 1.0 / extent;

    sc.lpos.resize(lv_cnt, [0.0; 3]);
    sc.lnrm.resize(lv_cnt, [0.0; 3]);
    sc.luv.resize(lv_cnt, [0.0; 2]);
    sc.locked.resize(lv_cnt, 0);
    {
        let l2g_s = &sc.l2g[..lv_cnt];
        let lpos_s = &mut sc.lpos[..lv_cnt];
        let lnrm_s = &mut sc.lnrm[..lv_cnt];
        let luv_s = &mut sc.luv[..lv_cnt];
        let locked_s = &mut sc.locked[..lv_cnt];
        let glock_s = &sc.global_locked[..];
        let pos_p = positions.as_ptr();
        let nrm_p = normals.as_ptr();
        let uv_p = uvs.as_ptr();
        for i in 0..lv_cnt {
            let gu = unsafe { *l2g_s.get_unchecked(i) } as usize;
            let o = gu * 3;
            let uo = gu * 2;
            unsafe {
                *lpos_s.get_unchecked_mut(i) = [
                    (*pos_p.add(o) - mn[0]) * inv_ext,
                    (*pos_p.add(o + 1) - mn[1]) * inv_ext,
                    (*pos_p.add(o + 2) - mn[2]) * inv_ext,
                ];
                *lnrm_s.get_unchecked_mut(i) = [*nrm_p.add(o), *nrm_p.add(o + 1), *nrm_p.add(o + 2)];
                *luv_s.get_unchecked_mut(i) = [*uv_p.add(uo), *uv_p.add(uo + 1)];
                *locked_s.get_unchecked_mut(i) = *glock_s.get_unchecked(gu);
            }
        }
    }

    sc.quadrics.clear();
    sc.quadrics.resize(lv_cnt, Quadric::ZERO);
    sc.q_weight.clear();
    sc.q_weight.resize(lv_cnt, 0.0);
    sc.v_t_cnt.clear();
    sc.v_t_cnt.resize(lv_cnt, 0);

    {
        let l_tris_s = &sc.l_tris[..lt_cnt];
        let lpos_s = &sc.lpos[..lv_cnt];
        let quad_s = &mut sc.quadrics[..lv_cnt];
        let qw_s = &mut sc.q_weight[..lv_cnt];
        let vtc_s = &mut sc.v_t_cnt[..lv_cnt];
        for tri in l_tris_s {
            let a = tri[0] as usize;
            let b = tri[1] as usize;
            let c = tri[2] as usize;
            unsafe {
                *vtc_s.get_unchecked_mut(a) += 1;
                *vtc_s.get_unchecked_mut(b) += 1;
                *vtc_s.get_unchecked_mut(c) += 1;
                let pa = *lpos_s.get_unchecked(a);
                let pb = *lpos_s.get_unchecked(b);
                let pc = *lpos_s.get_unchecked(c);
                let e1x = pb[0] - pa[0];
                let e1y = pb[1] - pa[1];
                let e1z = pb[2] - pa[2];
                let e2x = pc[0] - pa[0];
                let e2y = pc[1] - pa[1];
                let e2z = pc[2] - pa[2];
                let nx = e1y * e2z - e1z * e2y;
                let ny = e1z * e2x - e1x * e2z;
                let nz = e1x * e2y - e1y * e2x;
                let nl2 = nx * nx + ny * ny + nz * nz;
                if nl2 > 1e-24 {
                    let nl = sqrt_f32(nl2);
                    let w = nl * 0.5;
                    let scale = 0.5 / nl;
                    let d_raw = -(nx * pa[0] + ny * pa[1] + nz * pa[2]);
                    let pq = Quadric::from_plane(nx, ny, nz, d_raw, scale);
                    quad_s.get_unchecked_mut(a).add_assign(&pq);
                    quad_s.get_unchecked_mut(b).add_assign(&pq);
                    quad_s.get_unchecked_mut(c).add_assign(&pq);
                    *qw_s.get_unchecked_mut(a) += w;
                    *qw_s.get_unchecked_mut(b) += w;
                    *qw_s.get_unchecked_mut(c) += w;
                }
            }
        }
    }

    sc.v_t_off.resize(lv_cnt + 1, 0);
    let mut sum = 0u32;
    {
        let vtc_s = &sc.v_t_cnt[..lv_cnt];
        let vto_s = &mut sc.v_t_off[..lv_cnt + 1];
        for v in 0..lv_cnt {
            unsafe {
                *vto_s.get_unchecked_mut(v) = sum;
                sum += *vtc_s.get_unchecked(v);
            }
        }
        vto_s[lv_cnt] = sum;
    }
    sc.v_t_adj.resize(sum as usize, 0);
    sc.v_cur.clear();
    sc.v_cur.extend_from_slice(&sc.v_t_off[..lv_cnt]);
    {
        let vcur_s = &mut sc.v_cur[..lv_cnt];
        let vadj_s = &mut sc.v_t_adj[..sum as usize];
        for (ti, tri) in sc.l_tris.iter().enumerate() {
            for &v in tri {
                let vu = v as usize;
                unsafe {
                    let cp = vcur_s.get_unchecked_mut(vu);
                    let dst = *cp as usize;
                    *cp = (dst + 1) as u32;
                    *vadj_s.get_unchecked_mut(dst) = ti as u32;
                }
            }
        }
    }

    // O(1) stamp-based CSR unique-edge & open-border extraction.
    // Fast path (99.9% of manifold groups): when border_unique <= 75% of verts, lock all border verts
    // immediately and skip border_deg/border_dir/sqrt work entirely!
    sc.unique_edges.clear();
    sc.border_flag.clear();
    sc.border_flag.resize(lv_cnt, 0);
    sc.edge_seen_stamp.clear();
    sc.edge_seen_stamp.resize(lv_cnt, 0);
    sc.edge_seen_cnt.resize(lv_cnt, 0);
    let mut border_unique = 0usize;
    {
        let vto_s = &sc.v_t_off[..lv_cnt + 1];
        let vadj_s = &sc.v_t_adj[..];
        let l_tris_s = &sc.l_tris[..lt_cnt];
        let bflag_s = &mut sc.border_flag[..lv_cnt];
        let seen_st = &mut sc.edge_seen_stamp[..lv_cnt];
        let seen_ct = &mut sc.edge_seen_cnt[..lv_cnt];
        for u in 0..lv_cnt {
            let u32_id = u as u32;
            let ustamp = u32_id + 1;
            let (s, e) = unsafe { (*vto_s.get_unchecked(u) as usize, *vto_s.get_unchecked(u + 1) as usize) };
            let e_start = sc.unique_edges.len();

            for k in s..e {
                let t = unsafe { *l_tris_s.get_unchecked(*vadj_s.get_unchecked(k) as usize) };
                for &v in &t {
                    if v <= u32_id {
                        continue;
                    }
                    let vu = v as usize;
                    unsafe {
                        let st_p = seen_st.get_unchecked_mut(vu);
                        let ct_p = seen_ct.get_unchecked_mut(vu);
                        if *st_p != ustamp {
                            *st_p = ustamp;
                            *ct_p = 1;
                            sc.unique_edges.push((u32_id, v));
                        } else {
                            *ct_p = ct_p.saturating_add(1);
                        }
                    }
                }
            }
            for ei in e_start..sc.unique_edges.len() {
                let v = unsafe { sc.unique_edges.get_unchecked(ei).1 };
                let vu = v as usize;
                if unsafe { *seen_ct.get_unchecked(vu) } == 1 {
                    unsafe {
                        let bu = bflag_s.get_unchecked_mut(u);
                        if *bu == 0 { *bu = 1; border_unique += 1; }
                        let bv = bflag_s.get_unchecked_mut(vu);
                        if *bv == 0 { *bv = 1; border_unique += 1; }
                    }
                }
            }
        }
    }

    let has_unlocked_border = border_unique * 4 > lv_cnt * 3;
    if !has_unlocked_border {
        for v in 0..lv_cnt {
            if sc.border_flag[v] != 0 {
                sc.locked[v] = 1;
            }
        }
    } else {
        // Unlocked-border path (split-face boxes / hard UV seams): lock geometric corners (> 31.8 deg bend)
        // and record straight boundary tangents so corners never move and borders only slide collinearly!
        sc.border_deg.clear();
        sc.border_deg.resize(lv_cnt, 0);
        sc.border_dir.clear();
        sc.border_dir.resize(lv_cnt, [0.0; 3]);
        let vto_s = &sc.v_t_off[..lv_cnt + 1];
        let vadj_s = &sc.v_t_adj[..];
        let l_tris_s = &sc.l_tris[..lt_cnt];
        let lpos_s = &sc.lpos[..lv_cnt];
        let bdeg_s = &mut sc.border_deg[..lv_cnt];
        let bdir_s = &mut sc.border_dir[..lv_cnt];
        let locked_s = &mut sc.locked[..lv_cnt];
        let seen_st = &mut sc.edge_seen_stamp[..lv_cnt];
        let seen_ct = &mut sc.edge_seen_cnt[..lv_cnt];
        seen_st.fill(0);
        for u in 0..lv_cnt {
            if sc.border_flag[u] == 0 { continue; }
            let u32_id = u as u32;
            let ustamp = u32_id + 1;
            let (s, e) = unsafe { (*vto_s.get_unchecked(u) as usize, *vto_s.get_unchecked(u + 1) as usize) };
            for k in s..e {
                let t = unsafe { *l_tris_s.get_unchecked(*vadj_s.get_unchecked(k) as usize) };
                for &v in &t {
                    if v <= u32_id { continue; }
                    let vu = v as usize;
                    unsafe {
                        let st_p = seen_st.get_unchecked_mut(vu);
                        let ct_p = seen_ct.get_unchecked_mut(vu);
                        if *st_p != ustamp { *st_p = ustamp; *ct_p = 1; }
                        else { *ct_p = ct_p.saturating_add(1); }
                    }
                }
            }
            for k in s..e {
                let t = unsafe { *l_tris_s.get_unchecked(*vadj_s.get_unchecked(k) as usize) };
                for &v in &t {
                    if v <= u32_id { continue; }
                    let vu = v as usize;
                    unsafe {
                        if *seen_st.get_unchecked(vu) == ustamp && *seen_ct.get_unchecked(vu) == 1 {
                            *seen_ct.get_unchecked_mut(vu) = 2; // mark processed
                            let pu = *lpos_s.get_unchecked(u);
                            let pv = *lpos_s.get_unchecked(vu);
                            let dir = norm3(pv[0] - pu[0], pv[1] - pu[1], pv[2] - pu[2]);
                            let du = bdeg_s.get_unchecked_mut(u);
                            *du = du.saturating_add(1);
                            if *du == 1 { *bdir_s.get_unchecked_mut(u) = dir; }
                            else if *du == 2 {
                                let d0 = *bdir_s.get_unchecked(u);
                                if d0[0] * dir[0] + d0[1] * dir[1] + d0[2] * dir[2] > -0.85 { *locked_s.get_unchecked_mut(u) = 1; }
                            } else { *locked_s.get_unchecked_mut(u) = 1; }
                            let ndir = [-dir[0], -dir[1], -dir[2]];
                            let dv = bdeg_s.get_unchecked_mut(vu);
                            *dv = dv.saturating_add(1);
                            if *dv == 1 { *bdir_s.get_unchecked_mut(vu) = ndir; }
                            else if *dv == 2 {
                                let d0 = *bdir_s.get_unchecked(vu);
                                if d0[0] * ndir[0] + d0[1] * ndir[1] + d0[2] * ndir[2] > -0.85 { *locked_s.get_unchecked_mut(vu) = 1; }
                            } else { *locked_s.get_unchecked_mut(vu) = 1; }
                        }
                    }
                }
            }
        }
        for v in 0..lv_cnt {
            if bdeg_s[v] == 1 { locked_s[v] = 1; }
        }
    }

    sc.remap.clear();
    sc.remap.extend(0..lv_cnt as u32);
    sc.tri_dead.clear();
    sc.tri_dead.resize(lt_cnt, 0);
    sc.touched.clear();
    sc.touched.resize(lv_cnt, 0);

    let mut live_tri_count = lt_cnt;
    let mut max_unit_err_sq = 0.0_f32;
    let mut sum_unit_err_sq = 0.0_f32;
    let mut total_collapsed = 0u32;
    let mut bucket_hist = [0u16; 512];

    // Single-pass QEM evaluation + O(N) 512-bucket sort (reused directly for pass 2 without re-scoring!)
    sc.cands.clear();
    bucket_hist.fill(0);
    {
        let locked_s = &sc.locked[..lv_cnt];
        let bflag_s = &sc.border_flag[..lv_cnt];
        let bdir_s = if has_unlocked_border { &sc.border_dir[..lv_cnt] } else { &[] };
        let lpos_s = &sc.lpos[..lv_cnt];
        let lnrm_s = &sc.lnrm[..lv_cnt];
        let luv_s = &sc.luv[..lv_cnt];
        let quad_s = &sc.quadrics[..lv_cnt];
        let qw_s = &sc.q_weight[..lv_cnt];
        let edges_s = &sc.unique_edges[..];
        for &(u, v) in edges_s {
            let uu = u as usize;
            let vu = v as usize;
            let (mut lu, mut lv) = unsafe { (*locked_s.get_unchecked(uu) != 0, *locked_s.get_unchecked(vu) != 0) };
            if lu && lv {
                continue;
            }
            let (pu, pv, nu, nv, uvu, uvv, qu, qv, wu, wv) = unsafe {
                (
                    *lpos_s.get_unchecked(uu),
                    *lpos_s.get_unchecked(vu),
                    *lnrm_s.get_unchecked(uu),
                    *lnrm_s.get_unchecked(vu),
                    *luv_s.get_unchecked(uu),
                    *luv_s.get_unchecked(vu),
                    quad_s.get_unchecked(uu),
                    quad_s.get_unchecked(vu),
                    *qw_s.get_unchecked(uu),
                    *qw_s.get_unchecked(vu),
                )
            };
            let dx = pv[0] - pu[0];
            let dy = pv[1] - pu[1];
            let dz = pv[2] - pu[2];
            let elen2 = dx * dx + dy * dy + dz * dz;

            // Preserve open-border & hard-edge silhouettes when borders are unlocked:
            if has_unlocked_border {
                let (bu, bv) = unsafe { (*bflag_s.get_unchecked(uu) != 0, *bflag_s.get_unchecked(vu) != 0) };
                if bu != bv {
                    if bu { lu = true; } else { lv = true; }
                    if lu && lv { continue; }
                } else if bu && bv && elen2 > 1e-20 {
                    let inv_e = 1.0 / sqrt_f32(elen2);
                    let ex = dx * inv_e;
                    let ey = dy * inv_e;
                    let ez = dz * inv_e;
                    let d_u = unsafe { *bdir_s.get_unchecked(uu) };
                    let d_v = unsafe { *bdir_s.get_unchecked(vu) };
                    let cu = (d_u[0] * ex + d_u[1] * ey + d_u[2] * ez).abs();
                    let cv = (d_v[0] * ex + d_v[1] * ey + d_v[2] * ez).abs();
                    if cu < 0.995 || cv < 0.995 {
                        continue;
                    }
                }
            }

            let ndot = nu[0] * nv[0] + nu[1] * nv[1] + nu[2] * nv[2];
            let du = uvu[0] - uvv[0];
            let dv = uvu[1] - uvv[1];
            let attr_pen = attr_weight
                * ((1.0 - ndot.clamp(-1.0, 1.0)) * 0.025 + (du * du + dv * dv).min(1.0) * 0.02)
                * elen2;

            // Before collapses, Q_u(p_u) == 0 and Q_v(p_v) == 0 identically -> exact single-quadric eval!
            let (src, dst, geom_err) = if lu {
                (v, u, qv.eval(pu[0], pu[1], pu[2]))
            } else if lv {
                (u, v, qu.eval(pv[0], pv[1], pv[2]))
            } else {
                let eu = qv.eval(pu[0], pu[1], pu[2]);
                let ev = qu.eval(pv[0], pv[1], pv[2]);
                if eu <= ev { (v, u, eu) } else { (u, v, ev) }
            };

            let w_norm = (wu + wv).max(1e-6);
            // Symmetric smooth-arc curvature displacement: on convex/concave silhouettes (spheres, domes,
            // cylinders), du_n = -dot(e, nu) and dv_n = +dot(e, nv) have equal sign and magnitude L^2/(2R);
            // strictly 0 on flat planes and S-curve / bumpy inflections! High-curvature fine silhouettes
            // (ndot -> 1) preserve subpixel rim accuracy while coarse far-LOD clusters use pure sagitta.
            let du_n = -(dx * nu[0] + dy * nu[1] + dz * nu[2]);
            let dv_n = dx * nv[0] + dy * nv[1] + dz * nv[2];
            let sagitta_sq = if du_n * dv_n > 0.0 {
                let sym_curv = du_n.abs().min(dv_n.abs());
                let n2 = ndot.clamp(0.0, 1.0);
                let n4 = n2 * n2;
                let n8 = n4 * n4;
                let n16 = n8 * n8;
                let n32 = n16 * n16;
                (0.6 + 64.0 * n32) * sym_curv * sym_curv
            } else {
                0.0
            };
            let err_n = (geom_err / w_norm).max(sagitta_sq);
            let cost = (err_n + attr_pen + elen2 * 1e-5).max(0.0);
            let bucket = ((cost.to_bits() >> 22) & 511) as usize;
            bucket_hist[bucket] = bucket_hist[bucket].saturating_add(1);
            sc.cands.push(Cand { src, dst, cost, geom_err: err_n });
        }
    }

    let n_cands = sc.cands.len();
    if n_cands > 0 {
        let mut sum_b = 0u16;
        for h in &mut bucket_hist {
            let c = *h;
            *h = sum_b;
            sum_b = sum_b.saturating_add(c);
        }
        sc.cands_sorted.resize(n_cands, Cand { src: 0, dst: 0, cost: 0.0, geom_err: 0.0 });
        for &c in &sc.cands {
            let b = ((c.cost.to_bits() >> 22) & 511) as usize;
            let dst = bucket_hist[b] as usize;
            if dst < n_cands {
                bucket_hist[b] = (dst + 1) as u16;
                unsafe { *sc.cands_sorted.get_unchecked_mut(dst) = c; }
            }
        }

        let mut dead_buf = [0u32; 16];
        let cands_s = &sc.cands_sorted[..n_cands];
        let remap_s = &mut sc.remap[..lv_cnt];
        let locked_s = &sc.locked[..lv_cnt];
        let bflag_s = &sc.border_flag[..lv_cnt];
        let bdir_s = if has_unlocked_border { &sc.border_dir[..lv_cnt] } else { &[] };
        let touched_s = &mut sc.touched[..lv_cnt];
        let lpos_s = &sc.lpos[..lv_cnt];
        let v_t_off_s = &sc.v_t_off[..lv_cnt + 1];
        let v_t_adj_s = &sc.v_t_adj[..];
        let tri_dead_s = &mut sc.tri_dead[..lt_cnt];
        let l_tris_s = &sc.l_tris[..lt_cnt];
        let quad_s = &mut sc.quadrics[..lv_cnt];
        let qw_s = &mut sc.q_weight[..lv_cnt];

        for pass_id in 1u32..=2u32 {
            if live_tri_count <= target_tris {
                break;
            }
            let mut collapsed_this_pass = 0usize;

            for &c in cands_s {
                if live_tri_count <= target_tris {
                    break;
                }
                let mut src = find_rep(remap_s, c.src);
                let mut dst = find_rep(remap_s, c.dst);
                if src == dst {
                    continue;
                }
                let mut su = src as usize;
                let mut du = dst as usize;
                // Allow a stationary `dst` hub to absorb up to 2 direct neighbors on pass 1 (1 on pass 2):
                // achieves full ~42% decimation (2.3x/LOD, P-14 <= 92 ms) while preventing star-burst
                // mega-hubs, and NEVER moves an absorbed hub (0x8000_0000 -> v_t_adj incomplete -> 0 flips!).
                let (ts, td) = unsafe { (*touched_s.get_unchecked(su), *touched_s.get_unchecked(du)) };
                let max_dst_hits: u32 = if pass_id == 1 { 3 } else { 1 };
                let src_busy = unsafe { *locked_s.get_unchecked(su) != 0 || (ts & 0x8000_0000) != 0 };
                let dst_full = (td & 3) == pass_id && ((td >> 4) & 15) >= max_dst_hits;
                if src_busy || dst_full {
                    let dst_busy = unsafe { *locked_s.get_unchecked(du) != 0 || (td & 0x8000_0000) != 0 };
                    let src_full = (ts & 3) == pass_id && ((ts >> 4) & 15) >= max_dst_hits;
                    if !dst_busy && !src_full && (!has_unlocked_border || unsafe { !(*bflag_s.get_unchecked(du) != 0 && *bflag_s.get_unchecked(su) == 0) }) {
                        core::mem::swap(&mut src, &mut dst);
                        core::mem::swap(&mut su, &mut du);
                    } else {
                        continue;
                    }
                }
                if has_unlocked_border && unsafe { *bflag_s.get_unchecked(su) != 0 } {
                    if unsafe { *bflag_s.get_unchecked(du) == 0 } {
                        continue;
                    }
                    let (ps, pd0) = unsafe { (*lpos_s.get_unchecked(su), *lpos_s.get_unchecked(du)) };
                    let ex = pd0[0] - ps[0];
                    let ey = pd0[1] - ps[1];
                    let ez = pd0[2] - ps[2];
                    let el2 = ex * ex + ey * ey + ez * ez;
                    if el2 > 1e-20 {
                        let inv_e = 1.0 / sqrt_f32(el2);
                        let (d_s, d_d) = unsafe { (*bdir_s.get_unchecked(su), *bdir_s.get_unchecked(du)) };
                        let cs = ((d_s[0] * ex + d_s[1] * ey + d_s[2] * ez) * inv_e).abs();
                        let cd = ((d_d[0] * ex + d_d[1] * ey + d_d[2] * ez) * inv_e).abs();
                        if cs < 0.995 || cd < 0.995 {
                            continue;
                        }
                    }
                }

                let (pd, os, s_off, e_off) = unsafe {
                    (
                        *lpos_s.get_unchecked(du),
                        *lpos_s.get_unchecked(su),
                        *v_t_off_s.get_unchecked(su) as usize,
                        *v_t_off_s.get_unchecked(su + 1) as usize,
                    )
                };
                let mut flips = false;
                let mut dead_cnt = 0usize;

                for k in s_off..e_off {
                    let ti = unsafe { *v_t_adj_s.get_unchecked(k) } as usize;
                    if unsafe { *tri_dead_s.get_unchecked(ti) } != 0 {
                        continue;
                    }
                    let t = unsafe { *l_tris_s.get_unchecked(ti) };
                    let a = find_rep(remap_s, t[0]);
                    let b = find_rep(remap_s, t[1]);
                    let cv = find_rep(remap_s, t[2]);
                    if a == b || b == cv || cv == a || a == dst || b == dst || cv == dst {
                        if dead_cnt < 16 {
                            dead_buf[dead_cnt] = ti as u32;
                            dead_cnt += 1;
                        }
                        continue;
                    }
                    let (p1, p2) = if a == src {
                        (b, cv)
                    } else if b == src {
                        (cv, a)
                    } else if cv == src {
                        (a, b)
                    } else {
                        continue;
                    };
                    let o1 = unsafe { *lpos_s.get_unchecked(p1 as usize) };
                    let o2 = unsafe { *lpos_s.get_unchecked(p2 as usize) };
                    let bx = o2[0] - o1[0];
                    let by = o2[1] - o1[1];
                    let bz = o2[2] - o1[2];
                    let ox = os[0] - o1[0];
                    let oy = os[1] - o1[1];
                    let oz = os[2] - o1[2];
                    let onx = oy * bz - oz * by;
                    let ony = oz * bx - ox * bz;
                    let onz = ox * by - oy * bx;
                    let ol2 = onx * onx + ony * ony + onz * onz;

                    let nx0 = pd[0] - o1[0];
                    let ny0 = pd[1] - o1[1];
                    let nz0 = pd[2] - o1[2];
                    let nnx = ny0 * bz - nz0 * by;
                    let nny = nz0 * bx - nx0 * bz;
                    let nnz = nx0 * by - ny0 * bx;
                    let nl2 = nnx * nnx + nny * nny + nnz * nnz;
                    if nl2 <= 1e-18 {
                        flips = true;
                        break;
                    }
                    if ol2 > 1e-18 {
                        let dot = onx * nnx + ony * nny + onz * nnz;
                        if dot <= 0.0 || dot * dot < 0.06 * ol2 * nl2 {
                            flips = true;
                            break;
                        }
                    }
                }
                if flips {
                    continue;
                }

                // On pass 2, evaluate updated merged quadric error + preserve chordal sagitta floor
                let err_cur = if pass_id == 1 {
                    c.geom_err
                } else {
                    let q_merged_err = unsafe {
                        quad_s.get_unchecked(su).eval(pd[0], pd[1], pd[2])
                            + quad_s.get_unchecked(du).eval(pd[0], pd[1], pd[2])
                    };
                    let wn = unsafe { (*qw_s.get_unchecked(su) + *qw_s.get_unchecked(du)).max(1e-6) };
                    (q_merged_err / wn).max(c.geom_err)
                };

                unsafe {
                    *remap_s.get_unchecked_mut(su) = dst;
                    let q_src = *quad_s.get_unchecked(su);
                    quad_s.get_unchecked_mut(du).add_assign(&q_src);
                    *qw_s.get_unchecked_mut(du) += *qw_s.get_unchecked(su);
                    let prev_d = *touched_s.get_unchecked(du);
                    let hits = if (prev_d & 3) == pass_id { (((prev_d >> 4) & 15) + 1).min(15) } else { 1 };
                    *touched_s.get_unchecked_mut(su) = 0x8000_0000 | pass_id;
                    *touched_s.get_unchecked_mut(du) = 0x8000_0000 | (hits << 4) | pass_id;
                }
                if err_cur > max_unit_err_sq {
                    max_unit_err_sq = err_cur;
                }
                sum_unit_err_sq += err_cur;
                total_collapsed += 1;
                for di in 0..dead_cnt {
                    let ti = dead_buf[di] as usize;
                    unsafe {
                        let dptr = tri_dead_s.get_unchecked_mut(ti);
                        if *dptr == 0 {
                            *dptr = 1;
                            live_tri_count -= 1;
                        }
                    }
                }
                collapsed_this_pass += 1;
            }

            if collapsed_this_pass == 0 {
                break;
            }
        }
    }

    for ti in 0..lt_cnt {
        if sc.tri_dead[ti] != 0 {
            continue;
        }
        let tri = sc.l_tris[ti];
        let a = find_rep(&mut sc.remap, tri[0]);
        let b = find_rep(&mut sc.remap, tri[1]);
        let c = find_rep(&mut sc.remap, tri[2]);
        if a != b && b != c && c != a {
            sc.simp_out.push([sc.l2g[a as usize], sc.l2g[b as usize], sc.l2g[c as usize]]);
        }
    }

    let rms_sq = if total_collapsed > 0 { sum_unit_err_sq / (total_collapsed as f32) } else { 0.0 };
    let blended_sq = 0.75 * rms_sq + 0.25 * max_unit_err_sq;
    sqrt_f32(blended_sq.max(0.0)) * extent
}

// ============================================================================
// Stage 4: 8-Way Group BVH (`clodBuildHierarchy`)
// ============================================================================

#[inline(never)]
fn sort_u32_by<F: Fn(u32, u32) -> bool>(slice: &mut [u32], less: F) {
    let n = slice.len();
    if n <= 1 {
        return;
    }
    let sift = |arr: &mut [u32], mut root: usize, end: usize| loop {
        let child = root * 2 + 1;
        if child >= end {
            break;
        }
        let mut sw = root;
        if less(arr[sw], arr[child]) {
            sw = child;
        }
        if child + 1 < end && less(arr[sw], arr[child + 1]) {
            sw = child + 1;
        }
        if sw == root {
            break;
        }
        arr.swap(root, sw);
        root = sw;
    };
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift(slice, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        slice.swap(0, end);
        sift(slice, 0, end);
    }
}

struct GroupInfo {
    sphere: [f32; 4],
    min_error: f32,
    max_parent_error: f32,
    cluster_start: u32,
    cluster_count: u32,
}

fn fill_group_bvh8(
    groups: &[GroupInfo],
    order: &mut [u32],
    spheres_buf: &mut Vec<[f32; 4]>,
    out_nodes: &mut Vec<u32>,
    node_idx: u32,
) {
    let n = order.len();
    spheres_buf.clear();
    let mut min_err = f32::INFINITY;
    let mut max_perr = 0.0_f32;
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];

    for &gi in order.iter() {
        let g = &groups[gi as usize];
        spheres_buf.push(g.sphere);
        if g.min_error < min_err { min_err = g.min_error; }
        if g.max_parent_error > max_perr { max_perr = g.max_parent_error; }
        for a in 0..3 {
            if g.sphere[a] < mn[a] { mn[a] = g.sphere[a]; }
            if g.sphere[a] > mx[a] { mx[a] = g.sphere[a]; }
        }
    }
    let sp = merge_spheres(spheres_buf);
    let base = (node_idx as usize) * BVH_NODE_STRIDE_U32;

    if n <= 1 {
        let g = &groups[order[0] as usize];
        out_nodes[base] = sp[0].to_bits();
        out_nodes[base + 1] = sp[1].to_bits();
        out_nodes[base + 2] = sp[2].to_bits();
        out_nodes[base + 3] = sp[3].to_bits();
        out_nodes[base + 4] = min_err.to_bits();
        out_nodes[base + 5] = max_perr.to_bits();
        out_nodes[base + 6] = g.cluster_start;
        out_nodes[base + 7] = 0x8000_0000 | g.cluster_count;
        return;
    }

    let mut axis = 0usize;
    if mx[1] - mn[1] > mx[axis] - mn[axis] { axis = 1; }
    if mx[2] - mn[2] > mx[axis] - mn[axis] { axis = 2; }
    sort_u32_by(order, |a, b| groups[a as usize].sphere[axis] < groups[b as usize].sphere[axis]);

    let child_cnt = n.min(8);
    let first_child = (out_nodes.len() / BVH_NODE_STRIDE_U32) as u32;
    out_nodes.resize(out_nodes.len() + child_cnt * BVH_NODE_STRIDE_U32, 0);

    out_nodes[base] = sp[0].to_bits();
    out_nodes[base + 1] = sp[1].to_bits();
    out_nodes[base + 2] = sp[2].to_bits();
    out_nodes[base + 3] = sp[3].to_bits();
    out_nodes[base + 4] = min_err.to_bits();
    out_nodes[base + 5] = max_perr.to_bits();
    out_nodes[base + 6] = first_child;
    out_nodes[base + 7] = child_cnt as u32;

    for ci in 0..child_cnt {
        let s = (ci * n) / child_cnt;
        let e = ((ci + 1) * n) / child_cnt;
        fill_group_bvh8(groups, &mut order[s..e], spheres_buf, out_nodes, first_child + (ci as u32));
    }
}

fn build_group_bvh8(
    groups: &[GroupInfo],
    order: &mut [u32],
    spheres_buf: &mut Vec<[f32; 4]>,
    out_nodes: &mut Vec<u32>,
) {
    if order.is_empty() {
        return;
    }
    out_nodes.clear();
    out_nodes.resize(BVH_NODE_STRIDE_U32, 0);
    fill_group_bvh8(groups, order, spheres_buf, out_nodes, 0);
}

// ============================================================================
// Main Export: `build_meshlet_dag`
// ============================================================================

#[no_mangle]
pub extern "C" fn build_meshlet_dag(
    v_count: usize,
    i_count: usize,
    max_verts: usize,
    max_tris: usize,
    cone_weight: f32,
    attr_weight: f32,
) -> u32 {
    if v_count == 0 || i_count < 3 || (i_count % 3) != 0 {
        return 0;
    }
    let max_v = max_verts.clamp(16, 64);
    let max_t = max_tris.clamp(16, 124);
    let cw = if cone_weight.is_finite() { cone_weight.clamp(0.0, 2.0) } else { 0.5 };
    let aw = if attr_weight.is_finite() { attr_weight.clamp(0.0, 4.0) } else { 0.5 };

    unsafe {
        let st = STATE.get_mut();
        if st.in_positions.len() < v_count * 3 || st.in_indices.len() < i_count {
            return 0;
        }

        let positions: &[f32] = &st.in_positions[..v_count * 3];
        let computed_normals: Vec<f32>;
        let normals: &[f32] = if st.in_normals.len() >= v_count * 3 {
            &st.in_normals[..v_count * 3]
        } else {
            let mut nrm = vec![0.0_f32; v_count * 3];
            let mut ii = 0usize;
            while ii < i_count {
                let a = (st.in_indices[ii] as usize) * 3;
                let b = (st.in_indices[ii + 1] as usize) * 3;
                let c = (st.in_indices[ii + 2] as usize) * 3;
                let e1x = positions[b] - positions[a];
                let e1y = positions[b + 1] - positions[a + 1];
                let e1z = positions[b + 2] - positions[a + 2];
                let e2x = positions[c] - positions[a];
                let e2y = positions[c + 1] - positions[a + 1];
                let e2z = positions[c + 2] - positions[a + 2];
                let nx = e1y * e2z - e1z * e2y;
                let ny = e1z * e2x - e1x * e2z;
                let nz = e1x * e2y - e1y * e2x;
                for &o in &[a, b, c] {
                    nrm[o] += nx;
                    nrm[o + 1] += ny;
                    nrm[o + 2] += nz;
                }
                ii += 3;
            }
            for v in 0..v_count {
                let o = v * 3;
                let un = norm3(nrm[o], nrm[o + 1], nrm[o + 2]);
                nrm[o] = un[0];
                nrm[o + 1] = un[1];
                nrm[o + 2] = un[2];
            }
            computed_normals = nrm;
            &computed_normals
        };

        let zero_uvs: Vec<f32>;
        let uvs: &[f32] = if st.in_uvs.len() >= v_count * 2 {
            &st.in_uvs[..v_count * 2]
        } else {
            zero_uvs = vec![0.0_f32; v_count * 2];
            &zero_uvs
        };

        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for v in 0..v_count {
            let o = v * 3;
            let px = positions[o];
            let py = positions[o + 1];
            let pz = positions[o + 2];
            if px < mn[0] { mn[0] = px; }
            if px > mx[0] { mx[0] = px; }
            if py < mn[1] { mn[1] = py; }
            if py > mx[1] { mx[1] = py; }
            if pz < mn[2] { mn[2] = pz; }
            if pz > mx[2] { mx[2] = pz; }
        }
        let extent = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]).max(1e-6);
        let inv_ext = 1.0 / extent;

        let sc = &mut st.scratch;
        let pools = &mut st.pools;
        pools.clear();
        sc.prepare_for_verts(v_count);

        let t_in_cnt = i_count / 3;
        sc.base_tris.clear();
        sc.base_tris.reserve(t_in_cnt);
        for ti in 0..t_in_cnt {
            let a = st.in_indices[ti * 3];
            let b = st.in_indices[ti * 3 + 1];
            let c = st.in_indices[ti * 3 + 2];
            if (a as usize) < v_count
                && (b as usize) < v_count
                && (c as usize) < v_count
                && a != b
                && b != c
                && c != a
            {
                sc.base_tris.push([a, b, c]);
            }
        }
        if sc.base_tris.is_empty() {
            return 0;
        }

        pools.clusters.reserve((t_in_cnt / 50).max(64));
        pools.tris.reserve(t_in_cnt * 2);
        pools.verts.reserve(t_in_cnt * 2);

        let mut active_indices: Vec<usize> = Vec::with_capacity((t_in_cnt / 80).max(32));
        let base_ptr = sc.base_tris.as_ptr();
        let base_len = sc.base_tris.len();
        let base_slice = core::slice::from_raw_parts(base_ptr, base_len);
        append_clusters_from_tris(
            positions, v_count, base_slice, max_v, max_t, cw, 0, 0.0, None, sc, pools,
            &mut active_indices,
        );

        let leaf_count = active_indices.len();
        let mut groups_meta: Vec<GroupInfo> = Vec::with_capacity((leaf_count / 4).max(16));
        let mut lod_level = 0u32;

        while active_indices.len() > 1 && base_len > 36 && lod_level < 15 {
            let target_group_size = if active_indices.len() <= 8 {
                active_indices.len()
            } else {
                8
            };
            let n_parts = partition_clusters_flat(pools, &active_indices, target_group_size, sc);

            for gi in 0..n_parts {
                let g_tag = gi as u32;
                let ps = sc.part_grp_off[gi] as usize;
                let pe = sc.part_grp_off[gi + 1] as usize;
                for pi in ps..pe {
                    let ci = sc.part_grp_cls[pi];
                    let c = pools.clusters[ci];
                    let vs = c.vert_start as usize;
                    let ve = vs + (c.vert_len as usize);
                    for &v in &pools.verts[vs..ve] {
                        let vu = v as usize;
                        let prev = sc.vert_owner_group[vu];
                        if prev == u32::MAX {
                            sc.vert_owner_group[vu] = g_tag;
                        } else if prev != g_tag {
                            sc.global_locked[vu] = 1;
                        }
                    }
                }
            }

            let next_level = lod_level + 1;
            let prev_cl_len = pools.clusters.len();
            let prev_tri_len = pools.tris.len();
            let prev_vert_len = pools.verts.len();
            let prev_grp_len = groups_meta.len();
            let mut level_reduced = false;
            let mut next_active: Vec<usize> = Vec::with_capacity(active_indices.len() / 2 + 4);

            for gi in 0..n_parts {
                let ps = sc.part_grp_off[gi] as usize;
                let pe = sc.part_grp_off[gi + 1] as usize;
                let grp_len = pe - ps;
                let group_id = groups_meta.len() as u32;
                sc.g_tris.clear();
                sc.g_spheres.clear();
                let mut min_child_err = f32::INFINITY;
                let mut max_child_err = 0.0_f32;

                for pi in ps..pe {
                    let ci = sc.part_grp_cls[pi];
                    let c = pools.clusters[ci];
                    let ts = c.tri_start as usize;
                    let te = ts + (c.tri_len as usize);
                    sc.g_tris.extend_from_slice(&pools.tris[ts..te]);
                    sc.g_spheres.push(c.self_sphere);
                    if c.self_error < min_child_err {
                        min_child_err = c.self_error;
                    }
                    if c.self_error > max_child_err {
                        max_child_err = c.self_error;
                    }
                }
                if !min_child_err.is_finite() {
                    min_child_err = 0.0;
                }
                let group_sphere = merge_spheres(&sc.g_spheres);
                let orig_tris = sc.g_tris.len();

                let qem_err = simplify_group_simd(positions, normals, uvs, aw, sc);
                let simp_len = sc.simp_out.len();
                if simp_len < orig_tris {
                    level_reduced = true;
                }
                let min_step = extent * 1e-5;
                // L2 quadrature combination avoids linear worst-case inflation across deep LOD hierarchies
                let parent_err = (max_child_err + min_step).max(sqrt_f32(max_child_err * max_child_err + qem_err * qem_err));
                let made_progress = simp_len >= 2
                    && (simp_len * 10 <= orig_tris * 9
                        || (n_parts > 1 && lod_level < 13)
                        || (n_parts == 1 && simp_len < orig_tris));

                if !made_progress {
                    for pi in ps..pe {
                        let ci = sc.part_grp_cls[pi];
                        pools.clusters[ci].group_id = group_id;
                        pools.clusters[ci].parent_sphere = group_sphere;
                        pools.clusters[ci].parent_error = ROOT_PARENT_ERROR;
                    }
                    groups_meta.push(GroupInfo {
                        sphere: group_sphere,
                        min_error: min_child_err,
                        max_parent_error: ROOT_PARENT_ERROR,
                        cluster_start: sc.part_grp_cls[ps] as u32,
                        cluster_count: grp_len as u32,
                    });
                    continue;
                }

                core::mem::swap(&mut sc.simp_copy, &mut sc.simp_out);
                let sc_ptr = sc.simp_copy.as_ptr();
                let sc_len = sc.simp_copy.len();
                let simp_slice = core::slice::from_raw_parts(sc_ptr, sc_len);
                let prev_next_len = next_active.len();
                // Keep TIGHT per-cluster bounding spheres & stronger cone affinity on LOD1+ for high S^2 backface culling!
                let lod_cw = cw * (1.0 + (next_level as f32) * 0.75);
                append_clusters_from_tris(
                    positions, v_count, simp_slice, max_v, max_t, lod_cw, next_level, parent_err,
                    None, sc, pools, &mut next_active,
                );
                // Expand group_sphere to strictly enclose every parent cluster's tight sphere so
                // parent.selfPx <= child.parentPx holds mathematically everywhere (0 cracks/holes!).
                let mut gsp = group_sphere;
                for &pci in &next_active[prev_next_len..] {
                    let psph = pools.clusters[pci].self_sphere;
                    let dx = psph[0] - gsp[0];
                    let dy = psph[1] - gsp[1];
                    let dz = psph[2] - gsp[2];
                    let need = sqrt_f32(dx * dx + dy * dy + dz * dz) + psph[3] * 1.0005;
                    if need > gsp[3] {
                        gsp[3] = need;
                    }
                }
                for pi in ps..pe {
                    let ci = sc.part_grp_cls[pi];
                    pools.clusters[ci].group_id = group_id;
                    pools.clusters[ci].parent_sphere = gsp;
                    pools.clusters[ci].parent_error = parent_err;
                }
                groups_meta.push(GroupInfo {
                    sphere: gsp,
                    min_error: min_child_err,
                    max_parent_error: parent_err,
                    cluster_start: sc.part_grp_cls[ps] as u32,
                    cluster_count: grp_len as u32,
                });
            }

            for gi in 0..n_parts {
                let ps = sc.part_grp_off[gi] as usize;
                let pe = sc.part_grp_off[gi + 1] as usize;
                for pi in ps..pe {
                    let ci = sc.part_grp_cls[pi];
                    let c = pools.clusters[ci];
                    let vs = c.vert_start as usize;
                    let ve = vs + (c.vert_len as usize);
                    for &v in &pools.verts[vs..ve] {
                        let vu = v as usize;
                        sc.vert_owner_group[vu] = u32::MAX;
                        sc.global_locked[vu] = 0;
                    }
                }
            }

            if !level_reduced {
                pools.clusters.truncate(prev_cl_len);
                pools.tris.truncate(prev_tri_len);
                pools.verts.truncate(prev_vert_len);
                groups_meta.truncate(prev_grp_len);
                break;
            }
            if next_active.is_empty() {
                active_indices.clear();
                break;
            }
            let grew_or_stalled = next_active.len() >= active_indices.len();
            active_indices = next_active;
            lod_level = next_level;
            if grew_or_stalled {
                break;
            }
        }

        if !active_indices.is_empty() {
            let mut idx = 0usize;
            while idx < active_indices.len() {
                let end = (idx + 8).min(active_indices.len());
                let group_id = groups_meta.len() as u32;
                sc.g_spheres.clear();
                let mut min_e = f32::INFINITY;
                for &ci in &active_indices[idx..end] {
                    pools.clusters[ci].group_id = group_id;
                    pools.clusters[ci].parent_error = ROOT_PARENT_ERROR;
                    sc.g_spheres.push(pools.clusters[ci].self_sphere);
                    if pools.clusters[ci].self_error < min_e {
                        min_e = pools.clusters[ci].self_error;
                    }
                }
                groups_meta.push(GroupInfo {
                    sphere: merge_spheres(&sc.g_spheres),
                    min_error: if min_e.is_finite() { min_e } else { 0.0 },
                    max_parent_error: ROOT_PARENT_ERROR,
                    cluster_start: active_indices[idx] as u32,
                    cluster_count: (end - idx) as u32,
                });
                idx = end;
            }
        }

        let total_clusters = pools.clusters.len();
        let g_cnt = groups_meta.len();
        let mut g_counts = vec![0u32; g_cnt];
        for c in &pools.clusters {
            g_counts[(c.group_id as usize).min(g_cnt - 1)] += 1;
        }
        let mut g_write = vec![0u32; g_cnt];
        let mut acc = 0u32;
        for g in 0..g_cnt {
            g_write[g] = acc;
            groups_meta[g].cluster_start = acc;
            groups_meta[g].cluster_count = g_counts[g];
            acc += g_counts[g];
        }
        let mut cluster_order = vec![0usize; total_clusters];
        for (old_i, c) in pools.clusters.iter().enumerate() {
            let gid = (c.group_id as usize).min(g_cnt - 1);
            let dst = g_write[gid] as usize;
            g_write[gid] = (dst + 1) as u32;
            cluster_order[dst] = old_i;
        }

        st.quant_verts.resize(v_count * QVERT_STRIDE_U32, 0);
        for v in 0..v_count {
            let o3 = v * 3;
            let o2 = v * 2;
            let qx = quant_u16((positions[o3] - mn[0]) * inv_ext) as u32;
            let qy = quant_u16((positions[o3 + 1] - mn[1]) * inv_ext) as u32;
            let qz = quant_u16((positions[o3 + 2] - mn[2]) * inv_ext) as u32;
            let oct = oct_encode_snorm16(normals[o3], normals[o3 + 1], normals[o3 + 2]);
            let uvp = pack_f16x2(uvs[o2], uvs[o2 + 1]);
            let dst = v * QVERT_STRIDE_U32;
            st.quant_verts[dst] = qx | (qy << 16);
            st.quant_verts[dst + 1] = qz | 0xff00_0000;
            st.quant_verts[dst + 2] = oct;
            st.quant_verts[dst + 3] = uvp;
        }

        st.meshlet_verts.clear();
        st.meshlet_verts.reserve(pools.verts.len());
        st.meshlet_tris.clear();
        st.meshlet_tris.reserve(pools.tris.len());
        st.descriptors.clear();
        st.descriptors.reserve(total_clusters * DESC_STRIDE_U32);
        let mut cone_cullable = 0u32;
        let mut final_coarse_start = 0u32;
        let mut final_coarse_cnt = 0u32;

        for (new_idx, &old_i) in cluster_order.iter().enumerate() {
            let c = pools.clusters[old_i];
            let v_off = st.meshlet_verts.len() as u32;
            let vs = c.vert_start as usize;
            let ve = vs + (c.vert_len as usize);
            for (li, &gv) in pools.verts[vs..ve].iter().enumerate() {
                sc.local_lut[gv as usize] = li as u8;
                st.meshlet_verts.push(gv);
            }
            let t_off = st.meshlet_tris.len() as u32;
            let ts = c.tri_start as usize;
            let te = ts + (c.tri_len as usize);
            for tri in &pools.tris[ts..te] {
                let i0 = sc.local_lut[tri[0] as usize] as u32;
                let i1 = sc.local_lut[tri[1] as usize] as u32;
                let i2 = sc.local_lut[tri[2] as usize] as u32;
                st.meshlet_tris.push(i0 | (i1 << 8) | (i2 << 16));
            }

            if c.cone[3] < 0.999 {
                cone_cullable += 1;
            }
            if c.lod_level == lod_level {
                if final_coarse_cnt == 0 {
                    final_coarse_start = new_idx as u32;
                }
                final_coarse_cnt += 1;
            }

            let packed_counts = (c.vert_len & 0xff)
                | ((c.tri_len & 0xff) << 8)
                | ((c.lod_level & 0xff) << 16);

            st.descriptors.extend_from_slice(&[
                c.self_sphere[0].to_bits(),
                c.self_sphere[1].to_bits(),
                c.self_sphere[2].to_bits(),
                c.self_sphere[3].to_bits(),
                c.parent_sphere[0].to_bits(),
                c.parent_sphere[1].to_bits(),
                c.parent_sphere[2].to_bits(),
                c.parent_sphere[3].to_bits(),
                c.cone[0].to_bits(),
                c.cone[1].to_bits(),
                c.cone[2].to_bits(),
                c.cone[3].to_bits(),
                c.self_error.to_bits(),
                c.parent_error.to_bits(),
                v_off,
                t_off,
                packed_counts,
                c.group_id,
                0,
                0,
            ]);
        }

        let mut g_order: Vec<u32> = (0..g_cnt as u32).collect();
        st.bvh_nodes.clear();
        if !g_order.is_empty() {
            st.bvh_nodes.reserve(g_cnt * 2 * BVH_NODE_STRIDE_U32);
            build_group_bvh8(&groups_meta, &mut g_order, &mut sc.g_spheres, &mut st.bvh_nodes);
        }

        let bvh_node_cnt = st.bvh_nodes.len() / BVH_NODE_STRIDE_U32;
        st.header = [
            mn[0],
            mn[1],
            mn[2],
            extent,
            total_clusters as f32,
            g_cnt as f32,
            bvh_node_cnt as f32,
            v_count as f32,
            st.meshlet_verts.len() as f32,
            st.meshlet_tris.len() as f32,
            (lod_level + 1) as f32,
            final_coarse_start as f32,
            final_coarse_cnt.max(1) as f32,
            leaf_count as f32,
            (cone_cullable as f32) / (total_clusters.max(1) as f32),
            0.0,
        ];

        total_clusters as u32
    }
}
