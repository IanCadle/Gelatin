//! Gelatin 4 `#![no_std]` SIMD128 Binned-SAH (16-32 bins) BLAS builder +
//! 8-Wide Compressed BVH (CWBVH, Ylitie-Karras-Laine HPG 2017) with 8-bit quantized child AABBs
//! packed into flat 80-byte (5 x `vec4<u32>`) GPU-uploadable nodes for baseline WGSL 1.0.

#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use gelatin_abi::math::{abs_f32, ceil_f32, floor_f32};
use gelatin_abi::{resize_staging, shrink_vec, WasmCell};

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

gelatin_abi::wasm_no_std_runtime!();

/// 80 bytes = 20 x u32 = 5 x vec4<u32> per CWBVH node.
pub const CWBVH_NODE_STRIDE_U32: usize = 20;

struct BvhState {
    in_positions: Vec<f32>,
    in_indices: Vec<u32>,
    /// Flat 80-byte CWBVH nodes (20 u32s per node).
    cwbvh_nodes: Vec<u32>,
    /// Reordered original triangle indices (contiguous per leaf).
    tri_indices: Vec<u32>,
    /// [minX, minY, minZ, maxX, maxY, maxZ, nodeCount, triCount, binCount, leafCount, 0, 0]
    header: [f32; 12],
    /// Last raycast output: [t, triIdx, u, v, triTests, nodeVisits]
    ray_result: [f32; 6],
}

impl BvhState {
    const fn new() -> Self {
        Self {
            in_positions: Vec::new(),
            in_indices: Vec::new(),
            cwbvh_nodes: Vec::new(),
            tri_indices: Vec::new(),
            header: [0.0; 12],
            ray_result: [0.0; 6],
        }
    }
}

static STATE: WasmCell<BvhState> = WasmCell::new(BvhState::new());

#[no_mangle]
pub extern "C" fn reserve_positions(len: usize) -> *mut f32 {
    unsafe { resize_staging(&mut STATE.get_mut().in_positions, len, 64_000_000, 0.0) }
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
pub extern "C" fn get_nodes_ptr() -> *const u32 {
    unsafe { STATE.get_ref().cwbvh_nodes.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_tri_indices_ptr() -> *const u32 {
    unsafe { STATE.get_ref().tri_indices.as_ptr() }
}

#[no_mangle]
pub extern "C" fn get_ray_result_ptr() -> *const f32 {
    unsafe { STATE.get_ref().ray_result.as_ptr() }
}

#[no_mangle]
pub extern "C" fn shrink_bvh_arena() {
    unsafe {
        let st = STATE.get_mut();
        shrink_vec(&mut st.in_positions);
        shrink_vec(&mut st.in_indices);
        shrink_vec(&mut st.cwbvh_nodes);
        shrink_vec(&mut st.tri_indices);
    }
}

// ============================================================================
// SIMD128 AABB Helpers
// ============================================================================

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Aabb {
    mn: [f32; 4],
    mx: [f32; 4],
}

impl Aabb {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            mn: [f32::INFINITY; 4],
            mx: [f32::NEG_INFINITY; 4],
        }
    }

    #[inline(always)]
    fn grow_point(&mut self, p: [f32; 4]) {
        #[cfg(target_arch = "wasm32")]
        unsafe {
            let vp = v128_load(p.as_ptr() as *const v128);
            let cur_mn = v128_load(self.mn.as_ptr() as *const v128);
            let cur_mx = v128_load(self.mx.as_ptr() as *const v128);
            v128_store(self.mn.as_mut_ptr() as *mut v128, f32x4_min(cur_mn, vp));
            v128_store(self.mx.as_mut_ptr() as *mut v128, f32x4_max(cur_mx, vp));
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        for a in 0..3 {
            if p[a] < self.mn[a] { self.mn[a] = p[a]; }
            if p[a] > self.mx[a] { self.mx[a] = p[a]; }
        }
    }

    #[inline(always)]
    fn grow_aabb(&mut self, other: &Aabb) {
        #[cfg(target_arch = "wasm32")]
        unsafe {
            let a_mn = v128_load(self.mn.as_ptr() as *const v128);
            let b_mn = v128_load(other.mn.as_ptr() as *const v128);
            v128_store(self.mn.as_mut_ptr() as *mut v128, f32x4_min(a_mn, b_mn));
            let a_mx = v128_load(self.mx.as_ptr() as *const v128);
            let b_mx = v128_load(other.mx.as_ptr() as *const v128);
            v128_store(self.mx.as_mut_ptr() as *mut v128, f32x4_max(a_mx, b_mx));
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        for a in 0..3 {
            if other.mn[a] < self.mn[a] { self.mn[a] = other.mn[a]; }
            if other.mx[a] > self.mx[a] { self.mx[a] = other.mx[a]; }
        }
    }

    #[inline(always)]
    fn half_area(&self) -> f32 {
        let ex = (self.mx[0] - self.mn[0]).max(0.0);
        let ey = (self.mx[1] - self.mn[1]).max(0.0);
        let ez = (self.mx[2] - self.mn[2]).max(0.0);
        ex * ey + ey * ez + ez * ex
    }
}

#[derive(Clone, Copy)]
struct TriBounds {
    aabb: Aabb,
    cent: [f32; 4],
}

#[derive(Clone, Copy)]
struct BinNode {
    aabb: Aabb,
    left: u32,      // left child index, or start into tri_order if count > 0
    right: u32,     // right child index
    count: u32,     // 0 for internal, > 0 for leaf
}

// ============================================================================
// Stage 1: 16..32 Bin SAH Binary BVH Builder
// ============================================================================

fn build_sah_binary(
    tri_bounds: &[TriBounds],
    tri_order: &mut [u32],
    start: usize,
    end: usize,
    num_bins: usize,
    max_leaf: usize,
    nodes: &mut Vec<BinNode>,
) -> u32 {
    let count = end - start;
    let mut node_box = Aabb::empty();
    let mut cent_box = Aabb::empty();
    for i in start..end {
        let tb = &tri_bounds[tri_order[i] as usize];
        node_box.grow_aabb(&tb.aabb);
        cent_box.grow_point(tb.cent);
    }

    let node_idx = nodes.len() as u32;
    if count <= max_leaf {
        nodes.push(BinNode {
            aabb: node_box,
            left: start as u32,
            right: 0,
            count: count as u32,
        });
        return node_idx;
    }

    let parent_area = node_box.half_area().max(1e-20);
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f32;

    let bins = num_bins.clamp(8, 32);
    let mut bin_boxes = [Aabb::empty(); 32];
    let mut bin_counts = [0u32; 32];
    let mut right_area = [0.0_f32; 32];
    let mut right_cnt = [0u32; 32];

    for axis in 0..3 {
        let c_min = cent_box.mn[axis];
        let c_ext = cent_box.mx[axis] - c_min;
        if c_ext <= 1e-12 {
            continue;
        }
        for b in 0..bins {
            bin_boxes[b] = Aabb::empty();
            bin_counts[b] = 0;
        }
        let scale = (bins as f32) / c_ext;
        for i in start..end {
            let tb = &tri_bounds[tri_order[i] as usize];
            let mut b = ((tb.cent[axis] - c_min) * scale) as usize;
            if b >= bins {
                b = bins - 1;
            }
            bin_counts[b] += 1;
            bin_boxes[b].grow_aabb(&tb.aabb);
        }

        // Suffix sweep (right side)
        let mut r_box = Aabb::empty();
        let mut r_c = 0u32;
        for b in (1..bins).rev() {
            r_c += bin_counts[b];
            if bin_counts[b] > 0 {
                r_box.grow_aabb(&bin_boxes[b]);
            }
            right_cnt[b - 1] = r_c;
            right_area[b - 1] = if r_c > 0 { r_box.half_area() } else { 0.0 };
        }

        // Prefix sweep (left side) + SAH cost evaluation
        let mut l_box = Aabb::empty();
        let mut l_c = 0u32;
        for b in 0..(bins - 1) {
            l_c += bin_counts[b];
            if bin_counts[b] > 0 {
                l_box.grow_aabb(&bin_boxes[b]);
            }
            let r_c_here = right_cnt[b];
            if l_c == 0 || r_c_here == 0 {
                continue;
            }
            let cost = 1.0 + (l_box.half_area() * (l_c as f32) + right_area[b] * (r_c_here as f32)) / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split_pos = c_min + ((b + 1) as f32) * (c_ext / (bins as f32));
            }
        }
    }

    let mut mid = start;
    if best_cost.is_finite() {
        // Hoare partition around best SAH plane
        let mut i = start;
        let mut j = end;
        while i < j {
            let c = tri_bounds[tri_order[i] as usize].cent[best_axis];
            if c < best_split_pos {
                i += 1;
            } else {
                j -= 1;
                tri_order.swap(i, j);
            }
        }
        mid = i;
    }

    // Fallback median split when coincident centroids prevent plane separation (ensures leaf <= max_leaf for CWBVH!)
    if mid <= start || mid >= end {
        mid = start + (count >> 1);
    }

    nodes.push(BinNode {
        aabb: node_box,
        left: 0,
        right: 0,
        count: 0,
    });
    let left_idx = build_sah_binary(tri_bounds, tri_order, start, mid, num_bins, max_leaf, nodes);
    let right_idx = build_sah_binary(tri_bounds, tri_order, mid, end, num_bins, max_leaf, nodes);
    nodes[node_idx as usize].left = left_idx;
    nodes[node_idx as usize].right = right_idx;
    node_idx
}

// ============================================================================
// Stage 2: 8-Wide Compressed BVH (CWBVH, Ylitie-Karras-Laine HPG 2017)
// ============================================================================

#[inline]
fn ceil_pow2_exp_byte(ext: f32) -> (u8, f32, f32) {
    let raw = (ext * (1.0 / 255.0)).max(f32::from_bits(0x0100_0000));
    let bits = raw.to_bits();
    let mut e = ((bits >> 23) & 0xff) as u32;
    if (bits & 0x007f_ffff) != 0 {
        e = (e + 1).min(254);
    }
    let scale = f32::from_bits(e << 23);
    (e as u8, scale, 1.0 / scale)
}

#[inline]
fn pack4_u8(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

fn collapse_to_cwbvh(
    bin_nodes: &[BinNode],
    tri_order: &[u32],
    root_bin: u32,
    out_nodes: &mut Vec<u32>,
    out_tris: &mut Vec<u32>,
    leaf_counter: &mut u32,
) {
    out_nodes.clear();
    out_tris.clear();
    out_nodes.resize(CWBVH_NODE_STRIDE_U32, 0);

    // Explicit BFS/DFS work stack of (cwbvh_node_idx, binary_node_idx)
    let mut stack: Vec<(usize, u32)> = Vec::with_capacity(128);
    stack.push((0, root_bin));

    while let Some((cw_idx, bin_idx)) = stack.pop() {
        let root_node = &bin_nodes[bin_idx as usize];
        let mut children: [u32; 8] = [0; 8];
        let mut child_cnt: usize;

        if root_node.count > 0 {
            children[0] = bin_idx;
            child_cnt = 1;
        } else {
            children[0] = root_node.left;
            children[1] = root_node.right;
            child_cnt = 2;

            // Expand internal child with largest surface area until up to 8 children fill wide node
            while child_cnt < 8 {
                let mut best_slot = usize::MAX;
                let mut best_sa = -1.0_f32;
                for s in 0..child_cnt {
                    let cn = &bin_nodes[children[s] as usize];
                    if cn.count == 0 {
                        let sa = cn.aabb.half_area();
                        if sa > best_sa {
                            best_sa = sa;
                            best_slot = s;
                        }
                    }
                }
                if best_slot == usize::MAX {
                    break;
                }
                let expand = bin_nodes[children[best_slot] as usize];
                children[best_slot] = expand.left;
                children[child_cnt] = expand.right;
                child_cnt += 1;
            }
        }

        // Octant slot assignment (0..7) aligning child centroid direction with octant sign bits
        let p_mn = root_node.aabb.mn;
        let p_mx = root_node.aabb.mx;
        let mid_x = (p_mn[0] + p_mx[0]) * 0.5;
        let mid_y = (p_mn[1] + p_mx[1]) * 0.5;
        let mid_z = (p_mn[2] + p_mx[2]) * 0.5;

        let mut oct_slot: [Option<u32>; 8] = [None; 8];
        let mut used_child = [false; 8];

        // Greedy best-matching octant placement (maximizes alignment with octant signs)
        for _ in 0..child_cnt {
            let mut best_c = 0usize;
            let mut best_o = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for c in 0..child_cnt {
                if used_child[c] {
                    continue;
                }
                let cb = &bin_nodes[children[c] as usize].aabb;
                let dx = (cb.mn[0] + cb.mx[0]) * 0.5 - mid_x;
                let dy = (cb.mn[1] + cb.mx[1]) * 0.5 - mid_y;
                let dz = (cb.mn[2] + cb.mx[2]) * 0.5 - mid_z;
                for o in 0..8 {
                    if oct_slot[o].is_some() {
                        continue;
                    }
                    let sx = if (o & 1) != 0 { 1.0 } else { -1.0 };
                    let sy = if (o & 2) != 0 { 1.0 } else { -1.0 };
                    let sz = if (o & 4) != 0 { 1.0 } else { -1.0 };
                    let score = dx * sx + dy * sy + dz * sz;
                    if score > best_score {
                        best_score = score;
                        best_c = c;
                        best_o = o;
                    }
                }
            }
            used_child[best_c] = true;
            oct_slot[best_o] = Some(children[best_c]);
        }

        // Compute conservative shared power-of-two quantization exponents
        let (ex, _sx, inv_sx) = ceil_pow2_exp_byte(p_mx[0] - p_mn[0]);
        let (ey, _sy, inv_sy) = ceil_pow2_exp_byte(p_mx[1] - p_mn[1]);
        let (ez, _sz, inv_sz) = ceil_pow2_exp_byte(p_mx[2] - p_mn[2]);

        let mut imask = 0u8;
        let mut internal_cnt = 0usize;
        for o in 0..8 {
            if let Some(c_bin) = oct_slot[o] {
                if bin_nodes[c_bin as usize].count == 0 {
                    imask |= 1u8 << o;
                    internal_cnt += 1;
                }
            }
        }

        let child_base_idx = (out_nodes.len() / CWBVH_NODE_STRIDE_U32) as u32;
        if internal_cnt > 0 {
            out_nodes.resize(out_nodes.len() + internal_cnt * CWBVH_NODE_STRIDE_U32, 0);
        }
        let tri_base_idx = out_tris.len() as u32;

        let mut meta = [0u8; 8];
        let mut qlox = [255u8; 8];
        let mut qloy = [255u8; 8];
        let mut qloz = [255u8; 8];
        let mut qhix = [0u8; 8];
        let mut qhiy = [0u8; 8];
        let mut qhiz = [0u8; 8];

        let mut cur_int = 0u8;
        for o in 0..8 {
            let Some(c_bin) = oct_slot[o] else {
                continue;
            };
            let cn = &bin_nodes[c_bin as usize];
            qlox[o] = floor_f32((cn.aabb.mn[0] - p_mn[0]) * inv_sx).clamp(0.0, 255.0) as u8;
            qloy[o] = floor_f32((cn.aabb.mn[1] - p_mn[1]) * inv_sy).clamp(0.0, 255.0) as u8;
            qloz[o] = floor_f32((cn.aabb.mn[2] - p_mn[2]) * inv_sz).clamp(0.0, 255.0) as u8;
            qhix[o] = ceil_f32((cn.aabb.mx[0] - p_mn[0]) * inv_sx).clamp(0.0, 255.0) as u8;
            qhiy[o] = ceil_f32((cn.aabb.mx[1] - p_mn[1]) * inv_sy).clamp(0.0, 255.0) as u8;
            qhiz[o] = ceil_f32((cn.aabb.mx[2] - p_mn[2]) * inv_sz).clamp(0.0, 255.0) as u8;

            if cn.count == 0 {
                // Internal slot: bit 5 = 1, bits 0..4 = 24 + relative child offset (0..7)
                meta[o] = 0b0010_0000 | (24 + cur_int);
                stack.push(((child_base_idx as usize) + (cur_int as usize), c_bin));
                cur_int += 1;
            } else {
                // Leaf slot: top 3 bits = unary triangle count (1->1, 2->3, 3->7), low 5 bits = relative tri offset
                let rel_tri = (out_tris.len() as u32) - tri_base_idx;
                let tc = cn.count.min(3);
                let unary = ((1u8 << tc) - 1) << 5;
                meta[o] = unary | ((rel_tri as u8) & 0x1f);
                let s = cn.left as usize;
                for k in 0..(tc as usize) {
                    out_tris.push(tri_order[s + k]);
                }
                *leaf_counter += 1;
            }
        }

        let base = cw_idx * CWBVH_NODE_STRIDE_U32;
        out_nodes[base] = p_mn[0].to_bits();
        out_nodes[base + 1] = p_mn[1].to_bits();
        out_nodes[base + 2] = p_mn[2].to_bits();
        out_nodes[base + 3] = pack4_u8(ex, ey, ez, imask);
        out_nodes[base + 4] = child_base_idx;
        out_nodes[base + 5] = tri_base_idx;
        out_nodes[base + 6] = pack4_u8(meta[0], meta[1], meta[2], meta[3]);
        out_nodes[base + 7] = pack4_u8(meta[4], meta[5], meta[6], meta[7]);
        out_nodes[base + 8] = pack4_u8(qlox[0], qlox[1], qlox[2], qlox[3]);
        out_nodes[base + 9] = pack4_u8(qlox[4], qlox[5], qlox[6], qlox[7]);
        out_nodes[base + 10] = pack4_u8(qloy[0], qloy[1], qloy[2], qloy[3]);
        out_nodes[base + 11] = pack4_u8(qloy[4], qloy[5], qloy[6], qloy[7]);
        out_nodes[base + 12] = pack4_u8(qloz[0], qloz[1], qloz[2], qloz[3]);
        out_nodes[base + 13] = pack4_u8(qloz[4], qloz[5], qloz[6], qloz[7]);
        out_nodes[base + 14] = pack4_u8(qhix[0], qhix[1], qhix[2], qhix[3]);
        out_nodes[base + 15] = pack4_u8(qhix[4], qhix[5], qhix[6], qhix[7]);
        out_nodes[base + 16] = pack4_u8(qhiy[0], qhiy[1], qhiy[2], qhiy[3]);
        out_nodes[base + 17] = pack4_u8(qhiy[4], qhiy[5], qhiy[6], qhiy[7]);
        out_nodes[base + 18] = pack4_u8(qhiz[0], qhiz[1], qhiz[2], qhiz[3]);
        out_nodes[base + 19] = pack4_u8(qhiz[4], qhiz[5], qhiz[6], qhiz[7]);
    }
}

/// Build Binned-SAH (16-32 bins) BLAS and collapse to 8-wide 80-byte CWBVH.
/// Returns CWBVH node count (`0` on invalid input).
#[no_mangle]
pub extern "C" fn build_cwbvh(v_count: usize, i_count: usize, num_bins: usize) -> u32 {
    if v_count == 0 || i_count < 3 || (i_count % 3) != 0 {
        return 0;
    }
    let bins = num_bins.clamp(8, 32);
    unsafe {
        let st = STATE.get_mut();
        if st.in_positions.len() < v_count * 3 || st.in_indices.len() < i_count {
            return 0;
        }
        let tri_count = i_count / 3;
        let pos = &st.in_positions;
        let idx = &st.in_indices;

        let mut tri_bounds: Vec<TriBounds> = Vec::with_capacity(tri_count);
        let mut tri_order: Vec<u32> = Vec::with_capacity(tri_count);
        let mut root_aabb = Aabb::empty();

        for t in 0..tri_count {
            let a = idx[t * 3] as usize;
            let b = idx[t * 3 + 1] as usize;
            let c = idx[t * 3 + 2] as usize;
            if a >= v_count || b >= v_count || c >= v_count {
                return 0;
            }
            let oa = a * 3;
            let ob = b * 3;
            let oc = c * 3;
            let pa = [pos[oa], pos[oa + 1], pos[oa + 2], 0.0];
            let pb = [pos[ob], pos[ob + 1], pos[ob + 2], 0.0];
            let pc = [pos[oc], pos[oc + 1], pos[oc + 2], 0.0];
            let mut bb = Aabb::empty();
            bb.grow_point(pa);
            bb.grow_point(pb);
            bb.grow_point(pc);
            root_aabb.grow_aabb(&bb);
            let cent = [
                (bb.mn[0] + bb.mx[0]) * 0.5,
                (bb.mn[1] + bb.mx[1]) * 0.5,
                (bb.mn[2] + bb.mx[2]) * 0.5,
                0.0,
            ];
            tri_bounds.push(TriBounds { aabb: bb, cent });
            tri_order.push(t as u32);
        }

        let mut bin_nodes: Vec<BinNode> = Vec::with_capacity(tri_count * 2);
        let root_bin = build_sah_binary(&tri_bounds, &mut tri_order, 0, tri_count, bins, 3, &mut bin_nodes);

        let mut leaf_count = 0u32;
        collapse_to_cwbvh(
            &bin_nodes,
            &tri_order,
            root_bin,
            &mut st.cwbvh_nodes,
            &mut st.tri_indices,
            &mut leaf_count,
        );

        let cw_count = (st.cwbvh_nodes.len() / CWBVH_NODE_STRIDE_U32) as u32;
        st.header = [
            root_aabb.mn[0],
            root_aabb.mn[1],
            root_aabb.mn[2],
            root_aabb.mx[0],
            root_aabb.mx[1],
            root_aabb.mx[2],
            cw_count as f32,
            st.tri_indices.len() as f32,
            bins as f32,
            leaf_count as f32,
            0.0,
            0.0,
        ];
        cw_count
    }
}

// ============================================================================
// Verification & CPU Raycast Directly Against Packed 80-Byte CWBVH Buffer
// ============================================================================

#[inline]
fn extract_byte(w0: u32, w1: u32, idx: usize) -> u8 {
    let word = if idx < 4 { w0 } else { w1 };
    ((word >> ((idx & 3) * 8)) & 0xff) as u8
}

/// Trace a single ray against the currently built 80-byte CWBVH buffer (matches WGSL traversal).
/// Returns `1` on hit, `0` on miss; writes `[t, triIdx, u, v, triTests, nodeVisits]` to `ray_result`.
#[no_mangle]
pub extern "C" fn trace_ray_cwbvh(
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    t_max_in: f32,
) -> u32 {
    unsafe {
        let st = STATE.get_mut();
        if st.cwbvh_nodes.is_empty() {
            st.ray_result = [t_max_in, -1.0, 0.0, 0.0, 0.0, 0.0];
            return 0;
        }
        let nodes = &st.cwbvh_nodes;
        let tris = &st.tri_indices;
        let pos = &st.in_positions;
        let idx = &st.in_indices;

        let inv_dx_raw = 1.0 / dx;
        let inv_dy_raw = 1.0 / dy;
        let inv_dz_raw = 1.0 / dz;
        let has_dx = dx != 0.0 && inv_dx_raw.is_finite();
        let has_dy = dy != 0.0 && inv_dy_raw.is_finite();
        let has_dz = dz != 0.0 && inv_dz_raw.is_finite();
        let inv_dx = if has_dx { inv_dx_raw } else { 0.0 };
        let inv_dy = if has_dy { inv_dy_raw } else { 0.0 };
        let inv_dz = if has_dz { inv_dz_raw } else { 0.0 };

        let mut best_t = t_max_in;
        let mut best_tri: i32 = -1;
        let mut best_u = 0.0_f32;
        let mut best_v = 0.0_f32;
        let mut tri_tests = 0u32;
        let mut node_visits = 0u32;

        // Short stack (64 entries of (node_idx, t_min))
        let mut stack = [(0u32, 0.0_f32); 64];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_tmin) = stack[sp];
            if node_tmin > best_t {
                continue;
            }
            node_visits += 1;
            let b = (node_idx as usize) * CWBVH_NODE_STRIDE_U32;
            let px = f32::from_bits(nodes[b]);
            let py = f32::from_bits(nodes[b + 1]);
            let pz = f32::from_bits(nodes[b + 2]);
            let e_im = nodes[b + 3];
            let sx = f32::from_bits((e_im & 0xff) << 23);
            let sy = f32::from_bits(((e_im >> 8) & 0xff) << 23);
            let sz = f32::from_bits(((e_im >> 16) & 0xff) << 23);
            let child_base = nodes[b + 4];
            let tri_base = nodes[b + 5];
            let m0 = nodes[b + 6];
            let m1 = nodes[b + 7];

            let mut hit_nodes = [(0u32, 0.0_f32); 8];
            let mut hit_cnt = 0usize;

            for o in 0..8 {
                let meta = extract_byte(m0, m1, o);
                if meta == 0 {
                    continue;
                }
                let qx0 = extract_byte(nodes[b + 8], nodes[b + 9], o) as f32;
                let qy0 = extract_byte(nodes[b + 10], nodes[b + 11], o) as f32;
                let qz0 = extract_byte(nodes[b + 12], nodes[b + 13], o) as f32;
                let qx1 = extract_byte(nodes[b + 14], nodes[b + 15], o) as f32;
                let qy1 = extract_byte(nodes[b + 16], nodes[b + 17], o) as f32;
                let qz1 = extract_byte(nodes[b + 18], nodes[b + 19], o) as f32;

                let bx0 = px + qx0 * sx;
                let bx1 = px + qx1 * sx;
                let by0 = py + qy0 * sy;
                let by1 = py + qy1 * sy;
                let bz0 = pz + qz0 * sz;
                let bz1 = pz + qz1 * sz;

                let mut tmin = 0.0_f32;
                let mut tmax = best_t;
                if has_dx {
                    let tx0 = (bx0 - ox) * inv_dx;
                    let tx1 = (bx1 - ox) * inv_dx;
                    tmin = tmin.max(tx0.min(tx1));
                    tmax = tmax.min(tx0.max(tx1));
                } else if !(ox >= bx0 && ox <= bx1) {
                    continue;
                }
                if has_dy {
                    let ty0 = (by0 - oy) * inv_dy;
                    let ty1 = (by1 - oy) * inv_dy;
                    tmin = tmin.max(ty0.min(ty1));
                    tmax = tmax.min(ty0.max(ty1));
                } else if !(oy >= by0 && oy <= by1) {
                    continue;
                }
                if has_dz {
                    let tz0 = (bz0 - oz) * inv_dz;
                    let tz1 = (bz1 - oz) * inv_dz;
                    tmin = tmin.max(tz0.min(tz1));
                    tmax = tmax.min(tz0.max(tz1));
                } else if !(oz >= bz0 && oz <= bz1) {
                    continue;
                }
                if !(tmin <= tmax * 1.00000024_f32) {
                    continue;
                }

                if (meta & 0b1110_0000) == 0b0010_0000 && (meta & 0x1f) >= 24 {
                    // Internal child
                    let rel = (meta & 0x1f) - 24;
                    hit_nodes[hit_cnt] = (child_base + (rel as u32), tmin);
                    hit_cnt += 1;
                } else {
                    // Leaf slot: intersect up to 3 triangles immediately
                    let unary = meta >> 5;
                    let tc = unary.count_ones() as usize;
                    let rel = (meta & 0x1f) as usize;
                    for k in 0..tc {
                        let tri_id = tris[(tri_base as usize) + rel + k] as usize;
                        tri_tests += 1;
                        let i0 = (idx[tri_id * 3] as usize) * 3;
                        let i1 = (idx[tri_id * 3 + 1] as usize) * 3;
                        let i2 = (idx[tri_id * 3 + 2] as usize) * 3;
                        let v0x = pos[i0];
                        let v0y = pos[i0 + 1];
                        let v0z = pos[i0 + 2];
                        let e1x = pos[i1] - v0x;
                        let e1y = pos[i1 + 1] - v0y;
                        let e1z = pos[i1 + 2] - v0z;
                        let e2x = pos[i2] - v0x;
                        let e2y = pos[i2 + 1] - v0y;
                        let e2z = pos[i2 + 2] - v0z;

                        let hx = dy * e2z - dz * e2y;
                        let hy = dz * e2x - dx * e2z;
                        let hz = dx * e2y - dy * e2x;
                        let det = e1x * hx + e1y * hy + e1z * hz;
                        if abs_f32(det) < 1e-12 {
                            continue;
                        }
                        let inv_det = 1.0 / det;
                        let sx_r = ox - v0x;
                        let sy_r = oy - v0y;
                        let sz_r = oz - v0z;
                        let u = (sx_r * hx + sy_r * hy + sz_r * hz) * inv_det;
                        if !(0.0..=1.0).contains(&u) {
                            continue;
                        }
                        let qx = sy_r * e1z - sz_r * e1y;
                        let qy = sz_r * e1x - sx_r * e1z;
                        let qz = sx_r * e1y - sy_r * e1x;
                        let v = (dx * qx + dy * qy + dz * qz) * inv_det;
                        if v < 0.0 || u + v > 1.0 {
                            continue;
                        }
                        let t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                        if t >= 1e-6 && t < best_t {
                            best_t = t;
                            best_tri = tri_id as i32;
                            best_u = u;
                            best_v = v;
                        }
                    }
                }
            }

            // Sort hit internal children descending by tmin so closest child is popped first!
            for i in 1..hit_cnt {
                let key = hit_nodes[i];
                let mut j = i;
                while j > 0 && hit_nodes[j - 1].1 < key.1 {
                    hit_nodes[j] = hit_nodes[j - 1];
                    j -= 1;
                }
                hit_nodes[j] = key;
            }
            for k in 0..hit_cnt {
                if hit_nodes[k].1 <= best_t && sp < 64 {
                    stack[sp] = hit_nodes[k];
                    sp += 1;
                }
            }
        }

        st.ray_result = [
            best_t,
            best_tri as f32,
            best_u,
            best_v,
            tri_tests as f32,
            node_visits as f32,
        ];
        if best_tri >= 0 { 1 } else { 0 }
    }
}
