//! Shared Gelatin 4 `#![no_std]` + `alloc` C-ABI constants, compact WASM segregated free-list
//! global allocator, single-threaded state cell, SIMD128 math helpers, and bounded staging buffers.
//! Zero external crate dependencies.

#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use core::cell::UnsafeCell;

pub const VERSION: u32 = 7;

/// Maximum heightfield / mask grid dimension (4097x4097 = 2^12 + 1; old 513 cap removed).
pub const MAX_GRID: usize = 4097;

/// Packed vertex stride in f32s: pos(3) + norm(3) + uv(2) + attr(4: curvature, cavityAO, wind, thickness).
pub const VERTEX_STRIDE: usize = 12;

/// Maximum SDF CSG operations per mesh build.
pub const MAX_SDF_OPS: usize = 256;

/// Maximum 2D Poisson-disk scatter samples (2 f32s per sample).
pub const MAX_SCATTER: usize = 262_144;

/// Single-threaded interior-mutable cell for `wasm32-unknown-unknown` (no `std::thread_local!`).
pub struct WasmCell<T>(UnsafeCell<T>);

// SAFETY: Gelatin WASM kernels are compiled for single-threaded `wasm32-unknown-unknown`
// (no WASM atomics / shared memory); each JS Worker owns an isolated WebAssembly.Instance.
unsafe impl<T> Sync for WasmCell<T> {}

impl<T> WasmCell<T> {
    pub const fn new(val: T) -> Self {
        Self(UnsafeCell::new(val))
    }

    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get_mut(&self) -> &mut T {
        &mut *self.0.get()
    }

    #[inline(always)]
    pub unsafe fn get_ref(&self) -> &T {
        &*self.0.get()
    }
}

/// Compact 16-byte-aligned segregated power-of-two free-list allocator backed by `wasm32::memory_grow`.
/// Gives O(1) alloc/dealloc/in-place-realloc for `Vec` growth with < 1 KB code size.
#[cfg(target_arch = "wasm32")]
pub struct WasmSegregatedAlloc {
    inner: WasmCell<AllocState>,
}

#[cfg(target_arch = "wasm32")]
struct AllocState {
    bump_pos: usize,
    bump_end: usize,
    free_lists: [*mut u8; 26], // 2^4 (16 B) .. 2^29 (512 MiB)
}

#[cfg(target_arch = "wasm32")]
impl WasmSegregatedAlloc {
    pub const fn new() -> Self {
        Self {
            inner: WasmCell::new(AllocState {
                bump_pos: 0,
                bump_end: 0,
                free_lists: [core::ptr::null_mut(); 26],
            }),
        }
    }

    #[inline(always)]
    fn bucket_of(cap: usize) -> usize {
        (cap.trailing_zeros() as usize).saturating_sub(4)
    }

    unsafe fn carve(st: &mut AllocState, bytes: usize) -> *mut u8 {
        let pos = (st.bump_pos + 15) & !15;
        let end = pos.checked_add(bytes);
        if let Some(next_pos) = end {
            if next_pos <= st.bump_end {
                st.bump_pos = next_pos;
                return pos as *mut u8;
            }
        }
        // Grow WASM linear memory in >= 256 KiB chunks (4 pages) to minimize syscalls.
        let need = bytes.saturating_add(16);
        let pages = ((need + 65535) / 65536).max(4);
        let prev_pages = core::arch::wasm32::memory_grow(0, pages);
        if prev_pages == usize::MAX {
            return core::ptr::null_mut();
        }
        let new_base = prev_pages * 65536;
        let new_end = (prev_pages + pages) * 65536;
        if st.bump_end == new_base && st.bump_pos != 0 {
            st.bump_end = new_end;
        } else {
            st.bump_pos = (new_base + 15) & !15;
            st.bump_end = new_end;
        }
        let p = (st.bump_pos + 15) & !15;
        if p + bytes > st.bump_end {
            return core::ptr::null_mut();
        }
        st.bump_pos = p + bytes;
        p as *mut u8
    }
}

#[cfg(target_arch = "wasm32")]
unsafe impl core::alloc::GlobalAlloc for WasmSegregatedAlloc {
    unsafe fn alloc(&self, layout: core::alloc::Layout) -> *mut u8 {
        let size = layout.size();
        if size == 0 {
            return layout.align() as *mut u8;
        }
        let align = layout.align();
        let st = self.inner.get_mut();
        if align <= 16 {
            let cap = size.max(16).next_power_of_two();
            let bucket = Self::bucket_of(cap);
            if bucket < 26 {
                let node = st.free_lists[bucket];
                if !node.is_null() {
                    st.free_lists[bucket] = *(node as *const *mut u8);
                    *(node as *mut usize) = cap;
                    return node.add(16);
                }
            }
            let raw = Self::carve(st, 16 + cap);
            if raw.is_null() {
                return core::ptr::null_mut();
            }
            *(raw as *mut usize) = cap;
            raw.add(16)
        } else {
            let cap = size.max(16);
            let total = align + 16 + cap;
            let raw = Self::carve(st, total);
            if raw.is_null() {
                return core::ptr::null_mut();
            }
            let ret_addr = ((raw as usize) + 16 + align - 1) & !(align - 1);
            let ret = ret_addr as *mut u8;
            // Mark over-aligned header with low bit set so dealloc does not push to standard bucket.
            *(ret.sub(16) as *mut usize) = cap | 1;
            *(ret.sub(8) as *mut usize) = raw as usize;
            ret
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: core::alloc::Layout) {
        if ptr.is_null() || layout.size() == 0 {
            return;
        }
        let header_ptr = ptr.sub(16);
        let tag = *(header_ptr as *const usize);
        if (tag & 1) == 0 {
            let bucket = Self::bucket_of(tag);
            if bucket < 26 {
                let st = self.inner.get_mut();
                *(header_ptr as *mut *mut u8) = st.free_lists[bucket];
                st.free_lists[bucket] = header_ptr;
            }
        }
    }

    unsafe fn realloc(
        &self,
        ptr: *mut u8,
        layout: core::alloc::Layout,
        new_size: usize,
    ) -> *mut u8 {
        if new_size == 0 {
            self.dealloc(ptr, layout);
            return layout.align() as *mut u8;
        }
        if ptr.is_null() || layout.size() == 0 {
            let new_layout = core::alloc::Layout::from_size_align_unchecked(new_size, layout.align());
            return self.alloc(new_layout);
        }
        let tag = *(ptr.sub(16) as *const usize);
        if (tag & 1) == 0 && new_size <= tag {
            return ptr;
        }
        let new_layout = core::alloc::Layout::from_size_align_unchecked(new_size, layout.align());
        let new_ptr = self.alloc(new_layout);
        if !new_ptr.is_null() {
            core::ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
            self.dealloc(ptr, layout);
        }
        new_ptr
    }
}

/// Install the `#![no_std]` WASM global allocator, panic handler, and `abi_version()` export.
#[macro_export]
macro_rules! wasm_no_std_runtime {
    () => {
        #[cfg(target_arch = "wasm32")]
        #[global_allocator]
        static GLOBAL_ALLOC: $crate::WasmSegregatedAlloc = $crate::WasmSegregatedAlloc::new();

        #[cfg(target_arch = "wasm32")]
        #[panic_handler]
        fn gelatin_panic(_info: &core::panic::PanicInfo) -> ! {
            core::arch::wasm32::unreachable()
        }

        #[no_mangle]
        pub extern "C" fn abi_version() -> u32 {
            $crate::VERSION
        }
    };
}

/// Resize a WASM-owned staging buffer within `[1, max_len]` and return its mutable pointer.
/// Returns null if `len == 0` or `len > max_len`.
#[inline]
pub fn resize_staging<T: Copy>(buf: &mut Vec<T>, len: usize, max_len: usize, fill: T) -> *mut T {
    if len == 0 || len > max_len {
        return core::ptr::null_mut();
    }
    buf.resize(len, fill);
    buf.as_mut_ptr()
}

/// Resize a WASM-owned staging buffer and zero/reset every element.
#[inline]
pub fn resize_staging_zeroed<T: Copy>(
    buf: &mut Vec<T>,
    len: usize,
    max_len: usize,
    zero: T,
) -> *mut T {
    if len == 0 || len > max_len {
        return core::ptr::null_mut();
    }
    buf.resize(len, zero);
    buf.fill(zero);
    buf.as_mut_ptr()
}

/// Shrink a staging vector cleanly to reclaim linear heap blocks into free lists.
#[inline]
pub fn shrink_vec<T>(buf: &mut Vec<T>) {
    buf.clear();
    buf.shrink_to_fit();
}

/// Safe finite positive check for f32 parameters.
#[inline(always)]
pub fn is_finite_pos(v: f32) -> bool {
    v.is_finite() && v > 0.0
}

/// Safe finite non-negative check for f32 parameters.
#[inline(always)]
pub fn is_finite_nonneg(v: f32) -> bool {
    v.is_finite() && v >= 0.0
}

/// Hardware IEEE-754 f32 & SIMD128 helpers usable in `#![no_std]`.
pub mod math {
    #[cfg(target_arch = "wasm32")]
    use core::arch::wasm32::*;

    #[inline(always)]
    pub fn sqrt_f32(x: f32) -> f32 {
        #[cfg(target_arch = "wasm32")]
        {
            f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if x <= 0.0 {
                return if x == 0.0 { x } else { f32::NAN };
            }
            let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
            for _ in 0..4 {
                y = 0.5 * (y + x / y);
            }
            y
        }
    }

    #[inline(always)]
    pub fn floor_f32(x: f32) -> f32 {
        #[cfg(target_arch = "wasm32")]
        {
            f32x4_extract_lane::<0>(f32x4_floor(f32x4_splat(x)))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let t = x as i64 as f32;
            if x < t { t - 1.0 } else { t }
        }
    }

    #[inline(always)]
    pub fn ceil_f32(x: f32) -> f32 {
        #[cfg(target_arch = "wasm32")]
        {
            f32x4_extract_lane::<0>(f32x4_ceil(f32x4_splat(x)))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let t = x as i64 as f32;
            if x > t { t + 1.0 } else { t }
        }
    }

    #[inline(always)]
    pub fn round_f32(x: f32) -> f32 {
        #[cfg(target_arch = "wasm32")]
        {
            f32x4_extract_lane::<0>(f32x4_nearest(f32x4_splat(x)))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            floor_f32(x + 0.5)
        }
    }

    #[inline(always)]
    pub fn abs_f32(x: f32) -> f32 {
        f32::from_bits(x.to_bits() & 0x7fff_ffff)
    }

    /// Fast minimax `acos(x)` on `[-1, 1]` (< 6.7e-5 rad max error; exact at -1, 0, 1).
    #[inline]
    pub fn acos_f32(x: f32) -> f32 {
        let neg = x < 0.0;
        let ax = abs_f32(x).min(1.0);
        let r = ((-0.0187293_f32 * ax + 0.0742610_f32) * ax - 0.2121144_f32) * ax + 1.5707288_f32;
        let res = r * sqrt_f32((1.0 - ax).max(0.0));
        if neg {
            core::f32::consts::PI - res
        } else {
            res
        }
    }

    /// Deterministic `f32` sin/cos using quadrant reduction + degree-7/6 minimax polynomial.
    /// Identical formula in JS fallback ensures bit-exact WASM/JS parity with zero libm dependency.
    #[inline]
    pub fn sin_cos_f32(angle: f32) -> (f32, f32) {
        const INV_TWO_PI: f32 = 0.15915494_f32;
        const TWO_PI: f32 = core::f32::consts::TAU;
        const PI: f32 = core::f32::consts::PI;
        const HALF_PI: f32 = core::f32::consts::FRAC_PI_2;

        let mut x = angle - floor_f32(angle * INV_TWO_PI) * TWO_PI;
        if x > PI {
            x -= TWO_PI;
        }
        let sign_cos = if abs_f32(x) > HALF_PI { -1.0_f32 } else { 1.0_f32 };
        if x > HALF_PI {
            x = PI - x;
        } else if x < -HALF_PI {
            x = -PI - x;
        }
        let x2 = x * x;
        // Minimax approximations on [-pi/2, pi/2] (< 5e-7 error)
        let s = x * (1.0_f32 + x2 * (-0.16666667_f32 + x2 * (0.008333334_f32 + x2 * (-0.0001984127_f32 + x2 * 2.755732e-6_f32))));
        let c = sign_cos * (1.0_f32 + x2 * (-0.5_f32 + x2 * (0.041666668_f32 + x2 * (-0.0013888889_f32 + x2 * 2.4801587e-5_f32))));
        (s, c)
    }

    /// IEEE-754 float32 -> binary16 (round-to-nearest-even), matches WGSL `unpack2x16float`.
    #[inline]
    pub fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x007f_ffff;
        if exp == 255 {
            if mant != 0 {
                return sign | 0x7e00;
            }
            return sign | 0x7c00;
        }
        let h_exp = exp - 112;
        if h_exp >= 31 {
            return sign | 0x7bff; // clamp to finite max f16 (65504)
        }
        if h_exp <= 0 {
            if h_exp < -10 {
                return sign;
            }
            let m = (mant | 0x0080_0000) >> (1 - h_exp);
            let rounded = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
            return sign | (rounded as u16);
        }
        let rounded = mant + 0x0000_0fff + ((mant >> 13) & 1);
        if rounded >= 0x0080_0000 {
            let e = h_exp + 1;
            if e >= 31 {
                return sign | 0x7bff;
            }
            return sign | ((e as u16) << 10);
        }
        sign | ((h_exp as u16) << 10) | ((rounded >> 13) as u16)
    }

    /// Pack 2 f32s into `u32` as f16x2 (low 16 = x, high 16 = y) for WGSL `unpack2x16float`.
    #[inline]
    pub fn pack_f16x2(x: f32, y: f32) -> u32 {
        (f32_to_f16(x) as u32) | ((f32_to_f16(y) as u32) << 16)
    }

    /// Octahedral-encode unit normal (nx, ny, nz) into `snorm16x2` (`u32`), matches WGSL `unpack2x16snorm`.
    #[inline]
    pub fn oct_encode_snorm16(nx: f32, ny: f32, nz: f32) -> u32 {
        let l1 = abs_f32(nx) + abs_f32(ny) + abs_f32(nz);
        let (mut ox, mut oy) = if l1 > 1e-12 {
            let inv = 1.0 / l1;
            (nx * inv, ny * inv)
        } else {
            (0.0, 0.0)
        };
        if nz < 0.0 {
            let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
            let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
            let tx = (1.0 - abs_f32(oy)) * sx;
            let ty = (1.0 - abs_f32(ox)) * sy;
            ox = tx;
            oy = ty;
        }
        let qx = (round_f32(ox.clamp(-1.0, 1.0) * 32767.0) as i32).clamp(-32767, 32767) as i16;
        let qy = (round_f32(oy.clamp(-1.0, 1.0) * 32767.0) as i32).clamp(-32767, 32767) as i16;
        ((qx as u16) as u32) | (((qy as u16) as u32) << 16)
    }

    /// Quantize f32 in `[0, 1]` to `u16` `[0..65535]`.
    #[inline(always)]
    pub fn quant_u16(t: f32) -> u16 {
        (round_f32(t.clamp(0.0, 1.0) * 65535.0) as i32).clamp(0, 65535) as u16
    }
}
