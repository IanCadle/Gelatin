//! Shared Gelatin 4 C-ABI constants and bounded instance-owned staging helpers.
//! No raw pointer provided by the host is ever dereferenced inside WASM kernels.

pub const VERSION: u32 = 4;

/// Maximum heightfield grid dimension (513x513 = 2^9 + 1, power-of-two + 1 LOD grid).
pub const MAX_GRID: usize = 513;

/// Maximum packed vertices returned by geometry kernels.
pub const MAX_VERTS: usize = 131_072;

/// Maximum u32 triangle indices returned by geometry kernels.
pub const MAX_INDICES: usize = 393_216;

/// Packed vertex stride in f32s: pos(3) + norm(3) + uv(2) + attr(4: curvature, cavityAO, wind, thickness).
pub const VERTEX_STRIDE: usize = 12;

/// Maximum SDF CSG operations per mesh build (12 f32s per op).
pub const MAX_SDF_OPS: usize = 256;

/// Maximum spatial AABBs per overlap/sweep query (6 f32s per AABB).
pub const MAX_AABBS: usize = 65_536;

/// Maximum overlapping AABB pairs written per query (5 f32s per pair).
pub const MAX_OVERLAPS: usize = 262_144;

/// Maximum 2D Poisson-disk scatter samples (2 f32s per sample).
pub const MAX_SCATTER: usize = 131_072;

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

/// Safe finite positive check for f32 parameters.
#[inline]
pub fn is_finite_pos(v: f32) -> bool {
    v.is_finite() && v > 0.0
}

/// Safe finite non-negative check for f32 parameters.
#[inline]
pub fn is_finite_nonneg(v: f32) -> bool {
    v.is_finite() && v >= 0.0
}

/// Export the standard `abi_version() -> u32` symbol for a Gelatin 4 cdylib kernel.
#[macro_export]
macro_rules! export_abi_version {
    () => {
        #[no_mangle]
        pub extern "C" fn abi_version() -> u32 {
            $crate::VERSION
        }
    };
}
