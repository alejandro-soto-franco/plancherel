//! Plan description types.
//!
//! These types are backend-independent. Backends consume a [`PlanDesc`] and
//! return a C2C, R2C or C2R plan that records dispatches for the
//! requested shape.

/// Shape of an FFT in the real-space domain.
///
/// For C2C transforms this is also the complex buffer shape. For R2C / C2R
/// the complex side is half-sized on the last dimension (Hermitian-symmetric
/// half-spectrum convention, shared by both VkFFT and cuFFT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// One-dimensional FFT of length `n`.
    D1(u32),
    /// Two-dimensional FFT of extents `[nx, ny]`.
    D2([u32; 2]),
    /// Three-dimensional FFT of extents `[nx, ny, nz]`.
    D3([u32; 3]),
}

impl Shape {
    /// Real-space element count per batch (product of all dimensions).
    ///
    /// # Panics
    /// Panics if the product exceeds `u64::MAX`.
    pub fn elements(&self) -> u64 {
        match self {
            Shape::D1(n) => *n as u64,
            Shape::D2([a, b]) => *a as u64 * *b as u64,
            Shape::D3([a, b, c]) => (*a as u64 * *b as u64)
                .checked_mul(*c as u64)
                .expect("shape exceeds u64"),
        }
    }

    /// Complex half-spectrum element count per batch. Last dimension is
    /// replaced by `last / 2 + 1`, matching VkFFT and cuFFT conventions for
    /// real transforms.
    ///
    /// # Panics
    /// Panics if the spectrum size exceeds `u64::MAX`.
    pub fn complex_half_elements(&self) -> u64 {
        match self {
            Shape::D1(n) => (*n as u64 / 2) + 1,
            Shape::D2([a, b]) => *a as u64 * ((*b as u64 / 2) + 1),
            Shape::D3([a, b, c]) => (*a as u64 * *b as u64)
                .checked_mul((*c as u64 / 2) + 1)
                .expect("spectrum exceeds u64"),
        }
    }

    /// Dimensionality of the transform (1, 2, or 3).
    pub fn rank(&self) -> u8 {
        match self {
            Shape::D1(_) => 1,
            Shape::D2(_) => 2,
            Shape::D3(_) => 3,
        }
    }
}

/// Direction of an FFT execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Forward transform (time to frequency).
    Forward,
    /// Inverse transform (frequency to time).
    Inverse,
}

impl Direction {
    /// Returns 0 for [`Direction::Forward`], 1 for [`Direction::Inverse`].
    ///
    /// VkFFT uses this flag. cuFFT uses a separate signed convention.
    pub fn as_int(self) -> i32 {
        match self {
            Direction::Forward => 0,
            Direction::Inverse => 1,
        }
    }
}

/// Specification of an FFT plan.
///
/// The same descriptor is used for C2C, R2C, and C2R; the transform kind is
/// implied by which `plan_*` method is called on the device. `shape` is
/// always the **real-space** shape. For R2C the complex output buffer is
/// half-sized on the last dimension.
#[derive(Clone, Copy, Debug)]
pub struct PlanDesc {
    /// Real-space shape of the transform.
    pub shape: Shape,
    /// Number of independent transforms to batch. Only meaningful for 1D
    /// shapes; must be 1 for 2D/3D.
    pub batch: u32,
    /// When `true`, inverse transforms are scaled by `1 / shape.elements()`
    /// so that forward followed by inverse recovers the input up to rounding. CUDA rejects this option.
    ///
    /// Affects [`C2cPlanOps::execute`](crate::C2cPlanOps::execute) when called
    /// with [`Direction::Inverse`], and every [`C2rPlanOps::execute`](crate::C2rPlanOps::execute)
    /// call. Forward C2C and R2C transforms are always unnormalised.
    ///
    /// When `false` (default, matching cuFFT and rustfft conventions), the
    /// inverse is unnormalised and the composition scales by `shape.elements()`.
    pub normalize: bool,
}

impl Default for PlanDesc {
    fn default() -> Self {
        Self {
            shape: Shape::D1(1),
            batch: 1,
            normalize: false,
        }
    }
}

/// Reject empty buffers and sizes that cannot fit in a host slice.
pub(crate) fn buffer_bytes<T>(len: usize) -> Result<u64, &'static str> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .filter(|&n| n > 0 && n <= isize::MAX as usize);
    bytes.map(|n| n as u64).ok_or("invalid buffer size")
}

impl PlanDesc {
    /// Validate native dimensions before narrowing them or computing strides.
    pub fn validate(&self) -> Result<(), &'static str> {
        let axes = match self.shape {
            Shape::D1(n) => [n, 1, 1],
            Shape::D2([x, y]) => [x, y, 1],
            Shape::D3(xyz) => xyz,
        };
        if self.batch > 1 && self.shape.rank() > 1 {
            return Err("only 1D transforms support batching");
        }
        let mut count = 1usize;
        for n in axes.into_iter().chain([self.batch]) {
            if n == 0 || n > i32::MAX as u32 {
                return Err("dimensions and batch must be positive signed 32-bit integers");
            }
            count = count
                .checked_mul(n as usize)
                .ok_or("element count overflow")?;
        }
        // Every supported element fits in a pair of doubles.
        buffer_bytes::<[f64; 2]>(count)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_extents_are_rejected_before_planning() {
        for shape in [
            Shape::D1(0),
            Shape::D1(u32::MAX),
            Shape::D2([3, 0]),
            Shape::D3([i32::MAX as u32; 3]),
            Shape::D2([1 << 30; 2]),
        ] {
            assert!(
                PlanDesc {
                    shape,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        for batch in [0, u32::MAX] {
            assert!(
                PlanDesc {
                    batch,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        assert!(
            PlanDesc {
                shape: Shape::D2([2, 3]),
                batch: 2,
                normalize: false
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn allocation_bounds() {
        assert!(buffer_bytes::<f64>(0).is_err());
        assert!(buffer_bytes::<f64>(usize::MAX / 8 + 1).is_err());
        assert!(buffer_bytes::<()>(1).is_err());
        assert_eq!(buffer_bytes::<f64>(5), Ok(40));
    }

    #[test]
    fn odd_spectrum_uses_last_axis() {
        let shape = Shape::D3([2, 3, 7]);
        assert!(
            PlanDesc {
                shape,
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
        assert_eq!(shape.elements(), 42);
        assert_eq!(shape.complex_half_elements(), 24);
    }
}
