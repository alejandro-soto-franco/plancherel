//! Error type for the CUDA backend.

use std::ffi::CStr;

use gpufft_cuda_sys as sys;
use thiserror::Error;

/// Errors returned by the CUDA backend.
#[derive(Debug, Error)]
pub enum CudaError {
    /// One or more required CUDA runtime or cuFFT symbols could not be loaded.
    #[error("CUDA backend unavailable: {0}")]
    LibraryLoad(String),

    /// The buffer size is zero or exceeds the host address range.
    #[error("{0}")]
    InvalidSize(&'static str),

    /// A buffer belongs to a different device.
    #[error("buffer and plan belong to different devices")]
    DeviceMismatch,

    /// The system reports no CUDA-capable devices.
    #[error("no CUDA-capable device found")]
    NoDevice,

    /// Requested device index exceeds the number of installed devices.
    #[error("device index {requested} out of range (device count: {count})")]
    DeviceOutOfRange {
        /// Requested ordinal.
        requested: i32,
        /// Number of available devices.
        count: i32,
    },

    /// A CUDA Runtime API call failed.
    #[error("CUDA runtime error: {context}: {message} (code {code})")]
    Runtime {
        /// Human-readable phase ("cudaMalloc", "cudaMemcpy", ...).
        context: &'static str,
        /// The raw CUDA error code.
        code: i32,
        /// Decoded message from `cudaGetErrorString`.
        message: String,
    },

    /// A cuFFT API call failed.
    #[error("cuFFT error: {context}: {code}")]
    CuFft {
        /// Human-readable phase ("cufftPlan3d", "cufftExecC2C", ...).
        context: &'static str,
        /// The raw `cufftResult` code.
        code: u32,
    },

    /// A buffer or slice length did not match the plan's expected extent.
    #[error("length mismatch: expected {expected} elements, got {got}")]
    LengthMismatch {
        /// Expected element count.
        expected: usize,
        /// Actual element count observed.
        got: usize,
    },

    /// Plan specification was internally inconsistent.
    #[error("invalid plan: {0}")]
    InvalidPlan(&'static str),

    /// CUDA plans leave inverse transforms unscaled.
    #[error("CUDA requires normalize = false. Scale the inverse output on the host.")]
    UnsupportedNormalize,
}

impl CudaError {
    pub(crate) fn runtime(context: &'static str, code: sys::cudaError_t) -> Self {
        Self::Runtime {
            context,
            code: code as i32,
            message: cuda_error_string(code),
        }
    }

    pub(crate) fn cufft(context: &'static str, code: sys::cufftResult) -> Self {
        Self::CuFft { context, code }
    }
}

fn cuda_error_string(code: sys::cudaError_t) -> String {
    // SAFETY: `cudaGetErrorString` returns a pointer to a static null-
    // terminated C string or NULL for unknown codes. The code checks the
    // NULL case explicitly.
    unsafe {
        let ptr = sys::cudaGetErrorString(code);
        if ptr.is_null() {
            return format!("cuda error {code:?}");
        }
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

pub(crate) fn check_cuda(context: &'static str, code: sys::cudaError_t) -> Result<(), CudaError> {
    if code == sys::cudaError_cudaSuccess {
        Ok(())
    } else {
        Err(CudaError::runtime(context, code))
    }
}

pub(crate) fn check_cufft(context: &'static str, code: sys::cufftResult) -> Result<(), CudaError> {
    if code == sys::cufftResult_t_CUFFT_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::cufft(context, code))
    }
}
