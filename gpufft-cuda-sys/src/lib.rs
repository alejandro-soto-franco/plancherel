//! Raw FFI bindings to the CUDA Runtime + cuFFT.
//!
//! This crate is internal plumbing for the `plancherel` crate. It exposes the
//! minimal subset of the CUDA Runtime needed for device memory and stream
//! management, plus the cuFFT plan creation, execution, and destruction
//! entry points. Downstream crates should depend on `plancherel` instead.
//!
//! Vendor libraries are resolved lazily from the versioned ELF SONAMEs.
//! The complete symbol table holds both library handles for the process lifetime.
//! Missing symbols return failure codes; device construction reports the loader error.
//!
//! # Safety
//!
//! Every item in this crate is `unsafe` by construction. Lifetimes of the
//! CUDA handles (streams, device pointers, cuFFT plans) are the caller's
//! responsibility.

#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(improper_ctypes)]
#![allow(missing_docs)]
// bindgen emits unsafe blocks for every C call with wrap_unsafe_ops(true);
// the safety contract is documented on the wrappers in the parent crate.
#![allow(clippy::undocumented_unsafe_blocks)]
#![allow(clippy::missing_safety_doc)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

/// Returns the cuFFT runtime version as a packed integer.
///
/// Encoding is cuFFT's own: `major * 1000 + minor * 10 + patch`.
pub fn cufft_version() -> i32 {
    let mut v: i32 = 0;
    // SAFETY: `cufftGetVersion` writes an int through the provided pointer.
    unsafe {
        cufftGetVersion(&mut v);
    }
    v
}

#[cfg(test)]
mod sanity {
    use super::*;

    #[test]
    fn complete_or_typed_unavailability() {
        if std::env::var_os("PLANCHEREL_EXPECT_CUDA_UNAVAILABLE").is_some() {
            let err =
                runtime_ready().expect_err("incomplete or absent runtime must fail admission");
            assert!(err.contains("libcudart.so.13") || err.contains("libcufft.so.12"));
            let mut count = 0x12345678_i32;
            let mut version = 0x12345678_i32;
            // On failure, neither call may dispatch through a partial table.
            // The relevant table can be complete even if the other is absent,
            // so test each rejected table individually.
            if err.contains("libcudart.so.13") {
                let rc = unsafe { cudaGetDeviceCount(&mut count) };
                assert_eq!(rc, cudaError_cudaErrorNotSupported);
                assert_eq!(count, 0x12345678_i32);
            }
            if err.contains("libcufft.so.12") {
                let rc = unsafe { cufftGetVersion(&mut version) };
                assert_eq!(rc, cufftResult_t_CUFFT_NOT_SUPPORTED);
                assert_eq!(version, 0x12345678_i32);
            }
        } else {
            runtime_ready().expect("complete CUDA 13/cuFFT 12 runtime");
            let v = cufft_version();
            assert!(v >= 10000, "cuFFT version suspiciously low: {v}");
        }
    }
}
