/*
 * gpufft-cuda-sys: bindgen surface for cuFFT + the CUDA Runtime subset we
 * need for memory management. Filtered down to the FFT and buffer paths by
 * the allowlists in build.rs.
 */

#ifndef GPUFFT_CUDA_WRAPPER_H
#define GPUFFT_CUDA_WRAPPER_H

#include <cuda_runtime.h>
#include <cufft.h>

/* Generated layouts must match the major ABI versions loaded at runtime. */
#if !defined(CUDART_VERSION) || CUDART_VERSION < 13000 || CUDART_VERSION >= 14000
#error "Plancherel's dynamic CUDA adapter requires CUDA Runtime headers 13.x"
#endif
#if !defined(CUFFT_VER_MAJOR) || CUFFT_VER_MAJOR != 12
#error "Plancherel's dynamic CUDA adapter requires cuFFT headers 12.x"
#endif

#endif /* GPUFFT_CUDA_WRAPPER_H */
