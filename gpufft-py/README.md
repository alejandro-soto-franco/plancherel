# gpufft (Python)

GPU FFT for Python on two vendor libraries:

- cuFFT on NVIDIA (`backend="cuda"`)
- VkFFT on any Vulkan device (`backend="vulkan"`): AMD, Intel, Apple Silicon through MoltenVK, and NVIDIA

```bash
pip install gpufft
```

```python
import numpy as np
import gpufft

x = (np.random.randn(4096) + 1j * np.random.randn(4096)).astype(np.complex64)

# NVIDIA through cuFFT
X = gpufft.fft.fft_1d_c2c_pow2(x, log_n=12, backend="cuda")

# The same call on any Vulkan GPU through VkFFT
X = gpufft.fft.fft_1d_c2c_pow2(x, log_n=12, backend="vulkan")

# Sizes that are not powers of two
y = (np.random.randn(1000) + 1j * np.random.randn(1000)).astype(np.complex64)
Y = gpufft.fft.fft_1d_c2c(y, n=1000, backend="cuda")
```

Both functions return a NumPy array. Pass `direction="inverse", normalize=True` for an inverse scaled by the reciprocal of the transform length.

## Persistent device handles

```python
dev = gpufft.cuda.Device(0)        # or gpufft.vulkan.Device(0)
X = gpufft.fft.fft_1d_c2c_pow2(x, log_n=12, device=dev)
```

## Runtime requirements

- NVIDIA path: an NVIDIA driver, the CUDA runtime and cuFFT.
- Vulkan path: a Vulkan 1.x loader (`libvulkan.so.1`) and an installed ICD.

The package bundles neither library and loads both from the system at run time.

## Status

Python supports one-dimensional complex64 transforms on either backend. The Rust API also supports double precision, real transforms and multiple dimensions.

Apache-2.0.
