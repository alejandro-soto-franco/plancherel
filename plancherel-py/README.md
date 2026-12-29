# Plancherel (Python)

GPU FFT for Python on two vendor libraries:

- cuFFT on NVIDIA (`backend="cuda"`)
- VkFFT on any Vulkan device (`backend="vulkan"`): AMD, Intel, Apple Silicon through MoltenVK, and NVIDIA

```bash
pip install plancherel
```

```python
import numpy as np
import plancherel

x = (np.random.randn(4096) + 1j * np.random.randn(4096)).astype(np.complex64)

# NVIDIA through cuFFT
X = plancherel.fft.fft_1d_c2c_pow2(x, log_n=12, backend="cuda")

# The same call on any Vulkan GPU through VkFFT
X = plancherel.fft.fft_1d_c2c_pow2(x, log_n=12, backend="vulkan")

# Sizes that are not powers of two
y = (np.random.randn(1000) + 1j * np.random.randn(1000)).astype(np.complex64)
Y = plancherel.fft.fft_1d_c2c(y, n=1000, backend="cuda")
```

Both functions return a NumPy array. Pass `direction="inverse", normalize=True` for an inverse scaled by the reciprocal of the transform length.

## Persistent device handles

```python
dev = plancherel.cuda.Device(0)        # or plancherel.vulkan.Device(0)
X = plancherel.fft.fft_1d_c2c_pow2(x, log_n=12, device=dev)
```

## Runtime requirements

- NVIDIA path: an NVIDIA driver, CUDA runtime 13 (`libcudart.so.13`) and cuFFT 12 (`libcufft.so.12`), available via the system dynamic loader.
- Vulkan path: an installed Vulkan ICD and compatible hardware or software device. The portable Linux wheel includes its own open-source Vulkan loader, shared by ash and VkFFT.

CUDA libraries are resolved only on CUDA device construction; import and Vulkan execution do not require CUDA. A missing library or required symbol returns an explicit backend error. `available_backends()` lists compiled backends, not detected physical devices.

## Status

Python supports one-dimensional complex64 transforms on either backend. The Rust API also supports double precision, real transforms and multiple dimensions.

Apache-2.0.
