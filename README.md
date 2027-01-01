# Plancherel

![Rust · GPU FFT](https://img.shields.io/badge/Rust-GPU%20FFT-26675f?style=flat-square)

Plancherel runs Fourier transforms through VkFFT on Vulkan and cuFFT on CUDA. Both backends support transforms in one, two, and three dimensions. Projects that still use the former `gpufft` names can use the compatibility packages.

[Installation](#installation) · [Usage](#usage) · [Verification](#verification)

<img src="docs/readme/result.png" width="610" alt="For four cubic grids from 32 to 256 points per side, cuFFT times range from 25 to 2500 µs and VkFFT times from 86 to 5280 µs.">

The [single-precision benchmark](#performance) times ten forward and inverse transform pairs after three warm-up iterations at each size. [Figure source](docs/readme/result.tex)

[![crates.io](https://img.shields.io/crates/v/plancherel.svg)](https://crates.io/crates/plancherel)
[![docs.rs](https://img.shields.io/docsrs/plancherel)](https://docs.rs/plancherel)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE-APACHE)

## Transform support

Vulkan and CUDA support in-place complex transforms and out-of-place real transforms in one, two, and three dimensions. Use `f32` with `Complex32` or `f64` with `Complex64`. Plans and buffers must share a device. Only one-dimensional transforms support batching.

## Installation

Choose one backend configuration. Vulkan is the default.

```toml
[dependencies]
plancherel = "1"
num-complex = "0.4"
```

For CUDA alone, replace the plancherel entry with `plancherel = { version = "1", default-features = false, features = ["cuda"] }`. For both backends use `plancherel = { version = "1", features = ["shared"] }` (the default alone enables Vulkan only).

### Python

Download the verified Linux x86_64 CPython 3.10+ wheel from [the Python 1.0.1 release](https://github.com/alejandro-soto-franco/plancherel/releases/tag/plancherel-python-1.0.1). The same release contains the legacy `gpufft` compatibility wheel. Install both wheel files together if existing code imports `gpufft`.

The new PyPI publisher is pending setup; existing `gpufft` PyPI releases have not been replaced.

### System prerequisites

The Vulkan backend needs:

- Fedora: `sudo dnf install vulkan-headers vulkan-loader-devel glslang-devel spirv-tools-devel`
- Debian and Ubuntu: the [LunarG Vulkan SDK](https://vulkan.lunarg.com/).

The CUDA backend needs CUDA Runtime 13.x and cuFFT 12.x headers on the build host. The run host needs a matching NVIDIA driver and these versioned shared libraries (`libcudart.so.13`, `libcufft.so.12`). They are loaded only when a CUDA device is requested, so an absent CUDA runtime cannot prevent Vulkan use. `CUDA_PATH` and `CUDA_HOME` override the build-time header lookup.

## Usage

Each device exposes three plan types:

| Method | Transform |
|---|---|
| `plan_c2c::<T>()` | complex-to-complex, in place |
| `plan_r2c::<F>()` | real-to-complex, forward only |
| `plan_c2r::<F>()` | complex-to-real, inverse only |

```rust
use plancherel::{
    vulkan::VulkanBackend, BufferOps, C2cPlanOps, Device, Direction, PlanDesc, Shape,
};
use num_complex::Complex32;

let device = VulkanBackend::new_device(Default::default())?;
let mut buffer = device.alloc::<Complex32>(1024)?;
let mut samples = vec![Complex32::default(); 1024];
samples[0] = Complex32::new(1.0, 0.0);
buffer.write(&samples)?;

let mut plan = device.plan_c2c::<Complex32>(&PlanDesc {
    shape: Shape::D1(1024),
    batch: 1,
    normalize: false,
})?;
plan.execute(&mut buffer, Direction::Forward)?;

let mut host_out = vec![Complex32::default(); 1024];
buffer.read(&mut host_out)?;
```

R2C and C2R use Hermitian-symmetric half-spectra on the last (contiguous) dimension, as cuFFT and VkFFT do. For `Shape::D3([nx, ny, nz])` the complex side has `nx * ny * (nz / 2 + 1)` elements.

Backend-generic code is written over `B: Backend`:

```rust
use plancherel::{Backend, C2cPlanOps, Direction};

fn forward_c2c<B: Backend>(
    plan: &mut B::C2cPlan<num_complex::Complex32>,
    buf: &mut B::Buffer<num_complex::Complex32>,
) -> Result<(), B::Error> {
    plan.execute(buf, Direction::Forward)
}
```

## Performance

The table times a 3D R2C and C2R pair in f32, 10 iterations after 3 warmup, on an NVIDIA RTX 5060 Laptop GPU with Vulkan 1.4, VkFFT 1.3.4, CUDA 13.0 and driver 580.

| Shape | cuFFT | VkFFT (plancherel) | ratio |
|---|---|---|---|
| 32³ | 25 µs | 86 µs | 3.4× |
| 64³ | 36 µs | 105 µs | 2.9× |
| 128³ | 117 µs | 386 µs | 3.3× |
| 256³ | 2.5 ms | 5.28 ms | 2.1× |

cuFFT is NVIDIA's tuned path. VkFFT runs on every vendor and is the only option on AMD and Intel GPUs. The Vulkan backend pads R2C and C2R data with a compute shader that handles the innermost-axis stride in one dispatch.

Reproduce with:

```
cargo bench --features vulkan,cuda --bench r2c_c2r
```

## Design

- C2C is zero-copy. The plan passes the caller's buffer through `VkFFTLaunchParams.buffer` at dispatch time.
- R2C and C2R use a compute-shader padder that pads the real innermost axis to VkFFT's `2 * (n/2 + 1)` stride.
- A zero-copy R2C and C2R path with `isInputFormatted = 1` and launch-time buffer overrides works for R2C. A dedicated multi-dimensional C2R plan hits an upstream VkFFT bug. [`investigations/vkfft_multidim_r2c/`](investigations/vkfft_multidim_r2c/) has a standalone C++ reproduction.
- `VkFFTConfiguration` keeps raw pointers to its handle fields for the application's lifetime. All handle storage therefore sits inside a boxed `Inner` struct with a stable heap address.

## Shared memory

On Linux with both the `vulkan` and `cuda` features, the `shared` feature enables zero-copy interop between the two backends through `VK_KHR_external_memory_fd` and CUDA's `cudaImportExternalMemory`. One physical allocation is addressable from both VkFFT and cuFFT plans. No host roundtrip or staging buffer is involved.

```toml
[dependencies]
plancherel = { version = "1", features = ["shared"] }
```

```rust
use plancherel::{
    cuda::CudaBackend,
    shared::SharedFftBuffer,
    vulkan::VulkanBackend,
    Device, Direction, PlanDesc, Shape,
};

let vk_dev = VulkanBackend::new_device(Default::default())?;
let cu_dev = CudaBackend::new_device(Default::default())?;
let buf = SharedFftBuffer::new(&vk_dev, &cu_dev, 1024)?;

let mut vk_plan = vk_dev.plan_c2c::<num_complex::Complex32>(&PlanDesc {
    shape: Shape::D1(1024), batch: 1, normalize: false,
})?;
let mut cu_plan = cu_dev.plan_c2c::<num_complex::Complex32>(&PlanDesc {
    shape: Shape::D1(1024), batch: 1, normalize: false,
})?;

let mut samples = vec![num_complex::Complex32::default(); 1024];
samples[0] = num_complex::Complex32::new(1.0, 0.0);
buf.upload(&samples)?;
vk_plan.execute_shared(&buf, Direction::Forward)?;
cu_plan.execute_shared(&buf, Direction::Inverse)?;
```

Constraints:

- Linux only, since the interop uses file-descriptor external memory. Win32 and D3D handle types are unsupported.
- Select the same physical GPU for both devices. The library does not compare device UUIDs.
- Only `Complex32` C2C plans accept `SharedFftBuffer`.
- The CUDA path applies no normalisation and rejects `PlanDesc::normalize = true`. After an inverse transform on CUDA, divide each sample by the transform length on the host.

## Verification

`verify/` has Lean proofs for the stride-copy dispatch arithmetic of the Vulkan R2C and C2R plans. [verify/README.md](verify/README.md) lists the theorems.

## Out of scope

- General GPU compute. Use `wgpu` or `cubecl`.
- Real-to-real transforms (DCT and DST), 4D and higher shapes, and auto-tuning for sizes that are not powers of two.

## Crates

- `gpufft` · Legacy compatibility facade re-exporting Plancherel
- `plancherel` · plans, buffers and device drivers
- `gpufft-vulkan-sys` · FFI bindings to vendored VkFFT
- `gpufft-cuda-sys` · FFI bindings to cuFFT on the system CUDA Toolkit

## Licence

Apache-2.0. See [LICENSE-APACHE](LICENSE-APACHE) and [NOTICE](NOTICE).
