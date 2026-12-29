//! Vulkan↔CUDA zero-copy interop (Linux only, both backends required).
//!
//! - [`SharedMemory`]: host-visible mirror.
//! - [`SharedFftBuffer`]: device-local FFT-ready memory.

#![cfg(all(feature = "vulkan", feature = "cuda", target_os = "linux"))]

mod fft_buffer;
mod memory;

pub use fft_buffer::SharedFftBuffer;
pub use memory::SharedMemory;

use thiserror::Error;

/// Errors produced by the [`shared`](self) module.
///
/// Wraps Vulkan and CUDA failures as formatted strings so the caller does not
/// need to depend on both backend error types simultaneously.
#[derive(Debug, Error)]
pub enum SharedMemoryError {
    /// The allocation is empty or exceeds the host address range.
    #[error("invalid shared buffer size")]
    InvalidSize,

    /// The Vulkan device does not support the required external-memory FD extensions.
    #[error("Vulkan external-memory FD capability unavailable")]
    ExternalMemoryUnavailable,

    /// A Vulkan API call failed during shared-memory setup or teardown.
    #[error("shared-memory interop (Vulkan): {0}")]
    Vulkan(String),

    /// A CUDA Runtime API call failed during shared-memory setup or teardown.
    #[error("shared-memory interop (CUDA): {0}")]
    Cuda(String),
}

/// Own each Vulkan handle until CUDA has imported and mapped the allocation.
/// Any early return must destroy the buffer before freeing its memory.
struct PendingExport<'a> {
    device: &'a ash::Device,
    buffer: ash::vk::Buffer,
    memory: Option<ash::vk::DeviceMemory>,
}

impl Drop for PendingExport<'_> {
    fn drop(&mut self) {
        // SAFETY: the constructor has exclusive ownership until it transfers
        // the handles to the completed allocation. No commands use them yet.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            if let Some(memory) = self.memory {
                self.device.free_memory(memory, None);
            }
        }
    }
}
