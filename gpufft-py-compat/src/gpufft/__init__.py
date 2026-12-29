"""Compatibility imports for Plancherel, formerly GPufft."""
from plancherel import available_backends, version
from gpufft import cuda, fft, vulkan

__all__ = ["version", "available_backends", "cuda", "vulkan", "fft"]
