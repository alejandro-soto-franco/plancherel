"""Select a persistent CUDA device by its runtime ordinal."""

from plancherel._native import cuda as _cuda_native

Device = _cuda_native.Device

__all__ = ["Device"]
