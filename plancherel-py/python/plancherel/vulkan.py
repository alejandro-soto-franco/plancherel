"""Select a persistent Vulkan device by its physical device index."""

from plancherel._native import vulkan as _vulkan_native

Device = _vulkan_native.Device

__all__ = ["Device"]
