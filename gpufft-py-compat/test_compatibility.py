"""Test installed distributions; intentionally imports real native modules."""
import importlib
import importlib.metadata
import pathlib
import unittest

import gpufft
import plancherel


class Compatibility(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(importlib.metadata.version("gpufft"), "1.0.0")
        self.assertEqual(importlib.metadata.version("plancherel"), "1.0.0")
        self.assertEqual(gpufft.version(), plancherel.version())

    def test_public_aliases(self):
        self.assertIs(gpufft.available_backends, plancherel.available_backends)
        self.assertIs(gpufft.version, plancherel.version)
        self.assertIs(gpufft.fft.fft_1d_c2c, plancherel.fft.fft_1d_c2c)
        self.assertIs(gpufft.fft.fft_1d_c2c_pow2, plancherel.fft.fft_1d_c2c_pow2)
        self.assertIs(gpufft.cuda.Device, plancherel.cuda.Device)
        self.assertIs(gpufft.vulkan.Device, plancherel.vulkan.Device)
        self.assertIs(importlib.import_module("gpufft._native").fft,
                      importlib.import_module("plancherel._native").fft)

    def test_legacy_wheel_contains_no_native_payload(self):
        old = importlib.metadata.distribution("gpufft")
        new = importlib.metadata.distribution("plancherel")
        oldfiles = {pathlib.Path(f) for f in old.files or []}
        newfiles = {pathlib.Path(f) for f in new.files or []}
        self.assertFalse(oldfiles & newfiles)
        self.assertFalse(any(f.suffix == ".so" for f in oldfiles))
        self.assertTrue(any(f.suffix == ".so" for f in newfiles))


if __name__ == "__main__":
    unittest.main()
