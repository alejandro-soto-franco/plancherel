"""Input validation must finish before any GPU runtime call."""

import unittest

import numpy as np

import plancherel


class InputValidation(unittest.TestCase):
    def test_invalid_adapter(self):
        with self.assertRaisesRegex(ValueError, "ordinal"):
            plancherel.vulkan.Device(-1)

    def test_invalid_shape(self):
        samples = np.zeros(10, dtype=np.complex64)
        for n, batch in [(0, 1), (5, 0), (5, 3)]:
            with self.subTest(n=n, batch=batch):
                with self.assertRaisesRegex(ValueError, "positive|arr len"):
                    plancherel.fft.fft_1d_c2c(samples, n=n, batch=batch)

    def test_partial_batch(self):
        samples = np.zeros(10, dtype=np.complex64)
        with self.assertRaisesRegex(ValueError, "positive multiple"):
            plancherel.fft.fft_1d_c2c_pow2(samples, log_n=2)

    def test_invalid_direction(self):
        samples = np.zeros(8, dtype=np.complex64)
        with self.assertRaisesRegex(ValueError, "direction"):
            plancherel.fft.fft_1d_c2c(samples, n=8, direction="backwards")
