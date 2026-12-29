"""Installed-wheel regression with real Vulkan device admission, never skip."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import importlib.metadata
import numpy as np
import gpufft
import plancherel

assert importlib.metadata.version("plancherel") == importlib.metadata.version("gpufft") == "1.0.1"
assert plancherel.version() == "1.0.1"
assert gpufft.fft.fft_1d_c2c is plancherel.fft.fft_1d_c2c
devices = [plancherel.vulkan.Device(0) for _ in range(2)]
print("Vulkan adapters:", [d.adapter_name() for d in devices])
barrier = Barrier(2)

def run(lane):
    dev = devices[lane]
    barrier.wait()
    count = 0
    for n in [4, 5, 8, 31]:
        for i in range(12):
            rng = np.random.default_rng(1000 + lane * 100 + n * 12 + i)
            x = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
            original = x.copy()
            y = plancherel.fft.fft_1d_c2c(x, n, device=dev, backend="vulkan")
            np.testing.assert_allclose(y, np.fft.fft(x), rtol=2e-5, atol=2e-5)
            z = plancherel.fft.fft_1d_c2c(y, n, direction="inverse", normalize=True, device=dev, backend="vulkan")
            np.testing.assert_allclose(z, original, rtol=2e-5, atol=2e-5)
            assert np.array_equal(x, original)
            count += 1
    return count

with ThreadPoolExecutor(max_workers=2) as pool:
    print("Concurrent installed-wheel round trips:", sum(pool.map(run, range(2))))
