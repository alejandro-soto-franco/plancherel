"""Transform complex64 arrays in batches of equal length.

Use ``fft_1d_c2c`` for any supported length or ``fft_1d_c2c_pow2`` to
specify the length as a power of two."""

from plancherel._native import fft as _fft_native

fft_1d_c2c_pow2 = _fft_native.fft_1d_c2c_pow2
fft_1d_c2c = _fft_native.fft_1d_c2c

__all__ = ["fft_1d_c2c_pow2", "fft_1d_c2c"]
