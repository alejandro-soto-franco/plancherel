# GPufft compatibility facade

The project is now called **Plancherel**. New Rust applications should use
`plancherel`. GPufft 1.0 will re-export precisely the same Plancherel API and
forward the existing backend features. Previously published 0.x crates remain
unchanged. The compatibility crate does not compile a second FFT implementation.
