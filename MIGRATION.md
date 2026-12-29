# Plancherel 1.0 migration

Plancherel is the new name of GPufft, not a fork or a second FFT implementation.
The first lockstep train will introduce the `plancherel` Rust crate and the
`plancherel` Python distribution. The compatibility crates/distributions named
`gpufft` 1.0 re-export the same types/functions. Existing 0.x tags, wheel
files, crate checksums and certificate identities remain immutable.

## New and legacy clients

Rust: replace `gpufft = "0.1"` with `plancherel = "1"` and change imports,
or use the compatibility crate `gpufft = "1"` to keep imports and feature names
unchanged. The new core uses DEP_PLANCHEREL_BUNDLE_DIR; the compatibility
crate forwards it under the old DEP_GPUFFT_BUNDLE_DIR key. Both use the same
low-level gpufft-cuda-sys and gpufft-vulkan-sys crates (and the same C symbols).
Do not mix incompatible native sys versions in the same dependency graph.

Python: install `plancherel` for new code; `gpufft==1.0.0` is a small pure
Python compatibility distribution with exact dependency `plancherel==1.0.0`.
The two distributions install disjoint top-level namespaces; device objects
and FFT functions are the same objects in both APIs. Upgrading an existing
GPufft installation removes the legacy native extension and installs the facade.
No name squatting or empty packages are needed.

## Coordinated publication (not performed by this change)

1. Recheck availability of new primary coordinates and ownership of both FFI
   crates. Test the exact portable manylinux wheel, both backend lanes and
   core / compatibility crates from immutable sources.
2. Verify Tarskian train gates and exact release receipts, not just this dev build.
3. Rename the existing GitHub repository, preserving tags, stars, issues and
   history. Confirm the old URL redirects and update all owned remotes/portfolio
   links; do not create a second repository at the old URL.
4. Update PyPI Trusted Publisher settings for the new repo and both distribution
   names, verify crates.io credentials, and review release metadata. A GitHub
   rename does not automatically retarget PyPI's trusted publisher.
5. Publish the FFI dependencies first, then the Plancherel Rust crate and Python
   wheel, then the GPufft compatibility packages as one coordinated release.
   Only then change public installation instructions to the new coordinates.
6. Validate clean installs and upgrades from 0.1.4, both imports, dependency
   graphs and release artifacts. Publish one announcement after all gates pass.

The release workflow is explicitly manual so publishing a GitHub Release
does not accidentally upload an unqualified wheel. Primary and compatibility
distribution publication must be coordinated with independently approved gates.
