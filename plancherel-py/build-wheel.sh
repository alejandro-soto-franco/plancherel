#!/usr/bin/env bash
# Build the plancherel manylinux_2_28_x86_64 wheel inside the image produced by
# Dockerfile.manylinux. Assumes /work is mounted to the repo root.
#
# The native extension resolves CUDA vendor libraries lazily; auditwheel
# bundles the linked VkFFT shim, Vulkan loader, and non-policy C++ dependencies.
# No vendor-library exclusion is needed: import and Vulkan must work without
# CUDA. Hardware drivers/ICDs are runtime capabilities, not wheel dependencies.

set -euo pipefail

cd /work/plancherel-py

# /work/target is the host cargo-targets symlink, which dangles in the
# container; point cargo at a real in-container directory.
export CARGO_TARGET_DIR=/tmp/plancherel-target

# Build an unrepaired wheel first (skip), then repair with explicit excludes.
echo "Building wheel (maturin, auditwheel skip)..."
"$MATURIN" build --release --locked \
    --compatibility linux \
    --auditwheel skip \
    --out /tmp/wheel-raw

RAW=$(ls /tmp/wheel-raw/plancherel-*.whl | head -1)
echo "Raw wheel: $RAW"

# auditwheel locates NEEDED libraries via the loader search path. The VkFFT
# shim (libgpufft_vkfft_bundle.so) lives in the cargo OUT_DIR, and the
# from-source C++ libs need the gcc-toolset libstdc++; put both on the path so
# auditwheel can find and graft them into the wheel.
BUNDLE_DIR="$(dirname "$(find /tmp/plancherel-target -name 'libgpufft_vkfft_bundle.so' | head -1)")"
GCC_TS_LIB="$(dirname "$(find /opt/rh -name 'libstdc++.so.6' 2>/dev/null | head -1)")"
export LD_LIBRARY_PATH="$BUNDLE_DIR:$GCC_TS_LIB:/usr/local/cuda/lib64:/usr/lib64:${LD_LIBRARY_PATH:-}"
echo "auditwheel search path: $LD_LIBRARY_PATH"

echo "Repairing wheel without exclusions..."
auditwheel repair "$RAW" \
    --plat manylinux_2_28_x86_64 \
    -w /work/dist

# The container runs as root, so chown the output back to whoever owns /work
# (the host user), so that the host can clean and move the wheel.
chown -R "$(stat -c '%u:%g' /work)" /work/dist 2>/dev/null || true

echo
echo "Wheel(s) produced:"
ls -la /work/dist/
echo
echo "auditwheel show:"
auditwheel show /work/dist/plancherel-*manylinux_2_28*.whl
