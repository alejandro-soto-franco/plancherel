# plancherel developer + release targets.

PWD := $(shell pwd)

.PHONY: build test wheel-dev wheel-manylinux wheel-compat clean-wheel

# Build the whole workspace (both backends).
build:
	cargo build --workspace

# CPU + GPU tests (requires a CUDA GPU and a Vulkan device).
test:
	cargo test --workspace

# Dev wheel: fast local build, NOT self-contained (the VkFFT shim .so is found
# via the cargo target dir, so it needs LD_LIBRARY_PATH). Use for local testing,
# not for distribution.
wheel-dev:
	cd plancherel-py && maturin build --release --auditwheel skip --out dist

# Release wheel: portable manylinux_2_28 wheel built in Docker. Bundles the
# VkFFT shim via auditwheel repair and excludes the runtime vendor libs. This
# is the wheel to attach to a GitHub Release (release.yml publishes it).
#
# `:z` relabels the bind mount for SELinux (Fedora/RHEL); without it the
# container is denied access to /work.
wheel-manylinux:
	docker build -f plancherel-py/Dockerfile.manylinux \
	    -t plancherel-builder:latest plancherel-py
	docker run --rm -v $(PWD):/work:z -w /work \
	    plancherel-builder:latest \
	    /work/plancherel-py/build-wheel.sh

# Build the separately distributed legacy Python import facade.
wheel-compat:
	uv build --wheel --out-dir dist gpufft-py-compat

clean-wheel:
	rm -rf plancherel-py/dist /tmp/wheel-raw
