.PHONY: help test test-rust test-anvilbench test-py build-cpu build-cuda

help:
	@echo "Targets:"
	@echo "  make test              Run Rust CPU tests and AnvilBench unit tests"
	@echo "  make test-rust         Run brain-rt Cargo test suite (CPU twins + golden checks)"
	@echo "  make test-anvilbench   Run AnvilBench manifest, metrics, and runner unit tests"
	@echo "  make test-py           Run brain_ref Python unit tests (requires uv/pytest env)"
	@echo "  make build-cpu         Build brain-rt release binary (CPU)"
	@echo "  make build-cuda        Build brain-rt release binary with CUDA kernels"

test: test-rust test-anvilbench

test-rust:
	cargo test --manifest-path brain/rt/Cargo.toml

test-anvilbench:
	$(MAKE) -C brain/anvilbench test

test-py:
	pytest brain/py/tests

build-cpu:
	cargo build --release --manifest-path brain/rt/Cargo.toml

build-cuda:
	cargo build --release --manifest-path brain/rt/Cargo.toml --features cuda
