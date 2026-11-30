.PHONY: help test test-rust test-anvilbench test-sdk test-py build-cpu build-cuda

help:
	@echo "Targets:"
	@echo "  make test              Run Rust CPU tests, AnvilBench unit tests, and Python SDK tests"
	@echo "  make test-rust         Run brain-rt Cargo test suite (CPU twins + golden + FFI checks)"
	@echo "  make test-anvilbench   Run AnvilBench manifest, metrics, and runner unit tests"
	@echo "  make test-sdk          Build libbrain_rt and run Python SDK unittest suite"
	@echo "  make test-py           Run brain_ref Python unit tests (requires uv/pytest env)"
	@echo "  make build-cpu         Build brain-rt release binary and shared/static libraries (CPU)"
	@echo "  make build-cuda        Build brain-rt release binary and shared/static libraries (CUDA)"

test: test-rust test-anvilbench test-sdk

test-rust:
	cargo test --manifest-path brain/rt/Cargo.toml

test-anvilbench:
	$(MAKE) -C brain/anvilbench test

test-sdk:
	cargo build --manifest-path brain/rt/Cargo.toml
	python3 -m unittest discover -s sdk/python/tests -v

test-py:
	pytest brain/py/tests

build-cpu:
	cargo build --release --manifest-path brain/rt/Cargo.toml

build-cuda:
	cargo build --release --manifest-path brain/rt/Cargo.toml --features cuda
