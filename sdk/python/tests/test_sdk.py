"""Unit tests for the `anvil_rt` Python SDK (runs on stock Python + NumPy via `unittest`)."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
SDK_SRC = SDK_ROOT / "src"
for p in (str(SDK_SRC), str(SDK_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import anvil_rt
import hatch_build
from anvil_rt import AnvilEngine, AnvilPi05Policy, StepTimings, device_info, has_cuda, resolve_weights, version
from anvil_rt._ffi import _candidate_library_paths, _candidate_names, _load_library, _register_windows_dll_dirs


class _DuckTorchTensor:
    """Minimal tensor duck-type exercising `.detach().cpu().numpy()` without importing `torch`."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def detach(self) -> _DuckTorchTensor:
        return self

    def cpu(self) -> _DuckTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _MockEngine:
    def __init__(self) -> None:
        self.calls = 0

    def infer(self, images, ids, id_mask=None, image_mask=None, noise=None, action_dims=32):
        self.calls += 1
        assert images.shape == (2, 3, 224, 224)
        assert ids.shape == (1, 16) or ids.shape == (16,)
        base = np.arange(50 * 32, dtype=np.float32).reshape(50, 32) + (self.calls * 1000.0)
        return base[:, :action_dims], StepTimings(images_ms=4.0, prefix_ms=12.0, denoise_ms=18.0)


class TestAnvilRtSdk(unittest.TestCase):
    def test_library_discovery_version_and_cuda_probe(self) -> None:
        self.assertEqual(version(), "0.1.0")
        self.assertEqual(anvil_rt.__version__, "0.1.0")
        self.assertIsInstance(has_cuda(), bool)
        info = device_info("cpu")
        self.assertEqual(info["backend"], "cpu")
        self.assertEqual(info["tier"], "cpu_f32")
        self.assertEqual(info["recommended_dtype"], "f32")
        self.assertIn("total_vram_mib", info)
        self.assertIsNone(info["fits_pi05_w8t"])

    def test_hatch_build_hook_env_and_force_include(self) -> None:
        env = hatch_build.prepare_build_env({"PATH": "/usr/bin"}, plat="linux", machine="aarch64")
        self.assertIn("+fp16", env["RUSTFLAGS"])
        self.assertEqual(
            hatch_build.shared_lib_names("linux"),
            ("libbrain_rt.so", "libbrain_rt_cuda.so", "libbrain_rt.so"),
        )
        # RTX 5090 (sm_120) on CUDA 12.6 where nvcc rejects compute_120a falls back to forward-compatible "80"
        self.assertEqual(
            hatch_build.resolve_cuda_compute_cap("nvcc", {}, detected_cap="120", probe_fn=lambda _n, arch, _e: arch == "compute_80"),
            "80",
        )
        self.assertIsNone(
            hatch_build.resolve_cuda_compute_cap("nvcc", {}, detected_cap="89", probe_fn=lambda _n, _arch, _e: True)
        )
        hook = hatch_build.CustomBuildHook(str(SDK_ROOT))
        build_data: dict = {}
        hook.initialize("0.1.0", build_data)
        try:
            self.assertFalse(build_data["pure_python"])
            self.assertTrue(any(v.startswith("anvil_rt/_lib/") for v in build_data["force_include"].values()))
        finally:
            hook.finalize("0.1.0", build_data, "")

    def test_cuda_library_oserror_falls_back_cleanly_to_cpu_library(self) -> None:
        real_cpu_lib = _candidate_library_paths()[0]
        cuda_name, cpu_name = _candidate_names()[0], _candidate_names()[1]
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp).resolve() / "anvil_rt"
            lib_dir = pkg_dir / "_lib"
            lib_dir.mkdir(parents=True)
            # Corrupt/unloadable CUDA candidate (simulates missing libcudart.so.12 / cudart64_*.dll on CPU-only host)
            (lib_dir / cuda_name).write_bytes(b"not-a-valid-shared-object")
            shutil.copy2(real_cpu_lib, lib_dir / cpu_name)

            cands = _candidate_library_paths(pkg_dir=pkg_dir)
            self.assertEqual(cands[:2], [lib_dir / cuda_name, lib_dir / cpu_name])

            loaded = _load_library(candidates=cands)
            self.assertEqual(loaded.anvil_rt_version().decode("utf-8"), "0.1.0")

    def test_windows_cuda_path_and_dll_directory_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cuda_root = Path(tmp).resolve() / "CUDA" / "v12.6"
            bin_dir = cuda_root / "bin"
            bin_x64 = bin_dir / "x64"
            bin_x64.mkdir(parents=True)
            nvcc_exe = bin_dir / "nvcc.exe"
            nvcc_exe.write_bytes(b"MZ")

            found = hatch_build.find_nvcc({"CUDA_PATH": str(cuda_root)}, plat="win32")
            self.assertEqual(found, str(nvcc_exe))

            pkg_dir = Path(tmp).resolve() / "anvil_rt"
            (pkg_dir / "_lib").mkdir(parents=True)
            added_calls: list[str] = []
            registered = _register_windows_dll_dirs(
                pkg_dir=pkg_dir,
                env={"CUDA_PATH": str(cuda_root)},
                plat="win32",
                adder=lambda p: (added_calls.append(p), p)[1],
            )
            self.assertEqual(registered, [str(pkg_dir / "_lib"), str(bin_dir), str(bin_x64)])
            self.assertEqual(added_calls, registered)

    def test_step_timings_total_ms(self) -> None:
        t = StepTimings(images_ms=5.0, prefix_ms=14.5, denoise_ms=25.5)
        self.assertAlmostEqual(t.total_ms, 40.0)

    def test_missing_weights_raises_clean_runtime_error_from_c_abi(self) -> None:
        missing = Path(tempfile.gettempdir()) / "anvil-rt-definitely-missing-weights"
        with self.assertRaises(RuntimeError) as ctx:
            AnvilEngine(missing, device="cpu", dtype="f32")
        self.assertTrue(len(str(ctx.exception)) > 0)

    def test_resolve_weights_accepts_existing_local_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(resolve_weights(tmp), Path(tmp))

    def test_lerobot_policy_chunk_queue_and_duck_typed_tensors(self) -> None:
        mock = _MockEngine()
        policy = AnvilPi05Policy(mock, action_dims=7, chunk_horizon=4)

        batch = {
            "observation.images.top": _DuckTorchTensor(np.zeros((1, 3, 224, 224), dtype=np.float32)),
            "observation.images.wrist": _DuckTorchTensor(np.zeros((3, 224, 224), dtype=np.float32)),
            "observation.language.tokens": _DuckTorchTensor(np.ones((1, 16), dtype=np.uint32)),
            "observation.language.attention_mask": _DuckTorchTensor(np.ones((1, 16), dtype=np.float32)),
        }

        actions = [policy.select_action(batch) for _ in range(4)]
        self.assertEqual(mock.calls, 1)
        self.assertEqual(actions[0].shape, (7,))
        np.testing.assert_allclose(actions[0], np.arange(7, dtype=np.float32) + 1000.0)
        np.testing.assert_allclose(actions[3], np.arange(7, dtype=np.float32) + 3 * 32 + 1000.0)
        self.assertAlmostEqual(policy.last_timings.total_ms, 30.0)

        # 5th step triggers replan
        a5 = policy.select_action(batch)
        self.assertEqual(mock.calls, 2)
        np.testing.assert_allclose(a5, np.arange(7, dtype=np.float32) + 2000.0)

        # reset() clears remaining queued steps
        policy.reset()
        a6 = policy.select_action(batch)
        self.assertEqual(mock.calls, 3)
        np.testing.assert_allclose(a6, np.arange(7, dtype=np.float32) + 3000.0)


if __name__ == "__main__":
    unittest.main()
