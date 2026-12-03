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
from anvil_rt import AnvilEngine, AnvilPi05Policy, StepTimings, device_info, encode_prompt, has_cuda, resolve_weights, version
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
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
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
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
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
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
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

    def test_lerobot_policy_resizes_and_normalizes_unit_and_uint8_frames(self) -> None:
        captured: list[np.ndarray] = []

        class _CaptureEngine:
            def infer(self, images, ids, id_mask=None, image_mask=None, noise=None, action_dims=32):
                captured.append(images.copy())
                return np.zeros((50, action_dims), dtype=np.float32), StepTimings(1.0, 2.0, 3.0)

        policy = AnvilPi05Policy(_CaptureEngine(), action_dims=7)
        # Non-224x224 LeRobot [0, 1] float32 + uint8 HWC frames must resize to (2, 3, 224, 224) in [-1, 1]
        batch = {
            "observation.images.image": _DuckTorchTensor(np.full((1, 3, 128, 128), 0.75, dtype=np.float32)),
            "observation.images.image2": _DuckTorchTensor(np.full((256, 256, 3), 255, dtype=np.uint8)),
            "observation.language.tokens": _DuckTorchTensor(np.ones((1, 13), dtype=np.uint32)),
        }
        policy.predict_action_chunk(batch)
        imgs = captured[0]
        self.assertEqual(imgs.shape, (2, 3, 224, 224))
        self.assertEqual(imgs.dtype, np.float32)
        np.testing.assert_allclose(imgs[0], 0.5, atol=1e-4)
        np.testing.assert_allclose(imgs[1], 1.0, atol=1e-4)

    def test_cudarc_version_clamp_and_sm70_library_selection(self) -> None:
        self.assertEqual(
            hatch_build.resolve_cudarc_cuda_version("nvcc", {}, version_output="Cuda compilation tools, release 13.5, V13.5.0"),
            "13.4",
        )
        self.assertIsNone(
            hatch_build.resolve_cudarc_cuda_version("nvcc", {}, version_output="Cuda compilation tools, release 12.6, V12.6.77"),
        )
        if sys.platform == "linux":
            self.assertEqual(_candidate_names(compute_major=7)[0], "libbrain_rt_cuda_sm70.so")
            self.assertEqual(_candidate_names(compute_major=8)[0], "libbrain_rt_cuda.so")

    def test_multi_gpu_min_compute_cap_and_cargo_target_dir(self) -> None:
        self.assertEqual(hatch_build.parse_compute_cap("8.9\n8.6\n"), "86")
        self.assertEqual(hatch_build.parse_compute_cap("12.0\n8.9\n"), "89")
        self.assertEqual(hatch_build.parse_compute_cap("8.9\n7.5\n"), "75")
        rt_dir = Path("/tmp/fake-rt")
        self.assertEqual(hatch_build.resolve_cargo_target_dir(rt_dir, {}), rt_dir / "target")
        self.assertEqual(hatch_build.resolve_cargo_target_dir(rt_dir, {"CARGO_TARGET_DIR": "/tmp/custom-tgt"}), Path("/tmp/custom-tgt"))
        self.assertEqual(hatch_build.resolve_cargo_target_dir(rt_dir, {"CARGO_TARGET_DIR": "custom-rel"}), rt_dir / "custom-rel")

    def test_resolve_weights_checks_local_existence_before_hf_repo_pattern(self) -> None:
        import os

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                sub = Path("local_org") / "local_ckpt"
                sub.mkdir(parents=True)
                st_file = sub / "model.safetensors"
                st_file.write_bytes(b"stub")
                self.assertEqual(resolve_weights("local_org/local_ckpt"), sub)
                self.assertEqual(resolve_weights(str(st_file)), sub)
            finally:
                os.chdir(old_cwd)

    def test_native_encode_prompt_and_lerobot_raw_task_state_and_torch_outputs(self) -> None:
        import json
        import struct
        import types

        minimal_tok = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
                {"id": 2, "content": "<bos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            ],
            "normalizer": None,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {"<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}},
            },
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": {"<pad>": 0, "<unk>": 1, "<bos>": 2, "Task": 3, ":": 4, "pick": 5, "bowl": 6, ",": 7, "State": 8, ";": 9, "Action": 10, "0": 11, "128": 12, "255": 13},
                "unk_token": "<unk>",
            },
        }

        def _write_1d_safetensors(path: Path, arrays: dict[str, np.ndarray]) -> None:
            header: dict = {}
            blobs: list[bytes] = []
            offset = 0
            for k, arr in arrays.items():
                raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
                header[k] = {"dtype": "F32", "shape": [int(arr.size)], "data_offsets": [offset, offset + len(raw)]}
                blobs.append(raw)
                offset += len(raw)
            hdr_bytes = json.dumps(header).encode("utf-8")
            path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ckpt = Path(tmp)
            tok_path = ckpt / "tokenizer.json"
            tok_path.write_text(json.dumps(minimal_tok), encoding="utf-8")
            _write_1d_safetensors(
                ckpt / "policy_preprocessor_step_2_normalizer_processor.safetensors",
                {
                    "observation.state.q01": np.full(7, -1.0, dtype=np.float32),
                    "observation.state.q99": np.full(7, 1.0, dtype=np.float32),
                },
            )
            _write_1d_safetensors(
                ckpt / "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
                {
                    "action.q01": np.full(7, -2.0, dtype=np.float32),
                    "action.q99": np.full(7, 2.0, dtype=np.float32),
                },
            )

            ids, mask = encode_prompt("pick_bowl", [-1.0, 0.0, 1.0], q01=[-1.0, -1.0, -1.0], q99=[1.0, 1.0, 1.0], tokenizer_path=tok_path)
            self.assertEqual(ids.shape, (200,))
            self.assertEqual(mask.shape, (200,))
            self.assertEqual(int(ids[0]), 2)
            self.assertEqual(int(ids[199]), 0)

            captured_ids: list[np.ndarray] = []

            class _RawPolicyEngine:
                weights_dir = ckpt

                def encode_prompt(self, task, state=None, *, q01=None, q99=None, tokenizer_path=None):
                    return encode_prompt(task, state, q01=q01, q99=q99, tokenizer_path=tokenizer_path or tok_path)

                def infer(self, images, ids, id_mask=None, image_mask=None, noise=None, action_dims=32):
                    captured_ids.append(ids.copy())
                    return np.full((50, action_dims), 0.5, dtype=np.float32), StepTimings(1.0, 2.0, 3.0)

            policy = AnvilPi05Policy(_RawPolicyEngine(), action_dims=7, chunk_horizon=2)

            had_torch = "torch" in sys.modules
            orig_torch = sys.modules.get("torch")
            try:
                if not had_torch:
                    class _FakeTensor:
                        def __init__(self, arr: np.ndarray) -> None:
                            self.arr = np.asarray(arr)
                            self.shape = self.arr.shape
                            self.device = types.SimpleNamespace(type="cpu")

                        def detach(self):
                            return self

                        def cpu(self):
                            return self

                        def numpy(self) -> np.ndarray:
                            return self.arr

                    fake_torch = types.ModuleType("torch")
                    fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
                    fake_torch.from_numpy = lambda a: _FakeTensor(a)  # type: ignore[attr-defined]
                    sys.modules["torch"] = fake_torch
                    t_img = _FakeTensor(np.zeros((1, 3, 224, 224), dtype=np.float32))
                    t_state = _FakeTensor(np.zeros((1, 7), dtype=np.float32))
                    tensor_cls = _FakeTensor
                else:
                    import torch as real_torch

                    t_img = real_torch.zeros((1, 3, 224, 224), dtype=real_torch.float32)
                    t_state = real_torch.zeros((1, 7), dtype=real_torch.float32)
                    tensor_cls = real_torch.Tensor

                raw_batch = {
                    "observation.images.image": t_img,
                    "observation.state": t_state,
                    "task": ["pick_bowl"],
                }
                act = policy.select_action(raw_batch)
                self.assertIsInstance(act, tensor_cls)
                act_np = act.detach().cpu().numpy()
                self.assertEqual(act_np.shape, (7,))
                # Normalized +0.5 mapped onto [-2, +2] via (0.5 + 1)*0.5*(2 - (-2)) + (-2) == +1.0
                np.testing.assert_allclose(act_np, np.ones(7, dtype=np.float32), atol=1e-5)
                self.assertEqual(captured_ids[0].shape, (200,))
                self.assertEqual(int(captured_ids[0][0]), 2)
            finally:
                if not had_torch:
                    sys.modules.pop("torch", None)
                elif orig_torch is not None:
                    sys.modules["torch"] = orig_torch


if __name__ == "__main__":
    unittest.main()
