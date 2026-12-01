#!/usr/bin/env python3
"""OOM-guarded, page-cache-reclaiming Jetson Orin Nano 8 GB Edge Hardware Gauntlet.

Measures pure inference latency, unified RAM footprint, 8 GB fit, swap pressure,
power (W), energy (mJ/chunk), thermal state, and Tegra error-12 counts across
Anvil-1 (brain-rt W8A8) and late-2026 open-weight VLA / World Models with ZERO
simulator RAM interference.
"""
from __future__ import annotations

import argparse
import enum
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import typing
from pathlib import Path

# Python 3.10 compatibility shim for lerobot 0.6.2 (zero edits to brain-venv)
if not hasattr(enum, "StrEnum"):
    class _StrEnum(str, enum.Enum):
        def __str__(self) -> str:
            return str(self.value)
    enum.StrEnum = _StrEnum  # type: ignore[attr-defined]
try:
    import typing_extensions
    for _k in ("Self", "Unpack", "NotRequired", "Required", "Never", "assert_never"):
        if not hasattr(typing, _k) and hasattr(typing_extensions, _k):
            setattr(typing, _k, getattr(typing_extensions, _k))
except Exception:
    pass

SSD_ROOT = Path(os.environ.get("ANVILBENCH_SSD_ROOT", "/ssd/anvilbench"))
OUT_ROOT = SSD_ROOT / "edge_hw"
HF_CACHE = SSD_ROOT / "hf_cache"
BRAIN_RT_BIN = os.environ.get(
    "BRAIN_RT_BIN",
    str(Path(__file__).resolve().parents[1] / "rt" / "target" / "release" / "brain-rt"),
)
ANVIL_WEIGHTS = os.environ.get("ANVIL_WEIGHTS", str(Path.home() / "pi05-libero-w8t-rotmix2"))
ANVIL_TRT_ROOT = Path(os.environ.get("ANVIL_TRT_DIR", str(Path.home() / "trt" / "engines")))
ANVIL_OBS_ROOT = Path(os.environ.get("ANVIL_OBS_DIR", str(Path.home() / "golden" / "local")))
JETSON_MEM_LIMIT_MIB = 7607.0
SWAP_GROWTH_KILL_MIB = 3500.0
MIN_SSD_FREE_GB = 16.0

MODELS: list[dict] = [
    {
        "id": "anvil1_w8a8_5step_2cam",
        "name": "Anvil-1 (W8A8 5-step, 2-cam LIBERO)",
        "kind": "brain_rt",
        "params_b": 3.0,
        "steps": 5,
        "cameras": 2,
        "trt_dir": str(ANVIL_TRT_ROOT / "libero"),
        "obs": str(ANVIL_OBS_ROOT / "libero_obs.safetensors"),
        "weights": ANVIL_WEIGHTS,
        "repeats": 30,
    },
    {
        "id": "anvil1_w8a8_10step_2cam",
        "name": "Anvil-1 (W8A8 10-step, 2-cam LIBERO)",
        "kind": "brain_rt",
        "params_b": 3.0,
        "steps": 10,
        "cameras": 2,
        "trt_dir": str(ANVIL_TRT_ROOT / "libero"),
        "obs": str(ANVIL_OBS_ROOT / "libero_obs.safetensors"),
        "weights": ANVIL_WEIGHTS,
        "repeats": 30,
    },
    {
        "id": "anvil1_w8a8_5step_3cam",
        "name": "Anvil-1 (W8A8 5-step, 3-cam Base)",
        "kind": "brain_rt",
        "params_b": 3.0,
        "steps": 5,
        "cameras": 3,
        "trt_dir": str(ANVIL_TRT_ROOT / "base"),
        "obs": str(ANVIL_OBS_ROOT / "e2e_three_cameras.safetensors"),
        "weights": ANVIL_WEIGHTS,
        "repeats": 30,
    },
    {
        "id": "anvil1_w8a8_10step_3cam",
        "name": "Anvil-1 (W8A8 10-step, 3-cam Base)",
        "kind": "brain_rt",
        "params_b": 3.0,
        "steps": 10,
        "cameras": 3,
        "trt_dir": str(ANVIL_TRT_ROOT / "base"),
        "obs": str(ANVIL_OBS_ROOT / "e2e_three_cameras.safetensors"),
        "weights": ANVIL_WEIGHTS,
        "repeats": 30,
    },
    {
        "id": "smolvla_450m",
        "name": "SmolVLA (0.45B, LeRobot bf16)",
        "kind": "lerobot",
        "params_b": 0.45,
        "repo": "lerobot/smolvla_libero",
        "policy_type": "smolvla",
        "repeats": 30,
    },
    {
        "id": "xvla_900m",
        "name": "X-VLA (0.9B, LeRobot bf16)",
        "kind": "lerobot",
        "params_b": 0.9,
        "repo": "lerobot/xvla-libero",
        "policy_type": "xvla",
        "repeats": 30,
    },
    {
        "id": "vla_jepa",
        "name": "VLA-JEPA (V-JEPA 2 Latent WM, LeRobot bf16)",
        "kind": "lerobot",
        "params_b": 1.0,
        "repo": "lerobot/VLA-JEPA-LIBERO",
        "policy_type": "vla_jepa",
        "repeats": 30,
    },
    {
        "id": "cosmos3_edge",
        "name": "NVIDIA Cosmos 3 Edge Policy (LeRobot)",
        "kind": "lerobot",
        "params_b": 2.0,
        "repo": "lerobot/Cosmos3-Edge-Policy-LIBERO",
        "policy_type": "auto",
        "repeats": 30,
    },
    {
        "id": "molmoact2",
        "name": "AllenAI MolmoAct2 (LeRobot bf16)",
        "kind": "lerobot",
        "params_b": 3.0,
        "repo": "allenai/MolmoAct2-LIBERO-LeRobot",
        "policy_type": "molmoact2",
        "repeats": 30,
    },
    {
        "id": "groot_n16_3b",
        "name": "NVIDIA GR00T N1.6 (3B, LeRobot bf16)",
        "kind": "lerobot",
        "params_b": 3.0,
        "repo": "0xAnkitSingh/GR00T-N1.6-LIBERO",
        "policy_type": "groot",
        "repeats": 20,
    },
    {
        "id": "stock_pi05_bf16",
        "name": "Stock pi0.5 (3B, PyTorch bf16 10-step)",
        "kind": "lerobot",
        "params_b": 3.0,
        "repo": "lerobot/pi05_libero_finetuned",
        "policy_type": "pi05",
        "repeats": 10,
    },
    {
        "id": "lingbot_vla_v2_6b",
        "name": "LingBot-VLA v2 (6B, LeRobot bf16)",
        "kind": "lerobot",
        "params_b": 6.0,
        "repo": "lerobot/lingbot_vla_v2_robotwin",
        "policy_type": "lingbot_vla_v2",
        "repeats": 10,
    },
]


def read_meminfo() -> dict[str, float]:
    vals: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            num = parts[1].strip().split()[0]
            try:
                vals[parts[0]] = int(num) / 1024.0
            except ValueError:
                pass
    total = vals.get("MemTotal", JETSON_MEM_LIMIT_MIB)
    free = vals.get("MemFree", 0.0)
    avail = vals.get("MemAvailable", free)
    buffers = vals.get("Buffers", 0.0)
    cached = vals.get("Cached", 0.0)
    sreclaim = vals.get("SReclaimable", 0.0)
    swap_tot = vals.get("SwapTotal", 0.0)
    swap_free = vals.get("SwapFree", swap_tot)
    return {
        "mem_total_mib": round(total, 1),
        "mem_free_mib": round(free, 1),
        "mem_available_mib": round(avail, 1),
        "buff_cache_reclaimable_mib": round(buffers + cached + sreclaim, 1),
        "mem_used_noncache_mib": round(max(0.0, total - avail), 1),
        "swap_used_mib": round(max(0.0, swap_tot - swap_free), 1),
    }


def relinquish_page_cache() -> dict[str, float]:
    """Measure reclaimable Linux page cache, drop it cleanly, and return before/after delta."""
    before = read_meminfo()
    subprocess.run(
        ["sudo", "-n", "sh", "-c", "sync && echo 3 > /proc/sys/vm/drop_caches"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(2.0)
    after = read_meminfo()
    reclaimed = round(max(0.0, after["mem_free_mib"] - before["mem_free_mib"]), 1)
    return {
        "mem_free_before_mib": before["mem_free_mib"],
        "buff_cache_reclaimable_before_mib": before["buff_cache_reclaimable_mib"],
        "mem_available_before_mib": before["mem_available_mib"],
        "mem_free_after_mib": after["mem_free_mib"],
        "mem_available_after_mib": after["mem_available_mib"],
        "reclaimed_mib": reclaimed,
        "swap_used_mib": after["swap_used_mib"],
    }


def wait_cooldown(max_temp_c: float = 52.0, max_wait_s: int = 60) -> float:
    t0 = time.monotonic()
    last_t = 0.0
    while True:
        temps = []
        for p in Path("/sys/devices/virtual/thermal").glob("thermal_zone*/temp"):
            try:
                v = int(p.read_text().strip()) / 1000.0
                if 10.0 < v < 120.0:
                    temps.append(v)
            except Exception:
                pass
        last_t = max(temps) if temps else 0.0
        if last_t <= max_temp_c or (time.monotonic() - t0) >= max_wait_s:
            return round(last_t, 2)
        time.sleep(3.0)


def maybe_purge_hf_cache() -> float:
    st = shutil.disk_usage("/ssd")
    free_gb = st.free / (1024**3)
    if free_gb < MIN_SSD_FREE_GB:
        hub = HF_CACHE / "hub"
        if hub.exists():
            print(f"[CACHE_PURGE] /ssd free={free_gb:.1f} GB < {MIN_SSD_FREE_GB} GB -> clearing {hub}", flush=True)
            shutil.rmtree(hub, ignore_errors=True)
            hub.mkdir(parents=True, exist_ok=True)
            relinquish_page_cache()
        free_gb = shutil.disk_usage("/ssd").free / (1024**3)
    return round(free_gb, 2)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 2)


class TegrastatsMonitor:
    def __init__(self) -> None:
        self.stop_ev = threading.Event()
        self.peak_ram_mib = 0.0
        self.peak_swap_mib = 0.0
        self.peak_temp_c = 0.0
        self.power_samples_w: list[tuple[float, float]] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", "250"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self.stop_ev.is_set():
                break
            ts = time.time()
            m = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            if m:
                self.peak_ram_mib = max(self.peak_ram_mib, float(m.group(1)))
            m = re.search(r"SWAP\s+(\d+)/(\d+)MB", line)
            if m:
                self.peak_swap_mib = max(self.peak_swap_mib, float(m.group(1)))
            for tm in re.finditer(r"@([0-9]+(?:\.[0-9]+)?)C", line):
                self.peak_temp_c = max(self.peak_temp_c, float(tm.group(1)))
            m = re.search(r"VDD_IN\s+(\d+)mW", line)
            if m:
                self.power_samples_w.append((ts, float(m.group(1)) / 1000.0))

    def stop(self, infer_window: tuple[float, float] | None = None) -> dict[str, float | None]:
        self.stop_ev.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2)
        all_w = [w for _, w in self.power_samples_w]
        mean_w = round(sum(all_w) / len(all_w), 3) if all_w else 0.0
        infer_mean_w = None
        if infer_window is not None:
            t_start, t_end = infer_window
            win_w = [w for ts, w in self.power_samples_w if t_start <= ts <= t_end]
            if win_w:
                infer_mean_w = round(sum(win_w) / len(win_w), 3)
        return {
            "peak_ram_mib": round(self.peak_ram_mib, 1),
            "peak_swap_mib": round(self.peak_swap_mib, 1),
            "peak_temp_c": round(self.peak_temp_c, 2),
            "mean_power_w": mean_w,
            "infer_mean_power_w": infer_mean_w,
        }


def run_worker_brain_rt(spec: dict, out_json: Path, *, repeats_override: int | None = None) -> None:
    env = os.environ.copy()
    env.update({
        "BRAIN_TRT_SIGLIP": spec["trt_dir"],
        "BRAIN_TRT_SIGLIP_CAMERAS": str(spec["cameras"]),
        "BRAIN_W8A8": "1",
        "BRAIN_ATTN": "1",
        "BRAIN_GEMM_V4": "1",
        "BRAIN_FUSE_GLUE": "1",
        "BRAIN_DENOISE_STEPS": str(spec["steps"]),
    })
    repeats = repeats_override if repeats_override is not None else int(spec["repeats"])
    out_tmp = Path(tempfile.mktemp(prefix="brt_", suffix=".json", dir=str(SSD_ROOT / "tmp")))
    cmd = [
        BRAIN_RT_BIN,
        "run",
        "--weights", spec["weights"],
        "--obs", spec["obs"],
        "--out", str(out_tmp),
        "--device", "cuda",
        "--dtype", "bf16",
        "--repeat", str(repeats),
    ]
    t_proc0 = time.time()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    t_proc1 = time.time()
    out_tmp.unlink(missing_ok=True)
    err12 = res.stderr.count("error 12")
    if res.returncode != 0:
        out_json.write_text(json.dumps({"status": "error", "error": res.stderr[-500:], "gpu_err12": err12}))
        return
    # Parse JSON line from stderr
    parsed = None
    for line in reversed(res.stderr.splitlines()):
        line = line.strip()
        if line.startswith("{") and '"timed"' in line:
            parsed = json.loads(line)
            break
    if not parsed or not parsed.get("timed"):
        out_json.write_text(json.dumps({"status": "error", "error": "No timed JSON in stderr", "gpu_err12": err12}))
        return
    siglip_backend = parsed.get("siglip_backend", "unknown")
    if env.get("BRAIN_TRT_SIGLIP") and siglip_backend != "tensorrt-fp16":
        out_json.write_text(json.dumps({
            "status": "error",
            "error": f"Expected siglip_backend='tensorrt-fp16' when BRAIN_TRT_SIGLIP is set, got {siglip_backend!r}",
            "siglip_backend": siglip_backend,
            "gpu_err12": err12,
        }))
        return
    load_s = round(float(parsed.get("load_s", 0.0)), 2)
    totals = [float(t["prefix_ms"]) + float(t["denoise_ms"]) for t in parsed["timed"]]
    img_ms = [float(t.get("images_ms", 0.0)) for t in parsed["timed"]]
    den_ms = [float(t["denoise_ms"]) for t in parsed["timed"]]
    out_json.write_text(json.dumps({
        "status": "ok",
        "siglip_backend": siglip_backend,
        "load_s": load_s,
        "infer_t_start": t_proc0 + load_s,
        "infer_t_end": t_proc1,
        "n_chunks": len(totals),
        "latencies_ms": [round(x, 2) for x in totals],
        "p50_ms": percentile(totals, 50),
        "p95_ms": percentile(totals, 95),
        "p99_ms": percentile(totals, 99),
        "images_p50_ms": percentile(img_ms, 50),
        "denoise_p50_ms": percentile(den_ms, 50),
        "gpu_err12": err12,
    }))


def run_worker_lerobot(spec: dict, out_json: Path, *, repeats_override: int | None = None, warmup: int = 3) -> None:
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    t_load0 = time.monotonic()
    cfg = PreTrainedConfig.from_pretrained(spec["repo"])
    ptype = spec["policy_type"] if spec["policy_type"] != "auto" else cfg.type
    cls = get_policy_class(ptype)
    policy = cls.from_pretrained(spec["repo"], config=cfg)
    policy = policy.to(device="cuda", dtype=torch.bfloat16)
    policy.eval()
    preprocess = None
    try:
        preprocess, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=spec["repo"])
    except Exception:
        preprocess = None
    load_s = round(time.monotonic() - t_load0, 2)

    # Synthesize valid raw observation matching cfg.input_features (skip empty_camera_* padding keys!)
    raw_batch: dict = {"task": "pick up the black bowl on the stove and place it on the plate"}
    live_cams = 0
    for key, feat in (cfg.input_features or {}).items():
        if "empty_camera" in key:
            continue
        shape = tuple(feat.shape)
        ftype = str(getattr(feat, "type", "")).upper()
        if "VISUAL" in ftype or key.startswith("observation.images"):
            raw_batch[key] = torch.rand((1, *shape), device="cuda", dtype=torch.float32)
            live_cams += 1
        else:
            raw_batch[key] = torch.zeros((1, *shape), device="cuda", dtype=torch.float32)

    repeats = repeats_override if repeats_override is not None else int(spec["repeats"])
    # Warmup + timed repeats (timing full preprocess + forward end-to-end, with explicit inference power window!)
    latencies: list[float] = []
    infer_t_start = 0.0
    infer_t_end = 0.0
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(warmup + repeats):
            policy.reset()
            torch.cuda.synchronize()
            if i == warmup:
                infer_t_start = time.time()
            t0 = time.monotonic()
            if preprocess is not None:
                inp = preprocess(dict(raw_batch))
                for k, v in list(inp.items()):
                    if isinstance(v, torch.Tensor):
                        inp[k] = v.to(device="cuda")
            else:
                inp = dict(raw_batch)
                inp["task"] = [raw_batch["task"]]
            if hasattr(policy, "predict_action_chunk"):
                _ = policy.predict_action_chunk(inp)
            else:
                _ = policy.select_action(inp)
            torch.cuda.synchronize()
            ms = (time.monotonic() - t0) * 1000.0
            if i >= warmup:
                latencies.append(round(ms, 2))
                infer_t_end = time.time()
            if ms > 15000.0:
                out_json.write_text(json.dumps({
                    "status": "swap_thrash_slow",
                    "load_s": load_s,
                    "live_cameras": live_cams,
                    "n_chunks": len(latencies),
                    "p50_ms": round(ms, 2),
                    "error": f"Single chunk took {ms:.0f} ms (>15s real-time cap)",
                }))
                return

    out_json.write_text(json.dumps({
        "status": "ok",
        "load_s": load_s,
        "live_cameras": live_cams,
        "infer_t_start": infer_t_start,
        "infer_t_end": infer_t_end,
        "n_chunks": len(latencies),
        "latencies_ms": latencies,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "gpu_err12": 0,
    }))


def run_one_model_guarded(spec: dict) -> dict:
    mid = spec["id"]
    mdir = OUT_ROOT / mid
    mdir.mkdir(parents=True, exist_ok=True)
    final_p = mdir / "jetson_bench.json"

    # 1. Reclaim page cache BEFORE model & log exact reclaimable bytes
    pre_cache = relinquish_page_cache()
    start_temp = wait_cooldown(52.0, 60)
    baseline_swap = pre_cache["swap_used_mib"]
    print(
        f"\n[GAUNTLET] === {mid} ({spec['name']}) === "
        f"reclaimed={pre_cache['reclaimed_mib']} MiB (cache_before={pre_cache['buff_cache_reclaimable_before_mib']} MiB, "
        f"free_after={pre_cache['mem_free_after_mib']} MiB, swap={baseline_swap} MiB, temp={start_temp}C)",
        flush=True,
    )

    # Pre-download HF weights OUTSIDE the timing/OOM window (so download time != load timeout)
    if spec["kind"] == "lerobot":
        from huggingface_hub import snapshot_download
        try:
            print(f"  [DL] Ensuring HF snapshot {spec['repo']} on /ssd...", flush=True)
            snapshot_download(repo_id=spec["repo"], cache_dir=str(HF_CACHE / "hub"))
            # Drop page cache generated by downloading the multi-GB safetensors!
            dl_cache = relinquish_page_cache()
            print(f"  [DL_CACHE_DROP] Reclaimed {dl_cache['reclaimed_mib']} MiB after download (free={dl_cache['mem_free_after_mib']} MiB)", flush=True)
            pre_cache["post_download_reclaimed_mib"] = dl_cache["reclaimed_mib"]
            pre_cache["mem_free_after_mib"] = dl_cache["mem_free_after_mib"]
            pre_cache["mem_available_after_mib"] = dl_cache["mem_available_after_mib"]
            baseline_swap = dl_cache["swap_used_mib"]
        except Exception as exc:
            rec = {
                "model_id": mid,
                "name": spec["name"],
                "params_b": spec["params_b"],
                "host": "jetson",
                "sim_running": False,
                "status": "download_error",
                "fits_8gb_jetson": None,
                "error": repr(exc)[:400],
                "pre_cache_reclaim": pre_cache,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            final_p.write_text(json.dumps(rec, indent=2) + "\n")
            return rec

    # 2. Launch isolated child worker under tegrastats + 500ms OOM/swap/timeout watchdog
    w_out = mdir / "_worker_out.json"
    w_out.unlink(missing_ok=True)
    mon = TegrastatsMonitor()
    mon.start()
    t0 = time.monotonic()
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", mid, "--worker-out", str(w_out)]
    proc = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    killed_reason = None
    max_wall_s = 360.0
    while proc.poll() is None:
        time.sleep(0.5)
        mi = read_meminfo()
        swap_growth = mi["swap_used_mib"] - baseline_swap
        elapsed = time.monotonic() - t0
        if swap_growth > SWAP_GROWTH_KILL_MIB:
            killed_reason = f"swap_killed (swap_growth={swap_growth:.0f} MiB > {SWAP_GROWTH_KILL_MIB:.0f} MiB)"
            break
        if elapsed > max_wall_s:
            killed_reason = f"timeout ({elapsed:.0f}s > {max_wall_s:.0f}s)"
            break

    if killed_reason is not None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=5)
        w_stdout, w_stderr = "", ""
    else:
        w_stdout, w_stderr = proc.communicate(timeout=5)

    hw_win = None
    wdata: dict = {}
    if w_out.exists() and w_out.stat().st_size > 0:
        try:
            wdata = json.loads(w_out.read_text())
        except Exception:
            pass
    w_out.unlink(missing_ok=True)
    if wdata.get("infer_t_start") and wdata.get("infer_t_end"):
        hw_win = (float(wdata["infer_t_start"]), float(wdata["infer_t_end"]))
    hw = mon.stop(infer_window=hw_win)
    wall_s = round(time.monotonic() - t0, 2)

    if killed_reason is not None:
        status = "oom_or_swap_killed"
        fits = False
        err = killed_reason
    elif proc.returncode in (-9, 137) or "OutOfMemoryError" in w_stderr or "CUDA out of memory" in w_stderr:
        status = "oom_killed"
        fits = False
        err = (w_stderr or f"exit={proc.returncode}")[-400:]
    elif wdata.get("status") == "ok":
        status = "ok"
        fits = hw["peak_ram_mib"] <= JETSON_MEM_LIMIT_MIB and (hw["peak_swap_mib"] - baseline_swap) < 1500.0
        err = None
    elif wdata.get("status") == "swap_thrash_slow":
        status = "swap_thrash_slow"
        fits = False
        err = wdata.get("error")
    else:
        status = "error"
        fits = None
        err = (wdata.get("error") or w_stderr or f"exit={proc.returncode}")[-500:]

    p50 = float(wdata.get("p50_ms", 0.0))
    mj_per_chunk = round(hw["mean_power_w"] * p50, 1) if (status == "ok" and p50 > 0) else None
    infer_w = hw.get("infer_mean_power_w")
    infer_mj = round(float(infer_w) * p50, 1) if (status == "ok" and p50 > 0 and infer_w is not None) else None

    # 3. Relinquish cache AFTER model & manage /ssd space
    post_cache = relinquish_page_cache()
    ssd_free_gb = maybe_purge_hf_cache()

    rec = {
        "model_id": mid,
        "name": spec["name"],
        "kind": spec["kind"],
        "params_b": spec["params_b"],
        "repo_or_weights": spec.get("repo") or spec.get("weights"),
        "host": "jetson",
        "power_mode": "MAXN_SUPER",
        "sim_running": False,
        "status": status,
        "fits_8gb_jetson": fits,
        "load_s": wdata.get("load_s"),
        "n_chunks": wdata.get("n_chunks", 0),
        "p50_ms": wdata.get("p50_ms"),
        "p95_ms": wdata.get("p95_ms"),
        "p99_ms": wdata.get("p99_ms"),
        "images_p50_ms": wdata.get("images_p50_ms"),
        "denoise_p50_ms": wdata.get("denoise_p50_ms"),
        "peak_ram_mib": hw["peak_ram_mib"],
        "peak_swap_mib": hw["peak_swap_mib"],
        "mean_power_w": hw["mean_power_w"],
        "infer_mean_power_w": infer_w,
        "energy_mj_per_chunk": mj_per_chunk,
        "infer_energy_mj_per_chunk": infer_mj,
        "siglip_backend": wdata.get("siglip_backend"),
        "live_cameras": wdata.get("live_cameras", spec.get("cameras")),
        "peak_temp_c": hw["peak_temp_c"],
        "gpu_err12": wdata.get("gpu_err12", 0),
        "wall_s": wall_s,
        "pre_cache_reclaim": pre_cache,
        "post_cache_reclaim": post_cache,
        "ssd_free_gb_after": ssd_free_gb,
        "error": err,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    final_p.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"[DONE] {mid:24s} status={status:18s} fits_8gb={str(fits):5s} "
        f"p50={rec['p50_ms']}ms p99={rec['p99_ms']}ms ram={hw['peak_ram_mib']}MiB "
        f"swap={hw['peak_swap_mib']}MiB pwr={hw['mean_power_w']}W temp={hw['peak_temp_c']}C "
        f"post_reclaimed={post_cache['reclaimed_mib']}MiB",
        flush=True,
    )
    write_markdown_report()
    return rec


def write_markdown_report() -> None:
    lines = [
        "# Jetson Orin Nano 8 GB — Pure Edge Hardware Gauntlet Report",
        "",
        "- **Host:** Physical 8 GB Jetson Orin Nano Super (`MAXN_SUPER`, `MemTotal = 7,607 MiB`, `sim_running = False`)",
        "- **Page-Cache Discipline:** Reclaimable Linux page cache (`Buffers + Cached + SReclaimable`) is explicitly measured and relinquished (`sync && echo 3 > /proc/sys/vm/drop_caches`) before and after every model.",
        f"- **Updated:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        "",
        "| Model | Params | Status | Fits 8 GB | p50 (ms) | p99 (ms) | Peak RAM (MiB) | Peak Swap (MiB) | Power (W) | mJ/chunk | Reclaimed Cache (MiB) |",
        "| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for spec in MODELS:
        p = OUT_ROOT / spec["id"] / "jetson_bench.json"
        if not p.exists():
            lines.append(f"| {spec['name']} | {spec['params_b']}B | *queued* | — | — | — | — | — | — | — | — |")
            continue
        r = json.loads(p.read_text())
        recl = (r.get("pre_cache_reclaim") or {}).get("reclaimed_mib", 0.0)
        dl_recl = (r.get("pre_cache_reclaim") or {}).get("post_download_reclaimed_mib", 0.0)
        tot_recl = round(float(recl) + float(dl_recl), 1)
        if r.get("status") == "error":
            fits_str = "— (error)"
        elif r.get("fits_8gb_jetson") is True:
            fits_str = "YES"
        elif r.get("fits_8gb_jetson") is False:
            fits_str = "NO"
        else:
            fits_str = "—"
        lines.append(
            f"| {r['name']} | {r['params_b']}B | `{r['status']}` | **{fits_str}** | "
            f"{r.get('p50_ms') or '—'} | {r.get('p99_ms') or '—'} | {r.get('peak_ram_mib') or '—'} | "
            f"{r.get('peak_swap_mib') or '—'} | {r.get('mean_power_w') or '—'} | "
            f"{r.get('energy_mj_per_chunk') or '—'} | {tot_recl} |"
        )
    (OUT_ROOT / "JETSON_GAUNTLET_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None)
    ap.add_argument("--worker-out", type=Path, default=None)
    ap.add_argument("--only", default=None, help="Comma-separated model IDs to run")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE / "hub")
    os.environ["TORCH_HOME"] = str(SSD_ROOT / "torch_cache")
    os.environ["TMPDIR"] = str(SSD_ROOT / "tmp")

    spec_map = {m["id"]: m for m in MODELS}
    if args.worker:
        spec = spec_map[args.worker]
        try:
            if spec["kind"] == "brain_rt":
                run_worker_brain_rt(spec, args.worker_out)
            else:
                run_worker_lerobot(spec, args.worker_out)
        except Exception as exc:
            args.worker_out.write_text(json.dumps({"status": "error", "error": repr(exc)[:500]}))
        return

    targets = [m for m in MODELS if (not args.only or m["id"] in args.only.split(","))]
    for spec in targets:
        p = OUT_ROOT / spec["id"] / "jetson_bench.json"
        if p.exists() and not args.force:
            print(f"[SKIP] {spec['id']} already done ({p})", flush=True)
            continue
        run_one_model_guarded(spec)
    write_markdown_report()
    print("\nJETSON_EDGE_GAUNTLET_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
