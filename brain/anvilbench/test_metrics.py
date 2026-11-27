"""Readable unit tests for AnvilBench mandatory metrics, schema validation, and Jetson telemetry.

Run with: `make test` (or `python3 -m unittest discover -v -p "test_*.py"`).
"""

import tempfile
import unittest
from pathlib import Path

import schema as sc
import scorer as sr
import sealed_guard as g
import telemetry as tel


def _make_ep(
    case_id: str,
    *,
    set_name: str = "anvilbench_dev",
    category: str = "core_and_long",
    chore: str = "coffee and cooking",
    suite: str = "libero",
    sub_suite: str = "libero_object",
    task_id: str = "0",
    layout: str = "0",
    status: str = "completed",
    passed: bool = True,
    progress: float = 1.0,
    steps: int = 100,
    failure_mode: str = "none",
    p50: float = 320.0,
    p95: float = 350.0,
    p99: float = 365.0,
    peak_ram_mib: float = 5200.0,
    mean_power_w: float = 12.0,
    episode_wall_s: float = 18.0,
    peak_temp_c: float = 58.0,
    thermal_throttled: bool = False,
    gpu_alloc_errors: int = 0,
    action_l1_deg: float | None = 0.35,
    action_max_deg: float | None = 1.2,
    detector_enabled: bool = False,
    detector_flagged: bool | None = None,
    detector_score: float | None = None,
) -> dict:
    return sc.EpisodeRecord(
        case_id=case_id,
        set=set_name,
        category=category,
        chore=chore,
        suite=suite,
        sub_suite=sub_suite,
        task_id=task_id,
        layout=layout,
        seed=1000,
        status=status,
        passed=passed,
        progress=progress,
        steps=steps,
        max_steps=220,
        failure_mode=failure_mode,
        chunks=10,
        replan_steps=10,
        chunk_duration_s=0.5,
        episode_wall_s=episode_wall_s,
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        latency_p99_ms=p99,
        peak_ram_mib=peak_ram_mib,
        swap_used_mib=100.0,
        gpu_alloc_errors=gpu_alloc_errors,
        mean_power_w=mean_power_w,
        peak_temp_c=peak_temp_c,
        thermal_throttled=thermal_throttled,
        action_l1_deg=action_l1_deg,
        action_max_deg=action_max_deg,
        detector_enabled=detector_enabled,
        detector_flagged=detector_flagged,
        detector_score=detector_score,
    ).to_dict()


class SchemaTests(unittest.TestCase):
    """Checks that missing, NaN, out-of-order, or leaked fields are rejected loudly."""

    def test_valid_roundtrip_jsonl(self):
        """Valid episode records pass strict validation and round-trip cleanly through JSONL."""
        ep = _make_ep("libero:dev:libero_object-t0-none-l0")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "results.jsonl"
            self.assertEqual(sc.write_jsonl(p, [ep]), 1)
            loaded = sc.read_jsonl(p, expected_set="anvilbench_dev")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["case_id"], ep["case_id"])

    def test_rejects_missing_or_nan_mandatory_fields(self):
        """Missing latency/power/RAM fields or NaN values raise SchemaError."""
        bad = _make_ep("libero:dev:libero_object-t0-none-l0")
        del bad["peak_ram_mib"]
        with self.assertRaises(sc.SchemaError):
            sc.validate_episode(bad)

        bad_nan = _make_ep("libero:dev:libero_object-t0-none-l0", p99=float("nan"))
        with self.assertRaises(sc.SchemaError):
            sc.validate_episode(bad_nan)

        bad_order = _make_ep("libero:dev:libero_object-t0-none-l0", p50=400.0, p95=350.0, p99=360.0)
        with self.assertRaises(sc.SchemaError):
            sc.validate_episode(bad_order)

    def test_rejects_unlabelled_failure_and_mixed_sets(self):
        """Failed completed episodes must tag a failure_mode, and runs cannot mix Dev + Sealed."""
        bad_fail = _make_ep("libero:dev:libero_object-t0-none-l0", passed=False, failure_mode="none")
        with self.assertRaises(sc.SchemaError):
            sc.validate_episode(bad_fail)

        dev_ep = _make_ep("libero:dev:libero_object-t0-none-l0", set_name="anvilbench_dev")
        sealed_ep = _make_ep("libero:sealed:libero_object-t0-none-l30", set_name="anvilbench_sealed", layout="30")
        with self.assertRaises(sc.SchemaError):
            sc.validate_run([dev_ep, sealed_ep])

    def test_rejects_sealed_layout_disguised_as_dev(self):
        """A Dev record pointing at a sealed LIBERO layout (30+) triggers SealedLeakError."""
        sneaky = _make_ep("libero:dev:fake", set_name="anvilbench_dev", layout="30")
        with self.assertRaises(g.SealedLeakError):
            sc.validate_episode(sneaky)


class TelemetryTests(unittest.TestCase):
    """Checks Jetson tegrastats parsing and NvMap GPU error-12 counting."""

    def test_parse_tegrastats_and_gpu_error12(self):
        """Parses Orin Nano RAM, swap, VDD_IN power (W), peak temp (C), and error-12 lines."""
        sample_line = (
            "11-26-2026 23:10:00 RAM 3412/7607MB (lfb 420x4MB) SWAP 100/20187MB (cached 2MB) "
            "CPU [12%@1728,8%@1728] GR3D_FREQ 99% cpu@54.2C gpu@57.8C tj@59.5C VDD_IN 11450mW/11200mW"
        )
        s = tel.parse_tegrastats_line(sample_line)
        self.assertEqual(s.ram_used_mib, 3412.0)
        self.assertEqual(s.swap_used_mib, 100.0)
        self.assertAlmostEqual(s.power_w or 0.0, 11.45, places=3)
        self.assertEqual(s.peak_temp_c, 59.5)

        logs = "ok\nNvMapMemAllocInternalTagged: 1075072515 error 12\nNvMapMemAllocInternalTagged error 12\n"
        self.assertEqual(tel.count_gpu_alloc_errors(logs), 2)


class ScorerTests(unittest.TestCase):
    """Checks every mandatory AnvilBench formula against hand-calculated reference numbers."""

    def test_exact_mcnemar_and_paired_stats(self):
        """Matches exact binomial McNemar p (tie -> 1.0; 10 vs 0 wins -> p < 0.002)."""
        self.assertEqual(sr.exact_mcnemar_p(3, 3), 1.0)
        self.assertAlmostEqual(sr.exact_mcnemar_p(10, 0), 2.0 / 1024.0, places=6)

        ours = [_make_ep(f"libero:dev:libero_object-t0-none-l{i}", layout=str(i), passed=(i < 4)) for i in range(5)]
        stock = [_make_ep(f"libero:dev:libero_object-t0-none-l{i}", layout=str(i), passed=(i < 3)) for i in range(5)]
        for r in ours[4:] + stock[3:]:
            r["failure_mode"] = "timeout"
        paired = sr.score_paired_arms(ours, stock)
        self.assertEqual((paired["both_pass"], paired["only_ours"], paired["only_stock"], paired["both_fail"]), (3, 1, 0, 1))
        self.assertEqual(paired["diff_pp"], 20.0)

    def test_detector_confusion_matrix_and_aucs(self):
        """Computes exact TP/FP/TN/FN, precision, recall, F1, false alarms/100, ROC-AUC, and PR-AUC."""
        eps = [
            # 2 failed episodes: 1 caught (TP, score 0.9), 1 missed (FN, score 0.4)
            _make_ep("c1", passed=False, failure_mode="timeout", detector_enabled=True, detector_flagged=True, detector_score=0.9),
            _make_ep("c2", passed=False, failure_mode="grasp_slip", detector_enabled=True, detector_flagged=False, detector_score=0.4),
            # 2 passed episodes: 1 false alarm (FP, score 0.6), 1 quiet (TN, score 0.1)
            _make_ep("c3", passed=True, detector_enabled=True, detector_flagged=True, detector_score=0.6),
            _make_ep("c4", passed=True, detector_enabled=True, detector_flagged=False, detector_score=0.1),
        ]
        det = sr.score_detector(eps)
        self.assertEqual((det["tp"], det["fp"], det["tn"], det["fn"]), (1, 1, 1, 1))
        self.assertEqual(det["precision"], 0.5)
        self.assertEqual(det["recall"], 0.5)
        self.assertEqual(det["f1"], 0.5)
        self.assertEqual(det["false_alarms_per_100_passes"], 50.0)
        self.assertFalse(det["passes_5_per_100_bar"])
        # Rankings: 0.9(fail) > 0.6(pass) > 0.4(fail) > 0.1(pass) -> 3 of 4 concordant pairs => ROC-AUC 0.75
        self.assertEqual(det["roc_auc"], 0.75)
        # AP = (1/1)*0.5 + (2/3)*0.5 = 0.8333
        self.assertEqual(det["pr_auc"], 0.8333)

    def test_full_scorecard_coverage_throughput_energy_and_gaps(self):
        """Full scorecard tracks coverage, energy/success, shift gap, overfitting gap, and renders Markdown."""
        dev_eps = [
            _make_ep("d1", category="core_and_long", passed=True, mean_power_w=12.0, episode_wall_s=36.0),
            _make_ep("d2", category="new_scenes_and_visuals", suite="libero_pro", passed=True, mean_power_w=12.0, episode_wall_s=36.0),
        ]
        sealed_eps = [
            _make_ep("s1", set_name="anvilbench_sealed", layout="30", category="core_and_long", passed=True, mean_power_w=12.0, episode_wall_s=36.0),
            _make_ep("s2", set_name="anvilbench_sealed", layout="31", category="new_scenes_and_visuals", suite="libero_pro", passed=False, failure_mode="grasp_slip", progress=0.5, mean_power_w=12.0, episode_wall_s=36.0),
            _make_ep("s3", set_name="anvilbench_sealed", layout="32", category="instruction_following", suite="libero_pro", status="crashed", passed=False, failure_mode="crash", progress=0.0, gpu_alloc_errors=4),
        ]
        card = sr.score_run(sealed_eps, expected_total=3, dev_records=dev_eps)
        self.assertEqual(card["overall"]["coverage"]["completed"], 2)
        self.assertEqual(card["overall"]["coverage"]["crashed"], 1)
        self.assertEqual(card["overall"]["skill"]["accuracy_pct"], 50.0)
        self.assertEqual(card["overall"]["speed_and_edge"]["gpu_alloc_errors"], 4)
        self.assertTrue(card["overall"]["speed_and_edge"]["fits_8gb_jetson"])
        # 2 completed episodes * 12W * (36/3600 h) = 0.24 Wh total / 1 pass = 0.24 Wh/success
        self.assertEqual(card["overall"]["speed_and_edge"]["energy_wh_per_success"], 0.24)
        # Shifted (0%) - Core (100%) = -100.0 pp; Sealed (50%) - Dev (100%) = -50.0 pp
        self.assertEqual(card["gaps"]["shift_gap_pp"], -100.0)
        self.assertEqual(card["gaps"]["overfitting_gap_pp"], -50.0)
        self.assertEqual(card["overall"]["action_fidelity"]["mean_l1_deg"], 0.35)

        md = sr.render_markdown(card)
        self.assertIn("AnvilBench Scorecard", md)
        self.assertIn("successes/hr", md)


if __name__ == "__main__":
    unittest.main()
