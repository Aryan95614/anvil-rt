"""Readable unit tests for the plain LIBERO manifest runner and local HTML video viewer.

Run with: `make test` (or `python3 -m unittest discover -v -p "test_*.py"`).
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import runner_libero as rl
import schema as sc
import scorer as sr
import sealed_guard as g
import viewer as vw


class CountingMockBackend(rl.MockLiberoBackend):
    def __init__(self):
        self.calls: list[str] = []

    def run_case(self, row: dict[str, str], cfg: rl.RunConfig, rel_video: str | None) -> dict:
        self.calls.append(row["case_id"])
        return super().run_case(row, cfg, rel_video)


class RunnerTests(unittest.TestCase):
    """Checks manifest selection, resume, anti-leakage gating, steady-state timings, and lean outputs."""

    def test_steady_state_drops_batch_warmup_and_horizons_match_suite(self):
        """Drops chunk-0 TRT warmup on episode 0 only, and gives libero_10 its full 520-step horizon."""
        self.assertEqual(rl.steady_state_latencies([6584.0, 371.0, 380.0], is_first_episode_in_batch=True), [371.0, 380.0])
        self.assertEqual(rl.steady_state_latencies([371.0, 380.0], is_first_episode_in_batch=False), [371.0, 380.0])
        self.assertEqual(rl.max_steps_for("libero_10"), 520)
        self.assertEqual(rl.max_steps_for("libero_spatial"), 300)

    def test_contiguous_batch_grouping_matches_dev_and_sealed_layouts(self):
        """Contiguous layout batching groups Dev (40 tasks x 5 layouts) into 40 clean task batches."""
        dev_rows = rl.select_libero_cases(rl.RunConfig(split="dev"))
        batches = rl.group_contiguous_batches(dev_rows)
        self.assertEqual(len(batches), 40)
        self.assertTrue(all(len(b) == 5 and int(b[0]["layout"]) == 0 for b in batches))

    def test_dev_runner_dry_run_emits_lean_jsonl_and_summary_without_html(self):
        """Dry-run on Dev emits schema-valid results.jsonl, summary.json/md, relative video paths, and no HTML bloat."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_dev"
            cfg = rl.RunConfig(split="dev", mode="fast", limit=6, resume=True)
            backend = CountingMockBackend()
            card = rl.execute_manifest(cfg, out_dir, backend)

            self.assertEqual(len(backend.calls), 6)
            self.assertEqual(card["overall"]["coverage"]["completed"], 6)
            loaded = sc.read_jsonl(out_dir / "results.jsonl", expected_set="anvilbench_dev")
            self.assertEqual(len(loaded), 6)
            self.assertTrue(all(str(r["video_path"]).startswith("videos/") for r in loaded))
            self.assertTrue((out_dir / "summary.json").exists())
            self.assertTrue((out_dir / "summary.md").exists())
            self.assertFalse((out_dir / "report.html").exists())

    def test_resume_skips_completed_cases(self):
        """Re-running with resume=True skips already-finished case_ids and runs only remaining cases."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_resume"
            b1 = CountingMockBackend()
            rl.execute_manifest(rl.RunConfig(split="dev", limit=3, resume=True), out_dir, b1)
            self.assertEqual(len(b1.calls), 3)

            b2 = CountingMockBackend()
            card = rl.execute_manifest(rl.RunConfig(split="dev", limit=5, resume=True), out_dir, b2)
            self.assertEqual(len(b2.calls), 2)
            self.assertEqual(card["overall"]["coverage"]["completed"], 5)

    def test_runner_blocks_sealed_without_gate_and_blocks_git_output_dir(self):
        """Sealed split refuses to run without ANVILBENCH_ALLOW_SEALED_EVAL=1, and git out_dir is blocked."""
        prev = os.environ.get(g.SEALED_ENV_VAR)
        try:
            os.environ.pop(g.SEALED_ENV_VAR, None)
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(g.SealedLeakError):
                    rl.execute_manifest(
                        rl.RunConfig(split="sealed", milestone="m1", limit=2),
                        Path(tmp) / "sealed_run",
                        rl.MockLiberoBackend(),
                    )
        finally:
            if prev is None:
                os.environ.pop(g.SEALED_ENV_VAR, None)
            else:
                os.environ[g.SEALED_ENV_VAR] = prev

        with self.assertRaises(ValueError):
            rl.execute_manifest(
                rl.RunConfig(split="dev", limit=1),
                rl.HERE / "illegal_inside_git",
                rl.MockLiberoBackend(),
            )

    @unittest.skipUnless(g.SEALED_PATH.exists(), "sealed CSV is kept offline in public clones")
    def test_sealed_milestone_disables_videos_by_default(self):
        """Approved sealed milestone eval runs cleanly, logs access, and saves zero video files by default."""
        prev = os.environ.get(g.SEALED_ENV_VAR)
        try:
            os.environ[g.SEALED_ENV_VAR] = "1"
            with tempfile.TemporaryDirectory() as tmp:
                tmp_log = Path(tmp) / "SCORING_LOG.md"
                out_dir = Path(tmp) / "sealed_m1"
                rl.execute_manifest(
                    rl.RunConfig(split="sealed", milestone="v1-check", limit=3),
                    out_dir,
                    rl.MockLiberoBackend(),
                    log_path=tmp_log,
                )
                recs = sc.read_jsonl(out_dir / "results.jsonl", expected_set="anvilbench_sealed")
                self.assertEqual(len(recs), 3)
                self.assertTrue(all(r["video_path"] is None for r in recs))
                self.assertIn("v1-check", tmp_log.read_text(encoding="utf-8"))
        finally:
            if prev is None:
                os.environ.pop(g.SEALED_ENV_VAR, None)
            else:
                os.environ[g.SEALED_ENV_VAR] = prev


    def test_stock_timed_launcher_is_standalone_and_generic(self):
        """Stock mode _TIMED_LAUNCHER must not import brain_ref at top level and must time any LeRobot policy."""
        import ast

        tree = ast.parse(rl._TIMED_LAUNCHER)
        top_imports = [
            alias.name
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        ]
        self.assertFalse(any("brain_ref" in name for name in top_imports))
        self.assertIn("predict_action_chunk", rl._TIMED_LAUNCHER)
        self.assertIn("BRAIN_LIBERO_INIT_OFFSET", rl._TIMED_LAUNCHER)
        self.assertIn("_le_eval.eval_main()", rl._TIMED_LAUNCHER)

    def test_crash_record_accounting_emits_valid_crash_rows(self):
        """Failed batch returns schema-valid crashed records with no NameError on idx."""
        from unittest import mock

        rows = rl.select_libero_cases(rl.RunConfig(split="dev"))[:2]
        backend = rl.JetsonLiberoBackend(mode="stock", drop_caches=False)
        fake_res = mock.MagicMock(returncode=1, stdout="", stderr="simulated crash")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            with mock.patch("subprocess.run", return_value=fake_res):
                recs = backend.run_batch(rows, rl.RunConfig(split="dev", mode="stock"), Path(tmp) / "b0", None, out_dir, _allow_split_retry=False)
        self.assertEqual(len(recs), 2)
        for rec in recs:
            validated = sc.validate_episode(rec)
            self.assertEqual(validated["status"], "crashed")


class ViewerTests(unittest.TestCase):
    """Checks self-contained HTML viewer rendering, side-by-side stock playback, and escaping."""

    def test_side_by_side_html_viewer_renders_categories_chores_and_videos(self):
        """HTML report includes all 5 equal categories, chores, filters, and side-by-side ours/stock videos."""
        with tempfile.TemporaryDirectory() as tmp:
            d_ours = Path(tmp) / "ours"
            d_stock = Path(tmp) / "stock"
            rl.execute_manifest(rl.RunConfig(split="dev", mode="fast", limit=4), d_ours, rl.MockLiberoBackend())
            rl.execute_manifest(rl.RunConfig(split="dev", mode="exact", limit=4), d_stock, rl.MockLiberoBackend())

            ours = sc.read_jsonl(d_ours / "results.jsonl")
            stock = sc.read_jsonl(d_stock / "results.jsonl")
            card = sr.score_run(ours, expected_total=4, stock_records=stock)
            out_html = Path(tmp) / "side_by_side.html"
            vw.build_report_html(card, ours, out_html, stock_records=stock, title="Ours <vs> Stock")

            text = out_html.read_text(encoding="utf-8")
            self.assertIn("Ours &lt;vs&gt; Stock", text)  # HTML escaped
            self.assertIn("Core &amp; Long Jobs", text)
            self.assertIn("Cross-Robot &amp; Whole-Home", text)
            self.assertIn("McNemar p=", text)
            self.assertIn("<video controls", text)
            self.assertIn("Stock", text)
            self.assertEqual(json.loads((d_ours / "summary.json").read_text(encoding="utf-8"))["set"], "anvilbench_dev")


if __name__ == "__main__":
    unittest.main()
