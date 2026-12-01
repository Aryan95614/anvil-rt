"""Provenance & statistical integrity tests for AnvilBench (prevents mock-row leaks & TOST drift)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import runner_libero as rl
import scorer as sr


class DryRunProvenanceTests(unittest.TestCase):
    def test_mock_run_is_marked_synthetic_with_banner(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dry10"
            card = rl.execute_manifest(
                rl.RunConfig(split="dev", mode="fast", limit=10, save_videos=False),
                out_dir,
                rl.MockLiberoBackend(),
                allow_temp_out=True,
            )
            self.assertTrue(card["synthetic"])
            md = sr.render_markdown(card)
            self.assertIn("NOT A MEASUREMENT", md)
            self.assertIn("NOT A MEASUREMENT", (out_dir / "summary.md").read_text(encoding="utf-8"))

    def test_resume_refuses_mixing_synthetic_and_real_backends(self):
        class _DummyRealBackend:
            def run_batch(self, *_a, **_kw):
                raise AssertionError("Should refuse before launching real backend")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "mix"
            rl.execute_manifest(
                rl.RunConfig(split="dev", mode="fast", limit=2, save_videos=False),
                out_dir,
                rl.MockLiberoBackend(),
                allow_temp_out=True,
            )
            with self.assertRaisesRegex(ValueError, "mixes --dry-run mock rows"):
                rl.execute_manifest(
                    rl.RunConfig(split="dev", mode="fast", limit=4, save_videos=False, resume=True),
                    out_dir,
                    _DummyRealBackend(),  # type: ignore[arg-type]
                    allow_temp_out=True,
                )

    def test_paired_tost_matches_canonical_cohorts(self):
        # Canonical 1,936-pair cohort (88 vs 89 flips) -> TOST +-2 pp p = 0.0023
        p_1936 = sr.paired_tost_p(88, 89, 1936, margin_pp=2.0)
        self.assertAlmostEqual(p_1936, 0.0023, places=3)
        # Historical 1,390-pair cohort (80 vs 78 flips) -> TOST +-2 pp p = 0.0201
        p_1390 = sr.paired_tost_p(80, 78, 1390, margin_pp=2.0)
        self.assertAlmostEqual(p_1390, 0.0201, places=3)
        # Non-B1K 1,740-pair cohort (88 vs 89 flips) -> TOST +-2 pp p = 0.0055
        p_1740 = sr.paired_tost_p(88, 89, 1740, margin_pp=2.0)
        self.assertLess(p_1740, 0.01)

    def test_readme_contains_no_mock_dryrun_triple(self):
        with tempfile.TemporaryDirectory() as tmp:
            card = rl.execute_manifest(
                rl.RunConfig(split="dev", mode="fast", limit=10, save_videos=False),
                Path(tmp) / "dry10",
                rl.MockLiberoBackend(),
                allow_temp_out=True,
            )
        sp = card["overall"]["speed_and_edge"]
        p50 = f"{sp['latency_p50_ms']:.1f}"
        p99 = f"{sp['latency_p99_ms']:.1f}"
        ram = f"{int(round(sp['peak_ram_mib'])):,}"
        readme_path = Path(__file__).resolve().parents[2] / "README.md"
        for i, line in enumerate(readme_path.read_text(encoding="utf-8").splitlines(), 1):
            self.assertFalse(
                p50 in line and p99 in line and ram in line,
                f"README.md:{i} appears to publish MockLiberoBackend output ({p50}/{p99}/{ram})",
            )


if __name__ == "__main__":
    unittest.main()
