"""Readable verification suite for the AnvilBench Suite manifests, lock hashes, and leak guard.

Run with: `make test` (or `python3 -m unittest -v test_manifest.py`).
"""

import hashlib
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import make_manifest as m
import sealed_guard as g

DEV_ROWS, SEALED_ROWS = m.build()
PER_HALF_SUITES = {
    "libero": 200,
    "libero_plus": 200,
    "libero_pro": 200,
    **{s: 100 for s in m.OUTSIDE},
}
PER_HALF_CATEGORIES = {c: 200 for c in m.CATEGORIES}


class ManifestTests(unittest.TestCase):
    """Checks that Dev and Sealed lists are balanced, non-overlapping, deterministic, and locked."""

    def test_counts_and_equal_categories(self):
        """Each half has 1,000 cases: exact suite shares and 5 equal categories of 200 cases each."""
        self.assertEqual(len(DEV_ROWS), 1000)
        self.assertEqual(len(SEALED_ROWS), 1000)
        for rows in (DEV_ROWS, SEALED_ROWS):
            self.assertEqual(Counter(r["suite"] for r in rows), PER_HALF_SUITES)
            self.assertEqual(Counter(r["category"] for r in rows), PER_HALF_CATEGORIES)

    def test_unique_and_no_shared_case(self):
        """All 2,000 case IDs are unique and no picked task/layout appears in both Dev and Sealed."""
        all_rows = DEV_ROWS + SEALED_ROWS
        self.assertEqual(len({r["case_id"] for r in all_rows}), 2000)
        keys = Counter(
            (r["suite"], r["sub_suite"], r["task_id"], r["change"], r["layout"])
            for r in all_rows
            if r["status"] == "picked"
        )
        self.assertEqual(max(keys.values()), 1)

    def test_sealed_never_run(self):
        """No case inside sealed AnvilBench has ever been run in prior LIBERO experiments."""
        for r in SEALED_ROWS:
            if r["status"] == "picked":
                self.assertEqual(r["seen_before"], "no")
            if r["suite"] == "libero":
                self.assertFalse(m.seen(r["sub_suite"], r["task_id"], r["layout"]))

    def test_pro_and_plus_balance(self):
        """LIBERO-PRO and LIBERO-Plus each distribute 50 cases per sub-suite in both halves."""
        for rows in (DEV_ROWS, SEALED_ROWS):
            pro = [r for r in rows if r["suite"] == "libero_pro"]
            self.assertEqual(set(Counter(r["sub_suite"] for r in pro).values()), {50})
            self.assertEqual(set(Counter(r["change"] for r in pro).values()), {50})
            plus = [r for r in rows if r["suite"] == "libero_plus"]
            self.assertEqual(set(Counter(r["sub_suite"] for r in plus).values()), {50})

    def test_deterministic(self):
        """Re-running the generator produces byte-for-byte identical Dev and Sealed CSVs."""
        dev2, sealed2 = m.build()
        self.assertEqual(m.to_csv(DEV_ROWS), m.to_csv(dev2))
        self.assertEqual(m.to_csv(SEALED_ROWS), m.to_csv(sealed2))

    def test_locked_files_hashes_and_overwrite_guard(self):
        """Combined manifest.csv is absent, on-disk CSVs match manifest.sha256, and overwrite is refused."""
        self.assertFalse((m.HERE / "manifest.csv").exists(), "Combined manifest.csv must not exist")
        self.assertEqual(m.DEV_PATH.read_bytes(), m.to_csv(DEV_ROWS))
        expected = g._expected_hashes()
        self.assertEqual(expected["dev_manifest.csv"], hashlib.sha256(m.DEV_PATH.read_bytes()).hexdigest())
        if m.SEALED_PATH.exists():
            self.assertEqual(m.SEALED_PATH.read_bytes(), m.to_csv(SEALED_ROWS))
            hashes = g.verify_manifest_hashes()
            self.assertEqual(
                hashes[".sealed/anvilbench_sealed.csv"],
                hashlib.sha256(m.to_csv(SEALED_ROWS)).hexdigest(),
            )
        with tempfile.TemporaryDirectory() as tmp:
            fake_sealed = Path(tmp) / "anvilbench_sealed.csv"
            fake_sealed.write_bytes(b"tampered")
            orig = m.SEALED_PATH
            try:
                m.SEALED_PATH = fake_sealed
                with self.assertRaises(SystemExit):
                    m.write_outputs(unlock=False)
            finally:
                m.SEALED_PATH = orig

    def test_suites_registry_matches_equal_split(self):
        """suites.json sums to 1,000 cases per half and matches the 5 x 200 category totals."""
        reg = json.loads((m.HERE / "suites.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(s["cases_per_half"] for s in reg["suites"]), 1000)
        cat_totals = Counter()
        for s in reg["suites"]:
            for cat, count in s["category_allocation"].items():
                cat_totals[cat] += count
        self.assertEqual(cat_totals, PER_HALF_CATEGORIES)


class SealedGuardTests(unittest.TestCase):
    """Checks that training code can never touch sealed cases and eval access is strictly gated."""

    def test_load_dev_only(self):
        """load_dev_cases() returns only the 1,000 Dev cases and passes the training guard cleanly."""
        dev = g.load_dev_cases()
        self.assertEqual(len(dev), 1000)
        self.assertTrue(all(r["set"] == "anvilbench_dev" for r in dev))
        self.assertEqual(g.guard_training_records(dev), 1000)

    def test_guard_blocks_sealed_cases_and_ranges(self):
        """assert_not_sealed() and guard_training_records() crash on sealed IDs and layout ranges."""
        with self.assertRaises(g.SealedLeakError):
            g.assert_not_sealed(suite="libero", sub_suite="libero_object", task_id=0, layout=30)
        with self.assertRaises(g.SealedLeakError):
            g.assert_not_sealed(suite="libero", sub_suite="libero_10", task_id=1, layout=35)
        with self.assertRaises(g.SealedLeakError):
            g.assert_not_sealed(suite="libero_pro", sub_suite="libero_spatial", task_id=0, layout=2)
        with self.assertRaises(g.SealedLeakError):
            g.assert_not_sealed(case_id=SEALED_ROWS[0]["case_id"])
        with self.assertRaises(g.SealedLeakError):
            g.guard_training_records([DEV_ROWS[0], SEALED_ROWS[0]])
        # Normal Dev cases are allowed
        g.assert_not_sealed(suite="libero", sub_suite="libero_object", task_id=0, layout=4)
        g.assert_not_sealed(suite="libero_pro", sub_suite="libero_spatial", task_id=0, layout=0)

    def test_open_sealed_strictly_eval_only(self):
        """Opening sealed cases refuses training, data dumping, or missing opt-in, and logs valid evals."""
        prev = os.environ.get(g.SEALED_ENV_VAR)
        try:
            os.environ.pop(g.SEALED_ENV_VAR, None)
            with self.assertRaises(g.SealedLeakError):
                g.open_sealed_for_eval(milestone_name="m1", confirm_test_only=True)

            os.environ[g.SEALED_ENV_VAR] = "1"
            with self.assertRaises(g.SealedLeakError):
                g.open_sealed_for_eval(milestone_name="m1", confirm_test_only=True, training_mode=True)
            with self.assertRaises(g.SealedLeakError):
                g.open_sealed_for_eval(milestone_name="m1", confirm_test_only=True, save_training_data=True)
            with self.assertRaises(g.SealedLeakError):
                g.open_sealed_for_eval(milestone_name="m1", confirm_test_only=False)
            with self.assertRaises(g.SealedLeakError):
                g.open_sealed_for_eval(milestone_name="", confirm_test_only=True)

            if g.SEALED_PATH.exists():
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_log = Path(tmp) / "SCORING_LOG.md"
                    rows = g.open_sealed_for_eval(
                        milestone_name="test-dryrun",
                        confirm_test_only=True,
                        log_path=tmp_log,
                    )
                    self.assertEqual(len(rows), 1000)
                    self.assertIn("test-dryrun", tmp_log.read_text(encoding="utf-8"))
        finally:
            if prev is None:
                os.environ.pop(g.SEALED_ENV_VAR, None)
            else:
                os.environ[g.SEALED_ENV_VAR] = prev


if __name__ == "__main__":
    unittest.main()
