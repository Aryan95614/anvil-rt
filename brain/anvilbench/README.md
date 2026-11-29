# AnvilBench Suite

**AnvilBench Suite** is a 2,000-case simulation benchmark for evaluating edge Vision-Language-Action (VLA) models head-to-head against full-size frontier baselines without cherry-picking or data leakage.

## Structure (2,000 cases = 1,000 Dev + 1,000 Sealed)

- **AnvilBench-Dev** (`dev_manifest.csv`, 1,000 cases): open development half for debugging, distillation, fine-tuning, and add-on iteration.
- **AnvilBench** (`.sealed/anvilbench_sealed.csv`, 1,000 cases): **sealed, test-only exam**. Never trained, distilled, or threshold-tuned on. Showing Dev and Sealed side by side proves whether gains generalize.
- **Real-robot companion card** (separate): physical hardware tasks are scored on their own blind/paired card outside sim.

## Equal 5-Way PI-Style Capability Split (200 cases per category per half)

Every bar holds **200 cases** (~6-point luck band per bar; ~3 points across the full 1,000 sealed cases), drawn from **7 public benchmarks**:

| Category (200 Dev / 200 Sealed) | Suites inside it (per half) | What it tests |
| :--- | :--- | :--- |
| **Core & Long Jobs** (`core_and_long`) | Plain LIBERO (200) | Known tabletop chores + multi-step jobs (regression floor) |
| **New Scenes & Visuals** (`new_scenes_and_visuals`) | RoboCasa365 (100) + LIBERO-PRO object (50) + LIBERO-Plus visual (50) | Unseen kitchens, new objects, lighting, camera, sensor noise |
| **Instruction Following** (`instruction_following`) | VLABench (100) + LIBERO-PRO wording (50) + LIBERO-Plus language (50) | Reworded and reasoning-heavy instructions |
| **Moved Objects & New Tasks** (`moved_objects_and_new_tasks`) | LIBERO-Plus layout & pose (100) + LIBERO-PRO position (50) + LIBERO-PRO task (50) | Shifted objects, new start poses, unseen goals |
| **Cross-Robot & Whole-Home** (`cross_robot_and_whole_home`) | RoboTwin 2.0 (100) + BEHAVIOR-1K (100) | Two-arm manipulation + whole-home tasks on other robots |

Every run is also grouped into Physical Intelligence's plain **chore view** (Coffee & cooking, Bagging groceries, Table setting & bussing, Putting things away).

## Anti-Leakage Seal (Test Only, Never Train)

1. **Physical file split:** Normal scripts only see `dev_manifest.csv`. Sealed cases live in hidden read-only `.sealed/anvilbench_sealed.csv` verified by `manifest.sha256`.
2. **Code guard (`sealed_guard.py`):** `assert_not_sealed()` and `guard_training_records()` crash immediately if any training or dev pipeline touches a sealed case ID or reserved layout range.
3. **Gated milestone eval:** `open_sealed_for_eval()` refuses `training_mode=True`, refuses `save_training_data=True`, requires `confirm_test_only=True` + `ANVILBENCH_ALLOW_SEALED_EVAL=1`, verifies SHA-256 integrity, and logs every access to `SCORING_LOG.md`.

## Mandatory Metrics (`schema.py` + `scorer.py` + `telemetry.py`)

Every episode writes one validated JSONL line (offline scoring; `< 0.1 ms` runtime overhead via background `tegrastats`). Missing or NaN required fields fail validation:

- **Skill & Coverage:** Pass rate (accuracy) with 95% Wilson CI, coverage % (completed / expected; crashes & skips exposed), partial task progress, steps to success, worst category & worst task, failure buckets (`timeout`, `wrong_object`, `grasp_slip`, `crash`, `other`).
- **Paired Head-to-Head vs Stock:** Both-pass / only-ours / only-stock / both-fail, exact two-sided McNemar p-value, point delta with 95% CI, plus **action deviation vs stock** (mean L1 & max degrees on identical frames).
- **Add-On / Watchdog Detectors:** Full **TP / FP / TN / FN** matrix, **Precision**, **Recall**, **F1**, **false alarms per 100 passes** (strict `<= 5.0` bar), exact **ROC-AUC**, and exact **PR-AUC**.
- **Speed & Edge Hardware:** `p50` / `p95` / `p99` chunk latency, **successes per robot-hour** (PI throughput), peak RAM + 8 GB Jetson fit check, peak swap, GPU `error 12` count, mean power (W), **energy per success (Wh)**, peak temp (°C), thermal-throttle count.
- **Generalization Gaps:** **Overfitting gap** (`Sealed - Dev`) and **Shift gap** (`Shifted - Core`).

## Storage & Verification

- **In git (`< 1 MB`):** `dev_manifest.csv`, `manifest.sha256` (locking both `dev_manifest.csv` and the private `.sealed/anvilbench_sealed.csv`), `suites.json`, code, tests, and tiny `summary.json` scorecards.
- **Outside git (`~/.cache/brain/anvilbench/` & `.sealed/`):** the sealed test split (`.sealed/anvilbench_sealed.csv`), heavy benchmark worlds, weights, MP4 videos, and Dev training datasets (blocked by `.gitignore`).

Run the full verification suite or a dry-run Dev report anytime:

```bash
make -C brain/anvilbench test
python3 brain/anvilbench/runner_libero.py --split dev --mode fast --limit 10 --dry-run
```
