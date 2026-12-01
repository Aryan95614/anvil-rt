# AnvilBench Scorecard (`anvilbench_dev`)

## Headline
- **Pass Rate (Accuracy):** 60.58% (95% Wilson: 57.51–63.57%) on 997 completed cases
- **Coverage:** 997/1000 (99.7%; crashed 3, skipped 0)
- **Speed & Throughput:** p50 371.42 ms | p95 1058.53 ms | p99 2826.37 ms | **95.65 successes/hr**
- **Edge Hardware:** peak RAM 35239.8 MiB (8 GB fit: False) | power 5.023 W | energy/success 0.0479 Wh | peak 58.44 C | GPU err12: 80662
- **Action Fidelity vs Stock:** status `not_paired` | mean L1 None deg | max None deg
- **Gaps:** shift gap -44.31 pp | overfitting gap (Sealed - Dev) None pp

## Equal 5-Way PI Capability Categories
| Category | Completed | Pass % | 95% CI | Progress % | Succ/hr | p99 ms |
|---|---:|---:|---|---:|---:|---:|
| `core_and_long` | 200/200 | 96.0 | 92.31–97.96 | 96.0 | 246.98 | 1454.29 |
| `new_scenes_and_visuals` | 200/200 | 56.5 | 49.57–63.18 | 56.5 | 93.14 | 1826.85 |
| `instruction_following` | 199/200 | 56.28 | 49.34–62.99 | 65.08 | 110.83 | 1726.86 |
| `moved_objects_and_new_tasks` | 200/200 | 54.5 | 47.58–61.25 | 54.5 | 91.32 | 2004.35 |
| `cross_robot_and_whole_home` | 198/200 | 39.39 | 32.85–46.34 | 39.39 | 36.8 | 23124.48 |

## Add-On / Watchdog Confusion Matrix
- Detector disabled on this run.

## Paired vs Stock
- n=994 | both 553 | only ours 49 | only stock 41 | neither 351 | delta +0.80 pp (95% CI -1.07..2.67) | McNemar p=0.460792 | TOST ±2 pp p=0.105156
