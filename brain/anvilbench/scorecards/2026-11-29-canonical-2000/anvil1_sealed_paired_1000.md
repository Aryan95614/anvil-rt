# AnvilBench Scorecard (`anvilbench_sealed`)

## Headline
- **Pass Rate (Accuracy):** 57.34% (95% Wilson: 54.25–60.38%) on 994 completed cases
- **Coverage:** 994/1000 (99.4%; crashed 6, skipped 0)
- **Speed & Throughput:** p50 370.29 ms | p95 1150.33 ms | p99 7287.77 ms | **88.18 successes/hr**
- **Edge Hardware:** peak RAM 36800.51 MiB (8 GB fit: False) | power 5.042 W | energy/success 0.0514 Wh | peak 58.97 C | GPU err12: 42205
- **Action Fidelity vs Stock:** status `not_paired` | mean L1 None deg | max None deg
- **Gaps:** shift gap -47.77 pp | overfitting gap (Sealed - Dev) -3.24 pp

## Equal 5-Way PI Capability Categories
| Category | Completed | Pass % | 95% CI | Progress % | Succ/hr | p99 ms |
|---|---:|---:|---|---:|---:|---:|
| `core_and_long` | 200/200 | 95.5 | 91.67–97.61 | 95.5 | 219.03 | 1505.51 |
| `new_scenes_and_visuals` | 200/200 | 50.0 | 43.14–56.86 | 50.0 | 82.64 | 2038.61 |
| `instruction_following` | 197/200 | 55.33 | 48.35–62.1 | 66.5 | 109.6 | 1795.01 |
| `moved_objects_and_new_tasks` | 199/200 | 50.25 | 43.37–57.13 | 50.25 | 83.41 | 2152.53 |
| `cross_robot_and_whole_home` | 198/200 | 35.35 | 29.03–42.23 | 35.35 | 31.99 | 26798.37 |

## Add-On / Watchdog Confusion Matrix
- Detector disabled on this run.

## Paired vs Stock
- n=942 | both 491 | only ours 39 | only stock 48 | neither 364 | delta -0.96 pp (95% CI -2.9..0.98) | McNemar p=0.391191 | TOST ±2 pp p=0.145603
