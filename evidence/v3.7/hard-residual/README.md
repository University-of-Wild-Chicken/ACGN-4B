# Hard-residual learning on v3.7

Do hard training inputs and rejection-safe group credit improve search? Does audited multi-escape pretraining improve it further?

Each arm used 5,192 neural draws and 15,576 symbolic slots per seed. The human denominator is 217. All counts below require independent replay on the original endpoints.

## Results by seed

| Seed | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7494 | Untuned | 57.67% | 37.91% | 308 | 78 | 35 | 45 | 65 | 13 | 2,128.5 | 32,418.0 | 1,954.2 |
| 7494 | Standard RLOO | 63.08% | 37.86% | 281 | 70 | 30 | 43 | 58 | 11 | 2,552.9 | 32,095.0 | 2,367.9 |
| 7494 | Hard A | 67.10% | 39.12% | 322 | 86 | 36 | 50 | 62 | 12 | 2,247.7 | 34,510.0 | 2,080.4 |
| 7494 | ReST + Hard B | 83.57% | 52.82% | 659 | 166 | 77 | 108 | 241 | 46 | 2,248.2 | 49,197.0 | 2,046.2 |
| 7495 | Untuned | 57.36% | 38.48% | 222 | 53 | 27 | 35 | 39 | 10 | 2,036.6 | 29,636.0 | 1,888.0 |
| 7495 | Standard RLOO | 63.71% | 38.21% | 298 | 74 | 34 | 49 | 57 | 9 | 2,340.8 | 32,124.0 | 2,161.1 |
| 7495 | Hard A | 68.39% | 39.26% | 342 | 82 | 41 | 56 | 83 | 17 | 2,249.5 | 35,590.0 | 2,071.0 |
| 7495 | ReST + Hard B | 84.42% | 52.20% | 614 | 170 | 75 | 118 | 271 | 47 | 2,199.6 | 45,410.0 | 2,007.8 |
| 7496 | Untuned | 58.19% | 37.04% | 293 | 66 | 35 | 46 | 41 | 10 | 2,044.9 | 32,055.0 | 1,894.4 |
| 7496 | Standard RLOO | 64.16% | 38.88% | 274 | 65 | 27 | 39 | 64 | 10 | 2,339.9 | 32,384.0 | 2,182.0 |
| 7496 | Hard A | 67.62% | 40.07% | 328 | 77 | 37 | 52 | 69 | 12 | 2,243.1 | 35,505.0 | 2,074.5 |
| 7496 | ReST + Hard B | 83.67% | 53.13% | 548 | 150 | 73 | 97 | 238 | 48 | 2,201.3 | 44,666.0 | 2,004.8 |
| 7497 | Untuned | 57.61% | 37.21% | 281 | 73 | 34 | 42 | 52 | 12 | 2,016.0 | 31,681.0 | 1,854.5 |
| 7497 | Standard RLOO | 64.14% | 38.05% | 338 | 89 | 34 | 65 | 67 | 10 | 2,302.3 | 33,909.0 | 2,139.2 |
| 7497 | Hard A | 68.74% | 39.06% | 358 | 81 | 38 | 48 | 46 | 13 | 2,237.4 | 36,814.0 | 2,055.5 |
| 7497 | ReST + Hard B | 83.67% | 53.78% | 696 | 185 | 84 | 129 | 247 | 50 | 2,227.0 | 46,177.0 | 2,016.5 |
| 7498 | Untuned | 57.53% | 38.97% | 254 | 60 | 28 | 35 | 30 | 8 | 2,132.4 | 29,935.0 | 1,966.9 |
| 7498 | Standard RLOO | 63.60% | 37.37% | 284 | 75 | 26 | 42 | 55 | 9 | 2,280.9 | 31,280.0 | 2,127.7 |
| 7498 | Hard A | 67.66% | 40.56% | 312 | 77 | 32 | 47 | 92 | 12 | 2,348.2 | 34,809.0 | 2,058.6 |
| 7498 | ReST + Hard B | 83.96% | 53.45% | 633 | 188 | 69 | 115 | 351 | 51 | 2,233.8 | 48,914.0 | 2,024.4 |
| 7499 | Untuned | 57.99% | 38.19% | 334 | 67 | 26 | 33 | 67 | 7 | 2,137.9 | 34,950.0 | 1,956.0 |
| 7499 | Standard RLOO | 63.42% | 37.93% | 260 | 67 | 30 | 43 | 64 | 12 | 2,504.2 | 31,743.0 | 2,309.4 |
| 7499 | Hard A | 68.84% | 40.35% | 290 | 65 | 26 | 34 | 76 | 11 | 2,419.3 | 36,712.0 | 2,232.0 |
| 7499 | ReST + Hard B | 83.59% | 53.62% | 581 | 147 | 68 | 93 | 294 | 47 | 2,477.1 | 46,521.0 | 2,240.4 |

## Archive seeds 7494–7496

| Mean | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 seeds | Untuned | 57.74% | 37.81% | 274.3 | 65.7 | 32.3 | 42.0 | 48.3 | 11.0 | 2,070.0 | 31,369.7 | 1,912.2 |
| 3 seeds | Standard RLOO | 63.65% | 38.32% | 284.3 | 69.7 | 30.3 | 43.7 | 59.7 | 10.0 | 2,411.2 | 32,201.0 | 2,237.0 |
| 3 seeds | Hard A | 67.71% | 39.48% | 330.7 | 81.7 | 38.0 | 52.7 | 71.3 | 13.7 | 2,246.8 | 35,201.7 | 2,075.3 |
| 3 seeds | ReST + Hard B | 83.89% | 52.72% | 607.0 | 162.0 | 75.0 | 107.7 | 250.0 | 47.0 | 2,216.4 | 46,424.3 | 2,019.6 |

The table reports the first arm minus the second. Brackets give paired parent-cluster 95% intervals.

| Comparison | Human reached | Human pivots | Filtered pairs | Surviving pairs | All pivots | Wall s | SAT calls | CUDA s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard A minus Untuned | +5.7 [+0.0, +11.0] | +10.7 [+1.7, +19.7] | +23.0 [+5.0, +42.7] | +56.3 [+14.7, +99.0] | +16.0 [+6.0, +26.7] | +176.8 [+163.7, +190.7] | +3,832.0 [+1,896.0, +5,802.3] | +163.1 [+153.0, +174.0] |
| Hard A minus Standard RLOO | +7.7 [+1.7, +14.0] | +9.0 [-0.7, +19.0] | +11.7 [-11.7, +35.3] | +46.3 [-6.7, +101.0] | +12.0 [-0.3, +24.7] | -164.4 [-187.1, -144.1] | +3,000.7 [+544.3, +5,543.1] | -161.7 [-171.9, -151.1] |
| ReST + Hard B minus Untuned | +42.7 [+33.0, +52.3] | +65.7 [+50.0, +81.3] | +201.7 [+156.3, +250.0] | +332.7 [+239.7, +428.7] | +96.3 [+74.0, +119.0] | +146.4 [+123.8, +169.2] | +15,054.7 [+10,715.8, +19,449.4] | +107.4 [+94.9, +120.9] |
| ReST + Hard B minus Standard RLOO | +44.7 [+34.7, +54.7] | +64.0 [+46.7, +81.0] | +190.3 [+141.0, +241.0] | +322.7 [+225.7, +421.3] | +92.3 [+69.3, +116.0] | -194.8 [-222.3, -168.2] | +14,223.3 [+9,736.9, +18,763.8] | -217.4 [-233.1, -201.8] |
| ReST + Hard B minus Hard A | +37.0 [+26.7, +47.3] | +55.0 [+37.7, +72.0] | +178.7 [+132.3, +228.3] | +276.3 [+181.7, +371.3] | +80.3 [+57.0, +104.0] | -30.4 [-52.9, -8.2] | +11,222.7 [+6,994.3, +15,463.7] | -55.7 [-65.2, -46.1] |

## Fresh seeds 7497–7499

| Mean | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 seeds | Untuned | 57.71% | 38.12% | 289.7 | 66.7 | 29.3 | 36.7 | 49.7 | 9.0 | 2,095.4 | 32,188.7 | 1,925.8 |
| 3 seeds | Standard RLOO | 63.72% | 37.78% | 294.0 | 77.0 | 30.0 | 50.0 | 62.0 | 10.3 | 2,362.4 | 32,310.7 | 2,192.1 |
| 3 seeds | Hard A | 68.41% | 39.99% | 320.0 | 74.3 | 32.0 | 43.0 | 71.3 | 12.0 | 2,335.0 | 36,111.7 | 2,115.4 |
| 3 seeds | ReST + Hard B | 83.74% | 53.62% | 636.7 | 173.3 | 73.7 | 112.3 | 297.3 | 49.3 | 2,312.7 | 47,204.0 | 2,093.8 |

The table reports the first arm minus the second. Brackets give paired parent-cluster 95% intervals.

| Comparison | Human reached | Human pivots | Filtered pairs | Surviving pairs | All pivots | Wall s | SAT calls | CUDA s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard A minus Untuned | +2.7 [-2.3, +7.7] | +6.3 [-2.0, +15.3] | +21.7 [-3.0, +47.3] | +30.3 [-17.3, +80.0] | +7.7 [-3.0, +18.7] | +239.6 [+186.4, +331.2] | +3,923.0 [+1,695.6, +6,273.5] | +189.6 [+178.6, +200.8] |
| Hard A minus Standard RLOO | +2.0 [-4.7, +8.7] | -7.0 [-19.7, +5.3] | +9.3 [-20.7, +39.0] | +26.0 [-36.0, +91.0] | -2.7 [-18.0, +12.0] | -27.5 [-78.9, +61.9] | +3,801.0 [+996.6, +6,869.0] | -76.7 [-87.5, -66.2] |
| ReST + Hard B minus Untuned | +44.3 [+34.0, +55.0] | +75.7 [+59.7, +91.7] | +247.7 [+196.0, +304.3] | +347.0 [+251.7, +445.0] | +106.7 [+84.0, +130.3] | +217.2 [+189.6, +246.8] | +15,015.3 [+10,460.0, +19,564.8] | +168.0 [+154.8, +181.6] |
| ReST + Hard B minus Standard RLOO | +43.7 [+32.7, +54.7] | +62.3 [+43.7, +80.3] | +235.3 [+183.0, +291.7] | +342.7 [+252.0, +438.7] | +96.3 [+71.7, +121.0] | -49.8 [-74.3, -23.5] | +14,893.3 [+10,891.5, +19,101.3] | -98.4 [-112.8, -83.6] |
| ReST + Hard B minus Hard A | +41.7 [+30.3, +53.0] | +69.3 [+51.3, +87.3] | +226.0 [+174.3, +280.3] | +316.7 [+217.0, +418.0] | +99.0 [+75.0, +124.0] | -22.3 [-119.8, +38.4] | +11,092.3 [+6,377.0, +15,719.0] | -21.6 [-32.9, -10.6] |

## Combined seeds 7494–7499

| Mean | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 seeds | Untuned | 57.72% | 37.97% | 282.0 | 66.2 | 30.8 | 39.3 | 49.0 | 10.0 | 2,082.7 | 31,779.2 | 1,919.0 |
| 6 seeds | Standard RLOO | 63.68% | 38.05% | 289.2 | 73.3 | 30.2 | 46.8 | 60.8 | 10.2 | 2,386.8 | 32,255.8 | 2,214.6 |
| 6 seeds | Hard A | 68.06% | 39.74% | 325.3 | 78.0 | 35.0 | 47.8 | 71.3 | 12.8 | 2,290.9 | 35,656.7 | 2,095.3 |
| 6 seeds | ReST + Hard B | 83.81% | 53.17% | 621.8 | 167.7 | 74.3 | 110.0 | 273.7 | 48.2 | 2,264.5 | 46,814.2 | 2,056.7 |

The table reports the first arm minus the second. Brackets give paired parent-cluster 95% intervals.

| Comparison | Human reached | Human pivots | Filtered pairs | Surviving pairs | All pivots | Wall s | SAT calls | CUDA s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard A minus Untuned | +4.2 [+0.3, +8.0] | +8.5 [+2.0, +15.2] | +22.3 [+8.0, +37.5] | +43.3 [+12.8, +74.8] | +11.8 [+4.3, +19.7] | +208.2 [+178.1, +256.9] | +3,877.5 [+2,389.2, +5,390.7] | +176.3 [+166.7, +186.3] |
| Hard A minus Standard RLOO | +4.8 [+0.0, +9.8] | +1.0 [-7.2, +9.5] | +10.5 [-8.0, +28.8] | +36.2 [-8.2, +81.7] | +4.7 [-5.7, +15.0] | -95.9 [-126.5, -48.5] | +3,400.8 [+1,291.9, +5,625.3] | -119.2 [-128.7, -109.9] |
| ReST + Hard B minus Untuned | +43.5 [+34.8, +51.8] | +70.7 [+58.2, +83.3] | +224.7 [+186.2, +265.7] | +339.8 [+258.8, +421.8] | +101.5 [+82.7, +120.8] | +181.8 [+159.5, +204.9] | +15,035.0 [+11,227.8, +18,872.6] | +137.7 [+125.7, +150.3] |
| ReST + Hard B minus Standard RLOO | +44.2 [+35.2, +53.0] | +63.2 [+48.5, +77.7] | +212.8 [+173.5, +255.2] | +332.7 [+253.2, +414.8] | +94.3 [+74.5, +114.8] | -122.3 [-144.1, -100.5] | +14,558.3 [+10,829.9, +18,322.5] | -157.9 [-172.0, -143.8] |
| ReST + Hard B minus Hard A | +39.3 [+29.8, +48.3] | +62.2 [+47.8, +76.3] | +202.3 [+162.2, +244.7] | +296.5 [+215.0, +378.7] | +89.7 [+69.7, +110.2] | -26.4 [-78.9, +10.0] | +11,157.5 [+7,339.1, +14,994.9] | -38.7 [-48.2, -29.2] |

## Counting and uncertainty

The unit is a distinct normalized candidate on its original input in a single run. A human input counts once if any candidate survives. A pivot is a first promotion directly from the model. Typed repeats are normalized keys already evaluated for the input, including CPU history. Token blocking can still allow a new spelling of an old key.

All credited spellings require native CanDis v3.7 disagreement, nonteacher status, SAT4J equivalence and nonconstancy at scopes 3–5. Cardinality on either endpoint triggers 8/3, 8/4 and 16/4. A counterexample vetoes that normalized key across arms. Inconclusive keys receive no credit. Descendants are checked directly against the original source.

The filtered column requires a Z3 proof in the supported fragment and no added artifact on that arm’s first spelling. It counts pairs. A long chain can contribute many pairs and does not imply independent general laws. See the [formal catalog](../escape-families/).

The bootstrap resamples eligible human parents 10,000 times, keeping their variants, arms and seeds together. Each interval is pointwise, conditional on the fixed checkpoints and seeds. It does not estimate training-run variation. Resource intervals use per-slot charges with fixed startup divided equally over inputs. Wall and CUDA totals include model startup. The search ledger excludes the shared CPU screen, offline verification and any training.

Independent replay recorded 1 timeout recoveries. See [incidents](audit/incidents.json), [all estimates](audit/summary.json), [cumulative discovery events](audit/resource-curves.jsonl.gz) and [registration](design.json).

## Reproduction

Use the [next-round runner](../../../scripts/v37_next_round.sh) with the pinned model snapshot. Run the following from the repository root with the registered dependencies for a recount without GPU draws.

```sh
PYTHONPATH=.:scripts python scripts/v37_next_compare.py "$PWD/evidence/v3.7/hard-residual"
```

## Training costs

| Arm | Updates | Prefit updates | Clamped advantages | Zero-gradient groups | Wall s | SAT calls | CUDA s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard A | 706 | 0 | 2943 | 0 | 6775.4 | 22615 | 6557.7 |
| ReST + Hard B | 706 | 2732 | 2445 | 0 | 18260.5 | 17745 | 17773.9 |

## Training signals

This post hoc breakdown counts independently replayed, nontrivial training pairs. Demo overlap compares normalized keys under the same training input. It does not test generalization. Arm A saw no demonstrations. Both arms saw the same BM25 examples in RLVR.

| Arm | Nontrivial credited pairs | Among B demonstrations | Other | Unaccepted with positive raw advantage | After clamping |
|---|---:|---:|---:|---:|---:|
| Hard A | 20 | 0 | 20 | 2716 | 0 |
| ReST + Hard B | 163 | 55 | 108 | 2189 | 0 |

Of the 706 RLVR inputs, 598 also had demonstrations for Arm B. A rewrite beyond the shown keys can still instantiate a demonstrated template. See the [expert archive](../hard-experts/) and [training replay](training-audit/summary.json).

## Interrupted attempt

The first attempt at Hard B on 7499 stopped after a canonicalization error led to an unsupported higher-order SAT query. The solver returned no SAT verdict. The full arm was restarted at the same seed, with only that exact fallback classified as typed but unsupported. The slot was charged, with no promotion or replacement draw.

All 19,643 saved slots, including 4,913 neural draws, matched on replay. The tables charge the complete rerun. They exclude the discarded partial attempt. See the [incident and deletion ledger](recovery/incident.json), [matched prefix and unsupported output](recovery/replay.json) and [recovery wrapper](../../../scripts/v37_higher_order_recovery.py).
