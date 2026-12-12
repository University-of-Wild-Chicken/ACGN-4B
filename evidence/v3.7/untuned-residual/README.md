# Untuned control on the v3.7 CPU residual

How much do the trained v3.7 adapters add under the same retrieval, blocking, frontier and symbolic search?

Each arm used 5,192 neural draws and 15,576 symbolic slots per seed. The human denominator is 217. All counts below require independent replay on the original endpoints.

## Results by seed

| Seed | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7494 | Untuned | 57.67% | 37.91% | 308 | 78 | 35 | 45 | 65 | 13 | 2,128.5 | 32,418.0 | 1,954.2 |
| 7494 | Standard RLOO | 63.08% | 37.86% | 281 | 70 | 30 | 43 | 58 | 11 | 2,552.9 | 32,095.0 | 2,367.9 |
| 7494 | Escape RLOO | 63.79% | 36.44% | 308 | 79 | 32 | 41 | 47 | 10 | 2,389.5 | 34,264.0 | 2,215.9 |
| 7495 | Untuned | 57.36% | 38.48% | 222 | 53 | 27 | 35 | 39 | 10 | 2,036.6 | 29,636.0 | 1,888.0 |
| 7495 | Standard RLOO | 63.71% | 38.21% | 298 | 74 | 34 | 49 | 57 | 9 | 2,340.8 | 32,124.0 | 2,161.1 |
| 7495 | Escape RLOO | 63.77% | 36.51% | 269 | 64 | 32 | 38 | 54 | 11 | 2,312.9 | 32,057.0 | 2,152.2 |
| 7496 | Untuned | 58.19% | 37.04% | 293 | 66 | 35 | 46 | 41 | 10 | 2,044.9 | 32,055.0 | 1,894.4 |
| 7496 | Standard RLOO | 64.16% | 38.88% | 274 | 65 | 27 | 39 | 64 | 10 | 2,339.9 | 32,384.0 | 2,182.0 |
| 7496 | Escape RLOO | 64.39% | 37.42% | 297 | 66 | 28 | 41 | 53 | 8 | 2,330.7 | 33,640.0 | 2,175.4 |

## Archive seeds 7494–7496

| Mean | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 seeds | Untuned | 57.74% | 37.81% | 274.3 | 65.7 | 32.3 | 42.0 | 48.3 | 11.0 | 2,070.0 | 31,369.7 | 1,912.2 |
| 3 seeds | Standard RLOO | 63.65% | 38.32% | 284.3 | 69.7 | 30.3 | 43.7 | 59.7 | 10.0 | 2,411.2 | 32,201.0 | 2,237.0 |
| 3 seeds | Escape RLOO | 63.98% | 36.79% | 291.3 | 69.7 | 30.7 | 40.0 | 51.3 | 9.7 | 2,344.4 | 33,320.3 | 2,181.2 |

The table reports the first arm minus the second. Brackets give paired parent-cluster 95% intervals.

| Comparison | Human reached | Human pivots | Filtered pairs | Surviving pairs | All pivots | Wall s | SAT calls | CUDA s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard RLOO minus Untuned | -2.0 [-8.7, +4.3] | +1.7 [-8.7, +11.7] | +11.3 [-11.7, +36.3] | +10.0 [-42.7, +63.7] | +4.0 [-8.3, +16.7] | +341.2 [+316.8, +368.2] | +831.3 [-1,556.1, +3,169.0] | +324.8 [+308.6, +341.0] |
| Escape RLOO minus Untuned | -1.7 [-7.7, +4.3] | -2.0 [-11.0, +7.0] | +3.0 [-18.7, +26.7] | +17.0 [-31.0, +65.3] | +4.0 [-7.7, +16.0] | +274.4 [+256.3, +293.1] | +1,950.7 [-326.4, +4,130.3] | +269.0 [+254.4, +283.6] |

## Counting and uncertainty

The unit is a distinct normalized candidate on its original input in a single run. A human input counts once if any candidate survives. A pivot is a first promotion directly from the model. Typed repeats are normalized keys already evaluated for the input, including CPU history. Token blocking can still allow a new spelling of an old key.

All credited spellings require native CanDis v3.7 disagreement, nonteacher status, SAT4J equivalence and nonconstancy at scopes 3–5. Cardinality on either endpoint triggers 8/3, 8/4 and 16/4. A counterexample vetoes that normalized key across arms. Inconclusive keys receive no credit. Descendants are checked directly against the original source.

The filtered column requires a Z3 proof in the supported fragment and no added artifact on that arm’s first spelling. It counts pairs. A long chain can contribute many pairs and does not imply independent general laws. See the [formal catalog](../escape-families/).

The bootstrap resamples eligible human parents 10,000 times, keeping their variants, arms and seeds together. Each interval is pointwise, conditional on the fixed checkpoints and seeds. It does not estimate training-run variation. Resource intervals use per-slot charges with fixed startup divided equally over inputs. Wall and CUDA totals include model startup. The search ledger excludes the shared CPU screen, offline verification and any training.

Independent replay recorded 0 timeout recoveries. See [incidents](audit/incidents.json), [all estimates](audit/summary.json), [cumulative discovery events](audit/resource-curves.jsonl.gz) and [registration](design.json).

## Reproduction

Use the [next-round runner](../../../scripts/v37_next_round.sh) with the pinned model snapshot. Run the following from the repository root with the registered dependencies for a recount without GPU draws.

```sh
PYTHONPATH=.:scripts python scripts/v37_next_compare.py "$PWD/evidence/v3.7/untuned-residual"
```
