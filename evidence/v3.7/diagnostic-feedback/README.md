# Verifier feedback on previously unreached human predicates



Each arm used 1,854 neural draws and 5,562 symbolic slots per seed. The human denominator is 146. All counts below require independent replay on the original endpoints.

## Results by seed

| Seed | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7497 | No diagnostics | 58.90% | 33.42% | 51 | 12 | 10 | 12 | 13 | 3 | 705.8 | 9,258.0 | 650.3 |
| 7497 | Verifier feedback | 56.09% | 29.23% | 96 | 24 | 21 | 24 | 68 | 13 | 757.4 | 11,253.0 | 678.5 |
| 7498 | No diagnostics | 59.44% | 36.03% | 46 | 9 | 7 | 9 | 6 | 2 | 681.2 | 8,740.0 | 637.0 |
| 7498 | Verifier feedback | 58.25% | 29.26% | 81 | 16 | 14 | 16 | 29 | 7 | 714.0 | 11,521.0 | 656.7 |
| 7499 | No diagnostics | 56.80% | 34.28% | 12 | 2 | 2 | 2 | 8 | 1 | 687.3 | 7,886.0 | 648.0 |
| 7499 | Verifier feedback | 58.09% | 28.69% | 45 | 9 | 8 | 9 | 24 | 4 | 719.5 | 9,747.0 | 669.2 |

## Fresh seeds 7497–7499

| Mean | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 seeds | No diagnostics | 58.38% | 34.58% | 36.3 | 7.7 | 6.3 | 7.7 | 9.0 | 2.0 | 691.4 | 8,628.0 | 645.1 |
| 3 seeds | Verifier feedback | 57.48% | 29.06% | 74.0 | 16.3 | 14.3 | 16.3 | 40.3 | 8.0 | 730.3 | 10,840.3 | 668.1 |

The table reports the first arm minus the second. Brackets give paired parent-cluster 95% intervals.

| Comparison | Human reached | Human pivots | Filtered pairs | Surviving pairs | All pivots | Wall s | SAT calls | CUDA s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Verifier feedback minus No diagnostics | +8.0 [+3.3, +12.7] | +8.7 [+3.0, +14.3] | +31.3 [+11.0, +53.0] | +37.7 [+8.3, +68.0] | +8.7 [+3.0, +14.3] | +38.9 [+26.3, +55.4] | +2,212.3 [+737.0, +3,672.7] | +23.0 [+17.1, +29.1] |

## Counting and uncertainty

The unit is a distinct normalized candidate on its original input in a single run. A human input counts once if any candidate survives. A pivot is a first promotion directly from the model. Typed repeats are normalized keys already evaluated for the input, including CPU history. Token blocking can still allow a new spelling of an old key.

All credited spellings require native CanDis v3.7 disagreement, nonteacher status, SAT4J equivalence and nonconstancy at scopes 3–5. Cardinality on either endpoint triggers 8/3, 8/4 and 16/4. A counterexample vetoes that normalized key across arms. Inconclusive keys receive no credit. Descendants are checked directly against the original source.

The filtered column requires a Z3 proof in the supported fragment and no added artifact on that arm’s first spelling. It counts pairs. A long chain can contribute many pairs and does not imply independent general laws. See the [formal catalog](../escape-families/).

The bootstrap resamples eligible human parents 10,000 times, keeping their variants, arms and seeds together. Each interval is pointwise, conditional on the fixed checkpoints and seeds. It does not estimate training-run variation. Resource intervals use per-slot charges with fixed startup divided equally over inputs. Wall and CUDA totals include model startup. The search ledger excludes the shared CPU screen, offline verification and any training.

Independent replay recorded 0 timeout recoveries. See [incidents](audit/incidents.json), [all estimates](audit/summary.json), [cumulative discovery events](audit/resource-curves.jsonl.gz) and [registration](design.json).

## Reproduction

Use the [next-round runner](../../../scripts/v37_next_round.sh) with the pinned model snapshot. Run the following from the repository root with the registered dependencies for a recount without GPU draws.

```sh
PYTHONPATH=.:scripts python scripts/v37_next_compare.py "$PWD/evidence/v3.7/diagnostic-feedback"
```

## Historical difficulty

The cohorts were fixed by the twelve archived searches. These overlapping indicators describe observed failures. They cannot establish that an input has no further equivalences.

| Measure | Unreached (146) | Reached (71) |
|---|---:|---:|
| Mean source tokens | 22.45 | 19.58 |
| Mean nodes | 10.54 | 9.37 |
| Mean joins | 0.77 | 0.41 |
| Mean closures | 0.07 | 0.04 |
| Mean binders | 0.86 | 0.83 |
| Mean top bm25 | 84.60 | 85.67 |
| Mean shared trigrams | 4.62 | 5.11 |
| Mean distinct accepted keys | 1.12 | 4.86 |
| Mean collapsed keys | 1.03 | 1.42 |
| Prior draw share, typed | 58.18% | 70.66% |
| Prior draw share, horizon | 6.41% | 2.83% |
| Prior draw share, sat counterexamples | 39.41% | 44.57% |
| Inputs, source over decode horizon | 0 | 0 |
| Inputs, multiple joins | 23 | 2 |
| Inputs, closure | 7 | 3 |
| Inputs, multiple binders | 36 | 15 |
| Inputs, no bm25 neighbor | 0 | 0 |
| Inputs, no shared source trigram | 2 | 0 |
| Inputs, all observed keys collapsed | 28 | 0 |

A cap hit records generation without EOS. A long source can still have a short rewrite. The collapse flag requires at least three accepted nonteacher keys, all observed as recognized by CanDis.

## Paired follow-up

| Seed | Both | Control only | Feedback only | Neither | SAT tags | CanDis tags | Other tags |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7497 | 3 | 7 | 18 | 118 | 657 | 61 | 968 |
| 7498 | 0 | 7 | 14 | 125 | 663 | 91 | 937 |
| 7499 | 0 | 2 | 8 | 136 | 685 | 80 | 934 |

Each row compares two fresh searches on the historical misses. A control-only or feedback-only count is specific to a seed. Tags refer to displayed previous neural attempts. Repeated and malformed attempts get separate tags. See [input profiles](covariates/per-input.jsonl.gz) and [design](../../../docs/v37-diagnostic.md).
