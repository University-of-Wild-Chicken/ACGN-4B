# Full-menu residual search across three fresh seeds

Both all-sampled Qwen3.5-4B adapters received 5,192 neural draws and 15,576 mutation slots per seed on the same 406 predicates left by the CPU screen. Human coverage counts the 216 residual Alloy4Fun inputs with at least one surviving rewrite.

| Fresh seed | RLOO rewrites | Escape rewrites | Difference | RLOO human inputs | Escape human inputs | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7494 | 313 | 309 | -4 | 39 | 33 | -6 |
| 7495 | 292 | 264 | -28 | 36 | 33 | -3 |
| 7496 | 271 | 320 | +49 | 30 | 32 | +2 |
| Mean | 292.0 | 297.7 | +5.7 | 35.0 | 32.7 | -2.3 |

The previously observed seed 7493 yielded 302 versus 378 rewrites and reached 34 versus 38 human inputs in standard and escape RLOO, respectively. It is excluded from the fresh-seed means.

## How consistent was the difference?

| Outcome | Mean difference | Observed seed range | Escape wins / ties / losses | 95% parent interval |
| --- | ---: | ---: | ---: | ---: |
| Surviving rewrites | +5.7 | -28 to +49 | 1 / 0 / 2 | -36.7 to +46.7 |
| Human inputs reached | -2.3 | -6 to +2 | 1 / 0 / 2 | -6.7 to +2.3 |

Differences are escape minus standard RLOO. The intervals use 10,000 paired bootstrap samples of parents, holding the three search seeds and trained checkpoints fixed. The three seed differences show variation across search trajectories. All generated relatives stay with their parent. [Prespecified statistics](statistical-plan.md) · [Independent counts and intervals](statistics.json) · [Statistical report](statistical-results.md)

| Arm | Human inputs hit in at least one seed | In at least two seeds | In all three seeds |
| --- | ---: | ---: | ---: |
| RLOO | 63 | 26 | 16 |
| Escape | 57 | 26 | 15 |

## Verification, repeats and search cost

| Seed | Arm | Scope 3–5 pairs | Refuted | Surviving direct | Surviving mutation | Typed neural repeat rate | Continuation SAT calls | CUDA-stream seconds | Wall minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7494 | RLOO | 337 | 24 | 70 | 243 | 38.0% | 33,768 | 2365 | 42.3 |
| 7494 | Escape | 326 | 17 | 74 | 235 | 36.4% | 34,381 | 2135 | 38.6 |
| 7495 | RLOO | 294 | 2 | 68 | 224 | 37.3% | 30,902 | 2110 | 37.6 |
| 7495 | Escape | 285 | 21 | 65 | 199 | 36.0% | 31,224 | 2115 | 38.0 |
| 7496 | RLOO | 317 | 46 | 68 | 203 | 39.0% | 31,515 | 2244 | 40.1 |
| 7496 | Escape | 373 | 53 | 70 | 250 | 37.1% | 34,148 | 2330 | 41.6 |

Every credited spelling was replayed under the original declarations. A cardinality operator at either resolved endpoint triggers all three extra scope/bitwidth checks (8/3, 8/4, 16/4). Any witnessed counterexample removes the corresponding normalized pair in every fresh run. Cost covers the timed continuation. The frozen CPU handoff is shared. [Native checks, sensitivity and countermodels](audit/summary.json)

The larger-scope checks refuted 121 exact input–spelling pairs and cleared 1 at all three bounds. The refutations removed 100 distinct normalized rewrites across the fresh arms. The remaining 1,279 input–spelling pairs had no explicit cardinality operator and retain their scope 3–5 evidence.

## Discovery prefixes

Each cell gives mean surviving rewrites / mean human inputs reached across fresh seeds by the indicated continuation slot per input. The full allocation is 48 or 52 slots per input. [Exact per-seed counts](prefixes.json)

| Arm | @1 | @4 | @8 | @16 | @32 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RLOO | 7.7 / 5.3 | 17.7 / 8.3 | 31.3 / 8.3 | 68.7 / 15.0 | 161.0 / 25.3 | 292.0 / 35.0 |
| Escape | 8.0 / 5.3 | 23.0 / 10.3 | 40.7 / 10.3 | 76.0 / 16.7 | 170.7 / 25.0 | 297.7 / 32.7 |

[Frozen protocols and prior result](README.md) · [Reproduction commands](../../../docs/full-menu-multiseed-run.md)
