# Matched residual search on ACGN v3.7

CPU search found 1,067 surviving pairs on 240 of 649 predicates, including 86 human Alloy4Fun predicates. It took 11.3 minutes and 108,882 SAT calls with zero GPU time. The two 706-update Qwen3.5-4B policies trained with v3.6 rewards then searched the 409 remaining inputs, including 217 human predicates. Each run used 5,192 neural draws and 15,576 mutation slots. Both policies used the same allocation, rolling frontier, BM25 bank, and all-sampled output mask.

| Search seed | Standard pairs | Escape pairs | Standard human / 217 | Escape human / 217 |
| --- | ---: | ---: | ---: | ---: |
| 7494 | 269 | 320 | 32 | 35 |
| 7495 | 295 | 236 | 34 | 29 |
| 7496 | 274 | 263 | 30 | 26 |
| Mean | 279.3 | 273.0 | 32.0 | 30.0 |

Each pair consists of an input and a distinct normalized rewrite that passes bounded SAT, teacher exclusion and v3.7 CanDis exclusion. A counterexample at any tested larger bound removes that pair from every run. Human coverage counts distinct Alloy4Fun inputs. The table counts only the post-CPU search.

| Escape minus standard | Mean | Seed range | Wins/ties/losses | 95% parent interval |
| --- | ---: | ---: | ---: | ---: |
| Surviving pairs | -6.3 | -59 to +51 | 1/0/2 | -48.0 to +33.7 |
| Human inputs | -2.0 | -5 to +3 | 1/0/2 | -6.3 to +2.3 |

Standard RLOO repeated 38.27% of its typed neural outputs, versus 36.67% for escape RLOO. Escape RLOO led on surviving rewrite count in 1 of the three seeds. On seed 7496, the escape-minus-standard rewrite difference moved from +18 before cardinality testing to -11 afterward.

The paired bootstrap resamples original Alloy4Fun parents together with all generated relatives. The intervals condition on these three search seeds and these two checkpoints. Search trajectories vary across seeds. [Paired statistics](statistics.json)

Across the three seeds, standard RLOO reached 56 distinct residual human inputs and escape RLOO reached 53. They reached 43 in common and 66 in total. Combining the six searches with the shared CPU pass yields 152 of the 303 human inputs. This pooled coverage uses six continuation budgets.

## Where discoveries came from

| Seed | Arm | Scopes 3–5 | Refuted | Neural first | Mutation first | Inputs reached | Typed / neural | Repeats / typed | SAT calls | GPU seconds | Wall min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7494 | Standard | 277 | 8 | 61 | 208 | 47 | 62.3% | 38.2% | 31,170 | 2508 | 46.4 |
| 7494 | Escape | 337 | 17 | 82 | 238 | 56 | 64.4% | 36.4% | 34,183 | 2478 | 44.3 |
| 7495 | Standard | 297 | 2 | 72 | 223 | 52 | 63.2% | 37.4% | 32,092 | 2221 | 43.2 |
| 7495 | Escape | 256 | 20 | 58 | 178 | 46 | 63.3% | 36.2% | 30,255 | 2345 | 41.8 |
| 7496 | Standard | 298 | 24 | 67 | 207 | 46 | 62.8% | 39.1% | 31,442 | 2239 | 40.2 |
| 7496 | Escape | 316 | 53 | 59 | 204 | 43 | 63.8% | 37.4% | 32,071 | 2210 | 39.6 |

SAT calls and elapsed time cover the continuation. The CPU screen and independent adjudication are shared costs. A typed neural repeat shares its normalized key with a previously evaluated output on the same input. The larger-scope checks select pairs with a resolved cardinality operator and test scope/bitwidth 8/3, 8/4 and 16/4. Other pairs retain scope 3–5 evidence. [Native replay and counterexamples](audit/summary.json)

The larger bounds produced counterexamples for 108 exact spellings, removing 88 distinct normalized pairs from the pooled result. 0 cardinality spellings cleared all three bounds and 0 were inconclusive.

The resource curves give each arm the same cumulative wall time, SAT calls, CUDA time or total slots, following the actual input execution order. They count only discoveries that survived the independent audit. [Curves (PDF)](resource-curves.pdf) · [Numerical curves](resource-curves.json)

## Discovery by continuation slot

Each cell gives mean surviving pairs / mean human inputs reached. A neural proposal and a scheduled mutation each consume one slot.

| Arm | @1 | @4 | @8 | @16 | @32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 8.0 / 5.7 | 18.7 / 8.7 | 33.3 / 8.7 | 71.3 / 14.7 | 160.3 / 23.3 |
| Escape | 7.3 / 4.7 | 19.7 / 9.0 | 36.0 / 9.0 | 66.7 / 14.7 | 151.3 / 22.3 |

## What changed from v3.6

Replaying the old credited spellings on v3.7 isolates what the canonicalizer now handles. Of 1,128 old surviving residual-search pairs, 35 became structurally recognized and 1,093 remained outside v3.7. The new search requalified the BM25 examples, retaining 733 of 740 training-only examples. [Fixed-trajectory transfer](transfer/summary.json) · [Retrieval decisions](retrieval/training-bank.json)

The two CPU screens left 406 inputs in common. Counting only those inputs and truncating each to the smaller allocated budget leaves 5,155 neural draws per arm per seed on each release. These paired input budgets allow different retrieved examples and frontier histories.

| Release | Arm | Mean pairs on common inputs | Mean human inputs reached |
| --- | ---: | ---: | ---: |
| v3.6 | Standard | 289.0 | 35.0 |
| v3.6 | Escape | 294.7 | 32.7 |
| v3.7 | Standard | 279.3 | 32.0 |
| v3.7 | Escape | 273.0 | 30.0 |

[Input-level release comparison](version-comparison.json) · [Registered design](design.json) · [Reproduction guide](../../../docs/v37-replication.md)

## Verifier retry on seed 7495

Standard RLOO encountered a symbolic mutation whose CanDis graph construction exceeded the strict deadline. The exact original formulas admitted a concrete SAT4J counterexample at scope 3 and bitwidth 3. Only the completed arm counts toward the 5,192-draw outcome. The two failed attempts recorded 3,046 extra neural draws, 1,315 decode GPU-seconds, 20,280 SAT calls and at least 31.0 wall minutes. The published curves measure the six completed arms. [Restart histories, partial effort and native witnesses](recovery/)
