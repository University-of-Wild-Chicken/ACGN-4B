# CPU-first search on frozen CanDis v3.6

The CPU screen found 1,065 registered rewrites on 208 of 649 inputs. Each continuation spent 5,192 neural draws and 15,576 mutation slots on the 441 inputs it missed. A typed repeat is a neural proposal whose normalized key appeared in any earlier evaluated proposal on that input, including its CPU history. The off-menu neural column counts only credited model draws outside the entire original one-step generator.

| Continuation | Typed neural draws | Exact neural repeats | Typed repeats | Residual rewrites | Inputs reached / 441 | Off-menu neural rewrites |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 4,252 | 1,637 | 2,450/4,252 (57.6%) | 325 | 57 | 72 |
| RLOO, all samples blocked | 3,257 | 0 | 1,233/3,257 (37.9%) | 337 | 59 | 79 |
| Escape RLOO, all samples blocked | 3,269 | 0 | 1,185/3,269 (36.2%) | 422 | 65 | 88 |

## Discoveries and inputs reached by continuation slot

Each cell gives distinct rewrites / inputs reached out of the 441 eligible predicates. The cap counts both neural and mutation slots, starting after each input's 32 CPU slots. At cap 48, 341 inputs received 48 slots and 100 had already finished after 44.

| Continuation | @1 | @4 | @8 | @16 | @32 | @44 | @48 cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 12 / 12 | 23 / 17 | 37 / 17 | 80 / 26 | 198 / 41 | 302 / 54 | 325 / 57 |
| RLOO, all samples blocked | 12 / 12 | 23 / 17 | 37 / 17 | 82 / 27 | 204 / 42 | 310 / 55 | 337 / 59 |
| Escape RLOO, all samples blocked | 12 / 12 | 34 / 21 | 53 / 21 | 107 / 33 | 262 / 49 | 390 / 60 | 422 / 65 |

## After checking the unrestricted one-step menu

A separate 32.86-second CPU pass found 35 more rewrites on 35 inputs. The subgroup below contains the remaining 406 inputs, including 216 human predicates. Each arm used the displayed share of its registered draws on them.

| Continuation | Model draws on 406 | Rewrites on 406 | Hit / 406 | Human hit / 216 |
| --- | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 4776 | 287 | 47 | 30 |
| RLOO, all samples blocked | 4776 | 299 | 49 | 31 |
| Escape RLOO, all samples blocked | 4776 | 365 | 55 | 34 |

## Larger-scope cardinality checks

Every residual discovery with an explicit cardinality operator in its source or candidate was checked under the original declarations at scope/bitwidth 8/3, 8/4 and 16/4. The last two columns give rewrites / inputs reached after removing every demonstrated counterexample. Discoveries outside the selected fragment retain their registered scope-3/4/5 evidence.

| Continuation | Selected on 441 | Refuted | Retained on 441 | Retained on 406 |
| --- | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 28 | 25 | 300 / 56 | 262 / 46 |
| RLOO, all samples blocked | 26 | 23 | 314 / 58 | 276 / 48 |
| Escape RLOO, all samples blocked | 58 | 36 | 386 / 63 | 329 / 53 |

## End-to-end costs

Each row includes the common 20,768-slot CPU screen and its own 20,768 continuation slots. CUDA stream time measures model operations. Reserved GPU time also includes solver and CPU waits. The separate full-menu sensitivity and independent proof replay are outside these online costs.

| Continuation | Total rewrites | Hit / 649 | Wall seconds | SAT4J calls | CUDA stream seconds | Reserved GPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 1390 | 265 | 3008.6 | 137,930 | 2177.2 | 2315.7 |
| RLOO, all samples blocked | 1402 | 267 | 3498.0 | 140,494 | 2646.2 | 2810.2 |
| Escape RLOO, all samples blocked | 1487 | 273 | 3572.2 | 142,891 | 2724.4 | 2896.3 |

[Matched cost curves](residual-costs.pdf) · [Common resource caps](resource-curves.json) · [Per-origin counts, prefixes and paired intervals](search-comparison.json) · [Cardinality stress results](cardinality-summary.json) · [Reproduction](../../../docs/escape-search.md)
