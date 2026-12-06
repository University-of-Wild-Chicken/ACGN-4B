# Full neural budget on the 406 CPU misses

All three arms spent 5,192 neural draws on the same 216 human Alloy4Fun and 190 generated predicates. The CPU found 1,100 rewrites on 243 of the original 649 inputs before routing. The primary outcome counts distinct normalized nonteacher rewrites outside frozen CanDis under the original declarations.

## After the larger-scope cardinality checks

| Arm | Registered pairs | Refuted | Surviving pairs | Inputs reached / 406 | Human inputs reached / 216 | Inconclusive among survivors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 314 | 26 | 288 | 48 | 32 | 0 |
| RLOO, all samples blocked | 328 | 26 | 302 | 50 | 34 | 0 |
| Escape RLOO, all samples blocked | 403 | 25 | 378 | 59 | 38 | 0 |

Every registered pair passed scopes 3, 4 and 5. When either endpoint used cardinality, we also tested scope/bitwidth 8/3, 8/4 and 16/4. A concrete counterexample to any credited spelling removes that normalized pair from every arm. Pairs outside the cardinality selection retain their original bounded evidence.

| Arm | Pairs on human inputs | Pairs on generated inputs | Direct neural pairs | Mutation pairs |
| --- | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 201 | 87 | 69 | 219 |
| RLOO, all samples blocked | 215 | 87 | 75 | 227 |
| Escape RLOO, all samples blocked | 271 | 107 | 82 | 296 |

### Escape reward versus the original reward with the same all-sampled mask

| Population | Parent clusters | Net rewrites [95% interval] | Net inputs reached [95% interval] |
| --- | ---: | ---: | ---: |
| All residual inputs | 231 | +76 [-2, +157] | +9 [-2, +20] |
| Human residual inputs | 216 | +56 [-18, +135] | +4 [-5, +13] |

The intervals use 10,000 paired resamples of human-parent clusters for this training and search seed. Generated variants stay with their human parent. [Independent recount and intervals](paired-intervals.json)

## Complete CPU and neural pipelines

| Arm | Surviving pairs | Inputs reached / 649 | Human inputs reached / 303 |
| --- | ---: | ---: | ---: |
| RLOO, discoveries blocked | 1388 | 291 | 119 |
| RLOO, all samples blocked | 1402 | 293 | 121 |
| Escape RLOO, all samples blocked | 1478 | 302 | 125 |

| Arm | Typed neural repeat rate | End-to-end SAT calls | CUDA-stream seconds | Wall minutes |
| --- | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 59.0% | 139,294 | 1,867 | 44.1 |
| RLOO, all samples blocked | 38.1% | 142,150 | 2,145 | 49.0 |
| Escape RLOO, all samples blocked | 37.2% | 144,883 | 2,133 | 48.9 |

CPU costs are charged once per pipeline. Wall time includes the search stages and excludes the independent post-search audit. CPU-stage timing includes concurrent host validation. Typed repeats count earlier normalized keys among well-typed model outputs.

## Discovery prefixes after cardinality checks

Each cell gives surviving pairs / inputs reached by that many continuation slots per input. Slots include neural proposals, mutations and exhausted mutation slots. The full budget uses 48 or 52 continuation slots per input.

| Arm | @1 | @4 | @8 | @16 | @32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RLOO, discoveries blocked | 11 / 11 | 22 / 15 | 35 / 15 | 66 / 21 | 159 / 34 |
| RLOO, all samples blocked | 11 / 11 | 22 / 15 | 35 / 15 | 68 / 22 | 164 / 36 |
| Escape RLOO, all samples blocked | 11 / 11 | 24 / 17 | 38 / 17 | 84 / 28 | 207 / 42 |

[Comparison protocol and reproduction](README.md) · [Paired comparisons, per-origin counts and scope outcomes](audit/summary.json) · [Per-input audit](audit/per-input.jsonl.gz) · [Shared CPU audit](cpu-audit/summary.json)
