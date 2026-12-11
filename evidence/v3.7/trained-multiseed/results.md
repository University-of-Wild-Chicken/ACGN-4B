# Training both RLOO policies with CanDis v3.7 feedback

Each policy started from the same untuned Qwen3.5-4B snapshot. Both trained on the same ordered 706 predicates, with eight sampled completions per predicate, 706 optimizer updates, rank-16 NF4 QLoRA and a forward KL penalty of 0.02 to the frozen base. The standard reward gave correctness credit to verifier-accepted candidates. The escape reward required explicit disagreement with CanDis for that credit. Both retained the same syntax, typed-repeat and group-shared novelty rewards.

| Training arm | Updates | Sampled completions | Typed | Verifier-accepted | Awarded correctness | Distinct scope-3 discoveries | Adapter SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard RLOO | 706 | 5,648 | 4,135 | 621 | 621 | 81 | 31d703ffa1643e93 |
| Escape RLOO | 706 | 5,648 | 4,129 | 468 | 153 | 81 | 2da4bdce71f0ab1a |

## New checkpoints on the 409 residual inputs

Both arms inherited the original v3.7 CPU history, all-sampled output masks, 733-example training-only BM25 bank and per-input allocation. Each paired run spent 5,192 neural draws and 15,576 subsequent mutation slots on 409 predicates, including 217 human Alloy4Fun predicates. The results count distinct input–normalized-rewrite pairs outside CanDis after source and teacher exclusion, bounded SAT verification and the cardinality checks.

| Search seed | Standard rewrites | Escape rewrites | Standard human / 217 | Escape human / 217 |
| --- | ---: | ---: | ---: | ---: |
| 7494 | 281 | 308 | 30 | 32 |
| 7495 | 298 | 269 | 34 | 32 |
| 7496 | 274 | 297 | 27 | 28 |
| Mean | 284.3 | 291.3 | 30.3 | 30.7 |

| Escape minus standard | Mean difference | 95% paired parent interval | Seed wins/ties/losses |
| --- | ---: | ---: | ---: |
| Surviving rewrites | +7.0 | [-37.0, +50.7] | 2/0/1 |
| Human inputs reached | +0.3 | [-4.3, +5.3] | 2/0/1 |

Across the six search budgets the two new checkpoints reached 66 distinct residual human predicates. The three-seed comparisons hold these two trained checkpoints fixed. Intervals resample original parents together with their generated relatives. [Paired counts](statistics.json)

Counting each seed separately, the model first produced 209 surviving rewrites under standard RLOO and 209 under escape RLOO. Mutation first produced 644 and 665, respectively.

## Typed output and search costs

| Arm | Neural draws | Typed | Typed repeats | Typed / draws | Repeats / typed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard RLOO | 15,576 | 9,914 | 3,799 | 63.65% | 38.32% |
| Escape RLOO | 15,576 | 9,966 | 3,667 | 63.98% | 36.80% |

| Seed | Arm | Scope 3–5 pairs | Removed | Neural first | Mutation first | Inputs reached | Typed / draws | Repeats / typed | SAT calls | CUDA seconds | Wall min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7494 | Standard RLOO | 284 | 3 | 70 | 211 | 47 | 63.1% | 37.9% | 32,095 | 2368 | 42.5 |
| 7494 | Escape RLOO | 352 | 44 | 79 | 229 | 57 | 63.8% | 36.4% | 34,264 | 2216 | 39.8 |
| 7495 | Standard RLOO | 321 | 23 | 74 | 224 | 51 | 63.7% | 38.2% | 32,124 | 2161 | 39.0 |
| 7495 | Escape RLOO | 288 | 19 | 64 | 205 | 52 | 63.8% | 36.5% | 32,057 | 2152 | 38.5 |
| 7496 | Standard RLOO | 334 | 60 | 65 | 209 | 44 | 64.2% | 38.9% | 32,384 | 2182 | 39.0 |
| 7496 | Escape RLOO | 345 | 48 | 66 | 231 | 44 | 64.4% | 37.4% | 33,640 | 2175 | 38.8 |

The larger bounds tested candidate or source ASTs containing explicit cardinality at scope/bitwidth 8/3, 8/4 and 16/4. Counterexamples refuted 147 distinct spellings and removed 123 normalized pairs. The six runs retained 1,104 distinct pairs after pooling observed counterexamples. 0 selected spellings had inconclusive checks. Results for unselected syntax retain their scope 3–5 evidence. [Native audit and per-bound outcomes](audit/summary.json) · [Matched resource curves](resource-curves.pdf)

## Same v3.7 search, different training verifier

Rescoring exactly the old v3.6 training completions isolates the direct effect of changing the verifier on those samples. The new verifier changed 1 of 5,648 standard-RLOO rewards and 5 of 5,648 escape-RLOO rewards. [Fixed-completion control](training-audit/fixed-v36/summary.json)

The earlier comparison used adapters trained on v3.6. Both studies used identical search seeds, v3.7 verification, retrieval bank, inputs and per-input budgets. This table applies the same observed counterexamples to both sets of checkpoints, then averages over search seeds. Independent training runs can also diverge numerically on the same sampled tokens and rewards. The comparison measures the resulting checkpoint differences. [Training trajectory diagnostics](training/checkpoints.json)

| Reward | Outcome | v3.6-trained mean | v3.7-trained mean | Difference | 95% parent interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard RLOO | Surviving rewrites | 279.3 | 284.3 | +5.0 | [-24.7, +35.3] |
| Standard RLOO | Human inputs | 32.0 | 30.3 | -1.7 | [-4.7, +1.3] |
| Escape RLOO | Surviving rewrites | 273.0 | 291.3 | +18.3 | [-12.3, +50.7] |
| Escape RLOO | Human inputs | 30.0 | 30.7 | +0.7 | [-2.3, +3.7] |

[Paired differences and rewrite overlap](training-comparison.json)

## Discovery by continuation slot

Cells give mean surviving rewrites / human inputs reached. Every model proposal and each scheduled mutation consume one continuation slot. The full allocation is 48 or 52 slots per input.

| Arm | @1 | @4 | @8 | @16 | @32 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard RLOO | 8.3 / 6.3 | 19.7 / 10.0 | 36.0 / 10.0 | 73.0 / 15.3 | 164.7 / 23.7 | 284.3 / 30.3 |
| Escape RLOO | 8.3 / 5.3 | 20.7 / 9.3 | 38.3 / 9.3 | 75.3 / 15.0 | 162.0 / 23.3 | 291.3 / 30.7 |

[Training and evaluation protocol](design.json) · [Reproduce the study](../../../docs/v37-trained-rloo.md)
