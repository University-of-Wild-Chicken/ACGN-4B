# What did RLVR add beyond supervised training and the symbolic generator?

**The expanded symbolic generator reached the most inputs. The SFT-only replica found the most high-quality rewrites beyond that generator among the two expert-trained policies.** Hard B typed more often and used fewer search resources. It produced fewer strict discoveries on each of the three seeds. Its outputs still included 89 distinct input–canonical-form pairs absent from both the symbolic inventory and every verified SFT-only result.

[Per-seed comparison](../sft-only/README.md) · [Sealed adapter](../sft-only/training/sft-only/adapter/) · [Expanded symbolic run](../expanded-control/README.md) · [Strict rewrite table](strict-escapes.tsv) · [Reproduction](../../../docs/v37-followup.md)

## Design and checkpoint identity

The two new controls use the frozen 409-input handoff from CanDis v3.7. It contains 217 human predicates missed by the original CPU screen. We ran only the SFT-only replica and the expanded symbolic generator. Hard B and the other neural comparisons reuse the same four fixed checkpoints and twelve completed searches. Seeds 7497–7499 had already been used by the reference policies. Every neural run used 5,192 model draws and 15,576 mutation slots. The expanded symbolic control retained its own finite schedule.

The saved Arm B checkpoint had advanced through RLVR. The supervised replay matched the LoRA initializer, all 10,926 examples and their token records in order, and all 2,732 update batches. The first forward pass matched. The original first-step gradient norm was **4.907731533050537** and the replica's was **4.907841205596924**, a difference of 0.00010967254638671875. At step two, loss was 1.1649935661105935 versus 1.164821939730863. This pattern is consistent with CUDA BF16 backward nondeterminism. The [replica amendment](replica-amendment.json) records the change to the [initial plan](design.json) before search. The adapter was sealed before any held-out draw.

| SHA-256 identity | Digest |
|---|---|
| Original B pre-RLVR tensors | `b0ba9e27dd4ebc686a300cb4331edca7c281143286d377a021f15e0e886a99e1` |
| Same-recipe SFT-only tensors | `12eea0f50b94352e795782e6cca8adcc5b7a11bef4717866558df01605dfcf77` |
| Saved replica safetensors file | `79b8b4005a0602a9c76de464255982272e4fab09fd4b80861710d5ab244b881a` |

This fixed-checkpoint comparison includes variation from the supervised training replay. It cannot identify the causal effect of the subsequent 706 RLVR updates alone. [Training receipt](../sft-only/training/sft-only/report.json) · [Boundary check](../sft-only/training/sft-only/boundary.json)

## Control 1 · SFT-only replica

Means are per seed. A human hit counts the original human predicate once. A direct pivot is a normalized pair first promoted by the model. The repeat denominator is typed neural outputs. Verified pairs include the model and its symbolic descendants. Filtered pairs additionally pass the original Z3 and artifact checks.

| Policy | Typed | Repeats | Verified | Direct | Human inputs / 217 | Human pivots | Filtered | Strict beyond symbolic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT-only replica | 47.05% | 28.43% | 899.7 | 347.0 | 145.3 | 227.0 | 761.3 | 305.3 |
| Hard B | 83.74% | 53.62% | 636.7 | 173.3 | 73.7 | 112.3 | 297.3 | 186.3 |

| Seed | SFT humans | B humans | SFT strict beyond | B strict beyond | SFT direct strict beyond | B direct strict beyond |
|---|---:|---:|---:|---:|---:|---:|
| 7497 | 147 | 84 | 262 | 150 | 69 | 33 |
| 7498 | 141 | 69 | 321 | 202 | 83 | 44 |
| 7499 | 148 | 68 | 333 | 207 | 106 | 29 |

The SFT replica gained **71.7 human inputs [58.3, 85.0]**, **464.0 filtered pairs [376.7, 555.0]** and **119.0 strict pairs outside symbolic support [65.0, 175.0]** per seed over B. The gain in direct strict pivots outside support was **50.7 [37.7, 64.0]**. These pointwise 95% percentile intervals use 10,000 paired resamples of human parents, keeping variants, policies and seeds together. They are conditional on this cohort, the five fixed checkpoints including untuned Qwen, and the selected search seeds.

### Search costs

| Policy | Wall seconds | SAT calls | CUDA stream seconds |
|---|---:|---:|---:|
| SFT-only replica | 2,911.1 | 54,363.3 | 2,624.0 |
| Hard B | 2,312.7 | 47,204.0 | 2,093.8 |

A descriptive truncation of the [strict discovery curves](resource-curves.jsonl.gz) at the smallest final budget across these six searches gives the following means. For each axis, count only events completed at or below that axis's unrounded cap. No interpolation or extrapolation is used.

| Common cap | SFT-only strict beyond | B strict beyond |
|---|---:|---:|
| 2,227.0 wall seconds | 227.0 | 186.3 |
| 2,016.5 CUDA stream seconds | 228.0 | 186.3 |
| 46,177 SAT calls | 255.3 | 183.0 |

These are online search charges including startup. The separate SFT replica preparation took 11,355.3 wall seconds, 11,034.8 CUDA stream seconds and zero SAT calls. Independent audits and symbolic coverage analysis are separate costs.

## Control 2 · Run the demonstration generator directly

The expanded generator scored **4,700 spellings** across all 409 inputs with no model calls or seeded pivots. Its three seeded orderings share history and comprise one CPU run. It used up to six main slots per pass, stopping at two verified successes, plus the original optional collapse probes. We retained all discoveries before demonstration selection.

| Symbolic result | Pairs | Inputs / 409 | Human inputs / 217 |
|---|---:|---:|---:|
| Verified nonteacher escapes | 1,934 | 341 | 207 |
| Phase 1 quality filter | 1,649 | 339 | 206 |
| Additional strict Boolean and wrapper filter | 1,422 | 339 | 206 |

Search used 43,006 SAT4J invocations. The run including its materialized proposal census and independent replay took 278.7 seconds, 104,051 SAT calls and zero GPU seconds. This is a direct control at the expert generator's native budget. It is not a draw-matched neural arm. With the original CPU screen, this reaches **581 of 649 inputs and 293 of 303 human inputs** at the verified-pair threshold. Across all three seeds neither neural policy reached any input missing from the expanded generator's 341, including the ten remaining human misses.

## How much novelty remains?

The following counts are **unions across the three seeds**, deduplicated by input and normalized rewrite. One pair can have different first-promotion stages on different seeds. The pooled direct row counts a pair once if it was ever directly promoted with the stated quality. The remaining row counts those never directly promoted at that quality.

| Successive restrictions | SFT-only replica | Hard B |
|---|---:|---:|
| All verified pairs | 2,367 | 1,815 |
| Absent from the expanded generator's verified hits | 2,036 | 1,741 |
| Absent from every materialized proposal and original root menu | 1,524 | 1,640 |
| Also absent from all possible two-step keys | 1,265 | 1,580 |
| Also passed Phase 1 quality | 906 | 651 |
| Also passed the strict wrapper and Boolean exclusions | **887** | **541** |
| Of these, directly promoted by the model | **252** | **99** |
| Remaining mutation descendants | 635 | 442 |
| Human inputs with a strict beyond-symbolic pair | 150 | 81 |

B had more unmatched keys before filtering, but that comparison reverses after the quality checks. Only 19 strict beyond-symbolic pairs were common to both policies. **522 of B's 541** were absent from every verified SFT-only result. Of its 99 direct strict pairs, 97 were absent from every SFT-only result.

The [expanded support analysis](../expanded-support/) enumerated a conservative superset of 149,641 normalized input–candidate keys across all possible first steps and children, including the original menu. Every main pass ends at the second success, so no third-hop child can be sampled. The exclusion still adds 13,277 distinct materialized keys outside that set, including discarded queue tails, for **162,918 excluded keys**. The support analysis took 107.2 seconds and 89,456 internal SAT4J calls. Unresolved simplifications retain their returned keys for exclusion only. This bound is specific to the frozen generator and stopping rule.

### Exploratory check against canonical duplicates

Distinct normalized expressions can have an identical CanDis output digest. As a sensitivity check we compared the strict candidates to every available symbolic digest on the same input and counted each remaining input and digest once. Of 205,287 typed symbolic spellings, 4,334 failed native preparation. We excluded all 77 affected inputs, leaving 332 eligible including 174 human inputs. This deliberately loses potentially valid discoveries. The offline extraction took 4,821.3 seconds with zero SAT or GPU calls. All 145 shared accepted spellings in the joint replay agreed with the extraction.

| Outside symbolic support by normalized key and output digest | SFT-only replica | Hard B |
|---|---:|---:|
| Distinct canonical pairs pooled | **170** | **100** |
| Direct model canonical pairs pooled | 96 | 51 |
| Human inputs with a remaining canonical pair | 58 | 39 |
| Canonical pairs per seed | 47, 58, 77 | 32, 33, 40 |
| Canonical pairs absent from any verified output of the other policy | 160 | 89 |

The SFT-only replica averaged 25.7 more canonical pairs per seed [10.0, 42.7]. This check measures distinct output forms within each input. Several can express the same mathematical law. For example, given S1 ⊆ S0, B rewrote `no (S0 - S1)` as `S0 = S1`. The declared subset bound makes this replacement valid.

## Adjudication and files

All positives required original-endpoint nonteacher novelty, CanDis v3.7 disagreement, nonconstancy, Rewarder credit and native SAT4J equivalence at scopes 3–5. Cardinality on either endpoint also required 8/3, 8/4 and 16/4. The joint neural replay checked 6,712 distinct spellings, vetoed 182 normalized keys and excluded three unresolved spellings. No extra historical or symbolic veto changed the neural totals. One previously documented double timeout had a concrete counterexample and earned no credit.

* [Main summary and per-seed paired intervals](summary.json) and [every credited spelling](novelty.jsonl.gz)
* [Canonical summary](canonical-summary.json), [per-spelling decisions](canonical.jsonl.gz) and [canonical inventory](../expanded-forms/)
* [Strict escapes by policy and seed](strict-escapes.tsv) with both normalized and canonical keys, the source and the rewrite. A repeated row across seeds contributes once to a pooled union.
* [Control census incident](expanded-incident.json), [normalizer handling](../expanded-support/incident.json), [canonical replay incident](../expanded-forms/incident.json) and [cost serialization fix](../sft-only/audit-incident.json). The CPU census restart reproduced all six search ledgers byte for byte. The cost fix repeated the native audit without additional draws.
