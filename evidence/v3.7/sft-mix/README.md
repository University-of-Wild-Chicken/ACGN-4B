# SFT and RLVR alternating on a shared frontier

**The mix produced the most strict rewrites on every seed. SFT alone reached the most human predicates on every seed.** At the same total budget, switching between checkpoints gave 324.0 strict rewrites per seed, up 6.1% over SFT and 10.6% over RLVR. The paired 95% intervals include zero for both novelty gains. The result suggests a useful way to gather more rewrites on these inputs, with a coverage tradeoff.

[Registered design](design.json) · [Frozen policies](policies.json) · [Nine-run audit](audit/summary.json) · [Strict results](comparison/summary.json) · [Rewrite table](comparison/strict-escapes.tsv) · [Reproduction guide](../../../docs/v37-mix.md)

## Same total draw budget

One strict discovery is a distinct input and normalized rewrite surviving verification and quality checks outside the expanded symbolic inventory. Human coverage counts each of the 217 human residual inputs once if it yields at least one such discovery. Counts in each row use 5,192 neural draws **per arm**, with the same 15,576 mutation slots.

| Seed | SFT strict | RLVR strict | Mix strict | SFT humans | RLVR humans | Mix humans |
|---|---:|---:|---:|---:|---:|---:|
| 7497 | 262 | 278 | **289** | **75** | 64 | 70 |
| 7498 | 321 | 271 | **323** | **85** | 67 | 83 |
| 7499 | 333 | 330 | **360** | **89** | 71 | 76 |
| **Mean** | **305.3** | **293.0** | **324.0** | **83.0** | **67.3** | **76.3** |

| Mean change per seed, with paired 95% interval | Mix minus SFT | Mix minus RLVR |
|---|---:|---:|
| Strict rewrites beyond expanded symbolic support | +18.7 [−19.3, +58.3] | +31.0 [−4.7, +67.3] |
| Human inputs with a strict rewrite | −6.7 [−15.0, +1.7] | +9.0 [+0.3, +17.7] |
| Human inputs with any verified rewrite | −11.7 [−20.0, −3.3] | +19.0 [+10.3, +27.7] |
| Strict rewrites first promoted by the model | −7.0 [−18.7, +5.0] | +17.3 [+5.3, +29.3] |
| Strict rewrites first promoted by mutation | +25.7 [−6.7, +59.0] | +13.7 [−15.0, +43.0] |

The pointwise percentile intervals use 10,000 paired bootstrap samples, resampling human parents with their synthetic variants. All arms and seeds remain together in each cluster. There are 232 clusters for all inputs and 217 for human coverage. These estimates condition on the two fixed checkpoints and the three previously examined seeds. They do not measure variability across new training runs.

## Where the gains came from

| Per-seed mean | SFT-only | RLVR child | 50/50 mix |
|---|---:|---:|---:|
| Well-typed neural draws | 47.05% | 83.17% | 65.21% |
| Repeats among well-typed neural draws | 28.43% | 49.40% | 41.06% |
| Verified nonteacher pairs outside CanDis | 899.7 | 933.0 | 975.7 |
| Human inputs with any verified pair / 217 | 145.3 | 114.7 | 133.7 |
| Direct strict discoveries beyond symbolic support | 86.0 | 61.7 | 79.0 |
| Strict mutation descendants beyond symbolic support | 219.3 | 231.3 | 245.0 |
| Strict pairs on human inputs | 198.0 | 227.3 | 229.7 |

The mix gained 25.7 mutation descendants per seed over SFT, offsetting 7.0 fewer direct discoveries. On human inputs, the mix produced 31.7 more strict pairs than SFT while covering 6.7 fewer predicates. The extra pairs were concentrated on fewer inputs. None of the three arms reached a human predicate outside the 207 already reached by the expanded generator at the broader verified threshold.

## Distinct discoveries across the three seeds

| Three-seed union | SFT-only | RLVR child | 50/50 mix |
|---|---:|---:|---:|
| Strict rewrites | 887 | 824 | **945** |
| Ever direct | 252 | 177 | 234 |
| Only reached through mutation | 635 | 647 | 711 |
| Strict rewrites on human inputs | 571 | 641 | **676** |
| Distinct human inputs with a strict rewrite | **150** | 123 | 137 |
| Distinct human inputs with any verified rewrite | **189** | 176 | 186 |

The mix found **370** strict pairs absent from every verified result of either solo policy, across all six solo searches. That combined reference has twice the mixture's draw budget. The comparison measures overlap only. The mixture reached six human inputs with strict rewrites where neither solo policy found a strict rewrite. Both solo policies together found strict rewrites on 41 human inputs that the mixture missed.

The [exploratory lineage check](lineage.json) traced each verified result back to the model and mutation steps that produced it. Among those 370 pairs, 99 were directly promoted on at least one seed and 182 had at least one path containing neural proposals from **both** checkpoints. These properties can overlap. The paths show that the policies built on each other's verified proposals. Separating the effect of shared pivots from exclusion masks or adapter order would require additional controls.

## Stronger canonical comparison

The [canonical sensitivity check](comparison/canonical-summary.json) uses the 332 inputs with complete symbolic canonicalization, including 174 human predicates. It further excludes candidate CanDis forms represented by the symbolic inventory and collapses remaining pairs by input and candidate form.

| Strict canonical forms | 7497 | 7498 | 7499 | Mean | Three-seed union |
|---|---:|---:|---:|---:|---:|
| SFT-only | 47 | 58 | 77 | 60.7 | 170 |
| RLVR child | 66 | 43 | 56 | 55.0 | 151 |
| 50/50 mix | 57 | 68 | 71 | 65.3 | 182 |

The mixture's paired changes were +4.7 [−8.7, +19.3] relative to SFT and +10.3 [−3.7, +25.7] relative to RLVR. Its union includes 74 forms absent from both policies' verified results. Distinct canonical outputs can still instantiate a common relational law.

## Shared state and adjudication

Both adapters were loaded on the same frozen NF4 Qwen3.5-4B base. No parameters were trained or combined. The [sealed SFT adapter](../sft-only/training/sft-only/) and [its 706-update child](../sft-rlvr/training/sft-rlvr/) each supplied exactly **2,596** neural draws per seed. For each of the same 409 residual inputs, the adapters alternated on successive neural turns, sharing the CPU handoff, pivot frontier, mutation pool, attempted normalized keys, sampled token sequences and verified spellings. Each policy took six draws per input and 142 extra draws on the 284 inputs with a thirteenth draw. Human draws split 1,378 and 1,379.

The original decoder batches of eight were preserved. The first policy was selected by a seeded balanced assignment across batches before search. Seed 7498 reversed the 7497 starts. Seed 7499 used a new balanced assignment. The [recorded routes](audit/summary.json) and independent prompt replay showed all 1,227 opening token sequences matched the selected solo policy exactly. All 14,349 later draws included the other policy's prior token history. There were zero repeated sampled token sequences. Equivalent strings can still share a normalized key. Of 4,457 pivot-conditioned draws, 1,092 used a pivot directly supplied by the other adapter.

The two solo arms reuse their six sealed ledgers. We replayed all nine ledgers jointly, checking 6,580 spellings under frozen CanDis v3.7 and Rewarder with SAT4J at scopes 3–5. Endpoints with cardinality also received 8/3, 8/4 and 16/4 scope and bitwidth checks. Seventeen normalized pairs had counterexamples and 19 passed the extra checks. All 2,699 SFT and 2,799 RLVR previously surviving run-level pairs retained their eligibility. Seed 7498 encountered the same unsupported higher-order expression as the RLVR solo run. It consumed one neural draw with syntax credit only and produced no promoted pivot.

The strict filter uses the first promoted spelling, the existing nontriviality and artifact checks, and excludes whole-endpoint wrappers and bare Boolean identities. It removes the [162,918 contextual keys](../expanded-support/) from the original menu, enumerated support and materialized expanded proposals. Novelty is relative to that finite inventory, and bounded verification alone cannot prove general relational laws.

## Search resources

| Per-seed mean | SFT-only | RLVR child | 50/50 mix |
|---|---:|---:|---:|
| Wall seconds | 2,911.1 | 2,710.5 | 2,603.5 |
| CUDA stream seconds | 2,624.0 | 2,418.8 | 2,328.7 |
| SAT calls | 54,363.3 | 58,312.7 | 59,120.7 |

Costs include startup and adapter switching. They exclude the shared CPU pass, previous training and independent adjudication. At the smallest common SAT budget of 52,655 calls, the [online discovery curves](comparison/resource-curves.jsonl.gz) give **295.0** strict pairs for the mixture, **295.3** for SFT and **269.7** for RLVR. The mix's draw-matched advantage over SFT disappears at this SAT cap. Historical solos ran at different times, so wall and CUDA measurements are descriptive.
