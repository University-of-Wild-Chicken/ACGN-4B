# What helps a local model find rewrites beyond CanDis v3.7?

**Verified demonstrations made the largest difference.** On three fresh search seeds, Qwen3.5-4B trained on several verified rewrites per hard training predicate, then on live verifier feedback, reached **73.7 of 217 human CPU misses per run**. Standard RLOO reached **30.0**. With the 86 human inputs already solved by the common CPU stage, the combined pipeline averaged **159.7 of 303** human inputs. Direct training on the same hard inputs without the demonstrations reached 32.0 residual inputs. Its advantage over Standard was inconclusive.

[Reproduction guide](../../../docs/v37-next-round.md) · [Full tables](../hard-residual/README.md) · [Figure PDF](comparison.pdf) · [Per-human coverage](human-coverage.tsv) · [Study receipts](design.json)

![Search results and filtered rewrites by budget](comparison.png)

## Matched search on 409 CPU misses

The original 649 held-out inputs come from the lts and trash families. A [frozen symbolic screen](../full-menu-multiseed/) solved 240, leaving 217 human and 192 synthetic inputs. Each policy received the same 5,192 neural draws and 15,576 mutation slots per seed. The 733-example training-only BM25 bank, frontier expansion and exclusion of all previously sampled token sequences were held fixed. An alternate spelling can still normalize to an old key.

### Fresh seeds 7497–7499

The table shows means per run. Pairs are distinct normalized nonteacher rewrites per input, including descendants. Human pivots count direct model discoveries. Humans count inputs once. Filtered pairs also passed the Phase 1 logical and artifact checks. All time and SAT counts below are for search, including startup and excluding training, the shared CPU screen and independent adjudication.

| Policy | Typed | Repeats among typed | Pairs | Humans / 217 | Human pivots | Filtered pairs | Wall s | SAT calls | CUDA s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Untuned | 57.71% | 38.12% | 289.7 | 29.3 | 36.7 | 49.7 | 2,095 | 32,189 | 1,926 |
| Standard RLOO | 63.72% | 37.78% | 294.0 | 30.0 | 50.0 | 62.0 | 2,362 | 32,311 | 2,192 |
| A · Hard RLVR | 68.41% | 39.99% | 320.0 | 32.0 | 43.0 | 71.3 | 2,335 | 36,112 | 2,115 |
| B · Expert iteration + Hard RLVR | 83.74% | 53.62% | 636.7 | 73.7 | 112.3 | 297.3 | 2,313 | 47,204 | 2,094 |

| Paired difference | Humans | Human pivots | Filtered pairs |
|---|---:|---:|---:|
| B minus Standard | +43.7 [32.7, 54.7] | +62.3 [43.7, 80.3] | +235.3 [183.0, 291.7] |
| B minus Untuned | +44.3 [34.0, 55.0] | +75.7 [59.7, 91.7] | +247.7 [196.0, 304.3] |
| B minus A | +41.7 [30.3, 53.0] | +69.3 [51.3, 87.3] | +226.0 [174.3, 280.3] |
| A minus Standard | +2.0 [−4.7, 8.7] | −7.0 [−19.7, 5.3] | +9.3 [−20.7, 39.0] |

Brackets are pointwise 95% percentile intervals from 10,000 paired resamples of human parents with all variants, arms and seeds together. The checkpoints and search seeds are fixed. The intervals do not measure training-seed variation or performance on additional problem families.

B had more typed repeats and used 46% more SAT calls than Standard. At a common cap of 29,935 SAT calls, B still averaged 180.7 filtered rewrites versus 57.3 for Standard. [Common-budget curves](../hard-sensitivity/resource-curves.json) truncate each run at the smallest final budget for each resource. They use cumulative adjudicated events.

### Earlier seeds 7494–7496

The [untuned comparison](../untuned-residual/) found 274.3 pairs, 32.3 humans and 48.3 filtered pairs per seed. Standard had 284.3, 30.3 and 59.7. Escape RLOO had 291.3, 30.7 and 51.3. Both original adapters improved typing. Neither clearly improved human coverage, human pivots or filtered yield over untuned. B reached 75.0 humans and 250.0 filtered pairs on this block. See the [individual seeds and intervals](../hard-residual/README.md).

## What the formal audit establishes

[Independent native replay](../next-native-audit/) of 1,780 archived spellings eliminated 180 cardinality failures and left 1,416 normalized pairs. The [formal catalog](../escape-families/) excluded 1,107 pairs with low-value edits, including declaration tautologies, vacuous guards and redundant singleton binders. The remaining **309 on 45 inputs** comprised 220 declaration-free and 89 guarded proofs in the Z3 encoding. All 309 still disagreed with the isolated canonicalizer. Of 181 human direct pivots, 55 survived this filter on 33 inputs.

Multiple rewrites may represent one law. Only two retained pairs shared a certified cross-parent template in the StructuralAntiUnifier search. It replaces singleton nonmembership by universal disequality. The [Lean file](../../../proofs/EscapeLawsV37.lean) gives arbitrary-arity proofs for selected identities corresponding to 13 human pivots on eight inputs. For example, under B ⊆ A and C ⊆ A, the inclusion A − C ⊆ B holds exactly when B ∪ C = A. [Seven countermodels](../escape-laws-lean/) illustrate why dropping individual premises can fail. The Alloy-to-Lean correspondence was checked manually. A guard is irredundant in the tested vocabulary and other sufficient guards may exist.

The Phase 1 filter can still accept Boolean wrappers such as `Q iff (Q iff P)`. A [post hoc sensitivity check](../hard-sensitivity/summary.json) excluded whole-endpoint wrappers and purely propositional identities. B still averaged **258.3** versus **51.0** for Standard. The same check found strict direct pivots on 51 of 146 historical misses across the three fresh seeds for B and four for Standard.

## What changed during training

1. The [split audit](../next-embargo/summary.json) found no overlapping families, contextual alpha keys or normalized contextual endpoints. Of 3,708 training rows, 3,568 distinct contextual inputs remained after merging duplicates and retaining every teacher exclusion. Bare hashes can coincide across declarations with different types or multiplicities. There were 22 such source coincidences, plus two source hashes and one candidate hash in the fixed BM25 bank. New expert and RLVR sources also exclude matching bare test sources.
2. The [training screen](../hard-screen/) classified 2,226 inputs as CPU misses, 1,098 as hard multi-hop and 244 as easy. It consumed 885,337 SAT calls and zero GPU seconds. Both arms used the same 353 human and 353 synthetic CPU misses in the same order, with eight blocked completions per update.
3. B first took 2,732 regularized supervised steps on [10,926 audited targets](../hard-experts/) from 2,837 inputs. Each input had two to four distinct rewrites. A total of 4,967 examples included a previous CanDis collapse. Just **seven** targets came from the [untuned neural sampler](../hard-proposals/). Most of the learning material came from an expanded symbolic generator. B then reset the optimizer. This experiment measures the effect of adding expert supervision to the RLVR recipe. A supervised-only arm would be needed to isolate the subsequent RLVR contribution.
4. Each policy took 706 RLOO updates with BM25, within-group token blocking, a KL penalty against the base, adaptive typed-repeat penalties and shared quality credit per normalized key. A valid typed attempt received 0.1. The quality award was 0.25 for a proved trivial edit, 2 for a nontrivial proof, and an additional 1 for a proof without declaration premises. Explicit cardinality was gated online. No ineligible completion retained a positive policy-gradient advantage. The [credit audit](../hard-residual/training-audit/) found 20 nontrivial training keys for A and 163 for B, including 55 matches to its demonstrations.
5. Training took 6,775 wall seconds for A and 18,261 for B, excluding offline search. Expert harvesting required 636,001 SAT calls plus the separate neural proposal stage. [Policy receipts](../hard-residual/policies.json) pin the adapters and exact training reports.

## The 146 historical misses

The 12 archived searches reached 71 of the 217 human CPU misses. The remaining 146 were selected before the follow-up. The [covariate audit](../diagnostic-feedback/covariates/summary.json) found no source over 96 tokens and no input without eligible BM25 examples. Sources averaged 22.45 tokens among misses versus 19.58 among hits. Several indicators overlap.

* Multiple joins occurred on 23 of 146 misses versus 2 of 71 hits. Multiple binders occurred on 36 versus 15 and closure on seven versus three.
* Generations exhausted the 96-token horizon on 6.4% of missed-input draws versus 2.8% of reached-input draws. Typing rates were 58.2% versus 70.7%.
* On 28 misses, CanDis recognized every observed accepted nonteacher key among at least three distinct keys. These finite observations cannot establish rigidity. Eighty misses triggered none of the diagnostic flags.

Across the three fresh full-cohort searches, B reached **135 distinct humans**, including **78 of the 146 historical misses**. Of those 78, 61 had a filtered hit. Standard reached 54 humans, 12 historical misses and six historical misses with a filtered hit. B reached 16/29 lts, 33/58 trash_rl and 86/130 trash_fol human inputs. These are descriptive unions across three runs. The [coverage table](human-coverage.tsv) counts successful seeds per input, with `NA` for ineligible arms.

### Feeding the last failed attempt back to untuned Qwen

The [diagnostic comparison](../diagnostic-feedback/) ran only on the 146 historical misses. It retained the original 12 or 13 neural attempts per input, giving each policy 1,854 model draws and 5,562 mutation slots per seed. Both arms began with the same BM25 prompt. After a failed neural attempt, the treatment could display that exact attempt and a compact reason such as a SAT counterexample or a CanDis collapse. This comparison tests the combined message. It cannot identify which tag helped or whether B would also benefit.

| Arm | Human hits by seed | Mean hits / 146 | Pairs | Filtered pairs | Typed | Repeats among typed | Wall s | SAT calls | CUDA s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 10, 7, 2 | 6.3 | 36.3 | 9.0 | 58.38% | 34.58% | 691 | 8,628 | 645 |
| Attempt and diagnostic | 21, 14, 8 | 14.3 | 74.0 | 40.3 | 57.48% | 29.06% | 730 | 10,840 | 668 |

The mean gain was **8.0 human inputs [3.3, 12.7]** and **31.3 filtered rewrites [11.0, 53.0]**. Across the three seeds, feedback reached 36 distinct inputs and the control reached 17. Eight inputs were common, 28 appeared only with feedback and nine only without it. This evidence concerns the selected human misses, with separate budgets and batching from the 409-input experiment.

## Verification and exceptions

Every credited spelling passed fresh native CanDis disagreement, teacher and normalized novelty exclusion, nonconstant SAT4J equivalence at scopes 3–5 and, for explicit cardinality on either endpoint, stress at 8/3, 8/4 and 16/4. A counterexample vetoes the normalized pair within the comparison. The full four-arm audit refuted 272 spellings and left five unresolved proposals uncredited. One typed double timeout in A on 7498 was rejected only after [a concrete SAT4J counterexample](../hard-residual/audit/incidents.json). Timeouts cannot earn credit.

A [higher-order solver failure](../hard-residual/recovery/incident.json) stopped B on seed 7499. The rerun charged that unsupported slot without credit or replacement. [All 19,643 saved slots matched](../hard-residual/recovery/replay.json), including 4,913 neural draws. The cost table charges the complete rerun and excludes the discarded partial attempt. The initial control search was registered before generation. The artifact filter was refined during that generation, before control classification and new training. The stricter Boolean sensitivity test and pooled group summaries are exploratory.

[Original replay](../next-native-audit/) · [Formal catalog](../escape-families/) · [Untuned control](../untuned-residual/) · [Training and four-arm comparison](../hard-residual/) · [Diagnostic follow-up](../diagnostic-feedback/) · [Cross-study coverage](coverage.json) · [Checksums](SHA256SUMS)
