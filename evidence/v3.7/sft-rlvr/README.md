# Does RLVR reduce novelty when it starts at the exact SFT checkpoint?

**The large drop in total novelty did not replicate.** The SFT parent averaged **305.3** strict rewrites beyond expanded symbolic support per seed. Its RLVR child averaged **293.0**, a 4.0% decrease. The paired difference was **−12.3** with a 95% interval of **[−63.3, +38.0]**. The sign changed across seeds. The data support a narrower finding. The model contributed fewer direct strict rewrites, and strict discoveries covered fewer human predicates on every seed. Mutation descendants offset about half of the direct loss.

[Registered design](design.json) · [Parent checkpoint](../sft-only/training/sft-only/adapter/) · [Child checkpoint](training/sft-rlvr/adapter/) · [Strict rewrite table](comparison/strict-escapes.tsv) · [Reproduction](../../../docs/v37-sft-rlvr.md)

## Matched results

Each policy received 5,192 neural draws and 15,576 mutation slots per seed on the same 409 CPU misses, including 217 human Alloy4Fun predicates. The parent searches come from the [sealed SFT-only study](../sft-only/). We trained one child and ran all three child searches. A direct pair was first promoted by the model in that run. The other pairs were first promoted by mutation. Human coverage counts an input once if it has at least one strict discovery beyond symbolic support.

| Seed | SFT strict | RLVR strict | Change | SFT direct | RLVR direct | SFT humans | RLVR humans |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7497 | 262 | 278 | +16 | 69 | 55 | 75 | 64 |
| 7498 | 321 | 271 | −50 | 83 | 65 | 85 | 67 |
| 7499 | 333 | 330 | −3 | 106 | 65 | 89 | 71 |
| **Mean** | **305.3** | **293.0** | **−12.3** | **86.0** | **61.7** | **83.0** | **67.3** |

Direct strict discoveries changed by **−24.3 [−38.7, −9.7]** per seed. Mutation descendants rose from 219.3 to 231.3, a gain of 12.0. Human coverage changed by **−15.7 [−26.0, −5.3]** out of 217. Across all inputs, strict coverage fell from 123.3 to 92.3 per seed. The [paired estimates](comparison/summary.json) use 10,000 percentile bootstrap draws, resampling the original human predicate and its synthetic variants together. The 409 inputs represent 232 such groups. Human-only coverage uses 217 groups. Intervals are pointwise and conditional on these checkpoints and three previously used search seeds. The experiment measures one training trajectory. It cannot estimate variability across independent training runs.

## What changed in search?

| Per-seed mean | SFT-only | After 706 updates |
|---|---:|---:|
| Well-typed model draws / 5,192 | 47.05% | 83.17% |
| Repeated normalized model outputs / typed draws | 28.43% | 49.40% |
| Verified nonteacher pairs outside CanDis | 899.7 | 933.0 |
| Human inputs with any verified pair / 217 | 145.3 | 114.7 |
| Verified pairs outside expanded symbolic support | 433.0 | 663.0 |
| Of these, passing the nontriviality and artifact checks | 311.7 | 327.0 |
| Of these, passing the additional strict filter | 305.3 | 293.0 |

RLVR yielded **230.0** more verified pairs outside symbolic support [142.7, 317.7] before the quality filters. Only **44.2%** survived both filters, versus **70.5%** for SFT. The strict count therefore stayed close even as the child found more verified pairs. Its surviving discoveries were concentrated on fewer inputs. The typed repeat rate uses normalized keys. The decoder blocked every previously sampled token sequence in both arms.

[Search audit](audit/summary.json) · [Per-input attribution](audit/per-input.jsonl.gz) · [Normalized records](comparison/novelty.jsonl.gz)

## Distinct discoveries across seeds

Deduplicating by input and normalized rewrite gives **887 parent** and **824 child** strict pairs, with **48 shared**. On the human subset, the child found **641** distinct strict pairs across **123** predicates. The parent found **571** across **150**. The child supplied 776 strict pairs absent even from the parent's full verified set. These are complementary results at two separate search budgets. Taking their union spends both budgets. Neither policy reached a predicate beyond the expanded generator's 341 verified inputs, including 207 human predicates.

The canonical-form sensitivity analysis restricts the comparison to the 332 inputs with complete symbolic canonicalization, including 174 human inputs. For these inputs it also excludes every candidate CanDis form in the expanded inventory and deduplicates by input and candidate form.

| Strict forms outside canonical support | 7497 | 7498 | 7499 | Mean | Three-seed union |
|---|---:|---:|---:|---:|---:|
| SFT-only | 47 | 58 | 77 | 60.7 | 170 |
| After RLVR | 66 | 43 | 56 | 55.0 | 151 |

The mean change was **−5.7 [−23.7, +10.3]**. Sixteen strict forms were shared. The child contributed **133** input–form pairs absent from every verified parent result. These counts measure distinct forms under the pinned canonicalizer. A single general law can explain multiple forms. [Canonical results](comparison/canonical-summary.json) · [Per-form decisions](comparison/canonical.jsonl.gz)

## Protocol and verification

The [child training receipt](training/sft-rlvr/report.json) records the same initial tensor SHA-256 as the [SFT replica](../sft-only/training/sft-only/report.json). We checked all 256 loaded LoRA tensors before optimization. The [earlier Hard B comparison](../followup-controls/) had a different supervised boundary and showed a mean change of −119.0. This continuation removes that parent mismatch. The reason for the difference between the two training trajectories remains open.

| Checkpoint identity | SHA-256 |
|---|---|
| Parent safetensors file | `79b8b4005a0602a9c76de464255982272e4fab09fd4b80861710d5ab244b881a` |
| Parent tensors and child initializer | `12eea0f50b94352e795782e6cca8adcc5b7a11bef4717866558df01605dfcf77` |
| Child safetensors file | `4f5e47cfd9d8276787df444751855e6e844ed1675fa23bdeac7a12e27131b7af` |

The original Hard B schedule, prompts, retrieval examples and 5,648 sampler seeds matched across 706 groups. The optimizer and repeat controller started fresh at the boundary. The frozen Qwen3.5-4B base, rank-16 NF4 QLoRA, AdamW learning rate 0.000001, temperature 0.8, group size eight, masked leave-one-out advantages, KL coefficient 0.02 and v3.7 rewards were unchanged. No extra SFT steps were run. All 706 updates had nonzero gradients. Independent [training replay](training-audit/summary.json) confirmed 240 credited keys across 204 groups, including 208 nontrivial keys. No rejected sample retained a positive advantage.

For evaluation, the joint audit replayed **5,441** spellings. It checked typing, teachers, normalized identity, non-vacuity, explicit CanDis v3.7 nonmembership, Rewarder and SAT4J at scopes 3–5. Cardinality-sensitive candidates received the additional 8/3, 8/4 and 16/4 scope and bitwidth checks. Across both policies 17 normalized pairs had counterexamples, 19 passed all additional bounds and 4,517 were outside that selection. All 2,699 surviving parent run-level pairs retained their prior eligibility.

Strict scoring excludes the expanded generator's **162,918** contextual keys, covering the original menu, the enumerated roots, descendants and fallback proposals, and all materialized proposals including those never scored. The first promoted spelling must satisfy the existing Z3 nontriviality and artifact filter. Whole-endpoint wrappers and purely propositional identities are also excluded. The results remain relative to this finite inventory and verifier. [Symbolic support](../expanded-support/) · [Full filtering procedure](../../../docs/v37-followup.md)

## Costs and recovery

| Mean online cost per seed | SFT-only | After RLVR |
|---|---:|---:|
| Wall seconds | 2,911.1 | 2,710.5 |
| CUDA stream seconds | 2,624.0 | 2,418.8 |
| SAT calls | 54,363.3 | 58,312.7 |

Search costs include startup. The separate RLVR continuation used 7,225.1 wall seconds, 7,005.7 CUDA stream seconds and 18,484 SAT calls. The [strict discovery curves](comparison/resource-curves.jsonl.gz) also allow descriptive truncation at the smallest final budget among the six runs. At 2,175.1 CUDA stream seconds, the parent and child averaged 252.3 and 277.7 strict pairs. At 52,655 SAT calls they averaged 295.3 and 269.7. These are separate resource comparisons, using unrounded caps, without charging training, the common CPU handoff or post-search verification.

Seed 7498 stopped on an unsupported higher-order quantifier after a CanDis error. The [incident record](recovery/incident.json) binds the existing rejection policy to the exact source and candidate ASTs and error. The full restart reproduced all 602 saved slots, including 158 neural draws and their prompts, tokens and exclusion masks. Slot 603 consumed one model draw with syntax credit only. It earned no discovery, correctness credit, pivot or replacement draw. All reported metrics use the single completed trajectory. The abandoned prefix used an additional 155.8 wall seconds, 130.1 CUDA stream seconds and 984 SAT calls through the last completed event. [Prefix cost](recovery/prefix-cost.json) · [Replay receipt](recovery/replay.json)
