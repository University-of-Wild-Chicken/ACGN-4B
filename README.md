# ACGN-4B

**Finding equivalences beyond an Alloy canonicalizer with local language models, multi-hop symbolic search, and formal law lifting.**

ACGN-4B investigates what still escapes mature e-graph-backed Alloy canonicalizers—**frozen ACGN/CanDis v3.6** (`444c4079`) and **CanDis v3.7** (`f80b6012`), where v3.7 additionally mechanizes in Lean 4 and integrates guarded generalizations of the static relational-algebra pruning catalog of **RexGen** (Wang et al., ABZ 2018). Across both canonicalizer releases, we measure whether a local four-billion-parameter model (`Qwen3.5-4B`, rank-16 NF4 QLoRA) supplies off-menu starting points ("pivots") where symbolic search stalls, how many discoveries lift to reusable formal laws, and how scarce GPU inference should be routed alongside zero-GPU symbolic search.

> **Start here:** [Anonymous ACM paper (`paper/paper.pdf`)](paper/paper.pdf) · [Documentation index (`docs/README.md`)](docs/README.md) · [Lean 4 law proofs (`proofs/EscapeLaws.lean`)](proofs/EscapeLaws.lean) · [ACGN v3.6 pin (`deps/acgn.json`)](deps/acgn.json) · [ACGN v3.7 pin (`deps/acgn-v3.7.json`)](deps/acgn-v3.7.json)

---

## What does the model add beyond the expanded generator?

The [revised paper](paper/paper.pdf) compares input coverage, distinct rewrites and reusable laws. Across the nine matched searches, the supervised model, its RLVR child and their mixture collectively reached 325 inputs, including 199 human inputs. The [expanded symbolic generator](evidence/v3.7/expanded-control/) reached all 325 at its own search budget. The [worked example and overlap check](paper/check_overlap.py) show how the mixture still supplied two new expressions for one familiar law.

## Alternating SFT and RLVR on a shared frontier

At 5,192 neural draws per seed, the 50/50 mix averaged **324.0 strict rewrites** beyond expanded symbolic support. SFT alone averaged 305.3 and its RLVR child averaged 293.0. The mix led on each of three seeds, although both paired intervals for the gains include zero. **SFT covered the most human predicates** at the strict threshold, averaging 83.0 of 217 versus 76.3 for the mix and 67.3 for RLVR. At 52,655 SAT calls, the mix and SFT averaged 295.0 and 295.3 strict rewrites respectively.

[Results and costs](evidence/v3.7/sft-mix/) · [Per-rewrite table](evidence/v3.7/sft-mix/comparison/strict-escapes.tsv) · [Reproduction](docs/v37-mix.md)

## Continuing RLVR from the exact SFT parent

After 706 matched updates, strict rewrites beyond expanded symbolic support averaged **293.0** per seed versus **305.3** for the SFT parent. The paired change of **−12.3** had a 95% interval of **[−63.3, +38.0]**. Direct model discoveries fell from 86.0 to 61.7, while mutation descendants rose from 219.3 to 231.3. Strict human coverage fell on every seed. Both policies used 5,192 neural draws per seed on the same 409 inputs.

[Paired results](evidence/v3.7/sft-rlvr/) · [Strict rewrites](evidence/v3.7/sft-rlvr/comparison/strict-escapes.tsv) · [Child checkpoint](evidence/v3.7/sft-rlvr/training/sft-rlvr/adapter/) · [Reproduction](docs/v37-sft-rlvr.md)

## Two follow-up controls on v3.7

The expanded symbolic generator alone reached **207 of 217 human CPU misses**. The SFT-only replica and Hard B added rewrites on already reached inputs. Across the same three seeds the replica found **887** distinct rewrites outside the expanded generator after strict filtering. Hard B found **541**. Only 19 were shared. The supervised replica used the original recipe with numerically different weights, so the contrast includes training variation.

[Control results](evidence/v3.7/followup-controls/) · [Strict rewrites](evidence/v3.7/followup-controls/strict-escapes.tsv) · [SFT-only checkpoint](evidence/v3.7/sft-only/training/sft-only/adapter/) · [Reproduction](docs/v37-followup.md)

## Learning from hard CPU misses on v3.7

On three fresh search seeds, Qwen3.5-4B trained on multiple verified demonstrations per hard training input and then on live verifier rewards reached **73.7 of 217 human CPU misses** per run. Standard RLOO reached **30.0**. The paired 95% interval for the gain was **32.7 to 54.7 inputs**. The demonstration stage used mostly symbolic examples. Search used 46% more SAT calls and had a higher typed repeat rate. A separate test of failure feedback on 146 historical misses also improved coverage.

[Four-phase results and resource curves](evidence/v3.7/next-round/) · [Reproduction guide](docs/v37-next-round.md) · [Formal catalog](evidence/v3.7/escape-families/) · [Lean proofs](proofs/EscapeLawsV37.lean)

## Headline Results

All evaluations share **649 held-out Alloy predicates** (`lts` and `trash`: **303 human Alloy4Fun**, **346 synthetic**). Every credited rewrite must parse, type-check, differ from the input and known teacher answers after normalization, trigger explicit CanDis disagreement, pass SAT4J equivalence and polarity-witness checks at scopes 3–5, and receive ACGN Rewarder credit. Post-search audits re-check all explicit cardinality (`#`) spellings at scope/bitwidth `8/3`, `8/4`, and `16/4`.

### 1. All-Input Search vs. CPU-First Residual Routing (CanDis v3.6)

| Pipeline / Policy | Cohort / Budget | Surviving Rewrites | Inputs Hit / 649 | Human Hit / 303 | Wall Time | GPU Stream (s) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Symbolic, 1-hop (no repeats) | All 649 @ 32 slots | 282 | 208 | 72 | 7.7 min | 0 | [Frontier results](evidence/v3.6/frontier/results.md) |
| Symbolic, multi-hop (no repeats) | All 649 @ 32 slots | 1,065 | 208 | 72 | 10.2 min | 0 | [Frontier results](evidence/v3.6/frontier/results.md) |
| Hybrid, BM25 frontier (ordered) | All 649 @ 32 slots | 1,110 | 250 | 105 | 50.0 min | 2,321 | [Frontier results](evidence/v3.6/frontier/results.md) |
| **CPU-only two-stage screen** | Multi-hop + 29 s full-root | **1,100** | **243** | **87** | **10.8 min** | **0** | [CPU audit](evidence/v3.6/full-menu-406/cpu-audit/summary.json) |
| **CPU-first + Standard RLOO (all-sampled)** | 5,192 probes on 406 misses (seed 7493) | **1,402** | **293** | **121** | **49.0 min** | **2,145** | [406-input results](evidence/v3.6/full-menu-406/results.md) |
| **CPU-first + Escape RLOO (all-sampled)** | 5,192 probes on 406 misses (seed 7493) | **1,478** | **302** | **125** | **48.9 min** | **2,133** | [406-input results](evidence/v3.6/full-menu-406/results.md) |

* **Strict Pareto dominance:** Exhausting zero-GPU symbolic search first and redirecting all 5,192 neural probes onto the **406 CPU misses** (with all-sampled token blocking, cutting neural typed repeats from **59.0% → 37–38%**) beats the all-input frontier hybrid simultaneously on inputs reached (+43 to +52), human inputs (+16 to +20), surviving rewrites (+292 to +368), wall time, and GPU seconds.

### 2. Three-Seed Replication & CanDis v3.7 Rebasing (RexGen Quotient)

CanDis v3.7 (`f80b6012`, `canonical-alloy-pipeline-v45-projected-support`) adds Lean-proved, guarded generalizations of RexGen's static relational-algebra rules (set containment/difference, product/join/converse distribution, closure/transitivity, and carrier-guarded endpoint support). We evaluated both all-sampled RLOO policies across **three pre-registered matched suites** (seeds `7494`–`7496`, 5,192 neural probes + 15,576 mutations per arm per seed; **18 matched residual runs** total):

| Matched 3-Seed Suite (`7494`–`7496`) | Residual Cohort | Standard Mean (Pairs / Human) | Escape Mean (Pairs / Human) | Escape − Standard (95% CI) | Pooled Residual Human (+ CPU / 303) | Cardinality (`#`) Refuted | Evidence |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| **CanDis v3.6** (v3.6-trained adapters) | 406 misses (216 human) | 292.0 / 35.0 | 297.7 / 32.7 | `+5.7` (`[-36.7, +46.7]`) / `−2.3` (`[-6.7, +2.3]`) | **71 / 216** (**158 / 303**) | 121 / 122 (99.2%) | [v3.6 multi-seed](evidence/v3.6/full-menu-multiseed/results.md) |
| **CanDis v3.7 transfer** (v3.6-trained adapters) | 409 misses (217 human) | 279.3 / 32.0 | 273.0 / 30.0 | `−6.3` (`[-48.0, +33.7]`) / `−2.0` (`[-6.3, +2.3]`) | **66 / 217** (**152 / 303**) | 108 / 108 (100%) | [v3.7 transfer](evidence/v3.7/full-menu-multiseed/results.md) |
| **CanDis v3.7 retrained** (fresh v3.7-trained adapters) | 409 misses (217 human) | 284.3 / 30.3 | 291.3 / 30.7 | `+7.0` (`[-37.0, +50.7]`) / `+0.3` (`[-4.3, +5.3]`) | **66 / 217** (**152 / 303**) | 147 / 147 (100%) | [v3.7 retrained](evidence/v3.7/trained-multiseed/results.md) |

* **96.9% of neural escapes survive the RexGen relational-algebra quotient:** Replaying archived v3.6 winners under CanDis v3.7 absorbed **47 of 1,100 (4.3%)** CPU pairs (leaving 240/649 CPU-solved, 86/303 human, 1,067 fresh pairs in 11.3 min with 0 GPU s) and only **35 of 1,128 (3.1%)** surviving v3.6 neural-residual pairs (across 3 human inputs), leaving **1,093 (96.9%)** outside v3.7 and **733 of 740 (99.1%)** BM25 training examples intact ([transfer summary](evidence/v3.7/full-menu-multiseed/transfer/summary.json)).
* **Unsaturated human tail beyond v3.7:** Even after quotienting out RexGen algebra, a local 4B model reaches **30–32** human CPU misses per seed and **66 of 217** pooled across six continuations in both v3.7 suites—pushing cumulative Alloy4Fun coverage past half (**152 / 303** with CPU; **158 / 303** on v3.6).
* **Search routing and multi-seed probing beat single-seed RLVR reward shaping:** The seed-7493 Escape-RLOO lead (`+76` pairs) failed to replicate consistently across any three-seed suite (`+5.7`, `−6.3`, `+7.0` pairs; `−2.3`, `−2.0`, `+0.3` human inputs; all CIs spanning zero). Retraining both RLOO policies from untuned `Qwen3.5-4B` on v3.7 yielded identical training discoveries (**81 vs. 81**), identical direct neural discoveries across all three seeds (**209 vs. 209**), and no significant shift over v3.6-trained weights (`+5.0` Standard / `+18.3` Escape, CIs spanning zero)—explained by fixed-completion rescoring, where v3.7 changed only **1 / 5,648** Standard and **5 / 5,648** Escape training rewards.

### 3. Rule Generalization, Lean 4 Proofs & the Cardinality Wraparound Trap

Auditing the **666** v3.6 frontier hybrid-only and human neural off-menu pairs (185 inputs, 151 Alloy4Fun parents) with Z3 first-order queries, CanDis `StructuralAntiUnifier`, Lean 4, and larger-scope (`8/3`, `8/4`, `16/4`) stress tests showed:

* **404 unconditional** (non-guard) and **160 declaration-dependent** equivalences discharged by unbounded Z3 proofs, plus **55 vacuous-guard** variants isolated.
* **32 declaration-free** (60 pairs / 37 parents) and **4 declaration-guarded** (9 pairs / 6 parents) multi-parent schemas proved by anti-unification, with representative arbitrary-arity laws mechanized in [proofs/EscapeLaws.lean](proofs/EscapeLaws.lean).
* **99.7% bounded cardinality trap:** Larger-scope checks refuted **24 / 24** cardinality-bearing pairs in the 666-pair audit and **376 / 377 (99.7%)** cardinality spellings across all 18 multi-seed v3.6/v3.7 runs (`no R ↔ #R = 0` wrapping modulo 8 and 16 under Alloy's signed bitwidths)—enough to flip seed 7496 on v3.7 transfer from `+18` raw to `−11` surviving. [Escape-family catalog](evidence/v3.6/escape-families/results.md) · [Human pivot diagnosis](docs/human-pivots.md)

---

## Quick Start (CPU Verification, No GPU Required)

Verify frozen SHA-256 receipts and run offline CPU recounts/statistics across both v3.6 and v3.7 using Git, Python 3.9+, and GNU `sha256sum`:

```bash
git clone https://github.com/University-of-Wild-Chicken/ACGN-4B.git
cd ACGN-4B

# 1. Verify frozen v3.6 and v3.7 evidence manifests
(cd evidence/v3.6/frontier && sha256sum -c SHA256SUMS)
(cd evidence/v3.6/full-menu-406 && sha256sum -c SHA256SUMS)
(cd evidence/v3.6/full-menu-multiseed && sha256sum -c SHA256SUMS)
(cd evidence/v3.7/full-menu-multiseed && sha256sum -c SHA256SUMS)
(cd evidence/v3.7/trained-multiseed && sha256sum -c SHA256SUMS)

# 2. Offline CPU recounts and paired statistics (no JVM or GPU needed)
python3 evidence/v3.6/matched-706/recount.py
python3 scripts/fullmenu_multiseed_statistics.py | cmp - evidence/v3.6/full-menu-multiseed/statistics.json
python3 scripts/v37_search_stats.py --study evidence/v3.7/full-menu-multiseed
python3 scripts/v37_trained_stats.py --study evidence/v3.7/trained-multiseed
python3 scripts/replay_results.py
```

To build and smoke-test the pinned **ACGN v3.6 and v3.7 JVM verifiers** (requires Linux, Git, Bash, Python 3, and JDK 17; pass a local ACGN checkout path to `acgn_fetch.sh` for offline setup):

```bash
# CanDis v3.6 verifier
scripts/acgn_fetch.sh
scripts/verifier_smoke.sh

# CanDis v3.7 verifier (coexists under build/v3.7/ and .deps/acgn-v3.7)
scripts/acgn_fetch.sh --v3.7
scripts/verifier_build_v37.sh
python3 scripts/v37_release_controls.py
```

The repository ships all five measured LoRA adapters: the three v3.6 adapters (`ordered`, `rloo`, `escape-rloo` in [replication/adapters/](replication/adapters/README.md)) and the two freshly v3.7-trained adapters (`rloo-all`, `escape-all` under [`evidence/v3.7/trained-multiseed/training/`](evidence/v3.7/trained-multiseed/results.md)). Download the pinned `Qwen/Qwen3.5-4B` base snapshot separately for live GPU generation or training ([docs/replication.md](docs/replication.md)).

---

## Documentation Guide

See [docs/README.md](docs/README.md) for the complete reading roadmap. Guides are grouped by task:

### Findings & Diagnostic Studies
* [docs/escape-search.md](docs/escape-search.md) — End-to-end CanDis escape study: rule families, CPU-first residual search (441 and 406 inputs), Escape RLOO, cardinality refutations, and v3.6 three-seed replication.
* [docs/human-pivots.md](docs/human-pivots.md) — Gate-by-gate attrition explaining why CanDis v3.6 absorbed 171/187 equivalent human draws and why wrapper stripping accounted for 19/48 synthetic pivots.
* [docs/escape-families.md](docs/escape-families.md) — Methodology and CPU Z3/JVM reproduction for the 666-pair unbounded classification, anti-unification, and stress battery.
* [docs/results.md](docs/results.md) — Historical pre-v3.6 archive (`9551f35d`), CPU ledger replay, retrieval comparisons, and feedback-selected LoRA edit reconstruction.

### Verifier Setup & CanDis v3.6 Reproduction
* [docs/verifier.md](docs/verifier.md) — Frozen ACGN v3.6 build inventory, five discovery gates, bounded scopes, and conservative normalization.
* [docs/replication.md](docs/replication.md) — GPU/Python environment setup, pinned `Qwen3.5-4B` acquisition, corpus regeneration, and the matched four-arm 706-update recipe.
* [docs/symmetric-rlvr.md](docs/symmetric-rlvr.md) — Symmetric leave-one-out RLVR + KL training (`all-verified` vs. `candis-escape`), evaluation, and independent audit packaging.
* [docs/hybrid.md](docs/hybrid.md) — Live BM25 frontier-conditioned search, token-trie masking, training-bank rebuilding, and historical retrieval replays.
* [docs/full-menu-406-run.md](docs/full-menu-406-run.md) — Reproducing the two-stage CPU sweep and full 5,192-draw neural reallocation on the 406 CPU misses.
* [docs/full-menu-multiseed-run.md](docs/full-menu-multiseed-run.md) — Reproducing the pre-registered v3.6 three-seed replication (`7494`–`7496`) and prompt/mask replay audit.

### CanDis v3.7 (RexGen Quotient) Transfer & Retraining
* [docs/v37-replication.md](docs/v37-replication.md) — Building the coexisting CanDis v3.7 verifier, re-running the 649-input CPU screen (240 solved, 409 residual), transfer audit, and end-to-end v3.7 matched search.
* [docs/v37-model-run.md](docs/v37-model-run.md) — Replaying the 733-example BM25 bank, six v3.7 transfer continuations with fixed v3.6 adapters, prompt replay audit, and the fail-closed seed-7495 timeout recovery.
* [docs/v37-training.md](docs/v37-training.md) — Training Standard RLOO and Escape RLOO from untuned `Qwen3.5-4B` on CanDis v3.7 feedback, checkpoint recovery, and initialization/trajectory receipts.
* [docs/v37-trained-rloo.md](docs/v37-trained-rloo.md) — End-to-end recipe combining v3.7 retraining, 409-input three-seed evaluation, fixed-completion reward rescoring, cardinality audit, and v3.6-vs-v3.7 checkpoint comparison.

---

## Repository Layout

| Path | Contents |
| --- | --- |
| [`paper/`](paper/README.md) | Anonymous ACM `sigconf` LaTeX source covering both v3.6 and v3.7, evidence-driven table/figure generators, `Makefile`, and compiled [`paper.pdf`](paper/paper.pdf). |
| [`docs/`](docs/README.md) | Structured guides covering verification, findings, law lifting, v3.6 reproduction, and v3.7 transfer/retraining. |
| [`rl/`](rl/) | Core QLoRA/RLVR trainer, verifier JVM bridges, conservative normalizer, mutation menus, trie decoder, BM25 retrieval, and unit tests. |
| [`scripts/`](scripts/) | Experiment runners, SAT4J/CUDA metering, v3.6 and v3.7 residual/multi-seed harnesses, escape-family Z3/anti-unifier auditors, and replay scripts. |
| [`proofs/`](proofs/EscapeLaws.lean) | Arbitrary-arity Lean 4 proofs for representative CanDis escape laws. |
| [`replication/`](replication/) | Masked corpus/schedules, pinned `Qwen3.5-4B` manifest, and the three v3.6 LoRA adapters ([`adapters/`](replication/adapters/README.md)). |
| [`evidence/v3.6/`](evidence/v3.6/) | Hash-sealed v3.6 experiment ledgers (`matched-706`, `pivot-search-32`, `exploration-budgets`, `frontier`, `escape-families`, `escape-study`, `escape-training`, `full-menu-406`, `full-menu-multiseed`). |
| [`evidence/v3.7/`](evidence/v3.7/) | Hash-sealed v3.7 transfer (`full-menu-multiseed`) and v3.7-retrained (`trained-multiseed`, including both trained adapters) ledgers, transfer audits, timeout recovery records, and statistical reports. |
| [`deps/`](deps/) | Pinned upstream ACGN release manifests: [`acgn.json`](deps/acgn.json) (v3.6, commit `444c4079`) and [`acgn-v3.7.json`](deps/acgn-v3.7.json) (v3.7, commit `f80b6012`). |

---

## Licenses & Provenance

* Code derived from ACGN retains its MIT license ([LICENSE](LICENSE)).
* The Qwen3.5-4B base model uses Apache License 2.0; its license and copyright notice accompany the bundled adapters ([replication/adapters/LICENSE-Qwen.txt](replication/adapters/LICENSE-Qwen.txt)).
* Dataset provenance (Alloy4Fun and NoviceAlloyStudy classified submissions) and third-party software details are documented in [docs/replication.md](docs/replication.md) and the pinned ACGN checkouts.
