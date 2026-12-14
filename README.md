# ACGN-4B

**When and how to use a local language model for Alloy rewrite search—studied across frozen ACGN/CanDis v3.6 and CanDis v3.7.**

Use expanded symbolic search when the goal is **one verified rewrite**; use a local four-billion-parameter model (`Qwen3.5-4B`, rank-16 NF4 QLoRA) paired with multi-hop mutation when the goal is **alternative representations beyond symbolic support**. Across nine matched hybrid searches on CanDis v3.7, **1,077 of 2,033 (53.0%) distinct strict rewrites** had a familiar symbolic intermediate on *every* recorded path—motivating a clean separation between **search admission** (keeping verified pivots available for further mutation and prompting) and **discovery credit** (scoring novelty against a conservative symbolic inventory).

> **Start here:** [Anonymous ACM paper (`paper/paper.pdf`)](paper/paper.pdf) · [Paper build & path audit (`paper/README.md`)](paper/README.md) · [Documentation index (`docs/README.md`)](docs/README.md) · [v3.7 Lean 4 proofs (`proofs/EscapeLawsV37.lean`)](proofs/EscapeLawsV37.lean) · [v3.6 Lean 4 proofs (`proofs/EscapeLaws.lean`)](proofs/EscapeLaws.lean) · [ACGN v3.7 pin](deps/acgn-v3.7.json)

---

## Headline Results (Frozen ACGN/CanDis v3.7, `f80b6012`)

All evaluations share **649 held-out Alloy predicates** (`lts` and `trash`: **303 human Alloy4Fun**, **346 synthetic**). Every credited rewrite must parse, type-check, differ from the source and known teacher answers after normalization, trigger explicit CanDis disagreement, pass SAT4J equivalence and polarity-witness checks at scopes 3–5, receive ACGN Rewarder credit, and survive larger-scope cardinality stress checks (`8/3`, `8/4`, `16/4`).

### 1. Coverage vs. Beyond-Symbolic Rewrite Diversity (Fresh Seeds `7497`–`7499`)

An initial zero-GPU two-stage CPU sweep solves **240 / 649** inputs (**86 / 303** human, 1,067 pairs, 11.3 min), leaving **409 CPU misses (217 human)**. Comparing the expanded symbolic generator directly on those 409 misses against matched local `Qwen3.5-4B` hybrid policies (5,192 neural draws + 15,576 mutation slots per seed, 733-example training-only BM25 bank, all-sampled token blocking):

| System / Policy (on 409 v3.7 CPU misses) | Typed | Repeats / typed | Verified pairs / seed | Verified human / 217 | **Strict pairs beyond 162k sym. / seed** | **Strict human / 217** | Canonical forms beyond sym. (332 inputs, union) | Wall s | SAT calls | CUDA s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Expanded symbolic (CPU, 1 run)** | — | — | 1,934 | **207** | 0 *(baseline)* | 0 *(baseline)* | 0 *(baseline)* | **279** | 43,006 *(104k w/ audit)* | **0** |
| **Untuned `Qwen3.5-4B`** | 57.7% | 38.1% | 289.7 | 29.3 | — *(49.7 Z3-filtered)* | — | — | 2,095 | 32,189 | 1,926 |
| **Standard RLOO** (v3.7, 706 updates) | 63.7% | 37.8% | 294.0 | 30.0 | — *(62.0 Z3-filtered)* | — | — | 2,362 | 32,311 | 2,192 |
| **Hard RLVR (Arm A, no demos)** | 68.4% | 40.0% | 320.0 | 32.0 | — *(71.3 Z3-filtered)* | — | — | 2,335 | 36,112 | 2,115 |
| **ReST + Hard RLVR (Arm B, diff. SFT parent)** | 83.7% | 53.6% | 636.7 | 73.7 | 186.3 *(541 pooled)* | — | 100 | 2,313 | 47,204 | 2,094 |
| **SFT-only parent** (2,732 multi-escape steps) | 47.1% | **28.4%** | 899.7 | **145.3** | 305.3 *(887 pooled)* | **83.0** *(150 pooled)* | 170 *(60.7/seed)* | 2,911 | 54,363 | 2,624 |
| **Exact RLVR child** (706 steps from SFT parent) | **83.2%** | 49.4% | 933.0 | 114.7 | 293.0 *(824 pooled)* | 67.3 *(123 pooled)* | 151 *(55.0/seed)* | 2,711 | 58,313 | 2,419 |
| **50/50 shared-frontier mix** (SFT + RLVR child) | 65.2% | 41.1% | **975.7** | 133.7 | **324.0** *(945 pooled)* | 76.3 *(137 pooled)* | **182** *(65.3/seed)* | **2,604** | 59,121 | **2,329** |

* **Symbolic search dominates first-solution coverage:** Combined with the initial CPU screen (`240` inputs / `86` human), the expanded symbolic generator reaches **581 / 649 inputs (89.5%)** and **293 / 303 human predicates (96.7%)** with zero GPU time—covering **all 325** inputs (`199` human) reached across all nine SFT/RLVR/mix searches ([expanded control](evidence/v3.7/expanded-control/README.md), [overlap check](paper/check_overlap.py)).
* **Multi-escape supervision unlocks beyond-symbolic rewrite diversity:** Untuned `Qwen3.5-4B` (`29.3` humans), Standard RLOO (`30.0`), and Hard RLVR without demonstrations (`32.0`) remain tightly clustered, whereas training on 2–4 Z3-audited alternatives per hard training input (`10,926` targets from `2,837` disjoint training inputs) lifts verified human coverage to **145.3 / 217** and yields **305.3** strict pairs/seed outside the conservative **162,918-key** two-step symbolic inventory ([followup controls](evidence/v3.7/followup-controls/README.md)).
* **Exact parent → child RLVR trades breadth for typing speed and depth:** Continuing 706 Hard-RLVR steps from the *exact* sealed SFT parent (`12eea0f5` → `4f5e47cf`) raised typing from `47.1% → 83.2%`, cut CUDA time by `205 s`, left total strict pairs statistically flat (`−12.3 [−63.3, +38.0]`), lowered direct pivots (`86.0 → 61.7`) and strict human coverage (`83.0 → 67.3`), and produced **776 / 824** strict pairs (`133 / 151` canonical forms) absent from every verified parent run ([exact continuation](evidence/v3.7/sft-rlvr/README.md)).
* **Alternating SFT and RLVR on a shared frontier leads at fixed draws, ties SFT at equal SAT calls:** Switching adapters turn-by-turn led on strict pairs on every seed (**324.0** vs. `305.3` SFT / `293.0` RLVR; `370` pairs absent from both solos, `182` via cross-adapter paths; both 95% CIs include zero), while SFT-only led strict human coverage on every seed (**83.0** vs. `76.3` / `67.3`). At a common cap of `52,655` SAT calls, the mix (`295.0`) and SFT (`295.3`) tied ([shared-frontier mix](evidence/v3.7/sft-mix/README.md)).
* **Keep familiar verified pivots available for search:** Across all 2,033 distinct strict pairs from the nine runs, **1,077 (53.0%)** relied on an intermediate already inside the 162,918-key symbolic inventory on *every* recorded path (`259 / 295` mutation-only human observations; [path audit](paper/render_paths.py)).
* **Diagnostic failure feedback (orthogonal prompting study):** On the 146 historical human CPU misses unreached across the first 12 v3.7 runs, showing untuned `Qwen3.5-4B` its last failed attempt plus a compact verifier tag (`SAT counterexample` vs. `CanDis collapse`) more than doubled human hits (`6.3 → 14.3 / 146`, `+8.0 [+3.3, +12.7]`) and increased Z3-filtered rewrites **4.5×** (`9.0 → 40.3`; [diagnostic results](evidence/v3.7/diagnostic-feedback/README.md)).
* **Formal Z3 & Lean 4 law lifting:** Auditing the 1,416 surviving pairs from the initial 12 v3.7 runs separated **309** nontrivial isolated-CanDis escapes (`220` unconditional, `89` guarded) from 1,107 low-value artifacts, with 14 arbitrary-arity theorems mechanized in [proofs/EscapeLawsV37.lean](proofs/EscapeLawsV37.lean) ([catalog](evidence/v3.7/escape-families/README.md), [Lean controls](evidence/v3.7/escape-laws-lean/README.md)).

---

## Earlier Baseline & Cross-Release Studies (CanDis v3.6 → v3.7 RexGen Quotient)

### 1. All-Input Search vs. CPU-First Residual Routing (CanDis v3.6, `444c4079`)

| Pipeline / Policy | Cohort / Budget | Surviving Rewrites | Inputs Hit / 649 | Human Hit / 303 | Wall Time | GPU Stream (s) | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Symbolic, 1-hop (no repeats) | All 649 @ 32 slots | 282 | 208 | 72 | 7.7 min | 0 | [Frontier results](evidence/v3.6/frontier/results.md) |
| Symbolic, multi-hop (no repeats) | All 649 @ 32 slots | 1,065 | 208 | 72 | 10.2 min | 0 | [Frontier results](evidence/v3.6/frontier/results.md) |
| Hybrid, BM25 frontier (ordered) | All 649 @ 32 slots | 1,110 | 250 | 105 | 50.0 min | 2,321 | [Frontier results](evidence/v3.6/frontier/results.md) |
| **CPU-only two-stage screen** | Multi-hop + 29 s full-root | **1,100** | **243** | **87** | **10.8 min** | **0** | [CPU audit](evidence/v3.6/full-menu-406/cpu-audit/summary.json) |
| **CPU-first + Standard RLOO (all-sampled)** | 5,192 probes on 406 misses (seed 7493) | **1,402** | **293** | **121** | **49.0 min** | **2,145** | [406-input results](evidence/v3.6/full-menu-406/results.md) |
| **CPU-first + Escape RLOO (all-sampled)** | 5,192 probes on 406 misses (seed 7493) | **1,478** | **302** | **125** | **48.9 min** | **2,133** | [406-input results](evidence/v3.6/full-menu-406/results.md) |

Exhausting zero-GPU symbolic search first and redirecting all 5,192 neural probes onto CPU misses with all-sampled token blocking (cutting typed repeats from `59.0% → 37–38%`) strictly Pareto-dominates the all-input hybrid across inputs, human reach, rewrites, wall time, and GPU seconds.

### 2. Three-Seed Replication & CanDis v3.6 → v3.7 Transfer (`7494`–`7496`)

CanDis v3.7 (`f80b6012`) adds Lean-proved, guarded generalizations of RexGen's static relational-algebra rules (Wang et al., ABZ 2018). Replaying v3.6 winners under v3.7 absorbed `47 / 1,100` (4.3%) CPU pairs and only **`35 / 1,128` (3.1%)** neural-residual pairs (`96.9%` survived; `733 / 740` BM25 examples retained; [transfer summary](evidence/v3.7/full-menu-multiseed/transfer/summary.json)).

| Matched 3-Seed Suite (`7494`–`7496`) | Residual Cohort | Standard Mean (Pairs / Human) | Escape Mean (Pairs / Human) | Escape − Standard (95% CI) | Pooled Residual Human (+ CPU / 303) | Cardinality (`#`) Refuted | Evidence |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| **CanDis v3.6** (v3.6-trained adapters) | 406 misses (216 human) | 292.0 / 35.0 | 297.7 / 32.7 | `+5.7` (`[-36.7, +46.7]`) / `−2.3` (`[-6.7, +2.3]`) | **71 / 216** (**158 / 303**) | 121 / 122 (99.2%) | [v3.6 multi-seed](evidence/v3.6/full-menu-multiseed/results.md) |
| **CanDis v3.7 transfer** (v3.6-trained adapters) | 409 misses (217 human) | 279.3 / 32.0 | 273.0 / 30.0 | `−6.3` (`[-48.0, +33.7]`) / `−2.0` (`[-6.3, +2.3]`) | **66 / 217** (**152 / 303**) | 108 / 108 (100%) | [v3.7 transfer](evidence/v3.7/full-menu-multiseed/results.md) |
| **CanDis v3.7 retrained** (fresh v3.7-trained adapters) | 409 misses (217 human) | 284.3 / 30.3 | 291.3 / 30.7 | `+7.0` (`[-37.0, +50.7]`) / `+0.3` (`[-4.3, +5.3]`) | **66 / 217** (**152 / 303**) | 147 / 147 (100%) | [v3.7 retrained](evidence/v3.7/trained-multiseed/results.md) |

Across all 18 runs, Escape RLOO showed no consistent edge over Standard RLOO, while larger-scope checks exposed a **99.7% (376 / 377)** bounded cardinality wraparound false-positive rate (motivating the online `#` gate used in the hard-residual training runs). In the v3.6 666-pair audit ([escape-families](evidence/v3.6/escape-families/results.md)), Z3 proved 404 unconditional and 160 declaration-dependent equivalences, CanDis anti-unification extracted 32 declaration-free + 4 declaration-guarded multi-parent schemas, and representative laws were proved in [proofs/EscapeLaws.lean](proofs/EscapeLaws.lean).

---

## Quick Start (CPU Verification, No GPU Required)

Verify frozen SHA-256 manifests and run offline CPU recounts/audits using Git, Python 3.9+, and GNU `sha256sum`:

```bash
git clone https://github.com/University-of-Wild-Chicken/ACGN-4B.git
cd ACGN-4B

# 1. Verify sealed v3.6 and v3.7 evidence manifests
for d in \
  evidence/v3.6/frontier evidence/v3.6/full-menu-406 evidence/v3.6/full-menu-multiseed \
  evidence/v3.7/full-menu-multiseed evidence/v3.7/trained-multiseed \
  evidence/v3.7/escape-families evidence/v3.7/escape-laws-lean \
  evidence/v3.7/untuned-residual evidence/v3.7/hard-residual evidence/v3.7/diagnostic-feedback \
  evidence/v3.7/expanded-control evidence/v3.7/expanded-support evidence/v3.7/expanded-forms \
  evidence/v3.7/sft-only evidence/v3.7/followup-controls evidence/v3.7/sft-rlvr evidence/v3.7/sft-mix; do
  (cd "$d" && sha256sum -c --quiet SHA256SUMS)
done

# 2. Offline CPU checks (no JVM or GPU needed)
python3 paper/check_overlap.py
python3 evidence/v3.6/matched-706/recount.py
python3 scripts/fullmenu_multiseed_statistics.py | cmp - evidence/v3.6/full-menu-multiseed/statistics.json
python3 scripts/v37_search_stats.py --study evidence/v3.7/full-menu-multiseed
python3 scripts/v37_trained_stats.py --study evidence/v3.7/trained-multiseed
python3 scripts/replay_results.py
```

To build and verify the coexisting pinned **ACGN v3.6 and v3.7 JVM verifiers** (requires Linux, Git, Bash, Python 3, and JDK 17; pass a local ACGN checkout path to `acgn_fetch.sh` for offline setup):

```bash
# CanDis v3.6 verifier
scripts/acgn_fetch.sh
scripts/verifier_smoke.sh

# CanDis v3.7 verifier (coexists under build/v3.7/ and .deps/acgn-v3.7)
scripts/acgn_fetch.sh --v3.7
scripts/verifier_build_v37.sh
python3 scripts/v37_release_controls.py
```

The repository ships all **nine measured LoRA adapters**:
* **v3.6 adapters** (`ordered`, `rloo`, `escape-rloo`): [replication/adapters/](replication/adapters/README.md)
* **v3.7 adapters** (`rloo-all`, `escape-all`, `hard-a`, `hard-b`, `sft-only`, `sft-rlvr`): under [`evidence/v3.7/trained-multiseed/training/`](evidence/v3.7/trained-multiseed/results.md), [`evidence/v3.7/hard-residual/training/`](evidence/v3.7/hard-residual/README.md), [`evidence/v3.7/sft-only/training/`](evidence/v3.7/sft-only/README.md), and [`evidence/v3.7/sft-rlvr/training/`](evidence/v3.7/sft-rlvr/README.md).

Download the pinned `Qwen/Qwen3.5-4B` base snapshot separately for live GPU generation, training, or tokenizer-backed prompt replay ([docs/replication.md](docs/replication.md)).

---

## Documentation Guide

See [docs/README.md](docs/README.md) for the complete reading roadmap. Guides are grouped by task:

### CanDis v3.7 Hard-Residual Learning, Controls & Shared-Frontier Mixture (Main Paper)
* [docs/v37-next-round.md](docs/v37-next-round.md) — End-to-end guide to the v3.7 law catalog, Lean 4 proofs, embargo check, untuned control, hard CPU-miss training (`hard-a`, `hard-b`), and sensitivity curves.
* [docs/v37-followup.md](docs/v37-followup.md) — Expanded symbolic control (`293/303` human), 162,918-key two-step support census, canonical-digest inventory, and the sealed SFT-only replica.
* [docs/v37-sft-rlvr.md](docs/v37-sft-rlvr.md) — Exact parent-to-child causal comparison continuing 706 RLVR updates from the sealed SFT-only checkpoint (`12eea0f5` → `4f5e47cf`).
* [docs/v37-mix.md](docs/v37-mix.md) — Alternating the sealed SFT-only parent and its exact RLVR child on a shared frontier (`50/50 mix`), lineage tracing, and resource-capped comparisons.
* [docs/v37-diagnostic.md](docs/v37-diagnostic.md) — Covariate analysis of the 146 historically unreached human misses and paired verifier failure-feedback prompting on untuned `Qwen3.5-4B`.

### CanDis v3.7 Verifier Setup, Transfer & Initial Retraining
* [docs/v37-replication.md](docs/v37-replication.md) — Coexisting CanDis v3.7 (`f80b6012`) verifier build, repeated 649-input CPU screen (240 solved, 409 misses), and fixed-adapter transfer audit.
* [docs/v37-model-run.md](docs/v37-model-run.md) — Replaying the 733-example BM25 bank, six v3.7 transfer continuations, prompt replay audit, and the fail-closed seed-7495 double-timeout guard.
* [docs/v37-training.md](docs/v37-training.md) — Initial 706-update Standard RLOO and Escape RLOO training on CanDis v3.7 feedback and trajectory receipts.
* [docs/v37-trained-rloo.md](docs/v37-trained-rloo.md) — End-to-end initial v3.7 retraining, fixed-completion reward rescoring (`1/5,648` and `5/5,648`), and v3.6-vs-v3.7 checkpoint comparison.

### Findings, Formal Audits & CanDis v3.6 Reproduction
* [docs/escape-search.md](docs/escape-search.md) — Master CanDis v3.6 escape study: rule families, CPU-first residual routing (441 and 406 inputs), Escape RLOO, cardinality refutations, and three-seed replication.
* [docs/human-pivots.md](docs/human-pivots.md) — Gate-by-gate attrition explaining CanDis v3.6 absorption (`171/187` human draws) and synthetic wrapper stripping (`19/48` pivots).
* [docs/escape-families.md](docs/escape-families.md) — Unbounded Z3 classification of 666 v3.6 escape pairs, `StructuralAntiUnifier` schemas (`32 + 4`), and stress battery.
* [docs/verifier.md](docs/verifier.md) — Pinned ACGN v3.6 build inventory, five discovery gates, bounded scopes, and conservative normalization.
* [docs/replication.md](docs/replication.md) · [docs/symmetric-rlvr.md](docs/symmetric-rlvr.md) · [docs/hybrid.md](docs/hybrid.md) · [docs/full-menu-406-run.md](docs/full-menu-406-run.md) · [docs/full-menu-multiseed-run.md](docs/full-menu-multiseed-run.md) · [docs/results.md](docs/results.md) — Environment setup, v3.6 RLVR/hybrid reproduction, and historical pre-v3.6 archives.

---

## Repository Layout

| Path | Contents |
| --- | --- |
| [`paper/`](paper/README.md) | Anonymous ACM `sigconf` manuscript (*When and How to Use a Local Language Model for Alloy Rewrite Search*), deterministic figure/table/path generators, `Makefile`, and compiled [`paper.pdf`](paper/paper.pdf). |
| [`docs/`](docs/README.md) | Structured guides covering verification, findings, law lifting, v3.6 reproduction, and all v3.7 transfer, hard-residual, control, and shared-frontier studies. |
| [`rl/`](rl/) | Core QLoRA/RLVR trainer, verifier JVM bridges, conservative normalizer, mutation menus, trie decoder, BM25 retrieval, and unit tests. |
| [`scripts/`](scripts/) | Experiment runners, SAT4J/CUDA metering, v3.6 and v3.7 residual/multi-seed/SFT/mix harnesses, Z3/anti-unifier/Lean auditors, and replay scripts. |
| [`proofs/`](proofs/) | Arbitrary-arity Lean 4 proofs for representative CanDis escapes: [`EscapeLawsV37.lean`](proofs/EscapeLawsV37.lean) (14 v3.7 theorems) and [`EscapeLaws.lean`](proofs/EscapeLaws.lean) (v3.6 laws). |
| [`replication/`](replication/) | Masked corpus/schedules (`examples.jsonl.gz`, `train`, `heldout`), pinned `Qwen3.5-4B` manifest, and the three v3.6 LoRA adapters ([`adapters/`](replication/adapters/README.md)). |
| [`evidence/v3.7/`](evidence/v3.7/) | Hash-sealed CanDis v3.7 bundles: initial transfer (`full-menu-multiseed`) and retraining (`trained-multiseed`), Z3/Lean catalog (`escape-families`, `escape-laws-lean`), untuned/hard-residual (`untuned-residual`, `hard-residual`, `next-round`), diagnostic feedback (`diagnostic-feedback`), expanded symbolic controls (`expanded-control`, `expanded-support`, `expanded-forms`, `followup-controls`), exact SFT parent (`sft-only`), exact RLVR child (`sft-rlvr`), and 50/50 shared-frontier mix (`sft-mix`). |
| [`evidence/v3.6/`](evidence/v3.6/) | Hash-sealed v3.6 experiment ledgers (`matched-706`, `pivot-search-32`, `exploration-budgets`, `frontier`, `escape-families`, `escape-study`, `escape-training`, `full-menu-406`, `full-menu-multiseed`). |
| [`deps/`](deps/) | Pinned upstream ACGN release manifests: [`acgn.json`](deps/acgn.json) (v3.6, commit `444c4079`) and [`acgn-v3.7.json`](deps/acgn-v3.7.json) (v3.7, commit `f80b6012`). |

---

## Licenses & Provenance

* Code derived from ACGN retains its MIT license ([LICENSE](LICENSE)).
* The Qwen3.5-4B base model uses Apache License 2.0; its license and copyright notice accompany the bundled adapters ([replication/adapters/LICENSE-Qwen.txt](replication/adapters/LICENSE-Qwen.txt)).
* Dataset provenance (Alloy4Fun and NoviceAlloyStudy classified submissions) and third-party software details are documented in [docs/replication.md](docs/replication.md) and the pinned ACGN checkouts.
