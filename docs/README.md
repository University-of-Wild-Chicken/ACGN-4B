# ACGN-4B Documentation Index

This directory contains all technical guides for understanding, auditing, and reproducing ACGN-4B across **frozen ACGN/CanDis v3.6** (`444c4079`) and **CanDis v3.7** (`f80b6012`, which adds Lean-proved, guarded generalizations of the RexGen ABZ'18 relational-algebra rewrite catalog).

## Choose Your Path

* **Want the main research narrative?** Read the [anonymous ACM manuscript](../paper/paper.pdf) ([build guide and path audit](../paper/README.md)), then explore the [50/50 shared-frontier study](../evidence/v3.7/sft-mix/), [exact SFT → RLVR continuation](../evidence/v3.7/sft-rlvr/), and [expanded symbolic & SFT-only controls](../evidence/v3.7/followup-controls/).
* **Want to verify claims on CPU (no GPU)?** Build the v3.6 verifier via [verifier.md](verifier.md) (and v3.7 via [v37-replication.md](v37-replication.md)), run the Z3/Lean law checks in [v37-next-round.md](v37-next-round.md) or [escape-families.md](escape-families.md), or replay archived ledgers via [v37-mix.md](v37-mix.md) and [results.md](results.md).
* **Want to reproduce the v3.7 hard-residual training, controls, and diagnostic feedback?** Follow [v37-next-round.md](v37-next-round.md), [v37-followup.md](v37-followup.md), [v37-sft-rlvr.md](v37-sft-rlvr.md), [v37-mix.md](v37-mix.md), and [v37-diagnostic.md](v37-diagnostic.md).
* **Want to reproduce the earlier v3.6 and initial v3.7 rebase studies?** Set up the GPU stack via [replication.md](replication.md), then follow [symmetric-rlvr.md](symmetric-rlvr.md), [full-menu-406-run.md](full-menu-406-run.md), [full-menu-multiseed-run.md](full-menu-multiseed-run.md), and [v37-replication.md](v37-replication.md) / [v37-trained-rloo.md](v37-trained-rloo.md).

## Guide Directory

### 1. CanDis v3.7 Hard-Residual Learning, Controls & Shared-Frontier Mixture (Main Paper)

| Guide | What it covers | Key evidence |
| --- | --- | --- |
| [v37-next-round.md](v37-next-round.md) | Formal Z3/artifact audit of 1,416 v3.7 escapes, 14 Lean 4 theorems, embargo audit, untuned control, hard CPU-miss training (`hard-a`, `hard-b`), and sensitivity curves. | [`next-round/`](../evidence/v3.7/next-round/), [`escape-families/`](../evidence/v3.7/escape-families/), [`hard-residual/`](../evidence/v3.7/hard-residual/), [`proofs/EscapeLawsV37.lean`](../proofs/EscapeLawsV37.lean) |
| [v37-followup.md](v37-followup.md) | Expanded symbolic generator control (`341/409`, `207/217` human), conservative 162,918-key symbolic support, canonical-digest inventory, and the sealed SFT-only replica. | [`followup-controls/`](../evidence/v3.7/followup-controls/), [`expanded-control/`](../evidence/v3.7/expanded-control/), [`sft-only/`](../evidence/v3.7/sft-only/) |
| [v37-sft-rlvr.md](v37-sft-rlvr.md) | Exact parent-to-child continuation: 706 Hard-RLVR steps directly from the sealed SFT-only checkpoint (`12eea0f5` → `4f5e47cf`), credit replay, and paired novelty audit. | [`sft-rlvr/`](../evidence/v3.7/sft-rlvr/), [`strict-escapes.tsv`](../evidence/v3.7/sft-rlvr/comparison/strict-escapes.tsv) |
| [v37-mix.md](v37-mix.md) | Alternating the sealed SFT-only parent and its exact RLVR child on a shared frontier (`50/50 mix`, 2,596 draws each), cross-adapter lineage tracing, and equal-SAT comparisons. | [`sft-mix/`](../evidence/v3.7/sft-mix/), [`lineage.json`](../evidence/v3.7/sft-mix/lineage.json) |
| [v37-diagnostic.md](v37-diagnostic.md) | Difficulty covariates on the 146 historically unreached human misses and paired verifier failure-feedback prompting (`SAT counterexample` / `CanDis collapse`) on untuned `Qwen3.5-4B`. | [`diagnostic-feedback/`](../evidence/v3.7/diagnostic-feedback/) |

### 2. CanDis v3.7 Verifier Setup, Transfer & Initial Retraining

| Guide | What it covers | Compute required |
| --- | --- | --- |
| [v37-replication.md](v37-replication.md) | Coexisting CanDis v3.7 (`f80b6012`) verifier build, cross-version controls, repeated 649-input CPU screen (240 solved / 409 misses), fixed-trajectory transfer audit (96.9% neural survival), and full matched search orchestration. | CPU + JDK 17 (verifier/CPU/audits); 1× GPU (search) |
| [v37-model-run.md](v37-model-run.md) | Requalifying the 733/740 BM25 bank under v3.7, replaying the six fixed-adapter residual continuations (`7494`–`7496`), prompt-comparison receipts, and the fail-closed seed-7495 double-timeout recovery guard. | 1× NVIDIA GPU + JDK 17 |
| [v37-training.md](v37-training.md) | Initial Standard RLOO and Escape RLOO training from untuned `Qwen3.5-4B` under v3.7 feedback (706 updates each), checkpoint `--resume` / `--seal-only`, and paired initialization/trajectory diagnostics. | 1× NVIDIA GPU + JDK 17 |
| [v37-trained-rloo.md](v37-trained-rloo.md) | End-to-end initial v3.7 retraining and 409-input three-seed evaluation, fixed-completion reward rescoring (`1/5,648` and `5/5,648` changed), cardinality audit (`147/147` refuted), and v3.6-vs-v3.7 checkpoint comparison. | 1× NVIDIA GPU + JDK 17 |

### 3. Findings, Diagnostics & Formal Law Audits (CanDis v3.6)

| Guide | What it covers | Key evidence |
| --- | --- | --- |
| [escape-search.md](escape-search.md) | Master summary of CanDis v3.6 escape families, CPU-first residual routing (441 and 406 inputs), all-sampled blocking, Escape RLOO, cardinality refutations, and v3.6 three-seed replication. | [`escape-study/`](../evidence/v3.6/escape-study/results.md), [`full-menu-406/`](../evidence/v3.6/full-menu-406/results.md), [`full-menu-multiseed/`](../evidence/v3.6/full-menu-multiseed/results.md) |
| [human-pivots.md](human-pivots.md) | Gate-by-gate attrition on 303 human vs. 346 synthetic predicates, CanDis v3.6 absorption (`171/187` valid human draws), and the controlled synthetic wrapper probe. | [`pivot-attrition.json`](../evidence/v3.6/frontier/pivot-attrition.json), [`guard-probe.json`](../evidence/v3.6/frontier/guard-probe.json) |
| [escape-families.md](escape-families.md) | Unbounded Z3 classification of 666 v3.6 escape pairs, `StructuralAntiUnifier` schema extraction (`32 + 4` proved templates), Lean 4 links, and cardinality/closure stress checks. | [`escape-families/results.md`](../evidence/v3.6/escape-families/results.md), [`proofs/EscapeLaws.lean`](../proofs/EscapeLaws.lean) |
| [results.md](results.md) | Historical pre-v3.6 experiment archive (`9551f35d`), CPU ledger replay, fresh v3.6 positive recheck, retrieval ranker comparisons, and feedback-selected LoRA edit reconstruction. | [`evidence/historical/`](../evidence/historical/manifest.json), [`evidence/feedback-ablation/`](../evidence/feedback-ablation/provenance.json) |

### 4. Verifier Setup & CanDis v3.6 Reproduction

| Guide | What it covers | Compute required |
| --- | --- | --- |
| [verifier.md](verifier.md) | Pinned ACGN v3.6 checkout, JDK 17 build receipts, 25-case smoke test, five discovery gates, and conservative normalization rules. | CPU + JDK 17 |
| [replication.md](replication.md) | Python/PyTorch GPU stack, pinned `Qwen/Qwen3.5-4B` download & SHA-256 checks, dataset regeneration, and the matched four-arm 706-update recipe (`untuned`, `direct`, `sft_rlvr`, `uniform`). | 1× NVIDIA GPU (BF16/NF4) + JDK 17 |
| [symmetric-rlvr.md](symmetric-rlvr.md) | Symmetric leave-one-out (RLOO) + KL training (`all-verified` vs. `candis-escape`), direct evaluation, and independent native audit packaging. | 1× NVIDIA GPU + JDK 17 |
| [hybrid.md](hybrid.md) | Live BM25 frontier-conditioned search (`frontier_model.py`), token-trie exclusion, 740-pair training bank rebuild, and earlier retrieval/pivot replays. | GPU (live) or CPU (recorded replay) |
| [full-menu-406-run.md](full-menu-406-run.md) | Reproducing the two-stage CPU screen (243 solved) plus full 5,192-draw residual search on the 406 CPU misses and prompt/mask replay audits. | 1× NVIDIA GPU + JDK 17 |
| [full-menu-multiseed-run.md](full-menu-multiseed-run.md) | Reproducing the pre-registered v3.6 three-seed replication (`7494`–`7496`), independent adjudication, and parent-cluster bootstrap statistics. | 1× NVIDIA GPU + JDK 17 |

## Supporting Artifacts

* **Bundled inference adapters (9 total):**
  * v3.6 (`ordered`, `rloo`, `escape-rloo`, plus `LICENSE-Qwen.txt`): [replication/adapters/README.md](../replication/adapters/README.md)
  * v3.7 initial (`rloo-all`, `escape-all`): [`evidence/v3.7/trained-multiseed/training/`](../evidence/v3.7/trained-multiseed/results.md)
  * v3.7 hard-residual & exact SFT/RLVR (`hard-a`, `hard-b`, `sft-only`, `sft-rlvr`): [`hard-residual/training/`](../evidence/v3.7/hard-residual/README.md) · [`sft-only/training/`](../evidence/v3.7/sft-only/README.md) · [`sft-rlvr/training/`](../evidence/v3.7/sft-rlvr/README.md)
* **Lean 4 proofs:** [`proofs/EscapeLawsV37.lean`](../proofs/EscapeLawsV37.lean) (14 v3.7 theorems) · [`proofs/EscapeLaws.lean`](../proofs/EscapeLaws.lean) (v3.6 laws)
* **Paper build & standalone anonymous archive:** [paper/README.md](../paper/README.md)
* **Archived evidence reports:**
  * CanDis v3.7: [`sft-mix/`](../evidence/v3.7/sft-mix/) · [`sft-rlvr/`](../evidence/v3.7/sft-rlvr/) · [`followup-controls/`](../evidence/v3.7/followup-controls/) · [`next-round/`](../evidence/v3.7/next-round/) · [`diagnostic-feedback/`](../evidence/v3.7/diagnostic-feedback/) · [`full-menu-multiseed/results.md`](../evidence/v3.7/full-menu-multiseed/results.md) · [`trained-multiseed/results.md`](../evidence/v3.7/trained-multiseed/results.md)
  * CanDis v3.6: [`matched-706/README.md`](../evidence/v3.6/matched-706/README.md) · [`pivot-search-32/README.md`](../evidence/v3.6/pivot-search-32/README.md) · [`exploration-budgets/README.md`](../evidence/v3.6/exploration-budgets/README.md) · [`frontier/README.md`](../evidence/v3.6/frontier/README.md) · [`full-menu-multiseed/results.md`](../evidence/v3.6/full-menu-multiseed/results.md)
