# ACGN-4B Documentation Index

This directory contains all technical guides for understanding, auditing, and reproducing ACGN-4B across **frozen ACGN/CanDis v3.6** (`444c4079`) and **CanDis v3.7** (`f80b6012`, which adds Lean-proved, guarded generalizations of the RexGen ABZ'18 relational-algebra rewrite catalog).

## Choose Your Path

* **What happens when both policies share one frontier?** See the [50/50 comparison](../evidence/v3.7/sft-mix/), [search lineage](../evidence/v3.7/sft-mix/lineage.json) and [reproduction guide](v37-mix.md).

* **Does RLVR change strict novelty from the same supervised checkpoint?** See the [matched continuation](../evidence/v3.7/sft-rlvr/), [per-rewrite evidence](../evidence/v3.7/sft-rlvr/comparison/strict-escapes.tsv) and [reproduction guide](v37-sft-rlvr.md).

* **Which rewrites go beyond the expanded symbolic generator?** See the [SFT-only and symbolic controls](../evidence/v3.7/followup-controls/), [per-rewrite comparison](../evidence/v3.7/followup-controls/strict-escapes.tsv) and [replication guide](v37-followup.md).

* **Studying the hard v3.7 residual?** Start with the [four-phase results](../evidence/v3.7/next-round/), [reproduction instructions](v37-next-round.md) and [verifier feedback protocol](v37-diagnostic.md).

* **When should a local model guide rewrite search?** Read the [anonymous ACM manuscript](../paper/paper.pdf) ([build guide and path audit](../paper/README.md)). For separate historical comparisons, see [escape-search.md](escape-search.md), [human-pivots.md](human-pivots.md), and the [v3.7 transfer](../evidence/v3.7/full-menu-multiseed/results.md) / [v3.7 retrained](../evidence/v3.7/trained-multiseed/results.md) reports.
* **Want to verify claims on CPU (no GPU)?** Build the v3.6 verifier via [verifier.md](verifier.md) (or add v3.7 via [v37-replication.md](v37-replication.md)), run the Z3/anti-unifier replay in [escape-families.md](escape-families.md), or replay archived ledgers via [results.md](results.md).
* **Want to reproduce v3.6 GPU training or residual search?** Set up the GPU stack and pinned `Qwen3.5-4B` base via [replication.md](replication.md), then follow [symmetric-rlvr.md](symmetric-rlvr.md), [full-menu-406-run.md](full-menu-406-run.md), and [full-menu-multiseed-run.md](full-menu-multiseed-run.md).
* **Want to reproduce the CanDis v3.7 rebase and fresh retraining?** Start with [v37-replication.md](v37-replication.md) and [v37-model-run.md](v37-model-run.md) for the fixed-adapter transfer study, or [v37-training.md](v37-training.md) and [v37-trained-rloo.md](v37-trained-rloo.md) for training both RLOO policies from untuned `Qwen3.5-4B` under v3.7 feedback.

## Guide Directory

### 1. Findings, Diagnostics & Formal Law Audits

| Guide | What it covers | Key evidence |
| --- | --- | --- |
| [escape-search.md](escape-search.md) | Master summary of CanDis v3.6 escape families, CPU-first residual routing (441 and 406 inputs), all-sampled blocking, Escape RLOO, cardinality refutations, and v3.6 three-seed replication. | [`escape-study/`](../evidence/v3.6/escape-study/results.md), [`full-menu-406/`](../evidence/v3.6/full-menu-406/results.md), [`full-menu-multiseed/`](../evidence/v3.6/full-menu-multiseed/results.md) |
| [human-pivots.md](human-pivots.md) | Gate-by-gate attrition on 303 human vs. 346 synthetic predicates, CanDis v3.6 absorption (171/187 valid human draws), and the controlled synthetic wrapper probe. | [`pivot-attrition.json`](../evidence/v3.6/frontier/pivot-attrition.json), [`guard-probe.json`](../evidence/v3.6/frontier/guard-probe.json) |
| [escape-families.md](escape-families.md) | Unbounded Z3 classification of 666 escape pairs, `StructuralAntiUnifier` schema extraction (32 + 4 proved templates), Lean 4 links, and cardinality/closure stress checks. | [`escape-families/results.md`](../evidence/v3.6/escape-families/results.md), [`proofs/EscapeLaws.lean`](../proofs/EscapeLaws.lean) |
| [results.md](results.md) | Historical pre-v3.6 experiment archive (`9551f35d`), CPU ledger replay, fresh v3.6 positive recheck, retrieval ranker comparisons, and feedback-selected LoRA edit reconstruction. | [`evidence/historical/`](../evidence/historical/manifest.json), [`evidence/feedback-ablation/`](../evidence/feedback-ablation/provenance.json) |

### 2. Verifier Setup & CanDis v3.6 Reproduction

| Guide | What it covers | Compute required |
| --- | --- | --- |
| [verifier.md](verifier.md) | Pinned ACGN v3.6 checkout, JDK 17 build receipts, 25-case smoke test, five discovery gates, and conservative normalization rules. | CPU + JDK 17 |
| [replication.md](replication.md) | Python/PyTorch GPU stack, pinned `Qwen/Qwen3.5-4B` download & SHA-256 checks, dataset regeneration, and the matched four-arm 706-update recipe (`untuned`, `direct`, `sft_rlvr`, `uniform`). | 1× NVIDIA GPU (BF16/NF4) + JDK 17 |
| [symmetric-rlvr.md](symmetric-rlvr.md) | Symmetric leave-one-out (RLOO) + KL training (`all-verified` vs. `candis-escape`), direct evaluation, and independent native audit packaging. | 1× NVIDIA GPU + JDK 17 |
| [hybrid.md](hybrid.md) | Live BM25 frontier-conditioned search (`frontier_model.py`), token-trie exclusion, 740-pair training bank rebuild, and earlier retrieval/pivot replays. | GPU (live) or CPU (recorded replay) |
| [full-menu-406-run.md](full-menu-406-run.md) | Reproducing the two-stage CPU screen (243 solved) plus full 5,192-draw residual search on the 406 CPU misses and prompt/mask replay audits. | 1× NVIDIA GPU + JDK 17 |
| [full-menu-multiseed-run.md](full-menu-multiseed-run.md) | Reproducing the pre-registered v3.6 three-seed replication (`7494`–`7496`), independent adjudication, and parent-cluster bootstrap statistics. | 1× NVIDIA GPU + JDK 17 |

### 3. CanDis v3.7 (RexGen Quotient) Transfer & Retraining

| Guide | What it covers | Compute required |
| --- | --- | --- |
| [v37-replication.md](v37-replication.md) | Coexisting CanDis v3.7 (`f80b6012`) verifier build, cross-version controls, repeated 649-input CPU screen (240 solved / 409 misses), fixed-trajectory transfer audit (96.9% neural survival), and full matched search orchestration. | CPU + JDK 17 (verifier/CPU/audits); 1× GPU (search) |
| [v37-model-run.md](v37-model-run.md) | Requalifying the 733/740 BM25 bank under v3.7, replaying the six fixed-adapter residual continuations (`7494`–`7496`), prompt-comparison receipts, and the fail-closed seed-7495 double-timeout recovery guard. | 1× NVIDIA GPU + JDK 17 |
| [v37-training.md](v37-training.md) | Training Standard RLOO and Escape RLOO from untuned `Qwen3.5-4B` under v3.7 feedback (706 updates each), checkpoint `--resume` / `--seal-only`, and paired initialization/trajectory diagnostics. | 1× NVIDIA GPU + JDK 17 |
| [v37-trained-rloo.md](v37-trained-rloo.md) | End-to-end v3.7 retraining and 409-input three-seed evaluation recipe, fixed-completion reward rescoring (1/5,648 and 5/5,648 changed), cardinality audit (147/147 refuted), and v3.6-vs-v3.7 checkpoint comparison. | 1× NVIDIA GPU + JDK 17 |

## Supporting Artifacts

* **Bundled inference adapters:**
  * v3.6 checkpoints (`ordered`, `rloo`, `escape-rloo`, plus `LICENSE-Qwen.txt`): [replication/adapters/README.md](../replication/adapters/README.md)
  * v3.7 checkpoints (`rloo-all`, `escape-all`): [`evidence/v3.7/trained-multiseed/training/`](../evidence/v3.7/trained-multiseed/results.md)
* **Paper build & standalone anonymous archive:** [paper/README.md](../paper/README.md)
* **Archived evidence reports:**
  * CanDis v3.6: [`matched-706/README.md`](../evidence/v3.6/matched-706/README.md) · [`pivot-search-32/README.md`](../evidence/v3.6/pivot-search-32/README.md) · [`exploration-budgets/README.md`](../evidence/v3.6/exploration-budgets/README.md) · [`frontier/README.md`](../evidence/v3.6/frontier/README.md) · [`full-menu-multiseed/results.md`](../evidence/v3.6/full-menu-multiseed/results.md)
  * CanDis v3.7: [`full-menu-multiseed/results.md`](../evidence/v3.7/full-menu-multiseed/results.md) · [`trained-multiseed/results.md`](../evidence/v3.7/trained-multiseed/results.md)
