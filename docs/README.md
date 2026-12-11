# ACGN-4B Documentation Index

This directory contains all technical guides for understanding, auditing, and reproducing the ACGN-4B study on frozen **ACGN/CanDis v3.6** and its matched residual-search replication on **v3.7**.

## Choose Your Path

* For the v3.7 baseline, see the [matched search results](../evidence/v3.7/full-menu-multiseed/results.md) and [reproduction commands](v37-replication.md).
* For the two checkpoints trained from untuned Qwen with v3.7 rewards, see the [training and residual-search results](../evidence/v3.7/trained-multiseed/results.md) and [complete recipe](v37-trained-rloo.md).

* **Want the complete research narrative?** Read the [anonymous ACM manuscript](../paper/paper.pdf) ([build guide](../paper/README.md)) or start with [escape-search.md](escape-search.md) and [human-pivots.md](human-pivots.md).
* **Want to verify claims on CPU (no GPU)?** Build the verifier via [verifier.md](verifier.md), run the Z3/anti-unifier replay in [escape-families.md](escape-families.md), or replay archived ledgers via [results.md](results.md).
* **Want to reproduce GPU training or residual search?** Set up the environment and pinned `Qwen3.5-4B` base via [replication.md](replication.md), then follow [symmetric-rlvr.md](symmetric-rlvr.md), [full-menu-406-run.md](full-menu-406-run.md), and [full-menu-multiseed-run.md](full-menu-multiseed-run.md).

## Guide Directory

### 1. Findings, Diagnostics & Formal Law Audits

| Guide | What it covers | Key evidence |
| --- | --- | --- |
| [escape-search.md](escape-search.md) | Master summary of CanDis escape families, CPU-first residual routing (441 and 406 inputs), all-sampled blocking, Escape RLOO, cardinality refutations, and three-seed replication. | [`escape-study/`](../evidence/v3.6/escape-study/results.md), [`full-menu-406/`](../evidence/v3.6/full-menu-406/results.md), [`full-menu-multiseed/`](../evidence/v3.6/full-menu-multiseed/results.md) |
| [human-pivots.md](human-pivots.md) | Gate-by-gate attrition on 303 human vs. 346 synthetic predicates, CanDis v3.6 absorption (171/187 valid human draws), and the controlled synthetic wrapper probe. | [`pivot-attrition.json`](../evidence/v3.6/frontier/pivot-attrition.json), [`guard-probe.json`](../evidence/v3.6/frontier/guard-probe.json) |
| [escape-families.md](escape-families.md) | Unbounded Z3 classification of 666 escape pairs, `StructuralAntiUnifier` schema extraction (32 + 4 proved templates), Lean 4 links, and cardinality/closure stress checks. | [`escape-families/results.md`](../evidence/v3.6/escape-families/results.md), [`proofs/EscapeLaws.lean`](../proofs/EscapeLaws.lean) |
| [results.md](results.md) | Historical pre-v3.6 experiment archive (`9551f35d`), CPU ledger replay, fresh v3.6 positive recheck, retrieval ranker comparisons, and feedback-selected LoRA edit reconstruction. | [`evidence/historical/`](../evidence/historical/manifest.json), [`evidence/feedback-ablation/`](../evidence/feedback-ablation/provenance.json) |

### 2. Verification, Training & Search Reproduction

| Guide | What it covers | Compute required |
| --- | --- | --- |
| [verifier.md](verifier.md) | Pinned ACGN v3.6 checkout, JDK 17 build receipts, 25-case smoke test, five discovery gates, and conservative normalization rules. | CPU + JDK 17 |
| [replication.md](replication.md) | Python/PyTorch GPU stack, pinned `Qwen/Qwen3.5-4B` download & SHA-256 checks, dataset regeneration, and the matched four-arm 706-update recipe (`untuned`, `direct`, `sft_rlvr`, `uniform`). | 1× NVIDIA GPU (BF16/NF4) + JDK 17 |
| [symmetric-rlvr.md](symmetric-rlvr.md) | Symmetric leave-one-out (RLOO) + KL training (`all-verified` vs. `candis-escape`), direct evaluation, and independent native audit packaging. | 1× NVIDIA GPU + JDK 17 |
| [hybrid.md](hybrid.md) | Live BM25 frontier-conditioned search (`frontier_model.py`), token-trie exclusion, 740-pair training bank rebuild, and earlier retrieval/pivot replays. | GPU (live) or CPU (recorded replay) |
| [full-menu-406-run.md](full-menu-406-run.md) | Reproducing the two-stage CPU screen (243 solved) plus full 5,192-draw residual search on the 406 CPU misses and prompt/mask replay audits. | 1× NVIDIA GPU + JDK 17 |
| [full-menu-multiseed-run.md](full-menu-multiseed-run.md) | Reproducing the pre-registered three-seed replication (`7494`–`7496`), independent adjudication, and parent-cluster bootstrap statistics. | 1× NVIDIA GPU + JDK 17 |

## Supporting Artifacts

* **Bundled inference adapters:** [replication/adapters/README.md](../replication/adapters/README.md) (`ordered`, `rloo`, `escape-rloo`, plus `LICENSE-Qwen.txt`)
* **Paper build & standalone anonymous archive:** [paper/README.md](../paper/README.md)
* **Early v3.6 baselines:** [`matched-706/README.md`](../evidence/v3.6/matched-706/README.md) · [`pivot-search-32/README.md`](../evidence/v3.6/pivot-search-32/README.md) · [`exploration-budgets/README.md`](../evidence/v3.6/exploration-budgets/README.md) · [`frontier/README.md`](../evidence/v3.6/frontier/README.md)
