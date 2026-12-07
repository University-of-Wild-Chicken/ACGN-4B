# Historical Pre-v3.6 Archive, Replay & LoRA Edit Reconstruction

[← Documentation Index](README.md)

This guide covers the **historical pre-v3.6 experiments** recorded on ACGN commit `9551f35d0f011ef1ac2c6382eaf32574d1322ff8` (checkout directory `v33-release`) and `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. For fresh frozen v3.6 experiments, see [escape-search.md](escape-search.md) and [`evidence/v3.6/`](../evidence/v3.6/).

---

## 1. Offline CPU Ledger Replay

Runs with Python 3.8+ without network access, a GPU, a JDK, or external data. Checks the uncompressed SHA-256 of every archived gzip ledger against [`evidence/historical/manifest.json`](../evidence/historical/manifest.json) and reconstructs draw order, typed repeats, discoveries, and hit rates:

```bash
python3 scripts/replay_results.py
python3 scripts/replay_results.py --arm at8/direct706 --arm at8/sft706 --json
```

> Replay verifies archived solver responses; re-executing native solvers under frozen v3.6 is a separate experiment (see Section 3 below).

---

## 2. Historical Matched Four-Arm Results (@8 Draws)

Two 706-update RLVR arms (`direct706` from base; `sft706` from a 256-update SFT adapter; 8 draws/update) compared against untuned Qwen and uniform mutation across 649 held-out inputs (303 Alloy4Fun, 346 synthetic, seed `7493`):

| Method | Typed / 5,192 | Typed repeats | Repeat rate | Distinct rewrites | Hit inputs / 649 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untuned | 2,467 | 783 | 31.74% | 47 | 45 |
| Direct RLVR | 3,594 | 1,299 | 36.14% | 56 | 49 |
| SFT + RLVR | 4,146 | 2,698 | 65.07% | 4 | 4 |
| Uniform mutation | 5,192 | 1,907 | 36.73% | 140 | 129 |

* One extra SFT candidate passed semantic checks with unresolved CanDis membership (confirmed count = 4; earlier SFT + 64 RLVR control = 2).
* The replay also covers the direct adapter's weight-edit, full-rank control, and feedback-selected ablation arms.

---

## 3. Fresh v3.6 Recheck of Historical @8 Discoveries

All **247** arm-specific historical discoveries (221 unique input–candidate pairs) were re-verified under frozen ACGN v3.6 across scopes 3, 4, and 5, ACGN Rewarder, CanDis v3.6, and fresh normalization; **all 247 passed** (56 direct, 4 SFT+RLVR, 47 untuned, 140 uniform; [receipt](../evidence/v3.6/matched-positives.json)). Reproduce on CPU with JDK 17:

```bash
python3 scripts/evidence_recheck.py --output build/matched-positives.json
```

*(Only previously credited positives entered this recheck; uncredited historical proposals can change status in a full v3.6 run—see [`evidence/v3.6/matched-706/README.md`](../evidence/v3.6/matched-706/README.md).)*

---

## 4. Historical 32-Slot Pivot Reuse & Retrieval Rankers

* **Standalone @32:** Direct RLVR found **157** discoveries on 112 inputs (20,768 draws); full-menu uniform mutation found **244** on 196 inputs (20,704 draws; two empty-menu inputs).
* **BM25 pivot ablation (20,720 draws/arm):** Continuing 16 symbolic mutations from eligible off-menu model proposals found **571** discoveries on 253 inputs vs. **357** on the same 253 inputs when continuing at the original root. (Earlier no-retrieval hybrid: 394 vs. 275; 64-input fresh retrieval-assisted RLVR pilot: 64 from parent vs. 58 after extra RLVR updates.)
* **Retrieval rankers @32 actual draws (20,768 draws/arm; two empty-menu inputs replaced with 32 open model draws):**

| Retrieval policy (frozen direct-RLVR parent) | Typed / 20,768 | Typed repeats | Distinct rewrites | Outside root menu | Hit inputs / 649 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Source-first BM25** | 19,277 | 9,783 | **571** | **358** | **253** |
| Yield from example's own pivot | 19,347 | 9,886 | 504 | 289 | 243 |
| Cross-input transfer yield (4 trials × 887 examples) | 19,219 | 9,907 | 527 | 309 | 238 |

In the transfer-trial ledger (3,548 trials across 887 examples), replay confirms 1,007 distinct-per-trial child credits, 3,083 trials without a usable pivot, and 527 examples with zero credit. The separate changed-fragment paired run (`retrieval/original-bm25` vs. `retrieval/changed-fragment`) recorded 559 on its BM25 reference.

---

## 5. Exact Historical Adapter Weights

[`evidence/adapter-index.json`](../evidence/adapter-index.json) records archive-relative paths, sizes, and SHA-256 digests for eight historical adapters (no public download URL; point at a custodian-supplied archive root):

```bash
python3 scripts/evidence_adapter.py /path/to/experiment-archive direct706
```

---

## Reconstruct the feedback-selected LoRA edit

[`evidence/feedback-ablation/provenance.json`](../evidence/feedback-ablation/provenance.json) archives the training-only selection protocol, 61 scored orientations, 19 selected directions, source hashes, and mask audit. Recover the mask with standard Python, or materialize the exact edited adapter on CPU given the parent `direct706` weights and the pinned PyTorch/safetensors stack:

```bash
python3 scripts/rebuild_feedback_adapter.py
parent=$(python3 scripts/evidence_adapter.py /path/to/experiment-archive direct706)
python3 scripts/rebuild_feedback_adapter.py --parent "$parent" --output build/rebuilt-feedback-adapter
```

**Selection summary:** Using training-only verifier feedback on 573 fitting predicates (133 reserved), none of the 2,048 raw singular axes passed selection. Searching rotations within each rank-16 update span selected **19 directions** across 16 projections (**0.338%** of squared update energy) with positive untyped sensitivity, positive contrast over ordinary typed outputs on both fit partitions, and positive novelty sensitivity capped at 25% of invalidity sensitivity. Projecting those rotated left singular subspaces out of `B` in float64 reproduced the historical adapter byte-for-byte (`646ec20e5cab3561cb7f205950b87e89e590371590388598e729c92dfbfb7c43`; differing floating-point libraries will fail the byte check).
