# Training Both RLOO Policies on CanDis v3.7

[← Documentation Index](README.md) · [End-to-End v3.7 Retraining & Evaluation](v37-trained-rloo.md)

This guide documents how both **Standard RLOO** (`rloo-all`) and **Escape RLOO** (`escape-all`) are trained from scratch on the untuned `Qwen3.5-4B` snapshot using live **CanDis v3.7** (`f80b6012`) verifier feedback.

The [training registration](../evidence/v3.7/trained-multiseed/training/registration.json) pins the 706-input training schedule (279 human Alloy4Fun, 427 synthetic), base model snapshot, QLoRA trainer, and frozen CanDis v3.7 verifier. Both arms start from seed `7493` with newly initialized rank-16 LoRA adapters over the identical 4-bit NF4 `Qwen3.5-4B` base (all 128 LoRA `B` matrices identically zero before step 1). Each of the 706 distinct training predicates generates an eight-completion group and executes one optimizer update (5,648 sampled completions per arm). Held-out search begins only after both adapters are sealed.

## Archived v3.7 Training Summary

| Training Arm | Updates | Completions | Typed | Verifier-Accepted | Awarded Correctness | Scope-3 Discoveries | Adapter SHA-256 Prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Standard RLOO (`rloo-all`) | 706 | 5,648 | 4,135 | 621 | 621 | **81** | `31d703ffa1643e93` |
| Escape RLOO (`escape-all`) | 706 | 5,648 | 4,129 | 468 | 153 | **81** | `2da4bdce71f0ab1a` |

## Run on a New Workstation

Set up the GPU environment via [replication.md](replication.md) and build the CanDis v3.7 native verifier via [v37-replication.md](v37-replication.md). Set `BASE` to the pinned `Qwen3.5-4B` snapshot, `WORK` to a fresh scratch directory, and `STUDY` to a fresh evidence directory:

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONHASHSEED=7493
mkdir -p "$STUDY/training"
cp evidence/v3.7/trained-multiseed/design.json "$STUDY/"
cp evidence/v3.7/trained-multiseed/training/registration.json "$STUDY/training/"
python scripts/v37_train.py rloo-all --base "$BASE" --work "$WORK" --study "$STUDY"
python scripts/v37_train.py escape-all --base "$BASE" --work "$WORK" --study "$STUDY"
python scripts/v37_training_receipts.py --study "$STUDY" --write
```

Before training begins, `v37_train.py` verifies every base-model weight digest, rechecks the train/eval split and deterministic per-input seeds, and recomputes every source and teacher exclusion key under the CanDis v3.7 normalizer. Only the reward checker receives source/teacher digest sets; the policy observes solely the masked declarations and source predicate.

## Objective, Checkpointing & Trajectory Diagnostics

* **RLVR hyperparameters:** Direct rank-16 NF4 QLoRA, AdamW (`lr = 1e-6`), temperature `0.8`, max 96 completion tokens, and exact forward KL penalty (`β = 0.02`) to the adapter-disabled base. Both arms share the exact permutation-symmetric group credit and leave-one-out (RLOO) advantage calculation:
  * **Standard RLOO (`rloo-all`):** Awards `+1.0` correctness credit for any strict verifier-accepted equivalent.
  * **Escape RLOO (`escape-all`):** Awards `+1.0` correctness credit **only** when verification records an explicit CanDis v3.7 mismatch.
  * Syntax (`+0.1` / `-1.0`), adaptive typed-repeat penalties, and first-time normalized nonteacher novelty (`+2.0`) remain identical across arms.
* **Published outputs & resumption:** Each arm seals its adapter weights, compressed full training ledger (`training.jsonl.gz`), `report.json` (recording initial tensor fingerprint, base revision, native build, reward policy, ordered input hash, final adapter hash, and nonzero-gradient step count), and `SHA256SUMS` under `$STUDY/training/<arm>/`. Checkpoints saved every 16 groups store trainable weights, optimizer state, adaptive penalty scale, and ledger offset. Pass `--resume` with the same command to continue an interrupted run, or `--seal-only` if training completed and only archiving was interrupted.
* **v3.6 vs. v3.7 trajectory divergence:** The [paired checkpoint receipt](../evidence/v3.7/trained-multiseed/training/checkpoints.json) records where each measured training trajectory diverged from its v3.6-trained counterpart (noting that independent runs can diverge numerically even when sampled tokens and rewards match at an update).
