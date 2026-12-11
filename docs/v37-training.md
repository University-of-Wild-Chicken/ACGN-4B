# Training both RLOO policies on CanDis v3.7

The [registration](../evidence/v3.7/trained-multiseed/training/registration.json) binds the original training schedule, base snapshot, training implementation and frozen v3.7 verifier. Both policies start with seed 7493 and newly initialized rank-16 LoRA factors over the same 4-bit NF4 Qwen3.5-4B base. In each arm all 128 LoRA B matrices are zero before optimization. Each of the 706 distinct training inputs produces one eight-completion group and one optimizer step. The inputs include 279 human Alloy4Fun predicates and 427 generated predicates. The held-out search begins after both policies are fixed.

## Run on a new workstation

Use the GPU environment in [the model replication guide](replication.md) and the native toolchain in [the v3.7 build instructions](v37-replication.md). Set `BASE` to the pinned Qwen3.5-4B snapshot, `WORK` to a fresh writable working directory, and `STUDY` to a fresh evidence directory. The trainer verifies all base-model files. It rechecks the held-out split, deterministic per-input seeds, and every source/teacher exclusion key under the v3.7 normalizer. The reward checker alone receives the source/teacher digest sets. The model receives the masked source and its declarations.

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

The implementation uses direct QLoRA RLVR, AdamW at `1e-6`, temperature `0.8`, a maximum of 96 completion tokens, and exact forward KL with coefficient `0.02` to the adapter-disabled base. Every group uses the same permutation-symmetric credit and leave-one-out advantage calculation in both arms. The standard arm awards correctness for strict verified equivalence. The escape arm awards correctness only if the verification records an explicit CanDis mismatch. Syntax, typed recurrence penalties and first-time normalized nonteacher novelty use the same rules in both arms.

Each completed arm publishes an adapter, full compressed training ledger, report, and SHA-256 manifest under `$STUDY/training/<arm>/`. `report.json` records the initial tensor fingerprint, base revision, native build, reward policy, ordered input hash, trained weight hash, and number of nonzero-gradient steps. A checkpoint saved every 16 groups contains the trainable state, optimizer, adaptive penalty scale and ledger offset. For an interrupted run, use the same arm, paths and command with `--resume`. If training finished and only archiving was interrupted, `--seal-only` revalidates the completed raw run.

The [paired checkpoint receipt](../evidence/v3.7/trained-multiseed/training/checkpoints.json) documents where each measured sample trajectory diverged from its historical v3.6-trained counterpart. The numerical training trajectory can diverge even with equal sampled tokens and equal rewards at a given update.
