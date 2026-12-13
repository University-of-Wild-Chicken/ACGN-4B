# Replaying the exact SFT-to-RLVR comparison

The [results](../evidence/v3.7/sft-rlvr/) compare a fixed supervised checkpoint with one continuation from its exact LoRA tensors. Use the [v3.7 environment](v37-next-round.md), the [frozen verifier build](v37-replication.md), Python 3.12, the pinned GPU dependencies, Z3 4.15.4.0 and the local [Qwen3.5-4B snapshot](../replication/qwen3.5-4b.json). Set `BASE` to the snapshot directory. The adapter configuration preserves the training machine's base path as metadata. The loader uses the supplied snapshot and its pinned receipt.

## Verify the archived run

From the repository root, check the manifests and run the CPU recount. The archive includes both the final adapter and the intermediate supervised parent. No new SFT run is needed.

```bash
set -e
for study in hard-residual sft-only expanded-control expanded-support expanded-forms followup-controls sft-rlvr; do
    (cd "evidence/v3.7/$study" && sha256sum --quiet --check SHA256SUMS)
done
CUDA_VISIBLE_DEVICES='' bash scripts/v37_child.sh "$BASE"
```

With sealed outputs in place, the driver replays the training token paths and credit, verifies the recovery fingerprint, checks all six search ledgers against archived solver evidence and recomputes the paired tables. It needs the pinned tokenizer and the build receipts. The archived native replay can be checked without invoking the GPU. To inspect each stage separately, set up the environment as follows.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/build/v3.7-next/python"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
python scripts/v37_child_train.py audit --base "$BASE"
python scripts/v37_child_credit.py
python scripts/v37_child_recovery.py verify
python scripts/v37_child_audit.py
python scripts/v37_child_compare.py
python -m unittest discover -s scripts/tests -p 'test_v37_child*.py'
```

The [trainer](../scripts/v37_child_train.py) checks the parent file, configuration, report, manifests and tensor digest against the previously evaluated SFT-only replica. It selects the existing supervised-adapter loader, checks the 21,233,664 trainable LoRA parameters, and delegates the 706 RL steps to the original Hard B trainer. AdamW and the adaptive repeat penalty reset at the transition. The curriculum includes 353 human predicates and 353 synthetic ones. The trainer compares every group's input, prompt hash, length, BM25 examples and eight random seeds with Hard B before optimization. The original trainer, rewards, sampler and verifier remain pinned.

The [credit audit](../scripts/v37_child_credit.py) replays each group's masks, rewards, advantage cap and costs. Its native phase rechecks the credited surfaces with v3.7 and Z3. The [joint audit](../scripts/v37_child_audit.py) replays parent and child promotions, retaining earlier counterexamples and pooling any new veto by input and normalized target. The [comparison](../scripts/v37_child_compare.py) uses the [original quality and support rules](v37-followup.md). It also checks that no parent record was added or changed and that any newly removed parent record has a pooled veto.

## Run a fresh continuation

Use a separate copy of the artifact with the frozen dependencies, both prior studies and all symbolic inventories. Keep the published study intact in the original copy. For example, create an isolated copy from the committed files without the output directory, then prepare its native builds and dependencies according to the setup above.

```bash
set -euo pipefail
replica=$(mktemp -d)
git archive HEAD -- . ':(exclude)evidence/v3.7/sft-rlvr' | tar -x -C "$replica"
cd "$replica"
# Prepare the pinned builds and Python dependencies before this step.
bash scripts/v37_child.sh "$BASE"
```

On a fresh copy the driver creates a separate design and takes exactly one 706-update trajectory. It registers the terminal adapter before search, reuses the sealed parent ledgers, runs the child on 7497–7499, checks every prompt and token mask, and publishes native training and search replays before computing the comparison. Each stage has a checksum manifest. Training numerics can vary across CUDA executions. A new run must start from the specified tensor digest, while its final checkpoint and counts can differ.

In the archived run, the standard search stopped at seed 7498 on a typed higher-order expression. The [targeted recovery](../scripts/v37_child_recovery.py) reuses the [preexisting higher-order rule](../scripts/v37_higher_order_recovery.py), restricted to the observed input ID, source and candidate ASTs, exact native errors, scope and absence of a solver decision. The driver applies the same guard to 7498 during fresh replication. A new unrelated error still stops the search. The archived run's [receipt](../evidence/v3.7/sft-rlvr/recovery/replay.json) records the single uncredited expression and exact saved-prefix replay. Fresh runs do not inherit the archived interruption or its costs.
