# Reproducing the shared-frontier SFT and RLVR mixture

The [results](../evidence/v3.7/sft-mix/) compare the [sealed SFT-only adapter](../evidence/v3.7/sft-only/training/sft-only/) and [its exact RLVR child](../evidence/v3.7/sft-rlvr/training/sft-rlvr/) with alternating inference. No retraining is needed. Use the [v3.7 environment](v37-next-round.md), the [frozen verifier builds](v37-replication.md), Python 3.12, the pinned dependencies, Z3 4.15.4.0 and a local copy of the [Qwen3.5-4B snapshot](../replication/qwen3.5-4b.json). Set `BASE` to that snapshot's absolute path.

## Check the archive

Run from the repository root. The driver recognizes sealed directories and only replays the evidence when the archive is complete. The CPU check uses the pinned tokenizer for prompt and exclusion reconstruction.

```bash
set -e
for study in sft-only sft-rlvr sft-mix expanded-control expanded-support expanded-forms; do
    (cd "evidence/v3.7/$study" && sha256sum --quiet --check SHA256SUMS)
done
CUDA_VISIBLE_DEVICES='' bash scripts/v37_mix.sh "$BASE"
```

For the individual CPU checks, use the following commands.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/build/v3.7-next/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
for seed in 7497 7498 7499; do
    python scripts/v37_mix_search.py replay --base "$BASE" --seed "$seed"
done
python scripts/v37_mix_audit.py
python scripts/v37_mix_compare.py
python scripts/v37_mix_lineage.py
python -m unittest discover -s scripts/tests -p 'test_v37_mix*.py'
```

## Run the three new searches

Create a separate copy of the committed artifact without the mixed study. Preserve both existing solo studies and all pinned dependencies. Prepare the frozen native builds and Python dependencies inside the new copy, then run with a BF16-capable GPU.

```bash
set -euo pipefail
replica=$(mktemp -d)
git archive HEAD -- . ':(exclude)evidence/v3.7/sft-mix' | tar -x -C "$replica"
cd "$replica"
# Prepare the v3.7 builds and environment here before invoking the driver.
bash scripts/v37_mix.sh "$BASE"
```

The [driver](../scripts/v37_mix.sh) registers the assignments and both checkpoints before search. It writes scratch data under `build/v3.7-next/sft-mix` and sealed stages under `evidence/v3.7/sft-mix`. The [search module](../scripts/v37_mix_search.py) checks the two loaded LoRA tensor sets against the archived safetensors files and switches the active adapter in inference mode. The composite policy identifier hashes the canonical JSON map of the two file hashes. The mixed run has no third adapter. The historical engine uses a legacy label internally. The sealed ledgers record the arm as `sft-mix` and each neural event also records its active adapter name and file digest.

For each predicate, one frontier and one exclusion history last through the entire run. A draw can condition on an earlier verified pivot, subject to the existing prompt space and BM25 rules. Both adapters observe every earlier sampled token sequence, including malformed and unsuccessful draws. A new spelling of the same normalized key can still count as a typed repeat. Mutation candidates exclude previously evaluated normalized keys. The original seed derivation, batch order, per-input budgets and cadence remain fixed. The starting adapter is randomized at the batch level using the registered seed plan and balances the thirteenth draws. Each consecutive pair of draws uses both policies. The final singleton input stays in its original decoder batch.

The [joint audit](../scripts/v37_mix_audit.py) checks the six archived solo ledgers and three mixed ledgers, validates shared routing, replays accepted spellings and pools vetoes. The [comparison](../scripts/v37_mix_compare.py) applies the [same novelty definition](v37-followup.md) and paired bootstrap used for the [exact-parent contrast](v37-sft-rlvr.md). In the per-rewrite output, `model_policy` identifies the policy that generated a model draw or the nearest neural ancestor of a mutation. The [exploratory lineage check](../scripts/v37_mix_lineage.py) separately counts paths that include proposals from both adapters. It includes the current neural proposal, if any. A shared exclusion history alone does not qualify a path. Cross-seed unions use input and normalized target and count a key once even if its first promotion stage changes across seeds.
