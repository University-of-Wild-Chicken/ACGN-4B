# Symmetric Group-Credit RLVR (RLOO + KL & CanDis-Escape Gate)

[← Documentation Index](README.md)

This guide documents the two symmetric RLVR checkpoints built on the same 706-input training schedule (`279` human, `427` synthetic, 8 draws/input, temp `0.8`, max `96` tokens, rank-16 NF4 QLoRA, AdamW `lr=1e-6`, seed `7493`) as the original ordered direct-RLVR run, and provides reproduction and audit commands.

## How Symmetric RLVR Differs from Ordered RLVR

| Variant | Advantage & duplicate handling | KL penalty | `+1.0` correctness credit | Bundled adapter |
| --- | --- | --- | --- | --- |
| **Ordered RLVR** | Causal return-to-go + global EMA baseline | None | Any SAT + Rewarder accepted rewrite | [`replication/adapters/ordered`](../replication/adapters/README.md) |
| **Standard RLOO** (`all-verified`) | Group-shared repeat & novelty credit; leave-one-out advantage $r_i - \frac{1}{G-1}\sum_{j\neq i} r_j$ | Exact forward KL ($\beta=0.02$) to frozen base | Any SAT + Rewarder accepted rewrite | [`replication/adapters/rloo`](../replication/adapters/README.md) |
| **Escape RLOO** (`candis-escape`) | Same symmetric group sharing & RLOO advantage | Exact forward KL ($\beta=0.02$) to frozen base | **Only** accepted equivalents with explicit CanDis disagreement (distinct digests, empty rule list) | [`replication/adapters/escape-rloo`](../replication/adapters/README.md) |

### Reward & Objective Details
* **Shared group credit:** Within each 8-completion group, completions sharing a normalized typed key split the group's total recurrence-scaled repeat cost and (when eligible) the `+2.0` first-time novelty bonus equally. Unresolved normalizations cannot earn novelty; untyped outputs receive their individual syntax score plus the flat `-1.0` penalty.
* **Leave-one-out + KL:** Each completion $i$ receives advantage $A_i = r_i - \frac{1}{G-1}\sum_{j\neq i} r_j$ (a relative-credit surrogate when duplicate sharing couples siblings), and the loss adds `0.02` times the exact temperature-scaled forward KL to the adapter-disabled base summed over completion positions. Constant-reward groups produce zero reward gradient while KL still anchors the policy.
* **CanDis-escape gate (`--correctness-policy candis-escape`):** Withholds the `+1.0` correctness point whenever CanDis recognizes the equivalence or returns unknown membership, retaining raw acceptance fields in the ledger. Normalized input/teacher/repeat exclusions still govern the separate `+2.0` novelty bonus (so a normalized copy passing the escape check earns correctness and zero novelty). Note a subtle RLOO side effect observed in counterfactual replay: suppressing correctness on CanDis-recognized siblings lowered the group mean enough to shift **249** typed, verifier-rejected completions to positive advantage ([escape training audit](../evidence/v3.6/escape-training/README.md)).

## Reproduce Training & Audits

Follow the GPU setup and frozen v3.6 verifier build in [replication.md](replication.md). Use a writable filesystem supporting hard links for `WORK`; `BASE` may reside on read-only media. Training writes rolling optimizer/adapter checkpoints every 16 groups and supports `--resume`.

### 1. Fresh CanDis-Escape RLVR Training

```bash
WORK="$PWD/runs/escape-training"
BASE="$WORK/base"
python scripts/replicate.py model --download --work "$WORK" --base "$BASE"

export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONHASHSEED=7493
python scripts/symmetric_rlvr.py \
  --work "$WORK/inputs" --base "$BASE" --output "$WORK/training" \
  --correctness-policy candis-escape \
  --steps 706 --samples 8 --rank 16 --lr 1e-6 --kl-beta 0.02 \
  --temperature 0.8 --max-new-tokens 96 --max-length 2048 --seed 7493

python scripts/audit_escape_training.py \
  --work "$WORK/inputs" --native --training "$WORK/training" \
  --output "$WORK/escape-native.json"
```

See [evidence/v3.6/escape-training/README.md](../evidence/v3.6/escape-training/README.md) for training trajectories and counterfactual comparisons, and [escape-search.md](escape-search.md) for held-out residual search results across seeds `7493`–`7496`.

### 2. Earlier All-Verified RLOO Training & Direct Held-Out Evaluation

```bash
WORK="$PWD/runs/symmetric"
BASE="$WORK/base"
python scripts/replicate.py model --download --work "$WORK" --base "$BASE"
python -m unittest discover -s scripts/tests -p 'test_symmetric*.py'

OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python scripts/symmetric_rlvr.py \
  --work "$WORK/inputs" --base "$BASE" --output "$WORK/training" \
  --correctness-policy all-verified

python scripts/symmetric_evaluate.py generate --trained "$WORK/training" --base "$BASE" --work "$WORK/evaluation"
python scripts/symmetric_evaluate.py score --trained "$WORK/training" --work "$WORK/evaluation"
```

`symmetric_evaluate.py` checks base/adapter receipts, replays all 649 archived seeds (8 draws/input), verifies candidates at scopes 3–5, and checks menu membership against both eligible and unrestricted one-step menus.

### 3. Independent Native Confirmation & Evidence Packaging

Replays every credited surface, potentially creditable surface, and CanDis error in fresh JVMs built from an isolated checkout of the pinned auditor commit:

```bash
AUDITOR="$WORK/frozen-auditor"
git worktree add --detach "$AUDITOR" "$(cat evidence/v3.6/matched-706/provenance/artifact-commit.txt)"
(cd "$AUDITOR" && bash scripts/acgn_fetch.sh && bash scripts/verifier_build.sh)

python scripts/symmetric_evaluate.py confirm --work "$WORK/evaluation" --artifact "$AUDITOR"
python scripts/symmetric_archive.py --training "$WORK/training" --work "$WORK/evaluation" --output "$WORK/evidence"
```

The resulting archive includes training, generation, per-draw scoring, independent confirmation ledgers, parent hashes, SHA-256 manifests, and resource logs (CUDA events per 8-way decode, per-slot SAT4J/Rewarder call counts, and wall time excluding setup/confirmation). Floating-point generation and updates can vary across GPU models, kernels, and library versions; use the bundled adapters in [`replication/adapters/`](../replication/adapters/README.md) to match downstream inference directly.
