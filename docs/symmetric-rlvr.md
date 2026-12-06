# Symmetric group credit for direct RLVR

Each of the 706 training predicates receives eight open completions from Qwen3.5-4B. The training schedule, prompt, sampling seed, temperature (0.8), decoding horizon (96 tokens), rank-16 NF4 QLoRA, AdamW learning rate (10⁻⁶), and frozen v3.6 verification are shared with the ordered direct-RLVR experiment. The base weights and tokenizer are pinned in `replication/qwen3.5-4b.json`. Seeds and schedules are fixed. Floating-point generation and parameter updates can vary across GPU types, kernels and numerical-library versions.

For each input, the verifier awards the usual syntax and correctness rewards to each completion. It assigns two units of novelty per previously unseen normalized rewrite that passes the SAT, nonteacher, and outside-CanDis checks. Completions with eligible proofs of the same key divide the two units equally. The adaptive controller computes the same total repeat cost for all typed draws of each normalized key using its prior count and the number of occurrences in the group. Those draws share the cost equally. Malformed or unresolved-by-the-parser outputs receive their individual verifier score and the fixed untyped penalty. Typed surfaces with unresolved normalization obligations cannot earn novelty.

For reward $r_i$ in a group of size $G$, the advantage is $r_i-\frac{1}{G-1}\sum_{j\ne i}r_j$. The trainer averages the negative advantage times the summed sampled-token log probability across the group. At each sampled prefix it also charges 0.02 times the exact forward KL from the temperature-scaled policy to the frozen, adapter-disabled base, summed over completion positions. The coefficient is fixed throughout training. Duplicate sharing couples the rewards of siblings, so the leave-one-out statistic serves as a relative-credit surrogate for this group objective. The log includes rewards, advantages, per-group KL, gradient norms and optimizer steps. A constant-reward group supplies zero relative reward signal. KL can still move an adapter that has diverged from the reference.

The comparison measures the joint change in within-group credit and KL regularization. At inference the learned adapter stays fixed.

Fresh RLVR runs use `--correctness-policy candis-escape`. This policy keeps all five reward components and changes when bounded correctness earns its point. A SAT- and Rewarder-accepted candidate earns the point only if CanDis returns unequal canonical forms with distinct digests and an empty command-rule list. A recognized equivalence or a candidate with unknown CanDis membership receives zero correctness credit. The verifier's raw acceptance and correctness fields stay in the ledger beside the applied training components. Normalized input, teacher, and recurrence exclusions continue to govern the separate novelty bonus. In particular, a normalized copy that meets the native escape check can earn correctness and zero novelty. [Escape training evidence](../evidence/v3.6/escape-training/README.md)

## Reproduce the training and held-out evaluation

Follow the GPU installation and verifier setup in the [replication guide](replication.md). Run the commands below from the repository root in that environment. The replication input preparer publishes files using hard links and the evaluation workspace links to the learned adapter. Choose a writable filesystem supporting those links for the work directory. The base can reside on read-only media.

### Fresh CanDis-escape training

This command starts a fresh adapter on the pinned base and replays the sealed training schedule once. The 706 inputs comprise 279 human predicates and 427 generated predicates. Each input has a stable sampling seed. The auditor compares all 5,648 training completions with fresh native solver verdicts and reconstructs the applied group rewards.

```bash
WORK="$PWD/runs/escape-training"
BASE="$WORK/base"
python scripts/replicate.py model --download --work "$WORK" --base "$BASE"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONHASHSEED=7493
python scripts/symmetric_rlvr.py --work "$WORK/inputs" --base "$BASE" --output "$WORK/training" \
  --correctness-policy candis-escape --steps 706 --samples 8 --rank 16 --lr 1e-6 \
  --kl-beta 0.02 --temperature 0.8 --max-new-tokens 96 --max-length 2048 --seed 7493
python scripts/audit_escape_training.py --work "$WORK/inputs" --native \
  --training "$WORK/training" --output "$WORK/escape-native.json"
```

The escape study includes a comparison with the earlier model on its archived training draws and a measured comparison from both trained checkpoints on the CPU search residual. [Training evidence](../evidence/v3.6/escape-training/README.md) · [Residual search](escape-search.md)

### Earlier all-verified policy and its held-out evaluation

```bash
WORK="$PWD/runs/symmetric"
BASE="$WORK/base"
python scripts/replicate.py model --download --work "$WORK" --base "$BASE"
python -m unittest discover -s scripts/tests -p 'test_symmetric*.py'
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python scripts/symmetric_rlvr.py \
  --work "$WORK/inputs" --base "$BASE" --output "$WORK/training" --correctness-policy all-verified
python scripts/symmetric_evaluate.py generate --trained "$WORK/training" \
  --base "$BASE" --work "$WORK/evaluation"
python scripts/symmetric_evaluate.py score --trained "$WORK/training" --work "$WORK/evaluation"
```

Training saves a rolling optimizer and adapter checkpoint every 16 groups. Use the same training command with `--resume` after an interruption with a completed checkpoint. The regular evaluation generator checks the base and adapter receipts, reproduces all 649 archived seeds, and emits eight draws per input. The scorer records each completion and its frozen native outcome. It checks candidate discoveries with the wider scope-4 and scope-5 transfer solver and aggregates per-input verified pairs. The pivot audit separately compares these pairs with both the eligible and the raw complete one-step mutation menu after normalization.

## Independently replay and package evidence

The archived independent auditor checks every credited surface, surfaces which could have been credited, and every CanDis error in fresh JVMs. Build an isolated checkout of its pinned artifact revision and run it against the new evaluation directory.

```bash
AUDITOR="$WORK/frozen-auditor"
git worktree add --detach "$AUDITOR" "$(cat evidence/v3.6/matched-706/provenance/artifact-commit.txt)"
(cd "$AUDITOR" && bash scripts/acgn_fetch.sh && bash scripts/verifier_build.sh)
python scripts/symmetric_evaluate.py confirm --work "$WORK/evaluation" --artifact "$AUDITOR"
python scripts/symmetric_archive.py --training "$WORK/training" --work "$WORK/evaluation" \
  --output "$WORK/evidence"
```

The package contains the training, generation, per-draw scoring and independent native replay ledgers, the parent hashes, and a SHA-256 manifest. The paired comparison reports changes in typing, repetition among typed draws, outside-full-menu pair yield, and pivot input coverage relative to the archived ordered direct arm. It includes separate human and synthetic cohorts, their gained and lost input/pair counts, and 95% paired input-bootstrap intervals conditional on the single training and sampling seed.

The resource ledger records one CUDA-event interval and one host elapsed time for each actual eight-way decode, and SAT4J calls, Rewarder SAT calls, and elapsed verification time for every ordered candidate slot. At prefixes 1, 4, and 8 each input pays for the entire decode that actually ran. The solver costs sum over the corresponding observed prefix. The search wall-time sum includes prompt preparation, decoding, inter-batch ledger overhead, and verification. Model setup, final verification overhead, and independent confirmation sit outside those prefix totals.
