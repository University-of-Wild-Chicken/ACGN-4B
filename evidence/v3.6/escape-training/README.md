# CanDis-escape training on Qwen3.5-4B

The control and escape policy each start from the pinned, untuned Qwen3.5-4B base, train rank-16 adapters on the same 706 training predicates in the same order, and sample eight completions per input at temperature 0.8. Both use symmetric duplicate credit, leave-one-out advantages, and exact forward KL to the frozen base with coefficient 0.02. They see the same masked declarations and predicates. The held-out inputs remain separate from training.

## Which credits change

The training verifier still records the original syntax and correctness outcomes. The optimizer pays its correctness point only for a scope-3 bounded equivalence accepted by Rewarder with an explicit CanDis mismatch, distinct canonical digests, and an empty command-rule list. It assigns zero correctness when CanDis recognizes the equivalence or when membership is unknown. Syntax, the fixed untyped penalty, typed repeat penalties, and the separate two-point distinct novelty budget use the existing rules. Training novelty also excludes normalized copies and teachers. Outside-CanDis correctness can therefore be positive even when novelty is zero.

For example, human training group 56 compares two singleton declarations. Given `V1 != V0`, both `V0 != V1` and `V1 not in V0` passed the bounded equivalence and Rewarder checks. The former had equal CanDis digests. On these fixed archived draws the gate changes its total from 1.1 to 0.1. The latter escaped CanDis, was fresh and nonteacher, and kept its total of 3.1.

On the earlier RLOO model's actual 5,648 training draws, 609 received the correctness point. Applying the new gate to those exact draws retains 166 and removes 443 CanDis-recognized credits. It changes 1,752 relative advantages in 219 groups. Of the retained credits, 20 were normalized input copies and 1 was a known teacher. [Frozen counterfactual and per-origin breakdown](previous-native.json)

Removing a correctness point changes the other seven draws' leave-one-out baselines. On the fixed earlier draws, 427 of the 443 recognized completions lost relative advantage. The gate raised the advantage of 35 novelty-credited completions, 918 typed completions rejected by the verifier, and 367 untyped completions. Those siblings kept their own rewards. Among the rejected typed completions, 249 moved from a neutral or negative advantage to a positive one. [Advantage changes by verifier outcome](paired-training.json)

## What changed on the new training trajectory

Each cell counts observed training events. Verified counts use the raw scope-3 equivalence and Rewarder result. Raw outside-CanDis draws can include known teachers, normalized copies or repeats. Distinct novelty counts exclude them. Held-out family transfer and residual-search evidence are reported separately.

| Training outcome | Earlier RLOO | Escape-gated RLOO |
| --- | ---: | ---: |
| Well-typed draws | 4,093 | 4,125 |
| Typed repeats / typed draws | 1,657/4,093 (40.48%) | 1,639/4,125 (39.73%) |
| Verified equivalent draws | 609 | 443 |
| Verified draws explicitly outside CanDis | 166 | 151 |
| Correctness points applied | 609 | 151 |
| Distinct normalized nonteacher rewrites outside CanDis | 80 | 79 |
| Training inputs with any distinct novelty | 59/706 | 61/706 |
| Human training rewrites / inputs reached | 21 / 15 | 22 / 16 |
| Generated training rewrites / inputs reached | 59 / 44 | 57 / 45 |

The new trajectory completed 706 groups with 706 nonzero optimizer updates. Each of the 11,296 training completions across both trajectories was rescored in fresh native verifier workers. The replay reproduced all checked proof fields, every applied reward component and the adaptive repeat controller. The training verifier uses Alloy scopes of 3. The held-out discovery protocol separately requires checks through scopes 4 and 5. [New native audit](escape-native.json) · [Optimizer audit](optimization.json) · [Training ledger](training/training.jsonl.gz)

Both runs used the same 706 prompt seeds and the same GPU type. The first group produced identical tokens, rewards, loss, sampled log probabilities and zero KL. Its gradient norms were 24.4730 and 24.4768. The first sampled-token mismatch was in group 2. The frozen-draw counterfactual isolates the effect of changing the reward. The two trained checkpoints give one online trajectory per condition. [Paired trace](paired-training.json) · [Exact checkpoints](../../../replication/adapters/README.md)

## Reproduce

Follow the [native verifier and GPU setup](../../../docs/replication.md) and run from the repository root. Set `BASE` to the downloaded snapshot and `WORK` to a writable workspace. The training report records the pinned snapshot, recipe, adapter hashes and full sequence of input keys by digest.

```bash
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONHASHSEED=7493
python scripts/symmetric_rlvr.py --base "$BASE" --work "$WORK/inputs" \
    --output "$WORK/training" --correctness-policy candis-escape
python scripts/audit_escape_training.py --work "$WORK/inputs" --native \
    --training evidence/v3.6/frontier/symmetric/training --output "$WORK/previous-native.json"
python scripts/audit_escape_training.py --work "$WORK/inputs" --native \
    --training "$WORK/training" --output "$WORK/escape-native.json"
python scripts/archive_escape_training.py --training "$WORK/training" \
    --reference-audit "$WORK/previous-native.json" --audit "$WORK/escape-native.json" \
    --output "$WORK/evidence" --adapter "$WORK/inference"
```

For offline reward recounting, omit `--native` and give the auditor the archived `training` directory in either evidence package. To regenerate the earlier reward policy, use `--correctness-policy all-verified`. Software, hardware, verifier identity, input schedule and source hashes are registered in the [protocol](protocol.json) and [stage report](training/report.json). The [manifest](manifest.json) records the archived measurements' file digests.
