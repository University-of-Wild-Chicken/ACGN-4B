# Training and evaluating both RLOO policies on CanDis v3.7

This experiment uses the 706-input training schedule from the original QLoRA study and the 409-input residual from the v3.7 CPU search. The [registered design](../evidence/v3.7/trained-multiseed/design.json) pins the model revision, training order, reward policies, CPU handoff, BM25 bank, search seeds and adjudication rules. The [earlier transfer study](../evidence/v3.7/full-menu-multiseed/results.md) used the same v3.7 evaluation with v3.6-trained weights.

## Reproduce the two training runs

Use the repository's GPU environment and frozen Qwen snapshot. Set `BASE` to the directory holding the files in [the Qwen receipt](../replication/qwen3.5-4b.json). Set `WORK` and `STUDY` to fresh scratch and result directories, respectively. Run the commands from the repository root.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
bash scripts/acgn_fetch.sh --v3.7
bash scripts/verifier_build_v37.sh
mkdir -p "$WORK" "$STUDY/training"
cp evidence/v3.7/trained-multiseed/design.json "$STUDY/"
cp evidence/v3.7/trained-multiseed/training/registration.json "$STUDY/training/"
python scripts/v37_train.py rloo-all --base "$BASE" --work "$WORK/train" --study "$STUDY"
python scripts/v37_train.py escape-all --base "$BASE" --work "$WORK/train" --study "$STUDY"
python scripts/v37_training_receipts.py --study "$STUDY" --write
```

See the [training guide](v37-training.md) for checkpoint recovery and the independent initialization audit. Each run starts from the same frozen NF4 backbone with a fresh rank-16 LoRA adapter and AdamW optimizer. Every input receives eight on-policy completions. The resolved source, known teachers, normalized repeats and the CanDis decision feed the rewarder. The escape condition gates the correctness point on explicit CanDis nonmembership. Both arms use leave-one-out advantages and exact forward KL to the untuned backbone. The training records contain the sampled tokens, native decisions, per-output reward components, group advantages and measured gradients. They also bind the initial trainable tensors and final adapter files. A stopped training process can resume its own most recent validated checkpoint with `--resume`.

## Replay the residual search

The search runner reads the archived v3.7 CPU handoff and the training-only retrieval bank directly from `evidence/v3.7/full-menu-multiseed/`. The two new checkpoints share the input order, per-input allocations, masks, pivot feedback and mutation budgets. The evaluator seals both training receipts and adapter hashes before generation.

```bash
python scripts/v37_trained_search.py series --base "$BASE" --study "$STUDY" --work "$WORK/search"
```

Three matched search seeds each spend 5,192 neural draws and 15,576 mutation slots per arm. For each input, the all-sampled mask blocks previously generated token bodies. Typed repeat rates compare normalized keys to the complete evaluation history. SAT or canonicalization timeouts cannot earn positive credit. After two typed timeouts the evaluator may record a negative verdict only with a concrete SAT counterexample for the original endpoints.

## Audit the rewards, cardinality checks and paired counts

```bash
python scripts/v37_fixed_training_feedback.py --study "$STUDY" --native
python scripts/v37_training_audit.py --study "$STUDY" --work "$WORK/audit" --native
python scripts/v37_trained_audit.py --study "$STUDY" --native
python scripts/v37_trained_stats.py --study "$STUDY" --write
python scripts/multiseed_prefixes.py --study "$STUDY" > "$STUDY/prefixes.json"
python scripts/v37_costs.py --study "$STUDY" --write
python paper/render_v37_trained.py "$STUDY" --markdown "$STUDY/results.md"
```

Omit `--native` and `--write` from the audit, paired-count and cost commands to replay the archived decisions. The native check resolves the endpoints against the input's original declarations and applies every larger cardinality bound to every selected spelling.

The [results](../evidence/v3.7/trained-multiseed/results.md) link the final native and statistical ledgers. Pair counts, human coverage, budget prefixes and resource curves use the post-cardinality results. The old-versus-new training comparison uses both studies' observed counterexamples on matching input and normalized-rewrite keys.
