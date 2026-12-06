# Retrieval and mutation from verified model proposals

## Live frontier-conditioned model search

`scripts/frontier_model.py` runs the same frozen Qwen adapter in two conditions. Both retrieve up to two verified BM25 demonstrations from the 740-pair v3.6 training bank. Each model draw uses the original predicate and declarations. In the frontier condition it also receives the most recent verified rewrite as a starting point. If that rewrite exceeds the reserved prompt space, earlier verified rewrites are tried in reverse discovery order. With no fitting pivot, both conditions use the original prompt. Held-out discoveries stay local to their input and arm.

```bash
WORK="$PWD/runs/cohort"
for condition in open frontier; do
  python scripts/frontier_model.py --work "$WORK" --base "$BASE" --adapter "$ADAPTER" \
    --condition "$condition" --exclusion discoveries --output "$PWD/runs/live-$condition" --batch-size 8
done
```

Set `BASE` to the pinned local Qwen snapshot and `ADAPTER` to the trained adapter folder beside its completed `report.json`. Each arm spends 32 slots per predicate, allocating model draws at slots 1, 2, 9, 10, 17, 18, 25 and 26. All other slots draw uniformly from distinct untested normalized mutation keys across reachable verified parents. The source remains the verification target throughout. With the published discovery-only setting, both decoders mask every previously observed spelling of a discovered normalized key, including its sampled token sequences. A new spelling can still be proposed by the model and consumes a slot even if the verifier maps it to a known key.

Independent predicates are batched at the same slot. Each predicate and neural ordinal has its own common random stream, and each batch uses the same left-padding width across conditions. A 144-token reserve for the frontier keeps the BM25 examples and the original predicate intact. Each model ledger row records the selected training examples, prompt hash, frontier parent and earlier slot, sample seed, output token IDs, and batch wall and CUDA-stream times. It also records the exact number and digest of blocked token sequences. Each entry in `mask_sources` gives the normalized discovery key, the first slot for an observed spelling, and the slots supplying distinct sampled token sequences for that spelling. Summing per-draw GPU seconds counts each batch once. CUDA-stream elapsed includes gaps between kernels. The protocol also records when GPU allocation began so the reserved interval can include idle time during verification. Cold startup is reported separately. To count how often conditioning changed the prompt and the output and to validate the matched random streams, run the paired ledger audit.

```bash
python scripts/frontier_feedback_audit.py --open "$PWD/runs/live-open" \
  --frontier "$PWD/runs/live-frontier" --tokenizer "$BASE" --output "$PWD/runs/live-feedback-audit.json"
```

The current default also excludes every previously sampled neural token sequence for this input. [CPU-first experiment and mask semantics](../evidence/v3.6/escape-residual/README.md)

The published integrated arm uses the same `--condition frontier` command with the completed 706-group RLOO adapter. Its receipt sets the arm ID to `bm25-frontier-rloo`.

## Direct-RLVR pivots on frozen v3.6

In the 706-update replication, 55 of the 58 discoveries unique to the direct model’s eight-draw sample were outside the full one-step mutation menu. A follow-up spent eight model draws and 24 mutation draws per input. Mutating verified model pivots found 378 rewrites on 209 inputs. Always mutating the original after those same eight model draws found 273 on 209 inputs. Pure uniform mutation found 252 on 197 inputs. This experiment used the archived direct model outputs and no retrieval. [All 58 rewrites, draw accounting, and replay instructions](../evidence/v3.6/pivot-search-32/README.md)

## Earlier retrieval-assisted search

The first eight slots draw from the original predicate's mutation menu. The next eight slots are model proposals with found-output exclusion. In the final sixteen slots the hybrid mutates verified model answers outside that original menu, cycling through eligible answers. When there is no usable answer, it mutates the original predicate. Each candidate is verified against the original predicate and declarations. The paired control shares the first sixteen proposals and spends its last sixteen slots at the original predicate.

## Replay the historical demonstration selections

Use the Python environment from the [training setup](replication.md). Retrieval runs on CPU with the training bank and labels supplied in this artifact.

```bash
python scripts/replay_retrieval.py --output runs/retrieval-replay
```

This checks all selected examples, their order and model-visible content for 649 predicates in each of three arms. BM25 scores are floating point, and the check allows for last-bit differences in the unprompted score. The input manifest records the original uncompressed file digests and the digest of the ordered selections. The expanded bank contains 887 verified training pairs. Each transfer score includes four trials on other training predicates, including zero when no usable pivot emerges. [Retrieval input manifest](../replication/retrieval/manifest.json)

## Run a two-input v3.6 example

Build the [v3.6 verifier](verifier.md) and activate the training Python environment. This example runs on CPU. It scores the archived model's candidate text anew and generates the uniform and final mutation steps with v3.6.

```bash
WORK="$PWD/runs/cohort"
OUT="$PWD/runs/hybrid-two"
python scripts/hybrid.py uniform  --work "$WORK" --output "$OUT" --inputs 2
python scripts/hybrid.py recorded --work "$WORK" --output "$OUT" --inputs 2
```

Read `$OUT/recorded/comparison.json` for the hybrid, the original-predicate control, and uniform mutation. The two-input check yielded 2, 1 and 0 distinct discoveries, respectively. Choose a new output directory for a different cohort. Omitting `--inputs` selects all 649 predicates. This replay measures the archived model's proposals under the frozen v3.6 verifier. It does not regenerate those proposals with new weights. [Two-input result](../evidence/v3.6/hybrid-two-inputs.json)

## Rebuild the bank from archived training proposals on v3.6

The two full historical RLVR training trajectories are included. A CPU reader checks every update against the sealed input schedule, reconstructs training novelty counts, and verifies the decompressed bytes against the original ledger SHA-256. To rebuild the initial bank with these archived direct-model candidates and fresh v3.6 verdicts, run the following in the training Python environment. This stage uses no model weights.

```bash
python scripts/training_ledger.py direct706
python scripts/training_ledger.py sft706
python scripts/hybrid.py recorded-bank --work "$WORK" --output "$PWD/runs/bank-from-recorded"
python scripts/audit_training_bank.py --work "$WORK" --bank "$PWD/runs/bank-from-recorded"
```

The clean-clone build admitted 740 distinct pairs on 567 training inputs. All 740 matched the historical initial bank. The audit found no overlap with the 848 excluded input keys or held-out groups. [v3.6 training-bank receipt](../evidence/v3.6/training-bank.json) · [Compressed verified bank](../evidence/v3.6/initial-bank.jsonl.gz)

## Reproduce the earlier retrieval-assisted training pilot

First complete the [four-arm replication](replication.md) in `$WORK`. The commands below use its direct 706-update adapter and training ledger. The default model location is `$WORK/base`. If using an existing local snapshot, supply `--base /path/to/snapshot` on stages that use it. Use a fresh output directory.

```bash
set -e
OUT="$PWD/runs/hybrid-full"
for stage in uniform bank pilot compare; do
  python scripts/hybrid.py "$stage" --work "$WORK" --output "$OUT"
done
```

1. **Uniform** creates the original mutation menus and an empty discovery history per input, then scores up to 32 draws each. Its first eight draws are shared across the hybrid arms.
2. **Bank** verifies seeded mutations and candidates from the direct model's training ledger. It excludes held-out groups, ambiguous source groups, the training reserve and the pilot queries. The bank retains nonteacher pairs with explicit CanDis disagreement and supporting SAT evidence.
3. **Pilot** retrieves training demonstrations for 48 training inputs, updates the direct adapter using verifier rewards, then expands the bank using fresh verified training discoveries and mutations from existing answers.
4. **Compare** supplies BM25 examples to the direct parent. The optional historical ranking study can be reproduced by adding `--historical-rankers` to both the `labels` and `compare` stages. The historical `labels` stage measures intrinsic and transfer yield on training predicates. The current live policy uses BM25. For an empty original mutation menu, the actual-draw comparison uses 32 open model draws starting from zero finds. The per-arm `*-search/comparison.json` files give the allocated-slot comparisons. The separate `retriever-comparison.json` gives the actual-draw comparison.

Changes in v3.6 verdicts or model proposals can change the bank, labels and final counts. The historical comparisons use the saved bank and policies. [Historical replay](results.md)
