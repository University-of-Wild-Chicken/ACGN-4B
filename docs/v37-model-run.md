# Replaying the v3.7 model comparison

The two policies use the archived 706-update standard RLOO and CanDis-escape RLOO adapters. Both mask all earlier sampled token bodies per input. The comparison changes the canonicalizer, verifier, training demonstration eligibility and CPU residual while keeping the weights fixed. The three paired continuation seeds are 7494, 7495 and 7496. The allocation seed is 7493 for all six runs.

From the repository root, use an environment with the frozen evaluation dependencies and CUDA. Set `BASE` to the Qwen/Qwen3.5-4B snapshot recorded in [the model receipt](../replication/qwen3.5-4b.json). The runner validates every model file and both adapter digests. Set `STUDY` to a fresh results directory containing a copy of [the registered design](../evidence/v3.7/full-menu-multiseed/design.json) and the completed `v37_cpu.py` handoff. Set `WORK` to a separate fresh working directory.

```bash
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
python scripts/v37_bank.py --work "$WORK" --output "$STUDY/retrieval"
python scripts/v37_published_series.py --base "$BASE" --work "$WORK" --study "$STUDY"
```

The bank builder checks the 740 archived training examples against v3.7 and records each decision in `retrieval/native.jsonl.gz`. It checks source and teacher exclusion, normalizes the candidate, checks the Rewarder and CanDis result at scope 3, and rechecks accepted examples at scopes 4 and 5. A second check rejects held-out keys or groups before constructing the BM25 index. Where normalization and menu membership agree, the builder retains the original example ID used to resolve retrieval ties.

Each arm receives 5,192 neural draws plus three symbolic slots per neural draw. The same residual inputs and allocations are used in all six arms. Five rounds of two neural draws and six symbolic slots precede rounds of one neural draw and three symbolic slots. Each input starts with its completed CPU history. Accepted pivots can condition later neural draws and supply new mutation starting points.

The published-series command replays every prompt, retrieved example ID, exclusion mask, seed, conditioning parent and decode batch before sealing an arm under `seed-<seed>/<arm>/`. To replay one archived arm independently, use the study itself as the work path and direct the new receipt to a fresh file.

```bash
python scripts/v37_model.py audit --base "$BASE" --study "$STUDY" --work "$STUDY" \
  --seed 7494 --arm escape-all --audit-output "$WORK/replay-prompt-audit.json"
```

The arm-level `summary.json` counts online discoveries. Use the subsequent pooled native and larger-scope cardinality audit for comparisons of surviving rewrites.

To compare the tokenized initial prompts under the two retrieval banks, run `python scripts/v37_retrieval_prompts.py --base "$BASE" --study "$STUDY"`. The resulting `retrieval/initial-prompt-comparison.json` records changed prompt and example IDs, an ordered digest over all 649 before/after prompt pairs, and the subset of changes on the v3.7 residual. This comparison precedes any model generation or frontier feedback.

## Recovering a double verifier timeout

Seed 7495 standard RLOO stopped twice on the same pivot mutation before promoting or rejecting it. Both attempts reached 1,523 neural draws. The frozen canonicalizer timed out twice within each attempt on that candidate. The [incident](../evidence/v3.7/full-menu-multiseed/recovery/7495-rloo-incident.json) records the original declarations, both formulas, the call stack and the recovery decision. The [separate failed-attempt costs](../evidence/v3.7/full-menu-multiseed/recovery/7495-rloo-failed-costs.json) count those partial runs outside the completed arms.

The published-series command runs both seed 7494 arms and the seed 7495 escape arm with the archived original runner. It enables the conditional recovery for the seed 7495 standard arm and both seed 7496 arms. Use `--check` to validate the bank, CPU handoff, frozen drivers and schedule before GPU decoding. After two typed 60-second timeouts, the guard runs the same v3.7 semantic verifier with the original context, source, candidate and scope-3/width-3 bounds. It accepts only a concrete SAT4J counterexample as grounds for rejecting that draw. Any other verdict stops the arm. The resulting row retains the strict timeout observations, the frozen semantic result, its solver instance and the policy digest. The completed arm contains and pays for both strict attempts and the semantic check. All discoveries pass the usual strict CanDis checks. The digests over deterministic per-draw data in `recovery/` permit independent comparison of the interrupted prefixes against the completed arm.
