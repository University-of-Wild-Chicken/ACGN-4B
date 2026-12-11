# Replaying the CanDis v3.7 Model Comparison

[← Documentation Index](README.md) · [v3.7 Replication Overview](v37-replication.md)

This guide covers the GPU residual-search stage of the CanDis v3.7 transfer study: requalifying the BM25 retrieval bank under v3.7, replaying the six matched continuations (`7494`–`7496`) using the fixed v3.6-trained **Standard RLOO** and **Escape RLOO** adapters, auditing prompts and exclusion masks, and handling the fail-closed verifier timeout guard.

Both adapters mask all previously sampled token bodies per input. Across all six arms, the canonicalizer, verifier, retrieval bank, and 409-input CPU residual (`handoff.json`, allocation seed `7493`) reflect CanDis v3.7 while adapter weights stay frozen from v3.6.

## Requalify the BM25 Bank & Run the Six Arms

From the repository root in the frozen CUDA environment, set `BASE` to the local `Qwen/Qwen3.5-4B` snapshot in [replication/qwen3.5-4b.json](../replication/qwen3.5-4b.json) (the runner checks every model weight digest and both adapter digests), `STUDY` to a results directory containing a copy of [design.json](../evidence/v3.7/full-menu-multiseed/design.json) and the completed `v37_cpu.py` handoff, and `WORK` to a fresh scratch directory:

```bash
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
python scripts/v37_bank.py --work "$WORK" --output "$STUDY/retrieval"
python scripts/v37_published_series.py --base "$BASE" --work "$WORK" --study "$STUDY"
```

* **BM25 bank requalification (`v37_bank.py`):** Rechecks all 740 archived training examples against CanDis v3.7 (`retrieval/native.jsonl.gz`), verifying source/teacher exclusion, normalization, Rewarder/CanDis disagreement at scope 3, and scopes 4–5 transfer, plus a second check rejecting held-out keys or groups. In the archived run, **733 of 740 (99.1%)** examples remained outside v3.7; wherever normalization and menu membership agree, original example IDs are preserved for tie-breaking.
* **Per-arm schedule:** Each arm spends **5,192 neural draws** plus **15,576 mutation slots** (three symbolic slots per neural draw) across the 409 residual inputs (217 human): five rounds of `2 neural + 6 mutation` followed by rounds of `1 neural + 3 mutation`. Each input inherits its completed v3.7 CPU history; verified pivots condition subsequent neural prompts and seed multi-hop mutations.

## Independent Prompt & Mask Replay Audit

`v37_published_series.py` replays every prompt, retrieved example ID, token-trie exclusion mask, seed, conditioning parent, and decode batch before sealing each arm under `seed-<seed>/<arm>/`. To replay a single archived arm independently without writing into the study directory:

```bash
python scripts/v37_model.py audit --base "$BASE" --study "$STUDY" --work "$STUDY" \
  --seed 7494 --arm escape-all --audit-output "$WORK/replay-prompt-audit.json"
```

> **Note on counts:** Arm-level `summary.json` files record online scope 3–5 discoveries. Always use the subsequent pooled native replay and larger-scope cardinality audit (`v37_search_audit.py` and `v37_search_stats.py`) for surviving rewrite comparisons—on seed 7496, cardinality refutations flipped Escape minus Standard from `+18` raw to `−11` surviving.

To compare tokenized initial prompts between the v3.6 (740-example) and v3.7 (733-example) retrieval banks prior to generation or frontier feedback:

```bash
python scripts/v37_retrieval_prompts.py --base "$BASE" --study "$STUDY"
```

This writes `retrieval/initial-prompt-comparison.json`, recording changed prompt/example IDs, an ordered digest over all 649 before/after prompt pairs, and the subset of changes on the 409-input v3.7 residual.

## Recovering a Double Verifier Timeout

During the archived transfer run, seed 7495 Standard RLOO stopped twice on the exact same symbolic pivot mutation (after 1,523 neural draws in each attempt) because CanDis v3.7 graph construction exceeded the strict 60-second deadline twice in a row.

* **Archived incident records:** [`7495-rloo-incident.json`](../evidence/v3.7/full-menu-multiseed/recovery/7495-rloo-incident.json) stores the original declarations, both formulas, the JVM call stack, and the recovery decision; [`7495-rloo-failed-costs.json`](../evidence/v3.7/full-menu-multiseed/recovery/7495-rloo-failed-costs.json) accounts separately for the two partial runs (3,046 neural draws, 1,315 decode GPU-s, 20,280 SAT calls, and at least 31.0 wall minutes outside the completed arm).
* **Fail-closed guard:** `v37_published_series.py` executes seed 7494 (both arms) and seed 7495 Escape with the original strict runner, enabling conditional recovery for seed 7495 Standard and seed 7496 (both arms). Use `--check` to validate the bank, CPU handoff, drivers, and schedule before GPU decoding. After two typed 60-second timeouts, the guard invokes the v3.7 semantic verifier on the exact original declarations, source, and candidate at scope 3 / bitwidth 3, accepting **only** a concrete SAT4J counterexample to reject that draw; any other outcome aborts the arm. The completed arm pays for both strict timeout attempts and the semantic check, while every positive discovery still clears all strict CanDis gates. Deterministic prefix digests under `recovery/` allow independent comparison of interrupted prefixes against the completed arm.
