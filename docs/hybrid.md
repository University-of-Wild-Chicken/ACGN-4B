# BM25 Retrieval, Frontier Conditioning & Pivot Mutation

[← Documentation Index](README.md)

This guide covers running the live BM25 frontier-conditioned model policy (`scripts/frontier_model.py`), rebuilding and auditing the 740-pair v3.6 training retrieval bank on CPU, and replaying earlier pivot-search and retrieval comparisons.

---

## 1. Live Frontier-Conditioned BM25 Search (v3.6)

`scripts/frontier_model.py` runs any frozen Qwen3.5-4B adapter in two matched conditions using up to two alpha-invariant BM25 examples from the embargoed 740-pair v3.6 training bank:
* **`--condition open` (root prompt):** Keeps the original predicate, declarations, and BM25 demonstrations throughout.
* **`--condition frontier` (frontier prompt):** Appends the most recent verified discovery for that input when it fits inside the 144-token frontier reserve (falling back through earlier discoveries in reverse order while preserving identical BM25 examples and left-padding widths).

```bash
WORK="$PWD/runs/cohort"
for condition in open frontier; do
  python scripts/frontier_model.py \
    --work "$WORK" --base "$BASE" --adapter "$ADAPTER" \
    --condition "$condition" --exclusion discoveries \
    --output "$PWD/runs/live-$condition" --batch-size 8
done
```

* Set `BASE` to the pinned local `Qwen3.5-4B` snapshot and `ADAPTER` to a trained adapter folder (e.g., `replication/adapters/ordered/adapter` or `rloo/adapter`, beside its `report.json`).
* Each arm runs 32 slots/input, scheduling neural draws at slots `1, 2, 9, 10, 17, 18, 25, 26` and without-replacement multi-hop mutations on all other slots (always verifying against the original source).
* **Exclusion modes:** `--exclusion discoveries` matches the published frontier study (blocking previously observed spellings/token paths of discovered keys); the current default (`all`) additionally blocks *every* previously sampled neural token sequence for that input ([CPU-first residual protocol](../evidence/v3.6/escape-residual/README.md)).
* **Integrated RLOO arm:** Passing `--condition frontier` with `replication/adapters/rloo/adapter` records arm ID `bm25-frontier-rloo`.

### Paired feedback & seed-alignment audit

Verifies matched random streams, blocked token digests, and counts how often frontier feedback changed prompts and model outputs:

```bash
python scripts/frontier_feedback_audit.py \
  --open "$PWD/runs/live-open" --frontier "$PWD/runs/live-frontier" \
  --tokenizer "$BASE" --output "$PWD/runs/live-feedback-audit.json"
```

Ledgers record BM25 example IDs, prompt hashes, frontier parent/slot provenance, sample seeds, token IDs, `mask_sources`, per-batch wall time, CUDA-stream time (summed per draw so each batch counts once), and GPU allocation timestamps (separating cold startup).

---

## 2. Rebuild & Audit the v3.6 Training Retrieval Bank (CPU)

Rebuilds the initial training-only bank from archived direct-RLVR training proposals using fresh v3.6 verification (zero GPU or model weights required):

```bash
python scripts/training_ledger.py direct706
python scripts/training_ledger.py sft706
python scripts/hybrid.py recorded-bank --work "$WORK" --output "$PWD/runs/bank-from-recorded"
python scripts/audit_training_bank.py --work "$WORK" --bank "$PWD/runs/bank-from-recorded"
```

The clean-clone build admitted **740** distinct verified pairs across 567 training inputs—matching the historical initial bank with zero overlap against the 848 excluded input keys or held-out groups ([v3.6 bank receipt](../evidence/v3.6/training-bank.json) · [compressed bank](../evidence/v3.6/initial-bank.jsonl.gz)).

---

## 3. Earlier Pivot Search & Retrieval Replays

### Direct-RLVR pivots without retrieval (32 draws)
In the 706-update v3.6 replication, 55 of 58 direct-only 8-draw discoveries lay outside the full one-step menu. Spending 8 model draws + 24 mutations from verified off-menu pivots found **378** rewrites on 209 inputs vs. **273** on 209 for original-only continuation and **252** on 197 for uniform mutation ([full catalogue & replay instructions](../evidence/v3.6/pivot-search-32/README.md)).

### Two-input v3.6 CPU smoke replay
Re-scores archived model text and runs uniform + final mutation steps under v3.6 on CPU (omit `--inputs` for all 649 predicates):

```bash
WORK="$PWD/runs/cohort"
OUT="$PWD/runs/hybrid-two"
python scripts/hybrid.py uniform  --work "$WORK" --output "$OUT" --inputs 2
python scripts/hybrid.py recorded --work "$WORK" --output "$OUT" --inputs 2
```

Read `$OUT/recorded/comparison.json` (two-input reference yielded 2 hybrid, 1 original-control, and 0 uniform discoveries; [receipt](../evidence/v3.6/hybrid-two-inputs.json)).

### Replay historical BM25 / yield / transfer demonstration selections (CPU)

```bash
python scripts/replay_retrieval.py --output runs/retrieval-replay
```

Checks selected examples, order, and model-visible text across all 649 predicates for all three historical retrieval rankers on the 887-pair expanded bank (allowing last-bit floating-point differences in unprompted BM25 scores; [manifest](../replication/retrieval/manifest.json)).

### Earlier 8-root / 8-model / 16-mutation pilot recipe

After completing [replication.md](replication.md) in `$WORK`, run (pass `--base /path/to/snapshot` if reusing a local snapshot; add `--historical-rankers` to `labels` and `compare` to reproduce the intrinsic/transfer yield rankers):

```bash
set -e
OUT="$PWD/runs/hybrid-full"
for stage in uniform bank pilot compare; do
  python scripts/hybrid.py "$stage" --work "$WORK" --output "$OUT"
done
```

1. **`uniform`** builds original menus and scores up to 32 uniform draws (sharing the first 8 across arms).
2. **`bank`** verifies seeded mutations and direct-RLVR training candidates, excluding held-out, ambiguous, reserve, and pilot inputs.
3. **`pilot`** retrieves examples for 48 training inputs, runs continuation RLVR with an outside-menu reward, and expands the bank.
4. **`compare`** evaluates BM25 demonstrations on the direct parent (using 32 open draws on the two empty-menu inputs for actual-draw comparison). Historical pre-v3.6 results are archived in [results.md](results.md).
