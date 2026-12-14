# Reproduce the Pre-Registered Three-Seed Replication

[← Documentation Index](README.md)

This recipe replicates the all-sampled comparison between the frozen **Standard RLOO** and **Escape RLOO** adapters across three fresh paired search seeds (`7494`, `7495`, `7496`) on the same **406** full-menu CPU misses, using the pre-registered protocol and statistical plan.

* [Pre-run registration (`protocol.json`)](../evidence/v3.6/full-menu-multiseed/protocol.json) · [Statistical plan](../evidence/v3.6/full-menu-multiseed/statistical-plan.md) · [Results & statistics](../evidence/v3.6/full-menu-multiseed/results.md) · [CPU & adapter recipe](full-menu-406-run.md)

---

## Prerequisites

1. Build the frozen v3.6 verifier ([verifier.md](verifier.md)) and activate the pinned GPU environment ([replication.md](replication.md)).
2. Set `BASE` to the verified local `Qwen3.5-4B` snapshot. All input schedules, bundled adapters, archived CPU-stage artifacts, and the training-only BM25 bank are already in the repository.

## End-to-End Reproduction Commands

Run from the repository root with a fresh working directory `WORK` (`full_menu_multiseed.py` verifies the registration SHA-256 before decoding):

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
WORK="$PWD/runs/full-menu-multiseed"

# Run all 6 continuations serially (seeds 7494, 7495, 7496 x {rloo-all, escape-all})
python scripts/full_menu_multiseed.py --work "$WORK" --base "$BASE" --evidence "$WORK/sealed"

# Independent native scope 3-5 replay + larger-scope cardinality stress checks
python scripts/multiseed_verify.py --root "$WORK/sealed" --native
python scripts/multiseed_verify.py --root "$WORK/sealed"

# Compute pre-registered statistics, prefix curves, and tables
cp evidence/v3.6/full-menu-multiseed/{protocol.json,statistical-plan.md} "$WORK/sealed/"
python scripts/fullmenu_multiseed_statistics.py --study "$WORK/sealed" > "$WORK/sealed/statistics.json"
python scripts/multiseed_prefixes.py --study "$WORK/sealed" > "$WORK/sealed/prefixes.json"
python replication/historical-paper/render_matched_seeds.py "$WORK/sealed" "$WORK/multiseed-table.tex" --markdown "$WORK/sealed/results.md"
```

---

## Protocol & Seed Derivation

* **Serial execution & arm ordering:** One inference process runs at a time to avoid GPU contention. Seed `7494` runs `rloo-all` then `escape-all`; `7495` reverses the order; `7496` restores it.
* **Fixed controls:** Every arm shares the archived 406-input CPU handoff, the exact 12- or 13-probe allocation (320 inputs receive a 13th; 5,192 neural + 15,576 mutation slots), all-sampled token blocking, temperature `0.8`, 96-token horizon, BM25 ranking, frontier feedback, and the two frozen 706-update adapters.
* **Paired random streams:**
  * *Neural proposals:* Derived from `(fresh_seed, "frontier-bm25-v1", input_key, per_input_model_ordinal)`.
  * *Symbolic mutations:* Derived from `(fresh_seed, "frontier-distinct-v1", input_key, absolute_slot_ordinal)` (where absolute ordinal includes supplemental CPU checks).
  * Both arms within a seed share these streams (though trajectories diverge as different discoveries appear). An isolated symbolic engine instance keeps seed `7493` fixed for the CPU handoff and allocation function.
* **Resource accounting:** Continuation metrics include model startup, elapsed wall time, SAT4J calls, and CUDA-stream time measured on one RTX 5080 (exact package versions recorded in each arm's `protocol.json`). End-to-end tables charge the shared CPU screen once per pipeline.

## Independent Prompt & Mask Replay Audit

Replays prompts, blocked token sequences, neural/symbolic seeds, and CUDA-event accounting for any sealed arm (shown for seed `7494` `escape-all`):

```bash
CPU="$PWD/evidence/v3.6/full-menu-406"
ARM="$WORK/sealed/seed-7494/escape-all"
python scripts/residual_feedback_audit.py \
  --screen "$CPU/cpu-screen" --full-root "$CPU/full-root" \
  --tokenizer "$BASE" --arm "$ARM" \
  --output "$WORK/7494-escape-prompt-replay.json"
cmp "$WORK/7494-escape-prompt-replay.json" "$ARM/prompt-audit.json"
```

Compressed, SHA-256-named snapshots of the preceding runner and auditor sources are retained under [`evidence/v3.6/full-menu-multiseed/sources`](../evidence/v3.6/full-menu-multiseed/sources).
