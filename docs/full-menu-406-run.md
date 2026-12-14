# Reproduce the 406-Input Full-Menu Residual Study

[← Documentation Index](README.md)

This recipe reproduces the two-stage zero-GPU CPU sweep (**243** inputs solved, **1,100** rewrites) followed by reallocating all **5,192** neural probes and **15,576** mutation slots onto the remaining **406** CPU misses (216 human Alloy4Fun, 190 synthetic) across three arms (`rloo-discoveries`, `rloo-all`, and `escape-all`).

* [Measured 406-input results](../evidence/v3.6/full-menu-406/results.md) · [Paired intervals](../evidence/v3.6/full-menu-406/paired-intervals.json) · [Earlier 441-input protocol](../evidence/v3.6/escape-residual/README.md)

---

## Prerequisites

1. Build the frozen v3.6 verifier ([verifier.md](verifier.md)).
2. Activate the pinned GPU Python environment and set `BASE` to the verified local `Qwen3.5-4B` snapshot ([replication.md](replication.md)).
3. The repository bundles the trained 706-update adapters (`rloo` and `escape-rloo` in [`replication/adapters/`](../replication/adapters/README.md)).

## End-to-End Reproduction Commands

Run from the repository root using a fresh working directory `WORK`:

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
WORK="$PWD/runs/full-menu-406"

# Stage 1a: 32-slot without-replacement multi-hop CPU screen (649 inputs -> 208 solved)
python scripts/frontier_search.py --work "$WORK/inputs" --arm symbolic-multi --output "$WORK/cpu-screen"

# Stage 1b: Unrestricted 1-step root menu sweep on the 441 zero-hit inputs (+35 solved -> 243 total)
python scripts/escape_full_root.py --native --screen "$WORK/cpu-screen" --output "$WORK/full-root"

# Stage 2: Reallocate all 5,192 neural draws + 15,576 mutations onto the 406 misses (3 arms)
python scripts/full_menu_series.py --work "$WORK" --base "$BASE" --evidence "$WORK/sealed"

# Stage 3: Independent scope 3-5 replay, larger-scope cardinality stress checks, intervals & tables
python scripts/fullmenu406_verify.py --root "$WORK" --native
python scripts/full_menu_cpu_audit.py --native --screen "$WORK/cpu-screen" \
  --full-root "$WORK/full-root" --output "$WORK/cpu-audit"
python scripts/fullmenu406_intervals.py --study "$WORK" > "$WORK/paired-intervals.json"
python replication/historical-paper/render_full_menu.py "$WORK" --markdown "$WORK/results.md"
```

---

## Protocol & Accounting Details

* **CPU handoff (406 misses):** Stage 1a spends 32 multi-hop slots on all 649 inputs. Stage 1b enumerates the unrestricted one-step root menu for the 441 zero-hit inputs and scores 274 remaining eligible spellings, solving 35 more inputs. The remaining 406 inputs carry **181** supplemental rejected spellings across 53 predicates (including 3 aliases of already-seen normalized keys) into their zero-SAT verdict caches; prior normalized keys stay unavailable even if proposed later from a pivot. (The other 93 supplemental checks belong to the 35 CPU-solved inputs.)
* **Per-input budget (5,192 neural + 15,576 mutation slots):** Every residual input receives **12** neural probes, and the **320** lowest deterministic hashes receive a **13th** (five rounds of 2 neural + 6 mutations, followed by up to three rounds of 1 neural + 3 mutations). Neural prompts include verified BM25 training examples plus the latest verified pivot for that input; descendants come from the filtered mutation menu.
* **Seeds & ordinals:** Corpus order and per-probe neural seeds follow the 441-input study (batch composition changes with the smaller cohort). Symbolic mutation seeds use absolute ordinals (`32 + supplemental_checks + residual_slot`), so batch members can hold different absolute ordinals at the same neural probe.
* **Outputs & costs:** Each sealed arm contains `allocation.json`, `protocol.json`, `draws.jsonl.gz`, `summary.json`, `prompt-audit.json`, and `SHA256SUMS`. Cumulative time and SAT counts in the neural ledger start at the continuation; end-to-end totals charge both CPU stages once per arm, excluding offline verification and prompt audits.

## Independent Prompt & Mask Replay Audit

Reconstructs prompts, blocked token paths, seeds, and CUDA accounting independently from the CPU artifacts and tokenizer:

```bash
python scripts/residual_feedback_audit.py \
  --screen "$WORK/cpu-screen" --full-root "$WORK/full-root" \
  --arm "$WORK/sealed/escape-all" --tokenizer "$BASE" \
  --output "$WORK/replayed-prompt-audit.json"
cmp "$WORK/replayed-prompt-audit.json" "$WORK/sealed/escape-all/prompt-audit.json"
```

Historical source snapshots from the preceding 441-input run are preserved under [`evidence/v3.6/full-menu-406/sources`](../evidence/v3.6/full-menu-406/sources).
