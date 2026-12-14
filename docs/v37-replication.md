# CanDis v3.7 Replication: Verifier Build, CPU Screen & Transfer Search

[← Documentation Index](README.md)

**ACGN/CanDis v3.7** (`f80b6012ba8082c8ec1c8f826276e78a35e8d434`, pipeline `canonical-alloy-pipeline-v45-projected-support`) extends CanDis v3.6 (`444c4079`) by mechanizing in Lean 4 and integrating guarded generalizations of the static relational-algebra pruning catalog of **RexGen** (Wang et al., ABZ 2018)—covering set containment and difference, product/join/converse distribution, closure and transitivity, and carrier-guarded endpoint support—into typed normalization and e-graph saturation.

The [registered transfer protocol](../evidence/v3.7/full-menu-multiseed/design.json) upgrades only the canonicalizer/verifier release while holding the 649 held-out predicates, both v3.6-trained `Qwen3.5-4B` adapters, the three paired search seeds (`7494`–`7496`), and total draw budgets fixed. Running the two-stage CPU screen again on all 649 predicates establishes the new 409-input residual (217 human) shared by all six continuations.

## Pinned v3.7 Build Inventory & Archived Outcomes

| Component / Outcome | Value / Path |
| --- | --- |
| Upstream release | [ACGN v3.7](https://github.com/AlexandervonWu/ACGN/releases/tag/v3.7) ([`deps/acgn-v3.7.json`](../deps/acgn-v3.7.json)) |
| Annotated tag / commit | `6d8f7a3e01447ba2bf27f51e20b6cbe4b251b304` / `f80b6012ba8082c8ec1c8f826276e78a35e8d434` |
| Coexisting checkout / classes | `.deps/acgn-v3.7` · `build/v3.7/verifier/classes` |
| Fixed-trajectory transfer | 47 / 1,100 (4.3%) CPU pairs absorbed; **35 / 1,128 (3.1%)** v3.6 neural pairs absorbed (**96.9% survive**) |
| Fresh v3.7 CPU screen (0 GPU s) | 1,067 pairs on 240 / 649 inputs (86 / 303 human), 11.3 min, 108,882 SAT calls → **409 misses (217 human)** |
| Requalified BM25 training bank | **733 / 740 (99.1%)** retained outside v3.7 |
| 3-seed transfer means (`7494`–`7496`) | Standard `279.3` pairs / `32.0` human vs. Escape `273.0` / `30.0` (pooled **66 / 217** human; **152 / 303** w/ CPU; **108 / 108** `#` refuted) |

> **Retraining from scratch on v3.7:** To retrain both RLOO adapters directly on CanDis v3.7 feedback rather than transferring the v3.6 checkpoints, see [v37-training.md](v37-training.md) and [v37-trained-rloo.md](v37-trained-rloo.md).

## Prepare the Verifier

Run these commands from the ACGN-4B repository root. The v3.6 and v3.7 build directories coexist cleanly; the default dependency remains v3.6 for historical replays. Pass a local ACGN Git checkout path as the final argument to `acgn_fetch.sh` for offline builds.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
bash scripts/acgn_fetch.sh
bash scripts/verifier_build.sh
bash scripts/acgn_fetch.sh --v3.7
bash scripts/verifier_build_v37.sh
python -m rl.equality_explorer.check_verifier build/v3.7/verifier/classes .deps/acgn-v3.7
python scripts/v37_release_controls.py
```

The release pin verifies both the annotated tag object and the peeled commit. `verifier_build_v37.sh` validates upstream runtime JARs and compiles the typed Java workers. `v37_release_controls.py` exercises both a relational-algebra equivalence newly recognized by CanDis v3.7 and a false variant rejected by SAT4J on both releases.

## Repeat the Search

Choose two fresh directories (`STUDY` for results, `WORK` for scratch files), copy the registered design, and set `BASE` to the pinned local `Qwen/Qwen3.5-4B` snapshot described in [v37-model-run.md](v37-model-run.md). Run inside the CUDA evaluation environment:

```bash
mkdir -p "$STUDY" "$WORK"
cp evidence/v3.7/full-menu-multiseed/design.json "$STUDY/"
python scripts/v37_cpu.py --stage all --root "$STUDY" --work "$WORK/cpu"
python scripts/v37_cpu.py --stage audit --root "$STUDY"
python scripts/v37_cpu_audit.py --native --root "$STUDY"
python scripts/v37_bank.py --work "$WORK/model" --output "$STUDY/retrieval"
python scripts/v37_published_series.py --base "$BASE" --work "$WORK/model" --study "$STUDY"
python scripts/v37_search_audit.py --native --root "$STUDY"
python scripts/v37_transfer_audit.py --native --output "$STUDY/transfer"
python scripts/v37_search_stats.py --study "$STUDY" --write
python scripts/v37_comparison.py --study "$STUDY" --output "$STUDY/version-comparison.json"
python scripts/v37_costs.py --study "$STUDY" --write
python replication/historical-paper/render_v37.py "$STUDY" --markdown "$STUDY/results.md"
```

* **CPU screen design:** Stage 1 runs 32 slots per input without repeating evaluated normalized keys. On zero-hit inputs, Stage 2 scores all remaining eligible full root-menu spellings (including untested spellings sharing a previously tested key). CPU hits and histories are frozen before residual budget allocation.
* **Seed-7495 timeout recovery:** The published series uses the strict runner for the first three arms (seed 7494 both arms, seed 7495 Escape). From seed 7495 Standard RLOO onward, two successive typed 60-second CanDis timeouts allow a negative decision **only** if SAT4J produces a concrete scope-3/bitwidth-3 counterexample for the exact original predicate and candidate. Every positive discovery gate remains unchanged; see [v37-model-run.md](v37-model-run.md) and the [incident records](../evidence/v3.7/full-menu-multiseed/recovery/).

## Offline CPU Audit & Verification

Verify the archived manifest with `(cd evidence/v3.7/full-menu-multiseed && sha256sum -c SHA256SUMS)`. Both CPU and neural audits apply the larger-scope cardinality checks (`8/3`, `8/4`, `16/4`) independently of search-time reward. To audit a completed study (or replay `STUDY=evidence/v3.7/full-menu-multiseed` offline without re-invoking the JVM):

```bash
python scripts/v37_cpu_audit.py --root "$STUDY"
python scripts/v37_search_audit.py --root "$STUDY"
python scripts/v37_transfer_audit.py --output "$STUDY/transfer"
python scripts/v37_search_stats.py --study "$STUDY"
python scripts/v37_comparison.py --study "$STUDY"
python scripts/v37_costs.py --study "$STUDY"
```

On a fresh trajectory, SAT witness search and wall time can vary; each recorded result binds its own receipts, costs, and counterexamples. See the [archived transfer report](../evidence/v3.7/full-menu-multiseed/results.md) for the sealed reference trajectory.
