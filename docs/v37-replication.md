# Reproducing the CanDis v3.7 comparison

The [registered protocol](../evidence/v3.7/full-menu-multiseed/design.json) changes the verifier release while keeping the held-out 649-input schedule, two previously trained Qwen3.5-4B adapters, search seeds, and total search budgets fixed. Run the CPU screen again on the entire held-out set. The new residual determines the per-input allocation shared by all six continuations.

## Prepare the verifier

Run these commands at the root of ACGN-4B. The two build directories coexist. The default dependency remains v3.6 for historical replays. The fetch scripts accept a final argument with the path to a local ACGN Git checkout for offline builds.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
bash scripts/acgn_fetch.sh
bash scripts/verifier_build.sh
bash scripts/acgn_fetch.sh --v3.7
bash scripts/verifier_build_v37.sh
python -m rl.equality_explorer.check_verifier build/v3.7/verifier/classes .deps/acgn-v3.7
python scripts/v37_release_controls.py
```

The release pin identifies the annotated tag and the peeled commit. The build validates the upstream libraries and typed Java workers. The cross-version control exercises an equivalence that v3.7 newly recognizes and a false variant with a SAT counterexample on both releases.

## Repeat the search

Choose two fresh directories for results and temporary files. Create the study directory and copy the registered design before starting. Set `BASE` to the pinned local model path described in [the neural run guide](v37-model-run.md). Use its CUDA environment for the following commands.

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
python paper/render_v37.py "$STUDY" --markdown "$STUDY/results.md"
```

The published series uses the original strict runner for the first three arms. From standard RLOO on seed 7495 onward, two successive typed verifier timeouts allow a negative decision only if SAT4J supplies a concrete mismatch for the same original predicate and candidate. This recovery kept every positive gate intact. The [incident records](../evidence/v3.7/full-menu-multiseed/recovery/) document the interrupted attempts and their separate cost.

The initial CPU stage uses 32 search slots per input and excludes all previously evaluated normalized keys. For each zero-hit input the second stage scores the remaining eligible full root-menu spellings, including untested spellings that share a previously tested key. CPU hits and inherited histories are frozen before model allocation. After a run, confirm the paired arm budgets, source identity, outputs and pooled discoveries using the stored native ledgers. Both CPU and neural reports apply the larger cardinality checks independently of search-time reward.

```bash
python scripts/v37_cpu_audit.py --root "$STUDY"
python scripts/v37_search_audit.py --root "$STUDY"
python scripts/v37_transfer_audit.py --output "$STUDY/transfer"
python scripts/v37_search_stats.py --study "$STUDY"
python scripts/v37_comparison.py --study "$STUDY"
python scripts/v37_costs.py --study "$STUDY"
```

On a new trajectory, native witness search and wall time can vary. A recorded result is tied to its own receipts, costs and counterexamples. Use the [experiment report](../evidence/v3.7/full-menu-multiseed/results.md) for the archived trajectory.
