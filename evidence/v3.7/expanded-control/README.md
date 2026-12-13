# Expanded symbolic search on CanDis v3.7 misses

All 409 predicates, including 217 human predicates, came from the sealed CPU handoff. This run used the frozen expert generator with zero model proposals. It loaded the pinned tokenizer only to reproduce the 96-token eligibility test. The three ordered seeded passes share history, so their counts describe stages of one search. The budget, stopping rules and fallback probes follow expert generation. They differ from a 5,192-draw neural run.

| After independent replay | Distinct pairs | Inputs | Human pairs | Human inputs |
|---|---:|---:|---:|---:|
| Native and stress checks | 1934 | 341 | 1101 | 207 |
| Also passed the Phase 1 Z3 and artifact filter | 1649 | 339 | 988 | 206 |

The scheduled search scored 4700 spellings. Including unscored options, the coverage census found 52818 distinct normalized input-candidate pairs. 5223 came from exhaustive enumeration of the generator's one-step root identities. An additional 2436 untyped surfaces had no normalized key. 544 generated spellings on 69 inputs had unresolved simplification obligations. Their returned keys and literal AST hashes remain in coverage. None can earn credit.

## Strict novelty

Use every non-null (input_key, normalized_candidate) in generated.jsonl.gz, including failed attempts, overlength outputs, and unvisited queue tails. Also exclude the original frozen menu for the same input. Each spelling lists all paths that generated it. Unscored options are normalized for coverage only and carry no discovery claim. The complete source expansion and the exact child lists built after each promotion are covered. The search did not enumerate descendants of unselected candidates, alternative seed schedules or arbitrary-depth compositions. Absence from this finite union does not establish that a symbolic method could never derive a rewrite.

The pairs ledger includes every off-menu bounded hit, even vetoes. Only pooled_stress values outside_selection and passed_all_stress_bounds survive. The nontrivial field additionally requires the frozen law-quality filter. Scope and stress evidence, including concrete counterexamples if present, is under each shard's audit directory. No demonstrations were selected or trained.

## Cost and reproduction

Wall time for execution and reduction was 278.7 seconds, with 104051 measured SAT4J calls and zero CUDA seconds. Curves are cumulative per worker shard. The coverage census and independent replay are separate from the scheduled search. Costs exclude the prior CPU handoff. Concurrent shard times overlap.

Use the model environment with the pinned Z3 bindings and PYTHONPATH=.:scripts. Run python scripts/v37_expanded_control.py for offline replay. Add --native --out build/replayed-expanded --jobs 2 with the pinned v3.7 workers and tokenizer for a new measurement.
