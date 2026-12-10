# Independent replay of the v3.7 residual search

The three search seeds are 7494, 7495 and 7496. Each seed uses both frozen Qwen3.5-4B adapters. Each arm gets 5,192 neural draws and three mutation slots per neural draw. The CPU handoff determines which held-out predicates receive those draws. Both arms inherit the same evaluated keys and native decisions. An exhausted mutation slot still spends one slot. See the [registered design](../design.json) and [CPU handoff](../handoff.json).

## Reproduction

Run these commands at the artifact root. The standard-library scripts read the pinned experiment files in place. The native command also needs Java 17 and the v3.7 verifier, semantic checker and normalizer built by `scripts/verifier_build_v37.sh`. The checks use the release tag at `.deps/acgn-v3.7`.

```sh
export PYTHONPATH="$PWD:$PWD/scripts"
python scripts/v37_transfer_audit.py
python scripts/v37_search_audit.py
python scripts/v37_search_stats.py
python scripts/v37_recovery_audit.py
```

The first command recounts the transfer of archived v3.6 discoveries to v3.7. The second replays each sealed draw and all native verdicts. The third recounts the surviving discoveries directly from the six slot logs and the cardinality-witness ledger. The fourth checks the interrupted standard-policy attempts against the final trajectory, including the independent native counterexample that rejects the timed-out spelling.

For a fresh native replay under the registered tag, give the audit a separate output directory. Either native check writes several ledgers and a checksum manifest.

```sh
python scripts/v37_transfer_audit.py --native --output build/v3.7/replay-v36-discoveries
python scripts/v37_search_audit.py --native --output build/v3.7/replay-fresh-discoveries
python scripts/v37_search_audit.py --output build/v3.7/replay-fresh-discoveries
```

## What the ledgers count

- `bounded.jsonl.gz` records fresh verification for each distinct submitted (original input, output spelling). Every online credit requires a typed resolved Alloy predicate, discrepancy-free nonvacuous SAT checks at scopes 3, 4 and 5 in the original declarations, positive Rewarder verdict, distinct normalized key from the source and every teacher, and exclusion by both CanDis recognition channels. The worker reports the pinned v3.7 pipeline version. The same predicate is checked against the original source even when generated several mutation hops away.
- `stress.jsonl.gz` stores the resolved ASTs for every credited spelling. If either AST contains an explicit cardinality node, SAT4J checks scope/bitwidth 8/3, 8/4 and 16/4. Each counterexample carries assignments and different truth values on the original source and that exact spelling. Timeouts and worker failures are recorded as inconclusive. An empty list of probes means the resolved ASTs did not trigger the cardinality check.
- `pairs.jsonl.gz` groups by original input and normalized candidate. A witness for any credited spelling excludes that pair wherever it appeared in the six runs. A descendant with a refuted ancestor retains its own original-relative result. Reached inputs have at least one surviving pair. Two predicates with different input keys can each earn credit for the same spelling.
- `per-input.jsonl.gz` and `summary.json` expose the candidate counts, producing stage, human/synthetic origin, seed pairing and denominators. The typed-repeat denominator is all well-typed neural draws. The numerator counts draws whose normalized keys had already been evaluated for that input, including inherited CPU and intervening symbolic attempts. Distinct decoded token bodies can normalize to the same key.
- `statistics.json` lives in the [study directory](../). It reports seed-by-seed yields, paired gains/losses and 10,000 paired bootstrap resamples over the eligible parent groups, preserving both arms and all three seeds in each resample. An exact two-sided sign statistic addresses consistency across the three search seeds. All estimates condition on these two trained checkpoints. The primary counts pool concrete witnesses from the six v3.7 runs. The separate historical sensitivity also excludes normalized pairs with a concrete witness under earlier v3.6 runs.

At seed 7495 the standard arm twice stopped on a typed symbolic candidate after its two 60-second verifier calls timed out. The recovery driver repeats the ordinary checks. After two typed timeouts it accepts only a concrete scope-3 SAT mismatch as grounds to reject that exact candidate. Its independent witness and the action hashes for the two interrupted prefixes are in the [recovery directory](../recovery/). Failed attempts have separately reported costs and contribute zero candidates to the comparison.

All equivalence evidence has finite scope. The primary count includes unselected predicates and flags inconclusive wider probes separately. A stricter subtotal excludes inconclusive selected predicates.
