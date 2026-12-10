# CanDis v3.7 matched residual-search replication

[Read the comparison](results.md) · [Reproduce the experiment](../../../docs/v37-replication.md) · [Frozen v3.6 comparison](../../v3.6/full-menu-multiseed/results.md)

The [release pin](../../../deps/acgn-v3.7.json) and [verifier receipt](verifier/build.json) identify the code used to produce these ledgers. The [registered design](design.json) fixes the two trained checkpoints, the allocation seed, three decode seeds, the search budget per arm, the novelty definition and the cardinality checks.

- [Release controls](release-controls.json) exercise the native canonicalizer, Rewarder, SAT equivalence and counterexample decisions on both tags. The [smoke cases](verifier/smoke.jsonl) cover v3.7 parser and solver behavior.
- [CPU allocation](handoff.json) identifies every residual predicate and its neural budget. The [CPU replay](cpu-audit/summary.json) recounts and tests the actual symbolic discoveries.
- [Retrieval decisions](retrieval/training-bank.json) document which previous training demonstrations still qualify under v3.7.
- Each seed directory contains both arms, including full compressed draw ledgers, prompt-replay receipts, timing and allocation hashes.
- [Pooled verification](audit/summary.json) binds final credit to original declarations, normalized pairs and observed counterexamples. [Paired statistics](statistics.json) report rewrite yield and human coverage.
- [Historical transfer](transfer/summary.json) tests the previously reported positive spellings directly on the v3.7 verifier. [Matched common-input comparison](version-comparison.json) compares fresh trajectories under both releases at equal per-input budget on the overlapping residual.
