# RLOO training and matched residual search on v3.7

[Results](results.md) · [Frozen protocol](design.json) · [Reproduction guide](../../../docs/v37-trained-rloo.md)

The two adapters start independently from the pinned untuned Qwen3.5-4B backbone. The [training registration](training/registration.json) fixes the 706 ordered predicates, seeds and v3.7 verifier used for reward. The [policy registry](policies.json) identifies the two resulting adapters used at evaluation.

Each seed directory contains the full 5,192-draw continuation for both arms. The [native audit](audit/summary.json) rechecks the credited proposals and the [paired statistics](statistics.json) report outcomes after observed cardinality counterexamples are removed. The [training-verifier comparison](training-comparison.json) matches both new checkpoints to their v3.6-trained counterparts on the same v3.7 CPU residual, BM25 bank and search seeds.
