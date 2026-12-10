# Transfer of archived discoveries to v3.7

The input here is the complete set of 2,501 credited spellings from the v3.6 full-menu CPU path and three matched pairs of residual search runs. Each keeps its original predicate and declarations. Every spelling receives a fresh parser/normalizer check, CanDis decision, Rewarder check, and SAT comparisons at scopes 3, 4 and 5. This fixed-trajectory replay measures how the baseline changes the classification of the same candidates. The fresh v3.7 search results use their own trajectories and larger-scope checks.

- Of the 1,100 distinct CPU rewrites, v3.7 recognizes 47. The 1,053 survivors cover 240 inputs, including 86 human inputs.
- The six residual runs originally produced 1,228 distinct normalized rewrites. Larger-scope witnesses in the original study excluded 100. Of the remaining 1,128, v3.7 structurally recognizes 35. The surviving 1,093 cover 114 inputs, including 68 human inputs. The historical larger-scope exclusions are held fixed for this transfer count.
- All 35 newly recognized survivors occur on three human predicates, with 28, four and three rewrites respectively. For example, when `V0` is declared in `S2` and `S2` is declared in `S0`, the guard in `(V0 in S0) => (V0 in S1)` holds by declaration. CanDis v3.7 recognizes this as the source `V0 in S1`. Other spellings distribute the same guards across negation, implication, set difference and disjunction.
- Across the complete CPU and neural sample, 86 exact spellings became structurally recognized. The normalized candidate keys and bounded SAT decisions agreed with the archived gates.

[Grouped counts](summary.json) · [Per-spelling native decisions](native.jsonl.gz) · [Semantic positive and negative controls](controls.json) · [Frozen input and teacher keys](references.json) · [Checksums](SHA256SUMS)
