# CanDis v3.7 escape catalog

The unit is an input and normalized candidate. The 12 archived arms supplied 1416 surviving pairs on 124 inputs. The independent native replay in [next-native-audit](../next-native-audit/) checks every credited spelling. A pair is direct if at least one first promotion was neural. We use the lexicographically first neural spelling when available, otherwise the first mutation spelling. Per-run comparisons classify the actual spelling from each run.

| Cohort | Pairs | Excluded | Unconditional retained | Guarded retained | Retained | Inputs retained |
|---|---:|---:|---:|---:|---:|---:|
| All pairs | 1416 | 1107 | 220 | 89 | 309 | 45 |
| Direct model | 311 | 241 | 49 | 21 | 70 | 45 |
| Human direct model | 181 | 126 | 39 | 16 | 55 | 33 |

All 1416 equivalences passed the unbounded Z3 check in the translated fragment. 573 had native counterexamples at scope 5 after dropping declarations. Every retained pair survived removal of all but its selected premises, both source polarities at scope 3, SAT4J comparison at 3, 4 and 5, and a strict CanDis v3.7 disagreement in isolation. All cardinality-bearing proposals had already failed upstream stress tests. We checked that no retained endpoint contains a cardinality node.

## How much survives filtering

Flag counts overlap. Across the full census, 343 had a new constant operand provable independently under the declarations, 475 had a new unused or singleton quantifier slot, and 503 had a redundant guard. Among human direct pivots the respective counts were 37, 73 and 44.

The filter resolves shadowing by de Bruijn index. A use in a later domain counts as a use. It cancels inherited slot and constant-operand occurrences before flagging additions. It includes false disjuncts, negating wrappers, and the implicit conjunct in membership with multiplicity. For example, with singleton V0, \`V0 in lone R\` adds the already valid test \`lone V0\`. A nested named multiplicity guard must be replaceable by a Boolean constant with both complete endpoints still equivalent. These conservative flags indicate low-value edit patterns. A retained pair can still be a routine syntactic variation.

## Repeated structure

StructuralAntiUnifier from the frozen release was fitted independently to both cohorts over typed edits from different human parents. In the pooled run, 19307 candidate groups produced 1212 distinct patterns. Only 2 retained pairs matched a certified cross-parent pattern. The repeated law replaces singleton nonmembership by universal disequality. The separate human fit covers 2 retained pairs. This limited recurrence is important when interpreting the raw count.

A second pass allowed templates from one parent by abstracting shared subterms and checking arbitrary, scope-dependent holes in Z3. It certified 304 templates covering 306 retained pairs. Distinct exact edit shapes, templates, and independent mathematical laws measure different things. The [selected Lean proofs](../escape-laws-lean/) cover concrete examples and their stated generalizations. The whole ledger does not have a Lean correspondence proof.

## Proof boundary and replay

Signature predicates and field relations start unconstrained over an arbitrary nonempty sort. Premises encode subset, primitive disjointness, field columns and named singleton lower and upper bounds. Identical closure terms share an arbitrary binary relation indexed by their lexical dependencies. For positive transitive closure of a named field, a retained column premise also types that endpoint of every nonempty path. Reflexive closure gets no such implication. This overapproximation supports UNSAT proofs. The translator and the link from Alloy AST to SMT remain trusted code.

A premise set is irredundant in this vocabulary when removing each retained member admits a countermodel. We store SAT obligations for single deletions and concrete SAT4J witnesses for any unresolved deletions. This does not establish a unique or globally weakest guard. The isolated replay reifies the selected premises on a common carrier. The carrier name may replace a field owner where its original column restriction was dropped.

* [laws.tsv](laws.tsv) lists every retained pair and its sufficient constraints. [human-direct-laws.tsv](human-direct-laws.tsv) is the retained subset from the separate human fit.
* The two compressed pair ledgers include all accepted and excluded pairs, the exact ASTs, classification, guard checks, isolated checks and supporting arms. The compressed pattern files contain proposals including failed generalizations. Each positive SMT receipt points into the content-addressed obligations ledger. The \`sat_deletion_ids\` field links to SAT obligations.
* [Resource curves](cpu-curves.jsonl.gz) count measured SAT4J backend entries including Rewarder, cumulative wall seconds through the isolated phase, and zero GPU use. Mining wall time is given separately per fit in [summary.json](summary.json). These are audit costs. Online search costs remain in the upstream study.
* From the repository root install \`z3-solver==4.15.4.0\` in a Python 3.10+ environment and run \`python scripts/v37_laws.py --replay\`. Rebuilding needs the pinned v3.7 verifier build and a fresh output path, for example \`python scripts/v37_laws.py --output build/rebuilt-laws\`. Runtime fields vary across machines. The manifest commits to this measured run.
