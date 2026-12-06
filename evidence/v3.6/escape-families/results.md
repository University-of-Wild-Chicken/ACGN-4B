# What frozen CanDis missed in the archived frontier search

The two cohorts overlap on 60 normalized input–rewrite pairs. The BM25 rolling hybrid contributed 663 pairs missing from the equally budgeted, without-replacement multi-hop symbolic ledger. Direct model draws on original Alloy4Fun inputs contributed 63 rewrites outside the complete one-step mutation menu on 45 inputs. Their union contains 666 pairs on 185 inputs from 151 original Alloy4Fun predicates. Descendants stay attached to their original predicate through the dataset parent and first-promotion links.

All selected pairs passed the original independent SAT4J checks at scopes 3/4/5 and bitwidths 3/4/4, with candidates outside the normalized input and teacher sets, unequal CanDis keys and no command-rule match. The larger-scope probes below found 24 counterexamples in the original declarations.

## Whole-predicate classification

Each table entry gives **pairs / distinct inputs / distinct original Alloy4Fun parents**. Categories partition pairs within each cohort. Two rows received a positive result by instantiating a proved local schema where the direct whole-predicate query was inconclusive. The remaining positive results come directly from whole-predicate queries. The same parent can contribute to multiple rows. Distinct parents describe provenance and can share a modeling exercise.

| Result | Hybrid only | Human neural off-menu | Union |
|---|---:|---:|---:|
| Unconditional, excluding identified vacuous guards | 404 / 131 / 112 | 38 / 27 / 27 | 404 / 131 / 112 |
| Unconditional vacuous guard | 55 / 10 / 10 | 0 / 0 / 0 | 55 / 10 / 10 |
| Declaration-dependent, unbounded proof and relaxed counterexample | 157 / 56 / 52 | 20 / 18 / 18 | 160 / 57 / 52 |
| Relaxed counterexample, original declaration proof open | 6 / 1 / 1 | 0 / 0 / 0 | 6 / 1 / 1 |
| Sufficient minimum universe size | 4 / 2 / 2 | 0 / 0 / 0 | 4 / 2 / 2 |
| Counterexample in original declarations at larger scope | 24 / 4 / 4 | 4 / 2 / 2 | 24 / 4 / 4 |
| Unresolved | 13 / 4 / 3 | 1 / 1 / 1 | 13 / 4 / 3 |
| All | 663 / 184 / 151 | 63 / 45 / 45 | 666 / 185 / 151 |

Unrestricted queries give each named signature and field an arbitrary relation of its arity, preserving singleton quantifier variables and relational operator semantics. A vacuous-guard label requires two additional UNSAT queries showing both full endpoints equal the reported outer guard or surviving operand. In this cohort, nine unconditional pairs on one input reduced to the guard itself, and 46 on nine inputs reduced to the other operand. Another 35 declaration-dependent pairs also passed a guard reduction under their proved assumptions. Guard counts use this explicit syntactic detector and are a lower bound.

For declaration dependence, the positive evidence is an unbounded first-order UNSAT query using a recorded sufficient set of signature, field-column, disjointness or multiplicity constraints. The negative evidence is a differing SAT4J assignment after removing those declarations. In cases proved directly as full formulas, the sufficient constraint sets use signature containment for 67 pairs (28 parents), nonemptiness for 85 (29 parents), at-most-one for 42 (13 parents) and field-column bounds for 42 (13 parents). These counts overlap. A further field-column case follows by matching a proved local schema and lifting it through unchanged context. Six cases have only a relaxed counterexample together with the original bounded checks. Four other pairs become provable when the universe has a recorded sufficient size, a condition implied by the built-in integers at the archived bitwidths.

## From concrete pairs to reusable laws

Frozen CanDis’s `StructuralAntiUnifier` fitted 574 distinct proposals from 4,916 groups of structurally compatible edits on at least two original parents. Each met a common-ancestor condition, replacing exactly one subtree while retaining its surrounding formula. Every unbounded schema query gives its holes arbitrary shared values or arbitrary functions of the recorded free binder variables.

* 32 unconditional schemas cover 60 / 41 / 37 pairs / inputs / parents. A greedy cover uses 27 of those spellings. None of those 60 pairs came directly from a human neural off-menu draw.
* 4 declaration-guarded schemas cover 9 / 6 / 6 pairs / inputs / parents. The guarded queries include a shared premise satisfied by every listed instantiation.
* 342 fitted shapes admitted countermodels after generalization. 196 could not be given a supported, nontrivial sorted equation. The number of missing laws in the entire language remains open.

Representative fitted patterns appear below. Support counts apply to the exact oriented native pattern, including its syntax, types, binder dependencies and premises. Different spellings can express the same mathematical law. The full list and match IDs are in [anti-unifiers.json.gz](anti-unifiers.json.gz).

| Example family | Native anti-unifier, rendered in Alloy notation | Assumptions | Pairs / inputs / parents | Human neural pairs |
|---|---|---|---:|---:|
| At most one tuple | `lone (h0 . (h1 . h2)) ↔ not (not no (h0 . (h1 . h2)) and not one (h0 . (h1 . h2)))` | None | 4 / 4 / 4 | 0 |
| Equality by mutual inclusion | `(h0 = h1) ↔ not (not (h0 in h1) or not (h1 in h0))` | None | 3 / 3 / 3 | 0 |
| Universal as absence of a counterexample | `(all x1, x2: h0 \| h1) ↔ (no x1, x2: h0 \| not h1)` | None | 2 / 2 / 2 | 0 |
| Equality by one inclusion under multiplicity | `(h0 = h1) ↔ (h1 in h0)` | lone h0, some h1 | 3 / 3 / 3 | 2 |

A second hypothesis generator abstracts identical shared subterms and permits a single seed. Of its 568 proved templates, only 38 match at least two original parents (33 unconditional, 5 guarded). 530 remain supported by one parent. These proposals overlap the CanDis proposals and each other. [Exact abstractions and memberships](abstractions.json.gz)

### Concrete checks

* **Unconditional exchange.** The observed `(S0 - S2) in S1 ↔ (S0 - S1) in S2` excludes exactly the atoms in S0 that are absent from both S1 and S2. The full pair passed without field, disjointness or multiplicity assumptions. The sibling Lean audit separately checks the general law and its isolated native spelling. [Isolated schema checks](../escape-study/isolated-schemas.json)
* **One vacuous disjunct produced nine rewrites.** On one input, `(some x: S119 | x in S21) or some S119` and all nine accepted descendants reduce to `some S119`. The deepest archived descendant has promotion depth five. In one model pivot the existential became `one x: S119 | S21 in x`. Both quantified branches imply the guard. Counting this input as nine laws overstates the diversity of the result.
* **A declaration changes the answer.** The observed `V0 = V1 ↔ V1 in V0` holds if V0 contains at most one atom and V1 contains at least one. V0 and V1 are declared singleton subsets in the original Alloy context. In the relaxed native counterexample V0 = {a} and V1 = ∅. The inclusion is true and equality is false. The guarded native template above matches three original predicates. Lean independently proves the weakened schema, and a native probe exhibits a counterexample after either premise is dropped. [Checked Lean laws](../../../proofs/EscapeLaws.lean) · [Native controls](../escape-study/isolated-schemas.json)

## Original-declaration stress tests

We selected every pair whose resolved input or output contains explicit integer cardinality or transitive closure. These are post-hoc sensitivity checks. The stress timeout was 30 seconds per query.

| AST selection | Scope | Integer bitwidth | Queries | Counterexamples | UNSAT | Timeout |
|---|---:|---:|---:|---:|---:|---:|
| closure | 8 | 4 | 21 | 0 | 20 | 1 |
| cardinality | 8 | 3 | 24 | 24 | 0 | 0 |
| cardinality | 8 | 4 | 24 | 3 | 21 | 0 |
| cardinality | 16 | 4 | 24 | 24 | 0 | 0 |

All 24 integer rewrites on four original predicates have concrete counterexamples at 8/3 and 16/4. Four were direct human off-menu draws on two original predicates. For example, `no (F0.V0)` is false for a nonempty image with eight tuples, but `#(F0.V0) = 0` is true at three bits. Sixteen tuples give the same failure at four bits. SAT4J assignments in the pair ledger contain the complete field and signature extensions and both formula values. These counterexamples all belonged to the unrestricted-proof unresolved set before the stress query.

## Replay and limits

The pair ledger binds source and target ASTs, normalized keys, human provenance, frontier parent, cohort flags, guard survivors, sufficient constraints and SAT assignments. Each positive first-order or schema claim links to the exact hashed SMT-LIB query in the obligations archive. Fresh Z3 contexts replay the UNSAT assertions. The trust boundary includes the frozen parser, scoped semantics, our partial translation from resolved Alloy ASTs to first-order logic, and Z3. Explicit `#` and closure have no first-order encoding here. Identically scoped opaque Boolean tests can be abstracted conservatively when surrounding logic already proves the relation.

Hybrid-only means absent from the archived matched-budget search. Human off-menu means absent from the sealed complete one-step root proposal menu. The study does not measure saturation over all possible multi-hop paths. Proposed mathematical schemata can already normalize under other spellings or in other contexts. Original exercise group IDs, declaration axioms and exact bindings are available for assessing support.

See the [reproduction instructions](../../../docs/escape-families.md), [pair ledger](pairs.jsonl.gz), [unbounded obligations](obligations.jsonl.gz), and [machine-readable counts](summary.json).
