# Scope-free laws from the v3.7 human residual

Thirteen hand-selected direct model rewrites on eight held-out human inputs have
Lean proofs. Each of the thirteen still escapes frozen CanDis when isolated.
These examples come from the 181 direct human pivots in the freshly rechecked
1,416-pair union. Several are variants of one law. Neither 13 nor the theorem
count estimates how many independent laws exist in that union.

The most useful distinction is whether an optimizer must inspect declarations.
For example, assuming that a set difference is contained in another set lets
us remove or add the subtracted set on the right unconditionally. Replacing
that inclusion by an equality of the entire carrier requires two bounds.
With A = {1}, B = {0}, C = {1}, A − C ⊆ B holds but B ∪ C = A fails.
The other bound fails symmetrically. The control file includes both models.

## Correspondence to [the proofs](../../../proofs/EscapeLawsV37.lean)

A, B and C denote S0, S1 and S2, respectively. R denotes F0 except in
`liftRows`, where it denotes the positive transitive closure of F0.
R[x] is the row at x and R[A] its union over x in A. The Lean carriers
can be tuple blocks of arbitrary fixed arity. Variables range over single
tuples. The laws also allow empty domains.

| Lean theorem | Observed equivalence or substitution | Sufficient side condition |
|---|---|---|
| carrierCover | A − C ⊆ B iff B ∪ C = A | B ⊆ A and C ⊆ A |
| carrierCoverInter | Same cover with A − (A ∩ C) on the left | Both bounds |
| subtractOnRight, addOnRight | In A − C ⊆ B, replace B by B − C or B ∪ C | None |
| subtractUnion, subtractTwice | In the same inclusion, replace A − C by A − (B ∪ C) or (A − B) − C | None |
| liftRows | For each x in A ∩ B, replace R[x] ⊆ B by R[B] ⊆ B | B ⊆ A. Lean permits an arbitrary target and relation. |
| emptyImage | R[A] is empty iff R is empty | dom R ⊆ A |
| disjointImage | R[A] misses B iff every row on A misses B | None |
| imageAsExcludedPairs, imageAsNoWitness | Every y in R[A] is outside B iff every x in A excludes every y in B from its row, or equivalently has no witness in B | None |
| forbiddenRow | For x,y in A with R(x,y), replace y outside B by the whole row at x missing B | For x in A, R[x] ∩ B ⊆ A. Either B ⊆ A or range R ⊆ A suffices. |
| missingProduct via missingTuple | For x,y in A, (x,y) absent from R iff the singleton pair minus R has exactly one element | None. Alloy `one` is unique membership, independent of integer arithmetic. |

The 14 declarations include a helper for the singleton argument. Lean checks
the mathematical predicates. The association to the parsed Alloy terms is
manual, and this work does not modify CanDis or verify its parser. The seven
negative controls drop individual bounds from the two covers, the row lift,
the domain bound and the row exclusion. They show that these hypotheses
cannot simply be erased. They do not characterize the weakest condition on
each particular instance.

## Evidence and reproduction

* [Design](design.json) binds input keys, exact surfaces, archive arms, adapter
  hashes and both original and isolated contexts. The latter put otherwise
  unrelated subsets under one shared carrier, allowing arbitrary overlap.
* [Controls](controls.json) records all 13 original cases and 14 isolated
  controls, including both sufficient declarations for row exclusion. All
  have separate v45 canonical forms, no command rules, full Rewarder credit,
  nonconstant SAT4J equivalence at 3/3, 4/4 and 5/4, and no mismatch at 8/3,
  8/4 or 16/4. All three stress bounds ran even without a cardinality operator.
  Each negative control includes an actual 3/3 SAT4J assignment.
* [Lean receipt](lean.json) records the Lean version and kernel dependencies.
  Four declarations depend on the standard classical axioms and ten are
  axiom-free. [Costs](resource-curves.json) are cumulative wall time from the
  proof check through the last case and SAT4J entries, including Rewarder.
  There were no GPU calls. [Summary](summary.json) reports totals.

From the repository root with v3.7 built, run the following commands.
The first checks the saved receipts and reruns Lean. The second builds a
fresh independent evidence directory and refuses to overwrite a previous run.

```sh
PYTHONPATH=. python scripts/v37_escape_lean.py --check-lean
PYTHONPATH=. python scripts/v37_escape_lean.py --new build/replay-v37-lean
```
