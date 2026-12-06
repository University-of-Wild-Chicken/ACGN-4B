# Group escape rewrites by law and source predicate

The archive contains each distinct input–normalized-candidate pair in the BM25 frontier-only cohort and the human neural off-menu cohort. It retains 666 exact pairs after joining their overlapping memberships. The table in the [study report](../evidence/v3.6/escape-families/results.md) counts original inputs and distinct human parents alongside raw rewrites. See the [normalized pair ledger](../evidence/v3.6/escape-families/pairs.jsonl.gz) and [machine-readable summary](../evidence/v3.6/escape-families/summary.json).

## Reproduce on CPU

From the artifact root, Python 3.10 or newer, a JDK 17 compiler and the pinned upstream snapshot build the complete result. The only extra Python package for this audit is Z3.

```sh
python3 -m venv build/escape-audit-venv
build/escape-audit-venv/bin/pip install z3-solver==4.15.4.0
scripts/acgn_fetch.sh
scripts/verifier_build.sh
build/escape-audit-venv/bin/python scripts/escape_families/test_logic.py
build/escape-audit-venv/bin/python scripts/escape_families/run.py --output build/escape-reproduction
```

The full command verifies the native build receipt, reconstructs cohort membership from the registered menu, draw, independent verifier and source ledgers, checks freshly parsed AST digests, and reruns all native relaxations, larger-scope probes, anti-unification and first-order obligations. All generated results go into the specified directory. The reference audit set a 30-second time limit on each larger-scope native check. Timeout counts can depend on the machine. Solver assignments can vary while giving the same truth-value differences.

A quicker local check uses the published evidence and Python environment, without a JDK or network. It checks evidence hashes, joins source receipts, replays every positive SMT-LIB assertion and recomputes the support tables.

```sh
build/escape-audit-venv/bin/python scripts/escape_families/run.py --replay
```

## How the evidence was produced

1. **Select distinct pairs.** A hybrid-only pair appeared in the rolling BM25 arm and never appeared on the same input in the matched without-replacement symbolic arm. Its first promoter can be a model or a mutation. A human neural off-menu pair first appeared on a model slot on an original Alloy4Fun input and lies outside the complete sealed normalized root menu. The two selections overlap. Each uses the prior scope 3/4/5 independent SAT checks, positive and negative witnesses, scope-3 Rewarder, explicit CanDis disagreement, and normalization relative to source and teachers.
2. **Classify the full equation.** Both expressions are parsed under the original declarations. A first-order translator gives each signature and field an arbitrary extension of its declared arity, preserves binder domains and translates the relational operations in the observed fragment. A vacuous-guard reduction additionally requires both full expressions to reduce to a common surviving operand. For candidates needing declarations, a native Alloy run removes declaration constraints while retaining named symbols and arities. A concrete disagreement shows the law fails after relaxing declarations. An unbounded proof with an explicitly enumerated sufficient constraint set discharges the positive case when available. A SAT interpretation of opaque predicates alone cannot diagnose declaration dependence.
3. **Propose and check schemas.** For each pair, strip an identical one-hole context while all other children agree. Record the edit’s sort, surrounding binder references and orientation. Group by rooted operator/arity and three successively finer neighborhoods. Fit whole groups and each compatible cross-parent pair with frozen CanDis `StructuralAntiUnifier.propose`. Recheck the frozen matcher on all seeds, then match every proposal against all extracted edits. Evaluate each side over arbitrary shared typed holes. A hole beneath binders can depend on its recorded free lexical coordinates. Test unconditional validity first, then shared declaration premises. A separately labeled greedy subterm abstraction also permits patterns seeded by a single example. Only patterns whose negated equivalence is UNSAT receive a positive schema certificate.
4. **Stress arithmetic and closure.** Select by resolved AST operators on either side. Every cardinality pair is checked at 8/3, 8/4 and 16/4 under the original declarations, and every remaining closure pair at 8/4. Input example scopes are maximum numbers of atoms per applicable top-level signature. The bitwidth controls the signed Alloy integer arithmetic. A native SAT countermodel supersedes a primary unresolved classification. The historical bounded ledgers remain intact.

A pair row contains both formula surfaces and ASTs, source/teacher-excluded normalized key, original parent and frontier lineage, cohort flags, classification and witnesses, structural family keys and any confirmed schema memberships. Query text lives once in `obligations.jsonl.gz` under its SHA-256 digest. The `match_ids` arrays in both schema archives identify exact rows. The unbounded claim covers formulas expressible in the implemented first-order fragment and safe overapproximations. Each SMT assertion is independently replayed through the Z3 SMT-LIB parser.

For an additional matched evaluation, import `stress_pair` from `scripts/escape_families/stress.py` and pass the callable supplied by `cohort.java_worker`. The helper parses missing source and candidate trees, returns one record per selected scope/bitwidth, and returns an empty list for an unselected pair. With `include_closure=False`, it selects only explicit cardinality. Each countermodel records the complete user signature/field assignments and opposing formula values.
