# Grouping Escape Rewrites into Formal Law Families

[← Documentation Index](README.md)

The escape-family audit inspects the **666** distinct `(input, normalized_candidate)` pairs formed by joining the frontier hybrid-only cohort (**663** pairs) and the human neural off-menu cohort (**63** pairs, overlapping on 60), covering **185** inputs from **151** distinct Alloy4Fun parents.

* [Family study tables & narrative](../evidence/v3.6/escape-families/results.md)
* [Normalized pair ledger (`pairs.jsonl.gz`)](../evidence/v3.6/escape-families/pairs.jsonl.gz) · [Machine-readable summary (`summary.json`)](../evidence/v3.6/escape-families/summary.json) · [Lean 4 proofs](../proofs/EscapeLaws.lean)

---

## Reproduce on CPU

### Fast offline replay (Z3 only — no JDK or network)

Verifies evidence SHA-256 digests, joins source receipts, replays every positive SMT-LIB assertion through fresh Z3 contexts, and recomputes all support tables:

```bash
python3 -m venv build/escape-audit-venv
build/escape-audit-venv/bin/pip install z3-solver==4.15.4.0
build/escape-audit-venv/bin/python scripts/escape_families/run.py --replay
```

### Full regeneration (CPU + JDK 17 + Z3)

Checks the native build receipt, reconstructs cohort membership from registered menus/draws/verifiers, verifies fresh AST digests, and re-runs every native declaration relaxation, larger-scope stress probe (30 s timeout/query), anti-unification fit, and Z3 obligation:

```bash
scripts/acgn_fetch.sh
scripts/verifier_build.sh
build/escape-audit-venv/bin/python scripts/escape_families/test_logic.py
build/escape-audit-venv/bin/python scripts/escape_families/run.py --output build/escape-reproduction
```

Timeout counts on larger-scope native queries can vary slightly by CPU speed, and SAT countermodels may choose alternate satisfying assignments with the same opposing truth values.

---

## Four-Stage Audit Methodology

1. **Select distinct pairs:**
   * *Hybrid-only:* Appeared in the rolling BM25 frontier arm and never appeared on the same input in the matched without-replacement multi-hop CPU arm (first promoter may be neural or symbolic).
   * *Human neural off-menu:* First appeared on a model slot on an original Alloy4Fun input and lies outside the complete sealed normalized root menu.
   * Every pair already passed scope 3/4/5 SAT4J checks, polarity witnesses, scope-3 Rewarder, explicit CanDis disagreement, and source/teacher normalization.
2. **Classify the whole equation (Z3 + native relaxation):**
   * Both sides are translated from resolved Alloy ASTs into an unbounded first-order fragment giving each signature and field an arbitrary relation of its declared arity while preserving binder domains and relational operators.
   * A *vacuous-guard* label additionally requires two UNSAT queries showing both full endpoints equal a common outer guard or surviving operand.
   * For *declaration-dependent* pairs, a native Alloy check removes declaration constraints (retaining named symbols and arities) to produce a concrete SAT counterexample, while an unbounded Z3 proof with an explicitly enumerated sufficient constraint subset discharges the positive case.
3. **Fit and verify general schemas (`StructuralAntiUnifier` + abstraction):**
   * Strips identical one-hole contexts across pairs, records edit sort, free binder dependencies, and orientation, and groups compatible cross-parent edits.
   * Fits multi-parent templates using frozen CanDis's `StructuralAntiUnifier.propose`, rechecks the frozen matcher on all seeds, and tests each template in Z3 over arbitrary shared typed holes (with free lexical coordinates beneath binders)—first unconditionally, then under shared declaration premises.
   * A separately labeled greedy subterm abstraction also generates single-seed patterns. Only patterns whose negated equivalence is UNSAT receive positive schema certificates.
4. **Stress-test integer cardinality (`#`) and transitive closure:**
   * Selects pairs by resolved AST operators on either side.
   * Every cardinality pair is checked under original declarations at scope/bitwidth `8/3`, `8/4`, and `16/4`; every remaining closure pair is checked at `8/4` (30 s timeout/query). A concrete native SAT countermodel supersedes an unresolved primary classification while preserving historical bounded ledgers.

---

## Archive Structure & Reusable Stress Helper

* Each row in `pairs.jsonl.gz` stores both formula surfaces and AST digests, normalized keys, parent/frontier lineage, cohort flags, classification, witnesses, structural family keys, and schema memberships.
* Deduplicated SMT-LIB queries live in `obligations.jsonl.gz` keyed by SHA-256; `match_ids` arrays in `anti-unifiers.json.gz` and `abstractions.json.gz` link templates directly back to pair rows.
* To run the cardinality/closure stress helper on another matched run, import `stress_pair` from [`scripts/escape_families/stress.py`](../scripts/escape_families/stress.py) and pass the worker callable from `cohort.java_worker` (set `include_closure=False` for explicit `#` only). Countermodels record complete signature/field extensions and opposing formula truth values.
