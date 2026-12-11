# Frozen ACGN v3.6 Verifier

[← Documentation Index](README.md)

Every fresh experiment in ACGN-4B verifies candidates against a hash-pinned checkout of **ACGN/CanDis v3.6** (`444c4079f8b67f2d4940ed660662fef755d70487`). This guide covers building the verifier on CPU, checking the build receipt, and understanding the exact discovery gates.

## Quick Start (CPU + JDK 17)

On Linux with Git, Bash, Python 3, and JDK 17, run from the repository root:

```bash
scripts/acgn_fetch.sh
scripts/verifier_smoke.sh
```

* `scripts/acgn_fetch.sh` checks out the annotated upstream tag recorded in [deps/acgn.json](../deps/acgn.json), materializing the Java sources, parser overlay, runtime JARs, classified Alloy corpus, and historical input index.
* **Offline setup:** Pass the path to a local Git repository containing the v3.6 tag as the sole argument (`scripts/acgn_fetch.sh /path/to/local/ACGN`). The script reads committed objects only, ignoring working-tree edits.
* `scripts/verifier_build.sh` verifies the checkout and every runtime JAR against the release SHA-256 inventory, compiles the parser overlay, ACGN, and experiment workers, and writes a verified receipt (`build/verifier/build.json`) that is re-checked whenever cached classes are reused. A clean public fetch and an offline fetch produced byte-identical JDK 17 build receipts on the reference machine ([smoke receipt](../evidence/v3.6/verifier-smoke.json)).

## Pinned Build Inventory

| Component | Identity or path |
| --- | --- |
| Upstream release | [ACGN v3.6](https://github.com/AlexandervonWu/ACGN/releases/tag/v3.6) |
| Annotated tag object | `5628736dd5ee5b990e9b881acfc5bd6c07e9edb5` |
| Release commit | `444c4079f8b67f2d4940ed660662fef755d70487` |
| Dependency checkout | `.deps/acgn-v3.6` |
| Strict scope-3 worker | `build/verifier/classes` |
| SAT and Rewarder fallback | `build/semantic/classes` |
| Normalizer worker | `build/normalizer` |
| Normalizer provider (hybrid runs) | `rl/equality_explorer/normalizer_runtime.py` |
| Fresh build receipt | `build/verifier/build.json` |

> **CanDis v3.7 coexisting build:** For the upgraded **ACGN/CanDis v3.7** verifier (`f80b6012`, adding Lean-proved, guarded generalizations of the RexGen ABZ'18 relational-algebra rewrite catalog under `.deps/acgn-v3.7` and `build/v3.7/`), see [v37-replication.md](v37-replication.md) and [`deps/acgn-v3.7.json`](../deps/acgn-v3.7.json).

> **Historical note:** The pre-v3.6 Qwen experiments archived under `evidence/historical/` used ACGN commit `9551f35d0f011ef1ac2c6382eaf32574d1322ff8` ([docs/results.md](results.md)). Compare historical and v3.6 series separately.

## What the Smoke Test Checks

`scripts/verifier_smoke.sh` runs the real CanDis canonicalization pipeline, Pardinus/Kodkod with SAT4J, and ACGN Rewarder across 25 scope-3 cases—covering structural matches, bounded-equivalent CanDis escapes, counterexamples, inconsistent contexts, alpha-renaming, malformed inputs, and unsupported higher-order quantification.

For example, in `sig S0 { F0: set S0 }`, `no F0` and `no V0: S0 | some V0.F0` yield distinct CanDis canonical forms, zero SAT4J counterexamples at scopes 3, 4, and 5, and ACGN Rewarder score `1`. The suite also checks counterexample rejection at each scope, normalization of redundant conjuncts and carrier intersections, typed temporal repeat keys, parser-terminal inventory, and the masked-name capacities (128 signatures, 128 fields, 256 bound variables).

## Discovery Gates & Conservative Semantics

A proposal earns credit as a distinct discovery `(input, normalized_candidate)` only after passing all five gates:

1. **Isolation & typing:** Parses as a single isolated predicate body (preventing body escape), type-checks as a Boolean formula in the unmodified declarations, and avoids unsupported higher-order or temporal constructs.
2. **Normalized exclusions:** Differs after normalization from the source predicate, every known teacher answer for that input, and prior discoveries.
3. **Determinate CanDis escape:** CanDis v3.6 returns distinct canonical forms with an empty matched command-rule list. If canonicalization errors, the separate semantic fallback (`build/semantic/classes`) can supply SAT and Rewarder verdicts, but CanDis membership remains unresolved and **cannot** earn novelty credit.
4. **Bounded SAT4J equivalence & non-vacuity:**
   * **Strict scope-3 check:** scope `3`, integer bitwidth `3`, max sequence length `3`.
   * **Transfer check:** scopes `4` and `5`, integer bitwidth `4`, max sequence length equal to scope.
   * At every scope, `source xor candidate` must be unsatisfiable while both `source` and `not source` must be satisfiable in the declared context (ruling out inconsistent contexts and vacuous predicates).
5. **Rewarder agreement:** ACGN Rewarder awards `1.0` at scope 3.

**Conservative normalization & menu receipts:** The combined normalizer preserves unresolved obligations and temporal repeat keys so uncertain simplifications never receive novelty credit. Fresh mutation-menu receipts flag any menu option with unresolved normalization obligations; those inputs can still yield verified rewrites, but receive no outside-menu credit and cannot become model-selected pivots. Untyped menu options still consume their sampling slots.

> **Integer cardinality caveat:** As documented in [escape-families.md](escape-families.md) and [escape-search.md](escape-search.md), bounded checks at bitwidths 3 and 4 suffer signed two's-complement wraparound on explicit `#` expressions (e.g., `no R ↔ #R = 0`). Post-search audits therefore re-check all cardinality-bearing discoveries at scope/bitwidth `8/3`, `8/4`, and `16/4`.
