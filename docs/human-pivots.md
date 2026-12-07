# Diagnosing the Human–Synthetic Pivot Gap

[← Documentation Index](README.md)

In the initial eight-draw direct-RLVR run (ordered checkpoint), **40 of 346** synthetic predicates yielded an off-menu pivot, compared with only **6 of 303** human Alloy4Fun predicates (7 distinct human pivots). This diagnostic traces exactly where human proposals were filtered out and isolates how much of the synthetic advantage came from removing synthetic augmentation wrappers.

* [Machine-readable attrition breakdown (`pivot-attrition.json`)](../evidence/v3.6/frontier/pivot-attrition.json) · [Per-input counts (`pivot-inputs.jsonl.gz`)](../evidence/v3.6/frontier/pivot-inputs.jsonl.gz) · [Guard probe ledger (`guard-probe.jsonl.gz`)](../evidence/v3.6/frontier/guard-probe.jsonl.gz) · [Diagnostic script](../scripts/pivot_attrition.py)

---

## 1. Gate-by-Gate Attrition (Eight Direct Draws / Input)

Each top-section row counts **inputs with at least one draw clearing that gate and all preceding gates**:

| Gate (at 8 direct draws / input) | Human Alloy4Fun (303) | Generated (346) |
| --- | ---: | ---: |
| Scheduled inputs | 303 | 346 |
| ≥ 1 well-typed predicate | 301 | 341 |
| Changed after normalization & distinct from teachers | 287 | 333 |
| Equivalent at scope 3 + ACGN Rewarder | 87 | 106 |
| Also outside CanDis v3.6, verified through scope 5 | 10 | 42 |
| Also outside unrestricted one-step root menu (**pivot**) | **6** | **40** |

**Key finding — syntax is not the bottleneck; CanDis v3.6 strength is:**
* Across 2,424 human draws, **1,107** produced a scope-3 counterexample and **689** failed parsing/typing (only 19 hit the 96-token cap). Typed repeat rates were 729/1,735 (**42.0%**) on human inputs vs. 538/1,813 (**29.7%**) on generated inputs.
* Of **187** changed, nonteacher human draws that *were* semantically equivalent at scope 3, frozen **CanDis v3.6 already recognized 171 (91.4%)**. Only 16 occurrences escaped (12 distinct rewrites: 5 inside the root menu, 7 off-menu pivots). On generated inputs, 65 of 217 equivalent draws escaped CanDis.
* **More draws help substantially:** Expanding direct generation from 8 to 32 draws lifts human pivot coverage from 6/303 to **33/303 (10.9%, 41 pivots)**—including 3 of 68 `lts` inputs (all six 8-draw human pivots came from `trash`)—and synthetic coverage to **79/346 (22.8%, 114 pivots)**.

---

## 2. Controlled Probe of the Synthetic Advantage

Each synthetic input wraps a human Alloy4Fun predicate with a Boolean connective and a nonemptiness guard, then renames identifiers. Recovering each exact unwrapped parent predicate in the generated vocabulary and submitting it directly to the verifier (including full-menu checks) isolates how often dropping the synthetic wrapper alone creates a pivot:

| Synthetic wrapper | Tested | Dropping wrapper = verified off-menu pivot | Model recovered exact key @ 8 | Model recovered exact key @ 32 |
| --- | ---: | ---: | ---: | ---: |
| `guard implies pred` | 91 | 45 | 18 | 31 |
| `pred iff guard` | 76 | 9 | 1 | 1 |
| `pred and guard` | 85 | 0 | 0 | 0 |
| `pred or guard` | 94 | 0 | 0 | 0 |
| **All** | **346** | **54** | **19** | **32** |

* Simply removing the synthetic wrapper accounts for **19 of the 48** distinct synthetic pivots at 8 draws (18 from implication guards—e.g., `(some S) implies (all x: S | ...)` reduces to `all x: S | ...` because a universal over an empty set already holds vacuously).
* Excluding those exact wrapper-stripping keys cuts synthetic input coverage from **40/346 → 25/346** at 8 draws (and **79/346 → 58/346** at 32 draws).
* Selecting one synthetic relative per human parent (by smallest hash before inspecting outcomes) gives **36** synthetic-only pivot pairs, **5** human-only, **1** both, and **261** neither.

---

## 3. Complementarity Under Multi-Hop Search, BM25 & RLOO+KL

* **Complementarity vs. multi-hop symbolic search:** At 8 slots, multi-hop symbolic search finds 42 off-menu rewrites on 30 human inputs (vs. direct model's 7 on 6); at 32 slots, multi-hop finds 391 rewrites on 72 human inputs (same 72 inputs as 1-hop's 92). Yet **all seven** 8-draw direct human pivots remained absent from multi-hop's 391 pairs, and **four of those six** human inputs had zero multi-hop discoveries at 32 slots.
* **Effect of BM25 + frontier conditioning (ordered adapter):** Adding BM25 retrieval, discovery blocking, and interleaved mutation lifted human off-menu neural coverage across the 8 neural slots to **36/303** (root prompt) and **45/303** (frontier prompt), with **32** human off-menu first discoveries and **105/303** total human inputs reached in both arms (identical first-hit slots across all 649 inputs).
* **Effect of Standard RLOO+KL:** Across 5,648 training draws, RLOO+KL raised typed outputs from 3,197 → 4,093 and correctness-positive outputs from 414 → 609 while distinct training novelty stayed flat (81 → 80; 18 → 15 human inputs, 47 → 44 synthetic). On the 5,192 held-out direct draws, typing rose **68.34% → 87.08%** while typed repeats jumped **35.71% → 52.16%**. On the 2,424 human draws, untyped outputs dropped by **391**, absorbed primarily by **+233 counterexamples** and **+104 equivalents already recognized by CanDis**. Direct human off-menu pivots stayed at 7 (6 → 7 inputs; 3 shared; 95% CI `−1.32` to `+1.98` percentage points). In the BM25 frontier hybrid, RLOO+KL lowered human coverage from 105 → 95/303 while raising synthetic coverage from 145 → 152/346.
* **Genuine relational reformulation example:** On a human input, the model rewrote `all x: A - C | x in B` as `all x: A - B | x in C` (both express `A in B + C`), a non-local rewrite absent from the one-step menu and frozen CanDis v3.6.
