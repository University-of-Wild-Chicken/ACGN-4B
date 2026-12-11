# CanDis Escape Study: Law Lifting, CPU-First Search & Multi-Seed Replication

[← Documentation Index](README.md)

This guide synthesizes the main CanDis v3.6 escape study: (1) lifting neural-assisted escapes into reusable formal laws, (2) routing neural probes strictly onto CPU-exhausted residuals with all-sampled blocking, and (3) testing CanDis-gated Escape RLOO across three pre-registered search seeds.

---

## 1. What Survives as a Reusable Law? (666-Pair Audit)

We audited the union of all **663** hybrid-only pairs from the frontier search and all **63** human neural off-menu pairs (overlapping on 60): **666 distinct pairs** across 185 inputs and 151 distinct Alloy4Fun parents. Every pair passed scopes 3–5, nonteacher/source normalization, ACGN Rewarder, and explicit CanDis v3.6 disagreement.

| Whole-predicate outcome (Z3 + stress checks) | Pairs | Inputs | Human parents | Human off-menu pairs |
| --- | ---: | ---: | ---: | ---: |
| Unconditional (excluding vacuous guards) | 404 | 131 | 112 | 38 |
| Unconditional vacuous guard | 55 | 10 | 10 | 0 |
| Declaration-dependent (Z3 proof + relaxed CE) | 160 | 57 | 52 | 20 |
| Relaxed CE; original proof open | 6 | 1 | 1 | 0 |
| Minimum universe size | 4 | 2 | 2 | 0 |
| **Refuted in original declarations at larger scope (`#`)** | **24** | **4** | **4** | **4** |
| Unresolved | 13 | 4 | 3 | 1 |
| **Union total** | **666** | **185** | **151** | **63** |

* **Reusable multi-parent schemas:** Applying frozen CanDis's `StructuralAntiUnifier` across $\ge 2$ human parents yielded 574 proposals, of which **32 declaration-free schemas** (covering 60 pairs on 37 human parents) and **4 declaration-guarded schemas** (9 pairs on 6 parents) passed unbounded Z3 verification over arbitrary shared typed holes.
* **Concrete laws proved in Lean 4** ([`proofs/EscapeLaws.lean`](../proofs/EscapeLaws.lean) · [Concrete instances](../evidence/v3.6/escape-study/lean-instances.json) · [Isolated CanDis checks](../evidence/v3.6/escape-study/isolated-schemas.json)):
  * *Unconditional difference exchange:* `(A - C) in B ↔ (A - B) in C` (human neural draw; escapes isolated CanDis; proved at arbitrary arity in Lean 4).
  * *Multiplicity-guarded equality:* `A = B ↔ B in A` given `lone A` and `some B` (3 inputs, 2 human neural; escapes isolated CanDis; dropping either premise yields a native counterexample: `A={a,b}, B={b}` or `A={a}, B=none`).
  * *Vacuous-guard churn:* `(some x: S | P[x]) or some S ↔ some S` (9 descendants down to depth 5 on one synthetic input—illustrating why distinct human parents must be counted alongside raw pairs).
* **Bounded cardinality trap:** All **24/24** cardinality-bearing pairs (4 original predicates; 4 human off-menu pairs across 2 inputs) were refuted at scope/bitwidth `8/3` and `16/4` due to Alloy's signed integer wraparound (`no R ↔ #R = 0`).

See [escape-families.md](escape-families.md) and [`evidence/v3.6/escape-families/results.md`](../evidence/v3.6/escape-families/results.md) for the full catalog and Z3 reproduction commands.

---

## 2. CPU-First Residual Search (441-Input & 406-Input Studies)

### Stage 1: Exhausting Zero-GPU CPU Search
1. **32-slot multi-hop CPU screen (649 inputs):** Evaluates 11,858 candidates (107,921 SAT4J calls), finding **1,065 rewrites on 208 inputs** (72 human) in **614.2 s** exclusive (621–671 s under shared load). All 441 zero-hit inputs exhausted their length-filtered root menu (512-position / 32-token caps).
2. **Unrestricted one-step root sweep (441 zero-hit inputs):** Lifting both length caps surfaces 394 previously unevaluated typed keys (123 teachers, 271 fresh keys + 3 aliases), finding **35 additional rewrites on 35 inputs** (15 human, 20 synthetic) in **29.3 s** (fresh 406 run; 32.9 s in initial sensitivity probe) using 2,104 SAT4J calls ([unrestricted pass evidence](../evidence/v3.6/escape-full-root/README.md)).

**Combined zero-GPU CPU baseline:** **1,100 rewrites on 243 / 649 inputs** (**87 / 303 human**, 156 / 346 synthetic) in **10.8 minutes** (650.7 s, 110,025 SAT calls), with **0** cardinality refutations—leaving **406 genuine CPU misses** (216 human, 190 synthetic).

### Stage 2: Decoding Masks & Escape-Gated RLVR
Three controlled continuations each spend **5,192 neural draws + 15,576 mutation slots** with BM25 examples and frontier pivot feedback:
1. **RLOO, discoveries blocked:** Published Standard RLOO adapter, masking only confirmed discovery token sequences.
2. **RLOO, all samples blocked:** Same weights, blocking *every* previously sampled token sequence on that input (including malformed and rejected draws).
3. **Escape RLOO, all samples blocked:** Same all-sampled mask, paired with a fresh 706-update adapter whose `+1.0` correctness credit requires explicit CanDis disagreement (suppressing 292 correctness points on the new training trajectory and 443/609 on control replay; note that lowering CanDis-recognized siblings pushed **249** typed, verifier-rejected completions to positive advantage in counterfactual RLOO replay—see [training evidence](../evidence/v3.6/escape-training/README.md)).

#### Diagnostic 441-input continuation (11–12 neural probes/input; 4,776 on the 406 subgroup)

| Continuation | Exact repeats | Typed neural repeat rate | Raw pairs | Refuted (`#`) | Kept pairs | Kept / 441 | Kept / 406 | End-to-end (raw / 649) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RLOO, discoveries blocked | 1,637 | 57.6% | 325 | 25 | 300 | 56 | 46 | 1,390 / 265 (50.1 min, 2,177 GPU-s) |
| RLOO, all samples blocked | 0 | 37.9% | 337 | 23 | 314 | 58 | 48 | 1,402 / 267 (58.3 min, 2,646 GPU-s) |
| Escape RLOO, all samples blocked | 0 | 36.2% | 422 | 36 | 386 | 63 | 53 | 1,487 / 273 (59.5 min, 2,724 GPU-s) |

All-sampled blocking removed all 1,637 exact repeats (lowering typed repeats from 57.6% → 37.9%; replacement completions grew from 169,254 to 204,609 tokens, raising GPU time from 2,177 s to 2,646 s; raw gain +12, 95% CI `[-3, +31]`). With the mask fixed, Escape RLOO added +85 raw pairs (10 direct, 75 mutation; 80 on human inputs; 95% CI `[+11, +160]` rewrites, `[-4, +16]` inputs). Historical repeat breakdowns (13.4% ordered / 21.7% RLOO exact repeats; 725 of 1,805 normalized repeats from novel token bodies) are archived in [`historical-repeats.json`](../evidence/v3.6/escape-study/historical-repeats.json). [Full 441-input results](../evidence/v3.6/escape-study/results.md) · [Cost curves](../evidence/v3.6/escape-study/residual-costs.pdf)

#### Full 5,192-draw reallocation onto the 406 CPU misses (seed 7493; 12–13 probes/input)

| Arm (on 406 misses) | Raw | Refuted (`#`) | Surviving pairs | Hits / 406 | Human / 216 | Typed repeats | End-to-end surviving / 649 (Human / 303) | Wall (min) | GPU-s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| RLOO, discoveries blocked | 314 | 26 | 288 | 48 | 32 | 59.0% | **1,388 / 291** (119 human) | 44.1 | 1,867 |
| RLOO, all samples blocked | 328 | 26 | 302 | 50 | 34 | 38.1% | **1,402 / 293** (121 human) | 49.0 | 2,145 |
| Escape RLOO, all samples blocked | 403 | 25 | 378 | 59 | 38 | 37.2% | **1,478 / 302** (125 human) | 48.9 | 2,133 |

* **Pareto dominance:** Compared with the earlier all-input frontier hybrid (`1,110` rewrites, `250/649` inputs, `105/303` human, `50.0` min, `2,321` GPU-s), CPU-first reallocation on the 406 misses wins on every metric simultaneously.
* **Seed-7493 paired contrast (Escape vs. Standard RLOO, all-sampled):** `+76` surviving rewrites (7 direct + 69 mutation; 95% parent-cluster CI `[-2, +157]`), `+9` inputs (CI `[-2, +20]`), and `+4` human inputs (CI `[-5, +13]`; 26 shared, 12 gained, 8 lost). [Full 406-input report](../evidence/v3.6/full-menu-406/results.md) · [Reproduction](full-menu-406-run.md)

---

## 3. Pre-Registered Three-Seed Replication (`7494`–`7496`)

Holding both frozen adapters, CPU histories, and exact 12–13 probe allocations fixed, we replicated the all-sampled comparison across three fresh paired search seeds ([protocol](../evidence/v3.6/full-menu-multiseed/statistical-plan.md), [results](../evidence/v3.6/full-menu-multiseed/results.md), [reproduction](full-menu-multiseed-run.md)):

| Fresh seed | RLOO rewrites | Escape rewrites | Δ Rewrites | RLOO human / 216 | Escape human / 216 | Δ Human |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7494 | 313 | 309 | −4 | 39 | 33 | −6 |
| 7495 | 292 | 264 | −28 | 36 | 33 | −3 |
| 7496 | 271 | 320 | +49 | 30 | 32 | +2 |
| **Fresh mean** | **292.0** | **297.7** | **+5.7** | **35.0** | **32.7** | **−2.3** |

* **No consistent Escape-RLOO advantage:** 95% parent-cluster CIs straddle zero (`[-36.7, +46.7]` rewrites, `[-6.7, +2.3]` human inputs; 1 win / 2 losses each). Direct neural deltas were tiny (`+4, -3, +2`), while mutation descendants drove the swings (`-8, -25, +47`).
* **Unsaturated human tail:** Across the three fresh seeds, Standard RLOO reached **63 / 216** human CPU misses in ≥ 1 seed (26 in ≥ 2, 16 in all 3), Escape reached **57 / 216**, and their union reached **71 / 216**—bringing cumulative human coverage with CPU (87) to **150–158 / 303**.
* **99.2% cardinality false-positive rate:** Larger-scope checks refuted **121 of 122** cardinality-bearing credited spellings across the six fresh runs (100 distinct normalized pairs across 7 inputs; only 1 cleared all three bounds).

* **CanDis v3.7 rebase (RexGen relational-algebra quotient):** Upgrading to CanDis v3.7 (`f80b6012`) absorbed 47/1,100 CPU pairs but only 35/1,128 (3.1%) surviving v3.6 neural-residual pairs, leaving 96.9% intact and confirming the null result for Escape RLOO across both fixed-adapter transfer (`−6.3` pairs, `108/108` `#` refuted) and fresh v3.7 retraining (`+7.0` pairs, `147/147` `#` refuted, **66 / 217** pooled residual human = **152 / 303** with CPU). See [v37-replication.md](v37-replication.md) and [v37-trained-rloo.md](v37-trained-rloo.md).

---

## 4. Reproduce the Offline & Native Escape Audits

Verify the archived manifest with `(cd evidence/v3.6/escape-study && sha256sum -c SHA256SUMS)`. The commands below replay the archived ledgers on CPU (requires Python 3.10+; Matplotlib only for the PDF figure):

```bash
export PYTHONPATH="$PWD"
E="$PWD/evidence/v3.6/escape-study"
OUT="${OUT:-$PWD/build/escape-replay}"
mkdir -p "$OUT"

python scripts/escape_baseline.py --output "$OUT/historical-repeats.json"
python scripts/escape_families/lean_instances.py evidence/v3.6/escape-families/pairs.jsonl.gz \
  --out "$OUT/lean-instances.json"
python scripts/escape_residual_audit.py --proof "$E/discovery-proof.jsonl.gz" \
  --output "$OUT/search-comparison.json"
python scripts/escape_cardinality_audit.py --proof "$E/discovery-proof.jsonl.gz" \
  --comparison "$OUT/search-comparison.json" --probes "$E/cardinality-probes.jsonl.gz" \
  --summary "$OUT/cardinality-summary.json"
python scripts/escape_resource_curves.py --output "$OUT/resource-curves.json" \
  --figure "$OUT/residual-costs.pdf"
```

* **Fresh native JVM replay:** Pass `--native` and a new `--proof` path to `escape_residual_audit.py`, then pass that proof to `escape_cardinality_audit.py --native` with a fresh `--probes` path.
* **Lean 4 & isolated CanDis schema probes:** Run `python scripts/escape_schema_probes.py --lean /path/to/lean --output "$OUT/isolated-schemas.json"` with Lean 4.36.0.
* **New timed searches:** See [full-menu-406-run.md](full-menu-406-run.md), [full-menu-multiseed-run.md](full-menu-multiseed-run.md), [symmetric-rlvr.md](symmetric-rlvr.md), and [`evidence/v3.6/escape-residual/README.md`](../evidence/v3.6/escape-residual/README.md).
