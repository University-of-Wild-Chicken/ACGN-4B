# Mutation search from direct-RLVR rewrites

The frozen [eight-draw comparison](../matched-706/README.md) produced 62 direct-RLVR discoveries, four of which were also sampled by uniform mutation. Among the other 58, **55 rewrites on 46 inputs lie outside the original predicate’s full one-step mutation menu**. The remaining three have a menu entry with the same normalized form. All 55 retain their classification when the model-context and replacement-length filters are lifted. Across 649 inputs, this check covered 9,195 eligible options and 745 additional raw proposals. [All 58 rewrites with source predicates and menu witnesses](menus/direct-only.md) · [Menu audit](menus/summary.json)

## Results at 32 draws per input

**Pivot search found 378 distinct verified rewrites, 50% more than uniform mutation’s 252.** It found at least one rewrite on 209 of 649 inputs (32.20%). Uniform reached 197 (30.35%). The original-only continuation found 273 rewrites on the same 209 inputs as pivot search. All three arms spent 20,768 draws, and all three retained their totals on the 647 inputs with genuine proposals in every slot. [Per-arm counts and draw-ledger hashes](search/comparison.json)

The two model arms each spent 5,192 draws on the prefix and discovered 62 rewrites. On the 46 inputs with an eligible pivot, spending the next 1,104 draws on pivot mutation produced 124 distinct children. Spending those same slots on original-only mutation produced 19. The net gain from changing the starting point was **105 additional rewrites**. Of the 124 children, 123 lay outside the original eligible menu. Fifty of the 55 pivots yielded at least one child, across 43 inputs. [Per-pivot yields](audit/per-pivot.jsonl)

In a paired bootstrap over whole predicates, the 95% percentile interval for pivot search’s gain in distinct rewrites was +78 to +178 against uniform mutation and +71 to +142 against original-only continuation. The corresponding difference in predicates reached was +12 against uniform (interval −1 to +25) and zero against original-only continuation. These intervals describe variation in the mix of held-out inputs at this seed. [Paired bootstrap receipt](search/paired-bootstrap.json)

## How the 32 draws were spent

Each policy started with an empty discovery history for each of the 649 held-out predicates. The model policies replayed all eight recorded direct-RLVR completions for every input in their original order, including malformed outputs and repeats. An eligible pivot was a verified discovery from those eight draws whose normalized key was absent from the full original menu. Pivot selection used only that input’s observed draws and original menu. The earlier uniform sample was used to label the 58 for reporting.

- **Pivot search** spent the next 24 draws sampling one-step mutations of the eligible model rewrites. It cycled through a predicate’s pivots in discovery order and fell back to the original predicate if none had an available option.
- **Original-only continuation** saw the identical model prefix and spent all 24 remaining draws at the original predicate.
- **Uniform mutation** spent all 32 draws at the original predicate.

At each mutation step, search sampled uniformly over eligible spellings and excluded all previously discovered normalized forms for that input. Each method used the same random stream for a given slot, predicate and parent. Two inputs had empty original menus and yielded no model pivot. On an empty menu, a charged submission of the unchanged predicate filled the slot, following the original eight-draw protocol.

Every candidate was checked against the **original** predicate and its declarations. A discovery counted once per input and normalized output, after removing redundant conjuncts and carrier intersections and excluding the input, teacher answers and rewrites recognized by CanDis. SAT4J had to find no counterexample and witnesses for both truth values at scopes 3, 4 and 5. The ACGN Rewarder had to award correctness credit. The run used frozen ACGN v3.6 at `444c4079f8b67f2d4940ed660662fef755d70487` and seed 7493.

For example, input `e2bc979ccc11b697aeb627af` was `(S0 - (S0 & S2)) in S1`. On draw 2, direct RLVR proposed `(S0 - S1) in S2`. On draw 11, mutating this pivot produced `no ((S0 - S1) - S2)`. Both discoveries were outside the original menu. The second step used the ordinary membership-to-difference mutation on the model’s new expression.

## Reproduce the comparison

From the repository root, run the standard-library recount on the archived ledgers. It checks the ordered draws, pivot selection, original and pivot menus, and discoveries against the independently collected native-verifier responses.

```bash
python3 scripts/audit_pivot32.py --run evidence/v3.6/pivot-search-32 --offline
```

The optional `python3 scripts/pivot32_intervals.py evidence/v3.6/pivot-search-32/search` command reproduces the paired bootstrap with NumPy.

For a fresh native run, use the project's Python environment and JDK 17. The saved model completions are in Git. The commands below refresh menu membership, search, and the independent solver audit on CPU. [Environment setup](../../../docs/replication.md)

```bash
scripts/acgn_fetch.sh
scripts/verifier_build.sh
OUT="$PWD/runs/pivot-search-32"
python scripts/pivot_menu_audit.py --output "$OUT/menus"
python scripts/pivot_search32.py --work "$OUT/cohort" --menus "$OUT/menus/menus.jsonl" --output "$OUT/search"
python scripts/audit_pivot32.py --run "$OUT" --output "$OUT/audit"
```
