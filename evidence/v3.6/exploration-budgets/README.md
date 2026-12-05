# Discovery by draw budget on frozen CanDis v3.6

The [budget table](tables/budget-table.md) tracks distinct verified nonteacher rewrites outside CanDis and the number of predicates with at least one discovery after 1, 4, 8, 16, and 32 charged proposals. The [TSV](tables/budget-table.tsv) and [JSON](tables/budget-table.json) also give the model, mutation, and identity draw counts, plus the numerator and denominator of each typed repeat rate. All 25 rows use the same 649 held-out predicates and seed 7493.

## Policies

- **Uniform mutation** draws from the full one-step menu of the original predicate.
- **Direct RLVR** proposes open completions from the direct 706-update Qwen3.5-4B adapter. The first eight per input reproduce the frozen model tape. Draws 9–32 use the same prompt and categorical decoder with independent random streams for each input and ordinal.
- **Direct RLVR + root mutation** uses the first eight model draws and 24 original-menu draws. **Direct RLVR + fixed pivot pool** uses those same eight model draws, then preferentially mutates their verified out-of-menu discoveries. [Fixed-pool experiment, menus and native receipts](../pivot-search-32/README.md)
- **Direct RLVR + growing pivot pool** uses the same eight model proposals in four rounds. Each round spends two proposals on the model and six on mutation. A verified out-of-menu model discovery joins the parent queue. A newly discovered out-of-menu mutation child can join as well. Search rotates through the current parents, removes previously verified normalized answers for that input, and falls back to the original menu if necessary. Every proposed descendant is verified against the original predicate. The model prompt stays fixed throughout the search.

Each input starts with empty histories. Every attempted model output counts, including repeats and ill-typed completions. The two inputs with empty original menus receive charged identity submissions on mutation slots when no alternative exists. The draw allocation columns distinguish these from genuine mutations. The budgets are prefixes of each single 32-draw run. The scope of equivalence checking is 3, 4, and 5. The [eight-draw training comparison](../matched-706/README.md) used a ten-proposal cap for its uniform screening arm. The uniform arm here uses the full menu at every prefix.

On the 303 Alloy4Fun-derived inputs, the fixed-pivot policy found 96 rewrites and its original-only control found 84. On the 346 synthetic inputs the counts were 282 and 189. Regenerate the breakdown with `python3 scripts/pivot_origin_analysis.py` from the repository root. [Per-origin counts](origin-breakdown.json)

## Recount or extend the table

From the repository root, the following command reconstructs the table from the archived proposal ledgers and independent verifier evidence with Python 3.11 or later. It needs no GPU or Java. The output directory can be changed to retain previous tables.

```bash
BUNDLE=evidence/v3.6/exploration-budgets
python3 scripts/pivot_budget_table.py --run "$BUNDLE" --output build/budget-table
diff -r "$BUNDLE/tables" build/budget-table
```

To repeat the added arms, build the [frozen verifier](../../../docs/verifier.md) and use the project's [Python environment and exact direct adapter](../../../docs/replication.md). The pure model scorer uses the generated token sequences in its own output directory. The rolling hybrid reuses the saved eight model attempts per predicate. A fresh native audit compares the sampled candidates with independent verifier verdicts and reconstructs each parent's availability before the draw.

```bash
OUT="$PWD/runs/discovery-budgets"
python scripts/pivot_accumulating32.py --work "$OUT/cohort" --output "$OUT/search/accumulating"
python scripts/pivot_model32.py all --work "$OUT/cohort" --output "$OUT/model32" --base "$BASE" --adapter "$ADAPTER"
python scripts/pivot_budget_table.py --run "$OUT" --native accumulating
python scripts/pivot_budget_table.py --run "$OUT" --native pure
python scripts/pivot_budget_table.py --run "$OUT" --output "$OUT/tables"
```
