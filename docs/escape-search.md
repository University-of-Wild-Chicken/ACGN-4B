# Which rewrites escape CanDis?

The question is whether the local model can supply a reusable law or a first verified rewrite for a predicate on which symbolic search has stopped. The two outcomes use different units. A law can explain many descendants of one predicate. A newly reached input counts once, regardless of how many descendants its pivot yields.

## Count families across independent inputs

The published frontier-conditioned hybrid produced 663 distinct input–rewrite pairs absent from the matched CPU multi-hop run. Its model also found 63 normalized rewrites outside the entire original one-step menu on 45 human Alloy4Fun predicates. The cohorts overlap in 60 pairs, giving 666 pairs on 185 input predicates for the rule study. In each case, the candidate passed the native nonteacher, CanDis, Rewarder and SAT checks against the original input in its declared context.

A concrete instance can remain equivalent after removing the signature and field constraints. Turning its concrete operands into arbitrary holes is a stronger claim. We retain the input-specific proof or counterexample separately from the result for the generalized schema. We count independent human parents alongside pairs so that a long mutation chain or a group of synthetic relatives cannot dominate family support. [Family catalog and per-pair evidence](../evidence/v3.6/escape-families)

### A human example

For arbitrary same-arity relations, `(A - C) in B` and `(A - B) in C` both assert that every tuple in `A` belongs to `B` or `C`. A model draw on a human Alloy4Fun predicate produced exactly this exchange. Frozen CanDis also misses an isolated instance with independent subset signatures. Lean proves the law over arbitrary sets of atoms or tuples.

On a generated example, the outer disjunction `(some x : S | P[x]) or some S` is equivalent to `some S`. Any witness for the first disjunct already satisfies the second. Replacing `P` with an unrelated predicate therefore produces further correct candidates without adding a new law. [Lean theorems](../proofs/EscapeLaws.lean) · [Concrete matched instances](../evidence/v3.6/escape-study/lean-instances.json) · [Frozen CanDis on the isolated spellings](../evidence/v3.6/escape-study/isolated-schemas.json)

A conditional family equates `A = B` with `B in A` given `lone A` and `some B`. CanDis missed the isolated spelling even under these sufficient declarations. Dropping `lone A` permits `A = {a,b}, B = {b}`. Dropping `some B` permits `A = {a}, B = none`. The inclusion holds and equality fails in both native witnesses. The fitted pattern occurred on three independent input predicates, including two human neural off-menu pairs.

Across the 666 pairs, 404 had a declaration-free proof, another 55 had a declaration-free vacuous-guard proof, and 160 had a proof using declarations plus a counterexample after relaxation. Six more had a relaxed counterexample and only bounded evidence under the original declarations. Four needed a minimum universe size and 13 remained unresolved. The remaining 24 failed in their original declarations at larger scopes. All 24 contained integer cardinality and came from four original predicates. Four were direct human off-menu rewrites, spread over two inputs. [Classification by cohort and independent parent](../evidence/v3.6/escape-families/results.md)

The 574 fitted anti-unifiers yielded 32 declaration-free and four guarded templates with first-order proofs. The 32 matched 60 concrete pairs on 37 human parents. The four guarded templates matched nine pairs on six parents. The schema checks gave shared holes arbitrary replacements of the right arity and binder dependencies. The counts measure exact oriented templates. Several templates can express the same mathematical law.

## Spend model draws on the CPU residual

The CPU screen gives all 649 held-out inputs 32 slots of uniform multi-hop mutation without replacement. Only a new normalized nonteacher rewrite passing the scope-3, 4 and 5 SAT checks, the scope-3 Rewarder, and the CanDis exclusion earns a discovery. The fresh screen submitted 11,858 candidates in 20,768 allocated slots, spent 107,921 SAT calls, and found 1,065 rewrites on 208 inputs. It took 670.71 seconds while training and validation shared the workstation. The published exclusive CPU run took 614.16 seconds and reproduced the same decisions and SAT charges.

All 441 remaining inputs had exhausted the root menu exposed by the registered mutation policy. The prompt and replacement must fit within 512 tokens, and a replacement can contain at most 32 tokens. Removing those filters from the same one-step generator exposes further candidates on some inputs. The residual contains 231 human and 210 generated predicates. Each residual pipeline inherits the CPU histories and allocates 5,192 neural draws and 15,576 more mutation slots to those inputs. Each input receives eleven neural probes, and a precommitted hash selects 341 to receive a twelfth. Under this policy, only a new discovery can open a mutation branch. GPU draws on a solved input would still be capable of finding *additional* equivalents. Residual routing prioritizes reaching new inputs. [CPU ledger and exact continuation protocol](../evidence/v3.6/escape-residual/README.md)

Three arms distinguish the effects of training and decoding. First, the published RLOO+KL model uses its original discovery-only mask. Second, the same weights block all previously sampled complete token sequences on that input, including malformed outputs. Third, a fresh 706-update adapter uses the same all-sampled mask and earns the correctness point only on accepted equivalents with explicit CanDis disagreement. The training procedure keeps syntax, the well-typed repeat penalty, the invalid-output penalty, group-shared novelty, and the KL coefficient. Every model sample consumes one budgeted draw. Different token sequences can still normalize to the same predicate.

On the new training trajectory the gate suppressed 292 correctness points. Distinct training discoveries moved from 80 to 79 and the number of training predicates reached moved from 59 to 61. Replaying the *same* 5,648 control samples under both reward formulas isolates one side effect of group credit. Lowering the reward of a recognized equivalent raises the relative advantage of its siblings. In this replay, 249 typed, verifier-rejected completions moved from nonpositive to positive advantage despite their own reward staying fixed. Both training ledgers were independently rescored. [Training evidence and matched reward counterfactual](../evidence/v3.6/escape-training/README.md)

In the historical ordered-adapter hybrid, 695 of 5,192 model draws (13.4%) exactly repeated an earlier neural token body. Under the historical RLOO adapter, 1,128 of 5,192 (21.7%) did so. The latter run had 1,805 normalized repeats among 4,218 typed neural draws (42.8%). Of those normalized repeats, 725 came from token bodies the model had never sampled on that input. The published trajectories establish the baseline duplicate counts. A new decoding policy changes the subsequent history, pivots and reachable branches. [Historical token and normalization counts](../evidence/v3.6/escape-study/historical-repeats.json)

### What a larger symbolic menu buys

We removed the generator's length restrictions on the 441 registered zero-hit inputs. The raw generator supplied 394 previously unevaluated typed keys. Of these, 123 were known teacher keys. The other 271 keys and three additional spellings of previously seen eligible keys received fresh native checks. This found **35 rewrites on 35 inputs** in 32.86 seconds and 2,104 SAT4J calls. None of the three aliases yielded a discovery. Combining both CPU stages gives **1,100 rewrites on 243 of 649 inputs** in about 704 seconds with zero GPU time. This sensitivity test stops at each verified first step.

Under the complete one-step generator and the registered gates, 406 inputs still had no verified starting point, including 216 human and 190 generated inputs. The neural arms all retain the original 441-input allocation. Their outcomes on the 406 are an observed subgroup, with no reallocation of draws. [Unrestricted symbolic search, verified pairs and costs](../evidence/v3.6/escape-full-root/README.md)

## Held-out results

With the published RLOO weights, all-sampled blocking removed 1,637 exact repeats. Typed repeats fell from 2,450/4,252 (57.6%) to 1,233/3,257 (37.9%). Replacement completions used 204,609 tokens, up from 169,254. The mask gained 12 rewrites and two inputs at equal draws, while inclusive CUDA-stream time rose from 2,177 to 2,646 seconds. The paired 95% interval for rewrites was −3 to +31. A new token sequence could still decode to the same predicate or normalize to an earlier one.

Under the same all-sampled mask, changing the training reward raised residual yield from **337 to 422** and first-hit coverage from **59 to 65 of 441**. The typed-repeat rate was **1,185/3,269 (36.2%)**. Of the 85 net additional pairs, ten came directly from generation and 75 from subsequent mutation. Human predicates contributed 80 additional pairs across the two held-out problem families. The new weights reached 17 inputs the control missed and lost 11 the control had reached. The parent-paired 95% bootstrap intervals were +11 to +160 rewrites and −4 to +16 inputs. These intervals resample the held-out parent predicates from this single training and search seed.

Among the 406 predicates left by the full-menu CPU pass, the escape-trained model found 365 rewrites on 55 inputs, including 34 of 216 human predicates. All-masked RLOO found 299 on 49 inputs, including 31 human predicates. Each arm spent 4,776 of its 5,192 probes on this subgroup. Fresh native replay reconfirmed all 1,700 credited source–candidate surfaces across the CPU and continuation arms at the registered bounds. The larger-scope cardinality stress tests then refuted 25, 23 and 36 rewrites in the discovery-only, all-sampled and escape-trained arms respectively. Removing these demonstrated failures leaves **300, 314 and 386** rewrites on **56, 58 and 63** of the 441 inputs. Other rewrites have the evidence recorded for their original bounds. [Results and budget tracker](../evidence/v3.6/escape-study/results.md) · [Larger-scope evidence](../evidence/v3.6/escape-study/cardinality-summary.json)

The complete registered escape-trained pipeline found **1,487 rewrites on 273 of 649 inputs** in 59.5 minutes, with 142,891 SAT4J calls and 2,724 CUDA-stream seconds. For an allocation comparison using the original weights, combine the same CPU screen with the independently recorded all-input RLOO hybrid. Their deduplicated union reached 248 inputs with 1,696 distinct rewrites. Moving the original model's 5,192 probes onto the 441 zero-hit inputs reached 265 inputs with 1,390 rewrites. Equal neural and mutation slot counts therefore supported different coverage and yield on this schedule. The archived hybrid started with its own blank history and used eight probes per input. [Per-arm costs and overlaps](../evidence/v3.6/escape-study/search-comparison.json) · [Measured continuation cost curves](../evidence/v3.6/escape-study/residual-costs.pdf)

## Reproduce the analyses

The study directory has a SHA-256 manifest covering the larger-scope witnesses, native discovery replay, resource curves and result tables. Run `(cd evidence/v3.6/escape-study && sha256sum -c SHA256SUMS)` to verify those files.

From the artifact root, the following commands use the archived ledgers. Set `OUT` to a writable directory. The native modes also require the pinned v3.6 build. Replaying or regenerating the fitted family proofs uses the pinned Z3 environment described in the family guide. Matplotlib is required only for the resource figure.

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

To regenerate bounded proofs, run the residual audit with `--native` and write `--proof` into `$OUT`. Pass that new proof and its comparison summary to the cardinality audit with `--native` and a new `--probes` path. To check the ten representative laws and their isolated CanDis spellings, run `python scripts/escape_schema_probes.py --lean /path/to/lean --output "$OUT/isolated-schemas.json"` with Lean 4.36.0. For a new timed search, supply the three measured arm directories under `--root` and the corresponding unrestricted symbolic control under `--full-root`. [Family-proof environment](escape-families.md) · [Training recipe](symmetric-rlvr.md) · [Residual search commands](../evidence/v3.6/escape-residual/README.md)

## Reallocating every neural draw to the full-menu residual

In the fresh run, the two CPU stages found 1,100 rewrites on 243 inputs in 650.65 seconds and 110,025 SAT calls. The 406 remaining predicates received all 5,192 neural draws in each arm. After the larger-scope cardinality checks, the discovery-only RLOO control found **288 rewrites on 48 inputs**, including **32 of 216 human inputs**. Blocking every sample with the same weights yielded **302 on 50**, including **34 human inputs**. The escape-trained weights with that mask yielded **378 on 59**, including **38 human inputs**.

The escape-trained arm added seven direct neural discoveries and 69 mutation descendants over the all-sampled control. It reached 12 human inputs missed by that control and missed eight that the control reached. The paired 95% parent-cluster intervals were −2 to +157 for the gain of 76 rewrites and −5 to +13 for the gain of four human inputs. Across the shared CPU and escape-trained stages, 1,478 rewrites survived on 302 of 649 inputs, including 125 of 303 human inputs. [Fresh comparison and budget tracker](../evidence/v3.6/full-menu-406/results.md) · [Reproduction](full-menu-406-run.md) · [Paired intervals](../evidence/v3.6/full-menu-406/paired-intervals.json)

## Replication across search seeds

We repeated the two all-sampled arms with three fresh matched seeds. Each arm received the same 5,192 neural draws and 15,576 mutation slots on the same 406 predicates for every seed. After cardinality adjudication, the escape-minus-control differences were **−4, −28 and +49 rewrites**, and **−6, −3 and +2 human inputs reached**. The earlier gain of 76 rewrites and four human inputs came from a separate, previously observed seed.

Across the fresh seeds the reward change increased average rewrite yield by 5.7 and reduced average human coverage by 2.3. On the winning seed, two additional rewrites came directly from the model and 47 from mutation. The parent-paired 95% intervals for the mean differences were −36.7 to +46.7 rewrites and −6.7 to +2.3 human inputs, conditional on these three searches and fixed checkpoints. The six runs yielded 1,401 distinct credited input–spelling pairs. Larger-scope tests refuted 121 of 122 cardinality-bearing spellings, representing 100 normalized pairs on seven original inputs. [Recount, prefixes and costs](../evidence/v3.6/full-menu-multiseed/results.md) · [Evidence and enrolled search seeds](../evidence/v3.6/full-menu-multiseed/README.md)
