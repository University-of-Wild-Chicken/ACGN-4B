# Why six human predicates yielded pivots

The original direct RLVR checkpoint had eight open draws for each of 303 alpha-masked Alloy4Fun inputs and 346 generated inputs. A pivot is a distinct, verified nonteacher rewrite outside CanDis and the entire unrestricted one-step mutation menu of its original input. Each credited pair passed scopes 3, 4 and 5. The six successful human inputs supplied seven such rewrites. The counts below come from the sampled proposals, and measure this policy's coverage of these two held-out problem families.

## Where candidates were lost

Each cell counts **inputs with at least one qualifying draw**, so every row includes only inputs that passed the preceding row.

| Gate at eight draws | Human Alloy4Fun | Generated |
| --- | ---: | ---: |
| Scheduled inputs | 303 | 346 |
| At least one typed predicate | 301 | 341 |
| Changed after normalization and distinct from teachers | 287 | 333 |
| Also equivalent at scope 3 with Rewarder acceptance | 87 | 106 |
| Also outside CanDis, verified through scope 5 | 10 | 42 |
| Also outside the unrestricted root menu | **6** | **40** |

Human inputs usually produced changed, well-typed formulas. Among their 2,424 draws, 1,107 yielded a scope-3 counterexample and 689 failed typing or parsing. Only 19 of those 689 reached the 96-token generation cap. Of 187 changed, nonteacher human draws that did preserve semantics at scope 3, CanDis already recognized 171. The remaining 16 occurrences represented 12 distinct rewrites. Five of the 12 were in the original mutation menu. For generated inputs, 65 of 217 changed, equivalent draws escaped CanDis. Typed repeat rates were 729/1,735 (42.0%) for human inputs and 538/1,813 (29.7%) for generated inputs.

More draws changed coverage. With the same direct checkpoint and 32 draws per predicate, human pivot coverage rose to 33/303 (10.9%), versus 79/346 (22.8%) for generated inputs. The human cohort then produced 41 distinct pivots, the generated cohort 114. All six human inputs with pivots at eight draws came from trash specifications. At 32 draws the model also reached three of the 68 labelled-transition-system inputs. The machine-readable breakdown gives exact counts by exercise collection and parent.

## A controlled probe of the synthetic advantage

The generator takes a human predicate, adds a Boolean connective and a nonemptiness guard, and renames the declared symbols. We recovered each pre-wrapper predicate in its generated signature vocabulary and checked its alpha-equivalence to the recorded human parent. We then submitted that exact unwrapped body to the same verifier with the generated predicate as the source. We also checked known teachers and both the eligible and unrestricted mutation menus. This targeted diagnostic used synthetic construction metadata, separately from search evaluation.

| Synthetic wrapper | Tested | Dropping the wrapper was a verified off-menu pivot | Model recovered that exact key at 8 | At 32 |
| --- | ---: | ---: | ---: | ---: |
| Guard implies predicate | 91 | 45 | 18 | 31 |
| Predicate iff guard | 76 | 9 | 1 | 1 |
| Predicate and guard | 85 | 0 | 0 | 0 |
| Predicate or guard | 94 | 0 | 0 | 0 |
| **All** | **346** | **54** | **19** | **32** |

Removing the added wrapper alone accounts for **19 of the 48 distinct synthetic pivots at eight draws**. Discarding these exact keys reduces synthetic input coverage from 40/346 to 25/346. At 32 draws the analogous reduction is from 79/346 to 58/346. For example, a universally quantified statement about members of an empty set already holds vacuously. An implication guarded by that set's nonemptiness can therefore reduce to the original universal statement. The generator added that outer guard to its human parent.

All 303 human parents have at least one generated relative. Selecting one relative per parent by smallest input hash before reading outcomes gives 36 pairs in which only the generated input produced a pivot, five in which only the human input did, one in which both did and 261 in which neither did. The matched comparison fixes the underlying predicate and domain. The wrapper, renaming, teacher exclusions and decoder prompt still differ between a parent and its generated relative.

At the same eight-slot budget as the original model, multi-hop symbolic search found 42 outside-menu rewrites on 30 human inputs, against the model’s seven on six inputs. At 32 slots the one-hop symbolic control found 92 rewrites on 72/303 human predicates from the original menus. Multi-hop expansion found 391 on the same 72 human inputs. The original model's seven eight-draw human pivots all remained absent from those 391 normalized pairs. Four of its six successful human inputs had no discovery in the 32-slot multi-hop run. This establishes some complementary coverage even though the model rarely supplied a starting point.

With the original adapter in the matched BM25 experiment, 36/303 human inputs had a neural discovery outside the unrestricted original menu under the root prompt and 45/303 under the frontier prompt. Both arms made an off-menu neural first discovery on 32 human inputs. These observations span all eight neural slots within 32 total slots. Both policies reached 105 human inputs by any method. Their first-hit slots matched across all 649 predicates. Conditioning can improve the second step once a verified starting point exists. The change from the historical six to this range also includes BM25, answer blocking and access to intervening mutations. Swapping the RLOO+KL adapter into the same frontier policy lowered human all-stage coverage to 95/303 and human off-menu neural coverage to 38/303. Its synthetic all-stage coverage rose from 145/346 to 152/346.

One genuine human pivot rewrote `all x: A - C | x in B` as `all x: A - B | x in C`. Both say that every member of A must belong to B or C. This type of relational reformulation was rare under the historical policy. Its original training ledger awarded first-time novelty on 18/279 human training inputs and 47/427 generated training inputs. The RLOO+KL trajectory gave novelty to 15/279 human and 44/427 generated training inputs, producing 21 and 59 distinct pairs. Across all 5,648 draws per trajectory, changing the credit rule increased typed outputs from 3,197 to 4,093 and correctness-positive outputs from 414 to 609. Distinct training novelty moved from 81 to 80. On the 5,192 held-out draws the typed rate rose from 68.34% to 87.08%, but repeats among typed draws rose from 35.71% to 52.16%. Across the 2,424 human draws, the count of untyped outputs fell by 391. The two largest increases were 233 additional counterexample-bearing outputs and 104 additional changed, equivalent nonteacher outputs already recognized by CanDis. There were seven distinct off-menu human pivots for both checkpoints, covering six human inputs for the original adapter and seven for RLOO+KL. Three inputs were reached by both. The paired 95% interval for the change in human pivot coverage spans −1.32 to +1.98 percentage points.

[Per-gate counts, paired outcomes and proposal examples](../evidence/v3.6/frontier/pivot-attrition.json) · [Per-input counts](../evidence/v3.6/frontier/pivot-inputs.jsonl.gz) · [Native guard checks](../evidence/v3.6/frontier/guard-probe.jsonl.gz) · [Diagnostic scripts](../scripts/pivot_attrition.py)
