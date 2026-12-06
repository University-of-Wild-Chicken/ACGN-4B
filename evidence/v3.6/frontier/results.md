# Frontier search results on frozen CanDis v3.6

Each cell gives distinct normalized, verified nonteacher rewrites / inputs with a discovery. Each arm has 649 inputs, including 303 human Alloy4Fun predicates. Every credited rewrite passed verification against the original predicate at scopes 3, 4 and 5. Neural proposals count toward the slot budget.

| Policy | @1 | @4 | @8 | @16 | @32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symbolic, original menu | 20 / 20 | 91 / 84 | 159 / 135 | 243 / 191 | 282 / 208 |
| Symbolic, multi-hop | 20 / 20 | 106 / 84 | 221 / 135 | 491 / 191 | 1,065 / 208 |
| Hybrid, root prompt | 36 / 36 | 114 / 88 | 258 / 148 | 530 / 213 | 1,086 / 250 |
| Hybrid, frontier prompt | 36 / 36 | 116 / 88 | 261 / 148 | 530 / 213 | 1,110 / 250 |
| Hybrid, frontier prompt and RLOO | 44 / 44 | 123 / 92 | 253 / 147 | 528 / 210 | 1,085 / 247 |

## Measured cost at 32 slots per input

Elapsed times include startup through the last completed result. The stream column uses CUDA events around model loading and batched decoding. Reserved time also charges intervals spent waiting for the CPU verifier. CPU times come from the dedicated serial reruns. Each arm had 20,768 slots.

| Policy | Evaluated | Exhausted slots | Typed repeats / typed | Neural repeats / neural typed | Wall seconds | SAT4J calls | GPU stream seconds | GPU reserved seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Symbolic, original menu | 8,887 | 11,881 | 0/8,887 (0.00%) | — | 462.0 | 69,390 | 0.0 | 0.0 |
| Symbolic, multi-hop | 11,858 | 8,910 | 0/11,858 (0.00%) | — | 614.2 | 107,921 | 0.0 | 0.0 |
| Hybrid, root prompt | 15,913 | 4,855 | 1,414/14,426 (9.80%) | 1,414/3,705 (38.16%) | 2,933.8 | 118,421 | 2,263.0 | 2,926.6 |
| Hybrid, frontier prompt | 15,914 | 4,854 | 1,405/14,493 (9.69%) | 1,405/3,771 (37.26%) | 3,002.2 | 119,288 | 2,320.8 | 2,994.8 |
| Hybrid, frontier prompt and RLOO | 15,747 | 5,021 | 1,805/14,773 (12.22%) | 1,805/4,218 (42.79%) | 2,721.7 | 118,163 | 2,073.9 | 2,717.3 |

## Human and generated inputs at 32 slots

The first two columns give discoveries / inputs reached. Off-menu means outside the unrestricted original mutation menu. The last column requires a neural off-menu discovery to be the first discovery of any kind for that input.

| Policy | Human (303) | Generated (346) | Off-menu rewrites, both cohorts | Human inputs with an off-menu neural discovery | Human inputs with an off-menu neural first discovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symbolic, original menu | 92 / 72 | 190 / 136 | 0 | 0 | 0 |
| Symbolic, multi-hop | 391 / 72 | 674 / 136 | 822 | 0 | 0 |
| Hybrid, root prompt | 501 / 105 | 585 / 145 | 856 | 36 | 32 |
| Hybrid, frontier prompt | 507 / 105 | 603 / 145 | 884 | 45 | 32 |
| Hybrid, frontier prompt and RLOO | 457 / 95 | 628 / 152 | 855 | 38 | 24 |

## Discoveries at a common resource cap

Each row holds one resource fixed. Other resources can vary. Completed slots follow the actual execution order, eight predicates at a time. CPU methods can reach their endpoint using zero GPU seconds. The full curves include intermediate caps and the count of inputs started, completed and hit.

| Resource cap | Symbolic, original menu | Symbolic, multi-hop | Hybrid, root prompt | Hybrid, frontier prompt | Hybrid, frontier prompt and RLOO |
| --- | ---: | ---: | ---: | ---: | ---: |
| 462.0 wall seconds | 282 | 836 | 144 | 154 | 139 |
| 69,390 SAT4J calls | 282 | 684 | 631 | 647 | 659 |
| 2,073.9 GPU stream seconds | 282 | 1,065 | 996 | 989 | 1,085 |
| 2,717.3 reserved GPU seconds | 282 | 1,065 | 1,013 | 1,011 | 1,085 |

Using the complete multi-hop symbolic run as the budget gives the following head-to-head comparison. A cell gives discoveries / inputs reached by the cap.

| Multi-hop budget | Symbolic, original menu | Symbolic, multi-hop | Hybrid, root prompt | Hybrid, frontier prompt | Hybrid, frontier prompt and RLOO |
| --- | ---: | ---: | ---: | ---: | ---: |
| 614.2 wall seconds | 282 / 208 | 1,065 / 208 | 189 / 49 | 197 / 49 | 196 / 49 |
| 107,921 SAT4J calls | 282 / 208 | 1,065 / 208 | 992 / 225 | 1,000 / 223 | 986 / 225 |

## Paired effects at 32 slots

Differences compare the same 649 inputs. The 95% percentile intervals use 10,000 paired bootstrap samples of the 303 human parents, keeping their generated variants together. They describe variation across these inputs at the measured seed.

| Policy change | Difference in rewrites (95% interval) | Difference in inputs reached (95% interval) |
| --- | ---: | ---: |
| Expand verified symbolic parents | +783 [+643, +934] | +0 [+0, +0] |
| Add eight original-prompt BM25 model slots in place of mutations | +21 [-89, +135] | +42 [+30, +55] |
| Add eight frontier-prompt BM25 model slots in place of mutations | +45 [-69, +162] | +42 [+30, +55] |
| Show the latest verified pivot to the same model | +24 [-17, +64] | +0 [+0, +0] |
| Use the RLOO+KL adapter in the same frontier search | -25 [-118, +64] | -3 [-15, +9] |

## Independent verification

Fresh frozen verifier workers reconfirmed all 2,521 distinct credited input/surface pairs. Normalizing and pooling the five arms gives 2,328 distinct input/rewrite pairs. Each policy receives its own credit.
The online search withheld credit for a candidate on input `b6b9f09c26424a051a3b7cd8b7939e5ea62c94582ea6db746094f33710fd0308`. The independent replay classified it as **unresolved**.

[Full resource curves](cost-curves.pdf) · [Cost data](cost-comparison.json) · [Per-origin results and paired intervals](discovery-summary.json) · [Feedback audit](feedback-audit.json) · [Direct RLOO comparison](symmetric/paired-direct.json) · [Human pivot diagnosis](../../../docs/human-pivots.md)
