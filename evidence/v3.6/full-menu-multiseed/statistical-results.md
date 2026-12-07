# Did escape training improve search on fresh seeds?

Escape training beat the all-verified RLOO control on one of three fresh search seeds. It averaged **5.7 more surviving rewrites** per 5,192 neural probes and reached **2.3 fewer human inputs** per run. Both checkpoints used the same 406 CPU-residual inputs, including 216 human predicates, and the same all-sampled blocking policy. Each run had 15,576 follow-up mutation slots. [Registered analysis](statistical-plan.md) · [Raw-ledger recount](statistics.json)

| Search seed | Control rewrites | Escape rewrites | Difference | Control human inputs | Escape human inputs | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7494 | 313 | 309 | −4 | 39 | 33 | −6 |
| 7495 | 292 | 264 | −28 | 36 | 33 | −3 |
| 7496 | 271 | 320 | +49 | 30 | 32 | +2 |
| Fresh mean | 292.0 | 297.7 | +5.7 | 35.0 | 32.7 | −2.3 |

The observed differences span **−28 to +49 rewrites** and **−6 to +2 human inputs**. Each outcome improved once, declined twice and had zero ties. Conditional on these three search seeds, a paired bootstrap over 231 eligible parent clusters gave a 95% interval of **−36.7 to +46.7** for the mean rewrite difference. Resampling the 216 eligible human parents gave **−6.7 to +2.3** for the mean human coverage difference. Both intervals include zero. Three paired seeds supply little information about the frequency of a gain on future seeds. The exact two-sided sign probability under the prespecified exchangeable-sign null was 1 for each outcome. The comparisons use one trained checkpoint per reward policy. [Methods and estimates](statistics.json)

Different human predicates benefited on different runs. Relative to the control, escape training gained 6 human inputs and lost 12 on seed 7494, gained 8 and lost 11 on 7495, and gained 10 and lost 8 on 7496. Across the three runs, 49 human inputs were reached by both methods at least once, 8 by escape alone, 14 by the control alone, and 145 by neither. The first-discovery breakdown also varied. Escape gained 4, lost 3 and gained 2 direct neural discoveries on the three seeds. The corresponding mutation differences were −8, −25 and +47. [Per-input reach and attribution](statistics.json)

Every reported rewrite survived the common bounded checks and removal of any normalized pair with a concrete larger-scope counterexample on a credited spelling in the six runs. Removing counterexamples within each seed separately, or additionally removing pairs refuted on the earlier 7493 study, gave the same counts. No surviving pair had an inconclusive registered stress check. The previously observed 7493 run recorded +76 rewrites and +4 human inputs. Its larger gain did not recur on the fresh seeds. [Independent native adjudication](audit/README.md) · [Historical comparison](../full-menu-406/paired-intervals.json)

This command checks the archived result against a fresh recount from the repository root.

```sh
python scripts/fullmenu_multiseed_statistics.py | cmp - evidence/v3.6/full-menu-multiseed/statistics.json
```
