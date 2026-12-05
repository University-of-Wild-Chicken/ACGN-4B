# Search performance by per-input draw budget

Each method uses the same 649 held-out predicates. Every model proposal, mutation and submitted identity counts as one draw. A discovery is a distinct verified nonteacher input/rewrite pair outside frozen CanDis v3.6, with input, teacher and prior finds compared after normalization.

| Method | @1 | @4 | @8 | @16 | @32 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Uniform mutation | 21 / 21 | 82 / 79 | 139 / 129 | 200 / 167 | 252 / 197 |
| Direct RLVR | 11 / 11 | 32 / 30 | 62 / 52 | 106 / 78 | 170 / 118 |
| Direct RLVR + root mutation | 11 / 11 | 32 / 30 | 62 / 52 | 188 / 150 | 273 / 209 |
| Direct RLVR + fixed pivot pool | 11 / 11 | 32 / 30 | 62 / 52 | 236 / 150 | 378 / 209 |
| Direct RLVR + growing pivot pool | 11 / 11 | 79 / 71 | 166 / 132 | 253 / 174 | 410 / 218 |

Each cell gives distinct verified rewrites / inputs with at least one discovery. Columns give the charged draws per input.

## Draw accounting and repeat rates

| Draws per input | Method | Total draws | Typed draws | Typed repeats | Repeats / typed | Distinct rewrites | Inputs with a discovery | Hit rate |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Uniform mutation | 649 | 649 | 0 | 0.00% | 21 | 21 | 3.24% |
| 1 | Direct RLVR | 649 | 462 | 0 | 0.00% | 11 | 11 | 1.69% |
| 1 | Direct RLVR + root mutation | 649 | 462 | 0 | 0.00% | 11 | 11 | 1.69% |
| 1 | Direct RLVR + fixed pivot pool | 649 | 462 | 0 | 0.00% | 11 | 11 | 1.69% |
| 1 | Direct RLVR + growing pivot pool | 649 | 462 | 0 | 0.00% | 11 | 11 | 1.69% |
| 4 | Uniform mutation | 2,596 | 2,596 | 391 | 15.06% | 82 | 79 | 12.17% |
| 4 | Direct RLVR | 2,596 | 1,778 | 398 | 22.38% | 32 | 30 | 4.62% |
| 4 | Direct RLVR + root mutation | 2,596 | 1,778 | 398 | 22.38% | 32 | 30 | 4.62% |
| 4 | Direct RLVR + fixed pivot pool | 2,596 | 1,778 | 398 | 22.38% | 32 | 30 | 4.62% |
| 4 | Direct RLVR + growing pivot pool | 2,596 | 2,194 | 201 | 9.16% | 79 | 71 | 10.94% |
| 8 | Uniform mutation | 5,192 | 5,192 | 1,444 | 27.81% | 139 | 129 | 19.88% |
| 8 | Direct RLVR | 5,192 | 3,548 | 1,267 | 35.71% | 62 | 52 | 8.01% |
| 8 | Direct RLVR + root mutation | 5,192 | 3,548 | 1,267 | 35.71% | 62 | 52 | 8.01% |
| 8 | Direct RLVR + fixed pivot pool | 5,192 | 3,548 | 1,267 | 35.71% | 62 | 52 | 8.01% |
| 8 | Direct RLVR + growing pivot pool | 5,192 | 4,790 | 1,020 | 21.29% | 166 | 132 | 20.34% |
| 16 | Uniform mutation | 10,384 | 10,384 | 4,731 | 45.56% | 200 | 167 | 25.73% |
| 16 | Direct RLVR | 10,384 | 7,130 | 3,441 | 48.26% | 106 | 78 | 12.02% |
| 16 | Direct RLVR + root mutation | 10,384 | 8,740 | 3,020 | 34.55% | 188 | 150 | 23.11% |
| 16 | Direct RLVR + fixed pivot pool | 10,384 | 8,740 | 2,997 | 34.29% | 236 | 150 | 23.11% |
| 16 | Direct RLVR + growing pivot pool | 10,384 | 9,566 | 3,541 | 37.02% | 253 | 174 | 26.81% |
| 32 | Uniform mutation | 20,768 | 20,768 | 13,200 | 63.56% | 252 | 197 | 30.35% |
| 32 | Direct RLVR | 20,768 | 14,349 | 8,559 | 59.65% | 170 | 118 | 18.18% |
| 32 | Direct RLVR + root mutation | 20,768 | 19,124 | 10,455 | 54.67% | 273 | 209 | 32.20% |
| 32 | Direct RLVR + fixed pivot pool | 20,768 | 19,124 | 10,435 | 54.56% | 378 | 209 | 32.20% |
| 32 | Direct RLVR + growing pivot pool | 20,768 | 19,124 | 10,136 | 53.00% | 410 | 218 | 33.59% |

Hit rates use all 649 inputs. Typed repeats count normalized outputs already seen among typed draws for the same input and arm. All prefixes come from the same 32-draw trajectory for that arm. [Machine-readable counts](budget-table.tsv)
