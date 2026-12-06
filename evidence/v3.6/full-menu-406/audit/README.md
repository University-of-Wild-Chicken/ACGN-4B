# Independent verification on the full-menu residual

The 406 original predicates include 216 human Alloy4Fun predicates and 190 generated variants. Each had zero credited discoveries through the full one-step CPU pass. The independently reconstructed handoff includes unsuccessful CPU judgments, so a subsequent typed proposal can repeat a normalized key the CPU already evaluated. All three neural continuations allocate exactly 5,192 probes. The same 320 inputs get 13 probes and the other 86 get 12.

## Results

All 612 distinct credited input–surface pairs passed independent native checks at scopes 3, 4 and 5. They represent 581 distinct input–normalized-key pairs across the three arms. No borderline surfaces needed adjudication. Of 84 surfaces selected for stress testing, 56 had original-declaration counterexamples on four inputs and 28 passed every additional bound. The 252 additional queries completed without timeouts or worker failures. The other 528 surfaces had no explicit cardinality operation. Each of the 56 refuted surfaces had a witness at both scope 8 with bitwidth 3 and scope 16 with bitwidth 4. Four also had a witness at scope 8 with bitwidth 4.

| RLVR reward and decoder blocklist | Pairs at scopes 3–5 | Pairs after removing counterexamples | Residual inputs reached after removal | Human pairs / inputs reached | Generated pairs / inputs reached |
|---|---:|---:|---:|---:|---:|
| Original reward, discoveries blocked | 314 | 288 | 48/406 | 201 / 32 | 87 / 16 |
| Original reward, all outputs blocked | 328 | 302 | 50/406 | 215 / 34 | 87 / 16 |
| CanDis-escape reward, all outputs blocked | 403 | 378 | 59/406 | 271 / 38 | 107 / 21 |

The escape-reward arm retained 82 neural discoveries and 296 mutation descendants. With the same decoder blocklist, the original reward retained 75 and 227, respectively. These two arms shared 164 retained pairs. The escape reward added 214 pairs absent from the original-reward arm, and the original reward found 138 absent from the escape-reward arm. Their input coverage overlapped on 39 predicates, with 20 unique to the escape arm and 11 unique to the original-reward arm.

## Reproduce

From the artifact root, use the Python and Java environment in the [replication guide](../../../../docs/replication.md). The first command validates the published evidence offline. The second submits fresh queries to the pinned v3.6 verifier and then rebuilds the result in a separate directory.

```sh
python scripts/fullmenu406_verify.py
python scripts/fullmenu406_verify.py --native --output build/fullmenu406-verification
python scripts/fullmenu406_verify.py --output build/fullmenu406-verification
```

Use `--root` for another complete matched run with its own `cpu-screen`, `full-root` and three arm directories. The signatures, fields and predicates come from the held-out original input associated with each ID. The audit verifies the handoff, model identity, matching allocation, decoder seeds, inherited normalized-key history, promotion lineage and actual credited native gates. Each `scope3`, `scopes4_5` and larger-scope `checks` row identifies the measured bitwidth together with the scope. Independent audit time is outside the timed online search.

## Evidence and denominators

- [Registered native evidence](bounded.jsonl.gz) contains an independent normalization, scope-3 CanDis/correctness/Rewarder verdict and original-declaration SAT checks at scopes 3, 4 and 5 for every unique credited or borderline input–surface pair. The same surface can belong to several arms. Borderline flags and any changes at replay stay explicit.
- [Larger-scope queries](stress.jsonl.gz) contain resolved source and candidate syntax trees for **every** credited exact surface. We checked their digests against the independent proof and selected any pair with a `CARDINALITY` node in either endpoint. These receive native SAT4J disagreement queries at 8/3, 8/4 and 16/4 in the original declarations. A SAT witness includes user signature and field extensions and both formula values. Identical scope/bitwidth work is shared across arms presenting the same literal surface. Empty `checks` means neither endpoint contained explicit cardinality.
- [Normalized pairs and trajectories](pairs.jsonl.gz) list the credited spelling, stage, slot, verified parent, complete ancestry, and first and nearest neural ancestors per arm. Post-stress counts remove a normalized pair across arms if any credited spelling has a larger-scope counterexample. An independently verified child can survive its parent's refutation. The optional ancestry counts identify such children in the recorded trajectories.
- [Per-input outcomes](per-input.jsonl.gz) include all 406 predicates and every arm, including zero discoveries. [Counts and paired differences](summary.json) give separate denominators for all, human and generated inputs. The label `after_observed_counterexamples` retains untested pairs and any selected pairs with inconclusive outcomes. A separate metric excludes inconclusive selected pairs. `passed_all_stress_bounds_on_every_credited_surface` counts only pairs whose every credited spelling was actually tested and passed all three stress queries. These remain bounded tests.
