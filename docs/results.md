# Replaying the recorded 4B experiments

From the repository root, run the following with Python 3.8 or newer. The replay runs on CPU without network access, a model download, a JDK or external data.

```sh
python3 scripts/replay_results.py
python3 scripts/replay_results.py --arm at8/direct706 --arm at8/sft706 --json
```

The archive contains the original masked predicates and declarations, per-input source and teacher normalization keys, the finite mutation menus, per-draw model or mutation outputs, and recorded verifier responses. The script checks the SHA-256 of each uncompressed input against its source receipt. It reconstructs the per-input draw order, typed repeats, discovery and hit counts from proposal-level evidence and compares them to the original reported counts. A cached surface-form verdict can explain a repeat. A discovery requires a new normalized output, determinate unequal CanDis forms with no matching command rule, Rewarder score 1, and nonvacuous SAT4J checks at scopes 3, 4 and 5. The replay checks the archived solver responses. Re-executing the native verifier with frozen v3.6 is a different experiment.

The historical ACGN checkout was commit `9551f35d0f011ef1ac2c6382eaf32574d1322ff8`. Its checkout directory was named `v33-release`. The historical base was `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The source run and relative path, byte length and SHA-256 of every original file appear in [the historical manifest](../evidence/historical/manifest.json). The artifact retains the original bytes in lossless gzip files.

## Matched post-training at eight draws

The two RLVR arms used 706 updates on the same training inputs with eight proposals per update. The post-SFT arm started from the 256-update SFT adapter. The held-out schedule covers 303 Alloy4Fun and 346 synthetic inputs, each with eight draws, using sampling seed 7493. Repeats have the number of well-typed draws as their denominator. Hit inputs have at least one verified discovery.

| Method | Typed / 5,192 | Typed repeats | Repeat rate | Distinct rewrites | Hit inputs / 649 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untuned | 2,467 | 783 | 31.74% | 47 | 45 |
| Direct RLVR | 3,594 | 1,299 | 36.14% | 56 | 49 |
| SFT + RLVR | 4,146 | 2,698 | 65.07% | 4 | 4 |
| Uniform mutation | 5,192 | 1,907 | 36.73% | 140 | 129 |

One further SFT candidate passed the semantic checks but had unresolved CanDis membership. The reported 4 is the confirmed count. The earlier SFT + 64 RLVR update control found 2. The replay also covers the direct adapter's weight-edit, full-rank control, and feedback-selected ablation arms.

## Fresh v3.6 check of the eight-draw discoveries

The [v3.6 recheck](../evidence/v3.6/matched-positives.json) contains the native scope-three verifier response, two larger-scope checks, and freshly normalized source, candidate and teacher keys for every historically credited candidate in the four matched arms. The 247 arm-specific observations correspond to 221 unique pairs of input and candidate text. Every one passed under frozen v3.6, retaining 56 direct, 4 post-SFT, 47 untuned and 140 uniform discoveries among those candidates.

With Java installed, reproduce this check on CPU.

```sh
python3 scripts/evidence_recheck.py --output build/matched-positives.json
```

The program reads the masked contexts and full teacher dataset, checks their hashes, builds the pinned v3.6 workers, and runs all three SAT scopes plus Rewarder and CanDis. Only the previously credited candidates entered this recheck. Other historical proposals, including the previously unresolved SFT candidate, can change status in a full v3.6 re-evaluation.

## Reusing verified model proposals at 32 slots

The exclusion experiment counted previously found rewrites independently within each input and run. At 32 allocated slots per input the direct model found 157 discoveries on 112 inputs, and uniform mutation using the full menu found 244 on 196. The uniform arm used 20,704 of 20,768 available slots because two inputs had empty menus. The direct model used all 20,768.

The BM25 pivot ablation gave both arms the same initial mutation and model proposals. Continuing symbolic mutation from an eligible model proposal found 571 discoveries on 253 inputs. Continuing from the input found 357 on the same 253 inputs. Each arm made 20,720 actual draws. The earlier hybrid without retrieved examples found 394 versus 275 in its own source-only control. The 64-input fresh retrieval-assisted pilot found 64 discoveries from its parent and 58 after the additional RLVR updates. Use the separate arm names printed by the replay when reproducing these comparisons.

## Retrieval at 32 actual draws

The final retrieval comparison used the same frozen direct-RLVR parent, the same 649 predicates, and 20,768 actual draws per arm. On the two empty original menus the evaluation replaced the entire hybrid trajectory with 32 open-model draws. This explains why the BM25 typed and repeat counts differ from the ablation above even though the number of discoveries is unchanged.

| Retrieval policy | Typed / 20,768 | Typed repeats | Distinct rewrites | Outside original mutation menu | Hit inputs / 649 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source-first BM25 | 19,277 | 9,783 | 571 | 358 | 253 |
| Yield from the example's own pivot | 19,347 | 9,886 | 504 | 289 | 243 |
| Yield when shown on other training inputs | 19,219 | 9,907 | 527 | 309 | 238 |

Each of 887 examples received four training trials on other inputs. The included trial ledger contains the normalized children credited in each trial. The replay finds 1,007 distinct-per-trial child credits over 3,548 trials, 3,083 trials without a usable pivot, and 527 examples with zero credit. The original changed-fragment comparison also has its own matched pair of archived trajectories (`retrieval/original-bm25` and `retrieval/changed-fragment`). Its BM25 reference scored 559 on that run.

A counted discovery identifies an input and a normalized output. The counts concern these specific draws and finite scopes. The fresh four-arm experiment trained both 706-update paths on frozen v3.6 and recorded a new held-out evaluation at one seed. [Full v3.6 run](../evidence/v3.6/matched-706/README.md)

## Exact historical adapter weights

[The adapter index](../evidence/adapter-index.json) records the run-relative locations, byte sizes and SHA-256 digests of the LoRA config and weights for eight historical adapters. Point the following check at the retained experiment archive or a copy supplied by its custodian. The public Qwen model revision identifies the common base. The adapter index records historical private archive locations relative to an archive root and supplies no public download URL.

```sh
python3 scripts/evidence_adapter.py /path/to/experiment-archive direct706
```

The check prints the verified adapter directory for use with a generation command.

## Reconstruct the feedback-selected LoRA edit

The optional [mask and training evidence](../evidence/feedback-ablation/provenance.json) records the selection protocol, 61 scored orientations, 19 chosen vectors, original code hashes, and the independent mask audit. Run the first command with standard Python to recover the mask from the archived fitting scores. To materialize the adapter on CPU, use the PyTorch and safetensors versions in the project’s dependency list and supply the exact direct-RLVR adapter.

```sh
python3 scripts/rebuild_feedback_adapter.py
parent=$(python3 scripts/evidence_adapter.py /path/to/experiment-archive direct706)
python3 scripts/rebuild_feedback_adapter.py --parent "$parent" --output build/rebuilt-feedback-adapter
```

Training-only verifier feedback separated untyped outputs, ordinary typed outputs, and first verified novel rewrites. Of 706 training predicates, 573 were available for fitting and 133 were reserved. None of the initial 2,048 singular axes passed selection. The follow-up searched rotations within each rank-16 update span. A direction needed positive untyped sensitivity and a positive contrast with ordinary typed outputs on both fit partitions. Its positive novelty signals were capped at 25% of the corresponding invalidity signals on the full fitting set. The 19 selected directions occupy 16 projections and account for 0.338% of squared update energy.

The reconstruction computes each targeted update’s left singular basis from the parent A and B, applies the archived rotations, and projects their span out of B in double precision before storing it in the original precision. The parent hash and both output file hashes are checked. On the recorded stack the output weights matched the historical adapter byte for byte (`646ec20e5cab3561cb7f205950b87e89e590371590388598e729c92dfbfb7c43`). Floating-point library differences that change the bytes cause the check to fail. The lightweight recipe begins from the recorded training sensitivities and candidate directions. Measuring those sensitivities from model completions would require the original fitting run.
