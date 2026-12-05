# Frozen ACGN verifier

Run the CPU path from the repository root on Linux with Git, Bash, Python 3 and JDK 17.

```sh
scripts/acgn_fetch.sh
scripts/verifier_smoke.sh
```

The first command checks out the annotated upstream tag recorded in [the dependency lock](../deps/acgn.json). It materializes the Java sources, parser overlay, runtime JARs, classified Alloy inputs and the historical input index used by the data exporter. For offline setup, pass a local Git repository that contains the release tag as the sole argument to `scripts/acgn_fetch.sh`. The command reads committed objects, so local working-tree edits do not enter the dependency.

| Build input or output | Identity or location |
|---|---|
| Upstream | [ACGN v3.6](https://github.com/AlexandervonWu/ACGN/releases/tag/v3.6) |
| Annotated tag object | `5628736dd5ee5b990e9b881acfc5bd6c07e9edb5` |
| Release commit | `444c4079f8b67f2d4940ed660662fef755d70487` |
| Dependency checkout | `.deps/acgn-v3.6` |
| Strict worker | `build/verifier/classes` |
| SAT and Rewarder fallback | `build/semantic/classes` |
| Normalizer | `build/normalizer` |
| Normalizer provider for hybrid commands | `rl/equality_explorer/normalizer_runtime.py` |
| Fresh build receipt | `build/verifier/build.json` |

`scripts/verifier_build.sh` checks the pinned source checkout and every runtime JAR against the release's SHA-256 inventory. It compiles the release parser overlay first, then ACGN and the experiment adapter. Its receipt records the compiler version, SHA-256 hashes of artifact build inputs, and hashes covering all compiled worker classes. The build command checks the receipts again when reused. The original Qwen experiments recorded ACGN commit `9551f35d0f011ef1ac2c6382eaf32574d1322ff8`. Their archived results retain that identity. A clean public-tag fetch and an offline fetch produced identical JDK 17 build receipts on the reference machine. [Fresh smoke result](../evidence/v3.6/verifier-smoke.json)

The smoke test uses the real CanDis pipeline, Pardinus/Kodkod with SAT4J, and ACGN Rewarder. Its 25 scope-three cases include a structural match, a bounded-equivalent pair with distinct canonical forms, a counterexample, an inconsistent context, alpha-renaming, malformed input and unsupported higher-order quantification. For `no F0` and `no V0: S0 | some V0.F0` in `sig S0 { F0: set S0 }`, CanDis produces distinct canonical forms, SAT4J finds no disagreement at scopes 3, 4 or 5, and Rewarder returns 1 at scope 3. The test also checks rejection of an inequivalent pair at each scope, normalization of redundant conjunctions and carrier intersections, typed temporal repeat keys, the parser-terminal inventory and the three masked-name capacities.

A reported discovery requires a well-typed candidate, nonvacuous source polarity witnesses, bounded agreement, Rewarder acceptance and a determinate outside-CanDis verdict. It must also survive the experiment's input, teacher and repeat exclusions. The strict check uses scope 3, integer bitwidth 3 and maximum sequence length 3. The independent transfer worker checks scopes 4 and 5 with bitwidth 4 and maximum sequence length equal to the scope. If canonicalization fails, the separate semantic probe can supply bounded SAT and Rewarder evidence. It leaves CanDis membership unresolved. Fresh mutation-menu receipts identify options whose normalization could not discharge every obligation. Such inputs can still yield verified rewrites, but those rewrites receive no outside-menu credit and cannot become model-selected pivots. Untyped options retain their sampling slots. The combined normalizer retains unresolved obligations and temporal repeat keys so uncertain simplifications receive no novelty credit.
