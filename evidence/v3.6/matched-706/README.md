# Frozen v3.6 matched 706-update experiment

This bundle preserves all 20,768 held-out draws, both 706-update RLVR trajectories, the 256-update SFT parent trajectory, and their verification records. The run used seed 7493, Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, ACGN v3.6 commit `444c4079f8b67f2d4940ed660662fef755d70487`, and artifact source commit `347e6604fe48621a99f03c521b2dd07a4214544f`. [Protocol](provenance/protocol.json) · [Four-arm results](comparison.json)

## Offline recount

Run this from the repository root with Python 3.9 or newer. It uses the standard library and prints JSON.

```sh
python3 evidence/v3.6/matched-706/recount.py
```

The recount verifies the archived bytes, reconstructs both training schedules, reward components, controller updates and model lineage, and compares the results with the original and independent receipts. For held-out evaluation, it reconstructs each arm's history from the eight ordered draws per input. The typed repeat rate is the number of well-typed draws with a previously seen normalized candidate for that input, divided by the number of well-typed draws. Each arm starts with empty histories.

A discovery counts once per `(input, normalized candidate)`. Its normalized key must differ from the input and every teacher answer. The scope-3 verifier must report different CanDis forms, an empty rule-match list, and ACGN Rewarder score 1. At scopes 3, 4 and 5, SAT4J must find both truth values possible and no counterexample to equivalence in the declared context. These are bounded results. Training uses the scope-3 result. The two larger scopes apply to held-out discoveries.

The source and teacher digest registry already in this repository reproduced the fresh v3.6 normalization of all 649 held-out sources and 693 distinct teacher pairs. The same check covered the 706 training sources and 725 distinct teacher pairs. The recount verifies the ordered digests for both registries. [Reference check](independent/references.json) · [Shared inputs](../../../replication/inputs.json)

## Evidence files

- `scored/<arm>/draws.jsonl.gz` holds every raw proposed predicate, result of typing and scope-3 verification, normalized candidate key, typed repeat flag, and any larger-scope checks. `discoveries.jsonl.gz` records the first credited surface for each distinct pair. `summary.json` binds the uncompressed bytes of both ledgers.
- `generated/<arm>/candidates.jsonl.gz` holds the three neural arms' sampled token IDs, rendered predicates and per-input seeds. Uniform mutation uses the frozen mutation grammar and schedule seed. The independent audit regenerated its proposals.
- `training/<stage>/training.jsonl.gz` holds the SFT example IDs or RLVR trajectories in update order. For RLVR these include all eight samples per update, verifier results, reward components, adaptive repeat scales, baselines, return-to-go, log probabilities, policy loss and gradient norm. The stage reports and adapter configurations identify the model and parent by SHA-256. The independent audit hashed the actual saved adapter weights and reconstructed the text from the sampled token IDs.
- `independent/` contains the full-draw scope-3 replay receipts, training audit, reference audit and paired input-bootstrap results. The bootstrap resampled all eight draws and all arms together at the input level. Its intervals describe sensitivity to the mix of predicates in this one training and decoding seed. [Paired contrasts](independent/paired-bootstrap.json)
- `native-confirm/<arm>/verdicts.jsonl.gz` contains the independent native verifier records for the credited surfaces, other accepted surfaces without affirmative canonical equality, and CanDis exceptions. The receipts distinguish credited pairs from any remaining uncertainty. The offline recount checks that these cases cover the expected draws and reproduce the same discovery set.
- `auditors/` contains the original programs that generated the independent receipts. `SHA256SUMS` covers the files in this bundle. Every `.jsonl.gz` here is a lossless gzip stream with a zero modification time. Absolute paths inside the original reports describe the training workstation. The recount resolves data from its repository.

## Fresh JVM replay

To run CanDis, the ACGN Rewarder and SAT4J again on the native confirmation set, use the recorded artifact revision, Linux, Git, Python 3.12 and the verifier toolchain recorded in the build receipt (`javac 17.0.21.1`). The following commands use a fresh directory and expand the solver inputs from the archive. The initial dependency fetch can also take a local ACGN checkout containing the v3.6 tag. [Build receipt](provenance/verifier-build.json)

```sh
bundle="$PWD/evidence/v3.6/matched-706"
scratch=$(mktemp -d)
python3 "$bundle/recount.py" --materialize-native-work "$scratch/work" > "$scratch/recount.json"
git clone --quiet --local --no-checkout . "$scratch/source"
git -C "$scratch/source" checkout --quiet --detach "$(cat "$bundle/provenance/artifact-commit.txt")"
"$scratch/source/scripts/acgn_fetch.sh"
"$scratch/source/scripts/verifier_build.sh"
for arm in untuned direct sft_rlvr uniform; do
  python3 "$bundle/auditors/native_confirm.py" --artifact "$scratch/source" \
    --work "$scratch/work" --arm "$arm" --output "$scratch/confirmed/$arm"
done
```

The native replay checks the newly computed discovery decisions against the archived per-draw outcomes. Its output directories retain fresh receipts and verdicts. To reproduce the paired bootstrap with NumPy installed, run `python3 "$bundle/auditors/paired_inputs.py" --work "$scratch/work" --output "$scratch/paired-bootstrap.json"` and compare it with the bundled receipt. For a new GPU training and generation run, follow the four-arm recipe. [Training instructions](../../../docs/replication.md)
