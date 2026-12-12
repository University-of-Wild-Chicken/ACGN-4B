# Auditing escapes and learning on CPU misses

The comparison starts at ACGN-4B `42b9061`. It uses [CanDis v3.7](../deps/acgn-v3.7.json) at `f80b6012ba8082c8ec1c8f826276e78a35e8d434`, pipeline `canonical-alloy-pipeline-v45-projected-support`, and [Qwen3.5-4B](../replication/qwen3.5-4b.json) at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The earlier v3.6 evidence and both original v3.7 studies are inputs.

## Evidence map

The [study overview](../evidence/v3.7/next-round/) includes a figure, paired intervals and per-input coverage across both experiments.

| Question | Artifact |
|---|---|
| Which exact spellings survive joint adjudication? | [Replayed union](../evidence/v3.7/next-native-audit/) |
| What survives logical and artifact checks? | [Law catalog](../evidence/v3.7/escape-families/), [Lean proofs](../proofs/EscapeLawsV37.lean), [native controls](../evidence/v3.7/escape-laws-lean/) |
| Is the data split clean? | [Embargo](../evidence/v3.7/next-embargo/) |
| What does the decoder achieve without adapters? | [Untuned control](../evidence/v3.7/untuned-residual/) |
| Which training inputs resisted the CPU search? | [Screen](../evidence/v3.7/hard-screen/) |
| Which training targets were shown? | [Raw offline proposals](../evidence/v3.7/hard-proposals/), [filtered expert set](../evidence/v3.7/hard-experts/) |
| What changed after retraining? | [Six-seed comparison](../evidence/v3.7/hard-residual/), [training audit](../evidence/v3.7/hard-residual/training-audit/) |
| Does the ranking survive additional exclusions or common resource caps? | [Exploratory analysis](../evidence/v3.7/hard-sensitivity/) |
| Can a verifier tag help the base model recover? | [Diagnostic design](v37-diagnostic.md), [paired results](../evidence/v3.7/diagnostic-feedback/) |

## Units and safeguards

A problem includes its declarations. The split gate checks families, groups, contextual alpha keys and pairs of alpha-normalized declaration text and solver-normalized endpoint hashes. It covers sources, teachers and the frozen bank. Bare formulas can recur with different field types and multiplicities. The embargo table reports those coincidences explicitly. The new RLVR schedule and expert sources also exclude bare test-source matches. The 733-entry evaluation bank is identical across all policies. Retrieval excludes the query key, problem group and identical source shape. No test solution or induced test template enters a training prompt.

One discovery is an input and normalized candidate. An input is reached once if any pair survives. Direct means the model earned the first promotion in that run. Each original human and its synthetic variants form one cluster. Confidence intervals resample eligible parents with all assigned variants, policies and seeds together. They describe a fixed set of weights and search seeds. Report the untouched 7497–7499 block first. The earlier seeds give a paired replication against historical runs. Means over all six are descriptive.

The initial CPU cohort excludes the 240 inputs solved without the model. The 409 remaining inputs receive the same 12 or 13 draws each, in the same order, with 15,576 mutation slots. An exhausted mutation slot is charged. All previous model token bodies are blocked. Other strings can still produce a previously evaluated normalized key. This is why the typed repeat rate can be substantial.

Every credited held-out spelling is replayed against the original predicate. SAT4J checks scopes 3–5 and counterexample probes at 8/3, 8/4 and 16/4 on either endpoint with cardinality. A failing spelling vetoes the normalized pair. Unresolved claims receive no credit. The Z3 filter then checks the first credited spelling in each run. The filtered count is a count of rewrites. A proof under the encoded assumptions covers its stated fragment. Only the selected Lean statements have kernel proofs.

The extra sensitivity analysis was designed after observing double equivalences of the form `Q iff (Q iff P)`. It removes whole-endpoint wrappers and purely Boolean identities under identical outer binder prefixes. It counts direct human hits separately, so expanding one pivot into a long chain cannot by itself drive that endpoint. Its common-cost curves stop at the smallest observed budget across the twelve runs on untouched seeds. The recorded search wall and GPU costs include startup. Training, candidate harvesting, the shared CPU pass and adjudication are charged separately.

## Weight updates

The common schedule consists of 353 human and 353 synthetic training-only CPU misses. Each appears once. Arm A starts from a zero-contribution rank-16 adapter over the NF4 base. Arm B starts identically and takes one regularized supervised pass over two to four verified rewrites per selected hard input. Some prompts condition on a previous CanDis collapse. The bank was built primarily by symbolic exploration. Untuned Qwen supplied a separate multi-seed pool. This is hybrid expert iteration, with limited model self-training. The optimizer resets before RLVR.

Each of the 706 RLVR steps draws eight masked completions from the BM25 prompt. The solver gives 0.1 for typing. Malformed or unresolved completions receive a fixed negative score. An eligible normalized key receives one shared quality award of 0.25 for a proved artifact, 2 for a proved nontrivial rewrite, or 3 for a nontrivial proof without declaration premises. A failed cardinality check vetoes the whole key. Equal-tier aliases share the award. The controller adapts the penalty for repeated typed keys, symmetrically within a group. The trainer clips positive leave-one-out advantages on every ineligible draw. It computes a forward KL penalty against the adapter-disabled base using the same legal token support. This caps the policy-gradient advantage. It does not guarantee that the next model will assign less probability to every rejected sequence.

The [plan](../evidence/v3.7/hard-residual/design.json) gives exact optimizer settings, recipes, versions and hashes. Each arm records prompts, masks, token paths, group scores, raw and capped advantages, resource curves, and final adapter bytes. The comparison isolates the effect of adding the supervised stage to this recipe. It does not separate the contributions of each reward change or each kind of demonstration.

## Recheck the artifact

Use the [GPU environment](replication.md), Python 3.12, the packages in `requirements-gpu.txt`, Z3 Python bindings `z3-solver==4.15.4.0`, JDK 17 and Lean 4.36.0. The model snapshot is not part of the repository. Follow the [v3.7 setup](v37-replication.md) to prepare both native releases. Run from the repository root.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s scripts/tests -p 'test_v37*.py'
python -m unittest discover -s rl/tests -p 'test_v37*.py'
python scripts/v37_next_native.py
python scripts/v37_embargo.py
python scripts/v37_laws.py --replay
python scripts/v37_escape_lean.py --check-lean
for name in untuned-residual hard-residual diagnostic-feedback; do
  python scripts/v37_next_compare.py "$PWD/evidence/v3.7/$name"
done
python scripts/v37_robustness.py
python scripts/v37_next_overview.py
```

With a local `BASE` snapshot, `bash scripts/v37_next_round.sh "$BASE"` verifies sealed studies and executes missing stages in order. It uses a clean `build/v3.7-next` workspace for native intermediates and separate per-arm ledgers. To repeat the figure, use Matplotlib 3.10.9 and `python scripts/v37_next_figure.py build/figure`.

## Fresh execution

Use a separate checkout for fresh output. Keep the two original v3.7 directories and the whole v3.6 tree intact. In that checkout, retain the supplied phase-one and embargo receipts and the untuned design. Set aside the other new results and generated files from the untuned folder. The four studies above can also be regenerated into empty destinations with `v37_next_native.py --native`, `v37_laws.py`, `v37_escape_lean.py --new evidence/v3.7/escape-laws-lean` and `v37_embargo.py --native`. New timings and build receipts change hashes. If regenerating the embargo, bind the new receipt before any draws by replacing the untuned design’s `search` object with `v37_next_search.search_settings()` and recording a fresh registration time. Never use an old policy registry with a new design.

Run the ordered runner, then `python scripts/v37_robustness.py --publish` in an empty sensitivity directory. To assemble a separate overview after replication, render the figure into the new next-round directory, add a README reporting the new run, and run `python scripts/v37_next_overview.py --publish` once. This last step builds the per-human table, pins the upstream receipts and seals the overview. On a different machine the runtime identity checks can reject changed libraries or GPU hardware. Match the pinned stack for a direct replication. Register and report a separate experiment for a changed stack.

### One interrupted search

The first Arm B search on 7499 encountered a CanDis exception followed by a typed higher-order SAT translation failure. The direct verifier already recognizes this exact SAT error as unsupported. The semantic fallback did not. The [wrapper](../scripts/v37_higher_order_recovery.py) checks the exact original ASTs, exception, scope and absence of SAT results before using the same unsupported status. It never turns a timeout into a solver result. The search charged the slot and gave no discovery credit. The [incident](../evidence/v3.7/hard-residual/recovery/) records the original error, failed prefix digest, deletion ledger, wrapper hash and exact matched rerun.

For this same failure in a fresh execution, wait until all failed workers have exited. Run `python scripts/v37_higher_order_recovery.py register` to pin the original failed prefix and diagnose the exact exception. After verifying the digests, remove only the listed failed work files, then run `python scripts/v37_higher_order_recovery.py run --base "$BASE"`. Resume the ordered runner after the prefix comparison passes. Other solver failures remain fatal. The 23 other completed runs are never spliced or regenerated by this recovery.
