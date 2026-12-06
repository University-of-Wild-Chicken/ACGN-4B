# Frontier search evidence on frozen CanDis v3.6

The 649 held-out inputs comprise 303 predicates from human Alloy4Fun specifications and 346 generated predicates. All discoveries are normalized nonteacher rewrites outside frozen CanDis v3.6 with nonvacuous bounded SAT agreement at scopes 3, 4 and 5 and Rewarder acceptance at scope 3. A pivot outside the full original menu additionally requires absence from all one-step mutation candidates after normalization.

[Search performance and resource table](results.md) · [Measured resource curves](cost-curves.pdf) · [Full curve data](cost-comparison.json) · [Positive and unresolved surface replay](discovery-proof.jsonl.gz) · [Paired prompt replay](feedback-audit.json) · [Matched RLOO+KL direct generation](symmetric/paired-direct.json).

Run `sha256sum -c SHA256SUMS` from this directory to verify the archived evidence.

## Human pivot diagnosis

[Human-input analysis](../../../docs/human-pivots.md) · [Gate counts](pivot-attrition.json) · [Input-level counts](pivot-inputs.jsonl.gz) · [Guard probe totals](guard-probe.json) · [Guard probe native ledger](guard-probe.jsonl.gz).

From the repository root, the first command rechecks archived native evidence, the exact direct checkpoint's 8- and 32-draw sample identities and the 55 historical pivots. The second runs the controlled removal of the generated guard on fresh frozen verifier workers. Build the verifier following the repository setup before running the second command.

```sh
python3 scripts/pivot_attrition.py --output /tmp/pivot-attrition.json --by-input /tmp/pivot-inputs.jsonl.gz
PYTHONPATH=. python3 scripts/pivot_guard_probe.py --ledger /tmp/guard-probe.jsonl --summary /tmp/guard-probe.json
```

## Matched search policies

The single-hop and multi-hop policies sample uniformly over distinct normalized keys in the union of their available mutation menus. All previously scored keys leave the pool, including input copies, teachers, counterexamples, CanDis matches and earlier model outputs. For an untyped proposal the fallback identity is the stripped surface text. A multi-hop parent must pass the original-relative discovery checks. An exhausted menu consumes a slot and submits no dummy proposal. The root-prompt and frontier-prompt BM25 hybrids use the same rules. Neural slots are 1, 2, 9, 10, 17, 18, 25 and 26. The first neural pair shares one original 706-update adapter. The integrated search uses the new symmetric 706-update adapter with the frontier prompt. All arms start with empty per-input search histories.

The decoder's block list covers previously discovered answer spellings and their known tokenizations. It can still spend a charged neural draw on a normalized alias. Each ensuing mutation pool excludes all previously evaluated keys.

Run from the repository root after building frozen v3.6. Choose a writable `WORK` and fresh arm output directories. The symbolic commands require Python 3.10 or newer, PyTorch and the JVM. CPU-only PyTorch suffices. The measured search checks the verifier and normalizer build receipts, which include the exact compiler version `javac 17.0.21.1`. Reading the archived ledgers requires no compiler. [Environment and build instructions](../../../docs/replication.md) · [Recorded verifier build](../matched-706/provenance/verifier-build.json)

The BM25 commands also use the pinned Qwen base and trained adapter in the GPU environment. Set `DIRECT_ADAPTER` to `$PWD/replication/adapters/ordered/adapter` and `RLOO_ADAPTER` to `$PWD/replication/adapters/rloo/adapter` to replay the released checkpoint bytes.

```sh
export PYTHONPATH="$PWD"
for arm in symbolic-single symbolic-multi; do
  python scripts/frontier_search.py --work "$WORK/inputs" --arm "$arm" --output "$WORK/$arm"
done
for condition in open frontier; do
  python scripts/frontier_model.py --work "$WORK/inputs" --base "$BASE" --adapter "$DIRECT_ADAPTER" \
    --condition "$condition" --exclusion discoveries --output "$WORK/bm25-$condition"
done
python scripts/frontier_model.py --work "$WORK/inputs" --base "$BASE" --adapter "$RLOO_ADAPTER" \
  --condition frontier --exclusion discoveries --output "$WORK/bm25-frontier-rloo"
```

[Matched feedback and bank construction](../../../docs/hybrid.md) · [Group-credit trainer and direct model evaluation](../../../docs/symmetric-rlvr.md).

## Resource accounting

The solver meter counts entries into the SAT4J backend during search, including normalization, retries and model-to-mutation transitions. It also records Alloy commands and the subsets invoked by Rewarder. Some trivial Alloy commands require zero SAT4J calls. Wall time uses the local host's monotonic clock. The inclusive clock also includes input checks, model loading, meter calibration and worker startup. The search-only clock starts just before processing the inputs. Each arm starts a new process and new verifier workers. Filesystem page-cache state can carry across runs. The last completed slot is the online endpoint. Independent replay and offline training are outside these clocks.

GPU seconds are stream-event elapsed time across synchronized decoder batches, with separate load-time and search-only totals. They measure elapsed GPU allocation during these sections. Each generation batch is charged in full before the first result from that batch is available. Prefix tables apportion batch work across member predicates. Each single-resource curve uses equal caps across arms and counts discoveries completed by the cap, in actual execution order. CPU-only arms reach their endpoint at zero GPU seconds and still consume wall time and SAT calls.

The additional reserved-GPU axis charges the full elapsed interval from CUDA initialization to each completed result, including waits while the solver runs. It therefore answers how long a dedicated GPU is occupied when that model is the only job on it.

The symbolic policies were first run while RLVR training was active. Both are repeated serially after the neural benchmarks. Primary wall comparisons use the exclusive measurements. The timing-replay check compares the complete per-slot candidate, parent, normalized result and SAT counters between the two symbolic executions.

To reproduce the cost curves from the five completed ledgers, set `E` to this evidence directory. The second command reads an independent native ledger covering every credited surface and every unresolved borderline candidate, verifies credited outcomes and computes paired differences. Adding `--native` regenerates that ledger in fresh v3.6 JVMs. Its verification time is outside all reported search budgets.

```bash
E="$PWD/evidence/v3.6/frontier"
arms=("$E/exclusive/symbolic-single" "$E/exclusive/symbolic-multi" "$E/bm25-open" "$E/bm25-frontier" "$E/bm25-frontier-rloo")
PYTHONPATH=. python scripts/frontier_costs.py "${arms[@]}" --output /tmp/frontier-costs.json --figure /tmp/frontier-costs
PYTHONPATH=. python scripts/frontier_discoveries.py "${arms[@]}" --proof "$E/discovery-proof.jsonl.gz" --summary /tmp/frontier-discoveries.json
python paper/render_frontier.py /tmp/frontier-costs.json /tmp/frontier-table.tex \
    --replay /tmp/frontier-discoveries.json --markdown /tmp/frontier-results.md
```

Install Matplotlib in the plotting environment for `--figure`. The cost report can also be regenerated without the figure.
