# CPU-first search with a fixed neural budget

Each run starts by giving all 649 held-out predicates 32 slots of uniform multi-hop mutation without replacement. Only inputs with zero verified discoveries qualify for neural continuation. A discovery is a distinct normalized nonteacher equivalence outside frozen CanDis, accepted by Rewarder and checked against the original input at Alloy scopes 3, 4 and 5.

The CPU screen reached 208 inputs. The remaining 441 share 5,192 neural probes. Every residual gets eleven probes. An additional 341 get one more, chosen by a deterministic hash of the input key and the registered seed. The allocation reads only the CPU outcomes and the input keys. All three arms use the same ordered inputs, allocation, per-input neural random streams, training-only BM25 examples, sampling temperature and decoder horizon. The original predicate, declarations and examples remain visible when a later model prompt includes a previously verified pivot.

Each neural probe receives three mutation slots. For the first ten probes, two neural proposals precede six mutation slots, preserving the published eight-probe schedule. The eleventh probe precedes three mutations, as does the twelfth when allocated. Each arm therefore spends 20,768 continuation slots after 20,768 CPU slots. Subsequent candidates are always checked against the original predicate. The continuation restores the CPU verifier's exact spelling cache and normalized output history, and resumes with all evaluated keys removed from the mutation pool. An exhausted slot submits no dummy candidate.

## Completion masks and matched arms

The decoder masks a complete sampled token body by suppressing all terminal EOS identifiers immediately after its last body token. Longer sequences through the same prefix remain available. At the final decoding position, the token that would reproduce a previously capped body is suppressed. The empty body, malformed predicates, repeated source expressions, canonical matches and counterexamples all enter the same per-input history once sampled. Distinct tokenizations and distinct expressions with the same normalized key can still consume neural draws.

* **residual-rloo-discoveries** uses the published RLOO+KL adapter and the earlier mask for verified discoveries and their observed spellings and tokenizations.
* **residual-rloo-all** uses the same adapter and adds every prior neural token body to that mask.
* **residual-escape-all** uses the matched RLOO+KL adapter trained with zero correctness reward on CanDis-recognized equivalents and the all-sampled mask.

The second comparison changes the training objective. The first comparison isolates the masking change. Both masks retain the earlier blocking of verified mutation spellings. Each reported neural slot represents one actual Qwen draw. Online wall time includes input validation, model load, decoding, JVM setup, warm-state restoration, mutation and native verification. The end-to-end total also charges one complete CPU screen. CUDA stream time measures model loading and batched inference; the reserved interval additionally includes waiting for the verifier. Training and independent replay are outside the search clocks. The fresh CPU screen overlapped training and validation on the workstation. The earlier isolated CPU measurement is available separately. [Exclusive symbolic timing](../frontier/exclusive/symbolic-multi/summary.json)

At 5,192 neural probes each, the published RLOO adapter with discovery-only masking found 325 additional rewrites on 57 residual inputs. Masking all previously sampled token bodies with that adapter found 337 on 59 inputs and reduced exact token-body repeats from 1,637 to zero. The escape-trained adapter with the same mask found 422 on 65 inputs. Inclusive continuation wall times were 39.0, 47.1 and 48.4 minutes, respectively. Together with the CPU stage, the escape-trained arm found 1,487 rewrites on 273 of 649 inputs. [Discovery-only RLOO](residual-rloo-discoveries/summary.json) · [All-sampled RLOO](residual-rloo-all/summary.json) · [Escape-trained RLOO](residual-escape-all/summary.json)

## Reproduce

Build frozen v3.6 and activate the pinned GPU environment from the [replication guide](../../../docs/replication.md). Set `BASE` to the registered local Qwen snapshot. Use a fresh writable working directory.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
WORK="$PWD/runs/escape-residual"
RLOO_ADAPTER="$PWD/replication/adapters/rloo/adapter"
ESCAPE_ADAPTER="$PWD/replication/adapters/escape-rloo/adapter"
python scripts/frontier_search.py --work "$WORK/inputs" --arm symbolic-multi --output "$WORK/cpu-screen"
python scripts/residual_search.py --work "$WORK/inputs" --screen "$WORK/cpu-screen"
for arm in residual-rloo-discoveries residual-rloo-all residual-escape-all; do
    adapter="$RLOO_ADAPTER"
    policy=all-sampled
    if [ "$arm" = residual-rloo-discoveries ]; then policy=discoveries; fi
    if [ "$arm" = residual-escape-all ]; then adapter="$ESCAPE_ADAPTER"; fi
    python scripts/frontier_model.py --work "$WORK/inputs" --base "$BASE" --adapter "$adapter" \
        --condition frontier --residual-screen "$WORK/cpu-screen" --exclusion "$policy" --output "$WORK/$arm"
    python scripts/residual_feedback_audit.py --screen "$WORK/cpu-screen" --arm "$WORK/$arm" \
        --tokenizer "$BASE" --output "$WORK/$arm/prompt-audit.json"
done
```

Each arm records every continuation slot in `draws.jsonl.gz`. Ordinals start at 33 for each input. Each neural record includes its sampled tokens, termination status, seed, prompt hash, shown training examples, verified parent, exclusion receipt, and measured decoder batch. The costing clocks in a residual ledger start in the continuation stage. The accompanying `summary.json` also reports the CPU contribution and the combined endpoint. The complete `allocation.json` and both stages' protocol hashes identify the handoff. The prompt auditor reconstructs every mask and prompt from earlier evidence and checks device batch charges. The [historical frontier study](../frontier/README.md) uses the explicit `--exclusion discoveries` setting. This directory includes a compressed copy of its byte-identical prior model runner under `sources/`.
