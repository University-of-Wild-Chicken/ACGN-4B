# SFT-only and expanded symbolic controls

The [results](../evidence/v3.7/followup-controls/README.md) add exactly two search controls to the [hard-residual study](v37-next-round.md). All old policy runs are read-only. The task uses the same 409 CPU misses, base weights, CanDis v3.7 commit, v45 pipeline, 733 training-only BM25 examples, teacher exclusions and independent SAT4J replay. The three search seeds 7497–7499 had already been used for Arm B. They are matched follow-up seeds.

## Checking the existing evidence

Run from the repository root with the [same environment](v37-next-round.md) including Z3 4.15.4.0. The archived replay needs the frozen native build, Python dependencies and the pinned tokenizer. Point BASE to the local snapshot of Qwen3.5-4B. The GPU remains unused during the following checks.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
for study in expanded-control expanded-support expanded-forms sft-only followup-controls; do
  (cd "evidence/v3.7/$study" && sha256sum -c --quiet SHA256SUMS) || exit 1
done
python scripts/v37_sft_replica.py
python scripts/v37_sft_search.py audit --matched-replica --base "$BASE"
python scripts/v37_sft_audit.py
python scripts/v37_expanded_control.py --base "$BASE"
python scripts/v37_expanded_support.py --base "$BASE"
python scripts/v37_expanded_forms.py
python scripts/v37_expanded_forms.py --check-audit evidence/v3.7/sft-only/audit
python scripts/v37_control_novelty.py
python -m unittest discover -s scripts/tests
python -m unittest discover -s rl/tests
```

## Which weights were evaluated?

The original trainer wrote one rolling optimizer checkpoint. Its final tensors match the published Hard B adapter. The recorded digest from the supervised boundary cannot recover the intermediate weights. The [replica amendment](../evidence/v3.7/followup-controls/replica-amendment.json) records the decision to evaluate a same-recipe replay, after observing a difference in the first backward pass and before the new search.

The replay calls the original trainer on the first 2,732 batches with the original base, LoRA initializer, optimizer, prompts, target token IDs, demonstration order and batch sizes. A hook at the normal checkpoint boundary serializes the adapter and terminates before an RL step. An exact digest mismatch stops the exact path. The separate replica verifier requires every supervised record, the full supervised job count and zero RLVR steps. It checks the adapter against the optimizer checkpoint and publishes the [sealed replica](../evidence/v3.7/sft-only/training/sft-only/). The tensor digest hashes sorted parameter names, shapes, data types and bytes. The safetensors file digest also covers the container. No held-out result selected a replica.

The SFT-only and Hard B contrast measures two fixed adapters. It includes numerical training variation and any effect of 706 subsequent RLVR updates. A [subsequent study](../evidence/v3.7/sft-rlvr/) continued RLVR directly from the saved replica and reused its sealed searches for a matched comparison. See the [continuation guide](v37-sft-rlvr.md).

## Two meanings of symbolic coverage

The expanded generator retains its three successive seeded passes and early stopping. They share a history of tried proposals. The resulting CPU control has one outcome on each input and its own observed cost. It receives no Qwen completions, initial pivots or training-only input filters. All qualified hits are counted before selection of a demonstration set. [Actual search](../evidence/v3.7/expanded-control/) and [proposal membership](../evidence/v3.7/expanded-support/) have separate accounting.

A pass starts from a source expansion. A successful candidate creates a pending queue. The next success ends the pass. Queues are discarded at pass boundaries. A conservative membership check can therefore expand every typed, in-limit source proposal once, even if the verifier would have rejected it. The exclusion also includes the original full menu and all actually materialized candidates including the discarded queue after a second success. Unresolved simplifications keep their returned keys for exclusion only. This bound concerns the frozen generator at this stopping rule. A different generator or depth could express additional forms.

The [canonical-form check](../evidence/v3.7/expanded-forms/) is an exploratory sensitivity analysis. On the same input, a distinct normalized key may still share an output digest with a symbolic expression. The check removes such collisions and counts each remaining input and canonical digest once. It excludes every input with any unprepared symbolic candidate, even if that candidate was never scored. It uses neither solver decisions nor a different canonicalizer as a substitute for a missing digest.

## Fresh replication

Use a separate checkout retaining all prior evidence, the two follow-up plan files and the pinned v3.7 installation. Leave the four generated study directories absent at startup. Follow the original [environment and data instructions](v37-next-round.md) before generating anything. In particular, the split gate and offline receipts must validate. Fresh timings, adapter digests and execution manifests can differ.

```bash
python scripts/v37_expanded_control.py --native --base "$BASE" --jobs 2
python scripts/v37_expanded_support.py --native --base "$BASE"
sha256sum evidence/v3.7/{expanded-control,expanded-support}/SHA256SUMS
```

The canonical reader pins both measured control manifests. Recount the new ledgers before updating only the GEN and SUPPORT entries in the separate checkout to the newly measured digests. Retain the CPU and HARD pins. Leave the original archive and its replay sources intact.

```bash
python scripts/v37_expanded_forms.py --native
bash scripts/v37_followup.sh "$BASE"
```

The shell runner is for the replica protocol. On an unexpected exact match it stops at the boundary so the result can be registered under the exact protocol. A new replay that differs at the first forward pass or in the supplied examples fails the recorded replica verification. When the completed CPU controls and SFT-only study are sealed, write an updated results README under followup-controls and run `python scripts/v37_control_novelty.py --publish`. This writes the per-pair decisions, canonical sensitivity, paired intervals, resource curves, and the output manifest. It refuses to replace sealed evidence.
