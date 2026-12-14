# End-to-End CanDis v3.7 Retraining & Matched RLOO Evaluation

[← Documentation Index](README.md) · [v3.7 Training Details](v37-training.md) · [v3.7 Verifier & Transfer](v37-replication.md)

This end-to-end study tests whether retraining both RLOO policies from untuned `Qwen3.5-4B` directly against **CanDis v3.7** (`f80b6012`, after quotienting out the RexGen ABZ'18 relational-algebra catalog) changes residual search performance compared with transferring the v3.6-trained checkpoints.

The [registered protocol](../evidence/v3.7/trained-multiseed/design.json) binds the original 706-input training schedule, `Qwen3.5-4B` base snapshot, reward policies, frozen 409-input v3.7 CPU handoff (217 human), 733-example BM25 retrieval bank, three paired search seeds (`7494`–`7496`), and post-search adjudication rules. Compare directly with the [v3.7 fixed-adapter transfer study](../evidence/v3.7/full-menu-multiseed/results.md).

## Archived Outcomes at a Glance

* **Held-out three-seed search (`7494`–`7496`, 409 misses / 217 human):** Standard RLOO averaged **284.3** surviving rewrites (`30.3` human) vs. **291.3** (`30.7` human) for Escape RLOO—difference `+7.0` rewrites (`95% CI [-37.0, +50.7]`) and `+0.3` human inputs (`[-4.3, +5.3]`), with direct neural discoveries tying at **209 vs. 209** across the three seeds (mutation `644 vs. 665`) and pooled residual human coverage again reaching **66 / 217** (**152 / 303** with CPU). Zero verifier timeouts occurred across all six arms.
* **Cardinality wraparound refutations:** Larger-scope checks (`8/3`, `8/4`, `16/4`) refuted **all 147 / 147** explicit cardinality spellings (**123** normalized pairs; zero cleared, zero inconclusive).
* **v3.7-trained vs. v3.6-trained on identical v3.7 search:** No significant shift for either policy (`+5.0` pairs, `[-24.7, +35.3]` for Standard; `+18.3` pairs, `[-12.3, +50.7]` for Escape). Fixed-completion rescoring explains why: upgrading the canonicalizer from v3.6 to v3.7 altered only **1 of 5,648** Standard-RLOO rewards and **5 of 5,648** Escape-RLOO rewards.

## 1. Reproduce the Two Training Runs

From the repository root in the CUDA environment, set `BASE` to the local `Qwen/Qwen3.5-4B` directory matching [replication/qwen3.5-4b.json](../replication/qwen3.5-4b.json), and set `WORK` and `STUDY` to fresh scratch and output paths:

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=7493
bash scripts/acgn_fetch.sh --v3.7
bash scripts/verifier_build_v37.sh
mkdir -p "$WORK" "$STUDY/training"
cp evidence/v3.7/trained-multiseed/design.json "$STUDY/"
cp evidence/v3.7/trained-multiseed/training/registration.json "$STUDY/training/"
python scripts/v37_train.py rloo-all --base "$BASE" --work "$WORK/train" --study "$STUDY"
python scripts/v37_train.py escape-all --base "$BASE" --work "$WORK/train" --study "$STUDY"
python scripts/v37_training_receipts.py --study "$STUDY" --write
```

See [v37-training.md](v37-training.md) for `--resume` / `--seal-only` checkpoint recovery, reward definitions, and initialization receipts.

## 2. Replay the Residual Search

The search runner inherits the sealed 409-input v3.7 CPU handoff and 733-example training-only BM25 bank from `evidence/v3.7/full-menu-multiseed/`, verifies both training receipts and adapter digests before generation, and runs all six matched arms (`7494`–`7496`):

```bash
python scripts/v37_trained_search.py series --base "$BASE" --study "$STUDY" --work "$WORK/search"
```

Each arm allocates 5,192 neural draws and 15,576 mutation slots with all-sampled token blocking and frontier pivot feedback. SAT or canonicalization timeouts cannot earn positive credit; after two typed timeouts, the fail-closed guard permits a negative verdict only with a concrete SAT4J counterexample for the exact original endpoints.

## 3. Audit Rewards, Cardinality Checks & Paired Counts

Run the full native audit, fixed-completion v3.6 reward rescoring, paired statistics, budget prefixes, resource curves, and Markdown report generator:

```bash
python scripts/v37_fixed_training_feedback.py --study "$STUDY" --native
python scripts/v37_training_audit.py --study "$STUDY" --work "$WORK/audit" --native
python scripts/v37_trained_audit.py --study "$STUDY" --native
python scripts/v37_trained_stats.py --study "$STUDY" --write
python scripts/multiseed_prefixes.py --study "$STUDY" > "$STUDY/prefixes.json"
python scripts/v37_costs.py --study "$STUDY" --write
python replication/historical-paper/render_v37_trained.py "$STUDY" --markdown "$STUDY/results.md"
```

* **Offline CPU replay:** Verify the sealed archive via `(cd evidence/v3.7/trained-multiseed && sha256sum -c SHA256SUMS)` and omit `--native` and `--write` (setting `STUDY=evidence/v3.7/trained-multiseed`) to replay all archived verdicts, paired intervals, and cost curves on CPU without re-running the JVM.
* **Archived results:** See [`evidence/v3.7/trained-multiseed/results.md`](../evidence/v3.7/trained-multiseed/results.md) for full tables, resource curves, and links to all native and statistical JSON ledgers. Note that the old-vs-new training comparison applies the union of observed counterexamples from both studies on matching `(input, normalized_rewrite)` keys.
