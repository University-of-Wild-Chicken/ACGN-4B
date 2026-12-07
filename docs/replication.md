# Environment Setup & Matched Four-Arm Replication

[← Documentation Index](README.md)

This guide sets up the pinned GPU environment, acquires `Qwen/Qwen3.5-4B`, verifies corpus provenance, and reproduces the foundational matched four-arm experiment (`untuned`, `direct`, `sft_rlvr`, and `uniform` at 8 draws across 649 held-out predicates).

## Prerequisites

* **OS & toolchain:** Linux, JDK 17+, Git, Python 3.12.
* **GPU:** NVIDIA GPU with BF16 and NF4 support. The reference stack used PyTorch `2.11.0+cu130` on an RTX 5080; peak PyTorch GPU allocations were ~5.8 GB (SFT) and ~5.7 GB (RLVR), plus driver/system overhead.
* **Disk:** A writable filesystem supporting hard links with room for the ~9.3 GB base snapshot, adapters, and ledgers.

## 1. Build Verifier, Install Stack & Acquire Qwen3.5-4B

Run from the repository root:

```bash
bash scripts/acgn_fetch.sh
bash scripts/verifier_build.sh

python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt

WORK="$PWD/runs/matched-v36"
python scripts/replicate.py prepare --work "$WORK"
python scripts/replicate.py model --download --work "$WORK"
```

`replicate.py model` downloads revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` of [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) and verifies the byte size and SHA-256 of every file in [`replication/qwen3.5-4b.json`](../replication/qwen3.5-4b.json), including both weight shards. Supply `--base /path/to/snapshot` to reuse an existing local snapshot (omit `--download` to verify only); training and evaluation always load local files offline.

## 2. Run the Four-Arm Experiment

### Full matched run

```bash
python scripts/replicate.py all --work "$WORK"
```

This checks train/test schedules and blind reward exclusions, trains the SFT parent and both 706-update RLVR branches (`direct` and `sft_rlvr`), generates all three neural held-out ledgers (5,192 draws each), scores all four arms under frozen ACGN v3.6, and writes `$WORK/comparison.json` alongside per-arm `draws.jsonl` and `discoveries.jsonl`.

To recount the archived v3.6 run on CPU without retraining:

```bash
python3 evidence/v3.6/matched-706/recount.py
```

See [evidence/v3.6/matched-706/README.md](../evidence/v3.6/matched-706/README.md) for full native replay commands.

### Fast GPU smoke test

Runs 1 SFT update, 1 direct and 1 SFT+RLVR update, and 8 held-out draws per arm on the first input ([checked-in smoke receipt](../replication/smoke-v3.6.json)):

```bash
python scripts/replicate.py all --smoke --work "$PWD/runs/smoke" --base "$WORK/base"
```

### Stage-by-stage execution (for resuming or partial runs)

Each stage requires a fresh output directory (if interrupted, move aside the partial directory before re-invoking):

```bash
python scripts/replicate.py audit --work "$WORK"
python scripts/replicate.py sft --work "$WORK"
python scripts/replicate.py direct --work "$WORK"
python scripts/replicate.py sft_rlvr --work "$WORK"
for arm in untuned direct sft_rlvr; do
  python scripts/replicate.py generate --work "$WORK" --arm "$arm"
done
for arm in untuned direct sft_rlvr uniform; do
  python scripts/replicate.py score --work "$WORK" --arm "$arm"
done
python scripts/replicate.py compare --work "$WORK"
```

The standalone CPU `uniform` arm reproduced all 140 verified discoveries across 129 inputs (5,192/5,192 typed, 1,907 typed repeats = 36.73%; [receipt](../replication/uniform-v3.6.json)).

## 3. Training Hyperparameters & Rewards

| Setting | SFT parent | Ordered Direct / SFT+RLVR |
| --- | --- | --- |
| Adapter | LoRA `r=16`, `alpha=32`, NF4 double-quant, BF16 | Same (direct starts from base; `sft_rlvr` starts from SFT) |
| Schedule | 256 steps × batch 4 (1,024 pairs, microbatch 2) | 706 updates × 8 completions (5,648 draws, microbatch 1) |
| Optimizer | AdamW, `lr=1e-4`, completion-only NLL | AdamW, `lr=1e-6`, causal group return-to-go + EMA baseline |
| Decoding | Teacher targets | Temp `0.8`, max `96` tokens, seed `7493`, no thinking |

**Scope-3 RLVR reward components:**
* `+0.1` valid syntax (well-typed)
* `+1.0` bounded-equivalent & accepted by ACGN Rewarder
* `+2.0` first verified, normalized nonteacher rewrite outside CanDis for that input (requires resolved normalization)
* Adaptive typed-repeat penalty scaling with recurrence toward a 50% repeat-rate target
* `-1.0` flat penalty on malformed or unresolved-name outputs

Held-out discoveries additionally pass independent transfer checks at scopes 4 and 5. Generation can vary slightly across GPU hardware and library builds; every completed stage records code/build hashes and output digests.

## 4. Dataset & Split Provenance

The bundled cohort contains **4,403** alpha-masked rows derived from human [Alloy4Fun](https://doi.org/10.5281/zenodo.8123547) predicates (Macedo, Cunha, Paiva) and [classified NoviceAlloyStudy submissions](https://github.com/NoviceAlloyModels/NoviceAlloyStudy/tree/7ee0846bffdce3e46baf5ed79a4d964071805890/SubmissionsByClassification) (Jovanovic, Sullivan), plus synthetic variants. `lts` and `trash` families are held out together; the exporter verifies zero alpha-normalized `(context, formula)` overlap across splits.

The sealed 706 training inputs come from a historical training-only uniform mining pass (28,544 proposals across 3,568 inputs); RLVR reads masked prompts and exclusion digests only, never witnesses or teacher text. Regenerating the dataset from `.deps/acgn-v3.6` reproduces the bundled `examples.jsonl` byte-for-byte (SHA-256 `110bd2044eb592165fe67b586e5ca8e089b3cafb4a93870e117d11533b64d2f9`, verified via [`replication/inputs.json`](../replication/inputs.json)):

```bash
python -m rl.equality_explorer.data --root .deps/acgn-v3.6 --output "$WORK/rebuilt-dataset"
cmp "$WORK/rebuilt-dataset/examples.jsonl" "$WORK/cohort/dataset/examples.jsonl"
```
