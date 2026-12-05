# Run the four-arm Qwen experiment

The matched experiment trains two rank-16 QLoRA adapters on Qwen3.5-4B. One starts from the untuned text decoder and one starts from an adapter trained with supervised examples. Both receive 706 RLVR groups of eight completions on the same 706 inputs. The two trained models, the untuned model, and uniform mutation each get eight attempts on the same 649 held-out inputs (5,192 per arm). New runs use the ACGN v3.6 commit in `deps/acgn.json`. Historical results in this repository used an earlier CanDis revision. Compare the two series separately.

## Install and acquire the model

Use Linux, JDK 17 or newer, Git, Python 3.12, and an NVIDIA GPU with BF16 and NF4 support. The recorded software stack used PyTorch 2.11.0+cu130. The historical SFT and RLVR stages allocated peaks of roughly 5.8 and 5.7 GB of PyTorch GPU memory, respectively. Drivers, the display and other processes consume additional memory. Run these commands from the repository root. Choose a fresh work directory on a filesystem with room for the 9.3 GB base model, three adapters, and ledgers.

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

The model command acquires revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` of `Qwen/Qwen3.5-4B`. It checks the size and SHA-256 of every file in `replication/qwen3.5-4b.json`, including both weight shards. An existing snapshot can be supplied with `--base /path/to/snapshot` on the model and training commands. Omit `--download` for verification alone. Model loading during training and evaluation uses local files. [Official model at the pinned revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

## Run and compare

```bash
python scripts/replicate.py all --work "$WORK"
```

The command checks the train/test schedules and all blind reward exclusions, runs SFT and both RLVR branches, generates the three neural held-out ledgers, and scores all four arms. It writes `comparison.json` under the work directory. The output reports typed repeat rate (repeated normalized typed completions divided by all typed completions) and distinct verified nonteacher input/rewrite pairs outside CanDis. Individual proposals and native solver evidence are in `scored/<arm>/draws.jsonl` and `scored/<arm>/discoveries.jsonl`.

The completed v3.6 run includes the 20,768 held-out draws and both training trajectories. Recount it with `python3 evidence/v3.6/matched-706/recount.py` from the repository root. [Matched run and native replay instructions](../evidence/v3.6/matched-706/README.md)

For a short integration run, use a separate directory and a verified existing snapshot:

```bash
python scripts/replicate.py all --smoke --work "$PWD/runs/smoke" --base "$WORK/base"
```

Smoke mode uses one SFT update, one direct and one SFT-initialized RLVR update, and eight held-out draws per arm on the first input. All four arms ran on an RTX 5080 with the frozen v3.6 dependency. The checked-in receipt includes stage-ledger hashes, adapter hashes, and the 32-draw comparison. [GPU smoke receipt](../replication/smoke-v3.6.json)

Individual commands allow completed stages to be reused. Each training, generation, and scoring stage expects a new stage output directory. After an interruption, preserve or move aside the incomplete stage and invoke that stage again. Starting a new matched run in a fresh work directory preserves comparability.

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

The full CPU-only uniform command was also run on v3.6. All 5,192 draws were typed, 1,907 were typed repeats (36.73%), and 140 distinct verified discoveries covered 129 inputs. All 140 normalized discovery pairs matched the earlier uniform result. [Fresh uniform validation receipt](../replication/uniform-v3.6.json)

SFT uses 1,024 train-split examples in 256 batches of four, microbatch two, AdamW at 0.0001, and completion-only loss. RLVR generates eight independent completions per prompt at temperature 0.8, up to 96 Qwen subword tokens. Updates use return-to-go with a moving baseline, AdamW at 0.000001 and microbatch one. Rank 16, LoRA alpha 32, NF4 double quantization, BF16 compute, and sampling seed 7493 are common. Generation can vary across hardware or library builds. Each completed stage records code or build identity and hashes of its outputs.

A well-typed completion earns 0.1. A distinct, bounded-equivalent completion satisfying the ACGN Rewarder earns an additional 1. A first normalized verified rewrite outside CanDis earns a further 2 for that input after source and teacher exclusion. Repeated typed predicates incur a penalty that increases with recurrence and adapts to the group's typed-repeat rate. Every malformed or unresolved-name completion incurs the same fixed charge of 1. Unresolved normalization or CanDis membership cannot earn novelty. Scope 3 is used for RLVR rewards. Reported held-out discoveries also pass independent checks at scopes 4 and 5.

## Data and split provenance

The bundled cohort has 4,403 masked rows from Alloy4Fun predicates and synthetic variants. Generating the supervised data from the pinned ACGN tree reproduces the bundled `examples.jsonl` byte-for-byte. LTS and Trash families are held out together, and the exporter checks alpha-normalized context/formula pairs for overlap across splits. The historical training-only uniform mining stage tried 28,544 proposals on 3,568 unique inputs; its sealed selection and exclusions define the exact 706 prompts. The RLVR trainer reads masked prompts and exclusion digests. The separate SFT stage reads training targets. The source and held-out schedules carry per-input identities and sampling seeds.

```bash
python -m rl.equality_explorer.data --root .deps/acgn-v3.6 --output "$WORK/rebuilt-dataset"
cmp "$WORK/rebuilt-dataset/examples.jsonl" "$WORK/cohort/dataset/examples.jsonl"
```

The corpus SHA-256 is `110bd2044eb592165fe67b586e5ca8e089b3cafb4a93870e117d11533b64d2f9`. The gzip inputs are hashed after decompression using `replication/inputs.json`. The included data comes from Nuno Macedo, Alcino Cunha and Ana C. R. Paiva's Alloy4Fun dataset and Ana Jovanovic and Allison Sullivan's classified submissions. Per-row provenance records identify each original source file and digest. [Alloy4Fun dataset](https://doi.org/10.5281/zenodo.8123547) · [Classified submissions](https://github.com/NoviceAlloyModels/NoviceAlloyStudy/tree/7ee0846bffdce3e46baf5ed79a4d964071805890/SubmissionsByClassification)
