# Reproduce the paired search seeds

The six evaluations reuse the two frozen 706-update Qwen3.5-4B adapters and the archived complete-menu CPU screen. Each arm starts with the same 406 inputs in the same order. Its working history includes the native verdicts and evaluated keys from the capped 32-slot CPU stage and the supplemental uncapped root search. [Original CPU and adapter recipe](full-menu-406-run.md) · [Pre-run registration](../evidence/v3.6/full-menu-multiseed/protocol.json)

Set `BASE` to the pinned local Qwen3.5-4B snapshot, activate the replication environment and build the frozen v3.6 verifier. The archive contains the input schedules, both adapters, CPU-stage evidence and training-only BM25 bank. The series checks the SHA-256 of the registration before decoding. The registration binds both CPU-stage results and the per-input allocation. Use a fresh working directory for a new run.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
WORK="$PWD/runs/full-menu-multiseed"
python scripts/full_menu_multiseed.py --work "$WORK" --base "$BASE" --evidence "$WORK/sealed"
python scripts/multiseed_verify.py --root "$WORK/sealed" --native
python scripts/multiseed_verify.py --root "$WORK/sealed"
cp evidence/v3.6/full-menu-multiseed/{protocol.json,statistical-plan.md} "$WORK/sealed/"
python scripts/fullmenu_multiseed_statistics.py --study "$WORK/sealed" > "$WORK/sealed/statistics.json"
python scripts/multiseed_prefixes.py --study "$WORK/sealed" > "$WORK/sealed/prefixes.json"
python paper/render_matched_seeds.py "$WORK/sealed" "$WORK/multiseed-table.tex" --markdown "$WORK/sealed/results.md"
```

The series runs one inference process at a time. Seed 7494 evaluates the original RLOO+KL adapter followed by escape-trained RLOO+KL. Seed 7495 reverses the order and 7496 restores it. Each input receives twelve real model samples, with a thirteenth for the same 320 inputs as in the historical 7493 experiment. Every arm receives 5,192 model draws plus 15,576 mutation slots. The protocol keeps the original allocation seed, all-sampled token exclusion, model horizon, precision, temperature, BM25 ranking, frontier feedback and update checkpoints.

For each neural proposal the seed is derived from the fresh search seed, `frontier-bm25-v1`, input key and per-input **model** ordinal. Symbolic draws replace the namespace with `frontier-distinct-v1` and use the **absolute** per-input slot ordinal, including that input's supplemental CPU checks. The two arms in each pair share these streams. A draw can choose different candidates or condition on different verified parents as the histories diverge. The search uses an isolated instance of the original symbolic implementation for each fresh seed, leaving seed 7493 in the CPU engine and the allocation function.

The series writes working records under `$WORK/seed-<seed>/<arm>`. After replay it writes the complete archive under `$WORK/sealed/seed-<seed>/<arm>`, along with per-arm SHA-256 manifests. The prompt auditor reconstructs prompts, blocked token paths, neural seeds, symbolic seeds and CUDA event accounting. This command repeats the prompt audit for the first escape-trained arm.

```bash
CPU="$PWD/evidence/v3.6/full-menu-406"
ARM="$WORK/sealed/seed-7494/escape-all"
python scripts/residual_feedback_audit.py --screen "$CPU/cpu-screen" --full-root "$CPU/full-root" \
    --tokenizer "$BASE" --arm "$ARM" --output "$WORK/7494-escape-prompt-replay.json"
cmp "$WORK/7494-escape-prompt-replay.json" "$ARM/prompt-audit.json"
```

Each arm reports elapsed wall time, solver calls and CUDA stream time, including model startup. The end-to-end column charges the measured CPU screen once per pipeline. The six new measurements cover the continuations; both CPU stages are reused across replicates. Runs use the pinned four-bit Qwen runtime on one NVIDIA GeForce RTX 5080. See the package and runtime versions in each arm's `protocol.json`. The previous measured model runner, residual runner and prompt-auditor bytes are retained as compressed, SHA-256-named sources; the previous symbolic engine remains byte-identical. [Historical source snapshots](../evidence/v3.6/full-menu-multiseed/sources) · [Runtime requirements](replication.md)
