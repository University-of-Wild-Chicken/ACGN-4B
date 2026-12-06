# Reproduce the 406-input continuation

Build the frozen v3.6 verifier and activate the pinned Qwen environment. Use a fresh working directory and set `BASE` to the Qwen3.5-4B snapshot. The bundled adapters contain the final weights of the two 706-update RLOO runs. [Build and model instructions](replication.md)

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
WORK="$PWD/runs/full-menu-406"
python scripts/frontier_search.py --work "$WORK/inputs" --arm symbolic-multi --output "$WORK/cpu-screen"
python scripts/escape_full_root.py --native --screen "$WORK/cpu-screen" --output "$WORK/full-root"
python scripts/full_menu_series.py --work "$WORK" --base "$BASE" --evidence "$WORK/sealed"
python scripts/fullmenu406_verify.py --root "$WORK" --native
python scripts/full_menu_cpu_audit.py --native --screen "$WORK/cpu-screen" \
    --full-root "$WORK/full-root" --output "$WORK/cpu-audit"
python scripts/fullmenu406_intervals.py --study "$WORK" > "$WORK/paired-intervals.json"
python paper/render_full_menu.py "$WORK" --markdown "$WORK/results.md"
```

The first CPU stage spends 32 uniform, without-replacement multi-hop slots on each of the 649 held-out predicates. For the 441 zero-hit predicates, the second CPU stage enumerates the full one-edit root menu and scores every remaining eligible spelling. Of those 274 supplemental checks, 35 discover a rewrite on distinct previously unsolved inputs. The three neural arms each begin with the same remaining 406 predicates. Corpus order and per-probe neural random seeds follow the preceding residual study. The smaller cohort changes the composition of decoder batches. Symbolic random seeds use absolute ordinals, which include the supplemental checks.

Each input receives twelve neural probes. The 320 lowest deterministic hashes receive a thirteenth. Five rounds of two neural probes and six mutation slots precede up to three rounds of one neural probe and three mutations. Each of the three arms therefore gets 5,192 neural probes and 15,576 mutation slots. BM25 demonstrations come from the verified training bank. Subsequent neural probes can see an earlier verified pivot for their own input. Each pivot's descendants are proposed by the original filtered mutation operator.

After the CPU stages, the 406 inputs carry 181 supplemental rejected spellings across 53 predicates, including three spellings whose normalized keys were already evaluated. The stored exact verdict for each spelling allows zero-SAT replay. Prior normalized keys stay unavailable to the symbolic sampler even when offered by a later pivot. The other 93 supplemental checks belong to inputs that the CPU solved. Source and teacher exclusions and untyped menu prefilters are recorded in the menu inventory. Only candidates actually scored enter the exact-verdict cache.

Each arm stores `allocation.json`, `protocol.json`, `draws.jsonl.gz`, `summary.json`, `prompt-audit.json` and `SHA256SUMS`. The ledger's `residual_slot` is local to the continuation. The absolute `ordinal` is 32 plus that input's number of supplemental checks plus its local slot. Batch members can have different absolute ordinals at the same neural probe. The three cost stages have separate receipts. Cumulative time and SAT in the neural ledger start at the continuation. The end-to-end totals charge the shared capped and uncapped CPU searches once per arm. Independent prompt and verifier replay are outside the search clocks.

To replay one arm's token masks, prompt provenance and decoder-batch charges independently, use the following command with the same CPU artifacts and tokenizer.

```bash
python scripts/residual_feedback_audit.py --screen "$WORK/cpu-screen" --full-root "$WORK/full-root" \
    --arm "$WORK/sealed/escape-all" --tokenizer "$BASE" --output "$WORK/replayed-prompt-audit.json"
cmp "$WORK/replayed-prompt-audit.json" "$WORK/sealed/escape-all/prompt-audit.json"
```

The measured source files for the preceding 441-input experiment are preserved in compressed, SHA-256-named snapshots. Its original CLI and ledgers can also be replayed with the current scripts. [Previous runner sources](../evidence/v3.6/full-menu-406/sources) · [441-input instructions](../evidence/v3.6/escape-residual/README.md)
