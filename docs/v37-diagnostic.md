# Verifier feedback on unreached human predicates

This is a paired follow-up on the 146 historical human CPU residuals that the
12 original v3.7 searches left unreached. The selection is fixed before the
new evaluation. Neither new arm changes that selection. Both arms use the
untuned base, the original BM25 bank of 733 training examples, frontier
expansion and all-sampled token blocking. Each input keeps its original 12 or
13 neural attempts and three mutation slots per neural attempt. No spare
budget from other inputs is reassigned. Use seeds 7497, 7498 and 7499.

## Reproduce the comparison

Run in the pinned GPU environment used for the v3.7 untuned study. Point
`QWEN_BASE` at the already verified model snapshot. The script rechecks that
snapshot and the original 409-input handoff. It needs the completed
`next-embargo`, `next-native-audit` and the registered `untuned-residual` design,
the original sealed archives and the frozen v3.7 native build. Complete the
preceding studies in order before starting this one.

```sh
export PYTHONPATH=.:scripts
export HF_HUB_OFFLINE=1
python rl/tests/test_v37_diagnostic.py
python scripts/v37_diagnostic.py prepare
python scripts/v37_diagnostic.py covariates --base "$QWEN_BASE"
python scripts/v37_diagnostic.py series --base "$QWEN_BASE"
python scripts/v37_diagnostic.py check
```

The default archive is `evidence/v3.7/diagnostic-feedback/`. Use the same
`--study build/fresh-diagnostic --work build/fresh-diagnostic-work` on each
command to rerun separately. The first command above uses synthetic examples.
The prepare stage writes `design.json` and `policies.json`. Covariates writes
a separate sealed directory. Series uses a fresh process per arm, replays its
ledger in another process, compares matched batches and then seals both arms
together under `seed-N/control` and `seed-N/diagnostic`. Each arm contains
`allocation.json`, `protocol.json`, `draws.jsonl.gz`, `summary.json`,
`prompt-audit.json` and their checksum manifest. To repeat one sealed audit
without changing any evidence, use the following command.

```sh
python scripts/v37_diagnostic.py audit --base "$QWEN_BASE" \
  --work evidence/v3.7/diagnostic-feedback --seed 7497 --arm diagnostic
```

## What changes in a prompt

The first prompt is the unmodified BM25 prompt. In the diagnostic arm only,
the previous neural failure on this same input supplies a short reason and
the exact failed spelling from its ledger. A success or unresolved potential
discovery clears the message. Symbolic steps never create a rejection message.
Explicit SAT4J mismatches and accepted CanDis matches have separate labels.
Other labels distinguish an invalid predicate, the input, a teacher answer,
a repeated attempt and an unverified result. No teacher text is retrieved.

The prompt tries verified pivots newest first, then the feedback alone. If the
exact message does not fit, the regular frontier prompt is restored. No
attempt is truncated and no demonstration is removed to fit feedback.
`generation.diagnostic` records the previous slot, candidate hash, reason
and display mode, including length omissions. Control has mode `base`.
The replay reconstructs messages from prior verdicts and checks every prompt,
earlier blocked completion, seed and CUDA charge. The paired check compares
each input's first prompt, neural ordinals, batches, padded widths and example
IDs. The original CPU cost fields refer to the historical screen on all 649
inputs. Use the per-arm online costs for the incremental comparison.

## Interpretation

The 217-row covariate table compares 146 unreached with 71 reached human
inputs from the original archives. Flags overlap. The table distinguishes a
source longer than 96 tokenizer tokens from prior generations that exhausted
the entire horizon. It counts closure, joins and binders in resolved parser
trees. It records actual BM25 scores, eligible training neighbors, displayed
examples and shared source trigrams after alpha renaming and removal of
parentheses, commas and colons. The observed CanDis flag requires at least
three distinct accepted nonteacher keys and explicit recognition on every
such observed spelling. It describes one finite sample. Neither a long source
nor universal collapse of observed attempts proves there is no short escape.

The arm summaries count search-time events. Report discoveries only after
the independent native replay and pooled cardinality checks. Use the same
three seeds and paired parent clusters for uncertainty. This selected
historical cohort cannot establish population-wide improvement.
