# Repeating the 406-input search across matched seeds

On the first seed, changing the correctness reward while blocking all sampled token sequences produced 76 more surviving rewrites and reached four more human inputs. The question here is whether those differences recur when the two frozen 706-update adapters explore different trajectories on the same inputs. [Original seed and adjudication](../full-menu-406/results.md) · [Matched-seed results](results.md)

## What changes across runs

The CPU search already found 1,100 rewrites on 243 of 649 input predicates. Each new run restores the archived zero-discovery histories for the same remaining 406 inputs, including 216 human Alloy4Fun predicates. Every arm spends 5,192 neural draws and receives 15,576 mutation slots. The same 320 inputs receive 13 draws, and the other 86 receive 12. Reuse of the CPU ledger holds the cohort, previously evaluated spellings and normalized exclusions fixed.

Only neural sampling and mutation selection use the new search seed. Each seed is shared by both adapters. Training weights, BM25 examples, input order, decoder settings, pivot-feedback policy, all-sampled mask and per-input budgets use their original configuration. The three pairs use seeds 7494, 7495 and 7496. Run order alternates between pairs. The already observed result on seed 7493 is a separate reference. [Pre-run protocol](protocol.json) · [Statistical plan](statistical-plan.md)

## How a rewrite counts

A normalized rewrite must differ from the original input and its teachers, escape frozen CanDis v3.6, and satisfy the original scope-3/4/5 SAT and Rewarder gates under its declarations. A newly verified pivot can seed more mutations. Every descendant is checked against the original input.

When either resolved endpoint contains a cardinality operator, the independent verifier checks scope/bitwidth 8/3, 8/4 and 16/4. A concrete counterexample on any credited spelling removes that input–rewrite key from all six runs. A human predicate counts as reached once per run if at least one rewrite survives. Matched differences are averaged over the three seeds. Generated variants and their human parents stay together in the bootstrap over inputs. [Audit](audit/summary.json) · [Independent statistics](statistics.json) · [Reproduction commands](../../../docs/full-menu-multiseed-run.md)

## Replay the archived comparison

Run these commands from the repository root. They check the search, recompute the posted outcomes and reproduce the table without a GPU.

```bash
STUDY=evidence/v3.6/full-menu-multiseed
(cd "$STUDY" && sha256sum -c --quiet SHA256SUMS)
python scripts/multiseed_verify.py
python scripts/fullmenu_multiseed_statistics.py | cmp - "$STUDY/statistics.json"
python scripts/multiseed_prefixes.py | cmp - "$STUDY/prefixes.json"
```
