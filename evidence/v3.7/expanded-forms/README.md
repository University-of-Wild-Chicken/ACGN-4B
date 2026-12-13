# Canonical duplicate sensitivity

The unit is an exact typed spelling on one original residual input.
All recorded source expansions, their conservative two-hop proposal set,
materialized queue tails and the uncapped original menus are included.
We retain distinct spellings even where their bounded novelty keys coincide.

Read forms.jsonl.gz by input_key. Exclude inputs where complete is false.
On the others, canonical_keys is the union of the candidate digests for that
input. Use it in addition to normalized membership, never as an equivalence
test. The spelling ledger includes the two AST hashes and two canonical
digests. Source consistency is checked across candidates. The provenance
bit mask records support (1), generated (2) and raw menu (4).

The dedicated Java reader prepares the same two-predicate module, semantic
profile and MASG as the frozen equality verifier. It does not apply identity
or novelty gates, run commands, invoke Rewarder or compare command rules.
The Java meter observes solver and command entries without issuing a probe.
Wall time spans helper compilation through ledger creation. No GPU is used.

Run `PYTHONPATH=.:scripts python scripts/v37_expanded_forms.py` to recount.
For fresh extraction add `--native --out build/fresh-canonical`. The worker
limit is three, each with 768 MiB maximum heap and OS nice increment 15.
To compare a subsequently sealed SFT audit without changing these files, use
`--check-audit evidence/v3.7/sft-only/audit`. Validation is by exact surface
and input with independent parser and native canonical receipts.
Replay rows that lack canonical digests due to pinned CanDis errors are
listed separately by input. They cannot count as matches. The extraction
driver, if archived after an interrupted validation, must match the design
hash and remain identical through the complete native extraction stage.
The reader hash in summary.json identifies the offline validation code.
