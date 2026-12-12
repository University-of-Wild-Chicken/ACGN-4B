# Training-only CPU screen

The split gate runs before reading the normalized training references. Identical
sources with identical declarations share an input key and keep every teacher.
The initial 32 slots use the frozen symbolic frontier. Remaining eligible raw
root spellings are checked for every unsolved input. New workers recheck every
submitted positive against its original endpoints. See design.json for bounds.

The curriculum partitions sources into dead, multihop and easy. A multihop
input has a verified chain to a descendant absent from the full one-step menu.
A dead input has no surviving rewrite. The raw two-stage attempts are preserved
in each shard, separate from the negative cache in prefix.jsonl.gz. A pivot
whose parent failed stress has no active parent in that cache. Its screen_stage
retains the original provenance. The screen uses no adapter or GPU.

Every shard contains a resource curve including independent verification.
The top-level curve file records shard totals. timing.json is coordinator
elapsed time for the last invocation. Concurrent shard times overlap.

Run `PYTHONPATH=.:scripts python scripts/v37_hard_screen.py` to recount or add
`--native --out build/fresh-hard-screen --jobs 4` to reproduce in a fresh directory.
