# Hard training demonstrations

All eligible hits are preserved in filtered-targets.jsonl.gz, including singletons.
Each selected input has two to four distinct normalized nonteacher equivalences.
Each target passed the frozen verifier and an independent replay at scopes 3–5.
Explicit cardinality requires all three stress checks. The same Phase 1 Z3
and artifact filters apply. CanDis-collapsed attempts are condition text only.
Each target occurs once. Training code can load demonstrations.jsonl.gz directly.

The search starts with any supplied offline Qwen completions. It adds generic
source-level identities in three seeded orders and expands verified pivots.
Eligibility excludes normalized root-menu keys, prior CPU hits and scoped
held-out endpoints. Search code reads no held-out rewrite or mined rule.
Proposals, passes, vetoes, retries and metered SAT4J activity are preserved
per shard. Wall times for parallel shards overlap. GPU cost for the separate
offline Qwen sampler belongs to its own receipt.

Use PYTHONPATH=.:scripts python scripts/v37_hard_experts.py for a recount.
Supply the same --proposals directory when using a model bank. Add --native
and a fresh --out to regenerate. Install the audit Z3 pin alongside the
model environment. The base snapshot is used only for the tokenizer.
