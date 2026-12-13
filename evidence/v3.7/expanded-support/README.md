# Conservative symbolic support

Each row in support.jsonl.gz contains the sorted collection of normalized keys
for one original residual input. Join on input_key and test membership in keys.
The component lists roots, descendants, fallback and original_menu overlap.

Within each pass the symbolic control starts with an empty pending queue.
Before the first success, only source expansions can be selected. A success
can supply its first 32 symbolic proposals and every expansion. A second
success ends that pass before another draw. No pending queue crosses a pass
boundary. All root expansions that parse as predicates and fit the pinned
tokenizer limit are expanded even if the verifier would reject them.
Overlength leaves, skipped options and all original raw menu keys are retained.
The normalized keys of surfaces with unresolved removal obligations also
remain in the support. These surfaces cannot earn a verified discovery.
Membership therefore overestimates the searchable space.

The scheduler builds a final queue even when its second success immediately
stops the pass. Unattempted third-hop tails are outside the two-hop guarantee.
For the stronger exclusion of every materialized proposal, also union the
actual normalized keys in ../expanded-control/generated.jsonl.gz by input.

The normalizer is unmodified. Its own SAT queries decide conjunction and
carrier removals. No verifier search, model inference or GPU runs here.
Wall time and SAT4J counters cover support generation, including the setup of
the calibrated meter. They exclude prior archive validation and recount.
The two separate meter sanity probes are outside the measured SAT counts.

From the repository root in the pinned model environment, use
`PYTHONPATH=.:scripts python scripts/v37_expanded_support.py` for a structural
recount. Add `--native --out build/fresh-support` for a fresh normalization pass.
Add `--crosscheck` after the independent expanded control is sealed.
