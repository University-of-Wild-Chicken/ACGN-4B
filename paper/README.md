# When and How to Use a Local Language Model for Alloy Rewrite Search

[Read the anonymous ACM paper](paper.pdf) · [Main source](paper.tex) · [Hybrid search and training](followup-results.tex)

The paper asks when a local model adds value, which intermediate expressions to keep and how to choose a policy under a limited budget. All reported results use one frozen canonicalizer. The [verifier pin](../deps/acgn-v3.7.json) and [model snapshot](../replication/qwen3.5-4b.json) are kept in the research artifact, outside the anonymous source archive.

## Evidence behind the decisions

| Question | Evidence and check |
| --- | --- |
| Does the model reach more inputs? | [Initial CPU audit](../evidence/v3.7/full-menu-multiseed/cpu-audit/summary.json), [expanded search](../evidence/v3.7/expanded-control/) and [input overlap check](check_overlap.py). The expanded generator and the hybrids start independently on the same 409 inputs. |
| Which pivots lead to new expressions? | [Path reconstruction](render_paths.py) and [generated table](path-table.tex). The script follows the pivot in each prompt or mutation, cross-checks each first promotion with the raw draws and joins the paths to the [symbolic inventory](../evidence/v3.7/expanded-support/) and [verified hits](../evidence/v3.7/expanded-control/pairs.jsonl.gz). |
| What does a verified rewrite mean? | [Human example and overlap check](check_overlap.py), [guarded set law](../proofs/EscapeLawsV37.lean) and [independent replay](../evidence/v3.7/sft-mix/audit/summary.json). The law is called `carrierCover`. A distinct expression need not represent a new law. |
| What changes with training? | [Four training controls](../evidence/v3.7/hard-residual/), [sealed supervised replica](../evidence/v3.7/sft-only/) and [exact continuation](../evidence/v3.7/sft-rlvr/). The two supervised trajectories are distinguished in the paper. |
| Which policy fits the budget? | [Shared-frontier study](../evidence/v3.7/sft-mix/), [paired comparison](../evidence/v3.7/sft-mix/comparison/summary.json) and [cost curves](../evidence/v3.7/sft-mix/comparison/resource-curves.jsonl.gz). |

Each policy received 5,192 model draws and 15,576 mutation slots per seed on seeds 7497–7499. The expanded symbolic procedure used its own stopping rule. Path counts describe observed searches. No experiment pruned the pivots and redistributed their slots.

Across nine searches, 1,077 of 2,033 distinct strict pairs had only recorded paths through an intermediate expression in the expanded inventory. Table 1 also counts 2,767 run-level observations because a pair can occur under several policies or seeds. The human columns count a predicate at most once per policy and seed.

## Build and verify

From this directory use GNU Make with grouped-target support, Python with Matplotlib, and Tectonic. With a cached TeX bundle, run

```sh
make -B TEXFLAGS=--only-cached check archive
```

Omit `TEXFLAGS=--only-cached` to allow Tectonic to populate its cache. The build regenerates the [coverage diagram](render_overview.py), [paired seed figure](render_mixture.py), [training, policy and cost tables](render_followup.py) and [path table](render_paths.py). Checks use the sealed evidence. No GPU or model training is required.

`make archive` produces `../build/paper/anonymous-source.zip`. Its ten members are the manuscript and included sections, bibliography, four generated tables and two vector figures. The practical guidance table is part of the manuscript. In an extracted archive, use `SOURCE_DATE_EPOCH=1796428800 tectonic -Z deterministic-mode paper.tex` with the same TeX bundle to reproduce the PDF. The standalone archive needs neither Python nor access to the experiment files.

The [historical report materials](../replication/historical-paper/) are separate from this build. The original frontier command remains available for the archived reproduction instructions.
