# Anonymous ACM conference draft

[Read the paper](paper.pdf) or edit [the LaTeX source](paper.tex). The manuscript uses the anonymous two-column ACM `sigconf` format. Sections 2–5 develop the search, audit and replication protocols on frozen CanDis v3.6 and v3.7.

[Section 6](followup-results.tex) asks what the model contributes beyond the expanded generator used for supervised demonstrations. The comparison distinguishes the original hard-training run from the child trained on the exact sealed SFT replica. It reports the three matched seeds, the effect of filtering, the resource caps and an Alloy4Fun trace through both adapters.

| Evidence | Use in the paper |
| --- | --- |
| [Formal audit](../evidence/v3.7/escape-families/) and [selected Lean laws](../evidence/v3.7/escape-laws-lean/) | Quality filter, declaration assumptions and the worked example |
| [Hard training and diagnostic feedback](../evidence/v3.7/next-round/) | Four policies, matched search and separate 146-input diagnostic |
| [Expanded generator and SFT control](../evidence/v3.7/followup-controls/) | Native symbolic budget, conservative exclusion set and checkpoint drift |
| [Exact continuation](../evidence/v3.7/sft-rlvr/) and [shared frontier](../evidence/v3.7/sft-mix/) | Nine-run comparison, per-seed figure, resource caps and pooled overlap |

## Build and verify

From this directory, use GNU Make 4.3 or later, Python 3.10+ with Matplotlib and Tectonic. The published build used Matplotlib 3.10.9 and Tectonic 0.17.0. With the TeX bundle cached, run

```sh
make -B TEXFLAGS=--only-cached check archive
```

Omit `TEXFLAGS=--only-cached` to let Tectonic populate its cache. The check regenerates the tables and figures, verifies the pinned inputs for the new tables and runs [the overlap audit](check_overlap.py) on the nine neural ledgers and expanded control. The audit also checks the actual proposals, conditioning links, canonical digests and exclusion decisions at slots 33, 34 and 36 of the worked trace. It needs no GPU or model training.

`make archive` writes `../build/paper/anonymous-source.zip` with just the manuscript, bibliography, included tables and three vector figures. In the extracted archive use `SOURCE_DATE_EPOCH=1796428800 tectonic -Z deterministic-mode paper.tex` with the same TeX bundle to reproduce the PDF bytes. The archived sources compile without Python or the research data.

## Generated materials

- [Pipeline overview figure](pipeline-overview.pdf) (`render_overview.py`)
- [Original five-budget table](budget-table.tex) (`render_table.py` from `../evidence/v3.6/exploration-budgets/tables/budget-table.json`)
- [Frontier table and resource curves](frontier-table.tex), [frontier-costs.pdf](frontier-costs.pdf) (`render_frontier.py` from `../evidence/v3.6/frontier/`)
- [Gate-attrition and 666-pair law-classification tables](attrition-table.tex), [families-table.tex](families-table.tex) (`render_audit_tables.py` from `../evidence/v3.6/frontier/pivot-attrition.json` and `../evidence/v3.6/escape-families/summary.json`)
- [441-input and 406-input CPU-residual tables](escape-table.tex), [full-menu-table.tex](full-menu-table.tex) (`render_escape.py`, `render_full_menu.py`)
- [v3.6 three-seed matched replication table](multiseed-table.tex) (`render_matched_seeds.py` from `../evidence/v3.6/full-menu-multiseed/`)
- [CanDis v3.7 transfer results and table](v37-results.tex) (`render_v37.py` from `../evidence/v3.7/full-menu-multiseed/`)
- [CanDis v3.7 retrained RLOO results and table](v37-trained-results.tex) (`render_v37_trained.py` from `../evidence/v3.7/trained-multiseed/`)
- [Hard training](hard-table.tex), [exact parent and mixture](mixture-table.tex) and [filter and resource limits](resource-table.tex) from [render_followup.py](render_followup.py)
- [Paired seed figure](mixture-effects.pdf) from [render_mixture.py](render_mixture.py)
