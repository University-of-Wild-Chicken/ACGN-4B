# Anonymous ACM conference draft

[Read the paper](paper.pdf) or edit [the LaTeX source](paper.tex). The paper uses the ACM `acmart` class in anonymous, two-column `sigconf` format and presents the full three-stage study across **CanDis v3.6** and **CanDis v3.7** (which adds Lean-proved, guarded generalizations of RexGen ABZ'18 relational-algebra rules): CPU-first symbolic search, local `Qwen3.5-4B` residual probing, formal law lifting, cardinality stress audits, three-seed replication, and cross-version transfer/retraining.

All result tables and figures regenerate directly from the archived experiment ledgers:
- [Pipeline overview figure](pipeline-overview.pdf) (`render_overview.py`)
- [Original five-budget table](budget-table.tex) (`render_table.py` from `../evidence/v3.6/exploration-budgets/tables/budget-table.json`)
- [Frontier table and resource curves](frontier-table.tex), [frontier-costs.pdf](frontier-costs.pdf) (`render_frontier.py` from `../evidence/v3.6/frontier/`)
- [Gate-attrition and 666-pair law-classification tables](attrition-table.tex), [families-table.tex](families-table.tex) (`render_audit_tables.py` from `../evidence/v3.6/frontier/pivot-attrition.json` and `../evidence/v3.6/escape-families/summary.json`)
- [441-input and 406-input CPU-residual tables](escape-table.tex), [full-menu-table.tex](full-menu-table.tex) (`render_escape.py`, `render_full_menu.py`)
- [v3.6 three-seed matched replication table](multiseed-table.tex) (`render_matched_seeds.py` from `../evidence/v3.6/full-menu-multiseed/`)
- [CanDis v3.7 transfer results and table](v37-results.tex) (`render_v37.py` from `../evidence/v3.7/full-menu-multiseed/`)
- [CanDis v3.7 retrained RLOO results and table](v37-trained-results.tex) (`render_v37_trained.py` from `../evidence/v3.7/trained-multiseed/`)

From this directory, run `make table` to regenerate all tables and the overview figure from the archived evidence, and `make` to build `paper.pdf` with Tectonic. With a populated cache, `make -B TEXFLAGS=--only-cached` builds completely offline. The published draft was built with Tectonic 0.17.0.

`make archive` writes `../build/paper/anonymous-source.zip`, containing the manuscript, bibliography, all included result tables, and both vector figures so it compiles standalone via `tectonic paper.tex`. To reproduce the distributed PDF bytes using the same TeX bundle, run `SOURCE_DATE_EPOCH=1796428800 tectonic -Z deterministic-mode paper.tex` in the extracted archive.
