# Anonymous ACM conference draft

[Read the paper](paper.pdf) or edit [the LaTeX source](paper.tex). The paper uses the ACM `acmart` class in anonymous, two-column `sigconf` format. Its [five-budget table](../evidence/v3.6/exploration-budgets/tables/budget-table.md) is generated from the checked experiment ledgers.

From this directory, use `make table` to regenerate the paper table from the archived measurements and `make` to build the PDF with Tectonic. A first build may download the public TeX bundle. With a populated cache, `make -B TEXFLAGS=--only-cached` builds offline. The published draft was built with Tectonic 0.17.0.

`make archive` writes `../build/paper/anonymous-source.zip`. The archive contains the manuscript, bibliography, and both included results files. It compiles on its own with `tectonic paper.tex`. To reproduce the distributed PDF bytes using the same TeX bundle, run `SOURCE_DATE_EPOCH=1796428800 tectonic -Z deterministic-mode paper.tex` in the extracted archive.
