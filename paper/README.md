# Anonymous ACM conference draft

[Read the paper](paper.pdf) or edit [the LaTeX source](paper.tex). The paper uses the ACM `acmart` class in anonymous, two-column `sigconf` format. Its [original budget table](../evidence/v3.6/exploration-budgets/tables/budget-table.md) and [frontier resource curves](../evidence/v3.6/frontier/README.md) are generated from the checked experiment ledgers.

The [rule-family and residual-search sections](escape-results.tex) use the [family ledger](../evidence/v3.6/escape-families/results.md), the [unrestricted CPU control](../evidence/v3.6/escape-full-root/README.md), and the [three held-out continuations](../evidence/v3.6/escape-study/results.md). The new [full-budget comparison](../evidence/v3.6/full-menu-406/results.md) allocates all 5,192 neural draws to the 406 full-menu CPU misses. The [three-seed replication](../evidence/v3.6/full-menu-multiseed/results.md) compares both all-sampled adapters with fixed weights and per-input allocations. The residual tables regenerate from the independent adjudication and recount.

From this directory, use `make table` to regenerate the paper tables from the archived measurements and `make` to build the PDF with Tectonic. A first build may download the public TeX bundle. With a populated cache, `make -B TEXFLAGS=--only-cached` builds offline. The published draft was built with Tectonic 0.17.0.

`make archive` writes `../build/paper/anonymous-source.zip`. The archive contains the manuscript, bibliography, all included result tables and the measured cost figure. It compiles on its own with `tectonic paper.tex`. To reproduce the distributed PDF bytes using the same TeX bundle, run `SOURCE_DATE_EPOCH=1796428800 tectonic -Z deterministic-mode paper.tex` in the extracted archive.
