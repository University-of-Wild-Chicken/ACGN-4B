TECTONIC ?= tectonic
BUILDDIR ?= ../build/paper
export SOURCE_DATE_EPOCH ?= 1796428800

FRONTIER_EVIDENCE = ../evidence/v3.6/frontier
ESCAPE_EVIDENCE = ../evidence/v3.6/escape-study
FULL_MENU_EVIDENCE = ../evidence/v3.6/full-menu-406
MATCHED_SEEDS = ../evidence/v3.6/full-menu-multiseed
SOURCES = paper.tex related.tex escape-results.tex references.bib budget-table.tex budget-results.tex frontier-table.tex frontier-costs.pdf escape-table.tex full-menu-table.tex multiseed-table.tex

.PHONY: all table archive
all: paper.pdf

paper.pdf: $(SOURCES)
	mkdir -p "$(BUILDDIR)"
	$(TECTONIC) -Z deterministic-mode $(TEXFLAGS) --keep-logs --outdir "$(BUILDDIR)" paper.tex
	cp "$(BUILDDIR)/paper.pdf" "$@"

frontier-table.tex: render_frontier.py $(FRONTIER_EVIDENCE)/cost-comparison.json
	python3 render_frontier.py $(FRONTIER_EVIDENCE)/cost-comparison.json "$@"

frontier-costs.pdf: $(FRONTIER_EVIDENCE)/cost-curves.pdf
	cp "$<" "$@"

escape-table.tex: render_escape.py $(ESCAPE_EVIDENCE)/search-comparison.json $(ESCAPE_EVIDENCE)/cardinality-summary.json
	python3 render_escape.py $(ESCAPE_EVIDENCE)/search-comparison.json $(ESCAPE_EVIDENCE)/cardinality-summary.json --tex "$@"

full-menu-table.tex: render_full_menu.py render_escape.py $(FULL_MENU_EVIDENCE)/audit/summary.json $(FULL_MENU_EVIDENCE)/cpu-audit/summary.json $(FULL_MENU_EVIDENCE)/paired-intervals.json
	python3 render_full_menu.py $(FULL_MENU_EVIDENCE) --tex "$@"

multiseed-table.tex: render_matched_seeds.py $(MATCHED_SEEDS)/statistics.json $(MATCHED_SEEDS)/protocol.json
	python3 render_matched_seeds.py $(MATCHED_SEEDS) "$@"

table: frontier-table.tex escape-table.tex full-menu-table.tex multiseed-table.tex
	python3 render_table.py ../evidence/v3.6/exploration-budgets/tables/budget-table.json budget-table.tex

archive: paper.pdf
	mkdir -p "$(BUILDDIR)"
	python3 -m zipfile -c "$(BUILDDIR)/anonymous-source.zip" $(SOURCES)
