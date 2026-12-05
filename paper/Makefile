TECTONIC ?= tectonic
BUILDDIR ?= ../build/paper
export SOURCE_DATE_EPOCH ?= 1796428800

SOURCES = paper.tex related.tex references.bib budget-table.tex budget-results.tex

.PHONY: all table archive
all: paper.pdf

paper.pdf: $(SOURCES)
	mkdir -p "$(BUILDDIR)"
	$(TECTONIC) -Z deterministic-mode $(TEXFLAGS) --keep-logs --outdir "$(BUILDDIR)" paper.tex
	cp "$(BUILDDIR)/paper.pdf" "$@"

table:
	python3 render_table.py ../evidence/v3.6/exploration-budgets/tables/budget-table.json budget-table.tex

archive: paper.pdf
	mkdir -p "$(BUILDDIR)"
	python3 -m zipfile -c "$(BUILDDIR)/anonymous-source.zip" $(SOURCES)
