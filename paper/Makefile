TECTONIC ?= tectonic
BUILDDIR ?= ../build/paper
export SOURCE_DATE_EPOCH ?= 1796428800

# Keep the exact evidence location in the build, outside the submission.
DATA = ../evidence/v3.7
MIX = $(DATA)/sft-mix
ARMS = sft-only sft-rlvr sft-mix
STUDIES = hard-residual $(ARMS)
RESULTS = SHA256SUMS design.json audit/summary.json comparison/summary.json \
	comparison/novelty.jsonl.gz seed-749[789]/*/summary.json
TABLE_INPUTS = $(foreach study,$(STUDIES),$(wildcard $(addprefix $(DATA)/$(study)/,$(RESULTS))))
PATH_INPUTS = $(foreach study,$(ARMS) expanded-control expanded-support,$(DATA)/$(study)/SHA256SUMS) \
	$(foreach arm,$(ARMS),$(foreach seed,7497 7498 7499,$(DATA)/$(arm)/seed-$(seed)/$(arm)/draws.jsonl.gz)) \
	$(DATA)/expanded-control/pairs.jsonl.gz $(DATA)/expanded-control/generated.jsonl.gz \
	$(DATA)/expanded-support/support.jsonl.gz $(MIX)/audit/quality.jsonl.gz $(MIX)/comparison/novelty.jsonl.gz
TABLES = hard-table.tex mixture-table.tex resource-table.tex
FIGURES = pipeline-overview.pdf mixture-effects.pdf
SOURCES = paper.tex followup-results.tex related.tex references.bib $(TABLES) path-table.tex $(FIGURES)

.PHONY: all table archive check
all: paper.pdf

paper.pdf: $(SOURCES)
	mkdir -p "$(BUILDDIR)"
	$(TECTONIC) -Z deterministic-mode $(TEXFLAGS) --keep-logs --outdir "$(BUILDDIR)" paper.tex
	cp "$(BUILDDIR)/paper.pdf" "$@"

pipeline-overview.pdf: render_overview.py check_overlap.py $(DATA)/full-menu-multiseed/cpu-audit/summary.json \
	$(MIX)/design.json $(MIX)/comparison/summary.json $(MIX)/comparison/novelty.jsonl.gz $(DATA)/expanded-control/pairs.jsonl.gz
	python3 render_overview.py "$@"

$(TABLES) &: render_followup.py $(TABLE_INPUTS)
	python3 render_followup.py

path-table.tex: render_paths.py render_followup.py $(PATH_INPUTS)
	python3 render_paths.py

mixture-effects.pdf: render_mixture.py $(MIX)/SHA256SUMS $(MIX)/design.json $(MIX)/comparison/summary.json
	python3 render_mixture.py "$@"

table: $(TABLES) path-table.tex $(FIGURES)

check: table
	python3 check_overlap.py

archive: paper.pdf
	mkdir -p "$(BUILDDIR)"
	python3 -m zipfile -c "$(BUILDDIR)/anonymous-source.zip" $(SOURCES)
