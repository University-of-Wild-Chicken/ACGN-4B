TECTONIC ?= tectonic
BUILDDIR ?= ../build/paper
export SOURCE_DATE_EPOCH ?= 1796428800

FRONTIER_EVIDENCE = ../evidence/v3.6/frontier
ESCAPE_FAMILIES = ../evidence/v3.6/escape-families
ESCAPE_EVIDENCE = ../evidence/v3.6/escape-study
FULL_MENU_EVIDENCE = ../evidence/v3.6/full-menu-406
MATCHED_SEEDS = ../evidence/v3.6/full-menu-multiseed
V37_STUDY = ../evidence/v3.7/full-menu-multiseed
V37_TRAINED = ../evidence/v3.7/trained-multiseed
FOLLOWUP_STUDIES = hard-residual sft-mix sft-only sft-rlvr
FOLLOWUP_FILES = SHA256SUMS design.json audit/summary.json comparison/summary.json \
	comparison/novelty.jsonl.gz seed-749[789]/*/summary.json
FOLLOWUP_DEPS = $(foreach study,$(FOLLOWUP_STUDIES),$(wildcard $(addprefix ../evidence/v3.7/$(study)/,$(FOLLOWUP_FILES))))
FOLLOWUP_OUTPUTS = hard-table.tex mixture-table.tex resource-table.tex mixture-effects.pdf
SOURCES = paper.tex followup-results.tex $(FOLLOWUP_OUTPUTS) related.tex escape-results.tex references.bib \
	pipeline-overview.pdf budget-table.tex budget-results.tex \
	frontier-table.tex frontier-costs.pdf attrition-table.tex \
	families-table.tex escape-table.tex full-menu-table.tex multiseed-table.tex v37-results.tex v37-trained-results.tex

.PHONY: all table archive check
all: paper.pdf

paper.pdf: $(SOURCES)
	mkdir -p "$(BUILDDIR)"
	$(TECTONIC) -Z deterministic-mode $(TEXFLAGS) --keep-logs --outdir "$(BUILDDIR)" paper.tex
	cp "$(BUILDDIR)/paper.pdf" "$@"

pipeline-overview.pdf: render_overview.py
	python3 render_overview.py "$@"

frontier-table.tex: render_frontier.py $(FRONTIER_EVIDENCE)/cost-comparison.json
	python3 render_frontier.py $(FRONTIER_EVIDENCE)/cost-comparison.json "$@"

frontier-costs.pdf: $(FRONTIER_EVIDENCE)/cost-curves.pdf
	cp "$<" "$@"

attrition-table.tex: render_audit_tables.py $(FRONTIER_EVIDENCE)/pivot-attrition.json
	python3 render_audit_tables.py --attrition-json $(FRONTIER_EVIDENCE)/pivot-attrition.json --attrition-tex "$@"

families-table.tex: render_audit_tables.py $(ESCAPE_FAMILIES)/summary.json
	python3 render_audit_tables.py --families-json $(ESCAPE_FAMILIES)/summary.json --families-tex "$@"

escape-table.tex: render_escape.py $(ESCAPE_EVIDENCE)/search-comparison.json $(ESCAPE_EVIDENCE)/cardinality-summary.json
	python3 render_escape.py $(ESCAPE_EVIDENCE)/search-comparison.json $(ESCAPE_EVIDENCE)/cardinality-summary.json --tex "$@"

full-menu-table.tex: render_full_menu.py render_escape.py $(FULL_MENU_EVIDENCE)/audit/summary.json $(FULL_MENU_EVIDENCE)/cpu-audit/summary.json $(FULL_MENU_EVIDENCE)/paired-intervals.json
	python3 render_full_menu.py $(FULL_MENU_EVIDENCE) --tex "$@"

multiseed-table.tex: render_matched_seeds.py $(MATCHED_SEEDS)/statistics.json $(MATCHED_SEEDS)/protocol.json
	python3 render_matched_seeds.py $(MATCHED_SEEDS) "$@"

v37-results.tex: render_v37.py render_escape.py $(V37_STUDY)/statistics.json $(V37_STUDY)/version-comparison.json $(V37_STUDY)/cpu-audit/summary.json $(V37_STUDY)/audit/summary.json $(V37_STUDY)/transfer/summary.json $(V37_STUDY)/handoff.json $(V37_STUDY)/retrieval/training-bank.json $(wildcard $(V37_STUDY)/seed-*/*/summary.json)
	python3 render_v37.py $(V37_STUDY) --tex "$@"

v37-trained-results.tex: render_v37_trained.py render_escape.py $(V37_TRAINED)/statistics.json $(V37_TRAINED)/training-comparison.json $(V37_TRAINED)/prefixes.json $(V37_TRAINED)/audit/summary.json $(V37_TRAINED)/design.json $(wildcard $(V37_TRAINED)/training/*/report.json $(V37_TRAINED)/seed-*/*/summary.json)
	python3 render_v37_trained.py $(V37_TRAINED) --tex "$@"

hard-table.tex mixture-table.tex resource-table.tex &: render_followup.py $(FOLLOWUP_DEPS)
	python3 render_followup.py

mixture-effects.pdf: render_mixture.py ../evidence/v3.7/sft-mix/SHA256SUMS ../evidence/v3.7/sft-mix/design.json ../evidence/v3.7/sft-mix/comparison/summary.json
	python3 render_mixture.py "$@"

budget-table.tex: render_table.py ../evidence/v3.6/exploration-budgets/tables/budget-table.json
	python3 render_table.py ../evidence/v3.6/exploration-budgets/tables/budget-table.json "$@"

table: budget-table.tex $(FOLLOWUP_OUTPUTS) pipeline-overview.pdf frontier-table.tex attrition-table.tex families-table.tex escape-table.tex full-menu-table.tex multiseed-table.tex v37-results.tex v37-trained-results.tex

check: table
	python3 check_overlap.py

archive: paper.pdf
	mkdir -p "$(BUILDDIR)"
	python3 -m zipfile -c "$(BUILDDIR)/anonymous-source.zip" $(SOURCES)
