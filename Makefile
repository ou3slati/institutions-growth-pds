PY ?= python3

.PHONY: all test data estimate paper clean

all: test data estimate paper

test:
	$(PY) tests/test_pds.py

data:
	$(PY) scripts/01_check_data.py
	$(PY) scripts/02_merge.py
	$(PY) scripts/03_build_controls.py

estimate:
	$(PY) scripts/04_estimate.py
	$(PY) scripts/05_sensitivity.py
	$(PY) scripts/06_montecarlo.py

LATEX = pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null

paper:
	@cd paper && ($(LATEX) && bibtex main >/dev/null && $(LATEX) && $(LATEX)) \
	  || (echo "LaTeX failed:"; grep -A3 '^!' main.log; grep -i error main.blg 2>/dev/null; exit 1)
	@echo "paper/main.pdf built"

clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.toc
