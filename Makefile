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

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null && bibtex main >/dev/null \
	  && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null
	@echo "paper/main.pdf built"

clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.toc
