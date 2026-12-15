PYTHON ?= python
.PHONY: download preprocess analysis test tables all
download:
	$(PYTHON) run_analysis.py --stage download
preprocess:
	$(PYTHON) run_analysis.py --stage preprocess
analysis:
	$(PYTHON) run_analysis.py
test:
	$(PYTHON) -m pytest -q
tables:
	$(PYTHON) -m src.export_tables
all: analysis
	$(MAKE) test
