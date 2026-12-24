PYTHON ?= python3

.PHONY: install test samples bench serve mcp build clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

samples:
	$(PYTHON) scripts/generate_samples.py

bench:
	$(PYTHON) scripts/benchmark.py

serve:
	sonicforge serve --host 0.0.0.0 --port 8080

mcp:
	sonicforge mcp

build:
	$(PYTHON) -m build

clean:
	rm -rf build dist *.egg-info .pytest_cache
