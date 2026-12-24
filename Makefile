# make check    syntax, manifests, submission code unchanged (standard library and bash, seconds)
# make smoke    five-minute example: CPU only, no weights, no data; writes examples/out/
PYTHON ?= python3
VENV ?= .venv-smoke

.PHONY: check smoke
check:
	$(PYTHON) examples/check_repo.py

smoke: $(VENV)/ready
	$(VENV)/bin/python examples/smoke.py
	$(VENV)/bin/python examples/test_smoke.py
	$(VENV)/bin/python examples/test_geqdsk.py

$(VENV)/ready: examples/requirements.txt
	@$(PYTHON) -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 14))' || \
	  { echo "make smoke needs Python 3.11 to 3.14; choose one with: make smoke PYTHON=python3.13"; exit 1; }
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --quiet --disable-pip-version-check -r examples/requirements.txt
	touch $@
