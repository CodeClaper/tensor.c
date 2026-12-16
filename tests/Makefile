# Runs the C and Python test suites from the repository root.

PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest

.PHONY: all test check pytest clean

all: test

test check:
	$(MAKE) -C minunit $@
	$(MAKE) pytest

pytest:
	$(PYTEST) -q pytest

clean:
	$(MAKE) -C minunit clean
	$(RM) -r pytest/__pycache__ pytest/.pytest_cache
