# Runs the C test suites from the repository root.

.PHONY: all test check clean

all: test

test check:
	$(MAKE) -C minunit $@

clean:
	$(MAKE) -C minunit clean
