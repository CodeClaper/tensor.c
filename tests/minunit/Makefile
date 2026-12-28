# Builds and runs the minunit test programs.
#
# Usage:
#   make          # build every test_*.c program
#   make test     # build and run them
#   make clean    # remove binaries and dependency files

CC       ?= cc
CFLAGS   ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic
CPPFLAGS += -I../../src -I.
LDFLAGS  ?=
NVCC     ?= nvcc
CUDA_HOME ?= $(shell d=$$(command -v $(NVCC) 2>/dev/null); if [ -n "$$d" ]; then dirname $$(dirname $$(readlink -f $$d)); fi)
CPPFLAGS += -I$(CUDA_HOME)/include
LDLIBS   ?= -lm -L$(CUDA_HOME)/lib64 -lcudart
REPORT   ?= 0

SRC_DIR := ../../src
LIB     := $(SRC_DIR)/libtensor.a
SRCS    := $(wildcard test_*.c)
BINS    := $(SRCS:.c=)
DEPS    := $(SRCS:.c=.d)

.PHONY: all test check clean lib

all: $(BINS)

lib:
	$(MAKE) -C $(SRC_DIR)

$(BINS): %: %.c | lib
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -MMD -MP $< $(LIB) $(LDLIBS) -o $@

test check: all
	@status=0; \
	for t in $(BINS); do \
		echo "==> $$t"; \
		REPORT=$(REPORT) ./$$t || status=1; \
	done; \
	exit $$status

clean:
	$(RM) $(BINS) $(DEPS)

-include $(DEPS)
