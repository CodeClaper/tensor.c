# Builds and runs the example programs.
#
# Usage:
#   make          # build every example
#   make run      # build and run main
#   make clean    # remove binaries and dependency files

CC       ?= cc
CFLAGS   ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic
CPPFLAGS += -I../src
LDFLAGS  ?=
NVCC     ?= nvcc
CUDA_HOME ?= $(shell d=$$(command -v $(NVCC) 2>/dev/null); if [ -n "$$d" ]; then dirname $$(dirname $$(readlink -f $$d)); fi)
LDLIBS   ?= -lm -L$(CUDA_HOME)/lib64 -lcudart

SRC_DIR := ../src
LIB     := $(SRC_DIR)/libtensor.a
SRCS    := $(wildcard *.c)
BINS    := $(SRCS:.c=)
DEPS    := $(SRCS:.c=.d)

.PHONY: all run clean lib

all: $(BINS)

lib:
	$(MAKE) -C $(SRC_DIR)

$(BINS): %: %.c | lib
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -MMD -MP $< $(LIB) $(LDLIBS) -o $@

run: main
	./main

clean:
	$(RM) $(BINS) $(DEPS)

-include $(DEPS)
