# Top-level Makefile for tensor.c.
#
# The library itself lives in src/ and is built by src/Makefile. This file
# only orchestrates the build and adds convenience targets such as test and
# install.

MAKEFLAGS += --no-print-directory

CC       ?= cc
AR       ?= ar
CFLAGS   ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Isrc
LDFLAGS  ?=
NVCC     ?= nvcc
CUDA_HOME ?= $(shell d=$$(command -v $(NVCC) 2>/dev/null); if [ -n "$$d" ]; then dirname $$(dirname $$(readlink -f $$d)); fi)
LDLIBS   ?= -lm -L$(CUDA_HOME)/lib64 -lcudart

INSTALL  ?= install
PREFIX   ?= /usr/local
DESTDIR  ?=
LIBDIR   ?= $(PREFIX)/lib
INCDIR   ?= $(PREFIX)/include

SRC_DIR   := src
TESTS_DIR := tests
LIB_NAME  := libtensor.a

export CC AR CFLAGS CPPFLAGS LDFLAGS LDLIBS

.PHONY: all lib test check clean install uninstall

all: lib

lib:
	$(MAKE) -C $(SRC_DIR)

test check: lib
	@if [ -f $(TESTS_DIR)/Makefile ]; then \
		$(MAKE) -C $(TESTS_DIR); \
	else \
		echo "No tests found (missing $(TESTS_DIR)/Makefile)."; \
	fi

clean:
	$(MAKE) -C $(SRC_DIR) clean
	@if [ -f $(TESTS_DIR)/Makefile ]; then \
		$(MAKE) -C $(TESTS_DIR) clean; \
	fi

install: lib
	$(INSTALL) -d $(DESTDIR)$(LIBDIR) $(DESTDIR)$(INCDIR)
	$(INSTALL) -m 644 $(SRC_DIR)/$(LIB_NAME) $(DESTDIR)$(LIBDIR)/
	$(INSTALL) -m 644 $(SRC_DIR)/tensor.h $(SRC_DIR)/def.h $(SRC_DIR)/autograd.h $(DESTDIR)$(INCDIR)/

uninstall:
	$(RM) $(DESTDIR)$(LIBDIR)/$(LIB_NAME)
	$(RM) $(DESTDIR)$(INCDIR)/tensor.h $(DESTDIR)$(INCDIR)/def.h $(DESTDIR)$(INCDIR)/autograd.h
