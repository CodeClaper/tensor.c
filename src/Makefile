# Builds the tensor.c static and shared libraries.
#
# Usage:
#   make          # build libtensor.a and libtensor.so
#   make clean    # remove objects, dependencies and archives

CC       ?= cc
NVCC     ?= nvcc
AR       ?= ar
CFLAGS   ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic
NVCCFLAGS ?= -O2 -g -std=c++17 -Xcompiler -fPIC -Xcompiler -fno-threadsafe-statics
CPPFLAGS ?= -I.
LDFLAGS  ?=
LDLIBS   ?= -lm

LIB    := libtensor.a
LIB_SO := libtensor.so

ARCH := $(shell uname -m)
ifeq ($(filter x86_64 amd64 i386 i486 i586 i686,$(ARCH)),$(ARCH))
CPU_ARCH_SRC := cpu/ops_cpu_x86.c
else ifneq ($(filter aarch64 arm%,$(ARCH)),)
CPU_ARCH_SRC := cpu/ops_cpu_arm.c
else
$(error Unsupported CPU architecture: $(ARCH))
endif

SRCS_C := $(wildcard *.c) $(filter-out cpu/ops_cpu_x86.c cpu/ops_cpu_arm.c,$(wildcard cpu/*.c)) $(CPU_ARCH_SRC) $(wildcard nn/*.c)
SRCS_CU := $(wildcard gpu/*.cu)
OBJS   := $(SRCS_C:.c=.o) $(SRCS_CU:.cu=.o)
DEPS   := $(OBJS:.o=.d)

.PHONY: all clean

all: $(LIB) $(LIB_SO)

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(LIB_SO): $(OBJS)
	$(NVCC) -shared $^ -o $@ $(LDLIBS)

%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

%.o: %.cu
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -MMD -MP -c $< -o $@

clean:
	$(RM) $(OBJS) $(DEPS) $(LIB) $(LIB_SO)

-include $(DEPS)
