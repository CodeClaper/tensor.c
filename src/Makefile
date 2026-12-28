# Builds the tensor.c static and shared libraries.
#
# Usage:
#   make          # build libtensor.a and libtensor.so
#   make clean    # remove objects, dependencies and archives

CC       ?= cc
AR       ?= ar
CFLAGS   ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic
CPPFLAGS ?= -I.
LDFLAGS  ?=
LDLIBS   ?= -lm

LIB    := libtensor.a
LIB_SO := libtensor.so
SRCS   := $(wildcard *.c) $(wildcard cpu/*.c)
OBJS   := $(SRCS:.c=.o)
DEPS   := $(OBJS:.o=.d)

.PHONY: all clean

all: $(LIB) $(LIB_SO)

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(LIB_SO): $(SRCS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -shared $^ -o $@ $(LDLIBS)

%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

clean:
	$(RM) $(OBJS) $(DEPS) $(LIB) $(LIB_SO)

-include $(DEPS)
