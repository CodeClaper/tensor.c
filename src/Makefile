# Builds the tensor.c static library.
#
# Usage:
#   make          # build libtensor.a
#   make clean    # remove objects, dependencies and the archive

CC       ?= cc
AR       ?= ar
CFLAGS   ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic
CPPFLAGS ?= -I.
LDFLAGS  ?=
LDLIBS   ?= -lm

LIB  := libtensor.a
SRCS := $(wildcard *.c)
OBJS := $(SRCS:.c=.o)
DEPS := $(OBJS:.o=.d)

.PHONY: all clean

all: $(LIB)

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

clean:
	$(RM) $(OBJS) $(DEPS) $(LIB)

-include $(DEPS)
