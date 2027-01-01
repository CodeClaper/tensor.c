#include <stddef.h>
#include <stdlib.h>
#include "module.h"
#include "../tensor_core.h"

typedef struct Sequential {
    Module **modules;
    i64 count;
} Sequential;

static Module *sequential_init_impl(const ModuleArgs args);
static TensorStatus sequential_forward_impl(Module *self, Tensor **out, Tensor *input, ...);
static void sequential_destroy_impl(Module *self);

const ModuleOps sequential_module_ops = {
    .init = sequential_init_impl,
    .forward = sequential_forward_impl,
    .backward = NULL,
    .destroy = sequential_destroy_impl
};

static Module *sequential_init_impl(const ModuleArgs args) {
    Module **modules = args.sequential.modules;
    i64 count = args.sequential.count;
    if (!modules || count <= 0) return NULL;

    for (i64 i = 0; i < count; ++i) {
        Module *child = modules[i];
        if (!child || !child->ops || !child->ops->forward) return NULL;
    }

    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    Sequential *sequential = (Sequential *)calloc(1, sizeof(Sequential));
    if (!sequential) {
        free(module);
        return NULL;
    }

    sequential->modules = (Module **)calloc((size_t)count, sizeof(Module *));
    if (!sequential->modules) {
        free(sequential);
        free(module);
        return NULL;
    }
    for (i64 i = 0; i < count; ++i) {
        sequential->modules[i] = modules[i];
    }
    sequential->count = count;

    module->type = MODULE_SEQUENTIAL;
    module->ops = &sequential_module_ops;
    module->impl = sequential;
    return module;
}

static TensorStatus sequential_forward(Sequential *sequential, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!sequential || !sequential->modules || sequential->count <= 0 ||
        !input || !input->storage) {
        return TENSOR_ERR_NULL_PTR;
    }

    Tensor *current = input;
    Tensor *owned = NULL;

    for (i64 i = 0; i < sequential->count; ++i) {
        Tensor *next = NULL;
        TensorStatus status = sequential->modules[i]->ops->forward(sequential->modules[i], &next, current);
        if (status != TENSOR_OK) {
            if (owned) tensor_free(owned);
            return status;
        }
        if (next != current) {
            if (owned) tensor_free(owned);
            owned = next;
        }
        current = next;
    }

    *out = current;
    return TENSOR_OK;
}

static void sequential_destroy(Sequential *sequential) {
    if (!sequential) return;
    if (sequential->modules) {
        for (i64 i = sequential->count; i-- > 0; ) {
            Module *child = sequential->modules[i];
            if (child && child->ops && child->ops->destroy) {
                child->ops->destroy(child);
            }
        }
        free(sequential->modules);
        sequential->modules = NULL;
    }
    sequential->count = 0;
}

static TensorStatus sequential_forward_impl(Module *self, Tensor **out, Tensor *input, ...) {
    return sequential_forward((Sequential *)self->impl, out, input);
}

static void sequential_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        Sequential *sequential = (Sequential *)self->impl;
        sequential_destroy(sequential);
        free(sequential);
        self->impl = NULL;
    }
    free(self);
}
