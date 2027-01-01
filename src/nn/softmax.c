#include <stddef.h>
#include <stdlib.h>
#include "module.h"
#include "../tensorce_ops.h"

typedef struct Softmax {
    i32 dim;
} Softmax;

static Module *softmax_init_impl(const ModuleArgs args);
static TensorStatus softmax_forward_impl(Module *self, Tensor **out, Tensor *input, ...);
static void softmax_destroy_impl(Module *self);

const ModuleOps softmax_module_ops = {
    .init = softmax_init_impl,
    .forward = softmax_forward_impl,
    .backward = NULL,
    .destroy = softmax_destroy_impl
};

static Module *softmax_init_impl(const ModuleArgs args) {
    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    Softmax *softmax = (Softmax *)calloc(1, sizeof(Softmax));
    if (!softmax) {
        free(module);
        return NULL;
    }

    module->type = MODULE_SOFTMAX;
    softmax->dim = args.softmax.dim;
    module->ops = &softmax_module_ops;
    module->impl = softmax;
    return module;
}

static TensorStatus softmax_forward(Softmax *softmax, Tensor **out, Tensor *input) {
    if (!softmax) return TENSOR_ERR_NULL_PTR;
    return tensor_softmax(out, input, softmax->dim);
}

static void softmax_destroy(Softmax *softmax) {
    if (!softmax) return;
    softmax->dim = -1;
}

static TensorStatus softmax_forward_impl(Module *self, Tensor **out, Tensor *input, ...) {
    return softmax_forward((Softmax *)self->impl, out, input);
}

static void softmax_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        Softmax *softmax = (Softmax *)self->impl;
        softmax_destroy(softmax);
        free(softmax);
        self->impl = NULL;
    }
    free(self);
}
