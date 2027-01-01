#include <stddef.h>
#include <stdlib.h>
#include "module.h"
#include "../tensorce_ops.h"

typedef struct ReLU {
    bool inplace;
} ReLU;

static Module *relu_init_impl(const ModuleArgs args);
static TensorStatus relu_forward_impl(Module *self, Tensor **out, Tensor *input, ...);
static void relu_destroy_impl(Module *self);

const ModuleOps relu_module_ops = {
    .init = relu_init_impl,
    .forward = relu_forward_impl,
    .backward = NULL,
    .destroy = relu_destroy_impl
};

static Module *relu_init_impl(const ModuleArgs args) {
    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    ReLU *relu = (ReLU *)calloc(1, sizeof(ReLU));
    if (!relu) {
        free(module);
        return NULL;
    }

    relu->inplace = args.relu.inplace;
    module->type = MODULE_RELU;
    module->ops = &relu_module_ops;
    module->impl = relu;
    return module;
}

static TensorStatus relu_forward(ReLU *relu, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!relu || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    return tensor_relu(out, input, relu->inplace);
}

static void relu_destroy(ReLU *relu) {
    if (!relu) return;
    relu->inplace = false;
}

static TensorStatus relu_forward_impl(Module *self, Tensor **out, Tensor *input, ...) {
    return relu_forward((ReLU *)self->impl, out, input);
}

static void relu_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        ReLU *relu = (ReLU *)self->impl;
        relu_destroy(relu);
        free(relu);
        self->impl = NULL;
    }
    free(self);
}
