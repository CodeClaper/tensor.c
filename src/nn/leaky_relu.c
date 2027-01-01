#include <stddef.h>
#include <stdlib.h>
#include "module.h"
#include "../tensorce_ops.h"

typedef struct LeakyReLU {
    float negative_slope;
    bool inplace;
} LeakyReLU;

static Module *leaky_relu_init_impl(const ModuleArgs args);
static TensorStatus leaky_relu_forward_impl(Module *self, Tensor **out, Tensor *input, ...);
static void leaky_relu_destroy_impl(Module *self);

const ModuleOps leaky_relu_module_ops = {
    .init = leaky_relu_init_impl,
    .forward = leaky_relu_forward_impl,
    .backward = NULL,
    .destroy = leaky_relu_destroy_impl
};

static Module *leaky_relu_init_impl(const ModuleArgs args) {
    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    LeakyReLU *leaky_relu = (LeakyReLU *)calloc(1, sizeof(LeakyReLU));
    if (!leaky_relu) {
        free(module);
        return NULL;
    }

    leaky_relu->negative_slope = args.leaky_relu.negative_slope;
    leaky_relu->inplace = args.leaky_relu.inplace;
    module->type = MODULE_LEAKY_RELU;
    module->ops = &leaky_relu_module_ops;
    module->impl = leaky_relu;
    return module;
}

static TensorStatus leaky_relu_forward(LeakyReLU *leaky_relu, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!leaky_relu || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    return tensor_leaky_relu(out, input, leaky_relu->negative_slope, leaky_relu->inplace);
}

static void leaky_relu_destroy(LeakyReLU *leaky_relu) {
    if (!leaky_relu) return;
    leaky_relu->negative_slope = 1.0f;
    leaky_relu->inplace = false;
}

static TensorStatus leaky_relu_forward_impl(Module *self, Tensor **out, Tensor *input, ...) {
    return leaky_relu_forward((LeakyReLU *)self->impl, out, input);
}

static void leaky_relu_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        LeakyReLU *leaky_relu = (LeakyReLU *)self->impl;
        leaky_relu_destroy(leaky_relu);
        free(leaky_relu);
        self->impl = NULL;
    }
    free(self);
}
