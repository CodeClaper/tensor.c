#include <stddef.h>
#include <stdlib.h>
#include "module.h"
#include "nn_utils.h"

typedef struct ReLU {
    int reserved;
} ReLU;

static Module *relu_init_impl(const ModuleArgs args);
static TensorStatus relu_forward_impl(Module *self, Tensor **out, Tensor *input);
static void relu_destroy_impl(Module *self);

const ModuleOps relu_module_ops = {
    relu_init_impl,
    relu_forward_impl,
    relu_destroy_impl
};

static Module *relu_init_impl(const ModuleArgs args) {
    (void)args;
    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    ReLU *relu = (ReLU *)calloc(1, sizeof(ReLU));
    if (!relu) {
        free(module);
        return NULL;
    }

    module->type = MODULE_RELU;
    module->ops = &relu_module_ops;
    module->impl = relu;
    return module;
}

static TensorStatus relu_forward(ReLU *relu, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!relu || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    if (input->dtype == BOOL) return TENSOR_ERR_UNSUPPORTED;

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(input, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    Tensor *zeros = NULL;
    status = nn_create_constant(&zeros, input->dtype, input->ndim,
                                input->shape, input->device, false);
    if (status != TENSOR_OK) return status;

    Tensor *result = NULL;
    status = tensor_maximum(&result, input, zeros);
    tensor_free(zeros);
    if (status != TENSOR_OK) return status;

    *out = result;
    return TENSOR_OK;
}

static void relu_destroy(ReLU *relu) {
    if (!relu) return;
    relu->reserved = 0;
}

static TensorStatus relu_forward_impl(Module *self, Tensor **out, Tensor *input) {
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
