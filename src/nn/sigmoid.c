#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "module.h"
#include "nn_utils.h"

typedef struct Sigmoid {
    int reserved;
} Sigmoid;

static TensorStatus sigmoid_init(Sigmoid *sigmoid, Module *module);
static TensorStatus sigmoid_forward_impl(Module *self, Tensor **out, Tensor *input);
static void sigmoid_destroy_impl(Module *self);
static Module *sigmoid_create(const ModuleArgs args);

const ModuleOps sigmoid_module_ops = {
    sigmoid_create,
    sigmoid_forward_impl,
    sigmoid_destroy_impl
};

static Module *sigmoid_create(const ModuleArgs args) {
    (void)args;
    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    module->type = MODULE_SIGMOID;

    Sigmoid *sigmoid = (Sigmoid *)calloc(1, sizeof(Sigmoid));
    if (!sigmoid) {
        free(module);
        return NULL;
    }

    if (sigmoid_init(sigmoid, module) != TENSOR_OK) {
        free(sigmoid);
        free(module);
        return NULL;
    }

    return module;
}

static TensorStatus sigmoid_forward(Sigmoid *sigmoid, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!sigmoid || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    if (!nn_is_float_dtype(input->dtype)) return TENSOR_ERR_UNSUPPORTED;

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(input, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    Tensor *ones = NULL;
    Tensor *neg = NULL;
    Tensor *ex = NULL;
    Tensor *denom = NULL;
    Tensor *result = NULL;

    status = nn_create_constant(&ones, input->dtype, input->ndim,
                                input->shape, input->device, true);
    if (status != TENSOR_OK) goto cleanup;

    status = tensor_neg(&neg, input);
    if (status != TENSOR_OK) goto cleanup;

    status = tensor_exp(&ex, neg);
    if (status != TENSOR_OK) goto cleanup;

    status = tensor_add(&denom, ex, ones);
    if (status != TENSOR_OK) goto cleanup;

    status = tensor_div(&result, ones, denom);

cleanup:
    if (denom) tensor_free(denom);
    if (ex) tensor_free(ex);
    if (neg) tensor_free(neg);
    if (ones) tensor_free(ones);
    if (status != TENSOR_OK) return status;

    *out = result;
    return TENSOR_OK;
}

static TensorStatus sigmoid_init(Sigmoid *sigmoid, Module *module) {
    if (!sigmoid || !module) return TENSOR_ERR_NULL_PTR;
    memset(sigmoid, 0, sizeof(*sigmoid));
    memset(module, 0, sizeof(*module));
    module->type = MODULE_SIGMOID;
    sigmoid->reserved = 0;
    module->ops = &sigmoid_module_ops;
    module->impl = sigmoid;
    return TENSOR_OK;
}

static void sigmoid_destroy(Sigmoid *sigmoid) {
    if (!sigmoid) return;
    sigmoid->reserved = 0;
}

static TensorStatus sigmoid_forward_impl(Module *self, Tensor **out, Tensor *input) {
    return sigmoid_forward((Sigmoid *)self->impl, out, input);
}

static void sigmoid_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        Sigmoid *sigmoid = (Sigmoid *)self->impl;
        sigmoid_destroy(sigmoid);
        free(sigmoid);
        self->impl = NULL;
    }
    free(self);
}
