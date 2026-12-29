#include "nn.h"
#include "nn_utils.h"
#include <stddef.h>

static TensorStatus relu_forward_impl(Module *self, Tensor **out, Tensor *input);
static void relu_destroy_impl(Module *self);
static TensorStatus sigmoid_forward_impl(Module *self, Tensor **out, Tensor *input);
static void sigmoid_destroy_impl(Module *self);

static const ModuleOps relu_module_ops = {
    relu_forward_impl,
    relu_destroy_impl
};

static const ModuleOps sigmoid_module_ops = {
    sigmoid_forward_impl,
    sigmoid_destroy_impl
};

TensorStatus relu_forward(ReLU *relu, Tensor **out, Tensor *input) {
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

TensorStatus relu_init(ReLU *relu, Module *module) {
    if (!relu || !module) return TENSOR_ERR_NULL_PTR;
    relu->reserved = 0;
    module->ops = &relu_module_ops;
    module->impl = relu;
    return TENSOR_OK;
}

void relu_destroy(ReLU *relu) {
    if (!relu) return;
    relu->reserved = 0;
}

TensorStatus sigmoid_forward(Sigmoid *sigmoid, Tensor **out, Tensor *input) {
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

TensorStatus sigmoid_init(Sigmoid *sigmoid, Module *module) {
    if (!sigmoid || !module) return TENSOR_ERR_NULL_PTR;
    sigmoid->reserved = 0;
    module->ops = &sigmoid_module_ops;
    module->impl = sigmoid;
    return TENSOR_OK;
}

void sigmoid_destroy(Sigmoid *sigmoid) {
    if (!sigmoid) return;
    sigmoid->reserved = 0;
}

static TensorStatus relu_forward_impl(Module *self, Tensor **out, Tensor *input) {
    return relu_forward((ReLU *)self->impl, out, input);
}

static void relu_destroy_impl(Module *self) {
    relu_destroy((ReLU *)self->impl);
}

static TensorStatus sigmoid_forward_impl(Module *self, Tensor **out, Tensor *input) {
    return sigmoid_forward((Sigmoid *)self->impl, out, input);
}

static void sigmoid_destroy_impl(Module *self) {
    sigmoid_destroy((Sigmoid *)self->impl);
}
