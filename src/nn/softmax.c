#include "module.h"
#include "nn_utils.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct Softmax {
    i32 dim;
} Softmax;

static TensorStatus softmax_forward_impl(Module *self, Tensor **out, Tensor *input);
static void softmax_destroy_impl(Module *self);
static void softmax_factory_destroy_impl(Module *self);
static Module softmax_create(const ModuleArgs args);
static TensorStatus softmax_init(Softmax *softmax, Module *module, i32 dim);

const ModuleOps softmax_module_ops = {
    softmax_create,
    softmax_forward_impl,
    softmax_destroy_impl
};

const ModuleOps softmax_factory_module_ops = {
    softmax_create,
    softmax_forward_impl,
    softmax_factory_destroy_impl
};

static Module softmax_create(const ModuleArgs args) {
    Module module = {0};
    module.type = MODULE_SOFTMAX;

    Softmax *softmax = (Softmax *)calloc(1, sizeof(Softmax));
    if (!softmax) return module;

    if (softmax_init(softmax, &module, args.softmax.dim) != TENSOR_OK) {
        free(softmax);
        Module empty = {0};
        empty.type = MODULE_SOFTMAX;
        return empty;
    }

    module.ops = &softmax_factory_module_ops;
    return module;
}

static TensorStatus softmax_forward_cpu(Tensor *input, i64 axis, Tensor **out) {
    Tensor *result = NULL;
    TensorStatus status = tensor_create(&result, input->dtype, input->ndim,
                                        input->shape, CPU);
    if (status != TENSOR_OK) return status;
    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    i64 dim_size = input->shape[axis];
    size_t inner = 1;
    for (i64 d = axis + 1; d < input->ndim; ++d) {
        inner *= (size_t)input->shape[d];
    }
    size_t outer = input->numel / ((size_t)dim_size * inner);

    size_t elem_size = dtype_size(input->dtype);
    const char *in_base = (const char *)input->storage->data_ptr + input->offset * elem_size;
    char *out_base = (char *)result->storage->data_ptr;

    for (size_t o = 0; o < outer; ++o) {
        for (size_t j = 0; j < inner; ++j) {
            size_t first = o * (size_t)dim_size * inner + j;
            float max_value = nn_load_float(in_base, input->dtype, first);
            for (i64 k = 1; k < dim_size; ++k) {
                float v = nn_load_float(in_base, input->dtype,
                                        first + (size_t)k * inner);
                if (v > max_value) max_value = v;
            }

            float sum = 0.0f;
            for (i64 k = 0; k < dim_size; ++k) {
                size_t idx = first + (size_t)k * inner;
                float v = nn_load_float(in_base, input->dtype, idx);
                sum += expf(v - max_value);
            }

            for (i64 k = 0; k < dim_size; ++k) {
                size_t idx = first + (size_t)k * inner;
                float v = nn_load_float(in_base, input->dtype, idx);
                nn_store_float(out_base, input->dtype, idx, expf(v - max_value) / sum);
            }
        }
    }

    *out = result;
    return TENSOR_OK;
}

static TensorStatus softmax_forward(Softmax *softmax, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!softmax || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    if (!nn_is_float_dtype(input->dtype)) return TENSOR_ERR_UNSUPPORTED;
    if (input->ndim <= 0) return TENSOR_ERR_INVALID_DIM;

    i64 axis = (i64)softmax->dim;
    if (axis < 0) axis += input->ndim;
    if (axis < 0 || axis >= input->ndim) return TENSOR_ERR_INVALID_DIM;

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(input, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    bool input_owned = false;
    Tensor *input_cpu = NULL;
    Tensor *result = NULL;

    status = nn_to_cpu(input, &input_cpu, &input_owned);
    if (status != TENSOR_OK) return status;

    status = softmax_forward_cpu(input_cpu, axis, &result);
    if (input_owned) tensor_free(input_cpu);
    if (status != TENSOR_OK) return status;

    return nn_from_cpu(out, result, input->device);
}

static TensorStatus softmax_init(Softmax *softmax, Module *module, i32 dim) {
    if (!softmax || !module) return TENSOR_ERR_NULL_PTR;
    memset(softmax, 0, sizeof(*softmax));
    memset(module, 0, sizeof(*module));
    module->type = MODULE_SOFTMAX;
    softmax->dim = dim;
    module->ops = &softmax_module_ops;
    module->impl = softmax;
    return TENSOR_OK;
}

static void softmax_destroy(Softmax *softmax) {
    if (!softmax) return;
    softmax->dim = -1;
}

static TensorStatus softmax_forward_impl(Module *self, Tensor **out, Tensor *input) {
    return softmax_forward((Softmax *)self->impl, out, input);
}

static void softmax_destroy_impl(Module *self) {
    softmax_destroy((Softmax *)self->impl);
}

static void softmax_factory_destroy_impl(Module *self) {
    Softmax *softmax = (Softmax *)self->impl;
    softmax_destroy(softmax);
    free(softmax);
}
