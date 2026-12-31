#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "module.h"
#include "nn_utils.h"
#include "../tensor.h"
#include "../tensor_core.h"
#include "../tensor_view.h"

typedef struct Linear {
    Tensor *weight;
    Tensor *bias;
} Linear;

static Module *linear_init_impl(const ModuleArgs args);
static TensorStatus linear_forward_impl(Module *self, Tensor **out, Tensor *input);
static void linear_destroy_impl(Module *self);
static TensorStatus linear_forward_device(Tensor *weight, Tensor *bias, Tensor *input, Tensor **out);

const ModuleOps linear_module_ops = {
    linear_init_impl,
    linear_forward_impl,
    linear_destroy_impl
};

static TensorStatus linear_forward_device(Tensor *weight, Tensor *bias, Tensor *input, Tensor **out) {
    i64 in_features = input->shape[input->ndim - 1];
    i64 out_features = weight->shape[0];
    i64 out_shape[TENSOR_MAX_DIM] = {0};
    for (i64 d = 0; d < input->ndim; ++d)
        out_shape[d] = input->shape[d];
    out_shape[input->ndim - 1] = out_features;

    if (input->numel == 0) {
        Tensor *empty = NULL;
        TensorStatus status = tensor_create(&empty, input->dtype, input->ndim, out_shape, input->device.type);
        if (status != TENSOR_OK) return status;
        *out = empty;
        return TENSOR_OK;
    }

    TensorStatus status = TENSOR_OK;
    Tensor *input_2d      = NULL;
    Tensor *weight_t      = NULL;
    Tensor *weight_tc     = NULL;
    Tensor *bias_expanded = NULL;
    Tensor *bias_mat      = NULL;
    Tensor *mm            = NULL;
    Tensor *result        = NULL;

    i64 rows = (i64)(input->numel / (size_t)in_features);
    i64 input_shape[2] = {rows, in_features};
    i64 bias_shape[2] = {rows, out_features};

    status = tensor_view(&input_2d, input, 2, input_shape);
    if (status != TENSOR_OK) goto cleanup;
    status = tensor_transpose(&weight_t, weight, 0, 1);
    if (status != TENSOR_OK) goto cleanup;
    status = tensor_contiguous(&weight_tc, weight_t);
    if (status != TENSOR_OK) goto cleanup;

    if (bias) {
        status = tensor_expand(&bias_expanded, bias, 2, bias_shape);
        if (status != TENSOR_OK) goto cleanup;
        status = tensor_contiguous(&bias_mat, bias_expanded);
        if (status != TENSOR_OK) goto cleanup;
        if (bias_mat == bias_expanded) {
            bias_expanded = NULL;
        } else {
            tensor_free(bias_expanded);
            bias_expanded = NULL;
        }
    } else {
        Tensor *bias_cpu = NULL;
        status = tensor_create_zeros(&bias_cpu, input->dtype, 2, bias_shape, CPU);
        if (status != TENSOR_OK) goto cleanup;
        if (nn_device_equal(input->device, bias_cpu->device)) {
            bias_mat = bias_cpu;
        } else {
            status = tensor_to_device(&bias_mat, bias_cpu, input->device);
            tensor_free(bias_cpu);
            if (status != TENSOR_OK) goto cleanup;
        }
    }

    status = tensor_addmm(&mm, input_2d, weight_tc, bias_mat, 1.0, 1.0);
    if (status != TENSOR_OK) goto cleanup;

    if (input->ndim == 2) {
        result = mm;
        mm = NULL;
    } else {
        status = tensor_view(&result, mm, input->ndim, out_shape);
        if (status != TENSOR_OK) goto cleanup;
    }

cleanup:
    if (mm) tensor_free(mm);
    if (bias_expanded) tensor_free(bias_expanded);
    if (bias_mat) tensor_free(bias_mat);
    if (weight_tc && weight_tc != weight_t) tensor_free(weight_tc);
    if (weight_t) tensor_free(weight_t);
    if (input_2d) tensor_free(input_2d);
    if (status != TENSOR_OK) {
        if (result) tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}

static TensorStatus linear_forward(Linear *linear, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!linear || !linear->weight || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    if (!linear->weight->storage) return TENSOR_ERR_NULL_PTR;
    if (linear->bias && !linear->bias->storage) return TENSOR_ERR_NULL_PTR;

    if (!nn_is_float_dtype(input->dtype)) return TENSOR_ERR_UNSUPPORTED;
    if (linear->weight->dtype != input->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (linear->bias && linear->bias->dtype != input->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (!nn_device_equal(linear->weight->device, input->device)) return TENSOR_ERR_DEVICE_MISMATCH;
    if (linear->bias && !nn_device_equal(linear->bias->device, input->device)) return TENSOR_ERR_DEVICE_MISMATCH;

    if (input->ndim <= 0) return TENSOR_ERR_INVALID_DIM;
    if (linear->weight->ndim != 2) return TENSOR_ERR_SHAPE_MISMATCH;
    i64 in_features = input->shape[input->ndim - 1];
    i64 out_features = linear->weight->shape[0];
    if (in_features <= 0 || out_features <= 0) return TENSOR_ERR_INVALID_DIM;
    if (linear->weight->shape[1] != in_features) return TENSOR_ERR_SHAPE_MISMATCH;
    if (linear->bias) {
        if (linear->bias->ndim != 1 || linear->bias->shape[0] != out_features) {
            return TENSOR_ERR_SHAPE_MISMATCH;
        }
    }

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(input, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    status = tensor_is_contiguous(linear->weight, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    if (linear->bias) {
        status = tensor_is_contiguous(linear->bias, &contiguous);
        if (status != TENSOR_OK) return status;
        if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    }

    Tensor *result = NULL;
    status = linear_forward_device(linear->weight, linear->bias, input, &result);
    if (status != TENSOR_OK) return status;

    *out = result;
    return TENSOR_OK;
}

static void linear_destroy(Linear *linear) {
    if (!linear) return;
    if (linear->weight) {
        tensor_free(linear->weight);
        linear->weight = NULL;
    }
    if (linear->bias) {
        tensor_free(linear->bias);
        linear->bias = NULL;
    }
}

static Module* linear_init_impl(const ModuleArgs args) {
    i64 in_features = args.linear.in_features;
    i64 out_features = args.linear.out_features;
    Device device = args.linear.device;
    if (in_features <= 0 || out_features <= 0) return NULL;
    if (!nn_is_supported_device(device)) return NULL;

    i64 weight_shape[2] = {out_features, in_features};
    i64 bias_shape[1] = {out_features};

    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    Linear *linear = (Linear *)calloc(1, sizeof(Linear));
    if (!linear) { free(module);  return NULL; }
    memset(linear, 0, sizeof(*linear));
    memset(module, 0, sizeof(*module));
    module->type = MODULE_LINEAR;
    
    TensorStatus status = nn_create_constant(&linear->weight, FLOAT32, 2, weight_shape, device, false);
    if (status != TENSOR_OK)  {
        free(linear);
        free(module);
        return NULL;
    }

    status = nn_create_constant(&linear->bias, FLOAT32, 1, bias_shape, device, false);
    if (status != TENSOR_OK) {
        linear_destroy(linear);
        free(linear);
        free(module);
        return NULL;
    }

    module->ops = &linear_module_ops;
    module->impl = linear;
    return module;
}

static TensorStatus linear_forward_impl(Module *self, Tensor **out, Tensor *input) {
    return linear_forward((Linear *)self->impl, out, input);
}

static void linear_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        Linear *linear = (Linear *)self->impl;
        linear_destroy(linear);
        free(linear);
        self->impl = NULL;
    }
    free(self);
}
