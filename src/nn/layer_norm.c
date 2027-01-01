#include <stddef.h>
#include <stdlib.h>
#include "module.h"
#include "nn_utils.h"
#include "../tensorce_ops.h"

typedef struct LayerNorm {
    i64 normalized_ndim;
    i64 normalized_shape[TENSOR_MAX_DIM];
    float eps;
    bool elementwise_affine;
    Device device;
    Tensor *weight;
    Tensor *bias;
} LayerNorm;

static Module *layer_norm_init_impl(const ModuleArgs args);
static TensorStatus layer_norm_forward_impl(Module *self, Tensor **out, Tensor *input, ...);
static void layer_norm_destroy_impl(Module *self);

const ModuleOps layer_norm_module_ops = {
    .init = layer_norm_init_impl,
    .forward = layer_norm_forward_impl,
    .backward = NULL,
    .destroy = layer_norm_destroy_impl
};

static void layer_norm_free_params(LayerNorm *layer_norm) {
    if (layer_norm->weight) {
        tensor_free(layer_norm->weight);
        layer_norm->weight = NULL;
    }
    if (layer_norm->bias) {
        tensor_free(layer_norm->bias);
        layer_norm->bias = NULL;
    }
}

static TensorStatus layer_norm_ensure_params(LayerNorm *layer_norm, Tensor *input) {
    if (!layer_norm->elementwise_affine) return TENSOR_OK;
    if (layer_norm->weight && layer_norm->bias &&
        layer_norm->weight->dtype == input->dtype &&
        nn_device_equal(layer_norm->weight->device, input->device)) {
        return TENSOR_OK;
    }

    layer_norm_free_params(layer_norm);

    TensorStatus status = nn_create_constant(&layer_norm->weight, input->dtype,
                                             layer_norm->normalized_ndim,
                                             layer_norm->normalized_shape,
                                             input->device, true);
    if (status != TENSOR_OK) return status;

    status = nn_create_constant(&layer_norm->bias, input->dtype,
                                layer_norm->normalized_ndim,
                                layer_norm->normalized_shape,
                                input->device, false);
    if (status != TENSOR_OK) {
        layer_norm_free_params(layer_norm);
        return status;
    }
    return TENSOR_OK;
}

static Module *layer_norm_init_impl(const ModuleArgs args) {
    i64 normalized_ndim = args.layer_norm.normalized_ndim;
    i64 *normalized_shape = args.layer_norm.normalized_shape;
    if (normalized_ndim <= 0 || normalized_ndim > TENSOR_MAX_DIM) return NULL;
    if (!normalized_shape) return NULL;
    for (i64 d = 0; d < normalized_ndim; ++d) {
        if (normalized_shape[d] <= 0) return NULL;
    }
    if (!nn_is_supported_device(args.layer_norm.device)) return NULL;

    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    LayerNorm *layer_norm = (LayerNorm *)calloc(1, sizeof(LayerNorm));
    if (!layer_norm) {
        free(module);
        return NULL;
    }

    layer_norm->normalized_ndim = normalized_ndim;
    for (i64 d = 0; d < normalized_ndim; ++d) {
        layer_norm->normalized_shape[d] = normalized_shape[d];
    }
    layer_norm->eps = args.layer_norm.eps;
    layer_norm->elementwise_affine = args.layer_norm.elementwise_affine;
    layer_norm->device = args.layer_norm.device;

    module->type = MODULE_LAYER_NORM;
    module->ops = &layer_norm_module_ops;
    module->impl = layer_norm;
    return module;
}

static TensorStatus layer_norm_forward(LayerNorm *layer_norm, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!layer_norm || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    if (!nn_device_equal(layer_norm->device, input->device)) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }

    TensorStatus status = layer_norm_ensure_params(layer_norm, input);
    if (status != TENSOR_OK) return status;

    return tensor_layer_norm(out, input, layer_norm->normalized_ndim,
                             layer_norm->normalized_shape,
                             layer_norm->weight, layer_norm->bias,
                             layer_norm->eps);
}

static void layer_norm_destroy(LayerNorm *layer_norm) {
    if (!layer_norm) return;
    layer_norm_free_params(layer_norm);
    layer_norm->eps = 1e-5f;
}

static TensorStatus layer_norm_forward_impl(Module *self, Tensor **out, Tensor *input, ...) {
    if (!self || !self->impl) return TENSOR_ERR_NULL_PTR;
    return layer_norm_forward((LayerNorm *)self->impl, out, input);
}

static void layer_norm_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        LayerNorm *layer_norm = (LayerNorm *)self->impl;
        layer_norm_destroy(layer_norm);
        free(layer_norm);
        self->impl = NULL;
    }
    free(self);
}
