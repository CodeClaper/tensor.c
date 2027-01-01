#include <stddef.h>
#include <stdlib.h>
#include "module.h"
#include "nn_utils.h"
#include "../tensorce_ops.h"

typedef struct RsmNorm {
    i64 normalized_ndim;
    i64 normalized_shape[TENSOR_MAX_DIM];
    float eps;
    bool elementwise_affine;
    Device device;
    Tensor *weight;
} RsmNorm;

static Module *rsm_norm_init_impl(const ModuleArgs args);
static TensorStatus rsm_norm_forward_impl(Module *self, Tensor **out, Tensor *input, ...);
static void rsm_norm_destroy_impl(Module *self);

const ModuleOps rms_norm_module_ops = {
    .init = rsm_norm_init_impl,
    .forward = rsm_norm_forward_impl,
    .backward = NULL,
    .destroy = rsm_norm_destroy_impl
};

const ModuleOps rsm_norm_module_ops = {
    .init = rsm_norm_init_impl,
    .forward = rsm_norm_forward_impl,
    .backward = NULL,
    .destroy = rsm_norm_destroy_impl
};

static void rsm_norm_free_params(RsmNorm *rsm_norm) {
    if (rsm_norm->weight) {
        tensor_free(rsm_norm->weight);
        rsm_norm->weight = NULL;
    }
}

static TensorStatus rsm_norm_ensure_params(RsmNorm *rsm_norm, Tensor *input) {
    if (!rsm_norm->elementwise_affine) return TENSOR_OK;
    if (rsm_norm->weight &&
        rsm_norm->weight->dtype == input->dtype &&
        nn_device_equal(rsm_norm->weight->device, input->device)) {
        return TENSOR_OK;
    }

    rsm_norm_free_params(rsm_norm);

    return nn_create_constant(&rsm_norm->weight, input->dtype,
                              rsm_norm->normalized_ndim,
                              rsm_norm->normalized_shape,
                              input->device, true);
}

static Module *rsm_norm_init_impl(const ModuleArgs args) {
    i64 normalized_ndim = args.rms_norm.normalized_ndim;
    i64 *normalized_shape = args.rms_norm.normalized_shape;
    if (normalized_ndim <= 0 || normalized_ndim > TENSOR_MAX_DIM) return NULL;
    if (!normalized_shape) return NULL;
    for (i64 d = 0; d < normalized_ndim; ++d) {
        if (normalized_shape[d] <= 0) return NULL;
    }
    if (!nn_is_supported_device(args.rms_norm.device)) return NULL;

    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    RsmNorm *rsm_norm = (RsmNorm *)calloc(1, sizeof(RsmNorm));
    if (!rsm_norm) {
        free(module);
        return NULL;
    }

    rsm_norm->normalized_ndim = normalized_ndim;
    for (i64 d = 0; d < normalized_ndim; ++d) {
        rsm_norm->normalized_shape[d] = normalized_shape[d];
    }
    rsm_norm->eps = args.rms_norm.eps;
    rsm_norm->elementwise_affine = args.rms_norm.elementwise_affine;
    rsm_norm->device = args.rms_norm.device;

    module->type = MODULE_RMS_NORM;
    module->ops = &rms_norm_module_ops;
    module->impl = rsm_norm;
    return module;
}

static TensorStatus rsm_norm_forward(RsmNorm *rsm_norm, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!rsm_norm || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    if (!nn_device_equal(rsm_norm->device, input->device)) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }

    TensorStatus status = rsm_norm_ensure_params(rsm_norm, input);
    if (status != TENSOR_OK) return status;

    return tensor_rsm_norm(out, input, rsm_norm->normalized_ndim,
                           rsm_norm->normalized_shape,
                           rsm_norm->weight, rsm_norm->eps);
}

static void rsm_norm_destroy(RsmNorm *rsm_norm) {
    if (!rsm_norm) return;
    rsm_norm_free_params(rsm_norm);
    rsm_norm->eps = 1e-5f;
}

static TensorStatus rsm_norm_forward_impl(Module *self, Tensor **out, Tensor *input, ...) {
    if (!self || !self->impl) return TENSOR_ERR_NULL_PTR;
    return rsm_norm_forward((RsmNorm *)self->impl, out, input);
}

static void rsm_norm_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        RsmNorm *rsm_norm = (RsmNorm *)self->impl;
        rsm_norm_destroy(rsm_norm);
        free(rsm_norm);
        self->impl = NULL;
    }
    free(self);
}
