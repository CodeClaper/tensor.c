#include "tensorce_ops.h"
#include "tensor.h"
#include "tensor_core.h"
#include "tensor_utils.h"
#include "cpu/ops_cpu.h"
#include "gpu/ops_gpu.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static TensorStatus tensor_binary_op(Tensor **out, Tensor *a, Tensor *b, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b || !a->storage || !b->storage) return TENSOR_ERR_NULL_PTR;

    if (a->dtype != b->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (a->device.type != b->device.type || a->device.index != b->device.index) return TENSOR_ERR_DEVICE_MISMATCH;

    switch (a->device.type) {
        case CPU:
            return tensor_binary_cpu_op(out, a, b, op);
        case CUDA:
            return tensor_binary_gpu_op(out, a, b, op);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

static TensorStatus tensor_unary_dispatch(Tensor **out, Tensor *a, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;

    switch (a->device.type) {
        case CPU:
            return tensor_unary_op(out, a, op);
        case CUDA:
            return tensor_unary_gpu_op(out, a, op);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_add(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_ADD);
}

TensorStatus tensor_sub(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_SUB);
}

TensorStatus tensor_mul(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_MUL);
}

TensorStatus tensor_div(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_DIV);
}

TensorStatus tensor_maximum(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_MAXIMUM);
}

TensorStatus tensor_minimum(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_MINIMUM);
}

static TensorStatus tensor_reduce_op(Tensor **out, Tensor *a, i32 dim, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (op != TENSOR_OP_SUM && op != TENSOR_OP_MEAN) return TENSOR_ERR_UNSUPPORTED;
    if (a->dtype == BOOL) return TENSOR_ERR_UNSUPPORTED;
    if (a->ndim <= 0) return TENSOR_ERR_INVALID_DIM;

    i64 axis = (i64)dim;
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return TENSOR_ERR_INVALID_DIM;

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    i64 out_shape[TENSOR_MAX_DIM] = {0};
    for (i64 d = 0; d < a->ndim; ++d) {
        if (d < axis) out_shape[d] = a->shape[d];
        else if (d > axis) out_shape[d - 1] = a->shape[d];
    }

    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, a->ndim - 1, out_shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    switch (a->device.type) {
        case CPU:
            status = tensor_reduce_cpu_op(result, a, axis, op);
            break;
        case CUDA:
            status = tensor_reduce_gpu_op(result, a, axis, op);
            break;
        default:
            status = TENSOR_ERR_UNSUPPORTED;
            break;
    }

    if (status != TENSOR_OK) {
        tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}

TensorStatus tensor_sum(Tensor **out, Tensor *a, i32 dim) {
    return tensor_reduce_op(out, a, dim, TENSOR_OP_SUM);
}

TensorStatus tensor_mean(Tensor **out, Tensor *a, i32 dim) {
    return tensor_reduce_op(out, a, dim, TENSOR_OP_MEAN);
}

TensorStatus tensor_softmax(Tensor **out, Tensor *a, i32 dim) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->dtype != FLOAT32 && a->dtype != FLOAT16 && a->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (a->ndim <= 0) return TENSOR_ERR_INVALID_DIM;

    i64 axis = (i64)dim;
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return TENSOR_ERR_INVALID_DIM;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, a->ndim, a->shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    switch (a->device.type) {
        case CPU:
            status = tensor_softmax_cpu_op(result, a, axis);
            break;
        case CUDA:
            status = tensor_softmax_gpu_op(result, a, axis);
            break;
        default:
            status = TENSOR_ERR_UNSUPPORTED;
            break;
    }

    if (status != TENSOR_OK) {
        tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}

TensorStatus tensor_relu(Tensor **out, Tensor *a, bool inplace) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->dtype == BOOL) return TENSOR_ERR_UNSUPPORTED;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    if (inplace) {
        result = a;
    } else {
        status = tensor_create(&result, a->dtype, a->ndim, a->shape, a->device.type);
        if (status != TENSOR_OK) return status;
    }

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    switch (a->device.type) {
        case CPU:
            status = tensor_relu_cpu_op(result, a);
            break;
        case CUDA:
            status = tensor_relu_gpu_op(result, a);
            break;
        default:
            status = TENSOR_ERR_UNSUPPORTED;
            break;
    }

    if (status != TENSOR_OK) {
        if (!inplace) tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}

TensorStatus tensor_leaky_relu(Tensor **out, Tensor *a, float negative_slope, bool inplace) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->dtype != FLOAT32 && a->dtype != FLOAT16 && a->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    if (inplace) {
        result = a;
    } else {
        status = tensor_create(&result, a->dtype, a->ndim, a->shape, a->device.type);
        if (status != TENSOR_OK) return status;
    }

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    switch (a->device.type) {
        case CPU:
            status = tensor_leaky_relu_cpu_op(result, a, negative_slope);
            break;
        case CUDA:
            status = tensor_leaky_relu_gpu_op(result, a, negative_slope);
            break;
        default:
            status = TENSOR_ERR_UNSUPPORTED;
            break;
    }

    if (status != TENSOR_OK) {
        if (!inplace) tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}

TensorStatus tensor_neg(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_NEG);
}

TensorStatus tensor_exp(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_EXP);
}

TensorStatus tensor_sqrt(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_SQRT);
}

TensorStatus tensor_sin(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_SIN);
}

TensorStatus tensor_cos(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_COS);
}

TensorStatus tensor_matmat(Tensor **out, Tensor *a, Tensor *b) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b || !a->storage || !b->storage) return TENSOR_ERR_NULL_PTR;

    if (a->dtype != b->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (a->device.type != b->device.type || a->device.index != b->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (a->ndim != 2 || b->ndim != 2) return TENSOR_ERR_SHAPE_MISMATCH;
    if (a->shape[1] != b->shape[0]) return TENSOR_ERR_SHAPE_MISMATCH;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0 || a->dtype == BOOL) return TENSOR_ERR_UNSUPPORTED;

    bool a_contiguous = false;
    bool b_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    status = tensor_is_contiguous(b, &b_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous || !b_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    if (a->numel > 0 && (!a->storage->data_ptr || !b->storage->data_ptr)) {
        return TENSOR_ERR_NULL_PTR;
    }

    i64 out_shape[2] = {a->shape[0], b->shape[1]};
    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, 2, out_shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    switch (a->device.type) {
        case CPU:
            status = tensor_matmat_cpu_op(result, a, b);
            break;
        case CUDA:
            status = tensor_matmat_gpu_op(result, a, b);
            break;
        default:
            status = TENSOR_ERR_UNSUPPORTED;
            break;
    }

    if (status != TENSOR_OK) {
        tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}


TensorStatus tensor_addmm(Tensor **out, Tensor *a, Tensor *b, Tensor *c, double beta, double alpha) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b || !c || !a->storage || !b->storage || !c->storage) {
        return TENSOR_ERR_NULL_PTR;
    }

    if (a->dtype != b->dtype || a->dtype != c->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (a->device.type != b->device.type || a->device.index != b->device.index ||
        a->device.type != c->device.type || a->device.index != c->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (a->ndim != 2 || b->ndim != 2 || c->ndim != 2) return TENSOR_ERR_SHAPE_MISMATCH;
    if (a->shape[1] != b->shape[0]) return TENSOR_ERR_SHAPE_MISMATCH;
    if (c->shape[0] != a->shape[0] || c->shape[1] != b->shape[1]) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0 || a->dtype == BOOL) return TENSOR_ERR_UNSUPPORTED;

    bool a_contiguous = false;
    bool b_contiguous = false;
    bool c_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    status = tensor_is_contiguous(b, &b_contiguous);
    if (status != TENSOR_OK) return status;
    status = tensor_is_contiguous(c, &c_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous || !b_contiguous || !c_contiguous) {
        return TENSOR_ERR_NOT_CONTIGUOUS;
    }

    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (b->numel > 0 && !b->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (c->numel > 0 && !c->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    i64 out_shape[2] = {a->shape[0], b->shape[1]};
    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, 2, out_shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    switch (a->device.type) {
        case CPU:
            status = tensor_addmm_cpu_op(result, a, b, c, beta, alpha);
            break;
        case CUDA:
            status = tensor_addmm_gpu_op(result, a, b, c, beta, alpha);
            break;
        default:
            status = TENSOR_ERR_UNSUPPORTED;
            break;
    }

    if (status != TENSOR_OK) {
        tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}

static bool tensor_layer_norm_is_float_dtype(DType dtype) {
    return dtype == FLOAT32 || dtype == FLOAT16 || dtype == BFLOAT16;
}

static TensorStatus tensor_layer_norm_check_affine(Tensor *param, const char *name,
                                                   i64 ndim, const i64 *shape,
                                                   size_t numel, Tensor *a) {
    (void)name;
    if (!param) return TENSOR_OK;
    if (!param->storage) return TENSOR_ERR_NULL_PTR;
    if (param->dtype != a->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (param->device.type != a->device.type || param->device.index != a->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (param->ndim != ndim) return TENSOR_ERR_SHAPE_MISMATCH;
    for (i64 d = 0; d < ndim; ++d) {
        if (param->shape[d] != shape[d]) return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (param->numel != numel) return TENSOR_ERR_SHAPE_MISMATCH;

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(param, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    if (param->numel > 0 && !param->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    return TENSOR_OK;
}

TensorStatus tensor_layer_norm(Tensor **out, Tensor *a, i64 normalized_ndim,
                               i64 *normalized_shape, Tensor *weight,
                               Tensor *bias, float eps) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (!tensor_layer_norm_is_float_dtype(a->dtype)) return TENSOR_ERR_UNSUPPORTED;
    if (normalized_ndim <= 0 || normalized_ndim > a->ndim || !normalized_shape) {
        return TENSOR_ERR_INVALID_DIM;
    }

    size_t norm_size = 1;
    i64 first_norm_dim = a->ndim - normalized_ndim;
    for (i64 d = 0; d < normalized_ndim; ++d) {
        if (normalized_shape[d] <= 0) return TENSOR_ERR_INVALID_DIM;
        if (a->shape[first_norm_dim + d] != normalized_shape[d]) {
            return TENSOR_ERR_SHAPE_MISMATCH;
        }
        if ((size_t)normalized_shape[d] > SIZE_MAX / norm_size) {
            return TENSOR_ERR_INVALID_DIM;
        }
        norm_size *= (size_t)normalized_shape[d];
    }

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    status = tensor_layer_norm_check_affine(weight, "weight", normalized_ndim,
                                            normalized_shape, norm_size, a);
    if (status != TENSOR_OK) return status;
    status = tensor_layer_norm_check_affine(bias, "bias", normalized_ndim,
                                            normalized_shape, norm_size, a);
    if (status != TENSOR_OK) return status;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, a->ndim, a->shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }
    if (!result->storage || !result->storage->data_ptr) {
        tensor_free(result);
        return TENSOR_ERR_NULL_PTR;
    }

    i64 groups = (i64)(a->numel / norm_size);
    switch (a->device.type) {
        case CPU:
            status = tensor_layer_norm_cpu_op(result, a, weight, bias, groups, (i64)norm_size, eps);
            break;
        case CUDA:
            status = tensor_layer_norm_gpu_op(result, a, weight, bias, groups, (i64)norm_size, eps);
            break;
        default:
            status = TENSOR_ERR_UNSUPPORTED;
            break;
    }

    if (status != TENSOR_OK) {
        tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}
TensorStatus tensor_rsm_norm(Tensor **out, Tensor *a, i64 normalized_ndim,
                             i64 *normalized_shape, Tensor *weight, float eps) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (!tensor_layer_norm_is_float_dtype(a->dtype)) return TENSOR_ERR_UNSUPPORTED;
    if (normalized_ndim <= 0 || normalized_ndim > a->ndim || !normalized_shape) {
        return TENSOR_ERR_INVALID_DIM;
    }

    size_t norm_size = 1;
    i64 first_norm_dim = a->ndim - normalized_ndim;
    for (i64 d = 0; d < normalized_ndim; ++d) {
        if (normalized_shape[d] <= 0) return TENSOR_ERR_INVALID_DIM;
        if (a->shape[first_norm_dim + d] != normalized_shape[d]) {
            return TENSOR_ERR_SHAPE_MISMATCH;
        }
        if ((size_t)normalized_shape[d] > SIZE_MAX / norm_size) {
            return TENSOR_ERR_INVALID_DIM;
        }
        norm_size *= (size_t)normalized_shape[d];
    }

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    status = tensor_layer_norm_check_affine(weight, "weight", normalized_ndim,
                                            normalized_shape, norm_size, a);
    if (status != TENSOR_OK) return status;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, a->ndim, a->shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }
    if (!result->storage || !result->storage->data_ptr) {
        tensor_free(result);
        return TENSOR_ERR_NULL_PTR;
    }

    i64 groups = (i64)(a->numel / norm_size);
    switch (a->device.type) {
        case CPU:
            status = tensor_rsm_norm_cpu_op(result, a, weight, groups, (i64)norm_size, eps);
            break;
        case CUDA:
            status = tensor_rsm_norm_gpu_op(result, a, weight, groups, (i64)norm_size, eps);
            break;
        default:
            status = TENSOR_ERR_UNSUPPORTED;
            break;
    }

    if (status != TENSOR_OK) {
        tensor_free(result);
        return status;
    }

    *out = result;
    return TENSOR_OK;
}
