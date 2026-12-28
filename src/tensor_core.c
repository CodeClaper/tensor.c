#include "tensor_core.h"
#include "tensor.h"
#include "cpu/tensor_core_cpu.h"

TensorStatus tensor_create(Tensor **out, DType dtype, i64 ndim, i64 *shape) {
    return tensor_create_cpu(out, dtype, ndim, shape);
}

TensorStatus tensor_create_randn(Tensor **out, DType dtype, i64 ndim, i64 *shape) {
    return tensor_create_randn_cpu(out, dtype, ndim, shape);
}

TensorStatus tensor_create_zeros(Tensor **out, DType dtype, i64 ndim, i64 *shape) {
    return tensor_create_zeros_cpu(out, dtype, ndim, shape);
}

TensorStatus tensor_create_ones(Tensor **out, DType dtype, i64 ndim, i64 *shape) {
    return tensor_create_ones_cpu(out, dtype, ndim, shape);
}

TensorStatus tensor_create_from_data(Tensor **out, DType dtype, i64 ndim, i64 *shape, const void *data_ptr) {
    return tensor_create_from_data_cpu(out, dtype, ndim, shape, data_ptr);
}

TensorStatus tensor_is_contiguous(Tensor *tensor, bool *out) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = false;
    if (!tensor) return TENSOR_ERR_NULL_PTR;

    switch (tensor->device.type) {
        case CPU:
            return tensor_is_contiguous_cpu(tensor, out);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_get_ptr(Tensor *tensor, i64 *indices, void **out) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage || !tensor->storage->data_ptr) {
        return TENSOR_ERR_NULL_PTR;
    }

    switch (tensor->device.type) {
        case CPU:
            return tensor_get_ptr_cpu(tensor, indices, out);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_set_ptr(Tensor *tensor, i64 *indices, void *value) {
    if (!tensor) return TENSOR_ERR_NULL_PTR;

    switch (tensor->device.type) {
        case CPU:
            return tensor_set_ptr_cpu(tensor, indices, value);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

void tensor_free(Tensor *tensor) {
    if (!tensor) return;

    switch (tensor->device.type) {
        case CPU:
            tensor_free_cpu(tensor);
            return;
        default:
            tensor_free_cpu(tensor);
            return;
    }
}
