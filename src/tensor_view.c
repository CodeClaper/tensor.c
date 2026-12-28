#include "tensor.h"
#include "tensor_view.h"
#include "cpu/tensor_view_cpu.h"

TensorStatus tensor_contiguous(Tensor **out, Tensor *tensor) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;

    switch (tensor->device.type) {
        case CPU:
            return tensor_contiguous_cpu(out, tensor);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_reshape(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;

    switch (tensor->device.type) {
        case CPU:
            return tensor_reshape_cpu(out, tensor, new_ndim, new_shape);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_view(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;

    switch (tensor->device.type) {
        case CPU:
            return tensor_view_cpu(out, tensor, new_ndim, new_shape);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_transpose(Tensor **out, Tensor *tensor, i64 dim0, i64 dim1) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;

    switch (tensor->device.type) {
        case CPU:
            return tensor_transpose_cpu(out, tensor, dim0, dim1);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}
