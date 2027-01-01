#include "tensor_loss.h"
#include "tensor_core.h"
#include "tensor_utils.h"
#include "cpu/ops_cpu.h"
#include "gpu/ops_gpu.h"
#include <stddef.h>

static bool tensor_mse_loss_is_float_dtype(DType dtype) {
    return dtype == FLOAT32 || dtype == FLOAT16 || dtype == BFLOAT16;
}

TensorStatus tensor_mse_loss(Tensor **out, Tensor *input, Tensor *target,
                             TensorReduceKind reduce) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!input || !target || !input->storage || !target->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (input->dtype != target->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (input->device.type != target->device.type ||
        input->device.index != target->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (!tensor_mse_loss_is_float_dtype(input->dtype)) return TENSOR_ERR_UNSUPPORTED;
    if (reduce != TENSOR_REDUCE_NONE && reduce != TENSOR_REDUCE_MEAN &&
        reduce != TENSOR_REDUCE_SUM) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->ndim < 0 || input->ndim > TENSOR_MAX_DIM) return TENSOR_ERR_INVALID_DIM;
    if (input->ndim != target->ndim) return TENSOR_ERR_SHAPE_MISMATCH;
    for (i64 d = 0; d < input->ndim; ++d) {
        if (input->shape[d] != target->shape[d]) return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (input->numel != target->numel) return TENSOR_ERR_SHAPE_MISMATCH;

    bool input_contiguous = false;
    bool target_contiguous = false;
    TensorStatus status = tensor_is_contiguous(input, &input_contiguous);
    if (status != TENSOR_OK) return status;
    status = tensor_is_contiguous(target, &target_contiguous);
    if (status != TENSOR_OK) return status;
    if (!input_contiguous || !target_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    size_t ele_size = dtype_size(input->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (input->numel > 0 &&
        (!input->storage->data_ptr || !target->storage->data_ptr)) {
        return TENSOR_ERR_NULL_PTR;
    }

    Tensor *result = NULL;
     status = reduce == TENSOR_REDUCE_NONE 
            ? tensor_create(&result, input->dtype, input->ndim, input->shape, input->device.type)
            : tensor_create(&result, input->dtype, 0, NULL, input->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel > 0 && (!result->storage || !result->storage->data_ptr)) {
        tensor_free(result);
        return TENSOR_ERR_NULL_PTR;
    }

    switch (input->device.type) {
        case CPU:
            status = tensor_mse_loss_cpu_op(result, input, target, reduce);
            break;
        case CUDA:
            status = tensor_mse_loss_gpu_op(result, input, target, reduce);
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

TensorStatus tensor_mse_loss_backward(Tensor **out, Tensor *grad_input,
                                      Tensor *input, Tensor *target,
                                      TensorReduceKind reduce) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!grad_input || !input || !target ||
        !grad_input->storage || !input->storage || !target->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (input->dtype != target->dtype || input->dtype != grad_input->dtype) {
        return TENSOR_ERR_DTYPE_MISMATCH;
    }
    if (input->device.type != target->device.type ||
        input->device.index != target->device.index ||
        input->device.type != grad_input->device.type ||
        input->device.index != grad_input->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (!tensor_mse_loss_is_float_dtype(input->dtype)) return TENSOR_ERR_UNSUPPORTED;
    if (reduce != TENSOR_REDUCE_NONE && reduce != TENSOR_REDUCE_MEAN &&
        reduce != TENSOR_REDUCE_SUM) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->ndim < 0 || input->ndim > TENSOR_MAX_DIM) return TENSOR_ERR_INVALID_DIM;
    if (input->ndim != target->ndim) return TENSOR_ERR_SHAPE_MISMATCH;
    for (i64 d = 0; d < input->ndim; ++d) {
        if (input->shape[d] != target->shape[d]) return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (input->numel != target->numel) return TENSOR_ERR_SHAPE_MISMATCH;

    if (reduce == TENSOR_REDUCE_NONE) {
        if (grad_input->ndim != input->ndim || grad_input->numel != input->numel) {
            return TENSOR_ERR_SHAPE_MISMATCH;
        }
        for (i64 d = 0; d < input->ndim; ++d) {
            if (grad_input->shape[d] != input->shape[d]) return TENSOR_ERR_SHAPE_MISMATCH;
        }
    } else {
        bool scalar_shape = grad_input->ndim == 0 ||
            (grad_input->ndim == 1 && grad_input->shape[0] == 1);
        if (!scalar_shape || grad_input->numel != 1) {
            return TENSOR_ERR_SHAPE_MISMATCH;
        }
    }

    bool input_contiguous = false;
    bool target_contiguous = false;
    bool grad_contiguous = false;
    TensorStatus status = tensor_is_contiguous(input, &input_contiguous);
    if (status != TENSOR_OK) return status;
    status = tensor_is_contiguous(target, &target_contiguous);
    if (status != TENSOR_OK) return status;
    status = tensor_is_contiguous(grad_input, &grad_contiguous);
    if (status != TENSOR_OK) return status;
    if (!input_contiguous || !target_contiguous || !grad_contiguous) {
        return TENSOR_ERR_NOT_CONTIGUOUS;
    }

    size_t ele_size = dtype_size(input->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (input->numel > 0 &&
        (!input->storage->data_ptr || !target->storage->data_ptr)) {
        return TENSOR_ERR_NULL_PTR;
    }
    if ((grad_input->numel > 0 && !grad_input->storage->data_ptr)) {
        return TENSOR_ERR_NULL_PTR;
    }

    Tensor *result = NULL;
    status = tensor_create(&result, input->dtype, input->ndim,
                           input->shape, input->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }
    if (!result->storage || !result->storage->data_ptr) {
        tensor_free(result);
        return TENSOR_ERR_NULL_PTR;
    }

    switch (input->device.type) {
        case CPU:
            status = tensor_mse_loss_backward_cpu_op(result, grad_input, input, target, reduce);
            break;
        case CUDA:
            status = tensor_mse_loss_backward_gpu_op(result, grad_input, input, target, reduce);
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
