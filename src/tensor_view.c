#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "tensor.h"
#include "tensor_view.h"
#include "tensor_core.h"
#include "tensor_utils.h"
#include "cpu/ops_cpu.h"
#include "gpu/ops_gpu.h"

static TensorStatus copy_strided_to_contiguous(Tensor *src, Tensor *dst) {
    switch (src->device.type) {
        case CPU:
            return tensor_strided_copy_cpu_op(src, dst);
        case CUDA:
            return tensor_strided_copy_gpu_op(src, dst);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_contiguous(Tensor **out, Tensor *tensor) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(tensor, &contiguous);
    if (status != TENSOR_OK) return status;
    if (contiguous) {
        *out = tensor;
        return TENSOR_OK;
    }

    Tensor *view = NULL;
    status = tensor_create(&view, tensor->dtype, tensor->ndim, tensor->shape, tensor->device.type);
    if (status != TENSOR_OK) return status;
    view->device.index = tensor->device.index;
    view->storage->device.index = tensor->device.index;

    size_t ele_size = dtype_size(tensor->dtype);
    if (ele_size == 0) {
        tensor_free(view);
        return TENSOR_ERR_UNSUPPORTED;
    }

    status = copy_strided_to_contiguous(tensor, view);
    if (status != TENSOR_OK) {
        tensor_free(view);
        return status;
    }

    *out = view;
    return TENSOR_OK;
}

TensorStatus tensor_reshape(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    (void)new_ndim;
    (void)new_shape;
    return TENSOR_ERR_UNSUPPORTED;
}

TensorStatus tensor_view(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    if (new_ndim <= 0 || new_ndim > TENSOR_MAX_DIM) return TENSOR_ERR_INVALID_DIM;
    if (new_ndim > 0 && !new_shape) return TENSOR_ERR_NULL_PTR;

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(tensor, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    size_t src_numel = tensor->numel;
    size_t known_numel = 1;
    i32 infer_dim = -1;
    i64 resolved_shape[TENSOR_MAX_DIM] = {0};

    /* Support auto info dim value when it's -1. */
    for (i32 i = 0; i < new_ndim; i++) {
        if (new_shape[i] == -1) {
            if (infer_dim != -1) return TENSOR_ERR_INVALID_DIM;
            else infer_dim = i;
        }
        else if (new_shape[i] <= 0) return TENSOR_ERR_INVALID_DIM;
        else {
            if (known_numel > SIZE_MAX / (size_t)new_shape[i]) {
                return TENSOR_ERR_INVALID_DIM;
            }
            resolved_shape[i] = new_shape[i];
            known_numel *= (size_t)new_shape[i];
        }
    }

    if (infer_dim != -1) {
        if (known_numel == 0) return TENSOR_ERR_INVALID_DIM;
        if (src_numel % known_numel != 0) return TENSOR_ERR_SHAPE_MISMATCH;
        resolved_shape[infer_dim] = (i64)(src_numel / known_numel);
    }
    else if (known_numel != src_numel) return TENSOR_ERR_SHAPE_MISMATCH;

    Tensor *view = (Tensor *) calloc(1, sizeof(Tensor));
    if (!view) return TENSOR_ERR_OUT_OF_MEMORY;
    memcpy(view, tensor, sizeof(Tensor));

    view->is_view = true;
    view->ndim = new_ndim;
    view->numel = src_numel;
    view->grad = NULL;
    view->grad_fn = NULL;
    view->is_contiguous = true;
    view->storage->ref_count++;

    for (i64 i = 0; i < new_ndim; i++)
        view->shape[i] = resolved_shape[i];
    view->stride[new_ndim - 1] = 1;
    for (i64 i = new_ndim - 2; i >= 0; i--)
        view->stride[i] = view->stride[i + 1] * view->shape[i + 1];

    *out = view;
    return TENSOR_OK;
}


TensorStatus tensor_expand(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    if (new_ndim <= 0 || new_ndim > TENSOR_MAX_DIM) return TENSOR_ERR_INVALID_DIM;
    if (new_ndim < tensor->ndim) return TENSOR_ERR_INVALID_DIM;
    if (!new_shape) return TENSOR_ERR_NULL_PTR;

    i64 resolved_shape[TENSOR_MAX_DIM] = {0};
    i64 resolved_stride[TENSOR_MAX_DIM] = {0};
    i64 offset = new_ndim - tensor->ndim;
    size_t numel = 1;

    for (i64 i = 0; i < new_ndim; i++) {
        i64 dim = new_shape[i];
        if (dim == -1) {
            if (i < offset) return TENSOR_ERR_INVALID_DIM;
            dim = tensor->shape[i - offset];
        }
        if (dim <= 0) return TENSOR_ERR_INVALID_DIM;
        if (numel > SIZE_MAX / (size_t)dim) return TENSOR_ERR_INVALID_DIM;
        numel *= (size_t)dim;
        resolved_shape[i] = dim;

        if (i < offset) {
            resolved_stride[i] = 0;
            continue;
        }

        i64 src_dim = i - offset;
        if (dim == tensor->shape[src_dim]) {
            resolved_stride[i] = tensor->stride[src_dim];
        } else if (tensor->shape[src_dim] == 1) {
            resolved_stride[i] = 0;
        } else {
            return TENSOR_ERR_SHAPE_MISMATCH;
        }
    }

    Tensor *view = (Tensor *) malloc(sizeof(Tensor));
    if (!view) return TENSOR_ERR_OUT_OF_MEMORY;
    memcpy(view, tensor, sizeof(Tensor));

    view->is_view = true;
    view->ndim = new_ndim;
    view->numel = numel;
    view->grad = NULL;
    view->grad_fn = NULL;
    view->storage->ref_count++;

    for (i64 i = 0; i < new_ndim; i++) {
        view->shape[i] = resolved_shape[i];
        view->stride[i] = resolved_stride[i];
    }

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(view, &contiguous);
    if (status != TENSOR_OK) {
        tensor_free(view);
        return status;
    }
    view->is_contiguous = contiguous;

    *out = view;
    return TENSOR_OK;
}

TensorStatus tensor_transpose(Tensor **out, Tensor *tensor, i64 dim0, i64 dim1) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    if (dim0 < 0 || dim0 >= tensor->ndim || dim1 < 0 || dim1 >= tensor->ndim) {
        return TENSOR_ERR_INVALID_DIM;
    }

    Tensor *view = (Tensor *) malloc(sizeof(Tensor));
    if (!view) return TENSOR_ERR_OUT_OF_MEMORY;
    memcpy(view, tensor, sizeof(Tensor));

    if (dim0 != dim1) {
        i64 tmp_shape = view->shape[dim0];
        view->shape[dim0] = view->shape[dim1];
        view->shape[dim1] = tmp_shape;

        i64 tmp_stride = view->stride[dim0];
        view->stride[dim0] = view->stride[dim1];
        view->stride[dim1] = tmp_stride;
    }

    view->grad = NULL;
    view->is_view = true;
    view->storage->ref_count++;
    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(view, &contiguous);
    if (status != TENSOR_OK) {
        tensor_free(view);
        return status;
    }
    view->is_contiguous = contiguous;

    *out = view;
    return TENSOR_OK;
}

TensorStatus tensor_concat(Tensor **out, const Tensor **tensor, i32 count, i32 dim) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || count <= 0) return TENSOR_ERR_NULL_PTR;
    if (!tensor[0] || !tensor[0]->storage) return TENSOR_ERR_NULL_PTR;

    Tensor *base = (Tensor *)tensor[0];
    if (base->ndim <= 0) return TENSOR_ERR_INVALID_DIM;

    i64 axis = (i64)dim;
    if (axis < 0) axis += base->ndim;
    if (axis < 0 || axis >= base->ndim) return TENSOR_ERR_INVALID_DIM;

    i64 new_shape[TENSOR_MAX_DIM] = {0};
    for (i64 i = 0; i < base->ndim; i++) new_shape[i] = base->shape[i];

    size_t total_along_dim = 0;
    for (i32 i = 0; i < count; i++) {
        Tensor *t = (Tensor *)tensor[i];
        if (!t || !t->storage) return TENSOR_ERR_NULL_PTR;
        if (t->ndim != base->ndim) return TENSOR_ERR_SHAPE_MISMATCH;
        if (t->dtype != base->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
        if (t->device.type != base->device.type || t->device.index != base->device.index) return TENSOR_ERR_DEVICE_MISMATCH;
        for (i64 d = 0; d < base->ndim; d++) {
            if (d == axis) continue;
            if (t->shape[d] != base->shape[d]) return TENSOR_ERR_SHAPE_MISMATCH;
        }
        if (t->shape[axis] < 0) return TENSOR_ERR_INVALID_DIM;
        if ((size_t)t->shape[axis] > SIZE_MAX - total_along_dim) return TENSOR_ERR_INVALID_DIM;
        total_along_dim += (size_t)t->shape[axis];
    }
    if (total_along_dim > (size_t)INT64_MAX) return TENSOR_ERR_INVALID_DIM;
    new_shape[axis] = (i64)total_along_dim;

    Tensor *result = NULL;
    TensorStatus status = tensor_create(&result, base->dtype, base->ndim, new_shape, base->device.type);
    if (status != TENSOR_OK) return status;

    size_t ele_size = dtype_size(base->dtype);
    if (ele_size == 0) {
        tensor_free(result);
        return TENSOR_ERR_UNSUPPORTED;
    }

    char *dst_base = (char *)result->storage->data_ptr;
    i64 axis_offset = 0;

    for (i32 i = 0; i < count; i++) {
        Tensor *src = (Tensor *)tensor[i];
        if (src->numel > 0) {
            i64 indices[TENSOR_MAX_DIM] = {0};
            for (size_t n = 0; n < src->numel; n++) {
                void *src_ptr = NULL;
                status = tensor_get_ptr(src, indices, &src_ptr);
                if (status != TENSOR_OK) {
                    tensor_free(result);
                    return status;
                }

                size_t dst_element = 0;
                for (i64 d = 0; d < result->ndim; d++) {
                    i64 idx = indices[d] + (d == axis ? axis_offset : 0);
                    dst_element += (size_t)idx * (size_t)result->stride[d];
                }
                memcpy(dst_base + dst_element * ele_size, src_ptr, ele_size);

                for (i64 d = src->ndim - 1; d >= 0; d--) {
                    indices[d]++;
                    if (indices[d] < src->shape[d]) break;
                    indices[d] = 0;
                }
            }
        }
        axis_offset += src->shape[axis];
    }

    *out = result;
    return TENSOR_OK;
}

TensorStatus tensor_stack(Tensor **out, const Tensor **tensor, i32 count, i32 dim) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || count <= 0) return TENSOR_ERR_NULL_PTR;
    if (!tensor[0] || !tensor[0]->storage) return TENSOR_ERR_NULL_PTR;

    Tensor *base = (Tensor *)tensor[0];
    i64 out_ndim = base->ndim + 1;
    if (out_ndim > TENSOR_MAX_DIM) return TENSOR_ERR_INVALID_DIM;

    i64 axis = (i64)dim;
    if (axis < 0) axis += out_ndim;
    if (axis < 0 || axis >= out_ndim) return TENSOR_ERR_INVALID_DIM;

    i64 new_shape[TENSOR_MAX_DIM] = {0};
    for (i64 d = 0; d < base->ndim; d++) {
        new_shape[d < axis ? d : d + 1] = base->shape[d];
    }
    new_shape[axis] = (i64)count;

    for (i32 i = 0; i < count; i++) {
        Tensor *t = (Tensor *)tensor[i];
        if (!t || !t->storage) return TENSOR_ERR_NULL_PTR;
        if (t->ndim != base->ndim) return TENSOR_ERR_SHAPE_MISMATCH;
        if (t->dtype != base->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
        if (t->device.type != base->device.type || t->device.index != base->device.index) return TENSOR_ERR_DEVICE_MISMATCH;
        for (i64 d = 0; d < base->ndim; d++) {
            if (t->shape[d] != base->shape[d]) return TENSOR_ERR_SHAPE_MISMATCH;
        }
    }

    Tensor *result = NULL;
    TensorStatus status = tensor_create(&result, base->dtype, out_ndim, new_shape, base->device.type);
    if (status != TENSOR_OK) return status;

    size_t ele_size = dtype_size(base->dtype);
    if (ele_size == 0) {
        tensor_free(result);
        return TENSOR_ERR_UNSUPPORTED;
    }

    char *dst_base = (char *)result->storage->data_ptr;

    for (i32 i = 0; i < count; i++) {
        Tensor *src = (Tensor *)tensor[i];
        if (src->numel > 0) {
            i64 indices[TENSOR_MAX_DIM] = {0};
            for (size_t n = 0; n < src->numel; n++) {
                void *src_ptr = NULL;
                status = tensor_get_ptr(src, indices, &src_ptr);
                if (status != TENSOR_OK) {
                    tensor_free(result);
                    return status;
                }

                size_t dst_element = 0;
                for (i64 d = 0; d < result->ndim; d++) {
                    i64 idx;
                    if (d == axis) {
                        idx = (i64)i;
                    } else {
                        i64 src_dim = d < axis ? d : d - 1;
                        idx = indices[src_dim];
                    }
                    dst_element += (size_t)idx * (size_t)result->stride[d];
                }
                memcpy(dst_base + dst_element * ele_size, src_ptr, ele_size);

                for (i64 d = src->ndim - 1; d >= 0; d--) {
                    indices[d]++;
                    if (indices[d] < src->shape[d]) break;
                    indices[d] = 0;
                }
            }
        }
    }

    *out = result;
    return TENSOR_OK;
}
