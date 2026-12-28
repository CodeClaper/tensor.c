#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "../tensor.h"
#include "../tensor_view.h"
#include "../tensor_core.h"
#include "../tensor_utils.h"
#include "tensor_view_cpu.h"
#include "tensor_core_cpu.h"

static TensorStatus copy_strided_to_contiguous_cpu(Tensor *src, Tensor *dst, size_t ele_size) {
    if (src->numel == 0 || ele_size == 0) return TENSOR_OK;

    char *dst_base = (char *)dst->storage->data_ptr;
    i64 indices[TENSOR_MAX_DIM] = {0};

    for (size_t i = 0; i < src->numel; i++) {
        void *src_ptr = NULL;
        TensorStatus status = tensor_get_ptr_cpu(src, indices, &src_ptr);
        if (status != TENSOR_OK) return status;

        memcpy(dst_base + i * ele_size, src_ptr, ele_size);

        for (i64 d = src->ndim - 1; d >= 0; d--) {
            indices[d]++;
            if (indices[d] < src->shape[d]) break;
            indices[d] = 0;
        }
    }
    return TENSOR_OK;
}

TensorStatus tensor_contiguous_cpu(Tensor **out, Tensor *tensor) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous_cpu(tensor, &contiguous);
    if (status != TENSOR_OK) return status;
    if (contiguous) {
        *out = tensor;
        return TENSOR_OK;
    }

    Tensor *view = NULL;
    status = tensor_create_cpu(&view, tensor->dtype, tensor->ndim, tensor->shape);
    if (status != TENSOR_OK) return status;

    size_t ele_size = dtype_size(tensor->dtype);
    if (ele_size == 0) {
        tensor_free_cpu(view);
        return TENSOR_ERR_UNSUPPORTED;
    }

    status = copy_strided_to_contiguous_cpu(tensor, view, ele_size);
    if (status != TENSOR_OK) {
        tensor_free_cpu(view);
        return status;
    }

    *out = view;
    return TENSOR_OK;
}

TensorStatus tensor_reshape_cpu(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    (void)new_ndim;
    (void)new_shape;
    return TENSOR_ERR_UNSUPPORTED;
}

TensorStatus tensor_view_cpu(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    if (new_ndim <= 0 || new_ndim > TENSOR_MAX_DIM) return TENSOR_ERR_INVALID_DIM;
    if (new_ndim > 0 && !new_shape) return TENSOR_ERR_NULL_PTR;

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous_cpu(tensor, &contiguous);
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

TensorStatus tensor_transpose_cpu(Tensor **out, Tensor *tensor, i64 dim0, i64 dim1) {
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
    TensorStatus status = tensor_is_contiguous_cpu(view, &contiguous);
    if (status != TENSOR_OK) {
        tensor_free_cpu(view);
        return status;
    }
    view->is_contiguous = contiguous;

    *out = view;
    return TENSOR_OK;
}
