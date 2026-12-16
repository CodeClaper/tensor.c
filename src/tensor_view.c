#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "tensor.h"
#include "tensor_view.h"
#include "tensor_core.h"
#include "tensor_utils.h"

static void copy_strided_to_contiguous(const Tensor *src, Tensor *dst, size_t ele_size) {
    if (src->numel == 0 || ele_size == 0) return;

    const char *src_base = (const char *)src->storage->data_ptr;
    char *dst_base = (char *)dst->storage->data_ptr;

    if (src->ndim == 0) {
        memcpy(dst_base, src_base + src->offset * ele_size, ele_size);
        return;
    }

    i64 coords[TENSOR_MAX_DIM] = {0};
    size_t src_elem = src->offset;

    for (size_t i = 0; i < src->numel; i++) {
        memcpy(dst_base + i * ele_size,
               src_base + src_elem * ele_size,
               ele_size);

        for (i64 d = src->ndim - 1; d >= 0; d--) {
            coords[d]++;
            src_elem += (size_t)src->stride[d];
            if (coords[d] < src->shape[d]) break;
            coords[d] = 0;
            src_elem -= (size_t)src->stride[d] * (size_t)src->shape[d];
        }
    }
}

Tensor *tensor_contiguous(Tensor *tensor) {
    if (!tensor || !tensor->storage) return NULL;
    if (tensor_is_contiguous(tensor)) return tensor;

    Tensor *view = tensor_create(tensor->dtype, tensor->ndim, tensor->shape);
    if (!view) return NULL;

    size_t ele_size = dtype_size(tensor->dtype);
    if (ele_size == 0) {
        tensor_free(view);
        return NULL;
    }

    copy_strided_to_contiguous(tensor, view, ele_size);
    return view;
}

Tensor *tensor_reshape(Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    return NULL;
}

Tensor *tensor_view(Tensor *tensor, i64 new_ndim, i64 *new_shape) {
    if (!tensor || !tensor->storage) return NULL;
    if (new_ndim <= 0 || new_ndim > TENSOR_MAX_DIM) return NULL;
    if (new_ndim > 0 && !new_shape) return NULL;
    if (!tensor_is_contiguous(tensor)) return NULL;

    size_t src_numel = tensor->numel;
    size_t known_numel = 1;
    i32 infer_dim = -1;
    i64 resolved_shape[TENSOR_MAX_DIM] = {0};
    
    /* Support auto info dim value when it's -1. */
    for (i32 i = 0; i < new_ndim; i++) {
        if (new_shape[i] == -1) {
            if (infer_dim != -1) return NULL;
            else infer_dim = i;
        } 
        else if (new_shape[i] <= 0) return NULL;
        else  {
            resolved_shape[i] = new_shape[i];
            known_numel *= (size_t) new_shape[i];
        }
    }

    if (infer_dim != -1) {
        if (known_numel == 0) return NULL;
        if (src_numel % known_numel != 0) return NULL;
        resolved_shape[infer_dim] = (i64)(src_numel / known_numel);
    } 
    else if (known_numel != src_numel) return NULL;
    
    Tensor *view = (Tensor *) calloc(1, sizeof(Tensor));
    if (!view) return NULL;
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

    return view;
}

Tensor *tensor_transpose(Tensor *tensor, i64 dim0, i64 dim1) {
    if (!tensor || !tensor->storage) return NULL;
    if (dim0 < 0 || dim0 >= tensor->ndim || dim1 < 0 || dim1 >= tensor->ndim) return NULL;
    
    Tensor *view = (Tensor *) malloc(sizeof(Tensor));
    if (!view) return NULL;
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
    view->is_contiguous = tensor_is_contiguous(view);

    return view;
}

Tensor *tensor_permute(Tensor *tensor, i64 ndim);
Tensor *tensor_squeeze(Tensor *tensor, i64 dim);
Tensor *tensor_unsqueeze(Tensor *tensor, i64 dim);
