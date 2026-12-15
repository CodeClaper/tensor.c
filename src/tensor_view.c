#include <stdlib.h>
#include <string.h>
#include "tensor_view.h"
#include "tensor_core.h"

Tensor *tensor_reshape(Tensor *tensor, i64 new_ndim, i64 new_shape) {
    return NULL;
}

Tensor *tensor_view(Tensor *tensor, i64 new_ndim, i64 new_shape) {
    return NULL;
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
