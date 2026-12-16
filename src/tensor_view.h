#include "tensor.h"

Tensor *tensor_contiguous(Tensor *tensor);
Tensor *tensor_reshape(Tensor *tensor, i64 new_ndim, i64 *new_shape);
Tensor *tensor_view(Tensor *tensor, i64 new_ndim, i64 *new_shape);
Tensor *tensor_transpose(Tensor *tensor, i64 dim0, i64 dim1);
Tensor *tensor_permute(Tensor *tensor, i64 ndim);
Tensor *tensor_squeeze(Tensor *tensor, i64 dim);
Tensor *tensor_unsqueeze(Tensor *tensor, i64 dim);
