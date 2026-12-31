#ifndef __TENSOR_VIEW_H__
#define __TENSOR_VIEW_H__

#include "tensor.h"

TensorStatus tensor_contiguous(Tensor **out, Tensor *tensor);
TensorStatus tensor_reshape(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape);
TensorStatus tensor_view(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape);
TensorStatus tensor_expand(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape);
TensorStatus tensor_transpose(Tensor **out, Tensor *tensor, i64 dim0, i64 dim1);
TensorStatus tensor_permute(Tensor **out, Tensor *tensor, i64 ndim);
TensorStatus tensor_squeeze(Tensor **out, Tensor *tensor, i64 dim);
TensorStatus tensor_unsqueeze(Tensor **out, Tensor *tensor, i64 dim);
TensorStatus tensor_concat(Tensor **out, const Tensor **tensor, i32 count, i32 dim);
TensorStatus tensor_stack(Tensor **out, const Tensor **tensor, i32 count, i32 dim);

#endif
