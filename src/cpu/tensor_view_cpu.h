#ifndef __TENSOR_VIEW_CPU_H__
#define __TENSOR_VIEW_CPU_H__

#include "../tensor.h"

TensorStatus tensor_contiguous_cpu(Tensor **out, Tensor *tensor);
TensorStatus tensor_reshape_cpu(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape);
TensorStatus tensor_view_cpu(Tensor **out, Tensor *tensor, i64 new_ndim, i64 *new_shape);
TensorStatus tensor_transpose_cpu(Tensor **out, Tensor *tensor, i64 dim0, i64 dim1);

#endif
