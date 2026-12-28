#ifndef __TENSOR_CORE_CPU_H__
#define __TENSOR_CORE_CPU_H__

#include "../tensor.h"
#include <stdbool.h>

TensorStatus tensor_create_cpu(Tensor **out, DType dtype, i64 ndim, i64 *shape);
TensorStatus tensor_create_randn_cpu(Tensor **out, DType dtype, i64 ndim, i64 *shape);
TensorStatus tensor_create_zeros_cpu(Tensor **out, DType dtype, i64 ndim, i64 *shape);
TensorStatus tensor_create_ones_cpu(Tensor **out, DType dtype, i64 ndim, i64 *shape);
TensorStatus tensor_create_from_data_cpu(Tensor **out, DType dtype, i64 ndim, i64 *shape, const void *data_ptr);
TensorStatus tensor_is_contiguous_cpu(Tensor *tensor, bool *out);
TensorStatus tensor_get_ptr_cpu(Tensor *tensor, i64 *indices, void **out);
TensorStatus tensor_set_ptr_cpu(Tensor *tensor, i64 *indices, void *value);
void tensor_free_cpu(Tensor *tensor);

#endif
