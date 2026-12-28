#ifndef __TENSOR_CORE_H__
#define __TENSOR_CORE_H__

#include "tensor.h"
#include <stdbool.h>

TensorStatus tensor_create(Tensor **out, DType dtype, i64 ndim, i64 *shape, DeviceType device);
TensorStatus tensor_create_randn(Tensor **out, DType dtype, i64 ndim, i64 *shape, DeviceType device);
TensorStatus tensor_create_zeros(Tensor **out, DType dtype, i64 ndim, i64 *shape, DeviceType device);
TensorStatus tensor_create_ones(Tensor **out, DType dtype, i64 ndim, i64 *shape, DeviceType device);
TensorStatus tensor_create_from_data(Tensor **out, DType dtype, i64 ndim, i64 *shape, const void *data_ptr, DeviceType device);
TensorStatus tensor_is_contiguous(Tensor *tensor, bool *out);
TensorStatus tensor_get_ptr(Tensor *tensor, i64 *indices, void **out);
TensorStatus tensor_set_ptr(Tensor *tensor, i64 *indices, void *value);
TensorStatus tensor_to_device(Tensor **out, Tensor *tensor, Device device);
void tensor_free(Tensor *tensor);

#endif
