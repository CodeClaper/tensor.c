#include "tensor.h"
#include <stdbool.h>

Tensor *tensor_create(DType dtype, i64 ndim, i64 *shape);
Tensor *tensor_create_randn(DType dtype, i64 ndim, i64 *shape);
Tensor *tensor_create_zeros(DType dtype, i64 ndim, i64 *shape);
Tensor *tensor_create_ones(DType dtype, i64 ndim, i64 *shape);
void tensor_free(Tensor *tensor);
bool tensor_is_contiguous(Tensor *tensor);
void *tensor_get_ptr(Tensor *tensor, i64 *indices);
void *tensor_set_ptr(Tensor *tensor, i64 *indices, void *value);
