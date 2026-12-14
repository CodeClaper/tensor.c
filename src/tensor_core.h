#include "tensor.h"

Tensor *tensor_create(DType dtype, i64 ndim, i64 *shape);
void tensor_free(Tensor *tensor);
