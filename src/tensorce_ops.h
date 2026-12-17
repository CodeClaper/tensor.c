#ifndef __TENSORCE_OPS_H__
#define __TENSORCE_OPS_H__

#include "tensor.h"

TensorStatus tensor_add(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_sub(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_mul(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_div(Tensor **out, Tensor *a, Tensor *b);

#endif
