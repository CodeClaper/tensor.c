#ifndef __OPS_CPU_H__
#define __OPS_CPU_H__

#include "../tensor.h"

TensorStatus tensor_binary_cpu_op(Tensor **out, Tensor *a, Tensor *b, TensorOpKind op);
TensorStatus tensor_unary_op(Tensor **out, Tensor *a, TensorOpKind op);

#endif
