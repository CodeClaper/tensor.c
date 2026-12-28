#ifndef __TENSORCE_OPS_CPU_H__
#define __TENSORCE_OPS_CPU_H__

#include "../tensor.h"

TensorStatus tensor_add_cpu(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_sub_cpu(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_mul_cpu(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_div_cpu(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_neg_cpu(Tensor **out, Tensor *a);
TensorStatus tensor_exp_cpu(Tensor **out, Tensor *a);
TensorStatus tensor_sqrt_cpu(Tensor **out, Tensor *a);
TensorStatus tensor_sin_cpu(Tensor **out, Tensor *a);
TensorStatus tensor_cos_cpu(Tensor **out, Tensor *a);

#endif
