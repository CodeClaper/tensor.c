#ifndef __OPS_CPU_H__
#define __OPS_CPU_H__

#include "../tensor.h"

TensorStatus tensor_binary_cpu_op(Tensor **out, Tensor *a, Tensor *b, TensorOpKind op);
TensorStatus tensor_unary_op(Tensor **out, Tensor *a, TensorOpKind op);
TensorStatus tensor_reduce_cpu_op(Tensor *result, Tensor *a, i64 axis, TensorOpKind op);
TensorStatus tensor_softmax_cpu_op(Tensor *result, Tensor *a, i64 axis);
TensorStatus tensor_relu_cpu_op(Tensor *result, Tensor *a);
TensorStatus tensor_leaky_relu_cpu_op(Tensor *result, Tensor *a, float negative_slope);
TensorStatus tensor_layer_norm_cpu_op(Tensor *result, Tensor *a, Tensor *weight, Tensor *bias, i64 groups, i64 norm_size, float eps);
TensorStatus tensor_rsm_norm_cpu_op(Tensor *result, Tensor *a, Tensor *weight, i64 groups, i64 norm_size, float eps);
TensorStatus tensor_matmat_cpu_op(Tensor *result, Tensor *a, Tensor *b);
TensorStatus tensor_addmm_cpu_op(Tensor *result, Tensor *a, Tensor *b, Tensor *c, double beta, double alpha);
TensorStatus tensor_mse_loss_cpu_op(Tensor *result, Tensor *input, Tensor *target, TensorReduceKind reduce);
TensorStatus tensor_mse_loss_backward_cpu_op(Tensor *result, Tensor *grad_output, Tensor *input, Tensor *target, TensorReduceKind reduce);
TensorStatus tensor_strided_copy_cpu_op(Tensor *src, Tensor *dst);
#endif
