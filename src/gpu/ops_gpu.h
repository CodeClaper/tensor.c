#ifndef __OPS_GPU_H__
#define __OPS_GPU_H__

#include "../tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

TensorStatus tensor_binary_gpu_op(Tensor **out, Tensor *a, Tensor *b, TensorOpKind op);
TensorStatus tensor_unary_gpu_op(Tensor **out, Tensor *a, TensorOpKind op);
TensorStatus tensor_reduce_gpu_op(Tensor *result, Tensor *a, i64 axis, TensorOpKind op);
TensorStatus tensor_softmax_gpu_op(Tensor *result, Tensor *a, i64 axis);
TensorStatus tensor_relu_gpu_op(Tensor *result, Tensor *a);
TensorStatus tensor_leaky_relu_gpu_op(Tensor *result, Tensor *a, float negative_slope);
TensorStatus tensor_layer_norm_gpu_op(Tensor *result, Tensor *a, Tensor *weight, Tensor *bias, i64 groups, i64 norm_size, float eps);
TensorStatus tensor_rsm_norm_gpu_op(Tensor *result, Tensor *a, Tensor *weight, i64 groups, i64 norm_size, float eps);
TensorStatus tensor_matmat_gpu_op(Tensor *result, Tensor *a, Tensor *b);
TensorStatus tensor_addmm_gpu_op(Tensor *result, Tensor *a, Tensor *b, Tensor *c, double beta, double alpha);
TensorStatus tensor_mse_loss_gpu_op(Tensor *result, Tensor *input, Tensor *target, TensorReduceKind reduce);
TensorStatus tensor_mse_loss_backward_gpu_op(Tensor *result, Tensor *grad_output, Tensor *input, Tensor *target, TensorReduceKind reduce);
TensorStatus tensor_strided_copy_gpu_op(Tensor *src, Tensor *dst);

#ifdef __cplusplus
}
#endif

#endif
