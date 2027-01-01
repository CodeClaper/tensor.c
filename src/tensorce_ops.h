#ifndef __TENSORCE_OPS_H__
#define __TENSORCE_OPS_H__

#include <stdbool.h>
#include "tensor.h"

TensorStatus tensor_add(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_sub(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_mul(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_div(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_maximum(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_minimum(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_sum(Tensor **out, Tensor *a, i32 dim);
TensorStatus tensor_mean(Tensor **out, Tensor *a, i32 dim);
TensorStatus tensor_softmax(Tensor **out, Tensor *a, i32 dim);
TensorStatus tensor_relu(Tensor **out, Tensor *a, bool inplace);
TensorStatus tensor_leaky_relu(Tensor **out, Tensor *a, float negative_slope, bool inplace);
TensorStatus tensor_neg(Tensor **out, Tensor *a);
TensorStatus tensor_exp(Tensor **out, Tensor *a);
TensorStatus tensor_sqrt(Tensor **out, Tensor *a);
TensorStatus tensor_sin(Tensor **out, Tensor *a);
TensorStatus tensor_cos(Tensor **out, Tensor *a);
TensorStatus tensor_matmat(Tensor **out, Tensor *a, Tensor *b);
TensorStatus tensor_addmm(Tensor **out, Tensor *a, Tensor *b, Tensor *c, double beta, double alpha);
TensorStatus tensor_layer_norm(Tensor **out, Tensor *a, i64 normalized_ndim, i64 *normalized_shape, Tensor *weight, Tensor *bias, float eps);
TensorStatus tensor_rsm_norm(Tensor **out, Tensor *a, i64 normalized_ndim, i64 *normalized_shape, Tensor *weight, float eps);

#endif
