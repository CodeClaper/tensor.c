#include "tensorce_ops.h"
#include "tensor.h"
#include "tensor_core.h"
#include "tensor_utils.h"
#include "cpu/ops_cpu.h"
#include "gpu/ops_gpu.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static TensorStatus tensor_binary_op(Tensor **out, Tensor *a, Tensor *b, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b || !a->storage || !b->storage) return TENSOR_ERR_NULL_PTR;

    if (a->dtype != b->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (a->device.type != b->device.type || a->device.index != b->device.index) return TENSOR_ERR_DEVICE_MISMATCH;

    switch (a->device.type) {
        case CPU:
            return tensor_binary_cpu_op(out, a, b, op);
        case CUDA:
            return tensor_binary_gpu_op(out, a, b, op);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

static TensorStatus tensor_unary_dispatch(Tensor **out, Tensor *a, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;

    switch (a->device.type) {
        case CPU:
            return tensor_unary_op(out, a, op);
        case CUDA:
            return tensor_unary_gpu_op(out, a, op);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_add(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_ADD);
}

TensorStatus tensor_sub(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_SUB);
}

TensorStatus tensor_mul(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_MUL);
}

TensorStatus tensor_div(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_DIV);
}

TensorStatus tensor_maximum(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_MAXIMUM);
}

TensorStatus tensor_minimum(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op(out, a, b, TENSOR_OP_MINIMUM);
}

TensorStatus tensor_neg(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_NEG);
}

TensorStatus tensor_exp(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_EXP);
}

TensorStatus tensor_sqrt(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_SQRT);
}

TensorStatus tensor_sin(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_SIN);
}

TensorStatus tensor_cos(Tensor **out, Tensor *a) {
    return tensor_unary_dispatch(out, a, TENSOR_OP_COS);
}
