#include "tensorce_ops.h"
#include "cpu/tensorce_ops_cpu.h"

TensorStatus tensor_add(Tensor **out, Tensor *a, Tensor *b) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != b->device.type) return TENSOR_ERR_UNSUPPORTED;

    switch (a->device.type) {
        case CPU:
            return tensor_add_cpu(out, a, b);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_sub(Tensor **out, Tensor *a, Tensor *b) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != b->device.type) return TENSOR_ERR_UNSUPPORTED;

    switch (a->device.type) {
        case CPU:
            return tensor_sub_cpu(out, a, b);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_mul(Tensor **out, Tensor *a, Tensor *b) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != b->device.type) return TENSOR_ERR_UNSUPPORTED;

    switch (a->device.type) {
        case CPU:
            return tensor_mul_cpu(out, a, b);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_div(Tensor **out, Tensor *a, Tensor *b) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != b->device.type) return TENSOR_ERR_UNSUPPORTED;

    switch (a->device.type) {
        case CPU:
            return tensor_div_cpu(out, a, b);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_neg(Tensor **out, Tensor *a) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a) return TENSOR_ERR_NULL_PTR;

    switch (a->device.type) {
        case CPU:
            return tensor_neg_cpu(out, a);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_exp(Tensor **out, Tensor *a) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a) return TENSOR_ERR_NULL_PTR;

    switch (a->device.type) {
        case CPU:
            return tensor_exp_cpu(out, a);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_sqrt(Tensor **out, Tensor *a) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a) return TENSOR_ERR_NULL_PTR;

    switch (a->device.type) {
        case CPU:
            return tensor_sqrt_cpu(out, a);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_sin(Tensor **out, Tensor *a) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a) return TENSOR_ERR_NULL_PTR;

    switch (a->device.type) {
        case CPU:
            return tensor_sin_cpu(out, a);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_cos(Tensor **out, Tensor *a) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a) return TENSOR_ERR_NULL_PTR;

    switch (a->device.type) {
        case CPU:
            return tensor_cos_cpu(out, a);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}
