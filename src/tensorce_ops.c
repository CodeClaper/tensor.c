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
    if (a->device.type != b->device.type || a->device.index != b->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }

    switch (a->device.type) {
        case CPU:
            return tensor_binary_cpu_op(out, a, b, op);
        case CUDA:
            return tensor_binary_gpu_op(out, a, b, op);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

static inline float apply_unary_float_op(float a, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_NEG: return -a;
        case TENSOR_OP_EXP: return expf(a);
        case TENSOR_OP_SQRT: return sqrtf(a);
        case TENSOR_OP_SIN: return sinf(a);
        case TENSOR_OP_COS: return cosf(a);
        default: return 0.0f;
    }
}

#define APPLY_INT_UNARY_OP(a, op) \
    ((op) == TENSOR_OP_NEG ? -(a) : (a))

static TensorStatus tensor_unary_op(Tensor **out, Tensor *a, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    bool is_float = a->dtype == FLOAT32 || a->dtype == FLOAT16 || a->dtype == BFLOAT16;
    if (op != TENSOR_OP_NEG && !is_float) return TENSOR_ERR_UNSUPPORTED;

    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, a->ndim, a->shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr;

    #define APPLY_FLOAT_UNARY(TYPE, TO_FLOAT, FROM_FLOAT)                    \
        do {                                                                 \
            const TYPE *pa = (const TYPE *)a_data;                           \
            TYPE *pr = (TYPE *)out_data;                                     \
            for (size_t i = 0; i < result->numel; ++i) {                     \
                float va = TO_FLOAT(pa[i]);                                  \
                pr[i] = FROM_FLOAT(apply_unary_float_op(va, op));            \
            }                                                                \
        } while (0)

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            float *pr = (float *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = apply_unary_float_op(pa[i], op);
            }
            break;
        }
        case FLOAT16:
            APPLY_FLOAT_UNARY(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            APPLY_FLOAT_UNARY(u16, bf16_to_float, float_to_bf16);
            break;
        case INT64: {
            const i64 *pa = (const i64 *)a_data;
            i64 *pr = (i64 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_UNARY_OP(pa[i], op);
            }
            break;
        }
        case INT32: {
            const i32 *pa = (const i32 *)a_data;
            i32 *pr = (i32 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_UNARY_OP(pa[i], op);
            }
            break;
        }
        case INT8: {
            const i8 *pa = (const i8 *)a_data;
            i8 *pr = (i8 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_UNARY_OP(pa[i], op);
            }
            break;
        }
        case BOOL: {
            const bool *pa = (const bool *)a_data;
            bool *pr = (bool *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = !pa[i];
            }
            break;
        }
        default:
            tensor_free(result);
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef APPLY_FLOAT_UNARY

    *out = result;
    return TENSOR_OK;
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

TensorStatus tensor_neg(Tensor **out, Tensor *a) {
    return tensor_unary_op(out, a, TENSOR_OP_NEG);
}

TensorStatus tensor_exp(Tensor **out, Tensor *a) {
    return tensor_unary_op(out, a, TENSOR_OP_EXP);
}

TensorStatus tensor_sqrt(Tensor **out, Tensor *a) {
    return tensor_unary_op(out, a, TENSOR_OP_SQRT);
}

TensorStatus tensor_sin(Tensor **out, Tensor *a) {
    return tensor_unary_op(out, a, TENSOR_OP_SIN);
}

TensorStatus tensor_cos(Tensor **out, Tensor *a) {
    return tensor_unary_op(out, a, TENSOR_OP_COS);
}
