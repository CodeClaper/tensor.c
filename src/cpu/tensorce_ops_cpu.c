#include "../tensorce_ops.h"
#include "../tensor_core.h"
#include "../tensor_utils.h"
#include "tensorce_ops_cpu.h"
#include "tensor_core_cpu.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    TENSOR_OP_ADD,
    TENSOR_OP_SUB,
    TENSOR_OP_MUL,
    TENSOR_OP_DIV,
} TensorOpKind;

typedef enum {
    TENSOR_OP_NEG,
    TENSOR_OP_EXP,
    TENSOR_OP_SQRT,
    TENSOR_OP_SIN,
    TENSOR_OP_COS,
} TensorUnaryOpKind;

static inline float apply_float_op(float a, float b, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_ADD: return a + b;
        case TENSOR_OP_SUB: return a - b;
        case TENSOR_OP_MUL: return a * b;
        case TENSOR_OP_DIV: return a / b;
        default: return 0.0f;
    }
}

#define APPLY_INT_OP(a, b, op)                                      \
    ((op) == TENSOR_OP_ADD ? (a) + (b) :                            \
     (op) == TENSOR_OP_SUB ? (a) - (b) :                            \
     (op) == TENSOR_OP_MUL ? (a) * (b) : (a) / (b))

static TensorStatus tensor_binary_op_cpu(Tensor **out, Tensor *a, Tensor *b, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b || !a->storage || !b->storage) return TENSOR_ERR_NULL_PTR;

    if (a->dtype != b->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (a->device.type != CPU || b->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;

    if (a->ndim != b->ndim) return TENSOR_ERR_SHAPE_MISMATCH;
    for (i64 i = 0; i < a->ndim; ++i) 
        if (a->shape[i] != b->shape[i]) return TENSOR_ERR_SHAPE_MISMATCH;
    if (a->numel != b->numel) return TENSOR_ERR_SHAPE_MISMATCH;

    bool a_contiguous = false;
    bool b_contiguous = false;
    TensorStatus status = tensor_is_contiguous_cpu(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    status = tensor_is_contiguous_cpu(b, &b_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous || !b_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    if (a->numel > 0 && (!a->storage->data_ptr || !b->storage->data_ptr)) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    status = tensor_create_cpu(&result, a->dtype, a->ndim, a->shape);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    const char *b_data = (const char *)b->storage->data_ptr + b->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr;

    #define APPLY_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                      \
        do {                                                                             \
            const TYPE *pa = (const TYPE *)a_data;                                       \
            const TYPE *pb = (const TYPE *)b_data;                                       \
            TYPE *pr = (TYPE *)out_data;                                                 \
            for (size_t i = 0; i < result->numel; ++i) {                                 \
                float va = TO_FLOAT(pa[i]);                                              \
                float vb = TO_FLOAT(pb[i]);                                              \
                pr[i] = FROM_FLOAT(apply_float_op(va, vb, op));                          \
            }                                                                            \
        } while (0)

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            const float *pb = (const float *)b_data;
            float *pr = (float *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = apply_float_op(pa[i], pb[i], op);
            }
            break;
        }
        case FLOAT16:
            APPLY_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            APPLY_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        case INT64: {
            const i64 *pa = (const i64 *)a_data;
            const i64 *pb = (const i64 *)b_data;
            i64 *pr = (i64 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_OP(pa[i], pb[i], op);
            }
            break;
        }
        case INT32: {
            const i32 *pa = (const i32 *)a_data;
            const i32 *pb = (const i32 *)b_data;
            i32 *pr = (i32 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_OP(pa[i], pb[i], op);
            }
            break;
        }
        case INT8: {
            const i8 *pa = (const i8 *)a_data;
            const i8 *pb = (const i8 *)b_data;
            i8 *pr = (i8 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_OP(pa[i], pb[i], op);
            }
            break;
        }
        case BOOL: {
            const bool *pa = (const bool *)a_data;
            const bool *pb = (const bool *)b_data;
            bool *pr = (bool *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                switch (op) {
                    case TENSOR_OP_ADD: pr[i] = pa[i] || pb[i]; break;
                    case TENSOR_OP_SUB: pr[i] = pa[i] && !pb[i]; break;
                    case TENSOR_OP_MUL: pr[i] = pa[i] && pb[i]; break;
                    case TENSOR_OP_DIV: pr[i] = pb[i] ? pa[i] : false; break;
                }
            }
            break;
        }
        default:
            tensor_free_cpu(result);
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef APPLY_FLOAT

    *out = result;
    return TENSOR_OK;
}

static inline float apply_unary_float_op(float a, TensorUnaryOpKind op) {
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

static TensorStatus tensor_unary_op_cpu(Tensor **out, Tensor *a, TensorUnaryOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous_cpu(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    bool is_float = a->dtype == FLOAT32 || a->dtype == FLOAT16 || a->dtype == BFLOAT16;
    if (op != TENSOR_OP_NEG && !is_float) return TENSOR_ERR_UNSUPPORTED;

    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    status = tensor_create_cpu(&result, a->dtype, a->ndim, a->shape);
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
            tensor_free_cpu(result);
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef APPLY_FLOAT_UNARY

    *out = result;
    return TENSOR_OK;
}

TensorStatus tensor_add_cpu(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op_cpu(out, a, b, TENSOR_OP_ADD);
}

TensorStatus tensor_sub_cpu(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op_cpu(out, a, b, TENSOR_OP_SUB);
}

TensorStatus tensor_mul_cpu(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op_cpu(out, a, b, TENSOR_OP_MUL);
}

TensorStatus tensor_div_cpu(Tensor **out, Tensor *a, Tensor *b) {
    return tensor_binary_op_cpu(out, a, b, TENSOR_OP_DIV);
}

TensorStatus tensor_neg_cpu(Tensor **out, Tensor *a) {
    return tensor_unary_op_cpu(out, a, TENSOR_OP_NEG);
}

TensorStatus tensor_exp_cpu(Tensor **out, Tensor *a) {
    return tensor_unary_op_cpu(out, a, TENSOR_OP_EXP);
}

TensorStatus tensor_sqrt_cpu(Tensor **out, Tensor *a) {
    return tensor_unary_op_cpu(out, a, TENSOR_OP_SQRT);
}

TensorStatus tensor_sin_cpu(Tensor **out, Tensor *a) {
    return tensor_unary_op_cpu(out, a, TENSOR_OP_SIN);
}

TensorStatus tensor_cos_cpu(Tensor **out, Tensor *a) {
    return tensor_unary_op_cpu(out, a, TENSOR_OP_COS);
}
