#include "ops_cpu.h"
#include "../tensor_core.h"
#include "../tensor_utils.h"
#include <string.h>

TensorStatus tensor_matmat_cpu_op(Tensor *result, Tensor *a, Tensor *b) {
    if (!result || !a || !b || !result->storage || !a->storage || !b->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (a->device.type != CPU || b->device.type != CPU || result->device.type != CPU) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (a->ndim != 2 || b->ndim != 2 || result->ndim != 2) return TENSOR_ERR_SHAPE_MISMATCH;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    if (result->numel > 0 && !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (b->numel > 0 && !b->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    size_t M = (size_t)a->shape[0];
    size_t K = (size_t)a->shape[1];
    size_t N = (size_t)b->shape[1];

    const char *a_data = a->storage->data_ptr
        ? (const char *)a->storage->data_ptr + a->offset * ele_size
        : NULL;
    const char *b_data = b->storage->data_ptr
        ? (const char *)b->storage->data_ptr + b->offset * ele_size
        : NULL;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    #define MATMAT_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                  \
        do {                                                                          \
            const TYPE *pa = (const TYPE *)a_data;                                    \
            const TYPE *pb = (const TYPE *)b_data;                                    \
            TYPE *pr = (TYPE *)out_data;                                              \
            for (size_t m = 0; m < M; ++m) {                                          \
                for (size_t n = 0; n < N; ++n) {                                      \
                    float acc = 0.0f;                                                 \
                    for (size_t k = 0; k < K; ++k) {                                  \
                        acc += TO_FLOAT(pa[m * K + k]) * TO_FLOAT(pb[k * N + n]);     \
                    }                                                                 \
                    pr[m * N + n] = FROM_FLOAT(acc);                                  \
                }                                                                     \
            }                                                                         \
        } while (0)

    #define MATMAT_INT(TYPE)                                                          \
        do {                                                                          \
            const TYPE *pa = (const TYPE *)a_data;                                    \
            const TYPE *pb = (const TYPE *)b_data;                                    \
            TYPE *pr = (TYPE *)out_data;                                              \
            for (size_t m = 0; m < M; ++m) {                                          \
                for (size_t n = 0; n < N; ++n) {                                      \
                    i64 acc = 0;                                                      \
                    for (size_t k = 0; k < K; ++k) {                                  \
                        acc += (i64)pa[m * K + k] * (i64)pb[k * N + n];               \
                    }                                                                 \
                    pr[m * N + n] = (TYPE)acc;                                        \
                }                                                                     \
            }                                                                         \
        } while (0)

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            const float *pb = (const float *)b_data;
            float *pr = (float *)out_data;
            if (result->numel > 0) {
                memset(pr, 0, result->numel * sizeof(float));
                for (size_t m = 0; m < M; ++m) {
                    float *orow = pr + m * N;
                    for (size_t k = 0; k < K; ++k) {
                        float av = pa[m * K + k];
                        const float *brow = pb + k * N;
                        for (size_t n = 0; n < N; ++n) {
                            orow[n] += av * brow[n];
                        }
                    }
                }
            }
            break;
        }
        case FLOAT16:
            MATMAT_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            MATMAT_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        case INT64:
            MATMAT_INT(i64);
            break;
        case INT32:
            MATMAT_INT(i32);
            break;
        case INT8:
            MATMAT_INT(i8);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef MATMAT_INT
    #undef MATMAT_FLOAT

    return TENSOR_OK;
}

TensorStatus tensor_addmm_cpu_op(Tensor *result, Tensor *a, Tensor *b, Tensor *c,
                                 double beta, double alpha) {
    if (!result || !a || !b || !c || !result->storage || !a->storage ||
        !b->storage || !c->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (a->device.type != CPU || b->device.type != CPU ||
        c->device.type != CPU || result->device.type != CPU) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (a->ndim != 2 || b->ndim != 2 || c->ndim != 2 || result->ndim != 2) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    if (result->numel > 0 && !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (b->numel > 0 && !b->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (c->numel > 0 && !c->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (result->numel == 0) return TENSOR_OK;

    size_t M = (size_t)a->shape[0];
    size_t K = (size_t)a->shape[1];
    size_t N = (size_t)b->shape[1];

    const char *a_data = a->storage->data_ptr
        ? (const char *)a->storage->data_ptr + a->offset * ele_size
        : NULL;
    const char *b_data = b->storage->data_ptr
        ? (const char *)b->storage->data_ptr + b->offset * ele_size
        : NULL;
    const char *c_data = c->storage->data_ptr
        ? (const char *)c->storage->data_ptr + c->offset * ele_size
        : NULL;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    #define ADDMM_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                  \
        do {                                                                         \
            const TYPE *pa = (const TYPE *)a_data;                                   \
            const TYPE *pb = (const TYPE *)b_data;                                   \
            const TYPE *pc = (const TYPE *)c_data;                                   \
            TYPE *pr = (TYPE *)out_data;                                             \
            for (size_t m = 0; m < M; ++m) {                                         \
                for (size_t n = 0; n < N; ++n) {                                     \
                    float acc = 0.0f;                                                \
                    for (size_t k = 0; k < K; ++k) {                                 \
                        acc += TO_FLOAT(pa[m * K + k]) * TO_FLOAT(pb[k * N + n]);    \
                    }                                                                \
                    double value = beta * (double)TO_FLOAT(pc[m * N + n]) +          \
                                   alpha * (double)acc;                              \
                    pr[m * N + n] = FROM_FLOAT((float)value);                        \
                }                                                                    \
            }                                                                        \
        } while (0)

    #define ADDMM_INT(TYPE)                                                          \
        do {                                                                         \
            const TYPE *pa = (const TYPE *)a_data;                                   \
            const TYPE *pb = (const TYPE *)b_data;                                   \
            const TYPE *pc = (const TYPE *)c_data;                                   \
            TYPE *pr = (TYPE *)out_data;                                             \
            for (size_t m = 0; m < M; ++m) {                                         \
                for (size_t n = 0; n < N; ++n) {                                     \
                    i64 acc = 0;                                                     \
                    for (size_t k = 0; k < K; ++k) {                                 \
                        acc += (i64)pa[m * K + k] * (i64)pb[k * N + n];              \
                    }                                                                \
                    double value = beta * (double)pc[m * N + n] +                    \
                                   alpha * (double)acc;                              \
                    pr[m * N + n] = (TYPE)value;                                     \
                }                                                                    \
            }                                                                        \
        } while (0)

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            const float *pb = (const float *)b_data;
            const float *pc = (const float *)c_data;
            float *pr = (float *)out_data;
            for (size_t m = 0; m < M; ++m) {
                for (size_t n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (size_t k = 0; k < K; ++k) {
                        acc += pa[m * K + k] * pb[k * N + n];
                    }
                    double value = beta * (double)pc[m * N + n] +
                                   alpha * (double)acc;
                    pr[m * N + n] = (float)value;
                }
            }
            break;
        }
        case FLOAT16:
            ADDMM_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            ADDMM_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        case INT64:
            ADDMM_INT(i64);
            break;
        case INT32:
            ADDMM_INT(i32);
            break;
        case INT8:
            ADDMM_INT(i8);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef ADDMM_INT
    #undef ADDMM_FLOAT

    return TENSOR_OK;
}
