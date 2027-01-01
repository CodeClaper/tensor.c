#include "ops_cpu.h"
#include "../tensor_core.h"
#include "../tensor_utils.h"
#include <math.h>
#include <stddef.h>

static inline float softmax_float_identity(float x) { return x; }

TensorStatus tensor_softmax_cpu_op(Tensor *result, Tensor *a, i64 axis) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CPU || result->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;
    if (a->ndim <= 0 || axis < 0 || axis >= a->ndim) return TENSOR_ERR_INVALID_DIM;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (result->numel == 0) return TENSOR_OK;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr;

    size_t outer = 1;
    size_t reduce = (size_t)a->shape[axis];
    size_t inner = 1;
    for (i64 d = 0; d < axis; ++d) outer *= (size_t)a->shape[d];
    for (i64 d = axis + 1; d < a->ndim; ++d) inner *= (size_t)a->shape[d];
    if (reduce == 0) return TENSOR_OK;

    size_t slices = outer * inner;

    #define SOFTMAX_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                     \
        do {                                                                              \
            const TYPE *pa = (const TYPE *)a_data;                                        \
            TYPE *pr = (TYPE *)out_data;                                                  \
            for (size_t n = 0; n < slices; ++n) {                                         \
                size_t inner_idx = n % inner;                                             \
                size_t outer_idx = n / inner;                                             \
                size_t base = (outer_idx * reduce) * inner + inner_idx;                   \
                float max_value = TO_FLOAT(pa[base]);                                     \
                for (size_t k = 1; k < reduce; ++k) {                                     \
                    float v = TO_FLOAT(pa[base + k * inner]);                             \
                    if (v > max_value) max_value = v;                                     \
                }                                                                         \
                float sum = 0.0f;                                                         \
                for (size_t k = 0; k < reduce; ++k) {                                     \
                    sum += expf(TO_FLOAT(pa[base + k * inner]) - max_value);              \
                }                                                                         \
                for (size_t k = 0; k < reduce; ++k) {                                     \
                    size_t idx = base + k * inner;                                        \
                    float v = expf(TO_FLOAT(pa[idx]) - max_value) / sum;                  \
                    pr[idx] = FROM_FLOAT(v);                                              \
                }                                                                         \
            }                                                                             \
        } while (0)

    switch (a->dtype) {
        case FLOAT32:
            SOFTMAX_FLOAT(float, softmax_float_identity, softmax_float_identity);
            break;
        case FLOAT16:
            SOFTMAX_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            SOFTMAX_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef SOFTMAX_FLOAT

    return TENSOR_OK;
}
