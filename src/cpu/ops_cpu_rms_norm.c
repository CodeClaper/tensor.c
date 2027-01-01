#include "ops_cpu.h"
#include "../tensor_core.h"
#include "../tensor_utils.h"
#include <math.h>
#include <stddef.h>

static inline float rms_norm_float_identity(float x) { return x; }

TensorStatus tensor_rsm_norm_cpu_op(Tensor *result, Tensor *a, Tensor *weight,
                                    i64 groups, i64 norm_size, float eps) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CPU || result->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;
    if (result->dtype != a->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (groups < 0 || norm_size <= 0) return TENSOR_ERR_INVALID_DIM;
    if ((size_t)groups * (size_t)norm_size != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;
    if (result->numel != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;
    if (a->dtype != FLOAT32 && a->dtype != FLOAT16 && a->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->numel == 0) return TENSOR_OK;
    if (!a->storage->data_ptr || !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (weight && (!weight->storage || !weight->storage->data_ptr)) return TENSOR_ERR_NULL_PTR;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;
    const char *w_data = weight
        ? (const char *)weight->storage->data_ptr + weight->offset * ele_size
        : NULL;

    #define RMS_NORM_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                     \
        do {                                                                               \
            const TYPE *pa = (const TYPE *)a_data;                                         \
            const TYPE *pw = (const TYPE *)w_data;                                         \
            TYPE *pr = (TYPE *)out_data;                                                   \
            size_t n = (size_t)norm_size;                                                  \
            for (i64 g = 0; g < groups; ++g) {                                             \
                size_t base = (size_t)g * n;                                               \
                float sum_sq = 0.0f;                                                       \
                for (size_t i = 0; i < n; ++i) {                                           \
                    float v = TO_FLOAT(pa[base + i]);                                      \
                    sum_sq += v * v;                                                       \
                }                                                                          \
                float inv_rms = 1.0f / sqrtf(sum_sq / (float)n + eps);                     \
                for (size_t i = 0; i < n; ++i) {                                           \
                    float v = TO_FLOAT(pa[base + i]) * inv_rms;                            \
                    if (pw) v *= TO_FLOAT(pw[i]);                                          \
                    pr[base + i] = FROM_FLOAT(v);                                          \
                }                                                                          \
            }                                                                              \
        } while (0)

    switch (a->dtype) {
        case FLOAT32:
            RMS_NORM_FLOAT(float, rms_norm_float_identity, rms_norm_float_identity);
            break;
        case FLOAT16:
            RMS_NORM_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            RMS_NORM_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef RMS_NORM_FLOAT

    return TENSOR_OK;
}
