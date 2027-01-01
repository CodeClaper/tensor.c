#include "ops_cpu.h"
#include "../tensor_core.h"
#include "../tensor_utils.h"
#include <math.h>
#include <stddef.h>

static inline float layer_norm_float_identity(float x) { return x; }

TensorStatus tensor_layer_norm_cpu_op(Tensor *result, Tensor *a, Tensor *weight, Tensor *bias,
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
    if (bias && (!bias->storage || !bias->storage->data_ptr)) return TENSOR_ERR_NULL_PTR;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;
    const char *w_data = weight
        ? (const char *)weight->storage->data_ptr + weight->offset * ele_size
        : NULL;
    const char *b_data = bias
        ? (const char *)bias->storage->data_ptr + bias->offset * ele_size
        : NULL;

    #define LAYER_NORM_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                   \
        do {                                                                               \
            const TYPE *pa = (const TYPE *)a_data;                                         \
            const TYPE *pw = (const TYPE *)w_data;                                         \
            const TYPE *pb = (const TYPE *)b_data;                                         \
            TYPE *pr = (TYPE *)out_data;                                                   \
            size_t n = (size_t)norm_size;                                                  \
            for (i64 g = 0; g < groups; ++g) {                                             \
                size_t base = (size_t)g * n;                                               \
                float mean = 0.0f;                                                         \
                for (size_t i = 0; i < n; ++i) {                                           \
                    mean += TO_FLOAT(pa[base + i]);                                        \
                }                                                                          \
                mean /= (float)n;                                                          \
                float var = 0.0f;                                                          \
                for (size_t i = 0; i < n; ++i) {                                           \
                    float d = TO_FLOAT(pa[base + i]) - mean;                               \
                    var += d * d;                                                          \
                }                                                                          \
                var /= (float)n;                                                           \
                float inv_std = 1.0f / sqrtf(var + eps);                                   \
                for (size_t i = 0; i < n; ++i) {                                           \
                    float v = (TO_FLOAT(pa[base + i]) - mean) * inv_std;                   \
                    if (pw) v *= TO_FLOAT(pw[i]);                                          \
                    if (pb) v += TO_FLOAT(pb[i]);                                          \
                    pr[base + i] = FROM_FLOAT(v);                                          \
                }                                                                          \
            }                                                                              \
        } while (0)

    switch (a->dtype) {
        case FLOAT32:
            LAYER_NORM_FLOAT(float, layer_norm_float_identity, layer_norm_float_identity);
            break;
        case FLOAT16:
            LAYER_NORM_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            LAYER_NORM_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef LAYER_NORM_FLOAT

    return TENSOR_OK;
}
