#include "ops_cpu.h"
#include "../tensor_core.h"
#include "../tensor_utils.h"
#include <math.h>
#include <stddef.h>

static inline float mse_float_identity(float x) { return x; }

TensorStatus tensor_mse_loss_cpu_op(Tensor *result, Tensor *input, Tensor *target,
                                    TensorReduceKind reduce) {
    if (!result || !input || !target || !result->storage || !input->storage || !target->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (input->device.type != CPU || target->device.type != CPU || result->device.type != CPU) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->device.index != target->device.index || input->device.index != result->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (input->dtype != target->dtype || input->dtype != result->dtype) {
        return TENSOR_ERR_DTYPE_MISMATCH;
    }
    if (reduce != TENSOR_REDUCE_NONE && reduce != TENSOR_REDUCE_MEAN && reduce != TENSOR_REDUCE_SUM) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t expected_numel = (reduce == TENSOR_REDUCE_NONE) ? input->numel : 1;
    if (input->numel != target->numel || result->numel != expected_numel) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (input->dtype != FLOAT32 && input->dtype != FLOAT16 && input->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t ele_size = dtype_size(input->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (result->numel > 0 && !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (input->numel == 0) {
        if (reduce == TENSOR_REDUCE_NONE) return TENSOR_OK;
        float fill = (reduce == TENSOR_REDUCE_MEAN) ? NAN : 0.0f;
        char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;
        switch (input->dtype) {
            case FLOAT32:
                ((float *)out_data)[0] = fill;
                break;
            case FLOAT16:
                ((u16 *)out_data)[0] = float_to_f16(fill);
                break;
            case BFLOAT16:
                ((u16 *)out_data)[0] = float_to_bf16(fill);
                break;
            default:
                return TENSOR_ERR_UNSUPPORTED;
        }
        return TENSOR_OK;
    }
    if (!input->storage->data_ptr || !target->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    const char *in_data = (const char *)input->storage->data_ptr + input->offset * ele_size;
    const char *target_data = (const char *)target->storage->data_ptr + target->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    #define MSE_LOSS_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                      \
        do {                                                                                \
            const TYPE *pi = (const TYPE *)in_data;                                         \
            const TYPE *pt = (const TYPE *)target_data;                                     \
            TYPE *pr = (TYPE *)out_data;                                                    \
            if (reduce == TENSOR_REDUCE_NONE) {                                             \
                for (size_t i = 0; i < input->numel; ++i) {                                 \
                    float d = TO_FLOAT(pi[i]) - TO_FLOAT(pt[i]);                            \
                    pr[i] = FROM_FLOAT(d * d);                                              \
                }                                                                           \
            } else {                                                                        \
                float acc = 0.0f;                                                           \
                for (size_t i = 0; i < input->numel; ++i) {                                 \
                    float d = TO_FLOAT(pi[i]) - TO_FLOAT(pt[i]);                            \
                    acc += d * d;                                                           \
                }                                                                           \
                if (reduce == TENSOR_REDUCE_MEAN) {                                         \
                    acc /= (float)input->numel;                                             \
                }                                                                           \
                pr[0] = FROM_FLOAT(acc);                                                    \
            }                                                                               \
        } while (0)

    switch (input->dtype) {
        case FLOAT32:
            MSE_LOSS_FLOAT(float, mse_float_identity, mse_float_identity);
            break;
        case FLOAT16:
            MSE_LOSS_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            MSE_LOSS_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef MSE_LOSS_FLOAT

    return TENSOR_OK;
}

TensorStatus tensor_mse_loss_backward_cpu_op(Tensor *result, Tensor *grad_output,
                                             Tensor *input, Tensor *target,
                                             TensorReduceKind reduce) {
    if (!result || !grad_output || !input || !target ||
        !result->storage || !grad_output->storage ||
        !input->storage || !target->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (input->device.type != CPU || target->device.type != CPU ||
        grad_output->device.type != CPU || result->device.type != CPU) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->device.index != target->device.index ||
        input->device.index != grad_output->device.index ||
        input->device.index != result->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (input->dtype != target->dtype || input->dtype != grad_output->dtype ||
        input->dtype != result->dtype) {
        return TENSOR_ERR_DTYPE_MISMATCH;
    }
    if (reduce != TENSOR_REDUCE_NONE && reduce != TENSOR_REDUCE_MEAN &&
        reduce != TENSOR_REDUCE_SUM) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->numel != target->numel || result->numel != input->numel) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (reduce == TENSOR_REDUCE_NONE) {
        if (grad_output->numel != input->numel) return TENSOR_ERR_SHAPE_MISMATCH;
    } else if (grad_output->numel != 1) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (input->dtype != FLOAT32 && input->dtype != FLOAT16 && input->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t ele_size = dtype_size(input->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (input->numel == 0) return TENSOR_OK;
    if (!input->storage->data_ptr || !target->storage->data_ptr ||
        !grad_output->storage->data_ptr || !result->storage->data_ptr) {
        return TENSOR_ERR_NULL_PTR;
    }

    const char *in_data = (const char *)input->storage->data_ptr + input->offset * ele_size;
    const char *target_data = (const char *)target->storage->data_ptr + target->offset * ele_size;
    const char *grad_data = (const char *)grad_output->storage->data_ptr + grad_output->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    #define MSE_LOSS_BACKWARD_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                             \
        do {                                                                                \
            const TYPE *pi = (const TYPE *)in_data;                                         \
            const TYPE *pt = (const TYPE *)target_data;                                     \
            const TYPE *pg = (const TYPE *)grad_data;                                       \
            TYPE *pr = (TYPE *)out_data;                                                    \
            float scale = (reduce == TENSOR_REDUCE_MEAN)                                    \
                ? 2.0f / (float)input->numel                                                \
                : 2.0f;                                                                     \
            if (reduce == TENSOR_REDUCE_NONE) {                                             \
                for (size_t i = 0; i < input->numel; ++i) {                                 \
                    float d = TO_FLOAT(pi[i]) - TO_FLOAT(pt[i]);                            \
                    pr[i] = FROM_FLOAT(scale * d * TO_FLOAT(pg[i]));                        \
                }                                                                           \
            } else {                                                                        \
                float g = TO_FLOAT(pg[0]);                                                  \
                for (size_t i = 0; i < input->numel; ++i) {                                 \
                    float d = TO_FLOAT(pi[i]) - TO_FLOAT(pt[i]);                            \
                    pr[i] = FROM_FLOAT(scale * g * d);                                      \
                }                                                                           \
            }                                                                               \
        } while (0)

    switch (input->dtype) {
        case FLOAT32:
            MSE_LOSS_BACKWARD_FLOAT(float, mse_float_identity, mse_float_identity);
            break;
        case FLOAT16:
            MSE_LOSS_BACKWARD_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            MSE_LOSS_BACKWARD_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef MSE_LOSS_BACKWARD_FLOAT

    return TENSOR_OK;
}
