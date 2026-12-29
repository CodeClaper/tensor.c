#ifndef __NN_UTILS_H__
#define __NN_UTILS_H__

#include "../tensor.h"
#include "../tensor_core.h"
#include "../tensorce_ops.h"
#include "../tensor_utils.h"
#include <stdbool.h>
#include <stddef.h>

static inline bool nn_is_float_dtype(DType dtype) {
    return dtype == FLOAT32 || dtype == FLOAT16 || dtype == BFLOAT16;
}

static inline bool nn_is_supported_device(Device device) {
    return device.type == CPU || device.type == CUDA;
}

static inline bool nn_device_equal(Device a, Device b) {
    return a.type == b.type && a.index == b.index;
}

static inline float nn_load_float(const void *base, DType dtype, size_t index) {
    switch (dtype) {
        case FLOAT32:
            return ((const float *)base)[index];
        case FLOAT16:
            return f16_to_float(((const u16 *)base)[index]);
        case BFLOAT16:
            return bf16_to_float(((const u16 *)base)[index]);
        default:
            return 0.0f;
    }
}

static inline void nn_store_float(void *base, DType dtype, size_t index, float value) {
    switch (dtype) {
        case FLOAT32:
            ((float *)base)[index] = value;
            break;
        case FLOAT16:
            ((u16 *)base)[index] = float_to_f16(value);
            break;
        case BFLOAT16:
            ((u16 *)base)[index] = float_to_bf16(value);
            break;
        default:
            break;
    }
}

static inline TensorStatus nn_create_constant(Tensor **out, DType dtype,
                                              i64 ndim, const i64 *shape,
                                              Device device, bool ones) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;

    Tensor *cpu = NULL;
    TensorStatus status = ones
        ? tensor_create_ones(&cpu, dtype, ndim, (i64 *)shape, CPU)
        : tensor_create_zeros(&cpu, dtype, ndim, (i64 *)shape, CPU);
    if (status != TENSOR_OK) return status;

    if (nn_device_equal(device, cpu->device)) {
        *out = cpu;
        return TENSOR_OK;
    }

    Tensor *moved = NULL;
    status = tensor_to_device(&moved, cpu, device);
    tensor_free(cpu);
    if (status != TENSOR_OK) return status;

    *out = moved;
    return TENSOR_OK;
}

static inline TensorStatus nn_to_cpu(Tensor *tensor, Tensor **out, bool *owned) {
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    *owned = false;
    if (tensor->device.type == CPU) {
        *out = tensor;
        return TENSOR_OK;
    }

    Device cpu_device = {CPU, 0};
    Tensor *cpu = NULL;
    TensorStatus status = tensor_to_device(&cpu, tensor, cpu_device);
    if (status != TENSOR_OK) return status;

    *out = cpu;
    *owned = true;
    return TENSOR_OK;
}

static inline TensorStatus nn_from_cpu(Tensor **out, Tensor *cpu_result, Device target) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!cpu_result) return TENSOR_ERR_NULL_PTR;

    if (nn_device_equal(target, cpu_result->device)) {
        *out = cpu_result;
        return TENSOR_OK;
    }

    Tensor *moved = NULL;
    TensorStatus status = tensor_to_device(&moved, cpu_result, target);
    tensor_free(cpu_result);
    if (status != TENSOR_OK) return status;

    *out = moved;
    return TENSOR_OK;
}

#endif
