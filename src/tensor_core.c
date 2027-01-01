#include "tensor_core.h"
#include "tensor.h"
#include "tensor_utils.h"
#include "cpu/cpu.h"
#include "gpu/gpu.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static TensorStatus copy_host_to_tensor(Tensor *tensor, const void *src) {
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    if (tensor->storage->bytes == 0) return TENSOR_OK;
    if (!src) return TENSOR_ERR_NULL_PTR;

    switch (tensor->device.type) {
        case CPU:
            memcpy(tensor->storage->data_ptr, src, tensor->storage->bytes);
            return TENSOR_OK;
        case CUDA:
            return gpu_memcpy(tensor->storage->data_ptr, src, tensor->storage->bytes, CUDA, CPU);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_create(Tensor **out, DType dtype, i64 ndim, i64 *shape, DeviceType device) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (device != CPU && device != CUDA) return TENSOR_ERR_UNSUPPORTED;

    if (ndim < 0 || ndim > TENSOR_MAX_DIM) return TENSOR_ERR_INVALID_DIM;
    if (ndim > 0 && shape == NULL) return TENSOR_ERR_NULL_PTR;

    size_t ele_size = dtype_size(dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    /* Compute the number of elements, guarding against overflow. */
    size_t numel = 1;
    for (i64 i = 0; i < ndim; ++i) {
        if (shape[i] < 0) return TENSOR_ERR_INVALID_DIM;
        if (shape[i] != 0 && numel > SIZE_MAX / (size_t)shape[i]) {
            return TENSOR_ERR_INVALID_DIM;
        }
        numel *= (size_t)shape[i];
    }
    if (numel != 0 && ele_size > SIZE_MAX / numel) {
        return TENSOR_ERR_INVALID_DIM;
    }
    size_t bytes = numel * ele_size;

    Tensor *tensor = (Tensor *) calloc(1, sizeof(Tensor));
    if (!tensor) return TENSOR_ERR_OUT_OF_MEMORY;

    Storage *storage = (Storage *) calloc(1, sizeof(Storage));
    if (!storage) {
        free(tensor);
        return TENSOR_ERR_OUT_OF_MEMORY;
    }

    void *data = NULL;
    if (bytes > 0) {
        TensorStatus status = TENSOR_OK;
        switch (device) {
            case CPU:
                status = cpu_malloc(&data, bytes);
                break;
            case CUDA:
                status = gpu_malloc(&data, bytes);
                break;
            default:
                status = TENSOR_ERR_UNSUPPORTED;
                break;
        }
        if (status != TENSOR_OK) {
            free(storage);
            free(tensor);
            return status;
        }
    }

    storage->data_ptr = data;
    storage->bytes = bytes;
    storage->device.type = device;
    storage->device.index = 0;
    storage->ref_count = 1;

    tensor->storage = storage;
    tensor->offset = 0;
    tensor->ndim = ndim;
    tensor->numel = numel;
    tensor->dtype = dtype;
    tensor->device = storage->device;
    tensor->is_contiguous = true;
    tensor->requires_grad = false;
    tensor->is_view = false;
    tensor->grad = NULL;
    tensor->grad_fn = NULL;

    for (i64 i = 0; i < ndim; ++i) {
        tensor->shape[i] = shape[i];
    }
    if (ndim > 0) {
        tensor->stride[ndim - 1] = 1;
        for (i64 i = ndim - 2; i >= 0; --i) {
            tensor->stride[i] = tensor->stride[i + 1] * tensor->shape[i + 1];
        }
    }

    *out = tensor;
    return TENSOR_OK;
}


TensorStatus tensor_create_randn(Tensor **out, DType dtype, i64 ndim, i64 *shape, DeviceType device) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (dtype != FLOAT32 && dtype != FLOAT16 && dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    Tensor *tensor = NULL;
    TensorStatus status = tensor_create(&tensor, dtype, ndim, shape, device);
    if (status != TENSOR_OK) return status;

    size_t bytes = tensor->storage->bytes;
    void *host = NULL;
    if (bytes > 0) {
        host = malloc(bytes);
        if (!host) {
            tensor_free(tensor);
            return TENSOR_ERR_OUT_OF_MEMORY;
        }
    }

    for (size_t i = 0; i < tensor->numel; ++i) {
        float value = (float)rand_normal();
        switch (dtype) {
            case FLOAT32:
                ((float *)host)[i] = value;
                break;
            case FLOAT16:
                ((u16 *)host)[i] = float_to_f16(value);
                break;
            case BFLOAT16:
                ((u16 *)host)[i] = float_to_bf16(value);
                break;
            default:
                free(host);
                tensor_free(tensor);
                return TENSOR_ERR_UNSUPPORTED;
        }
    }

    if (bytes > 0) {
        status = copy_host_to_tensor(tensor, host);
        free(host);
        if (status != TENSOR_OK) {
            tensor_free(tensor);
            return status;
        }
    }

    *out = tensor;
    return TENSOR_OK;
}


TensorStatus tensor_create_zeros(Tensor **out, DType dtype, i64 ndim, i64 *shape, DeviceType device) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;

    Tensor *tensor = NULL;
    TensorStatus status = tensor_create(&tensor, dtype, ndim, shape, device);
    if (status != TENSOR_OK) return status;

    if (tensor->storage->bytes > 0) {
        void *host = calloc(1, tensor->storage->bytes);
        if (!host) {
            tensor_free(tensor);
            return TENSOR_ERR_OUT_OF_MEMORY;
        }
        status = copy_host_to_tensor(tensor, host);
        free(host);
        if (status != TENSOR_OK) {
            tensor_free(tensor);
            return status;
        }
    }

    *out = tensor;
    return TENSOR_OK;
}

TensorStatus tensor_create_ones(Tensor **out, DType dtype, i64 ndim, i64 *shape, DeviceType device) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;

    Tensor *tensor = NULL;
    TensorStatus status = tensor_create(&tensor, dtype, ndim, shape, device);
    if (status != TENSOR_OK) return status;

    if (tensor->storage->bytes == 0) {
        *out = tensor;
        return TENSOR_OK;
    }

    void *host = malloc(tensor->storage->bytes);
    if (!host) {
        tensor_free(tensor);
        return TENSOR_ERR_OUT_OF_MEMORY;
    }

    for (size_t i = 0; i < tensor->numel; ++i) {
        switch (dtype) {
            case FLOAT32:
                ((float *)host)[i] = 1.0f;
                break;
            case FLOAT16:
                ((u16 *)host)[i] = float_to_f16(1.0f);
                break;
            case BFLOAT16:
                ((u16 *)host)[i] = float_to_bf16(1.0f);
                break;
            case INT64:
                ((i64 *)host)[i] = 1;
                break;
            case INT32:
                ((i32 *)host)[i] = 1;
                break;
            case INT8:
                ((i8 *)host)[i] = 1;
                break;
            case BOOL:
                ((bool *)host)[i] = true;
                break;
            default:
                free(host);
                tensor_free(tensor);
                return TENSOR_ERR_UNSUPPORTED;
        }
    }

    status = copy_host_to_tensor(tensor, host);
    free(host);
    if (status != TENSOR_OK) {
        tensor_free(tensor);
        return status;
    }

    *out = tensor;
    return TENSOR_OK;
}

TensorStatus tensor_create_from_data(Tensor **out, DType dtype, i64 ndim, i64 *shape, const void *data_ptr, DeviceType device) {
    if (data_ptr == NULL) return TENSOR_ERR_NULL_PTR;
    TensorStatus status = tensor_create(out, dtype, ndim, shape, device);
    if (status != TENSOR_OK) return status;
    status = copy_host_to_tensor(*out, data_ptr);
    if (status != TENSOR_OK) {
        tensor_free(*out);
        *out = NULL;
        return status;
    }
    return TENSOR_OK;
}

TensorStatus tensor_is_contiguous(Tensor *tensor, bool *out) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = false;
    if (!tensor) return TENSOR_ERR_NULL_PTR;

    i64 expeceted = 1;
    for (i64 i = tensor->ndim - 1; i >= 0; --i) {
        if (tensor->shape[i] == 1) continue;
        if (tensor->stride[i] != expeceted) return TENSOR_OK;
        expeceted *= tensor->shape[i];
    }
    *out = true;
    return TENSOR_OK;
}

TensorStatus tensor_get_ptr(Tensor *tensor, i64 *indices, void **out) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage || !tensor->storage->data_ptr) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (tensor->ndim > 0 && !indices) return TENSOR_ERR_NULL_PTR;

    size_t ele_size = dtype_size(tensor->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    size_t element_offset = 0;
    for (i64 i = 0; i < tensor->ndim; ++i) {
        if (indices[i] < 0 || indices[i] >= tensor->shape[i]) {
            return TENSOR_ERR_INVALID_DIM;
        }
        element_offset += (size_t)indices[i] * (size_t)tensor->stride[i];
    }

    *out = (char *)tensor->storage->data_ptr +
           (tensor->offset + element_offset) * ele_size;
    return TENSOR_OK;
}


TensorStatus tensor_set_ptr(Tensor *tensor, i64 *indices, void *value) {
    if (!tensor || !tensor->storage || !tensor->storage->data_ptr || !value) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (tensor->ndim > 0 && !indices) return TENSOR_ERR_NULL_PTR;

    size_t ele_size = dtype_size(tensor->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    size_t element_offset = 0;
    for (i64 i = 0; i < tensor->ndim; ++i) {
        if (indices[i] < 0 || indices[i] >= tensor->shape[i]) {
            return TENSOR_ERR_INVALID_DIM;
        }
        element_offset += (size_t)indices[i] * (size_t)tensor->stride[i];
    }

    memcpy((char *)tensor->storage->data_ptr +
           (tensor->offset + element_offset) * ele_size,
           value, ele_size);
    return TENSOR_OK;
}

TensorStatus tensor_to_device(Tensor **out, Tensor *tensor, Device device) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!tensor || !tensor->storage) return TENSOR_ERR_NULL_PTR;
    if (device.type != CPU && device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;

    size_t bytes = tensor->storage->bytes;
    if (bytes > 0 && !tensor->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = (Tensor *)calloc(1, sizeof(Tensor));
    if (!result) return TENSOR_ERR_OUT_OF_MEMORY;

    Storage *storage = (Storage *)calloc(1, sizeof(Storage));
    if (!storage) {
        free(result);
        return TENSOR_ERR_OUT_OF_MEMORY;
    }

    void *data = NULL;
    if (bytes > 0) {
        TensorStatus status = (device.type == CPU)
            ? cpu_malloc(&data, bytes)
            : gpu_malloc(&data, bytes);
        if (status != TENSOR_OK) {
            free(storage);
            free(result);
            return status;
        }

        if (tensor->storage->device.type == CPU && device.type == CPU) {
            memcpy(data, tensor->storage->data_ptr, bytes);
            status = TENSOR_OK;
        } else {
            status = gpu_memcpy(data, tensor->storage->data_ptr, bytes,
                                device.type, tensor->storage->device.type);
        }
        if (status != TENSOR_OK) {
            if (device.type == CPU) cpu_free(data);
            else gpu_free(data);
            free(storage);
            free(result);
            return status;
        }
    }

    storage->data_ptr = data;
    storage->bytes = bytes;
    storage->device = device;
    storage->ref_count = 1;

    result->storage = storage;
    result->offset = tensor->offset;
    result->ndim = tensor->ndim;
    memcpy(result->shape, tensor->shape, sizeof(result->shape));
    memcpy(result->stride, tensor->stride, sizeof(result->stride));
    result->numel = tensor->numel;
    result->dtype = tensor->dtype;
    result->device = device;
    result->is_contiguous = tensor->is_contiguous;
    result->requires_grad = tensor->requires_grad;
    result->is_view = tensor->is_view;
    result->grad = NULL;
    result->grad_fn = NULL;

    *out = result;
    return TENSOR_OK;
}

void tensor_free(Tensor *tensor) {
    if (!tensor) return;

    /* Free accumulated gradient (guarding against a self-reference). */
    if (tensor->grad && tensor->grad != tensor) {
        tensor_free(tensor->grad);
        tensor->grad = NULL;
    }

    Storage *storage = tensor->storage;
    if (storage) {
        if (--storage->ref_count <= 0) {
            if (storage->data_ptr) {
                switch (storage->device.type) {
                    case CPU:
                        cpu_free(storage->data_ptr);
                        break;
                    case CUDA:
                        gpu_free(storage->data_ptr);
                        break;
                    default:
                        break;
                }
            }
            free(storage);
        }
        tensor->storage = NULL;
    }

    free(tensor);
}
