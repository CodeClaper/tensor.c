#include "tensor_core.h"
#include "tensor.h"
#include "tensor_utils.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#define TENSOR_MEM_ALIGNMENT 64

static void *aligned_malloc(size_t size, size_t alignment) {
    size_t aligned_size = (size + alignment - 1) & ~(alignment -1);
#if defined(_MSC_VER)
    return _aligned_malloc(aligned_size, alignment);
#else
    return aligned_alloc(alignment, aligned_size);
#endif
}

static void aligned_free(void *ptr) {
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

Tensor *tensor_create(DType dtype, i64 ndim, i64 *shape) {
    if (ndim < 0 || ndim > TENSOR_MAX_DIM) return NULL;
    if (ndim > 0 && shape == NULL) return NULL;

    size_t ele_size = dtype_size(dtype);
    if (ele_size == 0) return NULL;

    /* Compute the number of elements, guarding against overflow. */
    size_t numel = 1;
    for (i64 i = 0; i < ndim; ++i) {
        if (shape[i] < 0) return NULL;
        if (shape[i] != 0 && numel > SIZE_MAX / (size_t)shape[i]) return NULL;
        numel *= (size_t)shape[i];
    }
    if (numel != 0 && ele_size > SIZE_MAX / numel) return NULL;
    size_t bytes = numel * ele_size;

    Tensor *tensor = (Tensor *) calloc(1, sizeof(Tensor));
    if (!tensor) return NULL;

    Storage *storage = (Storage *) calloc(1, sizeof(Storage));
    if (!storage) {
        free(tensor);
        return NULL;
    }

    void *data = NULL;
    if (bytes > 0) {
        data = aligned_malloc(bytes, TENSOR_MEM_ALIGNMENT);
        if (!data) {
            free(storage);
            free(tensor);
            return NULL;
        }
    }

    storage->data_ptr = data;
    storage->bytes = bytes;
    storage->device.type = CPU;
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

    return tensor;
}


Tensor *tensor_create_randn(DType dtype, i64 ndim, i64 *shape) {
    if (dtype != FLOAT32 && dtype != FLOAT16 && dtype != BFLOAT16) return NULL;

    Tensor *tensor = tensor_create(dtype, ndim, shape);
    if (!tensor) return NULL;

    for (size_t i = 0; i < tensor->numel; ++i) {
        float value = (float)rand_normal();
        switch (dtype) {
            case FLOAT32:
                ((float *)tensor->storage->data_ptr)[i] = value;
                break;
            case FLOAT16:
                ((u16 *)tensor->storage->data_ptr)[i] = float_to_f16(value);
                break;
            case BFLOAT16:
                ((u16 *)tensor->storage->data_ptr)[i] = float_to_bf16(value);
                break;
            default: 
                tensor_free(tensor);
                return NULL;
        }
    }

    return tensor;
}


Tensor *tensor_create_zeros(DType dtype, i64 ndim, i64 *shape) {
    Tensor *tensor = tensor_create(dtype, ndim, shape);
    if (!tensor) return NULL;
    if (tensor->storage->data_ptr && tensor->storage->bytes > 0) 
        memset(tensor->storage->data_ptr, 0, tensor->storage->bytes);

    return tensor;
}


Tensor *tensor_create_ones(DType dtype, i64 ndim, i64 *shape) {
    Tensor *tensor = tensor_create(dtype, ndim, shape);
    if (!tensor) return NULL;

    void *data = tensor->storage->data_ptr;
    if (!data) return tensor;

    for (size_t i = 0; i < tensor->numel; ++i) {
        switch (dtype) {
            case FLOAT32:
                ((float *)data)[i] = 1.0f;
                break;
            case FLOAT16:
                ((u16 *)data)[i] = float_to_f16(1.0f);
                break;
            case BFLOAT16:
                ((u16 *)data)[i] = float_to_bf16(1.0f);
                break;
            case INT64:
                ((i64 *)data)[i] = 1;
                break;
            case INT32:
                ((i32 *)data)[i] = 1;
                break;
            case INT8:
                ((i8 *)data)[i] = 1;
                break;
            case BOOL:
                ((bool *)data)[i] = true;
                break;
            default:
                tensor_free(tensor);
                return NULL;
        }
    }

    return tensor;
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
                aligned_free(storage->data_ptr);
            }
            free(storage);
        }
        tensor->storage = NULL;
    }

    free(tensor);
}

bool tensor_is_contiguous(Tensor *tensor) {
    i64 expeceted = 1;
    for (i64 i = tensor->ndim - 1; i >= 0; --i) {
        if (tensor->shape[i] == 1) continue;
        if (tensor->stride[i] != expeceted) return false;
        expeceted *= tensor->shape[i];
    }
    return true;
}

void *tensor_get_ptr(Tensor *tensor, i64 *indices) {
    if (!tensor || !tensor->storage || !tensor->storage->data_ptr) return NULL;
    if (tensor->ndim > 0 && !indices) return NULL;

    size_t ele_size = dtype_size(tensor->dtype);
    if (ele_size == 0) return NULL;

    size_t element_offset = 0;
    for (i64 i = 0; i < tensor->ndim; ++i) {
        if (indices[i] < 0 || indices[i] >= tensor->shape[i]) return NULL;
        element_offset += (size_t)indices[i] * (size_t)tensor->stride[i];
    }

    return (char *)tensor->storage->data_ptr +
           (tensor->offset + element_offset) * ele_size;
}


void *tensor_set_ptr(Tensor *tensor, i64 *indices, void *value) {
    if (!tensor || !tensor->storage || !tensor->storage->data_ptr || !value) return NULL;
    if (tensor->ndim > 0 && !indices) return NULL;

    size_t ele_size = dtype_size(tensor->dtype);
    if (ele_size == 0) return NULL;

    size_t element_offset = 0;
    for (i64 i = 0; i < tensor->ndim; ++i) {
        if (indices[i] < 0 || indices[i] >= tensor->shape[i]) return NULL;
        element_offset += (size_t)indices[i] * (size_t)tensor->stride[i];
    }
    
    memcpy((char *)tensor->storage->data_ptr + 
           (tensor->offset + element_offset) * ele_size, 
           value, ele_size);
    return value;
}
