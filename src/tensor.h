#ifndef __TENSOR_H__
#define __TENSOR_H__

#include <stddef.h>
#include <stdbool.h>
#include "def.h"

#define TENSOR_MAX_DIM 8

typedef enum DType {
    FLOAT32,
    FLOAT16,
    BFLOAT16,
    INT64,
    INT32,
    INT8,
    BOOL,
} DType;

typedef enum DeviceType {
    CPU,
    CUDA,
    METAL
} DeviceType;

typedef struct Device {
    DeviceType type;            // Device type.
    i8 index;                   // Device indx, like: cuda: 0.
} Device;

typedef struct Storage {
    void *data_ptr;             // The ponter to CPU/GPU address.
    size_t bytes;               // Used bytes.
    Device device;              // The device.
    int ref_count;              // Reference count, used for free.
} Storage;

typedef struct Tensor{
    /* Low-level storage data. */
    Storage *storage;           // Shared memory buffer holding the tensor data.
    size_t offset;              // Element offset into storage->data_ptr.
        
    /* Meta data. */
    i64 ndim;                   // Rank
    i64 shape[TENSOR_MAX_DIM];  // Size of each dimension.
    i64 stride[TENSOR_MAX_DIM]; // Step (in elements) between adjacent indices per dimension.
    size_t numel;               // The number of element.

    DType dtype;                // Data type of each element.
    Device device;              // Device where the tensor resides.
    bool is_contiguous;         // Whether elements are stored in contiguous memory order.
    bool requires_grad;         // Whether gradient tracking is enabled.
    bool is_view;               // Wheter tensor is view.
    struct Tensor *grad;        // Accumulated gradient w.r.t. this tensor.
    void *grad_fn;              // Backward function used for autograd.
} Tensor;

#endif
