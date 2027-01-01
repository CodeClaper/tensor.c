#ifndef __TENSOR_H__
#define __TENSOR_H__

#include <stddef.h>
#include <stdbool.h>
#include "def.h"

#define TENSOR_MAX_DIM 8
typedef enum {
    TENSOR_OK = 0,               // Operation succeeded (by convention 0 means no error)

    TENSOR_ERR_NULL_PTR,         // A NULL pointer was passed (e.g. t or t->data is NULL)
    TENSOR_ERR_OUT_OF_MEMORY,    // Memory allocation failed (malloc / aligned_alloc returned NULL)

    // --- Metadata and dimension validation errors ---
    TENSOR_ERR_INVALID_DIM,      // Invalid dimension argument (e.g. ndim <= 0, axis out of range, or array index out of bounds)
    TENSOR_ERR_SHAPE_MISMATCH,   // Shape mismatch (e.g. adding tensors of different shapes, misaligned inner dimensions in matmul, or reshape with unequal total element count)
    TENSOR_ERR_DTYPE_MISMATCH,   // Data type mismatch (e.g. calling an int32 interface on a float32 tensor, or two tensors with different dtypes)
    TENSOR_ERR_DEVICE_MISMATCH,  // Operands are on different devices.

    // --- Memory layout and hardware support errors ---
    TENSOR_ERR_NOT_CONTIGUOUS,   // Non-contiguous memory (an op or view requiring contiguous memory received a transposed/sliced non-contiguous tensor)
    TENSOR_ERR_UNSUPPORTED,      // Unsupported operation, data type, or hardware device (e.g. passing DEVICE_CUDA to a CPU op)

    // --- File I/O errors (used when serializing/saving/loading) ---
    TENSOR_ERR_IO_FAILED         // Failed to open, read, or write a file
} TensorStatus;

typedef enum DType {
    FLOAT32,
    FLOAT16,
    BFLOAT16,
    INT64,
    INT32,
    INT8,
    BOOL,
} DType;

typedef enum {
    TENSOR_OP_ADD,
    TENSOR_OP_SUB,
    TENSOR_OP_MUL,
    TENSOR_OP_DIV,
    TENSOR_OP_MAXIMUM,
    TENSOR_OP_MINIMUM,
    TENSOR_OP_SUM,
    TENSOR_OP_MEAN,
    TENSOR_OP_NEG,
    TENSOR_OP_EXP,
    TENSOR_OP_SQRT,
    TENSOR_OP_SIN,
    TENSOR_OP_COS,
    TENSOR_OP_MATMAT,
} TensorOpKind;

typedef enum {
    TENSOR_REDUCE_NONE = 0,
    TENSOR_REDUCE_MEAN = 1,
    TENSOR_REDUCE_SUM  = 2,
} TensorReduceKind;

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
