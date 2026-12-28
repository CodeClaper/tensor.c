#include "gpu.h"
#include <cuda_runtime.h>

TensorStatus gpu_malloc(void **out, size_t size) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (size == 0) return TENSOR_OK;

    cudaError_t err = cudaMalloc(out, size);
    if (err == cudaSuccess) return TENSOR_OK;
    if (err == cudaErrorMemoryAllocation) return TENSOR_ERR_OUT_OF_MEMORY;
    return TENSOR_ERR_UNSUPPORTED;
}

TensorStatus gpu_free(void *ptr) {
    if (!ptr) return TENSOR_OK;
    cudaError_t err = cudaFree(ptr);
    return err == cudaSuccess ? TENSOR_OK : TENSOR_ERR_UNSUPPORTED;
}
