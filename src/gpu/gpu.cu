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

TensorStatus gpu_memcpy(void *dst, const void *src, size_t size,
                        DeviceType dst_device, DeviceType src_device) {
    if (size == 0) return TENSOR_OK;
    if (!dst || !src) return TENSOR_ERR_NULL_PTR;

    cudaMemcpyKind kind;
    if (src_device == CPU && dst_device == CUDA) {
        kind = cudaMemcpyHostToDevice;
    } else if (src_device == CUDA && dst_device == CPU) {
        kind = cudaMemcpyDeviceToHost;
    } else if (src_device == CUDA && dst_device == CUDA) {
        kind = cudaMemcpyDeviceToDevice;
    } else {
        return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaMemcpy(dst, src, size, kind);
    if (err == cudaSuccess) return TENSOR_OK;
    if (err == cudaErrorMemoryAllocation) return TENSOR_ERR_OUT_OF_MEMORY;
    return TENSOR_ERR_UNSUPPORTED;
}
