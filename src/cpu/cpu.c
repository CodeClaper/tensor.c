#include "cpu.h"
#include <stdlib.h>

#define CPU_MEM_ALIGNMENT 64

TensorStatus cpu_malloc(void **out, size_t size) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (size == 0) return TENSOR_OK;

    size_t aligned_size = (size + CPU_MEM_ALIGNMENT - 1) & ~(CPU_MEM_ALIGNMENT - 1);
#if defined(_MSC_VER)
    void *ptr = _aligned_malloc(aligned_size, CPU_MEM_ALIGNMENT);
#else
    void *ptr = aligned_alloc(CPU_MEM_ALIGNMENT, aligned_size);
#endif
    if (!ptr) return TENSOR_ERR_OUT_OF_MEMORY;
    *out = ptr;
    return TENSOR_OK;
}

TensorStatus cpu_free(void *ptr) {
    if (!ptr) return TENSOR_OK;
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
    return TENSOR_OK;
}
