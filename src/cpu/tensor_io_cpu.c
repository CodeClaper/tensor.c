#include <stdio.h>
#include "../tensor_io.h"
#include "../tensor_utils.h"
#include "tensor_io_cpu.h"

#define PRINT_EDGE_ITEMS 3 
#define PRINT_THRESHOLD  8

static void print_single_element(Tensor* tensor, size_t element_offset) {
    const char* ptr = (const char*)tensor->storage->data_ptr +
                      (tensor->offset + element_offset) * dtype_size(tensor->dtype);
    switch (tensor->dtype) {
        case FLOAT32:
            printf("%8.4f", *(const float*)ptr);
            break;
        case FLOAT16:
            printf("0x%04x", *(const uint16_t*)ptr);
            break;
        case BFLOAT16:
            printf("0x%04x", *(const uint16_t*)ptr);
            break;
        case INT64:
            printf("%8lld", (long long)*(const int64_t*)ptr);
            break;
        case INT32:
            printf("%6d", *(const int32_t*)ptr);
            break;
        case INT8:
            printf("%4d", *(const int8_t*)ptr);
            break;
        case BOOL:
            printf("%6s", *(const bool*)ptr ? "true" : "false");
            break;
        default:
            printf("?");
            break;
    }
}

static void print_recursive(Tensor* tensor, int32_t dim, size_t current_offset, int indent) {
    int64_t dim_size = tensor->shape[dim];
    bool summarize = (dim_size > PRINT_THRESHOLD);

    printf("[");

    if (dim == tensor->ndim - 1) {
        for (int64_t i = 0; i < dim_size; ++i) {
            if (summarize && i == PRINT_EDGE_ITEMS) {
                printf(" ..., ");
                i = dim_size - PRINT_EDGE_ITEMS; 
            }
            print_single_element(tensor, current_offset + (size_t)i * tensor->stride[dim]);
            if (i < dim_size - 1) {
                printf(", ");
            }
        }
        printf("]");
        return;
    }

    for (int64_t i = 0; i < dim_size; ++i) {
        if (i > 0) {
            printf(",\n");
            // 维度大于 2 时多换一行，视觉层次更清晰（类似 NumPy）
            if (tensor->ndim - dim > 2) printf("\n");
            for (int s = 0; s < indent + 1; ++s) printf(" ");
        }

        if (summarize && i == PRINT_EDGE_ITEMS) {
            printf("...,\n");
            for (int s = 0; s < indent + 1; ++s) printf(" ");
            i = dim_size - PRINT_EDGE_ITEMS;
        }

        print_recursive(tensor, dim + 1, current_offset + (size_t)i * tensor->stride[dim], indent + 1);
    }

    printf("]");
}

TensorStatus tensor_print_info_cpu(Tensor *tensor) {
    if (!tensor || !tensor->storage) {
        printf("Tensor(NULL)\n");
        return TENSOR_ERR_NULL_PTR;
    }

    printf("Tensor(dtype=%s, ndim=%ld, shape=[", dtype_name(tensor->dtype), tensor->ndim);
    for (int32_t i = 0; i < tensor->ndim; ++i) {
        printf("%lld%s", (long long)tensor->shape[i], (i == tensor->ndim - 1) ? "" : ", ");
    }

    printf("], stride=[");
    for (int32_t i = 0; i < tensor->ndim; ++i) {
        printf("%zu%s", tensor->stride[i], (i == tensor->ndim - 1) ? "" : ", ");
    }
    printf("], is_view=%s, data=%p)\n", tensor->is_view ? "true" : "false", tensor->storage->data_ptr);
    return TENSOR_OK;
}

TensorStatus tensor_print_data_cpu(Tensor *tensor) {
    if (!tensor || !tensor->storage || !tensor->storage->data_ptr) {
        printf("Tensor data is NULL\n");
        return TENSOR_ERR_NULL_PTR;
    }

    TensorStatus status = tensor_print_info_cpu(tensor);
    if (status != TENSOR_OK) return status;
    print_recursive(tensor, 0, 0, 0);
    printf("\n");
    return TENSOR_OK;
}
