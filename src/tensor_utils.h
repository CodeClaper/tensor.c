#ifndef __TENSOR_UTILS_H__
#define __TENSOR_UTILS_H__

#include "tensor.h"
#include <cstdint>
#include <stdint.h>

/* Get dtype name. */
static const char *dtype_name(DType dtype) {
    switch (dtype) {
        case FLOAT32:   return "float32";
        case FLOAT16:   return "float16";
        case BFLOAT16:  return "bfloat16";
        case INT64:     return "int64"; 
        case INT32:     return "int32";
        case INT8:      return "int8";
        case BOOL:      return "bool";
        default:        return "unknown";
    }
}

/* Get bytes of dtype element. */
static const size_t dtype_size(DType dtype) {
    switch (dtype) {
        case FLOAT32:   return sizeof(float);
        case FLOAT16:   return sizeof(u16);
        case BFLOAT16:  return sizeof(i16);
        case INT64:     return sizeof(i64); 
        case INT32:     return sizeof(i32);
        case INT8:      return sizeof(i8);
        case BOOL:      return sizeof(bool);
        default:        return 0;
    }
}

#endif
