#ifndef __TENSOR_UTILS_H__
#define __TENSOR_UTILS_H__
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "tensor.h"

/* Get dtype name. */
static inline const char *dtype_name(DType dtype) {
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

/* Get TensorOpKind name. */
static inline const char *op_kind_name(TensorOpKind op_kind) {
    switch (op_kind) {
        case TENSOR_OP_ADD:     return "add";
        case TENSOR_OP_SUB:     return "sub";
        case TENSOR_OP_MUL:     return "mul";
        case TENSOR_OP_DIV:     return "div";
        case TENSOR_OP_MAXIMUM: return "maximum";
        case TENSOR_OP_MINIMUM: return "minimum";
        case TENSOR_OP_NEG:     return "neg";
        case TENSOR_OP_EXP:     return "exp";
        case TENSOR_OP_SQRT:    return "sqrt";
        case TENSOR_OP_SIN:     return "sin";
        case TENSOR_OP_COS:     return "cos";
        case TENSOR_OP_SUM:     return "sum";
        case TENSOR_OP_MEAN:    return "mean";
        case TENSOR_OP_MATMAT:  return "matmat";
        default:                return "unknown";
    }
}

/* Get bytes of dtype element. */
static inline size_t dtype_size(DType dtype) {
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

static inline double rand_uniform(void) {
    return ((double)rand() + 0.5) / ((double)RAND_MAX + 1.0);
}

static inline double rand_normal(void) {
    double u1 = rand_uniform();
    double u2 = rand_uniform();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265358979323846 * u2);
}

static inline u16 float_to_f16(float value) {
    u32 bits;
    memcpy(&bits, &value, sizeof(bits));

    u32 sign = (bits >> 16) & 0x8000u;
    i32 exp = (i32)((bits >> 23) & 0xffu);
    u32 mant = bits & 0x7fffffu;

    if (exp == 0xff) {
        if (mant != 0) return (u16)(sign | 0x7e00u);
        return (u16)(sign | 0x7c00u);
    }

    i32 new_exp = exp - 127 + 15;
    if (new_exp >= 31) return (u16)(sign | 0x7c00u);

    if (new_exp <= 0) {
        if (new_exp < -10) return (u16)sign;
        mant |= 0x800000u;
        i32 shift = 14 - new_exp;
        u32 half_mant = mant >> shift;
        u32 rem = mant & ((1u << shift) - 1u);
        u32 halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) {
            half_mant++;
        }
        return (u16)(sign | half_mant);
    }

    u32 half_mant = mant >> 13;
    u32 rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant++;
        if (half_mant == 0x400u) {
            half_mant = 0;
            new_exp++;
        }
    }
    if (new_exp >= 31) return (u16)(sign | 0x7c00u);

    return (u16)(sign | ((u32)new_exp << 10) | half_mant);
}

static inline u16 float_to_bf16(float value) {
    u32 bits;
    memcpy(&bits, &value, sizeof(bits));

    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (u16)((bits >> 16) | 0x0040u);
    }
    u32 rounding = 0x7fffu + ((bits >> 16) & 1u);
    return (u16)((bits + rounding) >> 16);
}


static inline float f16_to_float(u16 h) {
    u32 sign = (u32)(h & 0x8000u) << 16;
    u32 exp = (h >> 10) & 0x1fu;
    u32 mant = h & 0x3ffu;
    u32 bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline float bf16_to_float(u16 h) {
    u32 bits = (u32)h << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

#endif
