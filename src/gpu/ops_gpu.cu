#include <cuda_runtime.h>
#include "ops_gpu.h"
extern "C" {
#include "../tensor_core.h"
}
#include "../tensor_utils.h"

__device__ static inline float gpu_apply_binary_float(float va, float vb, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_ADD: return va + vb;
        case TENSOR_OP_SUB: return va - vb;
        case TENSOR_OP_MUL: return va * vb;
        case TENSOR_OP_DIV: return va / vb;
        case TENSOR_OP_MAXIMUM: return va > vb ? va : vb;
        case TENSOR_OP_MINIMUM: return va < vb ? va : vb;
        default: return 0.0f;
    }
}

__device__ static inline u16 gpu_float_to_f16(float value) {
    u32 bits = __float_as_uint(value);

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

__device__ static inline float gpu_f16_to_float(u16 h) {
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

    return __uint_as_float(bits);
}

__device__ static inline u16 gpu_float_to_bf16(float value) {
    u32 bits = __float_as_uint(value);

    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (u16)((bits >> 16) | 0x0040u);
    }
    u32 rounding = 0x7fffu + ((bits >> 16) & 1u);
    return (u16)((bits + rounding) >> 16);
}

__device__ static inline float gpu_bf16_to_float(u16 h) {
    u32 bits = (u32)h << 16;
    return __uint_as_float(bits);
}

__global__ void binary_float32_kernel(const float *a, const float *b, float *out,
                                      size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gpu_apply_binary_float(a[i], b[i], op);
}

__global__ void binary_f16_kernel(const u16 *a, const u16 *b, u16 *out,
                                  size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float va = gpu_f16_to_float(a[i]);
    float vb = gpu_f16_to_float(b[i]);
    out[i] = gpu_float_to_f16(gpu_apply_binary_float(va, vb, op));
}

__global__ void binary_bf16_kernel(const u16 *a, const u16 *b, u16 *out,
                                   size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float va = gpu_bf16_to_float(a[i]);
    float vb = gpu_bf16_to_float(b[i]);
    out[i] = gpu_float_to_bf16(gpu_apply_binary_float(va, vb, op));
}

template <typename T>
__device__ static inline T gpu_apply_binary_int(T va, T vb, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_ADD: return va + vb;
        case TENSOR_OP_SUB: return va - vb;
        case TENSOR_OP_MUL: return va * vb;
        case TENSOR_OP_DIV: return va / vb;
        case TENSOR_OP_MAXIMUM: return va > vb ? va : vb;
        case TENSOR_OP_MINIMUM: return va < vb ? va : vb;
        default: return (T)0;
    }
}

template <typename T>
__global__ void binary_int_kernel(const T *a, const T *b, T *out,
                                  size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gpu_apply_binary_int<T>(a[i], b[i], op);
}

__global__ void binary_bool_kernel(const bool *a, const bool *b, bool *out,
                                   size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool va = a[i];
    bool vb = b[i];
    switch (op) {
        case TENSOR_OP_ADD: out[i] = va || vb; break;
        case TENSOR_OP_SUB: out[i] = va && !vb; break;
        case TENSOR_OP_MUL: out[i] = va && vb; break;
        case TENSOR_OP_DIV: out[i] = vb ? va : false; break;
        case TENSOR_OP_MAXIMUM: out[i] = va || vb; break;
        case TENSOR_OP_MINIMUM: out[i] = va && vb; break;
        default: break;
    }
}


__device__ static inline float gpu_apply_unary_float(float va, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_NEG: return -va;
        case TENSOR_OP_EXP: return expf(va);
        case TENSOR_OP_SQRT: return sqrtf(va);
        case TENSOR_OP_SIN: return sinf(va);
        case TENSOR_OP_COS: return cosf(va);
        default: return 0.0f;
    }
}

__global__ void unary_float32_kernel(const float *a, float *out,
                                     size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gpu_apply_unary_float(a[i], op);
}

__global__ void unary_f16_kernel(const u16 *a, u16 *out,
                                 size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gpu_float_to_f16(gpu_apply_unary_float(gpu_f16_to_float(a[i]), op));
}

__global__ void unary_bf16_kernel(const u16 *a, u16 *out,
                                  size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gpu_float_to_bf16(gpu_apply_unary_float(gpu_bf16_to_float(a[i]), op));
}

template <typename T>
__global__ void unary_int_kernel(const T *a, T *out,
                                 size_t n, TensorOpKind op) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (op == TENSOR_OP_NEG) ? (T)(-a[i]) : a[i];
}

__global__ void unary_bool_kernel(const bool *a, bool *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = !a[i];
}

__global__ void relu_float32_kernel(const float *a, float *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    out[i] = v > 0.0f ? v : 0.0f;
}

__global__ void relu_f16_kernel(const u16 *a, u16 *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gpu_f16_to_float(a[i]);
    out[i] = gpu_float_to_f16(v > 0.0f ? v : 0.0f);
}

__global__ void relu_bf16_kernel(const u16 *a, u16 *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gpu_bf16_to_float(a[i]);
    out[i] = gpu_float_to_bf16(v > 0.0f ? v : 0.0f);
}

template <typename T>
__global__ void relu_int_kernel(const T *a, T *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] > (T)0 ? a[i] : (T)0;
}

__global__ void leaky_relu_float32_kernel(const float *a, float *out,
                                          size_t n, float negative_slope) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    out[i] = v > 0.0f ? v : v * negative_slope;
}

__global__ void leaky_relu_f16_kernel(const u16 *a, u16 *out,
                                      size_t n, float negative_slope) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gpu_f16_to_float(a[i]);
    out[i] = gpu_float_to_f16(v > 0.0f ? v : v * negative_slope);
}

__global__ void leaky_relu_bf16_kernel(const u16 *a, u16 *out,
                                       size_t n, float negative_slope) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gpu_bf16_to_float(a[i]);
    out[i] = gpu_float_to_bf16(v > 0.0f ? v : v * negative_slope);
}


__global__ void reduce_float32_kernel(const float *a, float *out,
                                      size_t out_numel, size_t reduce,
                                      size_t inner, TensorOpKind op) {
    size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= out_numel) return;
    size_t inner_idx = n % inner;
    size_t outer_idx = n / inner;
    size_t base = (outer_idx * reduce) * inner + inner_idx;
    float acc = 0.0f;
    for (size_t k = 0; k < reduce; ++k) {
        acc += a[base + k * inner];
    }
    if (op == TENSOR_OP_MEAN) {
        if (reduce == 0) acc = __uint_as_float(0x7fc00000u);
        else acc /= (float)reduce;
    }
    out[n] = acc;
}

__global__ void reduce_f16_kernel(const u16 *a, u16 *out,
                                  size_t out_numel, size_t reduce,
                                  size_t inner, TensorOpKind op) {
    size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= out_numel) return;
    size_t inner_idx = n % inner;
    size_t outer_idx = n / inner;
    size_t base = (outer_idx * reduce) * inner + inner_idx;
    float acc = 0.0f;
    for (size_t k = 0; k < reduce; ++k) {
        acc += gpu_f16_to_float(a[base + k * inner]);
    }
    if (op == TENSOR_OP_MEAN) {
        if (reduce == 0) acc = __uint_as_float(0x7fc00000u);
        else acc /= (float)reduce;
    }
    out[n] = gpu_float_to_f16(acc);
}

__global__ void reduce_bf16_kernel(const u16 *a, u16 *out,
                                   size_t out_numel, size_t reduce,
                                   size_t inner, TensorOpKind op) {
    size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= out_numel) return;
    size_t inner_idx = n % inner;
    size_t outer_idx = n / inner;
    size_t base = (outer_idx * reduce) * inner + inner_idx;
    float acc = 0.0f;
    for (size_t k = 0; k < reduce; ++k) {
        acc += gpu_bf16_to_float(a[base + k * inner]);
    }
    if (op == TENSOR_OP_MEAN) {
        if (reduce == 0) acc = __uint_as_float(0x7fc00000u);
        else acc /= (float)reduce;
    }
    out[n] = gpu_float_to_bf16(acc);
}

template <typename T>
__global__ void reduce_int_kernel(const T *a, T *out,
                                  size_t out_numel, size_t reduce,
                                  size_t inner, TensorOpKind op) {
    size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= out_numel) return;
    size_t inner_idx = n % inner;
    size_t outer_idx = n / inner;
    size_t base = (outer_idx * reduce) * inner + inner_idx;
    i64 acc = 0;
    for (size_t k = 0; k < reduce; ++k) {
        acc += (i64)a[base + k * inner];
    }
    if (op == TENSOR_OP_MEAN) {
        acc = (reduce == 0) ? (i64)0 : acc / (i64)reduce;
    }
    out[n] = (T)acc;
}


__global__ void mse_loss_float32_kernel(const float *a, const float *b, float *out,
                                        size_t n, int reduce) {
    if (reduce == (int)TENSOR_REDUCE_NONE) {
        size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float d = a[i] - b[i];
        out[i] = d * d;
        return;
    }
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = a[i] - b[i];
        acc += d * d;
    }
    if (reduce == (int)TENSOR_REDUCE_MEAN) {
        acc = (n == 0) ? __uint_as_float(0x7fc00000u) : acc / (float)n;
    }
    out[0] = acc;
}

__global__ void mse_loss_f16_kernel(const u16 *a, const u16 *b, u16 *out,
                                    size_t n, int reduce) {
    if (reduce == (int)TENSOR_REDUCE_NONE) {
        size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float d = gpu_f16_to_float(a[i]) - gpu_f16_to_float(b[i]);
        out[i] = gpu_float_to_f16(d * d);
        return;
    }
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = gpu_f16_to_float(a[i]) - gpu_f16_to_float(b[i]);
        acc += d * d;
    }
    if (reduce == (int)TENSOR_REDUCE_MEAN) {
        acc = (n == 0) ? __uint_as_float(0x7fc00000u) : acc / (float)n;
    }
    out[0] = gpu_float_to_f16(acc);
}

__global__ void mse_loss_bf16_kernel(const u16 *a, const u16 *b, u16 *out,
                                     size_t n, int reduce) {
    if (reduce == (int)TENSOR_REDUCE_NONE) {
        size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float d = gpu_bf16_to_float(a[i]) - gpu_bf16_to_float(b[i]);
        out[i] = gpu_float_to_bf16(d * d);
        return;
    }
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = gpu_bf16_to_float(a[i]) - gpu_bf16_to_float(b[i]);
        acc += d * d;
    }
    if (reduce == (int)TENSOR_REDUCE_MEAN) {
        acc = (n == 0) ? __uint_as_float(0x7fc00000u) : acc / (float)n;
    }
    out[0] = gpu_float_to_bf16(acc);
}

__global__ void mse_loss_backward_float32_kernel(const float *g, const float *a,
                                                  const float *b, float *out,
                                                  size_t n, int reduce) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = (reduce == (int)TENSOR_REDUCE_NONE) ? g[i] : g[0];
    float d = a[i] - b[i];
    float v = 2.0f * d * gi;
    if (reduce == (int)TENSOR_REDUCE_MEAN) v /= (float)n;
    out[i] = v;
}

__global__ void mse_loss_backward_f16_kernel(const u16 *g, const u16 *a,
                                             const u16 *b, u16 *out,
                                             size_t n, int reduce) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = (reduce == (int)TENSOR_REDUCE_NONE)
        ? gpu_f16_to_float(g[i])
        : gpu_f16_to_float(g[0]);
    float d = gpu_f16_to_float(a[i]) - gpu_f16_to_float(b[i]);
    float v = 2.0f * d * gi;
    if (reduce == (int)TENSOR_REDUCE_MEAN) v /= (float)n;
    out[i] = gpu_float_to_f16(v);
}

__global__ void mse_loss_backward_bf16_kernel(const u16 *g, const u16 *a,
                                              const u16 *b, u16 *out,
                                              size_t n, int reduce) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = (reduce == (int)TENSOR_REDUCE_NONE)
        ? gpu_bf16_to_float(g[i])
        : gpu_bf16_to_float(g[0]);
    float d = gpu_bf16_to_float(a[i]) - gpu_bf16_to_float(b[i]);
    float v = 2.0f * d * gi;
    if (reduce == (int)TENSOR_REDUCE_MEAN) v /= (float)n;
    out[i] = gpu_float_to_bf16(v);
}

__global__ void softmax_float32_kernel(const float *a, float *out,
                                       size_t slices, size_t reduce,
                                       size_t inner) {
    size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= slices) return;
    size_t inner_idx = n % inner;
    size_t outer_idx = n / inner;
    size_t base = (outer_idx * reduce) * inner + inner_idx;
    float max_value = a[base];
    for (size_t k = 1; k < reduce; ++k) {
        float v = a[base + k * inner];
        if (v > max_value) max_value = v;
    }
    float sum = 0.0f;
    for (size_t k = 0; k < reduce; ++k) {
        sum += expf(a[base + k * inner] - max_value);
    }
    for (size_t k = 0; k < reduce; ++k) {
        size_t idx = base + k * inner;
        out[idx] = expf(a[idx] - max_value) / sum;
    }
}

__global__ void softmax_f16_kernel(const u16 *a, u16 *out,
                                   size_t slices, size_t reduce,
                                   size_t inner) {
    size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= slices) return;
    size_t inner_idx = n % inner;
    size_t outer_idx = n / inner;
    size_t base = (outer_idx * reduce) * inner + inner_idx;
    float max_value = gpu_f16_to_float(a[base]);
    for (size_t k = 1; k < reduce; ++k) {
        float v = gpu_f16_to_float(a[base + k * inner]);
        if (v > max_value) max_value = v;
    }
    float sum = 0.0f;
    for (size_t k = 0; k < reduce; ++k) {
        sum += expf(gpu_f16_to_float(a[base + k * inner]) - max_value);
    }
    for (size_t k = 0; k < reduce; ++k) {
        size_t idx = base + k * inner;
        float v = expf(gpu_f16_to_float(a[idx]) - max_value) / sum;
        out[idx] = gpu_float_to_f16(v);
    }
}

__global__ void softmax_bf16_kernel(const u16 *a, u16 *out,
                                    size_t slices, size_t reduce,
                                    size_t inner) {
    size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= slices) return;
    size_t inner_idx = n % inner;
    size_t outer_idx = n / inner;
    size_t base = (outer_idx * reduce) * inner + inner_idx;
    float max_value = gpu_bf16_to_float(a[base]);
    for (size_t k = 1; k < reduce; ++k) {
        float v = gpu_bf16_to_float(a[base + k * inner]);
        if (v > max_value) max_value = v;
    }
    float sum = 0.0f;
    for (size_t k = 0; k < reduce; ++k) {
        sum += expf(gpu_bf16_to_float(a[base + k * inner]) - max_value);
    }
    for (size_t k = 0; k < reduce; ++k) {
        size_t idx = base + k * inner;
        float v = expf(gpu_bf16_to_float(a[idx]) - max_value) / sum;
        out[idx] = gpu_float_to_bf16(v);
    }
}

__global__ void layer_norm_float32_kernel(const float *a, const float *w, const float *b,
                                          float *out, size_t groups, size_t norm_size,
                                          float eps) {
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    size_t base = g * norm_size;
    float mean = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) mean += a[base + i];
    mean /= (float)norm_size;
    float var = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) {
        float d = a[base + i] - mean;
        var += d * d;
    }
    var /= (float)norm_size;
    float inv_std = rsqrtf(var + eps);
    for (size_t i = 0; i < norm_size; ++i) {
        float v = (a[base + i] - mean) * inv_std;
        if (w) v *= w[i];
        if (b) v += b[i];
        out[base + i] = v;
    }
}

__global__ void layer_norm_f16_kernel(const u16 *a, const u16 *w, const u16 *b,
                                      u16 *out, size_t groups, size_t norm_size,
                                      float eps) {
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    size_t base = g * norm_size;
    float mean = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) mean += gpu_f16_to_float(a[base + i]);
    mean /= (float)norm_size;
    float var = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) {
        float d = gpu_f16_to_float(a[base + i]) - mean;
        var += d * d;
    }
    var /= (float)norm_size;
    float inv_std = rsqrtf(var + eps);
    for (size_t i = 0; i < norm_size; ++i) {
        float v = (gpu_f16_to_float(a[base + i]) - mean) * inv_std;
        if (w) v *= gpu_f16_to_float(w[i]);
        if (b) v += gpu_f16_to_float(b[i]);
        out[base + i] = gpu_float_to_f16(v);
    }
}

__global__ void layer_norm_bf16_kernel(const u16 *a, const u16 *w, const u16 *b,
                                       u16 *out, size_t groups, size_t norm_size,
                                       float eps) {
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    size_t base = g * norm_size;
    float mean = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) mean += gpu_bf16_to_float(a[base + i]);
    mean /= (float)norm_size;
    float var = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) {
        float d = gpu_bf16_to_float(a[base + i]) - mean;
        var += d * d;
    }
    var /= (float)norm_size;
    float inv_std = rsqrtf(var + eps);
    for (size_t i = 0; i < norm_size; ++i) {
        float v = (gpu_bf16_to_float(a[base + i]) - mean) * inv_std;
        if (w) v *= gpu_bf16_to_float(w[i]);
        if (b) v += gpu_bf16_to_float(b[i]);
        out[base + i] = gpu_float_to_bf16(v);
    }
}

__global__ void rms_norm_float32_kernel(const float *a, const float *w, float *out,
                                        size_t groups, size_t norm_size, float eps) {
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    size_t base = g * norm_size;
    float sum_sq = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) {
        float v = a[base + i];
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(sum_sq / (float)norm_size + eps);
    for (size_t i = 0; i < norm_size; ++i) {
        float v = a[base + i] * inv_rms;
        if (w) v *= w[i];
        out[base + i] = v;
    }
}

__global__ void rms_norm_f16_kernel(const u16 *a, const u16 *w, u16 *out,
                                    size_t groups, size_t norm_size, float eps) {
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    size_t base = g * norm_size;
    float sum_sq = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) {
        float v = gpu_f16_to_float(a[base + i]);
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(sum_sq / (float)norm_size + eps);
    for (size_t i = 0; i < norm_size; ++i) {
        float v = gpu_f16_to_float(a[base + i]) * inv_rms;
        if (w) v *= gpu_f16_to_float(w[i]);
        out[base + i] = gpu_float_to_f16(v);
    }
}

__global__ void rms_norm_bf16_kernel(const u16 *a, const u16 *w, u16 *out,
                                     size_t groups, size_t norm_size, float eps) {
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    size_t base = g * norm_size;
    float sum_sq = 0.0f;
    for (size_t i = 0; i < norm_size; ++i) {
        float v = gpu_bf16_to_float(a[base + i]);
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(sum_sq / (float)norm_size + eps);
    for (size_t i = 0; i < norm_size; ++i) {
        float v = gpu_bf16_to_float(a[base + i]) * inv_rms;
        if (w) v *= gpu_bf16_to_float(w[i]);
        out[base + i] = gpu_float_to_bf16(v);
    }
}

__global__ void matmat_float32_kernel(const float *a, const float *b, float *out,
                                      size_t M, size_t K, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    size_t m = idx / N;
    size_t n = idx % N;
    float acc = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        acc += a[m * K + k] * b[k * N + n];
    }
    out[idx] = acc;
}

__global__ void matmat_f16_kernel(const u16 *a, const u16 *b, u16 *out,
                                  size_t M, size_t K, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    size_t m = idx / N;
    size_t n = idx % N;
    float acc = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        acc += gpu_f16_to_float(a[m * K + k]) * gpu_f16_to_float(b[k * N + n]);
    }
    out[idx] = gpu_float_to_f16(acc);
}

__global__ void matmat_bf16_kernel(const u16 *a, const u16 *b, u16 *out,
                                   size_t M, size_t K, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    size_t m = idx / N;
    size_t n = idx % N;
    float acc = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        acc += gpu_bf16_to_float(a[m * K + k]) * gpu_bf16_to_float(b[k * N + n]);
    }
    out[idx] = gpu_float_to_bf16(acc);
}

template <typename T>
__global__ void matmat_int_kernel(const T *a, const T *b, T *out,
                                  size_t M, size_t K, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    size_t m = idx / N;
    size_t n = idx % N;
    i64 acc = 0;
    for (size_t k = 0; k < K; ++k) {
        acc += (i64)a[m * K + k] * (i64)b[k * N + n];
    }
    out[idx] = (T)acc;
}

#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_binary_gpu_op(Tensor **out, Tensor *a, Tensor *b, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b || !a->storage || !b->storage) return TENSOR_ERR_NULL_PTR;

    if (op != TENSOR_OP_ADD && op != TENSOR_OP_SUB &&
        op != TENSOR_OP_MUL && op != TENSOR_OP_DIV &&
        op != TENSOR_OP_MAXIMUM && op != TENSOR_OP_MINIMUM) return TENSOR_ERR_UNSUPPORTED;

    if (a->dtype != b->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (a->device.type != b->device.type || a->device.index != b->device.index) return TENSOR_ERR_DEVICE_MISMATCH;
    if (a->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;

    if (a->ndim != b->ndim) return TENSOR_ERR_SHAPE_MISMATCH;
    for (i64 i = 0; i < a->ndim; ++i) {
        if (a->shape[i] != b->shape[i]) return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (a->numel != b->numel) return TENSOR_ERR_SHAPE_MISMATCH;

    bool a_contiguous = false;
    bool b_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    status = tensor_is_contiguous(b, &b_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous || !b_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    if (a->numel > 0 && (!a->storage->data_ptr || !b->storage->data_ptr)) {
        return TENSOR_ERR_NULL_PTR;
    }

    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, a->ndim, a->shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    const char *b_data = (const char *)b->storage->data_ptr + b->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr;

    const size_t n = result->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            binary_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (const float *)b_data, (float *)out_data, n, op);
            break;
        case FLOAT16:
            binary_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)b_data, (u16 *)out_data, n, op);
            break;
        case BFLOAT16:
            binary_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)b_data, (u16 *)out_data, n, op);
            break;
        case INT64:
            binary_int_kernel<i64><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i64 *)a_data, (const i64 *)b_data, (i64 *)out_data, n, op);
            break;
        case INT32:
            binary_int_kernel<i32><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i32 *)a_data, (const i32 *)b_data, (i32 *)out_data, n, op);
            break;
        case INT8:
            binary_int_kernel<i8><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i8 *)a_data, (const i8 *)b_data, (i8 *)out_data, n, op);
            break;
        case BOOL:
            binary_bool_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const bool *)a_data, (const bool *)b_data, (bool *)out_data, n, op);
            break;
        default:
            tensor_free(result);
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        tensor_free(result);
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }

    *out = result;
    return TENSOR_OK;
}


#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_unary_gpu_op(Tensor **out, Tensor *a, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;

    bool a_contiguous = false;
    TensorStatus status = tensor_is_contiguous(a, &a_contiguous);
    if (status != TENSOR_OK) return status;
    if (!a_contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    bool is_float = a->dtype == FLOAT32 || a->dtype == FLOAT16 || a->dtype == BFLOAT16;
    if (op != TENSOR_OP_NEG && !is_float) return TENSOR_ERR_UNSUPPORTED;

    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    Tensor *result = NULL;
    status = tensor_create(&result, a->dtype, a->ndim, a->shape, a->device.type);
    if (status != TENSOR_OK) return status;

    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr;

    const size_t n = result->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            unary_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (float *)out_data, n, op);
            break;
        case FLOAT16:
            unary_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n, op);
            break;
        case BFLOAT16:
            unary_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n, op);
            break;
        case INT64:
            unary_int_kernel<i64><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i64 *)a_data, (i64 *)out_data, n, op);
            break;
        case INT32:
            unary_int_kernel<i32><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i32 *)a_data, (i32 *)out_data, n, op);
            break;
        case INT8:
            unary_int_kernel<i8><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i8 *)a_data, (i8 *)out_data, n, op);
            break;
        case BOOL:
            unary_bool_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const bool *)a_data, (bool *)out_data, n);
            break;
        default:
            tensor_free(result);
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        tensor_free(result);
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }

    *out = result;
    return TENSOR_OK;
}


#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_relu_gpu_op(Tensor *result, Tensor *a) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CUDA || result->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;
    if (result->dtype != a->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (result->numel != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->dtype == BOOL) return TENSOR_ERR_UNSUPPORTED;
    if (a->numel == 0) return TENSOR_OK;
    if (!a->storage->data_ptr || !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    const size_t n = result->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            relu_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (float *)out_data, n);
            break;
        case FLOAT16:
            relu_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n);
            break;
        case BFLOAT16:
            relu_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n);
            break;
        case INT64:
            relu_int_kernel<i64><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i64 *)a_data, (i64 *)out_data, n);
            break;
        case INT32:
            relu_int_kernel<i32><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i32 *)a_data, (i32 *)out_data, n);
            break;
        case INT8:
            relu_int_kernel<i8><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i8 *)a_data, (i8 *)out_data, n);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}

#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_leaky_relu_gpu_op(Tensor *result, Tensor *a, float negative_slope) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CUDA || result->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;
    if (result->dtype != a->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (result->numel != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->dtype != FLOAT32 && a->dtype != FLOAT16 && a->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (a->numel == 0) return TENSOR_OK;
    if (!a->storage->data_ptr || !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    const size_t n = result->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            leaky_relu_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (float *)out_data, n, negative_slope);
            break;
        case FLOAT16:
            leaky_relu_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n, negative_slope);
            break;
        case BFLOAT16:
            leaky_relu_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n, negative_slope);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}

#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_reduce_gpu_op(Tensor *result, Tensor *a, i64 axis, TensorOpKind op) {
    if (!result || !a || !a->storage || !result->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr;

    size_t reduce = (size_t)a->shape[axis];
    size_t inner = 1;
    for (i64 d = axis + 1; d < a->ndim; ++d) inner *= (size_t)a->shape[d];

    const size_t n = result->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            reduce_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (float *)out_data, n, reduce, inner, op);
            break;
        case FLOAT16:
            reduce_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n, reduce, inner, op);
            break;
        case BFLOAT16:
            reduce_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n, reduce, inner, op);
            break;
        case INT64:
            reduce_int_kernel<i64><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i64 *)a_data, (i64 *)out_data, n, reduce, inner, op);
            break;
        case INT32:
            reduce_int_kernel<i32><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i32 *)a_data, (i32 *)out_data, n, reduce, inner, op);
            break;
        case INT8:
            reduce_int_kernel<i8><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i8 *)a_data, (i8 *)out_data, n, reduce, inner, op);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}



#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_mse_loss_gpu_op(Tensor *result, Tensor *input, Tensor *target,
                                    TensorReduceKind reduce) {
    if (!result || !input || !target || !result->storage ||
        !input->storage || !target->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (input->device.type != CUDA || target->device.type != CUDA ||
        result->device.type != CUDA) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->device.index != target->device.index ||
        input->device.index != result->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (input->dtype != target->dtype || input->dtype != result->dtype) {
        return TENSOR_ERR_DTYPE_MISMATCH;
    }
    if (reduce != TENSOR_REDUCE_NONE && reduce != TENSOR_REDUCE_MEAN &&
        reduce != TENSOR_REDUCE_SUM) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->dtype != FLOAT32 && input->dtype != FLOAT16 && input->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t expected_numel = (reduce == TENSOR_REDUCE_NONE) ? input->numel : 1;
    if (input->numel != target->numel || result->numel != expected_numel) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }

    size_t ele_size = dtype_size(input->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (input->numel == 0 && reduce == TENSOR_REDUCE_NONE) return TENSOR_OK;
    if (result->numel > 0 && !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (input->numel > 0 && (!input->storage->data_ptr || !target->storage->data_ptr)) {
        return TENSOR_ERR_NULL_PTR;
    }

    const char *a_data = input->storage->data_ptr
        ? (const char *)input->storage->data_ptr + input->offset * ele_size
        : NULL;
    const char *b_data = target->storage->data_ptr
        ? (const char *)target->storage->data_ptr + target->offset * ele_size
        : NULL;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    const size_t n = input->numel;
    const size_t threads = (reduce == TENSOR_REDUCE_NONE) ? 256 : 1;
    const size_t blocks = (reduce == TENSOR_REDUCE_NONE)
        ? (n + threads - 1) / threads
        : 1;
    const int reduce_i = (int)reduce;

    switch (input->dtype) {
        case FLOAT32:
            mse_loss_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (const float *)b_data,
                (float *)out_data, n, reduce_i);
            break;
        case FLOAT16:
            mse_loss_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)b_data,
                (u16 *)out_data, n, reduce_i);
            break;
        case BFLOAT16:
            mse_loss_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)b_data,
                (u16 *)out_data, n, reduce_i);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}

#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_mse_loss_backward_gpu_op(Tensor *result, Tensor *grad_output,
                                             Tensor *input, Tensor *target,
                                             TensorReduceKind reduce) {
    if (!result || !grad_output || !input || !target ||
        !result->storage || !grad_output->storage ||
        !input->storage || !target->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (input->device.type != CUDA || target->device.type != CUDA ||
        grad_output->device.type != CUDA || result->device.type != CUDA) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->device.index != target->device.index ||
        input->device.index != grad_output->device.index ||
        input->device.index != result->device.index) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (input->dtype != target->dtype || input->dtype != grad_output->dtype ||
        input->dtype != result->dtype) {
        return TENSOR_ERR_DTYPE_MISMATCH;
    }
    if (reduce != TENSOR_REDUCE_NONE && reduce != TENSOR_REDUCE_MEAN &&
        reduce != TENSOR_REDUCE_SUM) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (input->numel != target->numel || result->numel != input->numel) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (reduce == TENSOR_REDUCE_NONE) {
        if (grad_output->numel != input->numel) return TENSOR_ERR_SHAPE_MISMATCH;
    } else if (grad_output->numel != 1) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (input->dtype != FLOAT32 && input->dtype != FLOAT16 && input->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t ele_size = dtype_size(input->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (input->numel == 0) return TENSOR_OK;
    if (!input->storage->data_ptr || !target->storage->data_ptr ||
        !grad_output->storage->data_ptr || !result->storage->data_ptr) {
        return TENSOR_ERR_NULL_PTR;
    }

    const char *g_data = (const char *)grad_output->storage->data_ptr +
        grad_output->offset * ele_size;
    const char *a_data = (const char *)input->storage->data_ptr + input->offset * ele_size;
    const char *b_data = (const char *)target->storage->data_ptr + target->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    const size_t n = input->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;
    const int reduce_i = (int)reduce;

    switch (input->dtype) {
        case FLOAT32:
            mse_loss_backward_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)g_data, (const float *)a_data, (const float *)b_data,
                (float *)out_data, n, reduce_i);
            break;
        case FLOAT16:
            mse_loss_backward_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)g_data, (const u16 *)a_data, (const u16 *)b_data,
                (u16 *)out_data, n, reduce_i);
            break;
        case BFLOAT16:
            mse_loss_backward_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)g_data, (const u16 *)a_data, (const u16 *)b_data,
                (u16 *)out_data, n, reduce_i);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}

#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_softmax_gpu_op(Tensor *result, Tensor *a, i64 axis) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CUDA || result->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;
    if (a->ndim <= 0 || axis < 0 || axis >= a->ndim) return TENSOR_ERR_INVALID_DIM;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (result->numel == 0) return TENSOR_OK;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    size_t outer = 1;
    size_t reduce = (size_t)a->shape[axis];
    size_t inner = 1;
    for (i64 d = 0; d < axis; ++d) outer *= (size_t)a->shape[d];
    for (i64 d = axis + 1; d < a->ndim; ++d) inner *= (size_t)a->shape[d];
    if (reduce == 0) return TENSOR_OK;

    const size_t n = outer * inner;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            softmax_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (float *)out_data, n, reduce, inner);
            break;
        case FLOAT16:
            softmax_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n, reduce, inner);
            break;
        case BFLOAT16:
            softmax_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (u16 *)out_data, n, reduce, inner);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}


#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_layer_norm_gpu_op(Tensor *result, Tensor *a, Tensor *weight, Tensor *bias,
                                      i64 groups, i64 norm_size, float eps) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CUDA || result->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;
    if (result->dtype != a->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (groups < 0 || norm_size <= 0) return TENSOR_ERR_INVALID_DIM;
    if ((size_t)groups * (size_t)norm_size != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;
    if (result->numel != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;
    if (a->dtype != FLOAT32 && a->dtype != FLOAT16 && a->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->numel == 0) return TENSOR_OK;
    if (!a->storage->data_ptr || !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (weight && (!weight->storage || !weight->storage->data_ptr)) return TENSOR_ERR_NULL_PTR;
    if (bias && (!bias->storage || !bias->storage->data_ptr)) return TENSOR_ERR_NULL_PTR;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;
    const char *w_data = weight
        ? (const char *)weight->storage->data_ptr + weight->offset * ele_size
        : NULL;
    const char *b_data = bias
        ? (const char *)bias->storage->data_ptr + bias->offset * ele_size
        : NULL;

    const size_t threads = 256;
    const size_t blocks = ((size_t)groups + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            layer_norm_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (const float *)w_data, (const float *)b_data,
                (float *)out_data, (size_t)groups, (size_t)norm_size, eps);
            break;
        case FLOAT16:
            layer_norm_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)w_data, (const u16 *)b_data,
                (u16 *)out_data, (size_t)groups, (size_t)norm_size, eps);
            break;
        case BFLOAT16:
            layer_norm_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)w_data, (const u16 *)b_data,
                (u16 *)out_data, (size_t)groups, (size_t)norm_size, eps);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}

#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_rsm_norm_gpu_op(Tensor *result, Tensor *a, Tensor *weight,
                                    i64 groups, i64 norm_size, float eps) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CUDA || result->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;
    if (result->dtype != a->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (groups < 0 || norm_size <= 0) return TENSOR_ERR_INVALID_DIM;
    if ((size_t)groups * (size_t)norm_size != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;
    if (result->numel != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;
    if (a->dtype != FLOAT32 && a->dtype != FLOAT16 && a->dtype != BFLOAT16) {
        return TENSOR_ERR_UNSUPPORTED;
    }

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->numel == 0) return TENSOR_OK;
    if (!a->storage->data_ptr || !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (weight && (!weight->storage || !weight->storage->data_ptr)) return TENSOR_ERR_NULL_PTR;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;
    const char *w_data = weight
        ? (const char *)weight->storage->data_ptr + weight->offset * ele_size
        : NULL;

    const size_t threads = 256;
    const size_t blocks = ((size_t)groups + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            rms_norm_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (const float *)w_data, (float *)out_data,
                (size_t)groups, (size_t)norm_size, eps);
            break;
        case FLOAT16:
            rms_norm_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)w_data, (u16 *)out_data,
                (size_t)groups, (size_t)norm_size, eps);
            break;
        case BFLOAT16:
            rms_norm_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)w_data, (u16 *)out_data,
                (size_t)groups, (size_t)norm_size, eps);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}

#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_matmat_gpu_op(Tensor *result, Tensor *a, Tensor *b) {
    if (!result || !a || !b || !result->storage || !a->storage || !b->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (a->device.type != CUDA || b->device.type != CUDA || result->device.type != CUDA) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (a->ndim != 2 || b->ndim != 2 || result->ndim != 2) return TENSOR_ERR_SHAPE_MISMATCH;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    if (result->numel > 0 && !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (b->numel > 0 && !b->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (result->numel == 0) return TENSOR_OK;

    size_t M = (size_t)a->shape[0];
    size_t K = (size_t)a->shape[1];
    size_t N = (size_t)b->shape[1];

    const char *a_data = a->storage->data_ptr
        ? (const char *)a->storage->data_ptr + a->offset * ele_size
        : nullptr;
    const char *b_data = b->storage->data_ptr
        ? (const char *)b->storage->data_ptr + b->offset * ele_size
        : nullptr;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    const size_t n = result->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            matmat_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (const float *)b_data, (float *)out_data, M, K, N);
            break;
        case FLOAT16:
            matmat_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)b_data, (u16 *)out_data, M, K, N);
            break;
        case BFLOAT16:
            matmat_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)b_data, (u16 *)out_data, M, K, N);
            break;
        case INT64:
            matmat_int_kernel<i64><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i64 *)a_data, (const i64 *)b_data, (i64 *)out_data, M, K, N);
            break;
        case INT32:
            matmat_int_kernel<i32><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i32 *)a_data, (const i32 *)b_data, (i32 *)out_data, M, K, N);
            break;
        case INT8:
            matmat_int_kernel<i8><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i8 *)a_data, (const i8 *)b_data, (i8 *)out_data, M, K, N);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}

__global__ void addmm_float32_kernel(const float *a, const float *b, const float *c,
                                     float *out, size_t M, size_t K, size_t N,
                                     double beta, double alpha) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    size_t m = idx / N;
    size_t n = idx % N;
    float acc = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        acc += a[m * K + k] * b[k * N + n];
    }
    double value = beta * (double)c[idx] + alpha * (double)acc;
    out[idx] = (float)value;
}

__global__ void addmm_f16_kernel(const u16 *a, const u16 *b, const u16 *c,
                                 u16 *out, size_t M, size_t K, size_t N,
                                 double beta, double alpha) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    size_t m = idx / N;
    size_t n = idx % N;
    float acc = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        acc += gpu_f16_to_float(a[m * K + k]) * gpu_f16_to_float(b[k * N + n]);
    }
    double value = beta * (double)gpu_f16_to_float(c[idx]) + alpha * (double)acc;
    out[idx] = gpu_float_to_f16((float)value);
}

__global__ void addmm_bf16_kernel(const u16 *a, const u16 *b, const u16 *c,
                                  u16 *out, size_t M, size_t K, size_t N,
                                  double beta, double alpha) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    size_t m = idx / N;
    size_t n = idx % N;
    float acc = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        acc += gpu_bf16_to_float(a[m * K + k]) * gpu_bf16_to_float(b[k * N + n]);
    }
    double value = beta * (double)gpu_bf16_to_float(c[idx]) + alpha * (double)acc;
    out[idx] = gpu_float_to_bf16((float)value);
}

template <typename T>
__global__ void addmm_int_kernel(const T *a, const T *b, const T *c,
                                 T *out, size_t M, size_t K, size_t N,
                                 double beta, double alpha) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    size_t m = idx / N;
    size_t n = idx % N;
    i64 acc = 0;
    for (size_t k = 0; k < K; ++k) {
        acc += (i64)a[m * K + k] * (i64)b[k * N + n];
    }
    double value = beta * (double)c[idx] + alpha * (double)acc;
    out[idx] = (T)value;
}


struct StridedCopyInfo {
    i64 ndim;
    i64 shape[TENSOR_MAX_DIM];
    i64 src_stride[TENSOR_MAX_DIM];
    i64 dst_stride[TENSOR_MAX_DIM];
};

template <typename T>
__global__ void strided_copy_kernel(const T *src, T *dst, size_t numel,
                                    StridedCopyInfo info) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    size_t remaining = idx;
    size_t src_offset = 0;
    size_t dst_offset = 0;
    for (i64 d = info.ndim - 1; d >= 0; --d) {
        size_t dim = (size_t)info.shape[d];
        size_t coord = remaining % dim;
        remaining /= dim;
        src_offset += coord * (size_t)info.src_stride[d];
        dst_offset += coord * (size_t)info.dst_stride[d];
    }
    dst[dst_offset] = src[src_offset];
}


#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_strided_copy_gpu_op(Tensor *src, Tensor *dst) {
    if (!src || !dst || !src->storage || !dst->storage) return TENSOR_ERR_NULL_PTR;
    if (src->device.type != CUDA || dst->device.type != CUDA) return TENSOR_ERR_UNSUPPORTED;
    if (src->device.index != dst->device.index) return TENSOR_ERR_DEVICE_MISMATCH;
    if (src->dtype != dst->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (src->ndim < 0 || src->ndim > TENSOR_MAX_DIM) return TENSOR_ERR_INVALID_DIM;

    if (src->ndim != dst->ndim) return TENSOR_ERR_SHAPE_MISMATCH;
    for (i64 d = 0; d < src->ndim; ++d) {
        if (src->shape[d] != dst->shape[d]) return TENSOR_ERR_SHAPE_MISMATCH;
    }
    if (src->numel != dst->numel) return TENSOR_ERR_SHAPE_MISMATCH;

    size_t ele_size = dtype_size(src->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (src->numel == 0) return TENSOR_OK;
    if (!src->storage->data_ptr || !dst->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    StridedCopyInfo info;
    info.ndim = src->ndim;
    for (i64 d = 0; d < TENSOR_MAX_DIM; ++d) {
        info.shape[d] = 0;
        info.src_stride[d] = 0;
        info.dst_stride[d] = 0;
    }
    for (i64 d = 0; d < src->ndim; ++d) {
        info.shape[d] = src->shape[d];
        info.src_stride[d] = src->stride[d];
        info.dst_stride[d] = dst->stride[d];
    }

    const char *src_data = (const char *)src->storage->data_ptr + src->offset * ele_size;
    char *dst_data = (char *)dst->storage->data_ptr + dst->offset * ele_size;

    const size_t n = src->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (src->dtype) {
        case FLOAT32:
            strided_copy_kernel<float><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)src_data, (float *)dst_data, n, info);
            break;
        case FLOAT16:
            strided_copy_kernel<u16><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)src_data, (u16 *)dst_data, n, info);
            break;
        case BFLOAT16:
            strided_copy_kernel<u16><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)src_data, (u16 *)dst_data, n, info);
            break;
        case INT64:
            strided_copy_kernel<i64><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i64 *)src_data, (i64 *)dst_data, n, info);
            break;
        case INT32:
            strided_copy_kernel<i32><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i32 *)src_data, (i32 *)dst_data, n, info);
            break;
        case INT8:
            strided_copy_kernel<i8><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i8 *)src_data, (i8 *)dst_data, n, info);
            break;
        case BOOL:
            strided_copy_kernel<bool><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const bool *)src_data, (bool *)dst_data, n, info);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}

#ifdef __cplusplus
extern "C"
#endif
TensorStatus tensor_addmm_gpu_op(Tensor *result, Tensor *a, Tensor *b, Tensor *c,
                                 double beta, double alpha) {
    if (!result || !a || !b || !c || !result->storage || !a->storage ||
        !b->storage || !c->storage) {
        return TENSOR_ERR_NULL_PTR;
    }
    if (a->device.type != CUDA || b->device.type != CUDA ||
        c->device.type != CUDA || result->device.type != CUDA) {
        return TENSOR_ERR_UNSUPPORTED;
    }
    if (a->ndim != 2 || b->ndim != 2 || c->ndim != 2 || result->ndim != 2) {
        return TENSOR_ERR_SHAPE_MISMATCH;
    }

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    if (result->numel > 0 && !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (a->numel > 0 && !a->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (b->numel > 0 && !b->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (c->numel > 0 && !c->storage->data_ptr) return TENSOR_ERR_NULL_PTR;
    if (result->numel == 0) return TENSOR_OK;

    size_t M = (size_t)a->shape[0];
    size_t K = (size_t)a->shape[1];
    size_t N = (size_t)b->shape[1];

    const char *a_data = a->storage->data_ptr
        ? (const char *)a->storage->data_ptr + a->offset * ele_size
        : nullptr;
    const char *b_data = b->storage->data_ptr
        ? (const char *)b->storage->data_ptr + b->offset * ele_size
        : nullptr;
    const char *c_data = c->storage->data_ptr
        ? (const char *)c->storage->data_ptr + c->offset * ele_size
        : nullptr;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    const size_t n = result->numel;
    const size_t threads = 256;
    const size_t blocks = (n + threads - 1) / threads;

    switch (a->dtype) {
        case FLOAT32:
            addmm_float32_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const float *)a_data, (const float *)b_data, (const float *)c_data,
                (float *)out_data, M, K, N, beta, alpha);
            break;
        case FLOAT16:
            addmm_f16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)b_data, (const u16 *)c_data,
                (u16 *)out_data, M, K, N, beta, alpha);
            break;
        case BFLOAT16:
            addmm_bf16_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const u16 *)a_data, (const u16 *)b_data, (const u16 *)c_data,
                (u16 *)out_data, M, K, N, beta, alpha);
            break;
        case INT64:
            addmm_int_kernel<i64><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i64 *)a_data, (const i64 *)b_data, (const i64 *)c_data,
                (i64 *)out_data, M, K, N, beta, alpha);
            break;
        case INT32:
            addmm_int_kernel<i32><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i32 *)a_data, (const i32 *)b_data, (const i32 *)c_data,
                (i32 *)out_data, M, K, N, beta, alpha);
            break;
        case INT8:
            addmm_int_kernel<i8><<<(unsigned int)blocks, (unsigned int)threads>>>(
                (const i8 *)a_data, (const i8 *)b_data, (const i8 *)c_data,
                (i8 *)out_data, M, K, N, beta, alpha);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err == cudaErrorMemoryAllocation ? TENSOR_ERR_OUT_OF_MEMORY : TENSOR_ERR_UNSUPPORTED;
    }
    return TENSOR_OK;
}
