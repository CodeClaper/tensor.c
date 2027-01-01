#include "ops_cpu.h"
#include "../tensor_core.h"
#include "../tensor_utils.h"
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

static inline float apply_float_op(float a, float b, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_ADD: return a + b;
        case TENSOR_OP_SUB: return a - b;
        case TENSOR_OP_MUL: return a * b;
        case TENSOR_OP_DIV: return a / b;
        case TENSOR_OP_MAXIMUM: return a > b ? a : b;
        case TENSOR_OP_MINIMUM: return a < b ? a : b;
        default: return 0.0f;
    }
}

#define APPLY_INT_OP(a, b, op)                                      \
    ((op) == TENSOR_OP_ADD ? (a) + (b) :                            \
     (op) == TENSOR_OP_SUB ? (a) - (b) :                            \
     (op) == TENSOR_OP_MUL ? (a) * (b) :                            \
     (op) == TENSOR_OP_DIV ? (a) / (b) :                            \
     (op) == TENSOR_OP_MAXIMUM ? ((a) > (b) ? (a) : (b)) :          \
     ((a) < (b) ? (a) : (b)))

#if defined(__SSE2__)
static inline __m128i sse_mullo_epi32(__m128i a, __m128i b) {
    __m128i even = _mm_mul_epu32(a, b);
    __m128i odd = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
    even = _mm_shuffle_epi32(even, _MM_SHUFFLE(0, 0, 2, 0));
    odd = _mm_shuffle_epi32(odd, _MM_SHUFFLE(0, 0, 2, 0));
    return _mm_unpacklo_epi32(even, odd);
}

static inline __m128i sse_mullo_epi8(__m128i a, __m128i b) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i mask = _mm_set1_epi16(0x00ff);
    __m128i lo = _mm_mullo_epi16(_mm_unpacklo_epi8(a, zero), _mm_unpacklo_epi8(b, zero));
    __m128i hi = _mm_mullo_epi16(_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(b, zero));
    return _mm_packus_epi16(_mm_and_si128(lo, mask), _mm_and_si128(hi, mask));
}

#define SSE_LOOP(STEP, TYPE, LOAD, STORE, VEC_EXPR, SCALAR_EXPR)                     \
    do {                                                                             \
        size_t i = 0;                                                                \
        for (; i + (STEP) <= result->numel; i += (STEP)) {                           \
            TYPE va = LOAD((const __m128i *)(pa + i));                               \
            TYPE vb = LOAD((const __m128i *)(pb + i));                               \
            STORE((__m128i *)(pr + i), (VEC_EXPR));                                  \
        }                                                                            \
        for (; i < result->numel; ++i) {                                             \
            pr[i] = (SCALAR_EXPR);                                                   \
        }                                                                            \
    } while (0)

#define SSE_FLOAT32_LOOP(VEC_EXPR, SCALAR_EXPR)                                      \
    do {                                                                             \
        size_t i = 0;                                                                \
        for (; i + 4 <= result->numel; i += 4) {                                     \
            __m128 va = _mm_loadu_ps(pa + i);                                        \
            __m128 vb = _mm_loadu_ps(pb + i);                                        \
            _mm_storeu_ps(pr + i, (VEC_EXPR));                                       \
        }                                                                            \
        for (; i < result->numel; ++i) {                                             \
            pr[i] = (SCALAR_EXPR);                                                   \
        }                                                                            \
    } while (0)

#define SSE_LOADI(ptr) _mm_loadu_si128(ptr)
#define SSE_STOREI(ptr, val) _mm_storeu_si128(ptr, val)
#define SSE_I32_LOOP(VEC_EXPR, SCALAR_EXPR)                                          \
    SSE_LOOP(4, __m128i, SSE_LOADI, SSE_STOREI, VEC_EXPR, SCALAR_EXPR)
#define SSE_I64_LOOP(VEC_EXPR, SCALAR_EXPR)                                          \
    SSE_LOOP(2, __m128i, SSE_LOADI, SSE_STOREI, VEC_EXPR, SCALAR_EXPR)
#define SSE_I8_LOOP(VEC_EXPR, SCALAR_EXPR)                                           \
    SSE_LOOP(16, __m128i, SSE_LOADI, SSE_STOREI, VEC_EXPR, SCALAR_EXPR)
#define SSE_BOOL_LOOP(VEC_EXPR, SCALAR_EXPR)                                         \
    SSE_LOOP(16, __m128i, SSE_LOADI, SSE_STOREI, VEC_EXPR, SCALAR_EXPR)
#endif

TensorStatus tensor_binary_cpu_op(Tensor **out, Tensor *a, Tensor *b, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !b || !a->storage || !b->storage) return TENSOR_ERR_NULL_PTR;

    if (a->dtype != b->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (a->device.type != b->device.type || a->device.index != b->device.index) return TENSOR_ERR_DEVICE_MISMATCH;
    if (a->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;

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

    #define APPLY_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                      \
        do {                                                                             \
            const TYPE *pa = (const TYPE *)a_data;                                       \
            const TYPE *pb = (const TYPE *)b_data;                                       \
            TYPE *pr = (TYPE *)out_data;                                                 \
            for (size_t i = 0; i < result->numel; ++i) {                                 \
                float va = TO_FLOAT(pa[i]);                                              \
                float vb = TO_FLOAT(pb[i]);                                              \
                pr[i] = FROM_FLOAT(apply_float_op(va, vb, op));                          \
            }                                                                            \
        } while (0)

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            const float *pb = (const float *)b_data;
            float *pr = (float *)out_data;
#if defined(__SSE2__)
            switch (op) {
                case TENSOR_OP_ADD:
                    SSE_FLOAT32_LOOP(_mm_add_ps(va, vb), pa[i] + pb[i]);
                    break;
                case TENSOR_OP_SUB:
                    SSE_FLOAT32_LOOP(_mm_sub_ps(va, vb), pa[i] - pb[i]);
                    break;
                case TENSOR_OP_MUL:
                    SSE_FLOAT32_LOOP(_mm_mul_ps(va, vb), pa[i] * pb[i]);
                    break;
                case TENSOR_OP_DIV:
                    SSE_FLOAT32_LOOP(_mm_div_ps(va, vb), pa[i] / pb[i]);
                    break;
                case TENSOR_OP_MAXIMUM:
                    SSE_FLOAT32_LOOP(_mm_max_ps(va, vb), pa[i] > pb[i] ? pa[i] : pb[i]);
                    break;
                case TENSOR_OP_MINIMUM:
                    SSE_FLOAT32_LOOP(_mm_min_ps(va, vb), pa[i] < pb[i] ? pa[i] : pb[i]);
                    break;
                default:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = 0.0f;
                    break;
            }
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = apply_float_op(pa[i], pb[i], op);
            }
#endif
            break;
        }
        case FLOAT16:
            APPLY_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            APPLY_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        case INT64: {
            const i64 *pa = (const i64 *)a_data;
            const i64 *pb = (const i64 *)b_data;
            i64 *pr = (i64 *)out_data;
#if defined(__SSE2__)
            switch (op) {
                case TENSOR_OP_ADD:
                    SSE_I64_LOOP(_mm_add_epi64(va, vb), pa[i] + pb[i]);
                    break;
                case TENSOR_OP_SUB:
                    SSE_I64_LOOP(_mm_sub_epi64(va, vb), pa[i] - pb[i]);
                    break;
                case TENSOR_OP_MUL:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] * pb[i];
                    break;
                case TENSOR_OP_MAXIMUM:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] > pb[i] ? pa[i] : pb[i];
                    break;
                case TENSOR_OP_MINIMUM:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] < pb[i] ? pa[i] : pb[i];
                    break;
                default:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] / pb[i];
                    break;
            }
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_OP(pa[i], pb[i], op);
            }
#endif
            break;
        }
        case INT32: {
            const i32 *pa = (const i32 *)a_data;
            const i32 *pb = (const i32 *)b_data;
            i32 *pr = (i32 *)out_data;
#if defined(__SSE2__)
            switch (op) {
                case TENSOR_OP_ADD:
                    SSE_I32_LOOP(_mm_add_epi32(va, vb), pa[i] + pb[i]);
                    break;
                case TENSOR_OP_SUB:
                    SSE_I32_LOOP(_mm_sub_epi32(va, vb), pa[i] - pb[i]);
                    break;
                case TENSOR_OP_MUL:
                    SSE_I32_LOOP(sse_mullo_epi32(va, vb), pa[i] * pb[i]);
                    break;
                case TENSOR_OP_MAXIMUM:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] > pb[i] ? pa[i] : pb[i];
                    break;
                case TENSOR_OP_MINIMUM:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] < pb[i] ? pa[i] : pb[i];
                    break;
                default:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] / pb[i];
                    break;
            }
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_OP(pa[i], pb[i], op);
            }
#endif
            break;
        }
        case INT8: {
            const i8 *pa = (const i8 *)a_data;
            const i8 *pb = (const i8 *)b_data;
            i8 *pr = (i8 *)out_data;
#if defined(__SSE2__)
            switch (op) {
                case TENSOR_OP_ADD:
                    SSE_I8_LOOP(_mm_add_epi8(va, vb), pa[i] + pb[i]);
                    break;
                case TENSOR_OP_SUB:
                    SSE_I8_LOOP(_mm_sub_epi8(va, vb), pa[i] - pb[i]);
                    break;
                case TENSOR_OP_MUL:
                    SSE_I8_LOOP(sse_mullo_epi8(va, vb), pa[i] * pb[i]);
                    break;
                case TENSOR_OP_MAXIMUM:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] > pb[i] ? pa[i] : pb[i];
                    break;
                case TENSOR_OP_MINIMUM:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] < pb[i] ? pa[i] : pb[i];
                    break;
                default:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] / pb[i];
                    break;
            }
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_OP(pa[i], pb[i], op);
            }
#endif
            break;
        }
        case BOOL: {
            const bool *pa = (const bool *)a_data;
            const bool *pb = (const bool *)b_data;
            bool *pr = (bool *)out_data;
#if defined(__SSE2__)
            switch (op) {
                case TENSOR_OP_ADD:
                    SSE_BOOL_LOOP(_mm_or_si128(va, vb), pa[i] || pb[i]);
                    break;
                case TENSOR_OP_SUB:
                    SSE_BOOL_LOOP(_mm_andnot_si128(vb, va), pa[i] && !pb[i]);
                    break;
                case TENSOR_OP_MUL:
                    SSE_BOOL_LOOP(_mm_and_si128(va, vb), pa[i] && pb[i]);
                    break;
                case TENSOR_OP_DIV:
                    SSE_BOOL_LOOP(_mm_and_si128(va, vb), pb[i] ? pa[i] : false);
                    break;
                case TENSOR_OP_MAXIMUM:
                    SSE_BOOL_LOOP(_mm_or_si128(va, vb), pa[i] || pb[i]);
                    break;
                case TENSOR_OP_MINIMUM:
                    SSE_BOOL_LOOP(_mm_and_si128(va, vb), pa[i] && pb[i]);
                    break;
                default:
                    tensor_free(result);
                    return TENSOR_ERR_UNSUPPORTED;
            }
#else
            for (size_t i = 0; i < result->numel; ++i) {
                switch (op) {
                    case TENSOR_OP_ADD: pr[i] = pa[i] || pb[i]; break;
                    case TENSOR_OP_SUB: pr[i] = pa[i] && !pb[i]; break;
                    case TENSOR_OP_MUL: pr[i] = pa[i] && pb[i]; break;
                    case TENSOR_OP_DIV: pr[i] = pb[i] ? pa[i] : false; break;
                    case TENSOR_OP_MAXIMUM: pr[i] = pa[i] || pb[i]; break;
                    case TENSOR_OP_MINIMUM: pr[i] = pa[i] && pb[i]; break;
                    default: return TENSOR_ERR_UNSUPPORTED;
                }
            }
#endif
            break;
        }
        default:
            tensor_free(result);
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef APPLY_FLOAT
#if defined(__SSE2__)
    #undef SSE_BOOL_LOOP
    #undef SSE_I8_LOOP
    #undef SSE_I64_LOOP
    #undef SSE_I32_LOOP
    #undef SSE_STOREI
    #undef SSE_LOADI
    #undef SSE_FLOAT32_LOOP
    #undef SSE_LOOP
#endif

    *out = result;
    return TENSOR_OK;
}


static inline float apply_unary_float_op(float a, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_NEG: return -a;
        case TENSOR_OP_EXP: return expf(a);
        case TENSOR_OP_SQRT: return sqrtf(a);
        case TENSOR_OP_SIN: return sinf(a);
        case TENSOR_OP_COS: return cosf(a);
        default: return 0.0f;
    }
}

#define APPLY_INT_UNARY_OP(a, op) \
    ((op) == TENSOR_OP_NEG ? -(a) : (a))

#if defined(__SSE2__)
#define SSE_U_LOADI(ptr) _mm_loadu_si128(ptr)
#define SSE_U_STOREI(ptr, val) _mm_storeu_si128(ptr, val)

#define SSE_UNARY_LOOP(STEP, TYPE, LOAD, STORE, VEC_EXPR, SCALAR_EXPR)               \
    do {                                                                             \
        size_t i = 0;                                                                \
        for (; i + (STEP) <= result->numel; i += (STEP)) {                           \
            TYPE va = LOAD((const __m128i *)(pa + i));                               \
            STORE((__m128i *)(pr + i), (VEC_EXPR));                                  \
        }                                                                            \
        for (; i < result->numel; ++i) {                                             \
            pr[i] = (SCALAR_EXPR);                                                   \
        }                                                                            \
    } while (0)

#define SSE_UNARY_FLOAT32_LOOP(VEC_EXPR, SCALAR_EXPR)                                \
    do {                                                                             \
        size_t i = 0;                                                                \
        for (; i + 4 <= result->numel; i += 4) {                                     \
            __m128 va = _mm_loadu_ps(pa + i);                                        \
            _mm_storeu_ps(pr + i, (VEC_EXPR));                                       \
        }                                                                            \
        for (; i < result->numel; ++i) {                                             \
            pr[i] = (SCALAR_EXPR);                                                   \
        }                                                                            \
    } while (0)

#define SSE_UNARY_I64_LOOP(VEC_EXPR, SCALAR_EXPR)                                    \
    SSE_UNARY_LOOP(2, __m128i, SSE_U_LOADI, SSE_U_STOREI, VEC_EXPR, SCALAR_EXPR)
#define SSE_UNARY_I32_LOOP(VEC_EXPR, SCALAR_EXPR)                                    \
    SSE_UNARY_LOOP(4, __m128i, SSE_U_LOADI, SSE_U_STOREI, VEC_EXPR, SCALAR_EXPR)
#define SSE_UNARY_I8_LOOP(VEC_EXPR, SCALAR_EXPR)                                     \
    SSE_UNARY_LOOP(16, __m128i, SSE_U_LOADI, SSE_U_STOREI, VEC_EXPR, SCALAR_EXPR)
#define SSE_UNARY_BOOL_LOOP(VEC_EXPR, SCALAR_EXPR)                                   \
    SSE_UNARY_LOOP(16, __m128i, SSE_U_LOADI, SSE_U_STOREI, VEC_EXPR, SCALAR_EXPR)
#endif

TensorStatus tensor_unary_op(Tensor **out, Tensor *a, TensorOpKind op) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!a || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;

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

    #define APPLY_FLOAT_UNARY(TYPE, TO_FLOAT, FROM_FLOAT)                    \
        do {                                                                 \
            const TYPE *pa = (const TYPE *)a_data;                           \
            TYPE *pr = (TYPE *)out_data;                                     \
            for (size_t i = 0; i < result->numel; ++i) {                     \
                float va = TO_FLOAT(pa[i]);                                  \
                pr[i] = FROM_FLOAT(apply_unary_float_op(va, op));            \
            }                                                                \
        } while (0)

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            float *pr = (float *)out_data;
#if defined(__SSE2__)
            switch (op) {
                case TENSOR_OP_NEG:
                    SSE_UNARY_FLOAT32_LOOP(_mm_xor_ps(va, _mm_set1_ps(-0.0f)), -pa[i]);
                    break;
                case TENSOR_OP_EXP:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = expf(pa[i]);
                    break;
                case TENSOR_OP_SQRT:
                    SSE_UNARY_FLOAT32_LOOP(_mm_sqrt_ps(va), sqrtf(pa[i]));
                    break;
                case TENSOR_OP_SIN:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = sinf(pa[i]);
                    break;
                case TENSOR_OP_COS:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = cosf(pa[i]);
                    break;
                default:
                    for (size_t i = 0; i < result->numel; ++i) pr[i] = 0.0f;
                    break;
            }
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = apply_unary_float_op(pa[i], op);
            }
#endif
            break;
        }
        case FLOAT16:
            APPLY_FLOAT_UNARY(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            APPLY_FLOAT_UNARY(u16, bf16_to_float, float_to_bf16);
            break;
        case INT64: {
            const i64 *pa = (const i64 *)a_data;
            i64 *pr = (i64 *)out_data;
#if defined(__SSE2__)
            const __m128i zero = _mm_setzero_si128();
            SSE_UNARY_I64_LOOP(_mm_sub_epi64(zero, va), -pa[i]);
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_UNARY_OP(pa[i], op);
            }
#endif
            break;
        }
        case INT32: {
            const i32 *pa = (const i32 *)a_data;
            i32 *pr = (i32 *)out_data;
#if defined(__SSE2__)
            const __m128i zero = _mm_setzero_si128();
            SSE_UNARY_I32_LOOP(_mm_sub_epi32(zero, va), -pa[i]);
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_UNARY_OP(pa[i], op);
            }
#endif
            break;
        }
        case INT8: {
            const i8 *pa = (const i8 *)a_data;
            i8 *pr = (i8 *)out_data;
#if defined(__SSE2__)
            const __m128i zero = _mm_setzero_si128();
            SSE_UNARY_I8_LOOP(_mm_sub_epi8(zero, va), -pa[i]);
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = APPLY_INT_UNARY_OP(pa[i], op);
            }
#endif
            break;
        }
        case BOOL: {
            const bool *pa = (const bool *)a_data;
            bool *pr = (bool *)out_data;
#if defined(__SSE2__)
            const __m128i one = _mm_set1_epi8(1);
            SSE_UNARY_BOOL_LOOP(_mm_xor_si128(va, one), !pa[i]);
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = !pa[i];
            }
#endif
            break;
        }
        default:
            tensor_free(result);
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef APPLY_FLOAT_UNARY
#if defined(__SSE2__)
    #undef SSE_UNARY_BOOL_LOOP
    #undef SSE_UNARY_I8_LOOP
    #undef SSE_UNARY_I32_LOOP
    #undef SSE_UNARY_I64_LOOP
    #undef SSE_UNARY_FLOAT32_LOOP
    #undef SSE_UNARY_LOOP
    #undef SSE_U_STOREI
    #undef SSE_U_LOADI
#endif

    *out = result;
    return TENSOR_OK;
}

TensorStatus tensor_relu_cpu_op(Tensor *result, Tensor *a) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CPU || result->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;
    if (result->dtype != a->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (result->numel != a->numel) return TENSOR_ERR_SHAPE_MISMATCH;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;
    if (a->dtype == BOOL) return TENSOR_ERR_UNSUPPORTED;
    if (a->numel == 0) return TENSOR_OK;
    if (!a->storage->data_ptr || !result->storage->data_ptr) return TENSOR_ERR_NULL_PTR;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr + result->offset * ele_size;

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            float *pr = (float *)out_data;
#if defined(__SSE2__)
            const __m128 zero = _mm_setzero_ps();
            size_t i = 0;
            for (; i + 4 <= result->numel; i += 4) {
                __m128 va = _mm_loadu_ps(pa + i);
                _mm_storeu_ps(pr + i, _mm_max_ps(va, zero));
            }
            for (; i < result->numel; ++i) {
                pr[i] = pa[i] > 0.0f ? pa[i] : 0.0f;
            }
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = pa[i] > 0.0f ? pa[i] : 0.0f;
            }
#endif
            break;
        }
        case FLOAT16: {
            const u16 *pa = (const u16 *)a_data;
            u16 *pr = (u16 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                float v = f16_to_float(pa[i]);
                pr[i] = float_to_f16(v > 0.0f ? v : 0.0f);
            }
            break;
        }
        case BFLOAT16: {
            const u16 *pa = (const u16 *)a_data;
            u16 *pr = (u16 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                float v = bf16_to_float(pa[i]);
                pr[i] = float_to_bf16(v > 0.0f ? v : 0.0f);
            }
            break;
        }
        case INT64: {
            const i64 *pa = (const i64 *)a_data;
            i64 *pr = (i64 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] > 0 ? pa[i] : 0;
            break;
        }
        case INT32: {
            const i32 *pa = (const i32 *)a_data;
            i32 *pr = (i32 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] > 0 ? pa[i] : 0;
            break;
        }
        case INT8: {
            const i8 *pa = (const i8 *)a_data;
            i8 *pr = (i8 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) pr[i] = pa[i] > 0 ? pa[i] : 0;
            break;
        }
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    return TENSOR_OK;
}

TensorStatus tensor_leaky_relu_cpu_op(Tensor *result, Tensor *a, float negative_slope) {
    if (!result || !a || !result->storage || !a->storage) return TENSOR_ERR_NULL_PTR;
    if (a->device.type != CPU || result->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;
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

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            float *pr = (float *)out_data;
#if defined(__SSE2__)
            const __m128 zero = _mm_setzero_ps();
            const __m128 slope = _mm_set1_ps(negative_slope);
            size_t i = 0;
            for (; i + 4 <= result->numel; i += 4) {
                __m128 va = _mm_loadu_ps(pa + i);
                __m128 scaled = _mm_mul_ps(va, slope);
                __m128 mask = _mm_cmpgt_ps(va, zero);
                _mm_storeu_ps(pr + i, _mm_or_ps(_mm_and_ps(mask, va),
                                                _mm_andnot_ps(mask, scaled)));
            }
            for (; i < result->numel; ++i) {
                pr[i] = pa[i] > 0.0f ? pa[i] : pa[i] * negative_slope;
            }
#else
            for (size_t i = 0; i < result->numel; ++i) {
                pr[i] = pa[i] > 0.0f ? pa[i] : pa[i] * negative_slope;
            }
#endif
            break;
        }
        case FLOAT16: {
            const u16 *pa = (const u16 *)a_data;
            u16 *pr = (u16 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                float v = f16_to_float(pa[i]);
                pr[i] = float_to_f16(v > 0.0f ? v : v * negative_slope);
            }
            break;
        }
        case BFLOAT16: {
            const u16 *pa = (const u16 *)a_data;
            u16 *pr = (u16 *)out_data;
            for (size_t i = 0; i < result->numel; ++i) {
                float v = bf16_to_float(pa[i]);
                pr[i] = float_to_bf16(v > 0.0f ? v : v * negative_slope);
            }
            break;
        }
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    return TENSOR_OK;
}

TensorStatus tensor_reduce_cpu_op(Tensor *result, Tensor *a, i64 axis, TensorOpKind op) {
    if (a->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;

    size_t ele_size = dtype_size(a->dtype);
    if (ele_size == 0) return TENSOR_ERR_UNSUPPORTED;

    const char *a_data = (const char *)a->storage->data_ptr + a->offset * ele_size;
    char *out_data = (char *)result->storage->data_ptr;

    size_t outer = 1;
    size_t reduce = (size_t)a->shape[axis];
    size_t inner = 1;
    for (i64 d = 0; d < axis; ++d) outer *= (size_t)a->shape[d];
    for (i64 d = axis + 1; d < a->ndim; ++d) inner *= (size_t)a->shape[d];
    size_t out_numel = result->numel;

    #define REDUCE_FLOAT(TYPE, TO_FLOAT, FROM_FLOAT)                                      \
        do {                                                                              \
            const TYPE *pa = (const TYPE *)a_data;                                        \
            TYPE *pr = (TYPE *)out_data;                                                  \
            if (reduce == 0) {                                                            \
                float fill = (op == TENSOR_OP_MEAN) ? NAN : 0.0f;                         \
                for (size_t n = 0; n < out_numel; ++n) pr[n] = FROM_FLOAT(fill);          \
            } else {                                                                      \
                for (size_t n = 0; n < out_numel; ++n) {                                  \
                    size_t inner_idx = n % inner;                                         \
                    size_t outer_idx = n / inner;                                         \
                    size_t base = (outer_idx * reduce) * inner + inner_idx;               \
                    float acc = 0.0f;                                                     \
                    for (size_t k = 0; k < reduce; ++k) {                                 \
                        acc += TO_FLOAT(pa[base + k * inner]);                            \
                    }                                                                     \
                    if (op == TENSOR_OP_MEAN) acc /= (float)reduce;                       \
                    pr[n] = FROM_FLOAT(acc);                                              \
                }                                                                         \
            }                                                                             \
        } while (0)

    #define REDUCE_INT(TYPE)                                                              \
        do {                                                                              \
            const TYPE *pa = (const TYPE *)a_data;                                        \
            TYPE *pr = (TYPE *)out_data;                                                  \
            if (reduce == 0) {                                                            \
                for (size_t n = 0; n < out_numel; ++n) pr[n] = (TYPE)0;                   \
            } else {                                                                      \
                for (size_t n = 0; n < out_numel; ++n) {                                  \
                    size_t inner_idx = n % inner;                                         \
                    size_t outer_idx = n / inner;                                         \
                    size_t base = (outer_idx * reduce) * inner + inner_idx;               \
                    i64 acc = 0;                                                          \
                    for (size_t k = 0; k < reduce; ++k) {                                 \
                        acc += (i64)pa[base + k * inner];                                 \
                    }                                                                     \
                    if (op == TENSOR_OP_MEAN) acc /= (i64)reduce;                         \
                    pr[n] = (TYPE)acc;                                                    \
                }                                                                         \
            }                                                                             \
        } while (0)

    switch (a->dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a_data;
            float *pr = (float *)out_data;
            if (reduce == 0) {
                float fill = (op == TENSOR_OP_MEAN) ? NAN : 0.0f;
                for (size_t n = 0; n < out_numel; ++n) pr[n] = fill;
            } else if (inner == 1) {
                for (size_t o = 0; o < outer; ++o) {
                    const float *src = pa + o * reduce;
                    float sum = 0.0f;
#if defined(__SSE2__)
                    __m128 acc = _mm_setzero_ps();
                    size_t k = 0;
                    for (; k + 4 <= reduce; k += 4) {
                        acc = _mm_add_ps(acc, _mm_loadu_ps(src + k));
                    }
                    float lanes[4];
                    _mm_storeu_ps(lanes, acc);
                    sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
                    for (; k < reduce; ++k) sum += src[k];
#else
                    for (size_t k = 0; k < reduce; ++k) sum += src[k];
#endif
                    if (op == TENSOR_OP_MEAN) sum /= (float)reduce;
                    pr[o] = sum;
                }
            } else {
                for (size_t o = 0; o < outer; ++o) {
                    const float *src = pa + o * reduce * inner;
                    float *dst = pr + o * inner;
                    size_t j = 0;
#if defined(__SSE2__)
                    for (; j + 4 <= inner; j += 4) {
                        __m128 acc = _mm_setzero_ps();
                        for (size_t k = 0; k < reduce; ++k) {
                            acc = _mm_add_ps(acc, _mm_loadu_ps(src + k * inner + j));
                        }
                        if (op == TENSOR_OP_MEAN) {
                            acc = _mm_div_ps(acc, _mm_set1_ps((float)reduce));
                        }
                        _mm_storeu_ps(dst + j, acc);
                    }
#endif
                    for (; j < inner; ++j) {
                        float sum = 0.0f;
                        for (size_t k = 0; k < reduce; ++k) sum += src[k * inner + j];
                        if (op == TENSOR_OP_MEAN) sum /= (float)reduce;
                        dst[j] = sum;
                    }
                }
            }
            break;
        }
        case FLOAT16:
            REDUCE_FLOAT(u16, f16_to_float, float_to_f16);
            break;
        case BFLOAT16:
            REDUCE_FLOAT(u16, bf16_to_float, float_to_bf16);
            break;
        case INT64:
            REDUCE_INT(i64);
            break;
        case INT32:
            REDUCE_INT(i32);
            break;
        case INT8:
            REDUCE_INT(i8);
            break;
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }

    #undef REDUCE_INT
    #undef REDUCE_FLOAT

    return TENSOR_OK;
}

TensorStatus tensor_strided_copy_cpu_op(Tensor *src, Tensor *dst) {
    if (!src || !dst || !src->storage || !dst->storage) return TENSOR_ERR_NULL_PTR;
    if (src->device.type != CPU || dst->device.type != CPU) return TENSOR_ERR_UNSUPPORTED;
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

    const char *src_data = (const char *)src->storage->data_ptr + src->offset * ele_size;
    char *dst_data = (char *)dst->storage->data_ptr + dst->offset * ele_size;

    i64 indices[TENSOR_MAX_DIM] = {0};
    for (size_t i = 0; i < src->numel; ++i) {
        size_t src_offset = 0;
        size_t dst_offset = 0;
        for (i64 d = 0; d < src->ndim; ++d) {
            src_offset += (size_t)indices[d] * (size_t)src->stride[d];
            dst_offset += (size_t)indices[d] * (size_t)dst->stride[d];
        }
        memcpy(dst_data + dst_offset * ele_size,
               src_data + src_offset * ele_size, ele_size);

        for (i64 d = src->ndim - 1; d >= 0; --d) {
            indices[d]++;
            if (indices[d] < src->shape[d]) break;
            indices[d] = 0;
        }
    }
    return TENSOR_OK;
}
