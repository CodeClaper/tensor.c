#include "minunit.h"
#include "tensor_core.h"
#include "tensor_view.h"
#include "tensorce_ops.h"
#include "tensor_utils.h"
#include <cuda_runtime.h>
#include <stdlib.h>

static Tensor *make_tensor(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create(&t, dtype, ndim, shape, CPU) != TENSOR_OK) return NULL;
    return t;
}

static Tensor *make_ones(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create_ones(&t, dtype, ndim, shape, CPU) != TENSOR_OK) return NULL;
    return t;
}

static Tensor *make_transpose(Tensor *tensor, i64 dim0, i64 dim1) {
    Tensor *view = NULL;
    if (tensor_transpose(&view, tensor, dim0, dim1) != TENSOR_OK) return NULL;
    return view;
}

static Tensor *make_filled(DType dtype, i64 ndim, i64 *shape, i64 *values, size_t count) {
    Tensor *t = make_tensor(dtype, ndim, shape);
    if (!t) return NULL;

    char *dst = (char *)t->storage->data_ptr;
    for (size_t i = 0; i < count && i < t->numel; ++i) {
        switch (dtype) {
            case FLOAT32:
                ((float *)dst)[i] = (float)values[i];
                break;
            case FLOAT16:
                ((u16 *)dst)[i] = float_to_f16((float)values[i]);
                break;
            case BFLOAT16:
                ((u16 *)dst)[i] = float_to_bf16((float)values[i]);
                break;
            case INT64:
                ((i64 *)dst)[i] = values[i];
                break;
            case INT32:
                ((i32 *)dst)[i] = (i32)values[i];
                break;
            case INT8:
                ((i8 *)dst)[i] = (i8)values[i];
                break;
            default:
                break;
        }
    }
    return t;
}


static inline float scalar_float_op(float va, float vb, TensorOpKind op) {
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

#define SCALAR_INT_OP(va, vb, op)                                   \
    ((op) == TENSOR_OP_ADD ? (va) + (vb) :                          \
     (op) == TENSOR_OP_SUB ? (va) - (vb) :                          \
     (op) == TENSOR_OP_MUL ? (va) * (vb) :                          \
     (op) == TENSOR_OP_DIV ? (va) / (vb) :                          \
     (op) == TENSOR_OP_MAXIMUM ? ((va) > (vb) ? (va) : (vb)) :      \
     ((va) < (vb) ? (va) : (vb)))

static inline bool scalar_bool_op(bool va, bool vb, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_ADD: return va || vb;
        case TENSOR_OP_SUB: return va && !vb;
        case TENSOR_OP_MUL: return va && vb;
        case TENSOR_OP_DIV: return vb ? va : false;
        case TENSOR_OP_MAXIMUM: return va || vb;
        case TENSOR_OP_MINIMUM: return va && vb;
        default: return false;
    }
}

typedef TensorStatus (*BinaryOpFn)(Tensor **, Tensor *, Tensor *);
typedef TensorStatus (*UnaryOpFn)(Tensor **, Tensor *);

static inline float scalar_unary_float_op(float va, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_NEG: return -va;
        case TENSOR_OP_EXP: return expf(va);
        case TENSOR_OP_SQRT: return sqrtf(va);
        case TENSOR_OP_SIN: return sinf(va);
        case TENSOR_OP_COS: return cosf(va);
        default: return 0.0f;
    }
}

static Tensor *make_unary_neg_input(DType dtype, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create(&t, dtype, 1, shape, CPU) != TENSOR_OK) return NULL;

    switch (dtype) {
        case FLOAT32: {
            float vals[] = {-4.0f, -1.0f, 0.0f, 1.0f, 4.0f};
            memcpy(t->storage->data_ptr, vals, sizeof(vals));
            break;
        }
        case FLOAT16: {
            float vals[] = {-4.0f, -1.0f, 0.0f, 1.0f, 4.0f};
            u16 *dst = (u16 *)t->storage->data_ptr;
            for (size_t i = 0; i < 5; ++i) dst[i] = float_to_f16(vals[i]);
            break;
        }
        case BFLOAT16: {
            float vals[] = {-4.0f, -1.0f, 0.0f, 1.0f, 4.0f};
            u16 *dst = (u16 *)t->storage->data_ptr;
            for (size_t i = 0; i < 5; ++i) dst[i] = float_to_bf16(vals[i]);
            break;
        }
        case INT64: {
            i64 vals[] = {-5, 0, 7, -9, 12};
            memcpy(t->storage->data_ptr, vals, sizeof(vals));
            break;
        }
        case INT32: {
            i32 vals[] = {-5, 0, 7, -9, 12};
            memcpy(t->storage->data_ptr, vals, sizeof(vals));
            break;
        }
        case INT8: {
            i8 vals[] = {-5, 0, 7, -9, 12};
            memcpy(t->storage->data_ptr, vals, sizeof(vals));
            break;
        }
        case BOOL: {
            bool vals[] = {true, false, false, true, true};
            memcpy(t->storage->data_ptr, vals, sizeof(vals));
            break;
        }
        default:
            tensor_free(t);
            return NULL;
    }
    return t;
}

static void fill_big_inputs(void *a, void *b, DType dtype, size_t n) {
    switch (dtype) {
        case FLOAT32: {
            float *pa = (float *)a;
            float *pb = (float *)b;
            for (size_t i = 0; i < n; ++i) {
                pa[i] = (float)((int)(i % 16) + 1);
                pb[i] = (float)(1u << (i % 4));
            }
            break;
        }
        case FLOAT16: {
            u16 *pa = (u16 *)a;
            u16 *pb = (u16 *)b;
            for (size_t i = 0; i < n; ++i) {
                pa[i] = float_to_f16((float)((int)(i % 16) + 1));
                pb[i] = float_to_f16((float)(1u << (i % 4)));
            }
            break;
        }
        case BFLOAT16: {
            u16 *pa = (u16 *)a;
            u16 *pb = (u16 *)b;
            for (size_t i = 0; i < n; ++i) {
                pa[i] = float_to_bf16((float)((int)(i % 16) + 1));
                pb[i] = float_to_bf16((float)(1u << (i % 4)));
            }
            break;
        }
        case INT64: {
            i64 *pa = (i64 *)a;
            i64 *pb = (i64 *)b;
            for (size_t i = 0; i < n; ++i) {
                pa[i] = (i64)(i % 1001) - 500;
                pb[i] = (i64)(i % 9) + 1;
            }
            break;
        }
        case INT32: {
            i32 *pa = (i32 *)a;
            i32 *pb = (i32 *)b;
            for (size_t i = 0; i < n; ++i) {
                pa[i] = (i32)(i % 1001) - 500;
                pb[i] = (i32)(i % 9) + 1;
            }
            break;
        }
        case INT8: {
            i8 *pa = (i8 *)a;
            i8 *pb = (i8 *)b;
            for (size_t i = 0; i < n; ++i) {
                pa[i] = (i8)((int)(i % 81) - 40);
                pb[i] = (i8)((i % 3) + 1);
            }
            break;
        }
        case BOOL: {
            bool *pa = (bool *)a;
            bool *pb = (bool *)b;
            for (size_t i = 0; i < n; ++i) {
                pa[i] = (i & 1u) != 0;
                pb[i] = (i & 2u) != 0;
            }
            break;
        }
        default:
            break;
    }
}

static void compute_big_expected(void *out, const void *a, const void *b,
                                 DType dtype, size_t n, TensorOpKind op) {
    switch (dtype) {
        case FLOAT32: {
            const float *pa = (const float *)a;
            const float *pb = (const float *)b;
            float *pr = (float *)out;
            for (size_t i = 0; i < n; ++i) {
                pr[i] = scalar_float_op(pa[i], pb[i], op);
            }
            break;
        }
        case FLOAT16: {
            const u16 *pa = (const u16 *)a;
            const u16 *pb = (const u16 *)b;
            u16 *pr = (u16 *)out;
            for (size_t i = 0; i < n; ++i) {
                float va = f16_to_float(pa[i]);
                float vb = f16_to_float(pb[i]);
                pr[i] = float_to_f16(scalar_float_op(va, vb, op));
            }
            break;
        }
        case BFLOAT16: {
            const u16 *pa = (const u16 *)a;
            const u16 *pb = (const u16 *)b;
            u16 *pr = (u16 *)out;
            for (size_t i = 0; i < n; ++i) {
                float va = bf16_to_float(pa[i]);
                float vb = bf16_to_float(pb[i]);
                pr[i] = float_to_bf16(scalar_float_op(va, vb, op));
            }
            break;
        }
        case INT64: {
            const i64 *pa = (const i64 *)a;
            const i64 *pb = (const i64 *)b;
            i64 *pr = (i64 *)out;
            for (size_t i = 0; i < n; ++i) pr[i] = SCALAR_INT_OP(pa[i], pb[i], op);
            break;
        }
        case INT32: {
            const i32 *pa = (const i32 *)a;
            const i32 *pb = (const i32 *)b;
            i32 *pr = (i32 *)out;
            for (size_t i = 0; i < n; ++i) pr[i] = SCALAR_INT_OP(pa[i], pb[i], op);
            break;
        }
        case INT8: {
            const i8 *pa = (const i8 *)a;
            const i8 *pb = (const i8 *)b;
            i8 *pr = (i8 *)out;
            for (size_t i = 0; i < n; ++i) pr[i] = SCALAR_INT_OP(pa[i], pb[i], op);
            break;
        }
        case BOOL: {
            const bool *pa = (const bool *)a;
            const bool *pb = (const bool *)b;
            bool *pr = (bool *)out;
            for (size_t i = 0; i < n; ++i) pr[i] = scalar_bool_op(pa[i], pb[i], op);
            break;
        }
        default:
            break;
    }
}

static void run_big_binary_case(DeviceType device, DType dtype, size_t n, double *elapsed_out) {
    static const BinaryOpFn ops[] = {
        tensor_add, tensor_sub, tensor_mul, tensor_div, tensor_maximum, tensor_minimum
    };
    static const TensorOpKind kinds[] = {
        TENSOR_OP_ADD, TENSOR_OP_SUB, TENSOR_OP_MUL, TENSOR_OP_DIV,
        TENSOR_OP_MAXIMUM, TENSOR_OP_MINIMUM
    };

    size_t elem_size = dtype_size(dtype);
    size_t bytes = n * elem_size;
    void *ha = malloc(bytes);
    void *hb = malloc(bytes);
    void *hout = malloc(bytes);
    void *hexp = malloc(bytes);
    mu_check(ha != NULL);
    mu_check(hb != NULL);
    mu_check(hout != NULL);
    mu_check(hexp != NULL);

    fill_big_inputs(ha, hb, dtype, n);

    i64 shape[] = {(i64)n};
    Tensor *a = NULL;
    Tensor *b = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_create(&a, dtype, 1, shape, device));
    mu_assert_int_eq(TENSOR_OK, tensor_create(&b, dtype, 1, shape, device));

    if (device == CPU) {
        memcpy(a->storage->data_ptr, ha, bytes);
        memcpy(b->storage->data_ptr, hb, bytes);
    } else {
        mu_assert_int_eq(cudaSuccess, cudaMemcpy(a->storage->data_ptr, ha, bytes, cudaMemcpyHostToDevice));
        mu_assert_int_eq(cudaSuccess, cudaMemcpy(b->storage->data_ptr, hb, bytes, cudaMemcpyHostToDevice));
    }

    double total_elapsed = 0.0;
    for (int k = 0; k < 6; ++k) {
        compute_big_expected(hexp, ha, hb, dtype, n, kinds[k]);

        Tensor *out = NULL;
        double start = mu_timer_real();
        TensorStatus status = ops[k](&out, a, b);
        if (device == CUDA) {
            mu_assert_int_eq(cudaSuccess, cudaDeviceSynchronize());
        }
        total_elapsed += mu_timer_real() - start;

        mu_assert_int_eq(TENSOR_OK, status);
        mu_check(out != NULL);
        mu_assert_int_eq((int)device, (int)out->device.type);
        mu_assert_int_eq((int)dtype, (int)out->dtype);
        mu_assert_int_eq((int)n, (int)out->numel);

        if (device == CPU) {
            memcpy(hout, out->storage->data_ptr, bytes);
        } else {
            mu_assert_int_eq(cudaSuccess, cudaMemcpy(hout, out->storage->data_ptr, bytes, cudaMemcpyDeviceToHost));
        }

        if (memcmp(hout, hexp, bytes) != 0) {
            tensor_free(out);
            tensor_free(b);
            tensor_free(a);
            free(hexp);
            free(hout);
            free(hb);
            free(ha);
            mu_fail("big binary op result mismatch");
        }
        tensor_free(out);
    }

    *elapsed_out = total_elapsed;
    free(hexp);
    free(hout);
    free(hb);
    free(ha);
    tensor_free(b);
    tensor_free(a);
}

static bool report_big_binary_perf_enabled(void) {
    const char *report = getenv("REPORT");
    return report != NULL && strcmp(report, "1") == 0;
}

static void report_big_binary_perf(DeviceType device, DType dtype, size_t n, double elapsed) {
    double bytes = (double)n * (double)dtype_size(dtype) * 3.0 * 6.0;
    double gbps = elapsed > 0.0 ? bytes / elapsed / 1e9 : 0.0;
    printf("\n[perf] %s %-8s n=%zu ops=6 total=%.3f ms (%.2f GB/s)\n",
           device == CPU ? "CPU" : "CUDA", dtype_name(dtype), n, elapsed * 1000.0, gbps);
}

MU_TEST(test_tensor_add_float32_1d) {
    i64 shape[] = {4};
    i64 a_values[] = {1, 2, 3, 4};
    i64 b_values[] = {5, 6, 7, 8};
    Tensor *a = make_filled(FLOAT32, 1, shape, a_values, 4);
    Tensor *b = make_filled(FLOAT32, 1, shape, b_values, 4);
    Tensor *out = NULL;

    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_add(&out, a, b));
    mu_check(out != NULL);
    mu_assert_int_eq(1, (int)out->ndim);
    mu_assert_int_eq(4, (int)out->numel);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);

    float *data = (float *)out->storage->data_ptr;
    float expected[] = {6.0f, 8.0f, 10.0f, 12.0f};
    for (i32 i = 0; i < 4; ++i) {
        mu_assert_double_eq(expected[i], (double)data[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_sub_float32_2d) {
    i64 shape[] = {2, 3};
    i64 a_values[] = {10, 20, 30, 40, 50, 60};
    i64 b_values[] = {1, 2, 3, 4, 5, 6};
    Tensor *a = make_filled(FLOAT32, 2, shape, a_values, 6);
    Tensor *b = make_filled(FLOAT32, 2, shape, b_values, 6);
    Tensor *out = NULL;

    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_sub(&out, a, b));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(6, (int)out->numel);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);

    float *data = (float *)out->storage->data_ptr;
    float expected[] = {9.0f, 18.0f, 27.0f, 36.0f, 45.0f, 54.0f};
    for (i32 i = 0; i < 6; ++i) {
        mu_assert_double_eq(expected[i], (double)data[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_mul_float32_2d) {
    i64 shape[] = {2, 3};
    i64 a_values[] = {1, 2, 3, 4, 5, 6};
    i64 b_values[] = {2, 3, 4, 5, 6, 7};
    Tensor *a = make_filled(FLOAT32, 2, shape, a_values, 6);
    Tensor *b = make_filled(FLOAT32, 2, shape, b_values, 6);
    Tensor *out = NULL;

    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_mul(&out, a, b));
    mu_check(out != NULL);
    mu_assert_int_eq(6, (int)out->numel);

    float *data = (float *)out->storage->data_ptr;
    float expected[] = {2.0f, 6.0f, 12.0f, 20.0f, 30.0f, 42.0f};
    for (i32 i = 0; i < 6; ++i) {
        mu_assert_double_eq(expected[i], (double)data[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_div_float32_2d) {
    i64 shape[] = {2, 3};
    i64 a_values[] = {2, 6, 12, 20, 30, 42};
    i64 b_values[] = {2, 3, 4, 5, 6, 7};
    Tensor *a = make_filled(FLOAT32, 2, shape, a_values, 6);
    Tensor *b = make_filled(FLOAT32, 2, shape, b_values, 6);
    Tensor *out = NULL;

    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_div(&out, a, b));
    mu_check(out != NULL);
    mu_assert_int_eq(6, (int)out->numel);

    float *data = (float *)out->storage->data_ptr;
    float expected[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    for (i32 i = 0; i < 6; ++i) {
        mu_assert_double_eq(expected[i], (double)data[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_int32) {
    i64 shape[] = {4};
    i64 a_values[] = {10, 20, 30, 40};
    i64 b_values[] = {2, 4, 5, 8};
    Tensor *a = make_filled(INT32, 1, shape, a_values, 4);
    Tensor *b = make_filled(INT32, 1, shape, b_values, 4);
    Tensor *out = NULL;

    mu_check(a != NULL);
    mu_check(b != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_add(&out, a, b));
    i32 *sum = (i32 *)out->storage->data_ptr;
    i32 expected_sum[] = {12, 24, 35, 48};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(expected_sum[i], sum[i]);
    tensor_free(out);

    mu_assert_int_eq(TENSOR_OK, tensor_sub(&out, a, b));
    i32 *diff = (i32 *)out->storage->data_ptr;
    i32 expected_diff[] = {8, 16, 25, 32};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(expected_diff[i], diff[i]);
    tensor_free(out);

    mu_assert_int_eq(TENSOR_OK, tensor_mul(&out, a, b));
    i32 *prod = (i32 *)out->storage->data_ptr;
    i32 expected_prod[] = {20, 80, 150, 320};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(expected_prod[i], prod[i]);
    tensor_free(out);

    mu_assert_int_eq(TENSOR_OK, tensor_div(&out, a, b));
    i32 *quot = (i32 *)out->storage->data_ptr;
    i32 expected_quot[] = {5, 5, 6, 5};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(expected_quot[i], quot[i]);
    tensor_free(out);

    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_dtypes) {
    i64 shape[] = {3};

    Tensor *a = make_ones(INT64, 1, shape);
    Tensor *b = make_ones(INT64, 1, shape);
    Tensor *out = NULL;
    mu_check(a != NULL && b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_add(&out, a, b));
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_int_eq(2, (int)((i64 *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(b);
    tensor_free(a);

    a = make_ones(INT8, 1, shape);
    b = make_ones(INT8, 1, shape);
    mu_check(a != NULL && b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_mul(&out, a, b));
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_int_eq(1, (int)((i8 *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(b);
    tensor_free(a);

    a = make_ones(FLOAT16, 1, shape);
    b = make_ones(FLOAT16, 1, shape);
    mu_check(a != NULL && b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_add(&out, a, b));
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_int_eq(0x4000, (int)((u16 *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(b);
    tensor_free(a);

    a = make_ones(BFLOAT16, 1, shape);
    b = make_ones(BFLOAT16, 1, shape);
    mu_check(a != NULL && b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_add(&out, a, b));
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_int_eq(0x4000, (int)((u16 *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_maximum_minimum) {
    i64 shape[] = {4};
    i64 a_values[] = {1, 9, -3, 5};
    i64 b_values[] = {4, 2, 7, 5};
    Tensor *a = make_filled(FLOAT32, 1, shape, a_values, 4);
    Tensor *b = make_filled(FLOAT32, 1, shape, b_values, 4);
    Tensor *out = NULL;
    mu_check(a != NULL);
    mu_check(b != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_maximum(&out, a, b));
    mu_check(out != NULL);
    float *max_data = (float *)out->storage->data_ptr;
    float expected_max[] = {4.0f, 9.0f, 7.0f, 5.0f};
    for (i32 i = 0; i < 4; ++i) mu_assert_double_eq(expected_max[i], (double)max_data[i]);
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_minimum(&out, a, b));
    mu_check(out != NULL);
    float *min_data = (float *)out->storage->data_ptr;
    float expected_min[] = {1.0f, 2.0f, -3.0f, 5.0f};
    for (i32 i = 0; i < 4; ++i) mu_assert_double_eq(expected_min[i], (double)min_data[i]);
    tensor_free(out);
    out = NULL;

    tensor_free(b);
    tensor_free(a);

    a = make_filled(INT32, 1, shape, a_values, 4);
    b = make_filled(INT32, 1, shape, b_values, 4);
    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_maximum(&out, a, b));
    i32 *imax = (i32 *)out->storage->data_ptr;
    i32 expected_imax[] = {4, 9, 7, 5};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(expected_imax[i], imax[i]);
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_minimum(&out, a, b));
    i32 *imin = (i32 *)out->storage->data_ptr;
    i32 expected_imin[] = {1, 2, -3, 5};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(expected_imin[i], imin[i]);
    tensor_free(out);
    out = NULL;
    tensor_free(b);
    tensor_free(a);

    bool av[] = {false, false, true, true};
    bool bv[] = {false, true, false, true};
    Tensor *ba = make_tensor(BOOL, 1, shape);
    Tensor *bb = make_tensor(BOOL, 1, shape);
    mu_check(ba != NULL);
    mu_check(bb != NULL);
    memcpy(ba->storage->data_ptr, av, sizeof(av));
    memcpy(bb->storage->data_ptr, bv, sizeof(bv));

    mu_assert_int_eq(TENSOR_OK, tensor_maximum(&out, ba, bb));
    bool *bmax = (bool *)out->storage->data_ptr;
    bool expected_bmax[] = {false, true, true, true};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(expected_bmax[i], bmax[i]);
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_minimum(&out, ba, bb));
    bool *bmin = (bool *)out->storage->data_ptr;
    bool expected_bmin[] = {false, false, false, true};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(expected_bmin[i], bmin[i]);
    tensor_free(out);
    tensor_free(bb);
    tensor_free(ba);
}

MU_TEST(test_tensor_sum_mean) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    Tensor *a = make_filled(FLOAT32, 2, shape, values, 6);
    Tensor *out = NULL;
    mu_check(a != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_sum(&out, a, 0));
    mu_check(out != NULL);
    mu_assert_int_eq(1, (int)out->ndim);
    mu_assert_int_eq(3, (int)out->shape[0]);
    float *sum0 = (float *)out->storage->data_ptr;
    float expected_sum0[] = {5.0f, 7.0f, 9.0f};
    for (i32 i = 0; i < 3; ++i) mu_assert_double_eq(expected_sum0[i], (double)sum0[i]);
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_sum(&out, a, 1));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->shape[0]);
    float *sum1 = (float *)out->storage->data_ptr;
    float expected_sum1[] = {6.0f, 15.0f};
    for (i32 i = 0; i < 2; ++i) mu_assert_double_eq(expected_sum1[i], (double)sum1[i]);
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_mean(&out, a, 0));
    mu_check(out != NULL);
    float *mean0 = (float *)out->storage->data_ptr;
    float expected_mean0[] = {2.5f, 3.5f, 4.5f};
    for (i32 i = 0; i < 3; ++i) mu_assert_double_eq(expected_mean0[i], (double)mean0[i]);
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_mean(&out, a, -1));
    mu_check(out != NULL);
    float *mean1 = (float *)out->storage->data_ptr;
    float expected_mean1[] = {2.0f, 5.0f};
    for (i32 i = 0; i < 2; ++i) mu_assert_double_eq(expected_mean1[i], (double)mean1[i]);
    tensor_free(out);
    out = NULL;
    tensor_free(a);

    i64 shape1d[] = {4};
    i64 values1d[] = {1, 2, 3, 4};
    a = make_filled(FLOAT32, 1, shape1d, values1d, 4);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_sum(&out, a, 0));
    mu_assert_int_eq(0, (int)out->ndim);
    mu_assert_int_eq(1, (int)out->numel);
    mu_assert_double_eq(10.0, (double)*(float *)out->storage->data_ptr);
    tensor_free(out);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_mean(&out, a, 0));
    mu_assert_double_eq(2.5, (double)*(float *)out->storage->data_ptr);
    tensor_free(out);
    out = NULL;
    tensor_free(a);

    i64 shape3d[] = {2, 2, 3};
    i64 values3d[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    a = make_filled(FLOAT32, 3, shape3d, values3d, 12);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_sum(&out, a, 1));
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    float *sum3d = (float *)out->storage->data_ptr;
    float expected_sum3d[] = {5, 7, 9, 17, 19, 21};
    for (i32 i = 0; i < 6; ++i) mu_assert_double_eq(expected_sum3d[i], (double)sum3d[i]);
    tensor_free(out);
    out = NULL;
    tensor_free(a);

    i64 int_values[] = {10, 20, 30, 40};
    a = make_filled(INT32, 1, shape1d, int_values, 4);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_sum(&out, a, 0));
    mu_assert_int_eq(100, *(i32 *)out->storage->data_ptr);
    tensor_free(out);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_mean(&out, a, 0));
    mu_assert_int_eq(25, *(i32 *)out->storage->data_ptr);
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_sum(&out, a, 1));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_mean(&out, a, -2));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_sum(&out, NULL, 0));
    mu_check(out == NULL);
    tensor_free(a);

    i64 shape_bool[] = {3};
    Tensor *b = make_tensor(BOOL, 1, shape_bool);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_sum(&out, b, 0));
    mu_check(out == NULL);
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_mean(&out, b, 0));
    mu_check(out == NULL);
    tensor_free(b);

    i64 shape_sq[] = {2, 2};
    a = make_ones(FLOAT32, 2, shape_sq);
    Tensor *t = make_transpose(a, 0, 1);
    mu_check(a != NULL);
    mu_check(t != NULL);
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_sum(&out, t, 0));
    mu_check(out == NULL);
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_mean(&out, t, 0));
    mu_check(out == NULL);
    tensor_free(t);
    tensor_free(a);

    i64 empty_shape[] = {2, 0, 2};
    a = make_tensor(FLOAT32, 3, empty_shape);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_sum(&out, a, 1));
    mu_check(out != NULL);
    mu_assert_int_eq(4, (int)out->numel);
    for (i32 i = 0; i < 4; ++i) {
        mu_assert_double_eq(0.0, (double)((float *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_mean(&out, a, 1));
    mu_check(out != NULL);
    mu_assert_int_eq(4, (int)out->numel);
    for (i32 i = 0; i < 4; ++i) {
        mu_check(isnan(((float *)out->storage->data_ptr)[i]));
    }
    tensor_free(out);
    out = NULL;
    tensor_free(a);
}

MU_TEST(test_tensor_sum_mean_cuda) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    Tensor *cpu = make_filled(FLOAT32, 2, shape, values, 6);
    mu_check(cpu != NULL);
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};
    Tensor *gpu = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_sum(&out, gpu, 0));
    mu_check(out != NULL);
    mu_assert_int_eq(CUDA, (int)out->device.type);
    Tensor *back = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
    float *sum0 = (float *)back->storage->data_ptr;
    float expected_sum0[] = {5.0f, 7.0f, 9.0f};
    for (i32 i = 0; i < 3; ++i) mu_assert_double_eq(expected_sum0[i], (double)sum0[i]);
    tensor_free(back);
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_mean(&out, gpu, -1));
    mu_check(out != NULL);
    back = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
    float *mean1 = (float *)back->storage->data_ptr;
    float expected_mean1[] = {2.0f, 5.0f};
    for (i32 i = 0; i < 2; ++i) mu_assert_double_eq(expected_mean1[i], (double)mean1[i]);
    tensor_free(back);
    tensor_free(out);

    tensor_free(gpu);
    tensor_free(cpu);
}


MU_TEST(test_tensor_softmax) {
    i64 shape1d[] = {3};
    i64 values1d[] = {1, 2, 3};
    Tensor *a = make_filled(FLOAT32, 1, shape1d, values1d, 3);
    Tensor *out = NULL;
    mu_check(a != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, a, 0));
    mu_check(out != NULL);
    mu_assert_int_eq(CPU, (int)out->device.type);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(1, (int)out->ndim);
    mu_assert_int_eq(3, (int)out->shape[0]);
    float e0 = expf(1.0f), e1 = expf(2.0f), e2 = expf(3.0f);
    float sum = e0 + e1 + e2;
    float *data = (float *)out->storage->data_ptr;
    mu_check(fabsf(data[0] - e0 / sum) < 1e-5f);
    mu_check(fabsf(data[1] - e1 / sum) < 1e-5f);
    mu_check(fabsf(data[2] - e2 / sum) < 1e-5f);
    tensor_free(out);
    out = NULL;

    i64 shape2d[] = {2, 3};
    i64 values2d[] = {1, 2, 3, 1, 2, 3};
    a = make_filled(FLOAT32, 2, shape2d, values2d, 6);
    mu_check(a != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, a, -1));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    data = (float *)out->storage->data_ptr;
    for (i32 r = 0; r < 2; ++r) {
        mu_check(fabsf(data[r * 3 + 0] - e0 / sum) < 1e-5f);
        mu_check(fabsf(data[r * 3 + 1] - e1 / sum) < 1e-5f);
        mu_check(fabsf(data[r * 3 + 2] - e2 / sum) < 1e-5f);
    }
    tensor_free(out);
    out = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, a, 0));
    mu_check(out != NULL);
    data = (float *)out->storage->data_ptr;
    for (i32 c = 0; c < 3; ++c) {
        mu_check(fabsf(data[c] - 0.5f) < 1e-5f);
        mu_check(fabsf(data[3 + c] - 0.5f) < 1e-5f);
    }
    tensor_free(out);
    out = NULL;

    float *in = (float *)a->storage->data_ptr;
    for (i32 i = 0; i < 6; ++i) mu_assert_double_eq((double)values2d[i], (double)in[i]);
    tensor_free(a);

    i64 shape_large[] = {2};
    i64 values_large[] = {1000, 1001};
    a = make_filled(FLOAT32, 1, shape_large, values_large, 2);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, a, -1));
    mu_check(out != NULL);
    data = (float *)out->storage->data_ptr;
    float es = expf(-1.0f);
    mu_check(fabsf(data[0] - es / (1.0f + es)) < 1e-5f);
    mu_check(fabsf(data[1] - 1.0f / (1.0f + es)) < 1e-5f);
    tensor_free(out);
    out = NULL;
    tensor_free(a);

    i64 shape3d[] = {2, 2, 2};
    i64 values3d[] = {1, 2, 3, 4, 5, 6, 7, 8};
    a = make_filled(FLOAT32, 3, shape3d, values3d, 8);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, a, 1));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(2, (int)out->shape[2]);
    data = (float *)out->storage->data_ptr;
    float p_low = expf(-2.0f) / (1.0f + expf(-2.0f));
    float p_high = 1.0f - p_low;
    mu_check(fabsf(data[0] - p_low) < 1e-5f);
    mu_check(fabsf(data[1] - p_low) < 1e-5f);
    mu_check(fabsf(data[2] - p_high) < 1e-5f);
    mu_check(fabsf(data[3] - p_high) < 1e-5f);
    mu_check(fabsf(data[4] - p_low) < 1e-5f);
    mu_check(fabsf(data[5] - p_low) < 1e-5f);
    mu_check(fabsf(data[6] - p_high) < 1e-5f);
    mu_check(fabsf(data[7] - p_high) < 1e-5f);
    tensor_free(out);
    out = NULL;
    tensor_free(a);
}

MU_TEST(test_tensor_softmax_dtypes) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    DType dtypes[] = {FLOAT16, BFLOAT16};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *a = make_filled(dtype, 2, shape, values, 6);
        Tensor *out = NULL;
        mu_check(a != NULL);
        mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, a, -1));
        mu_check(out != NULL);
        mu_assert_int_eq((int)dtype, (int)out->dtype);
        mu_assert_int_eq(6, (int)out->numel);

        for (i32 r = 0; r < 2; ++r) {
            float row[3];
            float sum = 0.0f;
            for (i32 c = 0; c < 3; ++c) {
                float x = (float)values[r * 3 + c];
                row[c] = expf(x - 6.0f);
                sum += row[c];
            }
            for (i32 c = 0; c < 3; ++c) {
                float expected = row[c] / sum;
                float actual;
                if (dtype == FLOAT16) {
                    actual = f16_to_float(((u16 *)out->storage->data_ptr)[r * 3 + c]);
                } else {
                    actual = bf16_to_float(((u16 *)out->storage->data_ptr)[r * 3 + c]);
                }
                float tol = dtype == FLOAT16 ? 0.01f : 0.05f;
                mu_check(fabsf(actual - expected) <= tol);
            }
        }
        tensor_free(out);
        tensor_free(a);
    }
}

MU_TEST(test_tensor_softmax_errors) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    Tensor *a = make_filled(FLOAT32, 2, shape, values, 6);
    Tensor *out = (Tensor *)0x1;
    mu_check(a != NULL);

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_softmax(NULL, a, 0));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_softmax(&out, NULL, 0));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_softmax(&out, a, 2));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_softmax(&out, a, -3));
    mu_check(out == NULL);
    tensor_free(a);

    i64 shape_bool[] = {3};
    Tensor *b = make_ones(BOOL, 1, shape_bool);
    mu_check(b != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_softmax(&out, b, 0));
    mu_check(out == NULL);
    tensor_free(b);

    a = make_filled(INT32, 1, shape_bool, values, 3);
    mu_check(a != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_softmax(&out, a, 0));
    mu_check(out == NULL);
    tensor_free(a);

    i64 sq_shape[] = {2, 2};
    a = make_ones(FLOAT32, 2, sq_shape);
    Tensor *t = make_transpose(a, 0, 1);
    mu_check(a != NULL);
    mu_check(t != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_softmax(&out, t, 0));
    mu_check(out == NULL);
    tensor_free(t);
    tensor_free(a);

    i64 empty_shape[] = {2, 0, 2};
    a = make_tensor(FLOAT32, 3, empty_shape);
    mu_check(a != NULL);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, a, 1));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, a, 0));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    tensor_free(a);
}

MU_TEST(test_tensor_softmax_cuda) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16};
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *cpu = make_filled(dtype, 2, shape, values, 6);
        mu_check(cpu != NULL);
        Tensor *gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_softmax(&out, gpu, -1));
        mu_check(out != NULL);
        mu_assert_int_eq(CUDA, (int)out->device.type);
        mu_assert_int_eq((int)dtype, (int)out->dtype);
        mu_assert_int_eq(6, (int)out->numel);

        Tensor *back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
        for (i32 r = 0; r < 2; ++r) {
            float row[3];
            float sum = 0.0f;
            for (i32 c = 0; c < 3; ++c) {
                float x = (float)values[r * 3 + c];
                row[c] = expf(x - 6.0f);
                sum += row[c];
            }
            for (i32 c = 0; c < 3; ++c) {
                float expected = row[c] / sum;
                float actual;
                if (dtype == FLOAT32) {
                    actual = ((float *)back->storage->data_ptr)[r * 3 + c];
                } else if (dtype == FLOAT16) {
                    actual = f16_to_float(((u16 *)back->storage->data_ptr)[r * 3 + c]);
                } else {
                    actual = bf16_to_float(((u16 *)back->storage->data_ptr)[r * 3 + c]);
                }
                float tol = dtype == FLOAT32 ? 1e-5f : (dtype == FLOAT16 ? 0.01f : 0.05f);
                mu_check(fabsf(actual - expected) <= tol);
            }
        }

        tensor_free(back);
        tensor_free(out);
        tensor_free(gpu);
        tensor_free(cpu);
    }
}

MU_TEST(test_tensor_matmat_float32) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 a_values[] = {1, 2, 3, 4, 5, 6};
    i64 b_values[] = {7, 8, 9, 10, 11, 12};
    Tensor *a = make_filled(FLOAT32, 2, shape_a, a_values, 6);
    Tensor *b = make_filled(FLOAT32, 2, shape_b, b_values, 6);
    Tensor *out = NULL;
    mu_check(a != NULL);
    mu_check(b != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_matmat(&out, a, b));
    mu_check(out != NULL);
    mu_assert_int_eq(CPU, (int)out->device.type);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(4, (int)out->numel);

    float *data = (float *)out->storage->data_ptr;
    float expected[] = {58.0f, 64.0f, 139.0f, 154.0f};
    for (i32 i = 0; i < 4; ++i) {
        mu_assert_double_eq(expected[i], (double)data[i]);
    }

    float *ad = (float *)a->storage->data_ptr;
    float *bd = (float *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; ++i) {
        mu_assert_double_eq((double)a_values[i], (double)ad[i]);
        mu_assert_double_eq((double)b_values[i], (double)bd[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_matmat_dtypes) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 a_values[] = {1, 2, 3, 4, 5, 6};
    i64 b_values[] = {1, 2, 3, 4, 5, 6};
    i64 expected[] = {22, 28, 49, 64};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *a = make_filled(dtype, 2, shape_a, a_values, 6);
        Tensor *b = make_filled(dtype, 2, shape_b, b_values, 6);
        Tensor *out = NULL;
        mu_check(a != NULL);
        mu_check(b != NULL);

        mu_assert_int_eq(TENSOR_OK, tensor_matmat(&out, a, b));
        mu_check(out != NULL);
        mu_assert_int_eq((int)dtype, (int)out->dtype);
        mu_assert_int_eq(4, (int)out->numel);

        for (i32 i = 0; i < 4; ++i) {
            switch (dtype) {
                case FLOAT32:
                    mu_check(fabsf(((float *)out->storage->data_ptr)[i] -
                                   (float)expected[i]) < 1e-4f);
                    break;
                case FLOAT16:
                    mu_check(fabsf(f16_to_float(((u16 *)out->storage->data_ptr)[i]) -
                                   (float)expected[i]) < 1e-2f);
                    break;
                case BFLOAT16:
                    mu_check(fabsf(bf16_to_float(((u16 *)out->storage->data_ptr)[i]) -
                                   (float)expected[i]) < 1e-2f);
                    break;
                case INT64:
                    mu_assert_int_eq((int)expected[i],
                                     (int)((i64 *)out->storage->data_ptr)[i]);
                    break;
                case INT32:
                    mu_assert_int_eq((int)expected[i],
                                     (int)((i32 *)out->storage->data_ptr)[i]);
                    break;
                case INT8:
                    mu_assert_int_eq((int)expected[i],
                                     (int)((i8 *)out->storage->data_ptr)[i]);
                    break;
                default:
                    break;
            }
        }

        tensor_free(out);
        tensor_free(b);
        tensor_free(a);
    }
}

MU_TEST(test_tensor_matmat_errors) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    Tensor *a = make_ones(FLOAT32, 2, shape_a);
    Tensor *b = make_ones(FLOAT32, 2, shape_b);
    Tensor *out = (Tensor *)0x1;
    mu_check(a != NULL);
    mu_check(b != NULL);

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_matmat(NULL, a, b));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_matmat(&out, NULL, b));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_matmat(&out, a, NULL));
    mu_check(out == NULL);

    i64 shape_bad_inner[] = {2, 2};
    Tensor *bad_inner = make_ones(FLOAT32, 2, shape_bad_inner);
    mu_check(bad_inner != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_matmat(&out, a, bad_inner));
    mu_check(out == NULL);
    tensor_free(bad_inner);

    i64 shape_1d[] = {3};
    Tensor *vec = make_ones(FLOAT32, 1, shape_1d);
    mu_check(vec != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_matmat(&out, a, vec));
    mu_check(out == NULL);
    tensor_free(vec);

    Tensor *int_b = make_filled(INT32, 2, shape_b, (i64[]){1, 2, 3, 4, 5, 6}, 6);
    mu_check(int_b != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH, tensor_matmat(&out, a, int_b));
    mu_check(out == NULL);
    tensor_free(int_b);

    i64 sq_shape[] = {2, 2};
    Tensor *sq = make_ones(FLOAT32, 2, sq_shape);
    Tensor *t = make_transpose(sq, 0, 1);
    mu_check(sq != NULL);
    mu_check(t != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_matmat(&out, t, t));
    mu_check(out == NULL);
    tensor_free(t);
    tensor_free(sq);

    Tensor *bool_a = make_ones(BOOL, 2, sq_shape);
    Tensor *bool_b = make_ones(BOOL, 2, sq_shape);
    mu_check(bool_a != NULL);
    mu_check(bool_b != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_matmat(&out, bool_a, bool_b));
    mu_check(out == NULL);
    tensor_free(bool_b);
    tensor_free(bool_a);

    i64 empty_shape[] = {0, 3};
    Tensor *empty_a = make_ones(FLOAT32, 2, empty_shape);
    mu_check(empty_a != NULL);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_matmat(&out, empty_a, b));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(0, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    out = NULL;
    tensor_free(empty_a);

    i64 zero_k_a[] = {2, 0};
    i64 zero_k_b[] = {0, 3};
    Tensor *za = make_tensor(FLOAT32, 2, zero_k_a);
    Tensor *zb = make_tensor(FLOAT32, 2, zero_k_b);
    mu_check(za != NULL);
    mu_check(zb != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_matmat(&out, za, zb));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    for (i32 i = 0; i < 6; ++i) {
        mu_assert_double_eq(0.0, (double)((float *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(zb);
    tensor_free(za);

    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_matmat_cuda) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 a_values[] = {1, 2, 3, 4, 5, 6};
    i64 b_values[] = {7, 8, 9, 10, 11, 12};
    i64 expected[] = {58, 64, 139, 154};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT32};
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *a_cpu = make_filled(dtype, 2, shape_a, a_values, 6);
        Tensor *b_cpu = make_filled(dtype, 2, shape_b, b_values, 6);
        mu_check(a_cpu != NULL);
        mu_check(b_cpu != NULL);
        Tensor *a_gpu = NULL;
        Tensor *b_gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&a_gpu, a_cpu, cuda));
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&b_gpu, b_cpu, cuda));

        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_matmat(&out, a_gpu, b_gpu));
        mu_check(out != NULL);
        mu_assert_int_eq(CUDA, (int)out->device.type);
        mu_assert_int_eq((int)dtype, (int)out->dtype);
        mu_assert_int_eq(2, (int)out->shape[0]);
        mu_assert_int_eq(2, (int)out->shape[1]);
        mu_assert_int_eq(4, (int)out->numel);

        Tensor *back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
        for (i32 i = 0; i < 4; ++i) {
            switch (dtype) {
                case FLOAT32:
                    mu_check(fabsf(((float *)back->storage->data_ptr)[i] -
                                   (float)expected[i]) < 1e-4f);
                    break;
                case FLOAT16:
                    mu_check(fabsf(f16_to_float(((u16 *)back->storage->data_ptr)[i]) -
                                   (float)expected[i]) < 1e-2f);
                    break;
                case BFLOAT16:
                    mu_check(fabsf(bf16_to_float(((u16 *)back->storage->data_ptr)[i]) -
                                   (float)expected[i]) < 1e-2f);
                    break;
                case INT32:
                    mu_assert_int_eq((int)expected[i],
                                     (int)((i32 *)back->storage->data_ptr)[i]);
                    break;
                default:
                    break;
            }
        }

        tensor_free(back);
        tensor_free(out);
        tensor_free(b_gpu);
        tensor_free(a_gpu);
        tensor_free(b_cpu);
        tensor_free(a_cpu);
    }

    Tensor *cpu_a = make_ones(FLOAT32, 2, shape_a);
    Tensor *gpu_b = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_create(&gpu_b, FLOAT32, 2, shape_b, CUDA));
    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH, tensor_matmat(&out, cpu_a, gpu_b));
    mu_check(out == NULL);
    tensor_free(gpu_b);
    tensor_free(cpu_a);
}

MU_TEST(test_tensor_addmm_float32) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 shape_c[] = {2, 2};
    i64 a_values[] = {1, 2, 3, 4, 5, 6};
    i64 b_values[] = {7, 8, 9, 10, 11, 12};
    i64 c_values[] = {1, 2, 3, 4};
    Tensor *a = make_filled(FLOAT32, 2, shape_a, a_values, 6);
    Tensor *b = make_filled(FLOAT32, 2, shape_b, b_values, 6);
    Tensor *c = make_filled(FLOAT32, 2, shape_c, c_values, 4);
    Tensor *out = NULL;
    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_check(c != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_addmm(&out, a, b, c, 2.0, 0.5));
    mu_check(out != NULL);
    mu_assert_int_eq(CPU, (int)out->device.type);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(4, (int)out->numel);

    float *data = (float *)out->storage->data_ptr;
    float expected[] = {31.0f, 36.0f, 75.5f, 85.0f};
    for (i32 i = 0; i < 4; ++i) {
        mu_assert_double_eq((double)expected[i], (double)data[i]);
    }

    float *ad = (float *)a->storage->data_ptr;
    float *bd = (float *)b->storage->data_ptr;
    float *cd = (float *)c->storage->data_ptr;
    for (i32 i = 0; i < 6; ++i) {
        mu_assert_double_eq((double)a_values[i], (double)ad[i]);
        mu_assert_double_eq((double)b_values[i], (double)bd[i]);
    }
    for (i32 i = 0; i < 4; ++i) {
        mu_assert_double_eq((double)c_values[i], (double)cd[i]);
    }

    tensor_free(out);
    tensor_free(c);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_addmm_dtypes) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 shape_c[] = {2, 2};
    i64 a_values[] = {1, 2, 3, 4, 5, 6};
    i64 b_values[] = {1, 2, 3, 4, 5, 6};
    i64 c_values[] = {1, 2, 3, 4};
    i64 expected[] = {24, 32, 55, 72};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *a = make_filled(dtype, 2, shape_a, a_values, 6);
        Tensor *b = make_filled(dtype, 2, shape_b, b_values, 6);
        Tensor *c = make_filled(dtype, 2, shape_c, c_values, 4);
        Tensor *out = NULL;
        mu_check(a != NULL);
        mu_check(b != NULL);
        mu_check(c != NULL);

        mu_assert_int_eq(TENSOR_OK, tensor_addmm(&out, a, b, c, 2.0, 1.0));
        mu_check(out != NULL);
        mu_assert_int_eq((int)dtype, (int)out->dtype);
        mu_assert_int_eq(4, (int)out->numel);

        for (i32 i = 0; i < 4; ++i) {
            switch (dtype) {
                case FLOAT32:
                    mu_check(fabsf(((float *)out->storage->data_ptr)[i] -
                                   (float)expected[i]) < 1e-4f);
                    break;
                case FLOAT16:
                    mu_check(fabsf(f16_to_float(((u16 *)out->storage->data_ptr)[i]) -
                                   (float)expected[i]) < 1e-2f);
                    break;
                case BFLOAT16:
                    mu_check(fabsf(bf16_to_float(((u16 *)out->storage->data_ptr)[i]) -
                                   (float)expected[i]) < 1e-2f);
                    break;
                case INT64:
                    mu_assert_int_eq((int)expected[i],
                                     (int)((i64 *)out->storage->data_ptr)[i]);
                    break;
                case INT32:
                    mu_assert_int_eq((int)expected[i],
                                     (int)((i32 *)out->storage->data_ptr)[i]);
                    break;
                case INT8:
                    mu_assert_int_eq((int)expected[i],
                                     (int)((i8 *)out->storage->data_ptr)[i]);
                    break;
                default:
                    break;
            }
        }

        tensor_free(out);
        tensor_free(c);
        tensor_free(b);
        tensor_free(a);
    }
}

MU_TEST(test_tensor_addmm_errors) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 shape_c[] = {2, 2};
    Tensor *a = make_ones(FLOAT32, 2, shape_a);
    Tensor *b = make_ones(FLOAT32, 2, shape_b);
    Tensor *c = make_ones(FLOAT32, 2, shape_c);
    Tensor *out = (Tensor *)0x1;
    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_check(c != NULL);

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_addmm(NULL, a, b, c, 1.0, 1.0));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_addmm(&out, NULL, b, c, 1.0, 1.0));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_addmm(&out, a, NULL, c, 1.0, 1.0));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_addmm(&out, a, b, NULL, 1.0, 1.0));
    mu_check(out == NULL);

    i64 shape_bad_inner[] = {2, 2};
    Tensor *bad_inner = make_ones(FLOAT32, 2, shape_bad_inner);
    mu_check(bad_inner != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH,
                     tensor_addmm(&out, a, bad_inner, c, 1.0, 1.0));
    mu_check(out == NULL);
    tensor_free(bad_inner);

    i64 shape_bad_c[] = {2, 3};
    Tensor *bad_c = make_ones(FLOAT32, 2, shape_bad_c);
    mu_check(bad_c != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH,
                     tensor_addmm(&out, a, b, bad_c, 1.0, 1.0));
    mu_check(out == NULL);
    tensor_free(bad_c);

    i64 shape_1d[] = {3};
    Tensor *vec = make_ones(FLOAT32, 1, shape_1d);
    mu_check(vec != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH,
                     tensor_addmm(&out, a, b, vec, 1.0, 1.0));
    mu_check(out == NULL);
    tensor_free(vec);

    Tensor *int_b = make_filled(INT32, 2, shape_b, (i64[]){1, 2, 3, 4, 5, 6}, 6);
    mu_check(int_b != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH,
                     tensor_addmm(&out, a, int_b, c, 1.0, 1.0));
    mu_check(out == NULL);
    tensor_free(int_b);

    Tensor *int_c = make_filled(INT32, 2, shape_c, (i64[]){1, 2, 3, 4}, 4);
    mu_check(int_c != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH,
                     tensor_addmm(&out, a, b, int_c, 1.0, 1.0));
    mu_check(out == NULL);
    tensor_free(int_c);

    i64 sq_shape[] = {2, 2};
    Tensor *sq = make_ones(FLOAT32, 2, sq_shape);
    Tensor *t = make_transpose(sq, 0, 1);
    mu_check(sq != NULL);
    mu_check(t != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS,
                     tensor_addmm(&out, t, t, t, 1.0, 1.0));
    mu_check(out == NULL);
    Tensor *sq_b = make_ones(FLOAT32, 2, sq_shape);
    mu_check(sq_b != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS,
                     tensor_addmm(&out, sq, sq_b, t, 1.0, 1.0));
    mu_check(out == NULL);
    tensor_free(sq_b);
    tensor_free(t);
    tensor_free(sq);

    Tensor *bool_a = make_ones(BOOL, 2, sq_shape);
    Tensor *bool_b = make_ones(BOOL, 2, sq_shape);
    Tensor *bool_c = make_ones(BOOL, 2, sq_shape);
    mu_check(bool_a != NULL);
    mu_check(bool_b != NULL);
    mu_check(bool_c != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED,
                     tensor_addmm(&out, bool_a, bool_b, bool_c, 1.0, 1.0));
    mu_check(out == NULL);
    tensor_free(bool_c);
    tensor_free(bool_b);
    tensor_free(bool_a);

    i64 empty_c_shape[] = {0, 2};
    i64 empty_a_shape[] = {0, 3};
    Tensor *empty_a = make_ones(FLOAT32, 2, empty_a_shape);
    Tensor *empty_c = make_ones(FLOAT32, 2, empty_c_shape);
    mu_check(empty_a != NULL);
    mu_check(empty_c != NULL);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_addmm(&out, empty_a, b, empty_c, 1.0, 1.0));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(0, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    out = NULL;
    tensor_free(empty_c);
    tensor_free(empty_a);

    i64 zero_k_a[] = {2, 0};
    i64 zero_k_b[] = {0, 3};
    Tensor *za = make_tensor(FLOAT32, 2, zero_k_a);
    Tensor *zb = make_tensor(FLOAT32, 2, zero_k_b);
    Tensor *zc = make_filled(FLOAT32, 2, shape_bad_c, (i64[]){1, 2, 3, 4, 5, 6}, 6);
    mu_check(za != NULL);
    mu_check(zb != NULL);
    mu_check(zc != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_addmm(&out, za, zb, zc, 2.0, 5.0));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    for (i32 i = 0; i < 6; ++i) {
        mu_assert_double_eq((double)(2 * (i + 1)),
                            (double)((float *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(zc);
    tensor_free(zb);
    tensor_free(za);

    tensor_free(c);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_addmm_cuda) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 shape_c[] = {2, 2};
    i64 a_values[] = {1, 2, 3, 4, 5, 6};
    i64 b_values[] = {7, 8, 9, 10, 11, 12};
    i64 c_values[] = {1, 2, 3, 4};
    i64 expected[] = {60, 68, 145, 162};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT32};
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *a_cpu = make_filled(dtype, 2, shape_a, a_values, 6);
        Tensor *b_cpu = make_filled(dtype, 2, shape_b, b_values, 6);
        Tensor *c_cpu = make_filled(dtype, 2, shape_c, c_values, 4);
        mu_check(a_cpu != NULL);
        mu_check(b_cpu != NULL);
        mu_check(c_cpu != NULL);
        Tensor *a_gpu = NULL;
        Tensor *b_gpu = NULL;
        Tensor *c_gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&a_gpu, a_cpu, cuda));
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&b_gpu, b_cpu, cuda));
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&c_gpu, c_cpu, cuda));

        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_addmm(&out, a_gpu, b_gpu, c_gpu, 2.0, 1.0));
        mu_check(out != NULL);
        mu_assert_int_eq(CUDA, (int)out->device.type);
        mu_assert_int_eq((int)dtype, (int)out->dtype);
        mu_assert_int_eq(2, (int)out->shape[0]);
        mu_assert_int_eq(2, (int)out->shape[1]);
        mu_assert_int_eq(4, (int)out->numel);

        Tensor *back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
        for (i32 i = 0; i < 4; ++i) {
            switch (dtype) {
                case FLOAT32:
                    mu_check(fabsf(((float *)back->storage->data_ptr)[i] -
                                   (float)expected[i]) < 1e-4f);
                    break;
                case FLOAT16:
                    mu_check(fabsf(f16_to_float(((u16 *)back->storage->data_ptr)[i]) -
                                   (float)expected[i]) < 1e-2f);
                    break;
                case BFLOAT16:
                    mu_check(fabsf(bf16_to_float(((u16 *)back->storage->data_ptr)[i]) -
                                   (float)expected[i]) < 1e-2f);
                    break;
                case INT32:
                    mu_assert_int_eq((int)expected[i],
                                     (int)((i32 *)back->storage->data_ptr)[i]);
                    break;
                default:
                    break;
            }
        }

        tensor_free(back);
        tensor_free(out);
        tensor_free(c_gpu);
        tensor_free(b_gpu);
        tensor_free(a_gpu);
        tensor_free(c_cpu);
        tensor_free(b_cpu);
        tensor_free(a_cpu);
    }

    Tensor *cpu_a = make_ones(FLOAT32, 2, shape_a);
    Tensor *cpu_c = make_ones(FLOAT32, 2, shape_c);
    Tensor *gpu_b = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_create(&gpu_b, FLOAT32, 2, shape_b, CUDA));
    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH,
                     tensor_addmm(&out, cpu_a, gpu_b, cpu_c, 1.0, 1.0));
    mu_check(out == NULL);
    tensor_free(gpu_b);
    tensor_free(cpu_c);
    tensor_free(cpu_a);
}

MU_TEST(test_tensor_ops_scalar_and_empty) {
    Tensor *a = make_ones(FLOAT32, 0, NULL);
    Tensor *b = make_ones(FLOAT32, 0, NULL);
    Tensor *out = NULL;

    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_add(&out, a, b));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->ndim);
    mu_assert_int_eq(1, (int)out->numel);
    mu_assert_double_eq(2.0, (double)*(float *)out->storage->data_ptr);
    tensor_free(out);
    tensor_free(b);
    tensor_free(a);

    i64 empty_shape[] = {0, 3};
    a = make_ones(FLOAT32, 2, empty_shape);
    b = make_ones(FLOAT32, 2, empty_shape);
    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_sub(&out, a, b));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_invalid) {
    i64 shape[] = {2, 3};
    Tensor *a = make_ones(FLOAT32, 2, shape);
    Tensor *b = make_ones(FLOAT32, 2, shape);
    Tensor *out = (Tensor *)0x1;
    mu_check(a != NULL);
    mu_check(b != NULL);

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_add(NULL, a, b));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_add(&out, NULL, b));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_sub(&out, a, NULL));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_mul(&out, a, NULL));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_div(&out, NULL, b));
    mu_check(out == NULL);

    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_dtype_mismatch) {
    i64 shape[] = {4};
    Tensor *a = make_ones(FLOAT32, 1, shape);
    Tensor *b = make_ones(INT32, 1, shape);
    Tensor *out = (Tensor *)0x1;
    mu_check(a != NULL);
    mu_check(b != NULL);

    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH, tensor_add(&out, a, b));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH, tensor_sub(&out, a, b));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH, tensor_mul(&out, a, b));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH, tensor_div(&out, a, b));
    mu_check(out == NULL);

    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_shape_mismatch) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 shape_c[] = {6};
    Tensor *a = make_ones(FLOAT32, 2, shape_a);
    Tensor *b = make_ones(FLOAT32, 2, shape_b);
    Tensor *c = make_ones(FLOAT32, 1, shape_c);
    Tensor *out = (Tensor *)0x1;
    mu_check(a != NULL);
    mu_check(b != NULL);
    mu_check(c != NULL);

    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_add(&out, a, b));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_sub(&out, a, c));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_mul(&out, a, c));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_div(&out, a, c));
    mu_check(out == NULL);

    tensor_free(c);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_non_contiguous) {
    i64 shape[] = {2, 2};
    Tensor *a = make_ones(FLOAT32, 2, shape);
    Tensor *t = make_transpose(a, 0, 1);
    Tensor *out = (Tensor *)0x1;
    mu_check(a != NULL);
    mu_check(t != NULL);

    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_add(&out, t, t));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_sub(&out, a, t));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_mul(&out, t, a));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_div(&out, t, a));
    mu_check(out == NULL);

    tensor_free(t);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_input_not_modified) {
    i64 shape[] = {3};
    i64 a_values[] = {1, 2, 3};
    i64 b_values[] = {4, 5, 6};
    Tensor *a = make_filled(FLOAT32, 1, shape, a_values, 3);
    Tensor *b = make_filled(FLOAT32, 1, shape, b_values, 3);
    Tensor *out = NULL;
    mu_check(a != NULL);
    mu_check(b != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_add(&out, a, b));
    mu_check(out != NULL);

    float *ad = (float *)a->storage->data_ptr;
    float *bd = (float *)b->storage->data_ptr;
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_double_eq((double)a_values[i], (double)ad[i]);
        mu_assert_double_eq((double)b_values[i], (double)bd[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_binary_cpu_big_data) {
    const size_t n = (1u << 20) + 3;
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8, BOOL};
    bool report_perf = report_big_binary_perf_enabled();
    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        double elapsed = 0.0;
        run_big_binary_case(CPU, dtypes[d], n, &elapsed);
        mu_check(elapsed > 0.0);
        mu_check(elapsed < 10.0);
        if (report_perf) report_big_binary_perf(CPU, dtypes[d], n, elapsed);
    }
}

MU_TEST(test_tensor_binary_cuda_big_data) {
    const size_t n = (1u << 20) + 3;
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8, BOOL};
    bool report_perf = report_big_binary_perf_enabled();
    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        double elapsed = 0.0;
        run_big_binary_case(CUDA, dtypes[d], n, &elapsed);
        mu_check(elapsed > 0.0);
        mu_check(elapsed < 10.0);
        if (report_perf) report_big_binary_perf(CUDA, dtypes[d], n, elapsed);
    }
}

MU_TEST(test_tensor_ops_device_mismatch) {
    i64 shape[] = {4};
    Tensor *cpu = NULL;
    Tensor *gpu = NULL;
    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_OK, tensor_create(&cpu, FLOAT32, 1, shape, CPU));
    mu_assert_int_eq(TENSOR_OK, tensor_create(&gpu, FLOAT32, 1, shape, CUDA));

    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH, tensor_add(&out, cpu, gpu));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH, tensor_sub(&out, gpu, cpu));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH, tensor_mul(&out, cpu, gpu));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH, tensor_div(&out, gpu, cpu));
    mu_check(out == NULL);

    tensor_free(gpu);
    tensor_free(cpu);
}

MU_TEST(test_tensor_unary_float32_cpu_and_cuda) {
    i64 shape[] = {8};
    float values[] = {0.25f, 1.0f, 2.0f, 4.0f, 9.0f, 0.5f, 1.5f, 3.0f};
    Tensor *cpu = make_tensor(FLOAT32, 1, shape);
    mu_check(cpu != NULL);
    memcpy(cpu->storage->data_ptr, values, sizeof(values));
    Tensor *gpu = NULL;
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

    static const UnaryOpFn ops[] = {tensor_neg, tensor_exp, tensor_sqrt, tensor_sin, tensor_cos};
    static const TensorOpKind kinds[] = {
        TENSOR_OP_NEG, TENSOR_OP_EXP, TENSOR_OP_SQRT, TENSOR_OP_SIN, TENSOR_OP_COS
    };

    for (int k = 0; k < 5; ++k) {
        Tensor *cpu_out = NULL;
        Tensor *gpu_out = NULL;
        mu_assert_int_eq(TENSOR_OK, ops[k](&cpu_out, cpu));
        mu_assert_int_eq(TENSOR_OK, ops[k](&gpu_out, gpu));
        mu_check(cpu_out != NULL);
        mu_check(gpu_out != NULL);
        mu_check(cpu_out->device.type == CPU);
        mu_check(gpu_out->device.type == CUDA);
        mu_assert_int_eq(FLOAT32, (int)gpu_out->dtype);
        mu_assert_int_eq(8, (int)gpu_out->numel);

        Tensor *gpu_back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu_back, gpu_out, cpu_device));
        float *cpu_data = (float *)cpu_out->storage->data_ptr;
        float *gpu_data = (float *)gpu_back->storage->data_ptr;
        for (i32 i = 0; i < 8; ++i) {
            float expected = scalar_unary_float_op(values[i], kinds[k]);
            mu_check(fabsf(cpu_data[i] - expected) < 1e-5f);
            mu_check(fabsf(gpu_data[i] - expected) < 1e-4f);
            mu_check(fabsf(gpu_data[i] - cpu_data[i]) < 1e-4f);
        }

        tensor_free(gpu_back);
        tensor_free(gpu_out);
        tensor_free(cpu_out);
    }

    float host[8] = {0};
    mu_assert_int_eq(cudaSuccess,
                     cudaMemcpy(host, gpu->storage->data_ptr, sizeof(host), cudaMemcpyDeviceToHost));
    mu_check(memcmp(host, values, sizeof(values)) == 0);
    mu_check(memcmp(cpu->storage->data_ptr, values, sizeof(values)) == 0);

    tensor_free(gpu);
    tensor_free(cpu);
}

MU_TEST(test_tensor_unary_neg_dtypes_cpu_and_cuda) {
    i64 shape[] = {5};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8, BOOL};
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        Tensor *cpu = make_unary_neg_input(dtypes[d], shape);
        mu_check(cpu != NULL);
        Tensor *gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

        Tensor *cpu_out = NULL;
        Tensor *gpu_out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_neg(&cpu_out, cpu));
        mu_assert_int_eq(TENSOR_OK, tensor_neg(&gpu_out, gpu));
        mu_check(gpu_out != NULL);
        mu_assert_int_eq(CUDA, (int)gpu_out->device.type);
        mu_assert_int_eq((int)dtypes[d], (int)gpu_out->dtype);
        mu_assert_int_eq(5, (int)gpu_out->numel);

        Tensor *gpu_back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu_back, gpu_out, cpu_device));
        mu_check(memcmp(gpu_back->storage->data_ptr, cpu_out->storage->data_ptr,
                        cpu_out->storage->bytes) == 0);

        tensor_free(gpu_back);
        tensor_free(gpu_out);
        tensor_free(cpu_out);
        tensor_free(gpu);
        tensor_free(cpu);
    }
}

MU_TEST(test_tensor_unary_float16_bf16_cuda) {
    i64 shape[] = {4};
    DType dtypes[] = {FLOAT16, BFLOAT16};
    float values[] = {0.25f, 1.0f, 2.25f, 4.0f};
    static const UnaryOpFn ops[] = {tensor_neg, tensor_exp, tensor_sqrt, tensor_sin, tensor_cos};
    static const TensorOpKind kinds[] = {
        TENSOR_OP_NEG, TENSOR_OP_EXP, TENSOR_OP_SQRT, TENSOR_OP_SIN, TENSOR_OP_COS
    };
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        Tensor *cpu = make_tensor(dtypes[d], 1, shape);
        mu_check(cpu != NULL);
        for (size_t i = 0; i < 4; ++i) {
            if (dtypes[d] == FLOAT16) {
                ((u16 *)cpu->storage->data_ptr)[i] = float_to_f16(values[i]);
            } else {
                ((u16 *)cpu->storage->data_ptr)[i] = float_to_bf16(values[i]);
            }
        }
        Tensor *gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

        for (int k = 0; k < 5; ++k) {
            Tensor *gpu_out = NULL;
            mu_assert_int_eq(TENSOR_OK, ops[k](&gpu_out, gpu));
            mu_check(gpu_out != NULL);
            mu_assert_int_eq(CUDA, (int)gpu_out->device.type);
            mu_assert_int_eq((int)dtypes[d], (int)gpu_out->dtype);

            Tensor *gpu_back = NULL;
            mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu_back, gpu_out, cpu_device));
            for (size_t i = 0; i < 4; ++i) {
                u16 raw = ((u16 *)gpu_back->storage->data_ptr)[i];
                float actual = dtypes[d] == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
                float expected = scalar_unary_float_op(values[i], kinds[k]);
                float tol = dtypes[d] == FLOAT16 ? 0.01f : 0.05f;
                mu_check(fabsf(actual - expected) <= tol + 0.01f * fabsf(expected));
            }
            tensor_free(gpu_back);
            tensor_free(gpu_out);
        }

        tensor_free(gpu);
        tensor_free(cpu);
    }
}

MU_TEST(test_tensor_unary_cuda_edge_cases) {
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};
    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_neg(NULL, NULL));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_neg(&out, NULL));
    mu_check(out == NULL);

    i64 int_shape[] = {3};
    Tensor *int_cpu = make_filled(INT32, 1, int_shape, (i64[]){1, 2, 3}, 3);
    mu_check(int_cpu != NULL);
    Tensor *int_gpu = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&int_gpu, int_cpu, cuda));
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_exp(&out, int_gpu));
    mu_check(out == NULL);
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_sqrt(&out, int_gpu));
    mu_check(out == NULL);

    i64 sq_shape[] = {2, 2};
    Tensor *sq_cpu = make_ones(FLOAT32, 2, sq_shape);
    Tensor *sq_gpu = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&sq_gpu, sq_cpu, cuda));
    Tensor *sq_view = make_transpose(sq_gpu, 0, 1);
    mu_check(sq_view != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_neg(&out, sq_view));
    mu_check(out == NULL);
    tensor_free(sq_view);
    tensor_free(sq_gpu);
    tensor_free(sq_cpu);

    i64 empty_shape[] = {0, 3};
    Tensor *empty_cpu = make_tensor(FLOAT32, 2, empty_shape);
    Tensor *empty_gpu = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&empty_gpu, empty_cpu, cuda));
    Tensor *empty_out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_neg(&empty_out, empty_gpu));
    mu_check(empty_out != NULL);
    mu_assert_int_eq(CUDA, (int)empty_out->device.type);
    mu_assert_int_eq(0, (int)empty_out->numel);
    tensor_free(empty_out);
    tensor_free(empty_gpu);
    tensor_free(empty_cpu);

    Tensor *scalar_cpu = make_ones(FLOAT32, 0, NULL);
    mu_check(scalar_cpu != NULL);
    float val = 9.0f;
    mu_assert_int_eq(TENSOR_OK, tensor_set_ptr(scalar_cpu, NULL, &val));
    Tensor *scalar_gpu = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&scalar_gpu, scalar_cpu, cuda));
    Tensor *scalar_out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_sqrt(&scalar_out, scalar_gpu));
    Tensor *scalar_back = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&scalar_back, scalar_out, cpu_device));
    mu_assert_double_eq(3.0, (double)*(float *)scalar_back->storage->data_ptr);
    tensor_free(scalar_back);
    tensor_free(scalar_out);
    tensor_free(scalar_gpu);
    tensor_free(scalar_cpu);

    tensor_free(int_gpu);
    tensor_free(int_cpu);
}

MU_TEST(test_tensor_relu) {
    i64 shape[] = {2, 2};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    Tensor *a = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_create_from_data(&a, FLOAT32, 2, shape, values, CPU));
    mu_check(a != NULL);

    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_OK, tensor_relu(&out, a, false));
    mu_check(out != NULL);
    mu_check(out != a);
    mu_assert_int_eq(CPU, (int)out->device.type);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(4, (int)out->numel);
    const float *data = (const float *)out->storage->data_ptr;
    mu_assert_double_eq(0.0, data[0]);
    mu_assert_double_eq(0.0, data[1]);
    mu_assert_double_eq(3.5, data[2]);
    mu_assert_double_eq(0.0, data[3]);

    const float *in = (const float *)a->storage->data_ptr;
    for (size_t i = 0; i < 4; ++i) mu_assert_double_eq((double)values[i], (double)in[i]);

    tensor_free(out);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_relu(&out, a, true));
    mu_check(out == a);
    data = (const float *)out->storage->data_ptr;
    mu_assert_double_eq(0.0, data[0]);
    mu_assert_double_eq(0.0, data[1]);
    mu_assert_double_eq(3.5, data[2]);
    mu_assert_double_eq(0.0, data[3]);
    tensor_free(out);
}

MU_TEST(test_tensor_relu_dtypes) {
    i64 shape[] = {4};
    DType dtypes[] = {FLOAT16, BFLOAT16};
    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        float dtype_values[] = {-2.0f, 0.0f, 4.0f, -1.0f};
        Tensor *a = make_filled(dtypes[d], 1, shape, (i64[]){-2, 0, 4, -1}, 4);
        mu_check(a != NULL);
        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_relu(&out, a, false));
        mu_check(out != NULL);
        mu_assert_int_eq((int)dtypes[d], (int)out->dtype);
        for (i32 i = 0; i < 4; ++i) {
            u16 raw = ((u16 *)out->storage->data_ptr)[i];
            float actual = dtypes[d] == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
            float expected = dtype_values[i] > 0.0f ? dtype_values[i] : 0.0f;
            mu_check(fabsf(actual - expected) <= 0.05f);
        }
        tensor_free(out);
        tensor_free(a);
    }

    i64 ivalues[] = {-2, 0, 4, -1};
    Tensor *ai = make_filled(INT32, 1, shape, ivalues, 4);
    mu_check(ai != NULL);
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_relu(&out, ai, false));
    mu_check(out != NULL);
    mu_assert_int_eq(4, (int)((i32 *)out->storage->data_ptr)[2]);
    mu_assert_int_eq(0, (int)((i32 *)out->storage->data_ptr)[0]);
    tensor_free(out);
    tensor_free(ai);
}

MU_TEST(test_tensor_relu_errors) {
    i64 shape[] = {2, 2};
    Tensor *a = make_ones(FLOAT32, 2, shape);
    mu_check(a != NULL);
    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_relu(NULL, a, false));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_relu(&out, NULL, false));
    mu_check(out == NULL);

    i64 bool_shape[] = {3};
    Tensor *b = make_ones(BOOL, 1, bool_shape);
    mu_check(b != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_relu(&out, b, false));
    mu_check(out == NULL);
    tensor_free(b);

    Tensor *t = make_transpose(a, 0, 1);
    mu_check(t != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_relu(&out, t, false));
    mu_check(out == NULL);
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_relu(&t, t, true));
    tensor_free(t);
    tensor_free(a);

    i64 empty_shape[] = {2, 0, 2};
    Tensor *empty = make_tensor(FLOAT32, 3, empty_shape);
    mu_check(empty != NULL);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_relu(&out, empty, false));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_relu(&out, empty, true));
    mu_check(out == empty);
    tensor_free(out);
}

MU_TEST(test_tensor_relu_cuda) {
    i64 shape[] = {2, 2};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16};
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *cpu = NULL;
        if (dtype == FLOAT32) {
            mu_assert_int_eq(TENSOR_OK, tensor_create_from_data(&cpu, FLOAT32, 2, shape, values, CPU));
        } else {
            cpu = make_filled(dtype, 2, shape, (i64[]){-2, 0, 4, -1}, 4);
        }
        mu_check(cpu != NULL);
        Tensor *gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_relu(&out, gpu, false));
        mu_check(out != NULL);
        mu_assert_int_eq(CUDA, (int)out->device.type);
        mu_assert_int_eq((int)dtype, (int)out->dtype);

        Tensor *back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
        float dtype_values[] = {-2.0f, 0.0f, 4.0f, -1.0f};
        for (i32 i = 0; i < 4; ++i) {
            float actual;
            if (dtype == FLOAT32) {
                actual = ((float *)back->storage->data_ptr)[i];
            } else {
                u16 raw = ((u16 *)back->storage->data_ptr)[i];
                actual = dtype == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
            }
            float expected = dtype == FLOAT32
                ? (values[i] > 0.0f ? values[i] : 0.0f)
                : (dtype_values[i] > 0.0f ? dtype_values[i] : 0.0f);
            mu_check(fabsf(actual - expected) <= 0.05f);
        }
        tensor_free(back);
        tensor_free(out);
        out = NULL;

        mu_assert_int_eq(TENSOR_OK, tensor_relu(&out, gpu, true));
        mu_check(out == gpu);
        back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, gpu, cpu_device));
        if (dtype == FLOAT32) {
            float *data = (float *)back->storage->data_ptr;
            mu_assert_double_eq(0.0, data[0]);
            mu_assert_double_eq(0.0, data[1]);
            mu_assert_double_eq(3.5, data[2]);
            mu_assert_double_eq(0.0, data[3]);
        }
        tensor_free(back);
        tensor_free(out);
        tensor_free(cpu);
    }
}

MU_TEST(test_tensor_leaky_relu) {
    i64 shape[] = {2, 2};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    Tensor *a = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_create_from_data(&a, FLOAT32, 2, shape, values, CPU));
    mu_check(a != NULL);

    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_OK, tensor_leaky_relu(&out, a, 0.1f, false));
    mu_check(out != NULL);
    mu_check(out != a);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(4, (int)out->numel);
    const float *data = (const float *)out->storage->data_ptr;
    mu_check(fabsf(data[0] - (-0.2f)) < 1e-6f);
    mu_check(fabsf(data[1] - 0.0f) < 1e-6f);
    mu_check(fabsf(data[2] - 3.5f) < 1e-6f);
    mu_check(fabsf(data[3] - (-0.05f)) < 1e-6f);

    const float *in = (const float *)a->storage->data_ptr;
    for (size_t i = 0; i < 4; ++i) mu_assert_double_eq((double)values[i], (double)in[i]);

    tensor_free(out);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_leaky_relu(&out, a, 0.1f, true));
    mu_check(out == a);
    data = (const float *)out->storage->data_ptr;
    mu_check(fabsf(data[0] - (-0.2f)) < 1e-6f);
    mu_check(fabsf(data[3] - (-0.05f)) < 1e-6f);
    tensor_free(out);
}

MU_TEST(test_tensor_leaky_relu_dtypes) {
    i64 shape[] = {4};
    DType dtypes[] = {FLOAT16, BFLOAT16};
    float dtype_values[] = {-2.0f, 0.0f, 4.0f, -1.0f};
    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        Tensor *a = make_filled(dtypes[d], 1, shape, (i64[]){-2, 0, 4, -1}, 4);
        mu_check(a != NULL);
        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_leaky_relu(&out, a, 0.5f, false));
        mu_check(out != NULL);
        mu_assert_int_eq((int)dtypes[d], (int)out->dtype);
        for (i32 i = 0; i < 4; ++i) {
            u16 raw = ((u16 *)out->storage->data_ptr)[i];
            float actual = dtypes[d] == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
            float expected = dtype_values[i] > 0.0f ? dtype_values[i] : dtype_values[i] * 0.5f;
            mu_check(fabsf(actual - expected) <= 0.05f);
        }
        tensor_free(out);
        tensor_free(a);
    }
}

MU_TEST(test_tensor_leaky_relu_errors) {
    i64 shape[] = {2, 2};
    Tensor *a = make_ones(FLOAT32, 2, shape);
    mu_check(a != NULL);
    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_leaky_relu(NULL, a, 0.1f, false));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_leaky_relu(&out, NULL, 0.1f, false));
    mu_check(out == NULL);

    i64 int_shape[] = {3};
    Tensor *i = make_filled(INT32, 1, int_shape, (i64[]){-1, 0, 1}, 3);
    mu_check(i != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_leaky_relu(&out, i, 0.1f, false));
    mu_check(out == NULL);
    tensor_free(i);

    Tensor *t = make_transpose(a, 0, 1);
    mu_check(t != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_leaky_relu(&out, t, 0.1f, false));
    mu_check(out == NULL);
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_leaky_relu(&t, t, 0.1f, true));
    tensor_free(t);
    tensor_free(a);

    i64 empty_shape[] = {2, 0, 2};
    Tensor *empty = make_tensor(FLOAT32, 3, empty_shape);
    mu_check(empty != NULL);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_leaky_relu(&out, empty, 0.1f, false));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_leaky_relu(&out, empty, 0.1f, true));
    mu_check(out == empty);
    tensor_free(out);
}

MU_TEST(test_tensor_leaky_relu_cuda) {
    i64 shape[] = {2, 2};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16};
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *cpu = NULL;
        if (dtype == FLOAT32) {
            mu_assert_int_eq(TENSOR_OK, tensor_create_from_data(&cpu, FLOAT32, 2, shape, values, CPU));
        } else {
            cpu = make_filled(dtype, 2, shape, (i64[]){-2, 0, 4, -1}, 4);
        }
        mu_check(cpu != NULL);
        Tensor *gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_leaky_relu(&out, gpu, 0.5f, false));
        mu_check(out != NULL);
        mu_assert_int_eq(CUDA, (int)out->device.type);
        mu_assert_int_eq((int)dtype, (int)out->dtype);

        Tensor *back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
        float dtype_values[] = {-2.0f, 0.0f, 4.0f, -1.0f};
        for (i32 i = 0; i < 4; ++i) {
            float actual;
            if (dtype == FLOAT32) {
                actual = ((float *)back->storage->data_ptr)[i];
            } else {
                u16 raw = ((u16 *)back->storage->data_ptr)[i];
                actual = dtype == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
            }
            float input_value = dtype == FLOAT32 ? values[i] : dtype_values[i];
            float expected = input_value > 0.0f ? input_value : input_value * 0.5f;
            mu_check(fabsf(actual - expected) <= 0.05f);
        }
        tensor_free(back);
        tensor_free(out);
        out = NULL;

        mu_assert_int_eq(TENSOR_OK, tensor_leaky_relu(&out, gpu, 0.5f, true));
        mu_check(out == gpu);
        tensor_free(out);
        tensor_free(cpu);
    }
}

MU_TEST(test_tensor_layer_norm) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    i64 norm_shape[] = {3};
    Tensor *a = make_filled(FLOAT32, 2, shape, values, 6);
    mu_check(a != NULL);

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_layer_norm(&out, a, 1, norm_shape, NULL, NULL, 1e-5f));
    mu_check(out != NULL);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);

    float inv_std = 1.0f / sqrtf(2.0f / 3.0f + 1e-5f);
    float expected[] = {-inv_std, 0.0f, inv_std, -inv_std, 0.0f, inv_std};
    float *data = (float *)out->storage->data_ptr;
    for (i32 i = 0; i < 6; ++i) {
        mu_check(fabsf(data[i] - expected[i]) < 1e-5f);
    }

    float *in = (float *)a->storage->data_ptr;
    for (i32 i = 0; i < 6; ++i) mu_assert_double_eq((double)values[i], (double)in[i]);

    tensor_free(out);
    out = NULL;

    i64 w_values[] = {1, 2, 3};
    i64 b_values[] = {0, 1, 2};
    Tensor *w = make_filled(FLOAT32, 1, norm_shape, w_values, 3);
    Tensor *b = make_filled(FLOAT32, 1, norm_shape, b_values, 3);
    mu_check(w != NULL);
    mu_check(b != NULL);
    mu_assert_int_eq(TENSOR_OK,
                     tensor_layer_norm(&out, a, 1, norm_shape, w, b, 1e-5f));
    mu_check(out != NULL);
    data = (float *)out->storage->data_ptr;
    float expected_affine[] = {
        -inv_std + 0.0f, 0.0f * 2.0f + 1.0f, inv_std * 3.0f + 2.0f,
        -inv_std + 0.0f, 0.0f * 2.0f + 1.0f, inv_std * 3.0f + 2.0f,
    };
    for (i32 i = 0; i < 6; ++i) {
        mu_check(fabsf(data[i] - expected_affine[i]) < 1e-5f);
    }
    tensor_free(out);
    tensor_free(b);
    tensor_free(w);
    tensor_free(a);
}

MU_TEST(test_tensor_layer_norm_multidim) {
    i64 shape[] = {2, 2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    i64 norm_shape[] = {2, 3};
    Tensor *a = make_filled(FLOAT32, 3, shape, values, 12);
    mu_check(a != NULL);

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_layer_norm(&out, a, 2, norm_shape, NULL, NULL, 1e-5f));
    mu_check(out != NULL);
    mu_assert_int_eq(12, (int)out->numel);

    float *data = (float *)out->storage->data_ptr;
    for (i32 g = 0; g < 2; ++g) {
        float mean = 0.0f;
        for (i32 i = 0; i < 6; ++i) mean += (float)values[g * 6 + i];
        mean /= 6.0f;
        float var = 0.0f;
        for (i32 i = 0; i < 6; ++i) {
            float d = (float)values[g * 6 + i] - mean;
            var += d * d;
        }
        var /= 6.0f;
        float inv_std = 1.0f / sqrtf(var + 1e-5f);
        for (i32 i = 0; i < 6; ++i) {
            float expected = ((float)values[g * 6 + i] - mean) * inv_std;
            mu_check(fabsf(data[g * 6 + i] - expected) < 1e-5f);
        }
    }

    tensor_free(out);
    tensor_free(a);
}

MU_TEST(test_tensor_layer_norm_dtypes) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    i64 norm_shape[] = {3};
    DType dtypes[] = {FLOAT16, BFLOAT16};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *a = make_filled(dtype, 2, shape, values, 6);
        mu_check(a != NULL);
        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_layer_norm(&out, a, 1, norm_shape, NULL, NULL, 1e-5f));
        mu_check(out != NULL);
        mu_assert_int_eq((int)dtype, (int)out->dtype);

        float inv_std = 1.0f / sqrtf(2.0f / 3.0f + 1e-5f);
        float expected[] = {-inv_std, 0.0f, inv_std, -inv_std, 0.0f, inv_std};
        for (i32 i = 0; i < 6; ++i) {
            u16 raw = ((u16 *)out->storage->data_ptr)[i];
            float actual = dtype == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
            mu_check(fabsf(actual - expected[i]) <= 0.05f);
        }
        tensor_free(out);
        tensor_free(a);
    }
}

MU_TEST(test_tensor_layer_norm_errors) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    i64 norm_shape[] = {3};
    Tensor *a = make_filled(FLOAT32, 2, shape, values, 6);
    mu_check(a != NULL);
    Tensor *out = (Tensor *)0x1;

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_layer_norm(NULL, a, 1, norm_shape, NULL, NULL, 1e-5f));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_layer_norm(&out, NULL, 1, norm_shape, NULL, NULL, 1e-5f));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_layer_norm(&out, a, 0, norm_shape, NULL, NULL, 1e-5f));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_layer_norm(&out, a, 3, norm_shape, NULL, NULL, 1e-5f));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    i64 bad_shape[] = {4};
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_layer_norm(&out, a, 1, bad_shape, NULL, NULL, 1e-5f));
    mu_check(out == NULL);

    i64 two_shape[] = {2};
    Tensor *bad_weight = make_filled(FLOAT32, 1, two_shape, (i64[]){1, 2}, 2);
    mu_check(bad_weight != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH,
                     tensor_layer_norm(&out, a, 1, norm_shape, bad_weight, NULL, 1e-5f));
    mu_check(out == NULL);
    tensor_free(bad_weight);

    Tensor *half_weight = make_filled(FLOAT16, 1, norm_shape, values, 3);
    mu_check(half_weight != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH,
                     tensor_layer_norm(&out, a, 1, norm_shape, half_weight, NULL, 1e-5f));
    mu_check(out == NULL);
    tensor_free(half_weight);

    i64 int_shape[] = {3};
    Tensor *int_a = make_filled(INT32, 1, int_shape, values, 3);
    mu_check(int_a != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED,
                     tensor_layer_norm(&out, int_a, 1, norm_shape, NULL, NULL, 1e-5f));
    mu_check(out == NULL);
    tensor_free(int_a);

    i64 sq_shape[] = {2, 2};
    i64 ns2[] = {2};
    Tensor *sq = make_ones(FLOAT32, 2, sq_shape);
    Tensor *t = make_transpose(sq, 0, 1);
    mu_check(sq != NULL);
    mu_check(t != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS,
                     tensor_layer_norm(&out, t, 1, ns2, NULL, NULL, 1e-5f));
    mu_check(out == NULL);
    tensor_free(t);
    tensor_free(sq);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = make_tensor(FLOAT32, 2, empty_shape);
    mu_check(empty != NULL);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_layer_norm(&out, empty, 1, norm_shape, NULL, NULL, 1e-5f));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    tensor_free(empty);
    tensor_free(a);
}

MU_TEST(test_tensor_layer_norm_cuda) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    i64 norm_shape[] = {3};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16};
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *cpu = make_filled(dtype, 2, shape, values, 6);
        mu_check(cpu != NULL);
        Tensor *gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_layer_norm(&out, gpu, 1, norm_shape, NULL, NULL, 1e-5f));
        mu_check(out != NULL);
        mu_assert_int_eq(CUDA, (int)out->device.type);
        mu_assert_int_eq((int)dtype, (int)out->dtype);

        Tensor *back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
        float inv_std = 1.0f / sqrtf(2.0f / 3.0f + 1e-5f);
        float expected[] = {-inv_std, 0.0f, inv_std, -inv_std, 0.0f, inv_std};
        for (i32 i = 0; i < 6; ++i) {
            float actual;
            if (dtype == FLOAT32) {
                actual = ((float *)back->storage->data_ptr)[i];
            } else {
                u16 raw = ((u16 *)back->storage->data_ptr)[i];
                actual = dtype == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
            }
            float tol = dtype == FLOAT32 ? 1e-5f : (dtype == FLOAT16 ? 0.05f : 0.1f);
            mu_check(fabsf(actual - expected[i]) <= tol);
        }
        tensor_free(back);
        tensor_free(out);
        tensor_free(gpu);
        tensor_free(cpu);
    }

    i64 w_values[] = {1, 2, 3};
    i64 b_values[] = {0, 1, 2};
    Tensor *a_cpu = make_filled(FLOAT32, 2, shape, values, 6);
    Tensor *w_cpu = make_filled(FLOAT32, 1, norm_shape, w_values, 3);
    Tensor *b_cpu = make_filled(FLOAT32, 1, norm_shape, b_values, 3);
    mu_check(a_cpu != NULL && w_cpu != NULL && b_cpu != NULL);
    Tensor *a_gpu = NULL;
    Tensor *w_gpu = NULL;
    Tensor *b_gpu = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&a_gpu, a_cpu, cuda));
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&w_gpu, w_cpu, cuda));
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&b_gpu, b_cpu, cuda));

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_layer_norm(&out, a_gpu, 1, norm_shape, w_gpu, b_gpu, 1e-5f));
    mu_check(out != NULL);
    Tensor *back = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
    float inv_std = 1.0f / sqrtf(2.0f / 3.0f + 1e-5f);
    float expected_affine[] = {
        -inv_std, 1.0f, inv_std * 3.0f + 2.0f,
        -inv_std, 1.0f, inv_std * 3.0f + 2.0f,
    };
    for (i32 i = 0; i < 6; ++i) {
        mu_check(fabsf(((float *)back->storage->data_ptr)[i] - expected_affine[i]) < 1e-5f);
    }
    tensor_free(back);
    tensor_free(out);

    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH,
                     tensor_layer_norm(&out, a_gpu, 1, norm_shape, w_cpu, NULL, 1e-5f));
    mu_check(out == NULL);

    tensor_free(b_gpu);
    tensor_free(w_gpu);
    tensor_free(a_gpu);
    tensor_free(b_cpu);
    tensor_free(w_cpu);
    tensor_free(a_cpu);
}

MU_TEST(test_tensor_rsm_norm) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    i64 norm_shape[] = {3};
    Tensor *a = make_filled(FLOAT32, 2, shape, values, 6);
    mu_check(a != NULL);

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_rsm_norm(&out, a, 1, norm_shape, NULL, 1e-5f));
    mu_check(out != NULL);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);

    float inv0 = 1.0f / sqrtf(14.0f / 3.0f + 1e-5f);
    float inv1 = 1.0f / sqrtf(77.0f / 3.0f + 1e-5f);
    float expected[] = {1.0f * inv0, 2.0f * inv0, 3.0f * inv0,
                        4.0f * inv1, 5.0f * inv1, 6.0f * inv1};
    float *data = (float *)out->storage->data_ptr;
    for (i32 i = 0; i < 6; ++i) {
        mu_check(fabsf(data[i] - expected[i]) < 1e-5f);
    }

    float *in = (float *)a->storage->data_ptr;
    for (i32 i = 0; i < 6; ++i) mu_assert_double_eq((double)values[i], (double)in[i]);

    tensor_free(out);
    out = NULL;

    i64 w_values[] = {1, 2, 3};
    Tensor *w = make_filled(FLOAT32, 1, norm_shape, w_values, 3);
    mu_check(w != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_rsm_norm(&out, a, 1, norm_shape, w, 1e-5f));
    mu_check(out != NULL);
    data = (float *)out->storage->data_ptr;
    for (i32 i = 0; i < 6; ++i) {
        float wi = (float)(i % 3 + 1);
        mu_check(fabsf(data[i] - expected[i] * wi) < 1e-5f);
    }
    tensor_free(out);
    tensor_free(w);
    tensor_free(a);
}

MU_TEST(test_tensor_rsm_norm_multidim) {
    i64 shape[] = {2, 2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    i64 norm_shape[] = {2, 3};
    Tensor *a = make_filled(FLOAT32, 3, shape, values, 12);
    mu_check(a != NULL);

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_rsm_norm(&out, a, 2, norm_shape, NULL, 1e-5f));
    mu_check(out != NULL);
    mu_assert_int_eq(12, (int)out->numel);

    float *data = (float *)out->storage->data_ptr;
    for (i32 g = 0; g < 2; ++g) {
        float sum_sq = 0.0f;
        for (i32 i = 0; i < 6; ++i) {
            float v = (float)values[g * 6 + i];
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sum_sq / 6.0f + 1e-5f);
        for (i32 i = 0; i < 6; ++i) {
            float expected = (float)values[g * 6 + i] * inv_rms;
            mu_check(fabsf(data[g * 6 + i] - expected) < 1e-5f);
        }
    }

    tensor_free(out);
    tensor_free(a);
}

MU_TEST(test_tensor_rsm_norm_dtypes) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    i64 norm_shape[] = {3};
    DType dtypes[] = {FLOAT16, BFLOAT16};
    float inv0 = 1.0f / sqrtf(14.0f / 3.0f + 1e-5f);
    float inv1 = 1.0f / sqrtf(77.0f / 3.0f + 1e-5f);
    float expected[] = {1.0f * inv0, 2.0f * inv0, 3.0f * inv0,
                        4.0f * inv1, 5.0f * inv1, 6.0f * inv1};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *a = make_filled(dtype, 2, shape, values, 6);
        mu_check(a != NULL);
        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_rsm_norm(&out, a, 1, norm_shape, NULL, 1e-5f));
        mu_check(out != NULL);
        mu_assert_int_eq((int)dtype, (int)out->dtype);

        for (i32 i = 0; i < 6; ++i) {
            u16 raw = ((u16 *)out->storage->data_ptr)[i];
            float actual = dtype == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
            float tol = dtype == FLOAT16 ? 0.05f : 0.15f;
            mu_check(fabsf(actual - expected[i]) <= tol);
        }
        tensor_free(out);
        tensor_free(a);
    }
}

MU_TEST(test_tensor_rsm_norm_errors) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    i64 norm_shape[] = {3};
    Tensor *a = make_filled(FLOAT32, 2, shape, values, 6);
    mu_check(a != NULL);
    Tensor *out = (Tensor *)0x1;

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_rsm_norm(NULL, a, 1, norm_shape, NULL, 1e-5f));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_rsm_norm(&out, NULL, 1, norm_shape, NULL, 1e-5f));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_rsm_norm(&out, a, 0, norm_shape, NULL, 1e-5f));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_rsm_norm(&out, a, 3, norm_shape, NULL, 1e-5f));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    i64 bad_shape[] = {4};
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_rsm_norm(&out, a, 1, bad_shape, NULL, 1e-5f));
    mu_check(out == NULL);

    i64 two_shape[] = {2};
    Tensor *bad_weight = make_filled(FLOAT32, 1, two_shape, (i64[]){1, 2}, 2);
    mu_check(bad_weight != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH,
                     tensor_rsm_norm(&out, a, 1, norm_shape, bad_weight, 1e-5f));
    mu_check(out == NULL);
    tensor_free(bad_weight);

    Tensor *half_weight = make_filled(FLOAT16, 1, norm_shape, values, 3);
    mu_check(half_weight != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH,
                     tensor_rsm_norm(&out, a, 1, norm_shape, half_weight, 1e-5f));
    mu_check(out == NULL);
    tensor_free(half_weight);

    i64 int_shape[] = {3};
    Tensor *int_a = make_filled(INT32, 1, int_shape, values, 3);
    mu_check(int_a != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED,
                     tensor_rsm_norm(&out, int_a, 1, norm_shape, NULL, 1e-5f));
    mu_check(out == NULL);
    tensor_free(int_a);

    i64 sq_shape[] = {2, 2};
    i64 ns2[] = {2};
    Tensor *sq = make_ones(FLOAT32, 2, sq_shape);
    Tensor *t = make_transpose(sq, 0, 1);
    mu_check(sq != NULL);
    mu_check(t != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS,
                     tensor_rsm_norm(&out, t, 1, ns2, NULL, 1e-5f));
    mu_check(out == NULL);
    tensor_free(t);
    tensor_free(sq);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = make_tensor(FLOAT32, 2, empty_shape);
    mu_check(empty != NULL);
    out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_rsm_norm(&out, empty, 1, norm_shape, NULL, 1e-5f));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    tensor_free(empty);
    tensor_free(a);
}

MU_TEST(test_tensor_rsm_norm_cuda) {
    i64 shape[] = {2, 3};
    i64 values[] = {1, 2, 3, 4, 5, 6};
    i64 norm_shape[] = {3};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16};
    Device cuda = {CUDA, 0};
    Device cpu_device = {CPU, 0};
    float inv0 = 1.0f / sqrtf(14.0f / 3.0f + 1e-5f);
    float inv1 = 1.0f / sqrtf(77.0f / 3.0f + 1e-5f);
    float expected[] = {1.0f * inv0, 2.0f * inv0, 3.0f * inv0,
                        4.0f * inv1, 5.0f * inv1, 6.0f * inv1};

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); ++d) {
        DType dtype = dtypes[d];
        Tensor *cpu = make_filled(dtype, 2, shape, values, 6);
        mu_check(cpu != NULL);
        Tensor *gpu = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&gpu, cpu, cuda));

        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_rsm_norm(&out, gpu, 1, norm_shape, NULL, 1e-5f));
        mu_check(out != NULL);
        mu_assert_int_eq(CUDA, (int)out->device.type);
        mu_assert_int_eq((int)dtype, (int)out->dtype);

        Tensor *back = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
        for (i32 i = 0; i < 6; ++i) {
            float actual;
            if (dtype == FLOAT32) {
                actual = ((float *)back->storage->data_ptr)[i];
            } else {
                u16 raw = ((u16 *)back->storage->data_ptr)[i];
                actual = dtype == FLOAT16 ? f16_to_float(raw) : bf16_to_float(raw);
            }
            float tol = dtype == FLOAT32 ? 1e-5f : (dtype == FLOAT16 ? 0.05f : 0.15f);
            mu_check(fabsf(actual - expected[i]) <= tol);
        }
        tensor_free(back);
        tensor_free(out);
        tensor_free(gpu);
        tensor_free(cpu);
    }

    i64 w_values[] = {1, 2, 3};
    Tensor *a_cpu = make_filled(FLOAT32, 2, shape, values, 6);
    Tensor *w_cpu = make_filled(FLOAT32, 1, norm_shape, w_values, 3);
    mu_check(a_cpu != NULL && w_cpu != NULL);
    Tensor *a_gpu = NULL;
    Tensor *w_gpu = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&a_gpu, a_cpu, cuda));
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&w_gpu, w_cpu, cuda));

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_rsm_norm(&out, a_gpu, 1, norm_shape, w_gpu, 1e-5f));
    mu_check(out != NULL);
    Tensor *back = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu_device));
    for (i32 i = 0; i < 6; ++i) {
        float wi = (float)(i % 3 + 1);
        mu_check(fabsf(((float *)back->storage->data_ptr)[i] - expected[i] * wi) < 1e-5f);
    }
    tensor_free(back);
    tensor_free(out);

    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH,
                     tensor_rsm_norm(&out, a_gpu, 1, norm_shape, w_cpu, 1e-5f));
    mu_check(out == NULL);

    tensor_free(w_gpu);
    tensor_free(a_gpu);
    tensor_free(w_cpu);
    tensor_free(a_cpu);
}

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_tensor_add_float32_1d);
    MU_RUN_TEST(test_tensor_sub_float32_2d);
    MU_RUN_TEST(test_tensor_mul_float32_2d);
    MU_RUN_TEST(test_tensor_div_float32_2d);
    MU_RUN_TEST(test_tensor_ops_int32);
    MU_RUN_TEST(test_tensor_maximum_minimum);
    MU_RUN_TEST(test_tensor_sum_mean);
    MU_RUN_TEST(test_tensor_sum_mean_cuda);
    MU_RUN_TEST(test_tensor_softmax);
    MU_RUN_TEST(test_tensor_softmax_dtypes);
    MU_RUN_TEST(test_tensor_softmax_errors);
    MU_RUN_TEST(test_tensor_softmax_cuda);
    MU_RUN_TEST(test_tensor_relu);
    MU_RUN_TEST(test_tensor_relu_dtypes);
    MU_RUN_TEST(test_tensor_relu_errors);
    MU_RUN_TEST(test_tensor_relu_cuda);
    MU_RUN_TEST(test_tensor_leaky_relu);
    MU_RUN_TEST(test_tensor_leaky_relu_dtypes);
    MU_RUN_TEST(test_tensor_leaky_relu_errors);
    MU_RUN_TEST(test_tensor_leaky_relu_cuda);
    MU_RUN_TEST(test_tensor_layer_norm);
    MU_RUN_TEST(test_tensor_layer_norm_multidim);
    MU_RUN_TEST(test_tensor_layer_norm_dtypes);
    MU_RUN_TEST(test_tensor_layer_norm_errors);
    MU_RUN_TEST(test_tensor_layer_norm_cuda);
    MU_RUN_TEST(test_tensor_rsm_norm);
    MU_RUN_TEST(test_tensor_rsm_norm_multidim);
    MU_RUN_TEST(test_tensor_rsm_norm_dtypes);
    MU_RUN_TEST(test_tensor_rsm_norm_errors);
    MU_RUN_TEST(test_tensor_rsm_norm_cuda);
    MU_RUN_TEST(test_tensor_matmat_float32);
    MU_RUN_TEST(test_tensor_matmat_dtypes);
    MU_RUN_TEST(test_tensor_matmat_errors);
    MU_RUN_TEST(test_tensor_matmat_cuda);
    MU_RUN_TEST(test_tensor_addmm_float32);
    MU_RUN_TEST(test_tensor_addmm_dtypes);
    MU_RUN_TEST(test_tensor_addmm_errors);
    MU_RUN_TEST(test_tensor_addmm_cuda);
    MU_RUN_TEST(test_tensor_ops_dtypes);
    MU_RUN_TEST(test_tensor_ops_scalar_and_empty);
    MU_RUN_TEST(test_tensor_ops_invalid);
    MU_RUN_TEST(test_tensor_ops_dtype_mismatch);
    MU_RUN_TEST(test_tensor_ops_shape_mismatch);
    MU_RUN_TEST(test_tensor_ops_non_contiguous);
    MU_RUN_TEST(test_tensor_ops_input_not_modified);
    MU_RUN_TEST(test_tensor_binary_cpu_big_data);
    MU_RUN_TEST(test_tensor_binary_cuda_big_data);
    MU_RUN_TEST(test_tensor_ops_device_mismatch);
    MU_RUN_TEST(test_tensor_unary_float32_cpu_and_cuda);
    MU_RUN_TEST(test_tensor_unary_neg_dtypes_cpu_and_cuda);
    MU_RUN_TEST(test_tensor_unary_float16_bf16_cuda);
    MU_RUN_TEST(test_tensor_unary_cuda_edge_cases);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
