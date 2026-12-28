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
        default: return 0.0f;
    }
}

#define SCALAR_INT_OP(va, vb, op)                                   \
    ((op) == TENSOR_OP_ADD ? (va) + (vb) :                          \
     (op) == TENSOR_OP_SUB ? (va) - (vb) :                          \
     (op) == TENSOR_OP_MUL ? (va) * (vb) : (va) / (vb))

static inline bool scalar_bool_op(bool va, bool vb, TensorOpKind op) {
    switch (op) {
        case TENSOR_OP_ADD: return va || vb;
        case TENSOR_OP_SUB: return va && !vb;
        case TENSOR_OP_MUL: return va && vb;
        case TENSOR_OP_DIV: return vb ? va : false;
        default: return false;
    }
}

typedef TensorStatus (*BinaryOpFn)(Tensor **, Tensor *, Tensor *);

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
    static const BinaryOpFn ops[] = {tensor_add, tensor_sub, tensor_mul, tensor_div};
    static const TensorOpKind kinds[] = {
        TENSOR_OP_ADD, TENSOR_OP_SUB, TENSOR_OP_MUL, TENSOR_OP_DIV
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
    for (int k = 0; k < 4; ++k) {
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
    double bytes = (double)n * (double)dtype_size(dtype) * 3.0 * 4.0;
    double gbps = elapsed > 0.0 ? bytes / elapsed / 1e9 : 0.0;
    printf("\n[perf] %s %-8s n=%zu ops=4 total=%.3f ms (%.2f GB/s)\n",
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

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_tensor_add_float32_1d);
    MU_RUN_TEST(test_tensor_sub_float32_2d);
    MU_RUN_TEST(test_tensor_mul_float32_2d);
    MU_RUN_TEST(test_tensor_div_float32_2d);
    MU_RUN_TEST(test_tensor_ops_int32);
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
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
