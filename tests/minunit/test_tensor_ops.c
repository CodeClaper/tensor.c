#include "minunit.h"
#include <math.h>
#include "tensor_core.h"
#include "tensor_view.h"
#include "tensorce_ops.h"

static void assert_float_close(float expected, float actual) {
    mu_assert(fabsf(expected - actual) < 1e-5f, "float values differ");
}

static Tensor *make_tensor(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create(&t, dtype, ndim, shape) != TENSOR_OK) return NULL;
    return t;
}

static Tensor *make_ones(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create_ones(&t, dtype, ndim, shape) != TENSOR_OK) return NULL;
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


MU_TEST(test_tensor_neg_float32_and_int32) {
    i64 shape[] = {2, 2};
    i64 float_values[] = {1, -2, 3, -4};
    Tensor *a = make_filled(FLOAT32, 2, shape, float_values, 4);
    Tensor *out = NULL;
    mu_check(a != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_neg(&out, a));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(4, (int)out->numel);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert(out->storage->data_ptr != a->storage->data_ptr, "neg must allocate new storage");

    float *data = (float *)out->storage->data_ptr;
    float expected[] = {-1.0f, 2.0f, -3.0f, 4.0f};
    for (i32 i = 0; i < 4; ++i) mu_assert_double_eq(expected[i], (double)data[i]);
    tensor_free(out);

    float *ad = (float *)a->storage->data_ptr;
    for (i32 i = 0; i < 4; ++i) {
        mu_assert_double_eq((double)float_values[i], (double)ad[i]);
    }
    tensor_free(a);

    i64 int_values[] = {5, -6, 7, -8};
    a = make_filled(INT32, 2, shape, int_values, 4);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_neg(&out, a));
    i32 *idata = (i32 *)out->storage->data_ptr;
    i32 iexpected[] = {-5, 6, -7, 8};
    for (i32 i = 0; i < 4; ++i) mu_assert_int_eq(iexpected[i], idata[i]);
    tensor_free(out);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_exp_sqrt) {
    i64 shape[] = {4};
    i64 exp_values[] = {0, 1, 2, 3};
    Tensor *a = make_filled(FLOAT32, 1, shape, exp_values, 4);
    Tensor *out = NULL;
    mu_check(a != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_exp(&out, a));
    mu_check(out != NULL);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(4, (int)out->numel);
    float *data = (float *)out->storage->data_ptr;
    for (i32 i = 0; i < 4; ++i) {
        assert_float_close(expf((float)exp_values[i]), data[i]);
    }
    tensor_free(out);
    tensor_free(a);

    i64 sqrt_values[] = {0, 1, 4, 9};
    a = make_filled(FLOAT32, 1, shape, sqrt_values, 4);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_sqrt(&out, a));
    mu_check(out != NULL);
    data = (float *)out->storage->data_ptr;
    float expected[] = {0.0f, 1.0f, 2.0f, 3.0f};
    for (i32 i = 0; i < 4; ++i) {
        mu_assert_double_eq((double)expected[i], (double)data[i]);
    }
    tensor_free(out);
    tensor_free(a);
}

MU_TEST(test_tensor_ops_sin_cos) {
    i64 shape[] = {2, 2};
    i64 values[] = {-1, 0, 1, 2};
    float fvalues[] = {-1.0f, 0.0f, 1.0f, 2.0f};
    Tensor *a = make_tensor(FLOAT32, 2, shape);
    Tensor *out = NULL;
    mu_check(a != NULL);
    for (i32 i = 0; i < 4; ++i) {
        ((float *)a->storage->data_ptr)[i] = fvalues[i];
    }

    mu_assert_int_eq(TENSOR_OK, tensor_sin(&out, a));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(4, (int)out->numel);
    float *data = (float *)out->storage->data_ptr;
    for (i32 i = 0; i < 4; ++i) {
        assert_float_close(sinf((float)values[i]), data[i]);
    }
    tensor_free(out);

    mu_assert_int_eq(TENSOR_OK, tensor_cos(&out, a));
    mu_check(out != NULL);
    data = (float *)out->storage->data_ptr;
    for (i32 i = 0; i < 4; ++i) {
        assert_float_close(cosf((float)values[i]), data[i]);
    }
    tensor_free(out);
    tensor_free(a);
}

MU_TEST(test_tensor_unary_dtypes) {
    i64 shape[] = {3};
    Tensor *out = NULL;

    Tensor *a = make_ones(FLOAT16, 1, shape);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_neg(&out, a));
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_int_eq(0xbc00, (int)((u16 *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(a);

    a = make_ones(BFLOAT16, 1, shape);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_neg(&out, a));
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_int_eq(0xbf80, (int)((u16 *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(a);

    a = make_ones(FLOAT16, 1, shape);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_sqrt(&out, a));
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_int_eq(0x3c00, (int)((u16 *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(a);

    a = make_ones(BFLOAT16, 1, shape);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_cos(&out, a));
    for (i32 i = 0; i < 3; ++i) {
        mu_assert_int_eq(0x3f0a, (int)((u16 *)out->storage->data_ptr)[i]);
    }
    tensor_free(out);
    tensor_free(a);
}

MU_TEST(test_tensor_unary_scalar_and_empty) {
    Tensor *a = make_ones(FLOAT32, 0, NULL);
    Tensor *out = NULL;
    mu_check(a != NULL);

    mu_assert_int_eq(TENSOR_OK, tensor_neg(&out, a));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->ndim);
    mu_assert_int_eq(1, (int)out->numel);
    mu_assert_double_eq(-1.0, (double)*(float *)out->storage->data_ptr);
    tensor_free(out);
    tensor_free(a);

    i64 empty_shape[] = {0, 3};
    a = make_ones(FLOAT32, 2, empty_shape);
    mu_check(a != NULL);
    mu_assert_int_eq(TENSOR_OK, tensor_exp(&out, a));
    mu_check(out != NULL);
    mu_assert_int_eq(0, (int)out->numel);
    tensor_free(out);
    tensor_free(a);
}

MU_TEST(test_tensor_unary_invalid) {
    i64 shape[] = {2, 3};
    Tensor *a = make_ones(FLOAT32, 2, shape);
    Tensor *out = (Tensor *)0x1;
    mu_check(a != NULL);

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_neg(NULL, a));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_neg(&out, NULL));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_exp(&out, NULL));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_sqrt(&out, NULL));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_sin(&out, NULL));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_cos(&out, NULL));
    mu_check(out == NULL);
    tensor_free(a);

    Tensor *t = make_ones(FLOAT32, 2, shape);
    Tensor *view = make_transpose(t, 0, 1);
    mu_check(t != NULL && view != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_neg(&out, view));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_exp(&out, view));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_sqrt(&out, view));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_sin(&out, view));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_cos(&out, view));
    mu_check(out == NULL);
    tensor_free(view);
    tensor_free(t);

    i64 int_shape[] = {3};
    Tensor *i = make_ones(INT32, 1, int_shape);
    mu_check(i != NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_exp(&out, i));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_sqrt(&out, i));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_sin(&out, i));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_cos(&out, i));
    mu_check(out == NULL);
    tensor_free(i);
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
    MU_RUN_TEST(test_tensor_neg_float32_and_int32);
    MU_RUN_TEST(test_tensor_ops_exp_sqrt);
    MU_RUN_TEST(test_tensor_ops_sin_cos);
    MU_RUN_TEST(test_tensor_unary_dtypes);
    MU_RUN_TEST(test_tensor_unary_scalar_and_empty);
    MU_RUN_TEST(test_tensor_unary_invalid);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
