#include "minunit.h"
#include "tensor_core.h"
#include "tensor_view.h"

MU_TEST(test_tensor_create_1d) {
    i64 shape[] = {3};
    Tensor *t = tensor_create(FLOAT32, 1, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(1, (int)t->ndim);
    mu_assert_int_eq(3, (int)t->numel);
    mu_assert_int_eq(3, (int)t->shape[0]);
    mu_assert_int_eq(1, (int)t->stride[0]);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_assert_int_eq(1, t->storage->ref_count);
    mu_check(t->is_contiguous);

    tensor_free(t);
}

MU_TEST(test_tensor_create_2d) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(INT32, 2, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_assert_int_eq(3, (int)t->stride[0]);
    mu_assert_int_eq(1, (int)t->stride[1]);

    tensor_free(t);
}

MU_TEST(test_tensor_create_3d) {
    i64 shape[] = {2, 3, 4};
    i64 expected_stride[] = {12, 4, 1};
    Tensor *t = tensor_create(FLOAT32, 3, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(3, (int)t->ndim);
    mu_assert_int_eq(24, (int)t->numel);
    for (i64 i = 0; i < 3; ++i) {
        mu_assert_int_eq((int)shape[i], (int)t->shape[i]);
        mu_assert_int_eq((int)expected_stride[i], (int)t->stride[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_4d) {
    i64 shape[] = {2, 3, 4, 5};
    i64 expected_stride[] = {60, 20, 5, 1};
    Tensor *t = tensor_create(FLOAT32, 4, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(4, (int)t->ndim);
    mu_assert_int_eq(120, (int)t->numel);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq((int)shape[i], (int)t->shape[i]);
        mu_assert_int_eq((int)expected_stride[i], (int)t->stride[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_6d) {
    i64 shape[] = {2, 3, 2, 2, 2, 2};
    i64 expected_stride[] = {48, 16, 8, 4, 2, 1};
    Tensor *t = tensor_create(FLOAT32, 6, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(6, (int)t->ndim);
    mu_assert_int_eq(96, (int)t->numel);
    for (i64 i = 0; i < 6; ++i) {
        mu_assert_int_eq((int)shape[i], (int)t->shape[i]);
        mu_assert_int_eq((int)expected_stride[i], (int)t->stride[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_8d) {
    i64 shape[] = {2, 3, 1, 2, 2, 3, 1, 2};
    i64 expected_stride[] = {72, 24, 24, 12, 6, 2, 2, 1};
    Tensor *t = tensor_create(FLOAT32, 8, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(8, (int)t->ndim);
    mu_assert_int_eq(144, (int)t->numel);
    for (i64 i = 0; i < 8; ++i) {
        mu_assert_int_eq((int)shape[i], (int)t->shape[i]);
        mu_assert_int_eq((int)expected_stride[i], (int)t->stride[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_invalid) {
    i64 shape[] = {2, 3};

    mu_check(tensor_create(FLOAT32, -1, shape) == NULL);
    mu_check(tensor_create(FLOAT32, TENSOR_MAX_DIM + 1, shape) == NULL);
    mu_check(tensor_create(FLOAT32, 1, NULL) == NULL);
    mu_check(tensor_create(FLOAT32, 1, (i64[]){-1}) == NULL);
}

MU_TEST(test_tensor_create_randn_float32) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create_randn(FLOAT32, 2, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_check(t->is_contiguous);

    float *data = (float *)t->storage->data_ptr;
    bool varies = false;
    for (i64 i = 0; i < 6; ++i) {
        mu_check(isfinite(data[i]));
        if (i > 0 && data[i] != data[0]) varies = true;
    }
    mu_check(varies);

    tensor_free(t);
}

MU_TEST(test_tensor_create_randn_distribution) {
    i64 n = 10000;
    i64 shape[] = {n};
    Tensor *t = tensor_create_randn(FLOAT32, 1, shape);
    mu_check(t != NULL);

    float *data = (float *)t->storage->data_ptr;
    double sum = 0.0;
    double sum_sq = 0.0;
    bool all_finite = true;
    for (i64 i = 0; i < n; ++i) {
        if (!isfinite(data[i])) all_finite = false;
        sum += data[i];
        sum_sq += (double)data[i] * (double)data[i];
    }
    mu_check(all_finite);

    double mean = sum / (double)n;
    double var = sum_sq / (double)n - mean * mean;
    mu_check(fabs(mean) < 0.1);
    mu_check(fabs(var - 1.0) < 0.2);

    tensor_free(t);
}

MU_TEST(test_tensor_create_randn_dtypes) {
    i64 shape[] = {2, 2};

    Tensor *f16 = tensor_create_randn(FLOAT16, 2, shape);
    mu_check(f16 != NULL);
    mu_assert_int_eq(2, (int)f16->ndim);
    mu_assert_int_eq(4, (int)f16->numel);
    mu_assert_int_eq(FLOAT16, (int)f16->dtype);
    tensor_free(f16);

    Tensor *bf16 = tensor_create_randn(BFLOAT16, 2, shape);
    mu_check(bf16 != NULL);
    mu_assert_int_eq(4, (int)bf16->numel);
    mu_assert_int_eq(BFLOAT16, (int)bf16->dtype);
    tensor_free(bf16);

    Tensor *scalar = tensor_create_randn(FLOAT32, 0, NULL);
    mu_check(scalar != NULL);
    mu_assert_int_eq(1, (int)scalar->numel);
    mu_check(isfinite(*(float *)scalar->storage->data_ptr));
    tensor_free(scalar);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = tensor_create_randn(FLOAT32, 2, empty_shape);
    mu_check(empty != NULL);
    mu_assert_int_eq(0, (int)empty->numel);
    tensor_free(empty);
}

MU_TEST(test_tensor_create_randn_invalid) {
    i64 shape[] = {2, 3};

    mu_check(tensor_create_randn(INT32, 2, shape) == NULL);
    mu_check(tensor_create_randn(INT64, 2, shape) == NULL);
    mu_check(tensor_create_randn(FLOAT32, -1, shape) == NULL);
    mu_check(tensor_create_randn(FLOAT32, TENSOR_MAX_DIM + 1, shape) == NULL);
    mu_check(tensor_create_randn(FLOAT32, 1, NULL) == NULL);
    mu_check(tensor_create_randn(FLOAT32, 1, (i64[]){-1}) == NULL);
}

MU_TEST(test_tensor_create_zeros_float32) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create_zeros(FLOAT32, 2, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_check(t->is_contiguous);

    float *data = (float *)t->storage->data_ptr;
    for (i64 i = 0; i < 6; ++i) {
        mu_check(data[i] == 0.0f);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_zeros_dtypes) {
    i64 shape[] = {4};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8, BOOL};
    i64 num_dtypes = (i64)(sizeof(dtypes) / sizeof(dtypes[0]));

    for (i64 d = 0; d < num_dtypes; ++d) {
        Tensor *t = tensor_create_zeros(dtypes[d], 1, shape);
        mu_check(t != NULL);
        mu_assert_int_eq(4, (int)t->numel);
        mu_assert_int_eq((int)dtypes[d], (int)t->dtype);

        unsigned char *bytes = (unsigned char *)t->storage->data_ptr;
        bool all_zero = true;
        for (size_t i = 0; i < t->storage->bytes; ++i) {
            if (bytes[i] != 0) all_zero = false;
        }
        mu_check(all_zero);

        tensor_free(t);
    }
}

MU_TEST(test_tensor_create_zeros_scalar_and_empty) {
    Tensor *scalar = tensor_create_zeros(FLOAT32, 0, NULL);
    mu_check(scalar != NULL);
    mu_assert_int_eq(0, (int)scalar->ndim);
    mu_assert_int_eq(1, (int)scalar->numel);
    mu_check(*(float *)scalar->storage->data_ptr == 0.0f);
    tensor_free(scalar);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = tensor_create_zeros(INT32, 2, empty_shape);
    mu_check(empty != NULL);
    mu_assert_int_eq(0, (int)empty->numel);
    tensor_free(empty);
}

MU_TEST(test_tensor_create_zeros_invalid) {
    i64 shape[] = {2, 3};

    mu_check(tensor_create_zeros(FLOAT32, -1, shape) == NULL);
    mu_check(tensor_create_zeros(FLOAT32, TENSOR_MAX_DIM + 1, shape) == NULL);
    mu_check(tensor_create_zeros(FLOAT32, 1, NULL) == NULL);
    mu_check(tensor_create_zeros(FLOAT32, 1, (i64[]){-1}) == NULL);
    mu_check(tensor_create_zeros((DType)999, 1, shape) == NULL);
}

MU_TEST(test_tensor_create_ones_float32) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create_ones(FLOAT32, 2, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_check(t->is_contiguous);

    float *data = (float *)t->storage->data_ptr;
    for (i64 i = 0; i < 6; ++i) {
        mu_assert_double_eq(1.0, (double)data[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_ones_dtypes) {
    i64 shape[] = {4};

    Tensor *f32 = tensor_create_ones(FLOAT32, 1, shape);
    mu_check(f32 != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_double_eq(1.0, (double)((float *)f32->storage->data_ptr)[i]);
    }
    tensor_free(f32);

    Tensor *f16 = tensor_create_ones(FLOAT16, 1, shape);
    mu_check(f16 != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(0x3c00, (int)((u16 *)f16->storage->data_ptr)[i]);
    }
    tensor_free(f16);

    Tensor *bf16 = tensor_create_ones(BFLOAT16, 1, shape);
    mu_check(bf16 != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(0x3f80, (int)((u16 *)bf16->storage->data_ptr)[i]);
    }
    tensor_free(bf16);

    Tensor *i64t = tensor_create_ones(INT64, 1, shape);
    mu_check(i64t != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(1, (int)((i64 *)i64t->storage->data_ptr)[i]);
    }
    tensor_free(i64t);

    Tensor *i32t = tensor_create_ones(INT32, 1, shape);
    mu_check(i32t != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(1, (int)((i32 *)i32t->storage->data_ptr)[i]);
    }
    tensor_free(i32t);

    Tensor *i8t = tensor_create_ones(INT8, 1, shape);
    mu_check(i8t != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(1, (int)((i8 *)i8t->storage->data_ptr)[i]);
    }
    tensor_free(i8t);

    Tensor *b = tensor_create_ones(BOOL, 1, shape);
    mu_check(b != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_check(((bool *)b->storage->data_ptr)[i]);
    }
    tensor_free(b);
}

MU_TEST(test_tensor_create_ones_scalar_and_empty) {
    Tensor *scalar = tensor_create_ones(FLOAT32, 0, NULL);
    mu_check(scalar != NULL);
    mu_assert_int_eq(0, (int)scalar->ndim);
    mu_assert_int_eq(1, (int)scalar->numel);
    mu_assert_double_eq(1.0, (double)*(float *)scalar->storage->data_ptr);
    tensor_free(scalar);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = tensor_create_ones(INT32, 2, empty_shape);
    mu_check(empty != NULL);
    mu_assert_int_eq(0, (int)empty->numel);
    tensor_free(empty);
}

MU_TEST(test_tensor_create_ones_invalid) {
    i64 shape[] = {2, 3};

    mu_check(tensor_create_ones(FLOAT32, -1, shape) == NULL);
    mu_check(tensor_create_ones(FLOAT32, TENSOR_MAX_DIM + 1, shape) == NULL);
    mu_check(tensor_create_ones(FLOAT32, 1, NULL) == NULL);
    mu_check(tensor_create_ones(FLOAT32, 1, (i64[]){-1}) == NULL);
    mu_check(tensor_create_ones((DType)999, 1, shape) == NULL);
}

MU_TEST(test_tensor_is_contiguous_0d) {
    Tensor *t = tensor_create(FLOAT32, 0, NULL);

    mu_check(t != NULL);
    mu_check(tensor_is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_1d) {
    i64 shape[] = {5};
    Tensor *t = tensor_create(FLOAT32, 1, shape);

    mu_check(t != NULL);
    mu_check(tensor_is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_2d) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);

    mu_check(t != NULL);
    mu_check(tensor_is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_3d) {
    i64 shape[] = {2, 3, 4};
    Tensor *t = tensor_create(FLOAT32, 3, shape);

    mu_check(t != NULL);
    mu_check(tensor_is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_non_contiguous) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);

    mu_check(t != NULL);
    t->stride[0] = 1;
    t->stride[1] = 2;
    mu_check(!tensor_is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_singleton_skip) {
    i64 shape[] = {2, 1, 3};
    Tensor *t = tensor_create(FLOAT32, 3, shape);

    mu_check(t != NULL);
    t->stride[1] = 42;
    mu_check(tensor_is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_after_transpose) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    Tensor *v = tensor_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_check(!tensor_is_contiguous(v));
    mu_check(tensor_is_contiguous(t));

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_after_transpose_singleton) {
    i64 shape[] = {1, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    Tensor *v = tensor_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_check(tensor_is_contiguous(v));

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_after_transpose_same_dim) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    Tensor *v = tensor_transpose(t, 1, 1);

    mu_check(v != NULL);
    mu_check(tensor_is_contiguous(v));

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_after_transpose_3d) {
    i64 shape[] = {2, 3, 4};
    Tensor *t = tensor_create(FLOAT32, 3, shape);
    Tensor *v = tensor_transpose(t, 0, 2);

    mu_check(v != NULL);
    mu_check(!tensor_is_contiguous(v));
    mu_check(tensor_is_contiguous(t));

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_1d) {
    i64 shape[] = {3};
    Tensor *t = tensor_create(FLOAT32, 1, shape);
    mu_check(t != NULL);

    float values[] = {1.5f, -2.25f, 3.0f};
    for (i64 i = 0; i < 3; ++i) {
        i64 idx[] = {i};
        mu_check(tensor_set_ptr(t, idx, &values[i]) != NULL);
        float *ptr = (float *)tensor_get_ptr(t, idx);
        mu_check(ptr != NULL);
        mu_check(*ptr == values[i]);
    }

    float *base = (float *)t->storage->data_ptr;
    for (i64 i = 0; i < 3; ++i) {
        mu_check(base[i] == values[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_2d) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(INT32, 2, shape);
    mu_check(t != NULL);

    i32 expected[] = {10, 20, 30, 40, 50, 60};
    for (i64 i = 0; i < 2; ++i) {
        for (i64 j = 0; j < 3; ++j) {
            i64 idx[] = {i, j};
            i32 val = expected[i * 3 + j];
            mu_check(tensor_set_ptr(t, idx, &val) != NULL);
        }
    }

    for (i64 i = 0; i < 2; ++i) {
        for (i64 j = 0; j < 3; ++j) {
            i64 idx[] = {i, j};
            i32 *ptr = (i32 *)tensor_get_ptr(t, idx);
            mu_check(ptr != NULL);
            mu_assert_int_eq(expected[i * 3 + j], *ptr);
        }
    }

    i32 *base = (i32 *)t->storage->data_ptr;
    for (i64 i = 0; i < 6; ++i) {
        mu_assert_int_eq(expected[i], base[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_0d) {
    Tensor *t = tensor_create(FLOAT32, 0, NULL);
    mu_check(t != NULL);

    float val = 42.0f;
    mu_check(tensor_set_ptr(t, NULL, &val) != NULL);
    float *ptr = (float *)tensor_get_ptr(t, NULL);
    mu_check(ptr != NULL);
    mu_check(*ptr == val);

    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_strided_transpose) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(INT32, 2, shape);
    Tensor *v = tensor_transpose(t, 0, 1);
    mu_check(t != NULL);
    mu_check(v != NULL);

    i32 val = 99;
    i64 view_idx[] = {1, 0};
    mu_check(tensor_set_ptr(v, view_idx, &val) != NULL);

    i64 t_idx[] = {0, 1};
    i32 *t_ptr = (i32 *)tensor_get_ptr(t, t_idx);
    mu_check(t_ptr != NULL);
    mu_assert_int_eq(val, *t_ptr);

    i32 *v_ptr = (i32 *)tensor_get_ptr(v, view_idx);
    mu_check(v_ptr != NULL);
    mu_assert_int_eq(val, *v_ptr);
    mu_check(v_ptr == t_ptr);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_set_ptr_overwrite) {
    i64 shape[] = {2};
    Tensor *t = tensor_create(INT32, 1, shape);
    mu_check(t != NULL);

    i32 first = 7;
    i32 second = 13;
    i64 idx[] = {1};
    mu_check(tensor_set_ptr(t, idx, &first) != NULL);
    mu_check(tensor_set_ptr(t, idx, &second) != NULL);

    i32 *ptr = (i32 *)tensor_get_ptr(t, idx);
    mu_check(ptr != NULL);
    mu_assert_int_eq(second, *ptr);

    tensor_free(t);
}

MU_TEST(test_tensor_get_ptr_invalid) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    mu_check(t != NULL);

    i64 ok_idx[] = {0, 0};
    i64 neg_idx[] = {-1, 0};
    i64 oob_idx[] = {2, 0};
    i64 oob_idx2[] = {0, 3};

    mu_check(tensor_get_ptr(NULL, ok_idx) == NULL);
    mu_check(tensor_get_ptr(t, NULL) == NULL);
    mu_check(tensor_get_ptr(t, neg_idx) == NULL);
    mu_check(tensor_get_ptr(t, oob_idx) == NULL);
    mu_check(tensor_get_ptr(t, oob_idx2) == NULL);

    tensor_free(t);
}

MU_TEST(test_tensor_set_ptr_invalid) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(INT32, 2, shape);
    mu_check(t != NULL);

    i64 ok_idx[] = {0, 0};
    i64 neg_idx[] = {-1, 0};
    i64 oob_idx[] = {2, 0};
    i64 oob_idx2[] = {0, 3};
    i32 sentinel = 11;
    i32 val = 123;

    mu_check(tensor_set_ptr(t, ok_idx, &sentinel) != NULL);

    mu_check(tensor_set_ptr(NULL, ok_idx, &val) == NULL);
    mu_check(tensor_set_ptr(t, NULL, &val) == NULL);
    mu_check(tensor_set_ptr(t, ok_idx, NULL) == NULL);
    mu_check(tensor_set_ptr(t, neg_idx, &val) == NULL);
    mu_check(tensor_set_ptr(t, oob_idx, &val) == NULL);
    mu_check(tensor_set_ptr(t, oob_idx2, &val) == NULL);

    i32 *ptr = (i32 *)tensor_get_ptr(t, ok_idx);
    mu_check(ptr != NULL);
    mu_assert_int_eq(sentinel, *ptr);

    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_empty) {
    i64 shape[] = {0, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    mu_check(t != NULL);

    i64 idx[] = {0, 0};
    float val = 1.0f;
    mu_check(tensor_get_ptr(t, idx) == NULL);
    mu_check(tensor_set_ptr(t, idx, &val) == NULL);

    tensor_free(t);
}

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_tensor_create_1d);
    MU_RUN_TEST(test_tensor_create_2d);
    MU_RUN_TEST(test_tensor_create_3d);
    MU_RUN_TEST(test_tensor_create_4d);
    MU_RUN_TEST(test_tensor_create_6d);
    MU_RUN_TEST(test_tensor_create_8d);
    MU_RUN_TEST(test_tensor_create_invalid);
    MU_RUN_TEST(test_tensor_create_randn_float32);
    MU_RUN_TEST(test_tensor_create_randn_distribution);
    MU_RUN_TEST(test_tensor_create_randn_dtypes);
    MU_RUN_TEST(test_tensor_create_randn_invalid);
    MU_RUN_TEST(test_tensor_create_zeros_float32);
    MU_RUN_TEST(test_tensor_create_zeros_dtypes);
    MU_RUN_TEST(test_tensor_create_zeros_scalar_and_empty);
    MU_RUN_TEST(test_tensor_create_zeros_invalid);
    MU_RUN_TEST(test_tensor_create_ones_float32);
    MU_RUN_TEST(test_tensor_create_ones_dtypes);
    MU_RUN_TEST(test_tensor_create_ones_scalar_and_empty);
    MU_RUN_TEST(test_tensor_create_ones_invalid);
    MU_RUN_TEST(test_tensor_is_contiguous_0d);
    MU_RUN_TEST(test_tensor_is_contiguous_1d);
    MU_RUN_TEST(test_tensor_is_contiguous_2d);
    MU_RUN_TEST(test_tensor_is_contiguous_3d);
    MU_RUN_TEST(test_tensor_is_contiguous_non_contiguous);
    MU_RUN_TEST(test_tensor_is_contiguous_singleton_skip);
    MU_RUN_TEST(test_tensor_is_contiguous_after_transpose);
    MU_RUN_TEST(test_tensor_is_contiguous_after_transpose_singleton);
    MU_RUN_TEST(test_tensor_is_contiguous_after_transpose_same_dim);
    MU_RUN_TEST(test_tensor_is_contiguous_after_transpose_3d);
    MU_RUN_TEST(test_tensor_set_get_ptr_1d);
    MU_RUN_TEST(test_tensor_set_get_ptr_2d);
    MU_RUN_TEST(test_tensor_set_get_ptr_0d);
    MU_RUN_TEST(test_tensor_set_get_ptr_strided_transpose);
    MU_RUN_TEST(test_tensor_set_ptr_overwrite);
    MU_RUN_TEST(test_tensor_get_ptr_invalid);
    MU_RUN_TEST(test_tensor_set_ptr_invalid);
    MU_RUN_TEST(test_tensor_set_get_ptr_empty);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
