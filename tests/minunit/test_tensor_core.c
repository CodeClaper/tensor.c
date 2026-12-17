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
