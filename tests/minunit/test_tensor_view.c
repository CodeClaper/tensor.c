#include "minunit.h"
#include "tensor_core.h"
#include "tensor_view.h"

MU_TEST(test_tensor_view_1d_to_2d) {
    i64 shape[] = {6};
    i64 new_shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 1, shape);
    Tensor *v = tensor_view(t, 2, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->numel);
    mu_assert_int_eq(2, (int)v->shape[0]);
    mu_assert_int_eq(3, (int)v->shape[1]);
    mu_assert_int_eq(3, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);
    mu_check(v->is_view);
    mu_check(v->is_contiguous);
    mu_check(v->storage == t->storage);
    mu_check(v->storage->data_ptr == t->storage->data_ptr);
    mu_assert_int_eq(2, t->storage->ref_count);
    mu_check(v->grad == NULL);
    mu_check(!t->is_view);

    tensor_free(v);
    mu_assert_int_eq(1, t->storage->ref_count);
    tensor_free(t);
}

MU_TEST(test_tensor_view_2d_to_1d) {
    i64 shape[] = {2, 3};
    i64 new_shape[] = {6};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    Tensor *v = tensor_view(t, 1, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq(1, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->numel);
    mu_assert_int_eq(6, (int)v->shape[0]);
    mu_assert_int_eq(1, (int)v->stride[0]);
    mu_check(v->is_contiguous);
    mu_check(v->is_view);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_view_3d_to_2d) {
    i64 shape[] = {2, 3, 4};
    i64 new_shape[] = {6, 4};
    Tensor *t = tensor_create(FLOAT32, 3, shape);
    Tensor *v = tensor_view(t, 2, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(24, (int)v->numel);
    mu_assert_int_eq(6, (int)v->shape[0]);
    mu_assert_int_eq(4, (int)v->shape[1]);
    mu_assert_int_eq(4, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_view_infer_dim) {
    i64 shape[] = {2, 3, 4};
    i64 new_shape[] = {-1, 4};
    Tensor *t = tensor_create(FLOAT32, 3, shape);
    Tensor *v = tensor_view(t, 2, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->shape[0]);
    mu_assert_int_eq(4, (int)v->shape[1]);
    mu_assert_int_eq(4, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);

    Tensor *v2 = tensor_view(t, 2, (i64[]){4, -1});
    mu_check(v2 != NULL);
    mu_assert_int_eq(4, (int)v2->shape[0]);
    mu_assert_int_eq(6, (int)v2->shape[1]);
    mu_assert_int_eq(6, (int)v2->stride[0]);

    tensor_free(v2);
    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_view_preserves_offset) {
    i64 shape[] = {6};
    i64 new_shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 1, shape);
    t->offset = 3;
    Tensor *v = tensor_view(t, 2, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq((int)t->offset, (int)v->offset);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_view_invalid) {
    i64 shape[] = {6};
    Tensor *t = tensor_create(FLOAT32, 1, shape);

    mu_check(tensor_view(NULL, 2, (i64[]){2, 3}) == NULL);
    mu_check(tensor_view(t, 0, NULL) == NULL);
    mu_check(tensor_view(t, -1, (i64[]){6}) == NULL);
    mu_check(tensor_view(t, TENSOR_MAX_DIM + 1, shape) == NULL);
    mu_check(tensor_view(t, 2, NULL) == NULL);
    mu_check(tensor_view(t, 2, (i64[]){2, 4}) == NULL);
    mu_check(tensor_view(t, 2, (i64[]){-1, -1}) == NULL);
    mu_check(tensor_view(t, 2, (i64[]){0, 6}) == NULL);
    mu_check(tensor_view(t, 2, (i64[]){-2, 3}) == NULL);
    mu_check(tensor_view(t, 2, (i64[]){4, -1}) == NULL);
    mu_assert_int_eq(1, t->storage->ref_count);

    tensor_free(t);
}

MU_TEST(test_tensor_view_non_contiguous) {
    i64 shape[] = {2, 3};
    i64 new_shape[] = {6};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    Tensor *v = tensor_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_check(tensor_view(v, 1, new_shape) == NULL);
    mu_assert_int_eq(2, t->storage->ref_count);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_2d) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    Tensor *v = tensor_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->numel);
    mu_assert_int_eq(3, (int)v->shape[0]);
    mu_assert_int_eq(2, (int)v->shape[1]);
    mu_assert_int_eq(1, (int)v->stride[0]);
    mu_assert_int_eq(3, (int)v->stride[1]);
    mu_check(v->is_view);
    mu_check(!v->is_contiguous);
    mu_check(v->storage == t->storage);
    mu_assert_int_eq(2, t->storage->ref_count);
    mu_check(v->grad == NULL);
    mu_check(!t->is_view);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_assert_int_eq(3, (int)t->stride[0]);
    mu_assert_int_eq(1, (int)t->stride[1]);

    tensor_free(v);
    mu_assert_int_eq(1, t->storage->ref_count);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_3d) {
    i64 shape[] = {2, 3, 4};
    Tensor *t = tensor_create(FLOAT32, 3, shape);
    Tensor *v = tensor_transpose(t, 0, 2);

    mu_check(v != NULL);
    mu_assert_int_eq(4, (int)v->shape[0]);
    mu_assert_int_eq(3, (int)v->shape[1]);
    mu_assert_int_eq(2, (int)v->shape[2]);
    mu_assert_int_eq(1, (int)v->stride[0]);
    mu_assert_int_eq(4, (int)v->stride[1]);
    mu_assert_int_eq(12, (int)v->stride[2]);
    mu_check(!v->is_contiguous);

    Tensor *back = tensor_transpose(v, 0, 2);
    mu_check(back != NULL);
    mu_check(back->is_contiguous);
    mu_assert_int_eq(2, (int)back->shape[0]);
    mu_assert_int_eq(3, (int)back->shape[1]);
    mu_assert_int_eq(4, (int)back->shape[2]);
    mu_assert_int_eq(3, t->storage->ref_count);

    tensor_free(back);
    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_singleton_contiguous) {
    i64 shape[] = {1, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    Tensor *v = tensor_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_assert_int_eq(3, (int)v->shape[0]);
    mu_assert_int_eq(1, (int)v->shape[1]);
    mu_check(v->is_contiguous);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_same_dim) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);
    Tensor *v = tensor_transpose(t, 1, 1);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->shape[0]);
    mu_assert_int_eq(3, (int)v->shape[1]);
    mu_assert_int_eq(3, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);
    mu_check(v->is_contiguous);
    mu_check(v->is_view);
    mu_check(v->storage == t->storage);
    mu_assert_int_eq(2, t->storage->ref_count);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_invalid) {
    i64 shape[] = {2, 3};
    Tensor *t = tensor_create(FLOAT32, 2, shape);

    mu_check(tensor_transpose(NULL, 0, 1) == NULL);
    mu_check(tensor_transpose(t, -1, 1) == NULL);
    mu_check(tensor_transpose(t, 0, 2) == NULL);
    mu_check(tensor_transpose(t, 2, 0) == NULL);
    mu_check(tensor_transpose(t, 0, -1) == NULL);
    mu_assert_int_eq(1, t->storage->ref_count);

    tensor_free(t);
}

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_tensor_view_1d_to_2d);
    MU_RUN_TEST(test_tensor_view_2d_to_1d);
    MU_RUN_TEST(test_tensor_view_3d_to_2d);
    MU_RUN_TEST(test_tensor_view_infer_dim);
    MU_RUN_TEST(test_tensor_view_preserves_offset);
    MU_RUN_TEST(test_tensor_view_invalid);
    MU_RUN_TEST(test_tensor_view_non_contiguous);
    MU_RUN_TEST(test_tensor_transpose_2d);
    MU_RUN_TEST(test_tensor_transpose_3d);
    MU_RUN_TEST(test_tensor_transpose_singleton_contiguous);
    MU_RUN_TEST(test_tensor_transpose_same_dim);
    MU_RUN_TEST(test_tensor_transpose_invalid);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
