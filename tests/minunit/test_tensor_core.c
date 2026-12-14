#include "minunit.h"
#include "tensor_core.h"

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

MU_TEST(test_tensor_create_invalid) {
    i64 shape[] = {2, 3};

    mu_check(tensor_create(FLOAT32, -1, shape) == NULL);
    mu_check(tensor_create(FLOAT32, TENSOR_MAX_DIM + 1, shape) == NULL);
    mu_check(tensor_create(FLOAT32, 1, NULL) == NULL);
    mu_check(tensor_create(FLOAT32, 1, (i64[]){-1}) == NULL);
}

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_tensor_create_1d);
    MU_RUN_TEST(test_tensor_create_2d);
    MU_RUN_TEST(test_tensor_create_invalid);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
