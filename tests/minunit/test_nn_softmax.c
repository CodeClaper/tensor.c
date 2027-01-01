#include "minunit.h"
#include "tensor_core.h"
#include "nn/module.h"
#include <math.h>

static Module *make_softmax(i32 dim) {
    ModuleArgs args = {0};
    args.softmax.dim = dim;
    return module_create(MODULE_SOFTMAX, args);
}

static Tensor *make_input(DType dtype, i64 ndim, i64 *shape,
                          const void *data, DeviceType device_type) {
    Tensor *t = NULL;
    if (tensor_create_from_data(&t, dtype, ndim, shape, data, device_type) != TENSOR_OK) {
        return NULL;
    }
    return t;
}

MU_TEST(test_softmax_init) {
    Module *softmax = make_softmax(-1);

    mu_check(softmax != NULL);
    mu_assert_int_eq(MODULE_SOFTMAX, (int)softmax->type);
    mu_check(softmax->ops != NULL);
    mu_check(softmax->ops->forward != NULL);
    mu_check(softmax->ops->destroy != NULL);
    mu_check(softmax->impl != NULL);

    softmax->ops->destroy(softmax);
}

MU_TEST(test_softmax_forward_1d) {
    Module *softmax = make_softmax(-1);
    mu_check(softmax != NULL);

    i64 shape[] = {3};
    float values[] = {1.0f, 2.0f, 3.0f};
    Tensor *input = make_input(FLOAT32, 1, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(softmax->ops->forward(softmax, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(FLOAT32, (int)output->dtype);
    mu_assert_int_eq(1, (int)output->ndim);
    mu_assert_int_eq(3, (int)output->shape[0]);

    float sum = 0.0f;
    for (i64 i = 0; i < 3; ++i) sum += (float)exp((double)(i));
    const float *data = (const float *)output->storage->data_ptr;
    for (i64 i = 0; i < 3; ++i) {
        mu_assert(fabsf(data[i] - (float)exp((double)i) / sum) < 1e-5f,
                  "softmax value mismatch");
    }

    tensor_free(output);
    tensor_free(input);
    softmax->ops->destroy(softmax);
}

MU_TEST(test_softmax_forward_2d_last_dim) {
    Module *softmax = make_softmax(-1);
    mu_check(softmax != NULL);

    i64 shape[] = {2, 3};
    float values[] = {1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f};
    Tensor *input = make_input(FLOAT32, 2, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(softmax->ops->forward(softmax, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(2, (int)output->ndim);
    mu_assert_int_eq(2, (int)output->shape[0]);
    mu_assert_int_eq(3, (int)output->shape[1]);

    float sum = 0.0f;
    for (i64 i = 0; i < 3; ++i) sum += (float)exp((double)(i));
    const float *data = (const float *)output->storage->data_ptr;
    for (i64 i = 0; i < 3; ++i) {
        mu_assert(fabsf(data[i] - (float)exp((double)i) / sum) < 1e-5f,
                  "softmax row 0 mismatch");
        mu_assert(fabsf(data[3 + i] - 1.0f / 3.0f) < 1e-5f,
                  "softmax row 1 mismatch");
    }

    tensor_free(output);
    tensor_free(input);
    softmax->ops->destroy(softmax);
}

MU_TEST(test_softmax_forward_3d) {
    Module *softmax = make_softmax(-1);
    mu_check(softmax != NULL);

    i64 shape[] = {2, 2, 2};
    float values[] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
    Tensor *input = make_input(FLOAT32, 3, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(softmax->ops->forward(softmax, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(3, (int)output->ndim);
    mu_assert_int_eq(2, (int)output->shape[0]);
    mu_assert_int_eq(2, (int)output->shape[1]);
    mu_assert_int_eq(2, (int)output->shape[2]);

    const float *data = (const float *)output->storage->data_ptr;
    for (i64 i = 0; i < 8; i += 2) {
        float e0 = (float)exp((double)i);
        float e1 = (float)exp((double)(i + 1));
        float sum = e0 + e1;
        mu_assert(fabsf(data[i] - e0 / sum) < 1e-5f,
                  "softmax 3d last dim mismatch");
        mu_assert(fabsf(data[i + 1] - e1 / sum) < 1e-5f,
                  "softmax 3d last dim mismatch");
    }

    tensor_free(output);
    softmax->ops->destroy(softmax);

    softmax = make_softmax(-2);
    mu_check(softmax != NULL);

    mu_check(softmax->ops->forward(softmax, &output, input) == TENSOR_OK);
    mu_check(output != NULL);

    data = (const float *)output->storage->data_ptr;
    float v0 = (float)exp(0.0), v2 = (float)exp(2.0);
    float s0 = v0 + v2;
    float v1 = (float)exp(1.0), v3 = (float)exp(3.0);
    float s1 = v1 + v3;
    float v4 = (float)exp(4.0), v6 = (float)exp(6.0);
    float s2 = v4 + v6;
    float v5 = (float)exp(5.0), v7 = (float)exp(7.0);
    float s3 = v5 + v7;
    mu_assert(fabsf(data[0] - v0 / s0) < 1e-5f, "softmax 3d dim1 mismatch");
    mu_assert(fabsf(data[2] - v2 / s0) < 1e-5f, "softmax 3d dim1 mismatch");
    mu_assert(fabsf(data[1] - v1 / s1) < 1e-5f, "softmax 3d dim1 mismatch");
    mu_assert(fabsf(data[3] - v3 / s1) < 1e-5f, "softmax 3d dim1 mismatch");
    mu_assert(fabsf(data[4] - v4 / s2) < 1e-5f, "softmax 3d dim1 mismatch");
    mu_assert(fabsf(data[6] - v6 / s2) < 1e-5f, "softmax 3d dim1 mismatch");
    mu_assert(fabsf(data[5] - v5 / s3) < 1e-5f, "softmax 3d dim1 mismatch");
    mu_assert(fabsf(data[7] - v7 / s3) < 1e-5f, "softmax 3d dim1 mismatch");

    tensor_free(output);
    tensor_free(input);
    softmax->ops->destroy(softmax);
}

MU_TEST(test_softmax_forward_dim0) {
    Module *softmax = make_softmax(0);
    mu_check(softmax != NULL);

    i64 shape[] = {2, 2};
    float values[] = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor *input = make_input(FLOAT32, 2, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(softmax->ops->forward(softmax, &output, input) == TENSOR_OK);
    mu_check(output != NULL);

    const float *data = (const float *)output->storage->data_ptr;
    float e1 = (float)exp(1.0), e3 = (float)exp(3.0);
    float e2 = (float)exp(2.0), e4 = (float)exp(4.0);
    float s0 = e1 + e3;
    float s1 = e2 + e4;
    mu_assert(fabsf(data[0] - e1 / s0) < 1e-5f, "softmax col 0 row 0 mismatch");
    mu_assert(fabsf(data[2] - e3 / s0) < 1e-5f, "softmax col 0 row 1 mismatch");
    mu_assert(fabsf(data[1] - e2 / s1) < 1e-5f, "softmax col 1 row 0 mismatch");
    mu_assert(fabsf(data[3] - e4 / s1) < 1e-5f, "softmax col 1 row 1 mismatch");

    tensor_free(output);
    tensor_free(input);
    softmax->ops->destroy(softmax);
}

MU_TEST(test_softmax_forward_large_values) {
    Module *softmax = make_softmax(-1);
    mu_check(softmax != NULL);

    i64 shape[] = {2};
    float values[] = {1000.0f, 1000.0f};
    Tensor *input = make_input(FLOAT32, 1, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(softmax->ops->forward(softmax, &output, input) == TENSOR_OK);
    mu_check(output != NULL);

    const float *data = (const float *)output->storage->data_ptr;
    mu_assert(fabsf(data[0] - 0.5f) < 1e-5f, "softmax stable value 0 mismatch");
    mu_assert(fabsf(data[1] - 0.5f) < 1e-5f, "softmax stable value 1 mismatch");

    tensor_free(output);
    tensor_free(input);
    softmax->ops->destroy(softmax);
}

MU_TEST(test_softmax_forward_errors) {
    Module *softmax = make_softmax(5);
    mu_check(softmax != NULL);

    i64 shape[] = {2};
    float values[] = {1.0f, 2.0f};
    Tensor *input = make_input(FLOAT32, 1, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(softmax->ops->forward(softmax, NULL, input) == TENSOR_ERR_NULL_PTR);
    mu_check(softmax->ops->forward(softmax, &output, NULL) == TENSOR_ERR_NULL_PTR);
    mu_check(softmax->ops->forward(softmax, &output, input) == TENSOR_ERR_INVALID_DIM);
    mu_check(output == NULL);

    tensor_free(input);
    softmax->ops->destroy(softmax);

    Module *bool_softmax = make_softmax(-1);
    mu_check(bool_softmax != NULL);
    bool bool_values[] = {true, false};
    Tensor *bool_input = make_input(BOOL, 1, shape, bool_values, CPU);
    mu_check(bool_input != NULL);
    mu_check(bool_softmax->ops->forward(bool_softmax, &output, bool_input) == TENSOR_ERR_UNSUPPORTED);
    tensor_free(bool_input);
    bool_softmax->ops->destroy(bool_softmax);
}

MU_TEST_SUITE(test_suite_softmax) {
    MU_RUN_TEST(test_softmax_init);
    MU_RUN_TEST(test_softmax_forward_1d);
    MU_RUN_TEST(test_softmax_forward_2d_last_dim);
    MU_RUN_TEST(test_softmax_forward_3d);
    MU_RUN_TEST(test_softmax_forward_dim0);
    MU_RUN_TEST(test_softmax_forward_large_values);
    MU_RUN_TEST(test_softmax_forward_errors);
}

int main(void) {
    MU_RUN_SUITE(test_suite_softmax);
    MU_REPORT();
    return MU_EXIT_CODE;
}
