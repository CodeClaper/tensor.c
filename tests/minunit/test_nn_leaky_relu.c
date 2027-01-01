#include "minunit.h"
#include "tensor_core.h"
#include "nn/module.h"
#include <math.h>

static Module *make_leaky_relu(float negative_slope, bool inplace) {
    ModuleArgs args = {0};
    args.leaky_relu.negative_slope = negative_slope;
    args.leaky_relu.inplace = inplace;
    return module_create(MODULE_LEAKY_RELU, args);
}

static Tensor *make_input(i64 ndim, i64 *shape, const float *values) {
    Tensor *t = NULL;
    if (tensor_create_from_data(&t, FLOAT32, ndim, shape, values, CPU) != TENSOR_OK) {
        return NULL;
    }
    return t;
}

MU_TEST(test_leaky_relu_init) {
    Module *leaky_relu = make_leaky_relu(0.01f, false);

    mu_check(leaky_relu != NULL);
    mu_assert_int_eq(MODULE_LEAKY_RELU, (int)leaky_relu->type);
    mu_check(leaky_relu->ops != NULL);
    mu_check(leaky_relu->ops->forward != NULL);
    mu_check(leaky_relu->ops->destroy != NULL);
    mu_check(leaky_relu->impl != NULL);

    leaky_relu->ops->destroy(leaky_relu);
}

MU_TEST(test_leaky_relu_forward) {
    Module *leaky_relu = make_leaky_relu(0.1f, false);
    mu_check(leaky_relu != NULL);

    i64 shape[] = {2, 2};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    Tensor *input = make_input(2, shape, values);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(leaky_relu->ops->forward(leaky_relu, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(FLOAT32, (int)output->dtype);
    mu_assert_int_eq(2, (int)output->ndim);
    mu_assert_int_eq(2, (int)output->shape[0]);
    mu_assert_int_eq(2, (int)output->shape[1]);

    const float *data = (const float *)output->storage->data_ptr;
    mu_check(fabsf(data[0] - (-0.2f)) < 1e-6f);
    mu_check(fabsf(data[1] - 0.0f) < 1e-6f);
    mu_check(fabsf(data[2] - 3.5f) < 1e-6f);
    mu_check(fabsf(data[3] - (-0.05f)) < 1e-6f);

    tensor_free(output);
    tensor_free(input);
    leaky_relu->ops->destroy(leaky_relu);
}

MU_TEST(test_leaky_relu_forward_inplace) {
    Module *leaky_relu = make_leaky_relu(0.1f, true);
    mu_check(leaky_relu != NULL);

    i64 shape[] = {4};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    Tensor *input = make_input(1, shape, values);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(leaky_relu->ops->forward(leaky_relu, &output, input) == TENSOR_OK);
    mu_check(output == input);

    const float *data = (const float *)output->storage->data_ptr;
    mu_check(fabsf(data[0] - (-0.2f)) < 1e-6f);
    mu_check(fabsf(data[1] - 0.0f) < 1e-6f);
    mu_check(fabsf(data[2] - 3.5f) < 1e-6f);
    mu_check(fabsf(data[3] - (-0.05f)) < 1e-6f);

    tensor_free(output);
    leaky_relu->ops->destroy(leaky_relu);
}

MU_TEST(test_leaky_relu_forward_errors) {
    Module *leaky_relu = make_leaky_relu(0.01f, false);
    mu_check(leaky_relu != NULL);

    i64 shape[] = {2};
    bool values[] = {true, false};
    Tensor *bool_input = NULL;
    mu_check(tensor_create_from_data(&bool_input, BOOL, 1, shape, values, CPU) == TENSOR_OK);
    mu_check(bool_input != NULL);

    Tensor *output = NULL;
    mu_check(leaky_relu->ops->forward(leaky_relu, NULL, bool_input) == TENSOR_ERR_NULL_PTR);
    mu_check(leaky_relu->ops->forward(leaky_relu, &output, NULL) == TENSOR_ERR_NULL_PTR);
    mu_check(leaky_relu->ops->forward(leaky_relu, &output, bool_input) == TENSOR_ERR_UNSUPPORTED);
    mu_check(output == NULL);

    tensor_free(bool_input);
    leaky_relu->ops->destroy(leaky_relu);
}

MU_TEST_SUITE(test_suite_leaky_relu) {
    MU_RUN_TEST(test_leaky_relu_init);
    MU_RUN_TEST(test_leaky_relu_forward);
    MU_RUN_TEST(test_leaky_relu_forward_inplace);
    MU_RUN_TEST(test_leaky_relu_forward_errors);
}

int main(void) {
    MU_RUN_SUITE(test_suite_leaky_relu);
    MU_REPORT();
    return MU_EXIT_CODE;
}
