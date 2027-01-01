#include "minunit.h"
#include "tensor_core.h"
#include "nn/module.h"
#include <math.h>

static Module *make_relu(bool inplace) {
    ModuleArgs args = {0};
    args.relu.inplace = inplace;
    return module_create(MODULE_RELU, args);
}

static Tensor *make_input(DType dtype, i64 ndim, i64 *shape,
                          const void *data, DeviceType device_type) {
    Tensor *t = NULL;
    if (tensor_create_from_data(&t, dtype, ndim, shape, data, device_type) != TENSOR_OK) {
        return NULL;
    }
    return t;
}

MU_TEST(test_relu_init) {
    Module *relu = make_relu(false);

    mu_check(relu != NULL);
    mu_assert_int_eq(MODULE_RELU, (int)relu->type);
    mu_check(relu->ops != NULL);
    mu_check(relu->ops->forward != NULL);
    mu_check(relu->ops->destroy != NULL);
    mu_check(relu->impl != NULL);

    relu->ops->destroy(relu);
}

MU_TEST(test_relu_forward) {
    Module *relu = make_relu(false);
    mu_check(relu != NULL);

    i64 shape[] = {2, 2};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    Tensor *input = make_input(FLOAT32, 2, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(relu->ops->forward(relu, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(FLOAT32, (int)output->dtype);
    mu_assert_int_eq(2, (int)output->ndim);
    mu_assert_int_eq(2, (int)output->shape[0]);
    mu_assert_int_eq(2, (int)output->shape[1]);

    const float *data = (const float *)output->storage->data_ptr;
    mu_assert_double_eq(0.0, data[0]);
    mu_assert_double_eq(0.0, data[1]);
    mu_assert_double_eq(3.5, data[2]);
    mu_assert_double_eq(0.0, data[3]);

    tensor_free(output);
    tensor_free(input);
    relu->ops->destroy(relu);
}

MU_TEST(test_relu_forward_3d) {
    Module *relu = make_relu(false);
    mu_check(relu != NULL);

    i64 shape[] = {2, 1, 2};
    float values[] = {-1.0f, 2.0f, 0.5f, -3.0f};
    Tensor *input = make_input(FLOAT32, 3, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(relu->ops->forward(relu, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(3, (int)output->ndim);
    mu_assert_int_eq(2, (int)output->shape[0]);
    mu_assert_int_eq(1, (int)output->shape[1]);
    mu_assert_int_eq(2, (int)output->shape[2]);

    const float *data = (const float *)output->storage->data_ptr;
    mu_assert_double_eq(0.0, data[0]);
    mu_assert_double_eq(2.0, data[1]);
    mu_assert_double_eq(0.5, data[2]);
    mu_assert_double_eq(0.0, data[3]);

    tensor_free(output);
    tensor_free(input);
    relu->ops->destroy(relu);
}

MU_TEST(test_relu_forward_inplace) {
    Module *relu = make_relu(true);
    mu_check(relu != NULL);

    i64 shape[] = {4};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    Tensor *input = make_input(FLOAT32, 1, shape, values, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(relu->ops->forward(relu, &output, input) == TENSOR_OK);
    mu_check(output == input);
    const float *data = (const float *)output->storage->data_ptr;
    mu_assert_double_eq(0.0, data[0]);
    mu_assert_double_eq(0.0, data[1]);
    mu_assert_double_eq(3.5, data[2]);
    mu_assert_double_eq(0.0, data[3]);

    tensor_free(output);
    relu->ops->destroy(relu);
}

MU_TEST(test_relu_forward_errors) {
    Module *relu = make_relu(false);
    mu_check(relu != NULL);

    i64 shape[] = {2};
    bool values[] = {true, false};
    Tensor *bool_input = make_input(BOOL, 1, shape, values, CPU);
    mu_check(bool_input != NULL);

    Tensor *output = NULL;
    mu_check(relu->ops->forward(relu, NULL, bool_input) == TENSOR_ERR_NULL_PTR);
    mu_check(relu->ops->forward(relu, &output, NULL) == TENSOR_ERR_NULL_PTR);
    mu_check(relu->ops->forward(relu, &output, bool_input) == TENSOR_ERR_UNSUPPORTED);
    mu_check(output == NULL);

    tensor_free(bool_input);
    relu->ops->destroy(relu);
}

MU_TEST_SUITE(test_suite_relu) {
    MU_RUN_TEST(test_relu_init);
    MU_RUN_TEST(test_relu_forward);
    MU_RUN_TEST(test_relu_forward_3d);
    MU_RUN_TEST(test_relu_forward_inplace);
    MU_RUN_TEST(test_relu_forward_errors);
}

int main(void) {
    MU_RUN_SUITE(test_suite_relu);
    MU_REPORT();
    return MU_EXIT_CODE;
}
