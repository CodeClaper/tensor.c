#include "minunit.h"
#include "tensor_core.h"
#include "nn/module.h"

static Module *make_linear(i64 in_features, i64 out_features, Device device) {
    ModuleArgs args = {0};
    args.linear.in_features = in_features;
    args.linear.out_features = out_features;
    args.linear.device = device;
    return module_create(MODULE_LINEAR, args);
}

static Tensor *make_input(i64 ndim, i64 *shape, DeviceType device_type) {
    Tensor *t = NULL;
    if (tensor_create(&t, FLOAT32, ndim, shape, device_type) != TENSOR_OK) return NULL;
    return t;
}

MU_TEST(test_linear_init) {
    Device cpu = {CPU, 0};
    Module *linear = make_linear(3, 4, cpu);

    mu_check(linear != NULL);
    mu_assert_int_eq(MODULE_LINEAR, (int)linear->type);
    mu_check(linear->ops != NULL);
    mu_check(linear->ops->forward != NULL);
    mu_check(linear->ops->destroy != NULL);
    mu_check(linear->impl != NULL);

    linear->ops->destroy(linear);
}

MU_TEST(test_linear_init_invalid_args) {
    Device cpu = {CPU, 0};
    Device metal = {METAL, 0};

    mu_check(make_linear(0, 4, cpu) == NULL);
    mu_check(make_linear(3, 0, cpu) == NULL);
    mu_check(make_linear(-1, 4, cpu) == NULL);
    mu_check(make_linear(3, 4, metal) == NULL);
}

MU_TEST(test_linear_forward) {
    Device cpu = {CPU, 0};
    Module *linear = make_linear(3, 4, cpu);
    mu_check(linear != NULL);

    i64 shape[] = {2, 3};
    float values[] = {1.0f, -2.0f, 0.5f, 0.0f, 1.5f, -1.0f};
    Tensor *input = NULL;
    mu_check(tensor_create_from_data(&input, FLOAT32, 2, shape, values, CPU) == TENSOR_OK);

    Tensor *output = NULL;
    mu_check(linear->ops->forward(linear, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(FLOAT32, (int)output->dtype);
    mu_assert_int_eq(2, (int)output->ndim);
    mu_assert_int_eq(2, (int)output->shape[0]);
    mu_assert_int_eq(4, (int)output->shape[1]);
    mu_assert_int_eq(8, (int)output->numel);

    const float *data = (const float *)output->storage->data_ptr;
    for (size_t i = 0; i < output->numel; ++i) {
        mu_assert_double_eq(0.0, data[i]);
    }

    tensor_free(output);
    tensor_free(input);
    linear->ops->destroy(linear);
}

MU_TEST(test_linear_forward_1d) {
    Device cpu = {CPU, 0};
    Module *linear = make_linear(3, 2, cpu);
    mu_check(linear != NULL);

    i64 shape[] = {3};
    Tensor *input = make_input(1, shape, CPU);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(linear->ops->forward(linear, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(1, (int)output->ndim);
    mu_assert_int_eq(2, (int)output->shape[0]);

    tensor_free(output);
    tensor_free(input);
    linear->ops->destroy(linear);
}

MU_TEST(test_linear_forward_errors) {
    Device cpu = {CPU, 0};
    Module *linear = make_linear(3, 4, cpu);
    mu_check(linear != NULL);

    i64 shape[] = {2, 5};
    Tensor *bad_input = make_input(2, shape, CPU);
    mu_check(bad_input != NULL);

    Tensor *output = NULL;
    mu_check(linear->ops->forward(linear, NULL, bad_input) == TENSOR_ERR_NULL_PTR);
    mu_check(linear->ops->forward(linear, &output, NULL) == TENSOR_ERR_NULL_PTR);
    mu_check(linear->ops->forward(linear, &output, bad_input) == TENSOR_ERR_SHAPE_MISMATCH);
    mu_check(output == NULL);

    tensor_free(bad_input);
    linear->ops->destroy(linear);
}

MU_TEST_SUITE(test_suite_linear) {
    MU_RUN_TEST(test_linear_init);
    MU_RUN_TEST(test_linear_init_invalid_args);
    MU_RUN_TEST(test_linear_forward);
    MU_RUN_TEST(test_linear_forward_1d);
    MU_RUN_TEST(test_linear_forward_errors);
}

int main(void) {
    MU_RUN_SUITE(test_suite_linear);
    MU_REPORT();
    return MU_EXIT_CODE;
}
