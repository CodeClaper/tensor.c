#include "minunit.h"
#include "tensor_core.h"
#include "nn/module.h"
#include <math.h>

static Module *make_linear(i64 in_features, i64 out_features) {
    Device cpu = {CPU, 0};
    ModuleArgs args = {0};
    args.linear.in_features = in_features;
    args.linear.out_features = out_features;
    args.linear.device = cpu;
    return module_create(MODULE_LINEAR, args);
}

static Module *make_relu(void) {
    ModuleArgs args = {0};
    return module_create(MODULE_RELU, args);
}

static Module *make_relu_inplace(void) {
    ModuleArgs args = {0};
    args.relu.inplace = true;
    return module_create(MODULE_RELU, args);
}

static Module *make_softmax(i32 dim) {
    ModuleArgs args = {0};
    args.softmax.dim = dim;
    return module_create(MODULE_SOFTMAX, args);
}

static Module *make_sequential(Module **modules, i64 count) {
    ModuleArgs args = {0};
    args.sequential.modules = modules;
    args.sequential.count = count;
    return module_create(MODULE_SEQUENTIAL, args);
}

static Tensor *make_input(i64 ndim, i64 *shape, const float *values) {
    Tensor *t = NULL;
    if (tensor_create_from_data(&t, FLOAT32, ndim, shape, values, CPU) != TENSOR_OK) {
        return NULL;
    }
    return t;
}

MU_TEST(test_sequential_init) {
    Module *modules[2] = {make_relu(), make_softmax(-1)};
    mu_check(modules[0] != NULL);
    mu_check(modules[1] != NULL);

    Module *sequential = make_sequential(modules, 2);
    mu_check(sequential != NULL);
    mu_assert_int_eq(MODULE_SEQUENTIAL, (int)sequential->type);
    mu_check(sequential->ops != NULL);
    mu_check(sequential->ops->forward != NULL);
    mu_check(sequential->ops->destroy != NULL);
    mu_check(sequential->impl != NULL);

    sequential->ops->destroy(sequential);
}

MU_TEST(test_sequential_init_invalid_args) {
    Module *relu = make_relu();
    mu_check(relu != NULL);

    Module *modules[1] = {relu};
    mu_check(make_sequential(NULL, 1) == NULL);
    mu_check(make_sequential(modules, 0) == NULL);
    mu_check(make_sequential(modules, -1) == NULL);

    Module *bad_modules[1] = {NULL};
    mu_check(make_sequential(bad_modules, 1) == NULL);

    relu->ops->destroy(relu);
}

MU_TEST(test_sequential_forward) {
    Module *modules[3] = {
        make_linear(3, 4),
        make_relu(),
        make_softmax(-1),
    };
    mu_check(modules[0] != NULL);
    mu_check(modules[1] != NULL);
    mu_check(modules[2] != NULL);

    Module *sequential = make_sequential(modules, 3);
    mu_check(sequential != NULL);

    i64 shape[] = {2, 3};
    float values[] = {1.0f, -2.0f, 0.5f, 0.0f, 1.5f, -1.0f};
    Tensor *input = make_input(2, shape, values);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(sequential->ops->forward(sequential, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_assert_int_eq(FLOAT32, (int)output->dtype);
    mu_assert_int_eq(2, (int)output->ndim);
    mu_assert_int_eq(2, (int)output->shape[0]);
    mu_assert_int_eq(4, (int)output->shape[1]);
    mu_assert_int_eq(8, (int)output->numel);

    const float *data = (const float *)output->storage->data_ptr;
    for (size_t i = 0; i < output->numel; ++i) {
        mu_assert(fabsf(data[i] - 0.25f) < 1e-5f, "sequential output mismatch");
    }

    tensor_free(output);
    tensor_free(input);
    sequential->ops->destroy(sequential);
}

MU_TEST(test_sequential_forward_errors) {
    Module *modules[2] = {make_linear(3, 4), make_relu()};
    mu_check(modules[0] != NULL);
    mu_check(modules[1] != NULL);

    Module *sequential = make_sequential(modules, 2);
    mu_check(sequential != NULL);

    i64 bad_shape[] = {2, 5};
    float values[10] = {0};
    Tensor *bad_input = make_input(2, bad_shape, values);
    mu_check(bad_input != NULL);

    Tensor *output = NULL;
    mu_check(sequential->ops->forward(sequential, NULL, bad_input) == TENSOR_ERR_NULL_PTR);
    mu_check(sequential->ops->forward(sequential, &output, NULL) == TENSOR_ERR_NULL_PTR);
    mu_check(sequential->ops->forward(sequential, &output, bad_input) == TENSOR_ERR_SHAPE_MISMATCH);
    mu_check(output == NULL);

    tensor_free(bad_input);
    sequential->ops->destroy(sequential);
}

MU_TEST(test_sequential_forward_inplace_child) {
    Module *modules[2] = {make_relu_inplace(), make_relu()};
    mu_check(modules[0] != NULL);
    mu_check(modules[1] != NULL);

    Module *sequential = make_sequential(modules, 2);
    mu_check(sequential != NULL);

    i64 shape[] = {4};
    float values[] = {-2.0f, 0.0f, 3.5f, -0.5f};
    Tensor *input = make_input(1, shape, values);
    mu_check(input != NULL);

    Tensor *output = NULL;
    mu_check(sequential->ops->forward(sequential, &output, input) == TENSOR_OK);
    mu_check(output != NULL);
    mu_check(output != input);

    const float *data = (const float *)output->storage->data_ptr;
    mu_assert_double_eq(0.0, data[0]);
    mu_assert_double_eq(0.0, data[1]);
    mu_assert_double_eq(3.5, data[2]);
    mu_assert_double_eq(0.0, data[3]);

    tensor_free(output);
    tensor_free(input);
    sequential->ops->destroy(sequential);
}

MU_TEST_SUITE(test_suite_sequential) {
    MU_RUN_TEST(test_sequential_init);
    MU_RUN_TEST(test_sequential_init_invalid_args);
    MU_RUN_TEST(test_sequential_forward);
    MU_RUN_TEST(test_sequential_forward_errors);
    MU_RUN_TEST(test_sequential_forward_inplace_child);
}

int main(void) {
    MU_RUN_SUITE(test_suite_sequential);
    MU_REPORT();
    return MU_EXIT_CODE;
}
