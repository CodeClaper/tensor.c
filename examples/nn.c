#include <stdio.h>
#include "tensor_core.h"
#include "tensor_io.h"
#include "nn/module.h"

int main(void) {
    Device cpu = {CPU, 0};
    int rc = 1;

    Tensor *input = NULL;
    Tensor *linear_out = NULL;
    Tensor *relu_out = NULL;
    Tensor *softmax_out = NULL;

    Module linear = {0};
    Module relu = {0};
    Module softmax = {0};

    i64 shape[] = {2, 3};
    float values[] = {1.0f, -2.0f, 0.5f, 0.0f, 1.5f, -1.0f};
    if (tensor_create_from_data(&input, FLOAT32, 2, shape, values, CPU) != TENSOR_OK) {
        goto cleanup;
    }

    ModuleArgs linear_args = {0};
    linear_args.linear.in_features = 3;
    linear_args.linear.out_features = 4;
    linear_args.linear.device = cpu;
    linear = module_create(MODULE_LINEAR, linear_args);
    if (!linear.ops) goto cleanup;

    ModuleArgs relu_args = {0};
    relu = module_create(MODULE_RELU, relu_args);
    if (!relu.ops) goto cleanup;

    ModuleArgs softmax_args = {0};
    softmax_args.softmax.dim = -1;
    softmax = module_create(MODULE_SOFTMAX, softmax_args);
    if (!softmax.ops) goto cleanup;

    if (linear.ops->forward(&linear, &linear_out, input) != TENSOR_OK) goto cleanup;
    if (relu.ops->forward(&relu, &relu_out, linear_out) != TENSOR_OK) goto cleanup;
    if (softmax.ops->forward(&softmax, &softmax_out, relu_out) != TENSOR_OK) goto cleanup;

    printf("Linear -> ReLU -> Softmax output =\n");
    if (tensor_print_data(softmax_out) != TENSOR_OK) goto cleanup;

    rc = 0;

cleanup:
    tensor_free(softmax_out);
    tensor_free(relu_out);
    tensor_free(linear_out);
    tensor_free(input);
    if (softmax.ops) softmax.ops->destroy(&softmax);
    if (relu.ops) relu.ops->destroy(&relu);
    if (linear.ops) linear.ops->destroy(&linear);
    return rc;
}
