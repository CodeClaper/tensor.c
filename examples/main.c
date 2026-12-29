#include <stdio.h>
#include <string.h>
#include "tensor_core.h"
#include "tensor_io.h"
#include "tensor_view.h"
#include "nn/nn.h"

static void fill_float_tensor(Tensor *tensor, const float *values, size_t count) {
    memcpy(tensor->storage->data_ptr, values, count * sizeof(float));
}

static int run_nn_demo(void) {
    Device cpu = {CPU, 0};
    int rc = 1;

    Tensor *input = NULL;
    Tensor *hidden_pre = NULL;
    Tensor *hidden = NULL;
    Tensor *logits = NULL;
    Tensor *probs = NULL;
    Tensor *sigmoid_out = NULL;
    Tensor *conv_input = NULL;
    Tensor *conv_out = NULL;

    Linear linear1 = {0};
    Module linear1_module = {0};
    Linear linear2 = {0};
    Module linear2_module = {0};
    ReLU relu = {0};
    Module relu_module = {0};
    Sigmoid sigmoid = {0};
    Module sigmoid_module = {0};
    Softmax softmax = {0};
    Module softmax_module = {0};
    Conv2D conv = {0};
    Module conv_module = {0};

    i64 input_shape[] = {2, 3};
    float input_values[] = {1.0f, -2.0f, 0.5f, 0.0f, 1.5f, -1.0f};
    if (tensor_create_from_data(&input, FLOAT32, 2, input_shape, input_values, CPU) != TENSOR_OK) {
        goto cleanup;
    }

    if (linear_init(&linear1, &linear1_module, 3, 4, cpu) != TENSOR_OK) goto cleanup;
    if (linear_init(&linear2, &linear2_module, 4, 2, cpu) != TENSOR_OK) goto cleanup;
    if (relu_init(&relu, &relu_module) != TENSOR_OK) goto cleanup;
    if (sigmoid_init(&sigmoid, &sigmoid_module) != TENSOR_OK) goto cleanup;
    if (softmax_init(&softmax, &softmax_module, -1) != TENSOR_OK) goto cleanup;

    float l1_weight[] = {
        0.5f, -0.2f, 0.1f,
        -0.3f, 0.8f, 0.2f,
        0.1f, 0.4f, -0.6f,
        0.7f, -0.5f, 0.3f
    };
    float l1_bias[] = {0.1f, -0.1f, 0.0f, 0.2f};
    float l2_weight[] = {
        0.4f, 0.2f, -0.3f, 0.5f,
        -0.2f, 0.6f, 0.4f, -0.1f
    };
    float l2_bias[] = {0.0f, 0.1f};
    fill_float_tensor(linear1.weight, l1_weight, 12);
    fill_float_tensor(linear1.bias, l1_bias, 4);
    fill_float_tensor(linear2.weight, l2_weight, 8);
    fill_float_tensor(linear2.bias, l2_bias, 2);

    if (module_forward(&linear1_module, &hidden_pre, input) != TENSOR_OK) goto cleanup;
    if (module_forward(&relu_module, &hidden, hidden_pre) != TENSOR_OK) goto cleanup;
    if (module_forward(&linear2_module, &logits, hidden) != TENSOR_OK) goto cleanup;
    if (module_forward(&softmax_module, &probs, logits) != TENSOR_OK) goto cleanup;
    if (module_forward(&sigmoid_module, &sigmoid_out, logits) != TENSOR_OK) goto cleanup;

    printf("\nMLP (Linear -> ReLU -> Linear -> Softmax) output =\n");
    if (tensor_print_data(probs) != TENSOR_OK) goto cleanup;
    printf("\nSigmoid(logits) =\n");
    if (tensor_print_data(sigmoid_out) != TENSOR_OK) goto cleanup;

    i64 conv_shape[] = {1, 1, 3, 3};
    float conv_values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
    if (tensor_create_from_data(&conv_input, FLOAT32, 4, conv_shape, conv_values, CPU) != TENSOR_OK) {
        goto cleanup;
    }
    if (conv2d_init(&conv, &conv_module, 1, 1, 2, 2, 1, 1, 0, 0, cpu) != TENSOR_OK) goto cleanup;
    float conv_weight[] = {1.0f, 0.0f, 0.0f, 1.0f};
    float conv_bias[] = {0.5f};
    fill_float_tensor(conv.weight, conv_weight, 4);
    fill_float_tensor(conv.bias, conv_bias, 1);
    if (module_forward(&conv_module, &conv_out, conv_input) != TENSOR_OK) goto cleanup;

    printf("\nConv2D output =\n");
    if (tensor_print_data(conv_out) != TENSOR_OK) goto cleanup;

    rc = 0;

cleanup:
    tensor_free(conv_out);
    tensor_free(conv_input);
    tensor_free(sigmoid_out);
    tensor_free(probs);
    tensor_free(logits);
    tensor_free(hidden);
    tensor_free(hidden_pre);
    tensor_free(input);
    module_destroy(&conv_module);
    module_destroy(&softmax_module);
    module_destroy(&sigmoid_module);
    module_destroy(&relu_module);
    module_destroy(&linear2_module);
    module_destroy(&linear1_module);
    return rc;
}

int main(void) {
    i64 shape[] = {2, 3};

    Tensor *a = NULL;
    Tensor *b = NULL;
    Tensor *t = NULL;
    if (tensor_create_zeros(&a, FLOAT32, 2, shape, CPU) != TENSOR_OK ||
        tensor_create_randn(&b, FLOAT32, 2, shape, CPU) != TENSOR_OK) {
        fprintf(stderr, "failed to allocate tensors\n");
        tensor_free(a);
        tensor_free(b);
        return 1;
    }

    for (i64 i = 0; i < shape[0]; ++i) {
        for (i64 j = 0; j < shape[1]; ++j) {
            i64 idx[] = {i, j};
            float value = (float)(i * shape[1] + j + 1);
            if (tensor_set_ptr(a, idx, &value) != TENSOR_OK) {
                fprintf(stderr, "failed to set tensor element\n");
                tensor_free(b);
                tensor_free(a);
                return 1;
            }
        }
    }

    if (tensor_transpose(&t, b, 0, 1) != TENSOR_OK) {
        fprintf(stderr, "failed to transpose tensor\n");
        tensor_free(b);
        tensor_free(a);
        return 1;
    }

    printf("a =\n");
    tensor_print_data(a);
    printf("\nb (random) =\n");
    tensor_print_data(b);
    printf("\nb^T =\n");
    tensor_print_data(t);

    tensor_free(t);
    tensor_free(b);
    tensor_free(a);

    if (run_nn_demo() != 0) {
        fprintf(stderr, "failed to run nn demo\n");
        return 1;
    }
    return 0;
}
