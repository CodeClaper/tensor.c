#include "minunit.h"
#include "tensor_core.h"
#include "tensor_view.h"
#include "tensor_utils.h"
#include "nn/nn.h"
#include <cuda_runtime.h>
#include <stdlib.h>

static bool fill_float(Tensor *tensor, const float *values, size_t count) {
    if (!tensor || !tensor->storage || count * sizeof(float) > tensor->storage->bytes) {
        return false;
    }
    if (tensor->device.type == CPU) {
        memcpy((char *)tensor->storage->data_ptr + tensor->offset * sizeof(float),
               values, count * sizeof(float));
        return true;
    }
    return cudaMemcpy((char *)tensor->storage->data_ptr + tensor->offset * sizeof(float),
                      values, count * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}

static bool tensor_matches_float(Tensor *tensor, const float *expected,
                                 size_t count, float tolerance) {
    if (!tensor || tensor->numel != count) return false;
    float *actual = (float *)malloc(count * sizeof(float));
    if (!actual) return false;

    bool copied;
    if (tensor->device.type == CPU) {
        memcpy(actual, (const char *)tensor->storage->data_ptr + tensor->offset * sizeof(float),
               count * sizeof(float));
        copied = true;
    } else {
        copied = cudaMemcpy(actual,
                            (const char *)tensor->storage->data_ptr + tensor->offset * sizeof(float),
                            count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    bool matches = copied;
    for (size_t i = 0; matches && i < count; ++i) {
        if (fabsf(actual[i] - expected[i]) > tolerance) matches = false;
    }
    free(actual);
    return matches;
}

MU_TEST(test_linear_init_cpu) {
    Linear linear = {0};
    Module module = {0};
    Device cpu = {CPU, 0};

    mu_assert_int_eq(TENSOR_OK, linear_init(&linear, &module, 3, 2, cpu));
    mu_check(linear.weight != NULL);
    mu_check(linear.bias != NULL);
    mu_check(module.ops != NULL);
    mu_check(module.impl == &linear);
    mu_assert_int_eq(2, (int)linear.weight->ndim);
    mu_assert_int_eq(2, (int)linear.weight->shape[0]);
    mu_assert_int_eq(3, (int)linear.weight->shape[1]);
    mu_assert_int_eq(1, (int)linear.bias->ndim);
    mu_assert_int_eq(2, (int)linear.bias->shape[0]);
    mu_assert_int_eq(FLOAT32, (int)linear.weight->dtype);
    mu_assert_int_eq(FLOAT32, (int)linear.bias->dtype);
    mu_assert_int_eq(CPU, (int)linear.weight->device.type);
    mu_assert_int_eq(CPU, (int)linear.bias->device.type);
    mu_assert_int_eq(1, linear.weight->storage->ref_count);
    mu_assert_int_eq(1, linear.bias->storage->ref_count);

    float *w = (float *)linear.weight->storage->data_ptr;
    float *b = (float *)linear.bias->storage->data_ptr;
    for (int i = 0; i < 6; ++i) mu_check(w[i] == 0.0f);
    for (int i = 0; i < 2; ++i) mu_check(b[i] == 0.0f);

    module_destroy(&module);
    mu_check(linear.weight == NULL);
    mu_check(linear.bias == NULL);
    mu_check(module.ops == NULL);
    mu_check(module.impl == NULL);
}

MU_TEST(test_linear_init_invalid) {
    Linear linear = {0};
    Module module = {0};
    Device cpu = {CPU, 0};
    Device metal = {METAL, 0};

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, linear_init(NULL, &module, 2, 2, cpu));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, linear_init(&linear, NULL, 2, 2, cpu));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, linear_init(&linear, &module, 0, 2, cpu));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, linear_init(&linear, &module, 2, -1, cpu));
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, linear_init(&linear, &module, 2, 2, metal));
    mu_check(linear.weight == NULL);
    mu_check(linear.bias == NULL);
}

MU_TEST(test_linear_forward_cpu_2d) {
    Linear linear = {0};
    Module module = {0};
    Device cpu = {CPU, 0};
    mu_assert_int_eq(TENSOR_OK, linear_init(&linear, &module, 2, 2, cpu));

    float weight[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float bias[] = {0.5f, -0.5f};
    mu_check(fill_float(linear.weight, weight, 4));
    mu_check(fill_float(linear.bias, bias, 2));

    i64 input_shape[] = {2, 2};
    float input_values[] = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor *input = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&input, FLOAT32, 2, input_shape,
                                             input_values, CPU));

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, module_forward(&module, &out, input));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);
    mu_assert_int_eq(CPU, (int)out->device.type);

    float expected[] = {5.5f, 10.5f, 11.5f, 24.5f};
    mu_check(tensor_matches_float(out, expected, 4, 1e-5f));
    float original[] = {1.0f, 2.0f, 3.0f, 4.0f};
    mu_check(tensor_matches_float(input, original, 4, 1e-6f));

    tensor_free(out);
    tensor_free(input);
    module_destroy(&module);
}

MU_TEST(test_linear_forward_1d_and_3d) {
    Linear linear = {0};
    Module module = {0};
    Device cpu = {CPU, 0};
    mu_assert_int_eq(TENSOR_OK, linear_init(&linear, &module, 3, 2, cpu));

    float weight[] = {1.0f, 0.0f, -1.0f, 0.0f, 2.0f, 1.0f};
    float bias[] = {0.5f, -1.0f};
    mu_check(fill_float(linear.weight, weight, 6));
    mu_check(fill_float(linear.bias, bias, 2));

    i64 shape_1d[] = {3};
    float input_1d_values[] = {1.0f, 2.0f, 3.0f};
    Tensor *input_1d = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&input_1d, FLOAT32, 1, shape_1d,
                                             input_1d_values, CPU));
    Tensor *out_1d = NULL;
    mu_assert_int_eq(TENSOR_OK, linear_forward(&linear, &out_1d, input_1d));
    mu_check(out_1d != NULL);
    mu_assert_int_eq(1, (int)out_1d->ndim);
    mu_assert_int_eq(2, (int)out_1d->shape[0]);
    float expected_1d[] = {-1.5f, 6.0f};
    mu_check(tensor_matches_float(out_1d, expected_1d, 2, 1e-5f));

    i64 shape_3d[] = {2, 1, 3};
    float input_3d_values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    Tensor *input_3d = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&input_3d, FLOAT32, 3, shape_3d,
                                             input_3d_values, CPU));
    Tensor *out_3d = NULL;
    mu_assert_int_eq(TENSOR_OK, module_forward(&module, &out_3d, input_3d));
    mu_check(out_3d != NULL);
    mu_assert_int_eq(3, (int)out_3d->ndim);
    mu_assert_int_eq(2, (int)out_3d->shape[0]);
    mu_assert_int_eq(1, (int)out_3d->shape[1]);
    mu_assert_int_eq(2, (int)out_3d->shape[2]);
    float expected_3d[] = {-1.5f, 6.0f, -1.5f, 15.0f};
    mu_check(tensor_matches_float(out_3d, expected_3d, 4, 1e-5f));

    tensor_free(out_3d);
    tensor_free(input_3d);
    tensor_free(out_1d);
    tensor_free(input_1d);
    module_destroy(&module);
}

MU_TEST(test_linear_forward_without_bias) {
    i64 weight_shape[] = {2, 2};
    float weight_values[] = {2.0f, 0.0f, 0.0f, 3.0f};
    Tensor *weight = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&weight, FLOAT32, 2, weight_shape,
                                             weight_values, CPU));
    Linear linear = {weight, NULL};

    i64 input_shape[] = {2};
    float input_values[] = {4.0f, 5.0f};
    Tensor *input = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&input, FLOAT32, 1, input_shape,
                                             input_values, CPU));

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, linear_forward(&linear, &out, input));
    float expected[] = {8.0f, 15.0f};
    mu_check(tensor_matches_float(out, expected, 2, 1e-5f));

    tensor_free(out);
    tensor_free(input);
    tensor_free(weight);
}

MU_TEST(test_linear_forward_cuda) {
    Linear linear = {0};
    Module module = {0};
    Device cuda = {CUDA, 0};
    Device cpu = {CPU, 0};
    mu_assert_int_eq(TENSOR_OK, linear_init(&linear, &module, 2, 2, cuda));
    mu_assert_int_eq(CUDA, (int)linear.weight->device.type);
    mu_assert_int_eq(CUDA, (int)linear.bias->device.type);

    float weight[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float bias[] = {0.5f, -0.5f};
    mu_check(fill_float(linear.weight, weight, 4));
    mu_check(fill_float(linear.bias, bias, 2));

    i64 input_shape[] = {2, 2};
    float input_values[] = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor *cpu_input = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&cpu_input, FLOAT32, 2, input_shape,
                                             input_values, CPU));
    Tensor *cuda_input = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&cuda_input, cpu_input, cuda));

    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, module_forward(&module, &out, cuda_input));
    mu_check(out != NULL);
    mu_assert_int_eq(CUDA, (int)out->device.type);
    mu_assert_int_eq(CUDA, (int)out->storage->device.type);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);

    float expected[] = {5.5f, 10.5f, 11.5f, 24.5f};
    mu_check(tensor_matches_float(out, expected, 4, 1e-5f));

    Tensor *back = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&back, out, cpu));
    mu_check(tensor_matches_float(back, expected, 4, 1e-5f));

    tensor_free(back);
    tensor_free(out);
    tensor_free(cuda_input);
    tensor_free(cpu_input);
    module_destroy(&module);
}

MU_TEST(test_linear_float16_bfloat16) {
    DType dtypes[] = {FLOAT16, BFLOAT16};
    i64 weight_shape[] = {2, 2};
    float weight_values[] = {1.0f, 0.0f, 0.0f, 1.0f};
    float bias_values[] = {0.5f, -0.5f};
    i64 bias_shape[] = {2};
    i64 input_shape[] = {2};
    float input_values[] = {2.0f, 4.0f};
    float expected[] = {2.5f, 3.5f};

    for (size_t d = 0; d < 2; ++d) {
        DType dtype = dtypes[d];
        u16 weight_raw[4];
        u16 bias_raw[2];
        for (size_t i = 0; i < 4; ++i) {
            weight_raw[i] = dtype == FLOAT16
                ? float_to_f16(weight_values[i])
                : float_to_bf16(weight_values[i]);
        }
        for (size_t i = 0; i < 2; ++i) {
            bias_raw[i] = dtype == FLOAT16
                ? float_to_f16(bias_values[i])
                : float_to_bf16(bias_values[i]);
        }

        u16 input_raw[2];
        for (size_t i = 0; i < 2; ++i) {
            input_raw[i] = dtype == FLOAT16
                ? float_to_f16(input_values[i])
                : float_to_bf16(input_values[i]);
        }

        Tensor *weight = NULL;
        Tensor *bias = NULL;
        Tensor *input = NULL;
        mu_assert_int_eq(TENSOR_OK,
                         tensor_create_from_data(&weight, dtype, 2, weight_shape,
                                                 weight_raw, CPU));
        mu_assert_int_eq(TENSOR_OK,
                         tensor_create_from_data(&bias, dtype, 1, bias_shape,
                                                 bias_raw, CPU));
        mu_assert_int_eq(TENSOR_OK,
                         tensor_create_from_data(&input, dtype, 1, input_shape,
                                                 input_raw, CPU));
        Linear linear = {weight, bias};
        Tensor *out = NULL;
        mu_assert_int_eq(TENSOR_OK, linear_forward(&linear, &out, input));
        mu_check(out != NULL);
        mu_assert_int_eq((int)dtype, (int)out->dtype);
        mu_assert_int_eq(2, (int)out->numel);
        for (size_t i = 0; i < 2; ++i) {
            float actual = dtype == FLOAT16
                ? f16_to_float(((u16 *)out->storage->data_ptr)[i])
                : bf16_to_float(((u16 *)out->storage->data_ptr)[i]);
            mu_check(fabsf(actual - expected[i]) < 0.01f + 0.01f * fabsf(expected[i]));
        }
        tensor_free(out);
        tensor_free(input);
        tensor_free(bias);
        tensor_free(weight);
    }
}

MU_TEST(test_linear_empty_input) {
    Linear linear = {0};
    Module module = {0};
    Device cpu = {CPU, 0};
    mu_assert_int_eq(TENSOR_OK, linear_init(&linear, &module, 3, 2, cpu));

    i64 input_shape[] = {0, 3};
    Tensor *input = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create(&input, FLOAT32, 2, input_shape, CPU));
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, module_forward(&module, &out, input));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(0, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(0, (int)out->numel);
    mu_assert_int_eq(FLOAT32, (int)out->dtype);

    tensor_free(out);
    tensor_free(input);
    module_destroy(&module);
}

MU_TEST(test_linear_invalid_args) {
    Linear linear = {0};
    Module module = {0};
    Device cpu = {CPU, 0};
    mu_assert_int_eq(TENSOR_OK, linear_init(&linear, &module, 3, 2, cpu));

    i64 input_shape[] = {3};
    float input_values[] = {1.0f, 2.0f, 3.0f};
    Tensor *input = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&input, FLOAT32, 1, input_shape,
                                             input_values, CPU));

    Tensor *out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, linear_forward(NULL, &out, input));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, linear_forward(&linear, NULL, input));
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, linear_forward(&linear, &out, NULL));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, module_forward(NULL, &out, input));
    mu_check(out == NULL);
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, module_forward(&module, NULL, input));

    i64 bad_shape[] = {2};
    Tensor *bad_input = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&bad_input, FLOAT32, 1, bad_shape,
                                             input_values, CPU));
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, linear_forward(&linear, &out, bad_input));
    mu_check(out == NULL);

    Tensor *scalar_input = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_create(&scalar_input, FLOAT32, 0, NULL, CPU));
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, linear_forward(&linear, &out, scalar_input));
    mu_check(out == NULL);

    i64 int_shape[] = {3};
    Tensor *int_input = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create(&int_input, INT32, 1, int_shape, CPU));
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, linear_forward(&linear, &out, int_input));
    mu_check(out == NULL);

    i64 f16_shape[] = {3};
    Tensor *f16_input = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create(&f16_input, FLOAT16, 1, f16_shape, CPU));
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH, linear_forward(&linear, &out, f16_input));
    mu_check(out == NULL);

    i64 nc_shape[] = {3, 2};
    Tensor *base = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&base, FLOAT32, 2, nc_shape,
                                             (float[]){1, 2, 3, 4, 5, 6}, CPU));
    Tensor *transposed = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_transpose(&transposed, base, 0, 1));
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, linear_forward(&linear, &out, transposed));
    mu_check(out == NULL);

    i64 bad_bias_shape[] = {3};
    Tensor *bad_bias = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create(&bad_bias, FLOAT32, 1, bad_bias_shape, CPU));
    Tensor *saved_bias = linear.bias;
    linear.bias = bad_bias;
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, linear_forward(&linear, &out, input));
    mu_check(out == NULL);
    linear.bias = saved_bias;
    tensor_free(bad_bias);

    Device cuda = {CUDA, 0};
    Tensor *cuda_input = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_to_device(&cuda_input, input, cuda));
    out = (Tensor *)0x1;
    mu_assert_int_eq(TENSOR_ERR_DEVICE_MISMATCH, linear_forward(&linear, &out, cuda_input));
    mu_check(out == NULL);

    tensor_free(cuda_input);
    tensor_free(transposed);
    tensor_free(base);
    tensor_free(f16_input);
    tensor_free(int_input);
    tensor_free(scalar_input);
    tensor_free(bad_input);
    tensor_free(input);
    module_destroy(&module);
}

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_linear_init_cpu);
    MU_RUN_TEST(test_linear_init_invalid);
    MU_RUN_TEST(test_linear_forward_cpu_2d);
    MU_RUN_TEST(test_linear_forward_1d_and_3d);
    MU_RUN_TEST(test_linear_forward_without_bias);
    MU_RUN_TEST(test_linear_forward_cuda);
    MU_RUN_TEST(test_linear_float16_bfloat16);
    MU_RUN_TEST(test_linear_empty_input);
    MU_RUN_TEST(test_linear_invalid_args);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
