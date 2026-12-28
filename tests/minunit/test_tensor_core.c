#include "minunit.h"
#include "tensor_core.h"
#include "tensor_view.h"

static Tensor *make_tensor_device(DType dtype, i64 ndim, i64 *shape, DeviceType device) {
    Tensor *t = NULL;
    if (tensor_create(&t, dtype, ndim, shape, device) != TENSOR_OK) return NULL;
    return t;
}

static Tensor *make_tensor(DType dtype, i64 ndim, i64 *shape) {
    return make_tensor_device(dtype, ndim, shape, CPU);
}

static Tensor *make_randn(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create_randn(&t, dtype, ndim, shape, CPU) != TENSOR_OK) return NULL;
    return t;
}

static Tensor *make_zeros(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create_zeros(&t, dtype, ndim, shape, CPU) != TENSOR_OK) return NULL;
    return t;
}

static Tensor *make_ones(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create_ones(&t, dtype, ndim, shape, CPU) != TENSOR_OK) return NULL;
    return t;
}

static Tensor *make_transpose(Tensor *tensor, i64 dim0, i64 dim1) {
    Tensor *view = NULL;
    if (tensor_transpose(&view, tensor, dim0, dim1) != TENSOR_OK) return NULL;
    return view;
}

static bool is_contiguous(Tensor *tensor) {
    bool result = false;
    if (tensor_is_contiguous(tensor, &result) != TENSOR_OK) return false;
    return result;
}

MU_TEST(test_tensor_create_1d) {
    i64 shape[] = {3};
    Tensor *t = make_tensor(FLOAT32, 1, shape);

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
    Tensor *t = make_tensor(INT32, 2, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_assert_int_eq(3, (int)t->stride[0]);
    mu_assert_int_eq(1, (int)t->stride[1]);

    tensor_free(t);
}

MU_TEST(test_tensor_create_3d) {
    i64 shape[] = {2, 3, 4};
    i64 expected_stride[] = {12, 4, 1};
    Tensor *t = make_tensor(FLOAT32, 3, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(3, (int)t->ndim);
    mu_assert_int_eq(24, (int)t->numel);
    for (i64 i = 0; i < 3; ++i) {
        mu_assert_int_eq((int)shape[i], (int)t->shape[i]);
        mu_assert_int_eq((int)expected_stride[i], (int)t->stride[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_4d) {
    i64 shape[] = {2, 3, 4, 5};
    i64 expected_stride[] = {60, 20, 5, 1};
    Tensor *t = make_tensor(FLOAT32, 4, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(4, (int)t->ndim);
    mu_assert_int_eq(120, (int)t->numel);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq((int)shape[i], (int)t->shape[i]);
        mu_assert_int_eq((int)expected_stride[i], (int)t->stride[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_6d) {
    i64 shape[] = {2, 3, 2, 2, 2, 2};
    i64 expected_stride[] = {48, 16, 8, 4, 2, 1};
    Tensor *t = make_tensor(FLOAT32, 6, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(6, (int)t->ndim);
    mu_assert_int_eq(96, (int)t->numel);
    for (i64 i = 0; i < 6; ++i) {
        mu_assert_int_eq((int)shape[i], (int)t->shape[i]);
        mu_assert_int_eq((int)expected_stride[i], (int)t->stride[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_8d) {
    i64 shape[] = {2, 3, 1, 2, 2, 3, 1, 2};
    i64 expected_stride[] = {72, 24, 24, 12, 6, 2, 2, 1};
    Tensor *t = make_tensor(FLOAT32, 8, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(8, (int)t->ndim);
    mu_assert_int_eq(144, (int)t->numel);
    for (i64 i = 0; i < 8; ++i) {
        mu_assert_int_eq((int)shape[i], (int)t->shape[i]);
        mu_assert_int_eq((int)expected_stride[i], (int)t->stride[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_invalid) {
    i64 shape[] = {2, 3};

    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create(&bad, FLOAT32, -1, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create(&bad, FLOAT32, TENSOR_MAX_DIM + 1, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_create(&bad, FLOAT32, 1, NULL, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create(&bad, FLOAT32, 1, (i64[]){-1}, CPU));
    mu_check(bad == NULL);
}

MU_TEST(test_tensor_create_randn_float32) {
    i64 shape[] = {2, 3};
    Tensor *t = make_randn(FLOAT32, 2, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_check(t->is_contiguous);

    float *data = (float *)t->storage->data_ptr;
    bool varies = false;
    for (i64 i = 0; i < 6; ++i) {
        mu_check(isfinite(data[i]));
        if (i > 0 && data[i] != data[0]) varies = true;
    }
    mu_check(varies);

    tensor_free(t);
}

MU_TEST(test_tensor_create_randn_distribution) {
    i64 n = 10000;
    i64 shape[] = {n};
    Tensor *t = make_randn(FLOAT32, 1, shape);
    mu_check(t != NULL);

    float *data = (float *)t->storage->data_ptr;
    double sum = 0.0;
    double sum_sq = 0.0;
    bool all_finite = true;
    for (i64 i = 0; i < n; ++i) {
        if (!isfinite(data[i])) all_finite = false;
        sum += data[i];
        sum_sq += (double)data[i] * (double)data[i];
    }
    mu_check(all_finite);

    double mean = sum / (double)n;
    double var = sum_sq / (double)n - mean * mean;
    mu_check(fabs(mean) < 0.1);
    mu_check(fabs(var - 1.0) < 0.2);

    tensor_free(t);
}

MU_TEST(test_tensor_create_randn_dtypes) {
    i64 shape[] = {2, 2};

    Tensor *f16 = make_randn(FLOAT16, 2, shape);
    mu_check(f16 != NULL);
    mu_assert_int_eq(2, (int)f16->ndim);
    mu_assert_int_eq(4, (int)f16->numel);
    mu_assert_int_eq(FLOAT16, (int)f16->dtype);
    tensor_free(f16);

    Tensor *bf16 = make_randn(BFLOAT16, 2, shape);
    mu_check(bf16 != NULL);
    mu_assert_int_eq(4, (int)bf16->numel);
    mu_assert_int_eq(BFLOAT16, (int)bf16->dtype);
    tensor_free(bf16);

    Tensor *scalar = make_randn(FLOAT32, 0, NULL);
    mu_check(scalar != NULL);
    mu_assert_int_eq(1, (int)scalar->numel);
    mu_check(isfinite(*(float *)scalar->storage->data_ptr));
    tensor_free(scalar);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = make_randn(FLOAT32, 2, empty_shape);
    mu_check(empty != NULL);
    mu_assert_int_eq(0, (int)empty->numel);
    tensor_free(empty);
}

MU_TEST(test_tensor_create_randn_invalid) {
    i64 shape[] = {2, 3};

    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_create_randn(&bad, INT32, 2, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_create_randn(&bad, INT64, 2, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_randn(&bad, FLOAT32, -1, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_randn(&bad, FLOAT32, TENSOR_MAX_DIM + 1, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_create_randn(&bad, FLOAT32, 1, NULL, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_randn(&bad, FLOAT32, 1, (i64[]){-1}, CPU));
    mu_check(bad == NULL);
}

MU_TEST(test_tensor_create_zeros_float32) {
    i64 shape[] = {2, 3};
    Tensor *t = make_zeros(FLOAT32, 2, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_check(t->is_contiguous);

    float *data = (float *)t->storage->data_ptr;
    for (i64 i = 0; i < 6; ++i) {
        mu_check(data[i] == 0.0f);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_zeros_dtypes) {
    i64 shape[] = {4};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8, BOOL};
    i64 num_dtypes = (i64)(sizeof(dtypes) / sizeof(dtypes[0]));

    for (i64 d = 0; d < num_dtypes; ++d) {
        Tensor *t = make_zeros(dtypes[d], 1, shape);
        mu_check(t != NULL);
        mu_assert_int_eq(4, (int)t->numel);
        mu_assert_int_eq((int)dtypes[d], (int)t->dtype);

        unsigned char *bytes = (unsigned char *)t->storage->data_ptr;
        bool all_zero = true;
        for (size_t i = 0; i < t->storage->bytes; ++i) {
            if (bytes[i] != 0) all_zero = false;
        }
        mu_check(all_zero);

        tensor_free(t);
    }
}

MU_TEST(test_tensor_create_zeros_scalar_and_empty) {
    Tensor *scalar = make_zeros(FLOAT32, 0, NULL);
    mu_check(scalar != NULL);
    mu_assert_int_eq(0, (int)scalar->ndim);
    mu_assert_int_eq(1, (int)scalar->numel);
    mu_check(*(float *)scalar->storage->data_ptr == 0.0f);
    tensor_free(scalar);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = make_zeros(INT32, 2, empty_shape);
    mu_check(empty != NULL);
    mu_assert_int_eq(0, (int)empty->numel);
    tensor_free(empty);
}

MU_TEST(test_tensor_create_zeros_invalid) {
    i64 shape[] = {2, 3};

    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_zeros(&bad, FLOAT32, -1, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_zeros(&bad, FLOAT32, TENSOR_MAX_DIM + 1, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_create_zeros(&bad, FLOAT32, 1, NULL, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_zeros(&bad, FLOAT32, 1, (i64[]){-1}, CPU));
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_create_zeros(&bad, (DType)999, 1, shape, CPU));
    mu_check(bad == NULL);
}

MU_TEST(test_tensor_create_ones_float32) {
    i64 shape[] = {2, 3};
    Tensor *t = make_ones(FLOAT32, 2, shape);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_check(t->is_contiguous);

    float *data = (float *)t->storage->data_ptr;
    for (i64 i = 0; i < 6; ++i) {
        mu_assert_double_eq(1.0, (double)data[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_ones_dtypes) {
    i64 shape[] = {4};

    Tensor *f32 = make_ones(FLOAT32, 1, shape);
    mu_check(f32 != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_double_eq(1.0, (double)((float *)f32->storage->data_ptr)[i]);
    }
    tensor_free(f32);

    Tensor *f16 = make_ones(FLOAT16, 1, shape);
    mu_check(f16 != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(0x3c00, (int)((u16 *)f16->storage->data_ptr)[i]);
    }
    tensor_free(f16);

    Tensor *bf16 = make_ones(BFLOAT16, 1, shape);
    mu_check(bf16 != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(0x3f80, (int)((u16 *)bf16->storage->data_ptr)[i]);
    }
    tensor_free(bf16);

    Tensor *i64t = make_ones(INT64, 1, shape);
    mu_check(i64t != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(1, (int)((i64 *)i64t->storage->data_ptr)[i]);
    }
    tensor_free(i64t);

    Tensor *i32t = make_ones(INT32, 1, shape);
    mu_check(i32t != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(1, (int)((i32 *)i32t->storage->data_ptr)[i]);
    }
    tensor_free(i32t);

    Tensor *i8t = make_ones(INT8, 1, shape);
    mu_check(i8t != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_assert_int_eq(1, (int)((i8 *)i8t->storage->data_ptr)[i]);
    }
    tensor_free(i8t);

    Tensor *b = make_ones(BOOL, 1, shape);
    mu_check(b != NULL);
    for (i64 i = 0; i < 4; ++i) {
        mu_check(((bool *)b->storage->data_ptr)[i]);
    }
    tensor_free(b);
}

MU_TEST(test_tensor_create_ones_scalar_and_empty) {
    Tensor *scalar = make_ones(FLOAT32, 0, NULL);
    mu_check(scalar != NULL);
    mu_assert_int_eq(0, (int)scalar->ndim);
    mu_assert_int_eq(1, (int)scalar->numel);
    mu_assert_double_eq(1.0, (double)*(float *)scalar->storage->data_ptr);
    tensor_free(scalar);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = make_ones(INT32, 2, empty_shape);
    mu_check(empty != NULL);
    mu_assert_int_eq(0, (int)empty->numel);
    tensor_free(empty);
}

MU_TEST(test_tensor_create_ones_invalid) {
    i64 shape[] = {2, 3};

    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_ones(&bad, FLOAT32, -1, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_ones(&bad, FLOAT32, TENSOR_MAX_DIM + 1, shape, CPU));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_create_ones(&bad, FLOAT32, 1, NULL, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create_ones(&bad, FLOAT32, 1, (i64[]){-1}, CPU));
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_create_ones(&bad, (DType)999, 1, shape, CPU));
    mu_check(bad == NULL);
}

MU_TEST(test_tensor_create_from_data_float32) {
    i64 shape[] = {3};
    float source[] = {1.5f, -2.25f, 3.0f};
    Tensor *t = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_create_from_data(&t, FLOAT32, 1, shape, source, CPU));
    mu_check(t != NULL);
    mu_assert_int_eq(1, (int)t->ndim);
    mu_assert_int_eq(3, (int)t->numel);
    mu_assert_int_eq(3, (int)t->shape[0]);
    mu_assert_int_eq(1, (int)t->stride[0]);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_check(t->storage->data_ptr != (void *)source);
    mu_check(t->is_contiguous);

    float *data = (float *)t->storage->data_ptr;
    for (i64 i = 0; i < 3; ++i) {
        mu_assert_double_eq((double)source[i], (double)data[i]);
    }

    source[0] = 99.0f;
    mu_assert_double_eq(1.5, (double)data[0]);

    tensor_free(t);
}

MU_TEST(test_tensor_create_from_data_2d) {
    i64 shape[] = {2, 3};
    i32 source[] = {10, 20, 30, 40, 50, 60};
    Tensor *t = NULL;

    mu_assert_int_eq(TENSOR_OK, tensor_create_from_data(&t, INT32, 2, shape, source, CPU));
    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_assert_int_eq(3, (int)t->stride[0]);
    mu_assert_int_eq(1, (int)t->stride[1]);
    mu_assert_int_eq(INT32, (int)t->dtype);

    i32 *data = (i32 *)t->storage->data_ptr;
    for (i64 i = 0; i < 6; ++i) {
        mu_assert_int_eq(source[i], data[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_create_from_data_dtypes) {
    i64 shape[] = {4};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8, BOOL};
    void *sources[] = {
        (float[]){1.0f, -2.0f, 3.5f, 0.0f},
        (u16[]){0x3c00, 0x4000, 0xbc00, 0x0000},
        (u16[]){0x3f80, 0x4000, 0xbf80, 0x0000},
        (i64[]){1, -2, 3, 4},
        (i32[]){10, -20, 30, 40},
        (i8[]){-1, 0, 1, 2},
        (bool[]){true, false, true, false},
    };
    i64 num_dtypes = (i64)(sizeof(dtypes) / sizeof(dtypes[0]));

    for (i64 d = 0; d < num_dtypes; ++d) {
        Tensor *t = NULL;
        mu_assert_int_eq(TENSOR_OK,
                         tensor_create_from_data(&t, dtypes[d], 1, shape, sources[d], CPU));
        mu_check(t != NULL);
        mu_assert_int_eq(4, (int)t->numel);
        mu_assert_int_eq((int)dtypes[d], (int)t->dtype);
        mu_check(memcmp(t->storage->data_ptr, sources[d], t->storage->bytes) == 0);
        tensor_free(t);
    }
}

MU_TEST(test_tensor_create_from_data_scalar_and_empty) {
    float scalar_source = 42.0f;
    Tensor *scalar = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&scalar, FLOAT32, 0, NULL, &scalar_source, CPU));
    mu_check(scalar != NULL);
    mu_assert_int_eq(0, (int)scalar->ndim);
    mu_assert_int_eq(1, (int)scalar->numel);
    mu_assert_double_eq(42.0, (double)*(float *)scalar->storage->data_ptr);
    tensor_free(scalar);

    i64 empty_shape[] = {0, 3};
    float dummy = 0.0f;
    Tensor *empty = NULL;
    mu_assert_int_eq(TENSOR_OK,
                     tensor_create_from_data(&empty, FLOAT32, 2, empty_shape, &dummy, CPU));
    mu_check(empty != NULL);
    mu_assert_int_eq(2, (int)empty->ndim);
    mu_assert_int_eq(0, (int)empty->numel);
    mu_assert_int_eq(0, (int)empty->storage->bytes);
    tensor_free(empty);
}

MU_TEST(test_tensor_create_from_data_invalid) {
    i64 shape[] = {2, 3};
    float source[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    Tensor *bad = NULL;

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR,
                     tensor_create_from_data(NULL, FLOAT32, 1, shape, source, CPU));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR,
                     tensor_create_from_data(&bad, FLOAT32, 1, shape, NULL, CPU));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM,
                     tensor_create_from_data(&bad, FLOAT32, -1, shape, source, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM,
                     tensor_create_from_data(&bad, FLOAT32, TENSOR_MAX_DIM + 1, shape, source, CPU));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR,
                     tensor_create_from_data(&bad, FLOAT32, 1, NULL, source, CPU));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM,
                     tensor_create_from_data(&bad, FLOAT32, 1, (i64[]){-1}, source, CPU));
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED,
                     tensor_create_from_data(&bad, (DType)999, 1, shape, source, CPU));
    mu_check(bad == NULL);
}

MU_TEST(test_tensor_create_cuda) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor_device(FLOAT32, 2, shape, CUDA);

    mu_check(t != NULL);
    mu_assert_int_eq(2, (int)t->ndim);
    mu_assert_int_eq(6, (int)t->numel);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_assert_int_eq(3, (int)t->stride[0]);
    mu_assert_int_eq(1, (int)t->stride[1]);
    mu_assert_int_eq(FLOAT32, (int)t->dtype);
    mu_assert_int_eq(CUDA, (int)t->device.type);
    mu_assert_int_eq(CUDA, (int)t->storage->device.type);
    mu_assert_int_eq(0, (int)t->device.index);
    mu_assert_int_eq(0, (int)t->storage->device.index);
    mu_check(t->storage != NULL);
    mu_check(t->storage->data_ptr != NULL);
    mu_assert_int_eq(1, t->storage->ref_count);
    mu_check(t->is_contiguous);

    tensor_free(t);
}

MU_TEST(test_tensor_create_cuda_dtypes) {
    i64 shape[] = {4};
    DType dtypes[] = {FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8, BOOL};
    i64 num_dtypes = (i64)(sizeof(dtypes) / sizeof(dtypes[0]));

    for (i64 d = 0; d < num_dtypes; ++d) {
        Tensor *t = make_tensor_device(dtypes[d], 1, shape, CUDA);
        mu_check(t != NULL);
        mu_assert_int_eq(4, (int)t->numel);
        mu_assert_int_eq((int)dtypes[d], (int)t->dtype);
        mu_assert_int_eq(CUDA, (int)t->device.type);
        mu_assert_int_eq(CUDA, (int)t->storage->device.type);
        mu_check(t->storage->data_ptr != NULL);
        tensor_free(t);
    }
}

MU_TEST(test_tensor_create_cuda_scalar_and_empty) {
    Tensor *scalar = make_tensor_device(FLOAT32, 0, NULL, CUDA);
    mu_check(scalar != NULL);
    mu_assert_int_eq(0, (int)scalar->ndim);
    mu_assert_int_eq(1, (int)scalar->numel);
    mu_assert_int_eq(CUDA, (int)scalar->device.type);
    mu_check(scalar->storage->data_ptr != NULL);
    tensor_free(scalar);

    i64 empty_shape[] = {0, 3};
    Tensor *empty = make_tensor_device(INT32, 2, empty_shape, CUDA);
    mu_check(empty != NULL);
    mu_assert_int_eq(2, (int)empty->ndim);
    mu_assert_int_eq(0, (int)empty->numel);
    mu_assert_int_eq(0, (int)empty->storage->bytes);
    mu_assert_int_eq(CUDA, (int)empty->device.type);
    mu_check(empty->storage->data_ptr == NULL);
    tensor_free(empty);
}

MU_TEST(test_tensor_create_cuda_invalid) {
    i64 shape[] = {2, 3};

    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create(&bad, FLOAT32, -1, shape, CUDA));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create(&bad, FLOAT32, TENSOR_MAX_DIM + 1, shape, CUDA));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_create(&bad, FLOAT32, 1, NULL, CUDA));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_create(&bad, FLOAT32, 1, (i64[]){-1}, CUDA));
    mu_assert_int_eq(TENSOR_ERR_UNSUPPORTED, tensor_create(&bad, FLOAT32, 1, shape, METAL));
    mu_check(bad == NULL);
}

MU_TEST(test_tensor_is_contiguous_cuda_and_transpose) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor_device(FLOAT32, 2, shape, CUDA);
    mu_check(t != NULL);
    mu_check(is_contiguous(t));

    Tensor *v = make_transpose(t, 0, 1);
    mu_check(v != NULL);
    mu_check(!is_contiguous(v));
    mu_assert_int_eq(CUDA, (int)v->device.type);
    mu_assert_int_eq(2, (int)v->storage->ref_count);

    tensor_free(v);
    mu_assert_int_eq(1, (int)t->storage->ref_count);
    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_0d) {
    Tensor *t = make_tensor(FLOAT32, 0, NULL);

    mu_check(t != NULL);
    mu_check(is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_1d) {
    i64 shape[] = {5};
    Tensor *t = make_tensor(FLOAT32, 1, shape);

    mu_check(t != NULL);
    mu_check(is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_2d) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);

    mu_check(t != NULL);
    mu_check(is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_3d) {
    i64 shape[] = {2, 3, 4};
    Tensor *t = make_tensor(FLOAT32, 3, shape);

    mu_check(t != NULL);
    mu_check(is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_non_contiguous) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);

    mu_check(t != NULL);
    t->stride[0] = 1;
    t->stride[1] = 2;
    mu_check(!is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_singleton_skip) {
    i64 shape[] = {2, 1, 3};
    Tensor *t = make_tensor(FLOAT32, 3, shape);

    mu_check(t != NULL);
    t->stride[1] = 42;
    mu_check(is_contiguous(t));

    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_after_transpose) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    Tensor *v = make_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_check(!is_contiguous(v));
    mu_check(is_contiguous(t));

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_after_transpose_singleton) {
    i64 shape[] = {1, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    Tensor *v = make_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_check(is_contiguous(v));

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_after_transpose_same_dim) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    Tensor *v = make_transpose(t, 1, 1);

    mu_check(v != NULL);
    mu_check(is_contiguous(v));

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_is_contiguous_after_transpose_3d) {
    i64 shape[] = {2, 3, 4};
    Tensor *t = make_tensor(FLOAT32, 3, shape);
    Tensor *v = make_transpose(t, 0, 2);

    mu_check(v != NULL);
    mu_check(!is_contiguous(v));
    mu_check(is_contiguous(t));

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_1d) {
    i64 shape[] = {3};
    Tensor *t = make_tensor(FLOAT32, 1, shape);
    mu_check(t != NULL);

    float values[] = {1.5f, -2.25f, 3.0f};
    for (i64 i = 0; i < 3; ++i) {
        i64 idx[] = {i};
        mu_assert_int_eq(TENSOR_OK, tensor_set_ptr(t, idx, &values[i]));
        void *raw = NULL;
        mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(t, idx, &raw));
        float *ptr = (float *)raw;
        mu_check(ptr != NULL);
        mu_check(*ptr == values[i]);
    }

    float *base = (float *)t->storage->data_ptr;
    for (i64 i = 0; i < 3; ++i) {
        mu_check(base[i] == values[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_2d) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(INT32, 2, shape);
    mu_check(t != NULL);

    i32 expected[] = {10, 20, 30, 40, 50, 60};
    for (i64 i = 0; i < 2; ++i) {
        for (i64 j = 0; j < 3; ++j) {
            i64 idx[] = {i, j};
            i32 val = expected[i * 3 + j];
            mu_assert_int_eq(TENSOR_OK, tensor_set_ptr(t, idx, &val));
        }
    }

    for (i64 i = 0; i < 2; ++i) {
        for (i64 j = 0; j < 3; ++j) {
            i64 idx[] = {i, j};
            void *raw = NULL;
            mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(t, idx, &raw));
            i32 *ptr = (i32 *)raw;
            mu_check(ptr != NULL);
            mu_assert_int_eq(expected[i * 3 + j], *ptr);
        }
    }

    i32 *base = (i32 *)t->storage->data_ptr;
    for (i64 i = 0; i < 6; ++i) {
        mu_assert_int_eq(expected[i], base[i]);
    }

    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_0d) {
    Tensor *t = make_tensor(FLOAT32, 0, NULL);
    mu_check(t != NULL);

    float val = 42.0f;
    mu_assert_int_eq(TENSOR_OK, tensor_set_ptr(t, NULL, &val));
    void *raw = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(t, NULL, &raw));
    float *ptr = (float *)raw;
    mu_check(ptr != NULL);
    mu_check(*ptr == val);

    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_strided_transpose) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(INT32, 2, shape);
    Tensor *v = make_transpose(t, 0, 1);
    mu_check(t != NULL);
    mu_check(v != NULL);

    i32 val = 99;
    i64 view_idx[] = {1, 0};
    mu_assert_int_eq(TENSOR_OK, tensor_set_ptr(v, view_idx, &val));

    i64 t_idx[] = {0, 1};
    void *t_raw = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(t, t_idx, &t_raw));
    i32 *t_ptr = (i32 *)t_raw;
    mu_check(t_ptr != NULL);
    mu_assert_int_eq(val, *t_ptr);

    void *v_raw = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(v, view_idx, &v_raw));
    i32 *v_ptr = (i32 *)v_raw;
    mu_check(v_ptr != NULL);
    mu_assert_int_eq(val, *v_ptr);
    mu_check(v_ptr == t_ptr);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_set_ptr_overwrite) {
    i64 shape[] = {2};
    Tensor *t = make_tensor(INT32, 1, shape);
    mu_check(t != NULL);

    i32 first = 7;
    i32 second = 13;
    i64 idx[] = {1};
    mu_assert_int_eq(TENSOR_OK, tensor_set_ptr(t, idx, &first));
    mu_assert_int_eq(TENSOR_OK, tensor_set_ptr(t, idx, &second));

    void *raw = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(t, idx, &raw));
    i32 *ptr = (i32 *)raw;
    mu_check(ptr != NULL);
    mu_assert_int_eq(second, *ptr);

    tensor_free(t);
}

MU_TEST(test_tensor_get_ptr_invalid) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    mu_check(t != NULL);

    i64 ok_idx[] = {0, 0};
    i64 neg_idx[] = {-1, 0};
    i64 oob_idx[] = {2, 0};
    i64 oob_idx2[] = {0, 3};

    void *ptr = (void *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_get_ptr(NULL, ok_idx, &ptr));
    mu_check(ptr == NULL);
    ptr = (void *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_get_ptr(t, NULL, &ptr));
    mu_check(ptr == NULL);
    ptr = (void *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_get_ptr(t, neg_idx, &ptr));
    mu_check(ptr == NULL);
    ptr = (void *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_get_ptr(t, oob_idx, &ptr));
    mu_check(ptr == NULL);
    ptr = (void *)0x1;
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_get_ptr(t, oob_idx2, &ptr));
    mu_check(ptr == NULL);

    tensor_free(t);
}

MU_TEST(test_tensor_set_ptr_invalid) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(INT32, 2, shape);
    mu_check(t != NULL);

    i64 ok_idx[] = {0, 0};
    i64 neg_idx[] = {-1, 0};
    i64 oob_idx[] = {2, 0};
    i64 oob_idx2[] = {0, 3};
    i32 sentinel = 11;
    i32 val = 123;

    mu_assert_int_eq(TENSOR_OK, tensor_set_ptr(t, ok_idx, &sentinel));

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_set_ptr(NULL, ok_idx, &val));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_set_ptr(t, NULL, &val));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_set_ptr(t, ok_idx, NULL));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_set_ptr(t, neg_idx, &val));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_set_ptr(t, oob_idx, &val));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_set_ptr(t, oob_idx2, &val));

    void *raw = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(t, ok_idx, &raw));
    i32 *ptr = (i32 *)raw;
    mu_check(ptr != NULL);
    mu_assert_int_eq(sentinel, *ptr);

    tensor_free(t);
}

MU_TEST(test_tensor_set_get_ptr_empty) {
    i64 shape[] = {0, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    mu_check(t != NULL);

    i64 idx[] = {0, 0};
    float val = 1.0f;
    void *ptr = (void *)0x1;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_get_ptr(t, idx, &ptr));
    mu_check(ptr == NULL);
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_set_ptr(t, idx, &val));

    tensor_free(t);
}

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_tensor_create_1d);
    MU_RUN_TEST(test_tensor_create_2d);
    MU_RUN_TEST(test_tensor_create_3d);
    MU_RUN_TEST(test_tensor_create_4d);
    MU_RUN_TEST(test_tensor_create_6d);
    MU_RUN_TEST(test_tensor_create_8d);
    MU_RUN_TEST(test_tensor_create_invalid);
    MU_RUN_TEST(test_tensor_create_randn_float32);
    MU_RUN_TEST(test_tensor_create_randn_distribution);
    MU_RUN_TEST(test_tensor_create_randn_dtypes);
    MU_RUN_TEST(test_tensor_create_randn_invalid);
    MU_RUN_TEST(test_tensor_create_zeros_float32);
    MU_RUN_TEST(test_tensor_create_zeros_dtypes);
    MU_RUN_TEST(test_tensor_create_zeros_scalar_and_empty);
    MU_RUN_TEST(test_tensor_create_zeros_invalid);
    MU_RUN_TEST(test_tensor_create_ones_float32);
    MU_RUN_TEST(test_tensor_create_ones_dtypes);
    MU_RUN_TEST(test_tensor_create_ones_scalar_and_empty);
    MU_RUN_TEST(test_tensor_create_ones_invalid);
    MU_RUN_TEST(test_tensor_create_from_data_float32);
    MU_RUN_TEST(test_tensor_create_from_data_2d);
    MU_RUN_TEST(test_tensor_create_from_data_dtypes);
    MU_RUN_TEST(test_tensor_create_from_data_scalar_and_empty);
    MU_RUN_TEST(test_tensor_create_from_data_invalid);
    MU_RUN_TEST(test_tensor_create_cuda);
    MU_RUN_TEST(test_tensor_create_cuda_dtypes);
    MU_RUN_TEST(test_tensor_create_cuda_scalar_and_empty);
    MU_RUN_TEST(test_tensor_create_cuda_invalid);
    MU_RUN_TEST(test_tensor_is_contiguous_cuda_and_transpose);
    MU_RUN_TEST(test_tensor_is_contiguous_0d);
    MU_RUN_TEST(test_tensor_is_contiguous_1d);
    MU_RUN_TEST(test_tensor_is_contiguous_2d);
    MU_RUN_TEST(test_tensor_is_contiguous_3d);
    MU_RUN_TEST(test_tensor_is_contiguous_non_contiguous);
    MU_RUN_TEST(test_tensor_is_contiguous_singleton_skip);
    MU_RUN_TEST(test_tensor_is_contiguous_after_transpose);
    MU_RUN_TEST(test_tensor_is_contiguous_after_transpose_singleton);
    MU_RUN_TEST(test_tensor_is_contiguous_after_transpose_same_dim);
    MU_RUN_TEST(test_tensor_is_contiguous_after_transpose_3d);
    MU_RUN_TEST(test_tensor_set_get_ptr_1d);
    MU_RUN_TEST(test_tensor_set_get_ptr_2d);
    MU_RUN_TEST(test_tensor_set_get_ptr_0d);
    MU_RUN_TEST(test_tensor_set_get_ptr_strided_transpose);
    MU_RUN_TEST(test_tensor_set_ptr_overwrite);
    MU_RUN_TEST(test_tensor_get_ptr_invalid);
    MU_RUN_TEST(test_tensor_set_ptr_invalid);
    MU_RUN_TEST(test_tensor_set_get_ptr_empty);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
