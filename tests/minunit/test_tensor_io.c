#include "minunit.h"
#include "tensor_core.h"
#include "tensor_io.h"

#include <stdio.h>
#include <string.h>
#include <stdint.h>

#define CAPTURE_BUF_SIZE 4096

static Tensor *make_tensor(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create(&t, dtype, ndim, shape, CPU) != TENSOR_OK) return NULL;
    return t;
}

typedef struct {
    FILE *file;
    int saved_fd;
} StdoutCapture;

static int capture_stdout(StdoutCapture *capture) {
    capture->file = tmpfile();
    if (!capture->file) return 0;

    fflush(stdout);
    capture->saved_fd = dup(fileno(stdout));
    if (capture->saved_fd < 0) {
        fclose(capture->file);
        capture->file = NULL;
        return 0;
    }

    if (dup2(fileno(capture->file), fileno(stdout)) < 0) {
        close(capture->saved_fd);
        fclose(capture->file);
        capture->file = NULL;
        return 0;
    }

    return 1;
}

static int restore_stdout(StdoutCapture *capture, char *buffer, size_t size) {
    fflush(stdout);

    int restored = dup2(capture->saved_fd, fileno(stdout)) >= 0;
    close(capture->saved_fd);

    rewind(capture->file);
    size_t n = fread(buffer, 1, size - 1, capture->file);
    buffer[n] = '\0';
    fclose(capture->file);

    return restored;
}

MU_TEST(test_print_info_null) {
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_info(NULL);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, status);

    mu_assert(strcmp(output, "Tensor(NULL)\n") == 0, "unexpected output for NULL tensor");
}

MU_TEST(test_print_info_1d) {
    i64 shape[] = {3};
    Tensor *t = make_tensor(FLOAT32, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_info(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "dtype=float32") != NULL, "dtype should be printed");
    mu_assert(strstr(output, "ndim=1") != NULL, "ndim should be printed");
    mu_assert(strstr(output, "shape=[3]") != NULL, "shape should be printed");
    mu_assert(strstr(output, "stride=[1]") != NULL, "stride should be printed");
    mu_assert(strstr(output, "is_view=false") != NULL, "is_view should be printed");

    tensor_free(t);
}

MU_TEST(test_print_info_view) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    t->is_view = true;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_info(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "shape=[2, 3]") != NULL, "shape should be printed");
    mu_assert(strstr(output, "stride=[3, 1]") != NULL, "stride should be printed");
    mu_assert(strstr(output, "is_view=true") != NULL, "view flag should be printed");

    tensor_free(t);
}

MU_TEST(test_print_data_null) {
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(NULL);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, status);

    mu_assert(strcmp(output, "Tensor data is NULL\n") == 0, "unexpected output for null data");
}

MU_TEST(test_print_data_empty) {
    i64 shape[] = {0};
    Tensor *t = make_tensor(INT32, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    mu_check(t->storage->data_ptr == NULL);

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, status);

    mu_assert(strcmp(output, "Tensor data is NULL\n") == 0, "unexpected output for null data");

    tensor_free(t);
}

MU_TEST(test_print_data_float32_1d) {
    i64 shape[] = {3};
    Tensor *t = make_tensor(FLOAT32, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    float *data = (float *)t->storage->data_ptr;
    data[0] = 1.5f;
    data[1] = -2.25f;
    data[2] = 0.0f;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[  1.5000,  -2.2500,   0.0000]") != NULL,
              "float32 values should be printed with fixed precision");

    tensor_free(t);
}

MU_TEST(test_print_data_int32_2d) {
    i64 shape[] = {2, 2};
    Tensor *t = make_tensor(INT32, 2, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    int32_t *data = (int32_t *)t->storage->data_ptr;
    for (int i = 0; i < 4; ++i) data[i] = i + 1;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[[     1,      2],\n [     3,      4]]") != NULL,
              "2d layout should include newline and indentation");

    tensor_free(t);
}

MU_TEST(test_print_data_int8) {
    i64 shape[] = {2};
    Tensor *t = make_tensor(INT8, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    int8_t *data = (int8_t *)t->storage->data_ptr;
    data[0] = -128;
    data[1] = 127;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[-128,  127]") != NULL, "int8 values should be printed");

    tensor_free(t);
}

MU_TEST(test_print_data_int64) {
    i64 shape[] = {2};
    Tensor *t = make_tensor(INT64, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    int64_t *data = (int64_t *)t->storage->data_ptr;
    data[0] = 42;
    data[1] = -7;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[      42,       -7]") != NULL, "int64 values should be printed");

    tensor_free(t);
}

MU_TEST(test_print_data_bool) {
    i64 shape[] = {3};
    Tensor *t = make_tensor(BOOL, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    bool *data = (bool *)t->storage->data_ptr;
    data[0] = true;
    data[1] = false;
    data[2] = true;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[  true,  false,   true]") != NULL,
              "bool values should be printed as true/false");

    tensor_free(t);
}

MU_TEST(test_print_data_float16) {
    i64 shape[] = {2};
    Tensor *t = make_tensor(FLOAT16, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    uint16_t *data = (uint16_t *)t->storage->data_ptr;
    data[0] = 0x3c00;
    data[1] = 0xbc00;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[0x3c00, 0xbc00]") != NULL,
              "float16 values should be printed as hex");

    tensor_free(t);
}

MU_TEST(test_print_data_bfloat16) {
    i64 shape[] = {2};
    Tensor *t = make_tensor(BFLOAT16, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    uint16_t *data = (uint16_t *)t->storage->data_ptr;
    data[0] = 0x3f80;
    data[1] = 0xbf80;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[0x3f80, 0xbf80]") != NULL,
              "bfloat16 values should be printed as hex");

    tensor_free(t);
}

MU_TEST(test_print_data_summary_1d) {
    i64 shape[] = {12};
    Tensor *t = make_tensor(INT32, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(t != NULL);
    int32_t *data = (int32_t *)t->storage->data_ptr;
    for (int i = 0; i < 12; ++i) data[i] = i;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(t);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[     0,      1,      2,  ...,      9,     10,     11]") != NULL,
              "long dimensions should be summarized with edge items");

    tensor_free(t);
}

MU_TEST(test_print_data_view_offset_stride) {
    i64 shape[] = {6};
    Tensor *base = make_tensor(INT32, 1, shape);
    char output[CAPTURE_BUF_SIZE];
    StdoutCapture capture;

    mu_check(base != NULL);
    int32_t *data = (int32_t *)base->storage->data_ptr;
    for (int i = 0; i < 6; ++i) data[i] = i;

    Tensor view = *base;
    view.offset = 1;
    view.shape[0] = 3;
    view.stride[0] = 2;
    view.numel = 3;
    view.is_contiguous = false;
    view.is_view = true;

    if (!capture_stdout(&capture)) mu_fail("failed to capture stdout");
    TensorStatus status = tensor_print_data(&view);
    mu_check(restore_stdout(&capture, output, sizeof(output)));
    mu_assert_int_eq(TENSOR_OK, status);

    mu_assert(strstr(output, "[     1,      3,      5]") != NULL,
              "offset and stride should be respected");
    mu_assert(strstr(output, "is_view=true") != NULL,
              "view flag should be printed");

    tensor_free(base);
}

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_print_info_null);
    MU_RUN_TEST(test_print_info_1d);
    MU_RUN_TEST(test_print_info_view);
    MU_RUN_TEST(test_print_data_null);
    MU_RUN_TEST(test_print_data_empty);
    MU_RUN_TEST(test_print_data_float32_1d);
    MU_RUN_TEST(test_print_data_int32_2d);
    MU_RUN_TEST(test_print_data_int8);
    MU_RUN_TEST(test_print_data_int64);
    MU_RUN_TEST(test_print_data_bool);
    MU_RUN_TEST(test_print_data_float16);
    MU_RUN_TEST(test_print_data_bfloat16);
    MU_RUN_TEST(test_print_data_summary_1d);
    MU_RUN_TEST(test_print_data_view_offset_stride);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
