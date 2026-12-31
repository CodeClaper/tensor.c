#include "minunit.h"
#include "tensor_core.h"
#include "tensor_view.h"

static Tensor *make_tensor(DType dtype, i64 ndim, i64 *shape) {
    Tensor *t = NULL;
    if (tensor_create(&t, dtype, ndim, shape, CPU) != TENSOR_OK) return NULL;
    return t;
}

static Tensor *make_view(Tensor *tensor, i64 ndim, i64 *shape) {
    Tensor *view = NULL;
    if (tensor_view(&view, tensor, ndim, shape) != TENSOR_OK) return NULL;
    return view;
}

static Tensor *make_transpose(Tensor *tensor, i64 dim0, i64 dim1) {
    Tensor *view = NULL;
    if (tensor_transpose(&view, tensor, dim0, dim1) != TENSOR_OK) return NULL;
    return view;
}

static Tensor *make_contiguous(Tensor *tensor) {
    Tensor *contiguous = NULL;
    if (tensor_contiguous(&contiguous, tensor) != TENSOR_OK) return NULL;
    return contiguous;
}

MU_TEST(test_tensor_view_1d_to_2d) {
    i64 shape[] = {6};
    i64 new_shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 1, shape);
    Tensor *v = make_view(t, 2, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->numel);
    mu_assert_int_eq(2, (int)v->shape[0]);
    mu_assert_int_eq(3, (int)v->shape[1]);
    mu_assert_int_eq(3, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);
    mu_check(v->is_view);
    mu_check(v->is_contiguous);
    mu_check(v->storage == t->storage);
    mu_check(v->storage->data_ptr == t->storage->data_ptr);
    mu_assert_int_eq(2, t->storage->ref_count);
    mu_check(v->grad == NULL);
    mu_check(!t->is_view);

    tensor_free(v);
    mu_assert_int_eq(1, t->storage->ref_count);
    tensor_free(t);
}

MU_TEST(test_tensor_view_2d_to_1d) {
    i64 shape[] = {2, 3};
    i64 new_shape[] = {6};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    Tensor *v = make_view(t, 1, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq(1, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->numel);
    mu_assert_int_eq(6, (int)v->shape[0]);
    mu_assert_int_eq(1, (int)v->stride[0]);
    mu_check(v->is_contiguous);
    mu_check(v->is_view);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_view_3d_to_2d) {
    i64 shape[] = {2, 3, 4};
    i64 new_shape[] = {6, 4};
    Tensor *t = make_tensor(FLOAT32, 3, shape);
    Tensor *v = make_view(t, 2, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(24, (int)v->numel);
    mu_assert_int_eq(6, (int)v->shape[0]);
    mu_assert_int_eq(4, (int)v->shape[1]);
    mu_assert_int_eq(4, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_view_infer_dim) {
    i64 shape[] = {2, 3, 4};
    i64 new_shape[] = {-1, 4};
    Tensor *t = make_tensor(FLOAT32, 3, shape);
    Tensor *v = make_view(t, 2, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->shape[0]);
    mu_assert_int_eq(4, (int)v->shape[1]);
    mu_assert_int_eq(4, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);

    Tensor *v2 = make_view(t, 2, (i64[]){4, -1});
    mu_check(v2 != NULL);
    mu_assert_int_eq(4, (int)v2->shape[0]);
    mu_assert_int_eq(6, (int)v2->shape[1]);
    mu_assert_int_eq(6, (int)v2->stride[0]);

    tensor_free(v2);
    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_view_preserves_offset) {
    i64 shape[] = {6};
    i64 new_shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 1, shape);
    t->offset = 3;
    Tensor *v = make_view(t, 2, new_shape);

    mu_check(v != NULL);
    mu_assert_int_eq((int)t->offset, (int)v->offset);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_view_invalid) {
    i64 shape[] = {6};
    Tensor *t = make_tensor(FLOAT32, 1, shape);

    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_view(&bad, NULL, 2, (i64[]){2, 3}));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_view(&bad, t, 0, NULL));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_view(&bad, t, -1, (i64[]){6}));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_view(&bad, t, TENSOR_MAX_DIM + 1, shape));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_view(&bad, t, 2, NULL));
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_view(&bad, t, 2, (i64[]){2, 4}));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_view(&bad, t, 2, (i64[]){-1, -1}));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_view(&bad, t, 2, (i64[]){0, 6}));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_view(&bad, t, 2, (i64[]){-2, 3}));
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_view(&bad, t, 2, (i64[]){4, -1}));
    mu_check(bad == NULL);
    mu_assert_int_eq(1, t->storage->ref_count);

    tensor_free(t);
}

MU_TEST(test_tensor_view_non_contiguous) {
    i64 shape[] = {2, 3};
    i64 new_shape[] = {6};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    Tensor *v = make_transpose(t, 0, 1);

    mu_check(v != NULL);
    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_NOT_CONTIGUOUS, tensor_view(&bad, v, 1, new_shape));
    mu_check(bad == NULL);
    mu_assert_int_eq(2, t->storage->ref_count);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_expand_singleton) {
    i64 shape[] = {1, 3};
    i64 new_shape[] = {2, 3};
    Tensor *t = make_tensor(INT32, 2, shape);
    i32 *src = (i32 *)t->storage->data_ptr;
    for (i32 i = 0; i < 3; i++) src[i] = i + 1;

    Tensor *v = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_expand(&v, t, 2, new_shape));
    mu_check(v != NULL);
    mu_check(v != t);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->numel);
    mu_assert_int_eq(2, (int)v->shape[0]);
    mu_assert_int_eq(3, (int)v->shape[1]);
    mu_assert_int_eq(0, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);
    mu_check(v->is_view);
    mu_check(!v->is_contiguous);
    mu_check(v->storage == t->storage);
    mu_assert_int_eq(2, t->storage->ref_count);
    mu_check(v->grad == NULL);

    i64 indices[] = {1, 2};
    void *ptr = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(v, indices, &ptr));
    mu_assert_int_eq(3, *(i32 *)ptr);

    tensor_free(v);
    mu_assert_int_eq(1, t->storage->ref_count);
    tensor_free(t);
}

MU_TEST(test_tensor_expand_middle_dim) {
    i64 shape[] = {2, 1, 3};
    i64 new_shape[] = {2, 4, 3};
    Tensor *t = make_tensor(FLOAT32, 3, shape);

    Tensor *v = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_expand(&v, t, 3, new_shape));
    mu_check(v != NULL);
    mu_assert_int_eq(3, (int)v->ndim);
    mu_assert_int_eq(24, (int)v->numel);
    mu_assert_int_eq(2, (int)v->shape[0]);
    mu_assert_int_eq(4, (int)v->shape[1]);
    mu_assert_int_eq(3, (int)v->shape[2]);
    mu_assert_int_eq(3, (int)v->stride[0]);
    mu_assert_int_eq(0, (int)v->stride[1]);
    mu_assert_int_eq(1, (int)v->stride[2]);
    mu_check(v->is_view);
    mu_check(!v->is_contiguous);
    mu_assert_int_eq(2, t->storage->ref_count);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_expand_leading_dims) {
    i64 shape[] = {2, 3};
    i64 new_shape[] = {4, -1, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);

    Tensor *v = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_expand(&v, t, 3, new_shape));
    mu_check(v != NULL);
    mu_assert_int_eq(3, (int)v->ndim);
    mu_assert_int_eq(24, (int)v->numel);
    mu_assert_int_eq(4, (int)v->shape[0]);
    mu_assert_int_eq(2, (int)v->shape[1]);
    mu_assert_int_eq(3, (int)v->shape[2]);
    mu_assert_int_eq(0, (int)v->stride[0]);
    mu_assert_int_eq(3, (int)v->stride[1]);
    mu_assert_int_eq(1, (int)v->stride[2]);
    mu_check(!v->is_contiguous);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_expand_scalar) {
    Tensor *t = make_tensor(INT32, 0, NULL);
    mu_check(t != NULL);
    ((i32 *)t->storage->data_ptr)[0] = 7;

    i64 new_shape[] = {2, 3};
    Tensor *v = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_expand(&v, t, 2, new_shape));
    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->numel);
    mu_assert_int_eq(2, (int)v->shape[0]);
    mu_assert_int_eq(3, (int)v->shape[1]);
    mu_assert_int_eq(0, (int)v->stride[0]);
    mu_assert_int_eq(0, (int)v->stride[1]);
    mu_check(v->is_view);
    mu_check(!v->is_contiguous);

    i64 indices[] = {1, 2};
    void *ptr = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_get_ptr(v, indices, &ptr));
    mu_assert_int_eq(7, *(i32 *)ptr);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_expand_preserves_offset) {
    i64 shape[] = {1, 3};
    i64 new_shape[] = {2, 3};
    Tensor *t = make_tensor(INT32, 2, shape);
    t->offset = 1;

    Tensor *v = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_expand(&v, t, 2, new_shape));
    mu_check(v != NULL);
    mu_assert_int_eq((int)t->offset, (int)v->offset);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_expand_invalid) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(INT32, 2, shape);

    Tensor *bad = t;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_expand(NULL, t, 2, shape));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_expand(&bad, NULL, 2, shape));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_expand(&bad, t, 2, NULL));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_expand(&bad, t, 0, NULL));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_expand(&bad, t, -1, shape));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_expand(&bad, t, TENSOR_MAX_DIM + 1, shape));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_expand(&bad, t, 1, (i64[]){6}));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_expand(&bad, t, 3, (i64[]){-1, 2, 3}));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_expand(&bad, t, 2, (i64[]){-2, 3}));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_expand(&bad, t, 2, (i64[]){0, 3}));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_expand(&bad, t, 2, (i64[]){2, 4}));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_expand(&bad, t, 3, (i64[]){2, 4, 3}));
    mu_check(bad == NULL);
    mu_assert_int_eq(1, t->storage->ref_count);

    tensor_free(t);
}

MU_TEST(test_tensor_transpose_2d) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    Tensor *v = make_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->ndim);
    mu_assert_int_eq(6, (int)v->numel);
    mu_assert_int_eq(3, (int)v->shape[0]);
    mu_assert_int_eq(2, (int)v->shape[1]);
    mu_assert_int_eq(1, (int)v->stride[0]);
    mu_assert_int_eq(3, (int)v->stride[1]);
    mu_check(v->is_view);
    mu_check(!v->is_contiguous);
    mu_check(v->storage == t->storage);
    mu_assert_int_eq(2, t->storage->ref_count);
    mu_check(v->grad == NULL);
    mu_check(!t->is_view);
    mu_assert_int_eq(2, (int)t->shape[0]);
    mu_assert_int_eq(3, (int)t->shape[1]);
    mu_assert_int_eq(3, (int)t->stride[0]);
    mu_assert_int_eq(1, (int)t->stride[1]);

    tensor_free(v);
    mu_assert_int_eq(1, t->storage->ref_count);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_3d) {
    i64 shape[] = {2, 3, 4};
    Tensor *t = make_tensor(FLOAT32, 3, shape);
    Tensor *v = make_transpose(t, 0, 2);

    mu_check(v != NULL);
    mu_assert_int_eq(4, (int)v->shape[0]);
    mu_assert_int_eq(3, (int)v->shape[1]);
    mu_assert_int_eq(2, (int)v->shape[2]);
    mu_assert_int_eq(1, (int)v->stride[0]);
    mu_assert_int_eq(4, (int)v->stride[1]);
    mu_assert_int_eq(12, (int)v->stride[2]);
    mu_check(!v->is_contiguous);

    Tensor *back = make_transpose(v, 0, 2);
    mu_check(back != NULL);
    mu_check(back->is_contiguous);
    mu_assert_int_eq(2, (int)back->shape[0]);
    mu_assert_int_eq(3, (int)back->shape[1]);
    mu_assert_int_eq(4, (int)back->shape[2]);
    mu_assert_int_eq(3, t->storage->ref_count);

    tensor_free(back);
    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_singleton_contiguous) {
    i64 shape[] = {1, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    Tensor *v = make_transpose(t, 0, 1);

    mu_check(v != NULL);
    mu_assert_int_eq(3, (int)v->shape[0]);
    mu_assert_int_eq(1, (int)v->shape[1]);
    mu_check(v->is_contiguous);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_same_dim) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);
    Tensor *v = make_transpose(t, 1, 1);

    mu_check(v != NULL);
    mu_assert_int_eq(2, (int)v->shape[0]);
    mu_assert_int_eq(3, (int)v->shape[1]);
    mu_assert_int_eq(3, (int)v->stride[0]);
    mu_assert_int_eq(1, (int)v->stride[1]);
    mu_check(v->is_contiguous);
    mu_check(v->is_view);
    mu_check(v->storage == t->storage);
    mu_assert_int_eq(2, t->storage->ref_count);

    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_transpose_invalid) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);

    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_transpose(&bad, NULL, 0, 1));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_transpose(&bad, t, -1, 1));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_transpose(&bad, t, 0, 2));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_transpose(&bad, t, 2, 0));
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_transpose(&bad, t, 0, -1));
    mu_check(bad == NULL);
    mu_assert_int_eq(1, t->storage->ref_count);

    tensor_free(t);
}

MU_TEST(test_tensor_contiguous_already_contiguous) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(FLOAT32, 2, shape);

    Tensor *c = make_contiguous(t);
    mu_check(c == t);
    mu_check(c->is_contiguous);
    mu_assert_int_eq(1, t->storage->ref_count);

    Tensor *bad = NULL;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_contiguous(&bad, NULL));
    mu_check(bad == NULL);

    tensor_free(t);
}

MU_TEST(test_tensor_contiguous_from_transpose_2d) {
    i64 shape[] = {2, 3};
    Tensor *t = make_tensor(INT32, 2, shape);
    i32 *src = (i32 *)t->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) src[i] = i;

    Tensor *v = make_transpose(t, 0, 1);
    Tensor *c = make_contiguous(v);

    mu_check(c != NULL);
    mu_check(c != v);
    mu_check(c != t);
    mu_check(c->is_contiguous);
    mu_check(!c->is_view);
    mu_assert_int_eq(2, (int)c->ndim);
    mu_assert_int_eq(6, (int)c->numel);
    mu_assert_int_eq(3, (int)c->shape[0]);
    mu_assert_int_eq(2, (int)c->shape[1]);
    mu_assert_int_eq(2, (int)c->stride[0]);
    mu_assert_int_eq(1, (int)c->stride[1]);
    mu_assert_int_eq(0, (int)c->offset);
    mu_check(c->storage != t->storage);
    mu_check(c->storage->data_ptr != t->storage->data_ptr);
    mu_assert_int_eq(1, c->storage->ref_count);

    i32 *dst = (i32 *)c->storage->data_ptr;
    i32 expected[] = {0, 3, 1, 4, 2, 5};
    for (i32 i = 0; i < 6; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    mu_assert_int_eq(0, src[0]);
    mu_assert_int_eq(1, src[1]);
    mu_assert_int_eq(2, src[2]);
    mu_assert_int_eq(3, src[3]);
    mu_assert_int_eq(4, src[4]);
    mu_assert_int_eq(5, src[5]);

    tensor_free(c);
    mu_assert_int_eq(2, t->storage->ref_count);
    tensor_free(v);
    mu_assert_int_eq(1, t->storage->ref_count);
    tensor_free(t);
}

MU_TEST(test_tensor_contiguous_from_transpose_3d) {
    i64 shape[] = {2, 3, 4};
    Tensor *t = make_tensor(INT32, 3, shape);
    i32 *src = (i32 *)t->storage->data_ptr;
    for (i32 i = 0; i < 24; i++) src[i] = i;

    Tensor *v = make_transpose(t, 0, 2);
    Tensor *c = make_contiguous(v);

    mu_check(c != NULL);
    mu_check(c->is_contiguous);
    mu_check(!c->is_view);
    mu_assert_int_eq(4, (int)c->shape[0]);
    mu_assert_int_eq(3, (int)c->shape[1]);
    mu_assert_int_eq(2, (int)c->shape[2]);
    mu_assert_int_eq(6, (int)c->stride[0]);
    mu_assert_int_eq(2, (int)c->stride[1]);
    mu_assert_int_eq(1, (int)c->stride[2]);

    i32 *dst = (i32 *)c->storage->data_ptr;
    i32 expected[] = {
        0, 12, 4, 16, 8, 20,
        1, 13, 5, 17, 9, 21,
        2, 14, 6, 18, 10, 22,
        3, 15, 7, 19, 11, 23
    };
    for (i32 i = 0; i < 24; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(c);
    tensor_free(v);
    tensor_free(t);
}

MU_TEST(test_tensor_contiguous_preserves_offset_data) {
    i64 shape[] = {9};
    Tensor *t = make_tensor(INT32, 1, shape);
    i32 *src = (i32 *)t->storage->data_ptr;
    for (i32 i = 0; i < 9; i++) src[i] = i;

    t->ndim = 2;
    t->shape[0] = 2;
    t->shape[1] = 2;
    t->stride[0] = 1;
    t->stride[1] = 3;
    t->numel = 4;
    t->offset = 1;

    bool contiguous = true;
    mu_assert_int_eq(TENSOR_OK, tensor_is_contiguous(t, &contiguous));
    mu_check(!contiguous);
    Tensor *c = make_contiguous(t);

    mu_check(c != NULL);
    mu_check(c->is_contiguous);
    mu_assert_int_eq(0, (int)c->offset);
    mu_assert_int_eq(2, (int)c->shape[0]);
    mu_assert_int_eq(2, (int)c->shape[1]);

    i32 *dst = (i32 *)c->storage->data_ptr;
    i32 expected[] = {1, 4, 2, 5};
    for (i32 i = 0; i < 4; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(c);
    tensor_free(t);
}

MU_TEST(test_tensor_concat_2d_dim0) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {1, 3};
    Tensor *a = make_tensor(INT32, 2, shape_a);
    Tensor *b = make_tensor(INT32, 2, shape_b);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) pa[i] = i;
    for (i32 i = 0; i < 3; i++) pb[i] = 6 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_concat(&out, inputs, 2, 0));
    mu_check(out != NULL);
    mu_check(out != a);
    mu_check(out != b);
    mu_check(out->storage != a->storage);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(3, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    mu_assert_int_eq(9, (int)out->numel);
    mu_assert_int_eq(3, (int)out->stride[0]);
    mu_assert_int_eq(1, (int)out->stride[1]);
    mu_assert_int_eq(0, (int)out->offset);
    mu_check(out->is_contiguous);
    mu_check(!out->is_view);
    mu_assert_int_eq(1, out->storage->ref_count);
    mu_assert_int_eq(1, a->storage->ref_count);
    mu_assert_int_eq(1, b->storage->ref_count);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (i32 i = 0; i < 9; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_concat_2d_dim1) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {2, 2};
    Tensor *a = make_tensor(INT32, 2, shape_a);
    Tensor *b = make_tensor(INT32, 2, shape_b);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) pa[i] = i;
    for (i32 i = 0; i < 4; i++) pb[i] = 6 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_concat(&out, inputs, 2, 1));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(5, (int)out->shape[1]);
    mu_assert_int_eq(10, (int)out->numel);
    mu_assert_int_eq(5, (int)out->stride[0]);
    mu_assert_int_eq(1, (int)out->stride[1]);
    mu_check(out->is_contiguous);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 1, 2, 6, 7, 3, 4, 5, 8, 9};
    for (i32 i = 0; i < 10; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_concat_3d_dim1) {
    i64 shape_a[] = {2, 2, 2};
    i64 shape_b[] = {2, 1, 2};
    Tensor *a = make_tensor(INT32, 3, shape_a);
    Tensor *b = make_tensor(INT32, 3, shape_b);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 8; i++) pa[i] = i;
    for (i32 i = 0; i < 4; i++) pb[i] = 8 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_concat(&out, inputs, 2, 1));
    mu_check(out != NULL);
    mu_assert_int_eq(3, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    mu_assert_int_eq(2, (int)out->shape[2]);
    mu_assert_int_eq(12, (int)out->numel);
    mu_assert_int_eq(6, (int)out->stride[0]);
    mu_assert_int_eq(2, (int)out->stride[1]);
    mu_assert_int_eq(1, (int)out->stride[2]);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 1, 2, 3, 8, 9, 4, 5, 6, 7, 10, 11};
    for (i32 i = 0; i < 12; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_concat_negative_dim) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {2, 2};
    Tensor *a = make_tensor(INT32, 2, shape_a);
    Tensor *b = make_tensor(INT32, 2, shape_b);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) pa[i] = i;
    for (i32 i = 0; i < 4; i++) pb[i] = 6 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_concat(&out, inputs, 2, -1));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(5, (int)out->shape[1]);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 1, 2, 6, 7, 3, 4, 5, 8, 9};
    for (i32 i = 0; i < 10; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_concat_non_contiguous) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    Tensor *a = make_tensor(INT32, 2, shape_a);
    Tensor *b = make_tensor(INT32, 2, shape_b);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) pa[i] = i;
    for (i32 i = 0; i < 6; i++) pb[i] = 10 + i;

    Tensor *ta = make_transpose(a, 0, 1);
    mu_check(ta != NULL);
    mu_check(!ta->is_contiguous);
    mu_assert_int_eq(2, a->storage->ref_count);

    const Tensor *inputs[] = {ta, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_concat(&out, inputs, 2, 0));
    mu_check(out != NULL);
    mu_assert_int_eq(6, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(12, (int)out->numel);
    mu_check(out->is_contiguous);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 3, 1, 4, 2, 5, 10, 11, 12, 13, 14, 15};
    for (i32 i = 0; i < 12; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    mu_assert_int_eq(2, a->storage->ref_count);
    tensor_free(ta);
    mu_assert_int_eq(1, a->storage->ref_count);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_concat_invalid) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {2, 4};
    i64 shape_c[] = {2, 3, 1};
    Tensor *a = make_tensor(INT32, 2, shape_a);
    Tensor *b = make_tensor(INT32, 2, shape_b);
    Tensor *c = make_tensor(INT32, 3, shape_c);
    Tensor *d = make_tensor(FLOAT32, 2, shape_a);

    const Tensor *inputs_ab[] = {a, b};
    const Tensor *inputs_ac[] = {a, c};
    const Tensor *inputs_ad[] = {a, d};
    const Tensor *inputs_null[] = {a, NULL};

    Tensor *bad = a;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_concat(NULL, inputs_ab, 2, 0));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_concat(&bad, NULL, 2, 0));
    mu_check(bad == NULL);

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_concat(&bad, inputs_ab, 0, 0));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_concat(&bad, inputs_ab, -1, 0));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_concat(&bad, inputs_null, 2, 0));
    mu_check(bad == NULL);

    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_concat(&bad, inputs_ab, 2, 2));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_concat(&bad, inputs_ab, 2, -3));
    mu_check(bad == NULL);

    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_concat(&bad, inputs_ab, 2, 0));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_concat(&bad, inputs_ac, 2, 0));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH, tensor_concat(&bad, inputs_ad, 2, 0));
    mu_check(bad == NULL);

    mu_assert_int_eq(1, a->storage->ref_count);
    mu_assert_int_eq(1, b->storage->ref_count);
    mu_assert_int_eq(1, c->storage->ref_count);
    mu_assert_int_eq(1, d->storage->ref_count);

    tensor_free(d);
    tensor_free(c);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_stack_1d_dim0) {
    i64 shape[] = {3};
    Tensor *a = make_tensor(INT32, 1, shape);
    Tensor *b = make_tensor(INT32, 1, shape);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 3; i++) pa[i] = i;
    for (i32 i = 0; i < 3; i++) pb[i] = 3 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_stack(&out, inputs, 2, 0));
    mu_check(out != NULL);
    mu_check(out != a);
    mu_check(out != b);
    mu_check(out->storage != a->storage);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    mu_assert_int_eq(6, (int)out->numel);
    mu_assert_int_eq(3, (int)out->stride[0]);
    mu_assert_int_eq(1, (int)out->stride[1]);
    mu_assert_int_eq(0, (int)out->offset);
    mu_check(out->is_contiguous);
    mu_check(!out->is_view);
    mu_assert_int_eq(1, out->storage->ref_count);
    mu_assert_int_eq(1, a->storage->ref_count);
    mu_assert_int_eq(1, b->storage->ref_count);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 1, 2, 3, 4, 5};
    for (i32 i = 0; i < 6; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_stack_2d_dim1) {
    i64 shape[] = {2, 3};
    Tensor *a = make_tensor(INT32, 2, shape);
    Tensor *b = make_tensor(INT32, 2, shape);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) pa[i] = i;
    for (i32 i = 0; i < 6; i++) pb[i] = 6 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_stack(&out, inputs, 2, 1));
    mu_check(out != NULL);
    mu_assert_int_eq(3, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(3, (int)out->shape[2]);
    mu_assert_int_eq(12, (int)out->numel);
    mu_assert_int_eq(6, (int)out->stride[0]);
    mu_assert_int_eq(3, (int)out->stride[1]);
    mu_assert_int_eq(1, (int)out->stride[2]);
    mu_check(out->is_contiguous);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11};
    for (i32 i = 0; i < 12; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_stack_2d_dim2) {
    i64 shape[] = {2, 3};
    Tensor *a = make_tensor(INT32, 2, shape);
    Tensor *b = make_tensor(INT32, 2, shape);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) pa[i] = i;
    for (i32 i = 0; i < 6; i++) pb[i] = 6 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_stack(&out, inputs, 2, 2));
    mu_check(out != NULL);
    mu_assert_int_eq(3, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    mu_assert_int_eq(2, (int)out->shape[2]);
    mu_assert_int_eq(12, (int)out->numel);
    mu_assert_int_eq(6, (int)out->stride[0]);
    mu_assert_int_eq(2, (int)out->stride[1]);
    mu_assert_int_eq(1, (int)out->stride[2]);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11};
    for (i32 i = 0; i < 12; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_stack_negative_dim) {
    i64 shape[] = {3};
    Tensor *a = make_tensor(INT32, 1, shape);
    Tensor *b = make_tensor(INT32, 1, shape);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 3; i++) pa[i] = i;
    for (i32 i = 0; i < 3; i++) pb[i] = 3 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_stack(&out, inputs, 2, -1));
    mu_check(out != NULL);
    mu_assert_int_eq(2, (int)out->ndim);
    mu_assert_int_eq(3, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->shape[1]);
    mu_assert_int_eq(2, (int)out->stride[0]);
    mu_assert_int_eq(1, (int)out->stride[1]);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 3, 1, 4, 2, 5};
    for (i32 i = 0; i < 6; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_stack_negative_last_dim) {
    i64 shape[] = {2, 3};
    Tensor *a = make_tensor(INT32, 2, shape);
    Tensor *b = make_tensor(INT32, 2, shape);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) pa[i] = i;
    for (i32 i = 0; i < 6; i++) pb[i] = 6 + i;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_stack(&out, inputs, 2, -1));
    mu_check(out != NULL);
    mu_assert_int_eq(3, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    mu_assert_int_eq(2, (int)out->shape[2]);
    mu_assert_int_eq(12, (int)out->numel);
    mu_assert_int_eq(6, (int)out->stride[0]);
    mu_assert_int_eq(2, (int)out->stride[1]);
    mu_assert_int_eq(1, (int)out->stride[2]);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11};
    for (i32 i = 0; i < 12; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    Tensor *out_last = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_stack(&out_last, inputs, 2, (i32)(out->ndim - 1)));
    mu_check(out_last != NULL);
    for (i32 i = 0; i < 3; i++) {
        mu_assert_int_eq((int)out->shape[i], (int)out_last->shape[i]);
    }
    i32 *dst_last = (i32 *)out_last->storage->data_ptr;
    for (i32 i = 0; i < 12; i++) {
        mu_assert_int_eq(expected[i], dst_last[i]);
    }

    tensor_free(out_last);
    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_stack_non_contiguous) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    Tensor *a = make_tensor(INT32, 2, shape_a);
    Tensor *b = make_tensor(INT32, 2, shape_b);
    i32 *pa = (i32 *)a->storage->data_ptr;
    i32 *pb = (i32 *)b->storage->data_ptr;
    for (i32 i = 0; i < 6; i++) pa[i] = i;
    for (i32 i = 0; i < 6; i++) pb[i] = 10 + i;

    Tensor *ta = make_transpose(a, 0, 1);
    mu_check(ta != NULL);
    mu_check(!ta->is_contiguous);
    mu_assert_int_eq(2, a->storage->ref_count);

    const Tensor *inputs[] = {ta, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_stack(&out, inputs, 2, 0));
    mu_check(out != NULL);
    mu_assert_int_eq(3, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(3, (int)out->shape[1]);
    mu_assert_int_eq(2, (int)out->shape[2]);
    mu_assert_int_eq(12, (int)out->numel);
    mu_check(out->is_contiguous);

    i32 *dst = (i32 *)out->storage->data_ptr;
    i32 expected[] = {0, 3, 1, 4, 2, 5, 10, 11, 12, 13, 14, 15};
    for (i32 i = 0; i < 12; i++) {
        mu_assert_int_eq(expected[i], dst[i]);
    }

    tensor_free(out);
    mu_assert_int_eq(2, a->storage->ref_count);
    tensor_free(ta);
    mu_assert_int_eq(1, a->storage->ref_count);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_stack_scalars) {
    Tensor *a = make_tensor(INT32, 0, NULL);
    Tensor *b = make_tensor(INT32, 0, NULL);
    mu_check(a != NULL);
    mu_check(b != NULL);
    ((i32 *)a->storage->data_ptr)[0] = 5;
    ((i32 *)b->storage->data_ptr)[0] = 7;

    const Tensor *inputs[] = {a, b};
    Tensor *out = NULL;
    mu_assert_int_eq(TENSOR_OK, tensor_stack(&out, inputs, 2, 0));
    mu_check(out != NULL);
    mu_assert_int_eq(1, (int)out->ndim);
    mu_assert_int_eq(2, (int)out->shape[0]);
    mu_assert_int_eq(2, (int)out->numel);

    i32 *dst = (i32 *)out->storage->data_ptr;
    mu_assert_int_eq(5, dst[0]);
    mu_assert_int_eq(7, dst[1]);

    tensor_free(out);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST(test_tensor_stack_invalid) {
    i64 shape_a[] = {2, 3};
    i64 shape_b[] = {3, 2};
    i64 shape_c[] = {2, 3, 1};
    i64 shape_e[] = {1, 1, 1, 1, 1, 1, 1, 1};
    Tensor *a = make_tensor(INT32, 2, shape_a);
    Tensor *b = make_tensor(INT32, 2, shape_b);
    Tensor *c = make_tensor(INT32, 3, shape_c);
    Tensor *d = make_tensor(FLOAT32, 2, shape_a);
    Tensor *e = make_tensor(INT32, 8, shape_e);

    const Tensor *inputs_ab[] = {a, b};
    const Tensor *inputs_ac[] = {a, c};
    const Tensor *inputs_ad[] = {a, d};
    const Tensor *inputs_null[] = {a, NULL};
    const Tensor *inputs_e[] = {e};

    Tensor *bad = a;
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_stack(NULL, inputs_ab, 2, 0));
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_stack(&bad, NULL, 2, 0));
    mu_check(bad == NULL);

    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_stack(&bad, inputs_ab, 0, 0));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_stack(&bad, inputs_ab, -1, 0));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_NULL_PTR, tensor_stack(&bad, inputs_null, 2, 0));
    mu_check(bad == NULL);

    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_stack(&bad, inputs_ab, 2, 3));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_stack(&bad, inputs_ab, 2, -4));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_INVALID_DIM, tensor_stack(&bad, inputs_e, 1, 0));
    mu_check(bad == NULL);

    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_stack(&bad, inputs_ab, 2, 0));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_SHAPE_MISMATCH, tensor_stack(&bad, inputs_ac, 2, 0));
    mu_check(bad == NULL);
    mu_assert_int_eq(TENSOR_ERR_DTYPE_MISMATCH, tensor_stack(&bad, inputs_ad, 2, 0));
    mu_check(bad == NULL);

    mu_assert_int_eq(1, a->storage->ref_count);
    mu_assert_int_eq(1, b->storage->ref_count);
    mu_assert_int_eq(1, c->storage->ref_count);
    mu_assert_int_eq(1, d->storage->ref_count);
    mu_assert_int_eq(1, e->storage->ref_count);

    tensor_free(e);
    tensor_free(d);
    tensor_free(c);
    tensor_free(b);
    tensor_free(a);
}

MU_TEST_SUITE(test_suite) {
    MU_RUN_TEST(test_tensor_contiguous_already_contiguous);
    MU_RUN_TEST(test_tensor_contiguous_from_transpose_2d);
    MU_RUN_TEST(test_tensor_contiguous_from_transpose_3d);
    MU_RUN_TEST(test_tensor_contiguous_preserves_offset_data);
    MU_RUN_TEST(test_tensor_view_1d_to_2d);
    MU_RUN_TEST(test_tensor_view_2d_to_1d);
    MU_RUN_TEST(test_tensor_view_3d_to_2d);
    MU_RUN_TEST(test_tensor_view_infer_dim);
    MU_RUN_TEST(test_tensor_view_preserves_offset);
    MU_RUN_TEST(test_tensor_view_invalid);
    MU_RUN_TEST(test_tensor_view_non_contiguous);
    MU_RUN_TEST(test_tensor_expand_singleton);
    MU_RUN_TEST(test_tensor_expand_middle_dim);
    MU_RUN_TEST(test_tensor_expand_leading_dims);
    MU_RUN_TEST(test_tensor_expand_scalar);
    MU_RUN_TEST(test_tensor_expand_preserves_offset);
    MU_RUN_TEST(test_tensor_expand_invalid);
    MU_RUN_TEST(test_tensor_transpose_2d);
    MU_RUN_TEST(test_tensor_transpose_3d);
    MU_RUN_TEST(test_tensor_transpose_singleton_contiguous);
    MU_RUN_TEST(test_tensor_transpose_same_dim);
    MU_RUN_TEST(test_tensor_transpose_invalid);
    MU_RUN_TEST(test_tensor_concat_2d_dim0);
    MU_RUN_TEST(test_tensor_concat_2d_dim1);
    MU_RUN_TEST(test_tensor_concat_3d_dim1);
    MU_RUN_TEST(test_tensor_concat_negative_dim);
    MU_RUN_TEST(test_tensor_concat_non_contiguous);
    MU_RUN_TEST(test_tensor_concat_invalid);
    MU_RUN_TEST(test_tensor_stack_1d_dim0);
    MU_RUN_TEST(test_tensor_stack_2d_dim1);
    MU_RUN_TEST(test_tensor_stack_2d_dim2);
    MU_RUN_TEST(test_tensor_stack_negative_dim);
    MU_RUN_TEST(test_tensor_stack_negative_last_dim);
    MU_RUN_TEST(test_tensor_stack_non_contiguous);
    MU_RUN_TEST(test_tensor_stack_scalars);
    MU_RUN_TEST(test_tensor_stack_invalid);
}

int main(void) {
    MU_RUN_SUITE(test_suite);
    MU_REPORT();
    return MU_EXIT_CODE;
}
