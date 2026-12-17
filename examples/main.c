#include <stdio.h>
#include "tensor_core.h"
#include "tensor_io.h"
#include "tensor_view.h"

int main(void) {
    i64 shape[] = {2, 3};

    Tensor *a = tensor_create_zeros(FLOAT32, 2, shape);
    Tensor *b = tensor_create_randn(FLOAT32, 2, shape);
    if (!a || !b) {
        fprintf(stderr, "failed to allocate tensors\n");
        tensor_free(a);
        tensor_free(b);
        return 1;
    }

    for (i64 i = 0; i < shape[0]; ++i) {
        for (i64 j = 0; j < shape[1]; ++j) {
            i64 idx[] = {i, j};
            float value = (float)(i * shape[1] + j + 1);
            tensor_set_ptr(a, idx, &value);
        }
    }

    Tensor *t = tensor_transpose(b, 0, 1);

    printf("a =\n");
    tensor_print_data(a);
    printf("\nb (random) =\n");
    tensor_print_data(b);
    printf("\nb^T =\n");
    tensor_print_data(t);

    tensor_free(t);
    tensor_free(b);
    tensor_free(a);
    return 0;
}
