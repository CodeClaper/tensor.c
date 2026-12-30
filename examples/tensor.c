#include <stdio.h>
#include "tensor_core.h"
#include "tensor_io.h"
#include "tensor_view.h"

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

    return 0;
}
