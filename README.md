# tensor.c

A small, dependency-free tensor library written in pure C.

## Features

- N-dimensional tensors with dynamic shapes (up to `TENSOR_MAX_DIM`, currently 8)
- Contiguous, row-major memory layout with shared, reference-counted storage
- Common data types: `float32`, `float16`, `bfloat16`, `int64`, `int32`, `int8`, and `bool`
- Tensor creation: `tensor_create`, `tensor_create_zeros`, `tensor_create_ones`, `tensor_create_randn`
- Indexed element access with `tensor_get_ptr` and `tensor_set_ptr`
- Elementwise arithmetic operations: `tensor_add`, `tensor_sub`, `tensor_mul`, `tensor_div`, `tensor_maximum`, `tensor_minimum`
- Dimension reductions: `tensor_sum`, `tensor_mean`
- Views and layout operations: `tensor_view`, `tensor_transpose`, `tensor_contiguous`
- Contiguity checks with `tensor_is_contiguous`
- Tensor inspection with `tensor_print_info` and `tensor_print_data`
- Consistent error reporting via `TensorStatus`
- Standard C library only — no external dependencies

## Modules

| Module | Header | Supported methods |
| --- | --- | --- |
| core | `tensor_core.h` | `tensor_create`, `tensor_create_randn`, `tensor_create_zeros`, `tensor_create_ones`, `tensor_free`, `tensor_is_contiguous`, `tensor_get_ptr`, `tensor_set_ptr` |
| io | `tensor_io.h` | `tensor_print_info`, `tensor_print_data` |
| ops | `tensorce_ops.h` | `tensor_add`, `tensor_sub`, `tensor_mul`, `tensor_div`, `tensor_maximum`, `tensor_minimum`, `tensor_sum`, `tensor_mean` |
| views | `tensor_view.h` | `tensor_contiguous`, `tensor_view`, `tensor_transpose` |

## Status

Early development. Core tensor creation, storage, element access, printing, and
elementwise arithmetic (`add`, `sub`, `mul`, `div`, `maximum`, `minimum`) and reductions (`sum`, `mean`) are implemented, along with
`tensor_view`, `tensor_transpose`, and `tensor_contiguous`. `tensor_create_randn`
supports floating-point dtypes only. Broadcasting, matrix multiplication,
reductions, and the remaining view operations (`tensor_reshape`, `tensor_permute`,
`tensor_squeeze`, `tensor_unsqueeze`) are declared but not yet implemented.

## Build

Build the static and shared libraries:

```sh
make
```

This produces `src/libtensor.a` and `src/libtensor.so`.

To build and run the examples, run:

```sh
make -C examples run      # tensor demo
make -C examples run-nn   # neural network demo
```

Or compile your own program against the library:

```sh
cc -std=c11 -O2 -Isrc your_program.c src/libtensor.a -o your_program -lm
```

## Example

```c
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
        tensor_create_randn(&b, FLOAT32, 2, shape, CPU) != TENSOR_OK ||
        tensor_transpose(&t, b, 0, 1) != TENSOR_OK) {
        tensor_free(t);
        tensor_free(b);
        tensor_free(a);
        return 1;
    }

    tensor_print_data(a);
    tensor_print_data(b);
    tensor_print_data(t);

    tensor_free(t);
    tensor_free(b);
    tensor_free(a);
    return 0;
}
```

See `examples/tensor.c` for a complete tensor demo and `examples/nn.c` for a
neural network module demo (`Linear -> ReLU -> Softmax`).

## Error Handling

Fallible operations return a `TensorStatus` value; `TENSOR_OK` indicates success.
Functions that create a new tensor take a `Tensor **out` output argument as their
first parameter. On failure they set `*out = NULL` and return an error status; on
success they store an owned tensor in `*out`, which the caller must release with
`tensor_free`.

```c
Tensor *t = NULL;
TensorStatus status = tensor_create_zeros(&t, FLOAT32, 2, shape, CPU);
if (status != TENSOR_OK) {
    /* handle error */
}
```

Queries use out parameters after their inputs: `tensor_is_contiguous(t, &flag)`
and `tensor_get_ptr(t, indices, &ptr)`. Operations without a tensor result, such
as `tensor_set_ptr` and `tensor_print_*`, return `TensorStatus` directly.

## Tests

Run the C and Python test suites:

```sh
make test
```

The C tests use minunit (`tests/minunit`); the Python tests use pytest and NumPy
(`tests/pytest`).

## License

Licensed under the [Apache License 2.0](LICENSE).
