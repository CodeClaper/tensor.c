# tensor.c

A small, dependency-free tensor library written in pure C.

## Features

- N-dimensional tensors with dynamic shapes
- Elementwise arithmetic and broadcasting
- Matrix multiplication, transpose, reshape, and slicing
- Reductions such as sum, mean, min, and max
- Common data types: `float32`, `float64`, `int32`, and `int64`
- Contiguous, row-major memory layout
- Standard C library only — no external dependencies

## Status

Early development. The API and implementation are being built out.

## Build

Compile the library together with your program:

```sh
cc -std=c11 -O2 main.c tensor.c -o main -lm
```

## Example

```c
#include <stdio.h>
#include "tensor.h"

int main(void) {
    size_t shape[] = {2, 3};

    tensor *a = tensor_zeros(2, shape, TENSOR_F32);
    tensor *b = tensor_ones(2, shape, TENSOR_F32);
    tensor *c = tensor_add(a, b);

    tensor_print(c);

    tensor_free(a);
    tensor_free(b);
    tensor_free(c);
    return 0;
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
