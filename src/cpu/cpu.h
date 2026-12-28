#ifndef __CPU_H__
#define __CPU_H__

#include <stddef.h>
#include "../tensor.h"

TensorStatus cpu_malloc(void **out, size_t size);
TensorStatus cpu_free(void *ptr);

#endif
