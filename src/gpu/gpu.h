#ifndef __GPU_H__
#define __GPU_H__

#include <stddef.h>
#include "../tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

TensorStatus gpu_malloc(void **out, size_t size);
TensorStatus gpu_free(void *ptr);

#ifdef __cplusplus
}
#endif

#endif
