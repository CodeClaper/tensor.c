#ifndef __GPU_H__
#define __GPU_H__

#include <stddef.h>
#include "../tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

TensorStatus gpu_malloc(void **out, size_t size);
TensorStatus gpu_free(void *ptr);
TensorStatus gpu_memcpy(void *dst, const void *src, size_t size,
                        DeviceType dst_device, DeviceType src_device);

#ifdef __cplusplus
}
#endif

#endif
