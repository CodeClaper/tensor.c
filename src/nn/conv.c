#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "module.h"
#include "nn_utils.h"

typedef struct Conv2D {
    Tensor *weight;
    Tensor *bias;
    i64 stride_h;
    i64 stride_w;
    i64 pad_h;
    i64 pad_w;
} Conv2D;

static TensorStatus conv2d_init(Conv2D *conv, Module *module,
                                 i64 in_channels, i64 out_channels,
                                 i64 kernel_h, i64 kernel_w,
                                 i64 stride_h, i64 stride_w,
                                 i64 pad_h, i64 pad_w,
                                 Device device);
static TensorStatus conv2d_forward_impl(Module *self, Tensor **out, Tensor *input);
static void conv2d_destroy_impl(Module *self);
static void conv2d_factory_destroy_impl(Module *self);
static Module conv2d_create(const ModuleArgs args);

const ModuleOps conv2d_module_ops = {
    conv2d_create,
    conv2d_forward_impl,
    conv2d_destroy_impl
};

const ModuleOps conv2d_factory_module_ops = {
    conv2d_create,
    conv2d_forward_impl,
    conv2d_factory_destroy_impl
};

static Module conv2d_create(const ModuleArgs args) {
    Module module = {0};
    module.type = MODULE_CONV2D;

    Conv2D *conv = (Conv2D *)calloc(1, sizeof(Conv2D));
    if (!conv) return module;

    if (conv2d_init(conv, &module,
                    args.conv.in_c, args.conv.out_c,
                    args.conv.kh, args.conv.kw,
                    args.conv.sh, args.conv.sw,
                    args.conv.ph, args.conv.pw,
                    args.conv.device) != TENSOR_OK) {
        free(conv);
        Module empty = {0};
        empty.type = MODULE_CONV2D;
        return empty;
    }

    module.ops = &conv2d_factory_module_ops;
    return module;
}

static TensorStatus conv2d_forward_cpu(Conv2D *conv, Tensor *weight, Tensor *bias,
                                       Tensor *input, Tensor **out) {
    bool batched = input->ndim == 4;
    i64 n_batch = batched ? input->shape[0] : 1;
    i64 in_channels = input->shape[input->ndim - 3];
    i64 in_h = input->shape[input->ndim - 2];
    i64 in_w = input->shape[input->ndim - 1];

    i64 out_channels = weight->shape[0];
    i64 kernel_h = weight->shape[2];
    i64 kernel_w = weight->shape[3];
    i64 out_h = (in_h + 2 * conv->pad_h - kernel_h) / conv->stride_h + 1;
    i64 out_w = (in_w + 2 * conv->pad_w - kernel_w) / conv->stride_w + 1;
    if (out_h <= 0 || out_w <= 0) return TENSOR_ERR_INVALID_DIM;

    i64 out_shape[TENSOR_MAX_DIM] = {0};
    i64 out_ndim;
    if (batched) {
        out_shape[0] = n_batch;
        out_shape[1] = out_channels;
        out_shape[2] = out_h;
        out_shape[3] = out_w;
        out_ndim = 4;
    } else {
        out_shape[0] = out_channels;
        out_shape[1] = out_h;
        out_shape[2] = out_w;
        out_ndim = 3;
    }

    Tensor *result = NULL;
    TensorStatus status = tensor_create(&result, input->dtype, out_ndim, out_shape, CPU);
    if (status != TENSOR_OK) return status;
    if (result->numel == 0) {
        *out = result;
        return TENSOR_OK;
    }

    size_t elem_size = dtype_size(input->dtype);
    const char *in_base = (const char *)input->storage->data_ptr + input->offset * elem_size;
    const char *w_base = (const char *)weight->storage->data_ptr + weight->offset * elem_size;
    const char *b_base = bias
        ? (const char *)bias->storage->data_ptr + bias->offset * elem_size
        : NULL;
    char *out_base = (char *)result->storage->data_ptr;

    for (i64 n = 0; n < n_batch; ++n) {
        for (i64 oc = 0; oc < out_channels; ++oc) {
            float bias_value = bias ? nn_load_float(b_base, input->dtype, (size_t)oc) : 0.0f;
            for (i64 oh = 0; oh < out_h; ++oh) {
                for (i64 ow = 0; ow < out_w; ++ow) {
                    float sum = bias_value;
                    for (i64 ic = 0; ic < in_channels; ++ic) {
                        for (i64 kh = 0; kh < kernel_h; ++kh) {
                            i64 ih = oh * conv->stride_h - conv->pad_h + kh;
                            if (ih < 0 || ih >= in_h) continue;
                            for (i64 kw = 0; kw < kernel_w; ++kw) {
                                i64 iw = ow * conv->stride_w - conv->pad_w + kw;
                                if (iw < 0 || iw >= in_w) continue;
                                size_t in_idx =
                                    (((size_t)n * (size_t)in_channels + (size_t)ic) *
                                     (size_t)in_h + (size_t)ih) * (size_t)in_w + (size_t)iw;
                                size_t w_idx =
                                    (((size_t)oc * (size_t)in_channels + (size_t)ic) *
                                     (size_t)kernel_h + (size_t)kh) * (size_t)kernel_w + (size_t)kw;
                                sum += nn_load_float(in_base, input->dtype, in_idx) *
                                       nn_load_float(w_base, input->dtype, w_idx);
                            }
                        }
                    }
                    size_t out_idx;
                    if (batched) {
                        out_idx =
                            (((size_t)n * (size_t)out_channels + (size_t)oc) *
                             (size_t)out_h + (size_t)oh) * (size_t)out_w + (size_t)ow;
                    } else {
                        out_idx =
                            (((size_t)oc * (size_t)out_h + (size_t)oh) *
                             (size_t)out_w) + (size_t)ow;
                    }
                    nn_store_float(out_base, input->dtype, out_idx, sum);
                }
            }
        }
    }

    *out = result;
    return TENSOR_OK;
}

static TensorStatus conv2d_forward(Conv2D *conv, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!conv || !conv->weight || !input || !input->storage) return TENSOR_ERR_NULL_PTR;
    if (!conv->weight->storage) return TENSOR_ERR_NULL_PTR;
    if (conv->bias && !conv->bias->storage) return TENSOR_ERR_NULL_PTR;

    if (!nn_is_float_dtype(input->dtype)) return TENSOR_ERR_UNSUPPORTED;
    if (conv->weight->dtype != input->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (conv->bias && conv->bias->dtype != input->dtype) return TENSOR_ERR_DTYPE_MISMATCH;
    if (!nn_device_equal(conv->weight->device, input->device)) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }
    if (conv->bias && !nn_device_equal(conv->bias->device, input->device)) {
        return TENSOR_ERR_DEVICE_MISMATCH;
    }

    if (input->ndim != 3 && input->ndim != 4) return TENSOR_ERR_INVALID_DIM;
    if (conv->weight->ndim != 4) return TENSOR_ERR_SHAPE_MISMATCH;
    if (conv->stride_h <= 0 || conv->stride_w <= 0) return TENSOR_ERR_INVALID_DIM;
    if (conv->pad_h < 0 || conv->pad_w < 0) return TENSOR_ERR_INVALID_DIM;

    i64 in_channels = input->shape[input->ndim - 3];
    i64 kernel_h = conv->weight->shape[2];
    i64 kernel_w = conv->weight->shape[3];
    i64 out_channels = conv->weight->shape[0];
    if (in_channels <= 0 || out_channels <= 0 || kernel_h <= 0 || kernel_w <= 0) {
        return TENSOR_ERR_INVALID_DIM;
    }
    if (conv->weight->shape[1] != in_channels) return TENSOR_ERR_SHAPE_MISMATCH;
    if (conv->bias) {
        if (conv->bias->ndim != 1 || conv->bias->shape[0] != out_channels) {
            return TENSOR_ERR_SHAPE_MISMATCH;
        }
    }

    bool contiguous = false;
    TensorStatus status = tensor_is_contiguous(input, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    status = tensor_is_contiguous(conv->weight, &contiguous);
    if (status != TENSOR_OK) return status;
    if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    if (conv->bias) {
        status = tensor_is_contiguous(conv->bias, &contiguous);
        if (status != TENSOR_OK) return status;
        if (!contiguous) return TENSOR_ERR_NOT_CONTIGUOUS;
    }

    bool input_owned = false;
    bool weight_owned = false;
    bool bias_owned = false;
    Tensor *input_cpu = NULL;
    Tensor *weight_cpu = NULL;
    Tensor *bias_cpu = NULL;
    Tensor *result = NULL;

    status = nn_to_cpu(input, &input_cpu, &input_owned);
    if (status != TENSOR_OK) goto cleanup;
    status = nn_to_cpu(conv->weight, &weight_cpu, &weight_owned);
    if (status != TENSOR_OK) goto cleanup;
    if (conv->bias) {
        status = nn_to_cpu(conv->bias, &bias_cpu, &bias_owned);
        if (status != TENSOR_OK) goto cleanup;
    }

    status = conv2d_forward_cpu(conv, weight_cpu, bias_cpu, input_cpu, &result);

cleanup:
    if (bias_owned) tensor_free(bias_cpu);
    if (weight_owned) tensor_free(weight_cpu);
    if (input_owned) tensor_free(input_cpu);
    if (status != TENSOR_OK) return status;

    return nn_from_cpu(out, result, input->device);
}

static void conv2d_destroy(Conv2D *conv) {
    if (!conv) return;
    if (conv->weight) {
        tensor_free(conv->weight);
        conv->weight = NULL;
    }
    if (conv->bias) {
        tensor_free(conv->bias);
        conv->bias = NULL;
    }
}

static TensorStatus conv2d_init(Conv2D *conv, Module *module,
                         i64 in_channels, i64 out_channels,
                         i64 kernel_h, i64 kernel_w,
                         i64 stride_h, i64 stride_w,
                         i64 pad_h, i64 pad_w,
                         Device device) {
    if (!conv || !module) return TENSOR_ERR_NULL_PTR;
    memset(conv, 0, sizeof(*conv));
    memset(module, 0, sizeof(*module));
    module->type = MODULE_CONV2D;

    if (in_channels <= 0 || out_channels <= 0 || kernel_h <= 0 || kernel_w <= 0) {
        return TENSOR_ERR_INVALID_DIM;
    }
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0) {
        return TENSOR_ERR_INVALID_DIM;
    }
    if (!nn_is_supported_device(device)) return TENSOR_ERR_UNSUPPORTED;

    i64 weight_shape[4] = {out_channels, in_channels, kernel_h, kernel_w};
    i64 bias_shape[1] = {out_channels};

    TensorStatus status = nn_create_constant(&conv->weight, FLOAT32, 4,
                                             weight_shape, device, false);
    if (status != TENSOR_OK) return status;

    status = nn_create_constant(&conv->bias, FLOAT32, 1,
                                bias_shape, device, false);
    if (status != TENSOR_OK) {
        conv2d_destroy(conv);
        return status;
    }

    conv->stride_h = stride_h;
    conv->stride_w = stride_w;
    conv->pad_h = pad_h;
    conv->pad_w = pad_w;
    module->ops = &conv2d_module_ops;
    module->impl = conv;
    return TENSOR_OK;
}

static TensorStatus conv2d_forward_impl(Module *self, Tensor **out, Tensor *input) {
    return conv2d_forward((Conv2D *)self->impl, out, input);
}

static void conv2d_destroy_impl(Module *self) {
    conv2d_destroy((Conv2D *)self->impl);
}

static void conv2d_factory_destroy_impl(Module *self) {
    Conv2D *conv = (Conv2D *)self->impl;
    conv2d_destroy(conv);
    free(conv);
}
