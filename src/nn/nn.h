#ifndef __NN_H__
#define __NN_H__

#include "../tensor.h"
#include "module.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Linear {
    Tensor *weight;
    Tensor *bias;
} Linear;

TensorStatus linear_init(Linear *linear, Module *module, i64 in_features, i64 out_features, Device device);
TensorStatus linear_forward(Linear *linear, Tensor **out, Tensor *input);
void linear_destroy(Linear *linear);

typedef struct Conv2D {
    Tensor *weight;
    Tensor *bias;
    i64 stride_h;
    i64 stride_w;
    i64 pad_h;
    i64 pad_w;
} Conv2D;

typedef Conv2D Conv;

TensorStatus conv2d_init(Conv2D *conv, Module *module,
                         i64 in_channels, i64 out_channels,
                         i64 kernel_h, i64 kernel_w,
                         i64 stride_h, i64 stride_w,
                         i64 pad_h, i64 pad_w,
                         Device device);
TensorStatus conv2d_forward(Conv2D *conv, Tensor **out, Tensor *input);
void conv2d_destroy(Conv2D *conv);

static inline TensorStatus conv_init(Conv2D *conv, Module *module,
                                     i64 in_channels, i64 out_channels,
                                     i64 kernel_h, i64 kernel_w,
                                     i64 stride_h, i64 stride_w,
                                     i64 pad_h, i64 pad_w,
                                     Device device) {
    return conv2d_init(conv, module, in_channels, out_channels,
                       kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, device);
}

static inline TensorStatus conv_forward(Conv2D *conv, Tensor **out, Tensor *input) {
    return conv2d_forward(conv, out, input);
}

typedef struct ReLU {
    int reserved;
} ReLU;

TensorStatus relu_init(ReLU *relu, Module *module);
TensorStatus relu_forward(ReLU *relu, Tensor **out, Tensor *input);
void relu_destroy(ReLU *relu);

typedef struct Sigmoid {
    int reserved;
} Sigmoid;

TensorStatus sigmoid_init(Sigmoid *sigmoid, Module *module);
TensorStatus sigmoid_forward(Sigmoid *sigmoid, Tensor **out, Tensor *input);
void sigmoid_destroy(Sigmoid *sigmoid);

typedef struct Softmax {
    i32 dim;
} Softmax;

TensorStatus softmax_init(Softmax *softmax, Module *module, i32 dim);
TensorStatus softmax_forward(Softmax *softmax, Tensor **out, Tensor *input);
void softmax_destroy(Softmax *softmax);

#ifdef __cplusplus
}
#endif

#endif
