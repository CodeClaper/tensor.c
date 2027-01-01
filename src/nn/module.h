#ifndef __NN_MODULE_H__
#define __NN_MODULE_H__

#include "../tensor.h"

typedef struct Module Module;

typedef enum ModuleType {
    MODULE_LINEAR,
    MODULE_SOFTMAX,
    MODULE_CONV1D,
    MODULE_CONV2D,
    MODULE_RELU,
    MODULE_LEAKY_RELU,
    MODULE_SIGMOID,
    MODULE_SEQUENTIAL,
    MODULE_LAYER_NORM,
    MODULE_RMS_NORM,
    MODULE_MSE_LOSS,
} ModuleType;

typedef struct LinearArgs { i64 in_features, out_features; Device device; } LinearArgs;
typedef struct ConvArgs { i64 in_c, out_c, kh, kw, sh, sw, ph, pw; Device device; } ConvArgs;
typedef struct SoftmaxArgs { i32 dim; } SoftmaxArgs;
typedef struct ReLUArgs { bool inplace; } ReLUArgs;
typedef struct LeakyReLUArgs { float negative_slope; bool inplace; } LeakyReLUArgs;
typedef struct SequentialArgs { Module **modules; i64 count; } SequentialArgs;
typedef struct LayerNormArgs { i64 normalized_ndim; i64 *normalized_shape; float eps; bool elementwise_affine; Device device; } LayerNormArgs;
typedef struct RmsNormArgs { i64 normalized_ndim; i64 *normalized_shape; float eps; bool elementwise_affine; Device device; } RmsNormArgs;
typedef struct MseLossArgs { TensorReduceKind reduce; } MseLossArgs;

typedef union ModuleArgs {
    LinearArgs linear;
    SoftmaxArgs softmax;
    ReLUArgs relu;
    LeakyReLUArgs leaky_relu;
    ConvArgs conv;
    SequentialArgs sequential;
    LayerNormArgs layer_norm;
    RmsNormArgs rms_norm;
    MseLossArgs mse_loss;
} ModuleArgs;

typedef struct ModuleOps {
    Module *(*init)(const ModuleArgs args);
    TensorStatus (*forward)(Module *self, Tensor **out, Tensor *input, ...);
    TensorStatus (*backward)(Module *self, Tensor **grad_out, Tensor *grad_input, ...);
    void (*destroy)(Module *self);
} ModuleOps;

struct Module {
    ModuleType type;
    const ModuleOps *ops;
    void *impl;
};

Module *module_create(ModuleType type, const ModuleArgs args);

extern const ModuleOps linear_module_ops;
extern const ModuleOps conv2d_module_ops;
extern const ModuleOps relu_module_ops;
extern const ModuleOps leaky_relu_module_ops;
extern const ModuleOps sigmoid_module_ops;
extern const ModuleOps softmax_module_ops;
extern const ModuleOps sequential_module_ops;
extern const ModuleOps layer_norm_module_ops;
extern const ModuleOps rms_norm_module_ops;
extern const ModuleOps rsm_norm_module_ops;
extern const ModuleOps mse_loss_module_ops;

#endif
