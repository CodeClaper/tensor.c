#include "module.h"

static const ModuleOps *module_ops_for_type(ModuleType type) {
    switch (type) {
        case MODULE_LINEAR:  return &linear_module_ops;
        case MODULE_SOFTMAX: return &softmax_module_ops;
        case MODULE_CONV2D:  return &conv2d_module_ops;
        case MODULE_RELU:    return &relu_module_ops;
        case MODULE_SIGMOID: return &sigmoid_module_ops;
        default:             return NULL;
    }
}

Module module_create(ModuleType type, const ModuleArgs args) {
    Module module = {0};
    module.type = type;

    const ModuleOps *ops = module_ops_for_type(type);
    if (!ops || !ops->init) return module;

    return ops->init(args);
}
