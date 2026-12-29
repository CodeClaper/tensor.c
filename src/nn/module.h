#ifndef __NN_MODULE_H__
#define __NN_MODULE_H__

#include "../tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Module Module;

typedef struct ModuleOps {
    TensorStatus (*forward)(Module *self, Tensor **out, Tensor *input);
    void (*destroy)(Module *self);
} ModuleOps;

struct Module {
    const ModuleOps *ops;
    void *impl;
};

TensorStatus module_forward(Module *module, Tensor **out, Tensor *input);
void module_destroy(Module *module);

#ifdef __cplusplus
}
#endif

#endif
