#include "nn.h"

TensorStatus module_forward(Module *module, Tensor **out, Tensor *input) {
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;
    if (!module || !module->ops || !module->ops->forward) return TENSOR_ERR_NULL_PTR;
    return module->ops->forward(module, out, input);
}

void module_destroy(Module *module) {
    if (!module) return;
    if (module->ops && module->ops->destroy) {
        module->ops->destroy(module);
    }
    module->ops = NULL;
    module->impl = NULL;
}
