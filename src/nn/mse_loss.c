#include <stdarg.h>
#include <stddef.h>
#include <stdlib.h>
#include "module.h"
#include "../tensor_loss.h"

typedef struct MseLoss {
    TensorReduceKind reduce;
} MseLoss;

static Module *mse_loss_init_impl(const ModuleArgs args);
static TensorStatus mse_loss_forward_impl(Module *self, Tensor **out, Tensor *input, ...);
static TensorStatus mse_loss_backward_impl(Module *self, Tensor **grad_out, Tensor *grad_input, ...);
static void mse_loss_destroy_impl(Module *self);

const ModuleOps mse_loss_module_ops = {
    .init = mse_loss_init_impl,
    .forward = mse_loss_forward_impl,
    .backward = mse_loss_backward_impl,
    .destroy = mse_loss_destroy_impl
};

static bool mse_loss_reduce_valid(TensorReduceKind reduce) {
    return reduce == TENSOR_REDUCE_NONE ||
           reduce == TENSOR_REDUCE_MEAN ||
           reduce == TENSOR_REDUCE_SUM;
}

static Module *mse_loss_init_impl(const ModuleArgs args) {
    if (!mse_loss_reduce_valid(args.mse_loss.reduce)) return NULL;

    Module *module = (Module *)calloc(1, sizeof(Module));
    if (!module) return NULL;
    MseLoss *mse_loss = (MseLoss *)calloc(1, sizeof(MseLoss));
    if (!mse_loss) {
        free(module);
        return NULL;
    }

    mse_loss->reduce = args.mse_loss.reduce;
    module->type = MODULE_MSE_LOSS;
    module->ops = &mse_loss_module_ops;
    module->impl = mse_loss;
    return module;
}

static TensorStatus mse_loss_forward_impl(Module *self, Tensor **out, Tensor *input, ...) {
    if (!self || !self->impl) return TENSOR_ERR_NULL_PTR;
    if (!out) return TENSOR_ERR_NULL_PTR;
    *out = NULL;

    va_list ap;
    va_start(ap, input);
    Tensor *target = va_arg(ap, Tensor *);
    va_end(ap);

    return tensor_mse_loss(out, input, target, ((MseLoss *)self->impl)->reduce);
}

static TensorStatus mse_loss_backward_impl(Module *self, Tensor **grad_out, Tensor *grad_input, ...) {
    if (!self || !self->impl) return TENSOR_ERR_NULL_PTR;
    if (!grad_out) return TENSOR_ERR_NULL_PTR;
    *grad_out = NULL;

    va_list ap;
    va_start(ap, grad_input);
    Tensor *input = va_arg(ap, Tensor *);
    Tensor *target = va_arg(ap, Tensor *);
    va_end(ap);

    return tensor_mse_loss_backward(grad_out, grad_input, input, target,
                                    ((MseLoss *)self->impl)->reduce);
}

static void mse_loss_destroy_impl(Module *self) {
    if (!self) return;
    if (self->impl) {
        free(self->impl);
        self->impl = NULL;
    }
    free(self);
}
