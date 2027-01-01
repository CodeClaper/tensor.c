#ifndef __TENSORCE_LOSS_H__
#define __TENSORCE_LOSS_H__

#include "tensor.h"

TensorStatus tensor_mse_loss(Tensor **out, Tensor *input, Tensor *target, TensorReduceKind reduce);

#endif
